"""Explicit supervised manifests; never discover Test during training."""
from collections import defaultdict
import hashlib
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from .contracts import SEED, check_split, inside, require, sha256, supervised_tasks
from .image_io import read_luminance, read_pixels


def preflight(train, val, root, markers, *, allowed_markers=None):
    check_split(train, val)
    if allowed_markers is not None:
        require(set(markers) <= set(allowed_markers), "Phase markers exceed allowed supervision")
        require(all(set(row["targets"]) <= set(allowed_markers)
                    for manifest in (train, val) for row in manifest["samples"]),
                "Manifest contains targets outside the declared supervision subset")
    train_tasks = supervised_tasks(train, markers)
    val_tasks = supervised_tasks(val, markers)
    require(train_tasks == val_tasks, "Train/Val must cover the same selected organ/marker tasks")
    require({organ for organ, _ in train_tasks} == {"colon", "liver", "stomach"}, "Each organ needs supervision")
    identities, image_sets = {}, []
    for split, manifest in (("train", train), ("val", val)):
        digest, input_digest, images = hashlib.sha256(), hashlib.sha256(), set()
        for row in sorted(manifest["samples"], key=lambda r: r["input"]):
            for name in (row["input"], *row["targets"].values()):
                path = inside(root, name)
                require(path.is_file(), f"Missing supervised image: {name}")
                read_pixels(path, (row["width"], row["height"]))
                identity = sha256(path)
                digest.update(name.encode("utf-8")); digest.update(identity.encode("ascii"))
                if name == row['input']:
                    input_digest.update(name.encode('utf-8')); input_digest.update(identity.encode('ascii'))
                images.add(str(path.resolve()).casefold())
        identities[split + "_images_sha256"] = digest.hexdigest()
        identities[split + '_dapi_images_sha256'] = input_digest.hexdigest()
        image_sets.append(images)
    require(not image_sets[0] & image_sets[1], "Train/Val resolved paths overlap")
    return identities


def task_batches(manifest, batch_size, epoch, markers, drop_last):
    buckets = defaultdict(list)
    for row in manifest["samples"]:
        for marker in markers:
            if marker in row["targets"]:
                buckets[marker, row["width"], row["height"]].append((row, marker))
    rng, batches = random.Random(SEED + epoch), []
    dropped = 0
    for key in sorted(buckets):
        items = buckets[key]
        rng.shuffle(items)
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            if drop_last and len(batch) != batch_size:
                dropped += len(batch)
            else:
                batches.append(batch)
    rng.shuffle(batches)
    return batches, dropped


def augment_pair(images, targets, settings):
    # Training-only paired geometry, with identical interpolation for both.
    crop = settings.get("paired_random_crop")
    if crop is not None and crop["probability"] > 0 and torch.rand(()).item() < crop["probability"]:
        height, width = images.shape[-2:]
        scale = crop["minimum_scale"] + (1 - crop["minimum_scale"]) * torch.rand(()).item()
        cropped_h, cropped_w = max(1, round(height * scale)), max(1, round(width * scale))
        top = int(torch.randint(height - cropped_h + 1, ()).item())
        left = int(torch.randint(width - cropped_w + 1, ()).item())
        region = (..., slice(top, top + cropped_h), slice(left, left + cropped_w))
        images = F.interpolate(images[region], size=(height, width), mode="bilinear", align_corners=False)
        targets = F.interpolate(targets[region], size=(height, width), mode="bilinear", align_corners=False)
    if settings["paired_d4"]:
        rotation = int(torch.randint(0, 4, ()).item())
        images, targets = images.rot90(rotation, (-2, -1)), targets.rot90(rotation, (-2, -1))
        if torch.rand(()).item() < .5:
            images, targets = images.flip(-1), targets.flip(-1)
    gamma = settings["source_gamma"]
    if torch.rand(()).item() < gamma["probability"]:
        low, high = gamma["range"]
        images = images.pow(low + (high - low) * torch.rand(()).item())
    return images, targets


class NativeTaskDataset(Dataset):
    def __init__(self, manifest, root, markers, preload):
        self.root, self.cache = root, {}
        if preload:
            for row in manifest["samples"]:
                names = [row["input"], *(row["targets"][m] for m in markers if m in row["targets"])]
                for name in names:
                    if name not in self.cache:
                        self.cache[name] = read_pixels(inside(root, name), (row["width"], row["height"]), "L")

    def _read(self, name, size):
        if name not in self.cache:
            return read_luminance(inside(self.root, name), size)
        return torch.from_numpy(self.cache[name]).unsqueeze(0).float().div_(255)

    def __getitem__(self, task):
        row, marker = task
        size = row["width"], row["height"]
        return self._read(row["input"], size), self._read(row["targets"][marker], size), marker


def epoch_loader(dataset, batches, settings, device, epoch):
    # Worker seeding never consumes the model/augmentation random stream.
    generator = torch.Generator().manual_seed(SEED + epoch)
    return DataLoader(dataset, batch_sampler=batches, num_workers=settings["num_workers"],
                      pin_memory=settings["pin_memory"] and torch.device(device).type == "cuda",
                      generator=generator)


def prepare_batch(batch, device, augmentation):
    images, targets, markers = batch
    require(all(m == markers[0] for m in markers), "A batch must request one marker")
    images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
    return (*augment_pair(images, targets, augmentation), markers[0])
