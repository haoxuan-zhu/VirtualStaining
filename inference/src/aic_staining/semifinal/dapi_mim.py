"""Train-only DAPI masked reconstruction, followed by encoder-only transfer.

Dense masking and a linear pixel reconstruction head follow the simple MIM
design. This is not a reproduction of sparse FCMAE or dual-input MAS.
No target-marker image, Val image or Test image is read by this stage.
"""
import copy
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from aic_staining.optimization import (build_scaled_adamw, scaled_cosine_scheduler,
    capture_group_update_probe, group_update_evidence)
from .configuration import initializer_path
from .dapi_source import dapi_source_identity
from .contracts import (SEED, code_fingerprint, inside, read_json, require,
                        sha256, validate_manifest, write_json)
from .convnext_v2 import tiny_features, load_official_encoder
from .image_io import read_pixels, seed_task
from .runtime import (atomic_torch_save, capture_rng, configure_runtime,
                      gradients_finite, restore_rng)

ENCODER_NAMES = ('stem', 'layer1', 'layer2', 'layer3', 'layer4')
TRAIN_SHA = '8fd16e4632272a849802c05562ec95d4f41950d11441608cb07b133149171fff'


class MaskedDapiNet(nn.Module):
    def __init__(self, drop_path=.2):
        super().__init__()
        features = tiny_features(drop_path)
        self.stem, self.layer1 = features[0], features[1]
        self.layer2 = nn.Sequential(features[2], features[3])
        self.layer3 = nn.Sequential(features[4], features[5])
        self.layer4 = nn.Sequential(features[6], features[7])
        self.head = nn.Sequential(nn.Conv2d(768, 32 * 32, 1), nn.PixelShuffle(32))

    def forward(self, image, mask):
        feature = ((image - .5) / .5).repeat(1, 3, 1, 1) * (1 - mask)
        for name in ENCODER_NAMES:
            feature = getattr(self, name)(feature)
        return self.head(feature)


def sample_mask(image, block=16, ratio=.6):
    b, _, h, w = image.shape
    require(h % block == w % block == 0, 'Mask grid must divide native size')
    count = (h // block) * (w // block)
    selected = torch.rand(b, count, device=image.device).argsort(dim=1)[:, :round(count * ratio)]
    cells = torch.zeros(b, count, device=image.device).scatter_(1, selected, 1.)
    return cells.reshape(b, 1, h // block, w // block).repeat_interleave(block, 2).repeat_interleave(block, 3)


def masked_loss(prediction, image, mask):
    return ((prediction.float() - image).abs() * mask).sum() / mask.sum()


def encoder_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if key.split('.')[0] in ENCODER_NAMES}


def transfer_encoder(model, state):
    current = model.state_dict()
    expected = {key for key in current if key.split('.')[0] in ENCODER_NAMES}
    require(set(state) == expected, 'DAPI encoder tensor set differs')
    for key, value in state.items():
        require(value.shape == current[key].shape and value.dtype == torch.float32 and
                torch.isfinite(value).all().item(), 'Invalid DAPI encoder tensor: ' + key)
    for prefix in ENCODER_NAMES:
        getattr(model, prefix).load_state_dict({key[len(prefix)+1:]: value
            for key, value in state.items() if key.startswith(prefix + '.')}, strict=True)


def load_dapi_encoder(model, config, config_path, train_sha, train_dapi_sha):
    origin = dapi_source_identity(config, config_path)
    path = initializer_path(config_path, config['dapi_pretraining']['encoder_path'])
    receipt = read_json(path.with_suffix('.json'))
    require(sha256(path) == receipt['sha256'], 'DAPI checkpoint hash differs')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    source = payload['provenance']
    require(source == receipt['provenance'] and source['kind'] == 'train_dapi_masked_encoder' and
            source['configuration_sha256'] == origin['configuration_sha256'] and
            source['code_sha256'] == origin['code_sha256'] and source['root_seed'] == SEED and
            source['train_manifest_sha256'] == train_sha == TRAIN_SHA and
            source['train_dapi_images_sha256'] == train_dapi_sha and
            source['initialization'] == config['initialization'] and
            source['epochs'] == config['dapi_pretraining']['epochs'] and
            source['optimizer_steps'] == 256 * config['dapi_pretraining']['epochs'] and source['train_images'] == 8180 and
            not source['validation_used'] and not source['test_used'] and not source['marker_targets_used'],
            'DAPI training provenance differs')
    transfer_encoder(model, payload['encoder'])
    return dict(kind='train_dapi_masked_encoder', sha256=receipt['sha256'], provenance=source)


def _publish(path, value):
    temporary = path.with_suffix('.pending.json')
    write_json(temporary, value)
    temporary.replace(path)


def train_dapi_encoder(config, config_path, train_path, input_root, output, *, resume=False):
    """Disposable real-Train probe, registered fresh budget, epoch recovery."""
    require('reuse_source' not in config['dapi_pretraining'], 'Reused DAPI source must not be retrained')
    settings = config['dapi_pretraining']
    require(sha256(train_path) == TRAIN_SHA, 'Only the registered Train split is allowed')
    manifest = read_json(train_path)
    validate_manifest(manifest, 'train')
    rows = sorted(manifest['samples'], key=lambda row: row['input'])
    require(len(rows) == len({row['input'] for row in rows}) == 8180 and
            all(row['width'] == row['height'] == 256 for row in rows), 'DAPI Train coverage changed')
    output = Path(output)
    require(output.is_dir() if resume else not output.exists(), 'Inspect existing DAPI run before recovery')
    if not resume:
        output.mkdir(parents=True)
    device = configure_runtime('cuda:0')
    require(torch.cuda.is_bf16_supported(), 'DAPI BF16 needs supported CUDA')
    torch.set_num_threads(1)
    def read(row):
        path = inside(input_root, row['input'])
        return torch.from_numpy(read_pixels(path, (256, 256), 'L').copy()).unsqueeze(0), sha256(path)
    identity = hashlib.sha256()
    images = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for row, (pixels, digest) in zip(rows, executor.map(read, rows)):
            images.append(pixels)
            identity.update(row['input'].encode()); identity.update(digest.encode())
    data = torch.stack(images).pin_memory()
    del images
    public = config['initialization']
    init_path = initializer_path(config_path, public['path'])
    require(sha256(init_path) == public['sha256'], 'Public initialization changed')
    provenance = dict(kind='train_dapi_masked_encoder', configuration_sha256=sha256(config_path),
        code_sha256=code_fingerprint(), train_manifest_sha256=TRAIN_SHA,
        train_dapi_images_sha256=identity.hexdigest(), train_images=len(data), root_seed=SEED,
        initialization=copy.deepcopy(public), validation_used=False, test_used=False, marker_targets_used=False)
    optim_settings = dict(config['optimizer'], learning_rate=settings['learning_rate'],
        minimum_learning_rate=settings['minimum_learning_rate'], weight_decay=settings['weight_decay'])
    def fresh():
        seed_task(device)
        model = MaskedDapiNet(config['model']['stochastic_depth_prob'])
        load_official_encoder(model, torch.load(init_path, map_location='cpu', weights_only=True))
        model.to(device).train()
        optimizer = build_scaled_adamw(model, optim_settings)
        forward = torch.compile(model, dynamic=False)
        return model, optimizer, forward
    def update(model, optimizer, forward, indices):
        image = data[indices].to(device, non_blocking=True).float().div_(255)
        rotation = int(torch.randint(4, ()).item())
        image = image.rot90(rotation, (-2, -1))
        if torch.rand(()).item() < .5:
            image = image.flip(-1)
        mask = sample_mask(image, settings['mask_size'], settings['mask_ratio'])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            prediction = forward(image, mask)
            loss = masked_loss(prediction, image, mask)
        require(torch.isfinite(loss).item(), 'Nonfinite masked loss')
        loss.backward()
        require(gradients_finite(model), 'Nonfinite DAPI gradient')
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return float(loss.detach())
    if not resume:
        _publish(output/'progress.json', dict(state='probe', time_unix=time.time()))
        model, optimizer, forward = fresh()
        before = capture_group_update_probe(optimizer)
        losses = [update(model, optimizer, forward, torch.arange(a, b)) for a, b in ((0,32),(32,64),(64,84))]
        changed = group_update_evidence(before)
        require(all(changed.values()), 'DAPI encoder/head probe update failed')
        write_json(output/'probe.json', dict(passed=True, train_images=84, optimizer_steps=3,
            batch_sizes=[32,32,20], losses=losses, updated_groups=changed,
            weights_discarded=True, code_sha256=code_fingerprint(), **{'configuration_sha256':sha256(config_path)}))
        del before, model, optimizer, forward
        torch.cuda.empty_cache()
    model, optimizer, forward = fresh()
    scheduler = scaled_cosine_scheduler(optimizer, epochs=settings['epochs'], settings=optim_settings)
    start, steps = 1, 0
    if resume:
        saved = torch.load(output/'training-state.pt', map_location='cpu', weights_only=True)
        require(saved['provenance'] == provenance and saved['torch_version'] == str(torch.__version__),
                'DAPI recovery identity changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng']); start, steps = saved['epoch'] + 1, saved['steps']
    for epoch in range(start, settings['epochs'] + 1):
        started = time.monotonic()
        indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(SEED + epoch))
        total, seen = 0., 0
        for begin in range(0, len(data), settings['batch_size']):
            selected = indices[begin:begin + settings['batch_size']]
            loss = update(model, optimizer, forward, selected)
            seen += len(selected); steps += 1; total += loss * len(selected)
            if steps % 20 == 0:
                _publish(output/'progress.json', dict(state='training', epoch=epoch, optimizer_steps=steps,
                    trained_images=seen, total_images=len(data), time_unix=time.time()))
        scheduler.step()
        require(seen == 8180 and steps == epoch * 256 and math.isfinite(total), 'Incomplete DAPI epoch')
        atomic_torch_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), rng=capture_rng(device), epoch=epoch, steps=steps,
            provenance=provenance, torch_version=str(torch.__version__)), output/'training-state.pt')
        row = dict(epoch=epoch, trained_images=seen, dropped_images=0, optimizer_steps=steps,
                   mean_masked_l1=total/seen, elapsed_seconds=time.monotonic()-started)
        _publish(output/f'epoch-{epoch:03d}.json', row)
        _publish(output/'progress.json', dict(state='epoch_complete', time_unix=time.time(), **row))
        print(row, flush=True)
    export = initializer_path(config_path, settings['encoder_path'])
    require(not export.exists() and export.parent.resolve() == output.resolve(), 'DAPI export must be new inside this run')
    source = dict(provenance, epochs=settings['epochs'], optimizer_steps=steps)
    atomic_torch_save(dict(encoder=encoder_state(model), provenance=source), export)
    write_json(export.with_suffix('.json'), dict(sha256=sha256(export), provenance=source))
    _publish(output/'progress.json', dict(state='completed', time_unix=time.time(), epochs=settings['epochs'],
        optimizer_steps=steps, encoder_sha256=sha256(export), test_used=False))
