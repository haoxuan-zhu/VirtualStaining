from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath

MARKERS = ("CD45RO", "CD68", "HLA-DR", "Vimentin")
ORGANS = ("colon", "liver", "stomach")
ORGAN_WEIGHTS = dict(zip(ORGANS, (0.1, 0.2, 0.7)))
SEED = 2026
STAGE = "semifinal_full_single_image_v3_1025"
DEFAULT_MODEL = {
    "type": "convnext_large_single_image_marker_conditioned_support_intensity",
    "encoder": "convnext_large", "stochastic_depth_prob": 0.5,
    "attention_channels": 256, "attention_heads": 8, "coarse_size": 32,
    "marker_count": 4, "support_threshold": 0.25,
    "support_output_bias": -1.7, "background_output_bias": 0.44,
    "input_conversion": "pil_l_uint8",
    "input_normalization": {"source": "theoretical_uint8_range",
                            "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "restoration_decoder": {
        "kind": "hybrid_local_restoration_v1", "channels": [256, 128, 64],
        "blocks": [2, 2, 2], "heads": [4, 4, 4], "expansion": 2.0,
        "activation_checkpointing": True, "local_kernel": 3,
        "local_groups": 8, "fusion": "pixel_channel_sigmoid"}}
DEFAULT_OUTPUT = {"format": "jpg", "suffix": "_fake", "jpeg_quality": 97}
METRIC_PROFILE = "gaussian11_sigma1p5_population_clipped_proxy_v2"
NONBLACK_METRIC_PROFILE = "gaussian11_sigma1p5_population_clipped_nonblack_gt_proxy_v3"
ENCODER_CHANNELS = {
    "swin_v2_t": (96, 192, 384, 768),
    "convnextv2_tiny": (96, 192, 384, 768),
    "convnext_tiny": (96, 192, 384, 768),
    "convnext_small": (96, 192, 384, 768),
    "convnext_base": (128, 256, 512, 1024),
    "convnext_large": (192, 384, 768, 1536),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected, label):
    require(isinstance(value, dict) and set(value) == set(expected),
            f"{label} must contain exactly: {', '.join(sorted(expected))}")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def safe_relative(value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value,
            "Expected a nonempty relative POSIX path")
    path = PurePosixPath(value)
    require(not path.is_absolute() and str(path) == value and
            all(part not in ("", ".", "..") and not part.endswith((" ", ".")) for part in path.parts),
            f"Unsafe or noncanonical relative path: {value}")
    return path


def inside(root, relative):
    root = Path(root).resolve()
    target = root.joinpath(*safe_relative(relative).parts)
    require(target.resolve().is_relative_to(root), "Path escapes the declared input/output root")
    # No symlinks/junction indirection inside a declared root.
    node = target
    while node != root:
        require(not node.is_symlink() and not getattr(node, "is_junction", lambda: False)(),
                f"Link is not allowed: {node}")
        node = node.parent
    return target


def validate_model(config):
    extra = tuple(k for k in ('feature_conditioning', 'native_detail') if k in config)
    keys(config, tuple(DEFAULT_MODEL) + extra, "model")
    if 'feature_conditioning' in config:
        require(config['feature_conditioning'] == 'multiscale_marker_affine_v1',
                'Unknown marker feature conditioning')
    if 'native_detail' in config:
        require(config['native_detail'] == 'gated_native32_half64_v1', 'Unknown native detail path')
    encoder = config["encoder"]
    require(encoder in ENCODER_CHANNELS and
            config["type"] == f"{encoder}_single_image_marker_conditioned_support_intensity",
            "Declare a supported encoder and its matching model type")
    if encoder == 'swin_v2_t':
        require(config['stochastic_depth_prob'] == .2 and not extra,
                'Swin V2-T uses its native .2 drop path and the unmodified shared decoder')
    require(config["input_conversion"] == "pil_l_uint8" and config["marker_count"] == 4,
            "Use fixed DAPI luminance conversion and all four marker embeddings")
    if config["input_normalization"] != DEFAULT_MODEL["input_normalization"]:
        from .normalization import validate_fixed_train_normalization
        validate_fixed_train_normalization(config["input_normalization"])
    require(config["attention_channels"] == 256 and config["attention_heads"] == 8,
            "Preserve the full 256-channel, eight-head global feature attention")
    require(type(config["coarse_size"]) is int and config["coarse_size"] >= 1, "Invalid coarse size")
    finite_number(config["stochastic_depth_prob"], 0, 1, "stochastic_depth_prob")
    finite_number(config["support_threshold"], 0.0001, 0.9999, "support_threshold")
    for name in ("support_output_bias", "background_output_bias"):
        finite_number(config[name], -100, 100, name)
    require(config["restoration_decoder"] == DEFAULT_MODEL["restoration_decoder"],
            "Preserve all three full hybrid decoder stages and activation checkpointing")


def validate_output(config):
    keys(config, ("format", "suffix", "jpeg_quality"), "output")
    require(config["format"] in ("png", "jpg", "jpeg"), "Only PNG/JPG/JPEG are supported")
    require(config["suffix"] in ("", "_fake"), "Only original name or original name_fake is allowed")
    require(type(config["jpeg_quality"]) is int and 1 <= config["jpeg_quality"] <= 100,
            "JPEG quality must be a fixed integer in [1, 100]")


def validate_markers(selected):
    keys(selected, ORGANS, "marker selection")
    for organ, markers in selected.items():
        require(isinstance(markers, list) and markers and all(m in MARKERS for m in markers)
                and len(set(markers)) == len(markers), f"Invalid marker subset for {organ}")


def validate_manifest(manifest, split):
    keys(manifest, ("schema_version", "split", "source", "samples"), "manifest")
    require(manifest["schema_version"] == 1 and manifest["split"] == split, "Manifest split/version mismatch")
    require(isinstance(manifest["source"], str) and manifest["source"].strip(), "Declare the official data source")
    rows = manifest["samples"]
    require(isinstance(rows, list) and rows, "Manifest must enumerate all official samples")
    inputs, identifiers = set(), set()
    organs = set()
    for row in rows:
        common = ("organ", "input", "width", "height")
        keys(row, (*common, "relative_path") if split == "test" else (*common, "group", "targets"), "sample")
        require(row["organ"] in ORGANS, "Unknown organ")
        organs.add(row["organ"])
        require(all(type(row[k]) is int and row[k] >= 32 for k in ("width", "height")),
                "Native image dimensions must be declared and at least 32; resizing is not supported")
        name = str(safe_relative(row["input"]))
        require(name.casefold() not in inputs, "Duplicate input in manifest")
        inputs.add(name.casefold())
        if split == "test":
            relative = safe_relative(row["relative_path"])
            require(relative.suffix.lower() in (".png", ".jpg", ".jpeg"), "Unsupported official image extension")
            identifier = (row["organ"], str(relative.with_suffix("")).casefold())
            require(identifier not in identifiers, "Output name collision in manifest")
            identifiers.add(identifier)
        else:
            require(isinstance(row["group"], str) and row["group"].strip(), "An official source/ROI group is required")
            require(isinstance(row["targets"], dict) and row["targets"] and
                    set(row["targets"]) <= set(MARKERS), "Invalid supervised marker targets")
            for target in row["targets"].values():
                safe_relative(target)
    require(organs == set(ORGANS), "All three organs must be represented")
    return manifest


def check_split(train, val):
    validate_manifest(train, "train")
    validate_manifest(val, "val")
    # Groups are global source identities; prefix ROI names with organ when needed.
    train_groups = {row["group"] for row in train["samples"]}
    val_groups = {row["group"] for row in val["samples"]}
    require(not train_groups & val_groups, "Train/Val source groups overlap")
    train_paths = {p.casefold() for row in train["samples"] for p in (row["input"], *row["targets"].values())}
    val_paths = {p.casefold() for row in val["samples"] for p in (row["input"], *row["targets"].values())}
    require(not train_paths & val_paths, "Train/Val image paths overlap")


def supervised_tasks(manifest, markers):
    """A candidate marker must have labels for every sample of its organ."""
    tasks = set()
    for organ in ORGANS:
        rows = [row for row in manifest["samples"] if row["organ"] == organ]
        available = {m for row in rows for m in row["targets"] if m in markers}
        require(available, f"No selected supervision for {organ}")
        require(all(available <= set(row["targets"]) for row in rows),
                f"Incomplete marker coverage in {manifest['split']}/{organ}")
        tasks.update((organ, m) for m in available)
    require({m for _, m in tasks} == set(markers), "A configured phase marker has no supervision")
    return tasks


def output_name(row, marker, output):
    relative = safe_relative(row["relative_path"])
    filename = relative.with_name(relative.stem + output["suffix"] + "." + output["format"])
    return f"results/{row['organ']}/test/{marker}/{filename}"


def expected_outputs(manifest, selected, output):
    validate_manifest(manifest, "test")
    validate_markers(selected)
    validate_output(output)
    result = {}
    for row in manifest["samples"]:
        for marker in selected[row["organ"]]:
            name = output_name(row, marker, output)
            require(name not in result, "Duplicate output")
            result[name] = (row["width"], row["height"])
    return result


def finite_number(value, low, high, name):
    require(type(value) in (float, int) and math.isfinite(value) and low <= value <= high,
            f"{name} must be finite in [{low}, {high}]")


def code_fingerprint():
    folder = Path(__file__).resolve().parent
    files = list(folder.glob("*.py")) + [folder.parent / name for name in
            ("__init__.py", "restoration_decoder.py", "gated_detail.py", "metrics.py",
             "optimization.py", "pixel_objective.py", "losses.py", "alignment.py")]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(folder.parent).as_posix()):
        digest.update(path.relative_to(folder.parent).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()
