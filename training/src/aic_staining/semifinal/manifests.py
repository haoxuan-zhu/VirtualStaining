"""Split only a supplied official Train inventory by explicit source groups."""
from pathlib import Path
from .contracts import MARKERS, ORGANS, check_split, keys, read_json, require, validate_manifest, write_json


def fixed_marker_manifests(train, val, selected):
    """Keep every original ROI row with exactly one fixed target for its organ."""
    require(isinstance(selected, dict) and set(selected) == set(ORGANS),
            "Declare one marker for each of the three organs")
    require(all(isinstance(marker, str) and marker in MARKERS for marker in selected.values()),
            "Each organ must select exactly one known marker")
    check_split(train, val)
    projected = []
    for manifest in (train, val):
        require(all(selected[row["organ"]] in row["targets"] for row in manifest["samples"]),
                "Selected marker must cover every original sample of its organ")
        projected.append(dict(manifest, samples=[dict(row, targets={
            selected[row["organ"]]: row["targets"][selected[row["organ"]]]})
            for row in manifest["samples"]]))
    check_split(*projected)
    return tuple(projected)


def single_marker_manifests(train, val, marker):
    """Retain the fixed split and every source row, exposing only one target."""
    require(marker in MARKERS, "Unknown supervision marker")
    check_split(train, val)
    filtered = []
    for manifest in (train, val):
        require(all(marker in row["targets"] for row in manifest["samples"]),
                "Single marker must cover every original sample")
        filtered.append(dict(manifest, samples=[
            dict(row, targets={marker: row["targets"][marker]}) for row in manifest["samples"]]))
    check_split(*filtered)
    return tuple(filtered)


def split_manifest(inventory_path, groups_path, output_dir):
    inventory = validate_manifest(read_json(inventory_path), "train")
    selection = read_json(groups_path)
    keys(selection, ("validation_groups",), "split selection")
    groups = selection["validation_groups"]
    require(isinstance(groups, list) and groups and len(set(groups)) == len(groups) and
            all(isinstance(g, str) and g for g in groups), "Declare unique validation groups")
    require(set(groups) <= {r["group"] for r in inventory["samples"]}, "Unknown validation group")
    train = dict(inventory, samples=[r for r in inventory["samples"] if r["group"] not in groups])
    val = dict(inventory, split="val", samples=[r for r in inventory["samples"] if r["group"] in groups])
    check_split(train, val)
    output_dir = Path(output_dir)
    require(not output_dir.exists(), "Use a new manifest output directory")
    write_json(output_dir / "train.json", train)
    write_json(output_dir / "val.json", val)
    return {"train_samples": len(train["samples"]), "val_samples": len(val["samples"])}
