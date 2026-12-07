"""Plan disposable probes from actual supervised organ/marker pairs."""
from .contracts import ORGANS, require, supervised_tasks


def training_probe_plan(manifest, markers, batch_size, accumulation, repeats=1):
    require(all(type(n) is int and n > 0 for n in (batch_size, accumulation, repeats)),
            "Probe batch size, accumulation and repeats must be positive integers")
    available = supervised_tasks(manifest, markers)
    pairs = [(organ, marker) for organ in ORGANS for marker in markers
             if (organ, marker) in available]
    per_update = batch_size * accumulation
    per_organ = per_update * repeats
    selected = {organ: [row for row in manifest["samples"] if row["organ"] == organ][:per_organ]
                for organ in ORGANS}
    require(all(len(rows) == per_organ for rows in selected.values()),
            "Insufficient unique Train samples for the throughput probe")
    samples = [row for organ in ORGANS for row in selected[organ]]
    updates = [(organ, marker, selected[organ][repeat * per_update:(repeat + 1) * per_update])
               for repeat in range(repeats) for organ, marker in pairs]
    return samples, updates


def diagnostic_probe_manifest(manifest, markers, eligible):
    """Choose one eligible row per organ, inspecting only its supervised targets."""
    available = supervised_tasks(manifest, markers)
    samples = []
    for organ in ORGANS:
        selected = [marker for marker in markers if (organ, marker) in available]
        for row in manifest["samples"]:
            if row["organ"] == organ and all(eligible(row, marker) for marker in selected):
                samples.append(row)
                break
        else:
            raise ValueError("No nonblack diagnostic target for " + organ)
    return dict(manifest, samples=samples)
