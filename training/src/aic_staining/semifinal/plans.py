"""Frozen plan validation without importing the training runtime."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
from .contracts import (SEED, STAGE, code_fingerprint, expected_outputs, keys, read_json,
                        require, sha256, validate_manifest, validate_model, finite_number,
                        METRIC_PROFILE, ORGAN_WEIGHTS, ORGANS, validate_markers, validate_output)

PLAN_KEYS = ("schema_version", "stage", "seed", "checkpoint_sha256", "model", "manifest_sha256",
             "selection_report_sha256", "markers", "output", "code_sha256")
EXPORT_ADAPTER_FILES = ("semifinal/cli.py", "semifinal/inference.py", "semifinal/plans.py")
INDEPENDENT_POLICY = "independent_fixed_val_candidates_20261026"
NONBLACK_PROFILE = "gaussian11_sigma1p5_population_clipped_nonblack_gt_proxy_v3"
NONBLACK_POLICY = {"source": "ground_truth", "representation": "decoded_rgb_uint8",
                   "predicate": "all_channels_all_pixels_equal_zero", "threshold": 0}


def validate_native_selection(selection):
    keys(selection, ("schema_version", "split", "seed", "checkpoint_sha256", "validation_manifest_sha256",
                     "metric_profile", "output", "markers", "per_organ"), "Native Val selection")
    require(selection["schema_version"] == 2 and selection["split"] == "val" and
            type(selection["seed"]) is int and selection["seed"] == SEED and
            selection["metric_profile"] == NONBLACK_PROFILE, "Expected native nonblack Val selection")
    validate_markers(selection["markers"])
    validate_output(selection["output"])
    keys(selection["per_organ"], ORGANS, "Val organs")
    for organ, values in selection["per_organ"].items():
        require(values and set(selection["markers"][organ]) <= set(values), "Missing selected Val marker")
        for item in values.values():
            keys(item, ("score", "count", "total", "excluded", "full_sample_score"), "Native Val group")
            require(all(type(item[k]) is int for k in ("count", "total", "excluded")) and
                    item["count"] > 0 and item["excluded"] >= 0 and
                    item["count"] + item["excluded"] == item["total"], "Invalid native Val counts")
            finite_number(item["score"], 0, 1, "Val score")
            finite_number(item["full_sample_score"], 0, 1, "Full Val score")


def validate_recheck(report, *, checkpoint_sha, selection_sha, training_sha, selection=None):
    require(isinstance(report, dict) and report.get("schema_version") == 1 and
            report.get("split") == "val" and report.get("seed") == SEED,
            "Recheck must be seed-2026 Val")
    require(report.get("metric_profile") == NONBLACK_PROFILE and
            report.get("base_metric_profile") == METRIC_PROFILE and
            report.get("exclusion_policy") == NONBLACK_POLICY, "Unknown black-exclusion policy")
    require(report.get("checkpoint_sha256") == checkpoint_sha and
            report.get("reference_selection_sha256") == selection_sha and
            report.get("training_code_sha256") == training_sha, "Recheck provenance mismatch")
    require(report.get("all_sample_score_reproduced") is True and report.get("test_used") is False and
            report.get("predictions_unchanged") is True and report.get("empty_groups") == [],
            "Recheck lacks complete valid unchanged-prediction evidence")
    keys(report["per_organ"], ORGANS, "Recheck organs")
    total = scored = excluded = 0
    score = full = 0.
    for organ, weight in ORGAN_WEIGHTS.items():
        values = report["per_organ"][organ]
        require(set(values) == set(report["markers"][organ]) and values, "Recheck marker mismatch")
        for marker, value in values.items():
            keys(value, ("score", "full_sample_score", "total", "count", "excluded"), "Recheck group")
            require(all(type(value[k]) is int for k in ("total", "count", "excluded")) and
                    value["count"] > 0 and value["excluded"] >= 0 and
                    value["total"] == value["count"] + value["excluded"], "Invalid scored/excluded counts")
            for key in ("score", "full_sample_score"):
                finite_number(value[key], 0, 1, key)
            if selection is not None:
                expected = selection["per_organ"][organ][marker]
                require(value["total"] == expected["count"] and
                        abs(value["full_sample_score"] - expected["score"]) <= 1e-10,
                        "Recheck did not reproduce the complete Val selection")
            total += value["total"]
            scored += value["count"]
            excluded += value["excluded"]
        score += weight * sum(v["score"] for v in values.values()) / len(values)
        full += weight * sum(v["full_sample_score"] for v in values.values()) / len(values)
    require((report["total"], report["scored"], report["excluded"]) == (total, scored, excluded),
            "Recheck totals mismatch")
    finite_number(report["score"], 0, 1, "Recheck score")
    finite_number(report["full_sample_score"], 0, 1, "Recheck full score")
    require(abs(report["score"] - score) <= 1e-12 and abs(report["full_sample_score"] - full) <= 1e-12,
            "Recheck organ aggregation mismatch")
    if selection is not None:
        require(all(report[k] == selection[k] for k in
                    ("validation_manifest_sha256", "output", "markers")), "Recheck selection settings mismatch")


def audit_training_source(training_source, training_code_sha256):
    """Bridge only export entrypoint changes against the actual immutable training source.

    Model, training, evaluation, loading and image I/O must match byte-for-byte
    after newline normalization. The two inference functions must also match
    structurally; this is not a general code-fingerprint override.
    """
    folder = Path(__file__).resolve().parent
    files = list(folder.glob("*.py")) + [folder.parent / name for name in
            ("__init__.py", "restoration_decoder.py", "gated_detail.py", "metrics.py",
             "optimization.py", "pixel_objective.py", "losses.py", "alignment.py")]
    current = {path.relative_to(folder.parent).as_posix(): path.read_bytes().replace(b"\r\n", b"\n")
               for path in files}
    prefix = "src/aic_staining/"
    previous = {}
    with zipfile.ZipFile(training_source) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate members in training source archive")
        source_names = {name[len(prefix):] for name in names if name.startswith(prefix) and name.endswith(".py")}
        require(source_names == set(current), "Training/execution source member sets differ")
        for name in sorted(current):
            member = archive.getinfo(prefix + name)
            require(member.file_size <= 2 * 1024**2, "Oversized training source member")
            previous[name] = archive.read(member).replace(b"\r\n", b"\n")
    digest = hashlib.sha256()
    for name, raw in sorted(previous.items()):
        digest.update(name.encode("utf-8"))
        digest.update(raw)
    require(digest.hexdigest() == training_code_sha256, "Source archive does not match checkpoint training code")
    changed = sorted(name for name in current if current[name] != previous[name])
    require(set(changed) <= set(EXPORT_ADAPTER_FILES), "Training/model/runtime code changed outside export entrypoints")
    def functions(raw):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(raw).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    before, after = (functions(content["semifinal/inference.py"]) for content in (previous, current))
    for name in ("predict", "predict_one"):
        require(name in before and before[name] == after.get(name), "Image generation implementation changed")
    return dict(archive_sha256=sha256(training_source), training_code_sha256=training_code_sha256,
                execution_code_sha256=code_fingerprint(), changed_files=changed,
                unchanged_files=len(current) - len(changed), unchanged_inference_functions=["predict", "predict_one"])


def read_plan(plan_path, manifest_path):
    plan = read_json(plan_path)
    require(isinstance(plan, dict) and type(plan.get("schema_version")) is int and
            plan["schema_version"] in (1, 2, 3, 4), "Unknown frozen plan schema")
    extra = () if plan["schema_version"] == 1 else ("training_source_audit",)
    if plan["schema_version"] == 3:
        extra += ("candidate_policy", "validation_recheck", "validation_recheck_sha256")
    if plan["schema_version"] == 4:
        extra += ("candidate_policy", "validation_selection")
    keys(plan, PLAN_KEYS + extra, "frozen inference plan")
    require(plan["stage"] == STAGE and
            type(plan["seed"]) is int and plan["seed"] == SEED, "Frozen plan stage/seed mismatch")
    require(plan["manifest_sha256"] == sha256(manifest_path), "Official manifest changed after freeze")
    require(plan["code_sha256"] == code_fingerprint(), "Execution code changed after freeze")
    if plan["schema_version"] >= 2 and plan["training_source_audit"] is not None:
        audit = plan["training_source_audit"]
        keys(audit, ("archive_sha256", "training_code_sha256", "execution_code_sha256", "changed_files",
                     "unchanged_files", "unchanged_inference_functions"), "Training source compatibility audit")
        require(audit["execution_code_sha256"] == plan["code_sha256"], "Audit is for another execution version")
        for name in ("archive_sha256", "training_code_sha256", "execution_code_sha256"):
            value = audit[name]
            require(isinstance(value, str) and len(value) == 64 and
                    all(char in "0123456789abcdef" for char in value), "Invalid source audit fingerprint")
        require(isinstance(audit["changed_files"], list) and
                all(isinstance(name, str) for name in audit["changed_files"]) and
                set(audit["changed_files"]) <= set(EXPORT_ADAPTER_FILES) and
                len(audit["changed_files"]) == len(set(audit["changed_files"])) and
                type(audit["unchanged_files"]) is int and audit["unchanged_files"] > 0 and
                audit["unchanged_inference_functions"] == ["predict", "predict_one"],
                "Invalid export compatibility evidence")
    else:
        require(plan["schema_version"] != 2, "Legacy audited plan requires its source audit")
    if plan["schema_version"] == 3:
        require(plan["candidate_policy"] == INDEPENDENT_POLICY, "Unknown independent-candidate policy")
        report_sha = plan["validation_recheck_sha256"]
        require(isinstance(report_sha, str) and len(report_sha) == 64 and
                all(c in "0123456789abcdef" for c in report_sha), "Invalid recheck fingerprint")
        report = plan["validation_recheck"]
        audit = plan["training_source_audit"]
        validate_recheck(report, checkpoint_sha=plan["checkpoint_sha256"],
                         selection_sha=plan["selection_report_sha256"],
                         training_sha=audit["training_code_sha256"] if audit else plan["code_sha256"])
        require(report["markers"] == plan["markers"] and report["output"] == plan["output"],
                "Plan differs from the corrected Val recipe")
    if plan["schema_version"] == 4:
        require(plan["candidate_policy"] == INDEPENDENT_POLICY, "Unknown independent-candidate policy")
        selection = plan["validation_selection"]
        validate_native_selection(selection)
        raw = (json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        require(hashlib.sha256(raw).hexdigest() == plan["selection_report_sha256"], "Embedded selection changed")
        require(all(selection[key] == plan[key] for key in ("checkpoint_sha256", "markers", "output")),
                "Plan differs from native Val selection")
    validate_model(plan["model"])
    manifest = validate_manifest(read_json(manifest_path), "test")
    expected_outputs(manifest, plan["markers"], plan["output"])
    return plan, manifest

