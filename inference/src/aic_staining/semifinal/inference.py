from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import platform
import uuid
import zipfile
import torch

from .checkpoint import load_checkpoint, state_sha
from .contracts import (MARKERS, ORGANS, SEED, STAGE, METRIC_PROFILE, code_fingerprint,
                        expected_outputs, finite_number, inside, keys, output_name, read_json,
                        require, sha256, validate_manifest, validate_markers, validate_output, write_json)
from .image_io import check_encoded, encode_prediction, read_luminance, seed_task

from .plans import INDEPENDENT_POLICY, NONBLACK_PROFILE, read_plan, validate_recheck, audit_training_source, validate_native_selection
from .plans import FULL_REFIT_POLICY, RETAINED_REFIT_POLICY, audit_full_refit_run, validate_retained_refit

# Project-relative ledger independent of plan/run filenames. Preserve it when
# moving the project. It is committed before reading Test pixels or forwarding.
TEST_LOCK_PATH = Path(__file__).resolve().parents[3] / "outputs/semifinal/test-inference-lock.json"


def _test_identity(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _check_test_lock(plan):
    if plan.get("schema_version") in (3, 4, 5, 6):
        policy = {5: FULL_REFIT_POLICY, 6: RETAINED_REFIT_POLICY}.get(plan['schema_version'], INDEPENDENT_POLICY)
        require(plan.get("candidate_policy") == policy, "Unknown candidate policy")
        path = TEST_LOCK_PATH.parent / "candidate-plans" / (_test_identity(plan) + ".json")
        if path.exists():
            require(read_json(path) == {"schema_version": 3, "stage": STAGE, "plan": plan},
                    "Registered candidate evidence changed")
        return
    if TEST_LOCK_PATH.exists():
        ledger = read_json(TEST_LOCK_PATH)
        if ledger.get("schema_version") == 2:
            keys(ledger, ("schema_version", "stage", "plans"), "Pre-registered Test candidate set")
            require(ledger["stage"] == STAGE and isinstance(ledger["plans"], list) and
                    len(ledger["plans"]) == 2, "Invalid pre-registered Test candidate set")
            identities = {_test_identity(item) for item in ledger["plans"]}
            require(len(identities) == 2 and _test_identity(plan) in identities,
                    "Official Test inference is already locked to another plan; Test-driven reselection is forbidden")
        else:
            require(ledger == {"stage": STAGE, "plan_identity": _test_identity(plan)},
                    "Official Test inference is already locked to another plan; Test-driven reselection is forbidden")


def _commit_test_ledger(ledger, path=None):
    """Publish a complete ledger exclusively; crashes never expose half-written JSON."""
    path = TEST_LOCK_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(ledger, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic no-replace, including concurrent attempts.
    finally:
        temporary.unlink(missing_ok=True)


def _lock_test_plan(plan):
    if plan.get("schema_version") in (3, 4, 5, 6):
        _check_test_lock(plan)
        path = TEST_LOCK_PATH.parent / "candidate-plans" / (_test_identity(plan) + ".json")
        try:
            _commit_test_ledger({"schema_version": 3, "stage": STAGE, "plan": plan}, path)
        except FileExistsError:
            _check_test_lock(plan)
        return
    try:
        _commit_test_ledger({"stage": STAGE, "plan_identity": _test_identity(plan)})
    except FileExistsError:
        _check_test_lock(plan)


def register_test_plans(plan_paths, manifest_path):
    """Commit both independent candidates before either sees official Test pixels."""
    require(len(plan_paths) == 2, "Pre-register exactly two independent candidate plans")
    plans = [read_plan(path, manifest_path)[0] for path in plan_paths]
    require(len({plan["checkpoint_sha256"] for plan in plans}) == 2, "Candidates must use different checkpoints")
    require(plans[0]["model"] == plans[1]["model"], "The two candidates must use the same complete architecture")
    ledger = dict(schema_version=2, stage=STAGE, plans=sorted(plans, key=_test_identity))
    try:
        _commit_test_ledger(ledger)
    except FileExistsError:
        require(read_json(TEST_LOCK_PATH) == ledger,
                "Test candidates are already locked; cannot add, replace or expand plans")
    return dict(registered=2, plan_identities=[_test_identity(plan) for plan in ledger["plans"]])




def freeze_plan(checkpoint, manifest_path, selection_path, plan_path, *, training_source=None,
                validation_recheck=None):
    """Record each candidate before its Test inference; preserve all prior plans."""
    require(not Path(plan_path).exists(), "Frozen plan already exists; refusing to overwrite")
    manifest = validate_manifest(read_json(manifest_path), "test")
    selection = read_json(selection_path)
    native = selection.get("schema_version") == 2
    if native:
        validate_native_selection(selection)
        require(validation_recheck is None, "Native nonblack selection must not receive a legacy recheck")
    keys(selection, ("schema_version", "split", "seed", "checkpoint_sha256", "validation_manifest_sha256",
                     "metric_profile", "output", "markers", "per_organ"), "Val selection report")
    require(selection["schema_version"] in (1, 2) and selection["split"] == "val" and
            type(selection["seed"]) is int and selection["seed"] == SEED, "Selection must come from seed-2026 Val")
    require(selection["metric_profile"] == (NONBLACK_PROFILE if native else METRIC_PROFILE), "Unrecognized local metric profile")
    require(selection["checkpoint_sha256"] == sha256(checkpoint), "Val report is for another checkpoint")
    require(isinstance(selection["validation_manifest_sha256"], str) and
            len(selection["validation_manifest_sha256"]) == 64, "Missing Val manifest identity")
    validate_markers(selection["markers"])
    validate_output(selection["output"])
    keys(selection["per_organ"], ORGANS, "Val organ scores")
    for organ in ORGANS:
        scores = selection["per_organ"][organ]
        require(isinstance(scores, dict) and scores and set(scores) <= set(MARKERS), "Invalid Val marker scores")
        for marker, item in scores.items():
            keys(item, ("score", "count") + (("total", "excluded", "full_sample_score") if native else ()), "Val marker score")
            finite_number(item["score"], 0, 1, "Val score")
            require(type(item["count"]) is int and item["count"] > 0, "Val report has no samples")
        require(set(selection["markers"][organ]) <= set(scores), "Selected marker was not evaluated on Val")
    _, metadata = load_checkpoint(checkpoint)
    provenance = metadata["provenance"]
    require(selection["metric_profile"] == provenance["validation"]["metric_profile"],
            "Checkpoint selection metric differs from training")
    require(provenance.get("phase") in ("direct", "pretrain", "specialize"), "Unknown semifinal training phase")
    source_audit = None
    if training_source is not None:
        source_audit = audit_training_source(training_source, provenance.get("code_sha256"))
    else:
        require(provenance.get("code_sha256") == code_fingerprint(),
                "Checkpoint execution code has changed; provide the preserved training source for an export audit")
    require(provenance.get("output") == selection["output"], "Output encoding differs from validated training recipe")
    require(provenance.get("validation_manifest_sha256") == selection["validation_manifest_sha256"],
            "Checkpoint and selection report use different Val data")
    from .evaluation import select_markers
    selected, _ = select_markers(selection["per_organ"], provenance["validation"])
    require(selected == selection["markers"], "Marker selection differs from the registered Val policy")
    for organ, scores in selection["per_organ"].items():
        require(set(scores) <= set(provenance["phase_markers"]), "Validation includes an untrained marker")
        require(all(item["total" if native else "count"] == provenance["validation_counts"][organ] for item in scores.values()),
                "Val report does not cover all images of an organ")
    plan = dict(schema_version=1, stage=STAGE, seed=SEED, checkpoint_sha256=sha256(checkpoint),
                model=metadata["model"], manifest_sha256=sha256(manifest_path),
                selection_report_sha256=sha256(selection_path), markers=selection["markers"],
                output=selection["output"], code_sha256=code_fingerprint())
    if source_audit is not None:
        plan.update(schema_version=2, training_source_audit=source_audit)
    if native:
        plan.update(schema_version=4, training_source_audit=source_audit,
                    candidate_policy=INDEPENDENT_POLICY, validation_selection=selection)
    if validation_recheck is not None:
        report = read_json(validation_recheck)
        validate_recheck(report, checkpoint_sha=plan["checkpoint_sha256"],
                         selection_sha=plan["selection_report_sha256"],
                         training_sha=provenance["code_sha256"], selection=selection)
        plan.update(schema_version=3, training_source_audit=source_audit,
                    candidate_policy=INDEPENDENT_POLICY, validation_recheck=report,
                    validation_recheck_sha256=sha256(validation_recheck))
    expected_outputs(manifest, plan["markers"], plan["output"])
    _check_test_lock(plan)
    write_json(plan_path, plan)
    return plan



def freeze_full_refit_plan(phase_dir, manifest_path, plan_path, *, training_source=None):
    """Freeze the predeclared final EMA, with completion evidence and no Val score."""
    require(not Path(plan_path).exists(), 'Frozen plan already exists; refusing to overwrite')
    phase = Path(phase_dir)
    checkpoint = phase / 'final-ema.pt'
    checkpoint_sha = sha256(checkpoint)
    record, provenance, config = audit_full_refit_run(phase, checkpoint_sha)
    model, metadata = load_checkpoint(checkpoint)
    del model
    require(metadata['model'] == config['model'] and
            metadata['training_steps'] == record['optimizer_steps'] and
            metadata['provenance'] == dict(provenance, epoch=record['epoch'], kind='ema', phase_complete=True),
            'Final checkpoint differs from the registered complete refit')
    audit = None
    if training_source is not None:
        audit = audit_training_source(training_source, provenance['code_sha256'])
    else:
        require(provenance['code_sha256'] == code_fingerprint(),
                'Provide the preserved training source for an export audit')
    manifest = validate_manifest(read_json(manifest_path), 'test')
    expected_outputs(manifest, record['markers'], record['output'])
    raw = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    plan = dict(schema_version=5, stage=STAGE, seed=SEED, checkpoint_sha256=checkpoint_sha,
                model=config['model'], manifest_sha256=sha256(manifest_path), selection_report_sha256=None,
                markers=record['markers'], output=record['output'], code_sha256=code_fingerprint(),
                training_source_audit=audit, candidate_policy=FULL_REFIT_POLICY,
                refit_completion=record, refit_completion_sha256=hashlib.sha256(raw).hexdigest())
    _check_test_lock(plan)
    write_json(plan_path, plan)
    require(read_plan(plan_path, manifest_path)[0] == plan, 'Frozen refit plan failed validation')
    return plan


def freeze_retained_refit_plan(phase_dir, checkpoint, retention_plan, receipt_path,
                               manifest_path, plan_path, *, authorization, training_source=None):
    """Export a retained EMA honestly, preserving the completed run's final record."""
    require(not Path(plan_path).exists(), 'Frozen plan already exists; refusing to overwrite')
    phase = Path(phase_dir)
    complete = read_json(phase / 'complete.json')
    record, provenance, config = audit_full_refit_run(phase, complete['checkpoint_sha256'])
    require(sha256(phase / 'final-ema.pt') == record['checkpoint_sha256'], 'Final run asset changed')
    retention, receipt = read_json(retention_plan), read_json(receipt_path)
    require(retention['final_epoch'] == record['epoch'] and
            retention['config_sha256'] == record['configuration_sha256'] and
            retention['code_sha256'] == record['training_code_sha256'], 'Wrong retention run')
    checkpoint_sha = sha256(checkpoint)
    require(receipt['checkpoint_sha256'] == checkpoint_sha and
            receipt['bytes'] == Path(checkpoint).stat().st_size and receipt['tensors_exact'] is True and
            receipt['validation'] is None and receipt['training_modified'] is False and
            receipt['image_inference_run'] is False, 'Retained EMA receipt mismatch')
    retained = dict(epoch=receipt['epoch'], kind=receipt['kind'], optimizer_steps=receipt['optimizer_steps'],
                    checkpoint_sha256=checkpoint_sha, receipt_sha256=sha256(receipt_path),
                    retention_plan_sha256=sha256(retention_plan), retained_epochs=retention['epochs'],
                    authorization=authorization, validation=None, test_used_for_selection=False)
    validate_retained_refit(retained, record)
    model, metadata = load_checkpoint(checkpoint)
    del model
    require(metadata['model'] == config['model'] and metadata['training_steps'] == retained['optimizer_steps'] and
            metadata['provenance'] == dict(provenance, epoch=retained['epoch'], kind='ema', phase_complete=False),
            'Retained checkpoint source or actual updates changed')
    audit = audit_training_source(training_source, provenance['code_sha256']) if training_source else None
    require(audit is not None or provenance['code_sha256'] == code_fingerprint(), 'Preserved source required')
    manifest = validate_manifest(read_json(manifest_path), 'test')
    expected_outputs(manifest, record['markers'], record['output'])
    raw = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    plan = dict(schema_version=6, stage=STAGE, seed=SEED, checkpoint_sha256=checkpoint_sha,
                model=config['model'], manifest_sha256=sha256(manifest_path), selection_report_sha256=None,
                markers=record['markers'], output=record['output'], code_sha256=code_fingerprint(),
                training_source_audit=audit, candidate_policy=RETAINED_REFIT_POLICY,
                refit_completion=record, refit_completion_sha256=hashlib.sha256(raw).hexdigest(),
                retained_checkpoint=retained)
    _check_test_lock(plan)
    write_json(plan_path, plan)
    require(read_plan(plan_path, manifest_path)[0] == plan, 'Retained refit plan failed validation')
    return plan


@torch.inference_mode()
def predict_one(model, image, marker, device):
    require(not model.training and all(not module.training for module in model.modules()), "Model must stay in eval mode")
    require(image.ndim == 3 and image.shape[0] == 1, "Exactly one complete DAPI is required")
    require(marker in MARKERS, "Unknown target marker")
    seed_task(device)
    prediction = model(image.unsqueeze(0).to(device), MARKERS.index(marker))
    require(isinstance(prediction, torch.Tensor) and prediction.shape == (1, *image.shape),
            "Model must return exactly one target image at native size")
    return prediction


def predict(checkpoint, manifest_path, plan_path, input_root, run_dir, device="cpu"):
    from .runtime import configure_runtime
    device = configure_runtime(device)
    plan, manifest = read_plan(plan_path, manifest_path)
    plan_sha = sha256(plan_path)
    require(sha256(checkpoint) == plan["checkpoint_sha256"], "Checkpoint changed after freeze")
    # Check ALL paths before loading a large model or writing any output.
    for row in manifest["samples"]:
        require(inside(input_root, row["input"]).is_file(), f"Missing official input: {row['input']}")
    run_dir = Path(run_dir)
    require(not run_dir.exists(), "Use a new run directory; existing predictions are never overwritten")
    seed_task(device)
    model, metadata = load_checkpoint(checkpoint, device)
    require(metadata["model"] == plan["model"], "Checkpoint model differs from frozen plan")
    initial_state = state_sha(model)
    _lock_test_plan(plan)
    run_dir.mkdir(parents=True)
    hashes, inputs = {}, {}
    for row in manifest["samples"]:
        path = inside(input_root, row["input"])
        input_sha = sha256(path)
        image = read_luminance(path, (row["width"], row["height"]))
        for marker in plan["markers"][row["organ"]]:
            # No organ, filename, previous image, other marker or cached output reaches forward.
            raw = encode_prediction(predict_one(model, image, marker, device), plan["output"])
            check_encoded(raw, (row["width"], row["height"]), plan["output"]["format"])
            name = output_name(row, marker, plan["output"])
            target = inside(run_dir, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
        require(sha256(path) == input_sha, "Input changed during inference")
        inputs[row["input"]] = input_sha
    require(state_sha(model) == initial_state, "Model parameters/buffers changed during inference")
    require(sha256(checkpoint) == plan["checkpoint_sha256"] and sha256(plan_path) == plan_sha and
            sha256(manifest_path) == plan["manifest_sha256"], "Frozen execution inputs changed during inference")
    receipt = dict(stage=STAGE, plan_sha256=plan_sha, checkpoint_sha256=plan["checkpoint_sha256"],
                   manifest_sha256=plan["manifest_sha256"], code_sha256=plan["code_sha256"],
                   model_state_sha256=initial_state, image_sha256=hashes, input_sha256=inputs,
                   batch_size=1, calls=len(hashes), seed_per_task=SEED, tta=False, postprocessing=False,
                   python=platform.python_version(), torch=str(torch.__version__), device=str(device))
    write_json(run_dir / "inference-receipt.json", receipt)
    return receipt
