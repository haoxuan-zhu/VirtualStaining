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
FULL_REFIT_POLICY = "predeclared_final_epoch_ema_no_validation"
RETAINED_REFIT_POLICY = "user_requested_retained_ema_no_validation"
NONBLACK_PROFILE = "gaussian11_sigma1p5_population_clipped_nonblack_gt_proxy_v3"
NONBLACK_POLICY = {"source": "ground_truth", "representation": "decoded_rgb_uint8",
                   "predicate": "all_channels_all_pixels_equal_zero", "threshold": 0}


def validate_refit_completion(record):
    """A completed fixed-budget refit is explicitly not a held-out score."""
    keys(record, ("policy", "authorization", "epoch", "schedule_epochs", "kind",
                  "optimizer_steps", "steps_per_epoch", "train_samples", "validation",
                  "former_validation_used_for_training", "test_used", "checkpoint_sha256",
                  "configuration_sha256", "training_code_sha256", "train_manifest_sha256",
                  "development_train_sha256", "development_val_sha256", "completion_sha256",
                  "epoch_evidence_sha256", "markers", "output"), "Fixed refit completion")
    require(record['policy'] == FULL_REFIT_POLICY and
            record['authorization'] == 'user_20261031_full_from_public' and
            record['kind'] == 'ema', 'Unknown fixed-refit authorization or selection')
    require(record['validation'] is None and record['test_used'] is False and
            record['former_validation_used_for_training'] is True,
            'Refit cannot claim independent validation or use Test')
    for name in ('epoch', 'schedule_epochs', 'optimizer_steps', 'steps_per_epoch', 'train_samples'):
        require(type(record[name]) is int and record[name] > 0, 'Invalid fixed-refit budget')
    require(record['epoch'] <= record['schedule_epochs'] and
            record['optimizer_steps'] == record['epoch'] * record['steps_per_epoch'], 'Incomplete refit budget')
    for name, value in record.items():
        if name.endswith('_sha256'):
            require(isinstance(value, str) and len(value) == 64 and
                    all(c in '0123456789abcdef' for c in value), 'Invalid refit source identity')
    validate_markers(record['markers'])
    require(all(len(v) == 1 for v in record['markers'].values()), 'Refit requires one target per organ')
    validate_output(record['output'])


def audit_full_refit_run(phase_dir, checkpoint_sha):
    """Check every completed epoch and merged manifest without reading images."""
    from collections import Counter
    from .configuration import load_config
    phase = Path(phase_dir)
    config = load_config(phase / 'config.json', execution=True)
    require('full_refit' in config, 'Expected an explicitly registered full refit')
    ref = config['full_refit']
    source = read_json(phase / 'provenance.json')
    complete = read_json(phase / 'complete.json')
    settings = config['phases']['direct']
    require(source['configuration_sha256'] == sha256(phase / 'config.json') and
            source['full_refit'] == ref and source['initialization'] == config['initialization'] and
            source['phase'] == 'direct' and source['stage'] == STAGE and source['root_seed'] == SEED,
            'Full-refit source/configuration mismatch')
    require(source['validation'] is None and source['validation_manifest_sha256'] is None and
            source['validation_counts'] is None and source['test_used_for_training'] is False and
            source['former_validation_used_for_training'] is True and
            source['selection_policy'] == FULL_REFIT_POLICY and source['output'] == config['output'],
            'Invalid full-refit data/selection provenance')
    require(not (phase / 'selection.json').exists() and not (phase / 'best.pt').exists(),
            'Full refit cannot carry held-out best/selection artifacts')
    manifest_path = phase / 'full-training-manifest.json'
    require(sha256(manifest_path) == source['train_manifest_sha256'], 'Merged manifest changed')
    manifest = validate_manifest(read_json(manifest_path), 'train')
    count = len(manifest['samples'])
    require(count == ref['total_samples'] == source['train_samples'], 'Incomplete refit data')
    buckets = Counter()
    for row in manifest['samples']:
        require(set(row['targets']) == set(ref['fixed_markers'][row['organ']]), 'Refit supervision changed')
        for name in (row['input'], *row['targets'].values()):
            require('test' not in [part.lower() for part in Path(name).parts], 'Test path in refit data')
        for marker in row['targets']:
            buckets[marker, row['width'], row['height']] += 1
    require(set(settings['markers']) == {key[0] for key in buckets} == set(source['phase_markers']),
            'Refit target subset changed')
    batch, accumulation = settings['batch_size'], settings['accumulation']
    batches = sum((n + batch - 1) // batch for n in buckets.values())
    steps = (batches + accumulation - 1) // accumulation
    epoch = ref['export_epoch']
    require(complete['phase'] == 'direct' and complete['completed_epochs'] == epoch and
            complete['schedule_epochs'] == settings['schedule_epochs'] and
            complete['optimizer_steps'] == complete['ema_updates'] == epoch * steps and
            complete['train_samples'] == count and complete['validation'] is None and
            complete['selection_policy'] == FULL_REFIT_POLICY and complete['test_used'] is False and
            complete['checkpoint'] == 'final-ema.pt' and complete['checkpoint_sha256'] == checkpoint_sha,
            'Incomplete or mismatched final-refit completion')
    names = [f'epoch-{e:03d}.json' for e in range(1, epoch + 1)]
    require(sorted(p.name for p in phase.glob('epoch-*.json')) == names, 'Missing or extra refit epochs')
    evidence = hashlib.sha256()
    for e, name in enumerate(names, 1):
        row = read_json(phase / name)
        require(row['epoch'] == e and row['optimizer_steps'] == row['ema_updates'] == e * steps and
                row['trained_tasks'] == count and row['dropped_tasks'] == 0 and
                row['validation'] is None and row['best_score'] is None and row['best_epoch'] is None and
                row['selection_policy'] == FULL_REFIT_POLICY, 'Incomplete refit epoch or held-out selection')
        finite_number(row['mean_training_loss'], 0, float('inf'), 'Training loss')
        evidence.update(name.encode('utf-8'))
        evidence.update(sha256(phase / name).encode('ascii'))
    record = dict(policy=FULL_REFIT_POLICY, authorization=ref['authorization'], epoch=epoch,
                  schedule_epochs=settings['schedule_epochs'], kind='ema', optimizer_steps=epoch * steps,
                  steps_per_epoch=steps, train_samples=count, validation=None,
                  former_validation_used_for_training=True, test_used=False, checkpoint_sha256=checkpoint_sha,
                  configuration_sha256=source['configuration_sha256'], training_code_sha256=source['code_sha256'],
                  train_manifest_sha256=source['train_manifest_sha256'],
                  development_train_sha256=ref['development_train_sha256'],
                  development_val_sha256=ref['development_val_sha256'],
                  completion_sha256=sha256(phase / 'complete.json'), epoch_evidence_sha256=evidence.hexdigest(),
                  markers=ref['fixed_markers'], output=config['output'])
    validate_refit_completion(record)
    return record, source, config


def validate_retained_refit(record, completion):
    keys(record, ('epoch', 'kind', 'optimizer_steps', 'checkpoint_sha256', 'receipt_sha256',
                  'retention_plan_sha256', 'retained_epochs', 'authorization', 'validation',
                  'test_used_for_selection'), 'Retained full-refit checkpoint')
    epochs = record['retained_epochs']
    require(isinstance(epochs, list) and epochs and
            all(type(e) is int and 0 < e <= completion['epoch'] for e in epochs) and
            epochs == sorted(set(epochs)), 'Invalid retained epoch list')
    require(type(record['epoch']) is int and record['epoch'] in epochs and
            record['epoch'] < completion['epoch'] and record['kind'] == 'ema' and
            record['optimizer_steps'] == record['epoch'] * completion['steps_per_epoch'],
            'Retained checkpoint budget mismatch')
    require(isinstance(record['authorization'], str) and record['authorization'].strip() and
            record['validation'] is None and record['test_used_for_selection'] is False,
            'Retained export cannot claim validation or Test selection')
    for name in ('checkpoint_sha256', 'receipt_sha256', 'retention_plan_sha256'):
        value = record[name]
        require(isinstance(value, str) and len(value) == 64 and
                all(c in '0123456789abcdef' for c in value), 'Invalid retention identity')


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
        # Recent training bundles also carry the public-initializer helper,
        # which predates its inclusion in the core fingerprint. Audit its bytes
        # separately without reinterpreting historical checkpoint fingerprints.
        extras = source_names - set(current)
        require(set(current) <= source_names and extras <= {'convnext_public.py'},
                "Training/execution source member sets differ")
        for name in extras:
            require(archive.getinfo(prefix + name).file_size <= 2 * 1024**2 and
                    archive.read(prefix + name).replace(b'\r\n', b'\n') ==
                    (folder.parent / name).read_bytes().replace(b'\r\n', b'\n'),
                    'Public initialization helper changed outside export entrypoints')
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
            plan["schema_version"] in (1, 2, 3, 4, 5, 6), "Unknown frozen plan schema")
    extra = () if plan["schema_version"] == 1 else ("training_source_audit",)
    if plan["schema_version"] == 3:
        extra += ("candidate_policy", "validation_recheck", "validation_recheck_sha256")
    if plan["schema_version"] == 4:
        extra += ("candidate_policy", "validation_selection")
    if plan["schema_version"] in (5, 6):
        extra += ("candidate_policy", "refit_completion", "refit_completion_sha256")
    if plan["schema_version"] == 6:
        extra += ("retained_checkpoint",)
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
    if plan["schema_version"] in (5, 6):
        policy = RETAINED_REFIT_POLICY if plan['schema_version'] == 6 else FULL_REFIT_POLICY
        require(plan['candidate_policy'] == policy and plan['selection_report_sha256'] is None,
                'Full refit must not claim a Val selection report')
        record = plan['refit_completion']
        validate_refit_completion(record)
        raw = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        require(hashlib.sha256(raw).hexdigest() == plan['refit_completion_sha256'], 'Refit completion changed')
        require(all(record[k] == plan[k] for k in ('markers', 'output')),
                'Plan differs from registered refit')
        if plan['schema_version'] == 6:
            validate_retained_refit(plan['retained_checkpoint'], record)
            require(plan['retained_checkpoint']['checkpoint_sha256'] == plan['checkpoint_sha256'],
                    'Plan differs from retained checkpoint')
        else:
            require(record['checkpoint_sha256'] == plan['checkpoint_sha256'], 'Final checkpoint changed')
        audit = plan['training_source_audit']
        require(record['training_code_sha256'] == (audit['training_code_sha256'] if audit else plan['code_sha256']),
                'Refit execution source changed')
    validate_model(plan["model"])
    manifest = validate_manifest(read_json(manifest_path), "test")
    expected_outputs(manifest, plan["markers"], plan["output"])
    return plan, manifest

