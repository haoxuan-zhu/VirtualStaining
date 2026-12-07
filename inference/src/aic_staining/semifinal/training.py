"""Explicit training phases, independent Val selection and epoch resume."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
from aic_staining.metrics import GaussianSSIM
from aic_staining.optimization import (build_scaled_adamw, scaled_cosine_scheduler,
                                      scaled_smooth_step_scheduler, optimizer_group_summary)
from .checkpoint import load_checkpoint, save_checkpoint
from .configuration import initializer_path, load_config, validation_due
from .contracts import MARKERS, METRIC_PROFILE, ORGANS, SEED, STAGE, code_fingerprint, read_json, require, sha256, write_json
from .data import NativeTaskDataset, epoch_loader, prepare_batch, preflight, task_batches
from .evaluation import evaluate
from .image_io import seed_task
from .model import SingleImageMarkerNet
from .objective import training_loss, organ_loss_scales
from .runtime import StepEMA, atomic_torch_save, capture_rng, configure_runtime, gradients_finite, preserved_rng, restore_rng


def _replace_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _publish_best(run_dir, expected_sha, selection):
    """The atomically committed training state is authoritative after a crash."""
    if expected_sha is None:
        return
    best, pending = run_dir / "best.pt", run_dir / "best.pending.pt"
    require(selection["checkpoint_sha256"] == expected_sha, "Recovery selection/checkpoint mismatch")
    if not best.is_file() or sha256(best) != expected_sha:
        require(pending.is_file() and sha256(pending) == expected_sha, "Committed best checkpoint is missing/changed")
        pending.replace(best)
    elif pending.exists():
        # A crash before state commit may leave a newer, uncommitted candidate.
        pending.unlink()
    _replace_json(run_dir / "selection.json", selection)


def _initialize(model, config, config_path, initialize_from, phase, provenance):
    if 'dapi_pretraining' in config:
        from .dapi_mim import load_dapi_encoder
        require(initialize_from is None and phase == 'direct', 'DAPI encoder is declared in config')
        return load_dapi_encoder(model, config, config_path, provenance['train_manifest_sha256'],
                                 provenance['train_dapi_images_sha256'])
    if 'refinement' in config:
        from .refinement import initialize_refinement
        require(initialize_from is None and phase == 'direct', 'Refinement parent is declared in config')
        return initialize_refinement(model, config, config_path, provenance)
    if phase == "specialize":
        require(initialize_from is not None, "Specialization requires this stage's pretrain-final.pt")
    if initialize_from is not None:
        require(phase == "specialize", "Only specialization accepts a task initialization")
        parent, metadata = load_checkpoint(initialize_from)
        require(metadata["model"] == config["model"], "Initialization architecture differs")
        source = metadata["provenance"]
        require(source.get("phase") == "pretrain" and source.get("phase_complete") is True and
                source.get("kind") == "raw", "Use the completed current-stage RAW pretraining export")
        for key in ("train_manifest_sha256", "validation_manifest_sha256", "train_images_sha256", "val_images_sha256"):
            require(source.get(key) == provenance[key], "Pretraining and specialization must use identical Train/Val data")
        require(source.get("code_sha256") == provenance["code_sha256"], "Initialization code differs")
        model.load_state_dict(parent.state_dict(), strict=True)
        del parent
        return {"kind": "semifinal_pretrain", "sha256": sha256(initialize_from), "provenance": source}
    init = config["initialization"]
    path = initializer_path(config_path, init["path"])
    model.load_public_encoder(path, init["sha256"])
    return copy.deepcopy(init)


def train(config_path, train_path, val_path, input_root, run_dir, device="cpu", *,
          phase="specialize", initialize_from=None, resume=False):
    config = load_config(config_path, execution=not resume)
    require(phase in config["phases"], "Unknown phase")
    settings = config["phases"][phase]
    train_manifest, val_manifest = read_json(train_path), read_json(val_path)
    images = preflight(train_manifest, val_manifest, input_root, settings["markers"],
                       allowed_markers=config["data"]["markers"])
    full_refit = 'full_refit' in config
    if full_refit:
        from .full_refit import merge_development_manifests, manifest_bytes
        require(phase == 'direct' and initialize_from is None, 'Final refit requires fresh public initialization')
        train_manifest, refit_provenance = merge_development_manifests(config, train_path, val_path)
    organ_scales = organ_loss_scales(train_manifest, settings["markers"], config["data"].get("organ_loss_weights"))
    device = configure_runtime(device)
    require(not config["training"]["bf16"] or device.type == "cuda", "bf16 recipe needs CUDA; explicitly use bf16=false for CPU checks")
    if device.type == "cuda" and config["training"]["bf16"]:
        require(torch.cuda.is_bf16_supported(), "This device does not support BF16")
    run_dir = Path(run_dir)
    require(run_dir.is_dir() if resume else not run_dir.exists(), "Use a new run directory, or --resume an existing run")
    provenance = dict(stage=STAGE, phase=phase, train_manifest_sha256=sha256(train_path),
        validation_manifest_sha256=sha256(val_path), configuration_sha256=sha256(config_path),
        code_sha256=code_fingerprint(), train_source=train_manifest["source"], val_source=val_manifest["source"],
        root_seed=SEED, shuffle_seed="2026 + epoch", inference_seed="2026 per sample + marker",
        output=config["output"], validation=config["validation"], phase_markers=settings["markers"],
        validation_counts={o: sum(r["organ"] == o for r in val_manifest["samples"]) for o in ORGANS}, **images)
    if full_refit:
        provenance.update(refit_provenance)
        provenance['development_image_fingerprints'] = images
        for name in images:
            provenance.pop(name, None)
        provenance.pop('val_source', None)
    if organ_scales is not None:
        provenance["organ_loss_scales"] = organ_scales
    seed_task(device)
    model = SingleImageMarkerNet(config["model"])
    if not resume:
        provenance["initialization"] = _initialize(model, config, config_path, initialize_from, phase, provenance)
    model.to(device)
    sam = config['training'].get('sam')
    if sam:
        from .sam import sam_backward, validate_sam_model
        validate_sam_model(model)
    optimizer = build_scaled_adamw(model, config["optimizer"])
    steps_per_epoch = None
    if full_refit:
        first_batches, dropped = task_batches(train_manifest, settings['batch_size'], 1, settings['markers'], False)
        steps_per_epoch = (len(first_batches) + settings['accumulation'] - 1) // settings['accumulation']
        require(dropped == 0, 'Final refit must not drop tasks')
        scheduler = scaled_smooth_step_scheduler(optimizer, epochs=settings['schedule_epochs'],
                                                steps_per_epoch=steps_per_epoch, settings=config['optimizer'])
    else:
        scheduler = scaled_cosine_scheduler(optimizer, epochs=settings["schedule_epochs"], settings=config["optimizer"])
    runtime = config.get('runtime', {})
    ema = StepEMA(model, config["training"]["ema_decay"], foreach=runtime.get('foreach_ema', False))
    metric = GaussianSSIM().to(device)
    start_epoch, steps, best_score, best_epoch = 1, 0, None, None
    selection = None
    if resume:
        require(initialize_from is None, "Resume restores initialization; do not also supply --initialize-from")
        recovery = torch.load(run_dir / "training-state.pt", map_location="cpu", weights_only=True)
        require(recovery["stage"] == STAGE and recovery["config"] == config and recovery["phase"] == phase,
                "Recovery recipe/stage/phase mismatch")
        for key, value in provenance.items():
            require(recovery["provenance"].get(key) == value, f"Recovery provenance changed: {key}")
        require(recovery["device_type"] == device.type and recovery["torch_version"] == str(torch.__version__),
                "Exact resume requires the same device type and torch version")
        model.load_state_dict(recovery["model"], strict=True)
        ema.model.load_state_dict(recovery["ema"], strict=True)
        optimizer.load_state_dict(recovery["optimizer"])
        scheduler.load_state_dict(recovery["scheduler"])
        steps, ema.updates = recovery["steps"], recovery["ema_updates"]
        start_epoch = recovery["epoch"] + 1
        best_score, best_epoch, provenance = recovery["best_score"], recovery["best_epoch"], recovery["provenance"]
        selection = recovery["best_selection"]
        if best_score is not None:
            _publish_best(run_dir, recovery["best_checkpoint_sha256"], selection)
        elif (run_dir / "best.pending.pt").exists():
            (run_dir / "best.pending.pt").unlink()
        restore_rng(recovery["rng"])
        del recovery
    else:
        run_dir.mkdir(parents=True)
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "provenance.json", provenance)
        write_json(run_dir / "optimizer-groups.json", optimizer_group_summary(optimizer))
        if full_refit:
            (run_dir / 'full-training-manifest.json').write_bytes(manifest_bytes(train_manifest))
    if full_refit:
        require(sha256(run_dir / 'full-training-manifest.json') == provenance['train_manifest_sha256'],
                'Saved full-training manifest changed')
    stop = settings["stop_after_epoch"]
    teachers = []
    if 'refinement' in config:
        from .refinement import load_teachers, teacher_loss, stop_reason
        with preserved_rng(device):
            teachers = load_teachers(config, config_path, provenance, device)
    if runtime.get('compile_train'):
        require(device.type == 'cuda', 'Compiled training requires CUDA')
        model.enable_training_compilation()
        for teacher in teachers:
            teacher.enable_training_compilation()
    completed_epochs, termination = start_epoch - 1, 'budget_complete'
    require(start_epoch <= stop + 1, "Recovery epoch exceeds phase budget")
    dataset = NativeTaskDataset(train_manifest, input_root, settings["markers"], config["loader"]["preload"])
    for epoch in range(start_epoch, stop + 1):
        epoch_started = time.monotonic()
        model.train()
        best_changed = False
        batches, dropped = task_batches(train_manifest, settings["batch_size"], epoch,
                                         settings["markers"], config["data"]["drop_last"])
        accumulation = settings["accumulation"]
        if config["data"]["drop_last"]:
            usable = len(batches) // accumulation * accumulation
            dropped += sum(len(batch) for batch in batches[usable:])
            batches = batches[:usable]
        require(batches, "No complete training update; inspect manifest/batch/accumulation")
        loader = iter(epoch_loader(dataset, batches, config["loader"], device, epoch))
        losses, components, counts = [], {}, 0
        epoch_lrs = optimizer_group_summary(optimizer)
        def progress(status, completed=0, **extra):
            report = dict(phase=phase, epoch=epoch, status=status, optimizer_steps=steps,
                          completed_batches=completed, total_batches=len(batches),
                          elapsed_seconds=time.monotonic() - epoch_started, **extra)
            _replace_json(run_dir / "progress.json", report)
            print(json.dumps(report, allow_nan=False), flush=True)
        progress("training")
        for group_start in range(0, len(batches), accumulation):
            if runtime.get('compile_train'):
                torch.compiler.cudagraph_mark_step_begin()
            group = batches[group_start:group_start + accumulation]
            samples_in_update = sum(map(len, group))
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                inputs, targets, marker = prepare_batch(next(loader), device, config["data"])
                weights = None if organ_scales is None else [organ_scales[row["organ"]] for row, _ in batch]
                def loss_for_batch():
                    if sam and runtime.get('compile_train'):
                        torch.compiler.cudagraph_mark_step_begin()
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["training"]["bf16"]):
                        outputs = model(inputs, MARKERS.index(marker), return_auxiliary=True)
                    value, detail = training_loss(outputs, targets, marker, settings["loss"], metric,
                                                  model.support_threshold, weights)
                    if teachers:
                        distillation = teacher_loss(outputs, inputs, marker, teachers, weights, config['training']['bf16'])
                        value = value + config['refinement']['weight'] * distillation
                        detail['distillation'] = float(distillation.detach())
                    return value, detail
                if sam:
                    loss, detail = sam_backward(model, optimizer, loss_for_batch, device, sam['rho'])
                else:
                    loss, detail = loss_for_batch()
                    require(torch.isfinite(loss).item(), "Non-finite loss")
                    (loss * len(batch) / samples_in_update).backward()
                losses.append(float(loss.detach()) * len(batch))
                counts += len(batch)
                for name, value in detail.items():
                    components[name] = components.get(name, 0.) + value * len(batch)
            clip = config["training"]["gradient_clip_norm"]
            if clip is not None:
                # This norm check already rejects every NaN/Inf gradient.
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
            else:
                require(gradients_finite(model), 'Non-finite gradients')
            optimizer.step()
            ema.update(model)
            steps += 1
            if full_refit:
                scheduler.step()
            completed = min(group_start + accumulation, len(batches))
            if group_start == 0 or steps % 100 == 0 or completed == len(batches):
                progress("training", completed, mean_loss=sum(losses) / counts)
        if not full_refit:
            scheduler.step()
        else:
            require(counts == config['full_refit']['total_samples'] and dropped == 0 and
                    steps == epoch * steps_per_epoch == ema.updates,
                    'Final refit did not complete every task/update')
        candidates = {}
        if not full_refit and validation_due(config['training'], epoch, stop):
            with preserved_rng(device):
                for kind in config["validation"]["candidate_weights"]:
                    progress("validation", len(batches), weights=kind)
                    candidate = model if kind == "raw" else ema.model
                    result = evaluate(candidate, val_manifest, input_root, config["output"],
                                      config["validation"], device, settings["markers"],
                                      workers=runtime.get('validation_workers', 1))
                    candidates[kind] = result
                    if best_score is None or result["score"] > best_score:
                        pending = run_dir / "best.pending.pt"
                        # Only this process's incomplete write can be replaced on recovery.
                        if pending.exists():
                            pending.unlink()
                        save_checkpoint(pending, candidate, config["model"],
                                        dict(provenance, epoch=epoch, kind=kind, phase_complete=epoch == stop), steps)
                        best_changed = True
                        best_score, best_epoch = result["score"], epoch
                        selection = dict(schema_version=1 if config["validation"]["metric_profile"] == METRIC_PROFILE else 2,
                            split="val", seed=SEED,
                            checkpoint_sha256=sha256(pending),
                            validation_manifest_sha256=sha256(val_path), metric_profile=config["validation"]["metric_profile"],
                            output=config["output"], markers=result["markers"], per_organ=result["per_organ"])
        if epoch in config["training"]["retain_epochs"]:
            for kind, candidate in (("raw", model), ("ema", ema.model)):
                path = run_dir / f"{kind}-e{epoch:03d}.pt"
                if not path.exists():
                    save_checkpoint(path, candidate, config["model"], dict(provenance, epoch=epoch,
                                    kind=kind, phase_complete=epoch == stop), steps)
        record = dict(epoch=epoch, optimizer_steps=steps, ema_updates=ema.updates, trained_tasks=counts,
            dropped_tasks=dropped, mean_training_loss=sum(losses) / counts,
            losses={name: value / counts for name, value in components.items()},
            learning_rates=epoch_lrs, validation=candidates, best_score=best_score, best_epoch=best_epoch)
        if full_refit:
            record.update(learning_rates_next=optimizer_group_summary(optimizer),
                          selection_policy=provenance['selection_policy'], validation=None)
        _replace_json(run_dir / f"epoch-{epoch:03d}.json", record)
        progress("saving", len(batches), best_score=best_score)
        best_sha = sha256(run_dir / ("best.pending.pt" if best_changed else "best.pt")) if best_score is not None else None
        atomic_torch_save(dict(stage=STAGE, phase=phase, epoch=epoch, steps=steps, ema_updates=ema.updates,
            config=config, provenance=provenance, model=model.state_dict(), ema=ema.model.state_dict(),
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=capture_rng(device),
            best_score=best_score, best_epoch=best_epoch, device_type=device.type, torch_version=str(torch.__version__),
            best_checkpoint_sha256=best_sha, best_selection=selection),
            run_dir / "training-state.pt")
        _publish_best(run_dir, best_sha, selection)
        progress("epoch_complete", len(batches), best_score=best_score)
        completed_epochs = epoch
        if 'refinement' in config:
            reason = stop_reason(config['refinement'], epoch, best_score, best_epoch)
            if reason:
                termination = reason
                break
    if phase == "pretrain":
        final_path = run_dir / "pretrain-final.pt"
        if not final_path.exists():
            save_checkpoint(final_path, model, config["model"],
                            dict(provenance, epoch=stop, kind="raw", phase_complete=True), steps)
    if full_refit:
        from .checkpoint import state_sha
        require(completed_epochs == stop and steps == stop * steps_per_epoch == ema.updates,
                'Incomplete final-refit budget')
        final_path = run_dir / 'final-ema.pt'
        final_provenance = dict(provenance, epoch=stop, kind='ema', phase_complete=True)
        if not final_path.exists():
            save_checkpoint(final_path, ema.model, config['model'], final_provenance, steps)
        else:
            saved, metadata = load_checkpoint(final_path)
            require(metadata['provenance'] == final_provenance and metadata['training_steps'] == steps and
                    state_sha(saved) == state_sha(ema.model), 'Existing final export differs from recovered EMA')
        final = dict(phase=phase, completed_epochs=completed_epochs, schedule_epochs=settings['schedule_epochs'],
                     optimizer_steps=steps, ema_updates=ema.updates, validation=None,
                     selection_policy=provenance['selection_policy'], checkpoint='final-ema.pt',
                     checkpoint_sha256=sha256(final_path), train_samples=config['full_refit']['total_samples'],
                     test_used=False)
        _replace_json(run_dir / 'complete.json', final)
        return final
    final = dict(phase=phase, completed_epochs=completed_epochs, schedule_epochs=settings["schedule_epochs"],
                 optimizer_steps=steps, best_score=best_score, best_epoch=best_epoch,
                 checkpoint_sha256=sha256(run_dir / "best.pt"), test_used=False)
    if 'refinement' in config:
        final.update(termination=termination, parent_score=config['refinement']['baseline_score'],
                     improved_over_parent=best_score > config['refinement']['baseline_score'])
    _replace_json(run_dir / "complete.json", final)
    return final
