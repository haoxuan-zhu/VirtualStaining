"""Disposable full-model CUDA probe on real Train samples; never used as initialization."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from aic_staining.metrics import GaussianSSIM
from aic_staining.optimization import (build_scaled_adamw, scaled_cosine_scheduler, scaled_smooth_step_scheduler,
    capture_group_update_probe, group_update_evidence, optimizer_group_summary)
from aic_staining.semifinal.configuration import load_config, initializer_path
from aic_staining.semifinal.contracts import MARKERS, ORGANS, NONBLACK_METRIC_PROFILE, inside, read_json, write_json, code_fingerprint, sha256
from aic_staining.semifinal.data import NativeTaskDataset, prepare_batch, preflight
from aic_staining.semifinal.evaluation import evaluate, is_all_black_target
from aic_staining.semifinal.image_io import seed_task, read_pixels
from aic_staining.semifinal.model import SingleImageMarkerNet
from aic_staining.semifinal.objective import training_loss, organ_loss_scales
from aic_staining.semifinal.probe_tasks import training_probe_plan, diagnostic_probe_manifest
from aic_staining.semifinal.runtime import StepEMA, configure_runtime, gradients_finite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-manifest", "val-manifest", "input-root", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", help="Disposable Train throughput comparison")
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    config = load_config(args.config, execution=True)
    train, val = read_json(args.train_manifest), read_json(args.val_manifest)
    images = preflight(train, val, args.input_root, config["data"]["markers"],
                       allowed_markers=config["data"]["markers"])
    full_refit = 'full_refit' in config
    if full_refit:
        from aic_staining.semifinal.full_refit import merge_development_manifests
        if args.batch_sizes:
            raise ValueError('Final refit uses the fixed batch; no batch experiments')
        train, refit_provenance = merge_development_manifests(config, args.train_manifest, args.val_manifest)
    device = configure_runtime("cuda:0")
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    results = {}
    cases = [(phase, dict(settings, batch_size=batch))
             for phase, settings in config["phases"].items()
             for batch in (args.batch_sizes or [settings["batch_size"]])]
    if any(settings["batch_size"] < 1 for _, settings in cases):
        raise ValueError("Batch sizes must be positive")
    for phase, settings in cases:
        organ_scales = organ_loss_scales(train, settings["markers"], config["data"].get("organ_loss_weights"))
        seed_task(device)
        model = SingleImageMarkerNet(config["model"])
        teachers, teacher_states = [], []
        if 'refinement' in config:
            from aic_staining.semifinal.refinement import initialize_refinement, load_teachers, teacher_loss
            from aic_staining.semifinal.checkpoint import state_sha
            source = dict(train_manifest_sha256=sha256(args.train_manifest),
                validation_manifest_sha256=sha256(args.val_manifest), phase_markers=settings['markers'],
                validation=config['validation'], output=config['output'], **images)
            initialize_refinement(model, config, args.config, source)
            teachers = load_teachers(config, args.config, source, device)
            teacher_states = [state_sha(t) for t in teachers]
        elif 'dapi_pretraining' in config:
            from aic_staining.semifinal.dapi_mim import load_dapi_encoder
            load_dapi_encoder(model, config, args.config, sha256(args.train_manifest), images['train_dapi_images_sha256'])
        else:
            model.load_public_encoder(initializer_path(args.config, config["initialization"]["path"]),
                                      config["initialization"]["sha256"])
        model.to(device).train()
        sam = config['training'].get('sam')
        if sam:
            from aic_staining.semifinal.sam import sam_backward, validate_sam_model
            validate_sam_model(model)
        optimizer = build_scaled_adamw(model, config["optimizer"])
        if full_refit:
            from aic_staining.semifinal.data import task_batches
            batches, dropped = task_batches(train, settings['batch_size'], 1, settings['markers'], False)
            scheduler = scaled_smooth_step_scheduler(optimizer, epochs=settings['schedule_epochs'],
                steps_per_epoch=(len(batches) + settings['accumulation'] - 1) // settings['accumulation'],
                settings=config['optimizer'])
        else:
            scheduler = scaled_cosine_scheduler(optimizer, epochs=settings["schedule_epochs"], settings=config["optimizer"])
        before = capture_group_update_probe(optimizer)
        normalization_before = {k: getattr(model, k).detach().clone() for k in ('input_mean', 'input_std')}
        detail_before = {n: p.detach().clone() for n, p in model.native_detail.named_parameters()} if hasattr(model, 'native_detail') else {}
        runtime = config.get('runtime', {})
        ema = StepEMA(model, config["training"]["ema_decay"], foreach=runtime.get('foreach_ema', False))
        if runtime.get('compile_train'):
            model.enable_training_compilation()
            for teacher in teachers:
                teacher.enable_training_compilation()
        metric = GaussianSSIM().to(device)
        repeats = 3 if args.batch_sizes or runtime.get('compile_train') else 1
        markers = settings["markers"]
        samples, tasks = training_probe_plan(train, markers, settings["batch_size"],
                                              settings["accumulation"], repeats)
        tail_checked = False
        if runtime.get('compile_train'):
            from aic_staining.semifinal.data import task_batches
            actual, _ = task_batches(train, settings['batch_size'], 1, markers, False)
            tails = [batch for batch in actual if len(batch) < settings['batch_size']]
            if tails:
                if settings['accumulation'] != 1:
                    raise ValueError('Compiled tail probe requires the registered accumulation=1')
                used = {row['input'] for row in samples}
                for tail in tails:
                    marker = tail[0][1];organ = tail[0][0]['organ'];size = len(tail)
                    available = [r for r in train['samples'] if r['organ']==organ and marker in r['targets'] and r['input'] not in used]
                    for repetition in range(2):
                        rows = available[repetition*size:(repetition+1)*size]
                        if len(rows) != size:raise ValueError('Missing distinct Train tail probe rows')
                        samples.extend(rows);tasks.append((organ,marker,rows));used.update(r['input'] for r in rows)
                tail_checked = True
        dataset = NativeTaskDataset(dict(train, samples=samples), args.input_root, markers, True)
        parent_identity = None
        if 'refinement' in config:
            from aic_staining.semifinal.refinement import approved_checkpoint
            from aic_staining.semifinal.runtime import preserved_rng
            with preserved_rng(device):
                parent, _ = approved_checkpoint(config['refinement']['parent'], args.config, source, device)
                model.eval()
                differences = []
                with torch.no_grad():
                    for organ, marker, rows in tasks[:3]:
                        native = dataset[(rows[0], marker)][0].unsqueeze(0).to(device)
                        difference = (parent(native, MARKERS.index(marker)) -
                                      model(native, MARKERS.index(marker))).abs().max().item()
                        if difference != 0:
                            raise RuntimeError('Identity initialization changed native parent prediction')
                        differences.append(dict(organ=organ, marker=marker, max_abs_error=difference))
                model.train()
                parent_identity = differences
                del parent, native
        torch.cuda.reset_peak_memory_stats()
        durations, losses, frequency_losses, regional_losses = [], [], [], []
        quantization_errors = []
        for organ, marker, update_samples in tasks:
            if runtime.get('compile_train'):
                torch.compiler.cudagraph_mark_step_begin()
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            for micro in range(settings["accumulation"]):
                micro_size = len(update_samples) // settings['accumulation']
                pairs = [dataset[(update_samples[micro * micro_size + j], marker)]
                         for j in range(micro_size)]
                batch = (torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs]), [marker] * len(pairs))
                inputs, targets, _ = prepare_batch(batch, device, config["data"])
                weights = None if organ_scales is None else [organ_scales[organ]] * len(targets)
                def loss_for_batch():
                    if sam and runtime.get('compile_train'):
                        torch.compiler.cudagraph_mark_step_begin()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["training"]["bf16"]):
                        outputs = model(inputs, MARKERS.index(marker), return_auxiliary=True)
                    value, detail = training_loss(outputs, targets, marker, settings["loss"], metric,
                                                  model.support_threshold, weights)
                    if teachers:
                        value = value + config['refinement']['weight'] * teacher_loss(
                            outputs, inputs, marker, teachers, weights, config['training']['bf16'])
                    return value, detail
                if sam:
                    loss, detail = sam_backward(model, optimizer, loss_for_batch, device, sam['rho'])
                else:
                    loss, detail = loss_for_batch()
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("Nonfinite loss")
                    (loss / settings["accumulation"]).backward()
                losses.append(float(loss.detach()))
                if settings['loss'].get('score_objective', {}).get('prediction_quantization'):
                    quantization_errors.append(detail['quantization_mae'])
                if 'frequency_auxiliary' in settings['loss']:
                    frequency_losses.append(detail['frequency'])
                if 'regional_auxiliary' in settings['loss']:
                    regional_losses.append(detail['regional'])
            if not gradients_finite(model):
                raise RuntimeError("Nonfinite gradient")
            if config["training"]["gradient_clip_norm"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["gradient_clip_norm"])
            optimizer.step()
            ema.update(model)
            if full_refit:
                scheduler.step()
            torch.cuda.synchronize()
            durations.append(time.monotonic() - started)
            print(json.dumps(dict(phase=phase, organ=organ, marker=marker, seconds=durations[-1], loss=losses[-1],
                                 peak_mib=torch.cuda.max_memory_allocated() / 1024**2)), flush=True)
        updates = group_update_evidence(before)
        if not all(updates.values()) or ema.updates != len(tasks):
            raise RuntimeError("Missing optimizer/EMA update")
        if teachers and (teacher_states != [state_sha(t) for t in teachers] or
                         any(p.requires_grad or p.grad is not None for t in teachers for p in t.parameters())):
            raise RuntimeError('Teacher state or gradients changed')
        feature_updates = None
        detail_updates = None
        if detail_before:
            detail_updates = {part: any(not torch.equal(p.detach(), detail_before[n])
                for n, p in model.native_detail.named_parameters() if n.startswith(part + '.'))
                for part, _ in model.native_detail.named_children()}
            if not all(detail_updates.values()):
                raise RuntimeError('Native detail encoder/fusion did not update')
        if config['model'].get('feature_conditioning'):
            active = [MARKERS.index(m) for m in markers]
            inactive = [i for i in range(len(MARKERS)) if i not in active]
            feature_updates = {name: all(embedding.weight[i].abs().sum().item() > 0 for i in active)
                and torch.isfinite(embedding.weight).all().item()
                and embedding.weight[inactive].abs().sum().item() == 0
                for name, embedding in model.feature_conditions.items()}
            if not all(feature_updates.values()):
                raise RuntimeError('New marker condition did not update correctly')
        def eligible(row, marker):
            return config["validation"]["metric_profile"] != NONBLACK_METRIC_PROFILE or not is_all_black_target(
                read_pixels(inside(args.input_root, row["targets"][marker]), (row["width"], row["height"])))
        started = time.monotonic()
        evaluation = None
        if not full_refit:
            diagnostic = diagnostic_probe_manifest(val, markers, eligible)
            evaluation = evaluate(model, diagnostic, args.input_root, config["output"], config["validation"], device, markers,
                                  workers=runtime.get('validation_workers', 1))
        measured = durations[len(tasks) // repeats:] if args.batch_sizes else durations
        key = f"{phase}-b{settings['batch_size']}" if args.batch_sizes else phase
        results[key] = dict(parameters=sum(p.numel() for p in model.parameters()),
            batch_size=settings["batch_size"], accumulation=settings["accumulation"], phase_markers=markers,
            trained_organs=list(ORGANS), ema_updates=ema.updates, organ_loss_scales=organ_scales,
            ema_decay=ema.decay,
            fixed_input_normalization=dict(mean=model.input_mean.detach().flatten().cpu().tolist(),
                std=model.input_std.detach().flatten().cpu().tolist(),
                buffers_unchanged=all(torch.equal(getattr(model, k), v)
                                      for k, v in normalization_before.items())),
            batch_norm_modules=sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()),
            supervised_pairs=[dict(organ=organ, marker=marker) for organ, marker, _ in tasks[:len(tasks)//repeats]],
            optimizer_groups=optimizer_group_summary(optimizer), updated_groups=updates,
            update_seconds=durations, peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            unique_train_samples=len(samples), warmup_updates=len(tasks)-len(measured),
            measured_images_per_second=len(measured)*settings["batch_size"]*settings["accumulation"]/sum(measured),
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2, diagnostic_evaluation=evaluation,
            evaluation_seconds=time.monotonic()-started, losses=losses, weights_discarded=True)
        results[key].update(refinement_parent_loaded='refinement' in config, frozen_teachers=len(teachers),
                            teacher_states_unchanged=True, teachers_not_used_in_validation=True,
                            compiled_tail_checked=tail_checked,
                            parent_prediction_identity=parent_identity,
                            feature_condition_updates=feature_updates,
                            native_detail_updates=detail_updates)
        results[key]['sam'] = sam
        results[key]['prediction_quantization'] = (dict(name='fixed_rgb8_ste_v1',
            mean_absolute_errors=quantization_errors) if quantization_errors else None)
        results[key]['backward_passes'] = len(tasks) * (2 if sam else settings['accumulation'])
        if full_refit:
            results[key]['full_refit'] = refit_provenance
        results[key]['regional_auxiliary'] = (dict(recipe=settings['loss']['regional_auxiliary'],
            losses=regional_losses) if 'regional_auxiliary' in settings['loss'] else None)
        results[key]['frequency_auxiliary'] = (dict(recipe=settings['loss']['frequency_auxiliary'],
            losses=frequency_losses) if 'frequency_auxiliary' in settings['loss'] else None)
        del model, optimizer, scheduler, ema, before, metric, loss, inputs, targets
        del teachers
        del detail_before
        gc.collect()
        torch.cuda.empty_cache()
    write_json(args.output, dict(passed=True, torch=str(torch.__version__), code_sha256=code_fingerprint(),
                                purpose="resource/correctness only; not a formal validation result",
                                config_sha256=sha256(args.config),
                                supervised_images=images, phases=results))
    print(json.dumps({"passed": True, "report": args.output}), flush=True)


if __name__ == "__main__":
    main()
