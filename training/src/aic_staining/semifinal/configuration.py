"""Complete explicit recipe; no legacy ROI lists, weights or hidden defaults."""
from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

from .contracts import (MARKERS, METRIC_PROFILE, NONBLACK_METRIC_PROFILE, ORGANS, SEED, finite_number, keys,
                        read_json, require, validate_markers, validate_model, validate_output)


def initializer_path(config_path, relative):
    """Keep stored resources portable; resolve relative to their config file."""
    require(isinstance(relative, str) and relative.strip(), "Set a relative initialization.path")
    require(not PurePosixPath(relative).is_absolute() and not PureWindowsPath(relative).anchor
            and "\\" not in relative and ":" not in relative and not relative.startswith("~"),
            "initialization.path must be relative to the config file, using forward slashes")
    return Path(config_path).parent / relative


def validate_config(config, *, execution=False):
    extra_config = tuple(k for k in ('refinement', 'runtime', 'dapi_pretraining', 'full_refit') if k in config)
    keys(config, ("schema_version", "seed", "model", "output", "initialization", "data",
                  "loader", "optimizer", "training", "phases", "validation") + extra_config, "training config")
    require(config["schema_version"] == 3 and type(config["seed"]) is int and config["seed"] == SEED,
            "Use schema 3 and seed 2026")
    validate_model(config["model"])
    validate_output(config["output"])
    if 'dapi_pretraining' in config:
        mim = config['dapi_pretraining']
        reuse_keys = ('reuse_source',) if 'reuse_source' in mim else ()
        keys(mim, ('name', 'epochs', 'batch_size', 'mask_size', 'mask_ratio',
                   'learning_rate', 'minimum_learning_rate', 'weight_decay', 'encoder_path') + reuse_keys, 'DAPI pretraining')
        if reuse_keys:
            reuse = mim['reuse_source']
            keys(reuse, ('configuration_path', 'configuration_sha256', 'code_sha256', 'encoder_sha256'), 'DAPI reuse source')
            initializer_path('config.json', reuse['configuration_path'])
            for name in ('configuration_sha256', 'code_sha256', 'encoder_sha256'):
                require(isinstance(reuse[name], str) and len(reuse[name]) == 64 and
                        all(c in '0123456789abcdef' for c in reuse[name]), 'Invalid DAPI source SHA256')
        require(mim['name'] == 'train_only_masked_l1_v1' and
                config['model']['encoder'] == 'convnextv2_tiny' and
                set(config['phases']) == {'direct'} and 'refinement' not in config,
                'DAPI pretraining requires fresh V2-Tiny direct training')
        require(type(mim['epochs']) is int and mim['epochs'] in (24, 96) and
                mim['batch_size'] == 32 and mim['mask_size'] == 16,
                'Use the registered complete DAPI budget')
        require(mim['mask_ratio'] == .6 and mim['learning_rate'] == .0001 and
                mim['minimum_learning_rate'] == .000001 and mim['weight_decay'] == .05,
                'DAPI recipe differs from registration')
        require(config['model']['input_normalization']['mean'] == [.5, .5, .5] and
                config['model']['input_normalization']['std'] == [.5, .5, .5],
                'DAPI and target encoder normalization must match')
        initializer_path('config.json', mim['encoder_path'])
    data = config["data"]
    extra = ("organ_loss_weights",) if "organ_loss_weights" in data else ()
    keys(data, ("markers", "paired_d4", "paired_random_crop", "source_gamma", "drop_last") + extra, "data")
    if extra:
        keys(data["organ_loss_weights"], ORGANS, "organ loss weights")
        for value in data["organ_loss_weights"].values():
            finite_number(value, 1e-9, 1, "organ loss weight")
        require(abs(sum(data["organ_loss_weights"].values()) - 1) < 1e-12,
                "Organ loss weights must sum to one")
        require(not data["drop_last"], "Organ weighting requires a complete Train pass")
    require(isinstance(data["markers"], list) and data["markers"] and
            len(set(data["markers"])) == len(data["markers"]) and set(data["markers"]) <= set(MARKERS),
            "Declare the supervised marker subset; model capacity is validated separately")
    require(type(data["paired_d4"]) is bool and type(data["drop_last"]) is bool, "Invalid data flags")
    crop = data["paired_random_crop"]
    keys(crop, ("probability", "minimum_scale"), "paired_random_crop")
    finite_number(crop["probability"], 0, 1, "crop probability")
    finite_number(crop["minimum_scale"], .5, 1, "minimum crop side scale")
    keys(data["source_gamma"], ("probability", "range"), "source_gamma")
    finite_number(data["source_gamma"]["probability"], 0, 1, "gamma probability")
    span = data["source_gamma"]["range"]
    require(isinstance(span, list) and len(span) == 2, "Set a gamma interval")
    for value in span:
        finite_number(value, .01, 10, "gamma")
    require(span[0] <= span[1], "Gamma interval is reversed")
    loader = config["loader"]
    keys(loader, ("num_workers", "preload", "pin_memory"), "loader")
    require(type(loader["num_workers"]) is int and 0 <= loader["num_workers"] <= 32, "Invalid loader workers")
    require(type(loader["preload"]) is bool and type(loader["pin_memory"]) is bool, "Invalid loader flags")
    optimizer = config["optimizer"]
    keys(optimizer, ("learning_rate", "minimum_learning_rate", "weight_decay", "betas", "epsilon",
                     "parameter_lr_multipliers", "warmup_epochs", "warmup_start_factor"), "optimizer")
    finite_number(optimizer["learning_rate"], 1e-9, 1, "learning_rate")
    finite_number(optimizer["minimum_learning_rate"], 0, optimizer["learning_rate"], "minimum_learning_rate")
    finite_number(optimizer["weight_decay"], 0, 1, "weight_decay")
    finite_number(optimizer["epsilon"], 1e-12, 1, "epsilon")
    require(isinstance(optimizer["betas"], list) and len(optimizer["betas"]) == 2, "Invalid betas")
    for value in optimizer["betas"]:
        finite_number(value, 0, .9999999, "beta")
    keys(optimizer["parameter_lr_multipliers"], ("stem", "layer1", "layer2", "layer3", "layer4"), "LR groups")
    for value in optimizer["parameter_lr_multipliers"].values():
        finite_number(value, 1e-9, 1, "LR multiplier")
    require(type(optimizer["warmup_epochs"]) is int and optimizer["warmup_epochs"] >= 0, "Invalid warmup")
    finite_number(optimizer["warmup_start_factor"], .0001, 1, "warmup_start_factor")
    training = config["training"]
    extra_training = tuple(k for k in ('dense_validation_from', 'sam') if k in training)
    keys(training, ("bf16", "ema_decay", "gradient_clip_norm", "validation_every", "retain_epochs") + extra_training, "training")
    require(type(training["bf16"]) is bool, "bf16 must be explicit")
    if 'sam' in training:
        keys(training['sam'], ('name', 'rho'), 'SAM')
        require(training['sam']['name'] == 'l2_same_batch_rng', 'Unknown SAM method')
        finite_number(training['sam']['rho'], 1e-6, .2, 'SAM radius')
        require('refinement' not in config and set(config['phases']) == {'direct'},
                'SAM requires fresh direct training without teachers')
        require(config['phases']['direct']['accumulation'] == 1, 'SAM requires accumulation=1')
    finite_number(training["ema_decay"], 0, .9999999, "ema_decay")
    if training["gradient_clip_norm"] is not None:
        finite_number(training["gradient_clip_norm"], .0001, 1e6, "gradient_clip_norm")
    if 'full_refit' in config:
        from .full_refit import validate_full_refit
        validate_full_refit(config)
    else:
        require(type(training["validation_every"]) is int and training["validation_every"] > 0, "Invalid validation interval")
    retained = training["retain_epochs"]
    require(isinstance(retained, list) and all(type(e) is int and e > 0 for e in retained) and
            retained == sorted(set(retained)), "Invalid retained epochs")
    require(isinstance(config["phases"], dict) and
            set(config["phases"]) in ({"direct"}, {"pretrain"}, {"pretrain", "specialize"}),
            "Use direct training, or explicitly register the legacy phases")
    for name, phase in config["phases"].items():
        keys(phase, ("schedule_epochs", "stop_after_epoch", "batch_size", "accumulation", "markers", "loss"), name)
        for key in ("schedule_epochs", "stop_after_epoch", "batch_size", "accumulation"):
            require(type(phase[key]) is int and phase[key] > 0, f"Invalid {name}.{key}")
        require(optimizer["warmup_epochs"] < phase["schedule_epochs"] and
                phase["stop_after_epoch"] <= phase["schedule_epochs"], "Invalid warmup/stop/schedule horizon")
        if 'dense_validation_from' in training:
            require(type(training['dense_validation_from']) is int and
                    1 <= training['dense_validation_from'] <= phase['stop_after_epoch'],
                    'Invalid dense validation start')
        require(isinstance(phase["markers"], list) and phase["markers"] and
                len(set(phase["markers"])) == len(phase["markers"]) and set(phase["markers"]) <= set(MARKERS),
                "Invalid phase markers")
        require(set(phase["markers"]) <= set(data["markers"]),
                "Phase markers exceed the declared supervision subset")
        loss = phase["loss"]
        common_loss = ("coarse_auxiliary_weight", "support_intensity_decomposition_weight", "marker_weights")
        if "score_objective" in loss:
            auxiliary_extra = tuple(k for k in ("decomposition_reduction", "frequency_auxiliary", "regional_auxiliary") if k in loss)
            keys(loss, common_loss + ("score_objective",) + auxiliary_extra, "score loss")
            if "decomposition_reduction" in loss:
                require(loss["decomposition_reduction"] == "per_image_organ_weighted" and
                        data.get("organ_loss_weights") is not None,
                        "Per-image decomposition requires declared Train organ weights")
            if "frequency_auxiliary" in loss:
                frequency = loss["frequency_auxiliary"]
                keys(frequency, ("name", "weight"), "frequency auxiliary")
                require(frequency["name"] == "log_focal_v1", "Unknown frequency auxiliary")
                finite_number(frequency["weight"], 1e-6, .1, "Frequency auxiliary weight")
            if "regional_auxiliary" in loss:
                regional = loss["regional_auxiliary"]
                keys(regional, ("name", "weight"), "regional auxiliary")
                require(regional["name"] == "block_mean4_mse_v1", "Unknown regional auxiliary")
                finite_number(regional["weight"], 1e-6, .1, "Regional auxiliary weight")
                require("frequency_auxiliary" not in loss, "Register regional and frequency routes separately")
            score = loss["score_objective"]
            score_extra = tuple(k for k in ("mse_ssim_mix", "prediction_quantization") if k in score)
            keys(score, ("name", "scale") + score_extra, "score objective")
            require(loss["score_objective"]["name"] == "clipped_ssim_psnr50", "Unknown score objective")
            finite_number(loss["score_objective"]["scale"], 1e-6, 1, "score objective scale")
            if "mse_ssim_mix" in score:
                finite_number(score["mse_ssim_mix"], 0, 1, "MSE/SSIM mixture fraction")
            if "prediction_quantization" in score:
                require(score["prediction_quantization"] == "fixed_rgb8_ste_v1" and
                        config["output"]["format"] == "png" and "mse_ssim_mix" not in score and
                        not any(k in loss for k in ("frequency_auxiliary", "regional_auxiliary")),
                        "RGB8 score training requires fixed PNG and a separately registered pure score objective")
        else:
            keys(loss, common_loss + ("pixel_objective", "ssim_weight"), "loss")
            pixel = loss["pixel_objective"]
            weighted = pixel.get("name") == "intensity_weighted_mse"
            keys(pixel, ("name", "delta") + (("strength",) if weighted else ()), "pixel objective")
            require(pixel["name"] in ("mse", "mse_matched_huber", "intensity_weighted_mse"), "Unknown pixel objective")
            if weighted:
                finite_number(pixel["strength"], 0, 8, "Intensity loss strength")
            finite_number(loss["pixel_objective"]["delta"], .0001, 1, "Huber delta")
            finite_number(loss["ssim_weight"], 0, 1, "ssim_weight")
        for key in ("coarse_auxiliary_weight", "support_intensity_decomposition_weight"):
            finite_number(loss[key], 0, 1, key)
        keys(loss["marker_weights"], phase["markers"], "marker weights")
        for value in loss["marker_weights"].values():
            finite_number(value, .0001, 100, "marker loss weight")
    require({m for phase in config["phases"].values() for m in phase["markers"]} == set(data["markers"]),
            "Declared supervision must match the union of phase markers")
    validation = config["validation"]
    if 'full_refit' in config:
        # Validate the shared recipe using a temporary structural template only.
        # This template never reaches training, checkpoint metadata or evaluation.
        validation = dict(metric_profile=NONBLACK_METRIC_PROFILE, selection='fixed',
                          fixed_markers=config['full_refit']['fixed_markers'], candidate_weights=['ema'])
    keys(validation, ("metric_profile", "selection", "fixed_markers", "candidate_weights"), "validation")
    require(validation["metric_profile"] in (METRIC_PROFILE, NONBLACK_METRIC_PROFILE), "Declare the local proxy metric")
    require(validation["selection"] in ("best_per_organ", "fixed"), "Invalid selection policy")
    if validation["selection"] == "fixed":
        validate_markers(validation["fixed_markers"])
        selected = {m for values in validation["fixed_markers"].values() for m in values}
        require(all(selected <= set(phase["markers"]) for phase in config["phases"].values()),
                "Fixed validation targets must be included in both training phases")
    else:
        require(validation["fixed_markers"] is None, "best_per_organ uses no fixed subset")
    require(isinstance(validation["candidate_weights"], list) and validation["candidate_weights"] and
            len(set(validation["candidate_weights"])) == len(validation["candidate_weights"]) and
            set(validation["candidate_weights"]) <= {"raw", "ema"}, "Invalid validation weight streams")
    init = config["initialization"]
    keys(init, ("kind", "path", "sha256", "source", "version", "published_before_submission_opening"), "initialization")
    require(init["kind"] == "public_encoder" and init["published_before_submission_opening"] is True,
            "Production initialization must be an eligible public encoder")
    if init["path"] is not None:
        initializer_path("config.json", init["path"])
    if execution:
        require(all(isinstance(init[k], str) and init[k].strip() for k in ("path", "sha256", "source", "version")),
                "Complete public initializer path, SHA, source and version before training")
        require(len(init["sha256"]) == 64 and all(c in "0123456789abcdefABCDEF" for c in init["sha256"]),
                "Invalid initializer SHA256")
    if 'runtime' in config:
        runtime = config['runtime']
        keys(runtime, ('compile_train', 'validation_workers', 'foreach_ema'), 'runtime')
        require(type(runtime['compile_train']) is bool and type(runtime['foreach_ema']) is bool,
                'Runtime acceleration flags must be explicit')
        require(type(runtime['validation_workers']) is int and 1 <= runtime['validation_workers'] <= 16,
                'Set a bounded validation worker count')
    if 'refinement' in config:
        ref = config['refinement']
        keys(ref, ('parent', 'teachers', 'weight', 'baseline_score', 'no_gain_epochs', 'patience_epochs'), 'refinement')
        require(set(config['phases']) == {'direct'} and validation['selection'] == 'fixed' and
                all(len(v) == 1 for v in validation['fixed_markers'].values()), 'Refinement requires fixed one-to-one direct training')
        require(training['validation_every'] == 1, 'Refinement stopping requires complete validation every epoch')
        require(isinstance(ref['teachers'], list) and 0 <= len(ref['teachers']) <= 2, 'Register up to two Train teachers')
        finite_number(ref['weight'], 0, 1, 'distillation weight')
        require((bool(ref['teachers']) and ref['weight'] >= .0001) or
                (not ref['teachers'] and ref['weight'] == 0), 'Teacher list and distillation weight disagree')
        finite_number(ref['baseline_score'], 0, 1, 'parent baseline score')
        for key in ('no_gain_epochs', 'patience_epochs'):
            require(type(ref[key]) is int and 1 <= ref[key] <= config['phases']['direct']['stop_after_epoch'], 'Invalid refinement stop rule')
        for spec in [ref['parent'], *ref['teachers']]:
            keys(spec, ('path', 'sha256', 'code_sha256', 'configuration_sha256'), 'approved checkpoint')
            initializer_path('config.json', spec['path'])
            for key in ('sha256', 'code_sha256', 'configuration_sha256'):
                require(isinstance(spec[key], str) and len(spec[key]) == 64 and
                        all(c in '0123456789abcdef' for c in spec[key]), 'Invalid approved checkpoint digest')
    return config


def load_config(path, *, execution=False):
    return validate_config(read_json(path), execution=execution)


def validation_due(training, epoch, stop):
    """Fixed before training: sparse early validation and optional dense tail."""
    dense = training.get('dense_validation_from')
    return epoch == stop or epoch % training['validation_every'] == 0 or (dense is not None and epoch >= dense)
