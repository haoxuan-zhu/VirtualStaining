from __future__ import annotations

import argparse
import json
import os


def main(argv=None):
    parser = argparse.ArgumentParser(description="Semifinal single-image / single-target workflow")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train using explicitly authorized Train/Val manifests")
    for name in ("config", "train-manifest", "val-manifest", "input-root", "run-dir"):
        training.add_argument("--" + name, required=True)
    training.add_argument("--device", default="cpu")
    training.add_argument("--phase", choices=("direct", "pretrain", "specialize"), required=True)
    training.add_argument("--initialize-from", help="Current-stage completed RAW pretraining checkpoint")
    training.add_argument("--resume", action="store_true", help="Resume exactly at a saved epoch boundary")
    configuration = commands.add_parser("check-config", help="Check the complete recipe without importing torch")
    configuration.add_argument("--config", required=True)
    configuration.add_argument("--execution", action="store_true", help="Also require public initialization details")
    inspection = commands.add_parser("check-data", help="Validate declared Train/Val images and source grouping")
    for name in ("config", "train-manifest", "val-manifest", "input-root"):
        inspection.add_argument("--" + name, required=True)
    split = commands.add_parser("split", help="Partition official Train by explicit global source groups")
    for name in ("manifest", "validation-groups", "output-dir"):
        split.add_argument("--" + name, required=True)
    freeze = commands.add_parser("freeze", help="Freeze the Val-selected recipe BEFORE the first official Test inference")
    for name in ("checkpoint", "manifest", "selection", "plan"):
        freeze.add_argument("--" + name, required=True)
    freeze.add_argument("--training-source", help="Preserved training source ZIP for an audited export-only code change")
    freeze.add_argument("--validation-recheck", help="Exact-black GT exclusion Val report; record an independent candidate preserving historical plans")
    refit = commands.add_parser('freeze-full-refit', help='Freeze a predeclared completed final EMA without a Val score')
    for name in ('phase-dir', 'manifest', 'plan'):
        refit.add_argument('--' + name, required=True)
    refit.add_argument('--training-source', help='Preserved training source ZIP for an export-only source audit')
    registration = commands.add_parser("register-test-set", help="Pre-register both independent candidates before either Test inference")
    registration.add_argument("--plan", nargs=2, required=True)
    registration.add_argument("--manifest", required=True)
    prediction = commands.add_parser("predict", help="Run one frozen checkpoint, one image/marker per forward")
    for name in ("checkpoint", "manifest", "plan", "input-root", "run-dir"):
        prediction.add_argument("--" + name, required=True)
    prediction.add_argument("--device", default="cpu")
    packaging = commands.add_parser("package", help="Package an unchanged, receipted inference run")
    for name in ("run-dir", "manifest", "plan", "output"):
        packaging.add_argument("--" + name, required=True)
    verification = commands.add_parser("verify", help="Verify exact official names, RGB images and ZIP limits")
    for name in ("package", "manifest", "plan"):
        verification.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    if args.command == "check-config":
        from .configuration import load_config
        load_config(args.config, execution=args.execution)
        print(json.dumps({"valid": True, "execution_fields_checked": args.execution}))
        return
    if args.command == "split":
        from .manifests import split_manifest
        print(json.dumps(split_manifest(args.manifest, args.validation_groups, args.output_dir)))
        return
    # No --tta, --crop, --organ-input, --batch-size, multiple-checkpoint or postprocess options.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.command == "train":
        from .training import train
        result = train(args.config, args.train_manifest, args.val_manifest, args.input_root, args.run_dir, args.device,
                       phase=args.phase, initialize_from=args.initialize_from, resume=args.resume)
    elif args.command == "check-data":
        from .configuration import load_config
        from .contracts import read_json
        from .data import preflight
        config = load_config(args.config)
        result = preflight(read_json(args.train_manifest), read_json(args.val_manifest), args.input_root,
                           config["data"]["markers"], allowed_markers=config["data"]["markers"])
    elif args.command == "freeze":
        from .inference import freeze_plan
        result = freeze_plan(args.checkpoint, args.manifest, args.selection, args.plan,
                             training_source=args.training_source, validation_recheck=args.validation_recheck)
    elif args.command == "register-test-set":
        from .inference import register_test_plans
        result = register_test_plans(args.plan, args.manifest)
    elif args.command == 'freeze-full-refit':
        from .inference import freeze_full_refit_plan
        result = freeze_full_refit_plan(args.phase_dir, args.manifest, args.plan, training_source=args.training_source)
    elif args.command == "predict":
        from .inference import predict
        result = predict(args.checkpoint, args.manifest, args.plan, args.input_root, args.run_dir, args.device)
    elif args.command == "package":
        from .submission import package_run
        result = package_run(args.run_dir, args.manifest, args.plan, args.output)
    else:
        from .submission import verify_zip
        result = verify_zip(args.package, args.manifest, args.plan)
    print(json.dumps({key: value for key, value in result.items() if key not in ("image_sha256", "input_sha256")},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
