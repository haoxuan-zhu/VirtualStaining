"""Entry point for the submitted single-model semifinal solution."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

CODE = Path(__file__).resolve().parent
ROOT = CODE


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assets():
    return json.loads((CODE/'assets.json').read_text(encoding='utf-8'))


def checked_path(relative):
    path = (CODE/relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Resource leaves the materials directory')
    return path


def check(required=()):
    record = assets()
    files = dict(record['files'])
    for relative in required:
        files[relative] = record['external_files'][relative]
    for relative, expected in files.items():
        path = checked_path(relative)
        if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError(f'Resource changed or missing: {relative}')
    sys.path.insert(0, str(CODE/'inference/src'))
    from aic_staining.semifinal.plans import read_plan
    plan, manifest = read_plan(CODE/'recipe/plan.json', CODE/'data/manifests/test.json')
    if record['external_files'][record['model']]['sha256'] != plan['checkpoint_sha256']:
        raise ValueError('The model does not match the frozen inference recipe')
    return record, len(manifest['samples'])


def prepare(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Use a new directory to prepare the supplied data')
    record = assets()
    archive = CODE/'data/official-semifinal.tar.gz'
    if digest(archive) != record['external_files']['data/official-semifinal.tar.gz']['sha256']:
        raise ValueError('Data archive changed')
    files = json.loads((CODE/'data/files.json').read_text(encoding='utf-8'))
    destination.mkdir(parents=True)
    count = 0
    with tarfile.open(archive, 'r:gz') as stream:
        seen = set()
        for member in stream:
            relative = PurePosixPath(member.name)
            if (not member.isfile() or relative.is_absolute() or '..' in relative.parts
                    or ':' in member.name or '\\' in member.name or member.name in seen
                    or member.name not in files):
                raise ValueError(f'Invalid data archive member: {member.name}')
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = stream.extractfile(member)
            with target.open('xb') as output:
                for block in iter(lambda: source.read(1024**2), b''):
                    output.write(block)
            if digest(target) != files[member.name]['sha256']:
                raise ValueError(f'Extracted image changed: {member.name}')
            seen.add(member.name)
            count += 1
    if seen != set(files):
        raise ValueError('Data archive is incomplete')
    return {'prepared_files': count, 'data_root': str(destination)}


def child(command):
    environment = dict(os.environ)
    environment.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    environment.setdefault('OMP_NUM_THREADS', '2')
    environment.setdefault('MKL_NUM_THREADS', '2')
    subprocess.run([sys.executable, *map(str, command)], env=environment, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Verify repository files and the frozen inference recipe')
    data = commands.add_parser('prepare-data', help='Extract supplied official input/target images')
    data.add_argument('--output', required=True)
    infer = commands.add_parser('predict', help='Run the preserved single-image model and package its predictions')
    infer.add_argument('--data-root', required=True)
    infer.add_argument('--run-dir', required=True)
    infer.add_argument('--output', required=True)
    infer.add_argument('--device', default='cuda:0')
    verify = commands.add_parser('verify', help='Verify the supplied or reproduced result ZIP')
    verify.add_argument('--package')
    training = commands.add_parser('train', help='Reproduce the registered 68-epoch run and retain epoch-52 EMA')
    training.add_argument('--data-root', required=True)
    training.add_argument('--run-dir', required=True)
    training.add_argument('--device', default='cuda:0')
    training.add_argument('--resume', action='store_true')
    probe = commands.add_parser('probe', help='Check full-model training on 80 official Train samples; discard its weights')
    probe.add_argument('--data-root', required=True)
    probe.add_argument('--output', required=True)
    commands.add_parser('test-resume', help='Run the preserved scheduler and interrupted-resume tests on a small fixture')
    args = parser.parse_args(argv)
    if args.command == 'prepare-data':
        print(json.dumps(prepare(args.output), ensure_ascii=False))
        return
    required = []
    if args.command == 'predict':
        required.append(assets()['model'])
    elif args.command in ('train', 'probe'):
        required.append('training/outputs/pretrained/convnextv2_tiny_22k_224_ema.pt')
    elif args.command == 'verify' and not args.package:
        required.append(assets()['result'])
    record, count = check(required)
    if args.command == 'check':
        print(json.dumps({'passed': True, 'number': record['number'], 'test_inputs': count,
                          'inference_executed': False}))
    elif args.command == 'predict':
        data_root, run, output = map(lambda p: Path(p).resolve(), (args.data_root, args.run_dir, args.output))
        if run.exists() or output.exists():
            raise FileExistsError('Prediction and ZIP output paths must be new')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        from aic_staining.semifinal import inference
        from aic_staining.semifinal.submission import package_run
        manifest, plan = CODE/'data/manifests/test.json', CODE/'recipe/plan.json'
        original_lock_path = inference.TEST_LOCK_PATH
        inference.TEST_LOCK_PATH = run.parent / (run.name + '-records') / 'test-inference-lock.json'
        try:
            receipt = inference.predict(checked_path(record['model']), manifest, plan, data_root, run, args.device)
        finally:
            inference.TEST_LOCK_PATH = original_lock_path
        package_run(run, manifest, plan, output)
        print(json.dumps({'passed': True, 'images': receipt['calls'], 'package': str(output)}, ensure_ascii=False))
    elif args.command == 'verify':
        from aic_staining.semifinal.submission import verify_zip
        package = Path(args.package).resolve() if args.package else checked_path(record['result'])
        result = verify_zip(package, CODE/'data/manifests/test.json', CODE/'recipe/plan.json')
        print(json.dumps({k:v for k,v in result.items() if k not in ('image_sha256','input_sha256')}, ensure_ascii=False))
    elif args.command == 'train':
        command = [CODE/'train_entry.py', '--data-root', Path(args.data_root).resolve(),
                   '--run-dir', Path(args.run_dir).resolve(), '--device', args.device]
        if args.resume:
            command.append('--resume')
        child(command)
    elif args.command == 'probe':
        child([CODE/'training/tools/probe_semifinal.py', '--config', CODE/record['training_config'],
               '--train-manifest', CODE/'data/manifests/train.json', '--val-manifest', CODE/'data/manifests/val.json',
               '--input-root', Path(args.data_root).resolve(), '--output', Path(args.output).resolve()])
    else:
        child([CODE/'training/tests/test_semifinal_full_refit.py'])


if __name__ == '__main__':
    main()
