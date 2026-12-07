"""Preserve the original training loop and export the fixed epoch-52 EMA at a committed boundary."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE/'training/src'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    import torch
    from aic_staining.semifinal import training
    from aic_staining.semifinal.checkpoint import save_checkpoint, load_checkpoint
    from aic_staining.semifinal.contracts import code_fingerprint, sha256
    from aic_staining.semifinal.model import SingleImageMarkerNet
    from aic_staining.semifinal.runtime import preserved_rng
    record = json.loads((CODE/'assets.json').read_text(encoding='utf-8'))
    if code_fingerprint() != record['training_code_sha256']:
        raise ValueError('Original training implementation changed')
    phase = Path(args.run_dir).resolve()
    if (phase/'complete.json').exists():
        raise ValueError('Training is already complete; do not restart or overwrite it')
    retained = phase/'ema-e052.pt'
    original_save = training.atomic_torch_save

    def retain(payload):
        if payload['epoch'] != 52:
            return
        if payload['steps'] != payload['ema_updates'] or payload['steps'] != 52*1295:
            raise ValueError('Epoch 52 is incomplete')
        with preserved_rng(torch.device(args.device)):
            provenance = dict(payload['provenance'], epoch=52, kind='ema', phase_complete=False)
            if not retained.exists():
                snapshot = SingleImageMarkerNet(payload['config']['model'])
                snapshot.load_state_dict(payload['ema'], strict=True)
                snapshot.requires_grad_(False).eval()
                # Publish only after a complete file has been strictly reloaded.
                # A crash cannot leave a truncated file under the final name.
                with tempfile.TemporaryDirectory(prefix='.e052-export-',dir=phase) as private:
                    pending=Path(private)/'ema-e052.pt'
                    save_checkpoint(pending, snapshot, payload['config']['model'], provenance, payload['steps'])
                    verified, details = load_checkpoint(pending)
                    if details['training_steps'] != payload['steps'] or not all(
                            torch.equal(v.cpu(),verified.state_dict()[k]) for k,v in payload['ema'].items()):
                        raise ValueError('Incomplete epoch-52 export')
                    os.link(pending, retained)
            restored, metadata = load_checkpoint(retained)
            if metadata['training_steps'] != payload['steps'] or not all(
                    torch.equal(v.cpu(), restored.state_dict()[k]) for k,v in payload['ema'].items()):
                raise ValueError('Retained EMA differs from committed training state')
        (phase/'ema-e052.json').write_text(json.dumps({'epoch':52,'kind':'ema','optimizer_steps':payload['steps'],
            'sha256':sha256(retained),'tensors_exact':True,'validation':None},indent=2)+'\n',encoding='utf-8')

    def save_and_retain(payload, target):
        # Commit recovery first; the additional export preserves the RNG stream.
        original_save(payload, target)
        retain(payload)

    recovery = phase/'training-state.pt'
    if args.resume and recovery.is_file():
        # Repair an interrupted export at e52 before advancing to e53.
        saved = torch.load(recovery, map_location='cpu', weights_only=False)
        if saved['epoch'] == 52:
            retain(saved)
        elif saved['epoch'] > 52 and not retained.is_file():
            raise ValueError('Epoch-52 export is missing; restore it before resuming later epochs')
        del saved

    training.atomic_torch_save = save_and_retain
    try:
        result = training.train(CODE/record['training_config'], CODE/'data/manifests/train.json',
            CODE/'data/manifests/val.json', Path(args.data_root).resolve(), phase, args.device,
            phase='direct', resume=args.resume)
    finally:
        training.atomic_torch_save = original_save
    if not retained.is_file():
        raise ValueError('Training finished without the required epoch-52 checkpoint')
    print(json.dumps({'training':result,'retained_checkpoint':str(retained)},ensure_ascii=False))


if __name__ == '__main__':
    main()
