"""Full-data boundary, exact LR continuity, and shared training/resume acceptance."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from aic_staining.optimization import scaled_smooth_step_scheduler
from aic_staining.semifinal.configuration import load_config, validate_config
from aic_staining.semifinal.contracts import sha256
from aic_staining.semifinal.full_refit import merge_development_manifests, manifest_bytes
from aic_staining.semifinal import training


class SmallFixture(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.25))
        self.support_threshold = .25

    def load_public_encoder(self, path, digest):
        self.weight.data.fill_(.25)

    def forward(self, inputs, marker, return_auxiliary=False):
        return inputs * self.weight


class FullRefitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = load_config(ROOT / 'configs/semifinal/ordinary-tiny-v2-full192-e068-22k-20261031.json')

    def tearDown(self):
        self.temp.cleanup()

    def fixture_manifests(self):
        paths = []
        for split in ('train', 'val'):
            rows = []
            for organ, markers in self.config['full_refit']['fixed_markers'].items():
                rows.append(dict(organ=organ, group=split + '-' + organ, width=32, height=32,
                    input=f'{organ}/{split}/DAPI/a.png', targets={markers[0]: f'{organ}/{split}/{markers[0]}/a.png'}))
            path = self.root / (split + '.json')
            path.write_bytes(manifest_bytes(dict(schema_version=1, split=split, source='test fixture', samples=rows)))
            paths.append(path)
            self.config['full_refit']['development_' + split + '_sha256'] = sha256(path)
            self.config['full_refit']['development_' + split + '_samples'] = 3
        self.config['full_refit']['total_samples'] = 6
        return paths

    def test_original_recipe_unchanged_except_declared_mode(self):
        base = load_config(ROOT / 'configs/semifinal/ordinary-tiny-v2-score192-22k-20261030.json')
        for key in ('model', 'initialization', 'data', 'loader', 'optimizer', 'runtime'):
            self.assertEqual(self.config[key], base[key])
        self.assertEqual(self.config['phases']['direct'], dict(base['phases']['direct'], stop_after_epoch=68))
        self.assertEqual(self.config['training']['ema_decay'], base['training']['ema_decay'])
        self.assertIsNone(self.config['validation'])
        bad = deepcopy(self.config)
        bad['validation'] = base['validation']
        with self.assertRaisesRegex(ValueError, 'no held-out'):
            validate_config(bad)

    def test_complete_union_and_original_manifests_immutable(self):
        paths = self.fixture_manifests()
        before = [p.read_bytes() for p in paths]
        merged, provenance = merge_development_manifests(self.config, *paths)
        self.assertEqual(len(merged['samples']), 6)
        self.assertEqual(before, [p.read_bytes() for p in paths])
        self.assertIsNone(provenance['validation_manifest_sha256'])
        self.assertTrue(provenance['former_validation_used_for_training'])
        paths[0].write_bytes(before[0] + b' ')
        with self.assertRaisesRegex(ValueError, 'identity'):
            merge_development_manifests(self.config, *paths)

    def test_test_paths_and_supervision_drift_rejected(self):
        paths = self.fixture_manifests()
        for mutation in ('test_path', 'extra_marker'):
            rowset = json.loads(paths[1].read_text())
            if mutation == 'test_path':
                rowset['samples'][0]['input'] = 'colon/test/DAPI/a.png'
            else:
                rowset['samples'][0]['targets']['HLA-DR'] = 'colon/val/HLA-DR/a.png'
            paths[1].write_bytes(manifest_bytes(rowset))
            self.config['full_refit']['development_val_sha256'] = sha256(paths[1])
            with self.assertRaises(ValueError):
                merge_development_manifests(self.config, *paths)
            paths = self.fixture_manifests()

    def test_per_step_schedule_endpoints_no_restarts_and_resume(self):
        p = torch.nn.Parameter(torch.zeros(()))
        settings = self.config['optimizer']
        optimizer = torch.optim.AdamW([p], lr=settings['learning_rate'])
        scheduler = scaled_smooth_step_scheduler(optimizer, epochs=96, steps_per_epoch=1295, settings=settings)
        values = []
        for step in range(96 * 1295):
            values.append(optimizer.param_groups[0]['lr'])
            if step == 7777:
                saved_optimizer = deepcopy(optimizer.state_dict())
                saved_scheduler = deepcopy(scheduler.state_dict())
            optimizer.step(); scheduler.step()
        self.assertAlmostEqual(values[0], 2e-5)
        self.assertAlmostEqual(values[1295], 2e-4)
        self.assertAlmostEqual(values[-1], 2e-6)
        self.assertTrue(all(a <= b for a, b in zip(values[:1295], values[1:1296])))
        self.assertTrue(all(a >= b for a, b in zip(values[1295:], values[1296:])))
        self.assertLess(max(abs(a - b) for a, b in zip(values, values[1:])), 2.2e-7)
        other = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))], lr=settings['learning_rate'])
        other_scheduler = scaled_smooth_step_scheduler(other, epochs=96, steps_per_epoch=1295, settings=settings)
        other.load_state_dict(saved_optimizer); other_scheduler.load_state_dict(saved_scheduler)
        for target in values[7777:7797]:
            self.assertEqual(other.param_groups[0]['lr'], target)
            other.step(); other_scheduler.step()

    def test_shared_training_uses_every_row_no_validation_and_exact_resume(self):
        paths = self.fixture_manifests()
        config = self.config
        config['training']['bf16'] = False
        config['runtime']['compile_train'] = False
        config['optimizer']['warmup_epochs'] = 0
        config['phases']['direct'].update(schedule_epochs=2, stop_after_epoch=2, batch_size=2)
        config['full_refit']['export_epoch'] = 2
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(config))
        validate_config(config)
        epochs_seen = []
        def loader(dataset, batches, settings, device, epoch):
            epochs_seen.append((epoch, {row['input'] for batch in batches for row, _ in batch}))
            for batch in batches:
                n = len(batch)
                yield torch.ones(n, 1, 32, 32), torch.ones(n, 1, 32, 32) * .8, [batch[0][1]] * n
        def optimizer(model, settings):
            return torch.optim.AdamW([dict(params=list(model.parameters()), group_name='default', lr_scale=1.)],
                                     lr=settings['learning_rate'])
        saved = {}
        def checkpoint(path, model, model_config, provenance, steps):
            saved[Path(path).parent.name] = (deepcopy(model.state_dict()), deepcopy(provenance), steps)
            Path(path).write_bytes(b'fixture final EMA')
        def loss(output, target, *args):
            value = (output - target).square().mean()
            return value, {'pixel': float(value.detach())}
        originals = ['model', 'initialization']
        with patch.object(training, 'preflight', return_value={}), \
             patch.object(training, 'SingleImageMarkerNet', SmallFixture), \
             patch.object(training, 'NativeTaskDataset', return_value=None), \
             patch.object(training, 'epoch_loader', side_effect=loader), \
             patch.object(training, 'prepare_batch', side_effect=lambda batch, *args: (batch[0], batch[1], batch[2][0])), \
             patch.object(training, 'build_scaled_adamw', side_effect=optimizer), \
             patch.object(training, 'training_loss', side_effect=loss), \
             patch.object(training, 'save_checkpoint', side_effect=checkpoint), \
             patch.object(training, 'evaluate', side_effect=AssertionError('Val must never run')):
            training.train(config_path, *paths, self.root, self.root / 'continuous', phase='direct')
            actual_save = training.atomic_torch_save
            def crash_after_epoch1(value, path):
                actual_save(value, path)
                if value['epoch'] == 1:
                    raise RuntimeError('simulated interruption')
            with patch.object(training, 'atomic_torch_save', side_effect=crash_after_epoch1):
                with self.assertRaisesRegex(RuntimeError, 'simulated'):
                    training.train(config_path, *paths, self.root, self.root / 'resumed', phase='direct')
            complete = training.train(config_path, *paths, self.root, self.root / 'resumed', phase='direct', resume=True)
        self.assertEqual(len(epochs_seen), 4)
        self.assertTrue(all(len(rows) == 6 and any('/val/' in p for p in rows) for _, rows in epochs_seen))
        self.assertTrue(torch.equal(saved['continuous'][0]['weight'], saved['resumed'][0]['weight']))
        self.assertEqual(saved['continuous'][1:], saved['resumed'][1:])
        self.assertIsNone(complete['validation'])
        self.assertFalse((self.root / 'resumed/selection.json').exists())
        self.assertFalse((self.root / 'resumed/best.pt').exists())


if __name__ == '__main__':
    unittest.main()
