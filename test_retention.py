"""Exercise the delivery export hook without replacing the original training loop."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from unittest.mock import patch
import numpy as np
import torch
import train_entry
from aic_staining.semifinal import training, checkpoint, model

class Fixture(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = torch.nn.Linear(2, 2)

def main():
    torch.manual_seed(2026)
    random.seed(2026)
    np.random.seed(2026)
    tensor = deepcopy(Fixture({}).state_dict())
    payload = dict(epoch=52, steps=67340, ema_updates=67340,
                   config={'model':{}}, provenance={'fixture':True}, ema=tensor)
    original = training.atomic_torch_save
    calls = []
    def save_export(path, instance, config, provenance, steps):
        assert any((parent/'training-state.pt').is_file() for parent in Path(path).parents)
        assert Path(path).parent.name.startswith('.e052-export-')
        torch.save({'state':instance.state_dict(),'training_steps':steps},path)
        calls.append(steps)
    def load_export(path):
        saved = torch.load(path,weights_only=True)
        instance = Fixture({})
        instance.load_state_dict(saved['state'])
        return instance, {'training_steps':saved['training_steps']}
    def fake_train(config, train, val, data, run, device, **kwargs):
        recipe=json.loads(Path(config).read_text())
        assert recipe['phases']['direct']['schedule_epochs']==192
        assert recipe['phases']['direct']['stop_after_epoch']==68
        assert (Path(config).parent/recipe['initialization']['path']).is_file()
        assert kwargs['phase']=='direct'
        run.mkdir(exist_ok=kwargs.get('resume',False))
        expected_calls=len(calls)+int(not (run/'ema-e052.pt').is_file())
        before = (torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        training.atomic_torch_save(payload,run/'training-state.pt')
        assert torch.equal(before[0],torch.get_rng_state())
        assert before[1] == random.getstate()
        after = np.random.get_state()
        assert before[2][0]==after[0] and np.array_equal(before[2][1],after[1]) and before[2][2:]==after[2:]
        committed = torch.load(run/'training-state.pt',weights_only=False)
        assert committed['epoch']==52
        assert all(torch.equal(value,committed['ema'][key]) for key,value in tensor.items())
        receipt=json.loads((run/'ema-e052.json').read_text())
        assert receipt['tensors_exact'] and receipt['optimizer_steps']==67340
        training.atomic_torch_save(payload,run/'training-state.pt')
        assert len(calls)==expected_calls, 'Repeated e52 commit must verify and reuse the export'
        training.atomic_torch_save(dict(payload,epoch=53),run/'training-state.pt')
        assert len(calls)==expected_calls
        return {'fixture':True}
    with tempfile.TemporaryDirectory() as temporary, patch.object(training,'train',fake_train), \
            patch.object(model,'SingleImageMarkerNet',Fixture), \
            patch.object(checkpoint,'save_checkpoint',save_export), \
            patch.object(checkpoint,'load_checkpoint',load_export):
        train_entry.main(['--data-root',temporary,'--run-dir',str(Path(temporary)/'run'),'--device','cpu'])
        interrupted=Path(temporary)/'interrupted-export'
        interrupted.mkdir()
        original(payload,interrupted/'training-state.pt')
        train_entry.main(['--data-root',temporary,'--run-dir',str(interrupted),'--device','cpu','--resume'])
        assert calls==[67340,67340]
    assert training.atomic_torch_save is original
    print(json.dumps({'passed':True,'retained_steps':67340,'rng_unchanged':True,
                      'committed_state_unchanged':True,'interrupted_export_recovered':True,
                      'scope':'small fixture, not full retraining'}))

if __name__=='__main__':
    main()
