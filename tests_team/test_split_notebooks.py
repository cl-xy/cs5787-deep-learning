"""Assignment of modes to the standalone pairing runners and the shared design contract."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from team_pipeline import pairing_damped, pairing_pruned
from team_pipeline.settings import MetricSettings, PairingSettings

ROOT = Path(__file__).parents[1]
MODULES = {'damped': pairing_damped, 'pruned': pairing_pruned}


def specs_for(mode):
    module = MODULES[mode]
    return module.pairing_specs([9, 10], [1, 2]) if mode == 'damped' else module.pairing_specs(10)


def context(mode, **kwargs):
    run_args = SimpleNamespace(output=None, keep_checkpoints=False)
    metrics = MetricSettings(imagenette_source_root=Path('src'), imagenette_prepared_root=Path('prepared'))
    return PairingSettings(run_args, metrics, mode=mode, **kwargs)


@pytest.mark.parametrize('mode', ['damped', 'pruned'])
def test_runner_generates_every_pairing_only_in_assigned_mode(mode, tmp_path, monkeypatch):
    module = MODULES[mode]
    specs = specs_for(mode)
    design = {'specs': specs, 'contract': {'source_sha256': 'hash'}, 'anchors': [9, 10], 'lowest_blocks': [1, 2]}
    monkeypatch.setattr(module, 'prepare_pairing_experiments',
                        lambda ctx: (tmp_path, {'splits': {'validation': [[0, 10]]}}, {}, design))
    monkeypatch.setattr(module, 'pairing_complete', lambda *args: False)

    def run_variant(config, pairs, folder, **kwargs):
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps(kwargs['method_metadata']))

    monkeypatch.setattr(module, 'run_variant', run_variant)
    root, names, _ = module.run_pairing_experiments(context(mode))
    assert names == ['original'] + [s['name'] + '_' + mode for s in specs]
    assert len(list(root.iterdir())) == len(specs) + 1
    for spec in specs:
        settings = json.loads((root / (spec['name'] + '_' + mode) / 'metadata.json').read_text())['settings']
        assert settings['removed'] == spec['removed']
        assert settings['looped'] == (spec['looped'] if mode == 'damped' else [])
        assert len(module.pairing_schedule(28, **settings)) == (28 if mode == 'damped' else 28 - len(spec['removed']))


def test_shared_design_import_works_across_devices_without_calibration(tmp_path, monkeypatch):
    module = pairing_pruned
    config = {'device': 'cuda:0', 'checkpoint': '/local/model.pt', 'checkpoint_sha256': 'weights',
              'protocol_sha256': 'protocol'}
    portable = {**config, 'device': 'cuda:1', 'checkpoint': '/teammate/model.pt'}
    design = {'anchor': 10, 'specs': module.pairing_specs(10), 'contract': {
        'mode': 'damped', 'config': portable, 'source_sha256': 'code', 'calibration_pairs': [[0, 1]]}}
    shared = tmp_path / 'shared.json'
    shared.write_text(json.dumps(design))
    monkeypatch.setattr(module, 'load_run',
                        lambda _: (tmp_path, {'splits': {'calibration': [[0, 1]]}}, config))
    monkeypatch.setattr(module, 'pairing_source_hash', lambda: 'code')
    monkeypatch.setattr(module, 'write_json', lambda p, v: p.write_text(json.dumps(v)))
    _, _, _, imported = module.prepare_pairing_experiments(context('pruned', shared_design=shared))
    assert imported['anchor'] == 10
    assert imported['contract']['mode'] == 'pruned'
    assert not (tmp_path / 'pairing_experiments/profile').exists()
