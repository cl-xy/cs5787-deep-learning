"""Contiguous-window removal: plan, report and orchestration."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from team_pipeline import provenance, window_ablation as study, window_report as report


def sweep_artifacts(tmp_path, clip=True):
    profile, root = tmp_path / 'profile', tmp_path / 'sweep'
    profile.mkdir()
    root.mkdir()
    pd.DataFrame({'block': [0, 1, 2], 'mean_feature_change': [0.1, 0.2, 0.3]}).to_csv(
        profile / 'block_scores.csv', index=False)
    base = dict(config={}, pairs=[[1, 1]], runtime={}, shared_code_sha256='same')
    rows = []
    for name, block in [('original', None), ('remove_0', 0), ('remove_1', 1), ('remove_2', 2)]:
        (root / name).mkdir()
        schedule = dict(mode='original' if block is None else 'removal',
                        removed=[] if block is None else [block], depth=3)
        (root / name / 'manifest.json').write_text(json.dumps(dict(base, schedule=schedule)))
        rows.append(dict(variant=name, lpips_mean=0 if block is None else (block + 1) / 10))
    pd.DataFrame(rows).to_csv(root / 'results.csv', index=False)
    if clip:
        pd.DataFrame([dict(row, clip_image_text_cosine_mean=0.3, clip_image_image_cosine_mean=0.9)
                      for row in rows]).to_csv(root / 'results_extended.csv', index=False)
    return profile, root


def window_results(plan):
    rows = [dict(variant='original', lpips_mean=0.0, clip_image_text_cosine_mean=0.31,
                 clip_image_image_cosine_mean=1.0)]
    rows += [dict(variant=name, lpips_mean=0.1 * len(b) + 0.01 * b[0],
                  clip_image_text_cosine_mean=0.3, clip_image_image_cosine_mean=0.8)
             for name, b in plan.items()]
    return pd.DataFrame(rows)


def test_plan_has_every_contiguous_window():
    plan = study.window_plan(28)
    assert len(plan) == 27 + 26
    assert plan['win2_s00'] == [0, 1] and plan['win3_s25'] == [25, 26, 27]
    assert all(b == list(range(b[0], b[0] + len(b))) for b in plan.values())
    assert list(study.window_plan(28, (2, 3, 4))).count('win4_s24') == 1


@pytest.mark.parametrize('sizes', [(), (1,), (2, 2), (4, 'x'), (2.0,), (29,)])
def test_plan_rejects_invalid_sizes(sizes):
    with pytest.raises(ValueError):
        study.window_plan(28, sizes)


@pytest.mark.parametrize('depth', [2, 3.0, True])
def test_plan_rejects_invalid_depth(depth):
    with pytest.raises(ValueError):
        study.window_plan(depth)


def test_table_requires_baseline_every_window_and_finite_metrics():
    plan = study.window_plan(3)
    results = window_results(plan)
    table = report.build_window_table(results, plan)
    assert table[['W', 'start', 'end']].values.tolist() == [[2, 0, 1], [2, 1, 2], [3, 0, 2]]
    with pytest.raises(ValueError):
        report.build_window_table(results[results.variant != 'original'], plan)
    with pytest.raises(ValueError):
        report.build_window_table(results[results.variant != 'win2_s01'], plan)
    results.loc[1, 'lpips_mean'] = float('nan')
    with pytest.raises(ValueError):
        report.build_window_table(results, plan)


@pytest.mark.parametrize('clip', [True, False])
def test_report_writes_table_and_figures(tmp_path, clip):
    profile, sweep = sweep_artifacts(tmp_path, clip)
    plan = study.window_plan(3)
    out = tmp_path / 'analysis'
    table = report.write_window_report(window_results(plan), plan, profile, sweep, out)
    assert len(table) == 3
    for stem in ('window_removal_lpips', 'window_removal_clip'):
        assert (out / f'{stem}.png').is_file() and (out / f'{stem}.pdf').is_file()
    assert len(pd.read_csv(out / 'window_metrics.csv')) == 3
    reference = report.load_single_block_reference(profile, sweep)
    assert reference.W.eq(1).all() and ('clip_image_text_cosine_mean' in reference) is clip


def test_study_runs_plan_in_new_folder_and_requires_sweep(tmp_path, monkeypatch):
    import team_pipeline.runs as runs
    root = tmp_path / 'run'
    profile, sweep = sweep_artifacts(tmp_path)
    args = SimpleNamespace(output=root, repo='r', sizes=(2, 3), keep_checkpoints=False)
    monkeypatch.setattr(runs, 'load_run', lambda a: (root, dict(splits=dict(validation=[[1, 2]])), {'c': 1}))
    with pytest.raises(FileNotFoundError):
        study.run_window_study(args)
    (root / 'ablations').mkdir(parents=True)
    profile.rename(root / 'ablations/profile')
    (root / 'ablations/sweep').mkdir()
    sweep.rename(root / 'ablations/sweep/validation')
    seen = {}

    def fake_run_plan(config, pairs, output, plan, **kwargs):
        seen.update(output=output, pairs=pairs, plan=plan, **kwargs)
        return ['original', *plan]
    monkeypatch.setattr(study, 'run_plan', fake_run_plan)
    monkeypatch.setattr(study, 'evaluate_plan', lambda output, names: window_results(seen['plan']))
    table = study.run_window_study(args)
    assert seen['output'] == root / 'ablations/window/validation'
    assert seen['pairs'] == [[1, 2]] and len(table) == 3
    assert (root / 'ablations/window/validation/analysis/window_metrics.csv').is_file()


def test_new_modules_keep_prepared_runs_loadable():
    assert not {'window_ablation', 'window_report'} & set(provenance.FINGERPRINTED_MODULES)
    assert not any('window' in name for name in provenance.code_sources())
