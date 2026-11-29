"""Contiguous multi-block removal study. Run ``python -m team_pipeline.window_ablation --help``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ablation import evaluate_plan, run_plan
from .window_report import write_window_report

DEFAULT_SIZES = (2, 3)


def window_plan(depth, sizes=DEFAULT_SIZES):
    """Every window of each size: ``win{W}_s{start}`` removes blocks start..start+W-1."""
    if type(depth) is not int or depth < 3:
        raise ValueError('Depth must be an integer of at least three')
    sizes = tuple(sizes)
    if (not sizes or len(set(sizes)) != len(sizes)
            or any(type(w) is not int or not 2 <= w <= depth for w in sizes)):
        raise ValueError('Window sizes must be unique integers from 2 to depth')
    return {f'win{w}_s{start:02d}': list(range(start, start + w))
            for w in sizes for start in range(depth - w + 1)}


def run_window_study(args):
    """Notebook/CLI entry point; reuses the prepared run's validation pairs and sweep."""
    from .runs import load_run
    root, protocol, config = load_run(args)
    profile = root / 'ablations/profile'
    sweep = root / 'ablations/sweep/validation'
    reference = sweep / 'original/manifest.json'
    if not reference.is_file() or not (profile / 'block_scores.csv').is_file():
        raise FileNotFoundError('Run the single-block sweep first: it supplies the depth and '
                                'the W=1 reference (ablations/sweep and ablations/profile)')
    plan = window_plan(json.loads(reference.read_text())['schedule']['depth'],
                       getattr(args, 'sizes', DEFAULT_SIZES))
    output = root / 'ablations/window/validation'
    names = run_plan(config, protocol['splits']['validation'], output, plan,
                     evidence=dict(study='contiguous_window', sizes=sorted({len(b) for b in plan.values()})),
                     keep_checkpoints=getattr(args, 'keep_checkpoints', False))
    results = evaluate_plan(output, names)
    return write_window_report(results, plan, profile, sweep, output / 'analysis')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='Prepared run root')
    parser.add_argument('--repo', default='third_party/DiT')
    parser.add_argument('--sizes', type=int, nargs='+', default=list(DEFAULT_SIZES),
                        help='Window sizes (default: 2 3)')
    parser.add_argument('--keep-checkpoints', action=argparse.BooleanOptionalAction, default=False)
    print(run_window_study(parser.parse_args(argv)).to_string(index=False))


if __name__ == '__main__':
    main()
