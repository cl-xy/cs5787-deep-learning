"""Tables and plots for contiguous multi-block removal, aligned with the single-block sweep."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .ablation_report import _mark_partitions, _save, load_block_ablation

CLIP_METRICS = ('clip_image_text_cosine_mean', 'clip_image_image_cosine_mean')
METRICS = ('lpips_mean', *CLIP_METRICS)
CLIP_LABELS = ('CLIP image–text cosine', 'CLIP image–image cosine vs intact DiT')


def build_window_table(results, plan):
    """One row per planned window: size, start/end block and the three metrics."""
    names = set(results.variant)
    if results.variant.duplicated().any() or names != {'original', *plan}:
        raise ValueError('Window results must include the intact baseline and every planned window')
    rows = results.set_index('variant').loc[list(plan), list(METRICS)]
    if not np.isfinite(rows.to_numpy()).all():
        raise ValueError('Window metrics must be finite')
    table = pd.DataFrame(dict(
        variant=list(plan), W=[len(b) for b in plan.values()],
        start=[min(b) for b in plan.values()], end=[max(b) for b in plan.values()]))
    for window in plan.values():
        if window != list(range(window[0], window[0] + len(window))):
            raise ValueError('Each window must be contiguous and ascending')
    return pd.concat([table, rows.reset_index(drop=True)], axis=1).sort_values(
        ['W', 'start']).reset_index(drop=True)


def load_single_block_reference(profile_root, sweep_root):
    """W=1 points from the existing sweep; CLIP columns are included when available."""
    frame = load_block_ablation(profile_root, sweep_root).rename(columns={'block': 'start'})
    frame['W'] = 1
    extended = Path(sweep_root) / 'results_extended.csv'
    if extended.is_file():
        clip = pd.read_csv(extended)
        if {'variant', *CLIP_METRICS} <= set(clip.columns):
            frame = frame.merge(clip[['variant', *CLIP_METRICS]], on='variant', how='left')
    return frame[['W', 'start', *[m for m in METRICS if m in frame.columns]]]


def _lines(ax, table, reference, column):
    if reference is not None and column in reference.columns and reference[column].notna().all():
        ax.plot(reference.start, reference[column], 'o--', color='gray', label='W=1 (single block)')
    for size, group in table.groupby('W'):
        ax.plot(group.start, group[column], 'o-', label=f'W={size}')
    ax.grid(alpha=0.2)


def _finish(ax, depth):
    ax.set_xticks(range(depth))
    _mark_partitions(ax, depth)
    ax.set_xlabel('First block of removed window (zero based)')
    ax.legend()


def plot_window_lpips(table, reference, depth, output):
    """Paired LPIPS against window start, one line per window size."""
    fig = Figure(figsize=(11, 5), layout='constrained')
    ax = fig.subplots()
    _lines(ax, table, reference, 'lpips_mean')
    ax.set_ylabel('Paired LPIPS vs intact DiT')
    _finish(ax, depth)
    return _save(fig, output, 'window_removal_lpips')


def plot_window_clip(table, reference, depth, output):
    """CLIP image–text and image–image cosines against window start."""
    fig = Figure(figsize=(11, 8), layout='constrained')
    for ax, column, label in zip(fig.subplots(2, 1), CLIP_METRICS, CLIP_LABELS):
        _lines(ax, table, reference, column)
        ax.set_ylabel(label)
        _finish(ax, depth)
    return _save(fig, output, 'window_removal_clip')


def write_window_report(results, plan, profile_root, sweep_root, output):
    """Export ``window_metrics.csv`` and the LPIPS and CLIP charts without inference."""
    table = build_window_table(results, plan)
    reference = load_single_block_reference(profile_root, sweep_root)
    depth = int(reference.start.max()) + 1
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'window_metrics.csv', index=False)
    plot_window_lpips(table, reference, depth, output)
    plot_window_clip(table, reference, depth, output)
    return table
