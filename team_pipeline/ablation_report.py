"""Block ablation plots from saved, matched single-block removal results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .evaluation import check_manifests_consistent


def find_ablation_report_run(output_base, split='validation', current=None):
    """Prefer the current saved sweep, otherwise the newest available sweep."""
    def has_inputs(root):
        return ((root / 'ablations/profile/block_scores.csv').is_file()
                and (root / 'ablations/sweep' / split / 'results.csv').is_file())

    if current is not None and has_inputs(Path(current)):
        return Path(current)
    candidates = [root for root in Path(output_base).glob('*') if has_inputs(root)]
    if not candidates:
        raise FileNotFoundError(
            f'No saved {split} ablation sweep found under {output_base}. '
            'Set ABLATION_REPORT_RUN_ROOT to a saved ablation run, '
            'or complete the section 13 block sweep first.')
    return max(candidates, key=lambda root:
               (root / 'ablations/sweep' / split / 'results.csv').stat().st_mtime_ns)


def load_block_ablation(profile_root, split_root):
    """Join by original block ID, requiring a complete, finite removal-only sweep."""
    root = Path(split_root)
    scores = pd.read_csv(Path(profile_root) / 'block_scores.csv')
    if scores.block.tolist() and sorted(scores.block.tolist()) != list(range(len(scores))):
        raise ValueError('Feature scores must contain every block exactly once')
    reference = json.loads((root / 'original/manifest.json').read_text())
    depth = reference['schedule']['depth']
    if reference['schedule']['mode'] != 'original' or reference['schedule']['removed']:
        raise ValueError('Reference must be the intact DiT')
    rows = []
    for row in pd.read_csv(root / 'results.csv').to_dict('records'):
        name = row['variant']
        if Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Invalid variant name')
        manifest = json.loads((root / name / 'manifest.json').read_text())
        check_manifests_consistent(reference, manifest, name)
        schedule = manifest['schedule']
        if name == 'original':
            continue
        if schedule['mode'] != 'removal' or len(schedule['removed']) != 1:
            raise ValueError('Expected single-block removal without looping')
        rows.append(dict(block=schedule['removed'][0], variant=name,
                         lpips_mean=row['lpips_mean']))
    removed = pd.DataFrame(rows, columns=['block', 'variant', 'lpips_mean'])
    if (len(scores) != depth or sorted(removed.block.tolist()) != list(range(depth))):
        raise ValueError('Sweep must contain every block exactly once')
    frame = scores[['block', 'mean_feature_change']].merge(removed, on='block', validate='one_to_one')
    if not np.isfinite(frame[['mean_feature_change', 'lpips_mean']].to_numpy()).all():
        raise ValueError('Feature changes and LPIPS must be finite')
    return frame.sort_values('block').reset_index(drop=True)


def _save(fig, output, stem):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = {ext: output / f'{stem}.{ext}' for ext in ('png', 'pdf')}
    for path in paths.values():
        fig.savefig(path, dpi=180)
    return paths


def plot_feature_change_vs_lpips(frame, output):
    """Each point is one block; LPIPS compares its removal with intact DiT."""
    fig = Figure(figsize=(8, 6), layout='constrained')
    ax = fig.subplots()
    for mask, color, label in (
        (frame.block <= 9, 'tab:blue', 'Early blocks (0–9)'),
        ((frame.block > 9) & (frame.block < 19), 'tab:orange', 'Middle blocks (10–18)'),
        (frame.block >= 19, 'tab:green', 'Late blocks (19+)'),
    ):
        subset = frame.loc[mask]
        ax.scatter(subset.mean_feature_change, subset.lpips_mean, color=color, label=label)
    ax.legend(title='Zero-based block IDs')
    for row in frame.itertuples():
        ax.annotate(str(row.block), (row.mean_feature_change, row.lpips_mean),
                    xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Mean normalized feature change Δ (calibration)',
           ylabel='Paired LPIPS vs intact DiT after removal',
           title='Single-block removal: feature change vs perceptual deviation')
    return _save(fig, output, 'feature_change_vs_lpips')


def write_block_group_ols(frame, output):
    """Fit unweighted OLS with intercept to block means; export separate plots."""
    from scipy.stats import t

    rows = []
    fits = []
    for group, mask, color in (
        ('early', frame.block <= 9, 'tab:blue'),
        ('middle', (frame.block > 9) & (frame.block < 19), 'tab:orange'),
        ('late', frame.block >= 19, 'tab:green'),
    ):
        subset = frame.loc[mask].sort_values('block')
        x = subset.mean_feature_change.to_numpy(dtype=float)
        y = subset.lpips_mean.to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'{group}: feature changes and LPIPS must be finite')
        if len(x) < 2 or np.unique(x).size < 2:
            raise ValueError(f'{group}: OLS requires at least two distinct feature changes')
        # Centering gives the OLS slope with an independently estimated intercept.
        centered_x = x - x.mean()
        slope = float(centered_x @ (y - y.mean()) / (centered_x @ centered_x))
        intercept = float(y.mean() - slope * x.mean())
        residual_ss = float(np.sum((y - (intercept + slope * x)) ** 2))
        total_ss = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1 - residual_ss / total_ss if total_ss > 0 else np.nan
        # Classical two-sided Student-t intervals, with n - 2 residual degrees
        # of freedom (independent, homoskedastic normal errors assumed).
        df_resid = len(x) - 2
        slope_margin = intercept_margin = np.nan
        if df_resid > 0:
            residual_variance = residual_ss / df_resid
            sxx = float(centered_x @ centered_x)
            critical = float(t.ppf(0.975, df_resid))
            slope_margin = critical * np.sqrt(residual_variance / sxx)
            intercept_margin = critical * np.sqrt(
                residual_variance * (1 / len(x) + x.mean() ** 2 / sxx))
        rows.append(dict(group=group, n_blocks=len(x), intercept=intercept,
                         slope=slope, r_squared=r_squared, df_resid=df_resid,
                         slope_ci95_lower=slope - slope_margin,
                         slope_ci95_upper=slope + slope_margin,
                         intercept_ci95_lower=intercept - intercept_margin,
                         intercept_ci95_upper=intercept + intercept_margin))
        fits.append((subset, color, rows[-1]))

    for subset, color, fit in fits:
        fig = Figure(figsize=(8, 6), layout='constrained')
        ax = fig.subplots()
        ax.scatter(subset.mean_feature_change, subset.lpips_mean, color=color)
        x_line = np.linspace(subset.mean_feature_change.min(),
                             subset.mean_feature_change.max(), 100)
        ax.plot(x_line, fit['intercept'] + fit['slope'] * x_line,
                color=color, linestyle=':', linewidth=2, label='OLS fit')
        for row in subset.itertuples():
            ax.annotate(str(row.block), (row.mean_feature_change, row.lpips_mean),
                        xytext=(4, 4), textcoords='offset points', fontsize=8)
        r_label = (f"$R^2 = {fit['r_squared']:.3f}$" if np.isfinite(fit['r_squared'])
                   else '$R^2$ undefined (constant LPIPS)')
        ax.text(0.97, 0.03, r_label, transform=ax.transAxes, ha='right', va='bottom',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        ax.set(xlabel='Mean normalized feature change Δ (calibration)',
               ylabel='Paired LPIPS vs intact DiT after removal',
               title=f"{fit['group'].capitalize()} blocks {subset.block.min()}–{subset.block.max()} (zero based)")
        ax.legend(loc='upper left')
        _save(fig, output, f"feature_change_vs_lpips_ols_{fit['group']}")
    table = pd.DataFrame(rows)
    table.to_csv(Path(output) / 'block_group_ols.csv', index=False)
    return table


def depth_partitions(depth):
    """Three contiguous thirds; indivisible remainder goes to earlier partitions."""
    if not isinstance(depth, int) or depth < 3:
        raise ValueError('Depth must be an integer of at least three')
    return np.array_split(np.arange(depth), 3)


def _mark_partitions(ax, depth):
    groups = depth_partitions(depth)
    for name, group in zip(('early', 'middle', 'late'), groups):
        ax.text(float(group.mean()), 1.01, name, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom')
    for group in groups[:-1]:
        ax.axvline(group[-1] + 0.5, color='gray', linestyle='--', linewidth=1)
    ax.set_xlim(-0.5, depth - 0.5)


def plot_block_lpips(frame, output):
    """Depth-wise removal LPIPS with early/middle/late boundaries."""
    frame = frame.sort_values('block')
    fig = Figure(figsize=(11, 5), layout='constrained')
    ax = fig.subplots()
    ax.plot(frame.block, frame.lpips_mean, 'o-')
    ax.set(xlabel='Block removed (zero based)', ylabel='Paired LPIPS vs intact DiT')
    ax.set_xticks(frame.block)
    _mark_partitions(ax, len(frame))
    return _save(fig, output, 'block_removal_lpips')


def plot_block_ablation_heatmap(frame, output):
    """Align feature change and removal LPIPS; separate color scales retain units."""
    frame = frame.sort_values('block')
    fig = Figure(figsize=(15, 5), layout='constrained')
    axes = fig.subplots(2, 1)
    for ax, column, label in zip(axes, ('mean_feature_change', 'lpips_mean'),
                                  ('Normalized feature change Δ', 'Removal paired LPIPS')):
        values = frame[column].to_numpy()[None, :]
        image = ax.imshow(values, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        ax.set_yticks([0], [label])
        ax.set_xticks(range(len(frame)), frame.block)
        for index, value in enumerate(values[0]):
            ax.text(index, 0, f'{value:.3f}', ha='center', va='center', fontsize=7,
                    color='white' if image.norm(value) > 0.6 else 'black')
        _mark_partitions(ax, len(frame))
        fig.colorbar(image, ax=ax, label=label)
    axes[-1].set_xlabel('Block removed (zero based)')
    return _save(fig, output, 'block_ablation_heatmap')


def write_ablation_report(profile_root, split_root):
    """Export the joined table and all three requested plots without inference."""
    frame = load_block_ablation(profile_root, split_root)
    output = Path(split_root) / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'block_ablation.csv', index=False)
    for plot in (plot_feature_change_vs_lpips, plot_block_lpips, plot_block_ablation_heatmap):
        plot(frame, output)
    return frame


def write_top_r_report(results, plan, output):
    """Plot LPIPS and both CLIP scores, including R=0; export exploratory slopes."""
    counts = {'original': 0, **{name: len(blocks) for name, blocks in plan.items()}}
    if set(results.variant) != set(counts) or results.variant.duplicated().any():
        raise ValueError('Top-R results must include the intact baseline and every planned count')
    metrics = ['lpips_mean', 'clip_image_text_cosine_mean', 'clip_image_image_cosine_mean']
    if not np.isfinite(results[metrics].to_numpy()).all():
        raise ValueError('Top-R metrics must be finite')
    table = results.copy()
    table['R'] = table.variant.map(counts)
    table = table.sort_values('R').reset_index(drop=True)
    table['lpips_increase_per_block'] = table.lpips_mean.diff() / table.R.diff()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'top_r_metrics.csv', index=False)
    positive = table[table.lpips_increase_per_block > 0]
    candidate = dict(R=None, previous_R=None, slope=None,
                     interpretation='Largest positive adjacent LPIPS slope; exploratory, not a confirmed knee')
    if not positive.empty:
        index = positive.lpips_increase_per_block.idxmax()
        candidate.update(R=int(table.loc[index, 'R']), previous_R=int(table.loc[index-1, 'R']),
                         slope=float(table.loc[index, 'lpips_increase_per_block']))
    (output / 'largest_lpips_rise.json').write_text(json.dumps(candidate, indent=2) + '\n')
    fig = Figure(figsize=(15, 4), layout='constrained')
    for ax, column, label in zip(fig.subplots(1, 3), metrics,
                                 ['Paired LPIPS vs intact DiT', 'CLIP image–text cosine',
                                  'CLIP image–image cosine vs intact DiT']):
        ax.plot(table.R, table[column], 'o-')
        ax.set(xlabel='Number of blocks removed R', ylabel=label)
        ax.set_xticks(table.R)
        ax.grid(alpha=0.2)
    _save(fig, output, 'top_r_metrics')
    return table
