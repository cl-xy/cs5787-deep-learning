"""Compare normalized feature change and received attention across the original DiT blocks."""
import json
from pathlib import Path

from IPython.display import Image as FeatureAttentionImage, display as display_feature_attention
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .pairing_damped import pairing_attention_capture
from .profiling import FeatureProfiler
from .runtime import cleanup, select_device, write_json
from .sampling import _prepare, generate


def feature_attention_summary(attention, profile, depth):
    """Match first-execution conditional attention and feature change at one timestep."""
    if set(attention) != {(block, 1) for block in range(depth)}:
        raise ValueError('Require one original-model attention map for every block')
    timesteps = {record['timestep'] for record in attention.values()}
    if len(timesteps) != 1:
        raise ValueError('Attention maps must come from the same timestep')
    timestep = timesteps.pop()
    matched = profile.loc[profile['timestep'] == timestep].set_index('block')
    if matched.index.duplicated().any() or set(matched.index) != set(range(depth)):
        raise ValueError('Require one matching conditional feature-change value per block')
    rows = []
    for block in range(depth):
        received = attention[(block, 1)]['map'].detach().cpu().numpy().astype(np.float64)
        if (received.ndim != 2 or not np.isfinite(received).all()
                or (received < 0).any() or not np.isclose(received.sum(), 1., atol=1e-5)):
            raise ValueError(f'Invalid received-attention probability map for block {block}')
        feature = float(matched.loc[block, 'conditional'])
        if not np.isfinite(feature) or feature < 0:
            raise ValueError(f'Invalid normalized feature change for block {block}')
        patches = received.size
        mean = float(received.mean())
        rows.append(dict(block=block, timestep=timestep, patches=patches,
            matched_step_feature_change=feature, mean_attention_received=mean,
            attention_spatial_cv=float(received.std(ddof=0) / mean),
            peak_attention_relative_to_uniform=float(received.max() * patches)))
    frame = pd.DataFrame(rows)
    if frame['patches'].nunique() != 1:
        raise ValueError('All blocks must use the same patch grid')
    return frame


def feature_attention_correlations(frame, feature_column):
    """Descriptive correlations across blocks; constant means have no correlation."""
    x = frame[feature_column].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Feature-change values must be finite')

    def constant(values):
        scale = max(float(np.abs(values).max()), 1e-12)
        return float(np.ptp(values)) <= 1e-6 * scale

    result = {}
    for metric in ('mean_attention_received', 'attention_spatial_cv',
                   'peak_attention_relative_to_uniform'):
        y = frame[metric].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError('Attention summaries must be finite')
        # The spatial mean is analytically 1/N. Never correlate rounding noise.
        if metric == 'mean_attention_received' or constant(x) or constant(y):
            result[metric] = dict(pearson_r=None, spearman_rho=None)
        else:
            result[metric] = dict(pearson_r=float(np.corrcoef(x, y)[0, 1]),
                spearman_rho=float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1]))
    return result


def show_feature_attention_plot(folder):
    """Display the saved graph inline, including with Matplotlib's Agg backend."""
    display_feature_attention(FeatureAttentionImage(
        filename=str(Path(folder) / 'feature_change_vs_attention.png'), width=1500))


@torch.inference_mode()
def plot_block_feature_attention(run_root, split, sample_index=0, sampling_step=None, *,
                                 feature_source='matched_step'):
    """One full original trajectory, all blocks; no pruning/replay or metric reruns."""
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    if feature_source not in {'matched_step', 'calibration_mean'}:
        raise ValueError('feature_source must be matched_step or calibration_mean')
    root = Path(run_root) / 'pairing_experiments'
    split_root = root / split
    baseline = json.loads((split_root / 'original/manifest.json').read_text())
    config, pairs = baseline['config'], baseline['pairs']
    if not 0 <= sample_index < len(pairs):
        raise ValueError('sample_index outside experiment samples')
    if sampling_step is None:
        sampling_step = int(config['sampling_steps']) // 2
    if not 0 <= sampling_step < int(config['sampling_steps']):
        raise ValueError('sampling_step outside diffusion trajectory')
    calibration = None
    if feature_source == 'calibration_mean':
        # These are the selection scores: all calibration images/steps, both CFG branches.
        calibration = pd.read_csv(root / 'profile/block_scores.csv').set_index('block')
        if (calibration.index.duplicated().any() or set(calibration.index) != set(range(28))
                or not np.isfinite(calibration['mean_feature_change']).all()):
            raise ValueError('Require complete saved calibration scores for all 28 blocks')
    label, seed = pairs[sample_index]
    device = select_device(config['device'])
    print(f'Profiling all 28 original blocks: label={label}, seed={seed}, '
          f'sampling step={sampling_step}. One original sampling trajectory.', flush=True)
    model, vae, diffusion = _prepare(config, 'original', (), 1.)
    profiler = None
    try:
        model.to(device)
        vae.to(device)
        if set(model.blocks.retained.keys()) != {str(i) for i in range(28)}:
            raise ValueError('Load the intact 28-block DiT for this comparison')
        with (pairing_attention_capture(model, range(28), sampling_step) as attention,
              FeatureProfiler(model) as profiler):
            image = generate(model, vae, diffusion, label, seed, config['cfg_scale'])
        saved = torch.load(split_root / 'original' / f'image_{sample_index:04d}.pt',
                           map_location='cpu', weights_only=True)
        torch.testing.assert_close(image.cpu(), saved, rtol=1e-4, atol=1e-5)
        frame = feature_attention_summary(attention, profiler.frame(), depth=28)
    finally:
        del profiler, model, vae, diffusion
        cleanup()
    feature_column = 'matched_step_feature_change'
    x_label = 'Normalized feature change (same sample, step and conditional branch)'
    if calibration is not None:
        frame['calibration_feature_change'] = frame['block'].map(calibration['mean_feature_change'])
        feature_column = 'calibration_feature_change'
        x_label = 'Calibration mean normalized feature change (all steps, both CFG branches)'
        print('Aggregation differs: x is the calibration mean; attention is one conditional sample/step.')
    correlations = feature_attention_correlations(frame, feature_column)
    patches = int(frame['patches'].iloc[0])
    uniform = 1. / patches
    print(f'Mean received attention across all {patches} patches is fixed at 1/N = {uniform:.8f}.')
    print('Peak attention and spatial CV measure concentration; correlations are descriptive across blocks.')
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), constrained_layout=True)
    metrics = [
        ('mean_attention_received', 'Mean attention received', 'Spatial mean (fixed at 1/N)'),
        ('attention_spatial_cv', 'Spatial attention variation', 'Spatial std / spatial mean (CV)'),
        ('peak_attention_relative_to_uniform', 'Peak attention received', 'Peak / uniform attention (N × max)'),
    ]
    for ax, (metric, title, y_label) in zip(axes, metrics):
        points = ax.scatter(frame[feature_column], frame[metric], c=frame['block'],
                            cmap='viridis', vmin=0, vmax=27, s=45)
        for row in frame.itertuples(index=False):
            ax.annotate(str(row.block), (getattr(row, feature_column), getattr(row, metric)),
                        xytext=(3, 3), textcoords='offset points', fontsize=8)
        stats = correlations[metric]
        if stats['pearson_r'] is None:
            subtitle = 'Fixed by softmax; correlation undefined' if metric == 'mean_attention_received' else 'Constant values; correlation undefined'
        else:
            subtitle = f'Pearson r={stats["pearson_r"]:.3f}; Spearman rho={stats["spearman_rho"]:.3f}'
        ax.set(title=title+'\n'+subtitle, xlabel=x_label, ylabel=y_label)
        ax.grid(alpha=.2)
    axes[0].axhline(uniform, color='0.4', linestyle='--', linewidth=1)
    axes[0].set_ylim(.95 * uniform, 1.05 * uniform)
    fig.colorbar(points, ax=list(axes), label='Original block index')
    fig.suptitle(f'All 28 original blocks: class {label}, seed {seed}, '
                 f'sampling step {sampling_step}, t={int(frame["timestep"].iloc[0])}')
    folder = (split_root / 'diagnostics' / f'sample_{sample_index:04d}' /
              'feature_attention' / f'step_{sampling_step:03d}_{feature_source}')
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / 'block_feature_attention.csv', index=False)
    torch.save(attention, folder / 'attention_maps.pt')
    write_json(folder / 'analysis.json', dict(config=config, split=split,
        sample_index=sample_index, label=label, seed=seed, sampling_step=sampling_step,
        timestep=int(frame['timestep'].iloc[0]), feature_source=feature_source,
        feature_column=feature_column, attention_branch='conditional',
        attention='Original model, first execution; 7C mean over heads and queries per key patch',
        spatial_mean_invariant='sum over key patches = 1, hence spatial mean = 1/N',
        correlations=correlations,
        caveat='One sample and timestep. Across-block correlations do not establish causality or generalization.'))
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'feature_change_vs_attention.{extension}', dpi=180)
    plt.close(fig)
    show_feature_attention_plot(folder)
    print('Saved all-block data, maps and plots:', folder)
    return frame, correlations


def analyze_feature_attention(run_root, split, diagnostic_dir, *, feature_source='matched_step'):
    """Display an existing all-block plot or compute it for the sample and step from 7C."""
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    if feature_source not in {'matched_step', 'calibration_mean'}:
        raise ValueError('feature_source must be matched_step or calibration_mean')
    feature_attention_context = json.loads((Path(diagnostic_dir) / 'diagnostics.json').read_text())
    feature_attention_root = Path(run_root) / 'pairing_experiments' / split
    feature_attention_folder = (feature_attention_root / 'diagnostics' /
        f'sample_{feature_attention_context["sample_index"]:04d}' / 'feature_attention' /
        f'step_{feature_attention_context["sampling_step"]:03d}_{feature_source}')
    feature_attention_saved = ['block_feature_attention.csv', 'analysis.json',
                               'feature_change_vs_attention.png']
    if all((feature_attention_folder / name).is_file() for name in feature_attention_saved):
        feature_attention_metadata = json.loads((feature_attention_folder / 'analysis.json').read_text())
        feature_attention_baseline = json.loads(
            (feature_attention_root / 'original/manifest.json').read_text())
        if (feature_attention_metadata['config'] != feature_attention_baseline['config'] or
                feature_attention_metadata['split'] != split or
                feature_attention_metadata['feature_source'] != feature_source or
                any(feature_attention_metadata[key] != feature_attention_context[key]
                    for key in ['sample_index', 'label', 'seed', 'sampling_step'])):
            raise ValueError('Saved graph does not match 7C and the original experiment manifest')
        feature_attention_table = pd.read_csv(feature_attention_folder / 'block_feature_attention.csv')
        if feature_attention_table['block'].tolist() != list(range(28)):
            raise ValueError('Saved graph data must contain all 28 blocks in order')
        feature_attention_stats = feature_attention_correlations(
            feature_attention_table, feature_attention_metadata['feature_column'])
        print('Displaying saved all-block graph. No additional model inference.')
        show_feature_attention_plot(feature_attention_folder)
        return feature_attention_table, feature_attention_stats
    return plot_block_feature_attention(
        run_root, split, sample_index=feature_attention_context['sample_index'],
        sampling_step=feature_attention_context['sampling_step'], feature_source=feature_source,
    )
