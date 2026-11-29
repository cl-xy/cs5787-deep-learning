"""Pairing experiments, two-block Damped design."""
import hashlib
import inspect
import json
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import subprocess
import sys
import torch
from IPython.display import Image, display
from contextlib import contextmanager
from pathlib import Path
from torch import nn
from torch.nn import functional as F

from xsa_method import ScheduledBlocks
from .evaluation import compare_results, comparison_grid
from .extended_metrics import _extra_version, evaluate_fid_tpips
from .imagenette_damped import prepare_imagenette_reference
from .provenance import shared_code_hash
from .runs import load_run
from .runtime import _cleanup, environment, select_device, write_json
from .sampling import _prepare, calibrate, generate, run_variant


def pairing_schedule(depth, removed, looped):
    """Retained order, followed by one ordered replay after the last source's first pass."""
    removed, looped = list(removed), list(looped)
    for values in (removed, looped):
        if values != sorted(set(values)) or any(type(i) is not int or not 0 <= i < depth for i in values):
            raise ValueError('Indices must be unique, ascending, zero-based integers in range')
    if not removed:
        raise ValueError('Remove at least one block')
    if set(removed) & set(looped) or (looped and len(looped) != len(removed)):
        raise ValueError('Replay retained blocks only; extra executions must equal removals')
    schedule = []
    for index in range(depth):
        if index in removed:
            continue
        schedule.append((index, 1., False))
        if looped and index == looped[-1]:
            schedule.extend((source, .5, True) for source in looped)
    return schedule


def pairing_specs(anchors, lowest_blocks):
    """Five equal-budget trials; the low-removal/high-replay trial is always last."""
    anchors, lowest_blocks = list(anchors), list(lowest_blocks)
    for values in (anchors, lowest_blocks):
        if (len(values) != 2 or values != sorted(set(values))
                or any(type(i) is not int or not 1 <= i <= 26 for i in values)):
            raise ValueError('Select two unique ascending interior block indices (1..26)')
    if set(anchors) & set(lowest_blocks):
        raise ValueError('Highest and lowest selections overlap; cannot remove a replay source')
    # Keep both anchors when adjacent: take the nearest unused retained predecessor
    # for each. For anchors [25,26], this removes [23,24], not an anchor itself.
    before = []
    for anchor in anchors:
        candidates = [i for i in range(anchor - 1, -1, -1)
                      if i not in anchors and i not in before]
        if not candidates:
            raise ValueError('Selected anchors have fewer than two available predecessors')
        before.append(candidates[0])
    specs = [
        dict(name='feature_before', group='feature', removed=sorted(before), looped=anchors),
        dict(name='position_late', group='position', removed=[22,23], looped=[20,21]),
        dict(name='position_middle', group='position', removed=[16,17], looped=[14,15]),
        dict(name='position_early', group='position', removed=[11,12], looped=[9,10]),
        dict(name='feature_low_remove_high_loop', group='feature',
             removed=lowest_blocks, looped=anchors),
    ]
    for spec in specs:
        if len(spec['removed']) != 2 or len(spec['looped']) != 2:
            raise ValueError('Every damped trial must remove and replay two blocks')
        pairing_schedule(28, spec['removed'], spec['looped'])
    return specs


class PairingBlocks(nn.Module):
    def __init__(self, blocks, removed, looped):
        super().__init__()
        blocks = list(blocks)
        self.depth = len(blocks)
        self.removed, self.looped = list(removed), list(looped)
        self.schedule = pairing_schedule(self.depth, removed, looped)
        self.retained = nn.ModuleDict({str(i): block for i, block in enumerate(blocks) if i not in removed})

    def __len__(self):
        return len(self.schedule)

    def __iter__(self):
        for source, scale, repeat in self.schedule:
            block = self.retained[str(source)]
            yield ScheduledBlocks._damped(block, scale) if repeat else block

    def metadata(self):
        return dict(mode='custom', builder='build_pairing_model', depth=self.depth,
                    removed=self.removed, looped=self.looped,
                    retained=list(map(int, self.retained.keys())),
                    damping_policy='inverse_k', alpha='inverse_k',
                    order='retained ascending; replay loop sequence after its first pass',
                    execution_schedule=[dict(source=i, scale=a, replacement=r, iteration=2 if r else 1)
                                        for i, a, r in self.schedule])


def build_pairing_model(model, settings):
    model.blocks = PairingBlocks(model.blocks.retained.values(), settings['removed'], settings['looped'])
    return model


def pairing_source_hash():
    objects = [pairing_schedule, pairing_specs, build_pairing_model,
               select_pairing_anchors, pairing_selection, pairing_portable_config,
               prepare_pairing_experiments, pairing_complete, run_pairing_experiments]
    objects += [v for v in vars(PairingBlocks).values() if inspect.isfunction(v)]
    return hashlib.sha256('\n'.join(inspect.getsource(o) for o in objects).encode()).hexdigest()


def select_pairing_anchors(frame):
    """Rank calibration-only mean normalized feature changes; ties use block index."""
    matrix = frame.groupby(['block', 'timestep'])['mean_cfg'].mean().unstack()
    if list(matrix.index) != list(range(28)) or matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Require complete finite calibration for all 28 blocks')
    scores = matrix.mean(axis=1).rename('mean_feature_change')
    # Preserve the existing anchor policy: protect the first and last blocks.
    ranked = scores.loc[1:26].rename_axis('block').reset_index()
    high = ranked.sort_values(['mean_feature_change', 'block'], ascending=[False, True])
    low = ranked.sort_values(['mean_feature_change', 'block'], ascending=[True, True])
    anchors = sorted(high.head(2)['block'].astype(int).tolist())
    lowest_blocks = sorted(low.head(2)['block'].astype(int).tolist())
    pairing_specs(anchors, lowest_blocks)  # Validate before any variant generation.
    return anchors, lowest_blocks, scores


def pairing_selection(design, names=None):
    """Select generated variants for diagnostics/evaluation; optional last trial may be absent."""
    available = ['original'] + [s['name'] + '_damped' for s in design['specs']]
    names = available if names is None else list(names)
    if (not names or names[0] != 'original' or len(names) != len(set(names))
            or any(name not in available for name in names)):
        raise ValueError('Use original followed by unique variants from this Damped design')
    specs = [s for s in design['specs'] if s['name'] + '_damped' in names]
    return specs, names


def prepare_pairing_experiments(ctx):
    if ctx.mode != 'damped':
        raise ValueError('This notebook runs the two-block Damped design only')
    root, protocol, config = load_run(ctx.run_args)
    output = root / 'pairing_experiments'
    output.mkdir(exist_ok=True)
    frozen_path = output / 'design.json'
    contract = dict(config=config, mode='damped', design_version=2,
                    calibration_pairs=protocol['splits']['calibration'],
                    source_sha256=pairing_source_hash())
    if frozen_path.exists():
        design = json.loads(frozen_path.read_text())
        if (design['contract'] != contract
                or design.get('specs') != pairing_specs(design['anchors'], design['lowest_blocks'])):
            raise ValueError('Pairing code/settings changed; use a new prepared run')
        return output, protocol, config, design
    if ctx.shared_design is not None:
        shared = json.loads(Path(ctx.shared_design).expanduser().read_text())
        if (shared['contract'].get('design_version') != 2
                or shared['contract'].get('mode') != 'damped'
                or pairing_portable_config(shared['contract']['config']) != pairing_portable_config(config)
                or shared['contract']['calibration_pairs'] != protocol['splits']['calibration']
                or shared['contract']['source_sha256'] != pairing_source_hash()
                or shared['specs'] != pairing_specs(shared['anchors'], shared['lowest_blocks'])):
            raise ValueError('Shared design does not match this two-block Damped protocol/code')
        design = {**shared, 'contract': contract}
        write_json(frozen_path, design)
        return output, protocol, config, design
    profile_dir = output / 'profile'
    profile_path = profile_dir / 'feature_changes.csv'
    if profile_path.exists():
        calibration = json.loads((profile_dir / 'calibration_manifest.json').read_text())
        if calibration != dict(config=config, pairs=protocol['splits']['calibration']):
            raise ValueError('Calibration settings differ')
        frame = pd.read_csv(profile_path)
    else:
        frame = calibrate(config, protocol['splits']['calibration'], profile_dir)
    anchors, lowest_blocks, scores = select_pairing_anchors(frame)
    scores.to_csv(profile_dir / 'block_scores.csv', index_label='block')
    design = dict(contract=contract, anchors=anchors, lowest_blocks=lowest_blocks,
                  specs=pairing_specs(anchors, lowest_blocks),
                  selection='Two highest and two lowest calibration mean normalized feature changes among blocks 1..26; ties favor lower block indices',
                  budgets=dict(removed=2, replayed=2, unique_blocks=26, block_calls=28),
                  update='First pass full update; each ordered replay uses half the residual update')
    write_json(frozen_path, design)
    return output, protocol, config, design


def pairing_complete(folder, config, pairs, metadata):
    """Skip only complete runs with the same settings; never mix partial outputs."""
    if not folder.exists():
        return False
    manifest_path = folder / 'manifest.json'
    if not manifest_path.exists():
        raise ValueError(f'Incomplete run: {folder}; move it aside before retrying')
    manifest = json.loads(manifest_path.read_text())
    if (manifest['config'] != config or manifest['pairs'] != pairs
            or manifest['method_metadata'] != metadata
            or manifest['shared_code_sha256'] != shared_code_hash()
            or manifest['runtime'] != environment(config['device'])):
        raise ValueError(f'Existing run differs: {folder}')
    expected = pd.DataFrame([(i,*p) for i,p in enumerate(pairs)], columns=['index','label','seed'])
    if not (folder / 'samples.csv').exists():
        raise ValueError(f'Incomplete run: {folder}')
    actual = pd.read_csv(folder / 'samples.csv')
    if not actual[['index','label','seed']].equals(expected) or not (folder / 'grid.png').exists():
        raise ValueError(f'Incomplete run: {folder}')
    for i in range(len(pairs)):
        for suffix in ('pt','png'):
            if not (folder / f'image_{i:04d}.{suffix}').is_file():
                raise ValueError(f'Missing sample {i}: {folder}')
    return True


def run_pairing_experiments(ctx, split='validation', *, include_low_high=True):
    if split not in {'validation','test'}:
        raise ValueError('Use validation or test')
    output, protocol, config, design = prepare_pairing_experiments(ctx)
    specs = [s for s in design['specs']
             if include_low_high or s['name'] != 'feature_low_remove_high_loop']
    pairs = protocol['splits'][split]
    names = ['original']
    jobs = [('original', None)]
    for spec in specs:
        name = spec['name'] + '_damped'
        names.append(name)
        jobs.append((name, dict(removed=spec['removed'], looped=spec['looped'])))
    print('Highest-change replay sources:', design['anchors'])
    print('Lowest-change removal sources:', design['lowest_blocks'])
    for name, settings in jobs:
        metadata = dict(experiment='pairings', design_sha256=design['contract']['source_sha256'], settings=settings)
        folder = output / split / name
        if pairing_complete(folder, config, pairs, metadata):
            print('Already complete:', name)
            continue
        transform = None if settings is None else lambda model, s=settings: build_pairing_model(model, s)
        run_variant(config, pairs, folder, model_transform=transform,
                    method_metadata=metadata, keep_checkpoint=ctx.run_args.keep_checkpoints)
    return output / split, names, design


def evaluate_pairing_experiments(ctx, split='validation', *, names=None):
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    # Install optional metric packages only after the selected generation/diagnostics finish.
    output = Path(ctx.run_args.output) / 'pairing_experiments'
    design = json.loads((output / 'design.json').read_text())
    _, names = pairing_selection(design, names)
    split_root = output / split
    compare_results(split_root, names)
    baseline = json.loads((split_root / 'original/manifest.json').read_text())
    comparison_grid(split_root, names, baseline['pairs'], count=1)
    reference, description = prepare_imagenette_reference(
        ctx.metrics.imagenette_source_root, ctx.metrics.imagenette_prepared_root, baseline['pairs'],
        images_per_class=ctx.metrics.fid_real_images_per_class, image_size=baseline['config']['image_size'], seed=0)
    if _extra_version('clean-fid') == 'not-installed':
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'clean-fid', 'scipy<1.18'], check=True)
    result = evaluate_fid_tpips(split_root, names, fid_reference_dir=reference,
        fid_reference_description=description, tpips_factors=(), fid_device=ctx.metrics.fid_device)
    display(result)
    print('Saved Damped metrics. Section 9 displays the report without Pruned results.')
    return result


def pairing_portable_config(config):
    # Local checkpoint location and device may differ; checkpoint SHA/protocol/code must match.
    return {k:v for k,v in config.items() if k not in {'device','checkpoint'}}


@contextmanager
def pairing_attention_capture(model, selected, sampling_step):
    """Read Q/K from the actual attention input; keep conditional CFG maps only."""
    records, handles, counts = {}, [], {}
    state = dict(step=-1, timestep=None)

    def before_timestep(module, args):
        state['step'] += 1
        state['timestep'] = int(args[0][0].item())
        counts.clear()

    def attention_hook(index):
        def hook(attn, args):
            counts[index] = counts.get(index, 0) + 1
            if state['step'] != sampling_step:
                return
            # Official timm Attention: [B,N,C] -> [3,B,heads,N,head_dim].
            x = args[0][:1]  # conditional branch of this single CFG sample
            b, n, c = x.shape
            qkv = attn.qkv(x).reshape(b, n, 3, attn.num_heads, c // attn.num_heads).permute(2,0,3,1,4)
            q, k = qkv[0], qkv[1]
            q = getattr(attn, 'q_norm', nn.Identity())(q)
            k = getattr(attn, 'k_norm', nn.Identity())(k)
            weights = ((q.float() * attn.scale) @ k.float().transpose(-2,-1)).softmax(dim=-1)
            side = math.isqrt(n)
            if side * side != n:
                raise ValueError('Expected square DiT patch grid without a CLS token')
            # Attention received by each key patch, averaged over heads and queries.
            records[(index, counts[index])] = dict(
                map=weights.mean(dim=(0,1,2)).reshape(side,side).cpu(),
                timestep=state['timestep'])
        return hook

    try:
        handles.append(model.t_embedder.register_forward_pre_hook(before_timestep))
        for index in sorted(set(selected)):
            if str(index) in model.blocks.retained:
                handles.append(model.blocks.retained[str(index)].attn.register_forward_pre_hook(attention_hook(index)))
        yield records
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def diagnose_pairing_experiments(ctx, split='validation', sample_index=0, sampling_step=None, *, names=None):
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    output = Path(ctx.run_args.output) / 'pairing_experiments'
    design = json.loads((output / 'design.json').read_text())
    specs, names = pairing_selection(design, names)
    split_root = output / split
    baseline = json.loads((split_root / 'original/manifest.json').read_text())
    config, pairs = baseline['config'], baseline['pairs']
    if not 0 <= sample_index < len(pairs):
        raise ValueError('sample_index outside experiment samples')
    if sampling_step is None:
        sampling_step = int(config['sampling_steps']) // 2
    if not 0 <= sampling_step < int(config['sampling_steps']):
        raise ValueError('sampling_step outside diffusion trajectory')
    label, seed = pairs[sample_index]
    folder = split_root / 'diagnostics' / f'sample_{sample_index:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    selected = sorted({i for s in specs for key in (('removed','looped') if ctx.mode == 'damped' else ('removed',)) for i in s[key]})
    device = select_device(config['device'])
    model, vae, diffusion = _prepare(config, 'original', (), 1)
    try:
        model.to(device); vae.to(device)
        original_blocks = model.blocks
        with pairing_attention_capture(model, selected, sampling_step) as original_attention:
            original_image = generate(model, vae, diffusion, label, seed, config['cfg_scale'])
        # Ensure the diagnostic is actually the saved experiment's sample.
        saved = torch.load(split_root / 'original' / f'image_{sample_index:04d}.pt', weights_only=True)
        torch.testing.assert_close(original_image, saved, rtol=1e-4, atol=1e-5)
        maps, replay_attention = {}, {}
        for index in selected:
            # Counterfactual whole-trajectory ablation, one original block at a time.
            model.blocks = PairingBlocks(original_blocks.retained.values(), [index], [])
            ablated = generate(model, vae, diffusion, label, seed, config['cfg_scale'])
            error = (ablated-original_image).abs().mean(dim=1, keepdim=True)
            maps[index] = F.adaptive_avg_pool2d(error, (16,16))[0,0].cpu()
        if ctx.mode == 'damped':
            for spec in specs:
                model.blocks = PairingBlocks(original_blocks.retained.values(), spec['removed'], spec['looped'])
                with pairing_attention_capture(model, spec['looped'], sampling_step) as attention:
                    generated = generate(model, vae, diffusion, label, seed, config['cfg_scale'])
                saved = torch.load(split_root / (spec['name']+'_'+ctx.mode) / f'image_{sample_index:04d}.pt', weights_only=True)
                torch.testing.assert_close(generated, saved, rtol=1e-4, atol=1e-5)
                replay_attention[spec['name']] = attention
        model.blocks = original_blocks
    finally:
        del model, vae, diffusion
        _cleanup()
    # Fixed color scales across all pairings; no timing measurements use these hooks.
    attention_values = [v['map'] for v in original_attention.values()]
    attention_values += [v['map'] for a in replay_attention.values() for v in a.values()]
    attention_max = max(float(v.max()) for v in attention_values)
    ablation_max = max(float(v.max()) for v in maps.values())
    torch.save(dict(original_attention=original_attention, replay_attention=replay_attention,
                    ablation=maps), folder / 'maps.pt')
    write_json(folder / 'diagnostics.json', dict(sample_index=sample_index, label=label, seed=seed,
        sampling_step=sampling_step, selected=selected, variants=names,
        attention='conditional branch; mean over heads and query patches of softmax(QK^T/sqrt(d)); received attention',
        ablation='mean absolute RGB difference from original after skipping one block throughout the same seeded trajectory; pooled to 16x16',
        removed_attention='original model, first execution', looped_attention=('damped variant, second execution' if ctx.mode == 'damped' else 'not applicable; no loops'),
        caveat='Single-block ablations measure original-model sensitivity, not joint pruning recovery.'))
    for spec in specs:
        columns = [('removed', i) for i in spec['removed']] + ([('looped', i) for i in spec['looped']] if ctx.mode == 'damped' else [])
        fig, axes = plt.subplots(2, len(columns)+1, figsize=(3*(len(columns)+1), 6), squeeze=False, constrained_layout=True)
        axes[0,0].imshow((original_image[0].permute(1,2,0).numpy()+1)/2)
        axes[0,0].set_title(f'Original: label {label}, seed {seed}')
        saved = torch.load(split_root / (spec['name']+'_'+ctx.mode) / f'image_{sample_index:04d}.pt', weights_only=True)
        axes[1,0].imshow((saved[0].permute(1,2,0).numpy()+1)/2)
        axes[1,0].set_title(ctx.mode.title() + ' output')
        for column, (role, index) in enumerate(columns, start=1):
            record = (original_attention[(index,1)] if role == 'removed'
                      else replay_attention[spec['name']][(index,2)])
            a = axes[0,column].imshow(record['map'], vmin=0, vmax=attention_max, cmap='viridis')
            axes[0,column].set_title(f'{role} block {index}\nattention, t={record["timestep"]}')
            b = axes[1,column].imshow(maps[index], vmin=0, vmax=ablation_max, cmap='magma')
            axes[1,column].set_title(f'Original minus ablated {index}\nabsolute RGB difference')
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(a, ax=list(axes[0,1:]), label='Mean attention received')
        fig.colorbar(b, ax=list(axes[1,1:]), label='Mean absolute error in [-1,1] RGB')
        fig.suptitle(spec['name'])
        path = folder / (spec['name']+'.png')
        fig.savefig(path, dpi=160)
        plt.close(fig)
        display(Image(filename=str(path)))
    return folder
