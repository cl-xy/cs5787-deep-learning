"""Pairing experiments, Pruned-only runner plus the cross-team comparison."""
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
from .data import preprocess_image
from .evaluation import compare_results, comparison_grid
from .extended_metrics import _extra_version, evaluate_fid_tpips
from .imagenette import prepare_imagenette_reference
from .provenance import shared_code_hash
from .runs import load_run
from .runtime import _cleanup, environment, select_device, write_json
from .sampling import _prepare, calibrate, generate, run_variant


def pairing_schedule(depth, removed, looped):
    """Natural retained order, then one ordered replay immediately after looped[-1]."""
    removed, looped = list(removed), list(looped)
    for values in (removed, looped):
        if values != sorted(set(values)) or any(type(i) is not int or not 0 <= i < depth for i in values):
            raise ValueError('Indices must be unique, ascending, zero-based integers in range')
    if not removed or removed != list(range(removed[0], removed[-1] + 1)):
        raise ValueError('Remove exactly one contiguous span')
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


def pairing_specs(anchor):
    if type(anchor) is not int or not 1 <= anchor <= 26:
        raise ValueError('Anchor must be an interior DiT-XL block (1..26)')
    return [
        dict(name='feature_before', group='feature', removed=[anchor-1], looped=[anchor]),
        dict(name='feature_after', group='feature', removed=[anchor+1], looped=[anchor]),
        dict(name='position_late', group='position', removed=[22,23], looped=[20,21]),
        dict(name='position_middle', group='position', removed=[16,17], looped=[14,15]),
        dict(name='position_early', group='position', removed=[11,12], looped=[9,10]),
    ]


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
               select_pairing_anchor, pairing_portable_config, prepare_pairing_experiments, pairing_complete,
               run_pairing_experiments]
    objects += [v for v in vars(PairingBlocks).values() if inspect.isfunction(v)]
    return hashlib.sha256('\n'.join(inspect.getsource(o) for o in objects).encode()).hexdigest()


def select_pairing_anchor(frame):
    # Same per-timestep mean as summarize_profile, reversed ranking (not 1/score).
    matrix = frame.groupby(['block', 'timestep'])['mean_cfg'].mean().unstack()
    if list(matrix.index) != list(range(28)) or matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('Require complete finite calibration for all 28 blocks')
    scores = matrix.mean(axis=1).rename('mean_feature_change')
    # Match SELECT BLOCKS' protected endpoints for the anchor. Neighbor removal
    # may include 0 or 27; the custom schedule supports either endpoint.
    anchor = int(scores.loc[1:26].sort_values(ascending=False, kind='stable').index[0])
    return anchor, scores


def prepare_pairing_experiments(ctx):
    if ctx.mode not in {'damped', 'pruned'}:
        raise ValueError('ctx.mode must be damped or pruned')
    root, protocol, config = load_run(ctx.run_args)
    output = root / 'pairing_experiments'
    output.mkdir(exist_ok=True)
    frozen_path = output / 'design.json'
    contract = dict(config=config, mode=ctx.mode, calibration_pairs=protocol['splits']['calibration'],
                    source_sha256=pairing_source_hash())
    if frozen_path.exists():
        design = json.loads(frozen_path.read_text())
        if design['contract'] != contract:
            raise ValueError('Pairing code/settings changed; use a new prepared run')
        return output, protocol, config, design
    if ctx.shared_design is not None:
        shared = json.loads(Path(ctx.shared_design).expanduser().read_text())
        if (pairing_portable_config(shared['contract']['config']) != pairing_portable_config(config)
                or shared['contract']['calibration_pairs'] != protocol['splits']['calibration']
                or shared['contract']['source_sha256'] != pairing_source_hash()
                or shared['specs'] != pairing_specs(shared['anchor'])):
            raise ValueError('Shared design does not match this protocol/code')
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
    anchor, scores = select_pairing_anchor(frame)
    scores.to_csv(profile_dir / 'block_scores.csv', index_label='block')
    design = dict(contract=contract, anchor=anchor, specs=pairing_specs(anchor),
                  budgets='feature: 1 removed/1 replay; position: 2 removed/2 replays',
                  update='x <- x + (block(x,c)-x)/2 on each second execution')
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


def run_pairing_experiments(ctx, split='validation'):
    if split not in {'validation','test'}:
        raise ValueError('Use validation or test')
    output, protocol, config, design = prepare_pairing_experiments(ctx)
    pairs = protocol['splits'][split]
    names = ['original']
    jobs = [('original', None)]
    for spec in design['specs']:
        for mode in (ctx.mode,):
            name = spec['name'] + '_' + mode
            names.append(name)
            jobs.append((name, dict(removed=spec['removed'], looped=spec['looped'] if mode == 'damped' else [])))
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


def evaluate_pairing_experiments(ctx, split='validation'):
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    # All generation should finish before metric package installation, as in section 8.
    output = Path(ctx.run_args.output) / 'pairing_experiments'
    design = json.loads((output / 'design.json').read_text())
    names = ['original'] + [s['name']+'_'+m for s in design['specs'] for m in (ctx.mode,)]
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
    print('Saved this mode only. Use section 9 after both teammates finish to compute recovery.')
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
def diagnose_pairing_experiments(ctx, split='validation', sample_index=0, sampling_step=None):
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    output = Path(ctx.run_args.output) / 'pairing_experiments'
    design = json.loads((output / 'design.json').read_text())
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
    selected = sorted({i for s in design['specs'] for key in (('removed','looped') if ctx.mode == 'damped' else ('removed',)) for i in s[key]})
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
            for spec in design['specs']:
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
        sampling_step=sampling_step, selected=selected,
        attention='conditional branch; mean over heads and query patches of softmax(QK^T/sqrt(d)); received attention',
        ablation='mean absolute RGB difference from original after skipping one block throughout the same seeded trajectory; pooled to 16x16',
        removed_attention='original model, first execution', looped_attention=('damped variant, second execution' if ctx.mode == 'damped' else 'not applicable; no loops'),
        caveat='Single-block ablations measure original-model sensitivity, not joint pruning recovery.'))
    for spec in design['specs']:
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


def compare_team_pairings(damped_run, pruned_run, split='validation', metric=None):
    """Read both run roots; use ONE original reference for all paired LPIPS."""
    if split not in {'validation', 'test'}:
        raise ValueError('Use validation or test')
    roots = {m: Path(p).expanduser().resolve() / 'pairing_experiments'
             for m,p in [('damped',damped_run),('pruned',pruned_run)]}
    designs = {m: json.loads((p/'design.json').read_text()) for m,p in roots.items()}
    for mode, design in designs.items():
        if design['contract']['mode'] != mode:
            raise ValueError(f'Wrong notebook run supplied for {mode}')
    left, right = designs['damped'], designs['pruned']
    if (left['specs'] != right['specs'] or left['anchor'] != right['anchor']
            or left['contract']['source_sha256'] != right['contract']['source_sha256']):
        raise ValueError('Different block selections or experiment code; share design.json and rerun')
    if pairing_portable_config(left['contract']['config']) != pairing_portable_config(right['contract']['config']):
        raise ValueError('Different generation protocols/settings')
    summaries, manifests, evaluations = {}, {}, {}
    for mode, root in roots.items():
        folder = root/split
        manifests[mode] = json.loads((folder/'original/manifest.json').read_text())
        evaluations[mode] = json.loads((folder/'evaluation_extended.json').read_text())
        summaries[mode] = pd.read_csv(folder/'results_extended.csv').set_index('variant', verify_integrity=True)
    baseline = manifests['damped']
    if baseline['pairs'] != manifests['pruned']['pairs']:
        raise ValueError('Different evaluation labels/seeds')
    for mode in roots:
        if pairing_portable_config(manifests[mode]['config']) != pairing_portable_config(left['contract']['config']):
            raise ValueError('Baseline does not match frozen design')
    # Require equivalent real-image FID reference and feature extraction settings.
    fids = [evaluations[m]['fid'] for m in ('damped','pruned')]
    keys = ('implementation','mode','features','reference_images','generated_images','reference_inventory_sha256')
    if any(f is None for f in fids) or any(fids[0][k] != fids[1][k] for k in keys):
        raise ValueError('FID reference or feature settings differ')
    for package in ('clean-fid','torchvision','pillow','numpy','scipy'):
        if evaluations['damped']['packages'].get(package) != evaluations['pruned']['packages'].get(package):
            raise ValueError(f'FID package version differs: {package}')
    if metric is None:
        import lpips
        metric = lpips.LPIPS(net='alex', version='0.1').cpu().eval()
    rows, paired_rows = [], []
    with torch.inference_mode():
        for spec in left['specs']:
            folders = {m: roots[m]/split/(spec['name']+'_'+m) for m in roots}
            for mode, folder in folders.items():
                manifest = json.loads((folder/'manifest.json').read_text())
                settings = dict(removed=spec['removed'], looped=spec['looped'] if mode=='damped' else [])
                if (manifest['pairs'] != baseline['pairs']
                        or pairing_portable_config(manifest['config']) != pairing_portable_config(baseline['config'])
                        or manifest['method_metadata']['settings'] != settings):
                    raise ValueError(f'Variant does not match pairing: {folder}')
                expected = pd.DataFrame([(i,*p) for i,p in enumerate(baseline['pairs'])], columns=['index','label','seed'])
                if not pd.read_csv(folder/'samples.csv')[['index','label','seed']].equals(expected):
                    raise ValueError(f'Incomplete sample set: {folder}')
            values = {m: [] for m in roots}
            for index, (label,seed) in enumerate(baseline['pairs']):
                reference = torch.load(roots['damped']/split/'original'/f'image_{index:04d}.pt', weights_only=True, map_location='cpu')
                reference = preprocess_image(reference, baseline['config']['image_size'])
                pair = dict(pairing=spec['name'], index=index, label=label, seed=seed)
                for mode, folder in folders.items():
                    image = torch.load(folder/f'image_{index:04d}.pt', weights_only=True, map_location='cpu')
                    image = preprocess_image(image, baseline['config']['image_size'])
                    score = float(metric(reference,image).item())
                    if not np.isfinite(score):
                        raise ValueError('Nonfinite LPIPS')
                    values[mode].append(score)
                    pair['lpips_'+mode] = score
                pair['lpips_recovered'] = pair['lpips_pruned'] - pair['lpips_damped']
                paired_rows.append(pair)
            row = dict(pairing=spec['name'], group=spec['group'], removed=spec['removed'], looped=spec['looped'])
            for mode in roots:
                saved = summaries[mode].loc[spec['name']+'_'+mode]
                if int(saved['images']) != len(baseline['pairs']) or not np.isfinite(saved['fid']):
                    raise ValueError('Invalid saved FID results')
                row['lpips_mean_'+mode] = float(np.mean(values[mode]))
                row['fid_'+mode] = float(saved['fid'])
            for key in ('lpips_mean','fid'):
                row[key+'_recovered'] = row[key+'_pruned'] - row[key+'_damped']
            rows.append(row)
    destination = roots['damped']/split/'team_comparison'
    destination.mkdir(exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(destination/'looping_recovery.csv', index=False)
    pd.DataFrame(paired_rows).to_csv(destination/'paired_recovery.csv', index=False)
    write_json(destination/'comparison.json', dict(
        damped_run=str(roots['damped']), pruned_run=str(roots['pruned']), split=split,
        lpips_reference='damped run original images for BOTH methods; recomputed on CPU',
        metric='lpips_alex_v0.1' if metric.__class__.__module__.startswith('lpips') else 'injected_metric',
        fid='saved scores, verified reference/settings/package versions',
        runtime_damped=manifests['damped']['runtime'], runtime_pruned=manifests['pruned']['runtime'],
        interpretation='positive recovered means improvement; hardware timings are not pooled'))
    display(result)
    print('Saved:', destination)
    return result
