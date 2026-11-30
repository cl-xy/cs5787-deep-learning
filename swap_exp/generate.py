"""Resumable generator, benchmark and sanity checks.

    python -m swap_exp.generate bench  --run runs/main
    python -m swap_exp.generate sanity --run runs/main
    python -m swap_exp.generate run    --run runs/main --n-images 16 --tier 1   # stage A, tier 1
    python -m swap_exp.generate run    --run runs/main --n-images 64 --only rm_19_20,intact
    caffeinate -i python -m swap_exp.generate run --run runs/main --n-images 64 --only ...

Output layout under --run
    settings.json                     sampler settings (a later run must match)
    images/<id>/<idx:04d>.png         decoded images
    latents/<id>/chunk_<c:03d>.pt     final latents (before VAE decode), fp32
    meta/<id>/chunk_<c:03d>.json      written last; its presence marks the chunk done
    meta/<id>/stats.json              unique parameters, FLOPs, block evaluations
Image sets are nested: n-images 16 -> 64 -> 192 only adds chunks, never redoes any.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import configs as cfgmod
from . import evalset, model as M
from .schedule import SlotBlocks


def run_dirs(run):
    run = Path(run)
    return {k: run / k for k in ("images", "latents", "meta")}


def check_settings(run, settings):
    path = Path(run) / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != settings:
            raise SystemExit(f"settings differ from {path}:\n saved={saved}\n now  ={settings}\n"
                             "Use a new --run folder (images from different settings are not comparable).")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=1))


def blocks_for(entry, model):
    rules = cfgmod.rules_for(entry)
    return SlotBlocks(model.all_blocks, rules)


def chunk_done(run, config_id, chunk):
    return (Path(run) / "meta" / config_id / f"chunk_{chunk:03d}.json").exists()


def save_png(path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tensor.permute(1, 2, 0).numpy()).save(path)


def generate_config(sampler, entry, items, run, n_images, git, device, log=print):
    """Generate every missing chunk of ``entry`` up to ``n_images``. Returns seconds spent."""
    settings, chunk_size = sampler.settings, sampler.settings["chunk"]
    cid = entry["id"]
    blocks = blocks_for(entry, sampler.model)
    sampler.set_blocks(blocks)
    stats_path = Path(run) / "meta" / cid / "stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats = M.config_stats(sampler.model, blocks, settings["steps"])
    stats_path.write_text(json.dumps(dict(stats, **blocks.metadata(), config=entry), indent=1))
    spent = 0.0
    for chunk in range(n_images // chunk_size):
        if chunk_done(run, cid, chunk):
            continue
        chunk_items = items[chunk * chunk_size:(chunk + 1) * chunk_size]
        M.sync(device)
        t0 = time.perf_counter()
        latents = sampler.latents(chunk_items)
        if not torch.isfinite(latents).all():
            raise RuntimeError(f"{cid} chunk {chunk}: non-finite latents (try --dtype fp32)")
        M.sync(device)
        t1 = time.perf_counter()
        images = sampler.decode(latents)
        M.sync(device)
        t2 = time.perf_counter()
        for it, img in zip(chunk_items, images):
            save_png(Path(run) / "images" / cid / f"{it['idx']:04d}.png", img)
        lat_path = Path(run) / "latents" / cid / f"chunk_{chunk:03d}.pt"
        lat_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(latents.cpu(), lat_path)
        meta = dict(config_id=cid, chunk=chunk, idx=[it["idx"] for it in chunk_items],
                    sample_seconds=t1 - t0, decode_seconds=t2 - t1,
                    seconds_per_image=(t2 - t0) / len(chunk_items), settings=settings,
                    device=str(device), torch=torch.__version__, **git)
        (Path(run) / "meta" / cid / f"chunk_{chunk:03d}.json").write_text(json.dumps(meta, indent=1))
        spent += t2 - t0
        log(f"  {cid} chunk {chunk}: {meta['seconds_per_image']:.2f} s/img")
    return spent


def build_sampler(args):
    device = M.device_for(args.device)
    settings = dict(steps=args.steps, cfg_scale=args.cfg, dtype=args.dtype, sampler="ddim",
                    eta=0.0, chunk=args.chunk, eval_seed_base=evalset.BASE_SEED)
    if args.command == "run":
        check_settings(args.run, settings)
    model = M.load_dit(device, args.dtype)
    vae = M.load_vae(device)
    return M.Sampler(model, vae, settings, device), device


def select(configs, args):
    chosen = [c for c in configs if c["tier"] <= args.tier]
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {c["id"] for c in configs}
        if unknown:
            raise SystemExit(f"unknown config ids: {sorted(unknown)}")
        chosen = [c for c in configs if c["id"] in wanted]
    return chosen


def cmd_run(args):
    if args.n_images % args.chunk:
        raise SystemExit("--n-images must be a multiple of --chunk")
    configs = select(cfgmod.load(args.configs), args)
    items = evalset.load()
    sampler, device = build_sampler(args)
    git = M.git_info()
    start = time.perf_counter()
    for i, entry in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {entry['id']} (tier {entry['tier']})", flush=True)
        generate_config(sampler, entry, items, args.run, args.n_images, git, device)
        M.clear_cache(device)
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min")


def cmd_bench(args):
    """Sustained timing of intact and rm_19_20 plus a projected budget for the stage plan."""
    items = evalset.load()
    sampler, device = build_sampler(args)
    configs = {c["id"]: c for c in cfgmod.load(args.configs)}
    rows = []
    for cid in ("intact", "rm_19_20", "intact"):
        blocks = blocks_for(configs[cid], sampler.model)
        sampler.set_blocks(blocks)
        for rep in range(args.reps):
            chunk_items = items[:args.chunk]
            M.sync(device)
            t0 = time.perf_counter()
            lat = sampler.latents(chunk_items)
            img = sampler.decode(lat)
            M.sync(device)
            dt = (time.perf_counter() - t0) / len(chunk_items)
            rows.append((cid, rep, dt))
            print(f"{cid} rep {rep}: {dt:.2f} s/img", flush=True)
        black = float(img.float().std(dim=(1, 2, 3)).min())
        print(f"  finite={bool(torch.isfinite(lat).all())} min image std={black:.1f} (black image if ~0)")
    per_image = float(np.mean([r[2] for r in rows]))
    configs_all = cfgmod.load(args.configs)
    n_a = sum(c["tier"] <= 2 for c in configs_all)
    plan = dict(A=16 * n_a, B=64 * 10, C=192 * 5)
    total = sum(plan.values())
    print(f"\nmean {per_image:.2f} s/img. Stage plan (A {n_a} cfgs x16, B 10x64, C 5x192) = {total} images"
          f" -> {total * per_image / 3600:.1f} h of compute; plan says to fit in ~60% of your hours.")
    for k, v in plan.items():
        print(f"  stage {k}: {v} images, {v * per_image / 60:.0f} min")


def cmd_sanity(args):
    """Plan section 5 checks on the real model, on a small chunk of the eval set."""
    items = evalset.load()[:args.n]
    sampler, device = build_sampler(args)
    model = sampler.model

    def run(blocks):
        sampler.set_blocks(blocks)
        return sampler.latents(items)

    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")

    base = run(None)
    check("intact is finite and non-trivial", bool(torch.isfinite(base).all()) and base.std() > 0.3,
          f"(std {base.std():.2f})")
    check("intact is deterministic (two runs identical)", torch.equal(base, run(None)))
    check("empty schedule reproduces intact exactly",
          torch.equal(base, run(SlotBlocks(model.all_blocks, {}))))
    skip = run(SlotBlocks(model.all_blocks, {19: (None, 0.0), 20: (None, 0.0)}))
    zero = run(SlotBlocks(model.all_blocks, {19: (21, 0.0), 20: (21, 0.0)}))
    check("alpha=0 with an anchor equals plain skip", torch.equal(skip, zero))
    check("removal changes the output", not torch.equal(base, skip),
          f"(latent mse vs intact {((skip - base) ** 2).mean():.4f})")
    for slot in (5, 20):
        selfloop = run(SlotBlocks(model.all_blocks, {slot: (slot, 1.0)}))
        check(f"loop alpha=1, anchor=slot ({slot}) reproduces intact", torch.equal(base, selfloop))
    half = run(SlotBlocks(model.all_blocks, {19: (21, 0.5), 20: (21, 0.5)}))
    one = run(SlotBlocks(model.all_blocks, {19: (21, 1.0), 20: (21, 1.0)}))
    check("loop alpha=0.5 differs from alpha=1 and from removal",
          not torch.equal(half, one) and not torch.equal(half, skip))
    img = sampler.decode(skip)
    check("decoded images are not black or NaN", float(img.float().std(dim=(1, 2, 3)).min()) > 5)
    print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
    raise SystemExit(0 if all(results) else 1)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["run", "bench", "sanity"])
    p.add_argument("--run", default="runs/main")
    p.add_argument("--configs", default=str(cfgmod.PATH))
    p.add_argument("--n-images", type=int, default=16)
    p.add_argument("--tier", type=int, default=2)
    p.add_argument("--only", default="")
    p.add_argument("--steps", type=int, default=M.DEFAULTS["steps"])
    p.add_argument("--cfg", type=float, default=M.DEFAULTS["cfg_scale"])
    p.add_argument("--dtype", choices=list(M.DTYPES), default=M.DEFAULTS["dtype"])
    p.add_argument("--chunk", type=int, default=M.DEFAULTS["chunk"])
    p.add_argument("--device", default="auto")
    p.add_argument("--reps", type=int, default=3, help="bench repetitions per config")
    p.add_argument("--n", type=int, default=2, help="sanity: number of images")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    {"run": cmd_run, "bench": cmd_bench, "sanity": cmd_sanity}[args.command](args)


if __name__ == "__main__":
    main()
