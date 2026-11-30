"""Teacher-forced least-squares fit of the damping alpha (plan section 6).

    python -m swap_exp.fit_alpha --run runs/main                 # fit and write fitted_alpha.json
    python -m swap_exp.fit_alpha --run runs/main --emit          # also append *_fit configs

Run the intact model on 16 eval items. At a few sampling steps, for every (slot, anchor)
pair used by a loop config, take the intact network's input h to that slot and compare
    u = true_block(h) - h        (what the removed block would have added)
    v = anchor_block(h) - h      (what the anchor adds instead)
on a random ~25% of tokens. The best scalar is alpha* = <u, v> / <v, v>.
Also reported: cosine(u, v) and R2 = fraction of |u|^2 explained at alpha* (cos^2).
The input of slot 20 comes from the intact network, so this is approximate for pairs.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from . import configs as cfgmod, evalset, model as M


def wanted_pairs(configs):
    pairs = set()
    for c in configs:
        if c["anchors"]:
            for slot, anchor in c["anchors"].items():
                pairs.add((int(slot), int(anchor)))
    return sorted(pairs)


class Accumulator:
    def __init__(self, pairs, buckets):
        self.pairs, self.buckets = pairs, buckets
        self.sums = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))  # <u,v>, <v,v>, <u,u>

    def add(self, pair, bucket, u, v):
        s = self.sums[(pair, bucket)]
        s[0] += float((u * v).sum())
        s[1] += float((v * v).sum())
        s[2] += float((u * u).sum())

    @staticmethod
    def solve(s):
        uv, vv, uu = (float(x) for x in s)
        alpha = uv / vv if vv > 0 else float("nan")
        cos = uv / (vv * uu) ** 0.5 if vv > 0 and uu > 0 else float("nan")
        return dict(alpha=alpha, cosine=cos, r2=cos ** 2, norm_ratio=(vv / uu) ** 0.5 if uu > 0 else float("nan"))

    def result(self):
        out = {}
        for pair in self.pairs:
            glob = sum((self.sums[(pair, b)] for b in range(self.buckets)), torch.zeros(3, dtype=torch.float64))
            out[f"{pair[0]}<-{pair[1]}"] = dict(
                slot=pair[0], anchor=pair[1], global_fit=self.solve(glob),
                per_bucket=[self.solve(self.sums[(pair, b)]) for b in range(self.buckets)])
        return out


@torch.inference_mode()
def fit(sampler, pairs, items, n_buckets=6, token_fraction=0.25, seed=0, log=print):
    model, steps = sampler.model, sampler.settings["steps"]
    sampler.set_blocks(None)
    bucket_steps = sorted({round(x) for x in torch.linspace(0, steps - 1, n_buckets).tolist()})
    acc = Accumulator(pairs, len(bucket_steps))
    gen = torch.Generator("cpu").manual_seed(seed)
    state = dict(step=0)
    by_slot = defaultdict(list)
    for slot, anchor in pairs:
        by_slot[slot].append(anchor)

    def hook(x, t, y):
        step = state["step"]
        state["step"] += 1
        if step not in bucket_steps:
            return
        bucket = bucket_steps.index(step)
        h = model.x_embedder(x.to(sampler.dtype)) + model.pos_embed
        c = model.t_embedder(t) + model.y_embedder(y, False)
        tokens = h.shape[1]
        keep = torch.randperm(tokens, generator=gen)[: max(1, int(tokens * token_fraction))].to(h.device)
        for slot, block in enumerate(model.all_blocks):
            out = block(h, c)
            for anchor in by_slot.get(slot, []):
                v = model.all_blocks[anchor](h, c) - h
                acc.add((slot, anchor), bucket, (out - h)[:, keep].float(), v[:, keep].float())
            h = out

    sampler.step_hook = hook
    try:
        chunk = sampler.settings["chunk"]
        for start in range(0, len(items), chunk):
            state["step"] = 0
            sampler.latents(items[start:start + chunk])
            log(f"  fitted items {start}..{start + chunk - 1}")
    finally:
        sampler.step_hook = None
    result = acc.result()
    return dict(bucket_steps=bucket_steps, n_items=len(items), token_fraction=token_fraction,
                steps=steps, pairs=result)


def fitted_configs(result, configs):
    """One `_fit` config per loop target: per-slot global alpha clipped to [0, 1]."""
    known = {c["id"] for c in configs}
    new = []
    seen = set()
    for c in configs:
        if not c["anchors"]:
            continue
        key = (c["target"], tuple(sorted(c["anchors"].items())))
        if key in seen:
            continue
        seen.add(key)
        alphas = {}
        for slot, anchor in c["anchors"].items():
            fit_ = result["pairs"][f"{slot}<-{anchor}"]["global_fit"]["alpha"]
            alphas[int(slot)] = float(min(1.0, max(0.0, fit_)))
        entry = cfgmod.loop(c["removed"], {int(s): int(a) for s, a in c["anchors"].items()},
                            alphas, 3, "fitted", id_suffix="fit")
        entry["note"] = "alpha from teacher-forced least squares (raw: " + ", ".join(
            f"{s}<-{a}: {result['pairs'][f'{s}<-{a}']['global_fit']['alpha']:.3f}"
            for s, a in sorted(c["anchors"].items())) + ")"
        if entry["id"] not in known:
            new.append(entry)
            known.add(entry["id"])
    return new


def main(argv=None):
    from .generate import build_sampler, parser
    p = parser()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--configs", default=str(cfgmod.PATH))
    ap.add_argument("--n-items", type=int, default=16)
    ap.add_argument("--buckets", type=int, default=6)
    ap.add_argument("--emit", action="store_true", help="append fitted configs (tier 3) to the config file")
    ap.add_argument("--only-targets", default="", help='comma list such as "19_20,16_17"')
    own = ap.parse_args(argv)
    saved = json.loads((Path(own.run) / "settings.json").read_text())
    gen_args = p.parse_args(["sanity", "--run", own.run, "--steps", str(saved["steps"]), "--cfg", str(saved["cfg_scale"]),
                             "--dtype", saved["dtype"], "--chunk", str(saved["chunk"])])
    sampler, _ = build_sampler(gen_args)
    configs = cfgmod.load(own.configs)
    if own.only_targets:
        keep = set(own.only_targets.split(","))
        configs = [c for c in configs if c["target"] in keep or c["target"] is None]
    pairs = wanted_pairs(configs)
    result = fit(sampler, pairs, evalset.load()[:own.n_items], own.buckets)
    out = Path(own.run) / "fitted_alpha.json"
    out.write_text(json.dumps(result, indent=1))
    for key, v in result["pairs"].items():
        g = v["global_fit"]
        spread = [round(b["alpha"], 2) for b in v["per_bucket"]]
        print(f"{key:8s} alpha*={g['alpha']:.3f} cos={g['cosine']:.3f} R2={g['r2']:.3f} per-bucket={spread}")
    if own.emit:
        full = cfgmod.load(own.configs)
        new = fitted_configs(result, [c for c in full if c in configs])
        cfgmod.save(full + new, own.configs)
        print("added", [c["id"] for c in new])


if __name__ == "__main__":
    main()
