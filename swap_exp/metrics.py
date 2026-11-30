"""Metrics from saved images only (never touches the generator).

    python -m swap_exp.metrics --run runs/main [--only id1,id2]

Per config, per image, vs the `intact` image of the same (class, seed):
    lpips (AlexNet, primary), clip_ii (image-image cosine), clip_it (image-text cosine),
    lat_mse / lat_cos (final latents vs intact, no VAE decode)
Rows are appended to metrics/<id>.csv; images already scored are not recomputed.
Writes summary.csv: parameters, FLOPs, latency, mean and paired-bootstrap 95% CI.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import configs as cfgmod, evalset

BOOT = 5000
CLIP_ID = "openai/clip-vit-base-patch32"
METRICS = ["lpips", "clip_ii", "clip_it", "lat_mse", "lat_cos"]


def bootstrap_ci(values, n=BOOT, seed=0):
    """Percentile 95% CI of the mean, resampling images."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(a, b, n=BOOT, seed=0):
    """Mean(a - b) with a paired bootstrap CI. Inputs are aligned per image."""
    return (float(np.mean(np.asarray(a) - np.asarray(b))),) + bootstrap_ci(np.asarray(a) - np.asarray(b), n, seed)


def load_png(path):
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)


def config_indices(run, cid):
    folder = Path(run) / "images" / cid
    return sorted(int(p.stem) for p in folder.glob("*.png")) if folder.exists() else []


def load_latents(run, cid, chunk_size):
    out = {}
    for path in sorted((Path(run) / "latents" / cid).glob("chunk_*.pt")):
        chunk = int(path.stem.split("_")[1])
        z = torch.load(path, weights_only=True)
        for j in range(len(z)):
            out[chunk * chunk_size + j] = z[j]
    return out


class Scorer:
    def __init__(self, device="cpu"):
        import lpips
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        try:
            self.clip = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True)
            self.proc = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True)
        except Exception:
            self.clip = CLIPModel.from_pretrained(CLIP_ID)
            self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.clip = self.clip.to(device).eval()
        self._text = {}
        self._img = {}

    @torch.inference_mode()
    def lpips_pair(self, a, b):
        f = lambda x: (x.float() / 127.5 - 1).unsqueeze(0).to(self.device)
        return float(self.lpips(f(a), f(b)))

    @torch.inference_mode()
    def image_embeddings(self, images):
        inputs = self.proc(images=[Image.fromarray(i.permute(1, 2, 0).numpy()) for i in images],
                           return_tensors="pt").to(self.device)
        e = self.clip.get_image_features(**inputs)
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    @torch.inference_mode()
    def text_embedding(self, name):
        if name not in self._text:
            inputs = self.proc(text=[f"a photo of a {name}"], return_tensors="pt", padding=True).to(self.device)
            e = self.clip.get_text_features(**inputs)
            self._text[name] = torch.nn.functional.normalize(e, dim=-1).cpu()[0]
        return self._text[name]


def score_config(scorer, run, cid, items, chunk_size, force=False):
    """Append rows for images of ``cid`` that also exist for intact and are not yet scored."""
    out_path = Path(run) / "metrics" / f"{cid}.csv"
    done = pd.read_csv(out_path) if out_path.exists() and not force else pd.DataFrame(columns=["idx"] + METRICS)
    have = set(done["idx"])
    ref_idx = set(config_indices(run, "intact"))
    todo = [i for i in config_indices(run, cid) if i in ref_idx and i not in have]
    lat_ref, lat = load_latents(run, "intact", chunk_size), load_latents(run, cid, chunk_size)
    rows = []
    for start in range(0, len(todo), 16):
        batch = todo[start:start + 16]
        gen = [load_png(Path(run) / "images" / cid / f"{i:04d}.png") for i in batch]
        ref = [load_png(Path(run) / "images" / "intact" / f"{i:04d}.png") for i in batch]
        e_gen, e_ref = scorer.image_embeddings(gen), scorer.image_embeddings(ref)
        for k, i in enumerate(batch):
            row = dict(idx=i, lpips=scorer.lpips_pair(gen[k], ref[k]),
                       clip_ii=float((e_gen[k] * e_ref[k]).sum()),
                       clip_it=float((e_gen[k] * scorer.text_embedding(items[i]["class_name"])).sum()))
            if i in lat and i in lat_ref:
                a, b = lat[i].flatten(), lat_ref[i].flatten()
                row.update(lat_mse=float(((a - b) ** 2).mean()),
                           lat_cos=float(torch.nn.functional.cosine_similarity(a, b, dim=0)))
            rows.append(row)
    if rows:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True).sort_values("idx")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done.to_csv(out_path, index=False)
    return len(rows)


def latency(run, cid):
    vals = [json.loads(p.read_text())["seconds_per_image"] for p in (Path(run) / "meta" / cid).glob("chunk_*.json")]
    return float(np.median(vals)) if vals else float("nan")


def summarize(run, configs):
    rows = []
    for c in configs:
        path = Path(run) / "metrics" / f"{c['id']}.csv"
        stats_path = Path(run) / "meta" / c["id"] / "stats.json"
        if not path.exists() or not stats_path.exists():
            continue
        df, stats = pd.read_csv(path), json.loads(stats_path.read_text())
        alphas = sorted(set((c["alphas"] or {}).values()))
        row = dict(config=c["id"], tier=c["tier"], group=c["group"], target=c["target"],
                   removed=c["removed"],
                   anchor=("-".join(str(a) for a in sorted(set(c["anchors"].values()))) if c["anchors"] else ""),
                   alpha=(0.0 if c["anchors"] is None and c["removed"] else (alphas[0] if len(alphas) == 1 else str(alphas)) if c["anchors"] else ""),
                   n=len(df), unique_params_M=stats["unique_params"] / 1e6,
                   unique_block_params_M=stats["unique_block_params"] / 1e6,
                   block_evals=stats["block_evaluations"], gflops_per_image=stats["gflops_per_image"],
                   latency_s_per_img=latency(run, c["id"]))
        for m in METRICS:
            if m in df and df[m].notna().any():
                lo, hi = bootstrap_ci(df[m].dropna())
                row.update({m: df[m].mean(), f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="runs/main")
    p.add_argument("--configs", default=str(cfgmod.PATH))
    p.add_argument("--only", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--force", action="store_true", help="rescore everything")
    args = p.parse_args(argv)
    configs = cfgmod.load(args.configs)
    wanted = set(args.only.split(",")) if args.only else None
    items = evalset.load()
    if not config_indices(args.run, "intact"):
        raise SystemExit("no intact images in this run; generate `intact` first")
    scorer = Scorer(args.device)
    for c in configs:
        if (wanted and c["id"] not in wanted) or not config_indices(args.run, c["id"]):
            continue
        added = score_config(scorer, args.run, c["id"], items, args.chunk, args.force)
        print(f"{c['id']}: scored {added} new images", flush=True)
    summary = summarize(args.run, configs)
    summary.to_csv(Path(args.run) / "summary.csv", index=False)
    cols = ["config", "n", "unique_params_M", "gflops_per_image", "lpips", "lpips_lo", "lpips_hi", "clip_ii"]
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
