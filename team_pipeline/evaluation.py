"""Paired LPIPS, efficiency summaries and comparison grids."""
import json
import numpy as np
import torch
from pathlib import Path

from .data import preprocess_image, validate_pairs
from .provenance import shared_code_hash
from .runs import load_run
from .runtime import write_json


@torch.inference_mode()
def compare_results(root, names, metric=None):
    """LPIPS runs on CPU after all device models are released; never contaminates timing."""
    import pandas as pd
    root = Path(root)
    if metric is None:
        import lpips
        metric = lpips.LPIPS(net="alex", version="0.1").cpu().eval()
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide nonempty, unique variant names")
    baseline = pd.read_csv(root / "original" / "samples.csv")
    ref_manifest = json.loads((root / "original" / "manifest.json").read_text())
    all_rows, summary = [], []
    for name in names:
        folder = root / name
        samples = pd.read_csv(folder / "samples.csv")
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest.get("shared_code_sha256") != ref_manifest.get("shared_code_sha256"):
            raise ValueError(f"Shared pipeline code differs: {name}")
        if manifest.get("runtime") != ref_manifest.get("runtime"):
            raise ValueError(f"Hardware or software environment differs: {name}")
        if manifest["config"] != ref_manifest["config"] or manifest["pairs"] != ref_manifest["pairs"]:
            raise ValueError(f"Mismatched configuration or sample pairs: {name}")
        if not samples[["index", "label", "seed"]].equals(baseline[["index", "label", "seed"]]):
            raise ValueError(f"Mismatched sample order: {name}")
        pairs = validate_pairs(manifest["pairs"])
        expected = pd.DataFrame([(i, label, seed) for i, (label, seed) in enumerate(pairs)],
                                columns=["index", "label", "seed"])
        if not samples[["index", "label", "seed"]].equals(expected):
            raise ValueError(f"Incomplete or invalid sample manifest: {name}")
        scores = []
        for i in samples["index"]:
            ref = torch.load(root / "original" / f"image_{i:04d}.pt", weights_only=True)
            image = torch.load(folder / f"image_{i:04d}.pt", weights_only=True)
            ref = preprocess_image(ref, manifest["config"]["image_size"])
            image = preprocess_image(image, manifest["config"]["image_size"])
            score = float(metric(ref, image).item())
            if not np.isfinite(score):
                raise ValueError("Nonfinite paired metric")
            scores.append(score)
        samples["paired_lpips"] = scores
        samples["variant"] = name
        all_rows.append(samples)
        stats = manifest["stats"]
        summary.append(dict(variant=name, images=len(samples), lpips_mean=float(np.mean(scores)),
            lpips_std=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            unique_parameters=stats["unique_parameters"], unique_blocks=stats["unique_blocks"],
            block_evaluations_per_forward=stats["block_evaluations_per_forward"],
            checkpoint_MiB=stats["checkpoint_bytes"] / 2**20,
            device=samples["device"].iloc[0] if "device" in samples else "cuda",
            peak_GPU_allocated_GiB=(samples["peak_allocated_bytes"].max() / 2**30 if "peak_allocated_bytes" in samples else None),
            peak_GPU_reserved_GiB=(samples["peak_reserved_bytes"].max() / 2**30 if "peak_reserved_bytes" in samples else None),
            max_post_sample_MPS_allocated_GiB=(samples["mps_allocated_bytes_after_sample"].max() / 2**30 if "mps_allocated_bytes_after_sample" in samples else None),
            max_post_sample_MPS_driver_GiB=(samples["mps_driver_bytes_after_sample"].max() / 2**30 if "mps_driver_bytes_after_sample" in samples else None),
            latency_mean_s=samples["latency_s"].mean(), latency_std_s=samples["latency_s"].std(ddof=0)))
    result = pd.DataFrame(summary)
    result.to_csv(root / "results.csv", index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(root / "paired_metrics.csv", index=False)
    write_json(root / "evaluation.json", dict(
        metric="lpips_alex_v0.1" if metric.__class__.__module__.startswith("lpips") else "injected_metric",
        preprocessing="saved CPU FP32 RGB tensors in [-1,1]; no resizing",
        variants=names, images=len(baseline), paired_reference="original",
        shared_code_sha256=shared_code_hash(),
        interpretation="distance from original output, not absolute generation quality"))
    return result


def comparison_grid(root, names, pairs, count=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    root = Path(root)
    count = min(count, len(pairs))
    fig, axes = plt.subplots(len(names), count, figsize=(2.4 * count, 2.7 * len(names)),
                             squeeze=False, constrained_layout=True)
    for row, name in enumerate(names):
        for column in range(count):
            ax = axes[row, column]
            with Image.open(root / name / f"image_{column:04d}.png") as image:
                ax.imshow(image)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"class {pairs[column][0]}\nseed {pairs[column][1]}", fontsize=9)
            if column == 0:
                ax.set_ylabel(name)
    fig.savefig(root / "comparison_grid.png", dpi=160)
    plt.close(fig)


def evaluate_split(run_args, split, names):
    root, protocol, config = load_run(run_args)
    result = compare_results(root / split, names)
    comparison_grid(root / split, names, protocol["splits"][split])
    return result
