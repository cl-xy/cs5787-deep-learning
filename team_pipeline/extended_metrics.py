"""Clean-FID and optional TPIPS on top of the saved LPIPS evaluation."""
import gc
import hashlib
import importlib.metadata
import json
import numpy as np
import pandas as pd
import re
import subprocess
import sys
import torch
import warnings
from pathlib import Path

from .evaluation import evaluate_split
from .imagenette import prepare_imagenette_reference


def _extra_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _extra_read_image(path, size):
    image = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(image, torch.Tensor) or image.shape != (1, 3, size, size)
            or not image.is_floating_point() or not torch.isfinite(image).all()
            or image.min() < -1.00001 or image.max() > 1.00001):
        raise ValueError(f"Invalid saved RGB image tensor: {path}")
    return image.detach().float().clamp(-1, 1)


def _extra_read_artifacts(root, names):
    """Validate paired inputs using the existing manifests, samples and LPIPS CSVs."""
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Use nonempty, unique variant names")
    if any(not isinstance(n, str) or Path(n).name != n or n in {".", "..", ""} for n in names):
        raise ValueError("Each variant name must be a single folder name")
    summary = pd.read_csv(root / "results.csv")
    paired = pd.read_csv(root / "paired_metrics.csv")
    if summary["variant"].duplicated().any():
        raise ValueError("Duplicate variants in results.csv")
    baseline = json.loads((root / "original/manifest.json").read_text())
    pairs = baseline["pairs"]
    if not pairs:
        raise ValueError("Empty baseline sample list")
    expected = pd.DataFrame([(i, *pair) for i, pair in enumerate(pairs)],
                            columns=["index", "label", "seed"])
    samples_by_name = {}
    for name in dict.fromkeys(["original", *names]):
        manifest = json.loads((root / name / "manifest.json").read_text())
        for key in ["config", "pairs", "shared_code_sha256", "runtime"]:
            if key not in manifest or manifest[key] != baseline.get(key):
                raise ValueError(f"Mismatched generation {key}: {name}")
        samples = pd.read_csv(root / name / "samples.csv")
        if not samples[["index", "label", "seed"]].equals(expected):
            raise ValueError(f"Incomplete or mismatched sample order: {name}")
        samples_by_name[name] = samples
        if name in names:
            rows = paired.loc[paired["variant"] == name]
            if not rows[["index", "label", "seed"]].reset_index(drop=True).equals(expected):
                raise ValueError(f"Incomplete paired_metrics.csv rows: {name}")
            result = summary.loc[summary["variant"] == name]
            if len(result) != 1 or int(result.iloc[0]["images"]) != len(expected):
                raise ValueError(f"Missing or inconsistent results.csv entry: {name}")
    summary = summary.set_index("variant").loc[names].reset_index()
    paired = pd.concat([paired.loc[paired["variant"] == name] for name in names], ignore_index=True)
    return summary, paired, baseline, samples_by_name


@torch.inference_mode()
def evaluate_fid_tpips(split_root, names, *, fid_reference_dir=None,
                       fid_reference_description=None,
                       tpips_factors=("overall", "shape", "texture"),
                       fid_device="cpu", tpips_device="cuda:0",
                       fid_batch_size=16, tpips_model_path=None):
    """Append optional metrics to separate extended CSVs; lower is better for both.

    FID uses pooled Clean-FID Inception features against a REAL-image directory.
    Only manifest-listed image_NNNN.png files are evaluated: grids are excluded.
    TPIPS uses official embedding-model distance against matched original images,
    from saved FP32 tensors with the explicit numeric range [-1, 1]. Prompts are
    separate metrics. With both extras disabled, export the existing LPIPS results.
    Install optional metric dependencies only after the base LPIPS evaluation.
    """
    root = Path(split_root).expanduser().resolve()
    names = list(names)
    factors = list(tpips_factors)
    if any(not isinstance(f, str) or not f.strip() for f in factors) or len(set(factors)) != len(factors):
        raise ValueError("Use unique, nonempty TPIPS factor strings")
    columns = ["tpips_" + re.sub(r"[^a-z0-9]+", "_", factor.lower()).strip("_") for factor in factors]
    if len(set(columns)) != len(columns) or "tpips_" in columns:
        raise ValueError("TPIPS factor names produce empty or colliding CSV column names")
    summary, paired, baseline, samples_by_name = _extra_read_artifacts(root, names)
    if fid_reference_dir is None and not factors:
        print("FID and TPIPS disabled; exporting LPIPS results only.", flush=True)
    indices = samples_by_name["original"]["index"].tolist()
    size = baseline["config"]["image_size"]
    metadata = dict(
        generation_code_sha256=baseline["shared_code_sha256"],
        generation_runtime=baseline["runtime"], variants=names,
        images_per_variant=len(indices), lower_is_better=True,
        packages={p: _extra_version(p) for p in ["torch", "torchvision", "numpy",
                   "scipy", "clean-fid", "tpips", "transformers", "pillow"]},
        fid=None, tpips=None,
    )

    if fid_reference_dir is not None:
        from cleanfid import fid
        from cleanfid.features import build_feature_extractor
        reference = Path(fid_reference_dir).expanduser().resolve()
        if not reference.is_dir():
            raise FileNotFoundError(f"Real-image FID reference folder missing: {reference}")
        if not fid_reference_description:
            raise ValueError("Describe the FID reference dataset, class mixture, split and preprocessing")
        if reference == root or root in reference.parents or reference in root.parents:
            raise ValueError("FID reference must be real images outside the generated split directory")
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        reference_files = sorted(p for p in reference.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
        if len(indices) < 2 or len(reference_files) < 2:
            raise ValueError("FID needs at least two generated and two reference images")
        if len(indices) < 2049 or len(reference_files) < 2049:
            warnings.warn("Small-sample FID: 2048-D covariance is rank-deficient below 2049 images. "
                          "Treat this as a noisy pilot diagnostic, not a benchmark-quality FID.", stacklevel=2)
        generated_files = {
            name: [root / name / f"image_{int(i):04d}.png" for i in indices]
            for name in names
        }
        for files in generated_files.values():
            for path in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
        model = build_feature_extractor("clean", device=torch.device(fid_device), use_dataparallel=False)
        try:
            def features(files):
                values = fid.get_files_features(
                    [str(p) for p in files], model=model, num_workers=0,
                    batch_size=fid_batch_size, device=torch.device(fid_device), mode="clean")
                if values.ndim != 2 or values.shape[0] != len(files) or not np.isfinite(values).all():
                    raise ValueError("Invalid Clean-FID features")
                return values

            reference_features = features(reference_files)
            fid_scores = {}
            for name in names:
                score = float(fid.fid_from_feats(features(generated_files[name]), reference_features))
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite FID: {name}")
                fid_scores[name] = score
                print(f"FID {name}: {score:.6f}", flush=True)
            summary["fid"] = summary["variant"].map(fid_scores)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        inventory = [dict(path=str(p.relative_to(reference)), bytes=p.stat().st_size) for p in reference_files]
        (root / "fid_reference_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
        metadata["fid"] = dict(
            implementation="clean-fid", mode="clean", features="inception_v3_2048",
            reference_dir=str(reference), reference_description=fid_reference_description,
            reference_images=len(reference_files), generated_images=len(indices),
            reference_inventory_sha256=hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
            inventory_hash_scope="relative filenames and file sizes, not image content",
            input="only manifest-listed image_NNNN.png; grids excluded", device=fid_device,
            small_sample_pilot=len(indices) < 2049 or len(reference_files) < 2049,
        )

    if factors:
        import tpips
        metric = tpips.load_model("embedding", model_path=tpips_model_path, device=tpips_device)
        metric.eval().requires_grad_(False)
        try:
            for name in names:
                values = {column: [] for column in columns}
                for i in indices:
                    ref = _extra_read_image(root / "original" / f"image_{int(i):04d}.pt", size)
                    image = _extra_read_image(root / name / f"image_{int(i):04d}.pt", size)
                    for factor, column in zip(factors, columns):
                        score = float(metric.distance(ref, image, factor=factor, value_range=(-1.0, 1.0)).item())
                        if not np.isfinite(score):
                            raise ValueError(f"Nonfinite TPIPS: {name}, sample={i}, factor={factor}")
                        values[column].append(score)
                for column, scores in values.items():
                    paired.loc[paired["variant"] == name, column] = scores
                    summary.loc[summary["variant"] == name, column + "_mean"] = float(np.mean(scores))
                    summary.loc[summary["variant"] == name, column + "_std"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
                print(f"TPIPS finished: {name}", flush=True)
        finally:
            del metric
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        metadata["tpips"] = dict(
            model_type="embedding", model_path=str(tpips_model_path) if tpips_model_path else "sywang/TPIPS-Embed-Qwen3VL-8B",
            factors=dict(zip(columns, factors)), paired_reference="original",
            input="saved FP32 RGB tensors; TPIPS value_range=(-1,1); official model preprocessing",
            metric="official model.distance (1 - cosine similarity)", device=tpips_device,
            interpretation="aspect-conditioned deviation from original, not absolute generation quality",
        )

    # Preserve the original LPIPS evaluation files and generation measurements.
    summary.to_csv(root / "results_extended.csv", index=False)
    paired.to_csv(root / "paired_metrics_extended.csv", index=False)
    (root / "evaluation_extended.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print("Saved:", root / "results_extended.csv")
    return summary


def evaluate_saved_split(run_args, metrics, split, names):
    """LPIPS comparison (if missing) followed by Clean-FID / optional TPIPS for one split."""
    from IPython.display import Image, display
    if split not in {"validation", "test"}:
        raise ValueError("Use validation or test")
    split_root = Path(run_args.output) / split
    results_path = split_root / "results.csv"
    paired_path = split_root / "paired_metrics.csv"
    grid_path = split_root / "comparison_grid.png"
    if (not results_path.exists() or not paired_path.exists() or not grid_path.exists()
            or not set(names).issubset(set(pd.read_csv(results_path)["variant"]))):
        evaluate_split(run_args, split, names)

    # Prepare real references once; validation and test reuse the same image set.
    reference_dir = metrics.fid_reference_dir
    reference_description = metrics.fid_reference_description
    if metrics.use_imagenette_reference:
        baseline = json.loads((split_root / "original/manifest.json").read_text())
        reference_dir, reference_description = prepare_imagenette_reference(
            metrics.imagenette_source_root, metrics.imagenette_prepared_root, baseline["pairs"],
            images_per_class=metrics.fid_real_images_per_class,
            image_size=baseline["config"]["image_size"], seed=0,
        )

    # Install optional packages after base evaluation checks the run environment.
    extra_packages = []
    if reference_dir is not None and _extra_version("clean-fid") == "not-installed":
        extra_packages.append("clean-fid")
    if metrics.tpips_factors and _extra_version("tpips") == "not-installed":
        extra_packages.append("tpips")
    if extra_packages:
        subprocess.run([sys.executable, "-m", "pip", "install", *extra_packages,
                        "scipy<1.18"], check=True)

    result = evaluate_fid_tpips(
        split_root, names,
        fid_reference_dir=reference_dir,
        fid_reference_description=reference_description,
        tpips_factors=metrics.tpips_factors,
        fid_device=metrics.fid_device,
        tpips_device=metrics.tpips_device,
    )
    display(result)
    display(Image(filename=str(grid_path)))
    print("Summary:", split_root / "results_extended.csv")
    print("Per-image metrics:", split_root / "paired_metrics_extended.csv")
    print("Evaluation settings:", split_root / "evaluation_extended.json")
    return result


def preliminary_fid_available(run_root, reference_dir, split="test"):
    import hashlib
    import json
    from collections import Counter
    from importlib.metadata import version

    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor

    root = Path(run_root) / split
    reference = Path(reference_dir)
    output = Path(run_root) / "preliminary_fid" / split
    output.mkdir(parents=True, exist_ok=True)

    baseline = json.loads((root / "original/manifest.json").read_text())
    planned_images = len(baseline["pairs"])
    labels = sorted({pair[0] for pair in baseline["pairs"]})

    ref_manifest = json.loads(
        (reference / "reference_manifest.json").read_text()
    )
    if sorted(ref_manifest["settings"]["labels"]) != labels:
        raise ValueError("Real reference classes differ from this run")

    real_files = [
        reference / item["file"]
        for item in ref_manifest["inventory"]
    ]
    if len(real_files) < 2:
        raise ValueError("At least two real reference images are required")

    # Collect valid saved images. Grids and unfinished PNGs are excluded.
    snapshots = {}
    manifests = sorted(
        root.glob("*/manifest.json"),
        key=lambda p: (p.parent.name != "original", p.parent.name),
    )

    for path in manifests:
        manifest = json.loads(path.read_text())
        for key in ["config", "pairs", "shared_code_sha256", "runtime"]:
            if manifest.get(key) != baseline.get(key):
                raise ValueError(f"Mismatched {key}: {path.parent.name}")

        files, counts = [], Counter()
        size = manifest["config"]["image_size"]

        for index, (label, seed) in enumerate(manifest["pairs"]):
            image_path = path.parent / f"image_{index:04d}.png"
            if not image_path.exists():
                continue

            try:
                with Image.open(image_path) as image:
                    if image.size != (size, size) or image.mode != "RGB":
                        raise ValueError("Unexpected dimensions or colour mode")
                    image.verify()
            except (OSError, SyntaxError, ValueError) as exc:
                print(f"Skipping invalid PNG: {image_path} ({exc})")
                continue

            files.append(image_path)
            counts[label] += 1

        snapshots[path.parent.name] = (files, counts)

    device = torch.device("cpu")
    model = None
    recipe = (
        "clean-inception2048", "cpu", torch.__version__,
        version("clean-fid"), version("torchvision"), version("pillow"),
    )

    def features(files, name):
        nonlocal model

        inventory = [
            (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
            for p in files
        ]
        key = hashlib.sha256(
            json.dumps([recipe, inventory]).encode()
        ).hexdigest()
        cache = output / f"{name}_features.npz"

        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if saved["key"].item() == key:
                    print(f"Cached: {name}, {len(files)} images", flush=True)
                    return saved["features"].copy()

        if model is None:
            model = build_feature_extractor(
                "clean", device=device, use_dataparallel=False
            )

        print(f"Extracting: {name}, {len(files)} images", flush=True)
        with torch.inference_mode():
            values = fid.get_files_features(
                [str(p) for p in files],
                model=model,
                num_workers=0,
                batch_size=16,
                device=device,
                mode="clean",
            )

        if (
            values.ndim != 2
            or len(values) != len(files)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid features: {name}")

        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, key=key, features=values)
        temporary.replace(cache)
        return values

    rows = []
    try:
        real_features = features(real_files, "real_reference")

        for name, (files, counts) in snapshots.items():
            n = len(files)
            score = (
                float(fid.fid_from_feats(features(files, name), real_features))
                if n >= 2 else float("nan")
            )
            if n >= 2 and not np.isfinite(score):
                raise ValueError(f"Nonfinite FID: {name}")

            rows.append({
                "variant": name,
                "generated_images": n,
                "real_images": len(real_files),
                "fid_preliminary": score,
                "min_images_per_class": min(counts.get(c, 0) for c in labels),
                "max_images_per_class": max(counts.get(c, 0) for c in labels),
                "images_complete": n == planned_images,
            })

            print(f"{name}: {n} images, FID = {score:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(
                output / "fid_preliminary.csv", index=False
            )
    finally:
        del model

    print("Saved:", output / "fid_preliminary.csv")
    return pd.DataFrame(rows)
