"""Imagenette reference builder of the Damped notebook: replaces unreadable images deterministically."""
import hashlib
import json
import warnings
from pathlib import Path

from .data import IMAGENETTE_CLASSES, validate_pairs
from .runtime import write_json


def prepare_imagenette_reference(source_root, prepared_root, pairs, *,
                                 images_per_class=500, image_size=256, seed=0):
    """Export a deterministic, class-balanced real-image reference and reuse it.

    Uses the dataset's TRAIN split as real FID reference data; DiT is not trained.
    Generated labels come from the saved run manifest, never assumed local ids.
    Source files/archives live outside the prepared image folder so Clean-FID
    cannot accidentally include raw images or grids in the reference.
    """
    from collections import Counter
    import random
    from PIL import Image as PILImage, ImageOps

    pairs = validate_pairs(pairs)
    counts = Counter(label for label, seed_value in pairs)
    class_map = {label: (synset, name) for label, synset, name in IMAGENETTE_CLASSES}
    labels = sorted(counts)
    if set(labels) - class_map.keys():
        raise ValueError("Run contains classes outside Imagenette; prepare a new run using CLASS_LABELS")
    if len(set(counts.values())) != 1:
        raise ValueError("Use balanced generated class counts to match the real reference")
    if type(images_per_class) is not int or images_per_class < 2:
        raise ValueError("images_per_class must be an integer >= 2")
    if type(image_size) is not int or image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("Reference seed must be a nonnegative integer")
    settings = dict(
        dataset="Imagenette v2", source_split="train", source_size="full",
        source_url="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
        archive_md5="fe2fc210e6bb7c5664d602c3cd71e612",
        labels=labels, images_per_class=images_per_class, image_size=image_size,
        selection="seeded sample with deterministic unreadable-image replacement v1",
        seed=seed, preprocessing="RGB; aspect-preserving bicubic resize and center crop; PNG",
    )
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(prepared_root) / f"imagenette2_train_{images_per_class}perclass_{digest}"
    manifest_path = output / "reference_manifest.json"
    expected = {f"class_{label:04d}_{i:04d}.png"
                for label in labels for i in range(images_per_class)}
    description = (
        f"Imagenette v2 full-resolution train split; ImageNet labels={labels}; "
        f"{images_per_class} real images per class, selected with seed={seed}; "
        f"RGB; aspect-preserving bicubic resize and center crop to {image_size}x{image_size}; PNG."
    )
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        actual = {p.name for p in output.glob("*.png") if p.is_file()}
        if (saved.get("settings") != settings or actual != expected
                or any((output / filename).stat().st_size == 0 for filename in expected)):
            raise ValueError(f"Cached Imagenette reference is incomplete or inconsistent: {output}")
        print("Reusing real FID reference:", output, flush=True)
        return output, description

    from torchvision.datasets import Imagenette
    source_root = Path(source_root)
    print("Preparing Imagenette v2 full-resolution reference (one-time download).", flush=True)
    Imagenette(root=str(source_root), split="train", size="full", download=True)
    selections = {}
    skipped_sources = []
    extensions = {".jpeg", ".jpg", ".png"}
    for label in labels:
        synset, name = class_map[label]
        folder = source_root / "imagenette2" / "train" / synset
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions)
        if len(files) < images_per_class:
            raise ValueError(f"{name} ({label}) has {len(files)} real images; requested {images_per_class}")
        rng = random.Random(seed + label)
        candidates = rng.sample(files, images_per_class)
        initial = set(candidates)
        remaining = [p for p in files if p not in initial]
        rng.shuffle(remaining)
        candidates.extend(remaining)
        readable = []
        for source in candidates:
            try:
                with PILImage.open(source) as image:
                    image.convert("RGB").load()  # Decode pixels, not just the header.
            except (OSError, ValueError) as exc:
                skipped_sources.append(dict(source=str(source.relative_to(source_root)),
                                            error=str(exc)))
                warnings.warn(f"Skipping unreadable reference image {source}: {exc}", stacklevel=2)
                continue
            readable.append(source)
            if len(readable) == images_per_class:
                break
        if len(readable) < images_per_class:
            raise ValueError(f"{name} ({label}) has only {len(readable)} readable images; "
                             f"requested {images_per_class}. Repair or re-extract {source_root}.")
        selections[label] = sorted(readable)
    output.mkdir(parents=True, exist_ok=True)
    if {p.name for p in output.glob("*.png")} - expected:
        raise ValueError(f"Unexpected images in reference folder: {output}")
    inventory = []
    for label in labels:
        for i, source in enumerate(selections[label]):
            filename = f"class_{label:04d}_{i:04d}.png"
            with PILImage.open(source) as image:
                image = ImageOps.fit(image.convert("RGB"), (image_size, image_size),
                                     method=PILImage.Resampling.BICUBIC, centering=(0.5, 0.5))
                image.save(output / filename)
            inventory.append(dict(file=filename, label=label,
                                  source=str(source.relative_to(source_root))))
        print(f"Real reference class {label}: {images_per_class} images", flush=True)
    write_json(manifest_path, dict(settings=settings, images=len(inventory), inventory=inventory,
                                   skipped_sources=skipped_sources))
    print("Saved real FID reference:", output, flush=True)
    return output, description
