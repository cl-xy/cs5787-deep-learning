"""Input contract: label/seed validation, protocol splits, fixed noise, preprocessing, class table."""
import hashlib
import json
import torch
from numbers import Integral
from pathlib import Path


IMAGENETTE_CLASSES = (
    (0,   "n01440764", "tench"),
    (217, "n02102040", "English springer"),
    (482, "n02979186", "cassette player"),
    (491, "n03000684", "chain saw"),
    (497, "n03028079", "church"),
    (566, "n03394916", "French horn"),
    (569, "n03417042", "garbage truck"),
    (571, "n03425413", "gas pump"),
    (574, "n03445777", "golf ball"),
    (701, "n03888257", "parachute"),
)


CLASS_LABELS = tuple(label for label, synset, name in IMAGENETTE_CLASSES)


def validate_pairs(pairs):
    """Return nonempty, unique ImageNet (label, seed) pairs without silent coercion."""
    result = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("Each sample must contain a label and seed")
        label, seed = pair
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in pair):
            raise ValueError("Labels and seeds must be integers")
        if not 0 <= label < 1000 or not 0 <= seed < 2**63 - 1_000_000:
            raise ValueError("Invalid ImageNet label or seed")
        result.append((int(label), int(seed)))
    if not result or len(set(result)) != len(result):
        raise ValueError("Sample pairs must be nonempty and unique")
    if len({s for _, s in result}) != len(result):
        raise ValueError("Use a different seed for every image")
    return result


def make_protocol(labels=None,
                  calibration_per_class=2, validation_per_class=2, test_per_class=8):
    """Balanced pilot with three disjoint seed sets; all members use this file."""
    labels = list(CLASS_LABELS if labels is None else labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Use nonempty, unique class labels")
    counts = [calibration_per_class, validation_per_class, test_per_class]
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in counts):
        raise ValueError("Samples per class must be positive integers")
    splits = {}
    next_seed = 10_000
    for name, count in zip(["calibration", "validation", "test"], counts):
        pairs = [(label, next_seed + i) for i, label in
                 enumerate(label for _ in range(count) for label in labels)]
        splits[name] = [list(pair) for pair in validate_pairs(pairs)]
        next_seed += len(pairs)
    return dict(version=1, settings=dict(image_size=256, architecture="DiT-XL/2",
                sampling_steps=50, cfg_scale=4.0, sampler="official ancestral p_sample_loop",
                dtype="float32", tf32=False, deterministic_algorithms=True,
                batch_size_images=1, initial_noise_device="cpu", sampler_seed_offset=1_000_000,
                vae_id="stabilityai/sd-vae-ft-mse",
                vae_revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
                dit_commit="ed81ce2229091fd4ecc9a223645f95cf379d582b",
                checkpoint_sha256="9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521"),
                splits=splits)


def load_protocol(path):
    protocol = (json.loads(json.dumps(path)) if isinstance(path, dict)
                else json.loads(Path(path).read_text()))
    if protocol.get("version") != 1 or set(protocol.get("splits", {})) != {"calibration", "validation", "test"}:
        raise ValueError("Expected protocol version 1 with calibration, validation and test splits")
    all_seeds = set()
    for name, pairs in protocol["splits"].items():
        pairs = validate_pairs(pairs)
        seeds = {seed for _, seed in pairs}
        if all_seeds & seeds:
            raise ValueError(f"Seed leakage into {name}")
        all_seeds |= seeds
    settings = protocol["settings"]
    if settings["image_size"] != 256 or settings["architecture"] != "DiT-XL/2":
        raise ValueError("This protocol supports DiT-XL/2 at 256 pixels")
    if settings.get("tf32") is not False or settings.get("deterministic_algorithms") is not True:
        raise ValueError("Use deterministic FP32 settings with TF32 disabled")
    if settings["dtype"] != "float32" or settings["sampler"] != "official ancestral p_sample_loop":
        raise ValueError("Unsupported dtype or sampler")
    if settings.get("sampler_seed_offset") != 1_000_000 or settings.get("initial_noise_device") != "cpu" or settings.get("batch_size_images") != 1:
        raise ValueError("Unsupported input noise or batch settings")
    steps = settings["sampling_steps"]
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= 1000:
        raise ValueError("sampling_steps must be an integer between 2 and 1000")
    if not isinstance(settings["cfg_scale"], (float, int)) or not 0 <= settings["cfg_scale"] < float("inf"):
        raise ValueError("cfg_scale must be finite and nonnegative")
    if not settings.get("vae_revision") or not settings.get("dit_commit") or not settings.get("checkpoint_sha256"):
        raise ValueError("Pin source, checkpoint and VAE revisions")
    return protocol


def protocol_hash(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def initial_latent(seed, device):
    """Same CPU FP32 initial noise on all machines; transfer only after generation."""
    return torch.randn((1, 4, 32, 32), dtype=torch.float32,
                       generator=torch.Generator(device="cpu").manual_seed(int(seed))).to(device)


def preprocess_image(image, expected_size=None):
    """Canonical LPIPS/storage input: one RGB FP32 CPU image in [-1, 1].

    Generated images are already 256x256: do not resize, crop or normalize each
    image independently. PNGs are previews; evaluation uses the saved tensors.
    """
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("Expected image shape [1, 3, H, W]")
    if expected_size is not None and tuple(image.shape[-2:]) != (expected_size, expected_size):
        raise ValueError("Image size differs from the shared protocol")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("Images must contain finite floating-point values")
    if image.min() < -1.00001 or image.max() > 1.00001:
        raise ValueError("Expected decoded image range [-1, 1]")
    return image.detach().to(device="cpu", dtype=torch.float32).clamp(-1, 1).contiguous()
