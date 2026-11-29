"""Model loading, deterministic sampling and ``run_variant``."""
import time
import torch
from pathlib import Path
from torch import nn

from xsa_method import ScheduledBlocks
from .data import initial_latent, preprocess_image, validate_pairs
from .profiling import FeatureProfiler
from .provenance import shared_code_hash
from .runtime import _cleanup, environment, paired_rng, select_device, synchronize, write_json


def load_model(checkpoint, removed=(), mode="original", alpha="inverse_k"):
    from models import DiT_XL_2
    # Avoid allocating a second full set of initialized XL weights in unified memory.
    with torch.device("meta"):
        model = DiT_XL_2(input_size=32, num_classes=1000)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.blocks = ScheduledBlocks(model.blocks, removed, mode, alpha)
    return model.eval().requires_grad_(False)


def checkpoint_stats(model, path, keep=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # CPU serialization happens before the model goes to device; no hidden device copies.
    torch.save(dict(format_version=1, architecture="DiT-XL/2-256",
                    schedule=(model.blocks.metadata() if hasattr(model.blocks, "metadata") else dict(mode="custom")), state_dict=model.state_dict()), path)
    result = dict(unique_parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_bytes=path.stat().st_size,
                  parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                  unique_blocks=(len(model.blocks.retained) if hasattr(model.blocks, "retained") else len(model.blocks)),
                  block_evaluations_per_forward=len(model.blocks))
    if not keep:
        path.unlink()
    return result


def download_checkpoint(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            "https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt", str(path))
    return path


@torch.inference_mode()
def generate(model, vae, diffusion, label, seed, cfg_scale=4.0, progress=False):
    device = next(model.parameters()).device
    # Independent CPU generator makes initial latents independent of prior work.
    z = initial_latent(seed, device)
    z = torch.cat([z, z], dim=0)
    labels = torch.tensor([int(label), 1000], device=device)
    # Reset the complete ancestral-sampler noise stream for every paired sample.
    with paired_rng(device, int(seed) + 1_000_000):
        samples = diffusion.p_sample_loop(model.forward_with_cfg, z.shape, noise=z,
            clip_denoised=False, model_kwargs=dict(y=labels, cfg_scale=cfg_scale),
            progress=progress, device=device)
        image = vae.decode(samples[:1] / 0.18215).sample.clamp(-1, 1)
    if not torch.isfinite(image).all():
        raise RuntimeError(f"Nonfinite image: label={label}, seed={seed}")
    return preprocess_image(image)


@torch.inference_mode()
def warmup(model, vae, cfg_scale):
    device = next(model.parameters()).device
    z = torch.zeros(2, 4, 32, 32, device=device)
    model.forward_with_cfg(z, torch.full((2,), 999, device=device, dtype=torch.long),
                           torch.tensor([0, 1000], device=device), cfg_scale)
    vae.decode(z[:1] / 0.18215)
    synchronize(device)


def _prepare(config, mode, removed, alpha, model_transform=None):
    device = select_device(config.get("device", "auto"))
    torch.use_deterministic_algorithms(True, warn_only=device.type == "mps")
    from diffusion import create_diffusion
    from diffusers import AutoencoderKL
    model = load_model(config["checkpoint"], removed, mode, alpha)
    if model_transform is not None:
        model = model_transform(model)
        if not isinstance(model, nn.Module):
            raise TypeError("model_transform must return a torch.nn.Module")
        model.eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(config["vae_id"], revision=config.get("vae_revision"))
    vae.eval().requires_grad_(False)
    diffusion = create_diffusion(str(config["sampling_steps"]))
    return model, vae, diffusion


def calibrate(config, pairs, output):
    import pandas as pd
    pairs = validate_pairs(pairs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model, vae, diffusion = _prepare(config, "original", (), 1)
    try:
        device = select_device(config.get("device", "auto"))
        model.to(device); vae.to(device)
        frames = []
        for label, seed in pairs:
            with FeatureProfiler(model) as profiler:
                generate(model, vae, diffusion, label, seed, config["cfg_scale"])
            frame = profiler.frame()
            frame["label"], frame["seed"] = label, seed
            frames.append(frame)
            print(f"Profiled label={label}, seed={seed}", flush=True)
            del profiler
        frame = pd.concat(frames, ignore_index=True)
        frame.to_csv(output / "feature_changes.csv", index=False)
        write_json(output / "calibration_manifest.json", dict(config=config, pairs=pairs))
        return frame
    finally:
        del model, vae, diffusion
        _cleanup()


def run_variant(config, pairs, output, mode="original", removed=(), alpha="inverse_k",
                keep_checkpoint=False, model_transform=None, method_metadata=None):
    import pandas as pd
    from torchvision.utils import save_image
    pairs = validate_pairs(pairs)
    select_device(config.get("device", "auto"))
    if model_transform is not None and (mode != "original" or removed):
        raise ValueError("Use either a custom transform or a built-in mode, not both")
    output = Path(output)
    # Never silently mix outputs from different settings or overwrite prior results.
    output.mkdir(parents=True, exist_ok=False)
    model, vae, diffusion = _prepare(config, mode, removed, alpha, model_transform)
    try:
        schedule = model.blocks.metadata() if hasattr(model.blocks, "metadata") else dict(mode="custom")
        stats = checkpoint_stats(model, output / "model.pt", keep_checkpoint)
        write_json(output / "manifest.json", dict(config=config, pairs=pairs,
                   schedule=schedule, stats=stats, method_metadata=method_metadata or {},
                   shared_code_sha256=shared_code_hash(),
                   runtime=environment(config.get("device", "auto")),
                   vae_commit=getattr(vae.config, "_commit_hash", None),
                   timing="synchronized diffusion + VAE decode + CPU image transfer; excludes loading, warmup, PNG/checkpoint writes, profiling and LPIPS"))
        device = select_device(config.get("device", "auto"))
        model.to(device); vae.to(device)
        warmup(model, vae, config["cfg_scale"])
        rows, images = [], []
        for index, (label, seed) in enumerate(pairs):
            _cleanup()
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            image = generate(model, vae, diffusion, label, seed, config["cfg_scale"])
            synchronize(device)
            elapsed = time.perf_counter() - start
            row = dict(index=index, label=label, seed=seed, latency_s=elapsed,
                       device=str(device),
                       peak_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                       peak_reserved_bytes=(torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None),
                       mps_allocated_bytes_after_sample=(torch.mps.current_allocated_memory()
                           if device.type == "mps" else None),
                       mps_driver_bytes_after_sample=(torch.mps.driver_allocated_memory()
                           if device.type == "mps" else None))
            rows.append(row)
            # Keep only a small preview in RAM, even for 5,000-image runs.
            if len(images) < 16:
                images.append(image)
            image = preprocess_image(image, config["image_size"])
            torch.save(image, output / f"image_{index:04d}.pt")
            save_image(image, output / f"image_{index:04d}.png", normalize=True, value_range=(-1, 1))
            pd.DataFrame(rows).to_csv(output / "samples.csv", index=False)
            print(f"{mode}: {index + 1}/{len(pairs)}, {elapsed:.2f} s", flush=True)
        save_image(torch.cat(images), output / "grid.png", nrow=4,
                   normalize=True, value_range=(-1, 1))
        return pd.DataFrame(rows)
    finally:
        del model, vae, diffusion
        _cleanup()
