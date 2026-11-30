"""Load DiT-XL/2 + VAE, sample with DDIM, count parameters and FLOPs."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede `import torch`

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIT_REPO = ROOT / "third_party" / "DiT"
CHECKPOINT = ROOT / "checkpoints" / "DiT-XL-2-256x256.pt"
VAE_ID = "stabilityai/sd-vae-ft-mse"
VAE_SCALE = 0.18215
LATENT = (4, 32, 32)

DEFAULTS = dict(steps=25, cfg_scale=4.0, dtype="fp16", sampler="ddim", eta=0.0, chunk=8)
DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


def device_for(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def clear_cache(device):
    import gc
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _import_dit():
    if str(DIT_REPO) not in sys.path:
        sys.path.insert(0, str(DIT_REPO))
    import models  # noqa: WPS433
    if Path(models.__file__).resolve() != DIT_REPO / "models.py":
        raise RuntimeError("an unrelated 'models' module is already imported")
    return models


def _patch_mps_sampler():
    """The official sampler indexes float64 numpy tables, which MPS cannot hold."""
    from diffusion import gaussian_diffusion as gd
    original = gd._extract_into_tensor
    if getattr(original, "_mps_ok", False):
        return

    def extract(arr, timesteps, broadcast_shape):
        if timesteps.device.type != "mps":
            return original(arr, timesteps, broadcast_shape)
        values = torch.from_numpy(arr).float().to(timesteps.device)[timesteps]
        while values.ndim < len(broadcast_shape):
            values = values[..., None]
        return values.expand(broadcast_shape)

    extract._mps_ok = True
    gd._extract_into_tensor = extract


def load_dit(device, dtype="fp16", checkpoint=CHECKPOINT):
    models = _import_dit()
    model = models.DiT_XL_2(input_size=32, num_classes=1000)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("ema", state) if isinstance(state, dict) else state
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    torch_dtype = DTYPES[dtype]
    model.to(device=device, dtype=torch_dtype)
    # DiT builds the sinusoidal timestep features in fp32; match the MLP dtype.
    embedder = model.t_embedder

    def forward(t):
        freq = embedder.timestep_embedding(t, embedder.frequency_embedding_size)
        return embedder.mlp(freq.to(embedder.mlp[0].weight.dtype))

    embedder.forward = forward
    model.all_blocks = list(model.blocks)  # keep every block alive for config swaps
    return model


def load_vae(device):
    from diffusers import AutoencoderKL
    try:
        vae = AutoencoderKL.from_pretrained(VAE_ID, local_files_only=True)
    except Exception:  # not cached yet
        vae = AutoencoderKL.from_pretrained(VAE_ID)
    return vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


def make_diffusion(steps):
    _import_dit()
    from diffusion import create_diffusion
    _patch_mps_sampler()
    return create_diffusion(f"ddim{steps}")


def initial_noise(items):
    """Per-item CPU noise so every config and every batch layout sees the same inputs."""
    zs = []
    for it in items:
        g = torch.Generator("cpu").manual_seed(int(it["seed"]))
        zs.append(torch.randn(1, *LATENT, generator=g))
    return torch.cat(zs)


class Sampler:
    """Runs DDIM with CFG for a list of eval items; the DiT blocks are swappable."""

    def __init__(self, model, vae, settings, device):
        self.model, self.vae, self.device = model, vae, device
        self.settings = dict(settings)
        self.dtype = DTYPES[self.settings["dtype"]]
        self.diffusion = make_diffusion(self.settings["steps"])
        self.step_hook = None  # optional callable(step_index, x, t, y) for instrumentation

    def set_blocks(self, blocks):
        self.model.blocks = blocks if blocks is not None else torch.nn.ModuleList(self.model.all_blocks)

    def _model_fn(self, x, t, y, cfg_scale):
        if self.step_hook is not None:
            self.step_hook(x, t, y)
        out = self.model.forward_with_cfg(x.to(self.dtype), t, y, cfg_scale)
        return out.float()

    @torch.inference_mode()
    def latents(self, items):
        n = len(items)
        z = initial_noise(items).to(self.device)
        labels = torch.tensor([it["class_id"] for it in items], device=self.device)
        z = torch.cat([z, z])
        y = torch.cat([labels, torch.full_like(labels, 1000)])
        out = self.diffusion.ddim_sample_loop(
            self._model_fn, z.shape, noise=z, clip_denoised=False,
            model_kwargs=dict(y=y, cfg_scale=self.settings["cfg_scale"]),
            device=self.device, progress=False, eta=self.settings["eta"])
        return out[:n].float()

    @torch.inference_mode()
    def decode(self, latents):
        img = self.vae.decode(latents.float() / VAE_SCALE).sample.clamp(-1, 1)
        return ((img + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()


# ---------------------------------------------------------------- accounting

def parameter_counts(model):
    """(total unique params, params in the registered blocks) of the model as scheduled."""
    total = sum(p.numel() for p in model.parameters())
    blocks = sum(p.numel() for p in model.blocks.parameters())
    return total, blocks


_FLOP_CACHE = {}


def flop_costs(hidden=1152, tokens=256, heads=16):
    """FLOPs (2 x MACs) of one DiT block and of everything except the blocks, batch 1, CPU fp32."""
    key = (hidden, tokens, heads)
    if key in _FLOP_CACHE:
        return _FLOP_CACHE[key]
    from torch.utils.flop_counter import FlopCounterMode
    models = _import_dit()
    block = models.DiTBlock(hidden, heads).eval()
    x, c = torch.randn(1, tokens, hidden), torch.randn(1, hidden)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        block(x, c)
    block_flops = counter.get_total_flops()
    shell = models.DiT(input_size=32, patch_size=2, in_channels=4, hidden_size=hidden,
                       depth=0, num_heads=heads, num_classes=1000).eval()
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        shell(torch.randn(1, 4, 32, 32), torch.tensor([3]), torch.tensor([1]))
    _FLOP_CACHE[key] = (block_flops, counter.get_total_flops())
    return _FLOP_CACHE[key]


def config_stats(model, blocks, steps, cfg_batch=2):
    """Unique parameters and FLOPs for the model as scheduled (blocks is a SlotBlocks or None)."""
    total, block_params = parameter_counts(model)
    evals = len(blocks) if blocks is not None else len(model.all_blocks)
    block_flops, fixed_flops = flop_costs()
    forward = fixed_flops + evals * block_flops
    return dict(unique_params=total, unique_block_params=block_params, block_evaluations=evals,
                gflops_per_forward=forward / 1e9,
                gflops_per_image=forward * steps * cfg_batch / 1e9)


# --------------------------------------------------------------- provenance

def git_info():
    def run(*cmd):
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(commit=run("git", "rev-parse", "HEAD"),
                dirty=bool(run("git", "status", "--porcelain", "--", "swap_exp")),
                code_sha256=source_hash())


def source_hash():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.read_bytes())
    return h.hexdigest()[:16]
