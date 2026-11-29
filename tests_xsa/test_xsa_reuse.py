"""XSA, inverse-k damping, compact checkpoints and the fixed block selection (CPU only)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from team_pipeline.runtime import write_json
from team_pipeline.sampling import checkpoint_stats
from xsa_method import (ScheduledBlocks, load_compact_checkpoint, load_fixed_selection,
                        run_method, write_fixed_selection, xsa_attention_scope,
                        xsa_filter_heads)
from xsa_method import attention as xsa


def test_xsa_projection():
    with torch.random.fork_rng():
        torch.manual_seed(184)
        o, v = torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 8)
        z = xsa_filter_heads(o, v)
        torch.testing.assert_close((z * F.normalize(v, dim=-1)).sum(-1),
                                   torch.zeros(2, 3, 5), atol=1e-6, rtol=0)
        # Zero/epsilon-clamped vectors must remain finite; zero V leaves O alone.
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            for magnitude in [0.0, 1e-30, 1e-10, 1e-7]:
                small = torch.full_like(v, magnitude).to(dtype)
                result = xsa_filter_heads(o.to(dtype), small)
                assert torch.isfinite(result).all()
                if magnitude == 0:
                    torch.testing.assert_close(result, o.to(dtype), atol=0, rtol=0)


def test_xsa_attention_paths():
    from timm.models.vision_transformer import Attention
    with torch.random.fork_rng():
        torch.manual_seed(185)
        attn = Attention(24, num_heads=3, qkv_bias=True).eval().requires_grad_(False)
        x = torch.randn(2, 5, 24)
        # Both timm attention kernels stay in use; no change when XSA is off.
        paths = [False, True] if hasattr(attn, "fused_attn") else [None]
        for fused in paths:
            if fused is not None:
                attn.fused_attn = fused
            expected_off = attn(x)
            with xsa_attention_scope(attn, enabled=False):
                actual_off = attn(x)
            torch.testing.assert_close(actual_off, expected_off, atol=0, rtol=0)
            with xsa_attention_scope(attn):
                actual_on = attn(x)
            qkv = attn.qkv(x).reshape(2, 5, 3, 3, 8).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q = attn.q_norm(q) if hasattr(attn, "q_norm") else q
            k = attn.k_norm(k) if hasattr(attn, "k_norm") else k
            o = F.scaled_dot_product_attention(q, k, v) if fused else (
                ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1) @ v)
            expected_on = xsa_filter_heads(o, v).transpose(1, 2).reshape(2, 5, 24)
            norm = getattr(attn, "norm", nn.Identity())
            expected_on = attn.proj_drop(attn.proj(norm(expected_on)))
            torch.testing.assert_close(actual_on, expected_on, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(attn(x), expected_off, atol=0, rtol=0)
        # Failure during a replacement must not leave XSA active on later calls.
        boundary = getattr(attn, "norm", attn.proj)
        before = (len(attn.qkv._forward_hooks), len(boundary._forward_pre_hooks))
        with pytest.raises(RuntimeError, match="deliberate"):
            with xsa_attention_scope(attn):
                raise RuntimeError("deliberate")
        assert before == (len(attn.qkv._forward_hooks), len(boundary._forward_pre_hooks))
        # Newer timm additionally supports masks, Q/K norms, post-attention norm
        # and an optional attention gate: exercise them without changing forward.
        import inspect
        parameters = inspect.signature(Attention).parameters
        if {"qk_norm", "scale_norm", "gated"} <= parameters.keys():
            normalized = Attention(24, 3, qkv_bias=True, qk_norm=True,
                                   scale_norm=True, gated=True, norm_layer=nn.LayerNorm).eval()
            normalized.requires_grad_(False)
            mask = torch.ones(5, 5, dtype=torch.bool).tril()
            for fused in [False, True]:
                normalized.fused_attn = fused
                off = normalized(x, attn_mask=mask)
                with xsa_attention_scope(normalized, enabled=False):
                    torch.testing.assert_close(normalized(x, attn_mask=mask), off, atol=0, rtol=0)
                with xsa_attention_scope(normalized):
                    actual = normalized(x, attn_mask=mask)
                q, k, v = normalized.qkv(x).reshape(2, 5, 3, 3, 8).permute(2, 0, 3, 1, 4).unbind(0)
                q, k = normalized.q_norm(q), normalized.k_norm(k)
                if fused:
                    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                else:
                    logits = ((q * normalized.scale) @ k.transpose(-2, -1)).masked_fill(~mask, -float("inf"))
                    o = logits.softmax(-1) @ v
                heads = xsa_filter_heads(o, v).transpose(1, 2).reshape(2, 5, 24)
                expected = normalized.norm(heads) * normalized.gate(x).sigmoid()
                expected = normalized.proj_drop(normalized.proj(expected))
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_xsa_schedule_and_registration(monkeypatch):
    from timm.models.vision_transformer import Attention

    class ProbeBlock(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.attn = Attention(12, num_heads=3, qkv_bias=True)
            self.inputs = []

        def forward(self, x, c):
            self.inputs.append((x.detach().clone(), c))
            return x + self.attn(x) + c[:, None, :]

    with torch.random.fork_rng():
        torch.manual_seed(186)
        blocks = [ProbeBlock(i) for i in range(28)]
        schedule = ScheduledBlocks(blocks, [4, 7], "xsa_reuse", alpha=1.0)
        schedule.eval().requires_grad_(False)
        expected_sources = [0, 1, 2, 3, 3, 5, 6, 6, *range(8, 28)]
        metadata = schedule.metadata()
        assert [s["source"] for s in metadata["execution_schedule"]] == expected_sources
        assert [s["slot"] for s in metadata["execution_schedule"] if s["xsa"]] == [4, 7]
        assert metadata["index_base"] == 0 and metadata["retained"] == [i for i in range(28) if i not in [4, 7]]
        assert schedule.retained["3"] is blocks[3] and schedule.retained["6"] is blocks[6]
        retained_ids = {id(p) for b in blocks if b.index not in [4, 7] for p in b.parameters()}
        discarded_ids = {id(p) for b in [blocks[4], blocks[7]] for p in b.parameters()}
        registered_ids = {id(p) for p in schedule.parameters()}
        assert registered_ids == retained_ids and not registered_ids & discarded_ids
        assert len(schedule.retained) == 26 and len(schedule) == 28
        assert all(not p.requires_grad for p in schedule.parameters())
        assert not any(key.split(".")[1] in {"4", "7"} for key in schedule.state_dict())

        events, qkv_inputs, ordinary_outputs = [], {3: [], 6: []}, {}
        original_filter = xsa_filter_heads

        def record_filter(o, v, eps=1e-8):
            events.append(active_slot[0])
            return original_filter(o, v, eps)

        monkeypatch.setattr(xsa, "xsa_filter_heads", record_filter)
        handles = []
        for index in [3, 6]:
            handles.append(blocks[index].attn.qkv.register_forward_pre_hook(
                lambda module, args, index=index: qkv_inputs[index].append(args[0].detach().clone())))
        x, c = torch.randn(1, 5, 12) * 0.01, torch.randn(1, 12) * 0.01
        active_slot = [None]
        try:
            for slot, call in enumerate(schedule):
                active_slot[0] = slot
                prior = x.clone()
                x = call(x, c)
                if slot in [3, 6]:
                    ordinary_outputs[slot] = x.clone()
                # Each additional call receives the immediately preceding output.
                if slot in [4, 7]:
                    source = 3 if slot == 4 else 6
                    torch.testing.assert_close(blocks[source].inputs[-1][0], prior)
                    assert blocks[source].inputs[-1][1] is c
            assert events == [4, 7]
            assert torch.isfinite(x).all()
            for index in [3, 6]:
                assert len(qkv_inputs[index]) == 2
                assert not torch.equal(*qkv_inputs[index])
                # The ordinary retained call remains the exact original block path.
                input_x, input_c = blocks[index].inputs[0]
                ordinary = blocks[index](input_x, input_c)
                torch.testing.assert_close(ordinary, ordinary_outputs[index], atol=0, rtol=0)
        finally:
            for handle in handles:
                handle.remove()


def test_inverse_k_damping():
    class AddBlock(nn.Module):
        def forward(self, x, c):
            return x + 1

    def evaluate(schedule):
        x = torch.zeros(1)
        for call in schedule:
            x = call(x, None)
        return x

    schedule = ScheduledBlocks([AddBlock() for _ in range(6)], [1, 2, 4], "damped")
    entries = schedule.metadata()["execution_schedule"]
    assert [entry["source"] for entry in entries] == [0, 0, 0, 3, 3, 5]
    assert [entry["iteration"] for entry in entries] == [1, 2, 3, 1, 2, 1]
    assert [entry["scale"] for entry in entries] == [1.0, 0.5, 1 / 3, 1.0, 0.5, 1.0]
    assert schedule.metadata()["damping_policy"] == "inverse_k"
    assert schedule.metadata()["replacement_residual_scale"] is None
    torch.testing.assert_close(evaluate(schedule), torch.tensor([13 / 3]))
    # Calling a forward again starts from the same precomputed k values.
    torch.testing.assert_close(evaluate(schedule), evaluate(schedule), atol=0, rtol=0)
    fixed = ScheduledBlocks([AddBlock() for _ in range(6)], [1, 2, 4], "damped", alpha=0.25)
    assert fixed.metadata()["damping_policy"] == "fixed"
    torch.testing.assert_close(evaluate(fixed), torch.tensor([3.75]))
    ordinary = ScheduledBlocks([AddBlock() for _ in range(6)], [1, 2, 4], "loop")
    torch.testing.assert_close(evaluate(ordinary), torch.tensor([6.0]))


def test_xsa_checkpoint_and_fixed_selection(tmp_path, monkeypatch):
    import sys
    import types
    from timm.models.vision_transformer import Attention

    class SmallModel(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.blocks = nn.ModuleList([nn.ModuleDict({"attn": Attention(12, 3)}) for _ in range(28)])

    monkeypatch.setitem(sys.modules, "models", types.SimpleNamespace(DiT_XL_2=SmallModel))
    model = SmallModel()
    model.blocks = ScheduledBlocks(model.blocks, [4, 7], "xsa_reuse", 1.0, xsa_eps=1e-7)
    path = tmp_path / "compact.pt"
    stats = checkpoint_stats(model, path, keep=True)
    loaded = load_compact_checkpoint(path)
    assert loaded.blocks.metadata() == model.blocks.metadata()
    assert stats["unique_blocks"] == 26 and stats["block_evaluations_per_forward"] == 28
    assert all(not p.requires_grad for p in loaded.parameters())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, atol=0, rtol=0)
    selection = write_fixed_selection(tmp_path)
    assert selection["removed"] == [4, 7] and selection["index_base"] == 0
    assert load_fixed_selection(tmp_path) == selection
    # Verify the public entry point uses shared config/pairs and fixed indices.
    config, pairs = {"device": "cpu"}, [[207, 10016]]
    protocol = {"splits": {"validation": pairs}}
    run_args = SimpleNamespace()
    load_run = lambda args: (tmp_path, protocol, config)
    calls = []

    def capture_run(config_arg, pairs_arg, output, **kwargs):
        calls.append((config_arg, pairs_arg, output, kwargs))

    for mode in ["removal", "loop", "xsa_reuse"]:
        run_method(run_args, "validation", mode, mode, load_run=load_run,
                   run_variant=capture_run, alpha=1.0)
        actual_config, actual_pairs, output, kwargs = calls[-1]
        assert actual_config is config and actual_pairs is pairs
        assert output == tmp_path / "validation" / mode
        assert kwargs["mode"] == mode and kwargs["removed"] == [4, 7]
        assert kwargs["alpha"] == 1.0 and kwargs["model_transform"] is None
    with pytest.raises(ValueError, match="alpha=1.0"):
        run_method(run_args, "validation", "xsa_reuse", "bad_alpha", load_run=load_run,
                       run_variant=capture_run, alpha="inverse_k")
    selection["removed"] = [3, 6]
    write_json(tmp_path / "profile/selection.json", selection)
    with pytest.raises(ValueError, match="frozen"):
        write_fixed_selection(tmp_path)
