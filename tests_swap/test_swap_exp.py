"""CPU tests on a tiny DiT: schedule semantics, accounting, config generation."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swap_exp import configs as C, evalset, model as M  # noqa: E402
from swap_exp.schedule import SlotBlocks  # noqa: E402

models = M._import_dit()


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    net = models.DiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32, depth=8,
                     num_heads=4, num_classes=10).eval()
    # adaLN-Zero init makes every block the identity; randomise so blocks matter.
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.ndim > 1 else None
    net.all_blocks = list(net.blocks)
    return net


def run(net, rules):
    net.blocks = SlotBlocks(net.all_blocks, rules) if rules is not None else torch.nn.ModuleList(net.all_blocks)
    x, t, y = torch.randn(2, 4, 8, 8, generator=torch.Generator().manual_seed(1)), torch.tensor([5, 5]), torch.tensor([1, 2])
    with torch.inference_mode():
        return net(x, t, y)


def test_empty_schedule_is_intact(tiny):
    assert torch.equal(run(tiny, None), run(tiny, {}))


def test_alpha0_equals_skip(tiny):
    assert torch.equal(run(tiny, {3: (None, 0.0), 4: (None, 0.0)}), run(tiny, {3: (5, 0.0), 4: (5, 0.0)}))


@pytest.mark.parametrize("slot", [2, 5])
def test_self_anchor_alpha1_is_intact(tiny, slot):
    assert torch.equal(run(tiny, None), run(tiny, {slot: (slot, 1.0)}))


def test_loop_differs_from_removal_and_alpha_interpolates(tiny):
    rm = run(tiny, {3: (None, 0), 4: (None, 0)})
    one = run(tiny, {3: (5, 1.0), 4: (5, 1.0)})
    half = run(tiny, {3: (5, 0.5), 4: (5, 0.5)})
    assert not torch.allclose(rm, one) and not torch.allclose(half, one) and not torch.allclose(half, rm)
    near0 = run(tiny, {3: (5, 1e-6), 4: (5, 1e-6)})
    assert torch.allclose(near0, rm, atol=1e-4)


def test_damped_formula(tiny):
    h = torch.randn(2, 16, 32)
    c = torch.randn(2, 32)
    sb = SlotBlocks(tiny.all_blocks, {3: (5, 0.3)})
    fn = list(sb)[3]
    with torch.inference_mode():
        expected = h + 0.3 * (tiny.all_blocks[5](h, c) - h)
        assert torch.allclose(fn(h, c), expected, atol=1e-6)


def test_param_and_eval_counts(tiny):
    tiny.blocks = torch.nn.ModuleList(tiny.all_blocks)
    block = sum(p.numel() for p in tiny.all_blocks[0].parameters())
    full = sum(p.numel() for p in tiny.parameters())
    run(tiny, {3: (None, 0), 4: (None, 0)})
    assert sum(p.numel() for p in tiny.parameters()) == full - 2 * block
    assert len(tiny.blocks) == 6
    run(tiny, {3: (5, 1.0), 4: (5, 1.0)})
    assert sum(p.numel() for p in tiny.parameters()) == full - 2 * block  # shared anchor stored once
    assert len(tiny.blocks) == 8  # looping keeps compute


def test_anchor_must_be_retained(tiny):
    with pytest.raises(ValueError):
        SlotBlocks(tiny.all_blocks, {3: (4, 1.0), 4: (5, 1.0)})
    with pytest.raises(ValueError):
        SlotBlocks(tiny.all_blocks, {3: (None, 0.5)})
    with pytest.raises(ValueError):
        SlotBlocks(tiny.all_blocks, {3: (5, 1.5)})


def test_flop_costs_match_analytic():
    block, fixed = M.flop_costs()
    d, T = 1152, 256
    analytic = 2 * (T * 12 * d * d + 2 * T * T * d) + 2 * 6 * d * d  # qkv+proj+mlp, attention, adaLN
    assert abs(block - analytic) / analytic < 0.02
    assert 0 < fixed < block


def test_configs_are_valid():
    configs = C.build()
    ids = [c["id"] for c in configs]
    assert len(ids) == len(set(ids)) and "intact" in ids and "rm_19_20" in ids
    assert [c["tier"] for c in configs] == sorted(c["tier"] for c in configs)
    for c in configs:
        SlotBlocks([torch.nn.Identity() for _ in range(28)], C.rules_for(c))
    anchors = {c["id"]: c["anchors"] for c in configs}
    assert anchors["loop_17_20_a16-19_alpha0.5"] == {17: 16, 20: 19}
    for c in configs:  # every loop entry has its removal baseline in the list
        assert c["removal_of"] is None or c["removal_of"] in ids


def test_evalset_nested_and_balanced():
    items = evalset.build()
    assert len(items) == 192 and len({i["seed"] for i in items}) == 192
    first16 = items[:16]
    assert {i["category"] for i in first16} == set(evalset.CATEGORIES)
    assert all(sum(i["category"] == k for i in first16) == 4 for k in evalset.CATEGORIES)
    assert len({i["class_id"] for i in items[:64]}) == 32
