"""Per-slot block schedule: normal, skip (alpha=0) or loop (anchor, alpha).

A rule maps a depth slot to ``(anchor, alpha)``. The slot then computes
``h <- h + alpha * (anchor_block(h, c) - h)``.

* no rule            -> the slot's own block runs normally
* alpha == 0         -> removal: the slot is skipped and its block is dropped
* alpha > 0, anchor  -> the anchor block's weights run at this slot (alpha == 1
                        is plain reuse and calls the block directly)

Only blocks that some slot still uses are registered, so shared anchors are
stored (and counted) once and ``sum(p.numel() for p in model.parameters())``
is the unique parameter count.
"""
from torch import nn


def normalize_rules(rules, depth):
    """Return {slot: (anchor_or_None, alpha)} after validating it."""
    out = {}
    for slot, value in dict(rules or {}).items():
        slot = int(slot)
        anchor, alpha = value
        alpha = float(alpha)
        if not 0 <= slot < depth:
            raise ValueError(f"slot {slot} outside 0..{depth - 1}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if alpha == 0.0:
            anchor = None
        elif anchor is None or not 0 <= int(anchor) < depth:
            raise ValueError(f"slot {slot}: alpha > 0 needs an anchor in 0..{depth - 1}")
        else:
            anchor = int(anchor)
        out[slot] = (anchor, alpha)
    removed = {s for s, (a, _) in out.items() if a != s}
    for slot, (anchor, _) in out.items():
        if anchor is not None and anchor in removed:
            raise ValueError(f"slot {slot}: anchor {anchor} is itself removed")
    return out


class SlotBlocks(nn.Module):
    """Drop-in for ``DiT.blocks``: iterating yields callables ``f(x, c)``."""

    def __init__(self, blocks, rules=None):
        super().__init__()
        blocks = list(blocks)
        self.depth = len(blocks)
        self.rules = normalize_rules(rules, self.depth)
        self.steps = []  # (slot, source_block_index, alpha) for every real call
        for slot in range(self.depth):
            if slot not in self.rules:
                self.steps.append((slot, slot, 1.0))
            else:
                anchor, alpha = self.rules[slot]
                if anchor is not None:
                    self.steps.append((slot, anchor, alpha))
        used = sorted({src for _, src, _ in self.steps})
        self.retained = nn.ModuleDict({str(i): blocks[i] for i in used})

    @property
    def removed(self):
        return sorted(s for s, (a, _) in self.rules.items() if a != s)

    @property
    def block_evaluations(self):
        return len(self.steps)

    def __len__(self):
        return len(self.steps)

    @staticmethod
    def _damped(block, alpha):
        def call(x, c):
            return x + alpha * (block(x, c) - x)
        return call

    def __iter__(self):
        for _, src, alpha in self.steps:
            block = self.retained[str(src)]
            yield block if alpha == 1.0 else self._damped(block, alpha)

    def metadata(self):
        return dict(depth=self.depth, removed=self.removed,
                    retained=[int(k) for k in self.retained.keys()],
                    block_evaluations=self.block_evaluations,
                    steps=[dict(slot=s, source=src, alpha=a) for s, src, a in self.steps])
