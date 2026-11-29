"""Feature-change profiling and block selection scoring."""
import numpy as np
import torch
from pathlib import Path

from .runtime import write_json


class FeatureProfiler:
    """Per-sample L1 ratios, averaged separately over CFG's two branches.

    Hooks run only on original-model calibration trajectories. Scalar tensors
    stay on the device until collection ends, avoiding per-block CPU synchronization.
    """
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.records = []
        self.timestep = None

    def __enter__(self):
        if self.model.blocks.mode != "original":
            raise ValueError("Profile original model only.")
        # Official forward_with_cfg calls self.forward directly, bypassing root
        # Module hooks. The timestep embedder is still invoked through __call__.
        self.handles.append(self.model.t_embedder.register_forward_pre_hook(self._before))
        for index, block in self.model.blocks.retained.items():
            def hook(module, args, output, index=int(index)):
                x = args[0].float()
                ratio = (output.float() - x).abs().flatten(1).sum(1) / (
                    x.abs().flatten(1).sum(1) + 1e-8)
                cond, uncond = ratio.chunk(2)
                self.records.append(torch.stack([
                    self.timestep.float(), ratio.new_tensor(index), cond.mean(), uncond.mean()
                ]).detach())
            self.handles.append(block.register_forward_hook(hook))
        return self

    def _before(self, module, args):
        self.timestep = args[0][0].detach()

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def frame(self):
        import pandas as pd
        if not self.records:
            raise RuntimeError("No profile records collected.")
        values = torch.stack(self.records).cpu().numpy()
        frame = pd.DataFrame(values, columns=["timestep", "block", "conditional", "unconditional"])
        frame[["timestep", "block"]] = frame[["timestep", "block"]].astype(int)
        frame["mean_cfg"] = frame[["conditional", "unconditional"]].mean(axis=1)
        return frame


def summarize_profile(frame, output, remove_count=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Average samples within each timestep first, then give each timestep equal weight.
    matrix = frame.groupby(["block", "timestep"])["mean_cfg"].mean().unstack()
    matrix = matrix.reindex(columns=sorted(matrix.columns, reverse=True))
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Incomplete or nonfinite feature profile.")
    scores = matrix.mean(axis=1).rename("mean_feature_change").to_frame()
    depth = len(scores)
    candidates = scores.loc[~scores.index.isin([0, depth - 1])]
    if not 0 < remove_count <= len(candidates):
        raise ValueError("Invalid removal budget.")
    removed = sorted(candidates.sort_values("mean_feature_change", kind="stable").head(remove_count).index.tolist())
    scores["selected"] = scores.index.isin(removed)
    # Stages refer to sampling order, NOT increasing numerical diffusion t.
    for stage, columns in zip(["early_noisy", "middle", "late_clean"],
                              np.array_split(matrix.columns.to_numpy(), 3)):
        scores[stage] = matrix.loc[:, columns].mean(axis=1)
    scores.to_csv(output / "block_scores.csv", index_label="block")
    matrix.to_csv(output / "feature_change_matrix.csv")
    write_json(output / "selection.json", dict(removed=removed, protected=[0, depth - 1],
        scoring="mean of per-sample normalized L1 changes, equally averaged over CFG branches and timesteps"))
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    for ax, values, title in zip(axes, [matrix.to_numpy(), np.log10(matrix.to_numpy().clip(1e-12))],
                                  ["Mean normalized feature change", "log10 normalized feature change"]):
        im = ax.imshow(values, aspect="auto", interpolation="nearest")
        ticks = np.unique(np.linspace(0, len(matrix.columns) - 1, min(6, len(matrix.columns))).astype(int))
        ax.set_xticks(ticks, [str(matrix.columns[i]) for i in ticks])
        ax.set_yticks(range(depth))
        ax.set_xlabel("Diffusion timestep (sampling proceeds left to right)")
        ax.set_ylabel("Block index (zero based)")
        ax.set_title(title)
        for i in removed:
            ax.axhline(i, color="red", linewidth=0.6, alpha=0.6)
        fig.colorbar(im, ax=ax)
    fig.savefig(output / "feature_change_heatmap.png", dpi=180)
    plt.close(fig)
    return removed, scores
