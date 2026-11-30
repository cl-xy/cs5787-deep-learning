"""Tables, figures and decision-rule verdicts from metrics (no generation).

    python -m swap_exp.report --run runs/main

Writes runs/main/report/: main_table.{csv,md}, vs_removal.csv, alpha_curves.png,
anchor_comparison.csv/.png, selection_check.csv/.png, additivity.csv, delta_vs_sensitivity.png,
qualitative_grid.png and findings.md. Every comparison between two configs uses only the
images both have (paired), so stage A/B/C mixtures never leak into a comparison.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import configs as cfgmod, evalset  # noqa: E402
from .metrics import bootstrap_ci, load_png, paired_diff  # noqa: E402

MARGIN = 0.05  # plan section 9: clear margin in paired LPIPS
SENSITIVITY = Path("team_runs/main/profile/sensitivity/block_sensitivity.csv")


class Data:
    def __init__(self, run, configs):
        self.run, self.configs = Path(run), {c["id"]: c for c in configs}
        self.frames = {}
        for cid in self.configs:
            p = self.run / "metrics" / f"{cid}.csv"
            if p.exists():
                self.frames[cid] = pd.read_csv(p).set_index("idx")

    def has(self, *ids):
        return all(i in self.frames for i in ids)

    def aligned(self, ids, metric="lpips"):
        ids = [i for i in ids if i in self.frames]
        if not ids:
            return pd.DataFrame()
        common = sorted(set.intersection(*(set(self.frames[i].index) for i in ids)))
        return pd.DataFrame({i: self.frames[i].loc[common, metric] for i in ids})

    def stat(self, ids, metric="lpips"):
        """{id: (mean, lo, hi, n)} over the images shared by all ``ids``."""
        df = self.aligned(ids, metric)
        return {i: (df[i].mean(), *bootstrap_ci(df[i]), len(df)) for i in df.columns}


def fmt(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def verdict(rm, lp):
    """Plan section 9 decision rule for loop (lp) vs removal (rm): arrays aligned per image."""
    diff, dlo, dhi = paired_diff(rm, lp)  # positive = looping is closer to intact
    rlo, rhi = bootstrap_ci(rm)
    llo, lhi = bootstrap_ci(lp)
    if diff > MARGIN and lhi < rlo:
        v = "looping wins"
    elif -diff > MARGIN and rhi < llo:
        v = "removal wins"
    else:
        v = "tie (inside CIs or margin)"
    return diff, dlo, dhi, v


def vs_removal_table(data):
    rows = []
    for cid, c in data.configs.items():
        base = c["removal_of"]
        if not c["anchors"] or not data.has(cid, base):
            continue
        df = data.aligned([base, cid])
        diff, lo, hi, v = verdict(df[base].values, df[cid].values)
        rows.append(dict(config=cid, removal=base, n=len(df), lpips_removal=df[base].mean(),
                         lpips_loop=df[cid].mean(), removal_minus_loop=diff, ci_lo=lo, ci_hi=hi, verdict=v))
    return pd.DataFrame(rows)


def main_table(summary, out):
    cols = ["config", "removed", "anchor", "alpha", "n", "unique_params_M", "gflops_per_image",
            "latency_s_per_img", "lpips", "clip_ii", "clip_it"]
    t = summary.copy()
    t["LPIPS [95% CI]"] = [fmt(r.lpips, r.lpips_lo, r.lpips_hi) if "lpips" in r and pd.notna(r.lpips) else ""
                           for r in t.itertuples()]
    t["CLIP img-img [95% CI]"] = [fmt(r.clip_ii, r.clip_ii_lo, r.clip_ii_hi) for r in t.itertuples()]
    t["removed"] = t["removed"].map(lambda v: ",".join(map(str, v)) if isinstance(v, list) else v)
    show = t[["config", "removed", "anchor", "alpha", "n", "unique_params_M", "gflops_per_image",
              "LPIPS [95% CI]", "CLIP img-img [95% CI]", "clip_it", "latency_s_per_img"]].round(3)
    show.to_csv(out / "main_table.csv", index=False)
    (out / "main_table.md").write_text(show.to_markdown(index=False) if _has_tabulate() else show.to_string(index=False))


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def alpha_curves(data, out):
    targets = [t for t in ("19_20", "16_17", "20_21", "17_20", "17_18")
               if f"rm_{t}" in data.frames]
    if not targets:
        return
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.6), squeeze=False)
    for ax, target in zip(axes[0], targets):
        loops = [c for c in data.configs.values() if c["target"] == target and c["anchors"] and c["id"] in data.frames
                 and len(set(c["alphas"].values())) == 1 and c["group"] != "fitted"]
        by_anchor = {}
        for c in loops:
            by_anchor.setdefault(tuple(sorted(set(c["anchors"].values()))), []).append(c)
        base = None
        for anchor, cs in sorted(by_anchor.items()):
            # align images per anchor line, so a 16-image config cannot shrink the others
            stats = data.stat([f"rm_{target}"] + [c["id"] for c in cs])
            line_base = stats[f"rm_{target}"]
            base = base or line_base
            pts = sorted([(0.0, *line_base[:3])] + [(float(next(iter(c["alphas"].values()))), *stats[c["id"]][:3]) for c in cs])
            x, m, lo, hi = map(np.array, zip(*pts))
            ax.errorbar(x, m, yerr=[m - lo, hi - m], marker="o", capsize=3,
                        label=f"anchor {'/'.join(map(str, anchor))} (n={line_base[3]})")
        ax.axhline(base[0], color="gray", ls=":", lw=1)
        ax.set(title=f"{{{target.replace('_', ',')}}}  (n={base[3]})", xlabel="alpha (0 = removal)", ylabel="LPIPS vs intact")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "alpha_curves.png", dpi=150)
    plt.close(fig)


def anchor_comparison(data, out):
    rows = []
    better = {"19_20": 21, "16_17": 15, "20_21": 19}
    for target, good in better.items():
        for alpha in (1.0, 0.5):
            a = f"loop_{target}_a{good}_alpha{alpha:g}"
            other = 22 if target == "20_21" else 18
            b = f"loop_{target}_a{other}_alpha{alpha:g}"
            if data.has(a, b, f"rm_{target}"):
                df = data.aligned([f"rm_{target}", a, b])
                diff, lo, hi = paired_diff(df[b], df[a])
                rows.append(dict(target=target, alpha=alpha, n=len(df), anchor_good=good, lpips_good=df[a].mean(),
                                 anchor_other=other, lpips_other=df[b].mean(), other_minus_good=diff,
                                 ci_lo=lo, ci_hi=hi, lpips_removal=df[f"rm_{target}"].mean()))
    t = pd.DataFrame(rows)
    t.to_csv(out / "anchor_comparison.csv", index=False)
    if len(t):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        labels = [f"{{{r.target.replace('_', ',')}}} a={r.alpha:g}" for r in t.itertuples()]
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.lpips_good, 0.4, label="planned anchor")
        ax.bar(x + 0.2, t.lpips_other, 0.4, label="second anchor")
        ax.scatter(x, t.lpips_removal, color="k", marker="_", s=300, label="removal")
        ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("LPIPS vs intact")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "anchor_comparison.png", dpi=150)
        plt.close(fig)
    return t


def selection_check(data, out):
    chosen = ["rm_19_20", "rm_16_17", "rm_20_21", "rm_17_20"]
    randoms = [c for c in data.configs if c.startswith("rm_rand")]
    ids = [i for i in chosen + randoms + ["rm_13_14", "rm_2_3"] if i in data.frames]
    if len(ids) < 2:
        return pd.DataFrame()
    stats = data.stat(ids)
    rows = [dict(config=i, lpips=s[0], lo=s[1], hi=s[2], n=s[3], note=data.configs[i].get("note", "")) for i, s in stats.items()]
    t = pd.DataFrame(rows)
    t.to_csv(out / "selection_check.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(t.config, t.lpips, yerr=[t.lpips - t.lo, t.hi - t.lpips], capsize=3,
           color=["tab:green" if c in chosen else "tab:gray" for c in t.config])
    ax.set_ylabel("LPIPS vs intact")
    ax.tick_params(axis="x", rotation=40, labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "selection_check.png", dpi=150)
    plt.close(fig)
    return t


def additivity(data, out):
    need = ["rm_17_20", "rm_17", "rm_20"]
    if not data.has(*need):
        return pd.DataFrame()
    windows = [i for i in ("rm_16_17", "rm_19_20", "rm_20_21") if i in data.frames]
    df = data.aligned(need + windows)
    rows = [dict(item="rm_17_20 (measured)", lpips=df["rm_17_20"].mean()),
            dict(item="rm_17 + rm_20 (sum of single blocks)", lpips=df["rm_17"].mean() + df["rm_20"].mean()),
            dict(item="max(rm_17, rm_20)", lpips=max(df["rm_17"].mean(), df["rm_20"].mean()))]
    rows += [dict(item=f"{w} (contiguous window)", lpips=df[w].mean()) for w in windows]
    rows += [dict(item="rm_17 (single)", lpips=df["rm_17"].mean()), dict(item="rm_20 (single)", lpips=df["rm_20"].mean())]
    t = pd.DataFrame(rows)
    t["n"] = len(df)
    t.to_csv(out / "additivity.csv", index=False)
    return t


def delta_scatter(sens_path, out, pair_blocks=(16, 17, 19, 20)):
    from scipy.stats import spearmanr
    if not Path(sens_path).exists():
        return None
    df = pd.read_csv(sens_path).dropna(subset=["cosine_bi", "removal_eps_err"])
    rho, p = spearmanr(df["cosine_bi"], df["removal_eps_err"])
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.scatter(df["cosine_bi"], df["removal_eps_err"], s=14)
    for r in df.itertuples():
        if r.block in pair_blocks:
            ax.annotate(str(int(r.block)), (r.cosine_bi, r.removal_eps_err), fontsize=8, color="tab:red")
    ax.set(xlabel="feature change (cosine_bi)", ylabel="single-block removal eps error",
           title=f"Spearman rho = {rho:.2f} (p = {p:.2f})")
    fig.tight_layout()
    fig.savefig(out / "delta_vs_sensitivity.png", dpi=150)
    plt.close(fig)
    return rho, p


def qualitative_grid(data, summary, out, rows_idx=(0, 1, 2, 3, 4, 5)):
    s = summary.set_index("config")
    rm = [i for i in ("rm_19_20", "rm_16_17", "rm_20_21", "rm_17_20") if i in s.index]
    lp = [i for i in s.index if data.configs[i]["anchors"] and data.configs[i]["group"] == "target"]
    cols = ["intact"]
    if rm:
        cols.append(min(rm, key=lambda i: s.loc[i, "lpips"]))
    if lp:
        cols.append(min(lp, key=lambda i: s.loc[i, "lpips"]))
    cols += [i for i in ("rm_rand1", "rm_2_3") if i in s.index]
    items = evalset.load()
    fig, axes = plt.subplots(len(rows_idx), len(cols), figsize=(2 * len(cols), 2 * len(rows_idx)), squeeze=False)
    for r, idx in enumerate(rows_idx):
        for k, cid in enumerate(cols):
            path = data.run / "images" / cid / f"{idx:04d}.png"
            ax = axes[r][k]
            ax.axis("off")
            if path.exists():
                ax.imshow(load_png(path).permute(1, 2, 0).numpy())
            if r == 0:
                ax.set_title(cid, fontsize=7)
            if k == 0:
                ax.text(-0.05, 0.5, f"{items[idx]['class_name']}\nseed {items[idx]['seed']}", transform=ax.transAxes,
                        ha="right", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "qualitative_grid.png", dpi=130)
    plt.close(fig)
    return cols


def findings(data, vs, anchors, selection, add, rho, out):
    lines = ["# Findings (auto-generated; read with the tables)\n",
             f"Decision rule: looping wins if removal-minus-loop LPIPS > {MARGIN} and the 95% CIs do not overlap.\n"]
    if len(vs):
        lines.append("## Looping vs removal (same pair, same unique parameters)\n")
        for r in vs.itertuples():
            lines.append(f"- {r.config}: removal {r.lpips_removal:.3f}, loop {r.lpips_loop:.3f}, "
                         f"diff {r.removal_minus_loop:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], n={r.n} -> {r.verdict}")
        wins = (vs.verdict == "looping wins").sum()
        lines.append(f"\n{wins} of {len(vs)} loop configs beat their removal baseline by the decision rule."
                     + ("" if wins else " No evidence that looping helps over removal at this compression level."))
    if len(selection):
        lines.append("\n## Selection check (removal LPIPS, shared images)\n")
        lines += [f"- {r.config}: {r.lpips:.3f} [{r.lo:.3f}, {r.hi:.3f}] n={r.n} {r.note}" for r in selection.itertuples()]
    if len(add):
        lines.append("\n## Additivity (H4)\n")
        lines += [f"- {r.item}: {r.lpips:.3f}" for r in add.itertuples()]
    if rho:
        lines.append(f"\n## H5\nSpearman(feature change, single-block removal error) = {rho[0]:.2f} (p={rho[1]:.2f}).")
    lines.append("\nFLOPs: removal reduces them; looping keeps all 28 block evaluations (see main_table gflops_per_image)."
                 "\nResolution: do not claim LPIPS gaps below about 0.05 at n=64.")
    (out / "findings.md").write_text("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run", default="runs/main")
    p.add_argument("--configs", default=str(cfgmod.PATH))
    p.add_argument("--sensitivity", default=str(SENSITIVITY))
    args = p.parse_args(argv)
    run = Path(args.run)
    summary_path = run / "summary.csv"
    if not summary_path.exists():
        raise SystemExit("run `python -m swap_exp.metrics` first")
    summary = pd.read_csv(summary_path)
    data = Data(run, cfgmod.load(args.configs))
    out = run / "report"
    out.mkdir(exist_ok=True)
    main_table(summary, out)
    vs = vs_removal_table(data)
    vs.to_csv(out / "vs_removal.csv", index=False)
    alpha_curves(data, out)
    anchors = anchor_comparison(data, out)
    selection = selection_check(data, out)
    add = additivity(data, out)
    rho = delta_scatter(args.sensitivity, out)
    qualitative_grid(data, summary, out)
    findings(data, vs, anchors, selection, add, rho, out)
    print(f"report written to {out}")
    print((out / "findings.md").read_text())


if __name__ == "__main__":
    main()
