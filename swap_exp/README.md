# Removing vs. looping 2 blocks in DiT-XL/2

Training-free test of whether filling two removed block slots with a (damped) repeated
retained block recovers more quality than leaving them out. Slot rule:
`h <- h + alpha * (anchor_block(h, c) - h)`; alpha=0 is removal, alpha=1 is plain reuse.

This package is self-contained (vendored DiT in `third_party/DiT`, checkpoint in
`checkpoints/`). It does not use `team_pipeline/`, which currently has unresolved merge-conflict
markers in nine files.

## Hypotheses (recorded before any results were viewed)

- H1: best removal pairs are {19,20} and {16,17}.
- H2: damped looping (alpha ~0.3-0.7) beats removal at equal unique parameters; alpha=1 may do worse than removal
  because adaLN-Zero makes low-sensitivity blocks near-identity. A null result is a valid finding.
- H3: block 18 is a bad anchor.
- H4: single-block scores are roughly additive for the non-contiguous pair {17,20}.
- H5: feature change does not predict sensitivity; empirical LPIPS ranking is the better selection rule.

## Settings

DDIM, 25 steps (eta 0), CFG 4.0 (as in earlier runs), fp16 DiT, fp32 VAE decode, batches of 8 images.
These differ from the earlier 50-step ancestral fp32 runs, so `intact` and `rm_19_20` are regenerated and
earlier LPIPS numbers are not comparable. `settings.json` in the run folder is enforced on every later run.

## Workflow

Always run from the repo root with `.venv-mac/bin/python`; prefix long jobs with `caffeinate -i`
and use `python -u` to see progress in a log.

```sh
PY=.venv-mac/bin/python
$PY -m pytest tests_swap -q                    # CPU unit tests (tiny DiT)
$PY -m swap_exp.configs                        # write configs.json (tiers 1-3)
$PY -m swap_exp.generate sanity                # plan section 5 checks on the real model
$PY -m swap_exp.generate bench                 # s/image and stage-budget projection
# Stage A: 16 images for tiers 1-2 (intact is generated once at 192 and reused everywhere)
$PY -u -m swap_exp.generate run --run runs/main --n-images 192 --only intact
$PY -u -m swap_exp.generate run --run runs/main --n-images 16 --tier 2
$PY -m swap_exp.metrics --run runs/main        # per-image LPIPS/CLIP/latent metrics + summary.csv
# Stage B: top ~10 configs at 64 images; stage C: top 4-5 at 192 (same command, bigger --n-images)
$PY -u -m swap_exp.generate run --run runs/main --n-images 64 --only rm_19_20,rm_16_17,...
# Fitted alpha (teacher-forced), then run the new *_fit configs through the same pipeline
$PY -m swap_exp.fit_alpha --run runs/main --only-targets 19_20 --emit
# Extra alpha values around the winner
$PY -m swap_exp.configs --add-alpha 19_20 --anchor 21 --alphas 0.25 0.75
$PY -m swap_exp.report --run runs/main         # tables, figures, findings.md
```

Image sets are nested (first 16 items, first 64, all 192 of `evalset.json`), the runner skips any
chunk that already has `meta/<id>/chunk_NNN.json`, and metrics only score images not yet scored.
Stage A rule: drop configs with LPIPS above ~0.55 except controls (done by hand after reading `summary.csv`).

## What is reported

Unique parameters count each shared anchor once. FLOPs are measured with `FlopCounterMode` on one
block plus the non-block shell, then multiplied by block evaluations: removal lowers them, looping
does not. Latency is wall time per image in batches of 8 (DiT sampling + VAE decode) and is
dominated by thermal state on a laptop, so treat it as indicative.
Paired LPIPS differences below ~0.05 are not resolvable at n=64.

Not implemented (plan marks them optional): FID/KID, the adaLN-variant, 3-block windows, SiT.
