# Training-free compression of DiT-XL/2 by layer looping

CS5787 Deep Learning final project. We remove transformer blocks from the pretrained
class-conditional DiT-XL/2 (256×256 ImageNet, 28 blocks) without retraining, then
compare pruning, weight reuse, residual damping and exclusive self-attention (XSA).
Experiments measure preservation of the original model's outputs, distributional
quality, parameter count, checkpoint size and sampling latency.

## Choose an entry point

| Entry point | Use it for | Current sample settings |
| --- | --- | --- |
| [DiT_Layer_Looping_colab.ipynb](DiT_Layer_Looping_colab.ipynb) | Original/removal/loop/damped/XSA comparison; block ablations; combined pruning/damping pairings | 20 calibration, 20 validation, 300 test images per model |
| [DiT_Layer_Looping_Damped_colab.ipynb](DiT_Layer_Looping_Damped_colab.ipynb) | Five damped configurations, each removing two blocks and replaying two retained blocks | 20 calibration, 20 validation, 5,000 test images per model; defaults to test |
| [DiT_Layer_Looping_Pruned_colab.ipynb](DiT_Layer_Looping_Pruned_colab.ipynb) | Five prune-only configurations and an intact baseline | 20 calibration, 20 validation, 5,000 test images per model; separate validation and test generation cells |
| [DiT_Layer_Looping_GCP.ipynb](DiT_Layer_Looping_GCP.ipynb) | Earlier CLI/window-looping walkthrough and smoke tests | Inspect its protocol cells before running |
| `python -m team_pipeline.cli` | Scripted preparation, generation and evaluation | Checked-in `team_protocol.json`: 16 calibration, 16 validation, 64 test, 1,000 FID images across eight classes |

The three Colab notebooks use the ten Imagenette classes. Their sample counts are
set **before preparation**; the saved run's `protocol.json` is authoritative.
Choose one workflow rather than executing every notebook cell with “Run all”.
Several optional generation and analysis cells are enabled in the saved notebooks.
Saved notebook outputs are historical results, not evidence that a fresh run has completed.

## Setup

Run commands from the repository root. The local verification environment uses Python 3.12.
CUDA, Apple MPS and CPU are supported by the device selector (`DEVICE="auto"` prefers CUDA, then MPS, then CPU).
Full DiT experiments are substantial workloads; the CPU tests use tiny models.

```bash
git clone --recurse-submodules --branch main https://github.com/cl-xy/cs5787-deep-learning.git
cd cs5787-deep-learning
python3 -m venv .venv
source .venv/bin/activate

# Local macOS/Jupyter setup:
python -m pip install -r requirements-mac.txt
python -m jupyter lab
```

For an existing checkout, initialize the official DiT submodule with
`git submodule update --init --recursive`. On Colab/CUDA, keep the runtime's
CUDA-compatible PyTorch/torchvision pair and use the notebook setup cells for the
remaining dependencies. `requirements-local.txt` and
`requirements-local.lock.txt` describe a separate local environment; do not combine
all requirements files or install the local torch pins over a working CUDA runtime.
Install optional metric dependencies before preparing a run when possible, because
resuming generation checks the recorded environment.

Open local notebooks from this checkout and select its Python kernel. In Colab,
clone/upload the current checkout and make it the working directory before setup.
If using the main notebook's built-in clone cell, change `PROJECT_REF` from
`"milestone-check"` to `"main"` (or your intended commit). That cell only checks out
the ref when it creates a clone; it does not update an existing checkout.
The split Damped/Pruned notebooks import the local `team_pipeline` package directly.

Preparation and first use download the pinned DiT checkpoint and VAE. LPIPS/CLIP
also download metric weights. Imagenette FID additionally downloads about 1.45 GiB
of source images and builds a reusable real-image reference. Optional Google Drive
storage is controlled by `USE_GOOGLE_DRIVE`; keep enough space for generated PNGs,
FP32 tensors and, if enabled, several-GB model checkpoints.

## Main comparison notebook

In [DiT_Layer_Looping_colab.ipynb](DiT_Layer_Looping_colab.ipynb):

1. Run sections **1–3** for setup, imports/protocol and CPU checks. Set sample counts
   in section 2 before creating a run.
2. In **4**, choose `DEVICE`, `MEMBER`, `RESUME_RUN` and `KEEP_CHECKPOINTS`.
   Leave `RESUME_RUN=None` for a fresh run. **5** prepares and records the inputs.
3. Run **6** to freeze removed blocks: `[4, 7]` by default, zero-based.
   `CALIBRATE_BLOCKS=True` instead selects blocks using calibration feature changes.
4. Run **7A–7E** for the five methods below. These cells explicitly use **test**,
   currently 300 images per method. For a validation pilot, change the split passed
   to generation and evaluation consistently; lowering validation counts alone
   does not change these test cells.
5. Run the **metric settings and evaluation cells in 8** after generation.
   CLIP is enabled; FID and TPIPS are disabled by default.
6. **9** is an optional custom method. **10** optionally resumes the same test
   comparison (`RUN_HELD_OUT_TEST=True`); it does not create a second test split.
7. **11** archives the run. **12A–12F** read completed artifacts and export tables
   and figures. Set `REPORT_RUN_ROOT` and `REPORT_SPLIT` explicitly to choose a run.

| Method | Saved name | Behavior at removed slots |
| --- | --- | --- |
| Original | `original` | Intact baseline |
| Removal | `member1_removal` | Skip the block |
| Looping | `member2_loop` | Reuse the nearest preceding retained block |
| Damped looping | `member3_damped` | Reuse with `h + (B(h,c) - h) / k`; the first extra call uses 1/2 |
| XSA reuse | `member4_xsa_reuse` | Reuse with each attention head's self-value direction projected out |

Reused weights are stored once. Looping reduces unique parameters but still runs
28 block evaluations per forward pass; it does not guarantee lower latency.
The notebook uses inverse-call-count damping; the CLI's `damped` method defaults
to fixed `--alpha 0.5`.

**Additional saved-run metrics:** section **12G** computes cached LPIPS/preliminary
FID for supplied saved-run/reference paths. **12H** requires a complete
**5,000-image-per-strategy** run and a prepared reference, supplied via
`FULL_TEST_RUN_ROOT` and `FULL_TEST_REFERENCE_DIR`. It cannot evaluate a fresh
300-image default run. These two sections execute metric models; unlike 12A–12F,
they are not just plotting. Their saved default paths may not exist on your machine.

## Block ablations and Top-R removal

Main-notebook **13** runs an intact baseline and individual block removals;
**13.1** removes prefixes of a frozen single-block ranking. Run sections 1–5 first.
The saved cells set `RUN_BLOCK_SWEEP`, `RUN_REMOVAL_RULES` and `RUN_TOP_R` to **True**:
set them to `False` or skip these cells unless you intend to run the studies.

The notebook explicitly uses **validation** for the sweep and Top-R, and **test**
for removal rules. The CLI defaults to **test** instead. Use an explicit split to
avoid mixing studies:

```bash
# RUN must already be prepared with the desired protocol (see CLI example below).
python -m team_pipeline.ablation sweep --output "$RUN" --split validation
python -m team_pipeline.ablation rules --output "$RUN" --split test
python -m team_pipeline.ablation report --output "$RUN" --split validation
python -m team_pipeline.ablation topk --output "$RUN" --split validation --counts 1 2 4 8 12 16 20 24 28
```

- `sweep` removes each of the 28 blocks independently and profiles the intact
  model on calibration samples.
- `rules` compares minimum-feature-change removal, removal immediately before/after
  the largest eligible feature change, and one center block from each depth third
  (blocks 4, 14 and 23). Each variant removes one block; choices use calibration data.
- `topk` requires a completed sweep on the **same split**. It removes the
  **lowest-LPIPS blocks first**, breaking ties by block index. Omit `--counts` for
  every R from 1 through 28. Ranking is frozen, not recomputed after each removal.
- `report` redraws the sweep figures. Its CLI still validates the prepared run;
  direct reporting helpers live in `team_pipeline/ablation_report.py`.

These studies compute paired LPIPS and both CLIP cosines, with outputs under
`ablations/{sweep,rules,topk}/<split>/` and calibration under `ablations/profile/`.
Top-R exports `ranking.json`, metric curves and adjacent LPIPS slopes. Ranking and
evaluation use the same selected split, so these curves are exploratory rather
than independent held-out estimates. Checkpoints are off by default; use
`--keep-checkpoints` or the notebook's `KEEP_CHECKPOINTS` to retain them.

## Pairing experiments

**Combined comparison:** main-notebook **14** runs five removal/replay designs,
each prune-only and damped, plus an intact baseline (11 models). Run **1–5**, the
**metric settings cell in 8**, then **14A–14D**. Skip the earlier method-generation
and evaluation cells. `PAIRING_SPLIT="validation"` initially uses 20 images/model.
Changing it to `"test"` uses the prepared protocol: **300**, not 5,000, with this
notebook's current defaults. Set `FINAL_IMAGES_PER_CLASS=500` before preparing a
new run if 5,000 images/model are intended. Pairing diagnostics run additional
inference; evaluation computes LPIPS and Imagenette FID independently of the main
comparison's `ENABLE_FID` toggle.

**Damped-only study:** use `DiT_Layer_Looping_Damped_colab.ipynb`, sections 1–6,
then 7B–7E. Choose `PAIRING_SPLIT` in section 4; it defaults to **test (5,000/model)**.
7B runs the baseline and four configurations; 7B2 adds the fifth, low-feature-change
removal/high-feature-change replay configuration when `RUN_LOW_HIGH_CASE=True`
(the saved default). Every configuration removes two blocks and replays two blocks
with half residual updates. Section 9 reads the saved report. The separate optional
denoising analysis uses `ANALYSIS_STEPS=10`, not the generation protocol's 50 steps.

**Pruned-only study:** use `DiT_Layer_Looping_Pruned_colab.ipynb`, sections 1–6,
then 7A–7D. 7B starts with **validation (20/model)**; the separate **7B2 cell switches
to test (5,000/model)** and generates test diagnostics. Skip 7B2 to stay on validation.
Subsequent diagnostics/evaluation use the current value of `PAIRING_SPLIT`.

Each pairing run writes to `pairing_experiments/` inside its own run directory and
has its own original baseline. Complete generation and diagnostics before evaluation,
which may install optional metric packages. The current Damped notebook uses a
two-anchor design; the Pruned notebook uses a different, one-anchor feature design.
Do not reuse their `design.json` files interchangeably or assume that the Pruned
notebook's optional cross-team comparison accepts these two current designs.
That comparison validates matching designs and selections.

## Command-line workflow

The CLI uses the checked-in eight-class [team_protocol.json](team_protocol.json)
unless `prepare --protocol <file>` is supplied. This differs from the notebooks'
ten-class Imagenette protocol. The example below prepares a fresh CLI run and
compares original/XSA on validation:

```bash
source .venv/bin/activate
RUN="team_runs/cli_pilot_$(date +%Y%m%dT%H%M%S)"
python -m team_pipeline.cli prepare --output "$RUN" --protocol team_protocol.json
python -m team_pipeline.cli select --output "$RUN" --removed 4 7
python -m team_pipeline.cli run --output "$RUN" --split validation --method original --name original
python -m team_pipeline.cli run --output "$RUN" --split validation --method xsa_reuse --name member4_xsa_reuse
python -m team_pipeline.cli evaluate --output "$RUN" --split validation --names original member4_xsa_reuse
python -m team_pipeline.cli extended --output "$RUN" --split validation --names original member4_xsa_reuse
```

`evaluate` computes paired LPIPS; `extended` adds both CLIP cosines by default,
with FID enabled only when a real-image reference directory is supplied. Baseline
and variants must use matching pairs. If using `--limit`/`--stride`, apply the same
values to each model and use a fresh run for a different subset. `run`, `evaluate`
and `extended` default to **test**, so specify `--split` deliberately.

For window-looping screening and frozen configuration evaluation:

```bash
python -m loop_compression.sensitivity windows --output "$RUN"
python -m loop_compression.drive validate --output "$RUN"
python -m loop_compression.drive freeze --output "$RUN"
python -m loop_compression.final test --output "$RUN"
```

Despite the `validate` command name, this driver currently selects on **test**
pairs; its final test result is not independent of that selection. See each
module's `--help` for arguments and [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md) for further
CLI examples; check explicit split/protocol settings when using older examples.

## Sampling, metrics and saved runs

The generation pipeline calls the official DiT **ancestral `p_sample_loop`** with
**50 steps** respaced from 1,000 diffusion timesteps, a linear noise schedule,
learned variance and **CFG scale 4.0**. It uses FP32, disables TF32, and resets both
initial latent noise and ancestral noise for each matched label/seed across methods.
Pinned model/source identifiers and the actual settings are recorded in each run.

LPIPS (AlexNet) measures deviation from matched original images. CLIP ViT-B/32
image–text and image–image scores are raw cosines, not percentages. Imagenette
FID compares generated images with 5,000 real training-split images (500/class),
prepared at 256×256; this is not full-ImageNet FID-50K. Small validation FID samples
are exploratory. Report the actual generated/reference counts and use validation
for tuning when an independent held-out test estimate is needed.

Runs normally live under `team_runs/<member>_<timestamp>/` (or `OUTPUT_BASE`):

- `protocol.json`, `config.json`, `environment.json`, `pip-freeze.txt` and
  `code_sources.json` record the prepared inputs and source snapshot.
- `profile/` holds the main comparison's frozen selection/calibration artifacts.
- `<split>/<method>/` holds manifests, samples, PNGs and FP32 tensors; evaluated
  splits contain `results.csv`, paired measurements and optional extended metrics.
- `report/<split>/` holds PNG/PDF figures, summary tables and report provenance.
- `ablations/` and `pairing_experiments/` keep independent studies separate.

Set `RESUME_RUN` to a prepared run before rerunning notebook configuration. Resume
checks code fingerprints, protocol, checkpoint, DiT source and environment.
After changing fingerprinted code, restart the kernel and prepare a **new run**;
do not edit saved hashes to bypass checks. Helpers skip complete matching variants
where supported; partial variant folders generally need to be moved aside before
retrying. The low-level CLI runner does not overwrite existing variant folders.
[resume_saved_method.py](resume_saved_method.py) provides the specialized saved-method
resume helper used by the main notebook's optional XSA resume cell.

For old results, use main-notebook **12A–12F** after setup/imports and explicitly
choose the saved run and split. Those reporting helpers read artifacts without
requiring the old generation environment or rerunning inference.

## Code, tests and reports

| Path | Purpose |
| --- | --- |
| [team_pipeline/](team_pipeline/) | Protocol, sampling, evaluation, reports, ablation and pairing runners |
| [xsa_method/](xsa_method/) | XSA attention, schedules, checkpoints and notebook method binding |
| [loop_compression/](loop_compression/) | Window-looping schedules, sensitivity screening and benchmarks |
| [denoising_analysis.py](denoising_analysis.py) | Optional trajectory/feature analysis |
| `third_party/DiT` | Official DiT source submodule at the protocol's pinned commit |
| [report/interim_report.pdf](report/interim_report.pdf) | Interim report |
| [reports/milestone/](reports/milestone/) | Milestone report source, figures and build instructions |

Run the project CPU suite from the root in the selected environment:

```bash
DIT_TEST_REPO="$PWD/third_party/DiT" python -m pytest --import-mode=importlib -q tests_xsa tests_team tests_loop
```

`--import-mode=importlib` avoids duplicate test-module names across directories.
The split notebooks run a smaller shared-pipeline/XSA subset in section 3.
The last full check after integrating the ablation branch reported **245 passed,
3 failed**: the saved-output check in `tests_xsa/test_notebook.py`, and two historical
report tests in `tests_team/test_report_helpers.py` whose validation fixtures call a
loader that now defaults to test. The saved outputs and those tests were retained;
this is a known non-green baseline, not a claim that a fresh test run will pass.
