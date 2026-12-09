# Reproduce Group 6 verification on a CPU

Run commands from the repository root on your verification branch. This workflow
uses the existing RDF/OWL, SHACL, SPARQL and axis verifiers. It neither imports
the simulator nor installs the root training workspace. Existing Conda environments
and shell configuration are untouched. Python, uv, dependency caches and the
verification virtual environment are local to this repository and ignored by Git.

The verification package uses a normal local install instead of an editable
`.pth` link: Python skips hidden `.pth` files, and the synced folder re-applied
that flag during final review. Re-run the bootstrap after changing package source
under `packages/data_verification/src`. Changes to scripts need no reinstall.
This touches only the local verification environment. The 2026-12-07 review also
repaired its local interpreter link and removed regenerable bytecode caches after
import reads stalled.

## Environment

```sh
sh scripts/verification/bootstrap.sh
.tools/bin/uv --version
.venv-verification/bin/python --version
.venv-verification/bin/hf version
```

The bootstrap installs checksum-verified uv 0.13.13 for macOS ARM64, a separate
Python 3.11, and the exact packages in
`scripts/verification/requirements.lock`. The completed run used Python 3.11.18.
No activation is needed: every command below names the interpreter explicitly.
For convenience in the current terminal only, `export PATH="$PWD/.tools/bin:$PWD/.venv-verification/bin:$PATH"`
makes `uv` and `hf` available by their short names. Avoid root `uv sync` or
`make install-gen` for this CPU workflow because those install training dependencies.

## Pinned sources and downloads

Canonical V1 is `pai26-group6/toyblocks-v1`, revision
`2ff1b2828562881fa210df36388b948af655494b`.
Evaluation logs are `pai26-group6/toyblocks-eval-results`, revision
`65d6d4ec0a2f3aca422df6c0c5473988fc082dea`.
Repository source at the start of the run:
`cf954ffcd27affc4b3c61f7366628c01fff3fe0f` (merge of collection change
`6caa23fa6ccf1320a42079f92e3dc4a845ce7e7c`). The IsaacLab submodule is not
initialized and is not needed. `manifest.json` records the analysis checkout's
base commit, workflow hash and changed tracked paths. The branch commit containing
these files identifies the published verification work.

```sh
.venv-verification/bin/python scripts/verification/verify_dataset.py --download \
  --repo pai26-group6/toyblocks-v1 \
  --revision 2ff1b2828562881fa210df36388b948af655494b
```

Download defaults to `token=False`, even when a user is logged in. Only metadata
and `data/**/*.parquet` are selected: no camera videos or checkpoints. V1 needs
five files, totaling 26,379,336 bytes. `download_integrity.json` records the
initial download's SHA-256 checks against the pinned Hub tree/LFS hashes;
`manifest.json` fingerprints the analysis inputs. Re-running without `--download`
uses the local files and needs no network:

```sh
.venv-verification/bin/python scripts/verification/verify_dataset.py
```

The initial evaluation request returned HTTP 401 anonymously. The user completed
browser authorization, after which local Hugging Face credentials granted access.
For a fresh machine that requires authentication, run
`.venv-verification/bin/hf auth login` and follow its local browser flow or terminal
prompt. A token, if requested by the installed CLI, belongs only in the terminal;
use read permission and decline Git credential storage. Never put it in chat,
source, command arguments, environment dumps or reports.

To download evaluation text artifacts with the local credentials at the **pinned**
revision, and then compare them:

```sh
.venv-verification/bin/python - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'scripts/verification')
from verify_dataset import probe_evaluation
probe_evaluation(Path('reports/data_verification/v1'), authenticated=True,
                 revision='65d6d4ec0a2f3aca422df6c0c5473988fc082dea')
PY
.venv-verification/bin/python scripts/verification/compare_rollouts.py
.venv-verification/bin/python scripts/verification/propose_v2.py
.venv-verification/bin/python scripts/verification/inspect_training_metadata.py
```

The evaluation downloader selects small text/configuration/log files, never videos
or model weights. `evaluation_access.json` records the resolved revision and hashes.
The comparison checks evaluation-config SHA-256 against log headers, confirms
action horizons from `run.log`, and saves official and diagnostic results separately.

## Specs, subsets and official commands

Completed specs are in `specs/data_verification/`. Requirements are fixed before
checking either subset:

| Axis | Support and requirement | Justification |
|---|---|---|
| Position | Official per-object 6 cm × 6 cm rectangle, 3×3 cells, ≥3 episodes/cell | 2 cm cells resolve meaningful movement; nine marginal cells need at least 27 episodes per object, feasible with 74 training episodes. This is an occupancy screen, not a training-sufficiency guarantee. |
| Lighting | Intensity 2500–8000 and temperature 3000–6500 K, 3×3, ≥3/cell | About 8.2 expected episodes/cell for 74 balanced draws; coarse enough for this dataset. |
| References | Every object's official name and color phrase, ≥20 episodes/form | Allows sampling variation around 37/form while rejecting severely underrepresented forms. Colors must remain constant under the existing SHACL rules. |

Bounds and phrases are parsed from Python AST without importing simulator code.
Position offsets are added to each object's base position; they are not absolute
world bounds. Existing task/evaluation code and original spec templates are preserved.

The full dataset contains IDs 0–82. The user supplied the actual training split as
0–73, held-out 74–82. HF `meta/info.json` instead declares `train: 0:83`; this
workflow deliberately uses the supplied split, not the HF label. The published
`step-100000` training JSON at model repository revision
`50cd1c1016607a25822601a5c0cdcd4016cb627b` corroborates episodes 0–73 and
100,000 steps. Its dataset revision is unset, and rollout headers name a local
checkpoint without a weight hash; byte identity to published weights is unverified.
Only this JSON metadata was downloaded. The same specs
apply to both subsets, with no relaxed thresholds.

`make_subset` writes a marked, separate factor-only view under
`datasets/verification_views/toyblocks-v1-train`. It retains original episode IDs,
all selected frames, frame counts, task IDs and factors. It removes video/action/state
features from the view metadata and does not claim to create a usable training
dataset. The canonical downloaded files are unchanged. The first recorded frame
is the minimum `frame_index`, which must be zero. Recorder and rollout snapshots
may occur at different reset/settling stages. V1 recorded initial Z is about
0.39277 m, versus configured/logged spawn Z about 0.45 m; the reason requires
simulator validation. The coverage grids check XY only.

The driver executes these official CLI operations for full and training views:

```sh
.venv-verification/bin/python scripts/store.py ingest \
  --dataset datasets/pai26-group6/toyblocks-v1 \
  --stores reports/data_verification/v1/stores --name toyblocks-v1-full \
  --task Public-ToyBlocksCollection-v0
.venv-verification/bin/python scripts/store.py verify \
  --store reports/data_verification/v1/stores/toyblocks-v1-full \
  --spec specs/data_verification/object_pose.ttl \
         specs/data_verification/image_augmentation.ttl \
         specs/data_verification/object_property.ttl \
  --format text --json reports/data_verification/v1/full_verification.json
# Expected exit status: 1, because position coverage fails; this is a result.
.venv-verification/bin/python scripts/store.py query \
  --store reports/data_verification/v1/stores/toyblocks-v1-full \
  --query-file queries/uncovered_cells.rq --format csv
```

Replace dataset/name with the training view and `toyblocks-v1-train` for the
74-episode check. `*_verification.txt` captures CLI reports; `*_verification.json`
and `stores/*/{dataset,specs,findings}/*.ttl` keep full findings. Official heatmaps
are under `stores/*/figures/`; additional report figures are under `figures/`.

Rollouts are compared twice using `scripts/store.py compare --store ... --spec ...
--rollout-log ... --format text --json ...`. The first uses the official specs.
The second substitutes `object_pose_collection_reference.ttl`: the downloaded
diagnostic configuration's ±5 cm support with 3×3 cells and the same minimum 3.
This auxiliary reference is explicit and does not change the official requirements.
It avoids labeling training-like starts as unsupported solely because they are
outside the official rectangle. Cell widths differ (3⅓ cm versus 2 cm); verdicts
are grid dependent. Both screens are marginal per block, not proof of joint layout
coverage. Joint nearest-layout distances are reported separately, without an
arbitrary in/out cutoff. Aborted runs are excluded from finished-run rates and
retained separately. No runs or horizons are pooled for causal inference.

Two minimal fixes in `scripts/store.py` make the existing `--json` flag work with
RDF decimal bounds and comparison dictionaries keyed by `(i,j)`. Bounds remain
numeric; tuple keys become compact JSON-array strings such as `"[-1,2]"`.
Coverage logic is unchanged and regression-tested.

## Validation and later versions

```sh
MPLCONFIGDIR="$PWD/.cache/verification/matplotlib" MPLBACKEND=Agg \
  .venv-verification/bin/python -m pytest -q \
  tests/test_verification_workflow.py \
  tests/test_object_position_coverage.py \
  tests/test_image_augmentation_and_object_property.py \
  tests/test_rollout_comparison.py tests/test_figures.py tests/test_render.py
git diff --check
.venv-verification/bin/python scripts/verification/validate_outputs.py
```

Input checks reject duplicate or noncontiguous frame indices, missing frame zero,
nonfinite initial factors, missing/changing task IDs and inconsistent dataset totals.
Tests verify multi-shard shuffled frames, nonconsecutive subset IDs, preserved
original hashes/frame counts, safe view replacement, grid boundaries, evaluation
offset parsing, and the CLI JSON fix. Existing verification tests run without
training or simulation dependencies. Simulator tests requiring their environment
are outside this CPU run.

For later versions, provide an exact revision, new dataset destination and report
output. Supply an explicit JSON array only when actual policy training membership
is known; otherwise use full-dataset verification without inventing a split:

```sh
.venv-verification/bin/python scripts/verification/verify_dataset.py --download \
  --repo pai26-group6/toyblocks-v2 --revision EXACT_HUB_COMMIT \
  --dataset datasets/pai26-group6/toyblocks-v2 \
  --full-only --output reports/data_verification/NEW_VERSION
```

Add `--authenticated` only when that dataset requires locally saved credentials.
The common official specs remain unchanged across versions; inspect any revised
evaluation protocol before changing them. Evaluation comparison accepts
`--evaluation`, `--report`, `--store` and `--training-dataset` for later runs.
Record each new evaluation revision and keep official/diagnostic settings distinct.

The original `validate_outputs.py` validates historical V1 against the published
V1 workflow at commit `95e5c66216ee2e19b7f0586f62e4209c05288881`; later reusable
script changes do not invalidate or rewrite the historical V1 manifest. Running
the V1 workflow regenerates V1 reports, so use the V2 commands below for this audit.

## V2 wide-only audit

Canonical V2 is `pai26-group6/toyblocks-v2`, revision
`cd28ac1bab4948c3e8f6da11c0debd7835a9ff94`. Reuse `.venv-verification`;
no new packages, Conda changes or root-workspace installation are needed.
The V2 driver extends the existing factor extraction and official verifier with
streaming integrity checks, the declared broad grid and aggregate comparisons.
It preserves official specs and writes a separate wide spec under the V2 report.

```sh
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache/verification/matplotlib" MPLBACKEND=Agg \
  .venv-verification/bin/python scripts/verification/verify_v2.py --download
```

Only README, metadata and data Parquet are selected: seven files, 96,679,000 bytes,
including two data shards. Existing local HF auth can be used with
`--authenticated` if needed; the canonical dataset was publicly readable.
No videos, checkpoints or evaluation results are needed. Without `--download`,
the driver verifies local inputs against the saved `download_manifest.json`:

```sh
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache/verification/matplotlib" MPLBACKEND=Agg \
  .venv-verification/bin/python scripts/verification/verify_v2.py
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache/verification/matplotlib" MPLBACKEND=Agg \
  .venv-verification/bin/python -m pytest -q \
  tests/test_verification_workflow.py tests/test_v2_verification.py \
  tests/test_object_position_coverage.py tests/test_image_augmentation_and_object_property.py \
  tests/test_rollout_comparison.py tests/test_figures.py tests/test_render.py
PYTHONDONTWRITEBYTECODE=1 .venv-verification/bin/python scripts/verification/validate_v2.py
```

Outputs are in `reports/data_verification/v2/`; start with `README.md`,
`recommendations.md`, `v1_v2_summary.csv` and `figures/`. Source snapshot sizes and
SHA-256/LFS hashes are checked. Full-frame audit checks every numeric column,
width, dtype, parent/child null, nonfinite value, frame/task/global key, timestamp,
episode metadata range and duplicate numeric trajectory across shard boundaries.
Coverage uses one frame-zero factor row per episode, never frame-weighted counts.
Tests exercise corruption in noninitial frames, duplicate payloads across shards,
unknown splits, boundary inclusion, tie handling and the additional grid.
Raw RDF/verbose verifier files remain in ignored `.cache/verification/v2`;
only compact aggregate verification JSON is public. A coverage exit code 1 means
requirements were not met; any verifier execution error stops the driver.

The current V2 run is **full-dataset only**: HF `train: 0:420` and the card's
example holdout do not establish actual policy membership. After freezing actual
training IDs, pass `--training-ids PATH_TO_TRAIN_IDS.json` to add a separately
marked training-factor view and repeat the same screens. Supplying training IDs
does not invent validation membership; record that explicitly with the training
run. Keep ID files local until their disclosure is appropriate. The historical
V1 default of IDs0–73 applies only to the canonical V1 repository.

The report does not validate images, rotations, surfaces, physical feasibility or
policy quality. Object quaternions are absent, so no rotation plot is fabricated.
The documented ±45° yaw setting is uploader evidence, separate from recorded XYZ.
No GPU or simulation job is part of these commands. V1 results and the old
`v2_proposal` remain historical; that targeted 180+30 plan was not used for V2.

Generated environments, caches, source datasets, credential stores and verification
views are ignored. V2 figures are six compact PNGs; reports contain aggregate
values rather than raw episode factors. The V2 audit does not commit, push or
merge any changes.
