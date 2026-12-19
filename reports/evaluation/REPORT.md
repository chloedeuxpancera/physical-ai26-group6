# Evaluation report (draft)

Draft of the evaluation section of the group 6 course report (Toy Blocks Collection). It summarises every
evaluation run in `reports/evaluation/`. Per-run tables and folders are in [`README.md`](README.md). Notes for
editing this draft, including what each claim rests on, are in [`REPORT_NOTES_zh.md`](REPORT_NOTES_zh.md).

## 1. Evaluation protocol

| Item | Value |
|---|---|
| Task | Put the green, blue and red blocks (bridge, cylinder, triangle) into the storage box |
| Success | All three blocks inside the storage box within 60 s of simulation time (official success check) |
| Public eval | `eval/toy_blocks_collection_eval.py`, unmodified: each block ±3 cm around its official position, no rotation; lighting intensity 2500–8000, colour temperature 3000–6500 K; storage box fixed at (3.0, 0.8) |
| Instructions | Name form ("pick up the bridge, the cylinder and the triangle…") or colour form ("…the green object, the blue object and the red object…"), about half each (24 / 26 of 50) |
| Code | Course repository after the TA fix of 2026-12-14: joint damping 10 everywhere, per-episode seeding, re-render after reset |
| Rollout | `scripts/rollout.py`, unchanged; `--seed=42 --num_envs=1 --headless --enable_cameras --device=cuda --policy_action_horizon=20` |
| Machine | RTX 4090, Windows 10, Isaac Sim 5.1, Isaac Lab 0.54.3, LeRobot 0.4.4 |
| Episodes | 50 (public eval), 20 per generalization condition, 10 per horizon setting |

The leaderboard uses the same position and lighting ranges as the public eval but name-form instructions only.

**Paired evaluation.** After the TA fix, block positions, lighting and the instruction of an episode are derived
from the seed and the episode index only. Every model therefore sees exactly the same layouts in the same order,
which we checked episode by episode for every comparison. Differences between models come from the policies, not
from the sampled scenes.

## 2. Policies

| Model | Training data | Steps | Notes |
|---|---|---|---|
| act_v2_base | v2 | 300k | ACT baseline |
| act_v2_gw | v2 | 300k | grasp-weighted loss (higher weight on samples around the grasp) |
| act_v2_aug | v2 | 300k | image augmentation |
| act_v3_only | v3 | 300k | from scratch |
| act_v3_ft | v3 | 100k | act_v2_base fine-tuned on v3 |
| act_v23 | v2 + v3 | 400k | from scratch |

All ACT models predict 100 actions per call (`chunk_size=100`).

- **v2 data** (`toyblocks-v2`): 420 scripted demonstrations, of which 402 were used for training. Block positions
  cover x 3.20–3.55, y 0.68–1.00 with yaw ±45° and centres at least 8 cm apart. The public eval boxes are a small
  part of this area.
- **v3 data** (`toyblocks-v3-revised`): 326 demonstrations, of which 312 were used for training. Same area and yaw
  range as v2, but blocks may be much closer (footprints ≥ 1 cm apart, closest centres 3.6 cm). The data was also
  recorded with DART noise: the robot executes noisy actions while the dataset stores the clean ones, so the policy
  sees off-course states and the corrections back.
- Both datasets come from the same state machine. It always picks green → blue → red, never retries a grasp, and
  failed attempts are discarded.

## 3. Results

### 3.1 Public evaluation (50 episodes, horizon 20)

| Model | Success | Failed episodes | Name form (24) | Colour form (26) |
|---|---|---|---|---|
| act_v3_only | **50/50** | — | 24/24 | 26/26 |
| act_v23 | **50/50** | — | 24/24 | 26/26 |
| act_v2_base | 49/50 | 39 | 24/24 | 25/26 |
| act_v2_gw | 47/50 | 1, 16, 32 | 23/24 | 24/26 |
| act_v3_ft | 46/50 | 26, 27, 35, 42 | 24/24 | 22/26 |
| act_v2_aug | 42/50 | 7, 14, 25, 29, 31, 32, 39, 46 | 21/24 | 21/26 |

Three models reach 49–50/50, which is within run-to-run variation (Section 3.4), so the public eval cannot rank
them. Image augmentation clearly hurts (42/50). Excluding act_v2_aug, 7 of the 8 failures had colour-form
instructions. The generalization runs show no such gap (name 86%, colour 86% over A, B and C), so we do not
claim a real instruction effect.

### 3.2 Action execution horizon (public eval, episodes 0–9)

The horizon is the number of predicted actions executed before the policy is called again. At 60 Hz, horizon 20
re-plans every 0.33 s and horizon 100 every 1.67 s. TE (temporal ensembling) predicts at every step and averages
the overlapping chunks (`n_action_steps=1`, `temporal_ensemble_coeff=0.01`; inference only, no retraining).

| Horizon | act_v2_base | act_v2_gw |
|---|---|---|
| 100 (checkpoint default) | 0/10 | 0/10 |
| 50 | 10/10 | 10/10 |
| 30 | 10/10 | 10/10 |
| 20 | 10/10 | 9/10 |
| 10 | 9/10 | 9/10 |
| 5 | 5/10 | 9/10 |
| TE | 9/10 | 10/10 |

Executing the whole 100-step chunk open-loop fails every episode, because the arm cannot correct a misaligned
grasp. Horizons 20–50 work. Very short horizons hurt act_v2_base (5/10 at horizon 5), likely because consecutive
chunks disagree and the motion switches between plans. act_v2_gw is more robust there (9/10). That fits the
grasp-weighted loss making predictions around the grasp more consistent, but 10 episodes cannot confirm it.
Temporal ensembling gives no gain over a fixed horizon of 20–50. All other runs, and the leaderboard checkpoints,
use horizon 20.

### 3.3 Generalization (20 episodes per condition, horizon 20)

Each condition is a copy of the public eval file in which only the block placement or only the lighting changes.
Blocks are not rotated, so each condition changes one factor.

| Condition | What changes |
|---|---|
| A: wider positions | each block anywhere in x 3.20–3.55, y 0.68–1.00 (the training area of v2 and v3); centres ≥ 8 cm |
| A′: even wider | x 3.12–3.63, y 0.58–1.08; at least one block outside the training area in every episode; all within ~0.76 m of the robot base |
| B: close layouts | all blocks in a 13 cm square; centres ≥ 5.5 cm (median closest pair 6.3 cm, vs 10.7 cm in the public eval) |
| C-dim | intensity 1500–2500, colour temperature 2500–3000 K |
| C-bright | intensity 8000–11000, colour temperature 6500–8000 K |

| Condition | act_v3_only | act_v2_base | act_v3_ft | act_v2_gw | act_v23 |
|---|---|---|---|---|---|
| A | 17 (rerun 18) | 16 | 16 | 15 | 12 (rerun 13) |
| A′ | 0 | 0 | 0 | 0 | 0 |
| B | 19 (rerun 18) | 19 | 17 | 16 | 17 |
| C-dim | 16 (rerun 18) | 17 | 15 | 17 | 19 |
| C-bright | 20 | 20 | 19 | 18 | 19 |
| **A + B + C (80)** | **72** (rerun 74) | **72** | 67 | 66 | 67 (rerun 68) |

In addition, act_v2_base scored **32/50** with the A positions plus ±45° yaw (`eval/diag_wide_eval.py`). That
condition is the full v2 training distribution.

Findings:

1. **Spreading the blocks over the training area costs 12–40 percentage points**, although every position in A
   lies inside the training data of every model. Adding the yaw range of the training data costs more still
   (act_v2_base: 49/50 public, 16/20 A, 32/50 A with yaw). The public eval boxes are therefore a much easier
   subset than the training distribution. One possible reason is that failed demonstrations were discarded, which
   leaves hard layouts under-represented (during v2 recording the state machine succeeded on about 68% of the wide-area attempts).
2. **The v3 data does not clearly help on A or B.** act_v2_base, trained on v2 only, is within run-to-run
   variation of act_v3_only on both. B is closer than any v2 demonstration (v2 centres ≥ 8 cm), yet act_v2_base
   scores 19/20. The v3 models were not tested with rotation.
3. **No model grasps a block outside the training area (A′: 0/100).** The policy places the in-range blocks but
   never grasps the out-of-range one, even when it is only 3 cm beyond the area, and then stays stuck on it. It
   does not skip to the next block, probably because every demonstration and every instruction use the fixed order
   green → blue → red. This matches the earlier shift test, where moving all blocks +25 cm in x gave 0/50 (pre-fix
   code, Section 6).
4. **Lighting matters little.** Bright light costs 0–2 episodes. Dim light costs 1–4 episodes relative to
   C-bright for four of the five models; act_v23 loses none.
5. **act_v23 is the weakest on A, and the rerun confirms it** (12 and 13 of 20). Six episodes failed in both runs,
   and three of them (5, 8, 13) failed for no other model.

### 3.4 Run-to-run variation

Re-running a model on identical layouts changed a few outcomes:

| Model, condition | First run | Rerun | Failed episodes (first → rerun) |
|---|---|---|---|
| act_v3_only, A | 17/20 | 18/20 | 0, 6, 16 → 0, 16 |
| act_v3_only, B | 19/20 | 18/20 | 7 → 2, 7 |
| act_v3_only, C-dim | 16/20 | 18/20 | 8, 9, 18, 19 → 11, 13 |
| act_v23, A | 12/20 | 13/20 | 0, 1, 5, 7, 8, 9, 13, 14 → 5, 7, 8, 9, 13, 14, 19 |

The simulation is not fully deterministic, so gaps of 1–2 episodes in 20 between models are not meaningful.

## 4. Failure analysis from videos

We recorded the front and wrist camera images the policy receives (`scripts/record_rollout.py`) for: act_v2_base
public episodes 0–10 and 39; act_v3_only on A, B and C-dim (20 each) and A′ episodes 17–18; and act_v23 on A
(20). A normal success takes 34–40 s.

- **Failed grasp, retried in the same way (act_v2_base, public ep 39).** The first grasp of the bridge slips at
  ~5 s and the bridge lands rotated. The arm then carries an empty gripper to the box and repeats the same grasp
  three times (~17, 32, 46 s), missing each time. The policy does not check whether the grasp succeeded. The
  demonstrations contain no failed or repeated grasps, since every demonstration succeeds on the first try.
  act_v2_gw solved this layout.
- **Successful recovery is rare (act_v3_only).** In 60 videos there is one real recovery (A ep 6): a missed
  grasp, an empty trip to the box, then a successful re-grasp. Several other long successes are hesitation above
  a block, not retries. So recovery does happen, but the videos do not show that DART taught it systematically.
- **Hesitation is the main failure on wide layouts (act_v23, A).** Of 7 failures: 3 never commit to the first
  block, 3 run out of time, and 1 is stuck on the last block. In 5 of the 7, the block it hesitates on is at the far
  edge of the area (about 60 cm from the base), but far blocks are also picked successfully in other episodes.
  Because the order is fixed, hesitation on the first block costs the whole episode.
- **Other failure modes:** a block touching another block is not lifted (B ep 2); the last block is held next to
  the box but never dropped in (C-dim ep 11, 13); the out-of-range block in A′ is never attempted.

## 5. Windows vs Linux

| Run | Machine | Episodes 0–9 |
|---|---|---|
| act_v2_base, h20, damping 10 | RTX 4090, Windows (ours) | 10/10 |
| same, run 1 | Tesla T4, Linux (Brev) | 2/10 (ep 1, 5) |
| same, run 2 (recorded to video) | Tesla T4, Linux (Brev) | 2/10 (ep 1, 8) |

Code, checkpoint, settings and the sampled layouts are identical (checked episode by episode). The course
supports Linux only, and the official and leaderboard evaluations run on Linux, so **our absolute success rates
are probably optimistic**. The cause is not known. Two hypotheses: rendering differs between GPUs (both logs show
the camera image being upscaled by DLSS), and the v2 training images were rendered on this RTX 4090. The
comparisons between models and settings in this report are made on one machine and remain valid as relative
results. Details: `docs/env_check/README.md`.

## 6. Results superseded by the TA fix

Before the fix, rollout used arm damping 4 and gripper damping 100, while the demonstrations used 10 everywhere.
The following runs used that code and are reported only for completeness (Windows unless noted):

| Run | Result |
|---|---|
| act_v2_base, act_v2_gw, act_v2_aug, act_v2_aux (h20) | 50/50, 45/50, 36/50, 10/50 |
| dp_v2_base (Diffusion Policy, its own horizon 8) | 0/50 |
| act_v2_base h10 | 21/50 |
| act_v2_base, blocks shifted +12 cm in y (inside the training area) | 50/50 |
| act_v2_base, blocks shifted +25 cm in x (outside the training area, still on the table) | 0/50 |
| act_v2_base h20 on T4 (two runs) | 2/10, 5/10 |
| groot_v2_base h16 on L4 | 0/10 |

act_v2_aux, dp_v2_base and GR00T were not re-run after the fix. act_v2_aux was loaded as a plain ACT policy;
if its auxiliary head should be active at inference, this result does not represent it.

## 7. Discussion

- **Best checkpoints:** act_v3_only and act_v2_base tie on everything we measured (public 50 vs 49, A + B + C
  72 vs 72). act_v23 equals them on the public eval but is weaker on wide layouts. act_v3_ft and act_v2_gw are
  slightly behind, and act_v2_aug is clearly worse.
- **Execution horizon** is the setting with the largest effect: 0% at the default 100 versus ~100% at 20–50.
- **What the data did not buy:** neither the v3 additions (close layouts, DART) nor combining v2 and v3 improved
  generalization over act_v2_base. The largest remaining gaps are in-distribution spread and rotation (64–80%)
  and anything outside the training area (0%).
- **Implications for data collection:** demonstrations of recovering from a failed grasp, varied pick orders (so
  that a hard block can be skipped and revisited), and keeping or re-trying failed layouts instead of discarding
  them. Each of these targets a failure mode in Section 4.

## 8. Limitations

1. One machine (Windows), which the course does not officially support; Linux results are much lower (Section 5).
2. Small samples: 10–20 episodes per condition separate only large gaps; one seed (42).
3. The generalization conditions have no rotation; only act_v2_base was tested with rotation.
4. Reach in A′ was estimated by distance from the base, not checked with inverse kinematics.
5. act_v2_aux, Diffusion Policy and GR00T were not evaluated on the fixed code.

## 9. Leaderboard

ZIP checkpoints (7 files at the root, `n_action_steps=20` set in `config.json`, nothing else changed) were prepared
for act_v2_base, act_v2_gw and act_v3_only.

| Checkpoint | Uploaded | Leaderboard score |
|---|---|---|
| act_v2_base, h20 | yes | _fill in_ |
| act_v2_gw, h20 | _fill in_ | _fill in_ |
| act_v3_only, h20 | _fill in_ | _fill in_ |
