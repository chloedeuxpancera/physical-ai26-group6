# Evaluation results (Toy Blocks Collection)

All runs below use the code after the TA fix (joint damping 10, per-episode seeding, re-render after reset),
`scripts/rollout.py` unchanged, `--policy_type=lerobot-act --device=cuda --enable_cameras --headless --num_envs=1 --seed=42`.
They ran on one machine: RTX 4090, Windows 10, Isaac Sim 5.1 / Isaac Lab 0.54.3 / LeRobot 0.4.4.

Each run folder holds `run.log` (full terminal output; its first lines give the git commit, checkpoint revision
and settings) and the per-episode JSONL written by `rollout.py`. Folders are named
`<date>/<model>_<condition>_<horizon>_damp10[_<episodes>ep]`; without an episode count the run has 50 episodes.

Because episodes are seeded from (seed, episode index), every model sees exactly the same block positions,
lighting and instruction in a given episode of a given condition. This was checked episode by episode for every
comparison below.

**Caveat: these are Windows numbers.** On a Linux Tesla T4 `act_v2_base` scored 2/10 where it scores 10/10 here
(see `docs/env_check/README.md`). Use the trends, not the absolute success rates.

## Checkpoints

| Model | HF repo @ tag (commit) | Training |
|---|---|---|
| act_v2_base | `pai26-group6/act_v2_base` @ step-300000 (`5b56c514`) | v2 data |
| act_v2_gw | `pai26-group6/act_v2_gw` @ step-300000 (`6fe0a2b5`) | v2 data, grasp-weighted loss |
| act_v3_only | `pai26-group6/act_v3_only` @ step-300000 (`2c1974f9`) | v3 data only, from scratch |
| act_v3_ft | `pai26-group6/act_v3_ft` @ step-100000 (`84c46e7b`) | act_v2_base fine-tuned on v3 data |

## 1. Public evaluation, horizon 20 (50 episodes)

`eval/toy_blocks_collection_eval.py`, unmodified. The leaderboard uses the same position and lighting ranges but
name-form instructions only; our eval mixes name form (24 episodes) and color form (26 episodes).

| Model | Success | Failed episodes | Name form | Color form | Folder |
|---|---|---|---|---|---|
| act_v3_only | **50/50** | — | 24/24 | 26/26 | `2026-12-18/act_v3_only_public_h20_damp10` |
| act_v2_base | 49/50 | 39 | 24/24 | 25/26 | `2026-12-14/act_v2_base_public_h20_damp10` |
| act_v2_gw | 47/50 | 1, 16, 32 | 23/24 | 24/26 | `2026-12-15/act_v2_gw_public_h20_damp10` |
| act_v3_ft | 46/50 | 26, 27, 35, 42 | 24/24 | 22/26 | `2026-12-18/act_v3_ft_public_h20_damp10` |

## 2. Action horizon sweep (public eval, episodes 0–9)

The checkpoints predict 100 actions per call (`chunk_size=100`). `--policy_action_horizon` sets how many of them
run before the policy is called again. "TE" is temporal ensembling: a copy of the checkpoint with only
`n_action_steps=1` and `temporal_ensemble_coeff=0.01` changed in `config.json` (run without the horizon flag).
The h20 rows are the first 10 episodes of the 50-episode runs above.

| Horizon | act_v2_base | act_v2_gw |
|---|---|---|
| 100 (checkpoint default) | 0/10 | 0/10 |
| 50 | 10/10 | 10/10 |
| 30 | 10/10 | 10/10 |
| 20 | 10/10 | 9/10 (ep 1) |
| 10 | 9/10 (ep 0) | 9/10 (ep 0) |
| 5 | 5/10 (ep 0, 2, 4, 5, 6) | 9/10 (ep 0) |
| TE | 9/10 (ep 1) | 10/10 |

Folders: `2026-12-16/act_v2_base_public_{h100,h50,h30,h10,h5,te}_damp10_10ep`,
`2026-12-17/act_v2_gw_public_{h100,h50,h30,h10,h5,te}_damp10_10ep`.

Horizons 20–50 are safe; 100 fails every episode. Ten episodes only separate large gaps.

## 3. Generalization test (20 episodes per condition, horizon 20)

Each condition is a copy of the public eval file with only the block placement or the lighting changed. Scene,
cameras, instructions, success check and 60 s episodes are unchanged. Blocks are not rotated (yaw 0, as in the
public eval), so each condition changes one factor.

| Condition | Eval file | What changes |
|---|---|---|
| A: wider positions | `eval/diag_gen_a_wide_eval.py` | each block origin anywhere in x 3.20–3.55, y 0.68–1.00 (the v3 data area); block centres ≥ 8 cm apart |
| A′: even wider | `eval/diag_gen_a2_wider_eval.py` | x 3.12–3.63, y 0.58–1.08; at least one block outside A in every episode; every footprint corner ≤ 0.76 m from the robot base and ≥ 2 cm from the storage box |
| B: close layouts | `eval/diag_gen_b_close_eval.py` | all blocks in a 13 cm square around the public layout; centres ≥ 5.5 cm apart (closest pair per episode: median 6.3 cm, vs 10.7 cm in the public eval) |
| C-dim | `eval/diag_gen_c_dim_eval.py` | lighting intensity 1500–2500, colour temperature 2500–3000 K; public positions |
| C-bright | `eval/diag_gen_c_bright_eval.py` | lighting intensity 8000–11000, colour temperature 6500–8000 K; public positions |

In A, A′ and B, a layout is accepted only if the block footprints (body boxes, with the real rotation) are at
least 1 cm apart; this uses the same per-episode seeding as the public eval. A spawn check of episodes 0–19 showed
every block resting on the table and visible to the front camera.

| Condition | act_v3_only | act_v2_base | act_v3_ft | act_v2_gw |
|---|---|---|---|---|
| A | 17/20 (rerun 18/20) | 16/20 | 16/20 | 15/20 |
| A′ | 0/20 | 0/20 | 0/20 | 0/20 |
| B | 19/20 (rerun 18/20) | 19/20 | 17/20 | 16/20 |
| C-dim | 16/20 (rerun 18/20) | 17/20 | 15/20 | 17/20 |
| C-bright | 20/20 | 20/20 | 19/20 | 18/20 |
| **A + B + C (80 episodes)** | **72** (rerun 74) | **72** | 67 | 66 |

Folders: `2026-12-18/<model>_gen_<condition>_h20_damp10_20ep` for act_v3_only and act_v2_base,
`2026-12-19/...` for act_v3_ft and act_v2_gw. The act_v3_only reruns (`2026-12-19/act_v3_only_gen_*_rerun`) are
the runs recorded to video with `scripts/record_rollout.py`.

Findings:

- **act_v3_only and act_v2_base are tied for first**; act_v3_ft and act_v2_gw are slightly behind.
- **No model extrapolates beyond its training area (A′: 0/80).** In the videos the scene is valid: the policy
  places the in-range blocks but never grasps a block outside the training area, even one only 3 cm beyond it.
  The pick order is always green → blue → red, so it stays stuck on that block. Reach of the farthest spots was
  estimated by distance, not checked with IK.
- **Close layouts and bright light barely matter. Dim light costs a few episodes for every model.**
- **Without rotation, the v3 data does not clearly help on A.** With ±45° rotation
  (`eval/diag_wide_eval.py`, 50 episodes, `2026-12-15/act_v2_base_diag_wide_h20_damp10`) act_v2_base scored 32/50.
  Rotation may be what v3 helps with; that was not tested here.

## 4. Run-to-run variation

The act_v3_only reruns saw identical layouts, lighting and instructions, but some episodes changed outcome:

| Condition | First run | Rerun | Failed episodes (first → rerun) |
|---|---|---|---|
| A | 17/20 | 18/20 | 0, 6, 16 → 0, 16 |
| B | 19/20 | 18/20 | 7 → 2, 7 |
| C-dim | 16/20 | 18/20 | 8, 9, 18, 19 → 11, 13 |

So the same model on the same machine varies by about ±2 episodes in 20. Gaps of 1–2 episodes between models are
not meaningful, and neither is the earlier observation that dim light mostly hurt name-form instructions (the
rerun did not reproduce it).

## 5. Recovery after a failed grasp (act_v3_only videos)

From 60 recorded episodes (A, B, C-dim) we looked at every failure and every success longer than ~43 s
(a normal success takes 37–40 s):

- **A ep 6 (success, 52 s): a real retry.** The first grasp of the green block misses at ~5 s, the arm goes to
  the box empty, comes back, re-grasps at ~16 s and completes all three blocks.
- A ep 18, B ep 12 (success): the arm hovers above a block for 10–20 s before grasping once. Hesitation, not a
  retry.
- B ep 2 (failure): repeated attempts at the green block next to the red one; none lifts it.
- A ep 0, 16 (failure): stuck above the blue and red blocks after placing green.
- B ep 7 (failure): after placing green, the arm wanders over the table without completing another block.
- C-dim ep 11, 13 (failure): green and blue placed, red grasped, then held beside the box without being dropped in.

The videos are on the private HF dataset `pai26-group6/toyblocks-eval-results-v2` under `act_v3_only/`.
