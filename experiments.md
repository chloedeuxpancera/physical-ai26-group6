# Experiments

One row per uploaded checkpoint. The first six columns are filled by `slurm/upload_checkpoint.sh`;
whoever runs the rollout fills in seed, episodes and success rate (`--seed`, `--eval_rounds`, final success rate).
Full training config: `train_config.json` in the checkpoint. Download a checkpoint with
`hf download <repo> --revision <tag> --repo-type model --local-dir checkpoints/<job>`.

## Datasets

| name | source on the Hub | commit | episodes | notes |
|---|---|---|---|---|
| toyblocks-v1 | `sophieh123/toy-blocks-demos` | 8aa58ae | 83 | state machine; eps 74-82 held out for offline eval |
| toyblocks-v2 | `pai26-group6/toyblocks-v2` | cd28ac1 | 420 | wide area x 3.20-3.55, y 0.68-1.00, yaw ±45°; eps 402-419 (stage s23) held out |
| toyblocks-v3-revised | `pai26-group6/toyblocks-v3-revised` | a46d518 | 326 | v2 area + close layouts (>=1 cm gap) + DART noise incl. grasp; eps 312-325 (stage s23) held out |
| toyblocks-v23 | local merge (`scripts/training/merge_datasets.py`) | - | 746 | v2 (eps 0-419) + v3-revised (eps 420-745); held out 402-419 and 732-745 |

## Checkpoints

| date | job | policy | dataset@commit | step | checkpoint | rollout seed | episodes | success rate | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-05 | act_v1_base | act | toyblocks-v1@8aa58ae | 100000 | `pai26-group6/act_v1_base@50cd1c1` (step-100000) |  |  |  | round 1 baseline, ACT defaults, bs32, 100k steps, train eps 0-73 |
| 2026-12-10 | act_v2_base | act | toyblocks-v2@cd28ac1 | 300000 | `pai26-group6/act_v2_base@5b56c51` (step-300000) |  |  |  | round 2 baseline: v1 settings on v2, 300k steps |
| 2026-12-10 | act_v2_aux | act (act_aux) | toyblocks-v2@cd28ac1 | 300000 | `pai26-group6/act_v2_aux@d2d325e` (step-300000) |  |  |  | ACT + aux head predicting block positions (exported as plain ACT), 300k steps |
| 2026-12-10 | groot_v2_base | groot | toyblocks-v2@cd28ac1 | 50000 | `pai26-group6/groot_v2_base@19b6b1a` (step-050000) |  |  |  | GR00T N1.5, v1 settings on v2, 50k steps |
| 2026-12-10 | act_v2_gw | act (act_gw) | toyblocks-v2@cd28ac1 | 300000 | `pai26-group6/act_v2_gw@6fe0a2b` (step-300000) |  |  |  | ACT, L1 weight x5 within -45/+15 frames of gripper close (exported as plain ACT), 300k steps |
| 2026-12-11 | act_v2_aug | act | toyblocks-v2@cd28ac1 | 300000 | `pai26-group6/act_v2_aug@044261a` (step-300000) |  |  |  | ACT + color augmentation (brightness/contrast/saturation/hue/sharpness, no affine), 300k steps |
| 2026-12-11 | dp_v2_base | diffusion | toyblocks-v2@cd28ac1 | 200000 | `pai26-group6/dp_v2_base@6ee69a1` (step-200000) |  |  |  | Diffusion, v1 settings on v2 (240x320, crop 0.9), 200k steps |
| 2026-12-18 | act_v3_ft | act | toyblocks-v3-revised@a46d518 | 100000 | `pai26-group6/act_v3_ft@84c46e7` (step-100000) |  |  |  | act_v2_base fine-tuned on v3-revised (DART noise + close layouts), 100k steps |
| 2026-12-18 | act_v3_only | act | toyblocks-v3-revised@a46d518 | 300000 | `pai26-group6/act_v3_only@2c1974f` (step-300000) |  |  |  | ACT, v2 settings, trained on v3-revised only, 300k steps |
| 2026-12-19 | act_v23 | act | toyblocks-v23 | 400000 | `pai26-group6/act_v23@bc8a0ec` (step-400000) |  |  |  | ACT, v2 settings, from scratch on v2 + v3-revised (746 episodes), 400k steps |
