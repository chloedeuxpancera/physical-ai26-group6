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

## Checkpoints

| date | job | policy | dataset@commit | step | checkpoint | rollout seed | episodes | success rate | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-05 | act_v1_base | act | toyblocks-v1@8aa58ae | 100000 | `pai26-group6/act_v1_base@50cd1c1` (step-100000) |  |  |  | round 1 baseline, ACT defaults, bs32, 100k steps, train eps 0-73 |
