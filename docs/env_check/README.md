# Group 6: act_v2_base gives 98% on Windows but 20% on Linux with the same settings

## Summary

`pai26-group6/act_v2_base` (revision `step-300000`) scores 49/50 on the public eval on our Windows machine (RTX 4090), but 2/10 on a Linux Brev machine (Tesla T4). The code, command, checkpoint, layouts, lighting and instructions are the same on both (see [Comparison](#comparison-windows-vs-linux)). On the same 10 episodes, Windows succeeds on all 10 and Linux on 2. We would like help finding the cause, in particular whether it comes from rendering differences between the two machines.

One fact that may matter: **the V2 training data (`pai26-group6/toyblocks-v2`) was recorded on this same Windows machine.** So the policy was trained on images rendered by this machine's GPU and driver.

## Repository

- Repo: https://github.com/chloedeuxpancera/physical-ai26-group6, branch `main`. Both runs used code at `f9b2f99` or later; nothing used by rollout has changed since.
- Upstream (`HCIS-Lab/physical-ai26-course-project`) is merged up to `60e3e6e`, which includes the damping, per-episode seeding and re-render fixes.
- Submodule `dependencies/IsaacLab` is at `4df6560`, the same as upstream, with no local changes.

### Code that differs from upstream

The files used by rollout are **identical to upstream** (`scripts/rollout.py`, `eval/toy_blocks_collection_eval.py`, everything under `packages/simulator/` except the file below, and `dependencies/`).

| File | Change | Used by rollout? |
|---|---|---|
| `packages/simulator/.../toy_blocks_collection/toy_blocks_collection_env_cfg.py` | Data collection only: `reference_weights` 0.99/0.01 → 0.5/0.5, and the light ranges widened to the eval ranges (2500–8000, 3000–6500 K) | No. The eval file defines its own env cfg. |
| `eval/diag_shift_in_eval.py`, `eval/diag_shift_out_eval.py` | Added: copies of the public eval with shifted block centres | Only for our diagnostic runs |
| `scripts/record_rollout.py` | Added: wraps `rollout.py` to save per-episode videos; does not change the simulation | Only when recording |
| `scripts/verification/*`, `specs/data_verification/*`, `tests/*`, `scripts/store.py` | Dataset verification tooling | No |
| `reports/evaluation/*` | Rollout logs and JSONL | No |

The training-data layout settings (official + wide stages) are on our branch `dataset-v2` (commit `cc1204f`), in the same `toy_blocks_collection_env_cfg.py`.

## Windows machine (98%)

| Item | Value |
|---|---|
| OS | Windows 10 Education 22H2 (build 19045) |
| GPU / driver | RTX 4090, driver 580.97 (CUDA 13.0 driver API) |
| Python | 3.11.5 |
| Isaac Sim / Isaac Lab | 5.1.0.0 / 0.54.3 (editable, from the submodule) |
| torch / torchvision | 2.7.0+cu128 / 0.22.0+cu128, cuDNN 9.7.1 |
| lerobot / leisaac | 0.4.4 / 0.4.0 (git `24d3bcd`, same as `requirements-sim.txt`) |

**Packages compared with `requirements-sim.txt`:** every pinned version that is installed matches exactly. The only pinned packages missing are Linux-only wheels: `nvidia-*-cu12` (on Windows the CUDA libraries ship inside the torch wheel), `triton`, `flash_attn` (GR00T only), `evdev`, `egl-probe`, and the `cmeel-*` / `pin` / `hpp-fcl` / `eigenpy` group. Full list: [`env_windows_sim_packages.txt`](env_windows_sim_packages.txt).

Note: the course install script (`make install-sim`) is Linux-only, so this environment was installed by hand with pip from `requirements-sim.txt`.

### Command and result

```
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act --policy_checkpoint_path=checkpoints/act_v2_base --policy_action_horizon=20 --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=50 --seed=42
```

- Result: **49/50** (failed episode 39). Log and JSONL: `reports/evaluation/2026-12-14/act_v2_base_public_h20_damp10/`
- Other models with the same command: `act_v2_gw` 47/50, `act_v2_aug` 42/50.
- Checkpoint: `model.safetensors` sha256 starts with `06a8604d`; HF `main` and the `step-300000` tag point to the same commit `5b56c514`.

## Linux machine (20%)

Run by a teammate on Brev. Values are from the header and Isaac Sim output in the run log.

| Item | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-1077-gcp |
| GPU / driver | Tesla T4 (16 GB, ECC on), driver 580.196.07, Vulkan |
| CPU / RAM | Xeon @ 2.20 GHz, 4 cores / 8 threads, 30 GB, no swap |
| Python | 3.11.18 (uv), host-native `.venv-sim`, not Docker |
| Isaac Sim | 5.1 |
| Code | `main` at `f9b2f99` (includes upstream `60e3e6e`) |
| Render config | `isaaclab.python.headless.rendering.kit`, the same as on Windows |

### Command and result

The same command as on Windows, with `--eval_rounds=10`.

- Result: **2/10** (episodes 1 and 5 succeeded). Log and JSONL: `reports/evaluation/2026-12-15/act_v2_base_public_h20_damp10_t4/`
- The log shows `n_action_steps: checkpoint 100 -> override 20`, so the horizon override took effect.

Not yet collected from this machine: `pip freeze` of `.venv-sim`, `git status`, and the checkpoint sha256.

## Comparison: Windows vs Linux

### Settings

| Item | Windows | Linux T4 | Same? |
|---|---|---|---|
| Task, seed, `num_envs`, episode length | public eval, 42, 1, 60 s | public eval, 42, 1, 60 s | Yes |
| Horizon | 20 (override in log) | 20 (override in log) | Yes |
| Checkpoint | `checkpoints/act_v2_base`, `step-300000` | `checkpoints/act_v2_base`, `step-300000` | Yes |
| Eval file sha256 | `3a28c1d3…` (CRLF) | `e14a0997…` (LF) | Yes: our file gives `e14a0997…` after converting CRLF to LF |
| Block positions, lighting, instruction (episodes 0–9) | | | Yes: identical, difference 0 |
| GPU / OS / driver | RTX 4090 / Windows 10 / 580.97 | Tesla T4 / Ubuntu 22.04 / 580.196.07 | **No** |

### Episode by episode

| Episode | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Windows (RTX 4090) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 10/10 |
| Linux (Tesla T4) | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | 2/10 |

Episodes are 0-based, as in the JSONL. The Windows run continued to 50 episodes (49/50).

## What we would like to check

Since only the machine differs, our main hypothesis is that the camera images rendered on the T4 differ from those on the RTX 4090, and the policy was trained only on images from the RTX 4090. To test it, we can save the first front and wrist camera frame of episode 0 on both machines and compare them directly. We would also welcome advice on whether the private evaluation machine is closer to the T4 setup, and how best to make the policy robust to rendering differences.
