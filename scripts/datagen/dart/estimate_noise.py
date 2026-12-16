"""DART noise estimate: act_v2_base action error on held-out supervisor demos (toyblocks-v2 stage s23, episodes 402-419).

For every chunk start t (every H frames), the policy predicts a chunk from the supervisor's state x_t; the first H actions
are what the rollout executes (action horizon H). Error e_{t+k} = policy[k] - supervisor_action[t+k], k < H.
Sigma_hat = mean e e^T over arm joints (DART eq. for Sigma_hat with alpha = T tr(Sigma_hat), i.e. no extra scaling).

Usage: python estimate_noise.py OUT.json [CHECKPOINT_DIR] [DATASET_ROOT]
  defaults: checkpoints/act_v2_base and datasets/group6/toyblocks-v2 (relative to the repo root).
"""
import json, sys
import numpy as np, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

CKPT = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/act_v2_base"
ROOT = sys.argv[3] if len(sys.argv) > 3 else "datasets/group6/toyblocks-v2"
H = 20
EPS = list(range(402, 420))
dev = "cuda"
policy = get_policy_class("act").from_pretrained(CKPT, local_files_only=True).to(dev).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=CKPT,
                                     preprocessor_overrides={"device_processor": {"device": dev}, "rename_observations_processor": {"rename_map": {}}},
                                     postprocessor_overrides={"device_processor": {"device": dev}})
ds = LeRobotDataset("pai26-group6/toyblocks-v2", root=ROOT, episodes=EPS, video_backend="pyav")
acts = ds.hf_dataset.with_format("numpy")["action"]; acts = np.stack(acts)
epi = np.asarray(ds.hf_dataset.with_format("numpy")["episode_index"])
errs, per_ep = [], {}
for e in EPS:
    rows = np.nonzero(epi == e)[0]
    a0, n = int(rows[0]), len(rows)
    ep_err = []
    for t in range(0, n - H, H):
        item = ds[a0 + t]
        obs = {k: item[k].unsqueeze(0) for k in ["observation.state", "observation.images.front", "observation.images.wrist"]}
        obs["task"] = [item["task"]]
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(pre(obs))[:, :H]
            chunk = post(chunk).cpu().numpy()[0]
        ep_err.append(chunk - acts[a0 + t: a0 + t + H])
    ep_err = np.stack(ep_err)  # (chunks, H, 8)
    errs.append(ep_err); per_ep[e] = float(np.sqrt((ep_err[..., :7] ** 2).sum(-1).mean()))
    print(f"ep {e}: chunks {len(ep_err)}, rms arm error {per_ep[e]:.4f} rad", flush=True)
E = np.concatenate(errs)                       # (C, H, 8)
arm = E[..., :7].reshape(-1, 7)
sigma = arm.T @ arm / len(arm)                 # second moment (DART uses E[e e^T])
mean = arm.mean(0)
lag1 = [np.corrcoef(E[:, :-1, j].ravel(), E[:, 1:, j].ravel())[0, 1] for j in range(7)]
by_k = np.sqrt((E[..., :7] ** 2).sum(-1).mean(0))
grip = E[..., 7].ravel()
# Smoothness of the error within a chunk: autocorrelation at several lags, and the size of one-step changes
# relative to the error itself (both pooled over arm joints, after removing each joint's scale).
Z = E[..., :7] / np.sqrt(np.diag(sigma))
acf = {lag: float(np.mean([np.corrcoef(Z[:, :-lag, j].ravel(), Z[:, lag:, j].ravel())[0, 1] for j in range(7)])) for lag in (1, 2, 5, 10, 19)}
inc_ratio = float(np.sqrt((np.diff(Z, axis=1) ** 2).mean()) / np.sqrt((Z ** 2).mean()))
np.save(sys.argv[1].replace(".json", "_errors.npy"), E)
out = {"checkpoint": "pai26-group6/act_v2_base", "held_out_episodes": EPS, "action_horizon": H,
       "num_error_samples": int(len(arm)), "sigma_arm": sigma.tolist(), "mean_arm": mean.tolist(),
       "std_arm": np.sqrt(np.diag(sigma)).tolist(), "trace": float(np.trace(sigma)),
       "lag1_autocorr_per_joint": [float(x) for x in lag1], "rms_by_step_in_chunk": by_k.tolist(),
       "gripper_abs_err_mean": float(np.abs(grip).mean()), "per_episode_rms": per_ep,
       "acf_by_lag": acf, "one_step_change_over_rms": inc_ratio}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: out[k] for k in ["std_arm", "trace", "acf_by_lag", "one_step_change_over_rms"]}, indent=1))
print("rms by step in chunk:", np.round(by_k, 4).tolist())
