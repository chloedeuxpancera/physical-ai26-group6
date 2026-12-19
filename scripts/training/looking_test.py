"""Does the policy use the camera images or mostly the joint state?

Each plan is made from one frozen observation (no later demo states), with the policy set to
execute its whole planned chunk. Two measures on held-out episodes:

tracking (frame 0): the arm pose is the same in every episode, so differences in where the demo
    goes next come only from the block positions. slope 1 = the plan follows them, 0 = ignores them.
swap (frames 0, 810, 1620, the start of each block): observation of episode A with the images or
    with the joint state of episode B; how much does the plan change in each case?

usage: python scripts/training/looking_test.py --runs act_v1_base dp_v1_base ... [--episodes 74-82]
"""

import argparse
import csv
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from offline_eval import JOINTS, Policy, parse_episodes

PHASE_STARTS = (0, 810, 1620)  # fixed state machine timing: 810 frames per block


def plan_length(cfg):
    if cfg.type == "diffusion":
        return cfg.horizon - cfg.n_obs_steps + 1
    return cfg.chunk_size


def load_frames(ds, ep):
    rows = ds.hf_dataset.filter(lambda e: e == ep, input_columns="episode_index").to_pandas()
    rows = rows.sort_values("frame_index").set_index("frame_index")
    ts = [float(rows.loc[t, "timestamp"]) for t in PHASE_STARTS]
    frames = {}
    for key in ds.meta.video_keys:
        v = ds._query_videos({key: ts}, ep)[key]
        frames[key] = (v * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    out = {}
    for i, t in enumerate(PHASE_STARTS):
        out[t] = {
            "images": {k: frames[k][i] for k in frames},
            "state": np.asarray(rows.loc[t, "observation.state"]),
            "demo": np.stack(rows.loc[t : t + 99, "action"].values),
        }
    task = ds.meta.tasks.iloc[int(rows["task_index"].iloc[0])].name
    return out, task


@torch.inference_mode()
def plan(p, images, state, task, n, seed):
    torch.manual_seed(seed)  # same noise for compared plans of diffusion/GR00T
    p.policy.reset()
    raw = {k.removeprefix("observation.images."): images[k] for k in p.policy.config.image_features}
    raw.update({f"{j}.pos": float(state[i]) for i, j in enumerate(JOINTS)})
    raw["task"] = task
    obs = p.pre(raw_observation_to_observation(raw, p.features, p.policy.config.image_features))
    return np.stack([p.post(p.policy.select_action(obs)).cpu().numpy()[0] for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--step", default="last")
    ap.add_argument("--episodes", default="74-82")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("outputs/looking_test.csv"))
    ap.add_argument("--dataset", default=None,
                    help="test on another local dataset (folder name under datasets/<user>); default: training dataset")
    args = ap.parse_args()

    episodes = parse_episodes(args.episodes)
    rows = []
    for run in args.runs:
        ckpt = (Path("outputs/train") / run / "checkpoints" / args.step).resolve() / "pretrained_model"
        train_cfg = json.loads((ckpt / "train_config.json").read_text())
        repo_id, root = train_cfg["dataset"]["repo_id"], train_cfg["dataset"]["root"]
        if args.dataset:
            user = repo_id.split("/")[0]
            repo_id, root = f"{user}/{args.dataset}", f"datasets/{user}/{args.dataset}"
        ds = LeRobotDataset(repo_id, root=root,
                            episodes=episodes, video_backend="pyav")
        data = {}
        for ep in episodes:
            data[ep], task = load_frames(ds, ep)
            data[ep]["task"] = task

        p = Policy(ckpt, args.device)
        n = plan_length(p.policy.config)
        p.policy.config.n_action_steps = n  # execute the whole plan, see rollout.py _override_n_action_steps
        k = min(n, 100) - 1  # compare at the end of the plan

        def f(ep_s, ep_i, t):
            return plan(p, data[ep_i][t]["images"], data[ep_s][t]["state"], data[ep_s]["task"], n, seed=t)[k, :7]

        own = {(ep, t): f(ep, ep, t) for ep in episodes for t in PHASE_STARTS}

        pred0 = np.stack([own[(ep, 0)] for ep in episodes])
        demo0 = np.stack([data[ep][0]["demo"][k, :7] for ep in episodes])
        dp, dg = pred0 - pred0.mean(0), demo0 - demo0.mean(0)
        slope = float((dp * dg).sum() / (dg * dg).sum())
        corr = float(np.corrcoef(dp.ravel(), dg.ravel())[0, 1])

        for t in PHASE_STARTS:
            img, st, demo = [], [], []
            for a, b in permutations(episodes, 2):
                img.append(np.degrees(np.abs(f(a, b, t) - own[(a, t)])).mean())
                st.append(np.degrees(np.abs(f(b, a, t) - own[(a, t)])).mean())
                demo.append(np.degrees(np.abs(data[b][t]["demo"][k, :7] - data[a][t]["demo"][k, :7])).mean())
            row = {"run": run, "plan_len": n, "frame": t, "image_effect_deg": np.mean(img),
                   "state_effect_deg": np.mean(st), "demo_diff_deg": np.mean(demo)}
            if t == 0:
                row.update(tracking_slope=slope, tracking_corr=corr)
            rows.append(row)
            print({kk: round(v, 3) if isinstance(v, float) else v for kk, v in row.items()}, flush=True)
        del p
        torch.cuda.empty_cache()

    out = args.out
    keys = list(dict.fromkeys(kk for r in rows for kk in r))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
