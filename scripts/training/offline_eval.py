"""Open-loop evaluation of all checkpoints of a training run on held-out episodes.

The policy is driven exactly like in scripts/rollout.py (same processors, select_action with its
action queue), but observations come from the recorded episode instead of the simulator.

usage: python scripts/training/offline_eval.py --run outputs/train/<job> [--episodes 74-82] [--steps 50000,100000]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

import act_aux  # noqa: F401  registers act_aux
import act_gw  # noqa: F401  registers act_gw

JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
GRASP_WINDOW = 30  # frames (0.5 s) around each gripper switch
SWITCH_MATCH = 120  # max frames between a demo switch and the predicted one to count as matched
DECODE_CHUNK = 200


def parse_episodes(s):
    if "-" in s:
        a, b = map(int, s.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in s.split(",")]


def load_episode(ds, ep):
    """All frames of one episode: uint8 HWC images per camera, state, action, task text."""
    rows = ds.hf_dataset.filter(lambda e: e == ep, input_columns="episode_index").to_pandas()
    rows = rows.sort_values("frame_index")
    ts = [float(t) for t in rows["timestamp"]]
    images = {}
    for key in ds.meta.video_keys:
        chunks = []
        for i in range(0, len(ts), DECODE_CHUNK):
            frames = ds._query_videos({key: ts[i : i + DECODE_CHUNK]}, ep)[key]
            chunks.append((frames * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy())
        images[key] = np.concatenate(chunks)
    task = ds.meta.tasks.iloc[int(rows["task_index"].iloc[0])].name
    return images, np.stack(rows["observation.state"].values), np.stack(rows["action"].values), task


def gripper_switches(g):
    """Frames where the gripper command changes sign (>= 0 open, < 0 closed)."""
    closed = g < 0
    idx = np.flatnonzero(closed[1:] != closed[:-1]) + 1
    return [(int(t), "close" if closed[t] else "open") for t in idx]


def episode_metrics(pred, gt):
    err = np.degrees(np.abs(pred[:, :7] - gt[:, :7]))
    gt_sw, pred_sw = gripper_switches(gt[:, 7]), gripper_switches(pred[:, 7])

    near = np.zeros(len(gt), bool)
    for t, _ in gt_sw:
        near[max(0, t - GRASP_WINDOW) : t + GRASP_WINDOW] = True

    offsets, missed = [], 0
    for t, kind in gt_sw:
        cands = [p for p, k in pred_sw if k == kind and abs(p - t) <= SWITCH_MATCH]
        if cands:
            offsets.append(min(cands, key=lambda p: abs(p - t)) - t)
        else:
            missed += 1

    return {
        "arm_mae_deg": err.mean(),
        "arm_mae_grasp_deg": err[near].mean() if near.any() else np.nan,
        "arm_max_deg": err.max(),
        "gripper_acc": np.mean((pred[:, 7] < 0) == (gt[:, 7] < 0)),
        "switch_abs_offset": np.mean(np.abs(offsets)) if offsets else np.nan,
        "switch_missed": missed,
        "switch_extra": max(0, len(pred_sw) - len(gt_sw)),  # chattering of the gripper
    }


class Policy:
    def __init__(self, ckpt, device):
        cfg = json.loads((ckpt / "config.json").read_text())
        self.policy = get_policy_class(cfg["type"]).from_pretrained(str(ckpt), local_files_only=True)
        self.policy.to(device).eval()
        dev = {"device": device}
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": dev, "rename_observations_processor": {"rename_map": {}}},
            postprocessor_overrides={"device_processor": dev},
        )
        self.features = {
            "observation.state": {"dtype": "float32", "shape": (9,), "names": [f"{j}.pos" for j in JOINTS]}
        }
        for key in self.policy.config.image_features:
            self.features[key] = {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}

    @torch.inference_mode()
    def run_episode(self, images, states, task, seed):
        torch.manual_seed(seed)
        self.policy.reset()
        out = []
        for t in range(len(states)):
            raw = {key.removeprefix("observation.images."): images[key][t] for key in self.policy.config.image_features}
            raw.update({f"{j}.pos": float(states[t, i]) for i, j in enumerate(JOINTS)})
            raw["task"] = task
            obs = raw_observation_to_observation(raw, self.features, self.policy.config.image_features)
            out.append(self.post(self.policy.select_action(self.pre(obs))).cpu().numpy()[0])
        return np.stack(out)


def plot_trajectory(pred, gt, title, path):
    names = [f"joint {i}" for i in range(1, 8)] + ["gripper"]
    fig, axes = plt.subplots(4, 2, figsize=(14, 11), sharex=True)
    for i, ax in enumerate(axes.T.flat):
        ax.plot(gt[:, i], label="demo", color="0.3", lw=1.5)
        ax.plot(pred[:, i], label="policy", color="tab:orange", lw=1)
        ax.set_title(names[i], fontsize=10)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("frame (60 fps)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_metrics(rows, path):
    steps = sorted({r["step"] for r in rows})
    keys = ["arm_mae_deg", "arm_mae_grasp_deg", "gripper_acc", "switch_abs_offset", "switch_missed", "switch_extra"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for key, ax in zip(keys, axes.flat):
        mean = [np.nanmean([r[key] for r in rows if r["step"] == s]) for s in steps]
        ax.plot(steps, mean, marker="o")
        ax.set_title(key, fontsize=10)
        ax.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--episodes", default="74-82")
    ap.add_argument("--steps", default=None, help="comma-separated checkpoint steps; default: all")
    ap.add_argument("--plot-episode", type=int, default=None, help="default: first held-out episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dataset", default=None,
                    help="evaluate on another local dataset (folder name under datasets/<user>); default: training dataset")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. v2")
    args = ap.parse_args()

    ckpts = sorted(d for d in (args.run / "checkpoints").iterdir() if d.name.isdigit())
    if args.steps:
        wanted = {int(s) for s in args.steps.split(",")}
        ckpts = [d for d in ckpts if int(d.name) in wanted]
    episodes = parse_episodes(args.episodes)
    plot_ep = args.plot_episode if args.plot_episode is not None else episodes[0]

    train_cfg = json.loads((ckpts[0] / "pretrained_model" / "train_config.json").read_text())
    repo_id, root = train_cfg["dataset"]["repo_id"], train_cfg["dataset"]["root"]
    if args.dataset:
        user = repo_id.split("/")[0]
        repo_id, root = f"{user}/{args.dataset}", f"datasets/{user}/{args.dataset}"
    ds = LeRobotDataset(repo_id, root=root, episodes=episodes, video_backend="pyav")
    if root == train_cfg["dataset"]["root"] and set(episodes) & set(train_cfg["dataset"].get("episodes") or []):
        print("WARNING: some evaluation episodes were used for training")

    out = Path(f"{args.run}.meta") / ("offline_eval" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    preds = {d.name: {} for d in ckpts}

    # episodes outer so each episode's video is decoded only once
    for ep in episodes:
        t0 = time.time()
        images, states, actions, task = load_episode(ds, ep)
        print(f"episode {ep}: {len(states)} frames, decoded in {time.time() - t0:.0f}s, task: {task}", flush=True)
        for d in ckpts:
            t0 = time.time()
            policy = Policy(d / "pretrained_model", args.device)
            pred = policy.run_episode(images, states, task, args.seed + ep)
            del policy
            torch.cuda.empty_cache()
            m = {"step": int(d.name), "episode": ep, **episode_metrics(pred, actions)}
            rows.append(m)
            preds[d.name][ep] = pred
            print(f"  step {d.name}: arm {m['arm_mae_deg']:.2f} deg, grasp {m['arm_mae_grasp_deg']:.2f} deg, "
                  f"gripper acc {m['gripper_acc']:.3f}, missed {m['switch_missed']} ({time.time() - t0:.0f}s)", flush=True)
            if ep == plot_ep:
                plot_trajectory(pred, actions, f"{args.run.name} step {d.name}, episode {ep}",
                                out / f"traj_ep{ep}_step{d.name}.png")

    with open(out / "per_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for step, by_ep in preds.items():
        np.savez_compressed(out / f"pred_step{step}.npz", **{f"ep{e}": p for e, p in by_ep.items()})
    plot_metrics(rows, out / "metrics_vs_step.png")

    print("\nmean over episodes:")
    for d in ckpts:
        r = [x for x in rows if x["step"] == int(d.name)]
        print(f"  step {d.name:>6}: " + ", ".join(f"{k} {np.nanmean([x[k] for x in r]):.3f}" for k in r[0] if k not in ("step", "episode")))
    print(f"results in {out}")


if __name__ == "__main__":
    main()
