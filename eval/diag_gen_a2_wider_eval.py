# Group 6 generalization eval: copy of eval/toy_blocks_collection_eval.py with only the block placement changed.
# (A') even wider positions: every block origin anywhere in x 3.12-3.63, y 0.58-1.08 (8-10 cm beyond A on every side), at least one block outside the A area, every footprint corner within 0.76 m of the robot base and at least 2 cm from the storage box; centres at least 8 cm apart, footprints at least 1 cm apart.
# Everything else (scene, cameras, instructions, success check, 60 s episodes) is unchanged.
import math

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.seed import configure_seed

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    randomize_light_conditions,
    choose_object_reference_forms,
    randomize_objects_apart,
)
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"

TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)


configure_seed(42)


@configclass
class ToyBlocksCollectionEvalSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    # RectLight baked into nycu_light_collider_wooden.usd (/root/RectLight); wrap the existing prim.
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    green_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/green_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Bridge" / "Bridge.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.45, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    blue_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/blue_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Cylinder" / "Cylinder.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.33, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    red_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/red_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Triangle" / "Triangle.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.39, 0.72, 0.45),
            rot=(0.26788, -0.2733, 0.65215, 0.65441),
        ),
    )

    storage_box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/storage_box",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.0, 0.8, 0.36348),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Storage_Box" / "storage_box.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
    )


# Success when all three blocks lie within (x,y,z)_range of storage_box, in the box frame.
def toys_in_box(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    """Success: every block root within (x, y, z)_range of the storage box root, in the box's own frame.

    The block offset from the box root is rotated into the box frame, so the ranges follow the box
    when it is rotated (for example yawed by 90 degrees).
    """
    storage_box: RigidObject = env.scene[storage_box_cfg.name]
    box_pos = storage_box.data.root_pos_w
    box_quat = storage_box.data.root_quat_w

    done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for block_cfg in (green_block_cfg, blue_block_cfg, red_block_cfg):
        block: RigidObject = env.scene[block_cfg.name]
        offset = quat_apply_inverse(box_quat, block.data.root_pos_w - box_pos)
        for axis, (low, high) in enumerate((x_range, y_range, z_range)):
            done = torch.logical_and(done, offset[:, axis] > low)
            done = torch.logical_and(done, offset[:, axis] < high)

    return done


@configclass
class EvalTerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(
        func=toys_in_box,
        params={
            "green_block_cfg": SceneEntityCfg("green_block"),
            "blue_block_cfg": SceneEntityCfg("blue_block"),
            "red_block_cfg": SceneEntityCfg("red_block"),
            "storage_box_cfg": SceneEntityCfg("storage_box"),
            # Ranges in the storage box's own frame. Footprint relative to its root (measured: x -0.1525..0.1432,
            # y -0.1059..0.1032, i.e. 0.296 m x 0.209 m), shrunk by 1 cm on every side so a block must be
            # inside the walls. z: above the box root (box bottom) and below it + 11 cm (box is 0.109 m tall).
            "x_range": (-0.1425, 0.1332),
            "y_range": (-0.0959, 0.0932),
            "z_range": (0.0, 0.11),
        },
    )


# ---------------------------------------------------------------------------------------------------------------
# Group 6 generalization test: block placement with footprint, reach and storage-box checks.
# Same per-episode seeding as simulator.utils.domain_randomization.reset_objects_apart (keyed by seed and counted
# episode id, so every model sees the same layouts); only the "too close" test is replaced.
# ---------------------------------------------------------------------------------------------------------------
import isaaclab.utils.math as _mu  # noqa: E402
from isaaclab.managers import EventTermCfg as _EventTerm  # noqa: E402
from simulator.utils.domain_randomization import (  # noqa: E402
    _POSE_KEYS,
    _episode_torch_sample,
    _is_explicit_rollout_reset,
    _rollout_episode_id,
)

# Each block's mesh box in its own body frame (m), relative to its rigid-body origin, measured in the scene
# (same values as the toyblocks-v3 collection config). The origins are not at the blocks' centres.
BLOCK_BODY_BOXES = {
    "green_block": ((-0.0083, -0.0180, -0.0303), (0.0392, 0.0299, 0.0340)),
    "blue_block": ((-0.0178, -0.0002, -0.0210), (0.0182, 0.0718, 0.0150)),
    "red_block": ((-0.0323, -0.0332, -0.0176), (0.0177, 0.0168, 0.0178)),
}
ROBOT_BASE_XY = (3.3, 0.35)
# Storage box footprint in the world (box at (3.0, 0.8) rotated 90 deg; measured x -0.1525..0.1432,
# y -0.1059..0.1032 in its own frame).
STORAGE_BOX_XY = ((2.8968, 3.1059), (0.6475, 0.9432))


def _corners(box, device):
    lo, hi = box
    return torch.tensor(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        device=device, dtype=torch.float32,
    )


def _footprint_gap(a, b):
    """Lower bound on the planar distance between the convex hulls of point sets a, b (n, k, 2); <= 0 if overlapping."""
    axes, valid = [], []
    for pts in (a, b):
        d = pts.unsqueeze(2) - pts.unsqueeze(1)
        normal = torch.stack([-d[..., 1], d[..., 0]], dim=-1).flatten(1, 2)
        length = normal.norm(dim=-1, keepdim=True)
        axes.append(normal / length.clamp_min(1e-9))
        valid.append(length.squeeze(-1) > 1e-6)
    axes, valid = torch.cat(axes, dim=1), torch.cat(valid, dim=1)
    pa = torch.einsum("nkd,nmd->nmk", a, axes)
    pb = torch.einsum("nkd,nmd->nmk", b, axes)
    gap = torch.maximum(pb.min(-1).values - pa.max(-1).values, pa.min(-1).values - pb.max(-1).values)
    gap = torch.where(valid, gap, torch.full_like(gap, -float("inf")))
    return gap.max(dim=1).values


def reset_blocks_checked(
    env, env_ids, pose_ranges, min_center_distance, min_gap, max_reach=None, box_margin=None,
    require_outside=None, max_retries=200,
):
    """Uniform random block poses (offsets from init_state), resampled until all checks pass.

    Checks: block centres (middle of each body box) at least ``min_center_distance`` apart; footprints at least
    ``min_gap`` apart; with ``max_reach``, every footprint corner within that horizontal distance of the robot
    base; with ``box_margin``, every footprint at least that far outside the storage box footprint; with
    ``require_outside`` ((xmin, xmax), (ymin, ymax)), at least one block origin outside that area.
    """
    names = list(pose_ranges)
    device = env.device
    num = len(env_ids)
    ranges = {
        n: torch.tensor([pose_ranges[n].get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=device) for n in names
    }
    defaults = {n: env.scene[n].data.default_root_state[env_ids].clone() for n in names}
    corners = {n: _corners(BLOCK_BODY_BOXES[n], device) for n in names}
    rollout_ids = [_rollout_episode_id(env, int(e)) for e in env_ids.tolist()]

    def sample(row_ids, attempt=0):
        out = {}
        for n in names:
            rows = []
            for ep in row_ids:
                if ep is None:
                    rows.append(_mu.sample_uniform(ranges[n][:, 0], ranges[n][:, 1], (1, 6), device=device)[0])
                else:
                    rows.append(_episode_torch_sample(env, f"object:{n}:attempt:{attempt}", ep, ranges[n][:, 0], ranges[n][:, 1]))
            out[n] = torch.stack(rows)
        return out

    def bad(offsets, idx):
        foot, center, origin = {}, {}, {}
        for n in names:
            root = defaults[n][idx]
            quat = _mu.quat_mul(root[:, 3:7], _mu.quat_from_euler_xyz(offsets[n][:, 3], offsets[n][:, 4], offsets[n][:, 5]))
            c = corners[n].unsqueeze(0).expand(len(idx), -1, -1)
            pts = _mu.quat_apply(quat.unsqueeze(1).expand(-1, c.shape[1], -1), c)[..., :2]
            origin[n] = root[:, :2] + offsets[n][:, :2]
            foot[n] = pts + origin[n].unsqueeze(1)
            center[n] = foot[n].mean(dim=1)
        fail = torch.zeros(len(idx), dtype=torch.bool, device=device)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                fail |= (center[a] - center[b]).norm(dim=-1) < min_center_distance
                fail |= _footprint_gap(foot[a], foot[b]) < min_gap
        base = torch.tensor(ROBOT_BASE_XY, device=device)
        box = torch.tensor([[STORAGE_BOX_XY[0][0], STORAGE_BOX_XY[1][0]], [STORAGE_BOX_XY[0][1], STORAGE_BOX_XY[1][0]],
                            [STORAGE_BOX_XY[0][1], STORAGE_BOX_XY[1][1]], [STORAGE_BOX_XY[0][0], STORAGE_BOX_XY[1][1]]],
                           device=device).unsqueeze(0).expand(len(idx), -1, -1)
        for n in names:
            if max_reach is not None:
                fail |= ((foot[n] - base).norm(dim=-1) > max_reach).any(dim=1)
            if box_margin is not None:
                fail |= _footprint_gap(foot[n], box) < box_margin
        if require_outside is not None:
            (x0, x1), (y0, y1) = require_outside
            outside = torch.zeros(len(idx), dtype=torch.bool, device=device)
            for n in names:
                o = origin[n]
                outside |= (o[:, 0] < x0) | (o[:, 0] > x1) | (o[:, 1] < y0) | (o[:, 1] > y1)
            fail |= ~outside
        return fail

    stored = getattr(env, "_rollout_object_offsets", {})
    if rollout_ids and rollout_ids[0] is not None and not _is_explicit_rollout_reset(env):
        offsets = {n: stored[n][env_ids] for n in names}
    else:
        offsets = sample(rollout_ids)
        redo = torch.nonzero(bad(offsets, torch.arange(num, device=device))).flatten()
        for attempt in range(1, max_retries + 1):
            if len(redo) == 0:
                break
            resampled = sample([rollout_ids[i] for i in redo.tolist()], attempt)
            for n in names:
                offsets[n][redo] = resampled[n]
            redo = redo[bad(resampled, redo)]
        if len(redo):
            print(f"[reset_blocks_checked] WARNING: {len(redo)} env(s) still failing the checks after {max_retries} retries.", flush=True)
        if rollout_ids and rollout_ids[0] is not None:
            if not stored:
                stored = {n: torch.zeros((env.num_envs, 6), device=device) for n in names}
            for n in names:
                stored[n][env_ids] = offsets[n]
            env._rollout_object_offsets = stored
    for n in names:
        asset = env.scene[n]
        root = defaults[n]
        pos = root[:, 0:3] + env.scene.env_origins[env_ids] + offsets[n][:, 0:3]
        rot = _mu.quat_mul(root[:, 3:7], _mu.quat_from_euler_xyz(offsets[n][:, 3], offsets[n][:, 4], offsets[n][:, 5]))
        asset.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


@configclass
class ToyBlocksCollectionEvalEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: ToyBlocksCollectionEvalSceneCfg = ToyBlocksCollectionEvalSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: EvalTerminationsCfg = EvalTerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): phrases as in the task configuration; evaluation uses
    # the name form and the color form equally often. The objects never change.
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "pick up the {green_block}, the {blue_block} and the {red_block} and place them into the storage box."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60  # graded episode length for this task

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (3.3, 0.35, 0.28)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.55, 1.1)
        self.scene.front.offset.rot = (0.0, 0.0, -0.58292, -0.81253)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        parse_usd_and_create_subassets(LIVING_ROOM_USD_PATH, self)

        domain_randomization(
            self,
            random_options=[
                # Group 6: (A') every block anywhere in x 3.12-3.63, y 0.58-1.08; >= 1 block outside A; within reach.
                _EventTerm(
                    func=reset_blocks_checked,
                    mode="reset",
                    params={
                        "pose_ranges": {
                            "green_block": {"x": (-0.3300, 0.1800), "y": (-0.2400, 0.2600), "z": (0.0, 0.0)},  # world x 3.120-3.630, y 0.580-1.080
                            "blue_block": {"x": (-0.2100, 0.3000), "y": (-0.2400, 0.2600), "z": (0.0, 0.0)},  # world x 3.120-3.630, y 0.580-1.080
                            "red_block": {"x": (-0.2700, 0.2400), "y": (-0.1400, 0.3600), "z": (0.0, 0.0)},  # world x 3.120-3.630, y 0.580-1.080
                        },
                        "min_center_distance": 0.08,
                        "min_gap": 0.01,
                        "max_reach": 0.76,
                        "box_margin": 0.02,
                        "require_outside": ((3.2, 3.55), (0.68, 1.0)),
                    },
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )


TASK_ID = "Group6-ToyBlocksCollection-GenA2-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
