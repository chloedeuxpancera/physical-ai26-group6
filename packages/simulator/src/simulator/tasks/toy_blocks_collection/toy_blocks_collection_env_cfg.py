import math
import os

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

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

# kujiale table_0000 (self-contained; surface convexHull collider). Origin at the
# table's vertical center, so z=0.183 sits the top near ~0.364.
TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)

# Group 6 V2: block layout for data collection, chosen with the GROUP6_LAYOUT environment variable.
#   official (default): each block +-3 cm around its official evaluation position, as in eval/.
#   wide: every block anywhere in one shared table area, rotated by a random yaw of +-GROUP6_YAW_DEG
#         degrees (default 45). The official ranges lie inside this area.
GROUP6_LAYOUT = os.environ.get("GROUP6_LAYOUT", "official")
if GROUP6_LAYOUT not in ("official", "wide"):
    raise ValueError(f"GROUP6_LAYOUT must be 'official' or 'wide', got {GROUP6_LAYOUT!r}")
GROUP6_YAW_RAD = math.radians(float(os.environ.get("GROUP6_YAW_DEG", "45")))
# Official evaluation positions (eval/toy_blocks_collection_eval.py), V1 used (3.25, 0.95), (3.4, 0.8), (3.5, 0.9).
BLOCK_NOMINAL_XY: dict[str, tuple[float, float]] = {
    "green_block": (3.45, 0.82),
    "blue_block": (3.33, 0.82),
    "red_block": (3.39, 0.72),
}
# Group 6 V3: how blocks are kept apart, chosen with GROUP6_SPACING.
#   center (default, V1/V2): block origins at least 8 cm apart.
#   footprint: the blocks' outlines on the table (their body boxes posed with the sampled pose) at least
#              GROUP6_MIN_GAP metres apart (default 0.01). Blocks can then lie close together, but never overlap.
GROUP6_SPACING = os.environ.get("GROUP6_SPACING", "center")
if GROUP6_SPACING not in ("center", "footprint"):
    raise ValueError(f"GROUP6_SPACING must be 'center' or 'footprint', got {GROUP6_SPACING!r}")
GROUP6_MIN_GAP = float(os.environ.get("GROUP6_MIN_GAP", "0.01"))
# Each block's mesh box in its own body frame (m), relative to its rigid-body origin, measured in the scene.
# The origins are not at the blocks' centres (the cylinder's origin is at one end).
BLOCK_BODY_BOXES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "green_block": ((-0.0083, -0.0180, -0.0303), (0.0392, 0.0299, 0.0340)),
    "blue_block": ((-0.0178, -0.0002, -0.0210), (0.0182, 0.0718, 0.0150)),
    "red_block": ((-0.0323, -0.0332, -0.0176), (0.0177, 0.0168, 0.0178)),
}
OFFICIAL_HALF_RANGE = 0.03
WIDE_AREA_X = (3.20, 3.55)
WIDE_AREA_Y = (0.68, 1.00)


def _block_pose_ranges() -> dict[str, dict[str, tuple[float, float]]]:
    """Pose offsets from each block's init_state for the selected GROUP6_LAYOUT."""
    ranges = {}
    for name, (x0, y0) in BLOCK_NOMINAL_XY.items():
        if GROUP6_LAYOUT == "official":
            h = OFFICIAL_HALF_RANGE
            ranges[name] = {"x": (-h, h), "y": (-h, h), "z": (0.0, 0.0)}
        else:
            ranges[name] = {
                "x": (WIDE_AREA_X[0] - x0, WIDE_AREA_X[1] - x0),
                "y": (WIDE_AREA_Y[0] - y0, WIDE_AREA_Y[1] - y0),
                "z": (0.0, 0.0),
                "yaw": (-GROUP6_YAW_RAD, GROUP6_YAW_RAD),
            }
    return ranges


# Storage box: 0.36348 (SDF mesh, can't convex hull, object will float on top of the box)
# Cylinder: 0.3849  => turn the mesh from bounding box to convex hull
# triangle: 0.38157 => turn the mesh from bounding box to convex hull
# bridge: 0.39425 => turn the mesh from bounding box to convex hull (original make it collider with tilted)

@configclass
class ToyBlocksCollectionSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Scene configuration for the toy blocks collection task."""

    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # RectLight baked into the scene USD (/root/RectLight), as in eval/; wrap the existing prim so it can be
    # randomized and recorded (recorded_light_names).
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    # Static table (no rigid body). Surface collider is convexHull -> objects rest flush.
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
            pos=(*BLOCK_NOMINAL_XY["green_block"], 0.45),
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
            pos=(*BLOCK_NOMINAL_XY["blue_block"], 0.45),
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
            pos=(*BLOCK_NOMINAL_XY["red_block"], 0.45),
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
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """Termination configuration for the toy blocks collection task."""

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


@configclass
class ToyBlocksCollectionEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks collection task environment."""

    scene: ToyBlocksCollectionSceneCfg = ToyBlocksCollectionSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): how the task text refers to each object, {form: phrase}.
    # The objects never change; only the words do. "name" refers by name, "color" by color only.
    # reference_weights sets how often each form is used (one form per episode, for every object).
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    # Group 6: match the evaluation file (name and color form equally often).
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
                # Group 6 V2: block poses from GROUP6_LAYOUT (see _block_pose_ranges). Resample when two blocks
                # land closer than 8 cm (they would overlap); the wide layout needs more retries.
                randomize_objects_apart(
                    pose_ranges=_block_pose_ranges(),
                    min_distance=0.08 if GROUP6_SPACING == "center" else 0.0,
                    max_retries=5 if GROUP6_LAYOUT == "official" else 30,
                    body_boxes=BLOCK_BODY_BOXES if GROUP6_SPACING == "footprint" else None,
                    min_gap=GROUP6_MIN_GAP,
                ),
                # The scene's RectLight, the light the evaluation files randomize. Choose the ranges your data
                # should cover; the evaluation files use intensity 2500-8000 and 3000-6500 K.
                randomize_light_conditions(
                    "rect_light",
                    # Group 6: widened from 4500-5500 / 5300-5900 K to the evaluation ranges.
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
