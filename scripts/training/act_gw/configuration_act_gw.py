from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_gw")
@dataclass
class ACTGraspWeightedConfig(ACTConfig):
    """ACT with a higher L1 weight on action steps close to a gripper-close command (training only)."""

    gw_weight: float = 5.0
    gw_before: int = 45  # frames before the close command that get the weight (final approach)
    gw_after: int = 15
    # dataset the grasp frames are read from (same as --dataset.root)
    gw_dataset_root: str | None = None
