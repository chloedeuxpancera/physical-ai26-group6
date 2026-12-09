from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig

AUX_KEYS = ("object_position.green_block", "object_position.blue_block", "object_position.red_block")


@PreTrainedConfig.register_subclass("act_aux")
@dataclass
class ACTAuxConfig(ACTConfig):
    """ACT + auxiliary head that predicts the block positions from the image tokens (training only)."""

    aux_weight: float = 1.0
    # fixed normalization of the xyz targets (world frame, metres), roughly the workspace centre/size
    aux_pos_mean: list[float] = field(default_factory=lambda: [3.30, 0.84, 0.40])
    aux_pos_std: list[float] = field(default_factory=lambda: [0.15, 0.10, 0.10])
