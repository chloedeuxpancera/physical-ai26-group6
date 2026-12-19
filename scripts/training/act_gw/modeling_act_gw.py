from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES

from .configuration_act_gw import ACTGraspWeightedConfig

GRIPPER_DIM = 7
CLOSE = -1.0


def grasp_mask(root, before, after):
    """Bool array over global frame index: True within [close-before, close+after] of a gripper close."""
    tabs = [pq.read_table(f, columns=["index", "episode_index", "action"]) for f in sorted(Path(root).glob("data/*/*.parquet"))]
    idx = np.concatenate([t["index"].to_numpy() for t in tabs])
    ep = np.concatenate([t["episode_index"].to_numpy() for t in tabs])
    act = np.concatenate([t["action"].combine_chunks().flatten().to_numpy().reshape(-1, 8) for t in tabs])
    order = np.argsort(idx)
    idx, ep, g = idx[order], ep[order], act[order, GRIPPER_DIM]

    close = np.nonzero((g[1:] == CLOSE) & (g[:-1] != CLOSE) & (ep[1:] == ep[:-1]))[0] + 1
    mask = np.zeros(idx.max() + 1, dtype=bool)
    for i in close:
        lo, hi = max(i - before, 0), min(i + after, len(g) - 1)
        same = ep[lo : hi + 1] == ep[i]
        mask[idx[lo : hi + 1][same]] = True
    return mask, len(close)


class ACTGraspWeightedPolicy(ACTPolicy):
    config_class = ACTGraspWeightedConfig
    name = "act_gw"

    def __init__(self, config: ACTGraspWeightedConfig, **kwargs):
        super().__init__(config, **kwargs)
        self._gw_mask = None

    def _mask(self, device):
        if self._gw_mask is None:
            assert self.config.gw_dataset_root, "set --policy.gw_dataset_root"
            m, n = grasp_mask(self.config.gw_dataset_root, self.config.gw_before, self.config.gw_after)
            print(f"act_gw: {n} grasps, {m.mean():.1%} of frames weighted x{self.config.gw_weight}")
            self._gw_mask = torch.from_numpy(m).to(device)
        return self._gw_mask

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        valid = ~batch["action_is_pad"]

        # global frame index of every step in the target chunk
        mask = self._mask(actions_hat.device)
        t = batch["index"].to(actions_hat.device).long().unsqueeze(1) + torch.arange(
            actions_hat.shape[1], device=actions_hat.device
        )
        near = mask[t.clamp(max=len(mask) - 1)]
        w = (1 + (self.config.gw_weight - 1) * near.float()) * valid

        l1 = F.l1_loss(batch[ACTION], actions_hat, reduction="none").mean(-1)
        # normalised by the weights so the overall loss scale stays comparable to plain ACT
        l1_loss = (l1 * w).sum() / w.sum()

        loss_dict = {
            "l1_loss": l1_loss.item(),
            "l1_unweighted": ((l1 * valid).sum() / valid.sum()).item(),
            "l1_grasp": ((l1 * near * valid).sum() / (near * valid).sum().clamp(min=1)).item(),
        }
        loss = l1_loss
        if self.config.use_vae:
            mean_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = mean_kld.item()
            loss = loss + mean_kld * self.config.kl_weight
        return loss, loss_dict
