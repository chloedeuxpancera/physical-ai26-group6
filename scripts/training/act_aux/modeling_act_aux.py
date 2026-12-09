import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACTPolicy

from .configuration_act_aux import AUX_KEYS, ACTAuxConfig


class ACTAuxPolicy(ACTPolicy):
    config_class = ACTAuxConfig
    name = "act_aux"

    def __init__(self, config: ACTAuxConfig, **kwargs):
        super().__init__(config, **kwargs)
        d = config.dim_model
        # one learned query per block, cross-attending to the encoder's image tokens (DETR-style)
        self.aux_query = nn.Embedding(len(AUX_KEYS), d)
        self.aux_attn = nn.MultiheadAttention(d, config.n_heads)
        self.aux_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 3))
        self.register_buffer("aux_mean", torch.tensor(config.aux_pos_mean), persistent=False)
        self.register_buffer("aux_std", torch.tensor(config.aux_pos_std), persistent=False)

        self._enc = None
        self.model.encoder.register_forward_hook(self._grab_encoder, with_kwargs=True)

        # tokens before the image tokens: latent + optional state/env tokens
        self._n_1d = 1 + bool(config.robot_state_feature) + bool(config.env_state_feature)

    def _grab_encoder(self, module, args, kwargs, output):
        self._enc = (output, kwargs["pos_embed"])

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        loss, loss_dict = super().forward(batch)

        enc_out, pos = self._enc
        self._enc = None
        # add the positional embedding to the values too, otherwise the pooled output carries no location
        mem = enc_out[self._n_1d :] + pos[self._n_1d :]
        q = self.aux_query.weight.unsqueeze(1).expand(-1, enc_out.shape[1], -1)
        out, _ = self.aux_attn(q, mem, mem)
        pred = self.aux_head(out).transpose(0, 1)  # (B, 3 blocks, xyz)

        target = torch.stack([batch[k] for k in AUX_KEYS], dim=1).to(pred)
        target = (target - self.aux_mean) / self.aux_std
        aux_l1 = F.l1_loss(pred, target)

        loss = loss + self.config.aux_weight * aux_l1
        loss_dict["aux_l1"] = aux_l1.item()
        with torch.no_grad():
            err = ((pred - target) * self.aux_std).norm(dim=-1).mean()
        loss_dict["aux_err_cm"] = 100 * err.item()
        return loss, loss_dict
