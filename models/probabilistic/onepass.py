"""Reference dependency for the probabilistic Gaussian-JEPA model.

See docs/probabilistic.md for the canonical configuration. The canonical configuration is documented in docs/probabilistic.md.
"""

import torch
import torch.nn.functional as F

from .grounding import GaussianJEPAWithGrounding
from utils.logger import print_log


class GaussianJEPAOnePass(GaussianJEPAWithGrounding):
    """Grounded latent prediction with one shared full-token EMA target encoding."""

    def __init__(self, config):
        super().__init__(config)
        print_log(
            "[GaussianJEPA teacher] target encoder: "
            "1 full-token forward + M indexed gathers",
            logger="GaussianJEPAOnePass",
        )

    def forward(self, pts, noaug=False, **kwargs):
        neighborhood, center = self.group_divider(pts)
        center_pos = center[..., self.pos_feature_dim]
        batch_size = center_pos.size(0)
        pos_dim = len(self.pos_feature_dim)

        masks, union_mask = self.mask_sampler(center_pos, noaug=noaug)

        # Online branch: encode the shared visible context once.
        x_ctx = self.JEPA_encoder.forward_context(
            neighborhood, center_pos, union_mask
        )
        pred_pos_ctx = self.predictor_pos_embed(
            center_pos[~union_mask].reshape(batch_size, -1, pos_dim)
        )
        x_ctx_proj = self.pred_input_proj(x_ctx)

        # EMA branch: encode all G tokens once. Each target block is selected
        # from this common latent field using the masks sampled above.
        with torch.no_grad():
            x_tgt_all = self.teacher_encoder.forward_all(neighborhood, center_pos)

        total_geo = x_tgt_all.new_zeros(())
        total_app = x_tgt_all.new_zeros(())
        geo_list: list[torch.Tensor] = []
        app_list: list[torch.Tensor] = []

        for mask_i in masks:
            num_target = int(mask_i.sum(dim=1)[0].item())
            x_tgt_block = x_tgt_all[mask_i].reshape(
                batch_size, num_target, x_tgt_all.size(-1)
            )

            # These projections remain trainable through the grounding loss.
            x_tgt_geo = self.teacher_geo_proj(x_tgt_block)
            x_tgt_app = self.teacher_app_proj(x_tgt_block)
            geo_list.append(x_tgt_geo)
            app_list.append(x_tgt_app)

            # JEPA prediction targets do not propagate gradients.
            tgt_geo = F.layer_norm(
                x_tgt_geo.detach(), x_tgt_geo.shape[-1:]
            )
            tgt_app = F.layer_norm(
                x_tgt_app.detach(), x_tgt_app.shape[-1:]
            )

            # Shared predictor, conditioned on this block's positions and size.
            pred_pos_tgt = self.predictor_pos_embed(
                center_pos[mask_i].reshape(batch_size, num_target, pos_dim)
            )
            queries = self.query_token.expand(batch_size, num_target, -1)
            x_full = torch.cat([x_ctx_proj, queries], dim=1)
            pos_full = torch.cat([pred_pos_ctx, pred_pos_tgt], dim=1)
            x_pred = self.predictor(x_full, pos_full, num_target)

            total_geo = total_geo + F.smooth_l1_loss(
                self.pred_geo_out(x_pred), tgt_geo
            )
            total_app = total_app + F.smooth_l1_loss(
                self.pred_app_out(x_pred), tgt_app
            )

        loss_ground = self.grounding(geo_list, app_list)
        num_blocks = len(masks)
        return {
            "geo": total_geo / num_blocks,
            "app": total_app / num_blocks,
            "ground": self.lambda_ground * loss_ground,
        }
