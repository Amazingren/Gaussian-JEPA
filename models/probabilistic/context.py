"""Reference dependency for the probabilistic Gaussian-JEPA model.

See docs/probabilistic.md for the canonical configuration. The canonical configuration is documented in docs/probabilistic.md.
"""

import torch
import torch.nn.functional as F

from .onepass import GaussianJEPAOnePass
from utils.logger import print_log


class GaussianJEPAContext(GaussianJEPAOnePass):
    """Shared-context predictive encoder."""

    def __init__(self, config):
        super().__init__(config)
        self.num_context_masks = int(getattr(config, "num_context_masks", 1))
        self.cross_realization = bool(getattr(config, "cross_realization", False))
        self.realization_points = int(getattr(config, "realization_points", 1024))
        if self.num_context_masks < 1:
            raise ValueError(f"num_context_masks must be >= 1, got {self.num_context_masks}")
        if bool(getattr(config, "tf32", False)):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print_log(
            f"[GaussianJEPA context] num_context_masks={self.num_context_masks}, "
            f"cross_realization={self.cross_realization} "
            f"(realization_points={self.realization_points}), "
            f"predictor_depth={config.transformer_config.decoder_depth}, "
            f"tf32={torch.backends.cuda.matmul.allow_tf32}",
            logger="GaussianJEPAContext",
        )

    def _group_at_centers(self, pts, center):
        """KNN-group ``pts`` around given ``center`` tokens (Group's Gaussian branch)."""
        divider = self.group_divider
        batch_size, num_points, _ = pts.shape
        index = divider.attribute_index
        _, idx = divider.knn(pts[..., index].contiguous(), center[..., index].contiguous())
        idx = idx + torch.arange(batch_size, device=pts.device).view(-1, 1, 1) * num_points
        neighborhood = pts.reshape(batch_size * num_points, -1)[idx.reshape(-1), :]
        neighborhood = neighborhood.reshape(
            batch_size, center.size(1), divider.group_size, -1
        ).contiguous()
        neighborhood[..., :3] = neighborhood[..., :3] - center.unsqueeze(2)[..., :3]
        return neighborhood

    def forward(self, pts, noaug=False, **kwargs):
        if self.cross_realization:
            n = self.realization_points
            if pts.size(1) != 2 * n:
                raise ValueError(
                    f"cross_realization expects 2x{n} input Gaussians, got {pts.size(1)}; "
                    "set npoints: 2048 in the config"
                )
            pts_student, pts_teacher = pts[:, :n].contiguous(), pts[:, n:].contiguous()
        else:
            pts_student = pts_teacher = pts

        neighborhood, center = self.group_divider(pts_student)
        if self.cross_realization:
            neighborhood_teacher = self._group_at_centers(pts_teacher, center)
        else:
            neighborhood_teacher = neighborhood
        center_pos = center[..., self.pos_feature_dim]
        batch_size = center_pos.size(0)
        pos_dim = len(self.pos_feature_dim)

        # Online branch: one context pass per mask set. The EMA branch encodes the
        # full token field once, right after the first context pass, so that with
        # K=1 the random-number order (masks, drop-path) matches the parent exactly.
        mask_sets = []
        x_tgt_all = None
        for k in range(self.num_context_masks):
            masks, union_mask = self.mask_sampler(center_pos, noaug=noaug)
            x_ctx = self.JEPA_encoder.forward_context(neighborhood, center_pos, union_mask)
            pred_pos_ctx = self.predictor_pos_embed(
                center_pos[~union_mask].reshape(batch_size, -1, pos_dim)
            )
            mask_sets.append((masks, self.pred_input_proj(x_ctx), pred_pos_ctx))
            if k == 0:
                with torch.no_grad():
                    x_tgt_all = self.teacher_encoder.forward_all(
                        neighborhood_teacher, center_pos
                    )

        total_geo = x_tgt_all.new_zeros(())
        total_app = x_tgt_all.new_zeros(())
        geo_list: list[torch.Tensor] = []
        app_list: list[torch.Tensor] = []
        num_blocks = 0

        for masks, x_ctx_proj, pred_pos_ctx in mask_sets:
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

                tgt_geo = F.layer_norm(x_tgt_geo.detach(), x_tgt_geo.shape[-1:])
                tgt_app = F.layer_norm(x_tgt_app.detach(), x_tgt_app.shape[-1:])

                pred_pos_tgt = self.predictor_pos_embed(
                    center_pos[mask_i].reshape(batch_size, num_target, pos_dim)
                )
                queries = self.query_token.expand(batch_size, num_target, -1)
                x_full = torch.cat([x_ctx_proj, queries], dim=1)
                pos_full = torch.cat([pred_pos_ctx, pred_pos_tgt], dim=1)
                x_pred = self.predictor(x_full, pos_full, num_target)

                total_geo = total_geo + F.smooth_l1_loss(self.pred_geo_out(x_pred), tgt_geo)
                total_app = total_app + F.smooth_l1_loss(self.pred_app_out(x_pred), tgt_app)
                num_blocks += 1

        loss_ground = self.grounding(geo_list, app_list)
        return {
            "geo": total_geo / num_blocks,
            "app": total_app / num_blocks,
            "ground": self.lambda_ground * loss_ground,
        }
