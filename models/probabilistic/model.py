"""Reference dependency for the probabilistic Gaussian-JEPA model.

See docs/probabilistic.md for the canonical configuration. The canonical configuration is documented in docs/probabilistic.md.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

from .context import GaussianJEPAContext
from .grounding import GaussianJEPAClassifier
from .gaussian_tokens import token_distance, token_gaussians, token_shape_features, wattn_channels
from utils.logger import print_log

ROT = slice(7, 11)  # unit quaternion (w, x, y, z) in the 14-attribute layout


class ProtoHead(nn.Module):
    """DINO / iBOT-style prototype readout: MLP -> L2-normalised bottleneck -> weight-normalised prototypes (no bias)."""

    def __init__(self, in_dim, k, hidden=1024, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02); nn.init.constant_(m.bias, 0)
        self.protos = nn.Parameter(torch.empty(k, bottleneck))
        trunc_normal_(self.protos, std=0.02)

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=-1) @ F.normalize(self.protos, dim=-1).t()


def _rotate_z(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the xyz columns and the quaternion of Gaussians by an azimuth about z.

    x: [B, ..., 14] in the layout xyz(0:3) opacity(3) scale(4:7) rot(7:11) sh(11:14).
    cos, sin: [B]. Returns a new tensor.
    """
    shape = (-1,) + (1,) * (x.dim() - 2)
    c, s = cos.view(shape), sin.view(shape)
    out = x.clone()
    px, py = x[..., 0], x[..., 1]
    out[..., 0] = c * px - s * py
    out[..., 1] = s * px + c * py
    # q' = q_z * q with q_z = (cos(phi/2), 0, 0, sin(phi/2)); half angles from cos/sin.
    half = torch.atan2(sin, cos).view(shape) / 2
    wz, zz = torch.cos(half), torch.sin(half)
    w, qx, qy, qz = x[..., 7], x[..., 8], x[..., 9], x[..., 10]
    nw = wz * w - zz * qz
    nx = wz * qx - zz * qy
    ny = wz * qy + zz * qx
    nz = wz * qz + zz * w
    q = torch.stack([nw, nx, ny, nz], dim=-1)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)  # dataset convention: w >= 0
    out[..., ROT] = q
    return out


class GaussianJEPA(GaussianJEPAContext):

    def __init__(self, config):
        super().__init__(config)
        if self.num_context_masks != 1 or self.cross_realization:
            raise ValueError("GaussianJEPA requires a single context mask and realization")
        self.query_jitter = float(getattr(config, "query_jitter", 0.0))
        self.orbit_prob = float(getattr(config, "orbit_prob", 0.0))
        self.ctx_pred_weight = float(getattr(config, "ctx_pred_weight", 0.0))
        self.mid_layer = int(getattr(config, "mid_layer", 0))
        self.mid_weight = float(getattr(config, "mid_weight", 0.0))
        if self.mid_layer > 0:
            self.pred_mid_out = nn.Linear(self.pred_dim, self.trans_dim)
            trunc_normal_(self.pred_mid_out.weight, std=0.02); nn.init.constant_(self.pred_mid_out.bias, 0)
        self.obj_weight = float(getattr(config, "obj_weight", 0.0))
        if self.obj_weight > 0:
            self.obj_query = nn.Parameter(torch.zeros(1, 1, self.pred_dim))
            self.obj_pos = nn.Parameter(torch.zeros(1, 1, self.pred_dim))
            self.pred_obj_out = nn.Linear(self.pred_dim, self.trans_dim)
            trunc_normal_(self.obj_query, std=0.02); trunc_normal_(self.obj_pos, std=0.02)
            trunc_normal_(self.pred_obj_out.weight, std=0.02); nn.init.constant_(self.pred_obj_out.bias, 0)
        self.gauss_pred = bool(getattr(config, "gauss_pred", False))
        self.nll_beta = float(getattr(config, "nll_beta", 0.5))
        if self.gauss_pred:
            # Zero init: sigma^2 = 1 at the start.
            self.pred_geo_logvar = nn.Linear(self.pred_dim, 1)
            self.pred_app_logvar = nn.Linear(self.pred_dim, 1)
            for m in (self.pred_geo_logvar, self.pred_app_logvar):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.target_topk = int(getattr(config, "target_topk", 0))
        self.ctx_dist_weight = bool(getattr(config, "ctx_dist_weight", False))
        self.ctx_warmup_steps = int(getattr(config, "ctx_warmup_steps", 0))
        if self.ctx_warmup_steps > 0:
            self.register_buffer("ctx_step", torch.zeros((), dtype=torch.long))
        self.obj_reg_weight = float(getattr(config, "obj_reg_weight", 0.0))
        self.dual_soft_weight = float(getattr(config, "dual_soft_weight", 0.0))
        self.dual_soft_topk = int(getattr(config, "dual_soft_topk", 6))
        if self.dual_soft_weight > 0:
            if self.target_topk > 0:
                raise ValueError("dual_soft_weight keeps the final-layer targets; set target_topk: 0")
            self.pred_soft_out = nn.Linear(self.pred_dim, self.trans_dim)
            trunc_normal_(self.pred_soft_out.weight, std=0.02); nn.init.constant_(self.pred_soft_out.bias, 0)
            if self.gauss_pred:
                self.pred_soft_logvar = nn.Linear(self.pred_dim, 1)
                nn.init.zeros_(self.pred_soft_logvar.weight); nn.init.zeros_(self.pred_soft_logvar.bias)
        # Created after the soft head, so that O2's parameters are initialised identically.
        self.deep_levels = [int(l) for l in getattr(config, "deep_levels", [])]
        self.deep_weight = float(getattr(config, "deep_weight", 1.0))
        if self.deep_levels:
            if self.dual_soft_weight <= 0:
                raise ValueError("deep_levels builds on the dual (sharp + soft) target pass; set dual_soft_weight > 0")
            if not all(1 <= l < config.transformer_config.depth for l in self.deep_levels):
                raise ValueError(f"deep_levels must lie in [1, depth): {self.deep_levels}")
            self.pred_deep_out = nn.ModuleList(nn.Linear(self.pred_dim, self.trans_dim) for _ in self.deep_levels)
            for m in self.pred_deep_out:
                trunc_normal_(m.weight, std=0.02); nn.init.constant_(m.bias, 0)
            if self.gauss_pred:
                self.pred_deep_logvar = nn.ModuleList(nn.Linear(self.pred_dim, 1) for _ in self.deep_levels)
                for m in self.pred_deep_logvar:
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.wattn = str(getattr(config, "wattn", "none"))
        self.wattn_init = float(getattr(config, "wattn_init", 0.1))
        if self.wattn not in ("none", "w2", "euclid", "shape"):
            raise ValueError(f"wattn must be none, w2, euclid or shape: {self.wattn}")
        self.gauss_pe = bool(getattr(config, "gauss_pe", False))
        self.part_weight = float(getattr(config, "part_weight", 0.0))
        self.sigma_mask_beta = float(getattr(config, "sigma_mask_beta", 0.0))
        self.sigma_mask_start = int(getattr(config, "sigma_mask_start", 2000))
        if self.sigma_mask_beta > 0:
            if not self.gauss_pred:
                raise ValueError("sigma_mask_beta needs the Gaussian predictor (gauss_pred: true)")
            self.register_buffer("sigma_step", torch.zeros((), dtype=torch.long))
        self.proto_tok_weight = float(getattr(config, "proto_tok_weight", 0.0))
        self.proto_obj_weight = float(getattr(config, "proto_obj_weight", 0.0))
        self.proto_k = int(getattr(config, "proto_k", 1024))
        self.proto_t_teacher, self.proto_t_student, self.proto_center_m = 0.04, 0.1, 0.9
        if self.proto_tok_weight > 0:
            self.pred_proto_in = nn.Linear(self.pred_dim, self.trans_dim)
            trunc_normal_(self.pred_proto_in.weight, std=0.02); nn.init.constant_(self.pred_proto_in.bias, 0)
            self.proto_tok = ProtoHead(self.trans_dim, self.proto_k)
            self.proto_tok_t = copy.deepcopy(self.proto_tok).requires_grad_(False)
            self.register_buffer("proto_tok_center", torch.zeros(self.proto_k))
        if self.proto_obj_weight > 0:
            self.proto_obj = ProtoHead(2 * self.trans_dim, self.proto_k)
            self.proto_obj_t = copy.deepcopy(self.proto_obj).requires_grad_(False)
            self.register_buffer("proto_obj_center", torch.zeros(self.proto_k))
        if self.proto_tok_weight > 0 or self.proto_obj_weight > 0:
            self.register_buffer("proto_step", torch.zeros((), dtype=torch.long))
        self.no_target_proj = bool(getattr(config, "no_target_proj", False))
        self.ground_cross = bool(getattr(config, "ground_cross", True))
        if self.no_target_proj and float(getattr(config, "ctx_pred_weight", 0.0)) > 0:
            raise ValueError("no_target_proj is not implemented together with the context loss")
        self.attr_asym = bool(getattr(config, "attr_asym", False))
        self.block_weight = str(getattr(config, "block_weight", "mean"))
        if self.block_weight not in ("mean", "tokens"):
            raise ValueError(f"block_weight must be mean or tokens, got {self.block_weight}")
        self.teacher_drop_path = bool(getattr(config, "teacher_drop_path", True))
        if not self.teacher_drop_path:
            for m in self.teacher_encoder.modules():
                if isinstance(m, DropPath):
                    m.drop_prob = 0.0
        if self.target_topk > 0 and (self.attr_asym or self.target_topk > config.transformer_config.depth):
            raise ValueError("target_topk needs attr_asym off and target_topk <= encoder depth")
        if self.attr_asym and list(config.attribute) != ["xyz", "opacity", "scale", "rotation", "sh"]:
            raise ValueError("attr_asym needs the full 14-attribute layout")
        if self.pos_feature_dim[:3] != [0, 1, 2]:
            raise ValueError("GaussianJEPA expects xyz as the first positional features")
        if self.orbit_prob > 0:
            if list(config.attribute) != ["xyz", "opacity", "scale", "rotation", "sh"]:
                raise ValueError("orbit_prob needs the full 14-attribute layout")
            # Created only when used, so the switched-off model has the parent's
            # parameters and random-number order.
            self.action_embed = nn.Sequential(
                nn.Linear(2, self.pred_dim), nn.GELU(), nn.Linear(self.pred_dim, self.pred_dim)
            )
            for m in self.action_embed:
                if isinstance(m, nn.Linear):
                    trunc_normal_(m.weight, std=0.02)
                    nn.init.constant_(m.bias, 0)
        if self.wattn != "none" or self.gauss_pe:
            unsupported = dict(attr_asym=self.attr_asym, target_topk=self.target_topk, mid_layer=self.mid_layer,
                               orbit_prob=self.orbit_prob, no_dual_soft=self.dual_soft_weight <= 0)
            if any(unsupported.values()):
                raise ValueError(f"wattn / gauss_pe are implemented for the O2 target pass only: {unsupported}")
        if self.wattn != "none":
            depth, heads = len(self.JEPA_encoder.blocks.blocks), self.JEPA_encoder.num_heads
            chans = wattn_channels(self.wattn)
            g0 = math.log(math.expm1(self.wattn_init))                     # softplus(g0) = wattn_init
            # Registered last on both encoders, so the EMA zip over parameters stays aligned.
            for enc, grad in ((self.JEPA_encoder, True), (self.teacher_encoder, False)):
                enc.register_parameter("wattn_gamma",
                                       nn.Parameter(torch.full((depth, heads, chans), g0), requires_grad=grad))
        if self.gauss_pe:
            shape_embed = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, self.trans_dim))
            nn.init.zeros_(shape_embed[2].weight); nn.init.zeros_(shape_embed[2].bias)
            self.JEPA_encoder.add_module("shape_embed", shape_embed)
            self.teacher_encoder.add_module("shape_embed", copy.deepcopy(shape_embed).requires_grad_(False))
        if self.part_weight > 0:
            self.pred_part_out = nn.Linear(self.pred_dim, self.trans_dim)
            trunc_normal_(self.pred_part_out.weight, std=0.02); nn.init.constant_(self.pred_part_out.bias, 0)
            if self.gauss_pred:
                self.pred_part_logvar = nn.Linear(self.pred_dim, 1)
                nn.init.zeros_(self.pred_part_logvar.weight); nn.init.zeros_(self.pred_part_logvar.bias)
        print_log(
            f"[GaussianJEPA] query_jitter={self.query_jitter}, orbit_prob={self.orbit_prob}, "
            f"ctx_pred_weight={self.ctx_pred_weight}, attr_asym={self.attr_asym}, "
            f"block_weight={self.block_weight}, teacher_drop_path={self.teacher_drop_path}, "
            f"mid_layer={self.mid_layer}, mid_weight={self.mid_weight}, obj_weight={self.obj_weight}, "
            f"gauss_pred={self.gauss_pred}, nll_beta={self.nll_beta}, target_topk={self.target_topk}, "
            f"ctx_dist_weight={self.ctx_dist_weight}, ctx_warmup_steps={self.ctx_warmup_steps}, "
            f"obj_reg_weight={self.obj_reg_weight}, dual_soft_weight={self.dual_soft_weight}, "
            f"dual_soft_topk={self.dual_soft_topk}, deep_levels={self.deep_levels}, deep_weight={self.deep_weight}, "
            f"proto_tok_weight={self.proto_tok_weight}, proto_obj_weight={self.proto_obj_weight}, proto_k={self.proto_k}, "
            f"no_target_proj={self.no_target_proj}, ground_cross={self.ground_cross}, "
            f"wattn={self.wattn}, wattn_init={self.wattn_init}, gauss_pe={self.gauss_pe}, part_weight={self.part_weight}, "
            f"sigma_mask_beta={self.sigma_mask_beta}, sigma_mask_start={self.sigma_mask_start}",
            logger="GaussianJEPA",
        )

    def _wbias(self, enc, D, layer):
        """Attention-logit bias of one encoder layer from distance channels D [B, C, N, N] -> [B, heads, N, N]."""
        return -torch.einsum("hc,bcij->bhij", F.softplus(enc.wattn_gamma[layer]), D)

    def _context_tokens(self, neighborhood, center, union_mask, D=None, feat=None):
        """Student encoding of the visible tokens; with D, every layer gets the Gaussian-token attention bias; with
        feat (token shape features), the positional embedding adds shape_embed(feat)."""
        enc = self.JEPA_encoder
        if D is None and feat is None:
            return enc.forward_context(neighborhood, center, union_mask)
        tok = enc.encoder(neighborhood)
        B, G, C = tok.shape
        keep = ~union_mask
        x = tok[keep].reshape(B, -1, C)
        n = x.shape[1]
        pos = enc.pos_embed(center[keep].reshape(B, n, center.shape[-1]))
        if feat is not None:
            pos = pos + enc.shape_embed(feat[keep].reshape(B, n, feat.shape[-1]))
        Dc = None
        if D is not None:
            idx = keep.nonzero()[:, 1].reshape(B, n)
            Dc = D.gather(2, idx[:, None, :, None].expand(-1, D.shape[1], -1, G))
            Dc = Dc.gather(3, idx[:, None, None, :].expand(-1, D.shape[1], n, -1))
        for layer, block in enumerate(enc.blocks.blocks):
            x = block(x + pos, None if Dc is None else self._wbias(enc, Dc, layer))
        return enc.norm(x)

    @torch.no_grad()
    def _sigma_map(self, neighborhood, center_pos, D=None, feat=None):
        """Predictor log-variance (geo + app) of every token from two complementary random half-splits [B, G]."""
        mods = (self.JEPA_encoder, self.predictor, self.pred_input_proj, self.predictor_pos_embed)
        flags = [m.training for m in mods]
        for m in mods:
            m.eval()
        B, G, P = center_pos.shape
        half = torch.rand(B, G, device=center_pos.device).argsort(-1).argsort(-1) < G // 2
        score = center_pos.new_zeros(B, G)
        for hid in (half, ~half):
            n_t = int(hid.sum(1)[0])
            x_ctx = self.pred_input_proj(self._context_tokens(neighborhood, center_pos, hid, D, feat))
            pos_ctx = self.predictor_pos_embed(center_pos[~hid].reshape(B, -1, P))
            pos_tgt = self.predictor_pos_embed(center_pos[hid].reshape(B, n_t, P))
            q = self.query_token.expand(B, n_t, -1)
            x_pred = self.predictor(torch.cat([x_ctx, q], 1), torch.cat([pos_ctx, pos_tgt], 1), n_t)
            score[hid] = (self.pred_geo_logvar(x_pred) + self.pred_app_logvar(x_pred)).reshape(-1)
        for m, f in zip(mods, flags):
            m.train(f)
        return score

    def _rank_blocks(self, center_pos, score, beta):
        """O2's multi-scale blocks (large to small, nearest-centre growth) with anchors drawn by exp(beta * rank)."""
        B, G, _ = center_pos.shape
        dev = center_pos.device
        r = score.argsort(-1).argsort(-1).float() / max(G - 1, 1)
        weight = torch.exp(beta * r)
        pts = center_pos[..., :3]
        available = torch.ones(B, G, device=dev)
        masks = []
        for per_mask_num in self.mask_sampler.target_sizes:
            anchor = torch.multinomial(available * weight, 1).squeeze(-1)
            dist = torch.norm(pts - pts[torch.arange(B, device=dev), anchor].unsqueeze(1), dim=-1)
            dist = dist + (1.0 - available) * 1e9
            mask_t = torch.zeros(B, G, dtype=torch.bool, device=dev)
            mask_t.scatter_(1, dist.argsort(-1)[:, :per_mask_num], True)
            available = available * (~mask_t).float()
            masks.append(mask_t)
        return masks, torch.stack(masks, 0).any(0)

    def _jitter_targets(self, pos_tgt, neighborhood, mask_i, batch_size, num_target):
        """Sample target query positions from N(centre, jitter^2 * Sigma_group)."""
        off = neighborhood[mask_i][..., :3]                         # [B*T, S, 3], relative to centre
        off = off - off.mean(dim=1, keepdim=True)
        w = torch.randn(off.shape[:2], device=off.device, dtype=off.dtype)
        # sum_s w_s * off_s / sqrt(S) has covariance Sigma_group (1/S normalisation).
        noise = torch.einsum("ns,nsc->nc", w, off) / math.sqrt(off.size(1))
        noise = noise.reshape(batch_size, num_target, 3) * self.query_jitter
        pos_tgt = pos_tgt.clone()
        pos_tgt[..., :3] = pos_tgt[..., :3] + noise
        return pos_tgt

    def _beta_nll(self, mu, logvar, tgt, weight=None):
        """beta-NLL of tgt under N(mu, exp(logvar) I); mu, tgt [B, T, D], logvar [B, T, 1], weight [B, T]."""
        logvar = logvar.clamp(-7.0, 7.0)
        err = (mu - tgt).pow(2).mean(dim=-1, keepdim=True)
        nll = 0.5 * (err * torch.exp(-logvar) + logvar)
        if self.nll_beta > 0:
            nll = nll * torch.exp(logvar.detach() * self.nll_beta)
        if weight is not None:
            nll = nll * weight.unsqueeze(-1)
        return nll.mean()

    @torch.no_grad()
    def _topk_target(self, neighborhood, center, k, return_final=False, levels=(), D=None, feat=None):
        """LN(mean of LN(h_j)) over the last k teacher blocks (one teacher pass); optionally also the final
        normed output, which equals teacher_encoder.forward_all, and LN(h_l) for the 1-based layers in ``levels``."""
        enc = self.teacher_encoder
        x, pos = enc.encoder(neighborhood), enc.pos_embed(center)
        if feat is not None:
            pos = pos + enc.shape_embed(feat)
        blocks = enc.blocks.blocks
        acc, deep = None, {}
        for i, block in enumerate(blocks):
            x = block(x + pos, None if D is None else self._wbias(enc, D, i))
            if i + 1 in levels:
                deep[i + 1] = F.layer_norm(x, x.shape[-1:])
            if i >= len(blocks) - k:
                h = F.layer_norm(x, x.shape[-1:])
                acc = h if acc is None else acc + h
        acc = acc / k
        soft = F.layer_norm(acc, acc.shape[-1:])
        if levels:
            return enc.norm(x), soft, [deep[l] for l in levels]
        return (enc.norm(x), soft) if return_final else soft

    @torch.no_grad()
    def _ctx_weights(self, pos, union_mask, batch_size, num_ctx):
        """1 / sqrt(max(1, d_min / d0)) per visible token (V-JEPA 2.1 distance weighting), [B, N_ctx]."""
        xyz = pos[..., :3]
        vis = xyz[~union_mask].reshape(batch_size, num_ctx, 3)
        hid = xyz[union_mask].reshape(batch_size, -1, 3)
        d_min = torch.cdist(vis, hid).min(dim=-1).values
        d_all = torch.cdist(xyz, xyz)
        d_all.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        d0 = d_all.min(dim=-1).values.median(dim=-1, keepdim=True).values
        return (d_min / d0.clamp_min(1e-6)).clamp_min(1.0).rsqrt()

    @torch.no_grad()
    def _update_teacher(self, momentum: float = 0.996):
        super()._update_teacher(momentum)
        for s_name, t_name in (("proto_tok", "proto_tok_t"), ("proto_obj", "proto_obj_t")):
            if hasattr(self, s_name):
                for s_p, t_p in zip(getattr(self, s_name).parameters(), getattr(self, t_name).parameters()):
                    t_p.data.mul_(momentum).add_(s_p.data, alpha=1.0 - momentum)

    def _proto_loss(self, student_logits, teacher_logits, center_name):
        """Cross-entropy between the sharpened, centred teacher assignment and the student assignment; updates the
        centre. Inputs [N, K]."""
        center = getattr(self, center_name)
        with torch.no_grad():
            p_t = F.softmax((teacher_logits - center) / self.proto_t_teacher, dim=-1)
            if self.training:
                center.mul_(self.proto_center_m).add_(teacher_logits.mean(0), alpha=1 - self.proto_center_m)
        loss = -(p_t * F.log_softmax(student_logits / self.proto_t_student, dim=-1)).sum(-1).mean()
        return loss, p_t

    @staticmethod
    def _perplexity(p):
        """exp(entropy) of the mean assignment: how many prototypes are effectively used."""
        m = p.mean(0).clamp_min(1e-12)
        return torch.exp(-(m * m.log()).sum()).item()

    def _predict(self, x_full, pos_full):
        """TransformerDecoder.forward without dropping the context outputs."""
        x = x_full
        for block in self.predictor.blocks:
            x = block(x + pos_full)
        return self.predictor.head(self.predictor.norm(x))

    def forward(self, pts, noaug=False, **kwargs):
        neighborhood, center = self.group_divider(pts)
        center_pos = center[..., self.pos_feature_dim]
        D = feat = None
        if self.wattn != "none" or self.gauss_pe:
            mu, cov = token_gaussians(neighborhood, center[..., :3])
            if self.wattn != "none":
                D = token_distance(mu, cov, self.wattn)
            if self.gauss_pe:
                feat = token_shape_features(cov)
        batch_size = center_pos.size(0)
        pos_dim = len(self.pos_feature_dim)

        # Student frame (A2): rotate a random subset of objects about z.
        act = None
        nbh_s, pos_s = neighborhood, center_pos
        if self.orbit_prob > 0 and self.training and not noaug:
            phi = torch.rand(batch_size, device=pts.device) * (2 * math.pi)
            phi = phi * (torch.rand(batch_size, device=pts.device) < self.orbit_prob)
            cos, sin = torch.cos(phi), torch.sin(phi)
            # Group offsets rotate like positions; quaternions rotate with the object.
            nbh_s = _rotate_z(neighborhood, cos, sin)
            pos_s = _rotate_z(center, cos, sin)[..., self.pos_feature_dim]
            act = self.action_embed(torch.stack([sin, cos], dim=-1))[:, None]  # [B, 1, D]

        if self.sigma_mask_beta > 0 and self.training and not noaug:
            self.sigma_step += 1
        if self.sigma_mask_beta > 0 and self.training and not noaug and int(self.sigma_step) > self.sigma_mask_start:
            masks, union_mask = self._rank_blocks(pos_s, self._sigma_map(nbh_s, pos_s, D, feat), self.sigma_mask_beta)
        else:
            masks, union_mask = self.mask_sampler(center_pos, noaug=noaug)
        x_ctx = self._context_tokens(nbh_s, pos_s, union_mask, D, feat)
        pos_ctx = pos_s[~union_mask].reshape(batch_size, -1, pos_dim)
        pred_pos_ctx = self.predictor_pos_embed(pos_ctx)
        x_ctx_proj = self.pred_input_proj(x_ctx)
        num_ctx = x_ctx_proj.size(1)
        with torch.no_grad():
            if self.attr_asym:
                # Zero is the neutral value of the normalised opacity / scale / SH channels;
                # rotation gets the identity quaternion.
                nbh_geo = neighborhood.clone(); nbh_geo[..., 3] = 0.0; nbh_geo[..., 11:14] = 0.0
                nbh_app = neighborhood.clone(); nbh_app[..., 4:7] = 0.0; nbh_app[..., 7:11] = 0.0; nbh_app[..., 7] = 1.0
                x_geo_all = self.teacher_encoder.forward_all(nbh_geo, center_pos)
                x_app_all = self.teacher_encoder.forward_all(nbh_app, center_pos)
            elif self.target_topk > 0:
                x_geo_all = x_app_all = self._topk_target(neighborhood, center_pos, self.target_topk)
            elif self.dual_soft_weight > 0 and self.deep_levels:
                x_geo_all, x_soft_all, x_deep_all = self._topk_target(
                    neighborhood, center_pos, self.dual_soft_topk, levels=tuple(self.deep_levels), D=D, feat=feat)
                x_app_all = x_geo_all
            elif self.dual_soft_weight > 0:
                x_geo_all, x_soft_all = self._topk_target(
                    neighborhood, center_pos, self.dual_soft_topk, return_final=True, D=D, feat=feat)
                x_app_all = x_geo_all
            else:
                x_geo_all = x_app_all = self.teacher_encoder.forward_all(neighborhood, center_pos)
            if self.mid_layer > 0:
                x_mid_all = self.teacher_encoder.forward_layer(neighborhood, center_pos, self.mid_layer)
                x_mid_all = F.layer_norm(x_mid_all, x_mid_all.shape[-1:])
        x_tgt_all = x_geo_all
        total_mid = x_tgt_all.new_zeros(())
        total_soft = x_tgt_all.new_zeros(())
        total_deep = x_tgt_all.new_zeros(())
        total_ptok = x_tgt_all.new_zeros(())
        total_part = x_tgt_all.new_zeros(())
        ptok_targets = []

        if self.obj_weight > 0:
            # C1: amodal object latent from the visible context only.
            with torch.no_grad():
                tgt_obj = x_tgt_all.mean(dim=1)
                tgt_obj = F.layer_norm(tgt_obj, tgt_obj.shape[-1:])
            x_obj = torch.cat([x_ctx_proj, self.obj_query.expand(batch_size, -1, -1)], dim=1)
            pos_obj = torch.cat([pred_pos_ctx, self.obj_pos.expand(batch_size, -1, -1)], dim=1)
            pred_obj = self.pred_obj_out(self.predictor(x_obj, pos_obj, 1)[:, 0])
            loss_obj = F.smooth_l1_loss(pred_obj, tgt_obj)

        if self.ctx_pred_weight > 0:
            C = x_tgt_all.size(-1)
            with torch.no_grad():
                ctx_geo = self.teacher_geo_proj(x_geo_all[~union_mask].reshape(batch_size, num_ctx, C))
                ctx_app = self.teacher_app_proj(x_app_all[~union_mask].reshape(batch_size, num_ctx, C))
            ctx_geo = F.layer_norm(ctx_geo, ctx_geo.shape[-1:])
            ctx_app = F.layer_norm(ctx_app, ctx_app.shape[-1:])
            total_ctx = x_tgt_all.new_zeros(())
            ctx_w = self._ctx_weights(pos_s, union_mask, batch_size, num_ctx) if self.ctx_dist_weight else None

        total_geo = x_tgt_all.new_zeros(())
        total_app = x_tgt_all.new_zeros(())
        geo_list, app_list = [], []
        num_blocks = 0
        jitter = self.query_jitter > 0 and self.training and not noaug

        for mask_i in masks:
            num_target = int(mask_i.sum(dim=1)[0].item())
            C = x_tgt_all.size(-1)
            if self.no_target_proj:
                tgt_geo = x_geo_all[mask_i].reshape(batch_size, num_target, C)
                tgt_geo = F.layer_norm(tgt_geo, tgt_geo.shape[-1:])
            else:
                x_tgt_geo = self.teacher_geo_proj(x_geo_all[mask_i].reshape(batch_size, num_target, C))
                x_tgt_app = self.teacher_app_proj(x_app_all[mask_i].reshape(batch_size, num_target, C))
                geo_list.append(x_tgt_geo)
                app_list.append(x_tgt_app)
                tgt_geo = F.layer_norm(x_tgt_geo.detach(), x_tgt_geo.shape[-1:])
                tgt_app = F.layer_norm(x_tgt_app.detach(), x_tgt_app.shape[-1:])

            pos_tgt = pos_s[mask_i].reshape(batch_size, num_target, pos_dim)
            if jitter:
                pos_tgt = self._jitter_targets(pos_tgt, nbh_s, mask_i, batch_size, num_target)
            pred_pos_tgt = self.predictor_pos_embed(pos_tgt)
            queries = self.query_token.expand(batch_size, num_target, -1)
            if act is not None:
                queries = queries + act
            x_full = torch.cat([x_ctx_proj, queries], dim=1)
            pos_full = torch.cat([pred_pos_ctx, pred_pos_tgt], dim=1)

            if self.ctx_pred_weight > 0:
                out = self._predict(x_full, pos_full)
                x_pred, x_pred_ctx = out[:, -num_target:], out[:, :num_ctx]
                if self.gauss_pred:
                    total_ctx = total_ctx + self._beta_nll(
                        self.pred_geo_out(x_pred_ctx), self.pred_geo_logvar(x_pred_ctx), ctx_geo, ctx_w) \
                        + self._beta_nll(
                        self.pred_app_out(x_pred_ctx), self.pred_app_logvar(x_pred_ctx), ctx_app, ctx_w)
                elif ctx_w is not None:
                    wl = lambda a, b: (F.smooth_l1_loss(a, b, reduction="none").mean(-1) * ctx_w).mean()
                    total_ctx = total_ctx + wl(self.pred_geo_out(x_pred_ctx), ctx_geo) \
                        + wl(self.pred_app_out(x_pred_ctx), ctx_app)
                else:
                    total_ctx = total_ctx + F.smooth_l1_loss(self.pred_geo_out(x_pred_ctx), ctx_geo) \
                        + F.smooth_l1_loss(self.pred_app_out(x_pred_ctx), ctx_app)
            else:
                x_pred = self.predictor(x_full, pos_full, num_target)

            w = 1.0 if self.block_weight == "mean" else num_target / float(sum(self.target_sizes))
            if self.no_target_proj:
                if self.gauss_pred:
                    total_geo = total_geo + w * self._beta_nll(
                        self.pred_geo_out(x_pred), self.pred_geo_logvar(x_pred), tgt_geo)
                else:
                    total_geo = total_geo + w * F.smooth_l1_loss(self.pred_geo_out(x_pred), tgt_geo)
            elif self.gauss_pred:
                total_geo = total_geo + w * self._beta_nll(
                    self.pred_geo_out(x_pred), self.pred_geo_logvar(x_pred), tgt_geo)
                total_app = total_app + w * self._beta_nll(
                    self.pred_app_out(x_pred), self.pred_app_logvar(x_pred), tgt_app)
            else:
                total_geo = total_geo + w * F.smooth_l1_loss(self.pred_geo_out(x_pred), tgt_geo)
                total_app = total_app + w * F.smooth_l1_loss(self.pred_app_out(x_pred), tgt_app)
            if self.proto_tok_weight > 0:
                with torch.no_grad():
                    t_logits = self.proto_tok_t(x_tgt_all[mask_i].reshape(-1, x_tgt_all.size(-1)))
                s_logits = self.proto_tok(self.pred_proto_in(x_pred).reshape(-1, x_tgt_all.size(-1)))
                l_ptok, p_t = self._proto_loss(s_logits, t_logits, "proto_tok_center")
                total_ptok = total_ptok + w * l_ptok
                ptok_targets.append(p_t)
            if self.dual_soft_weight > 0:
                tgt_soft = x_soft_all[mask_i].reshape(batch_size, num_target, -1)
                if self.gauss_pred:
                    total_soft = total_soft + w * self._beta_nll(
                        self.pred_soft_out(x_pred), self.pred_soft_logvar(x_pred), tgt_soft)
                else:
                    total_soft = total_soft + w * F.smooth_l1_loss(self.pred_soft_out(x_pred), tgt_soft)
                for j, x_lvl in enumerate(x_deep_all if self.deep_levels else []):
                    tgt_lvl = x_lvl[mask_i].reshape(batch_size, num_target, -1)
                    if self.gauss_pred:
                        total_deep = total_deep + w * self._beta_nll(
                            self.pred_deep_out[j](x_pred), self.pred_deep_logvar[j](x_pred), tgt_lvl)
                    else:
                        total_deep = total_deep + w * F.smooth_l1_loss(self.pred_deep_out[j](x_pred), tgt_lvl)
            if self.part_weight > 0:
                with torch.no_grad():
                    tgt_part = x_tgt_all[mask_i].reshape(batch_size, num_target, -1).mean(1, keepdim=True)
                    tgt_part = F.layer_norm(tgt_part, tgt_part.shape[-1:])
                x_part = x_pred.mean(1, keepdim=True)
                if self.gauss_pred:
                    total_part = total_part + w * self._beta_nll(
                        self.pred_part_out(x_part), self.pred_part_logvar(x_part), tgt_part)
                else:
                    total_part = total_part + w * F.smooth_l1_loss(self.pred_part_out(x_part), tgt_part)
            if self.mid_layer > 0:
                tgt_mid = x_mid_all[mask_i].reshape(batch_size, num_target, -1)
                total_mid = total_mid + w * F.smooth_l1_loss(self.pred_mid_out(x_pred), tgt_mid)
            num_blocks += 1

        denom = num_blocks if self.block_weight == "mean" else 1
        if self.no_target_proj:
            losses = {"geo": total_geo / denom}
        elif self.ground_cross:
            losses = {
                "geo": total_geo / denom,
                "app": total_app / denom,
                "ground": self.lambda_ground * self.grounding(geo_list, app_list),
            }
        else:
            g, a = torch.cat(geo_list, 1), torch.cat(app_list, 1)
            losses = {
                "geo": total_geo / denom,
                "app": total_app / denom,
                "ground": self.lambda_ground * (self.grounding._visreg(g.reshape(-1, g.size(-1)))
                                                + self.grounding._visreg(a.reshape(-1, a.size(-1)))),
            }
        if self.mid_layer > 0:
            losses["mid"] = self.mid_weight * total_mid / denom
        if self.dual_soft_weight > 0:
            losses["soft"] = self.dual_soft_weight * total_soft / denom
        if self.part_weight > 0:
            losses["part"] = self.part_weight * total_part / denom
        if self.deep_levels:
            losses["deep"] = self.deep_weight * total_deep / denom
        if self.proto_tok_weight > 0:
            losses["ptok"] = self.proto_tok_weight * total_ptok / denom
        if self.proto_obj_weight > 0:
            with torch.no_grad():
                t_obj = self.proto_obj_t(torch.cat([x_tgt_all.max(1).values, x_tgt_all.mean(1)], -1))
            s_obj = self.proto_obj(torch.cat([x_ctx.max(1).values, x_ctx.mean(1)], -1))
            l_pobj, p_obj = self._proto_loss(s_obj, t_obj, "proto_obj_center")
            losses["pobj"] = self.proto_obj_weight * l_pobj
        if hasattr(self, "proto_step") and self.training:
            if int(self.proto_step) % 200 == 0:
                msg = [f"step {int(self.proto_step)}"]
                if ptok_targets:
                    msg.append(f"token prototype perplexity {self._perplexity(torch.cat(ptok_targets)):.1f}")
                if self.proto_obj_weight > 0:
                    msg.append(f"object prototype perplexity {self._perplexity(p_obj):.1f}")
                print_log("[GaussianJEPA prototypes] " + ", ".join(msg) + f" of {self.proto_k}", logger="GaussianJEPA")
            self.proto_step += 1
        if self.obj_reg_weight > 0:
            # Option 1: the pooled object embedding the downstream heads read, here of the student's visible tokens.
            z = torch.cat([x_ctx.max(dim=1).values, x_ctx.mean(dim=1)], dim=-1).float()
            losses["objreg"] = self.obj_reg_weight * self.grounding._visreg(z)
        if self.obj_weight > 0:
            losses["obj"] = self.obj_weight * loss_obj
        if self.ctx_pred_weight > 0:
            ramp = 1.0
            if self.ctx_warmup_steps > 0:
                ramp = min(1.0, self.ctx_step.item() / self.ctx_warmup_steps)
                if self.training:
                    self.ctx_step += 1
            losses["ctx"] = ramp * self.ctx_pred_weight * total_ctx / num_blocks
        return losses


class GaussianJEPAClassifierWithTokenBias(GaussianJEPAClassifier):
    """Classification / probe head for encoders pretrained with Gaussian tokens (``wattn`` and / or ``gauss_pe``): the
    same encoder as GaussianJEPAClassifier, with the pretraining's attention bias in every layer and / or
    its shape term in the positional embedding. ``wattn_gamma`` and ``shape_embed`` load with the other
    JEPA_encoder.* weights (frozen with the encoder for linear / MLP-3 probes). The cls token gets neither. Needs
    GJ_SPLAT_COLUMNS=1 for the raw scale columns."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.wattn = str(getattr(config, "wattn", "none"))
        self.gauss_pe = bool(getattr(config, "gauss_pe", False))
        if self.wattn not in ("none", "w2", "euclid", "shape"):
            raise ValueError(f"wattn must be none, w2, euclid or shape: {self.wattn}")
        if self.wattn == "none" and not self.gauss_pe:
            raise ValueError("GaussTok needs wattn and / or gauss_pe")
        if self.wattn != "none":
            g0 = math.log(math.expm1(float(getattr(config, "wattn_init", 0.1))))
            self.wattn_gamma = nn.Parameter(torch.full((self.depth, self.num_heads, wattn_channels(self.wattn)), g0))
        if self.gauss_pe:
            self.shape_embed = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, self.trans_dim))

    def forward(self, pts):
        neighborhood, center = self.group_divider(pts)
        mu, cov = token_gaussians(neighborhood, center[..., :3])
        D = None
        if self.wattn != "none":
            D = F.pad(token_distance(mu, cov, self.wattn), (1, 0, 1, 0))         # cls row / column: no bias
        tokens = self.encoder(neighborhood)
        cls_tokens = self.cls_token.expand(tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(tokens.size(0), -1, -1)
        pos = self.pos_embed(center[..., self.pos_feature_dim])
        if self.gauss_pe:
            pos = pos + self.shape_embed(token_shape_features(cov))
        x = torch.cat([cls_tokens, tokens], dim=1)
        pos = torch.cat([cls_pos, pos], dim=1)
        for layer, block in enumerate(self.blocks.blocks):
            bias = None if D is None else -torch.einsum("hc,bcij->bhij", F.softplus(self.wattn_gamma[layer]), D)
            x = block(x + pos, bias)
        x = self.norm(x)
        concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
        return self.cls_head_finetune(concat_f)
