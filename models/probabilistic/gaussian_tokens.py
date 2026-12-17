"""Reference dependency for the probabilistic Gaussian-JEPA model.

See docs/probabilistic.md for the canonical configuration. The canonical configuration is documented in docs/probabilistic.md.
"""

import torch
import torch.nn.functional as F

ROT = slice(7, 11)  # unit quaternion (w, x, y, z) in the 14-attribute layout


def _quat_to_rot(q):
    """Unit quaternions (w, x, y, z) [..., 4] -> rotation matrices [..., 3, 3]."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


@torch.no_grad()
def token_gaussians(neighborhood, center_xyz):
    """Moment-matched Gaussian of every token. neighborhood [B, G, S, >=18] (xyz relative to the centre, raw
    scale / radius in columns 14:17), center_xyz [B, G, 3] -> mu [B, G, 3], Sigma [B, G, 3, 3]."""
    if neighborhood.shape[-1] < 18:
        raise ValueError("token Gaussians need the raw scale columns (GJ_SPLAT_COLUMNS=1)")
    rel = neighborhood[..., :3]
    mu_rel = rel.mean(2, keepdim=True)
    d = rel - mu_rel
    spread = torch.einsum("bgsi,bgsj->bgij", d, d) / rel.shape[2]
    R = _quat_to_rot(neighborhood[..., ROT])
    s2 = neighborhood[..., 14:17].clamp_min(0) ** 2
    own = torch.einsum("bgsik,bgsk,bgsjk->bgij", R, s2, R) / rel.shape[2]
    return center_xyz + mu_rel.squeeze(2), own + spread


def bures_sq(cov, chunk=32):
    """Squared Bures distance between all pairs of covariances [B, G, 3, 3] -> [B, G, G]. Objects are processed
    `chunk` at a time: one batched eigvalsh over B * G * G matrices exceeds cusolver's batch limit and the memory
    of a large evaluation batch."""
    cov = cov.double()
    ev, V = torch.linalg.eigh(cov)
    root = V @ torch.diag_embed(ev.clamp_min(0).sqrt()) @ V.transpose(-1, -2)              # Sigma_i^{1/2}
    cross = torch.cat([
        torch.linalg.eigvalsh(r[:, :, None] @ c[:, None] @ r[:, :, None])                  # [b, G, G, 3]
        .clamp_min(0).sqrt().sum(-1)                                                       # tr((.)^{1/2})
        for r, c in zip(root.split(chunk), cov.split(chunk))])
    tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
    return (tr[:, :, None] + tr[:, None, :] - 2 * cross).clamp_min(0).float()


@torch.no_grad()
def token_distance(mu, cov, kind):
    """Distance channels between token Gaussians [B, C, G, G], each divided by its per-object mean over i != j.
    kind "w2": [location |mu_i - mu_j|^2, shape (squared Bures)]; "euclid": [location]; "shape": [shape]."""
    if kind not in ("w2", "euclid", "shape"):
        raise ValueError(f"unknown token distance {kind}")
    chans = []
    if kind in ("w2", "euclid"):
        chans.append(torch.cdist(mu, mu) ** 2)
    if kind in ("w2", "shape"):
        chans.append(bures_sq(cov))
    dist = torch.stack(chans, 1)
    G = dist.shape[-1]
    off = ~torch.eye(G, dtype=torch.bool, device=dist.device)
    return dist / dist[..., off].mean(-1).clamp_min(1e-8)[..., None, None]


def wattn_channels(kind):
    """Number of distance channels of token_distance(kind)."""
    return 2 if kind == "w2" else 1


@torch.no_grad()
def token_shape_features(cov):
    """Scale-and-shape descriptor of every token Gaussian [B, G, 3, 3] -> [B, G, 7]: log of the trace (size) and the
    six upper-triangular entries of Sigma / tr(Sigma) (anisotropy and orientation; invariant to the sign ambiguity
    of eigenvectors)."""
    tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
    iu = torch.triu_indices(3, 3, device=cov.device)
    return torch.cat([tr.log()[..., None], (cov / tr[..., None, None])[..., iu[0], iu[1]]], -1)
