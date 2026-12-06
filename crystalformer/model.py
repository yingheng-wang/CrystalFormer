"""CrystalFormer: Conformal Crystal Graph Transformer with Robust Encoding of Periodic Invariance.

Implements:
  - HarmonicTripletEmbed: learnable 2D harmonic chart map with scale-invariant discrete Dirichlet
    conformal regularizer R_D (computed during training, skipped at inference).
  - CFConv: unified identity-residual attention convolution shared in form across the bond-angle
    line graph L(G) and atom graph G.
  - PotentialAttnLayer: cell-size-normalized (mean-aggregated) long-range attention over infinite
    lattice sums of Coulomb, London dispersion, and Pauli repulsion potentials.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_scatter import scatter as _ts_scatter

    def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = 0,
                dim_size: Optional[int] = None, reduce: str = "add") -> torch.Tensor:
        return _ts_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
except Exception:
    def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = 0,
                dim_size: Optional[int] = None, reduce: str = "add") -> torch.Tensor:
        if dim_size is None:
            dim_size = int(index.max().item()) + 1 if index.numel() else 0
        shape = list(src.shape)
        shape[dim] = dim_size
        out = src.new_zeros(shape)
        idx = index
        for _ in range(src.dim() - 1):
            idx = idx.unsqueeze(-1)
        out = out.scatter_add(dim, idx.expand_as(src), src)
        if reduce in ("add", "sum"):
            return out
        if reduce == "mean":
            ones = src.new_ones(src.size(dim))
            cnt = src.new_zeros(dim_size).scatter_add(0, index, ones).clamp_min_(1.0)
            shp = [1] * out.dim()
            shp[dim] = dim_size
            return out / cnt.view(shp)
        raise ValueError(f"unsupported reduce={reduce}")


def safe_norm(vec: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(torch.sum(vec * vec, dim=dim, keepdim=keepdim) + eps)


def cosine_cutoff(dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    out = 0.5 * (torch.cos(math.pi * dist / cutoff) + 1.0)
    return out * (dist < cutoff).to(out.dtype)


class GaussianRBF(nn.Module):
    """Gaussian radial basis expansion; handles [N] -> [N, bins] or [N, C] -> [N, C * bins]."""

    def __init__(self, vmin: float, vmax: float, bins: int):
        super().__init__()
        centers = torch.linspace(vmin, vmax, bins)
        self.register_buffer("centers", centers)
        step = float((centers[1] - centers[0]).item()) if bins > 1 else 1.0
        self.gamma = 1.0 / (step * step)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.exp(-self.gamma * (x.unsqueeze(-1) - self.centers) ** 2)
        return out.flatten(-2) if x.dim() > 1 else out


class BesselBasis(nn.Module):
    """Learnable-frequency radial Bessel basis sqrt(2/c) * sin(w_n * d / c) / d."""

    def __init__(self, cutoff: float = 8.0, num_radial: int = 16):
        super().__init__()
        self.cutoff = float(cutoff)
        self.norm = math.sqrt(2.0 / self.cutoff)
        self.freqs = nn.Parameter(math.pi * torch.arange(1, num_radial + 1, dtype=torch.get_default_dtype()))

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        dd = d.clamp_min(1e-4).unsqueeze(-1)
        return self.norm * torch.sin(self.freqs * dd / self.cutoff) / dd


class MaskedBatchNorm1d(nn.Module):
    """BatchNorm1d computed strictly over rows where mask == 1 (torch.compile-friendly, no graph breaks)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.training:
            cnt = mask.sum()
            denom = cnt.clamp_min(1.0)
            mean = (x * mask).sum(dim=0) / denom
            diff = (x - mean) * mask
            var = (diff * diff).sum(dim=0) / denom
            with torch.no_grad():
                unbiased = var * (denom / (denom - 1.0).clamp_min(1.0))
                m = (cnt > 0).to(self.running_mean.dtype) * self.momentum
                self.running_mean.mul_(1.0 - m).add_(mean.to(self.running_mean.dtype) * m)
                self.running_var.mul_(1.0 - m).add_(unbiased.to(self.running_var.dtype) * m)
                self.num_batches_tracked.add_(1)
        else:
            mean = self.running_mean
            var = self.running_var
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class HarmonicMap(nn.Module):
    """Learnable map f: R^2 -> R^d on the intrinsic triangle chart (bias-free last layer: f(p)-f(0))."""

    def __init__(self, dim: int, hidden: int = 64, scale: float = 4.0, legacy_bias: bool = False):
        super().__init__()
        self.scale = float(scale)
        self.lin = nn.Linear(2, dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim, bias=legacy_bias),
        )

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        p = p / self.scale
        return self.lin(p) + self.mlp(p)


def _cot2d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    dot = (u * v).sum(-1)
    cr = (u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]).abs()
    return dot / cr.clamp_min(1e-12)


def _conformal_energy(
    Fa: torch.Tensor,
    Fc: torch.Tensor,
    p_a: torch.Tensor,
    p_c: torch.Tensor,
    w: Optional[torch.Tensor] = None,
    min_sin: float = 1e-3,
) -> torch.Tensor:
    """Normalized discrete Dirichlet conformal distortion R_D = mean_w(1 - A_T / E_D,T) in [0, 1]."""
    if Fa.dtype in (torch.float16, torch.bfloat16):
        Fa, Fc, p_a, p_c = Fa.float(), Fc.float(), p_a.float(), p_c.float()
    pk = torch.zeros_like(p_a)
    cr = (p_a[:, 0] * p_c[:, 1] - p_a[:, 1] * p_c[:, 0]).abs()
    valid = cr > min_sin * p_a.norm(dim=-1) * p_c.norm(dim=-1)
    cot_k = _cot2d(p_a - pk, p_c - pk)
    cot_i = _cot2d(pk - p_a, p_c - p_a)
    cot_j = _cot2d(pk - p_c, p_a - p_c)

    Eij = Fc - Fa
    sq = lambda t: (t * t).sum(-1)
    ED = 0.25 * (cot_k * sq(Eij) + cot_i * sq(Fc) + cot_j * sq(Fa))
    A = 0.5 * torch.sqrt((sq(Fa) * sq(Fc) - (Fa * Fc).sum(-1) ** 2).clamp_min(0.0) + 1e-20)
    D = (1.0 - A / ED.clamp_min(1e-12)).clamp(0.0, 1.0)
    wt = torch.ones_like(D) if w is None else w.to(D.dtype)
    wt = wt * valid.to(D.dtype)
    return (D * wt).sum() / wt.sum().clamp_min(1e-12)


class HarmonicTripletEmbed(nn.Module):
    """Angle-preserving triplet features via the 2D chart harmonic map + Dirichlet regularizer."""

    def __init__(
        self,
        dim: int,
        cos_bins: int = 40,
        conformal_angle_rbf: bool = True,
        legacy_bias: bool = False,
    ):
        super().__init__()
        self.conformal_angle_rbf = conformal_angle_rbf
        self.f = HarmonicMap(dim, legacy_bias=legacy_bias)
        if conformal_angle_rbf:
            self.cos_rbf = GaussianRBF(-1.0, 1.0, cos_bins)
            self.proj = nn.Sequential(
                nn.Linear(3 * dim + cos_bins, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
        else:
            self.cos_rbf = None
            self.proj = nn.Linear(3 * dim, dim)

    def forward(
        self,
        edge_vec: torch.Tensor,
        edge_len: torch.Tensor,
        ea: torch.Tensor,
        ec: torch.Tensor,
        w: Optional[torch.Tensor] = None,
        compute_dirichlet: bool = True,
    ):
        u = edge_vec[ea]
        c = edge_vec[ec]
        la = edge_len[ea]
        lc = edge_len[ec]
        denom = la * lc
        cos_t = (u * c).sum(-1) / denom
        sin_t = safe_norm(torch.cross(u, c, dim=-1)) / denom
        p_c = torch.stack([lc * cos_t, lc * sin_t], dim=-1)

        F0 = self.f(edge_len.new_zeros(1, 2))
        pe = torch.stack([edge_len, torch.zeros_like(edge_len)], dim=-1)
        Fa = (self.f(pe) - F0)[ea]
        Fc = self.f(p_c) - F0

        if compute_dirichlet:
            p_a = torch.stack([la, torch.zeros_like(la)], dim=-1)
            D = _conformal_energy(Fa, Fc, p_a, p_c, w)
        else:
            D = edge_len.new_zeros(())

        if self.conformal_angle_rbf:
            cos_img = (Fa * Fc).sum(-1) / (safe_norm(Fa) * safe_norm(Fc))
            ang = self.cos_rbf(cos_img.clamp(-1.0, 1.0))
            t = self.proj(torch.cat([Fa, Fc, Fa * Fc, ang], dim=-1))
        else:
            t = self.proj(torch.cat([Fa, Fc, Fa * Fc], dim=-1))
        return t, D


class CFConv(nn.Module):
    """CrystalFormer triple-concat attention convolution with optional edge update."""

    def __init__(
        self,
        dim: int,
        heads: int = 4,
        update_edge: bool = True,
        identity_skip: bool = True,
        norm_aggr: bool = False,
    ):
        super().__init__()
        assert dim % heads == 0, f"dim={dim} must be divisible by heads={heads}"
        self.dim = dim
        self.heads = heads
        self.update_edge = update_edge
        self.norm_aggr = norm_aggr

        self.lin_q = nn.Linear(dim, dim)
        self.lin_k = nn.Linear(dim, dim)
        self.lin_v = nn.Linear(dim, dim)
        self.lin_e = nn.Linear(dim, dim, bias=False)
        self.msg_update = nn.Linear(3 * dim, 3 * dim)
        self.msg_layer = nn.Sequential(nn.Linear(3 * dim, dim), nn.LayerNorm(dim))
        self.ln = nn.LayerNorm(3 * dim)
        self.bn = MaskedBatchNorm1d(dim) if norm_aggr else nn.BatchNorm1d(dim)
        self.skip = None if identity_skip else nn.Linear(dim, dim)

        if update_edge:
            self.A = nn.Linear(dim, dim)
            self.B = nn.Linear(dim, dim)
            self.C = nn.Linear(dim, dim)
            self.bn_e = nn.BatchNorm1d(dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
        w: Optional[torch.Tensor] = None,
    ):
        i, j = edge_index[0], edge_index[1]
        H, C, d = self.heads, self.dim // self.heads, self.dim
        ee = self.lin_e(e)
        q = self.lin_q(x).view(-1, H, C)
        k = self.lin_k(x).view(-1, H, C)
        alpha = torch.cat([(q * k)[i], q[i] * k[j], q[i] * ee.view(-1, H, C)], dim=-1)
        alpha = alpha.mul_(1.0 / math.sqrt(3 * C)).reshape(-1, 3 * d)

        W = self.msg_update.weight.view(3 * d, H, 3, C)
        v = self.lin_v(x)
        U = F.linear(v, W[:, :, 0, :].reshape(3 * d, d), self.msg_update.bias)
        Vn = F.linear(v, W[:, :, 1, :].reshape(3 * d, d))
        Ee = F.linear(ee, W[:, :, 2, :].reshape(3 * d, d))
        msg = self.msg_layer((U[i] + Vn[j] + Ee) * torch.sigmoid(self.ln(alpha)))

        if w is not None:
            msg = msg * w
        agg = scatter(msg, i, dim=0, dim_size=x.size(0), reduce="add")

        if self.norm_aggr:
            if w is not None:
                denom = scatter(w, i, dim=0, dim_size=x.size(0), reduce="add")
            else:
                denom = scatter(msg.new_ones(i.size(0), 1), i, dim=0, dim_size=x.size(0), reduce="add")
            active = (denom > 0).to(agg.dtype)
            mean_agg = agg / denom.clamp_min(1e-6)
            smooth_gate = denom / (denom + 1.0)
            delta = F.silu(self.bn(mean_agg, active)) * smooth_gate
        else:
            delta = F.silu(self.bn(agg))

        x_new = (x + delta) if self.skip is None else (delta + self.skip(x))
        if self.update_edge:
            e = e + F.silu(self.bn_e(self.A(x)[i] + self.B(x)[j] + self.C(e)))
        return x_new, e


class PotentialAttnLayer(nn.Module):
    """Complete-graph long-range potential attention residual (zero-init output)."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0, aggr: str = "mean"):
        super().__init__()
        assert dim % heads == 0
        assert aggr in ("mean", "add")
        self.dim = dim
        self.heads = heads
        self.dropout = dropout
        self.aggr = aggr
        self.lin_q = nn.Linear(dim, dim)
        self.lin_k = nn.Linear(dim, dim)
        self.lin_v = nn.Linear(dim, dim)
        self.msg_update = nn.Linear(3 * dim, 3 * dim)
        self.msg_layer = nn.Sequential(nn.Linear(3 * dim, dim), nn.LayerNorm(dim))
        self.ln = nn.LayerNorm(3 * dim)
        self.bn = nn.BatchNorm1d(dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        i, j = edge_index[0], edge_index[1]
        H, C, d = self.heads, self.dim // self.heads, self.dim
        q = self.lin_q(x).view(-1, H, C)
        k = self.lin_k(x).view(-1, H, C)
        alpha = torch.cat([(q * k)[i], q[i] * k[j], q[i] * pe.view(-1, H, C)], dim=-1)
        alpha = alpha.mul_(1.0 / math.sqrt(3 * C))
        if self.dropout > 0.0 and self.training:
            alpha = F.dropout(alpha, p=self.dropout, training=True)

        W = self.msg_update.weight.view(3 * d, H, 3, C)
        v = self.lin_v(x)
        U = F.linear(v, W[:, :, 0, :].reshape(3 * d, d), self.msg_update.bias)
        Vn = F.linear(v, W[:, :, 1, :].reshape(3 * d, d))
        Ee = F.linear(pe, W[:, :, 2, :].reshape(3 * d, d))
        msg = self.msg_layer((U[i] + Vn[j] + Ee) * torch.sigmoid(self.ln(alpha.reshape(-1, 3 * d))))
        agg = scatter(msg, i, dim=0, dim_size=x.size(0), reduce=self.aggr)
        return self.out(F.silu(self.bn(agg)))


@dataclass
class CrystalFormerConfig:
    atom_input_features: int = 92
    node_features: int = 76
    heads: int = 4
    line_layers: int = 4
    atom_layers: int = 4
    cutoff: float = 8.0
    num_radial: int = 16
    cos_bins: int = 40
    fc_features: int = 0
    output_features: int = 1
    # Long-range potential track
    use_potential: bool = True
    use_site_pot: bool = True
    pot_channels: int = 3
    pot_at: tuple[int, ...] = (0, 1)
    pot_dropout: float = 0.1
    # Verified minimal bug-fix switches (enabled by default)
    pot_aggr: str = "mean"
    identity_skip: bool = True
    drop_dead_edge_updates: bool = True
    # Proven v3 settings / optional ablation switches
    use_envelope: bool = True
    pot_rbf_bins: int = 0
    conformal_angle_rbf: bool = False
    line_norm_aggr: bool = False

    @classmethod
    def v3_compat(cls, **overrides) -> "CrystalFormerConfig":
        """Exact CrystalFormer-v3 configuration (pre-bugfix) for parity checks and ablations."""
        base = dict(
            pot_at=(0, 1),
            pot_dropout=0.1,
            pot_aggr="add",
            pot_rbf_bins=0,
            use_envelope=True,
            conformal_angle_rbf=False,
            line_norm_aggr=False,
            identity_skip=False,
            drop_dead_edge_updates=False,
        )
        base.update(overrides)
        return cls(**base)


class CrystalFormer(nn.Module):
    """Clean standalone CrystalFormer model returning (prediction [G], dirichlet_regularizer)."""

    def __init__(self, cfg: CrystalFormerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.node_features
        fc = cfg.fc_features or d
        n_line = cfg.line_layers
        n_total = cfg.line_layers + cfg.atom_layers

        self.embed = nn.Linear(cfg.atom_input_features, d)
        self.e_embed = nn.Sequential(
            BesselBasis(cfg.cutoff, cfg.num_radial),
            nn.Linear(cfg.num_radial, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.use_line = n_line > 0
        if self.use_line:
            self.cfeat = HarmonicTripletEmbed(
                d,
                cos_bins=cfg.cos_bins,
                conformal_angle_rbf=cfg.conformal_angle_rbf,
                legacy_bias=not cfg.drop_dead_edge_updates,
            )
            self.line = nn.ModuleList(
                [
                    CFConv(
                        d,
                        cfg.heads,
                        update_edge=(not cfg.drop_dead_edge_updates) or (li < n_line - 1),
                        identity_skip=cfg.identity_skip,
                        norm_aggr=cfg.line_norm_aggr,
                    )
                    for li in range(n_line)
                ]
            )
        self.atom = nn.ModuleList(
            [
                CFConv(
                    d,
                    cfg.heads,
                    update_edge=(not cfg.drop_dead_edge_updates) or (li < n_total - 1),
                    identity_skip=cfg.identity_skip,
                    norm_aggr=False,
                )
                for li in range(n_total)
            ]
        )

        self.pot_rbf = GaussianRBF(-3.5, 3.5, cfg.pot_rbf_bins) if (cfg.use_potential and cfg.pot_rbf_bins > 0) else None
        pot_in = cfg.pot_channels * cfg.pot_rbf_bins if (cfg.pot_rbf_bins > 0) else cfg.pot_channels

        self.site_mlp = None
        if cfg.use_potential and cfg.use_site_pot:
            self.site_mlp = nn.Sequential(nn.Linear(d + pot_in, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(self.site_mlp[-1].weight)
            nn.init.zeros_(self.site_mlp[-1].bias)

        self.pot_map: dict[int, int] = {}
        self.pot_embed = None
        self.pot_attn = None
        if cfg.use_potential and len(cfg.pot_at) > 0:
            valid_at = tuple(li for li in cfg.pot_at if 0 <= li < n_total)
            self.pot_map = {li: idx for idx, li in enumerate(valid_at)}
            self.pot_embed = nn.Sequential(nn.Linear(pot_in, d), nn.SiLU(), nn.Linear(d, d))
            self.pot_attn = nn.ModuleList(
                [PotentialAttnLayer(d, cfg.heads, cfg.pot_dropout, cfg.pot_aggr) for _ in valid_at]
            )

        self.head = nn.Sequential(nn.Linear(d, fc), nn.SiLU(), nn.Linear(fc, cfg.output_features))

    def _encode_pot(self, p: torch.Tensor) -> torch.Tensor:
        return self.pot_rbf(p) if self.pot_rbf is not None else p

    def forward(self, b, compute_dirichlet: Optional[bool] = None):
        if compute_dirichlet is None:
            compute_dirichlet = self.training
        cfg = self.cfg

        x = self.embed(b.x)
        if self.site_mlp is not None and getattr(b, "site_pot", None) is not None:
            x = x + self.site_mlp(torch.cat([x, self._encode_pot(b.site_pot)], dim=-1))

        pe = None
        if self.pot_attn is not None and getattr(b, "pot_index", None) is not None and b.pot_index.numel() > 0:
            pe = self.pot_embed(self._encode_pot(b.pot_edge_attr))

        dist = safe_norm(b.edge_vec)
        e = self.e_embed(dist)
        env = cosine_cutoff(dist, cfg.cutoff).unsqueeze(-1) if cfg.use_envelope else None

        D = x.new_zeros(())
        use_line = self.use_line and getattr(b, "line_edge_index", None) is not None and b.line_edge_index.numel() > 0
        if use_line:
            ea, ec = b.line_edge_index[0], b.line_edge_index[1]
            cw = getattr(b, "line_w", None)
            t, D = self.cfeat(b.edge_vec, dist, ea, ec, cw, compute_dirichlet=compute_dirichlet)
            lidx = b.line_edge_index
            lw = cw.unsqueeze(-1) if cw is not None else None

        for li, layer in enumerate(self.atom):
            if use_line and li < cfg.line_layers:
                e, t = self.line[li](e, lidx, t, lw)
            x, e = layer(x, b.edge_index, e, env)
            if pe is not None and li in self.pot_map:
                x = x + self.pot_attn[self.pot_map[li]](x, b.pot_index, pe)

        g = scatter(x, b.batch, dim=0, dim_size=int(b.num_graphs), reduce="mean")
        out = self.head(g).squeeze(-1)
        return out, D
