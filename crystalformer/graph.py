"""N1 periodic-invariant crystal graph construction and chemistry-weighted bond-angle triplets.

Conventions:
  - edge_index[0] = i (center atom, receives messages), edge_index[1] = j (neighbor)
  - edge_vec[e]   = r_j + T_e @ L - r_i  (points i -> j, Cartesian)
  - triplets[0]   = ea (receiving bond k -> i), triplets[1] = ec (sibling bond k -> j), ea != ec
"""
from __future__ import annotations

import math
import numpy as np

LATTICE_DIRS = ((0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))

GRAPH_DEFAULTS = dict(
    cutoff=8.0,
    k_min=12,
    k_max=14,
    tol=0.1,
    chi_lambda=3.0,
    d_off=(0.5, 1.0),
    niggli=True,
    self_loops=True,
    fill_min=True,
)


def structure_from_jarvis_dict(d: dict):
    """Convert a JARVIS Atoms.to_dict() dictionary to a pymatgen Structure."""
    from pymatgen.core import Lattice, Structure

    return Structure(
        Lattice(np.asarray(d["lattice_mat"], dtype=float)),
        list(d["elements"]),
        np.asarray(d["coords"], dtype=float),
        coords_are_cartesian=bool(d.get("cartesian", False)),
    )


def _covalent_radius(el) -> float:
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

    r = CovalentRadius.radius.get(el.symbol)
    if r:
        return float(r)
    ar = el.atomic_radius
    return float(ar) if ar else 1.5


def site_radius(site) -> float:
    """Radius preference: oxidation-state ionic radius, then covalent, then atomic."""
    sp = site.specie
    el = getattr(sp, "element", sp)
    oxi = getattr(sp, "oxi_state", None)
    if oxi not in (None, 0):
        ir = el.ionic_radii
        if oxi in ir:
            return float(ir[oxi])
        lo, hi = int(math.floor(oxi)), int(math.ceil(oxi))
        if lo in ir and hi in ir:
            t = oxi - lo
            return float((1.0 - t) * ir[lo] + t * ir[hi])
    return _covalent_radius(el)


def _electronegativity(site) -> float:
    el = getattr(site.specie, "element", site.specie)
    x = el.X
    return float(x) if x is not None else float("nan")


def element_tables():
    """Lookup tables Z -> (covalent radius, Pauling electronegativity) for Z = 1..103."""
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
    from pymatgen.core.periodic_table import Element

    rad = np.full(120, 1.5, dtype=np.float64)
    chi = np.full(120, np.nan, dtype=np.float64)
    for z in range(1, 104):
        el = Element.from_Z(z)
        r = CovalentRadius.radius.get(el.symbol)
        rad[z] = float(r) if r else (float(el.atomic_radius) if el.atomic_radius else 1.5)
        x = el.X
        chi[z] = float(x) if x is not None and not math.isnan(x) else np.nan
    return rad, chi


def _qc_area(x_hi: float, x_lo: float) -> float:
    """Normalized area under the unit quarter-circle on [x_lo, x_hi]."""
    def _F(x: float) -> float:
        x = min(1.0, max(0.0, x))
        return 0.5 * (x * math.sqrt(max(0.0, 1.0 - x * x)) + math.asin(x))

    return (_F(x_hi) - _F(x_lo)) / (math.pi / 4.0)


def quarter_circle_select(wt: np.ndarray, k_min: int, k_max: int) -> np.ndarray:
    """Deterministic quarter-circle neighbor selection (weight ties are all-in or all-out)."""
    pos = wt[wt > 0]
    if pos.size == 0:
        return np.zeros(0, dtype=np.int64)
    bins = sorted(set(pos.tolist()), reverse=True)
    ext = bins + [0.0]
    cands = []
    for b, val in enumerate(bins):
        cn = int((wt >= val).sum())
        cands.append((cn, _qc_area(ext[b], ext[b + 1]), val))
    adm = [c for c in cands if k_min <= c[0] <= k_max]
    if adm:
        _, _, val = max(adm, key=lambda c: (c[1], -c[0]))
    else:
        gap = lambda cn: (k_min - cn) if cn < k_min else (cn - k_max)
        _, _, val = min(cands, key=lambda c: (gap(c[0]), -c[1]))
    return np.nonzero(wt >= val)[0]


def neighbor_weights(d, r_i, r_j, chi_i, chi_j, chi_lambda: float = 3.0, d_off=(0.5, 1.0)):
    """Normalized N1 bond weights w~ = w^r * w^d * w^e / max."""
    dmin = d.min()
    wr = dmin / d
    d_low = np.maximum(r_i + r_j + d_off[0], dmin)
    d_high = d_low + (d_off[1] - d_off[0])
    x = np.clip((d - d_low) / (d_high - d_low), 0.0, 1.0)
    wd = np.where(
        d <= d_low,
        1.0,
        np.where(d < d_high, np.sqrt(np.clip(np.cos(0.5 * math.pi * x), 0.0, 1.0)), 0.0),
    )
    dchi = np.abs(chi_i - chi_j)
    we = np.where(np.isfinite(dchi), 1.0 + chi_lambda * np.sqrt(np.nan_to_num(dchi) / 3.3), 1.0)
    w = wr * wd * we
    return np.round(w / w.max(), 10)


def build_graph(
    s,
    cutoff: float = 8.0,
    k_min: int = 12,
    k_max: int = 14,
    tol: float = 0.1,
    chi_lambda: float = 3.0,
    d_off=(0.5, 1.0),
    niggli: bool = True,
    self_loops: bool = True,
    fill_min: bool = True,
    dtype=np.float32,
) -> dict:
    """Build the N1 periodic crystal graph from a pymatgen Structure."""
    if niggli:
        s = s.get_reduced_structure("niggli")
    n_atoms = len(s)
    rad = np.array([site_radius(site) for site in s], dtype=np.float64)
    chi = np.array([_electronegativity(site) for site in s], dtype=np.float64)

    r = float(cutoff)
    for _ in range(12):
        nbrs = s.get_all_neighbors(r)
        if min(len(nl) for nl in nbrs) >= k_max:
            dk = max(np.sort([n.nn_distance for n in nl])[k_max - 1] for nl in nbrs)
            if (1.0 + tol) * dk < r:
                break
            r = (1.0 + tol) * dk + 1e-3
        else:
            r *= 1.5

    keys = set()
    for i, nl in enumerate(nbrs):
        d = np.array([n.nn_distance for n in nl], dtype=np.float64)
        idx = np.array([n.index for n in nl], dtype=np.int64)
        img = np.array([n.image for n in nl], dtype=np.int64).reshape(-1, 3)
        dk = np.sort(d)[k_max - 1]
        mask = d < (1.0 + tol) * dk
        d, idx, img = d[mask], idx[mask], img[mask]
        wt = neighbor_weights(d, rad[i], rad[idx], chi[i], chi[idx], chi_lambda, d_off)
        sel = quarter_circle_select(wt, k_min, k_max)
        if fill_min and sel.size < k_min:
            rest = np.setdiff1d(np.arange(d.size), sel)
            if rest.size:
                dth = np.sort(d[rest])[min(k_min - sel.size, rest.size) - 1]
                sel = np.concatenate([sel, rest[d[rest] <= dth * (1.0 + 1e-6)]])
        for t in sel:
            T = tuple(int(v) for v in img[t])
            keys.add((i, int(idx[t]), T))
            keys.add((int(idx[t]), i, tuple(-v for v in T)))

    if self_loops:
        for i in range(n_atoms):
            for T in LATTICE_DIRS:
                keys.add((i, i, T))
                keys.add((i, i, tuple(-v for v in T)))

    keys = sorted(keys)
    ei = np.array([[k[0] for k in keys], [k[1] for k in keys]], dtype=np.int32)
    eimg = np.array([k[2] for k in keys], dtype=np.int32).reshape(-1, 3)
    frac = s.frac_coords
    L = s.lattice.matrix
    evec = ((frac[ei[1]] + eimg - frac[ei[0]]) @ L).astype(dtype)
    return dict(
        z=np.array([site.specie.Z for site in s], dtype=np.int32),
        edge_index=ei,
        edge_image=eimg,
        edge_vec=evec,
        lattice=L.astype(dtype),
    )


def _edge_groups(src: np.ndarray):
    order = np.argsort(src, kind="stable")
    s = src[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    ends = np.r_[starts[1:], s.size]
    return [order[a:b] for a, b in zip(starts, ends)]


def build_chemw_triplets(z, edge_index, edge_vec, rad, chi, weighted: bool = True):
    """Chemistry-weighted continuous bond-angle triplets (omega = w~_a * w~_c > 0)."""
    src, dst = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    if src.size == 0:
        return np.zeros((2, 0), np.int32), (np.zeros(0, np.float32) if weighted else None)
    z = np.asarray(z, dtype=np.int64)
    d = np.linalg.norm(np.asarray(edge_vec, dtype=np.float64), axis=1)
    w = np.zeros(d.size, dtype=np.float64)
    A, B = [], []
    for idx in _edge_groups(src):
        k = int(src[idx[0]])
        wk = neighbor_weights(d[idx], rad[z[k]], rad[z[dst[idx]]], chi[z[k]], chi[z[dst[idx]]])
        w[idx] = wk
        pos = idx[wk > 0]
        if pos.size < 2:
            continue
        a, b = np.meshgrid(pos, pos, indexing="ij")
        m = a != b
        A.append(a[m])
        B.append(b[m])
    if not A:
        return np.zeros((2, 0), np.int32), (np.zeros(0, np.float32) if weighted else None)
    pairs = np.stack([np.concatenate(A), np.concatenate(B)]).astype(np.int32)
    weights = (w[pairs[0]] * w[pairs[1]]).astype(np.float32) if weighted else None
    return pairs, weights


def build_capk_triplets(edge_index, edge_vec, k: int = 12, tie_tol: float = 1e-6):
    """Tie-inclusive bond-angle triplets among the k shortest edges of each atom (k <= 0: all)."""
    src = np.asarray(edge_index[0])
    E = src.size
    if E == 0:
        return np.zeros((2, 0), np.int32)
    d = np.linalg.norm(edge_vec, axis=1)
    order = np.lexsort((d, src))
    s = src[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    cnt = np.diff(np.r_[starts, E])
    if k > 0:
        kth = starts + np.minimum(cnt, k) - 1
        dk = np.repeat(d[order][kth], cnt)
        keep = d[order] <= dk * (1.0 + tie_tol)
    else:
        keep = np.ones(E, bool)
    o, s = order[keep], s[keep]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    m = np.diff(np.r_[starts, o.size])
    mm = m * m
    tot = int(mm.sum())
    if tot == 0:
        return np.zeros((2, 0), np.int32)
    g0 = np.repeat(starts, mm)
    loc = np.arange(tot) - np.repeat(np.r_[0, np.cumsum(mm)[:-1]], mm)
    mrep = np.repeat(m, mm)
    a, b = o[g0 + loc // mrep], o[g0 + loc % mrep]
    mask = a != b
    return np.stack([a[mask], b[mask]]).astype(np.int32)
