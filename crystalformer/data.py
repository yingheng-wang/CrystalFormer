"""GPU-resident graph store, JARVIS-DFT split helpers, and long-range potential preprocessing."""
from __future__ import annotations

import glob
import os
import pickle
import random
from types import SimpleNamespace

import numpy as np
import torch

from .graph import build_capk_triplets


def split_ids(
    n: int,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    n_train: int | None = None,
    n_val: int | None = None,
    n_test: int | None = None,
):
    """Exact Matformer/PotNet split convention (random.seed(42), contiguous tail val/test)."""
    ids = list(range(n))
    random.seed(seed)
    random.shuffle(ids)
    if n_train is None:
        n_train = int(train_ratio * n)
        n_val = int(val_ratio * n)
        n_test = int(test_ratio * n)
    return ids[:n_train], ids[-(n_val + n_test) : -n_test], ids[-n_test:]


def load_targets(path: str):
    with open(path, "rb") as f:
        t = pickle.load(f)
    return t["rows"], torch.tensor(t["lookup"], dtype=torch.float32)


def prepare_rows(
    cache: dict,
    target: str,
    targets_pkl: str,
    split_seed: int = 42,
    n_train: int | None = None,
    n_val: int | None = None,
    n_test: int | None = None,
):
    """Filter finite targets present in cache and compute train-only mean/std."""
    d, lookup = load_targets(targets_pkl)
    rows = []
    for jid, vals in d:
        if jid not in cache:
            continue
        val = vals.get(target, "na")
        if val == "na" or val is None:
            continue
        try:
            fv = float(val)
        except Exception:
            continue
        if np.isfinite(fv):
            rows.append((jid, fv))
    itr, iva, ite = split_ids(len(rows), split_seed, n_train=n_train, n_val=n_val, n_test=n_test)
    ys = np.array([v for _, v in rows], dtype=np.float64)
    mean, std = float(ys[itr].mean()), float(ys[itr].std())
    return rows, (itr, iva, ite), mean, std, lookup


def _signed_log(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))


def fit_pot_stats(vals: np.ndarray):
    """Signed-log, clip at 0.5/99.5 percentiles, train-only z-score statistics."""
    v = _signed_log(vals)
    lo = np.percentile(v, 0.5, axis=0)
    hi = np.percentile(v, 99.5, axis=0)
    v = np.clip(v, lo, hi)
    return (
        lo.astype(np.float32),
        hi.astype(np.float32),
        v.mean(0).astype(np.float32),
        (v.std(0) + 1e-6).astype(np.float32),
    )


def apply_pot(a, stats) -> np.ndarray:
    lo, hi, mu, sd = stats
    return ((np.clip(_signed_log(np.asarray(a, np.float32)), lo, hi) - mu) / sd).astype(np.float32)


class PotentialData:
    """Precomputed PotNet infinite lattice sums (site [N,3] and dense pair [N,N,3])."""

    def __init__(self, site_path: str, dense_dir: str, pot_ok: dict, train_jids: list[str]):
        with open(site_path, "rb") as f:
            self.site = pickle.load(f)
        self.dense = {}
        for path in sorted(glob.glob(os.path.join(dense_dir, "shard_*.npz"))):
            z = np.load(path)
            for jid in z.files:
                self.dense[jid] = z[jid]
        self.ok = pot_ok
        self.channels = 3
        tr = [j for j in train_jids if self.ok.get(j)]
        self.site_st = fit_pot_stats(np.concatenate([np.asarray(self.site[j], np.float32) for j in tr], 0))
        self.pair_st = fit_pot_stats(
            np.concatenate([np.asarray(self.dense[j], np.float32).reshape(-1, 3) for j in tr[:2000]], 0)
        )

    def get(self, jid: str, n: int):
        if not self.ok.get(jid):
            return np.zeros((n, 3), np.float32), np.zeros((0, 3), np.float32)
        site = apply_pot(self.site[jid], self.site_st)
        pair = apply_pot(np.asarray(self.dense[jid], np.float32).reshape(-1, 3), self.pair_st)
        return site, pair


class GraphStore:
    """Flat device-resident store for fast vectorized batch assembly (no unused tw_* tensors)."""

    def __init__(self, recs, ys, lookup: torch.Tensor, device, pot=None, trip_k: int | None = None, line=None):
        dev = torch.device(device)
        self.device = dev
        self.num_graphs = len(recs)
        self.lookup = lookup.to(dev)
        self.y = torch.tensor(np.asarray(ys, dtype=np.float32), device=dev)

        n = np.array([r["z"].shape[0] for r in recs], dtype=np.int64)
        e = np.array([r["edge_index"].shape[1] for r in recs], dtype=np.int64)
        self.n_cnt = torch.tensor(n, device=dev)
        self.e_cnt = torch.tensor(e, device=dev)
        self.node_ptr = torch.tensor(np.concatenate([[0], np.cumsum(n)]), dtype=torch.long, device=dev)
        self.edge_ptr = torch.tensor(np.concatenate([[0], np.cumsum(e)]), dtype=torch.long, device=dev)

        self.z = torch.from_numpy(np.ascontiguousarray(np.concatenate([r["z"] for r in recs], 0)).astype(np.int32)).to(dev)
        self.edge_index = torch.from_numpy(
            np.ascontiguousarray(np.concatenate([r["edge_index"] for r in recs], 1)).astype(np.int32)
        ).to(dev)
        self.edge_vec = torch.from_numpy(
            np.ascontiguousarray(np.concatenate([r["edge_vec"] for r in recs], 0)).astype(np.float32)
        ).to(dev)

        self.pot = pot is not None
        if self.pot:
            pc = np.array([p[1].shape[0] for p in pot], dtype=np.int64)
            self.pp_ptr = torch.tensor(np.concatenate([[0], np.cumsum(pc)]), dtype=torch.long, device=dev)
            self.pp_cnt = torch.tensor(pc, device=dev)
            self.site = torch.from_numpy(np.ascontiguousarray(np.concatenate([p[0] for p in pot], 0))).to(dev)
            self.pairs = torch.from_numpy(np.ascontiguousarray(np.concatenate([p[1] for p in pot], 0))).to(dev)

        self.trip = (trip_k is not None) or (line is not None)
        self.trip_w = None
        if self.trip:
            if line is not None:
                tl = [np.asarray(l[0]) for l in line]
                if line and line[0][1] is not None:
                    self.trip_w = torch.from_numpy(
                        np.ascontiguousarray(np.concatenate([np.asarray(l[1], np.float32) for l in line]))
                    ).to(dev)
            else:
                tl = [build_capk_triplets(r["edge_index"], r["edge_vec"], trip_k) for r in recs]
            tc = np.array([t.shape[1] for t in tl], dtype=np.int64)
            self.t_ptr = torch.tensor(np.concatenate([[0], np.cumsum(tc)]), dtype=torch.long, device=dev)
            self.t_cnt = torch.tensor(tc, device=dev)
            self.trip_idx = torch.from_numpy(
                np.ascontiguousarray(np.concatenate(tl, 1)).astype(np.int32)
            ).to(dev)

    def nbytes(self) -> int:
        ts = [self.z, self.edge_index, self.edge_vec, self.y]
        if self.pot:
            ts += [self.site, self.pairs]
        if self.trip:
            ts += [self.trip_idx]
        if self.trip_w is not None:
            ts += [self.trip_w]
        return sum(t.numel() * t.element_size() for t in ts)

    def batch(self, gids: torch.Tensor) -> SimpleNamespace:
        dev = self.device
        nc, ec = self.n_cnt[gids], self.e_cnt[gids]
        tot_n, tot_e = (int(v) for v in torch.stack([nc.sum(), ec.sum()]).tolist())
        noff, eoff = nc.cumsum(0) - nc, ec.cumsum(0) - ec
        rep = lambda vals, c, tot: torch.repeat_interleave(vals, c, output_size=tot)
        src = lambda ptr, c, off, tot: torch.arange(tot, device=dev) + rep(ptr[gids] - off, c, tot)

        ns = src(self.node_ptr, nc, noff, tot_n)
        es = src(self.edge_ptr, ec, eoff, tot_e)
        B = int(gids.numel())
        out = SimpleNamespace(
            x=self.lookup[self.z[ns].long()],
            edge_index=self.edge_index[:, es].long() + rep(noff, ec, tot_e),
            edge_vec=self.edge_vec[es],
            batch=rep(torch.arange(B, device=dev), nc, tot_n),
            num_graphs=B,
            y=self.y[gids],
        )
        if self.pot:
            out.site_pot = self.site[ns]
            qc = self.pp_cnt[gids]
            tot_q = int(qc.sum())
            qoff = qc.cumsum(0) - qc
            qs = src(self.pp_ptr, qc, qoff, tot_q)
            q = torch.arange(tot_q, device=dev) - rep(qoff, qc, tot_q)
            Ng, base = rep(nc, qc, tot_q), rep(noff, qc, tot_q)
            out.pot_index = torch.stack([base + q // Ng, base + q % Ng])
            out.pot_edge_attr = self.pairs[qs]
        if self.trip:
            tc = self.t_cnt[gids]
            tot_t = int(tc.sum())
            toff = tc.cumsum(0) - tc
            tsrc = src(self.t_ptr, tc, toff, tot_t)
            out.line_edge_index = self.trip_idx[:, tsrc].long() + rep(eoff, tc, tot_t)
            if self.trip_w is not None:
                out.line_w = self.trip_w[tsrc]
        return out

    def iterate(self, batch_size: int, shuffle: bool = False, generator=None):
        order = (
            torch.randperm(self.num_graphs, device=self.device, generator=generator)
            if shuffle
            else torch.arange(self.num_graphs, device=self.device)
        )
        for s in range(0, self.num_graphs, batch_size):
            yield self.batch(order[s : s + batch_size])
