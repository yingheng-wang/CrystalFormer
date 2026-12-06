"""Precompute PotNet-style infinite lattice sums of interatomic potentials for JARVIS-DFT.

Computes for every ordered atom pair (i, j) in the unit cell:
  - Coulomb:          sum 1/r         (zeta, param=0.5)
  - London dispersion: sum 1/r^6      (zeta, param=3.0)
  - Pauli repulsion:   sum exp(-3r)   (exp,  param=3.0)

Requires PotNet's compiled Epstein-zeta/incomplete-Bessel summation module (`algorithm.py`
and `functions/series.so`) on PYTHONPATH (see docs/DATA.md).

Usage:
    PYTHONPATH=/path/to/PotNet python scripts/precompute_potentials.py --out_dir data --workers 16
"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

FUNCS = [("zeta", 0.5), ("zeta", 3.0), ("exp", 3.0)]


def _compute_one(row: dict, radius: int, max_dense_n: int):
    import algorithm
    from jarvis.core.atoms import Atoms

    try:
        a = Atoms.from_dict(row["atoms"])
        n = len(a.elements)
        L = a.lattice_mat.astype(np.double)
        C = a.cart_coords
        u = np.repeat(np.arange(n), n)
        v = np.tile(np.arange(n), n)
        vecs = C[u] - C[v]
        M = np.stack([getattr(algorithm, fn)(vecs, L, param=p, R=radius) for fn, p in FUNCS], axis=1)
        M = M.reshape(n, n, 3).astype(np.float32)
        site = M.sum(axis=1).astype(np.float32)
        dense = M if n <= max_dense_n else None
        return row["jid"], site, dense
    except Exception:
        return row["jid"], None, None


def main():
    ap = argparse.ArgumentParser(description="Precompute infinite lattice-sum potentials via PotNet.")
    ap.add_argument("--out_dir", default="data", help="Output directory (writes potential_site_cache.pkl & potcache_dense/)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--radius", type=int, default=4, help="Summation radius R passed to PotNet algorithm")
    ap.add_argument("--max_dense_n", type=int, default=80, help="Store dense [N,N,3] tensors for cells with N <= max_dense_n")
    ap.add_argument("--shard_size", type=int, default=5000)
    args = ap.parse_args()

    from jarvis.db.figshare import data as jdata
    from joblib import Parallel, delayed

    os.makedirs(args.out_dir, exist_ok=True)
    dense_dir = os.path.join(args.out_dir, "potcache_dense")
    os.makedirs(dense_dir, exist_ok=True)

    raw_rows = jdata("dft_3d_2021")
    seen = set()
    rows = []
    for r in raw_rows:
        if r["jid"] not in seen:
            seen.add(r["jid"])
            rows.append(r)
    print(f"Precomputing infinite potentials for {len(rows)} unique JARVIS structures...", flush=True)

    t0 = time.time()
    results = Parallel(n_jobs=args.workers, batch_size=4, verbose=5)(
        delayed(_compute_one)(r, args.radius, args.max_dense_n) for r in rows
    )
    print(f"Computed in {time.time() - t0:.1f}s", flush=True)

    site_cache, shard, si, nfail = {}, {}, 0, 0
    for jid, site, dense in results:
        if site is None:
            nfail += 1
            continue
        site_cache[jid] = site
        if dense is not None:
            shard[jid] = dense
        if len(shard) >= args.shard_size:
            np.savez_compressed(os.path.join(dense_dir, f"shard_{si}.npz"), **shard)
            shard = {}
            si += 1
    if shard:
        np.savez_compressed(os.path.join(dense_dir, f"shard_{si}.npz"), **shard)

    site_path = os.path.join(args.out_dir, "potential_site_cache.pkl")
    with open(site_path, "wb") as f:
        pickle.dump(site_cache, f, protocol=4)
    print(f"Wrote {site_path} ({len(site_cache)} sites, {si + 1} dense shards, {nfail} failed).", flush=True)
    print("Next: run `python scripts/prep_jarvis.py --out_dir data --skip_graphs --skip_line` to write extras_dft3d.pkl.")


if __name__ == "__main__":
    main()
