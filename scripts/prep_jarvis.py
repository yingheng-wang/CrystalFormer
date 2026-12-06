"""Prepare JARVIS-DFT 3D-2021.8.18 caches for CrystalFormer.

Generates under --out_dir (default: data/):
  1. targets_dft3d.pkl   — target values in jdata order + 92-d CGCNN atom feature lookup
  2. geom_cf2_f12.pkl    — Niggli-reduced N1 periodic-invariant crystal graphs
  3. lg_chemw_f12.pkl    — chemistry-weighted continuous bond-angle line graphs
  4. extras_dft3d.pkl    — potential alignment mask (written automatically if potentials exist)

Usage:
    python scripts/prep_jarvis.py --out_dir data --workers 16
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crystalformer.graph import (
    GRAPH_DEFAULTS,
    build_chemw_triplets,
    build_graph,
    element_tables,
    structure_from_jarvis_dict,
)

TARGETS = [
    "formation_energy_peratom",
    "optb88vdw_bandgap",
    "mbj_bandgap",
    "optb88vdw_total_energy",
    "ehull",
]

_RAD = None
_CHI = None


def _cgcnn_lookup(max_z: int = 100) -> np.ndarray:
    from jarvis.core.specie import chem_data, get_node_attributes

    tmpl = get_node_attributes("C", "cgcnn")
    tbl = np.zeros((max_z + 1, len(tmpl)), dtype=np.float32)
    for el, info in chem_data.items():
        z = info["Z"]
        feat = get_node_attributes(el, "cgcnn")
        if feat is not None and z <= max_z:
            tbl[z] = feat
    return tbl


def _build_graph_worker(item):
    jid, atoms = item
    try:
        rec = build_graph(structure_from_jarvis_dict(atoms), **GRAPH_DEFAULTS, dtype=np.float32)
        return jid, rec, None
    except Exception as exc:
        return jid, None, repr(exc)


def _init_line_worker(rad, chi):
    global _RAD, _CHI
    _RAD, _CHI = rad, chi


def _build_line_worker(item):
    jid, z, ei, evec = item
    pairs, w = build_chemw_triplets(z, ei, evec, _RAD, _CHI, weighted=True)
    return jid, (pairs, w, int(ei.shape[1]))


def build_extras(out_dir: str, graph_cache: dict, raw_rows: list[dict]):
    site_path = os.path.join(out_dir, "potential_site_cache.pkl")
    dense_dir = os.path.join(out_dir, "potcache_dense")
    if not (os.path.exists(site_path) and os.path.isdir(dense_dir)):
        print("[info] Skipping extras_dft3d.pkl (run scripts/precompute_potentials.py first for long-range potentials).")
        return
    with open(site_path, "rb") as f:
        site = pickle.load(f)
    dense_n = {}
    for sp in sorted(glob.glob(os.path.join(dense_dir, "shard_*.npz"))):
        z = np.load(sp)
        for jid in z.files:
            dense_n[jid] = z[jid].shape[0]
    from pymatgen.core.periodic_table import Element

    pot_ok = {}
    for row in raw_rows:
        jid = row["jid"]
        if jid not in graph_cache:
            continue
        rec = graph_cache[jid]
        n = len(rec["z"])
        raw_z = np.array([Element(el).Z for el in row["atoms"]["elements"]], dtype=np.int32)
        same = (len(raw_z) == n) and bool(np.array_equal(raw_z, rec["z"]))
        sf = site.get(jid)
        pot_ok[jid] = bool(same and sf is not None and np.asarray(sf).shape[0] == n and dense_n.get(jid) == n)
    out_path = os.path.join(out_dir, "extras_dft3d.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"pot_ok": pot_ok}, f, protocol=4)
    print(f"wrote {out_path} (aligned potentials: {sum(pot_ok.values())}/{len(pot_ok)})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Prepare JARVIS-DFT 3D-2021.8.18 caches for CrystalFormer.")
    ap.add_argument("--out_dir", default="data", help="Output directory for prepared caches")
    ap.add_argument("--workers", type=int, default=8, help="Number of CPU worker processes")
    ap.add_argument("--skip_graphs", action="store_true", help="Reuse existing geom_cf2_f12.pkl")
    ap.add_argument("--skip_line", action="store_true", help="Skip building lg_chemw_f12.pkl")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    from jarvis.db.figshare import data as jdata

    raw_rows = jdata("dft_3d_2021")
    print(f"Loaded JARVIS dft_3d_2021: {len(raw_rows)} entries ({time.time() - t0:.1f}s)", flush=True)

    # 1. Targets & CGCNN atom lookup
    targets_path = os.path.join(args.out_dir, "targets_dft3d.pkl")
    rows = [(r["jid"], {t: r.get(t, "na") for t in TARGETS}) for r in raw_rows]
    with open(targets_path, "wb") as f:
        pickle.dump({"rows": rows, "lookup": _cgcnn_lookup(), "targets": TARGETS}, f, protocol=4)
    print(f"wrote {targets_path} ({len(rows)} rows)", flush=True)

    # 2. Niggli-reduced N1 crystal graphs
    graph_path = os.path.join(args.out_dir, "geom_cf2_f12.pkl")
    if args.skip_graphs and os.path.exists(graph_path):
        with open(graph_path, "rb") as f:
            cache = pickle.load(f)
        print(f"loaded existing {graph_path} ({len(cache)} graphs)", flush=True)
    else:
        t1 = time.time()
        unique_items = {}
        for r in raw_rows:
            unique_items.setdefault(r["jid"], r["atoms"])
        items = list(unique_items.items())
        cache, fails = {}, []
        with Pool(args.workers) as pool:
            for n, (jid, rec, err) in enumerate(pool.imap_unordered(_build_graph_worker, items, chunksize=32), 1):
                if rec is None:
                    fails.append((jid, err))
                else:
                    cache[jid] = rec
                if n % 5000 == 0 or n == len(items):
                    print(f"  graphs {n}/{len(items)} ({time.time() - t1:.0f}s)", flush=True)
        if fails:
            print(f"[warn] {len(fails)} structures failed graph construction (first 5: {fails[:5]})")
        with open(graph_path, "wb") as f:
            pickle.dump(cache, f, protocol=4)
        print(f"wrote {graph_path} ({os.path.getsize(graph_path) / 1e9:.2f} GB)", flush=True)

    # 3. Chemistry-weighted bond-angle line graphs
    if not args.skip_line:
        t2 = time.time()
        rad, chi = element_tables()
        lg_items = [(jid, r["z"], r["edge_index"], r["edge_vec"]) for jid, r in cache.items()]
        lg = {}
        with Pool(args.workers, initializer=_init_line_worker, initargs=(rad, chi)) as pool:
            for n, (jid, val) in enumerate(pool.imap_unordered(_build_line_worker, lg_items, chunksize=64), 1):
                lg[jid] = val
                if n % 5000 == 0 or n == len(lg_items):
                    print(f"  line graphs {n}/{len(lg_items)} ({time.time() - t2:.0f}s)", flush=True)
        lg_path = os.path.join(args.out_dir, "lg_chemw_f12.pkl")
        with open(lg_path, "wb") as f:
            pickle.dump({"lg": lg, "meta": {"graph_cache": os.path.basename(graph_path), "mode": "chemw"}}, f, protocol=4)
        print(f"wrote {lg_path} ({os.path.getsize(lg_path) / 1e9:.2f} GB)", flush=True)

    # 4. Optional potential alignment mask
    build_extras(args.out_dir, cache, raw_rows)
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
