"""Evaluate a trained CrystalFormer checkpoint on JARVIS-DFT validation and test splits.

Example:
    python evaluate.py --ckpt runs/eform_cfS_s42/best.pt --data_dir data
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from crystalformer.data import GraphStore, PotentialData, prepare_rows
from crystalformer.model import CrystalFormer, CrystalFormerConfig
from train import evaluate_store


def load_checkpoint(ckpt_path: str, map_location="cpu"):
    raw = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(raw, dict) and "model" in raw and "cfg" in raw:
        return raw["model"], raw["cfg"], raw
    # Fallback for raw state_dict saved alongside result.json
    res_path = os.path.join(os.path.dirname(ckpt_path), "result.json")
    if not os.path.exists(res_path):
        raise ValueError(f"Raw state_dict at {ckpt_path} requires a sibling result.json with model cfg.")
    with open(res_path) as f:
        meta = json.load(f)
    return raw, meta["cfg"], meta


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Evaluate a trained CrystalFormer checkpoint.")
    ap.add_argument("--ckpt", required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--data_dir", default="data", help="Directory containing prepared JARVIS-DFT caches")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--line_cache", default=None)
    ap.add_argument("--targets_pkl", default=None)
    ap.add_argument("--extras_pkl", default=None)
    ap.add_argument("--pot_site_cache", default=None)
    ap.add_argument("--pot_dense_dir", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test", "both"])
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--out", default=None, help="Optional path to save evaluation JSON")
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32

    state_dict, cfg_dict, meta = load_checkpoint(args.ckpt, map_location=dev)
    if "pot_at" in cfg_dict and isinstance(cfg_dict["pot_at"], list):
        cfg_dict = dict(cfg_dict, pot_at=tuple(cfg_dict["pot_at"]))
    cfg = CrystalFormerConfig(**cfg_dict)
    model = CrystalFormer(cfg).to(dev).eval()
    model.load_state_dict(state_dict)
    fwd = torch.compile(model, dynamic=True) if args.compile else model

    dd = args.data_dir
    cache_path = args.cache or os.path.join(dd, "geom_cf2_f12.pkl")
    targets_pkl = args.targets_pkl or os.path.join(dd, "targets_dft3d.pkl")
    extras_pkl = args.extras_pkl or os.path.join(dd, "extras_dft3d.pkl")
    pot_site = args.pot_site_cache or os.path.join(dd, "potential_site_cache.pkl")
    pot_dense = args.pot_dense_dir or os.path.join(dd, "potcache_dense")
    line_cache = args.line_cache or (os.path.join(dd, "lg_chemw_f12.pkl") if os.path.exists(os.path.join(dd, "lg_chemw_f12.pkl")) else None)

    target = meta["target"]
    split_seed = meta.get("split_seed", meta.get("args", {}).get("split_seed", 42))
    n_train = meta.get("n_train", meta.get("args", {}).get("n_train"))
    n_val = meta.get("n_val", meta.get("args", {}).get("n_val"))
    n_test = meta.get("n_test", meta.get("args", {}).get("n_test"))

    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    rows, (itr, iva, ite), mean, std, lookup = prepare_rows(
        cache, target, targets_pkl, split_seed=split_seed, n_train=n_train, n_val=n_val, n_test=n_test
    )

    potd = None
    if cfg.use_potential:
        with open(extras_pkl, "rb") as f:
            extras = pickle.load(f)
        potd = PotentialData(pot_site, pot_dense, extras["pot_ok"], [rows[k][0] for k in itr])

    lgc = None
    if cfg.line_layers > 0 and line_cache:
        with open(line_cache, "rb") as f:
            lgc = pickle.load(f)
    trip_k = 12 if (cfg.line_layers > 0 and lgc is None) else None

    def mk_store(idx):
        jids = [rows[k][0] for k in idx]
        recs = [cache[j] for j in jids]
        pot = [potd.get(j, len(r["z"])) for j, r in zip(jids, recs)] if potd is not None else None
        line = [(lgc["lg"][j][0], lgc["lg"][j][1]) for j in jids] if lgc is not None else None
        return GraphStore(recs, [(rows[k][1] - mean) / std for k in idx], lookup, dev, pot=pot, trip_k=trip_k, line=line)

    splits = [("val", iva), ("test", ite)] if args.split == "both" else [(args.split, iva if args.split == "val" else ite)]
    results = {"ckpt": args.ckpt, "target": target, "params": sum(p.numel() for p in model.parameters())}
    for sname, idx in splits:
        store = mk_store(idx)
        t0 = time.perf_counter()
        mae, preds, tgts = evaluate_store(fwd, store, mean, std, args.batch_size, None, dev.type)
        dt = time.perf_counter() - t0
        results[f"{sname}_mae"] = mae
        results[f"{sname}_samples_per_sec"] = len(idx) / max(dt, 1e-9)
        print(f"[{target}] {sname} MAE = {mae:.4f} ({len(idx)} crystals in {dt:.2f}s, {len(idx)/max(dt,1e-9):.0f} crystals/s)")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
