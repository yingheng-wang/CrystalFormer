"""Train CrystalFormer on JARVIS-DFT crystal property prediction benchmarks.

Examples:
    # CrystalFormer-S (1.55M) on Formation Energy using preset
    python train.py --preset jarvis_eform --variant S --data_dir data --seed 42 --out runs/eform_cfS_s42 --tf32 --compile

    # CrystalFormer-L (4.35M) on Bandgap (MBJ)
    python train.py --preset jarvis_mbj --variant L --data_dir data --seed 42 --out runs/mbj_cfL_s42 --tf32 --compile
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from crystalformer.data import GraphStore, PotentialData, prepare_rows
from crystalformer.model import CrystalFormer, CrystalFormerConfig

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
VARIANT_WIDTH = {"S": 76, "L": 128}


class FastEMA:
    """Low-overhead EMA via torch._foreach_lerp_ with warmup."""

    def __init__(self, model: torch.nn.Module, decay: float, update_every: int = 4):
        self.decay = float(decay)
        self.update_every = max(1, int(update_every))
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.pending = 0
        self.steps = 0
        self.initialized = False

    @torch.no_grad()
    def update(self, model: torch.nn.Module, force: bool = False):
        if not self.initialized:
            if not force:
                self.module.load_state_dict(model.state_dict())
                self.initialized = True
                self.pending = 0
                self.steps = 1
            return
        if not force:
            self.pending += 1
            if self.pending < self.update_every:
                return
        elif self.pending == 0:
            return
        self.steps += self.pending
        eff_decay = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        w = 1.0 - (eff_decay ** self.pending)
        self.pending = 0
        ema_p = list(self.module.parameters())
        mod_p = list(model.parameters())
        if ema_p:
            torch._foreach_lerp_(ema_p, mod_p, w)
        ema_fb, mod_fb = [], []
        for eb, mb in zip(self.module.buffers(), model.buffers()):
            if eb.is_floating_point():
                ema_fb.append(eb)
                mod_fb.append(mb)
            else:
                eb.copy_(mb)
        if ema_fb:
            torch._foreach_lerp_(ema_fb, mod_fb, w)

    def state_dict(self):
        return {
            "module": self.module.state_dict(),
            "pending": self.pending,
            "steps": self.steps,
            "initialized": self.initialized,
        }

    def load_state_dict(self, state):
        self.module.load_state_dict(state["module"])
        self.pending = state["pending"]
        self.steps = state.get("steps", 0)
        self.initialized = state["initialized"]


def amp_ctx(amp_dtype, device_type: str):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type, dtype=amp_dtype)


def evaluate_store(model, store: GraphStore, mean: float, std: float, bs: int, amp_dtype, device_type: str):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad(), amp_ctx(amp_dtype, device_type):
        for b in store.iterate(bs):
            out, _ = model(b, compute_dirichlet=False)
            preds.append(out.float().view(-1))
            tgts.append(b.y.view(-1))
    p = torch.cat(preds) * std + mean
    t = torch.cat(tgts) * std + mean
    return (p - t).abs().mean().item(), p.cpu().numpy(), t.cpu().numpy()


def parse_pot_at(s: str) -> tuple[int, ...]:
    s = s.strip()
    if not s or s.lower() == "none":
        return ()
    return tuple(int(x) for x in s.split(",") if x.strip())


def build_config(args, pot_channels: int = 3) -> CrystalFormerConfig:
    if args.v3_compat:
        return CrystalFormerConfig.v3_compat(
            node_features=args.node_features,
            heads=args.heads,
            line_layers=args.line_layers,
            atom_layers=args.atom_layers,
            use_potential=not args.no_potential,
            use_site_pot=not args.no_site_pot,
            pot_channels=pot_channels,
        )
    pot_at = parse_pot_at(args.pot_at)
    pot_dropout = 0.1 if args.pot_dropout < 0 else args.pot_dropout
    return CrystalFormerConfig(
        node_features=args.node_features,
        heads=args.heads,
        line_layers=args.line_layers,
        atom_layers=args.atom_layers,
        use_potential=not args.no_potential,
        use_site_pot=not args.no_site_pot,
        pot_channels=pot_channels,
        pot_at=pot_at,
        pot_dropout=pot_dropout,
        pot_aggr="add" if args.legacy_pot_aggr else "mean",
        pot_rbf_bins=args.pot_rbf_bins,
        use_envelope=not args.no_envelope,
        conformal_angle_rbf=args.conformal_angle_rbf,
        line_norm_aggr=args.line_norm_aggr,
        identity_skip=not args.legacy_skip,
        drop_dead_edge_updates=not args.keep_dead_edges,
    )


def load_preset(preset_name: str) -> dict:
    path = Path(preset_name)
    if not path.exists():
        path = CONFIG_DIR / f"{preset_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Preset not found: {preset_name} (checked {path})")
    with open(path) as f:
        return json.load(f)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train CrystalFormer on JARVIS-DFT benchmarks.")
    # Preset & variant
    ap.add_argument("--preset", default=None, help="Task preset name in configs/ (e.g. jarvis_eform, jarvis_mbj)")
    ap.add_argument("--variant", default=None, choices=["S", "L"], help="Model size shortcut: S (d=76, 1.55M) or L (d=128, 4.35M)")
    # Data & split
    ap.add_argument("--data_dir", default="data", help="Directory containing prepared JARVIS-DFT cache files")
    ap.add_argument("--target", default="formation_energy_peratom")
    ap.add_argument("--cache", default=None, help="Graph cache pickle (default: <data_dir>/geom_cf2_f12.pkl)")
    ap.add_argument("--line_cache", default=None, help="Chemistry-weighted line-graph cache (default: <data_dir>/lg_chemw_f12.pkl if present)")
    ap.add_argument("--no_line_cache", action="store_true", help="Build cap-k triplets on the fly instead of loading line_cache")
    ap.add_argument("--targets_pkl", default=None, help="Targets pickle (default: <data_dir>/targets_dft3d.pkl)")
    ap.add_argument("--extras_pkl", default=None, help="Extras pickle with pot_ok (default: <data_dir>/extras_dft3d.pkl)")
    ap.add_argument("--pot_site_cache", default=None, help="Site potential cache (default: <data_dir>/potential_site_cache.pkl)")
    ap.add_argument("--pot_dense_dir", default=None, help="Dense potential shards dir (default: <data_dir>/potcache_dense)")
    ap.add_argument("--trip_k", type=int, default=12, help="Used only when --no_line_cache is set and line_layers > 0")
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    # Architecture
    ap.add_argument("--node_features", type=int, default=None, help="Hidden width d (76 = CrystalFormer-S, 128 = CrystalFormer-L)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--line_layers", type=int, default=4)
    ap.add_argument("--atom_layers", type=int, default=4)
    ap.add_argument("--no_potential", action="store_true", help="Disable long-range infinite potential track")
    ap.add_argument("--no_site_pot", action="store_true", help="Disable per-site long-range potential embedding")
    ap.add_argument("--pot_at", default="0,1", help="Comma-separated block indices for PotentialAttnLayer")
    ap.add_argument("--pot_dropout", type=float, default=0.1, help="Dropout on potential attention logits")
    # Ablation switches
    ap.add_argument("--v3_compat", action="store_true", help="Use legacy linear-skip & sum-potential-aggregation variant")
    ap.add_argument("--legacy_pot_aggr", action="store_true", help="Use unnormalized sum instead of mean in PotentialAttnLayer")
    ap.add_argument("--legacy_skip", action="store_true", help="Use learned Linear(d,d) skip instead of identity residual")
    ap.add_argument("--keep_dead_edges", action="store_true", help="Keep unused final-layer edge updates")
    ap.add_argument("--no_envelope", action="store_true", help="Disable smooth cosine cutoff envelope at 8 A")
    ap.add_argument("--pot_rbf_bins", type=int, default=0, help="Optional Gaussian RBF bins on potentials (0 = raw)")
    ap.add_argument("--conformal_angle_rbf", action="store_true", help="Optional image-space angle RBF in HarmonicTripletEmbed")
    ap.add_argument("--line_norm_aggr", action="store_true", help="Optional MaskedBN + degree-normalized line aggregation")
    # Optimization
    ap.add_argument("--epochs", type=int, default=0, help="<=0: auto (600 for mbj_bandgap, 300 otherwise)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--eval_batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pct_start", type=float, default=0.3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--pot_weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--dirichlet_weight", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=-1.0, help="<0: auto (0.999 for mbj_bandgap, 0 otherwise)")
    ap.add_argument("--ema_every", type=int, default=4, help="Update EMA every k optimizer steps")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True)")
    ap.add_argument("--tf32", action="store_true", help="Enable TF32 matmul/cuDNN on Ampere+ GPUs")
    ap.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    ap.add_argument("--ckpt_every", type=int, default=25)
    ap.add_argument("--out", "--output_dir", dest="output_dir", default="runs/crystalformer", help="Output directory")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_parser()
    pre, _ = ap.parse_known_args(argv)
    if pre.preset:
        ap.set_defaults(**load_preset(pre.preset))
    args = ap.parse_args(argv)
    if args.node_features is None:
        args.node_features = VARIANT_WIDTH[args.variant] if args.variant else 76
    # Resolve default data paths relative to --data_dir
    dd = args.data_dir
    if args.cache is None:
        args.cache = os.path.join(dd, "geom_cf2_f12.pkl")
    if args.targets_pkl is None:
        args.targets_pkl = os.path.join(dd, "targets_dft3d.pkl")
    if args.extras_pkl is None:
        args.extras_pkl = os.path.join(dd, "extras_dft3d.pkl")
    if args.pot_site_cache is None:
        args.pot_site_cache = os.path.join(dd, "potential_site_cache.pkl")
    if args.pot_dense_dir is None:
        args.pot_dense_dir = os.path.join(dd, "potcache_dense")
    if not args.no_line_cache and args.line_cache is None:
        cand = os.path.join(dd, "lg_chemw_f12.pkl")
        if os.path.exists(cand):
            args.line_cache = cand
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
    amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and args.amp == "fp16"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    rows, (itr, iva, ite), mean, std, lookup = prepare_rows(
        cache,
        args.target,
        args.targets_pkl,
        split_seed=args.split_seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
    )

    potd = None
    if not args.no_potential:
        with open(args.extras_pkl, "rb") as f:
            extras = pickle.load(f)
        potd = PotentialData(args.pot_site_cache, args.pot_dense_dir, extras["pot_ok"], [rows[k][0] for k in itr])

    use_line = args.line_layers > 0
    lgc = None
    if not args.no_line_cache and args.line_cache and use_line:
        with open(args.line_cache, "rb") as f:
            lgc = pickle.load(f)
        meta = lgc.get("meta", {})
        if "graph_cache" in meta:
            assert os.path.basename(meta["graph_cache"]) == os.path.basename(args.cache), (
                meta["graph_cache"],
                args.cache,
            )
        print(f"line cache: {args.line_cache} mode={meta.get('mode', 'chemw')}", flush=True)

    trip_k = args.trip_k if (use_line and lgc is None) else None

    def mk_store(idx):
        jids = [rows[k][0] for k in idx]
        recs = [cache[j] for j in jids]
        pot = [potd.get(j, len(r["z"])) for j, r in zip(jids, recs)] if potd is not None else None
        line = None
        if lgc is not None:
            line = []
            for j, r in zip(jids, recs):
                p, w, E = lgc["lg"][j]
                assert E == r["edge_index"].shape[1], (j, E, r["edge_index"].shape)
                line.append((p, w))
        return GraphStore(recs, [(rows[k][1] - mean) / std for k in idx], lookup, dev, pot=pot, trip_k=trip_k, line=line)

    tr, va, te = mk_store(itr), mk_store(iva), mk_store(ite)
    del cache
    print(
        f"target={args.target} N={len(rows)} split={len(itr)}/{len(iva)}/{len(ite)} "
        f"mean={mean:.4f} std={std:.4f} | store {(tr.nbytes()+va.nbytes()+te.nbytes())/1e9:.2f} GB "
        f"| setup {time.time()-t0:.1f}s",
        flush=True,
    )

    cfg = build_config(args, pot_channels=potd.channels if potd is not None else 3)
    model = CrystalFormer(cfg).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    fwd = torch.compile(model, dynamic=True) if args.compile else model

    is_pot = lambda n: ("pot_" in n) or ("site_mlp" in n)
    groups = [
        {"params": [p for n, p in model.named_parameters() if not is_pot(n)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if is_pot(n)], "weight_decay": args.pot_weight_decay},
    ]
    groups = [g for g in groups if g["params"]]
    try:
        opt = torch.optim.AdamW(groups, lr=args.lr, fused=(dev.type == "cuda"))
    except TypeError:
        opt = torch.optim.AdamW(groups, lr=args.lr)

    if args.epochs <= 0:
        args.epochs = 600 if args.target == "mbj_bandgap" else 300
    steps = math.ceil(tr.num_graphs / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=args.pct_start
    )

    ema_decay = (0.999 if args.target == "mbj_bandgap" else 0.0) if args.ema < 0 else args.ema
    ema = FastEMA(model, decay=ema_decay, update_every=args.ema_every) if ema_decay > 0 else None

    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    start, best_val, best_state, hist = 0, 1e30, None, []

    ck = os.path.join(args.output_dir, "ckpt.pt")
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        if ema is not None and s.get("ema") is not None:
            ema.load_state_dict(s["ema"])
        gen.set_state(s["gen"].cpu() if hasattr(s["gen"], "cpu") else s["gen"])
        start, best_val, best_state, hist = s["epoch"] + 1, s["best_val"], s["best_state"], s["hist"]
        print(f"resumed from epoch {start}", flush=True)

    print(
        f"params={nparam/1e6:.3f}M | cfg={cfg} | pct_start={args.pct_start} | "
        f"ema={ema_decay:.6f} (every {args.ema_every}) | amp={args.amp} tf32={args.tf32}",
        flush=True,
    )

    for ep in range(start, args.epochs):
        model.train()
        te0 = time.time()
        run = torch.zeros((), device=dev)
        runD = torch.zeros((), device=dev)
        for b in tr.iterate(args.batch_size, shuffle=True, generator=gen):
            with amp_ctx(amp_dtype, dev.type):
                out, D = fwd(b)
            loss = F.l1_loss(out.float().view(-1), b.y.view(-1)) + args.dirichlet_weight * D.float()
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            run += loss.detach()
            runD += D.detach().float()

        if ema is not None:
            ema.update(model, force=True)
        eval_model = ema.module if ema is not None else fwd
        val_mae, _, _ = evaluate_store(eval_model, va, mean, std, args.eval_batch_size, amp_dtype, dev.type)
        tl, td = run.item() / steps, runD.item() / steps
        hist.append({"epoch": ep, "train_loss": tl, "D": td, "val_mae": val_mae, "sec": time.time() - te0})

        if val_mae < best_val:
            best_val = val_mae
            src_m = ema.module if ema is not None else model
            best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(
                f"ep {ep:4d} train_loss {tl:.4f} D {td:.4f} val_mae {val_mae:.4f} best {best_val:.4f} "
                f"({time.time()-te0:.1f}s)",
                flush=True,
            )
        if (ep + 1) % args.ckpt_every == 0 and (ep + 1) < args.epochs:
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "gen": gen.get_state(),
                    "epoch": ep,
                    "best_val": best_val,
                    "ema": ema.state_dict() if ema is not None else None,
                    "best_state": best_state,
                    "hist": hist,
                },
                ck + ".tmp",
            )
            os.replace(ck + ".tmp", ck)

    model.load_state_dict(best_state)
    test_mae, preds, tgts = evaluate_store(model, te, mean, std, args.eval_batch_size, amp_dtype, dev.type)
    print(f"\n=== CrystalFormer {args.target} : BEST VAL MAE {best_val:.4f} | TEST MAE {test_mae:.4f} ===", flush=True)

    res = {
        "target": args.target,
        "args": vars(args),
        "cfg": cfg.__dict__,
        "ema_decay_used": ema_decay,
        "params": nparam,
        "best_val_mae": best_val,
        "test_mae": test_mae,
        "mean": mean,
        "std": std,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
        "history": hist,
    }
    with open(os.path.join(args.output_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.save(os.path.join(args.output_dir, "preds.npy"), {"preds": preds, "tgts": tgts})
    torch.save(
        {
            "model": best_state,
            "cfg": cfg.__dict__,
            "target": args.target,
            "mean": mean,
            "std": std,
            "split_seed": args.split_seed,
            "n_train": len(itr),
            "n_val": len(iva),
            "n_test": len(ite),
            "params": nparam,
            "best_val_mae": best_val,
            "test_mae": test_mae,
        },
        os.path.join(args.output_dir, "best.pt"),
    )
    if os.path.exists(ck):
        os.remove(ck)


if __name__ == "__main__":
    main()
