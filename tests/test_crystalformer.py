"""CPU verification suite for CrystalFormer.

Run from repository root:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn as nn
from pymatgen.core import Lattice, Structure

from crystalformer.data import GraphStore
from crystalformer.graph import (
    GRAPH_DEFAULTS,
    _edge_groups,
    build_chemw_triplets,
    build_graph,
    element_tables,
    neighbor_weights,
)
from crystalformer.model import (
    CFConv,
    CrystalFormer,
    CrystalFormerConfig,
    MaskedBatchNorm1d,
    PotentialAttnLayer,
)
from train import FastEMA, parse_args

_TAB = None


def _get_tables():
    global _TAB
    if _TAB is None:
        _TAB = element_tables()
    return _TAB


def _prototypes() -> dict[str, Structure]:
    sg = Structure.from_spacegroup
    raw = {
        "Cu fcc": sg("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]]),
        "Si diamond": sg("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]]),
        "NaCl": sg("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        "ZnO wurtzite": sg("P6_3mc", Lattice.hexagonal(3.25, 5.21), ["Zn", "O"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]]),
        "TiO2 rutile": sg("P4_2/mnm", Lattice.tetragonal(4.594, 2.959), ["Ti", "O"], [[0, 0, 0], [0.305, 0.305, 0]]),
        "SrTiO3": sg("Pm-3m", Lattice.cubic(3.905), ["Sr", "Ti", "O"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]]),
        "CaF2": sg("Fm-3m", Lattice.cubic(5.46), ["Ca", "F"], [[0, 0, 0], [0.25, 0.25, 0.25]]),
    }
    return {k: v.get_primitive_structure() for k, v in raw.items()}


def _rotate(s: Structure, Q: np.ndarray) -> Structure:
    return Structure(Lattice(s.lattice.matrix @ Q.T), s.species, s.frac_coords)


def _shift_origin(s: Structure, o: np.ndarray) -> Structure:
    return Structure(s.lattice, s.species, (s.frac_coords + o) % 1.0)


def _change_basis(s: Structure, M: np.ndarray) -> Structure:
    return Structure(Lattice(M @ s.lattice.matrix), s.species, (s.frac_coords @ np.linalg.inv(M)) % 1.0)


def _permute_struct(s: Structure, p: np.ndarray) -> Structure:
    return Structure(s.lattice, [s.species[k] for k in p], s.frac_coords[p])


def _geo_pot(r: dict):
    ei, d = r["edge_index"], np.linalg.norm(r["edge_vec"], axis=1)
    n = len(r["z"])
    ks = np.array([0.5, 1.0, 2.0])
    w = np.exp(-d[:, None] * ks[None])
    site = np.zeros((n, 3), dtype=np.float64)
    np.add.at(site, ei[0], w)
    M = np.zeros((n, n, 3), dtype=np.float64)
    np.add.at(M, (ei[0], ei[1]), w)
    return site, M


def _make_batch(s: Structure, dtype=torch.float64):
    rad, chi = _get_tables()
    np_dt = np.float64 if dtype == torch.float64 else np.float32
    r = build_graph(s, **GRAPH_DEFAULTS, dtype=np_dt)
    pairs, w = build_chemw_triplets(r["z"], r["edge_index"], r["edge_vec"], rad, chi, weighted=True)
    if dtype == torch.float64:
        src, dst = r["edge_index"][0], r["edge_index"][1]
        z = r["z"].astype(int)
        d = np.linalg.norm(r["edge_vec"], axis=1)
        wb = np.zeros(d.size, dtype=np.float64)
        for idx in _edge_groups(src):
            k = int(src[idx[0]])
            wb[idx] = neighbor_weights(d[idx], rad[z[k]], rad[z[dst[idx]]], chi[z[k]], chi[z[dst[idx]]])
        w64 = wb[pairs[0]] * wb[pairs[1]]
    else:
        w64 = w

    site, M = _geo_pot(r)
    st = GraphStore(
        [r],
        [0.0],
        torch.eye(100, dtype=torch.float32),
        "cpu",
        pot=[(site.astype(np.float32), M.reshape(-1, 3).astype(np.float32))],
        line=[(pairs, w)],
    )
    b = st.batch(torch.arange(1))
    b.x = b.x.to(dtype)
    b.edge_vec = torch.tensor(r["edge_vec"], dtype=dtype)
    b.site_pot = torch.tensor(site, dtype=dtype)
    b.pot_edge_attr = torch.tensor(M.reshape(-1, 3), dtype=dtype)
    b.line_w = torch.tensor(w64, dtype=dtype)
    return b


class TestCrystalFormer(unittest.TestCase):
    def test_exact_parameter_counts(self):
        n_s = sum(p.numel() for p in CrystalFormer(CrystalFormerConfig(node_features=76)).parameters())
        n_l = sum(p.numel() for p in CrystalFormer(CrystalFormerConfig(node_features=128)).parameters())
        self.assertEqual(n_s, 1_550_001)
        self.assertEqual(n_l, 4_354_257)

    def test_exact_geometric_invariance(self):
        rng = np.random.default_rng(0)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        Qr = q * np.sign(np.linalg.det(q))
        Qf = Qr.copy()
        Qf[:, 0] *= -1
        M = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 1]])

        arms = {
            "default": CrystalFormerConfig(atom_input_features=100, node_features=32, line_layers=2, atom_layers=2, pot_at=(0, 1)),
            "no_line": CrystalFormerConfig(atom_input_features=100, node_features=32, line_layers=0, atom_layers=4, pot_at=(0, 1)),
        }
        protos = _prototypes()
        for name, cfg in arms.items():
            torch.manual_seed(0)
            m = CrystalFormer(cfg).double().eval()
            for p in m.parameters():
                if p.dim() >= 1 and p.abs().sum() == 0:
                    nn.init.normal_(p, std=0.1)
            worst = 0.0
            with torch.no_grad():
                for s in protos.values():
                    y0, D0 = m(_make_batch(s, torch.float64), compute_dirichlet=True)
                    self.assertGreaterEqual(D0.item(), 0.0)
                    self.assertLessEqual(D0.item(), 1.0)
                    for s2 in (
                        _rotate(s, Qr),
                        _rotate(s, Qf),
                        _shift_origin(s, rng.random(3)),
                        _change_basis(s, M),
                        _permute_struct(s, rng.permutation(len(s))),
                    ):
                        y1, _ = m(_make_batch(s2, torch.float64), compute_dirichlet=False)
                        worst = max(worst, abs((y1 - y0).item()))
            self.assertLess(worst, 1e-10, f"{name} invariance discrepancy too large: {worst:.2e}")

    def test_zero_dead_parameters(self):
        torch.manual_seed(0)
        cfg = CrystalFormerConfig(atom_input_features=100, node_features=32, line_layers=4, atom_layers=4, pot_at=(0, 1))
        m = CrystalFormer(cfg).float().train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        b = _make_batch(_prototypes()["SrTiO3"], dtype=torch.float32)
        for _ in range(2):
            y, D = m(b)
            loss = (y - 1.5).abs().mean() + 0.1 * D
            opt.zero_grad()
            loss.backward()
            opt.step()
        dead = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().max().item() == 0.0]
        nonfinite = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        self.assertEqual(dead, [])
        self.assertEqual(nonfinite, [])

    def test_architectural_properties(self):
        # 1. Mean potential aggregation stays O(1) across cell sizes N=2..64
        torch.manual_seed(0)
        layer_mean = PotentialAttnLayer(32, heads=4, dropout=0.0, aggr="mean").eval()
        nn.init.normal_(layer_mean.out.weight, std=0.1)
        rms = {}
        with torch.no_grad():
            for N in (2, 64):
                x = torch.randn(N, 32)
                pidx = torch.stack([torch.arange(N).repeat_interleave(N), torch.arange(N).repeat(N)])
                pe = torch.randn(N * N, 32)
                rms[N] = layer_mean(x, pidx, pe).pow(2).mean().sqrt().item()
        self.assertLess(max(rms[64], rms[2]) / min(rms[64], rms[2]), 2.0)

        # 2. MaskedBatchNorm1d is immune to zero-padded rows
        torch.manual_seed(0)
        mbn1, mbn2 = MaskedBatchNorm1d(16).train(), MaskedBatchNorm1d(16).train()
        x_act = torch.randn(20, 16)
        out_only = mbn1(x_act, torch.ones(20, 1))
        out_pad = mbn2(torch.cat([x_act, torch.zeros(40, 16)], 0), torch.cat([torch.ones(20, 1), torch.zeros(40, 1)], 0))[:20]
        self.assertLess((out_only - out_pad).abs().max().item(), 1e-6)

        # 3. 8-layer identity skip preserves gradient norm to layer 0 (>3x linear skip)
        torch.manual_seed(0)
        N, E, d = 32, 32 * 12, 64
        ei = torch.stack([torch.arange(N).repeat_interleave(12), torch.randint(0, N, (E,))])
        x0, e0 = torch.randn(N, d), torch.randn(E, d)
        grads = {}
        for id_skip in (False, True):
            torch.manual_seed(0)
            ls = nn.ModuleList([CFConv(d, 4, update_edge=(i < 7), identity_skip=id_skip) for i in range(8)])
            delta = torch.zeros_like(x0, requires_grad=True)
            h, e = x0 + delta, e0.clone()
            for l in ls:
                h, e = l(h, ei, e)
            h.mean(0).sum().backward()
            grads[id_skip] = delta.grad.norm().item()
        self.assertGreater(grads[True], 3.0 * grads[False])

        # 4. Eval mode skips Dirichlet with identical prediction
        torch.manual_seed(0)
        m = CrystalFormer(CrystalFormerConfig(atom_input_features=100, node_features=32)).eval()
        b = _make_batch(_prototypes()["NaCl"], dtype=torch.float32)
        with torch.no_grad():
            y_skip, D_skip = m(b)
            y_full, D_full = m(b, compute_dirichlet=True)
        self.assertEqual(D_skip.item(), 0.0)
        self.assertGreater(D_full.item(), 0.0)
        self.assertLess((y_skip - y_full).abs().max().item(), 1e-6)

    def test_training_and_ema(self):
        rad, chi = _get_tables()
        P = list(_prototypes().values())
        recs = [build_graph(s, **GRAPH_DEFAULTS, dtype=np.float32) for s in P]
        lines = [build_chemw_triplets(r["z"], r["edge_index"], r["edge_vec"], rad, chi, weighted=True) for r in recs]
        pots = [(_geo_pot(r)[0].astype(np.float32), _geo_pot(r)[1].reshape(-1, 3).astype(np.float32)) for r in recs]
        ys = list(np.linspace(-1.0, 1.0, len(P)))
        st = GraphStore(recs, ys, torch.eye(100, dtype=torch.float32), "cpu", pot=pots, line=lines)

        torch.manual_seed(0)
        cfg = CrystalFormerConfig(atom_input_features=100, node_features=32, line_layers=2, atom_layers=2, pot_at=(0, 1))
        m = CrystalFormer(cfg).train()
        ema = FastEMA(m, decay=0.95, update_every=2)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        b = st.batch(torch.arange(len(P)))
        losses = []
        for _ in range(30):
            y, D = m(b)
            loss = (y - b.y).abs().mean() + 0.1 * D
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema.update(m)
            losses.append(loss.item())
        ema.update(m, force=True)
        ema2 = FastEMA(m, decay=0.95, update_every=2)
        ema2.load_state_dict(ema.state_dict())
        with torch.no_grad():
            y1, _ = ema.module(b)
            y2, _ = ema2.module(b)
        self.assertLess(losses[-1], 0.5 * losses[0])
        self.assertEqual((y1 - y2).abs().max().item(), 0.0)

    def test_presets_and_reproduce_cli(self):
        args_s = parse_args(["--preset", "jarvis_eform", "--variant", "S"])
        self.assertEqual(args_s.target, "formation_energy_peratom")
        self.assertEqual(args_s.node_features, 76)
        self.assertEqual(args_s.epochs, 300)

        args_mbj = parse_args(["--preset", "jarvis_mbj", "--variant", "L"])
        self.assertEqual(args_mbj.target, "mbj_bandgap")
        self.assertEqual(args_mbj.node_features, 128)
        self.assertEqual(args_mbj.epochs, 600)
        self.assertAlmostEqual(args_mbj.ema, 0.999)

        out = subprocess.check_output(
            [sys.executable, os.path.join(ROOT, "reproduce.py"), "list", "--group", "main"],
            text=True,
        )
        self.assertIn("Total: 30 runs", out)


if __name__ == "__main__":
    unittest.main()
