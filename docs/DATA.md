# Data Preparation

CrystalFormer evaluates on the **JARVIS-DFT 3D-2021.8.18** dataset (55,723 crystal entries) using the exact 80/10/10 split convention of Matformer and PotNet (`split_seed=42`, contiguous tail validation and test slices).

## 1. Targets, Niggli-Reduced Graphs, and Chemistry-Weighted Line Graphs

Install `jarvis-tools` and run `scripts/prep_jarvis.py`:

```bash
pip install jarvis-tools
python scripts/prep_jarvis.py --out_dir data --workers 16
```

This creates three files under `data/`:

| File | Description |
|---|---|
| `targets_dft3d.pkl` | All 5 JARVIS-DFT target properties in `jdata("dft_3d_2021")` order + 92-d CGCNN atom feature lookup |
| `geom_cf2_f12.pkl` | Deterministic Niggli-reduced N1 crystal graphs (`k_min=12, k_max=14, cutoff=8.0`, 12 lattice self-loops) |
| `lg_chemw_f12.pkl` | Chemistry-weighted continuous bond-angle line graphs ($\omega_{ki,kj} = \tilde{w}_i(k)\tilde{w}_j(k) > 0$) |

> **Note:** On a 16-core CPU, graph and line-graph construction for all 55,712 unique structures takes roughly 10–15 minutes.

## 2. Long-Range Infinite Lattice-Sum Potentials (Optional but Required for Full Results)

CrystalFormer's long-range potential track uses infinite lattice sums of Coulomb ($1/r$), London dispersion ($1/r^6$), and Pauli repulsion ($e^{-3r}$) potentials computed via PotNet's compiled Epstein-zeta / incomplete-Bessel summation (`algorithm.py` + `functions/series.so`).

1. Clone and build [PotNet](https://github.com/superkoma/PotNet) (requires GSL and Cython per PotNet's instructions).
2. Run `scripts/precompute_potentials.py` with PotNet on `PYTHONPATH`:

```bash
PYTHONPATH=/path/to/PotNet python scripts/precompute_potentials.py --out_dir data --workers 16
```

This creates:
- `data/potential_site_cache.pkl` — per-atom site sums `[N, 3]`
- `data/potcache_dense/shard_*.npz` — sharded pairwise potential tensors `[N, N, 3]`

3. Generate the alignment mask `data/extras_dft3d.pkl`:

```bash
python scripts/prep_jarvis.py --out_dir data --skip_graphs --skip_line
```

All potential channels are automatically signed-log transformed, winsorized at the 0.5 / 99.5 training-set percentiles, and z-score standardized using training-split statistics only inside `crystalformer/data.py`.

## Dataset Split Summary

| Property | Target Key | Total | Train / Val / Test | Train Mean | Train Std |
|---|---|---:|---|---:|---:|
| Bandgap (OPT) | `optb88vdw_bandgap` | 55,723 | 44,578 / 5,572 / 5,572 | 0.6847 | 1.4064 |
| Bandgap (MBJ) | `mbj_bandgap` | 18,172 | 14,537 / 1,817 / 1,817 | 1.4988 | 2.3169 |
| Total Energy | `optb88vdw_total_energy` | 55,723 | 44,578 / 5,572 / 5,572 | -3.2094 | 2.1284 |
| Formation Energy | `formation_energy_peratom` | 55,723 | 44,578 / 5,572 / 5,572 | -0.8326 | 1.0836 |
| Ehull | `ehull` | 55,371 | 44,296 / 5,537 / 5,537 | 1.7725 | 1.3931 |
