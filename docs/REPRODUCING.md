# Reproducing Paper Experiments

## Main Results (30 Runs: 5 Tasks × 3 Seeds × S/L)

All 30 main runs are registered in `configs/experiments.json` under groups `main_s` (`CrystalFormer-S`, $d = 76$, 1,550,001 params) and `main_l` (`CrystalFormer-L`, $d = 128$, 4,354,257 params) across seeds `{42, 7, 123}`:

```bash
# Inspect all 30 runs
python reproduce.py list --group main

# Dry-run commands
python reproduce.py run --group main_s --data_dir data --tf32 --compile --dry-run

# Run CrystalFormer-S on all 5 tasks x 3 seeds (skips completed runs with result.json)
python reproduce.py run --group main_s --data_dir data --tf32 --compile

# Aggregate 3-seed mean ± std across completed runs
python scripts/collect_results.py --runs_dir runs
```

## Unified Hyperparameters

| Hyperparameter | Value |
|---|---|
| Hidden width $d$ (S / L) | 76 / 128 |
| Blocks (line + atom) | 4 + 4 (4 attention heads) |
| Potential track | After blocks 1–2 (`--pot_at 0,1`, dropout 0.1, mean aggr.) |
| Loss | L1 + $0.1\,\mathcal{R}_D$ |
| Optimizer | AdamW (`wd=1e-5`, potential track `wd=1e-4`) |
| LR schedule | OneCycleLR (`max_lr=1e-3`, `pct_start=0.3`) |
| Batch size / Grad clip | 64 / 1.0 |
| Epochs (44k tasks / MBJ) | 300 / 600 |
| EMA (44k tasks / MBJ) | Off / 0.999 (`ema_every=4`) |
| Precision / Compile | FP32 + TF32 / `torch.compile(dynamic=True)` |

## Component Ablations

Each ablation in the paper corresponds directly to CLI flags on `train.py` (also registered under `--group ablations` in `configs/experiments.json`):

| Ablation | CLI Flags |
|---|---|
| Legacy linear skip & sum pot. aggr. | `--legacy_skip --legacy_pot_aggr` (or `--v3_compat`) |
| Identity skip only | `--legacy_pot_aggr` |
| Mean potential aggregation only | `--legacy_skip` |
| Triplets among 12 shortest bonds (cap-12) | `--no_line_cache --trip_k 12` |
| Without long-range potential track | `--no_potential` |
| Without line graph (matched params for S) | `--line_layers 0 --atom_layers 8 --node_features 92` |
| Without cosine cutoff envelope | `--no_envelope` |
| Degree-normalized line-graph BN | `--line_norm_aggr` |
| Extra image-space angle RBF | `--conformal_angle_rbf` |
| Potential track at deeper layers (1, 5) | `--pot_at 1,5 --pot_dropout 0.0` |
| Shorter OneCycle warmup | `--pct_start 0.05` |

## Per-Seed Reference Results (Test MAE)

| Model | Seed | Bandgap (OPT) | Bandgap (MBJ) | Total Energy | Formation Energy | Ehull |
|---|---|---:|---:|---:|---:|---:|
| CrystalFormer-S | 42 | 0.1172 | 0.2756 | 0.0272 | 0.0272 | 0.0343 |
| CrystalFormer-S | 7 | 0.1178 | 0.2768 | 0.0278 | 0.0270 | 0.0341 |
| CrystalFormer-S | 123 | 0.1136 | 0.2541 | 0.0278 | 0.0271 | 0.0339 |
| CrystalFormer-L | 42 | 0.1175 | 0.2727 | 0.0274 | 0.0268 | 0.0318 |
| CrystalFormer-L | 7 | 0.1200 | 0.2636 | 0.0276 | 0.0269 | 0.0313 |
| CrystalFormer-L | 123 | 0.1165 | 0.2708 | 0.0272 | 0.0269 | 0.0333 |
