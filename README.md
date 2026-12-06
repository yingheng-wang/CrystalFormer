# [CrystalFormer: Conformal Crystal Graph Transformer with Robust Encoding of Periodic Invariance](https://doi.org/10.1609/aaai.v38i1.27781)
By [Yingheng Wang](https://yingheng-wang.com/), Shufeng Kong, John M. Gregoire, [Carla P. Gomes](https://www.cs.cornell.edu/gomes/)

[![AAAI 2024](https://img.shields.io/badge/AAAI-2024-4b44ce.svg)](https://doi.org/10.1609/aaai.v38i1.27781)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CPU checks](https://github.com/yingheng-wang/CrystalFormer/actions/workflows/tests.yml/badge.svg)](https://github.com/yingheng-wang/CrystalFormer/actions/workflows/tests.yml)

<p align="center"><img src="docs/overview.png" width="760" alt="CrystalFormer architecture: Niggli-reduced periodic crystal graph and chemistry-weighted line graph, harmonic-chart triplet embeddings with discrete Dirichlet conformal regularizer, unified identity-residual attention convolution, and cell-size-normalized long-range potential attention"></p>

Crystalline materials obey strict geometric symmetries—E(3) invariance within the primitive unit cell and periodic invariance under lattice shifts and unimodular basis redefinitions—while their physical properties depend jointly on local 3D bond angles and long-range periodic electrostatics. ***CrystalFormer*** is an exactly E(3)- and periodically invariant crystal graph transformer built on three coupled components: a deterministic, physically weighted graph construction on the Niggli-reduced cell; a learnable harmonic map on the intrinsic 2D chart of each bond-angle triangle regularized toward conformality by a scale-invariant discrete Dirichlet energy; and a unified identity-residual attention convolution across the atom graph, a chemistry-weighted bond-angle line graph, and a cell-size-normalized long-range potential track over infinite lattice sums. Evaluated across all five JARVIS-DFT crystal property benchmarks, CrystalFormer achieves the lowest test MAE on every task—reducing error by 4%–42% relative to the strongest prior baselines even with a compact 1.55M-parameter model.

In this repo, we provide:

* **CrystalFormer**
    1. Deterministic, Niggli-reduced periodic crystal graph construction (`crystalformer/graph.py`) with smooth chemical-shell weighting, tie-preserving quarter-circle neighbor selection, 12 canonical lattice self-loops, and chemistry-weighted continuous bond-angle triplets.
    2. Conformally regularized harmonic chart embeddings (`HarmonicTripletEmbed`) with the scale-invariant discrete Dirichlet energy $\mathcal{R}_D \in [0, 1]$ (training-only, skipped at inference).
    3. Unified identity-residual attention convolution (`CFConv`) across 4 line-graph blocks and 4 atom-graph blocks, paired with a cell-size-normalized long-range potential attention track (`PotentialAttnLayer`) after blocks 1–2.
    4. Two model widths: **CrystalFormer-S** ($d = 76$, 1.55M parameters) and **CrystalFormer-L** ($d = 128$, 4.35M parameters), with lean GPU-resident batching (`GraphStore`) and vectorized `FastEMA`.
* **Data Preparation**: end-to-end JARVIS-DFT 3D-2021.8.18 graph/line-graph cache builder and PotNet infinite-potential precomputation scripts.
* **Reproduction**: task presets (`configs/`), a registry of all 30 main runs (5 tasks × 3 seeds × S/L) plus ablations (`reproduce.py`), evaluation (`evaluate.py`), and result aggregation (`scripts/collect_results.py`).
* **Verification**: float64 E(3)/periodic/permutation invariance tests across 7 prototype crystals (max discrepancy $< 10^{-14}$), zero-dead-parameter checks, and end-to-end CPU training tests.

## Main Results

Test MAE (↓) on the five JARVIS-DFT 3D-2021.8.18 tasks using the exact 80/10/10 splits of Matformer/PotNet (`split_seed=42`). Models above the divider report published results; models below are evaluated on the exact same split using their official implementations. CrystalFormer reports mean ± sample std over three seeds (`42`, `7`, `123`).

| Method | Params | Bandgap (OPT) eV | Bandgap (MBJ) eV | Total Energy eV/atom | Formation Energy eV/atom | Ehull eV |
|---|---:|---:|---:|---:|---:|---:|
| CGCNN | 0.08M | 0.20 | 0.41 | 0.078 | 0.063 | 0.17 |
| SchNet | 0.46M | 0.19 | 0.43 | 0.047 | 0.045 | 0.14 |
| MEGNet | 0.17M | 0.15 | 0.34 | 0.058 | 0.047 | 0.08 |
| GATGNN | 0.13M | 0.17 | 0.51 | 0.056 | 0.047 | 0.12 |
| ALIGNN | 4.03M | 0.1241 | 0.3342 | 0.0311 | 0.0305 | 0.0667 |
| Matformer | 2.88M | 0.1392 | 0.3080 | 0.0357 | 0.0321 | 0.0670 |
| PotNet | 1.75M | 0.1216 | 0.2883 | 0.0296 | 0.0283 | 0.0558 |
| **CrystalFormer-S** | **1.55M** | **0.1162 ± 0.0023** | **0.2688 ± 0.0128** | 0.0276 ± 0.0004 | 0.0271 ± 0.0001 | 0.0341 ± 0.0002 |
| **CrystalFormer-L** | 4.35M | 0.1180 ± 0.0018 | 0.2690 ± 0.0048 | **0.0274 ± 0.0002** | **0.0269 ± 0.0001** | **0.0322 ± 0.0010** |

**Efficiency on Bandgap (MBJ)** on one NVIDIA V100 (16 GB), batch size 64 (14,537 train / 1,817 test crystals):

| Method | Params | Test MAE (eV ↓) | Train (s/epoch ↓) | Infer (crystals/s ↑) |
|---|---:|---:|---:|---:|
| ALIGNN | 4.03M | 0.3342 | 23.1 | 1,374 |
| Matformer | 2.88M | 0.3080 | 17.7 | 2,721 |
| PotNet | 1.75M | 0.2883 | **9.4** | **5,669** |
| **CrystalFormer-S** | **1.55M** | **0.2688** | 10.0 | 5,265 |
| **CrystalFormer-L** | 4.35M | 0.2690 | 14.2 | 4,044 |

<a name="code-organization"></a>
## Code Organization
1. ```train.py```: Single-GPU training with task presets (`--preset`), model size shortcuts (`--variant S|L`), `FastEMA`, `torch.compile`, and automatic checkpoint resume
2. ```evaluate.py```: Validation/test MAE and inference throughput evaluation from a saved `best.pt` checkpoint
3. ```reproduce.py```: Lists and launches all 30 paper runs and ablations registered in `configs/experiments.json`
4. ```crystalformer/```: Core library—periodic graph and triplet construction (```graph.py```), model architecture and conformal regularizer (```model.py```), GPU-resident graph store and potential loaders (```data.py```)
5. ```configs/```: One JSON preset per JARVIS-DFT task (`jarvis_*.json`) and `experiments.json` registering all paper runs
6. ```scripts/```: JARVIS-DFT cache preparation (`prep_jarvis.py`), infinite-potential precomputation (`precompute_potentials.py`), multi-seed result aggregation (`collect_results.py`), and a SLURM template (`slurm/run_jarvis.sbatch`)
7. ```tests/```: CPU unit tests covering exact float64 E(3)/periodic/permutation invariance, zero dead parameters, architectural properties, and end-to-end training/EMA
8. ```docs/```: [Data preparation guide](docs/DATA.md) and [reproduction guide](docs/REPRODUCING.md)

<a name="getting_started"></a>
## Getting Started

Create an environment with Python 3.10+ and PyTorch, install dependencies, and run the CPU verification suite:

```bash
conda create --name crystalformer python=3.10
conda activate crystalformer
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Prepare the JARVIS-DFT 3D-2021.8.18 caches under `data/` (requires `jarvis-tools`; see [docs/DATA.md](docs/DATA.md) for long-range infinite potential precomputation):

```bash
pip install jarvis-tools
python scripts/prep_jarvis.py --out_dir data --workers 16
```

If you want to train immediately without precomputing the PotNet infinite lattice sums, pass `--no_potential` to `train.py` (or precompute them once following [docs/DATA.md](docs/DATA.md) to reproduce the full paper numbers).

## Reproducing Experiments

The main entry point for paper runs is [`reproduce.py`](reproduce.py), backed by [`configs/experiments.json`](configs/experiments.json). Pass `--dry-run` to inspect commands before running.

### Training

Each JARVIS-DFT task has a preset in [`configs/`](configs):

```bash
# CrystalFormer-S (1.55M) on Formation Energy
python train.py --preset jarvis_eform --variant S --data_dir data --seed 42 \
  --out runs/eform_cfS_s42 --tf32 --compile

# CrystalFormer-L (4.35M) on Bandgap (MBJ) (600 epochs, EMA 0.999)
python train.py --preset jarvis_mbj --variant L --data_dir data --seed 42 \
  --out runs/mbj_cfL_s42 --tf32 --compile
```

Any CLI flag overrides the preset (e.g., `--no_potential`, `--legacy_skip`, `--legacy_pot_aggr`, `--line_layers 0 --atom_layers 8 --node_features 92`).

| Preset | Target | Train / Val / Test | Epochs | EMA |
|---|---|---|---:|---:|
| `jarvis_optb` | `optb88vdw_bandgap` | 44,578 / 5,572 / 5,572 | 300 | Off |
| `jarvis_mbj` | `mbj_bandgap` | 14,537 / 1,817 / 1,817 | 600 | 0.999 |
| `jarvis_tote` | `optb88vdw_total_energy` | 44,578 / 5,572 / 5,572 | 300 | Off |
| `jarvis_eform` | `formation_energy_peratom` | 44,578 / 5,572 / 5,572 | 300 | Off |
| `jarvis_ehull` | `ehull` | 44,296 / 5,537 / 5,537 | 300 | Off |

To list or launch the 30 runs behind the main results table:

```bash
python reproduce.py list --group main
python reproduce.py run eform_cfS_s42 eform_cfS_s7 eform_cfS_s123 --data_dir data --tf32 --compile
```

[`scripts/slurm/run_jarvis.sbatch`](scripts/slurm/run_jarvis.sbatch) provides a generic SLURM job template.

### Evaluation

```bash
python evaluate.py --ckpt runs/eform_cfS_s42/best.pt --data_dir data --split both --tf32 --compile
```

### Aggregating Results & Ablations

```bash
python scripts/collect_results.py --runs_dir runs
```

See [docs/REPRODUCING.md](docs/REPRODUCING.md) for the exact ablation flags, single-factor controls, and baseline reproduction notes.

## Acknowledgements
This project is partially supported by the Eric and Wendy Schmidt AI in Science Postdoctoral Fellowship (a Schmidt Futures program), the National Science Foundation, the Air Force Office of Scientific Research, the Department of Energy (DOE), and the Toyota Research Institute (TRI). Our implementation builds on ideas and benchmarks from [JARVIS-DFT](https://jarvis.nist.gov/), [CGCNN](https://github.com/txie-93/cgcnn), [ALIGNN](https://github.com/usnistgov/alignn), [Matformer](https://github.com/YKQ98/Matformer), and [PotNet](https://github.com/superkoma/PotNet).

## Citation
```bibtex
@inproceedings{wang2024crystalformer,
  title     = {Conformal Crystal Graph Transformer with Robust Encoding of Periodic Invariance},
  author    = {Wang, Yingheng and Kong, Shufeng and Gregoire, John M. and Gomes, Carla P.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {38},
  number    = {1},
  pages     = {283--291},
  year      = {2024},
  doi       = {10.1609/aaai.v38i1.27781}
}
```

## License
The code is released under the MIT License; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The JARVIS-DFT dataset is not distributed with this repository and is downloaded from its public source under its own terms.
