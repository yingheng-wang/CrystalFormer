# Third-party notices

This repository contains original code released under the MIT License in `LICENSE`. It vendors no third-party source files. Some components re-implement published methods or interface with external tools installed separately under their own licenses.

| Files / component | Upstream | Notes |
|---|---|---|
| `crystalformer/graph.py`: chemical-shell neighbor weighting & quarter-circle rule | CrystalNN / [pymatgen](https://github.com/materialsproject/pymatgen) (MIT) | Uses `pymatgen` for Niggli reduction, periodic neighbor search, and element radii/electronegativity tables; implements quarter-circle selection following Pan et al. (2021). |
| `crystalformer/model.py`: radial Bessel basis | DimeNet (Gasteiger et al., 2020) | Re-implemented from the paper. |
| `crystalformer/model.py`: bond-angle line graph & CGCNN atom features | [ALIGNN](https://github.com/usnistgov/alignn) (NIST) & [CGCNN](https://github.com/txie-93/cgcnn) (MIT) | Line-graph message-passing topology inspired by ALIGNN; 92-d CGCNN atom features exported via `jarvis-tools`. |
| `crystalformer/data.py`: exact JARVIS-DFT split convention | [Matformer](https://github.com/YKQ98/Matformer) (GPL-3.0) & [PotNet](https://github.com/superkoma/PotNet) (GPL-3.0) | Clean-room implementation of the standard `random.seed(42)` 80/10/10 split for benchmark comparability. |
| `scripts/precompute_potentials.py` | [PotNet](https://github.com/superkoma/PotNet) (GPL-3.0) | Optional driver calling PotNet's compiled Epstein-zeta / incomplete-Bessel summation when installed separately by the user. |

## Data

No datasets are distributed with this repository. `scripts/prep_jarvis.py` downloads JARVIS-DFT 3D-2021.8.18 from its public source via `jarvis-tools` under NIST's data terms.
