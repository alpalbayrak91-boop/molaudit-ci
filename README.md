# MolAudit-CI

Deterministic scientific benchmark leakage, candidate-pool tie-break bias, 3D protein-ligand pose geometry, prospective free-energy cycle-closure, and multi-environment metric variance auditor (MIT License).

## Installation

Install the core CLI and Gates 2–5 (`numpy` + `pandas` only; works directly in bare `python:3.11-slim` without `git` or `rdkit`):

```bash
pip install https://github.com/alpalbayrak91-boop/molaudit-ci/archive/refs/heads/main.tar.gz
```

To enable Gate 1 chemical structure / tautomer split-leakage auditing (`rdkit`):

```bash
pip install "molaudit-ci[chem] @ https://github.com/alpalbayrak91-boop/molaudit-ci/archive/refs/heads/main.tar.gz"
```

From a local checkout:

```bash
pip install .
# or with RDKit support for Gate 1:
pip install ".[chem]"
```

## CLI Quickstart

`molaudit-ci` prints a structured JSON audit report to `stdout` and enforces fail-closed CI exit codes:
- `0`: All requested audit gates passed (`"passed": true`).
- `1`: One or more requested audit gates failed (`"passed": false`).
- `2`: Usage error, missing input file, malformed CSV/JSON/ZIP, or missing optional dependency.

```bash
# Verify installation
molaudit-ci --version

# Gate 1: Chemical split leakage (requires rdkit / [chem])
molaudit-ci --train-smiles train.smi --test-smiles test.smi

# Gate 2: Candidate-pool ranking / tie-break bias
molaudit-ci --pools-json pools.json --truth-json truth.json

# Gate 3: 3D protein-ligand pose steric clash (>= 2.0 A) & pocket centroid drift
molaudit-ci --pose-archive poses.zip

# Gate 4: Prospective free-energy submission (3-column id,dg,unc or 4-column id,smiles,dg,unc)
molaudit-ci --fe-csv predictions.csv --edges-csv edges.csv

# Gate 5: Multi-environment / grouped metric variance dominance check
molaudit-ci --grouped-csv env_predictions.csv --group-col env --y-true-col y_true --y-pred-col y_pred
```

## Python API

```python
from pathlib import Path
import pandas as pd
import molaudit_ci as ma

fe_df = pd.DataFrame({"id": ["L1", "L2"], "dg": [-8.5, -9.2], "unc": [0.4, 0.5]})
edges_df = pd.DataFrame({"src": ["L1"], "dst": ["L2"], "ddg": [-0.7]})
report = ma.audit_free_energy_submission(fe_df, "id", "dg", "unc", edges_df, "ddg")
print(report["passed"], report["cycle_closure_max_err_kcal"])
```

## Core Verification Gates
1. **`audit_chemical_split_leakage`**: Tautomer-canonical `InChIKey14`, Bemis-Murcko scaffold, and `ECFP4` Tanimoto (`>= 0.85`) twin leakage check.
2. **`audit_candidate_pool_ranking_bias`**: Seeded `K`-permutation `MRR` ordering-inflation test for mass-spectrometry and virtual-screening candidate pools.
3. **`audit_3d_pose_geometry`**: Single `.pdb` or `.zip` archive steric clash (`>= 2.0 A`) and pocket centroid drift auditor.
4. **`audit_free_energy_submission`**: Prospective binding free-energy (`kcal/mol`) spread (`CV >= 0.02`), positive uncertainties, and minimum-spanning-tree perturbation cycle closure (`0.0000 kcal/mol`).
5. **`audit_grouped_metric_variance`**: Between-environment mean dominance vs within-environment Pearson `r` decomposition.

## Reproducible Method Reports
- [OpenBind Blind Challenge 1 — Zika NS2B-NS3 3D Template-Guided Pose Pipeline (v1.1)](docs/OPENBIND_ZIKA_V1_1_METHOD_REPORT.md)
- [Alchemistry 2027 Antiviral Blind Challenge — DENV-2 NS2B-NS3 3D Crystal-Tethered + 3-Kernel RKHS Hybrid (v2)](docs/ALCHEMISTRY_2027_DENV2_V2_METHOD_REPORT.md)
- [Enveda CASMI 2026 — MassSpecGym Hybrid Spectral Retrieval & Single-Bond Fragmentation Tail Reranker](docs/ENVEDA_CASMI26_METHOD_REPORT.md)
- [2026 Genomes to Fields (G2F) Maize GxE — Two-Stage Environment-Centered GD-BLUP + Reaction-Norm Stacker](docs/G2F_2026_GXE_METHOD_REPORT.md)
