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
- `2`: Usage error, missing input file, malformed CSV/JSON/ZIP, invalid schema, or missing optional dependency.

```bash
# Verify installation
molaudit-ci --version

# Gate 1: Chemical split leakage (requires rdkit / [chem])
molaudit-ci --train-smiles train.smi --test-smiles test.smi

# Gate 2: Candidate-pool ranking / tie-break bias
molaudit-ci --pools-json pools.json --truth-json truth.json

# Gate 3: 3D protein-ligand pose steric clash (>= 2.0 A) & pocket centroid drift
molaudit-ci --pose-archive pose.pdb

# Gate 4: Prospective free-energy submission (3-column id,dg,unc or 4-column id,smiles,dg,unc)
molaudit-ci --fe-csv predictions.csv --edges-csv edges.csv

# Gate 5: Multi-environment / grouped metric variance dominance check
molaudit-ci --grouped-csv env_predictions.csv --group-col env --y-true-col y_true --y-pred-col y_pred
```

## Input Schemas & Minimal Working Examples

Every gate validates its input schema fail-closed (malformed schemas exit with code `2`; failed scientific checks exit with code `1`). You can copy-paste any of the minimal working examples below to test the CLI immediately.

### Gate 1 — Chemical Split Leakage (`--train-smiles`, `--test-smiles`)
- **`.smi` / `.txt` format**: One SMILES token per non-empty line (`#` comments and trailing molecule names after whitespace are ignored).
- **`.csv` format**: Auto-detects `smiles` or `smi` column (override with `--smiles-col`).

```text
# train.smi
c1ccccc1CCN phenethylamine
CCO ethanol

# test.smi
CC1CCCCC1C(=O)O cyclohexylpropanoic_acid
CCC(=O)O propionic_acid
```

### Gate 2 — Candidate-Pool Ranking Bias (`--pools-json`, `--truth-json`)
- **`pools.json` schema**: JSON object `dict[str, list[str]]` mapping each non-empty `query_id` string to an **ordered list of non-empty candidate ID strings**. Do **not** pass nested `[id, score]` pairs or `{"id": ..., "score": ...}` objects (non-string candidate entries or disjoint query IDs fail closed with exit code `2`; pools with zero ground-truth matches fail closed with exit code `1`).
- **`truth.json` schema**: JSON object `dict[str, str]` mapping each `query_id` string to its single ground-truth candidate ID string.

```json
// pools.json (minimal unbiased pool example)
{
  "Q1": ["cand_b", "cand_a", "cand_c"],
  "Q2": ["cand_d", "cand_e", "cand_f"],
  "Q3": ["cand_i", "cand_g", "cand_h"]
}
```

```json
// truth.json
{
  "Q1": "cand_a",
  "Q2": "cand_f",
  "Q3": "cand_g"
}
```

### Gate 3 — 3D Pose Geometry (`--pose-archive`)
- **Format**: Single `.pdb` file or `.zip` archive of `.pdb` complexes containing standard fixed-width PDB `ATOM  ` (protein) and `HETATM` / `LIG` (ligand) records (`columns 31-54` finite `x, y, z` coordinates in Angstroms). Truncated, overflowed (`********`), or `NaN` coordinate lines fail closed (`empty_or_invalid_count > 0`, exit code `1`).

```text
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
HETATM    2  C1  LIG A 999       3.500   0.000   0.000  1.00 20.00           C
```

### Gate 4 — Prospective Free-Energy Submission (`--fe-csv`, optional `--edges-csv`)
- **`predictions.csv` schema**: 3-column (`ligand_id,dg_kcal,unc_kcal`) or 4-column (`ligand_id,smiles,dg_kcal,unc_kcal`) CSV (override columns via `--id-col`, `--val-col`, `--unc-col`). Requires unique, non-empty `ligand_id` values (blank, whitespace, or `NaN` IDs fail closed with exit code `1`), finite `dg` in `[-18.0, -2.0] kcal/mol` with `CV >= 0.02`, and finite `unc > 0`.
- **`edges.csv` schema**: 3-column (`src,dst,ddg`) CSV (override `ddg` column via `--ddg-col`) where `|ddg - (dg[dst] - dg[src])| <= 0.01 kcal/mol`.

```csv
ligand_id,dg_kcal,unc_kcal
L1,-8.5,0.4
L2,-9.2,0.5
L3,-7.8,0.3
```

```csv
src,dst,ddg
L1,L2,-0.7
L2,L3,1.4
L1,L3,0.7
```

### Gate 5 — Multi-Environment / Grouped Metric Variance (`--grouped-csv`)
- **`env_predictions.csv` schema**: 3-column (`env,y_true,y_pred`) CSV (override via `--group-col`, `--y-true-col`, `--y-pred-col`) with finite numeric targets/predictions and at least 3 rows per group.

```csv
env,y_true,y_pred
E1,1.0,1.1
E1,2.0,1.9
E1,3.0,3.1
E2,1.2,1.1
E2,2.1,2.2
E2,3.2,3.0
```

## Python API

```python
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
