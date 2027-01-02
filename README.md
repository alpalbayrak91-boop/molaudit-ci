# MolAudit-CI

Deterministic scientific benchmark leakage, candidate-pool tie-break bias, 3D protein-ligand pose geometry, prospective free-energy cycle-closure, and multi-environment metric variance auditor (MIT License).

## Installation

`molaudit-ci` is installed directly from this GitHub repository (it is not published on PyPI). Install the core CLI and Gates 2–5 (`numpy` + `pandas` only; no `git` or `rdkit` required):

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

## CLI Quickstart & Exit Codes

`molaudit-ci` prints a structured JSON audit report to `stdout` and enforces fail-closed CI exit codes. All five verification gates are callable from the CLI; `.github/workflows/ci.yml` exercises the four RDKit-free CLI gates (`tests/`) first without `rdkit` and then runs the `.[chem]` RDKit unit suite (`test_molaudit_ci.py`) on `ubuntu-latest` with Python 3.11 (`actions/setup-python@v5`):

| Exit Code | Meaning | Typical Trigger |
|---|---|---|
| `0` | All requested audit gates passed (`"passed": true`) | Every selected gate satisfied its fail-closed threshold |
| `1` | One or more requested audit gates failed (`"passed": false`) | Exact `InChIKey14` leak, candidate-pool ordering inflation, steric clash (`< 2.0 A`) / pocket drift (`> 6.5 A`) / empty PDB, invalid free-energy spread or edge consistency, or uncentered between-group variance dominance (`>= 0.50`) |
| `2` | Usage, dependency, or input-schema error (no audit JSON emitted) | No gate selected, missing flag pair, missing file, malformed JSON/CSV/ZIP, non-string candidate entries or disjoint Gate 2 query IDs, or Gate 1 invoked without `rdkit` |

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

Example JSON output from `molaudit-ci --fe-csv predictions.csv --edges-csv edges.csv` on the Gate 4 minimal example below (exits with code `0`):

```json
{
  "fe_audit": {
    "gate": "free_energy_submission",
    "passed": true,
    "n_rows": 3,
    "dg_min": -9.2,
    "dg_max": -7.8,
    "dg_cv": 0.0672,
    "unc_min": 0.3,
    "cycle_closure_max_err_kcal": 0.0
  }
}
```

## Gate Pass Criteria (`"passed": true`) & JSON Output Fields

Each gate returns `"gate"`, `"passed"`, summary fields tied directly to the gating inequality, and—for Gates 1, 2, 3, and 5—non-gating diagnostic fields that report secondary structure or correlation statistics without flipping `"passed"` on their own:

| Gate & JSON Section | Exact `"passed": true` Condition (Exit `0` vs. `1`) | Gated Summary Fields in JSON | Non-Gating Diagnostic Fields (Never Flip `passed` Alone) |
|---|---|---|---|
| **Gate 1** (`split_leakage_audit`) | At least 1 valid RDKit molecule in both splits (`valid_train > 0` and `valid_test > 0`) **and** `exact_ik14_leak_count == 0` (tautomer-canonical `InChIKey14` connectivity overlap is zero). **Note:** Murcko scaffold overlap and Morgan Tanimoto twins do **not** set `passed` to `false`. | `exact_ik14_leak_count` (`== 0`; `n_train` and `n_test` report total parsed input rows, each split requiring `>= 1` valid RDKit molecule) | `strict_scaffold_disjoint` (`passed and murcko_scaffold_overlap_count == 0`), `murcko_scaffold_overlap_count`, `murcko_scaffold_overlap_rate`, `tanimoto_twin_count` (`ECFP4 >= --tanimoto-thresh`, default `0.85`), `median_nn_tanimoto` |
| **Gate 2** (`ranking_bias_audit`) | At least one ground-truth candidate appears in its query pool (`any_hit`) **and** `abs(ordering_inflation_delta) <= max(0.015, 2.5 * unbiased_permuted_mrr_std)` across `--n-perms` seeded shuffles at top-`--k-cutoff`. | `as_ordered_mrr`, `unbiased_permuted_mrr_mean`, `unbiased_permuted_mrr_std`, `ordering_inflation_delta` (`as_ordered_mrr - unbiased_permuted_mrr_mean`) | `z_score` (`ordering_inflation_delta / max(unbiased_permuted_mrr_std, 1e-6)`) |
| **Gate 3** (`pose_audit`) | At least 1 valid complex (`min_heavy_dist_a is not None`), `empty_or_invalid_count == 0`, `steric_clash_count == 0` (all heavy-atom protein–ligand distances `>= --min-prot-dist`, default `2.0 A`), **and** `pocket_drift_outlier_count == 0` (all ligand centroid distances from the median/reference pocket anchor `<= --max-centroid-drift`, default `6.5 A`). | `n_structures`, `empty_or_invalid_count`, `steric_clash_count`, `pocket_drift_outlier_count`, `min_heavy_dist_a`, `max_centroid_drift_a`, `steric_clash_files`, `drift_outlier_files` | `median_heavy_dist_a` |
| **Gate 4** (`fe_audit`) | Non-empty unique `ligand_id`s (`n_rows >= 1`, no blank, whitespace, or `NaN`/`None`/`null`/`<na>` tokens), finite `dg` within `[-18.0, -2.0] kcal/mol`, spread `dg_cv >= 0.02`, finite `unc > 0` (`unc_min > 0`), **and** (when `--edges-csv` is supplied) valid endpoint IDs with finite `ddg` satisfying `cycle_closure_max_err_kcal <= 0.01 kcal/mol`. | `n_rows`, `dg_min`, `dg_max`, `dg_cv`, `unc_min`, `cycle_closure_max_err_kcal` (`0.0` when `--edges-csv` is omitted; `null` on missing/non-finite edge schema failure) | None (every returned metric in `fe_audit` summarizes a gated condition) |
| **Gate 5** (`grouped_variance_audit`) | Non-empty finite `y_true` and `y_pred`, `Var(y_true) > 1e-12`, **and** `recommend_group_centering == false` (where `recommend_group_centering` is `between_group_variance_share >= --max-between-var-share`, default `0.50`). Groups with fewer than 3 rows are skipped only when computing `mean_within_group_pearson_r` and do not fail the gate on their own. | `between_group_variance_share`, `recommend_group_centering` | `pooled_pearson_r`, `mean_within_group_pearson_r` (computed over groups with `>= 3` rows and non-zero within-group std), `pooled_illusion_gap` (`pooled_pearson_r - mean_within_group_pearson_r`) |

## CLI Flag Reference

| Gate | Flags & Defaults |
|---|---|
| **Gate 1** | `--train-smiles PATH`, `--test-smiles PATH`, `--smiles-col COL` (auto-detects `smiles`/`smi` or col 0 in CSV), `--tanimoto-thresh FLOAT` (`0.85`) |
| **Gate 2** | `--pools-json PATH`, `--truth-json PATH`, `--k-cutoff INT` (`25`), `--n-perms INT` (`20`), `--seed INT` (`42`) |
| **Gate 3** | `--pose-archive PATH` (`.pdb` or `.zip`), `--min-prot-dist FLOAT` (`2.0`), `--max-centroid-drift FLOAT` (`6.5`) |
| **Gate 4** | `--fe-csv PATH`, `--edges-csv PATH` (optional), `--id-col COL`, `--val-col COL`, `--unc-col COL`, `--ddg-col COL` |
| **Gate 5** | `--grouped-csv PATH`, `--group-col COL` (default col 0), `--y-true-col COL` (default col 1), `--y-pred-col COL` (default col 2), `--max-between-var-share FLOAT` (`0.50`) |

## Input Schemas & Minimal Working Examples

Every gate validates its input schema fail-closed (malformed schemas exit with code `2`; failed scientific checks exit with code `1`). Every code block below is directly valid and copy-pasteable.

### Gate 1 — Chemical Split Leakage (`--train-smiles`, `--test-smiles`)
- **`.smi` / `.txt` format**: One SMILES token per non-empty line (`#` comments and trailing molecule names after whitespace are ignored).
- **`.csv` format**: Auto-detects `smiles` or `smi` column (override with `--smiles-col`).

`train.smi`:
```text
# train.smi
c1ccccc1CCN phenethylamine
CCO ethanol
```

`test.smi`:
```text
# test.smi
CC1CCCCC1C(=O)O cyclohexylpropanoic_acid
CCC(=O)O propionic_acid
```

### Gate 2 — Candidate-Pool Ranking Bias (`--pools-json`, `--truth-json`)
- **`pools.json` schema**: Strict JSON object `dict[str, list[str]]` mapping each non-empty `query_id` string to an **ordered list of non-empty candidate ID strings**. Do **not** pass nested `[id, score]` pairs, `{"id": ..., "score": ...}` objects, or `//` comments (non-string candidate entries or disjoint query IDs fail closed with exit code `2`; pools with zero ground-truth matches fail closed with exit code `1`).
- **`truth.json` schema**: Strict JSON object `dict[str, str]` mapping each `query_id` string to its single ground-truth candidate ID string.

`pools.json` (minimal unbiased pool example):
```json
{
  "Q1": ["cand_b", "cand_a", "cand_c"],
  "Q2": ["cand_d", "cand_e", "cand_f"],
  "Q3": ["cand_i", "cand_g", "cand_h"]
}
```

`truth.json`:
```json
{
  "Q1": "cand_a",
  "Q2": "cand_f",
  "Q3": "cand_g"
}
```

### Gate 3 — 3D Pose Geometry (`--pose-archive`)
- **Format**: Single `.pdb` file or `.zip` archive of `.pdb` complexes containing standard fixed-width PDB `ATOM  ` (protein) and `HETATM` / `LIG` (ligand) records (`columns 31-54` finite `x, y, z` coordinates in Angstroms). Truncated, overflowed (`********`), or `NaN` coordinate lines fail closed (`empty_or_invalid_count > 0`, exit code `1`).

`pose.pdb`:
```text
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
HETATM    2  C1  LIG A 999       3.500   0.000   0.000  1.00 20.00           C
```

### Gate 4 — Prospective Free-Energy Submission (`--fe-csv`, optional `--edges-csv`)
- **`predictions.csv` schema**: 3-column (`id,dg,unc`) or `>= 4`-column (`id,smiles,dg,unc`) CSV. By default, column resolution is positional (`col 0, col 1, col 2` for 3-column CSVs; `col 0, col 2, col 3` for `>= 4`-column CSVs) regardless of header names; pass `--id-col`, `--val-col`, and `--unc-col` to select columns explicitly by header name. Requires unique, non-empty `ligand_id` values (blank, whitespace, or `NaN` IDs fail closed with exit code `1`), finite `dg` in `[-18.0, -2.0] kcal/mol` with `CV >= 0.02`, and finite `unc > 0`.
- **`edges.csv` schema**: 3-column (`src,dst,ddg`) CSV (default `ddg` is positional `col 2`; override via `--ddg-col`) where `|ddg - (dg[dst] - dg[src])| <= 0.01 kcal/mol`.

`predictions.csv`:
```csv
ligand_id,dg_kcal,unc_kcal
L1,-8.5,0.4
L2,-9.2,0.5
L3,-7.8,0.3
```

`edges.csv`:
```csv
src,dst,ddg
L1,L2,-0.7
L2,L3,1.4
L1,L3,0.7
```

### Gate 5 — Multi-Environment / Grouped Metric Variance (`--grouped-csv`)
- **`env_predictions.csv` schema**: 3-column (`env,y_true,y_pred`) CSV (positional defaults `col 0, col 1, col 2`; override via `--group-col`, `--y-true-col`, `--y-pred-col`) with finite numeric targets and predictions. Include at least 3 rows per group when evaluating within-group Pearson correlation (`mean_within_group_pearson_r` skips groups with fewer than 3 rows).

`env_predictions.csv`:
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
4. **`audit_free_energy_submission`**: Prospective binding free-energy (`kcal/mol`) spread (`CV >= 0.02`), positive uncertainties, and per-edge perturbation thermodynamic consistency (`|ddg - (dg[dst] - dg[src])| <= 0.01 kcal/mol`).
5. **`audit_grouped_metric_variance`**: Between-environment mean dominance (`recommend_group_centering`) vs within-environment Pearson `r` decomposition.

## Reproducible Method Reports
- [OpenBind Blind Challenge 1 — Zika NS2B-NS3 3D Template-Guided Pose Pipeline (v1.1)](docs/OPENBIND_ZIKA_V1_1_METHOD_REPORT.md)
- [Alchemistry 2027 Antiviral Blind Challenge — DENV-2 NS2B-NS3 3D Crystal-Tethered + 3-Kernel RKHS Hybrid (v2)](docs/ALCHEMISTRY_2027_DENV2_V2_METHOD_REPORT.md)
- [Enveda CASMI 2026 — MassSpecGym Hybrid Spectral Retrieval & Single-Bond Fragmentation Tail Reranker](docs/ENVEDA_CASMI26_METHOD_REPORT.md)
- [2026 Genomes to Fields (G2F) Maize GxE — Two-Stage Environment-Centered GD-BLUP + Reaction-Norm Stacker](docs/G2F_2026_GXE_METHOD_REPORT.md)

## Status & Scope
- **Current version:** `1.0.1` (MIT License, single maintainer).
- **Verification suite:** `python3 -B -m unittest discover -s tests` runs 17 CLI, schema-validation, and community-health tests without network access or `rdkit`; `python3 -B -m unittest test_molaudit_ci.py` runs 3 additional RDKit/API gate tests in CI (20 unit tests total on Python 3.11).
- **Scope:** Deterministic audit checks establish only the stated mathematical or geometric invariants on the supplied files; passing a gate does not guarantee experimental binding affinity or absence of unmodeled assay bias.

## How to Cite

Machine-readable citation metadata (CFF 1.2.0, ORCID `0009-0008-9737-4477`) is available in [`CITATION.cff`](CITATION.cff). When citing a specific audit run in a paper or benchmark report, record the `molaudit-ci` version (`1.0.1`) and repository commit SHA alongside the JSON audit output.
