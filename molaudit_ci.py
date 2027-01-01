#!/usr/bin/env python3
"""MolAudit-CI v1.0.1 — Deterministic Scientific Leakage, Ranking-Bias & 3D Pose Auditor.

License: MIT
Implements 5 production gates discovered across computational biology benchmarks:
  1. Chemical Split Leakage Gate (Tautomer InChIKey14, Bemis-Murcko Scaffold, ECFP4 Tanimoto Twins)
  2. Candidate-Pool Tie-Break Bias Gate (Seeded K-Permutation MRR Inflation Test)
  3. 3D Protein-Ligand Pose Geometry Gate (Heavy-Atom Steric Clash & Pocket Centroid Drift)
  4. Prospective Free-Energy Calibration & Cycle-Closure Gate (DeltaG Spread, Uncertainties, DeltaDeltaG)
  5. Multi-Environment / Grouped Metric Alignment Gate (Between-Group Variance Dominance Check)
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__version__ = "1.0.1"

_RDKIT_CACHE: tuple[Any, Any, Any, Any, Any] | None = None
_BAD_ID_TOKENS = {"", "nan", "none", "null", "<na>"}


def _load_rdkit() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import RDKit so CLI --help/--version and Gates 2-5 run without rdkit installed."""
    global _RDKIT_CACHE
    if _RDKIT_CACHE is not None:
        return _RDKIT_CACHE
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Gate 1 (chemical_split_leakage) requires rdkit. "
            "Install with: pip install 'molaudit-ci[chem]' or pip install rdkit"
        ) from exc
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    _RDKIT_CACHE = (Chem, DataStructs, AllChem, MurckoScaffold, taut)
    return _RDKIT_CACHE


def _morgan_fp(Chem: Any, AllChem: Any, mol: Any) -> Any:
    """Compute 2048-bit radius-2 Morgan fingerprint across RDKit 2023-2026 without deprecation noise."""
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        return gen.GetFingerprint(mol)
    except Exception:
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def canonical_ik14(smiles: str) -> str | None:
    Chem, _, _, _, taut = _load_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        cm = taut.Canonicalize(mol)
        ik = Chem.MolToInchiKey(cm)
        return ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        return None


def murcko_smiles(smiles: str) -> str | None:
    Chem, _, _, MurckoScaffold, _ = _load_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""


def audit_chemical_split_leakage(
    train_smiles: list[str],
    test_smiles: list[str],
    tanimoto_thresh: float = 0.85,
) -> dict[str, Any]:
    """Gate 1: Detect exact tautomer InChIKey14, Murcko scaffold, and high-Tanimoto leakage."""
    Chem, DataStructs, AllChem, _, _ = _load_rdkit()
    tr_ik, tr_scaf, tr_fps = set(), set(), []
    valid_train = 0
    for s in train_smiles:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            continue
        valid_train += 1
        ik = canonical_ik14(s)
        if ik:
            tr_ik.add(ik)
        sc = murcko_smiles(s)
        if sc:
            tr_scaf.add(sc)
        tr_fps.append(_morgan_fp(Chem, AllChem, mol))

    ik_leaks, scaf_leaks, tanimoto_twins = 0, 0, 0
    valid_test = 0
    max_sims: list[float] = []
    for s in test_smiles:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            continue
        valid_test += 1
        ik = canonical_ik14(s)
        if ik and ik in tr_ik:
            ik_leaks += 1
        sc = murcko_smiles(s)
        if sc and sc in tr_scaf:
            scaf_leaks += 1
        if tr_fps:
            fp = _morgan_fp(Chem, AllChem, mol)
            sims = DataStructs.BulkTanimotoSimilarity(fp, tr_fps)
            ms = float(max(sims))
            max_sims.append(ms)
            if ms >= tanimoto_thresh:
                tanimoto_twins += 1

    n_te = max(1, len(test_smiles))
    passed = valid_train > 0 and valid_test > 0 and ik_leaks == 0
    return {
        "gate": "chemical_split_leakage",
        "passed": passed,
        "strict_scaffold_disjoint": passed and scaf_leaks == 0,
        "n_train": len(train_smiles),
        "n_test": len(test_smiles),
        "exact_ik14_leak_count": ik_leaks,
        "murcko_scaffold_overlap_count": scaf_leaks,
        "murcko_scaffold_overlap_rate": round(scaf_leaks / n_te, 4),
        "tanimoto_twin_count": tanimoto_twins,
        "median_nn_tanimoto": round(float(np.median(max_sims)), 4) if max_sims else 0.0,
    }


def _validate_ranking_bias_inputs(
    pools: dict[str, list[str]],
    truth_map: dict[str, str],
    k_cutoff: int,
    n_perms: int,
) -> None:
    if not isinstance(pools, dict) or not pools:
        raise ValueError(
            "Invalid pools schema: expected a non-empty JSON object mapping query_id -> list of candidate ID strings "
            '(e.g. {"q1": ["cand_a", "cand_b"]}).'
        )
    if not isinstance(truth_map, dict) or not truth_map:
        raise ValueError(
            "Invalid truth schema: expected a non-empty JSON object mapping query_id -> true candidate ID string "
            '(e.g. {"q1": "cand_a"}).'
        )
    if k_cutoff < 1 or n_perms < 1:
        raise ValueError(f"k_cutoff ({k_cutoff}) and n_perms ({n_perms}) must both be >= 1.")

    for qid, cands in pools.items():
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Invalid pools query key {qid!r}: query IDs must be non-empty strings.")
        if not isinstance(cands, (list, tuple)):
            raise ValueError(
                f"Invalid pools schema for query {qid!r}: expected list of candidate ID strings, "
                f"got {type(cands).__name__}."
            )
        for item in cands:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Invalid pools schema for query {qid!r}: candidate entries must be non-empty ID strings "
                    f"(not [id, score] pairs or objects), got {item!r} ({type(item).__name__})."
                )

    for qid, true_id in truth_map.items():
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Invalid truth query key {qid!r}: query IDs must be non-empty strings.")
        if not isinstance(true_id, str) or not true_id.strip():
            raise ValueError(
                f"Invalid truth schema for query {qid!r}: expected non-empty candidate ID string, "
                f"got {true_id!r} ({type(true_id).__name__})."
            )

    if set(truth_map.keys()).isdisjoint(pools.keys()):
        raise ValueError("Invalid Gate 2 inputs: pools and truth share no common query IDs.")


def audit_candidate_pool_ranking_bias(
    pools: dict[str, list[str]],
    truth_map: dict[str, str],
    k_cutoff: int = 25,
    n_perms: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Gate 2: Detect ordering / lexicographical tie-break inflation in candidate pools."""
    _validate_ranking_bias_inputs(pools, truth_map, k_cutoff=k_cutoff, n_perms=n_perms)

    def _mrr(order_map: dict[str, list[str]]) -> float:
        rrs = []
        for qid, true_id in truth_map.items():
            cands = order_map.get(qid, [])[:k_cutoff]
            rk = 0
            for idx, c in enumerate(cands, 1):
                if c == true_id:
                    rk = idx
                    break
            rrs.append(1.0 / rk if rk > 0 else 0.0)
        return float(np.mean(rrs)) if rrs else 0.0

    as_is_mrr = _mrr(pools)
    rng = np.random.default_rng(seed)
    perm_mrrs = []
    for _ in range(n_perms):
        perm_map = {}
        for qid, cands in pools.items():
            arr = list(cands)
            rng.shuffle(arr)
            perm_map[qid] = arr
        perm_mrrs.append(_mrr(perm_map))

    mu = float(np.mean(perm_mrrs))
    sd = float(np.std(perm_mrrs, ddof=1)) if len(perm_mrrs) > 1 else 0.0
    inflation = as_is_mrr - mu
    z_score = inflation / max(sd, 1e-6)
    any_hit = any(true_id in pools.get(qid, ()) for qid, true_id in truth_map.items())
    return {
        "gate": "candidate_pool_ranking_bias",
        "passed": bool(any_hit and abs(inflation) <= max(0.015, 2.5 * sd)),
        "as_ordered_mrr": round(as_is_mrr, 4),
        "unbiased_permuted_mrr_mean": round(mu, 4),
        "unbiased_permuted_mrr_std": round(sd, 4),
        "ordering_inflation_delta": round(inflation, 4),
        "z_score": round(z_score, 2),
    }


def _parse_pdb_coords(pdb_text: str) -> tuple[np.ndarray, np.ndarray]:
    prot_xyz: list[list[float]] = []
    lig_xyz: list[list[float]] = []
    bad_sentinel = (
        np.full((1, 3), np.nan, dtype=np.float64),
        np.full((1, 3), np.nan, dtype=np.float64),
    )
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            return bad_sentinel
        resname = line[17:20].strip()
        elem_col = line[76:78].strip().upper() if len(line) >= 78 else ""
        atom_col = line[12:16].strip().lstrip("0123456789").upper()
        if not elem_col and not atom_col:
            return bad_sentinel
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            return bad_sentinel
        if not np.isfinite(xyz).all():
            return bad_sentinel
        elem = elem_col or atom_col[0]
        if elem == "H":
            continue
        if resname in ("HOH", "WAT", "ZN", "NA", "CL", "MG", "SO4", "DMS", "EDO"):
            continue
        if line.startswith("ATOM  "):
            prot_xyz.append(xyz)
        elif resname in ("LIG", "UNL", "MOL", "DRG") or line.startswith("HETATM"):
            lig_xyz.append(xyz)
    p_arr = np.array(prot_xyz, dtype=np.float64) if prot_xyz else np.empty((0, 3), dtype=np.float64)
    l_arr = np.array(lig_xyz, dtype=np.float64) if lig_xyz else np.empty((0, 3), dtype=np.float64)
    return p_arr, l_arr


def audit_3d_pose_geometry(
    path: Path,
    min_prot_dist_a: float = 2.0,
    max_centroid_drift_a: float = 6.5,
    ref_centroid: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Gate 3: Audit single PDB or .zip of 3D complexes for steric clashes & pocket drift."""
    path = Path(path)
    entries: list[tuple[str, str]] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for n in sorted(zf.namelist()):
                if n.lower().endswith(".pdb") and not n.endswith("/"):
                    entries.append((n, zf.read(n).decode("utf-8", errors="replace")))
    else:
        entries.append((path.name, path.read_text(encoding="utf-8", errors="replace")))

    min_dists: list[float] = []
    centroids: list[np.ndarray] = []
    valid_names: list[str] = []
    clash_files: list[tuple[str, float]] = []
    empty_files: list[str] = []
    for name, text in entries:
        p_xyz, l_xyz = _parse_pdb_coords(text)
        if (
            len(p_xyz) == 0
            or len(l_xyz) == 0
            or not np.isfinite(p_xyz).all()
            or not np.isfinite(l_xyz).all()
        ):
            empty_files.append(name)
            continue
        dmat = np.linalg.norm(p_xyz[:, None, :] - l_xyz[None, :, :], axis=-1)
        md = float(dmat.min())
        min_dists.append(md)
        centroids.append(l_xyz.mean(axis=0))
        valid_names.append(name)
        if md < min_prot_dist_a:
            clash_files.append((name, round(md, 3)))

    drift_outliers: list[tuple[str, float]] = []
    max_drift = 0.0
    if centroids:
        c_arr = np.vstack(centroids)
        anchor = np.array(ref_centroid, dtype=np.float64) if ref_centroid is not None else np.median(c_arr, axis=0)
        drifts = np.linalg.norm(c_arr - anchor[None, :], axis=-1)
        max_drift = float(drifts.max())
        for name, dr in zip(valid_names, drifts):
            if float(dr) > max_centroid_drift_a:
                drift_outliers.append((name, round(float(dr), 3)))

    passed = (
        len(empty_files) == 0
        and len(clash_files) == 0
        and len(drift_outliers) == 0
        and len(min_dists) > 0
    )
    return {
        "gate": "3d_pose_geometry",
        "passed": passed,
        "n_structures": len(entries),
        "empty_or_invalid_count": len(empty_files),
        "steric_clash_count": len(clash_files),
        "pocket_drift_outlier_count": len(drift_outliers),
        "min_heavy_dist_a": round(float(min(min_dists)), 3) if min_dists else None,
        "median_heavy_dist_a": round(float(np.median(min_dists)), 3) if min_dists else None,
        "max_centroid_drift_a": round(max_drift, 3),
        "steric_clash_files": [name for name, _ in clash_files],
        "drift_outlier_files": [name for name, _ in drift_outliers],
    }


def audit_free_energy_submission(
    pred_df: pd.DataFrame,
    id_col: str,
    val_col: str,
    unc_col: str,
    edges_df: pd.DataFrame | None = None,
    ddg_col: str | None = None,
) -> dict[str, Any]:
    """Gate 4: Audit prospective DeltaG kcal/mol predictions, uncertainties & cycle closure."""
    if len(pred_df) == 0:
        return {
            "gate": "free_energy_submission",
            "passed": False,
            "n_rows": 0,
            "dg_min": None,
            "dg_max": None,
            "dg_cv": 0.0,
            "unc_min": None,
            "cycle_closure_max_err_kcal": 0.0,
        }

    vals = pd.to_numeric(pred_df[val_col], errors="coerce").to_numpy(dtype=np.float64)
    uncs = pd.to_numeric(pred_df[unc_col], errors="coerce").to_numpy(dtype=np.float64)
    raw_ids = pred_df[id_col]
    missing_id = bool(raw_ids.isna().any())
    stripped_ids = ["" if pd.isna(v) else str(v).strip() for v in raw_ids.tolist()]
    unique_ids_ok = bool(
        not missing_id
        and all(s.lower() not in _BAD_ID_TOKENS for s in stripped_ids)
        and len(set(stripped_ids)) == len(pred_df)
    )
    finite_ok = bool(np.isfinite(vals).all() and np.isfinite(uncs).all())
    pos_unc_ok = bool((uncs > 0.0).all()) if finite_ok else False
    range_ok = bool(((vals >= -18.0) & (vals <= -2.0)).all()) if finite_ok else False
    cv = float(np.std(vals) / max(abs(float(np.mean(vals))), 1e-6)) if finite_ok else 0.0
    spread_ok = cv >= 0.02

    cycle_max_err: float | None = 0.0
    cycle_ok = True
    if edges_df is not None and ddg_col is not None:
        if edges_df.shape[1] < 2 or ddg_col not in edges_df.columns:
            cycle_ok = False
            cycle_max_err = None
        elif len(edges_df) > 0:
            id_to_dg = dict(zip(stripped_ids, vals))
            ddg_vals = pd.to_numeric(edges_df[ddg_col], errors="coerce").to_numpy(dtype=np.float64)
            errs: list[float] = []
            for idx, (_, r) in enumerate(edges_df.iterrows()):
                raw_a, raw_b = r.iloc[0], r.iloc[1]
                a = "" if pd.isna(raw_a) else str(raw_a).strip()
                b = "" if pd.isna(raw_b) else str(raw_b).strip()
                ddg = float(ddg_vals[idx])
                if (
                    a.lower() in _BAD_ID_TOKENS
                    or b.lower() in _BAD_ID_TOKENS
                    or a not in id_to_dg
                    or b not in id_to_dg
                    or not np.isfinite(ddg)
                    or not np.isfinite(id_to_dg[a])
                    or not np.isfinite(id_to_dg[b])
                ):
                    cycle_ok = False
                    cycle_max_err = None
                    break
                errs.append(abs(ddg - (id_to_dg[b] - id_to_dg[a])))
            if cycle_ok and errs:
                arr_err = np.asarray(errs, dtype=np.float64)
                if not np.isfinite(arr_err).all():
                    cycle_ok = False
                    cycle_max_err = None
                else:
                    cycle_max_err = float(np.max(arr_err))
                    cycle_ok = cycle_max_err <= 1e-2

    return {
        "gate": "free_energy_submission",
        "passed": bool(unique_ids_ok and finite_ok and pos_unc_ok and range_ok and spread_ok and cycle_ok),
        "n_rows": len(pred_df),
        "dg_min": round(float(np.min(vals)), 4) if finite_ok else None,
        "dg_max": round(float(np.max(vals)), 4) if finite_ok else None,
        "dg_cv": round(cv, 4),
        "unc_min": round(float(np.min(uncs)), 4) if finite_ok else None,
        "cycle_closure_max_err_kcal": round(cycle_max_err, 5) if cycle_max_err is not None else None,
    }


def audit_grouped_metric_variance(
    df: pd.DataFrame,
    group_col: str,
    y_true_col: str,
    y_pred_col: str,
    max_between_var_share: float = 0.50,
) -> dict[str, Any]:
    """Gate 5: Quantify between-group mean dominance vs within-group Pearson r."""
    if len(df) == 0:
        return {
            "gate": "grouped_metric_variance",
            "passed": False,
            "between_group_variance_share": 0.0,
            "pooled_pearson_r": 0.0,
            "mean_within_group_pearson_r": 0.0,
            "pooled_illusion_gap": 0.0,
            "recommend_group_centering": False,
        }

    y = pd.to_numeric(df[y_true_col], errors="coerce").to_numpy(dtype=np.float64)
    p = pd.to_numeric(df[y_pred_col], errors="coerce").to_numpy(dtype=np.float64)
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        return {
            "gate": "grouped_metric_variance",
            "passed": False,
            "between_group_variance_share": 0.0,
            "pooled_pearson_r": 0.0,
            "mean_within_group_pearson_r": 0.0,
            "pooled_illusion_gap": 0.0,
            "recommend_group_centering": False,
        }

    y_std = float(np.std(y))
    p_std = float(np.std(p))
    pooled_r = float(np.corrcoef(y, p)[0, 1]) if y_std > 1e-12 and p_std > 1e-12 else 0.0

    work = pd.DataFrame({"g": df[group_col].astype(str), "yt": y, "yp": p})
    g_means = work.groupby("g")["yt"].transform("mean").to_numpy(dtype=np.float64)
    y_var = float(np.var(y))
    between_var_share = float(np.var(g_means) / y_var) if y_var > 1e-12 else 0.0

    within_rs: list[float] = []
    for _, grp in work.groupby("g"):
        if len(grp) < 3:
            continue
        yt = grp["yt"].to_numpy(dtype=np.float64)
        yp = grp["yp"].to_numpy(dtype=np.float64)
        if float(np.std(yt)) > 1e-12 and float(np.std(yp)) > 1e-12:
            within_rs.append(float(np.corrcoef(yt, yp)[0, 1]))
    mean_within_r = float(np.mean(within_rs)) if within_rs else 0.0
    illusion_gap = pooled_r - mean_within_r
    recommend_centering = bool(between_var_share >= max_between_var_share)
    return {
        "gate": "grouped_metric_variance",
        "passed": bool(y_var > 1e-12 and not recommend_centering),
        "between_group_variance_share": round(between_var_share, 4),
        "pooled_pearson_r": round(pooled_r, 4),
        "mean_within_group_pearson_r": round(mean_within_r, 4),
        "pooled_illusion_gap": round(illusion_gap, 4),
        "recommend_group_centering": recommend_centering,
    }


def _read_smiles_file(path: Path, smiles_col: str | None = None) -> list[str]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if df.shape[1] == 0:
            raise ValueError(f"SMILES CSV '{path}' has no columns.")
        col = smiles_col
        if col is None:
            lowered = {str(c).strip().lower(): str(c) for c in df.columns}
            col = lowered.get("smiles") or lowered.get("smi") or str(df.columns[0])
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in '{path}'.")
        return [str(x).strip() for x in df[col].dropna().tolist() if str(x).strip()]
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        token = s.split()[0]
        if token.lower() in ("smiles", "smi") and not out:
            continue
        out.append(token)
    return out


def _resolve_fe_columns(
    df: pd.DataFrame,
    id_col: str | None,
    val_col: str | None,
    unc_col: str | None,
) -> tuple[str, str, str]:
    cols = [str(c) for c in df.columns]
    if len(cols) < 3:
        raise ValueError(
            f"Free-energy CSV must have at least 3 columns (id, dg, unc); got {len(cols)}: {cols}"
        )
    resolved_id = id_col or cols[0]
    if val_col and unc_col:
        resolved_val, resolved_unc = val_col, unc_col
    elif len(cols) == 3:
        resolved_val = val_col or cols[1]
        resolved_unc = unc_col or cols[2]
    else:
        resolved_val = val_col or cols[2]
        resolved_unc = unc_col or cols[3]
    for c in (resolved_id, resolved_val, resolved_unc):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in free-energy CSV columns {cols}.")
    return resolved_id, resolved_val, resolved_unc


def run_cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="molaudit-ci",
        description="MolAudit-CI deterministic scientific benchmark & submission auditor",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    # Gate 1: Chemical split leakage
    ap.add_argument("--train-smiles", type=Path, help="Gate 1: train SMILES file (.smi/.txt/.csv)")
    ap.add_argument("--test-smiles", type=Path, help="Gate 1: test SMILES file (.smi/.txt/.csv)")
    ap.add_argument("--smiles-col", default=None, help="Gate 1: SMILES column name when input is CSV")
    ap.add_argument("--tanimoto-thresh", type=float, default=0.85, help="Gate 1: ECFP4 Tanimoto threshold")

    # Gate 2: Candidate-pool ranking bias
    ap.add_argument("--pools-json", type=Path, help="Gate 2: JSON mapping query_id -> ordered candidate ID list")
    ap.add_argument("--truth-json", type=Path, help="Gate 2: JSON mapping query_id -> true candidate ID string")
    ap.add_argument("--k-cutoff", type=int, default=25, help="Gate 2: top-K MRR cutoff")
    ap.add_argument("--n-perms", type=int, default=20, help="Gate 2: permutation count")
    ap.add_argument("--seed", type=int, default=42, help="Gate 2: RNG seed")

    # Gate 3: 3D pose geometry
    ap.add_argument("--pose-archive", type=Path, help="Gate 3: .pdb or .zip archive of 3D complexes")
    ap.add_argument("--min-prot-dist", type=float, default=2.0, help="Gate 3: minimum heavy-atom distance (A)")
    ap.add_argument("--max-centroid-drift", type=float, default=6.5, help="Gate 3: maximum pocket centroid drift (A)")

    # Gate 4: Prospective free-energy submission
    ap.add_argument("--fe-csv", type=Path, help="Gate 4: prospective free-energy predictions CSV")
    ap.add_argument("--edges-csv", type=Path, default=None, help="Gate 4: perturbation edges CSV")
    ap.add_argument("--id-col", default=None, help="Gate 4: ligand ID column name")
    ap.add_argument("--val-col", default=None, help="Gate 4: DeltaG prediction column name")
    ap.add_argument("--unc-col", default=None, help="Gate 4: uncertainty column name")
    ap.add_argument("--ddg-col", default=None, help="Gate 4: edge DeltaDeltaG column name")

    # Gate 5: Grouped metric variance
    ap.add_argument("--grouped-csv", type=Path, help="Gate 5: multi-environment / grouped predictions CSV")
    ap.add_argument("--group-col", default=None, help="Gate 5: group/environment column name (default: col 0)")
    ap.add_argument("--y-true-col", default=None, help="Gate 5: ground-truth column name (default: col 1)")
    ap.add_argument("--y-pred-col", default=None, help="Gate 5: prediction column name (default: col 2)")
    ap.add_argument(
        "--max-between-var-share",
        type=float,
        default=0.50,
        help="Gate 5: maximum uncentered between-group variance share",
    )

    args = ap.parse_args(argv)

    if bool(args.train_smiles) != bool(args.test_smiles):
        print("error: Gate 1 requires both --train-smiles and --test-smiles.", file=sys.stderr)
        return 2
    if bool(args.pools_json) != bool(args.truth_json):
        print("error: Gate 2 requires both --pools-json and --truth-json.", file=sys.stderr)
        return 2

    any_gate = any(
        (
            args.train_smiles and args.test_smiles,
            args.pools_json and args.truth_json,
            args.pose_archive,
            args.fe_csv,
            args.grouped_csv,
        )
    )
    if not any_gate:
        ap.print_usage(sys.stderr)
        print(
            "molaudit-ci: error: select at least one audit gate "
            "(--train-smiles/--test-smiles, --pools-json/--truth-json, "
            "--pose-archive, --fe-csv, or --grouped-csv).",
            file=sys.stderr,
        )
        return 2

    out: dict[str, dict[str, Any]] = {}
    try:
        if args.train_smiles and args.test_smiles:
            tr = _read_smiles_file(args.train_smiles, args.smiles_col)
            te = _read_smiles_file(args.test_smiles, args.smiles_col)
            out["split_leakage_audit"] = audit_chemical_split_leakage(tr, te, args.tanimoto_thresh)

        if args.pools_json and args.truth_json:
            pools = json.loads(args.pools_json.read_text(encoding="utf-8"))
            truth = json.loads(args.truth_json.read_text(encoding="utf-8"))
            if not isinstance(pools, dict) or not isinstance(truth, dict):
                raise ValueError("--pools-json and --truth-json must decode to JSON objects.")
            out["ranking_bias_audit"] = audit_candidate_pool_ranking_bias(
                pools, truth, k_cutoff=args.k_cutoff, n_perms=args.n_perms, seed=args.seed
            )

        if args.pose_archive:
            if not args.pose_archive.is_file():
                raise FileNotFoundError(f"Pose file or archive not found: {args.pose_archive}")
            out["pose_audit"] = audit_3d_pose_geometry(
                args.pose_archive,
                min_prot_dist_a=args.min_prot_dist,
                max_centroid_drift_a=args.max_centroid_drift,
            )

        if args.fe_csv:
            if not args.fe_csv.is_file():
                raise FileNotFoundError(f"Free-energy CSV not found: {args.fe_csv}")
            df = pd.read_csv(args.fe_csv)
            id_c, val_c, unc_c = _resolve_fe_columns(df, args.id_col, args.val_col, args.unc_col)
            ed = None
            ddg_c = None
            if args.edges_csv:
                if not args.edges_csv.is_file():
                    raise FileNotFoundError(f"Edges CSV not found: {args.edges_csv}")
                ed = pd.read_csv(args.edges_csv)
                if ed.shape[1] < 3 and not args.ddg_col:
                    raise ValueError(
                        f"Edges CSV must have at least 3 columns (src, dst, ddg); got {ed.shape[1]}."
                    )
                ddg_c = args.ddg_col or str(ed.columns[2])
            out["fe_audit"] = audit_free_energy_submission(df, id_c, val_c, unc_c, ed, ddg_c)

        if args.grouped_csv:
            if not args.grouped_csv.is_file():
                raise FileNotFoundError(f"Grouped CSV not found: {args.grouped_csv}")
            gdf = pd.read_csv(args.grouped_csv)
            if gdf.shape[1] < 3:
                raise ValueError(
                    f"Grouped CSV must have at least 3 columns (group, y_true, y_pred); got {gdf.shape[1]}."
                )
            g_col = args.group_col or str(gdf.columns[0])
            yt_col = args.y_true_col or str(gdf.columns[1])
            yp_col = args.y_pred_col or str(gdf.columns[2])
            for c in (g_col, yt_col, yp_col):
                if c not in gdf.columns:
                    raise ValueError(f"Column '{c}' not found in grouped CSV columns {list(gdf.columns)}.")
            out["grouped_variance_audit"] = audit_grouped_metric_variance(
                gdf, g_col, yt_col, yp_col, max_between_var_share=args.max_between_var_share
            )
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        print(f"molaudit-ci: error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(out, indent=2))
    all_passed = all(bool(section.get("passed", False)) for section in out.values())
    return 0 if all_passed else 1


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
