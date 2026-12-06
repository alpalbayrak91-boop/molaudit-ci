#!/usr/bin/env python3
"""MolAudit-CI v1.0.0 — Deterministic Scientific Leakage, Ranking-Bias & 3D Pose Auditor.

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
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()


def canonical_ik14(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        cm = _TAUT.Canonicalize(mol)
        ik = Chem.MolToInchiKey(cm)
        return ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        return None


def murcko_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""


def audit_chemical_split_leakage(
    train_smiles: list[str],
    test_smiles: list[str],
    tanimoto_thresh: float = 0.85,
) -> dict:
    """Gate 1: Detect exact tautomer InChIKey14, Murcko scaffold, and high-Tanimoto leakage."""
    tr_ik, tr_scaf, tr_fps = set(), set(), []
    for s in train_smiles:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            continue
        ik = canonical_ik14(s)
        if ik:
            tr_ik.add(ik)
        sc = murcko_smiles(s)
        if sc:
            tr_scaf.add(sc)
        tr_fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))

    ik_leaks, scaf_leaks, tanimoto_twins = 0, 0, 0
    max_sims = []
    for s in test_smiles:
        mol = Chem.MolFromSmiles(str(s))
        if mol is None:
            continue
        ik = canonical_ik14(s)
        if ik and ik in tr_ik:
            ik_leaks += 1
        sc = murcko_smiles(s)
        if sc and sc in tr_scaf:
            scaf_leaks += 1
        if tr_fps:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            sims = DataStructs.BulkTanimotoSimilarity(fp, tr_fps)
            ms = float(max(sims))
            max_sims.append(ms)
            if ms >= tanimoto_thresh:
                tanimoto_twins += 1

    n_te = max(1, len(test_smiles))
    return {
        "gate": "chemical_split_leakage",
        "passed": ik_leaks == 0,
        "strict_scaffold_disjoint": ik_leaks == 0 and scaf_leaks == 0,
        "n_train": len(train_smiles),
        "n_test": len(test_smiles),
        "exact_ik14_leak_count": ik_leaks,
        "murcko_scaffold_overlap_count": scaf_leaks,
        "murcko_scaffold_overlap_rate": round(scaf_leaks / n_te, 4),
        "tanimoto_twin_count": tanimoto_twins,
        "median_nn_tanimoto": round(float(np.median(max_sims)), 4) if max_sims else 0.0,
    }


def audit_candidate_pool_ranking_bias(
    pools: dict[str, list[str]],
    truth_map: dict[str, str],
    k_cutoff: int = 25,
    n_perms: int = 20,
    seed: int = 42,
) -> dict:
    """Gate 2: Detect ordering / lexicographical tie-break inflation in candidate pools."""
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
    return {
        "gate": "candidate_pool_ranking_bias",
        "passed": abs(inflation) <= max(0.015, 2.5 * sd),
        "as_ordered_mrr": round(as_is_mrr, 4),
        "unbiased_permuted_mrr_mean": round(mu, 4),
        "unbiased_permuted_mrr_std": round(sd, 4),
        "ordering_inflation_delta": round(inflation, 4),
        "z_score": round(z_score, 2),
    }


def _parse_pdb_coords(pdb_text: str) -> tuple[np.ndarray, np.ndarray]:
    prot_xyz, lig_xyz = [], []
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        resname = line[17:20].strip()
        elem = line[76:78].strip().upper() or line[12:16].strip()[0].upper()
        if elem == "H":
            continue
        if resname in ("HOH", "WAT", "ZN", "NA", "CL", "MG", "SO4", "DMS", "EDO"):
            continue
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        if line.startswith("ATOM  "):
            prot_xyz.append(xyz)
        elif resname in ("LIG", "UNL", "MOL", "DRG") or line.startswith("HETATM"):
            lig_xyz.append(xyz)
    return np.array(prot_xyz, dtype=np.float64), np.array(lig_xyz, dtype=np.float64)


def audit_3d_pose_geometry(
    path: Path,
    min_prot_dist_a: float = 2.0,
    max_centroid_drift_a: float = 6.5,
    ref_centroid: tuple[float, float, float] | None = None,
) -> dict:
    """Gate 3: Audit single PDB or .zip of 3D complexes for steric clashes & pocket drift."""
    entries: list[tuple[str, str]] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for n in sorted(zf.namelist()):
                if n.lower().endswith(".pdb") and not n.endswith("/"):
                    entries.append((n, zf.read(n).decode("utf-8", errors="replace")))
    else:
        entries.append((path.name, path.read_text(encoding="utf-8", errors="replace")))

    min_dists = []
    centroids = []
    clash_files = []
    empty_files = []
    for name, text in entries:
        p_xyz, l_xyz = _parse_pdb_coords(text)
        if len(p_xyz) == 0 or len(l_xyz) == 0 or not np.isfinite(l_xyz).all():
            empty_files.append(name)
            continue
        dmat = np.linalg.norm(p_xyz[:, None, :] - l_xyz[None, :, :], axis=-1)
        md = float(dmat.min())
        min_dists.append(md)
        centroids.append(l_xyz.mean(axis=0))
        if md < min_prot_dist_a:
            clash_files.append((name, round(md, 3)))

    drift_outliers = []
    max_drift = 0.0
    if centroids:
        c_arr = np.vstack(centroids)
        anchor = np.array(ref_centroid, dtype=np.float64) if ref_centroid is not None else np.median(c_arr, axis=0)
        drifts = np.linalg.norm(c_arr - anchor[None, :], axis=-1)
        max_drift = float(drifts.max())
        for (name, _), dr in zip(entries, drifts):
            if float(dr) > max_centroid_drift_a:
                drift_outliers.append((name, round(float(dr), 3)))

    passed = len(empty_files) == 0 and len(clash_files) == 0 and len(drift_outliers) == 0 and len(min_dists) > 0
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
    }


def audit_free_energy_submission(
    pred_df: pd.DataFrame,
    id_col: str,
    val_col: str,
    unc_col: str,
    edges_df: pd.DataFrame | None = None,
    ddg_col: str | None = None,
) -> dict:
    """Gate 4: Audit prospective DeltaG kcal/mol predictions, uncertainties & cycle closure."""
    vals = pd.to_numeric(pred_df[val_col], errors="coerce").to_numpy(dtype=np.float64)
    uncs = pd.to_numeric(pred_df[unc_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_ok = bool(np.isfinite(vals).all() and np.isfinite(uncs).all())
    pos_unc_ok = bool((uncs > 0.0).all()) if finite_ok else False
    range_ok = bool(((vals >= -18.0) & (vals <= -2.0)).all()) if finite_ok else False
    cv = float(np.std(vals) / max(abs(float(np.mean(vals))), 1e-6)) if finite_ok else 0.0
    spread_ok = cv >= 0.02

    cycle_max_err = 0.0
    cycle_ok = True
    if edges_df is not None and ddg_col is not None:
        id_to_dg = dict(zip(pred_df[id_col].astype(str), vals))
        errs = []
        for _, r in edges_df.iterrows():
            a = str(r.iloc[0])
            b = str(r.iloc[1])
            ddg = float(r[ddg_col])
            errs.append(abs(ddg - (id_to_dg[b] - id_to_dg[a])))
        cycle_max_err = float(max(errs)) if errs else 0.0
        cycle_ok = cycle_max_err <= 1e-2

    return {
        "gate": "free_energy_submission",
        "passed": finite_ok and pos_unc_ok and range_ok and spread_ok and cycle_ok,
        "n_rows": len(pred_df),
        "dg_min": round(float(np.min(vals)), 4) if finite_ok else None,
        "dg_max": round(float(np.max(vals)), 4) if finite_ok else None,
        "dg_cv": round(cv, 4),
        "unc_min": round(float(np.min(uncs)), 4) if finite_ok else None,
        "cycle_closure_max_err_kcal": round(cycle_max_err, 5),
    }


def audit_grouped_metric_variance(
    df: pd.DataFrame, group_col: str, y_true_col: str, y_pred_col: str
) -> dict:
    """Gate 5: Quantify between-group mean dominance vs within-group Pearson r."""
    y = df[y_true_col].to_numpy(dtype=np.float64)
    p = df[y_pred_col].to_numpy(dtype=np.float64)
    pooled_r = float(np.corrcoef(y, p)[0, 1]) if np.std(y) > 0 and np.std(p) > 0 else 0.0
    g_means = df.groupby(group_col)[y_true_col].transform("mean").to_numpy(dtype=np.float64)
    between_var_share = float(np.var(g_means) / max(np.var(y), 1e-12))

    within_rs = []
    for _, grp in df.groupby(group_col):
        if len(grp) < 3:
            continue
        yt = grp[y_true_col].to_numpy(dtype=np.float64)
        yp = grp[y_pred_col].to_numpy(dtype=np.float64)
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            within_rs.append(float(np.corrcoef(yt, yp)[0, 1]))
    mean_within_r = float(np.mean(within_rs)) if within_rs else 0.0
    illusion_gap = pooled_r - mean_within_r
    return {
        "gate": "grouped_metric_variance",
        "between_group_variance_share": round(between_var_share, 4),
        "pooled_pearson_r": round(pooled_r, 4),
        "mean_within_group_pearson_r": round(mean_within_r, 4),
        "pooled_illusion_gap": round(illusion_gap, 4),
        "recommend_group_centering": between_var_share >= 0.50,
    }


def main():
    ap = argparse.ArgumentParser(description="MolAudit-CI v1.0.0 CLI")
    ap.add_argument("--pose-archive", type=Path, help="Audit a .pdb or .zip of 3D complexes")
    ap.add_argument("--fe-csv", type=Path, help="Audit a prospective free-energy CSV")
    ap.add_argument("--edges-csv", type=Path, default=None)
    args = ap.parse_args()
    out = {}
    if args.pose_archive:
        out["pose_audit"] = audit_3d_pose_geometry(args.pose_archive)
    if args.fe_csv:
        df = pd.read_csv(args.fe_csv)
        ed = pd.read_csv(args.edges_csv) if args.edges_csv else None
        ddg_c = ed.columns[2] if ed is not None else None
        out["fe_audit"] = audit_free_energy_submission(df, df.columns[0], df.columns[2], df.columns[3], ed, ddg_c)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
