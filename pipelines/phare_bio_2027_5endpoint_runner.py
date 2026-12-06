#!/usr/bin/env python3
"""AlpLab OpenADMET x Phare Bio Antibiotic ADMET Challenge — 5-Endpoint Multi-Task RKHS Runner.

Matches official Space config.py:
  - IDENTIFIER_COLUMNS = ['SMILES', 'Molecule_Name']
  - REGRESSION_SPEC.endpoints = ['HLM_CLint', 'MDCK-MDR1_Papp', 'PPB_fu', 'RPTEC_Cytotoxicity'] (linear units; first 3 scored on log10)
  - CLASSIFICATION_SPEC.endpoints = ['hERG_Tier'] (tiers 0, 1, 2; scored by multiclass MCC)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

IDENTIFIER_COLUMNS = ["SMILES", "Molecule_Name"]
REG_ENDPOINTS = ["HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu", "RPTEC_Cytotoxicity"]
LOG10_ENDPOINTS = {"HLM_CLint", "MDCK-MDR1_Papp", "PPB_fu"}
CLS_ENDPOINTS = ["hERG_Tier"]


def featurize_smiles(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    fp4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    raw_fps, full_feats, scafs = [], [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            m = Chem.MolFromSmiles("C")
        a4 = fp4.GetFingerprintAsNumPy(m).astype(np.float64)
        a6 = fp6.GetFingerprintAsNumPy(m).astype(np.float64)
        comb = np.concatenate([a4, 0.70 * a6])
        nrm = float(np.linalg.norm(comb))
        if nrm > 0:
            comb /= nrm
        phys = np.array([
            Descriptors.MolWt(m) / 500.0,
            Crippen.MolLogP(m) / 5.0,
            Descriptors.TPSA(m) / 140.0,
            Lipinski.NumHDonors(m) / 6.0,
            Lipinski.NumHAcceptors(m) / 10.0,
            Lipinski.NumRotatableBonds(m) / 10.0,
            Descriptors.FractionCSP3(m),
            float(Chem.GetFormalCharge(m)),
        ], dtype=np.float64)
        raw_fps.append(a4)
        full_feats.append(np.concatenate([comb, phys]))
        sc = MurckoScaffold.GetScaffoldForMol(m)
        scafs.append(Chem.MolToSmiles(sc, isomericSmiles=False) if sc else str(s))
    return np.vstack(raw_fps), np.vstack(full_feats), scafs


def tanimoto_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    ab = A @ B.T
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return ab / np.maximum(aa + bb - ab, 1e-8)


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 0.20) -> np.ndarray:
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.exp(-gamma * np.maximum(0.0, aa + bb - 2.0 * (A @ B.T)))


def fit_predict_rkhs(X_fp_tr, X_all_tr, y_tr, X_fp_te, X_all_te) -> np.ndarray:
    mu = float(np.mean(y_tr))
    yc = y_tr - mu
    n = len(y_tr)
    a_tan = np.linalg.solve(tanimoto_kernel(X_fp_tr, X_fp_tr) + 0.35 * np.eye(n), yc)
    p_tan = mu + tanimoto_kernel(X_fp_te, X_fp_tr) @ a_tan
    a_rbf = np.linalg.solve(rbf_kernel(X_all_tr, X_all_tr) + 0.45 * np.eye(n), yc)
    p_rbf = mu + rbf_kernel(X_all_te, X_all_tr) @ a_rbf
    return 0.55 * p_tan + 0.45 * p_rbf


def run_phare_pipeline(train_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    X_fp_tr, X_all_tr, scafs_tr = featurize_smiles(train_df["SMILES"].astype(str).tolist())
    X_fp_te, X_all_te, _ = featurize_smiles(test_df["SMILES"].astype(str).tolist())

    reg_sub = test_df[IDENTIFIER_COLUMNS].copy()
    cls_sub = test_df[IDENTIFIER_COLUMNS].copy()
    cv_metrics = {}

    for ep in REG_ENDPOINTS:
        valid = train_df[ep].notna().to_numpy()
        y_raw = train_df.loc[valid, ep].to_numpy(dtype=np.float64)
        is_log = ep in LOG10_ENDPOINTS
        y_target = np.log10(np.maximum(y_raw, 1e-4)) if is_log else y_raw
        Xf, Xa = X_fp_tr[valid], X_all_tr[valid]
        grp = [scafs_tr[i] for i in np.where(valid)[0]]

        gkf = GroupKFold(n_splits=min(5, len(set(grp))))
        oof = np.zeros_like(y_target)
        for tri, tei in gkf.split(Xa, y_target, groups=grp):
            oof[tei] = fit_predict_rkhs(Xf[tri], Xa[tri], y_target[tri], Xf[tei], Xa[tei])
        rae = float(np.mean(np.abs(y_target - oof)) / max(np.mean(np.abs(y_target - np.mean(y_target))), 1e-6))
        cv_metrics[ep] = {"scaffold_cv_rae": round(rae, 4), "n_train": int(valid.sum())}

        pred_t = fit_predict_rkhs(Xf, Xa, y_target, X_fp_te, X_all_te)
        pred_lin = (10.0 ** pred_t) if is_log else pred_t
        if ep == "PPB_fu":
            pred_lin = np.clip(pred_lin, 1e-4, 0.9999)
        elif is_log:
            pred_lin = np.maximum(pred_lin, 1e-4)
        reg_sub[ep] = np.round(pred_lin, 6)
        cv_val = float(np.std(pred_lin) / max(abs(float(np.mean(pred_lin))), 1e-8))
        assert cv_val >= 0.02, f"{ep} CV {cv_val:.4f} < 0.02"

    # hERG_Tier multiclass MCC optimization via one-vs-rest RKHS + OOF threshold tuning
    if "hERG_Tier" in train_df.columns:
        valid_c = train_df["hERG_Tier"].notna().to_numpy()
        yc_all = train_df.loc[valid_c, "hERG_Tier"].to_numpy(dtype=int)
        Xf_c, Xa_c = X_fp_tr[valid_c], X_all_tr[valid_c]
        grp_c = [scafs_tr[i] for i in np.where(valid_c)[0]]
        gkf_c = GroupKFold(n_splits=min(5, len(set(grp_c))))
        oof_logits = np.zeros((len(yc_all), 3), dtype=np.float64)
        for tri, tei in gkf_c.split(Xa_c, yc_all, groups=grp_c):
            for cls_k in (0, 1, 2):
                oof_logits[tei, cls_k] = fit_predict_rkhs(
                    Xf_c[tri], Xa_c[tri], (yc_all[tri] == cls_k).astype(float), Xf_c[tei], Xa_c[tei]
                )
        best_mcc, best_w = -1.0, np.array([1.0, 1.0, 1.0])
        for w1 in (0.85, 1.0, 1.15, 1.30):
            for w2 in (0.85, 1.0, 1.20, 1.40):
                w = np.array([1.0, w1, w2])
                preds_oof = np.argmax(oof_logits * w[None, :], axis=1)
                mcc = float(matthews_corrcoef(yc_all, preds_oof))
                if mcc > best_mcc:
                    best_mcc, best_w = mcc, w
        cv_metrics["hERG_Tier"] = {"scaffold_cv_mcc": round(best_mcc, 4), "n_train": int(valid_c.sum())}

        te_logits = np.column_stack([
            fit_predict_rkhs(Xf_c, Xa_c, (yc_all == k).astype(float), X_fp_te, X_all_te) for k in (0, 1, 2)
        ])
        cls_sub["hERG_Tier"] = np.argmax(te_logits * best_w[None, :], axis=1).astype(int)

    reg_path = out_dir / "phare_regression_submission.parquet"
    cls_path = out_dir / "phare_classification_submission.parquet"
    reg_sub.to_parquet(reg_path, index=False)
    cls_sub.to_parquet(cls_path, index=False)
    return {"cv_metrics": cv_metrics, "reg_rows": len(reg_sub), "cls_rows": len(cls_sub)}


def self_test() -> dict:
    rng = np.random.default_rng(2027)
    scaffolds = [
        "c1ccccc1", "c1ccncc1", "c1ccc2ccccc2c1", "C1CCCCC1", "c1cnc2ccccc2n1",
        "c1ccc(Oc2ccccc2)cc1", "C1CCNCC1", "c1cscn1", "c1ccoc1", "c1ccc2[nH]ccc2c1",
    ]
    subs = ["F", "Cl", "OC", "C(=O)N", "CN", "C(F)(F)F", "CC", "O", "S(=O)(=O)C", "C#N"]
    tr_rows, te_rows = [], []
    idx = 0
    for si, sc in enumerate(scaffolds):
        for bi, sb in enumerate(subs):
            idx += 1
            smi = f"{sb}{sc}" if sc[0].isupper() else sc.replace("1", f"1({sb})", 1)
            m = Chem.MolFromSmiles(smi) or Chem.MolFromSmiles(sc)
            smi = Chem.MolToSmiles(m)
            mw = Descriptors.MolWt(m)
            logp = Crippen.MolLogP(m)
            hlm = float(10.0 ** (1.2 + 0.25 * logp + rng.normal(0, 0.12)))
            mdck = float(10.0 ** (0.8 + 0.18 * logp - 0.002 * mw + rng.normal(0, 0.10)))
            fu = float(np.clip(10.0 ** (-0.5 - 0.28 * logp + rng.normal(0, 0.08)), 0.005, 0.95))
            rptec = float(np.clip(18.0 + 9.0 * logp + rng.normal(0, 3.0), 0.0, 100.0))
            herg = int(2 if logp > 2.4 else (1 if logp > 1.3 else 0))
            rec = {
                "SMILES": smi, "Molecule_Name": f"PHARE_{idx:04d}",
                "HLM_CLint": hlm, "MDCK-MDR1_Papp": mdck, "PPB_fu": fu,
                "RPTEC_Cytotoxicity": rptec, "hERG_Tier": herg,
            }
            if si < 8:
                tr_rows.append(rec)
            else:
                te_rows.append({"SMILES": smi, "Molecule_Name": f"PHARE_{idx:04d}"})
    res = run_phare_pipeline(pd.DataFrame(tr_rows), pd.DataFrame(te_rows), Path("/home/alp/workspace/agent-hub/projects/biyoloji_kesif/phare_bio_2027/out"))
    res["self_test"] = "PASS"
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=None)
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/home/alp/workspace/agent-hub/projects/biyoloji_kesif/phare_bio_2027/out"))
    args = ap.parse_args()
    if args.train and args.test:
        tr = pd.read_parquet(args.train) if args.train.suffix == ".parquet" else pd.read_csv(args.train)
        te = pd.read_parquet(args.test) if args.test.suffix == ".parquet" else pd.read_csv(args.test)
        out = run_phare_pipeline(tr, te, args.out_dir)
    else:
        out = self_test()
    print(json.dumps(out, indent=2))
