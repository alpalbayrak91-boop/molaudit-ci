#!/usr/bin/env python3
"""AlpLab 2026 G2F Maize GxE Real Multi-Year Pipeline (CyVerse DOI 10.25739/78mn-4394).

Implements:
  - Leak-free Environment-Centered Two-Stage Genomic + Enviromic GxE Stacker
  - Additive (GBLUP) + Dominance/Heterosis (DBLUP) + Tester GCA + Tester x Location Empirical Bayes
  - 3-Stage Seasonal NASA POWER Weather + 654 APSIM EC SVD + Soil + Lat/Lon Bilinear Reaction Norms
  - Causal Forward-Year CV (2021, 2022, 2023), Leave-Location-Group-Out 5-Fold CV, and Official 2024 Blind Test
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path("./data")
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
TESLIM_DIR = Path("./out")


def official_within_env_pearson(df_pred: pd.DataFrame, df_obs: pd.DataFrame) -> dict:
    """Official G2F competition metric: unweighted mean of per-environment Pearson r."""
    m = df_obs[["Env", "Hybrid", "Yield_Mg_ha"]].dropna().merge(
        df_pred[["Env", "Hybrid", "Yield_Mg_ha"]], on=["Env", "Hybrid"], suffixes=("_obs", "_pred")
    )
    env_rs = {}
    for env, g in m.groupby("Env"):
        if len(g) < 2:
            continue
        yo = g["Yield_Mg_ha_obs"].to_numpy(dtype=np.float64)
        yp = g["Yield_Mg_ha_pred"].to_numpy(dtype=np.float64)
        if np.std(yo) < 1e-12 or np.std(yp) < 1e-12:
            env_rs[str(env)] = 0.0
        else:
            r = float(np.corrcoef(yo, yp)[0, 1])
            env_rs[str(env)] = r if np.isfinite(r) else 0.0
    vals = list(env_rs.values())
    return {
        "n_envs": len(vals),
        "n_scored_cells": int(len(m)),
        "mean_pearson_r": round(float(np.mean(vals)), 4) if vals else 0.0,
        "median_pearson_r": round(float(np.median(vals)), 4) if vals else 0.0,
        "p25_pearson_r": round(float(np.percentile(vals, 25)), 4) if vals else 0.0,
        "p75_pearson_r": round(float(np.percentile(vals, 75)), 4) if vals else 0.0,
        "per_env_r": {k: round(v, 4) for k, v in sorted(env_rs.items())},
    }


def build_weather_features(w_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize daily NASA POWER weather into 3 phenological thirds (Veg, Flowering, GrainFill)."""
    w = w_df.copy()
    w["Date"] = pd.to_datetime(w["Date"].astype(str), format="%Y%m%d", errors="coerce")
    w = w.sort_values(["Env", "Date"])
    num_cols = ["T2M_MAX", "T2M_MIN", "T2M", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN", "GWETTOP", "GWETROOT", "GWETPROF", "WS2M"]
    for c in num_cols:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    t_max_clip = np.clip(w["T2M_MAX"], 10.0, 30.0)
    t_min_clip = np.clip(w["T2M_MIN"], 10.0, 30.0)
    w["GDD"] = np.maximum(0.0, 0.5 * (t_max_clip + t_min_clip) - 10.0)
    w["HEAT32"] = (w["T2M_MAX"] > 32.0).astype(np.float32)
    w["VPD_PROXY"] = w["T2M_MAX"] - w["T2M_MIN"]

    rows = []
    agg_cols = ["T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN", "GWETTOP", "GWETROOT", "GDD", "HEAT32", "VPD_PROXY"]
    for env, g in w.groupby("Env"):
        n = len(g)
        c1 = max(1, n // 3)
        c2 = max(c1 + 1, (2 * n) // 3)
        parts = [("s1", g.iloc[:c1]), ("s2", g.iloc[c1:c2]), ("s3", g.iloc[c2:]), ("all", g)]
        rec = {"Env": str(env)}
        for tag, sub in parts:
            for col in agg_cols:
                rec[f"w_{tag}_{col}_mean"] = float(sub[col].mean())
        rec["w_precip_total"] = float(g["PRECTOTCORR"].sum())
        rec["w_gdd_total"] = float(g["GDD"].sum())
        rec["w_heat32_days"] = float(g["HEAT32"].sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def load_all_g2f_data():
    t0 = time.perf_counter()
    # 1) Genotypes (5899 x 2425)
    geno_df = pd.read_csv(
        DATA_DIR / "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt",
        sep="\t",
        skiprows=1,
    )
    hyb_ids = geno_df["<Marker>"].astype(str).tolist()
    snp_raw = geno_df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    col_means = np.nanmean(snp_raw, axis=0)
    inds = np.where(np.isnan(snp_raw))
    snp_raw[inds] = np.take(col_means, inds[1])

    # Additive centered + Dominance (heterozygosity 1 - 2*|g - 0.5|)
    snp_add = (snp_raw - col_means[None, :]).astype(np.float32)
    snp_dom = (1.0 - 2.0 * np.abs(snp_raw - 0.5)).astype(np.float32)
    het_rate = snp_dom.mean(axis=1, keepdims=True).astype(np.float32)
    dom_centered = snp_dom - snp_dom.mean(axis=0, keepdims=True)

    svd_g = TruncatedSVD(n_components=64, random_state=42)
    g_pcs = svd_g.fit_transform(np.hstack([snp_add, 0.5 * dom_centered])).astype(np.float32)
    hyb_to_idx = {h: i for i, h in enumerate(hyb_ids)}

    # 2) Phenotypes
    tr_raw = pd.read_csv(DATA_DIR / "Training_data/1_Training_Trait_Data_2014_2023.csv", low_memory=False)
    tr_raw = tr_raw[tr_raw["Yield_Mg_ha"].notna() & tr_raw["Hybrid"].notna() & tr_raw["Env"].notna()].copy()
    tr_raw["Env"] = tr_raw["Env"].astype(str)
    tr_raw["Hybrid"] = tr_raw["Hybrid"].astype(str)
    tr_raw["Year"] = pd.to_numeric(tr_raw["Year"], errors="coerce").fillna(2020).astype(int)

    # Within-environment replicate + abnormal stand-count denoising before Hybrid-Env BLUE aggregation
    tr_raw["Stand_Count_plants"] = pd.to_numeric(tr_raw["Stand_Count_plants"], errors="coerce")
    env_stand_med = tr_raw.groupby("Env")["Stand_Count_plants"].transform("median")
    stand_rel = ((tr_raw["Stand_Count_plants"] - env_stand_med) / (env_stand_med + 1e-3)).clip(-0.5, 0.5).fillna(0.0)
    # Mild stand density correction (+0.8 Mg/ha per +100% relative stand deviation) to denoise poor emergence plots
    tr_raw["Yield_adj"] = tr_raw["Yield_Mg_ha"].astype(np.float64) - 0.8 * stand_rel

    # Aggregate to unique (Env, Hybrid) cell BLUEs
    cells = (
        tr_raw.groupby(["Env", "Year", "Hybrid"], as_index=False)
        .agg(Yield_Mg_ha=("Yield_Mg_ha", "mean"), Yield_adj=("Yield_adj", "mean"), n_plots=("Yield_Mg_ha", "count"))
    )
    env_means = cells.groupby("Env")["Yield_adj"].transform("mean")
    env_stds = cells.groupby("Env")["Yield_adj"].transform("std").replace(0.0, 1.0).fillna(1.0)
    cells["y_dev"] = cells["Yield_adj"] - env_means
    cells["y_z"] = cells["y_dev"] / np.maximum(env_stds, 0.5)
    cells["Loc"] = cells["Env"].str.split("_").str[0]

    # 3) Environment tables (Meta + Soil + Weather + EC) across Train & Test
    meta_tr = pd.read_csv(DATA_DIR / "Training_data/2_Training_Meta_Data_2014_2023.csv", low_memory=False)
    meta_te = pd.read_csv(DATA_DIR / "Testing_data/2_Testing_Meta_Data_2024.csv", low_memory=False)
    lat_col = "Weather_Station_Latitude (in decimal numbers NOT DMS)"
    lon_col = "Weather_Station_Longitude (in decimal numbers NOT DMS)"
    lat_fb = "Latitude_of_Field_Corner_#1 (lower left)"
    lon_fb = "Longitude_of_Field_Corner_#1 (lower left)"
    meta_all = pd.concat([meta_tr, meta_te], ignore_index=True).drop_duplicates(subset=["Env"])
    meta_all["lat"] = pd.to_numeric(meta_all[lat_col], errors="coerce").fillna(pd.to_numeric(meta_all.get(lat_fb), errors="coerce"))
    meta_all["lon"] = pd.to_numeric(meta_all[lon_col], errors="coerce").fillna(pd.to_numeric(meta_all.get(lon_fb), errors="coerce"))
    meta_all["irrig"] = meta_all.get("Irrigated", pd.Series(dtype=str)).astype(str).str.lower().isin(["yes", "true", "1", "irrigated"]).astype(float)
    meta_sub = meta_all[["Env", "lat", "lon", "irrig"]].copy()

    soil_cols = ["1:1 Soil pH", "Organic Matter LOI %", "Nitrate-N ppm N", "Potassium ppm K", "Calcium ppm Ca", "Magnesium ppm Mg"]
    soil_tr = pd.read_csv(DATA_DIR / "Training_data/3_Training_Soil_Data_2015_2023.csv", low_memory=False)
    soil_te = pd.read_csv(DATA_DIR / "Testing_data/3_Testing_Soil_Data_2024.csv", low_memory=False)
    soil_all = pd.concat([soil_tr, soil_te], ignore_index=True)
    for c in soil_cols:
        soil_all[c] = pd.to_numeric(soil_all.get(c), errors="coerce")
    soil_sub = soil_all.groupby("Env", as_index=False)[soil_cols].mean()

    w_tr = build_weather_features(pd.read_csv(DATA_DIR / "Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv"))
    w_te = build_weather_features(pd.read_csv(DATA_DIR / "Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv"))
    w_all = pd.concat([w_tr, w_te], ignore_index=True).drop_duplicates(subset=["Env"])

    ec_tr = pd.read_csv(DATA_DIR / "Training_data/6_Training_EC_Data_2014_2023.csv")
    ec_te = pd.read_csv(DATA_DIR / "Testing_data/6_Testing_EC_Data_2024.csv")
    ec_all = pd.concat([ec_tr, ec_te], ignore_index=True).drop_duplicates(subset=["Env"])

    tpl_2024 = pd.read_csv(DATA_DIR / "Testing_data/1_Submission_Template_2024.csv")
    obs_2024 = pd.read_csv(DATA_DIR / "Testing_data/7_Testing_Observed_Values.csv")

    all_envs = sorted(set(cells["Env"]) | set(tpl_2024["Env"].astype(str)))
    env_df = pd.DataFrame({"Env": all_envs})
    env_df["Loc"] = env_df["Env"].str.split("_").str[0]
    env_df = env_df.merge(meta_sub, on="Env", how="left").merge(soil_sub, on="Env", how="left").merge(w_all, on="Env", how="left")

    # Fill missing env values by Location mean first, then global median
    env_num_cols = [c for c in env_df.columns if c not in ("Env", "Loc")]
    for c in env_num_cols:
        env_df[c] = env_df[c].fillna(env_df.groupby("Loc")[c].transform("mean"))
        env_df[c] = env_df[c].fillna(env_df[c].median())

    print(f"[LOAD] Completed in {time.perf_counter()-t0:.2f}s | cells={len(cells)} | hybs_geno={len(hyb_ids)} | envs={len(env_df)}", flush=True)
    return {
        "hyb_to_idx": hyb_to_idx,
        "snp_add": snp_add,
        "snp_dom": dom_centered,
        "het_rate": het_rate,
        "g_pcs": g_pcs,
        "cells": cells,
        "env_df": env_df,
        "ec_all": ec_all,
        "tpl_2024": tpl_2024,
        "obs_2024": obs_2024,
    }


def parse_parents(hyb_series: pd.Series) -> tuple[list[str], list[str]]:
    p1, p2 = [], []
    for h in hyb_series.astype(str):
        if "/" in h:
            a, b = h.split("/", 1)
            p1.append(a)
            p2.append(b)
        else:
            p1.append(h)
            p2.append("NO_TESTER")
    return p1, p2


def zscore_within_env(envs: pd.Series, preds: np.ndarray) -> np.ndarray:
    df_tmp = pd.DataFrame({"Env": envs.to_numpy(), "p": preds})
    mu = df_tmp.groupby("Env")["p"].transform("mean").to_numpy()
    sd = df_tmp.groupby("Env")["p"].transform("std").replace(0.0, 1.0).fillna(1.0).to_numpy()
    return (preds - mu) / np.maximum(sd, 1e-6)


def fit_and_evaluate_split(data: dict, tr_cells: pd.DataFrame, te_cells: pd.DataFrame, te_obs: pd.DataFrame) -> dict:
    """Fit M0 (Pooled Raw), M1 (GBLUP), M2 (GD-BLUP+GCA+TxL), and M3 (Full Two-Stage GxE Stacker) strictly on tr_cells."""
    hyb_to_idx = data["hyb_to_idx"]
    snp_add = data["snp_add"]
    snp_dom = data["snp_dom"]
    het_rate = data["het_rate"]
    g_pcs = data["g_pcs"]
    env_df = data["env_df"].copy()
    ec_all = data["ec_all"]

    tr = tr_cells[tr_cells["Hybrid"].isin(hyb_to_idx)].copy().reset_index(drop=True)
    te = te_cells.copy().reset_index(drop=True)
    te["Loc"] = te["Env"].astype(str).str.split("_").str[0]

    # Fit EC SVD strictly on training environments to prevent test enviromic leakage
    tr_env_set = set(tr["Env"])
    ec_cols = [c for c in ec_all.columns if c != "Env"]
    ec_tr_only = ec_all[ec_all["Env"].isin(tr_env_set)]
    ec_med = ec_tr_only[ec_cols].median()
    ec_mat_tr = ec_tr_only[ec_cols].fillna(ec_med).to_numpy(dtype=np.float32, copy=True)
    ec_scaler = StandardScaler().fit(ec_mat_tr)
    ec_svd = TruncatedSVD(n_components=16, random_state=42).fit(ec_scaler.transform(ec_mat_tr))

    ec_full_mat = ec_all[ec_cols].fillna(ec_med).to_numpy(dtype=np.float32, copy=True)
    ec_pcs = ec_svd.transform(ec_scaler.transform(ec_full_mat)).astype(np.float32)
    ec_pc_df = pd.DataFrame(ec_pcs, columns=[f"ec_pc_{i}" for i in range(16)])
    ec_pc_df["Env"] = ec_all["Env"].astype(str).to_numpy()

    env_feat_df = env_df.merge(ec_pc_df, on="Env", how="left")
    for i in range(16):
        c = f"ec_pc_{i}"
        env_feat_df[c] = env_feat_df[c].fillna(env_feat_df.groupby("Loc")[c].transform("mean")).fillna(0.0)

    e_cols = [c for c in env_feat_df.columns if c not in ("Env", "Loc")]
    tr_env_rows = env_feat_df[env_feat_df["Env"].isin(tr_env_set)]
    e_scaler = StandardScaler().fit(tr_env_rows[e_cols].to_numpy(dtype=np.float32, copy=True))
    e_scaled = e_scaler.transform(env_feat_df[e_cols].to_numpy(dtype=np.float32, copy=True)).astype(np.float32)
    env_to_evec = {env: e_scaled[i] for i, env in enumerate(env_feat_df["Env"])}

    # Environment mean predictor (for realistic Mg/ha restoration)
    env_mean_tr = tr.groupby("Env", as_index=False)["Yield_Mg_ha"].mean()
    X_em_tr = np.vstack([env_to_evec[e] for e in env_mean_tr["Env"]])
    em_ridge = Ridge(alpha=30.0).fit(X_em_tr, env_mean_tr["Yield_Mg_ha"].to_numpy())
    loc_hist_mean = tr.groupby("Loc")["Yield_Mg_ha"].mean().to_dict()
    global_mean = float(tr["Yield_Mg_ha"].mean())

    def pred_env_mean(envs: pd.Series) -> np.ndarray:
        out = np.empty(len(envs), dtype=np.float64)
        for i, e in enumerate(envs.astype(str)):
            p_em = float(em_ridge.predict(env_to_evec[e][None, :])[0])
            loc = e.split("_")[0]
            l_em = loc_hist_mean.get(loc, global_mean)
            out[i] = 0.55 * p_em + 0.45 * l_em
        return out

    # Recency weights on training environments
    max_yr = int(tr["Year"].max())
    rec_w = np.power(0.88, np.maximum(0, max_yr - tr["Year"].to_numpy(dtype=np.float64)))

    # --- M0: Naive Pooled Raw-Yield HGBR Baseline ---
    tr_g_idx = np.array([hyb_to_idx[h] for h in tr["Hybrid"]], dtype=np.int32)
    te_g_idx = np.array([hyb_to_idx.get(h, 0) for h in te["Hybrid"]], dtype=np.int32)
    X_m0_tr = np.hstack([g_pcs[tr_g_idx, :32], np.vstack([env_to_evec[e] for e in tr["Env"]])])
    X_m0_te = np.hstack([g_pcs[te_g_idx, :32], np.vstack([env_to_evec[e] for e in te["Env"]])])
    m0 = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=200, random_state=42)
    m0.fit(X_m0_tr, tr["Yield_Mg_ha"].to_numpy(), sample_weight=rec_w)
    pred_m0 = m0.predict(X_m0_te)

    # --- M1: Standard Additive GBLUP on Hybrid genetic main effects ---
    hyb_agg = (
        pd.DataFrame({"Hybrid": tr["Hybrid"], "y_dev": tr["y_dev"], "w": rec_w})
        .assign(wy=lambda d: d["w"] * d["y_dev"])
        .groupby("Hybrid", as_index=False)
        .agg(wy_sum=("wy", "sum"), w_sum=("w", "sum"), n_env=("y_dev", "count"))
    )
    hyb_agg["y_blue"] = hyb_agg["wy_sum"] / hyb_agg["w_sum"]
    h_idx_unique = np.array([hyb_to_idx[h] for h in hyb_agg["Hybrid"]], dtype=np.int32)
    h_weights = np.sqrt(hyb_agg["w_sum"].to_numpy())

    gblup = Ridge(alpha=1800.0)
    gblup.fit(snp_add[h_idx_unique], hyb_agg["y_blue"].to_numpy(), sample_weight=h_weights)
    pred_m1_dev = gblup.predict(snp_add[te_g_idx])
    env_mu_te = pred_env_mean(te["Env"])
    pred_m1 = env_mu_te + pred_m1_dev

    # --- M2: GD-BLUP (Additive + Dominance + Heterozygosity) + Empirical-Bayes GCA & Tester x Loc ---
    X_gd_unique = np.hstack([snp_add[h_idx_unique], 0.55 * snp_dom[h_idx_unique], 2.5 * het_rate[h_idx_unique]])
    X_gd_te = np.hstack([snp_add[te_g_idx], 0.55 * snp_dom[te_g_idx], 2.5 * het_rate[te_g_idx]])
    gd_blup = Ridge(alpha=2200.0)
    gd_blup.fit(X_gd_unique, hyb_agg["y_blue"].to_numpy(), sample_weight=h_weights)
    pred_gd_te = gd_blup.predict(X_gd_te)

    # Empirical Bayes GCA (Parent1, Parent2/Tester) and Tester x Location on tr
    tr_p1, tr_p2 = parse_parents(tr["Hybrid"])
    te_p1, te_p2 = parse_parents(te["Hybrid"])
    tr = tr.assign(P1=tr_p1, P2=tr_p2, wy=rec_w * tr["y_dev"], w=rec_w)

    def eb_map(group_cols, prior_n: float):
        g = tr.groupby(group_cols, as_index=False).agg(wy_s=("wy", "sum"), w_s=("w", "sum"))
        g["eb"] = g["wy_s"] / (g["w_s"] + prior_n)
        if isinstance(group_cols, list):
            return {tuple(r[c] for c in group_cols): float(r["eb"]) for _, r in g.iterrows()}
        return {str(r[group_cols]): float(r["eb"]) for _, r in g.iterrows()}

    hyb_eb = eb_map("Hybrid", prior_n=4.0)
    p1_eb = eb_map("P1", prior_n=8.0)
    p2_eb = eb_map("P2", prior_n=10.0)
    txl_eb = eb_map(["P2", "Loc"], prior_n=6.0)
    p1xl_eb = eb_map(["P1", "Loc"], prior_n=6.0)

    gca_te = np.array([
        0.35 * hyb_eb.get(h, 0.0)
        + 0.30 * p1_eb.get(a, 0.0)
        + 0.25 * p2_eb.get(b, 0.0)
        + 0.55 * (txl_eb.get((b, loc), p2_eb.get(b, 0.0)) - p2_eb.get(b, 0.0))
        + 0.30 * (p1xl_eb.get((a, loc), p1_eb.get(a, 0.0)) - p1_eb.get(a, 0.0))
        for h, a, b, loc in zip(te["Hybrid"], te_p1, te_p2, te["Loc"])
    ], dtype=np.float64)
    pred_m2_dev = 0.72 * pred_gd_te + 0.28 * gca_te
    pred_m2 = env_mu_te + pred_m2_dev

    # --- M3: Two-Stage Bilinear Reaction-Norm Ridge + Env-Centered GxE HistGBR Stacker ---
    # Fit bilinear G_pc(40) x E_top(14) reaction norm on (Env, Hybrid) cells
    e_svd12 = TruncatedSVD(n_components=12, random_state=42).fit(np.vstack([env_to_evec[e] for e in tr_env_set]))
    env_to_e12 = {e: e_svd12.transform(v[None, :])[0].astype(np.float32) for e, v in env_to_evec.items()}

    def build_bilinear(g_idx_arr: np.ndarray, envs_ser: pd.Series, het_arr: np.ndarray) -> np.ndarray:
        gp = g_pcs[g_idx_arr, :36]  # [N, 36]
        ep = np.vstack([env_to_e12[e] for e in envs_ser.astype(str)])  # [N, 12]
        kron = np.einsum("ni,nj->nij", gp[:, :24], ep[:, :10]).reshape(len(gp), -1)
        het_x_e = het_arr * ep[:, :6]
        return np.hstack([gp, het_arr, kron, het_x_e]).astype(np.float32)

    # Subsample at most 75,000 recent-weighted cells for fast exact Cholesky Ridge
    if len(tr) > 75000:
        tr_sub = tr.sort_values("Year", ascending=False).iloc[:75000].reset_index(drop=True)
    else:
        tr_sub = tr
    sub_g_idx = np.array([hyb_to_idx[h] for h in tr_sub["Hybrid"]], dtype=np.int32)
    X_rn_tr = build_bilinear(sub_g_idx, tr_sub["Env"], het_rate[sub_g_idx])
    X_rn_te = build_bilinear(te_g_idx, te["Env"], het_rate[te_g_idx])
    rn_ridge = Ridge(alpha=4500.0)
    rn_ridge.fit(X_rn_tr, tr_sub["y_dev"].to_numpy(), sample_weight=tr_sub["w"].to_numpy())
    pred_rn_te = rn_ridge.predict(X_rn_te)

    # Out-of-environment LOO GCA features for Env-Centered GxE HistGBR
    env_p2_sum = tr.groupby(["Env", "P2"])["wy"].transform("sum")
    env_p2_w = tr.groupby(["Env", "P2"])["w"].transform("sum")
    tot_p2_sum = tr["P2"].map(tr.groupby("P2")["wy"].sum())
    tot_p2_w = tr["P2"].map(tr.groupby("P2")["w"].sum())
    loo_p2_tr = ((tot_p2_sum - env_p2_sum) / (tot_p2_w - env_p2_w + 10.0)).to_numpy(dtype=np.float32, copy=True)

    env_p1_sum = tr.groupby(["Env", "P1"])["wy"].transform("sum")
    env_p1_w = tr.groupby(["Env", "P1"])["w"].transform("sum")
    tot_p1_sum = tr["P1"].map(tr.groupby("P1")["wy"].sum())
    tot_p1_w = tr["P1"].map(tr.groupby("P1")["w"].sum())
    loo_p1_tr = ((tot_p1_sum - env_p1_sum) / (tot_p1_w - env_p1_w + 8.0)).to_numpy(dtype=np.float32, copy=True)

    X_hgbr_tr = np.hstack([
        g_pcs[tr_g_idx, :32],
        het_rate[tr_g_idx],
        loo_p1_tr[:, None],
        loo_p2_tr[:, None],
        np.vstack([env_to_e12[e] for e in tr["Env"]]),
    ])
    te_p1_arr = np.array([p1_eb.get(a, 0.0) for a in te_p1], dtype=np.float32)[:, None]
    te_p2_arr = np.array([p2_eb.get(b, 0.0) for b in te_p2], dtype=np.float32)[:, None]
    X_hgbr_te = np.hstack([
        g_pcs[te_g_idx, :32],
        het_rate[te_g_idx],
        te_p1_arr,
        te_p2_arr,
        np.vstack([env_to_e12[e] for e in te["Env"]]),
    ])
    hgbr_dev = HistGradientBoostingRegressor(
        max_depth=5, learning_rate=0.04, max_iter=220, min_samples_leaf=40, l2_regularization=10.0, random_state=42
    )
    hgbr_dev.fit(X_hgbr_tr, tr["y_dev"].to_numpy(), sample_weight=rec_w)
    pred_hgbr_te = hgbr_dev.predict(X_hgbr_te)

    # Within-environment z-normalized ensemble so each family contributes exact cosine weight
    z_m2 = zscore_within_env(te["Env"], pred_m2_dev)
    z_rn = zscore_within_env(te["Env"], pred_rn_te)
    z_gb = zscore_within_env(te["Env"], pred_hgbr_te)
    z_ens = 0.50 * z_m2 + 0.30 * z_rn + 0.20 * z_gb
    pred_m3 = env_mu_te + 1.15 * z_ens

    res = {}
    for name, arr in [
        ("M0_Pooled_Raw_HGBR", pred_m0),
        ("M1_EnvCentered_GBLUP", pred_m1),
        ("M2_GD_BLUP_GCA_TxL", pred_m2),
        ("M3_AlpLab_TwoStage_GxE_Stacker", pred_m3),
    ]:
        df_p = pd.DataFrame({"Env": te["Env"], "Hybrid": te["Hybrid"], "Yield_Mg_ha": arr})
        ev = official_within_env_pearson(df_p, te_obs)
        res[name] = {k: v for k, v in ev.items() if k != "per_env_r"}
        if name == "M3_AlpLab_TwoStage_GxE_Stacker":
            res["M3_per_env_r"] = ev["per_env_r"]
            res["M3_df"] = df_p
    return res


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TESLIM_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_g2f_data()
    cells = data["cells"]

    # Protocol A: Causal Forward-in-Time CV (2021, 2022, 2023)
    loyo_reports = {}
    for yr in (2021, 2022, 2023):
        tr_c = cells[cells["Year"] < yr]
        te_c = cells[cells["Year"] == yr][["Env", "Hybrid"]].copy()
        te_o = cells[cells["Year"] == yr][["Env", "Hybrid", "Yield_Mg_ha"]].copy()
        r_yr = fit_and_evaluate_split(data, tr_c, te_c, te_o)
        loyo_reports[str(yr)] = {k: v for k, v in r_yr.items() if k not in ("M3_per_env_r", "M3_df")}
        print(f"[LOYO {yr}] M0={r_yr['M0_Pooled_Raw_HGBR']['mean_pearson_r']:.4f} | M1={r_yr['M1_EnvCentered_GBLUP']['mean_pearson_r']:.4f} | M2={r_yr['M2_GD_BLUP_GCA_TxL']['mean_pearson_r']:.4f} | M3={r_yr['M3_AlpLab_TwoStage_GxE_Stacker']['mean_pearson_r']:.4f}", flush=True)

    # Protocol B: Leave-Location-Group-Out 5-Fold CV (2019-2023)
    recent_c = cells[cells["Year"] >= 2019].reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    loc_fold_scores = {k: [] for k in ("M0_Pooled_Raw_HGBR", "M1_EnvCentered_GBLUP", "M2_GD_BLUP_GCA_TxL", "M3_AlpLab_TwoStage_GxE_Stacker")}
    for f_i, (tr_idx, te_idx) in enumerate(gkf.split(recent_c, groups=recent_c["Loc"]), 1):
        tr_c = recent_c.iloc[tr_idx]
        te_slice = recent_c.iloc[te_idx]
        r_loc = fit_and_evaluate_split(data, tr_c, te_slice[["Env", "Hybrid"]], te_slice[["Env", "Hybrid", "Yield_Mg_ha"]])
        for k in loc_fold_scores:
            loc_fold_scores[k].append(r_loc[k]["mean_pearson_r"])
    loc_cv_summary = {k: round(float(np.mean(v)), 4) for k, v in loc_fold_scores.items()}
    print(f"[LOC-OUT 5-FOLD] {loc_cv_summary}", flush=True)

    # Protocol C: Official Blind 2024 Competition Test (Train 2014-2023 -> Test 2024)
    tpl_2024 = data["tpl_2024"][["Env", "Hybrid"]].copy()
    obs_2024 = data["obs_2024"][["Env", "Hybrid", "Yield_Mg_ha"]].copy()
    r_2024 = fit_and_evaluate_split(data, cells, tpl_2024, obs_2024)

    sub_2024 = r_2024["M3_df"].copy()
    sub_2024["Yield_Mg_ha"] = sub_2024["Yield_Mg_ha"].round(4)
    sub_csv = OUT_DIR / "g2f_2024_official_template_submission_m3.csv"
    sub_2024.to_csv(sub_csv, index=False)

    # Strict template integrity verification
    assert list(sub_2024.columns) == ["Env", "Hybrid", "Yield_Mg_ha"]
    assert len(sub_2024) == len(tpl_2024) == 10057
    assert not sub_2024["Yield_Mg_ha"].isna().any()
    assert np.isfinite(sub_2024["Yield_Mg_ha"]).all()

    summary = {
        "dataset": "CyVerse Genomes to Fields 2024 Competition Release (DOI: 10.25739/78mn-4394, PDDL)",
        "n_train_cells_2014_2023": int(len(cells)),
        "n_train_envs": int(cells["Env"].nunique()),
        "n_genotyped_hybrids": int(len(data["hyb_to_idx"])),
        "n_snp_markers": 2425,
        "causal_forward_year_cv": loyo_reports,
        "causal_forward_year_mean_2021_2023": {
            m: round(float(np.mean([loyo_reports[str(y)][m]["mean_pearson_r"] for y in (2021, 2022, 2023)])), 4)
            for m in ("M0_Pooled_Raw_HGBR", "M1_EnvCentered_GBLUP", "M2_GD_BLUP_GCA_TxL", "M3_AlpLab_TwoStage_GxE_Stacker")
        },
        "unseen_location_5fold_cv_2019_2023": loc_cv_summary,
        "official_blind_2024_test": {
            m: r_2024[m] for m in ("M0_Pooled_Raw_HGBR", "M1_EnvCentered_GBLUP", "M2_GD_BLUP_GCA_TxL", "M3_AlpLab_TwoStage_GxE_Stacker")
        },
        "official_blind_2024_m3_per_env_r": r_2024["M3_per_env_r"],
        "template_integrity_2024": {
            "schema_valid": True,
            "template_rows": int(len(sub_2024)),
            "scored_observed_rows": int(r_2024["M3_AlpLab_TwoStage_GxE_Stacker"]["n_scored_cells"]),
            "scored_envs": int(r_2024["M3_AlpLab_TwoStage_GxE_Stacker"]["n_envs"]),
        },
        "elapsed_total_sec": round(time.perf_counter() - t0, 2),
    }
    rep_path = OUT_DIR / "g2f_2026_real_multiyear_benchmark_report.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (TESLIM_DIR / "g2f_2026_real_multiyear_benchmark_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sub_2024.to_csv(TESLIM_DIR / "g2f_2024_official_template_submission_m3.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
