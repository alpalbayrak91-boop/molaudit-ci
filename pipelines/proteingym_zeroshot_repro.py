#!/usr/bin/env python3
"""AlpLab ProteinGym v1.3 Zero-Shot Substitution Reproduction (ESM-2 8M & 35M Masked-Marginal).

Self-contained single-file script for Google Colab (CPU/T4) or Linux CLI.
Reproduces published Spearman rank correlations across 5 short single-mutant DMS assays
from ProteinGym v1.3 (Notin et al., NeurIPS 2023; Zenodo DOI 10.5281/zenodo.15293562).
"""
from __future__ import annotations

import csv
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

try:
    from scipy.stats import spearmanr as _scipy_spearmanr
except ImportError:
    _scipy_spearmanr = None

REF_META_URL = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv"
REF_SCORES_URL = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv"
HF_PARQUET_TPL = "https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1/resolve/main/DMS_substitutions/train-0000{i}-of-00005.parquet"

ASSAYS = [
    "SQSTM_MOUSE_Tsuboyama_2023_2RRU",
    "VG08_BPP22_Tsuboyama_2023_2GP8",
    "OTU7A_HUMAN_Tsuboyama_2023_2L2D",
    "HCP_LAMBD_Tsuboyama_2023_2L6Q",
    "ENVZ_ECOLI_Ghose_2023",
]

MODELS = [
    ("ESM2 (8M)", "facebook/esm2_t6_8M_UR50D"),
    ("ESM2 (35M)", "facebook/esm2_t12_35M_UR50D"),
]


def exact_spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware Spearman rank correlation identical to scipy.stats.spearmanr."""
    if _scipy_spearmanr is not None:
        return float(_scipy_spearmanr(x, y).statistic)

    def _midranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        ranks = np.empty(len(a), dtype=np.float64)
        i = 0
        n = len(a)
        while i < n:
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks

    rx = _midranks(np.asarray(x, dtype=np.float64))
    ry = _midranks(np.asarray(y, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float((rx @ ry) / denom) if denom > 0 else 0.0


def ensure_data(data_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    assays_dir = data_dir / "assays"
    assays_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = data_dir / "DMS_substitutions.csv"
    if not meta_csv.exists():
        urllib.request.urlretrieve(REF_META_URL, meta_csv)
    scores_csv = data_dir / "zero_shot_spearman_dms_level.csv"
    if not scores_csv.exists():
        urllib.request.urlretrieve(REF_SCORES_URL, scores_csv)

    missing = [a for a in ASSAYS if not (assays_dir / f"{a}.csv").exists()]
    if missing:
        import pandas as pd
        found = {}
        for i in range(5):
            p = assays_dir / f"tmp_{i}.parquet"
            urllib.request.urlretrieve(HF_PARQUET_TPL.format(i=i), p)
            df = pd.read_parquet(p)
            sub = df[df["DMS_id"].isin(missing)]
            for did, g in sub.groupby("DMS_id"):
                found[did] = found.get(did, []) + [g]
            p.unlink()
        for did, parts in found.items():
            pd.concat(parts, ignore_index=True).to_csv(assays_dir / f"{did}.csv", index=False)

    with open(meta_csv, encoding="utf-8") as f:
        meta = {r["DMS_id"]: r for r in csv.DictReader(f)}
    with open(scores_csv, encoding="utf-8") as f:
        pub = {r["DMS ID"]: r for r in csv.DictReader(f)}
    return meta, pub


def compute_masked_marginal_table(
    model, tokenizer, target_seq: str, device: torch.device, batch_size: int = 32
) -> torch.Tensor:
    """Return [L, vocab_size] log-probabilities where position i is masked independently."""
    enc = tokenizer(target_seq, return_tensors="pt", add_special_tokens=True)
    base_ids = enc["input_ids"][0]  # [L + 2]: <cls> seq <eos>
    seq_len = len(target_seq)
    mask_id = tokenizer.mask_token_id

    all_inputs = base_ids.unsqueeze(0).repeat(seq_len, 1)
    for pos in range(seq_len):
        all_inputs[pos, pos + 1] = mask_id

    log_probs_pos = []
    model.eval()
    with torch.no_grad():
        for start in range(0, seq_len, batch_size):
            end = min(seq_len, start + batch_size)
            batch = all_inputs[start:end].to(device)
            logits = model(input_ids=batch).logits  # [B, L+2, V]
            lp = torch.log_softmax(logits, dim=-1).cpu()
            for b_i, pos in enumerate(range(start, end)):
                log_probs_pos.append(lp[b_i, pos + 1])
    return torch.stack(log_probs_pos, dim=0)  # [L, V]


def score_assay(assay_csv: Path, target_seq: str, lp_table: torch.Tensor, tokenizer) -> tuple[np.ndarray, np.ndarray]:
    dms_scores = []
    pred_scores = []
    vocab = tokenizer.get_vocab()
    with open(assay_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mut_str = row["mutant"].strip()
            dms_val = float(row["DMS_score"])
            ll_sum = 0.0
            for part in mut_str.split(":"):
                wt = part[0]
                mt = part[-1]
                pos_1idx = int(part[1:-1])
                idx0 = pos_1idx - 1
                assert target_seq[idx0] == wt, f"WT mismatch at {part}: expected {target_seq[idx0]}"
                ll_sum += float(lp_table[idx0, vocab[mt]] - lp_table[idx0, vocab[wt]])
            dms_scores.append(dms_val)
            pred_scores.append(ll_sum)
    return np.array(dms_scores, dtype=np.float64), np.array(pred_scores, dtype=np.float64)


def main():
    t0 = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    out_dir = base_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, pub = ensure_data(data_dir)

    results = []
    model_summaries = {}
    for label, hf_id in MODELS:
        tm = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForMaskedLM.from_pretrained(hf_id).to(device)
        pass_count = 0
        abs_diffs = []
        for did in ASSAYS:
            t_seq = meta[did]["target_seq"]
            lp_table = compute_masked_marginal_table(model, tokenizer, t_seq, device=device)
            y_true, y_pred = score_assay(data_dir / "assays" / f"{did}.csv", t_seq, lp_table, tokenizer)
            rho = exact_spearmanr(y_true, y_pred)
            pub_rho = float(pub[did][label])
            diff = rho - pub_rho
            adiff = abs(diff)
            ok = adiff <= 0.02
            if ok:
                pass_count += 1
            abs_diffs.append(adiff)
            results.append({
                "model_label": label,
                "hf_model": hf_id,
                "dms_id": did,
                "seq_len": int(meta[did]["seq_len"]),
                "n_mutants": len(y_true),
                "selection_type": meta[did]["coarse_selection_type"],
                "repro_spearman": round(rho, 4),
                "published_spearman": round(pub_rho, 4),
                "diff": round(diff, 4),
                "abs_diff": round(adiff, 4),
                "pass_le_0_02": ok,
            })
        model_summaries[label] = {
            "hf_model": hf_id,
            "assays_passing_le_0_02": f"{pass_count}/{len(ASSAYS)}",
            "criterion_4_of_5_met": pass_count >= 4,
            "max_abs_diff": round(float(max(abs_diffs)), 4),
            "mean_abs_diff": round(float(np.mean(abs_diffs)), 4),
            "elapsed_sec": round(time.perf_counter() - tm, 2),
        }

    report = {
        "benchmark": "ProteinGym v1.3 DMS Substitutions Zero-Shot",
        "zenodo_doi": "10.5281/zenodo.15293562",
        "reference_scores_url": REF_SCORES_URL,
        "device": str(device),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_summaries": model_summaries,
        "per_assay_results": results,
    }
    out_json = out_dir / "proteingym_zeroshot_repro_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    teslim = Path("/home/alp/workspace/agent-hub/projects/biyoloji_kesif/teslim/proteingym_zeroshot_repro_report.json")
    if teslim.parent.exists():
        with open(teslim, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
