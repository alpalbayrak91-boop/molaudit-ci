# AlpLab Enveda CASMI 2026 — Method Report (v3 timsTOF Hybrid)

## Overview
AlpLab `v3` (`alplab-enveda-casmi26-v3-timstof-hybrid`) is an offline, deterministic 2D chemical structure identification pipeline for LC-MS/MS tandem mass spectra (`timsTOF` & multi-instrument libraries) developed for the **Enveda CASMI 2026** Kaggle Code Competition.

## 4-Stage Architecture
1. **14-Adduct Exact Monoisotopic Neutralization**: Multi-adduct consensus (`median` neutral mass across `[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+Cl]-`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`, and `[2M+*]` dimers), verified at `0.00045 Da` median cross-adduct spread on multi-adduct `timsTOF` molecules.
2. **Direct `timsTOF` Reference Library Spectral Cosine**: Mode-specific (`positive`/`negative`) `0.05 Da` quantized `sqrt(intensity)` cosine similarity across `371,921` representative reference spectra (`275,810` unique `InChIKey-14` structures from `train.parquet`).
3. **In-Domain `timsTOF` MS2 + Neutral-Loss (`Delta m/z`) Analog Fingerprint Retrieval**: `24,576`-bin sparse representation (`16,384` fragment `m/z` bins + `8,192` `0.65`-weighted neutral-loss `precursor_mz - mz` bins) over `36,250` diverse `timsTOF`/reference molecules voting a continuous `ECFP4-2048 + 0.70*FCFP6-1024` query fingerprint across a **`471,901`-compound** exact-mass catalog (`train.parquet` + `MassSpecGym` + `PubChem`), combined with a `<= 4.5 mDa` `timsTOF` mass-accuracy bonus (`+0.16`).
4. **Heterolytic Single-Bond Tail Fragment Reranker (`v2_tail_frag_6_25`)**: Preserves Top-5 intact (`0` Top-5 regressions) while reranking dense-pool candidates (`ranks 6..45 -> 6..25`) using acyclic single-bond cleavage fragment matching.

## Leak-Free Validation Benchmarks
- **MassSpecGym Unseen `N = 500` Molecules**: `MRR@25 = 0.4355`, `Recall@25 = 88.60%` (dense pools `>= 26` cands: `+3.85%` Recall@25 gain, paired bootstrap `P = 96.62%`).
- **Enveda `timsTOF` Held-Out Natural Products (`enveda-np-examples`, `N = 250` completely unseen `InChIKey-14` molecules, `1,184` spectra against `471,901`-compound catalog)**:
  - `MS2-only` analog retrieval: `MRR@25 = 0.3009`, `Recall@1 = 17.60%`, `Recall@5 = 44.40%`, `Recall@25 = 76.80%`.
  - `MS2 + Neutral-Loss` (`0.65` weight) analog retrieval: **`MRR@25 = 0.3184` (`+1.75` pts)**, **`Recall@1 = 19.20%` (`+1.60` pts)**, **`Recall@5 = 45.20%`**, **`Recall@25 = 78.80%` (`+2.00` pts)**.
