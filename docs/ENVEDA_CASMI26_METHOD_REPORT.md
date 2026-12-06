# Enveda CASMI 2026 — Spectral Analog Retrieval & Single-Bond Fragmentation Reranker

- **Model (`v2_tail_frag_6_25`):** `0.05 Da` (`16,384`-bin) sparse MS/MS cosine similarity over `20,000` scaffold-disjoint training spectra (`k = 15`, `sim^4` weighting) projecting onto normalized `ECFP4(2048) + 0.70 * ECFP6(1024)` molecular fingerprints, locking top-5 ranks and reranking dense pools (`pool_size >= 26`, ranks `6..25`) with single-bond cleavage fragment mass matching (`+0.12 * frag_match`).
- **Unseen N=500 Validation:** `MRR@25 = 0.4355`, `Recall@25 = 88.60%` (`+3.85%` dense-pool `Recall@25`, paired bootstrap `P = 96.62%`, `0.0 MB` extra RSS).
