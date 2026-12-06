# MolAudit-CI

Deterministic scientific benchmark leakage, candidate-pool tie-break bias, 3D protein-ligand pose geometry, prospective free-energy cycle-closure, and multi-environment metric variance auditor (MIT License).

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
