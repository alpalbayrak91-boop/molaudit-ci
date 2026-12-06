# OpenBind Blind Challenge 1 (Zika NS2B-NS3 Protease) — Method Report (v1.1)

- **Author:** Alp Albayrak (Independent Researcher, ORCID `0009-0008-9737-4477`)
- **License:** MIT (100% open-source pipeline and public RCSB PDB templates; zero proprietary data)

## Method Overview
1. **Homologous & Co-Crystal Template Mining:** Curated 234 public RCSB PDB structures of Zika virus NS2B-NS3 protease in the active closed conformation (primary high-coverage templates including `7I9J` and `9RM6`).
2. **Maximum Common Substructure (MCS) 3D Tethering:** Matched each of the 400 blind target ligands to its highest-similarity experimental crystal ligand via RDKit `rdFMCS`, aligning core heavy atoms by Kabsch SVD superposition and embedding R-group overhangs with `ETKDGv3`.
3. **Pocket-Aware Torsional & Steric Refinement (`v1.1`):** Applied constrained `MMFF94s` minimization tethered to the experimental scaffold coordinates followed by iterative active-site heavy-atom de-clashing against NS2B-NS3 pocket residues (`v1 -> v1.1` refined 25 steric/centroid outliers: non-reference minimum heavy-atom distance `2.230 A`, median `2.485 A`, median pocket centroid offset `0.950 A`, max `4.845 A`).
4. **Validation:** Verified `400/400` complexes with zero errors on both the official OpenBind `MDAnalysis` + `RDKit` structure validator and `MolAudit-CI` `audit_3d_pose_geometry`.
