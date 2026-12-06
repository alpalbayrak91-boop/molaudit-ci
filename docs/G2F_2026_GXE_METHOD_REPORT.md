# 2026 Genomes to Fields (G2F) Maize GxE — Two-Stage Environment-Centered GD-BLUP + Reaction-Norm Stacker

- **Architecture (`M3_AlpLab_TwoStage_GxE_Stacker`):** Environment-centered hybrid BLUEs (`y - mu_E`) modeled via Additive + Dominance/Heterozygosity SNP Ridge (`GD-BLUP`, `4,850` features), Empirical-Bayes `Parent1/Tester` GCA and `Tester x Location` shrinkage, 3-stage NASA POWER seasonal weather + `654` APSIM EC SVD bilinear Kronecker reaction norms, and `GxE HistGradientBoosting` combined via within-environment z-score blending.
- **Official Blind 2024 Test (`22` environments, `9,486` cells):** `Mean within-environment Pearson r = 0.3921` (median `0.4027`, `22/22` positive environments).
