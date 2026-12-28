# Final scores against the saved ones, development split

327 clips. 38 of 38 score files reproduced; 0 not computed. Limits fixed before the comparison: the same frames without a score, at most 1% of the standard deviation of the saved scores on any frame, at most 0.05 points in any of the five AUCs.

| scores | commit | largest difference (std) | largest AUC difference | auc_onset | saved | reproduced |
|---|---|---:|---:|---:|---:|---|
| flow_prediction | a16b3c4 | 0.0e+00 | 0.000 | 58.79 | 58.79 | yes |
| color_chi2 | a16b3c4 | 0.0e+00 | 0.000 | 55.57 | 55.57 | yes |
| hof_gmm_regions | a16b3c4 | 0.0e+00 | 0.000 | 61.22 | 61.22 | yes |
| hog_hof_mbh_knn | a16b3c4 | 0.0e+00 | 0.000 | 55.90 | 55.90 | yes |
| bayesian_surprise | a16b3c4 | 0.0e+00 | 0.000 | 58.39 | 58.39 | yes |
| sparse_combinations | a16b3c4 | 0.0e+00 | 0.000 | 55.91 | 55.91 | yes |
| convae_seed0 | e93dde1 | 3.1e-03 | 0.006 | 59.36 | 59.36 | yes |
| convae_seed1 | e93dde1 | 5.6e-03 | 0.003 | 59.42 | 59.42 | yes |
| convae_seed2 | e93dde1 | 4.1e-03 | 0.001 | 58.04 | 58.04 | yes |
| convae_step20000_seed0 | e93dde1 | 1.9e-03 | 0.001 | 58.16 | 58.16 | yes |
| convae_step20000_seed1 | e93dde1 | 2.3e-03 | 0.001 | 57.78 | 57.78 | yes |
| convae_step20000_seed2 | e93dde1 | 1.8e-03 | 0.001 | 58.09 | 58.08 | yes |
| future_frame_seed0 | e93dde1 | 3.0e-03 | 0.000 | 61.28 | 61.28 | yes |
| future_frame_seed1 | e93dde1 | 1.9e-03 | 0.000 | 60.93 | 60.93 | yes |
| future_frame_seed2 | e93dde1 | 2.5e-03 | 0.001 | 61.00 | 61.00 | yes |
| future_frame_step120000_seed0 | e93dde1 | 2.3e-03 | 0.001 | 60.87 | 60.87 | yes |
| future_frame_step120000_seed1 | e93dde1 | 2.8e-03 | 0.001 | 61.00 | 61.00 | yes |
| future_frame_step120000_seed2 | e93dde1 | 3.4e-03 | 0.000 | 60.98 | 60.98 | yes |
| anopred_full | e93dde1 | 4.6e-03 | 0.001 | 60.81 | 60.81 | yes |
| vjepa2_surprise | e93dde1 | 0.0e+00 | 0.000 | 69.05 | 69.05 | yes |
| vjepa2_average | e93dde1 | 0.0e+00 | 0.000 | 68.37 | 68.37 | yes |
| vjepa2_copy | e93dde1 | 0.0e+00 | 0.000 | 67.25 | 67.25 | yes |
| vjepa2_untrained_seed0 | e93dde1 | 0.0e+00 | 0.000 | 40.27 | 40.27 | yes |
| vjepa2_untrained_seed1 | e93dde1 | 0.0e+00 | 0.000 | 41.41 | 41.41 | yes |
| vjepa2_untrained_seed2 | e93dde1 | 0.0e+00 | 0.000 | 39.12 | 39.12 | yes |
| vjepa2_untrained_seed3 | e93dde1 | 0.0e+00 | 0.000 | 41.33 | 41.33 | yes |
| vjepa2_untrained_seed4 | e93dde1 | 0.0e+00 | 0.000 | 43.24 | 43.24 | yes |
| vjepa2_knn | e93dde1 | 0.0e+00 | 0.000 | 58.76 | 58.76 | yes |
| vjepa2_surprise_step1 | e93dde1 | 0.0e+00 | 0.000 | 65.58 | 65.58 | yes |
| videomae_surprise | e93dde1 | 0.0e+00 | 0.000 | 57.94 | 57.94 | yes |
| videomae_average | e93dde1 | 0.0e+00 | 0.000 | 56.39 | 56.39 | yes |
| videomae_copy | e93dde1 | 0.0e+00 | 0.000 | 54.07 | 54.07 | yes |
| videomae_untrained_seed0 | e93dde1 | 0.0e+00 | 0.000 | 47.13 | 47.13 | yes |
| videomae_untrained_seed1 | e93dde1 | 0.0e+00 | 0.000 | 47.06 | 47.06 | yes |
| videomae_untrained_seed2 | e93dde1 | 0.0e+00 | 0.000 | 46.40 | 46.40 | yes |
| videomae_untrained_seed3 | e93dde1 | 0.0e+00 | 0.000 | 47.02 | 47.02 | yes |
| videomae_untrained_seed4 | e93dde1 | 0.0e+00 | 0.000 | 47.19 | 47.19 | yes |
| videomae_knn | e93dde1 | 0.0e+00 | 0.000 | 51.37 | 51.37 | yes |
