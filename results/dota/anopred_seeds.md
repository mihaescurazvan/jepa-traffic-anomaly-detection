Future frame prediction after Liu et al. (2018), DoTA dev: 327 clips, score mean_s1. The step was chosen on seed 0 only and does not change.

| step | seed | auc | auc_minmax | auc_position | auc_onset |
|---:|---|---:|---:|---:|---:|
| 108000 | 0 | 69.1 | 69.7 | 67.7 | 61.3 |
| 108000 | 1 | 68.8 | 69.4 | 67.6 | 60.9 |
| 108000 | 2 | 69.0 | 69.7 | 67.6 | 61.0 |
| 108000 | mean | 69.0 [68.7, 69.3] | 69.6 [69.1, 70.1] | 67.6 [67.5, 67.8] | 61.1 [60.6, 61.5] |
| 120000 | 0 | 68.8 | 69.3 | 67.5 | 60.9 |
| 120000 | 1 | 69.0 | 69.4 | 67.6 | 61.0 |
| 120000 | 2 | 69.0 | 69.7 | 67.6 | 61.0 |
| 120000 | mean | 68.9 [68.7, 69.1] | 69.5 [69.0, 70.0] | 67.6 [67.5, 67.6] | 61.0 [60.8, 61.1] |

In the table, 95% Student intervals over the 3 seeds: only the training varies, the clips are the same. Below, 95% paired bootstrap over the clips (n = 1000); for a method with several seeds, the mean of the metric over the seeds.

Step 108000: standard deviation of auc_onset over the seeds 0.19; mean 61.1, interval over the clips [56.4, 65.8].

| difference in auc_onset to | its value | difference |
|---|---:|---:|
| anomaly frequency at frame t | 56.0 | +5.1 [-1.9, 11.8] |
| copy of the last frame | 57.9 | +3.2 [1.6, 4.8] |
| ConvAE, mean of 3 seeds | 58.9 | +2.1 [-2.2, 6.7] |
| HOF and GMM | 61.2 | -0.2 [-3.0, 2.6] |

Step 120000: standard deviation of auc_onset over the seeds 0.07; mean 61.0, interval over the clips [56.4, 65.7].

| difference in auc_onset to | its value | difference |
|---|---:|---:|
| anomaly frequency at frame t | 56.0 | +4.9 [-2.0, 11.7] |
| copy of the last frame | 57.9 | +3.1 [1.5, 4.7] |
| ConvAE, mean of 3 seeds | 58.9 | +2.0 [-2.4, 6.6] |
| HOF and GMM | 61.2 | -0.3 [-3.1, 2.5] |
