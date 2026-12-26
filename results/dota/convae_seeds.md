DoTA dev: 327 clips, score mean_s1. The step was chosen on seed 0 only. Anomaly frequency at frame t, without the image: auc_onset 56.0.

| step | seed | auc | auc_minmax | auc_position | auc_onset |
|---:|---|---:|---:|---:|---:|
| 14000 | 0 | 59.8 | 69.5 | 58.7 | 59.4 |
| 14000 | 1 | 59.1 | 68.5 | 58.0 | 59.4 |
| 14000 | 2 | 58.9 | 69.0 | 57.8 | 58.0 |
| 14000 | mean | 59.3 [58.1, 60.4] | 69.0 [67.8, 70.2] | 58.2 [57.1, 59.3] | 58.9 [57.0, 60.9] |
| 20000 | 0 | 58.7 | 69.1 | 57.7 | 58.2 |
| 20000 | 1 | 58.8 | 69.1 | 57.8 | 57.8 |
| 20000 | 2 | 58.4 | 69.2 | 57.4 | 58.1 |
| 20000 | mean | 58.6 [58.1, 59.2] | 69.2 [68.9, 69.4] | 57.6 [57.1, 58.1] | 58.0 [57.5, 58.5] |

In the table, 95% Student intervals over the 3 seeds: only the training varies, the clips are the same. Below, 95% paired bootstrap over the clips (n = 1000).

- Step 14000: standard deviation of auc_onset over the seeds 0.78. Mean over the seeds, interval over the clips: 58.9 [53.5, 64.3]; difference to the anomaly frequency +2.9 [-3.9, 9.8].
- Step 20000: standard deviation of auc_onset over the seeds 0.20. Mean over the seeds, interval over the clips: 58.0 [52.5, 63.7]; difference to the anomaly frequency +2.0 [-5.1, 8.8].
