DoTA dev: 327 clips, criterion auc_onset, bootstrap over clips (n = 500). The values of the chosen configurations are optimistic, because they were chosen on the same clips.

| descriptor | model | chosen | AUC | AUC position | AUC onset | highest in the group | tied |
|---|---|---|---:|---:|---:|---:|---:|
| vjepa2 | surprise | step2, tmean, mean, s1 | 66.5 | 63.6 | 69.0 [64.3, 74.1] | 69.0 | 3/24 |
| vjepa2 | knn | step1, k1, mean, s1 | 52.0 | 50.2 | 58.8 [53.4, 63.5] | 59.9 | 5/24 |
| videomae | surprise | step1, tmean, top3, s1 | 63.0 | 61.2 | 57.9 [53.0, 62.3] | 61.1 | 7/24 |
| videomae | knn | step1, k1, mean, s1 | 49.0 | 47.7 | 51.4 [46.8, 56.2] | 54.6 | 14/24 |
