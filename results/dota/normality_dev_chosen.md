DoTA dev: 327 clips, criterion auc_onset, bootstrap over clips (n = 500). The values of the chosen configurations are optimistic, because they were chosen on the same clips.

| descriptor | model | chosen | AUC | AUC position | AUC onset | highest in the group | tied |
|---|---|---|---:|---:|---:|---:|---:|
| hof | gmm | none, K5, mean, s1 | 68.2 | 67.1 | 58.7 [54.3, 63.2] | 60.7 | 8/24 |
| hof | knn | none, k1, mean, s1 | 67.3 | 66.9 | 57.0 [52.6, 61.8] | 57.7 | 22/24 |
| hof | pca | none, q10, mean, s5 | 66.2 | 65.5 | 56.1 [51.4, 61.2] | 56.7 | 18/24 |
| all | knn | none, k1, mean, s1 | 64.7 | 64.7 | 55.9 [51.5, 60.8] | 59.9 | 18/24 |
| all | gmm | none, K5, mean, s5 | 66.4 | 66.7 | 55.5 [50.8, 60.5] | 57.7 | 15/24 |
| hof | svm | none, nu0.1, mean, s5 | 63.7 | 62.8 | 55.4 [51.0, 60.3] | 56.6 | 21/24 |
| hog | pca | none, q10, mean, s1 | 50.7 | 50.5 | 55.3 [50.0, 60.7] | 57.7 | 24/24 |
| hof_res | knn | none, k1, mean, s1 | 65.9 | 66.2 | 55.2 [50.0, 60.0] | 56.0 | 23/24 |
| all | pca | none, q10, mean, s1 | 63.2 | 62.9 | 55.1 [50.9, 60.0] | 58.0 | 22/24 |
| mbh | gmm | none, K5, mean, s1 | 65.7 | 66.1 | 55.0 [50.2, 60.1] | 56.9 | 15/24 |
| hof | mahalanobis | none, diagonal, mean, s1 | 64.5 | 64.4 | 54.9 [50.2, 59.7] | 57.8 | 18/24 |
| hof_res | gmm | none, K5, mean, s5 | 65.9 | 66.1 | 54.9 [50.4, 59.9] | 56.8 | 10/24 |
| mbh | knn | none, k1, mean, s1 | 65.4 | 65.8 | 54.9 [50.1, 59.8] | 58.1 | 20/24 |
| hof_res | pca | none, q10, mean, s5 | 65.4 | 65.1 | 54.9 [49.6, 60.3] | 55.6 | 19/24 |
| hof_res | mahalanobis | none, diagonal, mean, s1 | 64.0 | 64.0 | 54.2 [49.2, 59.1] | 55.4 | 21/24 |
| mbh | pca | none, q10, mean, s1 | 64.4 | 64.7 | 54.2 [49.5, 59.3] | 55.6 | 20/24 |
| hog | knn | none, k1, mean, s1 | 49.8 | 49.3 | 53.9 [48.4, 59.0] | 59.2 | 20/24 |
| hog | gmm | none, K5, mean, s1 | 49.8 | 49.3 | 53.7 [48.2, 59.2] | 59.2 | 22/24 |
| hof_res | svm | none, nu0.1, mean, s5 | 61.1 | 60.5 | 53.7 [49.0, 58.8] | 55.1 | 16/24 |
| mbh | mahalanobis | none, diagonal, mean, s1 | 61.1 | 61.0 | 53.5 [48.9, 58.1] | 55.7 | 20/24 |
| all | mahalanobis | none, diagonal, mean, s1 | 61.5 | 61.4 | 53.4 [49.5, 57.9] | 58.2 | 18/24 |
| all | svm | none, nu0.1, mean, s1 | 56.8 | 56.7 | 53.1 [49.1, 57.7] | 54.7 | 23/24 |
| hog | svm | none, nu0.1, mean, s1 | 52.8 | 53.7 | 52.3 [47.0, 57.3] | 54.6 | 22/24 |
| hog | mahalanobis | none, diagonal, mean, s1 | 49.5 | 49.9 | 51.6 [46.2, 56.7] | 57.6 | 17/24 |
| mbh | svm | none, nu0.1, mean, s1 | 46.2 | 44.9 | 50.4 [46.3, 54.5] | 54.1 | 24/24 |
