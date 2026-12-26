Controls of the chosen configurations, DoTA dev (327 clips), onset AUC. Seeds change the training sample and the initialisation; the interval is the paired 95% bootstrap interval (n = 500) of the difference.

| configuration | seed 0 | seed 1 | seed 2 | one model per region | difference to the common model |
|---|---:|---:|---:|---:|---:|
| hof_none_gmm_K5_mean_s1 | 58.7 | 58.4 | 58.4 | 61.2 | +2.6 [1.1, 4.0] |
| all_none_knn_k1_mean_s1 | 55.9 | 56.0 | 55.9 | 56.5 | +0.6 [0.2, 1.1] |
| hog_none_pca_q10_mean_s1 | 55.3 | 55.3 | 55.3 | 57.3 | +2.0 [0.4, 3.7] |
| hof_res_none_knn_k1_mean_s1 | 55.2 | 55.2 | 55.3 | 56.3 | +1.1 [0.6, 1.6] |
| mbh_none_gmm_K5_mean_s1 | 55.0 | 55.0 | 55.0 | 55.3 | +0.3 [-0.3, 1.1] |

Paired differences on the same clips (n = 1000):

| difference | AUC | AUC position | AUC onset |
|---|---:|---:|---:|
| HOF + GMM - flow prediction | +0.8 [-0.3, 1.9] | +0.8 [-0.7, 2.1] | -0.1 [-2.7, 2.5] |
| HOF + GMM - flow magnitude | +3.7 [2.7, 4.8] | +2.0 [0.6, 3.4] | +5.2 [2.5, 7.8] |
| HOF + GMM - anomaly frequency | -8.2 [-11.2, -5.1] | +12.8 [7.1, 18.3] | +2.7 [-4.3, 9.6] |
| HOF + GMM, per region - flow prediction | +2.8 [1.6, 4.0] | +1.6 [-0.0, 3.1] | +2.4 [-0.4, 5.2] |
| HOF + GMM, per region - anomaly frequency | -6.2 [-9.4, -3.0] | +13.5 [7.9, 18.9] | +5.2 [-1.8, 12.1] |
| flow prediction - anomaly frequency | -9.1 [-12.5, -5.8] | +12.0 [6.0, 17.7] | +2.8 [-4.3, 9.9] |
