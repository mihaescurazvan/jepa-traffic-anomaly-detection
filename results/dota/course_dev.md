# One model of normal driving on three representations

Nearest neighbours, 24 configurations for each representation, chosen on the same 327 development clips by auc_onset, so the development values are optimistic. 95% intervals from a bootstrap over clips (n = 1000). HOF + GMM, the best hand-crafted method, and the position baseline are only for reference.

**(\*) Added after the single test run: development split only, no test value.**

| representation | auc_onset, dev | auc_onset, dev, from frame 15 on | auc, dev | auc_onset, test | auc, test |
|---|---:|---:|---:|---:|---:|
| reduced pixels, kNN (*) | 55.6 [49.7, 60.7] | 54.7 [48.9, 59.9] | 54.4 [52.4, 56.4] | not run | not run |
| HOG + HOF + MBH, kNN | 55.9 [51.1, 60.7] | 55.5 [50.7, 60.3] | 64.7 [62.4, 67.0] | 54.8 [52.5, 57.1] | 64.4 [63.3, 65.5] |
| V-JEPA 2 tokens, kNN | 58.8 [53.7, 63.3] | 58.5 [53.4, 63.2] | 52.0 [49.5, 54.4] | 57.1 [54.6, 59.7] | 52.1 [50.8, 53.4] |
| HOF + GMM | 61.2 [56.8, 65.7] | 61.2 [56.9, 65.6] | 70.2 [68.0, 72.3] | 58.9 [56.7, 61.0] | 68.7 [67.6, 69.9] |
| anomaly_frequency | 56.0 [51.2, 60.6] | 56.0 [51.6, 60.4] | 76.4 [74.1, 78.6] | 57.2 [55.0, 59.2] | 76.7 [75.6, 77.8] |

| paired difference, auc_onset, dev | all frames | from frame 15 on |
|---|---:|---:|
| HOG + HOF + MBH, kNN - reduced pixels, kNN (*) | +0.3 [-5.9, +6.7] | +0.8 [-5.7, +7.4] |
| V-JEPA 2 tokens, kNN - reduced pixels, kNN (*) | +3.2 [-3.5, +9.8] | +3.8 [-3.0, +10.5] |
| V-JEPA 2 tokens, kNN - HOG + HOF + MBH, kNN | +2.9 [-4.9, +10.1] | +3.0 [-4.9, +10.4] |
| reduced pixels, kNN (*) - anomaly_frequency | -0.4 [-7.8, +6.5] | -1.3 [-8.6, +5.4] |
| HOG + HOF + MBH, kNN - anomaly_frequency | -0.1 [-7.0, +7.5] | -0.5 [-7.0, +6.4] |
| V-JEPA 2 tokens, kNN - anomaly_frequency | +2.7 [-3.4, +8.7] | +2.5 [-3.3, +8.4] |

| representation | input | vector of a region | distance | chosen | tied |
|---|---|---|---|---|---:|
| reduced pixels, kNN (*) | frames t-1 and t, gray, 24x48 | 72 pixels, standardised | Euclidean | `pixels_none_knn_k1_mean_s1` | 22/24 |
| HOG + HOF + MBH, kNN | frames t-1 and t | 144 values, standardised | Euclidean | `all_none_knn_k1_mean_s1` | 18/24 |
| V-JEPA 2 tokens, kNN | window of 16 frames that ends at t | 1024 values, mean of the tokens | cosine | `vjepa2_step1_knn_k1_mean_s1` | 5/24 |

The bank is built in the same way for all: at most 10 frames or windows of every training clip before its anomaly, 100,000 vectors of regions. The representations differ also by the length of the input and the distance, so the table does not isolate the features alone.
