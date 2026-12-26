ped2: 12 test clips, 95% bootstrap intervals over clips (n = 1000)

Window speed as a score, onset AUC (it should be about 50): low 48.0 [40.0, 59.7], medium 51.0 [45.5, 54.3], high 48.1 [41.4, 53.1]

auc_onset: still window, then the difference to it (mean of 3 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 75.4 [60.3, 88.9] | -17.4 [-28.7, 1.4] | -16.3 [-27.8, -2.3] | -18.5 [-29.0, -5.7] |
| Flow prediction | 55.5 [31.1, 88.9] | -5.5 [-24.6, 16.0] | -3.0 [-25.8, 16.5] | -4.3 [-25.5, 14.1] |
| Bayesian surprise | 59.8 [30.7, 91.0] | -4.1 [-24.2, 18.8] | -4.9 [-29.0, 18.4] | -10.1 [-34.5, 14.8] |
| HOG + residual HOF + MBH, kNN | 69.1 [46.6, 90.2] | -4.4 [-14.3, 8.2] | -6.5 [-17.1, 6.6] | -13.2 [-27.6, 3.8] |
| Color histogram, chi-square (gray video: brightness only) | 64.6 [56.3, 72.7] | -12.9 [-21.8, -2.6] | -14.5 [-25.9, -3.0] | -14.4 [-25.6, -1.6] |
| Optical flow | 67.0 [41.8, 93.1] | -16.2 [-38.4, 9.1] | -15.8 [-40.7, 7.5] | -18.9 [-42.4, 5.6] |
| Residual flow | 68.3 [53.0, 89.3] | -0.3 [-10.8, 9.2] | +3.9 [-5.0, 11.9] | -1.8 [-8.1, 4.3] |
| Change of the residual flow minus change of the optical flow | | +15.9 [-12.9, 41.2] | +19.7 [-8.4, 46.3] | +17.2 [-8.5, 40.9] |

auc_position: still window, then the difference to it (mean of 3 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 73.0 [57.5, 86.9] | -14.0 [-26.8, 3.4] | -15.0 [-26.9, -2.1] | -15.6 [-27.3, -0.9] |
| Flow prediction | 53.8 [34.1, 73.7] | -3.2 [-18.1, 15.4] | -2.5 [-16.2, 14.3] | -2.2 [-17.1, 13.7] |
| Bayesian surprise | 62.7 [37.3, 86.8] | -5.8 [-20.4, 13.3] | -8.4 [-26.9, 13.1] | -13.7 [-34.1, 8.9] |
| HOG + residual HOF + MBH, kNN | 69.8 [49.3, 85.4] | -4.7 [-12.9, 6.6] | -8.9 [-18.3, 3.5] | -14.2 [-26.1, 1.1] |
| Color histogram, chi-square (gray video: brightness only) | 65.5 [57.3, 73.2] | -12.6 [-20.1, -2.6] | -15.7 [-25.7, -4.2] | -15.5 [-25.3, -4.1] |
| Optical flow | 68.2 [45.8, 86.2] | -16.3 [-34.4, 6.2] | -17.6 [-35.0, 4.5] | -21.7 [-40.7, 1.8] |
| Residual flow | 67.6 [54.1, 81.8] | -0.6 [-10.8, 8.6] | +2.6 [-6.6, 10.5] | -0.9 [-6.7, 4.5] |
| Change of the residual flow minus change of the optical flow | | +15.7 [-12.4, 35.6] | +20.2 [-6.8, 40.3] | +20.8 [-4.2, 40.3] |

auc: still window, then the difference to it (mean of 3 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 74.7 [62.3, 86.4] | -13.8 [-23.8, -3.1] | -14.5 [-23.3, -5.6] | -16.8 [-26.6, -5.8] |
| Flow prediction | 57.4 [38.7, 77.1] | -7.2 [-22.3, 8.3] | -3.8 [-18.8, 11.0] | -4.2 [-19.4, 12.9] |
| Bayesian surprise | 70.5 [48.7, 90.0] | -11.7 [-23.7, 2.3] | -12.9 [-29.6, 6.5] | -17.6 [-33.5, 1.5] |
| HOG + residual HOF + MBH, kNN | 79.2 [64.4, 90.0] | -9.2 [-15.0, -3.4] | -12.3 [-20.4, -4.1] | -18.2 [-27.1, -8.1] |
| Color histogram, chi-square (gray video: brightness only) | 67.9 [59.2, 76.0] | -15.9 [-23.8, -7.4] | -18.8 [-29.5, -7.5] | -18.3 [-29.5, -5.6] |
| Optical flow | 76.3 [58.9, 89.6] | -23.6 [-37.3, -8.0] | -24.6 [-38.2, -8.4] | -27.6 [-41.8, -10.3] |
| Residual flow | 76.5 [69.5, 86.9] | -3.5 [-12.0, 2.7] | +0.9 [-7.3, 7.0] | -3.4 [-8.0, 0.1] |
| Change of the residual flow minus change of the optical flow | | +20.0 [-1.0, 37.3] | +25.5 [5.7, 41.0] | +24.2 [5.5, 39.9] |

auc_onset of the separate random paths:

- HOF + GMM per region, low: 62.4, 55.0, 56.5
- HOF + GMM per region, medium: 62.1, 56.8, 58.4
- HOF + GMM per region, high: 56.0, 55.2, 59.6
- Flow prediction, low: 53.9, 45.0, 51.1
- Flow prediction, medium: 58.0, 39.3, 60.1
- Flow prediction, high: 56.6, 46.6, 50.3
- Bayesian surprise, low: 61.4, 41.6, 64.0
- Bayesian surprise, medium: 56.3, 48.4, 59.7
- Bayesian surprise, high: 44.4, 51.6, 52.8
- HOG + residual HOF + MBH, kNN, low: 66.3, 59.4, 68.3
- HOG + residual HOF + MBH, kNN, medium: 62.9, 62.3, 62.4
- HOG + residual HOF + MBH, kNN, high: 53.2, 59.6, 54.8
- Color histogram, chi-square (gray video: brightness only), low: 52.5, 45.8, 56.7
- Color histogram, chi-square (gray video: brightness only), medium: 49.4, 47.0, 53.8
- Color histogram, chi-square (gray video: brightness only), high: 49.8, 45.7, 55.0
- Optical flow, low: 51.6, 48.0, 52.8
- Optical flow, medium: 50.0, 48.8, 55.1
- Optical flow, high: 41.6, 53.4, 49.4
- Residual flow, low: 62.5, 72.7, 68.8
- Residual flow, medium: 69.5, 77.3, 70.0
- Residual flow, high: 69.1, 65.4, 65.1
