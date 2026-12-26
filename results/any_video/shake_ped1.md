ped1: 36 test clips, 95% bootstrap intervals over clips (n = 1000)

Window speed as a score, onset AUC (it should be about 50): low 50.3 [48.7, 52.2], medium 50.4 [49.0, 52.1], high 51.5 [50.1, 53.1]

auc_onset: still window, then the difference to it (mean of 10 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 75.1 [65.6, 83.7] | -13.2 [-19.3, -6.4] | -12.1 [-19.0, -3.9] | -18.3 [-26.6, -9.4] |
| Flow prediction | 70.2 [54.5, 82.7] | -11.5 [-19.2, -1.5] | -13.7 [-23.8, -1.1] | -14.4 [-24.4, -1.2] |
| Bayesian surprise | 79.4 [67.7, 89.3] | -11.3 [-15.7, -5.6] | -19.4 [-26.1, -10.7] | -21.4 [-28.7, -11.4] |
| HOG + residual HOF + MBH, kNN | 79.1 [67.4, 88.4] | -1.6 [-3.1, 0.2] | -3.0 [-5.4, -0.1] | -6.6 [-9.7, -2.7] |
| Color histogram, chi-square (gray video: brightness only) | 65.4 [57.7, 72.2] | -6.5 [-10.5, -2.0] | -12.3 [-18.8, -4.5] | -13.5 [-21.0, -5.1] |
| Optical flow | 77.9 [67.0, 87.6] | -18.7 [-26.0, -10.4] | -25.6 [-35.4, -14.5] | -25.7 [-35.7, -13.9] |
| Residual flow | 77.5 [67.5, 86.7] | -0.1 [-1.8, 1.8] | -2.0 [-4.0, -0.2] | -1.6 [-3.4, 0.5] |
| Change of the residual flow minus change of the optical flow | | +18.6 [10.7, 25.0] | +23.6 [13.7, 32.6] | +24.0 [14.0, 33.0] |

auc_position: still window, then the difference to it (mean of 10 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 71.8 [64.9, 77.8] | -12.0 [-16.4, -7.3] | -11.0 [-16.1, -5.7] | -15.7 [-21.0, -9.9] |
| Flow prediction | 66.0 [58.2, 73.9] | -10.3 [-15.2, -5.4] | -11.4 [-17.6, -5.1] | -12.1 [-18.5, -5.8] |
| Bayesian surprise | 75.9 [67.8, 83.1] | -11.5 [-14.8, -7.7] | -17.1 [-22.7, -10.4] | -18.9 [-24.5, -12.4] |
| HOG + residual HOF + MBH, kNN | 76.1 [69.0, 82.5] | -2.7 [-4.0, -1.3] | -3.3 [-5.0, -1.5] | -6.3 [-8.3, -4.1] |
| Color histogram, chi-square (gray video: brightness only) | 64.3 [59.3, 68.9] | -6.7 [-9.6, -3.5] | -11.4 [-15.7, -6.7] | -12.1 [-17.1, -6.8] |
| Optical flow | 75.9 [68.6, 82.4] | -18.4 [-23.3, -13.1] | -23.7 [-29.9, -16.7] | -23.6 [-29.9, -16.5] |
| Residual flow | 75.3 [68.2, 81.3] | -0.8 [-2.1, 0.5] | -1.8 [-3.1, -0.5] | -1.6 [-2.7, -0.2] |
| Change of the residual flow minus change of the optical flow | | +17.6 [12.7, 22.1] | +21.9 [15.1, 27.4] | +22.0 [15.2, 27.8] |

auc: still window, then the difference to it (mean of 10 random paths)

| method | still window | low | medium | high |
|---|---:|---:|---:|---:|
| HOF + GMM per region | 71.4 [64.2, 78.1] | -11.8 [-16.6, -6.8] | -10.8 [-15.8, -5.5] | -15.5 [-21.3, -9.3] |
| Flow prediction | 65.7 [58.3, 73.7] | -10.4 [-15.8, -5.7] | -11.4 [-17.9, -5.5] | -11.8 [-18.4, -5.8] |
| Bayesian surprise | 76.4 [68.2, 83.5] | -11.9 [-15.5, -7.8] | -18.0 [-23.4, -11.3] | -19.5 [-25.1, -12.4] |
| HOG + residual HOF + MBH, kNN | 75.9 [68.6, 82.7] | -2.6 [-4.0, -1.1] | -2.9 [-4.8, -1.2] | -6.0 [-8.4, -3.6] |
| Color histogram, chi-square (gray video: brightness only) | 64.5 [59.3, 69.3] | -6.8 [-9.9, -3.6] | -11.5 [-15.9, -6.6] | -12.2 [-17.3, -6.7] |
| Optical flow | 75.6 [67.9, 82.0] | -18.5 [-23.5, -12.9] | -23.4 [-29.5, -16.1] | -23.2 [-29.7, -15.3] |
| Residual flow | 75.1 [67.8, 81.4] | -1.3 [-2.7, 0.0] | -1.5 [-2.9, 0.0] | -1.5 [-2.8, -0.1] |
| Change of the residual flow minus change of the optical flow | | +17.2 [12.1, 21.6] | +21.9 [15.0, 27.6] | +21.7 [14.4, 27.4] |

Secondary check, high speed, auc_onset: the difference of each of the 10 paths against the window speed score of the same path. The difference at 50 comes from a straight line.

| method | correlation | slope | mean difference | difference where the window speed gives 50 |
|---|---:|---:|---:|---:|
| HOF + GMM per region | +0.63 | +0.64 | -18.3 [-26.6, -9.4] | -19.3 [-27.2, -10.4] |
| Flow prediction | +0.65 | +0.55 | -14.4 [-24.4, -1.2] | -15.2 [-25.0, -2.4] |
| Bayesian surprise | +0.93 | +1.25 | -21.4 [-28.7, -11.4] | -23.3 [-30.2, -14.2] |
| HOG + residual HOF + MBH, kNN | +0.72 | +0.44 | -6.6 [-9.7, -2.7] | -7.3 [-10.3, -3.6] |
| Color histogram, chi-square (gray video: brightness only) | +0.96 | +0.93 | -13.5 [-21.0, -5.1] | -14.9 [-21.6, -6.9] |
| Optical flow | +1.00 | +0.97 | -25.7 [-35.7, -13.9] | -27.2 [-36.7, -16.4] |
| Residual flow | +0.14 | +0.04 | -1.6 [-3.4, 0.5] | -1.7 [-3.4, 0.3] |

auc_onset of the separate random paths:

- HOF + GMM per region, low: 58.0, 61.8, 63.8, 62.5, 65.1, 61.9, 62.4, 59.3, 60.0, 63.6
- HOF + GMM per region, medium: 66.1, 64.8, 63.0, 63.1, 60.0, 61.5, 62.3, 61.6, 61.1, 65.7
- HOF + GMM per region, high: 63.7, 56.1, 55.7, 50.5, 56.2, 55.0, 58.6, 57.4, 56.8, 57.3
- Flow prediction, low: 56.1, 59.3, 59.2, 64.8, 58.6, 59.8, 56.6, 55.8, 57.7, 58.9
- Flow prediction, medium: 59.4, 57.3, 56.4, 59.2, 54.5, 54.3, 54.1, 55.7, 59.1, 54.7
- Flow prediction, high: 58.6, 52.1, 58.3, 50.7, 57.1, 57.7, 54.9, 58.1, 54.2, 56.2
- Bayesian surprise, low: 65.8, 68.7, 67.8, 71.3, 72.2, 67.6, 63.2, 65.3, 66.7, 72.7
- Bayesian surprise, medium: 62.7, 61.3, 58.9, 60.7, 58.8, 57.9, 59.4, 57.2, 62.3, 60.1
- Bayesian surprise, high: 63.9, 57.0, 61.1, 48.7, 58.1, 58.3, 62.0, 56.5, 54.2, 60.4
- HOG + residual HOF + MBH, kNN, low: 77.7, 79.1, 78.4, 78.1, 79.3, 76.8, 73.3, 76.1, 74.5, 81.2
- HOG + residual HOF + MBH, kNN, medium: 79.9, 78.8, 77.2, 74.0, 75.3, 74.4, 74.1, 74.1, 74.4, 77.9
- HOG + residual HOF + MBH, kNN, high: 75.8, 71.5, 71.8, 69.0, 71.6, 71.6, 74.4, 72.9, 71.5, 74.3
- Color histogram, chi-square (gray video: brightness only), low: 56.2, 58.3, 60.1, 62.3, 59.4, 59.5, 57.6, 55.8, 57.7, 61.8
- Color histogram, chi-square (gray video: brightness only), medium: 55.1, 55.5, 53.4, 53.8, 51.8, 50.5, 53.2, 50.0, 53.5, 54.0
- Color histogram, chi-square (gray video: brightness only), high: 56.8, 50.7, 54.3, 46.3, 51.5, 52.3, 52.9, 48.7, 50.2, 55.1
- Optical flow, low: 55.7, 60.2, 60.1, 62.1, 60.6, 59.6, 57.3, 56.1, 58.7, 62.0
- Optical flow, medium: 53.0, 53.7, 52.6, 52.4, 52.9, 50.8, 51.9, 49.0, 53.8, 52.9
- Optical flow, high: 55.0, 51.1, 55.1, 46.1, 53.2, 53.3, 54.1, 48.6, 50.3, 55.8
- Residual flow, low: 79.6, 79.7, 78.2, 76.0, 77.9, 76.4, 74.2, 76.5, 75.3, 80.5
- Residual flow, medium: 79.6, 76.5, 75.5, 73.9, 75.1, 75.0, 73.0, 75.4, 73.2, 77.7
- Residual flow, high: 76.3, 74.6, 76.0, 76.2, 75.4, 74.5, 77.9, 76.5, 75.3, 76.1
