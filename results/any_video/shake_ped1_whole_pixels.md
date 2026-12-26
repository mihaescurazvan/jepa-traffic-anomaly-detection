ped1, high speed, first 3 paths, auc_onset: the window at whole pixels, without interpolation, against the interpolated frames of the main result. 95% bootstrap intervals over 36 clips (n = 1000).

| method | still window, whole pixels | change, interpolated | change, whole pixels | whole pixels - interpolated | share of the change that remains (%) |
|---|---:|---:|---:|---:|---:|
| HOF + GMM per region | 74.5 [64.7, 83.4] | -16.5 [-24.3, -7.7] | -17.1 [-24.9, -8.1] | -0.6 [-2.0, 0.8] | 103.5 [94.4, 116.1] |
| Flow prediction | 70.2 [54.6, 82.7] | -13.9 [-23.9, -0.1] | -12.8 [-22.0, -0.1] | +1.1 [-0.3, 2.2] | 92.3 [81.6, 107.5] |
| Bayesian surprise | 79.3 [67.6, 89.2] | -18.7 [-26.4, -8.4] | -18.5 [-26.1, -8.6] | +0.2 [-0.5, 0.7] | 99.0 [96.3, 103.6] |
| HOG + residual HOF + MBH, kNN | 79.0 [67.2, 88.4] | -6.0 [-9.6, -1.4] | -6.2 [-9.6, -1.7] | -0.1 [-0.6, 0.3] | 102.3 [92.8, 122.6] |
| Color histogram, chi-square (gray video: brightness only) | 65.3 [57.1, 72.9] | -11.4 [-18.7, -3.1] | -11.7 [-19.4, -2.6] | -0.2 [-1.9, 1.6] | 102.2 [79.8, 122.4] |
| Optical flow | 77.9 [66.9, 87.6] | -24.2 [-34.3, -12.9] | -23.7 [-33.6, -12.4] | +0.5 [0.2, 0.9] | 97.8 [96.3, 98.9] |
| Residual flow | 77.3 [67.5, 86.5] | -1.9 [-3.9, 0.3] | -1.4 [-3.3, 0.5] | +0.5 [-0.1, 1.1] | - |
