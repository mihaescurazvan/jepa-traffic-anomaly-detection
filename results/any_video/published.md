# UCSD Ped1 and Ped2, frame-level AUC (%)

Trained on the normal clips of each scene, with the configurations chosen on DoTA. 95% bootstrap intervals over clips; Ped2 has only 12 test clips. Full tables: `ped1.md`, `ped2.md`.

| Method (this repository) | Ped1 | Ped2 |
|---|---:|---:|
| Optical flow, no training | 73.9 [66.3, 80.8] | 83.2 [68.5, 95.3] |
| Bayesian surprise | 75.6 [67.3, 82.6] | 78.8 [61.4, 94.4] |
| HOG + residual HOF + MBH, kNN | 74.2 [66.5, 81.2] | 78.6 [60.9, 92.7] |
| HOF + GMM | 71.9 [64.5, 78.5] | 66.3 [49.6, 82.1] |
| Sparse combinations, setting chosen on DoTA | 66.5 [58.5, 74.8] | 67.8 [48.7, 89.2] |
| Sparse combinations, scales, limit and separate models of the paper | 68.0 [60.4, 76.5] | 77.0 [59.2, 92.9] |
| the same, highest cube as frame score | 62.4 [56.0, 68.6] | 66.6 [46.3, 84.3] |
| Motion of the cubes, no model | 71.5 [64.0, 79.1] | 70.5 [51.1, 91.7] |
| Distance to the middle of the clip, no image | 65.9 [57.5, 74.5] | 66.8 [56.5, 83.1] |

| Published | Ped1 | Ped2 | Source |
|---|---:|---:|---|
| Sparse combinations, Lu et al. 2013 | 91.8 | - | Lu et al. 2013, Tab. 7 |
| Unmasking with 3D gradients, no training videos | 67.8 | 81.3 | Ionescu et al. 2017, Tab. 4 |
| Social force | 67.5 | 55.6; 63.0 | Ionescu et al. 2017, Tab. 4; Ramachandra et al. 2020, Tab. 3 |
| Mixture of dynamic textures (MDT) | 81.8 | 82.9; 85.0 | Ionescu et al. 2017, Tab. 4; Ramachandra et al. 2020, Tab. 3 |
| Fast sparse combinations | 93.8 | 95.0 | Ramachandra et al. 2020, Tab. 3 |

The published value of the sparse combinations is not reproduced: 68.0 against 91.8 on Ped1. The two papers give different values on Ped2 for the same methods. The way in which the published methods join and smooth the clips is mostly not stated, so the comparison is approximate.
