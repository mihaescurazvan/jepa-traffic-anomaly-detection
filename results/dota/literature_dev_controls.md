Controls of the chosen configurations, DoTA dev (327 clips), 95% bootstrap intervals over clips (n = 1000)

| score | AUC | AUC position | AUC onset |
|---|---:|---:|---:|
| surprise | 67.7 [65.2, 70.0] | 67.0 [63.8, 70.1] | 58.4 [53.6, 63.3] |
| Shannon surprise, same beliefs | 66.7 [64.2, 69.2] | 65.6 [62.4, 68.9] | 58.2 [53.3, 63.2] |
| squared error, same beliefs | 67.3 [64.8, 69.5] | 66.8 [63.6, 70.0] | 58.3 [53.3, 63.3] |
| surprise, aligned | 67.8 [65.3, 70.2] | 67.2 [64.1, 70.3] | 57.8 [52.9, 63.0] |
| combinations | 66.5 [64.2, 68.9] | 65.5 [62.5, 68.6] | 55.9 [50.7, 61.0] |
| combinations, aligned | 64.7 [62.5, 67.1] | 64.8 [61.7, 68.2] | 53.1 [47.9, 58.2] |
| one subspace (PCA residual) | 67.0 [64.8, 69.3] | 65.9 [62.8, 69.0] | 56.9 [51.5, 61.9] |
| combinations per cell | 67.9 [65.7, 70.2] | 66.2 [63.1, 69.4] | 57.8 [52.5, 62.7] |
| motion of the cubes, no model | 67.4 [65.0, 69.7] | 67.0 [63.7, 70.0] | 58.0 [53.3, 62.9] |
| flow prediction | 67.4 [65.0, 69.6] | 66.3 [63.3, 69.3] | 58.8 [54.3, 63.6] |
| HOF + GMM | 68.2 [66.1, 70.2] | 67.1 [64.2, 69.9] | 58.7 [54.1, 63.2] |
| anomaly frequency | 76.4 [74.1, 78.6] | 54.3 [49.6, 59.1] | 56.0 [51.2, 60.6] |

| paired difference | AUC | AUC position | AUC onset |
|---|---:|---:|---:|
| surprise - flow prediction | +0.3 [-0.9, 1.6] | +0.7 [-0.9, 2.5] | -0.4 [-3.6, 2.8] |
| surprise - HOF + GMM | -0.5 [-1.9, 0.8] | -0.0 [-1.7, 1.8] | -0.3 [-3.2, 2.9] |
| surprise - anomaly frequency | -8.7 [-12.0, -5.4] | +12.7 [7.0, 18.4] | +2.4 [-4.8, 9.7] |
| surprise - Shannon surprise, same beliefs | +1.0 [-0.0, 2.1] | +1.4 [-0.0, 2.7] | +0.2 [-1.7, 2.2] |
| surprise - squared error, same beliefs | +0.4 [-0.1, 0.9] | +0.2 [-0.5, 0.9] | +0.1 [-1.4, 1.5] |
| surprise, aligned - surprise | +0.1 [-0.4, 0.7] | +0.2 [-0.6, 0.9] | -0.6 [-2.2, 0.9] |
| combinations - motion of the cubes, no model | -0.9 [-2.0, 0.2] | -1.5 [-2.9, -0.2] | -2.1 [-5.0, 0.8] |
| combinations - one subspace (PCA residual) | -0.5 [-0.9, -0.2] | -0.4 [-0.9, 0.0] | -0.9 [-1.8, -0.2] |
| combinations per cell - combinations | +1.4 [1.0, 1.9] | +0.7 [0.1, 1.3] | +1.9 [0.9, 2.9] |
| combinations, aligned - combinations | -1.8 [-2.6, -1.0] | -0.7 [-1.7, 0.3] | -2.8 [-4.6, -1.2] |
| combinations - flow prediction | -0.9 [-1.9, 0.1] | -0.8 [-2.1, 0.4] | -2.9 [-5.6, -0.2] |
