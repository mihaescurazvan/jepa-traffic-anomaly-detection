Controls of the chosen configurations, DoTA dev (327 clips), 95% bootstrap intervals over clips (n = 1000)

| score | AUC | AUC position | AUC onset |
|---|---:|---:|---:|
| surprise | 68.1 [65.7, 70.5] | 67.5 [64.4, 70.6] | 59.0 [54.4, 63.8] |
| Shannon surprise, same beliefs | 66.9 [64.4, 69.4] | 65.9 [62.7, 69.3] | 58.5 [53.6, 63.4] |
| squared error, same beliefs | 67.3 [64.8, 69.5] | 66.8 [63.6, 70.0] | 58.3 [53.3, 63.3] |
| surprise, aligned | 67.4 [64.9, 69.8] | 67.0 [63.9, 70.1] | 57.8 [52.9, 62.9] |
| combinations | 60.6 [58.2, 63.2] | 59.4 [56.4, 62.7] | 54.7 [49.0, 60.1] |
| combinations, aligned | 57.4 [55.0, 59.9] | 56.7 [53.6, 59.9] | 51.3 [45.9, 56.7] |
| one subspace (PCA residual) | 59.1 [56.7, 61.5] | 57.8 [54.7, 60.9] | 55.5 [49.9, 60.9] |
| combinations per cell | 60.2 [57.8, 62.7] | 58.2 [55.1, 61.5] | 56.7 [51.1, 62.3] |
| gradient energy, no model | 57.2 [55.0, 59.5] | 56.2 [53.5, 59.2] | 57.0 [51.4, 62.2] |
| flow prediction | 67.4 [65.0, 69.6] | 66.3 [63.3, 69.3] | 58.8 [54.3, 63.6] |
| HOF + GMM | 68.2 [66.1, 70.2] | 67.1 [64.2, 69.9] | 58.7 [54.1, 63.2] |
| anomaly frequency | 76.4 [74.1, 78.6] | 54.3 [49.6, 59.1] | 56.0 [51.2, 60.6] |

| paired difference | AUC | AUC position | AUC onset |
|---|---:|---:|---:|
| surprise - flow prediction | +0.7 [-0.6, 2.1] | +1.3 [-0.5, 3.1] | +0.2 [-3.0, 3.6] |
| surprise - HOF + GMM | -0.1 [-1.5, 1.3] | +0.5 [-1.2, 2.3] | +0.3 [-2.7, 3.6] |
| surprise - anomaly frequency | -8.3 [-11.6, -4.9] | +13.2 [7.6, 19.0] | +3.0 [-4.2, 10.2] |
| surprise - Shannon surprise, same beliefs | +1.2 [0.2, 2.3] | +1.6 [0.2, 3.1] | +0.5 [-1.5, 2.7] |
| surprise - squared error, same beliefs | +0.8 [0.2, 1.5] | +0.7 [-0.1, 1.7] | +0.7 [-1.1, 2.4] |
| surprise, aligned - surprise | -0.7 [-1.4, -0.0] | -0.5 [-1.4, 0.3] | -1.2 [-2.9, 0.4] |
| combinations - gradient energy, no model | +3.4 [1.1, 5.7] | +3.2 [0.1, 6.4] | -2.3 [-7.7, 3.6] |
| combinations - one subspace (PCA residual) | +1.5 [0.6, 2.5] | +1.6 [0.4, 2.9] | -0.8 [-2.7, 1.0] |
| combinations per cell - combinations | -0.4 [-1.4, 0.5] | -1.2 [-2.5, 0.1] | +2.0 [0.4, 3.5] |
| combinations, aligned - combinations | -3.3 [-4.4, -2.3] | -2.8 [-4.1, -1.6] | -3.4 [-5.4, -1.6] |
| combinations - flow prediction | -6.8 [-8.5, -5.0] | -6.8 [-9.1, -4.6] | -4.1 [-8.4, -0.0] |
