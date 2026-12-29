Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_vjepa2, step 7500

Commit 2fbb891, 70328 training windows, 302 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.5026 | 0.4946 | +30.0% [29.9, 30.2] | +13.9% [13.7, 14.1] | +14.0% [13.7, 14.3] | 68.6 |
| latent low | 0.5072 | 0.5035 | +29.4% [29.3, 29.5] | +13.1% [12.9, 13.3] | +13.2% [13.0, 13.5] | 68.3 |
| latent copy | 0.7183 | 0.7192 | – | -23.1% [-23.2, -22.9] | -22.9% [-23.2, -22.6] | 63.5 |
| latent average | 0.5838 | 0.5842 | +18.7% [18.6, 18.8] | – | +0.1% [-0.2, 0.4] | 66.0 |
| latent constant | 0.5844 | 0.5832 | +18.6% [18.4, 18.9] | -0.1% [-0.4, 0.2] | – | 55.5 |
| latent untrained, 5 seeds | 0.7616 | 0.7618 | | | | 40.3 |
| pixel high | 0.4806 | 0.4526 | +13.2% [10.5, 16.0] | +5.2% [2.7, 7.6] | +34.4% [33.6, 35.2] | 54.6 |
| pixel low | 0.4921 | 0.4822 | +11.2% [8.4, 13.9] | +2.9% [0.5, 5.3] | +32.9% [32.1, 33.7] | 54.4 |
| pixel copy | 0.5540 | 0.5499 | – | -9.3% [-10.2, -8.5] | +24.4% [21.7, 27.0] | 53.5 |
| pixel average | 0.5068 | 0.5040 | +8.5% [7.8, 9.3] | – | +30.9% [28.6, 33.0] | 54.2 |
| pixel constant | 0.7329 | 0.7351 | -32.3% [-35.7, -28.7] | -44.6% [-47.7, -41.3] | – | 45.1 |
| pixel untrained, 5 seeds | 0.8187 | 0.8222 | | | | 45.0 |

Fall of the error on dev between steps 6000 and 6750, the last two evaluations with a constant learning rate: latent high 0.1%, latent low 0.2%, pixel high 0.2%, pixel low 0.4%.

Per step of 64 windows: encoder 1.54 s, four predictors 2.25 s; one evaluation 559 s.
