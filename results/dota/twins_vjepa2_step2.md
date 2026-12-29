Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_vjepa2_step2, step 7500

Commit 2fbb891, 33015 training windows, 207 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.5255 | 0.4945 | +27.7% [27.5, 27.9] | +11.2% [11.0, 11.4] | +10.4% [10.0, 10.8] | 70.6 |
| latent low | 0.5264 | 0.5089 | +27.5% [27.4, 27.7] | +11.0% [10.8, 11.2] | +10.3% [9.9, 10.6] | 70.7 |
| latent copy | 0.7265 | 0.7283 | – | -22.8% [-23.0, -22.7] | -23.9% [-24.3, -23.5] | 67.4 |
| latent average | 0.5915 | 0.5921 | +18.6% [18.4, 18.7] | – | -0.8% [-1.3, -0.4] | 68.5 |
| latent constant | 0.5866 | 0.5850 | +19.3% [18.9, 19.6] | +0.8% [0.4, 1.3] | – | 56.4 |
| latent untrained, 5 seeds | 0.7627 | 0.7628 | | | | 40.7 |
| pixel high | 0.5440 | 0.4688 | +13.5% [10.5, 16.3] | +2.2% [-0.4, 4.6] | +26.2% [25.2, 27.2] | 55.1 |
| pixel low | 0.5467 | 0.5117 | +13.0% [10.0, 16.0] | +1.7% [-0.9, 4.1] | +25.8% [24.8, 26.8] | 55.1 |
| pixel copy | 0.6287 | 0.6320 | – | -13.1% [-14.2, -12.0] | +14.7% [11.5, 18.0] | 53.7 |
| pixel average | 0.5561 | 0.5593 | +11.6% [10.6, 12.6] | – | +24.6% [22.0, 27.2] | 54.7 |
| pixel constant | 0.7373 | 0.7367 | -17.3% [-21.1, -13.5] | -32.6% [-36.0, -29.1] | – | 45.7 |
| pixel untrained, 5 seeds | 0.8209 | 0.8217 | | | | 45.7 |

Fall of the error on dev between steps 6000 and 6750, the last two evaluations with a constant learning rate: latent high -0.1%, latent low -0.0%, pixel high -0.2%, pixel low 0.0%.

Per step of 64 windows: encoder 1.52 s, four predictors 2.25 s; one evaluation 467 s.
