Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_vjepa21_step2, step 7500

Commit 5798d32, 33015 training windows, 207 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.4032 | 0.3474 | +24.1% [23.3, 24.9] | +12.6% [11.9, 13.3] | +25.2% [24.3, 26.2] | 65.3 |
| latent low | 0.4040 | 0.3714 | +24.0% [23.1, 24.8] | +12.4% [11.7, 13.2] | +25.1% [24.2, 25.9] | 65.5 |
| latent copy | 0.5313 | 0.5322 | – | -15.1% [-15.7, -14.6] | +1.5% [0.0, 3.0] | 60.0 |
| latent average | 0.4614 | 0.4614 | +13.1% [12.7, 13.6] | – | +14.4% [13.2, 15.7] | 62.7 |
| latent constant | 0.5393 | 0.5372 | -1.5% [-3.0, -0.0] | -16.9% [-18.3, -15.4] | – | 59.4 |
| latent untrained, 5 seeds | 0.7341 | 0.7332 | | | | 48.8 |
| pixel high | 0.5349 | 0.4498 | +14.9% [12.0, 17.8] | +3.8% [1.3, 6.2] | +27.4% [26.4, 28.6] | 55.4 |
| pixel low | 0.5397 | 0.4942 | +14.2% [11.2, 17.0] | +3.0% [0.4, 5.4] | +26.8% [25.8, 27.8] | 55.1 |
| pixel copy | 0.6287 | 0.6320 | – | -13.1% [-14.2, -12.0] | +14.7% [11.5, 18.0] | 53.7 |
| pixel average | 0.5561 | 0.5593 | +11.6% [10.6, 12.6] | – | +24.6% [22.0, 27.2] | 54.7 |
| pixel constant | 0.7373 | 0.7367 | -17.3% [-21.1, -13.5] | -32.6% [-36.0, -29.1] | – | 45.7 |
| pixel untrained, 5 seeds | 0.8206 | 0.8214 | | | | 45.8 |

Fall of the error on dev between steps 6000 and 6750, the last two evaluations with a constant learning rate: latent high -0.4%, latent low 0.1%, pixel high -0.4%, pixel low -0.0%.

Per step of 64 windows: encoder 1.57 s, four predictors 2.24 s; one evaluation 477 s.
