Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_videomae_step2, step 7500

Commit 2fbb891, 33015 training windows, 207 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.3291 | 0.3069 | +31.1% [30.6, 31.7] | +19.8% [19.1, 20.5] | +27.3% [26.5, 28.2] | 64.7 |
| latent low | 0.3328 | 0.3212 | +30.4% [29.8, 30.9] | +18.9% [18.3, 19.6] | +26.5% [25.8, 27.3] | 64.7 |
| latent copy | 0.4778 | 0.4777 | – | -16.4% [-17.0, -15.9] | -5.5% [-6.4, -4.6] | 60.5 |
| latent average | 0.4104 | 0.4100 | +14.1% [13.6, 14.6] | – | +9.4% [8.2, 10.6] | 59.9 |
| latent constant | 0.4530 | 0.4510 | +5.2% [4.3, 6.1] | -10.4% [-11.7, -9.1] | – | 54.4 |
| latent untrained, 5 seeds | 0.6424 | 0.6414 | | | | 49.7 |
| pixel high | 0.4591 | 0.4069 | +24.0% [21.7, 26.3] | +14.9% [13.0, 16.7] | +38.1% [36.5, 39.7] | 57.5 |
| pixel low | 0.4658 | 0.4407 | +22.9% [20.6, 25.3] | +13.7% [11.8, 15.5] | +37.2% [35.6, 38.7] | 57.2 |
| pixel copy | 0.6044 | 0.6068 | – | -12.0% [-13.2, -10.9] | +18.4% [15.2, 21.7] | 54.4 |
| pixel average | 0.5395 | 0.5421 | +10.7% [9.7, 11.8] | – | +27.2% [24.6, 29.9] | 55.4 |
| pixel constant | 0.7411 | 0.7386 | -22.6% [-26.6, -18.6] | -37.4% [-41.0, -33.7] | – | 44.8 |
| pixel untrained, 5 seeds | 0.8250 | 0.8248 | | | | 44.0 |

Fall of the error on dev between steps 6000 and 6750, the last two evaluations with a constant learning rate: latent high 0.2%, latent low 0.3%, pixel high 0.1%, pixel low 0.1%.

Per step of 64 windows: encoder 0.87 s, four predictors 1.73 s; one evaluation 300 s.
