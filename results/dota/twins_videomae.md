Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_videomae, step 7500

Commit 2fbb891, 70328 training windows, 302 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.2992 | 0.2942 | +34.8% [34.3, 35.2] | +23.8% [23.3, 24.3] | +32.9% [32.3, 33.5] | 62.1 |
| latent low | 0.3069 | 0.3046 | +33.1% [32.6, 33.5] | +21.9% [21.4, 22.3] | +31.2% [30.5, 31.8] | 61.9 |
| latent copy | 0.4586 | 0.4579 | – | -16.8% [-17.3, -16.2] | -2.8% [-3.5, -2.2] | 58.5 |
| latent average | 0.3928 | 0.3920 | +14.3% [13.9, 14.8] | – | +11.9% [11.0, 12.8] | 58.5 |
| latent constant | 0.4459 | 0.4440 | +2.8% [2.2, 3.4] | -13.5% [-14.5, -12.5] | – | 54.2 |
| latent untrained, 5 seeds | 0.6381 | 0.6371 | | | | 49.3 |
| pixel high | 0.3837 | 0.3690 | +27.5% [25.2, 29.7] | +21.6% [19.7, 23.5] | +47.9% [46.6, 49.0] | 57.3 |
| pixel low | 0.4009 | 0.3947 | +24.2% [21.9, 26.5] | +18.1% [16.1, 20.1] | +45.5% [44.4, 46.6] | 56.8 |
| pixel copy | 0.5292 | 0.5236 | – | -8.1% [-9.0, -7.3] | +28.1% [25.5, 30.7] | 54.0 |
| pixel average | 0.4894 | 0.4854 | +7.5% [6.8, 8.3] | – | +33.5% [31.2, 35.7] | 54.9 |
| pixel constant | 0.7362 | 0.7381 | -39.1% [-42.8, -35.4] | -50.4% [-53.7, -47.0] | – | 44.7 |
| pixel untrained, 5 seeds | 0.8230 | 0.8262 | | | | 43.8 |

Fall of the error on dev between steps 6000 and 6750, the last two evaluations with a constant learning rate: latent high 0.2%, latent low 0.5%, pixel high 0.5%, pixel low 0.6%.

Per step of 64 windows: encoder 0.85 s, four predictors 1.73 s; one evaluation 353 s.
