Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; it chooses nothing.

## twins_vjepa2_pilot, step 750

Commit a5b8a66, 70328 training windows, 302 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.5239 | 0.5235 | +27.1% [27.0, 27.2] | +10.3% [10.1, 10.4] | +10.4% [10.2, 10.6] | 67.6 |
| latent low | 0.5413 | 0.5412 | +24.6% [24.5, 24.8] | +7.3% [7.1, 7.5] | +7.4% [7.2, 7.6] | 66.4 |
| latent copy | 0.7183 | 0.7192 | – | -23.1% [-23.2, -22.9] | -22.9% [-23.2, -22.6] | 63.5 |
| latent average | 0.5838 | 0.5842 | +18.7% [18.6, 18.8] | – | +0.1% [-0.2, 0.4] | 66.0 |
| latent constant | 0.5844 | 0.5832 | +18.6% [18.4, 18.9] | -0.1% [-0.4, 0.2] | – | 55.5 |
| latent untrained, 5 seeds | 0.7616 | 0.7618 | | | | 40.3 |
| pixel high | 0.5433 | 0.5420 | +1.9% [-1.0, 4.8] | -7.2% [-9.7, -4.7] | +25.9% [25.2, 26.6] | 53.1 |
| pixel low | 0.5737 | 0.5729 | -3.6% [-6.5, -0.5] | -13.2% [-15.8, -10.5] | +21.7% [21.1, 22.4] | 52.2 |
| pixel copy | 0.5540 | 0.5499 | – | -9.3% [-10.2, -8.5] | +24.4% [21.7, 27.0] | 53.5 |
| pixel average | 0.5068 | 0.5040 | +8.5% [7.8, 9.3] | – | +30.9% [28.6, 33.0] | 54.2 |
| pixel constant | 0.7329 | 0.7351 | -32.3% [-35.7, -28.7] | -44.6% [-47.7, -41.3] | – | 45.1 |
| pixel untrained, 5 seeds | 0.8187 | 0.8222 | | | | 45.0 |

Fall of the error on dev between steps 450 and 600, the last two evaluations with a constant learning rate: latent high 1.1%, latent low 1.1%, pixel high 2.6%, pixel low 2.7%.

Per step of 64 windows: encoder 1.52 s, four predictors 2.24 s; one evaluation 556 s.

## twins_vjepa2_pilot_seed1, step 750

Commit a5b8a66, 70328 training windows, 302 development clips.

| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |
|---|---:|---:|---:|---:|---:|---:|
| latent high | 0.5236 | 0.5233 | +27.1% [27.0, 27.2] | +10.3% [10.1, 10.5] | +10.4% [10.2, 10.6] | 67.7 |
| latent low | 0.5408 | 0.5407 | +24.7% [24.6, 24.8] | +7.4% [7.2, 7.5] | +7.5% [7.3, 7.6] | 66.4 |
| latent copy | 0.7183 | 0.7192 | – | -23.1% [-23.2, -22.9] | -22.9% [-23.2, -22.6] | 63.5 |
| latent average | 0.5838 | 0.5842 | +18.7% [18.6, 18.8] | – | +0.1% [-0.2, 0.4] | 66.0 |
| latent constant | 0.5844 | 0.5832 | +18.6% [18.4, 18.9] | -0.1% [-0.4, 0.2] | – | 55.5 |
| latent untrained, 5 seeds | 0.7616 | 0.7618 | | | | 40.3 |
| pixel high | 0.5472 | 0.5461 | +1.2% [-1.7, 4.1] | -8.0% [-10.5, -5.5] | +25.3% [24.6, 26.1] | 52.9 |
| pixel low | 0.5768 | 0.5758 | -4.1% [-7.1, -1.1] | -13.8% [-16.4, -11.2] | +21.3% [20.6, 22.0] | 52.0 |
| pixel copy | 0.5540 | 0.5499 | – | -9.3% [-10.2, -8.5] | +24.4% [21.7, 27.0] | 53.5 |
| pixel average | 0.5068 | 0.5040 | +8.5% [7.8, 9.3] | – | +30.9% [28.6, 33.0] | 54.2 |
| pixel constant | 0.7329 | 0.7351 | -32.3% [-35.7, -28.7] | -44.6% [-47.7, -41.3] | – | 45.1 |
| pixel untrained, 5 seeds | 0.8187 | 0.8222 | | | | 45.0 |

Fall of the error on dev between steps 450 and 600, the last two evaluations with a constant learning rate: latent high 1.1%, latent low 1.1%, pixel high 2.4%, pixel low 2.4%.

Per step of 64 windows: encoder 1.52 s, four predictors 2.25 s; one evaluation 554 s.
