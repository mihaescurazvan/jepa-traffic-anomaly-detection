The chosen twins on the DoTA development split: 327 clips, auc_onset, mean of the metric over 3 seeds, paired bootstrap over the clips (n = 1000), commit 5798d32. The settings were chosen on the same clips with seed 0, so the values are optimistic; the verdict is given on the test split. Common frames: from frame 30 on.

| encoder | twin | score | training step | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---:|---:|---:|---:|---:|
| vjepa2 | latent | mean_s1 | 6750 | 70.8 | 70.0 | 70.3 | 70.4 [65.7, 74.8] |
| vjepa2 | pixel | max_s1 | 7500 | 59.5 | 59.0 | 59.1 | 59.2 [54.1, 63.8] |
| videomae | latent | max_s1 | 7500 | 69.5 | 69.1 | 69.3 | 69.3 [65.1, 73.3] |
| videomae | pixel | max_s1 | 6750 | 62.0 | 61.7 | 61.4 | 61.7 [57.1, 66.2] |

## Differences

| encoder | difference | all frames | common frames | seeds 0, 1, 2 (all frames) |
|---|---|---:|---:|---|
| vjepa2 | latent minus pixel | +11.2 [+6.5, +16.0] | +12.2 [+6.3, +17.6] | +11.3, +11.1, +11.2 |
| vjepa2 | latent minus average of the context | +1.9 [-0.7, +4.7] | +1.4 [-1.2, +4.3] | +2.3, +1.6, +1.8 |
| vjepa2 | pixel minus average of the context | +0.8 [-3.8, +5.4] | -0.8 [-6.0, +4.7] | +1.1, +0.6, +0.7 |
| vjepa2 | latent minus pixel, averages of the context | +10.1 [+5.4, +14.8] | +10.0 [+4.9, +15.1] |  |
| vjepa2 | latent minus pixel, both with mean_s1 | +15.5 [+10.8, +20.6] | +15.7 [+10.2, +21.5] | +15.7, +15.4, +15.3 |
| vjepa2 | latent minus pixel, both with max_s1 | +10.0 [+5.1, +15.0] | +12.3 [+6.1, +18.1] | +10.2, +9.8, +10.1 |
| videomae | latent minus pixel | +7.6 [+3.6, +11.9] | +7.6 [+3.0, +12.8] | +7.5, +7.4, +7.9 |
| videomae | latent minus average of the context | +4.2 [+0.8, +7.6] | +4.3 [+0.9, +7.9] | +4.4, +4.0, +4.2 |
| videomae | pixel minus average of the context | +2.7 [-0.9, +6.3] | +1.9 [-1.9, +6.1] | +3.0, +2.7, +2.4 |
| videomae | latent minus pixel, averages of the context | +6.1 [+1.8, +10.5] | +5.3 [+0.1, +10.0] |  |
| videomae | latent minus pixel, both with max_s1 | +7.6 [+3.6, +11.9] | +7.6 [+3.0, +12.8] | +7.5, +7.4, +7.9 |

## Against the earlier methods, all frames

| method | auc_onset | vjepa2, latent minus it | vjepa2, pixel minus it | videomae, latent minus it | videomae, pixel minus it |
|---|---:|---:|---:|---:|---:|
| anomaly frequency at frame t | 56.0 | +14.4 [+7.7, +21.1] | +3.2 [-3.3, +10.2] | +13.3 [+6.7, +19.5] | +5.7 [-1.6, +12.5] |
| HOF + GMM | 61.2 | +9.2 [+4.3, +13.8] | -2.0 [-7.0, +2.8] | +8.1 [+4.1, +12.2] | +0.5 [-2.9, +3.8] |
| future frame prediction | 61.1 | +9.3 [+4.3, +14.4] | -1.9 [-7.0, +3.0] | +8.2 [+4.1, +12.2] | +0.7 [-3.1, +4.1] |
| V-JEPA 2 surprise, original predictor | 69.0 | +1.4 [-1.0, +3.8] | -9.9 [-15.1, -4.6] | +0.2 [-3.6, +3.9] | -7.3 [-12.7, -2.4] |

## Pixels of the context rebuilt from its tokens

Diagnostic with seed 1, without an anomaly score: the same predictor as the pixel twin, asked for the frames that the encoder has seen. Mean absolute error on normal frames, at the training step of the pixel twin; intervals over the clips.

| encoder | error on the seen frames | constant per place, seen frames | error of the pixel twin on the later frames | seen / later | reading |
|---|---:|---:|---:|---:|---|
| vjepa2 | 0.4376 | 0.7364 | 0.5497 | 0.80 [0.79, 0.81] | between 0.5 and 0.9: both matter |
| videomae | 0.2456 | 0.7401 | 0.4680 | 0.52 [0.51, 0.54] | between 0.5 and 0.9: both matter |
