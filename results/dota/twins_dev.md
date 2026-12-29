Twins on the DoTA development split: 327 clips, auc_onset, paired bootstrap over the clips (n = 1000), seed 0, commit d1ab60b. The values of chosen configurations are optimistic, because they were chosen on the same clips. Common frames: from frame 30 on.

## Budget rule

Fall of the error on normal frames between the last two evaluations with a constant learning rate, in %. The budget is doubled for all if one value is above 2%.

| encoder | step | steps compared | latent low | latent high | pixel low | pixel high |
|---|---:|---|---:|---:|---:|---:|
| vjepa2 | 1 | 6000 and 6750 | 0.24 | 0.08 | 0.42 | 0.23 |
| vjepa2 | 2 | 6000 and 6750 | -0.03 | -0.15 | 0.00 | -0.21 |
| videomae | 1 | 6000 and 6750 | 0.51 | 0.20 | 0.62 | 0.47 |
| videomae | 2 | 6000 and 6750 | 0.32 | 0.21 | 0.07 | 0.08 |

**Largest fall 0.62%: the budget is not doubled.**

## Every training

Mean error score without smoothing, at the training step with the highest auc_onset.

| encoder | step | twin | rate | training step | auc_onset | best of the 6 scores | average of the context |
|---|---:|---|---|---:|---:|---:|---:|
| vjepa2 | 1 | latent | low | 7500 | 68.3 | 68.3 (mean_s1) | 66.0 |
| vjepa2 | 1 | latent | high | 5250 | 68.6 | 68.6 (mean_s1) | 66.0 |
| vjepa2 | 1 | pixel | low | 7500 | 54.4 | 56.9 (top3_s1) | 54.2 |
| vjepa2 | 1 | pixel | high | 7500 | 54.6 | 57.4 (top3_s1) | 54.2 |
| vjepa2 | 2 | latent | low | 6750 | 70.8 | 70.9 (top3_s1) | 68.5 |
| vjepa2 | 2 | latent | high | 5250 | 70.9 | 70.9 (mean_s1) | 68.5 |
| vjepa2 | 2 | pixel | low | 7500 | 55.1 | 59.9 (top3_s1) | 54.7 |
| vjepa2 | 2 | pixel | high | 4500 | 55.7 | 60.4 (top3_s1) | 54.7 |
| videomae | 1 | latent | low | 3750 | 61.9 | 66.8 (top3_s1) | 58.5 |
| videomae | 1 | latent | high | 7500 | 62.1 | 67.5 (top3_s1) | 58.5 |
| videomae | 1 | pixel | low | 7500 | 56.8 | 59.3 (max_s1) | 54.9 |
| videomae | 1 | pixel | high | 7500 | 57.3 | 60.2 (max_s1) | 54.9 |
| videomae | 2 | latent | low | 7500 | 64.7 | 70.1 (top3_s1) | 59.9 |
| videomae | 2 | latent | high | 6000 | 64.9 | 70.2 (top3_s1) | 59.9 |
| videomae | 2 | pixel | low | 6750 | 57.2 | 62.0 (max_s1) | 55.4 |
| videomae | 2 | pixel | high | 7500 | 57.5 | 61.9 (max_s1) | 55.4 |

## Choice

Step 2 minus step 1, mean of the four models at their best trial: +2.4 [+0.5, +4.2]. **Step between frames: 2.**

| encoder | twin | chosen | auc_onset | best trial | tied |
|---|---|---|---:|---|---:|
| vjepa2 | latent | low, mean_s1 | 70.8 [66.3, 75.3] | low, top3_s1: 70.9 | 7/12 |
| vjepa2 | pixel | low, max_s1 | 59.5 [54.5, 64.0] | high, top3_s1: 60.4 | 7/12 |
| videomae | latent | low, max_s1 | 69.5 [65.3, 73.5] | high, top3_s1: 70.2 | 4/12 |
| videomae | pixel | low, max_s1 | 62.0 [57.3, 66.5] | low, max_s1: 62.0 | 4/12 |

## Differences

| encoder | difference | all frames | common frames |
|---|---|---:|---:|
| vjepa2 | latent minus pixel | +11.3 [+6.7, +16.1] | +12.3 [+6.3, +17.8] |
| vjepa2 | latent minus average of the context | +2.3 [-0.3, +5.0] | +1.6 [-1.0, +4.4] |
| vjepa2 | pixel minus average of the context | +1.1 [-3.5, +5.5] | -0.7 [-5.9, +4.8] |
| vjepa2 | latent minus pixel, averages of the context | +10.1 [+5.4, +14.8] | +10.0 [+4.9, +15.1] |
| videomae | latent minus pixel | +7.5 [+3.4, +11.9] | +7.6 [+2.9, +12.5] |
| videomae | latent minus average of the context | +4.4 [+1.0, +7.8] | +4.4 [+1.0, +8.0] |
| videomae | pixel minus average of the context | +3.0 [-0.6, +6.8] | +2.1 [-1.7, +6.2] |
| videomae | latent minus pixel, averages of the context | +6.1 [+1.8, +10.5] | +5.3 [+0.1, +10.0] |

## Latent minus pixel at the same rate and score

Without a role in the verdict.

| encoder | rate | score | all frames | common frames |
|---|---|---|---:|---:|
| vjepa2 | low | mean_s1 | +15.7 [+11.1, +21.0] | +15.7 [+10.1, +21.5] |
| vjepa2 | low | max_s1 | +10.2 [+5.0, +15.2] | +12.2 [+6.0, +17.8] |
| videomae | low | max_s1 | +7.5 [+3.4, +11.9] | +7.6 [+2.9, +12.5] |
