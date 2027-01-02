Twins on the DoTA development split: 327 clips, auc_onset, paired bootstrap over the clips (n = 1000), seed 0, commit c8b42a4. The values of chosen configurations are optimistic, because they were chosen on the same clips. Common frames: from frame 30 on.

## Budget rule

Fall of the error on normal frames between the last two evaluations with a constant learning rate, in %. The budget is doubled for all if one value is above 2%.

| encoder | step | steps compared | latent low | latent high | pixel low | pixel high |
|---|---:|---|---:|---:|---:|---:|
| vjepa21 | 2 | 6000 and 6750 | 0.06 | -0.35 | -0.05 | -0.43 |

**Largest fall 0.06%: the budget is not doubled.**

## Every training

Mean error score without smoothing, at the training step with the highest auc_onset.

| encoder | step | twin | rate | training step | auc_onset | best of the 6 scores | average of the context |
|---|---:|---|---|---:|---:|---:|---:|
| vjepa21 | 2 | latent | low | 6000 | 65.5 | 69.6 (top3_s1) | 62.7 |
| vjepa21 | 2 | latent | high | 6750 | 65.5 | 70.0 (top3_s1) | 62.7 |
| vjepa21 | 2 | pixel | low | 7500 | 55.1 | 61.3 (max_s1) | 54.7 |
| vjepa21 | 2 | pixel | high | 4500 | 55.5 | 62.3 (max_s1) | 54.7 |

## Choice

The step between frames is the one chosen earlier with the other encoders. **Step between frames: 2.**

| encoder | twin | chosen | auc_onset | best trial | tied |
|---|---|---|---:|---|---:|
| vjepa21 | latent | low, max_s1 | 69.2 [64.8, 73.4] | high, top3_s1: 70.0 | 7/12 |
| vjepa21 | pixel | low, max_s1 | 61.3 [56.2, 65.8] | high, max_s1: 62.3 | 4/12 |

## Differences

| encoder | difference | all frames | common frames |
|---|---|---:|---:|
| vjepa21 | latent minus pixel | +7.9 [+3.5, +12.9] | +7.4 [+2.0, +12.7] |
| vjepa21 | latent minus average of the context | +5.2 [+1.3, +9.4] | +5.5 [+1.7, +9.3] |
| vjepa21 | pixel minus average of the context | +2.9 [-1.3, +7.1] | +2.2 [-2.3, +6.7] |
| vjepa21 | latent minus pixel, averages of the context | +5.6 [+1.1, +10.2] | +4.0 [-0.6, +9.0] |

## Latent minus pixel at the same rate and score

Without a role in the verdict.

| encoder | rate | score | all frames | common frames |
|---|---|---|---:|---:|
| vjepa21 | low | max_s1 | +7.9 [+3.5, +12.9] | +7.4 [+2.0, +12.7] |
