# Latent and pixel twins, DoTA test

1402 clips, 95% intervals from a bootstrap over clips (n = 1000). Seeds: mean of the metrics. Metric of the comparisons: auc_onset, paired. All frames: those without a score take the first valid score of the clip. Common frames: from frame 30 on. The settings, weights, comparisons and rules are those of configs/final_twins.yaml. Commit c44aef2.

## Conclusions, by the rules fixed before the test run


- **Latent against pixel target, over V-JEPA 2, all frames: better** (+10.0 [+7.7, +12.3]): the latent target helps with both encoders.
- vjepa2 latent: the prediction helps beyond the average of the context (all frames +3.0 [+1.6, +4.5], common frames +2.6 [+0.9, +4.4]).
- vjepa2 pixel: the prediction is not shown to help beyond the average of the context (all frames +1.4 [-0.4, +3.2], common frames +1.8 [-0.2, +3.7]).
- videomae latent: the prediction helps beyond the average of the context (all frames +4.6 [+2.8, +6.5], common frames +4.3 [+2.4, +6.3]).
- videomae pixel: the prediction helps beyond the average of the context (all frames +3.5 [+1.7, +5.2], common frames +3.4 [+1.7, +5.4]).
- vjepa2 latent: AUC after min-max per clip 68.5, not above 76.6 of MAMTCF; auc_onset above the anomaly frequency at frame t.
- vjepa2 pixel: AUC after min-max per clip 61.2, not above 76.6 of MAMTCF; auc_onset not shown to be above the anomaly frequency at frame t.
- videomae latent: AUC after min-max per clip 66.7, not above 76.6 of MAMTCF; auc_onset above the anomaly frequency at frame t.
- videomae pixel: AUC after min-max per clip 62.1, not above 76.6 of MAMTCF; auc_onset not shown to be above the anomaly frequency at frame t.

## Latent minus pixel

| difference | all frames | common frames | verdict, all frames |
|---|---:|---:|---|
| vjepa2 latent - vjepa2 pixel | +10.0 [+7.7, +12.3] | +9.2 [+6.6, +11.8] | better |
| videomae latent - videomae pixel | +6.1 [+3.8, +8.4] | +6.3 [+3.7, +8.6] | better |

## Prediction: twin minus the average of the context

| difference | all frames | common frames | verdict, all frames |
|---|---:|---:|---|
| vjepa2 latent - vjepa2 latent average | +3.0 [+1.6, +4.5] | +2.6 [+0.9, +4.4] | better |
| vjepa2 pixel - vjepa2 pixel average | +1.4 [-0.4, +3.2] | +1.8 [-0.2, +3.7] | cannot say |
| videomae latent - videomae latent average | +4.6 [+2.8, +6.5] | +4.3 [+2.4, +6.3] | better |
| videomae pixel - videomae pixel average | +3.5 [+1.7, +5.2] | +3.4 [+1.7, +5.4] | better |

## Latent minus pixel without a prediction

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 latent copy - vjepa2 pixel copy | +11.0 [+8.3, +13.7] | +10.2 [+7.3, +13.2] |
| vjepa2 latent average - vjepa2 pixel average | +8.4 [+6.0, +10.6] | +8.4 [+5.8, +10.9] |
| videomae latent copy - videomae pixel copy | +5.0 [+2.6, +7.4] | +4.7 [+2.2, +7.5] |
| videomae latent average - videomae pixel average | +4.9 [+2.8, +7.2] | +5.4 [+3.1, +7.8] |

## Latent minus pixel at the same score

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 latent - vjepa2 pixel, mean_s1 | +10.9 [+8.4, +13.3] | +10.4 [+7.9, +12.9] |
| vjepa2 latent, max_s1 - vjepa2 pixel | +8.2 [+5.7, +10.7] | +7.1 [+4.6, +9.7] |

## Against the earlier methods

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 latent - anomaly_frequency | +9.5 [+6.1, +12.9] | +10.9 [+7.3, +14.3] |
| vjepa2 latent - HOF + GMM | +7.8 [+5.4, +10.2] | +7.1 [+4.4, +9.7] |
| vjepa2 latent - future frame, 3 seeds | +9.4 [+6.7, +11.9] | +8.6 [+5.5, +11.5] |
| vjepa2 latent - vjepa2 surprise | +1.0 [-0.3, +2.3] | +0.8 [-0.8, +2.3] |
| vjepa2 pixel - anomaly_frequency | -0.5 [-3.8, +2.7] | +1.7 [-2.0, +4.9] |
| vjepa2 pixel - HOF + GMM | -2.2 [-4.2, -0.1] | -2.1 [-4.5, +0.1] |
| vjepa2 pixel - future frame, 3 seeds | -0.7 [-2.8, +1.5] | -0.6 [-2.9, +1.7] |
| vjepa2 pixel - vjepa2 surprise | -9.0 [-11.5, -6.6] | -8.4 [-11.2, -5.7] |
| videomae latent - anomaly_frequency | +7.3 [+4.2, +10.5] | +9.1 [+6.0, +12.2] |
| videomae latent - HOF + GMM | +5.6 [+3.4, +7.9] | +5.3 [+2.7, +7.8] |
| videomae latent - future frame, 3 seeds | +7.2 [+4.6, +9.5] | +6.8 [+4.1, +9.4] |
| videomae latent - vjepa2 surprise | -1.2 [-2.8, +0.5] | -1.0 [-2.9, +0.8] |
| videomae pixel - anomaly_frequency | +1.2 [-1.9, +4.4] | +2.8 [-0.9, +6.2] |
| videomae pixel - HOF + GMM | -0.5 [-2.4, +1.4] | -1.0 [-3.2, +1.0] |
| videomae pixel - future frame, 3 seeds | +1.0 [-0.9, +2.8] | +0.5 [-1.6, +2.5] |
| videomae pixel - vjepa2 surprise | -7.4 [-9.9, -4.7] | -7.3 [-10.1, -4.4] |

## Against the other controls

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 latent - vjepa2 latent copy | +3.3 [+1.9, +4.6] | +2.6 [+1.1, +4.2] |
| vjepa2 latent - vjepa2 latent constant | +9.4 [+7.2, +11.6] | +9.9 [+7.2, +12.7] |
| vjepa2 latent - vjepa2 latent untrained | +20.2 [+16.1, +24.3] | +19.2 [+14.5, +24.2] |
| vjepa2 pixel - vjepa2 pixel copy | +4.3 [+2.7, +6.0] | +3.7 [+2.0, +5.4] |
| vjepa2 pixel - vjepa2 pixel constant | +4.6 [+1.3, +7.9] | +4.9 [+1.1, +8.7] |
| vjepa2 pixel - vjepa2 pixel untrained | +5.8 [+2.9, +8.8] | +6.0 [+2.2, +9.7] |
| videomae latent - videomae latent copy | +7.0 [+5.3, +8.6] | +6.3 [+4.5, +8.0] |
| videomae latent - videomae latent constant | +8.0 [+5.7, +10.1] | +8.2 [+5.7, +10.7] |
| videomae latent - videomae latent untrained | +13.8 [+10.9, +16.9] | +13.0 [+9.5, +16.3] |
| videomae pixel - videomae pixel copy | +5.9 [+4.5, +7.3] | +4.7 [+3.2, +6.2] |
| videomae pixel - videomae pixel constant | +7.2 [+3.8, +10.7] | +7.0 [+2.6, +11.1] |
| videomae pixel - videomae pixel untrained | +8.1 [+4.6, +11.7] | +7.4 [+3.3, +11.3] |

## Seeds, all frames

| twin | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| vjepa2 latent | 66.8 | 66.6 | 66.8 |
| vjepa2 pixel | 56.8 | 56.7 | 56.5 |
| videomae latent | 64.7 | 64.5 | 64.3 |
| videomae pixel | 58.6 | 58.2 | 58.3 |
| vjepa2 latent - vjepa2 pixel | +10.0 | +9.8 | +10.3 |
| videomae latent - videomae pixel | +6.1 | +6.3 | +6.0 |

## Bootstrap over the source videos, without a role in the verdict

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 latent - vjepa2 pixel | +10.0 [+7.7, +12.5] | +9.2 [+6.6, +12.2] |
| videomae latent - videomae pixel | +6.1 [+3.8, +8.3] | +6.3 [+3.8, +8.8] |
| vjepa2 latent - vjepa2 latent average | +3.0 [+1.6, +4.4] | +2.6 [+1.1, +4.3] |
| vjepa2 pixel - vjepa2 pixel average | +1.4 [-0.6, +3.2] | +1.8 [-0.4, +4.0] |
| videomae latent - videomae latent average | +4.6 [+2.9, +6.5] | +4.3 [+2.5, +6.2] |
| videomae pixel - videomae pixel average | +3.5 [+1.6, +5.3] | +3.4 [+1.4, +5.6] |

## AUC: all frames

1402 clips, 142747 frames, 33.1% anomalous.

| method | auc | auc_minmax | auc_clip | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|
| vjepa2 latent | 66.3 [65.0, 67.4] | 68.5 [67.5, 69.6] | 69.9 [68.9, 71.0] | 62.9 [61.4, 64.4] | 66.7 [64.5, 69.0] |
| vjepa2 latent, max_s1 | 64.2 [63.0, 65.3] | 64.9 [63.8, 65.9] | 66.2 [65.1, 67.3] | 61.2 [59.7, 62.4] | 64.9 [62.8, 66.9] |
| vjepa2 latent average | 67.6 [66.4, 68.8] | 68.7 [67.6, 69.8] | 71.9 [70.8, 73.0] | 63.5 [61.9, 65.0] | 63.7 [61.3, 66.0] |
| vjepa2 latent copy | 67.5 [66.3, 68.7] | 68.5 [67.4, 69.5] | 71.0 [69.9, 72.0] | 63.7 [62.1, 65.1] | 63.4 [61.0, 65.6] |
| vjepa2 latent constant | 50.7 [49.4, 52.0] | 51.9 [50.7, 53.1] | 51.6 [50.3, 52.9] | 50.4 [48.7, 52.2] | 57.3 [54.8, 59.9] |
| vjepa2 latent untrained | 47.4 [46.2, 48.5] | 46.8 [45.6, 47.8] | 47.4 [46.2, 48.6] | 48.4 [46.7, 49.8] | 46.6 [44.2, 48.8] |
| vjepa2 pixel | 61.0 [59.8, 62.2] | 61.2 [60.2, 62.2] | 62.6 [61.5, 63.6] | 58.1 [56.6, 59.6] | 56.7 [54.4, 59.0] |
| vjepa2 pixel, mean_s1 | 62.2 [60.8, 63.5] | 67.0 [66.0, 68.2] | 70.4 [69.3, 71.5] | 59.3 [57.6, 60.8] | 55.9 [53.4, 58.4] |
| vjepa2 pixel average | 61.9 [60.7, 63.1] | 59.1 [58.0, 60.2] | 62.7 [61.5, 63.9] | 59.2 [57.6, 60.7] | 55.3 [53.0, 57.7] |
| vjepa2 pixel copy | 61.1 [60.0, 62.3] | 58.6 [57.5, 59.7] | 62.1 [60.9, 63.3] | 58.7 [57.2, 60.2] | 52.4 [50.1, 54.6] |
| vjepa2 pixel constant | 48.3 [47.1, 49.4] | 46.6 [45.4, 47.6] | 46.9 [45.5, 48.2] | 48.4 [46.8, 49.9] | 52.1 [49.7, 54.5] |
| vjepa2 pixel untrained | 49.1 [47.9, 50.3] | 46.7 [45.5, 47.7] | 46.9 [45.6, 48.0] | 49.5 [47.8, 51.0] | 50.8 [48.5, 53.1] |
| videomae latent | 66.0 [64.9, 67.2] | 66.7 [65.6, 67.8] | 69.2 [68.0, 70.3] | 62.3 [60.8, 63.6] | 64.5 [62.3, 66.5] |
| videomae latent average | 65.0 [63.8, 66.1] | 65.0 [63.9, 66.1] | 68.9 [67.7, 70.0] | 61.3 [59.9, 62.8] | 59.9 [57.6, 62.1] |
| videomae latent copy | 63.0 [61.9, 64.2] | 63.3 [62.2, 64.4] | 65.3 [64.2, 66.4] | 59.8 [58.5, 61.2] | 57.5 [55.3, 59.6] |
| videomae latent constant | 55.1 [53.9, 56.4] | 58.4 [57.2, 59.5] | 59.3 [57.9, 60.7] | 54.2 [52.5, 55.7] | 56.5 [54.2, 59.0] |
| videomae latent untrained | 56.1 [55.0, 57.2] | 57.2 [56.1, 58.2] | 57.8 [56.7, 58.9] | 56.0 [54.6, 57.4] | 50.7 [48.2, 53.0] |
| videomae pixel | 63.7 [62.5, 64.9] | 62.1 [61.1, 63.0] | 65.1 [64.0, 66.1] | 60.3 [58.9, 61.7] | 58.4 [56.1, 60.6] |
| videomae pixel average | 61.5 [60.2, 62.7] | 58.8 [57.7, 59.8] | 62.4 [61.2, 63.7] | 58.6 [57.0, 60.2] | 54.9 [52.5, 57.2] |
| videomae pixel copy | 61.2 [60.0, 62.3] | 59.0 [57.9, 60.0] | 62.6 [61.4, 63.7] | 58.8 [57.3, 60.3] | 52.5 [50.1, 54.7] |
| videomae pixel constant | 47.9 [46.7, 49.1] | 45.7 [44.5, 46.9] | 45.6 [44.4, 46.9] | 48.4 [46.8, 50.0] | 51.2 [48.7, 53.6] |
| videomae pixel untrained | 47.8 [46.6, 48.9] | 44.7 [43.6, 45.7] | 44.3 [43.0, 45.4] | 48.1 [46.6, 49.6] | 50.3 [47.8, 52.6] |
| anomaly_frequency | 76.7 [75.6, 77.8] | 76.7 [75.6, 77.8] | 81.2 [80.0, 82.2] | 55.0 [53.0, 56.9] | 57.2 [55.0, 59.2] |
| HOF + GMM | 68.7 [67.6, 69.9] | 66.7 [65.5, 67.9] | 73.4 [72.3, 74.4] | 66.8 [65.4, 68.2] | 58.9 [56.7, 61.0] |
| future frame, 3 seeds | 68.0 [66.8, 69.1] | 68.8 [67.6, 69.8] | 74.1 [73.0, 75.0] | 66.5 [65.2, 67.9] | 57.4 [55.1, 59.7] |
| vjepa2 surprise | 66.6 [65.4, 67.7] | 67.4 [66.4, 68.4] | 70.1 [69.1, 71.2] | 62.9 [61.4, 64.3] | 65.7 [63.4, 67.8] |

## AUC: common frames, from frame 30 on

1401 clips, 100691 frames, 42.7% anomalous.

| method | auc | auc_minmax | auc_clip | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|
| vjepa2 latent | 62.4 [61.1, 63.8] | 63.8 [62.6, 65.1] | 64.3 [62.9, 65.6] | 61.9 [60.3, 63.6] | 66.3 [63.6, 68.9] |
| vjepa2 latent, max_s1 | 61.3 [60.0, 62.5] | 61.6 [60.5, 62.7] | 62.7 [61.5, 63.8] | 60.2 [58.6, 61.6] | 64.2 [61.8, 66.3] |
| vjepa2 latent average | 66.7 [65.3, 68.1] | 67.1 [65.9, 68.5] | 69.5 [68.1, 70.8] | 63.5 [61.8, 65.1] | 63.7 [60.9, 66.3] |
| vjepa2 latent copy | 67.1 [65.9, 68.5] | 67.6 [66.5, 68.8] | 69.5 [68.3, 70.8] | 63.9 [62.3, 65.5] | 63.7 [61.0, 66.2] |
| vjepa2 latent constant | 44.2 [42.7, 45.7] | 42.4 [41.1, 44.0] | 40.1 [38.7, 41.7] | 48.6 [46.6, 50.5] | 56.5 [53.3, 59.3] |
| vjepa2 latent untrained | 53.9 [52.5, 55.3] | 57.7 [56.5, 59.1] | 60.3 [58.8, 61.7] | 48.9 [47.2, 50.6] | 47.1 [44.4, 50.2] |
| vjepa2 pixel | 60.3 [58.9, 61.5] | 59.7 [58.6, 60.8] | 60.2 [59.0, 61.4] | 58.7 [57.0, 60.3] | 57.1 [54.5, 59.7] |
| vjepa2 pixel, mean_s1 | 62.3 [60.8, 63.8] | 66.2 [64.9, 67.5] | 68.8 [67.4, 70.0] | 60.3 [58.5, 62.0] | 56.0 [52.9, 58.8] |
| vjepa2 pixel average | 64.0 [62.7, 65.3] | 60.6 [59.3, 61.8] | 64.6 [63.3, 65.8] | 60.2 [58.6, 61.8] | 55.3 [52.8, 57.7] |
| vjepa2 pixel copy | 64.5 [63.3, 65.8] | 61.4 [60.1, 62.6] | 64.3 [63.0, 65.5] | 60.7 [59.1, 62.1] | 53.5 [50.9, 56.0] |
| vjepa2 pixel constant | 46.1 [44.8, 47.6] | 43.6 [42.3, 45.0] | 43.4 [41.9, 45.0] | 47.5 [45.8, 49.3] | 52.2 [49.5, 55.1] |
| vjepa2 pixel untrained | 48.2 [46.7, 49.6] | 45.4 [44.2, 46.8] | 44.9 [43.5, 46.3] | 49.3 [47.5, 51.0] | 51.2 [48.3, 54.0] |
| videomae latent | 64.5 [63.2, 65.7] | 64.9 [63.8, 66.1] | 67.0 [65.8, 68.2] | 61.9 [60.3, 63.3] | 64.5 [62.0, 66.8] |
| videomae latent average | 66.1 [64.7, 67.3] | 65.9 [64.7, 67.1] | 69.6 [68.3, 70.7] | 61.9 [60.3, 63.4] | 60.2 [57.7, 62.7] |
| videomae latent copy | 65.1 [63.9, 66.3] | 65.2 [64.0, 66.3] | 66.4 [65.1, 67.5] | 60.7 [59.1, 62.1] | 58.3 [55.8, 60.7] |
| videomae latent constant | 53.3 [51.8, 54.8] | 56.5 [55.2, 57.8] | 57.7 [56.2, 59.2] | 53.6 [51.8, 55.4] | 56.3 [53.5, 59.2] |
| videomae latent untrained | 62.8 [61.6, 64.1] | 65.5 [64.3, 66.7] | 68.0 [66.6, 69.2] | 57.5 [56.0, 59.1] | 51.6 [48.8, 54.2] |
| videomae pixel | 64.1 [62.9, 65.3] | 62.2 [61.0, 63.3] | 64.1 [62.9, 65.2] | 60.9 [59.4, 62.4] | 58.2 [55.5, 60.8] |
| videomae pixel average | 63.5 [62.1, 64.8] | 60.2 [58.9, 61.5] | 64.0 [62.6, 65.3] | 59.6 [58.0, 61.2] | 54.8 [52.2, 57.2] |
| videomae pixel copy | 64.5 [63.3, 65.7] | 61.7 [60.4, 62.8] | 64.6 [63.3, 65.8] | 60.7 [59.1, 62.2] | 53.6 [50.9, 56.0] |
| videomae pixel constant | 46.2 [44.8, 47.5] | 42.6 [41.4, 43.9] | 41.9 [40.5, 43.4] | 47.7 [46.0, 49.4] | 51.2 [48.4, 54.1] |
| videomae pixel untrained | 46.7 [45.4, 48.0] | 43.1 [41.9, 44.2] | 41.7 [40.5, 43.0] | 47.8 [46.3, 49.4] | 50.8 [47.9, 53.6] |
| anomaly_frequency | 68.5 [66.9, 70.0] | 70.1 [68.6, 71.4] | 72.6 [71.2, 74.1] | 54.2 [52.1, 56.5] | 55.5 [53.4, 57.6] |
| HOF + GMM | 73.1 [71.8, 74.4] | 70.8 [69.6, 72.1] | 78.0 [77.0, 79.1] | 68.8 [67.2, 70.3] | 59.2 [56.7, 61.7] |
| future frame, 3 seeds | 73.6 [72.4, 74.9] | 73.5 [72.3, 74.7] | 80.6 [79.5, 81.5] | 68.9 [67.4, 70.4] | 57.7 [55.2, 60.2] |
| vjepa2 surprise | 65.4 [64.2, 66.7] | 65.7 [64.6, 66.9] | 68.1 [66.9, 69.3] | 62.2 [60.6, 63.7] | 65.6 [63.0, 68.0] |

## Other metrics, threshold of 10%: all frames

1402 clips, 142747 frames, 33.1% anomalous.

| method | ap | recall | precision | false_alarms | delay | detected |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 48.9 [47.2, 50.6] | 42.9 [40.9, 44.9] | 50.8 [49.0, 52.5] | 11.0 [9.7, 12.3] | 7.7 [6.7, 8.3] | 71.7 [69.4, 73.9] |
| vjepa2 latent, max_s1 | 45.6 [44.1, 47.2] | 28.7 [27.2, 30.1] | 51.5 [49.6, 53.4] | 7.9 [6.9, 9.0] | 9.0 [8.7, 10.0] | 70.3 [68.1, 72.3] |
| vjepa2 latent average | 50.3 [48.6, 52.0] | 38.1 [36.2, 40.1] | 54.6 [52.6, 56.5] | 10.7 [9.3, 12.2] | 7.0 [7.0, 8.0] | 66.4 [64.0, 68.8] |
| vjepa2 latent copy | 49.7 [48.1, 51.4] | 37.8 [36.0, 39.6] | 54.6 [52.7, 56.5] | 12.2 [10.7, 13.8] | 7.0 [6.0, 8.0] | 69.0 [66.5, 71.5] |
| vjepa2 latent constant | 32.3 [31.0, 33.8] | 19.7 [17.8, 21.8] | 31.4 [29.2, 33.8] | 10.3 [8.6, 12.0] | 13.0 [11.0, 14.5] | 34.0 [31.5, 36.7] |
| vjepa2 latent untrained | 31.3 [30.2, 32.5] | 4.9 [4.1, 5.8] | 27.5 [24.5, 30.9] | 9.7 [8.6, 10.8] | 0.0 [0.0, 0.0] | 11.6 [10.4, 12.7] |
| vjepa2 pixel | 42.9 [41.3, 44.5] | 24.4 [22.9, 26.1] | 48.1 [46.0, 50.1] | 9.0 [7.8, 10.2] | 12.0 [11.3, 13.0] | 61.3 [59.0, 63.6] |
| vjepa2 pixel, mean_s1 | 46.1 [44.3, 47.9] | 30.7 [28.6, 32.9] | 50.7 [48.3, 52.8] | 12.3 [10.6, 14.0] | 8.7 [7.0, 9.8] | 50.3 [47.9, 52.9] |
| vjepa2 pixel average | 42.2 [40.7, 43.7] | 18.1 [16.9, 19.4] | 46.2 [43.8, 48.7] | 10.0 [8.6, 11.5] | 11.0 [9.0, 12.0] | 54.9 [52.4, 57.4] |
| vjepa2 pixel copy | 41.3 [39.7, 42.8] | 17.1 [15.8, 18.5] | 45.2 [42.6, 47.8] | 10.3 [9.1, 11.8] | 11.0 [10.0, 12.0] | 54.6 [52.0, 57.2] |
| vjepa2 pixel constant | 31.6 [30.5, 32.8] | 9.6 [8.2, 11.0] | 28.4 [25.8, 30.8] | 10.4 [8.7, 12.0] | 2.0 [0.0, 6.0] | 20.6 [18.5, 22.6] |
| vjepa2 pixel untrained | 33.1 [31.6, 34.7] | 8.9 [7.6, 10.4] | 34.0 [30.5, 37.1] | 8.0 [6.7, 9.5] | 9.2 [6.0, 12.4] | 20.4 [18.5, 22.4] |
| videomae latent | 47.0 [45.4, 48.6] | 31.9 [30.1, 33.5] | 51.6 [49.6, 53.6] | 9.9 [8.6, 11.3] | 10.0 [9.0, 10.3] | 70.0 [67.7, 72.2] |
| videomae latent average | 47.3 [45.8, 48.9] | 28.9 [27.3, 30.5] | 51.8 [49.8, 54.0] | 11.6 [10.2, 13.2] | 9.0 [9.0, 10.0] | 68.8 [66.5, 71.2] |
| videomae latent copy | 42.4 [41.0, 43.9] | 30.2 [28.7, 31.7] | 45.9 [44.1, 47.9] | 16.4 [14.7, 18.1] | 9.0 [8.0, 10.0] | 73.3 [71.0, 75.4] |
| videomae latent constant | 37.1 [35.6, 38.7] | 20.8 [19.0, 22.5] | 39.5 [37.2, 41.9] | 13.6 [11.9, 15.5] | 9.0 [8.0, 11.0] | 47.6 [44.8, 50.1] |
| videomae latent untrained | 36.0 [34.9, 37.2] | 5.6 [4.9, 6.3] | 32.7 [30.1, 35.7] | 8.7 [7.6, 9.9] | 1.6 [0.6, 2.8] | 18.7 [17.1, 20.3] |
| videomae pixel | 44.5 [42.8, 46.1] | 27.4 [25.9, 29.2] | 49.4 [47.3, 51.3] | 9.8 [8.6, 11.1] | 11.0 [10.0, 12.0] | 64.5 [62.3, 66.8] |
| videomae pixel average | 41.6 [40.1, 43.2] | 20.5 [19.2, 21.9] | 45.1 [42.8, 47.4] | 11.8 [10.4, 13.5] | 10.0 [8.0, 11.0] | 57.8 [55.4, 60.3] |
| videomae pixel copy | 41.2 [39.6, 42.7] | 15.8 [14.6, 17.0] | 45.3 [42.6, 47.9] | 9.7 [8.6, 11.2] | 11.0 [9.0, 12.0] | 52.9 [50.5, 55.5] |
| videomae pixel constant | 31.8 [30.6, 33.0] | 8.6 [7.2, 10.0] | 31.3 [28.4, 34.2] | 7.5 [6.2, 9.0] | 1.0 [0.0, 5.0] | 15.5 [13.6, 17.3] |
| videomae pixel untrained | 31.9 [30.6, 33.2] | 7.7 [6.5, 9.0] | 30.8 [27.8, 33.8] | 7.4 [6.2, 8.8] | 5.3 [1.2, 10.0] | 16.9 [15.1, 18.7] |
| anomaly_frequency | 56.8 [55.1, 58.6] | 39.6 [38.2, 41.0] | 61.9 [60.0, 63.9] | 10.6 [9.8, 11.3] | 4.0 [4.0, 5.0] | 86.4 [84.7, 88.2] |
| HOF + GMM | 54.4 [52.7, 56.1] | 29.0 [27.3, 30.9] | 63.2 [61.0, 65.2] | 10.4 [9.4, 11.4] | 5.0 [4.0, 6.0] | 74.0 [71.7, 76.2] |
| future frame, 3 seeds | 51.2 [49.6, 52.8] | 25.3 [23.8, 26.9] | 59.3 [57.0, 61.5] | 11.7 [10.6, 12.9] | 5.0 [5.0, 6.0] | 71.6 [69.2, 73.8] |
| vjepa2 surprise | 48.0 [46.5, 49.6] | 37.4 [35.5, 39.1] | 51.2 [49.5, 53.0] | 12.1 [10.6, 13.6] | 6.0 [6.0, 8.0] | 70.9 [68.5, 73.3] |

## Other metrics, threshold of 10%: common frames, from frame 30 on

1401 clips, 100691 frames, 42.7% anomalous.

| method | ap | recall | precision | false_alarms | delay | detected |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 54.2 [52.3, 56.2] | 48.4 [46.3, 50.6] | 54.2 [52.5, 56.0] | 12.8 [10.6, 15.0] | 5.3 [4.3, 6.0] | 75.4 [73.1, 77.4] |
| vjepa2 latent, max_s1 | 52.2 [50.5, 53.9] | 39.0 [37.2, 40.7] | 54.8 [53.1, 56.6] | 11.4 [9.8, 12.9] | 5.3 [4.7, 6.0] | 78.9 [76.9, 80.8] |
| vjepa2 latent average | 57.3 [55.5, 59.1] | 44.9 [42.7, 47.0] | 58.9 [57.0, 60.8] | 15.0 [12.5, 17.7] | 4.0 [4.0, 5.0] | 70.7 [68.1, 72.9] |
| vjepa2 latent copy | 57.5 [55.7, 59.3] | 44.8 [42.7, 46.9] | 60.5 [58.6, 62.4] | 15.8 [13.4, 18.3] | 5.0 [4.0, 6.0] | 74.9 [72.6, 77.0] |
| vjepa2 latent constant | 37.8 [36.2, 39.4] | 22.6 [20.5, 24.8] | 35.2 [32.8, 37.7] | 12.0 [9.2, 14.9] | 10.0 [8.0, 12.0] | 36.8 [34.1, 39.3] |
| vjepa2 latent untrained | 45.9 [44.1, 47.7] | 4.2 [3.5, 5.0] | 47.7 [42.2, 53.1] | 7.6 [6.4, 8.8] | 0.0 [0.0, 0.0] | 10.5 [9.5, 11.7] |
| vjepa2 pixel | 51.0 [49.2, 53.0] | 25.4 [23.6, 27.0] | 54.3 [52.0, 56.7] | 9.6 [8.2, 11.3] | 9.7 [8.7, 10.3] | 61.0 [58.6, 63.2] |
| vjepa2 pixel, mean_s1 | 54.5 [52.5, 56.7] | 27.4 [25.2, 29.6] | 59.8 [57.1, 62.5] | 9.8 [7.5, 12.1] | 8.7 [7.3, 9.7] | 45.3 [42.8, 47.6] |
| vjepa2 pixel average | 52.8 [50.9, 54.7] | 21.6 [20.2, 22.9] | 55.9 [53.3, 58.4] | 12.6 [10.9, 14.4] | 8.0 [6.0, 8.0] | 58.4 [55.7, 61.0] |
| vjepa2 pixel copy | 53.3 [51.5, 55.2] | 17.6 [16.1, 18.9] | 56.5 [53.8, 59.0] | 10.6 [9.2, 11.9] | 9.0 [8.0, 10.0] | 54.0 [51.4, 56.7] |
| vjepa2 pixel constant | 39.8 [38.2, 41.3] | 7.7 [6.5, 9.1] | 35.3 [31.8, 38.7] | 8.2 [6.2, 10.4] | 2.0 [0.0, 8.0] | 16.2 [14.3, 18.1] |
| vjepa2 pixel untrained | 42.1 [40.2, 44.0] | 7.5 [6.2, 8.8] | 44.1 [39.2, 48.6] | 6.2 [4.6, 8.0] | 7.1 [4.7, 10.4] | 16.9 [15.1, 18.8] |
| videomae latent | 54.5 [52.8, 56.4] | 40.2 [38.4, 41.9] | 56.5 [54.7, 58.4] | 12.3 [10.5, 14.2] | 6.0 [5.7, 6.7] | 76.3 [74.1, 78.2] |
| videomae latent average | 57.0 [55.2, 58.8] | 32.5 [30.7, 34.1] | 59.6 [57.7, 61.4] | 13.8 [12.1, 15.7] | 6.0 [6.0, 7.0] | 70.9 [68.6, 73.3] |
| videomae latent copy | 53.2 [51.6, 54.7] | 28.7 [27.2, 30.2] | 56.0 [54.0, 57.8] | 13.8 [12.2, 15.6] | 8.0 [7.0, 8.0] | 70.9 [68.5, 73.1] |
| videomae latent constant | 45.7 [43.9, 47.5] | 23.1 [21.3, 24.9] | 47.7 [45.2, 50.3] | 14.5 [12.4, 17.0] | 6.0 [5.0, 8.0] | 49.3 [46.7, 51.6] |
| videomae latent untrained | 52.1 [50.5, 53.9] | 5.8 [5.1, 6.6] | 54.1 [50.1, 58.6] | 8.4 [6.8, 10.1] | 1.2 [0.4, 2.0] | 20.0 [18.5, 21.7] |
| videomae pixel | 52.9 [51.1, 54.8] | 27.8 [26.0, 29.6] | 55.7 [53.6, 58.0] | 9.9 [8.4, 11.4] | 8.3 [8.0, 9.7] | 63.9 [61.6, 66.1] |
| videomae pixel average | 52.1 [50.2, 54.0] | 21.6 [20.3, 22.9] | 54.4 [51.9, 56.9] | 13.2 [11.5, 15.1] | 7.0 [6.0, 8.0] | 59.1 [56.4, 61.5] |
| videomae pixel copy | 53.3 [51.5, 55.1] | 17.4 [16.0, 18.7] | 56.6 [54.1, 59.1] | 10.4 [9.1, 11.7] | 8.0 [7.0, 10.0] | 54.6 [51.8, 57.0] |
| videomae pixel constant | 40.1 [38.7, 41.8] | 9.0 [7.4, 10.5] | 38.9 [35.5, 42.3] | 7.1 [5.3, 8.8] | 1.0 [0.0, 3.0] | 15.8 [13.9, 17.6] |
| videomae pixel untrained | 40.5 [39.0, 42.2] | 8.0 [6.7, 9.3] | 38.3 [34.6, 41.6] | 7.1 [5.3, 9.0] | 3.4 [1.2, 7.5] | 17.4 [15.7, 19.3] |
| anomaly_frequency | 58.3 [56.5, 60.1] | 10.4 [10.0, 10.8] | 64.5 [62.1, 66.9] | 8.2 [7.6, 8.7] | 12.0 [12.0, 13.0] | 68.7 [66.2, 71.1] |
| HOF + GMM | 66.5 [64.7, 68.1] | 27.9 [26.2, 29.8] | 75.8 [73.6, 77.7] | 11.0 [9.3, 12.8] | 4.0 [3.0, 4.0] | 69.4 [67.0, 71.7] |
| future frame, 3 seeds | 65.4 [63.4, 67.1] | 27.1 [25.3, 28.9] | 73.4 [71.0, 75.4] | 13.8 [11.7, 15.9] | 4.0 [3.0, 4.3] | 70.2 [67.9, 72.6] |
| vjepa2 surprise | 55.3 [53.5, 57.1] | 41.6 [39.6, 43.5] | 57.0 [55.3, 58.7] | 11.9 [10.2, 13.8] | 5.0 [4.0, 6.0] | 73.8 [71.4, 76.0] |

## Alarms on the common frames, without a role in the choices or in the verdict

The thresholds are exceeded by the given share of the development frames before the anomaly. A run of alarm frames is one alarm; the alarms per minute count those that start before the anomaly. * tested before the twins: computed from the saved scores and added after that test run. Without intervals.

### Alarms with the threshold of 10%

| method | recall | precision | false alarms, % of normal frames | alarms per minute of normal driving | clips with an alarm in the anomaly, % | delay, frames |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 48.4 | 54.2 | 12.8 | 11.4 | 75.4 | 5.3 |
| vjepa2 pixel | 25.4 | 54.3 | 9.6 | 14.5 | 61.0 | 9.7 |
| videomae latent | 40.2 | 56.5 | 12.3 | 13.0 | 76.3 | 6.0 |
| videomae pixel | 27.8 | 55.7 | 9.9 | 15.4 | 63.9 | 8.3 |
| anomaly_frequency * | 10.4 | 64.5 | 8.2 | 11.3 | 68.7 | 12.0 |
| flow prediction * | 24.5 | 72.8 | 13.1 | 21.9 | 64.9 | 4.0 |
| color histogram * | 22.3 | 68.0 | 13.3 | 34.6 | 69.1 | 4.0 |
| HOF + GMM * | 27.9 | 75.8 | 11.0 | 22.8 | 69.4 | 4.0 |
| HOG + HOF + MBH, kNN * | 19.3 | 76.4 | 10.5 | 20.4 | 55.9 | 4.0 |
| Bayesian surprise * | 22.4 | 74.4 | 11.7 | 10.3 | 52.8 | 5.0 |
| ConvAE, 3 seeds * | 16.9 | 64.0 | 10.3 | 12.3 | 46.2 | 4.3 |
| future frame, 3 seeds * | 27.1 | 73.4 | 13.8 | 25.4 | 70.2 | 4.0 |
| vjepa2 surprise * | 41.6 | 57.0 | 11.9 | 13.4 | 73.8 | 5.0 |
| vjepa2 average * | 44.7 | 58.8 | 15.0 | 13.1 | 70.5 | 4.5 |
| vjepa2 copy * | 45.1 | 60.5 | 15.7 | 15.7 | 75.2 | 4.5 |
| vjepa2 untrained * | 4.7 | 46.8 | 8.8 | 7.8 | 13.3 | 0.0 |
| vjepa2 kNN * | 25.3 | 35.3 | 9.7 | 4.9 | 40.7 | 13.0 |
| videomae surprise * | 20.0 | 62.4 | 9.5 | 10.4 | 47.0 | 8.0 |
| videomae average * | 21.2 | 64.6 | 13.1 | 17.3 | 58.7 | 6.0 |
| videomae copy * | 18.2 | 65.9 | 10.6 | 15.8 | 50.2 | 7.0 |
| videomae untrained * | 7.4 | 38.6 | 6.4 | 5.0 | 16.6 | 3.6 |
| videomae kNN * | 21.7 | 37.2 | 10.5 | 5.1 | 31.7 | 12.0 |

### Alarms with the threshold of 5%

| method | recall | precision | false alarms, % of normal frames | alarms per minute of normal driving | clips with an alarm in the anomaly, % | delay, frames |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 38.2 | 56.1 | 6.9 | 6.6 | 65.8 | 8.0 |
| vjepa2 pixel | 16.7 | 56.2 | 4.7 | 7.8 | 47.7 | 12.3 |
| videomae latent | 26.9 | 58.3 | 6.5 | 8.3 | 64.1 | 9.3 |
| videomae pixel | 19.3 | 56.5 | 5.1 | 9.4 | 53.4 | 11.7 |
| anomaly_frequency * | 2.1 | 65.3 | 1.7 | 10.3 | 64.6 | 13.0 |
| flow prediction * | 17.4 | 75.5 | 8.2 | 15.1 | 55.0 | 6.0 |
| color histogram * | 15.0 | 70.2 | 7.5 | 21.9 | 57.8 | 5.0 |
| HOF + GMM * | 19.9 | 79.6 | 6.1 | 14.6 | 59.7 | 6.0 |
| HOG + HOF + MBH, kNN * | 13.9 | 79.2 | 6.2 | 12.7 | 47.4 | 5.0 |
| Bayesian surprise * | 15.0 | 78.6 | 5.9 | 6.3 | 41.0 | 7.0 |
| ConvAE, 3 seeds * | 10.6 | 67.2 | 5.7 | 7.7 | 36.0 | 7.0 |
| future frame, 3 seeds * | 19.4 | 76.7 | 8.2 | 16.9 | 62.8 | 5.7 |
| vjepa2 surprise * | 33.0 | 58.4 | 7.4 | 9.2 | 65.8 | 7.0 |
| vjepa2 average * | 35.1 | 61.4 | 8.0 | 7.1 | 62.2 | 7.0 |
| vjepa2 copy * | 33.9 | 63.1 | 8.6 | 9.1 | 64.1 | 8.0 |
| vjepa2 untrained * | 2.8 | 46.0 | 5.2 | 5.1 | 8.9 | 0.0 |
| vjepa2 kNN * | 17.8 | 33.7 | 6.4 | 2.9 | 30.6 | 16.0 |
| videomae surprise * | 14.0 | 63.6 | 5.9 | 6.9 | 37.8 | 11.0 |
| videomae average * | 14.1 | 65.0 | 8.1 | 11.7 | 50.7 | 8.0 |
| videomae copy * | 11.8 | 68.3 | 5.5 | 10.4 | 40.9 | 11.0 |
| videomae untrained * | 3.9 | 40.0 | 3.1 | 2.4 | 9.2 | 5.9 |
| videomae kNN * | 15.4 | 37.6 | 5.6 | 2.8 | 24.3 | 15.0 |

### Alarms with the threshold of 1%

| method | recall | precision | false alarms, % of normal frames | alarms per minute of normal driving | clips with an alarm in the anomaly, % | delay, frames |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 19.6 | 60.8 | 1.5 | 1.9 | 44.9 | 12.0 |
| vjepa2 pixel | 6.3 | 57.6 | 1.0 | 1.9 | 25.8 | 18.0 |
| videomae latent | 8.3 | 61.7 | 1.3 | 2.3 | 34.7 | 14.0 |
| videomae pixel | 7.3 | 56.8 | 1.0 | 2.0 | 31.4 | 16.7 |
| anomaly_frequency * | 0.0 | - | 0.0 | 0.0 | 0.0 | - |
| flow prediction * | 8.3 | 78.7 | 2.7 | 6.5 | 37.6 | 9.0 |
| color histogram * | 4.7 | 75.9 | 1.4 | 5.5 | 28.8 | 9.0 |
| HOF + GMM * | 9.5 | 85.5 | 1.9 | 5.7 | 40.1 | 8.0 |
| HOG + HOF + MBH, kNN * | 6.3 | 84.3 | 1.7 | 4.8 | 30.7 | 8.0 |
| Bayesian surprise * | 8.2 | 82.6 | 2.3 | 2.5 | 26.5 | 9.0 |
| ConvAE, 3 seeds * | 3.5 | 75.0 | 1.2 | 2.9 | 19.7 | 9.0 |
| future frame, 3 seeds * | 8.3 | 80.3 | 2.2 | 6.3 | 40.3 | 8.0 |
| vjepa2 surprise * | 17.0 | 60.5 | 1.9 | 2.9 | 47.1 | 10.0 |
| vjepa2 average * | 13.8 | 65.7 | 1.3 | 1.3 | 34.2 | 12.0 |
| vjepa2 copy * | 12.7 | 64.8 | 1.6 | 2.2 | 36.3 | 14.0 |
| vjepa2 untrained * | 1.0 | 45.0 | 1.7 | 1.8 | 3.5 | 0.3 |
| vjepa2 kNN * | 12.1 | 31.8 | 3.3 | 1.9 | 22.5 | 19.0 |
| videomae surprise * | 4.5 | 65.4 | 1.7 | 2.7 | 20.5 | 15.0 |
| videomae average * | 3.2 | 66.6 | 1.3 | 2.5 | 21.8 | 15.0 |
| videomae copy * | 4.5 | 70.3 | 1.2 | 3.1 | 24.0 | 15.0 |
| videomae untrained * | 0.8 | 43.4 | 0.5 | 0.4 | 2.0 | 14.4 |
| videomae kNN * | 10.3 | 39.6 | 2.6 | 1.4 | 17.9 | 18.0 |

### Alarms after 5 frames in a row above the threshold of 5%

| method | recall | precision | false alarms, % of normal frames | alarms per minute of normal driving | clips with an alarm in the anomaly, % | delay, frames |
|---|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 28.7 | 54.1 | 3.4 | 3.0 | 55.4 | 11.7 |
| vjepa2 pixel | 8.1 | 55.3 | 1.2 | 1.5 | 25.2 | 18.3 |
| videomae latent | 16.8 | 56.6 | 2.5 | 2.9 | 46.4 | 13.7 |
| videomae pixel | 9.4 | 55.0 | 1.1 | 1.6 | 30.4 | 18.2 |
| anomaly_frequency * | 0.0 | - | 0.0 | 0.0 | 0.0 | - |
| flow prediction * | 8.2 | 83.3 | 2.5 | 2.6 | 27.6 | 10.0 |
| color histogram * | 5.0 | 82.1 | 1.0 | 1.9 | 20.8 | 12.0 |
| HOF + GMM * | 9.2 | 88.2 | 1.4 | 1.7 | 28.1 | 11.0 |
| HOG + HOF + MBH, kNN * | 6.2 | 87.3 | 1.5 | 2.2 | 21.0 | 10.5 |
| Bayesian surprise * | 9.4 | 81.2 | 2.5 | 3.0 | 31.0 | 11.0 |
| ConvAE, 3 seeds * | 5.8 | 65.0 | 2.5 | 2.1 | 17.2 | 8.3 |
| future frame, 3 seeds * | 9.2 | 83.9 | 2.5 | 2.5 | 31.8 | 10.0 |
| vjepa2 surprise * | 22.8 | 56.9 | 2.9 | 3.6 | 53.0 | 11.0 |
| vjepa2 average * | 26.5 | 59.3 | 4.3 | 3.3 | 52.7 | 11.0 |
| vjepa2 copy * | 24.0 | 62.2 | 4.1 | 2.9 | 52.0 | 12.0 |
| vjepa2 untrained * | 1.8 | 47.7 | 2.6 | 2.0 | 5.5 | 2.5 |
| vjepa2 kNN * | 14.0 | 31.0 | 4.7 | 1.9 | 23.9 | 20.0 |
| videomae surprise * | 7.6 | 62.1 | 2.6 | 2.6 | 23.8 | 15.0 |
| videomae average * | 5.3 | 65.3 | 2.4 | 3.5 | 27.1 | 14.0 |
| videomae copy * | 4.9 | 71.9 | 1.3 | 1.6 | 16.6 | 17.0 |
| videomae untrained * | 2.9 | 37.8 | 1.9 | 1.3 | 6.1 | 5.2 |
| videomae kNN * | 12.6 | 35.2 | 4.0 | 2.1 | 21.1 | 18.0 |

## Ego and non-ego, only for information

805 ego and 597 non-ego clips.

| method | ego, all frames | ego, common frames | non_ego, all frames | non_ego, common frames |
|---|---:|---:|---:|---:|
| vjepa2 latent | 77.6 [75.4, 80.1] | 77.2 [74.7, 79.9] | 56.4 [52.8, 60.2] | 55.3 [50.9, 59.2] |
| vjepa2 pixel | 62.3 [59.7, 65.1] | 62.9 [59.9, 65.8] | 53.2 [49.9, 56.6] | 53.6 [49.8, 57.3] |
| videomae latent | 73.2 [70.9, 75.6] | 73.5 [70.7, 76.3] | 56.4 [52.5, 59.9] | 55.5 [51.3, 59.0] |
| videomae pixel | 63.4 [60.7, 66.1] | 63.8 [60.9, 66.7] | 57.0 [53.7, 60.4] | 56.4 [52.4, 60.3] |
| anomaly_frequency | 55.1 [52.1, 57.8] | 53.4 [50.7, 56.1] | 59.2 [55.9, 62.4] | 58.2 [55.0, 61.3] |
| HOF + GMM | 67.3 [64.9, 70.0] | 68.9 [66.1, 71.9] | 54.8 [51.3, 58.2] | 53.5 [49.1, 57.8] |
| future frame, 3 seeds | 63.3 [60.6, 66.1] | 65.3 [62.4, 68.4] | 55.2 [51.6, 58.6] | 53.8 [49.7, 58.0] |
| vjepa2 surprise | 76.0 [73.7, 78.5] | 76.1 [73.6, 78.6] | 56.1 [52.7, 59.6] | 54.7 [50.8, 58.4] |
| vjepa2 latent - vjepa2 pixel | +15.3 [+12.6, +18.1] | +14.3 [+11.4, +17.1] | +3.2 [-0.6, +7.2] | +1.7 [-3.1, +6.0] |
| videomae latent - videomae pixel | +9.9 [+7.1, +12.6] | +9.7 [+6.7, +12.7] | -0.6 [-4.5, +2.9] | -0.9 [-5.3, +3.2] |
| vjepa2 latent - vjepa2 latent average | +3.5 [+2.0, +5.1] | +2.9 [+1.3, +4.6] | +1.2 [-1.4, +3.9] | +0.9 [-2.1, +3.9] |
| vjepa2 pixel - vjepa2 pixel average | +3.0 [+0.6, +5.5] | +3.8 [+1.6, +6.2] | -1.4 [-4.3, +1.4] | -1.2 [-4.6, +2.2] |
| videomae latent - videomae latent average | +5.0 [+2.7, +7.0] | +4.4 [+2.1, +6.6] | +3.6 [+0.4, +6.7] | +3.4 [+0.1, +6.9] |
| videomae pixel - videomae pixel average | +4.5 [+2.1, +6.9] | +5.1 [+2.8, +7.7] | +3.2 [+0.7, +5.8] | +2.6 [-0.0, +5.3] |

## Categories, only for information

auc_onset on all frames, without an interval. Categories with fewer than 20 clips are together.

| method | turning (485) | lateral (236) | moving_ahead_or_waiting (194) | oncoming (134) | leave_to_right (118) | leave_to_left (99) | pedestrian (39) | obstacle (36) | unknown (33) | start_stop_or_stationary (28) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vjepa2 latent | 68.9 | 67.9 | 68.6 | 69.8 | 64.7 | 72.0 | 68.8 | 57.1 | 50.3 | 58.6 |
| vjepa2 pixel | 56.9 | 64.0 | 55.8 | 54.5 | 53.0 | 60.4 | 59.1 | 47.9 | 49.3 | 37.3 |
| videomae latent | 66.4 | 68.7 | 64.9 | 60.8 | 60.2 | 64.5 | 65.0 | 60.5 | 56.3 | 61.2 |
| videomae pixel | 58.7 | 64.5 | 57.8 | 52.2 | 58.5 | 58.6 | 59.8 | 54.2 | 49.7 | 38.5 |
| anomaly_frequency | 54.2 | 55.8 | 56.9 | 64.2 | 54.6 | 57.0 | 76.6 | 46.6 | 52.1 | 56.2 |
| HOF + GMM | 58.7 | 62.2 | 58.6 | 61.1 | 58.4 | 57.7 | 52.4 | 53.0 | 49.5 | 43.9 |
| future frame, 3 seeds | 58.4 | 58.1 | 58.1 | 57.2 | 57.0 | 55.9 | 58.5 | 58.9 | 46.9 | 50.4 |
| vjepa2 surprise | 67.0 | 66.1 | 67.2 | 67.1 | 62.1 | 71.0 | 64.9 | 65.6 | 64.8 | 66.8 |

## AUC after min-max per clip, for the literature

All frames; 1286 clips have objects and a known category.

| method | all clips | clips with objects |
|---|---:|---:|
| vjepa2 latent | 68.5 | 67.7 |
| vjepa2 latent, max_s1 | 64.9 | 64.2 |
| vjepa2 latent average | 68.7 | 68.2 |
| vjepa2 latent copy | 68.5 | 67.8 |
| vjepa2 latent constant | 51.9 | 50.7 |
| vjepa2 latent untrained | 46.8 | 48.1 |
| vjepa2 pixel | 61.2 | 60.7 |
| vjepa2 pixel, mean_s1 | 67.0 | 66.6 |
| vjepa2 pixel average | 59.1 | 59.2 |
| vjepa2 pixel copy | 58.6 | 58.8 |
| vjepa2 pixel constant | 46.6 | 46.3 |
| vjepa2 pixel untrained | 46.7 | 46.6 |
| videomae latent | 66.7 | 66.0 |
| videomae latent average | 65.0 | 64.8 |
| videomae latent copy | 63.3 | 62.7 |
| videomae latent constant | 58.4 | 58.0 |
| videomae latent untrained | 57.2 | 57.9 |
| videomae pixel | 62.1 | 61.8 |
| videomae pixel average | 58.8 | 58.8 |
| videomae pixel copy | 59.0 | 59.0 |
| videomae pixel constant | 45.7 | 45.5 |
| videomae pixel untrained | 44.7 | 44.5 |
| anomaly_frequency | 76.7 | 77.5 |
| HOF + GMM | 66.7 | 66.7 |
| future frame, 3 seeds | 68.8 | 68.5 |
| vjepa2 surprise | 67.4 | 67.2 |

## Check

The average of the context over V-JEPA 2 is also one of the earlier methods. Difference between the two computations, auc_onset: +0.015 on all frames, +0.046 on the common frames.
