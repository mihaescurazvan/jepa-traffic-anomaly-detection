# Frozen models on the development split

327 clips, 95% intervals from a bootstrap over clips (n = 1000). The configurations were chosen on all frames of the same clips, by auc_onset, so their values are optimistic. The threshold to pass is the anomaly_frequency baseline, which does not look at the image. Seeds: mean of the metrics.

| model | method | chosen configuration |
|---|---|---|
| vjepa2 | surprise | `vjepa2_step2_surprise_tmean_mean_s1` |
| vjepa2 | knn | `vjepa2_step1_knn_k1_mean_s1` |
| videomae | surprise | `videomae_step1_surprise_tmean_top3_s1` |
| videomae | knn | `videomae_step1_knn_k1_mean_s1` |

## Main results

### All frames, those without a score completed with the first valid score of the clip

33454 frames, 31.7% anomalous; 12194 frames before the anomaly, from 326 clips.

| method | auc | auc_minmax | auc_clip | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|
| random | 50.5 [49.8, 51.1] | 50.5 [49.8, 51.1] | 50.3 [49.6, 51.0] | 50.6 [49.7, 51.4] | 50.2 [49.1, 51.2] |
| frame_index | 56.3 [53.5, 59.0] | 55.8 [53.9, 58.0] | 56.1 [53.9, 58.3] | 47.3 [43.5, 51.1] | 52.2 [46.4, 58.7] |
| anomaly_frequency | 76.4 [74.1, 78.6] | 76.5 [74.1, 78.7] | 80.2 [77.9, 82.4] | 54.3 [49.6, 59.1] | 56.0 [51.2, 60.6] |
| middle | 80.2 [78.1, 82.2] | 80.2 [78.1, 82.2] | 83.1 [80.9, 85.2] | 53.1 [52.4, 53.8] | 53.3 [52.4, 54.2] |
| HOF + GMM | 70.2 [68.0, 72.3] | 70.2 [68.1, 72.2] | 75.6 [73.5, 77.4] | 67.8 [65.0, 70.5] | 61.2 [56.8, 65.7] |
| ConvAE, 3 seeds | 59.3 [57.0, 61.7] | 69.0 [66.6, 71.3] | 73.3 [70.7, 75.4] | 58.2 [55.3, 61.2] | 58.9 [53.5, 64.3] |
| future frame, 3 seeds | 69.0 [66.7, 71.3] | 69.6 [67.2, 72.0] | 75.2 [72.9, 77.2] | 67.6 [64.7, 70.6] | 61.1 [56.4, 65.8] |
| vjepa2 surprise | 66.5 [63.8, 69.2] | 68.1 [65.8, 70.4] | 69.7 [67.3, 72.1] | 63.6 [60.2, 66.8] | 69.0 [64.3, 73.7] |
| vjepa2 copy | 67.2 [64.4, 69.9] | 69.7 [67.4, 72.1] | 71.3 [68.9, 73.5] | 63.5 [59.8, 66.8] | 67.3 [62.5, 72.0] |
| vjepa2 average | 68.6 [65.9, 71.1] | 69.8 [67.4, 72.1] | 72.0 [69.5, 74.2] | 65.4 [61.9, 68.4] | 68.4 [63.6, 73.0] |
| vjepa2 untrained | 46.4 [44.1, 48.8] | 46.6 [44.2, 48.9] | 45.9 [43.5, 48.2] | 47.3 [44.2, 50.4] | 41.1 [36.5, 46.1] |
| vjepa2 kNN | 52.0 [49.5, 54.4] | 51.2 [48.8, 53.5] | 50.9 [48.4, 53.3] | 50.2 [46.9, 53.5] | 58.8 [53.7, 63.3] |
| videomae surprise | 63.0 [60.2, 65.4] | 67.2 [64.7, 69.5] | 68.2 [65.8, 70.4] | 61.2 [57.8, 64.3] | 57.9 [52.9, 62.5] |
| videomae copy | 65.6 [63.2, 67.7] | 66.4 [64.2, 68.4] | 70.1 [67.6, 72.3] | 64.0 [60.8, 67.1] | 54.1 [49.2, 58.9] |
| videomae average | 66.8 [64.5, 68.9] | 66.4 [64.3, 68.4] | 70.0 [67.6, 72.3] | 65.2 [62.3, 68.2] | 56.4 [51.7, 60.9] |
| videomae untrained | 45.5 [43.0, 48.1] | 44.0 [41.6, 46.3] | 42.4 [39.9, 44.9] | 46.4 [43.0, 49.8] | 47.0 [42.0, 52.0] |
| videomae kNN | 49.0 [46.4, 51.5] | 48.1 [45.7, 50.6] | 47.7 [44.8, 50.4] | 47.7 [44.4, 51.0] | 51.4 [46.5, 55.9] |

### Common frames: from frame 30 on, where every method has its own score

23644 frames, 40.7% anomalous; 3389 frames before the anomaly, from 207 clips.

| method | auc | auc_minmax | auc_clip | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|
| random | 50.9 [50.1, 51.6] | 50.9 [50.1, 51.6] | 50.9 [50.0, 51.8] | 50.9 [50.0, 51.8] | 50.8 [49.5, 52.0] |
| frame_index | 33.2 [29.8, 36.5] | 30.8 [28.1, 33.6] | 24.4 [21.3, 27.5] | 45.0 [40.4, 49.7] | 47.4 [40.8, 54.7] |
| anomaly_frequency | 68.9 [65.3, 72.3] | 69.8 [66.5, 72.7] | 71.2 [68.0, 74.6] | 53.8 [48.8, 58.9] | 54.4 [50.0, 58.9] |
| middle | 74.9 [72.2, 77.4] | 75.0 [72.3, 77.6] | 80.1 [77.2, 82.7] | 52.7 [51.9, 53.4] | 51.9 [50.8, 53.1] |
| HOF + GMM | 73.9 [71.3, 76.4] | 74.0 [71.7, 76.3] | 79.2 [77.0, 81.2] | 70.0 [66.7, 73.0] | 62.8 [57.7, 67.6] |
| ConvAE, 3 seeds | 60.0 [57.3, 62.9] | 72.5 [70.0, 75.0] | 78.0 [75.3, 80.1] | 57.7 [54.5, 61.4] | 58.2 [51.9, 64.7] |
| future frame, 3 seeds | 73.9 [71.1, 76.7] | 74.0 [71.3, 76.6] | 80.5 [78.0, 82.6] | 69.7 [66.4, 73.1] | 62.5 [57.5, 67.4] |
| vjepa2 surprise | 65.3 [62.5, 68.1] | 66.2 [63.6, 68.7] | 67.3 [64.6, 70.0] | 62.5 [59.2, 65.9] | 70.0 [65.0, 75.2] |
| vjepa2 copy | 65.9 [62.6, 69.0] | 67.5 [64.9, 70.2] | 68.5 [65.8, 71.2] | 62.4 [58.5, 66.0] | 66.7 [61.4, 72.0] |
| vjepa2 average | 67.6 [64.8, 70.4] | 67.9 [65.3, 70.5] | 69.7 [66.9, 72.4] | 64.8 [61.3, 68.1] | 68.6 [63.2, 74.2] |
| vjepa2 untrained | 52.7 [49.9, 55.5] | 57.1 [54.1, 59.7] | 58.5 [55.3, 61.4] | 49.2 [45.7, 52.7] | 42.7 [36.8, 48.5] |
| vjepa2 kNN | 42.8 [39.6, 45.7] | 36.4 [33.3, 39.5] | 33.4 [30.3, 36.5] | 47.9 [44.0, 51.7] | 57.7 [51.5, 63.9] |
| videomae surprise | 64.6 [61.5, 67.5] | 68.7 [66.3, 71.2] | 70.3 [67.8, 72.8] | 62.7 [59.0, 66.2] | 60.1 [54.2, 65.1] |
| videomae copy | 71.4 [68.4, 74.1] | 72.1 [69.6, 74.5] | 75.5 [72.9, 77.8] | 67.1 [63.6, 70.4] | 56.5 [50.7, 62.1] |
| videomae average | 71.5 [68.8, 74.2] | 71.5 [69.1, 73.8] | 74.4 [71.9, 76.8] | 68.0 [64.9, 71.1] | 58.6 [53.4, 63.4] |
| videomae untrained | 44.9 [41.9, 47.9] | 43.8 [41.1, 46.5] | 41.4 [38.6, 44.2] | 46.1 [42.3, 49.8] | 46.2 [40.2, 52.1] |
| videomae kNN | 42.1 [38.9, 45.3] | 35.2 [32.3, 38.3] | 33.0 [29.8, 36.5] | 46.4 [42.2, 50.3] | 49.3 [43.6, 55.1] |

## Conclusion on the predictor, by the rule fixed before the run

- **vjepa2: the predictor brings no signal beyond the average of the context.** Surprise minus average, auc_onset: all frames: +0.7 [-1.9, +3.4]; common frames: +1.4 [-1.3, +4.4].
- **videomae: the predictor brings no signal beyond the average of the context.** Surprise minus average, auc_onset: all frames: +1.5 [-2.4, +5.4]; common frames: +1.5 [-2.7, +6.2].

## Paired differences, auc_onset

| difference | all frames | common frames |
|---|---:|---:|
| vjepa2 surprise - vjepa2 copy | +1.8 [-0.5, +4.2] | +3.3 [+0.9, +5.9] |
| vjepa2 surprise - vjepa2 average | +0.7 [-1.9, +3.4] | +1.4 [-1.3, +4.4] |
| vjepa2 surprise - vjepa2 untrained | +28.0 [+20.3, +34.8] | +27.4 [+18.3, +35.8] |
| vjepa2 surprise - vjepa2 kNN | +10.3 [+4.7, +16.4] | +12.3 [+6.2, +18.8] |
| vjepa2 surprise - anomaly_frequency | +13.0 [+6.0, +19.9] | +15.6 [+10.1, +21.6] |
| vjepa2 surprise - HOF + GMM | +7.8 [+2.8, +13.0] | +7.2 [+1.4, +12.6] |
| vjepa2 surprise - ConvAE, 3 seeds | +10.1 [+4.5, +15.6] | +11.8 [+5.3, +17.8] |
| vjepa2 surprise - future frame, 3 seeds | +8.0 [+2.8, +13.2] | +7.5 [+2.2, +12.8] |
| vjepa2 kNN - anomaly_frequency | +2.7 [-3.4, +8.7] | +3.3 [-3.3, +10.0] |
| vjepa2 kNN - HOF + GMM | -2.5 [-9.3, +3.9] | -5.1 [-12.9, +2.2] |
| vjepa2 kNN - ConvAE, 3 seeds | -0.2 [-7.1, +6.4] | -0.4 [-8.4, +7.0] |
| vjepa2 kNN - future frame, 3 seeds | -2.3 [-9.6, +4.4] | -4.8 [-12.9, +3.1] |
| videomae surprise - videomae copy | +3.9 [-0.1, +8.0] | +3.6 [-1.5, +8.5] |
| videomae surprise - videomae average | +1.5 [-2.4, +5.4] | +1.5 [-2.7, +6.2] |
| videomae surprise - videomae untrained | +11.0 [+4.0, +17.9] | +13.9 [+6.4, +21.9] |
| videomae surprise - videomae kNN | +6.6 [-0.1, +13.0] | +10.8 [+3.2, +17.5] |
| videomae surprise - anomaly_frequency | +1.9 [-5.0, +8.5] | +5.7 [-1.1, +12.2] |
| videomae surprise - HOF + GMM | -3.3 [-8.1, +1.1] | -2.8 [-8.8, +2.7] |
| videomae surprise - ConvAE, 3 seeds | -1.0 [-6.5, +4.6] | +1.9 [-4.4, +8.2] |
| videomae surprise - future frame, 3 seeds | -3.1 [-8.0, +1.5] | -2.4 [-7.8, +2.8] |
| videomae kNN - anomaly_frequency | -4.6 [-11.1, +2.1] | -5.1 [-12.0, +1.9] |
| videomae kNN - HOF + GMM | -9.9 [-16.1, -3.5] | -13.5 [-20.9, -6.5] |
| videomae kNN - ConvAE, 3 seeds | -7.6 [-14.5, -1.0] | -8.9 [-17.0, -1.0] |
| videomae kNN - future frame, 3 seeds | -9.7 [-16.5, -3.4] | -13.2 [-21.1, -5.7] |
| vjepa2 surprise - videomae surprise | +11.1 [+5.7, +16.6] | +9.9 [+4.2, +15.5] |
| vjepa2 kNN - videomae kNN | +7.4 [+3.8, +11.0] | +8.4 [+4.2, +12.7] |

## Other metrics

They choose nothing. One threshold per method, exceeded by 10% of the development frames before the anomaly in the same set of frames. On the common frames, the delay is counted from the first common frame if the anomaly starts before it.

### All frames, those without a score completed with the first valid score of the clip

| method | ap | recall | precision | false_alarms | delay | detected |
|---|---:|---:|---:|---:|---:|---:|
| random | 32.0 [30.1, 33.9] | 10.5 [9.9, 11.2] | 32.2 [29.6, 34.7] | 10.0 [9.6, 10.5] | 6.0 [5.0, 6.0] | 93.9 [91.1, 96.3] |
| frame_index | 31.5 [28.6, 34.5] | 64.5 [60.9, 68.3] | 37.1 [33.8, 40.3] | 9.6 [7.2, 12.4] | 9.0 [7.0, 11.0] | 86.2 [82.6, 89.9] |
| anomaly_frequency | 55.1 [51.5, 58.6] | 38.0 [35.2, 40.7] | 60.3 [56.2, 64.1] | 9.7 [8.2, 11.3] | 6.0 [5.0, 8.0] | 85.0 [81.0, 88.7] |
| middle | 60.2 [56.2, 64.2] | 42.1 [39.7, 44.4] | 65.0 [60.6, 69.2] | 10.0 [8.4, 11.5] | 4.0 [2.0, 5.0] | 87.8 [84.4, 91.1] |
| HOF + GMM | 53.3 [49.5, 56.8] | 29.3 [25.7, 33.2] | 60.3 [55.6, 65.0] | 10.0 [8.0, 12.4] | 6.0 [5.0, 7.0] | 80.1 [75.8, 84.4] |
| ConvAE, 3 seeds | 42.3 [39.1, 45.6] | 18.8 [15.5, 22.3] | 50.4 [45.2, 56.1] | 10.0 [7.3, 12.9] | 5.3 [4.0, 7.7] | 48.3 [43.2, 53.9] |
| future frame, 3 seeds | 50.5 [46.7, 54.1] | 27.0 [23.6, 30.6] | 60.3 [55.3, 65.2] | 10.0 [7.9, 12.3] | 5.3 [4.0, 6.3] | 73.0 [68.2, 77.8] |
| vjepa2 surprise | 45.8 [42.6, 49.4] | 36.7 [32.9, 40.7] | 49.8 [45.8, 54.0] | 9.9 [7.4, 12.7] | 8.0 [7.0, 9.0] | 70.0 [64.8, 74.9] |
| vjepa2 copy | 47.8 [44.2, 51.8] | 34.4 [30.7, 38.3] | 51.5 [47.0, 56.1] | 10.0 [7.4, 12.9] | 10.0 [8.0, 11.0] | 69.4 [64.5, 74.6] |
| vjepa2 average | 49.4 [45.8, 52.9] | 36.4 [32.2, 40.8] | 52.4 [48.3, 56.4] | 10.0 [7.2, 12.9] | 9.0 [8.0, 11.0] | 65.1 [60.2, 70.0] |
| vjepa2 untrained | 29.4 [27.4, 31.2] | 4.6 [3.5, 6.1] | 25.9 [22.2, 29.8] | 9.9 [8.0, 12.1] | 0.0 [0.0, 0.2] | 11.8 [9.7, 14.5] |
| vjepa2 kNN | 31.6 [29.0, 34.6] | 26.8 [22.6, 31.3] | 31.2 [27.5, 34.7] | 10.0 [6.9, 13.2] | 15.0 [12.0, 18.0] | 47.4 [42.2, 52.6] |
| videomae surprise | 44.3 [40.5, 48.0] | 19.7 [16.5, 23.1] | 50.0 [44.2, 55.9] | 9.9 [7.5, 12.8] | 8.0 [7.0, 11.0] | 48.0 [42.8, 53.5] |
| videomae copy | 44.9 [41.5, 48.5] | 17.3 [14.6, 20.4] | 51.2 [45.4, 57.5] | 10.0 [7.6, 12.5] | 9.0 [6.0, 11.0] | 51.1 [45.9, 56.6] |
| videomae average | 46.3 [42.9, 49.6] | 19.3 [17.0, 21.7] | 51.4 [46.5, 56.3] | 9.9 [7.8, 12.3] | 9.0 [7.0, 10.0] | 60.6 [55.4, 65.7] |
| videomae untrained | 29.3 [27.1, 32.0] | 7.6 [5.3, 10.1] | 26.9 [21.6, 32.8] | 10.0 [7.3, 12.7] | 1.5 [0.0, 6.8] | 17.3 [14.0, 20.7] |
| videomae kNN | 32.1 [29.2, 35.4] | 19.9 [15.8, 23.8] | 29.6 [25.2, 34.3] | 10.0 [6.8, 13.5] | 10.5 [8.0, 14.0] | 32.4 [26.9, 37.6] |

### Common frames: from frame 30 on, where every method has its own score

| method | ap | recall | precision | false_alarms | delay | detected |
|---|---:|---:|---:|---:|---:|---:|
| random | 41.2 [38.6, 43.8] | 10.9 [10.2, 11.5] | 41.2 [38.0, 44.2] | 10.0 [9.1, 11.0] | 5.0 [4.0, 6.0] | 90.2 [86.9, 93.3] |
| frame_index | 30.7 [27.7, 33.9] | 31.0 [26.9, 35.2] | 25.9 [21.9, 30.1] | 9.6 [4.8, 15.3] | 22.0 [19.0, 25.5] | 43.1 [37.6, 48.6] |
| anomaly_frequency | 56.7 [52.9, 60.2] | 10.5 [9.6, 11.3] | 62.8 [57.5, 67.6] | 8.1 [7.0, 9.2] | 13.0 [11.0, 14.0] | 67.3 [62.1, 72.2] |
| middle | 62.2 [58.1, 66.3] | 16.1 [15.1, 17.1] | 68.3 [63.2, 73.2] | 10.0 [8.2, 11.7] | 8.0 [7.0, 9.5] | 78.0 [73.4, 82.3] |
| HOF + GMM | 64.2 [59.6, 68.4] | 27.8 [24.1, 31.6] | 71.3 [65.5, 76.8] | 10.0 [6.8, 13.6] | 5.0 [4.0, 7.0] | 74.9 [70.3, 79.5] |
| ConvAE, 3 seeds | 52.6 [48.6, 56.7] | 20.0 [16.7, 23.8] | 61.8 [55.0, 68.6] | 10.0 [5.9, 14.8] | 3.3 [1.7, 5.0] | 48.4 [43.1, 54.1] |
| future frame, 3 seeds | 63.3 [58.5, 68.0] | 28.8 [25.2, 32.6] | 72.6 [66.6, 78.3] | 10.0 [7.0, 13.2] | 4.0 [2.0, 5.0] | 72.5 [67.8, 77.4] |
| vjepa2 surprise | 52.1 [48.6, 55.8] | 40.7 [36.5, 44.9] | 53.8 [49.7, 58.0] | 10.0 [6.7, 13.5] | 6.0 [5.0, 7.0] | 74.3 [69.7, 78.9] |
| vjepa2 copy | 54.2 [50.1, 58.4] | 41.8 [37.6, 46.0] | 56.5 [52.0, 60.9] | 10.0 [6.8, 13.7] | 6.0 [4.0, 8.0] | 76.8 [72.2, 81.3] |
| vjepa2 average | 56.0 [52.2, 60.0] | 42.8 [38.2, 47.6] | 57.2 [53.0, 61.7] | 10.0 [6.1, 13.9] | 6.0 [5.0, 8.0] | 72.2 [67.6, 77.1] |
| vjepa2 untrained | 43.4 [40.3, 46.7] | 4.8 [3.7, 6.4] | 46.8 [40.3, 52.9] | 10.0 [7.6, 13.0] | 0.0 [0.0, 0.2] | 12.8 [10.5, 15.5] |
| vjepa2 kNN | 35.1 [32.1, 38.2] | 24.8 [20.5, 29.0] | 32.3 [27.9, 36.5] | 10.0 [5.0, 15.4] | 13.0 [11.0, 15.0] | 44.6 [39.4, 50.2] |
| videomae surprise | 54.9 [50.5, 59.1] | 19.9 [16.6, 23.4] | 61.1 [54.5, 67.8] | 10.0 [6.9, 13.8] | 8.0 [5.0, 9.0] | 47.1 [41.9, 52.9] |
| videomae copy | 59.3 [54.6, 64.1] | 19.1 [16.1, 22.4] | 66.7 [59.3, 74.0] | 10.0 [7.0, 13.4] | 7.0 [5.0, 9.0] | 50.8 [45.3, 56.0] |
| videomae average | 58.9 [54.6, 63.1] | 20.8 [18.3, 23.4] | 63.9 [58.6, 69.6] | 10.0 [7.0, 13.1] | 7.0 [6.0, 8.0] | 59.0 [54.1, 64.2] |
| videomae untrained | 37.9 [34.5, 41.6] | 7.7 [5.4, 10.2] | 36.0 [28.4, 44.7] | 10.0 [6.2, 14.1] | 1.4 [0.0, 6.0] | 16.8 [13.5, 20.1] |
| videomae kNN | 36.7 [33.3, 40.4] | 19.1 [14.9, 23.1] | 31.9 [26.4, 37.6] | 10.0 [5.7, 14.5] | 9.0 [5.0, 13.0] | 29.7 [24.5, 34.6] |

## Ego and non-ego

The configurations are those chosen on all clips.

Clips: 202 ego, 125 non-ego. Metric: auc_onset.

| method | ego, all frames | ego, common frames | non_ego, all frames | non_ego, common frames |
|---|---:|---:|---:|---:|
| random | 50.1 [48.8, 51.4] | 50.5 [48.8, 52.2] | 50.2 [48.5, 51.8] | 50.9 [48.9, 52.9] |
| frame_index | 49.2 [40.2, 57.6] | 43.9 [35.5, 53.7] | 55.7 [46.4, 65.4] | 51.9 [41.4, 61.9] |
| anomaly_frequency | 55.6 [49.6, 61.9] | 56.0 [50.1, 61.5] | 56.2 [48.9, 63.5] | 52.8 [46.0, 59.2] |
| middle | 53.1 [52.0, 54.3] | 52.2 [50.7, 53.8] | 53.6 [52.2, 55.0] | 51.5 [49.8, 53.4] |
| HOF + GMM | 63.7 [58.8, 68.3] | 64.7 [58.4, 70.3] | 62.1 [54.6, 69.5] | 65.6 [58.2, 73.2] |
| ConvAE, 3 seeds | 61.8 [55.1, 68.6] | 62.1 [53.7, 70.2] | 55.8 [46.8, 64.3] | 53.8 [44.2, 64.1] |
| future frame, 3 seeds | 63.8 [58.7, 69.2] | 65.6 [59.6, 71.7] | 60.8 [52.9, 69.0] | 62.7 [54.4, 71.5] |
| vjepa2 surprise | 74.5 [68.7, 80.0] | 75.8 [70.6, 81.2] | 63.9 [56.2, 71.5] | 64.7 [56.3, 73.7] |
| vjepa2 copy | 71.7 [65.9, 77.4] | 72.0 [66.2, 78.0] | 62.9 [55.2, 70.6] | 61.6 [51.8, 71.2] |
| vjepa2 average | 74.0 [68.4, 79.4] | 75.1 [69.0, 81.1] | 63.2 [54.6, 71.6] | 63.1 [52.5, 73.3] |
| vjepa2 untrained | 40.3 [33.7, 46.7] | 41.0 [34.1, 48.9] | 42.6 [36.2, 49.7] | 44.4 [36.9, 52.9] |
| vjepa2 kNN | 59.9 [53.3, 65.8] | 60.4 [51.8, 67.9] | 57.1 [49.4, 65.0] | 54.8 [45.2, 64.6] |
| videomae surprise | 57.7 [51.4, 63.6] | 60.2 [53.5, 66.3] | 61.5 [54.2, 68.3] | 63.3 [55.3, 71.4] |
| videomae copy | 53.7 [47.8, 59.2] | 55.0 [47.6, 61.6] | 57.5 [50.4, 64.4] | 61.6 [53.7, 68.3] |
| videomae average | 57.5 [51.9, 63.0] | 58.8 [52.3, 65.2] | 57.5 [50.3, 63.9] | 60.9 [52.6, 68.0] |
| videomae untrained | 46.0 [39.9, 52.2] | 46.0 [38.0, 53.8] | 47.3 [39.1, 55.2] | 45.8 [36.9, 54.7] |
| videomae kNN | 51.2 [45.4, 57.4] | 50.2 [43.2, 57.4] | 50.8 [44.2, 57.8] | 48.9 [40.6, 57.2] |
| vjepa2 surprise - vjepa2 copy | +2.8 [+0.1, +5.3] | +3.8 [+1.0, +6.8] | +1.0 [-3.7, +5.6] | +3.1 [-1.3, +8.4] |
| vjepa2 surprise - vjepa2 average | +0.5 [-2.4, +3.5] | +0.7 [-2.4, +4.3] | +0.7 [-4.1, +5.9] | +1.7 [-3.2, +7.3] |
| vjepa2 surprise - vjepa2 untrained | +34.2 [+24.7, +44.3] | +34.8 [+24.0, +45.5] | +21.2 [+9.6, +32.0] | +20.3 [+7.4, +33.2] |
| vjepa2 surprise - anomaly_frequency | +18.9 [+10.8, +27.1] | +19.8 [+13.6, +26.1] | +7.7 [-2.4, +18.0] | +11.9 [+2.1, +21.5] |
| vjepa2 kNN - anomaly_frequency | +4.2 [-4.6, +12.3] | +4.4 [-4.8, +13.3] | +0.9 [-8.8, +10.7] | +2.0 [-7.9, +11.3] |
| videomae surprise - videomae copy | +4.0 [-1.0, +8.9] | +5.2 [-1.2, +12.0] | +3.9 [-3.3, +11.5] | +1.7 [-7.4, +11.2] |
| videomae surprise - videomae average | +0.2 [-5.1, +5.0] | +1.4 [-4.6, +7.5] | +4.0 [-2.8, +10.8] | +2.4 [-5.8, +10.7] |
| videomae surprise - videomae untrained | +11.7 [+3.4, +19.7] | +14.2 [+5.4, +24.2] | +14.2 [+3.9, +24.2] | +17.5 [+6.3, +27.7] |
| videomae surprise - anomaly_frequency | +2.1 [-6.2, +10.3] | +4.2 [-3.5, +12.0] | +5.3 [-5.0, +16.4] | +10.5 [-1.3, +21.4] |
| videomae kNN - anomaly_frequency | -4.4 [-13.5, +5.1] | -5.8 [-15.2, +4.7] | -5.4 [-15.0, +5.0] | -3.9 [-13.1, +6.3] |

## The 4 configurations of every model

auc_onset without an interval, with the way to obtain the frame score of the chosen configuration. The frames from 30 on have a score in every configuration. No role in the choice.

| configuration | all frames | frames from 30 on |
|---|---:|---:|
| `vjepa2_step1_surprise_tmean_mean_s1` | 65.6 | 67.5 |
| `vjepa2_step1_surprise_tlast_mean_s1` | 64.2 | 65.8 |
| `vjepa2_step2_surprise_tmean_mean_s1` (chosen) | 69.0 | 70.0 |
| `vjepa2_step2_surprise_tlast_mean_s1` | 67.2 | 68.7 |
| `vjepa2_step1_knn_k1_mean_s1` (chosen) | 58.8 | 57.7 |
| `vjepa2_step1_knn_k5_mean_s1` | 58.0 | 57.0 |
| `vjepa2_step2_knn_k1_mean_s1` | 56.5 | 53.7 |
| `vjepa2_step2_knn_k5_mean_s1` | 55.9 | 53.4 |
| `videomae_step1_surprise_tmean_top3_s1` (chosen) | 57.9 | 60.1 |
| `videomae_step1_surprise_tlast_top3_s1` | 59.1 | 62.0 |
| `videomae_step2_surprise_tmean_top3_s1` | 57.4 | 59.9 |
| `videomae_step2_surprise_tlast_top3_s1` | 60.3 | 62.5 |
| `videomae_step1_knn_k1_mean_s1` (chosen) | 51.4 | 49.3 |
| `videomae_step1_knn_k5_mean_s1` | 51.3 | 49.3 |
| `videomae_step2_knn_k1_mean_s1` | 50.4 | 47.1 |
| `videomae_step2_knn_k5_mean_s1` | 50.3 | 47.0 |

## Best of the 24 variants of every control

auc_onset on all frames, without an interval. The conclusion does not use them.

| model | method | best variant | value |
|---|---|---|---:|
| vjepa2 | surprise | step2, tmean, mean, s1 | 69.0 |
| vjepa2 | copy | step2, tlast, mean, s1 | 68.1 |
| vjepa2 | average | step2, tmean, mean, s1 | 68.4 |
| vjepa2 | untrained | step1, tmean, max, s5 | 43.2 |
| videomae | surprise | step2, tlast, max, s5 | 61.1 |
| videomae | copy | step2, tlast, max, s5 | 56.9 |
| videomae | average | step2, tlast, top3, s1 | 61.0 |
| videomae | untrained | step2, tlast, max, s5 | 52.7 |

## Categories, only for information

auc_onset on all frames, without an interval; the groups are small. Categories with fewer than 20 clips are together.

| method | turning (112) | lateral (66) | moving_ahead_or_waiting (49) | oncoming (31) | leave_to_left (22) | leave_to_right (21) | other categories (26) |
|---|---:|---:|---:|---:|---:|---:|---:|
| anomaly_frequency | 53.0 | 57.6 | 59.4 | 61.3 | 58.9 | 41.2 | 53.5 |
| HOF + GMM | 59.1 | 66.2 | 59.0 | 54.7 | 69.8 | 50.4 | 64.7 |
| ConvAE, 3 seeds | 56.9 | 55.2 | 53.6 | 54.6 | 74.0 | 66.7 | 62.1 |
| future frame, 3 seeds | 60.9 | 62.0 | 56.8 | 58.1 | 71.2 | 59.2 | 60.4 |
| vjepa2 surprise | 67.7 | 76.0 | 67.2 | 74.8 | 69.0 | 54.1 | 77.7 |
| vjepa2 average | 69.6 | 76.5 | 71.0 | 60.8 | 65.9 | 60.0 | 68.8 |
| vjepa2 kNN | 53.5 | 65.3 | 64.5 | 53.8 | 55.5 | 65.6 | 56.0 |
| videomae surprise | 59.7 | 55.8 | 56.7 | 50.9 | 58.8 | 71.7 | 41.2 |
| videomae average | 56.0 | 61.4 | 57.6 | 43.8 | 58.5 | 61.4 | 42.1 |
| videomae kNN | 46.9 | 53.8 | 58.4 | 51.9 | 45.2 | 58.5 | 46.9 |
