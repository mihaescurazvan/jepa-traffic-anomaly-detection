DoTA dev: 327 clips, 310 of them with objects and a known category (`minmax_objects`). Causal scores: error of frame t, predicted from the frames before it (mean_s1: mean of the frame, no smoothing; `psnr`: the same error as -PSNR, which only changes the AUC after min-max per clip). `copy`: the last frame seen is the prediction, same input.

| score | step | epoch | error on normal frames | auc | auc_minmax | minmax_objects | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random |  |  |  | 50.5 | 50.5 | 50.5 | 50.6 | 50.2 |
| frame_index |  |  |  | 56.3 | 55.8 | 55.2 | 47.3 | 52.2 |
| anomaly_frequency |  |  |  | 76.4 | 76.5 | 77.4 | 54.3 | 56.0 |
| middle |  |  |  | 80.2 | 80.2 | 80.8 | 53.1 | 53.3 |
| convae, final, seed 0 | 14000 |  |  | 59.8 | 69.5 | 69.4 | 58.7 | 59.4 |
| anopred_pilot, copy |  |  | 0.00610 | 65.8 | 66.6 | 66.3 | 66.1 | 57.9 |
| anopred_pilot, copy, psnr |  |  | 0.00610 | 65.8 | 65.7 | 65.4 | 66.1 | 57.9 |
| anopred_pilot | 6000 | 0.24 | 0.00285 | 67.7 | 68.3 | 68.0 | 67.0 | 60.0 |
| anopred_pilot, psnr | 6000 | 0.24 | 0.00285 | 67.7 | 68.6 | 68.3 | 67.0 | 60.0 |
| anopred_pilot | 12000 | 0.47 | 0.00269 | 67.8 | 68.5 | 68.2 | 67.0 | 60.1 |
| anopred_pilot, psnr | 12000 | 0.47 | 0.00269 | 67.8 | 68.9 | 68.5 | 67.0 | 60.1 |

Intervals: 95%, bootstrap over clips, paired between methods (n = 500).

- anopred_pilot: step 12000 by `auc_onset` of mean_s1 (60.1); at this step mean_s1 is chosen (60.1; the highest is top3_s5, 60.8). Differences: frequency +4.1 [-2.3, 11.3]; copy +2.3 [1.1, 3.5]; convae +0.8 [-3.4, 5.5]. Last step, 12000: mean_s1 60.1.

| step | error / copy, training clips | error / copy, development clips | development - training |
|---:|---:|---:|---:|
| 6000 | 0.461 [0.447, 0.475] | 0.459 [0.443, 0.476] | -0.002 [-0.023, 0.020] |
| 12000 | 0.434 [0.419, 0.449] | 0.431 [0.414, 0.449] | -0.003 [-0.026, 0.020] |

Mean error per clip on normal frames, 327 training clips and 324 development clips, divided by the error of the copied frame.
