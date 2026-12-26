DoTA dev: 327 clips, 310 of them with objects and a known category (`minmax_objects`). The main score is causal (mean_s1: error of the last frame of the window that ends at the frame). `noncausal`: mean over all windows with the frame. `official`: separate windows, as in the DoTA code.

| score | step | epoch | error on normal frames | auc | auc_minmax | minmax_objects | auc_position | auc_onset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random |  |  |  | 50.5 | 50.5 | 50.5 | 50.6 | 50.2 |
| frame_index |  |  |  | 56.3 | 55.8 | 55.2 | 47.3 | 52.2 |
| anomaly_frequency |  |  |  | 76.4 | 76.5 | 77.4 | 54.3 | 56.0 |
| middle |  |  |  | 80.2 | 80.2 | 80.8 | 53.1 | 53.3 |
| convae | 2000 | 0.55 | 0.00793 | 58.7 | 66.6 | 66.5 | 57.8 | 57.4 |
| convae, noncausal | 2000 | 0.55 | 0.00793 | 57.2 | 64.5 | 64.3 | 56.5 | 56.8 |
| convae, official | 2000 | 0.55 | 0.00793 | 57.1 | 63.4 | 63.3 | 56.2 | 56.6 |
| convae | 4000 | 1.10 | 0.00706 | 58.5 | 66.8 | 66.8 | 57.5 | 58.5 |
| convae, noncausal | 4000 | 1.10 | 0.00706 | 57.2 | 64.7 | 64.5 | 56.3 | 57.9 |
| convae, official | 4000 | 1.10 | 0.00706 | 57.1 | 63.6 | 63.5 | 56.1 | 57.7 |
| convae | 6000 | 1.65 | 0.00603 | 58.6 | 67.6 | 67.7 | 57.5 | 58.1 |
| convae, noncausal | 6000 | 1.65 | 0.00603 | 57.0 | 65.4 | 65.3 | 56.2 | 57.6 |
| convae, official | 6000 | 1.65 | 0.00603 | 57.0 | 64.5 | 64.4 | 56.1 | 57.5 |
| convae | 8000 | 2.20 | 0.00539 | 59.3 | 68.5 | 68.4 | 58.1 | 58.2 |
| convae, noncausal | 8000 | 2.20 | 0.00539 | 57.6 | 66.1 | 65.8 | 56.8 | 57.5 |
| convae, official | 8000 | 2.20 | 0.00539 | 57.6 | 65.3 | 65.2 | 56.6 | 57.4 |
| convae | 10000 | 2.74 | 0.00516 | 59.2 | 68.7 | 68.6 | 58.0 | 58.0 |
| convae, noncausal | 10000 | 2.74 | 0.00516 | 57.6 | 66.5 | 66.2 | 56.7 | 57.4 |
| convae, official | 10000 | 2.74 | 0.00516 | 57.6 | 65.7 | 65.5 | 56.6 | 57.2 |
| convae | 12000 | 3.29 | 0.00557 | 58.5 | 68.7 | 68.7 | 57.4 | 57.6 |
| convae, noncausal | 12000 | 3.29 | 0.00557 | 57.1 | 65.7 | 65.4 | 56.2 | 57.1 |
| convae, official | 12000 | 3.29 | 0.00557 | 57.2 | 64.7 | 64.5 | 56.1 | 57.0 |
| convae | 14000 | 3.84 | 0.00529 | 59.8 | 69.5 | 69.4 | 58.7 | 59.4 |
| convae, noncausal | 14000 | 3.84 | 0.00529 | 57.9 | 67.0 | 66.8 | 57.1 | 58.1 |
| convae, official | 14000 | 3.84 | 0.00529 | 57.9 | 65.5 | 65.4 | 56.9 | 57.9 |
| convae | 16000 | 4.39 | 0.00450 | 58.9 | 69.2 | 69.2 | 57.8 | 57.9 |
| convae, noncausal | 16000 | 4.39 | 0.00450 | 57.5 | 67.0 | 66.9 | 56.7 | 57.3 |
| convae, official | 16000 | 4.39 | 0.00450 | 57.5 | 66.2 | 66.1 | 56.6 | 57.2 |
| convae | 18000 | 4.94 | 0.00459 | 59.1 | 69.0 | 68.9 | 58.0 | 57.7 |
| convae, noncausal | 18000 | 4.94 | 0.00459 | 57.5 | 67.2 | 66.9 | 56.7 | 57.1 |
| convae, official | 18000 | 4.94 | 0.00459 | 57.5 | 66.5 | 66.3 | 56.5 | 57.0 |
| convae | 20000 | 5.49 | 0.00459 | 58.7 | 69.1 | 69.1 | 57.7 | 58.2 |
| convae, noncausal | 20000 | 5.49 | 0.00459 | 57.5 | 67.4 | 67.2 | 56.7 | 57.4 |
| convae, official | 20000 | 5.49 | 0.00459 | 57.5 | 66.5 | 66.4 | 56.6 | 57.3 |
| convae_t20 | 2000 | 0.81 | 0.01034 | 62.2 | 67.8 | 67.6 | 61.9 | 58.5 |
| convae_t20, noncausal | 2000 | 0.81 | 0.01034 | 60.2 | 66.4 | 66.1 | 60.1 | 57.5 |
| convae_t20, official | 2000 | 0.81 | 0.01034 | 60.2 | 65.8 | 65.6 | 59.1 | 56.6 |
| convae_t20 | 4000 | 1.62 | 0.01243 | 59.2 | 66.7 | 66.7 | 58.4 | 58.7 |
| convae_t20, noncausal | 4000 | 1.62 | 0.01243 | 59.9 | 65.6 | 65.3 | 57.1 | 58.7 |
| convae_t20, official | 4000 | 1.62 | 0.01243 | 56.6 | 59.5 | 59.4 | 55.7 | 57.1 |
| convae_t20 | 6000 | 2.43 | 0.00745 | 60.1 | 67.2 | 67.2 | 59.5 | 58.5 |
| convae_t20, noncausal | 6000 | 2.43 | 0.00745 | 58.4 | 65.3 | 65.2 | 57.8 | 58.0 |
| convae_t20, official | 6000 | 2.43 | 0.00745 | 58.7 | 64.5 | 64.6 | 57.4 | 57.5 |
| convae_t20 | 8000 | 3.23 | 0.00681 | 59.7 | 67.4 | 67.3 | 59.1 | 58.3 |
| convae_t20, noncausal | 8000 | 3.23 | 0.00681 | 58.3 | 65.4 | 65.2 | 58.0 | 58.0 |
| convae_t20, official | 8000 | 3.23 | 0.00681 | 58.5 | 65.2 | 65.1 | 57.6 | 57.6 |
| convae_t20 | 10000 | 4.04 | 0.00641 | 59.8 | 67.8 | 67.8 | 59.0 | 58.4 |
| convae_t20, noncausal | 10000 | 4.04 | 0.00641 | 58.7 | 66.5 | 66.4 | 57.9 | 58.2 |
| convae_t20, official | 10000 | 4.04 | 0.00641 | 58.7 | 65.4 | 65.4 | 57.6 | 57.9 |
| convae_t20 | 12000 | 4.85 | 0.00597 | 59.9 | 68.4 | 68.4 | 59.2 | 59.1 |
| convae_t20, noncausal | 12000 | 4.85 | 0.00597 | 58.7 | 66.8 | 66.6 | 57.9 | 58.3 |
| convae_t20, official | 12000 | 4.85 | 0.00597 | 59.0 | 66.5 | 66.4 | 57.8 | 58.1 |
| convae_t20 | 14000 | 5.66 | 0.00595 | 59.9 | 67.7 | 67.6 | 59.2 | 58.4 |
| convae_t20, noncausal | 14000 | 5.66 | 0.00595 | 58.0 | 65.6 | 65.4 | 57.9 | 58.0 |
| convae_t20, official | 14000 | 5.66 | 0.00595 | 58.6 | 65.5 | 65.4 | 57.7 | 57.8 |
| convae_t20 | 16000 | 6.47 | 0.00536 | 60.3 | 68.9 | 68.9 | 59.5 | 58.7 |
| convae_t20, noncausal | 16000 | 6.47 | 0.00536 | 58.8 | 67.2 | 67.0 | 58.1 | 57.9 |
| convae_t20, official | 16000 | 6.47 | 0.00536 | 59.0 | 67.1 | 66.9 | 57.9 | 57.7 |
| convae_t20 | 18000 | 7.28 | 0.00556 | 60.9 | 69.2 | 69.1 | 60.0 | 59.0 |
| convae_t20, noncausal | 18000 | 7.28 | 0.00556 | 58.8 | 67.2 | 67.0 | 58.2 | 58.1 |
| convae_t20, official | 18000 | 7.28 | 0.00556 | 59.0 | 66.5 | 66.4 | 57.9 | 57.8 |
| convae_t20 | 20000 | 8.08 | 0.00517 | 59.9 | 68.7 | 68.6 | 59.0 | 58.4 |
| convae_t20, noncausal | 20000 | 8.08 | 0.00517 | 58.9 | 67.5 | 67.3 | 58.2 | 57.9 |
| convae_t20, official | 20000 | 8.08 | 0.00517 | 59.0 | 67.1 | 66.9 | 57.9 | 57.7 |
| convae_steps | 2000 | 0.25 | 0.00814 | 59.3 | 66.7 | 66.6 | 58.5 | 57.5 |
| convae_steps, noncausal | 2000 | 0.25 | 0.00814 | 57.7 | 64.7 | 64.6 | 57.1 | 56.9 |
| convae_steps, official | 2000 | 0.25 | 0.00814 | 57.7 | 63.5 | 63.4 | 56.8 | 56.7 |
| convae_steps | 4000 | 0.51 | 0.00747 | 57.4 | 66.7 | 66.7 | 56.6 | 58.2 |
| convae_steps, noncausal | 4000 | 0.51 | 0.00747 | 56.5 | 64.8 | 64.6 | 55.8 | 57.9 |
| convae_steps, official | 4000 | 0.51 | 0.00747 | 56.4 | 63.5 | 63.5 | 55.6 | 57.7 |
| convae_steps | 6000 | 0.76 | 0.00584 | 57.9 | 67.0 | 67.1 | 56.9 | 57.6 |
| convae_steps, noncausal | 6000 | 0.76 | 0.00584 | 56.7 | 64.9 | 64.8 | 55.9 | 57.2 |
| convae_steps, official | 6000 | 0.76 | 0.00584 | 56.7 | 64.4 | 64.3 | 55.8 | 57.0 |
| convae_steps | 8000 | 1.02 | 0.00544 | 57.6 | 67.3 | 67.3 | 56.6 | 57.4 |
| convae_steps, noncausal | 8000 | 1.02 | 0.00544 | 56.5 | 65.4 | 65.3 | 55.7 | 57.0 |
| convae_steps, official | 8000 | 1.02 | 0.00544 | 56.5 | 64.7 | 64.6 | 55.6 | 57.0 |
| convae_steps | 10000 | 1.27 | 0.00522 | 57.7 | 68.1 | 68.2 | 56.7 | 57.5 |
| convae_steps, noncausal | 10000 | 1.27 | 0.00522 | 56.5 | 65.5 | 65.4 | 55.7 | 57.1 |
| convae_steps, official | 10000 | 1.27 | 0.00522 | 56.5 | 65.0 | 65.0 | 55.6 | 56.9 |
| convae_steps | 12000 | 1.52 | 0.00542 | 57.0 | 67.8 | 67.9 | 56.0 | 57.4 |
| convae_steps, noncausal | 12000 | 1.52 | 0.00542 | 56.6 | 66.1 | 65.8 | 55.8 | 57.4 |
| convae_steps, official | 12000 | 1.52 | 0.00542 | 56.5 | 64.5 | 64.5 | 55.6 | 57.1 |
| convae_steps | 14000 | 1.78 | 0.00535 | 58.3 | 68.6 | 68.5 | 57.2 | 57.8 |
| convae_steps, noncausal | 14000 | 1.78 | 0.00535 | 56.5 | 66.1 | 65.9 | 55.8 | 57.2 |
| convae_steps, official | 14000 | 1.78 | 0.00535 | 56.6 | 65.3 | 65.3 | 55.6 | 57.1 |
| convae_steps | 16000 | 2.03 | 0.00463 | 57.2 | 68.5 | 68.6 | 56.3 | 57.0 |
| convae_steps, noncausal | 16000 | 2.03 | 0.00463 | 56.6 | 66.5 | 66.4 | 55.9 | 56.9 |
| convae_steps, official | 16000 | 2.03 | 0.00463 | 56.6 | 66.0 | 66.0 | 55.8 | 56.8 |
| convae_steps | 18000 | 2.29 | 0.00446 | 57.3 | 68.6 | 68.7 | 56.4 | 56.9 |
| convae_steps, noncausal | 18000 | 2.29 | 0.00446 | 56.6 | 66.7 | 66.7 | 55.9 | 56.7 |
| convae_steps, official | 18000 | 2.29 | 0.00446 | 56.6 | 66.5 | 66.4 | 55.8 | 56.6 |
| convae_steps | 20000 | 2.54 | 0.00448 | 57.6 | 68.7 | 68.8 | 56.7 | 57.1 |
| convae_steps, noncausal | 20000 | 2.54 | 0.00448 | 56.6 | 66.7 | 66.7 | 55.9 | 56.8 |
| convae_steps, official | 20000 | 2.54 | 0.00448 | 56.7 | 66.3 | 66.2 | 55.9 | 56.7 |
| convae_adam | 2000 | 0.55 | 0.00821 | 57.4 | 66.3 | 66.4 | 56.4 | 58.4 |
| convae_adam, noncausal | 2000 | 0.55 | 0.00821 | 56.4 | 64.3 | 64.0 | 55.4 | 58.3 |
| convae_adam, official | 2000 | 0.55 | 0.00821 | 56.2 | 63.3 | 63.2 | 55.4 | 58.1 |
| convae_adam | 4000 | 1.10 | 0.00666 | 57.4 | 66.9 | 66.9 | 56.3 | 57.9 |
| convae_adam, noncausal | 4000 | 1.10 | 0.00666 | 56.3 | 64.4 | 64.1 | 55.4 | 57.7 |
| convae_adam, official | 4000 | 1.10 | 0.00666 | 56.2 | 63.5 | 63.3 | 55.3 | 57.5 |
| convae_adam | 6000 | 1.65 | 0.00516 | 58.4 | 68.3 | 68.3 | 57.4 | 57.6 |
| convae_adam, noncausal | 6000 | 1.65 | 0.00516 | 57.2 | 65.8 | 65.6 | 56.4 | 57.2 |
| convae_adam, official | 6000 | 1.65 | 0.00516 | 57.2 | 65.2 | 65.0 | 56.3 | 57.1 |
| convae_adam | 8000 | 2.20 | 0.00483 | 58.5 | 68.7 | 68.7 | 57.4 | 57.6 |
| convae_adam, noncausal | 8000 | 2.20 | 0.00483 | 57.3 | 66.5 | 66.3 | 56.4 | 57.1 |
| convae_adam, official | 8000 | 2.20 | 0.00483 | 57.2 | 65.2 | 65.2 | 56.3 | 56.9 |
| convae_adam | 10000 | 2.74 | 0.00470 | 58.3 | 68.7 | 68.6 | 57.3 | 57.6 |
| convae_adam, noncausal | 10000 | 2.74 | 0.00470 | 57.0 | 66.7 | 66.5 | 56.2 | 57.0 |
| convae_adam, official | 10000 | 2.74 | 0.00470 | 57.0 | 66.1 | 65.9 | 56.0 | 56.9 |
| convae_adam | 12000 | 3.29 | 0.00458 | 57.8 | 68.5 | 68.4 | 56.9 | 57.5 |
| convae_adam, noncausal | 12000 | 3.29 | 0.00458 | 57.3 | 66.8 | 66.6 | 56.4 | 57.3 |
| convae_adam, official | 12000 | 3.29 | 0.00458 | 57.2 | 65.7 | 65.5 | 56.2 | 57.0 |
| convae_adam | 14000 | 3.84 | 0.00424 | 58.4 | 68.9 | 69.0 | 57.4 | 57.4 |
| convae_adam, noncausal | 14000 | 3.84 | 0.00424 | 57.4 | 67.3 | 67.2 | 56.6 | 56.9 |
| convae_adam, official | 14000 | 3.84 | 0.00424 | 57.4 | 66.7 | 66.6 | 56.4 | 56.7 |
| convae_adam | 16000 | 4.39 | 0.00410 | 58.4 | 69.2 | 69.2 | 57.5 | 57.8 |
| convae_adam, noncausal | 16000 | 4.39 | 0.00410 | 57.3 | 67.6 | 67.5 | 56.6 | 57.1 |
| convae_adam, official | 16000 | 4.39 | 0.00410 | 57.3 | 66.6 | 66.5 | 56.4 | 56.9 |
| convae_adam | 18000 | 4.94 | 0.00391 | 58.4 | 69.3 | 69.3 | 57.4 | 57.2 |
| convae_adam, noncausal | 18000 | 4.94 | 0.00391 | 57.4 | 67.9 | 67.8 | 56.6 | 56.8 |
| convae_adam, official | 18000 | 4.94 | 0.00391 | 57.3 | 67.2 | 67.1 | 56.4 | 56.6 |
| convae_adam | 20000 | 5.49 | 0.00412 | 58.2 | 69.5 | 69.6 | 57.2 | 57.9 |
| convae_adam, noncausal | 20000 | 5.49 | 0.00412 | 57.0 | 67.9 | 67.8 | 56.2 | 57.0 |
| convae_adam, official | 20000 | 5.49 | 0.00412 | 56.9 | 67.3 | 67.2 | 56.0 | 56.8 |

Intervals: 95%, paired bootstrap over clips (n = 500).

- convae: step 14000 by `auc_onset` of mean_s1 (59.4); at this step mean_s1 is chosen (59.4; the highest is mean_s5, 59.6). Difference to the anomaly frequency at frame t: +3.4 [-3.3, 10.4]. Last step, 20000: mean_s1 58.2, mean_s1 58.2. Lowest error on normal frames: step 16000, mean_s1 57.9.
- convae_t20: step 12000 by `auc_onset` of mean_s1 (59.1); at this step mean_s1 is chosen (59.1; the highest is mean_s5, 59.2). Difference to the anomaly frequency at frame t: +3.1 [-3.5, 10.3]. Last step, 20000: mean_s1 58.4, mean_s1 58.4. Lowest error on normal frames: step 20000, mean_s1 58.4.
- convae_steps: step 4000 by `auc_onset` of mean_s1 (58.2); at this step mean_s1 is chosen (58.2; the highest is mean_s5, 58.4). Difference to the anomaly frequency at frame t: +2.2 [-4.7, 9.3]. Last step, 20000: mean_s1 57.1, mean_s1 57.1. Lowest error on normal frames: step 18000, mean_s1 56.9.
- convae_adam: step 2000 by `auc_onset` of mean_s1 (58.4); at this step mean_s1 is chosen (58.4; the highest is mean_s5, 58.5). Difference to the anomaly frequency at frame t: +2.4 [-4.4, 9.5]. Last step, 20000: mean_s1 57.9, mean_s1 57.9. Lowest error on normal frames: step 18000, mean_s1 57.2.
