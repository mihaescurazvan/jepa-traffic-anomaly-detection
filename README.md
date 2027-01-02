# JEPA-Based Unsupervised Traffic Anomaly Detection

**Latent versus pixel prediction error in dashcam videos**

[Overview](#overview) · [Contributions](#contributions) · [Results](#main-results) · [Examples](#examples) · [Method](#method) · [Data and evaluation](#data-and-evaluation) · [Repository structure](#repository-structure)

![A van leaves the road: real frames, frames decoded from their V-JEPA 2 features, and the predicted features](results/dota/views_test/non-ego_50th_percentile_vjepa2.png)

*A van overtakes on the right and leaves the road. It is visible in the features of the real frames (third row) but not in the future that V-JEPA 2 predicted (fourth row). The distance between the two is the anomaly score, called surprise. The images of the last three rows come from a small decoder trained only for visualisation.*

## Overview

Traffic accidents are rare and diverse, so it is difficult to collect labelled examples of every type. This project studies **unsupervised** detection: a model learns or represents normal driving, predicts what comes next, and the difference between the prediction and the observed future is the anomaly score.

The prediction can be made in two spaces. A model that predicts **pixels** must also predict details that are inherently unpredictable, such as the texture of the road. A **joint-embedding predictive architecture (JEPA)** predicts a learned representation instead, and may leave such details out.

> **Research question.** With the same encoder, data and training budget, does the prediction error in a latent space detect traffic anomalies better than the prediction error in pixel space, and does either of them improve on methods without neural networks?

## Contributions

1. **The position of a frame in its clip biases the evaluation on DoTA.** The clips are cut around the accident, so a score that never looks at the images reaches a frame-level AUC of 81.0%, above the best unsupervised result we found in the literature (76.6%). We measure this effect and report every method next to such baselines.
2. **An evaluation that controls for it.** The *onset AUC* compares only frames at the same relative position and leaves out the frames after the anomaly, where stopped vehicles reward any score that measures motion.
3. **The surprise of a frozen V-JEPA 2 on dashcam videos,** with controls that separate the contribution of the predictor from that of the representation.
4. **One protocol for all methods.** Hand-crafted features, networks trained on pixels and frozen video models share the splits, the metrics and the number of configurations tried. Every method was evaluated once on the test set, with the methods and comparisons fixed in advance.
5. **Views of what every method expects and where it is wrong,** on clips chosen by a fixed rule, including the predicted features of V-JEPA 2 decoded to images.
6. **Latent and pixel twins.** Two predictors with the same frozen encoder, architecture, data and budget, which differ only in the target and the output layer. They answer the research question for a frozen encoder.

## Main results

DoTA test set, 1,402 clips, each method evaluated once. AUC in %, with 95% bootstrap intervals over clips for the onset AUC, our main criterion.

| Method | Space of the error | Onset AUC | Frame-level AUC |
|---|---|---:|---:|
| Anomaly frequency at frame *t* | none, ignores the images | 57.2 [55.0, 59.2] | 76.7 |
| Distance to the middle of the clip | none, ignores the images | 53.8 [53.4, 54.3] | **81.0** |
| HOF + GMM | optical flow, hand-crafted | 58.9 [56.7, 61.0] | 68.7 |
| ConvAE, 3 seeds | pixels, reconstruction | 53.1 [50.6, 55.7] | 58.4 |
| Future frame prediction, 3 seeds | pixels, prediction | 57.4 [55.1, 59.7] | 68.0 |
| VideoMAE, frozen | pixels, prediction | 54.3 [52.0, 56.9] | 61.8 |
| V-JEPA 2, frozen, average of the context | latent, no predictor | 63.7 [61.3, 65.9] | 67.6 |
| **V-JEPA 2, frozen, surprise** | latent, prediction | **65.7 [63.4, 67.8]** | 66.6 |

**What the results show**

- The surprise of V-JEPA 2 has the highest onset AUC. It exceeds the best hand-crafted method by 6.8 points [4.3, 9.3], future frame prediction by 8.4 [5.6, 10.9] and the best score without images by 8.5 [5.3, 11.9].
- Most of this value comes from the representation. The predictor adds 2.0 points [0.6, 3.5] to the distance from the average of the observed features.
- The advantage is limited to accidents that involve the recording vehicle (76.0%). On the others, V-JEPA 2 reaches 56.1%, and no method exceeds the frequency baseline (59.2%).

**What they do not show**

- *State of the art.* With the per-clip normalisation used in the literature, V-JEPA 2 reaches 67.4%, below the published 76.6% of MAMTCF. Under the standard frame-level AUC it also remains below HOF + GMM.
- *That latent prediction is better than pixel prediction.* V-JEPA 2 and VideoMAE also differ in training data, objective and input. The twins below separate the target from these differences.

### Latent against pixel target

Each pair of twins shares the frozen encoder, the input, the predictor, the data and the budget. The list of models and the rules were fixed before this second evaluation on the test set, which covers only the twins and their controls. Onset AUC, mean of 3 seeds, paired 95% intervals over clips.

| Frozen encoder | Latent target | Pixel target | Latent minus pixel |
|---|---:|---:|---:|
| V-JEPA 2 | 66.7 [64.5, 69.0] | 56.7 [54.4, 59.0] | **+10.0 [7.7, 12.3]** |
| VideoMAE | 64.5 [62.3, 66.5] | 58.4 [56.1, 60.6] | +6.1 [3.8, 8.4] |

- Over a frozen encoder, the latent target detects the anomalies better than the pixel target, with both encoders.
- Much of the difference is present without a predictor: for the average of the context it is already 8.4 points [6.0, 10.6] over V-JEPA 2 and 4.9 [2.8, 7.2] over VideoMAE.
- The prediction adds to the average of the context for three of the four twins; for the pixel twin over V-JEPA 2 the gain is not established (+1.4 [-0.4, 3.2]).
- The latent twin is not shown to be better than the surprise of the original V-JEPA 2 (+1.0 [-0.3, 2.3]), and it stays below the state of the art under the per-clip normalisation (68.5%).
- On accidents that do not involve the recording vehicle, the difference over V-JEPA 2 is not established (+3.2 [-0.6, 7.2]).

All comparisons: [`final_twins_test.md`](results/dota/final_twins_test.md).

### Detection at a fixed threshold

The AUC measures how well a score ranks the frames, without choosing a threshold. To detect anomalies, a frame raises an **alarm** when its score exceeds a threshold. The threshold is the value exceeded by 10% of the frames before the anomaly on the development set, and it is applied unchanged to the test set. It needs no anomalous examples. The scores are not calibrated probabilities: that would require labelled anomalies, and an increasing transformation would not change the decisions.

| Method | Recall | Precision | False alarms | Median delay |
|---|---:|---:|---:|---:|
| Anomaly frequency at frame *t*, ignores the images | 10.4 [10.0, 10.8] | 64.5 [62.1, 66.9] | 8.2 [7.6, 8.7] | 1.2 s |
| Distance to the middle of the clip, ignores the images | 15.9 [15.4, 16.4] | 70.6 [68.3, 72.9] | 10.2 [9.4, 11.1] | 0.8 s |
| HOF + GMM | 27.9 [26.2, 29.8] | 75.8 [73.6, 77.7] | 11.0 [9.3, 12.8] | 0.4 s |
| ConvAE, 3 seeds | 16.9 [15.4, 18.5] | 64.0 [60.5, 67.1] | 10.3 [8.5, 12.5] | 0.4 s |
| Future frame prediction, 3 seeds | 27.1 [25.3, 28.9] | 73.4 [71.0, 75.4] | 13.8 [11.7, 15.9] | 0.4 s |
| VideoMAE, frozen | 20.0 [18.3, 21.6] | 62.4 [59.6, 65.2] | 9.5 [7.6, 11.2] | 0.8 s |
| V-JEPA 2, frozen, average of the context | 44.7 [42.5, 46.8] | 58.8 [57.0, 60.7] | 15.0 [12.6, 17.7] | 0.5 s |
| **V-JEPA 2, frozen, surprise** | 41.6 [39.6, 43.5] | 57.0 [55.3, 58.7] | 11.9 [10.2, 13.8] | 0.5 s |

*Test set, in %, on the common frames: from frame 30 on, where every method has a score of its own. Earlier frames would use a score completed from a later frame. Recall: share of the anomalous frames with an alarm. Precision: share of the alarms inside the labelled anomaly. False alarms: share of the frames before the anomaly with an alarm. Delay: from the start of the anomaly, or from frame 30 if it starts earlier, to the first alarm inside it, only for clips with such an alarm.*

- V-JEPA 2 finds more anomalous frames than the hand-crafted method, the networks trained on pixels and the scores without images. Its precision is lower than that of the hand-crafted method and the pixel-based networks, partly because the score stays high after the accident.
- The average of the context finds slightly more anomalous frames than the surprise, but with more false alarms, so these values do not show a gain from the predictor.
- These metrics do not control for the position in the clip. The onset AUC remains the main criterion.
- About one alarm in ten normal frames is too many for practical use; the threshold serves the comparison between methods.

All methods, metrics and comparisons: [`final_test_all.md`](results/dota/final_test_all.md). Configurations and weights: [`final_methods.md`](results/dota/final_methods.md).

## Examples

Each animation shows the clip with its label, the scores of five methods over time, and below them what each method produced and where its error is above the usual level. The shaded interval is the labelled anomaly, the dashed line is the alarm threshold from the development set, the same rule as in the table above, and red marks an alarm. The curves of the methods with three seeds are the mean of their standardised scores.

**Detection.** A white car cuts in, and the surprise rises during the anomaly.

![Detection of a car that cuts in](results/dota/views_test/ego_90th_percentile.gif)

**Detection with an early alarm.** The van of the first figure. The V-JEPA 2 alarm starts 1.2 seconds before the label, just after a dark object passes in front of the camera, so its first part counts as a false alarm.

![A van leaves the road](results/dota/views_test/non-ego_50th_percentile.gif)

**False alarms.** With snow and a moving wiper, V-JEPA 2 is above the threshold long before the accident.

![False alarms caused by snow and a wiper](results/dota/views_test/most_false_alarms.gif)

**Late alarm** (development set). A car rolls over in the distance. The surprise stays below the threshold for 1.5 seconds and exceeds it only briefly, just before the end of the anomaly.

![A distant accident with a late alarm](results/dota/views/non-ego_10th_percentile.gif)

The clips follow a fixed rule based on the clip AUC of V-JEPA 2 (see the [implementation notes](docs/code_guide.md#what-the-methods-see)); from these, only clips suitable for publication are shown.

## Method

```mermaid
flowchart LR
    A[Observed frames] --> B[Encoder]
    B --> C[Predictor]
    C --> D[Predicted future]
    E[Real future frames] --> F[Target: features or pixels]
    D --> G((Difference))
    F --> G
    G --> H[Anomaly score]
```

The score of a frame is **causal**: it uses only frames up to that moment. For V-JEPA 2, the future frames are removed before the attention layers, so no information about them reaches the context.

| Group | Methods |
|---|---|
| Without images | random, frame index, middle of the clip, anomaly frequency at frame *t* |
| Hand-crafted, no training | colour histogram change, prediction by optical flow, Bayesian surprise |
| Hand-crafted, model of normal driving | HOF with GMM; HOG, HOF and MBH with nearest neighbours; sparse combinations |
| Trained on pixels | ConvAE, future frame prediction |
| Frozen video models | V-JEPA 2 and VideoMAE: prediction error, controls, nearest neighbours |
| Twins on a frozen encoder | latent predictor and its pixel counterpart |

The hand-crafted methods need only frames and also run on other videos; results on UCSD Ped1 and Ped2, with a fixed and with a simulated moving camera, are in [`results/any_video/`](results/any_video).

## Data and evaluation

[DoTA](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) contains 4,677 dashcam clips at 10 fps.

| Split | Clips | Frames | Normal frames before the anomaly |
|---|---:|---:|---:|
| train | 3,275 | 334,903 | 126,029 |
| val, used as test | 1,402 | 142,747 | 51,953 |

- All choices are made on a development set of 327 clips, held out from the training split by source video.
- Training uses only the frames before the anomaly. The cut uses the temporal annotation, as in the DoTA protocol.

![Share of anomalous frames by position in the clip](results/dota/position_effect.png)

*Share of anomalous frames by relative position and by frame number. This is why the position alone gives a high AUC.*

| Metric | Definition |
|---|---|
| `auc` | all frames together, without normalisation; the standard metric |
| `auc_minmax` | scores normalised per clip, for comparison with published results |
| `auc_clip` | mean of the AUC of each clip |
| `auc_position` | AUC between frames at the same relative position in the clip |
| `auc_onset` | the same, without the frames after the anomaly; the main criterion |
| `ap`, `recall`, `precision`, `delay`, `detected` | average precision, and alarms at a threshold with 10% false alarms on the development set |

Every method writes one score per frame, and only `evaluate.py` computes metrics from these files.

## Repository structure

| Path | Content |
|---|---|
| `tad/` | data index, metrics, position baselines, models, score files |
| `configs/` | one file per experiment; the final methods are fixed in `final_*.yaml` |
| `classic_scores.py`, `normality_scores.py`, `literature_scores.py` | hand-crafted methods |
| `train.py`, `train_prediction.py`, `train_twins.py` | training of ConvAE, future frame prediction and the twins |
| `future_checks.py`, `frozen_scores.py` | checks and scores of the frozen video models |
| `choose.py`, `evaluate.py` | choices on the development set; tables with intervals |
| `final_scores.py`, `final_table.py` | the single run on the test set and its tables |
| `score_profile.py`, `views_figure.py`, `*_figure.py` | analyses and figures |
| `results/` | tables and figures of the reported experiments |
| `docs/`, `tests/` | [implementation notes](docs/code_guide.md) with the hyperparameters and the differences from the original papers; unit tests |
