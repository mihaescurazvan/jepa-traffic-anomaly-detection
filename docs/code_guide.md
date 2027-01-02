# Implementation notes

## Conventions

| Convention | Value |
|---|---|
| Positive frames | `anomaly_start <= t < anomaly_end` |
| Training frames | `t < anomaly_start`, through `normal_windows` |
| Test split | official `val` split |
| Missing scores | `NaN`; never zero, because a constant start of the clip creates a position effect |
| Direction | higher score means more anomalous |

## Modules

| Module | Content | Tests |
|---|---|---|
| `tad/data/dota.py` | clip index, labels, development split, normal windows | `tests/test_dota.py` |
| `tad/eval/metrics.py` | AUC variants, average precision, alarms at a fixed threshold, bootstrap | `tests/test_metrics.py` |
| `tad/eval/position.py` | scores that use only the position in the clip | `tests/test_metrics.py` |
| `tad/scores.py` | format of the score files | `tests/test_metrics.py` |
| `prepare_frames.py` | resized frames, check of the number of images | `tests/test_prepare_frames.py` |
| `tad/data/frames.py` | frames of a clip or of any folder | `tests/test_classic.py` |
| `tad/classic/` | scores without training on a grid of regions | `tests/test_classic.py` |
| `tad/classic/descriptors.py`, `tad/classic/normality.py` | HOG, HOF, MBH; models of normal driving | `tests/test_normality.py` |
| `normality_scores.py`, `choose.py` | scores of the grid, choice on the development set | `tests/test_normality.py` |
| `tad/classic/combinations.py`, `tad/classic/surprise.py` | sparse combinations of 3D gradients; Bayesian surprise | `tests/test_literature.py` |
| `literature_scores.py` | scores of the two methods and their controls | – |
| `classic_scores.py`, `scores_figure.py` | score files, figures over time | – |
| `evaluate.py` | comparison tables | `tests/test_metrics.py` |
| `tad/config.py` | experiment settings with inheritance through `base:` | `tests/test_convae.py` |
| `tad/data/windows.py` | gray frames of all clips in one array; training, sliding and separate windows | `tests/test_convae.py` |
| `tad/models/convae.py`, `tad/reconstruction.py` | convolutional autoencoder; frame scores from the errors of the windows | `tests/test_convae.py` |
| `train.py`, `epochs_table.py`, `epochs_figure.py` | training with an evaluation on the development set at regular steps; table and curves of these steps | `tests/test_convae.py` |
| `seeds_table.py`, `prediction_seeds.py` | results of the final ConvAE and of the final future frame prediction for every seed | `tests/test_final_config.py` |
| `budget_check.py` | error and `auc_onset` of one training with a larger budget | `tests/test_convae.py` |
| `tad/data/color.py` | colour frames of all clips in one array on the device | `tests/test_anopred.py` |
| `tad/models/anopred.py`, `train_prediction.py` | future frame prediction: networks and losses; training with an evaluation on the development set at regular steps | `tests/test_anopred.py` |
| `tad/future.py` | windows, errors and causal frame scores shared by the frozen models that predict the future | `tests/test_vjepa2.py` |
| `tad/models/vjepa2.py`, `tad/models/videomae.py`, `tad/models/frozen.py` | V-JEPA 2 from the official code; VideoMAE with its decoder; choice of the model from the settings | `tests/test_vjepa2.py` |
| `tad/models/vjepa21.py` | V-JEPA 2.1 ViT-L from the official code, only the encoder | `tests/test_vjepa21.py` |
| `future_checks.py` | checks of a frozen model on normal frames, before any AUC | `tests/test_vjepa2.py` |
| `tad/neighbours.py` | features of regions, bank of normal windows, cosine distance to the nearest ones | `tests/test_frozen.py` |
| `frozen_scores.py`, `frozen_table.py` | scores of the frozen models, their controls and nearest neighbours; tables on all and on common frames | `tests/test_frozen.py` |
| `tad/twins.py`, `train_twins.py` | latent and pixel twins on a frozen encoder: predictors, references, scores; training with an evaluation on the development set at regular steps | `tests/test_twins.py` |
| `twins_table.py` | error curves of the twins and their paired differences to the references | |
| `twins_choice.py` | budget rule, choice of the settings of the twins on the development split, paired differences of `auc_onset`; with `--step`, the step between frames is given | `tests/test_twins_choice.py` |
| `vjepa21_table.py` | V-JEPA 2.1 against V-JEPA 2 without a trained network, with the configurations of V-JEPA 2 | `tests/test_vjepa21_table.py` |
| `twins_seeds.py` | the chosen twins with three seeds on the development split; error on the rebuilt context pixels | `tests/test_twins_seeds.py` |
| `twins_motion.py` | whether the predictions follow the change of the scene: size and direction of the predicted change (diagnostic) | `tests/test_twins_motion.py` |
| `twins_order.py` | whether the score needs the order of the context frames, which is changed before the encoder (diagnostic) | `tests/test_twins_order.py` |
| `tad/models/lewm.py`, `tad/scratch.py` | world model without actions, trained from scratch, with a latent or a pixel target; loss, batches and errors | `tests/test_scratch.py` |
| `tad/collapse.py` | tests of collapse on normal frames: energy, rank, variation between places, motion probes, verdict | `tests/test_scratch.py` |
| `train_scratch.py` | training of one of these twins; saves weights, region errors and the tests of collapse at regular steps, no AUC | `tests/test_scratch.py` |
| `scratch_checks.py`, `scratch_choice.py` | table of the tests and comparison of two training lengths; choice on the development split among the trainings that pass | `tests/test_scratch.py` |
| `final_scores.py` | scores of all final methods with fixed weights; the single run on the test split | `tests/test_final_scores.py` |
| `final_table.py` | tables of all final methods, main comparisons and their verdict | `tests/test_final_table.py` |
| `final_twins.py` | scores of the twins and of their controls with fixed weights; their single run on the test split | `tests/test_final_twins.py` |
| `final_twins_table.py` | tables of the twins next to the earlier methods; conclusions by the rules fixed before the test run | `tests/test_final_twins.py` |
| `paper_tables.py` | LaTeX tables of the paper, only from the files in `results/`; published values with their page | – |
| `views_figure.py`, `train_decoder.py`, `tad/models/decoder.py` | what every final method expected and where it was wrong, as .gif and .png; decoder from V-JEPA 2 features to pixels, only for these figures | `tests/test_views.py` |
| `clips_figure.py` | saved scores over time on three test clips, chosen by a fixed rule | `tests/test_profile.py` |
| `course_table.py` | nearest neighbours on reduced pixels, HOG + HOF + MBH and V-JEPA 2 tokens | `tests/test_normality.py` |
| `score_profile.py`, `profile_figure.py` | mean scores around the start and the end of the anomaly, parts of the standard AUC, null test; figures | `tests/test_profile.py` |
| `prediction_table.py`, `prediction_curves.py`, `prediction_figure.py` | table and curves of the evaluated steps; real frame, predicted frame and error | – |

## Data

- The Google Drive links of the official DoTA repository returned 404 on 26.12.2026, so the frames come from an unofficial [Kaggle copy](https://www.kaggle.com/datasets/uom200399g/dota-dataset). Its annotation files are identical to the official ones (same CRC-32 for all 4,677 files).
- The frames are stored whole at 455x256. 79 training clips have additional images at the end (`results/dota/frame_count.md`); only the first `num_frames` are used.
- `gXezhrOijmQ_004598` is excluded from training: its anomaly interval ends after the last frame.
- The paths of the annotations and of the frames are set in `configs/paths.yaml`.

## Evaluation

`WeightedAUC` sorts the frames once and then evaluates the AUC for any clip weights in linear time. A bootstrap sample only changes how many times each clip is counted, so 1,000 samples of the four metrics take a few seconds. All methods are evaluated on the same samples, which makes the differences between methods paired. `--resample source` draws whole source videos instead of clips, since clips of the same video are not independent.

The stratified AUC computes one AUC for each of the 20 intervals of relative position and averages them with the number of positive–negative pairs as weight.

Average precision and the metrics of the alarms are reported for all methods next to the position baselines, but choose nothing; the criterion stays `auc_onset`.

- `ap` uses all frames, without normalisation. Its chance level is the share of anomalous frames (31.7% on the development set), not 50.
- The alarm threshold of a method is the 90th percentile of its scores on the frames before the anomaly, always on the development split. `--split test` therefore needs `--dev-scores`, in the order of `--scores`, and `false_alarms` shows the real rate on the test split.
- The threshold is kept fixed in the bootstrap, so the intervals do not contain its own uncertainty.
- The threshold uses only the frames before the anomaly, so a score that grows with time gets a high `recall` without looking at the image: `frame_index` has 64.5 on the development set. `detected` is 93.9 for random scores, because a few alarms are enough. Both are read only next to the position baselines.
- `results/dota/final_dev.md` holds all metrics of the final methods on the development set.
- `name=file,file,...` in `--scores` gives one method with several seeds: every seed has its own threshold, and the table shows the mean of the metric.

## Hand-crafted scores without training

`classic_scores.py` writes one file per signal. The signals are computed on gray or HSV frames, on a 4x4 grid, and aggregated by the mean or the maximum of the regions.

| Signal | Definition | First frame with a score |
|---|---|---:|
| `frame_diff` | mean absolute difference between t-1 and t | 1 |
| `color_*` | distance between the HSV histograms of t-1 and t; `_dev` subtracts the mean of the previous 5 changes | 1; 6 |
| `flow`, `flow_p95` | Farneback flow from t-1 to t: mean and 95th percentile of the magnitude in a region | 1 |
| `global_motion` | mean displacement given by the homography from t-1 to t | 1 |
| `residual`, `residual_p95` | flow recomputed after t is aligned with t-1 by the homography | 1 |
| `flow_prediction` | frame t-1 moved along its own motion since t-2, compared with t | 2 |

A frame without a reliable homography has no score (`NaN`). `inliers` is a diagnostic of the homography, not an anomaly score. If static parts of the image, such as the dashboard, hold most of the tracked corners, the homography can wrongly report a still camera.

## Models of normal driving

`normality_scores.py` computes the descriptors of the frames, fits the models on normal frames of the training clips and writes one score file per configuration. The descriptors are cached in `runs/descriptors/`, and finished configurations are skipped.

| Fixed choice | Value | Source |
|---|---|---|
| Regions | 4x8 regions of 2x2 cells (cells of about 28x32 px) | blocks: Dalal and Triggs 2005, Wang and Snoussi 2015; cell size: ours |
| Orientations | 9; unsigned for HOG and MBH, signed for HOF | Dalal and Triggs 2005; Wang and Snoussi 2015; sign of MBH: ours |
| Votes | magnitude, interpolated between orientations; mean per pixel of the cell | Dalal and Triggs 2005; no interpolation between cells: ours |
| Training data | 10 random normal frames per clip, 100,000 regions per model (20,000 for the SVM) | ours |

| Searched value | Options | Source |
|---|---|---|
| Block normalisation | none; L2-Hys with clipping at 0.2 | Wang and Snoussi 2015; Dalal and Triggs 2005 |
| Mahalanobis | diagonal; full covariance with shrinkage | ours; Rashidi 2026 |
| PCA | 10%; 50% of the components | Lu et al. 2013; Wang et al. 2015 |
| kNN | k = 1; k = 5 | Reiss and Hoshen 2025; Rashidi 2026 |
| GMM, diagonal | 5; 64 components | Reiss and Hoshen 2025; Wang et al. 2015 |
| One-class SVM, Gaussian kernel | nu = 0.1; nu = 0.01 | kernel: Wang and Snoussi 2015; nu and width: ours |
| Regions to frame | mean; maximum; mean of the 3 highest | ours; 3 of 32 is close to the mean anomalous area of DoTA (11.12%) |
| Smoothing | none; mean of the last 5 frames | ours |

Every descriptor and model has the same budget: 4 trained configurations and 6 ways to obtain the frame score. `choose.py` takes the highest `auc_onset` on the development set. If the paired 95% interval of the difference to a simpler configuration contains zero, the simpler one is chosen.

## Methods from the literature

`literature_scores.py` runs two methods adapted from surveillance and gaze prediction. Both are searched with 4 configurations and 6 ways to obtain the frame score, like the other models: `raw` or `aligned` (camera motion compensated by the homography), and one parameter of the method. The features are cached in `runs/literature/` (about 7 GB).

### Sparse combinations (Lu, Shi and Jia, 2013)

Kept: cubes of 10x10 pixels in 5 frames at three scales, 1,500 gradient values reduced to 100 by PCA, subspaces of dimension 10 learned greedily, limit 0.04, scale weights 4, 2, 1.

| Changed | Paper | Here | Reason |
|---|---|---|---|
| Location | one model per cell | one model per scale; `--per-cell` as ablation | the camera moves, so a cell does not always see the same place |
| Camera motion | none, fixed camera | `aligned`: the 4 older frames are warped to the last one | the temporal gradient would describe the camera |
| Scales | 20x20, 30x40, 120x160 | 20x40, 40x70, 90x160 | 16:9 frames of 256 px |
| Norm of a cube | mean 0, variance 1 | norm 1 after PCA | the limit 0.04 is only meaningful for vectors of norm 1; Ionescu et al. (2017) give the L2 norm for the same features |
| Static cubes | not mentioned | removed: less than 1 gray level of change per frame, score 0 | Ionescu et al. (2017) report this step for the same method; the threshold is ours |
| Update of a subspace | gradient steps of 1e-4 | eigenvectors, the exact solution | same objective, no step size |
| Stop | all training cubes covered | 99% covered, 200 subspaces, or no subspace that covers 10 clips | one noisy cube must not define normal driving |
| Limit | 0.04 | 0.04 and 0.2 | 0.04 covers only about 1% of the normal cubes of DoTA, 0.2 about 22% |
| Score | number of cubes above a threshold | smallest projection error; 1 for motion in a cell where nothing moves in training | continuous score, no threshold to choose |

`--scales paper --per-cell` uses the frame sizes and the separate models of the paper, `--features temporal` the 500 values per cube mentioned by Ionescu et al. The published result on UCSD Ped1 is not reproduced (`results/any_video/published.md`).

### Bayesian surprise (Itti and Baldi, 2005)

Kept: surprise is the KL divergence from the prior to the posterior belief, computed online for every cell; the posterior becomes the next prior. The paper refers to other publications for the model itself, so the rest is a design of this project.

| Changed or completed | Paper | Here | Reason |
|---|---|---|---|
| Channels | 72 detectors, not listed | 14: intensity, 4 colours, 4 edge directions, change, 4 motion directions | the list is not in the paper |
| Belief | Poisson with an unspecified prior, as an example | Poisson rate with a Gamma belief and forgetting (0.7 or 0.95), never weaker than the Jeffreys prior | closed form; adapts to a changing scene; an absent colour does not give an unbounded surprise |
| Scale of a channel | not given | mean divided by the variance of the changes in normal driving | the Poisson model needs a variance equal to the mean |
| Start | not given | first frame of the clip, no score for the first 5 frames | with the mean of the training set, the start of every clip is surprising, which creates a position effect |
| Camera motion | not discussed | `aligned`: the beliefs move with the homography, motion is residual | otherwise normal driving changes every cell |
| Result | map of gaze locations | mean, maximum or highest 5% of the cells | a score per frame is needed |

## ConvAE

`train.py` trains the convolutional autoencoder on windows that end before `anomaly_start`; later frames of the training clips are not read. The frames are kept in one `uint8` array on the device, so no data loader is needed. At every evaluated step it writes the score files, the weights (`runs/<name>/step*.pt`), `best.pt` (highest `auc_onset` of the main score), `last.pt` and `log.json`. A resumed run sees the same batches as an uninterrupted one.

Kept from the DoTA code: the architecture `TemporalRegularityDetector`, the initialisation, half the summed squared error, AdaGrad with learning rate 0.01 and weight decay 0.0005, batches of 24, gradient norm limited to 5, 20,000 steps with an evaluation every 2,000.

| Changed | DoTA code | Here | Reason |
|---|---|---|---|
| Output during training | limited to [0, 1] | not limited; limited only for the score | a limited pixel has no gradient |
| Score of a frame | its error in one of the separate windows of 10 frames | error of the last frame of the window that ends at the frame | causal, like the hand-crafted scores |
| Resizing | bilinear, from 1280x720 | area, from 455x256 | stored frames |
| Choice of the step | on the official `val` split | on the development split, by `auc_onset` | `val` is the test split |

- The first frames of a clip, without a complete window, are `NaN`; the evaluation gives them the first valid score of the clip.
- Two secondary scores are written: `noncausal`, the mean over all windows that contain the frame, and `official`, the separate windows of the DoTA code, used only to compare the implementation with the published AUC.
- `epochs_table.py` chooses the step once per configuration, by `auc_onset` of the mean error without smoothing. The way to obtain the frame score is then chosen only at that step, with the rule of `choose.py`. The result at the last step is reported as well.
- The six ways to obtain the frame score (mean, maximum or mean of the 3 highest of 4x8 regions; no smoothing or the last 5 frames) are those of the hand-crafted models.

| Configuration | Change | Source |
|---|---|---|
| `convae` | 10 frames, AdaGrad with learning rate 0.01, batches of 24 | Yao et al. 2020, p. 11 |
| `convae_t20` | windows of 20 frames | Hasan et al. 2016, Fig. 5 |
| `convae_steps` | training windows with 1, 2 and 3 frames from one image to the next | Hasan et al. 2016, p. 4-5 |
| `convae_adam` | Adam with learning rate 0.0001 | Haresh et al. 2020, p. 5-6 |

On the development set the reconstruction error falls during the whole training, while `auc_onset` stays between 56.9 and 59.4 (`results/dota/convae_epochs.md`). The four configurations are not clearly different. The final model is fixed in `configs/final_convae.yaml`: `convae` at step 14,000 with the mean error without smoothing. It is trained with three seeds; the step was chosen on seed 0 only and does not change after the others. The reported value is the mean of the metric over the seeds, not the metric of averaged scores.

`configs/convae_100k.yaml` trains seed 0 for 100,000 steps, only to check whether 20,000 steps are too few. The rule for a clear and steady rise of `auc_onset` was written in this file before the run. No step is chosen from it, and the final model does not change. The reconstruction error on the development set falls until about 60,000 steps, but `auc_onset` does not rise after 20,000 (`results/dota/convae_100k.md`).

## Future frame prediction (AnoPred)

`train_prediction.py` trains the U-Net of Liu et al. (2018) to predict a frame from the previous ones. The windows, the choice of the step, the six ways to obtain the frame score and the budget are those of ConvAE: 480,000 training windows (120,000 steps of 4) and 10 evaluations. The code is written from the paper; the official repository (`StevenLiuWen/ano_pred_cvpr2018`) has no licence and was used only to read details missing from the paper.

| Configuration | Change | Source |
|---|---|---|
| `anopred` | 4 input frames; intensity, gradient and optical flow losses with weights 1, 1, 0.01; Adam with learning rate 0.0002, batches of 4 | Liu et al. 2018, p. 5; flow weight: official code, Ped1; without the adversarial loss: ours |
| `anopred_int` | intensity loss only | Liu et al. 2018, Fig. 5 |
| `anopred_full` | adversarial loss with weight 0.05, discriminator with learning rate 0.00002 | Liu et al. 2018, p. 5 |
| `anopred_t10` | 9 input frames, the windows of ConvAE | `configs/convae.yaml` |

| Changed or completed | Paper or official code | Here | Reason |
|---|---|---|---|
| Optical flow network | FlowNet2-SD | RAFT-large of torchvision, weights `C_T_V2`, frozen | runs in PyTorch without custom operations; also trained on synthetic data |
| Unit of the flow | pixels of a 512x384 image | computed at 256x256, then converted to the same unit | the weight keeps its meaning |
| Weight of the flow loss | 2 in the paper and in the official settings of Ped2, Avenue and ShanghaiTech; 0.01 only for Ped1 | 0.01 in all configurations with this loss | 2 failed the overfit test, see below |
| Learning rate | divided by 10 once, at a step that depends on the dataset | constant | Xen (2025, Tab. 2) |
| Edge of the image in the gradient loss | padded with zeros | left out | the padding adds an artificial edge |
| Score | PSNR, min-max per clip | mean squared error; `psnr` is written as a secondary score | min-max uses the whole clip; without it the order of the frames is the same |
| First frames | left out of the evaluation | `NaN`, as for ConvAE | same frames for all methods |

- Overfit test on 100 training windows, 2,000 steps, error divided by the error of the copied frame: 28% with the intensity loss only, 35% with the flow weight 0.01, 130% with the weight 2. After 600 steps without the flow loss, the gradient of the flow term with the weight 2 was about 150 times larger than the gradient of the intensity term. The reason is not confirmed: the larger motion in dashcam videos and the other flow network are both possible. The weight was changed before any score on the development set, so it does not count as a trial.
- The score of frame t uses the frames up to t, so it is causal without any change.
- `copy` is the reference without training: the last input frame is the prediction, for the same windows and size.
- Every evaluation also gives the error on the normal frames of 327 training clips, as many as the development clips. Both errors are divided by the error of the copied frame, because the two groups of clips are not equally difficult.
- Check fixed before the training: `anopred_full` with the `psnr` score and min-max per clip must reach 64–71 on the development clips with objects, at the chosen step (67.5 on the official test split in Yao et al. 2020, Tab. 3). The other configurations are reported without this check.
- Result on the development set (`results/dota/anopred_epochs.md`, one seed): `auc_onset` is 60.8–61.3 at the chosen step, 57.9 for the copied frame and 56.0 for the anomaly frequency at frame t. All four configurations are clearly above the copy, none is clearly above the anomaly frequency or ConvAE. The differences between the four are at most 0.5 points. The prediction error falls during the whole training, while `auc_onset` does not clearly rise in its second half. The error relative to the copy is the same on training and development clips, so there is no sign of overfitting. The check with the literature gives 69.2 for `anopred_full`, inside the interval.
- The final model is fixed in `configs/final_anopred.yaml`: `anopred_int` at step 108,000 with the mean error without smoothing, trained with three seeds. The step was chosen on seed 0 only and does not change after the others. Without the optical flow, gradient and adversarial losses, the method is "future frame prediction after Liu et al. (2018)", not the complete AnoPred, and the paper uses this name.
- Over the three seeds, `auc_onset` is 61.1 with a standard deviation of 0.19 (`results/dota/anopred_seeds.md`). Paired differences, 95% intervals over the clips: +3.2 [1.6, 4.8] to the copied frame, +2.1 [-2.2, 6.7] to the final ConvAE, -0.2 [-3.0, 2.6] to HOF with GMM, +5.1 [-1.9, 11.8] to the anomaly frequency at frame t.
- On the test split, the mean over the three seeds of the final model is the main result. `anopred_full`, seed 0, is run only to compare the implementation with the published 67.5.
- Licence of the flow network: the code of torchvision is BSD-3-Clause. The weights are trained on FlyingChairs and FlyingThings3D, whose terms allow research only and exclude commercial use.

## Frozen models that predict the future (V-JEPA 2, VideoMAE)

A window has 16 frames. The model sees the first 8 and predicts the tokens of the last 8; the error against the real tokens is the surprise. One token covers 2 frames and 16x16 pixels.

| Part | V-JEPA 2 ViT-L | VideoMAE ViT-L |
|---|---|---|
| Input | whole frame resized to 256x256 | whole frame resized to 224x224 |
| Prediction | predictor, in the latent space | decoder, in pixels |
| Target | tokens of the moving-average encoder for the whole window, with layer normalisation as in the training loss | cubes of 2x16x16 pixels, normalised for each channel |
| Error | mean absolute difference | the same; squared in `configs/videomae_mse.yaml`, as in its training |
| Weights | `https://dl.fbaipublicfiles.com/vjepa2/vitl.pt`, saved as `checkpoints/vjepa2_vitl.pt` | `MCG-NJU/videomae-large`, revision `12da269`, `model.safetensors`, saved as `checkpoints/videomae_large.safetensors` |
| Code | `facebookresearch/vjepa2`, commit `204698b`, in `../third_party/vjepa2` | `tad/models/videomae.py`, compared with `transformers` by a test that is skipped if the package is missing |

- **The later frames are removed before the attention blocks.** The V-JEPA 2 model of Hugging Face encodes the whole window and removes the tokens afterwards, so its context has already seen the future. `encode_late` reproduces this order, only to show that the checks detect it.
- **The score of a window goes to its last frame**, because the target encoder of V-JEPA 2 sees the whole window. With a distance of 2 between windows, a frame where no window ends takes the score of the frame before it. The first frames are `NaN`.
- **Mask token of V-JEPA 2.** Only token 0 of the 10 is trained; the default of the official predictor is token 1, which is zero. `load_vjepa2` takes the single nonzero token and stops if there is not exactly one.
- **Context encoder of V-JEPA 2.** The context goes through the online encoder and the target through its moving average, as in the training.
- The official predictor assumes a square grid of tokens, so other shapes are refused.

`future_checks.py` runs on at most 4 normal windows of every development clip and computes no AUC. The differences are paired and averaged per clip. A check passes if the whole 95% interval is on the right side of zero for both scores (last tubelet, mean of the later tubelets).

| Check | Compared errors |
|---|---|
| No leak | context tokens and prediction after all later frames are replaced: the change must be exactly 0 |
| Causal | scores until frame t after frame t+1 changes: the change must be exactly 0 |
| Shuffled future | later frames in a random order against the real order |
| Copy | the last context tubelet, repeated, against the predictor |
| Average (added after the first results) | the mean of the context tubelets against the predictor |
| Other moment (added after the first results) | normal frames of the same clip, at least 2 seconds from the whole window, against the real future; no verdict below 20 clips |

### V-JEPA 2.1 as a third encoder

`configs/vjepa21.yaml` loads the published ViT-L of V-JEPA 2.1. Its predictor imitates the features of a larger teacher, so it is not loaded and there is no surprise: `frozen_scores.py` gives only the copy, the average of the context and the nearest neighbours. The twins (`configs/twins_vjepa21_step2.yaml`) train their own predictors.

- The weights are those under `ema_encoder`, the published ones, loaded strictly. They encode both the context and the targets; V-JEPA 2 uses its online encoder for the context.
- The input is the same as for V-JEPA 2, 256x256; the last stage of the training used 384x384.
- `checkpoints/vjepa21_vitl.pt` holds only these weights, so it needs 1.2 GB instead of 5.2 GB:

### Scores on the development split

`frozen_scores.py` keeps the errors of the 4x8 regions and of the whole frame for every later tubelet in `runs/frozen_dev/<model>/step<n>_errors_*.npz`, so other ways to obtain a score need no GPU. A stopped job continues from the last finished part. `choose.py` picks the configurations and `frozen_table.py` writes the tables; it chooses nothing.

| Method | Configurations | Score of a window |
|---|---|---|
| `surprise` | step 1 or 2; mean of the later tubelets or the last one | error of the predictor |
| `knn` | step 1 or 2; k = 1 or 5 | mean cosine distance to the k nearest normal regions |
| `copy`, `average` | those of the chosen surprise | error of the last context tubelet or of the mean of the context tubelets |
| `untrained0` to `untrained4` | those of the chosen surprise | error of a predictor or decoder with random weights, on the trained encoder |

- Every configuration has the six ways to obtain the frame score of the other methods. Step 3 is left out: 89.7% of the frames before the anomaly would have no score.
- Nearest neighbours: the encoder sees the whole window that ends at the frame; the tokens are averaged over the time and over each region. The bank holds 100,000 regions of at most 10 normal windows per training clip, as for the hand-crafted descriptors.
- All frames: a frame without a score takes the first valid score of the clip, which comes from later frames, so the score of these frames is not causal. Common frames: only those from frame 15 on, or from frame 30 on if a chosen configuration uses step 2; every method, also the baselines, is evaluated again on them.
- `frozen_scores.py --check` is a trial on a few clips: it stops if a score is not causal or if the errors differ from those of `future_checks.py`.

## Latent and pixel twins

`train_twins.py` trains predictors from random weights on a frozen encoder, on normal frames only. The two twins receive the same context tokens and differ only in the target and in the output layer. Both learning rates are trained in the same run, so the encoder runs once for the four predictors.

| Part | Latent twin | Pixel twin |
|---|---|---|
| Input | tokens of the first 8 frames, encoded without the later ones | the same |
| Predictor | architecture of the V-JEPA 2 predictor, 12 blocks of dimension 384 | the same, with the same initial weights |
| Target | later tokens of the encoder for the whole window, with layer normalisation | cubes of 2x16x16 pixels, normalised for each channel |
| Output layer | 384 to 1,024 | 384 to 1,536 |
| Parameters | 22,086,016 | 22,283,136 |

- Loss and score: mean absolute error. The score of a window is the mean over the later tubelets and goes to its last frame.
- The attention has no mask in time: the later frames are not an input of the predictor. The script checks at the start and at the end that another future does not change the prediction and that frame t+1 does not change the scores until t, and stops otherwise.
- References in both spaces: `copy` (last context tubelet), `average` (mean of the context), `constant` (mean target of the training windows for each later tubelet and place) and five untrained predictors. `copy` and `average` must be those of `frozen_scores.py` on the same windows.
- The encoder and the predictors run in bfloat16 on the GPU; targets and errors are float32.
- The tokens are computed during the training. Saving them would need 295 GB at step 1.
- The errors of the regions are kept at every evaluation (`runs/<name>/errors_step*.npz`); `best_<twin>_<rate>.pt` has the highest `auc_onset` of the mean error. The optimiser states are left out of `last.pt` after the last step.
- With `keep: true`, the full state of the last evaluation with a constant learning rate stays in `constant.pt` (step 6,750 of 7,500), with the best weights until then in `constant_best_*.pt`. They are second names of files that the run has already written, so only the state takes space.
- A larger budget continues from there: `continues` names the run, `steps` is the new budget and `rise` keeps the steps with a rising rate (`configs/twins_vjepa2_double.yaml`). The evaluation at step 7,500 of the first run, with a falling rate, is not part of the new run. The result is that of one run with the same learning rates.
- `predictors` trains only the named ones, for the seeds of the chosen configuration. The others do not change their result.
- For the other seeds, `predictors` gives the two chosen twins and the training step of each; its weights are kept as `chosen_<twin>_<rate>.pt`, and no step is chosen again.
- `seen: low` adds a third predictor, equal to the pixel twin at the start, which is asked for the pixels of the context instead of the later ones. It shows how much detail the tokens keep. It has no anomaly score and does not change the twins (`tests/test_twins.py`).
- `twins_order.py` reverses or permutes the 8 context frames before the encoder and keeps the later frames and their targets. With the original order it must give the errors saved during the training, and stops otherwise.
- `--overfit 8` and `--overfit 100` train on a few windows and fail if a twin stays above the limits written at the top of the script. `--speed` measures the encoder, the predictors and the evaluation separately.

## Twins trained from scratch

| Item | Implementation |
|---|---|
| Model | LeWorldModel without actions: ViT-Tiny on single frames, one token per patch, block-causal predictor of the next frame; a learned constant replaces the actions |
| Twins | the target is the tokens of the next frame, from the same encoder and with their gradient, or its pixels, normalised for every patch and channel; for the same seed only the last layer differs |
| Loss | squared error plus SIGReg on one random token of each of the 32 regions; the statistic is multiplied by 128 instead of the number of tokens, which keeps the meaning of the published weight |
| Batches | 128 windows from different clips, drawn in proportion to the windows of a clip; they depend only on the seed and the step |
| Score | error on the last frame of a window, from the three frames before it; the first six frames of a clip have none |
| Tests of collapse | `tad/collapse.py`, on normal development frames, at every evaluation; the rule is applied at the last training step |
| Order | `train_scratch.py` computes no AUC; `scratch_checks.py` shows the tests; `scratch_choice.py` refuses a stopped training, and a marked one without `--approved` |
| Files | the weights of every evaluation, until the training step is chosen; with `keep_weights: false` only those of the last step |

- The variation between places is measured after the mean of every place is removed; otherwise the position alone looks like variation.
- The share of standardised dimensions grows with noise in unused dimensions and the raw share depends on a few large ones. When they disagree, a regression from a token to the pixels of its patch decides.
- The motion probes read the size of the optical flow in a region from its tokens in two consecutive frames; a single frame holds no motion.

## Final scores and the single test run

`configs/final_test.yaml` names the lists of the methods (`final_classic`, `final_convae`, `final_anopred`, `final_frozen`) and the main comparisons. `final_scores.py` reads them and writes one file per method and seed in `scores/final_<split>`.

| Group | Methods | Needs |
|---|---|---|
| `vjepa2`, `videomae` | surprise, controls, nearest neighbours | GPU, saved banks in `runs/frozen_dev` |
| `convae`, `future_frame` | three seeds at the chosen and at the last step; AnoPred with all losses | GPU, weights in `runs` |
| `motion`, `descriptors`, `literature` | hand-crafted methods, by the commands of `final_classic.yaml` | processors, normal frames of the training clips; the features go to a temporary folder |

- `--check` compares `scores/final_dev` with the scores the methods were chosen on. The limits are constants at the top of the script.
- The test split needs `--test-run`, committed code and the listed weights (sha256). A method that already has scores is refused; after an interrupted job, `--after-failure` is needed. `classic_scores.py`, `normality_scores.py` and `literature_scores.py` refuse the test split.
- A clip shorter than the window of a method has no score. The evaluation gives it the median score of the frames before the anomaly of the development split.

The hand-crafted groups run on Apple silicon (numpy 2.5.5, scikit-learn 1.10.0, OpenCV 5.1.0), where their development scores were computed. There the check gives a difference of exactly 0 for all six methods. On another machine (x86, numpy 2.1.1, scikit-learn 1.9.1, OpenCV 5.1.0), with the same code and images, it fails:

| Method | Largest difference on a frame (std) | Largest AUC difference | auc_onset, x86 / saved |
|---|---:|---:|---:|
| flow prediction | 0.05 | 0.000 | 58.79 / 58.79 |
| color histogram | 0.30 | 0.013 | 55.56 / 55.57 |
| HOF + GMM | 14.1 | 0.252 | 61.32 / 61.22 |
| HOG + HOF + MBH, kNN | 2.6 | 0.143 | 55.83 / 55.90 |

The likely cause is the processor and the library versions; which of them was not tested. The other two hand-crafted methods were not measured there. The limits were not changed. The neural methods run on the machine where their development scores were computed.

`final_table.py` writes `results/dota/final_<split>_all.md` and `.json`. On the test split it needs all 38 score files. The alarm thresholds come from the development scores. A frame without a score takes the last score before it; this happens on common frames only where the camera motion could not be estimated. `--against` compares the development tables with those written before, cell by cell.

### The twins

`configs/final_twins.yaml` is the locked list of the twelve twins (two encoders, two targets, three seeds): weights with their sha256, training step, score, controls and comparisons. `final_twins.py` writes one file per method and seed in `scores/final_<split>_twins`; `final_twins_table.py` writes `results/dota/final_twins_<split>.md` and `.json`.

- The rules of the test split are those of `final_scores.py`; the run is also refused while a sha256 of the list is pending. The earlier methods are not scored again: the tables read their saved scores.
- `--check` compares the development scores with the errors saved during the training, with the same limits as for the other methods.
- The windows, the batches and bfloat16 are those of the evaluations of `train_twins.py`. The constant control is computed once from the training clips and kept in `runs/final_twins`; its sha256 is in the list.
- The conclusions follow the table of the protocol: latent against pixel target over V-JEPA 2 on all frames, limited by the pair over VideoMAE. The prediction helps only if the twin is above the average of the context on all and on the common frames.
- The alarms are counted on the common frames with thresholds from the development split (10%, 5%, 1%, and five frames in a row above the threshold of 5%). Rows with a star are from methods tested before and were added after that run.

## Scores around the anomaly

`score_profile.py` reads the saved scores of the final methods and writes `results/dota/profile_dev.md` and `.json`; `profile_figure.py` draws the figures from the `.json` file. Neither chooses anything.

- Scale: mean and standard deviation of the frames before the anomaly, from frame 30 on, the same for all clips. A frame without its own score is left out, not completed.
- Two sets of clips: all clips with a score at the moment, so the clips change along the curve; the same clips at every moment and in every method.
- The rise and the level after the end are changes inside the clip. Windows touch the anomaly until 1.5 s after its end at step 1 and until 3.0 s at step 2.
- The standard AUC is split exactly into pairs with the frames before the anomaly and with those after it.
- `--split test` reads the files of the single test run and takes the scale from the development split; it has no null test.
- Null test: every clip gets the labels of a clip from another source video, at the same relative position. What stays above 50 comes from the position.
- The annotations hold the start and the end of the anomaly, not the impact.

## What the methods see

`views_figure.py` runs the final methods with their fixed weights (seed 0) on eight clips of a split and draws, for each of them, its output, its error map and its saved score. It chooses nothing and computes no metric. The recomputed scores are compared with the saved ones, except for VideoMAE, whose score is the mean of three regions.

- The clips follow a rule: the 90th, 50th and 10th percentile of the clip AUC of the V-JEPA 2 surprise, for ego and non-ego clips; the clip with the largest share of false alarms, in a tie the one with the most such frames; the one where HOF + GMM leads by most. All have at least 40 frames before the anomaly.
- The error map is coloured from 1 to 5 standard deviations above the usual error of the same place, measured on 60 normal development frames. The alarm threshold is that of the common frames in the evaluation: 10% false alarms on the development split, from frame 30 on, where every method has a score of its own.
- `--skip` leaves a clip out of the last two choices. `WWyeuvpHmfc_004796`, the first one by false alarms on the test split, shows a readable licence plate.
- HOF + GMM predicts nothing; its image is the optical flow.
- VideoMAE predicts normalised pixels. Their mean and contrast come from the last cube seen, not from the real future.
- V-JEPA 2 predicts features. `train_decoder.py` trains a small decoder on the features of real normal frames, and the figure applies it to the prediction. The image also shows the limits of the decoder, so `*_vjepa2.png` includes the decoded features of the real frames.

## Three representations, one model

`normality_scores.py --pixels` runs the nearest neighbours on reduced frames: frames t-1 and t in gray at 24x48, 6x6 pixels per region and frame. The training frames, the number of vectors, the standardisation, the distance and the 24 configurations are those of the other descriptors. It was added after the single test run, so it refuses the test split. `course_table.py` puts it next to HOG + HOF + MBH and the V-JEPA 2 tokens (`results/dota/course_dev.md`).

## Any video

All hand-crafted methods accept a folder without annotations: either a folder of images, or one subfolder of images per clip. The images are read in the order of their names.

Without `--train-folder`, the models of normal driving are those of the DoTA training clips, which only makes sense for dashcam videos. The scores of DoTA clips given as plain folders are the same as with the annotations. `results/any_video/unannotated_clips.png` shows four of the 203 folders of the archive that have no annotation at all.

### UCSD Ped1 and Ped2

The configurations are the ones chosen on DoTA; nothing was chosen on UCSD. The results next to the published values are in `results/any_video/published.md`. Five frames of the official Ped1 archive have a damaged row of pixels and are used as they are.

### Simulated camera motion

`tad/data/shake.py` moves a window of 80% of the frame inside the UCSD clips. The steps come from the camera motion of normal DoTA training frames, at three speeds; the control is the same window without motion. `run_shake.py` scores every condition with the methods of `configs/final_classic.yaml` and continues after an interruption. `shake_table.py` gives the paired differences to the control. `--whole-pixels` repeats the high speed without interpolation; `run_shake.py --only ped1_whole_control ped1_whole_high_r0 ...` scores it. The window only shifts: rotation, forward motion and depth are not simulated.
