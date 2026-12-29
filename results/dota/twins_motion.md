Change between the first and the last predicted tubelet, on the normal frames of the DoTA development set; commit 5798d32. Size: mean absolute change of the prediction, as a share of the real one (0: the prediction stands still). Cosine: direction of the predicted change against the real one of the same window and, as a control, against that of a window from another clip. Mean per clip, then over the clips, with 95% intervals from a bootstrap over the clips. Diagnostic: it chooses nothing.

| encoder | target | model | size of the change | cosine, same clip | cosine, another clip | same minus another |
|---|---|---|---:|---:|---:|---:|
| vjepa2 | latent | twin, seed 0 | 0.35 [0.35, 0.36] | 0.30 [0.30, 0.31] | 0.11 [0.10, 0.11] | 0.19 [0.19, 0.20] |
| vjepa2 | latent | twin, seed 1 | 0.35 [0.35, 0.36] | 0.30 [0.30, 0.31] | 0.11 [0.10, 0.11] | 0.20 [0.19, 0.20] |
| vjepa2 | latent | twin, seed 2 | 0.36 [0.35, 0.36] | 0.30 [0.30, 0.31] | 0.11 [0.10, 0.11] | 0.19 [0.19, 0.20] |
| vjepa2 | pixel | twin, seed 0 | 0.33 [0.32, 0.34] | 0.24 [0.23, 0.25] | -0.00 [-0.01, -0.00] | 0.24 [0.23, 0.25] |
| vjepa2 | pixel | twin, seed 1 | 0.33 [0.32, 0.34] | 0.24 [0.23, 0.25] | -0.00 [-0.01, -0.00] | 0.24 [0.23, 0.25] |
| vjepa2 | pixel | twin, seed 2 | 0.32 [0.31, 0.33] | 0.24 [0.23, 0.25] | -0.00 [-0.01, -0.00] | 0.24 [0.23, 0.25] |
| vjepa2 | latent | original | 0.13 [0.13, 0.14] | 0.14 [0.13, 0.14] | 0.01 [0.01, 0.01] | 0.13 [0.12, 0.13] |
| vjepa2 | latent | twin, mean of 3 seeds | 0.35 [0.35, 0.36] | 0.30 [0.30, 0.31] | 0.11 [0.10, 0.11] | 0.19 [0.19, 0.20] |
| vjepa2 | pixel | twin, mean of 3 seeds | 0.33 [0.32, 0.34] | 0.24 [0.23, 0.25] | -0.00 [-0.01, -0.00] | 0.24 [0.23, 0.25] |
| videomae | latent | twin, seed 0 | 0.52 [0.51, 0.53] | 0.50 [0.49, 0.51] | 0.14 [0.14, 0.15] | 0.36 [0.35, 0.37] |
| videomae | latent | twin, seed 1 | 0.52 [0.51, 0.53] | 0.50 [0.49, 0.51] | 0.14 [0.14, 0.15] | 0.36 [0.35, 0.37] |
| videomae | latent | twin, seed 2 | 0.52 [0.51, 0.53] | 0.50 [0.49, 0.51] | 0.14 [0.14, 0.15] | 0.36 [0.35, 0.37] |
| videomae | pixel | twin, seed 0 | 0.41 [0.40, 0.42] | 0.33 [0.32, 0.34] | -0.00 [-0.01, -0.00] | 0.33 [0.32, 0.34] |
| videomae | pixel | twin, seed 1 | 0.40 [0.39, 0.41] | 0.34 [0.32, 0.35] | -0.00 [-0.00, 0.00] | 0.34 [0.33, 0.35] |
| videomae | pixel | twin, seed 2 | 0.42 [0.41, 0.43] | 0.33 [0.32, 0.34] | -0.00 [-0.00, 0.00] | 0.33 [0.32, 0.34] |
| videomae | pixel | original | 0.43 [0.40, 0.47] | 0.14 [0.13, 0.15] | -0.00 [-0.00, 0.00] | 0.14 [0.13, 0.15] |
| videomae | latent | twin, mean of 3 seeds | 0.52 [0.51, 0.53] | 0.50 [0.49, 0.51] | 0.14 [0.14, 0.15] | 0.36 [0.35, 0.37] |
| videomae | pixel | twin, mean of 3 seeds | 0.41 [0.40, 0.42] | 0.33 [0.32, 0.34] | -0.00 [-0.00, 0.00] | 0.33 [0.32, 0.35] |
