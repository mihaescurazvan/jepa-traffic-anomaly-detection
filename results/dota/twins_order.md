Order of the 8 context frames, changed before the encoder, on the DoTA development split: 327 clips, commit c44aef2. The later frames and their targets are those of the original window. Reversed: the last frame first. Permuted: frames 7, 3, 8, 5, 6, 2, 1, 4 in the places 1 to 8, the same for all windows. Error: mean absolute error on normal frames (1749 windows of 207 clips). Twins: mean over 3 seeds. Changes are paired, with 95% intervals over the clips. Common frames: from frame 30 on. Diagnostic: it chooses nothing. A changed order is also an unnatural input, so a larger error does not prove by itself that the order was used.

| encoder | target | model | order | error | change of the error, % | auc_onset | change, all frames | change, common frames | reading |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| vjepa2 | latent | twin | original | 0.5270 | | 70.4 | | | |
| vjepa2 | latent | twin | reversed | 0.5693 | +8.0 [+7.6, +8.4] | 64.8 | -5.6 [-9.4, -1.8] | -3.4 [-7.4, +0.4] | uses the order, and the detection loses without it |
| vjepa2 | latent | twin | permuted | 0.5572 | +5.7 [+5.4, +6.1] | 66.9 | -3.5 [-6.5, -0.3] | -3.3 [-6.8, -0.1] | uses the order, and the detection loses without it |
| vjepa2 | latent | average of the context | original | 0.5915 | | 68.5 | | | |
| vjepa2 | latent | average of the context | reversed | 0.6146 | +3.9 [+3.6, +4.2] | 62.0 | -6.5 [-9.8, -3.1] | -4.7 [-8.7, -0.7] | uses the order, and the detection loses without it |
| vjepa2 | latent | average of the context | permuted | 0.6145 | +3.9 [+3.7, +4.1] | 63.7 | -4.7 [-7.0, -2.5] | -4.1 [-6.8, -1.6] | uses the order, and the detection loses without it |
| vjepa2 | latent | original predictor | original | 0.5691 | | 69.2 | | | |
| vjepa2 | latent | original predictor | reversed | 0.5982 | +5.1 [+4.9, +5.3] | 62.3 | -6.9 [-11.5, -2.7] | -4.9 [-9.4, -1.0] | uses the order, and the detection loses without it |
| vjepa2 | latent | original predictor | permuted | 0.5897 | +3.6 [+3.5, +3.8] | 64.1 | -5.1 [-8.8, -1.9] | -4.8 [-8.5, -1.7] | uses the order, and the detection loses without it |
| vjepa2 | pixel | twin | original | 0.5476 | | 59.2 | | | |
| vjepa2 | pixel | twin | reversed | 0.6197 | +13.2 [+12.3, +14.0] | 54.6 | -4.6 [-9.2, +0.2] | -2.5 [-8.5, +3.0] | uses the order; no loss of detection seen |
| vjepa2 | pixel | twin | permuted | 0.5958 | +8.8 [+8.2, +9.4] | 57.8 | -1.4 [-5.6, +3.0] | +0.7 [-4.8, +5.9] | uses the order; no loss of detection seen |
| vjepa2 | pixel | average of the context | original | 0.5561 | | 58.4 | | | |
| vjepa2 | pixel | average of the context | reversed | 0.5525 | -0.6 [-0.9, -0.4] | 58.9 | +0.6 [-0.5, +1.6] | +0.3 [-0.8, +1.5] | no use of the order seen |
| vjepa2 | pixel | average of the context | permuted | 0.5694 | +2.4 [+2.1, +2.7] | 59.1 | +0.8 [-0.8, +2.2] | +0.3 [-1.1, +1.7] | uses the order; no loss of detection seen |
| videomae | latent | twin | original | 0.3333 | | 69.3 | | | |
| videomae | latent | twin | reversed | 0.4071 | +22.1 [+20.9, +23.3] | 61.3 | -7.9 [-12.0, -4.2] | -7.7 [-12.5, -3.4] | uses the order, and the detection loses without it |
| videomae | latent | twin | permuted | 0.3781 | +13.5 [+12.7, +14.2] | 66.5 | -2.8 [-5.6, -0.0] | -3.5 [-6.7, -0.4] | uses the order, and the detection loses without it |
| videomae | latent | average of the context | original | 0.4104 | | 65.1 | | | |
| videomae | latent | average of the context | reversed | 0.4276 | +4.2 [+3.9, +4.5] | 62.2 | -2.9 [-4.8, -0.9] | -1.8 [-3.9, +0.1] | uses the order, and the detection loses without it |
| videomae | latent | average of the context | permuted | 0.4513 | +10.0 [+9.6, +10.5] | 62.0 | -3.2 [-5.3, -1.0] | -2.5 [-4.5, -0.3] | uses the order, and the detection loses without it |
| videomae | pixel | twin | original | 0.4694 | | 61.7 | | | |
| videomae | pixel | twin | reversed | 0.5753 | +22.6 [+21.1, +24.0] | 55.7 | -6.1 [-11.3, -1.4] | -4.7 [-10.9, +0.8] | uses the order, and the detection loses without it |
| videomae | pixel | twin | permuted | 0.5312 | +13.2 [+12.4, +14.0] | 60.9 | -0.8 [-3.8, +2.1] | -0.1 [-3.4, +3.1] | uses the order; no loss of detection seen |
| videomae | pixel | average of the context | original | 0.5395 | | 59.1 | | | |
| videomae | pixel | average of the context | reversed | 0.5360 | -0.7 [-0.9, -0.5] | 59.4 | +0.4 [-0.7, +1.4] | +0.1 [-1.1, +1.2] | no use of the order seen |
| videomae | pixel | average of the context | permuted | 0.5527 | +2.4 [+2.2, +2.7] | 59.0 | -0.1 [-1.5, +1.2] | -0.0 [-1.5, +1.4] | uses the order; no loss of detection seen |
