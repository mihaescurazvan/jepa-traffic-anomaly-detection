V-JEPA 2.1 ViT-L against V-JEPA 2 ViT-L on the DoTA development split: 327 clips, auc_onset, paired bootstrap over the clips (n = 1000), commit bbfafbc. Same windows, frames of 256 px and scores; the configurations are those chosen for V-JEPA 2 on the same clips, which can favour it. Common frames: from frame 30 on. The last stage of the training of V-JEPA 2.1 used 384 px. Anomaly frequency at frame t, without the image: 56.0 [51.2, 60.6], common frames 54.4 [50.0, 58.9].

| score | frames | V-JEPA 2 | V-JEPA 2.1 | 2.1 minus 2 | 2.1 minus the frequency at frame t |
|---|---|---:|---:|---:|---:|
| average of the context | all | 68.4 [63.6, 73.0] | 62.7 [57.6, 67.9] | -5.7 [-9.0, -2.3] | +6.7 [-1.4, +13.5] |
| average of the context | common | 68.6 [63.2, 74.2] | 64.4 [58.6, 69.8] | -4.3 [-7.8, -0.7] | +9.9 [+3.6, +16.0] |
| copy | all | 67.3 [62.5, 72.0] | 60.0 [54.6, 65.3] | -7.3 [-11.9, -2.8] | +4.0 [-4.2, +11.3] |
| copy | common | 66.7 [61.4, 72.0] | 62.3 [56.5, 68.0] | -4.4 [-9.4, +0.7] | +7.9 [+1.5, +14.6] |
| nearest neighbours | all | 58.8 [53.7, 63.3] | 57.3 [52.3, 61.9] | -1.4 [-4.0, +1.2] | +1.3 [-5.3, +7.9] |
| nearest neighbours | common | 57.7 [51.5, 63.9] | 55.6 [49.7, 61.3] | -2.1 [-5.0, +1.0] | +1.2 [-4.9, +7.5] |
