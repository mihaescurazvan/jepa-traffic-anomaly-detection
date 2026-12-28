# Methods of the single run on the test split

From the lists in configs/final_test.yaml. Commit: that of the saved development scores. The four position baselines (random, frame_index, middle, anomaly_frequency) are computed by the evaluation.

| scores | method | role | configuration | seed | weights | sha256 | commit |
|---|---|---|---|---:|---|---|---|
| flow_prediction | Flow prediction, no training | main | configs/final_classic.yaml | 0 | fitted on fit |  | e487121-dirty |
| color_chi2 | Color histogram change, chi-square, no training | main | configs/final_classic.yaml | 0 | fitted on fit |  | e487121-dirty |
| hof_gmm_regions | HOF and GMM, one model per region | main | configs/final_classic.yaml | 0 | fitted on fit |  | e487121-dirty |
| hog_hof_mbh_knn | HOG, residual HOF and MBH, nearest neighbour | main | configs/final_classic.yaml | 0 | fitted on fit |  | e487121-dirty |
| bayesian_surprise | Bayesian surprise | main | configs/final_classic.yaml | 0 | fitted on fit |  | b9d4ed1-dirty |
| sparse_combinations | Sparse combinations of 3D gradients | appendix | configs/final_classic.yaml | 0 | fitted on fit |  | b9d4ed1-dirty |
| convae_seed0 | ConvAE | main | configs/convae.yaml | 0 | runs/convae/step014000.pt | f20844d511a8 | 2bf48d9 |
| convae_seed1 | ConvAE | main | configs/convae_seed1.yaml | 1 | runs/convae_seed1/step014000.pt | f22cb4700f57 | e4872ae |
| convae_seed2 | ConvAE | main | configs/convae_seed2.yaml | 2 | runs/convae_seed2/step014000.pt | 4d5d1f80ec44 | e4872ae |
| convae_step20000_seed0 | ConvAE, step 20,000 | secondary | configs/convae.yaml | 0 | runs/convae/step020000.pt | 7ff7bd166daa | 2bf48d9 |
| convae_step20000_seed1 | ConvAE, step 20,000 | secondary | configs/convae_seed1.yaml | 1 | runs/convae_seed1/step020000.pt | db3775466fd3 | e4872ae |
| convae_step20000_seed2 | ConvAE, step 20,000 | secondary | configs/convae_seed2.yaml | 2 | runs/convae_seed2/step020000.pt | 8d8849124bd2 | e4872ae |
| future_frame_seed0 | Future frame prediction | main | configs/anopred_int.yaml | 0 | runs/anopred_int/step108000.pt | 66d050cec367 | 4282007 |
| future_frame_seed1 | Future frame prediction | main | configs/anopred_int_seed1.yaml | 1 | runs/anopred_int_seed1/step108000.pt | 271949291f20 | 6b85c57 |
| future_frame_seed2 | Future frame prediction | main | configs/anopred_int_seed2.yaml | 2 | runs/anopred_int_seed2/step108000.pt | 6e363c279f88 | 6b85c57 |
| future_frame_step120000_seed0 | Future frame prediction, step 120,000 | secondary | configs/anopred_int.yaml | 0 | runs/anopred_int/step120000.pt | e4197395081f | 4282007 |
| future_frame_step120000_seed1 | Future frame prediction, step 120,000 | secondary | configs/anopred_int_seed1.yaml | 1 | runs/anopred_int_seed1/step120000.pt | 166a825875b0 | 6b85c57 |
| future_frame_step120000_seed2 | Future frame prediction, step 120,000 | secondary | configs/anopred_int_seed2.yaml | 2 | runs/anopred_int_seed2/step120000.pt | 4ffcdd0245a1 | 6b85c57 |
| anopred_full | AnoPred with all losses, -PSNR | literature check | configs/anopred_full.yaml | 0 | runs/anopred_full/step108000.pt | 4484af70cb4a | 4282007 |
| vjepa2_surprise | V-JEPA 2 ViT-L, surprise, step 2 | main | configs/vjepa2.yaml |  | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_average | V-JEPA 2 ViT-L, average, step 2 | control | configs/vjepa2.yaml |  | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_copy | V-JEPA 2 ViT-L, copy, step 2 | control | configs/vjepa2.yaml |  | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_untrained_seed0 | V-JEPA 2 ViT-L, untrained, step 2 | control | configs/vjepa2.yaml | 0 | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_untrained_seed1 | V-JEPA 2 ViT-L, untrained, step 2 | control | configs/vjepa2.yaml | 1 | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_untrained_seed2 | V-JEPA 2 ViT-L, untrained, step 2 | control | configs/vjepa2.yaml | 2 | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_untrained_seed3 | V-JEPA 2 ViT-L, untrained, step 2 | control | configs/vjepa2.yaml | 3 | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_untrained_seed4 | V-JEPA 2 ViT-L, untrained, step 2 | control | configs/vjepa2.yaml | 4 | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_knn | V-JEPA 2 ViT-L, knn, step 1 | main | configs/vjepa2.yaml |  | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| vjepa2_surprise_step1 | V-JEPA 2 ViT-L, surprise, step 1 | secondary | configs/vjepa2.yaml |  | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f | 4d31d74 |
| videomae_surprise | VideoMAE ViT-L, surprise, step 1 | main | configs/videomae.yaml |  | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_average | VideoMAE ViT-L, average, step 1 | control | configs/videomae.yaml |  | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_copy | VideoMAE ViT-L, copy, step 1 | control | configs/videomae.yaml |  | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_untrained_seed0 | VideoMAE ViT-L, untrained, step 1 | control | configs/videomae.yaml | 0 | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_untrained_seed1 | VideoMAE ViT-L, untrained, step 1 | control | configs/videomae.yaml | 1 | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_untrained_seed2 | VideoMAE ViT-L, untrained, step 1 | control | configs/videomae.yaml | 2 | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_untrained_seed3 | VideoMAE ViT-L, untrained, step 1 | control | configs/videomae.yaml | 3 | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_untrained_seed4 | VideoMAE ViT-L, untrained, step 1 | control | configs/videomae.yaml | 4 | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
| videomae_knn | VideoMAE ViT-L, knn, step 1 | main | configs/videomae.yaml |  | checkpoints/videomae_large.safetensors | 243706355bfd | 4d31d74 |
