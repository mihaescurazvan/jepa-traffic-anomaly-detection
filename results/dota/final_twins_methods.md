# Twins of the single run on the test split

From configs/final_twins.yaml. All with the lower learning rate and 2 frames between the frames of a window. The earlier methods (`final_methods.md`) are not run again.

| scores | role | training step | score | seed | weights | sha256 |
|---|---|---:|---|---:|---|---|
| vjepa2_latent_seed0 | main | 6750 | mean_s1 | 0 | runs/twins_vjepa2_step2/best_latent_low.pt | bade289bc353e6d817db15a40a8ae76f233b42f08c65eac8a70f74594f2ac5af |
| vjepa2_latent_seed1 | main | 6750 | mean_s1 | 1 | runs/twins_vjepa2_step2_seed1/chosen_latent_low.pt | 8749d6281daca4ebca89dc95a75386574f845446074e5f125cf69411d9d64735 |
| vjepa2_latent_seed2 | main | 6750 | mean_s1 | 2 | runs/twins_vjepa2_step2_seed2/chosen_latent_low.pt | 6e09b9351eb9c5b23f6e340986b8afa16d9478b9bd2667d7c56c8d33e679f6ed |
| vjepa2_latent_max_s1_seed0 | same score | 6750 | max_s1 | 0 | runs/twins_vjepa2_step2/best_latent_low.pt | bade289bc353e6d817db15a40a8ae76f233b42f08c65eac8a70f74594f2ac5af |
| vjepa2_latent_max_s1_seed1 | same score | 6750 | max_s1 | 1 | runs/twins_vjepa2_step2_seed1/chosen_latent_low.pt | 8749d6281daca4ebca89dc95a75386574f845446074e5f125cf69411d9d64735 |
| vjepa2_latent_max_s1_seed2 | same score | 6750 | max_s1 | 2 | runs/twins_vjepa2_step2_seed2/chosen_latent_low.pt | 6e09b9351eb9c5b23f6e340986b8afa16d9478b9bd2667d7c56c8d33e679f6ed |
| vjepa2_latent_average | control |  | mean_s1 |  | none |  |
| vjepa2_latent_copy | control |  | mean_s1 |  | none |  |
| vjepa2_latent_constant | control |  | mean_s1 |  | runs/final_twins/constant_vjepa2.pt | 184aecd4579e878c47f1517509f61f252a720188a1c1e78328cb974cc334879c |
| vjepa2_latent_untrained_seed0 | control |  | mean_s1 | 0 | random |  |
| vjepa2_latent_untrained_seed1 | control |  | mean_s1 | 1 | random |  |
| vjepa2_latent_untrained_seed2 | control |  | mean_s1 | 2 | random |  |
| vjepa2_latent_untrained_seed3 | control |  | mean_s1 | 3 | random |  |
| vjepa2_latent_untrained_seed4 | control |  | mean_s1 | 4 | random |  |
| vjepa2_pixel_seed0 | main | 7500 | max_s1 | 0 | runs/twins_vjepa2_step2/best_pixel_low.pt | 8ce13360ad6fdfc5e65a5d87cee988544a3a4a37ee03c6ababbdd4eac4f502d4 |
| vjepa2_pixel_seed1 | main | 7500 | max_s1 | 1 | runs/twins_vjepa2_step2_seed1/chosen_pixel_low.pt | 3ff2e862981a6b25e612abc8f57dcac691fb4673c2e12d8b5d77c5186851a1e4 |
| vjepa2_pixel_seed2 | main | 7500 | max_s1 | 2 | runs/twins_vjepa2_step2_seed2/chosen_pixel_low.pt | 0c4499629f17004eedf5dd11eab09382e7ad0a292830c6ea46f9c5c01e76245f |
| vjepa2_pixel_mean_s1_seed0 | same score | 7500 | mean_s1 | 0 | runs/twins_vjepa2_step2/best_pixel_low.pt | 8ce13360ad6fdfc5e65a5d87cee988544a3a4a37ee03c6ababbdd4eac4f502d4 |
| vjepa2_pixel_mean_s1_seed1 | same score | 7500 | mean_s1 | 1 | runs/twins_vjepa2_step2_seed1/chosen_pixel_low.pt | 3ff2e862981a6b25e612abc8f57dcac691fb4673c2e12d8b5d77c5186851a1e4 |
| vjepa2_pixel_mean_s1_seed2 | same score | 7500 | mean_s1 | 2 | runs/twins_vjepa2_step2_seed2/chosen_pixel_low.pt | 0c4499629f17004eedf5dd11eab09382e7ad0a292830c6ea46f9c5c01e76245f |
| vjepa2_pixel_average | control |  | max_s1 |  | none |  |
| vjepa2_pixel_copy | control |  | max_s1 |  | none |  |
| vjepa2_pixel_constant | control |  | max_s1 |  | runs/final_twins/constant_vjepa2.pt | 184aecd4579e878c47f1517509f61f252a720188a1c1e78328cb974cc334879c |
| vjepa2_pixel_untrained_seed0 | control |  | max_s1 | 0 | random |  |
| vjepa2_pixel_untrained_seed1 | control |  | max_s1 | 1 | random |  |
| vjepa2_pixel_untrained_seed2 | control |  | max_s1 | 2 | random |  |
| vjepa2_pixel_untrained_seed3 | control |  | max_s1 | 3 | random |  |
| vjepa2_pixel_untrained_seed4 | control |  | max_s1 | 4 | random |  |
| videomae_latent_seed0 | main | 7500 | max_s1 | 0 | runs/twins_videomae_step2/best_latent_low.pt | 3e570815e7affbf1894e6d270d7205f755fc73672c7d165e79178d5832fcf540 |
| videomae_latent_seed1 | main | 7500 | max_s1 | 1 | runs/twins_videomae_step2_seed1/chosen_latent_low.pt | 08cff5a0757048b2e163fee2220fce3bc595562868a1cc0e96e2bcb58ed05998 |
| videomae_latent_seed2 | main | 7500 | max_s1 | 2 | runs/twins_videomae_step2_seed2/chosen_latent_low.pt | 30b3d1e1e0aff96bdcf1faecffce4e2eaa7984ad3f020d8cd54d6354ddc1f82e |
| videomae_latent_average | control |  | max_s1 |  | none |  |
| videomae_latent_copy | control |  | max_s1 |  | none |  |
| videomae_latent_constant | control |  | max_s1 |  | runs/final_twins/constant_videomae.pt | d8cbce742b84aab95e0a9623670b1061bdbfaabdb8178147611ff74d8f60f9d6 |
| videomae_latent_untrained_seed0 | control |  | max_s1 | 0 | random |  |
| videomae_latent_untrained_seed1 | control |  | max_s1 | 1 | random |  |
| videomae_latent_untrained_seed2 | control |  | max_s1 | 2 | random |  |
| videomae_latent_untrained_seed3 | control |  | max_s1 | 3 | random |  |
| videomae_latent_untrained_seed4 | control |  | max_s1 | 4 | random |  |
| videomae_pixel_seed0 | main | 6750 | max_s1 | 0 | runs/twins_videomae_step2/best_pixel_low.pt | 61b01412d98fbe593feb3ddff5650aa29ae68db7a4217e3e070fc1303ecf5ff8 |
| videomae_pixel_seed1 | main | 6750 | max_s1 | 1 | runs/twins_videomae_step2_seed1/chosen_pixel_low.pt | e3248fdd1c4176ae359f0c851fdaa7452532c126a80b5cb5c65047aa81bc6444 |
| videomae_pixel_seed2 | main | 6750 | max_s1 | 2 | runs/twins_videomae_step2_seed2/chosen_pixel_low.pt | 80d04d22fa01021bbd6a2761516d776304c4397e000a8b33af0f40188245776b |
| videomae_pixel_average | control |  | max_s1 |  | none |  |
| videomae_pixel_copy | control |  | max_s1 |  | none |  |
| videomae_pixel_constant | control |  | max_s1 |  | runs/final_twins/constant_videomae.pt | d8cbce742b84aab95e0a9623670b1061bdbfaabdb8178147611ff74d8f60f9d6 |
| videomae_pixel_untrained_seed0 | control |  | max_s1 | 0 | random |  |
| videomae_pixel_untrained_seed1 | control |  | max_s1 | 1 | random |  |
| videomae_pixel_untrained_seed2 | control |  | max_s1 | 2 | random |  |
| videomae_pixel_untrained_seed3 | control |  | max_s1 | 3 | random |  |
| videomae_pixel_untrained_seed4 | control |  | max_s1 | 4 | random |  |

| frozen encoder | weights | sha256 |
|---|---|---|
| V-JEPA 2 ViT-L | checkpoints/vjepa2_vitl.pt | 2d0b0c17471f5c37f4c15351e1347a1a8b2a05d26813aef5c349282d7dc217ce |
| VideoMAE ViT-L | checkpoints/videomae_large.safetensors | 243706355bfd0f9399af7121df22a6d75286d5e03eaf820cad5b6c5570b3efe3 |
