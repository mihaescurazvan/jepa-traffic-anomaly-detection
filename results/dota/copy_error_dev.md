Normal frames of the DoTA development split, 224 x 224 pixels, windows of 4 frames. Pixels normalised for every 14 x 14 patch and channel, mean squared error; 1.00 is the error of a constant prediction, the mean of the patch, and 2.00 that of two unrelated patches. Mean over the windows of a clip, then over the clips, with 95% bootstrap intervals over the clips (n = 1000).

## Windows and clips

| step | seconds predicted | fit windows | fit clips, of 2947 | dev normal windows | dev clips, of 327 | dev normal frames without a score |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1 | 104,977 | 2,932 | 11,218 | 324 | 8.0% |
| 2 | 0.2 | 96,191 | 2,916 | 10,246 | 323 | 16.0% |
| 5 | 0.5 | 70,328 | 2,782 | 7,405 | 302 | 39.3% |
| 10 | 1.0 | 33,015 | 1,976 | 3,389 | 207 | 72.2% |

## All windows

| step | copy of the last frame | mean of the context | copy, absolute error | windows where the copy is worse than the constant |
|---:|---:|---:|---:|---:|
| 1 | 0.47 [0.45, 0.50] | 0.43 [0.41, 0.45] | 0.36 [0.35, 0.38] | 3% |
| 2 | 0.63 [0.60, 0.66] | 0.52 [0.50, 0.54] | 0.45 [0.43, 0.47] | 10% |
| 5 | 0.82 [0.79, 0.86] | 0.64 [0.61, 0.66] | 0.56 [0.54, 0.58] | 31% |
| 10 | 0.95 [0.91, 0.99] | 0.72 [0.68, 0.75] | 0.63 [0.60, 0.65] | 48% |

## The same predicted frames for every step (3,389 frames, 207 clips)

| step | copy of the last frame | mean of the context | copy, absolute error | windows where the copy is worse than the constant |
|---:|---:|---:|---:|---:|
| 1 | 0.48 [0.45, 0.52] | 0.44 [0.42, 0.47] | 0.37 [0.35, 0.39] | 2% |
| 2 | 0.64 [0.61, 0.69] | 0.54 [0.51, 0.57] | 0.46 [0.44, 0.49] | 11% |
| 5 | 0.83 [0.79, 0.88] | 0.65 [0.62, 0.68] | 0.57 [0.54, 0.59] | 32% |
| 10 | 0.95 [0.91, 0.99] | 0.72 [0.68, 0.75] | 0.63 [0.60, 0.65] | 48% |
