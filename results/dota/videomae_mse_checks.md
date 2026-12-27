# Checks of videomae

Normal frames of the development split, at most 4 windows of 16 frames per clip, 8 context frames. Error: mean squared difference per token, averaged over the clips. No AUC is computed. The rules were fixed before the run; those marked as added, after the first results of V-JEPA 2.

| Rule | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| no leak | pass | pass | pass |
| causal | pass | pass | pass |
| shuffled future | **fail** | **fail** | **fail** |
| better than copy | pass | pass | pass |
| better than the average (added) | **fail** | **fail** | **fail** |
| other moment (added) | pass | pass | too few clips |

| Data and largest changes | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| clips | 302 | 207 | 82 |
| windows | 1170 | 713 | 261 |
| source videos | 21 | 19 | 16 |
| clips, other moment | 100 | 22 | 7 |
| windows, other moment | 267 | 64 | 18 |
| context | 0 | 0 | 0 |
| prediction | 0 | 0 | 0 |
| context, masked after the encoder | 3.5 | 3.3 | 3.3 |
| until t | 0 | 0 | 0 |
| at t+1 | 0.049 | 0.042 | 0.034 |
| own task | 0.6469 | 0.6417 | 0.6460 |

context, prediction: change of the context tokens and of the prediction when all later frames are replaced; until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame t+1 changes. own task: mean squared error with 90% of the places hidden in all frames, as in the pre-training; 1 is the error of uniform cubes.

| Error, last tubelet | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.7682 | 0.8017 | 0.8114 |
| real, copy | 0.9102 | 1.0344 | 1.0844 |
| real, average | 0.6868 | 0.7564 | 0.7895 |
| shuffled frames, surprise | 0.7689 | 0.8040 | 0.8095 |
| shuffled frames, copy | 0.7977 | 0.9373 | 0.9851 |
| shuffled frames, average | 0.6216 | 0.6998 | 0.7248 |
| shuffled tubelets, surprise | 0.7566 | 0.7887 | 0.7935 |
| shuffled tubelets, copy | 0.7553 | 0.9025 | 0.9444 |
| shuffled tubelets, average | 0.5890 | 0.6648 | 0.6887 |
| other clip, surprise | 1.0397 | 1.0453 | 1.0679 |
| other clip, copy | 1.8535 | 1.8738 | 1.8960 |
| other clip, average | 1.5908 | 1.5560 | 1.5630 |
| other moment, surprise | 0.7975 | 0.8323 | 0.8388 |
| other moment, copy | 1.0843 | 1.2426 | 1.2234 |
| other moment, average | 0.8225 | 0.8971 | 0.8669 |

| Error, mean of the later tubelets | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.7037 | 0.7419 | 0.7533 |
| real, copy | 0.7914 | 0.9310 | 0.9819 |
| real, average | 0.6111 | 0.6862 | 0.7136 |
| shuffled frames, surprise | 0.7321 | 0.7749 | 0.7838 |
| shuffled frames, copy | 0.8077 | 0.9481 | 0.9976 |
| shuffled frames, average | 0.6288 | 0.7075 | 0.7319 |
| shuffled tubelets, surprise | 0.7192 | 0.7572 | 0.7687 |
| shuffled tubelets, copy | 0.7914 | 0.9310 | 0.9819 |
| shuffled tubelets, average | 0.6111 | 0.6862 | 0.7136 |
| other clip, surprise | 1.0982 | 1.0979 | 1.1146 |
| other clip, copy | 1.8528 | 1.8723 | 1.8902 |
| other clip, average | 1.5903 | 1.5544 | 1.5572 |
| other moment, surprise | 0.7898 | 0.8253 | 0.8369 |
| other moment, copy | 1.0760 | 1.2369 | 1.2361 |
| other moment, average | 0.8166 | 0.8934 | 0.8792 |

The rows of other moment hold only the clips that are long enough, so they are compared with the real future only through the paired differences below.

## Paired differences

Mean over the clips, 95% interval from a bootstrap over clips, share of clips with a positive difference. Changed futures: error with the changed future minus error with the real one.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1420 (+0.1081 to +0.1754), 75% | +0.2328 (+0.1923 to +0.2719), 82% | +0.2730 (+0.2017 to +0.3419), 85% |
| copy - surprise, mean | +0.0877 (+0.0573 to +0.1178), 72% | +0.1891 (+0.1508 to +0.2262), 81% | +0.2286 (+0.1639 to +0.2934), 82% |
| shuffled frames: surprise, last | +0.0007 (-0.0010 to +0.0025), 48% | +0.0023 (-0.0010 to +0.0059), 52% | -0.0018 (-0.0072 to +0.0039), 43% |
| shuffled frames: surprise, mean | +0.0284 (+0.0266 to +0.0305), 100% | +0.0330 (+0.0302 to +0.0361), 100% | +0.0305 (+0.0260 to +0.0350), 99% |
| shuffled frames: copy, last | -0.1126 (-0.1216 to -0.1039), 3% | -0.0971 (-0.1141 to -0.0802), 11% | -0.0993 (-0.1259 to -0.0702), 11% |
| shuffled frames: copy, mean | +0.0164 (+0.0142 to +0.0187), 88% | +0.0170 (+0.0133 to +0.0211), 83% | +0.0157 (+0.0098 to +0.0217), 85% |
| shuffled tubelets: surprise, last | -0.0116 (-0.0134 to -0.0099), 17% | -0.0129 (-0.0164 to -0.0096), 24% | -0.0179 (-0.0244 to -0.0116), 18% |
| shuffled tubelets: surprise, mean | +0.0155 (+0.0145 to +0.0165), 99% | +0.0153 (+0.0138 to +0.0167), 99% | +0.0154 (+0.0128 to +0.0182), 96% |
| shuffled tubelets: copy, last | -0.1549 (-0.1656 to -0.1438), 1% | -0.1320 (-0.1495 to -0.1139), 7% | -0.1400 (-0.1662 to -0.1134), 11% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.2715 (+0.2556 to +0.2875), 99% | +0.2436 (+0.2244 to +0.2627), 99% | +0.2565 (+0.2198 to +0.2942), 98% |
| other clip: surprise, mean | +0.3945 (+0.3781 to +0.4113), 100% | +0.3560 (+0.3356 to +0.3756), 100% | +0.3613 (+0.3225 to +0.4006), 100% |
| other clip: copy, last | +0.9433 (+0.9038 to +0.9829), 100% | +0.8394 (+0.7925 to +0.8873), 100% | +0.8116 (+0.7231 to +0.8989), 100% |
| other clip: copy, mean | +1.0615 (+1.0244 to +1.0982), 100% | +0.9413 (+0.8946 to +0.9885), 100% | +0.9082 (+0.8233 to +0.9902), 100% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1420 (+0.1069 to +0.1782), 75% | +0.2328 (+0.2034 to +0.2592), 82% | +0.2730 (+0.2255 to +0.3136), 85% |
| copy - surprise, mean | +0.0877 (+0.0566 to +0.1193), 72% | +0.1891 (+0.1574 to +0.2195), 81% | +0.2286 (+0.1787 to +0.2707), 82% |
| shuffled frames: surprise, last | +0.0007 (-0.0011 to +0.0025), 48% | +0.0023 (-0.0020 to +0.0062), 52% | -0.0018 (-0.0071 to +0.0052), 43% |
| shuffled frames: surprise, mean | +0.0284 (+0.0267 to +0.0304), 100% | +0.0330 (+0.0312 to +0.0347), 100% | +0.0305 (+0.0265 to +0.0346), 99% |
| shuffled frames: copy, last | -0.1126 (-0.1225 to -0.1032), 3% | -0.0971 (-0.1118 to -0.0805), 11% | -0.0993 (-0.1233 to -0.0732), 11% |
| shuffled frames: copy, mean | +0.0164 (+0.0151 to +0.0176), 88% | +0.0170 (+0.0139 to +0.0200), 83% | +0.0157 (+0.0079 to +0.0219), 85% |
| shuffled tubelets: surprise, last | -0.0116 (-0.0136 to -0.0095), 17% | -0.0129 (-0.0172 to -0.0093), 24% | -0.0179 (-0.0228 to -0.0132), 18% |
| shuffled tubelets: surprise, mean | +0.0155 (+0.0146 to +0.0164), 99% | +0.0153 (+0.0142 to +0.0163), 99% | +0.0154 (+0.0130 to +0.0178), 96% |
| shuffled tubelets: copy, last | -0.1549 (-0.1691 to -0.1416), 1% | -0.1320 (-0.1404 to -0.1236), 7% | -0.1400 (-0.1721 to -0.1118), 11% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.2715 (+0.2555 to +0.2852), 99% | +0.2436 (+0.2273 to +0.2628), 99% | +0.2565 (+0.2266 to +0.2890), 98% |
| other clip: surprise, mean | +0.3945 (+0.3789 to +0.4076), 100% | +0.3560 (+0.3393 to +0.3750), 100% | +0.3613 (+0.3288 to +0.3958), 100% |
| other clip: copy, last | +0.9433 (+0.8998 to +0.9834), 100% | +0.8394 (+0.8081 to +0.8712), 100% | +0.8116 (+0.7615 to +0.8682), 100% |
| other clip: copy, mean | +1.0615 (+1.0234 to +1.0986), 100% | +0.9413 (+0.9064 to +0.9770), 100% | +0.9082 (+0.8556 to +0.9675), 100% |

| Only the clips available at every step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1063 (+0.0439 to +0.1690), 70% | +0.2122 (+0.1469 to +0.2756), 79% | +0.2730 (+0.2017 to +0.3419), 85% |
| copy - surprise, mean | +0.0570 (-0.0005 to +0.1150), 67% | +0.1673 (+0.1059 to +0.2288), 77% | +0.2286 (+0.1639 to +0.2934), 82% |
| shuffled frames: surprise, last | +0.0006 (-0.0020 to +0.0033), 46% | +0.0018 (-0.0014 to +0.0053), 49% | -0.0018 (-0.0072 to +0.0039), 43% |
| shuffled frames: surprise, mean | +0.0249 (+0.0218 to +0.0283), 100% | +0.0286 (+0.0249 to +0.0323), 99% | +0.0305 (+0.0260 to +0.0350), 99% |
| shuffled frames: copy, last | -0.1077 (-0.1227 to -0.0937), 1% | -0.1043 (-0.1218 to -0.0884), 7% | -0.0993 (-0.1259 to -0.0702), 11% |
| shuffled frames: copy, mean | +0.0155 (+0.0125 to +0.0188), 88% | +0.0132 (+0.0094 to +0.0174), 79% | +0.0157 (+0.0098 to +0.0217), 85% |
| shuffled tubelets: surprise, last | -0.0099 (-0.0124 to -0.0073), 20% | -0.0131 (-0.0166 to -0.0096), 18% | -0.0179 (-0.0244 to -0.0116), 18% |
| shuffled tubelets: surprise, mean | +0.0136 (+0.0118 to +0.0155), 98% | +0.0156 (+0.0134 to +0.0177), 99% | +0.0154 (+0.0128 to +0.0182), 96% |
| shuffled tubelets: copy, last | -0.1566 (-0.1741 to -0.1389), 0% | -0.1444 (-0.1629 to -0.1256), 4% | -0.1400 (-0.1662 to -0.1134), 11% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.2814 (+0.2521 to +0.3108), 100% | +0.2601 (+0.2280 to +0.2925), 100% | +0.2565 (+0.2198 to +0.2942), 98% |
| other clip: surprise, mean | +0.4076 (+0.3776 to +0.4376), 100% | +0.3731 (+0.3400 to +0.4067), 100% | +0.3613 (+0.3225 to +0.4006), 100% |
| other clip: copy, last | +0.9873 (+0.9107 to +1.0605), 100% | +0.8741 (+0.7953 to +0.9486), 100% | +0.8116 (+0.7231 to +0.8989), 100% |
| other clip: copy, mean | +1.1016 (+1.0288 to +1.1721), 100% | +0.9775 (+0.9019 to +1.0491), 100% | +0.9082 (+0.8233 to +0.9902), 100% |

## Controls added after the first results

average: the mean of the context tubelets at the same place, without the future. other moment: the later frames are replaced with consecutive normal frames of the same clip, at least 20 frames from every frame of the window. A verdict needs at least 20 clips.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | -0.0814 (-0.1033 to -0.0593), 35% | -0.0452 (-0.0703 to -0.0197), 46% | -0.0218 (-0.0680 to +0.0226), 50% |
| average - surprise, mean | -0.0926 (-0.1124 to -0.0725), 30% | -0.0557 (-0.0796 to -0.0333), 43% | -0.0397 (-0.0805 to -0.0003), 44% |
| other moment: surprise, last | +0.0380 (+0.0326 to +0.0439), 94% | +0.0311 (+0.0171 to +0.0463), 82% | +0.0097 (-0.0156 to +0.0436), 43% |
| other moment: surprise, mean | +0.0951 (+0.0852 to +0.1061), 99% | +0.0822 (+0.0628 to +0.1058), 100% | +0.0800 (+0.0311 to +0.1475), 100% |
| other moment: copy, last | +0.2153 (+0.1860 to +0.2477), 96% | +0.1813 (+0.1048 to +0.2676), 86% | +0.1695 (+0.0298 to +0.3278), 71% |
| other moment: copy, mean | +0.3224 (+0.2885 to +0.3587), 100% | +0.2816 (+0.1968 to +0.3762), 100% | +0.2882 (+0.1084 to +0.4991), 100% |
| other moment: average, last | +0.1617 (+0.1356 to +0.1910), 93% | +0.1278 (+0.0653 to +0.2013), 86% | +0.1007 (-0.0135 to +0.2475), 71% |
| other moment: average, mean | +0.2331 (+0.2040 to +0.2648), 98% | +0.1868 (+0.1200 to +0.2691), 100% | +0.1834 (+0.0383 to +0.3750), 86% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | -0.0814 (-0.1049 to -0.0575), 35% | -0.0452 (-0.0625 to -0.0283), 46% | -0.0218 (-0.0489 to +0.0033), 50% |
| average - surprise, mean | -0.0926 (-0.1139 to -0.0716), 30% | -0.0557 (-0.0734 to -0.0389), 43% | -0.0397 (-0.0665 to -0.0143), 44% |
| other moment: surprise, last | +0.0380 (+0.0332 to +0.0429), 94% | +0.0311 (+0.0173 to +0.0448), 82% | +0.0097 (-0.0155 to +0.0475), 43% |
| other moment: surprise, mean | +0.0951 (+0.0848 to +0.1059), 99% | +0.0822 (+0.0599 to +0.1036), 100% | +0.0800 (+0.0313 to +0.1631), 100% |
| other moment: copy, last | +0.2153 (+0.1795 to +0.2511), 96% | +0.1813 (+0.1202 to +0.2557), 86% | +0.1695 (+0.0327 to +0.3595), 71% |
| other moment: copy, mean | +0.3224 (+0.2800 to +0.3664), 100% | +0.2816 (+0.2111 to +0.3577), 100% | +0.2882 (+0.1108 to +0.5401), 100% |
| other moment: average, last | +0.1617 (+0.1315 to +0.1926), 93% | +0.1278 (+0.0721 to +0.2006), 86% | +0.1007 (-0.0120 to +0.2725), 71% |
| other moment: average, mean | +0.2331 (+0.1989 to +0.2677), 98% | +0.1868 (+0.1266 to +0.2585), 100% | +0.1834 (+0.0403 to +0.4073), 86% |

## Analyses made after the first results

They have no role in the verdict.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| shuffled frames: increase of surprise - increase of copy, last | +0.1133 (+0.1049 to +0.1222), 99% | +0.0994 (+0.0827 to +0.1159), 91% | +0.0974 (+0.0683 to +0.1251), 89% |
| shuffled frames: increase of surprise - increase of copy, mean | +0.0120 (+0.0101 to +0.0140), 80% | +0.0160 (+0.0124 to +0.0196), 78% | +0.0148 (+0.0086 to +0.0217), 74% |
| shuffled tubelets: increase of surprise - increase of copy, last | +0.1433 (+0.1330 to +0.1536), 99% | +0.1191 (+0.1006 to +0.1359), 93% | +0.1221 (+0.0987 to +0.1457), 88% |
| shuffled tubelets: increase of surprise - increase of copy, mean | +0.0155 (+0.0145 to +0.0165), 99% | +0.0153 (+0.0138 to +0.0167), 99% | +0.0154 (+0.0128 to +0.0182), 96% |
| other moment: increase of surprise - increase of copy, last | -0.1773 (-0.2059 to -0.1515), 6% | -0.1502 (-0.2247 to -0.0835), 14% | -0.1598 (-0.2870 to -0.0433), 14% |
| other moment: increase of surprise - increase of copy, mean | -0.2273 (-0.2563 to -0.2000), 1% | -0.1993 (-0.2713 to -0.1325), 5% | -0.2082 (-0.3540 to -0.0751), 0% |
| shuffled frames: increase of surprise - increase of average, last | +0.0659 (+0.0607 to +0.0711), 97% | +0.0590 (+0.0491 to +0.0697), 87% | +0.0629 (+0.0455 to +0.0807), 84% |
| shuffled frames: increase of surprise - increase of average, mean | +0.0108 (+0.0092 to +0.0122), 85% | +0.0118 (+0.0093 to +0.0144), 78% | +0.0122 (+0.0072 to +0.0179), 73% |
| shuffled tubelets: increase of surprise - increase of average, last | +0.0861 (+0.0799 to +0.0928), 97% | +0.0787 (+0.0684 to +0.0894), 91% | +0.0830 (+0.0645 to +0.1019), 88% |
| shuffled tubelets: increase of surprise - increase of average, mean | +0.0155 (+0.0145 to +0.0165), 99% | +0.0153 (+0.0138 to +0.0167), 99% | +0.0154 (+0.0128 to +0.0182), 96% |
| other moment: increase of surprise - increase of average, last | -0.1237 (-0.1488 to -0.1017), 11% | -0.0968 (-0.1604 to -0.0445), 27% | -0.0910 (-0.2051 to +0.0021), 29% |
| other moment: increase of surprise - increase of average, mean | -0.1380 (-0.1632 to -0.1153), 3% | -0.1046 (-0.1662 to -0.0530), 27% | -0.1033 (-0.2297 to -0.0041), 29% |
| copy on the real future - surprise on another clip, last | -0.1295 (-0.1735 to -0.0872), 38% | -0.0108 (-0.0618 to +0.0395), 56% | +0.0165 (-0.0762 to +0.1090), 57% |
| copy on the real future - surprise on another clip, mean | -0.3069 (-0.3481 to -0.2666), 18% | -0.1669 (-0.2182 to -0.1159), 39% | -0.1327 (-0.2233 to -0.0378), 48% |
| shuffled tubelets, pair 1 in the last place: surprise, last | -0.0154 (-0.0191 to -0.0121), 23% | -0.0184 (-0.0253 to -0.0113), 22% | -0.0258 (-0.0364 to -0.0155), 21% |
| shuffled tubelets, pair 2 in the last place: surprise, last | -0.0138 (-0.0168 to -0.0110), 19% | -0.0164 (-0.0215 to -0.0113), 28% | -0.0212 (-0.0317 to -0.0114), 28% |
| shuffled tubelets, pair 3 in the last place: surprise, last | -0.0058 (-0.0075 to -0.0041), 29% | -0.0057 (-0.0104 to -0.0010), 35% | -0.0096 (-0.0168 to -0.0035), 38% |
| shuffled tubelets, pair 1 in the last place: copy, last | -0.2780 (-0.2963 to -0.2589), 0% | -0.2405 (-0.2668 to -0.2131), 4% | -0.2241 (-0.2709 to -0.1766), 9% |
| shuffled tubelets, pair 2 in the last place: copy, last | -0.1409 (-0.1538 to -0.1286), 4% | -0.1302 (-0.1476 to -0.1142), 9% | -0.1318 (-0.1770 to -0.0914), 15% |
| shuffled tubelets, pair 3 in the last place: copy, last | -0.0585 (-0.0674 to -0.0499), 12% | -0.0427 (-0.0583 to -0.0256), 15% | -0.0719 (-0.1031 to -0.0439), 17% |

## Error by distance in the future

| Step | Later frames | Until | surprise | copy | average | surprise, shuffled frames | copy - surprise | average - surprise |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1-2 | 0.2 s | 0.6064 | 0.6310 | 0.5171 | 0.6852 | +0.0246 (-0.0027 to +0.0507), 61% | -0.0893 (-0.1072 to -0.0715), 27% |
| 1 | 3-4 | 0.4 s | 0.6948 | 0.7742 | 0.5950 | 0.7178 | +0.0794 (+0.0499 to +0.1097), 72% | -0.0998 (-0.1193 to -0.0803), 26% |
| 1 | 5-6 | 0.6 s | 0.7454 | 0.8500 | 0.6456 | 0.7565 | +0.1046 (+0.0730 to +0.1371), 72% | -0.0998 (-0.1209 to -0.0784), 29% |
| 1 | 7-8 | 0.8 s | 0.7682 | 0.9102 | 0.6868 | 0.7689 | +0.1420 (+0.1081 to +0.1754), 75% | -0.0814 (-0.1033 to -0.0593), 35% |
| 2 | 1-2 | 0.4 s | 0.6510 | 0.7877 | 0.6027 | 0.7384 | +0.1367 (+0.0998 to +0.1720), 74% | -0.0483 (-0.0714 to -0.0269), 43% |
| 2 | 3-4 | 0.8 s | 0.7337 | 0.9096 | 0.6671 | 0.7644 | +0.1759 (+0.1374 to +0.2141), 80% | -0.0666 (-0.0900 to -0.0447), 40% |
| 2 | 5-6 | 1.2 s | 0.7813 | 0.9924 | 0.7186 | 0.7930 | +0.2110 (+0.1701 to +0.2512), 81% | -0.0627 (-0.0881 to -0.0379), 42% |
| 2 | 7-8 | 1.6 s | 0.8017 | 1.0344 | 0.7564 | 0.8040 | +0.2328 (+0.1923 to +0.2719), 82% | -0.0452 (-0.0703 to -0.0197), 46% |
| 3 | 1-2 | 0.6 s | 0.6696 | 0.8490 | 0.6290 | 0.7518 | +0.1795 (+0.1205 to +0.2414), 78% | -0.0406 (-0.0750 to -0.0066), 41% |
| 3 | 3-4 | 1.2 s | 0.7436 | 0.9693 | 0.6943 | 0.7744 | +0.2256 (+0.1603 to +0.2936), 82% | -0.0494 (-0.0908 to -0.0093), 43% |
| 3 | 5-6 | 1.8 s | 0.7887 | 1.0251 | 0.7416 | 0.7992 | +0.2364 (+0.1664 to +0.3052), 78% | -0.0471 (-0.0927 to -0.0021), 45% |
| 3 | 7-8 | 2.4 s | 0.8114 | 1.0844 | 0.7895 | 0.8095 | +0.2730 (+0.2017 to +0.3419), 85% | -0.0218 (-0.0680 to +0.0226), 50% |

- shuffled frames: later frames in a random order.
- shuffled tubelets: pairs of later frames in a random order.
- other clip: later frames of another clip.
- copy: the target of the last context tubelet, without the future.
