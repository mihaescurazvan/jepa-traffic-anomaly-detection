# Checks of videomae

Normal frames of the development split, at most 4 windows of 16 frames per clip, 8 context frames. Error: mean absolute difference per token, averaged over the clips. No AUC is computed. The rules were fixed before the run; those marked as added, after the first results of V-JEPA 2.

| Rule | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| no leak | pass | pass | pass |
| causal | pass | pass | pass |
| shuffled future | **fail** | pass | pass |
| better than copy | **fail** | **fail** | **fail** |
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
| at t+1 | 0.051 | 0.054 | 0.043 |
| own task | 0.6469 | 0.6417 | 0.6460 |

context, prediction: change of the context tokens and of the prediction when all later frames are replaced; until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame t+1 changes. own task: mean squared error with 90% of the places hidden in all frames, as in the pre-training; 1 is the error of uniform cubes.

| Error, last tubelet | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.6482 | 0.6666 | 0.6735 |
| real, copy | 0.5933 | 0.6592 | 0.6855 |
| real, average | 0.5306 | 0.5767 | 0.5970 |
| shuffled frames, surprise | 0.6493 | 0.6714 | 0.6777 |
| shuffled frames, copy | 0.5349 | 0.6122 | 0.6387 |
| shuffled frames, average | 0.4971 | 0.5511 | 0.5686 |
| shuffled tubelets, surprise | 0.6424 | 0.6599 | 0.6649 |
| shuffled tubelets, copy | 0.5106 | 0.5898 | 0.6162 |
| shuffled tubelets, average | 0.4778 | 0.5280 | 0.5453 |
| other clip, surprise | 0.7796 | 0.7829 | 0.7953 |
| other clip, copy | 1.0400 | 1.0475 | 1.0582 |
| other clip, average | 0.9644 | 0.9550 | 0.9599 |
| other moment, surprise | 0.6657 | 0.6916 | 0.6895 |
| other moment, copy | 0.6871 | 0.7733 | 0.7580 |
| other moment, average | 0.6027 | 0.6606 | 0.6420 |

| Error, mean of the later tubelets | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.6093 | 0.6315 | 0.6394 |
| real, copy | 0.5294 | 0.6051 | 0.6334 |
| real, average | 0.4895 | 0.5396 | 0.5577 |
| shuffled frames, surprise | 0.6249 | 0.6520 | 0.6591 |
| shuffled frames, copy | 0.5406 | 0.6181 | 0.6450 |
| shuffled frames, average | 0.5012 | 0.5554 | 0.5718 |
| shuffled tubelets, surprise | 0.6170 | 0.6389 | 0.6469 |
| shuffled tubelets, copy | 0.5294 | 0.6051 | 0.6334 |
| shuffled tubelets, average | 0.4895 | 0.5396 | 0.5577 |
| other clip, surprise | 0.8001 | 0.8024 | 0.8116 |
| other clip, copy | 1.0395 | 1.0473 | 1.0563 |
| other clip, average | 0.9639 | 0.9549 | 0.9582 |
| other moment, surprise | 0.6552 | 0.6795 | 0.6835 |
| other moment, copy | 0.6835 | 0.7694 | 0.7640 |
| other moment, average | 0.6002 | 0.6571 | 0.6492 |

The rows of other moment hold only the clips that are long enough, so they are compared with the real future only through the paired differences below.

## Paired differences

Mean over the clips, 95% interval from a bootstrap over clips, share of clips with a positive difference. Changed futures: error with the changed future minus error with the real one.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | -0.0548 (-0.0722 to -0.0375), 40% | -0.0074 (-0.0279 to +0.0129), 57% | +0.0120 (-0.0230 to +0.0465), 65% |
| copy - surprise, mean | -0.0800 (-0.0964 to -0.0634), 31% | -0.0263 (-0.0461 to -0.0069), 53% | -0.0060 (-0.0387 to +0.0266), 60% |
| shuffled frames: surprise, last | +0.0011 (-0.0003 to +0.0025), 42% | +0.0048 (+0.0023 to +0.0075), 62% | +0.0042 (+0.0007 to +0.0081), 55% |
| shuffled frames: surprise, mean | +0.0155 (+0.0143 to +0.0169), 100% | +0.0205 (+0.0183 to +0.0229), 100% | +0.0197 (+0.0165 to +0.0234), 99% |
| shuffled frames: copy, last | -0.0585 (-0.0627 to -0.0543), 2% | -0.0471 (-0.0550 to -0.0391), 11% | -0.0468 (-0.0590 to -0.0333), 11% |
| shuffled frames: copy, mean | +0.0112 (+0.0099 to +0.0126), 93% | +0.0129 (+0.0109 to +0.0151), 88% | +0.0116 (+0.0086 to +0.0150), 88% |
| shuffled tubelets: surprise, last | -0.0058 (-0.0070 to -0.0047), 20% | -0.0067 (-0.0091 to -0.0045), 28% | -0.0086 (-0.0125 to -0.0051), 29% |
| shuffled tubelets: surprise, mean | +0.0077 (+0.0072 to +0.0082), 99% | +0.0074 (+0.0067 to +0.0082), 98% | +0.0075 (+0.0062 to +0.0089), 96% |
| shuffled tubelets: copy, last | -0.0827 (-0.0878 to -0.0776), 1% | -0.0694 (-0.0778 to -0.0607), 6% | -0.0693 (-0.0817 to -0.0566), 10% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.1314 (+0.1231 to +0.1399), 98% | +0.1164 (+0.1065 to +0.1262), 98% | +0.1219 (+0.1025 to +0.1415), 96% |
| other clip: surprise, mean | +0.1908 (+0.1823 to +0.1991), 99% | +0.1709 (+0.1603 to +0.1809), 100% | +0.1722 (+0.1533 to +0.1918), 100% |
| other clip: copy, last | +0.4466 (+0.4264 to +0.4672), 100% | +0.3883 (+0.3643 to +0.4124), 100% | +0.3727 (+0.3309 to +0.4159), 100% |
| other clip: copy, mean | +0.5101 (+0.4908 to +0.5298), 100% | +0.4422 (+0.4179 to +0.4659), 100% | +0.4230 (+0.3803 to +0.4648), 100% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | -0.0548 (-0.0724 to -0.0372), 40% | -0.0074 (-0.0235 to +0.0072), 57% | +0.0120 (-0.0112 to +0.0314), 65% |
| copy - surprise, mean | -0.0800 (-0.0961 to -0.0637), 31% | -0.0263 (-0.0440 to -0.0105), 53% | -0.0060 (-0.0310 to +0.0148), 60% |
| shuffled frames: surprise, last | +0.0011 (-0.0004 to +0.0025), 42% | +0.0048 (+0.0017 to +0.0074), 62% | +0.0042 (+0.0009 to +0.0086), 55% |
| shuffled frames: surprise, mean | +0.0155 (+0.0146 to +0.0166), 100% | +0.0205 (+0.0195 to +0.0215), 100% | +0.0197 (+0.0170 to +0.0229), 99% |
| shuffled frames: copy, last | -0.0585 (-0.0626 to -0.0546), 2% | -0.0471 (-0.0541 to -0.0395), 11% | -0.0468 (-0.0580 to -0.0348), 11% |
| shuffled frames: copy, mean | +0.0112 (+0.0103 to +0.0122), 93% | +0.0129 (+0.0113 to +0.0144), 88% | +0.0116 (+0.0078 to +0.0150), 88% |
| shuffled tubelets: surprise, last | -0.0058 (-0.0072 to -0.0044), 20% | -0.0067 (-0.0096 to -0.0046), 28% | -0.0086 (-0.0108 to -0.0064), 29% |
| shuffled tubelets: surprise, mean | +0.0077 (+0.0072 to +0.0081), 99% | +0.0074 (+0.0069 to +0.0080), 98% | +0.0075 (+0.0063 to +0.0087), 96% |
| shuffled tubelets: copy, last | -0.0827 (-0.0895 to -0.0762), 1% | -0.0694 (-0.0743 to -0.0649), 6% | -0.0693 (-0.0853 to -0.0553), 10% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.1314 (+0.1218 to +0.1396), 98% | +0.1164 (+0.1074 to +0.1259), 98% | +0.1219 (+0.1038 to +0.1417), 96% |
| other clip: surprise, mean | +0.1908 (+0.1811 to +0.1987), 99% | +0.1709 (+0.1613 to +0.1807), 100% | +0.1722 (+0.1529 to +0.1928), 100% |
| other clip: copy, last | +0.4466 (+0.4248 to +0.4674), 100% | +0.3883 (+0.3714 to +0.4054), 100% | +0.3727 (+0.3457 to +0.4039), 100% |
| other clip: copy, mean | +0.5101 (+0.4896 to +0.5291), 100% | +0.4422 (+0.4232 to +0.4625), 100% | +0.4230 (+0.3935 to +0.4577), 100% |

| Only the clips available at every step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | -0.0711 (-0.1053 to -0.0379), 37% | -0.0175 (-0.0523 to +0.0146), 54% | +0.0120 (-0.0230 to +0.0465), 65% |
| copy - surprise, mean | -0.0943 (-0.1267 to -0.0629), 29% | -0.0364 (-0.0688 to -0.0047), 51% | -0.0060 (-0.0387 to +0.0266), 60% |
| shuffled frames: surprise, last | +0.0009 (-0.0010 to +0.0030), 43% | +0.0039 (+0.0013 to +0.0066), 63% | +0.0042 (+0.0007 to +0.0081), 55% |
| shuffled frames: surprise, mean | +0.0134 (+0.0114 to +0.0156), 100% | +0.0172 (+0.0146 to +0.0200), 99% | +0.0197 (+0.0165 to +0.0234), 99% |
| shuffled frames: copy, last | -0.0570 (-0.0642 to -0.0502), 1% | -0.0503 (-0.0588 to -0.0424), 6% | -0.0468 (-0.0590 to -0.0333), 11% |
| shuffled frames: copy, mean | +0.0102 (+0.0083 to +0.0123), 93% | +0.0104 (+0.0081 to +0.0128), 87% | +0.0116 (+0.0086 to +0.0150), 88% |
| shuffled tubelets: surprise, last | -0.0048 (-0.0064 to -0.0030), 24% | -0.0068 (-0.0092 to -0.0045), 27% | -0.0086 (-0.0125 to -0.0051), 29% |
| shuffled tubelets: surprise, mean | +0.0068 (+0.0059 to +0.0077), 98% | +0.0076 (+0.0066 to +0.0087), 99% | +0.0075 (+0.0062 to +0.0089), 96% |
| shuffled tubelets: copy, last | -0.0843 (-0.0924 to -0.0761), 0% | -0.0749 (-0.0836 to -0.0660), 2% | -0.0693 (-0.0817 to -0.0566), 10% |
| shuffled tubelets: copy, mean | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% | +0.0000 (+0.0000 to +0.0000), 0% |
| other clip: surprise, last | +0.1343 (+0.1190 to +0.1500), 100% | +0.1227 (+0.1062 to +0.1400), 99% | +0.1219 (+0.1025 to +0.1415), 96% |
| other clip: surprise, mean | +0.1943 (+0.1786 to +0.2098), 100% | +0.1779 (+0.1615 to +0.1945), 100% | +0.1722 (+0.1533 to +0.1918), 100% |
| other clip: copy, last | +0.4654 (+0.4259 to +0.5045), 100% | +0.4054 (+0.3652 to +0.4456), 100% | +0.3727 (+0.3309 to +0.4159), 100% |
| other clip: copy, mean | +0.5271 (+0.4882 to +0.5642), 100% | +0.4595 (+0.4204 to +0.4994), 100% | +0.4230 (+0.3803 to +0.4648), 100% |

## Controls added after the first results

average: the mean of the context tubelets at the same place, without the future. other moment: the later frames are replaced with consecutive normal frames of the same clip, at least 20 frames from every frame of the window. A verdict needs at least 20 clips.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | -0.1175 (-0.1318 to -0.1033), 12% | -0.0898 (-0.1059 to -0.0741), 20% | -0.0764 (-0.1047 to -0.0497), 29% |
| average - surprise, mean | -0.1199 (-0.1332 to -0.1063), 9% | -0.0918 (-0.1073 to -0.0767), 17% | -0.0817 (-0.1077 to -0.0571), 26% |
| other moment: surprise, last | +0.0181 (+0.0154 to +0.0213), 92% | +0.0143 (+0.0068 to +0.0227), 77% | +0.0007 (-0.0149 to +0.0179), 43% |
| other moment: surprise, mean | +0.0464 (+0.0417 to +0.0517), 100% | +0.0392 (+0.0300 to +0.0503), 100% | +0.0380 (+0.0161 to +0.0693), 100% |
| other moment: copy, last | +0.1091 (+0.0954 to +0.1240), 98% | +0.0915 (+0.0554 to +0.1327), 86% | +0.0807 (+0.0120 to +0.1596), 86% |
| other moment: copy, mean | +0.1680 (+0.1523 to +0.1850), 100% | +0.1432 (+0.1023 to +0.1892), 100% | +0.1418 (+0.0530 to +0.2470), 100% |
| other moment: average, last | +0.0833 (+0.0707 to +0.0974), 93% | +0.0652 (+0.0343 to +0.1016), 82% | +0.0474 (-0.0094 to +0.1217), 57% |
| other moment: average, mean | +0.1227 (+0.1086 to +0.1380), 98% | +0.0969 (+0.0629 to +0.1370), 95% | +0.0925 (+0.0194 to +0.1880), 86% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | -0.1175 (-0.1319 to -0.1033), 12% | -0.0898 (-0.1017 to -0.0786), 20% | -0.0764 (-0.0922 to -0.0628), 29% |
| average - surprise, mean | -0.1199 (-0.1334 to -0.1066), 9% | -0.0918 (-0.1049 to -0.0802), 17% | -0.0817 (-0.0986 to -0.0663), 26% |
| other moment: surprise, last | +0.0181 (+0.0156 to +0.0205), 92% | +0.0143 (+0.0070 to +0.0227), 77% | +0.0007 (-0.0152 to +0.0190), 43% |
| other moment: surprise, mean | +0.0464 (+0.0414 to +0.0515), 100% | +0.0392 (+0.0289 to +0.0496), 100% | +0.0380 (+0.0160 to +0.0756), 100% |
| other moment: copy, last | +0.1091 (+0.0909 to +0.1282), 98% | +0.0915 (+0.0628 to +0.1282), 86% | +0.0807 (+0.0105 to +0.1764), 86% |
| other moment: copy, mean | +0.1680 (+0.1461 to +0.1917), 100% | +0.1432 (+0.1088 to +0.1830), 100% | +0.1418 (+0.0553 to +0.2647), 100% |
| other moment: average, last | +0.0833 (+0.0670 to +0.0999), 93% | +0.0652 (+0.0368 to +0.1025), 82% | +0.0474 (-0.0082 to +0.1356), 57% |
| other moment: average, mean | +0.1227 (+0.1048 to +0.1410), 98% | +0.0969 (+0.0665 to +0.1344), 95% | +0.0925 (+0.0208 to +0.2044), 86% |

## Analyses made after the first results

They have no role in the verdict.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| shuffled frames: increase of surprise - increase of copy, last | +0.0596 (+0.0558 to +0.0635), 100% | +0.0519 (+0.0441 to +0.0597), 93% | +0.0510 (+0.0379 to +0.0633), 91% |
| shuffled frames: increase of surprise - increase of copy, mean | +0.0043 (+0.0034 to +0.0052), 72% | +0.0076 (+0.0056 to +0.0098), 74% | +0.0081 (+0.0052 to +0.0115), 73% |
| shuffled tubelets: increase of surprise - increase of copy, last | +0.0769 (+0.0722 to +0.0815), 99% | +0.0627 (+0.0539 to +0.0709), 94% | +0.0606 (+0.0493 to +0.0720), 89% |
| shuffled tubelets: increase of surprise - increase of copy, mean | +0.0077 (+0.0072 to +0.0082), 99% | +0.0074 (+0.0067 to +0.0082), 98% | +0.0075 (+0.0062 to +0.0089), 96% |
| other moment: increase of surprise - increase of copy, last | -0.0909 (-0.1044 to -0.0786), 4% | -0.0772 (-0.1131 to -0.0454), 9% | -0.0800 (-0.1432 to -0.0225), 14% |
| other moment: increase of surprise - increase of copy, mean | -0.1216 (-0.1357 to -0.1085), 0% | -0.1040 (-0.1403 to -0.0711), 5% | -0.1038 (-0.1797 to -0.0367), 0% |
| shuffled frames: increase of surprise - increase of average, last | +0.0346 (+0.0319 to +0.0373), 97% | +0.0305 (+0.0255 to +0.0359), 88% | +0.0326 (+0.0235 to +0.0417), 85% |
| shuffled frames: increase of surprise - increase of average, mean | +0.0038 (+0.0030 to +0.0046), 70% | +0.0048 (+0.0034 to +0.0063), 71% | +0.0055 (+0.0029 to +0.0084), 73% |
| shuffled tubelets: increase of surprise - increase of average, last | +0.0471 (+0.0440 to +0.0503), 98% | +0.0420 (+0.0369 to +0.0475), 93% | +0.0431 (+0.0336 to +0.0532), 89% |
| shuffled tubelets: increase of surprise - increase of average, mean | +0.0077 (+0.0072 to +0.0082), 99% | +0.0074 (+0.0067 to +0.0082), 98% | +0.0075 (+0.0062 to +0.0089), 96% |
| other moment: increase of surprise - increase of average, last | -0.0651 (-0.0775 to -0.0539), 9% | -0.0509 (-0.0829 to -0.0248), 23% | -0.0467 (-0.1064 to +0.0010), 29% |
| other moment: increase of surprise - increase of average, mean | -0.0763 (-0.0890 to -0.0646), 4% | -0.0577 (-0.0891 to -0.0315), 18% | -0.0545 (-0.1207 to -0.0031), 43% |
| copy on the real future - surprise on another clip, last | -0.1863 (-0.2086 to -0.1645), 13% | -0.1237 (-0.1490 to -0.0991), 31% | -0.1099 (-0.1565 to -0.0647), 34% |
| copy on the real future - surprise on another clip, mean | -0.2707 (-0.2921 to -0.2493), 4% | -0.1972 (-0.2226 to -0.1717), 10% | -0.1782 (-0.2241 to -0.1320), 21% |
| shuffled tubelets, pair 1 in the last place: surprise, last | -0.0083 (-0.0108 to -0.0060), 26% | -0.0086 (-0.0128 to -0.0044), 30% | -0.0108 (-0.0192 to -0.0034), 39% |
| shuffled tubelets, pair 2 in the last place: surprise, last | -0.0061 (-0.0079 to -0.0044), 25% | -0.0093 (-0.0128 to -0.0061), 28% | -0.0106 (-0.0165 to -0.0049), 34% |
| shuffled tubelets, pair 3 in the last place: surprise, last | -0.0027 (-0.0039 to -0.0015), 32% | -0.0038 (-0.0067 to -0.0009), 35% | -0.0068 (-0.0116 to -0.0030), 36% |
| shuffled tubelets, pair 1 in the last place: copy, last | -0.1525 (-0.1612 to -0.1439), 0% | -0.1251 (-0.1375 to -0.1117), 3% | -0.1131 (-0.1358 to -0.0902), 7% |
| shuffled tubelets, pair 2 in the last place: copy, last | -0.0735 (-0.0792 to -0.0680), 1% | -0.0675 (-0.0758 to -0.0601), 7% | -0.0632 (-0.0842 to -0.0446), 15% |
| shuffled tubelets, pair 3 in the last place: copy, last | -0.0303 (-0.0341 to -0.0264), 8% | -0.0243 (-0.0315 to -0.0164), 16% | -0.0378 (-0.0522 to -0.0245), 12% |

## Error by distance in the future

| Step | Later frames | Until | surprise | copy | average | surprise, shuffled frames | copy - surprise | average - surprise |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1-2 | 0.2 s | 0.5481 | 0.4414 | 0.4381 | 0.5889 | -0.1067 (-0.1221 to -0.0914), 21% | -0.1100 (-0.1227 to -0.0970), 12% |
| 1 | 3-4 | 0.4 s | 0.6055 | 0.5207 | 0.4807 | 0.6186 | -0.0848 (-0.1008 to -0.0681), 29% | -0.1249 (-0.1380 to -0.1112), 8% |
| 1 | 5-6 | 0.6 s | 0.6356 | 0.5620 | 0.5085 | 0.6426 | -0.0736 (-0.0909 to -0.0565), 36% | -0.1270 (-0.1410 to -0.1131), 10% |
| 1 | 7-8 | 0.8 s | 0.6482 | 0.5933 | 0.5306 | 0.6493 | -0.0548 (-0.0722 to -0.0375), 40% | -0.1175 (-0.1318 to -0.1033), 12% |
| 2 | 1-2 | 0.4 s | 0.5755 | 0.5295 | 0.4953 | 0.6233 | -0.0460 (-0.0661 to -0.0270), 42% | -0.0802 (-0.0961 to -0.0657), 19% |
| 2 | 3-4 | 0.8 s | 0.6278 | 0.5945 | 0.5293 | 0.6479 | -0.0333 (-0.0536 to -0.0137), 51% | -0.0986 (-0.1141 to -0.0837), 15% |
| 2 | 5-6 | 1.2 s | 0.6559 | 0.6373 | 0.5572 | 0.6655 | -0.0187 (-0.0394 to +0.0022), 55% | -0.0987 (-0.1147 to -0.0829), 17% |
| 2 | 7-8 | 1.6 s | 0.6666 | 0.6592 | 0.5767 | 0.6714 | -0.0074 (-0.0279 to +0.0129), 57% | -0.0898 (-0.1059 to -0.0741), 20% |
| 3 | 1-2 | 0.6 s | 0.5885 | 0.5653 | 0.5146 | 0.6324 | -0.0232 (-0.0545 to +0.0080), 56% | -0.0738 (-0.0975 to -0.0511), 27% |
| 3 | 3-4 | 1.2 s | 0.6352 | 0.6271 | 0.5480 | 0.6552 | -0.0081 (-0.0415 to +0.0254), 56% | -0.0872 (-0.1134 to -0.0624), 24% |
| 3 | 5-6 | 1.8 s | 0.6605 | 0.6557 | 0.5710 | 0.6712 | -0.0048 (-0.0407 to +0.0294), 60% | -0.0895 (-0.1182 to -0.0620), 26% |
| 3 | 7-8 | 2.4 s | 0.6735 | 0.6855 | 0.5970 | 0.6777 | +0.0120 (-0.0230 to +0.0465), 65% | -0.0764 (-0.1047 to -0.0497), 29% |

- shuffled frames: later frames in a random order.
- shuffled tubelets: pairs of later frames in a random order.
- other clip: later frames of another clip.
- copy: the target of the last context tubelet, without the future.
