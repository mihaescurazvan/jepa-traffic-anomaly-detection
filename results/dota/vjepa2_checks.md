# Checks of vjepa2

Normal frames of the development split, at most 4 windows of 16 frames per clip, 8 context frames; context weights: encoder. Error: mean absolute difference per token, averaged over the clips. No AUC is computed. The rules were fixed before the run; those marked as added, after the first results of V-JEPA 2.

| Rule | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| no leak | pass | pass | pass |
| causal | pass | pass | pass |
| shuffled future | pass | **fail** | **fail** |
| better than copy | pass | pass | pass |
| better than copy_seen (stricter) | pass | pass | pass |
| better than the average (added) | pass | pass | pass |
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
| context, masked after the encoder | 42 | 38 | 46 |
| until t | 0 | 0 | 0 |
| at t+1 | 0.012 | 0.0082 | 0.00064 |

context, prediction: change of the context tokens and of the prediction when all later frames are replaced; until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame t+1 changes.

| Error, last tubelet | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.5701 | 0.5763 | 0.5808 |
| real, copy | 0.7102 | 0.7201 | 0.7293 |
| real, average | 0.5916 | 0.6000 | 0.6061 |
| real, copy_seen | 0.7679 | 0.7704 | 0.7739 |
| real, average_seen | 0.6173 | 0.6225 | 0.6261 |
| shuffled frames, surprise | 0.5737 | 0.5763 | 0.5782 |
| shuffled frames, copy | 0.7175 | 0.7230 | 0.7263 |
| shuffled frames, average | 0.5976 | 0.6026 | 0.6044 |
| shuffled frames, copy_seen | 0.7563 | 0.7573 | 0.7573 |
| shuffled frames, average_seen | 0.6120 | 0.6152 | 0.6159 |
| shuffled tubelets, surprise | 0.5647 | 0.5677 | 0.5701 |
| shuffled tubelets, copy | 0.6960 | 0.7029 | 0.7073 |
| shuffled tubelets, average | 0.5806 | 0.5864 | 0.5895 |
| shuffled tubelets, copy_seen | 0.7492 | 0.7509 | 0.7521 |
| shuffled tubelets, average_seen | 0.6014 | 0.6053 | 0.6068 |
| other clip, surprise | 0.6354 | 0.6347 | 0.6356 |
| other clip, copy | 0.8031 | 0.8049 | 0.8092 |
| other clip, average | 0.6735 | 0.6760 | 0.6784 |
| other clip, copy_seen | 0.8193 | 0.8218 | 0.8235 |
| other clip, average_seen | 0.6747 | 0.6766 | 0.6781 |
| other moment, surprise | 0.5858 | 0.5886 | 0.5849 |
| other moment, copy | 0.7347 | 0.7371 | 0.7312 |
| other moment, average | 0.6048 | 0.6091 | 0.6024 |
| other moment, copy_seen | 0.7801 | 0.7797 | 0.7742 |
| other moment, average_seen | 0.6250 | 0.6257 | 0.6176 |

| Error, mean of the later tubelets | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.5646 | 0.5692 | 0.5726 |
| real, copy | 0.7186 | 0.7265 | 0.7335 |
| real, average | 0.5839 | 0.5917 | 0.5967 |
| real, copy_seen | 0.7545 | 0.7572 | 0.7601 |
| real, average_seen | 0.6051 | 0.6094 | 0.6123 |
| shuffled frames, surprise | 0.5778 | 0.5808 | 0.5817 |
| shuffled frames, copy | 0.7362 | 0.7420 | 0.7451 |
| shuffled frames, average | 0.6004 | 0.6061 | 0.6077 |
| shuffled frames, copy_seen | 0.7578 | 0.7602 | 0.7612 |
| shuffled frames, average_seen | 0.6133 | 0.6170 | 0.6175 |
| shuffled tubelets, surprise | 0.5680 | 0.5724 | 0.5750 |
| shuffled tubelets, copy | 0.7215 | 0.7284 | 0.7342 |
| shuffled tubelets, average | 0.5865 | 0.5934 | 0.5975 |
| shuffled tubelets, copy_seen | 0.7524 | 0.7556 | 0.7579 |
| shuffled tubelets, average_seen | 0.6041 | 0.6087 | 0.6111 |
| other clip, surprise | 0.6395 | 0.6388 | 0.6392 |
| other clip, copy | 0.8168 | 0.8179 | 0.8205 |
| other clip, average | 0.6771 | 0.6790 | 0.6807 |
| other clip, copy_seen | 0.8192 | 0.8214 | 0.8225 |
| other clip, average_seen | 0.6720 | 0.6730 | 0.6743 |
| other moment, surprise | 0.5880 | 0.5915 | 0.5885 |
| other moment, copy | 0.7525 | 0.7572 | 0.7522 |
| other moment, average | 0.6057 | 0.6123 | 0.6070 |
| other moment, copy_seen | 0.7790 | 0.7813 | 0.7768 |
| other moment, average_seen | 0.6213 | 0.6246 | 0.6180 |

The rows of other moment hold only the clips that are long enough, so they are compared with the real future only through the paired differences below.

## Paired differences

Mean over the clips, 95% interval from a bootstrap over clips, share of clips with a positive difference. Changed futures: error with the changed future minus error with the real one.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1401 (+0.1388 to +0.1414), 100% | +0.1438 (+0.1417 to +0.1458), 100% | +0.1485 (+0.1450 to +0.1519), 100% |
| copy - surprise, mean | +0.1540 (+0.1531 to +0.1550), 100% | +0.1574 (+0.1561 to +0.1587), 100% | +0.1609 (+0.1584 to +0.1637), 100% |
| copy_seen - surprise, last | +0.1978 (+0.1967 to +0.1988), 100% | +0.1940 (+0.1924 to +0.1956), 100% | +0.1931 (+0.1900 to +0.1963), 100% |
| copy_seen - surprise, mean | +0.1899 (+0.1891 to +0.1908), 100% | +0.1880 (+0.1868 to +0.1892), 100% | +0.1876 (+0.1850 to +0.1903), 100% |
| shuffled frames: surprise, last | +0.0035 (+0.0027 to +0.0044), 69% | -0.0000 (-0.0014 to +0.0012), 54% | -0.0026 (-0.0048 to -0.0005), 48% |
| shuffled frames: surprise, mean | +0.0132 (+0.0125 to +0.0139), 98% | +0.0116 (+0.0107 to +0.0126), 96% | +0.0091 (+0.0074 to +0.0107), 88% |
| shuffled frames: copy, last | +0.0072 (+0.0058 to +0.0087), 70% | +0.0028 (+0.0002 to +0.0055), 57% | -0.0030 (-0.0065 to +0.0004), 39% |
| shuffled frames: copy, mean | +0.0176 (+0.0168 to +0.0185), 99% | +0.0154 (+0.0142 to +0.0166), 95% | +0.0117 (+0.0097 to +0.0136), 96% |
| shuffled frames: copy_seen, last | -0.0116 (-0.0127 to -0.0106), 10% | -0.0131 (-0.0149 to -0.0112), 13% | -0.0166 (-0.0195 to -0.0138), 9% |
| shuffled frames: copy_seen, mean | +0.0033 (+0.0028 to +0.0038), 75% | +0.0030 (+0.0021 to +0.0038), 69% | +0.0011 (-0.0003 to +0.0024), 56% |
| shuffled tubelets: surprise, last | -0.0054 (-0.0060 to -0.0049), 9% | -0.0086 (-0.0096 to -0.0076), 9% | -0.0107 (-0.0126 to -0.0088), 11% |
| shuffled tubelets: surprise, mean | +0.0034 (+0.0030 to +0.0038), 84% | +0.0032 (+0.0027 to +0.0037), 83% | +0.0025 (+0.0015 to +0.0034), 77% |
| shuffled tubelets: copy, last | -0.0142 (-0.0155 to -0.0130), 8% | -0.0172 (-0.0193 to -0.0150), 9% | -0.0220 (-0.0253 to -0.0186), 7% |
| shuffled tubelets: copy, mean | +0.0030 (+0.0026 to +0.0033), 86% | +0.0019 (+0.0014 to +0.0024), 70% | +0.0007 (-0.0002 to +0.0016), 56% |
| shuffled tubelets: copy_seen, last | -0.0187 (-0.0199 to -0.0176), 2% | -0.0195 (-0.0212 to -0.0177), 5% | -0.0218 (-0.0250 to -0.0186), 4% |
| shuffled tubelets: copy_seen, mean | -0.0021 (-0.0024 to -0.0018), 23% | -0.0016 (-0.0021 to -0.0012), 28% | -0.0022 (-0.0031 to -0.0014), 21% |
| other clip: surprise, last | +0.0652 (+0.0636 to +0.0669), 100% | +0.0584 (+0.0561 to +0.0605), 100% | +0.0548 (+0.0506 to +0.0589), 100% |
| other clip: surprise, mean | +0.0749 (+0.0733 to +0.0764), 100% | +0.0697 (+0.0676 to +0.0718), 100% | +0.0666 (+0.0628 to +0.0706), 100% |
| other clip: copy, last | +0.0929 (+0.0906 to +0.0951), 100% | +0.0847 (+0.0815 to +0.0879), 100% | +0.0799 (+0.0739 to +0.0857), 100% |
| other clip: copy, mean | +0.0982 (+0.0964 to +0.1000), 100% | +0.0913 (+0.0887 to +0.0938), 100% | +0.0870 (+0.0821 to +0.0919), 100% |
| other clip: copy_seen, last | +0.0514 (+0.0500 to +0.0529), 100% | +0.0514 (+0.0491 to +0.0536), 100% | +0.0496 (+0.0453 to +0.0537), 100% |
| other clip: copy_seen, mean | +0.0647 (+0.0634 to +0.0659), 100% | +0.0642 (+0.0625 to +0.0659), 100% | +0.0624 (+0.0587 to +0.0660), 100% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1401 (+0.1386 to +0.1419), 100% | +0.1438 (+0.1417 to +0.1460), 100% | +0.1485 (+0.1440 to +0.1525), 100% |
| copy - surprise, mean | +0.1540 (+0.1530 to +0.1550), 100% | +0.1574 (+0.1560 to +0.1588), 100% | +0.1609 (+0.1578 to +0.1639), 100% |
| copy_seen - surprise, last | +0.1978 (+0.1961 to +0.1994), 100% | +0.1940 (+0.1921 to +0.1961), 100% | +0.1931 (+0.1896 to +0.1965), 100% |
| copy_seen - surprise, mean | +0.1899 (+0.1889 to +0.1910), 100% | +0.1880 (+0.1869 to +0.1893), 100% | +0.1876 (+0.1846 to +0.1906), 100% |
| shuffled frames: surprise, last | +0.0035 (+0.0024 to +0.0047), 69% | -0.0000 (-0.0014 to +0.0015), 54% | -0.0026 (-0.0049 to +0.0001), 48% |
| shuffled frames: surprise, mean | +0.0132 (+0.0122 to +0.0142), 98% | +0.0116 (+0.0106 to +0.0129), 96% | +0.0091 (+0.0076 to +0.0113), 88% |
| shuffled frames: copy, last | +0.0072 (+0.0053 to +0.0091), 70% | +0.0028 (+0.0000 to +0.0061), 57% | -0.0030 (-0.0072 to +0.0010), 39% |
| shuffled frames: copy, mean | +0.0176 (+0.0165 to +0.0187), 99% | +0.0154 (+0.0141 to +0.0169), 95% | +0.0117 (+0.0100 to +0.0137), 96% |
| shuffled frames: copy_seen, last | -0.0116 (-0.0127 to -0.0105), 10% | -0.0131 (-0.0150 to -0.0109), 13% | -0.0166 (-0.0195 to -0.0139), 9% |
| shuffled frames: copy_seen, mean | +0.0033 (+0.0029 to +0.0037), 75% | +0.0030 (+0.0021 to +0.0039), 69% | +0.0011 (-0.0003 to +0.0025), 56% |
| shuffled tubelets: surprise, last | -0.0054 (-0.0058 to -0.0051), 9% | -0.0086 (-0.0094 to -0.0078), 9% | -0.0107 (-0.0130 to -0.0088), 11% |
| shuffled tubelets: surprise, mean | +0.0034 (+0.0030 to +0.0038), 84% | +0.0032 (+0.0026 to +0.0038), 83% | +0.0025 (+0.0015 to +0.0037), 77% |
| shuffled tubelets: copy, last | -0.0142 (-0.0160 to -0.0126), 8% | -0.0172 (-0.0186 to -0.0155), 9% | -0.0220 (-0.0270 to -0.0181), 7% |
| shuffled tubelets: copy, mean | +0.0030 (+0.0027 to +0.0033), 86% | +0.0019 (+0.0013 to +0.0026), 70% | +0.0007 (-0.0002 to +0.0017), 56% |
| shuffled tubelets: copy_seen, last | -0.0187 (-0.0202 to -0.0173), 2% | -0.0195 (-0.0206 to -0.0182), 5% | -0.0218 (-0.0256 to -0.0189), 4% |
| shuffled tubelets: copy_seen, mean | -0.0021 (-0.0024 to -0.0017), 23% | -0.0016 (-0.0022 to -0.0009), 28% | -0.0022 (-0.0029 to -0.0015), 21% |
| other clip: surprise, last | +0.0652 (+0.0639 to +0.0666), 100% | +0.0584 (+0.0563 to +0.0602), 100% | +0.0548 (+0.0514 to +0.0584), 100% |
| other clip: surprise, mean | +0.0749 (+0.0737 to +0.0761), 100% | +0.0697 (+0.0680 to +0.0712), 100% | +0.0666 (+0.0638 to +0.0698), 100% |
| other clip: copy, last | +0.0929 (+0.0903 to +0.0954), 100% | +0.0847 (+0.0811 to +0.0881), 100% | +0.0799 (+0.0740 to +0.0870), 100% |
| other clip: copy, mean | +0.0982 (+0.0969 to +0.0994), 100% | +0.0913 (+0.0890 to +0.0937), 100% | +0.0870 (+0.0828 to +0.0921), 100% |
| other clip: copy_seen, last | +0.0514 (+0.0496 to +0.0531), 100% | +0.0514 (+0.0483 to +0.0540), 100% | +0.0496 (+0.0447 to +0.0547), 100% |
| other clip: copy_seen, mean | +0.0647 (+0.0635 to +0.0657), 100% | +0.0642 (+0.0625 to +0.0658), 100% | +0.0624 (+0.0584 to +0.0665), 100% |

| Only the clips available at every step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| copy - surprise, last | +0.1402 (+0.1376 to +0.1427), 100% | +0.1450 (+0.1419 to +0.1480), 100% | +0.1485 (+0.1450 to +0.1519), 100% |
| copy - surprise, mean | +0.1540 (+0.1523 to +0.1556), 100% | +0.1584 (+0.1563 to +0.1606), 100% | +0.1609 (+0.1584 to +0.1637), 100% |
| copy_seen - surprise, last | +0.1975 (+0.1951 to +0.1997), 100% | +0.1950 (+0.1925 to +0.1975), 100% | +0.1931 (+0.1900 to +0.1963), 100% |
| copy_seen - surprise, mean | +0.1896 (+0.1877 to +0.1915), 100% | +0.1886 (+0.1865 to +0.1907), 100% | +0.1876 (+0.1850 to +0.1903), 100% |
| shuffled frames: surprise, last | +0.0026 (+0.0010 to +0.0041), 57% | +0.0001 (-0.0018 to +0.0019), 55% | -0.0026 (-0.0048 to -0.0005), 48% |
| shuffled frames: surprise, mean | +0.0115 (+0.0100 to +0.0130), 95% | +0.0108 (+0.0094 to +0.0122), 96% | +0.0091 (+0.0074 to +0.0107), 88% |
| shuffled frames: copy, last | +0.0056 (+0.0026 to +0.0086), 66% | +0.0015 (-0.0016 to +0.0048), 51% | -0.0030 (-0.0065 to +0.0004), 39% |
| shuffled frames: copy, mean | +0.0158 (+0.0141 to +0.0176), 99% | +0.0143 (+0.0127 to +0.0160), 96% | +0.0117 (+0.0097 to +0.0136), 96% |
| shuffled frames: copy_seen, last | -0.0117 (-0.0141 to -0.0093), 11% | -0.0138 (-0.0161 to -0.0114), 11% | -0.0166 (-0.0195 to -0.0138), 9% |
| shuffled frames: copy_seen, mean | +0.0022 (+0.0013 to +0.0031), 65% | +0.0026 (+0.0016 to +0.0037), 63% | +0.0011 (-0.0003 to +0.0024), 56% |
| shuffled tubelets: surprise, last | -0.0049 (-0.0057 to -0.0041), 11% | -0.0086 (-0.0097 to -0.0074), 2% | -0.0107 (-0.0126 to -0.0088), 11% |
| shuffled tubelets: surprise, mean | +0.0026 (+0.0020 to +0.0033), 79% | +0.0029 (+0.0022 to +0.0037), 83% | +0.0025 (+0.0015 to +0.0034), 77% |
| shuffled tubelets: copy, last | -0.0149 (-0.0171 to -0.0126), 4% | -0.0186 (-0.0210 to -0.0161), 5% | -0.0220 (-0.0253 to -0.0186), 7% |
| shuffled tubelets: copy, mean | +0.0024 (+0.0018 to +0.0031), 82% | +0.0014 (+0.0007 to +0.0021), 70% | +0.0007 (-0.0002 to +0.0016), 56% |
| shuffled tubelets: copy_seen, last | -0.0191 (-0.0211 to -0.0170), 2% | -0.0205 (-0.0224 to -0.0186), 1% | -0.0218 (-0.0250 to -0.0186), 4% |
| shuffled tubelets: copy_seen, mean | -0.0019 (-0.0025 to -0.0014), 24% | -0.0017 (-0.0023 to -0.0010), 24% | -0.0022 (-0.0031 to -0.0014), 21% |
| other clip: surprise, last | +0.0660 (+0.0633 to +0.0686), 100% | +0.0607 (+0.0576 to +0.0638), 100% | +0.0548 (+0.0506 to +0.0589), 100% |
| other clip: surprise, mean | +0.0756 (+0.0731 to +0.0782), 100% | +0.0716 (+0.0686 to +0.0746), 100% | +0.0666 (+0.0628 to +0.0706), 100% |
| other clip: copy, last | +0.0931 (+0.0896 to +0.0966), 100% | +0.0855 (+0.0809 to +0.0901), 100% | +0.0799 (+0.0739 to +0.0857), 100% |
| other clip: copy, mean | +0.0984 (+0.0956 to +0.1014), 100% | +0.0919 (+0.0881 to +0.0957), 100% | +0.0870 (+0.0821 to +0.0919), 100% |
| other clip: copy_seen, last | +0.0520 (+0.0497 to +0.0543), 100% | +0.0518 (+0.0485 to +0.0550), 100% | +0.0496 (+0.0453 to +0.0537), 100% |
| other clip: copy_seen, mean | +0.0650 (+0.0628 to +0.0674), 100% | +0.0645 (+0.0617 to +0.0674), 100% | +0.0624 (+0.0587 to +0.0660), 100% |

## Controls added after the first results

average: the mean of the context tubelets at the same place, without the future. other moment: the later frames are replaced with consecutive normal frames of the same clip, at least 20 frames from every frame of the window. A verdict needs at least 20 clips.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | +0.0215 (+0.0205 to +0.0226), 99% | +0.0237 (+0.0223 to +0.0251), 100% | +0.0253 (+0.0228 to +0.0277), 100% |
| average - surprise, mean | +0.0194 (+0.0184 to +0.0203), 100% | +0.0225 (+0.0212 to +0.0239), 100% | +0.0241 (+0.0220 to +0.0264), 99% |
| average_seen - surprise, last | +0.0472 (+0.0461 to +0.0484), 100% | +0.0461 (+0.0445 to +0.0478), 100% | +0.0453 (+0.0425 to +0.0481), 100% |
| average_seen - surprise, mean | +0.0405 (+0.0397 to +0.0415), 100% | +0.0403 (+0.0390 to +0.0416), 100% | +0.0398 (+0.0373 to +0.0423), 100% |
| other moment: surprise, last | +0.0159 (+0.0137 to +0.0181), 98% | +0.0120 (+0.0073 to +0.0166), 91% | +0.0085 (+0.0026 to +0.0149), 71% |
| other moment: surprise, mean | +0.0239 (+0.0217 to +0.0262), 99% | +0.0215 (+0.0165 to +0.0268), 95% | +0.0186 (+0.0112 to +0.0275), 100% |
| other moment: copy, last | +0.0244 (+0.0212 to +0.0279), 93% | +0.0167 (+0.0098 to +0.0229), 86% | +0.0117 (+0.0056 to +0.0178), 100% |
| other moment: copy, mean | +0.0343 (+0.0315 to +0.0374), 99% | +0.0299 (+0.0242 to +0.0356), 95% | +0.0257 (+0.0158 to +0.0374), 100% |
| other moment: average, last | +0.0145 (+0.0121 to +0.0170), 94% | +0.0089 (+0.0030 to +0.0147), 73% | +0.0038 (-0.0007 to +0.0087), 57% |
| other moment: average, mean | +0.0230 (+0.0208 to +0.0256), 99% | +0.0186 (+0.0134 to +0.0243), 95% | +0.0160 (+0.0080 to +0.0285), 100% |
| other moment: copy_seen, last | +0.0132 (+0.0112 to +0.0155), 91% | +0.0106 (+0.0052 to +0.0150), 77% | +0.0092 (+0.0052 to +0.0135), 100% |
| other moment: copy_seen, mean | +0.0255 (+0.0234 to +0.0278), 98% | +0.0245 (+0.0197 to +0.0287), 95% | +0.0227 (+0.0170 to +0.0287), 100% |
| other moment: average_seen, last | +0.0088 (+0.0070 to +0.0108), 87% | +0.0029 (-0.0023 to +0.0078), 64% | +0.0009 (-0.0028 to +0.0048), 43% |
| other moment: average_seen, mean | +0.0174 (+0.0156 to +0.0195), 98% | +0.0130 (+0.0088 to +0.0175), 91% | +0.0121 (+0.0058 to +0.0216), 100% |

| Same, bootstrap over source videos | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| average - surprise, last | +0.0215 (+0.0200 to +0.0231), 99% | +0.0237 (+0.0219 to +0.0256), 100% | +0.0253 (+0.0225 to +0.0279), 100% |
| average - surprise, mean | +0.0194 (+0.0181 to +0.0206), 100% | +0.0225 (+0.0211 to +0.0240), 100% | +0.0241 (+0.0215 to +0.0269), 99% |
| average_seen - surprise, last | +0.0472 (+0.0455 to +0.0488), 100% | +0.0461 (+0.0443 to +0.0482), 100% | +0.0453 (+0.0421 to +0.0486), 100% |
| average_seen - surprise, mean | +0.0405 (+0.0392 to +0.0418), 100% | +0.0403 (+0.0387 to +0.0419), 100% | +0.0398 (+0.0365 to +0.0432), 100% |
| other moment: surprise, last | +0.0159 (+0.0131 to +0.0186), 98% | +0.0120 (+0.0071 to +0.0182), 91% | +0.0085 (+0.0032 to +0.0158), 71% |
| other moment: surprise, mean | +0.0239 (+0.0212 to +0.0267), 99% | +0.0215 (+0.0148 to +0.0285), 95% | +0.0186 (+0.0115 to +0.0294), 100% |
| other moment: copy, last | +0.0244 (+0.0203 to +0.0285), 93% | +0.0167 (+0.0123 to +0.0223), 86% | +0.0117 (+0.0056 to +0.0193), 100% |
| other moment: copy, mean | +0.0343 (+0.0303 to +0.0384), 99% | +0.0299 (+0.0231 to +0.0367), 95% | +0.0257 (+0.0161 to +0.0405), 100% |
| other moment: average, last | +0.0145 (+0.0114 to +0.0177), 94% | +0.0089 (+0.0042 to +0.0158), 73% | +0.0038 (-0.0010 to +0.0100), 57% |
| other moment: average, mean | +0.0230 (+0.0197 to +0.0264), 99% | +0.0186 (+0.0127 to +0.0261), 95% | +0.0160 (+0.0081 to +0.0310), 100% |
| other moment: copy_seen, last | +0.0132 (+0.0105 to +0.0161), 91% | +0.0106 (+0.0064 to +0.0152), 77% | +0.0092 (+0.0052 to +0.0137), 100% |
| other moment: copy_seen, mean | +0.0255 (+0.0229 to +0.0285), 98% | +0.0245 (+0.0188 to +0.0297), 95% | +0.0227 (+0.0172 to +0.0300), 100% |
| other moment: average_seen, last | +0.0088 (+0.0062 to +0.0114), 87% | +0.0029 (-0.0003 to +0.0074), 64% | +0.0009 (-0.0027 to +0.0055), 43% |
| other moment: average_seen, mean | +0.0174 (+0.0150 to +0.0201), 98% | +0.0130 (+0.0089 to +0.0181), 91% | +0.0121 (+0.0057 to +0.0233), 100% |

## Analyses made after the first results

They have no role in the verdict.

| All clips of the step | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| shuffled frames: increase of surprise - increase of copy, last | -0.0037 (-0.0048 to -0.0026), 34% | -0.0029 (-0.0048 to -0.0010), 37% | +0.0005 (-0.0019 to +0.0028), 45% |
| shuffled frames: increase of surprise - increase of copy, mean | -0.0044 (-0.0048 to -0.0041), 8% | -0.0038 (-0.0043 to -0.0032), 14% | -0.0025 (-0.0034 to -0.0017), 24% |
| shuffled tubelets: increase of surprise - increase of copy, last | +0.0088 (+0.0077 to +0.0098), 82% | +0.0086 (+0.0068 to +0.0103), 80% | +0.0113 (+0.0088 to +0.0140), 85% |
| shuffled tubelets: increase of surprise - increase of copy, mean | +0.0005 (+0.0002 to +0.0007), 56% | +0.0013 (+0.0009 to +0.0017), 65% | +0.0018 (+0.0012 to +0.0023), 73% |
| other moment: increase of surprise - increase of copy, last | -0.0086 (-0.0105 to -0.0067), 17% | -0.0047 (-0.0080 to -0.0012), 23% | -0.0032 (-0.0078 to +0.0015), 29% |
| other moment: increase of surprise - increase of copy, mean | -0.0105 (-0.0116 to -0.0094), 3% | -0.0084 (-0.0102 to -0.0066), 0% | -0.0071 (-0.0101 to -0.0043), 0% |
| shuffled frames: increase of surprise - increase of average, last | -0.0025 (-0.0031 to -0.0019), 33% | -0.0026 (-0.0035 to -0.0016), 32% | -0.0009 (-0.0022 to +0.0005), 51% |
| shuffled frames: increase of surprise - increase of average, mean | -0.0033 (-0.0036 to -0.0030), 8% | -0.0028 (-0.0032 to -0.0024), 16% | -0.0019 (-0.0025 to -0.0013), 23% |
| shuffled tubelets: increase of surprise - increase of average, last | +0.0056 (+0.0051 to +0.0062), 88% | +0.0050 (+0.0043 to +0.0057), 81% | +0.0059 (+0.0044 to +0.0075), 80% |
| shuffled tubelets: increase of surprise - increase of average, mean | +0.0009 (+0.0007 to +0.0011), 70% | +0.0015 (+0.0012 to +0.0018), 73% | +0.0017 (+0.0012 to +0.0022), 77% |
| other moment: increase of surprise - increase of average, last | +0.0014 (+0.0002 to +0.0025), 60% | +0.0031 (+0.0007 to +0.0056), 73% | +0.0047 (-0.0000 to +0.0087), 86% |
| other moment: increase of surprise - increase of average, mean | +0.0008 (-0.0002 to +0.0018), 58% | +0.0029 (+0.0010 to +0.0049), 77% | +0.0026 (-0.0019 to +0.0072), 71% |
| copy on the real future - surprise on another clip, last | +0.0749 (+0.0724 to +0.0773), 100% | +0.0854 (+0.0821 to +0.0887), 100% | +0.0937 (+0.0874 to +0.1002), 100% |
| copy on the real future - surprise on another clip, mean | +0.0791 (+0.0771 to +0.0812), 100% | +0.0877 (+0.0850 to +0.0903), 100% | +0.0943 (+0.0888 to +0.0997), 100% |
| shuffled tubelets, pair 1 in the last place: surprise, last | -0.0074 (-0.0084 to -0.0064), 13% | -0.0116 (-0.0135 to -0.0096), 9% | -0.0126 (-0.0160 to -0.0093), 12% |
| shuffled tubelets, pair 2 in the last place: surprise, last | -0.0054 (-0.0064 to -0.0044), 20% | -0.0093 (-0.0108 to -0.0079), 14% | -0.0107 (-0.0135 to -0.0080), 17% |
| shuffled tubelets, pair 3 in the last place: surprise, last | -0.0035 (-0.0042 to -0.0028), 24% | -0.0060 (-0.0072 to -0.0049), 14% | -0.0082 (-0.0103 to -0.0063), 12% |
| shuffled tubelets, pair 1 in the last place: copy, last | -0.0289 (-0.0313 to -0.0265), 5% | -0.0344 (-0.0380 to -0.0310), 4% | -0.0404 (-0.0462 to -0.0348), 4% |
| shuffled tubelets, pair 2 in the last place: copy, last | -0.0112 (-0.0128 to -0.0095), 19% | -0.0151 (-0.0175 to -0.0125), 16% | -0.0170 (-0.0217 to -0.0126), 13% |
| shuffled tubelets, pair 3 in the last place: copy, last | -0.0040 (-0.0054 to -0.0025), 36% | -0.0052 (-0.0078 to -0.0026), 32% | -0.0079 (-0.0118 to -0.0043), 29% |

## Error by distance in the future

| Step | Later frames | Until | surprise | copy | average | copy_seen | average_seen | surprise, shuffled frames | copy - surprise | average - surprise |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1-2 | 0.2 s | 0.5570 | 0.7086 | 0.5728 | 0.7429 | 0.5943 | 0.5797 | +0.1517 (+0.1504 to +0.1530), 100% | +0.0158 (+0.0148 to +0.0168), 98% |
| 1 | 3-4 | 0.4 s | 0.5555 | 0.7399 | 0.5803 | 0.7596 | 0.5988 | 0.5746 | +0.1843 (+0.1832 to +0.1855), 100% | +0.0248 (+0.0238 to +0.0258), 99% |
| 1 | 5-6 | 0.6 s | 0.5756 | 0.7155 | 0.5909 | 0.7477 | 0.6100 | 0.5832 | +0.1399 (+0.1379 to +0.1420), 100% | +0.0153 (+0.0141 to +0.0166), 92% |
| 1 | 7-8 | 0.8 s | 0.5701 | 0.7102 | 0.5916 | 0.7679 | 0.6173 | 0.5737 | +0.1401 (+0.1388 to +0.1414), 100% | +0.0215 (+0.0205 to +0.0226), 99% |
| 2 | 1-2 | 0.4 s | 0.5597 | 0.7173 | 0.5805 | 0.7445 | 0.5972 | 0.5831 | +0.1575 (+0.1559 to +0.1592), 100% | +0.0208 (+0.0193 to +0.0224), 99% |
| 2 | 3-4 | 0.8 s | 0.5616 | 0.7421 | 0.5881 | 0.7584 | 0.6032 | 0.5782 | +0.1804 (+0.1789 to +0.1820), 100% | +0.0265 (+0.0252 to +0.0279), 100% |
| 2 | 5-6 | 1.2 s | 0.5790 | 0.7267 | 0.5980 | 0.7556 | 0.6148 | 0.5857 | +0.1477 (+0.1453 to +0.1502), 100% | +0.0190 (+0.0175 to +0.0206), 96% |
| 2 | 7-8 | 1.6 s | 0.5763 | 0.7201 | 0.6000 | 0.7704 | 0.6225 | 0.5763 | +0.1438 (+0.1417 to +0.1458), 100% | +0.0237 (+0.0223 to +0.0251), 100% |
| 3 | 1-2 | 0.6 s | 0.5621 | 0.7227 | 0.5842 | 0.7459 | 0.5988 | 0.5842 | +0.1606 (+0.1573 to +0.1640), 100% | +0.0222 (+0.0195 to +0.0248), 99% |
| 3 | 3-4 | 1.2 s | 0.5656 | 0.7469 | 0.5929 | 0.7605 | 0.6063 | 0.5798 | +0.1813 (+0.1783 to +0.1847), 100% | +0.0273 (+0.0249 to +0.0299), 100% |
| 3 | 5-6 | 1.8 s | 0.5818 | 0.7349 | 0.6034 | 0.7601 | 0.6181 | 0.5845 | +0.1532 (+0.1490 to +0.1574), 100% | +0.0217 (+0.0189 to +0.0244), 96% |
| 3 | 7-8 | 2.4 s | 0.5808 | 0.7293 | 0.6061 | 0.7739 | 0.6261 | 0.5782 | +0.1485 (+0.1450 to +0.1519), 100% | +0.0253 (+0.0228 to +0.0277), 100% |

- shuffled frames: later frames in a random order.
- shuffled tubelets: pairs of later frames in a random order.
- other clip: later frames of another clip.
- copy: the target of the last context tubelet, without the future. The _seen variants take it from the encoding of the whole window, which has seen the future.
