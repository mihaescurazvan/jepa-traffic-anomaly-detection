# Checks of vjepa2

Normal frames of the development split, at most 4 windows of 16 frames per clip, 8 context frames; context weights: encoder. Error: mean absolute difference per token, averaged over the clips. No AUC is computed. The rules were fixed before the run.

| Rule | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| no leak | pass | pass | pass |
| causal | pass | pass | pass |
| shuffled future | pass | **fail** | **fail** |
| better than copy | pass | pass | pass |
| better than copy_seen (stricter) | pass | pass | pass |

| Data and largest changes | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| clips | 302 | 207 | 82 |
| windows | 1170 | 713 | 261 |
| source videos | 21 | 19 | 16 |
| context | 0 | 0 | 0 |
| prediction | 0 | 0 | 0 |
| context, masked after the encoder | 42 | 38 | 46 |
| until t | 0 | 0 | 0 |
| at t+1 | 0.012 | 0.0082 | 0.00064 |

First rows: change of the context tokens and of the prediction when all later frames are replaced; until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame t+1 changes.

| Error, last tubelet | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.5701 | 0.5763 | 0.5808 |
| real, copy | 0.7102 | 0.7201 | 0.7293 |
| real, copy_seen | 0.7679 | 0.7704 | 0.7739 |
| shuffled frames, surprise | 0.5737 | 0.5763 | 0.5782 |
| shuffled frames, copy | 0.7175 | 0.7230 | 0.7263 |
| shuffled frames, copy_seen | 0.7563 | 0.7573 | 0.7573 |
| shuffled tubelets, surprise | 0.5647 | 0.5677 | 0.5701 |
| shuffled tubelets, copy | 0.6960 | 0.7029 | 0.7073 |
| shuffled tubelets, copy_seen | 0.7492 | 0.7509 | 0.7521 |
| other clip, surprise | 0.6354 | 0.6347 | 0.6356 |
| other clip, copy | 0.8031 | 0.8049 | 0.8092 |
| other clip, copy_seen | 0.8193 | 0.8218 | 0.8235 |

| Error, mean of the later tubelets | Step 1 (10.0 fps) | Step 2 (5.0 fps) | Step 3 (3.3 fps) |
|---|---:|---:|---:|
| real, surprise | 0.5646 | 0.5692 | 0.5726 |
| real, copy | 0.7186 | 0.7265 | 0.7335 |
| real, copy_seen | 0.7545 | 0.7572 | 0.7601 |
| shuffled frames, surprise | 0.5778 | 0.5808 | 0.5817 |
| shuffled frames, copy | 0.7362 | 0.7420 | 0.7451 |
| shuffled frames, copy_seen | 0.7578 | 0.7602 | 0.7612 |
| shuffled tubelets, surprise | 0.5680 | 0.5724 | 0.5750 |
| shuffled tubelets, copy | 0.7215 | 0.7284 | 0.7342 |
| shuffled tubelets, copy_seen | 0.7524 | 0.7556 | 0.7579 |
| other clip, surprise | 0.6395 | 0.6388 | 0.6392 |
| other clip, copy | 0.8168 | 0.8179 | 0.8205 |
| other clip, copy_seen | 0.8192 | 0.8214 | 0.8225 |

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

## Error by distance in the future

| Step | Later frames | Until | surprise | copy | copy_seen | surprise, shuffled frames | copy - surprise |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | 1-2 | 0.2 s | 0.5570 | 0.7086 | 0.7429 | 0.5797 | +0.1517 (+0.1504 to +0.1530), 100% |
| 1 | 3-4 | 0.4 s | 0.5555 | 0.7399 | 0.7596 | 0.5746 | +0.1843 (+0.1832 to +0.1855), 100% |
| 1 | 5-6 | 0.6 s | 0.5756 | 0.7155 | 0.7477 | 0.5832 | +0.1399 (+0.1379 to +0.1420), 100% |
| 1 | 7-8 | 0.8 s | 0.5701 | 0.7102 | 0.7679 | 0.5737 | +0.1401 (+0.1388 to +0.1414), 100% |
| 2 | 1-2 | 0.4 s | 0.5597 | 0.7173 | 0.7445 | 0.5831 | +0.1575 (+0.1559 to +0.1592), 100% |
| 2 | 3-4 | 0.8 s | 0.5616 | 0.7421 | 0.7584 | 0.5782 | +0.1804 (+0.1789 to +0.1820), 100% |
| 2 | 5-6 | 1.2 s | 0.5790 | 0.7267 | 0.7556 | 0.5857 | +0.1477 (+0.1453 to +0.1502), 100% |
| 2 | 7-8 | 1.6 s | 0.5763 | 0.7201 | 0.7704 | 0.5763 | +0.1438 (+0.1417 to +0.1458), 100% |
| 3 | 1-2 | 0.6 s | 0.5621 | 0.7227 | 0.7459 | 0.5842 | +0.1606 (+0.1573 to +0.1640), 100% |
| 3 | 3-4 | 1.2 s | 0.5656 | 0.7469 | 0.7605 | 0.5798 | +0.1813 (+0.1783 to +0.1847), 100% |
| 3 | 5-6 | 1.8 s | 0.5818 | 0.7349 | 0.7601 | 0.5845 | +0.1532 (+0.1490 to +0.1574), 100% |
| 3 | 7-8 | 2.4 s | 0.5808 | 0.7293 | 0.7739 | 0.5782 | +0.1485 (+0.1450 to +0.1519), 100% |

- shuffled frames: later frames in a random order.
- shuffled tubelets: pairs of later frames in a random order.
- other clip: later frames of another clip.
- copy: the last context tubelet, encoded without the future. copy_seen: the same tubelet from the encoding of the whole window, which has seen the future.
