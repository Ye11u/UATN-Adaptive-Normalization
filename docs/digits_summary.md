# Experiment summary

Worst-case scope: corrupted inputs, B ≤ 4, locally class-concentrated ordering.

## Worst-case balanced accuracy

| method | mean | std | min |
| --- | --- | --- | --- |
| fixed | 0.8678 | 0.0125 | 0.8568 |
| shift_only | 0.6175 | 0.1459 | 0.5239 |
| tbn | 0.6116 | 0.1214 | 0.4763 |
| batch_only | 0.1929 | 0.0895 | 0.1000 |
| class_only | 0.1920 | 0.0883 | 0.1000 |
| bias_variance | 0.1920 | 0.0883 | 0.1000 |
| source | 0.1920 | 0.0883 | 0.1000 |
| uncertainty_aware | 0.1913 | 0.0873 | 0.1000 |

| seed | corruption | severity | batch_size | stream_alpha | method | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | contrast | 5 | 1 | 0.1 | batch_only | 0.1000 |
| 22 | contrast | 5 | 1 | 0.1 | batch_only | 0.2000 |
| 33 | contrast | 5 | 1 | 0.1 | batch_only | 0.2786 |
| 11 | contrast | 5 | 1 | 0.1 | bias_variance | 0.1000 |
| 22 | contrast | 5 | 1 | 0.1 | bias_variance | 0.2000 |
| 33 | contrast | 5 | 1 | 0.1 | bias_variance | 0.2760 |
| 11 | contrast | 5 | 1 | 0.1 | class_only | 0.1000 |
| 22 | contrast | 5 | 1 | 0.1 | class_only | 0.2000 |
| 33 | contrast | 5 | 1 | 0.1 | class_only | 0.2760 |
| 11 | gaussian_noise | 5 | 4 | 0.1 | fixed | 0.8568 |
| 22 | contrast | 5 | 4 | 0.1 | fixed | 0.8814 |
| 33 | contrast | 5 | 4 | 0.1 | fixed | 0.8652 |
| 11 | contrast | 5 | 1 | 0.1 | shift_only | 0.5239 |
| 22 | contrast | 5 | 1 | 0.1 | shift_only | 0.5429 |
| 33 | contrast | 5 | 4 | 0.1 | shift_only | 0.7856 |
| 11 | contrast | 5 | 1 | 0.1 | source | 0.1000 |
| 22 | contrast | 5 | 1 | 0.1 | source | 0.2000 |
| 33 | contrast | 5 | 1 | 0.1 | source | 0.2760 |
| 11 | gaussian_noise | 5 | 1 | 0.1 | tbn | 0.7110 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | tbn | 0.6476 |
| 33 | brightness | 5 | 1 | 0.1 | tbn | 0.4763 |
| 11 | contrast | 5 | 1 | 0.1 | uncertainty_aware | 0.1000 |
| 22 | contrast | 5 | 1 | 0.1 | uncertainty_aware | 0.2000 |
| 33 | contrast | 5 | 1 | 0.1 | uncertainty_aware | 0.2740 |

## Paired worst-case difference from Source BN (percentage points)

| seed | batch_only | bias_variance | class_only | fixed | shift_only | source | tbn | uncertainty_aware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 0.0000 | 0.0000 | 0.0000 | 75.6822 | 42.3944 | 0.0000 | 61.0990 | 0.0000 |
| 22 | 0.0000 | 0.0000 | 0.0000 | 68.1376 | 34.2857 | 0.0000 | 44.7574 | 0.0000 |
| 33 | 0.2581 | 0.0000 | 0.0000 | 58.9155 | 50.9623 | 0.0000 | 20.0294 | -0.2071 |

## Full corrupted grid: worst and bottom 10% (per seed, then averaged)

| method | worst | bottom_10pct |
| --- | --- | --- |
| batch_only | 0.1929 | 0.2103 |
| bias_variance | 0.1920 | 0.3403 |
| class_only | 0.1920 | 0.2173 |
| fixed | 0.8648 | 0.8737 |
| shift_only | 0.6160 | 0.6472 |
| source | 0.1920 | 0.1920 |
| tbn | 0.6116 | 0.6215 |
| uncertainty_aware | 0.1913 | 0.2119 |

## Mean metrics across conditions

| method | accuracy | balanced_accuracy | worst_class_accuracy | nll |
| --- | --- | --- | --- | --- |
| batch_only | 0.7309 | 0.7327 | 0.4163 | 1.0041 |
| bias_variance | 0.8402 | 0.8415 | 0.6010 | 0.6306 |
| class_only | 0.7174 | 0.7193 | 0.4129 | 1.1967 |
| fixed | 0.9245 | 0.9254 | 0.6865 | 0.2662 |
| shift_only | 0.8559 | 0.8573 | 0.5749 | 0.4020 |
| source | 0.6768 | 0.6787 | 0.3558 | 1.4377 |
| tbn | 0.8013 | 0.8020 | 0.4711 | 0.7202 |
| uncertainty_aware | 0.7226 | 0.7244 | 0.4128 | 1.0874 |

## Clean reference at B=1, shuffled ordering

| method | balanced_accuracy |
| --- | --- |
| batch_only | 0.9802 |
| bias_variance | 0.9802 |
| class_only | 0.9802 |
| fixed | 0.9404 |
| shift_only | 0.9780 |
| source | 0.9802 |
| tbn | 0.6517 |
| uncertainty_aware | 0.9802 |

## Mean interpolation weights by batch size

| method | B=1 | B=4 | B=16 |
| --- | --- | --- | --- |
| batch_only | 0.0119 | 0.0353 | 0.0831 |
| bias_variance | 0.0010 | 0.1265 | 0.2327 |
| class_only | 0.0000 | 0.0434 | 0.0568 |
| fixed | 0.5000 | 0.5000 | 0.5000 |
| shift_only | 0.1614 | 0.1304 | 0.1218 |
| source | 0.0000 | 0.0000 | 0.0000 |
| tbn | 1.0000 | 1.0000 | 1.0000 |
| uncertainty_aware | 0.0060 | 0.0398 | 0.0710 |

## One-sided paired Wilcoxon tests on per-seed worst cases

| baseline | n | mean_difference | ci95_low | ci95_high | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| tbn | 3 | -0.4203 | -0.6110 | -0.2024 | nan | nan |
| shift_only | 3 | -0.4262 | -0.5117 | -0.3429 | nan | nan |

Interpret p-values only for the confirmatory seed set. With fewer than six non-zero pairs, the script reports no test. Holm correction covers only the two pre-registered primary comparisons.