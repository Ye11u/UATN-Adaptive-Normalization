# Experiment summary

Worst-case scope: corrupted inputs, B ≤ 4, locally class-concentrated ordering.

## Worst-case balanced accuracy

| method | mean | std | min |
| --- | --- | --- | --- |
| shift_only | 0.3052 | 0.0136 | 0.2933 |
| uatn_v2 | 0.3022 | 0.0395 | 0.2711 |
| source | 0.2926 | 0.0283 | 0.2600 |
| uncertainty_aware | 0.2919 | 0.0272 | 0.2622 |
| tbn | 0.1659 | 0.0013 | 0.1644 |

| seed | corruption | severity | batch_size | stream_alpha | method | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | gaussian_noise | 5 | 4 | 0.1 | shift_only | 0.3200 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | shift_only | 0.2933 |
| 33 | brightness | 5 | 1 | 0.1 | shift_only | 0.3022 |
| 11 | brightness | 5 | 1 | 0.1 | source | 0.2600 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | source | 0.3067 |
| 33 | brightness | 5 | 1 | 0.1 | source | 0.3111 |
| 11 | gaussian_noise | 3 | 1 | 0.1 | tbn | 0.1667 |
| 22 | gaussian_noise | 3 | 1 | 0.1 | tbn | 0.1667 |
| 33 | gaussian_noise | 5 | 1 | 0.1 | tbn | 0.1644 |
| 11 | brightness | 5 | 1 | 0.1 | uatn_v2 | 0.2889 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | uatn_v2 | 0.2711 |
| 33 | brightness | 5 | 1 | 0.1 | uatn_v2 | 0.3467 |
| 11 | brightness | 5 | 1 | 0.1 | uncertainty_aware | 0.2622 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | uncertainty_aware | 0.2978 |
| 33 | brightness | 5 | 1 | 0.1 | uncertainty_aware | 0.3156 |

## Paired worst-case difference from Source BN (percentage points)

| seed | shift_only | source | tbn | uatn_v2 | uncertainty_aware |
| --- | --- | --- | --- | --- | --- |
| 11 | 6.0000 | 0.0000 | -9.3333 | 2.8889 | 0.2222 |
| 22 | -1.3333 | 0.0000 | -14.0000 | -3.5556 | -0.8889 |
| 33 | -0.8889 | 0.0000 | -14.6667 | 3.5556 | 0.4444 |

## Full corrupted grid: worst and bottom 10% (per seed, then averaged)

| method | worst | bottom_10pct |
| --- | --- | --- |
| shift_only | 0.3052 | 0.3093 |
| source | 0.2926 | 0.2926 |
| tbn | 0.1659 | 0.1659 |
| uatn_v2 | 0.3022 | 0.3059 |
| uncertainty_aware | 0.2919 | 0.2919 |

## Mean metrics across conditions

| method | accuracy | balanced_accuracy | worst_class_accuracy | nll |
| --- | --- | --- | --- | --- |
| shift_only | 0.4564 | 0.4564 | 0.0911 | 1.9054 |
| source | 0.4124 | 0.4124 | 0.0300 | 4.4065 |
| tbn | 0.2894 | 0.2894 | 0.0525 | 2.4553 |
| uatn_v2 | 0.4554 | 0.4554 | 0.0858 | 2.6122 |
| uncertainty_aware | 0.4378 | 0.4378 | 0.0467 | 3.3118 |

## Clean reference at B=1, shuffled ordering

| method | balanced_accuracy |
| --- | --- |
| shift_only | 0.6111 |
| source | 0.9370 |
| tbn | 0.1667 |
| uatn_v2 | 0.8704 |
| uncertainty_aware | 0.9356 |

## Mean interpolation weights by batch size

| method | B=1 | B=4 |
| --- | --- | --- |
| shift_only | 0.3148 | 0.2304 |
| source | 0.0000 | 0.0000 |
| tbn | 1.0000 | 1.0000 |
| uatn_v2 | 0.1037 | 0.0993 |
| uncertainty_aware | 0.0150 | 0.0774 |

## One-sided paired Wilcoxon tests on per-seed worst cases

| baseline | n | mean_difference | ci95_low | ci95_high | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| tbn | 3 | 0.1363 | 0.1044 | 0.1822 | nan | nan |
| shift_only | 3 | -0.0030 | -0.0311 | 0.0444 | nan | nan |

Interpret p-values only for the confirmatory seed set. With fewer than six non-zero pairs, the script reports no test. Holm correction covers only the two pre-registered primary comparisons.