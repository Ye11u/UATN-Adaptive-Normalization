# Experiment summary

Worst-case scope: corrupted inputs, B ≤ 4, locally class-concentrated ordering.

## Worst-case balanced accuracy

| method | mean | std | min |
| --- | --- | --- | --- |
| shift_only | 0.3052 | 0.0136 | 0.2933 |
| source | 0.2926 | 0.0283 | 0.2600 |
| uncertainty_aware | 0.2919 | 0.0272 | 0.2622 |
| tema | 0.2867 | 0.0656 | 0.2200 |
| ttn | 0.2504 | 0.0485 | 0.1978 |
| fixed | 0.2489 | 0.0379 | 0.2067 |
| bias_variance | 0.1852 | 0.0362 | 0.1600 |
| tbn | 0.1659 | 0.0013 | 0.1644 |

| seed | corruption | severity | batch_size | stream_alpha | method | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | brightness | 5 | 1 | 0.1 | bias_variance | 0.1689 |
| 22 | brightness | 5 | 1 | 0.1 | bias_variance | 0.2267 |
| 33 | brightness | 5 | 1 | 0.1 | bias_variance | 0.1600 |
| 11 | brightness | 5 | 1 | 0.1 | fixed | 0.2067 |
| 22 | brightness | 5 | 1 | 0.1 | fixed | 0.2800 |
| 33 | brightness | 5 | 1 | 0.1 | fixed | 0.2600 |
| 11 | gaussian_noise | 5 | 4 | 0.1 | shift_only | 0.3200 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | shift_only | 0.2933 |
| 33 | brightness | 5 | 1 | 0.1 | shift_only | 0.3022 |
| 11 | brightness | 5 | 1 | 0.1 | source | 0.2600 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | source | 0.3067 |
| 33 | brightness | 5 | 1 | 0.1 | source | 0.3111 |
| 11 | gaussian_noise | 3 | 1 | 0.1 | tbn | 0.1667 |
| 22 | gaussian_noise | 3 | 1 | 0.1 | tbn | 0.1667 |
| 33 | gaussian_noise | 5 | 1 | 0.1 | tbn | 0.1644 |
| 11 | gaussian_noise | 5 | 4 | 0.1 | tema | 0.2200 |
| 22 | brightness | 5 | 1 | 0.1 | tema | 0.3511 |
| 33 | gaussian_noise | 5 | 4 | 0.1 | tema | 0.2889 |
| 11 | gaussian_noise | 5 | 1 | 0.1 | ttn | 0.2933 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | ttn | 0.2600 |
| 33 | brightness | 5 | 1 | 0.1 | ttn | 0.1978 |
| 11 | brightness | 5 | 1 | 0.1 | uncertainty_aware | 0.2622 |
| 22 | gaussian_noise | 5 | 1 | 0.1 | uncertainty_aware | 0.2978 |
| 33 | brightness | 5 | 1 | 0.1 | uncertainty_aware | 0.3156 |

## Paired worst-case difference from Source BN (percentage points)

| seed | bias_variance | fixed | shift_only | source | tbn | tema | ttn | uncertainty_aware |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | -9.1111 | -5.3333 | 6.0000 | 0.0000 | -9.3333 | -4.0000 | 3.3333 | 0.2222 |
| 22 | -8.0000 | -2.6667 | -1.3333 | 0.0000 | -14.0000 | 4.4444 | -4.6667 | -0.8889 |
| 33 | -15.1111 | -5.1111 | -0.8889 | 0.0000 | -14.6667 | -2.2222 | -11.3333 | 0.4444 |

## Full corrupted grid: worst and bottom 10% (per seed, then averaged)

| method | worst | bottom_10pct |
| --- | --- | --- |
| bias_variance | 0.1852 | 0.1852 |
| fixed | 0.2489 | 0.2489 |
| shift_only | 0.3052 | 0.3093 |
| source | 0.2926 | 0.2926 |
| tbn | 0.1659 | 0.1659 |
| tema | 0.2867 | 0.2933 |
| ttn | 0.2504 | 0.2504 |
| uncertainty_aware | 0.2919 | 0.2919 |

## Mean metrics across conditions

| method | accuracy | balanced_accuracy | worst_class_accuracy | nll |
| --- | --- | --- | --- | --- |
| bias_variance | 0.4171 | 0.4171 | 0.1219 | 2.4496 |
| fixed | 0.3702 | 0.3702 | 0.0581 | 1.9627 |
| shift_only | 0.4564 | 0.4564 | 0.0911 | 1.9054 |
| source | 0.4124 | 0.4124 | 0.0300 | 4.4065 |
| tbn | 0.2894 | 0.2894 | 0.0525 | 2.4553 |
| tema | 0.4502 | 0.4502 | 0.1011 | 2.6245 |
| ttn | 0.4309 | 0.4309 | 0.0969 | 2.1950 |
| uncertainty_aware | 0.4378 | 0.4378 | 0.0467 | 3.3118 |

## Clean reference at B=1, shuffled ordering

| method | balanced_accuracy |
| --- | --- |
| bias_variance | 0.9267 |
| fixed | 0.2822 |
| shift_only | 0.6111 |
| source | 0.9370 |
| tbn | 0.1667 |
| tema | 0.7748 |
| ttn | 0.6763 |
| uncertainty_aware | 0.9356 |

## Mean interpolation weights by batch size

| method | B=1 | B=4 |
| --- | --- | --- |
| bias_variance | 0.0777 | 0.2284 |
| fixed | 0.5000 | 0.5000 |
| shift_only | 0.3148 | 0.2304 |
| source | 0.0000 | 0.0000 |
| tbn | 1.0000 | 1.0000 |
| tema | 0.7762 | 0.7852 |
| ttn | 0.2737 | 0.2737 |
| uncertainty_aware | 0.0150 | 0.0774 |

## One-sided paired Wilcoxon tests on per-seed worst cases

| baseline | n | mean_difference | ci95_low | ci95_high | p_raw | p_holm |
| --- | --- | --- | --- | --- | --- | --- |
| tbn | 3 | 0.1259 | 0.0956 | 0.1511 | nan | nan |
| shift_only | 3 | -0.0133 | -0.0578 | 0.0133 | nan | nan |

Interpret p-values only for the confirmatory seed set. With fewer than six non-zero pairs, the script reports no test. Holm correction covers only the two pre-registered primary comparisons.