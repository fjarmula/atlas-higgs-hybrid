# C6 review queue of the final hybrids

Saved per-event outputs of the baseline and tuned hybrids (thresholds 0.50, 0.20,
0.80). Descriptive: no choice is made from these numbers. Medians in GeV;
'p in band' is the share with 0.20 < p < 0.80; accuracy only for decided slices.

## Baseline hybrid, val

| group | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 4000 | 1.0 | 0.3427 | 1.0 | 0.3472 | 0.2807 | 0.5082 |  | 32.179 | 40.492 | 34.5955 | 74.095 |
| accepted | 2552 | 0.638 | 0.2841 | 0.5288 | 0.2796 | 0.3592 | 0.2453 | 0.8534 | 27.5775 | 41.741 | 36.0045 | 72.7465 |
| reviewed | 1448 | 0.362 | 0.4461 | 0.4712 | 0.4663 | 0.1424 | 0.9717 |  | 34.9755 | 38.2835 | 30.28 | 74.5615 |

Reason codes:

| reason | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agree | 2219 | 0.5547 | 0.2749 | 0.4449 | 0.2724 | 0.356 | 0.2821 | 0.8499 | 25.671 | 40.864 | 34.999 | 74.092 |
| disagree | 172 | 0.043 | 0.5233 | 0.0656 | 0.4971 | 0.1918 | 0.7616 |  | 46.2465 | 44.4165 | 72.5535 | 88.4945 |
| uncertain_confident | 333 | 0.0833 | 0.3453 | 0.0839 | 0.3277 | 0.381 | 0.0 | 0.8769 | 35.409 | 45.924 | 42.477 | 68.482 |
| uncertain_band | 1276 | 0.319 | 0.4357 | 0.4055 | 0.4622 | 0.1357 | 1.0 |  | 34.2835 | 37.25 | 27.2355 | 74.2765 |

## Baseline hybrid, test

| group | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 4000 | 1.0 | 0.3427 | 1.0 | 0.3492 | 0.2841 | 0.4955 |  | 31.846 | 40.611 | 35.6615 | 73.5645 |
| accepted | 2578 | 0.6445 | 0.277 | 0.5208 | 0.2857 | 0.3599 | 0.2343 | 0.8569 | 27.7465 | 41.252 | 36.2025 | 71.672 |
| reviewed | 1422 | 0.3555 | 0.462 | 0.4792 | 0.4642 | 0.1469 | 0.9691 |  | 35.013 | 39.456 | 34.7745 | 74.5185 |

Reason codes:

| reason | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agree | 2238 | 0.5595 | 0.2641 | 0.4311 | 0.2726 | 0.356 | 0.2699 | 0.8548 | 25.5975 | 40.5045 | 35.547 | 72.7605 |
| disagree | 197 | 0.0493 | 0.4772 | 0.0686 | 0.5025 | 0.1795 | 0.7766 |  | 45.623 | 44.489 | 76.69 | 89.106 |
| uncertain_confident | 340 | 0.085 | 0.3618 | 0.0897 | 0.3718 | 0.3853 | 0.0 | 0.8706 | 35.6335 | 45.809 | 42.1385 | 69.1855 |
| uncertain_band | 1225 | 0.3063 | 0.4596 | 0.4106 | 0.4581 | 0.1416 | 1.0 |  | 34.172 | 38.856 | 30.155 | 74.285 |

## Tuned hybrid, val

| group | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 4000 | 1.0 | 0.3427 | 1.0 | 0.3575 | 0.2686 | 0.5557 |  | 32.179 | 40.492 | 34.5955 | 74.095 |
| accepted | 2510 | 0.6275 | 0.2801 | 0.5128 | 0.2862 | 0.3464 | 0.306 | 0.8526 | 27.5775 | 41.7325 | 35.856 | 73.6345 |
| reviewed | 1490 | 0.3725 | 0.4483 | 0.4872 | 0.4776 | 0.1375 | 0.9765 |  | 34.6445 | 38.4525 | 31.058 | 74.2015 |

Reason codes:

| reason | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agree | 2215 | 0.5537 | 0.2736 | 0.442 | 0.283 | 0.3432 | 0.3467 | 0.8501 | 25.715 | 40.84 | 35.087 | 74.482 |
| disagree | 176 | 0.044 | 0.5341 | 0.0686 | 0.503 | 0.1937 | 0.8011 |  | 45.1725 | 44.762 | 75.8645 | 82.362 |
| uncertain_confident | 295 | 0.0737 | 0.3288 | 0.0708 | 0.3104 | 0.371 | 0.0 | 0.8712 | 36.972 | 46.241 | 41.87 | 70.198 |
| uncertain_band | 1314 | 0.3285 | 0.4368 | 0.4187 | 0.4742 | 0.13 | 1.0 |  | 34.0745 | 37.6285 | 28.46 | 74.063 |

## Tuned hybrid, test

| group | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 4000 | 1.0 | 0.3427 | 1.0 | 0.3572 | 0.2721 | 0.5417 |  | 31.846 | 40.611 | 35.6615 | 73.5645 |
| accepted | 2549 | 0.6372 | 0.273 | 0.5077 | 0.2915 | 0.3446 | 0.2982 | 0.8607 | 27.837 | 41.389 | 36.141 | 72.467 |
| reviewed | 1451 | 0.3628 | 0.4652 | 0.4923 | 0.4726 | 0.1447 | 0.9697 |  | 34.609 | 39.354 | 34.939 | 74.1 |

Reason codes:

| reason | n | share | signal frac. | share of signal | mean p | mean abs(p-0.5) | p in band | accuracy | median PRI_tau_pt | median PRI_lep_pt | median PRI_met | median DER_mass_vis |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agree | 2249 | 0.5623 | 0.2641 | 0.4333 | 0.2835 | 0.3409 | 0.3379 | 0.8568 | 25.675 | 40.684 | 35.576 | 73.365 |
| disagree | 186 | 0.0465 | 0.4892 | 0.0664 | 0.5086 | 0.196 | 0.7634 |  | 44.9145 | 42.766 | 84.8095 | 84.7155 |
| uncertain_confident | 300 | 0.075 | 0.34 | 0.0744 | 0.3515 | 0.3723 | 0.0 | 0.89 | 37.518 | 45.88 | 41.576 | 69.9815 |
| uncertain_band | 1265 | 0.3162 | 0.4617 | 0.426 | 0.4673 | 0.1372 | 1.0 |  | 33.949 | 39.026 | 30.794 | 74.08 |
