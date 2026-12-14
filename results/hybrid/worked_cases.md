# Worked cases (test split)

Each case is the test event with the lowest EventId in its group. Case A: accepted because the expert agrees with the MLP on class 1. Case B: sent to review because the expert disagrees with the MLP.

| Field | Case A | Case B |
|---|---|---|
| EventId | 100187 | 100741 |
| PRI_tau_pt (GeV) | 61.366 | 44.389 |
| PRI_lep_pt (GeV) | 41.770 | 29.785 |
| PRI_met (GeV) | 29.730 | 99.451 |
| DER_mass_vis (GeV) | 99.219 | 53.649 |
| Facts | DER_mass_vis:WINDOW, PRI_tau_pt:HIGH | DER_mass_vis:LOW, PRI_tau_pt:HIGH |
| Fired rules | R1 | R3 |
| Expert output | 1 | 0 |
| MLP p | 0.8643 | 0.8011 |
| MLP class (p >= 0.50) | 1 | 1 |
| Hybrid decision | accept class 1 | review |
| Reason | agree | disagree |
| True label | 0 | 1 |
