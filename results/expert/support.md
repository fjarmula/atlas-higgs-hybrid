| kind | name | condition | class | n | signal | background | purity |
|---|---|---|---|---|---|---|---|
| interval | DER_mass_vis:LOW | DER_mass_vis < 56.0 | 0 | 2397 | 391 | 2006 | 0.8369 |
| interval | (no fact) | 56.0 <= DER_mass_vis < 79.9 | 0 | 4804 | 1738 | 3066 | 0.6382 |
| interval | DER_mass_vis:WINDOW | 79.9 <= DER_mass_vis < 117.5 | 1 | 3600 | 1902 | 1698 | 0.5283 |
| interval | DER_mass_vis:HIGH | 117.5 <= DER_mass_vis | 0 | 1199 | 80 | 1119 | 0.9333 |
| interval | PRI_tau_pt:LOW | PRI_tau_pt < 25.8 | 0 | 3605 | 594 | 3011 | 0.8352 |
| interval | (no fact) | 25.8 <= PRI_tau_pt < 41.2 | 0 | 4797 | 1614 | 3183 | 0.6635 |
| interval | PRI_tau_pt:HIGH | 41.2 <= PRI_tau_pt | 1 | 3598 | 1903 | 1695 | 0.5289 |
| rule | R1 | IF DER_mass_vis:WINDOW AND PRI_tau_pt:HIGH THEN 1 | 1 | 1637 | 1184 | 453 | 0.7233 |
| rule | R2 | IF DER_mass_vis:HIGH THEN 0 | 0 | 1199 | 80 | 1119 | 0.9333 |
| rule | R3 | IF DER_mass_vis:LOW THEN 0 | 0 | 2397 | 391 | 2006 | 0.8369 |
| rule | R4 | IF PRI_tau_pt:LOW THEN 0 | 0 | 3605 | 594 | 3011 | 0.8352 |
