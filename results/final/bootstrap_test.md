# Bootstrap 95% intervals of the test table

1000 resamples of the 4000 test events with replacement, seed 42; percentile intervals.
Models are fixed, so seed noise (F8) is not included. Paired differences use the
same resamples for both rows; 'beyond noise' means the interval excludes 0.
Point values as in `table_test.md`.

| System | coverage | accuracy_on_decided | recall_star |
|---|---|---|---|
| Baseline MLP | 1.000 (1.000 to 1.000) | 0.780 (0.767 to 0.792) | 0.605 (0.581 to 0.632) |
| Expert | 0.609 (0.594 to 0.622) | 0.814 (0.799 to 0.829) | 0.292 (0.269 to 0.315) |
| Baseline hybrid | 0.644 (0.630 to 0.659) | 0.857 (0.844 to 0.870) | 0.339 (0.316 to 0.363) |
| Tuned MLP | 1.000 (1.000 to 1.000) | 0.784 (0.772 to 0.797) | 0.619 (0.595 to 0.644) |
| Tuned hybrid | 0.637 (0.622 to 0.652) | 0.861 (0.848 to 0.874) | 0.333 (0.309 to 0.357) |

## Paired differences

| A - B | metric | diff | 95% interval | beyond noise |
|---|---|---|---|---|
| Tuned MLP - Baseline MLP | coverage | +0.0000 | +0.0000 to +0.0000 | no |
| Tuned MLP - Baseline MLP | accuracy_on_decided | +0.0043 | -0.0012 to +0.0098 | no |
| Tuned MLP - Baseline MLP | recall_star | +0.0139 | +0.0036 to +0.0248 | yes |
| Tuned hybrid - Baseline hybrid | coverage | -0.0073 | -0.0128 to -0.0015 | yes |
| Tuned hybrid - Baseline hybrid | accuracy_on_decided | +0.0038 | -0.0002 to +0.0079 | no |
| Tuned hybrid - Baseline hybrid | recall_star | -0.0059 | -0.0134 to +0.0022 | no |
| Baseline hybrid - Expert | coverage | +0.0357 | +0.0250 to +0.0470 | yes |
| Baseline hybrid - Expert | accuracy_on_decided | +0.0433 | +0.0347 to +0.0518 | yes |
| Baseline hybrid - Expert | recall_star | +0.0474 | +0.0312 to +0.0626 | yes |
| Expert - Baseline MLP | coverage | -0.3912 | -0.4065 to -0.3778 | yes |
| Expert - Baseline MLP | accuracy_on_decided | +0.0334 | +0.0190 to +0.0465 | yes |
| Expert - Baseline MLP | recall_star | -0.3136 | -0.3400 to -0.2881 | yes |
| Baseline hybrid - Baseline MLP | coverage | -0.3555 | -0.3700 to -0.3410 | yes |
| Baseline hybrid - Baseline MLP | accuracy_on_decided | +0.0767 | +0.0664 to +0.0868 | yes |
| Baseline hybrid - Baseline MLP | recall_star | -0.2662 | -0.2881 to -0.2430 | yes |
