# Ceiling probe (train and validation only)

## P1 Reference models on the 4 features (validation)

| model | macro_f1 | accuracy | roc_auc |
|---|---|---|---|
| Baseline MLP | 0.7359 | 0.771 | 0.8351 |
| HGB | 0.7261 | 0.76 | 0.8217 |
| k-NN | 0.7105 | 0.7465 | 0.8087 |
| Logistic regression | 0.5131 | 0.668 | 0.6793 |


k-NN k chosen by 5-fold stratified CV log-loss on train: k = 63.


## P2 HGB learning curve (validation)

| fraction | n_train | macro_f1 | accuracy | roc_auc |
|---|---|---|---|---|
| 0.25 | 3000 | 0.7086 | 0.7415 | 0.801 |
| 0.5 | 6000 | 0.7207 | 0.755 | 0.8166 |
| 1.0 | 12000 | 0.7261 | 0.76 | 0.8217 |


## P3 Seed spread of the MLP (validation)


### baseline

| seed | best_epoch | macro_f1 | accuracy | roc_auc |
|---|---|---|---|---|
| 0 | 33 | 0.7371 | 0.7745 | 0.8363 |
| 1 | 64 | 0.7391 | 0.7725 | 0.8364 |
| 2 | 85 | 0.7375 | 0.774 | 0.8348 |
| 3 | 81 | 0.7331 | 0.7672 | 0.8361 |
| 4 | 73 | 0.7422 | 0.777 | 0.8356 |
| 5 | 52 | 0.7394 | 0.7725 | 0.8359 |
| 6 | 74 | 0.7341 | 0.7695 | 0.8343 |
| 7 | 27 | 0.7348 | 0.771 | 0.8337 |
| 8 | 56 | 0.7379 | 0.7725 | 0.8363 |
| 9 | 48 | 0.7385 | 0.773 | 0.8358 |


| stat | macro_f1 | accuracy | roc_auc |
|---|---|---|---|
| mean | 0.7374 | 0.7724 | 0.8355 |
| std | 0.0027 | 0.0027 | 0.0009 |
| min | 0.7331 | 0.7672 | 0.8337 |
| max | 0.7422 | 0.777 | 0.8364 |


### tuned

| seed | best_epoch | macro_f1 | accuracy | roc_auc |
|---|---|---|---|---|
| 0 | 107 | 0.7351 | 0.7708 | 0.8345 |
| 1 | 96 | 0.7361 | 0.7722 | 0.835 |
| 2 | 118 | 0.7384 | 0.7718 | 0.835 |
| 3 | 74 | 0.7367 | 0.7718 | 0.8341 |
| 4 | 112 | 0.7405 | 0.7745 | 0.834 |
| 5 | 148 | 0.7355 | 0.7708 | 0.8351 |
| 6 | 105 | 0.7382 | 0.7735 | 0.8343 |
| 7 | 155 | 0.7368 | 0.7705 | 0.8346 |
| 8 | 90 | 0.7344 | 0.7698 | 0.8329 |
| 9 | 161 | 0.7384 | 0.7712 | 0.8345 |


| stat | macro_f1 | accuracy | roc_auc |
|---|---|---|---|
| mean | 0.737 | 0.7717 | 0.8344 |
| std | 0.0019 | 0.0014 | 0.0007 |
| min | 0.7344 | 0.7698 | 0.8329 |
| max | 0.7405 | 0.7745 | 0.8351 |


Paired bootstrap, macro-F1 (tuned minus baseline, seed 42): observed 0.0035, mean 0.0035, 95% interval [-0.0025, 0.0097], 1000 resamples.


## P4 Accuracy vs coverage (validation)


### baseline_mlp

| target_coverage | decided | accuracy |
|---|---|---|
| 0.4 | 1600 | 0.9206 |
| 0.5 | 2000 | 0.9045 |
| 0.6 | 2400 | 0.8788 |
| 0.609 | 2436 | 0.8777 |
| 0.7 | 2800 | 0.8496 |
| 0.8 | 3200 | 0.825 |
| 1.0 | 4000 | 0.771 |


### hgb

| target_coverage | decided | accuracy |
|---|---|---|
| 0.4 | 1600 | 0.9144 |
| 0.5 | 2000 | 0.893 |
| 0.6 | 2400 | 0.8671 |
| 0.609 | 2436 | 0.8649 |
| 0.7 | 2800 | 0.8432 |
| 0.8 | 3200 | 0.8137 |
| 1.0 | 4000 | 0.76 |


Expert system: coverage 0.5978, accuracy on decided 0.8130.


## P5 Expert oracle (rule cells ranked by train purity; validation)


### 2D mass x tau_pt

| target_coverage | cells | train_coverage | val_coverage | val_accuracy |
|---|---|---|---|---|
| 0.4 | 38 | 0.4116 | 0.3972 | 0.8628 |
| 0.5 | 49 | 0.5088 | 0.4993 | 0.8428 |
| 0.6 | 59 | 0.6034 | 0.5917 | 0.82 |
| 0.609 | 61 | 0.6194 | 0.609 | 0.8186 |
| 0.7 | 70 | 0.7 | 0.6987 | 0.7975 |
| 0.8 | 82 | 0.8133 | 0.8153 | 0.7691 |
| 1.0 | 100 | 1.0 | 1.0 | 0.7315 |


### 3D mass x tau_pt x PRI_met

| target_coverage | cells | train_coverage | val_coverage | val_accuracy |
|---|---|---|---|---|
| 0.4 | 92 | 0.4066 | 0.4068 | 0.8758 |
| 0.5 | 118 | 0.5026 | 0.4988 | 0.8596 |
| 0.6 | 140 | 0.6009 | 0.5962 | 0.8285 |
| 0.609 | 141 | 0.6112 | 0.6055 | 0.827 |
| 0.7 | 158 | 0.7054 | 0.7045 | 0.8077 |
| 0.8 | 177 | 0.8043 | 0.801 | 0.7821 |
| 1.0 | 214 | 1.0 | 0.9992 | 0.7423 |


### 3D mass x tau_pt x PRI_lep_pt

| target_coverage | cells | train_coverage | val_coverage | val_accuracy |
|---|---|---|---|---|
| 0.4 | 88 | 0.4039 | 0.4088 | 0.8281 |
| 0.5 | 104 | 0.5002 | 0.4985 | 0.821 |
| 0.6 | 130 | 0.6029 | 0.602 | 0.8027 |
| 0.609 | 132 | 0.6113 | 0.6118 | 0.8014 |
| 0.7 | 155 | 0.7007 | 0.6973 | 0.7795 |
| 0.8 | 177 | 0.8023 | 0.799 | 0.7638 |
| 1.0 | 216 | 1.0 | 1.0 | 0.718 |


### AUC inside the expert-uncertain validation subset (n = 1609, signal fraction 0.4170)

| score | auc |
|---|---|
| PRI_tau_pt | 0.5969 |
| PRI_lep_pt | 0.4824 |
| PRI_met | 0.5218 |
| DER_mass_vis | 0.5407 |
| baseline_mlp_p | 0.7291 |
| hgb_p | 0.7129 |


## P6 30-feature diagnostic (outside the main table)


Inputs: 30 DER_* and PRI_* columns. Diagnostic only; not a result of the course pipeline.


| model | macro_f1 | accuracy | roc_auc |
|---|---|---|---|
| HGB (30 features) | 0.8083 | 0.8277 | 0.8972 |
| Baseline MLP config (30 features) | 0.8024 | 0.8267 | 0.896 |
