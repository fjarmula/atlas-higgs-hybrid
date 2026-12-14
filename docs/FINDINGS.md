# Findings

Append-only log of experiments and what they showed. One entry per experiment: setup,
numbers, where the numbers live, and the interpretation. Entries are never edited or
deleted after their commit; a later entry that corrects or replaces one says
"supersedes Fn" and the old entry stays.

Numbers are copied from the files named in each entry, which code writes. Metrics are
unweighted. "val" is the 4,000-event validation split, "test" the 4,000-event test split.

## F1. Baseline MLP (C2), 2026-12-14

- **Setup:** 2 x 32 ReLU, Adam lr 1e-3, batch 64, no dropout, no weight decay, early
  stopping on val loss (patience 20, cap 300), seed 42, 4 z-scored inputs (D13, D16).
- **Numbers:** best epoch 63 of 83; val macro-F1 0.7359, accuracy 0.771, AUC 0.835;
  test accuracy 0.780, Recall* 0.605.
- **Files:** `results/baseline/summary.json`, `results/final/table_test.md`.
- **Interpretation:** the training curve flattens early (best epoch 63), so the model
  stops for lack of signal in the inputs, not for lack of epochs. Whether 0.78 is a
  model limit or an input limit is not answered by this run alone (see F6 onward).

## F2. Expert system R1 to R4 (C3), 2026-12-14

- **Setup:** facts at training quantiles of `DER_mass_vis` (LOW / WINDOW / HIGH) and
  `PRI_tau_pt` (LOW / HIGH); one signal rule (R1: WINDOW mass and HIGH tau), three
  background rules (R2 HIGH mass, R3 LOW mass, R4 LOW tau) (D19 to D21).
- **Numbers:** train support: R1 purity 0.723 (1,637 events), R2 0.933, R3 0.837,
  R4 0.835. Coverage / accuracy on decided: train 0.609 / 0.814, val 0.598 / 0.813,
  test 0.609 / 0.814. Test Recall* 0.292.
- **Files:** `results/expert/support.md`, `results/expert/summary.json`,
  `results/final/table_test.md`.
- **Interpretation:** train, val and test agree to 0.01, so the rules do not overfit.
  The weak point is the signal side: the best signal region on these two features
  (R1) is 72% pure, and the per-feature signal intervals (WINDOW, HIGH tau) are only
  53% pure. Lepton pT deciles span signal fraction 0.30 to 0.39 and MET deciles
  0.24 to 0.50, so neither gave a firm fact (D19). Whether finer cells could do better
  is tested in F10.

## F3. Baseline hybrid (C4), 2026-12-14

- **Setup:** brief policy, thresholds 0.50 / 0.20 / 0.80, on the saved C2 and C3
  outputs (D25).
- **Numbers:** test coverage 0.644, accuracy on decided 0.857, Recall* 0.339,
  1,422 reviews (657 positives). Val reasons: agree 2,219, disagree 172,
  uncertain_confident 333, uncertain_band 1,276.
- **Files:** `results/hybrid/summary.json`, `results/hybrid/table_test.md`.
- **Interpretation:** the hybrid gains about 4 points of accuracy over the expert at
  similar coverage, mostly because agreement filters out events the MLP is unsure of.
  The cost is Recall*: on val, 1,276 of the 1,448 reviews (88%) are events where the
  expert is silent and the MLP sits in the 0.20 to 0.80 band. Whether 0.857 at 0.644 beats
  the MLP alone at the same coverage is tested in F9.

## F4. TPE tuning and random control (C5), 2026-12-14

- **Setup:** 40 trials per sampler, same space (depth 1 to 3, width 8 to 128, dropout,
  lr, batch, weight decay), trial 0 = baseline, one seed (42) for every trial,
  selection by val macro-F1 (D14, D29, D30).
- **Numbers:** best val macro-F1: TPE 0.7395 (trial 38: 3 x 85, lr 1.06e-4, dropout
  0.16), random 0.7389 (trial 10: 3 x 31), baseline 0.7359. Best-so-far after 10 / 20 /
  40 trials: TPE 0.7363 / 0.7386 / 0.7395; random 0.7363 / 0.7389 / 0.7389. Trials above
  the baseline: TPE 17 of 40, random 11 of 40. Val AUC of the TPE pick 0.8343, below the
  baseline's 0.8351. Test: tuned MLP accuracy 0.784 (baseline 0.780), tuned hybrid
  coverage 0.637, accuracy on decided 0.861.
- **Files:** `results/tuning/trials.csv`, `results/tuning/best_so_far.csv`,
  `results/tuning/summary.json`, `results/final/table_test.md`.
- **Interpretation:** TPE and random end 0.0006 apart; TPE places more trials above the
  baseline, but its final edge is far below any plausible noise level. The whole
  tuning gain is +0.0036 macro-F1 on val, and AUC did not improve, so ranking did not
  get better; only the 0.50 cut moved slightly.

## F5. Review notes on C5 (PR #6), 2026-12-14

- **Note 2:** the validation rows of the five-row table are optimistic for the tuned
  model, because validation picked it (max of 80 trials). Only test rows are reported
  as results.
- **Note 3:** the +0.0036 val macro-F1 gain is one seed and may be seed noise. Tested
  in F8 (seed spread and paired bootstrap).
- **Interpretation:** until F8, the claim is "tuning did not measurably improve the
  MLP", not "tuning improved it".

## F6. Pipeline audit (C5b), 2026-12-14

- **Setup:** read-only audit (Sonnet subagent, spot-checked) of leakage, label mapping,
  missing values, scaling, early stopping, seeding, metric and policy definitions, and
  the sample, against `src/atlas_hybrid/` and the saved outputs.
- **Numbers:** split sizes 12,000 / 4,000 / 4,000 with signal fraction 0.3426 / 0.3428 /
  0.3428; sample 0.3427 against 0.3427 in the full training partition (250,000 events);
  no EventId in two splits; 0 missing values in the four features; recomputed val
  macro-F1 from the saved predictions equals the summary (0.7359). Train skewness:
  tau pT 3.9, lepton pT 3.1, MET 27.7 (max 2,843 GeV), visible mass 2.9. References on
  val: majority class accuracy 0.657; logistic regression accuracy 0.668, AUC 0.679.
  The MLP predicts signal for 29% of val events against 34% true signal.
- **Files:** none written; checks are reproducible from `data/processed/events.csv` and
  `results/runs/*/predictions.csv`.
- **Interpretation:** nothing found that lowers the scores. Two minor notes: MET is very
  heavy-tailed, so a log transform of the inputs is worth one cheap experiment; the
  baseline stage does not pin torch to one thread (tune and final do), which
  `make reproduce` has not caught failing on this machine but does not guarantee
  elsewhere. Logistic regression barely beats the majority class because the signal
  sits in a visible-mass window, which a linear model cannot express.
