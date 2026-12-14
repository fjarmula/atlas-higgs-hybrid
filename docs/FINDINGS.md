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

## F7. Reference models on the 4 features (C5b probe P1, P2), 2026-12-14

- **Setup:** fitted on train, scored on val. HistGradientBoosting (defaults, raw GeV
  inputs), k-NN on z-scored inputs with k chosen by 5-fold CV log-loss on train (k = 63),
  logistic regression, and the baseline MLP (seed 42). HGB learning curve on 25%, 50%,
  100% of train.
- **Numbers:** val macro-F1 / accuracy / AUC: MLP 0.7359 / 0.771 / 0.835; HGB 0.7261 /
  0.760 / 0.822; k-NN 0.7105 / 0.747 / 0.809; logistic regression 0.5131 / 0.668 / 0.679.
  HGB macro-F1 at 3,000 / 6,000 / 12,000 training events: 0.7086 / 0.7207 / 0.7261.
- **Files:** `results/study/probes.json` (`p1_reference`, `p2_learning_curve`),
  `results/study/probes.md`.
- **Interpretation:** two unrelated flexible model families land below the small MLP,
  so the MLP is not leaving an easy pattern unused. Doubling the data gave HGB +0.012
  and the next doubling +0.005, so the curve is flattening; more events of the same
  four features would add little. Gradient boosting is invariant to monotone input
  transforms, so its not beating the MLP also suggests log scaling will add little.

## F8. Seed spread and the tuning gain (C5b probe P3), 2026-12-14

- **Setup:** baseline and tuned (TPE trial 38) configs, each trained with seeds 0 to 9,
  same early stopping; paired bootstrap (1,000 resamples of val events) of the
  macro-F1 difference tuned minus baseline at seed 42.
- **Numbers:** val macro-F1 mean (std, min to max): baseline 0.7374 (0.0027, 0.7331 to
  0.7422); tuned 0.7370 (0.0019, 0.7344 to 0.7405). AUC: baseline 0.8355 (0.0009),
  tuned 0.8344 (0.0007). Bootstrap difference +0.0035, 95% interval -0.0025 to +0.0097.
- **Files:** `results/study/probes.json` (`p3_seeds`).
- **Interpretation:** answers F5 note 3. Averaged over seeds the tuned config is not
  better than the baseline (0.7370 vs 0.7374), and the seed-42 gain is inside the
  bootstrap interval. The tuning result is "no measurable improvement". The tuned
  model's test row in `results/final/table_test.md` (0.784 vs 0.780) is within one seed
  standard deviation of accuracy (0.0027). This supersedes the reading of F4 that TPE
  found a better model; F4's numbers stand.

## F9. Accuracy vs coverage: rules vs MLP confidence (C5b probe P4), 2026-12-14

- **Setup:** on val, decide the events with the largest |p - 0.5| up to a target
  coverage, for the baseline MLP and HGB; compare with the expert and the hybrid.
- **Numbers:** MLP accuracy on decided at coverage 0.40 / 0.50 / 0.60 / 0.609 / 0.70 /
  0.80: 0.921 / 0.905 / 0.879 / 0.878 / 0.850 / 0.825. HGB at 0.609: 0.865. Expert
  (val): 0.813 at coverage 0.598. Baseline hybrid (val, F3): 0.853 at 0.638.
- **Files:** `results/study/probes.json` (`p4_selective`), `results/hybrid/summary.json`.
- **Interpretation:** at the expert's coverage, the MLP's own confidence picks events it
  gets right 87.8% of the time, against the expert's 81.3%. The hybrid's 0.853 at
  coverage 0.638 sits between the MLP curve's 0.879 (0.60) and 0.850 (0.70), so it is at
  or below what the MLP alone reaches at the same coverage. With these rules the expert
  does not add information the MLP lacks; the hybrid's gain over the plain MLP row comes
  from abstaining, not from the rules.

## F10. Expert ceiling: best cell labelling on binned features (C5b probe P5), 2026-12-14

- **Setup:** cut each feature at train deciles (2D) or sextiles (3D), label each cell by
  its train majority, take cells in order of train purity until a target train coverage
  is reached, score on val. This is the best any rule base on these features can do at
  this granularity. Also AUC of single features and the MLP inside the val events the
  expert leaves uncertain.
- **Numbers:** val accuracy at coverage about 0.609 (cells used of non-empty train
  cells): 2D mass x tau pT (61 of 100) 0.819; 3D adding MET (141 of 214) 0.827; 3D
  adding lepton pT (132 of 216) 0.801; current R1 to R4 0.813 at 0.598. 2D oracle at 0.40 coverage 0.863, at 1.00 0.732.
  Inside the 1,609 uncertain val events (signal fraction 0.417), AUC: tau pT 0.597,
  MET 0.522, visible mass 0.541, lepton pT 0.482, MLP p 0.729.
- **Files:** `results/study/probes.json` (`p5_oracle`).
- **Interpretation:** four rules on two features reach 0.813, and 100 purity-ranked
  cells on the same two features reach only 0.819 at the same coverage, so R1 to R4
  are within 0.006 of the limit of rules on mass and tau pT. MET can add at most about
  0.008 at this coverage, and that upper bound uses 141 cells; a handful of readable
  rules would recover part of it. Lepton pT adds nothing (finer cells overfit). Inside
  the uncertain region no single feature has AUC above 0.60, while the MLP has 0.73:
  what is left there is in feature interactions that one-dimensional facts cannot
  state. This is the argued limit of the expert system on these inputs.

## F11. 30-feature diagnostic (C5b probe P6, outside the main table), 2026-12-14

- **Setup:** all 30 `DER_*` and `PRI_*` columns of the same events (identifiers, weights,
  label excluded; -999 as NaN), HGB and the baseline MLP config, train to val.
- **Numbers:** val macro-F1 / accuracy / AUC: HGB 0.8083 / 0.828 / 0.897; baseline MLP
  config 0.8024 / 0.827 / 0.896. Same models on 4 features: 0.7261 / 0.760 / 0.822 and
  0.7359 / 0.771 / 0.835.
- **Files:** `results/study/probes.json` (`p6_full`).
- **Interpretation:** the same untuned MLP gains +0.066 macro-F1 and +0.061 AUC from the
  inputs alone, about 20 times the tuning gain (F8) and 25 seed standard deviations.
  The four-feature restriction set by the brief is the main limit on every system in
  the table. This is a diagnostic for the paper's discussion, not a result row.
