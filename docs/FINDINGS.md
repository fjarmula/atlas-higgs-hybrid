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

## F12. E1: hybrid vs MLP confidence at equal coverage, band sweep (C5c), 2026-12-14

- **Setup:** baseline config, seeds 0 to 9, validation only (test not loaded). Hybrid with
  band 0.5 -/+ h, h = 0 to 0.45 (frozen h = 0.30), against the MLP alone deciding the
  same number of events by largest |p - 0.5|. Paired bootstrap (1,000 resamples) at the
  frozen band, seed 42. Expert alone against the MLP at the expert's coverage.
- **Numbers:** frozen band: hybrid coverage 0.632, accuracy on decided 0.852, Recall*
  0.322; MLP at the same coverage 0.868 and 0.337; delta accuracy -0.0157 (seed std
  0.0024), bootstrap -0.0145, 95% interval -0.0232 to -0.0046. The delta is negative at
  every h, from -0.0044 (h = 0.05) to -0.0385 (h = 0.45), and Recall* is lower at every h
  (-0.005 to -0.016). Expert alone at coverage 0.598: 0.813 against the MLP's 0.879
  (delta -0.066, all 10 seeds between -0.062 and -0.068).
- **Files:** `results/study/e1.{json,md}`.
- **Interpretation:** confirms F9 over 10 seeds and with an interval: at any band, the
  brief's hybrid decides fewer events right than the MLP's own confidence would at the
  same coverage, and the gap grows as the band widens, because a wider band leaves more
  of the decisions to rule agreement. The rules add no information the MLP lacks on these
  inputs; the hybrid's value is a readable reason per event, not accuracy.

## F13. E2: architecture grid (C5c), 2026-12-14

- **Setup:** plain MLPs, depth 1 to 4 x width 16 to 256 (20 configs), plus residual
  LayerNorm blocks (depth 2 and 4 x width 64 and 128), other settings as the baseline;
  seeds 0 to 4; validation only; deltas paired by seed against plain 2x32.
- **Numbers:** mean val macro-F1 ranges 0.7324 to 0.7399 over 24 configs (range 0.0075),
  AUC 0.8311 to 0.8366. Best on val: plain 2x128 (17,281 parameters), macro-F1 0.7399,
  +0.0021 vs 2x32, AUC +0.0003, both inside noise. Plain 1x64 (385 parameters) is
  +0.0001. All four residual models are below the baseline (-0.0046 to -0.0054; 4x128
  just outside noise, -0.0054), with AUC within 0.0008.
- **Files:** `results/study/e2.{json,md}`.
- **Interpretation:** a 2,000-fold range in parameters (97 to 198,913) moves macro-F1 by less than 3 seed
  std and AUC by less than 0.006, and the val-selected best is optimistic (max of 24).
  Capacity and architecture do not matter on four inputs; the 2x32 baseline is already
  at the plateau. Residual blocks and LayerNorm add nothing here.

## F14. E3: seed ensembles (C5c), 2026-12-14

- **Setup:** baseline config, seeds 0 to 9 on validation; ensemble A = mean probability of
  seeds 0 to 4, B = seeds 5 to 9.
- **Numbers:** single models: macro-F1 0.7374 (std 0.0027), AUC 0.8355. Ensemble A
  0.7402 / 0.8367, B 0.7388 / 0.8363; gain over their own members +0.0024 and +0.0019
  macro-F1, +0.0009 and +0.0011 AUC; mean +0.0021, inside noise.
- **Files:** `results/study/e3.{json,md}`.
- **Interpretation:** averaging five seeds removes some seed noise but adds no
  detectable accuracy. The AUC gain (+0.001) matches the PLAN estimate's low end.

## F15. E4: derived inputs from the four brief features (C5c, D33), 2026-12-14

- **Setup:** baseline config, seeds 0 to 9, paired against the raw inputs. Variants:
  log1p of the 4 features; plus log tau/lepton pT ratio and log1p pT sum (6 inputs);
  raw plus all derived (10 inputs). Selection on val; test scored once, at seed 42, for
  the selected variant and raw (approved study row, no choice uses it).
- **Numbers:** val macro-F1 delta vs raw: log1p -0.0022, log1p+ratio+sum -0.0006,
  raw+all -0.0012; AUC deltas within 0.0005; all inside noise. Selected:
  log1p+ratio+sum, not promoted (D33 needs +0.0054). Test, seed 42: raw 0.7464 / AUC
  0.8382 / hybrid 0.644 at 0.857; selected 0.7459 / 0.8406 / hybrid 0.644 at 0.857.
- **Files:** `results/study/e4.{json,md}`.
- **Interpretation:** as F7 predicted from gradient boosting's invariance, monotone
  transforms and ratios of the same four numbers give the MLP nothing new. The raw test
  row reproduces the main table (0.7464, 0.644, 0.857), a check of the pipeline.

## F16. E5: class weighting (C5c, D34), 2026-12-14

- **Setup:** `pos_weight` = train background/signal = 1.919; baseline config, seeds 0 to 9,
  paired against unweighted. Prior-shift check: the unweighted model at the threshold
  1/(1 + w) = 0.343, fixed analytically, not tuned. Frozen hybrid on both. Test scored
  once at seed 42 (approved study row).
- **Numbers:** val, weighted minus unweighted: macro-F1 -0.0081 (95% -0.0105 to -0.0056,
  outside noise), accuracy -0.030, AUC -0.0001; hybrid coverage -0.017, accuracy on
  decided +0.0013, Recall* +0.083 (0.322 to 0.405). Unweighted at t = 0.343: macro-F1
  -0.0076 vs 0.50; weighted minus that -0.0005 (inside noise). Test, seed 42: weighted
  macro-F1 0.7339 vs 0.7464, hybrid Recall* 0.435 vs 0.339 at accuracy 0.849 vs 0.857.
- **Files:** `results/study/e5.{json,md}`.
- **Interpretation:** the PLAN expected +0.005 to +0.010 macro-F1; the sign was wrong.
  Full reweighting overshoots: the model calls too many events signal and both macro-F1
  and accuracy fall. Weighting equals the unweighted model with a lower cut (difference
  0.0005), and AUC does not move, so the D34 argument holds: it is a threshold shift, not
  better ranking. Its only use is a recall trade: the hybrid finds 8.3 points more signal on
  validation (Recall* 0.405 vs 0.322) and 9.5 points more on test (0.435 vs 0.339), for a
  0.8 point drop in accepted accuracy on test (0.849 vs 0.857). D17 stands.

## F17. E6: MET rules as an expert variant (C5c, D35, D37), 2026-12-14

- **Setup:** R1 to R4 plus R5 (SHOULDER mass, HIGH tau, HIGH MET then signal) and R6
  (WINDOW mass, MID tau, MODERATE MET then background), designed on train (D37). R1 to R4
  fire exactly as before (checked). Equal-coverage references: 2D and 3D oracles (F10) and
  the seed-42 MLP. Outside the main table; test scored once.
- **Numbers:** train purity R5 0.709 (351 events), R6 0.664 (758). Val coverage /
  accuracy on decided / Recall*: R1-R4 0.598 / 0.813 / 0.295; +R5 0.626 / 0.808 / 0.354;
  +R5+R6 0.680 / 0.795 / 0.354. At those coverages: 2D oracle 0.819 / 0.811 / 0.797,
  3D (MET) oracle 0.827 / 0.820 / 0.808, MLP 0.881 / 0.870 / 0.856. Hybrid val: 0.638 /
  0.853 / 0.333, +R5 0.646 / 0.850 / 0.351, +R5+R6 0.673 / 0.842 / 0.350. Test expert:
  0.609 / 0.814 / 0.292; +R5 0.646 / 0.807 / 0.368; test hybrid +R5 0.654 / 0.853 / 0.360
  against 0.644 / 0.857 / 0.339.
- **Files:** `results/study/e6.{json,md}`, rules in `configs/default.toml`
  (`[experiments.e6]`).
- **Interpretation:** R5 is the one useful readable MET rule: it lifts expert Recall* by
  6 points for 0.5 points of accuracy and lands on the 2D oracle curve (0.808 vs 0.811),
  0.012 below the 3D oracle at the same coverage. R6 is a weak rule (0.66 purity) and
  only trades accuracy for coverage. Every rule variant stays 0.061 to 0.068 below the MLP's own
  confidence at the same coverage. This measures the expert's limit: readable rules on
  these four features sit at 0.80 to 0.81 accuracy at 60 to 70% coverage.

## F18. E7: 30-feature MLP and hybrid (C5c diagnostic, outside the main table), 2026-12-14

- **Setup:** baseline config on all 30 DER/PRI columns vs the 4 brief features, seeds 0
  to 9 paired on validation; frozen R1 to R4 and band for both hybrids. Test scored once
  at seed 42.
- **Numbers:** val, 30 minus 4 features: macro-F1 +0.0652 (0.7374 to 0.8025), accuracy
  +0.052, AUC +0.059, hybrid coverage +0.093, accuracy on decided +0.040, Recall* +0.129;
  all outside noise (14 to 48 seed std). Test: MLP accuracy 0.829 vs 0.780, macro-F1
  0.8047 vs 0.7464; hybrid coverage 0.734 vs 0.644, accuracy on decided 0.892 vs 0.857,
  Recall* 0.446 vs 0.339.
- **Files:** `results/study/e7.{json,md}`.
- **Interpretation:** confirms F11 over 10 seeds and adds the hybrid row. With the same
  rules and band, a better MLP lifts every hybrid column, so the hybrid is limited by the
  MLP's inputs, not by its policy. Of all C5c changes, only the inputs raised macro-F1,
  accuracy or AUC by more than 2 seed std.

## F19. TPE vs random search, best-so-far curve (C6), 2026-12-14

- **Setup:** the C5 trial log drawn as best-so-far validation macro-F1 per trial, 40
  trials per sampler, same space and seed (F4); no new runs.
- **Numbers:** final best TPE 0.7395 (reached at trial 38), random 0.7389 (reached at
  trial 10); baseline config 0.7359. Median trial: TPE 0.7351, random 0.7320. Trials within
  2 seed std (0.0054) of their sampler's best: TPE 23 of 40, random 18 of 40.
- **Files:** `results/tuning/best_so_far.csv`, figure `results/figures/c6_tuning_best_so_far`.
- **Interpretation:** TPE spends more of its budget near the top (higher median, more
  trials near the best), but both curves end 0.0006 apart, inside one seed std (F8). On
  this space the sampler does not change the outcome; random search found its best by
  trial 10.

## F20. What the review queue holds (C6), 2026-12-14

- **Setup:** saved per-event decisions of the baseline and tuned hybrids (thresholds 0.50,
  0.20, 0.80), validation and test; accepted vs reviewed events and each reason code.
  Descriptive: no choice is made from it.
- **Numbers:** baseline hybrid, test: 1,422 reviewed (0.356 of events) with signal
  fraction 0.462, against 0.277 among the 2,578 accepted; the queue holds 0.479 of all
  signal events. Mean |p - 0.5|: reviewed 0.147, accepted 0.360; 0.969 of reviewed events
  have 0.20 < p < 0.80. Reasons: uncertain_band 1,225 (0.86 of reviews), disagree 197;
  accepted agree 2,238 (accuracy 0.855), uncertain_confident 340 (accuracy 0.871).
  Median tau pT reviewed 35.0 vs accepted 27.7 GeV; median MET of disagree events 76.7 GeV
  and visible mass 89.1 GeV, against 35.7 and 73.6 over all test events. Validation
  agrees: reviewed signal fraction 0.446 vs 0.284, 0.471 of signal reviewed. Tuned
  hybrid, test: 1,451 reviewed, signal fraction 0.465, 0.492 of signal reviewed.
- **Files:** `results/study/c6_review_queue.{json,md}`.
- **Interpretation:** the queue is where the MLP is unsure, not where the rules are:
  86% of reviews are expert-silent events inside the band, and almost every reviewed
  event has p in (0.20, 0.80). It is signal-rich (0.46 vs 0.34 overall), which is why
  Recall* stays near 0.34: about half of the signal goes to a human. Rule conflicts are
  rare (5% of events), close to 50/50 signal (0.477 on test), and have a median MET about
  twice the overall median.

## F21. Bootstrap intervals of the test table (C6), 2026-12-14

- **Setup:** 1,000 resamples of the 4,000 test events with replacement (seed 42), the
  five main-table rows with models fixed; percentile 95% intervals per row and for five
  paired row differences on the same resamples. Seed noise is not in these intervals
  (F8 measures it).
- **Numbers:** row intervals are about +/-0.013 for accuracy on decided, +/-0.014 for
  coverage and +/-0.024 for Recall* (e.g. baseline hybrid 0.857, 0.844 to 0.870).
  Paired differences: hybrid - expert accuracy +0.043 (+0.035 to +0.052), coverage +0.036,
  Recall* +0.047, all beyond noise; tuned - baseline MLP accuracy +0.004 (-0.001 to
  +0.010), not beyond noise, Recall* +0.014 (+0.004 to +0.025); tuned - baseline hybrid
  accuracy +0.004 (-0.000 to +0.008) and Recall* -0.006 (-0.013 to +0.002), not beyond
  noise, coverage -0.007 (-0.013 to -0.002).
- **Files:** `results/final/bootstrap_test.{json,md}`; the main table
  `results/final/table_test.md` is unchanged.
- **Interpretation:** the differences between the brief's systems (MLP, expert, hybrid)
  are many times event noise. The tuned rows differ from the baseline rows by less than
  event noise in accuracy, and their small Recall* and coverage shifts come from the
  tuned model calling more events signal, which F8's seed spread shows is not a better
  model. Paper claims about tuned vs baseline rows should cite "no measurable difference".

## C6 summary: which figure supports which finding

| Figure (`results/figures/`) | Findings | Claim it supports |
|---|---|---|
| `c6_tuning_best_so_far` | F4, F8, F19 | TPE and random end 0.0006 apart, inside seed noise |
| `c6_architecture_grid` | F13 | capacity and architecture do not matter on four inputs |
| `c6_band_sweep` | F9, F12 | the hybrid is below the MLP's own confidence at every band |
| `c6_expert_vs_oracle` | F10, F17 | readable rules sit on the best-cell oracle curve, far below the MLP |
| `c6_features_4_vs_30` | F11, F18 | inputs, not models or rules, limit every system |
| `outcomes_test` (C5) | F3, F21 | share correct, wrong and reviewed per system |
| none (tables) | F20, F21 | review-queue content; which table differences exceed noise |

## F22. Calibration of the baseline MLP and what the 0.20 / 0.80 band means (C6b probe A), 2026-12-14

- **Setup:** baseline config, seeds 0 to 9, validation only. Brier, log loss, ECE (10
  equal-width and 10 equal-count bins), reliability table at seed 42; accuracy of the MLP
  on events outside the band. Temperature scaling and isotonic regression cross-fitted on
  two stratified halves of validation; frozen hybrid (R1 to R4, 0.50 / 0.20 / 0.80) on raw
  and recalibrated p. Train ECE at seed 42.
- **Numbers:** seed means: ECE 0.015 (equal-width), 0.017 (equal-count); Brier 0.154; mean
  p 0.347 against signal fraction 0.343. Train ECE 0.008. Fitted temperature 1.016.
  Events with p <= 0.20 or p >= 0.80: 0.475 of val, MLP accuracy 0.909 (p >= 0.80: 0.890;
  p <= 0.20: 0.914). Largest reliability gap at seed 42: bin 0.6 to 0.7, mean p 0.648 vs
  signal fraction 0.603. Frozen hybrid, raw / temperature / isotonic: coverage 0.632 /
  0.630 / 0.636, accuracy on decided 0.852 / 0.853 / 0.853, Recall* 0.322 / 0.320 / 0.333.
- **Files:** none in `results/`; script and JSON in the session notes folder
  (`c6b-probes/probe_a.{py,json}`, D39).
- **Interpretation:** the MLP's p is already close to calibrated (ECE 0.015, temperature
  1.02), so "p >= 0.80" does mean at least 80% right (0.89 to 0.91 measured). The band is
  not distorted by miscalibration, and recalibration moves every hybrid column by under
  0.011. Calibration, label smoothing and focal loss cannot change the equal-coverage
  comparison of F12: they barely reorder events, and this model needs no recalibration.

## F23. Data scaling beyond the 20,000-event cap (C6b probe B, diagnostic), 2026-12-14

- **Setup:** 230,000 extra events from the training partition with every frozen-split
  EventId removed (0 missing values in the four features). Nested stratified training
  sets of 1,500 to 96,000 events (the frozen train split for n <= 12,000, plus extra events
  above), and all 242,000 for HGB and k-NN. Scaler fitted per training set; scored on the
  frozen val split only. Baseline MLP (seeds 0 to 2), HGB defaults, k-NN k = 50 to 400 on
  all events. Outside the brief's cap: a diagnostic, never a table row.
- **Numbers:** MLP val macro-F1 / AUC (mean of 3 seeds): 1,500: 0.729 / 0.821; 3,000:
  0.729 / 0.829; 6,000: 0.736 / 0.834; 12,000: 0.738 / 0.836; 24,000: 0.737 / 0.838;
  48,000: 0.740 / 0.839; 96,000: 0.741 / 0.840 (std 0.001 to 0.006). HGB: 12,000: 0.726 /
  0.822; 96,000: 0.732 / 0.832; 242,000: 0.737 / 0.835. k-NN on 242,000: best macro-F1
  0.732 (k = 50), best AUC 0.831 (k = 100).
- **Files:** none in `results/`; `c6b-probes/probe_b.{py,json}` in the session notes
  folder (D39).
- **Interpretation:** eight times the data lifts the MLP by +0.003 macro-F1 and +0.0045
  AUC, about one seed std; HGB at 20 times the data and k-NN at 242,000 events reach the
  MLP's 12,000-event level, not beyond it. Three model families converge on macro-F1
  about 0.74 and AUC about 0.84, so that is close to the ceiling of these four features
  (a rough Bayes-limit estimate, slightly optimistic for k-NN because k was read on val).
  The plateau is set by the inputs, not by the 20,000 cap or the model (with F11, F13, F18).

## F24. Readiness audit: more experiments or wrap up (C6b), 2026-12-14

- **Setup:** brief deliverables checked against `results/`; questions a reader of a
  15-page paper would ask, matched to F entries; idea search (web, Sonnet subagent, sources
  in D39); candidates ranked by what each teaches, cost and risk to frozen items; probes
  F22 and F23 for the two candidates that a run could settle.
- **Numbers:** deliverables: five-row table, loss figure, stacked bar, two worked cases,
  tuning summary, review counts all exist (`results/final/`, `results/figures/`,
  `results/hybrid/worked_cases.md`); missing only the C7 notebook and C8 paper. Reader
  questions already answered: model limit or input limit (F7, F11, F13, F18, F23); tuning
  real or noise (F8, F21); rules near their limit (F10, F17); hybrid vs MLP confidence
  (F9, F12); class balance (F16); is p calibrated (F22); more data (F23); what goes to
  review (F20); table noise (F21). Ranked candidates (value / cost / frozen-risk):
  1. Chow's rule and risk-coverage framing of F12, as paper text with the E1 curve: high
     / none / none. Explains why ranking by |p - 0.5| beats rule agreement at equal coverage
     when p is calibrated (F22).
  2. Calibration: done (F22); one reliability figure for the paper.
  3. Learning curve and Bayes-ceiling estimate: done (F23).
  4. Split-conformal band (set of size 2 = review): low / about 1 min / none if outside
     the table. With calibrated p it yields another band on |p - 0.5| with a marginal
     coverage guarantee; the equal-coverage ranking stays that of F12.
  5. Numerical embeddings, FT-Transformer, TabPFN: would only confirm the plateau (three
     families meet at the same ceiling in F23); TabPFN needs a dependency.
  6. Label smoothing, focal loss: would only confirm; they target calibration, which F22
     shows is not a problem.
- **Files:** this entry; D39.
- **Interpretation:** verdict (a), ready to wrap up: C7 notebook, then C8 paper. No open
  candidate can move a main-table number beyond noise (the ceiling estimate in F23 is
  0.003 macro-F1 above the baseline), and the two questions only runs could answer
  (calibration, data) are now answered. What remains is explanation, which belongs in the
  paper. Two notes for C7 and C8: the brief asks for a short report and says a conference
  paper is outside the assignment, so the paper must still contain every brief item
  (data card, rule list, decision table, one tuning benefit and one failure); and if the
  paper cites F22 or F23, C7 ports `probe_a` and `probe_b` into an `atlas` stage so the
  numbers reach `results/` by code (D39).

## F25. E8: which extra columns carry the 30-feature gain (C6c, validation only), 2026-12-14

- **Setup:** baseline MLP, seeds 0 to 4, paired by seed against the 4 brief features.
  Inputs as E7: -999 as NaN, train-median imputation, z-scoring, no missing indicator
  (D40). Add-one: 4 + each of the 26 extra columns. Groups (D40): 4 + group, and 30 minus
  group. Noise threshold 2 x 0.0027 (F8). Test never loaded.
- **Numbers:** reference val macro-F1 / AUC: 4 features 0.7378 / 0.8359 (std 0.0033 /
  0.0006), 30 features 0.8048 / 0.8962. Add-one gains (macro-F1, AUC): DER_pt_h +0.035 /
  +0.033; DER_mass_transverse_met_lep +0.031 / +0.034; DER_met_phi_centrality +0.031 /
  +0.027; DER_mass_MMC +0.029 / +0.027; PRI_jet_all_pt +0.026 / +0.028; DER_sum_pt +0.025 /
  +0.028; PRI_jet_num +0.021 / +0.022. 16 of 26 columns are outside noise; every raw eta
  and phi alone is inside noise (-0.004 to +0.001). Groups, 4 + group: mass +0.045 /
  +0.044; momentum +0.041 / +0.040; jets +0.035 / +0.033; directions +0.032 / +0.030;
  angles +0.032 / +0.036; vbf +0.021 / +0.021. 30 minus group: mass -0.013 (4.7 seed std),
  angles -0.007 (2.7), every other group inside noise.
- **Files:** `results/study/e8.{json,md}`; figure `results/figures/c6c_feature_attribution`.
- **Interpretation:** the four brief inputs are three transverse-momentum magnitudes and
  one mass; none says where the tau, the lepton and the MET point relative to each other.
  Every top column encodes exactly that: pT(H) is the vector sum of the three momenta, the
  transverse mass and the MET centrality use the lepton-MET and tau-MET azimuth, and MMC
  fits the neutrinos from the directions. The raw directions show it most plainly: each
  phi alone adds nothing (the detector is symmetric in phi), but the five together add
  +0.032, because the MLP can then form angle differences. The second source is hadronic
  activity (jet count and jet pT, +0.021 to +0.026 each). Removing a group from the 30
  hurts only for the mass estimates and the angle columns; jets, momenta and directions
  are largely recoverable from the other columns. This is the missing information behind
  the plateau of F23: no model or data size can recover angles that are not in the input.

## F26. E8: greedy forward selection from the 4 features (C6c, validation only), 2026-12-14

- **Setup:** from the 4 features, add at each step the extra column with the best mean
  val macro-F1 over seeds 0 to 2 (AUC breaks ties), 5 steps (D40).
- **Numbers:** val macro-F1 / AUC: 4 features 0.7379 / 0.8359; + DER_pt_h 0.7734 /
  0.8688; + DER_lep_eta_centrality 0.7831 / 0.8753; + DER_met_phi_centrality 0.7893 /
  0.8781; + DER_mass_transverse_met_lep 0.7922 / 0.8839; + PRI_jet_leading_eta 0.7963 /
  0.8864; all 30 features 0.8051 / 0.8954.
- **Files:** `results/study/e8.{json,md}`; figure `results/figures/c6c_feature_attribution`.
- **Interpretation:** one column closes 53% of the macro-F1 gap to 30 features, three
  close 76%, five close 87% (85% of the AUC gap). The selected columns are pT(H), two
  centrality angles, the transverse mass and a jet direction: one per kind of missing
  information in F25, not the strongest single columns in order (MMC is never picked once
  pT(H) and the transverse mass are in). Selection used val, so the curve is slightly
  optimistic; the add-one gains in F25 are not.

## F27. E9: expert and hybrid with one extra column (C6c, outside the main table), 2026-12-14

- **Setup:** R1 to R4 plus two rules over one extra column, fitted on train (D41):
  R7, R8 over DER_pt_h; R9, R10 over the lepton-MET transverse mass. R1 to R4 fire as
  before (checked). References at each system's coverage: the F10 best-labelling bound on
  mass x tau pT (10 bins) and on mass x tau pT x the extra column (6 bins), and the
  seed-42 MLP on its most confident events. Test scored once at seed 42: each variant, and
  the MLP and frozen hybrid with inputs 4 + DER_pt_h.
- **Numbers:** train purity R7 0.727 (2,514 events), R8 0.708 (147), R9 0.858 (1,895),
  R10 0.837 (1,524). Val coverage / accuracy on decided / Recall*: R1-R4 0.598 / 0.813 /
  0.295; +R7+R8 0.779 / 0.778 / 0.313; +R9+R10 0.721 / 0.810 / 0.295. Bounds at those
  coverages, mass x tau / with the extra column: +R7+R8 0.773 / 0.785; +R9+R10 0.789 /
  0.814; MLP (4 features) 0.832 and 0.844. Test expert: R1-R4 0.609 / 0.814 / 0.292;
  +R7+R8 0.788 / 0.785 / 0.317; +R9+R10 0.733 / 0.809 / 0.292. Test, 4 + DER_pt_h vs 4
  features: MLP macro-F1 0.7877 vs 0.7464, accuracy 0.814 vs 0.780, AUC 0.878 vs 0.838;
  hybrid coverage 0.693 vs 0.645, accuracy on decided 0.882 vs 0.857, Recall* 0.387 vs
  0.339.
- **Files:** `results/study/e9.{json,md}`, rules in `configs/default.toml`
  (`[experiments.e9]`).
- **Interpretation:** the column that helps the MLP most is not the one that helps rules.
  pT(H) has no readable region purer than 0.73, so R7 and R8 buy coverage with accuracy and
  stay on the bound of their own inputs. The transverse mass gives two 0.84 to 0.86 pure
  background rules: the expert decides 12 points more of val at the same accuracy (0.810 vs
  0.813), 0.021 above the best rule base on mass and tau pT at that coverage, so it moves
  the F10 limit itself. The test split repeats it (0.733 coverage at 0.809). Recall* does
  not move because both rules conclude background. The variant still sits 0.034 below MLP
  confidence at equal coverage. With one more MLP input, the frozen hybrid gains 4.8 points
  of coverage and 2.5 of accuracy on decided on test, more than every C5 and C5c change to
  the 4-feature system (F8, F12 to F16). Single test run at seed 42; the 5-seed val gain is
  in F25.

## C6c summary: why the 4-feature systems plateau

The plateau of about 0.74 macro-F1 / 0.84 AUC (F23) is a property of the inputs: the four
brief features carry no direction. Columns that relate the directions of tau, lepton and
MET (pT(H), transverse mass, MET centrality, MMC) each add +0.03 macro-F1, jet activity
adds +0.02 to +0.03 (F25), and five well-chosen columns recover 87% of the 30-feature gain
(F26). For the expert, one readable transverse-mass rule pair moves the rule-base limit of
F10 (F27). Figure `c6c_feature_attribution` (F25, F26).

## F28. E10: calibration of the baseline MLP, tracked (C7, supersedes F22), 2026-12-15

- **Setup:** probe A of F22 ported as `atlas e10` (D44): baseline config, seeds 0 to 9,
  validation only; ECE over 10 equal-width and 10 equal-count bins; temperature (logistic
  fit on logit p) and isotonic maps cross-fitted on two stratified halves of val; frozen
  hybrid on raw and recalibrated p; train calibration as the mean over the same seeds;
  reliability table with all ten seeds pooled. This entry replaces F22 as the citable
  source; F22 stays as the record of the untracked probe.
- **Numbers:** seed means, raw p: ECE 0.0153 (equal-width), 0.0166 (equal-count); Brier
  0.1536; mean p 0.3465 against signal fraction 0.3427. Train ECE 0.0075. Fitted
  temperature 1.016. Outside the band (p <= 0.20 or p >= 0.80): 0.475 of val, MLP accuracy
  0.909 (p >= 0.80: 0.890; p <= 0.20: 0.914). Largest pooled reliability gap: bin 0.6 to
  0.7, mean p 0.648 vs signal fraction 0.615. Frozen hybrid, raw / temperature / isotonic:
  coverage 0.632 / 0.630 / 0.636, accuracy on decided 0.852 / 0.853 / 0.853, Recall*
  0.322 / 0.320 / 0.333.
- **Files:** `results/study/e10.{json,md}`; figure `results/figures/c7_calibration`.
- **Interpretation:** the F22 numbers reproduce to the third decimal by code (the pooled
  reliability gap is 0.033 here against 0.045 for seed 42 alone in F22). p is close to
  calibrated, so the brief's band means what it says: events with p >= 0.80 are right
  89% of the time, and recalibration moves every hybrid column by at most 0.011. This is
  also the condition under which 0.50 is the error-minimising cut (D43, F30).

## F29. E11: data scaling beyond the 20,000-event cap, tracked (C7, supersedes F23), 2026-12-15

- **Setup:** probe B of F23 ported as `atlas e11` (D44). 230,000 extra events from the
  training partition, from `data.extra_events`, which drops every EventId of the frozen
  event table (train, val and test) and raises on any overlap; the run checks train and
  val again (overlap 0, recorded in the JSON). Nested stratified training sets of 1,500 to
  96,000 events and all 242,000 for HGB and k-NN; scaler per set; frozen val only.
  Baseline MLP seeds 0 to 2. Diagnostic outside the brief's cap, never a table row. This
  entry replaces F23 as the citable source.
- **Numbers:** MLP val macro-F1 / AUC (mean of 3 seeds): 1,500: 0.729 / 0.821; 12,000:
  0.738 / 0.836; 48,000: 0.740 / 0.839; 96,000: 0.741 / 0.840 (std 0.001 to 0.006). HGB:
  12,000: 0.726 / 0.822; 96,000: 0.732 / 0.832; 242,000: 0.737 / 0.835. k-NN on 242,000:
  best macro-F1 0.732 (k = 50), best AUC 0.831 (k = 100). Run time about 40 s.
- **Files:** `results/study/e11.{json,md}`; figure `results/figures/c7_data_scaling`.
- **Interpretation:** identical to F23 at three decimals: eight times the data adds
  +0.003 macro-F1 and +0.0045 AUC to the MLP, and three model families meet near 0.74 /
  0.84. The plateau is a property of the four inputs (C6c summary), not of the cap.

## F30. E12: class threshold sweep on validation (C7, D43), 2026-12-15

- **Setup:** baseline config, seeds 0 to 9, val only. t from 0.20 to 0.80 in steps of
  0.01; MLP class p >= t; hybrid with the same class rule and the frozen band 0.20 / 0.80.
  Marked: 0.50, the macro-F1 and accuracy optima of the seed mean, the E5 prior-shift cut
  1/(1 + w) = 0.343. Paired deltas against 0.50 with the 2 x seed-std noise bar (F8).
- **Numbers:** seed means, macro-F1 / accuracy / hybrid coverage / accuracy on decided /
  Recall*: t = 0.50: 0.7374 / 0.7724 / 0.632 / 0.852 / 0.322. Macro-F1 optimum t = 0.46:
  0.7399 / 0.7687 / 0.631 / 0.854 / 0.326 (macro-F1 +0.0025, 95% 0.0006 to 0.0044, inside
  noise). Accuracy optimum t = 0.51: accuracy 0.7726 (+0.0002 vs 0.50). t = 0.343:
  0.7298 / 0.7430 / 0.613 / 0.861 / 0.332 (macro-F1 -0.0076 and accuracy -0.029, outside
  noise; Recall* +0.010). Across the whole grid the hybrid's Recall* stays within 0.21 to
  0.34 and its accuracy on decided within 0.85 to 0.87.
- **Files:** `results/study/e12.{json,md}`; figure `results/figures/c7_threshold_sweep`.
- **Interpretation:** the accuracy optimum lands on 0.51, as expected for a calibrated p
  (F28) with no costs: 0.50 is the Bayes cut. Macro-F1 gives the minority class equal
  weight, so its optimum is lower, but the gain at 0.46 is read on validation and is
  inside seed noise; the main table loses nothing by keeping the brief's 0.50 (D43). The
  E5 cut reproduces F16 (-0.0076 macro-F1). In the hybrid the threshold matters little:
  the band and the expert decide which events are accepted, so moving t from 0.50 to
  0.343 trades 2 points of coverage for 1 point of Recall*.

## F31. E13: hybrid vs MLP confidence at equal coverage, val and test (C8, D51), 2026-12-16

- **Setup:** seed-42 models of the main table, rescored from their saved per-event
  outputs. The hybrid is recomputed from p and the expert code at each band; h = 0.30
  reproduces the saved column (checked). MLP reference: the same number of events by
  largest |p - 0.5|. Paired bootstrap at the frozen band, 1,000 resamples. Nothing is
  refitted; the main table is unchanged.
- **Numbers:** frozen band, hybrid minus MLP accuracy on decided: baseline val -0.0145
  (95% -0.0232 to -0.0046); baseline test -0.0070 (-0.0164 to +0.0012), coverage 0.6445,
  0.8569 vs 0.8638; tuned val -0.0131 (-0.0227 to -0.0044); tuned test -0.0094 (-0.0189
  to 0.0000). Negative at 10 of 10 band widths in every row. True positives at equal
  coverage, baseline test: hybrid 465, MLP 478. AURC of the MLP on test 0.1017.
- **Files:** `results/study/e13.{json,md}`.
- **Interpretation:** the sign of F12 holds on test at every band, but the test gap at the
  frozen band is half the validation one and its interval includes zero. The paper states
  0.016 as a validation number and gives 0.007 on test.

## F32. E14: the expert outputs carry no information beyond p (C8, D51), 2026-12-16

- **Setup:** baseline hybrid, seed 42, saved outputs. Logistic calibration of the label on
  logit(p), with and without expert indicators, 5-fold out-of-fold log loss on val; the
  model fitted on all of val is applied unchanged to test.
- **Numbers:** val log loss 0.4641 (p) vs 0.4644 (p + expert), gain -0.0002; coefficients
  logit p 0.9627, expert = 1 0.1355, expert = 0 0.0921. Test at coverage 0.6445: q(p,
  expert) accuracy on decided 0.8638, equal to MLP |p - 0.5| (0.8638), hybrid 0.8569.
  Disagreements: val 172, MLP right 0.6628; test 197, MLP right 0.6548. Per rule on test,
  rule vs MLP accuracy: R1 0.703 vs 0.7645; R2 0.9327 vs 0.9259; R3 0.8149 vs 0.874; R4
  0.792 vs 0.792.
- **Files:** `results/study/e14.{json,md}`.
- **Interpretation:** a direct check of the F12 explanation. The rules do not improve a
  calibrated combination with p, and the MLP wins most disagreements. Only R2 is slightly
  more accurate than the MLP on its own events.

## F33. E15: Bayes-error bracket for the four inputs (C8, D51), 2026-12-16

- **Setup:** fit on the frozen train split plus extra challenge events (242,000 in all,
  no overlap with train or val), z-scored on train, scored on val. Lower bound from the
  1-NN error by Cover and Hart, R* >= (1 - sqrt(1 - 2 R1)) / 2. Upper bound: the best
  measured error (k-NN over k in 50 to 800, HGB). Test is not loaded.
- **Numbers:** 1-NN error / lower bound: 12,000 0.3108 / 0.1924; 48,000 0.2963 / 0.1808;
  242,000 0.301 / 0.1846. k-NN best 0.2333 (k = 200). HGB 0.2283. Bracket 0.1846 <= R* <=
  0.2283. The seed-42 baseline MLP's val error is 0.229 (accuracy 0.771); the 10-seed mean is 0.228 (accuracy 0.7724, E5).
- **Files:** `results/study/e15.{json,md}`.
- **Interpretation:** the MLP sits at the upper end of the bracket, which supports the
  ceiling reading of F23, F25 and F29 with a number. It remains an estimate: the bound is
  asymptotic and the 1-NN error does not fall monotonically with n here, and the upper end
  was read on val.

## F34. E16: regions, deciles and per-rule purity by split (C8, D51), 2026-12-16

- **Setup:** training-decile signal fractions of the four inputs; R1 to R4 purity on
  train, val and test with the frozen cuts; the saved seed-42 baseline hybrid profiled by
  visible-mass interval, MMC availability and jet count.
- **Numbers:** decile signal fractions: tau pT 0.145 to 0.545, lepton pT 0.304 to 0.393,
  MET 0.242 to 0.495, visible mass 0.067 to 0.575. Rule purity train / val / test: R1
  0.7233 / 0.7271 / 0.703; R2 0.9333 / 0.9377 / 0.9444; R3 0.8369 / 0.8477 / 0.8481; R4
  0.8352 / 0.8271 / 0.8364. Test: the no-fact mass interval (56 to 80 GeV) holds 388 of
  the 657 reviewed positives (0.5906). MMC missing: 614 events, signal fraction 0.0619,
  hybrid coverage 0.7443, accuracy on decided 0.9409. Hybrid accuracy on decided by jets:
  0 jets 0.8841, 1 jet 0.8456, >= 2 jets 0.8322.
- **Files:** `results/study/e16.{json,md}`.
- **Interpretation:** the decile numbers that D19 quoted are now tracked. Rules hold
  their purity on test except R1 (-0.020, about one standard error). The review queue's
  signal is mostly in the mass interval that no rule reads, so a better rule there is
  where Recall* could move.

## F35. Correction to F27 (supersedes its last comparison), 2026-12-16

F27 says the 4 + DER_pt_h hybrid gains "more than every C5 and C5c change to the
4-feature system". That holds for coverage and accuracy on decided rising together. It
does not hold for Recall*: class weighting (F16, E5) raised the hybrid's Recall* more,
on val +0.083 and on test 0.339 to 0.435, against 0.339 to 0.387 for the extra column,
while lowering coverage. The paper states it this way.
