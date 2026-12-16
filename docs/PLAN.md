# Plan

Project 7 of the AGH "Introduction to AI" individual projects: signal vs background
classification on the ATLAS Higgs ML Challenge 2014 data, using an MLP, a rule-based
expert system, and a hybrid of the two.

Every stage ends at a **checkpoint**: the stage's commits are on a branch, `make check`
passes, `SESSION.md` is updated, and work stops until the user has reviewed it.

## Fixed requirements (from the course brief)

Where the brief gives an example ("for example", "one manageable grid"), the user has
chosen a different, argued option; those rows say so.

| Item | Requirement |
|---|---|
| Data | Up to 20,000 labelled events from the challenge training partition (`KaggleSet == "t"`). `s = 1`, `b = 0`. |
| Inputs | `PRI_tau_pt`, `PRI_lep_pt`, `PRI_met`, `DER_mass_vis`. `-999` is missing. |
| Excluded | `EventId`, `Weight`, `KaggleWeight`, `KaggleSet`, `Label` (from inputs). |
| Split | Stratified by label, ~60/20/20. Publish sizes and class counts. |
| Leakage | Scaler, quantiles and thresholds fitted on training data only. |
| MLP | PyTorch, sigmoid output, BCE, Adam, loss logged per epoch. Architecture is our choice (user override of the lab MLP), argued in `docs/DECISIONS.md`. |
| Expert | Named LOW/HIGH facts in original units, IF-THEN rules giving 0, 1 or uncertain, fired rule IDs saved. |
| Hybrid | Lab policy: agree, accept; disagree, review; expert uncertain, accept MLP if p >= 0.80 or p <= 0.20, else review. |
| Tuning | Random or Bayesian search, not grid (user override). Select by validation macro-F1 at 0.50; baseline config included; every trial logged. Split, rules and hybrid thresholds frozen. |
| Report | Five-row table, loss figure, stacked bar figure, two worked cases, tuning summary. Unweighted metrics only; no discovery-significance claims. |
| Deliverables | Runnable notebook, paper (LaTeX, max 15 pages, PDF committed, `.tex` ignored). |

## Stages

### C0. Plan, scaffold, agent environment
`pyproject.toml` (uv), package skeleton, `Makefile`, ruff + pytest, `CLAUDE.md`,
`SESSION.md`, `docs/DECISIONS.md`, project skills. No science yet.

### C1. Data table
- Download script for the CERN Open Data file (record 328), checksum check.
- Load, filter training partition, stratified sample of 20,000, sentinel to NaN.
- Stratified 60/20/20 split saved as row indices (the split is frozen from here on).
- Data card: sizes, class counts, units, excluded columns, seed. Written to `results/`.
- Exploratory figures for rule design (train split only).
- Tests: split sizes, stratification, no index overlap, no excluded column in inputs.

### C2. Baseline MLP
- PyTorch MLP with configurable depth, width, activation and dropout; minibatch Adam,
  early stopping on validation loss (patience and epoch cap fixed for all later runs).
- Baseline = a plain default fixed *before* looking at validation scores
  (2 x 32 ReLU, lr 1e-3, batch 64; reason in D13). It is not tuned, by design.
- Save train/val loss per epoch, the frozen config, and test probabilities.
- Tests: determinism under a fixed seed, output in [0, 1].

### C3. Expert system
- Facts from training quantiles in GeV (LOW / WINDOW / HIGH for visible mass, LOW / HIGH for tau pT; intervals between named levels give no firm fact, D20).
- Rules motivated by the physics (visible mass window for H to tau tau, hard tau pT).
- Document training class counts inside each rule's region (rule support table).
- Inference engine records fired rules and conflict status per event.
- Tests: rule firing on hand-built events, conflict gives uncertain.

### C4. Baseline hybrid and evaluation
- Hybrid policy, decision + reason per event.
- Metrics module: coverage, accuracy on decided, recall*, reviews, reviewed positives,
  positives labelled negative.
- First three rows of the results table. Two worked cases.

### C5. Tuning
- Bayesian search with Optuna's TPE sampler as the selection method; random search with
  the same budget and space run alongside as a control (D14).
- Space (`[tuning]` in `configs/default.toml`, D29): depth 1-3, one width 8-128 (log)
  for every layer, dropout 0-0.3, lr 1e-4-1e-2 (log), batch size {32, 64, 128, 256},
  weight decay 0 or 1e-6-1e-3 (log). Trial 0 is the baseline config. 40 trials each.
- Selection: validation macro-F1 at 0.50; ties by fewer parameters, then trial order.
  `atlas tune` logs every trial to `results/tuning/trials.csv`, best-so-far per sampler
  to `results/tuning/best_so_far.csv` (D30).
- `atlas final` retrains the TPE pick with the config seed and writes the five-row tables
  (`results/final/table_{val,test}.md`) and the stacked bar figure
  (`results/figures/outcomes_test`).

### C5b. Audit and ceiling study
Added after C5 because the user found the results poor (D31). Planning and cheap probes
only; longer experiments run after the user approves the plan below.
- `docs/FINDINGS.md`: append-only log, one entry per experiment (F1 to F5 seeded from
  C2 to C5).
- Read-only audit of leakage, labels, scaling, early stopping, seeds, metrics (F6).
- `atlas probe` (`src/atlas_hybrid/study.py`, `[study]` in the config, D32): writes
  `results/study/probes.{json,md}` from train and validation only. Reference models
  (HGB, k-NN, logistic regression), HGB learning curve, seed spread of the baseline and
  tuned MLP with a paired bootstrap, accuracy vs coverage, expert oracle on binned
  cells, 30-feature diagnostic (F7 to F11). Part of `make reproduce`.
- Ranked follow-up experiments. Gains are val macro-F1 unless stated; the seed std of
  the baseline is 0.0027 (F8), so a gain below about 0.005 is not detectable.

| # | Experiment | Expected gain | Cost | Runs it | Status |
|---|---|---|---|---|---|
| E1 | Hybrid vs MLP confidence at equal coverage; uncertainty band sweep (PLAN C6) | Analysis; explains F9 | ~1 min | Sonnet | Done (C5c), F12 |
| E2 | Architecture grid, depth 1 to 4 x width 16 to 256, plus residual + LayerNorm, 5 seeds each | < 0.003; confirms capacity does not matter (F7, F8) | ~8 min | Sonnet | Done (C5c), F13 |
| E3 | Seed ensemble of 5 baseline MLPs | AUC +0.001 to +0.003, lower variance | ~1 min | Haiku | Done (C5c), F14 |
| E4 | Derived inputs from the 4 features: log1p, tau/lep pT ratio, pT sum, 10 seeds | 0.000 to 0.005 (HGB invariance, F7) | ~2 min | Sonnet | Done (C5c), F15; not promoted |
| E5 | Class weighting (`pos_weight` = 1.92, the train b/s ratio), 10 seeds | macro-F1 +0.005 to +0.010 at 0.50, accuracy flat or lower, hybrid band shifts | ~2 min | Sonnet | Done (C5c), F16; macro-F1 fell |
| E6 | One or two MET rules from the 3D oracle cells, as an expert variant | accuracy on decided up to +0.008 at equal coverage (F10) | ~1 min | Opus designs, Haiku wires | Done (C5c), F17, D37 |
| E7 | 30-feature MLP and hybrid, outside the main table | macro-F1 +0.066 (F11) already shown; adds the hybrid row | ~2 min | Sonnet | Done (C5c), F18 |

E1, E2, E3 and E7 change no frozen item and can run as C6 analyses. E4 to E6 would change
a frozen input, loss or rule base in the main table; each is proposed as a decision and
runs as a study row only: the user approved D33 to D35 as recommended, so the main
table keeps the four raw inputs, D17 and the frozen R1 to R4.

### C5c. Experiments E1 to E7
Runs the C5b table (D36). Code in `src/atlas_hybrid/experiments/` (one module per
experiment, registry in `registry.py`, shared runner in `common.py`), settings in
`[experiments]` of `configs/default.toml`, stages `atlas e1` to `atlas e7` (`make
experiments`, part of `make reproduce`, about 3.5 min). Outputs
`results/study/e<n>.{json,md}`; findings F12 to F18. Validation for every choice; test
loaded only for E4 to E7 and scored once at the config seed. The E6 rules R5 and R6 are
in `[experiments.e6]` (D37); the main table, R1 to R4, inputs and thresholds are
unchanged.

### C6. Findings beyond the brief
Short version, no new training (D38). Stages `atlas findings` and `atlas figures` (both in
`make reproduce`, under a minute together). Status of the candidate analyses:
- Architecture study: done in C5c, F13; figure `c6_architecture_grid`.
- TPE vs random search, best-so-far per trial: F19; figure `c6_tuning_best_so_far`.
- Seed spread: done in C5b, F8. Bootstrap spread of every test table entry: F21,
  `results/final/bootstrap_test.{json,md}` (event resampling, models fixed).
- Review queue (signal fraction, kinematics, MLP confidence, reason codes): F20,
  `results/study/c6_review_queue.{json,md}`.
- Coverage vs accuracy as the band varies: done in C5c, F12; figure `c6_band_sweep`.
- Expert vs oracle: F10, F17; figure `c6_expert_vs_oracle`.
- Cost of the 4-feature restriction: done in C5b/C5c, F11, F18; figure
  `c6_features_4_vs_30`.
Figures are in `results/figures/c6_*.{pdf,png}`; the FINDINGS "C6 summary" maps each
figure to its findings for C8.

### C6c. Feature attribution (E8, E9)
Asks which information the four brief inputs lack (D40, D41). Outside the main table.
- `atlas e8` (`src/atlas_hybrid/experiments/e8_attribution.py`), validation only: add-one
  (4 + each of 26 extra columns, seeds 0 to 4), physics groups from `[experiments.e8.groups]`
  (4 + group, 30 minus group), greedy forward selection (seeds 0 to 2, 5 steps). Inputs as
  E7. Outputs `results/study/e8.{json,md}`; F25, F26.
- `atlas e9` (`src/atlas_hybrid/experiments/e9_expert_extra.py`): variants R1-R4+R7+R8
  (DER_pt_h) and R1-R4+R9+R10 (DER_mass_transverse_met_lep) from `[experiments.e9]`, with
  F10 bounds and MLP confidence at equal coverage; one test row for the MLP and the frozen
  hybrid on 4 + DER_pt_h, scored once. Outputs `results/study/e9.{json,md}`; F27.
- Figure `results/figures/c6c_feature_attribution` (`atlas figures`).
Both stages are in `make experiments` and `make reproduce`; run alone, E8 and E9 take about
4.5 min together. A full `make reproduce` took 36.6 min on the C6c run (D40).

### C6d. Refactor and cleanup
Behaviour-preserving pass before C7 (D42): every tracked file under `results/` stays
byte-identical (`make reproduce`), no CLI command or Make target is renamed, no dependency
is added. Ranked by value; "S" is a Sonnet subagent, "H" a Haiku subagent.

| # | Evidence | Change | Reason | Risk | By |
|---|---|---|---|---|---|
| 1 | `cli.py:150-158` (expert scores), `:193-204` (hybrid rows), `:265-278` (`_five_rows`), `:329-336` (final rows), `:422-429` (review queue) | Move into `rules.py` (now `expert.py`), `hybrid.py` and `findings.py` as pure functions; `cli.py` keeps file I/O only | The C7 notebook may call library functions only (CLAUDE.md); `cli.py` says it holds no logic | Dict key order changes a JSON byte; checked by `make reproduce` | S |
| 2 | `experiments/common.py:190`, `study.py:323`, `e6_rules.py:251`, `e9_expert_extra.py:180` | One `tables.markdown_rows(rows)`; `findings.py` stops importing `experiments.common` | Four copies of one line; the C6 module should not depend on the experiment package | None: same function | S |
| 3 | `study.py:143` `spread` = `common.py:145` `summarize` | One `metrics.seed_summary`, used by the probe and E2 to E8 | Identical code in two places | None | S |
| 4 | `common.py:64` `ExperimentInputs.split`, `common.py:194` `Experiment`, `study.py:118-140` unused `probs`, `e4_derived.py:99-100` always-true filter | Delete | Dead code a reader has to reason about | None | S |
| 5 | `e1_band.py:33,92`, `e7_full.py:115-116` | Use `hybrid.mlp_class` | One definition of the 0.50 class rule (frozen threshold) | None: same arithmetic | S |
| 6 | `e6_rules.py:99-112` and `e9_expert_extra.py:116-128` | Shared `system_setup` and `rule_support` in `e6_rules.py` (E9 already imports from it) | Same 12 lines twice | Key order; checked | S |
| 7 | `e9_expert_extra.py:136`; `configs/default.toml` `[experiments.e9] feature` typed by hand | Drop the `{**...}` copy; a test checks the configured feature is E8's top add-one column in the tracked `results/study/e8.json` | A stale hand-typed choice would go unnoticed | None | S |
| 8 | 8 test files build `ExperimentInputs` by hand (`test_e2_arch.py:30` ... `test_e9_expert_extra.py:47`); 7 rebuild one expert config; `test_e1_band.py:26` tests `hybrid.decide`; no test of the E9 config fields | `make_inputs` and `small_expert` in `conftest.py`; move the hybrid test to `test_hybrid.py`; extend the config test to E8 and E9 | Less copy-paste; tests sit next to their module (CLAUDE.md) | A test loses a case; reviewed diff | S |
| 9 | `cli.py:27` `_save_figure(fig, ...)` | Type hint | CLAUDE.md asks for hints | None | H |
| 10 | `README.md` describes C0 only | Rewrite: what it is, setup, data, `make` targets, layout, results | A newcomer cannot run the project from it | None | H |

Declined, with reason:
- E9 cut table lists all four fact columns for both variants (`e9_expert_extra.py:122`):
  the fix changes the tracked `e9.{json,md}`; left for C7 with the other output changes.
- `study.ID`, `SPLIT`, `FORBIDDEN` repeat `data.py` and `[data] excluded`: importing `data`
  from `study` makes an import cycle (`config` imports `study`); breaking it means moving
  the config dataclasses, a wide import-path change for three constants.
- A shared `SeedTask` builder (9 call sites): every site differs in model, loss weight or
  extra arrays, so the helper would take all of `SeedTask`'s arguments and save nothing.
- One top-n-confident helper for `e1_band.py:28`, `e6_rules.py:48`, `study.py:183`: the
  three return different things, and tie order must stay byte-exact; small gain for that risk.
- `test_note` stored in two places across E4 to E9, and naming of the metric-key tuples:
  the first changes tracked JSON, the second is taste.
- `e5_weighting.py:83` would train a duplicate run if the config seed were in `seeds`:
  not the case in the config; a guard changes no output and is behaviour, not cleanup.
- Makefile: already one line per target; nothing to simplify without renaming targets.

Status: items 1 to 10 done. Item 6 keeps E9's own `_f` (importing a private helper from
E6 to save two lines is not worth the coupling). Item 8 adds no `make_full_frames`: the
E7, E8 and E9 frame builders differ in columns, missing values and labels. Library code
moved out of `cli.py` gained docstrings and tests, so `src/` is about line-neutral
(+271/-266) while `cli.py` lost its scoring logic.

### C7. Notebook
Thin `notebooks/report.py` (percent-format script, D49) that calls the package and reproduces every number and figure.

Done:
- `notebooks/report.py` calls `atlas_hybrid.report` only: data card, rule base,
  five-row table (recomputed from `results/runs/` and checked against
  `results/final/summary.json`), loss and outcome figures, worked cases, tuning summary,
  C6, C6c and C7 study figures. `make notebook` runs it (D49, which supersedes D47).
- `atlas e10` (calibration) and `atlas e11` (data beyond the cap) port the C6b probes
  (D39, D44); `atlas e11` refuses extra events that overlap the frozen split
  (`data.extra_events`). F28, F29 supersede F22, F23.
- `atlas e12`: class threshold sweep on validation, main table keeps 0.50 (D43, F30).
- Figures `c7_calibration`, `c7_data_scaling`, `c7_threshold_sweep` (`atlas figures`).
- `rules.py` renamed `expert.py` (`expert.scores`); inferno / viridis colormaps (D46; since C8 inferno only, D50).
- Review cleanup from PRs #11 and #12: forward-selection panel titled optimistic; E9 cut
  table lists only the columns each variant's rules read; `study` takes `ID` and `SPLIT`
  from `data` (cycle broken with an annotation-only import) and drops `FORBIDDEN`;
  `hybrid.mlp_class` docstring; D45 for the data placeholders and reviewer link.

### C8. Paper
LaTeX, at most 15 pages. Edited with the `academic-humanizer` skill; checked against
Wikipedia's "Signs of AI writing" list.

Done:
- `paper/paper.tex` (local, gitignored, D6), built locally with Tectonic by `make paper`
  into the tracked `paper/paper.pdf` (D55, partly superseding D48). `make paper` also
  writes `paper/overleaf.zip` (tex and the eight figure PDFs it includes) for Overleaf.
- Brief items: data card and split table, MLP, rule table with training support, decision
  table, five-row test table, loss figure (`baseline_loss`), stacked bar (`outcomes_test`),
  two worked cases, tuning space, scores, settings, one benefit (TPE search) and one
  failure (no measurable gain).
- Study: E1 as Chow's reject rule and selective classification (F9, F12); seed noise (F8,
  F13 to F16); feature limit (F11, F18, F25 to F27, F29); calibration and threshold (F28,
  F30, D43). F22 and F23 are not cited.
- Figures redrawn from inferno only (D50); the notebook is `notebooks/report.py` (D49).
- After the review ("Apply all"): study stages E13 to E16 rescore saved outputs (D51;
  F31 to F34): the hybrid-vs-confidence gap on test, the information test for the rules,
  a Bayes-error bracket, regions and per-rule test purity. F35 corrects F27. Outcome bars
  show counts and figures lose internal labels (D52); derived paper numbers follow D53.
- Every decimal in the text was matched by script against the tracked files under
  `results/`; every reference against its source record (D48).

## Model delegation

| Work | Model |
|---|---|
| Design, rules, science, review of delegated work, paper | Opus (main session) |
| Tests, plotting helpers, notebook wiring | Sonnet subagent |
| Mechanical edits, formatting tables, file surveys | Haiku subagent |

Delegated output is always reviewed before it is committed.
