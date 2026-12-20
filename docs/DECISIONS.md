# Decisions

One entry per choice the course brief does not dictate. Newest last.
Format: what was chosen, the alternatives, and why.

## D1. Package layout: `src/` with one module per stage
Alternatives: a single notebook; flat scripts.
Why: the brief asks for a runnable notebook, but four stages share a split, a scaler and
an evaluation table. A library imported by a thin notebook keeps one implementation of
each step, makes it testable, and keeps the notebook readable.

## D2. Tooling: uv, ruff, pytest, Make
Alternatives: pip + requirements.txt; black + flake8 + isort; tox or nox.
Why: uv gives a lockfile and one command for the environment (user requirement). Ruff
replaces three linters with one fast tool. Make gives agents and humans one entry point
(`make check`) without another dependency.

## D3. No pre-commit hooks
Alternative: the `pre-commit` framework.
Why: one developer, and `make check` is part of the checkpoint skill. Hooks would add a
config file and a second environment for no gain at this size. Revisit if checks are
skipped in practice.

## D4. Dependencies added per stage
Alternative: declare everything up front.
Why: each dependency then appears in the commit that needs it, so `git log` shows why it
exists. The scaffold depends only on pytest and ruff.

## D5. MLP framework: PyTorch, ported from the lab
Alternative: scikit-learn `MLPClassifier`.
Why: the brief says "reuse your lab implementation". The lab MLP (labs 2 to 4) is a
PyTorch `Linear(16) -> ReLU -> Linear(1) -> Sigmoid` with BCE loss. PyTorch also gives
per-epoch train and validation loss and explicit early stopping, both required.
**Partly superseded by D13 (2026-12-14):** PyTorch stays; the lab architecture is no
longer required.

## D6. Paper sources not tracked
By user request `paper/*.tex` is ignored and only the PDF is committed.
Consequence: the PDF is the only versioned record of the paper. Figures it uses are
regenerated from `results/`, which is tracked.

## D7. Agent environment: CLAUDE.md, SESSION.md, one project skill
Alternatives: no agent files; many skills (one per stage).
Why: `CLAUDE.md` holds stable rules, `SESSION.md` holds volatile state, so neither goes
stale. Only one workflow repeats (closing a stage), so only one skill: `checkpoint`.
Both `CLAUDE.md` ("Lessons") and the skill ("Changelog") are updated after each review.

## D8. Branch per stage, merged by pull request on GitHub
Remote: `github.com/fjarmula/atlas-higgs-hybrid`. C0 went to `main` directly, because
`main` did not exist yet. From C1 on, each stage branch is pushed and merged through a
pull request after review, so each checkpoint has one reviewable diff.
**Amended 2026-12-14 (user):** the user approves the branch; a `pr-reviewer` subagent
(Sonnet, `.claude/agents/pr-reviewer.md`) then reviews the PR against `CLAUDE.md`, posts
its review as a comment and merges. Merge commits, not squash, so each stage's small
commits stay visible on `main`. The review is posted as a comment because GitHub does not
let an account approve its own pull request.

## D9. Sample first, then split; both stratified with exact sizes
Alternative: split the full partition, then subsample each split.
Why: sampling 20,000 events first and splitting with integer sizes gives exactly
12,000 / 4,000 / 4,000 rows with the same signal fraction (0.343) in each, which keeps the
reported counts simple. Events are independent simulations, so no grouping is needed.

## D10. `EventId` kept in the table as an identifier only
It is needed to trace worked cases back to the source file. `load_partition` drops every
other excluded column, and no model or rule reads `EventId`.

## D11. Checksum check on download
CERN Open Data publishes an adler32 for the file (`e4717bbe`). The download is rejected
if it does not match, so every result traces back to a known input.

## D12. LaTeX built locally with Tectonic at C8
Alternative: Overleaf (the user offered both).
Why: a local build lets the page limit (15) be checked and the PDF be committed in the
same workflow as the code. Overleaf stays the fallback.

## D13. MLP architecture is ours; the baseline is a fixed, untuned default
User override (2026-12-14): the lab MLP need not be reused, only PyTorch.
Choice: a configurable MLP (depth, width, activation, dropout). The baseline is
2 hidden layers x 32 ReLU units, Adam lr 1e-3, batch 64, early stopping on validation loss.
Alternatives: the lab's 1 x 16 net; picking the baseline by a validation sweep.
Why: two layers of 32 is a common small default for a handful of tabular inputs and
is fixed before any validation score is seen, so the baseline stays an honest
"no tuning" reference. A sweep would make the baseline already tuned and leave stage 4
nothing to measure. Whether depth or width matters is answered separately, by the
architecture study in C6 and by the tuning search space.

## D14. Tuning: Bayesian search (TPE), random search as a control
User override (2026-12-14): no grid search.
Choice: Optuna's TPE sampler selects the tuned model. Random search over the same space
with the same trial budget runs as a control. Both are seeded; trial 0 is the baseline.
Alternatives: random search alone; a hand-written Gaussian-process optimizer (as in lab 5);
grid search (excluded by the user).
Why: the space mixes log-scaled continuous (lr, weight decay), integer (width, depth) and
categorical (batch size) parameters. TPE handles that mix directly, while a GP needs
encodings for the categorical part. Optuna's seeded samplers make trials reproducible and
log every trial. The random-search control tells whether the model-based sampler earned
its extra complexity on this problem; "it did not" is a valid result.
Optuna is added as a dependency in C5, the stage that first uses it.

## D15. Sigmoid + BCE implemented as logits + `BCEWithLogitsLoss`
Same model and loss as the brief's "sigmoid output, binary cross-entropy". Folding the
sigmoid into the loss avoids `log(0)` when outputs saturate. `predict_proba` applies the
sigmoid, so every stored probability is a true p in [0, 1].

## D16. Early stopping on validation loss, patience 20, cap 300 epochs, best weights kept
Alternatives: stop on validation macro-F1; fixed epoch count (the labs used 200).
Why: loss is smooth and threshold-free, F1 jumps with single events near 0.5. Keeping the
best-epoch weights makes the stopping rule part of the model, not a training accident.
The same rule applies to every tuning trial (brief: "same early-stopping rule").
Both loss curves are recomputed on the full split in eval mode after each epoch, so
train and validation losses are measured the same way.

## D17. No class balancing
The training signal fraction is 0.343: imbalanced, but not rare. The brief fixes the
decision threshold at 0.50 and scores with macro-F1, which already weighs both classes.
Reweighting would shift the probabilities the hybrid's 0.20 / 0.80 band relies on.

## D18. Own `Scaler` instead of a sklearn pipeline
Median imputation + z-score in ~20 lines, stored as plain numbers. The fitted values go
into `results/baseline/summary.json`, so the report can quote them. With four complete
features imputation does nothing today; it guards the 30-feature study in C6.

## D19. Expert facts use `DER_mass_vis` and `PRI_tau_pt` only
Alternatives: also `PRI_met` and `PRI_lep_pt`.
Why: in the training split (12,000 events, signal fraction 0.343) the signal fraction per
decile ranges from 0.067 to 0.575 for visible mass and from 0.145 to 0.545 for tau pT.
For lepton pT it stays between 0.304 and 0.393, so no interval supports either class
better than the base rate. Missing ET is U-shaped (0.242 to 0.495) and no decile passes
0.5, so it gives no firm signal fact and only a weak background fact. Both are left to
the MLP.

## D20. Facts are intervals at training quantiles; middle intervals assert nothing
Each feature is cut at fixed quantiles of the training split. An interval either asserts
one named fact or none. The quantile levels are frozen in `configs/default.toml`; the GeV
values are recomputed from train on each run, which is deterministic, and written to
`results/expert/summary.json`.
- `PRI_tau_pt`: LOW below q0.30 (25.8 GeV), HIGH from q0.70 (41.2 GeV), nothing between.
  The signal fraction rises monotonically with tau pT, so the outer 30% on each side are
  the regions with a clear majority (support table: purity 0.835 and 0.529).
- `DER_mass_vis`: LOW below q0.20 (56.0), no fact to q0.60 (79.9), WINDOW to q0.90
  (117.5), HIGH above. Deviation from plain LOW / HIGH: the signal fraction is not
  monotone in visible mass (decile fractions 0.107, rising to 0.575 at 87 to 97 GeV, then
  0.067 above 117.5 GeV), as expected for a resonance whose visible mass sits below
  125 GeV because neutrinos escape. Two levels cannot name a peak, so the mass gets a
  third named level, WINDOW. The edges are where the decile signal fraction first passes
  0.5 (q0.60) and where it collapses (q0.90); q0.20 is where it falls below 0.22.
Alternatives: physics constants (for example a 100 to 150 GeV window); a distance
|m - m0| with LOW / HIGH levels. Quantiles were preferred because the brief asks for
training-derived cuts, and a derived distance would hide the GeV value behind a fact.
Cut values are rounded to 0.1 GeV, so the conditions printed in the support table are
exactly those the engine applies; that is far below detector resolution.

## D21. Rule base R1 to R4; conflicts cannot occur with these rules
R1 WINDOW mass and HIGH tau gives 1; R2 HIGH mass, R3 LOW mass, R4 LOW tau give 0.
Training support is in `results/expert/support.md` (R1 purity 0.723 on 1,637 events;
R2 0.933, R3 0.837, R4 0.835). A second signal rule was considered for HIGH tau with mass
in the no-fact interval; its training purity is 0.521, too close to chance to call firm.
R1 needs facts that exclude R2, R3 and R4, so no event can get support for both classes.
The engine still implements the conflict rule (both classes supported gives uncertain),
and the tests cover it, so a later rule base cannot silently drop it.
Validation was used only as a check (coverage 0.598, accuracy on decided 0.813, against
0.609 and 0.814 on train). It changed no rule.

## D22. Expert outputs: uncertain coded -1, test outputs stored unscored
Decisions are 1, 0, or -1 for uncertain, in one integer column so later stages can compare
arrays. Per-event traces (values, facts, fired rules, status, decision) for validation
and test go to the git-ignored `results/runs/expert/predictions.csv` for C4. No metric is
computed on the test split in C3.

## D23. Markdown tables written by a 10-line helper
Alternative: `pandas.DataFrame.to_markdown`, which needs the `tabulate` package.
Why: one helper avoids a dependency for a formatting task, and C4 reuses it for the
results table.

## D24. Expert and MLP rows read with the same review columns
The expert's uncertain events (no rule fired, or a conflict) count as reviews, the same
way as the hybrid's review queue, so the three rows share one definition: an event a
system does not decide is handed to a human. The MLP decides every event at p >= 0.50,
so its row has 0 reviews. Recall* is accepted true positives over all actual positives,
so a positive in review counts as not found.
Alternative: leave the review columns empty for the expert and the MLP.
Why: the brief compares all five systems on coverage and Recall*. A shared definition
lets each column be compared down the table without a footnote.

## D25. C4 evaluates the saved predictions; test scored once, validation shown for context
The hybrid stage reads the per-event outputs saved by C2 and C3 and refits nothing. It
joins them on EventId and split and stops if the event sets or labels differ. The same
three rows are written for validation (`table_val.md`) and test (`table_test.md`). The
test table is the reported result, and no choice in C4 reads it. Each event gets one of
four reason codes (agree, disagree, uncertain_confident, uncertain_band), counted in
`results/hybrid/summary.json`. The per-event frame goes to the git-ignored
`results/runs/hybrid/predictions.csv` for the review-queue analysis in C6.
Alternative: retrain the MLP and rerun the engine inside the stage.
Why: the hybrid must combine exactly the models the earlier rows report. Reading the
saved outputs guarantees that and keeps the stage fast and byte-identical on rerun.
Ratios are stored to 4 decimals in JSON and printed to 3 in the Markdown tables.

## D26. Worked cases chosen by the lowest test EventId in each group
Case A is the first test event (by EventId) accepted because the expert agrees with the
MLP on class 1. Case B is the first test event sent to review because the expert
disagrees. Alternatives: pick by hand; pick the most confident event in each group.
Why: a fixed rule rules out picking cases that flatter the method. Group A uses
agreement on signal so the one signal rule (R1) appears; agreement on background would
show only the simpler background rules. The cases are illustrations, not evidence, so
the true label is printed but is not used to choose them.

## D27. Byte-identical results enforced by `make reproduce`
`make reproduce` reruns every pipeline stage and fails if any file under `results/`
differs from git or is new. It is a Make target, not a pytest test, because tests never
read the real data. The checkpoint skill and `pr-reviewer` both run it; the reviewer links
the main checkout's `data/raw` into its worktree, so no download is needed.
Alternatives: keep the invariant as a written rule; hash single files in a test.
Why: the written rule did not stop PDF timestamps blocking PR #1, the reviewer asked twice
for an enforced check, and on PR #4 it could not rerun at all. A full rerun takes about
25 s today. The tuning stage adds its target to `reproduce`; if its runtime grows past a
few minutes, the target is split rather than dropped.

## D28. Stage sessions start from a short brief built by a `stage-brief` skill
The coordinating session confirms the previous PR is merged and `main` is pulled, carries
the reviewer's notes into the brief, and fills a template of stage-specific fields only.
Only the session that owns a branch commits to it.
Alternatives: hand-written briefs (C1 to C4); a template file in `docs/`.
Why: C2 was branched from an unmerged C1; the C3 and C4 briefs were 740 and 644 words,
mostly repeating `CLAUDE.md`; PR #1 reviewer notes were lost between stages; and the
coordinator and the C3 session both committed the same `CLAUDE.md` rule (48bee00,
2beb524, reverted in b75bfaf). A skill holds the merge check as a step to run, which a
template file would not.

## D29. Search space encoding and trial reproducibility (C5)
Every hidden layer shares one width (depth 1-3, width 8-128 log). Activation stays ReLU,
the baseline's; it is not in PLAN's space. Weight decay is a yes/no choice, then
log-uniform in 1e-6 to 1e-3 when yes, because a log scale cannot reach the baseline's 0.
Every trial trains with the config seed, so a trial's score depends on its config only,
and retraining the selected config gives the same model (`atlas final` checks that the
validation macro-F1 matches the trial exactly). Trials run on one thread with seeded
samplers (`TPESampler(seed)`, `RandomSampler(seed)`); one thread gives the same baseline
probabilities as C2 did.
Alternatives: a width per layer; activation in the space; a new seed per trial.
Why: one width keeps the space at the six axes PLAN names and keeps the depth effect
readable; per-layer widths triple the integer axes for 40 trials. A new seed per trial
would mix seed noise into the comparison of configs; seed spread is a C6 question.

## D30. Tuned rows come from separate `tune` and `final` stages
`atlas tune` runs both searches and writes `results/tuning/` (`trials.csv`, every trial of
both samplers; `best_so_far.csv`; `summary.json` with the best trial of each). It reads
train and validation only. `atlas final` retrains the TPE-selected config, saves its
predictions, runs them through `hybrid.decide` with the frozen thresholds, and writes the
five-row tables (`results/final/table_{val,test}.md`), their summary, and the stacked bar
figure for the test split (`results/figures/outcomes_test`). The C4 tables stay as they
are. The random search is a control only: its best trial is reported, never deployed.
Alternatives: one stage; adding the tuned rows inside `atlas hybrid`.
Why: the search is the slow part (D27 asks for a split when a target grows). Keeping C4's
files untouched means C5 cannot change a number C4 reported.

## D31. Stage C5b: audit and ceiling study before C6, findings in an append-only log
User request (2026-12-14): results are poor; find a better architecture and a better
expert, or show why the 4-feature setup cannot do much better; keep what was found.
Choice: a stage between C5 and C6 that audits the pipeline, runs cheap ceiling probes,
and ranks follow-up experiments. Every experiment goes to `docs/FINDINGS.md`; entries are
never edited, a later one supersedes an earlier one by reference.
Alternatives: go straight to a larger tuning search; fold the probes into C6.
Why: before spending compute on search, the probes tell whether any search can move the
numbers. They show it cannot by much on four features (F7, F8, F10, F11), which changes
what C6 should measure. An append-only log keeps superseded readings (F4 vs F8) visible.

## D32. Ceiling probe on train and validation only, written by `atlas probe`
`atlas probe` drops the test split on load and scores everything on validation. k-NN's k
is chosen by 5-fold CV log-loss on train, HGB uses defaults with the config seed, the
expert oracle bins at train quantiles (deciles in 2D, sextiles in 3D) and ranks cells by
train purity. The 30-feature diagnostic reads all `DER_*` and `PRI_*` columns of the same
events and never the excluded columns. Settings live in `[study]`; the stage is part of
`make reproduce` (about 2 min).
Alternatives: score probes on test; tune HGB and k-NN on validation.
Why: probes inform choices that are still open, so test must stay unseen. Tuning the
references on validation would make them optimistic against an MLP that was not.
The oracle's 3D cells are finer than the 2D ones (up to 216 vs 100; 214 and 216 are
non-empty in train for the MET and lepton pT variants), so its 3D numbers are an
upper bound, not a like-for-like comparison.

## D33. Derived inputs for the MLP run as a study row only (E4)
Proposal: add log1p of each feature, tau/lepton pT ratio and pT sum as MLP inputs, all
computed from the four brief features. Run first as a study row with 10 seeds.
Approval needed: changes the MLP inputs of the main table (frozen in PLAN, "Inputs").
Expected gain 0.000 to 0.005 macro-F1 (F7: gradient boosting, invariant to monotone
transforms, does not beat the MLP; F6: MET skewness 27.7). Recommendation: run as a
study only; promote only if the 10-seed mean gain exceeds 2 seed std (0.005).
Approved by the user (2026-12-14) as recommended: study row only; the main table keeps
the four raw inputs.

## D34. Class weighting runs as a study row only; D17 stands (E5)
Proposal: `pos_weight` = train background/signal ratio (1.92) in `BCEWithLogitsLoss`.
Approval needed: reverses D17. The MLP predicts signal for 29% of val events against 34%
true signal (F6), so macro-F1 at the fixed 0.50 cut likely rises by 0.005 to 0.010, while
accuracy may fall and probabilities no longer estimate P(signal), which shifts what the
hybrid's 0.20 / 0.80 band means. Recommendation: study row only; keep D17 in the main
table, because the gain is a threshold shift the brief fixes, not better ranking (AUC
unchanged by construction up to training noise).
Approved by the user (2026-12-14) as recommended: study row only; D17 stands in the
main table.

## D35. The expert's limit is argued, not patched; R1 to R4 stay frozen (E6)
Proposal: keep R1 to R4 frozen and report F10 as the expert's limit: 100 purity-ranked
cells on mass and tau pT reach 0.819 at the expert's coverage against R1 to R4's 0.813;
adding MET gives at most 0.827 with 141 of 214 non-empty cells; lepton pT gives 0.801. Optionally, run one
or two MET rules as an expert variant outside the main table.
Approval needed: only for the variant to enter the main table (rule base frozen after C3).
Why: the possible gain (under 0.008 accuracy on decided) is below what the hybrid policy
already gets from MLP confidence (F9), and inside the uncertain region no single feature
reaches AUC 0.60 (F10), so more one-feature facts cannot close the gap.
Approved by the user (2026-12-14) as recommended: the limit is argued from F10; R1 to R4
stay frozen; MET rules are an optional variant outside the main table.

## D36. Stage C5c: how E1 to E7 run, and when they may read test
Choice: one module per experiment under `src/atlas_hybrid/experiments/`, one stage each
(`atlas e1` to `atlas e7`, all in `make reproduce`), settings in `[experiments]`. Every
choice is made on validation. Test is loaded only for the approved variant rows (E4 to
E6 under D33 to D35, and the E7 diagnostic) and scored once, at the config seed, after
selection; each such result carries a `test_note` and its FINDINGS entry says so. E1 to
E3 never load test. Seeded runs go to worker processes, one torch thread each, so the
numbers do not depend on the worker count (tested). A gain is "outside noise" only when
its seed mean exceeds 2 x 0.0027 (F8), the D33 promotion rule; paired seed deltas and
their 95% interval are reported beside it.
Alternatives: one study module for all seven (conflicting parallel edits, a 1,000-line
file); score test for every experiment (test would inform choices still open);
run seeds in series (E2's 120 runs take about 10 min instead of about 2).
Why: keeps test unseen for everything that is still a choice, and keeps the grid
cheap enough for `make reproduce`.

## D37. E6 rule variant: two MET rules designed on train only
Choice: the variant names the frozen unnamed intervals (mass 56.0 to 79.9 GeV as
SHOULDER, tau pT 25.8 to 41.2 GeV as MID) and adds a MET fact at train quantiles 0.3
and 0.8 (MODERATE, HIGH). R5: SHOULDER mass, HIGH tau, HIGH MET then signal (train
purity 0.71 on 351 expert-uncertain events). R6: WINDOW mass, MID tau, MODERATE MET then
background (train signal fraction about 0.33). Variants R1-R4+R5 and R1-R4+R5+R6.
R1 to R4 fire exactly as before (checked in `atlas e6`); R5 and R6 cover only events the
frozen rules leave uncertain, so no new conflicts.
Alternatives: pick cells from the 3D oracle (opaque, 141 cells); a MET-only rule
(conflicts with R2 and R3 on high- and low-mass events).
Why: R5 has a physics reason (neutrinos from both taus raise MET and lower the visible
mass below the peak); the train table of the uncertain region shows no purer readable
MET region. Designed from train alone, before any val or test score of the variant.

## D38. Stage C6, short version: analyses on saved outputs, no training
Choice: C6 runs no new training. Two stages: `atlas findings` (review queue from the saved
hybrid decisions, bootstrap intervals of the test table) and `atlas figures` (five paper
figures from tracked result files). Items already answered in C5b and C5c point to their
F entries (seed spread F8, band sweep F12, architecture F13, 4 vs 30 features F18).
The bootstrap resamples test events with the models fixed (`[study] n_bootstrap` = 1,000,
config seed), gives percentile intervals per row and for five paired row differences on
the same resamples, and writes `results/final/bootstrap_test.*` beside the unchanged main
table. The test split is read here only to describe decisions already made.
Alternatives: retrain each row over seeds for intervals that include seed noise; one
stage for both outputs.
Why: the user asked for a short C6; F8 already gives seed noise, and event noise is the
part readers of a single test table lack. Splitting figures from analyses lets the paper
figures be redrawn without touching data.

## D39. Stage C6b: readiness probes run outside the pipeline
Choice: the two C6b probes (calibration, data scaling beyond the cap) ran as scripts in the
session notes folder (`c6b-probes/probe_{a,b}.{py,json}`), using library functions, seeded,
train and validation only; reruns are byte-identical. They write nothing to `results/` and
add no stage. If the paper cites F22 or F23, C7 ports them into `src/atlas_hybrid/` as one
`atlas` stage in `make reproduce`, tracked JSON under `results/study/`.
The extra events in F23 come from the challenge training partition with every frozen-split
EventId removed; they are a diagnostic of the cap, never an input to a table row.
Alternatives: a full stage with tests now; skip the probes.
Why: the audit asked whether more experiments are worth running; a 1-minute probe answered
that, and a stage is worth its cost only once the paper uses the numbers.
Sources from the idea search (verify before citing in C8): Chow 1970, IEEE TIT 16(1):41-46;
Geifman and El-Yaniv 2017, arXiv:1705.08500; Guo et al. 2017, arXiv:1706.04599;
Angelopoulos and Bates, arXiv:2107.07511; Gorishniy et al. 2021, arXiv:2106.11959, and
2022, arXiv:2203.05556; Grinsztajn et al. 2022, arXiv:2207.08815; Hollmann et al. 2025,
Nature 637:319; Mueller et al. 2019, arXiv:1906.02629; Mukhoti et al. 2020,
arXiv:2002.09437; Adam-Bourdarios et al. 2015, PMLR 42:19-55; Cover and Hart 1967, IEEE
TIT 13(1):21-27.

## D40. Stage C6c, E8: attribution of the 30-feature gain, validation only
Choice: one stage `atlas e8` (in `make reproduce`) that reuses E7's input path: all 30
DER_*/PRI_* columns joined by EventId, -999 as NaN, then the train-fitted Scaler (train
median imputation, z-scoring) with no missing indicator. So an undefined jet column and a
failed DER_mass_MMC both become the train median; only PRI_jet_num marks the absence.
Three views, each paired by seed against the 4 brief features with the baseline MLP:
add-one (26 runs of 4 + one extra), physics groups (4 + group, and 30 minus group), and
greedy forward selection on mean val macro-F1 (AUC breaks ties). Seeds: 5 for add-one and
groups (0 to 4), 3 for forward selection (0 to 2), 5 forward steps. Test is never loaded.
Groups, from the column definitions in the CERN record documentation (Adam-Bourdarios et
al. 2014), each extra column in exactly one group:
mass (DER_mass_MMC, DER_mass_transverse_met_lep); momentum (DER_pt_h, DER_pt_tot,
DER_sum_pt, DER_pt_ratio_lep_tau, PRI_met_sumet); angles (DER_deltar_tau_lep,
DER_met_phi_centrality); directions (raw eta and phi of tau, lepton and MET); jets
(PRI_jet_num and the leading, subleading and summed jet columns); vbf (DER_deltaeta_jet_jet,
DER_mass_jet_jet, DER_prodeta_jet_jet, DER_lep_eta_centrality, defined only with 2 jets).
Alternatives: permutation importance or SHAP on the 30-feature MLP (one model, measures
use of a column, not the gain from adding it, and splits credit among correlated columns
arbitrarily); 10 seeds as in E7 (about twice the runtime, past the 20-minute budget of
`make reproduce`); a missing indicator per column (changes E7's inputs, so the 30-feature
reference would no longer match F18).
Why: add-one answers "which single column is missing from the 4", groups answer "which kind
of information", and forward selection shows how few columns reach the 30-feature score.
Forward selection picks on validation, so its curve is slightly optimistic; the add-one and
group gains are the unbiased part.
Runtime: `make reproduce` took 36.6 min wall on the C6c run (E8 4.3 min, E9 0.25 min when
run alone), past the 20-min budget; the user kept the seeds and steps as they are
(2026-12-14).

## D41. Stage C6c, E9: expert variants with one extra column, and one test row
Choice: stage `atlas e9` (in `make reproduce`). Two variants, each R1 to R4 plus two rules,
facts named as in E6 (D37) so R1 to R4 fire exactly as before (checked):
R1-R4+R7+R8 over DER_pt_h, the column E8 ranks first by val macro-F1 (cuts at train
quantiles 0.5 and 0.8: 38.2 and 92.0 GeV): R7 LOW pT(H) and MID tau then background, R8
HIGH pT(H), WINDOW mass and MID tau then signal. R1-R4+R9+R10 over
DER_mass_transverse_met_lep (cut at train quantile 0.6: 57.9 GeV): R9 HIGH transverse
mass and MID tau then background, R10 HIGH transverse mass and SHOULDER mass then
background. Every cut and rule comes from train class counts in the region R1 to R4 leave
uncertain; no val or test score was read before they were fixed. The test split scores
each variant once, and the MLP and the hybrid (frozen R1 to R4, frozen band) with
inputs 4 + DER_pt_h once, at the config seed. All outside the main table.
Alternatives: only the E8 top column (the task's wording); DER_pt_h gives no readable
region purer than 0.73 on train, so the variant alone would show only that pT(H) does not
make good rules. The transverse mass is second in E8 (0.0036 macro-F1 behind, 1.3 seed
std, so a tie) and first by AUC gain, and its high tail is 0.86 pure background on train,
so it is the fair test of whether an extra column helps a rule base.
Why: separates two questions: does the column help the MLP (E8), and can a person write
it as a rule (E9). The test row is the one number a reader would ask for: what the brief's
system scores with one more input.

## D42. Stage C6d: behaviour-preserving cleanup before C7
Choice: a ranked list of ten changes (PLAN C6d) that move the remaining scoring logic out
of `cli.py` into the library, remove duplicated helpers and dead code, consolidate test
builders in `conftest.py`, and rewrite the README. Every tracked file under `results/`
stays byte-identical, checked with `make reproduce`; no CLI command, Make target, config
key or dependency changes.
Alternatives: a broader restructure (config dataclasses in one module, a shared `SeedTask`
builder, one top-n-confident helper); each is declined in PLAN C6d with its reason.
Why: C7 needs every number callable from the library, and a reader of C8 should find one
definition of each step. Changes to tracked outputs (the E9 cut table) wait for C7.

## D43. The class threshold stays 0.50 in the main table; a validation sweep is a study (E12)
Choice: every main-table row keeps p >= 0.50 (brief, frozen). Stage `atlas e12` sweeps the
MLP class threshold t from 0.20 to 0.80 in steps of 0.01 on validation only (baseline
config, seeds 0 to 9), with the hybrid using p >= t as its MLP class and the frozen band
0.20 / 0.80. It marks 0.50, the macro-F1 and accuracy optima of the seed mean, and the
prior-shift cut 1 / (1 + w) = 0.343 of E5 (F16). Figure `c7_threshold_sweep`; F30.
Alternatives: report the hybrid at the macro-F1-optimal t (changes a frozen number and
selects on the split that reports it); move the band with t (two changes at once).
Why: the brief names no misclassification costs, so the cut that minimises expected error
is the Bayes cut p = 0.5, and that cut is only right if p is calibrated, which E10 (F28)
measures (ECE 0.015, fitted temperature 1.016). The sweep confirms it: the accuracy
optimum is t = 0.51, 0.0002 from 0.50. Macro-F1 weights the rarer signal class more, so
its optimum sits lower (t = 0.46, +0.0025, inside the 2 x seed-std noise bar). A cost
or a recall target would justify another t; the sweep shows what each would trade.

## D44. Probes A and B become stages E10 and E11 (fulfils D39)
Choice: the C6b probes are ported into `src/atlas_hybrid/experiments/` as `atlas e10`
(calibration) and `atlas e11` (data beyond the cap), in `make experiments` and `make
reproduce`, with tracked `results/study/e10.{json,md}` and `e11.{json,md}`. Changes from
the scripts: the temperature is fitted by an unpenalised logistic regression on logit(p)
without intercept (same optimum as the bounded scalar search, no direct scipy use); train
calibration is the mean over seeds 0 to 9 instead of seed 42 alone; the reliability table
pools all ten seeds. E11 takes its extra events from `data.extra_events`, which drops every
EventId of the frozen event table (train, val and test) and raises if one remains;
`e11_scaling.check_disjoint` checks again against train and val inside the run, and the
JSON records the overlap (0). The extra events never reach a table row.
Alternatives: keep the scripts in the notes folder (the paper could not cite them).
Why: the paper cites the calibration result for D43 and the scaling result for the
plateau, so both must reach `results/` by code (D39).

## D45. Data placeholders tracked; reviewer links the raw file (PR #12)
Choice: `data/raw/.gitkeep` and `data/processed/.gitkeep` are tracked and `.gitignore`
ignores everything else under `data/` (`data/**`, `!data/**/`, `!data/**/.gitkeep`), so a
fresh clone shows where `make data` writes. Because `data/raw` now exists in every
worktree, the `pr-reviewer` agent links the downloaded `*.csv.gz` file into the
worktree's `data/raw/` instead of linking the directory (`ln -s` would have put the link
inside the existing directory). Tested in a throwaway worktree: `make data` rebuilds the
split from the linked file without a download.
Alternatives: untracked `data/` (a newcomer has to read the README to find the layout).
Why: recorded after the PR #12 review, which asked for a decision entry for both changes.

## D46. Paper colormaps: inferno for maps, viridis for ordered series
Choice: the signal-fraction map uses inferno on a fixed 0 to 1 scale with cell counts in
black or white by luminance; ordered line series (depths in `c6_architecture_grid`, the
three hybrid curves in `c7_threshold_sweep`) sample viridis between 0.15 and 0.85. Class
colours (signal blue, background orange) and the categorical tab10 groups stay.
Alternatives: the hand-made orange-grey-blue diverging map centred on the training signal
fraction (readable on screen, not perceptually uniform, loses order in grayscale);
inferno for the series too (its orange end clashes with the background class colour
drawn on the same axes).
Why: asked by the user (2026-12-15); inferno and viridis are perceptually uniform and
keep their order in grayscale print.

## D47. The notebook is executed by `make notebook` and tracked with its outputs
Choice: `make notebook` runs `notebooks/report.ipynb` in a fresh kernel with nbclient
(`report.execute_notebook`, no timing metadata) and saves it with outputs; it is part of
`make reproduce`, which now also fails if `notebooks/` differs from git. nbclient and
ipykernel are dev dependencies (user, 2026-12-15). The setup cell turns on inline figures
and silences tqdm's missing-ipywidgets warning, whose text holds an absolute path.
Reruns are byte-identical (checked).
Alternatives: run the code cells with plain Python and save the notebook without outputs
(no dependency, but a reader on GitHub sees no table or figure); nbconvert (larger).
Why: the brief asks for a notebook that shows the results; tracked outputs make it
readable without a kernel, and the reproduce check keeps them in step with the code.

## D48. Paper compiled in Overleaf; `make paper` packs the upload (supersedes D12)
Choice: no LaTeX engine is installed locally, and the user chose to compile in Overleaf
(2026-12-16) rather than install Tectonic. `paper/paper.tex` stays local (D6). `make
paper` copies the figure PDFs that `paper.tex` includes from `results/figures/` into
`paper/figures/` and zips both into `paper/overleaf.zip` (both ignored); if `tectonic` is
on the PATH it also builds `paper/paper.pdf`. `paper.tex` sets `\graphicspath` to
`../results/figures/` and `figures/`, so it compiles in the repository and in Overleaf
unchanged. The user commits `paper/paper.pdf` after compiling.
Alternatives: install Tectonic (about 30 MB plus a TeX package cache); keep the figures
only under `results/` (an Overleaf upload would miss them).
Why: user's choice. The 15-page limit is checked on the Overleaf build.
Citations: every reference was checked against its publisher, arXiv, Crossref or DataCite
record on 2026-12-16. Geifman and El-Yaniv 2017 is cited as arXiv:1705.08500 because the
fetched pages did not show its venue. Of the D39 list, only Chow 1970, Geifman and
El-Yaniv 2017, Guo et al. 2017 and Adam-Bourdarios et al. 2015 are cited; Bergstra et al.
2011 (TPE), Akiba et al. 2019 (Optuna) and the CERN Open Data record are added.

## D49. The report notebook is a percent-format script (supersedes D47)
Choice: the report is `notebooks/report.py`, a plain Python file whose `# %%` and
`# %% [markdown]` markers split it into cells. `make notebook` runs it with
`uv run python notebooks/report.py`; it writes no file, so the `reproduce` check on
`notebooks/` and `results/` stays. `notebooks/report.ipynb`, `report.execute_notebook` and
the nbclient dev dependency are removed. ipykernel stays: VS Code needs it to run the
`# %%` cells interactively. The `%matplotlib inline` magic is dropped (a syntax error in a
script); `plots` already selects the Agg backend, so nothing blocks without a display.
Alternatives: keep the .ipynb with tracked outputs (D47: readable on GitHub, but a large
JSON diff for every figure change and an extra executor dependency); jupytext to keep both
files in step (one more tool, two files to review).
Why: asked by the user (2026-12-16). Outputs are no longer tracked, so a reader runs the
script, or opens it as a notebook, to see the figures. The brief's "runnable notebook" is
met because editors open `# %%` files as notebooks; the diff is plain text.

## D50. One colormap: every figure draws from inferno (supersedes D46)
Choice: `plots.py` takes every data colour from inferno. Signal is inferno(0.25), dark
purple; background is inferno(0.65), orange-red (0.65 rather than 0.70 for more contrast on
white). Ordered series and the categorical physics groups in `c6c_feature_attribution`
sample inferno evenly between 0.10 and 0.75; the pale yellow end above 0.75 has too little
contrast on a white page. Neutral marks stay grey: `INK` for references and the residual
models in `c6_architecture_grid` (also an X marker, since the depth series use the inferno
range), and light grey for review bars. Bar labels pick black or white by luminance.
viridis and tab10 are no longer used.
Alternatives: keep D46 (inferno for maps, viridis for series, blue and orange classes);
viridis everywhere (its yellow end has the same contrast problem and it reads less well for
two classes).
Why: asked by the user (2026-12-16, relayed by the coordinating session): one colormap
across all figures. inferno was already the map colormap and keeps its order in grayscale.
Every tracked figure was regenerated; no number changed.

## D51. C8 study stages E13 to E16 rescore saved outputs
Choice: four tracked stages, run by `make e13` to `make e16` and part of `make experiments`.
E13, E14 and E16 read the saved seed-42 per-event outputs of the main table
(`results/runs/{expert,hybrid,tuned_hybrid}/predictions.csv`, flag `needs_saved`); they
refit nothing and choose nothing on test, so the main table is unchanged. E13 recomputes
the hybrid at each band and fails if h = 0.30 does not reproduce the saved column. E14 uses
those saved outputs only (one seed), not 10 retrained seeds: its question is about the
models in the table. E15 fits 1-NN, k-NN and HGB on train plus the extra events of E11
(no overlap with train, val or test) and scores val only; its Cover-Hart lower bound is
asymptotic, so the paper calls the bracket an estimate. E16 is descriptive.
Alternatives: leave the test gap and the Bayes question as hedges in the text (the review
graded that as a gap); E14 over 10 seeds (about 10 minutes for the same answer on a
question that concerns the seed-42 models).
Why: approved by the user ("Apply all", 2026-12-16, relayed by the coordinating session)
after the C8 review, which found the abstract's 0.016 was a validation number and asked for
direct evidence for the Chow explanation and the ceiling.

## D52. Outcome bars show counts; figures lose internal labels
Choice: `outcome_bars` plots event counts (0 to 4,000) with the count on each segment,
not shares. Figure text drops stage and file labels ("(E5)", "frozen", "brief, main
table") in favour of plain descriptions ("policy band 0.20 to 0.80", "t = 0.50 (results
table)"); the attribution panel adds hatching per physics group.
Alternatives: shares with counts in the caption (the first version).
Why: the brief asks for counts in the stacked bar; the review found the internal labels
unreadable to an outside reader. Approved with "Apply all" (2026-12-16).

## D53. Paper numbers may be simple arithmetic on tracked files
Choice: a number in the paper either appears in a tracked file under `results/` or is a
count, median, difference or ratio computed directly from one tracked file, with the file
named here: TPE and random-search median trial (0.7351, 0.7320) and trials above the
baseline (17 and 11 of 40) from `results/tuning/trials.csv`; the share of the 30-feature
gap closed by forward selection (53% at one column, 87% at five) from
`results/study/e8.md`; percentages of tracked ratios.
Alternatives: have `atlas findings` emit each derived number (more code for five numbers
that a reader can recompute in one line).
Why: the C8 review (B11) flagged these as untracked. They are reproducible from tracked
files without running a model, which is what D39 protects.

## D54. Paper figures are drawn at their printed width
Choice: the eight figures the paper includes are built at the width LaTeX prints them
(one column 3.3 in, full text width 6.85 in, the data-scaling figure at 0.75 of it) under
one rc context in `plots.py`: 8 pt labels, 7 pt ticks, legends and annotations. In the
threshold sweep the three hybrid lines take inferno shades that are not neighbours
(0.10, 0.43, 0.75) and every line has its own marker. The band sweep names h = 0.30 in
the legend entry of the policy-band circle and keeps its legend above the axes; its h = 0
label runs leftwards so it stays inside the axes. Exploratory figures keep their sizes.
Alternatives: keep 6 to 12 in figures and let LaTeX shrink them (text printed at 3 to 4 pt,
second review); make every figure full width (doubles the page count of figures).
Why: asked by the user ("Redraw figures", 2026-12-16, relayed by the coordinating session)
after the second review; still inferno only (D50).

## D55. The paper is built locally with Tectonic (partly supersedes D48)
Choice: `make paper` compiles `paper/paper.tex` with Tectonic (installed with Homebrew)
into `paper/paper.pdf`, and still writes `paper/overleaf.zip`, so Overleaf remains possible.
The tracked PDF is the local build. Layout is checked on the built PDF: page count, every
float before the bibliography (`\FloatBarrier` before Limitations and before the
references), and no overfull boxes in the log.
Alternatives: keep compiling in Overleaf only (D48: each layout change needs a round trip
through the user).
Why: asked by the user ("install the latex compiler - that will be quicker", 2026-12-16,
relayed by the coordinating session). D48's citation checks and `make paper` packing stay.
`paper/` is outside `make reproduce`: a rebuild may change the bytes of the tracked PDF
(the PDF records its build time), so the PDF is committed only when the paper changes.

## D56. An executed `report.ipynb` is tracked beside `report.py` (partly supersedes D49)
Choice: `notebooks/report.ipynb` is generated from `notebooks/report.py` with jupytext,
executed once with nbconvert in a fresh kernel, stripped of per-cell timing metadata, and
tracked with its outputs (13 inline figures, about 1.5 MB). `report.py` stays the source:
`make notebook` still runs the script and writes no file, so the `reproduce` check on
`notebooks/` is unchanged. Inline figures come from jupytext-commented magics in
`report.py` (`# %config InlineBackend.figure_formats = ["retina"]`, `# %matplotlib
inline`): a comment to plain Python, a magic in the notebook. jupytext and nbconvert are
run with `uv run --with`, not added as dependencies. To refresh after editing `report.py`:
`uv run --with jupytext jupytext --to ipynb notebooks/report.py -o notebooks/report.ipynb`,
then execute with `uv run --with nbconvert --with nbclient jupyter nbconvert --to notebook
--execute --inplace notebooks/report.ipynb` from `notebooks/`, then drop the `execution`
cell metadata.
Alternatives: keep only the script (D49: readers must run it to see figures).
Why: asked by the user ("make a notebook from that report.py -> run it and push it to
main", 2026-12-16). A reader sees results and figures on GitHub without running anything.
The two files can drift; the script is authoritative.

## D57. No tracked .ipynb; `report.py` turns on inline figures itself (supersedes D56)
Choice: `notebooks/report.ipynb` is removed again; `notebooks/report.py` is the only
report. Its first code cell calls `report.show_figures_inline()`, which, inside a Jupyter
or VS Code kernel, switches matplotlib to the inline backend (retina PNGs), so every
returned figure shows under its cell. Outside a kernel it does nothing, so `make notebook`
(`uv run python notebooks/report.py`) still runs headless and writes no file. The
jupytext-commented magics of D56 are dropped: VS Code runs `# %%` cells as plain Python,
where those lines are comments, so its figures stayed `<Figure ...>` text.
Alternatives: keep the executed .ipynb (D56: 1.5 MB, can drift from the script).
Why: asked by the user ("you can remove that notebook but make the report.py in notebooks
run in a way that I can see all the plots there", 2026-12-17).

## D58. MIT license for the code, with a citation file
Choice: `LICENSE` is MIT and covers the code; `CITATION.cff` points to the report. The
dataset is not redistributed, so its own terms on CERN Open Data apply.
Alternatives: no license (nobody may reuse the code); Apache-2.0 (adds a patent grant that
this project does not need).
Why: agreed with the user (2026-12-20), with the README rewritten in the order of a paper.
