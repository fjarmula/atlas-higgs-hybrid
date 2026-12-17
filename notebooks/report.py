# %% [markdown]
# # ATLAS Higgs 2014: MLP, expert system and hybrid
#
# Report notebook for stage C7. It calls library functions only (`atlas_hybrid.report`)
# and reads the outputs of the `make` stages; it trains nothing.
# Run `make reproduce` (or at least `make data baseline expert hybrid tune final experiments
# figures`) first. Each section names the findings (`docs/FINDINGS.md`) and decisions
# (`docs/DECISIONS.md`) behind it. All metrics are unweighted.

# %%
import warnings

# optuna imports tqdm, which warns without ipywidgets; the report shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

# %%
# The filter above must run before these imports pull in optuna.
from atlas_hybrid import report  # noqa: E402
from atlas_hybrid.config import load_config  # noqa: E402

# Run the cells in Jupyter or VS Code ("Run All") to see the tables and figures inline.
report.show_figures_inline()
cfg = load_config()

# %% [markdown]
# ## Data
#
# 20,000 events from the challenge training partition, split 60 / 20 / 20, stratified, seed 42.
# Four inputs: tau and lepton transverse momenta, missing transverse energy, visible mass (GeV).

# %%
report.data_card(cfg)

# %%
report.eda_figures(cfg)["eda_feature_distributions"]

# %%
report.eda_figures(cfg)["eda_signal_fraction_map"]

# %% [markdown]
# ## Expert system
#
# Facts cut at training-split quantiles; rules R1 to R4 with their training support (F2).

# %%
report.rule_base(cfg)

# %% [markdown]
# ## Main results: the five-row table (test split)
#
# Recomputed from the per-event decisions and checked against `results/final/summary.json`;
# the cell raises if they differ. Thresholds 0.50, 0.20 and 0.80 are the brief's (F3, F4,
# bootstrap intervals in F21).

# %%
report.five_row_table(cfg).set_index("System")

# %% [markdown]
# Validation split, for context only (nothing on this page was selected on test).

# %%
report.five_row_table(cfg, "val").set_index("System")

# %% [markdown]
# ### Baseline MLP training curves (F1)

# %%
report.loss_figure(cfg)

# %% [markdown]
# ### Correct, incorrect and reviewed events per system (test, F3, F21)

# %%
report.outcome_figure(cfg)

# %% [markdown]
# ## Two worked cases
#
# Each case is the test event with the lowest EventId in its group. Case A is accepted because
# the expert agrees with the MLP on class 1; case B goes to review because they disagree.

# %%
report.worked_cases(cfg).set_index("Field")

# %% [markdown]
# ## Tuning summary
#
# 40 TPE trials and 40 random-search trials on validation macro-F1, same space and budget
# (D14, D29). TPE is selected; the gain over the baseline is inside seed noise (F4, F8, F19).

# %%
report.tuning_summary(cfg)

# %%
figs = report.study_figures(cfg)

# %%
figs["c6_tuning_best_so_far"]

# %% [markdown]
# ## Studies (validation unless stated, outside the main table)
#
# ### Hybrid against the MLP's own confidence at equal coverage (E1, F12)

# %%
figs["c6_band_sweep"]

# %% [markdown]
# ### Architecture grid: capacity does not matter on four inputs (E2, F13)

# %%
figs["c6_architecture_grid"]

# %% [markdown]
# ### Readable rules against the best-cell oracle (F10, F17)

# %%
figs["c6_expert_vs_oracle"]

# %% [markdown]
# ### Four inputs against thirty (E7, F11, F18)

# %%
figs["c6_features_4_vs_30"]

# %% [markdown]
# The same comparison on test in the layout of the five-row table (paper Table 6). Scored
# once at seed 42, outside the main table; the expert rows are unchanged because rules R1
# to R4 read only the visible mass and the tau pT. No tuned 30-feature model exists.

# %%
e7 = report.study_tables(cfg, "e7")
e7["Test (diagnostic)"].set_index("system")

# %%
e7["Test (diagnostic) (2)"].set_index("system")

# %% [markdown]
# ### Which extra columns carry the 30-feature gain (E8, F25, F26)
#
# The forward-selection panel picks on validation, so its curve is optimistic.

# %%
figs["c6c_feature_attribution"]

# %% [markdown]
# ### Calibration of the baseline MLP (E10, F28)
#
# The band 0.20 / 0.80 means what it says only if p is calibrated.

# %%
figs["c7_calibration"]

# %% [markdown]
# ### More data beyond the 20,000-event cap (E11, F29, diagnostic)

# %%
figs["c7_data_scaling"]

# %% [markdown]
# ### Class threshold sweep (E12, F30, D43)
#
# The main table keeps 0.50. The accuracy optimum is 0.51; the macro-F1 optimum, read on
# validation, is 0.46 and its gain is inside seed noise.

# %%
figs["c7_threshold_sweep"]

# %% [markdown]
# Seed means over the baseline MLP's 10 seeds on validation, at the four marked thresholds
# (`results/study/e12.md`). The prior-shift mark is the cut implied by the class weight (E5).

# %%
e12 = report.study_tables(cfg, "e12")
e12["Marked thresholds, seed means"]

# %% [markdown]
# Paired differences against t = 0.50, with 95% intervals.

# %%
e12["Paired deltas against t = 0.50"]
