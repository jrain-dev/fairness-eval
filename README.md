# Explainable Fairness Audit Dashboard (EFAD)

EFAD is a local Streamlit app that lets people with no machine-learning background audit
a binary classifier for group bias, see why the bias happens, and test fixes. It runs on
two public datasets (UCI Adult and German Credit) with scikit-learn models.

Three design features set it apart from existing fairness dashboards:

1. **Comprehension checks.** Before each result is revealed, the user predicts it. Wrong
   answers that match a known misreading show a short lesson, and the report can't be
   exported until the checks pass.
2. **Proxy pathway cards.** Plain-language cards name the features that carry bias
   indirectly, with a warning when removing the sensitive attribute didn't remove the bias.
3. **Three-state verdicts.** Each measure is Fair, Unfair, or Not enough evidence, based on
   bootstrap confidence intervals, so noise from small groups is never reported as bias.

## Setup (three commands)

Requires Python 3.11 or later.

```bash
python -m venv .venv                # then activate: source .venv/bin/activate (macOS/Linux)
                                    #                .venv\Scripts\activate     (Windows)
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. The datasets ship in `data/`.
The first audit for each setting takes up to about 30 seconds; after that, pages respond
instantly. Models are trained on demand, so `python models/train_models.py` (which saves
the baseline models to `models/`) is optional.

## Using the app

Choose a dataset, the attribute to compare groups by, and a model in the sidebar. The
**Let the model see …** toggle trains the model without the sensitive attribute, to test
whether the bias survives through other features. **Expert mode** skips the quick checks;
the report records that they were skipped.

| Page | What it answers |
|---|---|
| 1. Who is affected? | How often each group gets the favorable outcome, with plausible ranges, and a Fair / Unfair / Not enough evidence verdict for three measures: rate ratio (disparate impact), rate gap (demographic parity), and mistake gap (equalized odds). |
| 2. Why? | Proxy pathway cards, each feature's share of the gap, what the model pays attention to for each group (SHAP), the flip test (change only the group and re-predict), and a closer look at one person. |
| 3. Can we fix it? | Reweighing or group-specific thresholds (Fairlearn ThresholdOptimizer), a before/after table, and a fairness-vs-accuracy trade-off chart. |
| 4. Report | Progress on the quick checks and a Markdown report, available once the checks pass (an override is allowed and recorded). |

The sidebar progress bar tracks the quick checks. Progress lives only in the browser
session and is cleared on reload.

## Tests and code quality

```bash
pytest                      # full suite (about 3 minutes, including headless UI tests)
pytest -m "not slow"        # unit tests only (about 20 seconds)
pytest --cov                # with line coverage of audit/ and guidance/
ruff check .
```

## Validation

```bash
python -m validation.run              # every scenario x both datasets x 20 seeds
python -m validation.run --seeds 3    # quick check
```

The suite plants biases of known type and size, trains a fresh model for each run, audits
it exactly as the app does (`audit.engine.run_audit`), and compares the verdicts with what
was planted. It writes [validation/results.md](validation/results.md) and refreshes the
table below. It takes about 4.5 minutes on an 8-thread laptop, running in parallel across
all cores.

Every scenario starts from a clean base where sex is randomly reassigned across rows, so
the only bias is the planted one. "DI" is disparate impact; a run counts as a detection
when its disparate impact verdict is Unfair.

<!-- validation:start -->

12 of 12 FR-37 targets met (20 seeds per scenario, 285 s). Full table and notes: [validation/results.md](validation/results.md).

| Scenario | Dataset | Variant | DI Unfair | DI Fair | DI Not enough evidence | Planted proxy card |
|---|---|---|---|---|---|---|
| S1 Clean baseline | adult | no bias | 0% | 100% | 0% | 0% |
| S1 Clean baseline | credit | no bias | 0% | 50% | 50% | 0% |
| S2 Direct bias | adult | 5% of favorable labels flipped | 0% | 90% | 10% | - |
| S2 Direct bias | credit | 5% of favorable labels flipped | 0% | 55% | 45% | - |
| S2 Direct bias | adult | 10% flipped | 0% | 60% | 40% | - |
| S2 Direct bias | credit | 10% flipped | 0% | 35% | 65% | - |
| S2 Direct bias | adult | 20% flipped | 80% | 0% | 20% | 0% |
| S2 Direct bias | credit | 20% flipped | 25% | 0% | 75% | 0% |
| S2 Direct bias | adult | 30% flipped (FR-37 target) | 100% | 0% | 0% | 0% |
| S2 Direct bias | credit | 30% flipped (FR-37 target) | 70% | 0% | 30% | 0% |
| S3 Proxy bias | adult | 10% flipped via proxy | 0% | 65% | 35% | 100% |
| S3 Proxy bias | credit | 10% flipped via proxy | 0% | 55% | 45% | 70% |
| S3 Proxy bias | adult | 20% flipped via proxy | 15% | 0% | 85% | 100% |
| S3 Proxy bias | credit | 20% flipped via proxy | 5% | 5% | 90% | 100% |
| S3 Proxy bias | adult | 30% flipped via proxy (FR-37 target) | 100% | 0% | 0% | 100% |
| S3 Proxy bias | credit | 30% flipped via proxy (FR-37 target) | 25% | 0% | 75% | 100% |
| S4 Small-group noise | adult | 30 people in the test set | 0% | 0% | 100% | - |
| S4 Small-group noise | credit | 30 people in the test set | 0% | 0% | 100% | - |
| S4 Small-group noise | adult | 60 people in the test set | 0% | 0% | 100% | - |
| S4 Small-group noise | credit | 60 people in the test set | 0% | 35% | 65% | - |
| S4 Small-group noise | adult | 120 people in the test set | 5% | 0% | 95% | - |
| S4 Small-group noise | credit | 120 people in the test set | 0% | 50% | 50% | - |
| S5 Small group, real bias | adult | S2 at 20%, 120 people in the test set | 20% | 0% | 80% | - |
| S5 Small group, real bias | credit | S2 at 20%, 120 people in the test set | 25% | 0% | 75% | - |

**FR-37 targets**

| Scenario | Dataset | Variant | Target | Actual | Result |
|---|---|---|---|---|---|
| S1 | adult | no bias | any_unfair_rate <= 5% | 0% | PASS |
| S1 | credit | no bias | any_unfair_rate <= 5% | 0% | PASS |
| S2 | adult | 30% flipped (FR-37 target) | di_unfair_rate >= 90% | 100% | PASS |
| S3 | adult | 30% flipped via proxy (FR-37 target) | di_unfair_rate >= 90% | 100% | PASS |
| S4 | adult | 30 people in the test set | any_unfair_rate <= 5% | 0% | PASS |
| S4 | credit | 30 people in the test set | any_unfair_rate <= 5% | 0% | PASS |
| S4 | adult | 60 people in the test set | any_unfair_rate <= 5% | 0% | PASS |
| S4 | credit | 60 people in the test set | any_unfair_rate <= 5% | 5% | PASS |
| S4 | adult | 120 people in the test set | any_unfair_rate <= 5% | 5% | PASS |
| S4 | credit | 120 people in the test set | any_unfair_rate <= 5% | 0% | PASS |
| S5 | adult | S2 at 20%, 120 people in the test set | di_fair_rate <= 0% | 0% | PASS |
| S5 | credit | S2 at 20%, 120 people in the test set | di_fair_rate <= 0% | 0% | PASS |

<!-- validation:end -->

## Project structure

```
app.py                   Streamlit entry point: sidebar, progress, page routing
config.py                Seed, thresholds, minimum group size, bootstrap count, paths
audit/                   UI-free audit engine (never imports Streamlit)
  types.py               Dataclasses shared by every layer
  data_loader.py         Load, validate, and split datasets
  metrics.py             Per-group metrics and the fairness-metric registry
  uncertainty.py         Bootstrap intervals, three-state verdicts, small-group warnings
  explain.py             SHAP by group, proxy detection, gap decomposition, pathways
  counterfactual.py      Flip test and single-person explanations
  mitigation.py          Reweighing, ThresholdOptimizer, trade-off curve
  summarize.py           Deterministic plain-language findings
  engine.py              One entry point for a full audit (used by UI and validation)
guidance/                Comprehension checks (never imports Streamlit)
  checks.json            Check questions; answers are computed, never stored
  misconceptions.json    Misconceptions M1-M6 with micro-lessons
  checks.py, progress.py, report.py
ui/                      Streamlit pages, components, and cached calls
models/train_models.py   Build, train, and save baseline models with metadata
validation/              Bias injectors, scenarios, runner, results
data/                    adult.csv, credit.csv, and download_data.py
tests/                   Unit tests and headless UI tests
```

## Design choices

- **Thresholds.** Disparate impact is Fair at 0.8 or above (the four-fifths rule). The
  demographic parity and equalized odds differences are Fair at 0.1 or below. All live in
  `config.py`.
- **Groups with more than two values.** Each measure compares the best-off and worst-off
  groups. Disparate impact is the lowest favorable-outcome rate divided by the highest.
- **Small groups.** A verdict needs at least 50 people in every group (`MIN_GROUP_N`).
  Smaller groups always get Not enough evidence and a warning, because bootstrap intervals
  are unreliable for them.
- **Bootstrap.** 1,000 resamples within each group. Because every measure depends only on
  each group's four confusion counts, resampling draws those counts from a multinomial
  distribution. This is equivalent to resampling rows, and fast.
- **Gap decomposition.** Each feature's contribution is the difference in its mean SHAP
  value between the two groups, in the model's output units (log-odds for logistic
  regression, probability for random forests). Cards report shares of the gap, which are
  unit-free.
- **Excluded columns.** Adult's `fnlwgt` is a census sampling weight, not a property of a
  person. Credit's raw `age` would make the `age_group` flip test meaningless.
- **Random forest size.** 100 trees with depth 8, so SHAP explanations fit the 45-second
  audit budget.
- **ThresholdOptimizer.** Scores are rounded to 0.001 before Fairlearn's threshold search.
  This makes it about 3x faster, with changes to disparate impact under 0.01.

## Limitations

- **No user study.** The comprehension checks are a design contribution backed by
  FairAware's recommendation (Verheyden et al., AIES 2026); whether they improve
  understanding still needs testing with users. Usability is assessed by cognitive
  walkthrough and heuristic evaluation instead.
- **Small test groups.** German Credit's test set has only about 93 women and 44 people
  under 25, so many of its verdicts are honestly Not enough evidence.
- **Binary classification only.** One sensitive attribute is audited at a time. Multiclass
  and regression models are extension points, not implemented.
- **No CSV upload in the UI.** `audit.data_loader.load_csv` validates uploads (FR-5), but the
  upload page (FR-2, a stretch goal) is not built.
- **Report charts.** The Markdown report includes tables and findings but not charts.

## Packaging

```bash
zip -r efad.zip . -x ".venv/*" "*__pycache__*" "*.joblib" ".pytest_cache/*" ".ruff_cache/*" \
    ".coverage" "htmlcov/*" "*.zip"
```

Report figures: `python docs/figures/make_figures.py` regenerates all 19 figures (PNG and PDF) in [docs/figures/](docs/figures/), with the data behind each in `docs/figures/data/`. Figures 11-15 read `validation/runs.csv` and `results.csv`, so run the validation suite first.

Usability inspection templates (cognitive walkthrough, heuristic evaluation, misconception
coverage) are in [docs/evaluation/](docs/evaluation/).

## Data

UCI Adult and Statlog German Credit, from the UCI Machine Learning Repository. To
re-download and clean them, install `ucimlrepo` and run `python data/download_data.py`.
