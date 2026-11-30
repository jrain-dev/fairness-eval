"""Generate every report figure as PNG (for documents) and PDF (vector, for LaTeX).

Run from anywhere:
    python docs/figures/make_figures.py            # all figures
    python docs/figures/make_figures.py --only 03 11

Outputs go next to this script: <name>.png, <name>.pdf, and data/<name>.csv with the
numbers behind each figure (the table-view twin of every chart).

The validation figures (11-15) read validation/runs.csv and validation/results.csv,
written by `python -m validation.run`. Everything else is computed fresh with the same
audit engine the app uses, so the figures match what the dashboard shows.

Colors: categorical slots 1-3 of the validated reference palette (all-pairs
colorblind-safe), and the fixed status colors for verdicts. Verdicts always carry a
marker shape and a text label as well as a color.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import config  # noqa: E402
from audit.counterfactual import flip_rate  # noqa: E402
from audit.data_loader import load_dataset, split  # noqa: E402
from audit.engine import run_audit, train  # noqa: E402
from audit.explain import detect_proxies  # noqa: E402
from audit.metrics import fairness_metrics  # noqa: E402
from audit.mitigation import reweigh, threshold_optimize, tradeoff_curve  # noqa: E402
from audit.summarize import feature_label, group_label  # noqa: E402
from guidance.checks import load_checks, load_misconceptions  # noqa: E402
from validation.inject import make_clean, subsample_group  # noqa: E402

warnings.filterwarnings("ignore")
DATA_DIR = HERE / "data"

# --- style (reference palette, light mode) ---------------------------------------------
INK, INK2 = "#191919", "#666666"
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated all-pairs
VERDICT_COLOR = {"fair": "#0aac23", "insufficient": "#fbb315", "unfair": "#dc3c3d"}
VERDICT_MARKER = {"fair": "o", "insufficient": "D", "unfair": "X"}
VERDICT_WORD = {"fair": "Fair", "insufficient": "Not enough evidence", "unfair": "Unfair"}
VERDICT_INK = {"fair": "#ffffff", "insufficient": "#0b0b0b", "unfair": "#ffffff"}
METRIC_TITLE = {
    "disparate_impact": "Rate ratio (disparate impact)",
    "demographic_parity": "Rate gap (demographic parity)",
    "equalized_odds": "Mistake gap (equalized odds)",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK,
    "legend.frameon": False,
    "legend.labelcolor": INK2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
})


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def header(fig, title: str, subtitle: str = "") -> None:
    """Left-aligned figure title and secondary-ink subtitle."""
    fig.text(0.01, 1.0, title, ha="left", va="bottom", fontsize=13, fontweight="bold",
             color=INK, transform=fig.transFigure)
    if subtitle:
        fig.text(0.01, 0.995, subtitle, ha="left", va="top", fontsize=9.5, color=INK2,
                 transform=fig.transFigure, wrap=True)


def grid(ax, axis: str = "x") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str, data: pd.DataFrame) -> None:
    """Write PNG + PDF and the figure's data table."""
    DATA_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    data.to_csv(DATA_DIR / f"{name}.csv", index=False)
    print(f"  wrote {name}")


def legend_below(fig, handles=None, ncol: int = 3, y: float = -0.02) -> None:
    """Figure-level legend under the plot area, so it never covers data."""
    if handles is None:
        handles = [h for ax in fig.axes for h in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def limit_handle(label: str):
    return plt.Line2D([], [], color=INK, linestyle="--", linewidth=1, label=label)


def verdict_handles():
    return [plt.Line2D([], [], marker=VERDICT_MARKER[v], linestyle="", markersize=8,
                       markerfacecolor=VERDICT_COLOR[v], markeredgecolor="white",
                       label=VERDICT_WORD[v]) for v in ("fair", "insufficient", "unfair")]


def verdict_legend(ax, loc="lower right", **kw) -> None:
    handles = [plt.Line2D([], [], marker=VERDICT_MARKER[v], linestyle="", markersize=8,
                          markerfacecolor=VERDICT_COLOR[v], markeredgecolor="white",
                          label=VERDICT_WORD[v]) for v in ("fair", "insufficient", "unfair")]
    ax.legend(handles=handles, loc=loc, **kw)


# --- cached audit inputs ---------------------------------------------------------------

@cache
def data(dataset: str):
    return load_dataset(dataset)


@cache
def get_split(dataset: str, sensitive: str):
    df, spec = data(dataset)
    return split(df, spec, sensitive=sensitive)


@cache
def get_model(dataset: str, sensitive: str, model: str = "logreg", in_model: bool = True):
    _, spec = data(dataset)
    return train(spec, get_split(dataset, sensitive), model, in_model)


@cache
def get_audit(dataset: str, sensitive: str, model: str = "logreg", in_model: bool = True,
              explain: bool = False):
    _, spec = data(dataset)
    return run_audit(spec, get_split(dataset, sensitive), get_model(dataset, sensitive, model,
                     in_model), explain=explain, counterfactual=False)


MODEL_NAME = {"logreg": "logistic regression", "rf": "random forest"}
CONFIGS = [  # (dataset, sensitive, model, sensitive in model)
    ("adult", "sex", "logreg", True),
    ("adult", "sex", "rf", True),
    ("adult", "sex", "logreg", False),
    ("adult", "race", "logreg", True),
    ("credit", "sex", "logreg", True),
    ("credit", "age_group", "logreg", True),
]


def config_label(ds, sens, model, in_model) -> str:
    name = {"adult": "Adult", "credit": "Credit"}[ds]
    attr = feature_label(data(ds)[1], sens)
    removed = f", {attr} removed" if not in_model else ""
    return f"{name} · by {attr} · {MODEL_NAME[model]}{removed}"


# --- figures ---------------------------------------------------------------------------

def fig01_rates_data_vs_model():
    """True label rate vs predicted favorable rate, per sex (Adult)."""
    _, spec = data("adult")
    sp = get_split("adult", "sex")
    b = get_audit("adult", "sex")
    rows = []
    for g in b.audit.per_group:
        actual = sp.y_test[sp.s_test == g.group].mean()
        rows.append({"group": cap(group_label(spec, g.group)), "n": g.n,
                     "rate_in_data": actual, "rate_predicted": g.values["selection_rate"],
                     "predicted_ci_low": g.values["selection_rate_ci_low"],
                     "predicted_ci_high": g.values["selection_rate_ci_high"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(df))
    w = 0.36
    ax.bar(x - w / 2, df["rate_in_data"], w, color=SERIES[0], edgecolor="white", linewidth=2,
           label="Share with income over $50K (true labels)")
    yerr = [df["rate_predicted"] - df["predicted_ci_low"],
            df["predicted_ci_high"] - df["rate_predicted"]]
    ax.bar(x + w / 2, df["rate_predicted"], w, color=SERIES[1], edgecolor="white", linewidth=2,
           yerr=yerr, error_kw={"ecolor": INK2, "capsize": 3, "elinewidth": 1},
           label="Share the model predicts over $50K (95% range)")
    for xi, (a, p) in enumerate(zip(df["rate_in_data"], df["rate_predicted"], strict=True)):
        ax.text(xi - w / 2, a + 0.008, f"{a:.0%}", ha="center", va="bottom", color=INK)
        ax.text(xi + w / 2, p + 0.02, f"{p:.0%}", ha="center", va="bottom", color=INK)
    ax.set_xticks(x, df["group"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(df["rate_in_data"].max(), df["predicted_ci_high"].max()) * 1.3)
    grid(ax, "y")
    legend_below(fig, ncol=1)
    data_ratio = df["rate_in_data"].min() / df["rate_in_data"].max()
    pred_ratio = df["rate_predicted"].min() / df["rate_predicted"].max()
    header(fig, "The model reproduces the gap in the data, and the ratio gets worse",
           f"UCI Adult test set, logistic regression with sex as an input. Women-to-men rate "
           f"ratio: {data_ratio:.2f} in the data, {pred_ratio:.2f} in the predictions.")
    save(fig, "01_rates_data_vs_model", df)


def fig02_rates_by_race():
    """Predicted favorable rate per race group, with intervals and group sizes."""
    _, spec = data("adult")
    b = get_audit("adult", "race")
    df = pd.DataFrame([{"group": g.group, "label": cap(group_label(spec, g.group)), "n": g.n,
                        "rate": g.values["selection_rate"],
                        "ci_low": g.values["selection_rate_ci_low"],
                        "ci_high": g.values["selection_rate_ci_high"]}
                       for g in b.audit.per_group]).sort_values("rate")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(df))
    ax.barh(y, df["rate"], 0.6, color=SERIES[0], edgecolor="white", linewidth=2,
            xerr=[df["rate"] - df["ci_low"], df["ci_high"] - df["rate"]],
            error_kw={"ecolor": INK2, "capsize": 3, "elinewidth": 1})
    four_fifths = 0.8 * df["rate"].max()
    ax.axvline(four_fifths, color=INK2, linestyle="--", linewidth=1)
    ax.text(four_fifths, len(df) - 0.45, " four-fifths line", color=INK2, va="bottom", fontsize=9)
    for yi, r in zip(y, df.itertuples(), strict=True):
        ax.text(r.ci_high + 0.006, yi, f"{r.rate:.0%}  (n = {r.n:,})", va="center", color=INK)
    ax.set_yticks(y, df["label"])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlim(0, df["ci_high"].max() * 1.45)
    ax.set_xlabel("Share predicted to earn over $50K")
    grid(ax, "x")
    header(fig, "Smaller groups get wider plausible ranges",
           "UCI Adult test set by race, logistic regression. Bars: predicted rate; "
           "lines: 95% bootstrap range.")
    save(fig, "02_rates_by_race", df.drop(columns="group"))


def fig03_verdicts_forest():
    """Every metric's value and 95% interval against its threshold, for six configurations."""
    rows = []
    for cfg in CONFIGS:
        b = get_audit(*cfg)
        for m in b.audit.metrics:
            rows.append({"configuration": config_label(*cfg), "metric": m.key, "value": m.value,
                         "ci_low": m.ci_low, "ci_high": m.ci_high, "threshold": m.threshold,
                         "verdict": m.verdict, "smallest_group": m.min_group_n})
    df = pd.DataFrame(rows)
    labels = [config_label(*c) for c in CONFIGS]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, key in zip(axes, METRIC_TITLE, strict=True):
        sub = df[df["metric"] == key].set_index("configuration").loc[labels]
        y = np.arange(len(sub))[::-1]
        for yi, r in zip(y, sub.itertuples(), strict=True):
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=INK2, linewidth=2,
                    solid_capstyle="round")
            ax.plot(r.value, yi, marker=VERDICT_MARKER[r.verdict], markersize=9,
                    markerfacecolor=VERDICT_COLOR[r.verdict], markeredgecolor="white",
                    markeredgewidth=1.5, linestyle="")
        thr = sub["threshold"].iloc[0]
        ax.axvline(thr, color=INK, linestyle="--", linewidth=1)
        ax.set_title(f"{METRIC_TITLE[key]}\nlimit {thr:g}", pad=8)
        ax.set_yticks(y, sub.index)
        grid(ax, "x")
        if key == "disparate_impact":
            ax.set_xlim(0, 1.05)
            ax.set_xlabel("Ratio (higher is fairer)")
        else:
            ax.set_xlim(0, max(0.5, sub["ci_high"].max() * 1.1))
            ax.set_xlabel("Difference (lower is fairer)")
    fig.tight_layout()
    legend_below(fig, verdict_handles() + [limit_handle("Limit")], ncol=4)
    header(fig, "Three-state verdicts across audit settings",
           "Dot: measured value. Line: 95% bootstrap range. The verdict is Fair or Unfair only "
           "when the whole range is on one side of the limit, and needs at least 50 people "
           "per group.")
    save(fig, "03_verdicts_forest", df)


def fig04_verdict_logic():
    """Schematic of how an interval's position sets the verdict."""
    cases = [
        ("Whole range above the limit", 0.90, 0.85, 0.95, "fair"),
        ("Range crosses the limit", 0.79, 0.70, 0.88, "insufficient"),
        ("Whole range below the limit", 0.62, 0.55, 0.70, "unfair"),
        ("Small group: very wide range", 0.70, 0.35, 1.00, "insufficient"),
        ("Fewer than 50 people in a group", 0.50, 0.42, 0.58, "insufficient"),
    ]
    df = pd.DataFrame(cases, columns=["case", "value", "ci_low", "ci_high", "verdict"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.axvspan(0.8, 1.05, color=VERDICT_COLOR["fair"], alpha=0.06, linewidth=0)
    ax.axvline(0.8, color=INK, linestyle="--", linewidth=1)
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples(), strict=True):
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=INK2, linewidth=2, solid_capstyle="round")
        ax.plot(r.value, yi, marker=VERDICT_MARKER[r.verdict], markersize=10,
                markerfacecolor=VERDICT_COLOR[r.verdict], markeredgecolor="white", linestyle="")
        ax.text(1.08, yi, VERDICT_WORD[r.verdict], va="center", color=INK, fontweight="bold")
    ax.set_yticks(y, df["case"])
    ax.set_xlim(0.3, 1.05)
    ax.set_xlabel("Rate ratio (disparate impact) with its 95% range; dashed line: "
                  "four-fifths limit 0.8; shaded: fair side")
    grid(ax, "x")
    header(fig, "How a verdict is decided",
           "Illustrative intervals, not data.")
    save(fig, "04_verdict_logic", df)


def fig05_shap_by_group():
    """Mean |SHAP| per feature, women vs men (Adult, sex as an input)."""
    _, spec = data("adult")
    b = get_audit("adult", "sex", explain=True)
    table = b.explanation.shap_by_group.head(10)
    groups = list(table.columns)
    df = table.reset_index().rename(columns={"index": "feature"})
    df["feature"] = [cap(feature_label(spec, f)) for f in table.index]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = np.arange(len(df))[::-1]
    h = 0.38
    for i, g in enumerate(groups):
        ax.barh(y + (0.5 - i) * h, df[g], h, color=SERIES[i], edgecolor="white", linewidth=2,
                label=cap(group_label(spec, g)))
    ax.set_yticks(y, df["feature"])
    ax.set_xlabel("Average influence on the decision (mean |SHAP|, log-odds)")
    grid(ax, "x")
    ax.legend(loc="lower right")
    header(fig, "What the model pays attention to for each group",
           "UCI Adult, logistic regression with sex as an input; top 10 features, SHAP on a "
           "1,000-person sample.")
    save(fig, "05_shap_by_group", df)


def fig06_gap_decomposition():
    """Each feature's share of the gap, with proxy pathways emphasised (sex removed)."""
    _, spec = data("adult")
    b = get_audit("adult", "sex", in_model=False, explain=True)
    e = b.explanation
    pathways = {p.feature for p in e.pathways}
    items = list(e.gap_contrib.items())[:8]
    df = pd.DataFrame([{"feature": cap(feature_label(spec, f)),
                        "share_of_gap": v / e.total_gap, "proxy_pathway": f in pathways}
                       for f, v in items])
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(df))[::-1]
    colors = [SERIES[0] if p else MUTED for p in df["proxy_pathway"]]
    ax.barh(y, df["share_of_gap"], 0.62, color=colors, edgecolor="white", linewidth=2)
    for yi, s in zip(y, df["share_of_gap"], strict=True):
        ax.text(s + 0.01 if s >= 0 else 0.01, yi, f"{s:.0%}", va="center", color=INK)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, df["feature"])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of the gap between men and women")
    grid(ax, "x")
    ax.legend(handles=[
        matplotlib.patches.Patch(color=SERIES[0],
                                 label="Proxy pathway (linked to sex, top driver)"),
        matplotlib.patches.Patch(color=MUTED, label="Other feature"),
    ], loc="lower right")
    header(fig, "Removing sex did not remove the bias",
           "UCI Adult, logistic regression trained without sex. Group-mean SHAP difference per "
           "feature, as a share of the total gap.")
    save(fig, "06_gap_decomposition", df)


def fig07_proxy_association():
    """Cramér's V of every feature with sex (Adult)."""
    df_raw, spec = data("adult")
    sp = get_split("adult", "sex")
    scores = detect_proxies(sp.X_test, sp.s_test, top_k=None, exclude=["sex"])
    df = pd.DataFrame([{"feature": cap(feature_label(spec, f)), "cramers_v": v,
                        "proxy": v >= config.PROXY_MIN_ASSOC} for f, v in scores])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df["cramers_v"], 0.62, color=[SERIES[0] if p else MUTED for p in df["proxy"]],
            edgecolor="white", linewidth=2)
    ax.axvline(config.PROXY_MIN_ASSOC, color=INK, linestyle="--", linewidth=1)
    ax.text(config.PROXY_MIN_ASSOC, len(df) - 0.4, " proxy threshold 0.3", color=INK2,
            fontsize=9, va="bottom")
    for yi, v in zip(y, df["cramers_v"], strict=True):
        ax.text(v + 0.008, yi, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, df["feature"])
    ax.set_xlim(0, max(0.75, df["cramers_v"].max() * 1.15))
    ax.set_xlabel("Association with sex (Cramér's V, 0 to 1)")
    grid(ax, "x")
    header(fig, "Which features stand in for sex",
           "UCI Adult test set. Numeric features are binned into quintiles before measuring "
           "association.")
    save(fig, "07_proxy_association", df)


def fig08_flip_rates():
    """Counterfactual flip rate with and without sex as an input."""
    sp = get_split("adult", "sex")
    rows = []
    for model in ("logreg", "rf"):
        for in_model in (True, False):
            cf = flip_rate(get_model("adult", "sex", model, in_model), sp.X_test, "sex")
            rows.append({"model": cap(MODEL_NAME[model]),
                         "sex_in_model": "Sex is an input" if in_model else "Sex removed",
                         "flip_rate": cf.flip_rate,
                         **{f"flip_{k}": v for k, v in cf.flips_by_direction.items()}})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    labels = [f"{r.model}\n{r.sex_in_model}" for r in df.itertuples()]
    x = np.arange(len(df))
    ax.bar(x, df["flip_rate"], 0.55, color=SERIES[0], edgecolor="white", linewidth=2)
    for xi, v in zip(x, df["flip_rate"], strict=True):
        ax.text(xi, v + 0.002, f"{v:.1%}", ha="center", va="bottom", color=INK)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(0.02, df["flip_rate"].max() * 1.35))
    ax.set_ylabel("People whose decision changes")
    grid(ax, "y")
    header(fig, "The flip test: change only sex and ask again",
           "UCI Adult test set. A model that never sees sex cannot react to it (0%), but it can "
           "still be biased through proxies (figure 06).")
    save(fig, "08_flip_rates", df)


def fig09_mitigation():
    """Before/after for reweighing and ThresholdOptimizer (Adult, sex)."""
    _, spec = data("adult")
    sp = get_split("adult", "sex")
    model = get_model("adult", "sex")
    rw = reweigh(spec, sp, "logreg")
    to = threshold_optimize(model, sp)
    rows = [("Original model", rw.before, rw.performance_before),
            ("Reweighing", rw.after, rw.performance_after),
            ("Group thresholds", to.after, to.performance_after)]
    df = pd.DataFrame([{"setting": name,
                        "disparate_impact": a.metric("disparate_impact").value,
                        "di_verdict": a.metric("disparate_impact").verdict,
                        "equalized_odds": a.metric("equalized_odds").value,
                        "eo_verdict": a.metric("equalized_odds").verdict,
                        "accuracy": perf["accuracy"]} for name, a, perf in rows])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    y = np.arange(len(df))[::-1]
    panels = [("disparate_impact", "di_verdict", "Rate ratio (higher is fairer)", 0.8, (0, 1.15)),
              ("equalized_odds", "eo_verdict", "Mistake gap (lower is fairer)", 0.1, (0, 0.42)),
              ("accuracy", None, "Accuracy", None, (0.78, 0.86))]
    for ax, (col, vcol, title, thr, lim) in zip(axes, panels, strict=True):
        if col == "accuracy":  # dots, not bars: a bar on a zoomed axis would mislead
            ax.plot(df[col], y, "o", color=SERIES[0], markersize=9, markeredgecolor="white")
        else:
            ax.barh(y, df[col], 0.55, color=SERIES[0], edgecolor="white", linewidth=2)
        for yi, r in zip(y, df.itertuples(), strict=True):
            val = getattr(r, col)
            text = f"{val:.1%}" if col == "accuracy" else f"{val:.2f}"
            if vcol:
                text += f"  {VERDICT_WORD[getattr(r, vcol)]}"
            ax.annotate(text, (val, yi), xytext=(9, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
        if thr is not None:
            ax.axvline(thr, color=INK, linestyle="--", linewidth=1)
        ax.set_xlim(*lim)
        ax.set_title(title, pad=8)
        ax.set_yticks(y, df["setting"])
        grid(ax, "x")
    axes[2].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    header(fig, "Fixing one measure can cost accuracy and worsen another",
           "UCI Adult by sex, logistic regression. Group thresholds equalize rates "
           "(ThresholdOptimizer, demographic parity); dashed lines are the limits.")
    fig.tight_layout()
    save(fig, "09_mitigation_before_after", df)


def fig10_tradeoff():
    """Accuracy vs rate ratio across ThresholdOptimizer tolerances."""
    sp = get_split("adult", "sex")
    curve = tradeoff_curve(get_model("adult", "sex"), sp)
    tol = curve[curve["tolerance"].notna()].sort_values("tolerance")
    orig = curve[curve["tolerance"].isna()].iloc[0]
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.plot(tol["disparate_impact"], tol["accuracy"], color=SERIES[0], linewidth=2, marker="o",
            markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            label="ThresholdOptimizer at each tolerance")
    ax.plot(orig["disparate_impact"], orig["accuracy"], "D", color=SERIES[1], markersize=9,
            markeredgecolor="white", label="Original model")
    ax.axvline(0.8, color=INK, linestyle="--", linewidth=1)
    for r in tol.itertuples():
        if r.tolerance in (0.0, 0.05, 0.1):
            ax.annotate(f"tolerance {r.tolerance:g}", (r.disparate_impact, r.accuracy),
                        textcoords="offset points", xytext=(-10, -16), ha="right", color=INK,
                        fontsize=9)
    legend_below(fig, ncol=1)
    ax.set_xlim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    ax.set_xlabel("Rate ratio (disparate impact, higher is fairer)")
    ax.set_ylabel("Accuracy")
    grid(ax, "both")
    header(fig, "The fairness-accuracy trade-off",
           "UCI Adult by sex. Tolerance is how far the groups' rates may still differ; 0 forces "
           "equal rates. Dashed line: four-fifths limit.")
    save(fig, "10_tradeoff_curve", curve)


# --- validation figures ----------------------------------------------------------------

def _validation_tables():
    runs_path = config.VALIDATION_DIR / "runs.csv"
    summary_path = config.VALIDATION_DIR / "results.csv"
    if not runs_path.exists() or not summary_path.exists():
        raise FileNotFoundError("Run `python -m validation.run` first to create "
                                "validation/runs.csv and results.csv.")
    return pd.read_csv(runs_path), pd.read_csv(summary_path)


def fig11_detection_vs_strength():
    runs, _ = _validation_tables()
    sub = runs[runs["id"].isin(["S2", "S3"])].copy()
    df = (sub.assign(detected=sub["di_verdict"] == "unfair")
          .groupby(["dataset", "id", "strength"], as_index=False)
          .agg(detection_rate=("detected", "mean"), runs=("detected", "size"),
               mean_di=("di", "mean")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    names = {"S2": "Direct bias (S2)", "S3": "Proxy bias (S3)"}
    for ax, ds in zip(axes, ["adult", "credit"], strict=True):
        for i, sid in enumerate(["S2", "S3"]):
            d = df[(df["dataset"] == ds) & (df["id"] == sid)].sort_values("strength")
            ax.plot(d["strength"], d["detection_rate"], color=SERIES[i], linewidth=2, marker="o",
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=names[sid])
        ax.axhline(0.9, color=INK, linestyle="--", linewidth=1)
        ax.text(0.355, 0.87, "FR-37 target 90%", color=INK2, fontsize=9, ha="right", va="top")
        ax.set_title({"adult": "UCI Adult (4,400 women in test)",
                      "credit": "German Credit (93 women in test)"}[ds], pad=8)
        ax.set_xticks([0.05, 0.1, 0.2, 0.3], ["5%", "10%", "20%", "30%"])
        ax.set_xlim(0.03, 0.36)
        ax.set_xlabel("Share of the group's favorable labels flipped")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_ylim(-0.03, 1.08)
        grid(ax, "y")
    axes[0].set_ylabel("Runs with an Unfair verdict")
    fig.tight_layout()
    legend_below(fig, [*axes[0].get_lines()[:2]], ncol=2)
    header(fig, "Detection rises with the size of the planted bias",
           "20 seeds per point. Detection = disparate impact verdict is Unfair. On Credit's small "
           "test groups the honest answer is usually Not enough evidence.")
    save(fig, "11_detection_vs_strength", df)


def _scenario_label(r) -> str:
    return f"{r['id']}  {r['variant']}"


def fig12_verdict_mix():
    _, summary = _validation_tables()
    order = summary[summary["dataset"] == "adult"].apply(_scenario_label, axis=1).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    cols = [("di_fair_rate", "fair"), ("di_insufficient_rate", "insufficient"),
            ("di_unfair_rate", "unfair")]
    for ax, ds in zip(axes, ["adult", "credit"], strict=True):
        d = summary[summary["dataset"] == ds].copy()
        d["label"] = d.apply(_scenario_label, axis=1)
        d = d.set_index("label").loc[order]
        y = np.arange(len(d))[::-1]
        left = np.zeros(len(d))
        for col, v in cols:
            vals = d[col].to_numpy()
            ax.barh(y, vals, 0.7, left=left, color=VERDICT_COLOR[v], edgecolor="white",
                    linewidth=2, label=VERDICT_WORD[v])
            for yi, lft, val in zip(y, left, vals, strict=True):
                if val >= 0.12:
                    ax.text(lft + val / 2, yi, f"{val:.0%}", ha="center", va="center",
                            color=VERDICT_INK[v], fontsize=8.5)
            left += vals
        ax.set_yticks(y, d.index)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title({"adult": "UCI Adult", "credit": "German Credit"}[ds], pad=8)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    header(fig, "Verdict mix for every validation scenario",
           "Share of 20 seeded runs by disparate impact verdict. Clean data (S1) and small "
           "groups (S4) are never called Unfair; real bias in a small group (S5) is never "
           "called Fair.")
    fig.tight_layout()
    out = summary[["id", "variant", "dataset", "runs", "di_fair_rate", "di_insufficient_rate",
                   "di_unfair_rate", "any_unfair_rate"]]
    save(fig, "12_validation_verdict_mix", out)


def fig13_di_per_run():
    runs, _ = _validation_tables()
    d = runs[runs["dataset"] == "adult"].copy()
    d["label"] = d.apply(_scenario_label, axis=1)
    order = list(dict.fromkeys(d.sort_values("scenario")["label"]))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for yi, label in zip(np.arange(len(order))[::-1], order, strict=True):
        pts = d[d["label"] == label]
        jitter = rng.uniform(-0.22, 0.22, len(pts))
        for v in ("fair", "insufficient", "unfair"):
            m = (pts["di_verdict"] == v).to_numpy()
            if m.any():
                ax.plot(pts["di"].to_numpy()[m], yi + jitter[m], linestyle="",
                        marker=VERDICT_MARKER[v], markersize=8, markerfacecolor=VERDICT_COLOR[v],
                        markeredgecolor="white", markeredgewidth=1.2, alpha=0.95)
    ax.axvline(0.8, color=INK, linestyle="--", linewidth=1)
    ax.text(0.8, len(order) - 0.45, " four-fifths limit", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(np.arange(len(order))[::-1], order)
    ax.set_xlabel("Measured rate ratio (disparate impact) in each run")
    ax.set_xlim(0, 1.05)
    grid(ax, "x")
    verdict_legend(ax, loc="lower left")
    header(fig, "Every validation run on UCI Adult",
           "One marker per seeded run (20 per scenario). At 20% strength the planted bias sits "
           "near the limit, so many runs are Not enough evidence.")
    save(fig, "13_validation_di_per_run",
         d[["id", "variant", "seed", "group_n", "di", "di_verdict"]])


def _ci_width(test_n: int, seed: int) -> dict:
    warnings.filterwarnings("ignore")
    df, spec = load_dataset("adult")
    clean = make_clean(df, spec, seed, "sex")
    if test_n < 4400:
        total = round(test_n / config.TEST_SIZE)
        clean = subsample_group(clean, spec, "Female", total, seed, "sex")
    sp = split(clean, spec, seed=seed, sensitive="sex")
    model = train(spec, sp, "logreg", True, seed=seed)
    audit = fairness_metrics(sp.y_test, model.predict(sp.X_test), sp.s_test, seed=seed)
    di = audit.metric("disparate_impact")
    return {"target_n": test_n, "seed": seed, "group_n": audit.group("Female").n,
            "ci_width": di.ci_high - di.ci_low, "verdict": di.verdict}


def fig14_ci_width_vs_n():
    sizes = [30, 60, 120, 250, 500, 1000, 2000, 4400]
    rows = Parallel(n_jobs=-1)(delayed(_ci_width)(n, s) for n in sizes for s in range(42, 47))
    runs = pd.DataFrame(rows)
    df = runs.groupby("target_n", as_index=False).agg(
        group_n=("group_n", "median"), ci_width=("ci_width", "mean"),
        ci_width_min=("ci_width", "min"), ci_width_max=("ci_width", "max"))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.fill_between(df["group_n"], df["ci_width_min"], df["ci_width_max"], color=SERIES[0],
                    alpha=0.15, linewidth=0, label="Range over 5 seeds")
    ax.plot(df["group_n"], df["ci_width"], color=SERIES[0], linewidth=2, marker="o",
            markersize=8, markeredgecolor="white", markeredgewidth=1.5, label="Mean width")
    ax.axvline(config.MIN_GROUP_N, color=INK, linestyle="--", linewidth=1)
    ax.text(config.MIN_GROUP_N, df["ci_width_max"].max(), " 50 people: minimum for a verdict",
            color=INK2, fontsize=9, va="top")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Women in the test set (log scale)")
    ax.set_ylabel("Width of the 95% range")
    grid(ax, "both")
    ax.legend(loc="upper right")
    header(fig, "Uncertainty shrinks as the group grows",
           "UCI Adult clean base (no bias), women subsampled; width of the disparate impact "
           "95% bootstrap range.")
    save(fig, "14_ci_width_vs_group_size", runs)


def fig15_s6_recovery():
    runs, _ = _validation_tables()
    d = runs[runs["di_after"].notna()]
    df = d.groupby(["dataset", "id", "variant"], as_index=False).agg(
        di_before=("di", "mean"), di_after=("di_after", "mean"),
        accuracy_change=("acc_after", "mean"))
    acc_before = d.groupby(["dataset", "id", "variant"])["acc_before"].mean().to_numpy()
    df["accuracy_change"] = df["accuracy_change"] - acc_before
    df["label"] = [f"{'Adult' if r.dataset == 'adult' else 'Credit'} · "
                   f"{'direct' if r.id == 'S2' else 'proxy'} bias 30%" for r in df.itertuples()]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples(), strict=True):
        ax.plot([r.di_before, r.di_after], [yi, yi], color=AXIS, linewidth=2, zorder=1)
        ax.text(r.di_after + 0.02, yi, f"accuracy {r.accuracy_change * 100:+.1f} pts",
                va="center", color=INK2, fontsize=9)
    ax.plot(df["di_before"], y, "o", color=SERIES[1], markersize=9, markeredgecolor="white",
            label="Before (planted bias)", zorder=2)
    ax.plot(df["di_after"], y, "o", color=SERIES[0], markersize=9, markeredgecolor="white",
            label="After ThresholdOptimizer", zorder=2)
    ax.axvline(0.8, color=INK, linestyle="--", linewidth=1)
    ax.set_yticks(y, df["label"])
    ax.set_xlim(0.4, 1.3)
    ax.set_xlabel("Mean rate ratio (disparate impact) over 20 runs")
    grid(ax, "x")
    legend_below(fig, ncol=2)
    header(fig, "S6: mitigation recovers the planted bias",
           "Same models as the 30% S2/S3 runs; dashed line is the four-fifths limit.")
    save(fig, "15_s6_mitigation_recovery", df)


# --- context and design figures --------------------------------------------------------

def fig16_group_sizes():
    rows = []
    for ds, sens in [("adult", "sex"), ("adult", "race"), ("credit", "sex"),
                     ("credit", "age_group")]:
        _, spec = data(ds)
        counts = get_split(ds, sens).s_test.value_counts()
        for g, n in counts.items():
            rows.append({"dataset": {"adult": "Adult", "credit": "Credit"}[ds],
                         "attribute": feature_label(spec, sens),
                         "group": cap(group_label(spec, g)), "test_n": int(n)})
    df = pd.DataFrame(rows)
    df["label"] = df["dataset"] + " · " + df["group"]
    df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5))
    y = np.arange(len(df))
    small = df["test_n"] < config.MIN_GROUP_N
    ax.barh(y, df["test_n"], 0.65, color=[SERIES[1] if s else SERIES[0] for s in small],
            edgecolor="white", linewidth=2)
    for yi, n in zip(y, df["test_n"], strict=True):
        ax.text(max(n * 1.08, config.MIN_GROUP_N * 1.12), yi, f"{n:,}", va="center", color=INK,
                fontsize=9)
    ax.axvline(config.MIN_GROUP_N, color=INK, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y, df["label"])
    ax.set_xlabel("People in the test set (log scale)")
    ax.set_xlim(10, df["test_n"].max() * 3)
    ax.set_xticks([10, 50, 100, 1000, 10000], ["10", "50", "100", "1,000", "10,000"])
    ax.minorticks_off()
    grid(ax, "x")
    ax.legend(handles=[
        matplotlib.patches.Patch(color=SERIES[0], label="50 or more: verdict possible"),
        matplotlib.patches.Patch(color=SERIES[1], label="Under 50: always Not enough evidence"),
    ], loc="lower right")
    header(fig, "Test-set group sizes", "70/30 split stratified on target and attribute.")
    save(fig, "16_group_sizes", df.drop(columns="label"))


def fig17_model_performance():
    rows = []
    for ds in ("adult", "credit"):
        for model in ("logreg", "rf"):
            path = config.MODELS_DIR / f"{ds}_{model}.json"
            if not path.exists():
                from models.train_models import train_and_save
                train_and_save(ds, model)
            m = json.loads(path.read_text())["metrics"]
            rows.append({"dataset": {"adult": "UCI Adult", "credit": "German Credit"}[ds],
                         "model": cap(MODEL_NAME[model]), "accuracy": m["accuracy"],
                         "balanced_accuracy": m["balanced_accuracy"], "roc_auc": m["roc_auc"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(len(df))
    w = 0.26
    measures = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
                ("roc_auc", "ROC AUC")]
    for i, (col, name) in enumerate(measures):
        ax.bar(x + (i - 1) * w, df[col], w, color=SERIES[i], edgecolor="white", linewidth=2,
               label=name)
        for xi, v in zip(x, df[col], strict=True):
            ax.text(xi + (i - 1) * w, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                    color=INK, fontsize=8)
    ax.set_xticks(x, [f"{r.dataset}\n{r.model}" for r in df.itertuples()])
    ax.set_ylim(0, 1.12)
    grid(ax, "y")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    header(fig, "Baseline model performance",
           "Held-out 30% test set, seed 42. All three measures share one 0-1 scale.")
    save(fig, "17_model_performance", df)


def fig18_check_map():
    checks = load_checks()
    lessons = load_misconceptions()
    mids = sorted(lessons)
    df = pd.DataFrame([{"check": c.check_id.replace("check_", ""), "misconception": mid,
                        "options_signalling": sum(v == mid for v in c.misconception_map.values())}
                       for c in checks for mid in mids])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    names = [c.check_id.replace("check_", "") for c in checks]
    plain = {
        "disparate_impact": "Which group gets it less often?",
        "disparate_impact_meaning": "What does the rate ratio mean?",
        "demographic_parity": "Which verdict for the rate gap?",
        "equalized_odds": "Who is wrongly turned down more?",
        "all_metrics": "Do the measures agree?",
        "pathway": "Can bias flow through a proxy?",
        "counterfactual": "Would changing the group change decisions?",
        "mitigation": "What did the fix cost?",
    }
    for yi, name in enumerate(names[::-1]):
        for xi, mid in enumerate(mids):
            match = (df["check"] == name) & (df["misconception"] == mid)
            k = df.loc[match, "options_signalling"].iloc[0]
            if k:
                ax.plot(xi, yi, "o", color=SERIES[0], markersize=10 + 4 * (k - 1),
                        markeredgecolor="white")
                if k > 1:
                    ax.text(xi + 0.18, yi, f"×{k}", va="center", color=INK, fontsize=9)
            else:
                ax.plot(xi, yi, ".", color=GRID, markersize=6)
    ax.set_xticks(range(len(mids)), mids)
    ax.set_yticks(range(len(names)), [plain.get(n, n) for n in names[::-1]])
    ax.set_xlim(-0.6, len(mids) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    header(fig, "Which wrong answers trigger which micro-lesson",
           "Each dot: a wrong option in that check signals that misconception (×2 = two "
           "options). Every misconception M1-M6 is reachable; the first and flip-test "
           "questions have no linked misconception.")
    save(fig, "18_check_misconception_map", df)


def fig19_runtime():
    rows = []
    _, spec = data("adult")
    sp = get_split("adult", "sex")
    for model in ("logreg", "rf"):
        t0 = time.perf_counter()
        fitted = train(spec, sp, model, True)
        t1 = time.perf_counter()
        run_audit(spec, sp, fitted, explain=True, counterfactual=True)
        t2 = time.perf_counter()
        rows.append({"model": cap(MODEL_NAME[model]), "train_s": t1 - t0, "audit_s": t2 - t1})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df["train_s"], 0.5, color=SERIES[1], edgecolor="white", linewidth=2,
            label="Training")
    ax.barh(y, df["audit_s"], 0.5, left=df["train_s"], color=SERIES[0], edgecolor="white",
            linewidth=2, label="Audit (1,000 bootstraps, SHAP, flip test)")
    for yi, r in zip(y, df.itertuples(), strict=True):
        ax.text(r.train_s + r.audit_s + 0.6, yi, f"{r.train_s + r.audit_s:.1f} s", va="center",
                color=INK)
    ax.axvline(45, color=INK, linestyle="--", linewidth=1)
    ax.text(44.5, -0.45, "45 s budget (NFR-6)", color=INK2, fontsize=9, va="bottom", ha="right")
    ax.set_yticks(y, df["model"])
    ax.set_xlim(0, 48)
    ax.set_xlabel("Seconds on this machine")
    grid(ax, "x")
    ax.set_ylim(-0.6, len(df) - 0.4)
    legend_below(fig, ncol=2)
    header(fig, "Full audit time on UCI Adult", "Measured when the figures were generated.")
    save(fig, "19_audit_runtime", df)


FIGURES = {
    "01": fig01_rates_data_vs_model, "02": fig02_rates_by_race, "03": fig03_verdicts_forest,
    "04": fig04_verdict_logic, "05": fig05_shap_by_group, "06": fig06_gap_decomposition,
    "07": fig07_proxy_association, "08": fig08_flip_rates, "09": fig09_mitigation,
    "10": fig10_tradeoff, "11": fig11_detection_vs_strength, "12": fig12_verdict_mix,
    "13": fig13_di_per_run, "14": fig14_ci_width_vs_n, "15": fig15_s6_recovery,
    "16": fig16_group_sizes, "17": fig17_model_performance, "18": fig18_check_map,
    "19": fig19_runtime,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the report figures.")
    parser.add_argument("--only", nargs="*", help="figure numbers to build, e.g. 03 11")
    args = parser.parse_args()
    chosen = args.only or list(FIGURES)
    start = time.time()
    failed = []
    for key in chosen:
        print(f"[{key}] {FIGURES[key].__name__}")
        try:
            FIGURES[key]()
        except FileNotFoundError as exc:
            failed.append(key)
            print(f"  skipped: {exc}")
    print(f"Done in {time.time() - start:.0f} s. Figures in {HERE}")
    if failed:
        print(f"Skipped: {', '.join(failed)}")


if __name__ == "__main__":
    main()
