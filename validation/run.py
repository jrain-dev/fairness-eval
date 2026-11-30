"""Bias-injection validation suite (FR-36 to FR-38, NFR-16).

    python -m validation.run              # full suite: every scenario x dataset x 20 seeds
    python -m validation.run --seeds 3    # quick check

Each run plants a known bias, trains a fresh model, and audits it through
`audit.engine.run_audit`, exactly as the UI does. Results are written to
validation/results.md.

Decision rules (stated in the results file too):
- Detection = the disparate impact verdict is Unfair (FR-8's default metric).
- False alarm = any of the three metrics is Unfair.
- "Never Fair" (S5) = the disparate impact verdict is never Fair.
"""

from __future__ import annotations

import argparse
import json
import operator
import os
import time
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import config
from audit.data_loader import load_dataset, split
from audit.engine import run_audit, train
from audit.mitigation import threshold_optimize
from validation.inject import inject_direct_bias, inject_proxy_bias, make_clean, subsample_group

SCENARIOS_PATH = config.VALIDATION_DIR / "scenarios.json"
RESULTS_PATH = config.VALIDATION_DIR / "results.md"
RUNS_CSV = config.VALIDATION_DIR / "runs.csv"  # one row per seeded run
SUMMARY_CSV = config.VALIDATION_DIR / "results.csv"  # one row per scenario x dataset
README_PATH = config.ROOT / "README.md"
README_START, README_END = "<!-- validation:start -->", "<!-- validation:end -->"
_OPS = {"<=": operator.le, ">=": operator.ge}


@lru_cache(maxsize=4)
def _dataset(name: str):
    return load_dataset(name)


def build_data(scenario: dict, ds: dict, df: pd.DataFrame, spec, seed: int) -> pd.DataFrame:
    """Apply a scenario's injection to the clean base."""
    sens, group = ds["sensitive"], ds["group"]
    data = make_clean(df, spec, seed, sens)
    kind = scenario["injection"]
    if kind in ("direct", "direct+subsample"):
        data = inject_direct_bias(data, spec, scenario["strength"], seed, group, sens)
    elif kind == "proxy":
        data = inject_proxy_bias(data, spec, ds["proxy"], scenario["strength"], seed, group, sens)
    if kind in ("subsample", "direct+subsample"):
        total = round(scenario["test_n"] / config.TEST_SIZE)
        data = subsample_group(data, spec, group, total, seed, sens)
    return data


def run_one(scenario: dict, ds_name: str, ds: dict, seed: int, model: str) -> dict:
    """One seeded run of one scenario on one dataset."""
    warnings.filterwarnings("ignore")
    df, spec = _dataset(ds_name)
    data = build_data(scenario, ds, df, spec, seed)
    sp = split(data, spec, seed=seed, sensitive=ds["sensitive"])
    in_model = scenario.get("sensitive_in_model", True)
    fitted = train(spec, sp, model, in_model, seed=seed)
    bundle = run_audit(spec, sp, fitted, seed=seed, explain=scenario.get("explain", False),
                       counterfactual=False)
    verdicts = {m.key: m.verdict for m in bundle.audit.metrics}
    di = bundle.audit.metric("disparate_impact")
    row = {
        "seed": seed,
        "group_n": bundle.audit.group(ds["group"]).n,
        "di": di.value,
        "di_verdict": di.verdict,
        "any_unfair": "unfair" in verdicts.values(),
        **{f"verdict_{k}": v for k, v in verdicts.items()},
    }
    expl = bundle.explanation
    if expl is not None:
        cards = [p.feature for p in expl.pathways]
        row.update(cards=cards, n_cards=len(cards), planted_card=ds["proxy"] in cards,
                   disclosure=expl.bias_survives_removal,
                   sensitive_top=next(iter(expl.gap_contrib), None) == ds["sensitive"])
    if scenario.get("mitigate"):
        mit = threshold_optimize(fitted, sp, n_boot=200, seed=seed)
        row.update(di_after=mit.after.metric("disparate_impact").value,
                   acc_before=mit.performance_before["accuracy"],
                   acc_after=mit.performance_after["accuracy"])
    return row


def summarize_runs(runs: pd.DataFrame) -> dict:
    """Per-scenario statistics from its runs."""
    out = {
        "runs": len(runs),
        "group_n": int(runs["group_n"].median()),
        "di_mean": runs["di"].mean(),
        "di_unfair_rate": (runs["di_verdict"] == "unfair").mean(),
        "di_fair_rate": (runs["di_verdict"] == "fair").mean(),
        "di_insufficient_rate": (runs["di_verdict"] == "insufficient").mean(),
        "any_unfair_rate": runs["any_unfair"].mean(),
    }
    if "n_cards" in runs:
        total_cards = runs["n_cards"].sum()
        out.update(
            card_rate=(runs["n_cards"] > 0).mean(),
            planted_card_rate=runs["planted_card"].mean(),
            card_precision=(runs["planted_card"].sum() / total_cards) if total_cards else None,
            disclosure_rate=runs["disclosure"].mean(),
            sensitive_top_rate=runs["sensitive_top"].mean(),
        )
    if "di_after" in runs:
        out.update(di_after_mean=runs["di_after"].mean(),
                   di_after_ok_rate=(runs["di_after"] >= config.DI_THRESHOLD).mean(),
                   acc_change_mean=(runs["acc_after"] - runs["acc_before"]).mean())
    return out


def _check_targets(scenario: dict, ds_name: str, stats: dict) -> list[dict]:
    results = []
    for t in scenario.get("targets", []):
        if ds_name not in t.get("datasets", [ds_name]):
            continue
        actual = stats[t["stat"]]
        results.append({**t, "actual": actual, "passed": bool(_OPS[t["op"]](actual, t["value"]))})
    return results


def run_scenarios(path: Path = SCENARIOS_PATH, seeds: int | None = None,
                  datasets: list[str] | None = None, n_jobs: int = -1,
                  write: bool = True) -> pd.DataFrame:
    """Run every scenario over every dataset and seed; return one row per (scenario, dataset)
    and write validation/results.md."""
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    n_seeds = seeds or spec["seeds"]
    seed_list = [spec["base_seed"] + i for i in range(n_seeds)]
    ds_items = [(k, v) for k, v in spec["datasets"].items() if not datasets or k in datasets]
    jobs = [(i, name, ds, seed) for i, sc in enumerate(spec["scenarios"])
            for name, ds in ds_items for seed in seed_list]

    start = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows = Parallel(n_jobs=n_jobs)(
        delayed(run_one)(spec["scenarios"][i], name, ds, seed, spec["model"])
        for i, name, ds, seed in jobs
    )
    elapsed = time.time() - start

    runs = pd.DataFrame([{"scenario": i, "dataset": name, **r}
                         for (i, name, _, _), r in zip(jobs, rows, strict=True)])
    table = []
    for i, sc in enumerate(spec["scenarios"]):
        for name, _ in ds_items:
            stats = summarize_runs(runs[(runs["scenario"] == i) & (runs["dataset"] == name)])
            table.append({"id": sc["id"], "name": sc["name"], "variant": sc["variant"],
                          "dataset": name, "expected": sc["expected"], **stats,
                          "targets": _check_targets(sc, name, stats)})
    result = pd.DataFrame(table)
    if write:
        meta = pd.DataFrame([{"scenario": i, "id": sc["id"], "variant": sc["variant"],
                              "strength": sc.get("strength"), "test_n": sc.get("test_n")}
                             for i, sc in enumerate(spec["scenarios"])])
        runs.merge(meta, on="scenario").drop(columns=["cards"], errors="ignore").to_csv(
            RUNS_CSV, index=False)
        result.drop(columns=["targets"]).to_csv(SUMMARY_CSV, index=False)
        notes = spec.get("notes", [])
        RESULTS_PATH.write_text(render_markdown(result, n_seeds, elapsed, notes), encoding="utf-8")
        update_readme(render_summary(result, n_seeds, elapsed))
    return result


def _pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x * 100:.0f}%"


def _target_rows(result: pd.DataFrame) -> list[str]:
    lines = ["| Scenario | Dataset | Variant | Target | Actual | Result |",
             "|---|---|---|---|---|---|"]
    for _, r in result.iterrows():
        for t in r["targets"]:
            lines.append(f"| {r['id']} | {r['dataset']} | {r['variant']} | "
                         f"{t['stat']} {t['op']} {_pct(t['value'])} | {_pct(t['actual'])} | "
                         f"{'PASS' if t['passed'] else '**FAIL**'} |")
    return lines


def render_summary(result: pd.DataFrame, n_seeds: int, elapsed: float) -> str:
    """Compact results for the README (FR-38)."""
    targets = [t for ts in result["targets"] for t in ts]
    met = sum(t["passed"] for t in targets)
    lines = [f"{met} of {len(targets)} FR-37 targets met ({n_seeds} seeds per scenario, "
             f"{elapsed:.0f} s). Full table and notes: "
             "[validation/results.md](validation/results.md).", "",
             "| Scenario | Dataset | Variant | DI Unfair | DI Fair | DI Not enough evidence "
             "| Planted proxy card |", "|---|---|---|---|---|---|---|"]
    for _, r in result.iterrows():
        lines.append(f"| {r['id']} {r['name']} | {r['dataset']} | {r['variant']} | "
                     f"{_pct(r['di_unfair_rate'])} | {_pct(r['di_fair_rate'])} | "
                     f"{_pct(r['di_insufficient_rate'])} | {_pct(r.get('planted_card_rate'))} |")
    return "\n".join(["", *lines, "", "**FR-37 targets**", "", *_target_rows(result), ""])


def update_readme(section: str, path: Path = README_PATH) -> None:
    """Replace the text between the validation markers in the README, if present."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    path.write_text(f"{head}{README_START}\n{section}\n{README_END}{tail}", encoding="utf-8")


def render_markdown(result: pd.DataFrame, n_seeds: int, elapsed: float,
                    notes: list[str] | None = None) -> str:
    """The results table and FR-37 target summary as Markdown."""
    lines = [
        "# Validation results",
        "",
        f"Generated by `python -m validation.run`: {len(result)} scenario/dataset pairs x "
        f"{n_seeds} seeds, logistic regression, {elapsed:.0f} s.",
        "",
        "Every scenario starts from a clean base where the sensitive attribute (sex) is "
        "randomly reassigned, so the only bias is the planted one. Detection means the "
        "disparate impact verdict is Unfair; a false alarm means any metric is Unfair.",
        "",
        "| Scenario | Dataset | Variant | Group size (test) | Mean DI | DI Unfair | DI Fair "
        "| DI Not enough evidence | Any metric Unfair | Planted proxy card | Card precision "
        "| FR-13b shown | Sensitive attr. top of gap | Expected |",
        "|" + "---|" * 14,
    ]
    for _, r in result.iterrows():
        lines.append(
            f"| {r['id']} {r['name']} | {r['dataset']} | {r['variant']} | {r['group_n']} | "
            f"{r['di_mean']:.2f} | {_pct(r['di_unfair_rate'])} | {_pct(r['di_fair_rate'])} | "
            f"{_pct(r['di_insufficient_rate'])} | {_pct(r['any_unfair_rate'])} | "
            f"{_pct(r.get('planted_card_rate'))} | {_pct(r.get('card_precision'))} | "
            f"{_pct(r.get('disclosure_rate'))} | {_pct(r.get('sensitive_top_rate'))} | "
            f"{r['expected']} |")

    mit = result[result["di_after_mean"].notna()] if "di_after_mean" in result else result[:0]
    if len(mit):
        lines += ["", "## S6 mitigation recovery (ThresholdOptimizer, demographic parity)", "",
                  "Applied to the same models as the S2 and S3 runs marked below.", "",
                  "| Dataset | Applied to | Mean DI before | Mean DI after | Runs with DI after "
                  ">= 0.8 | Mean accuracy change |", "|---|---|---|---|---|---|"]
        for _, r in mit.iterrows():
            lines.append(f"| {r['dataset']} | {r['id']} {r['variant']} | {r['di_mean']:.2f} | "
                         f"{r['di_after_mean']:.2f} | {_pct(r['di_after_ok_rate'])} | "
                         f"{r['acc_change_mean'] * 100:+.1f} pts |")

    lines += ["", "## FR-37 targets", "", *_target_rows(result)]
    if notes:
        lines += ["", "## Notes and changes from the plan", ""]
        lines += [f"{i}. {n}" for i, n in enumerate(notes, 1)]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run the EFAD bias-injection suite.")
    parser.add_argument("--seeds", type=int, default=None, help="seeds per scenario (default 20)")
    parser.add_argument("--datasets", nargs="*", default=None, help="limit to these datasets")
    args = parser.parse_args()
    result = run_scenarios(seeds=args.seeds, datasets=args.datasets)
    targets = [t for ts in result["targets"] for t in ts]
    failed = [t for t in targets if not t["passed"]]
    print(RESULTS_PATH.read_text(encoding="utf-8"))
    print(f"{len(targets) - len(failed)} of {len(targets)} FR-37 targets met.")


if __name__ == "__main__":
    # Re-import under the real module name so worker processes can find run_one.
    from validation.run import main as _main

    _main()
