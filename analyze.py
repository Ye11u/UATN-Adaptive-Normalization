from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


KEYS = ["seed", "corruption", "severity", "batch_size", "stream_alpha"]


def markdown(frame: pd.DataFrame) -> str:
    names = list(frame.columns)
    rows = ["| " + " | ".join(names) + " |", "| " + " | ".join(["---"] * len(names)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def bootstrap_ci(values: np.ndarray, seed: int = 2026, n_boot: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]))


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (len(p_values) - rank) * p_values[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", nargs="+", default=["results/quick_results.csv"])
    parser.add_argument("--output", default="results/summary.md")
    parser.add_argument("--stress-only", action="store_true")
    parser.add_argument("--figure", help="Optional PNG comparing average and lower-tail balanced accuracy")
    parser.add_argument("--ours", default="uncertainty_aware", help="Method used for paired primary comparisons")
    args = parser.parse_args()
    df = pd.concat([pd.read_csv(path) for path in args.results], ignore_index=True)

    if df.duplicated(KEYS + ["method"]).any():
        raise ValueError("Duplicate condition/method rows found; analysis aborted")
    condition_sets = {
        (seed, method): set(map(tuple, group[["corruption", "severity", "batch_size", "stream_alpha"]].to_numpy()))
        for (seed, method), group in df.groupby(["seed", "method"])
    }
    reference = next(iter(condition_sets.values()))
    if any(conditions != reference for conditions in condition_sets.values()):
        raise ValueError("Incomplete or mismatched condition grid across seeds/methods; analysis aborted")

    # Pre-registered worst case: minimum over the complete condition grid, per seed.
    shifted = df[df.corruption != "clean"]
    # The small, locally concentrated strata directly match the stated hypothesis.
    stress = shifted[(shifted.batch_size <= 4) & (shifted.stream_alpha.astype(str) != "balanced")]
    if args.stress_only and stress.empty:
        raise ValueError("No small-batch class-concentrated corruption conditions available")
    primary = stress if args.stress_only else shifted
    worst_rows = primary.loc[primary.groupby(["seed", "method"])["balanced_accuracy"].idxmin()]
    worst = worst_rows[["seed", "method", "balanced_accuracy"]]
    summary = worst.groupby("method")["balanced_accuracy"].agg(["mean", "std", "min"]).sort_values("mean", ascending=False)

    ours = worst[worst.method == args.ours].set_index("seed")["balanced_accuracy"]
    # Only the two pre-registered primary comparisons enter the Holm family.
    baselines = [m for m in ["tbn", "shift_only"] if m in set(worst.method)]
    tests = []
    raw_p = []
    for baseline in baselines:
        other = worst[worst.method == baseline].set_index("seed")["balanced_accuracy"]
        paired = pd.concat([ours, other], axis=1, join="inner").dropna()
        diff = (paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy()
        if np.count_nonzero(diff) < 6:
            p = np.nan
        else:
            p = float(wilcoxon(diff, alternative="greater").pvalue)
        lo, hi = bootstrap_ci(diff) if len(diff) else (np.nan, np.nan)
        tests.append({"baseline": baseline, "n": len(diff), "mean_difference": diff.mean(), "ci95_low": lo, "ci95_high": hi, "p_raw": p})
        raw_p.append(1.0 if np.isnan(p) else p)
    adjusted = holm_adjust(raw_p)
    for row, p_adj in zip(tests, adjusted):
        row["p_holm"] = p_adj if not np.isnan(row["p_raw"]) else np.nan

    average = shifted.groupby("method")[["accuracy", "balanced_accuracy", "worst_class_accuracy", "nll"]].mean()
    tails = shifted.groupby(["seed", "method"])["balanced_accuracy"].agg(
        worst="min", bottom_10pct=lambda x: x.nsmallest(math.ceil(len(x) / 10)).mean()
    )
    tail_summary = tails.groupby("method").mean()
    paired_source = worst.pivot(index="seed", columns="method", values="balanced_accuracy")
    if "source" in paired_source:
        paired_source = 100 * paired_source.sub(paired_source["source"], axis=0)
    else:
        paired_source = pd.DataFrame()
    clean = df[(df.corruption == "clean") & (df.stream_alpha == "balanced") & (df.batch_size == 1)]
    alpha_by_batch = shifted.groupby(["method", "batch_size"])["mean_alpha"].mean().unstack()
    alpha_by_batch.columns = [f"B={value}" for value in alpha_by_batch.columns]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = [
        "# Experiment summary",
        "",
        ("Worst-case scope: corrupted inputs, B ≤ 4, locally class-concentrated ordering."
         if args.stress_only else "Worst-case scope: all corrupted conditions."),
        "",
        "## Worst-case balanced accuracy",
        "",
        markdown(summary.reset_index()),
        "",
        markdown(worst_rows[KEYS + ["method", "balanced_accuracy"]].sort_values(["method", "seed"])),
        "",
        "## Paired worst-case difference from Source BN (percentage points)",
        "",
        markdown(paired_source.reset_index()) if not paired_source.empty else "No Source BN rows.",
        "",
        "## Full corrupted grid: worst and bottom 10% (per seed, then averaged)",
        "",
        markdown(tail_summary.reset_index()),
        "",
        "## Mean metrics across conditions",
        "",
        markdown(average.reset_index()),
        "",
        "## Clean reference at B=1, shuffled ordering",
        "",
        markdown(clean.groupby("method")[["balanced_accuracy"]].mean().reset_index()),
        "",
        "## Mean interpolation weights by batch size",
        "",
        markdown(alpha_by_batch.reset_index()),
        "",
        "## One-sided paired Wilcoxon tests on per-seed worst cases",
        "",
        markdown(pd.DataFrame(tests)) if tests else "No primary comparisons available.",
        "",
        "Interpret p-values only for the confirmatory seed set. With fewer than six non-zero pairs, the script reports no test. Holm correction covers only the two pre-registered primary comparisons.",
    ]
    output.write_text("\n".join(text), encoding="utf-8")
    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_data = pd.concat(
            [average["balanced_accuracy"].rename("Mean"), tail_summary["bottom_10pct"].rename("Bottom 10%"),
             summary["mean"].rename("Stress minimum" if args.stress_only else "Minimum")], axis=1
        )
        axes = (100 * plot_data).plot.barh(figsize=(9, 5), color=["#5F88AC", "#247F72", "#BB6542"])
        axes.set(xlim=(0, 100), xlabel="Balanced accuracy (%)", ylabel="")
        axes.grid(axis="x", alpha=0.2)
        axes.set_axisbelow(True)
        axes.figure.tight_layout()
        figure_path = Path(args.figure)
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        axes.figure.savefig(figure_path, dpi=180)
        plt.close(axes.figure)
    print(f"saved={output}")


if __name__ == "__main__":
    main()

