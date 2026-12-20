from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CORE = ["source", "shift_only", "uncertainty_aware", "uatn_v2", "uatn_v3"]
LABELS = {
    "source": "Source BN",
    "shift_only": "Shift-only",
    "uncertainty_aware": "UATN-v1",
    "uatn_v2": "UATN-v2",
    "uatn_v3": "UATN-v3",
}


def main() -> None:
    old = pd.read_csv("results/uatn_v2_neu_results.csv")
    new = pd.read_csv("results/uatn_v3_neu_new_rows.csv")
    combined = pd.concat([old[old.method.isin(CORE[:-1])], new], ignore_index=True)
    keys = ["seed", "corruption", "severity", "batch_size", "stream_alpha", "method"]
    if combined.duplicated(keys).any():
        raise ValueError("Duplicate condition/method rows")
    counts = combined.groupby("method").size()
    if set(counts.index) != set(CORE) or counts.nunique() != 1:
        raise ValueError(f"Incomplete core grid: {counts.to_dict()}")
    combined.to_csv("results/uatn_v3_neu_results.csv", index=False)

    clean = combined[(combined.corruption == "clean") & (combined.batch_size == 1) &
                     (combined.stream_alpha.astype(str) == "balanced")]
    corrupted = combined[combined.corruption != "clean"]
    plot = pd.concat([
        clean.groupby("method").balanced_accuracy.mean().rename("Clean B=1"),
        corrupted.groupby("method").balanced_accuracy.mean().rename("Corrupted mean"),
    ], axis=1).loc[CORE] * 100
    plot.index = [LABELS[i] for i in plot.index]
    ax = plot.plot.bar(figsize=(9, 5), color=["#486F9C", "#C46A42"], rot=0)
    ax.set(ylabel="Balanced accuracy (%)", xlabel="", ylim=(0, 100))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    Path("results").mkdir(exist_ok=True)
    ax.figure.savefig("results/uatn_v3_clean_vs_corrupted.png", dpi=180)
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
