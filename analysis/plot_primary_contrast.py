"""Reproduce the UnCRAM matched-utility figure from the saved seed-level CSV."""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT / "stat_tests" / "analysis" / "tmlr_review_2026-11-23" / "tables" / "primary_all_seeds.csv"
)
DEFAULT_OUTPUT = ROOT / "plots" / "01_primary_matched_damage.png"
CORE_COLOR = "#0072B2"
RANDOM_COLOR = "#D55E00"


def load_endpoints(path):
    """Read the paired closure values for the standard confirmatory cohort."""
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["cohort"] == "confirmatory"]

    if len(rows) < 2:
        raise ValueError("The figure requires at least two confirmatory seed pairs.")
    if any(row["bracketed"].strip().lower() != "true" for row in rows):
        raise ValueError("Every confirmatory seed must have a bracketed random endpoint.")

    rows.sort(key=lambda row: float(row["seed"]))
    seeds = [int(float(row["seed"])) for row in rows]
    random_closure = np.array([float(row["control_interpolated"]) for row in rows])
    core_closure = np.array([float(row["arm_endpoint"]) for row in rows])
    if len(set(seeds)) != len(seeds):
        raise ValueError("The CSV contains duplicate confirmatory seeds.")
    if not np.isfinite(random_closure).all() or not np.isfinite(core_closure).all():
        raise ValueError("Every confirmatory seed must have two finite closure values.")
    return seeds, random_closure, core_closure


def plot_primary_contrast(seeds, random_closure, core_closure, output):
    differences = core_closure - random_closure
    mean = differences.mean()
    half_width = stats.t.ppf(0.975, len(seeds) - 1) * stats.sem(differences)
    lower, upper = mean - half_width, mean + half_width
    p_value = stats.ttest_1samp(differences, 0).pvalue

    # Enumerate all 4,096 sign assignments for the 12-seed paired comparison.
    signs = np.array(list(product((-1, 1), repeat=len(seeds))))
    null_means = signs @ differences / len(seeds)
    exact_p = np.mean(np.abs(null_means) >= abs(mean) - 1e-12)
    annotation = (
        f"Mean {mean:+.3f}; 95% CI [{lower:+.3f}, {upper:+.3f}]\n"
        f"p = {p_value:.3f}; exact p = {exact_p:.3f}"
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.5,
    })
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), layout="constrained",
        gridspec_kw={"width_ratios": [1.3, 1]},
    )

    positions = range(len(seeds))
    left.axhline(0, color="black", linewidth=0.8)
    left.scatter(positions, differences, s=24, color=CORE_COLOR)
    left.set(
        xticks=positions,
        xticklabels=[str(seed) for seed in seeds],
        ylabel="Core − matched random closure",
        xlabel="Original-training seed",
        title="(a) Prespecified primary contrast",
        ylim=(min(-0.4, differences.min() - 0.05, lower),
              max(0.95, differences.max() + 0.15, upper)),
    )
    left.tick_params(axis="x", labelrotation=60)
    left.axhspan(lower, upper, color=CORE_COLOR, alpha=0.12)
    left.axhline(mean, color=CORE_COLOR, linestyle="--", linewidth=1)
    left.text(0.02, 0.97, annotation, transform=left.transAxes, va="top", fontsize=7)

    for random_value, core_value in zip(random_closure, core_closure):
        endpoints = [random_value, core_value]
        right.plot([0, 1], endpoints, color="#999999", alpha=0.6, linewidth=0.7)
        right.scatter([0, 1], endpoints, color=[RANDOM_COLOR, CORE_COLOR], s=14)
    right.axhline(1, color="black", linestyle=":", linewidth=0.8)
    right.set(
        xticks=[0, 1],
        xticklabels=["Interpolated random", "Core 10%"],
        ylabel="Apple accuracy closure",
        title="(b) Paired endpoints at matched utility",
        xlim=(-0.25, 1.25),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"{len(seeds)} confirmatory seeds\n{annotation}\nSaved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Seed-level CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Figure path")
    args = parser.parse_args()
    try:
        seeds, random_closure, core_closure = load_endpoints(args.input)
        plot_primary_contrast(seeds, random_closure, core_closure, args.output)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Could not generate the figure: {error}\n")


if __name__ == "__main__":
    main()
