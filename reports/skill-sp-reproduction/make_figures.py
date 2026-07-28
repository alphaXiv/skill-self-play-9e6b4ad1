"""Render the four evidence figures used by the public report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "results.json").read_text())
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)

COLORS = {"Skill-SP": "#6C5CE7", "Unguided": "#00A8A8", "Paper": "#98A2B3"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
        "savefig.dpi": 180,
    }
)


def arm_runs(name: str):
    return [r for r in DATA["runs"] if r["arm"] == name]


def overall(run, key):
    return float(np.mean(run[key]))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# 1. Paper-scale versus bounded downstream gains.
paper_gains = [DATA["paper"]["skill_overall"] - DATA["paper"]["base_overall"],
               DATA["paper"]["unguided_overall"] - DATA["paper"]["base_overall"]]
observed = [
    np.mean([overall(r, "post") - overall(r, "base") for r in arm_runs("Skill-SP")]),
    np.mean([overall(r, "post") - overall(r, "base") for r in arm_runs("Unguided")]),
]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(2)
w = 0.34
ax.bar(x - w / 2, paper_gains, w, color=COLORS["Paper"], label="Paper: 5 iterations")
ax.bar(x + w / 2, observed, w, color=[COLORS["Skill-SP"], COLORS["Unguided"]],
       label="Reproduction: 1 bounded iteration")
for i, value in enumerate(paper_gains):
    ax.text(i - w / 2, value + 0.15, f"+{value:.1f}", ha="center", fontweight="bold")
for i, value in enumerate(observed):
    ax.text(i + w / 2, value + 0.15, f"+{value:.2f}", ha="center", fontweight="bold")
ax.set_xticks(x, ["Skill-SP", "Unguided"])
ax.set_ylabel("Seven-subset accuracy gain (points)")
ax.set_title("Skill-SP keeps a small directional advantage after one bounded iteration")
ax.set_ylim(0, 7.5)
ax.legend(frameon=False, loc="upper right")
save(fig, "primary_solver_gain.png")


# 2. Primary generation yields with seed-level points.
metrics = [("structural", "Structurally valid"), ("contract", "Contract-valid"),
           ("frontier", "Frontier-targeted"), ("accepted", "Accepted pool")]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(metrics))
w = 0.34
for j, arm in enumerate(["Skill-SP", "Unguided"]):
    runs = arm_runs(arm)
    means = [100 * sum(r["generation"][m] for r in runs) /
             sum(r["generation"]["proposals"] for r in runs) for m, _ in metrics]
    pos = x + (j - 0.5) * w
    ax.bar(pos, means, w, color=COLORS[arm], label=arm, alpha=0.9)
    for k, (metric, _) in enumerate(metrics):
        points = [100 * r["generation"][metric] / r["generation"]["proposals"] for r in runs]
        ax.scatter([pos[k] - 0.035, pos[k] + 0.035], points, s=24, color="white",
                   edgecolor=COLORS[arm], linewidth=1.2, zorder=3)
ax.set_xticks(x, [label for _, label in metrics])
ax.set_ylabel("Yield from 1,024 proposals per seed (%)")
ax.set_title("Skill conditioning did not increase validity or frontier yield at this scale")
ax.legend(frameon=False, ncol=2)
ax.set_ylim(0, 105)
save(fig, "mechanism_yields.png")


# 3. Secondary mechanism diagnostics.
diagnostics = [("consistent", "Probe-consistent"), ("unique_majority", "Unique majority")]
fig, ax = plt.subplots(figsize=(6.8, 4.1))
x = np.arange(len(diagnostics))
w = 0.34
for j, arm in enumerate(["Skill-SP", "Unguided"]):
    runs = arm_runs(arm)
    values = [100 * sum(r["generation"][m] for r in runs) /
              sum(r["generation"]["structural"] for r in runs) for m, _ in diagnostics]
    pos = x + (j - 0.5) * w
    bars = ax.bar(pos, values, w, color=COLORS[arm], label=arm)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}%",
                ha="center", fontsize=9)
ax.set_xticks(x, [label for _, label in diagnostics])
ax.set_ylabel("Share of structurally valid tasks (%)")
ax.set_title("Skill-SP improved consistency diagnostics despite lower yield")
ax.set_ylim(0, 80)
ax.legend(frameon=False, ncol=2)
save(fig, "mechanism_diagnostics.png")


# 4. Paired subset changes.
labels = DATA["subsets"]
fig, ax = plt.subplots(figsize=(8.4, 4.8))
x = np.arange(len(labels))
w = 0.34
for j, arm in enumerate(["Skill-SP", "Unguided"]):
    deltas = np.mean(
        [np.array(r["post"]) - np.array(r["base"]) for r in arm_runs(arm)], axis=0
    )
    ax.bar(x + (j - 0.5) * w, deltas, w, color=COLORS[arm], label=arm)
ax.axhline(0, color="#475467", linewidth=0.9)
ax.set_xticks(x, labels, rotation=27, ha="right")
ax.set_ylabel("Mean paired change (accuracy points)")
ax.set_title("The downstream advantage is distributed unevenly across seven subsets")
ax.legend(frameon=False, ncol=2)
save(fig, "subset_deltas.png")
