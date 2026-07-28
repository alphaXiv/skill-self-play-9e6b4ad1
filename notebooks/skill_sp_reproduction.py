import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Skill Self-Play: a bounded, two-seed reproduction

    Tool-using language models can generate their own practice tasks, but those
    tasks may be malformed or poorly matched to what the solver can learn. The
    paper proposes reusable **skills** that guide generation and attach checks.
    We tested whether this raises task quality and whether the resulting
    curriculum improves Qwen3-4B-Instruct more than unguided self-play.

    **Verdict:** partially aligned. The bounded Skill-SP solver gained **+1.46
    accuracy points** versus **+0.96** for unguided, but its structural,
    contract-valid, and frontier-targeted yields were not higher.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    <img
      src="https://raw.githubusercontent.com/alphaXiv/skill-self-play-9e6b4ad1/main/reports/skill-sp-reproduction/images/primary_solver_gain.png"
      alt="Paper and reproduced solver gains"
      style="max-width: 900px; width: 100%;"
    />

    The gray bars are the paper's five-iteration gains. Colored bars are the
    mean paired gains from one bounded iteration over two seeds. The
    Skill-SP-minus-unguided advantage was **+0.50 points**, but its two-seed
    paired 95% t interval was **−9.19 to +10.19**, so the direction is not a
    precise estimate.
    """)
    return


@app.cell
def _():
    subsets = [
        "API-Bank L1",
        "API-Bank L2",
        "API-Bank L3",
        "BFCL JavaScript",
        "BFCL Python",
        "BFCL Java",
        "BFCL Live",
    ]
    runs = [
        {
            "arm": "Skill-SP", "seed": 1,
            "base": [57.77, 43.28, 34.35, 66, 91.25, 59, 75],
            "post": [58.4, 41.79, 35.5, 64, 93.5, 62.5, 77.13],
            "structural": 1018, "contract": 849, "frontier": 155,
            "consistent": 484, "unique": 675,
        },
        {
            "arm": "Skill-SP", "seed": 2,
            "base": [57.52, 41.04, 33.21, 61, 91, 62.5, 75.39],
            "post": [55.76, 41.79, 37.79, 69, 93, 61, 77.52],
            "structural": 1019, "contract": 851, "frontier": 184,
            "consistent": 504, "unique": 703,
        },
        {
            "arm": "Unguided", "seed": 1,
            "base": [57.77, 43.28, 34.35, 63, 91.38, 58.5, 75.58],
            "post": [59.02, 40.3, 37.79, 64, 92.25, 61, 77.52],
            "structural": 1020, "contract": 911, "frontier": 171,
            "consistent": 431, "unique": 621,
        },
        {
            "arm": "Unguided", "seed": 2,
            "base": [58.15, 42.54, 34.35, 61, 91.5, 59, 76.55],
            "post": [58.27, 43.28, 38.93, 57, 93.62, 61, 76.36],
            "structural": 1023, "contract": 901, "frontier": 199,
            "consistent": 440, "unique": 640,
        },
    ]
    return runs, subsets


@app.cell
def _(mo):
    metric = mo.ui.dropdown(
        options={
            "Structural validity": "structural",
            "Contract validity": "contract",
            "Frontier targeting": "frontier",
        },
        value="Contract validity",
        label="Inspect a proposal yield",
    )
    metric
    return (metric,)


@app.cell
def _(metric, mo, runs):
    key = metric.value
    skill = sum(r[key] for r in runs if r["arm"] == "Skill-SP") / 2048 * 100
    unguided = sum(r[key] for r in runs if r["arm"] == "Unguided") / 2048 * 100
    mo.callout(
        mo.md(
            f"**{metric.selected_key}:** Skill-SP {skill:.2f}% vs unguided "
            f"{unguided:.2f}% — difference {skill - unguided:+.2f} points."
        ),
        kind="info",
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Mechanism results

    <img
      src="https://raw.githubusercontent.com/alphaXiv/skill-self-play-9e6b4ad1/main/reports/skill-sp-reproduction/images/mechanism_yields.png"
      alt="Task generation yields"
      style="max-width: 950px; width: 100%;"
    />

    Across 2,048 proposals per arm, Skill-SP trailed unguided by 0.29 points
    on structural validity, 5.47 on contract validity, and 1.51 on frontier
    yield. However, among structurally valid tasks, probe consistency rose
    from 42.6% to 48.5% and unique-majority evidence from 61.7% to 67.6%.
    """)
    return


@app.cell
def _(mo, runs, subsets):
    rows = []
    for subset_index, subset in enumerate(subsets):
        row = {"subset": subset}
        for arm in ("Skill-SP", "Unguided"):
            arm_runs = [r for r in runs if r["arm"] == arm]
            row[arm] = sum(
                r["post"][subset_index] - r["base"][subset_index] for r in arm_runs
            ) / len(arm_runs)
        row["Skill advantage"] = row["Skill-SP"] - row["Unguided"]
        rows.append(row)
    mo.md("## Paired held-out changes")
    mo.ui.table(rows, selection=None, pagination=False)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Exact scope

    - Released code commit `bb693c8`; Qwen checkpoint revision `cdbee75`.
    - One iteration, 1,024 proposals per arm and seed.
    - Two proposer steps, four probes, five solver steps, five rollouts.
    - API-Bank Levels 1–3 plus BFCL JavaScript, Python, Java, and Live, avg@2.
    - Kubernetes; NVIDIA RTX PRO 6000 Blackwell; 16 GPUs peak concurrent;
      2.209151 observed campaign hours.

    This is not the paper's full five-iteration, 8,000-proposal-per-iteration
    schedule. The complete narrative, limitations, exact run branches, and
    downloadable measurements are in the
    [public report](https://github.com/alphaXiv/skill-self-play-9e6b4ad1/blob/main/reports/skill-sp-reproduction/report.md).
    """)
    return


if __name__ == "__main__":
    app.run()
