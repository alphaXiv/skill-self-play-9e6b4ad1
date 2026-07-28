# Reproducing Skill Self-Play on Tool Calling

Tool-using language models can create their own practice problems, but unguided generation may produce malformed or unhelpful tasks. The paper proposes reusable “skills”—small packages of generation guidance and checks—to keep self-play valid while steering it toward problems the current solver can learn from. This reproduction tests both that mechanism and the resulting solver improvement with the released code and Qwen3-4B-Instruct.

## Verdict

**Partially aligned at bounded scale.** Across two paired seeds, Skill-SP improved held-out seven-subset accuracy by **+1.46 points**, versus **+0.96** for unguided self-play, a directional advantage of **+0.50 points**. However, it did **not** increase the requested primary mechanism yields: relative to unguided, structural validity was −0.29 points, contract validity −5.47, and frontier targeting −1.51. The downstream comparison is encouraging but inconclusive with two seeds (paired 95% t interval for the +0.50-point advantage: −9.19 to +10.19).

Scope: one iteration, 1,024 proposals and five bounded solver updates per arm and seed, evaluated at avg@2 on API-Bank Levels 1–3 and BFCL JavaScript, Python, Java, and Live. The paper used five iterations and 8,000 proposals per iteration.

![Paper and reproduced solver gains](images/primary_solver_gain.png)

Read each pair as the accuracy gained from the same initial checkpoint. The paper reports a +6.5-point Skill-SP gain against +3.9 unguided after five iterations; this one-iteration reproduction found +1.46 versus +0.96. The direction matches, but neither magnitude nor precision supports extrapolating to the full schedule.

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/skill-self-play-9e6b4ad1/blob/main/notebooks/skill_sp_reproduction.py)

## What was tested

The run pinned the released repository at `bb693c8` and `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75`. Both arms used seed-matched proposer budgets, four solver probes per task, five solver rollouts, five update steps, the same benchmark prompts, and the same `bash repro/run.sh` entrypoint. Skill-SP split proposals equally between skill-conditioned and exploratory generation with validators and induction enabled; the control used 100% unguided exploration with both disabled.

The released path was preserved:

1. update the proposer for two steps;
2. generate 1,024 candidate tool-call tasks;
3. parse contracts and probe each task with the frozen solver;
4. retain consistent, unique-majority tasks near the 25–75% success frontier;
5. update the solver for five steps, merge its checkpoint, and run API-Bank/BFCL.

To fit one complete iteration, dynamic updates used eight task groups per step rather than the paper-scale batch. Dense PyTorch SDPA replaced unavailable FlashAttention kernels; this symmetric kernel substitution changes speed and layout, not the objective.

## Mechanism evidence

![Generation yields](images/mechanism_yields.png)

The validity/frontier claim was not aligned in this setup. Pooled over 2,048 proposals per arm, Skill-SP produced 99.46% structurally valid, 83.01% contract-valid, and 16.55% frontier-targeted tasks; unguided produced 99.76%, 88.48%, and 18.07%. The two seed markers show that the contract deficit and lower frontier yield were stable across both paired runs.

The diagnostic picture was more favorable:

![Consistency diagnostics](images/mechanism_diagnostics.png)

Among structurally valid tasks, Skill-SP increased frozen-solver probe consistency from 42.6% to 48.5% and unique-majority answers from 61.7% to 67.6%. Its tasks were also easier on average (41.8% solver success versus 34.9% unguided), opposite the paper’s reported ordering, so these improvements should be read as cleaner answer evidence rather than proof of better frontier placement.

## Solver evidence

The headline score is the unweighted mean of the same seven subsets used in the paper’s Qwen3-4B tool-call overall. Paired changes were +0.88 versus +1.15 points at seed 1 and +2.03 versus +0.77 at seed 2 for Skill-SP versus unguided. Thus one seed favored unguided by 0.26 points and the other favored Skill-SP by 1.26.

![Per-subset paired changes](images/subset_deltas.png)

Skill-SP had a larger mean gain on four of seven subsets—API-Bank L2, BFCL JavaScript, Python, and Live—while unguided led on API-Bank L1/L3 and BFCL Java. Both methods improved most consistently on API-Bank L3 and BFCL Python, suggesting the tiny five-step update learned real task behavior rather than only formatting.

| Claim | Paper | Observed | Assessment | Compute cost |
| --- | ---: | ---: | --- | --- |
| Valid/contract/frontier yield | Skill-SP higher | −0.29 / −5.47 / −1.51 points | Inconclusive under this bounded setup; direction not aligned | 2 seeds/arm; integrated formal runs below |
| Solver improvement | +6.5 Skill-SP vs +3.9 unguided | +1.46 vs +0.96 | Directionally aligned; wide two-seed uncertainty | 8 GPUs × 19.5–21.5 min per arm/seed |

## Compute, limitations, and reproducibility

All experiments ran on Kubernetes using NVIDIA RTX PRO 6000 Blackwell GPUs, with **16 GPUs peak concurrent**. Successful formal arms used eight GPUs for 19.5–21.5 minutes each; the end-to-end compute campaign, including compatibility scouts, spanned **2.30 elapsed hours**. The checkpoint update is far smaller than the paper’s five-iteration schedule, avg@2 is noisier than avg@8, and only two stochastic seeds were run. A definitive test still needs the full proposal/update schedule and more paired seeds.

The exact measurements are in [`results.json`](results.json); figures are regenerated by [`make_figures.py`](make_figures.py). Public experiment branches: [Skill-SP seed 1](https://github.com/alphaXiv/skill-self-play-9e6b4ad1/tree/orx/skill-conditioned-bounded-iteration), [unguided seed 1](https://github.com/alphaXiv/skill-self-play-9e6b4ad1/tree/orx/unguided-bounded-iteration), [Skill-SP seed 2](https://github.com/alphaXiv/skill-self-play-9e6b4ad1/tree/orx/skill-conditioned-seed-2-replication), and [unguided seed 2](https://github.com/alphaXiv/skill-self-play-9e6b4ad1/tree/orx/unguided-seed-2-replication).
