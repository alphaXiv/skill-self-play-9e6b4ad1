# Logical Reasoning: ZebraLogic

This package implements `zebra_grid`, the first Skill-SP logical-reasoning task family.

## Data Protocol

Benchmark records contain a natural-language `prompt`, a canonical `solution` grid, and a
`size`. Self-play questioner records additionally contain structured `constraints`.
Generated prompts are rendered from those constraints so the prompt, reference solution,
and verifier share one source of truth. Explore questioners must generate the complete
solution and constraints themselves. Skill questioners provide only a semantic blueprint;
the selected package's validated `compiler.json` resource constructs the puzzle.

`skills.json` stores routing metadata and statistics. The package-local `compiler.json` is
the persistent compiler source of truth. Induction may inherit a compiler or propose a
small allowlisted DSL update; refinement compiler changes require repeated negative
evidence. Both paths run schema, structural, multi-size, multi-seed, and CSP checks before
promotion. Set `LOGICAL_SKILL_SP_REFRESH_INITIAL_SKILLS=1` only when repository templates
should intentionally replace refined initial packages.

Supported generated constraints are:

- `fixed`
- `not_house`
- `same_house`
- `not_same_house`
- `left_of`
- `directly_left_of`
- `next_to`

The generated-sample contract verifies the grid schema, all-different columns, every
constraint against the reference solution, and unique solvability with a bounded CSP
search. The solver reward uses structural validity and exact-puzzle accuracy for the
training score; cell accuracy is reported only as a diagnostic.

## Benchmark Answers

The repository bundles the ZebraLogic grid-mode test split with answers at
`benchmarks/ZebraLogicBench-private/grid_mode/test.jsonl`, and logical evaluation
uses it by default. To evaluate against another copy, set
`LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH`; if that copy has masked public solutions,
also set `LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH`.
