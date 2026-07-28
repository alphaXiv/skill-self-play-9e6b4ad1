# ZebraLogicBench Grid-Mode Test Split

This directory contains the ZebraLogic grid-mode test split with reference
answers used by the logical-reasoning evaluation.

- Data file: `grid_mode/test.jsonl`
- Split: `test`
- Records: 1,000
- Schema fields: `id`, `size`, `puzzle`, `solution`, `created_at`

Skill-SP uses this bundled split by default when
`LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH` is not set.
