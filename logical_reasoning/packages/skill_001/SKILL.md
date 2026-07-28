---
{
  "id": "skill_001",
  "name": "Anchored All-Different Elimination",
  "description": "Construct and solve grids where a small number of fixed anchors trigger same-house propagation and force the remaining values through all-different elimination.",
  "added_iteration": 0,
  "source": "Skill-SP initial logical-grid procedural skills"
}
---

# Anchored All-Different Elimination

Construct and solve grids where a small number of fixed anchors trigger same-house propagation and force the remaining values through all-different elimination.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural trigger, evidence, decision, parameter, and answer-check rules.
- `solver_rules.md`: optional solver-facing oracle rules for offline generated-sample filtering.
- `examples.jsonl`: optional successful instantiations and notes.
- `generator_hints.md`: compact questioner-facing generation advice.
- `compiler.json`: declarative compiler resource interpreted by the fixed logical runtime.
- `validator.py`: optional executable validator exposing `validate_sample(sample)`.
- `checker.py`: optional executable checker exposing `validate_sample(sample)` and `check_response(sample, response)`.
- `sample_schema.json`: optional skill-local sample schema for generation and validation.
- `tests.jsonl`: optional checker promotion tests.
- `stats.json`: sampling and curriculum statistics.
