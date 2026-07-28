---
{
  "id": "skill_005",
  "name": "Symmetric Adjacency Disambiguation",
  "description": "Construct and solve puzzles where `next_to` creates two-sided candidate placements and a separate asymmetric clue removes the mirror ambiguity.",
  "added_iteration": 0,
  "source": "Skill-SP initial logical-grid procedural skills"
}
---

# Symmetric Adjacency Disambiguation

Construct and solve puzzles where `next_to` creates two-sided candidate placements and a separate asymmetric clue removes the mirror ambiguity.

## Routing

Use this skill when the current self-play generation target matches the name and description above. Load `rules.md` after the skill is selected, and load `examples.jsonl` only when full disclosure or diagnostic expansion is needed.

## Package Files

- `rules.md`: procedural generation, solving, difficulty, and validation rules.
- `solver_rules.md`: compact solver-facing deduction rules.
- `examples.jsonl`: pattern examples and cautions.
- `generator_hints.md`: compact questioner-facing generation advice.
- `compiler.json`: declarative compiler resource interpreted by the fixed logical runtime.
- `stats.json`: sampling and curriculum statistics.
