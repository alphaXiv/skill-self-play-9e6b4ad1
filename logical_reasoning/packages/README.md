# Logic-Grid Skill Packages

These packages contain reusable constraint-construction and deduction procedures for the
`zebra_grid` task family. `SKILL.md` is routing metadata; `rules.md` describes the procedure,
and `compiler.json` is the executable declarative generation resource interpreted by the
fixed logical compiler runtime.

Puzzle validity and response scoring are always enforced by the repository's fixed
`logical_reasoning.contracts` and `logical_reasoning.grading` modules. Package content does
not execute generated Python or replace verifier code. Induced and refined compiler specs
must use the allowlisted DSL, declare structural assertions, match the induction sample,
and pass multi-size, multi-seed CSP validation before promotion.
