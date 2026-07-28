Generation trigger: use this pattern when the puzzle should be solved primarily by ruling out houses and pairings rather than by direct positive assignments.

Construction rule: create a hidden 3- or 4-house solution. For selected entities, add multiple true `not_house` constraints whose domain intersection leaves one or two candidates. Add `not_same_house` constraints across attributes so that assigning one entity removes a candidate from another. Use at most one `fixed` constraint, and require at least one final placement to arise from all-different elimination.

Solver procedure: initialize every entity with all houses, remove each `not_house` value, propagate `not_same_house` whenever one endpoint is assigned, and repeatedly apply singleton-domain and hidden-single reasoning within each attribute.

Difficulty controls: two explicit exclusions that leave one house are easy; interlocking exclusions that become decisive only after another entity is placed are harder. Avoid listing every forbidden house for every entity.

Validation: verify that every negative constraint is true in the hidden solution and that no entity receives an empty domain. Require `count_solutions(..., limit=2)` to return exactly one solution.
