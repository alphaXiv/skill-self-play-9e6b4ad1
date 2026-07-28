Generation trigger: use this pattern when nonconsecutive relative ordering should create interval bounds that eventually force exact houses.

Construction rule: start from a hidden 4-house grid. Add a chain or fork of `left_of` constraints and use `not_house` constraints or one `fixed` anchor to narrow the endpoints. If an entity must avoid both edges, encode that explicitly as two `not_house` constraints. Include cross-attribute links only when they connect the ordering evidence to another column.

Solver procedure: maintain lower and upper house bounds for every entity. Propagate `left_of(A, B)` as `upper(A) < upper(B)` and `lower(B) > lower(A)`, intersect those bounds with `not_house` exclusions, then apply all-different elimination when an interval becomes a singleton.

Difficulty controls: a linear order with one endpoint anchor is easier; overlapping order chains whose bounds meet in the middle are harder. Avoid replacing the core `left_of` clues with stronger `directly_left_of` clues.

Validation: confirm every `left_of` direction and exclusion against the hidden solution, then require `count_solutions(..., limit=2)` to find exactly one solution. Reject a clue set if broad ordering still permits alternate permutations.
