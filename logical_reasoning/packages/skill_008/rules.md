Generation trigger: use this pattern when the goal is a compact, nontrivial puzzle whose clues are individually useful rather than a verbose puzzle with many redundant facts.

Construction rule: create a hidden solution and a diverse pool of true supported constraints. First require the full pool to have one solution. Then visit constraints in a shuffled order: temporarily remove one, run `count_solutions(solution, remaining, limit=2)`, and permanently remove it whenever uniqueness remains. Repeat passes until no tested constraint can be removed. Keep at least two relation types and avoid a final set dominated by `fixed`.

Solver procedure: normalize constraints by type, apply the strongest deterministic clues first, propagate all-different after every assignment, and use the interaction among the remaining clues rather than assuming any omitted relation.

Difficulty controls: stop after one pruning pass for an easier, slightly redundant puzzle; iterate to a locally irredundant clue set for a harder puzzle. Keep CSP size within the configured node limit.

Validation: require the final set to satisfy the hidden solution and produce exactly one solution. For each final constraint, remove it once and record whether the solution count becomes zero, multiple, or exceeds the node limit; prefer sets where most clues are necessary and reject any set whose uniqueness check exhausts the node limit.
