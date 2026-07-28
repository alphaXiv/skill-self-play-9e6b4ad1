Generation trigger: use this pattern when the main uncertainty comes from the symmetric `next_to` relation and the solution requires explicitly breaking a left-right reflection.

Construction rule: create a hidden 3- or 4-house solution and add one or two `next_to` constraints. Ensure that the adjacency clues alone permit at least two placements. Add one asymmetric clue, such as `fixed`, `not_house`, `left_of`, or `directly_left_of`, that selects the intended orientation without replacing the adjacency deduction.

Solver procedure: list both neighboring houses for each `next_to` relation, remove boundary-invalid options, propagate same-house components if present, and apply the asymmetric clue only after preserving both orientations. Continue with all-different elimination.

Difficulty controls: an endpoint exclusion that immediately chooses one side is easy; two overlapping `next_to` relations whose shared entity is placed indirectly are harder. Do not silently interpret `next_to(A, B)` as A being left of B.

Validation: verify the hidden solution satisfies every adjacency and asymmetry clue. Require `count_solutions(..., limit=2)` to return one solution, and, during construction, check that removing the designated asymmetry clue produces at least two solutions whenever the node limit permits.
