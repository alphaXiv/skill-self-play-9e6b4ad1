Generation trigger: use this pattern for an easy-to-medium puzzle whose first deductions come from one or two `fixed` constraints and whose final deductions require all-different elimination.

Construction rule: create a hidden 3- or 4-house solution with at least two attributes. Add one or two `fixed` constraints on different attributes, then add `same_house` links that propagate those anchors. At least one value in every nontrivial column must remain unstated and become forced only because each value occupies exactly one house. Do not fix all but one value in every column.

Solver procedure: assign every fixed entity, propagate each same-house link in both directions, remove occupied houses from the remaining values of the same attribute, and repeatedly fill singleton domains or the only unused value in a column.

Difficulty controls: use two anchors for an easy instance; use one anchor plus a longer same-house propagation chain for a harder instance. A valid instance must require at least one elimination step rather than only copying fixed clues.

Validation: pass the structured sample through the fixed structured contract checker; equivalently, verify all constraints against the hidden solution and require `count_solutions(solution, constraints, limit=2)` to return exactly one solution without exhausting the node limit.
