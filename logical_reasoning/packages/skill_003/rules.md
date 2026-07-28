Generation trigger: use this pattern when the core deduction is transitive cross-attribute matching rather than direct positional assignment.

Construction rule: use at least three attributes and create `same_house` links A-B and B-C so A, B, and C form one component without directly stating A-C. Build at least two such components or one component plus unbound values. Place components using sparse `fixed`, `left_of`, or `directly_left_of` evidence rather than fixing each member.

Solver procedure: compute the transitive closure of all `same_house` links, treat every connected component as one house-level unit, propagate any positional fact to every member, then use all-different elimination to place the remaining components.

Difficulty controls: pairwise components are easy; three- or four-attribute components with only one external positional relation are harder. Do not include a redundant same-house edge that directly states a relation already implied by the component.

Validation: verify that each component contains at most one value from each attribute, all component links hold in the hidden solution, and `count_solutions(..., limit=2)` returns exactly one solution.
