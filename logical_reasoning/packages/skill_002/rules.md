Generation trigger: use this pattern when exact consecutive placement, rather than broad ordering or matching alone, should drive the solution.

Construction rule: derive a connected chain of two or more `directly_left_of` constraints from a hidden 3- or 4-house grid. Link one chain member to a `fixed` entity or to a `same_house` component that is anchored elsewhere. Use only the supported orientation: encode A immediately right of B as `directly_left_of(B, A)`.

Solver procedure: represent each `directly_left_of(A, B)` relation as `pos(B)=pos(A)+1`. Collapse the chain into offsets from one member, eliminate starting positions that cross a boundary, then apply the anchor and all-different constraints.

Difficulty controls: a two-link chain with a fixed endpoint is easy; a longer chain anchored through another attribute is harder. Do not substitute `next_to`, because it is symmetric and creates a different deduction pattern.

Validation: verify every relation against the hidden solution, enumerate all legal chain starts through `count_solutions`, and require exactly one full-grid solution. Reject any chain that remains movable or mirror-symmetric.
