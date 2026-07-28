Generation trigger: use this pattern when the puzzle should require switching between same-house component reasoning and spatial reasoning rather than solving each attribute independently.

Construction rule: create two or more disjoint `same_house` components, each spanning at least two attributes. Connect entities from different components with one `left_of`, `directly_left_of`, or `next_to` bridge. Add sparse positional evidence to one component so the bridge places or narrows the other component, then let all-different propagation finish remaining values.

Solver procedure: collapse same-house links into components, translate the bridge into a relation between component positions, propagate any domain reduction through every member of both components, and reapply attribute-level all-different constraints.

Difficulty controls: a direct-left bridge to a fixed component is easy; a broad left-of or symmetric next-to bridge between indirectly constrained components is harder. Avoid adding enough independent clues that the bridge becomes irrelevant.

Validation: ensure no component contains two values from the same attribute, every bridge relation is true in the hidden solution, and removing the bridge makes the puzzle ambiguous whenever practical. Require exactly one solution with the complete constraint set.
