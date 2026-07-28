# Supported Tasks

Skill-SP keeps two public task families.

## Tool-Call Prediction

Tool-call samples use:

```json
{
  "system": "tool descriptions and output-format instructions",
  "user": "dialogue history ending in one tool-call request",
  "answer": {"name": "ToolName", "parameters": {"param": "value"}}
}
```

The solver is rewarded by parsing `<tool_call>...</tool_call>` blocks and exact-matching the predicted tool name and parameters.

## Logical Reasoning

Logical samples use the `zebra_grid` task family. The solver receives a puzzle prompt and must output a normalized grid solution that is checked by the logical parser, CSP compiler, and grader.

The retained logical launchers use the same shared driver and only differ in model path and model-specific training overrides.
