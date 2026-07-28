import json
from typing import Dict, List

from .compiler_resources import compiler_authoring_guide


def build_refinement_messages(
    skill: Dict[str, object],
    evidence: List[Dict[str, object]],
) -> List[Dict[str, str]]:
    payload = {
        "skill": {
            key: skill.get(key)
            for key in (
                "id",
                "name",
                "description",
                "reference",
                "generator_hints",
                "solver_rules",
                "compiler_spec",
            )
        },
        "evidence": evidence,
    }
    user = (
        "Review one logic-grid procedural skill using the supplied generated-puzzle and solver evidence. "
        "Update only when multiple records reveal a reusable package weakness. Do not mention benchmark names, "
        "grid-size labels as skills, or individual puzzle constants. The global programmatic grader is fixed and "
        "must not be replaced by generated code.\n\n"
        "Output only JSON:\n"
        "{\n"
        '  "action": "keep" | "update",\n'
        '  "reason": "...",\n'
        '  "description": "full replacement description",\n'
        '  "reference": "full replacement procedural rules",\n'
        '  "generator_hints": "full replacement hints",\n'
        '  "solver_rules": "full replacement solver procedure",\n'
        '  "compiler_action": "keep" | "update",\n'
        '  "compiler_spec": {"version": 1, "...": "partial declarative compiler spec including validation when changed"}\n'
        "}\n\n"
        "Keep the compiler unless repeated evidence identifies a structural generation weakness. Compiler updates "
        "may only use the existing declarative operations, may change at most three compiler fields, and are accepted "
        "only after schema, declared-structure, and multi-seed CSP validation. Never output Python or replace the "
        "global verifier. Propose compiler_action=update only when at least two supplied negative cases show the "
        "same structural weakness.\n\n"
        f"{compiler_authoring_guide()}\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return [{"role": "user", "content": user}]
