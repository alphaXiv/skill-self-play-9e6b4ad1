import json
from typing import Dict, List, Optional

from skill_library.disclosure import format_skill_block

from .curriculum import blueprint_profile, blueprint_template, skill_curriculum_summary
from .compiler_resources import compiler_authoring_guide


def default_solver_system_prompt() -> str:
    return (
        "You solve logic-grid puzzles. Use every clue, assign each attribute value "
        "exactly once, and check the completed grid against all constraints. Return one valid JSON "
        'object with keys "reasoning" and "solution". Do not use Markdown code fences or put text '
        "outside the JSON object."
    )


def solution_template(solution: Dict[str, Dict[str, str]]) -> str:
    template = {
        "reasoning": "Explain the deductions concisely.",
        "solution": {
            house: {column: "___" for column in cells}
            for house, cells in solution.items()
        },
    }
    return json.dumps(template, ensure_ascii=False, indent=2)


def build_solver_prompt(puzzle: str, solution: Dict[str, Dict[str, str]]) -> str:
    return (
        f"{puzzle.strip()}\n\n"
        "Solve the puzzle and fill every cell. Each value for an attribute must be used exactly once.\n"
        "Return JSON matching this schema:\n"
        f"{solution_template(solution)}"
    )


def ensure_solver_prompt_schema(puzzle: str, solution: Dict[str, Dict[str, str]]) -> str:
    puzzle = str(puzzle or "").strip()
    if "Return JSON matching this schema:" in puzzle:
        return puzzle
    return build_solver_prompt(puzzle, solution)


def build_questioner_messages(
    skill: Optional[Dict[str, object]] = None,
    *,
    disclosure_level: Optional[str] = None,
) -> List[Dict[str, str]]:
    if skill is None:
        system = (
            "You generate self-contained logic-grid puzzles for training a reasoning model. "
            "Output exactly one <sample> JSON object containing a complete hidden solution and structured "
            "constraints. Repository code will only validate your output; it will not repair or complete it."
        )
        user = (
            "Create a new puzzle using 2 to 6 houses and 2 to 6 attribute columns. Choose a complete hidden "
            "solution, then write only constraints that are true in that solution and jointly determine exactly "
            "one complete grid. Do not output a prompt field because the repository renders it from constraints.\n\n"
            "Hard requirements:\n"
            "- House keys must be exactly House 1, House 2, ... with no gaps.\n"
            "- Every house must contain the same attribute columns in the same order.\n"
            "- Every value in an attribute must appear exactly once.\n"
            "- Every constraint must reference values in the solution and be satisfied by it.\n"
            "- The constraint list must have exactly one solution.\n\n"
            "Allowed constraints:\n"
            '- fixed/not_house: {"type":"fixed","attribute":"Name","value":"Ada","house":1}\n'
            "- same_house/not_same_house/left_of/directly_left_of/next_to: "
            '{"type":"same_house","left_attribute":"Name","left_value":"Ada",'
            '"right_attribute":"Drink","right_value":"Tea"}\n\n'
            "Output exactly:\n"
            "<sample>\n"
            "{\n"
            '  "task_family": "zebra_grid",\n'
            '  "solution": {\n'
            '    "House 1": {"Name": "...", "Attribute": "...", "Other": "..."},\n'
            '    "House 2": {"Name": "...", "Attribute": "...", "Other": "..."},\n'
            '    "House 3": {"Name": "...", "Attribute": "...", "Other": "..."}\n'
            "  },\n"
            '  "constraints": [\n'
            '    {"type": "fixed", "attribute": "Name", "value": "...", "house": 1},\n'
            '    {"type": "same_house", "left_attribute": "Name", "left_value": "...", '
            '"right_attribute": "Attribute", "right_value": "..."}\n'
            "  ]\n"
            "}\n"
            "</sample>"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    skill_text = format_skill_block(
        skill,
        disclosure_level=disclosure_level,
        env_name="LOGICAL_SKILL_SP_SKILL_DISCLOSURE_LEVEL",
    )
    skill_id = str(skill.get("id") or "")
    profile = blueprint_profile(skill)
    curriculum = skill_curriculum_summary(skill)
    curriculum_note = (
        "Curriculum target:\n"
        f"- current_stage: {curriculum['stage']}\n"
        f"- recommended_level: {curriculum['recommended_level']}\n"
        f"- recommended_grid_size: {curriculum['recommended_size']} "
        f"(profile {curriculum['recommended_profile_level']})\n"
        f"- observed_avg_pass_rate: {curriculum['avg_pass_rate']:.3f} "
        f"over {curriculum['attempts']} attempts\n"
        f"- ideal_pass_rate_band: {curriculum['ideal_band']}\n"
        f"- acceptable_pass_rate_band: {curriculum['acceptable_band']}\n"
        f"- status: {curriculum['status']}\n"
    )
    system = (
        "You design structured blueprints for logic-grid puzzles. The repository code, not you, "
        "will load the selected skill package's compiler resource, sample the hidden solution, construct true "
        "clues, render the puzzle, and verify uniqueness. Output exactly one <blueprint> JSON object and no "
        "solution, clues, compiler code, or prose."
    )
    user = (
        f"{skill_text}\n\n"
        f"{curriculum_note}\n"
        "Design the semantic setting and deduction profile for one new puzzle. "
        f"{profile['instruction']} Provide exactly one distinct value per house for every attribute. The values should "
        "be short, concrete, neutral, and unambiguous. Vary the theme, attribute names, and values across outputs.\n\n"
        "Hard requirements:\n"
        "- Do not output a hidden solution, house assignments, constraints, clues, or a puzzle prompt.\n"
        "- Attribute names must be distinct and must not be House.\n"
        "- Values must be distinct within each attribute and each list length must equal house_count.\n"
        "- The schema below is only a shape contract. Replace every placeholder with original concrete content.\n"
        "- Do not reuse placeholder strings such as <theme>, <person_name_1>, or <value_2a>.\n"
        f'- skill_id must be exactly "{skill_id}".\n'
        f'- difficulty must be exactly "{profile["difficulty"]}" for this curriculum stage.\n\n'
        "Attribute guidance:\n"
        "- Include Name as the first attribute unless a skill package explicitly makes that impossible.\n"
        "- Prefer remaining attributes from common everyday logic-grid categories such as Nationality, BookGenre, Food, "
        "Color, Animal, FavoriteSport, Birthday, Flower, Vacation, Smoothie, Occupation, Cigar, HouseStyle, "
        "Drink, Hobby, Height, HairColor, MusicGenre, Mother, or PhoneModel.\n"
        "- Use realistic person names and everyday values, but do not copy a fixed example set verbatim.\n"
        "- Avoid overusing hiking, trail, weather, gear, campsite, or outdoor-adventure themes unless they are "
        "needed by the selected skill.\n\n"
        "Output exactly:\n"
        f"{blueprint_template(skill_id, profile)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_skill_induction_messages(
    sample: Dict[str, object],
    *,
    source_skill: Optional[Dict[str, object]] = None,
) -> List[Dict[str, str]]:
    payload = {
        "prompt": sample.get("prompt"),
        "solution": sample.get("solution"),
        "constraints": sample.get("constraints"),
        "size": sample.get("size"),
        "cell_accuracy": sample.get("cell_accuracy"),
        "full_puzzle_rate": sample.get("full_puzzle_rate"),
        "source_skill": source_skill or {},
    }
    user = (
        "Inspect this verified logic-grid puzzle and identify one reusable, procedural generation-and-solving "
        "pattern that is not already adequately represented by the source skill. A skill must describe a concrete "
        "constraint structure or deduction method, not a benchmark, topic, grid size, or vague ability. Choose skip "
        "when there is no genuinely new reusable pattern.\n\n"
        "Output only JSON:\n"
        "{\n"
        '  "action": "induce" | "skip",\n'
        '  "reason": "...",\n'
        '  "novelty": "...",\n'
        '  "name": "...",\n'
        '  "description": "...",\n'
        '  "reference": "Generation trigger: ...\\n\\nConstruction rule: ...\\n\\nSolver procedure: ...'
        '\\n\\nDifficulty controls: ...\\n\\nValidation: ...",\n'
        '  "example": "...",\n'
        '  "example_notes": "...",\n'
        '  "generator_hints": "...",\n'
        '  "solver_rules": "...",\n'
        '  "compiler_action": "inherit" | "update",\n'
        '  "compiler_spec": {\n'
        '    "version": 1,\n'
        '    "fixed_limit": 0 | 1 | 2,\n'
        '    "preferred_types": ["same_house", "left_of", "..."],\n'
        '    "seed_steps": [{"op": "supported_operation", "params": {}}],\n'
        '    "prune": true,\n'
        '    "ensure_relation_diversity": true,\n'
        '    "validation": {\n'
        '      "required_types": ["constraint types that define this pattern"],\n'
        '      "minimum_type_counts": {"same_house": 2}\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        "Compiler policy:\n"
        "- Prefer compiler_action=inherit when the source compiler already realizes the new procedural pattern.\n"
        "- Use update only for a small declarative variation; at most three compiler fields may differ from a source "
        "compiler. If source_skill is empty, provide every compiler_spec field shown above.\n"
        "- validation must state the constraint types and minimum counts that make the proposed compiler match the "
        "claimed skill, and those assertions must be present in the verified sample. A standalone compiler must "
        "declare at least one required type. Never output Python or executable code.\n"
        f"{compiler_authoring_guide()}\n"
        "- The proposed compiler is accepted only after fixed-schema validation and multi-seed CSP uniqueness tests.\n\n"
        "Verified sample:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return [{"role": "user", "content": user}]
