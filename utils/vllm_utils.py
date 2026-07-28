import os
from typing import Any, Dict


TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}
FALSE_VALUES = {"0", "false", "f", "no", "n", "off"}


def env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean value, got: {value}")


def trust_remote_code_enabled() -> bool:
    return env_flag("SKILL_SP_TRUST_REMOTE_CODE", default=True)


def trust_remote_code_kwargs() -> Dict[str, bool]:
    return {"trust_remote_code": trust_remote_code_enabled()}


def ensure_deep_gemm_warmup_default() -> None:
    os.environ.setdefault("VLLM_DEEP_GEMM_WARMUP", "skip")


def _positive_int_env(name: str) -> int:
    value = os.getenv(name)
    if not value:
        return 0
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got: {value}") from exc
    return parsed if parsed > 0 else 0


def llm_context_kwargs(*, require_enable_env: bool = False) -> Dict[str, Any]:
    ensure_deep_gemm_warmup_default()
    if require_enable_env and os.getenv("SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT", "0") != "1":
        return {}
    kwargs: Dict[str, int] = {}
    max_model_len = _positive_int_env("SKILL_SP_MAX_MODEL_LEN") or _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    max_num_batched_tokens = _positive_int_env("SKILL_SP_MAX_NUM_BATCHED_TOKENS")
    if max_model_len:
        kwargs["max_model_len"] = max_model_len
    if max_num_batched_tokens:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    return kwargs
