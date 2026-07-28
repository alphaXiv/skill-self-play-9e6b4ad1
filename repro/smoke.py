import json
import os
import platform

import torch
import transformers
import vllm
from vllm import LLM, SamplingParams

from tool_call.contracts import check_task_sample_contract


def main() -> None:
    model_path = os.environ["QWEN3_4B_MODEL_PATH"]
    print(
        "REPRO_SMOKE_STACK="
        + json.dumps(
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "vllm": vllm.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_count": torch.cuda.device_count(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            sort_keys=True,
        )
    )
    sample = {
        "system": (
            "You can use the weather(city: string) tool. Return exactly one call "
            "inside <tool_call></tool_call>."
        ),
        "user": "Find the weather in Paris. Please make exactly one tool call.",
        "answer": {"name": "weather", "parameters": {"city": "Paris"}},
    }
    print("REPRO_CONTRACT_SELF_TEST=" + json.dumps(check_task_sample_contract(sample), sort_keys=True))

    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=1,
        max_model_len=2048,
        gpu_memory_utilization=0.70,
        enforce_eager=True,
        seed=1,
    )
    prompt = (
        "<|im_start|>system\nYou are a concise assistant.<|im_end|>\n"
        "<|im_start|>user\nReply with the single word ready.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    outputs = llm.generate(
        [prompt],
        SamplingParams(temperature=0.0, max_tokens=16),
    )
    text = outputs[0].outputs[0].text.strip()
    print("REPRO_MODEL_SMOKE_OUTPUT=" + json.dumps(text))
    if not text:
        raise RuntimeError("Pinned checkpoint returned an empty smoke-test completion")


if __name__ == "__main__":
    main()
