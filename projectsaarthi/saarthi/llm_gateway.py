
import os
import time

from dotenv import load_dotenv
from litellm import completion
from contracts import LLMResult

load_dotenv(".env", override=True)


def call_llm_result(
    prompt: str,
    max_tokens: int = 1500,
    reasoning_effort: str = "low"
) -> LLMResult:

    start_time = time.perf_counter()

    response = completion(
        model=os.environ["LLM_MODEL"],
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort
    )

    elapsed = time.perf_counter() - start_time

    choice = response.choices[0]
    usage = response.usage

    result = LLMResult(
        content=choice.message.content or "",
        model=response.model,
        finish_reason=choice.finish_reason,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
        latency=elapsed
    )

    print("\n--- LLM METRICS ---")
    print(f"Model: {result.model}")
    print(f"Input tokens: {result.input_tokens}")
    print(f"Output tokens: {result.output_tokens}")
    print(f"Total tokens: {result.total_tokens}")
    print(f"Latency: {result.latency:.2f} seconds")
    print(f"Finish reason: {result.finish_reason}")
    print(f"Generation complete: {result.is_complete}")
    print("-------------------\n")

    return result


def call_llm(
    prompt: str,
    max_tokens: int = 1500,
    reasoning_effort: str = "low"
) -> str:

    result = call_llm_result(
        prompt=prompt,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort
    )

    return result.content
