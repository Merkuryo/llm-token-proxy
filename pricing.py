"""
LLM pricing table — cost per 1M tokens as of 2024 (USD).

Usage:
    from pricing import calculate_cost, get_model_info, list_models
"""

from __future__ import annotations

# Pricing per 1M tokens (input_usd, output_usd)
PRICING: dict[str, dict[str, float]] = {
    # Anthropic
    "claude-opus-4-5": {"input": 15.0, "output": 75.0},
    "claude-sonnet-4-5": {"input": 3.0, "output": 15.0},
    "claude-haiku-3": {"input": 0.25, "output": 1.25},
    # OpenAI
    "gpt-4o": {"input": 2.5, "output": 10.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "gpt-4-turbo": {"input": 10.0, "output": 30.0},
    "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
    # Ollama — local models are free
    "llama3.2": {"input": 0.0, "output": 0.0},
    "llama3.1:8b": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
    "codellama": {"input": 0.0, "output": 0.0},
}


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate the USD cost for a single LLM request.

    Args:
        model: Model name as it appears in the PRICING table.
        input_tokens: Number of prompt/input tokens consumed.
        output_tokens: Number of completion/output tokens generated.

    Returns:
        Cost in USD rounded to 8 decimal places. Returns 0.0 for unknown models.
    """
    pricing = PRICING.get(model)
    if pricing is None:
        return 0.0
    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 8)


def get_model_info(model: str) -> dict[str, float] | None:
    """
    Return pricing info for a model.

    Returns:
        Dict with keys ``input`` and ``output`` (USD per 1M tokens),
        or ``None`` if the model is not in the pricing table.
    """
    return PRICING.get(model)


def list_models() -> list[str]:
    """Return a sorted list of all model names in the pricing table."""
    return sorted(PRICING.keys())
