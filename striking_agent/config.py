from dataclasses import dataclass
import os


@dataclass
class LLMConfig:
    provider: str = os.getenv("STRIKE_LLM_PROVIDER", "gemini")
    model: str = os.getenv("STRIKE_LLM_MODEL", "gemini-2.5-flash")
    temperature: float = float(os.getenv("STRIKE_LLM_TEMPERATURE", "0.0"))


def get_llm_config() -> LLMConfig:
    return LLMConfig()
