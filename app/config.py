"""Settings, all overridable with environment variables so the same code runs on a
laptop and on a hosted container."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # Leave unset on a public demo: visitors then bring their own key for the
    # abstractive mode, and the extractive mode keeps working without any key.
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None

    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")

    max_documents: int = _int("MAX_DOCUMENTS", 10)
    max_total_chars: int = _int("MAX_TOTAL_CHARS", 60_000)

    max_sentences: int = _int("MAX_SENTENCES", 20)
    max_words: int = _int("MAX_WORDS", 600)
    lam: float = _float("MMR_LAMBDA", 0.7)
    sim_threshold: float = _float("SIM_THRESHOLD", 0.8)

    summary_max_tokens: int = _int("SUMMARY_MAX_TOKENS", 200)
    summary_min_tokens: int = _int("SUMMARY_MIN_TOKENS", 40)

    # Per visitor, plus a global ceiling that caps total API spend.
    limit_per_hour: int = _int("LIMIT_PER_HOUR", 20)
    global_limit_per_hour: int = _int("GLOBAL_LIMIT_PER_HOUR", 200)
    trust_proxy: bool = os.getenv("TRUST_PROXY", "") == "1"


settings = Settings()
