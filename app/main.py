"""FastAPI entry point.

Routes are plain `def`, not `async def`: they do blocking network and CPU work, so
FastAPI runs them in a worker thread and the event loop stays free.

Two modes:
  extractive - TextRank + MMR with TF-IDF vectors. No API key, no model download.
  full       - OpenAI embeddings for Stage 1 and a chat model for Stage 2.
               BART is the local alternative (see summarizer/abstractive.py); it does
               not fit in a free container's memory.
"""

import logging
from pathlib import Path

import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.ratelimit import RateLimiter
from summarizer.embedders import TfidfEmbedder
from summarizer.pipeline import summarize_documents

logger = logging.getLogger("multidoc")
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Multi-Document Summarizer", version="1.0.0")

visitor_limiter = RateLimiter(settings.limit_per_hour, 3600)
global_limiter = RateLimiter(settings.global_limit_per_hour, 3600)


def client_ip(request: Request) -> str:
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def limit(request: Request) -> None:
    """Runs before any paid work, so abuse cannot spend the API budget."""
    if not visitor_limiter.allow(client_ip(request)) or not global_limiter.allow("global"):
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a bit and try again.")


class SummarizeRequest(BaseModel):
    documents: list[str] = Field(min_length=1, max_length=settings.max_documents)
    mode: str = Field(default="extractive")
    max_sentences: int = Field(default=settings.max_sentences, ge=1, le=50)

    @field_validator("documents")
    @classmethod
    def not_blank(cls, value: list[str]) -> list[str]:
        cleaned = [doc.strip() for doc in value if doc and doc.strip()]
        if not cleaned:
            raise ValueError("at least one non-empty document is required")
        total = sum(len(doc) for doc in cleaned)
        if total > settings.max_total_chars:
            raise ValueError(f"documents are too long (limit {settings.max_total_chars} characters)")
        return cleaned

    @field_validator("mode")
    @classmethod
    def known_mode(cls, value: str) -> str:
        if value not in ("extractive", "full"):
            raise ValueError("mode must be 'extractive' or 'full'")
        return value


def resolve_key(header_key: str | None) -> str:
    key = (header_key or settings.openai_api_key or "").strip()
    if not key:
        raise HTTPException(
            status_code=401,
            detail="An OpenAI API key is required for the full pipeline. Paste yours, or use extractive mode.",
        )
    return key


@app.exception_handler(openai.OpenAIError)
async def openai_error_handler(_request, exc: openai.OpenAIError):
    if isinstance(exc, openai.AuthenticationError):
        status, message = 401, "OpenAI rejected the API key. Check it and try again."
    elif isinstance(exc, openai.RateLimitError):
        status, message = 429, "OpenAI rate limit or quota reached. Try again shortly."
    elif isinstance(exc, openai.APIConnectionError):
        status, message = 502, "Could not reach the OpenAI API. Try again."
    else:
        status, message = 502, "The OpenAI API returned an error."
    logger.warning("OpenAI error: %s", type(exc).__name__)  # class name only: never log input or keys
    return JSONResponse({"detail": message}, status_code=status)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "server_key_configured": bool(settings.openai_api_key),
        "modes": ["extractive", "full"],
    }


@app.post("/api/summarize")
def summarize(
    request: SummarizeRequest,
    _limit: None = Depends(limit),
    x_openai_key: str | None = Header(default=None),
):
    if request.mode == "extractive":
        embedder, summarizer = TfidfEmbedder(), None
    else:
        from summarizer.abstractive import OpenAISummarizer
        from summarizer.embedders import OpenAIEmbedder

        key = resolve_key(x_openai_key)
        embedder = OpenAIEmbedder(key, settings.embed_model)
        summarizer = OpenAISummarizer(key, settings.chat_model)

    result = summarize_documents(
        request.documents,
        embedder,
        summarizer=summarizer,
        max_words=settings.max_words,
        max_sentences=request.max_sentences,
        lam=settings.lam,
        sim_threshold=settings.sim_threshold,
        max_tokens=settings.summary_max_tokens,
        min_tokens=settings.summary_min_tokens,
    )

    input_words = sum(len(doc.split()) for doc in request.documents)
    return {
        "mode": request.mode,
        "summary": result.summary,
        "selected": [
            {
                "text": picked.sentence.text,
                "document": picked.sentence.doc_id + 1,
                "score": round(picked.score, 3),
            }
            for picked in result.selected
        ],
        "stats": {
            "documents": len(request.documents),
            "input_words": input_words,
            "selected_words": len(result.extractive_text.split()),
            "summary_words": len(result.summary.split()),
        },
    }
