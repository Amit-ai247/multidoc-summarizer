"""Stage 1 + Stage 2 joined together."""

from dataclasses import dataclass, field

from summarizer.extractive import Picked, extract


@dataclass
class Result:
    summary: str
    selected: list[Picked] = field(default_factory=list)

    @property
    def extractive_text(self) -> str:
        return " ".join(p.sentence.text for p in self.selected)


def summarize_documents(
    docs: list[str],
    embedder,
    summarizer=None,
    max_words: int = 600,
    max_sentences: int = 20,
    lam: float = 0.7,
    sim_threshold: float = 0.8,
    coverage_bonus: float = 0.15,
    max_tokens: int = 160,
    min_tokens: int = 50,
) -> Result:
    """Run Stage 1 always; run Stage 2 only if a summarizer is supplied, so the
    extractive half stays usable on machines that cannot host a model."""
    from summarizer.abstractive import summarize_long

    selected = extract(
        docs, embedder, max_words=max_words, max_sentences=max_sentences,
        lam=lam, sim_threshold=sim_threshold, coverage_bonus=coverage_bonus,
    )
    extractive_text = " ".join(p.sentence.text for p in selected)
    if not selected or summarizer is None:
        return Result(summary=extractive_text, selected=selected)

    summary = summarize_long(
        extractive_text, summarizer, max_tokens=max_tokens, min_tokens=min_tokens
    )
    return Result(summary=summary, selected=selected)
