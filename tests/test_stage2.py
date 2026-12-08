import pytest

from summarizer.abstractive import summarize_long
from summarizer.chunking import chunk_by_tokens
from summarizer.embedders import TfidfEmbedder
from summarizer.pipeline import summarize_documents
from tests.fakes import FakeSummarizer, StubbornSummarizer, word_tokens
from tests.test_extractive import REPEATED

FIVE_SENTENCES = (
    "The central bank raised rates on Tuesday. Markets reacted calmly to the decision. "
    "Analysts had expected the move for weeks. Stocks closed slightly higher. "
    "The governor will speak again next month."
)


# ---------- chunking ----------

def test_chunks_respect_the_token_limit():
    chunks = chunk_by_tokens(FIVE_SENTENCES, word_tokens, limit=12)
    assert len(chunks) > 1
    assert all(word_tokens(c) <= 12 for c in chunks)


def test_chunking_does_not_cut_inside_a_sentence():
    chunks = chunk_by_tokens(FIVE_SENTENCES, word_tokens, limit=12)
    for chunk in chunks:
        assert chunk.strip().endswith(".")


def test_every_sentence_survives_chunking():
    chunks = chunk_by_tokens(FIVE_SENTENCES, word_tokens, limit=12)
    joined = " ".join(chunks)
    for word in ("central", "Markets", "Analysts", "Stocks", "governor"):
        assert word in joined


def test_single_sentence_longer_than_the_limit_is_split_on_words():
    long_sentence = " ".join(f"word{i}" for i in range(50)) + "."
    chunks = chunk_by_tokens(long_sentence, word_tokens, limit=10)
    assert len(chunks) >= 5
    assert all(word_tokens(c) <= 10 for c in chunks)


def test_short_text_stays_one_chunk():
    assert chunk_by_tokens("A short line about rates here.", word_tokens, limit=50) == [
        "A short line about rates here."
    ]


def test_zero_limit_rejected():
    with pytest.raises(ValueError):
        chunk_by_tokens("text", word_tokens, limit=0)


# ---------- map-reduce ----------

def test_short_input_is_summarised_in_one_call():
    fake = FakeSummarizer(max_input_tokens=100)
    summarize_long("A short text about interest rates.", fake)
    assert len(fake.calls) == 1


def test_long_input_is_summarised_in_rounds():
    fake = FakeSummarizer(max_input_tokens=12, keep_words=3)
    out = summarize_long(FIVE_SENTENCES, fake)
    assert len(fake.calls) > 1          # each chunk, then the joined summaries
    assert word_tokens(out) <= 3


def test_loop_stops_when_a_round_makes_no_progress():
    stubborn = StubbornSummarizer(max_input_tokens=12)
    summarize_long(FIVE_SENTENCES, stubborn)
    assert len(stubborn.calls) <= 12    # terminates instead of looping forever


# ---------- pipeline ----------

def test_pipeline_without_a_summarizer_returns_the_extractive_text():
    result = summarize_documents(REPEATED, TfidfEmbedder(), summarizer=None, max_sentences=3)
    assert result.summary == result.extractive_text
    assert len(result.selected) == 3


def test_pipeline_feeds_stage1_output_into_stage2():
    fake = FakeSummarizer(max_input_tokens=500, keep_words=5)
    result = summarize_documents(REPEATED, TfidfEmbedder(), summarizer=fake, max_sentences=3)
    assert fake.calls and fake.calls[0] == result.extractive_text
    assert result.summary != result.extractive_text


def test_pipeline_on_empty_input():
    result = summarize_documents([], TfidfEmbedder(), summarizer=FakeSummarizer())
    assert result.summary == "" and result.selected == []
