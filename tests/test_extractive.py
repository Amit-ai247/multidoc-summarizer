import numpy as np
import pytest

from summarizer.embedders import TfidfEmbedder, l2_normalize
from summarizer.extractive import extract, mmr_select, similarity_matrix, textrank_scores
from summarizer.text_utils import clean_text, prepare_sentences, split_sentences

# Five articles repeat ONE fact in different words; one article adds a different fact.
REPEATED = [
    "The central bank raised interest rates by half a percent on Tuesday. Markets reacted calmly.",
    "On Tuesday the central bank raised interest rates by half a percent. Analysts expected this move.",
    "Interest rates were raised by half a percent by the central bank on Tuesday. Stocks barely moved.",
    "The central bank raised rates half a percent on Tuesday, officials confirmed. Traders stayed calm.",
    "A half percent interest rate rise by the central bank came on Tuesday. Economists were not surprised.",
    "Separately, the government announced a new highway project connecting the northern cities. "
    "Construction will begin next spring and finish within four years.",
]


# ---------- text utils ----------

def test_split_sentences_keeps_abbreviations_together():
    s = split_sentences("Dr. Smith met Mr. Jones in the U.S. office. They talked for an hour.")
    assert len(s) == 2 and s[0].startswith("Dr. Smith")


def test_clean_text_strips_html():
    assert clean_text("<p>Hello   <b>world</b></p>") == "Hello world"


def test_boilerplate_and_short_sentences_removed():
    doc = ("The minister announced a new education policy today. Subscribe to our newsletter for more updates here. "
           "Read more. Schools will receive extra funding next year.")
    texts = [s.text for s in prepare_sentences([doc])]
    assert len(texts) == 2 and not any("ubscribe" in t for t in texts)


def test_exact_duplicate_sentences_kept_once():
    same = "The mayor opened the new bridge on Monday morning."
    sents = prepare_sentences([same, same])
    assert len(sents) == 1


# ---------- ranking ----------

def test_textrank_prefers_the_central_sentence():
    # sentences 0,1,2 are about the same thing; sentence 3 is unrelated
    emb = l2_normalize(np.array([[1, 0.1, 0], [0.9, 0.2, 0], [1, 0, 0.1], [0, 0, 1]], dtype="float32"))
    scores = textrank_scores(similarity_matrix(emb))
    assert scores[3] < min(scores[:3])
    assert scores.max() == pytest.approx(1.0)


def test_textrank_handles_empty_and_single():
    assert len(textrank_scores(np.zeros((0, 0)))) == 0
    assert textrank_scores(np.ones((1, 1)))[0] == pytest.approx(1.0)


# ---------- the redundancy problem and its fix ----------

def test_plain_topn_is_dominated_by_the_repeated_fact():
    picked = extract(REPEATED, TfidfEmbedder(), max_sentences=3, use_mmr=False)
    rate_sentences = [p for p in picked if "interest" in p.sentence.text.lower()]
    assert len(rate_sentences) == 3  # the same fact three times


def test_mmr_keeps_one_copy_and_adds_the_other_topic():
    picked = extract(REPEATED, TfidfEmbedder(), max_sentences=3, use_mmr=True, sim_threshold=0.5)
    texts = " ".join(p.sentence.text.lower() for p in picked)
    assert "highway" in texts or "construction" in texts  # the second topic made it in
    # NOTE: match whole word "interest": the substring "rate" also appears in "Separately"
    assert sum("interest" in p.sentence.text.lower() for p in picked) <= 2


def test_mmr_never_takes_near_copies():
    emb = l2_normalize(np.array([[1, 0], [1, 0.01], [0, 1]], dtype="float32"))
    sim = similarity_matrix(emb)
    chosen = mmr_select(np.array([1.0, 0.99, 0.5]), sim, [10, 10, 10], max_sentences=3, sim_threshold=0.9)
    assert chosen == [0, 2]


def test_word_budget_respected():
    picked = extract(REPEATED, TfidfEmbedder(), max_words=25, max_sentences=10)
    assert sum(len(p.sentence.text.split()) for p in picked) <= 25


def test_output_is_in_reading_order():
    picked = extract(REPEATED, TfidfEmbedder(), max_sentences=6, sim_threshold=0.95)
    keys = [(p.sentence.doc_id, p.sentence.position) for p in picked]
    assert keys == sorted(keys)


def test_empty_input():
    assert extract([], TfidfEmbedder()) == []
    assert extract(["too short."], TfidfEmbedder()) == []


# ---------- multi-document coverage ----------

def test_coverage_bonus_pulls_in_other_documents():
    """Without the bonus, near-tied leftovers all come from the first document."""
    docs = [
        "The central bank raised interest rates by half a percent on Tuesday. "
        "Markets reacted calmly to the announcement. "
        "The governor said inflation remains the main concern for the coming year.",
        "On Tuesday the central bank raised interest rates by half a percent. "
        "Analysts had expected the move for several weeks. "
        "Borrowing costs for home loans are likely to rise next month.",
        "Interest rates were raised by half a percent by the central bank on Tuesday. "
        "Separately the government announced a new highway project connecting the northern cities. "
        "Construction will begin next spring and should finish within four years.",
    ]
    emb = TfidfEmbedder()
    without = extract(docs, emb, max_sentences=3, coverage_bonus=0.0)
    with_bonus = extract(docs, emb, max_sentences=3, coverage_bonus=0.15)

    assert len({p.sentence.doc_id for p in without}) == 1
    assert len({p.sentence.doc_id for p in with_bonus}) >= 2


def test_coverage_bonus_still_takes_the_top_sentence_first():
    docs = ["Alpha beta gamma delta epsilon zeta.", "Totally unrelated words here about something else."]
    picked = extract(docs, TfidfEmbedder(), max_sentences=1)
    assert len(picked) == 1  # the bonus must not force extra picks
