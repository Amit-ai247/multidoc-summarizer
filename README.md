# Multi-Document Summarizer

Summarise several documents about the same event into one text, without repeating
the same fact once per document.

**Live demo:** <PUT_YOUR_RENDER_URL_HERE>
The extractive mode runs with no API key, so the demo is usable immediately.

## The problem

Five articles about one event share most of their content, contradict each other
here and there, and together are far longer than an encoder-decoder model accepts
(BART takes roughly 1024 tokens). Ranking sentences by importance alone fails: the
fact every article repeats wins every slot.

## Two stages

```
documents ─▶ STAGE 1 extractive ─▶ short, important, non-repeating text
               TextRank + MMR
          ─▶ STAGE 2 abstractive ─▶ fluent summary
               BART locally, or a chat model when hosted
```

### Stage 1

```
clean ─▶ split sentences ─▶ filter boilerplate ─▶ embed
      ─▶ cosine similarity graph ─▶ TextRank ─▶ MMR + coverage ─▶ sentences
```

**TextRank** is PageRank over a graph whose nodes are sentences and whose edges are
cosine similarities. A fact repeated across articles forms a dense cluster and
scores highly, which is exactly what should be in the summary. Damping (0.85) is
not cosmetic: it stops a small group absorbing all the score, reconnects isolated
sentences, and prevents the power iteration oscillating forever between two
symmetric nodes.

**MMR** then selects greedily, scoring each candidate as

```
lambda * importance - (1 - lambda) * max similarity to already-selected sentences
```

with a hard veto above a similarity threshold. `max` rather than `mean` is
deliberate: one near-duplicate is enough to reject a candidate.

**Coverage bonus.** Plain MMR removes repetition but does not guarantee that every
document is represented. Once the shared fact is taken, the remaining sentences are
near ties and the first document wins all of them, which turns a multi-document
summariser into a single-document one. A small bonus for documents not yet selected
breaks those ties.

### Stage 2

The selected text is chunked **by tokens** (the model sees subword tokens, so a word
count is the wrong unit) at sentence boundaries, and long input is reduced in rounds:
summarise each chunk, join the summaries, repeat, then summarise once more. The loop
stops if a round fails to shorten the text, so it cannot spin forever.

Generation uses beam search with `no_repeat_ngram_size=3`, because summarisation
models otherwise loop on a phrase.

## Two providers, same interfaces

| | Stage 1 vectors | Stage 2 |
|---|---|---|
| Local | TF-IDF or sentence-transformers | BART (`distilbart-cnn-12-6`) |
| Hosted demo | OpenAI embeddings | OpenAI chat model |

The pipeline takes the embedder and the summariser as arguments, so either pair
works. The hosted demo uses the API pair for one concrete reason: BART's parameters
alone need well over a gigabyte of memory, and a free container has about 512 MB.

## API

| Method | Route | Body | Response |
|---|---|---|---|
| GET | `/health` | none | `{status, server_key_configured, modes}` |
| POST | `/api/summarize` | `{documents: [...], mode, max_sentences}` + optional header `X-OpenAI-Key` | `{summary, selected[], stats}` |

Errors: 401 missing or rejected key (full mode only), 422 invalid or oversized
input, 429 rate limited, 502 upstream failure.

## Run locally

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements-app.txt -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. For the local open-source pipeline instead:

```bash
pip install -r requirements-embed.txt -r requirements-abstractive.txt
python demo_full.py --embed
```

## Tests

```bash
pytest
```

39 tests, all offline: no model download, no API key and no network. A fake
tokenizer and a fake summariser stand in for Hugging Face, so the chunking
arithmetic and the map-reduce loop are tested directly, including a summariser that
refuses to shorten anything (the loop must still terminate).

Coverage: sentence splitting with abbreviations, boilerplate filtering, TextRank on
a hand-built similarity matrix, the redundancy failure of plain top-N, MMR's refusal
of near-duplicates, the coverage bonus, word budgets, token-based chunking, the
map-reduce rounds, and every API guard including rate limits.

## Deployment

Docker, one uvicorn worker (rate-limit counters live in process memory). On a
platform behind a proxy set `TRUST_PROXY=1` so the real visitor IP is used for
per-visitor limits; the global limit caps total spend even if the header is spoofed.
Leaving `OPENAI_API_KEY` unset makes visitors bring their own key.

## Known limitations

- **No evaluation yet.** ROUGE against a benchmark such as Multi-News, and a
  comparison of extractive-only against the two-stage output, are the next step.
  There are deliberately no quality numbers in this README, because none have been
  measured.
- TF-IDF matches words, not meaning, so two phrasings of one fact can both survive.
  Sentence embeddings fix this and are available locally.
- The sentence splitter is rule based and handles common abbreviations, not every
  edge case.
- Boilerplate removal is a keyword list tuned for news-style pages.
- Contradictions between sources are not detected; the summary may carry whichever
  version was selected.
