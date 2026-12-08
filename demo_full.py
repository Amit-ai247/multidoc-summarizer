"""Full pipeline demo: Stage 1 (extractive) + Stage 2 (abstractive).

First run downloads a sentence-embedding model (~90 MB) and a summarisation
model (~1.2 GB), then runs on CPU, which takes a while on a laptop.

    python demo_full.py            # TF-IDF + BART
    python demo_full.py --embed    # sentence embeddings + BART  (better Stage 1)
    python demo_full.py --stage1   # Stage 1 only, no model download
"""

import sys
import time

from summarizer.pipeline import summarize_documents
from tests.test_extractive import REPEATED


def main() -> None:
    use_embeddings = "--embed" in sys.argv
    stage1_only = "--stage1" in sys.argv

    if use_embeddings:
        from summarizer.embedders import SentenceTransformerEmbedder

        print("loading sentence embedding model ...")
        embedder = SentenceTransformerEmbedder()
    else:
        from summarizer.embedders import TfidfEmbedder

        embedder = TfidfEmbedder()

    summarizer = None
    if not stage1_only:
        from summarizer.abstractive import BartSummarizer

        print("loading summarisation model (first run downloads it) ...")
        started = time.time()
        summarizer = BartSummarizer()
        print(f"model ready in {time.time() - started:.1f}s")

    started = time.time()
    # The toy input is tiny (under 60 words), so the summary budget must be small
    # too: asking for min_tokens=50 on a 47-word input makes the model pad and ramble.
    result = summarize_documents(
        REPEATED, embedder, summarizer=summarizer, max_sentences=6, sim_threshold=0.5,
        max_tokens=60, min_tokens=15,
    )

    print("\n=== STAGE 1: selected sentences ===")
    for picked in result.selected:
        print(f"  [doc {picked.sentence.doc_id}] ({picked.score:.2f}) {picked.sentence.text}")
    print(f"\n  words after Stage 1: {len(result.extractive_text.split())}")

    if summarizer is not None:
        print("\n=== STAGE 2: abstractive summary ===")
        print(" ", result.summary)
        print(f"\n  words after Stage 2: {len(result.summary.split())}")
    print(f"\ntook {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
