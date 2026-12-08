"""Run:  python demo_stage1.py   (shows the redundancy problem and the MMR fix)"""
from summarizer.embedders import TfidfEmbedder
from summarizer.extractive import extract
from tests.test_extractive import REPEATED

emb = TfidfEmbedder()
for title, kw in (("PLAIN TOP-3 (no MMR)", dict(use_mmr=False)), ("WITH MMR", dict(use_mmr=True, sim_threshold=0.5))):
    print(f"\n== {title} ==")
    for p in extract(REPEATED, emb, max_sentences=3, **kw):
        print(f"  [doc {p.sentence.doc_id}] ({p.score:.2f}) {p.sentence.text}")
