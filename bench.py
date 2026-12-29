#!/usr/bin/env python3
"""Synthetic multi-hop fixture benchmark: BM25-only vs DocHop.

Hand-made corpus in fixtures/corpus with known gold documents per question.
This measures our heuristic implementation on toy data only; SAG2's paper
numbers (Recall@10 86.62/97.43/99.00 on MuSiQue/2Wiki/HotpotQA subsets)
are theirs, on real benchmarks, with a decision model.
"""
from dochop import Index, ask, bm25_only, index_folder

QUESTIONS = [
    ("Who is the chief executive of the company that acquired the company Mira Chen founded?",
     {"mira-chen.md", "northwind.md", "helios.md"}),
    ("Who chairs the trust that funds Kavya Rao's reef project?",
     {"kavya-rao.md", "reefline.md", "blue-carbon.md"}),
    ("How much revenue did the acquirer of Northwind Labs report in 2025?",
     {"northwind.md", "helios.md"}),
    ("Where did the founder of the Blue Carbon Trust study economics?",
     {"blue-carbon.md", "sana-iqbal.md"}),
    ("Which city hosts the research centre approved by the board of Mira Chen's acquirer?",
     {"mira-chen.md", "northwind.md", "helios.md"}),
]


def recall(found_docs, gold):
    return len(found_docs & gold) / len(gold)


def main():
    idx = index_folder("fixtures/corpus")
    print(f"fixture corpus: {idx.stats()} (synthetic, hand-made)")
    for topk in (5, 10):
        for name, fn in [("bm25-only", lambda q: bm25_only(idx, q, topk)),
                         ("dochop", lambda q: ask(idx, q, rounds=2, topk=topk)["evidence"])]:
            recs, full = [], 0
            for q, gold in QUESTIONS:
                docs = {e["doc"] for e in fn(q)}
                recs.append(recall(docs, gold))
                full += docs >= gold
            print(f"top{topk} {name:10s} doc-recall {sum(recs)/len(recs):.1%}  "
                  f"all-gold-found {full}/{len(QUESTIONS)}")
    for q, gold in QUESTIONS:
        b = {e["doc"] for e in bm25_only(idx, q, 5)}
        d = {e["doc"] for e in ask(idx, q, rounds=2, topk=5)["evidence"]}
        print(f"\nQ: {q}\n  gold {sorted(gold)}\n  bm25 {sorted(b)}\n  dochop {sorted(d)}")


if __name__ == "__main__":
    main()
