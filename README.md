# DocHop

Multi-hop answers from your documents. No embeddings, no vector DB, no API keys.

![DocHop](docs/screenshot.png)

**Try it:** https://amanvicky.github.io/dochop/

Some questions can't be answered from one passage. "Who chairs the trust that funds Kavya Rao's reef project?" needs three facts chained across three documents, and plain keyword search ranks the third document low because the question never mentions it.

DocHop hops: BM25 finds seed passages, a decision scorer picks the ones carrying answer-chain facts, terms from those passages (entity names first) retrieve the next hop, and the pool is rescored against the evidence picked so far. You get the chain, a graph of how it was found, and a cited answer pack you can export.

## Paper

Built from [SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and Decision Models](https://arxiv.org/abs/2610.22588) (Wu, Liang, Li, Oct 2026). SAG2's only persistent structure is a SQLite lexical index built with no LLM; a decision model scores candidates, terms activated from top passages pull in unvisited ones through the passage–term hypergraph implicit in the index. They report Recall@10 of 86.62 / 97.43 / 99.00 on MuSiQue / 2WikiMultiHopQA / HotpotQA subsets.

| SAG2 | DocHop |
|---|---|
| SQLite lexical index, no embeddings | same (CLI uses real SQLite; web app mirrors it in memory) |
| BM25 candidates | same |
| Decision model scores answer-chain facts | local heuristic scorer: question coverage, entities, numbers, novelty, entity bridge to selected evidence |
| Term activation, up to 2 expansion rounds | same, rounds configurable 0–3 |
| Rescore accumulated pool | greedy rescoring against shared selected context |

The heuristic scorer is the honest simplification. It needs no key and runs offline, and it will miss semantic matches a decision model catches.

## Use the web app

Open the demo, load the sample corpus (or paste/upload your own .txt/.md/.json — documents stay in your browser), ask a question, watch the hop timeline. Export the evidence pack as Markdown/JSON, or copy a share link.

## Use the CLI

```bash
python3 dochop.py fixtures/corpus "Who chairs the trust that funds Kavya Rao's reef project?"
python3 dochop.py ~/notes "which vendor did the company we acquired use?" --rounds 3 --format json --out pack.json
python3 dochop.py ~/notes "..." --db index.db   # persist the SQLite index
```

Zero dependencies, Python 3.9+ standard library only.

## Benchmark

Synthetic fixture, hand-made: 9 documents, 27 passages, 5 questions with known gold documents (`python3 bench.py`).

| Method | Doc recall @5 | All gold found | Doc recall @10 |
|---|---|---|---|
| BM25 only | 86.7% | 3/5 | 93.3% |
| DocHop | 93.3% | 4/5 | 100% |

Toy data, so treat it as a smoke test of the hopping mechanism, not a quality claim. The paper's numbers above are on real benchmarks with a trained decision model.

## Limits

- Lexical only: synonyms and paraphrase with no shared terms won't hop.
- The answer draft is extractive — best sentence per evidence passage, cited. It is not a generated answer; read the chain.
- Heuristic decision scoring can pick confident-looking wrong seeds; the timeline shows every hop so you can see where it went.
- Web corpus lives in localStorage; very large corpora belong in the CLI with a persisted SQLite index.

## Tests

```bash
python3 -m unittest discover -s tests
python3 bench.py
```

MIT licence. Issues welcome, especially questions where the hop goes wrong — include the corpus shape and the timeline.

## Source paper

[SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and Decision Models](https://arxiv.org/abs/2610.22588) — Yuchao Wu, XingCheng Liang, Guanxian Li, arXiv:2610.22588. See [PAPER.md](PAPER.md). Clean-room build; simplifications stated above.
