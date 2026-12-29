#!/usr/bin/env python3
"""DocHop: multi-hop retrieval over your documents, no embeddings.

Clean-room implementation of the SAG2 idea (arXiv:2610.22588): a SQLite
lexical index is the only persistent structure, BM25 finds candidates, a
decision scorer picks passages that carry answer-chain facts, and terms
activated from those passages pull in the next hop. The paper uses a
decision model; here the scorer is a local heuristic, so it runs anywhere
with no API key.
"""
import argparse, json, math, os, re, sqlite3, sys, time
from collections import Counter, defaultdict

STOP = set("a an the and or of to in on for with by is are was were be been being "
           "what which who whom whose when where why how did does do done at from as "
           "it its this that these those i you he she they we".split())
WORD = re.compile(r"[a-z0-9][a-z0-9\-']*")
ENTITY = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z][a-z]{2,}|[A-Z]{2,})\b")
NUMBER = re.compile(r"\b\d[\d,]*\.?\d*\s*(?:%|million|billion|crore|lakh|km|kg|years?|months?)?\b")


def tokens(text, drop_stop=True):
    out = WORD.findall(text.lower())
    return [t for t in out if t not in STOP] if drop_stop else out


def chunk_text(text, max_chars=700):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    for p in paras:  # one passage per paragraph; split only if very long
        if len(p) <= max_chars:
            chunks.append(p)
            continue
        buf = ""
        for s in re.split(r"(?<=[.!?])\s+", p):
            if len(buf) + len(s) > max_chars and buf:
                chunks.append(buf); buf = s
            else:
                buf = (buf + " " + s).strip()
        if buf:
            chunks.append(buf)
    return chunks


class Index:
    """SQLite passage store + in-memory BM25 over its lexical postings."""

    def __init__(self, db_path=":memory:"):
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS passages "
                        "(id INTEGER PRIMARY KEY, doc TEXT, idx INTEGER, text TEXT)")
        self.passages = []          # dicts: id, doc, idx, text, tf, len
        self.df = Counter()
        self.avg_len = 0.0

    def add_document(self, doc, text, max_chars=700):
        for i, chunk in enumerate(chunk_text(text, max_chars)):
            cur = self.db.execute("INSERT INTO passages(doc,idx,text) VALUES(?,?,?)",
                                  (doc, i, chunk))
            self._register(cur.lastrowid, doc, i, chunk)
        self.db.commit()
        self._finish()

    def _register(self, pid, doc, idx, text):
        tf = Counter(tokens(text))
        self.passages.append({"id": pid, "doc": doc, "idx": idx, "text": text,
                              "tf": tf, "len": max(1, sum(tf.values()))})
        for t in tf:
            self.df[t] += 1

    def _finish(self):
        if self.passages:
            self.avg_len = sum(p["len"] for p in self.passages) / len(self.passages)

    def load(self):
        self.passages, self.df = [], Counter()
        for pid, doc, idx, text in self.db.execute(
                "SELECT id,doc,idx,text FROM passages ORDER BY id"):
            self._register(pid, doc, idx, text)
        self._finish()
        return self

    def idf(self, term):
        n, df = len(self.passages), self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5)) if df else 0.0

    def bm25(self, query_terms, exclude=(), limit=100):
        q = Counter(query_terms)
        scored = []
        for p in self.passages:
            if p["id"] in exclude:
                continue
            s = 0.0
            for t, qc in q.items():
                f = p["tf"].get(t, 0)
                if not f:
                    continue
                denom = f + 1.5 * (0.25 + 0.75 * p["len"] / max(1.0, self.avg_len))
                s += self.idf(t) * (f * 2.5 / denom) * (1 + 0.1 * (qc - 1))
            if s > 0:
                scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        return scored[:limit]

    def stats(self):
        return {"passages": len(self.passages), "terms": len(self.df),
                "docs": len({p["doc"] for p in self.passages})}


def decision_score(question_terms, passage, selected_texts):
    """Heuristic stand-in for SAG2's decision model.

    Scores whether a passage supplies an answer-chain fact: coverage of
    question terms, named entities / numbers / dates it introduces, and
    novelty against what is already selected.
    """
    text = passage["text"]
    ptoks = set(passage["tf"])
    cover = len(set(question_terms) & ptoks) / max(1, len(set(question_terms)))
    entities = {e.lower() for e in ENTITY.findall(text)}
    numbers = NUMBER.findall(text)
    seen = set()
    for t in selected_texts:
        seen |= set(tokens(t))
    novel = len(ptoks - seen) / max(1, len(ptoks))
    bridge = 0.0
    if selected_texts:  # shares an entity with already-selected evidence
        sel_entities = set()
        for t in selected_texts:
            sel_entities |= {e.lower() for e in ENTITY.findall(t)}
        bridge = 1.0 if entities & sel_entities else 0.0
    parts = {"coverage": round(cover, 3), "entities": min(1.0, len(entities) / 4),
             "numbers": min(1.0, len(numbers) / 2), "novelty": round(novel, 3),
             "bridge": bridge}
    relevance = 1.0 if (cover > 0 or bridge) else 0.25
    score = (0.50 * cover + 0.08 * parts["entities"] + 0.05 * parts["numbers"]
             + 0.15 * novel * relevance + 0.22 * bridge)
    return round(score, 4), parts


def activated_terms(index, passage, question_terms, limit=8):
    """Rare, informative terms from a seed passage: the next hop's query."""
    entity_terms = set()
    for e in ENTITY.findall(passage["text"]):
        entity_terms |= set(tokens(e))
    cands = []
    for t, f in passage["tf"].items():
        if t in question_terms or len(t) < 3 or t.isdigit():
            continue
        boost = 3.0 if t in entity_terms else 1.0
        cands.append((boost * index.idf(t) * (1 + math.log(f)), t))
    cands.sort(reverse=True)
    return [t for _, t in cands[:limit]]


def ask(index, question, rounds=2, topk=10, threshold=0.12, terms_per_round=8):
    q_terms = tokens(question)
    t0 = time.time()
    pool, visited, timeline = {}, set(), []

    def consider(cands, rnd, via):
        new = []
        for bm, p in cands:
            if p["id"] in visited:
                continue
            visited.add(p["id"])
            sel_texts = [e["text"] for e in pool.values() if e["selected"]]
            ds, parts = decision_score(q_terms, p, sel_texts)
            entry = {"id": p["id"], "doc": p["doc"], "idx": p["idx"], "text": p["text"],
                     "bm25": round(bm, 3), "decision": ds, "parts": parts,
                     "round": rnd, "via": via, "selected": False, "activated": []}
            pool[p["id"]] = entry
            new.append(entry)
        timeline.append({"round": rnd, "via": via, "candidates": len(new),
                         "ids": [e["id"] for e in new]})
        return new

    consider(index.bm25(q_terms, limit=60), 0, "question")
    for rnd in range(1, rounds + 1):
        ranked = sorted(pool.values(), key=lambda e: -(e["decision"] + 0.05 * e["bm25"]))
        seeds = [e for e in ranked if e["decision"] >= threshold][:5] or ranked[:3]
        for e in seeds:
            e["selected"] = True
        queries = []
        for e in seeds:
            p = next(x for x in index.passages if x["id"] == e["id"])
            terms = activated_terms(index, p, set(q_terms), terms_per_round)
            e["activated"] = terms
            queries.append((e, terms))
        got = 0
        for e, terms in queries:
            if not terms:
                continue
            new = consider(index.bm25(terms, exclude=visited, limit=25), rnd,
                           f"terms from {e['doc']}#{e['idx']}: {', '.join(terms[:4])}")
            got += len(new)
        if not got:
            break

    # Greedy rescoring against shared selected context (SAG2 rescores the
    # accumulated pool): each pick updates novelty/bridge for the rest.
    max_bm = max((e["bm25"] for e in pool.values()), default=1) or 1
    evidence, remaining = [], list(pool.values())
    while remaining and len(evidence) < topk:
        sel_texts = [e["text"] for e in evidence]
        for e in remaining:
            p = next(x for x in index.passages if x["id"] == e["id"])
            ds, parts = decision_score(q_terms, p, sel_texts)
            e["decision"], e["parts"] = ds, parts
            e["final"] = round(0.62 * ds + 0.38 * (e["bm25"] / max_bm), 4)
        best = max(remaining, key=lambda e: e["final"])
        best["selected"] = True
        evidence.append(best)
        remaining.remove(best)
    return {"question": question, "evidence": evidence, "timeline": timeline,
            "pool_size": len(pool), "ms": round((time.time() - t0) * 1000, 1)}


def bm25_only(index, question, topk=10):
    out = []
    for bm, p in index.bm25(tokens(question), limit=topk):
        ds, parts = decision_score(tokens(question), p, [])
        out.append({"id": p["id"], "doc": p["doc"], "idx": p["idx"], "text": p["text"],
                    "bm25": round(bm, 3), "decision": ds, "parts": parts,
                    "round": 0, "via": "question", "selected": True, "activated": []})
    return out


def answer_draft(result):
    """Extractive draft: best sentence per evidence passage, cited."""
    q = set(tokens(result["question"]))
    lines = []
    for e in result["evidence"][:6]:
        sents = re.split(r"(?<=[.!?])\s+", e["text"].replace("\n", " "))
        best = max(sents, key=lambda s: len(q & set(tokens(s))) + 0.01 * len(s))
        lines.append(f"{best.strip()} [{e['doc']}#{e['idx']}]")
    return "\n".join(lines)


def to_markdown(result):
    out = [f"# DocHop evidence pack", "", f"**Question:** {result['question']}", "",
           "## Answer draft (extractive, cited)", "", answer_draft(result), "",
           "## Evidence chain", ""]
    for e in result["evidence"]:
        out.append(f"### [{e['doc']}#{e['idx']}] hop {e['round']} · decision {e['decision']} · BM25 {e['bm25']}")
        out.append(f"_via {e['via']}_")
        out.append("")
        out.append(e["text"])
        out.append("")
    return "\n".join(out)


def index_folder(folder, db_path=":memory:"):
    idx = Index(db_path)
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            if name.lower().endswith((".txt", ".md")):
                path = os.path.join(root, name)
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    idx.add_document(os.path.relpath(path, folder), fh.read())
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dochop", description=__doc__)
    ap.add_argument("folder", help="folder of .txt/.md documents")
    ap.add_argument("question")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--format", choices=["md", "json"], default="md")
    ap.add_argument("--db", help="persist the SQLite index at this path")
    ap.add_argument("--out", help="write output to this file")
    a = ap.parse_args(argv)
    if a.db and os.path.exists(a.db):
        idx = Index(a.db).load()
        if not idx.passages:
            idx = index_folder(a.folder, a.db)
    else:
        idx = index_folder(a.folder, a.db or ":memory:")
    if not idx.passages:
        print("no .txt/.md documents found", file=sys.stderr)
        return 2
    result = ask(idx, a.question, rounds=a.rounds, topk=a.topk)
    text = (json.dumps(result, indent=2) if a.format == "json" else to_markdown(result))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {a.out} ({idx.stats()}, {result['ms']} ms)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
