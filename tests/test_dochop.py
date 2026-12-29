import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dochop import (Index, ask, bm25_only, chunk_text, decision_score,
                    index_folder, to_markdown, tokens)

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestDocHop(unittest.TestCase):
    def setUp(self):
        self.idx = index_folder(os.path.join(ROOT, "fixtures", "corpus"))

    def test_chunking_splits_paragraphs(self):
        self.assertEqual(len(chunk_text("One para.\n\nTwo para.")), 2)
        self.assertTrue(all(len(c) <= 720 for c in chunk_text("word. " * 400)))

    def test_tokens_drop_stopwords(self):
        self.assertNotIn("the", tokens("the cat and the dog"))

    def test_bm25_ranks_relevant_first(self):
        top = self.idx.bm25(tokens("coral reef frames"), limit=3)
        self.assertTrue(top)
        self.assertIn(top[0][1]["doc"], {"kavya-rao.md", "reefline.md"})

    def test_expansion_finds_second_hop(self):
        q = "Who chairs the trust that funds Kavya Rao's reef project?"
        bm_docs = {e["doc"] for e in bm25_only(self.idx, q, 5)}
        dh = ask(self.idx, q, rounds=2, topk=5)
        dh_docs = {e["doc"] for e in dh["evidence"]}
        self.assertIn("blue-carbon.md", dh_docs)
        self.assertGreaterEqual(len(dh_docs & {"kavya-rao.md", "reefline.md", "blue-carbon.md"}),
                                len(bm_docs & {"kavya-rao.md", "reefline.md", "blue-carbon.md"}))
        self.assertTrue(any(t["round"] >= 1 and t["candidates"] for t in dh["timeline"]))

    def test_decision_score_parts(self):
        p = self.idx.passages[0]
        score, parts = decision_score(tokens("Mira Chen founded"), p, [])
        self.assertGreater(score, 0)
        self.assertEqual(set(parts), {"coverage", "entities", "numbers", "novelty", "bridge"})

    def test_topk_respected(self):
        r = ask(self.idx, "Who founded Northwind Labs?", rounds=2, topk=3)
        self.assertLessEqual(len(r["evidence"]), 3)

    def test_export_has_citations(self):
        r = ask(self.idx, "Who is chief executive of Helios Systems?", rounds=1, topk=5)
        md = to_markdown(r)
        self.assertIn("[helios.md#", md)
        json.dumps(r)  # serialisable

    def test_sqlite_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "idx.db")
            idx = index_folder(os.path.join(ROOT, "fixtures", "corpus"), db)
            n = idx.stats()["passages"]
            idx.db.close()
            again = Index(db).load()
            self.assertEqual(again.stats()["passages"], n)
            self.assertTrue(again.bm25(tokens("Helios revenue")))

    def test_timeline_records_rounds(self):
        r = ask(self.idx, "Who chairs the trust funding the Reefline Project?",
                rounds=2, topk=5)
        self.assertEqual(r["timeline"][0]["round"], 0)
        self.assertGreater(r["pool_size"], len(r["evidence"]))


if __name__ == "__main__":
    unittest.main()
