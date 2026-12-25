import unittest
from unittest.mock import patch

from app.services.decomposition import decompose, retrieve_plan
from app.services.library_search import LibraryRequest


class DecompositionTests(unittest.TestCase):
    def test_simple_question(self):
        query = "How much was spent on research and development?"
        self.assertEqual(decompose(query), [query])

    def test_years_and_metrics(self):
        self.assertEqual(decompose("比较2023年和2024年的营收与净利润"),
                         ["比较2023年的营收", "比较2023年的净利润",
                          "比较2024年的营收", "比较2024年的净利润"])
        self.assertEqual(decompose("Compare revenue and profit in 2024"),
                         ["Compare revenue in 2024", "Compare profit in 2024"])

    def test_clauses_and_budget(self):
        self.assertEqual(len(decompose("列出研发支出，并计算同比增幅")), 2)
        self.assertEqual(decompose("A; B; B"), ["A", "B"])
        query = "a;b;c;d;e"
        self.assertEqual(decompose(query), ["a", "b", "c", query])

    @patch("app.services.decomposition.search_library")
    def test_deduplication_and_scope(self, search):
        req = LibraryRequest(session_id="s", document_ids=["a", "b"], query="x;y", top_k=2)
        def hits(r):
            self.assertEqual(r.document_ids, req.document_ids)
            return dict(document_sources=[dict(label=f"D{i}", document_id=uid, text="same",
                                               metadata={"chunk_id": "shared"})
                                          for i, uid in enumerate(r.document_ids, 1)])
        search.side_effect = hits
        result = retrieve_plan(req, decompose(req.query))
        self.assertEqual([c.args[0].query for c in search.call_args_list], ["x", "y"])
        self.assertEqual(len(result["document_sources"]), 2)
        for task in result["plan"]:
            self.assertEqual(task["excerpts"], ["D1E1", "D2E1"])
