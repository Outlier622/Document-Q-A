import unittest

from app.services.query_rewrite import document_query, rewrite, rewrite_tasks


class RewriteTests(unittest.TestCase):
    def test_chained_followups(self):
        history = [dict(document_id="a", query=q) for q in
                   ["请问甲公司2023年的营收是多少？", "那2024年呢？"]]
        history.append(dict(document_id="b", query="乙公司2021年成本"))
        self.assertEqual(document_query("净利润呢？", history, "a"), "甲公司2024年的净利润是多少？")

    def test_no_shared_answers(self):
        history = [dict(document_id="a", query="2023 revenue", answer="secret"),
                   dict(document_id=None, query="2024 costs")]
        self.assertEqual(document_query("And 2025?", history, "a"), "2025 revenue")
        self.assertEqual(document_query("And 2025?", history, "b"), "And 2025?")

    def test_preserve_ambiguous_and_independent(self):
        self.assertEqual(rewrite("2025?", "Compare 2023 and 2024"), "2025?")
        self.assertEqual(rewrite("List costs", "2023 revenue"), "List costs")
        self.assertEqual(rewrite("Could you tell me the revenue?"), "the revenue?")

    def test_related_clause(self):
        tasks = ["列出甲公司研发费用", "计算同比增幅"]
        self.assertIn("甲公司研发费用", rewrite_tasks(tasks)[1])
        self.assertEqual(tasks[1], "计算同比增幅")
