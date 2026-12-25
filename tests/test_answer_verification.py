from unittest import TestCase
from types import SimpleNamespace

from app.services.answer_verification import verify_answer, verify_analysis


class VerificationTests(TestCase):
    def setUp(self):
        self.a = dict(citation="D1E1", text="Revenue was 42 million.", metadata={"page": 7})
        self.b = dict(citation="D2E1", text="Revenue was 99 million.", metadata={"page": 1})

    def test_exact_and_unsupported(self):
        r = verify_answer("Revenue was 42 million. Costs were 75 million.", [self.a])
        self.assertEqual(r["flagged"], 1)
        self.assertEqual(r["claims"][0]["matches"][0]["page"], 7)
        self.assertIn("75million", r["claims"][1]["unmatched_values"])

    def test_wrong_citation_or_unit(self):
        for claim in ["99 million [D1E1]", "42 billion", "42 million [D3E1]", "-42 million"]:
            self.assertEqual(verify_answer(claim, [self.a, self.b])["status"], "needs_review")

    def test_negation(self):
        report = verify_answer("approved", [dict(text="The budget was not approved.")])
        self.assertEqual(report["flagged"], 1)

    def test_arithmetic(self):
        for equation in ["99 million - 42 million = 56 million",
                         "99 million - 42 billion = 57 million",
                         "99 million - 41 million = 58 million"]:
            self.assertEqual(verify_answer(equation, [self.a, self.b])["flagged"], 1)
        result = verify_answer("99 million - 42 million = 57 million", [self.a, self.b])
        self.assertEqual(result["status"], "calculation_checked")
        self.assertEqual(result["claims"][0]["computed"], "57")

    def test_chinese_and_missing(self):
        self.assertEqual(verify_answer("营收为42万元。", [dict(text="营收为42万元。")])["flagged"], 0)
        self.assertEqual(verify_answer("营收为42亿元。", [dict(text="营收为42万元。")])["flagged"], 1)
        self.assertEqual(verify_answer("42 million", [])["status"], "needs_review")

    def test_scope_of_finding(self):
        finding = SimpleNamespace(document="D1", citations=["D1E1"], finding="99 million")
        analysis = SimpleNamespace(findings=[finding])
        report = verify_analysis(analysis, {"D1E1": self.a, "D2E1": self.b}, ["D2"])
        self.assertEqual(report["flagged"], 1)
