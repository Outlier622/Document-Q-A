from unittest import TestCase

from app.agents.library import Analysis, AnalysisRequest, Finding, validated_answer
from app.services.abstention import gate


class EvidenceGateTests(TestCase):
    def setUp(self):
        self.sources = [dict(text="Orion revenue was 42 million in 2024.", metadata={"page": 2})]

    def test_supported_paraphrase(self):
        answer = "In 2024 Orion revenue was 42 million."
        result, report = gate("Revenue?", answer, self.sources)
        self.assertFalse(report["abstained"])
        self.assertEqual(result, answer)

    def test_block_no_sources_and_weak_results(self):
        for sources in ([], [dict(text="42 million", metadata={"relevance_logit": -2})]):
            answer, report = gate("营收是多少？", "42 million", sources)
            self.assertTrue(report["abstained"])
            self.assertIn("证据不足", answer)
            self.assertNotIn("42 million", str(report))

    def test_wrong_year_even_with_exact_quote(self):
        _, report = gate("2025 revenue?", self.sources[0]["text"], self.sources)
        self.assertIn("missing_year", report["reasons"])

    def test_block_unrelated_or_invented_claims(self):
        for draft in ["Orion revenue was 45 million", "Orion revenue was 42 billion",
                      "Orion revenue was not 42 million", "Employees toured Japan",
                      "Revenue was 42 million [D9E2]"]:
            answer, report = gate("Revenue?", draft, self.sources)
            self.assertTrue(report["abstained"], draft)
            self.assertNotIn(draft, str(report) + answer)
            self.assertEqual(report["claims"], [])

    def test_partial_answer_does_not_leak_untrusted_text(self):
        req = AnalysisRequest(session_id="s", document_ids=["a", "b"], query="Compare revenue")
        evidence = dict(document_sources=[
            dict(citation="D1E1", label="D1", text="42 million"),
            dict(citation="D2E1", label="D2", text="99 million")])
        draft = Analysis(findings=[
            Finding(document="D1", finding="42 million", citations=["D1E1"]),
            Finding(document="D2", finding="777 million", citations=["D2E1"])],
            conclusion="untrusted conclusion", citations=["D1E1", "D2E1"])
        result = validated_answer(req, evidence, draft)
        self.assertTrue(result["abstained"])
        self.assertIn("42 million", result["answer"])
        self.assertNotIn("777 million", str(result))
        self.assertNotIn("untrusted conclusion", str(result))
        self.assertEqual(result["unsupported_documents"], ["D2"])

    def test_missing_year_in_one_pdf(self):
        req = AnalysisRequest(session_id="s", document_ids=["a", "b"], query="2025 revenue")
        evidence = dict(document_sources=[
            dict(citation="D1E1", label="D1", text="2025 revenue was 42 million"),
            dict(citation="D2E1", label="D2", text="2024 revenue was 99 million")])
        draft = Analysis(findings=[
            Finding(document="D1", finding="42 million", citations=["D1E1"]),
            Finding(document="D2", finding="99 million", citations=["D2E1"])],
            conclusion="99 million - 42 million = 57 million", citations=["D1E1", "D2E1"])
        result = validated_answer(req, evidence, draft)
        self.assertEqual(result["unsupported_documents"], ["D2"])
        self.assertNotIn("99 million", result["answer"])
        self.assertIn("missing_year", result["verification"]["reasons"])
