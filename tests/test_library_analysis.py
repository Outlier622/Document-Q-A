import unittest
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from app.agents.library import Analysis, AnalysisRequest, Finding, validated_answer
from app.services.library_search import search_library


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.request = AnalysisRequest(session_id="session", document_ids=["a", "b"],
                                       query="compare", top_k=3)
        self.evidence = {"document_sources": [
            dict(label="D1", citation="D1E1"), dict(label="D2", citation="D2E1")]}
        self.analysis = Analysis(findings=[
            Finding(document="D1", finding="one", citations=["D1E1"]),
            Finding(document="D2", finding="two", citations=["D2E1"])],
            conclusion="both", citations=["D1E1", "D2E1"])

    def test_invalid_scope(self):
        for ids in (["a"], ["a", "a"], ["a", "b", "c", "d"]):
            with self.assertRaises(ValidationError):
                AnalysisRequest(session_id="s", document_ids=ids, top_k=3, query="q")

    @patch("app.services.library_search.retrieve_document")
    @patch("app.services.library_search.check_scope", return_value={"a": "f", "b": "f"})
    def test_balanced_global_scores(self, scope, retrieve):
        def hits(*args, document_id):
            scores = [2, 1] if document_id == "a" else [10, 9, 8]
            return [dict(text="text", metadata=dict(reranker="mixed-32", relevance_logit=v))
                    for v in scores]
        retrieve.side_effect = hits
        answer = search_library(self.request)
        self.assertEqual([c["citation"] for c in answer["document_sources"]],
                         ["D2E1", "D2E2", "D1E1"])
        retrieve.side_effect = None
        retrieve.return_value = [dict(text="text", metadata={})] * 2
        answer = search_library(self.request)
        self.assertEqual([c["citation"] for c in answer["document_sources"]],
                         ["D1E1", "D2E1", "D1E2"])

    @patch("app.services.library_search.retrieve_document")
    @patch("app.services.library_search.get_active_session",
           return_value={"documents": [dict(document_id="a", uploaded_filename="file")]})
    def test_validate_all_members_before_first_search(self, session, retrieve):
        with self.assertRaises(HTTPException) as error:
            search_library(self.request)
        self.assertEqual(error.exception.status_code, 404)
        retrieve.assert_not_called()

    def test_missing_evidence_suppresses_conclusion(self):
        self.analysis.findings[1] = Finding(document="D2", finding="", citations=[])
        result = validated_answer(self.request, self.evidence, self.analysis)
        self.assertNotIn("both", result["answer"])
        self.assertEqual(result["missing_documents"], ["D2"])
        self.assertEqual(result["citations"], [])

    def test_reject_unknown_or_misattributed_evidence(self):
        for ref in ("D2E1", "D1E9"):
            self.analysis.findings[0].citations = [ref]
            with self.assertRaises(ValueError):
                validated_answer(self.request, self.evidence, self.analysis)

    def test_conclusion_needs_all_sources(self):
        self.analysis.citations = ["D1E1"]
        with self.assertRaises(ValueError):
            validated_answer(self.request, self.evidence, self.analysis)
