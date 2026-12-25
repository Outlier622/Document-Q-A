from unittest import TestCase

from app.services.abstention import gate
from app.services.answer_verification import verify_answer
from app.services.evidence_locations import location


class LocationTests(TestCase):
    def setUp(self):
        self.raw = "Header\n\nCosts fell. Revenue was 42 million."
        self.source = dict(excerpt_id=1, text=self.raw, metadata=dict(
            document_id="a", chunk_id="a:c30", source="reports/sample.pdf",
            start_index=30, page=7, paragraphs=[
                dict(start=0, end=6, paragraph=2, paragraph_id="a:p7:b2"),
                dict(start=8, end=len(self.raw), paragraph=3, paragraph_id="a:p7:b3",
                     section="Results")]))

    def test_sentence_in_second_paragraph(self):
        answer = "Revenue was 42 million."
        match = verify_answer(answer, [self.source])["claims"][0]["matches"][0]
        self.assertEqual(match["quote"], answer)
        self.assertEqual(match["page_start"], 30 + self.raw.index("Revenue"))
        self.assertEqual(match["page_end"], 30 + len(self.raw))
        self.assertEqual(match["filename"], "sample.pdf")
        self.assertEqual(match["precision"], "paragraph")
        self.assertEqual([p["paragraph_id"] for p in match["paragraphs"]], ["a:p7:b3"])
        self.assertEqual(match["paragraphs"][0]["section"], "Results")

    def test_span_clipped_to_paragraphs(self):
        match = location(self.source, 2, 13, "literal")
        self.assertEqual([p["quote"] for p in match["paragraphs"]], ["ader", "Costs"])
        self.assertEqual([p["page_start"] for p in match["paragraphs"]], [32, 38])

    def test_overlap_dedup_and_distinct_docs(self):
        text = "Revenue was 42 million."
        def overlapping(uid):
            return dict(text=text, metadata=dict(document_id=uid, page=7,
                        start_index=30 + self.raw.index("Revenue")))
        report = verify_answer(text, [self.source, overlapping("a"), overlapping("b")])
        self.assertEqual([m["document_id"] for m in report["claims"][0]["matches"]], ["a", "b"])

    def test_legacy_and_invalid_spans(self):
        old = dict(text="old", metadata=dict(page=2, paragraphs=[dict(start=0, end=7, paragraph=3)]))
        self.assertEqual(location(old, 0, 3, "literal")["precision"], "page")
        old["metadata"] = {}
        result = location(old, 0, 3, "literal")
        self.assertEqual(result["precision"], "excerpt")
        self.assertIsNone(result["page_start"])
        self.assertIsNone(result["page"])
        self.assertFalse(result["paragraphs"])

    def test_paraphrase_is_not_reported_as_literal(self):
        text = "Orion revenue was 42 million in 2024."
        _, report = gate("Revenue?", "In 2024 Orion revenue was 42 million.", [dict(text=text)])
        match = report["claims"][0]["matches"][0]
        self.assertEqual(match["match_type"], "paraphrase")
        self.assertEqual(match["quote"], text)

    def test_chinese_normalization_preserves_original_positions(self):
        text = "背景。营收为４２万元。其他信息。"
        result = verify_answer("营收为42万元", [dict(text=text)])
        match = result["claims"][0]["matches"][0]
        self.assertEqual(text[match["chunk_start"]:match["chunk_end"]], "营收为４２万元")

    def test_equation_cites_each_operand(self):
        report = verify_answer("99 million - 42 million = 57 million",
                               [self.source, dict(text="99 million", citation="D2E1")])
        first, second = report["claims"][0]["matches"]
        self.assertEqual(first["citation"], "D2E1")
        self.assertEqual(second["operand_index"], 2)
        self.assertEqual(second["paragraphs"][0]["paragraph"], 3)
