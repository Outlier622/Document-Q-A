from unittest import TestCase

from evaluation.compare_rerankers import KEYS, describe, paired, validate


def sample(a, b, doc="paper"):
    ids = list(range(10))

    def entry(value):
        return dict(ranked=ids, logits=[0.]*10, ms=[2., 3.],
                    metrics={**dict.fromkeys(KEYS, value), "hit@10": 1})

    return dict(document_id=doc, candidates=ids, pretrained=entry(a), finetuned=entry(b))


class PairedTests(TestCase):
    def test_hit_transitions(self):
        result = describe([sample(0, 1), sample(1, 0), sample(1, 1), sample(0, 1)])
        self.assertEqual(result["hit_changes"], {"gained": 2, "lost": 1, "both": 1})
        self.assertEqual(result["finetuned"]["hit@5"], .75)

    def test_paper_is_sampling_unit(self):
        stats = paired([sample(0, 1)] * 15)
        self.assertEqual(stats["hit@5"]["p"], 1)
        self.assertEqual(stats["hit@5"]["lower"], 1)

    def test_zero_differences(self):
        stats = paired([sample(0, 0), sample(1, 1, "other")])
        self.assertEqual(stats["ndcg@5"]["holm_p"], 1)
        self.assertEqual(stats["mrr@5"]["delta"], 0)

    def test_checks_rank_order_and_latency(self):
        validate(sample(0, 1))
        for key, value in (("ranked", list(reversed(range(10)))), ("ms", [0, 1]),
                           ("logits", [float("nan")]*10)):
            row = sample(0, 1)
            row["pretrained"][key] = value
            with self.assertRaises(ValueError):
                validate(row)
