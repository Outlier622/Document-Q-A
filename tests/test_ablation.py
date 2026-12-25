from copy import deepcopy
from unittest import TestCase

from evaluation.ablate_negatives import matched
from evaluation.compare_ablation import check_arms


def examples():
    return [dict(question_id=q, document_id="d", query=q, passage_id=f"{q}-{i}-{k}",
                 label=int(k=="positive"), split="train",
                 **({} if k=="positive" else {"negative_type": k}))
            for q in ("q1","q2") for i in range(3) for k in ("positive","random","hard")]


class AblationTests(TestCase):
    def test_fixed_substitution(self):
        arms = matched(examples())
        self.assertEqual(arms, matched(examples()))
        self.assertEqual(check_arms(arms)["replaced"], 3)
        self.assertEqual(len(arms["random"]), 12)

    def test_no_unmatched_fallback(self):
        rows = [r for r in examples() if r["question_id"] != "q2" or r.get("negative_type") != "hard"]
        self.assertEqual(check_arms(matched(rows))["queries"], 1)

    def test_changed_positive_and_missing_rows(self):
        arms = matched(examples())
        arms["mixed"][0] = deepcopy(arms["mixed"][0])
        arms["mixed"][0]["passage_id"] = "different"
        with self.assertRaises(ValueError):
            check_arms(arms)
        arms = matched(examples())
        arms["random"].pop()
        with self.assertRaises(ValueError):
            check_arms(arms)

    def test_wrong_split(self):
        rows = examples()
        rows[0]["split"] = "dev"
        with self.assertRaises(ValueError):
            matched(rows)
