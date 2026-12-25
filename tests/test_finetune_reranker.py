from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from evaluation.finetune_reranker import export_and_verify, run
from evaluation.train_reranker import PairDataset


class FineTuneTests(TestCase):
    def test_existing_model_is_protected(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                run(Path(folder), device="cpu")

    def test_local_export_roundtrip(self):
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

        with TemporaryDirectory() as folder:
            root = Path(folder)
            vocab = root / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nwhy\nyes\n", encoding="utf8")
            tok = BertTokenizerFast(vocab_file=str(vocab))
            model = BertForSequenceClassification(BertConfig(
                vocab_size=len(tok), hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, num_labels=1))
            dev = PairDataset([dict(query="why", passage="yes", label=1)])
            cases = [(["a"], {"p"}, {"a": {"p"}})]
            expected = {k: 1. for k in ("hit@5", "recall@5", "mrr@5", "ndcg@5")}
            result = export_and_verify(model, tok, root / "model", dev, cases, "cpu", expected)
            self.assertTrue(result["identical_weights"])
            self.assertEqual(result["metrics"], expected)
            self.assertTrue((root / "model/model.safetensors").is_file())
