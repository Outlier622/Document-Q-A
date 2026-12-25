from pathlib import Path
from tempfile import TemporaryDirectory
import json
from unittest import TestCase
from unittest.mock import patch

from evaluation.track_reranker import log_export, metrics


class TrackingTests(TestCase):
    def test_metric_names(self):
        row = dict(epoch=2, dev_loss=.5, metrics={"ndcg@5": .4})
        self.assertEqual(metrics(row), {"dev_loss": .5, "ndcg_at_5": .4})

    def test_selected_epoch_is_not_last(self):
        rows = [dict(epoch=i, metrics={"ndcg@5": score})
                for i, score in enumerate([.45, .43], 1)]
        report = dict(history=rows, config=dict(patience=1), best_epoch=1)
        with TemporaryDirectory() as folder, patch("evaluation.track_reranker.record") as record:
            path = Path(folder)
            (path / "results.json").write_text(json.dumps(report), encoding="utf8")
            log_export(path, connection=(None, "1"))
            self.assertEqual(record.call_args.args[6], rows[0])
            self.assertEqual(record.call_args.args[7], path / "best")

    def test_finetune_uses_last_epoch(self):
        rows = [dict(epoch=i, metrics={"ndcg@5": score})
                for i, score in enumerate([.45, .43], 1)]
        report = dict(history=rows, args=dict(epochs=2))
        with TemporaryDirectory() as folder, patch("evaluation.track_reranker.record") as record:
            path = Path(folder)
            (path / "results.json").write_text(json.dumps(report), encoding="utf8")
            log_export(path, connection=(None, "1"))
            self.assertEqual(record.call_args.args[6], rows[-1])
            self.assertEqual(record.call_args.args[7], path)
