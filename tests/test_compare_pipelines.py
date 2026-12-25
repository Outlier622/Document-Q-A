from unittest import TestCase
from unittest.mock import patch
import json

from evaluation.compare_pipelines import BASE, NAME, compare, cost


class PipelineTests(TestCase):
    def test_units_and_distribution(self):
        result = cost([1, 3, 5], 2000)
        self.assertEqual(result["mean_ms"], 3)
        self.assertEqual(result["p50_ms"], 3)
        self.assertAlmostEqual(result["p95_ms"], 4.8)
        self.assertEqual(result["build_plus_queries_s"], 2.009)

    def test_invalid_times(self):
        for times in ([], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                cost(times, 1)

    def replay(self, times):
        summary = dict(chunk_sha256="same", config={}, metrics={})
        runs = {name: (summary, {"q": {"latency_ms": 999}}) for name in (BASE, NAME)}
        data = dict(chunk_sha256="same", timings=times, index_total_ms=20)
        with patch("evaluation.compare_pipelines.check_runs", return_value=runs), \
                patch("evaluation.compare_pipelines.CONTRASTS", ()), \
                patch("pathlib.Path.read_bytes", return_value=json.dumps(data).encode()):
            return compare()["pipelines"]

    def test_use_live_totals_instead_of_replay_stage_times(self):
        rows = self.replay({"q": {BASE: 10, NAME: 80}})
        self.assertEqual(rows[NAME]["cost"]["mean_ms"], 80)
        self.assertEqual(rows[BASE]["cost"]["mean_ms"], 10)

    def test_invalid_pairings(self):
        for times in ({"q": {BASE: 10, NAME: 5}}, {"other": {BASE: 1, NAME: 2}}):
            with self.assertRaises(ValueError):
                self.replay(times)
