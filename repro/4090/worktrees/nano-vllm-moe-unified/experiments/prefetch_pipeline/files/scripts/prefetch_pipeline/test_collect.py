"""CPU-only checks for temporal selection, cross-round transfers, and missing rounds."""
import threading
import unittest
from types import SimpleNamespace
from collect import Collector
from plot import demo, validate


class SelectionTests(unittest.TestCase):
    def collector(self):
        c = Collector.__new__(Collector)
        c.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
        c.origin = SimpleNamespace(elapsed_time=lambda event: event)
        c.lock = threading.Condition()
        c.inflight = 0
        c.events = [
            dict(lane='round', kind='round', round_id=1, start=10., end=20.),
            dict(lane='compute', kind='verify', round_id=1, start=12., end=19.),
            # The prior round submitted this transfer; selection must use overlap.
            dict(lane='h2d', kind='expert_transfer', round_id=0, start=8., end=14.),
            dict(lane='h2d', kind='expert_transfer', round_id=1, start=19., end=24.),
            dict(lane='h2d', kind='expert_transfer', round_id=0, start=1., end=9.),
        ]
        return c

    def test_cross_round_transfers_clipped_and_clock_rebased(self):
        result = self.collector().finish(0)
        transfer = [e for e in result['events'] if e['lane']=='h2d']
        self.assertEqual([(e['start_ms'], e['end_ms'], e['clipped']) for e in transfer],
                         [(0., 4., True), (9., 10., True)])
        self.assertEqual(result['duration_ms'], 10.)
        self.assertEqual(result['raw_events'][0]['start_ms'], 10.)

    def test_missing_round_errors_instead_of_substituting(self):
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            self.collector().finish(3)

    def test_host_interval_shares_selected_round_origin(self):
        c = self.collector()
        c.host_origin = 100.
        c.events.append(dict(lane='cpu', kind='cpu_work', round_id=1,
                             host_start=100.011, host_end=100.017, stream_id=7))
        row = next(e for e in c.finish(0)['events'] if e['lane']=='cpu')
        self.assertAlmostEqual(row['start_ms'], 1.)
        self.assertAlmostEqual(row['end_ms'], 7.)

    def test_demo_uses_production_schema(self):
        validate(demo())
        data = demo()
        data['cases'][0]['events'][0]['end_ms'] = 10000
        with self.assertRaises(ValueError):
            validate(data)


if __name__ == '__main__':
    unittest.main()
