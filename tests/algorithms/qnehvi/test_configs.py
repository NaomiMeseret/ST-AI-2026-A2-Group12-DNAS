import json
import unittest
from pathlib import Path


class TestQNEHVIConfigs(unittest.TestCase):
    def test_all_mock_and_real_configs_parse(self):
        paths = sorted(Path("configs/qnehvi").rglob("*.json"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            data = json.loads(path.read_text())
            self.assertIn(data["benchmark"], {"nasbench101", "nasbench201", "nasbench301", "evoxbench"})
            self.assertEqual(data["budgets"] if "budgets" in data else None,
                             [100, 1000, 5000] if data.get("mode") == "real" else None)
            if data["mode"] == "mock":
                self.assertEqual(len(data["mock_bounds"]), 2)
            else:
                self.assertEqual(len(data["seeds"]), 30)


if __name__ == "__main__": unittest.main()
