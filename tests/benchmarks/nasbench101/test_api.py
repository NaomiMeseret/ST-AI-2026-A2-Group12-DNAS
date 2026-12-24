import tempfile
import unittest
from pathlib import Path

from src.benchmarks.nasbench101.api import load_api


class DatasetPathTests(unittest.TestCase):
    def test_missing_dataset_is_clear(self):
        with self.assertRaises(FileNotFoundError):
            load_api("data/nasbench101/missing.tfrecord")

    def test_truncated_file_is_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.tfrecord"
            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "TFRecord"):
                load_api(path)
