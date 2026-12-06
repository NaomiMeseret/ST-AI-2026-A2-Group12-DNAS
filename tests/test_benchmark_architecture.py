"""Tests for NAS-Bench-201 architecture string conversion."""
import unittest

import numpy as np

from src.benchmark import arch_to_benchmark_string


class ArchitectureStringTests(unittest.TestCase):
    def test_known_architecture_has_expected_benchmark_string(self) -> None:
        arch = (0, 1, 2, 3, 4, 0)
        expected = (
            "|none~0|+|skip_connect~0|nor_conv_1x1~1|"
            "+|nor_conv_3x3~0|avg_pool_3x3~1|none~2|"
        )
        self.assertEqual(arch_to_benchmark_string(arch), expected)

    def test_all_five_operation_codes_map_to_benchmark_names(self) -> None:
        operation_names = (
            "none",
            "skip_connect",
            "nor_conv_1x1",
            "nor_conv_3x3",
            "avg_pool_3x3",
        )
        for code, name in enumerate(operation_names):
            with self.subTest(code=code):
                expected = (
                    f"|{name}~0|+|{name}~0|{name}~1|"
                    f"+|{name}~0|{name}~1|{name}~2|"
                )
                self.assertEqual(arch_to_benchmark_string((code,) * 6), expected)

    def test_invalid_architectures_are_rejected(self) -> None:
        invalid_architectures = (
            (0, 1, 2, 3, 4),
            (0, 1, 2, 3, 4, 5),
            (0, 1, 2, 3, 4, 2.0),
            (0, 1, 2, 3, 4, True),
            None,
        )
        for arch in invalid_architectures:
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError):
                    arch_to_benchmark_string(arch)

    def test_numpy_integer_architecture_is_accepted(self) -> None:
        arch = np.array([0, 1, 2, 3, 4, 0], dtype=np.int64)
        self.assertTrue(arch_to_benchmark_string(arch).startswith("|none~0|"))


if __name__ == "__main__":
    unittest.main()
