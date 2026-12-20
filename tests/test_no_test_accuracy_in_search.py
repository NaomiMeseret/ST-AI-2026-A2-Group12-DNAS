"""Ensure the post-search test-accuracy reader stays out of search code."""
from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SEARCH_ROOTS = (ROOT / "src", ROOT / "experiments")
FORBIDDEN_MODULE = "analysis.test_accuracy"


def _imports_reader(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        return [f"could not inspect {path}: {exc}"]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == FORBIDDEN_MODULE or alias.name.startswith(FORBIDDEN_MODULE + ".") for alias in node.names):
                found.append(f"{path}:{node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == FORBIDDEN_MODULE or module.startswith(FORBIDDEN_MODULE + "."):
                found.append(f"{path}:{node.lineno}")
    return found


class TestAccuracyIsolationTests(unittest.TestCase):
    def test_search_and_runner_code_does_not_import_test_accuracy_reader(self):
        violations = []
        for root in SEARCH_ROOTS:
            for path in root.rglob("*.py"):
                violations.extend(_imports_reader(path))
        self.assertEqual(violations, [], "test-accuracy reader imported by search code: " + ", ".join(violations))


if __name__ == "__main__":
    unittest.main()
