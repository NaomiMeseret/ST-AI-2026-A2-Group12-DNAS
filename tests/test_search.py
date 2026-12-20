"""Focused tests for the NSGA-II search loop."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.representation import make_rngs, to_index
from src.search import run_nsga2


class SmallEvaluator:
    def __init__(self):
        self.results = {}
        self.cache_enabled = True
        self.cache_enabled = True

    def evaluate(self, arch):
        arch = tuple(arch)
        if arch not in self.results:
            index = to_index(arch)
            self.results[arch] = (
                (index % 1000) / 1000.0,
                ((index * 37) % 1000) / 1000.0,
            )
        return self.results[arch]

    def is_cached(self, arch):
        return tuple(arch) in self.results

    def n_unique(self):
        return len(self.results)

    def n_trials(self, arch):
        if tuple(arch) not in self.results:
            raise KeyError(arch)
        return 3


class SearchTestLogger:
    def __init__(self):
        self.records = []

    def log(self, record_dict):
        self.records.append(record_dict)


def config(**overrides):
    values = {
        "seed": 12,
        "variant": "main",
        "mu": 4,
        "lam": 4,
        "max_generations": 2,
        "max_unique": 12,
        "max_proposals": 100,
        "pc": 0.9,
        "pm": 1 / 6,
        "mutation_enabled": True,
        "genotype_aware_selection": False,
    }
    values.update(overrides)
    return values


class SearchLoopTests(unittest.TestCase):
    def run_search(self, cfg=None, seed=12):
        evaluator = SmallEvaluator()
        logger = SearchTestLogger()
        result = run_nsga2(cfg or config(), evaluator, make_rngs(seed), logger)
        return result, evaluator, logger

    def test_logs_initial_generation_and_final_record(self):
        result, evaluator, logger = self.run_search()
        header, initial, *remaining = logger.records
        final = remaining[-1]
        generations = [initial, *[r for r in remaining[:-1]]]

        self.assertEqual(set(header), {
            "seed", "variant", "config", "commit", "tested_commit",
            "genotype_aware_selection", "initial_population", "initial_population_hash",
        })
        self.assertEqual(len(header["initial_population"]), 4)
        self.assertEqual(initial["generation"], 0)
        self.assertEqual(len(initial["population"]), 4)
        self.assertEqual(len(initial["population_n_trials"]), 4)
        self.assertEqual([g["generation"] for g in generations], [0, 1, 2])
        self.assertEqual(set(final), {
            "achieved_unique", "stopped_by", "total_proposals",
            "genotype_selection_changes", "n_calls", "history",
            "n_invalid", "n_infeasible", "n_repaired", "n_repair_failed", "n_duplicates",
        })
        self.assertEqual(len(final["history"]["index"]), evaluator.n_unique())
        self.assertEqual(result["achieved_unique"], evaluator.n_unique())
        self.assertLessEqual(result["achieved_unique"], 12)

    def test_diversity_metrics_are_logged_for_every_generation(self):
        _, _, logger = self.run_search(config(max_generations=2))
        generations = [record for record in logger.records if "generation" in record]

        self.assertEqual([record["generation"] for record in generations], [0, 1, 2])
        for record in generations:
            self.assertIn("mean_pairwise_hamming", record)
            self.assertIn("mean_nearest_neighbor_hamming", record)
            self.assertEqual(len(record["operation_entropy"]), 6)
            self.assertTrue(all(0.0 <= value <= 1.0 for value in record["operation_entropy"]))

    def test_same_population_has_identical_metrics_in_v0_and_v1(self):
        _, _, v0_logger = self.run_search(config(
            max_generations=0,
            genotype_aware_selection=False,
        ), seed=23)
        _, _, v1_logger = self.run_search(config(
            max_generations=0,
            genotype_aware_selection=True,
        ), seed=23)
        v0_initial = v0_logger.records[1]
        v1_initial = v1_logger.records[1]

        self.assertEqual(v0_initial["population"], v1_initial["population"])
        for field in (
            "mean_pairwise_hamming",
            "mean_nearest_neighbor_hamming",
            "operation_entropy",
        ):
            self.assertEqual(v0_initial[field], v1_initial[field])

    def test_search_calls_all_selection_components(self):
        with (
            patch("src.selection.ranking.fast_non_dominated_sort", wraps=__import__(
                "src.selection.non_dominated_sort", fromlist=["fast_non_dominated_sort"]
            ).fast_non_dominated_sort) as sorting,
            patch("src.selection.ranking.crowding_distance", wraps=__import__(
                "src.selection.crowding_distance", fromlist=["crowding_distance"]
            ).crowding_distance) as crowding,
            patch("src.search.tournament_select", wraps=__import__(
                "src.selection.parent_selection", fromlist=["tournament_select"]
            ).tournament_select) as tournament,
            patch("src.search.environmental_selection", wraps=__import__(
                "src.selection.environmental_selection", fromlist=["environmental_selection"]
            ).environmental_selection) as environmental,
        ):
            self.run_search(config(max_generations=1))

        self.assertGreater(sorting.call_count, 0)
        self.assertGreater(crowding.call_count, 0)
        self.assertEqual(tournament.call_args.args[2], 4)
        self.assertEqual(environmental.call_args.args[1], 4)
        self.assertEqual(environmental.call_args.kwargs["genotype_aware"], False)
        self.assertEqual(environmental.call_args.kwargs["X"].shape[1], 6)

    def test_genotype_setting_and_selection_diagnostics_are_logged(self):
        result, evaluator, logger = self.run_search(config(
            max_generations=1,
            genotype_aware_selection=True,
        ))
        header = logger.records[0]
        generations = [record for record in logger.records if "generation" in record]
        final = logger.records[-1]

        self.assertTrue(header["genotype_aware_selection"])
        self.assertTrue(header["config"]["genotype_aware_selection"])
        self.assertEqual([record["genotype_aware_selection"] for record in generations], [True, True])
        self.assertEqual(generations[0]["genotype_selection_changes"], 0)
        self.assertIsInstance(generations[1]["genotype_selection_changes"], int)
        self.assertEqual(final["genotype_selection_changes"], result["genotype_selection_changes"])
        self.assertLessEqual(result["genotype_selection_changes"], evaluator.n_unique())

    def test_nonzero_genotype_selection_changes_are_logged(self):
        def select_and_report_changes(F, mu, **kwargs):
            kwargs["diagnostics"]["genotype_selection_changes"] = 2
            return np.arange(mu, dtype=np.int64)

        with patch("src.search.environmental_selection", side_effect=select_and_report_changes):
            result, _, logger = self.run_search(config(
                max_generations=1,
                genotype_aware_selection=True,
            ))

        generations = [record for record in logger.records if "generation" in record]
        self.assertEqual(generations[1]["genotype_selection_changes"], 2)
        self.assertEqual(logger.records[-1]["genotype_selection_changes"], 2)
        self.assertEqual(result["genotype_selection_changes"], 2)

    def test_environmental_selection_receives_aligned_architectures_and_objectives(self):
        # Every architecture/objective pair passed to selection must agree with
        # the evaluator cache, including newly evaluated offspring.
        with patch("src.search.environmental_selection", wraps=__import__(
            "src.selection.environmental_selection", fromlist=["environmental_selection"]
        ).environmental_selection) as environmental:
            _, evaluator, _ = self.run_search(config(
                max_generations=1,
                genotype_aware_selection=True,
            ))

        architectures = environmental.call_args.kwargs["X"]
        objectives = environmental.call_args.args[0]
        self.assertEqual(architectures.shape, (len(objectives), 6))
        for architecture, objective in zip(architectures, objectives):
            self.assertEqual(evaluator.results[tuple(architecture)], tuple(objective))

    def test_invalid_proposal_is_rejected_and_counted(self):
        from src.operators.mutation import mutate as real_mutate

        calls = 0

        def invalid_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return (9, 9, 9, 9, 9, 9)
            return real_mutate(*args, **kwargs)

        with patch("src.search.mutate", side_effect=invalid_once):
            result, evaluator, _ = self.run_search(config(max_generations=1, max_unique=8))

        self.assertEqual(result["n_invalid"], 1)
        self.assertEqual(evaluator.n_unique(), result["achieved_unique"])
        self.assertLessEqual(evaluator.n_unique(), 8)

    def test_proposal_safeguard_selects_even_with_no_offspring(self):
        result, _, logger = self.run_search(config(
            max_generations=3,
            max_unique=20,
            max_proposals=4,
        ))
        generation_records = [r for r in logger.records if "generation" in r]
        self.assertEqual(result["stopped_by"], "safeguard")
        self.assertTrue(result["safeguard_hit"])
        self.assertEqual(result["total_proposals"], 4)
        self.assertEqual(len(generation_records), 2)
        self.assertEqual(generation_records[-1]["population"], generation_records[0]["population"])
        self.assertTrue(generation_records[-1]["safeguard_hit"])

    def test_cached_offspring_are_counted_as_duplicates(self):
        result, evaluator, logger = self.run_search(config(
            variant="mutation_off",
            mutation_enabled=False,
            pc=0.0,
            max_generations=2,
            max_unique=12,
            max_proposals=8,
        ))
        generations = [r for r in logger.records if "generation" in r]
        self.assertEqual(result["stopped_by"], "safeguard")
        self.assertEqual(result["n_duplicates"], 4)
        self.assertEqual(result["achieved_unique"], evaluator.n_unique())
        self.assertEqual(result["achieved_unique"], 4)
        self.assertEqual(generations[-1]["population"], generations[0]["population"])

    def test_each_crossover_child_is_a_separate_proposal(self):
        parents = np.asarray([
            (0, 0, 0, 0, 0, 0),
            (1, 1, 1, 1, 1, 1),
            (2, 2, 2, 2, 2, 2),
            (3, 3, 3, 3, 3, 3),
        ], dtype=np.int64)
        children = (
            (4, 4, 4, 4, 4, 4),
            (4, 4, 4, 4, 4, 3),
        )
        with (
            patch("src.search.initial_population", return_value=parents),
            patch("src.search.crossover", return_value=children) as cross,
            patch("src.search.mutate", side_effect=lambda child, *a, **kw: child) as mutation,
        ):
            result, evaluator, logger = self.run_search(config(
                lam=2,
                max_generations=3,
                max_unique=20,
                max_proposals=6,
            ))

        self.assertEqual(cross.call_count, 1)
        self.assertEqual(mutation.call_count, 2)
        self.assertEqual(result["total_proposals"], 6)
        self.assertEqual(result["achieved_unique"], evaluator.n_unique())
        self.assertEqual(result["stopped_by"], "safeguard")
        self.assertFalse(logger.records[-2]["safeguard_hit"])
        self.assertEqual(result["generations_completed"], 1)

    def test_same_seed_reproduces_records_and_final_population(self):
        first, _, logger_a = self.run_search(seed=19)
        second, _, logger_b = self.run_search(seed=19)
        self.assertEqual(logger_a.records, logger_b.records)
        np.testing.assert_array_equal(first["population"], second["population"])
        np.testing.assert_array_equal(first["objectives"], second["objectives"])

    def test_default_run_reaches_the_unique_evaluation_limit(self):
        cfg = {
            "seed": 12,
            "variant": "main",
            "mu": 40,
            "lam": 40,
            "max_generations": 24,
            "max_unique": 1000,
            "max_proposals": 10000,
            "pc": 0.9,
            "pm": 1 / 6,
            "mutation_enabled": True,
        }
        result, evaluator, _ = self.run_search(cfg, seed=12)
        self.assertEqual(result["achieved_unique"], evaluator.n_unique())
        self.assertEqual(result["achieved_unique"], 1000)
        self.assertEqual(result["stopped_by"], "max_unique")
        self.assertEqual(result["generations_completed"], 24)
        self.assertLessEqual(result["total_proposals"], 10000)

    def test_omitted_repair_setting_uses_the_protocol_default(self):
        result, _, logger = self.run_search(config())
        self.assertTrue(logger.records[0]["config"]["repair_enabled"])

    def test_mutation_off_variant_must_disable_mutation(self):
        cfg = config(variant="mutation_off", mutation_enabled=True)
        with self.assertRaises(ValueError):
            self.run_search(cfg)


if __name__ == "__main__":
    unittest.main()
