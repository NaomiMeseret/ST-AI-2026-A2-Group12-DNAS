"""Tests for BK1 lookup backend --expected-rows and D2c walkthrough scripts."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.analyze_c1 import analyze_runs
from scripts.census_c2 import run_census
from scripts.lookup_backend_bk1 import LookupBackend
from scripts.walkthrough_aco_pso_step import run_aco_pso_walkthrough
from scripts.walkthrough_nsga2_iteration import run_walkthrough
from scripts.walkthrough_to_tex import build_tex_document


def test_bk1_lookup_backend_expected_rows_cli(tmp_path: Path) -> None:
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text("val_error,flops\n0.2,10.0\n0.1,20.0\n", encoding="utf-8")
    backend = LookupBackend(csv_path)
    assert len(backend) == 2

    ok = subprocess.run(
        [sys.executable, "scripts/lookup_backend_bk1.py", "--csv", str(csv_path), "--expected-rows", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    assert "rows=2" in ok.stdout

    bad = subprocess.run(
        [sys.executable, "scripts/lookup_backend_bk1.py", "--csv", str(csv_path), "--expected-rows", "3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "expected 3 rows" in bad.stderr.lower()


@pytest.mark.parametrize("mode", ["6d", "toy2d"])
def test_d2c_nsga2_walkthrough(mode: str) -> None:
    res = run_walkthrough(mode=mode, seed=0, synthetic=True)
    assert res["mu"] == 4
    assert len(res["merged_R_t"]) == 8
    assert len(res["survivors"]) == 4
    assert sum(1 for row in res["merged_R_t"] if row["selected"]) == 4


def test_d2c_nsga2_walkthrough_cdp() -> None:
    res = run_walkthrough(mode="6d", seed=0, cdp_enabled=True, latency_cap=8.0, synthetic=True)
    assert res["cdp_enabled"] is True
    assert any(row["violation"] > 0.0 for row in res["merged_R_t"])
    assert len(res["survivors"]) == 4


@pytest.mark.parametrize("mode", ["6d", "toy2d"])
def test_d2c_aco_pso_walkthrough(mode: str) -> None:
    res = run_aco_pso_walkthrough(mode=mode, seed=0, synthetic=True)
    expected_dim = 6 if mode == "6d" else 2
    assert len(res["moaco"]["final_encoding"]) == expected_dim
    assert len(res["mopso"]["final_encoding"]) == expected_dim
    if mode == "6d":
        assert "canonical_hash" in res["moaco"]
        assert "canonical_hash" in res["mopso"]


def test_d2c_walkthrough_to_tex() -> None:
    nsga2_6d = run_walkthrough(mode="6d", seed=0, synthetic=True)
    aco_6d = run_aco_pso_walkthrough(mode="6d", seed=0, synthetic=True)
    nsga2_2d = run_walkthrough(mode="toy2d", seed=0, synthetic=True)
    aco_2d = run_aco_pso_walkthrough(mode="toy2d", seed=0, synthetic=True)

    tex = build_tex_document(nsga2_6d, aco_6d, nsga2_2d, aco_2d)
    assert r"\begin{table}[t]" in tex
    assert r"\label{tab:walkthrough_nsga2_6d}" in tex
    assert r"\label{tab:walkthrough_guided_6d}" in tex
    assert r"\label{tab:walkthrough_nsga2_toy2d}" in tex
    assert r"\label{tab:walkthrough_guided_toy2d}" in tex


def test_analyze_c1_scaled_hv_and_igd(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    for variant, f1_base in (("main", 0.16), ("mutation_off", 0.25)):
        vdir = raw_dir / variant
        vdir.mkdir(parents=True)
        for seed in (0, 1, 2):
            p = vdir / f"seed_{seed:02d}.jsonl"
            p.write_text(
                "\n".join([
                    f'{{"seed": {seed}, "initial_population_hash": "h{seed}"}}',
                    f'{{"generation": 0, "population": [0], "front_F": [[{f1_base + 0.01 * seed}, 25.0]], "n_infeasible": 1}}',
                    f'{{"achieved_unique": 40, "stopped_by": "max_unique"}}',
                ]) + "\n",
                encoding="utf-8",
            )

    analyze_runs(
        raw_dir,
        out_dir,
        [0, 1, 2],
        Path("data/exhaustive_lookup.csv"),
        Path("results/processed/exact/cifar10.json"),
    )
    summary = (out_dir / "summary_metrics.csv").read_text(encoding="utf-8")
    assert "final_hv_fraction" in summary
    assert "0.00000000,0.00000000" not in summary  # scaled HV must be > 0 for f2=25 MFLOPs
    wilcoxon_csv = (out_dir / "wilcoxon_results.csv").read_text(encoding="utf-8")
    assert "final_hv_fraction" in wilcoxon_csv
    assert "final_igd" in wilcoxon_csv


def test_census_c2_dry_run(tmp_path: Path) -> None:
    out_csv = tmp_path / "c2.csv"
    run_census(None, out_csv, dry_run=True)
    text = out_csv.read_text(encoding="utf-8")
    assert "8765" in text
