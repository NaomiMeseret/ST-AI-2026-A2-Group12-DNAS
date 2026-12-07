# Reproducing the results

## 1. Requirements
Python 3.13 and Git. Benchmark package and version: TO DO (Mahi/Naomi).

## 2. Install
    git clone https://github.com/NaomiMeseret/ST-AI-2026-A2-Group12-DNAS.git
    cd ST-AI-2026-A2-Group12-DNAS
    python -m venv .venv
    source .venv/Scripts/activate    # Windows Git Bash; Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

## 3. Benchmark file
NAS-Bench-201 v1.1 (NAS-Bench-201-v1_1-096897.pth). It is not stored in this repository.
Download link and where to place it: TO DO.

## 4. Run the tests
    python -m pytest -q

## 5. Run one experiment
TO DO (Mahi): command for one NSGA-II run and one mutation-off run.

## 6. Reproduce the tables and figures

Keep all files under `results/raw/`, `results/p2_comparison/`, and `data/exhaustive_lookup.csv` strictly read-only.

### 6.1 Compute hypervolume fractions, summary statistics, and hypothesis tests

Run from the repository root using the 15,625-entry NAS-Bench-201 lookup table (`val_error,flops`) and 10,000 bootstrap resamples:

```bash
python src/analysis/analyze_results.py \
  --raw-dir results/raw \
  --out-dir results/processed \
  --precomputed-csv data/exhaustive_lookup.csv \
  --variants main mutation_off \
  --bootstrap-samples 10000

## 7. Versions used for the paper
Tested commit: TO DO. Commit used for the main runs: TO DO.
