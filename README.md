# Multi-Objective Evolutionary Search for Discrete Neural Architectures on NAS-Bench-201

Group 12, Selected Topics in AI, Assignment 2 Phase 2 (Addis Ababa University).
Problem 01: Discrete Neural Architecture Search.

**Authors:** Naomi Meseret, Feven Tewelde, Mahlet Adane, Meklit Workneh, Milki Legesse, Rahel Yabebal

## Overview
NSGA-II applied to the NAS-Bench-201 search space on CIFAR-10, with two objectives:
validation error (f1 = 1 - accuracy/100) and FLOPs (f2, as reported by the benchmark).
Each run is limited to 1,000 unique architecture evaluations out of 15,625 encodings.
Test accuracy is never used during the search.

## Repository structure
    src/representation/   encoding, validity check, seeded initialization
    src/operators/        crossover and mutation
    src/selection/        non-dominated sorting, crowding distance, selection
    src/search.py         NSGA-II search loop
    src/benchmark/        NAS-Bench-201 evaluator
    tests/                unit and integration tests
    configs/              experiment configurations
    results/raw/          run logs (JSON lines, never edited)
    results/tables/       processed tables
    results/figures/      figures used in the paper
    docs/                 reproduction instructions

## Quick start
    git clone https://github.com/NaomiMeseret/ST-AI-2026-A2-Group12-DNAS.git
    cd ST-AI-2026-A2-Group12-DNAS
    python -m venv .venv
    source .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q

The NAS-Bench-201 benchmark file is not stored in this repository.
See docs/reproduction.md for the download, experiment commands and figure generation.

## Results
TO DO after the main runs: summary of the hypervolume results and link to the paper.

## License
TO DO (Decision 7).

## Citation and archive
Archived release: https://doi.org/10.5281/zenodo.24890872 (DOI reserved; published at submission).
