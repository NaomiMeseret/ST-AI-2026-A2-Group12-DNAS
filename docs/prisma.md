# PRISMA 2020 record (D4)

Owner: Meklit (D4). Reviewer: Feven. Last checked: 21 December 2026.
Source of every number below: the re-edited Phase 1 report (7 Dec 2026), Sections 2.1–2.3 and Fig. 1. The paper (Section 2.1 and Fig. 1) uses the same numbers.

## Databases and dates

| Database | Fields | Filters | Search date | Records |
|---|---|---|---|---|
| Scopus | title, abstract, keywords | 2023–2026, English, article or conference paper | 17 Nov 2026 | 597 |
| IEEE Xplore (4 queries) | Document Title, Abstract, Author Keywords | 2023–2026, Conferences and Journals | 17 Nov 2026 | 197 (62 + 60 + 55 + 20) |

Only Scopus and IEEE Xplore were searched. **The ACM Digital Library was not searched**, although the revised Phase 3 plan lists it; the paper must not name it.

## Search strings

### Scopus
```
TITLE-ABS-KEY ( ( "neural architecture search" OR "network architecture search" OR "differentiable architecture search" ) AND ( "NAS-Bench-101" OR "NAS-Bench-201" OR "NASBench-101" OR "NASBench-201" OR NASBench101 OR NASBench201 OR "directed acyclic graph*" OR ( discret* W/3 ( architectur* OR space* OR encoding* ) ) OR "operation selection" OR ( DARTS AND ( discretiz* OR discretis* OR "performance collapse" ) ) OR "particle swarm" OR "swarm intelligence" OR "swarm optimi*" OR "differential evolution" OR "ant colony" OR "bee colony" OR metaheuristic* OR "nature-inspired" OR "bio-inspired" OR neuroevolution OR ( ( "evolutionary algorithm*" OR "genetic algorithm*" OR "genetic programming" ) AND ( FLOP* OR "floating point operations" OR "floating-point operations" OR "multi-objective" OR multiobjective OR "invalid architecture*" OR infeasible ) ) ) ) AND PUBYEAR > 2022 AND PUBYEAR < 2027 AND LANGUAGE ( english ) AND DOCTYPE ( ar OR cp )
```

### IEEE Xplore
**Q1** (62 records)
```
("Document Title":"neural architecture search" OR "Abstract":"neural architecture search" OR "Author Keywords":"neural architecture search" OR "Document Title":"network architecture search" OR "Abstract":"network architecture search" OR "Author Keywords":"network architecture search" OR "Document Title":"differentiable architecture search" OR "Abstract":"differentiable architecture search" OR "Author Keywords":"differentiable architecture search") AND ("Document Title":"NAS-Bench-101" OR "Abstract":"NAS-Bench-101" OR "Author Keywords":"NAS-Bench-101" OR "Document Title":"NAS-Bench-201" OR "Abstract":"NAS-Bench-201" OR "Author Keywords":"NAS-Bench-201" OR "Document Title":"NASBench-101" OR "Abstract":"NASBench-101" OR "Author Keywords":"NASBench-101" OR "Document Title":"NASBench-201" OR "Abstract":"NASBench-201" OR "Author Keywords":"NASBench-201" OR "Document Title":NASBench101 OR "Abstract":NASBench101 OR "Author Keywords":NASBench101 OR "Document Title":NASBench201 OR "Abstract":NASBench201 OR "Author Keywords":NASBench201 OR "Document Title":"directed acyclic graph" OR "Abstract":"directed acyclic graph" OR "Author Keywords":"directed acyclic graph" OR "Document Title":"directed acyclic graphs" OR "Abstract":"directed acyclic graphs" OR "Author Keywords":"directed acyclic graphs" OR "Document Title":"discrete search space" OR "Abstract":"discrete search space" OR "Author Keywords":"discrete search space" OR "Document Title":"discrete search spaces" OR "Abstract":"discrete search spaces" OR "Author Keywords":"discrete search spaces" OR "Document Title":"discrete architecture" OR "Abstract":"discrete architecture" OR "Author Keywords":"discrete architecture" OR "Document Title":"discrete architectures" OR "Abstract":"discrete architectures" OR "Author Keywords":"discrete architectures" OR "Document Title":"discrete architecture space" OR "Abstract":"discrete architecture space" OR "Author Keywords":"discrete architecture space" OR "Document Title":"discrete architecture spaces" OR "Abstract":"discrete architecture spaces" OR "Author Keywords":"discrete architecture spaces" OR "Document Title":"discrete neural architecture" OR "Abstract":"discrete neural architecture" OR "Author Keywords":"discrete neural architecture" OR "Document Title":"discrete neural architectures" OR "Abstract":"discrete neural architectures" OR "Author Keywords":"discrete neural architectures" OR "Document Title":"discrete encoding" OR "Abstract":"discrete encoding" OR "Author Keywords":"discrete encoding" OR "Document Title":"discrete encodings" OR "Abstract":"discrete encodings" OR "Author Keywords":"discrete encodings" OR "Document Title":"discrete space" OR "Abstract":"discrete space" OR "Author Keywords":"discrete space" OR "Document Title":"discrete spaces" OR "Abstract":"discrete spaces" OR "Author Keywords":"discrete spaces" OR "Document Title":"discretized search space" OR "Abstract":"discretized search space" OR "Author Keywords":"discretized search space" OR "Document Title":"discretised search space" OR "Abstract":"discretised search space" OR "Author Keywords":"discretised search space" OR "Document Title":"operation selection" OR "Abstract":"operation selection" OR "Author Keywords":"operation selection" OR "Document Title":"operation selections" OR "Abstract":"operation selections" OR "Author Keywords":"operation selections")
```

**Q2** (60 records)
```
("Document Title":"neural architecture search" OR "Abstract":"neural architecture search" OR "Author Keywords":"neural architecture search" OR "Document Title":"network architecture search" OR "Abstract":"network architecture search" OR "Author Keywords":"network architecture search" OR "Document Title":"differentiable architecture search" OR "Abstract":"differentiable architecture search" OR "Author Keywords":"differentiable architecture search") AND ("Document Title":"particle swarm" OR "Abstract":"particle swarm" OR "Author Keywords":"particle swarm" OR "Document Title":"swarm intelligence" OR "Abstract":"swarm intelligence" OR "Author Keywords":"swarm intelligence" OR "Document Title":"swarm optimization" OR "Abstract":"swarm optimization" OR "Author Keywords":"swarm optimization" OR "Document Title":"swarm optimisation" OR "Abstract":"swarm optimisation" OR "Author Keywords":"swarm optimisation" OR "Document Title":"swarm optimizer" OR "Abstract":"swarm optimizer" OR "Author Keywords":"swarm optimizer" OR "Document Title":"swarm optimiser" OR "Abstract":"swarm optimiser" OR "Author Keywords":"swarm optimiser" OR "Document Title":"differential evolution" OR "Abstract":"differential evolution" OR "Author Keywords":"differential evolution" OR "Document Title":"ant colony" OR "Abstract":"ant colony" OR "Author Keywords":"ant colony" OR "Document Title":"bee colony" OR "Abstract":"bee colony" OR "Author Keywords":"bee colony" OR "Document Title":metaheuristic OR "Abstract":metaheuristic OR "Author Keywords":metaheuristic OR "Document Title":metaheuristics OR "Abstract":metaheuristics OR "Author Keywords":metaheuristics OR "Document Title":"nature-inspired" OR "Abstract":"nature-inspired" OR "Author Keywords":"nature-inspired" OR "Document Title":"bio-inspired" OR "Abstract":"bio-inspired" OR "Author Keywords":"bio-inspired" OR "Document Title":neuroevolution OR "Abstract":neuroevolution OR "Author Keywords":neuroevolution)
```

**Q3** (55 records)
```
("Document Title":"neural architecture search" OR "Abstract":"neural architecture search" OR "Author Keywords":"neural architecture search" OR "Document Title":"network architecture search" OR "Abstract":"network architecture search" OR "Author Keywords":"network architecture search" OR "Document Title":"differentiable architecture search" OR "Abstract":"differentiable architecture search" OR "Author Keywords":"differentiable architecture search") AND (("Document Title":"evolutionary algorithm" OR "Abstract":"evolutionary algorithm" OR "Author Keywords":"evolutionary algorithm" OR "Document Title":"evolutionary algorithms" OR "Abstract":"evolutionary algorithms" OR "Author Keywords":"evolutionary algorithms" OR "Document Title":"genetic algorithm" OR "Abstract":"genetic algorithm" OR "Author Keywords":"genetic algorithm" OR "Document Title":"genetic algorithms" OR "Abstract":"genetic algorithms" OR "Author Keywords":"genetic algorithms" OR "Document Title":"genetic programming" OR "Abstract":"genetic programming" OR "Author Keywords":"genetic programming") AND ("Document Title":FLOP OR "Abstract":FLOP OR "Author Keywords":FLOP OR "Document Title":FLOPs OR "Abstract":FLOPs OR "Author Keywords":FLOPs OR "Document Title":"floating point operations" OR "Abstract":"floating point operations" OR "Author Keywords":"floating point operations" OR "Document Title":"multi-objective" OR "Abstract":"multi-objective" OR "Author Keywords":"multi-objective" OR "Document Title":multiobjective OR "Abstract":multiobjective OR "Author Keywords":multiobjective OR "Document Title":"invalid architecture" OR "Abstract":"invalid architecture" OR "Author Keywords":"invalid architecture" OR "Document Title":"invalid architectures" OR "Abstract":"invalid architectures" OR "Author Keywords":"invalid architectures" OR "Document Title":infeasible OR "Abstract":infeasible OR "Author Keywords":infeasible))
```

**Q4** (20 records)
```
("Document Title":"neural architecture search" OR "Abstract":"neural architecture search" OR "Author Keywords":"neural architecture search" OR "Document Title":"network architecture search" OR "Abstract":"network architecture search" OR "Author Keywords":"network architecture search" OR "Document Title":"differentiable architecture search" OR "Abstract":"differentiable architecture search" OR "Author Keywords":"differentiable architecture search") AND (("Document Title":DARTS OR "Abstract":DARTS OR "Author Keywords":DARTS) AND ("Document Title":discretization OR "Abstract":discretization OR "Author Keywords":discretization OR "Document Title":discretisation OR "Abstract":discretisation OR "Author Keywords":discretisation OR "Document Title":discretize OR "Abstract":discretize OR "Author Keywords":discretize OR "Document Title":discretise OR "Abstract":discretise OR "Author Keywords":discretise OR "Document Title":discretized OR "Abstract":discretized OR "Author Keywords":discretized OR "Document Title":discretised OR "Abstract":discretised OR "Author Keywords":discretised OR "Document Title":discretizing OR "Abstract":discretizing OR "Author Keywords":discretizing OR "Document Title":discretising OR "Abstract":discretising OR "Author Keywords":discretising OR "Document Title":"performance collapse" OR "Abstract":"performance collapse" OR "Author Keywords":"performance collapse"))
```

## Flow and exclusion reasons

| Stage | In | Removed | Out | Reason |
|---|---|---|---|---|
| Identification | 794 | 177 | 617 | Duplicates (15 within IEEE Xplore, 162 between databases), matched by DOI, title and metadata |
| Title and abstract screening | 617 | 92 | 525 | Failed the eligibility criteria below |
| Retrieval | 525 | 306 | 219 | No freely accessible full text (recorded as not retrieved, not as ineligible) |
| Focused assessment | 219 | 195 | 24 | Not an evolutionary/nature-inspired architecture-level search, no explicit machine-searchable representation, or no architecture-level fitness function |
| Full-text assessment | 24 | 10 | 14 | Insufficient methodological relevance or information for the technical and experimental comparison |

Check: 794 − 177 = 617; 617 − 92 = 525; 525 − 306 = 219; 219 − 195 = 24; 24 − 10 = 14. The included studies split into 6 benchmark-based and 8 application-based.

### Eligibility criteria (screening stage)
Included: published 2023–2026; English; addresses NAS within the review scope (discrete representations and search spaces, search methods, NAS-Bench-101/201 evaluation, or DARTS discretization); peer-reviewed journal article or full conference paper; indexed in Scopus or a full paper at CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR or AAAI.
Excluded: outside 2023–2026; not English; not NAS or outside the scope (including quantum-circuit architecture search); not peer-reviewed, including unreviewed preprints; neither Scopus-indexed nor at a listed venue; abstracts, posters, editorials or other non-full papers; reviews and surveys.

## Deviations from the protocol
1. The protocol planned one IEEE Xplore string; four queries were run, each pairing the NAS terms with one concept group.
2. The focused assessment of the 219 retrieved reports was added after retrieval to select studies for detailed comparison, instead of a full-text eligibility assessment of all 219.

## Phase 3 verification of the 14 included studies (21 Dec 2026)
Each study's DOI or official page was checked for title, authors, venue and year (Crossref or publisher page), and Scopus indexing was confirmed in the Scopus source list or, for the two conference papers [5] and [14], by a Scopus document record (searched by article title, signed in through AAU). No included study is a preprint. Full results: Table 1 of the paper. Marks per property and their sources: `docs/evidence_sheet.csv`.

| Ref | Study | Year | Venue | Scopus | DOI |
|---|---|---|---|---|---|
| [5] | Cavagnero et al. (FreeREA) | 2023 | WACV | ✓ document record | ✓ |
| [11] | Dendorfer and Kist | 2025 | Scientific Reports | ✓ source list | ✓ |
| [6] | An et al. | 2025 | Biomimetics | ✓ source list | ✓ |
| [12] | Lopes et al. | 2024 | Neurocomputing | ✓ source list | ✓ |
| [13] | Ringhofer et al. | 2024 | DAFx | ✓ source list | no DOI (DAFx archive) |
| [22] | Lyu et al. | 2023 | Applied Soft Computing | ✓ source list | ✓ |
| [17] | Lupión et al. | 2025 | Applied Soft Computing | ✓ source list | ✓ |
| [14] | Zhang and Liu | 2025 | IEEE CEC | ✓ document record | ✓ |
| [20] | Liang et al. | 2024 | Applied Soft Computing | ✓ source list | ✓ |
| [7] | Xue et al. | 2024 | Electronic Research Archive | ✓ source list | ✓ |
| [18] | Zhao et al. | 2024 | Electronic Research Archive | ✓ source list | ✓ |
| [8] | Li et al. | 2025 | Scientific Reports | ✓ source list | ✓ |
| [19] | Ghosh et al. | 2023 | IEEE Access | ✓ source list | ✓ |
| [21] | Keisler et al. | 2024 | JMLR | ✓ source list | no DOI (jmlr.org, vol. 25, paper 201) |

## Gap-matrix properties (Phase 1 definitions, kept unchanged)
- **P1** Constraint repair: the method explicitly modifies an invalid architecture so that it becomes valid.
- **P2** Diversity preservation (explicit mechanism).
- **P3** Evaluation-cost reduction without a trained performance predictor.
- **P4** Rigorous multi-run evaluation with variability or statistical reporting.
- **P5** Multi-objective optimization during search.

The revised plan proposed new wording for P2–P5; because the Phase 1 wording exists, the Phase 1 wording is used, as the plan requires. All 14 studies' marks match the Phase 1 extraction tables (checked 21 Dec 2026 after Feven's correction of [6], [13], [22] and [18]). No study has all five properties. Our row is ✓ for all five; each ✓ needs a C3 test or result link before submission (see the evidence sheet).
