# Open questions for the instructor (Q0)

Owner: Meklit (Q0). Sent by: Naomi (team leader), all questions together. To: Dr. Beakal Gizachew (beakal.gizachew@aau.edu.et).
Each question has an interim handling, so no work is blocked and no item is treated as settled until answered.

| ID | Question | Interim handling | Needed by | Status | Answer (date, wording) |
|---|---|---|---|---|---|
| OQ1 | What are the Phase 3 deadline and seminar date? | Gates and working-day offsets; convert to dates when answered | G0 | Open | |
| OQ2 | Is the submission repository the group repository (NaomiMeseret/ST-AI-2026-A2-Group12-DNAS) or the GitHub Classroom repository in the checklist, whose name contains "A1" and may belong to Assignment 1? | E0 checks the Assignment 2 page; use the group repository until confirmed | G0 | Open | |
| OQ3 | Do the Guidelines or the instructor specify a latency source or an Lmax? Is benchmark-reported latency (for example HW-NAS-Bench) acceptable, or is measured hardware latency expected? | B1 rule and the Section 1.4 fallback | G0 | Open | |
| OQ4 | Is an equal-budget DARTS baseline run required (Table 4 of the Guidelines names DARTS), or is a descriptive reference enough? | Descriptive only; X1 activated if required | G1a | Open | |
| OQ5 | May the B2 records export be shared inside the team and kept out of the public repository? May large logs be hosted outside the repository, given that the Guidelines ask for logs in the repository? | Compressed logs committed; export kept private | G0 | Open | |
| OQ6 | Correct spelling of Meklit's surname (Workneh in Phase 1, Workineh in Phase 2) | Use the Phase 2 spelling until answered | G3 | Open | |
| OQ7 | Is HV deficit acceptable in the "optimality gap" column for a multi-objective problem? | HV deficit, labelled as such; 1.30% cited only as a reference value | G2 | Open | |
| OQ8 | Does CDP satisfy the λ·Penalty formulation of Guidelines Section 3.1? | CDP with one contrast sentence; no λ in the method | G1a | Open | |
| OQ9 | Five-paragraph (rubric) or six-paragraph (text) Introduction? | Six, with a short roadmap paragraph | G2 | Open | |
| OQ10 | Mean or median convergence trajectory, and is an x-axis of charged lookups acceptable instead of generations? | Both generated; paper shows the mean against charged lookups, generations version in the repository | G2 | Open | |
| OQ11 | Must Section 3 follow the Guidelines' order (equations, complexity, walkthrough, pseudocode)? | Own order; all required content present | G3 | Open | |
| OQ12 | Is a six-dimensional walkthrough with N = 4 acceptable where Guidelines Section 3.4 shows tiny 2-D vectors? | 6-D walkthrough in the main text; 2-D toy mode in the repository and an optional appendix | G1b | Open | |

## Decisions that are no longer open (team decisions)
- MOACO and MOPSO are mandatory (no go/no-go).
- The CacheOff charging rule (plan Section 2.1).
- Equal positive CDP violations are mutually non-dominated (plan Section 2.2).
- The K1 baselines are filtered unconstrained searches.

## How to record an answer
Copy the instructor's wording into the Answer column with the date, change Status to Answered, and tell the owner of every task that depends on it (see the plan's dependency table).
