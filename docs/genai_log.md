# Generative AI usage log

This log supplements the declaration in the report. It records the scope of AI assistance across the project. Dates for earlier work come from the project records and the team’s revised draft. Automated checks are listed separately from individual contributions.

| Date | Tool | Assistance | Affected work |
|---|---|---|---|
| 4 Dec 2026 | Antigravity (Gemini) | Project planning, design review, code generation and debugging | Repository setup, MuJoCo scene, environment, geometric controller, expert and OpenCV policies, tests |
| 4 Dec 2026 | Antigravity (Gemini) | Demonstration collection, export and training automation | DART collector, LeRobot dataset tools, replay checks and Colab notebook |
| 4 Dec 2026 | Antigravity (Gemini) | Guidance mathematics, policy integration, statistical comparisons and visualization | Guidance and policy modules, evaluation suite, plots, tables, recordings and README |
| 5 Dec 2026 | Antigravity (Gemini) | Dependency troubleshooting, simulator version alignment, result summaries and report drafting | Colab L4 workflow, MuJoCo 3.17.0 setup, experiment outputs and LaTeX report |
| 6 Dec 2026 | Antigravity (Gemini) | Guidance bound review, mathematical revisions, metric definitions and figures | Guidance tests, M6 and failure counts, time series, results tables and bibliography |
| 7 Dec 2026 | Claude (Anthropic) | Derivation checks, recalculation of statistics from saved data and revision of the discussion | Team’s revised report draft, including the controller comparison and heavy-load clearance argument |
| 20 Dec 2026 | OpenAI Codex | Compared report drafts with the assignment, code, manifest and CSVs. Revised prose, equations, contribution layout, IEEEtran source, README, comments and this disclosure. Prepared presentation and oral-defense notes. | Report, repository documentation, module docstrings, notebook headings and team preparation |

## Evidence and limits

- The numerical results come from the simulation and evaluation pipeline. The four CSVs contain 940 rows including 80 reused baseline records.
- The local dataset manifest records 359 accepted episodes and 191 rejected attempts. The training mass sampling interval was 0.20–0.60 kg.
- The cleanup used the existing checkpoint results and figures. No new training or GPU evaluation was performed. The local test suite passed all 24 tests.
- The report distinguishes assigned team responsibilities from automated checks. The saved data do not establish a unique cause for the heavy-load failures.
