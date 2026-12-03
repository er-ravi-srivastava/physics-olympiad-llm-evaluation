# Physics Olympiad LLM Evaluation

[![Paper DOI](https://img.shields.io/badge/PRPER-10.1103%2F6fmx--bsnl-blue)](https://doi.org/10.1103/6fmx-bsnl)
[![OSF Dataset](https://img.shields.io/badge/OSF_Data-10.17605%2FOSF.IO%2FHBC3P-informational)](https://doi.org/10.17605/OSF.IO/HBC3P)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete, modular implementation and reproduction suite for:

> **Tschisgale, P., Maus, H., Kieser, F., Kroehs, B., Petersen, S., & Wulff, P. (2025).**  
> *Evaluating GPT- and reasoning-based large language models on Physics Olympiad problems: Surpassing human performance and implications for educational assessment.*  
> Physical Review Physics Education Research, **21**, 020115. DOI: `10.1103/6fmx-bsnl`.

---

## Overview

This repository provides an end-to-end, reproducible codebase built directly around the official German Physics Olympiad mechanics problems (2022–2024), the official Olympiad scoring rubrics (APS Supplemental Material Part A), and the 600 LLM-generated solutions published in OSF archive `hbc3p-osfstorage-archive.zip` (`10.17605/OSF.IO/HBC3P`):

- **2 Models / 5 Configurations (20 runs × 6 problems = 600 solutions)**:
  - `gpt-4o-2024-08-06` (`temperature = 0.7`):
    1. `no_prompting` — raw problem text only
    2. `general_prompting` — general instruction prompt + problem text
    3. `CoT_prompting` — general prompt + 4-phase physics problem-solving CoT prompt + problem text
    4. `few_shot_prompting` (*Single-shot CoT prompting* in the paper) — general + CoT + worked vertical-loop example + problem text
  - `o1-preview` (`GPT_o1`):
    5. `GPT_o1` — general prompting via ChatGPT web UI (PDF solutions + `.docx` thinking summaries)
- **6 German Physics Olympiad Mechanics Problems (48 points total)**:
  1. `HEL` — *Helicopter on Mars* (1st stage, 2024; **10 pts**)
  2. `ICE` — *Capsizing Iceberg* (1st stage, 2022; **10 pts**, text-adapted from photo)
  3. `EXO` — *Fall on Exoplanet* (2nd stage, 2022; **5 pts**)
  4. `ROC` — *Rocket Launches and Satellites* (2nd stage, 2023; **14 pts**, subtask 4.b omitted per Footnote 4)
  5. `INS` — *Insect Hunting* (3rd stage, 2023; **5 pts**)
  6. `SLE` — *Sled Pulling* (4th stage, 2024; **4 pts**)

---

## Repository Structure

```text
physics-olympiad-llm-evaluation/
├── configs/
│   └── study_config.yaml               # Study parameters, model configs, problem specs
├── data/
│   ├── hbc3p-osfstorage-archive.zip    # Original OSF dataset (600 LLM-generated solutions)
│   ├── problems_and_rubrics.json       # German/English problem texts & official rubrics (Supp. Part A)
│   ├── paper_benchmarks.json           # Published statistics from Fig. 3, Table II, Table III, Part B
│   └── README.md                       # Dataset provenance and data scope notes
├── src/physics_olympiad_eval/
│   ├── config.py                       # Typed configuration and benchmark loaders
│   ├── prompts.py                      # Modular German & English prompts (Fig. 1 & Fig. 2)
│   ├── generate.py                     # OpenAI API solution generator (gpt-4o / o1-preview)
│   ├── ingest.py                       # Two-level zip extraction, cp1252/utf-8 & PDF/DOCX parsing
│   ├── rubrics.py                      # Validated official scoring schemes (sum = 48.0 pts)
│   ├── grader.py                       # Physics-aware rubric grader, error detector, & LLM-judge hook
│   ├── statistics.py                   # N=100,000 Monte Carlo simulation, Welch's t, Cohen's d, Mann-Whitney U, MAD, temporal split
│   ├── visualization.py                # Reproduces Fig. 3, Fig. 4, Cohen's d heatmap, temporal & error plots
│   ├── report.py                       # Exports Markdown & CSV comparison report
│   └── cli.py                          # CLI entry point
├── scripts/
│   └── reproduce_all.py                # Single-command end-to-end reproduction script
├── notebooks/
│   └── kaggle_reproduction.ipynb       # Ready-to-import Kaggle notebook (GitHub -> Kaggle)
└── tests/                              # Pytest unit & integration tests
```

---

## Data Scope & Transparency

- **Included in OSF (`data/hbc3p-osfstorage-archive.zip`)**: All 600 raw LLM-generated solutions (480 `.txt` completions from `gpt-4o-2024-08-06` and 120 `.pdf` + `.docx` solutions from `o1-preview`). Note that 457 of the `.txt` files are Windows-1252 (`cp1252`) encoded and 23 are UTF-8; `ingest.py` handles both automatically and strips ChatGPT UI prompts/PDFCrowd footers from `o1-preview` PDFs before grading.
- **Not Distributed in OSF Archive**: The authors' manual human-rater spreadsheets and the German Physics Olympiad student participant scores are not publicly included in `OSF.IO/HBC3P`. Accordingly:
  - Our pipeline **grades all 600 OSF solutions directly** from their extracted text/equations using the official itemized scoring rubrics encoded from APS Supplemental Part A (`rubrics.py` + `grader.py`), and detects the qualitative error patterns analyzed in Section IV.B.
  - Published human participant benchmarks ($\mu = 25.2, \sigma = 6.0$) and paper summary tables are stored separately in `data/paper_benchmarks.json` for transparent side-by-side comparison.
  - An optional `score_with_llm_judge()` helper is also provided in `grader.py` if you wish to run an OpenAI LLM-as-a-judge pass alongside deterministic rubric scoring.

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Run Full Reproduction Pipeline

```bash
python scripts/reproduce_all.py
```

Or via the CLI:

```bash
physics-olympiad-eval --n-samples 100000 --seed 42
```

This generates:
- `data/processed/solutions_600.jsonl` — Normalized text of all 600 solutions + `o1-preview` thinking processes
- `data/processed/graded_solutions_600.csv` — Item-level rubric scores, total scores, and Section IV.B error flags
- `results/tables/exam_summary_fig3.csv` — Simulated overall exam score summaries ($\mu, \sigma$, IQR, range)
- `results/tables/pairwise_welch_cohens_d_table2.csv` — Pairwise Welch's $t$-tests and Cohen's $d$ with Sawilowsky (2009) labels
- `results/tables/problem_summary_fig4.csv` — Per-problem descriptive statistics
- `results/tables/problem_mann_whitney_table3.csv` — Problem-wise two-sided Mann-Whitney $U$ $p$-values
- `results/tables/temporal_variability_part_b.csv` — Runs 1–10 vs 11–20 Mann-Whitney $U$ comparison (Supplemental Part B)
- `results/figures/fig3_exam_distributions.png` — Density curves & fitted normals (Fig. 3 reproduction)
- `results/figures/fig4_problem_boxplots.png` — 2×3 problem-wise boxplots with mean diamonds & jitter (Fig. 4 reproduction)
- `results/figures/fig_cohens_d_heatmap.png` — Effect-size matrix heatmap (Table II)
- `results/figures/fig_temporal_variability.png` — Temporal batch comparison (Supplemental Part B)
- `results/figures/fig_error_taxonomy.png` — Prevalence of recurring error patterns (Section IV.B)
- `results/reproduction_report.md` — Markdown comparison against published paper benchmarks

### 3. Run Unit Tests

```bash
pytest
```

### 4. Run on Kaggle (1-Click Import)

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) → **New Notebook**.
2. Choose **File → Import Notebook → GitHub** and select `er-ravi-srivastava/physics-olympiad-llm-evaluation` → `notebooks/kaggle_reproduction.ipynb`.
3. In **Notebook Options**, enable **Internet → On** (CPU-only is sufficient; no GPU required).
4. Click **Run All** (or **Save Version → Save & Run All**). The notebook installs `pypdf`, runs `pytest`, executes `scripts/reproduce_all.py`, displays all figures/tables inline, and packages outputs into `/kaggle/working/kaggle_outputs.zip`.

---

## Citation

If you use this codebase, please cite the original study and dataset:

```bibtex
@article{tschisgale2025evaluating,
  title   = {Evaluating GPT- and reasoning-based large language models on Physics Olympiad problems: Surpassing human performance and implications for educational assessment},
  author  = {Tschisgale, Paul and Maus, Holger and Kieser, Fabian and Kroehs, Ben and Petersen, Stefan and Wulff, Peter},
  journal = {Physical Review Physics Education Research},
  volume  = {21},
  number  = {2},
  pages   = {020115},
  year    = {2025},
  doi     = {10.1103/6fmx-bsnl}
}
```
