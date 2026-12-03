# Dataset Provenance & Structure

## Raw OSF Archive (`data/hbc3p-osfstorage-archive.zip`)

Source: Tschisgale, P. (2025). *Evaluating GPT- and reasoning-based large language models on Physics Olympiad problems: Data*. OSF Repository. DOI: `10.17605/OSF.IO/HBC3P`.

The archive contains `LLM-generated solutions/` with 6 problem archives:
- `Helicopter_on_Mars.zip` (`Hubschrauber_auf_dem_Mars/`)
- `Capsizing_Iceberg.zip` (`Kippender_Eisberg/`)
- `Fall_on_Exoplanet.zip` (`Fall_auf_Exoplanet/`)
- `Rocket_Launches_and_Satellites.zip` (`Raketenstarts_und_Satellites/`)
- `Insect_Hunting.zip` (`Insektenverfolgung/`)
- `Sled_Pulling.zip` (`Schlittenziehen/`)

Each problem archive contains 5 condition directories with 20 independent runs each (`6 × 5 × 20 = 600` solutions total):
- `no_prompting/response_{1..20}.txt` (GPT-4o, `gpt-4o-2024-08-06`, temperature = 0.7)
- `general_prompting/response_{1..20}.txt` (GPT-4o)
- `CoT_prompting/response_{1..20}.txt` (GPT-4o)
- `few_shot_prompting/response_{1..20}.txt` (GPT-4o; termed *Single-shot CoT prompting* in the paper)
- `GPT_o1/response_{1..20}.pdf` + `GPT_o1/thinking_processes/response_{1..20}.docx` (o1-preview with general prompting)

## Notes on Data Scope
1. **Text Encodings**: 457 of the 480 `.txt` files use Windows-1252 (`cp1252`) encoding and 23 use UTF-8; `physics_olympiad_eval.ingest` decodes both cleanly.
2. **External Reference Artifacts Not in OSF Archive**:
   - **Official Problems & Scoring Schemes**: Published in APS Supplemental Material Part A (`10.1103/6fmx-bsnl`) and encoded in `data/problems_and_rubrics.json`.
   - **Assigned Human Rater Scores & Student Participant Scores**: The two raters' manual scoring spreadsheets and the German Physics Olympiad student participant scores are not distributed in the OSF archive. Paper-reported summary benchmarks (Fig. 3, Table II, Table III, Supplemental Part B) are stored in `data/paper_benchmarks.json` for automated comparison against our rubric-graded reproduction.
