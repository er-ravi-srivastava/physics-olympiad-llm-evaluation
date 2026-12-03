"""Dataset ingestion from the OSF archive (`hbc3p-osfstorage-archive.zip`).

Handles nested archive extraction, mixed UTF-8 / Windows-1252 `.txt` decoding,
`GPT_o1` `.pdf` text extraction with prompt/footer stripping, and `.docx`
thinking-process parsing.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from .config import CONDITION_ORDER, PROBLEM_ORDER, REPO_ROOT, load_study_config

_PDF_FOOTER_RE = re.compile(
    r"Printed using Save ChatGPT as PDF, powered by PDFCrowd HTML to PDF API\.\s*\d+/\d+\s*"
)
_CHATGPT_DISCLAIMER_RE = re.compile(
    r"ChatGPT kann Fehler machen\.\s*Überprüfe wichtige Informationen\.\s*"
)


@dataclass
class SolutionRecord:
    """Normalized representation of one LLM-generated Olympiad solution."""

    problem_id: str
    condition: str
    model: str
    run: int
    temporal_batch: str  # "initial" (runs 1..10) or "six_weeks_later" (runs 11..20)
    source_path: str
    raw_text: str
    solution_text: str
    thinking_text: str = ""
    char_count: int = 0


def decode_text_file(path: Path) -> str:
    """Decode `.txt` solution files that mix UTF-8 (23 files) and cp1252 (457 files)."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def extract_pdf_text(path: Path) -> str:
    """Extract concatenated page text from a `GPT_o1` PDF file."""
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_docx_text(path: Path) -> str:
    """Extract paragraph text from a `.docx` file without external dependencies."""
    if not path.exists():
        return ""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs = []
    for para in root.findall(".//w:p", ns):
        text = "".join(node.text or "" for node in para.findall(".//w:t", ns))
        if text.strip():
            paragraphs.append(text)
    return "\n".join(paragraphs)


def strip_o1_prompt_and_chrome(raw_pdf_text: str, problem_id: str) -> str:
    """Remove ChatGPT web UI prompt block, PDFCrowd footers, and disclaimers from `GPT_o1` text.

    In PDFCrowd HTML-to-PDF exports, page 1 often interleaves the prompt block with
    floating KaTeX expressions from the start of the solution. We remove the matched
    prompt sentence span rather than truncating everything before the prompt end so
    floating page-1 math symbols are preserved.
    """
    cleaned = _PDF_FOOTER_RE.sub("\n", raw_pdf_text)
    cleaned = _CHATGPT_DISCLAIMER_RE.sub("\n", cleaned)

    # Remove the general prompt preamble block
    preamble_markers = [
        "Du bist ein Experte im Lösen physikalischer Probleme.",
        "Löse folgendes physikalisches Problem. Kommentiere deinen Lösungsweg so ausführlich, dass",
        "die einzelnen Lösungsschritte nachvollzogen werden können. Gib verwendete Näherungen und",
        "Annahmen explizit an, auch wenn im Aufgabentext dazu nicht aufgefordert wird.",
    ]
    for marker in preamble_markers:
        cleaned = cleaned.replace(marker, "")

    # Remove problem-statement prompt sentences per problem so prompt keywords never leak into grading
    problem_prompt_snippets: dict[str, list[str]] = {
        "HEL": [
            "Am 19. April 2021 hob erstmals ein von Menschen entwickeltes Fluggerät auf dem Mars ab.",
            "Bestimme mit Hilfe der gegebenen Daten die Schwerebeschleunigung auf dem Mars. Schätze ab,",
            "mit wie vielen Umdrehungen pro Minute sich die Rotoren von Ingenuity auf dem Mars",
            "mindestens drehen müssen, damit der Hubschrauber abhebt.",
        ],
        "ICE": [
            "Tafeleisberge besitzen eine relativ flache Oberseite und steile Kanten.",
            "a) Bestimme, welcher Teil der Höhe H des Eisberges sich unter der Wasseroberfläche befindet.",
            "b) Zeige, dass es für einen schmalen Tafeleisberg energetisch günstiger ist, auf die Seite zu",
            "kippen. Bestimme, für welches Verhältnis von Breite zu Höhe die meiste Energie durch das",
            "Umkippen freigesetzt wird. Nimm dabei an, dass L > H ist.",
            "c) Schätze die Energie ab, die beim Umkippen des Eisberges freigesetzt werden würde. Berechne",
            "die Masse an TNT, die zur Explosion gebracht werden müsste, um die gleiche Energie",
        ],
        "EXO": [
            "Auf der Oberfläche eines extrasolaren Planeten - kurz Exoplanet - ist die Fallzeit eines Körpers",
            "Welche der folgenden Aussagen ist mit dieser Beschreibung vereinbar, wenn man davon ausgeht,",
            "Der Exoplanet hat ...",
        ],
        "ROC": [
            "Die Zahl der Raketenstarts hat in den letzten Jahren stark zugenommen",
            "a) Leite einen Ausdruck für die auf die Rakete wirkende Reibungskraft in Abhängigkeit von den",
            "b) Bestimme die Geschwindigkeit, auf die die Rakete vor Ausschalten der Triebwerke",
            "c) Bestimme ebenfalls die Geschwindigkeit, auf die die Rakete vor Ausschalten der Triebwerke",
            "d) Schätze die Zeit ab, die es dauern würde, bis der Satellit in die Sonne stürzt.",
        ],
        "INS": [
            "Eine Fledermaus auf Nahrungssuche fliegt bei der Jagd nach einem Insekt",
            "Bestimme, ob sich die Fledermaus auf das Insekt zubewegt oder sich von ihm entfernt",
            "Die Schallgeschwindigkeit in Luft kannst du als 343 m*s^{-1} annehmen.",
        ],
        "SLE": [
            "Ein Kind zieht einen Schlitten der Masse m mit konstanter Geschwindigkeit",
            "Bestimme einen Ausdruck für den Winkel \\beta, bei dem die vom Kind aufzuwendende Zugkraft",
            "minimal wird. Gib auch einen Ausdruck für diese minimale Zugkraft an.",
        ],
    }

    for snippet in problem_prompt_snippets.get(problem_id, []):
        cleaned = cleaned.replace(snippet, "")

    # Collapse excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def unpack_osf_archive(
    archive_path: Path | None = None,
    extract_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Extract the two-level OSF archive (`hbc3p-osfstorage-archive.zip`) into `data/extracted/`."""
    zip_path = archive_path or (REPO_ROOT / "data" / "hbc3p-osfstorage-archive.zip")
    target_dir = extract_dir or (REPO_ROOT / "data" / "extracted")

    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        return target_dir

    if not zip_path.exists():
        raise FileNotFoundError(f"OSF dataset archive not found at {zip_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as outer_zip:
        for member in outer_zip.namelist():
            if not member.lower().endswith(".zip"):
                continue
            problem_slug = Path(member).stem
            prob_dest = target_dir / problem_slug
            prob_dest.mkdir(parents=True, exist_ok=True)
            inner_zip_path = prob_dest / Path(member).name
            with outer_zip.open(member) as src, inner_zip_path.open("wb") as dst:
                dst.write(src.read())
            with zipfile.ZipFile(inner_zip_path, "r") as inner_zip:
                inner_zip.extractall(prob_dest)
            inner_zip_path.unlink(missing_ok=True)

    return target_dir


def _parse_run_number(path: Path) -> int:
    match = re.search(r"response_(\d+)", path.stem)
    return int(match.group(1)) if match else -1


def load_all_solutions(
    archive_path: Path | None = None,
    extract_dir: Path | None = None,
    include_thinking: bool = True,
) -> list[SolutionRecord]:
    """Load and normalize all 600 LLM solutions from the OSF archive."""
    extracted = unpack_osf_archive(archive_path=archive_path, extract_dir=extract_dir)
    cfg = load_study_config()
    records: list[SolutionRecord] = []

    for prob in cfg.problems:
        prob_zip_dir = extracted / Path(prob.zip_name).stem / prob.german_folder
        if not prob_zip_dir.exists():
            raise FileNotFoundError(f"Expected extracted folder missing: {prob_zip_dir}")

        for cond in CONDITION_ORDER:
            cond_dir = prob_zip_dir / cond
            if not cond_dir.exists():
                raise FileNotFoundError(f"Expected condition folder missing: {cond_dir}")

            is_o1 = cond == "GPT_o1"
            pattern = "response_*.pdf" if is_o1 else "response_*.txt"
            files = sorted(cond_dir.glob(pattern), key=_parse_run_number)

            for file_path in files:
                run_num = _parse_run_number(file_path)
                temporal_batch = "initial" if 1 <= run_num <= 10 else "six_weeks_later"

                if is_o1:
                    raw_text = extract_pdf_text(file_path)
                    sol_text = strip_o1_prompt_and_chrome(raw_text, prob.id)
                    thinking = ""
                    if include_thinking:
                        for tp_folder in ("thinking_processes", "Thinking_processes"):
                            tp_file = cond_dir / tp_folder / f"response_{run_num}.docx"
                            if tp_file.exists():
                                thinking = extract_docx_text(tp_file)
                                break
                else:
                    raw_text = decode_text_file(file_path)
                    sol_text = raw_text.strip()
                    thinking = ""

                records.append(
                    SolutionRecord(
                        problem_id=prob.id,
                        condition=cond,
                        model="o1-preview" if is_o1 else "gpt-4o-2024-08-06",
                        run=run_num,
                        temporal_batch=temporal_batch,
                        source_path=str(file_path.relative_to(extracted)),
                        raw_text=raw_text,
                        solution_text=sol_text,
                        thinking_text=thinking,
                        char_count=len(sol_text),
                    )
                )

    # Sort deterministically by problem order, condition order, and run number
    prob_rank = {pid: idx for idx, pid in enumerate(PROBLEM_ORDER)}
    cond_rank = {c: idx for idx, c in enumerate(CONDITION_ORDER)}
    records.sort(key=lambda r: (prob_rank[r.problem_id], cond_rank[r.condition], r.run))
    return records


def save_solutions_jsonl(records: Iterable[SolutionRecord], out_path: Path) -> Path:
    """Persist normalized SolutionRecord objects as UTF-8 JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return out_path
