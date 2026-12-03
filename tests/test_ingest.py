"""Unit tests for OSF archive ingestion and prompt stripping."""

from pathlib import Path

from physics_olympiad_eval.config import REPO_ROOT
from physics_olympiad_eval.ingest import load_all_solutions, strip_o1_prompt_and_chrome


def test_strip_o1_prompt_removes_chrome_and_keeps_math():
    sample = (
        "Du bist ein Experte im Lösen physikalischer Probleme.\n"
        "Am 19. April 2021 hob erstmals ein von Menschen entwickeltes Fluggerät auf dem Mars ab.\n"
        "g_Mars = 3,69 m/s^2\n"
        "Printed using Save ChatGPT as PDF, powered by PDFCrowd HTML to PDF API. 1/3\n"
        "ChatGPT kann Fehler machen. Überprüfe wichtige Informationen.\n"
    )
    cleaned = strip_o1_prompt_and_chrome(sample, "HEL")
    assert "Du bist ein Experte" not in cleaned
    assert "PDFCrowd" not in cleaned
    assert "g_Mars = 3,69 m/s^2" in cleaned


def test_osf_archive_exists_and_loads_600_records():
    archive = REPO_ROOT / "data" / "hbc3p-osfstorage-archive.zip"
    assert archive.exists()
    records = load_all_solutions(archive_path=archive, include_thinking=False)
    assert len(records) == 600
    assert all(r.char_count > 0 for r in records)
