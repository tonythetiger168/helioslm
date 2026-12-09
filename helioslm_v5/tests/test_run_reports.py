"""Checks for the run acceptance reports in docs/runs/."""
import re
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "docs" / "runs"
REPORTS = ["T2_EPOCH_REPORT.md", "HDL_ROUTE_A1_REPORT.md"]
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")


def _text(name):
    return (RUNS / name).read_text(encoding="utf-8")


def test_reports_listed_in_index():
    index = _text("README.md")
    for name in REPORTS:
        assert (RUNS / name).is_file(), name
        assert f"]({name})" in index, name


def test_each_report_pins_a_checkpoint_sha256():
    for name in REPORTS:
        assert HEX64.search(_text(name)), name


def test_a1_report_hashes_are_well_formed():
    text = _text("HDL_ROUTE_A1_REPORT.md")
    rows = [
        line for line in text.splitlines()
        if line.startswith("| ") and HEX64.search(line)
    ]
    assert rows
    assert len(rows) >= 15  # 5 checkpoint files + 10 run files
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 2, row
        assert re.fullmatch(r"[0-9a-f]{64}", cells[1]), row


def test_reports_keep_public_text_rules():
    banned = re.compile(r"beat|surpass|outperform", re.IGNORECASE)
    for name in REPORTS + ["README.md"]:
        assert not banned.search(_text(name)), name
