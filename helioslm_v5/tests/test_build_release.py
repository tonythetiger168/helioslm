"""v5.287: scripts/build_release.py (release notes + checksums).

The build itself needs setuptools>=77 and is run by hand for a release;
these tests cover the parts CI can check cheaply: the version is read
from version.py, docs/RELEASES.md has a section for the current major
line, and SHA256SUMS lines match hashlib.
"""
import hashlib
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "build_release", REPO / "scripts" / "build_release.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_current_version_matches_package():
    from helioslm_v5.version import __version__
    assert _mod().current_version(REPO) == __version__


def test_release_notes_section_for_current_major():
    m = _mod()
    v = m.current_version(REPO)
    md = (REPO / "docs" / "RELEASES.md").read_text(encoding="utf-8")
    notes = m.release_notes(md, v)
    assert notes.startswith(f"## V{v.split('.')[0]}")
    assert f"v{v}" in notes and "{version}" not in notes
    assert "## Code history" not in notes          # stops at next section


def test_release_notes_missing_major_raises():
    with pytest.raises(ValueError):
        _mod().release_notes("## V5 x\n", "9.1")


def test_sha256sums(tmp_path):
    a, b = tmp_path / "b.txt", tmp_path / "a.bin"
    a.write_text("hello")
    b.write_bytes(b"\x00\x01")
    out = _mod().sha256sums([a, b]).splitlines()
    ha = hashlib.sha256(bytes([0, 1])).hexdigest()
    hb = hashlib.sha256(b"hello").hexdigest()
    assert out == [f"{ha}  a.bin", f"{hb}  b.txt"]
