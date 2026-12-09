#!/usr/bin/env python3
"""Build the HeliosLM release package for the current version.

Writes into ``--out`` (default ``dist/release``):

- ``helioslm-<version>.tar.gz``: source distribution
- ``helioslm-<version>-py3-none-any.whl``: wheel (``helioslm_v5`` package)
- ``RELEASE_NOTES.md``: the current major line's section of
  ``docs/RELEASES.md`` with the version filled in
- ``SHA256SUMS.txt``: one ``<sha256>  <file>`` line per file above
- ``SHA256SUMS.txt.mldsa65.sig``: with ``--sign-key``, a post-quantum
  ML-DSA-65 signature of the checksum list (``scripts/release_sign.py``)

Uses setuptools' PEP 517 backend in this interpreter, so no extra build
tool is installed. Run from a disposable checkout without concurrent builds.
The GitHub Release is made by hand from these files;
the tag is ``release-v<version>`` (plain ``v1.x`` tags belong to the old
plugin harness).

    python scripts/build_release.py --out dist/release \
        --sign-key ~/helioslm-release-key/helioslm-release-mldsa65.key.pem
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def current_version(repo: Path = REPO) -> str:
    text = (repo / "helioslm_v5" / "version.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("no __version__ in helioslm_v5/version.py")
    return m.group(1)


def release_notes(releases_md: str, version: str) -> str:
    """Return the ``## V<major>`` section of docs/RELEASES.md for
    ``version``, with ``{version}`` replaced. Raises if it is missing."""
    major = version.split(".")[0]
    m = re.search(rf"^## V{re.escape(major)}\b.*?(?=^## |\Z)",
                  releases_md, re.M | re.S)
    if not m:
        raise ValueError(f"docs/RELEASES.md has no '## V{major}' section")
    return m.group(0).replace("{version}", version).rstrip() + "\n"


def sha256sums(paths: list[Path]) -> str:
    lines = []
    for p in sorted(paths, key=lambda q: q.name):
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.name}")
    return "\n".join(lines) + "\n"


def build(out: Path, repo: Path = REPO, sign_key: Path | None = None) -> list[Path]:
    import setuptools
    from setuptools import build_meta

    if int(setuptools.__version__.split(".")[0]) < 77:
        raise SystemExit(f"setuptools {setuptools.__version__} is too old for "
                         "pyproject.toml's SPDX licence field: "
                         "pip install 'setuptools>=77'")

    version = current_version(repo)
    # Refuse an already populated build tree before setuptools or cleanup
    # can touch it. Release builds are intended for a disposable checkout.
    build_dir = repo / "build"
    target = out.resolve()
    clean_root = repo.resolve()
    if target == build_dir.resolve() or (
        target.is_relative_to(clean_root)
        and target != clean_root
        # Conservatively reject case aliases on every OS so paths accepted
        # on POSIX cannot become cleanup targets on Windows.
        and (target.relative_to(clean_root).parts[0].casefold() == "build"
             or target.relative_to(clean_root).parts[0].casefold().endswith(".egg-info"))
    ):
        raise SystemExit("Release output must not be inside setuptools scratch directories")
    existing = list(repo.glob("*.egg-info"))
    if build_dir.exists() or build_dir.is_symlink():
        existing.append(build_dir)
    if existing:
        names = ", ".join(sorted(p.name for p in existing))
        raise SystemExit(f"Release build needs a clean checkout; existing {names} left untouched")
    out.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(repo)
        try:
            sdist = build_meta.build_sdist(tmp)
            wheel = build_meta.build_wheel(tmp)
        finally:
            os.chdir(cwd)
            shutil.rmtree(repo / "build", ignore_errors=True)
            for egg in repo.glob("*.egg-info"):
                shutil.rmtree(egg, ignore_errors=True)
        files = []
        for name in (sdist, wheel):
            dst = out / name
            shutil.copy2(Path(tmp) / name, dst)
            files.append(dst)
    notes = out / "RELEASE_NOTES.md"
    notes.write_text(release_notes(
        (repo / "docs" / "RELEASES.md").read_text(encoding="utf-8"),
        version), encoding="utf-8")
    files.append(notes)
    sums = out / "SHA256SUMS.txt"
    sums.write_text(sha256sums(files), encoding="utf-8")
    files.append(sums)
    if sign_key is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import release_sign
        files.append(release_sign.sign(sign_key, sums))
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "dist" / "release")
    ap.add_argument("--sign-key", type=Path, default=None,
                    help="ML-DSA-65 private key PEM; signs SHA256SUMS.txt")
    args = ap.parse_args(argv)
    for p in build(args.out, sign_key=args.sign_key):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
