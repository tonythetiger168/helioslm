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


def test_chat_stream_sse_text():
    spec = importlib.util.spec_from_file_location(
        "chat_stream", REPO / "examples" / "chat_stream.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lines = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}', b"",
             'data: {"choices":[{"delta":{"content":"台灣"}}]}'.encode(),
             'data: {"choices":[{"delta":{"content":"夜市"}}]}'.encode(), b"data: [DONE]"]
    assert "".join(m.sse_text(lines)) == "台灣夜市"


def _signer():
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    spec = importlib.util.spec_from_file_location(
        "release_sign", REPO / "scripts" / "release_sign.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_mldsa65_sign_verify_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("RELEASE_KEY_PASSPHRASE", raising=False)
    m = _signer()
    priv, pub = m.keygen(tmp_path / "key")
    assert oct(priv.stat().st_mode & 0o777) == "0o600"
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text("00" * 32 + "  a.whl\n")
    sig = m.sign(priv, sums)
    assert sig.name == "SHA256SUMS.txt.mldsa65.sig"
    assert len(m.decode_sig(sig.read_text())) == 3309      # FIPS 204 ML-DSA-65
    assert m.verify(pub, sums, sig)
    sums.write_text("11" * 32 + "  a.whl\n")                 # tampered list
    assert not m.verify(pub, sums, sig)
    with pytest.raises(SystemExit):                           # no overwrite
        m.keygen(tmp_path / "key")


def test_mldsa65_encrypted_key_and_wrong_key(tmp_path, monkeypatch):
    m = _signer()
    monkeypatch.setenv("RELEASE_KEY_PASSPHRASE", "pw-for-test")
    priv, _ = m.keygen(tmp_path / "a")
    assert b"ENCRYPTED" in priv.read_bytes()
    monkeypatch.delenv("RELEASE_KEY_PASSPHRASE")
    _, other_pub = m.keygen(tmp_path / "b")
    f = tmp_path / "x.txt"
    f.write_text("x")
    monkeypatch.setenv("RELEASE_KEY_PASSPHRASE", "pw-for-test")
    sig = m.sign(priv, f)
    assert not m.verify(other_pub, f, sig)


def test_published_release_public_key_is_mldsa65():
    m = _signer()
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric import mldsa
    pem = REPO / "docs" / "release-signing" / "helioslm-release-mldsa65.pub.pem"
    assert isinstance(ser.load_pem_public_key(pem.read_bytes()),
                      mldsa.MLDSA65PublicKey)
    assert m.KEY_NAME in pem.name

@pytest.mark.parametrize("name", ["build", "unrelated.egg-info"])
@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_build_keeps_existing_local_build_products(tmp_path, monkeypatch, name, kind):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(
        __version__="84.0",
        build_meta=SimpleNamespace(
            build_sdist=lambda _: pytest.fail("backend called on dirty checkout"),
            build_wheel=lambda _: pytest.fail("backend called on dirty checkout"),
        ),
    ))
    repo = tmp_path / "repo"
    (repo / "helioslm_v5").mkdir(parents=True)
    (repo / "helioslm_v5" / "version.py").write_text('__version__ = "5.287"\n')
    target = repo / name
    canary = b"existing local output"
    if kind == "directory":
        target.mkdir()
        (target / "keep").write_bytes(canary)
    elif kind == "file":
        target.write_bytes(canary)
    else:
        try:
            target.symlink_to(tmp_path / "missing", target_is_directory=True)
        except OSError:
            pytest.skip("creating symlinks is not permitted on this host")

    out = tmp_path / "release"
    with pytest.raises(SystemExit, match="left untouched"):
        _mod().build(out, repo)
    assert not out.exists()
    if kind == "directory":
        assert (target / "keep").read_bytes() == canary
    elif kind == "file":
        assert target.read_bytes() == canary
    else:
        assert target.is_symlink()
        assert target.readlink() == tmp_path / "missing"


@pytest.mark.parametrize("output", [
    "build", "build/release", "anything.egg-info/release",
    "BUILD/release", "anything.EGG-INFO/release",
])
def test_build_rejects_release_output_inside_cleanup_tree(tmp_path, monkeypatch, output):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(
        __version__="84.0",
        build_meta=SimpleNamespace(
            build_sdist=lambda _: pytest.fail("backend called for unsafe output"),
            build_wheel=lambda _: pytest.fail("backend called for unsafe output"),
        ),
    ))
    (tmp_path / "helioslm_v5").mkdir()
    (tmp_path / "helioslm_v5" / "version.py").write_text('__version__ = "5.287"\n')
    with pytest.raises(SystemExit, match="scratch directories"):
        _mod().build(tmp_path / output, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("failure", [None, "sdist", "wheel"])
@pytest.mark.parametrize("inside", [False, True])
def test_build_cleans_only_new_scratch_products(tmp_path, monkeypatch, failure, inside):
    """A fake backend checks lifecycle without installing/building a package."""
    import os
    import sys
    from types import SimpleNamespace

    repo = tmp_path / "repo"
    (repo / "helioslm_v5").mkdir(parents=True)
    (repo / "helioslm_v5" / "version.py").write_text('__version__ = "5.287"\n')
    (repo / "docs").mkdir()
    (repo / "docs" / "RELEASES.md").write_text("## V5 v{version}\nNotes\n")
    canary = repo / "keep"
    canary.write_bytes(b"unrelated")
    out = (repo if inside else tmp_path) / "release"
    calls = []

    def backend(stage, filename):
        def run(destination):
            assert Path.cwd() == repo
            calls.append(stage)
            for name in ("build", "helioslm.egg-info"):
                (repo / name).mkdir(exist_ok=True)
                (repo / name / "generated").write_bytes(b"temporary")
            if failure == stage:
                raise RuntimeError(f"backend {stage} failed")
            (Path(destination) / filename).write_bytes(b"abc")
            return filename
        return run

    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(
        __version__="84.0", build_meta=SimpleNamespace(
            build_sdist=backend("sdist", "helioslm.tar.gz"),
            build_wheel=backend("wheel", "helioslm.whl"))))
    cwd = os.getcwd()
    if failure:
        with pytest.raises(RuntimeError, match=f"backend {failure} failed"):
            _mod().build(out, repo)
        assert not list(out.iterdir())
    else:
        files = _mod().build(out, repo)
        assert {p.name for p in files} == {
            "helioslm.tar.gz", "helioslm.whl", "RELEASE_NOTES.md", "SHA256SUMS.txt"}
        # SHA-256's standard 'abc' known vector is independent of sha256sums().
        digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        sums = (out / "SHA256SUMS.txt").read_text().splitlines()
        for name in ("helioslm.tar.gz", "helioslm.whl"):
            assert (out / name).read_bytes() == b"abc"
            assert f"{digest}  {name}" in sums
        assert (out / "RELEASE_NOTES.md").read_text() == "## V5 v5.287\nNotes\n"
    assert calls == (["sdist"] if failure == "sdist" else ["sdist", "wheel"])
    assert os.getcwd() == cwd
    assert not (repo / "build").exists()
    assert not list(repo.glob("*.egg-info"))
    assert canary.read_bytes() == b"unrelated"

def test_committed_release_files_verify():
    """v5.290: every release/v<version>/ folder that the Publish release
    workflow can publish verifies against the published public key and
    its own SHA256SUMS, and names a full commit SHA to tag."""
    import re
    m = _signer()
    pub = REPO / "docs" / "release-signing" / "helioslm-release-mldsa65.pub.pem"
    dirs = sorted((REPO / "release").glob("v*"))
    assert dirs, "no release/v<version>/ folder"
    for d in dirs:
        sums = d / "SHA256SUMS.txt"
        assert m.verify(pub, sums, d / "SHA256SUMS.txt.mldsa65.sig"), d
        for line in sums.read_text().splitlines():
            digest, name = line.split("  ", 1)
            data = (d / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, name
        assert re.fullmatch(r"[0-9a-f]{40}", (d / "COMMIT").read_text().strip())
        assert not list(d.glob("*.key*")), "private key must never be committed"
