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

def test_build_keeps_existing_local_build_products(tmp_path, monkeypatch):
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
    for name in ("build", "unrelated.egg-info"):
        target = repo / name
        target.mkdir()
        (target / "keep").write_bytes(b"existing local output")

    out = tmp_path / "release"
    with pytest.raises(SystemExit, match="left untouched"):
        _mod().build(out, repo)
    assert not out.exists()
    for name in ("build", "unrelated.egg-info"):
        assert (repo / name / "keep").read_bytes() == b"existing local output"

def test_build_rejects_release_output_inside_cleanup_tree(tmp_path, monkeypatch):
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
    for output in ("build/release", "anything.egg-info/release"):
        with pytest.raises(SystemExit, match="scratch directories"):
            _mod().build(tmp_path / output, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
