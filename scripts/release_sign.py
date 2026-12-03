#!/usr/bin/env python3
"""Post-quantum signatures for HeliosLM release files (ML-DSA-65, FIPS 204).

A release signs one file, ``SHA256SUMS.txt``, which lists the SHA-256 of
every other release file; checking the signature and then the checksums
covers the whole package. ML-DSA-65 is the NIST lattice signature at
security category 3; SHA-256 keeps about 128-bit preimage strength against
a quantum search, so the checksum list stays sound.

Needs ``cryptography>=48`` (ML-DSA) in the Python that runs it:

    pip install "cryptography>=48"
    # once, by the release owner; keep the private key off the repo
    python scripts/release_sign.py keygen --out-dir ~/helioslm-release-key
    # per release (build_release.py --sign-key does this step too)
    python scripts/release_sign.py sign --key ~/helioslm-release-key/helioslm-release-mldsa65.key.pem \
        dist/release/SHA256SUMS.txt
    # anyone, after downloading the release files
    python scripts/release_sign.py verify --pub docs/release-signing/helioslm-release-mldsa65.pub.pem \
        SHA256SUMS.txt SHA256SUMS.txt.mldsa65.sig
    sha256sum -c SHA256SUMS.txt

Signatures are pure ML-DSA with an empty context string. The private key
PEM is encrypted when ``RELEASE_KEY_PASSPHRASE`` is set in the
environment at keygen time, and read with the same variable when signing.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

SIG_SUFFIX = ".mldsa65.sig"
KEY_NAME = "helioslm-release-mldsa65"
SIG_HEADER = "-----BEGIN HELIOSLM ML-DSA-65 SIGNATURE-----"
SIG_FOOTER = "-----END HELIOSLM ML-DSA-65 SIGNATURE-----"


def _mldsa():
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError as e:  # cryptography missing or older than 48
        raise SystemExit("ML-DSA needs cryptography>=48: "
                         "pip install 'cryptography>=48'") from e
    return mldsa


def _passphrase() -> bytes | None:
    p = os.environ.get("RELEASE_KEY_PASSPHRASE")
    return p.encode() if p else None


def keygen(out_dir: Path) -> tuple[Path, Path]:
    from cryptography.hazmat.primitives import serialization as ser
    mldsa = _mldsa()
    key = mldsa.MLDSA65PrivateKey.generate()
    pw = _passphrase()
    enc = ser.BestAvailableEncryption(pw) if pw else ser.NoEncryption()
    out_dir.mkdir(parents=True, exist_ok=True)
    priv = out_dir / f"{KEY_NAME}.key.pem"
    pub = out_dir / f"{KEY_NAME}.pub.pem"
    if priv.exists():
        raise SystemExit(f"{priv} exists; refusing to overwrite a signing key")
    fd = os.open(priv, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, enc))
    pub.write_bytes(key.public_key().public_bytes(
        ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo))
    return priv, pub


def encode_sig(sig: bytes) -> str:
    b = base64.b64encode(sig).decode()
    lines = [b[i:i + 64] for i in range(0, len(b), 64)]
    return "\n".join([SIG_HEADER, *lines, SIG_FOOTER]) + "\n"


def decode_sig(text: str) -> bytes:
    body = [ln.strip() for ln in text.strip().splitlines()]
    if not body or body[0] != SIG_HEADER or body[-1] != SIG_FOOTER:
        raise ValueError("not a HeliosLM ML-DSA-65 signature file")
    return base64.b64decode("".join(body[1:-1]), validate=True)


def sign(key_path: Path, target: Path) -> Path:
    from cryptography.hazmat.primitives import serialization as ser
    mldsa = _mldsa()
    key = ser.load_pem_private_key(key_path.read_bytes(), password=_passphrase())
    if not isinstance(key, mldsa.MLDSA65PrivateKey):
        raise SystemExit(f"{key_path} is not an ML-DSA-65 private key")
    sig_path = target.with_name(target.name + SIG_SUFFIX)
    sig_path.write_text(encode_sig(key.sign(target.read_bytes())), encoding="ascii")
    return sig_path


def verify(pub_path: Path, target: Path, sig_path: Path) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization as ser
    mldsa = _mldsa()
    pub = ser.load_pem_public_key(pub_path.read_bytes())
    if not isinstance(pub, mldsa.MLDSA65PublicKey):
        raise SystemExit(f"{pub_path} is not an ML-DSA-65 public key")
    try:
        pub.verify(decode_sig(sig_path.read_text(encoding="ascii")), target.read_bytes())
    except (InvalidSignature, ValueError):
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("sign")
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("file", type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--pub", type=Path, required=True)
    v.add_argument("file", type=Path)
    v.add_argument("sig", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "keygen":
        for p in keygen(a.out_dir):
            print(p)
    elif a.cmd == "sign":
        print(sign(a.key, a.file))
    else:
        ok = verify(a.pub, a.file, a.sig)
        print("OK: ML-DSA-65 signature valid" if ok else "BAD SIGNATURE")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
