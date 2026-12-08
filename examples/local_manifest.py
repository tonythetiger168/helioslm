"""Verify explicitly listed local package files without loading model code.

Usage: python examples/local_manifest.py ROOT MANIFEST.json
Schema: {"schema_version": 1, "files": [{"path": "model.bin", "bytes": 1,
"sha256": "<64 hex digits>"}]}. Manifest provenance must be trusted separately.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def validate_path(name):
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute() or any(x in ("", ".", "..") for x in name.split("/"))):
        raise ValueError("File paths must be relative portable paths")
    for part in name.split("/"):
        # Win32 aliases and devices are not portable package file names.
        stem = part.split(".", 1)[0].upper()
        if (part.endswith((".", " ")) or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                or stem in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
                or re.fullmatch(r"(?:COM|LPT)[1-9¹²³]", stem)):
            raise ValueError("File paths must not contain Windows aliases or device names")


def inspect_manifest(root, manifest, required_paths=None):
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Expected manifest schema_version 1")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest files must be a nonempty list")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid file entry")
        name = entry.get("path")
        validate_path(name)
        if name.casefold() in seen:
            raise ValueError("Duplicate file path")
        seen.add(name.casefold())
        if type(entry.get("bytes")) is not int or entry["bytes"] < 0:
            raise ValueError("File bytes must be nonnegative integers")
        if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"]):
            raise ValueError("Invalid SHA256")
    if required_paths is None:
        required_paths = []
    if not isinstance(required_paths, (list, tuple)):
        raise ValueError("required_paths must be a list or tuple")
    for name in required_paths:
        validate_path(name)
    listed = {entry["path"] for entry in entries}
    missing_required = sorted(set(required_paths) - listed)
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise ValueError("Root must be an existing directory")
    results = []
    for entry in entries:
        item = {"path": entry["path"]}
        try:
            path = (base / entry["path"]).resolve()
            if not path.is_relative_to(base):
                item["status"] = "outside_root"
            elif not path.exists():
                item["status"] = "missing"
            elif not path.is_file():
                item["status"] = "not_a_file"
            else:
                before = path.stat()
                digest = hashlib.sha256()
                count = 0
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024*1024), b""):
                        count += len(chunk)
                        digest.update(chunk)
                after = path.stat()
                actual = digest.hexdigest()
                changed = any(getattr(before, key) != getattr(after, key) for key in
                              ("st_size", "st_mtime_ns", "st_ctime_ns", "st_ino", "st_dev"))
                item.update(bytes=count, sha256=actual,
                            status=("changed_during_hash" if changed else "match" if
                                    count == entry["bytes"] and actual == entry["sha256"].lower() else "mismatch"))
        except (OSError, RuntimeError):
            item["status"] = "unreadable"
        results.append(item)
    return {"schema_version": 1, "files": results,
            "missing_required_paths": missing_required,
            "integrity_verified": not missing_required and all(x["status"] == "match" for x in results),
            "model_load_verified": False,
            "scope": "Listed bytes only; no manifest authenticity, package completeness, atomic snapshot or model compatibility guarantee."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("manifest")
    parser.add_argument("--require-file", action="append", default=[],
                        help="Required manifest path; repeat for every required file (exact case)")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        report = inspect_manifest(args.root, manifest, args.require_file)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["integrity_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
