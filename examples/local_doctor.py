"""Offline prerequisites for local HeliosLM; no imports of model code.

This checks installation metadata and an optional checkpoint path only.
It does not load weights, contact services, install packages or probe CUDA.
"""
import argparse
import hashlib
import re
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil


def inspect_disk(target, weights_bytes, temporary_bytes=0, reserve_bytes=0):
    """Read current free space; explicit budgets are not model-size estimates."""
    for value in (weights_bytes, temporary_bytes, reserve_bytes):
        if type(value) is not int or value < 0:
            raise ValueError("Disk budgets must be non-negative integer bytes")
    if weights_bytes == 0:
        raise ValueError("weights_bytes must be positive")
    required = weights_bytes + temporary_bytes + reserve_bytes
    result = {"required_bytes": required, "model_load_verified": False,
              "scope": "Disk capacity only; no RAM, speed or model compatibility guarantee."}
    try:
        if target == "":
            raise OSError("Select an existing target directory")
        path = Path(target).expanduser()
        if not path.is_dir():
            raise OSError("Select an existing target directory")
        free = shutil.disk_usage(path).free
        result.update(free_bytes=free, status=("capacity_available_unverified"
                      if free >= required else "insufficient"))
    except (OSError, RuntimeError):
        result["status"] = "unreadable"
    return result


def inspect_local(checkpoint=None, checkpoint_sha256=None):
    if checkpoint_sha256 is not None:
        if checkpoint is None:
            raise ValueError("checkpoint_sha256 requires checkpoint")
        if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must contain exactly 64 hex digits")
    checks = {}
    next_steps = []
    try:
        version = metadata.version("torch")
        checks["torch"] = {"status": "installed_unverified", "version": version}
        next_steps.append("Run a separate torch import and CPU/CUDA smoke test.")
    except metadata.PackageNotFoundError:
        checks["torch"] = {"status": "missing"}
        next_steps.append("Prepare a compatible PyTorch environment; this command "
                          "does not install dependencies or change your CUDA build.")
    if checkpoint is None:
        checks["checkpoint"] = {"status": "not_selected"}
        next_steps.append("Select an existing trusted local checkpoint with --checkpoint.")
    else:
        try:
            path = Path(checkpoint).expanduser()
            if not path.exists():
                status = "missing"
            elif not path.is_file():
                status = "not_a_file"
            elif path.stat().st_size == 0:
                status = "empty"
            else:
                status = "found_unverified"
            checks["checkpoint"] = {"status": status}
            if checkpoint_sha256 is not None and status == "found_unverified":
                before = path.stat()
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                actual = digest.hexdigest()
                after = path.stat()
                changed = any(getattr(before, key) != getattr(after, key)
                              for key in ("st_size", "st_mtime_ns", "st_ctime_ns", "st_ino", "st_dev"))
                checks["checkpoint"].update(
                    sha256=actual,
                    integrity=("changed_during_hash" if changed else
                               "sha256_match" if actual == checkpoint_sha256.lower()
                               else "sha256_mismatch"))
        except (OSError, RuntimeError):
            checks["checkpoint"] = {"status": "unreadable"}
        next_steps.append("Verify checkpoint format, provenance and tokenizer "
                          "compatibility before a separate model-load test.")
    prerequisites_found = (
        checks["torch"]["status"] == "installed_unverified"
        and checks["checkpoint"]["status"] == "found_unverified"
        and (checkpoint_sha256 is None
             or checks["checkpoint"].get("integrity") == "sha256_match"))
    return {"schema_version": 1, "python": platform.python_version(),
            "platform": platform.system(), "checks": checks,
            "prerequisites_found": prerequisites_found,
            "ready": False, "model_load_verified": False,
            "next_steps": next_steps,
            "scope": "Offline discovery only; not a model-readiness or VRAM guarantee."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Existing trusted local checkpoint file")
    parser.add_argument("--checkpoint-sha256", help="Expected SHA256 from a trusted manifest; reads the entire file")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    parser.add_argument("--disk-target", help="Existing model destination directory")
    parser.add_argument("--weights-bytes", type=int, help="Expected full weight download bytes")
    parser.add_argument("--temporary-bytes", type=int, default=0)
    parser.add_argument("--reserve-bytes", type=int, default=0)
    args = parser.parse_args(argv)
    if args.checkpoint_sha256 is not None:
        if args.checkpoint is None:
            parser.error("--checkpoint-sha256 requires --checkpoint")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", args.checkpoint_sha256):
            parser.error("--checkpoint-sha256 must contain exactly 64 hex digits")
    disk_requested = args.disk_target is not None or args.weights_bytes is not None
    if disk_requested and (args.disk_target is None or args.weights_bytes is None):
        parser.error("--disk-target and --weights-bytes must be supplied together")
    if not disk_requested and (args.temporary_bytes or args.reserve_bytes):
        parser.error("Disk budgets require --disk-target and --weights-bytes")
    disk_ok = True
    if disk_requested:
        try:
            disk = inspect_disk(args.disk_target, args.weights_bytes,
                                args.temporary_bytes, args.reserve_bytes)
        except ValueError as error:
            parser.error(str(error))
    report = inspect_local(args.checkpoint, args.checkpoint_sha256)
    if disk_requested:
        report["checks"]["disk"] = disk
        disk_ok = disk["status"] == "capacity_available_unverified"
        report["prerequisites_found"] = report["prerequisites_found"] and disk_ok
        report["next_steps"].append("Disk budgets are caller supplied; verify full file sizes, "
                                    "conversion workspace and runtime memory separately.")
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2))
    else:
        print("HeliosLM local prerequisites (offline)")
        for name, check in report["checks"].items():
            print(f"{name}: {check['status']}")
            if "integrity" in check:
                print(f"checkpoint integrity: {check['integrity']}")
        print(report["scope"])
        for step in report["next_steps"]:
            print(f"- {step}")
    # 0 means prerequisites found, not that inference was verified.
    return 0 if report["prerequisites_found"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
