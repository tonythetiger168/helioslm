"""Offline package integrity regression cases; synthetic bytes only."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from examples import local_manifest


class ManifestTests(unittest.TestCase):
    def test_package_results_preserve_each_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.bin").write_bytes(b"weights")
            (root / "tokenizer.json").write_bytes(b"tokenizer")
            entries = [{"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                       for name, data in [("model.bin", b"weights"), ("tokenizer.json", b"tokenizer")]]
            good = local_manifest.inspect_manifest(root, {"schema_version": 1, "files": entries})
            self.assertTrue(good["integrity_verified"])
            self.assertFalse(good["model_load_verified"])
            (root / "tokenizer.json").write_bytes(b"corrupted")
            bad = local_manifest.inspect_manifest(root, {"schema_version": 1, "files": entries})
            self.assertFalse(bad["integrity_verified"])
            self.assertEqual(bad["files"][1]["status"], "mismatch")
            (root / "tokenizer.json").unlink()
            missing = local_manifest.inspect_manifest(root, {"schema_version": 1, "files": entries})
            self.assertEqual(missing["files"][1]["status"], "missing")

    def test_rejects_invalid_or_escaping_manifest(self):
        for files in [[], [{"path": "../secret", "bytes": 1, "sha256": "0"*64}],
                      [{"path": "C:/secret", "bytes": 1, "sha256": "0"*64}],
                      [{"path": "x", "bytes": True, "sha256": "0"*64}],
                      [{"path": "x", "bytes": 1, "sha256": "invalid"}]]:
            with self.subTest(files=files), self.assertRaises(ValueError):
                local_manifest.inspect_manifest(".", {"schema_version": 1, "files": files})

    def test_rejects_windows_aliases_and_device_paths_before_io(self):
        from unittest.mock import patch
        names = ["model.bin.", "model.bin ", "NUL", "aux.json", "COM1.bin", "dir/LPT9", "bad?name", "bad" + chr(0) + "name"]
        for name in names:
            with self.subTest(name=name), patch.object(local_manifest.Path, "resolve", side_effect=AssertionError("filesystem reached before path validation")) as resolve:
                with self.assertRaises(ValueError):
                    local_manifest.inspect_manifest(".", {"schema_version": 1, "files": [
                        {"path": name, "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}]})
                resolve.assert_not_called()

    def test_required_files_cannot_be_omitted_from_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.bin").write_bytes(b"weights")
            manifest = {"schema_version": 1, "files": [{"path": "model.bin", "bytes": 7,
                        "sha256": hashlib.sha256(b"weights").hexdigest()}]}
            report = local_manifest.inspect_manifest(root, manifest,
                        required_paths=["model.bin", "tokenizer.json"])
            self.assertFalse(report["integrity_verified"])
            self.assertEqual(report["missing_required_paths"], ["tokenizer.json"])
            complete = local_manifest.inspect_manifest(root, manifest, required_paths=["model.bin"])
            self.assertTrue(complete["integrity_verified"])

    def test_invalid_required_path_is_rejected_before_io(self):
        from unittest.mock import patch
        manifest = {"schema_version": 1, "files": [{"path": "model.bin", "bytes": 0, "sha256": "0"*64}]}
        with patch.object(local_manifest.Path, "resolve", side_effect=AssertionError("filesystem accessed")):
            with self.assertRaises(ValueError):
                local_manifest.inspect_manifest(".", manifest, required_paths=["../tokenizer"])
