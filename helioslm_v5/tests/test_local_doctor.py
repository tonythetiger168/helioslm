"""Local readiness checks must work before PyTorch is installed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "local_doctor.py"


class LocalDoctorTests(unittest.TestCase):
    def test_normal_python_discovers_metadata_without_importing_torch(self):
        """A synthetic distribution tests discovery, never model readiness."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            info = root / "torch-0.0.0.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: torch\nVersion: 0.0.0\n", encoding="utf-8")
            (root / "torch.py").write_text(
                "raise AssertionError('doctor must not import torch')\n", encoding="utf-8")
            checkpoint = root / "synthetic.pt"
            checkpoint.write_bytes(b"not a model")
            env = dict(os.environ, PYTHONPATH=str(root))
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--json", "--checkpoint", str(checkpoint)],
                capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["torch"],
                         {"status": "installed_unverified", "version": "0.0.0"})
        self.assertTrue(report["prerequisites_found"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["model_load_verified"])

    def run_doctor(self, *args, env=None):
        return subprocess.run([sys.executable, "-S", str(SCRIPT), "--json", *args],
                              capture_output=True, text=True, timeout=15, env=env)

    def test_uninstalled_environment_reports_actionable_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = str(Path(folder) / "missing.pt")
            result = self.run_doctor("--checkpoint", missing)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["ready"])
        self.assertEqual(report["checks"]["torch"]["status"], "missing")
        self.assertEqual(report["checks"]["checkpoint"]["status"], "missing")
        self.assertIn("next_steps", report)

    def test_existing_file_is_not_claimed_to_be_a_valid_model(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.write_bytes(b"not a model")
            result = self.run_doctor("--checkpoint", str(checkpoint))
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["checkpoint"]["status"], "found_unverified")
        self.assertFalse(report["model_load_verified"])
        self.assertFalse(report["ready"])

    def test_directory_cannot_be_mistaken_for_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_doctor("--checkpoint", folder)
        self.assertEqual(json.loads(result.stdout)["checks"]["checkpoint"]["status"],
                         "not_a_file")

    def test_help_works_without_dependencies(self):
        result = subprocess.run([sys.executable, "-S", str(SCRIPT), "--help"],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--checkpoint", result.stdout)

    def test_disk_budget_requires_target_and_rejects_negative_values(self):
        for args in (("--weights-bytes", "10"),
                     ("--disk-target", ".", "--weights-bytes", "-1"),
                     ("--reserve-bytes", "5")):
            result = self.run_doctor(*args)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_empty_disk_target_is_unreadable(self):
        result = self.run_doctor("--disk-target", "", "--weights-bytes", "1")
        self.assertEqual(result.returncode, 1, result.stderr)
        disk = json.loads(result.stdout)["checks"]["disk"]
        self.assertEqual(disk["status"], "unreadable")
        self.assertNotIn("free_bytes", disk)

    def test_disk_budget_cli_runs_without_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_doctor("--disk-target", folder,
                                     "--weights-bytes", "1400000000000",
                                     "--reserve-bytes", "10000000000")
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["disk"]["required_bytes"], 1410000000000)
        self.assertFalse(report["ready"])

    @unittest.skipUnless(os.name == "nt", "Windows home resolution uses environment variables")
    def test_unavailable_home_still_produces_json(self):
        home_vars = {"HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"}
        env = {key: value for key, value in os.environ.items()
               if key.upper() not in home_vars}
        result = self.run_doctor("--checkpoint", "~/model.pt", "--disk-target", "~",
                                 "--weights-bytes", "1", env=env)
        self.assertEqual(result.returncode, 1, result.stderr)
        checks = json.loads(result.stdout)["checks"]
        self.assertEqual(checks["checkpoint"]["status"], "unreadable")
        self.assertEqual(checks["disk"]["status"], "unreadable")
        self.assertNotIn("free_bytes", checks["disk"])

    def test_checkpoint_digest_matches_actual_file_bytes(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            payload = b"not a model; integrity only" * 50000
            checkpoint.write_bytes(payload)
            result = self.run_doctor("--checkpoint", str(checkpoint),
                                     "--checkpoint-sha256", hashlib.sha256(payload).hexdigest())
        self.assertEqual(result.returncode, 1, result.stderr)  # torch absent under -S
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["checkpoint"]["integrity"], "sha256_match")
        self.assertFalse(report["model_load_verified"])

    def test_checkpoint_digest_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.write_bytes(b"changed")
            result = self.run_doctor("--checkpoint", str(checkpoint),
                                     "--checkpoint-sha256", "0" * 64)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["checks"]["checkpoint"]["integrity"], "sha256_mismatch")
        self.assertFalse(report["prerequisites_found"])

    def test_mismatch_blocks_prerequisites_with_torch_metadata_present(self):
        from unittest.mock import patch
        from examples.local_doctor import inspect_local
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.write_bytes(b"changed")
            with patch("examples.local_doctor.metadata.version", return_value="test"):
                report = inspect_local(str(checkpoint), "0" * 64)
        self.assertEqual(report["checks"]["torch"]["status"], "installed_unverified")
        self.assertFalse(report["prerequisites_found"])
        self.assertFalse(report["ready"])

    def test_checkpoint_digest_requires_path_and_valid_sha256(self):
        for args in (("--checkpoint-sha256", "0" * 64),
                     ("--checkpoint", "model.pt", "--checkpoint-sha256", "not-a-hash")):
            result = self.run_doctor(*args)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_invalid_disk_budget_precedes_checkpoint_inspection(self):
        from unittest.mock import patch
        from examples.local_doctor import main
        with patch("examples.local_doctor.inspect_local") as inspect:
            with self.assertRaises(SystemExit) as failure:
                main(["--disk-target", ".", "--weights-bytes", "-1"])
        self.assertEqual(failure.exception.code, 2)
        inspect.assert_not_called()

    def test_direct_inspection_rejects_invalid_digest_before_metadata(self):
        from unittest.mock import patch
        from examples.local_doctor import inspect_local
        for path, digest in ((None, "0" * 64), ("model.pt", "invalid")):
            with self.subTest(path=path), patch("examples.local_doctor.metadata.version") as version:
                with self.assertRaises(ValueError):
                    inspect_local(path, digest)
                version.assert_not_called()

    def test_checkpoint_changed_during_hash_is_not_accepted(self):
        import hashlib
        from unittest.mock import patch
        from examples.local_doctor import inspect_local
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pt"
            checkpoint.write_bytes(b"old")
            real_sha = hashlib.sha256
            class ChangingDigest:
                def __init__(self):
                    self.digest = real_sha()
                def update(self, chunk):
                    self.digest.update(chunk)
                def hexdigest(self):
                    checkpoint.write_bytes(b"changed size")
                    return self.digest.hexdigest()
            with patch("examples.local_doctor.hashlib.sha256", ChangingDigest), patch("examples.local_doctor.metadata.version", return_value="test"):
                report = inspect_local(str(checkpoint), real_sha(b"old").hexdigest())
        self.assertEqual(report["checks"]["checkpoint"]["integrity"], "changed_during_hash")
        self.assertFalse(report["prerequisites_found"])

    def test_empty_checkpoint_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "empty.pt"
            checkpoint.touch()
            result = self.run_doctor("--checkpoint", str(checkpoint))
        self.assertEqual(json.loads(result.stdout)["checks"]["checkpoint"]["status"],
                         "empty")


if __name__ == "__main__":
    unittest.main()
