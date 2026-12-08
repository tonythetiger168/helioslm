"""Small offline regression cases; runnable with unittest, pytest and daily gate."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from helioslm_v5.eval.eval_comparison import audit_comparison


def fixture(evidence_type="model_run"):
    # Synthetic inputs, never an actual model run; the label is varied to test
    # both schema policies. No score from these fixtures is evaluation evidence.
    return {
        "schema_version": 1, "evidence_type": evidence_type,
        "config": {
            "checkpoint_sha256": "a" * 64, "tokenizer_sha256": "b" * 64,
            "corpus_sha256": "c" * 64, "prompt_sha256": "d" * 64,
            "harness_revision": "e" * 40, "grader_revision": "f" * 40,
            "mode": "non_thinking", "temperature": 0, "top_p": 1,
            "top_k": 0, "presence_penalty": 0, "repetition_penalty": 1,
            "max_new_tokens": 32, "n_shot": 0, "stop_sequences": [],
            "dtype": "float32", "runtime": "test-runtime@1", "hardware": "CPU",
        },
        "plan": {"question_ids": ["q1", "q2"], "seeds": [0, 1], "samples_per_question": 1},
        "records": [
            {"question_id": q, "seed": s, "sample_index": 0, "text": "answer",
             "finish_reason": "stop", "correct": q == "q1", "output_tokens": 4,
             "repeated": False}
            for q in ("q1", "q2") for s in (0, 1)
        ],
    }


class TestEvalComparison(unittest.TestCase):
    def test_paired_order_invariance_and_no_mutation(self):
        a, b = fixture(), fixture()
        b["records"].reverse()
        b["plan"]["question_ids"].reverse()
        b["plan"]["seeds"].reverse()
        before = copy.deepcopy((a, b))
        report = audit_comparison(a, b)
        self.assertEqual(report["status"], "comparable")
        self.assertEqual(report["baseline"]["accuracy_all_attempts"], 0.5)
        self.assertEqual(report["accuracy_delta"], 0)
        self.assertEqual(report["baseline"]["config"], a["config"])
        self.assertEqual(report["baseline"]["plan"], a["plan"])
        report["baseline"]["config"]["stop_sequences"].append("changed")
        self.assertEqual((a, b), before)

    def test_missing_metadata_blocks_even_when_both_missing(self):
        for field in fixture()["config"]:
            with self.subTest(field=field):
                a = fixture()
                del a["config"][field]
                report = audit_comparison(a, copy.deepcopy(a))
                self.assertEqual(report["status"], "not_comparable")
                self.assertIsNone(report["accuracy_delta"])
                self.assertIn("baseline: missing config." + field, report["reasons"])

    def test_all_undeclared_differences_block(self):
        changes = {"mode": "thinking", "temperature": 0.6, "max_new_tokens": 64,
                   "checkpoint_sha256": "0" * 64, "runtime": "test-runtime@2",
                   "stop_sequences": ["END"]}
        for key, value in changes.items():
            with self.subTest(field=key):
                b = fixture()
                b["config"][key] = value
                report = audit_comparison(fixture(), b)
                self.assertEqual(report["status"], "not_comparable")
                self.assertIn(key, report["changed_fields"])
                self.assertIsNone(report["accuracy_delta"])

    def test_explicit_checkpoint_comparison(self):
        b = fixture()
        b["config"]["checkpoint_sha256"] = "0" * 64
        b["records"][2]["correct"] = True
        report = audit_comparison(fixture(), b, varying=["checkpoint_sha256"])
        self.assertEqual(report["status"], "comparable")
        self.assertEqual(report["accuracy_delta"], 0.25)
        self.assertEqual(report["provenance"], "declared_only_not_independently_verified")

    def test_token_budget_requires_separate_comparison_kind(self):
        b = fixture()
        b["config"].update(mode="thinking", temperature=0.6, max_new_tokens=64)
        changes = ["mode", "temperature", "max_new_tokens"]
        blocked = audit_comparison(fixture(), b, varying=changes)
        self.assertEqual(blocked["status"], "not_comparable")
        allowed = audit_comparison(fixture(), b, varying=changes,
                                   comparison_kind="recommended_config")
        self.assertEqual(allowed["status"], "comparable")
        self.assertEqual(set(allowed["changed_fields"]), set(changes))

    def test_task_and_grader_differences_cannot_be_waived(self):
        for field in ("corpus_sha256", "prompt_sha256", "tokenizer_sha256",
                      "harness_revision", "grader_revision", "n_shot"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_comparison(fixture(), fixture(), varying=[field])
        with self.assertRaises(ValueError):
            audit_comparison(fixture(), fixture(), varying=["mode", "mode"])

    def test_different_paired_plan_blocks(self):
        variants = []
        b = fixture()
        b["plan"]["seeds"] = [0]
        b["records"] = [r for r in b["records"] if r["seed"] == 0]
        variants.append(b)
        b = fixture()
        b["plan"]["question_ids"] = ["q1"]
        b["records"] = [r for r in b["records"] if r["question_id"] == "q1"]
        variants.append(b)
        b = fixture()
        b["plan"]["samples_per_question"] = 2
        b["records"] += [dict(r, sample_index=1) for r in b["records"]]
        variants.append(b)
        for b in variants:
            self.assertEqual(audit_comparison(fixture(), b)["status"], "not_comparable")

    def test_missing_attempt_does_not_inflate_accuracy(self):
        b = fixture()
        b["records"].pop()
        report = audit_comparison(fixture(), b)
        self.assertEqual(report["status"], "not_comparable")
        self.assertEqual(report["candidate"]["missing_attempts"], 1)
        self.assertIsNone(report["candidate"]["accuracy_all_attempts"])
        self.assertIsNone(report["candidate"]["mean_output_tokens_all_attempts"])

    def test_duplicate_attempt_rejected(self):
        b = fixture()
        b["records"][3] = copy.deepcopy(b["records"][0])
        with self.assertRaisesRegex(ValueError, "duplicate attempt"):
            audit_comparison(fixture(), b)

    def test_empty_error_truncated_repeated_stay_in_denominator(self):
        b = fixture()
        for row in b["records"]:
            row["correct"] = True
        b["records"][0]["text"] = " \n"
        b["records"][1]["finish_reason"] = "error"
        b["records"][2].update(finish_reason="length", repeated=True)
        summary = audit_comparison(b, b)["candidate"]
        self.assertEqual(summary["accuracy_all_attempts"], 0.5)
        self.assertEqual(summary["observed_attempts"], 4)
        self.assertEqual([summary[k] for k in ("empty", "error", "truncated", "repeated")],
                         [1, 1, 1, 1])
        self.assertEqual(summary["repetition_rate_all_attempts"], 0.25)
        self.assertEqual(summary["mean_output_tokens_all_attempts"], 4)

    def test_ungraded_answers_block_comparison(self):
        b = fixture()
        b["records"][0]["correct"] = None
        report = audit_comparison(fixture(), b)
        self.assertEqual(report["status"], "not_comparable")
        self.assertIsNone(report["candidate"]["accuracy_all_attempts"])
        self.assertIsNone(report["accuracy_delta"])

    def test_missing_observations_remain_unknown(self):
        b = fixture()
        del b["records"][0]["output_tokens"]
        del b["records"][1]["repeated"]
        report = audit_comparison(fixture(), b)
        self.assertEqual(report["status"], "comparable")
        self.assertIsNone(report["candidate"]["mean_output_tokens_all_attempts"])
        self.assertIsNone(report["candidate"]["repetition_rate_all_attempts"])
        self.assertEqual(report["candidate"]["repetition_unknown"], 1)

    def test_fixture_scores_suppressed_and_cannot_mix(self):
        b = fixture("schema_fixture")
        report = audit_comparison(b, b)
        self.assertEqual(report["status"], "comparable")
        self.assertIsNone(report["baseline"]["correct"])
        self.assertIsNone(report["baseline"]["accuracy_all_attempts"])
        self.assertIsNone(report["accuracy_delta"])
        self.assertEqual(audit_comparison(fixture(), b)["status"], "not_comparable")

    def test_invalid_config_scalars_rejected(self):
        cases = {"temperature": [True, -1, float("nan"), float("inf"), "0"],
                 "top_p": [0, 1.1, False], "top_k": [True, -1, 0.5],
                 "max_new_tokens": [0, False], "n_shot": [-1],
                 "presence_penalty": [float("nan")], "repetition_penalty": [0],
                 "checkpoint_sha256": ["main", "A" * 64], "harness_revision": ["HEAD"],
                 "runtime": [""], "hardware": [None], "dtype": [4],
                 "mode": ["unknown"], "stop_sequences": [[""], ["x", "x"], "END"]}
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    b = fixture()
                    b["config"][field] = value
                    audit_comparison(fixture(), b)

    def test_unknown_fields_rejected(self):
        for section in (None, "config", "plan", "record"):
            b = fixture()
            target = (b if section is None else b["records"][0] if section == "record"
                      else b[section])
            target["typo"] = 1
            with self.subTest(section=section), self.assertRaises(ValueError):
                audit_comparison(fixture(), b)

    def test_invalid_plan_rejected_without_allocating_product(self):
        for field, value in [("seeds", []), ("seeds", [True]), ("seeds", [0, 0]),
                             ("question_ids", ["q1", "q1"]), ("question_ids", []),
                             ("samples_per_question", False), ("samples_per_question", 0)]:
            b = fixture()
            b["plan"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                audit_comparison(fixture(), b)
        b = fixture()
        b["plan"]["samples_per_question"] = 10 ** 12
        self.assertEqual(audit_comparison(b, b)["status"], "not_comparable")

    def test_invalid_record_rejected(self):
        cases = {"seed": [True, 2], "sample_index": [True, -1, 1],
                 "question_id": ["other", []], "text": [None],
                 "finish_reason": ["timeout"], "correct": [1, "true"],
                 "repeated": [0], "output_tokens": [True, -1, 33, 1.2]}
        for field, values in cases.items():
            for value in values:
                b = fixture()
                b["records"][0][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    audit_comparison(fixture(), b)

    def test_cli_exit_codes_and_input_preservation(self):
        script = Path(__file__).resolve().parents[2] / "examples/analyze_eval_comparison.py"
        with tempfile.TemporaryDirectory() as directory:
            a, b, out = [Path(directory) / name for name in ("a.json", "b.json", "out.json")]
            a.write_text(json.dumps(fixture("schema_fixture")), encoding="utf-8")
            b.write_bytes(a.read_bytes())
            original = a.read_bytes()

            def run(*extra):
                return subprocess.run([sys.executable, "-I", str(script), "--baseline", str(a),
                                       "--candidate", str(b), *extra], capture_output=True,
                                      text=True, timeout=10)

            result = run("--out", str(out))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(out.read_text())
            self.assertIsNone(report["accuracy_delta"])
            self.assertEqual(report["input_sha256"]["baseline"], hashlib.sha256(original).hexdigest())
            self.assertEqual(run("--out", str(a)).returncode, 2)
            alias = Path(directory) / "alias.json"
            alias.hardlink_to(a)
            self.assertEqual(run("--out", str(alias)).returncode, 2)
            alias.unlink()
            self.assertEqual(a.read_bytes(), original)
            changed = fixture("schema_fixture")
            changed["records"].pop()
            b.write_text(json.dumps(changed), encoding="utf-8")
            result = run()
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "not_comparable")
            for raw in ('{"schema_version": NaN}', '{"x": 1, "x": 2}'):
                b.write_text(raw, encoding="utf-8")
                self.assertEqual(run().returncode, 2)
            self.assertEqual(a.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
