"""Offline, fail-closed audit of paired generation evaluations.

This validates *declared* provenance and saved attempts, not the actual model
weights, runtime settings, grader quality or statistical significance. No model,
network or optional dependency is used. See docs/EVAL_COMPARISON.md for schema.
"""

import copy
import math
import re


_HASHES = {
    "checkpoint_sha256": 64, "tokenizer_sha256": 64,
    "corpus_sha256": 64, "prompt_sha256": 64,
    "harness_revision": 40, "grader_revision": 40,
}
_NUMBERS = {
    "temperature", "top_p", "presence_penalty", "repetition_penalty",
}
_INTEGERS = {"top_k", "max_new_tokens", "n_shot"}
_STRINGS = {"mode", "dtype", "runtime", "hardware"}
_CONFIG_FIELDS = set(_HASHES) | _NUMBERS | _INTEGERS | _STRINGS | {"stop_sequences"}
_VARY_FIELDS = (_NUMBERS | _STRINGS | {"checkpoint_sha256", "top_k",
                                       "max_new_tokens", "stop_sequences"})


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _strings(value):
    return (type(value) is list and all(type(v) is str and v.strip() for v in value)
            and len(value) == len(set(value)))


def _validate_config(config):
    _require(type(config) is dict, "config must be an object")
    _require(not set(config) - _CONFIG_FIELDS, "unknown config fields")
    # Missing values block comparison; malformed supplied values are errors.
    for key, value in config.items():
        if key in _HASHES:
            valid = (type(value) is str
                     and re.fullmatch(r"[0-9a-f]{%d}" % _HASHES[key], value))
        elif key in _NUMBERS:
            valid = type(value) is int or (type(value) is float and math.isfinite(value))
            if valid:
                if key == "temperature":
                    valid = value >= 0
                elif key == "top_p":
                    valid = 0 < value <= 1
                elif key == "repetition_penalty":
                    valid = value > 0
        elif key in _INTEGERS:
            valid = _integer(value, 1 if key == "max_new_tokens" else 0)
        elif key in _STRINGS:
            valid = type(value) is str and bool(value.strip())
            if key == "mode":
                valid = value in ("thinking", "non_thinking", "not_applicable")
        else:
            valid = _strings(value)
        _require(valid, "invalid config." + key)


def _audit_run(run):
    _require(type(run) is dict, "run must be an object")
    _require(set(run) == {"schema_version", "evidence_type", "config", "plan", "records"},
             "run requires schema_version, evidence_type, config, plan and records only")
    _require(type(run["schema_version"]) is int and run["schema_version"] == 1,
             "schema_version must be 1")
    _require(run["evidence_type"] in ("model_run", "schema_fixture"),
             "evidence_type must be model_run or schema_fixture")
    config, plan, records = run["config"], run["plan"], run["records"]
    _validate_config(config)
    _require(type(plan) is dict and set(plan) == {
        "question_ids", "seeds", "samples_per_question"}, "invalid plan fields")
    _require(_strings(plan["question_ids"]) and plan["question_ids"],
             "question_ids must be a nonempty unique string list")
    seeds = plan["seeds"]
    _require(type(seeds) is list and seeds and all(_integer(s) for s in seeds)
             and len(seeds) == len(set(seeds)), "seeds must be unique nonnegative integers")
    count = plan["samples_per_question"]
    _require(_integer(count, 1), "samples_per_question must be a positive integer")
    _require(type(records) is list, "records must be a list")
    # Do not expand the declared Cartesian product: a bad plan must not allocate
    # unbounded memory. Unique valid keys plus the count establish full coverage.
    expected = len(plan["question_ids"]) * len(seeds) * count
    questions, seed_set, seen = set(plan["question_ids"]), set(seeds), set()
    totals = dict(empty=0, error=0, truncated=0, repeated=0,
                  repetition_unknown=0, grade_unknown=0, correct=0)
    token_counts = []
    for row in records:
        required = {"question_id", "seed", "sample_index", "text", "finish_reason", "correct"}
        optional = {"output_tokens", "repeated"}
        _require(type(row) is dict and required <= set(row)
                 and not set(row) - required - optional, "invalid record fields")
        _require(type(row["question_id"]) is str and row["question_id"] in questions,
                 "record question_id is outside plan")
        _require(_integer(row["seed"]) and row["seed"] in seed_set,
                 "record seed is outside plan")
        _require(_integer(row["sample_index"]) and row["sample_index"] < count,
                 "record sample_index is outside plan")
        key = (row["question_id"], row["seed"], row["sample_index"])
        _require(key not in seen, "duplicate attempt: " + str(key))
        seen.add(key)
        _require(type(row["text"]) is str, "record text must be a string")
        _require(row["finish_reason"] in ("stop", "length", "error"),
                 "invalid finish_reason")
        _require(row["correct"] is None or type(row["correct"]) is bool,
                 "correct must be boolean or null")
        repeated = row.get("repeated")
        _require(repeated is None or type(repeated) is bool,
                 "repeated must be boolean or null")
        tokens = row.get("output_tokens")
        _require(tokens is None or _integer(tokens), "invalid output_tokens")
        if tokens is not None and "max_new_tokens" in config:
            _require(tokens <= config["max_new_tokens"], "output_tokens exceeds declared cap")
        token_counts.append(tokens)
        empty, error = not row["text"].strip(), row["finish_reason"] == "error"
        totals["empty"] += empty
        totals["error"] += error
        totals["truncated"] += row["finish_reason"] == "length"
        totals["repeated"] += repeated is True
        totals["repetition_unknown"] += repeated is None
        # An empty/error attempt is a failure even if a faulty grader says True.
        # Truncated/repeated attempts stay in the denominator with their grade.
        if not empty and not error:
            totals["grade_unknown"] += row["correct"] is None
            totals["correct"] += row["correct"] is True
    complete = len(seen) == expected
    model_evidence = run["evidence_type"] == "model_run"
    accuracy = (totals["correct"] / expected
                if complete and not totals["grade_unknown"] and model_evidence else None)
    mean_tokens = (sum(token_counts) / expected
                   if complete and all(t is not None for t in token_counts) else None)
    reasons = ["missing config." + k for k in sorted(_CONFIG_FIELDS - set(config))]
    if not complete:
        reasons.append(f"incomplete attempts: observed {len(seen)}, expected {expected}")
    if totals["grade_unknown"]:
        reasons.append("ungraded nonempty, nonerror attempts")
    summary = {
        "evidence_type": run["evidence_type"],
        "config": copy.deepcopy(config), "plan": copy.deepcopy(plan),
        "expected_attempts": expected,
        "observed_attempts": len(seen), "missing_attempts": expected - len(seen),
        **totals, "accuracy_all_attempts": accuracy,
        "mean_output_tokens_all_attempts": mean_tokens,
        "repetition_rate_all_attempts": (totals["repeated"] / expected
                                         if complete and not totals["repetition_unknown"] else None),
    }
    # Fixture correctness counts must not look like model scores either.
    if not model_evidence:
        summary["correct"] = None
    return summary, reasons


def audit_comparison(baseline, candidate, *, varying=(), comparison_kind="equal_budget"):
    """Return an audit; malformed input raises ValueError, gaps block comparison.

    ``varying`` names explicitly permitted config differences. It cannot waive
    task/tokenizer/harness/grader or paired coverage mismatches. ``equal_budget``
    always requires matching max_new_tokens. No statistical/causal claim is made.
    """
    _require(comparison_kind in ("equal_budget", "recommended_config"),
             "invalid comparison_kind")
    _require(type(varying) in (list, tuple) and all(type(k) is str for k in varying),
             "varying must be a list/tuple of config field names")
    _require(set(varying) <= _VARY_FIELDS and len(set(varying)) == len(varying),
             "invalid or duplicate varying fields")
    left, left_reasons = _audit_run(baseline)
    right, right_reasons = _audit_run(candidate)
    reasons = (["baseline: " + r for r in left_reasons]
               + ["candidate: " + r for r in right_reasons])
    if baseline["evidence_type"] != candidate["evidence_type"]:
        reasons.append("evidence_type differs")
    # Lists are sets in the paired plan; input order carries no meaning.
    for key in ("question_ids", "seeds"):
        if set(baseline["plan"][key]) != set(candidate["plan"][key]):
            reasons.append("plan." + key + " differs")
    if baseline["plan"]["samples_per_question"] != candidate["plan"]["samples_per_question"]:
        reasons.append("plan.samples_per_question differs")
    changed = {}
    for key in sorted(_CONFIG_FIELDS):
        a, b = baseline["config"].get(key), candidate["config"].get(key)
        if a != b:
            changed[key] = {"baseline": a, "candidate": b}
            if key not in varying:
                reasons.append("undeclared config difference: " + key)
            elif key == "max_new_tokens" and comparison_kind == "equal_budget":
                reasons.append("equal_budget requires matching max_new_tokens")
    comparable = not reasons
    delta = (right["accuracy_all_attempts"] - left["accuracy_all_attempts"]
             if comparable and left["accuracy_all_attempts"] is not None
             and right["accuracy_all_attempts"] is not None else None)
    return {
        "schema_version": 1, "status": "comparable" if comparable else "not_comparable",
        "comparison_kind": comparison_kind, "declared_varying": sorted(varying),
        "changed_fields": changed, "reasons": reasons,
        "baseline": left, "candidate": right, "accuracy_delta": delta,
        "provenance": "declared_only_not_independently_verified",
        "limitations": [
            "Matching metadata does not verify the actual weights, settings or grader.",
            "No significance, statistical equivalence or causal improvement is established.",
            "Schema fixtures are not model evaluation evidence.",
        ],
    }
