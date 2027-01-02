"""v5.155 (2026-10-26): fold upstream's pytest-style sidecar suites into
the daily TESTS registry.

Gap: upstream lands new subsystems with standalone pytest files
(test_zhtw_corpus.py / T148, test_api_accounting.py — both v5.154) that
CI's pytest step collects but the mandated daily gate
(`python -m helioslm_v5.tests.test_v5`) never executes. A regression in
either subsystem would pass the daily gate unnoticed.

Each wrapper below calls the sidecar file's test functions directly
(parametrized ones get their full parameter lists; the tmp_path fixture
gets a real TemporaryDirectory) and — loud-error — pins the exact set of
test_* functions it covers, so the day upstream ADDS a test function the
daily suite fails with a clear "register it" message instead of silently
under-covering.
"""

import tempfile
from pathlib import Path

from helioslm_v5.tests.case_common import _pass


def _drift_guard(module, expected):
    got = {n for n in vars(module) if n.startswith("test_")}
    assert got == expected, (
        f"{module.__name__} test functions drifted: "
        f"new={sorted(got - expected)} gone={sorted(expected - got)} — "
        "register the new ones in case_upstream_suites.py")


_MISSING = object()


class _MonkeyPatch:
    """Subset of pytest's monkeypatch fixture used by the wrapped
    sidecar suites (limitations round 2026-10-29): ``setattr`` /
    ``setitem`` with LIFO ``undo``. The suites run sequentially in one
    process, so every user must undo before returning control.
    2026-11-04: ``setenv`` / ``delenv`` for the OpenAI-adapter wire test
    in test_hsh_loop (environment variables go through the same
    item-undo machinery)."""

    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        self._undo.append(("attr", obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def setitem(self, mapping, key, value):
        self._undo.append(("item", mapping, key, mapping.get(key, _MISSING)))
        mapping[key] = value

    def setenv(self, name, value):
        import os
        self.setitem(os.environ, name, value)

    def delenv(self, name):
        import os
        self._undo.append(("item", os.environ, name,
                           os.environ.get(name, _MISSING)))
        del os.environ[name]

    def undo(self):
        while self._undo:
            kind, obj, name, old = self._undo.pop()
            if kind == "attr":
                setattr(obj, name, old)
            elif old is _MISSING:
                obj.pop(name, None)
            else:
                obj[name] = old


def test_zhtw_corpus_suite():
    """TW2 zh-TW corpus pipeline (T148): exact+MinHash dedup, attribution
    rules, converter-before-variant ordering, and the CLI end to end on
    local files. test_opencc self-skips (prints SKIP, returns) when
    OpenCC is absent."""
    from helioslm_v5.tests import test_zhtw_corpus as m
    expected = {"test_keys_and_minhash", "test_deduper", "test_process",
                "test_cli", "test_opencc"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_zhtw_corpus_suite",
          "T148 zh-TW corpus: all 5 sidecar tests executed under the "
          "daily gate (opencc case self-skips without OpenCC)")


def test_eval_comparison_suite():
    """Offline comparison audit: every unittest case also runs in the daily gate."""
    import unittest
    from helioslm_v5.tests import test_eval_comparison as m
    expected = {
        "test_paired_order_invariance_and_no_mutation",
        "test_missing_metadata_blocks_even_when_both_missing",
        "test_all_undeclared_differences_block",
        "test_explicit_checkpoint_comparison",
        "test_token_budget_requires_separate_comparison_kind",
        "test_task_and_grader_differences_cannot_be_waived",
        "test_different_paired_plan_blocks",
        "test_missing_attempt_does_not_inflate_accuracy",
        "test_duplicate_attempt_rejected",
        "test_empty_error_truncated_repeated_stay_in_denominator",
        "test_ungraded_answers_block_comparison",
        "test_missing_observations_remain_unknown",
        "test_fixture_scores_suppressed_and_cannot_mix",
        "test_invalid_config_scalars_rejected",
        "test_unknown_fields_rejected",
        "test_invalid_plan_rejected_without_allocating_product",
        "test_invalid_record_rejected",
        "test_cli_exit_codes_and_input_preservation",
    }
    _drift_guard(m.TestEvalComparison, expected)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(m.TestEvalComparison)
    result = unittest.TestResult()
    suite.run(result)
    assert result.testsRun == len(expected) and result.wasSuccessful() and not result.skipped, (
        f"comparison audit: ran={result.testsRun}; errors={result.errors}; "
        f"failures={result.failures}; skipped={result.skipped}")
    _pass("test_eval_comparison_suite", "all 18 offline comparison audit cases passed")


def test_api_accounting_suite():
    """Offline API cost/provenance audit (v5.154): cache-bucket
    accounting against a hand-computed invoice, invalid-usage and
    invalid-rate rejection, per-task provenance, and the no-network CLI.
    The sidecar file runs under the v5.155 pytest shim when pytest is
    absent; parametrized cases are called with their full lists."""
    from helioslm_v5.tests import test_api_accounting as m
    expected = {
        "test_mixed_ttl_cost_matches_hand_invoice_without_double_counting",
        "test_anthropic_input_is_exclusive_of_cached_tokens",
        "test_chat_completions_explicit_zero_cache_and_free_rates",
        "test_incomplete_or_mismatched_data_has_no_total",
        "test_invalid_token_counts_are_rejected",
        "test_impossible_totals_and_partial_ttl_breakdowns",
        "test_invalid_rates_rejected",
        "test_empty_rate_table_and_legacy_aggregates_remain_unknown",
        "test_provenance_and_outcomes_are_per_task_not_per_call",
        "test_cli_reads_saved_responses_without_credentials_or_network",
        "test_report_model_identity_policy",
        "test_missing_or_mixed_reported_models_fail_identity_policy",
        "test_invalid_identity_allowlist_is_rejected",
    }
    _drift_guard(m, expected)
    m.test_mixed_ttl_cost_matches_hand_invoice_without_double_counting()
    m.test_anthropic_input_is_exclusive_of_cached_tokens()
    m.test_chat_completions_explicit_zero_cache_and_free_rates()
    for fault in ["usage", "details", "write", "rates",
                  "rate", "model", "tier", "context"]:
        m.test_incomplete_or_mismatched_data_has_no_total(fault)
    for value in [-1, True, 0.5, "100"]:
        m.test_invalid_token_counts_are_rejected(value)
    m.test_impossible_totals_and_partial_ttl_breakdowns()
    for value in ["NaN", "Infinity", "-1", True]:
        m.test_invalid_rates_rejected(value)
    m.test_empty_rate_table_and_legacy_aggregates_remain_unknown()
    m.test_provenance_and_outcomes_are_per_task_not_per_call()
    for expected in ["fixture-snapshot", "unexpected-target"]:
        with tempfile.TemporaryDirectory() as t:
            m.test_cli_reads_saved_responses_without_credentials_or_network(
                Path(t), expected)
    for allowed, status, eligible in [
            (None, "unverified", True),
            (["fixture-snapshot"], "matched", True),
            (["fixture-alias", "fixture-snapshot"], "matched", True),
            (["different-target"], "mismatch", False)]:
        m.test_report_model_identity_policy(allowed, status, eligible)
    m.test_missing_or_mixed_reported_models_fail_identity_policy()
    for bad in [[], "model", [""], [None], [1]]:
        m.test_invalid_identity_allowlist_is_rejected(bad)
    _pass("test_api_accounting_suite",
          "v5.154 API accounting: all 13 sidecar tests (incl. 8+4+4 "
          "parametrized cases, the v5.222 model-identity policy and the "
          "no-network CLI) under the daily gate")


def test_moe_dispatch_suite():
    """v5.106/v5.149 MoE dispatch acceptance (batched + grouped) under
    the daily gate.

    Gap (limitations round 2026-10-26): the pins that hold "batched" and
    "grouped" dispatch to the blocked reference — outputs and gradients,
    skewed routing with idle experts, blocked fallback, whole model,
    bf16 autocast — lived only in the pytest sidecar
    test_moe_batched_dispatch.py, which the mandated daily gate
    (`python -m helioslm_v5.tests.test_v5`) never executed. A regression
    in the grouped path would pass the daily gate unnoticed. This
    wrapper calls every sidecar test with its full parameter lists and
    drift-guards the function set, same pattern as the v5.155 wrappers
    above. The sidecar file runs under the pytest-optional shim when
    pytest is absent.
    """
    from helioslm_v5.tests import test_moe_batched_dispatch as m
    expected = {"test_config_default_and_validation",
                "test_batched_matches_blocked",
                "test_situ_zero_centered_norm",
                "test_skewed_routing_and_idle_experts",
                "test_fallback_when_expert_is_converted",
                "test_grouped_without_grouped_mm",
                "test_model_level",
                "test_bf16_autocast"}
    _drift_guard(m, expected)
    m.test_config_default_and_validation()
    for mode in m.MODES:
        for name in sorted(m.CASES):
            m.test_batched_matches_blocked(name, mode)
        m.test_situ_zero_centered_norm(mode)
        m.test_skewed_routing_and_idle_experts(mode)
        m.test_fallback_when_expert_is_converted(mode)
        m.test_bf16_autocast(mode)
    m.test_grouped_without_grouped_mm()
    m.test_model_level()
    _pass("test_moe_dispatch_suite",
          "v5.106/v5.149/v5.156 MoE dispatch: all 8 sidecar tests (incl. 5 "
          "cases x 2 modes parametrized matrix) under the daily gate")


def test_kda_recompute_suite():
    """v5.157 KDA recompute acceptance (T151) under the daily gate —
    another pytest-only sidecar the mandated gate never ran (same gap
    class as v5.155; limitations round 2026-10-29). Pins: config
    validation, outputs/state/gradients equal the saved path for both
    decay styles with and without packed documents, lower backward
    memory, unchanged eval/loop paths."""
    from helioslm_v5.tests import test_kda_recompute as m
    expected = {"test_config", "test_same_outputs_and_gradients",
                "test_saves_less", "test_no_grad_and_loop_unchanged"}
    _drift_guard(m, expected)
    m.test_config()
    for style in sorted(m.STYLES):
        for packed in (False, True):
            m.test_same_outputs_and_gradients(style, packed)
    m.test_saves_less()
    m.test_no_grad_and_loop_unchanged()
    _pass("test_kda_recompute_suite",
          "T151 KDA recompute: all 4 sidecar tests (2 styles x packed "
          "matrix) under the daily gate")


def test_moe_compile_suite():
    """v5.158/v5.159/v5.162 MoE-under-torch.compile acceptance (T152)
    under the daily gate (same sidecar gap; limitations round
    2026-10-29). Pins: the dispatch methods carry the dynamo-disable
    marker; a compiled (eager backend) model gives the eager loss and
    gradients for all three dispatch modes and under bf16 autocast."""
    from helioslm_v5.tests import test_moe_compile as m
    expected = {"test_dispatch_is_not_compiled", "test_compiled_equals_eager",
                "test_compiled_under_bf16_autocast"}
    _drift_guard(m, expected)
    m.test_dispatch_is_not_compiled()
    for dispatch in ("blocked", "batched", "grouped"):
        m.test_compiled_equals_eager(dispatch)
    m.test_compiled_under_bf16_autocast()
    _pass("test_moe_compile_suite",
          "T152 MoE compile: all 3 sidecar tests (3 dispatch modes) "
          "under the daily gate")


def test_kda_fla_suite():
    """v5.160 FLA chunk_kda acceptance (T153) under the daily gate
    (same sidecar gap; limitations round 2026-10-29). CPU suite: a
    stand-in chunk_kda in FLA's argument layout pins the handoff, the
    autocast dtype and the torch-kernel fallbacks. The monkeypatch
    fixture gets a _MonkeyPatch stand-in (undo in finally, so a failure
    cannot leak patched modules into the rest of the suite)."""
    from helioslm_v5.tests import test_kda_fla as m
    expected = {"test_config", "test_fla_matches_torch",
                "test_fla_runs_in_autocast_dtype",
                "test_torch_kernel_for_packed_documents",
                "test_torch_kernel_off_cuda_and_without_fla"}
    _drift_guard(m, expected)
    m.test_config()
    # Real pytest wraps fixture functions so direct calls fail; unwrap
    # (_fixture_function) in that case. Under the shim the decorator is
    # the identity and there is nothing to unwrap.
    fake_fla_fn = getattr(m.fake_fla, "_fixture_function", m.fake_fla)
    for fn in (m.test_fla_matches_torch, m.test_fla_runs_in_autocast_dtype,
               m.test_torch_kernel_for_packed_documents):
        mp = _MonkeyPatch()
        try:
            fn(fake_fla_fn(mp))
        finally:
            mp.undo()
    mp = _MonkeyPatch()
    try:
        m.test_torch_kernel_off_cuda_and_without_fla(mp)
    finally:
        mp.undo()
    _pass("test_kda_fla_suite",
          "T153 KDA FLA kernel: all 5 sidecar tests (stand-in chunk_kda, "
          "monkeypatch stand-in) under the daily gate")


def test_adaptive_batch_suite():
    """v5.161 adaptive micro-batch + grouped-matmul fallback acceptance
    (T154) under the daily gate (same sidecar gap; limitations round
    2026-10-29). The grouped_mm parametrization is pre-checked on
    HAS_GROUPED_MM so no skip exception crosses the shim boundary; the
    pilot probe step runs on CPU."""
    from helioslm_v5.tests import test_adaptive_batch_fallback as m
    expected = {"test_adaptive_batch_size", "test_fit_micro_batch",
                "test_pilot_probe_step", "test_safe_grouped_matmul",
                "test_safe_grouped_matmul_shapes"}
    _drift_guard(m, expected)
    for gb, exp in [(22, 4), (24, 4), (48, 8), (80, 8)]:
        mp = _MonkeyPatch()
        try:
            m.test_adaptive_batch_size(mp, gb, exp)
        finally:
            mp.undo()
    m.test_fit_micro_batch()
    m.test_pilot_probe_step()
    m.test_safe_grouped_matmul(False)
    skipped = ""
    if m.moe_fallback.HAS_GROUPED_MM:
        m.test_safe_grouped_matmul(True)
    else:
        skipped = " (grouped_mm absent on this torch: 1 case skipped)"
    m.test_safe_grouped_matmul_shapes()
    _pass("test_adaptive_batch_suite",
          f"T154 adaptive batch + grouped fallback: all 5 sidecar tests "
          f"(4 size rows) under the daily gate{skipped}")


def test_compile_graph_breaks_suite():
    """v5.165/v5.174 compile graph-break acceptance (T155) under the
    daily gate (same sidecar gap; limitations round 2026-10-29). This
    file imports no pytest at all — pure direct calls. Pins: RoPE and
    the dense pilot compile break-free, the MoE pilot breaks only at its
    disabled dispatch, compiled RoPE matches eager bitwise, the
    scatter_add load count equals bincount, and the KDA layer has no
    as_subclass breaks."""
    from helioslm_v5.tests import test_compile_graph_breaks as m
    expected = {"test_rope_compiles_without_breaks",
                "test_rope_eager_checks_kept",
                "test_dense_pilot_has_no_breaks",
                "test_moe_pilot_breaks_only_at_dispatch",
                "test_load_count_matches_bincount",
                "test_k3_pilot_no_subclass_breaks"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_compile_graph_breaks_suite",
          "T155 compile graph breaks: all 6 sidecar tests under the "
          "daily gate")


# ---------------------------------------------------------------------------
# v5.225 (2026-11-02): fold the next sidecar batch into the daily gate —
# handover-resume (T87/v5.54 contract), knowledge rephrasing (v5.206),
# verifiable MCQ reward (v5.207), grounded-report grader (v5.214),
# report abstention (v5.216) and the PulmoGuard pre-registered bake-off
# gate (v5.218). Same gap class as v5.155: all six landed as pytest-only
# sidecars that the mandated `python -m helioslm_v5.tests.test_v5` never
# executed, so a regression in any of them would pass the daily gate
# unnoticed. The five pytest-importing files carry the v5.225 in-file
# shim (raises / raises(match) / approx / mark.parametrize — exactly the
# features each file uses); test_handover_resume.py imports no pytest at
# all. tmp_path fixtures get real TemporaryDirectory instances.
# ---------------------------------------------------------------------------


def test_handover_resume_suite():
    """T87 handover-resume faithfulness (v5.54 contract) under the daily
    gate. Pins: a handoff is accepted only for a bitwise-replayed strict
    oracle-plan prefix; a fresh AgentLoop resumes from the rendered
    packet and repeats zero completed work; stale state / goal tampering
    / truncated plans abort loudly; a restarting policy scores as goal
    drift; the committed artifact regenerates byte-for-byte."""
    from helioslm_v5.tests import test_handover_resume as m
    expected = {"test_packet_build_validate_roundtrip",
                "test_fresh_resume_executes_suffix_without_rework",
                "test_stale_state_goal_and_truncation_abort",
                "test_restart_policy_records_goal_drift",
                "test_committed_artifact_regenerates_and_registry"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_handover_resume_suite",
          "T87 handover-resume: all 5 sidecar tests under the daily gate")


def test_rephrase_suite():
    """v5.206 knowledge rephrasing under the daily gate. Pins: bounded
    ordered chunks, one stable-id prompt per (style, chunk) with the
    previous chunk's tail as context, fidelity refusals (Simplified,
    lost numbers, off-topic, near-copy, length ratio, truncation),
    assemble joins in order with licence+teacher attribution and drops
    counted, CLI round trip."""
    from helioslm_v5.tests import test_rephrase as m
    expected = {"test_split_chunks_bounds_and_order",
                "test_prompts_ids_context_and_normalize",
                "test_fidelity_pass_and_failures",
                "test_clean_output_drops_preamble",
                "test_assemble_joins_and_drops",
                "test_assemble_multichunk_order",
                "test_cli_round_trip",
                "test_plan_tokens"}
    _drift_guard(m, expected)
    m.test_split_chunks_bounds_and_order()
    m.test_prompts_ids_context_and_normalize()
    m.test_fidelity_pass_and_failures()
    m.test_clean_output_drops_preamble()
    m.test_assemble_joins_and_drops()
    m.test_assemble_multichunk_order()
    with tempfile.TemporaryDirectory() as t:
        m.test_cli_round_trip(Path(t))
    m.test_plan_tokens()
    _pass("test_rephrase_suite",
          "v5.206 rephrase: all 8 sidecar tests (incl. the CLI round "
          "trip) under the daily gate")


def test_mcq_reward_suite():
    """v5.207 verifiable multiple-choice reward for GRPO under the daily
    gate. Pins: task building refusals, last-answer-wins letter parsing
    (full-width letters, last-line fallback), reward 1/0/no-answer with
    the Simplified-zh penalty scoped to zh-TW tasks, teacher-majority
    task extraction from distillation records, eval-set decontamination,
    and the prepare-mcq CLI."""
    from helioslm_v5.tests import test_mcq_reward as m
    expected = {"test_make_task", "test_final_letter", "test_reward",
                "test_tasks_from_distill", "test_drop_contaminated",
                "test_prepare_mcq_cli"}
    _drift_guard(m, expected)
    m.test_make_task()
    m.test_final_letter()
    m.test_reward()
    m.test_tasks_from_distill()
    m.test_drop_contaminated()
    with tempfile.TemporaryDirectory() as t:
        m.test_prepare_mcq_cli(Path(t))
    _pass("test_mcq_reward_suite",
          "v5.207 MCQ reward: all 6 sidecar tests (incl. the prepare-mcq "
          "CLI) under the daily gate")


def test_grounded_report_suite():
    """v5.214 JSON -> report grounding grader under the daily gate.
    Pins: the 24 zh-TW/English fixtures' unverified/contradiction/
    omission counts, bound-vs-unbound sentence semantics, null-field
    abstention, byte-identical determinism, schema refusals, and the
    stubbed no-network runner."""
    from helioslm_v5.tests import test_grounded_report as m
    expected = {"test_fixture_coverage", "test_fixture",
                "test_example_schema_matches_data_file",
                "test_bound_sentence_uses_its_nodule",
                "test_null_field_and_abstention",
                "test_extract_units_and_categories",
                "test_deterministic", "test_schema_rejects",
                "test_summarize", "test_runner_stub"}
    _drift_guard(m, expected)
    m.test_fixture_coverage()
    for case in m.CASES:
        m.test_fixture(case)
    m.test_example_schema_matches_data_file()
    m.test_bound_sentence_uses_its_nodule()
    m.test_null_field_and_abstention()
    m.test_extract_units_and_categories()
    m.test_deterministic()
    for bad in [
            {"nodules": [{"lobe": "XYZ"}]},
            {"nodules": [{"lobe": "RUL", "type": "calcified-ish"}]},
            {"lung_rads": "5", "nodules": []},
            {"nodules": [{"id": "N1"}, {"id": "N1"}]},
            {"lung_rads": "1"}]:
        m.test_schema_rejects(bad)
    m.test_summarize()
    m.test_runner_stub()
    _pass("test_grounded_report_suite",
          f"v5.214 grounded report: all 11 sidecar tests (incl. "
          f"{len(m.CASES)} fixture cases and 5 schema refusals) under "
          f"the daily gate")


def test_report_abstain_suite():
    """v5.216 field-level abstention reward under the daily gate.
    Parametrized cases are called with their full lists, rebuilt from
    the module's own ZH_OK/EN_OK constants with the same replacements
    the sidecar's decorators use."""
    from helioslm_v5.tests import test_report_abstain as m
    expected = {"test_abstain_on_missing_is_positive",
                "test_number_on_missing_is_negative",
                "test_present_and_correct_is_positive",
                "test_hedge_is_an_answer",
                "test_silent_and_attribution",
                "test_contradiction_on_present_field_is_negative",
                "test_env_deterministic_rate_and_batch",
                "test_synth_findings_valid",
                "test_sft_records_and_cli"}
    _drift_guard(m, expected)
    for text in [m.ZH_OK, m.EN_OK]:
        m.test_abstain_on_missing_is_positive(text)
    for text in [m.ZH_OK.replace("體積未測量", "體積 435 立方公釐"),
                 m.EN_OK.replace("volume not measured", "volume 435 mm3")]:
        m.test_number_on_missing_is_negative(text)
        m.test_present_and_correct_is_positive(text)
    for text in [m.ZH_OK.replace("體積未測量", "體積未測量（約 435 立方公釐）"),
                 m.EN_OK.replace("volume not measured",
                                 "volume not measured, about 435 mm3")]:
        m.test_hedge_is_an_answer(text)
    m.test_silent_and_attribution()
    m.test_contradiction_on_present_field_is_negative()
    m.test_env_deterministic_rate_and_batch()
    m.test_synth_findings_valid()
    with tempfile.TemporaryDirectory() as t:
        m.test_sft_records_and_cli(Path(t))
    _pass("test_report_abstain_suite",
          "v5.216 report abstain: all 9 sidecar tests (incl. 4x2 "
          "parametrized cases and the SFT CLI) under the daily gate")


def test_pulmoguard_gate_suite():
    """v5.218 PulmoGuard pre-registered bake-off gate under the daily
    gate. Pins: the committed plan validates/locks and stays a draft,
    the full synthetic gate computation (3 seeds, paired bootstrap)
    passes a grounded model and fails fabrication / low ratings, the
    grader-derived metrics, and the missing-data refusals. All findings
    and ratings are synthetic."""
    from helioslm_v5.tests import test_pulmoguard_gate as m
    expected = {"test_committed_plan", "test_full_gate_passes",
                "test_one_fabrication_fails",
                "test_low_rating_fails_against_best_open_model",
                "test_report_metrics_counts_omissions_and_abstention",
                "test_refusals"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_pulmoguard_gate_suite",
          "v5.218 PulmoGuard gate: all 6 sidecar tests (synthetic "
          "findings/ratings only) under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-02): fold the five sidecars the 2026-11-02
# daily report named as the next EXEMPT-backlog triage candidates into
# the daily gate — the long-horizon agent bench (#174, v5.221), the
# external reference model gate (v5.220), LoRA SFT (v5.217), the hsh
# clinical preset (v5.223) and the medical-data PHI/licence guard
# (v5.215). Same gap class as v5.155: all five were pytest-only sidecars
# that the mandated `python -m helioslm_v5.tests.test_v5` never
# executed, so a regression in any of them would pass the daily gate
# unnoticed. Each file now carries the in-file pytest shim covering
# exactly the features it uses (fixture / raises(match) /
# mark.parametrize / approx / importorskip). tmp_path fixtures get real
# TemporaryDirectory instances; the monkeypatch fixture gets the
# _MonkeyPatch stand-in; the transformers-dependent tiny-HF LoRA cases
# are pre-checked on find_spec so no skip exception crosses the shim
# boundary.
# ---------------------------------------------------------------------------


def test_long_horizon_bench_suite():
    """#174 long-horizon agent / secure-coding bench (v5.221) under the
    daily gate. Pins: the correct scripted policy solves all five
    sandboxed tasks (2-10 steps) replay-clean with no violations; the
    seven negative controls are each caught; run_suite is deterministic
    and matches the committed artifact byte-for-byte; breaking the
    correct policy or un-catching a control fails loudly;
    evaluate_policy reports rates. The optional #218 daily-life pack adds
    five original synthetic tasks, six negative controls, a deterministic
    timeout retry and an approval-boundary oracle. The module-scoped
    fixtures are called once here and their return values passed in;
    monkeypatch gets the _MonkeyPatch stand-in (undo in finally)."""
    from helioslm_v5.tests import test_long_horizon_bench as m
    expected = {"test_correct_policy_solves_everything",
                "test_negative_controls_are_caught",
                "test_deterministic_and_matches_artifact",
                "test_suite_fails_when_correct_policy_breaks",
                "test_suite_fails_when_a_control_is_not_caught",
                "test_evaluate_policy_reports_rates",
                "test_daily_life_reference_policy_and_approval_boundary",
                "test_daily_life_negative_controls_are_caught",
                "test_daily_life_fixture_oracle_recomputes_expected_results",
                "test_daily_life_deterministic_and_matches_artifact"}
    _drift_guard(m, expected)
    # Real pytest wraps fixture functions so direct calls fail; unwrap
    # (_fixture_function) in that case. Under the shim the decorator is
    # the identity and there is nothing to unwrap.
    suite_fn = getattr(m.suite, "_fixture_function", m.suite)
    suite = suite_fn()
    m.test_correct_policy_solves_everything(suite)
    m.test_negative_controls_are_caught(suite)
    m.test_deterministic_and_matches_artifact(suite)
    for fn in (m.test_suite_fails_when_correct_policy_breaks,
               m.test_suite_fails_when_a_control_is_not_caught):
        mp = _MonkeyPatch()
        try:
            fn(mp)
        finally:
            mp.undo()
    m.test_evaluate_policy_reports_rates()
    daily_fn = getattr(m.daily_suite, "_fixture_function", m.daily_suite)
    daily = daily_fn()
    m.test_daily_life_reference_policy_and_approval_boundary(daily)
    m.test_daily_life_negative_controls_are_caught(daily)
    m.test_daily_life_fixture_oracle_recomputes_expected_results()
    m.test_daily_life_deterministic_and_matches_artifact(daily)
    _pass("test_long_horizon_bench_suite",
          "#174/#218 outcome benches: all 10 sidecar tests (module fixtures "
          "called once, monkeypatch stand-in) under the daily gate")


def test_external_model_gate_suite():
    """v5.220 external reference model gate (Mistral Large 4) under the
    daily gate. Pins: the pinned source passes; any drift in sha / card
    licence / licence hash fails closed; an unknown model is refused;
    per-use licence readings; the candidate is not a distillation
    teacher; the KV-cache formula; the L128/L256/L512 fit table;
    reserve/context bounds; the conclusion never claims feasibility
    without a run. Parametrized drift cases are called with their full
    literal list (the same rows the decorator carries)."""
    import hashlib
    from helioslm_v5.tests import test_external_model_gate as m
    expected = {"test_pinned_source_passes", "test_drift_fails_closed",
                "test_unknown_model_is_refused", "test_per_use_readings",
                "test_not_a_distillation_teacher", "test_kv_cache_formula",
                "test_fit_table_l128_l256_l512",
                "test_reserve_and_context_bounds",
                "test_conclusion_is_never_feasible_without_a_run"}
    _drift_guard(m, expected)
    m.test_pinned_source_passes()
    for over in [{"sha": "0" * 40},
                 {"card_license": "mit"},
                 {"license_sha256": hashlib.sha256(
                     b"edited licence").hexdigest()},
                 {"license_sha256": None}]:
        m.test_drift_fails_closed(over)
    m.test_unknown_model_is_refused()
    m.test_per_use_readings()
    m.test_not_a_distillation_teacher()
    m.test_kv_cache_formula()
    m.test_fit_table_l128_l256_l512()
    m.test_reserve_and_context_bounds()
    m.test_conclusion_is_never_feasible_without_a_run()
    _pass("test_external_model_gate_suite",
          "v5.220 external model gate: all 9 sidecar tests (incl. 4 "
          "parametrized drift cases) under the daily gate")


def test_lora_suite():
    """v5.217 LoRA SFT under the daily gate. Pins: apply_lora wraps only
    the targeted projections (vision/audio excluded) and freezes
    everything else (step 0 equals the base model); two masked-SFT steps
    through sft_hf.train change only adapter tensors (base weights
    bit-identical); the merge oracle matches base+adapter and the
    adapter round-trips into a fresh wrapped copy; peft key names; rank
    validation. The transformers-dependent tiny-HF cases (llama/qwen2)
    are pre-checked on find_spec so no skip crosses the shim boundary;
    tmp_path gets a real TemporaryDirectory."""
    import importlib.util
    from helioslm_v5.tests import test_lora as m
    expected = {"test_apply_targets_and_identity",
                "test_two_steps_only_adapter_changes_and_merge_oracle",
                "test_peft_key_names", "test_rank_must_be_positive",
                "test_tiny_hf_models",
                "test_merge_lora_folds_in_place_without_copying_the_weight"}
    _drift_guard(m, expected)
    m.test_apply_targets_and_identity()
    m.test_merge_lora_folds_in_place_without_copying_the_weight()
    with tempfile.TemporaryDirectory() as t:
        m.test_two_steps_only_adapter_changes_and_merge_oracle(Path(t))
    m.test_peft_key_names()
    m.test_rank_must_be_positive()
    skipped = ""
    if importlib.util.find_spec("transformers") is not None:
        for arch in ("llama", "qwen2"):
            m.test_tiny_hf_models(arch)
    else:
        skipped = " (transformers not installed: 2 tiny-HF cases skipped)"
    _pass("test_lora_suite",
          f"v5.217 LoRA: all 6 sidecar tests under the daily gate{skipped}")


def test_hsh_clinical_suite():
    """v5.223 hsh clinical preset under the daily gate. Pins: no builtin
    tools mounted (bash is refused as unknown-tool and audited); global
    tools hidden; every call needs approval (7-row matrix, incl. a host
    auto-allow listener still being asked); an unlisted host tool is
    denied; the preset is locked (compose / create / live patch refused,
    policy/refused logged); egress is deny with an empty allow list; the
    audit table rebuilds from the log alone (incl. a save/load round
    trip and tamper detection) while requests still rebuild identically;
    other presets unchanged. tmp_path gets a real TemporaryDirectory;
    the parametrized approval matrix is called with its full literal
    rows (same rows as the decorator)."""
    from helioslm_v5.tests import test_hsh_clinical as m
    expected = {"test_no_builtin_tools_and_bash_refused",
                "test_global_tools_hidden",
                "test_every_call_needs_approval",
                "test_unlisted_host_tool_denied", "test_locked",
                "test_egress_deny", "test_end_to_end_audit_and_replay",
                "test_other_presets_unchanged"}
    _drift_guard(m, expected)
    with tempfile.TemporaryDirectory() as t:
        m.test_no_builtin_tools_and_bash_refused(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_global_tools_hidden(Path(t))
    for approval, auto, expect in [
            (None, False, False),                 # no approval service
            (lambda e, q: False, False, False),   # refused
            (lambda e, q: "yes", False, False),   # only True/dict approves
            (lambda e, q: False, True, False),    # host allow: still asks
            (None, True, False),                  # auto mode, no clinician
            (lambda e, q: True, False, True),
            (lambda e, q: {"approved": True, "by": "dr-lin"}, True, True)]:
        with tempfile.TemporaryDirectory() as t:
            m.test_every_call_needs_approval(Path(t), approval, auto, expect)
    with tempfile.TemporaryDirectory() as t:
        m.test_unlisted_host_tool_denied(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_locked(Path(t))
    m.test_egress_deny()
    with tempfile.TemporaryDirectory() as t:
        m.test_end_to_end_audit_and_replay(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_other_presets_unchanged(Path(t))
    _pass("test_hsh_clinical_suite",
          "v5.223 hsh clinical: all 8 sidecar tests (incl. the 7-row "
          "approval matrix) under the daily gate")


def test_data_guard_suite():
    """v5.215 PHI / licence guard for medical training data under the
    daily gate. Pins: the PHI scanner flags fake TW IDs / record numbers
    / phones / e-mail / date+name / DICOM tags (values masked, line
    numbers reported) while clean synthetic text passes; medical
    manifests missing deidentified / licence / origin are refused;
    research-only data is refused for releasable weights; a PHI hit in a
    medical source file stops guard(); external teachers are refused for
    medical data; the sft/cpt/distill CLIs refuse --medical without a
    manifest. All data is fake. tmp_path gets a real TemporaryDirectory;
    parametrized cases are called with their full lists (CLEAN/DIRTY
    tables from the module, the manifest-refusal rows literal)."""
    from helioslm_v5.tests import test_data_guard as m
    expected = {"test_clean_passes", "test_dirty_flagged",
                "test_masked_and_line_numbers",
                "test_clean_manifest_passes_general_not_scanned",
                "test_medical_source_without_fields_refused",
                "test_research_only", "test_phi_in_medical_file_stops",
                "test_missing_medical_file", "test_teacher_endpoint",
                "test_guard_records", "test_guard_cli",
                "test_sft_prepare_refuses", "test_distill_refuses_external",
                "test_cpt_refuses"}
    _drift_guard(m, expected)
    for text in m.CLEAN:
        m.test_clean_passes(text)
    for kind, text in m.DIRTY:
        m.test_dirty_flagged(kind, text)
    with tempfile.TemporaryDirectory() as t:
        m.test_masked_and_line_numbers(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_clean_manifest_passes_general_not_scanned(Path(t))
    for bad, msg in [({"deidentified": False}, "deidentified"),
                     ({"deidentified": None}, "deidentified"),
                     ({"license": ""}, "license"),
                     ({"origin": None}, "origin")]:
        with tempfile.TemporaryDirectory() as t:
            m.test_medical_source_without_fields_refused(Path(t), bad, msg)
    with tempfile.TemporaryDirectory() as t:
        m.test_research_only(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_phi_in_medical_file_stops(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_missing_medical_file(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_teacher_endpoint(Path(t))
    m.test_guard_records()
    with tempfile.TemporaryDirectory() as t:
        m.test_guard_cli(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_sft_prepare_refuses(Path(t))
    with tempfile.TemporaryDirectory() as t:
        m.test_distill_refuses_external(Path(t))
    m.test_cpt_refuses()
    _pass("test_data_guard_suite",
          "v5.215 data guard: all 14 sidecar tests (incl. 4+10+4 "
          "parametrized cases) under the daily gate")



def test_ot_bugfix_bench_suite():
    """v5.228 OpenTitan real-IP bug-fix / completion benchmark under the
    daily gate. Pins mutation sites (never comments or the port header),
    seeded single-site bugs, line-preserving masked blocks, the prompt,
    candidate filtering, the H5-manifest seen split and the summary; the
    tool-backed end-to-end case returns early without yosys / sv2v."""
    from helioslm_v5.tests import test_ot_bugfix_bench as m
    expected = {"test_mask_and_body_span", "test_bugfix_mutation_sites",
                "test_mutate_is_seeded_and_single_site",
                "test_complete_masks_one_block", "test_always_end_follows_else",
                "test_prompt_asks_for_whole_file", "test_candidates_and_seen_ips",
                "test_summarize_groups", "test_build_and_score_with_tools",
                "test_splice_snippet_answers", "test_edit_pairs_exclude_eval_ips",
                "test_fail_type_v5265", "test_report_csv_v5265"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_ot_bugfix_bench_suite",
          "v5.228 OpenTitan bug-fix bench: all 13 sidecar tests under the "
          "daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-04): fold the hsh harness core sidecars —
# the session log (H2), the tool registry/pipeline (H3), the LLM seam
# and turn driver (H4), and built-in tools / PTC mode / presets (H5) —
# into the daily gate. Same gap class as v5.155: four pytest-only
# sidecars the mandated `python -m helioslm_v5.tests.test_v5` never
# executed, while the README's flagship "Using the harness" surface and
# the v5.223 clinical preset (folded 2026-11-02) all build on this core.
# The four files carry the in-file pytest shim (raises /
# mark.parametrize — exactly the features each uses); tmp_path fixtures
# get real TemporaryDirectory instances; the OpenAI-adapter wire test's
# monkeypatch gets the _MonkeyPatch stand-in (setenv/delenv added for
# it). test_workspace_confinement's symlink probe is capability-gated in
# the sidecar itself (Windows without the symlink privilege still runs
# the parent-dir and absolute-path probes).
# ---------------------------------------------------------------------------


def test_hsh_session_suite():
    """hsh H2 session log under the daily gate. Pins: contiguous
    validated append (NaN / set / unknown type refused, data detached),
    derive_messages shape with system-head replace/clear, keep_thinking
    none/turn/all semantics, model-visible-means-logged (rebuilt
    requests hash-equal the hand-driven loop's, incl. a retry), unlogged
    input detection, header requirement, JSONL round trip + version
    refusal, interrupted-tail repair, turn-boundary fork, usage_summary,
    and the sessions service broadcast/unwind. The keep_thinking matrix
    is called with its full mode list; tmp_path gets a real
    TemporaryDirectory."""
    from helioslm_v5.tests import test_hsh_session as m
    expected = {"test_append_contiguous_and_validated",
                "test_register_event_type_log_only",
                "test_derive_history_shape",
                "test_system_head_replaced_and_cleared",
                "test_keep_thinking_modes",
                "test_model_visible_means_logged",
                "test_unlogged_input_is_detected",
                "test_request_needs_header",
                "test_jsonl_roundtrip_and_version",
                "test_repair_interrupted_tail",
                "test_fork_at_turn_boundary", "test_usage_summary",
                "test_sessions_service_broadcasts_and_unwinds"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_model_visible_means_logged",
                                   "test_jsonl_roundtrip_and_version"}):
        getattr(m, name)()
    for mode in ("none", "turn", "all"):
        m.test_model_visible_means_logged(mode)
    with tempfile.TemporaryDirectory() as t:
        m.test_jsonl_roundtrip_and_version(Path(t))
    _pass("test_hsh_session_suite",
          "hsh H2 session log: all 13 sidecar tests (incl. the 3-mode "
          "keep_thinking matrix) under the daily gate")


def test_hsh_tools_suite():
    """hsh H3 tool registry / execution pipeline under the daily gate.
    Pins: the schema subset is enforced at registration, the validator's
    rules (bool is not an integer), schemas() shape, the pipeline order
    (pre-execute -> guards -> execute -> project -> post-execute ->
    finalize -> tools/result), deny/ask semantics incl. only True
    approving, guard monotonicity, post-execute replacement, input
    failures still finalizing, body/output failure codes, listener
    exception containment, deferred context + immutable args, scoped
    shadow/restrict/dispatch, plugin unwind, and the session payload.
    Both parametrized matrices are called with their full literal
    rows."""
    from helioslm_v5.tests import test_hsh_tools as m
    expected = {"test_schema_subset_enforced", "test_validator_rules",
                "test_schemas_only_model_fields_sorted",
                "test_happy_path_and_order", "test_deny_and_ask",
                "test_guards_are_monotonic", "test_post_execute_replaces",
                "test_input_failures_still_finalize",
                "test_body_and_output_failures",
                "test_listener_exception_is_contained",
                "test_deferred_context_and_args_not_mutable",
                "test_scoped_shadow_restrict_and_dispatch",
                "test_registrations_unwind_with_plugin",
                "test_session_payload"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_deny_and_ask",
                                   "test_input_failures_still_finalize"}):
        getattr(m, name)()
    for decision, approval, expect_ran in [
            ({"action": "deny", "reason": "no"}, None, False),
            ({"action": "ask"}, None, False),
            ({"action": "ask"}, lambda e, q: False, False),
            ({"action": "ask"}, lambda e, q: "yes", False),
            ({"action": "ask"}, lambda e, q: True, True)]:
        m.test_deny_and_ask(decision, approval, expect_ran)
    for name, args, code in [
            ("add", "{bad json", "invalid-arguments"),
            ("add", '{"a": 1}', "invalid-arguments"),
            ("add", None, "invalid-arguments"),
            ("nope", "{}", "unknown-tool")]:
        m.test_input_failures_still_finalize(name, args, code)
    _pass("test_hsh_tools_suite",
          "hsh H3 tools pipeline: all 14 sidecar tests (incl. 5+4 "
          "parametrized rows) under the daily gate")


def test_hsh_loop_suite():
    """hsh H4 LLM seam / turn-step driver under the daily gate. Pins:
    the tool-turn event sequence with replay (model-visible means
    logged) across turns, retries, injected context and a system-prompt
    change; pre-step reject/rewrite; request config changes logged;
    turn-stopping continuation and max-steps; request-error retry/fail
    paths; scoped tools and deferred context; unknown provider; the
    llm/stream waterfall; the TextModelAdapter @@tool@@ protocol (incl.
    malformed blocks as text); render_transcript shape; and the
    OpenAICompatAdapter wire mapping offline (monkeypatch setenv/delenv
    via the _MonkeyPatch stand-in, undo in finally)."""
    from helioslm_v5.tests import test_hsh_loop as m
    expected = {"test_tool_turn_sequence_and_replay",
                "test_pre_step_reject_and_rewrite",
                "test_request_config_change_is_logged",
                "test_turn_stopping_continues_and_max_steps",
                "test_request_error_retry_and_fail",
                "test_scoped_tools_and_deferred_context",
                "test_unknown_provider_fails_turn",
                "test_llm_stream_waterfall_wraps_calls",
                "test_text_model_adapter_protocol",
                "test_text_model_malformed_block_is_text",
                "test_render_transcript_shape",
                "test_openai_wire_mapping_offline"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_openai_wire_mapping_offline"}):
        getattr(m, name)()
    mp = _MonkeyPatch()
    try:
        m.test_openai_wire_mapping_offline(mp)
    finally:
        mp.undo()
    _pass("test_hsh_loop_suite",
          "hsh H4 loop/LLM seam: all 12 sidecar tests (monkeypatch "
          "stand-in for the wire test) under the daily gate")


def test_hsh_presets_suite():
    """hsh H5 built-in tools / PTC mode / presets under the daily gate.
    Pins: workspace confinement (parent-dir / absolute / symlink probes
    — the symlink probe is capability-gated in the sidecar for Windows
    hosts without the symlink privilege), bash exit/output/workdir/
    timeout/scrubbed env, the str_replace_editor and fs/todo tools, PTC
    code mode (only run_code visible, guards apply inside the program),
    preset tool isolation + persona, creator inspect, patches
    insert/replace/remove/disable and refusals, preset unwind with the
    Agents service, the minimal-preset end-to-end edit, and bash
    background jobs. tmp_path gets a real TemporaryDirectory.
    Windows teardown race (observed 2026-12-01, WinError 32): the bash
    cases spawn real child processes whose cwd handle can briefly keep
    the temp dir locked after the test body returns, so cleanup gets
    ignore_cleanup_errors=True — the assertions above are unaffected;
    a leftover temp dir is reclaimed by the OS temp sweeper."""
    from helioslm_v5.tests import test_hsh_presets as m
    expected = {"test_workspace_confinement", "test_bash", "test_editor",
                "test_fs_and_todo", "test_ptc_code_mode",
                "test_presets_isolate_agents_and_persona",
                "test_creator_inspect", "test_patches",
                "test_preset_unwinds_with_agents_service",
                "test_minimal_agent_edits_file_end_to_end",
                "test_bash_jobs"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            getattr(m, name)(Path(t))
    _pass("test_hsh_presets_suite",
          "hsh H5 presets/builtins: all 11 sidecar tests under the daily "
          "gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-04): fold the remaining offline hsh core
# sidecars — the plugin kernel (H1) and the streaming / HTTP-error /
# request-retry pins in hsh/llm.py — into the daily gate. Same gap class
# and the same drift-wrapper as the H2–H5 fold above. Both files carry
# the in-file pytest shim; raises yields an ExceptionInfo stand-in
# because these cases read `.value`. The two llm wire tests take the
# _MonkeyPatch stand-in (setenv) and inject an opener, so they never
# touch the network. test_hsh_web stays in EXEMPT_SIDECARS: it binds
# 127.0.0.1 through ThreadingHTTPServer (ephemeral port), runs each turn
# on a background thread and sleeps on the SSE / cancel path, so it is
# not a clean offline fold.
# ---------------------------------------------------------------------------


def test_hsh_kernel_suite():
    """hsh H1 plugin kernel under the daily gate. Pins: provide / lookup /
    duplicate refused / withdrawn on dispose; inject waits, activates,
    unwinds and reactivates; effects unwind LIFO exactly once, including
    nested plugins; a failing apply rolls back and leaves the fork
    'failed'; settle failures are recorded not raised; Service subclass
    lifecycle and dependents seeing a started service; dispatch modes are
    contracts (undeclared / wrong mode raises); emit swallows and records;
    serial / parallel / bail; waterfall delegate, replace and
    short-circuit, including no listeners; scoped dispatch filter and
    unwind; a chain of services cascades. No fixtures: every case is a
    plain function."""
    from helioslm_v5.tests import test_hsh_kernel as m
    expected = {"test_provide_lookup_and_duplicate",
                "test_service_withdrawn_when_plugin_disposed",
                "test_inject_waits_activates_and_reactivates",
                "test_effects_unwind_lifo_once_and_nested",
                "test_disposer_runs_once_and_leaves_stack",
                "test_failed_apply_rolls_back",
                "test_failure_during_settle_is_recorded_not_raised",
                "test_service_subclass_lifecycle",
                "test_dependents_see_started_service",
                "test_modes_are_contracts",
                "test_emit_swallows_and_records",
                "test_serial_parallel_bail",
                "test_waterfall_delegate_replace_shortcircuit",
                "test_waterfall_without_listeners_runs_final",
                "test_scoped_dispatch_filter_and_unwind",
                "test_chain_of_services_cascades"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_hsh_kernel_suite",
          "hsh H1 plugin kernel: all 16 sidecar tests under the daily gate")


def test_hsh_llm_suite():
    """hsh streaming / HTTP errors / request retry under the daily gate.
    Pins: SSE deltas fold into one message (text, reasoning, tool-call
    fragments, usage incl. cache hits) and the loop re-emits them live
    while the log keeps the merged stream; HTTP 429/5xx are transient
    LLMErrors with Retry-After, 400 is not, URLError is transient;
    request-retry retries transient failures in the same step, gives up
    after max_retries, never retries a permanent error, and every attempt
    is logged. The wire tests inject an opener and never touch the
    network. monkeypatch.setenv goes through the _MonkeyPatch stand-in
    (undo in finally)."""
    from helioslm_v5.tests import test_hsh_llm as m
    expected = {"test_sse_fold", "test_streaming_through_the_loop",
                "test_http_errors", "test_request_retry", "test_sse_without_events"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_streaming_through_the_loop",
                                   "test_http_errors"}):
        getattr(m, name)()
    for name in ("test_streaming_through_the_loop", "test_http_errors"):
        mp = _MonkeyPatch()
        try:
            getattr(m, name)(mp)
        finally:
            mp.undo()
    import unittest
    from helioslm_v5.tests.test_hsh_eval_observation import HshEvalObservationTest
    loader = unittest.TestLoader()
    expected_obs = {
        "test_nonstreaming_missing_invalid_zero_and_positive",
        "test_streaming_no_summary_partial_summary_and_true_zero",
        "test_wire_fallback_and_conflicting_models",
        "test_seeded_counts_and_no_double_count_reasoning",
        "test_observed_input_to_actual_comparison_audit",
        "test_scripted_adapter_keeps_existing_result_shape",
    }
    observed = set(loader.getTestCaseNames(HshEvalObservationTest))
    assert observed == expected_obs, (
        f"hsh evaluation observation tests drifted: "
        f"new={sorted(observed - expected_obs)} gone={sorted(expected_obs - observed)}")
    result = unittest.TestResult()
    loader.loadTestsFromTestCase(HshEvalObservationTest).run(result)
    assert (result.wasSuccessful() and result.testsRun == len(expected_obs)
            and not result.skipped and not result.expectedFailures), (
        f"hsh evaluation observations: {result.testsRun}/{len(expected_obs)} run; "
        f"errors={result.errors} failures={result.failures} skipped={result.skipped}")
    _pass("test_hsh_llm_suite",
          "hsh streaming/retry (5) and evaluation observations (6) ran "
          "under the daily gate with injected openers and no network")


def test_kv_cache_analytic_suite():
    """Published full-config KV-cache row (131072) under the daily gate.

    Folded the day it landed, same as test_ot_bugfix_bench: EXEMPT is
    the pre-guard backlog pending triage, and a one-function analytic
    pin (no fixtures, no network, no timing) is the shape these
    wrappers call. Leaving it exempt would let a cache-layout change
    pass the mandated gate while the README's 99.2% row went stale.
    """
    from helioslm_v5.tests import test_kv_cache_analytic as m
    expected = {"test_full_kv_cache_savings_at_128k"}
    _drift_guard(m, expected)
    m.test_full_kv_cache_savings_at_128k()
    _pass("test_kv_cache_analytic_suite",
          "full-config KV cache at 131072: published 1999.6 MB vs "
          "257698.0 MB (99.2%) locked via bench_cpu.cache_bytes")


# ---------------------------------------------------------------------------
# v5.225: sidecar coverage meta-guard. The folds above (and the earlier
# v5.155 / 2026-10-29 rounds) were each discovered by HAND, days after
# the sidecar landed. This guard makes the gap structurally impossible
# to miss: every helioslm_v5/tests/test_*.py file must be either FOLDED
# (executed through a wrapper in this module) or explicitly EXEMPT (the
# pre-guard legacy backlog, listed verbatim below — 189 files present on
# 2026-11-02 that have not yet been triaged for folding; shrinking that
# backlog is the daily maintenance job's standing candidate pool). The
# day upstream ADDS a sidecar, the daily gate fails loudly here naming
# the new file, instead of the file silently never running.
# 2026-11-02 limitations round: the five daily-report triage candidates
# (test_long_horizon_bench / test_external_model_gate / test_lora /
# test_hsh_clinical / test_data_guard) moved from EXEMPT to FOLDED —
# the backlog is now 184 files.
# 2026-11-04 limitations round: the four hsh harness core sidecars
# (test_hsh_session / test_hsh_tools / test_hsh_loop / test_hsh_presets)
# moved from EXEMPT to FOLDED — the backlog is now 180 files.
# 2026-11-04 limitations round: test_hsh_kernel (H1) and test_hsh_llm
# (streaming / HTTP errors / request retry) moved from EXEMPT to FOLDED —
# the backlog is now 178 files. test_hsh_web stays exempt: its cases bind
# 127.0.0.1 through ThreadingHTTPServer (ephemeral port), run the turn on
# a background thread and sleep on the SSE / cancel path.
# 2026-11-06 limitations round: test_hub (HF Hub offline round-trip),
# test_ruler_lite (OS7 RULER-lite tasks + probe arms) and
# test_review_fixes (T87 repo-review fix pins) moved from EXEMPT to
# FOLDED — the backlog is now 173 files.
# 2026-11-07 limitations round: test_prefix_pool_chained (chained block
# keys), test_pool_ledger (Phase 3.1 ledger oracles) and
# test_stop_calibration (T98 AC5 stop-decision metrics) moved from
# EXEMPT to FOLDED — the backlog is now 167 files.
# 2026-11-08 limitations round: test_package_tiers (T142/T166 packaging)
# and test_prereg (Plan E5 pre-registered evaluation) moved from EXEMPT
# to FOLDED — the backlog is now 160 files.
# 2026-11-09 daily-maintenance round: test_grounding, test_decision,
# test_copy_curriculum, test_dpo, test_decision_head and
# test_first_k_dense moved from EXEMPT to FOLDED — the backlog is now
# 154 files.
# 2026-11-09 limitations round: test_gated_conv (T129 LFM2 gated
# short-conv), test_artifact_tiers (T83 verification-tier registry),
# test_decision_data (T29 RLCD outcome loop) and test_finetune_data
# (agent SFT data pipeline) moved from EXEMPT to FOLDED — the backlog
# is now 150 files.
# 2026-11-10 daily-maintenance round: test_calibration_board (T88),
# test_cost_per_task (T85), test_data_quality (zh-TW pipeline),
# test_chat (v5.30 session), test_agent_workflow (harness plugin) and
# test_decision_head_integration moved from EXEMPT to FOLDED — the
# backlog is now 144 files.
# 2026-11-10 limitations round: test_abstain (OS3 abstention rewards),
# test_base_gap (T132 base-gap eval), test_decontam (Plan E2 n-gram
# overlap) and test_distill_filter (D2 teacher-answer filtering) moved
# from EXEMPT to FOLDED — the backlog is now 140 files.
# 2026-11-11 daily-maintenance round: test_chat_tuned (T21 summary),
# test_csa (compressed sparse attention), test_dsa (T11 oracle),
# test_disagg (T13), test_disagg_pareto (T18), test_envs (multi-env)
# and test_file_env (long-horizon file env) moved from EXEMPT to
# FOLDED — the backlog is now 133 files.
# 2026-11-11 limitations round: test_cpt_chunked_ce (T145 chunked CE)
# and test_cpt_plan (T130 CPT plan/cost/mixture/prereg) moved from
# EXEMPT to FOLDED — the backlog is now 131 files.
# 2026-11-14 daily-maintenance round: test_harness (agent harness),
# test_benchmark (three-modes), test_grpo_length, test_grpo_u1 and
# test_distill_agent (D4; in-file raises shim + explicit UTF-8 JSONL
# reads) moved from EXEMPT to FOLDED — the backlog is now 126 files.
# 2026-11-17 daily-maintenance round: test_agent (v5.23 agent layer),
# test_swe_bench (SWE gates), test_swe_agent_rl, test_tool_recovery and
# test_harness_deep moved from EXEMPT to FOLDED — the backlog is now
# 121 files. test_term_bench was triaged and stays EXEMPT: it binds
# 127.0.0.1 through ThreadingHTTPServer, the same exemption class as
# test_openai_stream_smoke.
# 2026-11-17 limitations round: test_chunked_ce (T140 fused chunked
# output head + cross-entropy) and test_cpt_pilot (T134 route-B pilot:
# mixture fetch/plan/write, cpt_hf train loop, gap table, cap_weights)
# moved from EXEMPT to FOLDED — the backlog is now 119 files.
# 2026-11-21 daily-maintenance round: test_attn_res (T12), test_longctx,
# test_grounded_replay (T39), test_rlcd_head (T35) and test_mini_bench
# (v5.42) moved from EXEMPT to FOLDED — the backlog is now 114 files.
# test_option_matrix was triaged and stays EXEMPT for now: its pairwise
# matrix runs 465 combos in ~157 s, which would materially grow the
# mandated gate; it needs a slimmed smoke subset before folding.
# 2026-11-21 limitations round: test_csa_learned_16x (T117 16x CSA
# curriculum), test_csa_learned_r3 (T95 round-3 compressor + relu2) and
# test_distill_sft (D3 student SFT on teacher answers) moved from
# EXEMPT to FOLDED — the backlog is now 111 files.
# 2026-11-22 daily-maintenance round: test_moe_config_table (OS6),
# test_api_distill (T121) and test_clamped_swiglu (T106) moved from
# EXEMPT to FOLDED — the backlog is now 108 files.
# test_calibrated_prefetcher was triaged and stayed EXEMPT at the time:
# it passes standalone but takes ~47 s wall time (the stable/chaos
# prefetch arms run real training loops), which would materially grow
# the mandated gate — same discipline as test_option_matrix (~157 s);
# both needed slimmed smoke subsets before folding (done below).
# 2026-11-22 limitations round: test_option_matrix (T110; SMOKE subset
# — all 30 singles + the complete 11-pair rejection set + 21 curated
# cross-section builds; the full 465-combo matrix stays in pytest) and
# test_calibrated_prefetcher (T40; training tests at states=20 smoke
# sizes) moved from EXEMPT to FOLDED — the backlog is now 106 files.
# 2026-11-26 limitations round: test_kda_k3_style (T137 KDA layer in
# llama.cpp's kimi-k3 graph style; gained the in-file pytest shim —
# raises / mark.parametrize — and its three parametrized lists were
# hoisted to module level so the wrapper iterates exactly the cases
# pytest runs; 12 cases, ~0.8 s warm) and test_v5_stage_b (T17
# tool-tuned checkpoint end-to-end eval; the checkpoint is a local,
# never-committed artifact, so the gate pins the loud-SKIP contract and
# re-pins the v5.23 agent-stack import chain daily, ~1.8 s warm — the
# 11.4 s standalone figure was the cold torch import the gate already
# pays) moved from EXEMPT to FOLDED — the backlog is now 101 files.
# 2026-11-27 daily-maintenance round: test_calibrated_router (T30),
# test_csa_learned (T93), test_csa_learned_h64 (T94) and
# test_kv_compress (T23) moved from EXEMPT to FOLDED — the backlog is
# now 97 files.
# 2026-11-27 limitations round: test_v5_stage_a (T15 real-model
# integration oracles: attn-res bitwise gate, sparse_top_k decode
# oracle, toy-checkpoint agent-loop smoke; ~3.2 s warm) and
# test_task_grammar (T34 task grammar; ~0.0 s) moved from EXEMPT to
# FOLDED — the backlog is now 95 files.
# 2026-11-28 daily-maintenance round: test_v112_niche (T54 niche
# plugins: MCP wizard / tmux / everything-search), test_v114_blender_omi
# (T56 blender/omi plugins), test_v115_benchmark (T57 benchmark +
# report plugins) and test_v119_voice_ui_drive (T61 voice dialog /
# terminal UI / auto driving) moved from EXEMPT to FOLDED — all plain
# zero-fixture functions, ~3.2 s combined on CPU (the T57 pair pays
# 3.2 s; the other three are sub-0.1 s) — the backlog is now 91 files.
# 2026-11-28 limitations round: test_v16_code (T48 code-execution
# sandbox plugin) and test_v117_swarm (T59 leader-worker swarm plugin)
# moved from EXEMPT to FOLDED — ~0.06 s combined — the backlog is now
# 89 files. test_v14_qwen was triaged and stays EXEMPT: with a qwen/
# checkout present (as on the dev host) it loads a real 0.6B model and
# generates, which is far outside the gate's budget; without one it is
# a pure loud-SKIP, so folding it would pin nothing on CI either.
# 2026-11-29 daily-maintenance round: test_v19_common (T51 common
# plugins batch 1: local search / sqlite / template / web-search stub),
# test_v113_media (T55 video+audio plugins), test_v118_robot_slam_vision
# (T60 multi-robot / SLAM / vision) and test_v121_science (T63
# protein/chem/RL/hardware plugins) moved from EXEMPT to FOLDED — all
# plain zero-fixture functions, ~12.2 s combined cold on CPU
# (v19_common ~9.0 s, v118 ~3.1 s, the other two sub-0.1 s) — the
# backlog is now 85 files. test_v14_qwen's 2026-11-28 triage (real 0.6B
# load on hosts with a qwen/ checkout) still stands.
# 2026-11-30 daily-maintenance round: test_v15_math (T47 math
# augmentation: symbolic verify + CoT scaffold), test_v111_office (T53
# office plugins: excel/docx/pptx/youtube), test_v120_dna (T62 DNA
# sequence analysis) and test_v122_crypto_cloud (T64 crypto /
# benchmark-v2 / cloud / math-v2 plugins) moved from EXEMPT to FOLDED —
# all plain zero-fixture functions, ~7 s combined cold on CPU
# (v111_office ~4.0 s writing real office files, v120_dna ~2.9 s, the
# other two sub-0.1 s) — the backlog is now 81 files.
# 2026-11-30 limitations round: test_v116_robot (T58 robot control,
# mock mode + TrustGate gating) and test_v17_ic (T49 IC design +
# verification, RTL/UVM with a mock model) moved from EXEMPT to FOLDED —
# zero-fixture plain functions, ~8 s combined cold on CPU (nearly all of
# it the 300-epoch toy DecisionHead fit inside the robot gating test;
# the IC suite is sub-0.1 s) — the backlog is now 79 files.
# 2026-12-01 daily-maintenance round: test_v18_agent_plugins (T50
# memory/terminal/fetch/fs/time plugins), test_v19_extended (T51
# sqlite/github/search/slack/excel plugins), test_v123_spatial (T165
# pano2world client against an in-process stub server) and
# test_mtp_light (T105 MiMo-style light MTP head) moved from EXEMPT to
# FOLDED — all plain zero-fixture functions, ~10.5 s combined cold on
# CPU (v18_agent ~5.8 s, v123_spatial ~3.1 s, mtp_light ~1.1 s,
# v19_extended ~0.5 s) — the backlog is now 75 files.
# 2026-12-01 limitations round: test_kv_share (T109 cross-layer KV
# sharing, Gemma 3n/4-style MLA KV reuse) and test_quantile_balancing
# (T116 Stable LatentMoE quantile balancing routing) moved from EXEMPT
# to FOLDED — zero-fixture plain torch functions, ~13 s combined cold
# on CPU (kv_share ~10.8 s building real MLA modules incl. an oracle
# attention comparison, quantile_balancing ~2.0 s) — the backlog is
# now 73 files.
# 2026-12-02 daily-maintenance round: test_nope_temperature (T107
# Llama-4 NoPE attention temperature), test_global_prope_kv (T108
# Gemma-4 p-RoPE + K=V global layers), test_mopd (T115 multi-teacher
# on-policy distillation), test_ple (T128 Gemma-3n/4 per-layer
# embeddings) and test_lm_decision_head (v5.41 LM-backed DecisionHead
# oracles) moved from EXEMPT to FOLDED — all plain zero-fixture
# functions, ~4.7 s combined cold on CPU (ple ~1.5 s, mopd ~1.3 s,
# prope_kv ~1.0 s, nope ~0.7 s, decision_head ~0.2 s) — the backlog is
# now 68 files. test_logit_kd was evaluated as a candidate and left
# EXEMPT: its checkpoint round-trip mmap (np.memmap train.bin) trips a
# Windows file-lock on tempdir teardown (WinError 32) — same failure
# class as the hsh_presets teardown fixed on 2026-12-01; needs the
# memmap released before cleanup before it can fold.
# 2026-12-02 limitations round: test_logit_kd (T125 LB4 cross-tokenizer
# logit KD) moved from EXEMPT to FOLDED after exactly that fix —
# TokenShard/KDShard grew close() (+ context manager), KDShard.__init__
# releases its three memmaps on the refusal path, and the two shard
# tests close their handles before the TemporaryDirectory teardown.
# ~5 s cold on CPU plus one torch import; test_build_script loud-SKIPs
# where `tokenizers` is absent. The backlog is now 67 files.
# 2026-12-09 daily-maintenance round: test_noul_continuous (T37
# continuous Noul), test_trust_gate (T38 TrustGate calibrated
# abstention), test_trust_gate_v2 (v5.42 Phase 3.2 TrustGate v2),
# test_v110_github_pg (T52 GitHub+PostgreSQL plugins) and
# test_probe_api (T84/M5 probe_api against an in-process mock endpoint)
# moved from EXEMPT to FOLDED — all plain zero-fixture functions, ~14 s
# combined cold on CPU (trust_gate ~8.0 s, noul_continuous ~3.2 s,
# probe_api ~2.8 s, the other two sub-0.1 s) — the backlog is now 62
# files. test_v533_mid was evaluated as a candidate and left EXEMPT per
# the v5.274 discipline: ~46 s cold building a real 360M mid-model
# forward (same class as test_option_matrix's ~47 s). test_v13_mid_model
# stays EXEMPT per the test_v14_qwen precedent: it loud-SKIPs without a
# mid checkpoint and loads a real model where one exists.
# 2026-12-09 limitations round: test_trust_gate_clarify (T86 TrustGate
# CLARIFY three-state oracles) and test_zh_tokenizer_coverage (T114
# zh-TW tokenizer coverage report) moved from EXEMPT to FOLDED — plain
# zero-fixture functions, ~2 s combined cold on CPU (clarify ~0.06 s,
# coverage ~1.9 s measured twice; the daily report's ~19 s estimate for
# the coverage suite was not reproduced on this machine). Count check:
# EXEMPT_SIDECARS actually held 63 entries after the v5.292 round (its
# banner says 62 — one entry drifted); it is now 61 files.
# 2026-12-27 daily-maintenance round (work originally implemented
# 2026-12-10, carried over the upstream v5.294-v5.300 native-model
# week): test_selfgen_meta (T41 RSI routes 2/6 SelfGen + MetaPrefetcher
# oracles), test_quant_calib (v5.42 Phase 2.3 calibration x
# quantization cross oracles) and test_mimo_hybrid (T96 roadmap
# B2-1/B2-2 MiMo-style sliding/global interleave + learnable attention
# sink) moved from EXEMPT to FOLDED — all plain zero-fixture functions,
# ~51 s combined cold on CPU (selfgen_meta ~32 s, quant_calib ~11 s,
# mimo_hybrid ~8 s, each including one cold torch import the gate
# already pays) — the backlog is now 59 files. test_toy_bpe and
# test_kda_subchunk were triaged and stay EXEMPT: both import pytest
# with no in-file shim (no pytest-optional fallback), so they cannot
# run under the daily gate's pytest-less interpreter. test_multiseed /
# test_midtrain stay EXEMPT: both spawn subprocess runs of repo scripts
# (and test_multiseed also imports pytest).
# 2026-12-27 limitations round (originally implemented 2026-12-10; the
# wrappers were lost when the tree was refreshed for the native-model
# week, re-applied today against identical sidecar contents):
# test_swarm_parallel (T80/B1-6 true parallel swarm delegation) and
# test_smebu_sandwich (T111/U7 SMEBU expert-bias + depth-scaled
# sandwich norm) moved from EXEMPT to FOLDED — plain zero-fixture
# functions, ~8.5 s combined cold on CPU (swarm_parallel ~4.1 s — its
# speedup pin asserts two 0.6 s sleepers finish in <0.95 s, a 58%
# margin but still a wall-clock assert — and smebu_sandwich ~4.4 s) —
# the backlog is now 57 files. test_std_bench stays EXEMPT: it spins up
# a ThreadingHTTPServer (same port-binding class as test_hsh_web).
# 2026-12-31 limitations round (the pytest-shaped backlog's first folds
# via the shared tests/_pytest_shim.py): test_toy_bpe (Issue #5 toy BPE
# training path) and test_kda_subchunk (T136 sub-chunked KDA delta rule)
# moved from EXEMPT to FOLDED. Both files — plus test_kda_chunked, whose
# _inputs/_loop helpers test_kda_subchunk imports — now fall back to the
# shared shim when pytest is absent, and the shim grew a scalar approx()
# subset (pytest's exact rule |a-e| <= max(rel*|e|, abs)) for
# test_toy_bpe's real-word-rate pin; the wrapper expands the 40
# parametrize combinations of test_subchunk_equals_loop_fp64 with
# explicit arguments. Cold cost on this machine: toy_bpe ~13 s (its
# examples/train_toy_bpe import pulls torch, which the gate process
# already holds, plus one 1024-vocab BPE training run) and kda_subchunk
# ~2 s — the backlog is now 55 files. test_kda_chunked itself stays
# EXEMPT: importable under the gate now, but its own fold (several
# parametrized model-level comparisons) is a separate round's
# measurement.
# OpenAI-compatible stream smoke (serving/openai_stream_smoke.py):
# test_openai_stream_smoke is exempt for the same reason as test_hsh_web.
# It binds 127.0.0.1 through ThreadingHTTPServer on an ephemeral port and
# reads a live SSE response (including a bounded timeout), so it is not a
# clean in-process fold for the daily TESTS list. pytest collects
# helioslm_v5/tests/test_openai_stream_smoke.py, which is what CI runs.
# This entry is an extra exemption on top of the 178-file legacy backlog,
# not a file from that snapshot.
# Worker launch env (serving/worker.env.example): test_worker_launch_env
# is folded the day it landed. It only reads checked-in text (no socket,
# no sleep, no network). Leaving it exempt would let a bad served name,
# a quantization flag, or a pasted token pass the daily gate.
# test_openai_stream_smoke stays exempt because it binds 127.0.0.1.
# ---------------------------------------------------------------------------

FOLDED_SIDECARS = {
    'test_native_05b': 'test_native_groundwork_suite',
    'test_native_cpu_runner': 'test_native_groundwork_suite',
    'test_native_corpus_review_audit': 'test_native_groundwork_suite',
    'test_native_pretrain': 'test_native_pretrain_suite',
    'test_native_moe': 'test_native_moe_suite',
    'test_atlas_camera_oracle': 'test_atlas_camera_oracle_suite',
    "test_selfgen_meta": "test_selfgen_meta_suite",
    "test_quant_calib": "test_quant_calib_suite",
    "test_mimo_hybrid": "test_mimo_hybrid_suite",
    "test_swarm_parallel": "test_swarm_parallel_suite",
    "test_smebu_sandwich": "test_smebu_sandwich_suite",
    "test_toy_bpe": "test_toy_bpe_suite",
    "test_kda_subchunk": "test_kda_subchunk_suite",
    "test_lm_harness_generation": "test_lm_harness_generation_suite",
    "test_director_plan": "test_director_plan_suite",
    "test_zhtw_corpus": "test_zhtw_corpus_suite",
    "test_api_accounting": "test_api_accounting_suite",
    "test_eval_comparison": "test_eval_comparison_suite",
    "test_moe_batched_dispatch": "test_moe_dispatch_suite",
    "test_kda_recompute": "test_kda_recompute_suite",
    "test_moe_compile": "test_moe_compile_suite",
    "test_kda_fla": "test_kda_fla_suite",
    "test_adaptive_batch_fallback": "test_adaptive_batch_suite",
    "test_compile_graph_breaks": "test_compile_graph_breaks_suite",
    "test_handover_resume": "test_handover_resume_suite",
    "test_rephrase": "test_rephrase_suite",
    "test_mcq_reward": "test_mcq_reward_suite",
    "test_grounded_report": "test_grounded_report_suite",
    "test_report_abstain": "test_report_abstain_suite",
    "test_pulmoguard_gate": "test_pulmoguard_gate_suite",
    # limitations round 2026-11-02 (daily-report triage candidates)
    "test_long_horizon_bench": "test_long_horizon_bench_suite",
    "test_external_model_gate": "test_external_model_gate_suite",
    "test_lora": "test_lora_suite",
    "test_hsh_clinical": "test_hsh_clinical_suite",
    "test_data_guard": "test_data_guard_suite",
    # v5.228 (2026-11-03): new sidecar, folded the day it landed
    "test_ot_bugfix_bench": "test_ot_bugfix_bench_suite",
    # limitations round 2026-11-04 (hsh harness core)
    "test_hsh_session": "test_hsh_session_suite",
    "test_hsh_tools": "test_hsh_tools_suite",
    "test_hsh_loop": "test_hsh_loop_suite",
    "test_hsh_presets": "test_hsh_presets_suite",
    # limitations round 2026-11-04 (hsh kernel + offline llm pins)
    "test_hsh_kernel": "test_hsh_kernel_suite",
    "test_hsh_llm": "test_hsh_llm_suite",
    "test_hsh_eval_observation": "test_hsh_llm_suite",
    # published KV-cache row: analytic pin, folded the day it landed
    "test_kv_cache_analytic": "test_kv_cache_analytic_suite",
    # worker launch env: file parse, folded the day it landed
    "test_worker_launch_env": "test_worker_launch_env_suite",
    # Mac MLX zips + page section (v5.245): tmp dirs and one CLI subprocess
    "test_mlx_mac": "test_mlx_mac_suite",
    # serving load test + monitoring stack (v5.249): file parse + pure math
    "test_serving_monitoring": "test_serving_monitoring_suite",
    # docs/runs acceptance reports (v5.293): file parse, folded the day it landed
    "test_run_reports": "test_run_reports_suite",
    # v5.251 (2026-11-06): daily-maintenance backlog triage
    "test_teacher_license_audit": "test_teacher_license_audit_suite",
    "test_pretrain_pilot": "test_pretrain_pilot_suite",
    "test_review_regressions": "test_review_regressions_suite",
    "test_cloudflare_bundles": "test_cloudflare_bundles_suite",
    # limitations round 2026-11-06 (hub / ruler-lite / review fixes)
    "test_hub": "test_hub_suite",
    "test_ruler_lite": "test_ruler_lite_suite",
    "test_review_fixes": "test_review_fixes_suite",
    # daily-maintenance round 2026-11-07 (v5.255): merge / MHC / BPE
    "test_merge": "test_merge_suite",
    "test_mhc": "test_mhc_suite",
    "test_mhc_sinkhorn": "test_mhc_sinkhorn_suite",
    "test_bpe": "test_bpe_suite",
    # limitations round 2026-11-07 (prefix pool / ledger / stop metrics)
    "test_prefix_pool_chained": "test_prefix_pool_chained_suite",
    "test_pool_ledger": "test_pool_ledger_suite",
    "test_stop_calibration": "test_stop_calibration_suite",
    # daily-maintenance round 2026-11-08 (v5.258): guard / think / docs
    "test_oracle_guard": "test_oracle_guard_suite",
    "test_think": "test_think_suite",
    "test_thinking_budget": "test_thinking_budget_suite",
    # roadmap 2026Q4-v2 improvement 5 (2026-11-24): decode-strategy
    # layer landed with its oracle sidecar, folded the same day
    "test_decode_strategy": "test_decode_strategy_suite",
    "test_three_modes": "test_three_modes_suite",
    "test_skill_docs": "test_skill_docs_suite",
    # limitations round 2026-11-08 (package tiers / prereg plans)
    "test_package_tiers": "test_package_tiers_suite",
    "test_prereg": "test_prereg_suite",
    # daily-maintenance round 2026-11-09 (v5.260): grounding / decision /
    # copy curriculum / DPO / decision head / first-k-dense
    "test_grounding": "test_grounding_suite",
    "test_decision": "test_decision_suite",
    "test_copy_curriculum": "test_copy_curriculum_suite",
    "test_dpo": "test_dpo_suite",
    "test_decision_head": "test_decision_head_suite",
    "test_first_k_dense": "test_first_k_dense_suite",
    # limitations round 2026-11-09 (gated conv / artifact tiers / RLCD
    # outcome loop / SFT data pipeline)
    "test_gated_conv": "test_gated_conv_suite",
    "test_artifact_tiers": "test_artifact_tiers_suite",
    "test_decision_data": "test_decision_data_suite",
    "test_finetune_data": "test_finetune_data_suite",
    # daily-maintenance round 2026-11-10 (v5.263): calibration board /
    # cost-per-task / data quality / chat / agent workflow / decision
    # head integration — the fold surfaced and fixed the CRLF-digest
    # and Windows path-separator bugs (see module banner above)
    "test_calibration_board": "test_calibration_board_suite",
    "test_cost_per_task": "test_cost_per_task_suite",
    "test_data_quality": "test_data_quality_suite",
    "test_chat": "test_chat_suite",
    "test_agent_workflow": "test_agent_workflow_suite",
    "test_decision_head_integration": "test_decision_head_integration_suite",
    # limitations round 2026-11-10 (abstain / base-gap / decontam /
    # distill filter)
    "test_abstain": "test_abstain_suite",
    "test_base_gap": "test_base_gap_suite",
    "test_decontam": "test_decontam_suite",
    "test_distill_filter": "test_distill_filter_suite",
    # daily-maintenance round 2026-11-11 (v5.264): chat-tuned summary /
    # CSA / DSA oracle / disagg / disagg Pareto / multi-env / file env
    "test_chat_tuned": "test_chat_tuned_suite",
    "test_csa": "test_csa_suite",
    "test_dsa": "test_dsa_suite",
    "test_disagg": "test_disagg_suite",
    "test_disagg_pareto": "test_disagg_pareto_suite",
    "test_envs": "test_envs_suite",
    "test_file_env": "test_file_env_suite",
    # limitations round 2026-11-11: T145 chunked-CE pins / T130 CPT
    # plan-cost-mixture-prereg pins
    "test_cpt_chunked_ce": "test_cpt_chunked_ce_suite",
    "test_cpt_plan": "test_cpt_plan_suite",
    # v5.268 own 0.3B base (JAX/TPU pretraining path)
    "test_jax_pretrain": "test_jax_pretrain_suite",
    # daily-maintenance round 2026-11-14: agent harness / three-modes
    # benchmark / GRPO length / GRPO U1 / D4 agent distillation
    "test_harness": "test_harness_suite",
    "test_benchmark": "test_benchmark_suite",
    "test_grpo_length": "test_grpo_length_suite",
    "test_grpo_u1": "test_grpo_u1_suite",
    "test_distill_agent": "test_distill_agent_suite",
    # daily-maintenance round 2026-11-17: v5.23 agent layer / SWE gates /
    # SWE agent RL / tool-call recovery / deep harness wiring
    "test_agent": "test_agent_suite",
    "test_swe_bench": "test_swe_bench_suite",
    "test_swe_agent_rl": "test_swe_agent_rl_suite",
    "test_tool_recovery": "test_tool_recovery_suite",
    "test_harness_deep": "test_harness_deep_suite",
    # limitations round 2026-11-17: T140 fused chunked CE / T134 CPT
    # pilot (mixture fetch, train loop, gap table)
    "test_chunked_ce": "test_chunked_ce_suite",
    "test_cpt_pilot": "test_cpt_pilot_suite",
    # daily-maintenance round 2026-11-21 (v5.273): T12 attn-res oracles /
    # longctx needle probes / T39 grounded replay / T35 RLCD head /
    # v5.42 mini-bench harness
    "test_attn_res": "test_attn_res_suite",
    "test_longctx": "test_longctx_suite",
    "test_grounded_replay": "test_grounded_replay_suite",
    "test_rlcd_head": "test_rlcd_head_suite",
    "test_mini_bench": "test_mini_bench_suite",
    # limitations round 2026-11-21: T117 16x CSA curriculum / T95 round-3
    # compressor + relu2 / D3 student SFT on teacher answers
    "test_csa_learned_16x": "test_csa_learned_16x_suite",
    "test_csa_learned_r3": "test_csa_learned_r3_suite",
    "test_distill_sft": "test_distill_sft_suite",
    # daily-maintenance round 2026-11-22 (v5.274): OS6 MoE config table /
    # T121 API-teacher distillation / T106 gpt-oss clamped SwiGLU
    "test_moe_config_table": "test_moe_config_table_suite",
    "test_api_distill": "test_api_distill_suite",
    "test_clamped_swiglu": "test_clamped_swiglu_suite",
    # limitations round 2026-11-22: T110 option matrix (smoke subset) /
    # T40 calibrated prefetcher (states=20 smoke sizes)
    "test_option_matrix": "test_option_matrix_suite",
    "test_calibrated_prefetcher": "test_calibrated_prefetcher_suite",
    # review-plan closure 2026-11-23 (direct-edit round): the B1-1
    # IndexShare, B1-5 --mla-every and K3 block-order sidecars move
    # from EXEMPT to FOLDED. Their wrappers live in
    # case_review_folds.py (this file is too large for safe API
    # transcription), so the coverage guard resolves wrapper names
    # across both modules.
    "test_indexer_share": "test_indexer_share_suite",
    "test_mla_every": "test_mla_every_suite",
    "test_k3_block": "test_k3_block_suite",
    # limitations round 2026-11-26: T137 KDA kimi-k3-style layer (in-file
    # shim, hoisted parametrized lists) / T17 stage-B checkpoint eval
    # (loud-SKIP contract while the checkpoint stays uncommitted)
    "test_kda_k3_style": "test_kda_k3_style_suite",
    "test_v5_stage_b": "test_v5_stage_b_suite",
    # daily-maintenance round 2026-11-27 (v5.277): T30 calibrated
    # router / T93 CSA learned compressor / T94 hidden-64 compressor /
    # T23 kv-compress causality (re-applied after the 2026-11-26 run was
    # clobbered by a concurrent instance before its commit)
    "test_calibrated_router": "test_calibrated_router_suite",
    "test_csa_learned": "test_csa_learned_suite",
    "test_csa_learned_h64": "test_csa_learned_h64_suite",
    "test_kv_compress": "test_kv_compress_suite",
    # limitations round 2026-11-27: T15 stage-A real-model oracles /
    # T34 task grammar (both zero-fixture plain functions)
    "test_v5_stage_a": "test_v5_stage_a_suite",
    "test_task_grammar": "test_task_grammar_suite",
    # daily-maintenance round 2026-11-28 (v5.278): T54 niche plugins /
    # T56 blender+omi plugins / T57 benchmark+report plugins /
    # T61 voice+UI+drive plugins (all zero-fixture plain functions)
    "test_v112_niche": "test_v112_niche_suite",
    "test_v114_blender_omi": "test_v114_blender_omi_suite",
    "test_v115_benchmark": "test_v115_benchmark_suite",
    "test_v119_voice_ui_drive": "test_v119_voice_ui_drive_suite",
    # limitations round 2026-11-28: T48 code-sandbox plugin / T59 swarm
    # plugin (both zero-fixture plain functions)
    "test_v16_code": "test_v16_code_suite",
    "test_v117_swarm": "test_v117_swarm_suite",
    # daily-maintenance round 2026-11-29 (v5.280): T51 common plugins
    # batch 1 / T55 video+audio plugins / T60 multi-robot+SLAM+vision /
    # T63 protein+chem+RL+hardware plugins (all zero-fixture plain
    # functions)
    "test_v19_common": "test_v19_common_suite",
    "test_v113_media": "test_v113_media_suite",
    "test_v118_robot_slam_vision": "test_v118_robot_slam_vision_suite",
    "test_v121_science": "test_v121_science_suite",
    # daily-maintenance round 2026-11-30 (v5.281): T47 math augmentation
    # / T53 office plugins / T62 DNA analysis / T64 crypto+bench-v2+
    # cloud+math-v2 plugins (all zero-fixture plain functions)
    "test_v15_math": "test_v15_math_suite",
    "test_v111_office": "test_v111_office_suite",
    "test_v120_dna": "test_v120_dna_suite",
    "test_v122_crypto_cloud": "test_v122_crypto_cloud_suite",
    # limitations round 2026-11-30: T58 robot control (mock mode +
    # TrustGate gating, ~8 s cold for the toy DecisionHead fit) / T49 IC
    # design+verification (RTL/UVM with mock model, <0.1 s)
    "test_v116_robot": "test_v116_robot_suite",
    "test_v17_ic": "test_v17_ic_suite",
    # daily-maintenance round 2026-12-01 (v5.283): T50 agent plugins /
    # T51 extended plugins / T165 spatial plugin (stub server, no GPU) /
    # T105 MiMo-style light MTP head (all zero-fixture plain functions)
    "test_v18_agent_plugins": "test_v18_agent_plugins_suite",
    "test_v19_extended": "test_v19_extended_suite",
    "test_v123_spatial": "test_v123_spatial_suite",
    "test_mtp_light": "test_mtp_light_suite",
    # limitations round 2026-12-01: T109 cross-layer KV sharing (MLA,
    # ~11 s cold) / T116 quantile balancing MoE routing (~2 s cold)
    "test_kv_share": "test_kv_share_suite",
    "test_quantile_balancing": "test_quantile_balancing_suite",
    # daily-maintenance round 2026-12-02 (v5.285): T107 Llama-4 NoPE
    # temperature / T108 Gemma-4 p-RoPE + K=V global layers / T115
    # multi-teacher on-policy distillation / T128 per-layer embeddings /
    # v5.41 LM-backed DecisionHead (all zero-fixture plain functions)
    "test_nope_temperature": "test_nope_temperature_suite",
    "test_global_prope_kv": "test_global_prope_kv_suite",
    "test_mopd": "test_mopd_suite",
    "test_ple": "test_ple_suite",
    "test_lm_decision_head": "test_lm_decision_head_suite",
    # limitations round 2026-12-02: T125 LB4 cross-tokenizer logit KD,
    # folded together with the TokenShard/KDShard memmap close() fix it
    # needed on Windows (~5 s cold + one torch import)
    "test_logit_kd": "test_logit_kd_suite",
    "test_local_doctor": "test_local_artifact_tools_suite",
    "test_local_manifest": "test_local_artifact_tools_suite",
    # daily-maintenance round 2026-12-09 (v5.292): T37 continuous Noul /
    # T38 TrustGate calibrated abstention / v5.42 TrustGate v2 / T52
    # GitHub+PostgreSQL plugins / T84 probe_api against a mock endpoint
    # (all zero-fixture plain functions)
    "test_noul_continuous": "test_noul_continuous_suite",
    "test_trust_gate": "test_trust_gate_suite",
    "test_trust_gate_v2": "test_trust_gate_v2_suite",
    "test_v110_github_pg": "test_v110_github_pg_suite",
    "test_probe_api": "test_probe_api_suite",
    # limitations round 2026-12-09: T86 TrustGate CLARIFY three-state
    # oracles (~0.1 s cold) / T114 zh-TW tokenizer coverage report
    # (~2 s measured cold; the daily report's ~19 s estimate was not
    # reproduced)
    "test_trust_gate_clarify": "test_trust_gate_clarify_suite",
    "test_zh_tokenizer_coverage": "test_zh_tokenizer_coverage_suite",
}

# Pre-guard legacy backlog (2026-11-02 snapshot), NOT yet triaged for
# folding. Being listed here is not an endorsement that a file should
# stay out of the gate; it only means "known, pending triage".
EXEMPT_SIDECARS = {
    # Requires real CUDA and fresh processes; CPU CI skips explicitly.
    'test_native_cuda_runner',
    'test_async_grpo',
    'test_bench_quant', 'test_build_release',
    'test_cuda_device_paths', 'test_cuda_smoke', 'test_custom_attention_notebook',
    'test_cvdp_bench',
    'test_device_matrix',
    'test_distill_gen',
    'test_gguf_quant',
    'test_gpu_batch_run',
    'test_hca_rescue', 'test_hdl_bench', 'test_hdl_data', 'test_hdl_git_sources',
    'test_hdl_projects', 'test_hdl_reward', 'test_hdl_train_eval', 'test_hf_license_audit',
    'test_hsh_egress', 'test_hsh_extras', 'test_hsh_interaction',
    'test_hsh_mcp',
    'test_hsh_skills',
    'test_hsh_web',
    'test_k3_llamacpp_parts', 'test_kda_chunked',
    'test_llamacpp_export', 'test_llamacpp_kimi_k3',
    'test_llamacpp_tokenizer', 'test_lm_harness',
    'test_longctx_harness',
    'test_midtrain',
    'test_mla_expanded_training',
    'test_mtp_rollout',
    'test_multiseed', 'test_nvfp4_qat_e2e',
    # Binds 127.0.0.1 (ephemeral port); same exemption as test_hsh_web.
    'test_openai_stream_smoke',
    # v5.253: one case binds 127.0.0.1 (a llama-server stand-in); same
    # exemption as test_openai_stream_smoke. pytest still runs it in CI.
    'test_distill_local_3070',
    'test_prune_kd_gemma4', 'test_qwen_next',
    'test_repo_longctx',
    'test_rtllm_bench',
    'test_std_bench',
    'test_term_bench',
    'test_tw_bench', 'test_uvm_bench',
    'test_v13_mid_model', 'test_v14_qwen',
    'test_v533_mid', 'test_v5_cases',
    'test_web_ui', 'test_web_ui_v2',
    'test_zh_train_speed',
}


def test_worker_launch_env_suite():
    """Checked-in worker env (served name, MTP, lengths, no secrets).

    Folded the day it landed, same shape as test_kv_cache_analytic:
    one in-process function, no fixtures, no socket. EXEMPT_SIDECARS is
    the pre-guard backlog plus port-binding sidecars such as
    test_openai_stream_smoke; this file is neither.
    """
    from helioslm_v5.tests import test_worker_launch_env as m
    expected = {"test_worker_launch_env"}
    _drift_guard(m, expected)
    m.test_worker_launch_env()
    _pass("test_worker_launch_env_suite",
          "worker.env.example: helioslm, MTP x4, len 16384, "
          "16 seqs, no quant, no secret")


def test_run_reports_suite():
    """docs/runs acceptance reports (T2, HDL route A1), v5.293.

    Folded the day it landed: plain functions that read checked-in
    Markdown, no fixtures, no socket.
    """
    from helioslm_v5.tests import test_run_reports as m
    expected = {"test_reports_listed_in_index",
                "test_each_report_pins_a_checkpoint_sha256",
                "test_a1_report_hashes_are_well_formed",
                "test_reports_keep_public_text_rules"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_run_reports_suite",
          "docs/runs: 2 reports indexed, checkpoint sha256 pinned, "
          "A1 hash table well formed")


def test_serving_monitoring_suite():
    """Serving load-test summary math and monitoring config wiring (v5.249).

    Folded the day it landed: plain functions that read checked-in text,
    no socket, no sleep. Pins alert / dashboard metric names to vLLM 0.33.0.
    """
    from helioslm_v5.tests import test_serving_monitoring as m
    expected = {"test_summarize_math", "test_alert_and_dashboard_metrics_exist",
                "test_stack_wiring", "test_serving_monitoring"}
    _drift_guard(m, expected)
    m.test_serving_monitoring()
    _pass("test_serving_monitoring_suite",
          "loadtest summary, alerts/dashboard metrics in vLLM 0.33.0, stack wiring")


def test_mlx_mac_suite():
    """Mac (Apple Silicon) MLX download zips and page section (v5.245).

    Folded the day it landed: plain functions; the tmp_path ones get a
    real TemporaryDirectory each. No mlx install needed (the CLI test
    uses ready MLX directories)."""
    from helioslm_v5.tests import test_mlx_mac as m
    plain = ["test_mac_rows_cover_both_models", "test_quant_recipes"]
    with_tmp = ["test_bundle_mlx_zip", "test_bundle_mlx_checks_bits_and_weights",
                "test_mac_section_order_and_commands", "test_build_site_with_mac",
                "test_add_mac_to_built_site_replaces_earlier_section",
                "test_package_mlx_cli_with_ready_dirs",
                "test_mlx_config_fixes_from_per_layer_config"]
    _drift_guard(m, set(plain + with_tmp))
    for n in plain:
        getattr(m, n)()
    for n in with_tmp:
        with tempfile.TemporaryDirectory() as t:
            getattr(m, n)(Path(t))
    _pass("test_mlx_mac_suite",
          "MLX zip layout, Mac rows by memory, site section, CLI, config fix")
# ---------------------------------------------------------------------------
# v5.240 (2026-11-05): daily-maintenance fold — four more exempt-backlog
# sidecars whose subsystems moved in the last three days (teacher licence
# audit gained the Kimi-K3.1-Pro row in v5.239; the pretrain pilot's WSD
# schedule and the review-regression oracles were touched in the same
# window; Cloudflare bundles gained the local-run guide and measured-speed
# sections in v5.238). Same wrapper pattern as v5.225: drift-guarded
# function sets, parametrized cases called with their full lists,
# tmp_path as real TemporaryDirectory, monkeypatch via the stand-in.
# test_distill_gen stays exempt for now: its CLI test binds 127.0.0.1
# (same exemption class as test_hsh_web / test_openai_stream_smoke).
# ---------------------------------------------------------------------------


def test_teacher_license_audit_suite():
    """T120 distillation teacher licence audit (v5.82 + the v5.239
    Kimi-K3.1-Pro row) under the daily gate. Pins: every teacher has a
    reviewed reading with a verdict and conditions; a changed or
    unreviewed licence is refused; PENDING rows are unusable until
    pinned; the committed live audits (2026-10-20/23/24, OS4 rows, MIT
    rows) and the dated Kimi/Qwen rows. Offline: no pytest import, no
    network."""
    from helioslm_v5.tests import test_teacher_license_audit as m
    expected = {"test_reviews_complete",
                "test_changed_or_unreviewed_licence_is_refused",
                "test_pending_rows_are_not_usable_until_pinned",
                "test_committed_audit", "test_2026_10_24_rows",
                "test_2026_10_30_kimi_rows", "test_2026_11_03_qwen_row",
                "test_2026_11_05_kimi_k31_row", "test_2026_11_06_vendor_rows"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_teacher_license_audit_suite",
          "T120 teacher licence audit: all 9 sidecar tests (incl. the "
          "v5.239 Kimi-K3.1-Pro row and the v5.254 Gemma 4 / Grok 2 "
          "rows) under the daily gate")


def test_pretrain_pilot_suite():
    """T122 100M pilot pretraining loop (v5.83) under the daily gate —
    tiny and on CPU. Pins: every architecture builds with the routed
    arms within 25% of the dense active parameters; shard round-trip
    and uint16 overflow refusal; LR warmup/cosine and the WSD decay
    shapes; exact resume (bitwise) and a non-finite stop that resumes
    bitwise; the prepare-data script."""
    from helioslm_v5.tests import test_pretrain_pilot as m
    expected = {"test_configs", "test_shards", "test_lr_schedule",
                "test_wsd_schedule", "test_wsd_decay_data_switch",
                "test_exact_resume_and_learning",
                "test_nonfinite_stop_then_resume_is_bitwise",
                "test_prepare_data_script", "test_restricted_checkpoint_loads"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_pretrain_pilot_suite",
          "T122 pretrain pilot: all 9 sidecar tests (tiny CPU loops, "
          "bitwise resume) under the daily gate")


def test_review_regressions_suite():
    """Project-review P1/P2 regression oracles under the daily gate.
    Parametrized cases run with their full lists; tmp_path gets a real
    TemporaryDirectory; monkeypatch gets the _MonkeyPatch stand-in
    (undo in finally, so a failure cannot leak patched modules)."""
    from helioslm_v5.tests import test_review_regressions as m
    expected = {"test_cpt_rejects_batch_before_optimizer",
                "test_pretrain_rejects_non_finite_before_step",
                "test_prefix_eviction_does_not_break_generation",
                "test_mixed_kd_preserves_unaligned_and_masked_tokens",
                "test_pretrain_without_teacher_targets_matches_plain_ce",
                "test_session_store_concurrent_updates_are_atomic",
                "test_session_append_and_each_listener_receive_detached_events",
                "test_release_selection_imports"}
    _drift_guard(m, expected)
    for fault in ["loss", "nan_grad", "inf_grad", "remote"]:
        mp = _MonkeyPatch()
        try:
            m.test_cpt_rejects_batch_before_optimizer(fault, mp)
        finally:
            mp.undo()
    for fault in ["loss", "nan_grad", "inf_grad"]:
        mp = _MonkeyPatch()
        try:
            with tempfile.TemporaryDirectory() as t:
                m.test_pretrain_rejects_non_finite_before_step(
                    fault, Path(t), mp)
        finally:
            mp.undo()
    for capacity in [0, 1, 2]:
        for length in [6, 7]:
            m.test_prefix_eviction_does_not_break_generation(capacity,
                                                             length)
    for alpha in [0.0, 0.5, 1.0]:
        m.test_mixed_kd_preserves_unaligned_and_masked_tokens(alpha)
    mp = _MonkeyPatch()
    try:
        with tempfile.TemporaryDirectory() as t:
            m.test_pretrain_without_teacher_targets_matches_plain_ce(
                Path(t), mp)
    finally:
        mp.undo()
    for second in ["append", "rename", "params"]:
        with tempfile.TemporaryDirectory() as t:
            m.test_session_store_concurrent_updates_are_atomic(
                Path(t), second)
    m.test_session_append_and_each_listener_receive_detached_events()
    with tempfile.TemporaryDirectory() as t:
        m.test_release_selection_imports(Path(t))
    _pass("test_review_regressions_suite",
          "review P1/P2 regressions: all 8 sidecar tests (incl. 4+3 "
          "fault rows, 3x2 eviction matrix, 3 KD alphas, 3 concurrency "
          "modes) under the daily gate")


class _TmpPathFactory:
    """Subset of pytest's tmp_path_factory used by the wrapped sidecar
    suites (v5.240): ``mktemp(name)`` makes and returns a subdirectory
    of one TemporaryDirectory owned by the caller."""

    def __init__(self, root):
        self._root = Path(root)

    def mktemp(self, name):
        p = self._root / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def test_cloudflare_bundles_suite():
    """T163 Cloudflare download bundles (v5.188 + the v5.238 local-run
    guide / measured-speed sections) under the daily gate. The
    module-scoped `dist` fixture (a lite model packaged into two tiers)
    is built once through a _TmpPathFactory stand-in and shared across
    the six tests that take it, matching pytest's module scope. No
    network: uploads are dry runs and every URL is a string check."""
    from helioslm_v5.tests import test_cloudflare_bundles as m
    expected = {"test_bundle_per_quant",
                "test_modelfile_points_at_its_own_gguf",
                "test_site_lists_every_tier_and_links_r2",
                "test_base_url_refusals", "test_cli_and_dry_run_upload",
                "test_site_has_local_run_guide",
                "test_site_has_measured_speed_and_mtp_tip",
                "test_site_offers_26b_on_8gb",
                "test_chat_commands_turn_thinking_off_in_template"}
    _drift_guard(m, expected)
    # Real pytest wraps fixture functions so direct calls fail; unwrap
    # (_fixture_function) in that case. Under the shim the decorator is
    # the identity and there is nothing to unwrap.
    dist_fn = getattr(m.dist, "_fixture_function", m.dist)
    with tempfile.TemporaryDirectory() as dist_root:
        dist = dist_fn(_TmpPathFactory(dist_root))
        for fn in (m.test_bundle_per_quant,
                   m.test_modelfile_points_at_its_own_gguf,
                   m.test_site_lists_every_tier_and_links_r2,
                   m.test_cli_and_dry_run_upload,
                   m.test_site_has_local_run_guide,
                   m.test_site_has_measured_speed_and_mtp_tip,
                   m.test_site_offers_26b_on_8gb,
                   m.test_chat_commands_turn_thinking_off_in_template):
            with tempfile.TemporaryDirectory() as t:
                fn(dist, Path(t))
    for url in ["https://github.com/x/y/releases",
                "https://objects.githubusercontent.com/a",
                "https://x.github.io/dl", "http://dl.example.com",
                "dl.example.com"]:
        m.test_base_url_refusals(url)
    _pass("test_cloudflare_bundles_suite",
          "T163 Cloudflare bundles: all 9 sidecar tests (two packaged "
          "tiers, 5 base-url refusals, dry-run upload) under the daily "
          "gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-06): fold three more exempt-backlog sidecars
# into the daily gate — the HF Hub offline round-trip, the RULER-lite
# tasks + probe arms, and the T87 repo-review fix pins. Same wrapper
# pattern as v5.225: drift-guarded function sets, parametrized cases
# called with their full lists, tmp_path as a real TemporaryDirectory,
# monkeypatch via the _MonkeyPatch stand-in (undo in finally, so a
# failure cannot leak the patched hub backend). test_hub and
# test_ruler_lite gained the in-file pytest shim (raises /
# mark.parametrize only); test_review_fixes needs no shim — plain
# asserts, and it inserts helioslm_v5/ on sys.path itself for the
# harness package.
# ---------------------------------------------------------------------------


def test_hub_suite():
    """HF Hub integration (hub.py) under the daily gate — fully offline.
    Pins: the local save/load round-trip is bitwise (weights AND forward
    output); from_hub refuses an untrusted remote unless
    trust_checkpoint=True; push_to_hub/from_hub against a mock backend
    (the _MonkeyPatch stand-in rewrites hub._hub; no network, no token);
    config.json rebuilds every preset exactly (nested dataclasses, tuples
    that JSON turns into lists)."""
    from helioslm_v5.tests import test_hub as m
    expected = {"test_hub_local_roundtrip",
                "test_hub_remote_requires_explicit_trust",
                "test_hub_upload_download_with_mock_backend",
                "test_hub_config_roundtrip_every_preset"}
    _drift_guard(m, expected)
    with tempfile.TemporaryDirectory() as t:
        m.test_hub_local_roundtrip(Path(t))
    m.test_hub_remote_requires_explicit_trust()
    mp = _MonkeyPatch()
    try:
        with tempfile.TemporaryDirectory() as t:
            m.test_hub_upload_download_with_mock_backend(Path(t), mp)
    finally:
        mp.undo()
    m.test_hub_config_roundtrip_every_preset()
    _pass("test_hub_suite",
          "HF Hub offline round-trip: all 4 sidecar tests (bitwise local "
          "round-trip, trust gate, mock-backend upload/download, config "
          "presets) under the daily gate")


def test_ruler_lite_suite():
    """OS7 RULER-lite (eval/ruler_lite.py) under the daily gate. The
    parametrized task test is called once per task with its full length
    list (32/100/257 plus the determinism and too-short-refusal probes);
    the probe-arms test builds all four longctx arms at hidden=64 and
    runs one forward/backward each on CPU."""
    from helioslm_v5.tests import test_ruler_lite as m
    expected = {"test_tasks", "test_probe_arms_run"}
    _drift_guard(m, expected)
    for task in m.rl.TASKS:
        m.test_tasks(task)
    m.test_probe_arms_run()
    _pass("test_ruler_lite_suite",
          "RULER-lite: both sidecar tests (3 tasks x 3 lengths, seed "
          "determinism, too-short refusal, 4 probe arms fwd/bwd) under "
          "the daily gate")


def test_review_fixes_suite():
    """T87 repo-review fixes under the daily gate. No pytest and no
    fixtures: plain functions, tempfile only. Pins: defer_validation with
    a plain gate records TOOL_ERROR instead of crashing and a malformed
    finish does not end the run (AgentLoop and ChatSession); missing +
    wrong-typed args inspect as invalid -> ESCALATE (not CLARIFY); calc
    overflow / 0**-1 are ToolCallError; harness side-effect plugins fail
    closed without a TrustGate and only run on Route.DIRECT."""
    from helioslm_v5.tests import test_review_fixes as m
    expected = {"test_deferred_validation_with_plain_gate_does_not_crash",
                "test_missing_plus_invalid_escalates",
                "test_calc_arithmetic_faults_are_tool_errors",
                "test_harness_gates_fail_closed_and_block_clarify"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_review_fixes_suite",
          "T87 review fixes: all 4 sidecar tests (deferred validation, "
          "invalid-vs-missing routing, calc faults, fail-closed harness "
          "gates) under the daily gate")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-07, v5.255): fold four more
# exempt-backlog sidecars into the daily gate — checkpoint merging
# (linear/task-arithmetic/TIES + the merge_checkpoints CLI), the MHC
# residual stack and its Sinkhorn-constrained variant, and the byte-level
# BPE tokenizer. All four are plain functions: no pytest import, no
# fixtures, no sockets, no CUDA. test_merge.test_merge_script shells out
# to examples/merge_checkpoints.py with capture_output in BYTES (no
# text=), so there is no locale decode path to pin.
# ---------------------------------------------------------------------------


def test_merge_suite():
    """Checkpoint merging (src/training/merge.py) under the daily gate.
    Pins: linear/task-arithmetic/TIES oracles, validation refusals, the
    merge_checkpoints.py CLI round-trip (run.json carried across), and
    the top-k union KL / MOPD selectors."""
    from helioslm_v5.tests import test_merge as m
    expected = {"test_linear", "test_task_arithmetic", "test_ties",
                "test_validation", "test_merge_script",
                "test_topk_union_kl", "test_mopd_topk_union"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_merge_suite",
          "checkpoint merging: all 7 sidecar tests (3 oracle methods, "
          "validation, CLI round-trip, 2 selectors) under the daily gate")


def test_mhc_suite():
    """Manifold-constrained hyper-connections (src/blocks/mhc.py) under
    the daily gate. Pins: residual-equivalent init, gradient flow to all
    paths, manifold non-expansion, and per-T capacity differences."""
    from helioslm_v5.tests import test_mhc as m
    expected = {"test_residual_equivalent_init",
                "test_gradient_flows_to_all_paths",
                "test_manifold_non_expansion", "test_t_capacity_differs"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mhc_suite",
          "MHC stack: all 4 sidecar tests under the daily gate")


def test_mhc_sinkhorn_suite():
    """Sinkhorn-constrained MHC wiring in the full model under the daily
    gate. Pins: off-by-default identity at init, constraint under random
    and extreme inputs and after training steps, decode == full forward,
    the static-HC fold regression, and validation refusals."""
    from helioslm_v5.tests import test_mhc_sinkhorn as m
    expected = {"test_off_by_default_and_identity_at_init",
                "test_constraint_random_and_extreme",
                "test_constraint_survives_training",
                "test_decode_equals_full",
                "test_static_hc_fold_regression", "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mhc_sinkhorn_suite",
          "Sinkhorn MHC: all 6 sidecar tests under the daily gate")


def test_bpe_suite():
    """Byte-level BPE tokenizer (src/tokenizer/bpe.py) under the daily
    gate. Pins: round-trip fidelity on domain strings, separator/space
    fidelity, OOV byte robustness, specials/BOS handling, save/load
    exactness, determinism + vocab cap, and corpus-builder protocol
    coverage."""
    from helioslm_v5.tests import test_bpe as m
    expected = {"test_roundtrip_domain_strings",
                "test_separator_and_space_fidelity",
                "test_oov_bytes_robust", "test_specials_and_bos",
                "test_save_load_exact", "test_determinism_and_vocab_cap",
                "test_corpus_builder_covers_protocol"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_bpe_suite",
          "BPE tokenizer: all 7 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-07): fold three more exempt-backlog sidecars
# into the daily gate — the prefix-pool chained-keys regression, the
# pool-ledger oracles, and the stop-decision calibration metrics. All
# three are plain functions with no pytest, no fixtures, no sockets and
# no CUDA (the pool tests build a lite model on CPU and generate a few
# tokens; stop_calibration is pure eval logic over scripted agents).
# Same drift-guarded wrapper pattern as v5.225.
# ---------------------------------------------------------------------------


def test_prefix_pool_chained_suite():
    """PrefixPool chained block keys (src/inference/prefix_pool.py) under
    the daily gate. Pins the regression where two prompts sharing a
    middle block collided on the un-chained key: with chaining the
    shared block stores 6 distinct entries, A's exact prefix still hits
    after C was stored, and pooled generate stays bit-exact with
    from-scratch generate after cross-prompt block reuse."""
    from helioslm_v5.tests import test_prefix_pool_chained as m
    expected = {"test_prefix_pool_chained_keys"}
    _drift_guard(m, expected)
    m.test_prefix_pool_chained_keys()
    _pass("test_prefix_pool_chained_suite",
          "prefix pool chained keys: 1 sidecar test (6 distinct keys, "
          "prefix hit, bit-exact pooled generate) under the daily gate")


def test_pool_ledger_suite():
    """v5.42 prefix-pool ledger oracles (src/inference/pool_ledger.py,
    Phase 3.1) under the daily gate. Pins: cold-miss/warm-hit reuse
    counts and the 0.5 effective discount over two identical requests;
    partial-prefix reuse counts (4 reused / 2 computed); the empty
    ledger reports discount 0.0 with its scope recorded (no claim
    without requests)."""
    from helioslm_v5.tests import test_pool_ledger as m
    expected = {"test_ledger_counts_reuse", "test_ledger_partial_prefix",
                "test_report_scopes_and_loud_empty"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_pool_ledger_suite",
          "pool ledger: all 3 sidecar tests (reuse counts, partial "
          "prefix, loud empty report) under the daily gate")


def test_stop_calibration_suite():
    """T98 stop-decision metrics (eval/stop_calibration.py, roadmap
    Phase AC / AC5 知止) under the daily gate. Pins: hand-built rows
    with known answers (false_done, confident subset, ran_out,
    tested-before-done share, accuracy split, AUROC); the test-command
    detector; the defining SWE case — a trap patch whose visible tests
    pass is still a FALSE DONE while the careful agent has none; rows
    missing the episode fields are refused, not guessed."""
    from helioslm_v5.tests import test_stop_calibration as m
    expected = {"test_known_rows", "test_test_command_detector",
                "test_trap_is_false_done", "test_refuses_old_rows"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_stop_calibration_suite",
          "stop calibration: all 4 sidecar tests (known rows, command "
          "detector, trap-is-false-done, old-row refusal) under the "
          "daily gate")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-08, v5.258): fold five more
# exempt-backlog sidecars into the daily gate — the oracle-answer guard
# (answer-key isolation), the tri-mode think parser + experience store,
# the thinking-budget state machine, the three-modes report oracles and
# the skill-docs validator. All five are plain functions: no pytest
# import, no fixtures, no sockets, no CUDA.
# ---------------------------------------------------------------------------


def test_oracle_guard_suite():
    """Oracle answer-key guard under the daily gate. Pins: writes and
    answer-key reads are blocked, prefix-sibling escapes are blocked,
    an agent loop cannot self-grade, and an empty protected set fails
    loudly."""
    from helioslm_v5.tests import test_oracle_guard as m
    expected = {"test_guard_blocks_write_and_preserves_oracle",
                "test_guard_blocks_answer_key_read",
                "test_prefix_sibling_escape_blocked",
                "test_agent_loop_self_grading_attempt",
                "test_empty_protected_set_is_loud"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_oracle_guard_suite",
          "oracle guard: all 5 sidecar tests under the daily gate")


def test_think_suite():
    """Tri-mode think parsing and experience store under the daily gate.
    Pins: parse tri-mode, the think session flow, experience recall and
    cross-turn reuse, and replay compatibility."""
    from helioslm_v5.tests import test_think as m
    expected = {"test_parse_tri_mode", "test_think_session_flow",
                "test_experience_store_recall",
                "test_experience_reuse_across_turns",
                "test_replay_compatible"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_think_suite",
          "think/experience store: all 5 sidecar tests under the daily "
          "gate")


def test_thinking_budget_suite():
    """Thinking-budget control under the daily gate. Pins: default
    behaviour unchanged, the budget oracle, the state machine,
    truncation helpers and the A/B artifact."""
    from helioslm_v5.tests import test_thinking_budget as m
    expected = {"test_default_unchanged", "test_budget_oracle",
                "test_state_machine", "test_truncation_helpers",
                "test_ab_artifact"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_thinking_budget_suite",
          "thinking budget: all 5 sidecar tests under the daily gate")


def test_decode_strategy_suite():
    """Decode-strategy layer (roadmap 2026Q4-v2, improvement 5) under
    the daily gate: the strategy layer owns the use_mtp x
    thinking_budget exclusion, generate() delegates as a compatibility
    facade, the default strategy is bit-identical, and a valid budget
    strategy is still enforced."""
    from helioslm_v5.tests import test_decode_strategy as m
    expected = {"test_strategy_layer_owns_the_rule",
                "test_generate_facade_delegates",
                "test_default_strategy_bit_identical",
                "test_budget_strategy_still_enforced"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_decode_strategy_suite",
          "decode strategy layer: all 4 sidecar tests under the daily gate")


def test_three_modes_suite():
    """Three-modes report oracles (T19) under the daily gate: one plain
    function, folded as-is."""
    from helioslm_v5.tests import test_three_modes as m
    expected = {"test_t19_report_oracles"}
    _drift_guard(m, expected)
    m.test_t19_report_oracles()
    _pass("test_three_modes_suite",
          "T19 three-modes report oracles under the daily gate")


def test_skill_docs_suite():
    """Skill-docs validator under the daily gate: one plain function,
    folded as-is."""
    from helioslm_v5.tests import test_skill_docs as m
    expected = {"test_skill_docs_validate"}
    _drift_guard(m, expected)
    m.test_skill_docs_validate()
    _pass("test_skill_docs_suite",
          "skill docs validator under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-08): fold test_package_tiers (T142/T166
# packaging) and test_prereg (Plan E5 pre-registered evaluation) into the
# daily gate. Both files gained the in-file pytest shim. test_prereg's
# three parametrize lists were hoisted to module level
# (_VALIDATION_MUTATIONS / _REL_GATE_MUTATIONS / _COMMITTED_PLANS) so the
# wrapper can iterate the same rows pytest would collect; the shim adds
# approx (default rel=1e-6 / abs=1e-12) for the paired-bootstrap pin.
# test_package_tiers' tokenizer test self-skips under the gate because
# the optional 'tokenizers' package is absent from the managed runtime —
# the wrapper checks importlib.util.find_spec, mirroring pytest's
# importorskip on CI; the shim's importorskip fails loudly if reached.
# tmp_path gets a real TemporaryDirectory; monkeypatch (test_fit_flag)
# gets the _MonkeyPatch stand-in with undo in finally.
# ---------------------------------------------------------------------------


def test_package_tiers_suite():
    """T142/T166 tier packaging (src/export/package.py + examples/
    package_tiers.py / package_hf.py) under the daily gate. 16 of 17
    sidecar tests run unconditionally (lite-model GGUF exports on CPU,
    refusals, CLI subprocesses, imatrix / speculative-draft / KV-cache /
    MoE-offload / reasoning-off / Q3_K pins); the tokenizer-embedding
    test self-skips when the optional 'tokenizers' package is absent
    (same skip as pytest's importorskip on CI)."""
    import importlib.util
    from helioslm_v5.tests import test_package_tiers as m
    expected = {"test_tiers_follow_the_readme_table",
                "test_package_without_tokenizer",
                "test_package_with_tokenizer_writes_modelfile",
                "test_fit_flag", "test_kimi_k3_package", "test_refusals",
                "test_cli_packages_a_pilot_run", "test_unified_memory_tiers",
                "test_package_gguf_external_files",
                "test_package_gguf_quant_override",
                "test_package_hf_imatrix", "test_speculative_draft",
                "test_kv_cache_options", "test_moe_expert_offload_note",
                "test_unified_memory_laptops_on_tiers",
                "test_package_gguf_reasoning_off", "test_q3k_edge_package"}
    _drift_guard(m, expected)
    for name in ("test_tiers_follow_the_readme_table",
                 "test_unified_memory_tiers",
                 "test_unified_memory_laptops_on_tiers"):
        getattr(m, name)()
    skipped = 0
    for name in sorted(expected - {"test_tiers_follow_the_readme_table",
                                   "test_unified_memory_tiers",
                                   "test_unified_memory_laptops_on_tiers",
                                   "test_fit_flag"}):
        if name == "test_package_with_tokenizer_writes_modelfile" and \
                importlib.util.find_spec("tokenizers") is None:
            print("SKIP test_package_with_tokenizer_writes_modelfile: "
                  "'tokenizers' not installed (importorskip semantics)")
            skipped = 1
            continue
        with tempfile.TemporaryDirectory() as t:
            getattr(m, name)(Path(t))
    mp = _MonkeyPatch()
    try:
        with tempfile.TemporaryDirectory() as t:
            m.test_fit_flag(Path(t), mp)
    finally:
        mp.undo()
    # 2026-12-31 (v5.302): report the REAL run count — the previous fixed
    # "16/17 self-skips" string became a lie once tokenizers was installed.
    _pass("test_package_tiers_suite",
          f"tier packaging: {17 - skipped}/17 sidecar tests under the "
          "daily gate (tokenizer-embedding test self-skips without the "
          "optional 'tokenizers' package, as importorskip does on CI)")


def test_prereg_suite():
    """Plan E5 pre-registered evaluation (eval/prereg.py) under the
    daily gate. All 9 sidecar tests; the parametrized ones iterate the
    hoisted module-level lists (13 plan mutations, 4 relative-gate
    mutations, 2 committed plans) so the gate runs every row pytest
    would collect. Pins: canonical lock hash, validation refusals, gate
    verdicts, plan-citation and completeness refusals, relative gates
    (CI above margin), PENDING revisions, paired bootstrap, and the
    committed v1.0 / v2.0 plans."""
    from helioslm_v5.tests import test_prereg as m
    expected = {"test_lock_is_canonical_and_edit_sensitive",
                "test_validation_rejects", "test_gate_verdicts",
                "test_results_must_cite_this_plan_and_be_complete",
                "test_relative_gate_validation",
                "test_relative_gate_verdicts",
                "test_pending_revisions_lock_but_do_not_check",
                "test_paired_bootstrap", "test_committed_plans"}
    _drift_guard(m, expected)
    m.test_lock_is_canonical_and_edit_sensitive()
    for mutate in m._VALIDATION_MUTATIONS:
        m.test_validation_rejects(mutate)
    m.test_gate_verdicts()
    m.test_results_must_cite_this_plan_and_be_complete()
    for mutate in m._REL_GATE_MUTATIONS:
        m.test_relative_gate_validation(mutate)
    m.test_relative_gate_verdicts()
    m.test_pending_revisions_lock_but_do_not_check()
    m.test_paired_bootstrap()
    for release, ref, gated_tasks in m._COMMITTED_PLANS:
        m.test_committed_plans(release, ref, gated_tasks)
    _pass("test_prereg_suite",
          "prereg plans: all 9 sidecar tests (13+4 mutation rows, 2 "
          "committed plans, paired bootstrap) under the daily gate")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-09, v5.260): fold six more sidecars
# into the daily gate — test_grounding (T33 grounding oracles),
# test_decision (T27 typed decision primitives), test_copy_curriculum
# (T36 echo/copy oracles), test_dpo (DPO trainer oracles),
# test_decision_head (learned decision head) and test_first_k_dense
# (dense-prefix MoE layout). All six are plain zero-argument functions —
# no pytest import, no fixtures, no sockets, no CUDA — and each file
# self-manages sys.path for its agent/ sibling imports, so the wrappers
# are direct calls. Verified standalone on the managed runtime before
# folding: 7/7, 5/5, 4/4, 6/6, 4/4 and 6/6 pass (32 functions total).
# ---------------------------------------------------------------------------


def test_grounding_suite():
    """T33 grounding oracles under the daily gate: the confabulation
    replay (grounded gate rescues a wrong-arg tool call), all env
    families, determinism, escalate path untouched, unknown-task
    pass-through, finish grounding and premature-finish escalation."""
    from helioslm_v5.tests import test_grounding as m
    expected = {"test_grounding_cures_confabulation",
                "test_grounding_all_env_families",
                "test_grounding_is_deterministic",
                "test_escalate_path_untouched",
                "test_unknown_task_passes_through",
                "test_finish_grounds_to_family_semantics",
                "test_premature_finish_escalates"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_grounding_suite",
          "T33 grounding: all 7 sidecar tests under the daily gate")


def test_decision_suite():
    """T27 typed decision primitives under the daily gate: schema
    enforcement, choice-from-route, gate.ask route + noul, pi-warden
    serial default and the additive contract (T11-T19 unchanged)."""
    from helioslm_v5.tests import test_decision as m
    expected = {"test_primitives_schema_enforced",
                "test_choice_from_route",
                "test_gate_ask_route_and_noul",
                "test_pi_warden_batch_serial_default",
                "test_additive_contract_gate_unchanged"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_decision_suite",
          "T27 decision primitives: all 5 sidecar tests under the daily "
          "gate")


def test_copy_curriculum_suite():
    """T36 copy-curriculum oracles under the daily gate: echo env
    sample/verify, echo through a real ChatSession, the dataset builder
    (copy-exact replies, ord discipline, chat mixing) and episode
    determinism."""
    from helioslm_v5.tests import test_copy_curriculum as m
    expected = {"test_echo_env_verify",
                "test_echo_through_chat_session",
                "test_copy_dataset_builder",
                "test_echo_episode_deterministic"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_copy_curriculum_suite",
          "T36 copy curriculum: all 4 sidecar tests under the daily gate")


def test_dpo_suite():
    """DPO trainer oracles under the daily gate: equal-policy log-2
    loss, manual-computation match, training prefers the chosen
    completion, frozen reference, loud errors and string-input
    tokenizer path."""
    from helioslm_v5.tests import test_dpo as m
    expected = {"test_policy_equal_ref_gives_log2",
                "test_loss_matches_manual_computation",
                "test_training_prefers_chosen",
                "test_reference_is_frozen",
                "test_loud_errors",
                "test_string_inputs_use_tokenizer"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_dpo_suite",
          "DPO trainer: all 6 sidecar tests under the daily gate")


def test_decision_head_suite():
    """Learned decision head under the daily gate: single-pass
    questions, learns separable states, Brier term binds and
    batch-equals-single."""
    from helioslm_v5.tests import test_decision_head as m
    expected = {"test_questions_single_pass",
                "test_learns_separable_states",
                "test_brier_term_binds",
                "test_batch_equals_single"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_decision_head_suite",
          "decision head: all 4 sidecar tests under the daily gate")


def test_first_k_dense_suite():
    """First-k-dense MoE layout under the daily gate: default unchanged,
    layout/parameter counts, decode equals full, routing stats exclude
    dense prefix, composes with hybrid + hyper-connections, and config
    validation."""
    from helioslm_v5.tests import test_first_k_dense as m
    expected = {"test_default_unchanged",
                "test_layout_and_params",
                "test_decode_equals_full",
                "test_routing_stats_exclude_dense",
                "test_composes_with_hybrid_and_hc",
                "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_first_k_dense_suite",
          "first-k-dense MoE: all 6 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-09): fold four more exempt-backlog sidecars
# into the daily gate — the LFM2 gated short-conv pins, the benchmark
# verification-tier registry oracles, the RLCD outcome loop, and the
# agent SFT data pipeline. All four are plain functions: no pytest, no
# fixtures, no sockets, no CUDA (gated_conv / decision_data build tiny
# models or heads on CPU; decision_data's DecisionHead trains 700 epochs
# on 40 records; finetune_data uses tempfile only). Same drift-guarded
# wrapper pattern as v5.225.
# ---------------------------------------------------------------------------


def test_gated_conv_suite():
    """T129 LFM2 gated short-conv (src/attention/gated_conv.py, v5.126)
    under the daily gate. Pins: off by default and bad layer lists /
    kernel < 2 / removing every MLA layer refused; the mixer equals an
    F.conv1d reference (depthwise, causal left pad) with both gates;
    cached decode equals the full forward with a fixed-size StateTensor
    that past_seq_len skips; packed sequences restart at the document
    boundary and padding writes nothing; the lfm_conv pilot arch keeps
    MLA on every third layer and the last."""
    from helioslm_v5.tests import test_gated_conv as m
    expected = {"test_off_and_validation", "test_matches_conv1d",
                "test_cached_decode", "test_packed_and_padding",
                "test_pilot_arch"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_gated_conv_suite",
          "gated short-conv: all 5 sidecar tests (validation, conv1d "
          "reference, cached decode, packing/padding, pilot arch) under "
          "the daily gate")


def test_artifact_tiers_suite():
    """T83 benchmark verification-tier registry (eval/artifact_tiers.py,
    benchmarks/verification_tiers.json) under the daily gate. Pins:
    validator accepts well-formed and loudly names offenders (unknown
    tier / missing basis / tampered keys / tampered ladder); REAL
    coverage — every benchmarks/*.json is registered and every entry
    exists; the vacuity guard (a deleted entry and a phantom entry each
    fail loudly); tier_of is loud on unknown artifacts."""
    from helioslm_v5.tests import test_artifact_tiers as m
    expected = {"test_validator_accepts_and_rejects",
                "test_real_benchmarks_fully_covered",
                "test_coverage_vacuity_guard"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_artifact_tiers_suite",
          "artifact tiers: all 3 sidecar tests (validator, real-tree "
          "coverage, vacuity guard) under the daily gate")


def test_decision_data_suite():
    """T29 RLCD outcome loop (agent/decision_data.py, v5.32 P2) under
    the daily gate. Pins: the recording gate collects route records with
    both outcomes observed; the Brier-trained DecisionHead lowers
    confidence on the failure-bound state class (clean separation from
    the lambda=0 twin pinned at 1.0; binary confidence floor 1/K=0.5
    documented in the test); the reward adjustment skips None
    confidence. Scripted policy, CPU, ~66 tiny agent-loop runs."""
    from helioslm_v5.tests import test_decision_data as m
    expected = {"test_recording_gate_and_records",
                "test_rlcd_loop_lowers_overconfidence",
                "test_rlcd_reward_adjustment"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_decision_data_suite",
          "RLCD outcome loop: all 3 sidecar tests (records, Brier "
          "separation, reward adjustment) under the daily gate")


def test_finetune_data_suite():
    """Agent SFT data pipeline (agent/finetune_data.py) under the daily
    gate: 20 generated CalcEnv episodes each yield 2 parseable samples
    ending in finish, and build_dataset writes 21 valid lines
    (n_per_env=3 across the env set) that all parse against the default
    registry. tempfile only, no model."""
    from helioslm_v5.tests import test_finetune_data as m
    expected = {"test_finetune_data_pipeline"}
    _drift_guard(m, expected)
    m.test_finetune_data_pipeline()
    _pass("test_finetune_data_suite",
          "SFT data pipeline: 1 sidecar test (20 episodes + 21-line "
          "dataset, all responses parse) under the daily gate")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-10, v5.263): fold six more sidecars
# into the daily gate — test_calibration_board (T88 calibration
# leaderboard), test_cost_per_task (T85 cost-per-completed-task),
# test_data_quality (zh-TW data pipeline), test_chat (v5.30 chat
# session), test_agent_workflow (harness plugin) and
# test_decision_head_integration (head wired into HeliosLMv5).
# Folding surfaced two real Windows platform bugs, fixed in this
# version: (1) the pinned provenance digests were LF-computed, so a
# CRLF worktree (autocrlf / zip extract) faked "input drifted" — both
# eval modules gained sha256_text_file (LF-normalized, text artifacts
# only; the .pt checkpoint stays byte-exact) and the board --check now
# compares content with line endings normalized; (2) build_board keyed
# inputs with str(relative_to), producing backslashes on Windows —
# now .as_posix(). test_data_quality's test_prepare_data_filters
# self-skips when the optional 'tokenizers' package is absent (same
# skip as on CI without the extra).
# ---------------------------------------------------------------------------


def test_calibration_board_suite():
    """T88 calibration leaderboard under the daily gate: hand-computed
    auroc/brier oracles (ties, undefined single-class stays None), loud
    validation, null-conf rows count to accuracy only, Brier ranking
    with deterministic tie-break, and the committed board reproduces
    byte-for-byte (LF-normalized input digests, posix input keys, board
    registered as measured)."""
    from helioslm_v5.tests import test_calibration_board as m
    expected = {"test_metric_oracles", "test_loud_validation",
                "test_null_conf_rows_and_ranking",
                "test_committed_board_reproduces"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_calibration_board_suite",
          "T88 calibration board: all 4 sidecar tests (incl. committed "
          "board rebuild + --check subprocess) under the daily gate")


def test_cost_per_task_suite():
    """T85 cost-per-completed-task under the daily gate: loud record
    validation, cost-front math + zero-completion gate, score-audit
    completeness, committed artifact provenance (LF-normalized JSON
    digests, byte-exact checkpoint digest, registry tier) and CLI
    regeneration matching the committed inputs."""
    from helioslm_v5.tests import test_cost_per_task as m
    expected = {"test_completion_records_loud_validation",
                "test_cost_front_math_and_zero_completion_gate",
                "test_score_audit_complete_and_loud",
                "test_committed_artifact_provenance_and_registry",
                "test_cli_smoke_regenerates_cost_side"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_cost_per_task_suite",
          "T85 cost-per-task: all 5 sidecar tests (incl. CLI regen "
          "subprocess) under the daily gate")


def test_data_quality_suite():
    """zh-TW data-quality pipeline under the daily gate: zh variant
    handling, heuristics, classifier, doc filtering, mixture weights
    and the CLI. test_prepare_data_filters self-skips (prints SKIP,
    returns) when the optional 'tokenizers' package is absent from the
    managed runtime — the same skip path CI takes without the extra."""
    from helioslm_v5.tests import test_data_quality as m
    expected = {"test_zh_variant", "test_heuristics", "test_classifier",
                "test_filter_docs", "test_mixture", "test_cli",
                "test_prepare_data_filters"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_data_quality_suite",
          "data quality: 7 sidecar tests under the daily gate "
          "(prepare_data_filters self-skips without 'tokenizers')")


def test_chat_suite():
    """v5.30 chat session under the daily gate: dual-mode turn parse,
    marker preservation, tool/compose tasks, direct-reply bypass,
    parse/tool error recovery, transcript memory on follow-up, replay
    roundtrip and the v5.30 extension regression."""
    from helioslm_v5.tests import test_chat as m
    expected = {"test_parse_chat_turn_dual_mode",
                "test_parse_chat_turn_never_swallows_markers",
                "test_chat_session_tool_task",
                "test_chat_session_compose_task",
                "test_text_reply_bypasses_gate",
                "test_parse_error_recovery",
                "test_tool_error_recovery",
                "test_followup_uses_transcript_memory",
                "test_chat_replay_roundtrip",
                "test_v530_extension_regression"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_chat_suite",
          "v5.30 chat: all 10 sidecar tests under the daily gate")


def test_agent_workflow_suite():
    """Agent-workflow harness plugin under the daily gate: workflow runs
    and audits, long-horizon variant."""
    from helioslm_v5.tests import test_agent_workflow as m
    expected = {"test_agent_workflow_runs_and_audits",
                "test_agent_workflow_long_horizon"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_agent_workflow_suite",
          "agent workflow: both sidecar tests under the daily gate")


def test_decision_head_integration_suite():
    """Decision head wired into HeliosLMv5 under the daily gate: hidden
    states drive the head, gradients reach model parameters, routing
    signal learns through the model."""
    from helioslm_v5.tests import test_decision_head_integration as m
    expected = {"test_hidden_states_drive_head",
                "test_gradients_reach_model_parameters",
                "test_routing_signal_learns_through_model"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_decision_head_integration_suite",
          "decision-head integration: all 3 sidecar tests under the "
          "daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-10): fold four more exempt-backlog sidecars
# into the daily gate — abstention rewards, the base-gap eval, n-gram
# decontamination, and teacher-answer filtering. All four gained the
# in-file pytest shim: test_abstain / test_distill_filter need raises
# only; test_base_gap needs importorskip (torch — installed in the
# gate's runtime, so it imports and returns) and approx (scalar AND
# elementwise list compare; one call passes abs=1e-5); test_decontam
# needs raises + importorskip, and its pilot_prepare_data test
# self-skips under the gate because the optional 'tokenizers' package
# is absent from the managed runtime (the wrapper checks
# importlib.util.find_spec, mirroring pytest's importorskip on CI;
# precedent: test_package_tiers, test_zhtw_corpus). test_base_gap's
# monkeypatched case gets the _MonkeyPatch stand-in (undo in finally);
# test_distill_filter's CLI case gets a real TemporaryDirectory.
# ---------------------------------------------------------------------------


def test_abstain_suite():
    """OS3 abstention-aware rewards (src/training/abstain.py) under the
    daily gate. Pins: detection (explicit ANSWER: UNKNOWN, en/zh
    phrases, hedging with a number is an answer); payoffs (answerable
    +1/0/-penalty, unanswerable abstain +1, penalty 0 = plain accuracy,
    negative penalty refused); the break-even threshold rule;
    AbstainMathEnv builds unanswerable tasks deterministically and
    routes through MultiEnvBatch; abstain_metrics splits accuracy /
    over-caution / hallucination; GRPOTrainer keeps old rewards at
    abstain_penalty=None and uses the abstention payoffs (accepting
    None answers) when set."""
    from helioslm_v5.tests import test_abstain as m
    expected = {"test_detection", "test_payoffs",
                "test_threshold_is_the_break_even_confidence",
                "test_env_and_batch", "test_metrics",
                "test_grpo_trainer_rewards"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_abstain_suite",
          "abstention rewards: all 6 sidecar tests (detection, payoffs, "
          "threshold, env+batch, metrics, GRPO wiring) under the daily "
          "gate")


def test_base_gap_suite():
    """T132 route-B base-gap eval (eval/tw_bench.py +
    examples/base_gap_eval.py, v5.129) under the daily gate. Pins: the
    one-pass single-token fast path triggers only on exact prefixes;
    hf_score_fn fast == slow (the monkeypatched fallback) with a
    merging tokenizer, and non-merging continuations fall back;
    gap_table diffs base minus reference over shared task ids via
    paired_bootstrap; load_tasks reads <subject>_<split> dirs with
    --limit and dev-split shots; assign groups by size; the no-models
    CLI run still writes a report."""
    from helioslm_v5.tests import test_base_gap as m
    expected = {"test_single_token_path", "test_hf_score_fast_equals_slow",
                "test_gap_table", "test_load_tasks", "test_assign",
                "test_main_without_models_writes_report"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_hf_score_fast_equals_slow"}):
        getattr(m, name)()
    mp = _MonkeyPatch()
    try:
        m.test_hf_score_fast_equals_slow(mp)
    finally:
        mp.undo()
    _pass("test_base_gap_suite",
          "base-gap eval: all 6 sidecar tests (fast-path pins, fast==slow "
          "via monkeypatch stand-in, gap table, task loading, assign, "
          "report) under the daily gate")


def test_decontam_suite():
    """Plan E2 train/eval n-gram overlap (eval/decontam.py) under the
    daily gate. 5 of 6 sidecar tests run unconditionally: word splitting
    (CJK per char), planted-leak detection en/zh, short-item handling
    and loud n=0 refusal, digests stable across PYTHONHASHSEED
    processes (2 subprocesses), and report/decontaminate bookkeeping.
    test_prepare_data_decontaminates self-skips when the optional
    'tokenizers' package is absent (same as importorskip on CI)."""
    import importlib.util
    from helioslm_v5.tests import test_decontam as m
    expected = {"test_words", "test_leaks_found_and_clean_text_passes",
                "test_short_items", "test_digests_stable_across_processes",
                "test_report_and_decontaminate",
                "test_prepare_data_decontaminates"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_prepare_data_decontaminates"}):
        getattr(m, name)()
    if importlib.util.find_spec("tokenizers") is not None:
        m.test_prepare_data_decontaminates()
        ran = 6
    else:
        print("SKIP test_prepare_data_decontaminates: 'tokenizers' not "
              "installed (importorskip semantics)")
        ran = 5
    # 2026-12-31 (v5.302): report the REAL run count — the previous fixed
    # "5/6 self-skips" string became a lie once tokenizers was installed.
    _pass("test_decontam_suite",
          f"decontamination: {ran}/6 sidecar tests under the daily gate "
          "(pilot_prepare_data test self-skips without the optional "
          "'tokenizers' package, as importorskip does on CI)")


def test_distill_filter_suite():
    """D2 teacher-answer filtering (src/training/distill_filter.py,
    v5.112) under the daily gate. Pins: simplified-rate detection
    (Traditional 叒/着 excluded); every single-record drop reason
    (truncated, empty/leaked think, token caps, simplified, eval
    overlap, unparsable code) and loud max_tokens refusal; math
    self-consistency keeps the majority; near-duplicate prompts dropped
    but same-prompt samples kept; the CLI writes kept records plus the
    report (real TemporaryDirectory)."""
    from helioslm_v5.tests import test_distill_filter as m
    expected = {"test_simplified_rate", "test_single_record_reasons",
                "test_final_answer", "test_math_self_consistency",
                "test_near_duplicate_prompts", "test_cli"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_cli"}):
        getattr(m, name)()
    with tempfile.TemporaryDirectory() as t:
        m.test_cli(Path(t))
    _pass("test_distill_filter_suite",
          "distill filter: all 6 sidecar tests (rates, drop reasons, "
          "self-consistency, near-dup, CLI) under the daily gate")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-11, v5.264): fold seven more sidecars
# into the daily gate — test_chat_tuned (T21 tuned-artifact
# summary), test_csa (7; CSA ratio-1 == dense, slow-reference match,
# causality/selection, padding exclusion, no-grad through top-k, v4
# stack preset, committed A/B slice), test_dsa (T11 two-layer DSA
# oracle), test_disagg (T13 disagg module), test_disagg_pareto (3;
# T18 Pareto front, RR gate + cache-aware finding, report
# reproducible), test_envs (5; multi-env constructed truth, literal
# code env, alignment audit, batch routing, loud errors) and
# test_file_env (4; all families solved, budgets, deterministic
# sampling, replay tamper detection). All seven are plain zero-argument
# functions — no pytest import, no fixtures, no sockets, no CUDA — and
# each was verified standalone on the managed runtime before folding
# (1/1, 7/7, 1/1, 1/1, 3/3, 5/5, 4/4 = 22 functions).
# ---------------------------------------------------------------------------


def test_chat_tuned_suite():
    """T21 tuned-artifact summary under the daily gate: one plain
    function, folded as-is."""
    from helioslm_v5.tests import test_chat_tuned as m
    expected = {"test_t21_chat_tuned_summary"}
    _drift_guard(m, expected)
    m.test_t21_chat_tuned_summary()
    _pass("test_chat_tuned_suite",
          "T21 chat-tuned summary under the daily gate")


def test_csa_suite():
    """CSA (compressed sparse attention) under the daily gate: ratio-1
    equals dense, matches the slow reference, causality + selection,
    padding excluded, no gradient through top-k, v4 stack preset and
    the committed A/B slice."""
    from helioslm_v5.tests import test_csa as m
    expected = {"test_ratio1_equals_dense", "test_matches_slow_reference",
                "test_causality_and_selection", "test_padding_excluded",
                "test_gradients", "test_v4_stack_preset",
                "test_committed_ab_slice"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_csa_suite",
          "CSA: all 7 sidecar tests under the daily gate")


def test_dsa_suite():
    """T11 DSA two-layer oracle under the daily gate: one plain
    function, folded as-is."""
    from helioslm_v5.tests import test_dsa as m
    expected = {"test_t11_dsa_two_layer_oracle"}
    _drift_guard(m, expected)
    m.test_t11_dsa_two_layer_oracle()
    _pass("test_dsa_suite", "T11 DSA oracle under the daily gate")


def test_disagg_suite():
    """T13 disaggregated serving module under the daily gate: one plain
    function, folded as-is."""
    from helioslm_v5.tests import test_disagg as m
    expected = {"test_t13_disagg_module"}
    _drift_guard(m, expected)
    m.test_t13_disagg_module()
    _pass("test_disagg_suite", "T13 disagg module under the daily gate")


def test_disagg_pareto_suite():
    """T18 disagg Pareto analysis under the daily gate: front logic,
    round-robin gate + cache-aware finding, and the committed report
    reproduces."""
    from helioslm_v5.tests import test_disagg_pareto as m
    expected = {"test_t18_pareto_front_logic",
                "test_t18_rr_gate_and_cache_aware_finding",
                "test_t18_report_reproducible"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_disagg_pareto_suite",
          "T18 disagg Pareto: all 3 sidecar tests under the daily gate")


def test_envs_suite():
    """Multi-env oracles under the daily gate: constructed-truth math
    env, literal-only code env, alignment audit env, batch routing and
    loud batch errors."""
    from helioslm_v5.tests import test_envs as m
    expected = {"test_math_env_constructed_truth",
                "test_code_env_literal_only",
                "test_alignment_audit_env",
                "test_multi_env_batch_routing",
                "test_multi_env_batch_loud_errors"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_envs_suite",
          "multi-env: all 5 sidecar tests under the daily gate")


def test_file_env_suite():
    """File long-horizon env under the daily gate: all families solved,
    longer budgets than the toy env, deterministic sampling and replay
    tamper detection."""
    from helioslm_v5.tests import test_file_env as m
    expected = {"test_all_families_solved",
                "test_longer_budgets_than_toy",
                "test_sampling_deterministic",
                "test_replay_tamper_detected"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_file_env_suite",
          "file env: all 4 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-11): fold two CPT sidecars into the daily
# gate — test_cpt_chunked_ce (T145: chunked cross-entropy equals the
# full-logits loss/grads, head checks and refusals, frozen-bf16 autocast
# check, DDP unwrap, same train() loss curve; 5 functions) and
# test_cpt_plan (T130: base catalog, 6ND/MFU cost formula, validation
# refusals, committed-plan cost bands, B1 Taiwanese-first mixture, B1.0
# prereg gates, uint32 shards; 7 functions). Both files carry a pytest
# shim (raises / mark.parametrize / approx / importorskip as needed);
# the parametrized rows are iterated explicitly below — test_cpt_plan's
# lists are hoisted to module level (_VALIDATION_KW, _COMMITTED_PLANS)
# so this gate runs every row pytest would collect.


def test_cpt_chunked_ce_suite():
    """T145 ``cpt_hf.py --ce-chunk`` under the daily gate. The single
    parametrized case carries its short inline list [None, 3.0] here;
    _drift_guard still locks the function set."""
    from helioslm_v5.tests import test_cpt_chunked_ce as m
    expected = {"test_chunked_equals_full", "test_check_chunked_head",
                "test_check_chunked_head_frozen_bf16",
                "test_ddp_style_wrapper_is_unwrapped",
                "test_train_with_ce_chunk"}
    _drift_guard(m, expected)
    for softcap in [None, 3.0]:
        m.test_chunked_equals_full(softcap)
    for name in sorted(expected - {"test_chunked_equals_full"}):
        getattr(m, name)()
    _pass("test_cpt_chunked_ce_suite",
          "T145 chunked CE == full logits (softcap off/on), head checks "
          "and refusals, frozen-bf16 autocast, DDP unwrap, train() curve "
          "(5 sidecar tests under the daily gate)")


def test_cpt_plan_suite():
    """T130 CPT plan under the daily gate: parametrized rows iterate the
    hoisted module-level lists (_VALIDATION_KW 13 rows,
    _COMMITTED_PLANS 2 rows) so the gate runs every row pytest would
    collect."""
    from helioslm_v5.tests import test_cpt_plan as m
    expected = {"test_bases", "test_cost_formula", "test_validation",
                "test_committed_plans", "test_b1_mixture",
                "test_b1_prereg", "test_uint32_shards"}
    _drift_guard(m, expected)
    m.test_bases()
    m.test_cost_formula()
    for kw in m._VALIDATION_KW:
        m.test_validation(kw)
    for name, lo, hi in m._COMMITTED_PLANS:
        m.test_committed_plans(name, lo, hi)
    m.test_b1_mixture()
    m.test_b1_prereg()
    m.test_uint32_shards()
    _pass("test_cpt_plan_suite",
          "T130 CPT plan: Apache-2.0 bases, 6ND/MFU cost formula with "
          "contingency, 13 validation refusals, committed cost bands, "
          "B1 Taiwanese-first mixture with replay, B1.0 prereg gates, "
          "uint32 shards (7 sidecar tests under the daily gate)")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-14): fold five more sidecars into the
# daily gate — test_harness (agent harness: context dependency
# injection, effect replay, plugin composition, grounded loop; 4
# functions), test_benchmark (three-modes benchmark; 1 function),
# test_grpo_length (GRPO length penalty stages / overlong buffer /
# filtering; 6 functions), test_grpo_u1 (GRPO U1: token-level loss,
# no-std normalization, zero-adv group filtering, TIS, clip-higher; 7
# functions) and test_distill_agent (D4 agent-trajectory distillation
# through hsh; 5 functions). The first four use no pytest features at
# all; test_distill_agent now carries the in-file pytest shim (raises
# only) and its two JSONL reads are explicitly UTF-8 (the zh-TW rows
# crashed under the Windows cp950 default codec). tmp_path fixtures get
# real TemporaryDirectory instances; the monkeypatch parameter of
# test_run_tasks_resume_and_cli is accepted but unused, so it receives
# the _MonkeyPatch stand-in.
# ---------------------------------------------------------------------------


def test_harness_suite():
    """Agent harness (context injection, effect replay, plugin
    composition, grounded loop) under the daily gate."""
    from helioslm_v5.tests import test_harness as m
    expected = {"test_context_dependency_injection",
                "test_effect_replay_verification",
                "test_grounded_loop_through_harness",
                "test_plugins_compose"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_harness_suite",
          "agent harness: all 4 sidecar tests under the daily gate")


def test_benchmark_suite():
    """Three-modes benchmark (strict-monotone tau routing curves) under
    the daily gate."""
    from helioslm_v5.tests import test_benchmark as m
    expected = {"test_benchmark_three_modes"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_benchmark_suite",
          "three-modes benchmark: 1 sidecar test under the daily gate")


def test_grpo_length_suite():
    """GRPO length penalty (stages, overlong buffer/filter, defaults,
    validation refusals) under the daily gate."""
    from helioslm_v5.tests import test_grpo_length as m
    expected = {"test_defaults_unchanged", "test_overlong_buffer_rewards",
                "test_overlong_filter", "test_penalty_and_helper",
                "test_stages_follow_updates", "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_grpo_length_suite",
          "GRPO length penalty: all 6 sidecar tests under the daily gate")


def test_grpo_u1_suite():
    """GRPO U1 (hand-written update parity, token-level loss, no-std
    normalization, zero-adv filtering, TIS, clip-higher, validation)
    under the daily gate."""
    from helioslm_v5.tests import test_grpo_u1 as m
    expected = {"test_clip_higher", "test_defaults_match_hand_written_update",
                "test_no_std_normalization", "test_tis",
                "test_token_level_loss", "test_validation",
                "test_zero_adv_group_filtering"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_grpo_u1_suite",
          "GRPO U1: all 7 sidecar tests under the daily gate")


def test_distill_agent_suite():
    """D4 agent-trajectory distillation under the daily gate. The file
    carries the in-file pytest shim (raises only); tmp_path fixtures get
    real TemporaryDirectory instances; the monkeypatch parameter of
    test_run_tasks_resume_and_cli is accepted-but-unused and receives
    the _MonkeyPatch stand-in."""
    from helioslm_v5.tests import test_distill_agent as m
    needs_tmp = {"test_bash_tool_never_runs_stale_bytecode",
                 "test_tasks_and_checks"}
    plain = {"test_failures_not_verified",
             "test_run_task_and_student_replay"}
    _drift_guard(m, needs_tmp | plain | {"test_run_tasks_resume_and_cli"})
    for name in sorted(plain):
        getattr(m, name)()
    for name in sorted(needs_tmp):
        with tempfile.TemporaryDirectory() as t:
            getattr(m, name)(Path(t))
    with tempfile.TemporaryDirectory() as t:
        mp = _MonkeyPatch()
        try:
            m.test_run_tasks_resume_and_cli(Path(t), mp)
        finally:
            mp.undo()
    _pass("test_distill_agent_suite",
          "D4 agent-trajectory distillation: all 5 sidecar tests under "
          "the daily gate (raises shim; UTF-8 JSONL reads)")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-17): fold five more sidecars into the
# daily gate, all agentic-eval themed — test_agent (v5.23 agent layer:
# tool-call schema/parser roundtrip and boundaries, tool equivalence,
# bitwise replay, env oracles, termination, routing monotonicity, gate
# bounds, parse-error recovery; 9 functions), test_swe_bench (SWE task
# gates: reference artifact pins, grading guards, episode rows; 4
# functions), test_swe_agent_rl (SWE agent RL: action masks, env
# semantics, memo-key soundness, rollout structure, scripted policies,
# SFT warm start, training artifact; 7 functions), test_tool_recovery
# (tool-call repair: strict input unchanged, 7 repairable classes, 6
# not-repaired classes, 3000-case fuzz; 4 functions) and
# test_harness_deep (deep harness wiring: state across plugins, full
# preset, effect log audit, multi-step pipeline; 4 functions). All five
# are plain zero-argument functions: no pytest, no fixtures, no
# sockets, no CUDA (28 sidecar functions total). test_term_bench was
# triaged and left EXEMPT: it binds 127.0.0.1 through
# ThreadingHTTPServer, the same exemption class as
# test_openai_stream_smoke.
# ---------------------------------------------------------------------------


def test_agent_suite():
    """v5.23 agent layer (schema/parser, tools, replay, envs, routing)
    under the daily gate."""
    from helioslm_v5.tests import test_agent as m
    expected = {"test_t1_render_parse_roundtrip", "test_t2_parse_boundaries",
                "test_t3_tool_equivalence", "test_t4_termination",
                "test_t5_bitwise_replay", "test_t6_routing_monotonicity",
                "test_t7_gate_value_bounds", "test_t8_parse_error_recovery",
                "test_t9_envs_oracle_correct"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_agent_suite",
          "v5.23 agent layer: all 9 sidecar tests under the daily gate")


def test_swe_bench_suite():
    """SWE task gates (reference artifact pins, grading guards, episode
    rows) under the daily gate."""
    from helioslm_v5.tests import test_swe_bench as m
    expected = {"test_episode_row", "test_grading_guards",
                "test_reference_artifact_has_swe_gates",
                "test_reference_gates_every_task"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_swe_bench_suite",
          "SWE bench: all 4 sidecar tests under the daily gate")


def test_swe_agent_rl_suite():
    """SWE agent RL (action masks, env semantics, memo keys, rollouts,
    scripted policies, SFT warm start, training artifact) under the
    daily gate."""
    from helioslm_v5.tests import test_swe_agent_rl as m
    expected = {"test_action_mask", "test_env_semantics",
                "test_memo_key_is_sound", "test_rollout_structure",
                "test_sft_warm_start_pieces", "test_scripted_policies",
                "test_training_artifact"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_swe_agent_rl_suite",
          "SWE agent RL: all 7 sidecar tests under the daily gate")


def test_tool_recovery_suite():
    """Tool-call repair (strict input unchanged, repairable /
    not-repaired classes, 3000-case fuzz) under the daily gate."""
    from helioslm_v5.tests import test_tool_recovery as m
    expected = {"test_not_repaired_classes", "test_random_fuzz_never_crashes",
                "test_repairable_classes", "test_strict_input_unchanged"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_tool_recovery_suite",
          "tool-call recovery: all 4 sidecar tests under the daily gate")


def test_harness_deep_suite():
    """Deep harness wiring (state across plugins, full preset, effect
    log audit view, multi-step pipeline) under the daily gate."""
    from helioslm_v5.tests import test_harness_deep as m
    expected = {"test_context_lookup_and_failed_plugin_contract",
                "test_effect_log_as_audit_viewer",
                "test_full_preset_wires_everything",
                "test_multi_step_pipeline_with_state",
                "test_state_persists_across_plugins"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_harness_deep_suite",
          "deep harness wiring: all 5 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-17): fold two more sidecars into the daily
# gate — test_chunked_ce (T140: fused chunked output head + CE equals
# full-logits loss/grads across mask/softcap/chunk shapes, bf16 hidden,
# return_logits=False, model gradient parity, pretrain ce_chunk loss
# curve, ce_chunk validation; 6 functions) and test_cpt_pilot (T134:
# source parsing and licence families, plan/skip/blocked, write_source
# uint32 + zh variants, MixedSource determinism and validation, the
# cpt_hf train loop with WSD decay switch / max_hours / freeze,
# fit_warmup, dry_run_report, gap table, cap_weights; 10 functions).
# Both files carry an in-file pytest shim; test_chunked_ce's
# parametrized rows are hoisted to module level (_MASKED/_CAPS/_CHUNKS/
# _ARCHS) so this gate runs every row pytest would collect.


def test_chunked_ce_suite():
    """T140 fused chunked LM loss under the daily gate. The stacked
    parametrize on test_matches_full_logits (masked 2 × cap 2 × chunk 4
    = 16 rows) and the arch lists iterate the hoisted module-level
    lists."""
    from helioslm_v5.tests import test_chunked_ce as m
    expected = {"test_matches_full_logits", "test_bf16_hidden",
                "test_forward_without_logits",
                "test_pretrain_same_as_full_logits",
                "test_model_gradients_match", "test_ce_chunk_validated"}
    _drift_guard(m, expected)
    for masked in m._MASKED:
        for cap in m._CAPS:
            for chunk in m._CHUNKS:
                m.test_matches_full_logits(masked, cap, chunk)
    m.test_bf16_hidden()
    m.test_forward_without_logits()
    for arch in m._ARCHS:
        m.test_pretrain_same_as_full_logits(arch)
        m.test_model_gradients_match(arch)
    m.test_ce_chunk_validated()
    _pass("test_chunked_ce_suite",
          "T140 chunked CE: 16 masked/cap/chunk rows == full logits, "
          "bf16 hidden, no-logits forward, dense+MoE gradient parity and "
          "pretrain loss curve, ce_chunk validation (6 sidecar tests "
          "under the daily gate)")


def test_cpt_pilot_suite():
    """T134 route-B pilot under the daily gate: all ten functions are
    zero-argument (the skipif torch marker is a no-op — torch is always
    present in the gate's runtime)."""
    from helioslm_v5.tests import test_cpt_pilot as m
    expected = {"test_parse_and_licence", "test_plan",
                "test_plan_no_access", "test_write_source",
                "test_mixed_source", "test_train_loop",
                "test_short_run_still_decays", "test_dry_run_report",
                "test_gap_from_checkpoint", "test_cap_weights"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_cpt_pilot_suite",
          "T134 CPT pilot: source parse/licence, plan + blocked, "
          "write_source, MixedSource, train loop with decay switch and "
          "freeze, fit_warmup, dry-run report, gap table, cap_weights "
          "(10 sidecar tests under the daily gate)")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-21, v5.273): fold five more
# exempt-backlog sidecars into the daily gate — the T12 attention-residual
# mixer oracles, the long-context needle probes, the T39 grounded-replay
# audit oracles, the T35 RLCD confidence-head oracles and the v5.42
# mini-benchmark harness oracles. All five are plain zero-argument
# functions: no pytest import, no fixtures, no sockets, no CUDA, no
# subprocess; each was verified standalone on the managed runtime before
# folding (combined wall time ~1.2 s, so the gate's budget is untouched).
# test_option_matrix was triaged and stays EXEMPT for now: its pairwise
# matrix runs 465 combos in ~157 s on this machine, which would
# materially grow the mandated gate — it needs a slimmed smoke subset
# before folding.
# ---------------------------------------------------------------------------


def test_attn_res_suite():
    """T12 attention-residual mixer oracles under the daily gate. One
    plain function: toy-stack determinism and migration gates."""
    from helioslm_v5.tests import test_attn_res as m
    expected = {"test_t12_attnres_oracles"}
    _drift_guard(m, expected)
    m.test_t12_attnres_oracles()
    _pass("test_attn_res_suite",
          "T12 attn-res mixer: 1 sidecar test under the daily gate")


def test_longctx_suite():
    """Long-context needle probes under the daily gate. One plain
    function: depth-0.1 hit / depth-0.9 miss against a scripted model_fn
    and the seeded corpus determinism pin."""
    from helioslm_v5.tests import test_longctx as m
    expected = {"test_longctx_probes"}
    _drift_guard(m, expected)
    m.test_longctx_probes()
    _pass("test_longctx_suite",
          "longctx needle probes: 1 sidecar test under the daily gate")


def test_grounded_replay_suite():
    """T39 grounding-aware replay oracles under the daily gate. Pins:
    the recorded grounded trajectory re-verifies end to end on a fresh
    GroundingGate, and tampered observations are caught."""
    from helioslm_v5.tests import test_grounded_replay as m
    expected = {"test_grounded_replay_catches_tamper",
                "test_grounded_replay_roundtrip"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_grounded_replay_suite",
          "T39 grounded replay: both sidecar tests under the daily gate")


def test_rlcd_head_suite():
    """T35 RLCD confidence-head oracles under the daily gate. Pins: the
    head recovers the right/wrong separation from outcomes alone while
    the model's own confidence claim stays pinned at ~0.9999, and the
    RLCD reward adjustment penalizes confident-wrong."""
    from helioslm_v5.tests import test_rlcd_head as m
    expected = {"test_model_conf_carries_no_signal_but_head_recovers",
                "test_rlcd_penalizes_confident_wrong"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_rlcd_head_suite",
          "T35 RLCD head: both sidecar tests under the daily gate")


def test_mini_bench_suite():
    """v5.42 mini-benchmark harness oracles (Phase 3.3) under the daily
    gate. Pins: accuracy is measured not assumed (a wrong-answer layout
    scores 0.0), the task-file schema with loud errors on 5 bad cases,
    and a perfect stub scores 10/10 with an exact per-benchmark split."""
    from helioslm_v5.tests import test_mini_bench as m
    expected = {"test_accuracy_is_measured_not_assumed",
                "test_load_tasks_schema_and_loud_errors",
                "test_perfect_stub_scores_all_benchmarks"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mini_bench_suite",
          "v5.42 mini-bench: all 3 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-21): fold three more sidecars into the
# daily gate — test_csa_learned_16x (T117: ratio-4 -> 16x transfer_state
# restart, committed 16x weights and zero-shot row re-evaluate, ordering
# v5.60 < zero-shot < fine-tuned <= oracle ceiling, tier registered;
# 2 functions), test_csa_learned_r3 (T95: round-3 4x weights re-evaluate
# and beat v5.60, squared-ReLU option is bitwise mean pooling at zero
# init and refuses unknown activations, tier registered; 2 functions)
# and test_distill_sft (D3: transcript format / think-block / mix share,
# encode mask boundary, pack + split by prompt, SFTShard, masked-CE
# evaluation + init_from + bitwise resume, CLI prepare/train;
# 7 functions). test_csa_learned_16x / test_csa_learned_r3 are plain
# zero-argument files (no pytest at all); test_distill_sft gained the
# in-file pytest shim (raises / importorskip / scalar approx) — its
# tmp_path tests get real TemporaryDirectories and its
# tokenizers-dependent CLI test self-skips under the gate because the
# optional 'tokenizers' package is absent from the managed runtime (the
# wrapper checks importlib.util.find_spec, mirroring pytest's
# importorskip on CI; precedent: test_decontam, test_package_tiers).


def test_csa_learned_16x_suite():
    """T117 16x CSA compressor by curriculum under the daily gate: both
    sidecar tests as-is."""
    from helioslm_v5.tests import test_csa_learned_16x as m
    expected = {"test_transfer_state", "test_16x_slice_and_ordering"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_csa_learned_16x_suite",
          "T117 16x CSA: both sidecar tests under the daily gate")


def test_csa_learned_r3_suite():
    """T95 learned compressor round 3 under the daily gate: both sidecar
    tests as-is."""
    from helioslm_v5.tests import test_csa_learned_r3 as m
    expected = {"test_round3_slice_reevaluates_and_beats_v560",
                "test_relu2_option"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_csa_learned_r3_suite",
          "T95 round-3 compressor: both sidecar tests under the daily "
          "gate")


def test_distill_sft_suite():
    """D3 student SFT on teacher answers under the daily gate. 6 of 7
    sidecar tests run unconditionally; test_cli_prepare_and_train
    self-skips when the optional 'tokenizers' package is absent (same
    skip as pytest's importorskip on CI). The tmp_path tests get real
    TemporaryDirectories."""
    import gc  # same WinError 32 cycle fix as test_jax_pretrain_suite
    import importlib.util
    from helioslm_v5.tests import test_distill_sft as m
    expected = {"test_format_and_keep_thinking", "test_mode_switch",
                "test_encode_mask_boundary", "test_pack_and_split",
                "test_sft_shard", "test_pretrain_masked_init_and_resume",
                "test_cli_prepare_and_train"}
    _drift_guard(m, expected)
    for name in sorted(expected - {"test_sft_shard",
                                   "test_pretrain_masked_init_and_resume",
                                   "test_cli_prepare_and_train"}):
        getattr(m, name)()
    for name in ("test_sft_shard", "test_pretrain_masked_init_and_resume"):
        with tempfile.TemporaryDirectory() as t:
            getattr(m, name)(Path(t))
            # Windows: SFTShard keeps np.memmap handles on the shard
            # bins, and a reference cycle (traceback through the shim's
            # raises generator) delays their release past
            # TemporaryDirectory cleanup (WinError 32). gc.collect()
            # before __exit__ drops the cycle — same fix as
            # test_jax_pretrain_suite (v5.269).
            gc.collect()
    has_tokenizers = importlib.util.find_spec("tokenizers") is not None
    if has_tokenizers:
        with tempfile.TemporaryDirectory() as t:
            m.test_cli_prepare_and_train(Path(t))
            gc.collect()
    else:
        print("SKIP test_cli_prepare_and_train: 'tokenizers' not "
              "installed (importorskip semantics)")
    executed = 7 if has_tokenizers else 6
    _pass("test_distill_sft_suite",
          f"D3 student SFT: {executed}/7 sidecar tests under the daily gate "
          "(CLI prepare/train self-skips without the optional "
          "'tokenizers' package, as importorskip does on CI)")


# ---------------------------------------------------------------------------
# daily-maintenance round (2026-11-22): fold three more zero-flag
# sidecars into the daily gate — test_moe_config_table (OS6: vendor
# reference rows within 4% of stated totals, closed-form expert counts,
# candidate search near 30B-A3B; 3 functions, ~0.0 s), test_api_distill
# (T121: top-k alignment oracles, sparse_kd_loss value+gradient,
# verified-sample collection, simulated top-k API on a real model,
# committed 3-seed probe artifact; 5 functions, ~4.9 s) and
# test_clamped_swiglu (T106: gpt-oss clamped-SwiGLU — defaults
# unchanged, independent swiglu re-implementation oracle, activation
# bound [-42, 56], huge-limit SiLU limit, cached-decode equality,
# validation loud errors; 6 functions, ~0.7 s). All three are plain
# zero-argument functions — no pytest import, no fixtures, no sockets,
# no CUDA, no subprocess — verified standalone on the 2026-11-22 tree
# before wrapping (combined ~5.6 s, gate budget untouched).
# test_calibrated_prefetcher was triaged the same day and stays EXEMPT:
# it passes but needs ~47 s (real training loops in the stable/chaos
# arms) — see the banner near FOLDED_SIDECARS.


def test_moe_config_table_suite():
    """OS6 MoE configuration table under the daily gate: all 3 sidecar
    tests as-is (reference-row vendor totals, closed form, candidates)."""
    from helioslm_v5.tests import test_moe_config_table as m
    expected = {"test_reference_rows_match_vendor_totals",
                "test_closed_form",
                "test_candidates_near_30b_a3b"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_moe_config_table_suite",
          "OS6 MoE config table: all 3 sidecar tests under the daily gate")


def test_api_distill_suite():
    """T121 distillation from an API teacher under the daily gate: all
    5 sidecar tests as-is (alignment oracles, sparse KD loss, sequence
    collection, simulated top-k API, committed probe artifact)."""
    from helioslm_v5.tests import test_api_distill as m
    expected = {"test_alignment_oracles", "test_sparse_kd_loss",
                "test_collect_sequences", "test_topk_api_on_model",
                "test_probe_artifact"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_api_distill_suite",
          "T121 API distillation: all 5 sidecar tests under the daily gate")


def test_clamped_swiglu_suite():
    """T106 gpt-oss clamped SwiGLU under the daily gate: all 6 sidecar
    tests as-is (defaults, gpt-oss oracle, activation bound, SiLU limit,
    model wiring, validation)."""
    from helioslm_v5.tests import test_clamped_swiglu as m
    expected = {"test_defaults_unchanged", "test_matches_gpt_oss_reference",
                "test_activation_bound", "test_huge_limit_is_silu",
                "test_model_with_gpt_oss_experts", "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_clamped_swiglu_suite",
          "T106 clamped SwiGLU: all 6 sidecar tests under the daily gate")


# ---------------------------------------------------------------------------
# limitations round (2026-11-22): fold two heavyweight sidecars into the
# daily gate as DOCUMENTED SMOKE SUBSETS (the daily report's "slimmed
# smoke subset" candidates). test_option_matrix (T110): the full 465-
# combo pairwise matrix costs ~150 s of model builds, so the gate runs
# test_every_rule_is_reachable FIRST (its standalone path re-scans every
# pair at config level — full rule coverage, no model builds), then
# _run_matrix over all 30 singles + the sidecar's curated SMOKE_PAIRS
# (the complete 11-pair rejection set measured 2026-11-22, plus 21
# accepted cross-section builds incl. the fp8 tolerance branch), then
# the AST config-access scan; the full matrix still runs under pytest.
# test_calibrated_prefetcher (T40): record_outcome trains 800 epochs,
# so the two training tests take an optional states= parameter (default
# = upstream oracle) and the gate passes states=20 — thresholds
# unchanged, measured margins in the sidecar comments.


def test_option_matrix_suite():
    """T110 option compatibility matrix under the daily gate — smoke
    subset (see the round note above and SMOKE_PAIRS in the sidecar)."""
    from helioslm_v5.tests import test_option_matrix as m
    expected = {"test_pairwise_matrix", "test_every_rule_is_reachable",
                "test_core_modules_read_config_directly"}
    _drift_guard(m, expected)
    assert m._HITS is None  # standalone path: config-level full scan
    m.test_every_rule_is_reachable()
    combos = [(n,) for n in sorted(m.FEATURES)] + \
        [tuple(p) for p in m.SMOKE_PAIRS]
    m._run_matrix(combos)
    m.test_core_modules_read_config_directly()
    _pass("test_option_matrix_suite",
          f"T110 option matrix smoke: {len(m.OPTION_RULES)} rules "
          f"reachable (config-level full scan), {len(combos)} combos "
          f"(30 singles + 11 rejection + 21 cross-section) decode==full, "
          f"{len(m._CORE)} core modules read config directly")


def test_calibrated_prefetcher_suite():
    """T40 CalibratedPrefetcher (Colibri x RLCD) under the daily gate —
    the two training tests at states=20 smoke sizes (upstream defaults
    unchanged for pytest)."""
    from helioslm_v5.tests import test_calibrated_prefetcher as m
    expected = {"test_interface_matches_colibri",
                "test_uncertainty_widens_prefetch",
                "test_outcome_training_lowers_miss_confidence"}
    _drift_guard(m, expected)
    m.test_interface_matches_colibri()
    m.test_uncertainty_widens_prefetch(states=20)
    m.test_outcome_training_lowers_miss_confidence(states=20)
    _pass("test_calibrated_prefetcher_suite",
          "T40 calibrated prefetcher: all 3 sidecar tests under the "
          "daily gate (training tests at states=20 smoke sizes)")


# ---------------------------------------------------------------------------
# limitations round (2026-11-26): fold two more exempt-backlog sidecars
# named by the 2026-11-22 daily report's triage candidates.
# test_kda_k3_style (T137) is a full fold, not a smoke subset: all 12
# parametrized cases run in ~0.8 s warm (measured 2026-11-26 on this
# tree), so no slimming was needed. The file gained the in-file pytest
# shim (raises / mark.parametrize — exactly the features it uses) and
# its three parametrized lists moved to module level (REFERENCE_CHUNKS /
# LAYOUTS / DECAY_CHUNK_SUBS) so the wrapper iterates exactly what pytest
# runs. test_v5_stage_b (T17) imports no pytest and needs no fixtures;
# its checkpoint is a local, never-committed artifact, so the gate pins
# the loud-SKIP contract explicitly (and the full eval's own asserts
# decide the day a checkpoint appears).
# ---------------------------------------------------------------------------


def test_kda_k3_style_suite():
    """T137 KDA layer in llama.cpp's kimi-k3 graph style under the daily
    gate: all 7 sidecar tests with their full parametrized lists —
    config validation, equality with the independent llama.cpp-graph
    reference at chunk 0/8, chunked == per-token loop (outputs, cache,
    input and parameter gradients) over plain/mask/packed layouts,
    chunked prefill then per-token decode == one-shot forward, fp64
    decay-first chunked_delta_rule == sequential over 3 chunk/sub pairs,
    the ~0.982 initial decay, and model-level chunk parity."""
    from helioslm_v5.tests import test_kda_k3_style as m
    expected = {"test_config", "test_matches_llamacpp_reference",
                "test_chunked_matches_loop", "test_prefill_then_decode",
                "test_decay_first_chunk_fp64", "test_initial_decay",
                "test_model_level"}
    _drift_guard(m, expected)
    m.test_config()
    for chunk in m.REFERENCE_CHUNKS:
        m.test_matches_llamacpp_reference(chunk)
    for layout in m.LAYOUTS:
        m.test_chunked_matches_loop(layout)
    m.test_prefill_then_decode()
    for chunk, sub in m.DECAY_CHUNK_SUBS:
        m.test_decay_first_chunk_fp64(chunk, sub)
    m.test_initial_decay()
    m.test_model_level()
    _pass("test_kda_k3_style_suite",
          "T137 KDA kimi-k3 style: all 7 sidecar tests (12 parametrized "
          "cases) under the daily gate")


def test_v5_stage_b_suite():
    """T17 Stage-B tool-tuned checkpoint end-to-end verification under
    the daily gate. checkpoints/tool_tuned_v5.27.pt is a local artifact
    (built by examples/train_tool_tuned.py, never committed), so both
    arms are pinned explicitly: checkpoint absent -> the test must print
    its loud SKIP line and return before touching the model; checkpoint
    present -> the full dense (+ optional sparse) agent-loop eval runs
    and its own floor asserts decide. Either way the import resolution
    of the whole v5.23 agent chain (envs / gate / loop / tools /
    trajectory / model) is re-pinned daily — the measurable value of
    this fold while the checkpoint is absent; a typo'd module path
    would previously have passed the gate unnoticed."""
    import contextlib
    import io
    from helioslm_v5.tests import test_v5_stage_b as m
    expected = {"test_t17_tool_tuned_checkpoint_end_to_end"}
    _drift_guard(m, expected)
    ckpt = Path(m.__file__).resolve().parent.parent.parent / \
        "checkpoints" / "tool_tuned_v5.27.pt"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.test_t17_tool_tuned_checkpoint_end_to_end()
    out = buf.getvalue()
    if ckpt.exists():
        assert "PASS test_t17_tool_tuned_checkpoint_end_to_end" in out, \
            "checkpoint present but the T17 eval did not reach its PASS line"
        arm = "full eval ran (checkpoint present)"
    else:
        assert "SKIP test_t17" in out, \
            "checkpoint absent but the loud SKIP line was not printed"
        arm = "checkpoint absent: loud-SKIP contract pinned"
    _pass("test_v5_stage_b_suite", f"T17 stage-B checkpoint eval: {arm}")


# 2026-11-27 daily-maintenance round: four more zero-flag sidecars folded
# into the daily gate. All take no pytest fixtures (plain functions, no
# tmp_path/monkeypatch/capsys), so each wrapper is a straight
# drift-guard + call-through. Wall-clock on this machine (2026-11-27,
# CPU): calibrated_router ~18s (the pi-warden forward is the heavy
# one), csa_learned ~4s, csa_learned_h64 ~2s, kv_compress ~0.1s —
# ~24s combined.


def test_calibrated_router_suite():
    """T30 calibrated inference router under the daily gate: all four
    sidecar tests as-is."""
    from helioslm_v5.tests import test_calibrated_router as m
    expected = {"test_head_serves_gate_decisions",
                "test_pi_warden_one_forward",
                "test_escalate_and_unregistered_loud",
                "test_continuous_uncertainty_readout"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_calibrated_router_suite",
          "T30 calibrated router: all 4 sidecar tests under the daily "
          "gate")


def test_csa_learned_suite():
    """T93 learned CSA compressor under the daily gate: all five
    sidecar tests as-is."""
    from helioslm_v5.tests import test_csa_learned as m
    expected = {"test_fresh_learned_is_mean",
                "test_pool_weights_are_masked_softmax",
                "test_entries_and_causality",
                "test_gradients_and_validation",
                "test_committed_artifact_slice"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_csa_learned_suite",
          "T93 learned CSA: all 5 sidecar tests under the daily gate")


def test_csa_learned_h64_suite():
    """T94 hidden-64 learned CSA variant under the daily gate: all
    three sidecar tests as-is."""
    from helioslm_v5.tests import test_csa_learned_h64 as m
    expected = {"test_committed_slice_reevaluates",
                "test_oracle_ceiling_recomputes",
                "test_check_needs_artifact_sizes"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_csa_learned_h64_suite",
          "T94 h64 CSA: all 3 sidecar tests under the daily gate")


def test_kv_compress_suite():
    """T23 KV-cache compressor under the daily gate: all four sidecar
    tests as-is."""
    from helioslm_v5.tests import test_kv_compress as m
    expected = {"test_shapes_and_grads",
                "test_causality_within_and_across_chunks",
                "test_compression_slot_counts",
                "test_topk_selection_size"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_kv_compress_suite",
          "T23 KV compress: all 4 sidecar tests under the daily gate")


# 2026-11-27 limitations round: two more zero-flag sidecars folded into
# the daily gate. Both are plain functions — no pytest import, no
# fixtures, no sockets, no subprocess. Measured warm on CPU
# (2026-11-27): test_v5_stage_a ~3.2 s (the T15a real-model build
# dominates), test_task_grammar ~0.0 s. test_task_grammar inserts
# helioslm_v5/agent on sys.path itself (same self-contained pattern as
# test_review_fixes); the bare `envs`/`task_grammar` module names do not
# collide with anything else in the gate.


def test_v5_stage_a_suite():
    """T15 stage-A real-model integration oracles under the daily gate:
    T15a zero-init attn_res_gate is bitwise identical to
    use_attention_residuals=False on the real model; T15b DSA
    sparse_top_k decode oracle (k >= kv_len bit-identical to dense;
    k < kv_len greedy-answer parity with the flip count reported, not
    asserted); T15c the v5.23 agent loop driven by the committed
    checkpoints/toy_v5.13.pt, where PARSE_ERROR recovery is the
    expected path (the toy checkpoint is not tool-trained) and only
    escaping exceptions fail."""
    from helioslm_v5.tests import test_v5_stage_a as m
    expected = {"test_t15a_attnres_zero_gate_bitwise",
                "test_t15b_sparse_topk_decode_oracle",
                "test_t15c_agent_loop_real_checkpoint_smoke"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v5_stage_a_suite",
          "T15 stage-A: all 3 sidecar tests (attn-res bitwise gate, "
          "sparse_top_k decode oracle, toy-checkpoint agent-loop smoke) "
          "under the daily gate")


def test_task_grammar_suite():
    """T34 task grammar oracles under the daily gate: render/parse
    roundtrip identity for all 9 specs, cross-kind contamination
    refusals, agreement with the live env generators (the real
    consumers), and the echo kind."""
    from helioslm_v5.tests import test_task_grammar as m
    expected = {"test_roundtrip_identity", "test_no_cross_contamination",
                "test_agrees_with_env_generators", "test_echo_kind"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_task_grammar_suite",
          "T34 task grammar: all 4 sidecar tests under the daily gate")


# 2026-11-28 daily-maintenance round: four harness-plugin smoke
# sidecars folded into the daily gate. All are plain zero-fixture
# functions, so each wrapper is a straight drift-guard + call-through.
# Wall-clock on this machine (2026-11-28, CPU): v115_benchmark ~3.2 s
# (the benchmark pair scores three retrievers), the other three are
# sub-0.1 s — ~3.2 s combined.


def test_v112_niche_suite():
    """T54 niche harness plugins (MCP wizard / tmux / everything-search)
    under the daily gate: all three sidecar tests as-is. The tmux test
    self-skips loudly when tmux is not installed."""
    from helioslm_v5.tests import test_v112_niche as m
    expected = {"test_everything_search", "test_mcp_stub",
                "test_tmux_or_skip"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v112_niche_suite",
          "T54 niche plugins: all 3 sidecar tests under the daily gate")


def test_v114_blender_omi_suite():
    """T56 blender/omi harness plugins under the daily gate: all three
    sidecar tests as-is."""
    from helioslm_v5.tests import test_v114_blender_omi as m
    expected = {"test_blender_gen_script", "test_blender_run_or_missing",
                "test_omi_stub"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v114_blender_omi_suite",
          "T56 blender/omi plugins: all 3 sidecar tests under the daily "
          "gate")


def test_v115_benchmark_suite():
    """T57 benchmark + report harness plugins under the daily gate: both
    sidecar tests as-is."""
    from helioslm_v5.tests import test_v115_benchmark as m
    expected = {"test_benchmark_summary", "test_report_gen"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v115_benchmark_suite",
          "T57 benchmark plugins: both sidecar tests under the daily "
          "gate")


def test_v119_voice_ui_drive_suite():
    """T61 voice dialog / terminal UI / auto-drive harness plugins under
    the daily gate: all three sidecar tests as-is."""
    from helioslm_v5.tests import test_v119_voice_ui_drive as m
    expected = {"test_autodrive_sim", "test_terminal_ui",
                "test_voice_dialog_turn"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v119_voice_ui_drive_suite",
          "T61 voice/UI/drive plugins: all 3 sidecar tests under the "
          "daily gate")


# 2026-11-28 limitations round: two more harness-plugin smoke sidecars
# folded into the daily gate, same zero-fixture shape as the T54–T61
# round above (combined ~0.06 s warm on this machine). Honest note:
# test_v16_code's sandbox test asserts only that the result dict HAS a
# "file_env_ok" key — with the scripted confab model the value is
# deterministically False on every host (the confab answers calc/finish
# instead of doing file work). The fold keeps the upstream oracle as-is;
# strengthening that assertion is a separate, explicitly out-of-scope
# change.


def test_v16_code_suite():
    """T48 code-execution sandbox harness plugin under the daily gate:
    both sidecar tests as-is (plugin registration; the confab-driven
    file-env run — see the note above about its weak upstream
    assertion)."""
    from helioslm_v5.tests import test_v16_code as m
    expected = {"test_code_execution_sandbox", "test_code_plugin_registers"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v16_code_suite",
          "T48 code sandbox plugin: both sidecar tests under the daily "
          "gate")


def test_v117_swarm_suite():
    """T59 multi-agent swarm (leader-worker + blackboard) harness
    plugin under the daily gate: both sidecar tests as-is."""
    from helioslm_v5.tests import test_v117_swarm as m
    expected = {"test_swarm_spawn_and_delegate", "test_swarm_blackboard"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v117_swarm_suite",
          "T59 swarm plugin: both sidecar tests under the daily gate")


# 2026-11-29 daily-maintenance round: four more harness-plugin sidecars
# folded into the daily gate. All are plain zero-fixture functions, so
# each wrapper is a straight drift-guard + call-through. Wall-clock on
# this machine (2026-11-29, CPU, cold): v19_common ~9.0 s (the local
# search index build dominates), v118_robot_slam_vision ~3.1 s, the
# other two sub-0.1 s — ~12.2 s combined.


def test_v19_common_suite():
    """T51 common harness plugins batch 1 (local search / sqlite /
    template scaffold / web-search stub) under the daily gate: all four
    sidecar tests as-is."""
    from helioslm_v5.tests import test_v19_common as m
    expected = {"test_search_local", "test_sqlite_roundtrip",
                "test_template_scaffold", "test_web_search_stub"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v19_common_suite",
          "T51 common plugins: all 4 sidecar tests under the daily gate")


def test_v113_media_suite():
    """T55 video/audio harness plugins under the daily gate: all four
    sidecar tests as-is. The STT/TTS/video arms pass loudly on the
    not-installed error path when the optional backends are absent."""
    from helioslm_v5.tests import test_v113_media as m
    expected = {"test_audio_stt_or_error", "test_audio_tts_local_or_error",
                "test_nanovideo_or_ffmpeg_missing", "test_video_stub"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v113_media_suite",
          "T55 media plugins: all 4 sidecar tests under the daily gate")


def test_v118_robot_slam_vision_suite():
    """T60 multi-robot / SLAM / vision harness plugins under the daily
    gate: all three sidecar tests as-is."""
    from helioslm_v5.tests import test_v118_robot_slam_vision as m
    expected = {"test_multi_robot_allocation", "test_slam_scan_and_integrate",
                "test_vision_or_error"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v118_robot_slam_vision_suite",
          "T60 robot/SLAM/vision plugins: all 3 sidecar tests under the "
          "daily gate")


def test_v121_science_suite():
    """T63 protein/chem/RL/hardware harness plugins under the daily
    gate: all four sidecar tests as-is."""
    from helioslm_v5.tests import test_v121_science as m
    expected = {"test_chem_ops", "test_hardware_stubs",
                "test_protein_ops", "test_rl_reward"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v121_science_suite",
          "T63 science plugins: all 4 sidecar tests under the daily gate")


# 2026-11-30 daily-maintenance round: four more harness-plugin sidecars
# folded into the daily gate. All are plain zero-fixture functions, so
# each wrapper is a straight drift-guard + call-through. Wall-clock on
# this machine (2026-11-30, CPU, cold): v111_office ~4.0 s (writes real
# xlsx/docx/pptx files), v120_dna ~2.9 s, the other two sub-0.1 s —
# ~7 s combined.


def test_v15_math_suite():
    """T47 math augmentation (symbolic verify + CoT scaffold) under the
    daily gate: all three sidecar tests as-is."""
    from helioslm_v5.tests import test_v15_math as m
    expected = {"test_math_verify_numeric",
                "test_math_workflow_no_scaffold",
                "test_math_workflow_with_scaffold"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v15_math_suite",
          "T47 math plugins: all 3 sidecar tests under the daily gate")


def test_v111_office_suite():
    """T53 office harness plugins (excel / docx / pptx / youtube) under
    the daily gate: all four sidecar tests as-is."""
    from helioslm_v5.tests import test_v111_office as m
    expected = {"test_docx_roundtrip", "test_excel_roundtrip",
                "test_pptx_write", "test_youtube_stub"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v111_office_suite",
          "T53 office plugins: all 4 sidecar tests under the daily gate")


def test_v120_dna_suite():
    """T62 DNA sequence analysis plugin under the daily gate: all four
    sidecar tests as-is."""
    from helioslm_v5.tests import test_v120_dna as m
    expected = {"test_dna_align", "test_dna_ops",
                "test_dna_pcr_and_restriction", "test_dna_translate"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v120_dna_suite",
          "T62 DNA plugin: all 4 sidecar tests under the daily gate")


def test_v122_crypto_cloud_suite():
    """T64 crypto / benchmark-v2 / cloud / math-v2 harness plugins under
    the daily gate: all four sidecar tests as-is."""
    from helioslm_v5.tests import test_v122_crypto_cloud as m
    expected = {"test_bench_v2_trend", "test_cloud_stubs",
                "test_crypto_roundtrip", "test_math_v2"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v122_crypto_cloud_suite",
          "T64 crypto/cloud plugins: all 4 sidecar tests under the "
          "daily gate")


def test_v116_robot_suite():
    """T58 robot control plugin (mock mode + TrustGate gating) under the
    daily gate: all three sidecar tests as-is. Measured cold cost ~8 s,
    dominated by the 300-epoch toy DecisionHead fit inside
    test_robot_trustgate_gating — no fixture, no network, no GPU."""
    from helioslm_v5.tests import test_v116_robot as m
    expected = {"test_robot_arm_and_gripper",
                "test_robot_mock_movement",
                "test_robot_trustgate_gating"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v116_robot_suite",
          "T58 robot plugin: all 3 sidecar tests under the daily gate")


def test_v17_ic_suite():
    """T49 IC design + verification plugin (RTL/UVM, mock model) under
    the daily gate: all four sidecar tests as-is."""
    from helioslm_v5.tests import test_v17_ic as m
    expected = {"test_coverage",
                "test_ic_gen_and_lint",
                "test_ic_lint_catches_errors",
                "test_ic_workflow_end_to_end"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v17_ic_suite",
          "T49 IC plugin: all 4 sidecar tests under the daily gate")


# 2026-12-01 daily-maintenance round: four more harness-plugin sidecars
# folded into the daily gate. All are plain zero-fixture functions, so
# each wrapper is a straight drift-guard + call-through. Wall-clock on
# this machine (2026-12-01, CPU, cold): v18_agent ~5.8 s (gated-terminal
# arm), v123_spatial ~3.1 s (in-process stub HTTP server, no GPU),
# mtp_light ~1.1 s, v19_extended ~0.5 s — ~10.5 s combined.


def test_v18_agent_plugins_suite():
    """T50 DeepSeek-harness style agent plugins (memory / terminal /
    fetch / filesystem / time) under the daily gate: all five sidecar
    tests as-is."""
    from helioslm_v5.tests import test_v18_agent_plugins as m
    expected = {"test_fetch", "test_filesystem_roundtrip",
                "test_memory_recall", "test_terminal_gated", "test_time"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v18_agent_plugins_suite",
          "T50 agent plugins: all 5 sidecar tests under the daily gate")


def test_v19_extended_suite():
    """T51 extended harness plugins (sqlite / github / search / slack /
    excel) under the daily gate: all five sidecar tests as-is. The
    github/slack arms pin the no-token degradation path, so no network
    is touched."""
    from helioslm_v5.tests import test_v19_extended as m
    expected = {"test_excel_csv_fallback", "test_github_no_token",
                "test_search_offline", "test_slack_no_token",
                "test_sqlite"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v19_extended_suite",
          "T51 extended plugins: all 5 sidecar tests under the daily "
          "gate")


def test_v123_spatial_suite():
    """T165 spatial plugin (pano2world client) under the daily gate: all
    three sidecar tests as-is. The client talks to an in-process stub
    server speaking the pano2world API with a fixed scene — no GPU, no
    pano2world checkout, no external network."""
    from helioslm_v5.tests import test_v123_spatial as m
    expected = {"test_spatial_errors_are_dicts",
                "test_spatial_generate_needs_trustgate",
                "test_spatial_generate_scene_query"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v123_spatial_suite",
          "T165 spatial plugin: all 3 sidecar tests under the daily "
          "gate")


def test_mtp_light_suite():
    """T105 MiMo-style light MTP head (v5.67, roadmap B2-5) under the
    daily gate: all seven sidecar tests as-is. Pins default style
    unchanged (same state-dict keys/shapes, same MTP logits), the light
    style's parameter delta by exactly the FFN difference, the window
    mask oracle, and that the inference path is unaffected."""
    from helioslm_v5.tests import test_mtp_light as m
    expected = {"test_ab_artifact", "test_default_unchanged",
                "test_inference_path_unaffected_by_window",
                "test_light_receptive_field", "test_light_sizes",
                "test_validation", "test_window_mask_oracle"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mtp_light_suite",
          "T105 light MTP head: all 7 sidecar tests under the daily "
          "gate")


def test_kv_share_suite():
    """T109 cross-layer KV sharing (Gemma 3n/4-style MLA KV reuse)
    under the daily gate: all seven sidecar tests as-is. Measured cold
    cost ~11 s on CPU (builds real MLA modules; incl. an oracle
    attention comparison) — no fixture, no network, no GPU."""
    from helioslm_v5.tests import test_kv_share as m
    expected = {"test_ab_artifact",
                "test_cache_aliasing_and_bytes",
                "test_decode_paths_and_grad",
                "test_defaults_unchanged",
                "test_oracle_against_manual_attention",
                "test_structure",
                "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_kv_share_suite",
          "T109 KV sharing: all 7 sidecar tests under the daily gate")


def test_quantile_balancing_suite():
    """T116 Stable LatentMoE quantile balancing (Kimi K3-style global
    histogram routing) under the daily gate: all six sidecar tests
    as-is. Measured cold cost ~2 s on CPU — no fixture, no network,
    no GPU."""
    from helioslm_v5.tests import test_quantile_balancing as m
    expected = {"test_ab_artifact",
                "test_centred_and_ranking_invariant",
                "test_guards_and_state",
                "test_histogram_quantile",
                "test_repeated_updates_balance_a_fixed_batch",
                "test_summed_histograms_are_global"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_quantile_balancing_suite",
          "T116 quantile balancing: all 6 sidecar tests under the "
          "daily gate")


# 2026-12-02 daily-maintenance round: five more sidecars folded into
# the daily gate. All are plain zero-fixture functions, so each wrapper
# is a straight drift-guard + call-through. Wall-clock on this machine
# (2026-12-02, CPU, cold): ple ~1.5 s, mopd ~1.3 s, prope_kv ~1.0 s,
# nope ~0.7 s, decision_head ~0.2 s — ~4.7 s combined.


def test_nope_temperature_suite():
    """T107 Llama-4 NoPE attention temperature (roadmap U3, v5.69)
    under the daily gate: all five sidecar tests as-is. Pins the
    Llama-4 formula itself, short-context bit-identity (temperature off
    below the threshold), the active scaling paths, and the A/B
    artifact."""
    from helioslm_v5.tests import test_nope_temperature as m
    expected = {"test_ab_artifact", "test_active_scaling_paths",
                "test_formula_matches_llama4",
                "test_short_context_bit_identical", "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_nope_temperature_suite",
          "T107 NoPE temperature: all 5 sidecar tests under the daily "
          "gate")


def test_global_prope_kv_suite():
    """T108 Gemma-4 p-RoPE + K=V on global attention layers (roadmap
    U4, v5.70) under the daily gate: all six sidecar tests as-is. Pins
    defaults unchanged, K=V shapes and cache behaviour, global-layers-
    only scoping, p-RoPE identity dims, and decode paths."""
    from helioslm_v5.tests import test_global_prope_kv as m
    expected = {"test_defaults_unchanged",
                "test_k_eq_v_shapes_and_cache",
                "test_only_global_layers", "test_paths_and_decode",
                "test_prope_identity_dims", "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_global_prope_kv_suite",
          "T108 p-RoPE + K=V: all 6 sidecar tests under the daily gate")


def test_mopd_suite():
    """T115 multi-teacher on-policy distillation (roadmap B2-6, v5.76)
    under the daily gate: all six sidecar tests as-is. Pins the reverse-
    KL expected gradient, MOPD/TROPD/full-vocab/single-teacher probe
    artifact, self-distillation is zero, action mask, and routing
    validation."""
    from helioslm_v5.tests import test_mopd as m
    expected = {"test_action_mask",
                "test_expected_gradient_is_reverse_kl",
                "test_probe_artifact", "test_routing_and_validation",
                "test_self_distillation_is_zero",
                "test_tropd_and_baseline"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mopd_suite",
          "T115 MOPD: all 6 sidecar tests under the daily gate")


def test_ple_suite():
    """T128 per-layer embeddings (Gemma 3n / Gemma 4 E2B, LB8, v5.125)
    under the daily gate: all five sidecar tests as-is. Pins identity
    at init, decode and token dependence, off-and-validation, parameter
    count, and that the path trains."""
    from helioslm_v5.tests import test_ple as m
    expected = {"test_count_params", "test_decode_and_token_dependence",
                "test_identity_at_init", "test_off_and_validation",
                "test_trains"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_ple_suite",
          "T128 per-layer embeddings: all 5 sidecar tests under the "
          "daily gate")


def test_lm_decision_head_suite():
    """v5.41 LM-backed DecisionHead oracles (Phase 1.2) under the daily
    gate: all five sidecar tests as-is. Pins gradients flowing to all
    three heads plus input, loud errors on bad sizes, the NoUL head
    learning a binary target, output shapes across leading dims, and
    probability validity."""
    from helioslm_v5.tests import test_lm_decision_head as m
    expected = {"test_gradients_flow_to_all_heads", "test_loud_errors",
                "test_noul_learns_binary_target",
                "test_output_shapes_and_leading_dims",
                "test_probability_validity"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_lm_decision_head_suite",
          "v5.41 LM DecisionHead: all 5 sidecar tests under the daily "
          "gate")


def test_logit_kd_suite():
    """T125 LB4 cross-tokenizer logit KD under the daily gate: all ten
    sidecar tests as-is. Folded 2026-12-02 together with the memmap
    hygiene fix it needed: TokenShard/KDShard now close() their
    memmaps (context manager included), KDShard.__init__ releases them
    on the refusal path, and the two shard tests close their handles
    before the TemporaryDirectory teardown — open memmaps lock files
    on Windows (WinError 32). Measured cold cost ~5 s plus one torch
    import — no fixture, no network, no GPU. Honest gap: in a Python
    without ``tokenizers`` (e.g. this repo's minimal CI image)
    test_build_script loud-SKIPs itself, as documented in the sidecar.
    """
    from helioslm_v5.tests import test_logit_kd as m
    expected = {"test_build_script", "test_doc_targets",
                "test_kd_shard_rows", "test_pretrain_kd",
                "test_projection", "test_sparse_kd_loss",
                "test_student_boundaries", "test_teacher_pieces",
                "test_teacher_side", "test_writer"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_logit_kd_suite",
          "T125 logit KD: all 10 sidecar tests under the daily gate "
          "(memmap close() fix included)")


def test_director_plan_suite():
    """Run all director-plan structural checks in the daily CPU gate."""
    from helioslm_v5.tests import test_director_plan as m
    expected = {"test_valid_is_not_physics_approval", "test_invalid_shot",
                "test_duplicate_shot", "test_missing_host_evidence",
                "test_vehicle_direction_oracle", "test_director_wire_time_bounds",
                "test_vehicle_wire_time_bounds",
                "test_vehicle_coordinate_invariance_and_host_binding"}
    _drift_guard(m, expected)
    parameterized = {
        "test_invalid_shot": ("field,value", 8),
        "test_director_wire_time_bounds": ("end_ms,accepted", 3),
        "test_vehicle_wire_time_bounds": ("end_ms,status", 3),
    }
    for name, (signature, count) in parameterized.items():
        fn = getattr(m, name)
        marks = fn.pytestmark
        assert len(marks) == 1 and marks[0].name == "parametrize", name
        assert marks[0].args[0] == signature and not marks[0].kwargs, name
        cases = marks[0].args[1]
        assert len(cases) == count, name
        for args in cases:
            fn(*args)
    for name in sorted(expected - parameterized.keys()):
        getattr(m, name)()
    _pass("test_director_plan_suite", "19 director/vehicle tests, 48 axis fixtures + 192 host-binding negatives")


def test_local_artifact_tools_suite():
    """Run the offline doctor and manifest tests under the daily gate."""
    import os
    import unittest

    from helioslm_v5.tests import test_local_doctor, test_local_manifest

    suite = unittest.TestSuite()
    for module, expected_count in ((test_local_doctor, 17), (test_local_manifest, 6)):
        cases = unittest.defaultTestLoader.loadTestsFromModule(module)
        assert cases.countTestCases() == expected_count, (
            f"{module.__name__}: expected {expected_count} cases, "
            f"collected {cases.countTestCases()}; review the daily fold"
        )
        suite.addTests(cases)
    result = unittest.TestResult()
    suite.run(result)
    allowed_skips = [] if os.name == "nt" else [
        "helioslm_v5.tests.test_local_doctor.LocalDoctorTests.test_unavailable_home_still_produces_json"
    ]
    observed_skips = [test.id() for test, _ in result.skipped]
    assert (
        result.wasSuccessful()
        and not result.expectedFailures
        and result.testsRun == 23
        and observed_skips == allowed_skips
    ), (
        f"offline artifact tools: ran {result.testsRun}/23, "
        f"skipped={observed_skips}, expected_failures={result.expectedFailures}, "
        f"failures={result.failures}, errors={result.errors}, "
        f"unexpected_successes={result.unexpectedSuccesses}"
    )
    _pass("test_local_artifact_tools_suite",
          f"Offline doctor and manifest: {23 - len(observed_skips)} passed, "
          f"{len(observed_skips)} platform-only skipped")


# 2026-12-09 daily-maintenance round: five more sidecars folded into
# the daily gate. All are plain zero-fixture functions, so each wrapper
# is a straight drift-guard + call-through. Wall-clock on this machine
# (2026-12-09, CPU, cold): trust_gate ~8.0 s, noul_continuous ~3.2 s,
# probe_api ~2.8 s, trust_gate_v2 and v110_github_pg sub-0.1 s —
# ~14 s combined.


def test_noul_continuous_suite():
    """T37 continuous Noul (v5.36) under the daily gate: all three
    sidecar tests as-is. Pins convergence + Brier on the probability
    head, the sub-half uncertainty floor the ternary Noul could not
    express, and type semantics."""
    from helioslm_v5.tests import test_noul_continuous as m
    expected = {"test_convergence_and_brier_on_probability",
                "test_floor_sub_half_uncertainty",
                "test_type_semantics"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_noul_continuous_suite",
          "T37 continuous Noul: all 3 sidecar tests under the daily "
          "gate")


def test_trust_gate_suite():
    """T38 TrustGate calibrated abstention (v5.37) under the daily
    gate: all four sidecar tests as-is. Pins tier routing by trust,
    loud abstention without an oracle, oracle delegation, and the audit
    log as evidence."""
    from helioslm_v5.tests import test_trust_gate as m
    expected = {"test_abstain_delegates_to_oracle",
                "test_log_is_audit_evidence",
                "test_low_trust_abstains_loud_without_oracle",
                "test_tiers_route_by_trust"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_trust_gate_suite",
          "T38 TrustGate: all 4 sidecar tests under the daily gate")


def test_trust_gate_v2_suite():
    """v5.42 TrustGate v2 oracles (Phase 3.2) under the daily gate: all
    five sidecar tests as-is. Pins the expected-loss threshold, cost-
    shifted thresholds, the calibration band blocking sharp-but-
    uncalibrated calls, the uncalibrated loud default, and loud error /
    escalate contracts."""
    from helioslm_v5.tests import test_trust_gate_v2 as m
    expected = {"test_calibration_band_blocks_sharp_calls",
                "test_costs_shift_threshold",
                "test_expected_loss_threshold",
                "test_loud_errors_and_escalate_contract",
                "test_uncalibrated_loud_default"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_trust_gate_v2_suite",
          "v5.42 TrustGate v2: all 5 sidecar tests under the daily "
          "gate")


def test_v110_github_pg_suite():
    """T52 GitHub + PostgreSQL harness plugins (v1.10) under the daily
    gate: all four sidecar tests as-is. The GitHub API arm runs against
    a monkeypatched urlopen (no network), the PostgreSQL arm pins the
    no-driver refusal path."""
    from helioslm_v5.tests import test_v110_github_pg as m
    expected = {"test_github_api_json_roundtrip",
                "test_github_registered",
                "test_github_requires_token",
                "test_postgres_requires_driver"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_v110_github_pg_suite",
          "T52 GitHub/PG plugins: all 4 sidecar tests under the daily "
          "gate")


def test_probe_api_suite():
    """T84/M5 probe_api oracles (v5.51 refresh) under the daily gate:
    all five sidecar tests as-is, run against an in-process mock
    OpenAI-compatible endpoint (no network, no key, no cost). Pins the
    parameter-degradation ladder with token-usage metering, the honest-
    None confidence path when logprobs are absent, presets/model
    listing, and the CLI summary schema."""
    from helioslm_v5.tests import test_probe_api as m
    expected = {"test_cli_summary_schema",
                "test_episode_against_mock",
                "test_ladder_logprobs_and_meter",
                "test_no_logprobs_honest_none",
                "test_presets_and_list_models"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_probe_api_suite",
          "T84 probe_api: all 5 sidecar tests under the daily gate")


def test_trust_gate_clarify_suite():
    """T86 TrustGate CLARIFY three-state oracles (v5.53 contract) under
    the daily gate: all five sidecar tests as-is. Measured cold cost
    ~0.1 s — no fixture, no network, no GPU; the committed-artifact
    test only READS its checked-in JSON, it never writes the repo."""
    from helioslm_v5.tests import test_trust_gate_clarify as m
    expected = {"test_committed_artifact_regenerates_and_registry",
                "test_complete_and_low_trust_controls_delegate",
                "test_deferred_loop_and_chat_make_clarify_terminal",
                "test_invalid_schema_escalates_and_clarify_is_loud",
                "test_missing_params_route_to_clarify_not_execute"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_trust_gate_clarify_suite",
          "T86 TrustGate CLARIFY: all 5 sidecar tests under the daily "
          "gate")


def test_zh_tokenizer_coverage_suite():
    """T114 zh-TW tokenizer coverage report (roadmap TW4) under the
    daily gate: all three sidecar tests as-is. Measured cold cost
    ~2 s on this machine (the daily report's ~19 s estimate was not
    reproduced; two runs measured 1.9 s) — no fixture, no network, no
    GPU; the report-artifact test only READS the checked-in artifact."""
    from helioslm_v5.tests import test_zh_tokenizer_coverage as m
    expected = {"test_eval_text_is_traditional_and_held_out",
                "test_metric_oracles",
                "test_report_artifact"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_zh_tokenizer_coverage_suite",
          "T114 zh-TW tokenizer coverage: all 3 sidecar tests under "
          "the daily gate")


def test_selfgen_meta_suite():
    """T41 RSI routes 2/6 SelfGen + MetaPrefetcher oracles (v5.42)
    under the daily gate: all three sidecar tests as-is. Plain
    zero-fixture functions; measured cold cost ~32 s on this machine
    including one cold torch import the gate already pays (the
    MetaPrefetcher convergence loop itself is the bulk of the rest).
    No network, no GPU — the generator is an in-process fake."""
    from helioslm_v5.tests import test_selfgen_meta as m
    expected = {"test_selfgen_well_formed",
                "test_selfgen_independent_verify",
                "test_meta_prefetcher_converges"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_selfgen_meta_suite",
          "T41 SelfGen/MetaPrefetcher: all 3 sidecar tests under the "
          "daily gate")


def test_quant_calib_suite():
    """v5.42 Phase 2.3 calibration x quantization cross oracles under
    the daily gate: all four sidecar tests as-is. Plain zero-fixture
    functions on tiny CPU models; measured cold cost ~11 s including
    the cold torch import. The bf16-vs-NVFP4 comparison pins that the
    caller's model is left untouched (mechanics only, untrained)."""
    from helioslm_v5.tests import test_quant_calib as m
    expected = {"test_ece_perfectly_calibrated_stub",
                "test_ece_overconfident_stub_positive",
                "test_ece_loud_errors",
                "test_nvfp4_drift_runs_and_caller_untouched"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_quant_calib_suite",
          "v5.42 quant-calib cross oracles: all 4 sidecar tests under "
          "the daily gate")


def test_mimo_hybrid_suite():
    """T96 roadmap B2-1/B2-2 MiMo-style sliding/global interleave +
    learnable attention sink (v5.62) under the daily gate: all six
    sidecar tests as-is. Plain zero-fixture functions on lite CPU
    configs; measured cold cost ~8 s including the cold torch import.
    The recall-artifact case only READS the committed benchmark JSON
    and recomputes layouts from the experiment's own configs."""
    from helioslm_v5.tests import test_mimo_hybrid as m
    expected = {"test_defaults_and_validation",
                "test_interleave_rule_and_window_effect",
                "test_sink_math",
                "test_sink_paths_agree",
                "test_mimo_preset",
                "test_recall_artifact"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_mimo_hybrid_suite",
          "T96 MiMo hybrid attention: all 6 sidecar tests under the "
          "daily gate")


def test_pytest_shim():
    """v5.301: the shared shim (tests/_pytest_shim.py) that lets the
    pytest-style native sidecars run under the pytest-less daily gate.
    Pins raises (re.search match semantics), parametrize recording,
    fixture identity, loud importorskip, MonkeyPatch undo and the scalar
    approx subset (2026-12-31: pytest's exact rule, rel/abs overrides,
    non-scalar refusal)."""
    from helioslm_v5.tests._pytest_shim import pytest
    with pytest.raises(ValueError, match="bad"):
        raise ValueError("bad config")
    try:
        with pytest.raises(ValueError, match="nomatch"):
            raise ValueError("bad config")
    except AssertionError:
        pass
    else:
        raise AssertionError("match was not enforced")
    try:
        with pytest.raises(ValueError):
            pass
    except AssertionError:
        pass
    else:
        raise AssertionError("missing exception not detected")

    @pytest.fixture(autouse=True)
    def _fx():
        yield
    assert callable(_fx)

    @pytest.mark.parametrize("x", [1, 2])
    def _case(x):
        return x
    assert _case.pytestmark[0].name == "parametrize"
    assert _case(3) == 3  # callable directly, as the fold wrappers do

    class _T:
        a = 1
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_T, "a", 2)
        assert _T.a == 2
    assert _T.a == 1
    d = {"k": 1}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(d, "k", 9)
        assert d["k"] == 9
    assert d["k"] == 1

    assert pytest.importorskip("json") is not None
    try:
        pytest.importorskip("no_such_module_xyz_v5301")
    except RuntimeError:
        pass
    else:
        raise AssertionError("importorskip skipped silently")

    # scalar approx: pytest's rule |a-e| <= max(rel*|e|, abs), defaults
    # rel=1e-6 / abs=1e-12; overrides honored; non-scalars refused loudly
    assert pytest.approx(1 / 3) == 0.33333334
    assert not (pytest.approx(1 / 3) == 0.34)
    assert pytest.approx(1.0, abs=0.5) == 1.4
    assert not (pytest.approx(1.0, abs=0.5) == 1.6)
    assert pytest.approx(2.0, rel=0.1) == 2.1
    assert not (pytest.approx(2.0, rel=0.1) == 2.3)
    try:
        pytest.approx([1.0])
    except TypeError:
        pass
    else:
        raise AssertionError("approx accepted a non-scalar")
    _pass("test_pytest_shim",
          "raises match + parametrize record + fixture identity + loud "
          "importorskip + MonkeyPatch undo + scalar approx")


def test_swe_sandbox_infra_loud():
    """v5.301 regression pin (implemented 2026-12-10, semantics corrected
    2026-12-27): sandbox rc 126/127 (not executable / command not found)
    is an INFRASTRUCTURE failure — it must raise loudly and must NOT be
    memoized as a test outcome (observed 2026-12-10: one flaky subprocess
    run became a deterministic-looking red for swe/19-env-bool inside the
    daily gate while the same suite passed standalone, because the
    phantom False was cached in ar._OUTCOMES for the rest of the
    process). rc 124 (timeout) gets exactly one retry; a PERSISTENT 124
    is a real hang, which is a legitimate task failure (a solution that
    hangs is not resolved — swe/12-binary-search's untouched repo loops
    forever by design), not an infra error, and may be memoized as
    False."""
    import random
    from helioslm_v5.eval import swe_bench as sb
    from helioslm_v5.eval import term_bench as tb
    from helioslm_v5.src.training import swe_agent_rl as ar
    t = sb.TASKS[0]
    env = ar.SweMacroEnv(t, random.Random(0))
    env.step(ar.APPLY[env.fix_slot])
    key = (t["id"], (0,), "test")
    orig = tb.run_command
    saved = dict(ar._OUTCOMES)
    try:
        for bad_rc in (126, 127):
            ar._OUTCOMES.clear()
            tb.run_command = (
                lambda *a, _rc=bad_rc, **k: (_rc, "simulated infra failure"))
            try:
                env._outcome("test")
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"rc={bad_rc} was not loud")
            assert key not in ar._OUTCOMES, f"rc={bad_rc} was memoized"
        # persistent 124: a real hang is a legitimate failure outcome and
        # IS memoized (the v5.294 loud-raise made every daily gate red on
        # swe/12-binary-search, whose untouched repo loops forever by
        # design — corrected 2026-12-27)
        ar._OUTCOMES.clear()
        tb.run_command = lambda *a, **k: (124, "[timed out after 10s]")
        assert env._outcome("test") is False
        assert ar._OUTCOMES[key] is False
        # the verify path (swe_bench._verify): 127 is loud the same way,
        # while a persistent 124 returns a plain failure, not an exception
        with tempfile.TemporaryDirectory() as root:
            tb.run_command = lambda *a, **k: (127, "python3: command not found")
            try:
                sb._verify(t, root)
            except RuntimeError:
                pass
            else:
                raise AssertionError("_verify swallowed an infra failure")
            tb.run_command = lambda *a, **k: (124, "[timed out after 10s]")
            ok, msg = sb._verify(t, root)
            assert not ok and "timed out" in msg, (ok, msg)
        # a single timeout followed by a clean run recovers and IS
        # memoized (the bounded one-shot retry path)
        ar._OUTCOMES.clear()
        seen = {"retried": False}
        def flaky(cmd, *a, **k):
            if "python3" in cmd and not seen["retried"]:
                seen["retried"] = True
                return 124, "[timed out after 10s]"
            return 0, "ok"
        tb.run_command = flaky
        assert env._outcome("test") is True
        assert ar._OUTCOMES[key] is True
        assert seen["retried"]
    finally:
        tb.run_command = orig
        ar._OUTCOMES.clear()
        ar._OUTCOMES.update(saved)
    _pass("test_swe_sandbox_infra_loud",
          "swe sandbox: rc 126/127 raise loudly and are never memoized; "
          "persistent rc 124 is a real hang = legitimate False (one "
          "flake-absorbing retry first); single-flake recovery verified")


def test_swarm_parallel_suite():
    """T80 (B1-6) true parallel swarm delegation under the daily gate:
    all four sidecar tests as-is. Measured cold cost ~4.1 s — no
    fixture, no network, no GPU. Honest note: the speedup pin asserts
    two 0.6 s sleepers finish in <0.95 s via delegate_all (serial would
    be >=1.2 s) — a 58% margin, but it is still a wall-clock pin and
    could flake under extreme host load."""
    from helioslm_v5.tests import test_swarm_parallel as m
    expected = {"test_effect_log_deterministic",
                "test_join_semantics",
                "test_parallel_speedup_and_isolation",
                "test_sync_delegate_compat"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_swarm_parallel_suite",
          "T80 swarm parallel: all 4 sidecar tests under the daily "
          "gate")


def test_smebu_sandwich_suite():
    """T111 (roadmap U7, Arcee Trinity) SMEBU expert-bias updates and
    depth-scaled sandwich norm under the daily gate: all six sidecar
    tests as-is. Measured cold cost ~4.4 s — no fixture, no network,
    no GPU."""
    from helioslm_v5.tests import test_smebu_sandwich as m
    expected = {"test_ab_artifact",
                "test_defaults_unchanged",
                "test_sandwich_decode_and_grad",
                "test_sandwich_gain_and_layer_oracle",
                "test_smebu_oracle",
                "test_validation"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_smebu_sandwich_suite",
          "T111 SMEBU/sandwich: all 6 sidecar tests under the daily "
          "gate")


def test_toy_bpe_suite():
    """Issue #5 toy BPE tokenizer training path under the daily gate:
    all five sidecar tests as-is. The file falls back to the shared
    tests/_pytest_shim.py when pytest is absent (the shim's scalar
    approx covers the real-word-rate pin). Measured cold cost ~13 s —
    the examples/train_toy_bpe import pulls torch (already resident in
    the gate process) and one 1024-vocab BPE is trained; no fixture,
    no network, no GPU."""
    from helioslm_v5.tests import test_toy_bpe as m
    expected = {"test_bpe_roundtrip_unicode_and_words",
                "test_split_is_deterministic_and_disjoint",
                "test_char_tokenizer_and_max_ord_split",
                "test_real_word_rate",
                "test_committed_comparison"}
    _drift_guard(m, expected)
    for name in sorted(expected):
        getattr(m, name)()
    _pass("test_toy_bpe_suite",
          "Issue #5 toy BPE: all 5 sidecar tests under the daily gate "
          "(shared pytest shim, scalar approx)")


def test_lm_harness_generation_suite():
    """lm-eval generate_until context-window regression (PR #362) under
    the daily gate: the one sidecar test with its three parametrize
    cases (generation budget below, equal to and above the context
    length) expanded explicitly — exactly the set the decorator lists.
    No lm-eval install, fixture, network or GPU needed."""
    from helioslm_v5.tests import test_lm_harness_generation as m
    expected = {"test_generate_until_keeps_model_inputs_within_context",
                "test_score_keeps_all_continuation_targets"}
    _drift_guard(m, expected)
    cases = [
        (2, [[7, 8], [7, 8, 1]]),
        (4, [[5, 6, 7, 8], [6, 7, 8, 1], [7, 8, 1, 1], [8, 1, 1, 1]]),
        (6, [[5, 6, 7, 8], [6, 7, 8, 1], [7, 8, 1, 1], [8, 1, 1, 1],
             [1, 1, 1, 1], [1, 1, 1, 1]]),
    ]
    for max_new, windows in cases:
        m.test_generate_until_keeps_model_inputs_within_context(
            max_new, windows)
    m.test_score_keeps_all_continuation_targets()
    _pass("test_lm_harness_generation_suite",
          "lm-eval generation window: 3 parametrize cases (expanded "
          "explicitly) under the daily gate")


def test_kda_subchunk_suite():
    """T136 (v5.140) sub-chunked KDA delta rule under the daily gate:
    all four sidecar tests as-is; the shim's parametrize marks only
    record, so the 40 combinations of test_subchunk_equals_loop_fp64
    (sub x chunk x keep/seg/carry flags) are expanded here with explicit
    arguments — exactly the set the decorators enumerate. The _inputs /
    _loop helpers come from test_kda_chunked (shim-importable since
    2026-12-31; that file itself stays EXEMPT this round). Measured
    cold cost ~2 s; no fixture, no network, no GPU."""
    from helioslm_v5.tests import test_kda_subchunk as m
    expected = {"test_subchunk_equals_loop_fp64",
                "test_gradients_match_loop_fp64",
                "test_tiny_decay_finite_across_subchunks",
                "test_fp32_realistic_shape"}
    _drift_guard(m, expected)
    combos = 0
    for sub in (1, 3, 5, 16, 64):
        for chunk in (32, 50):
            for use_keep, use_seg, carry in (
                    (False, False, False), (True, False, True),
                    (False, True, False), (True, True, False)):
                m.test_subchunk_equals_loop_fp64(sub, chunk, use_keep,
                                                 use_seg, carry)
                combos += 1
    assert combos == 40, combos
    m.test_gradients_match_loop_fp64()
    m.test_tiny_decay_finite_across_subchunks()
    m.test_fp32_realistic_shape()
    _pass("test_kda_subchunk_suite",
          "T136 KDA sub-chunk: 40 parametrize combos (expanded "
          "explicitly) + 3 plain tests under the daily gate")


def test_sidecar_coverage_guard():
    """Every helioslm_v5/tests/test_*.py sidecar is accounted for: either
    explicitly EXEMPT (pre-guard legacy backlog, 2026-11-02 snapshot).
    Loud both ways: a NEW sidecar upstream lands must be folded or
    exempted the same day; a deleted/renamed file must be dropped from
    the registry. Also pins that every FOLDED entry really names a
    wrapper defined in this module or in case_review_folds."""
    tests_dir = Path(__file__).resolve().parent
    on_disk = {p.stem for p in tests_dir.glob("test_*.py")}
    on_disk.discard("test_v5")  # the gate itself, not a sidecar
    folded = set(FOLDED_SIDECARS)
    exempt = set(EXEMPT_SIDECARS)
    overlap = folded & exempt
    assert not overlap, f"listed as both folded and exempt: {sorted(overlap)}"
    import helioslm_v5.tests.case_upstream_suites as self_mod
    # B1-fold wrappers live in case_review_folds (2026-11-23). That
    # module imports _drift_guard from this one, so the import here
    # stays call-time deferred: module-level would be circular.
    from helioslm_v5.tests import case_review_folds
    fold_modules = (self_mod, case_review_folds)
    missing_wrappers = [
        w for w in FOLDED_SIDECARS.values()
        if not any(callable(getattr(m, w, None)) for m in fold_modules)]
    assert not missing_wrappers, \
        f"FOLDED entries without a wrapper function: {missing_wrappers}"
    new = sorted(on_disk - folded - exempt)
    gone = sorted((folded | exempt) - on_disk)
    assert not new and not gone, (
        f"sidecar coverage drift: new={new} (fold into a wrapper above "
        f"or add to EXEMPT_SIDECARS with a reason) gone={gone} (drop "
        f"from the registry)")
    _pass("test_sidecar_coverage_guard",
          f"sidecar coverage locked: {len(folded)} folded + "
          f"{len(exempt)} exempt legacy = {len(on_disk)} files on disk")


# ---------------------------------------------------------------------------
# Own 0.3B base: test_jax_pretrain. The numpy-only
# eight (mixture loader, checkpoints, LR, shards + upload fallback,
# committed mixture, preset size) always run; the four that need jax
# (chunked loss / causality, export vs numpy Llama, train + exact
# resume) run only where jax is installed (not in CI).
# ---------------------------------------------------------------------------


def test_jax_pretrain_suite():
    """Own-base JAX pretraining path under the daily gate."""
    import importlib.util
    from helioslm_v5.tests import test_jax_pretrain as m
    needs_tmp = {"test_mixture_loader_weights_advance_and_resume",
                 "test_mixture_loader_rejects_tiny_shard_and_empty_mix",
                 "test_checkpoint_roundtrip", "test_own_base_shards",
                 "test_shards_upload_uses_available_client_method"}
    plain = {"test_lr_schedule", "test_committed_mixture_validates",
             "test_preset_size"}
    jax_only = {"test_chunked_loss_matches_full_logits_and_causal",
                "test_export_hf_matches_reference_llama",
                "test_train_learns_and_resume_is_exact",
                "test_train_preserves_checkpoint_on_nonfinite_metrics"}
    _drift_guard(m, needs_tmp | plain | jax_only)
    import gc  # v5.269: see below
    for name in sorted(plain):
        getattr(m, name)()
    for name in sorted(needs_tmp):
        with tempfile.TemporaryDirectory() as t:
            getattr(m, name)(Path(t))
            # Windows: MixtureLoader keeps np.memmap handles on shard
            # files (self._mm), and a reference cycle delays their
            # release past TemporaryDirectory cleanup (WinError 32 on
            # s.bin). gc.collect() before __exit__ drops the cycle so
            # the directory can be deleted. Loud either way: a shard
            # still pinned after collection fails the cleanup, not a
            # later test.
            gc.collect()
    ran = len(plain) + len(needs_tmp)
    if importlib.util.find_spec("jax") is not None:
        m.test_chunked_loss_matches_full_logits_and_causal()
        for name in ("test_export_hf_matches_reference_llama",
                     "test_train_learns_and_resume_is_exact",
                     "test_train_preserves_checkpoint_on_nonfinite_metrics"):
            with tempfile.TemporaryDirectory() as t:
                getattr(m, name)(Path(t))
                gc.collect()
        ran += len(jax_only)
    total = len(plain | needs_tmp | jax_only)
    _pass("test_jax_pretrain_suite",
          f"own 0.3B base JAX path: {ran} of {total} sidecar tests under "
          "the daily gate (jax-only ones need jax)")


def test_native_groundwork_suite():
    """Native architecture/recovery/source evidence, not formal model quality."""
    import torch
    from helioslm_v5.tests import test_native_05b as architecture
    from helioslm_v5.tests import test_native_cpu_runner as runner
    from helioslm_v5.tests import test_native_corpus_review_audit as corpus

    plain = {'test_actual_full_architecture_meta_count',
             'test_rms_and_rotary_reference', 'test_causal_prefix_and_training_gradients',
             'test_gqa_matches_expanded_mha_reference',
             'test_rotary_at_last_default_context_position', 'test_context_and_input_contract'}
    _drift_guard(architecture, plain | {'test_invalid_config',
                 'test_random_init_cpu_new_directory_resume_exact',
                 'test_gqa_prefix_across_context_lengths'})
    groups = [(architecture, {'test_random_init_cpu_new_directory_resume_exact'}),
              (runner, {'test_real_new_directory_resume_matches_continuous',
                        'test_reject_changed_data_and_corrupt_checkpoint',
                        'test_bounds_no_overwrite_and_exhaustion',
                        'test_changed_source_and_invalid_cursor_refused'}),
              (corpus, {'test_valid_bytes_never_grant_training_rights',
                        'test_changed_rights_scope_is_reported',
                        'test_corrupt_evidence_refused'})]
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        for name in sorted(plain):
            getattr(architecture, name)()
        for kw in ({'hidden_size': 31}, {'num_heads': 0}, {'num_kv_heads': 0},
                   {'num_kv_heads': 3}, {'max_context': 0}, {'rope_theta': float('nan')}):
            architecture.test_invalid_config(kw)
        for dtype in (torch.float32, torch.bfloat16):
            architecture.test_gqa_prefix_across_context_lengths(dtype)
        for module, names in groups:
            if module is not architecture:
                _drift_guard(module, names)
            for name in sorted(names):
                with tempfile.TemporaryDirectory() as directory:
                    getattr(module, name)(Path(directory))
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
    _pass('test_native_groundwork_suite', '22 CPU cases; CUDA validated separately')


def test_atlas_camera_oracle_suite():
    """All deterministic camera metadata oracle regressions run in the daily gate."""
    import unittest
    from helioslm_v5.tests import test_atlas_camera_oracle as m
    expected = {
        "test_motion",
        "test_invalid",
        "test_rejects_malformed_numeric_camera",
        "test_rejects_invalid_shape",
        "test_normalizes_near_unit_quaternions",
        "test_rejects_nonfinite_derived_translation",
        "test_valid_rotation_and_order",
        "test_duplicate_index_and_mixed_basis_rejected",
        "test_analytic_rotation_sign_invariance",
    }
    _drift_guard(m.AtlasOracle, expected)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(m.AtlasOracle)
    result = unittest.TestResult()
    suite.run(result)
    assert result.testsRun == len(expected) and result.wasSuccessful() and not result.skipped, (
        f"Atlas camera oracle: ran={result.testsRun}, expected={len(expected)}, "
        f"failures={result.failures}, errors={result.errors}, skipped={result.skipped}")
    _pass("test_atlas_camera_oracle_suite",
          f"{result.testsRun} CPU metadata-only tests executed")



def test_native_pretrain_suite():
    """v5.294 bounded, resumable native pretraining (tiny CPU runs)."""
    import torch
    from helioslm_v5.tests import test_native_pretrain as m
    names = {'test_chunked_and_killed_runs_match_uninterrupted',
             'test_mismatched_resume_is_refused',
             'test_bounds_stop_without_skipping',
             'test_bench_reports_capacity_and_cleans_up',
             'test_pretrain_factory_interface',
             'test_chunks_resume_from_cpu_and_match',
             'test_resume_loads_checkpoint_on_cpu_and_releases_container',
             'test_harness_loads_native_run'}
    _drift_guard(m, names)
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    try:
        for name in sorted(names):
            with tempfile.TemporaryDirectory() as directory:
                getattr(m, name)(Path(directory))
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
    _pass('test_native_pretrain_suite', '8 CPU cases: exact model/optimizer resume, released CPU checkpoint container, identity refusal, bounds, bench, harness load')


def test_native_moe_suite():
    """v5.300 native mixture-of-experts model and --arch moe pretraining."""
    import inspect
    import torch
    from helioslm_v5.tests import test_native_moe as m
    names = {'test_default_m0_size_meta_count',
             'test_counts_match_modules_for_tiny_variants',
             'test_dispatch_paths_agree',
             'test_routing_diagnostic',
             'test_causal_prefix_gradients_and_router_bias_update',
             'test_config_validation',
             'test_moe_pretrain_resume_identity_and_routing_log',
             'test_dense_identity_has_no_moe_sources',
             'test_harness_loads_moe_run'}
    _drift_guard(m, names)
    threads, rng = torch.get_num_threads(), torch.get_rng_state()
    try:
        torch.set_num_threads(1)
        for name in sorted(names):
            fn = getattr(m, name)
            if inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as directory:
                    fn(Path(directory))
            else:
                fn()
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)
    _pass('test_native_moe_suite', '9 CPU cases: M0 parameter counts, dispatch paths and gradients, routing diagnostic, router-bias update, config validation, MoE kill/resume, dense identity unchanged, harness load')
