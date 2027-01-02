"""HeliosLM v5.9 test suite (CPU, lite config).

Rewritten for v5.1 after the full code review and extended since (v5.2: true
GPTQ calibration, audio sliding window; v5.3: AWQ calibration repair;
v5.4: packed-position cross-document isolation, input-validation coverage;
v5.5: hybrid GatedDeltaAttention + state-cache rollback, LatentMoE,
quantile balancing, attention residuals, SiTU-GLU; v5.7: RoPE scaling,
FP8 KV cache, Hyper-Connections, QAT; v5.8: YaRN RoPE scaling, DSA sparse
top-k attention, per-head Muon, GPTQ act-order; v5.9: attention logit
soft-capping, per-head QK-norm, sliding-window attention with sinks,
final logit soft-capping; v5.21: per-channel (KDA-style) decay gate for
GatedDeltaAttention + MTP rollback compatibility; v5.22: NVFP4-format QAT
target + NoPE option for MLA; limitations round 2026-09-21: learned
lightning indexer for sparse top-k + opt-in sparse prefill):
every test exercises the real module with numerical assertions (not just
shapes), and any failure makes the process exit non-zero.

Usage (from the repository root, i.e. the directory that CONTAINS the
``helioslm_v5`` package):

    cd /mnt/agents/output
    python -m helioslm_v5.tests.test_v5

The project root is derived from this file's location, so direct execution
(``python helioslm_v5/tests/test_v5.py``) works as well. Exit code is 0 iff
all tests pass; failures print a FAIL line plus the full traceback and the
final exit code is 1.


Split layout (2026-10-11): the 90 test functions live in the
``helioslm_v5/tests/case_*.py`` modules (small, individually
reviewable/uploadable files) and share the helpers in
``case_common.py``; this runner imports them and executes the suite
in the historical order. Behavior and exit-code semantics are
unchanged. The 2026-10-12 merge with main's v5.48 limitations round
added case_harness_repair.py (harness plugin repair locks +
whole-tree import smoke) on top of the original 88.
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from helioslm_v5.tests import (  # noqa: E402
    case_agentic_adapters,
    case_agentic_distill,
    case_agentic_index,
    case_audio_vision,
    case_dualpipe,
    case_engine,
    case_export_eval,
    case_harness_repair,
    case_hybrid,
    case_indexer,
    case_mla,
    case_model_mtp,
    case_moe,
    case_muon,
    case_outcome_calibration,
    case_quant,
    case_quant_fused,
    case_review_closure,
    case_review_folds,
    case_rope_cache,
    case_security,
    case_serving,
    case_sparse_attention,
    case_stability,
    case_sweeps,
    case_trainers,
    case_trust,
    case_upstream_suites)
from helioslm_v5.tests.case_common import (  # noqa: E402
    RESULTS, _fail)

TESTS = [
    case_upstream_suites.test_native_groundwork_suite,
    case_upstream_suites.test_native_pretrain_suite,
    case_upstream_suites.test_native_moe_suite,
    case_upstream_suites.test_atlas_camera_oracle_suite,
    case_mla.test_mla,
    case_mla.test_mla_absorption,
    case_mla.test_mla_absorbed_left_padding,
    case_mla.test_packed_positions,
    case_moe.test_sigmoid_moe,
    case_model_mtp.test_v5_model,
    case_model_mtp.test_forward_rejects_empty_batch,
    case_model_mtp.test_mtp,
    case_engine.test_paged_attention,
    case_engine.test_vllm_engine,
    case_dualpipe.test_dualpipe,
    case_trainers.test_fp8_trainer,
    case_trainers.test_grpo,
    case_trainers.test_env_grpo_loop,
    case_stability.test_topk_self_consistency,
    case_trust.test_quant_drift_trust_gate,
    case_stability.test_prefill_stability,
    case_trust.test_trust_calibration_from_report,
    case_trainers.test_async_env_grpo,
    case_trust.test_decision_head_noul_targets,
    case_trust.test_quant_calib_trust_gate_example,
    case_stability.test_indexer_stability_min_gate,
    case_sweeps.test_sparse_mtp_acceptance_sweep,
    case_sweeps.test_indexer_distill_learned_sweep,
    case_sweeps.test_engine_sparse_serving,
    case_muon.test_muon,
    case_audio_vision.test_streaming_audio,
    case_audio_vision.test_navit,
    case_audio_vision.test_navit_input_validation,
    case_quant.test_quantization,
    case_quant.test_gptq_calibration,
    case_quant.test_awq_calibration,
    case_quant.test_quant_weight_property,
    case_quant.test_quant_input_validation,
    case_quant.test_gptq_odd_dims,
    case_quant_fused.test_mxfp4,
    case_model_mtp.test_mtp_rebind_after_quantization,
    case_audio_vision.test_audio_sliding_window,
    case_quant_fused.test_nvfp4_qat,
    case_rope_cache.test_nope_attention,
    case_hybrid.test_per_channel_decay,
    case_model_mtp.test_mtp_per_channel_rollback,
    case_hybrid.test_linear_attention,
    case_hybrid.test_hybrid_model,
    case_moe.test_latent_moe,
    case_moe.test_quantile_balancing,
    case_hybrid.test_attention_residuals,
    case_moe.test_situ_glu,
    case_model_mtp.test_mtp_hybrid_rollback,
    case_model_mtp.test_mtp_speculative_distribution,
    case_model_mtp.test_mtp_conv_rollback,
    case_moe.test_quantile_margin_boundary,
    case_moe.test_balance_state_resume,
    case_moe.test_balance_state_resume_qb,
    case_hybrid.test_hybrid_packed_positions,
    case_dualpipe.test_attention_residuals_dualpipe,
    case_hybrid.test_linear_attention_guards,
    case_rope_cache.test_rope_scaling,
    case_rope_cache.test_fp8_kv_cache,
    case_rope_cache.test_hyper_connections,
    case_quant_fused.test_qat,
    case_rope_cache.test_yarn_rope_scaling,
    # v5.49: YaRN factor-512 (2048 -> 2^20) position-encoding stress
    case_rope_cache.test_yarn_longctx_position_stress,
    case_sparse_attention.test_sparse_top_k_attention,
    case_indexer.test_learned_lightning_indexer,
    case_indexer.test_sparse_prefill_indexer,
    # limitations round 2026-10-13
    case_indexer.test_indexer_share_group_stress,
    case_indexer.test_indexer_distill_share_detach,
    case_muon.test_per_head_muon,
    case_quant.test_gptq_act_order,
    case_sparse_attention.test_attention_logit_soft_cap,
    case_sparse_attention.test_qk_norm,
    case_sparse_attention.test_sliding_window_attention,
    case_sparse_attention.test_final_logit_soft_cap,
    case_export_eval.test_gguf_export,
    case_trust.test_decision_layer_audit,
    case_serving.test_evolver_pareto_adaptation,
    case_serving.test_harness_evolver,
    case_serving.test_prefix_pool,
    case_serving.test_score_stream,
    case_serving.test_spec_breakeven,
    case_serving.test_expert_streaming,
    case_dualpipe.test_multi_process_dualpipe,
    case_serving.test_toy_checkpoint,
    case_engine.test_batched_prefill,
    case_quant_fused.test_fused_quant_kernels,
    case_export_eval.test_eval_harness,
    case_engine.test_vllm_engine_padded_batched_prefill,
    case_serving.test_prefix_pool_high_token_ids,
    case_dualpipe.test_multi_process_dualpipe_attention_residuals,
    case_trainers.test_fp8_trainer_cross_entropy,
    case_security.test_model_fingerprint,
    case_security.test_membership_inference_signal,
    case_security.test_distillation_leak_budget,
    case_security.test_prefix_pool_tenant_isolation,
    case_security.test_score_stream_leak_budget,
    # v5.48 merge (from main's 2026-10-10 limitations round): harness
    # plugin repair locks + whole-tree import smoke
    case_harness_repair.test_harness_memory_sqlite_fs_repair,
    case_harness_repair.test_import_smoke,
    # v5.110 (2026-10-23): Windows checkout-repair locks — LF policy,
    # sandbox python3 PATH, timeout process-tree kill, base64 patch
    # transport. See case_harness_repair's v5.110 block and CHANGELOG.
    case_harness_repair.test_pinned_artifacts_lf_eol,
    case_harness_repair.test_sandbox_python3_resolvable,
    case_harness_repair.test_sandbox_timeout_kills_tree,
    case_harness_repair.test_patch_command_base64_roundtrip,
    # v5.132 (2026-10-24): sandbox pwd/$HOME POSIX-form semantics (the
    # repaired test_sandbox_limits relies on them), CI LF guard presence,
    # and the model_name <= changelog-head invariant.
    case_harness_repair.test_sandbox_pwd_home_posix_form,
    case_harness_repair.test_ci_lf_guard,
    case_harness_repair.test_version_matches_changelog,
    # v5.153 (2026-10-25): the mandated `python -m helioslm_v5.tests.test_v5`
    # entry point runs end-to-end via the --list probe.
    case_harness_repair.test_dash_m_smoke,
    # limitations round (2026-10-25): GatedShortConv now carries the
    # is_recurrent_attention marker, so the engine keeps conv models off
    # the watermark pad-prefix path; the test pins no-pad admission,
    # batched == solo greedy, and StateTensor batch/row bitwise round trip.
    case_engine.test_engine_conv_batched,
    # v5.155 (2026-10-26): upstream's v5.154 subsystems (TW2 zh-TW corpus,
    # offline API accounting) shipped as pytest-only sidecar files that the
    # mandated daily gate never ran. Wrappers execute every sidecar test
    # function and pin the exact function set, so upstream adding a test
    # fails the daily suite loudly until registered. See CHANGELOG v5.155.
    case_upstream_suites.test_zhtw_corpus_suite,
    case_upstream_suites.test_api_accounting_suite,
    case_upstream_suites.test_eval_comparison_suite,
    # limitations round (2026-10-26): the v5.106/v5.149 MoE dispatch
    # acceptance pins lived only in a pytest sidecar the daily gate never
    # ran; the wrapper folds them in (drift-guarded), and the case_moe
    # addition pins the balance-state resume contract under batched and
    # grouped dispatch (plus cross-dispatch bitwise state equality).
    case_upstream_suites.test_moe_dispatch_suite,
    case_moe.test_balance_state_resume_grouped,
    # v5.201 (2026-10-29): --list reports MODEL/CHANGELOG versions (drift
    # surfaces in one probe); README quick-start test count locked to the
    # registry (was stale: 92 claimed vs 111 registered).
    case_harness_repair.test_list_probe_reports_versions,
    case_harness_repair.test_readme_test_count_current,
    # limitations round (2026-10-29): the v5.156-v5.165 compile-era
    # acceptance pins (KDA recompute T151, MoE compile T152, KDA FLA
    # kernel T153, adaptive batch + grouped fallback T154, graph breaks
    # T155) lived only in pytest sidecars the mandated daily gate never
    # ran. Drift-guarded wrappers execute every sidecar test function
    # (parametrized cases with full lists, monkeypatch via the
    # _MonkeyPatch stand-in, grouped_mm skip pre-checked).
    case_upstream_suites.test_kda_recompute_suite,
    case_upstream_suites.test_moe_compile_suite,
    case_upstream_suites.test_kda_fla_suite,
    case_upstream_suites.test_adaptive_batch_suite,
    case_upstream_suites.test_compile_graph_breaks_suite,
    # v5.225 (2026-11-02): the next sidecar batch — handover-resume
    # (T87), rephrase (v5.206), MCQ reward (v5.207), grounded report
    # (v5.214), report abstain (v5.216), PulmoGuard gate (v5.218) —
    # folded with the same drift-guarded wrapper pattern, plus the
    # coverage meta-guard that fails loudly the day any sidecar file
    # is neither folded nor explicitly exempted.
    case_upstream_suites.test_handover_resume_suite,
    case_upstream_suites.test_rephrase_suite,
    case_upstream_suites.test_mcq_reward_suite,
    case_upstream_suites.test_grounded_report_suite,
    case_upstream_suites.test_report_abstain_suite,
    case_upstream_suites.test_pulmoguard_gate_suite,
    # limitations round (2026-11-02): the five EXEMPT-backlog sidecars
    # the 2026-11-02 daily report named as the next triage candidates —
    # long-horizon agent bench (#174, v5.221), external reference model
    # gate (v5.220), LoRA SFT (v5.217), hsh clinical preset (v5.223) and
    # the medical-data PHI/licence guard (v5.215) — folded with the same
    # drift-guarded wrapper pattern (parametrized cases with full lists,
    # tmp_path via TemporaryDirectory, monkeypatch via the stand-in,
    # transformers-dependent LoRA cases pre-checked on find_spec).
    case_upstream_suites.test_long_horizon_bench_suite,
    case_upstream_suites.test_external_model_gate_suite,
    case_upstream_suites.test_lora_suite,
    case_upstream_suites.test_hsh_clinical_suite,
    case_upstream_suites.test_data_guard_suite,
    # v5.228: OpenTitan bug-fix bench sidecar, folded the day it landed
    case_upstream_suites.test_ot_bugfix_bench_suite,
    # limitations round (2026-11-04): the hsh harness core sidecars —
    # session log (H2), tool registry/pipeline (H3), LLM seam / turn
    # driver (H4), built-in tools / PTC / presets (H5) — folded with the
    # same drift-guarded wrapper pattern (parametrized rows called with
    # full lists, tmp_path via TemporaryDirectory, monkeypatch stand-in
    # extended with setenv/delenv, the confinement symlink probe
    # capability-gated for Windows hosts).
    case_upstream_suites.test_hsh_session_suite,
    case_upstream_suites.test_hsh_tools_suite,
    case_upstream_suites.test_hsh_loop_suite,
    case_upstream_suites.test_hsh_presets_suite,
    # limitations round (2026-11-04): the remaining offline hsh core
    # sidecars — plugin kernel (H1) and streaming / HTTP-error /
    # request-retry (hsh/llm.py) — folded with the same drift-guarded
    # wrapper (plain functions; monkeypatch stand-in for the two wire
    # tests, which inject an opener and do not touch the network).
    # test_hsh_web stays exempt: it binds 127.0.0.1 and sleeps on the
    # live SSE / cancel path.
    case_upstream_suites.test_hsh_kernel_suite,
    case_upstream_suites.test_hsh_llm_suite,
    # Published full-config KV-cache row (131072, 99.2% vs MHA). Folded
    # the day the sidecar landed: one analytic function, no fixtures.
    case_upstream_suites.test_kv_cache_analytic_suite,
    # Worker launch env: pure file parse, folded the day it landed.
    # test_openai_stream_smoke stays exempt (binds a port).
    case_upstream_suites.test_worker_launch_env_suite,
    # Mac MLX download zips (v5.245), folded the day it landed.
    case_upstream_suites.test_mlx_mac_suite,
    # Serving load test + monitoring stack (v5.249), folded the day it landed.
    case_upstream_suites.test_serving_monitoring_suite,
    # docs/runs acceptance reports (v5.293), folded the day it landed.
    case_upstream_suites.test_run_reports_suite,
    # test_openai_stream_smoke is not registered here. It binds
    # 127.0.0.1 through ThreadingHTTPServer (ephemeral port) and reads a
    # live SSE response, so it stays in EXEMPT_SIDECARS with test_hsh_web.
    # CI's pytest invocation collects the sidecar and runs it there.
    # v5.240 (2026-11-05): daily-maintenance backlog triage — teacher
    # licence audit (incl. the v5.239 Kimi-K3.1-Pro row), the T122
    # pretrain pilot, the review P1/P2 regression oracles, and the
    # Cloudflare bundle packager. test_distill_gen stays exempt: its
    # CLI test binds 127.0.0.1 (same class as test_openai_stream_smoke).
    case_upstream_suites.test_teacher_license_audit_suite,
    case_upstream_suites.test_pretrain_pilot_suite,
    case_upstream_suites.test_review_regressions_suite,
    case_upstream_suites.test_cloudflare_bundles_suite,
    # limitations round (2026-11-06): HF Hub offline round-trip,
    # RULER-lite tasks + probe arms, and the T87 review-fix pins.
    case_upstream_suites.test_hub_suite,
    case_upstream_suites.test_ruler_lite_suite,
    case_upstream_suites.test_review_fixes_suite,
    # daily-maintenance round (2026-11-07, v5.255): checkpoint merging
    # (incl. the merge_checkpoints CLI), the MHC stack and its Sinkhorn
    # variant, and the byte-level BPE tokenizer. All plain functions:
    # no pytest import, no fixtures, no sockets, no CUDA.
    case_upstream_suites.test_merge_suite,
    case_upstream_suites.test_mhc_suite,
    case_upstream_suites.test_mhc_sinkhorn_suite,
    case_upstream_suites.test_bpe_suite,
    # limitations round (2026-11-07): prefix-pool chained keys, the
    # pool-ledger oracles, and the stop-decision calibration metrics.
    case_upstream_suites.test_prefix_pool_chained_suite,
    case_upstream_suites.test_pool_ledger_suite,
    case_upstream_suites.test_stop_calibration_suite,
    # daily-maintenance round (2026-11-08, v5.258): oracle-answer guard,
    # tri-mode think parser + experience store, thinking-budget state
    # machine, three-modes report oracles, skill-docs validator. All
    # plain functions: no pytest, no fixtures, no sockets, no CUDA.
    case_upstream_suites.test_oracle_guard_suite,
    case_upstream_suites.test_think_suite,
    case_upstream_suites.test_thinking_budget_suite,
    case_upstream_suites.test_three_modes_suite,
    case_upstream_suites.test_skill_docs_suite,
    # limitations round (2026-11-08): T142/T166 tier packaging (incl.
    # GGUF exports, CLI subprocesses, imatrix / draft / KV-cache pins)
    # and the Plan E5 pre-registered evaluation oracles.
    case_upstream_suites.test_package_tiers_suite,
    case_upstream_suites.test_prereg_suite,
    # daily-maintenance round (2026-11-09, v5.260): T33 grounding
    # oracles, T27 decision primitives, T36 copy curriculum, DPO
    # trainer, decision head, first-k-dense MoE layout. All plain
    # zero-argument functions: no pytest, no fixtures, no sockets, no
    # CUDA (32 sidecar functions total).
    case_upstream_suites.test_grounding_suite,
    case_upstream_suites.test_decision_suite,
    case_upstream_suites.test_copy_curriculum_suite,
    case_upstream_suites.test_dpo_suite,
    case_upstream_suites.test_decision_head_suite,
    case_upstream_suites.test_first_k_dense_suite,
    # limitations round (2026-11-09): LFM2 gated short-conv pins,
    # benchmark verification-tier registry, RLCD outcome loop, and the
    # agent SFT data pipeline.
    case_upstream_suites.test_gated_conv_suite,
    case_upstream_suites.test_artifact_tiers_suite,
    case_upstream_suites.test_decision_data_suite,
    case_upstream_suites.test_finetune_data_suite,
    # daily-maintenance round (2026-11-10, v5.263): T88 calibration
    # board, T85 cost-per-task, zh-TW data quality, v5.30 chat session,
    # agent-workflow plugin, decision-head integration (31 sidecar
    # functions). The fold surfaced and fixed two Windows platform bugs:
    # LF-pinned provenance digests vs CRLF worktrees (sha256_text_file)
    # and backslash input keys in build_board (now as_posix).
    case_upstream_suites.test_calibration_board_suite,
    case_upstream_suites.test_cost_per_task_suite,
    case_upstream_suites.test_data_quality_suite,
    case_upstream_suites.test_chat_suite,
    case_upstream_suites.test_agent_workflow_suite,
    case_upstream_suites.test_decision_head_integration_suite,
    # limitations round (2026-11-10): abstention rewards, base-gap eval,
    # n-gram decontamination, teacher-answer filtering.
    case_upstream_suites.test_abstain_suite,
    case_upstream_suites.test_base_gap_suite,
    case_upstream_suites.test_decontam_suite,
    case_upstream_suites.test_distill_filter_suite,
    # daily-maintenance round (2026-11-11, v5.264): T21 chat-tuned
    # summary, CSA (7 pins incl. committed A/B slice), T11 DSA oracle,
    # T13 disagg module, T18 disagg Pareto, multi-env oracles, file
    # long-horizon env. All plain zero-argument functions: no pytest,
    # no fixtures, no sockets, no CUDA (22 sidecar functions total).
    case_upstream_suites.test_chat_tuned_suite,
    case_upstream_suites.test_csa_suite,
    case_upstream_suites.test_dsa_suite,
    case_upstream_suites.test_disagg_suite,
    case_upstream_suites.test_disagg_pareto_suite,
    case_upstream_suites.test_envs_suite,
    case_upstream_suites.test_file_env_suite,
    # v5.268 own 0.3B base: JAX pretraining path (numpy parts always,
    # jax parts where jax is installed)
    case_upstream_suites.test_jax_pretrain_suite,
    # limitations round (2026-11-11): T145 chunked-CE pins and T130 CPT
    # plan/cost/mixture/prereg pins. Pytest shims in the sidecars;
    # parametrized rows iterated by the wrappers (12 sidecar functions
    # total).
    case_upstream_suites.test_cpt_chunked_ce_suite,
    case_upstream_suites.test_cpt_plan_suite,
    # daily-maintenance round (2026-11-14): agent harness, three-modes
    # benchmark, GRPO length penalty, GRPO U1 and D4 agent-trajectory
    # distillation. The first four are plain zero-argument functions;
    # test_distill_agent carries the in-file raises shim and explicit
    # UTF-8 JSONL reads (23 sidecar functions total).
    case_upstream_suites.test_harness_suite,
    case_upstream_suites.test_benchmark_suite,
    case_upstream_suites.test_grpo_length_suite,
    case_upstream_suites.test_grpo_u1_suite,
    case_upstream_suites.test_distill_agent_suite,
    # daily-maintenance round (2026-11-17): v5.23 agent layer, SWE task
    # gates, SWE agent RL, tool-call recovery, deep harness wiring. All
    # plain zero-argument functions: no pytest, no fixtures, no sockets,
    # no CUDA (28 sidecar functions total).
    case_upstream_suites.test_agent_suite,
    case_upstream_suites.test_swe_bench_suite,
    case_upstream_suites.test_swe_agent_rl_suite,
    case_upstream_suites.test_tool_recovery_suite,
    case_upstream_suites.test_harness_deep_suite,
    # limitations round (2026-11-17): T140 fused chunked output head +
    # CE, T134 route-B CPT pilot (mixture fetch/plan/write, train loop,
    # gap table). In-file pytest shims; parametrized rows hoisted to
    # module level and iterated by the wrappers (16 sidecar functions
    # total).
    case_upstream_suites.test_chunked_ce_suite,
    case_upstream_suites.test_cpt_pilot_suite,
    # daily-maintenance round (2026-11-21): T12 attn-res oracles,
    # longctx needle probes, T39 grounded replay, T35 RLCD head,
    # v5.42 mini-bench harness. All plain zero-argument functions —
    # no pytest, no fixtures, no sockets, no CUDA (9 sidecar functions
    # total).
    case_upstream_suites.test_attn_res_suite,
    case_upstream_suites.test_longctx_suite,
    case_upstream_suites.test_grounded_replay_suite,
    case_upstream_suites.test_rlcd_head_suite,
    case_upstream_suites.test_mini_bench_suite,
    # limitations round (2026-11-21): T117 16x CSA curriculum, T95
    # round-3 compressor + relu2 option, D3 student SFT on teacher
    # answers (in-file pytest shim; tmp_path via TemporaryDirectory;
    # tokenizers CLI test self-skips). 11 sidecar functions total.
    case_upstream_suites.test_csa_learned_16x_suite,
    case_upstream_suites.test_csa_learned_r3_suite,
    case_upstream_suites.test_distill_sft_suite,
    # daily-maintenance round (2026-11-22): OS6 MoE config table, T121
    # API-teacher distillation, T106 gpt-oss clamped SwiGLU. 14 sidecar
    # functions total, ~5.6 s combined.
    case_upstream_suites.test_moe_config_table_suite,
    case_upstream_suites.test_api_distill_suite,
    case_upstream_suites.test_clamped_swiglu_suite,
    # Phase 3 Agentic Index: fixed weights, strict provenance,
    # schema-fixture boundary and byte-for-byte CLI --check.
    case_agentic_index.test_agentic_index_suite,
    # limitations round (2026-11-22): T110 option matrix as a documented
    # smoke subset (full 465-combo matrix stays in pytest), T40
    # calibrated prefetcher at states=20 smoke sizes.
    case_upstream_suites.test_option_matrix_suite,
    case_upstream_suites.test_calibrated_prefetcher_suite,
    # Native candidate rows -> reproducible component descriptors;
    # scripted oracle/self-check artifacts remain ineligible.
    case_agentic_adapters.test_agentic_adapters_suite,
    # Route A: fresh, eval-disjoint four-protocol teacher trajectories;
    # only verified, quality-filtered and decontaminated steps reach SFT.
    case_agentic_distill.test_agentic_distill_suite,
    # 2026-10-10 review-plan closure oracles: MLA vs HCA contrast,
    # NVFP4 QAT end-to-end training, batched MTP acceptance telemetry,
    # and true-parallel swarm delegate_all.
    case_review_closure.test_review_closure_suite,
    # review-plan closure (2026-11-23): the B1-1 IndexShare shared
    # indexer, the B1-5 --mla-every sweep plumbing + bitwise gate, and
    # the K3 block-order pins — the last review-plan mechanisms whose
    # oracles sat in the EXEMPT backlog (wrappers in case_review_folds).
    case_review_folds.test_indexer_share_suite,
    case_review_folds.test_mla_every_suite,
    case_review_folds.test_k3_block_suite,
    # P2 (2026-11-23): verified-outcome confidence recalibration —
    # the CALIBRATION.md shift gap (AUROC 0.545) attacked with the
    # verified-decision signal instead of input-side OOD tricks.
    case_outcome_calibration.test_outcome_calibration_suite,
    # roadmap 2026Q4-v2 improvement 5 (2026-11-24): decode-strategy
    # layer oracle (the use_mtp x thinking_budget exclusion moved to
    # inference/decode_strategy.py; default path bit-identical).
    case_upstream_suites.test_decode_strategy_suite,
    # limitations round (2026-11-26): T137 KDA kimi-k3-style layer
    # oracles (full fold, 12 parametrized cases, ~0.8 s) and the T17
    # stage-B checkpoint eval (checkpoint uncommitted -> the loud-SKIP
    # contract and the agent-stack import chain are what the gate pins).
    case_upstream_suites.test_kda_k3_style_suite,
    case_upstream_suites.test_v5_stage_b_suite,
    # daily-maintenance round (2026-11-27): four more zero-flag sidecars
    # folded — T30 calibrated router, T93/T94 learned CSA compressors and
    # the T23 KV-cache compressor (~24 s combined on CPU).
    case_upstream_suites.test_calibrated_router_suite,
    case_upstream_suites.test_csa_learned_suite,
    case_upstream_suites.test_csa_learned_h64_suite,
    case_upstream_suites.test_kv_compress_suite,
    # limitations round (2026-11-27): T15 stage-A real-model oracles
    # (attn-res bitwise gate, sparse_top_k decode oracle, toy-checkpoint
    # agent-loop smoke) and the T34 task grammar table/env agreement.
    case_upstream_suites.test_v5_stage_a_suite,
    case_upstream_suites.test_task_grammar_suite,
    # daily-maintenance round (2026-11-28): four harness-plugin smoke
    # sidecars folded — T54 niche (MCP/tmux/everything), T56
    # blender/omi, T57 benchmark+report, T61 voice/UI/drive
    # (~3.2 s combined on CPU).
    case_upstream_suites.test_v112_niche_suite,
    case_upstream_suites.test_v114_blender_omi_suite,
    case_upstream_suites.test_v115_benchmark_suite,
    case_upstream_suites.test_v119_voice_ui_drive_suite,
    # limitations round (2026-11-28): T48 code-sandbox plugin and T59
    # leader-worker swarm plugin smoke oracles (~0.06 s combined).
    case_upstream_suites.test_v16_code_suite,
    case_upstream_suites.test_v117_swarm_suite,
    # daily-maintenance round (2026-11-29): four more harness-plugin
    # sidecars folded — T51 common batch 1, T55 video/audio, T60
    # robot/SLAM/vision, T63 science plugins (~12.2 s cold combined).
    # test_v14_qwen stays EXEMPT per the 2026-11-28 triage (real 0.6B
    # load on hosts with a qwen/ checkout; pure loud-SKIP otherwise).
    case_upstream_suites.test_v19_common_suite,
    case_upstream_suites.test_v113_media_suite,
    case_upstream_suites.test_v118_robot_slam_vision_suite,
    case_upstream_suites.test_v121_science_suite,
    # daily-maintenance round (2026-11-30): four more harness-plugin
    # sidecars folded — T47 math augmentation, T53 office plugins,
    # T62 DNA analysis, T64 crypto/cloud plugins (~7 s cold combined).
    case_upstream_suites.test_v15_math_suite,
    case_upstream_suites.test_v111_office_suite,
    case_upstream_suites.test_v120_dna_suite,
    case_upstream_suites.test_v122_crypto_cloud_suite,
    # limitations round (2026-11-30): T58 robot control (mock mode +
    # TrustGate gating) and T49 IC design/verification plugins
    # (~8 s cold combined, no fixtures, no network).
    case_upstream_suites.test_v116_robot_suite,
    case_upstream_suites.test_v17_ic_suite,
    # daily-maintenance round (2026-12-01): four more harness-plugin
    # sidecars folded — T50 agent plugins, T51 extended plugins,
    # T165 spatial plugin (stub server), T105 light MTP head
    # (~10.5 s cold combined).
    case_upstream_suites.test_v18_agent_plugins_suite,
    case_upstream_suites.test_v19_extended_suite,
    case_upstream_suites.test_v123_spatial_suite,
    case_upstream_suites.test_mtp_light_suite,
    # limitations round (2026-12-01): T109 cross-layer KV sharing and
    # T116 quantile balancing MoE routing (~13 s cold combined, no
    # fixtures, no network).
    case_upstream_suites.test_kv_share_suite,
    case_upstream_suites.test_quantile_balancing_suite,
    # daily-maintenance round (2026-12-02): five more sidecars folded —
    # T107 NoPE temperature, T108 p-RoPE+K=V, T115 MOPD, T128 per-layer
    # embeddings, v5.41 LM DecisionHead (~4.7 s cold combined).
    case_upstream_suites.test_nope_temperature_suite,
    case_upstream_suites.test_global_prope_kv_suite,
    case_upstream_suites.test_mopd_suite,
    case_upstream_suites.test_ple_suite,
    case_upstream_suites.test_lm_decision_head_suite,
    # limitations round (2026-12-02): T125 LB4 cross-tokenizer logit
    # KD, folded with the TokenShard/KDShard memmap close() fix it
    # needed on Windows (~5 s cold + one torch import).
    case_upstream_suites.test_logit_kd_suite,
    case_upstream_suites.test_director_plan_suite,
    case_upstream_suites.test_local_artifact_tools_suite,
    # daily-maintenance round (2026-12-09): five more sidecars folded —
    # T37 continuous Noul, T38 TrustGate, v5.42 TrustGate v2, T52
    # GitHub/PG plugins, T84 probe_api mock endpoint (~14 s cold
    # combined).
    case_upstream_suites.test_noul_continuous_suite,
    case_upstream_suites.test_trust_gate_suite,
    case_upstream_suites.test_trust_gate_v2_suite,
    case_upstream_suites.test_v110_github_pg_suite,
    case_upstream_suites.test_probe_api_suite,
    # limitations round (2026-12-09): T86 TrustGate CLARIFY oracles and
    # T114 zh-TW tokenizer coverage report (~2 s cold combined, no
    # fixtures, no network).
    case_upstream_suites.test_trust_gate_clarify_suite,
    case_upstream_suites.test_zh_tokenizer_coverage_suite,
    # 2026-12-31 (v5.302; implemented 2026-12-10, carried over the
    # v5.294-v5.301 upstream rounds): five sidecar folds + gate hardening
    case_upstream_suites.test_selfgen_meta_suite,
    case_upstream_suites.test_quant_calib_suite,
    case_upstream_suites.test_mimo_hybrid_suite,
    case_upstream_suites.test_swarm_parallel_suite,
    case_upstream_suites.test_smebu_sandwich_suite,
    # 2026-12-31 limitations round: pytest-shaped backlog folds via the
    # shared _pytest_shim (which gained a scalar approx for toy_bpe)
    case_upstream_suites.test_toy_bpe_suite,
    case_upstream_suites.test_kda_subchunk_suite,
    case_upstream_suites.test_lm_harness_generation_suite,
    case_upstream_suites.test_swe_sandbox_infra_loud,
    case_upstream_suites.test_pytest_shim,
    case_upstream_suites.test_sidecar_coverage_guard,
]

# CI thread guard (2026-10-13): PR #16's full-suite probe passes with
# threads pinned to 2; PR #15 preserves this setting and test order.
# The observed py3.11 failure was a distillation-loss assertion, not a
# confirmed resource exhaustion (see docs/PR16_CI_RESOLUTION.md).
# Pin on CI only; local runs keep machine defaults.
if os.environ.get("GITHUB_ACTIONS") == "true":
    import torch as _torch
    _torch.set_num_threads(2)


def main():
    if "--list" in sys.argv[1:]:
        # v5.153 probe: print the registered test count and exit without
        # running anything. Gives automation (and the daily-maintenance
        # gate) a fast smoke check of the mandated `python -m ...` entry
        # point without paying for the full suite.
        print(f"TESTS={len(TESTS)}")
        # v5.201: also surface the version pair, so the same probe shows
        # model_name vs changelog-head drift in one shot instead of
        # needing a second command (the drift has recurred: v5.49->v5.109,
        # v5.134->v5.152, both caught by hand).
        import re as _re
        # v5.236: model_name is built from helioslm_v5/version.py.
        from helioslm_v5.configs.config_v5 import HeliosLMv5Config
        _model = HeliosLMv5Config(size="lite").model_name
        _ch = (_REPO_ROOT / "helioslm_v5" / "CHANGELOG.md") \
            .read_text(encoding="utf-8")
        _h = _re.search(r"^## v(\d+\.\d+)", _ch, _re.M)
        print(f"MODEL={_model}")
        print(f"CHANGELOG=v{_h.group(1) if _h else 'UNKNOWN'}")
        sys.exit(0)
    from helioslm_v5.version import __version__
    print(f"HeliosLM v{__version__} Test Suite (lite config, CPU)")
    print("=" * 72)
    for t in TESTS:
        try:
            t()
        except Exception:
            _fail(t.__name__)
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print("=" * 72)
    print(f"SUMMARY: {n_ok}/{len(RESULTS)} PASS")
    for name, ok in RESULTS:
        if not ok:
            print(f"  FAILED: {name}")
    # v5.277 exit-code fix (2026-11-27): suite wrappers emit nested
    # _pass rows, so a fully green run has len(RESULTS) > len(TESTS)
    # (review_closure: 5 rows / 1 entry; agentic_adapters: 5 rows / 1
    # entry via its four sub-suite calls — surplus +8 at TESTS=232).
    # The old `n_ok == len(RESULTS) == len(TESTS)` chain therefore
    # exited 1 even when every row passed. Require every recorded row
    # green and at least one row per registered test instead.
    sys.exit(0 if n_ok == len(RESULTS) >= len(TESTS) else 1)


if __name__ == "__main__":
    main()
