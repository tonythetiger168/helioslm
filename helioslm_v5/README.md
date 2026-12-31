# HeliosLM v5.302 - DeepSeek/K3-Style Architecture

v5.302 (2026-12-31; implemented 2026-12-10, carried over the upstream
native-model week v5.294-v5.300 and the v5.301 README-appendix round):
five more sidecars folded into the mandated daily gate
(test_selfgen_meta/T41 RSI routes 2/6, test_quant_calib/v5.42 Phase 2.3
calibration × quant cross oracles, test_mimo_hybrid/T96 MiMo-style
sliding/global interleave + learnable attention sink,
test_swarm_parallel/T80 true parallel swarm delegation,
test_smebu_sandwich/T111 SMEBU expert-bias + depth-scaled sandwich
norm; 170 folded / 57 exempt, ~60 s cold combined on CPU). test_toy_bpe
and test_kda_subchunk stay EXEMPT (import pytest with no in-file shim);
test_multiseed and test_midtrain stay EXEMPT (subprocess runs of repo
scripts). Gate hardening: the five pytest-style native sidecars share
tests/_pytest_shim.py (loud importorskip, MonkeyPatch with undo);
test_director_plan carries the in-file shim (upstream's #341 fold
imported bare pytest, which the pytest-less daily gate cannot import);
SweMacroEnv._outcome / swe_bench._verify retry a sandbox timeout
(rc 124) once, raise loudly on genuine infra codes (126/127), and
treat a persistent 124 as a real hang = legitimate task failure
(swe/12-binary-search's untouched repo loops forever by design);
examples/native_pretrain.py --max-hours honors sub-tick budgets on
coarse monotonic clocks (measured: consecutive time.monotonic() calls
can return the same value on Windows); test_pretrain_pilot /
test_decontam subprocess envs pass SystemRoot/WINDIR through and retry
once on the intermittent WinError 10106 Winsock provider-init flake;
the decontam/package-tiers suite messages report the real run count
now that tokenizers (0.23.3) is installed. The native-model week and
the v5.301 README appendix have their own CHANGELOG entries.
v5.292 (2026-12-09): five more sidecars folded into the mandated daily
gate (test_noul_continuous/T37, test_trust_gate/T38,
test_trust_gate_v2/v5.42, test_v110_github_pg/T52, test_probe_api/T84;
155 folded / 63 exempt, TESTS 269, ~14 s cold combined on CPU).
test_v533_mid stays EXEMPT per the v5.274 discipline (~46 s cold
building a real 360M mid-model forward); test_v13_mid_model stays
EXEMPT per the test_v14_qwen precedent (loud-SKIP without a mid
checkpoint, real load with one). The 2026-12-02..08 upstream week
(v5.286-v5.291: term_bench generator v2, official release package +
signed publish workflow, swe_gen trajectories, eval comparison audit)
has its own CHANGELOG entries.
v5.285 (2026-12-02): five more sidecars folded into the mandated daily
gate (test_nope_temperature/T107, test_global_prope_kv/T108,
test_mopd/T115, test_ple/T128, test_lm_decision_head/v5.41; 145 folded /
68 exempt, TESTS 261, ~4.7 s cold combined on CPU). test_logit_kd was
evaluated and stays EXEMPT (np.memmap train.bin trips a Windows
file-lock on tempdir teardown — same class as the hsh_presets fix). The
entry also records the 2026-12-01 T109/T116 fold (TESTS 254 -> 256)
that landed without a CHANGELOG entry.
v5.284 (2026-12-01): procedural term_bench training tasks (#328) — 17
verified task families with randomized names/data/phrasing;
build_dataset(heldout="all", n_term_gen=N) holds out all 50 eval tasks
and replays N generated tasks instead. Default manifests unchanged.
v5.283 (2026-12-01): four more harness-plugin sidecars folded into the
mandated daily gate (test_v18_agent_plugins/T50, test_v19_extended/T51,
test_v123_spatial/T165, test_mtp_light/T105; 138 folded / 75 exempt,
TESTS 254, ~10.5 s cold combined on CPU). test_toy_bpe and the
test_kda_chunked/test_kda_subchunk pair were evaluated and stay EXEMPT
(pytest-shaped: parametrize/raises; the gate runs no pytest shims). The
entry also records the 2026-11-30 T58/T49 fold (TESTS 248 -> 250) that
landed without a CHANGELOG entry.
v5.282 (2026-11-30): harness SFT held-out split for clean T2 scoring
(#327) — build_dataset(heldout=True) keeps every 5th term_bench task
and the five scripted long_horizon scenarios out of all training rows,
so the T3 terminal/long_horizon scores no longer measure recall of
training tasks.
v5.281 (2026-11-30): four more harness-plugin sidecars folded into the
mandated daily gate (test_v15_math/T47, test_v111_office/T53,
test_v120_dna/T62, test_v122_crypto_cloud/T64; 132 folded / 81 exempt,
TESTS 248, ~7 s cold combined on CPU, the T53 office round-trip writes
dominating at ~4.0 s).
v5.280 (2026-11-29): four more harness-plugin sidecars folded into the
mandated daily gate (test_v19_common/T51, test_v113_media/T55,
test_v118_robot_slam_vision/T60, test_v121_science/T63; 128 folded /
85 exempt, TESTS 244, ~12.2 s cold combined on CPU). test_v14_qwen was
evaluated and stays EXEMPT per the 2026-11-28 triage (real 0.6B model
load on hosts with a qwen/ checkout). The entry also records the
2026-11-28 T48/T59 fold (TESTS 238 -> 240) that landed without a
CHANGELOG entry.
v5.279 (2026-11-28): web UI fixes (#324) — v2 LocalHeliosBackend can
actually load a repo checkpoint now (correct config import, repo-root
sys.path, strict=True with in-stream error reporting), and the legacy
v1 UI binds loopback-only with the same Host/Origin checks as v2.
v5.278 (2026-11-28): four harness-plugin smoke sidecars folded into
the mandated daily gate (test_v112_niche/T54, test_v114_blender_omi/T56,
test_v115_benchmark/T57, test_v119_voice_ui_drive/T61; 122 folded /
91 exempt, TESTS 238, ~3.2 s combined on CPU). The entry also records
the four 2026-11-27 interim merges that landed without a CHANGELOG
entry (#320, #321, the T15/T34 fold, #322).
v5.277 (2026-11-27): four more zero-fixture sidecars folded into the
mandated daily gate (test_calibrated_router/T30, test_csa_learned/T93,
test_csa_learned_h64/T94, test_kv_compress/T23; 116 folded / 97 exempt,
TESTS 232, ~27 s combined on CPU). Also fixes the gate's exit code for
nested _pass rows (a fully green run exits 0 again), the tbench adapter
fixture's CRLF byte inflation on Windows (write_bytes), and the
terminal-eval sandbox PATH (git lives in /mingw64/bin, outside the
pinned /usr/bin set).
v5.275 (2026-11-23): CHANGELOG catch-up for #285-#294 (Agentic
Index contract and adapters, outcome calibration, review-plan closure
oracles); no code change.
v5.274 (2026-11-22): three more sidecar suites folded into the mandated
daily gate (OS6 MoE configuration table, T121 API-teacher distillation,
T106 gpt-oss clamped SwiGLU; 104 folded / 108 exempt, TESTS 216). All
three are plain zero-argument functions; none needed pytest shims
(combined ~5.6 s, gate budget untouched). test_calibrated_prefetcher
was triaged and stays exempt for now (its stable/chaos arms run real
training loops, ~47 s — same discipline as test_option_matrix).
v5.273 (2026-11-21): five more sidecar suites folded into the mandated
daily gate (T12 attention-residual oracles, long-context needle probes,
T39 grounded replay, T35 RLCD head, v5.42 mini-bench harness; 98 folded
/ 114 exempt, TESTS 209). All five are plain zero-argument functions;
none needed pytest shims. test_option_matrix was triaged and stays
exempt for now (its 465-combo pairwise matrix runs ~157 s, too slow
for the mandated gate).
v5.271 (2026-11-17): five more sidecar suites folded into the mandated
daily gate (v5.23 agent layer, SWE task gates, SWE agent RL, tool-call
recovery, deep harness wiring; 91 folded / 121 exempt, TESTS 202). All
five are plain zero-argument functions; none needed pytest shims.
test_term_bench was triaged and stays exempt (binds 127.0.0.1).
v5.269 (2026-11-14): five more sidecar suites folded into the mandated
daily gate (agent harness, three-modes benchmark, GRPO length penalty,
GRPO U1, D4 agent-trajectory distillation; 86 folded / 126 exempt,
TESTS 197). test_distill_agent gained the in-file pytest raises shim
and explicit UTF-8 JSONL reads (Windows cp950 fix). Same-day repair of
the upstream v5.268 fold: test_jax_pretrain.py carries the in-file
pytest shim (raises/approx/importorskip) so the gate runs without
pytest, and its wrapper gc.collect()s before temp-dir cleanup to
release np.memmap shard handles (Windows WinError 32).
v5.265 (2026-11-11): the OpenTitan bug-fix bench records each answer's
failure stage and scoring time, and `ot_bugfix_run.py report` writes a
per-task CSV (baseline for the H4 repair run).
v5.264 (2026-11-11): seven more sidecar suites folded into the mandated
daily gate (chat-tuned packaging, CSA, DSA, disaggregated serving and its
Pareto sweep, training envs, file-env; 78 folded / 133 exempt, TESTS
189). All seven folded suites were verified standalone before wrapping;
none needed pytest shims.
v5.263 (2026-11-10): six more sidecar suites folded into the mandated
daily gate (T88 calibration board, T85 cost-per-completed-task, zh-TW
data quality, v5.30 chat session, agent-workflow plugin, decision-head
integration; 67 folded / 144 exempt). The fold surfaced and fixed two
Windows platform bugs: the pinned provenance digests were LF-computed
so CRLF worktrees faked "input drifted" (new sha256_text_file helper,
LF-normalized, text artifacts only — the .pt checkpoint digest stays
byte-exact), and build_board keyed inputs with platform path
separators (now as_posix).
v5.260 (2026-11-09): six more sidecar suites folded into the mandated
daily gate (T33 grounding oracles, T27 typed decision primitives, T36
copy curriculum, DPO trainer oracles, learned decision head,
first-k-dense MoE layout; 57 folded / 154 exempt).
v5.258 (2026-11-08): five more sidecar suites folded into the mandated
daily gate (oracle-answer guard, tri-mode think + experience store,
thinking budget, three-modes oracles, skill-docs validator; 49 folded /
162 exempt).
v5.255 (2026-11-07): four more sidecar suites folded into the mandated
daily gate (checkpoint merging incl. the merge_checkpoints CLI, the MHC
stack and its Sinkhorn variant, byte-level BPE; 41 folded / 170
exempt).
v5.251 (2026-11-06): four more sidecar suites folded into the mandated
daily gate (teacher licence audit, pretrain pilot, review regressions,
cloudflare bundles; 34 folded / 176 exempt after merging upstream's
mlx_mac and serving folds), the v5.236 harness-move
import fix in `case_harness_repair`, Windows UTF-8 / memmap fixes
in the cloudflare and pilot tests, and a pytest-free / UTF-8 repair
of the upstream mlx_mac suite.
v5.225 (2026-11-02): six more pytest-only sidecar suites folded into
the mandated daily gate (drift-guarded wrappers in
`tests/case_upstream_suites.py`), plus a coverage meta-guard that fails
loudly the day any `tests/test_*.py` file is neither folded nor
explicitly exempted; `model_name` recalibrated from the v5.201 drift.
v5.201 (2026-10-29): `package_hf.py --quants` / `--chat` for packaging
instruction-tuned models (per-tier quants, GGUF chat template kept).
v5.197 (2026-10-29): `--list` reports the MODEL/CHANGELOG version pair;
README quick-start test count repaired and locked to the registry.
v5.196 (2026-10-29): tier packages from a Hugging Face checkpoint
(`examples/package_hf.py`, llama.cpp converts), for the route-B pilot.

v5.188 (2026-10-28): Cloudflare download bundles per GPU-memory tier
(R2 zips + a static download page; links never point at GitHub).

v5.174 (2026-10-26): the KDA layer compiles without `as_subclass` graph
breaks.

v5.165 (2026-10-26): RoPE and the MoE expert-load count compile without
host-sync graph breaks (dense pilot: none left).

v5.163 (2026-10-26): `examples/pilot_100m.py --kda-kernel` defaults to
`fla` (falls back to the torch kernel off CUDA or without fla).
v5.162 (2026-10-26): MoE shared-expert outputs are cast to the routed
output's dtype before the add, so torch 2.8's inductor no longer fuses a
mixed-dtype addmm (`--compile` on the MoE pilot, CUDA).
v5.161 (2026-10-26): `get_adaptive_batch_size` / `fit_micro_batch` (pilot
`--auto-batch`: halve the micro-batch on CUDA OOM, same tokens per step)
and `safe_grouped_matmul` (grouped expert matmul with an order-keeping
fallback for torch without `F.grouped_mm`).
v5.160 (2026-10-26): `hybrid_attention.kernel="fla"` (pilot `--kda-kernel
fla`) runs the k3 KDA chunked forward through flash-linear-attention's
`chunk_kda` on CUDA (28-48x faster forward + backward on an A5000).
v5.159 (2026-10-26): the MoE layer enters the caller's autocast again
after the eager dispatch, so `--compile` with bf16 works on CUDA.
v5.158 (2026-10-26): the MoE dispatch paths run eagerly under
torch.compile (`torch.compiler.disable`), so `--compile` works on MoE.
v5.157 (2026-10-26): `hybrid_attention.recompute` (pilot `--kda-recompute`)
recomputes the chunked KDA recurrence in the backward pass: 41% less saved
for backward on the k3_llamacpp pilot, same gradients.
v5.156 (2026-10-26): `moe.dispatch="grouped"` runs the batched GEMMs on a
torch without `F.grouped_mm` (before 2.10) instead of failing.
v5.155 (2026-10-26): the daily TESTS gate now covers v5.154's
pytest-only sidecar suites (TW2 zh-TW corpus, offline API accounting)
via drift-guarded wrappers; `test_api_accounting.py` runs without
pytest; `test_zhtw_corpus.py` reads UTF-8 explicitly (cp950 Windows fix).
v5.153 (2026-10-25): repaired `python -m helioslm_v5.tests.test_v5` and
added a `--list` probe to the test suite entry point. v5.132 (2026-10-24): Windows test_sandbox_limits repair, CI LF guard,
version-drift lock. v5.110 (2026-10-23): Windows checkout repairs — repo-wide LF policy
(.gitattributes), sandbox python3 PATH resolution and timeout
process-tree kill in `eval/term_bench.py`, base64 patch transport in
`eval/swe_bench.py`, plus UTF-8/tolerance test fixes. See CHANGELOG.md.

Reference LLM implementation with DeepSeek-V3-style efficiency techniques.
All modules below are implemented and exercised by a CPU test suite with
numerical assertions (see Quick Start). v5.1 followed a full code review:
every module was rewritten so that the behavior below is what the code
actually does — unsupported performance claims have been removed. v5.2
builds on that baseline: MLA weight absorption (the real KV-cache saving),
true GPTQ Hessian error compensation, batched MTP speculative decoding and
batched engine decode steps, and a bounded sliding-window audio memory.
v5.3 is a fix release on the v5.2 code review: absorbed-mode left-padding
NaN, GPTQ fp16/bf16 forward, GPTQ calibration-path device handling, and a
repaired AWQ calibration path (see Quantization). v5.4 is a robustness fix
release: packed-sequence cross-document attention isolation, strict MTP
sampling verification, engine edge-case cleanup (max_new_tokens=0, failed
requests), and input validation that fails loudly instead of silently
misbehaving (see CHANGELOG). v5.5 is a feature release aligned with
Kimi-K3-class architecture mechanisms: hybrid linear attention, LatentMoE,
quantile balancing, cross-layer attention residuals, and SiTU-GLU (see
CHANGELOG; unit suite now 44 tests).

## v5.49 (2026-10-12): 1M-Context Position-Encoding Stress + Qwen Guard Re-land
Maintenance round on the merged remote line (IndexShare PR #11, case-module
test split, leak-budget suite), each oracle-tested in `tests/test_v5.py`:
- **YaRN factor-512 position-encoding stress**
  (`tests/case_rope_cache.py::test_yarn_longctx_position_stress`): 2048 ->
  2^20 (= 1,048,576, the Kimi K3 / GPT-6 Astra context class). A real 1M
  forward is CPU-infeasible, so this stresses what breaks first — the
  position encoding: (1) inv_freq matches an independent fp64
  re-derivation of the NTK-by-parts law; (2) the lazy fp32 table is
  finite and mscale-bounded at 2^20-1; (3) measured fp32 table error
  7.6e-3 vs an fp64 reference (the honest fp32 angle-quantization floor,
  threshold 1e-2 with the measured number reported); (4) fp64 rotation
  composition R(p)∘R(q) == R(p+q) at 1M indices (5.6e-17); (5) 24-token
  prompt at position indices [2^20-24, 2^20) yields finite, bitwise-
  deterministic logits end-to-end. Provenance note: a first draft of
  this test was written 2026-10-11 but lost uncommitted during a
  baseline re-sync; this is a verified rewrite.
- **QwenModelPlugin ImportError guard re-land** (`harness/harness_plugins.py`):
  commit 874dd51's "pre-land PR #8 conflict resolution" silently dropped
  the v5.48 guard, so `ctx.use(QwenModelPlugin())` raised
  ModuleNotFoundError (transformers absent in the CPU env) instead of
  following the T46 SKIP contract — test_v14 red on main. Guard
  restored with a loud provenance comment.

## v5.48 (2026-10-10): Harness Plugin Repair Round — Falsy Memory Store, SQLite Conn Policy, FS Escape, Dedup
Maintenance round on the merged remote line (remote v1.9 batches had
landed duplicate plugin classes on main), each oracle-tested in
`tests/test_v5.py` (`test_harness_memory_sqlite_fs_repair`):
- **MemoryPlugin falsy-store trap** (`harness/harness_plugins.py`):
  `if store:` is always False for a freshly built `ExperienceStore`
  (it defines `__len__`, so an empty store is falsy — the T25 trap
  think.py itself documents), so remember/recall silently no-op'd.
  Now an explicit `is not None` check, same discipline as
  `ThinkSession.__init__`.
- **SQLitePlugin connection policy**: one persistent connection for
  `:memory:` (a per-call connect() hands every statement a fresh empty
  db — T51's create-then-insert died with "no such table"), short-lived
  connections for file dbs (a lingering connection holds a Windows
  file lock and tempfile cleanup dies with WinError 32). The dedup'd
  single definition keeps c28c601's tuple-rows `query` plus an
  `execute` write-convenience (0451ef3's name); SELECT via `execute`
  returns a loud error dict.
- **FilesystemPlugin escape fix**: the raw `full.startswith(root)`
  check never fired for `../x` (the joined string still starts with
  the root prefix). Paths are realpath-normalized BEFORE the prefix
  check, which also rejects sibling dirs sharing the root's name.
- **Duplicate-class dedup (loud record)**: the two remote v1.9 batches
  each added same-named classes; the later definitions shadowed the
  earlier ones. Single surviving definitions now: SQLitePlugin,
  SearchPlugin (merged to register BOTH `search.query` local corpus
  and `search.web` DuckDuckGo scrape), ExcelPlugin (supports both
  `write(path, rows)` and `write(rows)` conventions, `.csv` always via
  the csv module, values round-trip uncoerced). REMOVED stubs left in
  place with comments. Remote modules now green: agent plugins 5/5,
  common 4/4, extended 5/5, office 4/4.
- **Six more remote-red modules repaired to green**: TmuxPlugin gains a
  `tmux.list_sessions` alias (T54); QwenModelPlugin degrades to the
  documented SKIP contract when transformers is not installed (T46);
  ICPlugin lint counts begin/end on word boundaries so a begin-free
  module isn't unbalanced by its own `endmodule` (T49); MathV2Plugin
  `fft_magnitudes` returns the full n-bin DFT spectrum (T58);
  test_v116_robot's stray-brace SyntaxError and test_v17_ic's fake-model
  branch order (UVM vs module) fixed; test_v120_dna's restriction
  expectation corrected to hand-verified 0-based [3, 12].
  Full regression: 68/68 modules PASS (baseline today: 62/68).

## v5.47 (2026-10-09): Regression Locks + Trust Pipeline Example + Stability Floor
Maintenance round on top of the merged remote line (RLCD verdicts,
helios-harness v5.45/v5.46, sparse-through-engine sweep), each
oracle-tested in `tests/test_v5.py`:
- **decision_head repair + regression lock** (`agent/decision_head.py`):
  commit 6d96cec's "noul fix" had duplicated the noul target branches
  into an IndentationError that reached main undetected — restored to
  the v5.36d semantics (None -> 0.5, yes/no via `_NOUL_IDX`, raw
  floats) and added a loud empty-records guard so the next corruption
  fails at the boundary with the real cause.
- **quant-calib → TrustGate end-to-end example**
  (`examples/quant_calib_trust_gate.py`): the v5.44 pipeline math wired
  into a runnable script — probe report in (honest "mechanics on an
  untrained model" banner), calibrated TrustGateV2 decision record out,
  widen-only band visible in the printed numbers.
- **Indexer distillation stability floor**
  (`examples/train_indexer_distill.py`): `stability_gate` + the
  `--stability-min` flag refuse to silently ship an indexer whose
  prefill top-k selection reshuffles past the caller's floor; the
  refusal names every offending layer. `stability_min` without the
  probe is a loud error, not a silent no-op.
- **helios-harness repairs** (`harness/harness_plugins.py`): the
  agent-module path is built with os.path (the forward-slash rsplit
  broke every plugin import on Windows) and a `finish` call is now
  terminal in the agent workflow (T44's `wf["final"]` was stuck at
  None); plus the `test_calibrated_prefetcher` import repair. Remote
  modules run green: harness 4/4, deep 4/4, workflow 2/2, prefetcher
  3/3.

## v5.44 (2026-10-08): Prefill Stability + Quant-Calib Pipeline + Async EnvGRPO
Three closures on top of the v5.43 + limitations-round tooling, each
oracle-tested in `tests/test_v5.py`:
- **Prefill sparse-stability probe** (`eval/sparse_stability.py`): the
  v5.43 decode-step probe extended to EVERY query position —
  `prefill_stability` scores per-position top-k Jaccard agreement under
  query-side Gaussian noise and reports per-position plus overall means
  (positions weighted equally). `examples/train_indexer_distill.py`
  gained `indexer_prefill_stability` and a `--stability-probe` flag that
  measures the indexer's mechanical stability before vs. after
  distillation (mechanical stability only — a stable-but-wrong indexer
  scores 1.0; quality stays the distill loss's job).
- **Quant-calib → TrustGate pipeline** (`eval/quant_calib.py`,
  `agent/trust_gate_v2.py`): `ece_drift_from_report` recomputes the ECE
  drift from the bf16/nvfp4 arms of a `compare_bf16_vs_nvfp4` report
  (never the report's possibly-stale embedded copy), and
  `trust_calibration_from_report` turns a probe report into a ready
  `TrustGateV2` calibration record under the v5.43 widen-only policy —
  a quantization that helped calibration never makes the gate more
  aggressive than its bf16 evidence. Partial reports fail loudly.
- **AsyncEnvGRPO** (`src/training/env_grpo.py`): the env-routed reward
  path on the v5.31 AsyncGRPO producer/consumer skeleton — worker
  threads produce (task, samples) groups, the learner scores them with
  `MultiEnvBatch.reward` and applies the SAME shared update math
  (`compute_rewards` bypassed, never reimplemented; asynchrony changes
  who produces samples and when, never the mathematics). Every metrics
  dict is env-tagged for per-env audit.

## v5.43 (2026-10-06): Env-Wired GRPO + Sparse Stability + Quant-Drift Gate
Three cross-module closures on top of the v5.42 tooling wave, each
oracle-tested in `tests/test_v5.py`:
- **MultiEnv GRPO end-to-end loop** (`src/training/env_grpo.py`): the
  wiring the v5.42 report left open — `MultiEnvBatch` produces tasks,
  `GRPOTrainer` samples G responses per task, envs score, and the SHARED
  update math consumes injected rewards (`_learn_from_samples` gained a
  `rewards=` injection point; `compute_rewards` is bypassed, never
  reimplemented). Per-env advantage normalization remains caller policy.
- **Learned-sparse top-k self-consistency probe**
  (`eval/sparse_stability.py`): mean pairwise Jaccard of the indexer's
  top-k token sets under repeated query-side Gaussian perturbation — the
  anti-shortcut stability metric for DSA-style sparse selection. Zero
  noise is the perfect-stability oracle; full selection (top_k == kv_len)
  is stable under any noise.
- **Quant-drift-aware trust gate** (`agent/trust_gate_v2.py`):
  `apply_quant_drift` merges an NVFP4 ECE drift from the v5.42
  quant-calib probe into a gate's calibration record under a declared
  WIDEN-ONLY policy (a lucky negative drift never sharpens the band).

## v5.42 (2026-10-06): Decision-Engine Tooling Wave
Phase 1.3 + Phase 2 + Phase 3 of the local-decision-engine plan in one
release, every piece oracle-tested with claims scoped to what the oracles
prove: DecisionHead-on-model integration (3/3, incl. the recorded finding
that the decision path bypasses lm_head), multi-env GRPO registry
(math/code/alignment-audit, 5/5), passkey long-context harness (5/5,
refuses silent rotary extrapolation), calibration x NVFP4 cross probe
(4/4, ECE exact on stubs), prefix-pool accounting ledger (3/3),
TrustGate v2 cost-sensitive calibrated abstention (5/5), and a
task-level JSONL mini-benchmark harness (3/3). GIF rendering held for
toolchain/output-quality reasons; launch draft carries a HOLD note.

## v5.41 (2026-10-06): Line Unification Merge
Merge of the two diverged lines after nine days of non-fast-forward: the
local maintenance line (v5.21 per-channel decay gate, v5.22-L NVFP4 QAT +
NoPE, learned lightning indexer) reunites with the calibration/RLCD line
(v5.23-v5.40b). Conflict resolutions: size-dependent linear-head config
kept alongside `per_channel_decay`; both version histories preserved (local
v5.22 carries a `-L` suffix); both sides' tests retained.

## v5.22-L (2026-09-21, second round, local line): Daily Improvement — NVFP4 QAT + NoPE

Two landscape-driven additions (2026-09-21 scan). **NVFP4 QAT target**
(`apply_qat(model, method="nvfp4")`): the FP4 training format the field
converged on in 2026 (E2M1 values in 16-wide blocks, FP8-E4M3 block
scales under a per-row fp32 scale — the verl/DeepSeek-V4-class recipe);
RTN error beats MXFP4 (0.078 vs 0.108 on Gaussian weights) and the STE
gradient is verified against the analytic dequantized-linear gradient.
**NoPE option** (`attention.nope`, default False = bit-identical): MLA
layers skip RoPE entirely — permutation-blind over the visible prefix
(verified: 8.9e-08 under a prefix swap vs 2.6e-02 with RoPE), the
Kimi-K3 direction; GDA layers were already position-free. Unit suite
62 → 64 tests. Full details: [CHANGELOG](CHANGELOG.md).

## v5.21 (2026-09-21, local line): Daily Improvement — KDA-Style Per-Channel Decay Gate

Landscape-driven (2026-09-21 scan): Kimi K3 (KDA at 3:1 interleave) and
GLM-5.3-Flash (34 KDA + 11 sparse MLA) both ship per-channel fine-grained
decay in their linear-attention layers. HeliosLM's hybrid stack now exposes
the same knob: `hybrid_attention.per_channel_decay` (default False keeps
the v5.5 per-head scalar gate bit-identical; True widens the gate to one
sigmoid per head per key channel so state rows forget at independent
rates). Mask semantics, packed document-boundary reset, and the m6
dtype-aware clamp are unchanged; MTP speculative rollback is verified
exact on top of the per-channel state. Enabling the flag on a
scalar-gate checkpoint fails loudly on shape mismatch (by design).
Unit suite 60 → 62 tests. Full details: [CHANGELOG](CHANGELOG.md).

## v5.10-v5.20 (2026-09-16 .. 2026-09-20): Roadmap #6 + ModularRSI Wave

This README fell behind the daily cadence between v5.9 and v5.21; the
authoritative per-version entries live in [CHANGELOG](CHANGELOG.md).
Headlines: CPU benchmark suite + fused quant kernels + eval loglikelihood
harness (v5.10-v5.11), batched prefill (v5.12), CPU-trained toy char
checkpoint (v5.13), multi-process DualPipe (v5.14), mmap disk-tier expert
store with bit-exact streaming oracle (v5.15), speculation break-even
instrumentation in the colibri-P3 schema (v5.16), standalone token-stream
scorer with A/B bootstrap CI (v5.17), content-addressed KV prefix pool
(roadmap #6 complete, v5.18), ModularRSI-style oracle-gated harness
evolver (v5.19), and Pareto-aware integration with cross-workload
adaptation (v5.20).

## v5.9 (2026-09-15): Daily Improvement Round 4 — Logit Soft-Capping, QK-Norm, Sliding Window, Final Logit Cap

Fourth daily round from the 2026-09-15 landscape scan (GLM-4.5/5.x and
Qwen3-class training-stability staples — QK-norm, Gemma-2/3-style
soft-capping — plus the sliding-window/sink efficiency direction shared
by Gemma 3, Qwen3 hybrid and the DeepSeek V4.1 Flash decode stack).
Unit suite 44 → 48 tests.

- **Attention logit soft-capping** (`config.attention.logit_soft_cap`):
  Gemma-2/3 & GLM-4.5 style `cap·tanh(score/cap)` applied after the
  softmax scale and before the causal/padding mask, in BOTH MLA cache
  modes (the expanded path drops to a manual score/softmax/weighted-sum
  pipeline when a cap is set — SDPA has no soft-cap hook). Verified: a
  tiny cap yields exactly-uniform attention (diff 5.8e-07 vs the
  mean-of-values reference), a huge cap matches the uncapped path
  (6.0e-08), absorbed/expanded agree under a cap (2.4e-07), cached
  decode == one-shot, adversarial 1e4-scaled inputs stay finite.
- **Per-head QK-norm** (`config.attention.qk_norm`): RMSNorm on q_nope
  (per head), q_rope (per head) and the shared k_rope BEFORE RoPE — the
  GLM-4.5 / Qwen3 / Gemma stability staple. Documented simplification:
  the nope-side K needs no extra norm (the shared latent c_kv is already
  RMSNormed via `norm_kv`, the DeepSeek-V3 design; a per-head K_nope
  norm cannot fold into the absorbed W_UK matmul). Verified: exact
  invariance to ×100 rescales of q_b_proj / k_rope_proj (upscale regime;
  the downscale regime is bounded by rms_norm_eps and documented), a
  no-norm control changes the output (diff 0.825), absorbed/expanded
  agree (3.0e-07), default off is bit-identical to v5.8.
- **Sliding-window attention + attention sinks**
  (`config.attention.sliding_window`, `sliding_window_sink`): a query at
  position p attends keys with position distance < W (StreamingLLM /
  Gemma-3 / Qwen3-hybrid style), plus the first S sink positions
  unconditionally. Absorbed decode slices GATHERED COPIES to the
  sink+window prefix — the cache is never modified (verified: cache
  still grows to L) and the decode matmul becomes O(W+S); prefill and
  the expanded mode apply the window through the mask. Verified:
  out-of-window perturbation leaks exactly 0.0, W ≥ L is bit-identical
  to full attention, sinks stay attendable from anywhere (d 8.7e-01),
  non-sink out-of-window keys stay exactly excluded, composes exactly
  with v5.8 sparse top-k (k ≥ windowed length → dense-over-window,
  diff 0.0).
- **Final logit soft-capping** (`config.final_logit_soft_cap`):
  Gemma-2 style `cap·tanh(logits/cap)` on the LM-head output inside
  `HeliosLMv5.forward`; `generate()` inherits it. Verified: logits
  strictly bounded by cap, mapping equals `cap·tanh(uncapped/cap)`
  exactly (diff 0.0), gradients flow, greedy generate works, default
  None is the untouched v5.8 path.

## v5.8 (2026-09-14): Daily Improvement Round 3 — YaRN, DSA Sparse Top-k, Per-Head Muon, GPTQ act-order

Third daily round from the 2026-09-14 landscape scan (DeepSeek V4.1
Flash's sparse/efficient decode direction on Terminal-Bench 4.0, the
YaRN-based 1M-context extension stack, K3's Per-Head Muon recipe,
standard GPTQ act-order). Unit suite 40 → 44 tests.

- **YaRN RoPE scaling** (`config.attention.rope_scaling={"type":"yarn"}`):
  NTK-by-parts — short wavelengths keep the original inv_freq, long
  wavelengths are fully interpolated (÷factor), the band between is
  blended by a linear ramp (HuggingFace `rope_type="yarn"` formula,
  beta_fast=32/beta_slow=1 overridable); the YaRN mscale
  (`0.1·ln(f)+1`, overridable) scales cos/sin. factor 1 is bit-identical
  to vanilla; the boundary dims are exactly untouched/÷factor (verified).
- **DSA-style sparse top-k attention** (`config.attention.sparse_top_k`,
  absorbed mode): at decode, a lightning-indexer-style score (head-mean
  of the true score terms — a "free" indexer; a learned indexer is a
  documented simplification) selects the top-k cached tokens. The cache
  is never modified (gathered copies; bit-identical to a dense run),
  masked keys are excluded, the current token is always selected, and
  prefill stays dense by design. k ≥ kv_len is exactly dense (diff 0.0,
  unit and model level); k=1 is exactly the last-token W_UV projection.
- **Per-head Muon** (group option `per_head_dim`): the v5.6 documented
  simplification is implemented — the momentum matrix is split into
  per-head row blocks and each is Newton-Schulz-orthogonalized
  independently (K3's Per-Head Muon recipe). Verified equal to manual
  per-head NS (atol 1e-6); non-divisible layouts raise loudly.
- **GPTQ act-order** (`from_linear(..., act_order=True)` /
  `quantize_model(..., act_order=True)`): columns quantized in
  descending diag(H) order (AutoGPTQ "desc"); the packed layout is
  unchanged (g_idx maps original columns to groups). On heterogeneous-
  column calibration: output error 6.97% RTN → 6.98% GPTQ → 6.92%
  act-order; default path bit-unchanged.

## v5.5: K3-Aligned Feature Wave

### Hybrid Linear Attention (Gated Delta Rule)
- `attention/linear_attention.py`: `GatedDeltaAttention` — per-head sigmoid
  decay gate, delta-rule recurrence
  `S ← decay·S + k⊗(v − k·S)` with L2-normalized k; output `q·S`.
  Decode is numerically identical to one-shot forward (max diff ~2e-7).
- `config.hybrid_attention` (default ON for `size="full"`): layer `i` uses
  MLA iff `i == 0 or i % full_attention_every == full_attention_every - 1`,
  GatedDeltaAttention otherwise; layer 0 is always MLA.
- Cache contract extension: linear layers cache a fixed-size recurrent
  state `(B, H, Dk, Dv)` tagged as a `StateTensor` subclass; sequence
  caches keep the dim-2 layout. The tag is stripped at module output
  boundaries so it cannot leak into the residual stream.
- MTP speculative decoding supports hybrid caches: recurrent states are
  snapshotted before drafting and restored+replayed on rejection
  (verified bitwise vs. greedy, including batch>1 all-reject paths).
- Engine: hybrid models are detected via duck-typing and fall back to
  unpadded prefill with natural cache-length grouping (pad-prefix
  watermarking is incompatible with multiplicative recurrent state).
- **Known limit**: recurrent state cannot be segmented, so hybrid models
  raise `ValueError` on packed-sequence `position_ids` (loud error instead
  of silent cross-document leakage; doc-boundary state reset is future
  work). Pure-MLA models keep the v5.4 packed-sequence isolation.
  **Resolved in v5.6**: the state is now zeroed at each document
  boundary, so packed hybrid training is supported with exact
  cross-document isolation (see CHANGELOG).

### LatentMoE
- `config.moe.latent_dim` (default 1024 for `size="full"`; `None` or
  non-positive = full-width v5.4 behaviour): a shared
  `down_proj (hidden→latent)` feeds the router and routed experts, which
  operate entirely in latent space (`latent→expert_hidden→latent`),
  followed by a shared `up_proj (latent→hidden)`. Shared experts stay
  full-width. Dispatch/load-balancing logic is unchanged.

### Quantile Load Balancing
- `config.moe.balance_strategy = "quantile"` (default for `size="full"`;
  `"heuristic"` keeps the v5.4 update): the selection bias tracks the
  `(1 − top_k/E)` quantile of a sliding window (512 samples) of per-expert
  routing margins vs. the top-k boundary (the (K+1)-th largest score, so
  margin>0 ⟺ selected). Simplified estimator: fixed boundary assumption,
  FIFO window. Verified: converged load CV 0.166–0.234 vs. 0.474–0.942
  heuristic; bias bounded over 300+ updates. Under torch.distributed the
  per-rank quantiles are all-reduced (mean) so biases stay consistent
  across ranks, matching the heuristic path's contract.

### Attention Residuals
- `config.use_attention_residuals` (default ON for `size="full"`): each
  layer's attention input is injected with `gate_i · attn_res`, where
  `attn_res` accumulates all lower layers' attention outputs; `gate_i` is
  a learnable scalar (init 0.1). The accumulator is threaded explicitly
  through `HeliosLMv5Layer.forward` (3-tuple return) — no attribute side
  channels, activation-checkpointing safe — and through DualPipe's
  official `LayerWrap`, so the gates train identically under pipeline
  scheduling (verified bitwise vs. direct forward).

### SiTU-GLU
- `config.moe.activation = "situ"` (`"swiglu"` default): simplified
  K3-style tanh soft-capped GLU, `t(x)=cap·tanh(x/cap)`,
  `situ_glu(a,b) = silu(t(a))·t(b)`, with an RMSNorm before the expert
  output projection. Output is bounded (|t(x)| ≤ cap); note the saturated
  region's gradient is ~1% at |x|=3·cap (cap is not learnable).

## v5.7 (2026-09-13): Daily Improvement Round 2 — RoPE Scaling, FP8 KV Cache, Hyper-Connections, QAT

Second daily round from the 2026-09-13 landscape scan (DeepSeek-V4's
1M-context hybrid attention and mHC residuals; K3-class FP8/FP4 recipes;
Qwen3-Coder-Next efficiency tier). Unit suite 36 → 40 tests.

- **RoPE scaling** (`config.attention.rope_scaling`): `{"type": "linear",
  "factor": f}` (position interpolation, uniform frequency scaling) or
  `{"type": "ntk", "factor": f}` (base rescale, lowest frequency exactly
  untouched, highest stretched by 1/f) extend a checkpoint's effective
  context by ~f×. Implemented inside `RotaryEmbedding` (linear scales
  `inv_freq` directly — it is not expressible as a base power); factor 1
  is bit-identical to vanilla RoPE; the lazy cos/sin budget is unchanged.
- **FP8 KV cache** (`config.attention.kv_cache_dtype="fp8"`, absorbed MLA
  mode): the latent `c_kv` cache is stored on the float8_e4m3fn grid
  (saturating cast, scale-free — post-RMSNorm latents are O(1); ≤ 6.25%
  relative element error from the 3-bit mantissa). The tuple layout is
  unchanged (dim 2 stays the sequence length, no sidecar scale tensor), so
  MTP rollback clone/slice and engine watermark `cat` keep working;
  attention always computes over the same quantized values that are stored
  (cached decode == fp8 prefill at 3e-7; vs fp32 max logit diff 0.027 on
  the lite config). Non-absorbed mode and missing torch fp8 support raise
  loudly at layer init.
- **Hyper-Connections** (`config.use_hyper_connections`, simplified
  HC/mHC in the DeepSeek-V4 direction): the residual stream is widened to
  n virtual branches; each sublayer reads through a static normalized
  mixing matrix A (identity init, unit-norm columns = the manifold
  constraint, never trained) and writes back through a learnable
  zero-init matrix B (`h_l = A h_{l-1} + B f(A h_{l-1})`). At init B = 0,
  so the network is bit-for-bit a vanilla transformer (verified exactly;
  the readout mean accumulates in float64 — summing n identical fp32
  copies would otherwise round). Branches fold into the batch dim, so the
  KV cache holds one entry per (row, branch) and stays self-consistent
  across prefill/decode. Simplifications documented: per-sublayer static
  A, mean readout, shared sublayer weights across branches. Mutually
  exclusive with attention residuals (config-level ValueError); DualPipe
  and plain-hidden-state callers get a loud NotImplementedError.
- **QAT** (`quantization/qat.py`): straight-through fake-quant training
  wrapper (`FakeQuantLinear`, `apply_qat`) for the MXFP4 and AWQ grids —
  the v5.6 MXFP4 recipe's missing half. Forward runs exactly on the
  quantize-dequantize grid; the weight gradient is exactly the dense
  gradient at the quantized point (STE, verified to 0.0); the stored
  parameter stays full-precision. Already-quantized modules are skipped.

## v5.6 (2026-09-13): Daily Improvement Round — Packed Hybrid Training, MXFP4, Muon

Driven by a latest-landscape scan (LMArena / SWE-bench Pro / HLE /
Artificial Analysis, 2026-09-13); see CHANGELOG for details. Unit suite
34 → 36 tests.

- **Hybrid packed-sequence support**: `GatedDeltaAttention` now ZEROES its
  recurrent state at each packed `position_ids` document boundary instead
  of raising — packed training layouts are exactly equivalent to per-
  document sequences (isolation verified, leak 0.0). A restart over a
  non-empty cache (decode at a boundary) still raises loudly.
- **MXFP4 quantization**: `MXFP4Linear` + `method="mxfp4"` — FP4 E2M1
  codes with E8M0 power-of-two scales per 32-element block (OCP MX
  format, Kimi-K3 recipe direction), packed two-per-uint8, deterministic,
  odd-dim exact. Simulated dequant matmul; ~22% weight reconstruction
  error (8-magnitude FP4 grid). QAT remains future work.
- **Muon optimizer** (`training/muon.py`): Newton-Schulz orthogonalized
  momentum (quintic, 5 steps) with shape scaling and Nesterov momentum;
  non-matrix params take an internal AdamW fallback, and a group's
  `muon=False` routes 2-D params (embeddings/LM head) to AdamW, per the
  K3 per-head-Muon recipe. Simplified: per-matrix, single-process.
- **Test calibration**: `test_mtp_hybrid_rollback`'s MLA-cache threshold
  corrected 1e-6 → 1e-5 (documented float32 reassociation noise; the
  suite's own hybrid decode test allows 1e-4 for the same mechanism).
  Suite now 36/36.

## P0: Core Architecture Improvements


### MLA (Multi-Head Latent Attention)
- Low-rank KV compression: hidden -> `kv_latent_dim` latent -> per-head K/V
- Decoupled RoPE: one k_rope shared across heads; V is never rotated
- `head_dim` decoupled from `hidden_size / num_heads` (no truncation)
- **Weight absorption (v5.2, default ON via
  `config.attention.use_absorption`)**: the cache stores only the shared
  latent `c_kv [B,1,L,kv_latent_dim]` and the shared `k_rope
  [B,1,L,rope_head_dim]`; attention scores are computed as
  `(q·W_UK)·c_kv^T + q_rope·k_rope^T` and the output goes through `W_UV`.
  Truthful accounting via `get_kv_cache_size()`: **72 values/token on lite
  (-71.9% vs its 256-value MHA baseline)** and **576 values/token on the
  full config (-97.7% vs 24,576 for 64-head MHA)** — the DeepSeek-style
  saving is now real, not projected.
- With `use_absorption=False` the cache falls back to the expanded per-head
  K_nope + V + shared k_rope layout (decode is then O(1) in projection
  compute). Both layouts are numerically equivalent on the same weights
  (verified, max diff < 1e-4 over prefill + decode, after dim-2 cache
  truncation, and under left-padding — the v5.2 absorbed-mode left-padding
  NaN was fixed in v5.3).
- Config structural constraints are validated eagerly (`ValueError` on
  invalid configs) instead of failing downstream.
- **Packed sequences (v5.4)**: at prefill, custom `position_ids` with
  per-document position restarts (e.g. `[0,1,2,0,1,2]` packing two
  documents into one row) are segmented at the reset points, so attention
  never crosses a packed document boundary (verified: perturbing one
  document leaves the other's logits unchanged). During cached decode only
  the default contiguous layout is accepted; non-default `position_ids`
  raise `ValueError` instead of silently mis-masking.

### MTP (Multi-Token Prediction)
- Predicts multiple future tokens with per-depth modules chained on hidden
  states (module k predicts position t+k+2)
- Real speculative decoding: greedy/sampling verification against the main
  model, first-rejection truncation, correction/bonus tokens, KV-cache
  rollback. Verified: `generate(use_mtp=True)` output is identical to plain
  greedy decoding.
- **Strict sampling verification (v5.4)**: in the sampling path the same
  top-k filter is applied to the main model's distributions (x0,
  per-position verification, correction, bonus) AND to the draft
  distributions, so both sides of the accept ratio refer to the same
  filtered target; the acceptance draw uses torch's RNG (reproducible via
  `torch.manual_seed`), and train/eval modes are restored even when a
  generation raises.
- **Batched speculative decoding (v5.2)**: batch > 1 is supported —
  sequences are grouped by cache length for batched drafting/verification,
  acceptance length is tracked per sequence, rollback truncates every
  cache tensor along the sequence dim (dim 2) instead of recomputing the
  prefix, EOS is handled per row, and early-finished rows are right-padded
  with `pad_token_id`. Verified: each batch row equals its per-row plain
  greedy reference.
- Acceptance rate depends on trained MTP weights (untrained weights accept
  ~nothing); no acceptance/throughput numbers are claimed.
- MTP modules share the main model's embedding and LM head (weight tying);
  `QuantizationManager.quantize_model` re-binds them after quantization so
  the tying survives.

### Sigmoid MoE with Device-Limited Routing
- Sigmoid routing (independent per-expert scores, no softmax competition)
- Aux-free load balancing: a selection bias affects **only** top-k expert
  selection, never the gating weights, and is updated by a fixed-step
  load-error heuristic (`update_bias`), not by gradient descent
- Device-limited routing across `device_group_size` devices under
  `torch.distributed`; single-process path routes over all experts
- Vectorized dispatch: one sort by expert id, no per-expert Python loop
- Shared experts always active

### PagedAttention
- Block-based KV cache (configurable page size) with block tables and
  non-contiguous physical storage
- Allocation-on-write: block-boundary crossings are handled inside the
  write path
- Reference-counted blocks with true copy-on-write `fork()` for shared
  prefixes (writes to shared blocks copy first; verified isolation)
- Cache dtype follows the input dtype (or a constructor-specified dtype)

## P1: Training Improvements

### FP8 Mixed Precision
- E4M3 for forward activations/weights, E5M2 gradient quantization via
  backward hooks (DeepSeek-V3 recipe)
- Real quantization: native `torch.float8_*` cast when available, otherwise
  explicit round-to-nearest FP8-grid simulation; straight-through estimator
  keeps gradients alive
- AdamW over fp32 master weights with grad clipping; gradients are zeroed
  every step (no cross-step accumulation)

### GRPO (Group Relative Policy Optimization)
- No value model needed; group mean as baseline with group-normalized
  advantages
- Importance ratio against the **old policy** (the frozen reference model
  only enters the KL term); DeepSeekMath's non-negative k3 KL estimator
- Real sampling through the model's own `generate`; tokenizer-pluggable
  (byte-level fallback)
- Honest deviation: the ratio/clip objective is sequence-level (one ratio
  per response), not DeepSeekMath's per-token objective — documented in the
  module docstring.

### Muon (v5.6)
- `training/muon.py`: momentum orthogonalized by the quintic Newton-Schulz
  iteration (5 steps, the standard 3.4445/-4.7750/2.0315 coefficients),
  `sqrt(max(1, rows/cols))` shape scaling, Nesterov heavy-ball momentum;
  non-matrix params take an internal AdamW fallback, and a param group's
  `muon=False` routes 2-D params (embeddings / LM head) to AdamW — the
  K3 "per-head Muon + Adam for embeddings" recipe direction.
- Simplifications documented: per-matrix (not per-head) orthogonalization,
  single process, Newton-Schulz in the param dtype.

### DualPipe + Expert Parallelism
- Single-process **simulation** of the DualPipe schedule (warmup /
  interleaved 1F1B / cooldown ordering, inspectable via `trace`); there is
  no distributed p2p communication and no true cross-device overlap
- Gradient-correct: backward recomputes stage forwards from stored leaf
  inputs; gradients verified equal (atol 1e-5) to a direct
  forward+backward with micro-batch-averaged loss
- Expert-to-device mapping for expert parallelism; `all_to_all` requires an
  initialized `torch.distributed` process group and raises
  `NotImplementedError` otherwise

## P2: Multimodal

Multimodal encoders are built only when `config.multimodal.enabled=True`
(the `size="lite"` test config disables them to stay CPU-friendly).

### NaViT (Native Vision Transformer)
- Arbitrary resolutions/aspect ratios without resize distortion, up to
  `vision_max_grid` patches per side (default 32; larger grids raise
  `ValueError` — position-embedding interpolation is not implemented)
- Factorized 2D learned position embeddings (separate row/col tables, no
  hardcoded grid-stride collisions)
- `forward_packed` batches mixed image sizes via zero-padding + key padding
  mask (padding-based batching, not nested-tensor sequence packing)
- Degenerate inputs fail loudly (v5.4): images smaller than
  `vision_patch_size` and empty `forward_packed([])` raise a clear
  `ValueError` instead of a cryptic Conv2d shape error / IndexError

### Streaming Audio Encoder
- Chunk-based processing with causal convolutions (per-layer input-tail
  state) and a causal transformer with per-layer memory prefixes
- Chunked streaming output is numerically identical to a one-shot causal
  forward (verified, max diff ~1e-6)
- **Sliding-window memory (v5.2)**: each layer's memory prefix is capped at
  `multimodal.audio_max_memory_frames` frames (default 1000); on overflow
  the oldest frames are dropped. While the stream fits in the window,
  output is identical to the unbounded forward; beyond it, history older
  than the window is forgotten (sliding-window approximation).
- `process_stream` derives frames-per-chunk from sample_rate/hop_length
  (500 ms = 50 frames at 16 kHz / hop 160); input is a precomputed mel
  spectrogram (waveform -> mel is out of scope)

## P3: Quantization

- AWQ: real 4-bit per-group asymmetric RTN packing (2 values per uint8);
  optional activation-aware scaling when calibration data is passed;
  biases preserved. Measured reconstruction error ~6-8% relative
  (near the 4-bit RTN floor).
  - **Calibration path (repaired in v5.3)**: the per-input-channel scale
    exponent is grid-searched over {0, 0.25, 0.5} (alpha=0 is exactly
    RTN), scales are clamped to [1, 2] (salient channels are only scaled
    up, moderately), and each group runs a clip grid-search over
    [0.5, 1.0] x (min, max) minimizing the activation-weighted output
    error. Because the grids contain the plain-RTN configuration, the
    calibrated path is never significantly worse than RTN (<= ~1.17x on
    peaky/outlier activations, at parity elsewhere) — the v5.2
    full-magnitude (alpha=1) scaling degraded to ~11x RTN's error under
    peaky activations. This is still a *conservative approximation* of
    full AWQ, not a reimplementation of the paper.
- GPTQ: **true GPTQ algorithm (v5.2)** — with calibration activations the
  Hessian H = 2/N·X^T X is damped (`percdamp`), inverted via Cholesky, and
  columns are quantized one by one with OBS error propagation into the
  not-yet-quantized columns; without calibration data it falls back to
  per-group RTN. Measured output reconstruction error (RTN -> GPTQ):
  **10.1% -> ~7.1% on real lite `lm_head` activations** (calibrated on
  real forward-pass activations) and **10.0% -> 3.3% on synthetic
  low-rank + noise activations** (`test_gptq_calibration`) — the two
  numbers come from different data sources and are not interchangeable.
  GPTQ minimizes the activation-weighted *output* error; its raw
  weight-space error is typically comparable to or slightly above RTN —
  that trade-off is inherent to the algorithm, not a bug.
- Quantized layers expose a `.weight` property (slow-path dequantize) so
  weight-absorbing code (MLA's W_UK/W_UV folding) keeps working after
  quantization; `quantize_model` re-binds MTP's shared `lm_head` /
  `embed_tokens` at the end.
- Input validation (v5.4): calibration activations whose last dim does not
  equal `in_features` raise `ValueError` on the AWQ path too (it previously
  reshape-reinterpreted them silently, unlike GPTQ); `bits != 4` raises
  `ValueError` (no bare `assert`); a bare `nn.Linear` passed directly as
  `model` cannot be replaced in place and now triggers a warning instead of
  a silent skip. Odd `in_features`/`out_features` pack/unpack exactly.
- FP8: `float8_e4m3fn` weight-only storage with per-tensor scale when the
  torch build supports it; `NotImplementedError` otherwise.
- **MXFP4 (v5.6)**: microscaling FP4 — E2M1 codes (8 magnitudes, two
  packed per uint8) with an E8M0 power-of-two scale per 32-element block
  (OCP MX block size; Kimi-K3 recipe direction). Deterministic, odd dims
  exact, biases preserved, `.weight` property, MTP re-bind. Simulated
  dequantize matmul (no MX kernel); measured weight reconstruction error
  ~22% relative (inherent to the 8-magnitude FP4 grid). Quantization-
  aware training remains future work.
- `QuantizationManager.quantize_model(model, method=...,
  calibration_data=...)`; unknown methods raise `ValueError`.

## P4: Deployment

- vLLM-style inference engine: paged KV block accounting with CoW,
  continuous batching over a `Request` protocol (`add_request`/`step`/
  `run`), and incremental decoding via the model's `past_key_values`.
  Continuous batching is fully implemented (v5.2): active requests are
  aligned to a common watermark with pad-token cache prefixes and decode
  is stepped as ONE batched `[B,1]` forward per step. Verified to match
  per-request greedy `generate` exactly (no block leaks).
- GPU monitoring: in-memory metric collection (utilization, memory);
  Prometheus gauge export only when the optional `prometheus_client`
  package is installed
- HPA replica recommendation derived from current GPU utilization / memory
  ratio (unit-consistent 0..1 load), not from metric-history length

## Quick Start

From the repository root (the directory containing `helioslm_v5/`):

```bash
python -m helioslm_v5.tests.test_v5
```

Runs 48 tests against the real `size="lite"` model on CPU (a couple of
minutes), prints a per-test PASS/FAIL summary, and exits non-zero if any
test fails.

## Architecture Comparison

| Feature | v4.1 | v5.5 (DeepSeek/K3-Style) |
|---------|------|----------------------|
| Attention | GQA | **Hybrid MLA (weight absorption; latent cache -97.7% values vs MHA full / -71.9% lite; packed-sequence doc isolation) + Gated-Delta linear layers (fixed-size recurrent state)** |
| Token Prediction | Single | **MTP (multi-depth modules, batched speculative verify + dim-2 cache rollback + recurrent-state restore/replay)** |
| MoE Routing | Softmax | **Sigmoid + aux-free bias balancing (heuristic or quantile) + device-limited + LatentMoE (latent-space routed experts) + SiTU-GLU option** |
| KV-Cache | Contiguous | **Paged (block-based, refcounted CoW)** |
| Training Precision | bfloat16 | **FP8 mixed (E4M3 fwd / E5M2 grads, real grid quantization)** |
| RL Training | None | **GRPO (group baseline, k3 KL vs frozen ref)** |
| Pipeline | Simple | **DualPipe-style schedule (single-process simulation)** |
| Vision | Fixed 224x224 | **NaViT (any resolution up to max_grid)** |
| Audio | Non-streaming | **Streaming causal (chunked == one-shot; sliding-window memory cap)** |
| Quantization | Custom INT4/8 | **AWQ/GPTQ/FP8/MXFP4 (real 4-bit packing; true GPTQ Hessian compensation + act-order) + QAT straight-through fake-quant training wrapper** |
| RoPE / Context | Fixed | **RoPE scaling (linear interpolation / NTK base rescale / YaRN NTK-by-parts), optional FP8 latent KV cache, optional DSA-style sparse top-k decode over the latent cache, optional sliding-window attention with StreamingLLM sinks (O(W) decode), per-head QK-norm, Gemma-style attention + final logit soft-capping** |
| Residual Stream | Standard | **Optional Hyper-Connections: n-branch stream, static normalized A + learnable zero-init B (identity at init)** |
| Inference Engine | Custom | **vLLM-style engine (paged KV, continuous batching with batched [B,1] decode steps)** |
| GPU Monitoring | CPU/内存 HPA | **GPU-utilization HPA (in-memory metrics, optional Prometheus export)** |

## License

Apache License 2.0 — see [LICENSE](LICENSE) (also at the repository root).
Copyright 2026 tonythetiger168 and HeliosLM contributors.
