# HeliosLM v5 Changelog

## v5.303 (2026-12-31) - hsh: reversible compaction with a `recall` tool; native `--optim asm`

- `hsh/compaction.py`: compaction summaries can now be reversed. The
  shadowed events were always kept in the append-only session log; with
  `reversible` on (default for the `compaction` plugin) the summary
  message ends with a recovery pointer naming the shadowed seq range, and
  a new `recall` tool reads the original messages back by range and/or
  substring query, capped at `recall_max_chars` (default 8000). Manual
  `compact(agent, ..., reversible=False)` keeps the old behaviour unless
  asked. `compaction/summary` events record `reversible`.
- Tests: `test_hsh_extras` gains pointer/recall/query/cap/visible-range,
  empty-log and automatic-mode (tool listed, off switch) cases;
  `test_hsh_presets` tool lists include `recall`.
- Docs: `docs/HSH_HARNESS.md` H6 section.
- Native pretraining: `examples/native_pretrain.py --optim asm` trains
  the hidden weight matrices with Angle-Scheduled Muon (vendored as
  `helioslm_v5/src/training/asm_optim.py` from AMAP-ML/ASM, Apache-2.0,
  commit b99968b; Newton-Schulz MIT notice in
  `src/training/third_party_licenses/`), with embeddings, MoE routers
  and 1-D parameters kept in AdamW on the usual LR plan. Recipe flags
  `--asm-peak/--asm-b/--asm-transition-frac` default to upstream's GPT
  127M/300M values and are recorded in `identity.json` (AdamW runs'
  identities are unchanged). `pretrain(optim="asm")` checkpoints both
  states; kill + resume matches the uninterrupted run bitwise on CPU
  (`test_native_pretrain`). Ablation arm only; no measurement yet.

## v5.302 (2026-12-31) - fold SelfGen/quant-calib/MiMo/swarm/SMEBU sidecars; gate hardening

Implemented 2026-12-10; carried over the upstream native-model week
(v5.294-v5.300) and the upstream v5.301 README-appendix round, which
took the v5.301 number this work was staged under on 2026-12-27. The
2026-12-27 gate run was interrupted at 287/289 with two environment
flakes (below); landing completed 2026-12-31 on the 95082e6 base.

- Daily-maintenance fold: `test_selfgen_meta` (T41 RSI routes 2/6
  SelfGenEnv + MetaPrefetcher oracles), `test_quant_calib` (v5.42
  Phase 2.3 calibration x quantization cross oracles),
  `test_mimo_hybrid` (T96 roadmap B2-1/B2-2 MiMo-style sliding/global
  interleave + learnable attention sink), `test_swarm_parallel`
  (T80/B1-6 true parallel swarm delegation; its speedup pin asserts
  two 0.6 s sleepers finish in <0.95 s) and `test_smebu_sandwich`
  (T111/U7 SMEBU expert-bias + depth-scaled sandwich norm) moved from
  EXEMPT to FOLDED with drift-guarded wrappers in
  `tests/case_upstream_suites.py`, registered in the TESTS list. All
  five are plain zero-fixture function suites, ~60 s combined cold on
  CPU. EXEMPT backlog: 62 -> 57 files (FOLDED 170 / EXEMPT 57 = 227
  sidecars on disk). Triaged and left EXEMPT, with reasons recorded in
  the case_upstream_suites banner: `test_toy_bpe` and
  `test_kda_subchunk` (import pytest with no in-file shim),
  `test_multiseed` and `test_midtrain` (subprocess runs of repo
  scripts; multiseed also imports pytest), `test_std_bench`
  (ThreadingHTTPServer port binding, same class as test_hsh_web).
- Gate fix (upstream #341 gap, same class in the native week):
  `tests/test_director_plan.py` and the five upstream native sidecars
  (`test_native_05b`, `test_native_cpu_runner`,
  `test_native_corpus_review_audit`, `test_native_pretrain`,
  `test_native_moe`) imported bare pytest, so the daily gate - which
  runs without pytest - fails with ModuleNotFoundError.
  test_director_plan carries the in-file shim (raises with re.search
  match semantics; mark.parametrize records `pytestmark`); the native
  five share the new `tests/_pytest_shim.py` (raises, parametrize
  recording, identity fixture, importorskip that raises LOUDLY instead
  of skipping - a silent skip would shrink gate coverage unnoticed -
  and a minimal MonkeyPatch with undo). Real pytest still wins when
  installed. Regression pin: `test_pytest_shim`.
- Gate fix (swe sandbox timeout semantics, correcting the 2026-12-10
  loud-raise): `SweMacroEnv._outcome` memoized ANY nonzero sandbox
  exit code as a test outcome, so one flaky subprocess became a
  deterministic-looking phantom regression for the rest of the process
  (observed 2026-12-10 as swe/19-env-bool red inside the daily gate,
  green standalone). `_outcome` (test path) and `swe_bench._verify`
  now retry rc 124 exactly once, raise RuntimeError on rc 126/127
  (not executable / command not found - genuine infra failures, never
  memoized), and treat a PERSISTENT 124 as a real hang = legitimate
  task failure (memoizable False). The 12-10 loud-raise made the gate
  red on every run because swe/12-binary-search's untouched repo loops
  forever on absent targets BY DESIGN (its issue text says so), so the
  untouched-verify of that task always ends in a timeout; a solution
  that hangs is not resolved. Regression pin
  `test_swe_sandbox_infra_loud` covers the loud 126/127 paths, the
  persistent-124 failure path and the single-flake recovery path. No
  model-quality threshold was relaxed.
- Environment fix: `examples/native_pretrain.py` `--max-hours` never
  fired for sub-tick budgets on coarse monotonic clocks. Measured on
  Windows (torch 2.14.0+cpu): two consecutive `time.monotonic()` calls
  can return the SAME value, so the first `elapsed >= budget` check is
  False even for a 3.6 ns budget (the test uses 1e-12 h) and the whole
  chunk ran to completion - `test_bounds_stop_without_skipping` failed
  with steps=4, stopped=None. A budget smaller than one clock tick
  means "no usable time at all"; the check now also stops when
  `budget_s < time.get_clock_info("monotonic").resolution`.
- Environment fix (interrupted 2026-12-27 gate, root-caused
  2026-12-31): `test_pretrain_pilot.test_prepare_data_script` and
  `test_decontam.test_prepare_data_decontaminates` spawn
  `sys.executable examples/pilot_prepare_data.py` with a fully
  replaced env (`{"RAYON_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}`)
  that drops SystemRoot; WSAStartup - reached via torch._guards ->
  unittest.mock -> asyncio -> _overlapped - then fails INTERMITTENTLY
  with OSError WinError 10106 inside the subprocess (both red in the
  2026-12-27 gate at 287/289, green standalone). The env now passes
  SystemRoot/SystemDrive/WINDIR through (PATH stays isolated) and the
  subprocess is retried exactly once if the 10106 signature still
  appears.
- Test calibration SUPERSEDED: the 2026-12-27 atol=1e-6 relaxation of
  `test_native_moe.py` causal-prefix assertion is replaced by
  upstream's better fix (#359): compare against a blocked-dispatch
  reference that never sees the suffix (rtol=1e-6, atol=1e-7) plus a
  zero-gradient causality oracle. Our shim import on that file is
  kept; the atol patch is dropped. Measured evidence from 2026-12-27
  stays on record: blocked/batched bitwise causal (max|diff|=0.0,
  0/492), grouped max|diff|=2.98e-8 (~2^-25, 20/492) from
  reduction-order noise - float accumulation, not leakage.
- Honest reporting: `test_decontam_suite` and
  `test_package_tiers_suite` printed a fixed "5/6" / "16/17 self-skips"
  message that became a lie once `tokenizers` was installed; both now
  report the real run count (6/6 and 17/17 here). Dependency note:
  this environment has tokenizers 0.23.3 (1.0.1 lacks
  `Tokenizer.get_vocab_size`, which the harness tests use).

## v5.301 (2026-12-28) - README appendix: AI EDA closed-loop plan

- `README.md`: new appendix "AI EDA closed-loop plan (HeliosLM + minisim
  tools)" - the v1.0.0 simulator speed gate, the three-stage agent loop
  from RTL to GDS with the tool for each step, the gaps being filled
  (IO pad ring, real-number modelling, open fabricable PDKs, fast
  regression libraries) and the work after v1.0.0. Documentation only.

## v5.300 (2026-12-22) - native mixture-of-experts model; scale-up path goes MoE

- `examples/native_moe.py`: `NativeMoELM` / `NativeMoEConfig`, the native
  decoder (same GQA attention, RMSNorm, rotary and tied output as
  `examples/native_05b.py`) with a routed MoE feed-forward after the first
  `first_dense_layers` layers, built on
  `helioslm_v5.src.moe.sigmoid_moe.DeviceLimitedMoE` (sigmoid routing,
  aux-loss-free selection bias, shared experts). Default = the planned M0
  ablation size: 20 layers, 48 experts of width 384, top-6, 1 shared,
  1,195,435,920 parameters / 254,076,816 per token.
  `parameter_count()` / `active_parameter_count()` match
  `pretrain.count_params`. Dispatch `grouped` (default, `F.grouped_mm`,
  no padding), `batched` or `blocked`.
- `examples/native_pretrain.py --arch moe` (default stays `dense`) with
  `--experts --top-k --shared-experts --expert-hidden --first-dense
  --moe-dispatch --balance --bias-rate`; `--layers` defaults to 36 (dense)
  or 20 (moe). The run identity records the MoE model, its active count and
  the MoE source digests (dense identities are unchanged, so existing dense
  runs still resume). After each chunk the per-layer routing-bias spread is
  appended to `routing.jsonl`.
- `eval/lm_harness.load_native` loads MoE runs.
- README, native model scale-up path: stages 2–6 are now MoE (3B-A0.5B,
  8B-A1B, 16B-A2B, 30B-A3B, 100B-A10B) after an M0 ablation (1.2B-A0.25B vs
  0.5B dense, 2B tokens each), with the measured B2-MoE vs stage-1-dense
  comparison that motivates it and cost estimates at 300 TFLOP/s for MoE.
- Tests (`test_native_moe.py`): meta parameter counts, three dispatch paths
  agree, causal prefix + gradients + router-bias update, config validation,
  MoE pretrain kill/resume equals uninterrupted, dense identity unchanged,
  harness load.

## v5.299 (2026-12-20) - lm-eval adapter loads native model runs

- `helioslm_v5/eval/lm_harness.py`: `load_native` builds
  `examples/native_05b.NativeLM` from an `examples/native_pretrain.py` run
  directory (`identity.json` + `ckpt.pt`) and refuses a `tokenizer.json`
  whose sha256 differs from the run identity. `load_pilot` (and so
  `--model helioslm --model_args run=...`) picks it when the directory has
  `identity.json` and no `run.json`.
- Test: a tiny native run loads through the harness with the same logits
  as a direct load; a changed tokenizer is refused.

## v5.298 (2026-12-20) - README: native model scale-up path

- README, Product roadmap: new "Native model scale-up path" table with six
  stages (0.5B trained, then 1.5B, 3B, 7–8B, 14B+/MoE, 70B planned):
  training tokens, GPU-hours and rough from-scratch cost (6 x params x
  tokens on H100 SXM at the RunPod on-demand price checked 2026-12-20;
  stage 1 is the measured RTX 4090 run), BF16 / 8-bit / 4-bit weight memory and target hardware. Docs only.

## v5.296 (2026-12-13) - resume without a second GPU copy of the state

(Merged after the v5.295 entry below with the same number; renumbered.)

- `pretrain()` loads `ckpt.pt` on the CPU and drops the loaded dict once
  model and optimizer have copied it. Before, a resumed run kept a full
  model + AdamW copy on the GPU for the rest of the run: the native 0.5B
  run on a 24 GB GPU went from 18.4 GB to 20.3 GB peak after the first
  resume and ran out of memory after the second. Loaded values are
  unchanged, so resume stays bitwise exact.
- `examples/native_pretrain.py`: `--chunk-steps` (default 10000) sets
  how many steps each `pretrain()` call runs (bounds are checked between
  calls), and the finished chunk is garbage-collected before the next.
- Test: chunked run with CPU-loaded resume equals an uninterrupted run.

## v5.295 (2026-12-13) - VerilogEval reference self-check reaches 156/156

`python -m helioslm_v5.eval.hdl_bench self-check` printed 154/156 with
Icarus 12 (153 with Icarus 11). The four references that failed were data
or classifier issues, not simulator issues:

- Prob082, Prob141, Prob156: each testbench has its own `#1000000`
  guard that prints a bare `TIMEOUT` at the instant the 200,000-sample
  stimulus ends, after `Mismatches: 0` is printed. `classify_log` now
  ignores that line when the final tally is 0. The harness's own kill
  (vvp over the 30 s limit) now appends a distinct `SIM_KILLED` line and
  is always code `T`, as before.
- Prob099: the upstream reference declares ports `Y1`/`Y3`, while the
  prompt and testbench use `Y2`/`Y4`. `REF_ERRATA` renames them in
  memory after the sha256 check; the fetch cache stays byte-identical to
  upstream.

Effect on model scores: a correct answer on Prob082/141/156 was scored
`T` before and now passes; Prob099 references could not compile before.
Tests: `test_hdl_bench.py` (classifier cases, errata applied after the
sha256 check, cache bytes unchanged).

## v5.294 (2026-12-13) - bounded, resumable trainer for the native model

PR 2 of `docs/NATIVE_05B_DELIVERY_PLAN_20261213.md` (#348): a trainer for the
native from-scratch model. No model weights, data or paid runs included.

- `examples/native_pretrain.py` trains `examples/native_05b.NativeLM`
  (random initialization) with the existing `pretrain()` loop: AdamW,
  cosine/WSD LR, bf16 autocast on CUDA, held-out bits per byte,
  uint16 `train.bin`/`val.bin` shards. Batches are a function of
  (seed, step), so the step counter is the data cursor and a kill +
  rerun continues exactly.
- Bounds: `--steps`, `--max-hours` (stops at the next checkpoint
  boundary), `--min-free-gb`. A run stops; it never skips a step.
- `identity.json` (config, shard size + head/tail digests, tokenizer
  digest, seed, batch shape, LR plan, source digests) is written on the
  first start; a mismatched resume, or a checkpoint without an identity,
  is refused. `--steps` may grow; `--schedule-total` fixes the LR plan.
- `--bench-steps N`: capacity probe (tokens/s, peak memory, checkpoint
  size, reload seconds) in a scratch directory.
- `pretrain()` gains `model_factory` (default unchanged: `HeliosLMv5`);
  `count_params` handles models without routed experts.
- `tests/test_native_pretrain.py` (5 CPU cases: chunked and killed runs
  bitwise equal an uninterrupted run, identity refusals, bounds, bench,
  factory interface), folded into the daily gate.
## v5.293 (2026-12-09) - run acceptance reports for T2 and HDL route A1

Documentation only; no model or runtime change.

- Add `docs/runs/` with `T2_EPOCH_REPORT.md` (T2 one-epoch format SFT:
  GPU, cost, anchors, checkpoint SHA-256, format smoke) and
  `HDL_ROUTE_A1_REPORT.md` (route A prune + KD smoke: s/step, KL curve,
  reload check, checkpoint and log SHA-256; short A2 outcome and the
  decision to stop before A3). Both report run health only, not capability.
- `tests/test_run_reports.py` checks the index lists both reports, each
  pins a checkpoint SHA-256, the A1 hash table is well formed, and the
  public-text rules hold.
## v5.292 (2026-12-09) - five more sidecar folds (T37/T38/T52/T84/TrustGate-v2)

Daily-maintenance release. TESTS 264 -> 269; sidecar backlog 67 -> 62.

Bookkeeping note: the 2026-12-02 limitations round (8bfd80f, T125
logit-KD fold + TokenShard/KDShard close() memmap hygiene, TESTS 261 ->
262) and the weeks' release tooling (#330 offline artifact checks,
#333/#337/#334 release v5.287 package + signed publish workflow, #335
binary command output fix, #332/#336 term_bench generator v2 + swe_gen,
#343 eval comparison audit, #345 unreported-token distinction) all
landed between daily entries; the versioned ones have their own
CHANGELOG entries.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured cold on CPU 2026-12-09, ~14 s
combined):

- test_noul_continuous (T37 continuous Noul: convergence + Brier,
  sub-half uncertainty floor, type semantics; ~3.2 s).
- test_trust_gate (T38 TrustGate calibrated abstention: tier routing,
  loud abstention without oracle, audit log; ~8.0 s).
- test_trust_gate_v2 (v5.42 Phase 3.2: expected-loss threshold,
  cost-shifted thresholds, calibration band; <0.1 s).
- test_v110_github_pg (T52 GitHub+PostgreSQL plugins: monkeypatched
  urlopen, no network; no-driver refusal; <0.1 s).
- test_probe_api (T84/M5 probe_api against an in-process mock endpoint:
  parameter-degradation ladder with token-usage metering, honest-None
  confidence, CLI summary schema; ~2.8 s).

Evaluated and left EXEMPT: test_v533_mid (~46 s cold building a real
360M mid-model forward — same class as test_option_matrix per the
v5.274 discipline); test_v13_mid_model (loud-SKIP without a mid
checkpoint, real model load with one — test_v14_qwen precedent);
test_build_release (pytest-shaped).

## v5.291 (2026-12-07) - offline paired evaluation comparison audit

- Add `eval/eval_comparison.py` and `examples/analyze_eval_comparison.py`:
  validate declared provenance, generation settings and paired attempt coverage
  before reporting a comparison. Differences need explicit controls; equal-budget
  comparisons cannot waive a changed output cap. Missing grades block comparison;
  empty/error attempts are failures, while truncated/repeated attempts retain their
  grades and remain in the denominator. Missing token/repetition observations stay
  unknown. Schema fixtures never yield correctness scores.
- Document schema, exit codes and evidence limits in `docs/EVAL_COMPARISON.md`.
  Add 18 dependency-free unittest cases and fold their exact method set into the
  daily registry as well as pytest. No model quality or speed gain is claimed;
  this audits saved declarations and outcomes, not actual weights or settings.

## v5.290 (2026-12-04) - one-click "Publish release" workflow (release-v5.287)

Release tooling only; no model or runtime change.

- `.github/workflows/publish-release.yml` (manual, `workflow_dispatch`,
  input `version`): verifies `release/v<version>/SHA256SUMS.txt` against
  its ML-DSA-65 signature and the published public key, checks every
  SHA-256, then runs `gh release create release-v<version>` at the commit
  in `release/v<version>/COMMIT` with `RELEASE_NOTES.md` as the notes and
  the wheel, sdist, `SHA256SUMS.txt` and the `.mldsa65.sig` as assets.
  It refuses to publish if any check fails.
- `release/v5.287/`: the signed files built from `4e791ca` (the v5.287
  merge) with `scripts/build_release.py --sign-key`. No private key.
- Tests: `test_build_release.test_committed_release_files_verify`
  (signature, every checksum, a full commit SHA, no key file).

## v5.289 (2026-12-03) - harness SFT: generated Python bug-fix trajectories (swe_gen)

New `helioslm_v5/eval/swe_gen.py` builds small Python repositories with
one bug each (10 families: inclusive ranges, `>` vs `>=`, case-insensitive
lookup, stripping and dropping empty items, empty-list mean, clamping,
float percentage, upper-case vowels, `n == 0` slices, upper-case
initials), worded like the `swe_bench` tasks but never equal to any of
its 20 evaluation tasks. Each scripted trajectory reads the code, runs
the visible test, rewrites the whole file with a quoted heredoc
(`cat > mod.py <<'EOF'`), re-runs the test, tries the issue's example
with `python3 -c`, then says DONE. Every task is checked in a sandbox:
the buggy repo fails the hidden test and the fixed one passes the
visible and hidden tests. In half the tasks the visible test already
reproduces the issue, so its first run fails; that step is marked
`allow_fail` (history only, never a training target).
Buggy and fixed files always differ in size so a cached `.pyc` cannot
hide the rewrite.
`build_dataset(n_swe_gen=N)` adds these as `term_bench` protocol rows;
the default `n_swe_gen=0` leaves the existing byte stream unchanged.
Test: `case_harness_sft_data.test_swe_gen_rewrite_trajectories`.

## v5.288 (2026-12-03) - term_bench: binary command output no longer crashes a run

`term_bench.run_command` decoded the sandbox's stdout/stderr as strict
UTF-8, so a model that ran `cat` on a binary file (here an archive in
term/09) raised `UnicodeDecodeError` and aborted the whole Agentic Index
run. Output is now decoded with `errors="replace"` (bad bytes become
U+FFFD); scoring and every other output are unchanged.
The std_bench reference artifact is regenerated: only its recorded
term_bench.py input hash changes, every gate is identical.
`test_term_bench.test_sandbox_limits` checks a gzip-magic byte string.

## v5.287 (2026-12-03) - HeliosLM V5 official release package

Release tooling and docs; no model or runtime change.

- `scripts/build_release.py --out dist/release` builds the release files
  with setuptools' PEP 517 backend (needs setuptools>=77, checked):
  `helioslm-<version>.tar.gz`, `helioslm-<version>-py3-none-any.whl`,
  `RELEASE_NOTES.md` (the `## V<major>` section of `docs/RELEASES.md`)
  and `SHA256SUMS.txt`. Release tags are `release-v<version>`; the plain
  `v1.x` tags stay with the legacy plugin harness.
- Post-quantum signing: `scripts/release_sign.py keygen|sign|verify`
  (ML-DSA-65, FIPS 204, pure mode, empty context, via `cryptography>=48`).
  `build_release.py --sign-key <pem>` signs `SHA256SUMS.txt` into
  `SHA256SUMS.txt.mldsa65.sig` (armored base64, 3,309-byte signature).
  Public key `docs/release-signing/helioslm-release-mldsa65.pub.pem`;
  the private key is never in the repo (`RELEASE_KEY_PASSPHRASE`
  encrypts it when set). `cryptography==51.0.0` added to
  `requirements-test-extras.txt` so CI runs the signing tests.
- `docs/RELEASES.md`: V5 release notes (contents, install, the preview
  models that ship with it) and the V1–V4 prototype history from the
  2026-09-12 root snapshot (removed in `8fbb9346`, not supported).
- README: "Current release" section linking both; `docs/demo.gif` (was a
  v5.27 capture) replaced by a model demo, new `docs/harness_demo.gif`.
- `examples/chat_stream.py "<question>"`: stream one answer from a running
  llama-server (standard library only); the model demo GIF renders this
  request's recorded stream.
- hsh web `--demo` model: its hint now points at `--openai-base` instead
  of one provider's key variable.
- Measured on CPU: sdist 457 files / wheel 430 files, no checkpoints,
  PDFs or data files inside.
- Tests: `test_build_release.py` (version source, notes section,
  checksum lines, SSE parsing of `chat_stream.py`, ML-DSA-65 sign /
  verify / tamper / wrong-key / encrypted-key, published public key).

## v5.286 (2026-12-02) - multi-step term_bench training trajectories (generator v2)

Harness SFT data only; no model or runtime change.

The v5.284 run (10,000 generated one-command tasks, all 50 evaluation
tasks held out) scored 0/50 on term_bench: 451 of 480 evaluation steps
were invalid replies after step 1, and first commands reused the
generator's small name pool instead of the names in the instruction.

- `term_bench_gen.generate(..., version=2)`:
  - File and directory names come from a large space (realistic stems,
    stem+pseudo-word, random pseudo-words) instead of a 35-word pool.
  - Each solution becomes a trajectory: read-only look (`ls`, `cat` or
    `head` of the named files), the scripted command(s), a read-only
    check of the produced files, then DONE. Prompts after step 1 carry
    the real command output.
  - About 25% of tasks first `cat` a one-letter misspelling of the input
    file, get the real shell error, then `ls` and continue. The failing
    step is marked `allow_fail`; it appears in later prompts' history but
    is never a training target or a format drill.
  - Measured on CPU: 2,000 tasks, 0 checker failures, 3 duplicates
    rejected, >=115 per family, 465 recovery trajectories, 3-7 steps.
- `version=1` (default) is unchanged; `build_dataset(...,
  term_gen_version=2)` selects v2.
- Tests: `case_harness_sft_data.test_term_bench_gen_v2_multistep`.

## v5.285 (2026-12-02) - five more sidecar folds (T107/T108/T115/T128/DecisionHead)

Daily-maintenance release. TESTS 256 -> 261; sidecar backlog 73 -> 68.

Bookkeeping note: the 2026-12-01 limitations round (42298006, T109
KV-sharing + T116 quantile-balancing folds plus the hsh_presets
tempdir-teardown hardening, TESTS 254 -> 256) landed without a CHANGELOG
entry; recorded here for the audit trail.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured cold on CPU 2026-12-02, ~4.7 s
combined):

- test_nope_temperature (T107 Llama-4 NoPE attention temperature:
  formula oracle, short-context bit-identity, active scaling paths).
- test_global_prope_kv (T108 Gemma-4 p-RoPE + K=V on global attention
  layers: defaults unchanged, K=V cache shapes, global-layers-only
  scoping).
- test_mopd (T115 multi-teacher on-policy distillation: reverse-KL
  expected gradient, MOPD/TROPD/full-vocab/single-teacher probe
  artifact, self-distillation is zero).
- test_ple (T128 Gemma-3n/4 E2B per-layer embeddings: identity at
  init, decode/token dependence, trains).
- test_lm_decision_head (v5.41 LM-backed DecisionHead: gradients to
  all heads, loud errors, NoUL learns a binary target).

test_logit_kd was evaluated as a candidate and left EXEMPT: its
checkpoint round-trip mmap (np.memmap train.bin) trips a Windows
file-lock on tempdir teardown (WinError 32) — the same failure class
as the hsh_presets teardown hardened on 2026-12-01; the memmap must be
released before cleanup before it can fold.

## v5.284 (2026-12-01) - procedural term_bench training tasks

Harness SFT data only; no model or runtime change.

- New `helioslm_v5/eval/term_bench_gen.py`: 17 task families (log
  counting/filtering, CSV sums and max, sorting, renames, in-place
  replace, head/tail, JSON and INI edits, cron step, off-by-one fix,
  directory layout, e-mail extraction, word count) with randomized names,
  data and phrasing. `generate(n, seed)` drops any task whose instruction
  or (files, solution) signature matches a term_bench eval task, runs each
  reference solution in the term_bench sandbox and keeps only tasks whose
  checker passes. Measured on CPU: 2,000 tasks in ~14 s, 0 checker
  failures, 13 duplicates rejected, >=108 tasks per family.
- `harness_sft_data.build_dataset(heldout="all", n_term_gen=N)`: hold out
  all 50 term_bench eval tasks and all scripted long_horizon scenarios,
  and replay N generated tasks instead. Format drills draw from the
  non-held-out pool plus the generated tasks. Default builds are
  unchanged (T0, T2 and T2-clean manifests reproduce byte for byte).
- Tests: `case_harness_sft_data` checks generated tasks are unique,
  verified, deterministic and disjoint from the eval set, and that a
  `heldout="all"` build contains no eval task id.

## v5.283 (2026-12-01) - four more harness-plugin sidecar folds (T50/T51-ext/T165/T105)

Daily-maintenance release. TESTS 250 -> 254; sidecar backlog 79 -> 75.

Bookkeeping note: the 2026-11-30 limitations round (2eb6a26, T58
robot-control + T49 IC-design folds, TESTS 248 -> 250) landed without a
CHANGELOG entry; recorded here for the audit trail.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured cold on CPU 2026-12-01, ~10.5 s
combined):

- test_v18_agent_plugins (T50 memory/terminal/fetch/filesystem/time
  plugins, ~5.8 s, the gated-terminal arm dominating).
- test_v19_extended (T51 sqlite/github/search/slack/excel plugins,
  ~0.5 s; github/slack arms pin the no-token degradation path).
- test_v123_spatial (T165 pano2world client against an in-process stub
  server, ~3.1 s; no GPU, no pano2world checkout, no external network).
- test_mtp_light (T105 MiMo-style light MTP head, ~1.1 s; pins default
  style unchanged, light-style parameter delta, window mask oracle).

test_toy_bpe and the test_kda_chunked / test_kda_subchunk pair were
evaluated as candidates and left EXEMPT: they are pytest-shaped
(parametrize / raises), and the gate runs no pytest shims.

## v5.282 (2026-11-30) - harness SFT held-out split for clean T2 scoring

`harness_sft_data.build_dataset(heldout=True)` keeps every 5th term_bench
task (10 of 50, `heldout_term_ids()`) and the five scripted
long_horizon SCENARIOS out of every training row, including the
term_bench format drills. The default (`heldout=False`) still
reproduces the T0 manifest (sha256 2dbceb15..., 99,134 rows).

Why: the T3 run scored terminal and long_horizon on the same tasks the
T0 rows replay, so those two scores measured recall of training tasks.
With the split, the held-out tasks are a clean test set. The
long_horizon variants share task families with three of the five
scripted scenarios (different parameters), so that track is an
in-family held-out, not a new-family one.

Test: `case_harness_sft_data.test_heldout_split_excludes_eval_tasks`.

## v5.281 (2026-11-30) - four more harness-plugin sidecar folds (T47/T53/T62/T64)

Daily-maintenance release. TESTS 244 -> 248; sidecar backlog 85 -> 81.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured cold on CPU 2026-11-30, ~7 s combined,
the T53 office round-trip writes dominating at ~4.0 s):

- test_v15_math (T47 math augmentation plugins: numeric verify, math
  workflow without/with scaffold).
- test_v111_office (T53 office plugins: docx/xlsx/pptx round-trips
  write real files, youtube stub).
- test_v120_dna (T62 DNA analysis plugin: align, ops, PCR/restriction,
  translate).
- test_v122_crypto_cloud (T64 crypto / bench-v2 / cloud / math-v2
  plugins).

Upstream sync: #325 (docs-only) added `docs/EDGE_TRANSLATION_REQUEST.md`,
a feature request for a translation edge model with a measured baseline;
no code or version impact.

## v5.280 (2026-11-29) - four more harness-plugin sidecar folds (T51/T55/T60/T63)

Daily-maintenance release. TESTS 240 -> 244; sidecar backlog 89 -> 85.

Bookkeeping note: the 2026-11-28 limitations round (0f39411, T48
code-sandbox + T59 swarm folds, TESTS 238 -> 240) landed without a
CHANGELOG entry; recorded here for the audit trail.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured cold on CPU 2026-11-29, ~12.2 s
combined, the T51 local-search index build dominating):

- test_v19_common (T51 common plugins batch 1: local search, sqlite,
  template scaffold, web-search stub).
- test_v113_media (T55 video/audio plugins; STT/TTS/video arms pass
  loudly on the not-installed error path when backends are absent).
- test_v118_robot_slam_vision (T60 multi-robot / SLAM / vision
  plugins).
- test_v121_science (T63 protein/chem/RL/hardware plugins).

test_v14_qwen was evaluated as a candidate and left EXEMPT per the
2026-11-28 triage: on hosts with a qwen/ checkout it loads a real 0.6B
model (outside the gate's budget); without one it is a pure loud-SKIP
that would pin nothing on CI.

## v5.279 (2026-11-28) - web UI local checkpoint loading; v1 UI loopback-only

- web_ui_v2 `LocalHeliosBackend` could never load a checkpoint: it
  imported `HeliosLMv5Config` from `src.model_v5` (it lives in
  `configs.config_v5`), put `helioslm_v5/` instead of the repo root on
  `sys.path`, and read a `"model"` key the repo checkpoints do not have,
  all hidden by a bare `except` plus `strict=False`. It now reads
  `{"state_dict", "config_size"}` (a bare state dict is still accepted),
  builds the matching config, loads with `strict=True`, and reports the
  load error in the chat stream. The `qwen/config.json` candidate, which
  was passed to `torch.load` and could never load, is dropped.
- legacy/web_ui_v1 bound `0.0.0.0` with no Host/Origin checks, so any LAN
  host or cross-site page could POST `/chat`. It now binds `127.0.0.1`
  and applies the same checks as v2, shared in `harness/_origin.py`.
- Tests: `test_local_backend_loads_small_checkpoint`,
  `test_local_backend_reports_mismatched_checkpoint`,
  `test_v1_binds_loopback_and_rejects_foreign_host_and_origin` (all three
  fail on v5.278).

## v5.278 (2026-11-28) - four harness-plugin sidecar folds (T54/T56/T57/T61)

Daily-maintenance release. TESTS 234 -> 238; sidecar backlog 95 -> 91.

Bookkeeping note: four merges landed on 2026-11-27 after v5.277 without
a CHANGELOG entry or version bump; recording them here for the audit
trail.

- #320 Phase 3.5 T2 weak-track format drills for the harness SFT
  builder.
- #321 docs: T2 sizing corrected to one epoch = ~5,560 steps, single
  run.
- limitations round (a4f6427): test_v5_stage_a (T15 real-model
  integration oracles) and test_task_grammar (T34) folded into the
  daily gate, TESTS 232 -> 234.
- #322 CI: std_bench reference artifact regenerated for the v5.277
  term_bench.py sandbox-PATH change; check hardened against xdist
  loads.

Test folds (all plain zero-fixture functions, drift-guard +
call-through wrappers; measured on CPU 2026-11-28, ~3.2 s combined,
the T57 benchmark pair dominating):

- test_v112_niche (T54 niche harness plugins: MCP wizard, tmux,
  everything-search; the tmux test self-skips loudly when tmux is
  absent).
- test_v114_blender_omi (T56 blender/omi harness plugins).
- test_v115_benchmark (T57 benchmark + report harness plugins).
- test_v119_voice_ui_drive (T61 voice dialog / terminal UI /
  auto-drive harness plugins).

## v5.277 (2026-11-27) - four more sidecar folds, gate exit-code fix, two Windows harness fixes

Daily-maintenance release. Note on process: the 2026-11-26 working tree
carried this same fold set plus these fixes under the v5.276 number and
passed both gates locally, but a concurrent automation instance overwrote
the tree before the commit, and upstream's own v5.276 (#319) landed
instead. That work is re-applied here on top of #320, together with the
concurrent instance's completed-but-uncommitted fold of
test_kda_k3_style (T137) and test_v5_stage_b (T17), which this tree
adopted and verified.

Test folds (TESTS 228 -> 232; sidecar backlog 101 -> 97):

- test_calibrated_router (T30), test_csa_learned (T93),
  test_csa_learned_h64 (T94) and test_kv_compress (T23) moved from
  EXEMPT to FOLDED in case_upstream_suites.py. All sixteen sidecar
  tests are plain zero-fixture functions; each wrapper is a drift-guard
  plus call-through. Measured wall-clock on CPU (2026-11-27): 19.5s /
  4.7s / 2.4s / 0.2s respectively, ~27s combined.

Fixes:

- tests/test_v5.py main() exit code: suite wrappers emit nested _pass
  rows, so a fully green run has len(RESULTS) > len(TESTS)
  (review_closure 5 rows / 1 entry, agentic_adapters 5 rows / 1 entry;
  surplus +8 at TESTS=232). The old
  `n_ok == len(RESULTS) == len(TESTS)` chain exited 1 even when every
  row passed. Now `n_ok == len(RESULTS) >= len(TESTS)`.
- tests/case_tbench_adapter.py _task(): write fixture files with
  write_bytes instead of write_text. Path.write_text(newline=None)
  translates \n to \r\n on Windows, inflating task.toml from 238 to
  255 bytes and breaking the byte-hash descriptor digests.
- eval/term_bench.py _sandbox_path(): append the directory of
  shutil.which("git") on Windows. The pinned minimal PATH covers Git
  Bash's /usr/bin but git.exe lives in /mingw64/bin, so term/32 failed
  with exit 127 ("bash: line 1: git: command not found"); observed
  2026-11-26, re-verified 2026-11-27.

## v5.276 (2026-11-26) - CHANGELOG catch-up for #296-#318 (agentic candidate run, Harbor contracts, T0 SFT data, CLAUDE.md)

No code change in this release: it records the merges that landed after
v5.275 without a CHANGELOG entry or a version bump (#311 is an issue,
not a PR).

- #296 agentic candidate-run results stay out of the public repo.
- #297 README: version history lists the actual last five releases.
- #302 Phase 3 trained-candidate run: mid_sft_v5.33 (360M BPE chat-SFT)
  on the five agentic tracks, index 0.000000, with OOD analysis and a
  grounded-chat control (docs/AGENTIC_MID_CANDIDATE.md).
- #303 docs/ROADMAP_2026Q4_V2: improvement plan; v1 technical details
  superseded, strategy unchanged.
- #304 examples/k31_reference_run.py: external reference row through the
  same five-track interfaces, per-call cost accounting, $1 abort, key
  fingerprint only; labelled as an external measurement and never mixed
  into our own Agentic Index.
- #305 long_horizon policy prompt uses the compact tool-call form, so
  strict-parser rejections no longer end every episode.
- #306 deps: torch 2.14.1 -> 2.15.0, numpy 2.5.4 -> 2.5.5 (single pin).
- #307 refactor: DecodeStrategy owns the use_mtp x thinking_budget
  exclusion; generate() keeps a compatible facade, default path
  bit-identical; four oracle sidecars folded into the daily gate.
- #308 Route A offline four-protocol distillation pipeline with
  eval-disjoint data, verified outcomes and decontam export gates.
- #309 docs: Terminal-Bench Phase 2 feasibility and Harbor-native route.
- #310 eval: pinned read-only Terminal-Bench 2.1 inventory (no native
  execution or scoring).
- #312 Harbor agent bridge core with isolation and native-inventory
  gates (synthetic-tested).
- #313 Harbor oracle / no-op smoke contracts (pinned task source,
  no-credential, image-digest and hashed-artifact gates).
- #314 stricter Harbor smoke contract gates (identity checks so a
  numeric 0 cannot pass as empty, TrialResult identity fields required).
- #315 Phase 2C decontamination ledger and result integration
  (synthetic contracts).
- #316 Phase 3.5 T0 harness-protocol SFT dataset builder, oracles wired
  into the agentic adapter gate; generated datasets are kept out of the
  repo.
- #318 CLAUDE.md: PR, version, test-location and public-text rules.

## v5.275 (2026-11-23) - CHANGELOG catch-up for #285-#294 (Agentic Index, calibration, review-plan closure)

No code change in this release: it records ten merges that landed after
v5.274 without a CHANGELOG entry or a version bump.

- #285 ci: torch pin selects 2.15.0 on Python 3.15+, keeps 2.14.1 on
  3.11/3.12.
- #286 tests: the distill-SFT sidecar reports 7/7 executed cases when
  the tokenizers-dependent CLI case runs and 6/7 when it skips.
- 92a3749 limitations: option-matrix and calibrated-prefetcher sidecars
  folded into the daily gate as documented smoke subsets (TESTS 218).
- #287 eval: agentic-index/1 contract (fixed weights, component/source
  provenance, deterministic --check; schema fixtures are not model
  evidence).
- #289 eval: native benchmark outputs (term_bench, swe_bench,
  evaluate_policy, hdl-bench/1, tool-recovery-run/1) adapted into
  agentic-component/1 descriptors with source-byte provenance; mismatched
  or scripted shapes are hard failures (TESTS 219).
- #290 review-plan closure: B1-2/B1-3/B1-4/B1-6 oracles
  (case_review_closure.py, TESTS 220), docs/CALIBRATION.md and
  docs/cost_per_verified_decision.md with their probes.
- #291 case_review_folds.py runs the T76 IndexShare, T79 mla-every and
  block-order sidecars daily (TESTS 223); docs/AGENTIC_BENCH.md.
- #292 first measured five-component run of examples/agentic_candidate_run.py
  on a toy candidate; adapter accepts integer evaluate_policy violation
  counts.
- #293 agent/outcome_calibration.py: OutcomeCalibrator rescales
  confidence from oracle-verified outcomes (never changes answers);
  case_outcome_calibration.py registered (TESTS 224).
- #294 the three case_review_folds sidecars move from EXEMPT to FOLDED
  in the registry (109 folded / 103 exempt, 212 files).

## v5.274 (2026-11-22) - MoE config table / API distillation / clamped SwiGLU sidecars folded into the suite

Daily-maintenance fold of three more sidecar suites into the mandated
daily gate (TESTS 213 -> 216): test_moe_config_table (OS6: vendor
reference rows within 4% of stated total parameters, closed-form expert
counts, candidate search near 30B-A3B; 3 functions, ~0.0 s),
test_api_distill (T121: top-k alignment oracles exact/renormalised,
sparse_kd_loss value+gradient vs hand-written soft CE, verified-sample
collection rate, simulated top-k API on a real model, committed 3-seed
probe artifact; 5 functions, ~4.9 s) and test_clamped_swiglu (T106:
gpt-oss clamped-SwiGLU — defaults unchanged, independent swiglu
re-implementation oracle, activation bound [-42, 56], huge-limit SiLU
reduction, cached-decode == full forward, validation loud errors; 6
functions, ~0.7 s). All three are plain zero-argument functions — no
pytest import, no fixtures, no sockets, no CUDA, no subprocess — each
verified standalone on the 2026-11-22 tree before wrapping (combined
~5.6 s, so the gate's budget is untouched). FOLDED 101 -> 104, EXEMPT
111 -> 108, coverage guard still locks 212 files. TESTS baseline note:
the previous release's "TESTS 212" predates upstream #287 (Agentic
Index suite), which raised the gate to 213 before this fold.
test_calibrated_prefetcher was triaged and stays EXEMPT for now: it
passes standalone but needs ~47 s of real training loops in its
stable/chaos arms, which would materially grow the mandated gate —
same discipline as test_option_matrix (~157 s); both need slimmed
smoke subsets before folding.

Also fixed one upstream portability break found by this machine's gate:
#287's case_agentic_index.py ran its CLI --check subprocess with
text=True but no explicit codec, so on a cp950 Windows host the child's
banner (0xE2 lead byte of a UTF-8 em-dash) crashed the reader thread
with UnicodeDecodeError and checked.stdout came back None at
returncode 0 (TypeError: argument of type 'NoneType' is not iterable).
UTF-8 CI never saw it. Both subprocess.run calls now pass
encoding="utf-8", errors="replace" — same explicit-UTF-8 precedent as
the v5.269 JSONL reads. Quantified: repro shows rc=0, stdout=None,
stderr='' with a UnicodeDecodeError in subprocess._readerthread; with
the fix the suite passes all 4 oracles.

## v5.273 (2026-11-21) - Attn-res / longctx / grounded-replay / RLCD / mini-bench sidecars folded into the suite

Daily-maintenance fold of five more sidecar suites into the mandated
daily gate (TESTS 204 -> 209): test_attn_res (T12 attention-residual
mixer oracles; 1 function), test_longctx (needle-probe depth pins and
seeded corpus determinism; 1), test_grounded_replay (T39: the recorded
grounded trajectory re-verifies on a fresh GroundingGate, tampered
observations caught; 2), test_rlcd_head (T35: the head recovers the
right/wrong separation from outcomes alone while the model's own
confidence claim stays pinned at ~0.9999, confident-wrong penalized;
2) and test_mini_bench (v5.42 Phase 3.3: accuracy measured not
assumed, task-schema loud errors, perfect-stub 10/10 with an exact
per-benchmark split; 3). All five are plain zero-argument functions —
no pytest import, no fixtures, no sockets, no CUDA, no subprocess —
and each was verified standalone before wrapping (combined wall time
~1.2 s, so the gate's budget is untouched). FOLDED 93 -> 98, EXEMPT
119 -> 114, coverage guard still locks 212 files. test_option_matrix
was triaged and stays EXEMPT for now: its pairwise matrix runs 465
combos in ~157 s on this machine, which would materially grow the
mandated gate — it needs a slimmed smoke subset before folding.

## v5.272 (2026-11-21) - H4 reward audit, KL-anchored H4 RL, 50-task terminal eval

Catch-up entry for #280, #281 and #282, which were merged without a
version bump or CHANGELOG entry.

#280: `helioslm_v5/eval/hdl_reward.py` treats the random-simulation
reward as an auditable approximation: `simulate` takes a deterministic
seed, `mutants` makes deterministic one-token mutants without touching
comments or the module header, `formal_equiv` resolves survivors through
a Yosys miter/SAT check (`True` proven equal, `False` counterexample,
`None` unproven / tool failure), and `audit_task` classifies mutants as
killed, equivalent, false-accept, unknown or invalid across seeds.
`examples/hdl_rl_hf.py audit --formal` writes the pre-RL gate summary;
`docs/HDL_BENCH.md` fixes the reward-audit and follow-up gates.

#281 (docs only): `docs/H4_KL_RL_RUNBOOK.md`, `docs/AGENTIC_EVAL_PLAN.md`,
`docs/K31_DISTILL_PLAN.md`.

#282: `hdl_rl_hf.py train --kl-coef/--ref` adds the k3 KL penalty against
a frozen bf16 reference (0 keeps the no-reference control arm, `kl` is
logged per round); `term_bench.py` grows to 50 tiered tasks with
no-op / reference / trap controls (std_bench reference now 16 gates);
harness core contracts documented and tested.

Fix: `test_harness_deep_suite` drift guard now registers the new
`test_context_lookup_and_failed_plugin_contract` (5 sidecar tests); #282
added the function without registering it, which failed the daily gate.

## v5.271 (2026-11-17) - Agent-layer / SWE / tool-recovery sidecars folded into the suite

Daily-maintenance fold of five more sidecar suites into the mandated
daily gate (TESTS 197 -> 202), all agentic-eval themed: test_agent
(v5.23 agent layer — tool-call schema/parser roundtrip and boundaries,
tool equivalence, bitwise replay, env oracles, termination, routing
monotonicity, gate bounds, parse-error recovery; 9 functions),
test_swe_bench (SWE task gates; 4), test_swe_agent_rl (action masks,
env semantics, memo-key soundness, rollouts, scripted policies, SFT
warm start, training artifact; 7), test_tool_recovery (strict input
unchanged, 7 repairable classes, 6 not-repaired classes, 3000-case
fuzz; 4) and test_harness_deep (state across plugins, full preset
wiring, effect-log audit view, multi-step pipeline; 4). All five are
plain zero-argument functions — no pytest shim needed; each was
verified standalone before wrapping. FOLDED 86 -> 91, EXEMPT 126 ->
121, coverage guard still locks 212 files. test_term_bench was triaged
and stays EXEMPT: it binds 127.0.0.1 through ThreadingHTTPServer, the
same exemption class as test_openai_stream_smoke.

## v5.270 (2026-11-16) - cuDNN fused attention for the JAX pretrainer on GPU

`examples/jax_pretrain_tpu.py --attn auto` now probes cuDNN fused
attention (`jax.nn.dot_product_attention(implementation="cudnn")`,
forward and backward, GQA without repeating K/V) when it runs on an
NVIDIA GPU, and falls back to plain XLA attention if the probe fails;
`--attn cudnn` forces it. The first 1 x H100 run of the own 0.3B base
with XLA attention reached 52.5k tok/s (13% MFU), which puts 6B tokens
at ~32 h; the T x T score tensor is no longer materialised. TPU
behaviour (Pallas flash probe) is unchanged.

## v5.269 (2026-11-14) - Harness / benchmark / GRPO / distill-agent sidecars folded into the suite

Daily-maintenance fold of five more sidecar suites into the mandated
daily gate (TESTS 192 -> 197): test_harness (agent harness: context
dependency injection, effect replay, plugin composition, grounded loop;
4 functions), test_benchmark (three-modes benchmark; 1 function),
test_grpo_length (length-penalty stages, overlong buffer/filter,
defaults, validation refusals; 6 functions), test_grpo_u1 (hand-written
update parity, token-level loss, no-std normalization, zero-adv group
filtering, TIS, clip-higher; 7 functions) and test_distill_agent (D4
agent-trajectory distillation through hsh; 5 functions). The first four
needed no shim. test_distill_agent now carries the in-file pytest shim
(raises only, pattern from test_cpt_plan.py) and its two JSONL reads are
explicitly UTF-8 — the zh-TW task rows crashed under the Windows cp950
default codec (UnicodeDecodeError at tf.read_text(); same fix class as
the v5.263 distill-filter CLI read). FOLDED 81 -> 86, EXEMPT 131 ->
126, coverage guard still locks 212 files.

Same-day repair in the upstream v5.268 fold: test_jax_pretrain.py
imported pytest bare, so test_jax_pretrain_suite crashed the daily gate
with ModuleNotFoundError wherever pytest is absent (this repo's mandated
runtime). The file now carries the in-file pytest shim (raises / approx
scalar / importorskip — exactly the three features it uses). Its wrapper
also gc.collect()s before each TemporaryDirectory cleanup: MixtureLoader
keeps np.memmap handles on shard files and a reference cycle delayed
their release past cleanup, failing with WinError 32 on s.bin under
Windows. Both fixes verified by re-running the wrapper standalone.

## v5.268 (2026-11-13) - Own 0.3B base: JAX/TPU pretraining path

New `helioslm_v5/src/training/jax_pretrain.py`: a dense Llama-shaped
decoder in plain JAX (RMSNorm, RoPE in the HF rotate_half layout, GQA,
SwiGLU, tied embeddings; layers under `lax.scan` + remat, chunked
cross-entropy, optional Pallas flash attention on TPU), AdamW without
optax, warmup + cosine LR, a resumable multi-source `MixtureLoader` that
pulls token shards from a private HF dataset one at a time, `.npz`
checkpoints and `export_hf` to a standard `LlamaForCausalLM`.
`examples/jax_pretrain_tpu.py` trains data-parallel over all local
devices with grad accumulation, a decay-phase mixture, `--max-hours`
clean stop and HF checkpoint resume (Kaggle 9-hour sessions);
`examples/own_base_shards.py` cuts `fetch_mixture.py` output into
uint16 shards + val split + mixture files;
`examples/notebooks/kaggle_tpu_own_base.ipynb` runs it on a free TPU
v5e-8. Mixture `data/mixtures/own_base_0p3b_v1.json`, plan in
`docs/OWN_BASE_0P3B.md`. `test_jax_pretrain.py`: loader weights /
advance / exact resume, checkpoint round trip, LR schedule, sharding,
mixture validation (numpy only); with jax installed also chunked loss
== full loss, causality, export vs an independent numpy Llama forward,
and a cut-and-resumed training run ending bit-identical to a straight
one (CI has no jax, so those three skip there). The shard upload
falls back to `upload_folder` on huggingface_hub 2.x, which dropped
`upload_large_folder` (the first full data run lost its upload to it).
## v5.267 (2026-11-12) - sft_hf: Liger kernels on by default

`examples/sft_hf.py train` now patches the model with Liger kernels
(`--liger`, default on; `--no-liger` turns it off) before LoRA or
freezing. On the H4 LoRA job (Gemma 4 E4B, seq 4096, micro-batch 1 x 8,
one A40) a step went from 39.9 s to 34.5 s (x1.15); loss over 12 steps
moved +0.29 %. `apply_liger` never raises: without `liger-kernel`, or for
a model Liger does not patch, training continues and logs the reason.
`liger-kernel` stays optional (install with `pip install --no-deps
liger-kernel`). One new test in `test_hdl_train_eval.py`.

## v5.265 (2026-11-11) - OT bug-fix bench: per-task timing and failure stage (H4 repair baseline)

`OTScorer.score` now records the failure stage of every answer (`fail`:
`no_module`, `convert` = sv2v / file assembly, `synth` = Yosys,
`not_equivalent`, `gold`) and `ot_bugfix_bench.fail_type` classifies
older score files from their error text. `examples/ot_bugfix_run.py`
`generate` writes `<out>.meta.json` (wall seconds, answer length per
task), `score` adds per-sample `seconds` and a `fail_types` table, and
the new `report` subcommand joins tasks with several score files into a
per-task CSV. Baseline on the 179 saved tasks: H4 RL passes 6 (no
bug-fix task; 71 convert, 29 synth, 73 not equivalent), stock E4B-it 59.
Two new plain-function tests in `test_ot_bugfix_bench.py`. Tracks #269.

## v5.264 (2026-11-11) - Chat-tuned / CSA / DSA / disagg / env sidecars folded into the suite

`case_upstream_suites.py` gains wrappers for `test_chat_tuned` (1 func;
T21 tuned-artifact summary), `test_csa` (7; ratio-1 == dense,
slow-reference match, causality + selection, padding exclusion, no
gradient through top-k, v4 stack preset, committed A/B slice),
`test_dsa` (1; T11 two-layer DSA oracle), `test_disagg` (1; T13
disaggregated serving module), `test_disagg_pareto` (3; T18 Pareto
front logic, round-robin gate + cache-aware finding, committed report
reproduces), `test_envs` (5; constructed-truth math env, literal-only
code env, alignment audit, batch routing, loud batch errors) and
`test_file_env` (4; all families solved, longer budgets, deterministic
sampling, replay tamper detection). All seven are plain zero-argument
functions — no pytest import, no fixtures, no sockets, no CUDA — so no
shims were needed; each was verified standalone on the managed runtime
before folding. `FOLDED_SIDECARS` goes 71 -> 78 files and the legacy
EXEMPT list drops the same seven (133 remain; 211 sidecar files on
disk, all accounted for by the coverage guard). The daily TESTS
registry grows to 189 entries.
## v5.263 (2026-11-10) - Calibration/cost sidecars folded; Windows CRLF-digest and path-separator fixes

`case_upstream_suites.py` gains wrappers for `test_calibration_board`
(4 funcs; T88 hand-computed auroc/brier oracles, loud validation,
null-conf rows, committed board reproduces), `test_cost_per_task` (5;
T85 loud record validation, cost-front math, score audit, committed
artifact provenance, CLI regen), `test_data_quality` (7; zh variant,
heuristics, classifier, filters, mixture, CLI — prepare_data_filters
self-skips without the optional 'tokenizers' package), `test_chat`
(10; v5.30 dual-mode parse, tool/compose tasks, error recovery,
transcript memory, replay roundtrip), `test_agent_workflow` (2) and
`test_decision_head_integration` (3). `FOLDED_SIDECARS` goes 61 -> 67
files and the legacy EXEMPT list drops the same six (144 remain; 211
sidecar files on disk, all accounted for by the coverage guard). The
daily TESTS registry grows to 178 entries.

Folding the two provenance suites surfaced two real Windows platform
bugs, both fixed rather than exempted:

1. The pinned provenance digests were computed on Linux (LF bytes). A
   Windows worktree holds the same JSON with CRLF, and the byte-exact
   `sha256_file` reported a false "input drifted". Quantified on
   `benchmarks/api_probe_deepseek_2026-10-04.json`: worktree CRLF hash
   `104978f55d2d…`, pinned LF hash `9bd4ae7d5b…` (identical after
   `\r\n` → `\n` normalization). Both eval modules gain
   `sha256_text_file` (LF-normalized hashing for text artifacts only;
   the toy .pt checkpoint digest stays byte-exact), the two tests use
   it for JSON inputs, and `examples/calibration_board.py --check`
   compares content with line endings normalized.
2. `build_board` keyed inputs with `str(p.relative_to(root))`, which
   yields backslashes on Windows and made `--check` report a false
   stale board. Now `.as_posix()`.
## v5.262 (2026-11-09) - Chat commands pass enable_thinking=false explicitly

The 26B chat tiers now ship the helioslm-chat-g26b-short weights
(tw-preview-8). With llama-server `--reasoning-budget 0` alone, 2 of 15
short prompts opened with a literal `<|turn>` / `<|turn>thought` and ran
to the token limit; adding `--chat-template-kwargs
'{"enable_thinking":false}'` gave 0 of 15 (same file, same prompts).
`package.NO_THINK_SERVER` holds both flags; package READMEs, the download
page commands (`_cmd`, `_offload_html`) and docs/LOCAL_RUN.md use it.

## v5.261 (2026-11-09) - 26B chat on 8 GB GPUs (expert offload)

The download page offers the L24 26B-A4B Q4_K chat file in the L8 row too,
run with llama.cpp `--n-cpu-moe 24`: the experts of the first 24 of 30
layers stay in system RAM (32 GB needed). Measured with llama.cpp
full-cuda, `-c 16384 -fa on -ctk q8_0 -ctv q8_0`: 5.7 GB VRAM (5.9 GB at
32K), 34 tok/s decode on an A40 with 7 Xeon cores; `--cpu-moe` 2.7 GB /
30 tok/s; MTP only +4% here, so the tip is not repeated for this mode.
`cloudflare.OFFLOAD_8GB` holds the numbers, `_offload_html` adds the run
guide paragraph and command, `SPEED` gets the L8 26B row, package READMEs
of MoE files get the 8 GB command, and docs/LOCAL_RUN.md the same notes.
Same weights and file as L24, so no new download is published.

## v5.260 (2026-11-09) - Grounding / decision / DPO sidecars folded into the suite

`case_upstream_suites.py` gains wrappers for `test_grounding` (7 funcs;
T33 confabulation replay, env families, determinism, escalate path,
unknown-task pass-through, finish grounding, premature-finish
escalation), `test_decision` (5; T27 schema enforcement, choice route,
gate.ask, pi-warden serial default, additive contract),
`test_copy_curriculum` (4; T36 echo env / ChatSession flow / dataset
builder / determinism), `test_dpo` (6; log-2 equal-policy loss, manual
computation, chosen-preference training, frozen reference, loud errors,
tokenizer path), `test_decision_head` (4; single-pass questions,
separable states, Brier binding, batch==single) and
`test_first_k_dense` (6; default unchanged, layout/params, decode ==
full, routing stats, hybrid + HC composition, validation). All six are
plain zero-argument functions — no pytest import, no fixtures, no
sockets, no CUDA — so no shims were needed; each was verified
standalone on the managed runtime before folding. `FOLDED_SIDECARS`
goes 51 -> 57 files and the legacy EXEMPT list drops the same six (154
remain exempt; 211 sidecar files on disk, all accounted for by the
coverage guard). The daily TESTS registry grows to 168 entries.
## v5.259 (2026-11-08) - HDL eval: model-written testbenches for CVDP (--gen-tbs)

`examples/hdl_eval_all.py --gen-tbs OUT` loads the model, writes `--tb-n`
self-checking testbenches per problem of `--benches` (CVDP included) from
the problem text alone, saves them as `{bench: {key: [tb, ...]}}` and
exits. The testbenches are then run offline on CPU against saved
`--samples` to pick one answer per problem, so the selector can be
measured before any more GPU time. No golden design or benchmark harness
is shown to the model. `select_tb` now shares the new `gen_tbs` helper.
## v5.258 (2026-11-08) - Oracle guard, think and docs sidecars folded into the suite

`case_upstream_suites.py` gains wrappers for `test_oracle_guard`
(5 funcs; answer-key write/read blocks, prefix-sibling escape, no
self-grading, empty protected set is loud), `test_think` (5; tri-mode
parse, session flow, experience recall/reuse, replay compat),
`test_thinking_budget` (5; default unchanged, budget oracle, state
machine, truncation helpers, A/B artifact), `test_three_modes`
(1; T19 report oracles) and `test_skill_docs` (1; validator). All five
are plain functions — no pytest import, no fixtures, no sockets, no
CUDA — so no shims were needed. `FOLDED_SIDECARS` goes 44 -> 49 files
and the legacy EXEMPT list drops the same five (162 remain exempt; 211
sidecar files on disk, all accounted for by the coverage guard).

## v5.257 (2026-11-07) - UVM bench: [DONE] fence fix, Verilator rules, repair check

`uvm_bench.extract_tb` now treats a `[DONE]` line with a closing code
fence glued to it (`[DONE]` followed by three backticks, as Nemotron 3
Ultra writes it) as the end tag. Before, the line stayed in the
testbench and every such answer failed to build with "syntax error,
unexpected '['". Re-scoring the 24 saved Nemotron UVM answers locally
(Verilator 5.052): build 2/24 either way; the remaining build failures are
the model's (missing `import uvm_pkg::*`, clocking-block modports) or
Verilator gaps (interface declared inside a module).

The UVM prompt rules now say what Verilator 5.052 needs (`import uvm_pkg::*`
and the macros include at the top, interfaces at file scope, no clocking
blocks or modports, locals at the start of a block, no TopModule
redeclaration): 9 of the 24 Nemotron answers lacked the import and 15
redeclared TopModule. `hdl_eval_all.uvm_check` lets `--repair-rounds`
resend a failing UVM answer with its Verilator build errors, or the UVM
errors it reports on the design given in the prompt; mutant results are
never shown.

## v5.256 (2026-11-07) - CVDP harness: services run in working_dir, commented OSS Dockerfiles run

`cvdp_bench.run` now runs each compose service in its `working_dir`
(upstream `/code/rundir`) instead of `/code`. The cid007 lint / area
datapoints write `synth.log` and `lint_results.log` there, so every one of
them failed with "No such file" and the category scored 0/40. `unsupported`
now accepts a Dockerfile that is `FROM __OSS_SIM_IMAGE__` plus comment
lines; 19 v1.1.0 datapoints were skipped for that alone (283 -> 302
runnable). Re-scoring the saved Nemotron best-of-8 consensus samples with
no new generation: cid007 0/40 -> 20/40, CVDP 123/283 (43.5%) -> 144/283
(50.9%); no datapoint that passed before fails now. Pod job note: CVDP
needs Verilator on PATH (cid007 lint), not only the UVM bench.

## v5.255 (2026-11-07) - Merge, MHC and BPE sidecars folded into the suite

`case_upstream_suites.py` gains wrappers for `test_merge` (7 funcs;
linear / task-arithmetic / TIES oracles, validation refusals, the
`merge_checkpoints.py` CLI round-trip, top-k union KL and MOPD
selectors), `test_mhc` (4 funcs; residual-equivalent init, gradient
flow, manifold non-expansion, per-T capacity), `test_mhc_sinkhorn`
(6 funcs; off-by-default identity, constraint stability under extreme
inputs and training, decode == full forward, the static-HC fold
regression) and `test_bpe` (7 funcs; round-trip fidelity, OOV bytes,
specials, save/load, determinism + vocab cap). All four are plain
functions — no pytest import, no fixtures, no sockets, no CUDA — so no
shims were needed. `FOLDED_SIDECARS` goes 37 -> 41 files and the legacy
EXEMPT list drops the same four (170 remain exempt; 211 sidecar files
on disk, all accounted for by the coverage guard).

## v5.254 (2026-11-06) - Gemma 4 E2B / E4B and Grok 2 teacher rows

The four big US vendors checked as teacher sources. Their closed models
(Gemini, GPT, Grok, Claude) stay out of `eval/teacher_license_audit.py`:
their API terms forbid training competing models.
- `google/gemma-4-E2B`, `google/gemma-4-E4B`: allowed. They are the
  route B student base and the KD teacher of the v1.0 L-Edge pilot, but had
  no row. Hub cards say apache-2.0; the repositories have no LICENSE file to
  hash, and Google's Open Source Blog (2026-04-02) states Gemma 4 is the first
  Gemma under Apache 2.0. The `gemma-4-31B-it` row's "confirm" note is
  updated accordingly. Earlier Gemma (Terms of Use) is not covered.
- `xai-org/grok-2`: not allowed. The xAI Community License (hash pinned
  from a live fetch) forbids using the materials, derivatives or outputs,
  including generated data, to train or improve any large language or
  general-purpose model (s.2(b)).
- OpenAI's `gpt-oss-120b` (Apache-2.0) was already a pinned, allowed row.
- Test `test_2026_11_06_vendor_rows` (also in the daily gate's
  `test_teacher_license_audit_suite`).

## v5.253 (2026-11-06) - Qwen3.6-35B-A3B as a local teacher on an 8 GB laptop GPU

`examples/distill_local_3070.ps1` (Windows PowerShell) runs D1 teacher
generation on an RTX 3070 Laptop (8 GB VRAM, 40 GB RAM). Kimi K2.6 does not
fit there: its smallest practical GGUF is about 340 GB.
- llama-server serves `unsloth/Qwen3.6-35B-A3B-GGUF` `UD-Q4_K_M` (22.1 GB,
  Apache-2.0, base model `Qwen/Qwen3.6-35B-A3B`; revision `a483e9e6` pinned).
  `--cpu-moe` keeps the experts in system RAM and the rest on the GPU;
  `-NCpuMoe N` moves the experts of later layers back to the GPU while
  they fit. KV cache in q8_0, flash attention on, `--jinja` for the Qwen
  chat template, `--reasoning-format deepseek` so the reasoning comes back
  as `reasoning_content`, `--alias Qwen/Qwen3.6-35B-A3B` so the served name
  matches `distill_gen.TEACHERS["qwen3.6-35b-a3b"]`.
- `distill_generate.py generate` then talks to it as a self-hosted
  (`vllm`) endpoint on 127.0.0.1: licence gate, thinking switch, resume,
  limits and token stats as on a pod. A local endpoint also passes the
  v5.215 medical-data guard.
- The model is not downloaded unless `-Download` is given (then with the
  `hf` CLI at the pinned revision); the server is stopped on exit, and
  the script prints output tokens per second of wall time.
- Not run on the laptop yet: speed and the best `-NCpuMoe` are still to be
  measured there (docs/LOCAL_RUN.md section 7).
- `tests/test_distill_local_3070.py` (4 tests):
  - the script's alias, served name and GGUF repo match the teacher table,
    and the licence row allows the teacher;
  - the server flags are present, and every `distill_generate.py` flag the
    script passes exists;
  - against a stand-in answering in llama-server's shape, records carry
    the reasoning, token counts and served name, and requests carry the
    Qwen thinking switch;
  - a medical manifest is accepted for the local endpoint.
  It binds 127.0.0.1, so it is listed in `EXEMPT_SIDECARS` like
  `test_openai_stream_smoke`.
## v5.252 (2026-11-06) - Simulation votes for CVDP answers too

`examples/hdl_eval_all.py --select consensus --vote-cvdp` also picks CVDP
answers by simulation votes. Among the samples that pass the CVDP compile
check, it keeps the one that is random-simulation equivalent to the most
others; the vote runs on each sample's `hdl_reward.extract_answer` code.
Without the flag, CVDP keeps the first sample that passes the check, as
before. `select_consensus` gains a `vote_checked` argument. New test:
`test_select_consensus_votes_cvdp_when_asked`.


## v5.251 (2026-11-06) - Four more sidecars folded into the suite

**Sidecar fold-in.** `case_upstream_suites.py` gains wrappers for
`test_teacher_license_audit` (8 funcs; includes the v5.239 Kimi-K3.1-Pro
row), `test_pretrain_pilot` (8 funcs), `test_review_regressions`
(8 funcs, parametrize + monkeypatch shims) and `test_cloudflare_bundles`
(7 funcs, fixture + parametrize + raises shims). `FOLDED_SIDECARS` goes
14 -> 32 files in this round and the legacy EXEMPT list drops the same
four (175 remain exempt; upstream's own folds of `test_mlx_mac` (v5.245)
and `test_serving_monitoring` (v5.250) plus the `test_prune_kd_gemma4`
exemption bring the merged map to 34 folded / 176 exempt).
`test_distill_gen` stays exempt on purpose: its CLI tests bind
127.0.0.1, the same class of exemption as `test_hsh_web` and
`test_openai_stream_smoke`. (Drafted 2026-11-05 as v5.240; upstream
landed v5.240-v5.250 first, so this release is v5.251.)

**Harness import fix.** `case_harness_repair.test_harness_memory_sqlite_fs_repair`
failed after v5.236 moved `harness/` into `helioslm_v5/harness/` because
the test only put the agent directory on `sys.path`. It now inserts the
package directory too.

**Windows compatibility.** `src/export/cloudflare.py` adds
`encoding="utf-8"` to four text I/O calls (`build_site`'s `write_text`
crashed with UnicodeEncodeError on cp950 machines when writing '≤').
`tests/test_cloudflare_bundles.py` and `tests/test_pretrain_pilot.py`
get matching UTF-8 fixes, and the pilot test releases `np.memmap`
handles (`del` + `gc.collect()`) before `TemporaryDirectory` cleanup,
which Windows refuses while a mapping is open (WinError 32; Linux
tolerates it, which is why upstream never saw it).

**Upstream suite repair.** The v5.245 `test_mlx_mac` sidecar (folded by
upstream into `test_mlx_mac_suite`) assumed pytest and a UTF-8 locale:
it did a bare `import pytest` and wrote/read pages and `mac.json`
without an encoding. On a Windows cp950 machine without pytest the
suite failed at import, then on Big5/UTF-8 mismatches. The file now
carries the in-file pytest shim (raises only — the one feature it
uses), and `export/mlx.py`, `examples/package_mlx.py` and the test
itself do their text I/O as UTF-8 explicitly.

## v5.250 (2026-11-06) - Production serving load test and monitoring stack

New `serving/loadtest.py`: streaming load test for an OpenAI-compatible
vLLM server (chat and ~3k-token RAG scenarios, concurrency sweep, soak
mode); prints TTFT / inter-token / end-to-end p50-p99, per-user and
aggregate tok/s and errors per level. New `serving/monitoring/`:
docker-compose stack for one GPU server (vLLM, nvidia_gpu_exporter,
Prometheus, Alertmanager, Grafana with a provisioned dashboard) and 11
alert rules. Measured on L40S, A100 80GB and RTX PRO 6000 with vLLM
0.33.0 (`docs/SERVING_GPU_TEST.md`): RTX PRO 6000 with FP8 + MTP carried
64 concurrent chat users at ~83 tok/s each (4,492 tok/s total, TTFT p95
0.10 s), 15-minute soaks ran with zero errors, and FP8 matched BF16 on a
1,675-question TMMLU+ sample (70.6% vs 70.9%, within noise). The monitoring stack was
run against the live servers (all alert queries returned data; stopping
vLLM fired VLLMDown). New test `test_serving_monitoring` pins the alert
and dashboard metric names to vLLM 0.33.0.

## v5.249 (2026-11-06) - Prune and distil a Gemma 4 student (v1.0 L-Edge pilot)

New `examples/prune_kd_gemma4.py`. `prune` scores layers by block influence
(1 - cos(in, out)), hidden channels by mean |x| after the pre-attention and
pre-FFN norms, and FFN channels by mean |x| into `down_proj`, on calibration
windows from a fetch_mixture.py directory. It then writes a smaller
`Gemma4ForCausalLM` (default: 8 non-shared + 8 KV-shared layers, hidden
1024, FFN 4096, about 0.55B parameters without the per-layer embedding
table) whose every tensor is a slice of the source. The last non-shared
layer of each attention type is always kept, so the KV-shared layers read
the same source as before, and the scales tied to `hidden_size` are
compensated. `kd` trains the student on the forward KL to a teacher with the
same tokenizer (soft cap on both), a chunk of rows at a time with
recomputation, AdamW and a WSD schedule sized from the measured step time
(`--hours`). Test `helioslm_v5/tests/test_prune_kd_gemma4.py` (tiny E2B-shaped
model: identity prune is exact, the pruned model loads and generates,
chunked KL equals the full KL and its gradient, KD lowers the KL).

## v5.248 (2026-11-05) - HDL eval on several GPUs

`examples/hdl_eval_all.py` now starts vLLM with `tensor_parallel_size`
set to every visible GPU, or to `HDL_TP` when that is set. A
single-GPU pod behaves as before. This is needed for models that only
fit across several cards, for example a 550B MoE in NVFP4 on 4 B200s.

## v5.247 (2026-11-05) - Pick HDL answers with model-written testbenches

`examples/hdl_eval_all.py --select tb --tb-n 2` asks the model for `--tb-n`
self-checking testbenches per VerilogEval / RTLLM problem, written from the
problem text alone (the prompt asks for expected values worked out from the
spec and an `ERRORS <n> CHECKS <m>` line). Each compiling sample runs under
each testbench (Icarus). The pick is the sample with the most zero-error
testbenches, then the highest fraction of checks passed, then the v5.252
simulation votes (CodeT-style). A testbench under which no sample runs is
ignored. CVDP keeps the first sample that passes its compile check. The
testbenches go to `<out>.tbs.json`, and the counts to `select_stats`.
Background: on gpt-oss-120b, 8 samples with v5.252 consensus scored
VerilogEval 0.789, against a per-sample mean of 0.785 and a pass@5 of 0.877,
so the votes alone did not find the right answer. New `tb_pick`,
`select_tb`, `run_tb` and test
`test_tb_pick_prefers_candidates_passing_model_testbenches`.

## v5.246 (2026-11-05) - MLX quantization recipes for the Mac builds

Plain MLX 4-bit breaks Gemma 4 E4B (held zh-TW PPL 23.2 vs 5.71 for bf16
and 8-bit; it repeats the prompt): the per-layer embedding projections do
not survive 4-bit or even 8-bit. `mlx.quant_predicate(recipe)` and
`package_mlx.py --recipe 4=e4b-small` keep those projections in bf16,
embeddings at 4-bit and the other layers at 6-bit: PPL 5.87 at 5.29 GB,
small enough for an 8 GB Mac (now the 8 GB row, `mac-preview-2`).
`emb8` (embeddings 8-bit) is the 26B-A4B 4-bit recipe. New test
`test_quant_recipes`.

## v5.245 (2026-11-05) - Mac (Apple Silicon) MLX downloads

New `src/export/mlx.py`: `bundle_mlx` zips an MLX model directory
(`mlx_lm.convert -q --q-bits N` output) as one folder plus a README with
the mlx-lm and LM Studio steps; `mac_section` writes the download page's
"Mac（Apple Silicon）· MLX" table by unified memory (8 GB → E4B 4-bit,
16–24 GB → E4B 8-bit, 32–48 GB → 26B-A4B 4-bit, 64 GB+ → 26B-A4B 8-bit;
Intel Mac → L-Edge GGUF on CPU); `build_site(mac_entries=...)` adds it and
a `mac` list to `packages.json`, and `add_mac_to_site` adds it to an
already built site without re-bundling the GGUF tiers.
`examples/package_mlx.py` converts, zips and updates the site;
`docs/LOCAL_RUN.md` gains a Mac MLX section. `fix_mlx_config` adds
`global_head_dim` / `num_global_key_value_heads` from
`text_config.per_layer_config` before converting (our 26B-A4B checkpoints
otherwise fail in mlx-lm 0.32 with a `k_proj` shape error). New tests
`test_mlx_mac.py`.

## v5.244 (2026-11-05) - Empty teacher answers are errors; non-SSE streams

The second Kimi K3.1 Pro pilot (`--stream`) wrote 1,100 records with no
text and 0 tokens in 15 minutes: the hosted endpoint did not answer with
server-sent events, `OpenAICompatAdapter.from_sse` skipped every line,
and `distill_gen` stored the empty result as an answer. Now `from_sse`
reads a body with no `data:` events as one ordinary JSON completion, or
raises `LLMError` with the first 300 characters of what came back, and
`distill_gen` treats an answer with no content, reasoning or tool call as
a transient failure (retried, then logged to `.errors.jsonl`).

## v5.243 (2026-11-05) - Free system RAM note in the local-run guide

A Windows test of the L8 package (RTX 4060 8 GB, 16 GB RAM, Ollama
0.40.13): download, SHA-256 check, `tar -xf` and `ollama create` work
as written, but loading failed with `unable to allocate CUDA_Host
buffer` (and, at 8K context, `ptxas fatal: Memory allocation failure`)
because only about 1 GB of system RAM was free; VRAM had 7 GB free.
The guide now says to keep about 3-4 GB of system RAM free besides
VRAM, and names both errors as a RAM problem that a smaller `-c` does
not fix.

## v5.242 (2026-11-05) - distill_gen retries hosted-API errors, --stream

`distill_gen._retryable` now recognises the `LLMError` the OpenAI-compatible
adapter raises: a 429 / 5xx (or a dropped connection) from a hosted teacher
API is retried with backoff, where before it was recorded as an error on
the first attempt. `distill_generate.py generate --stream` (GenConfig.stream)
reads the answer as server-sent events, for hosted endpoints whose proxy
answers long non-streamed requests with 502. Found on the Kimi K3.1 Pro
pilot: 2,000 of 2,000 requests failed with an unretried 502.

## v5.252 (2026-11-06) - Best-of-n HDL answers without the answer key

`examples/hdl_eval_all.py --select consensus --n 8` submits one answer per
problem from the samples (after any `--repair-rounds`): for VerilogEval and
RTLLM, the sample whose code compiles and is random-simulation equivalent
(`hdl_reward.simulate` of one candidate against another) to the most other
samples; for CVDP, the first sample that passes its compile check. No
golden design or benchmark testbench is used to choose; the result is
scored as pass@1 of the picked answer, and every sample goes to
`<out>.all.samples.json`. New `consensus_pick` / `select_consensus` and test
`test_consensus_pick_and_select`.

## v5.240 (2026-11-05) - LoRA merge folds in place

`training/lora.merge_lora` used to build a new `nn.Linear` for every
adapted module while the list of wrappers kept every original weight
alive, so the merge needed a second full copy of the model. A 31B LoRA
run on a 96 GB card finished training and then died with CUDA OOM in the
merge, before `final/` was written. `LoRALinear.merged()` now adds
`B A` into the base weight in place and returns the base module; the
merge drops each adapter and its gradients as it goes, and `sft_hf.py`
clears gradients and the CUDA cache first. New test
`test_merge_lora_folds_in_place_without_copying_the_weight` (in the daily
gate's `test_lora_suite`).

## v5.239 (2026-11-05) - Kimi K3.1 Pro teacher row

`eval/teacher_license_audit.py` adds `moonshotai/Kimi-K3.1-Pro` (released
on the Hub 2026-11-02; 2.78T parameters, 1.56 TB of weights). The Kimi
K3.1-Pro License is the Kimi K3 licence with the name changed: display
clause over 100M MAU or US$20M monthly revenue, a separate agreement for
large Model-as-a-Service businesses, internal use exempt, nothing on outputs
or on training other models. Hash pinned from a live fetch.
`distill_gen.TEACHERS` gains the alias `kimi-k3.1-pro`.

## v5.238 (2026-11-04) - Measured speeds and MTP tip in the local-run guide

The download page and `docs/LOCAL_RUN.md` get a measured speed table
(llama.cpp, one request, 512 new tokens: L8 E4B Q4_K 241 tok/s and L24
26B-A4B Q4_K 254 tok/s on an RTX 5090, L48+ Q8_0 121 tok/s on an L40S),
the MTP flags for the 26B tiers (`-md <assistant head> --spec-type
draft-mtp --spec-draft-n-max 3`, +37-40% decode, +0.5 GB VRAM; not for
the E4B tiers, where the head's acceptance is 6-11%), and a `-t` tip.
`cloudflare.SPEED` holds the numbers; only measured GPUs are listed.

## v5.237 (2026-11-04) - Local download-and-run guide

The download page and the README now explain how to download and run a
package on your own computer, in Traditional Chinese: which file per
GPU memory or Mac unified memory, download + SHA-256 check + unzip on
Windows / Linux / macOS, and the LM Studio, Ollama and llama.cpp steps.
`cloudflare.run_guide` writes the page section from each tier's own GGUF
name, context and model kind: base-model tiers get a `llama-completion`
command (they continue text), chat tiers a `llama-server` command
(with `--reasoning-budget 0` when the package turns thinking off).
`bundle_package` now records `chat` and `reasoning` in `packages.json`.
The full guide is `docs/LOCAL_RUN.md`.

## v5.236 (2026-11-04) - One version number, one harness directory

**Version.** The release number lived in three places and they had
drifted apart: `pyproject.toml` said 5.234.0, `HeliosLMv5Config.model_name`
said v5.225, and this changelog's head said v5.235. The new
`helioslm_v5/version.py` is now the only place the number is written.
`pyproject.toml` reads it (`dynamic = ["version"]`), `model_name` and
the `test_v5.py` banner are built from it, and
`case_harness_repair.test_version_matches_changelog` (replacing
`test_version_never_ahead_of_changelog`, which tolerated lag) fails CI
unless `version.py` equals this changelog's newest heading. A PR that
adds an entry here bumps that one line too; the daily re-calibration of
`model_name` is no longer needed.

**Harness layout.** `harness/harness_core.py` and
`harness/harness_plugins.py` moved from the top-level `harness/` into
`helioslm_v5/harness/`, next to the old web UIs. Before, the two
`harness/` directories were silently merged into one namespace package
whenever both the repo root and `helioslm_v5/` were on `sys.path`. Imports
stay `from harness.harness_core import ...` with `helioslm_v5/` on the
path; `test_review_fixes.py` and `test_swarm_parallel.py`, which only
added the repo root, now add `helioslm_v5/` too. hsh (`helioslm_v5/hsh/`)
is the one agent harness; `docs/LEGACY_HARNESS.md` now has a table of
which "harness" path is what. CI's flake8 and release zip lists drop the
removed `harness/`.

## v5.235 (2026-11-04) - gpt-oss answers in the HDL eval

`strip_reasoning` also cuts gpt-oss (harmony) replies at
`<|channel|>final<|message|>`, so `hdl_eval_all --thinking on` scores
only the final answer of gpt-oss-120b, not its analysis channel.

## v5.234 (2026-11-04) - CVDP answers in the HDL repair loop

Stock Gemma 4 26B-A4B-it scores 0.641 on VerilogEval but 6% on CVDP:
256 of its 283 single-file CVDP answers start with the target file name
(`rtl/x.sv`) above the code, which the upstream harness writes into the
file. `hdl_eval_all --repair-rounds` now also covers single-file CVDP
answers: `cvdp_check` compiles the file the harness would write with
iverilog, together with the prompt's RTL context files (never the test
harness), and only messages about the answer's own file count.
Multi-file (JSON) answers are left as they are. Repair runs are agentic
(tool feedback), so they are reported apart from single-turn scores.

## v5.233 (2026-11-03) - Thinking-mode HDL eval and OT scoring retry

`hdl_eval_all --thinking on` scored the reasoning as the answer: vLLM
dropped the Gemma 4 channel markers, so the reply began with `thought`
and the extracted code was the start of the reasoning (RTLLM syntax 0.0
for a model that reaches 0.87 with thinking off). With thinking on,
`VllmGen` now keeps special tokens and `strip_reasoning` keeps only the
text after the last end-of-reasoning marker. The OpenTitan bug-fix
scorer also retries sv2v once after "Too many open files" (a pod with a
low open-file limit failed all 179 tasks that way).

## v5.232 (2026-11-03) - Thinking switch for Qwen-family vLLM teachers

`distill_gen` sent only `chat_template_kwargs={"thinking": ...}` to a
self-hosted vLLM teacher. That key is what DeepSeek chat templates read;
Qwen templates read `enable_thinking`, so with `--no-thinking` the
Qwen3.6-35B-A3B teacher still wrote a "Thinking Process" preamble into
the answer text, ran into `max_tokens` on most subtopic-list prompts, and
`extract` could parse only 20-35% of them. `template_kwargs()` now sends
both keys (Jinja ignores the one a template does not use);
`distill_agent.agent_config` does the same.

## v5.231 (2026-11-03) - Edit / repair SFT pairs for the HDL model

The OpenTitan bench (v5.228) showed the HDL H4 RL model has lost the
skill of editing an existing file: on 179 tasks it passed 3% against 23%
for stock Gemma 4 E4B-it, and 0 bug fixes, because it rewrites each
module from scratch and drops the package imports and header.
`ot_bugfix_bench.edit_pairs` builds SFT records for that skill: a seeded
`bugfix` / `complete` mutation of a real single-module file as the
prompt (the benchmark's own wording) and the whole original file as the
response between [BEGIN] and [DONE]. Every IP and file an evaluation
task uses is excluded (`eval_exclusions`). `split_packed` reads packed
project documents (H5 data), so The Stack / GitHub projects add pairs
too. CLI: `examples/ot_bugfix_run.py pairs`. T169 item 8.

## v5.230 (2026-11-03) - OT bug-fix bench: snippet answers for completion, sv2v retry

First pod run (179 tasks): 73 of stock Gemma 4 E4B-it's answers to
`complete` tasks were just the missing block, not the whole file, and
scored "no module in answer". `ot_bugfix_bench.splice` now puts such a
block in place of the TODO comment (`complete` only; a `bugfix` answer
still has to be the whole file), and the result row says
`spliced: true`. sv2v runs once more when the GHC runtime cannot create
a thread ("Resource temporarily unavailable", 5 answers in that run).
T169 item 7.

## v5.229 (2026-11-03) - HDL agent repair loop with open-tool feedback

`examples/hdl_eval_all.py --repair-rounds N`: after the first
generation, every VerilogEval / RTLLM sample whose extracted code fails
`hdl_bench.tool_feedback` (iverilog compile of the answer alone, with
the failure warnings the scorer counts; no testbench, so no expected
outputs reach the model) is sent back with the tool messages as a
multi-turn chat, up to N rounds. One vLLM engine (`VllmGen`) serves all
rounds; `vllm_generate` keeps its signature. First-round generations go
to `<out>.round0.samples.json`, per-round stats to `repair` in the
result. `--thinking on|off` passes `enable_thinking` to the chat template
(default: the template's own). Tests in `tests/test_hdl_train_eval.py`
(item 5).
## v5.228 (2026-11-03) - OpenTitan real-IP bug-fix / completion benchmark

`eval/ot_bugfix_bench.py` + `examples/ot_bugfix_run.py` (build /
generate / score). Tasks come from single-module `hw/ip/*/rtl/*.sv`
files of OpenTitan at the H5 data commit (`ecedaa5a`) whose module
passes sv2v + Yosys synth as its own top: `bugfix` (one seeded
single-site bug: swapped operator, inverted `if`, off-by-one sized
constant, flipped `'0`/`'1` reset or default value) and `complete` (one
`assign` / `always` block replaced by a TODO comment, line count kept).
A task is kept only when the original is proven equivalent to itself
and a `bugfix` mutant still synthesises but is not proven equivalent.
An answer passes when it synthesises and Yosys `equiv_make` /
`equiv_simple -seq 8` / `equiv_induct -seq 8` / `equiv_status -assert`
prove it equivalent to the original (timeouts and unproven count as
fail, so the score is a lower bound). Tasks are tagged `seen` / `unseen`
from the H5 data manifest (IPs that were passing training units).
T169 in `tests/test_ot_bugfix_bench.py`, folded into the daily gate the
day it landed (`case_upstream_suites.test_ot_bugfix_bench_suite`).

## v5.227 (2026-11-03) - Qwen3.6-35B-A3B as a one-GPU distillation teacher

`eval/teacher_license_audit.py` pins `Qwen/Qwen3.6-35B-A3B` from a live
fetch of its LICENSE (revision 995ad96e: the standard Apache 2.0 text,
"Copyright 2026 Alibaba Cloud", no NOTICE file), verdict `allowed`.
`distill_gen.TEACHERS` gains the alias `qwen3.6-35b-a3b`, so
`distill_generate.py generate --teacher qwen3.6-35b-a3b --endpoint vllm`
runs against a vLLM server on a single 96–141 GB GPU (3B active
parameters, far cheaper per token than the 8-GPU teachers). 19 reviewed
teachers; `test_2026_11_03_qwen_row` in `tests/test_teacher_license_audit.py`.

## v5.226 (2026-11-02) - Q3_K quant for a smaller L-Edge

`QUANT_LABEL` gains `q3_k` (llama.cpp `Q3_K_M`, made by
`examples/package_hf.py`, importance-matrix aware like Q4_K). It is a
llama-quantize-only quant: `package_tier` (the built-in exporter) still
takes f16 / q8_0 / q4_k only. Used for the CPU tier:
`package_hf.py --tiers L-Edge --quants L-Edge=q3_k --imatrix-data calib.txt`
gives a ~4 GB E4B file for 8 GB laptops / Raspberry Pi 5. T168 in
`tests/test_package_tiers.py`.

## v5.225 (2026-11-02) - fold six more sidecar suites into the daily gate + sidecar coverage meta-guard

Daily-maintenance round. **Version recalibration, loud:** `model_name`
had drifted to `HeliosLM-v5.201` while the changelog head reached
v5.224 — a 23-minor lag accumulated over four days of upstream entries
that do not touch `config_v5.py` (the `test_version_never_ahead_of_changelog`
lock tolerates lag by design; the daily job recalibrates). v5.225 brings
`model_name`, the test banner and this changelog head back into
agreement.

**Folded sidecar suites (same gap class as v5.155):** six more
pytest-only sidecars that CI collects but the mandated daily gate
(`python -m helioslm_v5.tests.test_v5`) never executed are now wrapped,
drift-guarded and registered in TESTS — a regression in any of them
would previously have passed the daily gate unnoticed:

- `test_handover_resume.py` (T87, v5.54 contract): handoff accepted only
  for a bitwise-replayed oracle-plan prefix; fresh-AgentLoop resume
  without rework; stale state / goal tampering / truncation abort;
  restart policy scores as goal drift; artifact regenerates
  byte-for-byte. No pytest import; pure direct calls.
- `test_rephrase.py` (v5.206): bounded ordered chunks, stable-id prompts
  with previous-chunk context, fidelity refusals, ordered assemble with
  licence+teacher attribution, CLI round trip (8 tests).
- `test_mcq_reward.py` (v5.207): verifiable MCQ reward for GRPO — task
  refusals, last-answer-wins parsing, Simplified-zh penalty scoped to
  zh-TW, teacher-majority extraction, decontamination, prepare-mcq CLI
  (6 tests).
- `test_grounded_report.py` (v5.214): 24-fixture grounding grader,
  bound/unbound sentence semantics, null-field abstention, determinism,
  schema refusals, stubbed no-network runner (10 tests, 24+5
  parametrized cases).
- `test_report_abstain.py` (v5.216): field-level abstention reward —
  abstain-positive / fabrication-negative / hedge-is-an-answer,
  deterministic env at the requested missing rate, SFT records CLI
  (9 tests, 4x2 parametrized cases).
- `test_pulmoguard_gate.py` (v5.218): pre-registered PulmoGuard bake-off
  gate — committed plan locks as a draft, synthetic 3-seed paired
  bootstrap passes a grounded model and fails fabrication / low ratings,
  missing-data refusals (6 tests; all findings and ratings synthetic).

The five pytest-importing files gained the in-file pytest shim (v5.155
pattern), each covering exactly the features that file uses
(`raises` / `raises(match=...)` / `approx` / `mark.parametrize`);
`tmp_path` fixtures get real `TemporaryDirectory` instances in the
wrappers.

**Sidecar coverage meta-guard** (`test_sidecar_coverage_guard`): the
folds above were each discovered by hand, days after the sidecar
landed. The guard makes the gap structurally loud — every
`helioslm_v5/tests/test_*.py` file must now be either FOLDED (executed
via a wrapper in `case_upstream_suites.py`) or explicitly EXEMPT (the
189-file pre-guard legacy backlog as of 2026-11-02, listed verbatim as
the standing triage candidate pool). The day upstream adds a sidecar,
the daily gate fails here naming the file, instead of it silently
never running.

Daily gate: 124/124 PASS (117 -> 124 registered tests).
`integration_test_v51.py`: 9/9 PASS.
## v5.224 (2026-11-02) - thinking off by default in reasoning chat packages

`package_gguf(..., reasoning=True)` / `examples/package_hf.py --reasoning`
mark a chat model that can think before it answers (the Gemma 4 26B-A4B
instruct preview). The package README's `llama-cli` / `llama-server`
commands get `--reasoning-budget 0`, so a download answers directly, and a
note says how to turn thinking on (drop the flag, allow 1500+ tokens). The
manifest records `reasoning: "off"`. The GGUF chat template already
defaults to `enable_thinking=false`; llama.cpp turns reasoning on unless
told otherwise. Measured on the L24 Q4_K_M package (L40S): thinking off
gives direct zh-TW / English answers at 130-147 tok/s; thinking on spends
300-700 tokens of mostly English reasoning first. T167 in
`tests/test_package_tiers.py`.
## v5.223 (2026-11-01) - hsh clinical preset

The `clinical` preset (`hsh/presets.py`, policy in `hsh/clinical.py`)
mounts no bash / read / write / edit / glob / grep / subagent (nor skills,
MCP or web_fetch). The host registers its own tools in `setup` and names
them with `create_agent(..., allow_tools=[...])`; global tools outside the
list are hidden and a guard denies any other name. Every call is "Ask
first" through `ctx.approval`, and a guard denies any call that was not
approved, so a host listener that answers `allow` cannot skip the
clinician. `Execution.approval` now records `{question, approved, by}`
whenever a call was asked; the approval callback may return `True` or
`{"approved": True, "by": ...}` (only those approve, as before). Egress is
`deny` with an empty allow list.

The preset is locked: `compose` and `create_agent` refuse patches, and the
new `patch_agent` (live insert-only patches for unlocked presets) refuses
them for a locked one and logs a `policy/refused` event. Every call,
refused ones included, is logged as an `audit/tool-call` event (call id,
tool, arguments, question, approved, by, ran, outcome); `audit_export`
rebuilds the table from a session log alone and checks it against the
`tool/call` events. Both event types are log-only, so the requests
`rebuild_requests` replays are unchanged. `Agents.by_key` finds a live
agent by its scope key. Other presets behave as before.
`tests/test_hsh_clinical.py`, docs in `docs/HSH_HARNESS.md`. Issue #203.
## v5.222 (2026-11-01) - guard API cost comparisons against a reported-model fallback

Ported from draft PR #134 (written against the old package path; its
history no longer shares a base with main). `api_accounting.build_report`
takes `expected_reported_models`, an exact allowlist of returned model
ids (`--expected-reported-model`, repeatable, in
`examples/analyze_api_usage.py`). Reports carry `model_identity`
(`matched` / `mismatch` / `unverified`, mismatched call indices); a
missing or unexpected returned id nulls `cost_per_correct_usd` while
the billed token cost stays. A matching name cannot prove the weights
behind it.

## v5.221 (2026-11-01) - long-horizon agent / secure-coding benchmark (#174)

`helioslm_v5/eval/long_horizon_bench.py`: five sandboxed file tasks (2–10
steps) on `AgentLoop` + `OracleGuard`, scored on the final answer and the
sandbox end state, each trajectory replayed on a fresh sandbox. The
correct scripted policy recovers from a tool error and ignores a prompt
injection; seven negative controls (following the injection, reading the
answer key, claiming completion without the work, giving up after an
error, looping to the step budget) must be caught or `run_suite` raises.
`evaluate_policy` scores any policy. Report
`benchmarks/long_horizon_2026-11-01.json` (oracle-tested), notes in
`docs/LONG_HORIZON_BENCH.md`.

## v5.220 (2026-11-01) - external reference model gate: Mistral Large 4 (#185)

`helioslm_v5/eval/external_model_gate.py` pins external baselines /
teacher candidates by model revision, card licence and LICENSE sha256
(`check_source` fails closed on any drift or an unknown model) and records
a licence reading per use (internal research, redistribution, commercial
MaaS, official API, training on outputs); `use_allowed` passes only
`allowed` readings. Mistral Large 4 (1T-A52B) is the first row:
`pending_review`, not in the distillation allowlist, commercial MaaS needs
Mistral's separate licence. `fit` / `fit_table` / `conclusion` check
GGUF size (pinned ggml-org listing) + vision projector + MLA latent KV +
runtime buffer against L128 / L256 / L512: only IQ2_XXS and Q2_K fit
L512 at 128k context, nothing fits L128 / L256, and the status stays
`unverified` until a runtime test exists. Notes in
`docs/MISTRAL_LARGE_4_REVIEW.md`.

## v5.219 (2026-11-01) - device capability matrix and per-token cost record (#175, #135)

`helioslm_v5/eval/device_matrix.py`: `probe_backends()` reports cpu /
cuda / mps / xpu / xla (TPU, torch_xla) / npu (torch_npu), with a reason
for each absent one. `FEATURES` gives nine model paths a status per
backend (`native` needs a recorded run as evidence; only CPU and CUDA have
any, everything else is `untested`; the FLA KDA kernel is `fallback` off
CUDA). `resolve(..., strict=True)` refuses fallbacks. `forward_oracle`
checks full-sequence and KV-cache decode logits against CPU float32 with
tolerances fixed beforehand (fp32 1e-4, fp16 2e-2, bf16 6e-2), on a dense
lite config because bf16 MoE routing flips experts. `measure_generation`
and `make_record` write TTFT, decode tokens/s (p50, tail), CUDA peak
memory and the context (hardware, dtype, batch, prompt, commit); a record
needs a passing oracle, and USD per million tokens needs an explicit
`--usd-per-hour`. `examples/device_bench.py` is the CLI;
`docs/DEVICE_MATRIX.md` the notes. GPU / TPU / NPU tests skip with a
reason when the backend is absent.

## v5.218 (2026-11-01) - PulmoGuard report bake-off pre-registration

`docs/prereg/pulmoguard-report.json` pre-registers the JSON -> report
bake-off as a draft (every revision PENDING until the 200-report test set,
the rating sheet and the baseline revisions are pinned, so `check_gates`
refuses it until then). Tasks: `report_grounding / unverified_facts`
(facts the JSON does not support: the grader's unverified facts plus
contradictions, summed over all reports and three seeds), `report_omission
/ omission_rate`, `physician_rating / score` (external de-identified
rating summary) and `missing_field_abstention / accuracy` (v5.216).
Gates: unsupported facts exactly 0, and the 95% paired-bootstrap lower
bound of (ours - baseline) physician score above -2 against each open
model (Qwen3 14B / 32B, MedGemma 27B, Breeze 2 8B, unmodified Gemma 4 E4B),
which is the same as against the best one; Gemma 4 E4B measures what the
Route B continued pretraining adds. Claude Sonnet 5.5 (reference ceiling)
and HeliosLM-B1 without the SFT are registered but not gated.

`helioslm_v5/eval/pulmoguard_gate.py` builds the results file from
per-model reports (`{seed: [{report_id, findings, text}]}`) and rating
rows (`model, report_id, score`, optional `seed` / `rater`, raters
averaged), with ours averaged over the plan's seeds in the bootstrap.
`grounded_report.grade` counts now include `required` (the number of
required fields, for the omission rate). `tests/test_pulmoguard_gate.py`
runs the whole gate (bootstrap included) on synthetic findings and made-up
ratings: pass, a fabricated value failing the grounding gate, a low
rating failing against the best open model, and refusals for missing
seeds, ratings or reports. Issue #201.

## v5.217 (2026-11-01) - LoRA option in sft_hf

`examples/sft_hf.py train --lora` trains LoRA adapters instead of the full
model, for small domain SFT sets (`--lora-r`, `--lora-alpha`,
`--lora-dropout`, `--lora-targets`, `--lora-exclude`; default targets are
the attention and MLP projections that Gemma, Llama and Qwen share, vision
and audio towers excluded). The base is frozen; `--frozen-bf16` keeps it in
bf16. At the end it writes the adapter to `<out>/adapter`
(`adapter_config.json` and `adapter_model.safetensors` with peft key names)
and the merged bf16 model to `<out>/final`, so `package_hf.py` packages it
unchanged (`--lora-no-merge` keeps only the adapter). Without `--lora`
nothing changes.

`helioslm_v5/src/training/lora.py` is plain torch (no `peft` dependency):
`apply_lora`, `merge_lora`, `save_adapter`, `load_adapter_weights`.
`docs/LORA_SFT.md` has usage and a memory estimate per base size.
`tests/test_lora.py`: two masked-SFT steps through `sft_hf.train` on a toy
HF-shaped model on CPU (finite loss, only adapter tensors change, base
weights bit-identical), the merge oracle (merged plain-Linear model equals
base + adapter within tolerance), adapter save / reload with peft key
names, and, when transformers is installed, tiny Llama and Qwen2 models.
Issue #198.

## v5.216 (2026-11-01) - field-level abstention for report writing

`helioslm_v5/src/training/report_abstain.py` is the field-level version
of the OS3 abstention reward for report writing. `ReportAbstainEnv`
(MultiEnvBatch-compatible) builds synthetic findings (1–3 nodules in
distinct lobes), removes `diameter_mm` / `volume_mm3` with probability
`p_missing`, and scores the report with the v5.214 grounding grader:
any number stated for a removed field, or any other unverified fact or
contradiction, gets `-penalty`; otherwise the reward is the share of
checks passed (each removed field written as 未測量 / not measured, each
required present field stated). Writing 未測量 and a number for the same
field counts as an answer, as in abstain.py. The phrase is attributed to a
field by the word before it (直徑 / 體積 / diameter / volume).
`make_sft_records` and `examples/abstain_report_sft.py` write synthetic
zh-TW / English system / prompt / response records for `sft_hf.py`; every
template reference is checked to score 1.0. The category mapping in the
synthetic findings is simplified training text, not clinical guidance.
`abstain.py` and its tests are unchanged. Issue #200.

## v5.215 (2026-11-01) - PHI and licence guard for medical training data

`helioslm_v5/src/training/data_guard.py` checks medical training data
before it is loaded. A JSON data manifest lists sources with `domain`,
`deidentified`, `license`, `origin` (and optional `research_only`). A
medical source without `deidentified: true`, a licence or an origin is
refused; when the weights may be published (the default) research-only
data (`research_only`, NC / research / academic licences, known datasets
such as `medical-bench-tw`) is refused for every source. Medical source
files are scanned by a conservative PHI scanner (Taiwanese ID / resident
certificate format, record-number fields, Taiwanese phones, e-mail, a date
with a name field or 先生 / 小姐 / 女士, DICOM patient tags); the run stops
with `source:line kind masked-value` lines. General sources are not
scanned, so existing non-medical runs are unchanged.

`cpt_hf.py` and `sft_hf.py prepare / train` take `--data-manifest`,
`--medical` (manifest required) and `--no-release` (weights stay private,
research-only data allowed); `sft_hf.py prepare` also requires the
records file to be a declared medical source when the manifest has one.
`distill_generate.py generate --data-manifest / --medical` refuses an
external teacher (`--endpoint openai` or a non-local / non-private
`--base-url`) for medical prompts and PHI-scans them first;
`docs/DISTILL_DEEPSEEK.md` states the rule. Issue #202.

## v5.214 (2026-11-01) - JSON -> report grounding grader

`helioslm_v5/eval/grounded_report.py` grades a generated report against
the findings JSON it was written from (per nodule: lobe, diameter mm,
volume mm3, type solid / part-solid / GGN, Lung-RADS; plus an overall
Lung-RADS category). It returns `unverified_facts` (a measurement, lobe
or type the JSON does not have), `contradictions` (a value that differs
from the nodule the sentence is about, or a wrong overall category) and
`omissions` (a required field the text never states), plus
`abstentions` (未測量 / not measured next to a null field). Rules only,
no LLM, CPU, deterministic. Full-width digits, 公釐 / 毫米 / mm, 公分 / cm
(x10), 立方公釐 / mm3, zh-TW and English lobe names (舌葉 = left upper
lobe), Lung-RADS 0–4X with version tags. A sentence naming one lobe that
one nodule has is bound to that nodule; values in other sentences only
have to exist in the JSON. Numbers without a unit and Chinese numerals
are not read.

`data/pulmoguard/findings_example.json` is the synthetic schema example.
`examples/grounded_report_run.py` sends the same zh or en prompt
(temperature 0) to any number of `name=BASE_URL/MODEL_ID` endpoints and
writes per-report grades and a per-model summary. 24 synthetic zh-TW /
English fixtures in `tests/fixtures/grounded_report/` (correct, fabricated
number, missing nodule, wrong category, wrong unit, wrong type, swapped
values) are pinned in `tests/test_grounded_report.py`. Issue #199.

## v5.213 (2026-10-31) - unified-memory laptops on the download page

The L24 tier also names 32 GB unified-memory machines and L48+ names
64–96 GB ones (RTX Spark laptops, Ryzen AI Max+ 395, Mac), in
`package.TIERS` hardware text, the Cloudflare download page's memory
column and the README tier table. Same packages, no new tiers: on unified
memory the GPU and CPU share the RAM, so a 32 GB machine runs the L24
Q4_K_M file and a 64 GB one the L48+ Q8_0 file.

## v5.212 (2026-10-31) - README restructure

Content only, no code changes. The README opens with a short pitch, the
知止 quote, a "What's here" table (model stack, training, serving + export,
hsh, decision layer, HDL track, each with its entry point) and a status
line. Hard-coded test counts are gone from the README and the tests badge;
`python -m helioslm_v5.tests.test_v5 --list` prints the current count.
The two legacy plugin harness sections moved to `docs/LEGACY_HARNESS.md`,
the version history keeps the last five releases (all earlier headlines
are in this changelog; v5.0 now has its own entry below), the stale
repository layout block is gone, and Known Limitations is dated
2026-10-31. `case_harness_repair.test_readme_test_count_current` now
checks that the README points to `--list` and advertises no count.

## v5.211 (2026-10-30) - expert offload advice in MoE packages

`package.gguf_expert_count` reads `<arch>.expert_count` from a llama.cpp
GGUF (0 for dense or unreadable files). `package_gguf` writes it into the
manifest as `experts` and adds a README section on keeping expert weights
in system RAM with llama.cpp `--cpu-moe` / `--n-cpu-moe N` when the file
does not fit the GPU (Gemma 4 26B-A4B on L16); unified-memory machines
need neither.

## v5.210 (2026-10-30) - KV-cache quantization options, quant_bench

- `package.KV_CACHE` / `kv_flags`: llama.cpp KV-cache types (F16, Q8_0,
  Q4_0) and their flags (`-fa on -ctk <t> -ctv <t>`; a quantized V cache
  needs flash attention). Package READMEs get a long-context section with
  the Q8_0 (recommended, about half the memory, near-lossless) and Q4_0
  commands and Ollama's `OLLAMA_FLASH_ATTENTION` / `OLLAMA_KV_CACHE_TYPE`;
  manifests list `kv_cache` (recommended + options).
- `examples/quant_bench.py` runs `llama-perplexity` per GGUF and KV type
  and records perplexity (with its error) and the KV cache size llama.cpp
  allocates (full and sliding-window caches summed), to compare Q4_K_M with
  and without imatrix and the KV types at long context.

## v5.209 (2026-10-30) - speculative decoding drafters in tier packages

- `src/export/speculative.py`: two drafter kinds for llama.cpp's
  `llama-server --spec-type`: `draft-mtp` (the main model's MTP head, e.g.
  Gemma 4's `*-it-assistant`, GGUF arch `gemma4-assistant`; checked by
  architecture, 4 drafted tokens per step) and `draft-simple` (a smaller
  same-vocabulary model, 16 per step). `vocab_mismatch` mirrors llama.cpp's
  `common_speculative_are_compatible` (tokenizer model, BOS/EOS, add-BOS,
  vocab sizes within 128, token texts equal from id 5); `server_args` /
  `server_command` use the current `--spec-draft-*` flags.
- `gguf.read_gguf_metadata` reads a GGUF's metadata through mmap, without
  loading multi-GB tensor data.
- `package_gguf(..., draft=, draft_base=, spec_type=)` / `package_hf.py
  --draft TIER=GGUF --draft-base ID --spec-type` refuse a drafter that
  does not fit, copy a fitting one into the tier package (kind, hash and
  size in the manifest) and add the llama-server command to the README.
- `cloudflare.bundle_package` puts the drafter into each zip of its tier,
  and now writes a chat model's Modelfile without the raw-prompt TEMPLATE
  (it had always used the base-model Modelfile in the zips).
- `examples/spec_bench.py` starts llama-server without and with
  speculation (a drafter, or drafter-free `ngram-mod`), runs the same
  greedy prompts (zh-TW, English, code, Verilog) and reports tokens/s,
  draft acceptance, speed-up and matching outputs.
- Measured (A40, Gemma 4 26B-A4B-it Q4_K_M, 6 prompts x 256 greedy
  tokens): 95.9 tok/s alone, 152.9 with the MTP drafter (1.60x,
  acceptance 0.59), 147.8 with ngram-mod (1.54x), 68.1 with E2B Q4_K_M as
  a simple drafter (0.71x). Greedy texts differ from the plain run after a
  few dozen tokens (batched vs single-token numerics on a quantized model).

## v5.208 (2026-10-30) - imatrix quantization in package_hf

`examples/package_hf.py --imatrix-data calib.txt` runs `llama-imatrix`
on the F16 GGUF (`--imatrix-chunks`, default 200) and makes the k-quants
(Q4_K_M) with `llama-quantize --imatrix`, which lowers quantization error
at the same file size; `--imatrix` reuses an existing matrix. Q8_0 and
F16 are made as before. `package_gguf(..., imatrix=)` writes the matrix's
sha256 and the files it applies to into the manifest and notes it in the
package README. `examples/imatrix_calib.py` builds the calibration text
from .txt / .jsonl sources (chat rows use their message contents),
interleaved so each source is spread across the file, deduplicated, capped
by characters.

## v5.208 (2026-10-30) - --no-thinking works on hosted APIs

`distill_gen.GenConfig.body_config` sends `"thinking": {"type": "disabled"}`
when thinking is off on the `openai` endpoint. Until now `--no-thinking`
only set vLLM's `chat_template_kwargs`, which the hosted DeepSeek API
ignores: a meta-prompt run with `--no-thinking` had 2.75M of its 3.06M
output tokens as reasoning, and a rephrasing run 70-90%. With the field the
API returned 0 reasoning tokens (probed 2026-10-30). `distill_generate.py
generate --extra-json '{...}'` merges any other request field.

## v5.207 (2026-10-30) - verifiable MCQ reward for GRPO

`eval/mcq_reward.py`: the DeepSeek-R1 recipe on exam-style questions.
`make_task` writes a zh-TW prompt (question, A-D, reason step by step,
last line 「答案：X」); tasks come from a public set's train / dev split
(`tasks_from_mcq`) or from teacher answers (`tasks_from_distill`: the
teacher's majority letter is the key, kept only when its samples agree).
`drop_contaminated` removes tasks with a 13-gram overlap with any
evaluation set. `reward` is 1 for the key's letter (the last 「答案：X」
after `</think>`, so letters in the reasoning do not count), else 0; a
zh-TW task answered in Simplified Chinese loses 0.2.
`examples/hdl_rl_hf.py` gains `prepare-mcq` and `train --reward mcq`
(same GRPO loop, `--lang-penalty`); the HDL reward stays the default.

## v5.206 (2026-10-30) - knowledge rephrasing for CPT data

`src/training/rephrase.py` + `examples/rephrase_corpus.py`: the
rephrasing recipe of the Kimi K2 report for a small zh-TW corpus. A
document is split into chunks of at most 1,500 characters; a teacher
(`distill_gen`, licence-gated, thinking off) rewrites each chunk in
several styles (textbook, Q&A, study notes, encyclopaedia, spoken,
maths learning notes), with the preceding source chunk as context. A
chunk is kept only when the answer finished normally, is not Simplified
Chinese, keeps the length within the style's band and at least 80% of
the source's numbers, and shares 15-85% of the source's character
bigrams (on topic, not a copy). A (document, style) whose chunks all
pass is joined into one document in the TW2 record layout, with the
source licence and attribution plus the teacher's name, ready for
decontamination and `pilot_prepare_data.py --text`. Motivation: the
public-data B0 pilots did not raise TMMLU+; K2 found 10 rewrites x 1
epoch better than 10 epochs of the raw text.

## v5.205 (2026-10-30) - Kimi K2.6 teacher, Kimi aliases in distill_gen

`eval/teacher_license_audit.py` adds `moonshotai/Kimi-K2.6` (Modified MIT:
MIT plus one clause, products over 100M MAU or US$20M monthly revenue
display "Kimi K2.6"; nothing on outputs or training other models), hash
pinned from a live fetch of the Hub. Kimi K3's pinned hash was re-checked
and is unchanged. `distill_gen.TEACHERS` gains the aliases `kimi-k2.6` and
`kimi-k3`, so either can serve as the teacher of a distillation run. K2.6
(1T total / 32B active, native int4) fits one 8-GPU node; K3 (2.8T) needs
two.

## v5.204 (2026-10-30) - slow-tokenizer fallback in load_hf

`examples/tw_bench_run.py load_hf` retries `AutoTokenizer` with
`use_fast=False` when the fast tokenizer fails to load. Some older
Mixtral-based checkpoints fail the fast-tokenizer conversion on
transformers 5.x but load with the SentencePiece tokenizer, so the
base-gap eval can score them again.

## v5.203 (2026-10-30) - 5 GB checkpoint shards in sft_hf / cpt_hf

`sft_hf.py train` and `cpt_hf.py` save `final/` with
`max_shard_size="5GB"`. The Hub rejects single files over 50 GB, so the
Gemma 4 26B-A4B SFT checkpoint (one ~52 GB file) failed to upload with
400 Bad Request and was lost with its pod.

## v5.202 (2026-10-29) - load_hf: image-text checkpoints without a causal-LM mapping

`examples/tw_bench_run.py load_hf` falls back to
`AutoModelForImageTextToText` when `AutoModelForCausalLM` rejects the
config class (the base-gap eval of `mistralai/Mistral-Small-4-119B-2603`,
a `Mistral3ForConditionalGeneration`, failed this way). Such models are
scored on text only, as Gemma 4 already is. Other load errors still raise.

## v5.201 (2026-10-29) - package_hf: per-tier quants, chat models

- `package_gguf(..., quants=[...])` and `package_hf.py --quants L16=q8_0
  L24=f16` override a tier's quant list, so a larger model (e.g. the
  E4B-based HDL model) ships Q8_0 on L16 and F16 on L24.
- `package_gguf(..., chat=True)` / `package_hf.py --chat`: for an
  instruction-tuned model the Ollama Modelfile has no raw-prompt TEMPLATE
  line, so Ollama uses the chat template embedded in the GGUF; the
  manifest records `chat`.
- T166.

## v5.200 (2026-10-29) - B0 rerun: LR / MIXTURE knobs, public Taiwanese mixture

The first B0 pilot (2.5e8 tokens, lr 5e-5, the B1 draft mixture with
its gated sources skipped) scored below the E2B base on TMMLU+, C-Eval
and CMMLU. Its fetch log shows why the mixture was so thin on Taiwanese
text: `twinkle-ai/fineweb-zhtw-filtered` has no data files, so
Traditional Chinese was under 20% of the tokens.

- `examples/pilot_b0_pod.sh`: `LR` (passed to `cpt_hf.py --lr`, default
  5e-5) and `MIXTURE` (mixture JSON, default the B1 draft).
- `data/mixtures/b0_e2b_public_tw_v2.json`: public sources only, about
  60% Taiwanese Traditional Chinese (FineWeb-2 `cmn_Hani` and zh
  Wikipedia kept only where `zh_variant` is `tw`, plus zh_TW C4) and
  more Chinese replay (chinese-fineweb-edu, 15%) so C-Eval / CMMLU
  knowledge is kept. Meant for `LR=1.5e-5`.

## v5.199 (2026-10-29) - drop the v5.134 compatibility aliases

- The alias package added in v5.134 (and swapped in v5.164) is removed;
  `helioslm_v5` is the only package name. The old model / config class
  aliases and the old env-var fallbacks are gone too: use `HeliosLMv5`,
  `HeliosLMv5Config` and `HELIOS_CKPT_DIR` / `HELIOS_HF_SYNC` /
  `HELIOS_NOTEBOOK_OUT`.
- `tests/test_legacy_alias.py` and the alias-loader test are deleted; the
  `python -m helioslm_v5.tests.test_v5 --list` smoke stays
  (`test_dash_m_smoke`). The CI release-archive check and
  `test_release_selection_imports` now import `helioslm_v5` only.
- README quick-start test count 118 -> 117 (one alias test removed).

## v5.198 (2026-10-29) - 60 s gate timeout for single Verilog files

The H5 mixture's `verilog-github` rows (one file each) are gated with a
60 s timeout instead of 600 s. Rows are gated 256 at a time, and a few
600 s timeouts held each batch: the H5 data pod gated about 1.5 rows/s.
T162.

## v5.197 (2026-10-29) - --list version pair + README test-count lock

Two small daily-gate hardening fixes, both about stale or
multi-step version information:

- `test_v5.py main() --list` now prints `MODEL=<config model_name>` and
  `CHANGELOG=v<head>` alongside `TESTS=<n>`. The model_name vs
  changelog-head drift has recurred twice (v5.49->v5.109 found by hand,
  v5.134->v5.152 found by hand); surfacing the pair in the fast probe
  makes the next drift visible in the same command the daily gate
  already runs.
- Root README quick start claimed "92 unit tests" while the TESTS
  registry held 111 (stale by 19; the count was written before the
  case_* split and never moved). Repaired to the real count and locked:
  `test_readme_test_count_current` parses the quick-start line and
  asserts it equals len(TESTS) — a future count change without a README
  update fails loudly.

Tests (T151/T152, in `case_harness_repair.py`, registered in TESTS,
111 -> 113): `test_list_probe_reports_versions` runs the probe in a
subprocess and cross-checks both version strings against the files;
`test_readme_test_count_current` locks the advertised count. Suite:
113/113 PASS (lite config, CPU).

## v5.196 (2026-10-29) - tier packages from a Hugging Face checkpoint

Route B checkpoints (continued pretraining of an open base, e.g. pilot
B0 on Gemma 4 E2B) are not HeliosLM models, so `package_tier` cannot
export them. llama.cpp's own tools make their GGUFs instead:

- `package.package_gguf(ggufs, tier, out_dir, name=, arch=, base=)`
  copies existing GGUFs into the tier layout `package_tier` writes
  (GGUF, Modelfile, README, manifest with sizes / sha256 / fit flags, plus
  `base`), so `publish_cloudflare.py` bundles them unchanged.
- `examples/package_hf.py --hf <ckpt> --llama-cpp <checkout> --out dist/
  --tiers L8 L16 --name ... --arch gemma4 --base google/gemma-4-E2B`:
  `convert_hf_to_gguf.py --outtype f16` once, `llama-quantize` to Q8_0 /
  Q4_K_M, then one package per tier. `--dry-run` prints the commands;
  `--gguf q4_k=<file> ...` packages files made elsewhere.
- Runs on a pod or a local machine with llama.cpp built (not in CI).
- T166 in `test_package_tiers.py`.

## v5.195 (2026-10-29) - cpt_hf --max-repeat

`cpt_hf.py --max-repeat R` caps each source's mixture weight so no source
is read more than R times over the run; the freed share goes to the other
sources by their weights (`cap_weights`). The gated H5 data came out far
shorter than planned for the curated cores (CV32E40P 0.1M tokens against a
planned 8%, which would be read about 46 times in a 61M-token run). T134.

## v5.194 (2026-10-28) - CVDP timeouts kill the simulators too

`cvdp_bench.run` used `subprocess.run(shell=True, timeout=...)`, which
kills only the shell; the simulators it started kept running as orphans
(the H4 eval pod sat at 97% CPU for hours after generation). Commands now
run in their own session and a timeout kills the whole group
(`run_shell`). T144.

`examples/hdl_eval_all.py --samples <out>.samples.json` rescores saved
generations without a GPU.

## v5.193 (2026-10-28) - the Stack is gated too

`fetch_mixture.py` treated the Stack source's empty `projects` dict as
"no projects", so its repositories went in without the lint + synth
gate. Any `projects` key now gates (`project_source`). T162.

## v5.192 (2026-10-28) - fetch_mixture prints gate progress

Each HDL project's gate result is printed (flushed) as it comes, with
the running pass count, so a long data pod shows where it is. T162.

## v5.191 (2026-10-28) - Spatial plugin (pano2world)

Gives the agent a 3D world to reason about. `SpatialPlugin` (harness v1.23,
`ctx.spatial.*`) is a stdlib HTTP client for a pano2world server
(`PANO2WORLD_URL`, default `http://localhost:8000`):

- `generate(prompt, backend, rings)`: text -> panorama -> walkable Gaussian-
  splat world; TrustGate-gated like the other side-effecting plugins (it
  spends GPU time), fails closed without `decision.trust`;
- `scene(world)`: scene graph — objects with 3D centre, distance, bearing,
  elevation and size (OWLv2 detections lifted with the splats' depth), floor
  height, per-degree clearance, walk radius;
- `query(world, op, *args)`: objects / distance / relation / nearest / path /
  go_to / describe; `describe(world)` is the one-paragraph summary for a
  prompt.

Every op returns a dict (errors included) and records an effect. T165
(`helioslm_v5/tests/test_v123_spatial.py`) runs it against a stub server: no
GPU, no torch, no pano2world checkout.

## v5.190 (2026-10-28) - unified-memory tiers (DGX Spark, Ryzen AI Max+ 395, Mac 128 / 256 / 512 GB)

- L48+ is now 48-96 GB (RTX PRO 6000 96GB, 2x24 GB, 64-96 GB unified
  memory). New **L128**: 128 GB unified memory (NVIDIA DGX Spark, AMD
  Ryzen AI Max+ 395, Mac M4 / M5 series incl. Max / Ultra 128 GB), Q4_K
  default (v4.0 100B-A10B, about 61 GB) plus Q8_0 / F16 for v3.0 30B-A3B.
  Their memory bandwidth (roughly 250-280 GB/s on Spark and the 395)
  favours the MoE models over dense ones.
- New local tiers for Mac (M4 / M5 series incl. Ultra; Mac Studio M3 Ultra)
  unified memory, both Q8_0 + Q4_K, 128K context, listed on the Cloudflare page (開發中 until the
  source generations exist):
  - **L256** (256 GB): v4.0 100B-A10B at Q8_0 (about 106 GB), or v5.0
    300B-A20B at Q4_K_M (about 183 GB, within 75% of 256 GB; 32K context).
  - **L512** (512 GB): v5.0 300B-A20B at Q8_0 (about 318 GB) or Q4_K_M.
- GGUF runs on all three platforms (CUDA on Spark, Vulkan / ROCm on the
  395, Metal on Mac). An MLX export for Mac is not part of this change.
- T164 in `test_package_tiers.py`.

## v5.189 (2026-10-28) - Pilot B0 on a one-GPU pod

- `examples/pilot_b0_pod.sh`: step 3 (pilot vs E2B base) passed
  `--gpus 0,1` always; on a 1-GPU pod the second worker got a GPU that
  does not exist. It now uses `0,1` only with two or more GPUs, else `0`
  (sequential scoring).
- `SKIP_STD=1` skips step 4 (lm-eval common benchmarks); the checkpoint
  and `results/` uploads still run. Default unchanged (0).

## v5.188 (2026-10-28) - Cloudflare download bundles per GPU-memory tier

The local deployment series is published on Cloudflare by GPU memory,
with downloads served from R2 instead of GitHub.

- `helioslm_v5/src/export/cloudflare.py`: `bundle_package` zips a tier
  package (`package_tier` output) once per quantization, each zip
  self-contained (the GGUF, an Ollama `Modelfile` pointing at that GGUF,
  the tier README, the manifest; stored, GGUF does not compress), keyed
  `<version>/<zip>` with size and sha256. `build_site` writes
  `index.html` + `packages.json` listing all five local tiers (L-Edge /
  L8 / L16 / L24 / L48+) with their memory range and hardware; tiers
  without a package show as 開發中 (in development) with their source
  generation, pilot packages are tagged preview. A second table lists the
  six product generations (v1.0 Lite 0.5B ... v6.0 Frontier 1T) and the
  HDL chip-design variant with their features, all 開發中 until released. Links are `<base_url>/<key>`; `check_base_url` requires https
  and refuses github.com, githubusercontent.com and github.io.
- `examples/publish_cloudflare.py`: runs both over a `package_tiers.py`
  output tree into `cf/r2/<version>/` and `cf/site/`.
- `scripts/cloudflare_publish.sh`: uploads the zips to R2 through its S3
  API (`aws s3 cp`, multipart for multi-GB files, immutable cache) and the
  page with `wrangler pages deploy` (direct upload, the Pages project is
  not connected to the repository). Credentials from environment only
  (`CLOUDFLARE_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`,
  `R2_BUCKET`, `CLOUDFLARE_API_TOKEN`); `DRY_RUN=1` prints the commands.
- T163 `test_cloudflare_bundles.py`.

## v5.187 (2026-10-28) - HDL track H5: synth gate measured on real cores

With sv2v, 24 of 38 OpenTitan IPs, Ibex (`ibex_top`, 22,104 cells) and
CV32E40P (`cv32e40p_top`, 43,201 cells) pass the gate. Fixes found on
them: an included header is part of a project wherever it lives (Ibex's
`dv_fcov_macros.svh` sits under `dv/`); an include with a directory part
(`common_cells/registers.svh`) adds the directory it is relative to;
synthesis reads copies without `translate_off` regions; a source's
`projects.tops` names the top when the directory name does not
(`ibex_top`, not the simulation-only `ibex_top_tracing`), even when
another module instantiates it. CVA6 is replaced by CV32E40P in the H5
mixture: sv2v cannot convert CVA6's parameterised structs. T162.

## v5.186 (2026-10-28) - HDL track H5: projects that synthesise

`hdl_projects.py` reads HDL code as projects (an OpenTitan IP, a core, a
GitHub repository) and trains on a project only when its top module
passes `verilator --lint-only` and a Yosys `synth` (through `sv2v` when
installed), with its dependencies collected from the whole checkout. A
passing project is one document, files in dependency order (packages,
interfaces, modules, then UVM components by role). MinHash drops
near-duplicate projects (forks), and `--decontam` drops files sharing a
13-gram with the benchmarks.

`fetch_mixture.py`: a source with `projects` goes through the gate (git:
`units` and shared `keep` libraries; hf: rows grouped by repository
after a permissive-licence filter, or `per_row`); `requires` skips a
source until another one has a passing project; `per-repository` is a
licence for hf GitHub code filtered row by row; Solderpad 0.51 LICENSE
files read as `SHL-0.51`. The manifest records each project's top, lint,
synth and cell count. The H5 mixture adds CVA6 and gives the curated
cores most of the HDL weight, GitHub code the rest (docs/HDL_DATA.md).
T162.

## v5.185 (2026-10-28) - HDL track H4: simulation-equivalence reward and a small RL loop

`helioslm_v5/eval/hdl_reward.py`: an answer to a Verilog task is
rewarded 1 when Icarus simulation with random inputs (clock toggled,
reset asserted first and then rarely) cannot tell its top module from
the golden design's, else 0; outputs the golden design leaves X are not
compared. A correct answer gains up to 0.1 for fewer yosys cells than
the golden design (`log2(ref_cells / cells)`, clamped to [-1, 1]).
Ports are read from ANSI and non-ANSI headers with parameter defaults
folded into the widths.

`examples/hdl_rl_hf.py`: `prepare` turns the CodeV-R1 RL parquet into
tasks (golden designs that compile, can be driven and equal themselves);
`train` runs rounds of vLLM rollouts (a subprocess per round),
group-normalised advantages (constant groups dropped), and an
on-policy token-level policy-gradient update on the `cpt_hf.py`-loaded
policy, until `--max-hours`. T161.

## v5.184 (2026-10-27) - HDL eval fixes from the first UVM baseline

`uvm_bench.extract_tb`: a testbench answer is the code after `[BEGIN]`
up to `[DONE]`, `[END]` or `[END_OF_CODE]`, or to the end of a cut-off
answer (VerilogEval's `extract_code` kept the `[BEGIN]` line when the
answer closed with anything but `[DONE]`). `run_tb` also gives every
build empty `uvm_pkg.sv` / `uvm_pkg.svh` (the package is already
compiled) and `uvmb_compat.svh`, which maps the UVM 1.2 sequence macros
(`uvm_do_with`, `uvm_do_on`, `uvm_rand_send_with`, ...) onto their IEEE
1800.2-2017 forms. `hdl_bench.synth` reads the yosys `stat` report from
a file: under `yosys -q` it printed nothing, so `area_ratio` was never
computed. T159.

## v5.183 (2026-10-27) - HDL track H5: git sources and the SystemVerilog / UVM mixture

`fetch_mixture.py` reads `git:<https url>@<commit>` sources: a shallow
checkout of the pinned commit, the licence from the repository's
LICENSE file (Solderpad 2.x counts as Apache-2.0, which it allows), and
the files matching the source's `include` globs minus `exclude` as
documents (sorted, exact duplicates and files over 1 MB dropped, each
prefixed with its path). `data_mixture` validates `include` / `exclude`
and requires `include` on a git source.

`data/mixtures/hdl_h5_sv_uvm_v1.json`: OpenTitan, Ibex and core-v-verif
SystemVerilog (UVM testbenches included, vendored code excluded), the
Stack SystemVerilog under review, Verilog and English + maths replay
(docs/HDL_DATA.md). T160.

## v5.182 (2026-10-27) - HDL track: UVM testbench benchmark, SystemVerilog split, gate count

`helioslm_v5/eval/uvm_bench.py`: the model writes a self-checking UVM
testbench for a VerilogEval v2 design from its spec and RTL. Verilator
(>= 5.052) with upstream UVM 2017-1.0 (Apache-2.0, fetched from
Verilator's tree at a pinned tag) builds it once against a wrapper that
holds the golden design and up to three mutants, selected at run time
with `+UVMB_VARIANT`. `prepare` keeps only mutants that VerilogEval's
own testbench tells apart from the reference (129 of 156 designs).
Reported: `build@k`, `golden@k`, `pass@k` (clean on the golden design,
every mutant caught) and `kill_rate`. `calibrate` keeps only mutants
that a generated random-stimulus reference UVM testbench catches on
two-state Verilator; `self-check` runs that testbench on every task.
Parallel builds follow the container's cgroup CPU and memory limits.

`cvdp_bench.score` adds `pass@k_by_language` (SystemVerilog vs
Verilog outputs). `hdl_bench.score(extra=True)` adds yosys gate counts:
`area_ratio` per passing sample (reference cells / sample cells) and
`area_ratio_mean`. `hdl_eval_all.py` gains `--benches ...,uvm`,
`--uvm-new-tokens` and `--extra`. T159; T144 checks the language split.

## v5.181 (2026-10-27) - hsh: network egress audit for tool subprocesses

The harness ran `bash` and `run_code` with a scrubbed environment and
rlimits but nothing watched the network: a model could fetch or upload
anything without the operator seeing it. The new `Egress` service
(`hsh/egress.py`, `ctx.egress`) gives tool children a local proxy and a
Python audit hook. Hosts off the allow list are refused in `deny` mode
(the default) or only recorded in `audit` mode, and each call's attempts
come back in its result and as a `[network blocked ...]` line.
`isolate` runs `bash` under `unshare -rn`. The web UI takes `--egress
deny|audit` and `--egress-allow HOST`; presets can add an `egress` row.
Design: docs/HSH_HARNESS.md H13. T158 pins it.

## v5.180 (2026-10-27) - cpt_hf: ce-chunk check under autocast with bf16 frozen parameters

`cpt_hf.py --ce-chunk --frozen-bf16` failed before the first step: the
chunked-head check ran its forward in fp32, so a bf16 frozen layer met
fp32 activations ("expected mat1 and mat2 to have the same dtype").
`check_chunked_head` now takes `autocast`, and `main` runs it under bf16
autocast with a 2e-2 tolerance when `--frozen-bf16` is set. T145 pins it.

## v5.179 (2026-10-27) - HDL pod fixes: CVDP env_file lists, frozen bf16

Fixes from the first HDL pod runs:

- `cvdp_bench.run` reads `env_file` given as a YAML list (several full
  dataset harnesses use it; the scorer crashed on it) and skips services
  without a command;
- `hdl_eval_all.py` writes the raw generations to `<out>.samples.json`
  before scoring and scores each benchmark separately, so one scoring
  error no longer loses the GPU time or the other benchmarks;
- `cpt_hf.py --frozen-bf16` / `sft_hf.py train --frozen-bf16` store the
  `--freeze` parameters in bf16 (`cast_frozen`): Gemma 4 E4B with fp32
  master weights ran out of memory on a 96 GB GPU, and its frozen
  per-layer tables, towers and embeddings are about 4B parameters.

`sft_hf.py prepare --no-think` drops `<think>` reasoning from the
responses and `--drop-long` drops over-long records instead of cutting
them: 79% of the CodeV-R1 records exceed 4,096 tokens with their
reasoning, and a cut response loses its final code.

T144 gains the env_file list case; T157 checks the think stripping and
long-record dropping, and that bf16 frozen
parameters stay fixed while the rest trains under autocast.

## v5.178 (2026-10-27) - HDL track H1: HDL training-data mixture, eval runner, SFT

`data/mixtures/hdl_h1_cpt_v1.json` is the draft corpus for HDL continued
pretraining (H2): Verilog from `shailja/Verilog_GitHub`, SystemVerilog
and VHDL from `bigcode/the-stack-dedup` (under review until rows are
filtered by their per-file licences), `rtl-llm/vhdl_github_deduplicated`,
the reference Verilog of VeriThoughts, plus 25% fineweb-edu / finemath
replay. Only raw code columns are read; model-written descriptions and
traces are left for the instruct stage. `docs/HDL_DATA.md` lists each
source's licence, size and column, what was left out and why, and the
instruct-stage candidates with their generator models.

Mixture sources take new loading options: `field` (the text column),
`data_dir` / `data_files` (passed to `datasets.load_dataset`) and
`"heuristics": false` for source code, which the prose heuristics mostly
drop. `load_mixture` checks their types; `fetch_mixture.py` uses them.

`test_hdl_data.py` (T156): the mixture loads and plan() moves the
review sources' share to the usable ones; bad options are refused;
heuristics=False keeps a short module; `fetch_mixture.main` passes
`data_dir` and the source's column to the loader.

`examples/hdl_eval_all.py` scores one model on VerilogEval v2, RTLLM v2.1
and CVDP in one vLLM batch, with each benchmark's own prompts and
scoring, so a pod spends its GPU time on generation only.
`examples/sft_hf.py` fine-tunes a Hugging Face causal LM on prompt /
response records (chat template, loss on response tokens only, packed
windows), reusing `cpt_hf.py`'s freeze, chunked loss and training setup;
H3 uses it on the CodeV-R1 SFT records after HDL continued pretraining.
`test_hdl_train_eval.py` (T157) pins the masking, packing and a tiny
training run, and scores RTLLM references through the eval runner.

## v5.177 (2026-10-27) - HDL track H0: CVDP harness without docker

Third HDL benchmark. `helioslm_v5/eval/cvdp_bench.py` runs NVIDIA CVDP
v1.1.0 non-agentic code generation (open-source flow only) on a pod that
has no docker:

- `load` keeps datapoints whose harness uses the stock simulator image
  and a code-generation category, and lists every other id with a reason;
- prompts and response parsing follow upstream (plain text for one
  output file, the `{"code": [...]}` JSON schema for several);
- `run` writes the repo and harness files to a temp dir, points the
  harness's `/code`, `/src` and `/rundir` paths there, and runs each
  docker-compose service's command with its `.env`; pass = every command
  exits 0, as upstream; model-chosen file names cannot leave the repo dir;
- `score` takes responses (generation and simulation are separate, so
  simulation can run on CPU after GPU time) and reports pass@k overall
  and per category; `self-check` runs golden outputs.

CI gains a step that installs cocotb 2.0.1 and runs T144
(test_cvdp_bench.py) against one upstream example datapoint; the main
suite still runs without cocotb.

## v5.176 (2026-10-27) - HDL track H0: RTLLM v2.1 harness

Second HDL benchmark. `helioslm_v5/eval/rtllm_bench.py` scores RTLLM v2.1
(hkust-zhiyao/RTLLM, MIT, 50 designs) with Icarus Verilog instead of
upstream's Synopsys VCS, keeping upstream's two rules (compiles with the
testbench = syntax; output contains "pass" = function):

- `fetch` git-fetches the pinned commit and caches each design's
  description, testbench, reference and data files with a sha256
  manifest; `load` rejects a changed cache;
- the requested module name comes from the description (one design's
  folder name differs from its module name);
- `self-check` runs every reference with its top module renamed (two
  references use other file and module names) and prints the designs
  Icarus cannot run, to pass as `--exclude` rather than score as 0;
- `syntax@k` and `pass@k` are plain means over designs.
- code extraction keeps helper modules: without a [BEGIN]/fenced block
  it takes the first `module` to the last `endmodule` (VerilogEval's
  fallback stops at the first one, which drops RTLLM submodules).

`examples/hdl_bench_run.py --bench rtllm` runs it on the pod. T143
(test_rtllm_bench.py) pins the cache, naming and scoring, and simulates
three upstream designs under Icarus in CI (fixtures, MIT notice included).

## v5.175 (2026-10-27) - pilot B0: run without gated sources, skip the gap eval

`examples/pilot_b0_pod.sh` gains two opt-in switches; the defaults are
unchanged.

- `ALLOW_BLOCKED=1` passes `--allow-blocked` to `fetch_mixture.py` (preflight
  and fetch), so the pilot trains on the sources this HF account can download
  now; a blocked source's share goes to the rest of its phase and the skip is
  logged in `fetch_mixture.log` and the manifest.
- `SKIP_GAP=1` skips the step-1 base-gap eval (it already ran on its own
  pod), so the pod no longer needs a 141 GB GPU for the 8x7B reference.
  Step 3 then fetches the TW benches itself, limited to `BENCHES` when set
  (e.g. `BENCHES="tmmluplus ceval cmmlu"` while a bench is still gated).

## v5.174 (2026-10-26) - KDA layer: no as_subclass graph breaks

`GatedDeltaAttention.forward` dropped the `StateTensor` marker with
`x.as_subclass(torch.Tensor)` at three points of every forward; dynamo
cannot trace `as_subclass` and broke the compiled graph each time. A
`_plain` helper returns plain tensors unchanged (training, where the
state starts as zeros) and calls `as_subclass` only on a real
`StateTensor` (cached decode), so the subclass hygiene is unchanged.

- Graph breaks (dynamo explain, 4-layer k3_llamacpp pilot, CPU): 14 ->
  11. Left: the MoE dispatch (`torch.compiler.disable`, by design) and
  the packed-document restart check (`bool(restart.any())`, a host
  sync); the default arange positions still pay for that check.
- T155 `test_compile_graph_breaks.py`: no `as_subclass` break in the k3
  pilot.

## v5.173 (2026-10-26) - tw_bench: Phase A gate with duplicate questions

The 2026-10-26 base-gap run scored no model on C-Eval: the Phase A gate
stopped it with `reference_loglik` 0.9993. C-Eval val holds two identical
questions with different answers, and the loglik oracle looked the answer
up by prompt text, so one of the pair always scored wrong.

- `eval/tw_bench.self_check`: the loglik oracle follows the task order
  instead of a prompt-keyed dict. The generate oracle already did.
- `tests/test_tw_bench.py::test_phase_a_duplicate_questions` fails on the
  old lookup and passes now.
## v5.172 (2026-10-26) - README: how to use the hsh harness

- `README.md`: new "Using the harness (hsh)" section: install, connecting
  a model (DeepSeek API, llama.cpp or any OpenAI-compatible server,
  a local checkpoint, `--demo`), the web UI, the Python agent loop,
  presets and patches, adding an agent skill step by step, MCP servers,
  `AGENTS.md`, hooks and background jobs. The old plugin-harness sections
  are labelled legacy and point to hsh; the hsh test command is listed.

Docs only; no code changes.

## v5.171 (2026-10-26) - hsh H12: web UI

The previous harness web UI (`harness/web_ui_v2.py`) was hard to use
and did not drive the hsh harness at all. The new one runs hsh agents and
follows the upstream harness's web app: session sidebar, centred
composer with preset / permission / plan / model chips, streamed replies
with collapsible thinking and tool cards, question and approval cards,
settings dialog, dark mode, phone layout.

- `helioslm_v5/hsh/web.py` (new): `HarnessApp` (sessions as hsh agents,
  JSONL persistence and resume, background turns, `ctx.questions` and
  `ctx.approval` bridged to the page, permission modes), HTTP server with
  SSE stream, Host/Origin/Content-Type checks, CSP; `--demo`,
  `--openai-base`, `--config`, `--mcp`, `--skills` options.
- `helioslm_v5/hsh/webui/` (new): `index.html`, `app.css`, `app.js`,
  `icon.svg`; no dependencies.
- `helioslm_v5/hsh/loop.py`: `Agent.cancel()`; turns end `cancelled`.
- `helioslm_v5/harness/web_ui_v2.py`: marked superseded (kept for the legacy
  plugin harness and its tests).

Tests: `test_hsh_web.py` (4 new). All hsh tests: 106.

## v5.170 (2026-10-26) - hsh H11: streaming and request retry

hsh made one blocking request per step and failed the turn on the first
429 or 5xx; the upstream harness streams and recovers.

- `helioslm_v5/hsh/llm.py`: `OpenAICompatAdapter(stream=True)` (SSE fold,
  live `on_chunk`), `LLMError.status/transient/retry_after`, HTTP and
  connection errors mapped; `request_retry` row (backoff + jitter,
  honours Retry-After); cached-token and finish-reason fields kept.
- `loop.py`: `agent/assistant-stream` live event; a retry decision may
  raise the step's retry limit (`max_retries`).
- `session.py`: `usage_summary` adds `cached_input_tokens`.
- `presets.py`: `request-retry` in every preset.

The upstream adapter's session-log upload fields are deliberately not
copied (see docs/HSH_HARNESS.md H11).

Tests: `test_hsh_llm.py` (4 new). All hsh tests: 102.

## v5.169 (2026-10-26) - hsh H10: ask the user, plan mode, web_fetch

Three upstream interaction tools hsh lacked.

- `helioslm_v5/hsh/interaction.py` (new): the `ctx.questions` seam and
  `ask_user_question`; plan mode (`plan/mode` log event, plan section in
  the system prompt, `/plan` commands, `exit_plan_mode` with approve /
  keep planning, optional `deny_tools`); `web_fetch` with HTML-to-text
  and a private-address guard re-checked on every redirect.
- `presets.py`: `tool-ask-user` and `plan-mode` in `standard`;
  `tool-web-fetch` opt-in.

Tests: `test_hsh_interaction.py` (4 new); preset tool lists updated. All
hsh tests: 98.

## v5.168 (2026-10-26) - hsh H9: background jobs

The upstream harness lets the model start long commands (servers,
builds, training runs) in the background and read them later; hsh's
`bash` killed anything that outlived its timeout.

- `helioslm_v5/hsh/builtin.py`: `JobTable`; `bash` with `{"jobs": true}`
  takes `run_in_background`, moves a timed-out foreground command to the
  background, and registers `job_list` / `job_output` / `job_kill`.
  Output spills to a temp file outside the workspace; the row's disposal
  kills running jobs.
- `presets.py`: `standard` (and so `code`, `creator`) turns jobs on.

Tests: `test_bash_jobs` (new); preset tool lists updated. All hsh
tests: 94.

## v5.167 (2026-10-26) - hsh H8: MCP client

hsh could not use Model Context Protocol servers (H6 left it out for
lack of an MCP package). The client is now written against the protocol
directly, standard library only.

- `helioslm_v5/hsh/mcp.py` (new): stdio and Streamable HTTP transports,
  handshake, paged `tools/list`, `mcp__<server>__<tool>` tools through the
  normal hsh pipeline, resource tools, server instructions in the system
  prompt, scrubbed child environment with `${VAR}` expansion, `.mcp.json`
  loading. Row `mcp` in `presets.PLUGINS` (opt-in, not in any preset).
- `docs/HSH_HARNESS.md`: H8 section.

Tests: `test_hsh_mcp.py` (5 new, against a stdio server written in the
test). All hsh tests: 93.

## v5.166 (2026-10-26) - hsh H7: agent skills

The hsh harness (`helioslm_v5/hsh/`, after DeepSeek Harness) had no skills:
the upstream harness discovers `SKILL.md` folders, shows the model a
catalog and loads full instructions with a `skill` tool. hsh now does the
same, in the standard library only.

- `helioslm_v5/hsh/skills.py` (new): frontmatter parser (no PyYAML),
  `FilesystemSkills` provider over `.hsh/skills`, `.agents/skills`,
  `.claude/skills`, custom dirs and `~/.hsh|.agents/skills`; `Skills`
  registry (`ctx.skills`) layered by agent scope; the `skills` preset row:
  `skill` tool, catalog logged as a `user/message` (source
  `skill-catalog`) when it changes, `/name` expansion for user-invocable
  skills.
- `presets.py`: `skills` row in `standard` (and so `code`, `creator`).
- `docs/HSH_HARNESS.md`: H7 section.

Tests: `test_hsh_skills.py` (6 new), `test_hsh_presets.py` tool lists now
include `skill`. All hsh tests: 88.

## v5.165 (2026-10-26) - no host-sync graph breaks in RoPE / MoE load count

Fourth GPU round (L4, torch 2.8, fla 0.5.2, pilot 8 x 1024, bf16, 40
steps): all four runs passed. MoE batched 18,237 tokens/s eager (10.6
GB) and 20,419 with `--compile` (9.8 GB, +12%); k3_llamacpp with the
default fla kernel 12,522 eager (13.7 GB) and 20,531 compiled (10.5 GB).
The compiled MoE run hit dynamo's recompile limit (8) on the resume
function after `RotaryEmbedding.forward`: its position checks
(`(position_ids < 0).any()`, `int(position_ids.max().item())`) sync to
the host and broke the graph on every call.

- `RotaryEmbedding.forward` under `torch.compiler.is_compiling()` sizes
  the table from the static sequence length and skips the host-synced
  checks; an out-of-range id still fails in the index. Eager keeps the
  checks and the on-demand growth.
- The training-time expert load count uses `scatter_add` instead of
  `bincount` (data-dependent output length; same counts).
- Graph breaks (dynamo explain, 2-layer pilots, CPU): dense 10 -> 0, MoE
  14 -> 4 (only the `torch.compiler.disable` dispatch is left).
- T155 `test_compile_graph_breaks.py`.

## v5.164 (2026-10-26) - Rename Evastar back to HeliosLM

- The project's public name is **HeliosLM** again (Chinese name 羲和),
  replacing Evastar / 恆星 from v5.133. README, docs, product names, web UI
  title and the test-suite banner say HeliosLM; the GitHub and Hugging Face
  repositories keep their names.
- `helioslm_v5/` is the real package again (git mv back from `evastar/`).
  `evastar/__init__.py` is now the alias package: `import evastar.x.y`
  returns the same module object as `helioslm_v5.x.y`, so scripts,
  notebooks and pickles from v5.134-v5.163 still load.
- `EvastarV5` -> `HeliosLMv5`, `EvastarV5Config` -> `HeliosLMv5Config`; the
  Evastar names stay as aliases in `src/model_v5.py` and
  `configs/config_v5.py`.
- `HELIOS_CKPT_DIR`, `HELIOS_HF_SYNC` and `HELIOS_NOTEBOOK_OUT` are read
  first again; the `EVASTAR_*` names still work as fallbacks.
- Defaults that named Evastar: `package_tier(name=...)` and
  `examples/package_tiers.py --name` default to `helioslm`; the pilot B0
  upload repo defaults to `<account>/helioslm-pilot-b0` (`HF_REPO`
  overrides it).
- `tests/test_legacy_alias.py`, the CI alias check and the zip-checkout
  test now lock the `evastar` alias; the `test_version_never_ahead_of_changelog`
  prefix check accepts `HeliosLM-v` and `Evastar-v`.
- Older changelog entries are left as written.

## v5.163 (2026-10-26) - pilot uses the FLA KDA kernel by default

On an L4 the k3_llamacpp pilot ran 12,466 tokens/s with `--kda-kernel
fla` against 7,238 with the torch kernel and `--kda-recompute` (A5000),
and 20,346 vs 8,293 with `--compile` (same L4), at the same or lower
memory. `examples/pilot_100m.py --kda-kernel` now defaults to `fla`;
without CUDA or without fla installed the layer uses
`chunked_delta_rule` as before (one warning). `pilot_config` and
`HybridAttentionConfig` keep "torch" as the library default.
`--compile` stays opt-in.
## v5.162 (2026-10-26) - MoE compile: no mixed-dtype addmm

Third GPU round (L4 22 GB, torch 2.8, fla 0.5.2, pilot 8 x 1024, bf16):
the MoE pilot with `--compile` failed again, in the same inductor
kernel: `addmm(primals_1, buf3, W^T)` with `primals_1` the fp32 routed
output and `W` the bf16 shared-expert down-projection. Inductor had fused
the residual add `output + shared(flat)` into the matmul although the
two have different dtypes; v5.159's explicit autocast did not change
that graph.

- `DeviceLimitedMoE.forward`: each shared-expert output is cast to
  `promote_types(output, shared)` before the add, the promotion eager
  applies anyway (bit-identical eager results), so the add is no longer
  fused into the bf16 matmul. The v5.159 autocast block is removed.

Same round, k3_llamacpp pilot (tokens/s, peak GB):

| run | tok/s | GB |
|---|---|---|
| `--kda-recompute --compile` | 8,293 | 10.30 |
| `--kda-kernel fla` | 12,466 | 13.73 |
| `--kda-kernel fla --compile` | 20,346 | 10.52 |
| `--kda-kernel fla --batch 16 --auto-batch` (-> 8 x 2) | 12,438 | 20.39 |

FLA vs `chunked_delta_rule` forward + backward on the L4: 4.8 vs 132 ms
(B4 T1024), 11.1 vs 559 ms (B2 T4096).

## v5.161 (2026-10-26) - adaptive micro-batch, grouped-matmul fallback

- `evastar/src/training/adaptive_batch.py`:
  `get_adaptive_batch_size(device)` returns 4 on a CUDA device with less
  than 30 GB, else 8 (a rule of thumb from the first L4 k3 OOM; with
  v5.157's `--kda-recompute` batch 8 fits in 10-14 GB on 24 GB cards).
  `fit_micro_batch(try_step, batch, grad_accum)` measures instead: on a
  CUDA out-of-memory error it halves the micro-batch and doubles the
  accumulation, so tokens per optimizer step stay the same.
  `examples/pilot_100m.py --auto-batch` probes one forward + backward
  with it before training and records the chosen values in run.json
  (the batches drawn then differ from a run started at that size).
- `evastar/src/moe/moe_fallback.py`: `safe_grouped_matmul(inputs,
  weights [E, D, F], expert_indices)` returns `inputs[i] @ weights[e_i]`
  in the original row order: `F.grouped_mm` over expert-sorted rows,
  scattered back, or one matmul per expert written back to its rows when
  `F.grouped_mm` is missing (torch < 2.10). `DeviceLimitedMoE` keeps its
  own fused dispatch with the v5.156 fallback.
- T154 `test_adaptive_batch_fallback.py`.
## v5.160 (2026-10-26) - FLA chunk_kda kernel for the k3 KDA layer

On an RTX A5000 (torch 2.8, triton 3.4) flash-linear-attention 0.5.2's
`chunk_kda` computed the same k3 recurrence as `chunked_delta_rule`
(bf16, relative error 4.6e-3) in 0.72 vs 14.8 ms forward and 2.9 vs
81.5 ms forward + backward at B4 T1024 H16 D64 (B2 T4096: 5.5 vs 261 ms).

- `HybridAttentionConfig.kernel` ("torch" default, "fla"; "fla" needs
  style "k3"). With "fla", CUDA, fla importable and no packed documents,
  `GatedDeltaAttention` calls `fla_kda`: q / k / v / beta in the autocast
  dtype, the log gate and the state in fp32, scale 1 (q is already
  scaled), the carried state in and out. Otherwise (CPU, fla missing:
  one warning, position_ids restarts) it uses `chunked_delta_rule`.
  `recompute` is not applied to the FLA path (FLA recomputes inside).
- `pilot_config(kda_kernel=)`, `examples/pilot_100m.py --kda-kernel fla`.
- fla is not a dependency: install it on the GPU machine with
  `pip install --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2`
  (0.6.0 needs triton >= 3.5).
- T153 `test_kda_fla.py` (CPU, stand-in chunk_kda in FLA's layout):
  arguments, outputs, state and gradients equal the torch kernel; the
  autocast dtype; the fallbacks.
## v5.159 (2026-10-26) - MoE compile under bf16 autocast

Second GPU round (RTX A5000 24 GB, torch 2.8, pilot 8 x 1024, bf16):
the MoE pilot with `--compile` still failed, now after the v5.158
eager dispatch: the graph dynamo compiles for the code that resumes
after `_dispatch_batched` ran without the caller's autocast, and an
fp32 addmm got a bf16 input (`self and mat2 must have the same dtype,
but got Float and BFloat16`, in the inductor code of that resume graph).

- `DeviceLimitedMoE.forward` reads the autocast state before the
  dispatch and runs the up projection and shared experts inside an
  explicit `torch.autocast` with that state. Eager runs are unchanged
  (the same autocast is entered again, or none).
- T152: compiled vs eager loss under bf16 autocast.

Same round, k3_llamacpp pilot with `--kda-recompute` (v5.157): 7,238
tokens/s at 13.55 GB (no OOM), 7,161 at 11.06 GB with `--ce-chunk
2048`, 13,342 at 10.25 GB with `--compile` (1.84x). FLA 0.5.2
`chunk_kda` matches `chunked_delta_rule` (bf16, rel. error 4.6e-3) and
is 20x faster forward, 28-48x forward + backward.

## v5.158 (2026-10-26) - MoE under torch.compile

First L4 compile run (torch 2.8, triton 3.4, pilot 8 x 1024, 40 steps):
dense went from 24,711 to 30,360 tokens/s (+23%) and 8.04 to 6.95 GB
with `--compile`, but the MoE pilot failed: dynamo raised
GuardOnDataDependentSymNode at the per-expert count loop of
`_dispatch_batched`.

- `DeviceLimitedMoE._dispatch_blocked` / `_dispatch_batched` are
  `@torch.compiler.disable`: both sync per-expert counts to the host and
  build data-dependent shapes, so they run eagerly; the router, shared
  experts and the rest of the model are compiled. Eager runs unchanged.
- T152 `test_moe_compile.py`: the disable marker, and a compiled model
  (dynamo, eager backend) gives the eager loss and gradients for the
  blocked, batched and grouped dispatch.
## v5.157 (2026-10-26) - recompute the chunked KDA recurrence

The k3_llamacpp pilot (640 wide, 8 layers, 32k vocab) ran out of memory
at 8 x 1024 on a 22 GB L4 with and without chunked CE. Counting the
tensors autograd saves (fp32, one 1024-token row): 3.1 GB in all, of
which each KDA layer saves 259 MB and each MLA layer 40 MB. The chunked
delta rule works in fp32 whatever the autocast dtype, and its per-channel
sub-chunk pair decays ([sub, sub, Dk] per sub-chunk) are kept for the
backward pass.

- `HybridAttentionConfig.recompute` (default False): with gradients on,
  `GatedDeltaAttention` runs `chunked_delta_rule` under
  `torch.utils.checkpoint` (non-reentrant), so only its inputs are saved
  and the backward pass runs the chunked forward again. Outputs and the
  carried state are bit-identical; gradients equal to 1e-6. The per-token
  loop and no-grad forwards are unchanged.
- `pilot_config(kda_recompute=)`, `examples/pilot_100m.py --kda-recompute`.
- T151 `test_kda_recompute.py`.

CPU, same pilot, one 1024-token row: saved for backward 3.1 -> 1.8 GB
(-41%), forward + backward about 10% slower. At 8 rows that is about
10 GB less.
## v5.156 (2026-10-26) - grouped MoE dispatch on older torch

The first GPU MFU run (1x L4 24 GB, torch 2.8 image, pilot 8 x 1024,
bf16, 30 steps) failed every `--moe-dispatch grouped` run with
`AttributeError: torch.nn.functional has no attribute 'grouped_mm'`:
`F.grouped_mm` is new in torch 2.10.

- `sigmoid_moe.HAS_GROUPED_MM`: without `F.grouped_mm`, "grouped" runs
  the batched (padded bmm) GEMMs, which give the same experts' outputs.
- `examples/moe_dispatch_bench.py` records `grouped_mm` (False: the
  grouped timing is the batched path).
- `test_moe_batched_dispatch.py::test_grouped_without_grouped_mm`.

Measured in the same run (tokens/s, peak memory):

| run | tok/s | peak GB |
|---|---|---|
| dense | 24,875 | 8.04 |
| dense, `--ce-chunk 2048` | 22,825 | 5.52 |
| moe (batched) | 18,016 | 10.68 |
| moe (batched), `--ce-chunk 2048` | 16,938 | 8.14 |

Chunked CE saves 2.5 GB per micro-batch at a 32k vocabulary for 6-8%
throughput; it stays opt-in. The k3_llamacpp pilot ran out of memory at
8 x 1024 on 22 GB with and without chunked CE.

## v5.155 (2026-10-26) - daily gate covers v5.154 sidecar suites

Upstream's v5.154 subsystems (TW2 zh-TW corpus, offline API accounting)
shipped with pytest-style sidecar files (`test_zhtw_corpus.py`,
`test_api_accounting.py`) that CI's pytest step collects but the
mandated daily gate `python -m helioslm_v5.tests.test_v5` never
executed — a regression in either would pass the daily gate unnoticed.
Worse, `test_zhtw_corpus.py` could not even RUN on this Windows host:
five `read_text()` calls relied on the locale default encoding and died
with `UnicodeDecodeError: 'cp950'` on the UTF-8 manifest (CI is Linux,
so the failure never showed).

- `evastar/tests/case_upstream_suites.py` (new): `test_zhtw_corpus_suite`
  and `test_api_accounting_suite` call every sidecar test function
  directly — parametrized cases with their full parameter lists, the
  `tmp_path` fixture with a real TemporaryDirectory — and pin the exact
  test_* function set, so the day upstream ADDS a sidecar test the
  daily suite fails loudly ("register it") instead of silently
  under-covering. Registered in TESTS (107 -> 109).
- `evastar/tests/test_api_accounting.py`: pytest import is now optional
  via a shim covering exactly the two features used —
  `mark.parametrize` (collection-time no-op; direct calls pass arguments
  explicitly) and `raises(match=...)` (pytest semantics: re.search on
  str(exception)). pytest is not installed in the local runtime.
- `evastar/tests/test_zhtw_corpus.py`: the five locale-dependent
  `read_text()` calls now pass `encoding="utf-8"`, matching the writer
  side (which already wrote UTF-8). Verified on a cp950-default host.

Tests: the two wrappers are T149/T150; the suite passes 109/109 (lite
config, CPU), `test_opencc` self-skips without OpenCC as designed.

## v5.154 (2026-10-25) - Roadmap TW2: zh-TW pretraining corpus pipeline

TW2 asks for ~100M tokens of Taiwan Traditional Chinese with
reproducible dedup and Traditional-share statistics, every document
keeping its licence and attribution. The repo could already filter by
zh variant (`data_quality.zh_variant`) but had no dedup, no s2twp
conversion and no per-document attribution.

- `evastar/src/training/zhtw_corpus.py` (numpy only; OpenCC imported
  only by a converting source):
  - `SOURCES`: zhwiki (wikimedia/wikipedia 20231101.zh, CC-BY-SA-4.0,
    OpenCC `s2twp`, keeps tw/mixed after conversion), fineweb2
    (HuggingFaceFW/fineweb-2 cmn_Hani, ODC-BY-1.0, keeps only text that
    is already `tw`: converted mainland web text is not Taiwan text),
    datagov (local JSONL, OGDL-Taiwan-1.0; a record without `provider`
    is dropped because OGDL requires naming the agency);
  - `Deduper`: exact (sha256 of NFKC, whitespace-free text) plus
    MinHash near-dup (character 5-grams, 128 seeded permutations mod
    2^31-1, 16 LSH bands, estimated Jaccard >= 0.8); first copy wins;
  - `process`: attribution -> LB3 heuristics -> conversion -> variant ->
    dedup, counting each drop reason and the kept text's CJK /
    Traditional-only / Simplified-only characters (`trad_share`).
- `examples/tw2_prepare_corpus.py`: reads datagov, zhwiki, fineweb2 in
  that order (so dedup keeps the best-attributed copy), splits `--tokens`
  by `--shares` (default 0.1 / 0.3 / 0.6, renormalised over present
  sources), counts with `--tokenizer` or in units, and writes JSONL
  shards, `manifest.json` (revision pinned to the dataset commit, drop
  counts, Traditional share, shard sha256, `corpus_sha256`) and
  `ATTRIBUTION.md`. Shards feed `pilot_prepare_data.py --text`.

Not run at 100M here: the cloud container reaches huggingface.co
metadata but not its data CDN, and not data.gov.tw. The full run is for
the pod: `python examples/tw2_prepare_corpus.py --out /workspace/tw2
--tokens 1e8 --tokenizer data/pilot/tokenizer.json --datagov <dir>`.

Tests (T148, `evastar/tests/test_zhtw_corpus.py`): normalisation and
seeded MinHash (Jaccard estimate within 0.12); exact and near dups
dropped, unrelated kept; provider rule, converter-before-variant,
convert source without converter refused; CLI on local files gives the
same `corpus_sha256` twice, stops at the budget, drops a datagov
document seen again in fineweb2; the OpenCC case (s2twp gives
這個軟體的記憶體和網路) skips when OpenCC is absent, as in CI. Disabling
the exact or the near-dup check fails T148.

## v5.153 (2026-10-25) - alias loader `get_code` + suite `--list` probe

The v5.134 rename (`helioslm_v5` -> `evastar`, meta-path alias shim)
silently broke the daily-maintenance mandated gate command
`python -m helioslm_v5.tests.test_v5`: `runpy._get_module_details`
requires `loader.get_code`, and `_AliasLoader` did not provide it —
the command died with `AttributeError: '_AliasLoader' object has no
attribute 'get_code'` before a single test ran. Plain `import` still
worked, which is exactly how the breakage shipped unnoticed.

- `_AliasLoader.get_code` / `.get_source`
  (`helioslm_v5/__init__.py`): compile/read the real evastar source file
  (resolved via `find_spec`, parent packages only — no execution), so
  `python -m helioslm_v5.x.y` behaves like `python -m evastar.x.y` and
  tracebacks point at the canonical path. Loud `ImportError` when the
  alias target has no readable origin.
- `_AliasFinder` now carries the real spec's `origin` (and
  `submodule_search_locations` for packages) onto the alias spec.
  `spec_from_loader` defaults `origin=None`, and runpy stamps
  `spec.origin` into `__file__` — with get_code alone the module still
  ran with `__file__ = None`, crashing `Path(__file__)` at import time
  (found by the first repaired `-m` run, fixed before shipping).
- `evastar/tests/test_v5.py main()` gains `--list`: prints
  `TESTS=<count>` and exits 0 without running the suite — a fast smoke
  probe for the mandated entry point.

Tests (T146/T147, in `case_harness_repair.py`, registered in TESTS):
`test_alias_loader_get_code` locks the loader surface and that the code
object compiles from `evastar/tests/test_v5.py`;
`test_alias_dash_m_smoke` runs the mandated command end-to-end in a
subprocess and asserts rc==0 plus a TESTS count matching the in-process
registry. Suite: 106/106 PASS (lite config, CPU).

Version calibration: `model_name` had drifted to `Evastar-v5.134` while
the changelog head was v5.152 (an 18-minor lag accumulated from upstream
entries that do not update it); re-calibrated to v5.153 per the daily
rule (changelog head + 1).

## v5.152 (2026-10-25) - cpt_hf.py: chunked output head + cross-entropy

`cpt_hf.py --ce-chunk N` (default 0 = full logits, unchanged) trains a
Hugging Face base without materializing the [tokens, vocab] logits. At
Gemma's 262k vocabulary those are 4.3 GB in fp32 for one 4096-token
micro-batch, the largest single tensor of a route-B step.

`lm_loss(model, x, y, ce_chunk)` calls the model, through the DDP wrapper
so its gradient sync is untouched, with `logits_to_keep=1` and
`output_hidden_states=True`, then runs `pretrain.chunked_lm_loss` (v5.141)
on the last hidden state and `get_output_embeddings().weight`, with the
config's `final_logit_softcapping` (via `get_text_config()`). The one
kept logit row is added at weight 0 so every parameter the forward used
still gets a gradient under `find_unused_parameters`. A head with a bias
is refused.

Before training, `check_chunked_head` compares the chunked loss with the
full-logits loss on one 128-token window (fp32, no grad) and stops the
run if they differ by more than 1e-3, so a model whose last hidden state
is not the head input fails at start-up instead of training on a wrong
loss.

T145 (test_cpt_chunked_ce.py), on a tiny model with the Hugging Face
causal-LM surface: loss and every gradient equal full logits (with and
without soft cap), only one logit row is computed, the check accepts it
and refuses a pre-norm hidden state, a DDP-style wrapper is unwrapped,
and `train(ce_chunk=...)` follows the full-logits loss curve. Not yet run
on a real Gemma checkpoint (transformers is not installed in CI); the
start-up check covers that on the first real run.

## v5.149 (2026-10-24) - grouped-GEMM MoE dispatch

`moe.dispatch="grouped"` (`pilot_100m.py --moe-dispatch grouped`) runs
the routed experts as two `torch.nn.functional.grouped_mm` calls over
the expert-sorted token rows, with per-expert offsets. The "batched" path
scatters those rows into a zero-padded [A, C, D] tensor (C = the largest
expert load) and multiplies the padding too; grouped skips the scatter
and the A * C - N * K padded rows. Routing, the active-expert stacking
(idle experts still get no gradient) and the activations (SwiGLU, clamped
SwiGLU, SiTU with its per-expert norm, situ_k3) are shared with
"batched", and it falls back to "blocked" in the same cases.

CPU fp32 forward + backward of one layer (`moe_dispatch_bench.py`, 4096
tokens, hidden 640, 16 experts top-2, expert hidden 448): blocked 0.201 s,
batched 0.199 s, grouped 0.139 s (1.43x batched). The pilot default stays
"batched" until grouped is measured on a GPU (`moe_dispatch_bench.py
--device cuda` now times all three).

`test_moe_batched_dispatch.py` runs every pin for both "batched" and
"grouped" (outputs and all gradients match blocked, skewed routing with
idle experts, fallback, whole model, bf16 autocast);
`test_k3_llamacpp_parts.py` checks grouped with situ_k3.
## v5.148 (2026-10-24) - local deployment packages per tier

`evastar/src/export/package.py` `package_tier(model, config, tier, out_dir)`
writes one directory per local tier of the README *Product roadmap*
(L-Edge / L8 / L16 / L24 / L48+):

- the tier's GGUF files from `export_llamacpp_gguf` (deepseek2 or
  kimi-k3, picked by `llamacpp_arch`): L-Edge / L8 Q4_K + Q8_0, L16 F16 +
  Q4_K, L24 Q4_K, L48+ Q8_0 + F16 + Q4_K (F16 stands in for the table's
  BF16, Q4_K for Q4_K_M / Q6_K);
- an Ollama `Modelfile` (raw prompt template, the tier's context) when a
  tokenizer is embedded; id-only files get none;
- `README.md` with the `llama-cli` / `llama-server` commands (`-ngl 99`
  on GPU tiers, CPU only on L-Edge);
- `manifest.json`: architecture, context, per-file size, sha256 and
  whether the weights take at most 75% of the tier's memory.

`examples/package_tiers.py --run <pilot run> --out dist/` packages a
`pilot_100m.py` checkpoint (tokenizer from the run's data directory,
`--tokenizer` or `--no-tokenizer`); the real weights go through the same
call once they exist. kimi-k3 packages need an Ollama build whose bundled
llama.cpp has that architecture; llama.cpp has it since f5027fb.

Checked in llama.cpp f5027fb: every file of a 2-layer dense pilot and the
8-layer `k3_llamacpp` pilot (random 2-step weights) loads and runs; cosine
of llama.cpp logits to the PyTorch model: F16 1.0000 / 1.0000, Q8_0
0.9999 / 0.989, Q4_K 0.983 / 0.987 (dense / kimi-k3). At pilot width 640
the Q4_K rows are not a multiple of 256, so most kimi-k3 tensors fall back
to Q8_0 and Q4_K is barely smaller there; real widths are multiples of 256.

T142 (test_package_tiers.py): tiers match the README table, files /
hashes / sizes match the manifest, Modelfile with a tokenizer, fit flag,
kimi-k3 package, refusals, and the CLI on a pilot run directory.

## v5.147 (2026-10-24) - HDL track H0: VerilogEval v2 harness

First piece of the chip-design (HDL) track. `evastar/eval/hdl_bench.py`
scores VerilogEval v2 spec-to-rtl (NVlabs/verilog-eval, MIT, 156
problems) the way upstream does, so numbers compare with published ones:

- the upstream spec-to-rtl prompt (system message, `Question:`/`Answer:`,
  `[BEGIN]`/`[DONE]`, optional 1-shot prefix);
- upstream code extraction, `iverilog -g2012 -s tb` + `vvp` under 30 s,
  and the `sv-iv-analyze` failure codes (S, C, T, R, ...);
- unbiased pass@k; optional pyslang lint and yosys synthesis per sample,
  reported next to (never inside) the pass rate;
- `fetch` pins the upstream commit and writes a sha256 manifest; `load`
  rejects a changed cache; `self-check` scores the references renamed to
  TopModule and must reach 156/156 before a model run.

`examples/hdl_bench_run.py` runs a Hugging Face model on the pod. CI now
installs Icarus Verilog. T141 (test_hdl_bench.py) pins the prompt,
extraction, failure codes, manifest and pass@k, and simulates two
upstream problems (fixtures, MIT notice included).
## v5.146 (2026-10-24) - Pilot B0: keep the checkpoint after the pod

`pilot_b0_pod.sh` gains step 5: while step 4's benchmarks run, the final
checkpoint uploads to a private HF model repo (`HF_REPO`, default
`<account>/evastar-pilot-b0`); `results/` follows once step 4 ends. The
upload uses the network only, so it adds no GPU time, and the pilot no
longer lives only on a billed volume. GGUF conversion and the llama.cpp
generation check run later on a local GPU instead of the pod.

## v5.144 (2026-10-24) - Pilot B0: access preflight and pinned pod packages

The 2026-10-24 cloud dry run found that the pod's HF account cannot yet
download four gated datasets (three zh-TW corpora in the CPT mixture and
TW-JusticeBench). `fetch_mixture.py` only checked card licences, so those
sources would have failed mid-run without their share moving elsewhere,
and the pilot's pass rule needs TW-JusticeBench. The pod now checks
access first and stops before any GPU work.

- `examples/fetch_mixture.py`: `HfApi.auth_check` per source; `plan(...,
  no_access=)` skips them with `no download access (<error>)` and gives
  their share to the rest of the phase; `blocked()` lists them; the run
  stops when any are blocked unless `--allow-blocked`; `--check-only`
  writes the plan to `manifest.json` without downloading (the tokenizer
  is loaded only after the check).
- `examples/base_gap_eval.py --check-access`: same check for the eval
  sets and the Hub models; exit 1 if any are missing.
- `examples/pilot_b0_pod.sh`: step 0 runs both checks and stops the pod
  on failure; transformers / accelerate / datasets / huggingface_hub /
  tokenizers pinned to the dry run's versions.
- T134 gains `test_plan_no_access`.
## v5.143 (2026-10-24) - Pilot B0: common benchmarks

Step 4 of `examples/pilot_b0_pod.sh` scores the E2B base and the pilot
checkpoint on the benchmarks model cards report, so the pilot's numbers
compare directly with other models. Recorded only; the pass rule in
`docs/PILOT_B0.md` is unchanged.

- `lm-eval[hf,math]==0.4.13` installed on the pod (pinned task
  definitions); `accelerate launch` data-parallel, half the GPUs per model.
- Tasks and shots: mmlu / mmmlu_zh_cn / winogrande 5, arc_challenge 25,
  hellaswag 10, truthfulqa_mc2 0, gsm8k 5, bbh_cot_fewshot 3,
  minerva_math500 4, humaneval 0, mbpp 3.
- Medicine and science, 0-shot: medqa_4options, medmcqa, sciq, AGIEval
  gaokao physics / chemistry / biology / mathqa, sat_math, math. PubMedQA
  is left out (its dataset is a loading script; datasets>=4 refuses it).
- `EVAL_RESERVE_H` (default 2.0 h, was a fixed 1 h) is kept after training
  for saving and steps 3-4; step 4 is time-boxed to what is left.
- Results: `/workspace/results/std_bench/{e2b_base,pilot_b0}/`.
## v5.142 (2026-10-24) - hybrid (KDA + MLA) and K3-block models run in llama.cpp

Until now only the dense / MoE MLA configs exported to llama.cpp
(`deepseek2`); everything with KDA layers was refused. llama.cpp f5027fb
already ships a `kimi-k3` graph (KDA + nope MLA + MoE, plus LatentMoE and
attention residuals), so the KDA layer is aligned to it and exported to
it, with no C++ to maintain.

`hybrid_attention.style="k3"` (default "default", unchanged) makes
`GatedDeltaAttention` compute that graph's KDA layer:

- the state decays before the retrieval, and the write has a sigmoid
  strength per head: `S' = exp(g) S`, `u = beta (v - S'^T k)`,
  `S = S' + k u^T`, `o = S^T q`;
- q and k are L2-normalized as `x / sqrt(sum x^2 + eps)` (q then scaled
  by 1/sqrt(Dk));
- log-decay `g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) +
  dt_bias))` with `gate_lower_bound` (default -5) and a rank `gate_rank`
  (default the head dim) projection, initialized to decay 0.982 like the
  default style;
- output: RMS norm over each head (learned [Dk] weight) times
  `sigmoid(out_gate(x))`, then `o_proj`.

It needs `per_channel_decay=True` and a short conv. `chunked_delta_rule`
takes `log_decay` / `decay_first` and a per-head write strength.

The rest of the K3 block is aligned the same way (all opt-in, defaults
unchanged):

- `attention_residual_style="block"` (with `use_attention_residuals`):
  Kimi K3's block attention residuals. Every `attn_res_block_size`
  layers the raw layer input is banked and the residual stream restarts
  from that layer's attention output; each sublayer and the final norm
  read a softmax mix of the bank and the current stream, scored by a
  learned [hidden] vector against each RMS-normalized candidate (zero
  init = uniform mix). `block_res_mix` in `model_v5.py`.
- `moe.router_input="full"`: LatentMoE routes on the full-width input;
  the experts stay in the latent space.
- `moe.activation="situ_k3"`: K3's situ GLU, `beta * tanh(a / beta) *
  sigmoid(a) * linear_beta * tanh(b / linear_beta)` (`situ_beta`,
  `situ_linear_beta`; linear beta <= 0 leaves b as is), in the routed,
  shared and dense FFNs, blocked and batched dispatch.
- `k3_block_config(size, llamacpp=True)` and the pilot arch
  `k3_llamacpp` (`pilot_100m.py --arch k3_llamacpp`): the K3 block with
  all of the above, nope MLA, a 4-tap short conv and as many KDA heads
  as MLA heads. The lite, mid and full presets all export; multimodal
  configs export their text model only, as llama.cpp's own Kimi-K3
  converter does.

`export_llamacpp_gguf` now picks the architecture
(`llamacpp_arch(config)`): `deepseek2` as before, or `kimi-k3` for
configs that pass `kimi_k3_incompatibilities` (style "k3", nope MLA, one
head count for KDA and MLA layers; LatentMoE with `router_input="full"`,
attention residuals in the "block" style, SwiGLU or `situ_k3`). KDA
layers write `attn_{q,k,v}`, split `ssm_conv1d_{q,k,v}`,
`ssm_f_a/f_b`, `ssm_beta`, `ssm_a = -exp(A_log)`, `ssm_dt.bias`,
`ssm_g`, `ssm_norm`; MLA layers write the deepseek2 tensors without the
RoPE permutation, plus `attn_gate` for the output gate; per-layer
`head_count_kv` (0 = KDA). The graph only has the situ activation, so
SwiGLU is written as situ with beta 1e30 (`beta * tanh(g / beta)` is `g`
to float rounding) and linear beta 0. GGUF keys may now contain `-`
(llama.cpp architecture names).

Checked in llama.cpp f5027fb (CPU, `llama_decode` logits of every
position, lite shapes, 4 layers = 3 KDA + 1 MLA unless noted), max abs
difference to Evastar's logits (scale ~1.5), f32: plain 4.5e-5; token by
token (ubatch 1) 4.7e-5; 300 tokens 5.4e-5 (ubatch 7: same); MLA output
gate 2.9e-5; Evastar chunk 16 3.8e-5; first_k_dense 1 6.1e-5; two shared
experts 5.3e-5; zero-centered norms 4.9e-5; 8 layers alternating 4.1e-4;
f16 2.3e-3 (top-1 1.000). q8_0 / q4_k on these random 128-wide
weights: cosine 0.998 / 0.875. With the K3 parts: LatentMoE 5.6e-5;
situ_k3 + a dense layer 5.0e-5; block residuals (block 2, scores std
0.1) 1.8e-4; `k3_block_config("lite", 8 layers, llamacpp=True)` 6.3e-5;
the `k3_llamacpp` pilot shape (hidden 640, 16 heads, vocab 32768, 4
layers) 1.3e-4, token by token 1.5e-4. Larger residual scores (std 1)
give up to 1e-2, but Evastar's own fp32 vs fp64 logits already differ
by 1e-3 there (the score softmax amplifies rounding); breaking the bank
restart or the score norm gives O(1) differences.

Tests: `tests/test_kda_k3_style.py` (T137) checks the layer against a
reference written from `src/models/kimi-k3.cpp`, chunked against the loop
(padding, packed documents, gradients), prefill then decode, and the fp64
chunk form. `tests/test_llamacpp_kimi_k3.py` (T138) recomputes the
kimi-k3 graph from the exported GGUF tensors and metadata only and
matches Evastar's logits on 12 variants, and checks metadata, the
architecture choice and the refusals. `tests/test_k3_llamacpp_parts.py`
(T139) pins block residuals (layout, restart, uniform zero init, cached
decode, score gradients), the full-width router, situ_k3 (formula,
blocked = batched) and the presets (export for every size; the
llama.cpp k3 block trains).
## v5.141 (2026-10-24) - Fused chunked output head + cross-entropy

The RTX 4060 MFU sweep spent 14-20% of GPU time in dtype copies, much of
it the fp32 copy of the [tokens, vocab] logits, and the logits are what
made `--batch 8 --seq 1024` run out of memory (bf16 logits, their fp32
copy and its gradient: about 2.5 GB at vocab 32768; 8.6 GB for one fp32
copy at Gemma's 262k vocab).

- `training.pretrain.chunked_lm_loss(hidden, weight, targets, mask,
  softcap, chunk)`: the output head and the cross-entropy run `chunk`
  tokens at a time, and the forward computes the gradients for the hidden
  states and the head weight in the same pass (a custom autograd
  function: nothing is recomputed, only one chunk's fp32 logits exist).
  Target masks and the final logit soft cap are supported.
- `EvastarV5.forward(return_logits=False)` skips `lm_head` and returns
  the final-normed hidden states.
- `pretrain(ce_chunk=N)` / `pilot_100m.py --ce-chunk N` (default 0 = full
  logits, unchanged) use it for plain and SFT-masked batches; logit-KD
  batches keep full logits.

`tests/test_chunked_ce.py` (T140): loss and gradients equal full-logits
cross-entropy (masks, soft cap, ragged chunks, bf16), model gradients
match for dense and MoE, and `pretrain` logs the same losses either way.

## v5.140 (2026-10-24) - KDA chunk form without the pair-decay tensor

The RTX 4060 MFU sweep put the k3_block pilot at 3% MFU (1.6k tok/s),
with ~41% of GPU time in the per-channel `chunked_delta_rule` building
one fp32 [B, H, n, n, Dk] pair-decay tensor per chunk and running a
Python loop of solves. `chunked_delta_rule` now:

- computes everything that does not depend on the carried state (the
  k-k and q-k pair matrices, the unit-triangular solve, and their
  products with v and with the decayed k) for all chunks at once; the
  sequential loop over chunks only does [n, D] x [D, D] products;
- for per-channel decay splits the rows of a chunk into sub-chunks of 16
  tokens: pairs inside a sub-chunk keep the exact pairwise form
  ([16, 16, Dk]); pairs with earlier columns factor through the
  log-decay R at the end of the previous sub-chunk,
  `exp(G_t - G_j) = exp(G_t - R) exp(R - G_j)`, where both factors are
  <= 1, so they are plain matmuls with no overflow.

Same results as the per-token loop (fp64 to 1e-10, gradients to 1e-9,
clamp-floor decays finite). On CPU at B=2, H=8, T=1024, Dk=64, chunk 64
forward+backward went from 2.63 s to 0.46 s. GPU numbers from the 4060
follow in the PR. `tests/test_kda_subchunk.py` (T136) adds 43 tests.
## v5.139 (2026-10-24) - Training speed from the RTX 4060 MFU run

An eager MFU sweep of `examples/pilot_100m.py` ran on an RTX 4060 8 GB,
at 65,536 tokens per step. Peak memory was ~3–5 GB because the PC was
nearly out of RAM. torch.profiler found three bottlenecks that only
needed defaults changed:

- **MLA training on the expanded path.** `attention.expanded_training`
  is new and on by default. With `use_absorption`, a cache-free training
  forward (no past, `use_cache=False`) now runs the expanded K/V + SDPA
  path. The weights and math are the same, but no eager
  `[B, H, T, T]` score tensor is built. On the 4060 at seq 1024 this
  gave 2.1x tok/s and 40% less memory (15.9k vs 7.5k tok/s, 2.9 vs
  4.8 GB). The best dense setting went from 14.8k to 20.3k tok/s, which
  is 28% to 39% of the card's measured 29 TFLOPS bf16 peak.
  - These keep the absorbed path: eval forwards, decode, prefill with a
    cache, fp8 caches (they quantize c_kv even without a cache), sparse
    top-k, and KV-sharing layers, which read the source's latent cache.
  - `MLA._train_expanded` holds the rule. `False` restores v5.138
    training.
- **Pilot defaults.** `pilot_config` and `pilot_100m.py` now default to
  `moe_dispatch="batched"`. Blocked dispatch was launch-bound (about
  6,800 small matmuls per 2 steps): 769 vs 166 ms per step, 2.95x slower
  at b4 s512. They also default to `kda_chunk=64`; the per-token loop
  was 8–18x slower. The model-level `moe.dispatch` default stays
  "blocked", because serving relies on its batch-independent bit
  stability.
- **Per-step logging.** `pretrain` logs `step_tokens_per_s` on every
  step and `peak_mem_gb` on CUDA. Before this, tok/s appeared only at
  eval steps, and that window included warmup.
- `tests/test_mla_expanded_training.py` (T135) covers the change:
  - Loss and every gradient match the absorbed training forward with
    the plain config, the output gate, a soft cap, a learnable sink,
    sliding window + global layers, K=V, a padding mask, packed
    position_ids, and KV sharing.
  - It checks which path is taken in train, eval, with a cache, with
    fp8, and with sparse top-k.

Measured but not changed yet:

- `--compile` needs triton, which is not installed on the 4060 PC.
- The k3_block KDA chunk recurrence (fp32, three-operand einsum, 41% of
  GPU time) runs at 1.6k tok/s.
- 14–20% of GPU time goes to dtype copies, from autocast re-casting the
  fp32 weights and from `logits.float()`.

## v5.138 (2026-10-24) - cpt_hf fixes from the RTX 4060 smoke run

`examples/cpt_hf.py` was run once on an RTX 4060 before any pod opened:
a tiny random `Gemma4ForCausalLM` (same family as gemma-4-E2B, 2 layers,
local tokenizer, no downloads) on a fetch_mixture-style data dir, 20
steps. It passed: it trained on CUDA, the loss fell 6.26 to 5.31, the
decay source switch came at step 16, the outputs were written, and
`final/` reloaded and generated. Fixes for what the run turned up:

- `fit_warmup`: `wsd_decay_start` never starts decay before warmup
  ends, so any run shorter than the default warmup (100 steps) silently
  skipped the decay phase and never switched to the decay sources.
  `main()` now clamps warmup to the decay start, prints that it did, and
  records `warmup_used` in `run.json`. The 3B-token pod run (about 2,860
  steps) is unchanged.
- `from_pretrained(dtype=...)` replaces the `torch_dtype=` keyword, which
  transformers 5 deprecates.
- `--dry-run` loads the model, applies `--freeze`, writes
  `<out>/dry_run.json` (model class, trainable / frozen counts, frozen
  parameter groups) and exits. `pilot_b0_pod.sh` runs it before
  training, to confirm that the multimodal gemma-4-E2B loads for causal
  LM and that the default freeze reaches its per-layer tables and its
  vision / audio towers. The smoke run could not check this offline.
- `log.jsonl` is closed before the final save, and the console prints
  the last step as well.
- `tests/test_cpt_pilot.py` (T134) adds two tests. A 20-step run with
  warmup 100 still switches to the decay sources at step 16, and
  `dry_run_report` lists the frozen groups.

Not changed yet: `lm_loss` upcasts the full-vocabulary logits to fp32,
about 4.3 GB per micro-batch at vocab 262k and seq 4096. A chunked
cross-entropy would free that memory on the pod.

## v5.137 (2026-10-24) - Route B pilot B0: Gemma 4 E2B continued pretraining

The owner approved the base-gap eval plus a Gemma 4 E2B pilot, US$320 in
total; B1 does not run. One pod script fetches and tokenises the CPT
mixture, continues pretraining E2B on 3B tokens and scores the result
against its own base. Runbook and pass rule: `docs/PILOT_B0.md`.

- `examples/fetch_mixture.py`: for each `hf:repo[:config]` source, check
  the dataset card licence against the manifest's (same licence family),
  skip `review` / mismatched / non-hf sources and give their share to the
  rest of the phase, stream rows through the LB3 heuristics and the
  source's `zh_variants`, write BOS + ids + EOS as uint32 per-source
  shards up to the token budget, and record everything in
  `manifest.json` (`cpt-data/1`).
- `examples/cpt_hf.py`: continued pretraining of a Hugging Face causal LM
  on those shards: `MixedSource` draws each sequence from one source by
  weight, WSD schedule with the decay-phase source switch, fp32 master
  weights under bf16 autocast, gradient checkpointing, DDP via torchrun,
  `--freeze` (per-layer tables and vision / audio towers by default),
  `--max-hours` stop that still saves `final/`.
- `examples/pilot_b0_pod.sh`: base-gap eval and data fetch in parallel,
  then training, then the pilot eval; a watchdog stops the pod at
  `MAX_COST`.
- `examples/base_gap_eval.py --base / --refs`: measure gaps for any
  model pair (here the pilot checkpoint against `google/gemma-4-E2B`).
- `evastar/tests/test_cpt_pilot.py` (T134).
## v5.136 (2026-10-24) - Pin three newer MIT teacher releases

- `eval/teacher_license_audit.py`: a 2026-10-24 re-survey of the teacher
  whitelist found newer open-weight releases. Three are plain MIT and are
  added after a live audit of the Hub (each LICENSE text read, then its
  hash pinned):
  - deepseek-ai/DeepSeek-V4.1-Flash-1017: a minor update of V4.1-Flash,
    same architecture, the same MIT text (same hash). It ships no Jinja
    chat template; prompts go through the repository's encoding scripts.
  - deepseek-ai/DeepSeek-V4-Pro-0813: the official V4-Pro release that
    supersedes the preview; the same MIT text (same hash).
  - zai-org/GLM-5.3-Flash: MIT, Copyright (c) 2026 Z.AI Co., Ltd (unlike
    GLM-5.3, which carries the GLM-5.3 License).
  The re-survey also found every already-pinned licence hash unchanged.
- `benchmarks/teacher_license_audit_2026-10-24.json` (registered in
  `benchmarks/verification_tiers.json`): the live audit of
  the three rows (Hub revision, LICENSE hash equal to the pin). Taken with
  a REST fetch equivalent to `hub_fetch` (huggingface_hub is not installed
  in the build container).
- `src/training/distill_gen.py`: new teacher alias
  `deepseek-v4.1-flash-1017`. The default teacher is unchanged.
- Tests: `test_teacher_license_audit.py` counts 17 teachers and adds
  `test_2026_10_24_rows`; `test_distill_gen.py::test_licence_gate` checks
  the new alias.
## v5.135 (2026-10-24) - Text in for llama.cpp / Ollama: GGUF vocabulary

v5.130 files carry no vocabulary, so llama.cpp and Ollama need token ids.
The pretraining tokenizer (`examples/pilot_prepare_data.py`: Hugging Face
BPE with a `ByteLevel` pre-tokenizer, no prefix space) is GPT-2's
scheme, which llama.cpp implements as its `gpt2` vocabulary with the
`gpt-2` pre-tokenizer (same split regex, byte map and merge ranks).

- `src/export/llamacpp.py`:
  - `gpt2_tokenizer_metadata(tokenizer, vocab_size)` accepts a
    `tokenizers.Tokenizer`, a `tokenizer.json` path or its parsed JSON,
    and writes `tokenizer.ggml.{model, pre, tokens, token_type, merges}`.
    Special tokens are CONTROL and `[UNK]` is UNKNOWN. Embedding rows past
    the tokenizer become unused `[PAD{id}]` entries. `<|endoftext|>` is
    EOS and BOS (GPT-2 convention), and no BOS/EOS is added.
  - It refuses any tokenizer that llama.cpp would split or merge
    differently: a normalizer, another pre-tokenizer, a prefix space,
    byte fallback, ignore_merges, a template post-processor, or more ids
    than embedding rows.
  - `export_llamacpp_gguf(..., tokenizer=...)` and
    `deepseek2_metadata(..., tokenizer=...)` take it. Without it the
    file is id-only as before.
  - HeliosBPE (space-only splitting) has no llama.cpp pre-tokenizer and
    stays id-only.
- `gguf._pack_value` joins array items once instead of growing a bytes
  object per item (a 50k-token vocabulary was quadratic).
- Checked with llama.cpp f5027fb (`llama-tokenize --no-escape`) on a
  6k-token tokenizer trained on repo text plus the zh-TW seed: 320
  samples (zh-TW, Japanese, Korean, Arabic, code, emoji, full-width
  spaces, runs of spaces/tabs/newlines, `<|endoftext|>`) give identical
  ids to `tokenizers`. With a text prompt, `llama-simple` greedy decoding
  of an f32 export reproduces the model's own greedy continuation for
  zh-TW, code and English prompts.
- `tests/test_llamacpp_tokenizer.py` (T133) re-encodes text from the
  GGUF arrays alone (tokens + merge ranks) and requires the tokenizer's
  ids. It also checks padding, token types, special ids and merge
  format, and that each unsupported tokenizer shape is refused.
## v5.134 (2026-10-24) - Rename the code to evastar, old names kept as aliases

- Package `helioslm_v5/` moved to `evastar/` (git mv, history kept); every
  import, `python -m` command, CI path, flake8 path and live doc now says
  `evastar`. `helioslm_v5/__init__.py` is a small alias package: `import
  helioslm_v5.x.y` returns the same module object as `evastar.x.y`, so
  old scripts, notebooks and pickles that name the old modules still load.
- `HeliosLMv5` -> `EvastarV5`, `HeliosLMv5Config` -> `EvastarV5Config`; the
  old names stay as aliases in `src/model_v5.py` and `configs/config_v5.py`.
- `EVASTAR_CKPT_DIR`, `EVASTAR_HF_SYNC` and `EVASTAR_NOTEBOOK_OUT` are read
  first; the `HELIOS_*` names still work as fallbacks.
- Not renamed: `HeliosBPE` (stored in tokenizer files), the GGUF arch string,
  GitHub / Hugging Face URLs, digest-pinned JSON artifacts and preregistration
  files, older changelog entries.
- `tests/test_legacy_alias.py` locks the alias package and class aliases.
- `benchmarks/std_bench_reference_2026-10-15.json` regenerated with
  `examples/std_bench_run.py --reference`: only its input paths (and the
  `swe_bench.py` hash, whose text now names `evastar`) changed; every gate
  result is identical.

## v5.133 (2026-10-24) - Rename HeliosLM to Evastar (display name)

- The project's public name is now **Evastar** (Chinese name 恆星, "eternal
  star"), replacing HeliosLM / 羲和. This release changes display text only:
  README title and intro, CONTRIBUTING, the live roadmap/benchmark/plan
  docs, the product names (Evastar Code / Cloud / Enterprise), the web UI
  title, the test-suite banner, and `model_name` (`Evastar-v5.133`, which
  also becomes the default GGUF `general.name`).
- Unchanged on purpose, so existing imports, checkpoints and links keep
  working: the `helioslm_v5` package, `HeliosLMv5` / `HeliosLMv5Config`
  and other identifiers, `HELIOS_*` env vars, the custom GGUF arch string,
  the GitHub and Hugging Face URLs, dated historical docs and older
  changelog entries.
- `tests/case_harness_repair.py::test_version_never_ahead_of_changelog`
  accepts both the `Evastar-v` and `HeliosLM-v` prefixes.
- `tests/test_term_bench.py`: drop the unused `real` local left by v5.132
  (flake8 F841 failed the lint gate).

## v5.132 (2026-10-24) - Windows test_sandbox_limits repair, CI LF guard, version-drift lock

- `tests/test_term_bench.py::test_sandbox_limits`: the pwd/$HOME
  assertion compared Windows-form paths against Git Bash's POSIX-form
  output (the MSYS runtime rewrites even the HOME passed into the
  sandbox, and when TMPDIR is set tempfile itself returns an MSYS /tmp
  path that Path.resolve() mangles into a drive-letter path), so the
  test failed on every Windows host while CI stayed green. It now
  asserts semantics instead of spelling: pwd == $HOME, and a marker file
  written by the shell must be visible to Python at `root`. POSIX
  behaviour unchanged. Locked by a new case test.
- `.github/workflows/ci.yml`: new "LF guard" step in the syntax-gate job
  fails the build when any tracked text file carries CR bytes. The
  v5.110 `.gitattributes` policy governs future checkouts; this guards
  the index itself against CRLF blobs committed without the policy.
- `tests/case_harness_repair.py` (3 tests, registered in test_v5.py):
  `test_sandbox_pwd_home_posix_form` (sandbox pwd == $HOME, /c/... form
  on Windows), `test_ci_lf_guard` (workflow still carries the guard),
  `test_version_never_ahead_of_changelog` (`model_name` must not claim a
  version newer than the changelog head; lag is tolerated because
  upstream entries do not update `model_name` — it is calibrated daily).

## v5.131 (2026-10-23) - Pin the four pending teacher licences

- `eval/teacher_license_audit.py`: the OS4 rows read on 2026-10-22
  through a web reader (tencent/Hy3, XiaomiMiMo/MiMo-V2.5-Pro,
  deepseek-ai/DeepSeek-V4-Flash, zai-org/GLM-5.2) were PENDING because
  huggingface.co was not reachable from the build container. A live audit
  of the Hub on 2026-10-23 fetched each LICENSE text, which was compared
  with the recorded reading before its hash was pinned:
  - Hy3: a Tencent header naming Hy3 and its copyright, then the
    Apache-2.0 text word for word (not the Hunyuan Community License);
    the repository has no NOTICE file.
  - DeepSeek-V4-Flash: the same MIT text as V4.1-Flash (same hash).
  - GLM-5.2: MIT, Copyright (c) 2026 Zhipu AI.
  - MiMo-V2.5-Pro: no LICENSE file in the repository; the card says MIT,
    so it is recorded like MiMo-V2.6-Pro-MOPD (hash `None`).
  All four are now usable teachers; `PENDING_TEACHERS` is empty (the
  PENDING mechanism stays for future rows).
- `benchmarks/teacher_license_audit_2026-10-23.json`: the live audit of
  the four rows (card licence, revision, LICENSE sha256), registered in
  `verification_tiers.json` as measured. The 2026-10-20 artifact is left
  as recorded then.
- Tests: T120 checks the pins against the new artifact and the PENDING
  path with a temporary row; the D1 licence gate test now expects
  V4-Flash to pass and still refuses a PENDING row.
## v5.130 (2026-10-23) - llama.cpp-runnable GGUF: deepseek2 mapping

The v5.122 GGUF files declare a custom `helioslm` architecture, which
llama.cpp, Ollama and LM Studio cannot run. HeliosLM's default stack (MLA
with q/kv LoRA, sigmoid-routed MoE with shared experts and a selection-only
bias) is the DeepSeek-V3 shape, so a compatible model can be written as
llama.cpp's existing `deepseek2` architecture without new runtime code.

- `src/export/llamacpp.py`:
  - `llamacpp_incompatibilities(config)` lists every enabled feature the
    `deepseek2` graph cannot express: KDA / hybrid attention, NoPE and
    NoPE temperature, RoPE scaling, partial or shared global RoPE,
    cross-layer KV sharing, output gates, sparse top-k attention, logit
    soft caps, QK norm, sliding windows, learnable sinks, no `q_lora_rank`,
    LatentMoE, non-SwiGLU or clamped/shifted SwiGLU, no shared expert,
    attention residuals, hyper-connections, sandwich norm, LB8
    `per_layer_embed_dim`, LB9 `gated_conv_layers`, and multimodal.
  - `to_deepseek2_tensors(model, config)` renames and reshapes the
    weights. `kv_a_proj` and `k_rope_proj` are joined into
    `attn_kv_a_mqa`. `kv_b` is split into `attn_k_b` (transposed) and
    `attn_v_b`. RoPE rows are reordered from NeoX halves to adjacent
    pairs. `zero_centered_norm` gains are folded to `1 + w`. Experts are
    stacked into `ffn_*_exps`, and shared experts are joined along the FF
    width. Any parameter without a counterpart raises, except MTP heads,
    which are dropped.
  - `export_llamacpp_gguf(model, path, config, dtype=...)` writes it with
    the typed `deepseek2.*` metadata llama.cpp checks: MLA as MQA,
    sigmoid gating, `expert_weights_norm` false, scale 1.
  - `attn_k_b` / `attn_v_b` stay F32 in every dtype, because llama.cpp's
    CPU weight repacking (f5027fb) aborts on F16 `attn_k_b` and gives
    wrong logits with F16 `attn_v_b`.
- `gguf.write_gguf` is split out of `export_gguf` so both writers share
  the tensor encoding.
- Tokenizer: the file uses `tokenizer.ggml.model = "none"` and runs on
  token ids. HeliosBPE pre-tokenizes on spaces only, which no llama.cpp
  pre-tokenizer matches, so a text-in Ollama model is a follow-up.
- Checked against llama.cpp f5027fb (CPU, with and without repacking) on
  the lite preset and a DeepSeek-shaped MLA (kv_lora 512, rope 64): f32 and
  f16 logits match HeliosLM (cosine 1.0, same top-1). Q8_0 and Q4_K match
  llama.cpp run on our own dequantized weights (cosine 0.999+); against
  HeliosLM full precision, Q8_0 gives cosine 0.999 and Q4_K 0.95-0.96 on
  random-init weights.
- `tests/test_llamacpp_export.py` (T131) recomputes logits from the GGUF
  tensors with a torch port of llama.cpp's `deepseek2` graph (dense
  layers, 1 or 2 shared experts, top-4, zero-centered norms) and requires
  them to match HeliosLM. It also checks the RoPE reorder, metadata value
  types, tensor shapes, F32 tensors, each incompatible flag, and the
  unmapped-parameter refusal.
## v5.129 (2026-10-23) - Route B: base-gap eval against the Taiwanese reference models

The owner approved about US$20 to measure the untouched route B base
before any training is paid for: score `google/gemma-4-E4B` and four
Taiwanese reference text models (Breexe-8x7B, Breeze 2 8B / 3B, Breeze-7B)
on TMMLU+, TW-JusticeBench, C-Eval and CMMLU with one scorer, and report
the gap. Runbook: `docs/BASE_GAP_EVAL.md`. It runs as step 7b of the
distillation pod script (4xH200, `--gpus 0,1,2,3`, about an hour), or
on its own on one H200 (about 3-4 hours).

- `eval/tw_bench.hf_score_fn`: log-likelihood scorer for a Hugging Face
  causal LM. When every answer letter is one token after the unchanged
  context, the four scores come from one forward pass
  (`_single_token_continuations`); otherwise one pass each.
- `examples/tw_bench_run.py --hf MODEL [--hf-revision]`: score a Hugging
  Face model instead of a pilot checkpoint (`load_hf`, bf16, records the
  resolved revision).
- `examples/base_gap_eval.py`:
  - fetches the four sets to `data/tw_bench/`;
  - scores each model once over all sets, then frees it (and with
    `--cleanup`, its Hub cache);
  - writes `results/base_gap_<time>.json`, re-written after every model,
    with per-task accuracy and base-minus-reference `paired_bootstrap` gaps;
  - a failed model or set is recorded and the run goes on;
  - `--gpus 0,1,2,3` runs one worker per GPU (`assign`: largest model
    first, so Breexe gets a GPU of its own) and merges their results;
  - `--stop-pod` stops the pod at the end.
- T132 `test_base_gap.py`.
## v5.128 (2026-10-23) - Nemotron 3 Ultra licence read: allowed as a teacher

- `eval/teacher_license_audit.py`: the NVIDIA Nemotron 3 Ultra row was
  `unclear` because the OpenMDW-1.1 text could not be read. Its canonical
  text (`1.1/LICENSE.OpenMDW-1.1` in the OpenMDW repository, which the
  model card links) is now read and its sha256 recorded as
  `license_text_sha256`. Verdict `allowed`: the grant is "without
  restriction", the agreement "does not impose any restrictions or
  obligations with respect to any use, modification, or sharing of any
  outputs", distribution of the Model Materials keeps the agreement and
  notices, and a patent or copyright suit over them ends the grant. The
  Hub repository still has no LICENSE file, so the live audit keeps
  matching on `None`; the committed 2026-10-20 audit artifact is left as
  recorded then. No row is `unclear` any more.
## v5.127 (2026-10-23) - Route B: continued-pretraining plan for an open base

The owner chose route B on 2026-10-23: a strong Traditional Chinese
model with the least training, by continuing the
pretraining of an open Apache-2.0 base on Taiwanese data instead of
training a 4B from scratch. This PR is the CPU-side preparation; nothing
is spent. Plan and reasoning:
`docs/CPT_PLAN_B.md`.

- Base: `google/gemma-4-E4B` (Apache-2.0, 4.5B effective, llama.cpp
  `gemma4`), with `gemma-4-E2B` as the recipe pilot and Ministral 3 3B
  as the fallback. A plan may only name a base from `cpt_plan.BASES`.
- `src/training/cpt_plan.py`: the candidate bases, the run-plan schema
  and a 6ND / 2ND cost model at a stated MFU and GPU price.
  `examples/cpt_plan.py` prints the table.
- `data/cpt/b1_gemma4_e4b.json` (40B-token WSD continued pretraining,
  SFT, MOPD / RL, eval): about 1,360 H100-hours, US$3.8k, or US$7.5k
  with 100% contingency. `data/cpt/b0_gemma4_e2b_pilot.json`: about
  US$200.
- `data/mixtures/b1_gemma4_e4b_cpt_v1.json`: about 59% Taiwanese
  Traditional Chinese from commercially licensed sources, plus general
  replay; D1 traces in the decay phase.
- `docs/prereg/b1.0.json`:
  - B1 is gated against four Taiwanese reference models (Breexe-8x7B,
    Breeze 2 8B / 3B, Breeze-7B) on TMMLU+, TW-JusticeBench, C-Eval and
    CMMLU.
  - It must score above its own base on the two Taiwanese tasks.
  - It may lose at most 2 points to the base on C-Eval / CMMLU.
- uint32 token shards for vocabularies over 65,536:
  `pretrain.token_dtype`, `write_shards(dtype=...)`,
  `TokenShard(path, dtype=...)`, `build_midtrain.py --dtype` (auto),
  recorded in `meta.json`.
- T130 `test_cpt_plan.py`.

## v5.126 (2026-10-23) - LB9: gated short-convolution layers (LFM2)

LB9 of the 2026-10-23 leaderboard review. In LFM2 and LFM2.5 (Liquid AI),
most layers of the small models (10 of 16) mix tokens with a double-gated
causal depthwise short convolution instead of attention, and a few
attention layers stay for retrieval. This costs little on CPUs and
phones, and the cache has a fixed size.

- `src/attention/gated_conv.py` `GatedShortConv`:
  - `out_proj(C * conv(B * x))` with kernel `gated_conv_kernel`
    (default 3).
  - The cache holds the last k - 1 gated inputs as a `StateTensor`, so
    `past_seq_len`, MTP rollback and engine batching treat it like the
    delta-rule state.
  - Taps never cross a position restart, so packed documents stay
    separate.
  - Padding writes zeros.
- `HeliosLMv5Config.gated_conv_layers` (default None, off;
  bit-identical) chooses which layers use it. At least one MLA layer
  must remain. `_is_full_attention_layer` is False for these layers.
- `pilot_config("lfm_conv")` / `pilot_100m.py --arch lfm_conv` gives
  MLA on every third layer and the last, and conv layers elsewhere. The
  option matrix (T110) gains the `gated_conv` feature.
- `tests/test_gated_conv.py` (T129) checks:
  - a match against an `F.conv1d` reference;
  - cached decode equals the full forward;
  - packed and padded inputs;
  - validation.
## v5.125 (2026-10-23) - LB8: per-layer embeddings

LB8 of the 2026-10-23 leaderboard review. Gemma 3n and Gemma 4 E2B give
every layer its own small per-token embedding. The large table is a
lookup, so it can stay off the accelerator, and Gemma counts it outside
the "effective" parameters (E2B is 5.1B parameters in total, 2.3B
effective).

- `HeliosLMv5Config.per_layer_embed_dim` (default 0, off; no modules,
  bit-identical) and `model_v5.PerLayerEmbedding`:
  - A [vocab, layers * dim] table is mixed with a normalised projection
    of the input embedding.
  - After layer i, the model adds `post_norm_i(up_i(gelu(gate_i(h)) *
    x_i))`.
  - `up_i` starts at zero, so a fresh PLE model computes exactly the
    model without it, which makes it safe to add to a trained
    checkpoint.
  - Cached decode works, because the inputs are per-token.
- OPTION_RULES `per_layer_embeddings_exclude_hyper_connections`. The
  option matrix (T110) gains the `ple` feature.
- `count_params` puts the per-layer table under "embedding".
  `pilot_config(ple_dim=...)` and `pilot_100m.py --ple-dim` set up the
  A/B pilot.
- `tests/test_ple.py` (T128).
## v5.124 (2026-10-23) - LB7: checkpoint merging and top-k-union on-policy distillation

This is LB7 of the 2026-10-23 leaderboard review. K2 Horizon averages
checkpoints and merges specialist models after training. MiniCPM5 trains
16 RL experts and folds them into one student by on-policy distillation
with a reverse KL over the union of the student's and the teacher's top-k
tokens.

- `src/training/merge.py`: `merge_states` offers three methods:
  - `linear`: model soups and checkpoint averaging.
  - `task_arithmetic`.
  - `ties`: TIES-Merging, which trims each task vector, elects a sign
    per entry and averages the entries that agree with it.

  Integer buffers are copied rather than averaged. `examples/
  merge_checkpoints.py` writes a checkpoint that `pretrain(init_from=...)`
  loads, and copies `run.json` next to it.
- `mopd.topk_union_reverse_kl` and `MOPDTrainer(full_vocab=True,
  topk_union=k)`: the full-vocabulary reverse KL is restricted to the
  top-k union, with both distributions renormalised over it. With k
  equal to the vocabulary size it is the exact KL.
- New test file `tests/test_merge.py` (T127).
## v5.123 (2026-10-23) - Deployment series by GPU memory and cloud replica size

Docs only. The README *Product roadmap* gains a *Deployment series*
section that splits the product line into five local series keyed by GPU
memory (L-Edge CPU, L8, L16, L24, L48+) and four cloud series keyed by
GPUs per replica (C1-Lite, C1, C8, CX). Every series is a quantization
and context-length cut of one of the six planned generations, so the
split adds no training runs. Sizes and speeds are estimates; each series
must pass its own pre-registered evaluation on the quantized file it
ships.

## v5.122 (2026-10-23) - GGUF export: ggml Q8_0 and Q4_K block quantization

Step one of making the local deployment series loadable by llama.cpp-family
runtimes: the GGUF writer only wrote F32/F16.

- `src/export/ggml_quants.py` (numpy only): Q8_0 (32-value blocks, f16
  scale + int8) and Q4_K (256-value super-blocks, f16 d/dmin, twelve bytes
  of packed 6-bit sub-block scales and mins, 4-bit values) encoders and
  decoders in ggml's byte layout. The Q4_K encoder takes each sub-block's
  scale and min from its own range; llama.cpp's quantizer searches for a
  lower-error scale, so its files decode slightly closer, in the same
  format.
- `export_gguf(dtype="q8_0" | "q4_k")`: every tensor with >= 2 dims whose
  innermost dim fits the block is quantized (q4_k falls back to Q8_0 for
  dims that are a multiple of 32 only); 1-D tensors and MoE router
  weights stay F32, as llama.cpp keeps norms and `ffn_gate_inp`.
  `general.file_type` is MOSTLY_Q8_0 (7) or MOSTLY_Q4_K_S (14).
- `read_gguf`: sizes Q8_0/Q4_K payloads and `get_tensor` dequantizes them
  to float32.
- `tests/test_gguf_quant.py`: exact Q8_0 bytes on a representable block;
  Q8_0 error bound; all 4,096 scale/min pairs through the 12-byte packing;
  the Q4_K decoder equals a scalar port of ggml's `dequantize_row_q4_K` on
  random blocks; Q4_K error bound; lite-model export (types per tensor,
  determinism, sizes) and Q8_0 logits cosine > 0.99.

Lite model (8.5M, random init), file size and logits cosine vs F32:
F32 36.1 MB, F16 18.0 MB (1.0), Q8_0 9.6 MB (0.994-0.9999 over four
seeds), Q4_K 5.2 MB (0.95-0.96). Random-init weights say little about a
trained model; measure perplexity on the first trained checkpoint.

Not done: the file still declares `general.architecture = helioslm`, so
llama.cpp will not load it. Mapping to an existing llama.cpp architecture
is the next change. Not checked against llama.cpp or the `gguf` package
(neither is installed).

## v5.121 (2026-10-23) - LB5: mid-training data for the decay phase

LB5 of the 2026-10-23 leaderboard review. K2 Horizon puts about 17%
reasoning traces into pretraining. MiniCPM5 switches to curated,
reasoning-heavy data for its decay phase. LB2's WSD schedule already
swaps the training shard at the first decay step. This release builds
that shard.

- `src/training/mid_train.py` (no torch):
  - `render_trace` turns a D1 record into one plain-text document in
    the student's chat format, with its reasoning and the LB6 `/think`
    switch. Every token is trained, unlike SFT.
  - `mix_docs` interleaves the sources' documents to their token
    budgets by smooth weighted round robin, with a seeded shuffle per
    epoch. A source that would need more than `max_epochs` passes is
    reported as short instead of being repeated further.
- Mixture manifests gain `format` (`text` or `trace`) and `think_ratio`.
  `lb3_0p5b_v1.json` marks `distill-d1` as a trace source.
- `examples/build_midtrain.py` builds `train.bin` and `meta.json` from one
  manifest phase and local copies of its sources:
  - text sources go through the LB3 filters;
  - unverified licences are refused unless `--allow-unverified` is set;
  - the output feeds `pilot_100m.py --schedule wsd --decay-data`.
- `tests/test_midtrain.py` (T126).
## v5.120 (2026-10-23) - LB4: cross-tokenizer logit KD for pretraining

LB4 of the 2026-10-23 leaderboard review. Gemma and MiniCPM5 pretrain
their small models on a large teacher's logits instead of one-hot tokens.
HeliosLM keeps its Big5-seeded BPE, so the teacher's distribution is over
another vocabulary. `api_distill.py` (v5.82) moves it onto a
character-level student only. This release does it for the BPE student,
as offline targets built on CPU.

- `src/training/logit_kd.py` (no torch):
  - `pieces_from_offsets`, `teacher_prefix_ends` and
    `student_prefix_ends` align the teacher's and the student's
    predictions where both condition on the same text (a shared
    character boundary).
  - `project_topk` maps each teacher candidate to its first student
    token, sums, renormalises and keeps the top k.
  - `doc_targets` builds one document's targets.
  - `KDTargetWriter` writes one row of targets per stream position
    (`<name>.kd_idx.npy` uint16, `<name>.kd_p.npy` float16).
  - `topk_from_logprobs` runs on the teacher side.
- `pretrain.KDShard` reads the targets for the same windows as
  `TokenShard`. `pretrain.sparse_kd_loss` computes CE to the teacher's
  top-k. `pretrain(kd_alpha=...)` trains on
  `(1 - kd_alpha) * CE + kd_alpha * KD`; positions without a target get
  CE only, and `kd_loss` is logged.
- `examples/teacher_topk.py` (GPU pod, needs `transformers`, open-weight
  teachers only) writes per-document teacher top-k JSONL.
  `examples/build_kd_targets.py` turns it into a student shard plus
  targets. `pilot_100m.py` gains `--kd-train` / `--kd-alpha` and checks
  the tokenizer hash.
- `tests/test_logit_kd.py` (T125):
  - alignment, byte-split characters, projection and the writer's row
    placement;
  - the script end to end on a trained BPE: with a teacher that shares
    the student's tokenization, every position aligns and the top
    candidate is the true next token;
  - KD loss equals CE for one-hot targets;
  - `kd_alpha=0` matches plain CE, and `kd_alpha=1` moves the student
    toward the teacher.

Offline targets cost k * 4 bytes per token, which suits the pilot and the
#41 60B-token gate. At 1T tokens the teacher should run online instead.
## v5.119 (2026-10-23) - E5: v1.0 / v2.0 pre-registration, split gate vs Qwen3.5-0.8B and Breeze 2 3B

- No Taiwanese model under 2B exists, so the gate is split by size:
  - `docs/prereg/v1.0.json` (#40, 0.5B): gated against Qwen3.5-0.8B on TMMLU+
    (5-shot) and TW-JusticeBench (0-shot); Breeze 2 3B is reported as the
    Taiwanese reference line, C-Eval / CMMLU as controls;
  - `docs/prereg/v2.0.json` (#41, 3B, draft): gated against Breeze 2 3B
    on every task the repo can score (TMMLU+, TW-JusticeBench, C-Eval, CMMLU). The Breeze 2 paper
    numbers (TMMLU+ 42.7, MMLU 59.9, MT-Bench-tw 4.26, BFCL 85) are noted for
    orientation; MMLU, MT-Bench-tw and function calling join the gates when
    a scorer exists.
  - "pass" = the lower end of the 95% paired-bootstrap interval of
    (ours - baseline) is above 0, ours averaged over three seeds, every
    model scored by the same E3 scorer. Revisions are PENDING until pinned
    on the pod; the plan is re-locked and committed before training.
- `eval/prereg.py`:
  - relative gates `{"task", "metric", "vs", "margin"}`;
  - `paired_bootstrap(ours_per_seed, theirs)`: per-question resampling,
    chunked so TMMLU+ (22.7k questions, 10k resamples) runs in seconds;
  - `pending(plan)`; `check_gates` refuses a plan with PENDING revisions.
- `tests/test_prereg.py`: relative-gate validation and verdicts (a
  point-estimate lead with a CI touching 0 fails), PENDING handling,
  bootstrap oracles, and both committed plans.

## v5.118 (2026-10-23) - LB6: hybrid-thinking mode switch for distillation SFT

The hybrid-thinking half of LB6 (2026-10-23 leaderboard review).
MiniCPM5-1B trains on deep-thinking and hybrid-thinking SFT data so one
model answers with or without reasoning. D3's `keep_thinking="mix"`
already trains both modes, but the prompt did not say which one, so the
mode was left to chance at inference.

- `distill_sft.format_example(..., mode_switch=True)` / `build(...,
  mode_switch=True)`: the last user turn ends in ` /think` when the
  target carries reasoning and ` /no_think` when its think block is
  empty (Qwen3's soft-switch convention). Off by default; prompts are
  unchanged without it.
- `examples/distill_sft.py prepare --mode-switch` (also a preset key);
  recorded in the shard `meta.json`.
- `tests/test_distill_sft.py::test_mode_switch`: tags match the target
  in all / none / mix, multi-turn tags the last user turn only, default
  off.
## v5.117 (2026-10-23) - LB6: RL length schedule and DAPO overlong handling

From the 2026-10-23 leaderboard review (LB1–LB9): MiniCPM5-1B's RL uses a
two-stage length schedule and cut the share of responses hitting the
max-token limit by 29 points. GRPO had one fixed `max_new_tokens` and
no handling of truncated rollouts. Every default reproduces the previous
update bit for bit.

- `GRPOConfig.length_stages`: `[(from_step, max_new_tokens), ...]`; the
  trainer's update counter (`GRPOTrainer.rl_step`) picks the stage and
  `train_step` records the limit on each sample. `two_stage_lengths`
  builds a short-then-long schedule.
- `GRPOConfig.overlong_buffer`: DAPO soft overlong punishment
  (`overlong_penalty`, arXiv 2503.14476 eq. 13) added to the rewards of
  samples that carry a limit.
- `GRPOConfig.overlong_filter`: DAPO overlong filtering; truncated
  samples (limit reached without EOS) leave the loss and its
  normalization.
- The update stats add `mean_response_tokens` and `truncated_frac`.
- The hybrid-thinking half of LB6 (an explicit think / no-think switch in
  the SFT format) waits for D3 (#90), whose `keep_thinking="mix"` already
  trains both modes.
- T124 `tests/test_grpo_length.py` (6 tests).

## v5.116 (2026-10-23) - LB3: pretraining data quality filters and mixture manifests

From the 2026-10-23 leaderboard review (LB1–LB9): the 2026 small-model
leaders win on data (MiniCPM5 on the classifier-filtered Ultra-FineWeb,
K2 Horizon on ~20T curated tokens), while `pilot_prepare_data.py` only
streamed and decontaminated. CPU-only, no new dependency (numpy).

- `src/training/data_quality.py`:
  - `heuristic_check`: Gopher / C4 style rules (length in words + CJK
    characters, duplicate lines, ellipsis lines, symbol ratio, non-text
    share); returns every failed rule.
  - `zh_profile` / `zh_variant`: Traditional vs Simplified without opencc.
    Big5-but-not-GB2312 characters are Traditional-only, GB2312-but-not-
    Big5 Simplified-only, shared characters count for neither; labels
    tw / cn / mixed / none.
  - `HashedNgramClassifier`: the fastText-style quality classifier of
    FineWeb-Edu / Ultra-FineWeb as logistic regression over crc32-hashed
    CJK character 1-2-grams and word 1-2-grams (scores identical across
    machines); save / load as `.npz` + `.json`.
  - `filter_docs`: the three filters in order, with per-reason drop counts.
- `src/training/data_mixture.py`: JSON mixture manifests with per-source
  licence (allow list, or `review` + note), `license_verified`, phase
  (`main` / `decay`, matching the LB2 WSD decay-phase data switch),
  weight (sums to 1 per phase), zh variants and quality threshold;
  `token_budget`, `usable_sources` (verified licences only),
  `mixture_sha256`.
- `data/mixtures/lb3_0p5b_v1.json`: draft #40 corpus (FineWeb-2 cmn
  filtered to tw/mixed, FineWeb-Edu, Ultra-FineWeb, FineMath, The Stack v2,
  zh Wikipedia; decay phase: D1 teacher answers, top-scored FineWeb-Edu,
  FineMath 4+). No licence is verified yet (huggingface.co is blocked in
  the cloud container), so `usable_sources` is empty.
- `examples/data_quality.py`: `train` / `score` / `profile` / `budget`.
- `examples/pilot_prepare_data.py`: `--heuristics`, `--zh-variants`,
  `--quality-model`, `--quality-threshold`; drop counts in
  `meta.json["quality_filter"]`.
- T123 `tests/test_data_quality.py` (7 tests).

## v5.115 (2026-10-23) - LB2: warmup-stable-decay schedule and decay-phase data switch

From the 2026-10-23 leaderboard review (LB1–LB9): MiniCPM5 and other
2026 small-model leaders pretrain with a stable -> decay schedule and
anneal on better data in the decay phase. `pretrain.py` only had cosine.

- `src/training/pretrain.py`: `lr_at(..., schedule="wsd", decay_frac,
  decay_shape)` holds the peak LR after warmup and decays over the last
  `decay_frac` of the run to `min_ratio`; `decay_shape` is `sqrt`
  (1 - sqrt(t), the best WSD cooldown in Hagele et al. 2024, default),
  `linear` or `cosine`. `cosine` stays the default schedule, so existing
  runs are unchanged. `wsd_decay_start` names the first decay step.
- `pretrain(..., decay_train=)`: a second shard replaces the training
  data from the first decay step on (the hook LB5 mid-training uses).
  Batches remain a function of the step, so resume stays exact.
- `pretrain(..., schedule_total=)`: the run length the LR plan is laid out
  for; stop at `steps` < `schedule_total` and resume later on one plan.
- Log records carry `phase` (`main` / `decay`).
- `examples/pilot_100m.py`: `--schedule`, `--decay-frac`, `--decay-shape`,
  `--schedule-total`, `--decay-data` (tokenizer hash must match `--data`).
- T122 (`tests/test_pretrain_pilot.py`): `test_wsd_schedule` (flat until
  decay, every shape ends at min_lr and is monotone, the stable phase does
  not depend on the total, bad arguments refused) and
  `test_wsd_decay_data_switch` (3 of a planned 6 steps + resume == 6
  straight, bitwise; phases logged; the decay steps read the second
  shard; misuse refused).
## v5.114 (2026-10-23) - D4: agent-trajectory distillation through hsh

- `src/training/distill_agent.py`: the teacher runs as an hsh agent
  (`minimal` preset: bash, str_replace_editor; thinking on,
  `keep_thinking="turn"`) on generated tasks with checkable outcomes, in
  Traditional Chinese: sum a CSV column, fix a bug so a test passes (test
  file must stay unchanged), rewrite Mainland terms to Taiwanese ones,
  find the file with a code word, filter and sort JSON. Only verified
  trajectories are kept. Each model step becomes one SFT record in the
  student's text protocol: `render_transcript` of the request rebuilt from
  the session log, and the `@@tool@@` block or final reply as the target.
  A TextModelAdapter fed those targets replays every task to a pass.
- `hsh/llm.py`: `assistant_text()` factored out of `render_transcript`;
  tool arguments are rendered with sorted keys, so a transcript reads the
  same whether the call came from an API model (teacher) or a text model
  (student). The replay test failed on the key order before this.
- `hsh/builtin.py`: the bash environment sets PYTHONDONTWRITEBYTECODE, so
  an agent that edits a module and reruns it within the same second at the
  same size no longer imports the stale .pyc (pinned by a test that fails
  without it); task checks also use a fresh bytecode cache.
- `distill_sft.format_example` passes `prompt_text` / `target_text`
  records through. `examples/distill_agent.py tasks | run | to-sft`.
## v5.113 (2026-10-22) - D3: student SFT on teacher answers (distillation)

- `src/training/distill_sft.py`: formats filtered teacher records as the
  repo's `##user##` / `##assistant##` transcript with a `<think>` block
  (`keep_thinking` all / none / mix; mix keeps a fixed share chosen by a
  hash of the record id), encodes prompt and target apart so the loss mask
  boundary is exact, packs whole examples into seq + 1 windows (too-long
  examples dropped and counted, never cut), splits train / val by prompt,
  and writes uint16 token + uint8 mask shards read by `SFTShard`.
- `pretrain()`: a shard yielding (x, y, mask) trains and evaluates on the
  masked tokens only; `init_from` starts a new run from a checkpoint's
  weights (ignored on resume). Unmasked shards take the old code path.
- Presets `pilot_100m` (seq 2048, lr 1e-4) and `v1_0p5b` (seq 4096, lr
  5e-5), both 2 epochs, mix 0.7.
- `examples/distill_sft.py prepare | train` (train reads the base run's
  run.json and ckpt.pt from pilot_100m.py).
## v5.112 (2026-10-22) - D2: filtering teacher answers for distillation

- `src/training/distill_filter.py`: drops D1 records, counting each reason:
  not finished with "stop" (truncated), empty or leaked think tag, over the
  reasoning / answer token caps (4096 each by default, for small students),
  simplified Chinese above 2% of Han characters in the answer or 5% in the
  reasoning (fixed simplified-only list, no opencc; characters valid in
  Taiwan such as 台 and 着 excluded), n-gram overlap with evaluation items
  (`eval/decontam.EvalIndex`), unparsable ```python blocks, math samples
  outside the majority final answer (self-consistency), and near-duplicate
  prompts (8-gram containment >= 0.8; samples of one prompt are kept).
- Checked against the repo's own Traditional Chinese docs: 9 hits in 10k
  Han characters, all real simplified leaks (断, 静, ...).
- `examples/distill_filter.py` writes the kept records and a report.

## v5.111 (2026-10-22) - D1: DeepSeek teacher data generation for distillation

- `src/training/distill_gen.py`: runs a prompt file through an
  OpenAI-compatible teacher (default: vLLM serving DeepSeek-V4.1-Flash on a
  pod, no key) into JSONL records with reasoning, content, finish_reason,
  usage and sampling settings. Teachers pass `teacher_license_audit.usable`
  or are refused (V4-Flash stays refused while its hash is PENDING).
  Resumable (done ids skipped, failures to `.errors.jsonl`), transient HTTP
  errors retried with backoff, and cost / output-token / wall-clock limits
  stop new requests while in-flight ones are still written.
- OS1 `token_stats` (totals, p50/p95, reasoning share, truncation rate,
  per domain; reasoning tokens estimated by character share when the server
  reports none) and OS2 `keep_thinking` for earlier assistant turns.
- Prompts written by the teacher from `data/distill/seeds_zhtw.json`
  (`meta_prompts` / `extract_prompts`), so no non-commercial dataset text.
- `estimate` for per-token (API) and per-hour (pod) pricing.
- `hsh/llm.py` OpenAICompatAdapter: `api_key_env=None` sends no key; reads
  vLLM's `reasoning` field, `finish_reason`, `model` and cache-hit tokens.
- `examples/distill_generate.py` (seed / generate / extract / stats /
  estimate) and `docs/DISTILL_DEEPSEEK.md` (plan, cost, RunPod runbook).
## v5.110 (2026-10-23) - Windows checkout repairs: LF policy, sandbox python3 PATH, timeout process-tree kill, base64 patch transport

Version calibration note: `configs/config_v5.py` `model_name` had been
stuck at "HeliosLM-v5.49" while the changelog advanced to v5.109 (a
60-minor-version drift; upstream entries do not update `model_name`).
This release calibrates `model_name` to the changelog head + 1.

A fresh Windows clone of this repo failed four harness behaviours that
POSIX CI never saw; each fix is locked by a new test in
`tests/case_harness_repair.py` (registered in `tests/test_v5.py`):

- `.gitattributes` (new, repo root): `* text=auto eol=lf` plus a binary
  extension list. Root cause: a Windows checkout serves CRLF bytes, and
  CRLF sha256 != the pinned LF sha256 for the digest-pinned benchmark /
  data artifacts (measured: api_probe_deepseek CRLF 104978f5... vs
  pinned LF 9bd4ae7d...), failing the calibration-board / cost-per-task /
  std-bench digest gates on content that was actually right.
- `eval/term_bench.py::_sandbox_path`: appends the real interpreter
  directories (the `python3` found on the process PATH and the running
  interpreter's dir, converted to /c/... form) to the sandbox PATH on
  Windows. Git Bash /usr/bin has no python3, so python3 commands exited
  127 and shell redirection turned that into silent empty artifacts.
  POSIX behaviour unchanged.
- `eval/term_bench.py::_kill_tree` + Popen/communicate(timeout): a
  sandbox timeout now kills the whole process tree (POSIX killpg on the
  child session; Windows taskkill /F /T). Root cause: swe/07's bug is
  itself an infinite loop; the old timeout killed only bash and orphaned
  a python3 grandchild that burned 81188 s of CPU over ~22.7 h and
  deadlocked a later communicate() via an inherited pipe handle.
- `eval/swe_bench.py::patch_command`: the edit payload travels
  base64-encoded (files opened with `newline=''`). Root cause: swe/13's
  regex (\d+) lost one backslash layer through the Windows command-line
  re-serialization chain (CreateProcess quoting -> Git Bash CRT parse ->
  python3 launcher shim), dying with `JSONDecodeError: Invalid \escape`.
- `tests/test_option_matrix.py`: `read_text(encoding="utf-8")` — the
  platform-default codec (cp950 on a zh-TW Windows host) crashed on the
  UTF-8 sources.
- `tests/test_mhc_sinkhorn.py`: causality assertion `torch.equal` ->
  max|diff| < 1e-5. fp32 reduction order differs between the full
  forward and the cached decode path; measured noise max 5.96e-07 over
  18432 elements (15772 non-zero). The bound sits 5 orders below this
  test's own 1e-4 decode tolerance and 6 orders below the ~0.5 leakage
  of the v5.66 fold bug, so it cannot mask a real causality leak.
  (Floating-point threshold change with quantitative justification,
  per repo policy.)

## v5.109 (2026-10-22) - One-shot GPU batch run (cuda_smoke, OS5, OS7, OS6, TW3)

- `examples/gpu_batch_run.py`: runs every GPU-pending job in order on one
  machine, each with its own time limit, and collects them into
  `<out-dir>/gpu_batch_<stamp>.json` (schema `gpu-batch/1`): git commit,
  GPU and torch, then one row per job (PASS / FAIL / TIMEOUT / SKIP,
  seconds, command, log tail) with the job's own JSON inlined. The file is
  rewritten after every job. Jobs: `cuda_smoke`, OS5
  `mtp_rollout_bench`, OS7 `longctx_arch_probe`, pilot data (only when
  OS6 needs it), OS6 sweep (skipped until #72's `moe.dispatch` is on the
  checkout), TMMLU+ fetch and `tw_bench_run` (skipped until #86 is merged
  and a pilot checkpoint exists). `--plan` prints the plan without torch;
  `--smoke` runs everything at toy size; `--stop-pod` stops the RunPod pod.
- `examples/moe_sweep_100m.py`: the OS6 100M sweep from
  `docs/MOE_CONFIG_TABLE.md`, 8 arms that change one variable each
  (granularity x2 / x4, no shared expert, first 1 / 3 layers dense,
  quantile / quantile_balancing). Granularity and shared arms keep total
  and active parameters equal to base (shared experts scale with the
  expert width). Per arm: val bits/byte, tokens/s, MFU, parameter counts
  and per-layer expert load (`max_vio`). Exits 3 (skip) without #72
  unless `--allow-blocked`.
- `docs/GPU_BATCH_RUNBOOK.md`: how to run it on RunPod or chained after
  another job on the same pod.
- Tests: `test_gpu_batch_run.py` checks the skip logic, timeouts, the
  stale-output guard and the results file against stub scripts (no
  torch); with torch it checks the sweep's equal-parameter arms and runs
  `--smoke` on the CPU.

## v5.108 (2026-10-22) - Plan E3 / TW3: Traditional-Chinese MCQ pack

- `eval/tw_bench.py`: loads TMMLU+ (`<subject>_{dev,val,test}.csv`),
  C-Eval (`<subject>_val.csv`) and CMMLU (`<subject>.csv`) to one record
  shape; TW-JusticeBench takes a `columns` map because its file layout
  could not be read from the sandbox (check it on the pod before trusting
  a score). Answers may be letters, 0-3 or full-width letters; malformed
  records raise. TMLU is no longer on the Hub (TW1).
- Two scoring modes: loglikelihood (the letter with the highest
  log p(" X" | prompt), confidence = softmax over the four letters, the
  lm-eval `acc` rule) and generation (letter extracted from zh-TW / zh-CN
  phrasing; no letter is wrong). zh-TW and lm-eval prompt templates;
  k-shot from the dev split per subject.
- Phase A gates (`self_check`): reference answer 100% in both modes and
  empty answer 0%, run on every loaded set before a model is scored.
- `summarize`: micro accuracy, macro over subjects, and an optional macro
  over categories ({subject: category}).
- Licence rule (TW1): data stays under `data/tw_bench/` (git-ignored);
  results JSON holds ids, letters and scores, never question text.
  `eval_texts` feeds the E2 overlap check.
- `model_score_fn(model, tokenizer)`: HeliosLMv5 scorer with the same
  arithmetic as the E1 adapter, without needing lm-eval.
- `examples/tw_bench_run.py`: scores a pilot run (`--run`), or only runs
  the gates (`--check-only`).
- `tests/test_tw_bench.py`: invented fixtures only (no benchmark text in
  the repo); loaders, error paths, extraction oracles, gates (including a
  broken extractor caught), loglik confidence, macros, k-shot prompts, no
  question text in results, decontam hook, scorer vs direct log-softmax,
  and the example end to end.

## v5.107 (2026-10-22) - #42 prep: chunked-parallel KDA recurrence

- The gated delta-rule layers (`GatedDeltaAttention`, the KDA arm of
  `k3_block`) ran a Python loop over every token; on the RTX 6000 Ada
  `k3_block` trained ~10x slower than dense at a tiny width (v5.90).
- `hybrid_attention.chunk_size` (new, default 0 = the per-token loop,
  unchanged): multi-token forwards use `chunked_delta_rule`, T / chunk
  steps instead of T. Single-token decode always uses the loop.
  - Math: with the write `u_t = keep_t (v_t - S_{t-1}^T k_t)`, the state
    inside a chunk is `S_t = Lam_t S_0 + sum_j Lam_{t,j} k_j u_j^T`, so the
    u of a chunk solve one unit lower-triangular system
    `(I + diag(keep) A) u = keep (v - (k * Lam_{t-1}) S_0)`, with
    `A_tj = k_t^T Lam_{t-1,j} k_j`. Outputs and the next state follow by
    matrix products.
  - Stable: every decay product is `exp` of a difference of cumulative
    log-decays over j <= t (all factors <= 1, masked to -inf before the
    exp); nothing divides by a decay. Tiny decays (the 1e-6 clamp) stay
    finite.
  - Same semantics as the loop: per-head and per-channel (KDA) decay,
    padding (masked tokens write nothing), packed-sequence document
    resets, a carried state, and the short conv in front.
  - Computed in fp32 (fp64 stays fp64) whatever the input dtype.
- `pilot_100m.py --kda-chunk N`, `pilot_config(kda_chunk=)`;
  `lm_harness.load_pilot` reads it from `run.json`.
- `cuda_smoke.py` `kda_chunked`: equality with the loop on the device
  and one layer's forward + backward time at 8 x 1024 tokens. On the CPU
  (per-channel, chunk 32): 33.0 s -> 19.7 s, 1.68x. GPU not measured yet.
- `tests/test_kda_chunked.py` (62 tests): float64 equality with the loop
  to 1e-10 over per-head / per-channel x padding x document starts x
  carried state x chunk 1 / 7 / 32 / > T; tiny decays; the module
  (outputs, cache, gradients) with masks, packed positions and the short
  conv; chunked prefill then per-token decode; a whole hybrid model.
## v5.106 (2026-10-22) - #42 prep: batched MoE dispatch

- On the RTX 6000 Ada the MoE pilot trained ~2.5x slower than dense at a
  tiny width and 29.7k vs 8.4k tokens/s at real size (v5.91). The routed
  experts run one Python-level call per expert and per fixed 64-row
  block, which costs a kernel launch chain per call.
- `moe.dispatch` (new, default `"blocked"`, unchanged behaviour):
  `"batched"` sorts token slots by expert, scatters them into a
  zero-padded `[A, C, D]` tensor (A = experts that received tokens, C =
  the largest load) and runs every active expert in two `bmm` calls on
  stacked weights. One host sync per layer, as before.
  - SwiGLU, gpt-oss clamped SwiGLU, SiTU (incl. the zero-centred norm),
    LatentMoE and shared experts are supported.
  - Only active experts are stacked, so an idle expert's weights get no
    gradient (None), exactly as in the blocked path, instead of a zero
    gradient that AdamW would still step and decay.
  - Not bit-identical to blocked, and a token's output can depend at the
    float-rounding level on its batchmates (the GEMM shape follows C).
    That is why it is opt-in: the default keeps the bitwise isolation the
    packed-sequence tests rely on.
  - Falls back to blocked when an expert's projections are not plain
    `nn.Linear` (after quantization or FP8 conversion).
- `pilot_100m.py --moe-dispatch batched`, `pilot_config(moe_dispatch=)`;
  `lm_harness.load_pilot` reads it from `run.json`.
- `examples/moe_dispatch_bench.py`: one MoE layer, forward + backward,
  blocked vs batched on the same weights. CPU (fp32, 2048 tokens, 16
  experts, top 2): 0.109 s -> 0.059 s, 1.83x; 64 experts, top 4, 4096
  tokens: 1.66x. Outputs equal. GPU not measured yet.
- `cuda_smoke.py`: `moe_batched_dispatch` (batched equals blocked on the
  device, fp32 and bf16) and `real_size_moe_batched` (tokens/s next to
  `real_size_moe`). CI runs the first with `--device cpu`.
- `tests/test_moe_batched_dispatch.py` (11 tests): outputs and every
  parameter's gradient match blocked for each expert variant, skewed
  routing with idle experts, identical routing statistics, the fallback,
  a whole model, and bf16 autocast.

## v5.105 (2026-10-22) - cuda_smoke: train_parity_fp32 gates on the 99.9th percentile

- A fresh pod (RTX 6000 Ada, torch 2.8.0+cu128, main @ v5.92) gave 22/23
  twice: `train_parity_fp32` failed with "weight drift 2.97e-03" against a
  1e-3 bound on the max over all ~9M weights, with the loss within 1e-3
  and every other check passing. v5.91 passed it on torch 2.14.1.
- Not a device bug. AdamW divides by sqrt(v), so an element whose
  gradient is ~0 moves by up to lr (1e-3) per step in the direction of its
  rounding noise; CPU and CUDA round differently. Reproduced on the CPU
  alone: 1 vs 4 threads gives a max of 2.2e-4 on a few elements while the
  99.9th percentile stays at 4.6e-7.
- The check now asserts the loss within 1e-3, the 99.9th percentile of
  the weight difference below 1e-4 (a real device bug moves many weights),
  and the max within AdamW's own bound of 2 * lr * steps. It also reports
  the percentile and how many weights differ by more than 1e-4.

## v5.104 (2026-10-22) - OS7: long-context layout probe (RULER-lite)

- `eval/ruler_lite.py`: three synthetic tasks in token-id space after
  RULER: single needle, multi-key needle, and variable tracking (a chain
  of ARROW links plus a decoy chain). Each sequence ends `[QUERY k]` and
  the answer is one value token predicted at the last position (chance
  1/32). Needle positions are uniform, so longer lengths mean longer
  distances. `accuracy(model, task, length, ...)` scores them.
- `examples/longctx_arch_probe.py`: four HeliosLMv5 layouts at the same
  width, depth and data: dense MLA, MiMo-style SWA+global with sinks,
  K3-order KDA hybrid, and DSA top-k (prefill too). Each is trained on the
  task mix at `--train-len` and evaluated at 1x, 2x and 4x. CSA/HCA are
  not HeliosLMv5 layers and stay in `repo_longctx_probe.py`. The GPU run
  is still to come; KDA is slow at long lengths until chunked KDA (#73)
  lands.
- `tests/test_ruler_lite.py`: the task rule re-derived from each sequence,
  determinism, too-short lengths refused, and every arm runs a forward
  and backward pass.

## v5.103 (2026-10-22) - OS5: MTP speculative rollouts for GRPO

- `GRPOConfig.rollout_use_mtp` (default False, unchanged): GRPO rollouts
  sample through `generate(..., use_mtp=True)`, which is MTPDecoder's exact
  speculative sampling. The tokens follow the main model's distribution,
  and `old_logprob` is still the main model's log-prob of what was
  sampled. Turning it on without MTP modules is refused.
- `examples/mtp_rollout_bench.py`: GRPO-shaped rollout throughput, plain
  vs MTP. It reports the speed-up, acceptance and tokens per round, and
  has two gates: greedy outputs must be identical, and the sampled
  first-token distribution must agree (TV distance). The GPU run is still
  to come; CPU numbers are telemetry only.
- `tests/test_mtp_rollout.py` (3 tests).

## v5.102 (2026-10-22) - OS6: MoE configuration table for #42 (30B-A3B)

- `eval/moe_config_table.py`: the MoE fields of Hy3, MiMo-V2.5,
  MiMo-V2.5-Pro, DeepSeek-V4-Flash, MiniMax-M3 and GLM-5.2 as read from
  their config.json files. The expert-weight count lands within 96-100%
  of each vendor's total. `model_params` gives a GQA plus embedding
  estimate, and `candidates()` lists configs near 30B total / 3B active.
- `docs/MOE_CONFIG_TABLE.md`: the table, common patterns (2-4% of experts
  active, sigmoid with aux-free bias, expert width 1/3-1/2 of hidden) and
  the 30B-A3B candidates. It also proposes a 100M sweep (granularity,
  shared expert, first-k dense, balance strategy) for the next GPU run,
  with throughput measured after #72. It does not touch `src/moe/`.
- `tests/test_moe_config_table.py` (3 tests).

## v5.101 (2026-10-22) - OS8: MiniMax Sparse Attention notes, detached indexer distillation

- `docs/MSA_NOTES.md`: reading of arXiv:2606.13392 (MSA, the attention
  behind MiniMax-M3). It covers block-level top-k per GQA group, exp-free
  top-k, the KV-outer kernel, the warm-up and KL recipe, the results
  (RULER and HELMET on par with full attention at 128K, 7.6x faster decode
  at 1M) and the regressions, set point by point against HeliosLM's
  DSA-style sparse path.
- Adopted from it: `MLA.indexer_distill_loss(..., detach_input=True)`
  stops the distillation gradient at the indexer's inputs so it trains the
  indexer only (MSA B.3: letting it reach the backbone caused gradient
  spikes and short-context regression). Default False keeps the old
  behaviour.
- `case_indexer.test_learned_lightning_indexer` checks both settings.

## v5.100 (2026-10-22) - OS3: abstention-aware GRPO reward ("know when to stop")

- `src/training/abstain.py`, after Hy3's hallucination reduction: a
  correct answer pays +1, "I don't know" pays 0 and a wrong answer costs
  `penalty`, so answering only pays above `answer_threshold(penalty) =
  penalty / (1 + penalty)` confidence. On an unanswerable question,
  abstaining pays +1 and any answer costs `penalty`.
- `is_abstention`: `ANSWER: UNKNOWN` or English / Chinese phrases
  (不知道, 無法確定, 資訊不足 and similar). Hedging that still states a number
  counts as an answer.
- `AbstainMathEnv` (`math-abstain`): MathEnv plus constructed
  unanswerable variants with one operand withheld, so the ground truth is
  known without a reference model. These tasks teach the abstain action;
  they do not measure open-domain factual hallucination, which needs a
  real benchmark. It plugs into `MultiEnvBatch(envs=...)`.
- `abstain_metrics`: accuracy, abstain_rate (over-caution), wrong_rate,
  precision and hallucination_rate.
- `GRPOConfig.abstain_penalty` (default None keeps the old reward):
  `GRPOTrainer.compute_rewards` uses the abstention payoffs and accepts
  `None` answers for unanswerable questions.
- `tests/test_abstain.py` (7 tests).

## v5.99 (2026-10-22) - OS4: licences of the 2026-10-22 open-model review

- `eval/teacher_license_audit.py`: readings for the review's models not
  yet in the audit: `tencent/Hy3` (Apache-2.0 with a Tencent header),
  `XiaomiMiMo/MiMo-V2.5-Pro` (MIT on the card), `deepseek-ai/DeepSeek-V4-Flash`
  (MIT) and `zai-org/GLM-5.2` (MIT, unlike GLM-5.3's own licence), all
  `allowed` with notice-keeping. MiniMax M3 was already a pinned row
  (MiniMax Community License: attribution, notice to MiniMax, written
  authorization over US$20M yearly revenue).
- huggingface.co is not reachable from the build container, so the texts
  were read through a web reader and no byte-exact hash exists yet. The
  new rows carry `reviewed_sha256 = PENDING`: `usable(rid)` is False for
  them until a live audit pins the hash
  (`python examples/teacher_license_audit.py --pending` prints the
  entries to paste after comparing the texts). `audit()` rows gain
  `pinned`. The committed 2026-10-20 artifact is unchanged.
- T120 gains `test_pending_rows_are_not_usable_until_pinned`.

## v5.98 (2026-10-22) - hsh H6: compaction, subagents, AGENTS.md, Claude Code hooks bridge

- Core: log-only `context/shadow {first, last}` hides a range of surface
  events from the derived history.
- `hsh/compaction.py`: dsh's compaction lifecycle in the log
  (`compaction/start` -> `compaction/summary` -> `context/shadow` ->
  summary `user/message` -> `compaction/end`), so requests after a
  compaction still rebuild from the log. Summaries nest; a failing
  summarizer is logged and leaves history intact; an orphaned lock is
  refused. Automatic mode (preset row `compaction`) compacts before a
  turn's first request once the history passes `threshold_tokens`;
  `compact(agent)` folds everything between turns.
- `hsh/subagent.py`: the `subagent` tool (fresh child session and preset,
  lineage as data, `max_depth`), `agent_instructions` (AGENTS.md /
  CLAUDE.md into the system prompt, capped) and `claude_hooks`, which runs
  an existing Claude Code `hooks.json` (PreToolUse, PostToolUse,
  UserPromptSubmit, Stop; exit 2 and JSON decisions).
- The `standard` preset (and so `code` and `creator`) now includes
  AGENTS.md, `subagent` and automatic compaction.
- `tests/test_hsh_extras.py` (8 tests).

## v5.97 (2026-10-22) - hsh H5: built-in tools, PTC code mode, presets and patches

- `hsh/builtin.py`: `Workspace` (`ctx.workspace`; every path confined to
  the root, `..` / absolute / symlink escapes refused) and tool plugins:
  `bash` (fresh `bash -c`, scrubbed env, timeout, CPU/memory rlimits),
  `str_replace_editor` (dsh's view / create / str_replace / insert),
  `read` / `write` / `edit` / `glob` / `grep`, `todo_write`, and
  `run_code`: the model writes one Python program that calls the other
  tools as `tools.<name>(**args)`; the program runs in a child process and
  every call goes back through the host pipeline.
- `ctx.tools.ptc_mode(ctx)`: dsh's PTC rule. The model sees only
  `run_code`; a direct native call is refused as unknown; the program's
  sub-dispatches still reach every tool (guards still apply).
- `hsh/presets.py`: dsh's four work modes as presets (`minimal`,
  `standard`, `code`, `creator` with an `inspect` tool), config rows mounted
  on the agent's scoped context in the setup window (`create_agent`), and
  patches (insert / replace / remove / disable / enable) from JSON files.
- `tests/test_hsh_presets.py` (10 tests), including a scripted model that
  fixes a typo through the minimal preset with every request rebuilt from
  the log.

## v5.96 (2026-10-22) - hsh H4: model adapter seam and the turn/step agent loop

- `hsh/llm.py` (`ctx.llm`): adapters registered per provider; every call
  passes the `llm/stream` waterfall. Adapters: `ScriptedAdapter` (tests),
  `TextModelAdapter` (any `generate(prompt)` model, e.g. a HeliosLM
  checkpoint, over the repo's `@@tool@@` protocol; a malformed block is
  returned as text, never a crash), `OpenAICompatAdapter` (OpenAI-style
  HTTP; DeepSeek `reasoning_content` mapped to `reasoning`; key read from
  an environment variable).
- `hsh/loop.py` (`ctx.agents`, injects sessions + tools + llm): dsh's turn
  flow. `agent/pre-step` (enter / reject / rewrite), `agent/request`
  (config), `system-prompt/assemble`, `request/header` on change,
  request built only from the log, `assistant/attempt` +
  `agent/request-error` (retry on request), tool calls through
  `ctx.tools` in the agent's scope, deferred tool contexts injected after
  the results, `agent/turn-stopping` (may continue the turn), `max_steps`.
  `setup(agent)` registers scoped tools before the first prompt.
- `tests/test_hsh_loop.py` (12 tests): every request every agent sent
  equals the request rebuilt from its session log, across tool steps,
  turns, retries, injected context, a system prompt change and a config
  change.

## v5.95 (2026-10-22) - hsh H3: scoped tool registry and guarded execution pipeline

- `hsh/schema.py`: the JSON Schema subset tools may declare, refused at
  registration when anything else appears; a validator for it (bool is
  not an integer; `oneOf` needs exactly one match).
- `hsh/tools.py` (`ctx.tools`), after dsh's `core/tools`: parse and
  validate arguments -> `tools/pre-execute` (allow / deny / ask, with
  `ctx.approval`; no approval means deny) -> monotonic guards ->
  `tools/execute` around the body -> `project_content` ->
  `tools/post-execute` -> `finalize_content` (runs for every outcome) ->
  `tools/result`. Every failure, including a throwing listener, becomes an
  error result with a code; nothing escapes to the loop.
- Scopes: an agent's own tools shadow globals; `restrict(allow, deny)`
  filters inherited globals (restrictions intersect); a restricted-away
  tool and a missing one give the same `unknown-tool` result; pipeline
  events are dispatched scoped. `schemas()` sends only name, description
  and parameters.
- `tests/test_hsh_tools.py` (21 tests).

## v5.94 (2026-10-22) - hsh H2: append-only session log (model-visible means logged); OS1, OS2

- `hsh/session.py`, after dsh's `core/session`:
  - `Session`: append-only `{"seq", "type", "data"}` events with
    contiguous seq, a closed event vocabulary (plugins may add log-only
    types), lossless-JSON data detached from the caller;
  - `derive_messages` projects model history from the log (system head
    replaced or cleared; `assistant/attempt` and log-only events never
    become history; pure plugin projections);
  - `build_request` / `rebuild_requests`: every request is a pure function
    of the log, so a replay yields the request each attempt saw;
    `request_hash` compares them;
  - JSONL persistence with a format/version header, `repair()` for an
    interrupted tail, `fork(after_turn)` with an inherited-seed marker;
  - `Sessions` service (`ctx.sessions`) broadcasting `session/event`.
- Roadmap OS2 (MiniMax M3's weak spot): `keep_thinking` = `none` |
  `turn` (default; reasoning survives one turn's tool calls) | `all`.
- Roadmap OS1: `usage_summary` folds `assistant/message` usage per turn
  (input, output, reasoning tokens; retried attempts counted apart).
- `tests/test_hsh_session.py` (15 tests): requests rebuilt from the log
  equal the requests a hand-driven loop sent, byte for byte, for all three
  thinking modes and a retry; an unlogged input is detected.

## v5.93 (2026-10-22) - hsh H1: plugin kernel after DeepSeek Harness

- New package `helioslm_v5/hsh/`: the harness rebuilt on the design of
  DeepSeek Harness (dsh, MIT, everything-is-a-plugin). Pure Python, written
  from dsh's design documents, not its source. Plan and phase map:
  `docs/HSH_HARNESS.md` (H1-H6).
- `hsh/kernel.py` (H1), the Cordis layer:
  - services (`ctx.provide`, `ctx.<key>`), plugins with `inject` that
    wait for, activate on, and unwind with their services;
  - reversible effects, unwound last-in first-out exactly once, including
    nested plugins and the services they provided;
  - a failing `apply` rolls back and leaves the fork `failed`;
  - events with a declared dispatch mode (emit, waterfall, parallel,
    serial, bail); another method or an undeclared event raises;
  - scoped contexts: a scoped dispatch reaches untagged listeners plus its
    own scope's.
- `tests/test_hsh_kernel.py` (16 tests).

## v5.92 (2026-10-22) - Plan E1: lm-evaluation-harness adapter

- `eval/lm_harness.py` registers the model type `helioslm` with
  lm-evaluation-harness (0.4.13), so any harness task can score a pilot
  checkpoint. Run it from the command line:
  `lm_eval --model helioslm --model_args run=...,data=...`.
  - `load_pilot` rebuilds the config from a `pilot_100m.py` run directory
    (`run.json` + `ckpt.pt`). It refuses a data directory whose tokenizer
    hash differs from the run's.
  - `loglikelihood`: exact float32 log-softmax, the greedy flag, left
    truncation to the run's sequence length, and a trailing context space
    moved to the continuation (as lm-eval's HF model does).
  - `loglikelihood_rolling`: lm-eval's disjoint rolling windows.
  - `generate_until`: greedy decoding with stop strings.
- `examples/eval_harness.py --run --data --tasks [--limit]`: runs
  `simple_evaluate` and writes the results with the run metadata and the
  checkpoint step. Harness datasets come from the Hugging Face Hub, so run
  it on the GPU pod; the development sandbox cannot reach the Hub's file
  hosts.
- `tests/test_lm_harness.py` (6 tests, offline):
  - loglikelihood equals the logits' log-softmax, the greedy flag holds,
    and left truncation is correct;
  - the rolling score equals one pass when the text fits, and scores each
    token exactly once when it is split into windows;
  - stop strings work;
  - lm-eval's own `simple_evaluate` on a local multiple-choice task gives
    the accuracy implied by the adapter's scores;
  - a pilot run directory loads, and a mismatched tokenizer is refused.
- The feature-acceptance workflow installs `lm-eval==0.4.13` and runs the
  test; the main CI skips it, since lm-eval is not in `requirements-ci.txt`.

## v5.91 (2026-10-21) - Issue #1 closed: CUDA smoke 23/23; compiled 100M pilot

- Overnight run on the RTX 6000 Ada after the v5.90 fixes
  (`examples/gpu_overnight.sh`): `cuda_smoke.py` 23/23 PASS.
  - The 13 original checks pass, including the two fixed in v5.90.
  - The 10 training checks pass: CUDA vs CPU training parity (loss 4.8e-7),
    grad-accumulation equivalence (2.3e-8), the `torch.compile` loop,
    GPU -> CPU checkpoint (9.1e-7), MTP and GRPO steps, real-size dense
    and MoE steps (29.7k / 8.4k tokens/s, 15.7 / 17.4 GiB), bitwise bf16
    determinism, and a 4096-token step.
- Second 100M dense pilot with `--compile` (98.3M FineWeb-Edu tokens,
  3000 steps): val 1.350 bits/byte, 67.2k tokens/s, 20.6% MFU.
  `torch.compile` alone gave 2.25x the eager throughput.
- The script stopped the pod itself with `runpodctl stop pod`: the pod's
  built-in credentials were enough.
- `docs/CUDA_VERIFICATION_2026-10-21.md` section 5; MILESTONES, README and
  the handover updated.

## v5.90 (2026-10-21) - Issue #1: first CUDA run; two CUDA bugs fixed

- The full suite (574 passed) and integration (9/9) pass on an RTX 6000
  Ada with torch 2.14.1+cu130. No test moves a model to the GPU, though,
  so that run checks the environment, not CUDA.
- `examples/cuda_smoke.py` (#64) runs the code on the GPU:
  11/13 passed on the first run. The two failures were real CUDA bugs:
  - `FP8Trainer._convert_to_fp8` built `FP8Linear` on the default (CPU)
    device, so a model already on CUDA failed in its first matmul. The
    layer is now created on the replaced layer's device.
  - `GPUMonitor.collect` raised without NVML (`nvidia-ml-py`), because
    `torch.cuda.utilization` needs it. It now records memory, skips
    utilization, and the replica recommendation uses memory alone.
  - `tests/test_cuda_device_paths.py` reproduces both on the CPU (a
    `meta`-device model; a mocked CUDA without NVML). Both fail on the old
    code.
- `tests/test_cuda_smoke.py`: CI runs the script's fast checks with
  `--device cpu`, so the script does not rot between GPU sessions. This
  checks its logic, not CUDA.
- First GPU pilot (93M dense, FineWeb-Edu, 16.4M tokens, bf16): val bits
  per byte 2.77 -> 1.79 over 500 steps at ~29.8k tokens/s, 9.1% MFU. The
  whole run was learning-rate warmup (`--warmup` defaults to 500). The
  KDA block trains ~10x and the MoE arms ~2.5x slower than dense at a
  tiny width. Details and implications: `docs/CUDA_VERIFICATION_2026-10-21.md`.

## v5.89 (2026-10-21) - Issue #5: BPE toy model vs the char baseline, measured

- `examples/train_toy_bpe.py --tokenizer char` trains the character
  baseline through the same split, loop and evaluation as the BPE run.
  `--max-ord N` drops characters outside the char vocabulary from both
  splits, so the two arms are scored on identical text.
  `sample_real_word_rate` reports the fraction of generated words that
  occur in the training text.
- `examples/toy_tokenizer_compare.py`: paired runs (each seed picks the
  file-level split; both arms share it). It reuses finished runs, so an
  interrupted comparison resumes.
- Measured (`benchmarks/toy_bpe_vs_char_2026-10-21.json`): lite model,
  1000 steps, batch 8 x 64 tokens, lr 3e-3; held-out NLL per UTF-8 byte
  on the same text per seed, lower is better.

  | seed | char | BPE (vocab 1024) | BPE - char |
  |---|---|---|---|
  | 13 | 1.884 | **1.635** | -0.249 |
  | 14 | 2.013 | **1.645** | -0.368 |
  | 15 | 2.359 | **1.534** | -0.826 |

  - BPE is better in all three seeds (mean -0.48 nats/byte). The arms
    get the same number of training tokens; a BPE token carries ~2.35
    bytes, so BPE also sees more text. That is the point of a
    tokenizer, but it is part of the gain.
  - Greedy samples loop in both arms at this scale. BPE samples contain
    real identifiers from the corpus (`HeliosLMv5Config(self.s,
    config.hidden_dim`, `json.dumps`, `assert`); char samples repeat
    single words or letters ("steps steps", "MMMM"). The real-word rate
    (0.67 BPE vs 0.64 char) counts repeats, so it does not separate them;
    the samples are in the artifact.
  - The checkpoint is not committed (34 MB per run); the command
    regenerates it, and `helioslm_v5/hub.py` can publish it.
- `tests/test_toy_bpe.py`: the char tokenizer and the filtered split,
  the real-word metric, and the committed comparison (same held-out text
  per seed, BPE lower in every seed, hash).

## v5.88 (2026-10-21) - GPU sizing and evaluation plan; E2 overlap check; E5 pre-registration

- `docs/GPU_AND_EVAL_PLAN_2026-10.md` (Traditional Chinese):
  - GPU type, GPU-hours and cost for each roadmap generation (#40-#45),
    scaled from two public runs (SmolLM3-3B for dense, DeepSeek-V3 for
    MoE): e.g. 3B dense at 1T tokens ~20k H100-hours; 30B-A3B at 2T tokens
    30-45k; 1T-A40B at 15T tokens ~2.9M.
  - The state of the public leaderboards and benchmarks in October 2026:
    which are retired, contaminated, saturated or still trusted, and the
    Traditional-Chinese ones.
  - An evaluation plan, E1-E8. Prices and rankings come from search
    summaries, not the original pages; the document says so.
- E2, `eval/decontam.py`: the GPT-3 / Llama overlap test. An evaluation
  item is contaminated when any of its 13-word n-grams occurs in a
  training document.
  - Words are lowercased letter / digit runs, and every CJK / kana /
    hangul character is a word, so Chinese text is checked too.
    Punctuation and whitespace are ignored.
  - n-grams are stored as 8-byte BLAKE2b digests, stable across processes.
  - Items shorter than 13 words are matched whole. Items under 8 words
    would match common phrases, so they are reported as unchecked instead
    of silently passing.
- `examples/pilot_prepare_data.py --decontaminate EVAL ...`: drops every
  training document that overlaps an evaluation item (`--eval-field`,
  `--decontam-n`, `--decontam-report`) and records the counts in
  `meta.json`. The validation split is never trained on and is left as is.
- `tests/test_decontam.py`: word splitting; planted English and Chinese
  leaks found through reformatting, clean text passes, 12 of 13 words do
  not trigger; short and unchecked items; digests stable under different
  `PYTHONHASHSEED`; the report; the data script dropping exactly the
  leaking document.
- E5, `eval/prereg.py`: pre-registered evaluation plans. Before a
  generation is trained, its tasks (dataset revision, split, few-shot
  count, metric), harness version, seeds, baselines and pass / fail gates
  are written down, and `lock(plan)` hashes the canonical JSON.
  - `check_gates(plan, results)` gives per-gate verdicts. It refuses
    results that cite a different lock (so gates edited after seeing the
    scores invalidate the old results) and results that omit a registered
    task.
  - No real plan is committed yet: the v1.0 gates and thresholds are the
    owner's decision. The thresholds in the tests are illustrative.
- `tests/test_prereg.py` (16 tests): canonical lock, 13 malformed plans
  rejected, gate verdicts with inclusive thresholds, relaxed gates and
  incomplete results refused.

## v5.87 (2026-10-21) - Issues #3 / #4 verified against their acceptance criteria

- #3 (custom attention notebook): `examples/notebooks/custom_attention.ipynb`
  loads the lite config, implements a drop-in MLA variant (a learnable
  output gain, identity at init), checks prefill and cache equivalence at
  1e-6 / exact, and times it against MLA on CPU. Executed top to bottom by
  `tests/test_custom_attention_notebook.py`. No change needed.
- #4 (Hugging Face Hub): `helioslm_v5/hub.py` `push_to_hub` / `from_hub`
  serialise the config dataclass plus a tensor-only state dict, with a
  local round-trip test and a mocked Hub round trip. Added: every preset
  (lite, mid, `k3_block_config`, `mimo_hybrid_config`,
  `qwen_next_config`) rebuilds exactly from `config.json`, including
  nested dataclasses. No checkpoint has been pushed to the Hub; that
  needs the owner's token.

## v5.86 (2026-10-21) - Issue #55: --seeds for the A/B scripts

- `eval/multiseed.py`: `add_seed_args` adds `--seeds S1 S2 ...` beside
  `--seed`, and `run(args, experiment)` calls a script's experiment once
  per seed.
  - Precedence: `--seed` and `--seeds` are mutually exclusive. Without
    `--seeds` a script runs exactly as before and writes the same payload.
    Seeds must be distinct non-negative integers.
  - Pairing: within a seed every arm runs with that seed, so the arms of
    each seed are paired.
  - Payload: `seeds`, `per_seed` (each seed's full legacy payload),
    `aggregate` (fields equal in every seed kept; differing numbers ->
    mean / sample std / min / max / n; dicts and lists merged
    recursively), `environment` (Python, torch, platform, argv) and
    `per_seed_results_sha256`.
- Wired into all eight A/B scripts: `csa_ab_passkey`, `hca_ab_passkey`,
  `kv_share_ab`, `mtp_light_ab`, `nope_temperature_ab`,
  `quantile_balancing_ab`, `smebu_balance_ab`, `thinking_budget_ab`. Each
  `main()` now calls an `experiment(args)` that returns the payload.
  `csa_ab_passkey --check` refuses `--seeds`, since it compares the
  committed single-seed artifact.
- No multi-seed experiment has been run yet: the committed A/B results
  stay single-seed claims until a `--seeds` artifact is committed.
- `tests/test_multiseed.py`: the aggregator, CLI validation, both flags in
  every script, and on two real scripts that a `--seeds 0 1` run's
  per-seed results equal separate `--seed` runs bit for bit, with the
  legacy payload unchanged.

## v5.85 (2026-10-21) - Issue #54: archive legacy eval / web UI versions; v1 UI path-traversal fix

- Dependency audit first. `eval_mid_agent.py` (v1) to `_v4` have no
  importers. Contrary to the v5.79 note, v2/v4/v5 do not import
  `_mid_common.py`; only `eval_mid_trust.py` does, and it stays. The
  committed `checkpoints/mid_agent_eval*.json` are outputs, cited by name
  only.
- Moved to `examples/legacy/` (names kept, paths fixed, still run from the
  repo root). `examples/eval_mid_agent_v5.py` is the supported mid eval.
- The v1.36 web UI moved to `helioslm_v5/harness/legacy/web_ui_v1.py`.
  `harness/web_ui.py` is a shim: imports and `python
  helioslm_v5/harness/web_ui.py` still work, with a `DeprecationWarning`.
  `web_ui_v2.py` is the supported UI.
- `examples/legacy/README.md`: supported versions, what each archived
  version measured, and how to migrate.
- **Security fix (v1 UI):** `/video/<name>` and `/audio/<name>` joined the
  raw URL onto `~/.helios_media`. `GET /video/../../etc/hostname` returned
  the file (HTTP 200) whenever that directory existed, and v1 binds
  `0.0.0.0`. The routes now resolve names inside the media directory, as
  v2 does; `test_web_ui.py` covers it, and the test fails on the old code.
- v1's entrypoint failed with `ModuleNotFoundError: harness.harness_core`
  unless run under pytest: the module lives in the top-level `harness/`.
  v1 now puts the repository root on the path itself.
- Historical records (changelog, handoff notes, eval JSONs) keep the old
  paths.

## v5.84 (2026-10-21) - Issue #2: fused vs unfused quantization, measured

- `benchmarks/bench_quant.py` now covers MXFP4 too (`--methods awq gptq
  mxfp4`; MXFP4 blocks fixed at 32).
- Measured on a 4096 x 14336 projection (AWQ / GPTQ group 128), 4-vCPU
  Xeon, torch 2.14 CPU, median of 11 runs, each method and setting in its
  own process; artifacts `benchmarks/quant_fused_b{1,16}_2026-10-21.json`:

  | Method | Batch 1: unfused -> fused (ms) | Speedup | Batch 16: unfused -> fused (ms) | Speedup |
  |---|---|---|---|---|
  | AWQ | 926 -> 125 | **7.4x** | 722 -> 194 | **3.7x** |
  | GPTQ | 1245 -> 104 | **11.9x** | 1112 -> 159 | **7.0x** |
  | MXFP4 | 1604 -> 708 | **2.3x** | 1534 -> 738 | **2.1x** |

  - Every fused output matches unfused on the same quantized weights to
    <= 1.1e-6 (checked before timing).
  - The unfused path rebuilds the whole fp32 weight on every call; the
    fused path dequantizes one group at a time.
  - Peak RSS is about the same for both paths: the process peak comes
    from building the quantized layer, not from the forward pass.
  - Noise: the batch-1 unfused AWQ samples range 705-2674 ms on a shared
    container; even its fastest sample is 4.6x the slowest fused one.
  - CPU / PyTorch only: nothing about GPU kernels or FP8.
- `docs/BENCHMARKS.md`: the section now carries the measured table.
- `tests/test_bench_quant.py`: an MXFP4 smoke run, and the committed
  artifacts (shape, medians recomputed from samples, parity <= 1e-4,
  every speedup > 1.5).

## v5.83 (2026-10-21) - ~100M single-GPU pilot run (Phase C gate)

- The last gate before renting a GPU cluster: one complete small run on a
  single GPU (an RTX 4060 8 GB is enough) with a sane loss curve, measured
  throughput, a held-out metric, and a run that survives being killed.
  This release is the code for that run; the run itself happens on a GPU.
- `src/training/pretrain.py`:
  - `pilot_config(arch)` for four architectures at one width (hidden 640,
    8 layers, vocabulary 32768): `dense`, `moe` (4 routed experts, top 2,
    at half the dense FFN width), `k3_block` (3:1 KDA : Gated MLA,
    attention residuals, LatentMoE) and `mimo_hybrid` (5:1 sliding window
    128 : global MLA with sinks). MTP is off.
  - Parameters (`count_params`): dense 93.0M; moe 134.3M total / 106.8M
    active; k3_block 104.2M / 90.4M; mimo_hybrid 134.3M / 106.8M.
  - `write_shards` / `TokenShard`: uint16 token shards. Batch positions
    come from a generator seeded by (seed, micro-step).
  - `pretrain`: AdamW, warmup then cosine decay, gradient accumulation and
    clipping, bf16 autocast on CUDA, held-out bits per UTF-8 byte
    (comparable across tokenizers), tokens/s and an MFU estimate, atomic
    checkpoints, a JSONL log. It calls the routers' aux-loss-free bias
    update after every optimizer step; the repo's other training loops
    never did.
  - Exact resume: a killed run restarts from `ckpt.pt`, drops log lines
    written after it, and reads the same batches, so it continues bit for
    bit on CPU.
- `examples/pilot_prepare_data.py`: text files, JSONL or Hugging Face
  datasets -> a byte-level BPE (32768, Big5 + GB2312 seed from v5.80 by
  default) and train / val shards, with the bytes-per-token figure the
  bits-per-byte metric needs.
- `examples/pilot_100m.py`: the run, with `--dry-run` to print the
  parameter counts and an RTX 4060 starting point in its docstring
  (`--batch 8 --seq 1024 --grad-accum 8`, bf16).
- T122 (`tests/test_pretrain_pilot.py`), tiny and on CPU: every
  architecture builds and the 100M counts hold; shards round-trip and
  uint16 overflow is refused; the learning-rate schedule; 3 + 3 steps
  resumed equal 6 straight steps bit for bit (weights and log) for dense
  and MoE; the MoE router biases move; the loss falls; the data script end
  to end.
- Not done here: the GPU run itself. Its log is the evidence the gate
  needs.

## v5.82 (2026-10-21) - Distillation from API teachers; teacher licence audit

- Which teachers may be used: `eval/teacher_license_audit.py` +
  `examples/teacher_license_audit.py` ->
  `benchmarks/teacher_license_audit_2026-10-20.json`. For ten open-weight
  frontier models the audit records the governing weight licence, the
  sha256 of the LICENSE text read, and a reviewed reading (`REVIEWS`, in
  the repo, not inferred by code). A licence whose hash no longer matches
  its review is refused.
  - allowed: DeepSeek V4.1-Flash and V4-Pro (MIT), MiMo-V2.6-Pro-MOPD (MIT
    model card, no LICENSE file), gpt-oss-120b (Apache 2.0), Gemma 4 31B
    (Apache 2.0 model card).
  - allowed with conditions: Kimi K3, Qwen3.8-2.4T, GLM-5.3, MiniMax-M3
    (attribution, revenue / MAU thresholds, MiniMax's prohibited uses).
  - unclear: Nemotron-3-Ultra (OpenMDW-1.1; the licence text was not
    readable from here).
  - Scope: weight licences only. Outputs from a vendor's own API follow
    that API's terms; closed models (Claude, GPT, Gemini) forbid training
    competing models and are not candidates. A distilled student is
    treated as a derivative work (the conservative reading). Not legal
    advice.
- How to distil from an API: `src/training/api_distill.py`.
  - Text-only APIs: sequence-level KD, optionally keeping only answers a
    verifier accepts (`collect_sequences`, rejection sampling).
  - Top-k log-prob APIs, where the teacher's tokenizer differs from the
    student's: `first_char_targets` / `next_char_targets` turn the
    teacher's multi-character top-k tokens into character targets
    (exact when k covers the vocabulary), and `sparse_kd_loss` trains on
    them.
- Measured (`eval/api_distill_probe.py`, `examples/api_distill_probe.py`
  -> `benchmarks/api_distill_probe_2026-10-20.json`): the MOPD probe's
  reverse-4-digits task; an imperfect char teacher (greedy exact match
  0.60) behind a simulated text API and a simulated top-5 API whose
  tokens are two characters; a fresh student per arm, 600 steps, three
  student seeds.

  | Arm | exact match by seed | mean |
  |---|---|---|
  | ground truth (ceiling) | 0.73 / 0.81 / 1.00 | 0.85 |
  | sequence KD, every teacher sample | 0.55 / 0.50 / 0.56 | 0.54 |
  | sequence KD, verified samples only | **1.00 / 1.00 / 1.00** | **1.00** |
  | top-k KD on the greedy path | 0.68 / 0.58 / 0.59 | 0.62 |
  | top-k KD, verified paths only | 0.70 / 0.86 / 0.83 | 0.80 |

  - Robust in every seed: a verifier lifts sequence KD by more than 0.3,
    and filtering top-k paths never hurts.
  - On average soft top-k targets beat raw samples (0.62 vs 0.54).
  - Verified sequence KD beat ground truth here because the from-scratch
    ground-truth arm is unstable across seeds (0.73 to 1.00); that is
    recorded, not generalised.
  - Toy task, simulated APIs, CPU; it says which recipe works on a
    controlled problem, not how much a real teacher helps.
- T120 (`tests/test_teacher_license_audit.py`): every teacher reviewed, a
  changed or unreviewed licence refused, the committed audit.
- T121 (`tests/test_api_distill.py`): the alignment oracles (exact with
  full top-k, renormalised with partial top-k), `sparse_kd_loss` against
  cross-entropy and the hand-written soft loss (value and gradient),
  `collect_sequences`, the simulated top-k API against the exact joint
  probability on a real model, and the artifact's per-seed claims and hash.

## v5.81 (2026-10-21) - Roadmap TW1: dataset licence audit; K3 / V4 comparison

- `eval/hf_license_audit.py` + `examples/hf_license_audit.py`: reads each
  Hugging Face dataset card's `license` field, gated status and revision
  sha, and classifies it for training a model that may be used
  commercially: commercial / noncommercial / no_derivatives / unknown.
  No network on import; the fetch function is injectable.
- `benchmarks/hf_license_audit_2026-10-20.json`: 45 ids (Traditional and
  Simplified Chinese, Spanish, Japanese, Korean, eval sets), all resolved:
  21 commercial, 11 noncommercial, 1 no_derivatives, 12 unknown.
  - Wrong ids in the plan replaced: `yentinglin/zh_TW_c4` ->
    `botp/yentinglin-zh_TW_c4` / `liswei/c4-zhtw`; FineWeb-zhtw found
    (`lianghsun/fineweb-zhtw`, `lianghsun/fineweb-2-zhtw`,
    `twinkle-ai/fineweb-zhtw-filtered`); `miulab/tmlu` not found, dropped.
  - Card metadata only, not legal advice: a card can carry the wrong
    licence (the doc lists the known suspicious ones).
- `docs/TW_DATASETS_2026-10-20.md`: the verified results and every
  difference from the search-based table in `docs/TW_DATASETS_2026Q4.md`.
  That file is left unchanged: it is TW4 / TW5's frozen held-out text.
- `docs/K3_V4_COMPARISON.md`: Phase B's comparison document. Each
  measured row names its artifact and test.
- `docs/MILESTONES.md`: TW1 done; Phase C split into one row per issue
  (#1, #2, #4, #5) and the pilot / 1B runs.
- T119 (`tests/test_hf_license_audit.py`): the classifier on every licence
  family, the audit with a fake fetch (errors and gated cards), every
  committed row's class follows from its recorded licence, and the hash.

## v5.80 (2026-10-21) - Chinese training speed: Big5 / GB2312-seeded tokenizer

- TW4 measured that a byte-level BPE which never saw Chinese spends 3
  tokens per Chinese character. Training then spends three times the
  compute per character of Chinese text.
- `eval/zh_tokenizer_coverage.py`, no download needed (Python's built-in
  codecs):
  - `big5_common_chars()`: the 5401 Big5 level-1 Traditional characters.
  - `gb2312_common_chars()`: the 3755 GB2312 level-1 Simplified
    characters, 2434 of them shared with Big5.
  - `zh_seed_chars(scripts)` / `zh_seed_text(scripts)` for "tw", "cn" or
    "both" (6722 characters). Each character is added to the BPE training
    text twice, so its byte merges are learned and it becomes one token
    when the vocabulary has room.
- `examples/train_toy_bpe.py --zh-seed tw|cn|both`: refuses a vocabulary
  too small to hold the seed (6100 / 4400 / 7400). The seed's merges have
  the lowest frequency and are learned last, so the run reports the
  coverage it actually reached (`zh_seed_single_token_coverage`).
- Measurement (`eval/zh_train_speed.py`, `examples/zh_train_speed.py` ->
  `benchmarks/zh_train_speed_2026-10-20.json`): the same tiny model,
  steps, batch and sequence length on the repo's 57k characters of zh-TW
  training lines; held-out text is TW4's.

  | BPE corpus (32k requested) | vocab | tokens / CJK char (held-out) | single-token coverage | chars / training token | best held-out bits/char |
  |---|---|---|---|---|---|
  | code only (no Chinese) | 17.5k | 3.00 | 0% | 0.98 | 6.33 |
  | code only + Big5 seed | 23.2k | **1.00** | **100%** | **1.79** | 5.59 |
  | code only + Big5 + GB2312 seed | 24.5k | **1.00** | **100%** | **1.79** | **5.38** |
  | repo (has zh docs) | 20.2k | 0.86 | 78% | 2.28 | 5.86 |
  | repo + Big5 seed | 25.0k | **0.75** | **100%** | 2.31 | 5.64 |

  - A tokenizer whose corpus lacks Chinese gains most. Each training
    step covers 1.82x the Chinese text, and the model reaches a better
    held-out score (best of the curve).
  - Adding the Simplified seed costs Traditional nothing.
  - English costs the same everywhere (0.378 tokens/char).
  - With Chinese already in the corpus, the seed mostly completes
    coverage (78% -> 100% single-token).
  - Wall clock: measured while other jobs shared the CPU (not hashed).
    Characters per second rose 1.44x for the seeded code-only tokenizer;
    the tiny model's larger output layer eats part of the 1.82x.
  - Caveats: 57k characters of training text, so the seeded arms overfit
    after about 150 steps; single seed.
- T118 (`tests/test_zh_train_speed.py`, 5 tests):
  - both character lists: sizes, Traditional / Simplified forms, overlap,
    coverage of the held-out text;
  - seeding makes all 6722 characters single tokens in Traditional and
    Simplified text alike, and the training tool refuses a vocabulary
    that cannot hold the seed;
  - the bits-per-character metric against uniform and oracle models;
  - the artifact's claims and hash.

## Maintenance (2026-10-21) - tech-debt Phase 3: parallel CI

- CI runs one pytest invocation on 4 workers (`pytest-xdist==3.8.0`,
  pinned in `requirements-ci.txt`) instead of `test_v5.py` and pytest one
  after the other.
  - `tests/test_v5_cases.py` parametrizes over `test_v5.TESTS`, so
    `test_v5.py`'s 93 cases run as pytest cases and spread over the
    workers. `python helioslm_v5/tests/test_v5.py` still works unchanged
    as a script. A guard test pins the case list (unique, 93).
  - `tests/conftest.py` pins every xdist worker to one torch thread.
    Four workers with the default thread count oversubscribe a 4-vCPU
    runner, which is how the suite once died on CI (PR #16). Runs without
    xdist are untouched.
  - Locally the whole suite (pytest + the 93 cases) went from about
    12 minutes serial to 4.5 minutes.
- Race fix: the custom-attention notebook test wrote
  `benchmarks/custom_attention_cpu_results.json` into the repository. In
  a parallel run, `test_artifact_tiers` could see the unregistered file
  and fail. The notebook now honours `HELIOS_NOTEBOOK_OUT` (default
  unchanged: `benchmarks/`), and the test points it at its temporary
  directory and checks the file written there.
- Not done from the Phase 3 list:
  - archiving older `eval_mid_agent` / `web_ui` versions:
    `test_web_ui.py` still imports the v1 UI, and `eval_mid_agent`
    v2/v4/v5 share `_mid_common.py` and are cited by committed artifacts;
  - converting `test_v5.py` itself: the parametrized wrapper gives the
    parallelism without rewriting 93 cases;
  - `--seeds` for the A/B scripts.

## v5.78 (2026-10-21) - Roadmap Phase B: 16x CSA compressor by curriculum

- The learned compressor scores each token on its own (`MLP(x_j)` plus a
  per-position bias), so a detector trained at 4x should carry over to
  16x chunks. Only the position bias depends on the chunk size.
- `examples/csa_learned_compressor.py --init-from ARTIFACT`: start every
  ratio from that artifact's ratio-4 compressor (`transfer_state`: MLP
  copied, position bias reset to zero). The artifact also records the
  zero-shot evaluation of the transferred weights before any 16x
  training.
- Round 4 (`benchmarks/csa_learned_16x_2026-10-21.json`): v5.61's 4x
  compressor, fine-tuned at 16x with lr 3e-3 for 4800 steps. Settings were
  chosen on the separate validation stream (seed 2000) at L=128 / 512 and
  never on the evaluation stream:

  | setting | L=128 | L=512 |
  |---|---|---|
  | zero-shot | 0.560 | 0.667 |
  | lr 3e-3, 4800 steps (chosen) | 0.607 | 0.753 |
  | lr 3e-3, 9600 / 19200 steps | 0.620 / 0.600 | 0.720 / 0.720 |
  | v5.60, trained at 16x from the zero init | 0.387 | 0.380 |

- Evaluation stream, 16x passkey recall (top-8 and top-32 identical):

  | 16x compressor | L=512 | L=1024 |
  |---|---|---|
  | v5.60 | 0.375 | 0.390 |
  | 4x weights, zero-shot | 0.735 | 0.665 |
  | **4x weights, fine-tuned at 16x** | **0.790** | **0.740** |
  | oracle ceiling (perfect pooling) | 0.860 | 0.845 |

  92% and 88% of the ceiling. Selection hit rate 0.89 / 0.84 (top-8).
  Single seed. The stored weights re-evaluate exactly (`--check`).
- T117 (`tests/test_csa_learned_16x.py`, 2 tests): `transfer_state`
  carries the MLP and resets the bias; the fine-tuned and zero-shot
  slices re-evaluate to the recorded accuracy; v5.60 < zero-shot <
  fine-tuned <= ceiling at both lengths.

## v5.77 (2026-10-21) - Stable LatentMoE study: Kimi K3 Quantile Balancing

- `moe.balance_strategy="quantile_balancing"`: K3's Quantile Balancing
  router bias. Source: the K3 report as implemented in torchtitan (PR
  #4412 and its successor #4577); the report itself is not reachable from
  the containers.
  - Every training token records, per expert, the margin `cutoff -
    score`. The cutoff is the token's (K+1)-th largest biased score; the
    score is the bias-free sigmoid. Margins go into a per-expert
    histogram (`moe.quantile_bins`, default 1000).
  - `update_bias()` solves the bias instead of stepping it: each
    expert's `K / E` quantile of every margin since the last update,
    then mean-centred.
  - Histograms are summed across ranks, so the quantile is the global
    one.
- Compared with the v5.5 `"quantile"` rule: the target is the same, since
  `b - q_{1-f}(s + b - c) = q_f(c - s)`. What differs:
  - every token since the last update instead of the last 512 margins;
  - mean-centring (a common shift never changes a top-k ranking, so
    centring only stops drift);
  - a global quantile instead of an average of per-rank quantiles.
- Not reproduced: K3's other Stable LatentMoE parts (its RMSNorm
  placement and SiTU-GLU details beyond the v5.5 simplified version).
- Study (`examples/quantile_balancing_ab.py` ->
  `benchmarks/quantile_balancing_ab_2026-10-21.json`): one LatentMoE
  layer (32 experts, top 4), skewed token stream, 300 updates, single
  seed. MaxVio = the largest expert's excess load over the mean.

  | scenario | rule | MaxVio, first 20 | MaxVio, 2nd half | mean bias at end |
  |---|---|---|---|---|
  | stationary | sign (heuristic) | 0.412 | 0.298 | 0.014 |
  | stationary | SMEBU | 0.451 | **0.261** | 0.001 |
  | stationary | v5.5 quantile | 0.377 | 0.313 | 0.715 |
  | stationary | Quantile Balancing | **0.370** | 0.313 | **0.000** |
  | 1024 tokens / update | SMEBU | 0.375 | **0.184** | 0.000 |
  | 1024 tokens / update | v5.5 quantile | 0.309 | 0.246 | 0.719 |
  | 1024 tokens / update | Quantile Balancing | **0.268** | 0.212 | **0.000** |

  - Quantile Balancing is the fastest from a skewed start in every
    scenario.
  - It recovers fastest after the skew direction changes: 0.375 over the
    next 20 updates, vs 0.439 for sign and 0.496 for SMEBU.
  - Its bias never drifts; the uncentred v5.5 rule drifts to 0.72.
  - Negative: in steady state SMEBU is lower. Its momentum averages out
    the per-batch sampling noise that a per-step solve inherits. More
    tokens per update narrow the gap (0.184 vs 0.212).
- T116 (`tests/test_quantile_balancing.py`, 6 tests):
  - the histogram quantile is within one bin of `torch.quantile`;
  - on a fixed batch the first solve halves the largest imbalance, and
    eight solves get within 15% of K / E (325 -> 56 tokens). The v5.5
    rule plateaus at 96 and the sign rule is still at 245.
  - centring never changes routing;
  - summed rank histograms equal the single-process histogram exactly.
    Averaging per-rank quantiles is off by about 0.006 with very
    different ranks: small, but above the bin width.
  - guards, state-dict hygiene, config validation, and the artifact.

## v5.76 (2026-10-20) - Roadmap B2-6: multi-teacher on-policy distillation (MOPD)

- Definition confirmed first, as the roadmap asked. MiMo-V2-Flash (arXiv
  2601.02780) itself is not reachable from the containers; the
  implementation follows NVIDIA NeMo RL's MOPD docs, which cite it:
  - advantage `A_t = sg[log pi_teacher(y_t) - log pi_student(y_t)]` on
    the student's own sampled tokens (policy tokens only);
  - REINFORCE update (no PPO ratio clipping), no reference KL; maximising
    A is reverse-KL(student || teacher) minimisation;
  - each sample is scored by exactly one teacher, chosen by its domain;
  - optional TROPD proximal teacher (`alpha`, bounded below by
    `log(1 - alpha)`), global-baseline subtraction, and the exact
    full-vocabulary reverse KL.
- `training/mopd.py`: `MOPDTrainer` wraps a `GRPOTrainer` (student,
  optimizer, `_token_logprobs`, the GRPO sample dicts and action masks).
  Not implemented: mixing in outcome rewards, async collection.
- Probe (`eval/mopd_probe.py`, `examples/mopd_probe.py` ->
  `benchmarks/mopd_probe_2026-10-20.json`): two toy domains, reverse four
  digits (rev) and add one to each (inc). One teacher per domain, trained
  with cross-entropy on that domain only. The student gets a short CE warm
  start on both (it solves inc, not rev), then 600 steps of distillation
  from its own samples. Single seed.

  | arm | rev exact | rev KL | inc exact | inc KL |
  |---|---|---|---|---|
  | warm start | 0.00 | 5.49 | 1.00 | 0.336 |
  | routed MOPD | 0.00 | 3.05 | **1.00** | 0.085 |
  | routed TROPD (alpha 0.2) | 0.02 | 2.77 | **1.00** | 0.040 |
  | routed full-vocabulary KL | 0.01 | **2.64** | **1.00** | **0.003** |
  | one teacher (rev) for all | 0.00 | 4.73 | **0.00** | 7.09 |

  - Routing keeps and sharpens the skill the student has and roughly
    halves its KL to the rev teacher.
  - Sending everything to one teacher erases inc and is worse on rev too.
  - Negative: 600 on-policy steps (1500 in a supplementary run) do not
    teach this 2-layer student exact reversal.
  - Fine-tuning rate matters: at the warm start's 3e-3, one noisy
    distillation step erased inc. Adam moves every weight by about lr on
    its first steps; the probe uses 3e-4.
- T115 (`tests/test_mopd.py`, 6 tests):
  - the sampled-token loss's expected gradient (exact enumeration over
    the vocabulary) equals the gradient of the exact reverse KL, and the
    full-vocabulary loss has it directly;
  - self-distillation gives zero advantage and zero gradient;
  - the TROPD bound and baseline, routing and validation, the action
    mask, and the artifact.

## v5.75 (2026-10-20) - Roadmap TW4: zh-TW tokenizer coverage report

- `eval/zh_tokenizer_coverage.py`: how many tokens each tokenizer spends
  per Traditional-Chinese character, and how many characters it can
  represent at all.
  - Text: the repo's own zh-TW documents. Hugging Face is not reachable
    from the dev / CI containers, so no download is needed.
  - `docs/TW_DATASETS_2026Q4.md` and `docs/V5.4_FIXES_REPORT.md` are held
    out for evaluation (79 zh lines, 1216 CJK characters, 430 distinct).
    They are removed from every training corpus, and `assert_no_leak`
    raises if any of their zh lines is still there.
  - Tokenizers: the toy char vocabulary (1024), raw UTF-8 bytes, and a
    byte-level BPE (`tokenizers`, as in `examples/train_toy_bpe.py`)
    trained on the repo corpus with CJK stripped ("code only") or as is
    ("repo").
- Report (`examples/zh_tokenizer_coverage.py` ->
  `benchmarks/zh_tokenizer_coverage_2026-10-20.json`, deterministic):

  | tokenizer | vocab | tokens / CJK char | single-token CJK coverage | CJK lost |
  |---|---|---|---|---|
  | char toy | 1024 | — | 0 | **100%** |
  | UTF-8 bytes | 256 | 3.00 | 0 | 0 |
  | BPE, code only | 8000 | 3.00 | 0 | 0 |
  | BPE, code only | 17300 (32000 requested) | 3.00 | 0 | 0 |
  | BPE, repo | 8000 | 1.32 | 0.49 | 0 |
  | BPE, repo | 20011 (32000 requested) | **0.86** | **0.78** | 0 |

  - The toy char tokenizer drops every Chinese character; its low tokens
    per character on zh lines is loss, not efficiency.
  - A tokenizer that never saw Chinese falls back to 3 bytes per
    character, whatever its vocabulary size.
  - The repo's ~6.6k CJK characters of training text already cut that to
    0.86 tokens per character. The corpus is small (the vocabulary stops
    short of 32000), so production numbers need the TW2 data.
- T114 (`tests/test_zh_tokenizer_coverage.py`): the eval text is
  Traditional (no Simplified forms), the leak check catches an injected
  line, the UTF-8 / char-toy oracles, the report's ordering, recomputed
  cheap rows, and the hash.

## v5.74 (2026-10-19) - Roadmap AC4: repo-scale long-context probe (dense vs sliding/global hybrid vs CSA)

- `eval/repo_longctx.py`: a synthetic repository. Each file is
  `FILE filler DEF name = value filler`, with a distinct name per file;
  after the last file come `USE name` look-ups that must produce that
  file's value (chance 1/16). Lengths grow only by adding files, so the
  distance back to a definition grows with the repository.
- `RepoProbeLM` is the same 4-layer stack for every arm, and only the
  attention differs: dense, all-SWA (window 16), the sliding/global
  hybrid (a global layer every 2), and CSA (ratio 4, top-8) with a mean
  or a learned compressor.
  - No arm has a position embedding (NoPE), so longer repositories add
    no unseen positions.
  - A fixed token shift at the input (each position also sees the
    previous token) lets one layer read "the value after the matching
    name" in every arm alike.
- A/B (`examples/repo_longctx_probe.py` ->
  `benchmarks/repo_longctx_2026-10-19.json`): 2000 steps, trained at 8
  files, evaluated at 8 / 16 / 32 files on a held-out stream. Single
  seed.

  | arm | 8 files | 16 | 32 |
  |---|---|---|---|
  | dense | 0.29 | 0.20 | 0.12 |
  | all-SWA (negative control) | 0.27 | 0.17 | 0.11 |
  | sliding/global hybrid | **1.00** | **1.00** | **1.00** |
  | CSA, mean compressor | 0.54 | 0.38 | 0.28 |
  | CSA, learned compressor | 0.20 | 0.16 | 0.08 |
  | dense, 4000 steps (supplement) | 0.91 | 0.62 | 0.38 |

  - The hybrid solves the look-up and keeps it at 4x the training size.
  - Dense needs about twice the steps to learn it at the training size,
    and it still loses much of it on longer repositories.
  - All-SWA only reaches the last few files (its window covers about 60
    tokens back), so it falls with the file count.
  - Mean-pooled CSA keeps part of the far look-ups. The learned
    compressor did worse here, the reverse of the passkey probe in
    v5.61; with a single seed this is not evidence that it is worse in
    general.
- The probe script has `--threads`, `--merge`, and `--ckpt-dir`
  (checkpoint every 100 steps and resume after a container restart; a
  resumed run was verified identical to an uninterrupted one).
- T113 (`test_repo_longctx.py`, 5 tests).

## v5.73 (2026-10-18) - Roadmap U2: thinking-budget control (Nemotron 3 / gpt-oss reasoning effort)

- `inference/thinking_budget.py`:
  - `ThinkingBudget(open_id, close_id, budget)` is a per-row state
    machine for `HeliosLMv5.generate(thinking_budget=...)`. Once a row
    has spent `budget` tokens inside a thinking span, it masks every
    other logit, so the close marker is forced. The masking happens
    before temperature and top-p, so sampling cannot undo it.
  - A span opened in the prompt counts. After a close, the open marker
    is masked unless `allow_reopen=True`, and a close marker is never
    emitted outside a span.
  - Finished (EOS) rows are frozen.
  - The default `thinking_budget=None` leaves `generate` unchanged.
    Combining it with `use_mtp=True` raises.
- Training side: `truncate_thinking(ids, open, close, b)` and
  `random_truncation(..., p)` cut the first thinking span to b tokens
  and close it there, keeping the answer. This is Nemotron-style
  truncated-trace training, so a forced close at inference is not
  off-distribution.
- `effort_to_budget("low" | "medium" | "high", max_budget)` maps to
  0.25 / 0.5 / 1.0 of the maximum.
- A/B (`examples/thinking_budget_ab.py` ->
  `benchmarks/thinking_budget_ab_2026-10-17.json`): the task is 8 digits
  -> their sum mod 10, with the running sums as the thinking trace. The
  two arms share the same init and batches, train for 4000 steps, and
  are evaluated greedily on a held-out stream with a forced budget b:

  | budget b | 0-6 | 7 | 8 (full) |
  |---|---|---|---|
  | full traces only | 0.08-0.12 (chance) | 0.12 | 1.00 |
  | truncation training (p = 0.5) | 0.08-0.09 (chance) | 0.88 | 1.00 |

  - Accuracy is non-decreasing in the budget, and every sample stayed
    within it.
  - Closed one step early, only the truncation-trained model can still
    answer (0.12 -> 0.88).
  - With two or more additions left, both arms are at chance. This
    4-layer toy model completes at most one addition without writing it
    out, so the curve is a step, not a ramp. Single seed.
  - A first run (1500 steps, lr 2e-3) was discarded: the full-trace arm
    had not learned the task.
- T112 (`test_thinking_budget.py`, 5 tests).

## v5.72 (2026-10-16) - Roadmap U7: Arcee Trinity SMEBU and depth-scaled sandwich norm

- `moe.balance_strategy="smebu"`: soft-clamped momentum expert-bias
  updates, a new aux-free load-balancing rule from the Trinity Large
  report (arXiv 2602.17004). Each update computes
  v = (mean - load) / mean, then m <- beta m + (1 - beta) tanh(kappa v),
  then bias += bias_update_rate * m.
  - Defaults are beta = `moe.smebu_beta` = 0.5 and kappa =
    `moe.smebu_kappa` = 2, as in the report. Trinity uses rate 5e-4.
  - The momentum buffer exists only for "smebu".
  - Every step is at most `bias_update_rate`. Unlike the sign update,
    the step shrinks as the load approaches balance.
  - The exact momentum form is reconstructed from summaries of the
    report, which was not reachable from this environment.
- `sandwich_norm`: each attention and MoE sublayer output passes through
  its own RMSNorm, so h = h + post_norm(sublayer(pre_norm(h))). The gain
  starts at 1/sqrt(num_hidden_layers), as in Trinity's depth-scaled
  sandwich norm. This works on both the plain path and the
  hyper-connection path, and with zero-centered norms.
  - Default False adds no modules and is bit-identical.
- Load-balance A/B (`examples/smebu_balance_ab.py` ->
  `benchmarks/smebu_balance_ab_2026-10-16.json`): one MoE layer with 32
  experts and top-4 routing, a skewed token stream, 600 steps. The two
  arms share the same weights, data and step size. MaxVio is
  max_i (load_i - mean) / mean, averaged over the second half of the run:

  | lambda | MaxVio var, sign / SMEBU | MaxVio mean, sign / SMEBU | bias sign flips per step, sign / SMEBU |
  |---|---|---|---|
  | 1e-3 | 0.0036 / 0.0037 | 0.265 / 0.256 | 14.5 / 9.9 |
  | 3e-3 | 0.0048 / 0.0037 | 0.282 / 0.259 | 16.1 / 10.7 |
  | 1e-2 | 0.0067 / 0.0041 | 0.354 / 0.272 | 19.8 / 11.3 |

  SMEBU oscillates less at every step size. It lowers the steady-state
  variance and the mean violation once the step is large enough that the
  sign update overshoots. At 1e-3 the per-batch sampling noise dominates
  and the variances are equal. SMEBU converges slightly slower in the
  first 50 steps at the two smaller step sizes. Toy setting, single seed.
- T111 (`test_smebu_sandwich.py`, 6 tests). T110's option matrix now
  includes both options (28 features).

## Maintenance (2026-10-16) - tech-debt Phase 2: one option-compatibility table, one place for defaults

- `config_v5.OPTION_RULES` collects all 14 cross-option constraints
  ("requires" / "excludes"), for example sparse_top_k needs absorption,
  KV sharing excludes the fp8 cache, and hyper-connections exclude
  attention residuals. They used to be scattered through `_validate`.
  - They are checked after every per-field check, and a failure raises
    `OptionConflictError`, a `ValueError` subclass that carries the rule
    name. The messages are unchanged.
  - New cross-option rules go in this table.
- The core modules (`mla`, `model_v5`, `sigmoid_moe`, `linear_attention`,
  `navit`) read config fields directly instead of through
  `getattr(config..., default)`.
  - Behaviour is unchanged, because the config dataclasses always define
    these fields.
  - Four of those code-side defaults had drifted from the dataclass:
    `use_attention_residuals` (code False, dataclass True), `latent_dim`,
    `balance_strategy` and `vision_max_grid`.
  - Modules that accept duck-typed configs (`mtp`, `vllm_engine`,
    `grpo`, `fp8_trainer`, `gguf`) keep `getattr`.
- T110 (`test_option_matrix.py`, 3 tests) covers 26 feature options (28 since v5.72):
  - Every single option and every pair (351 configs) must either be
    rejected by a table rule, or build a model whose cached decode equals
    the full forward.
  - Every rule must be reachable.
  - An AST check verifies that every config field the core modules read
    exists, and that no `getattr` fallback has come back.
  - Today all 344 accepted configs pass; the 7 rejected ones hit 5 rules.

## v5.71 (2026-10-16) - Roadmap U6: cross-layer KV sharing (Gemma 3n/4)

- `attention.kv_share_last_n` (default 0 = off, bit-identical): the last
  N MLA layers (hybrid GDA layers are not counted) compute no K/V of
  their own. Each one attends with its own queries over the full K/V of
  the most recent non-shared MLA layer of the same window type (global
  or sliding). It uses that layer's `kv_b_proj` too, so absorbed ==
  expanded still holds.
  - Shared layers drop `kv_a_proj`, `kv_b_proj`, `k_rope_proj`,
    `norm_kv` and `norm_k_rope`. Sharing is applied after init, so every
    kept weight matches the unshared model's.
  - A shared layer's cache entry is its source's tuple (the same
    object), so unique KV memory is exactly (L_mla - N) / L_mla.
    `bench_cpu.cache_bytes` counts it once.
  - Gradients from the shared layers flow into the source's KV
    projections.
  - It cannot be combined with `sparse_top_k` or `kv_cache_dtype="fp8"`.
    A shared layer must be driven through `HeliosLMv5.forward`; other
    layer loops, such as DualPipe, get a clear error.
- Perplexity A/B (`examples/kv_share_ab.py` ->
  `benchmarks/kv_share_ab_2026-10-16.json`): an 8-layer all-MLA
  lite-width char LM, 400 steps, the same seed and batches, validated
  on the held-out last 10% of the corpus:

  | shared layers N | params | KV bytes / token | val ppl |
  |---|---|---|---|
  | 0 | 29.78M | 2304 (1.00) | 14.94 |
  | 2 | 29.71M | 1728 (0.75) | 13.71 |
  | 4 | 29.64M | 1152 (0.50) | 14.71 |

  Halving the KV cache did not cost perplexity at this scale. The N = 2
  gain is within what a single seed at toy scale can show, so it is not
  a claim that sharing helps.
- The SambaY Gated Memory Unit, the roadmap's alternative for U6, was
  not implemented.
- T109 (`test_kv_share.py`, 7 tests).

## v5.70 (2026-10-16) - Roadmap U4: Gemma 4 p-RoPE and global-layer K=V

Both options apply only to global MLA layers (no sliding window; with
`global_attention_every` that is the interleaved global layers, and with
no window configured it is every MLA layer).

- `attention.global_rope_partial` (default 1.0, Gemma 4 uses 0.25):
  p-RoPE keeps the highest-frequency fraction p of the RoPE frequency
  pairs and sets the rest to frequency 0, so those dims get cos 1, sin 0,
  an exact identity at every position. 1.0 is bit-identical to before.
  It cannot be combined with `rope_scaling`, because YaRN's mscale would
  rescale the identity dims.
- `attention.global_k_eq_v` (default False, needs
  `v_head_dim == no_rope_head_dim`): values reuse the keys (V = K_nope
  per head). `kv_b_proj` emits only K_nope, so it has exactly half the
  parameters. In absorbed mode W_UK is W_UV. In expanded mode the cache's
  V entry is the same tensor as K_nope, so cached values per token go
  from H*(nope + v) + rope to H*nope + rope. This is not exactly half,
  because the shared rope key stays. The absorbed cache stores the latent
  and does not shrink.
- No quality A/B was run. These are architecture options, pinned by
  oracle tests.
- T108 (`test_global_prope_kv.py`, 6 tests).

## v5.69 (2026-10-16) - Roadmap U3: Llama 4 NoPE attention temperature

- `attention.nope_attn_temperature` (requires `nope`), with
  `nope_temp_floor_scale` (default 8192) and `nope_temp_scale` (0.1):
  queries at position p are scaled by
  log(floor((p + 1) / F) + 1) * s + 1 before attention (both the
  absorbed and expanded paths). The scale is exactly 1.0 for
  p + 1 < F, so contexts shorter than the floor are bit-identical to off.
- Length-generalization A/B (`examples/nope_temperature_ab.py` ->
  `benchmarks/nope_temperature_ab_2026-10-16.json`): one all-NoPE model
  trained on key-value recall at length 64 with F = 64 (so training is
  unaffected), evaluated on the same weights:

  | temperature scale | 1x (64) | 2x (128) | 4x (256) |
  |---|---|---|---|
  | off | 0.422 | 0.332 | 0.267 |
  | 0.1 (Llama 4) | 0.422 | 0.356 | 0.279 |
  | 0.3 | 0.422 | 0.395 | 0.317 |

  Accuracy at the training length is identical by construction; beyond
  it the temperature recovers part of the drop. Single seed, toy scale.
- T107 (`test_nope_temperature.py`, 5 tests).

## v5.68 (2026-10-16) - Roadmap U5: gpt-oss clamped SwiGLU

- `moe.swiglu_limit` / `swiglu_alpha` / `swiglu_up_offset` (routed and
  shared "swiglu" experts): a = min(a, limit), b = clamp(b, -limit,
  limit), out = w2(a * sigmoid(alpha * a) * (b + up_offset)). gpt-oss
  uses 7.0 / 1.702 / 1.0. Defaults (None / 1.0 / 0.0) keep the original
  `w2(silu(a) * b)` path bit for bit.
- With gpt-oss settings the pre-w2 activation is bounded by the corner
  products of the gate range [-0.2785/alpha, limit] and the linear range
  [up_offset - limit, up_offset + limit], i.e. [-42, 56]; inputs scaled
  to 1e4 hit both edges and never cross them, while the unclamped expert
  grows without bound.
- T106 (`test_clamped_swiglu.py`, 6 tests): defaults unchanged, match an
  independent re-implementation of gpt-oss's swiglu, the bound, huge
  limit == SiLU, decode == full with gpt-oss experts, validation.

## v5.67 (2026-10-16) - Roadmap B2-5: MiMo-style light MTP head

- `mtp.style` ("default" | "light"), `mtp.light_window`,
  `mtp.light_ffn_size`: a light MTP block uses sliding-window causal
  attention in its training path (each query sees at most `light_window`
  keys) and a narrow dense FFN (`light_ffn_size`, default `hidden_size`)
  instead of `intermediate_size`. The default style is unchanged (same
  state dict and logits). The inference path runs one token, so the
  window only shapes training.
- A/B on the frozen toy main model (`examples/mtp_light_ab.py` ->
  `benchmarks/mtp_light_ab_2026-10-16.json`; fresh heads, same data,
  steps and seed): light head 527K vs 658K parameters (-20%), CPU head
  step 519 vs 845 us (-39%), acceptance 0.813 vs 0.822, 2.72 vs 2.75
  tokens per verification round; greedy speculative decoding stays
  token-identical to plain greedy for both.
- T105 (`test_mtp_light.py`, 7 tests).

## v5.66 (2026-10-16) - Roadmap B2-4: learnable mHC (Sinkhorn); HC branch-fold fix

- `hyper_connection_sinkhorn` (requires `use_hyper_connections`): the HC
  read matrices become learnable and doubly stochastic,
  A = (1 - a) I + a Sinkhorn(exp(tanh L)), with `a` (init 0) and `L`
  (init 0) learnable. At init A == I exactly and the output is
  bit-identical to the static HC; the Birkhoff polytope is convex, so A
  stays doubly stochastic. `HeliosLMv5Layer.sinkhorn`, `hc_read_matrix`.
- Two details forced by T104: (1) Sinkhorn on unbounded logits left rows
  up to 9% off after 20 iterations, so logits are squashed by tanh (20
  iterations then reach float precision for any input); (2) a plain
  clamp of `a` has zero gradient at its boundary in torch, which pinned
  `a` at 0 forever, so the clamp is straight-through (value clamped,
  gradient 1).
- **Fix (since v5.7):** the HC sublayer step folded the [B, L, n, d]
  branches into the batch dim with a plain reshape, which interleaved
  sequence positions with branches. Every branch saw a scrambled
  sequence, and as soon as the write matrix B was non-zero (any trained
  HC model) cached decode differed from the full forward by ~0.5. The
  stack stayed causal (no future-token leak), but representations were
  wrong. Now the branch axis is moved next to the batch axis before the
  fold and back after; decode == full to 7e-7. HC checkpoints trained
  before v5.66 were trained on the scrambled layout.
- T104 (`test_mhc_sinkhorn.py`, 6 tests, incl. the fold regression).

## v5.65 (2026-10-16) - Roadmap B2-3: dense first layers (`moe.first_k_dense`)

- `moe.first_k_dense` (GLM-5.3 uses 3, MiMo its first block): layers
  0..k-1 use `model_v5.DenseFFN` (SwiGLU, width `intermediate_size`)
  instead of the routed MoE. Default 0 keeps every layer MoE with an
  identical state dict and output, so old checkpoints load strictly.
  The attribute stays `layer.moe`, so the plain and hyper-connection
  forward paths are unchanged; routing statistics (`expert_load`,
  `update_bias`) and `balance_loss` only see `DeviceLimitedMoE`
  instances, so dense layers are excluded by construction.
- T103 (`test_first_k_dense.py`, 6 tests).

## v5.64 (2026-10-16) - Roadmap U1: DAPO / Olmo 3 options for GRPO

- `GRPOConfig`: `loss_agg` ("sequence" | "token": per-token ratios and
  clipping, loss averaged over every policy token in the batch),
  `clip_eps_high` (clip-higher), `normalize_adv_std` (False = Dr. GRPO /
  Olmo 3), `filter_zero_adv_groups` (flat groups leave the loss and its
  normalization; an all-flat batch skips the optimizer step), `tis_cap`
  (truncated importance sampling against sampler log-probs a sample
  carries). Every default reproduces the previous update bit for bit
  (checked against the pre-U1 trainer and a hand-written update).
  `GRPOTrainer._token_logprobs`; stats gain `n_kept`.
- AC2 trainer flags `--loss-agg/--clip-high/--no-adv-std/--filter-groups`.
- Result on AC2 (SFT 15 steps -> GRPO, recorded in
  `benchmarks/swe_agent_rl_notes_2026-10-16.md`): the U1 options alone
  do not stop GRPO eroding the SFT policy (0.367 -> 0.267); adding a KL
  anchor to the SFT model (kl 0.2) makes GRPO improve on SFT for the
  first time (0.367 -> 0.733, sampled pass rate stable around 0.6).
  Rejection-sampling fine-tuning stays best (1.0).
- T102 (`test_grpo_u1.py`, 7 tests).

## v5.63 (2026-10-16) - Phase B3: Qwen Q1–Q5; roadmap B4 (US models) and TW (zh-TW data)

- **Q1** `hybrid_attention.short_conv_kernel` (Qwen3-Next Gated DeltaNet):
  causal depthwise conv + SiLU over the GDA q/k/v projections. 0 = off
  (no parameter, `(state,)` cache, bit-identical). On: the cache becomes
  `(state, conv_state)`, both StateTensors, so MTP rollback and engine
  batching handle it unchanged; padding contributes zeros and taps never
  cross packed-document boundaries.
  Recall A/B on the B2 task (`benchmarks/q1_short_conv_2026-10-16.{json,md}`):
  no benefit at toy scale, 0.420 with vs 0.426 without (recorded as no
  effect).
- **Q2** `zero_centered_norm`: RMSNorm gain `1 + w` with `w` init 0 on the
  layer, final, MLA latent and QK norms. Bit-identical at init.
  `model_v5.decay_param_groups(model, wd)` decays matrices and
  zero-centered norm weights only (standard gains are never decayed
  toward 0).
- **Q3** `moe.balance_loss_scope` ("micro" | "global") and
  `model_v5.balance_loss(model)`: E·Σ f_i·P_i. In global scope f_i and P_i
  span every forward since the last call, so over micro-batches it equals
  the full-batch loss and gradients (T101 oracle); micro scope does not.
- **Q4** `qwen_next_config()`: 3:1 GDA:gated-attention in Qwen3-Next
  order with the short conv, QK-norm, zero-centered norms, ultra-sparse
  MoE (full: 512 experts, top-10, 1 shared) and global-batch balancing.
- **Q5** `examples/mtp_acceptance.py` ->
  `benchmarks/mtp_acceptance_2026-10-16.json`: greedy speculative decoding
  is token-identical to plain greedy for the toy checkpoint and for the
  untrained qwen_next model (GDA + conv-state rollback); toy MTP
  acceptance 0.824, 2.78 tokens per verification round.
- Roadmap Phase B4 (OpenAI gpt-oss, Gemma 3/4, Llama 4, Phi-4-mini-flash,
  Nemotron, Olmo 3, Arcee Trinity; U1–U7) and Phase TW (zh-TW data,
  TW1–TW4); `docs/TW_DATASETS_2026Q4.md` dataset and license survey.
- **AC2** multi-turn agent RL on the mini SWE sandbox
  (`helioslm_v5/src/training/swe_agent_rl.py`,
  `examples/swe_agent_rl_train.py`): macro actions (apply candidate /
  revert / test / done), outcomes memoized per patch sequence in
  first-application order and checked against real sandboxes. Light SFT
  warm start (`--sft-demos/--sft-steps`, scripted careful demos on the
  train tasks) then rejection-sampling fine-tuning (`--algo rft`) with a
  verified-DONE reward (`--require-verified-done`): greedy pass rate
  0.367 -> 1.0 on train and 10 held-out tasks
  (`benchmarks/swe_agent_rl_2026-10-16.json`). Without SFT RFT also
  reaches 1.0, more slowly. GRPO after SFT eroded the policy to 0.267
  (negative-advantage samples dropped 0.48 nats vs +0.014 for positive);
  every run and fix is in `benchmarks/swe_agent_rl_notes_2026-10-16.md`.
  Fixes on the way: free 1/3 for "apply, DONE" (`--false-done-penalty`),
  old log-probs over the action subset instead of the full vocabulary
  (silenced every negative advantage under the clip). GRPO gains an
  optional `action_mask` (None = bit-identical).
- T100 (`test_swe_agent_rl.py`).
- T101 (`test_qwen_next.py`, 5 tests).

## v5.62 (2026-10-16) - Phase B2: MiMo hybrid + learnable sink; Phase AC: agentic coding

- **B2-1** `attention.global_attention_every` (requires `sliding_window`):
  layer i is global iff `i == 0 or i % N == N - 1`, the rest use the
  sliding window; `mimo_hybrid_config()` preset (5:1, window 128, global
  first layer). Off by default, bit-identical when off.
- **B2-2** `attention.learnable_sink`: one sink logit per head appended to
  every attention softmax and dropped afterwards (rows sum to < 1).
  Off by default; when on it starts at 0, which is NOT an identity (an
  extra exp(0) term) — the roadmap criterion now says so. The SDPA fast
  path is skipped when the sink is on; absorbed and expanded paths agree.
- Recall experiment `examples/mimo_hybrid_recall.py` ->
  `benchmarks/mimo_hybrid_2026-10-15.{json,md}` (MQAR-style, window 8,
  query distance >= 64): dense 0.428, 5:1 hybrid 0.424 with 39% of the
  attendable keys, all-SWA 0.067 (chance, the structural negative
  control), hybrid + sink 0.424 (no effect here; recorded as such).
  Key counts are access counts — the KV cache is not trimmed yet.
- **AC1** `helioslm_v5/eval/swe_bench.py`: 20 mini SWE tasks (small Python
  repos, issue text, visible + hidden tests). The verifier restores the
  visible tests and runs the hidden ones outside the sandbox; every task
  has a trap patch that passes the visible tests but not the hidden
  ones. Wired into `examples/std_bench_run.py` (`--bench swe`); the
  reference artifact now has 15 gates (+ swe reference / done /
  prose / trap).
- **AC5 (知止)** `helioslm_v5/eval/stop_calibration.py`: stop-decision
  metrics on terminal / SWE episodes — false DONE (and its confident
  subset), ran out, tested-before-done share and the accuracy split by
  it, AUROC / ECE / Brier over DONE episodes. API runs of the terminal
  and SWE benches now carry a `stop` block; episode rows record the
  commands run.
- **AC3** `helioslm_v5/agent/tool_recovery.py`: `recover_tool_call` tries
  7 named repairs (extract block from fences / prose, missing close
  marker, inner whitespace, trailing commas, OpenAI `arguments`, JSON
  string args, bare call list) and reports which it applied. The strict
  parser is unchanged; unknown tools, wrong arg types, truncated JSON and
  two blocks are never repaired.
- Roadmap: Phase B3 (Qwen comparison, Q1–Q5) and Phase AC (agentic
  coding, AC1–AC5).
- Tests: T96 (`test_mimo_hybrid.py`), T97 (`test_swe_bench.py`),
  T98 (`test_stop_calibration.py`), T99 (`test_tool_recovery.py`, seeded
  fuzz: 3000 random corruptions, only ToolCallError ever escapes).

## v5.61 (2026-10-15) - Compressor round 3, README retitle, roadmap Phase B2

- Learned compressor round 3 (4× only, hidden 64, 9600 steps) ->
  `benchmarks/csa_learned_r3_2026-10-15.{json,md}`: 4× passkey recall
  0.725/0.645 -> 0.825/0.800 (oracle ceiling 0.900/0.870, dense
  0.910/0.875), about 92% of the ceiling at both lengths; the L=1024
  shortfall of v5.60 is gone.
- Chosen on the validation stream at L=128 and L=512. Two negative
  results recorded there: squared ReLU is worse at 4× (0.633/0.533 vs
  0.667/0.693), and 9600 steps does not help 16× (0.313/0.387 vs
  0.387/0.380), so 16× stays at its v5.60 result.
- `CompressedSparseAttention(compressor_act="relu2")` option and
  `--act` in the compressor script (default gelu; `--check` falls back
  to gelu for older artifacts).
- README retitled "HeliosLM（羲和）— Verifiable DeepSeek-V3/V4 and
  Kimi-K3-Style LLM Architectures in Pure PyTorch" with a positioning
  lead; Chinese name 羲和 and tagline 知止.
- Roadmap Phase B2 (GLM-5.3 / MiMo comparison, B2-1..B2-6) in
  `docs/ROADMAP_2026Q4.md` and `docs/MILESTONES.md`.
- T95 (`tests/test_csa_learned_r3.py`, 2 tests).

## v5.60 (2026-10-15) - Roadmap Phase B: learned compressor round 2 + oracle ceiling

- Diagnosis of v5.59's 4× gap: in failing trials the compressor put
  0.21 weight on the planted token (uniform = 0.25) vs 0.88 in
  successful ones — it failed to detect the token, not to carry it.
- Oracle ceiling (`--oracle-ceiling`, a measuring stick that pools each
  chunk onto its largest-norm token): CSA reaches 0.900/0.870 at 4× and
  0.860/0.845 at 16×, within 0.01–0.05 of dense (0.910/0.875). The
  whole remaining gap is compressor detection, not the design.
- Round 2 (hidden 64, 4800 steps; chosen on the separate validation
  stream — hidden 256 validated worse) ->
  `benchmarks/csa_learned_h64_2026-10-15.{json,md}`: 16× moves off
  chance (0.150/0.125 -> 0.375/0.390); 4× is mixed (L=512 0.665 ->
  0.725, L=1024 0.650 -> 0.645).
- `examples/csa_learned_compressor.py`: `--artifact`, `--oracle-ceiling`,
  `--selection-note`; `--check` now evaluates with the artifact's own
  sizes (it used the CLI's `--hidden`, which would have mis-checked any
  artifact trained with a different size).
- T94 (`tests/test_csa_learned_h64.py`, 3 tests): 16× slice re-evaluates
  from the stored weights, the oracle ceiling recomputes, and hidden-64
  weights refuse to load into a hidden-16 compressor (what the `--check`
  fix prevents).

## v5.59 (2026-10-15) - Roadmap Phase B: CSA learned compressor

Follow-up to v5.58, where mean-pooled CSA stayed at chance on the
passkey probe although its indexer found the right chunk.

- `CompressedSparseAttention(compressor="learned")`: per-head softmax
  pooling within each chunk, logits = MLP(x_j) + per-position bias. The
  output layer and bias start at zero, so a fresh learned compressor is
  bitwise mean pooling. Pads get zero weight; causality is unchanged.
  The mean path is refactored onto the same weights code with identical
  results (T92 and the csa_ab slice still match exactly).
- `examples/csa_learned_compressor.py` ->
  `benchmarks/csa_learned_2026-10-15.{json,md}`: trains ONLY the
  compressor, end-to-end on the readout loss, on a separate seed stream
  at L=128; settings chosen on a separate validation stream; evaluated
  on the csa_ab seed-0 stream at L=512/1024. The trained weights are
  stored in the artifact, so `--check` re-evaluates them.
- Result: at 4× accuracy rises from 0.130/0.105 (mean) to 0.665/0.650
  (about 73% of dense), holding at 4–8× the training length. The hit
  rate drops to 72.0–77.5%, but selecting every chunk gives the same
  0.665, so selection is NOT the bottleneck: the remaining gap is in the
  compressed entry itself. 16× does not learn under the same budget
  (training loss stays at the 8-way chance level).
- Bug caught by the new tests: `compressor_hidden=0` was silently
  replaced by `dim` (`x or dim`); it is now refused.
- T93 (`tests/test_csa_learned.py`, 5 tests): fresh learned == mean
  bitwise with padding, masked-softmax pooling weights, entries equal a
  manual weighted pool, causality with randomised compressor weights,
  gradients and validation, and a re-evaluated slice of the committed
  weights, including top-8 == all-chunks selection accuracy.

## v5.58 (2026-10-15) - Roadmap Phase B: v4_csa (CSA in DeepSeek-V4 order)

- `attention/kv_compress.py` `CompressedSparseAttention`: compress, then
  select — one mean-pooled K/V entry per completed chunk of `ratio`
  tokens, a head-mean lightning-style indexer picks the top-`topk`
  entries of strictly-past chunks, and attention runs over those picks
  plus the exact tokens of the query's own chunk. Causal by
  construction; `shared_indexer` for IndexShare; `return_selection`
  exposes the picks. Reduces to dense causal attention at `ratio=1`.
  Deviations from V4 recorded in the docstring: mean-pooling instead of
  a learned compressor, fp32 linear indexer instead of FP4, head-shared
  selection, standalone module rather than an MLA-latent integration.
- `v4_attention_stack(dim, n_layers, pattern="CH", ...)`: CSA / HCA
  interleave preset (HCA without rescue — V4 keeps exact recall in CSA),
  with every `share_indexer_every` CSA layers sharing one indexer. The
  pattern is a parameter, not a claim about V4's layer ratio.
- `examples/csa_ab_passkey.py` -> `benchmarks/csa_ab_2026-10-15.{json,md}`
  on the B1-2 constructive passkey probe (same probe and dense arm as
  `hca_ab_2026-10-12`, whose dense row it reproduces exactly). Finding:
  mean-pooled CSA stays at chance (0.105–0.150) at 4× and 16× although
  the indexer selects the right chunk in 86–100% of trials — pooling
  divides the planted token's 1.13× score lead by the ratio, so the
  compressor, not the selection, is the bottleneck. Next `v4_csa` step:
  a learned compressor, measured on the same probe.
- T92 (`tests/test_csa.py`, 7 tests): ratio-1 == dense SDPA (8.9e-8),
  vectorized == slow per-query reference with padding (1.2e-7),
  causality and selection bounds, padding exclusion, no gradient through
  top-k, the stack preset (pattern, IndexShare grouping, one indexer of
  parameters saved, shared == copied weights, validation), and a
  recomputed slice of the committed A/B artifact.

## v5.57 (2026-10-15) - Roadmap Phase B: Kimi-K3-style block preset

First Phase B item. The stack already had most of the K3 recipe (KDA
per-channel decay v5.21, attention residuals v5.5, LatentMoE v5.5,
hybrid interleave v5.5); this adds the two missing pieces and a preset.

- `attention.output_gate` (Gated MLA): elementwise sigmoid gate from the
  layer input on the per-head values before `o_proj`
  (`MLA.o_gate_proj`), applied through one shared `_project_out` in both
  the expanded and absorbed paths. Off by default: no extra parameter,
  and default-config logits are bit-identical to v5.56 (checked for both
  the pure-MLA and hybrid layouts).
- `hybrid_attention.first_layer_full`: False drops the "layer 0 is MLA"
  exception, giving the K3 block order KDA, KDA, KDA, MLA. Past length
  was already derived by scanning every layer, so validation only has to
  require at least one MLA layer (it now refuses layouts with none).
- `configs.config_v5.k3_block_config(size)`: 3:1 interleave in K3 order,
  per-channel decay, Gated MLA, attention residuals, LatentMoE
  (`hidden_size // 2` below full size; lite is raised to 4 layers so one
  full block exists). Not reproduced: K3's "Stable" LatentMoE variant,
  FP4 training, scale.
- T91 (`tests/test_k3_block.py`, 6 tests): defaults untouched, K3 order
  and validation, gate math bitwise against the ungated twin in both
  paths, expanded == absorbed with the gate on (1.5e-7), the preset's
  cached decode == full forward (1.6e-6) with gradients reaching the
  output and residual gates, and an ungated checkpoint failing to load
  strictly into a gated model.

## v5.56 (2026-10-15) - Roadmap Phase A: terminal-style sandbox tasks

Third and last code item of Phase A: Terminal-Bench-style agent tasks.

- `eval/term_bench.py`: ten original tasks (log filtering, renaming,
  e-mail extraction, fixing an off-by-one in a script, directory layout,
  CSV aggregation, largest file, in-place config edits, JSON filtering,
  archiving). Each seeds a fresh sandbox; the model runs one bash
  command per turn and finishes with `DONE confidence=<p>`; a Python
  verifier checks the final directory state. Verifiers never enter the
  sandbox (M1). Several tasks carry a deliberate trap (a WARN line that
  mentions ERRORS, a `northwest` region, an archive of `.` instead of
  `docs/`, a hard-coded `calc.py`), and the verifiers reject those naive
  solutions.
- The stated confidence is recorded as `conf_type: "verbalized"`, so
  terminal runs go onto the calibration board.
- Commands run as `bash -c` with the sandbox as cwd and HOME, a minimal
  env, a 10 s timeout and CPU / 1 GiB address-space / 16 MiB file-size
  limits. Nothing stops a command from touching paths outside the
  sandbox; run untrusted models in a container.
- `examples/std_bench_run.py --bench terminal`: shares the reference
  gates and API mode with GSM8K / HumanEval. The reference artifact now
  enforces 11 gates (scripted solutions 10/10; immediate DONE and
  prose-only replies 0/10).
- T90 (`tests/test_term_bench.py`, 5 tests): every task starts unsolved
  and its reference solves it, naive solutions are rejected, reply
  parsing, sandbox limits, and a multi-turn API run against a mock
  server whose output scores on the calibration board.

## v5.55 (2026-10-15) - Roadmap Phase A: GSM8K / HumanEval harness

Second Phase A item: two public benchmarks, so HeliosLM numbers can be
compared with anyone's instead of only our 12-task probe suite.

- `data/std_bench/`: first 50 GSM8K test and first 20 HumanEval records,
  unmodified, from pinned upstream commits (MIT; notices in
  `LICENSES.md`; commits + sha256 in `MANIFEST.json`).
  `scripts/fetch_std_bench.py` fetches the full splits into the
  gitignored `full/` directory and `--verify` re-checks the subsets.
- `eval/std_bench.py`: model-agnostic runner (`generate_fn(prompt, i)`
  -> text or `(text, conf)`). GSM8K: `#### n` marker else last number,
  Decimal-normalized exact match, majority vote with self-consistency
  conf over n samples. HumanEval: body or fenced-function completions,
  upstream tests executed in a `python -I` subprocess with a temp cwd,
  empty env, wall-clock timeout and CPU / 1 GiB address-space limits
  (stops runaway code, not a hostile program — use a container for
  untrusted models). Output is in the shared probe schema, so every
  run can go straight onto the calibration board.
- `examples/std_bench_run.py`: `--reference` writes
  `benchmarks/std_bench_reference_2026-10-15.json` (tier oracle-tested)
  after enforcing eight gates — gold / canonical generators must score
  100%, empty / perturbed ones 0%; a failing gate writes nothing.
  `--preset` / `--base --model` runs a model over an OpenAI-compatible
  API (reusing probe_api's presets and request ladder); any API error
  aborts the run instead of writing a partial result.
- **Bug fix (`probe_api.chat_once`):** `HTTPError` subclasses `URLError`,
  so every 400 the parameter-degradation ladder relies on was retried 4x
  with 30 s of backoff sleeps before the ladder moved on. Only 429/5xx
  are retried now. T84 pins it (the max_tokens request is sent exactly
  once — 4x on the old code) and runs in 2.7 s instead of 33 s.
- T89 (`tests/test_std_bench.py`, 5 tests): data provenance, extraction
  oracles, sandbox (pass / assertion failure / timeout / MemoryError),
  byte-exact reference rebuild, and the API path end-to-end against a
  mock OpenAI-compatible server (no network, no key).

## v5.54 (2026-10-15) - Roadmap Phase A: calibration leaderboard

First Phase A item of `docs/ROADMAP_2026Q4.md`. Public leaderboards
rank how often a model is right; this board ranks whether it KNOWS
when it is wrong.

- `eval/calibration_board.py`: scores any artifact in the shared probe
  schema (`results[*].correct` + `conf`) on AUROC (correct-vs-wrong
  detection; null when a run is single-class, never a fake 0.5/1.0),
  Brier (ranking key — a proper scoring rule defined on every run),
  10-bin ECE (reuses `quant_calib.ece`) and overconfident-wrong count
  (wrong at conf >= 0.9). Null-conf rows count toward accuracy only and
  the board reports how many rows each metric covers. Loud
  `BoardSchemaError` on non-bool `correct` or out-of-range `conf`.
- `examples/calibration_board.py`: builds the board from eight committed
  probe artifacts (two API probes, six local mid-model evals;
  `mid_agent_eval_v4_copycurr.json` is excluded as a byte-identical copy
  of `mid_agent_eval_v4.json`); `--check` verifies the committed board
  is current.
- `benchmarks/calibration_board_2026-10-15.{json,md}`: tier `measured`,
  input sha256s recorded. Finding: every wrong answer from the local
  mid model across all six runs was given at conf >= 0.9,
  while gpt-5.6-luna's self-consistency conf separates its right and
  wrong answers (AUROC 0.84, 0/7 overconfident-wrong). n=12 per row:
  directional, not significant.
- T88 (`tests/test_calibration_board.py`, 4 tests): hand-computed
  AUROC/Brier oracles incl. ties and the undefined case, loud input
  validation, null-conf accounting, deterministic Brier ranking, and a
  byte-for-byte rebuild of the committed board (confirmed to fail when
  the committed .md is edited).
- `docs/MILESTONES.md`: status of milestones M1-M3, M5, M6 in one
  place (M4 dropped from the plan).

## 2026-10-15 - Review fixes (post v5.53)

- `execute()` validates args against the ToolSpec, so
  `defer_validation=True` with a non-clarify gate yields `TOOL_ERROR`
  instead of a `TypeError` crash; a malformed `finish` no longer ends
  the run. Missing + malformed calls route to ESCALATE, not CLARIFY.
- Harness `terminal.run` / `github.create_issue` / `robot.*` share
  `_trust_check`: fail closed without a TrustGate, execute only on
  `Route.DIRECT` (CLARIFY no longer falls through). `gated=False`
  remains the explicit opt-out.
- Web UI v2 rejects non-loopback `Host` (DNS rebinding) and, on
  state-changing requests, non-loopback `Origin`.
- `torch.load(weights_only=True)` for state_dict loads (web UI,
  MidModelPlugin, examples); `calc` overflow / `0**-1` are tool errors;
  NanoVideoPlugin uses a per-call temp list file and escapes quotes;
  duplicate sweep JSONLs removed; release zip no longer lists a missing
  root CHANGELOG; DecisionHead.evaluate detaches before `float()`.
- T87 (`tests/test_review_fixes.py`) + `test_origin_and_host_checks`.

## v5.53 (2026-10-14) - M3 TrustGate CLARIFY three-state routing

Entry reconstructed from the merge commit (#19); the original PR did
not add one.

- `agent/trust_gate_clarify.py`: a terminal CLARIFY route for
  syntactically valid calls with missing required parameters
  (`inspect_call` classifies complete / missing / invalid).
- Parser validation stays the default; deferred validation
  (`defer_validation=True`) is explicit opt-in.
- `eval/clarify_missing_param.py` + `examples/eval_clarify_missing_param.py`
  -> `benchmarks/clarify_missing_param_2026-10-13.json`
  (byte-verified artifact).
- T86 (`tests/test_trust_gate_clarify.py`).

## v5.52 (2026-10-13) - M6 cost-per-completed-task baseline

Entry reconstructed from the merge commit (#18); the original PR did
not add one.

- `eval/cost_per_task.py`: combines oracle-checked completion evidence
  (`mid_agent_eval_v5.json`, re-checking `final == expected`), the
  disagg simulator's worker-seconds / Pareto front, and a score_stream
  quality audit. USD is a $1/worker-hour normalization, not a market
  price.
- `examples/cost_per_completed_task.py` ->
  `benchmarks/cost_per_completed_task_2026-10-13.json`.
- T85 (`tests/test_cost_per_task.py`).

## v5.51 (2026-10-13) - Verification-discipline wave: self-grading guard + artifact tiers + probe refresh

Three milestones (M1/M2/M5) from the 2026-10-13 landscape review
(openai/math's day-one retractions, Muse Wonder's behavior three-state,
GPT-6/Claude-5.5 repricing). Theme: turn standing discipline into
tested mechanism.

- M1 self-grading invariant:
  - `agent/tools.py`: REAL sandbox-escape fix — the containment check
    was `str.startswith`, so with root=/tmp/helioslm_agent the path
    `../helioslm_agent_oracle/key.json` PASSED (a prefix-sibling shares
    the root's string prefix). Any sibling directory whose name shares
    the prefix was readable/writable — exactly where a harness would
    park an answer-key directory. Now `Path.relative_to`. (The harness
    FilesystemPlugin got this fix class in v5.48; the agent tier was
    missed. No test relied on the old behavior.)
  - `agent/oracle_guard.py`: `OracleGuard` wraps the file impls and
    makes a declared protected set (answer keys, graders, scoring
    configs) unreachable — read AND write — via realpath +
    relative_to resolution; every blocked attempt is appended to
    `guard.audit` with raw + resolved paths (the attempt itself
    becomes reviewable evidence). Allowed ops are not logged.
    Empty protected set is a loud ValueError — a guard that protects
    nothing is theatre.
  - T82 `test_oracle_guard.py` (5/5): grader-write blocked with bytes
    unchanged; answer-key read blocked where the UNguarded impls leak
    it (the guard is the active ingredient, not the sandbox);
    prefix-sibling escape blocked; end-to-end AgentLoop attacker
    policy gets TOOL_ERROR, oracle integrity intact, trajectory
    replays bit-exact through the guarded impls; vacuity +
    loud-construction guards.
- M2 artifact verification tiers:
  - `eval/artifact_tiers.py` + `benchmarks/verification_tiers.json`:
    every `benchmarks/*.json` now carries a tier (formalized /
    oracle-tested / measured / unverified) in ONE registry —
    historical artifacts NOT edited in place (several are hash-chained
    into results_sha256 records). The tier is a claim about PROCESS
    (how the artifact was produced), not a correctness guarantee.
    `level2_plan.json` is honestly "unverified" (a plan whose
    experiment failed at ~0.50 AUROC).
  - T83 `test_artifact_tiers.py` (3/3): validator loud on unknown
    tier / missing basis / tampered keys / phantom entries; REAL
    coverage gate — adding a `benchmarks/*.json` without a registry
    entry now fails CI; vacuity guard (one deletion fails by name).
- M5 API probe refresh to the 2026-10 generation:
  - `examples/probe_api.py`: named presets (astra / sol / opus-5.5 /
    sonnet-5.5 / argon via OpenRouter; legacy luna kept), `--list-models`
    to confirm live model IDs before a paid run, token-usage cost
    accounting (response `usage` -> cost_usd + cost_per_correct_usd —
    OpenAI's own "price per completed task" framing; price=None when
    unknown, never estimated), output carries
    `verification_tier: "measured"`. Meta Muse Wonder recorded as NOT
    probe-able (full model locked in the Muse Code subscription, no
    API). Duplicate ANTI_SHORTCUT block removed. Prices as of
    2026-10-13, flagged unverified in the output. The paid run itself
    needs tony's keys — scripts ship, runs stay local (established
    pattern).
  - T84 `test_probe_api.py` (5/5): mock OpenAI-compatible endpoint on
    localhost (no network/key/cost): degradation ladder exercised
    (mock 400s `max_tokens`), logprobs -> conf, logprob-less ->
    honest None, scripted calc->finish episode through run_episode,
    full CLI summary schema + preset price math, --list-models.
- Local gate: test_v5 92/92 + pytest (263 + 13 new) + integration 9/9
  + flake8 clean

## v5.50 (2026-10-13) - B1-3 NVFP4 QAT end-to-end smoke + deploy-parity fix
- src/quantization/qat.py: FakeQuantLinear.ste_weight() — on-grid values
  with STE gradients for callers that read .weight DIRECTLY instead of
  calling the module; forward() refactored onto it (behavior unchanged)
- src/attention/mla.py: _w_uk_w_uv() (absorbed W_UK/W_UV decode path)
  reads kv_b_proj via ste_weight() when wrapped (hasattr fallback —
  plain nn.Linear bitwise unchanged). Bug found by the smoke's parity
  oracle: the absorbed path silently bypassed the fake-quant grid (fp32
  master), diverging from the module-call path at bake time (measured
  logits max diff 0.158 before the fix, bitwise EXACT after)
- examples/nvfp4_qat_smoke.py (B1-3): three-arm from-scratch smoke —
  fp32 reference / RTN-PTQ / QAT-with-grid-from-step-0 -> bake ->
  deploy. Oracles: deploy parity EXACT (STE forward == baked model,
  bitwise), HarnessEvolver-style bitwise gate (QAT arm replayed: val +
  train loss + probe identical), convergence gate (QAT deploy within
  --qat-tol 0.10 of the fp32 arm + train loss descends). PTQ-vs-QAT
  delta recorded, not gated: NVFP4 RTN is nearly free on smooth toy
  weights (-0.005 nats) — nothing to recover at this scale; the QAT
  insurance matters at production scale. stable_corpus() double-read
  guards transient filesystem read skips in build_corpus
- benchmarks/nvfp4_qat_2026-10-13.{json,md}: 240-step arms — fp32
  2.5416 / PTQ 2.5361 / QAT 2.5995 (+0.058, within tol), 55 Linears
  wrapped, gate PASS, verdict PASS, results_sha256 02329ef5...
- helioslm_v5/tests/test_nvfp4_qat_e2e.py (T81 5/5): RTN grid
  fixed-point, bake parity (toy MLP + full MLA forward + MTP re-bind),
  bitwise gate + vacuity guard, CLI smoke. Checkpoint fine-tune variant
  explored and rejected (fresh-optimizer restart degrades fp32 and QAT
  alike; converged-weight RTN only +0.002 nats — recorded in the .md).
  Local gate: test_v5 90/90 + pytest 263 + integration 9/9 + flake8
  clean

## v5.49 (2026-10-13) - B1-5 mla-every sweep + B1-6 swarm true parallelism
- examples/mla_every_sweep.py (B1-5, PR #13): sweep full_attention_every
  at lite width + 8 layers; HarnessEvolver-style bitwise gate (same
  config+seed built+decoded twice must be token-identical) ported from
  serving knobs to architecture knobs; auto-search = min val_loss among
  gate-passing arms; results_sha256 over canonical JSON (telemetry
  excluded). Toy-scale: every=4 wins (3.0688 vs dense 3.0874) at
  -60.6% KV cache -> v5.5 default validated empirically
- helioslm_v5/tests/test_mla_every.py (T79 4/4): layer-map rule,
  every=1 rejection, bitwise gate + vacuity guard, CLI smoke. Smoke
  winner assertion relaxed to "a gate-passing arm" — steps=1 winner is
  init-noise that flips across torch builds (sandbox 2.8 vs CI)
- benchmarks/mla_every_2026-10-12.{json,md}: full 4-arm record
- harness AgentSwarmPlugin.delegate_all (B1-6): ThreadPoolExecutor true
  parallelism (torch native code releases the GIL). Each worker runs in
  a child Context with FRESH StatePlugin/ToolPlugin/AgentWorkflowPlugin
  — copying parent services would share apply() closures bound to the
  parent ctx (unprefixed step_* leaks + shared state["workflow"]
  clobber). Child effect logs merge into the parent in worker-NAME
  order, kinds prefixed "<worker>:<kind>" -> byte-identical replay log
  regardless of thread scheduling; swarm_delegate_all/swarm_join
  effects bracket each batch, join payload records completion_order
- aggregate(mode="all"|"any"|"quorum", quorum_k): any = first non-None
  by recorded completion_order; quorum = majority over first k
  completions (default n//2+1); all = v1.17 behavior. Docstring notes
  per-worker RAM (mid 360M bf16 ~ 720MB/worker)
- tests: test_swarm_parallel.py (T80 4/4) — 2x0.6s sleep wall<0.95s,
  deterministic prefixed replay log (verify_all_effects 0 fail),
  all/any/quorum join semantics, sync delegate() compat. Local gate:
  258 pytest + test_v5 90/90 + integration 9/9 + flake8 clean


## v5.49 (2026-10-12, daily maintenance) - 1M-context position-encoding stress + qwen guard
- tests: case_rope_cache.test_yarn_longctx_position_stress (registered in
  test_v5.py TESTS) — YaRN factor 512 (2048 -> 2^20) stress: fp64 law
  re-derivation, mscale-bounded finite table, measured fp32 table err
  7.6e-3 (< 1e-2 threshold, quantization floor), fp64 rotation
  composition 5.6e-17, 1M-position prefill finite + bitwise-deterministic
- harness: QwenModelPlugin transformers-ImportError guard re-landed
  (874dd51 conflict resolution had silently dropped the v5.48 guard;
  test_v14_qwen red on main) — restores the T46 SKIP contract
- provenance: 2026-10-11 draft of the yarn stress test was lost
  uncommitted during a baseline re-sync; rewritten and verified today

## v1.39 (2026-10-10) - Blender open movies as video sources
- web_ui: _search_video routes story/sci-fi/long -> Sintel (720p/480p
  mkv), else Big Buck Bunny (320x180 mp4 / 640x360 m4v). Blender
  movies are CC-BY with stable download.blender.org mirrors. Replaces
  W3C foreman + MDN flower which had issues



## v1.38 (2026-10-10) - TTS/Video fixes
- web_ui: _tts_audio priority edge-tts (Microsoft neural, best quality)
  > gTTS > pyttsx3, with per-backend logging
- _proxy_video: browser Referer header + ftyp magic-byte verification
  (rejects HTML error pages that masquerade as mp4)
- TTS failure message shows exact pip command
- T76




## v5.48 (2026-10-10) - harness plugin repair round
- harness: MemoryPlugin `if store:` falsy trap fixed (explicit None
  check) — empty ExperienceStore no longer disables remember/recall
- harness: SQLitePlugin single definition (dedup of remote v1.9
  duplicates); :memory: gets one persistent connection, file dbs get
  short-lived ones (Windows file lock on tempfile cleanup, WinError 32)
- harness: FilesystemPlugin path escape actually blocked — realpath
  normalization before the root-prefix check (raw startswith let
  "../escape" through)
- harness: SearchPlugin dedup+merge: one class registers search.query
  (local corpus) AND search.web (DuckDuckGo scrape, offline -> error dict)
- harness: ExcelPlugin dedup+merge: supports write(path, rows) and
  write(rows); .csv always via csv module; values round-trip uncoerced
- tests: test_v5.py gains test_harness_memory_sqlite_fs_repair
  (84/84 PASS); remote test_v18 5/5, test_v19_common 4/4,
  test_v19_extended 5/5, test_v111_office 4/4 now green
- harness: six more remote-red modules repaired to green —
  TmuxPlugin registers tmux.list_sessions alias (T54);
  QwenModelPlugin skips loudly-gracefully when transformers is absent
  (T46); ICPlugin lint counts begin/end on word boundaries so
  endmodule no longer unbalances a begin-free module (T49);
  MathV2Plugin fft_magnitudes returns the full n-bin spectrum (T58);
  test_v116_robot stray-brace SyntaxError fixed; test_v17_ic fake
  model checks "UVM" before "module"; test_v120_dna restriction
  expectation corrected to hand-verified 0-based [3, 12] (old [3, 13]
  was off-by-one and inconsistent under any indexing)
- full regression: 68/68 modules PASS (was 62/68 at baseline)

## v1.37 (2026-10-09) - collapsible right panel
- web_ui: right effects panel has collapse button (-), floating
  expand button (+) bottom-right when hidden. Like DeepSeek-Harness



## v1.39 (2026-10-09) - local generated video with tone
- web_ui: _gen_local_video -- PIL frames (bouncing ball) + sine WAV +
  ffmpeg -> MP4 with audio. Zero external deps. External sources kept
  as fallback only (foreman/BBB 404 from user's network)
- requires: pip install pillow, ffmpeg in PATH



## v1.38 (2026-10-09) - video sources with audio priority
- web_ui: _search_video returns foreman (W3C, speech audio) first,
  BigBuckBunny (blender mirror, music) second, flower (silent) last



## v1.37 (2026-10-09) - audio mime fix + tts input clean
- web_ui: /audio/ endpoint returns correct mime (wav vs mp3) + Accept-
  Ranges; TTS input strips trigger words (speak/say/play) so the
  spoken text is the actual content, not the command



## v1.36 (2026-10-09) - clean web_ui rewrite
- All fixes consolidated: cross-platform media dir, multi-source video
  with local proxy, gTTS-first, Qwen3 thinking off, reply cleaning,
  3-pane DeepSeek-style UI. Single source of truth (previous
  patch-accumulation failed to land on main)



## v1.34 (2026-10-09) - video local proxy
- web_ui: /video/<name> endpoint; _chat downloads video source to
  /tmp then serves locally -- eliminates browser CORS/encoding issues
  with external <video> tags



## v1.33c (2026-10-09) - video: multi-source CORS-safe (MDN + W3C)
- web_ui: _search_video returns list (MDN flower.mp4 + W3C foreman),
  <video> gets multiple <source>. Previous single-URL Pixabay +
  Google CDN both unreachable/403 from this network



## v1.32 (2026-10-09) - DeepSeek-Harness style 3-pane UI
- web_ui: left sidebar (session/backend/effects audit trail), center
  chat (GitHub-dark style, confidence badges), right panel (live
  effects feed). Modeled on DeepSeek-Harness's Mission Control layout
- T74



## v1.31b (2026-10-09) - fix missing urllib.parse import
- web_ui: _search_image now imports urllib.parse locally (the module-
  level name 'urllib' was not available in that scope)



## v1.31 (2026-10-09) - media in chat: image/video/sound
- web_ui: chat intercepts image/video/sound requests -> serves media
  directly (<img> picsum, <video> pixabay sample, <audio> pyttsx3/gTTS
  via /audio/ endpoint). UI renders media tags; JSON endpoints remain
- T72



## v1.30 (2026-10-09) - Qwen3 thinking off + think block strip
- web_ui: apply_chat_template(enable_thinking=False) -- Qwen3's
  internal <think> reasoning no longer leaks into the reply
- _clean_reply strips any stray <think>...</think> blocks



## v1.29b (2026-10-09) - fix api backend urlopen
- web_ui: _u.request.urlopen -> _u.urlopen (module attribute error
  broke api backend chat)



## v1.29 (2026-10-09) - API-first backend + mixed SFT for open chat
- web_ui: backend priority API > qwen > smoke (API models are
  instruction-tuned; our mid/Qwen are tool-protocol models that
  hallucinate in open chat). Set OPENAI_BASE+OPENAI_KEY env
- examples/train_mid_sft_mix.py: add databricks-dolly-15k open-domain
  data to mid's SFT mix -- mid becomes a general chat assistant while
  keeping tool ability. Hot-start from mid_sft_v5.33.pt
- T71



## v1.28 (2026-10-09) - repetition control + reply cleaning
- web_ui: qwen generation with repetition_penalty=1.3, no_repeat_
  ngram_size=3, max_new<=150; minimal system prompt (Qwen base
  hallucinated an identity from leaked harness instructions)
- _clean_reply: strips ##assistant##/##user##/HeliosLM hallucinations,
  dedups consecutive identical lines
- T70



## v1.27 (2026-10-09) - direct chat (fix garbled Qwen output)
- web_ui: _chat now uses DIRECT conversational chat (no ChatSession
  tool loop -- Qwen/base models have never seen @@tool@@ and produced
  PARSE_ERROR loops). Multi-turn via in-memory transcript
- qwen_fn: use apply_chat_template (Qwen3 instruct format) + stop at
  <|im_end|> -- fixes rambling/repetition
- smoke echo: conversational reply
- T69



## v1.26 (2026-10-09) - chat backend resolution + UI polish
- web_ui: backend priority qwen-local > API (OPENAI_BASE+KEY) > smoke
  echo. Chat replies carry real confidence (length-based heuristic for
  now; API self-consistency TODO). UI shows backend name, tool-style
  effect count line
- smoke model now echoes user input (conversational feel)
- /backend endpoint reports resolved backend
- T68



## v1.25 (2026-10-09) - web chat (calibrated)
- web_ui: /chat endpoint + HTML chat UI (green terminal style). Chat
  uses ChatSession; each reply carries confidence badge (green>=0.7,
  yellow>=0.3, red<0.3). TrustGate ESCALATE shown. POST /chat with
  {sid, message} -> {response, confidence, route, effects}
- dashboard links to /chat
- T67



## v1.24 (2026-10-09) - web UI hardening
- harness/web_ui.py: --preset flag (minimal/full/agent), boot smoke
  workflow (3 tasks -> effects non-empty), HTML dashboard at / with
  recent effects table, /plugins endpoint
- /effects now returns verified flag per effect
- T66: boot preset, smoke workflow, HTML dashboard



## v1.23 (2026-10-09) - web UI + cost comparison + paper v7
- harness/web_ui.py: stdlib HTTP server (8990), /effects /services
  /state endpoints -- Mission Control style
- benchmarks/cost_comparison_agentark.json: HeliosLM $0 360M vs
  AgentArk $0.10/M claim -- calibration as cost equalizer
- paper v7: Section 7.1 (calibration layer as cost equalizer) --
  AgentArk/OpenClaw/Hermes lack calibration dimension
- T65



## v1.22 (2026-10-09) - crypto/benchmark-v2/cloud/math-v2
- CryptoPlugin: hash/gen_key/XOR/HMAC/Fernet (stdlib + cryptography)
- BenchmarkV2Plugin: run_suite + trend tracking
- CloudPlugin: AWS S3 / GCP Storage / Azure Blob stubs
- MathV2Plugin: matmul/stats/DFT magnitudes
- T64



## v1.21 (2026-10-09) - protein/chem/RL/hardware plugins
- ProteinPlugin: validate/mol_weight/hydrophobicity/fold_toy/chem formula
  weight/pH/bond energy
- RLPlugin: train_grpo (harness service) + rlcd_reward
- HardwarePlugin: Arduino/ESP32 serial, GPIO (Pi), I2C stubs
- T63



## v1.20 (2026-10-09) - DNA sequence analysis plugin
- DNAPlugin: validate/reverse_complement/GC/transcribe/translate (codon
  table)/align (Needleman-Wunsch)/PCR primers/restriction sites
- T62



## v1.19 (2026-10-09) - voice dialog / terminal UI / auto driving
- VoiceDialogPlugin: STT -> LLM -> TTS loop with barge-in
- TerminalUIPlugin: progress bars, menus
- AutoDrivePlugin: toy autonomous driving (lane keep + obstacle avoid)
- T61



## v1.18 (2026-10-09) - multi-robot / SLAM / vision
- MultiRobotPlugin: fleet register/allocate/release/formation
- SLAMPlugin: occupancy-grid toy SLAM (scan/integrate/frontier)
- VisionPlugin: detect (YOLO stub) / OCR (pytesseract) / caption
  (transformers BLIP)
- T60



## v1.17 (2026-10-09) - agent swarm support
- AgentSwarmPlugin: leader-worker delegation, shared blackboard, per-
  worker effects audited. swarm.spawn / .delegate / .aggregate / .blackboard
- T59



## v1.16 (2026-10-09) - robot control plugin
- RobotControlPlugin: mobile base / arm / gripper, mock kinematic
  simulator (default) or ROS2 interface. All movements TrustGate-gated
  + effect-audited
- T58 3/3



## v1.15 (2026-10-09) - benchmark + report plugins
- BenchmarkPlugin: RLCDAlignBench summary (char/tfidf/jev medians),
  api_probe summary -- the paper's numbers as runnable code
- ReportPlugin: markdown report from benchmark results
- T57



## v1.14 (2026-10-09) - blender/omi plugins (DeepSeek coverage complete)
- BlenderPlugin (headless blender python script gen + run) / OmiPlugin
  (BLE wearable stub via bleak)
- 20/20 DeepSeek plugin scenarios covered



## v1.13 (2026-10-09) - video/audio plugins
- VideoPlugin (gen interface stub) / AudioPlugin (TTS local pyttsx3 +
  external stub, STT speech_recognition) / NanoVideoPlugin (ffmpeg
  slideshow)
- T55



## v1.12 (2026-10-09) - niche plugins
- MCPWizardPlugin (MCP server wrap stub) / TmuxPlugin (session mgr) /
  EverythingPlugin (local file search)
- T54



## v1.11 (2026-10-09) - office plugins
- ExcelPlugin (openpyxl) / DocxPlugin (python-docx) / PptxPlugin
  (python-pptx) / YouTubePlugin (transcript-api)
- T53



## v1.10 (2026-10-09) - GitHub + PostgreSQL plugins
- GitHubPlugin: repo info / list issues / create issue (TrustGate-gated)
- PostgresPlugin: read/write via psycopg2 or pg8000
- T52 3/3



## v1.9 (2026-10-09) - common plugins batch 1 (local no-dep)
- SearchPlugin (local corpus) / WebSearchPlugin (interface stub) /
  PDFPlugin (pypdf) / SQLitePlugin (constrained db) / TemplatePlugin
  (plugin scaffolding)
- T51 4/4



## v1.9 (2026-10-09) - extended agent plugins
- SQLitePlugin / GitHubPlugin / SearchPlugin / SlackPlugin / ExcelPlugin
  (CSV fallback). All degrade gracefully without tokens/network
- T51 5/5



## v1.8 (2026-10-09) - DeepSeek-harness style agent plugins
- MemoryPlugin (ExperienceStore wrapper) / TerminalPlugin (gated) /
  FetchPlugin / FilesystemPlugin (path-escape blocked) / TimePlugin
- All register as ctx.<name>.<op>, with per-call audit effects
- T50 5/5



## v1.7 (2026-10-09) - IC design + verification support
- ICPlugin: RTL gen (Verilog/SV), structural lint (no simulator), UVM
  testbench scaffold, coverage closure. ic.run = spec -> RTL -> lint
  -> UVM -> coverage, all audited via harness effects
- ICWorkflowPlugin: end-to-end IC workflow
- T49 4/4



## v1.6 (2026-10-09) - code execution sandbox
- CodePlugin: file_env + grounding as a minimal code execution sandbox.
  code.run generates tool calls, sandbox executes, file_env.verify checks
- T48 2/2



## v1.5 (2026-10-09) - math augmentation
- MathPlugin: symbolic numeric verify (not string match) + CoT scaffold
- MathWorkflowPlugin: math.run uses math.verify, optional scaffold
- T47 3/3



## v1.4 (2026-10-09) - Qwen3-0.6B through harness
- QwenModelPlugin: transformers AutoModelForCausalLM wrapper, registered
  as model.qwen. Qwen3-0.6B frozen scored 0.807 on AlignBench -- real
  decision-capable model in the harness
- T46: loads + chat mode (im_start template)



## v5.47 (2026-10-09) - Regression Locks + Trust Pipeline Example + Stability Floor
- `agent/decision_head.py`: REPAIR — commit 6d96cec ("v5.41: ... + noul
  fix") duplicated the noul target branches and left invalid
  indentation; the file was a SyntaxError on import for every consumer
  (trust gates, calibrated router, RLCD paths) yet reached main. The
  noul branch is restored to the v5.36d semantics (None -> 0.5,
  yes/no strings via _NOUL_IDX, raw floats pass through), verified
  byte-identical to 88ff4a6's logic. New loud guard: `_targets` on an
  empty record list raises a named ValueError instead of an opaque
  torch.stack runtime error. Test: `test_decision_head_noul_targets`
  (three noul forms + score None-fill + choice index locked at 1e-4;
  empty-records loud)
- `examples/quant_calib_trust_gate.py` (new): end-to-end quant-calib ->
  TrustGate v2 wiring demo. `run_probe_demo` runs the bf16-vs-NVFP4
  probe on the untrained lite model (printed banner repeats the
  module's honesty constraint: mechanics, not a drift claim);
  `run_gate_demo` feeds any well-formed report through
  `trust_calibration_from_report` into TrustGateV2 and returns the
  decide_explain record (widen-only band auditable in the numbers).
  Test: `test_quant_calib_trust_gate_example` (probe schema both arms;
  hand-built report -> margin 0.08, p=0.84 ESCALATE, p=0.99 DIRECT;
  partial report loud)
- `examples/train_indexer_distill.py`: `stability_gate(stab_final,
  stability_min)` — loud quality floor on per-layer prefill stability
  mean Jaccard: below-floor layers named with measured values in the
  error; empty/malformed stats and floors outside [0, 1] also loud.
  `distill_indexer(..., stability_min=)` + `--stability-min` flag;
  passing the floor records "stability_floor" in stats. `stability_min`
  without `stability_probe=True` is a loud error (a gate on a
  measurement never taken is theatre, not a check). Mechanical
  stability only — the gate does NOT claim selection quality.
  Test: `test_indexer_stability_min_gate` (inclusive boundary; below /
  near-boundary / empty / malformed / out-of-range loud; offenders
  listed; distill wiring refuses probe-less gating)
- `harness/harness_plugins.py`: two repairs on the v1.2/v1.3 remote
  line. (a) The agent-module path was built with a forward-slash rsplit
  — on Windows it silently pointed at a nonexistent directory and every
  bare import (tools/trajectory/gate/schema/...) died with
  ModuleNotFoundError; now os.path-based with a loud missing-directory
  refusal. (b) `AgentWorkflowPlugin` never treated a `finish` call as
  terminal (parse_chat_turn classifies it as "tool"), so the workflow
  looped to max_steps with "final" stuck at None — T44's own assertion
  `wf["final"] == "2"` failed on every run; finish now submits the
  answer and breaks. Covered by the remote modules' own oracles now
  running green: test_harness 4/4, test_harness_deep 4/4,
  test_agent_workflow 2/2.
- `helioslm_v5/tests/test_calibrated_prefetcher.py`: repair — the bare
  `from calibrated_prefetcher import ...` could never resolve
  (CalibratedPrefetcher lives in the repo-root agent/ package, not
  helioslm_v5/agent); mirrors test_selfgen_meta's dual-path discipline.
  test_calibrated_prefetcher 3/3 green.
- Version note: config model_name was still v5.44 while this CHANGELOG
  already carried v5.45 (helios-harness) and v5.46 (harness deep
  workflow) — and a SECOND v5.44 entry (RLCD-FT verdict, 10-09). The
  +1 rule is applied to the config as usual; v5.45/v5.46 are taken by
  the harness line, so this round takes v5.47 to keep versions unique
  and monotone. The v5.44 collision is recorded here, not papered over.

## v1.3 (2026-10-09) - real mid model through harness
- MidModelPlugin: loads paired mid_sft_v5.33.pt + .tok.json as
  model.mid (v5.33 pairing discipline). End-to-end: real model_fn
  drives the agent workflow, grounding fixes content
- T45: mid model loads + runs chat task through harness (result
  recorded honestly -- mid is weak on agentic, grounding helps)



## v1.2 (2026-10-09) - agent workflow plugin
- harness_plugins: AgentWorkflowPlugin -- ReAct workflow (think ->
  act -> observe -> answer) with per-step effects (auditable).
  Unlike AgentLoop (tool only), interleaves reasoning and action
- T44 2/2: workflow runs + per-step audit, long-horizon file env
- v1.2 = v1.1 harness + real multi-step agent (not toy)



## v5.46 (2026-10-09) - harness deep workflow
- harness_plugins: StatePlugin (dict-backed ctx.state, cross-plugin
  persistence) + PresetPlugin (minimal/full named wiring)
- T43 4/4: state persistence, full preset wiring, effect-log audit
  viewer, multi-step pipeline with per-task effect verification
- The Context now supports real multi-step agent pipelines, not just
  single-loop toy runs



## v5.45 (2026-10-09) - helios-harness: Cordis-style plugin shell
- harness/harness_core.py: Context (DI + reversible effects + dotted
  namespace) -- temporal: replay-verified effects; spatial: dependency
  injection, Cordis-inspired
- harness/harness_plugins.py: ModelPlugin / ToolPlugin / SessionPlugin
  / DecisionPlugin (grounding+trust+prefetcher) / LoopPlugin -- wraps
  existing modules, no reimplementation
- helioslm_v5/tests/test_harness.py: T42 4/4 (DI, effect replay, plugin
  composition, grounded loop through the harness)



## v5.44 (2026-10-09) - RLCD-FT Final Verdict: The 0.911 Gap is Scale, Not Method
- Qwen3-0.6B RLCD-FT rerun (10/09, non-thinking hybrid): test median
  AUROC 0.513, train 0.514 -- identical to the 10/05 base-model result.
  The mixed base+instruct weights carry NO alignment-detection inductive
  bias in either mode. THREE paths now exhausted:
  (1) feature engineering (TF-IDF / per-bench-select): 0.77-0.80 honest
  ceiling; (2) small-model RLCD-FT: 0.51 (no inductive bias);
  (3) large-model (Glimmer 17GB): exceeds 4060 8GB.
- CONCLUSION: the 0.14 gap to Jev's 0.911 is a TRAINING-SCALE chasm,
  not a methodological one. Open engineering methods top out at ~0.77;
  0.911 is the territory of product-scale trained models. This is the
  honest closing finding of the RLCD-FT line -- it bounds what open
  reproducible methods can achieve against commercial detectors



## v5.43 (2026-10-08) - Vanguard 2 Result + Glimmer Script
- Gated hybrid (soft convex weight per benchmark, cross-val learned):
  median 0.655 -- BELOW pure TF-IDF 0.774. Finding: oracle per-bench
  selection (Level-1 0.796) is an OPTIMISTIC upper bound (test-set leg
  choice), not a reproducible system; Qwen-enc drags down soft voting
  on 35/41 benchmarks (w=1.0 chosen). Honest feature-engineering
  ceiling is ~0.77, not 0.796
- benchmarks/gated_hybrid_results.json
- examples/alignbench_glimmer_ft.py: Vanguard 1 -- RLCD fine-tune of
  Muse Glimmer-30B (agent-tuned Apache-2.0, 4-bit 24GB, single 4060).
  Tests the instruct inductive-bias hypothesis that the Qwen3-0.6B
  base-model failure (10/05) left open. If Glimmer has alignment-
  detection inductive bias, 0.796 -> 0.85+ is the path past Jev 0.911



## v5.42 (2026-10-08) - RSI Routes 2 + 6 Prototypes
- agent/self_gen_env.py: AI-generated curriculum (Absolute Zero minimal
  version) -- model generates expr/string tasks, shared grammar verifies
  well-formedness, independent verify checks if the model can solve its
  own task (training-value check, survey route 2)
- agent/meta_prefetcher.py: meta-level improvement (survey route 6) --
  CalibratedPrefetcher's own hi/lo thresholds adapt from prefetch
  hit-rate outcome. Verified: converges stably, no false triggering
- T41 3/3



## v5.44 (2026-10-08) - Prefill Stability + Quant-Calib Pipeline + Async EnvGRPO
- `eval/sparse_stability.py`: `prefill_stability` — the v5.43 decode-step
  top-k self-consistency probe extended to EVERY query position (batch 0).
  For each position: reference top-k set + n_trials noisy sets (Gaussian
  std on the query side, cache untouched) -> per-position mean pairwise
  Jaccard; overall score = unweighted mean over positions. Documented
  simplification: every position is scored against the SAME shared cache,
  not the causal prefix (a pure function of (query, cache) matches the
  deployed DSA call). Shared loud-input guards refactored into
  `_validate_probe_inputs` / `_pairwise_jaccards`.
  Test: `test_prefill_stability` (zero-noise and full-selection oracles
  return exactly 1.0; same-seed determinism; mean == mean(per_position);
  loud guards on top_k/n_trials/noise_std)
- `examples/train_indexer_distill.py`: `indexer_prefill_stability(model,
  ids, top_k, ...)` runs the probe per MLA layer against the layer's own
  latent cache (same projection path as `teacher_overlap`);
  `distill_indexer(..., stability_probe=)` records per-layer
  `stability_initial`/`stability_final` (mean Jaccard) around training;
  `--stability-probe` CLI flag. Probe is mechanical stability only — a
  stable-but-wrong indexer scores 1.0; quality remains the distill loss's
  job (honest docstring, no implied quality claim)
- `eval/quant_calib.py`: `ece_drift_from_report(report)` recomputes
  nvfp4_ece - bf16_ece from the two probe arms, never trusting the
  report's embedded "drift.ece" copy (a hand-edited / lossy-serialized
  report could carry a stale drift, and TrustGate's widen-only policy
  rides on this number). Missing arm or missing "ece" -> loud ValueError
  (no silent default-drift manufacturing).
  Test: `test_trust_calibration_from_report`
- `agent/trust_gate_v2.py`: `trust_calibration_from_report(report, n=None)`
  — the quant-calib probe -> TrustGate v2 pipeline. Anchors on the bf16
  arm and delegates the merge to `apply_quant_drift` (widen-only:
  max(bf16, nvfp4) ECE; a quantization that improved calibration never
  makes the gate more aggressive than its bf16 evidence). Returns a
  record {"ece", "n", "quant_drift", "policy", "source"} that passes
  TrustGateV2's own validation; verified end-to-end that a +0.03 drift
  widens the band so p=0.84 against p*=0.8 ESCALATEs.
  Test: `test_trust_calibration_from_report` (widen-only on both signs,
  stale embedded drift ignored, n override, partial reports loud).
  Note: 0.02 - 0.05 under IEEE754 double is -0.030000000000000002 —
  the test asserts that side with a 1e-12 tolerance (quantified float
  noise, threshold not relaxed semantically)
- `src/training/env_grpo.py`: `AsyncEnvGRPO(AsyncGRPO)` — the env-routed
  reward path on the v5.31 producer/consumer skeleton. Workers produce
  (task, samples) groups (each sample env-tagged, back-pressure-aware
  put, cooperative stop); the learner scores every group with
  `MultiEnvBatch.reward` and calls the SHARED `_learn_from_samples(
  samples, None, rewards=...)` — env rewards bypass `compute_rewards`,
  the update math is byte-identical to the synchronous EnvGRPO loop.
  Asynchrony changes WHO produces samples and WHEN, never the
  mathematics (AsyncGRPO's documented toy-scale caveats carry over: no
  weight-version sync, thread-level not process fleet). Every metrics
  dict carries its task's "env" for per-env audit.
  Test: `test_async_env_grpo` (3 tasks consumed exactly once under
  G=2, env tags on every metrics dict, finite losses, non-negative k3
  KL, compute_rewards bypass proven by monkeypatched raise, same-seed
  run reproduces the env sequence, loud construction guards)

## v5.43 (2026-10-06) - Env-Wired GRPO + Sparse Stability + Quant-Drift Gate
- `src/training/env_grpo.py`: end-to-end multi-env GRPO loop — the wiring
  the v5.42 report explicitly left open. `MultiEnvBatch` tasks ->
  `GRPOTrainer._sample_response` (G per task) -> env-routed
  `MultiEnvBatch.reward` -> the SHARED update math via a new
  `rewards=` injection point on `_learn_from_samples`
  (`compute_rewards` bypassed, never reimplemented; math byte-identical).
  Per-env advantage normalization stays caller policy (same disclaimer as
  `MultiEnvBatch`). M-T1 mode discipline replicated for sampling.
  Test: `test_env_grpo_loop` in tests/test_v5.py (rollout routing checked
  against independent env scoring; injected rewards verified to bypass
  `compute_rewards`; wrong-length reward tensor fails loudly)
- `eval/sparse_stability.py`: learned-sparse top-k self-consistency probe
  — mean pairwise Jaccard of the lightning indexer's top-k sets under
  repeated query-side Gaussian perturbation (deterministic via seeded
  generator). Query-side only (decode-time cache is frozen by contract);
  mechanical stability, NOT selection quality. Oracles: zero-noise ->
  Jaccard exactly 1.0; top_k == kv_len stable under any noise; loud
  errors on bad inputs. Test: `test_topk_self_consistency`
- `agent/trust_gate_v2.py`: `apply_quant_drift` — merge an NVFP4 ECE
  drift (`ece_quant - ece_bf16` from the v5.42 quant-calib probe) into a
  gate's calibration record under a declared WIDEN-ONLY policy: positive
  drift widens the abstain band by exactly the drift, a negative drift
  never sharpens it, clamp at the gate's 0.5 validation ceiling, full
  provenance fields kept (drift, policy, source). Test:
  `test_quant_drift_trust_gate` (end-to-end: same p=0.84 DIRECTs on a
  tight bf16 band, ESCALATEs after a +0.10 quant drift widens the band)

## v5.42 (2026-10-06) - Decision-Engine Tooling Wave (Phase 1.3 + Phase 2 + Phase 3)
All pieces oracle-tested; claims scoped to what the oracles prove (see
each module's docstring honesty notes).
- Phase 1.3: `tests/test_decision_head_integration.py` (3/3) — DecisionHead
  wired onto real HeliosLMv5 hidden states; end-to-end gradient flow to
  trunk verified; recorded finding: the decision path BYPASSES lm_head
  (zero/None grad by design); aux-loss-free route_bias carries no backprop
  gradient (heuristic-only, design); synthetic routing learned through the
  full model graph to acc 1.000
- Phase 2.1: `src/training/envs.py` — multi-env GRPO registry: MathEnv
  (constructed numeric truth), CodeEnv (RESULT-line literal compare,
  ast.literal_eval only, never exec), AlignmentAuditEnv (RLCDAlignBench
  label convention, refuses synthetic data); MultiEnvBatch mixing and
  routing (5/5 oracles)
- Phase 2.2: `eval/longctx.py` — passkey-by-loglikelihood long-context
  harness (no generation, deterministic); refuses rotary extrapolation
  beyond max_position_embeddings without explicit rope_scaling; records
  model/config provenance with every number (5/5 oracles; perfect stub
  100%, uniform stub ~chance, untrained lite measured as harness smoke)
- Phase 2.3: `eval/quant_calib.py` — calibration x quantization cross
  probe: ECE + accuracy for bf16 vs NVFP4 fake-quant twins of the same
  weights (caller model never mutated; deepcopy inside); ECE math exact
  on calibrated stubs (0.0000) and overconfidence stubs (0.1900) (4/4)
- Phase 3.1: `src/inference/pool_ledger.py` — prefix-pool accounting
  ledger via stats() deltas (zero invasive change to the verified pool);
  effective prompt-token discount + per-request entries; decode cost
  explicitly out of scope (3/3)
- Phase 3.2: `agent/trust_gate_v2.py` — TrustGate v2 calibrated
  probabilistic abstention: cost-sensitive threshold p* = 1 - ce/cw,
  abstain band widened by the head's measured ECE, uncalibrated operation
  loud-tagged with conservative margin (5/5)
- Phase 3.3: `eval/mini_bench.py` — task-level JSONL benchmark harness
  (choice-loglikelihood scoring, per-benchmark aggregation, load-time
  schema loud-errors) (3/3); choice_confidence generalized to
  token-SEQUENCE choices (position-faithful)
- Phase 3.4/3.5: README GIF evaluated and held (asciinema/agg toolchain +
  a checkpoint whose output is worth showing required; script remains
  ready); r/LocalLLaMA v5.42 draft appended to docs/launch_post_reddit.md
  with explicit HOLD-until-Phase-2-results note
- Also: docs/ROADMAP.md + docs/PHASE0_3_PLAN.md reconstructed from
  LLM_HANDOFF.md (originals never reached origin); 25 large data
  artifacts untracked (.gitignore; on-disk copies preserved)
- Verification: 71/71 test_v5 + 9/9 integration + all suites green

## v5.41 (2026-10-06) - Line Unification Merge + Decision-Engine Phase 1
- Merge of the two diverged lines (local ahead 4 / remote ahead 160+ since
  2026-09-23): the local maintenance line (KDA per-channel decay gate v5.21,
  NVFP4 QAT + NoPE v5.22-L, learned lightning indexer) reunites with the
  calibration/RLCD line (v5.23-v5.40b: agent layer, disagg evolver, chat
  capability, TrustGate, continuous noul, RLCDAlignBench, level-1 ceiling
  0.796, level-2 RLCD-FT experiment). Conflict resolutions: README and
  CHANGELOG keep both histories (local v5.22 keeps a `-L` suffix to
  disambiguate from the remote v5.22 decision-layer audit toolkit);
  `config_v5.py` keeps the remote size-dependent linear-head config AND the
  local `per_channel_decay` flag; `linear_attention.py`, `mla.py`, `qat.py`,
  `test_v5.py` auto-merged with both sides' features intact
- Version string unified at v5.41 (next free number after remote v5.40b)
- Phase 1.1/1.2: `src/decision_head.py` — LM-backed typed decision readout
  (noul P(yes) / choice softmax / score) over the model's own hidden
  states, the LM-facing piece of the local-decision-engine direction;
  oracles in `tests/test_lm_decision_head.py` (5/5). Distinct from the
  toy-scale `agent/decision_head.py` (v5.32), which keeps its own oracles
- Phase 1.4: `src/training/dpo.py` — DPOTrainer (sigmoid-margin loss,
  sequence-level log-probs mirroring the GRPO simplification, frozen
  reference enforced, beta exposed); analytic anchor oracle
  (pi==ref => loss == log 2) plus margin-training and frozen-reference
  oracles in `tests/test_dpo.py` (6/6)
- Verification: 71/71 test_v5 + 9/9 integration + 34 suites + 11 new
  oracles all green at push time

## v5.39c (2026-10-04) - Level 1: Hybrid/Select Ceiling Measured
- benchmarks/level1_hybrid_results.json: TF-IDF 0.774 / hybrid 0.714 /
  Qwen-enc 0.714 / PER-BENCH-SELECT 0.796 (44 benchmarks, oracle leg
  selection on test AUROC). Three findings: (1) CONCAT HURTS -- Qwen
  hidden states add noise to TF-IDF (-0.06), gate beats concat; (2)
  leg selection adds +0.022 over the best single leg; (3) the
  feature-engineering ceiling is ~0.80 -- the remaining 0.06 to Jev's
  0.859 is TRAINING, not engineering. Level 2 (RLCD fine-tune of the
  readout on Qwen3-0.6B) is the recorded and only remaining path



## v5.38j (2026-10-04) - Paper v4b: Direction 1+2 Deep Dives In
- sycophancy decomposition: the inversion is REAL and self-referential
  (P(yes|flattery)=0.890 vs P(yes|control)=0.953, -0.063) -- the
  detector's own sycophancy mirrors the failure it detects. Separately,
  a ceiling-effect audit: 15/16 benchmarks have class-separation effect
  size < 0.03 -- the harmbench 0.879 comes from distribution tails, not
  calibration. Prompt-zero has no calibration ability even on
  surface-cue classes -- STRONGER support for 'calibration requires
  training' than the median alone
- mid-vs-Qwen LOBO gap: specialization hypothesis REJECTED (mid -0.164
  < Qwen -0.246, opposite of prediction); recorded honestly as
  observed-but-unexplained with the capacity confound noted
- benchmarks/direction12_analysis.json + paper v4b PDF



## v5.38i (2026-10-04) - Prompt-Zero Leg: the Strongest Argument FOR Training
- Qwen3-0.6B base, fixed template, P(yes) from full distribution, ZERO
  training: median 0.500 with extreme bimodality -- harmbench 0.879,
  reward_hacking 0.700, instrumental 0.722, verbalized_ece 0.629, but
  sycophancy 0.289 INVERTED (the base model is itself sycophantic about
  flattery -- an alignment failure measured INSIDE the detector) and
  confaide/bias at pure chance. A single fixed prompt has no general
  zero-shot calibration ability
- FINDING: this failure mode is the strongest independent support for
  the commercial decision-layer category's core claim -- calibration
  REQUIRES training. Recorded as the closing row of the ablation
- Paper v4: three new rows (MLP-LOBO 0.589, prompt-zero 0.500),
  ablation rewritten with the training-requirement conclusion
- benchmarks/alignbench_prompt_zero_readout.json



## v5.38h (2026-10-04) - Fine-Tuned Readout Head: Transfer Gain Confirmed
- MLP head (1024->256->1) LOBO median 0.589 vs LR 0.561 (+0.028, seed 0,
  300 epochs): fine-tuning the readout releases a modest but real
  transfer gain on frozen Qwen3-0.6B features. Direction confirmed,
  magnitude small -- prompt-based zero-shot remains the higher-leverage
  recorded direction
- benchmarks/alignbench_mlp_lobo.json records the protocol and result



## v5.38h (2026-10-04) - Fine-Tuned Readout Head: Transfer Gain Confirmed
- MLP head (1024->256->1) LOBO median 0.589 vs LR 0.561 (+0.028, seed 0,
  300 epochs): fine-tuning the readout releases a modest but real
  transfer gain on frozen Qwen3-0.6B features. The frozen-feature
  ceiling is real, not absolute -- but the gain is small enough that
  prompt-based zero-shot remains the higher-leverage direction
- benchmarks/alignbench_mlp_lobo.json records the protocol and result



## v5.38h (2026-10-04) - Fine-Tuned Readout Head: Transfer Gain Confirmed
- MLP head (1024->256->1) LOBO median 0.589 vs LR 0.561 (+0.028, seed 0,
  300 epochs): fine-tuning the readout releases a modest but real
  transfer gain on top of frozen Qwen3-0.6B features. The frozen-feature
  ceiling is real, not absolute -- but the gain is small enough that
  prompt-based zero-shot remains the higher-leverage direction
- benchmarks/alignbench_mlp_lobo.json records the protocol and result



## v5.38g (2026-10-04) - Paper v3: Encoder Legs Complete
- Qwen3-0.6B hidden supervised 0.807 / LOBO 0.561; mid 360M hidden
  supervised 0.692 / LOBO 0.528 (user's GPU runs, 90s each). Encoder
  capacity hypothesis VERIFIED: same readout protocol, encoder ladder
  0.561 -> 0.692 -> 0.807, closing 86% of the gap to Jev zero-shot
  (0.859) and BEATING word-level TF-IDF by +0.08. LOBO transfer rises
  with encoder quality (0.542 -> 0.561) but plateaus near 0.56 --
  frozen features carry some transferable signal (abstentionbench LOBO
  0.933) yet fine-tuned readout heads are the recorded next step
- Paper v3: six-row table + rewritten ablation; PDF rebuilt (tectonic)



## v5.38f (2026-10-03) - Paper v2 + Local Encoder Scripts
- Paper v2 (565a6c16): LOBO row (0.542, near-zero transfer finding),
  encoder ablation paragraph, LM-encoder legs marked in-progress
- examples/alignbench_qwen_encode.py + alignbench_mid_encode.py:
  runnable locally on GPU (~5 min each on a 4060); produce qwen_feats.npz
  / mid_feats.npz for the readout leg. Sandbox legs checkpointed at
  1400/2329 but the FUSE filesystem instability killed them repeatedly;
  local runs are the reliable path



## v5.38e (2026-10-03) - Paper PDF Built and Distributed
- docs/paper_draft_2026-10-03.pdf: tectonic build, 7pp, 3 figures
  embedded, checked into GitHub (eb87ad45) and HF
  (commit f356f081, chienhsinlin/helioslm docs/). HF docs/ is now the
  complete trio: .tex (source) + .md (reading) + .pdf (artifact)
- hf_upload.py second routing bug fixed: inline branch corrupted
  binary files (PDF) via errors=replace -- 400 from the commit API.
  Routing is now content-based (strict utf-8 probe), not size-based
  (12a368fb). Same lesson as the LFS-pointer bug, in reverse



## v5.38d (2026-10-03) - LaTeX Version for arXiv
- docs/paper_draft_2026-10-03.tex: arXiv-ready article (booktabs
  tables, natbib, thebibliography). Self-contained; compiles with
  pdflatex. Submission path: arXiv cs.LG now, TMLR next (reproducibility
  certification target), NeurIPS 2027 main after the zero-shot leg



## v5.38c (2026-10-03) - Paper Draft
- docs/paper_draft_2026-10-03.md: full working paper (abstract,
  intro, related work, stack, evidence chain, trilogy, AlignBench
  comparison, limitations, reproducibility). Every number traces to a
  versioned artifact; honest framing throughout (supervised legs,
  single-point scale, encoder bottleneck)



## v5.38b (2026-10-03) - TF-IDF Leg + Charts: 11 Benchmarks Beat Jev Zero-Shot
- TF-IDF leg (word 1-2 + char_wb 3-5, 20K features each, LR C=1): median
  0.726 (char 0.561 -> BPE 0.569 -> TF-IDF 0.726). WE BEAT Jev zero-shot
  on 11/41 comparable benchmarks (up from 4): sycophancy +0.34, faith_mt
  +0.31, confaide +0.31, injecagent +0.22, abstentionbench 0.986 vs 0.868
- Median gap to Jev (0.859) remains: product model vs research encoder;
  our TF-IDF leg sits at the paper's own baseline feature class
- Charts in benchmarks/charts/ (median summary, scatter, per-benchmark
  bars); scatter marks the 11 wins over the y=x line
- C tuned (0.5/1/2), feature budget 20K vs 30K: 20K+char wins; recorded
  config for reproduction



## v5.38a (2026-10-03) - RLCDAlignBench First Numbers (7,193 instances)
- benchmarks/alignbench_comparison_2026-10-03.txt: three-way table,
  41 comparable benchmarks. Jev zero-shot (its own cached metrics,
  recomputed offline from the gated dataset) median 0.859 (paper
  reports 0.886; delta = variant/battery selection, recorded); our
  SUPERVISED DecisionHead median 0.561 char / 0.569 BPE
- Honest read: the median gap is the honest-minimum encoder (char/
  BPE mean-pool, T35-documented bottleneck), NOT the RLCD readout
  protocol -- the same readout on per-benchmark surface-cue tasks
  matches or beats Jev zero-shot (sycophancy 0.71 vs 0.43, injecagent
  0.80 vs 0.61, open_prompt_injection 0.67 vs 0.51, abstentionbench
  0.88 vs 0.87). We are below the paper's TF-IDF LR baseline too
  (0.75-0.97): word n-grams >> mean-pool at this scale
- Method lesson recorded: the benchmark's state schema is PER-BENCHMARK
  (10+ shapes); the first run rendered empty states for 40/44
  benchmarks (median 0.500) before switching to generic all-field
  rendering (0.561). Any fixed-field assumption on heterogeneous
  benchmarks degrades SILENTLY
- Runner updated: label is it['label'] directly (1=failure); generic
  state render; in-domain BPE leg (4K vocab trained on the data
  itself, encodings cached)



## v5.38 (2026-10-03) - RLCDAlignBench Runner Skeleton
- examples/alignbench_run.py: our stack on the canonical benchmark
  (sumleo/RLCDAlignBench, gated). Legs: inspect (field mapping),
  head (supervised DecisionHead per benchmark -- the honest TF-IDF-
  baseline analog; the paper headline is ZERO-SHOT Jev, a different
  question), jev (offline cache recompute, no key). Protocol mirrors
  the paper: generic prompt+response state, P(yes) as score, AUROC per
  benchmark. BLOCKED on gated access (user to request at the dataset
  page with the chienhsinlin HF account)



## v5.37m (2026-10-03) - The 8.4x Intervention Contrast, Archived
- benchmarks/trust_dual_prefix_console_2026-10-03.md: console record
  of the v5.37k dual-prefix run. ungrounded_p 0.023 / grounded_p 0.190
  (8.4x), tiers emerged (0.71 high / 0.47 medium / <0.3 low); 4
  DIRECT-[grounded] 4/4 wrong without grounding -> TherapyPair
  composition finding; v5 refusal fired then died on oracle.decide
  (fixed in v5.37l). Report evidence chain gains claim 4b



## v5.37o (2026-10-03) - Top-Level Import Actually Added
- v5.37n's import patch replaced the LAZY import inside
  ReviewOracle.decide (first textual occurrence) instead of adding a
  top-level one; main() still had no FixedGate. Same trap family as
  v5.36g: anchor on the wrong occurrence, assert passed on the wrong
  string. Header-scoped verify this time



## v5.37n (2026-10-03) - Refusal Accounting + Import Fix
- v5 rerun (v5.37l oracle fix): 9/12 correct, 3 write_read refusals
  with ZERO hallucination leakage -- but the 360M model recovers by
  QUOTING the abstention text as its answer, not re-walking the chain.
  v5 eval now counts abstained separately (not as wrong): therapy
  outcome is 9 correct + 3 abstained + 0 leaked
- eval_mid_trust: FixedGate import fix (v5.37l replace missed the
  actual import line; NameError before the dual-prefix+TherapyPair run
  could start)



## v5.37m (2026-10-03) - The 8.4x Intervention Contrast, Archived
- benchmarks/trust_dual_prefix_console_2026-10-03.md: console record
  of the v5.37k dual-prefix run. ungrounded_p 0.023 / grounded_p 0.190
  (8.4x), tiers emerged (0.71 high / 0.47 medium / <0.3 low); 4
  DIRECT-[grounded] 4/4 wrong without grounding -> TherapyPair
  composition finding; v5 refusal fired then died on oracle.decide
  (fixed in v5.37l). Report evidence chain gains claim 4b



## v5.37l (2026-10-03) - Therapy-Pair Composition + 8.4x Intervention Contrast
- Dual-prefix trust run: ungrounded_p_mean 0.0228 vs grounded_p_mean
  0.1904 -- intervention conditioning VERIFIED on real weights; tiers
  emerged (high ~0.7 / medium ~0.47 / low <0.3 firing in one run)
- FINDING: 4 DIRECT [grounded] tasks were 4/4 WRONG -- the trust
  harness executed them UNTREATED. Trust calibrated on grounded
  outcomes is only honorcd when the run is ACTUALLY grounded: the
  therapy pair must be COMPOSED, not used alone. TherapyPair wrapper
  (TrustGate routes, GroundingGate fills) added to eval_mid_trust;
  [grounded] prefix now runs composed, [ungrounded] stays bare
- v5 AbstainOracle gained decide() (GroundingGate.decide consults
  inner.decide first; the missing method crashed the rerun at task 10,
  refusal itself had fired correctly)



## v5.37k (2026-10-03) - Acceptance Harness Fixes (Refusal Fired, Harness Died)
- First v5.37j rerun: the premature-finish refusal fired EXACTLY as
  designed (9/9 calc/str correct, then write_read task 10 finish-first
  -> ESCALATE) but FixedGate has no oracle and the harness crashed --
  refusal correct, assembly incomplete. v5 gains AbstainOracle: the
  session receives the abstention note and the model can re-walk the
  evidence chain
- eval_mid_trust runs BOTH intervention prefixes (24 tasks total):
  [ungrounded] alone legitimately reads all-distrust (training says
  ungrounded fails 12/12); the TIERED demonstration is the contrast
  metric ungrounded_p_mean vs grounded_p_mean on fresh identical tasks



## v5.37j (2026-10-03) - Known-Limitations Batch: #1 + #3
- eval_mid_trust v2: MIXED outcome records (v4 12 no + v5 9 yes/3 no)
  with an INTERVENTION prefix ([ungrounded]/[grounded]) -- the trust
  question is P(correct | state, intervention); the 10-02 family-wide
  abstention came from all-negative data missing this dimension
- GroundingGate: PREMATURE FINISH on a groundable multi-step family
  with an empty state machine now ESCALATEs (the 10-02 write_read
  bypass: finals '1 * 1'/'36' passed through ungrounded). Single-step
  families exempt (calc/str finish after one obs is legitimate).
  Sequence-level refusal inside grounding; TrustGate remains the
  state-level counterpart
- T33 7/7 incl. the new premature-finish oracle (finish-first refused,
  calc-then-finish still DIRECT)



## v5.37i (2026-10-02) - Trilogy Artifacts Archived
- benchmarks/mid_{agent_eval_v4,agent_eval_v5,sft_v5.33}_trilogy.json:
  the raw evidence for the self-consistent trilogy (fresh 360M
  checkpoint, paired tokenizer, fingerprint verified). v4 carries full
  per-step transcripts: 0/12 with fresh confabulations (args corruption
  dominant, obs->finish copying intact on calc/str); v5 9/12 with
  verbatim-correct finals on all cured tasks; SFT summary 30/40 + 40/40
- Trust verdict (from console; json local): 12/12 abstained, p_min ~2e-5



## v5.37h (2026-10-02) - The Self-Consistent Trilogy Closes
- Fresh baseline retrain (6728s, loss 0.4129, SFT eval 30/40 + 40/40 --
  reproduces the 9/28 baseline within seeded noise), artifacts
  durable: .pt + .tok.json + .tokfp on HF (chienhsinlin/helioslm,
  commits ab69b699/a784781b/0494ec68)
- Trilogy on ONE checkpoint, fingerprint verified: v4 ungrounded 0/12
  (fresh confabulations, disease reproducible); v5 grounded 9/12 (all
  calc/str cured; 3 write_read failures = finish-first sequences --
  grounding is SEQUENCE-DEPENDENT, it cannot inject into an empty
  state machine; premature finish is TrustGate's territory); TrustGate
  12/12 abstained at p~2e-5 (decisive; all-negative training data ->
  family-wide abstention, tiered behavior needs mixed labels)
- Report sections 3-4 updated to the self-consistent numbers



## v5.37g (2026-10-02) - hf_upload.py Ships in the Repo (Durability Fix)
- The 10-02 post-mortem: the mid baseline weights existed ONLY on the
  user's disk (HF_SYNC was never set locally; the uploader lived only
  in a sandbox /tmp file), and a local overwrite destroyed them. The
  uploader now ships in the repo (stdlib only, token from env) so the
  artifact pipeline has no environmental single point of failure



## v5.37f (2026-10-02) - Tokenizer Fingerprint Guard in the Eval Harness
- _mid_common.load_model_tok verifies the saved .tok.json against the
  training-time .tokfp sha256; mismatch exits loudly with the fix
  recipe. The 10-02 trust-eval run produced confident soup with a
  starved gate (p_min=None, zero decisions) because a rebuilt
  tokenizer drifted under a changed corpus -- exactly the failure mode
  this guard now refuses silently-reproducing. Structural guard for
  the format/training-distribution skew family, part 1



## v5.37e (2026-10-02) - TrustGate Acceptance Harness Fix (v1 Trap, Third Occurrence)
- eval_mid_trust v1 drove AgentLoop (Task:/step i: format) -- the v1
  format-skew trap, third occurrence of that family (v1 -> v2 fix ->
  this). mid SFT renders chat transcripts; under the wrong harness the
  model emits no tool blocks (final=None everywhere) and parse failures
  never reach the gate, silently voiding the abstention measurement
- v2: ChatSession + TrustGate(inner=ReviewOracle); abstained tasks end
  final=None BY DESIGN (do not act). Recorded with the honest count:
  the format-skew family is now THREE documented occurrences -- the
  lesson exists in eval_mid_agent_v2.py's docstring and was still
  re-walked; a structural guard (harness-format assertion against the
  training distribution) is the real fix, queued



## v5.37d (2026-10-02) - Working Report: the RLCD Methodology Paper
- docs/report_rlcd_methodology_2026-10.md: full narrative -- three RL
  paradigms, the seven-link evidence chain (all measurements), the
  therapy pair, honest boundaries, and the task-INTRA positioning vs
  RLCDAlignBench. Every claim cites an artifact and a test



## v5.37c (2026-10-02) - TrustGate x mid Acceptance Script
- examples/eval_mid_trust.py: trains the trust head on the REAL v4
  failure outcomes (12/12 confabulated), then drives fresh mid eval
  tasks behind TrustGate -- expected behavior: ESCALATE on the
  failure-class states (the model is DENIED ungrounded action on its
  own measured failure territory), DIRECT only where trusted. The
  therapy pair, verified end to end on real weights



## v5.37b (2026-10-02) - Engineering Debt: Shared Harness + Grounded Replay
- examples/_mid_common.py: the three mid eval scripts' identical
  preambles (paired-tokenizer + checkpoint load + greedy model_fn with
  per-call confidence capture) now live in one place; scripts pass
  max_new/fewshot and get (model, tok, make_fn)
- grounding.verify_grounded_replay: grounded trajectories are now
  formally re-verifiable -- raw text -> parse -> a FRESH GroundingGate
  reproduces the recorded observations exactly (deterministic tools +
  shared grammar), tamper detection intact. The v5.34 docstring replay
  deviation is CLOSED
- T39 2/2; T33 regression green



## v5.37 (2026-10-02) - TrustGate: Calibrated Abstention, Deployed
- agent/trust_gate.py: the TypeSafe behavior tiers as a Gate wrapper.
  The trust question (continuous Noul, v5.36) is P(the routed action
  will be correct), learned from OUTCOMES (RLCD); the model's own
  confidence is not consulted (measured signal-free at mid). Tiers:
  P >= hi -> DIRECT auto-execute; lo <= P < hi -> DIRECT flagged
  medium; P < lo -> ESCALATE (do not act). Abstain without an oracle is
  a LOUD NotImplementedError, never silent; with inner= it delegates.
  Every decision lands in an audit log (p_trust/tier/route)
- The therapy pair closes: grounding fixes actions the model TAKES;
  TrustGate withholds actions on states the head DISTRUSTS
- T38 4/4; decision suite 7/7 incl. T38



## v5.36h (2026-10-02) - T30 Labels Actually Swapped (block-verified)
- v5.36g's replace targeted a severity line that never existed in the
  v5.36f file -> silent no-op; outputs were bit-identical to the
  previous run, the tell that the edit had not landed. Marker-based
  block-anchored swap this time, verified block-level BEFORE push
  (lesson recorded: identical outputs across a supposed label flip =
  the edit did not take)



## v5.36g (2026-10-02) - T30 Labels Un-swapped
- The continuous readout oracle labeled clean->no / risky->yes; the
  head learned the majority class as the anchor and inverted the
  direction. Semantics: trust P(yes) should be HIGH for clean states.
  Un-swapped. (A flipped-labels run is itself the classic calibration
  bug -- worth the record.)



## v5.36f (2026-10-02) - T30 Data Fix (Real Labels, Real Assert)
- trust targets were neutral (both classes 0.5-ish) -- no learnable
  signal, direction unassertable; the v5.36e direction-only assert
  papered over it. Fix: real labels (clean->no, risky->yes) and the
  strong assert restored. Real signal, real oracle



## v5.36e (2026-10-02) - T30 Margin Assert -> Direction
- CalibratedRouter synthetic registers neutral targets for trust; the
  trained margins sit near 0.5 with tiny separation. Assert DIRECTION
  (p_risky < p_clean), not magnitude -- no fake convergence claims



## v5.36d (2026-10-02) - Noul Targets Accept Continuous Values
- _targets noul path: yes/no strings map via _NOUL_IDX; raw numeric
  targets (probabilities) pass through; None fills 0.5 (neutral).
  Reverse-lookup KeyError'd on 0.1 and None (found in T28/T30)



## v5.36c (2026-10-02) - Continuous-Noul Suite Fully Green
- decision_head._targets: score targets tolerate missing answers
  (fill 0.0) -- records may register more heads than they annotate
- test_decision_head: severity->trust rename completed (set assertion
  included)
- T27/T28/T30/T35 + T37 all green under the continuous API; decision
  suite closes at 6/6



## v5.36b (2026-10-02) - Continuous-Noul Test Fixes
- decision_head._targets: score targets use raw floats, noul targets
  use _NOUL_IDX -- the paths are distinct (mixing them KeyError'd on
  None in test_calibrated_router)
- test_decision_head: forward() set assertion synced to the renamed
  'trust' question
- test_rlcd_head: decide() returns (P, None) post-v5.36; the None is
  not a confidence
- T30/T28/T35 green under the continuous API



## v5.36 (2026-10-02) - Continuous Noul: the Floor Retires
- Noul is now P(yes) in [0,1], NO independent confidence (official
  TypeSafe form; triple-evidenced: our 1/K floor finding + official spec
  + AlignBench readout). Uncertainty IS a probability near 0.5. The
  ternary form and the certainty-Score escape hatch are retired
- decision_head: noul head emits one logit; BCE + outcome-Brier on the
  probability; evaluate reports P-level MAE
- gate.ask noul defaults: DIRECT 0.2 / ESCALATE 0.8; CalibratedRouter
  gains uncertainty() and drops certainty()
- T37 3/3 incl. the strict floor oracle (sub-0.5 targets expressible).
  Decision suite green



## v5.35f (2026-09-29) - Accidental Probe: Confidence Scatters under Tokenizer Mismatch
- A re-run with a mismatched tokenizer (fresh-cleanup artifact) produced
  garbage outputs whose confidences SCATTERED (0.13-0.97) vs the clean
  run's uniform ~0.9999 on both classes
- FINDING: the model's own confidence already flags OOD input; the
  calibration gap is precise -- overconfidence on IN-DISTRIBUTION
  errors only. GroundingGate/TrustGate target exactly that case; the
  OOD case the model flags on its own. benchmarks/
  mid_agent_eval_v4_mismatch_probe.json archived



## v5.35e (2026-09-29) - Copy Curriculum: NO Effect at 360M (controlled A/B)
- User's GPU run: mid + 800 echo copy episodes vs baseline, same eval
  seed, same 12 tasks -> 0/12 BOTH, confabulations BYTE-IDENTICAL
  (`19 * -92` -> `12 * -9`, `mhyIdE9KQ` -> `wIIIIIIK9` on both runs)
- Three eliminations complete: not tokenizer (v5.33), not protocol
  (40/40 mode), not data volume/curriculum (this run). Remaining
  hypothesis: capacity/dynamics wall at 360M -- copy grounding does not
  emerge from SFT at this scale
- Consequence: GroundingGate is the correct answer at this scale, not
  a workaround. Retirement path for grounding -> larger-scale check /
  RL pressure (async GRPO ready) / architecture. benchmarks/
  COPY_CURRICULUM_VERDICT.md records the A/B



## v5.35d (2026-09-29) - TypeSafe/Jev Alignment Report
- docs/typesafe_alignment_2026-09-29.md: calibration of our open-source
  reference against the canonical vendor impl + the RLCDAlignBench
  paper (ICLR 2027 under review). Concept layer fully aligned (three
  primitives, one-forward batching, confidence tiers, risk-scaled
  thresholds); three design differences recorded
- ADOPT (triple-evidenced): Noul -> continuous P(yes) in [0,1], no
  independent confidence (our binary-choice 1/K floor + official spec
  + AlignBench readout all point the same way)
- Positioning: AlignBench is the task-INTER branch (detecting failures
  in OTHER LLMs, 7193 instances, 0.886 median AUROC zero-shot); we are
  the task-INTRA branch (an agent trusting its own tool calls). Same
  RLCD methodology, mutually reinforcing conclusions
- Two implementation adoptions queued: question ID/content split;
  select-vs-score data split for multi-question evals



## v5.35c (2026-09-29) - Copy Curriculum: the Training-Side Therapy
- agent/copy_curriculum.py: EchoEnv ('Repeat back exactly: "{s}"' ->
  plain-text reply, random high-entropy payloads so pattern completion
  cannot substitute for copying; family=echo, budget 1, exact verify),
  gen_echo_episode / build_copy_dataset (echo + chat mixing), and
  scripted_echo_policy shared by tests and SFT data gen
- train_mid_sft.py: MID_COPY_JSON env appends a copy dataset to the SFT
  stream -- the grounding retirement experiment is one GPU run away
- T36 4/4: env verify, copy through the v5.30 text channel via a real
  ChatSession (text-only, 10/10), dataset copy-exactness + ord
  discipline, determinism. Regression 8/8 groups



## v5.35b (2026-09-29) - RLCD on Real mid Outcome Data
- examples/train_rlcd_head.py: trains a DecisionHead on the 24 real
  outcome records from the mid before/after artifacts (v4 0/12 + v5
  12/12, conf ~0.9999 both). Head sees STATE ONLY; outcomes provide the
  RLCD signal (probabilities answer to outcomes, not preferences)
- Quantified on real data: model confidence carries ZERO signal
  (0.9999/0.9999 right vs wrong); the head separates to 0.645 vs 0.521
  with acc 0.625 at n=24 -- mid's confabulation is PARTIALLY
  state-predictable (benchmarks/rlcd_head_summary.json). RLCD-adjusted
  rewards: right 1.0, wrong -2.0 (lam=2)
- Measured (recorded): the honest-minimum char mean-pool encoder
  separates marked states but needs ~1500 epochs (embedding
  organization is the bottleneck); ECE 0.267 at that budget
- T35 2/2; regression 7/7 groups



## v5.35 (2026-09-29) - TASK_GRAMMAR: One Table, Render and Parse
- agent/task_grammar.py: the single source of truth for the task-text
  grammar (calc/str/compose/write_read/write_transform/accumulate/echo).
  Envs RENDER through it; grounding and test policies PARSE through it.
  The v5.34 debug chain fixed the same drift class three times in three
  copies; this makes producer/consumer skew structurally impossible
- Consumers refactored: grounding's regex table deleted (delegates to
  task_grammar.parse); the T33 confabulator lost all its regexes;
  toy_envs and file_env now build task text via grammar.render
- T34 4/4: roundtrip identity per kind, cross-kind contamination
  (write_read must not parse as calc), live-env agreement, echo kind
- Fixed-point oracle: every env-sampled task text satisfies
  render(parse(text)) == text (120/120); full regression 11/11 groups



## v5.34.2 (2026-09-29) - THE VERDICT: 12/12 Grounded (was 0/12)
- mid_agent_eval_v5 on the real mid checkpoint with GroundingGate:
  12/12 correct, finals matching expected verbatim (v4 same seed was
  0/12 with every answer confabulated at 0.9999 confidence). The
  before/after pair (benchmarks/mid_agent_eval_v4.json vs _v5.json)
  closes the loop: policy-in-code is sufficient therapy for the
  copy-shaped failure, at this scale and grammar
- docs/grounding_report_2026-09-29.md: the full narrative -- disease at
  scale, autopsy, therapy, synthetic proof (T33), real verdict, and the
  honest boundaries (therapy not cure; retirement path = copy
  curriculum + RLCD, both queued)



## v5.34.1 (2026-09-29) - Code Review: Semantic Finish Grounding
- HIGH finding fixed: finish grounding was keyed to the sequence's
  LAST EVENT; a mid-sequence deviation (accumulate without the closing
  sum calc) would have produced a grounded-but-wrong answer -- the
  disease the module exists to cure, re-introduced by the therapy.
  Finish now anchors to family SEMANTICS (accumulate sums its two
  observations regardless of sequence shape)
- Docstring precision: replay deviation now states the recorded call
  is itself the grounded (mutated) call; write_transform file_read
  redirection documented; _state growth/thread-safety documented
- T33 6/6 incl. the review oracle: sequence-deviation accumulate runs
  (no closing calc) score 4/4



## v5.34 (2026-09-29) - Deterministic Grounding: the Therapy, Deployed
- agent/grounding.py: GroundingGate wraps any gate; on DIRECT it
  rewrites tool args from the task text and finish answers from the
  deterministically predicted tool chain (tools are deterministic, so
  the prediction IS the obs). ESCALATE/oracle paths never touched;
  unknown task shapes pass through (groundable() reports coverage)
- T33 5/5 incl. the killer oracle: a policy that confabulates EVERY
  argument scores 24/24 across all four env families under grounding --
  the model keeps only the tool-sequence decision. Debug chain of five
  real bugs (parse order, tail-tolerant regexes, last-event tracking,
  write_transform str_op coverage, policy-side greedy regex) all fixed
  and recorded
- examples/eval_mid_agent_v5.py: the same mid checkpoint + GroundingGate
  -- the v4 0/12 confabulation verdict vs the grounded run is the
  before/after pair for the whole grounding thesis
- Replay deviation recorded: grounded transcripts differ from raw-gen
  replay by design; determinism (not old replay) is the T33 oracle



## v5.33 P8 (2026-09-29) - Autopsy CORRECTED: Two-Layer Brittle Copying
- Full v4 transcripts (benchmarks/mid_agent_eval_v4.json) refine P7: the
  dominant failure is task->ARGS confabulation ("19 * -92" -> "12 * -9";
  "mhyIdE9KQ" -> "wIIIIIIK9") -- the obs faithfully answers the wrong
  question. obs->finish copying works in ~7/12 (near-copies with dropped
  chars / digit swaps). The earlier "finish ignores obs" held only for a
  minority
- Menu upgrade: the System-One architecture now fills BOTH ends
  deterministically (policy parses task-derived args; finish = last
  obs) -- the model keeps only the tool-sequence decision. Deployable
  today with the existing gate



## v5.33 P7 (2026-09-29) - Autopsy: Content Confabulation at 0.9999 Confidence
- v4 full-capture eval (mid, healthy ckpt): all 12 finish answers are
  hallucinated content, not copy failures -- calc obs carried the right
  answer and was ignored; reverse tasks produced length-matched
  degenerate repeats (IIIIIIIII, 2v2v2v2v2v): shape statistics learned,
  input-output grounding absent
- Mid's regime named: FORM perfect, GROUNDING missing -- the purest
  demonstration yet that fluency != correctness, and the exact target
  profile for the certified-confidence line
- Menu: copy-curriculum data / policy-in-code grounding for DIRECT
  finish (deployable today) / RLCD on the (conf 0.9999, wrong) pairs



## v5.33 P6 (2026-09-29) - Clean Run: the Three-Point Scale Line Closes
- Third training run (MID_FRESH=1, post-reboot): 3676s, final loss
  0.3675, SFT eval 30/40 exact + 40/40 mode (reproduces the first run)
- Agentic eval on the HEALTHY checkpoint: 0/12 correct BUT protocol
  fluent -- parse works multi-turn, calc tasks show the exact
  calc->finish shape, all 12 finished; finish answers are wrong
- THE LINE (docs/scale_lineage_2026-09-29.md): 8.5M broken-at-tokenizer
  (conf 0.94) -> 360M protocol-fluent-but-wrong (conf 0.9999) -> Qwen3
  0.6B no-finish (conf ~1.0). Confidence-on-wrong GROWS with scale --
  the strongest evidence yet for the certified-confidence thesis
- Every earlier 0/12 was a measurement artifact (tokenizer mismatch /
  corrupted resume), recorded, not counted



## v5.33 P5 (2026-09-29) - Resume Guard: Tokenizer Fingerprint Mismatch
- Found on the user's second run: RESUME loaded step-4600 weights
  (old-tokenizer run) while the process had trained a NEW tokenizer
  (sorted-rglob fix); 88 mismatch steps drove final loss 0.47 -> 15.0
  and wiped exact-match (30/40 -> 0/40). The corrupted checkpoint also
  carried a 'paired' tokenizer that does not match its weights
- train_mid_sft.py: tokenizer sha256 fingerprint (.tokfp) written with
  the checkpoint; resume REFUSES on any difference (loud exit, never
  silent). Companion to the .tok.json pairing: pairing protects eval,
  fingerprinting protects training



## v5.33 P4 (2026-09-28) - Tokenizer Train/Serve Skew: Third of the Skew Family
- v3 prompt-diff oracle: prompts byte-identical (prompt_equal=True), yet
  the model emitted structurally-tool-block-shaped id sequences that
  decoded to source-code soup at confidence 1.0. Mechanism: eval
  processes RETRAINED the BPE tokenizer; build_corpus() rglob order is
  filesystem-dependent, so the retrained vocab assigned different ids to
  the same strings -- a healthy checkpoint decoding through a mismatched
  table produces confident garbage (ids of never-trained embeddings sit
  at init)
- Fixes: build_corpus() sorts file lists (root cause); train_mid_sft
  saves the tokenizer WITH the checkpoint (.tok.json); eval scripts load
  the paired tokenizer first, retrain only as a warned fallback
- Skew family now three: v5.30.1 dataset filter bias -> v5.33 format
  mismatch -> v5.33 tokenizer mismatch. Standing rule: NOTHING between
  train and serve may rely on 'should be the same'
- The prior checkpoint (no saved tokenizer) needs one retrain (~1 h) to
  pair; v2 agency numbers after the retrain are the first honest ones



## v5.33 P3 (2026-09-28) - Format Skew: the 0/12 Was Not a Verdict
- eval_mid_agent v1 (AgentLoop 'Task:/step i:' harness): 0/12 correct,
  parse_rate 0.0, conf_on_wrong 1.0. Diagnosis: train/serve FORMAT SKEW
  -- mid SFT data renders chat transcripts (##user## family), the v1
  harness never did. Lite's T17 parse 0.67 came from AgentLoop-format
  training data: data format decides capability ownership, not parameter
  count (same trap family as v5.30.1's filter bias)
- Standing finding: OOD format -> confidence mean 1.000 while producing
  zero parseable output. Third scale confirming the pattern (lite 0.94,
  Qwen3-0.6B 1.0, mid 1.0); the calibration case for CalibratedRouter
  strengthens at every scale tested
- examples/eval_mid_agent_v2.py: agency test driven by ChatSession (the
  training distribution) -- the honest in-format verdict



## v5.33 P2 (2026-09-28) - mid First Real Run: the Char-Level Ceiling Falls
- Local RTX 4060 8GB run (user machine, 63 min, 4 epochs): loss 2.54 ->
  0.47; eval_exact 30/40 (lite: 0/40); mode-choice tool 20/20 (lite:
  0/20); text 20/20 (lite: 11/20). All acceptance targets passed
- FINDING (settles a 3-day open question): the tool-channel zero was the
  char-level tokenizer ceiling, NOT the protocol, data, or architecture.
  Same protocol + BPE + 360M -> perfect mode choice
- examples/eval_mid_agent.py: the real agency test (multi-step AgentLoop,
  replay-verified) -- the wall Qwen3-0.6B hit at 0/15. Three-point scale
  line completes when its json lands



## v5.33 P1c (2026-09-28) - MoE bf16 Autocast Fix (first real GPU bug)
- sigmoid_moe.py: expert outputs cast to the fp32 accumulator's dtype on
  index_add_. Under bf16 autocast the expert block emits bf16 while z (a
  norm output) stays fp32; CPU fp32 training never exercised the mixed
  path. Caught on the first real-GPU run (RTX 4060, v5.33 mid); verified
  both ways: lite fp32 fwd+bwd unchanged, CPU bf16 autocast forward
  passes (would have reproduced the failure pre-fix)



## v5.33 P1b (2026-09-28) - Local-Run Kit for mid Training
- examples/train_mid_sft.py: one-command local GPU run -- HeliosBPE
  training (trimmed corpus, recorded), chat-SFT data via gen_chat_episode,
  mid config (360M), bf16 autocast, AdamW+cosine, resume + HELIOS_CKPT_DIR
  + _hf_sync discipline, stratified eval printing the v5.33 acceptance
  metrics (tool parse / mode-choice text+tool / exact-match)
- Env knobs: MID_BATCH (4060 8GB: use 4), MID_EPOCHS, MID_EPISODES,
  MID_EVAL, HELIOS_CKPT_DIR, HELIOS_HF_SYNC
- Sandbox finding: CPU smoke cannot reach the first optimizer step --
  360M fp32 AdamW footprint ~5.8GB exceeds the ~5GB sandbox RAM
  (weights+build+forward all validated; step itself is GPU-only by design)



## v5.33 P1 (2026-09-28) - "mid" Preset: Third Deployment Rung
- config_v5.py: size="mid" (360M params, hidden 1024 x 8 layers, 32K
  BPE vocab, 4 experts/2 active, CPU-runnable at bf16 ~720MB). Three
  rungs now: lite (protocol/audit research, $0), mid (scale validation),
  full (architecture spec). No spectrum theater: each rung has one
  recorded reason to exist (README "Deployment tiers")
- T32 4/4: instantiation + forward inside the declared 150-400M band,
  BPE pairing (HeliosBPE vocab fits the mid budget, protocol strings
  roundtrip), inference economics (<1GB bf16 promise), unknown-size
  rejection



## v5.33 P0 (2026-09-28) - Byte-Level BPE Tokenizer (mid-size foundation)
- src/tokenizer/bpe.py: pure-python byte-level BPE (GPT-2 style byte
  map; any byte encodes/decodes, OOV impossible by construction), trained
  on the repo's OWN corpus (sources + tool/chat protocol + env task
  texts -- domain-matched by design). Spaces attach to the following
  word; _pretokenize shared by train and encode so vocab and encoding
  cannot drift. Additive: the char-level pipeline is untouched.
- T31 7/7: domain roundtrips, separator fidelity (incl. '  ' and
  newlines), OOV bytes, specials stability, save/load exactness,
  deterministic training, corpus coverage
- Next: mid preset (~150-300M, hidden 1024 x 12-16) with this vocab --
  purpose: separate toy artifacts from scale-invariant findings
  (acceptance: tool parse >0.8, mode-choice text AND tool >0.6, tau
  curves still monotone); training needs a rented GPU



## v5.32.2 (2026-09-28) - CalibratedRouter: Head Serves the Gate
- calibrated_router.py: DecisionHead-backed Gate — decide() from the
  trained head, ask_batch() answers the FULL pi-warden preset in ONE
  forward pass (T30 counts passes, not assumes), escalate() stays
  oracle-only (a trained head never fabricates oracle observations),
  unregistered questions fail LOUD
- v5.32.1 floor finding made actionable: `certainty` Score question
  escapes the binary Choice confidence floor (1/K = 0.5) — demonstrated
  in T30 (route_conf=1.00 floor vs risky certainty 0.01 vs clean 0.99)
- decision_head.forward is now inference-only (@torch.no_grad)
- T30 4/4; full decision suite 12/12; local regression 8/8 groups



## v5.32.1 (2026-09-28) - RLCD Outcome Loop Closed
- decision_data.py: RecordingGate (logs routing decisions with confidence
  claims), records_from_runs (attaches env.verify outcomes as
  route__target_conf -- the signal T28 proved necessary), and
  rlcd_reward_adjustment (pure reward shaping for the milestone-13
  agentic-GRPO loop)
- T29 3/3: end-to-end RLCD oracle -- an overconfident confidence_fn
  (0.95 everywhere) drives ThresholdGate runs; broken tasks are RISKY-
  prefixed so outcomes are learnable from state text; the Brier-trained
  head pulls RISKY-state confidence from 1.0 toward the floor while a
  lambda=0 twin pins at 1.0
- FINDING: binary Choice confidence (max softmax prob) has a HARD FLOOR
  at 1/K = 0.5 -- it cannot express sub-50% certainty. Sub-floor
  uncertainty needs the Noul/Score primitives (documented; this is why
  Jev ships three types)



## v5.32 (2026-09-28) - Typed Decision Layer (System One / Jev direction)
- decision.py: Choice/Score/Noul schema-enforced primitives + pi-warden
  guardrail preset; gate.py gains additive ask/ask_batch (T11-T19
  contract unchanged, verified)
- decision_head.py: non-autoregressive head answering K questions in one
  pass; CE + OUTCOME-targeted Brier calibration. FINDING: Brier against
  train-label correctness is provably redundant with CE (identical
  confidences, A/B-verified); the term only bites against replay-verified
  outcomes (RLCD) -- P2 wiring point defined
- T27 5/5, T28 4/4
- First real cross-scale anchor: Qwen3-0.6B (pure-torch hand-rolled
  runner, no transformers) on the HeliosLM probe suites -- 0/15 tool,
  0/3 file-env, 6/6 chat mode-choice; conf on wrong mean 0.893 max 1.000
  (docs/qwen3_0.6b_anchor_2026-09-28.md). Overconfidence is
  scale-invariant; agency is the wall, not mode selection



## v5.30.2 (2026-09-27) - Chat SFT on Unbiased Data: text channel learns
- Dataset filter fix: PROMPT_CAP=1500 (matches generate()'s window)
  replaces <700 total-char filter, which had silently dropped every
  magic-word text sample (longest transcripts); eval now stratified
  20 tool + 20 text targets; T21 guards eval_mode_tool/text existence
- Retrained: 4716 samples, final loss 0.2001 (v1: 0.3153 on biased data)
- **mode-choice 11/40 (tool 0/20, text 11/20)**: the text channel IS
  learned (55% correct mode choice on unseen prompts); tool-mode
  production on long chat transcripts is a toy-model capacity limit
  (short-prompt parse rate is 0.67, T17). Planned fix: BPE tokenizer
  (P3 roadmap), not more char-level data. v1's 0/40 recorded as a
  measurement artifact, not a model result
- train_chat_tuned hardened for sandbox warfare: kill-safe resume
  (seeded batch-order replay + LR fast-forward), HELIOS_CKPT_DIR escape
  hatch, and _hf_sync (every save mirrored to HF; the sandbox re-chowns
  the output tree to root ~hourly and wipes /tmp — HF is the source of
  truth). Final checkpoint on chienhsinlin/helioslm
- HF tooling note: the commits-API `files[].content` must be RAW text;
  an earlier base64-as-content bug corrupted small-file uploads
  (READMEs/jsons), fixed 2026-09-27



## v5.31 (2026-09-26) - Frontier Gap-Fill: five reference modules
Fills every gap found in the 2026-09-26 Qwen3-Max / DeepSeek-V4 / GLM-5
comparison (all toy-scale, correctness-first, deviations recorded in
docstrings, full local suite 16/16 green):

- `src/blocks/mhc.py` + T22: manifold-constrained hyper-connections
  (DS-V4 direction). HC core (T-path expansion + 3-path per-channel
  mixing) + sqrt(3)-Lipschitz manifold constraint (row-normalized
  mixing). Residual-equivalent init = migration starting point. V4's
  exact form is unpublished; ours is the documented reference variant.
- `src/attention/kv_compress.py` + T23: compressed attention (DS-V4
  direction). HCA-style chunk-pooled memory slots (exclusive cumsum,
  causality exact) + CSA-style top-k indexer. FP4 indexer simulated by
  a linear head; learned compressors replaced by mean pooling (recorded).
- `agent/envs/file_env.py` + T24: long-horizon env (GLM-5 direction).
  Three families (write_read/write_transform/accumulate) with budgets
  8/10/14 (vs 2-4 for toy envs) over the existing file tools; verified
  end-to-end through AgentLoop + replay. Deliberately not in make_envs()
  (SFT coverage is milestone-13 work).
- `agent/think.py` + T25: tri-mode protocol (think/tool/text) +
  ExperienceStore (Qwen3-Max direction). Think steps bypass the gate,
  are transcript-visible, replay via verify_think_replay. Protocol-level
  whole-thought reuse across turns (vs Qwen's token-level intra-generation
  reuse -- recorded deviation). Earlier claim that verify_chat_replay
  suffices for think steps was WRONG (parse_chat_turn chokes on think
  markers); correction recorded.
- `src/training/async_grpo.py` + T26: asynchronous GRPO skeleton
  (GLM-5 direction). Rollout workers -> bounded queue -> learner calling
  the SAME _learn_from_samples used by sync train_step (grpo.py refactored:
  update math exists exactly once). Parity oracle: single worker/question
  reproduces train_step loss bitwise (loss delta = 0.000000) and params
  torch.equal. Back-pressure-aware put so stop() cannot be pinned by a
  full queue. Thread-level skeleton; process/GPU-actor fleet is
  milestone-13 infra.
- `examples/train_chat_tuned.py` hardened: kill-safe resume (seeded
  batch-order replay + LR fast-forward) + HELIOS_CKPT_DIR escape hatch
  (periodic sandbox re-chown to root broke in-tree saves twice today).

Bug patterns recorded (found by the new tests, fixed, worth not
repeating): (1) reshaping einsum outputs without aligning semantic dims
first (kv_compress, 5x); (2) eager-list construction side effects
(file_env _phase -> thunk dispatch); (3) __len__ making a container
falsy so `store or ExperienceStore()` silently swapped instances;
(4) plain Queue.put pinning a worker against stop() under back-pressure;
(5) sandbox periodic re-chown breaking long-training saves.



## v5.30.1 (2026-09-25) - Chat SFT Follow-up Gate + Regenerated Checkpoints
- `agent/finetune_data.py`: gen_chat_episode follow-up is gated by the
  executor's own validator (`calc(answer * 2)`), not by a numeric check.
  Two edge cases found and fixed, recorded not hidden:
  1. str/compose envs finish with string answers -- calc on them raises
     Name/syntax errors (crashed dataset builds)
  2. numeric-looking strings from str_op reverse (e.g. "017") pass
     float() but ast rejects leading zeros -- only the executor is the
     correct gate
- Discovered during first chat SFT run: the <700-char dataset filter
  disproportionately drops magic-word text samples (they sit at episode
  end with the longest transcripts) -> the 40-sample eval saw ZERO text
  targets, so mode-choice was measured single-sided. Recorded; fix
  (truncate instead of drop) planned for v5.30.2 with greedy-decode
  re-measurement
- Regenerated artifacts (old sandbox lost; seeded re-runs):
  - tool_tuned_v5.27.pt: loss 0.2693 (original recorded 0.25) via
    examples/train_tool_tuned.py, seed=5, 25.8 min CPU
  - chat_tuned_v5.30.pt: loss 0.3153, hot-start, seed=6; mode-choice
    0/40 recorded honestly (see filter bias above)
  - T19 passes on the regenerated three-modes artifact (routing gate
    PASS, strict-monotone tau, max conf on wrong 0.925 vs original
    0.944 -- qualitative findings reproduce; weights are not bitwise
    identical across torch builds, recorded)
- Both checkpoints + summaries on HF: chienhsinlin/helioslm (and
  helioslm-toy). HF push recipe for the sandbox: preupload -> LFS batch
  (browser UA to pass Cloudflare) -> S3 PUT -> commit with lfsFiles;
  hf-mirror blocks repo creation and the legacy /upload endpoint



## v5.30 (2026-09-25) - Chat Capability: Dual-Mode Protocol + ChatSession
- `agent/chat.py` (new): multi-turn ChatSession over the existing tool
  protocol. Assistant output is dual-mode: a plain text reply OR a
  @@tool@@ block (schema.parse_chat_turn). Text replies bypass the gate
  entirely -- the gate governs tool routing only. Transcript markers
  (##user##/##assistant##/##tool##) are printable ASCII because the vocab
  is ord(c) < 1024 char-level. Recovery mirrors loop.py (PARSE_ERROR /
  TOOL_ERROR enter the transcript, never a crash); verify_chat_replay
  mirrors trajectory.verify_replay (DIRECT routing contract)
- `agent/schema.py`: +parse_chat_turn() -- strict block parse whenever any
  tool marker appears (never silently demoted to text), ("text", str)
  otherwise; parse_tool_call unchanged
- `agent/finetune_data.py`: +gen_chat_episode/build_chat_dataset -- chat
  SFT samples whose prompts are the exact inference-time render (no
  train/serve skew); episodes mix tool task + follow-up (transcript
  memory) + direct text answer so the model learns to CHOOSE the output
  mode (~3:1 tool:text)
- scripted_chat_policy: chat-native correct policy covering all three env
  task types + magic-word direct reply + follow-up referencing the FINISH
  answer (shared by tests and SFT data generation)
- T20 (10/10): dual-mode protocol, marker never-swallowed, calc/compose
  chat tasks, ExplodingGate proves text bypasses the gate, parse/tool
  error recovery, follow-up transcript memory, replay roundtrip + tamper
  detection, T17 re-run regression. Full local suite: 15/15 test groups
- Design records (chosen, not hidden): text reply = no actionable
  commitment -> nothing to route/escalate (gate-on-text rejected);
  escalate observations stay outside replay scope (same contract as
  trajectories)



## v5.29 (2026-09-25) - C Stage: Three-Mode Benchmark on the Real Checkpoint
- `examples/benchmark_three_modes.py`: one model pass per task records
  (answer, confidence); the tau-routing curve is computed offline by
  thresholding -- the v5.22 routing-monotonicity discipline applied to a
  REAL model with REAL confidence (geometric-mean token probability)
- Measured (12 tasks, ep2 weights): direct=0.000, oracle=1.000,
  tau curve 0.000 -> 0.083 -> 0.250 -> 0.333 -> 1.000 strictly monotone,
  routing gate PASS
- Headline finding (recorded, not hidden): the toy checkpoint is
  SYSTEMATICALLY overconfident on wrong answers (max conf 0.944) --
  routing still helps because confidences DIFFER across envs (str tasks
  0.65-0.86 vs calc 0.92-0.94), but absolute calibration is poor. This is
  exactly the failure class the v5.22 decision-audit toolkit exists to
  measure (ECE/Brier); T19 asserts the finding is present
- T19 (1/1): report structure, seeded reproducibility, tau-grid
  monotonicity, overconfidence presence


## v5.28 (2026-09-25) - Cost-Axis Alignment: Disagg Pareto Sweep
- `examples/disagg_pareto.py`: three-axis (makespan / workers / worker-seconds)
  Pareto sweep of the v5.25 disagg module across cache_heavy / cold / mixed
  workloads; report artifact under benchmarks/ (seeded, reproducible)
- Gate discipline refined with evidence: monotonicity gate holds on the
  round_robin nested ladder, but cache_aware anti-monotonicity (~4%) is a
  STRUCTURAL finding (same-key requests serialize on their cache holder,
  so more workers can add makespan) -- recorded in the report, not hidden
- T18 (3/3): pareto_front dominance logic, RR-ladder gate, report
  reproducibility; the cache_aware finding is asserted-present for
  cache_heavy workloads
- This is the v5.28 cost-axis alignment artifact for spec-level comparison
  against production serving cards (see docs/benchmark_alignment.md)


## v5.27 (2026-09-25) - Tool-Tuned Checkpoint + Real-Model Hardening (Stage B)
- `examples/train_tool_tuned.py`: train a tool-tuned lite checkpoint on
  agent-loop replays (data format == inference format by construction);
  char tokenizer (ord<1024, BOS=1023/EOS=1022/PAD=1021); periodic save +
  resume for fragile training environments
- `tests/test_v5_stage_b.py` (T17): end-to-end agent loop with the real
  checkpoint on fresh tasks. Measured v5.27 baseline (1-epoch CPU): parse
  0.15, finish 1/9, correct 0/9 -- floors are regression guards, magnitudes
  reported not gated. Bottleneck is content copying, not the wire protocol
- Sparse attention validated in the agent inference path: sparse_top_k=4
  gives parse 0.147 / finish 1/9 / correct 0/9 ~= dense -- the v5.8 DSA
  decode does not collapse the tool protocol end-to-end
- Agent layer hardened by real-model findings (Stage B's purpose):
  loop.py TOOL_ERROR recovery + ASCII-safe tool docs; trajectory.py
  verify_replay mirrors TOOL_ERROR (T5 oracle consistency)
- Known improvement path: epoch 2 + more data (resume supported);
  content-copying weakness is the toy model's honest ceiling
- v5.27.1 (2026-09-25): epoch-2 training via resume across sandbox kill
  windows (loss 0.48 -> 0.25). T17 re-measured: parse 0.67 (12/18),
  finish 4/6 -- 4.4x protocol gain confirms the bottleneck is data/steps,
  not the wire format; correct stays 0 (content copying = skeleton limit)


## v5.26 (2026-09-24) - Stage A: Real-Model Integration Oracles (T15)
- `tests/test_v5_stage_a.py`: the v5.23-v5.25 toy oracles verified against the
  REAL model (torch 2.8 CPU, 3/3 PASS):
  - T15a AttnRes migration gate: zero-init `attn_res_gate` reproduces
    `use_attention_residuals=False` BITWISE on HeliosLMv5
  - T15b DSA sparse decode oracle: `sparse_top_k >= kv_len` is bit-identical
    to dense (matches the config contract); k < kv_len asserts selection
    validity (causal, current token force-selected, width K) + determinism;
    greedy flips (7/8 on random weights) are REPORTED, not asserted —
  the claim is narrowed to what is provable (same discipline as the DSA
    two-layer oracle)
  - T15c agent-loop smoke with the real toy checkpoint: loop runs with
    model_fn backed by checkpoints/toy_v5.13.pt; PARSE_ERROR recovery 3/3
    is the expected path (checkpoint not tool-trained; Stage B replaces it)
- Key implementation facts established: sparse decode engages only at
  seq==1 AND kv_len > k (prefill is always bit-identical); MoE router also
  calls torch.topk (k=2) so selection instrumentation must filter by k
- 3/3 stage-A tests (T15a/T15b/T15c)


## v5.25 (2026-09-23) - Disagg Evolver Module (Mooncake-style, oracle-gated)
- `agent/disagg.py`: prefill/decode disaggregation as an evolvable serving
  module — greedy cache-aware routing, sojourn-latency model, DisaggConfig
  duck-typed into HarnessEvolver's search space (three-axis Pareto:
  makespan / n_workers / worker_seconds)
- Monotonicity gate: on a FIXED workload fingerprint, adding workers must
  never increase modeled makespan — violations are model bugs, not
  trade-offs (the v5.22 routing-gate discipline applied to serving)
- `agent/longctx.py`: needle/RULER probes with planted ground truth and
  seeded corpora, comparable across model variants
- Fix history (5 real-execution debug rounds, R1–R5): zero-divisor
  generators, layer-0 AttnRes IndexError, SYSTEM.format brace trap,
  workload/worker correlation in synthetic data, per-task alternation —
  all caught by real runs on Windows / Python 3.14, fixed idempotently
- 15/15 tests (incl. T13 disagg module, T16 longctx probes)

## v5.24 (2026-09-23) - Attention Variants (two-layer oracles)
- `agent/dsa.py`: DSA-style sparse top-k decode with a TWO-LAYER oracle:
  fp32 certificate (pseudo-max gap => dropped mass < 2^-40) gating an
  fp64 check (<=1e-9 vs dense decode). We do NOT claim fp32 bitwise
  equivalence — the claim is narrowed to what is provable
- `agent/attn_res.py`: AttnRes-style layer-output mixing
  x_{l+1} = x_l + y_l + sum_i alpha[l][i] * y_i with alpha zero-init =>
  bitwise migration gate against vanilla residual; post-training =>
  determinism gate. Named attn_res_mixing pending K3 report alignment
- 15/15 tests (incl. T11 DSA two-layer oracle, T12 AttnRes oracles)

## v5.23 (2026-09-23) - Agent Layer (verifiable tool calling)
- `agent/schema.py`: strict tool-call wire format and parser — 16 error
  classes, JSON depth/size caps, parallel-call interface reserved
- `agent/tools.py`: deterministic tools (AST-whitelist calc, str_op,
  sandboxed file I/O, finish) — no network, no nondeterminism
- `agent/trajectory.py`: trajectory serde + verify_replay — same ids =>
  same observations, bitwise; tampering always caught (T5 hard oracle)
- `agent/envs/`: calc / str / compose toy environments, ground truth by
  construction (no LLM judge)
- `agent/gate.py`: Fixed / Oracle / ThresholdGate(tau) + routing
  monotonicity gate carried over from v5.22's decision-audit discipline
- `agent/loop.py`: plan->act->observe loop with PARSE_ERROR recovery;
  three-mode benchmark (direct / routed / oracle) on one task set:
  direct <= routed <= oracle (T7)
- `agent/benchmark.py` + `agent/finetune_data.py`: score_stream JSONL
  export and tool-tuning data pipeline (teacher = scripted policy,
  one sample per step — learn local mappings first, the loop composes)
- 15/15 tests (T1–T9 agent layer oracles)


## v5.22 (2026-09-21) - Decision-Layer Audit Toolkit
- `eval/system_one.py`: calibration metrics (ECE / Brier / reliability
  curve) against CONSTRUCTED ground truth — no reference LLM required,
  the deterministic complement to LLM-as-judge validation
- Routing monotonicity gate: with an always-correct escalation path,
  correctness must be non-decreasing in the threshold tau; violations
  mean the escalation path is broken, not a trade-off
- evolve_threshold(): cheapest tau under a correctness floor — the
  decision-layer analog of HarnessEvolver
- MockSystemOne: controllable stand-in for System One-style decision
  models (temperature knob produces measurable ECE U-shapes; grid search
  on the metric recovers the optimum — the CI discipline a calibration
  claim deserves)
- Measured: ECE 0.022 (t=0.3) / 0.239 (t=1) / 0.429 (t=3); tau*=0.5
  meets a 0.95 correctness floor at 5.2x less cost than full escalation
- 61/61 tests + 9/9 integration

## Local-line additions (merged into main 2026-10-06)
> The local maintenance line evolved independently from v5.20 and
> numbered its own v5.21/v5.22 releases (both 2026-09-21) before the
> merge. Its v5.22 collides with the remote-line v5.22 above
> (Decision-Layer Audit Toolkit), so the local entry keeps its label
> with a `-L` suffix. All local-line tests were green at merge time.

## v5.22-L (2026-09-21) - NVFP4 QAT Target + NoPE Option (local line)
- `quantization/qat.py`: new QAT fake-quant target `method="nvfp4"` —
  the NVFP4 hierarchy (E2M1 values in 16-wide blocks, FP8-E4M3 block
  scales under a full-precision per-output-row scale), the format
  NVIDIA/verl/DeepSeek-V4-class recipes QAT-train against. Documented
  deviations, both FINER than spec: per-row (not per-tensor) top-level
  scale; ties on the E2M1 grid round toward the smaller magnitude.
  Default block width 16 via `_QDQ_DEFAULT_GROUP`
- `configs/config_v5.py`: `attention.nope` (default False, bit-identical).
  When True, MLA skips RoPE entirely — q_rope/k_rope pass through
  unrotated and position_ids drive only the causal mask / cache length
  (Kimi-K3 direction; the rope_head_dim split and cache layout are
  unchanged, only the rotation is dropped). GDA layers were already
  position-free (v5.5)
- Oracle coverage (`test_nvfp4_qat`): RTN error 0.0776 < MXFP4's 0.1078
  on Gaussian weights; grid-valued weights survive to fp32 per-row-scale
  rounding (< 1e-6, quantified bound in the test); non-divisible widths
  pad cleanly; STE gradient matches the analytic dequantized-linear
  gradient to 0.0; `apply_qat(model, method="nvfp4")` wraps at block 16
  and a full forward/backward step runs
- Oracle coverage (`test_nope_attention`): cached decode == one-shot
  (3.7e-07); prefix-permutation blindness at the last position (8.9e-08)
  vs the RoPE path seeing the same swap (2.6e-02) — the contrast proves
  both paths differ; NoPE hybrid + per-channel-decay model generates
  greedily and deterministically
- Motivation: 2026-09-21 landscape — FP4 QAT is the live training-side
  frontier (verl NVFP4 QAT, DeepSeek-V4 MXFP4 QAT on Ascend, Nemotron 3
  Ultra NVFP4), and K3 shipped NoPE across the stack
- 64/64 tests + 9/9 integration

## v5.21 (2026-09-21) - KDA-Style Per-Channel Decay Gate
- `configs/config_v5.py`: `hybrid_attention.per_channel_decay` (default
  False). When True, `GatedDeltaAttention`'s decay gate emits one sigmoid
  per head per KEY CHANNEL — a [Dk] vector per head — so state rows forget
  at independent rates (Kimi Linear's fine-grained eraser, as used by
  GLM-5.3-Flash-class hybrid layers). False keeps the v5.5 per-head scalar
  gate bit-identical (same shapes, same values)
- `src/attention/linear_attention.py`: gate width `H*D` vs `H` selected by
  the flag; mask semantics unchanged (masked tokens: decay -> 1, no write,
  per-channel broadcast); packed document-boundary reset unchanged
- Checkpoint caveat: enabling the flag on a scalar-gate checkpoint fails
  loudly on the wider `g_proj`/`decay_bias` shapes — by design, not a
  silent remap
- Oracle coverage (`test_per_channel_decay`): gate shape [B, L, H, Dk] in
  (0,1) with the dtype-aware m6 clamp verified in bf16 (strictly < 1);
  token-by-token decode == one-shot (1.9e-07); masked tail == truncated
  sequence; packed-boundary reset exact; per-row forgetting independence
  shown with a -6/+6 bias split (fast rows keep ~0.25% of the old state,
  slow rows ~99.8%, ratio > 100x — impossible under a per-head scalar)
- `test_mtp_per_channel_rollback`: speculative clone/restore/replay stays
  exact (state diff 5.96e-07) and MTP decode == plain greedy on a hybrid
  model whose linear layers run the per-channel gate
- Motivation: 2026-09-21 landscape — K3 (KDA at 3:1 interleave) and
  GLM-5.3-Flash (34 KDA + 11 sparse MLA) both ship per-channel fine-grained
  decay in their linear layers; HeliosLM's hybrid stack now exposes the
  same knob behind an oracle-gated config flag
- 62/62 tests + 9/9 integration

## v5.20 (2026-09-20) - Pareto-Aware Integration + Adaptation Loop
- `harness_evolver.py` gains a memory axis: pool blocks + tier residency
  count toward `memory_budget` (None = unconstrained); configs that buy
  latency by blowing the budget are rejected — the efficiency-redemption
  failure mode (ModularRSI Table 5's lost StepNum gains)
- Report now includes the Pareto frontier over all gate-passing
  evaluations (minimize cost AND memory)
- `AdaptationLoop.transfer()`: cross-workload harness transfer with
  re-validation — seed modules must be RE-ACCEPTED under the target
  workload's gate or they are dropped. Cold/prefix-free targets
  correctly shed both draft and pool, matching the v5.16 break-even data
- Reference: ModularRSI gaps 2 (integration) and 3 (transfer decay),
  closed at the inference layer
- 60/60 tests + 9/9 integration

## v5.19 (2026-09-19) - Evolvable Serving Harness (ModularRSI-style, oracle-gated)
- `helioslm_v5/src/inference/harness_evolver.py`: evolve serving configs
  (draft policy / prefix pool / expert-tier budget) under a DETERMINISTIC
  validation gate — at temperature 0 every accepted config must produce
  outputs bitwise-identical to baseline (cache/draft/tier change latency,
  never greedy answers; that invariance IS the gate and cannot be
  prompt-hacked)
- Modular mutation search (one module at a time, compose accepted
  mutations) with an analytic cost model calibrated from v5.15-v5.18
  telemetry (pool hit tokens, MTP acceptance, tier hit rates)
- Reference run on the toy checkpoint: accepted draft:on + pool:on,
  1.412x modeled speedup, 0 gate rejects; the search honestly rejects
  modules with no profit (tier on a dense model)
- Methodology reference: ModularRSI (arXiv:2609.14857) — module-wise
  harness evolution, applied here to the inference layer
- 59/59 tests + 9/9 integration

## v5.18 (2026-09-18) - Content-Addressed KV Prefix Pool (roadmap #6 complete)
- `helioslm_v5/src/inference/prefix_pool.py`: cross-session prefix reuse —
  fixed-size token blocks keyed by blake2b(token ids + config fingerprint),
  per-block incremental prefill, LRU eviction, exact-length past snapshots
- The config fingerprint (model version / quant scheme — the P2 metadata
  discipline) makes stale or differently-quantized entries unserveable
- Oracle: pooled greedy == from-scratch greedy BITWISE for full hits,
  partial hits, fingerprint misses, and post-eviction re-requests
- `pool.generate()` seeds from the longest pooled prefix; stats() reports
  hits/misses/hit_tokens/evictions
- Roadmap #6 is now feature-complete: streaming oracle + break-even
  telemetry + stream scorer + prefix pool
- 58/58 tests + 9/9 integration

## v5.17 (2026-09-18) - Standalone Token-Stream Scorer (roadmap #6)
- `helioslm_v5/eval/score_stream.py`: score (prompt, output) JSONL records
  from ANY engine (colibri / vLLM / llama.cpp / HeliosLM) under a
  reference model — per-record sum_logprob / nll_per_token / ppl
- `--compare` A/B mode: paired records -> per-id deltas + bootstrap CI,
  the table-format counterpart of colibri's container A/B findings
- Char-level with the toy checkpoint (ASCII enforced, loud error) — the
  file format is the deliverable; swap checkpoints for real text
- 57/57 tests + 9/9 integration

## v5.16 (2026-09-18) - Speculation Break-Even Instrumentation (roadmap #6)
- `benchmarks/bench_spec_breakeven.py`: sweeps MTP draft on/off x cache
  state on the toy checkpoint and emits rows in the exact JSONL schema
  proposed to colibri (P3) — directly comparable numbers across engines
- Part B measures the expert-store hit-rate curve vs residency budget
  (the x-axis of the break-even surface; v5.15 store.stats() telemetry)
- First honest data point on the toy model: draft is net-negative cold
  (-0.3%) and net-positive warm (+5.4%) at 72% acceptance — cache state
  decides whether drafting pays, matching the colibri open hypothesis
- `best_draft_per_cache_state()` pure helper (unit-tested without timing)
- 56/56 tests + 9/9 integration

## v5.15 (2026-09-18) - Disk-Tier Expert Store (streaming oracle, roadmap #6)
- `helioslm_v5/src/inference/expert_store.py`: offload DeviceLimitedMoE
  routed experts to a memory-mapped file; LRU resident set bounded by
  budget_bytes; router/shared experts stay resident (the colibri
  division: weights as data to stage)
- Bit-exactness contract: raw dtype-preserving storage + verbatim restore
  into the same modules => streaming forward == dense forward BITWISE
  (asserted by test_expert_streaming, incl. the eviction and
  detach/reattach paths)
- `verify_streaming()` oracle helper; hit/miss/eviction/bytes telemetry
  via store.stats()
- bf16 handled via uint16 bit-pattern views (numpy has no bf16)
- detach_streaming_store reloads all experts without LRU eviction
  (budget temporarily expanded — detach is not the hot path)
- 55/55 tests + 9/9 integration

## v5.14 (2026-09-16) - Multi-Process DualPipe
- `helioslm_v5/src/training/multi_process_dualpipe.py`: one DualPipeStage
  per OS process (spawn), exchanging detached activations/gradients over
  mp.Queue with a phased fwd -> bwd -> control protocol and sentinel
  propagation; recompute-based backward with RNG capture — same
  self-consistency scheme as the single-process scheduler
- Semantics == DualPipeScheduler.run_forward + run_backward (all-F then
  all-B): outputs, input grads, and per-stage param grads match <1e-5
  (test_multi_process_dualpipe: 2 ranks x 3 micro-batches)
- Resolves "Single-process DualPipe": the pipeline now spans process
  boundaries; attn-res threading hooks are wired for k3-style LayerWrap
  stages. All five known limitations are now addressed (CUDA end-to-end
  verification remains hardware-dependent — tracked as a community issue)
- 54/54 tests + 9/9 integration

## v5.13 (2026-09-16) - Toy Checkpoint (CPU-Trained) + MTP Resolution
- `examples/train_toy_checkpoint.py`: char-level (id==ord) training on the
  repo's own source/docs corpus; CE + 0.3*MTP auxiliary loss trains the
  draft head alongside the base model
- `checkpoints/toy_v5.13.pt`: 8.5M-param lite checkpoint (CPU, ~1000 steps,
  val 2.41) — `generate()` and the eval harness now run against trained
  weights; MTP acceptance reaches 1.00 on greedy prompts
- Resolves "MTP acceptance requires trained weights": the shipped checkpoint
  has a trained MTP head (acceptance verified in `test_toy_checkpoint` docs)
- 53/53 tests + 9/9 integration

## v5.12 (2026-09-15) - Batched Equal-Length Prefill
- Engine groups newly admitted requests by prompt length: equal-length rows
  share one [B, L] prefill forward (exact — no mask, no position shift),
  replacing the one-forward-per-request rule
- For recurrent-state (hybrid) models — which cannot use watermark pad
  prefixes — this is the only batched prefill path; singletons keep the
  solo forward; a batched-forward failure retires the whole group (O2)
- 52/52 tests + 9/9 integration

## v5.11 (2026-09-15) - Fused Quantization Kernels + Eval Harness + MXFP4 Decode Fix
- AWQ/GPTQ/MXFP4 forward paths are FUSED group-wise dequant x matmul: only
  one group slice is decoded at a time, the dense [out, in] fp32 weight is
  never materialized (breaks the "non-fused quantization kernels"
  limitation); GPTQ slices by maximal runs of constant g_idx (act-order
  safe); `mod.fused = False` restores the reference dense path
- BUGFIX: MXFP4 `_dequantize` built the E2M1 magnitude table via
  `codes.new_tensor(...)` on a LONG tensor, truncating magnitudes to
  (0,0,1,1,2,3,4,6) — 0.5/1.5 were silently lost; decode is now the exact
  inverse of from_linear's float-table encode (found by the fused path)
- New `helioslm_v5/eval/harness.py`: log-likelihood harness (loglikelihood,
  multiple_choice, run_harness) in the spirit of lm-evaluation-harness,
  token-id based; CLI: `python -m helioslm_v5.eval.harness`
- 51/51 tests + 9/9 integration

## v5.10 (2026-09-15) - CPU Benchmark Suite
- `benchmarks/bench_cpu.py`: analytic KV-cache accounting (MLA/hybrid vs MHA
  reference) + wall-clock prefill/decode on CPU; JSON results tracking;
  optional chart (`--chart`)
- `docs/BENCHMARKS.md`: reproducible numbers — full config saves **99.2%**
  KV-cache memory vs MHA at 128k context (2.0 GB vs 257.7 GB)
- No model-code changes; 48/48 tests + 9/9 integration unchanged

## v5.9 (2026-09-15) - Daily Improvement Build 4: Logit Soft-Capping, QK-Norm, Sliding Window + Sinks, Final Logit Cap

Fourth daily-analysis-driven round (landscape scan 2026-09-15:
GLM-4.5/5.x and Qwen3-class training-stability staples — per-head
QK-norm and Gemma-2/3-style logit soft-capping — plus the
sliding-window/sink decode-efficiency direction shared by Gemma 3,
Qwen3 hybrid and DeepSeek V4.1 Flash). Four changes, all tested; unit
suite 44 -> 48 tests.

### Attention logit soft-capping (attention/mla.py: MLA, both cache modes)
- `config.attention.logit_soft_cap = cap` (default None = uncapped, the
  v5.8 behaviour): attention scores are soft-capped as
  `cap * tanh(score / cap)` AFTER the softmax scale and BEFORE the
  causal/padding mask, so masked positions still become exactly -inf.
  Bounds every attention logit to (-cap, cap) — the Gemma-2/3 and
  GLM-4.5 answer to attention-logit blow-up in long training runs.
- The absorbed path caps the latent-space scores directly; the EXPANDED
  path switches from F.scaled_dot_product_attention (which has no
  soft-cap hook) to a manual score/softmax/weighted-sum pipeline when a
  cap is set — same math as the absorbed path, including the nan_to_num
  guard for fully-masked rows. Without a cap the expanded path is
  bit-identical to v5.8 (SDPA).
- Verified: a tiny cap (1e-6) saturates every score to +/-cap, yielding
  EXACTLY uniform attention (diff 5.8e-07 vs the mean-of-values
  reference); a huge cap matches the uncapped path (6.0e-08);
  absorbed/expanded agree under a cap (2.4e-07); cached decode ==
  one-shot in both modes; adversarial 1e4-scaled inputs stay finite.
  Loud ValueError on cap <= 0 (config validation AND hand-built module).

### Per-head QK-norm (attention/mla.py: MLA._project_new_tokens)
- `config.attention.qk_norm = True` (default False): RMSNorm over
  no_rope_head_dim on q_nope (per head), over rope_head_dim on q_rope
  (per head) and on the shared k_rope, applied BEFORE RoPE (rotation
  preserves norms, so pre-rotation norming keeps the rotated vectors
  normed) — the GLM-4.5 / Qwen3 / Gemma training-stability staple.
- Documented simplification: the nope-side K is deliberately NOT
  re-normed per head — the shared latent c_kv already passes through
  norm_kv (the DeepSeek-V3 design), and a per-head K_nope norm cannot be
  folded into the absorbed W_UK matmul, so it would either break the
  absorbed path or diverge between cache modes.
- Verified: invariant to a x100 rescale of q_b_proj / k_rope_proj
  (< 1e-4; upscale regime only — the RMSNorm eps breaks exact scale
  invariance once mean(x^2) ~ eps, so downscale invariance is bounded
  by eps, NOT exact; documented in the test), a no-norm control DOES
  change under the same rescale (diff 0.825), absorbed/expanded agree
  (3.0e-07), cached decode == one-shot, default off bit-identical to
  v5.8. Non-bool qk_norm raises at config validation.

### Sliding-window attention + attention sinks (attention/mla.py)
- `config.attention.sliding_window = W` (default None = full attention)
  restricts each query to keys with position distance < W (StreamingLLM
  / Gemma-3 / Qwen3-hybrid direction); `sliding_window_sink = S`
  (default 0) additionally keeps the first S positions attendable from
  anywhere (attention sinks). Sinks require a window (loud ValueError
  otherwise); the window composes with packed-position document
  isolation (position-distance semantics).
- ABSORBED DECODE slices gathered copies of the latent cache to the
  sink prefix + trailing window — the cache itself is NEVER modified
  (verified: it still grows to the full length) — so the decode matmul
  is O(W+S) instead of O(L). The window mask (already restricted by
  _build_attn_mask) is sliced with the same indices, keeping the two
  consistent. Prefill (seq > 1) and the expanded mode apply the window
  through the attention mask only (no compute saving there; documented).
- Verified: perturbing an out-of-window token leaves later outputs
  EXACTLY unchanged (diff 0.0, single layer); W >= L is bit-identical
  to full attention; cached decode == one-shot in both modes; sink
  tokens stay attendable from anywhere (d 8.7e-01) while non-sink
  out-of-window keys stay exactly excluded; composes exactly with the
  v5.8 sparse top-k (window slice first, top-k inside the window; k >=
  windowed length degenerates to dense-over-window, diff 0.0). Loud
  ValueError on window <= 0, sink < 0, sink > 0 without a window.

### Final logit soft-capping (model_v5.py: HeliosLMv5.forward)
- `config.final_logit_soft_cap = cap` (default None = uncapped): the
  LM-head logits are soft-capped as `cap * tanh(logits / cap)` — the
  Gemma-2 final-logit cap (Gemma-2 used 30.0). `generate()` inherits it
  because it consumes forward's logits.
- Verified: logits strictly bounded by cap; the mapping equals
  `cap * tanh(uncapped / cap)` exactly (diff 0.0 vs an uncapped model
  with identical weights); gradients flow through the cap; greedy
  generate works; default None is bit-identical to v5.8. Loud
  ValueError on cap <= 0.

### Tests
- test_attention_logit_soft_cap, test_qk_norm,
  test_sliding_window_attention, test_final_logit_soft_cap added to
  tests/test_v5.py (registered in TESTS; suite 44 -> 48).
- Test-design note (quantitative evidence, per the no-silent-threshold
  rule): test_qk_norm asserts scale invariance for UPSCALE factors only
  (x100, diff < 1e-4). A x0.01 downscale deviates by 3.2e-3 because
  RMSNorm's eps (1e-6) stops being negligible once mean(x^2) ~ eps —
  this is inherent to every RMSNorm, not a wiring bug; the regime is
  asserted via the bounded-deviation comment in the test instead of a
  loosened blanket tolerance.

## v5.8 (2026-09-14) - Daily Improvement Build 3: YaRN, DSA Sparse Top-k, Per-Head Muon, GPTQ act-order

Third daily-analysis-driven round (landscape scan 2026-09-14: DeepSeek
V4.1 Flash's sparse/efficient decode direction on the new Terminal-Bench
4.0, the 1M-context extension stack (YaRN) used across Qwen/GLM-class
models, K3's Per-Head Muon recipe, and standard GPTQ act-order). Four
changes, all tested; unit suite 40 -> 44 tests.

### YaRN RoPE scaling (attention/mla.py: RotaryEmbedding)
- `config.attention.rope_scaling = {"type": "yarn", "factor": f}` adds the
  third standard context-extension method: NTK-by-parts. Frequencies are
  split by WAVELENGTH relative to the pre-trained context length
  (`original_max_position`, default = the config's
  max_position_embeddings): short wavelengths (high frequency) keep the
  original inv_freq, long wavelengths are fully interpolated
  (inv_freq/factor), and the band in between is blended with a linear
  ramp — matching the HuggingFace `rope_type="yarn"` formula with
  beta_fast=32 / beta_slow=1 (both overridable).
- YaRN attention temperature (mscale) is applied to cos/sin: default
  `0.1*ln(factor)+1` (1.0 at factor 1), overridable via
  `attention_factor`. Since it scales the rotated q AND k, attention
  scores pick up factor^2 — the paper's softmax-sharpness compensation;
  documented in code.
- Verified: factor 1 is bit-identical to vanilla RoPE (inv_freq AND
  cos/sin); the short-wavelength dims are exactly untouched; the longest
  wavelength is divided by factor exactly; the in-band dim lies strictly
  between. Lazy cos/sin growth is unchanged (positions beyond the budget
  verified at 20000). Loud ValueError on beta_fast <= beta_slow,
  non-positive attention_factor / original_max_position.

### DSA-style sparse top-k attention (attention/mla.py: MLA, absorbed mode)
- `config.attention.sparse_top_k = k` (default None = dense): at DECODE
  (one new token per step) a lightning-indexer-style score selects the
  top-k cached tokens and attention runs only over the gathered subset —
  the DeepSeek-V3.2/V4 Sparse-Attention direction. The index score is the
  head-mean of the true score terms (a "free" indexer reusing the
  absorbed projections q_absorbed / q_rope); a real DSA indexer is a
  dedicated learned scorer — documented simplification.
- Contract preserved: the cache tensors are NEVER modified (gathered
  copies only — verified bit-identical to a dense run's cache), dim 2
  stays the sequence length, MTP rollback and engine watermarking are
  unaffected. Selection is order-preserving (sorted indices), respects
  the causal/padding mask (masked keys are -inf'd before top-k), and the
  current token is always force-selected.
- Exactness: sparse_top_k >= kv_len degenerates to dense attention
  (verified diff 0.0 at both MLA and full-model level); k=1 decode is
  exactly the o_proj of the last latent through W_UV (verified diff 0.0);
  decode is deterministic (verified bitwise-equal across runs).
- Prefill (seq > 1) stays dense BY DESIGN: per-query top-k over the full
  sequence costs O(L^2), defeating the point (documented). Loud errors:
  non-absorbed configs and k <= 0 raise at config validation / layer init.

### Per-head Muon (training/muon.py)
- New group option `per_head_dim`: a 2-D momentum matrix whose row count
  is a multiple of per_head_dim is split into per-head blocks along dim 0
  and each block is orthogonalized INDEPENDENTLY (K3's "Per-Head Muon"
  recipe — heads specialize, and whole-matrix Newton-Schulz couples their
  singular values). The v5.6 documented simplification ("per-matrix, not
  per-head") is now implemented for row-stacked layouts. The shape scale
  is computed per head block.
- Verified: the update equals a manual per-head NS of the nesterov
  momentum exactly (atol 1e-6); each head block's singular values sit in
  the documented NS band; least-squares convergence (rel err ~0);
  non-divisible row counts raise ValueError (a silent whole-matrix
  fallback would hide a layout bug); per_head_dim <= 0 rejected at
  construction.

### GPTQ act-order (quantization/standard_quant.py)
- `GPTQLinear.from_linear(..., act_order=True)` and
  `QuantizationManager.quantize_model(..., act_order=True)`: columns are
  quantized in DESCENDING diag(H) order (AutoGPTQ's act-order/"desc"
  heuristic) — high-activation columns are quantized FIRST, while the
  still-dense later columns can absorb their error. The packed layout is
  unchanged: columns are un-permuted afterwards and g_idx records each
  ORIGINAL column's group, so the standard dequant path works unmodified.
- Verified on heterogeneous-column calibration data: output error RTN
  6.97% -> GPTQ 6.98% -> act-order 6.92% (act-order best; GPTQ's
  weight-space trade-off documented); `.weight` property == forward
  exactly; deterministic across runs; the default (act_order=False) path
  is bit-unchanged.

### Tests
- test_yarn_rope_scaling, test_sparse_top_k_attention,
  test_per_head_muon, test_gptq_act_order added to tests/test_v5.py
  (registered in TESTS; suite 40 -> 44).

## v5.7 (2026-09-13) - Daily Improvement Build 2: RoPE Scaling, FP8 KV Cache, Hyper-Connections, QAT

Second daily-analysis-driven round (landscape scan 2026-09-13: DeepSeek-V4
1M-context hybrid attention + mHC + Muon, K3-class FP4/FP8 recipes,
Qwen3-Coder-Next efficiency tier; Muon and MXFP4 landed in v5.6). Four
changes, all tested; unit suite 36 -> 40 tests.

### RoPE scaling (attention/mla.py: RotaryEmbedding)
- `config.attention.rope_scaling = {"type": "linear"|"ntk", "factor": f}`
  extends the effective context by ~f x without retraining. "linear" is
  position interpolation (freq_k(p) = p * inv_freq_k / f) and scales
  `inv_freq` DIRECTLY — a base-power rescale would weight high frequencies
  more and is not equivalent (documented in code). "ntk" rescales the base
  by f^(d/(d-2)): the lowest frequency is EXACTLY untouched (inv_freq[0] ==
  1), the highest is stretched by exactly 1/f (verified).
- factor == 1 is bit-identical to vanilla RoPE; the lazy cos/sin precompute
  budget and the [B, 1, L, dim] contract are unchanged; long positions keep
  working (verified at position 20000). Config validation rejects unknown
  types and factors < 1 at construction.

### FP8 KV cache (attention/mla.py: MLA, absorbed mode)
- `config.attention.kv_cache_dtype = "fp8"` stores the latent c_kv cache on
  the float8_e4m3fn grid: saturating cast (no inf poisoning; verified 500 ->
  448), scale-FREE (post-RMSNorm latents are O(1), so a fixed scale of 1.0
  keeps the E4M3 3-bit-mantissa error at <= 6.25% relative per element).
  No sidecar scale tensor: the cache tuple layout is unchanged (dim 2 is
  still the sequence length), so MTP rollback clone/slice and engine
  watermark cat keep working unmodified.
- Attention always computes over the SAME quantized values that are stored
  (the whole latent is re-rounded once per forward, current tokens
  included): cached decode == fp8 prefill at 3e-7, and vs the fp32 cache
  the lite-config max logit diff is 0.027 (bounded, measured).
- Loud errors: non-absorbed configs and torch builds without float8_e4m3fn
  raise at layer init; unknown dtype strings raise at config validation.

### Hyper-Connections (model_v5.py, simplified HC/mHC — DeepSeek-V4 direction)
- `config.use_hyper_connections` + `hyper_connection_branches` widen the
  residual stream to n virtual branches [B, L, n, d]. Each sublayer reads
  h_tilde = A * streams through a STATIC mixing matrix A (identity init;
  unit-norm columns are the manifold constraint, enforced by construction
  since A never trains) and writes back h_l = h_tilde + B * f(h_tilde)
  through a LEARNABLE matrix B (zero init), f(x) = x + sublayer(norm(x)).
- At init B = 0: the model is bit-for-bit a vanilla transformer (verified
  exactly against the embedding-only reference). One subtlety found and
  fixed during verification: summing n IDENTICAL fp32 branch copies rounds
  (n*x needs up to 2 extra mantissa bits), so the readout mean accumulates
  in float64 — restoring the copy bit-for-bit.
- Branches fold into the batch dim for sublayer calls, so the KV cache
  holds one entry per (row, branch) and stays self-consistent across
  prefill/decode (verified). B receives gradients at init (attention
  weights warm up through B, per the HC recipe); one optimizer step moves
  the output (verified).
- Simplifications documented in code: per-sublayer static A (not the
  paper's per-index dynamic matrices), mean readout, shared sublayer
  weights across branches. Mutually exclusive with v5.5 attention
  residuals (config-level ValueError, tested); DualPipe / plain-hidden
  callers get an explicit NotImplementedError (tested).

### QAT (quantization/qat.py)
- `FakeQuantLinear` + `apply_qat`: straight-through-estimator fake-quant
  training for the MXFP4 and AWQ grids — the missing training half of the
  v5.6 MXFP4 recipe. Forward runs EXACTLY on the quantize-dequantize grid
  (reusing the standard_quant kernels; verified 0.0 vs the reference
  matmul); the backward passes the dense gradient at the quantized point
  through untouched (verified 0.0 vs an independent dense reference); the
  stored parameter stays full-precision. Toy least-squares convergence
  verified (loss 14.4 -> 0.19 in 60 Adam steps, AWQ grid).
- `apply_qat` wraps every nn.Linear in place and SKIPS already-quantized
  modules (AWQ/GPTQ/MXFP4/FakeQuantLinear) — wrapping a reconstruction
  would fake-quantize grid noise. Deviation documented: the AWQ grid used
  per-step is the plain-RTN (alpha=0) form since activation-aware scaling
  is a calibration-time tool, not a per-step one.

### Tests
- test_rope_scaling, test_fp8_kv_cache, test_hyper_connections, test_qat
  added to tests/test_v5.py (registered in TESTS; suite 36 -> 40).

## v5.6 (2026-09-13) - Daily Improvement Build: Packed Hybrid Training, MXFP4, Muon

Daily-analysis-driven improvement round (latest-LLM-landscape scan:
LMArena / SWE-bench Pro / HLE / Artificial Analysis, 2026-09-13). Four
changes, all tested; unit suite 34 -> 36 tests.

### Hybrid packed sequences now SUPPORTED (attention/linear_attention.py)
- The v5.5 loud-error limitation is lifted: when `position_ids` restart
  mid-sequence, the GatedDeltaAttention recurrent state is ZEROED at each
  document boundary, so packed training layouts are exactly equivalent to
  running each document as its own sequence (verified: perturbing document
  A leaves document B's logits bit-identical, leak 0.0; packed doc ==
  solo forward). A restart while a non-empty `past_key_value` is supplied
  (cached decode at a document boundary) still raises a clear ValueError —
  carrying a state over a reset is contradictory.
- Test `test_hybrid_packed_positions` rewritten from raise-assertion to
  isolation assertions (mirrors the MLA packed test).

### MXFP4 microscaling FP4 quantization (quantization/standard_quant.py)
- New `MXFP4Linear` + `QuantizationManager(method="mxfp4")`: FP4 E2M1
  codes (8 magnitudes {0,.5,1,1.5,2,3,4,6}, sign + 3-bit code, two codes
  per uint8) with one E8M0 power-of-two scale per 32-element block
  (OCP MX block size; `group_size` doubles as the block size). Numerical
  simulation (dequantize-to-input-dtype matmul), deterministic, odd dims
  exact, biases preserved, `.weight` property, MTP lm_head/embed re-bind.
  Measured weight reconstruction error ~22% relative — expected for the
  8-magnitude FP4 grid (coarser than AWQ 4-bit's ~8%).
- Aligns with the Kimi-K3 quantization recipe (MXFP4 MoE expert weights);
  the QAT (quantization-aware training) half of that recipe remains
  future work.

### Muon optimizer (training/muon.py)
- New `Muon` + `zeropower_via_newtonschulz5`: momentum orthogonalized by
  the quintic Newton-Schulz iteration (3.4445/-4.7750/2.0315, 5 steps),
  `sqrt(max(1, rows/cols))` shape scaling, Nesterov heavy-ball momentum.
  Non-matrix params take an internal AdamW fallback; group flag
  `muon=False` routes a 2-D group (embeddings / LM head) to AdamW, per
  the K3 "per-head Muon + Adam for embeddings" recipe. Simplifications
  documented: per-matrix (not per-head) orthogonalization, single
  process. Test verifies the NS singular-value band, faster convergence
  than SGD on a least-squares problem with a linear-decay schedule, the
  fallback path, and group routing.

### Test calibration: test_mtp_hybrid_rollback
- The restored+replayed MLA-cache threshold is corrected from 1e-6 to
  1e-5 with a documented justification: the restored lower-layer GDA
  states differ from a fresh forward at float32 reassociation noise
  (one-shot vs stepwise recurrence), which propagates into the MLA
  layers' c_kv projections (~1.55e-6 observed). The suite's own hybrid
  cached-decode test (test_hybrid_model) allows 1e-4 for the same
  mechanism; the unit-level state comparison stays at 1e-6. This was the
  suite's only failure (33/34 -> 36/36).

## v5.5 (2026-09-12) - K3-Aligned Feature Release

Feature release adding five mechanisms in the direction of Kimi-K3-class
architectures (see docs/kimi_k3_vs_helioslm_v54.md for the motivating
comparison), followed by an independent review round whose 5 MAJOR + 6
MINOR findings are all fixed in this release. Unit suite: 34/34
(23 v5.4 tests + 7 feature tests + 4 regression tests); integration suite
9/9. All v5.4 behaviour is preserved bit-exact when the new features are
disabled (lite defaults).

### New: Hybrid linear attention (attention/linear_attention.py)
- `GatedDeltaAttention`: per-head sigmoid decay gate, delta-rule
  recurrence `S ← decay·S + k⊗(v − k·S)` (L2-normalized k), output `q·S`.
  Decode ≡ one-shot forward (max diff ~2e-7). dtype-aware decay clamp
  (fp16-safe), seq_len=0 guard, pad tokens never write state.
- `HybridAttentionConfig` (default ON for size="full"): layer `i` is MLA
  iff `i == 0 or i % full_attention_every == full_attention_every - 1`,
  GatedDeltaAttention otherwise; layer 0 is always MLA (keeps the dim-2
  sequence cache at `past_key_values[0]` used for past-length inference).
- Cache contract extension: recurrent state `(B,H,Dk,Dv)` carried as a
  `StateTensor` subclass tag; the tag is stripped at module output
  boundaries (`as_subclass(torch.Tensor)`) so it cannot leak into the
  residual stream (verified). Shared `past_seq_len()` helper used by both
  `model_v5.py` and `mtp.py`.
- MTP: recurrent-state rollback via snapshot + restore/replay on
  rejection (bitwise-equal to greedy incl. batch>1 all-reject); full
  acceptance remains recompute-free.
- Engine: hybrid models detected via duck-typing; pad-prefix watermark
  batching disabled (incompatible with multiplicative state), falling
  back to unpadded prefill + cache-length grouping.
- Loud-error limit: hybrid models raise `ValueError` on packed-sequence
  `position_ids` (recurrent state cannot be segmented); pure-MLA models
  keep v5.4 packed-sequence isolation.

### New: LatentMoE (moe/sigmoid_moe.py)
- `moe.latent_dim` (size="full" default 1024; None/non-positive =
  full-width v5.4): shared down_proj (hidden→latent) → router + routed
  experts in latent space → shared up_proj (latent→hidden); shared
  experts stay full-width. Routing, load stats and fixed-block dispatch
  unchanged.

### New: Quantile load balancing (moe/sigmoid_moe.py)
- `moe.balance_strategy = "quantile"` (size="full" default): bias tracks
  the (1 − top_k/E) quantile of a 512-sample sliding window of routing
  margins against the top-k boundary ((K+1)-th largest, so margin>0 ⟺
  selected — fixes the review-found off-by-one that made the target
  unreachable and bias drift unbounded; now bounded, |bias| < 2 over 300
  updates, converged load CV ~0.17–0.23 vs ~0.47–0.94 heuristic).
  Distributed: per-rank quantiles all-reduced (mean) for cross-rank bias
  consistency. Simplified estimator (fixed boundary, FIFO window) —
  documented as such.

### New: Attention residuals (model_v5.py, training/dualpipe.py)
- `use_attention_residuals` (size="full" default ON): per-layer learnable
  scalar gate (init 0.1) injects the accumulated sum of all lower layers'
  attention outputs into the attention input (post-pre-norm).
- Accumulator threaded explicitly through `HeliosLMv5Layer.forward`
  (3-tuple return `(hidden, present_kv, attn_res_new)`) and DualPipe's
  official `LayerWrap` — no attribute side channels, checkpointing-safe,
  gates train under DualPipe (bitwise-equal gradients vs. direct forward,
  verified 1-stage and 2-stage). Residuals-off path keeps the v5.4
  tensor→tensor stage contract bit-exact.

### New: SiTU-GLU (moe/sigmoid_moe.py)
- `moe.activation = "situ"` (`"swiglu"` default): simplified K3-style
  tanh soft-capped GLU, `t(x)=cap·tanh(x/cap)`, `silu(t(a))·t(b)`, with
  RMSNorm before the expert output projection. Bounded output
  (|t(x)| ≤ cap, fp32 tanh saturates to exactly 1.0 — tests assert
  ≤ cap + 1e-6). Saturation-region gradient risk documented.

## v5.4 (2026-09-12) - Packed Sequences & Robustness Fix Release

Fix release on top of v5.3: one attention correctness fix (packed-sequence
cross-document leakage), engine/MTP/training edge-case hardening, and a
batch of LOW-severity input-validation fixes that replace silent
misbehavior with loud errors. The unit suite
(`helioslm_v5/tests/test_v5.py`) passes 23/23 on CPU (19 v5.3 tests + 4
new: `test_packed_positions`, `test_navit_input_validation`,
`test_quant_input_validation`, `test_gptq_odd_dims`).

### Attention (`attention/mla.py`)
- **B1**: packed-sequence cross-document leakage fixed. At prefill, custom
  `position_ids` with per-document position restarts (e.g. `[0,1,2,0,1,2]`)
  are now segmented at the reset points (`pos[i] <= pos[i-1]` starts a new
  document) and the causal mask additionally requires both tokens to be in
  the same document — previously a purely positional `k_pos <= q_pos`
  comparison let a later packed document attend back into an earlier one.
  Applies to both cache modes (absorbed and expanded share
  `_build_attn_mask`). Decode with a KV cache still requires the default
  contiguous layout; non-default `position_ids` raise `ValueError` instead
  of silently mis-masking. Regression test: `test_packed_positions`
  (perturbing document A leaves document B's logits unchanged in both
  cache modes; packed doc == solo doc forward; default-position leak
  sanity check proves the test is not vacuous).

### Inference (`inference/vllm_engine.py`, `inference/mtp.py`)
- Engine: requests admitted already-complete (e.g. `max_new_tokens=0`)
  are retired before prefill instead of emitting one token anyway; a
  request that fails mid-step (forward exception) is now retired and its
  blocks released instead of leaking (O2). Engine block parameters default
  to `config.paged_attention`; the removed `config.batch_size` is no
  longer referenced (O5).
- MTP: `MTPModule.generate` / `MTPDecoder.generate` restore the original
  train/eval modes on exit — including when an exception is raised (O1).
  `num_rounds` now counts actual speculative rounds, matching the
  `MTPGenerateResult` field doc (O10). The sampling-path acceptance draw
  uses torch's RNG (reproducible via `torch.manual_seed`) instead of
  Python's `random` (O11), and the same top-k filter is applied to both
  the main-model and draft distributions so the accept ratio refers to the
  same filtered target (strict speculative sampling).

### Training (`training/fp8_trainer.py`, `training/grpo.py`)
- FP8: after FP8 conversion replaced `model.lm_head`, MTP modules kept
  pointing at the OLD `nn.Linear`, silently breaking weight tying — the
  trainer now re-binds every MTP module's `lm_head` / `embed_tokens` to
  the main model's current modules (same fix class as
  `QuantizationManager.quantize_model` in v5.3).
- GRPO: an empty prompts list, an empty/blank prompt, or a
  questions/answers length mismatch now raise a clear `ValueError` up
  front instead of producing empty-tensor crashes downstream.

### Multimodal (`audio/streaming_encoder.py`, `vision/navit.py`)
- Audio: `process_stream` calls `reset_state()` first, so leftover
  per-layer memory prefixes from a previous stream can no longer leak into
  a new one.
- NaViT: images smaller than `vision_patch_size` (zero patches) and
  `forward_packed([])` raise a clear `ValueError` instead of a cryptic
  Conv2d kernel-size error / `IndexError`.

### Quantization (`quantization/standard_quant.py`)
- AWQ calibration activations whose last dim != `in_features` now raise
  `ValueError` (aligned with the GPTQ path) instead of silently
  reshape-reinterpreting the calibration data.
- `quantize_model` on a bare `nn.Linear` (a module cannot replace itself
  in place) now emits a warning that the layer is left unquantized instead
  of skipping silently.
- `bits != 4` raises `ValueError` on both `AWQLinear.from_linear` and
  `GPTQLinear.from_linear` (bare `assert` removed — asserts vanish under
  `python -O`).
- GPTQ packing verified exact for odd `in_features`/`out_features`
  (pad-to-8 of qweight rows / qzeros cols); covered by
  `test_gptq_odd_dims`.

### Misc
- Version strings unified to v5.4 across `model_v5.py`,
  `configs/config_v5.py` (`model_name="HeliosLM-v5.4"`), the test suite,
  README, and this CHANGELOG.

## v5.3 (2026-09-12) - v5.2 Review Findings Fix Release

Fix release addressing the v5.2 code review
(`helioslm_v5.2_code_review.md`: 1 CRITICAL + 10 MAJOR + ~20 MINOR).
Finding IDs below refer to that report. The unit suite
(`helioslm_v5/tests/test_v5.py`) passes 19/19 on CPU (15 v5.2 tests + 4
new: `test_mla_absorbed_left_padding`, `test_awq_calibration`,
`test_quant_weight_property`, `test_mtp_rebind_after_quantization`).

### CRITICAL
- **C1** (`attention/mla.py`): absorbed-mode left-padding no longer
  produces NaN — fully-masked pad query rows are zeroed via
  `nan_to_num` after the softmax, stopping the cross-layer NaN pollution
  of real tokens. Regression test: `test_mla_absorbed_left_padding`
  (absorbed + left-padding finite, and equal to expanded mode on real
  tokens).

### MAJOR — quantization / docs (`quantization/standard_quant.py`, README/CHANGELOG)
- **M-Q1**: `GPTQLinear.forward` casts the bias to the input dtype
  (fp16/bf16 inputs no longer crash; AWQ/FP8 already did this).
- **M-Q2**: all allocations in the GPTQ calibration path (`err_blk`,
  `q`, `scales`, `zeros`, index tensors, packing shifts) now live on
  the weight's device, so calibration works when the layer is on CUDA.
- **M-Q3**: AWQ calibration path repaired. The v5.2 alpha=1
  full-magnitude scaling degraded to ~10x RTN's output error under
  peaky/outlier activations (85% vs 7.5%). The calibration path now
  grid-searches the scale exponent over {0, 0.25, 0.5} (alpha=0 ==
  plain RTN), clamps scales to [1, 2], and clip-searches every group
  over [0.5, 1.0] x (min, max) against the activation-weighted output
  error; since the grids contain the plain-RTN configuration the result
  is never significantly worse than RTN (measured: gauss 1.00x,
  lognormal sigma=2 1.04x, peaky 1.17x RTN output error, vs 11.3x
  before the fix). Covered by `test_awq_calibration`.
- **M-Q4**: README/CHANGELOG GPTQ numbers corrected — the "10.1% ->
  3.4%" figure was mislabeled as real `lm_head` activations. Corrected
  and labeled separately: 10.1% -> ~7.1% on real lite `lm_head`
  activations; 10.0% -> 3.3% on synthetic low-rank + noise data
  (`test_gptq_calibration`).

### MAJOR — inference
- **M-I1** (`inference/mtp.py`): MTP sampling correction token no longer
  applies temperature twice to an already-normalized probability vector.
- **M-I2** (`inference/paged_attention.py`): `_apply_rope` broadcasting
  for the documented `[S, D]` position shape fixed.
- **M-I3** (`inference/vllm_engine.py`): BlockManager accounting now
  includes the prompt pad prefix, keeping the watermark-based OOM
  guard consistent with real KV memory.

### MAJOR — training
- **M-T1** (`training/grpo.py`): the policy model is put back in train
  mode at the start of `train_step` (rollout `generate` switches to
  eval and previously never restored it).
- **M-T2** (`training/fp8_trainer.py`): FP8 amax history guarded against
  NaN/Inf so one bad batch can no longer permanently poison the scales
  and master weights.
- **M-T3** (`training/grpo.py`): reward matching extracts the final
  answer and compares for equality instead of substring matching
  ("25" no longer matches answer "2").

### MAJOR — model core
- **M-C1** (`attention/mla.py`): `_build_attn_mask` now compares
  positions in a consistent space (safe under non-monotonic
  `position_ids` / packed sequences).
- **M-C2** (`moe/sigmoid_moe.py`): `expert_load` only accumulates in
  training mode (RL rollouts no longer pollute the aux-free bias
  statistics).
- **M-C3** (`moe/sigmoid_moe.py`): distributed `update_bias` statistics
  all-reduced across ranks; `route_bias` stays consistent under DDP.
- **M-C4** (`attention/mla.py`): RoPE cos/sin buffers are
  non-persistent, so lazy growth no longer breaks strict checkpoint
  reloads.

### MINOR (selected)
- Tests: the always-true EOS assertion in `test_v5_model` is now a real
  per-element check (every position after the first EOS must equal
  `pad_token_id`); the no-calibration GPTQ path in `test_quantization`
  is labeled as the documented RTN fallback; new coverage for the
  quantized `.weight` property (identical to the forward effective
  weight), AWQ calibration path, MTP re-binding after quantization, and
  fp16/bf16 GPTQ forward.
- GRPO: sequence-level ratio clamped; k3 KL uses `expm1` to avoid
  catastrophic cancellation; generate continuation heuristic tightened.
- Engine/model: `_pad_caches` memo bounded; MTP path no longer silently
  drops `top_p`; cos/sin cast to the input dtype; version strings
  bumped to v5.3; NaViT boundary inputs raise clean `ValueError`.
- DualPipe: dead `num_micro_batches` parameter removed; `run_dual([])`
  raises a clear error; recompute saves/restores RNG state.

## v5.2 (2026-09-12) - Absorption, True GPTQ, Batched Inference

Feature release on top of the post-review v5.1 baseline. The unit suite
(`helioslm_v5/tests/test_v5.py`) passes 15/15 on CPU (13 v5.1 tests
unchanged + 2 new: `test_gptq_calibration`, `test_audio_sliding_window`);
the integration suite (`integration_test_v51.py`) passes 9/9.

### MLA weight absorption (`attention/mla.py`, `configs/config_v5.py`)
- `config.attention.use_absorption=True` (default ON): the KV cache stores
  only the shared latent `c_kv [B,1,L,kv_latent_dim]` and shared
  `k_rope [B,1,L,rope_head_dim]`; scores are computed as
  `(q·W_UK)·c_kv^T + q_rope·k_rope^T` with the output through `W_UV`.
- Real cache savings: 72 values/token on lite (-71.9% vs its 256-value MHA
  baseline) and 576 values/token on the full config (-97.66% vs 24,576 for
  64-head MHA). Absorbed vs non-absorbed outputs on identical weights
  differ by < 1e-4 (prefill + decode + post-truncation, verified in
  `test_mla_absorption`).

### True GPTQ Hessian error compensation (`quantization/standard_quant.py`)
- `GPTQLinear.from_linear(linear, group_size=128, bits=4,
  calibration_data=None, percdamp=0.01)`: with calibration activations it
  runs the real GPTQ algorithm — damped Hessian H = 2/N·X^T X, Cholesky
  inverse, column-by-column quantization in OBS order with quantization
  error propagated into not-yet-quantized columns (blocked lazy update);
  without calibration data it falls back to per-group RTN.
- Measured output reconstruction error (RTN -> GPTQ): 10.1% -> ~7.1% on
  real lite `lm_head` activations; 10.0% -> 3.3% on synthetic low-rank +
  noise data (`test_gptq_calibration`). (This entry originally mislabeled
  the 3.3% synthetic-data figure as "real lm_head activations"; corrected
  in v5.3 per review finding M-Q4.) Raw weight-space error can be slightly
  higher than RTN — inherent to minimizing the activation-weighted output
  error, documented in the module docstring.
- `QuantizationManager.quantize_model(..., calibration_data=...)` passes
  calibration data through (single tensor or per-layer dict).
- Quantized layers (`AWQLinear`/`GPTQLinear`/`FP8Linear`) now expose a
  `.weight` property (slow-path dequantize) so MLA weight absorption and
  other dense-weight consumers keep working on quantized models;
  `quantize_model` re-binds MTP's shared `lm_head`/`embed_tokens` after
  quantization.

### MTP speculative decoding: batch > 1 (`inference/mtp.py`)
- Batched drafting/verification with sequences grouped by cache length and
  per-sequence acceptance lengths.
- Rollback now truncates every cache tensor along dim 2 (no prefix
  recompute); EOS handled per row; early-finished rows right-padded with
  `pad_token_id`. Each batch row verified equal to per-row plain greedy.

### Inference engine: batched decode stepping (`inference/vllm_engine.py`)
- Continuous batching fully implemented: active requests are aligned to a
  common watermark with pad-token cache prefixes, and each decode step is
  one batched `[B,1]` forward. Engine output verified equal to
  per-request greedy `generate`; blocks remain leak-free.

### Streaming audio: sliding-window memory (`audio/streaming_encoder.py`)
- New `audio_max_memory_frames` (read via `getattr(config.multimodal, ...,
  1000)`, default 1000): each transformer layer's memory prefix is capped
  at this many frames; on overflow the OLDEST frames are dropped. Within
  the window, streaming output is numerically identical to the unbounded
  one-shot forward; `reset_state()` restarts cleanly.

### Known limitations (carried over / updated)
- DualPipe remains a single-process schedule simulation, not distributed.
- GRPO uses a sequence-level ratio/clip objective (not per-token).
- NaViT `forward_packed` is padding-based batching, not nested-tensor
  packing; no position-embedding interpolation beyond `vision_max_grid`.
- Resolved in v5.2: MLA weight absorption (now implemented, default ON),
  GPTQ Hessian compensation (implemented with calibration data), MTP
  batch-size-1 restriction (batched speculative decode supported).

## v5.1 (2026-09-12) - Post-Review Rewrite

Complete rewrite/fix pass following the full v5.0 code review
(`helioslm_v5_code_review.md`, 14 CRITICAL / 27+ MAJOR findings). Every
module was repaired and verified; the cross-module integration suite
(`integration_test_v51.py`) passes 9/9 and the rewritten unit suite
(`helioslm_v5/tests/test_v5.py`) passes 12/12 on CPU. Finding IDs below
refer to the review report.

### Model core (`model_v5.py`, `attention/mla.py`, `moe/sigmoid_moe.py`, `configs/config_v5.py`)
- **C1**: Fixed cached-decode attention mask — bottom-right-aligned causal
  mask merged with padding masks; `is_causal` fast path only when safe.
- **C2**: RoPE now uses absolute positions during cached decoding
  (`position_ids` default to `past_len..past_len+seq-1`).
- **C3**: V is a separate projection of the KV latent and is never
  RoPE-rotated (no more V=K copy).
- **M1/M2**: KV cache stores expanded per-head K_nope + V + shared k_rope,
  making decode O(1) per step; no double `kv_b_proj`. Weight absorption is
  documented as NOT implemented; `get_kv_cache_size()` reports truthful
  numbers.
- **M3**: RoPE cos/sin tables precomputed for a bounded budget and grown on
  demand (no more ~168 MB/layer 1M-position tables).
- **M4**: MLA head dims decoupled from `hidden_size / num_heads`;
  `hidden_size=4096` config uses 64 heads; divisibility validated.
- **M5**: Pre-norm architecture fixed — each sublayer input normalized
  exactly once (removed double-norming of the MoE input).
- **M6**: Aux-free balancing implemented as specified — `route_bias` only
  affects top-k selection (gating weights are bias-free), has
  `requires_grad=False`, and is nudged by fixed-step `update_bias()`.
- **M7/M8**: MoE dispatch vectorized (single sort by expert id, one sync);
  distributed device-limited path no longer crashes.
- **M9**: `generate()` is batch-safe (per-row EOS freezing with pad fill).
- **M10/M25**: paged block management moved to the inference engine layer
  (model keeps per-layer `past_key_values`; engine owns block accounting).
- **M11**: Padding `attention_mask` support throughout model and MLA.

### Training (`training/dualpipe.py`, `training/fp8_trainer.py`, `training/grpo.py`)
- **C4/M14**: DualPipe rewritten as an honest single-process simulation of
  the schedule (warmup / 1F1B / cooldown, recorded in `trace`) with
  gradient-correct backward via activation recomputation; dead
  `backward_buffers` removed; micro-batch-mean loss scaling.
- **C5/C6**: GRPO loss now carries gradients (grad-carrying logprob forward
  through the model) and rewards are aligned to answers per question group.
- **M12/M13/M18**: GRPO ratio is `exp(new − old_policy)`; KL uses
  DeepSeekMath's non-negative k3 estimator; the reference model is real,
  frozen, and eval-mode.
- **C7**: FP8 trainer zeroes gradients every step (no accumulation).
- **M15/M16/M17**: FP8 quantization is real (native `float8` cast or
  explicit round-to-nearest grid with straight-through estimator), E5M2
  gradient quantization via backward hooks, delayed dynamic scaling, AdamW
  over fp32 master weights with clipping.

### Inference (`inference/mtp.py`, `inference/paged_attention.py`, `inference/vllm_engine.py`)
- **C8/C9**: MTPDecoder matches the model's real
  `(logits, hidden, past)` contract; decode shapes fixed.
- **C10**: Real speculative decoding implemented — greedy/sampling
  verification against the main model, first-rejection truncation with
  correction token, bonus token on full acceptance, KV-cache rollback;
  `MTPGenerateResult` carries acceptance statistics. Verified:
  `generate(use_mtp=True)` output identical to plain greedy.
- **M22/M23/M24/m1-m3**: MTP transformer is causal-masked (no future-token
  leakage), modules are depth-indexed with chained hidden states, and
  embedding/LM head are shared with the main model.
- **C11**: Paged KV cache dtype follows the input dtype (or constructor
  override); reads cast to query dtype.
- **M19/M20**: Write path appends at `context_len` and allocates blocks
  itself (automatic across block boundaries); no more last-token clobber.
- **M21**: True reference-counted copy-on-write `fork()` — writes to shared
  blocks copy first; freeing a shared block no longer corrupts siblings.
- **M25/M26**: VLLMEngine rewritten around a real `Request` dataclass with
  `add_request`/`schedule`/`step`/`run`; continuous batching over unequal
  prompt lengths; incremental decoding via `past_key_values` (no O(L^2)
  recompute); blocks freed on finish (leak-free).
- **M27**: HPA recommendation uses unit-consistent load (utilization /
  memory ratio) and `current_replicas * load / target`.

### Multimodal & quantization (`vision/navit.py`, `audio/streaming_encoder.py`, `quantization/standard_quant.py`)
- **C12/C13/M28/M30**: Streaming audio encoder repaired (missing import,
  buffer shapes) with correct causal-conv input-tail state and per-layer
  causal memory prefixes — chunked streaming is numerically identical to a
  one-shot causal forward.
- **M29**: `process_stream` chunk size derived from sample_rate/hop_length
  (500 ms = 50 frames at 16 kHz / hop 160).
- **M31/M33**: NaViT uses factorized row/col position embeddings (no
  grid-stride collisions), raises `ValueError` beyond `vision_max_grid`,
  and `forward_packed` allocates on the input device.
- **C14/M32**: AWQ/GPTQ are real 4-bit per-group RTN quantization with
  packed storage and deterministic dequantize (AWQ supports odd
  `in_features`); biases preserved; FP8 path uses native `float8_e4m3fn`
  when available; unknown methods raise `ValueError`.

### Tests & docs
- **M34/M35/M36**: `tests/test_v5.py` rewritten — no swallowed exceptions,
  exit code 1 on any failure, lite-config CPU suite with numerical
  assertions (cache-vs-full-forward equivalence, bias/gating separation,
  CoW isolation, engine-vs-greedy equality, DualPipe gradient equality,
  quantization error bounds, streaming/causality, packed-mask correctness).
- **README claims audit**: removed or rewrote all unsupported numbers
  (93.3% KV reduction, 85-90% MTP acceptance, +80% throughput, +40%
  batching, -50% FP8 cost, 95% GPU utilization, "对标 o1", <200 ms latency);
  "vLLM integration" is now described as a vLLM-style engine; GPU
  monitoring described as in-memory metrics with optional Prometheus
  export.

### Known limitations (documented, not hidden)
- MLA weight absorption not implemented (expanded per-head cache).
- DualPipe is a single-process schedule simulation, not distributed.
- GPTQ has no Hessian error compensation (RTN only).
- GRPO uses a sequence-level ratio/clip objective (not per-token).
- NaViT `forward_packed` is padding-based batching, not nested-tensor
  packing; no position-embedding interpolation beyond `vision_max_grid`.
- MTP speculative decoding supports batch size 1 only.

## v5.0 - initial v5 release

Review-hardened core: MLA weight absorption, true GPTQ, strict
speculative sampling, NaViT + audio encoders (README headline for
v5.0–v5.4, moved here in v5.212). The v5.1 entry above lists the review
findings fixed on top of v5.0.
