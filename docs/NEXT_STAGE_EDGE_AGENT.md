# Next-stage edge agent and inference acceptance (2027-01-02)

Scope: user-supplied technical presentation screenshots, reviewed on
2027-01-02. The presentation describes tiered experts, CPU/GPU scheduling,
low-bit LUTs, deferred expert computation, chunked KV memory, speculative
drafting, recurrent transformer layers, hardware-aware model selection and
a proactive harness. No source implementation, benchmark logs, exact
checkpoint hashes, hardware configuration or license were supplied.
Treat those descriptions as research hypotheses, not replicated results.
Implement independently against public specifications and verified licenses.

Keep at most three active development lines. Finish the existing correctness
and CI work first. No paid compute, model downloads, production deployment
or claims of hardware performance are authorized by this plan.

## A — Memory-aware native MoE serving (first implementation priority)

Baseline: `examples/native_moe.py` uses GQA and grouped/batched/blocked expert
dispatch; `helioslm_v5/src/inference/expert_store.py` offers a bit-exact disk
tier and LRU, not heterogeneous CPU/GPU execution. The 1.2B M0 ablation comes
before scaling to 3B/8B/16B. Native 0.5B is the first trained baseline; do not
describe the planned MoE checkpoints as trained.

1. **Hot/warm/cold expert paging:** implement a budgeted per-layer residency
   and prefetch policy; hot experts on GPU, warm on RAM/CPU, cold on SSD.
   Keep shared experts resident; use a trace-driven CPU simulation before
   real device transfers. Track per-tier bytes, hit rates, faults, PCIe
   traffic and evictions. Compare LRU against count/recency policies on
   identical routes and verify no dropped or duplicate slots.
2. **CPU + GPU overlap:** use bounded queues and explicit dependency events
   for expert jobs; retain exact residual fusion at each layer in the
   default route. CPU oracle compares logits and route/gradient behavior
   against same-weight blocked dispatch; CUDA test must measure transfer,
   kernel and synchronization separately. Detect starvation, timeout,
   cancellation and OOM, falling back without silently losing expert work.
3. **2-bit CPU LUT:** implement scalar dequantized matmul oracle and inspect
   a separately licensed LUT kernel only after profiling. Compare 2/4/8-bit
   storage including scales, table bytes, quality and p95 latency. Keep
   quantized cold weights opt-in: they are not bit-exact.
4. **Deferred experts:** approximation experiment only. Deferring an expert
   residual by 2–4 layers changes the model function; it is not equivalent
   to asynchronous exact execution. Require a separate trained or calibrated
   candidate, matched same-task quality and reproducible loss/rollback.
   No default activation based on throughput alone.

Acceptance: CPU FP32 same-weight exact path within atol/rtol 1e-5; greedy
tokens agree away from ties. For inference-only quantized/deferred arms,
pre-register tolerated relative held-out bpb regression <= 1% and task
accuracy change <= 1 percentage point; threshold failure stays a negative
result. When authorized, profile RTX 4060 8 GB (target peak <= 7 GiB with
fallback); separate 12 GB and higher-memory results. Report prefill and
decode median/p95, CPU RAM, VRAM, SSD and power; no speedup requirement is
inferred from the presentation. Use 0.5B/synthetic traces before real MoE
checkpoints are available.

## B — Long context, speculative decoding and recurrent research

Baseline: existing `src/attention/kv_compress.py` implements causal
compressed-window references; MLA, KV q8/q4 serving/export and MTP
`src/inference/mtp.py` already exist. Do not duplicate them.

1. **Hierarchical KV blocks:** retain sink and recent exact-window tokens;
   index sealed historical blocks without cross-request leakage. Add a
   group-scaled 4-bit KV reference as an ablation, including scale bytes,
   metadata, padding and outlier escape storage. Compare FP16, q8, q4 and
   compressed variants independently; distinguish payload memory from
   actual peak VRAM. Start at 4K/16K/64K; promote 256K/1M only after actual
   memory, retrieval and causal tests on available hardware. Record
   passkey/ruler, multi-turn tool use, mask/pad, reset, rollback and
   eviction parity. Never select approximate attention silently.
2. **Cascaded drafts:** extend existing MTP verifier with a bounded
   independent masked/block-draft candidate. Do not presume acceptance
   counts; compare greedy tokens to no speculation, verify stochastic
   distribution when supported, rejection/cache rollback and termination.
   Compare accepted tokens per target forward, draft overhead and p95
   decode. Preserve original tokens through exact verification.
3. **Loop/recurrent transformer:** separate weight-sharing/depth-ablation
   research at toy scale. Compare 1/2/4 loops to parameter- and
   compute-matched baselines, track stability and latency. Requires
   training; cannot apply repeated layers to a deployed checkpoint and
   claim accuracy improvement without evidence.

CPU-first commands: native MoE dispatch suite, existing MLA/packed-position
oracles, KV compression/causal tests and MTP tests. Each new mechanism gets
a small deterministic equivalence or quality oracle, immutable data hashes,
candidate configs, seeds, and failure/skip accounting. CUDA kernels only
after CPU pass; FP4 acceleration requires capability probing and an actual
supported kernel, not just a GPU name.

## C — Hardware-aware routing and safe proactive harness

The application integration belongs in AIOS/AI Gateway. HeliosLM supplies
a portable model capability and benchmark receipt; clients own user
authorization, durable scheduling, and OS/tool execution.

- **Model Autopilot:** enumerate only trusted, locally installed model and
  engine candidates with license/checkpoint/tokenizer hashes; detect CPU
  ISA, RAM, GPU/VRAM, backend and supported quant/KV formats. Filter using
  available memory including KV and runtime reserves, required context,
  tool-call correctness and measured quality/liveness. Rank eligible
  candidates by fixed-task accuracy and latency; emit explainable reasons
  and allow override. Failed or unmeasured candidates cannot be marked
  verified. Offline smoke test small model; no automatic downloads.
- **Agent queue:** bounded per-user queue with cancellation, deadlines,
  fairness and resource leases; while a task awaits a tool, release compute
  where safe, preserve session isolation and idempotent tool receipts.
  Existing hsh reversible compaction/recall work is a prerequisite, not
  something to reimplement. Test restart, concurrent requests, duplicate
  actions, timeout and correct tool call termination.
- **Proactive events:** silence by default, explicit opt-in scopes, quiet
  hours, dedupe, rate limit, notification audit; require user confirmation
  for externally consequential actions. Measure false interruptions,
  missed important events and perceived utility, not notification count.
- **Self-improvement:** offline feedback and candidate experiments with
  immutable baseline, holdout and rollback; no automatic execution rights,
  weight changes, or prompt/config promotion based only on self-score.

Acceptance: synthetic device cases (8/12/24/48 GB and CPU-only), mock
tool loop timeouts, deterministic selection, evidence-based abstention;
validate actual GPU and engine separately. CPU-only receipt must never
claim real hardware performance. For product rollout, use contract tests
in downstream repositories and then explicitly authorized device testing.

## Milestones and promotion

| Milestone | Deliverables | Promotion gate |
|---|---|---|
| M1 | Exact tier planner, trace replay, model-selection receipt | CPU correctness, budget bounds, CI |
| M2 | CPU/GPU overlap, profiling, quantized KV and draft verifier | Same-weight oracle, measured device/quality evidence, CI |
| M3 | LUT, deferred experts, loop depth and proactive queue trials | Matched baselines, preregistered quality targets, privacy and tool-safety gates |

Every implementation PR must be scoped to one item, with local regression
and successful hosted CI on its exact head before squash merge. Separate
CPU reference, simulated device, real-device, and trained-model evidence.
Do not initiate paid runs without explicit approval.
