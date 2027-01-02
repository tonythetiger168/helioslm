# Native MoE acceptance: CPU-first (v5.300)

These are diagnostic gates for the proposed 1.2B/3B/8B/16B native MoE
route, not release or training evidence. No paid GPU or external service
is required for the small probes. Do not start larger training on an 8 GB
GPU: even the M0 full AdamW state alone is approximately 19 GB before
activations. Native MoE currently uses GQA; the existing v5 MLA is separate.

## P0 — dispatch correctness

`python -m pytest -q helioslm_v5/tests/test_native_moe.py -k dispatch_paths_agree -s`

Fixed seed, same weights and input IDs, FP32 blocked reference. Compare
batched, explicit grouped fallback and grouped algorithm with an independent
segment-wise matrix multiplication oracle. Check logits, every parameter
gradient (including absent gradients), and two grouped calls per MoE layer.
If a native grouped_mm API exists, separately wrap and call it, rather than
substituting the oracle. Tolerance: absolute and relative 1e-5; all observed
gradients finite. Without that API, the diagnostic explicitly reports
"native kernel unavailable"; algorithm/fallback tests are not native-kernel
evidence. CUDA throughput and numerical correctness remain separate.

## P1 — training/routing reliability and active-compute proxy

`python -m examples.native_moe_ablation --steps 1000`

This is a bounded CPU-only synthetic diagnostic, with 3 fixed seeds per
configuration (9 short runs), batch size 2, sequence length 12,
8 experts/top-2, 3 layers, FP32, and training/validation RNGs separated.
The no-bias and heuristic arms use the same initialization and synthetic
token stream per seed; the dense arm matches native active-parameter count
within 1% and uses the same token budget. This is a FLOPs *proxy*, not
measured compute or a real-corpus quality comparison.

Record capacity-slot conservation before each bias update, count reset
after update, last min(100, steps) per-layer expert histogram, population
CV, normalized entropy, Gini, idle experts, held-out next-token loss and
nonfinite gradients. Routing diagnostic target: median across seeds of mean
layer CV at least 20% lower than the no-bias baseline, no zero-load expert
in any candidate window, and each paired loss ratio <= 1.01. Dense-proxy
diagnostic target: median paired loss ratio <= 1.01.
Use `--steps 2` for smoke (not an acceptance-quality sample); default 100
is a shorter diagnostic. Save the JSON output with exact SHA, torch version
and command. Failed thresholds are evidence of a negative result, not a
reason to weaken the gate.

Actual M0 promotion requires a licensed fixed real training/holdout corpus,
equal-token and separately compute-matched schedules, at least three seeds,
fixed tokenizer and evaluation, loss/bpb plus throughput and peak memory.
No M0-scale run is authorized by this document.

## P2 — attention and evaluation

Before proposing MLA for the native decoder, run existing v5 MLA reference,
absorbed projection, left-padding and packed-position checks:

`python -m pytest -q helioslm_v5/tests/test_v5_cases.py -k 'mla or packed_positions'`

The expanded tests compare each mode's causal prefix after perturbing only
future tokens, same-weight absorbed/expanded input and parameter gradients
(FP32 tolerance 1e-4 for existing v5 MLA), and logical KV payload bytes
against an independently calculated same-dtype GQA and MHA baseline.
The saving versus MHA is not interchangeable with the saving versus GQA,
and logical bytes are not measured peak VRAM.

For a future native MLA candidate, keep the MoE, data, optimizer and context
fixed; compare dense-reference and absorbed MLA outputs/gradients/cache
decoding on identical weights with causal and padding masks. Only compare
GQA vs MLA quality on matched training runs, not unrelated random weights.
Targets: FP32 oracle absolute/relative error <= 1e-5, exact greedy decode
where logits are not tied, no future-token leakage, measured KV bytes/token
at least 50% lower than GQA for the chosen configuration, held-out bpb
regression <= 1%, and local peak memory <= 7 GiB on the RTX 4060 8 GB
if later authorized. Report short/long context prefill and decode separately
with warmup and median/p95 times; no speedup claims without measurements.

For model evaluation, preserve dataset/tokenizer/checkpoint hashes and
paired examples; check lm-harness native load and tokenizer SHA refusal
using the existing native pretrain and native MoE suites. Record missing,
failed and truncated attempts in the denominator. Do not conflate a passing
CPU oracle with model quality, real CUDA grouped-mm performance, or live
deployment validation.

## Next-stage research

See [edge agent and inference acceptance](NEXT_STAGE_EDGE_AGENT.md) for
CPU-first expert tiering, long-context inference and hardware-aware routing.
