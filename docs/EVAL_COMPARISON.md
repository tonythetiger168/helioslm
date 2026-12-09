# Offline paired evaluation comparison audit

`helioslm_v5.eval.eval_comparison.audit_comparison` and the source-checkout CLI
`examples/analyze_eval_comparison.py` audit two saved generation evaluations using
Python's standard library only. They do not run a model or contact a service.
The tool applies to small CPU correctness probes as well as 1B–16B MoE runs.

## Commands and exit codes

```bash
# Comparing checkpoints: every other declared condition and paired plan must match.
python examples/analyze_eval_comparison.py --baseline baseline.json \
  --candidate candidate.json --vary checkpoint_sha256 --out comparison.json

# Comparing recommended configurations with different output budgets:
python examples/analyze_eval_comparison.py --baseline baseline.json \
  --candidate candidate.json --comparison-kind recommended_config \
  --vary mode --vary temperature --vary max_new_tokens --out comparison.json

# Offline regression suite; no torch, GPU or pytest installation required.
python -m unittest helioslm_v5.tests.test_eval_comparison -v
```

Exit **0** means declared settings and coverage are comparable under the stated
controls; it does **not** mean the candidate improved. Exit **1** writes a
`not_comparable` report with reasons and a null `accuracy_delta`. Exit **2** means
malformed input or an I/O error. Without `--out`, the report goes to stdout.
The CLI refuses to overwrite either input, including symlink/hardlink aliases.
Reports preserve each run's config/plan; the CLI also computes SHA-256 digests of
the exact input file bytes so a report can be tied to its archived inputs.

The default `equal_budget` kind always requires matching `max_new_tokens`, even
if listed in `--vary`. `recommended_config` permits explicitly declared budget
differences and displays them in `changed_fields`; differences in several
conditions cannot establish which condition caused a score change. Both kinds
require explicit `--vary` for every differing field. A same-token-cap comparison
does not imply equal compute, latency or actual generated length.

## Input schema (version 1)

Each JSON file has exactly these five top-level fields:

| Field | Required content |
|---|---|
| `schema_version` | Integer `1` |
| `evidence_type` | `model_run` for saved model outputs; `schema_fixture` for synthetic schema tests |
| `config` | Object with the fields below; a missing field blocks comparison |
| `plan` | Nonempty unique `question_ids` (strings), nonempty unique nonnegative integer `seeds`, positive integer `samples_per_question` |
| `records` | List with one attempt per question × seed × sample index in the plan |

| Config fields | Type / meaning |
|---|---|
| `checkpoint_sha256`, `tokenizer_sha256` | 64 lowercase hexadecimal characters; digest of the exact weights/tokenizer artifact or a canonical file manifest for a multifile artifact |
| `corpus_sha256`, `prompt_sha256` | Same digest format; exact evaluation corpus and rendered-prompt manifest (including chat template/system prompt) |
| `harness_revision`, `grader_revision` | 40 lowercase hexadecimal characters; exact source commits |
| `mode` | `thinking`, `non_thinking`, or `not_applicable`; no inferred mode |
| `temperature`, `top_p`, `top_k` | Finite temperature ≥ 0; finite top-p in (0, 1]; integer top-k ≥ 0 (0 means disabled) |
| `presence_penalty`, `repetition_penalty` | Finite numbers; repetition penalty > 0; use the runtime's neutral values when disabled |
| `max_new_tokens`, `n_shot` | Positive integer output cap; nonnegative integer few-shot count |
| `stop_sequences` | Unique nonblank strings in a list; `[]` if none; order must match |
| `dtype`, `runtime`, `hardware` | Nonblank strings; record precision, runtime **with version/options** and actual hardware |

Unknown fields and malformed supplied values are rejected, rather than silently
ignored. Boolean values are not accepted as integer/float settings. NaN, infinity
and duplicate JSON keys are rejected. For runtime-specific settings without a
dedicated field (e.g. quantization, seed handling, reasoning-effort flags), encode
them canonically in `runtime`. Do not omit an active setting. This schema is
intentionally conservative: tokenizer, corpus, prompt, harness, grader and n-shot
changes cannot be waived using `--vary`; design a separate evaluation for them.

Record example (illustrative, not measured evidence):

```json
{
  "question_id": "q1", "seed": 0, "sample_index": 0,
  "text": "saved generated answer", "finish_reason": "stop",
  "correct": true, "output_tokens": 4, "repeated": false
}
```

`sample_index` is zero-based and less than `samples_per_question`. `text`,
`finish_reason` (`stop`, `length`, `error`) and `correct` (boolean or null) are
required. `output_tokens` (nonnegative integer no larger than the declared cap)
and `repeated` (boolean) may be absent/null, which means unknown. Map runtime
timeouts/failures to `error` and save the attempt; do not drop it. Preserve enough
raw output to explain the grade; the auditor does not regrade the text or detect
repetition itself. Freeze the repetition detector in the grader revision.

## Metrics and evidence boundaries

- All planned attempts must be present with unique, valid question/seed/sample
  keys. Question and seed list order is immaterial; the paired sets and sample
  counts must match between runs. The denominator is **all planned attempts**,
  never just successful outputs.
- Empty/whitespace output and `error` count as incorrect even if `correct=true`.
  `length` and repeated outputs remain in the denominator using their grades;
  the report counts both conditions. Categories may overlap.
- Missing attempts or unknown grades on nonempty, nonerror outputs make accuracy
  unavailable and block comparison. Known empty/error failures do not require a
  grade. No pass@k or per-question bootstrap significance is inferred from the
  arithmetic mean over attempts.
- Missing token counts or repetition observations make the corresponding metric
  null, not zero. They do not prevent comparison of otherwise complete grades.
  Reports include expected/observed/missing attempts, empty/error/truncated/
  repeated counts, unknown observations, mean generated tokens and accuracy.
- `schema_fixture` suppresses both the correct count and accuracy/delta. Mixing
  fixtures with model runs blocks comparison. A fixture can test the audit and
  CLI, but cannot validate a model, a throughput claim or training stability.
- Provenance is **declared only**. Matching hashes/metadata are not independent
  verification of loaded weights, actual sampler settings, data contamination,
  grader correctness or reproducibility. The auditor does not open artifacts to
  recompute their hashes. Archive the exact inputs and raw logs with each report.
- This does not replace `eval/prereg.py`: preregister the task/splits/controls,
  retain question-level paired scores and use its gate/statistical procedures for
  an improvement claim. Existing API cost accounting is separate.

For a minimal CPU/CI experiment, export two copies of a tiny fixed-question run,
verify an identical comparison exits 0, remove one attempt or change temperature
without `--vary` and require exit 1 with a null delta. The regression suite also
covers duplicate attempts, fixture policy, malformed data, unknown metrics and
output-file protection. These are audit acceptance criteria, not model scores.


## Capturing counters from the hsh OpenAI-compatible adapter

Future exporters using `LLM.call` should copy
`result["evaluation_observation"]["output_tokens"]`, not the historical
zero-filled `result["usage"]["output_tokens"]`. For compatible streaming
endpoints, observations require one final usage-only chunk before `[DONE]`
([Chat Completions streaming contract](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create));
partial or nonconforming streams have unknown counts in this field. Explicit
integer zero is still observed. A JSON response to a streaming request uses
the nonstreaming rule. A missing or invalid count is null, not a failed grade.

Archive requested and provider-reported model identities separately from the
comparison input (whose schema is unchanged). `reported_model` is an unverified
provider label, not proof of checkpoint revision; conflicting stream labels
yield null. `reasoning_tokens` is a separately reported detail, not added to
`output_tokens`. These counters do not calculate billable tokens or cost; retain
raw provider accounting, disjoint billing buckets, and a matching rate card
before making cost claims.
