# Native training status — 2026-12-13

The native architecture has 496,051,200 parameters, random initialization,
36 layers, width 1024, GQA 16/4, and a 32,768-entry vocabulary. Configuration
context is 32K; this is not a trained-context quality acceptance claim.

## Completed groundwork

- Native architecture and small CPU gradient/causality/reference tests.
- Bounded synthetic-token CPU/CUDA runner (maximum one million parameters).
- Complete model/AdamW/data cursor/CPU and selected-device CUDA RNG checkpoints.
- Same-filesystem checkpoint publication; no existing directory overwrite.
- Changed data/source/runtime and damaged checkpoint rejection.
- Cross-process CUDA resume test, explicitly skipped on CPU-only hosts.
- Historical review-bundle source integrity audit, which never authorizes training.
- Bounded, resumable shard trainer `examples/native_pretrain.py` (v5.294): exact
  kill/resume, run-identity refusal, step/time/disk bounds, `--bench-steps` capacity probe.

## Missing before a full-size run

1. Accepted pretraining corpus with source rights, family splits, deduplication,
   benchmark isolation and Traditional Chinese/Taiwan coverage. Historical review
   evidence is not an accepted pretraining corpus.
2. Frozen self-trained tokenizer and actual shard digests/loader cursor contract.
3. Production trainer with bounded steps/time/disk, full-size memory accounting,
   measured optimizer-step throughput and independent backup/restore evidence.
4. Real trained checkpoint, fixed held-out math/code/Chinese evaluation, generation,
   quantization and hardware acceptance. No superiority over Gemma is established.

Full-size evidence remains a random-weight BF16 forward pass, not an optimizer
step. Tiny recovery tests and earlier small pilots do not establish formal
0.5B training completion. H4/H5 Gemma-derived checkpoints are a separate track.

Checkpoint hashes detect accidental damage, not authenticity. Restore only locally
trusted checkpoints. Publication is not a power-loss durability or multi-writer
guarantee. Global RNG is not concurrent-run isolation. No AMP/DDP, official shard
loader or CUDA device remapping is supported. The source-bound schema intentionally
does not migrate checkpoints after implementation changes.

Run focused checks with:

```sh
python -B -m pytest helioslm_v5/tests/test_native_05b.py helioslm_v5/tests/test_native_cpu_runner.py helioslm_v5/tests/test_native_cuda_runner.py helioslm_v5/tests/test_native_corpus_review_audit.py -q -p no:cacheprovider
```

No private corpus, checkpoints, credentials or paid resources are included.
