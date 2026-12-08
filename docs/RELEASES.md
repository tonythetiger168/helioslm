# HeliosLM releases · 發行版本

This page lists the official HeliosLM releases and the history of the code
lines before them. 本頁列出 HeliosLM 正式發行版本與先前程式碼版本的沿革。

Release tags are `release-v<version>` (for example `release-v5.287`). The
older plain `v1.0`–`v1.40` tags mark the legacy plugin harness
([docs/LEGACY_HARNESS.md](LEGACY_HARNESS.md)) and are not product releases.

Build the release files from a checkout:

```bash
python scripts/build_release.py --out dist/release --sign-key <private key PEM>
# -> helioslm-<version>.tar.gz, helioslm-<version>-py3-none-any.whl,
#    RELEASE_NOTES.md, SHA256SUMS.txt, SHA256SUMS.txt.mldsa65.sig
```

Release files are signed with **ML-DSA-65** (FIPS 204), a post-quantum
signature 後量子簽章. The signature covers `SHA256SUMS.txt`, which lists the
SHA-256 of every other file. The public key is
[docs/release-signing/helioslm-release-mldsa65.pub.pem](release-signing/helioslm-release-mldsa65.pub.pem).

Note: "V1–V5" on this page are **code releases**. They are not the
proposed model generations v1.0 (0.5B) to v6.0 in the README's product
roadmap, none of which is trained.

## V5 — HeliosLM 5 (v{version}) · 正式版

**Status:** official release of the `helioslm_v5` code line (v5.0, 2026-09-12,
to v{version}). License Apache-2.0. Python ≥ 3.11; model code needs
`torch` and `numpy` (pinned in `requirements-ci.txt`); the hsh agent harness
imports with the standard library alone.

**What is in the package**

| Part | Contents |
|---|---|
| Model stack | MLA with weight absorption, sigmoid-gated MoE with auxiliary-loss-free balancing, hybrid Gated-Delta / KDA linear attention, sparse attention, MTP; `lite` / `mid` / `full` presets |
| Training | pretraining, FP8, GRPO, Muon, distillation, continued pretraining / SFT / LoRA of open Hugging Face bases (`examples/cpt_hf.py`, `examples/sft_hf.py`) |
| Serving and export | paged engine, speculative decoding, quantization (GPTQ / AWQ / MXFP4), GGUF Q8_0 / Q4_K export, llama.cpp-compatible export, per-GPU-memory tier packages |
| Agent harness (hsh) | tool loop with append-only session log, presets, skills, MCP, web UI (`python -m helioslm_v5.hsh.web --open`) |
| Decision layer | calibrated confidence for acting models: DecisionHead, TrustGate, deterministic grounding |
| HDL track | Verilog / SystemVerilog / UVM benchmark harness, data tools and training recipes |

**Verify the download (post-quantum signature) · 驗證下載檔**

```bash
pip install "cryptography>=48"        # ML-DSA support
python scripts/release_sign.py verify \
    --pub docs/release-signing/helioslm-release-mldsa65.pub.pem \
    SHA256SUMS.txt SHA256SUMS.txt.mldsa65.sig   # -> OK: ML-DSA-65 signature valid
sha256sum -c SHA256SUMS.txt           # macOS: shasum -a 256 -c SHA256SUMS.txt
```

**Install**

```bash
pip install helioslm-{version}-py3-none-any.whl      # helioslm_v5 package
pip install -r requirements-ci.txt                   # torch / numpy for model code
python -m helioslm_v5.hsh.web --open                 # agent harness web UI
```

`examples/`, `agent/`, `benchmarks/` and `checkpoints/` are not in the wheel;
use the source archive or a checkout for them.

**Models that ship with this release (preview builds based on Google Gemma 4)**

| Model | Where | Notes |
|---|---|---|
| HeliosLM TW E4B (L-Edge / L8 / L16) | https://helioslm.pages.dev/ | GGUF Q4_K / Q8_0, base model (continues text) |
| HeliosLM TW 26B-A4B (L24 / L48+ / L128) | https://helioslm.pages.dev/ | GGUF Q4_K / Q8_0 / F16, instruction-tuned, thinking off by default |
| Mac builds (MLX) | https://helioslm.pages.dev/ | Apple Silicon |
| HDL preview | https://helioslm.pages.dev/hdl/ | Verilog / SystemVerilog assistant |
| helioslm-chat-e4b | https://huggingface.co/chienhsinlin/helioslm-chat-e4b | chat model |
| helioslm-guard-e4b | https://huggingface.co/chienhsinlin/helioslm-guard-e4b | safety classifier |
| helioslm-asr-tw-v6m, helioslm-asr-tw-v5 | https://huggingface.co/chienhsinlin | Taiwanese speech recognition |
| helioslm-tw-eval | https://huggingface.co/datasets/chienhsinlin/helioslm-tw-eval | evaluation data |

Each download page package has a `manifest.json` with sizes and SHA-256.
Run steps: [docs/LOCAL_RUN.md](LOCAL_RUN.md).

**Known limitations:** the HeliosLM-architecture checkpoints in this
repository are small pilots; the downloadable models above are built on an
open base model, not trained from scratch. See the README's Known
Limitations and `helioslm_v5/CHANGELOG.md` for the full change history.

## Code history before V5 · V1–V4 沿革

These lines were early prototypes. They were removed from the tree on
2026-09-12 (commit `8fbb9346`) when `helioslm_v5` became the only code line,
and they are not released or supported. Their files remain in the git
history only (root commit `ad634d24`).

| Line | Date | What it was |
|---|---|---|
| V1 (1.0.0 → 1.0.2) | 2026-09-07 | first prototype package (`helioslm/`): attention / MoE / retrieval / tool-use modules as skeletons; 1.0.2 was a hardening patch (sandboxed code execution and four other critical fixes) |
| V2 | 2026-09-07 – 09-08 | training prototype (`helioslm_phase2/`): data pipeline, training loop, alignment, evaluation |
| V3 | 2026-09-08 | serving prototype (`helioslm_phase3/`): API server, quantization, inference, safety, monitoring, deployment |
| V4 (4.0 → 4.1.0) | 2026-09-08 | multimodal and agent prototypes (`helioslm_phase4/`, `helioslm_phase5/`); 4.1.0 fixed grouped-query attention, KV-cache generation and MoE routing and added an OpenAI-compatible API, Docker and Kubernetes manifests |
| V5 (5.0 → 5.4) | 2026-09-12 | rewrite as `helioslm_v5/` after a full code review; see [V5.1](V5.1_FIXES_REPORT.md)–[V5.4](V5.4_FIXES_REPORT.md) fix reports |
