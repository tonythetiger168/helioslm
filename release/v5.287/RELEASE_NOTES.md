## V5 — HeliosLM 5 (v5.287) · 正式版

**Status:** official release of the `helioslm_v5` code line (v5.0, 2026-09-12,
to v5.287). License Apache-2.0. Python ≥ 3.11; model code needs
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
pip install helioslm-5.287-py3-none-any.whl      # helioslm_v5 package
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
