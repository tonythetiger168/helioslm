---
license: apache-2.0
tags:
- helioslm
- rlcd
- calibrated-decisions
- decision-layer
- agentic-rl
- mixture-of-experts
- reference-implementation
pipeline_tag: text-generation
---

# HeliosLM（羲和）

Open LLM architecture techniques (latent attention, mixture-of-experts, linear attention, multi-token prediction) in pure PyTorch, where every mechanism ships with an oracle test and everything runs on CPU. The continued-pretraining models built with this stack are based on Google Gemma 4.

> 中文名「羲和」：中國神話中駕日車的太陽神，對應希臘的 Helios。標語「知止」（《大學》「知止而后有定」）：可驗證的機制，加上知道自己何時可能出錯、該停下來的決策層。

[![CI](https://github.com/tonythetiger168/helioslm/actions/workflows/ci.yml/badge.svg)](https://github.com/tonythetiger168/helioslm/actions)
![Tests](https://img.shields.io/badge/tests-unit%20%2B%20integration%20%2B%20oracle-brightgreen)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch%20(pure)-ee4c2c)

## Current release · 正式版：HeliosLM V5 (v5.287)

**HeliosLM V5** is the official release of this code line (`helioslm_v5`, v5.0 to v5.287): source archive, Python wheel and SHA-256 checksums on the [GitHub Releases page](https://github.com/tonythetiger168/helioslm/releases), built with `python scripts/build_release.py` and signed with the post-quantum ML-DSA-65 signature (FIPS 204; 後量子簽章, verify steps in the release notes). Release notes, the models that ship with it, and the history of the earlier V1–V4 prototypes are in **[docs/RELEASES.md](docs/RELEASES.md)**. 正式發行內容、可下載模型清單與 V1–V4 沿革見該文件。

**Model demo** — the L24 package (HeliosLM TW 26B-A4B, GGUF Q4_K, based on Google Gemma 4) answering in Traditional Chinese on an RTX 3090 through `llama-server` and `python examples/chat_stream.py "<question>"` (the answer text and timing are the recorded stream):

![HeliosLM model demo](https://github.com/tonythetiger168/helioslm/raw/main/docs/demo.gif)

**Harness demo** — the hsh web UI (`python -m helioslm_v5.hsh.web --openai-base http://127.0.0.1:8080/v1`) driving the same model with tools in a sample workspace, recorded as it ran:

![hsh harness demo](https://github.com/tonythetiger168/helioslm/raw/main/docs/harness_demo.gif)

## What's here

| Part | What it is | Entry point |
|---|---|---|
| **Model stack** | MLA with weight absorption, sigmoid-gated MoE with auxiliary-loss-free balancing, hybrid Gated-Delta / KDA linear attention, CSA / DSA sparse attention, MTP; `lite` / `mid` / `full` presets | `helioslm_v5/src/model_v5.py`, `helioslm_v5/configs/config_v5.py` |
| **Training** | Pretraining, FP8, DualPipe simulation, GRPO, Muon, distillation; continued pretraining and SFT of open Hugging Face bases | `helioslm_v5/src/training/`, `examples/cpt_hf.py`, `examples/sft_hf.py` |
| **Serving + export** | vLLM-style paged engine, speculative decoding, quantization; GGUF export and per-VRAM-tier packages for llama.cpp / Ollama | `helioslm_v5/src/inference/`, `helioslm_v5/src/export/`, `examples/package_hf.py` |
| **Agent harness (hsh)** | Runs a model in a loop with tools: append-only session log, presets, skills, MCP, web UI | `helioslm_v5/hsh/`, `python -m helioslm_v5.hsh.web --open` |
| **Decision layer** | Calibrated confidence for acting models (RLCD): DecisionHead, TrustGate, deterministic grounding | `helioslm_v5/agent/`, `helioslm_v5/src/decision_head.py` |
| **HDL track** | Verilog / SystemVerilog benchmark, data and RL for chip-design models | `helioslm_v5/eval/hdl_bench.py`, `examples/hdl_bench_run.py`, [docs/HDL_BENCH.md](https://github.com/tonythetiger168/helioslm/blob/main/docs/HDL_BENCH.md) |

**Status:** the code is a correctness-focused reference implementation. The models you can download and run today are preview builds based on Google Gemma 4, listed under [Local models](#local-models-by-gpu-memory). HeliosLM's own from-scratch generations (v1.0–v6.0) are planned and not trained yet; see [Product roadmap](#product-roadmap-proposed-not-a-release-claim) and [Known Limitations](#known-limitations).

## Local models (by GPU memory)

本機模型：依顯示卡記憶體選擇套件，下載頁 **https://helioslm.pages.dev/** 。

Preview packages that run locally today. Every tier is a GGUF file for llama.cpp or Ollama, zipped with an Ollama `Modelfile`, a README with the run commands and a `manifest.json` (sizes and SHA-256). All of them are **based on Google Gemma 4**: the CPU and 8–16 GB tiers use HeliosLM TW E4B (continued pretraining on Traditional Chinese text), and the 24 GB and larger tiers use HeliosLM TW 26B-A4B (an instruction-tuned mixture-of-experts model with about 4B active parameters per token, which answers directly by default, with thinking off).

| Tier | Memory | Example hardware | Model | Format | File size | Context |
|---|---|---|---|---|---:|---|
| **L-Edge** | CPU, ≤ 8 GB RAM | laptop CPU, Raspberry Pi 5 | HeliosLM TW E4B | GGUF Q4_K | 4.94 GB | 8K |
| **L8** | 8 GB VRAM | RTX 4060, 3060 Ti | HeliosLM TW E4B | GGUF Q4_K | 4.94 GB | 32K |
| **L16** | 12–16 GB VRAM | RTX 3060 12GB, 4070, 4060 Ti / 5060 Ti 16GB | HeliosLM TW E4B | GGUF Q8_0 | 7.43 GB | 32K |
| **L24** | 24–32 GB VRAM, or 32 GB unified memory | RTX 3090, 4090, 5090; 32 GB Mac / Ryzen AI Max+ 395 | HeliosLM TW 26B-A4B | GGUF Q4_K | 15.64 GB | 32K |
| **L48+** | 48–96 GB VRAM, or 64–96 GB unified memory | RTX PRO 6000 96GB, 2× 24 GB, 64–96 GB unified memory | HeliosLM TW 26B-A4B | GGUF Q8_0 | 25.02 GB | 128K |
| **L128** | 128 GB unified memory | NVIDIA DGX Spark, Ryzen AI Max+ 395, Mac 128 GB | HeliosLM TW 26B-A4B | GGUF F16 | 47.04 GB | 128K |
| **L256 / L512** | 256 / 512 GB unified memory | Mac Studio / Ultra-class Macs | — | — | — | planned (規劃中) |

A chip-design preview for Verilog / SystemVerilog, also based on Google Gemma 4, is on its own page: **https://helioslm.pages.dev/hdl/**.

### 如何下載並在本機執行 · How to run it locally

完整說明（繁體中文）：**[docs/LOCAL_RUN.md](docs/LOCAL_RUN.md)**，下載頁上也有同樣的步驟。

1. **選檔**：依顯示卡記憶體（VRAM）對照上表；Mac 依統一記憶體：8 GB → L-Edge、16 GB → L8、24 GB → L16、32–48 GB → L24、64–96 GB → L48+、128 GB 以上 → L128。沒有獨立顯示卡或 Intel Mac 用 L-Edge（只用 CPU）。
2. **下載、驗證、解壓**：從下載頁複製連結，`curl -L -O <連結>`；用 `Get-FileHash`（Windows）、`sha256sum`（Linux）或 `shasum -a 256`（macOS）核對 `packages.json` 的 SHA-256；Windows 用 `tar -xf <zip>`，Linux / macOS 用 `unzip <zip>`。
3. **安裝工具（三選一）**：LM Studio（圖形介面，匯入 zip 裡的 `.gguf`）、Ollama（ollama.com）、llama.cpp（`winget install llama.cpp` 或 `brew install llama.cpp`）。
4. **執行**（在解壓後的資料夾內）：

```bash
# 對話模型（L24 起，26B-A4B）：啟動後開 http://127.0.0.1:8080
llama-server -m helioslm-tw-26b-a4b-l24-Q4_K.gguf -c 32768 -ngl 99 --reasoning-budget 0 --port 8080
# 基底模型（L-Edge / L8 / L16，E4B）：給一段開頭，讓它接著寫
llama-completion -m helioslm-tw-e4b-l8-Q4_K.gguf -c 32768 -ngl 99 -n 256 -p "台灣的夜市文化"
# Ollama
ollama create helioslm-tw-26b-a4b-l24 -f Modelfile && ollama run helioslm-tw-26b-a4b-l24
```

The E4B tiers (L-Edge, L8, L16) are base models: they continue text and are not tuned for chat. For chat, use L24 or larger; a 12–16 GB card can run L24 with `--cpu-moe` and 32 GB or more of system RAM.

On a 16 GB card the 26B-A4B Q4_K file also runs with llama.cpp's `--cpu-moe` (expert weights in system RAM); each package README lists that and the KV-cache flags.

> **Preview builds (預覽版):** these are early pilots that have not passed the release evaluation yet, and no scores are claimed for them here. The packaging tooling is described under [Deployment series](#deployment-series-proposed-2026-10-23).


## Who is this for?

| You are... | What HeliosLM gives you |
|---|---|
| **A learner** who wants to understand MLA, MoE routing, DualPipe, speculative decoding | Annotated, review-hardened PyTorch whose oracle tests act as executable documentation (`python -m helioslm_v5.tests.test_v5 --list` shows the current set) |
| **A researcher** who wants a stack to modify, ablate, and extend quickly | Single-process, CPU-iterable training + serving code — change one file, run one test |
| **A practitioner** evaluating serving/quantization techniques | vLLM-style paged engine, GPTQ/AWQ/FP8/MXFP4 quantization, MTP speculative decoding — all inspectable |

**Honest positioning:** this is a correctness-focused reference implementation, not a throughput-optimized production engine (see [Known Limitations](#known-limitations)).

## Using the harness (hsh)

`helioslm_v5/hsh/` is the agent harness: it runs a model in a loop with tools,
skills, MCP servers, plan mode and a session log, and it has a local web
UI. It is
pure Python standard library, so it needs nothing beyond Python 3.11+
(PyTorch is only needed for the model code, not for the harness). Design
notes and every contract it keeps: [docs/HSH_HARNESS.md](docs/HSH_HARNESS.md).

### 1. Install

```bash
git clone https://github.com/tonythetiger168/helioslm
cd helioslm
python -m helioslm_v5.hsh.web --help        # no pip install needed for the harness
```

### 2. Connect a model

| Model | How |
|---|---|
| A hosted API (any OpenAI-compatible endpoint) | `export MY_API_KEY=...` (PowerShell: `$env:MY_API_KEY="..."`), then pass `--openai-base https://api.example.com/v1 --openai-models <model-id> --openai-key-env MY_API_KEY`. |
| A local model or any OpenAI-compatible server (llama.cpp, vLLM, SGLang) | Start it, then pass `--openai-base http://127.0.0.1:8080/v1 --openai-models <model-id>`; add `--openai-key-env NAME` if it needs a key. For llama.cpp: `llama-server -m model.gguf --port 8080`. |
| Several providers | `--config providers.json` with `{"providers": {"name": {"label", "base_url", "api_key_env", "models": [...], "stream": true}}}` |
| No model (to try the UI) | `--demo` |

Keys are read from environment variables only. The harness never writes
a key to a file or a session log, and the web UI never asks for one.

### 3. The web UI

```bash
python -m helioslm_v5.hsh.web --workspace /path/to/your/repo --open
# then open http://127.0.0.1:3080
```

- **New Session** (or Ctrl/Cmd+K), type what you want, press Enter
  (Shift+Enter for a new line). Replies stream in; click "Thought for…"
  to see the model's thinking and a tool card to see its input and
  output.
- The chips under the input box choose the **preset** (which tools the
  agent gets, see below), the **permission mode** (`Workspace write`
  runs tools, `Ask first` asks you before each command, edit or MCP
  call, `Read only` refuses them), **Plan** (the agent plans first and
  asks you to approve the plan), and the **model**. The send button
  becomes a stop button while the agent works.
- Questions from the agent, plan reviews and approvals appear as cards
  above the input box.
- Type `/` for skills and commands (`/plan`, `/plan off`, `/<skill>`).
- **Settings** (bottom left) shows the models and whether each key is
  set, the skills found, MCP servers and presets, and switches between
  light and dark.
- Sessions are saved as JSONL logs under `~/.hsh/web` (change with
  `--data-dir`) and come back after a restart.
- Other options: `--port`, `--preset minimal|standard|code|creator`,
  `--skills DIR` (extra skill folder, repeatable), `--mcp .mcp.json`,
  `--egress deny --egress-allow HOST` (block and log network access from
  the agent's commands except to the hosts you allow; `audit` only logs).
  The server listens on 127.0.0.1 only.

### 4. From Python

```python
from helioslm_v5.hsh import (Context, Sessions, Tools, LLM, Agents, Workspace,
                         OpenAICompatAdapter, create_agent)

ctx = Context()
for p in (Sessions, Tools, LLM, Agents):
    ctx.plugin(p)
ctx.plugin(Workspace, {"root": "/path/to/your/repo"})
ctx.llm.register("api", OpenAICompatAdapter(
    "https://api.example.com/v1", "MY_API_KEY", stream=True))

# optional: print the reply as it streams; answer questions and approvals
ctx.on("agent/assistant-stream", lambda agent, chunk: print(chunk["text"], end=""))
ctx.provide("questions", lambda exe, qs: {q["id"]: input(q["question"] + " ") for q in qs})
ctx.provide("approval", lambda exe, question: input(question + " [y/N] ") == "y")

agent = create_agent(ctx, "fix-1", {"provider": "api", "model": "<model-id>"},
                     "standard")
print(agent.send("Run the tests and fix the first failure."))
agent.session.save("fix-1.jsonl")     # the whole session, replayable
```

- A local model server: `OpenAICompatAdapter("http://127.0.0.1:8080/v1", None)`.
- A HeliosLM checkpoint or any `generate(prompt) -> str` function:
  `ctx.llm.register("local", TextModelAdapter(generate))`.
- `agent.followup(text)` queues a message, `agent.inject(text)` adds
  context to the next request, `agent.cancel()` stops at the next step.
- Every request can be rebuilt from the log:
  `rebuild_requests(agent.session.events)`; token use per turn:
  `usage_summary(agent.session.events)`.

### 5. Presets and patches

| Preset | Tools the model sees |
|---|---|
| `minimal` | `bash`, `str_replace_editor` |
| `standard` | `bash` (with background jobs: `job_list`, `job_output`, `job_kill`), `read`, `write`, `edit`, `glob`, `grep`, `todo_write`, `subagent`, `skill`, `ask_user_question`, `exit_plan_mode`; plus `AGENTS.md` in the prompt, the skill catalog, plan mode, compaction and request retry |
| `code` | `standard`, but the model writes one Python program (`run_code`) that calls the tools |
| `creator` | `standard` plus `inspect` (look at the running harness) |

A preset is a list of rows; patches change it without copying it:

```python
agent = create_agent(ctx, "a", config, "standard", patches=[[
    {"replace": "persona", "config": {"prefix": "You are a careful reviewer."}},
    {"insert": [{"id": "web", "name": "tool-web-fetch"}]},     # opt-in web_fetch
    {"replace": "plan-mode", "config": {"deny_tools": ["write", "edit", "bash"]}},
    {"remove": "tool-subagent"},
]])
```

Patches can also live in a JSON file: `load_patch("my-profile.json")`.

### 6. Add an agent skill

A skill is a folder with a `SKILL.md`. The agent sees each skill's name
and description, loads the full instructions with the `skill` tool when a
task matches, and you can start one yourself with `/<name>`.

1. Create the folder in your workspace:

   ```
   .hsh/skills/release-notes/SKILL.md
   ```

2. Write the frontmatter and the instructions:

   ```markdown
   ---
   name: release-notes
   description: Use when the user asks for release notes or a changelog entry.
   ---
   # Release notes

   1. Run `git log --oneline $(git describe --tags --abbrev=0)..HEAD`.
   2. Group the commits by area (model, harness, data, docs).
   3. Write one line per change, newest first, in the CHANGELOG style.
   ```

   `name` must match the folder name and be kebab-case; `description`
   is what the model uses to decide when the skill applies, so say when
   to use it. Scripts or reference files can sit next to `SKILL.md`; the
   agent is told the folder path and reads them when the instructions
   say so.

3. Use it: start a new session (the catalog is refreshed at the start of
   every turn, and edits to a skill take effect on its next use), then
   either ask for the task in plain words or type `/release-notes`.
   Settings → Skills in the web UI lists what was found.

Where skills are looked for (the first one wins a duplicate name):
`.hsh/skills`, `.agents/skills`, `.claude/skills` in the workspace, then
extra folders (`--skills DIR`, or `{"dirs": [...]}` on the `skills` row),
then `~/.hsh/skills` and `~/.agents/skills`. A single file
`<name>.md` works too. This repository's own [`skills/`](skills/) folder
loads with `--skills skills`.

Optional frontmatter keys: `disable-model-invocation: true` (only you can
start it, with `/name`), `user-invocable: false` (only the agent can load
it), `when_to_use`. From Python you can also register a skill at runtime:
`ctx.plugin(Skills)` then `ctx.skills.register({"name": ..., "description": ..., "content": ...})`.

### 7. MCP servers

Put a Claude-style `.mcp.json` in the workspace and start with
`--mcp .mcp.json` (or add the `mcp` row with `{"path": ".mcp.json"}`):

```json
{"mcpServers": {
  "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
             "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}},
  "docs":   {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}}
}}
```

Tools appear as `mcp__github__create_issue` and so on. `${VAR}` is filled
from your environment for that server only; other secrets in your
environment are not passed to the server process.

### 8. More

- `AGENTS.md` (or `CLAUDE.md`) in the workspace root is added to the
  system prompt.
- An existing Claude Code `hooks.json` runs with the `claude-hooks` row
  (`{"path": "hooks.json"}`): PreToolUse, PostToolUse, UserPromptSubmit,
  Stop.
- Long commands: in `standard`, `bash` takes `run_in_background`, and a
  command that outlives its timeout keeps running as a job.
- Transient model errors (429, 5xx, dropped connections) are retried
  with backoff; each attempt is in the session log.

The pre-hsh plugin harness (`helioslm_v5/harness/`, v1.0–v1.22, frozen) is documented in [docs/LEGACY_HARNESS.md](https://github.com/tonythetiger168/helioslm/blob/main/docs/LEGACY_HARNESS.md).

## Paper Highlights (for HF Papers)

**One-liner:** The open-source reference for the RLCD "decision layer" --
calibrated confidence on acting models, measured across three scales
(8.5M / 360M / 0.6B) and on the 7,193-instance RLCDAlignBench.

**Why this matters for the HF community:**
- Open-weight models now span the full price spectrum ($0 -> $0.14/M ->
  $0.20/M frontier tiers) but NO vendor publishes calibration-on-wrong-
  answers curves. This repo is the open, replay-verifiable measurement.
- The API probe (two commercial API models) found three distinct
  calibration failure modes across the price spectrum: stable
  hallucination (360M / 0.6B), unstable hallucination (one API model),
  refusal (the other) -- none healthy. Probe cost: $0.02.
- On RLCDAlignBench our supervised TF-IDF readout reaches 0.726 median
  AUROC, above the commercial Jev detector's published zero-shot numbers
  on 11 of 41 benchmarks. The open audit is 15x cheaper than the commercial
  detector it audits.
- HeliosLM's policy-in-code route (GroundingGate, CalibratedPrefetcher)
  is the engineering embodiment of the vendor's own finding: prompt
  engineering adds only +0.006 AUROC (p=0.055) -- retaining full
  probability and routing decisions in code is what works.

**Artifacts:** paper PDF + LaTeX in `docs/`; all benchmark JSONs in
`benchmarks/`; three-tier deployment (lite 8.5M / mid 360M / full MLA + MoE reference)
with per-task replay verification and tokenizer-fingerprint pairing.

## Paper

**Calibrated Agency: An Open-Source RLCD Stack, from Toy Scale to 360M, with a
Canonical-Benchmark Comparison** — Chien-Hsin Lin, working draft 2026-10-03.

**[📄 Read the PDF](docs/paper_draft_2026-10-03.pdf)** (7pp, figures included) ·
[LaTeX source](docs/paper_draft_2026-10-03.tex) (arXiv-ready) ·
[markdown](https://github.com/tonythetiger168/helioslm/blob/main/helioslm_v5/docs/paper_draft_2026-10-03.md) ·
[HF copy](https://huggingface.co/chienhsinlin/helioslm/tree/main/docs).
(Looking for `paper.pdf`? The PDF ships under a dated filename —
`docs/paper_draft_2026-10-03.pdf`; no file is literally named `paper.pdf`.)
Headline numbers: overconfidence on wrong answers grows with scale
(0.94 -> 0.9999 -> ~1.0 at 8.5M/360M/0.6B); deterministic grounding
cures a 360M model's copy-shaped agentic failure (0/12 -> 9/12 + 3
abstained); trust is f(state, intervention) with an 8.4x measured
contrast; on RLCDAlignBench our open readout reaches 0.726 median AUROC
and is above the commercial Jev detector's published zero-shot numbers
on 11 of 41 benchmarks. Every claim traces to a versioned artifact in `benchmarks/`.

## Citation

```bibtex
@article{lin2026calibrated,
  title={Calibrated Agency: An Open-Source {RLCD} Stack,
         from Toy Scale to 360M, with a Canonical-Benchmark Comparison},
  author={Lin, Chien-Hsin},
  year={2026},
  note={Working draft. arXiv ID: [pending endorsement]},
  url={https://github.com/tonythetiger168/helioslm}
}
```

Every numeric claim traces to a versioned artifact: code and tests in
this repository (CHANGELOG v5.30.2--v5.38j), weights/tokenizer/
fingerprints and benchmark data in
[huggingface.co/chienhsinlin/helioslm](https://huggingface.co/chienhsinlin/helioslm),
and the paper source + PDF in `docs/`.

## Deployment tiers

Three rungs, each with one recorded reason to exist (no spectrum theater):

| Tier | Params | Vocab | Weights (bf16) | Deployment RAM | Why it exists |
|---|---|---|---|---|---|
| **lite** | 8.5M | 1,024 char-level | ~17 MB | **<500 MB, CPU, millisecond latency** | Protocol/audit research at $0: agent, chat, decision layer, replay verification |
| **mid** (v5.33) | 360M | 32,768 BPE (HeliosBPE, T31) | ~720 MB | ~1.5 GB, CPU-runnable inference | **Scale validation**: separate toy artifacts from scale-invariant findings (acceptance oracles T32; GPU training run pending) |
| **full** | Frontier-scale MLA + MoE spec | 160,000 | fp8 still needs hundreds of GB HBM | H200/B200-class servers | Architecture decision reference (MLA + MoE + FP8 + MTP), not a local target |

Any intermediate size is constructible by explicit field overrides --
caller-provided non-None values always win over presets and are validated
in `__post_init__` (no silent truncation).

## Quick Start

```bash
pip install -r requirements-ci.txt            # CPU torch / numpy / pytest versions CI uses
pip install -r requirements-test-extras.txt   # tokenizers pin CI installs before the suite
sudo apt-get install -y iverilog              # apt/system package, not pip; HDL tests skip without it
# CVDP step only, after the suite (CI keeps cocotb out of the main run):
# pip install -r requirements-cvdp.txt
python -m helioslm_v5.tests.test_v5 --list   # prints TESTS=<count>, the registered unit tests, and the version pair
python -m helioslm_v5.tests.test_v5     # the mandated unit suite (checkpoint-dependent tests self-skip without checkpoints/toy_v5.13.pt)
python integration_test_v51.py          # end-to-end integration tests
python -m helioslm_v5.tests.test_agent  # agent-layer oracles (v5.23)
python -m helioslm_v5.tests.test_v5_stage_a   # T15 real-model oracles (v5.26)
python -m helioslm_v5.tests.test_v5_stage_b   # T17 tool-tuned end-to-end (v5.27)
python -m helioslm_v5.tests.test_disagg_pareto  # T18 Pareto sweep oracles (v5.28)
python helioslm_v5/tests/test_chat.py            # T20 chat capability oracles (v5.30)
python helioslm_v5/tests/test_mhc.py             # T22 mHC oracles (v5.31)
python helioslm_v5/tests/test_kv_compress.py     # T23 compressed-attention causality (v5.31)
python helioslm_v5/tests/test_file_env.py        # T24 long-horizon env (v5.31)
python helioslm_v5/tests/test_think.py           # T25 think + experience reuse (v5.31)
python helioslm_v5/tests/test_async_grpo.py      # T26 async GRPO sync-parity (v5.31)
python helioslm_v5/tests/test_decision.py        # T27 typed decision primitives (v5.32)
python helioslm_v5/tests/test_decision_head.py   # T28 DecisionHead calibration (v5.32)
python helioslm_v5/tests/test_v110_github_pg.py    # T52 GitHub/PostgreSQL plugin oracles (offline, mocked HTTP)
python helioslm_v5/tests/test_web_ui_v2.py         # T75 harness web UI v2 contract (stdlib-only UI, Host/Origin checks)
python -m pytest helioslm_v5/tests/test_hsh_*.py   # hsh harness: kernel, session log, tools, loop, presets, skills, MCP, jobs, plan mode, streaming, web UI
python helioslm_v5/tests/test_trust_gate_clarify.py # T86 TrustGate CLARIFY three-state routing (v5.53)
python helioslm_v5/tests/test_review_fixes.py       # T87 review fixes: deferred validation, fail-closed gates, calc faults
python helioslm_v5/tests/test_calibration_board.py  # T88 calibration leaderboard: metric oracles + byte-exact board rebuild
python helioslm_v5/tests/test_std_bench.py          # T89 GSM8K/HumanEval harness: provenance, sandbox, reference gates, mock API run
python helioslm_v5/tests/test_term_bench.py         # T90 terminal sandbox tasks: references, trap rejection, sandbox limits, mock agent run
python helioslm_v5/tests/test_k3_block.py           # T91 hybrid block preset: Gated MLA bitwise oracle, layer order, decode == full
python helioslm_v5/tests/test_csa.py                # T92 CSA compress-then-select: dense reduction, slow-reference equality, full-stack preset
python helioslm_v5/tests/test_csa_learned.py        # T93 CSA learned compressor: starts as mean pooling, masked softmax, stored-weight re-evaluation
python helioslm_v5/tests/test_csa_learned_h64.py    # T94 learned compressor round 2: 16x re-evaluation, oracle ceiling, artifact-sized --check
python helioslm_v5/tests/test_csa_learned_r3.py     # T95 learned compressor round 3: 4x re-evaluation beats round 2, relu2 option
python helioslm_v5/tests/test_mimo_hybrid.py        # T96 MiMo 5:1 sliding/global interleave + learnable sink: defaults, sink math, decode == full, recall artifact
python helioslm_v5/tests/test_swe_bench.py          # T97 mini SWE tasks: per-task fix/untouched/trap gates, grading guards, episode row
python helioslm_v5/tests/test_stop_calibration.py   # T98 知止 stop metrics: false DONE, tested-before-done, trap = false DONE
python helioslm_v5/tests/test_tool_recovery.py      # T99 tool-call recovery: 7 repairs, never-repaired classes, 3000-case fuzz
python helioslm_v5/tests/test_swe_agent_rl.py       # T100 agent RL on the SWE sandbox: GRPO action_mask, env semantics, rollouts
python helioslm_v5/tests/test_grpo_u1.py           # T102 U1 GRPO options: defaults bit-identical, token-level loss, filtering, TIS, clip-higher
python helioslm_v5/tests/test_first_k_dense.py      # T103 B2-3 dense first layers: default unchanged, layout, decode == full, routing stats exclude dense
python helioslm_v5/tests/test_mhc_sinkhorn.py       # T104 B2-4 learnable mHC: identity at init, doubly stochastic always, HC branch-fold regression
python helioslm_v5/tests/test_mtp_light.py          # T105 B2-5 light MTP: default unchanged, window mask oracle, receptive field, A/B artifact
python helioslm_v5/tests/test_clamped_swiglu.py     # T106 U5 gpt-oss clamped SwiGLU: defaults unchanged, reference match, activation bound
python helioslm_v5/tests/test_nope_temperature.py   # T107 U3 Llama 4 NoPE temperature: formula, short-context identity, decode == full, A/B artifact
python helioslm_v5/tests/test_global_prope_kv.py    # T108 U4 Gemma 4 p-RoPE + global K=V: defaults identical, identity dims, only global layers, shared V cache
python helioslm_v5/tests/test_kv_share.py           # T109 U6 cross-layer KV sharing: defaults identical, manual-attention oracle, aliased cache (L-N)/L, decode == full, ppl A/B artifact
python helioslm_v5/tests/test_option_matrix.py      # T110 option matrix: every pair of 28 feature options builds with decode == full or is rejected by OPTION_RULES; core modules read config fields directly
python helioslm_v5/tests/test_smebu_sandwich.py     # T111 U7 Arcee Trinity: SMEBU oracle, bounded steps, sandwich-norm gain 1/sqrt(L) + layer oracle, A/B artifact
python helioslm_v5/tests/test_thinking_budget.py    # T112 U2 thinking budget: forced close at exactly b tokens (greedy + sampled), no reopen, truncation helpers, A/B artifact
python helioslm_v5/tests/test_repo_longctx.py       # T113 AC4 repo-scale probe: task generator, causality of every arm, all-SWA receptive-field oracle, A/B artifact
python helioslm_v5/tests/test_zh_tokenizer_coverage.py  # T114 TW4 zh-TW tokenizer coverage: held-out split and leak check, UTF-8 / char-toy oracles, report artifact
python helioslm_v5/tests/test_mopd.py               # T115 B2-6 MOPD: expected gradient = reverse-KL gradient, self-distillation zero, TROPD bound, routing, action mask, probe artifact
python helioslm_v5/tests/test_quantile_balancing.py  # T116 Stable LatentMoE: Quantile Balancing — histogram quantile, fixed-batch convergence, centring, summed-rank histograms, A/B artifact
python helioslm_v5/tests/test_csa_learned_16x.py   # T117 16x CSA compressor by 4x->16x curriculum: state transfer, fine-tuned and zero-shot slices, ordering up to the oracle ceiling
python helioslm_v5/tests/test_zh_train_speed.py    # T118 Chinese training speed: Big5/GB2312 seed lists, seeded BPE single tokens, bits-per-char metric, speed artifact
python -m pytest helioslm_v5/tests/ -q --ignore=helioslm_v5/tests/test_v5.py  # full pytest suite
python -m pytest helioslm_v5/tests/ -q -n 4 --ignore=helioslm_v5/tests/test_v5.py  # what CI runs: pytest + test_v5.py's cases (test_v5_cases.py) on 4 workers, about 4 min
```

```python
import torch
from helioslm_v5.configs.config_v5 import HeliosLMv5Config
from helioslm_v5.src.model_v5 import HeliosLMv5

model = HeliosLMv5(HeliosLMv5Config(size="lite"))   # CPU-friendly
out = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=20, temperature=0)
print(out)
# tensor([[  1,   2,   3, 754, 754, 754, 754, 754, 754, 754, 666, 136, ...]])
# (random init -> gibberish ids; load checkpoints/toy_v5.13.pt for text)
```


## Capabilities at a glance

| Area | Implementation |
| --- | --- |
| **Attention** | MLA with **weight absorption** — latent-only KV cache, **−97.7% memory vs MHA** (full config), verified equivalent to the expanded path (<1e-4). Hybrid linear attention: Gated Delta Rule layers interleaved with MLA (3:1 default), fixed-size recurrent state cache, decode ≡ one-shot (<2e-7), optional per-channel (KDA-style) decay gate so state rows forget at independent rates (v5.21), NoPE option to drop RoPE entirely (v5.22). RoPE scaling: linear / NTK / YaRN. DSA-style sparse top-k decode over the latent cache (k≥L exactly dense), with a **learned lightning indexer** option (ReLU-scored low-dim heads reading the cached latents, DSA-style distill training helper; default head-mean "free" indexer bit-identical) and opt-in sparse prefill. Sliding-window attention with StreamingLLM sinks (O(W) decode), per-head QK-norm, Gemma-style logit soft-capping. |
| **MoE** | Sigmoid-gated fine-grained experts with **auxiliary-loss-free** load balancing (selection-only bias, heuristic or quantile updates). **LatentMoE**: routed experts in a shared latent space. **SiTU-GLU** tanh soft-capped activation. |
| **Cross-layer** | **Attention Residuals** — per-layer gated injection of accumulated lower-layer attention outputs, threaded through DualPipe (gradient-exact, bitwise-verified). |
| **Agent** | v5.23 agent layer: strict tool-call schema/parser (16 error classes), deterministic sandboxed tools, trajectory bitwise-replay oracle, ground-truth-by-construction toy envs, routing gates (v5.22 decision-audit discipline); v5.26 real-model oracles (T15); v5.27 **tool-tuned checkpoint** trained on agent-loop replays (data format == inference by construction) — T17 end-to-end baseline parse 0.15 / finish 1/9, `sparse_top_k=4` ~= dense; hardened by real-model findings (TOOL_ERROR recovery, ASCII-safe docs) ; v5.29 three-modes benchmark with strict-monotone tau routing curves and a recorded overconfidence finding (max conf 0.925-0.944 on wrong answers), artifact oracles T19 |
| **Chat** | v5.30: dual-mode protocol (plain text OR @@tool@@ block; text bypasses the gate, gate governs tools only), multi-turn ChatSession with transcript replay, chat SFT data with inference-identical prompts; v5.30.2 fixed a dataset filter bias that had hidden the text channel (mode-choice: text 11/20) — T20/T21 |
| **Frontier references** | v5.31: five readable toy-scale references of 2026 techniques — manifold-constrained hyper-connections, HCA/CSA-style compressed attention with exact causality, long-horizon file env (8-14 steps), think-mode + experience reuse, async GRPO with bitwise sync-parity — T22-T26 |
| **Decision layer** | v5.32: typed decision primitives Choice/Score/Noul (System One / Jev direction) with schema enforcement, gate ask/ask_batch extension point, non-autoregressive DecisionHead answering K questions in one pass, outcome-targeted Brier calibration (RLCD direction; the label-targeted variant is provably redundant with CE — recorded) — T27/T28 ; v5.36 continuous Noul (P(yes), floor retired); v5.34 deterministic grounding (0/12 -> 9/12 + 3 abstained on a real 360M checkpoint, zero hallucination leakage); v5.37 TrustGate calibrated abstention + TherapyPair composition (trust is f(state, intervention) — 8.4x measured contrast); v5.38 RLCDAlignBench: our supervised TF-IDF readout median 0.726 AUROC, above the commercial Jev detector's published zero-shot numbers on 11 of 41 benchmarks (charts in benchmarks/charts/) — T27-T39 |
| **Benchmarks** | Top-10 LLM position paper with verified leaderboard data and the calibration/replay axes no vendor publishes (`helioslm_v5/docs/benchmark_top5_2026-09-27.md`); probe suite (toy + file-env + chat) with scripted oracles, runnable against any API |
| **Disaggregation** | v5.25 Mooncake-style prefill/decode module behind a monotonicity gate; v5.28 three-axis **Pareto sweep** (makespan / workers / worker-seconds) with latency-cost curves per workload — cache-aware anti-monotonicity recorded as a structural finding, not hidden |
| **Speculative decoding** | Multi-token prediction (MTP) with **strict verification** (residual (p−q)₊ resampling), batch support, O(1) cache-truncation rollback; hybrid recurrent-state rollback via restore+replay. |
| **Serving** | vLLM-style engine: paged KV accounting, copy-on-write forks, watermark-aligned continuous batching. |
| **Training** | FP8 trainer (native float8 + STE, E5M2 gradient hooks, AdamW master weights), DualPipe schedule simulation (recompute-based, gradient-exact), GRPO (real sampling, k3 KL, answer-extraction rewards), Muon optimizer (Newton–Schulz orthogonalized momentum, optional per-head blocks), QAT straight-through fake-quant training. |
| **Adaptation** | `AdaptationLoop`: transferred harnesses must be re-accepted under the target workload's gate or dropped; cold/prefix-free targets shed draft+pool, matching the v5.16 break-even data |
| **Harness evolution** | `inference/harness_evolver.py`: ModularRSI-style module-wise search over draft/pool/tier configs; the temp-0 bitwise gate makes 'latency evolves, answers never change' an enforced invariant (1.41x modeled speedup, 0 gate rejects) |
| **Prefix pool** | `inference/prefix_pool.py`: blake2b(token-block + config fingerprint) keyed KV snapshots, LRU, exact-length past; pooled greedy == from-scratch bitwise |
| **Stream scoring** | `eval/score_stream.py`: score any engine's (prompt, output) JSONL under a reference model; A/B compare with bootstrap CI — the audit-side complement to serving engines |
| **Spec telemetry** | `bench_spec_breakeven.py`: draft x cache-state sweep in the colibri-P3 schema; acceptance + expert hit-rate per decode context, `best_draft_per_cache_state()` picker |
| **Expert streaming** | `expert_store.py`: routed experts tiered to a memory-mapped file, LRU residency with hit/miss/eviction telemetry; streaming forward is bitwise-identical to dense (oracle-verified, roadmap #6) |
| **Toy checkpoints** | `checkpoints/toy_v5.13.pt` — 8.5M char-level model trained on the repo's own source in ~10 CPU-minutes (`examples/train_toy_checkpoint.py`); `checkpoints/tool_tuned_v5.27.pt` — tool-tuned on agent-loop replays (`examples/train_tool_tuned.py`, periodic save + resume); `generate()` / harness / MTP / agent loop run against trained weights |
| **Quantization** | **True GPTQ** (Hessian OBS with error compensation, optional act-order), AWQ with activation-aware grid search, native FP8, MXFP4 — all with `from_linear` real-weight packing. QAT fake-quant training (STE) targets: MXFP4, AWQ, and NVFP4 (E2M1×16 + E4M3 block scales, local-line v5.22-L). |
| **Eval** | Log-likelihood harness (`helioslm_v5/eval/harness.py`): `loglikelihood` / `multiple_choice` / `run_harness` + built-in synthetic tasks (v5.11), token-id based, lm-eval-harness spirit |
| **Multimodal** | NaViT vision encoder (row/col position decomposition, mixed-resolution packing), streaming audio encoder (causal, sliding-window memory, bit-equivalent to one-shot). |

## Why HeliosLM vs. alternatives?

| | HeliosLM | `transformers` | `vLLM` | nanoGPT-style |
|---|---|---|---|---|
| Purpose | Understand + hack the full stack | Run pre-trained models | Max serving throughput | Learn basics |
| Runs on CPU end-to-end | ✅ | partial | ❌ | ✅ |
| Training + serving + quantization in one repo | ✅ | ❌ | ❌ | ❌ |
| Bitwise/strict correctness checks on core paths | ✅ | — | — | — |
| Production throughput | ❌ (by design) | — | ✅ | ❌ |

## Benchmarks

![KV cache](https://raw.githubusercontent.com/tonythetiger168/helioslm/main/docs/benchmarks_kv_cache.png)

The full config holds **99.2% less KV-cache memory than MHA** at 128k context
(2.0 GB vs 257.7 GB): 36 of 48 layers are Gated-Delta linear attention with a
fixed ~1 MB recurrent state, and the 12 MLA layers store only the compressed
latent (512 + 64 values/token). Full numbers and methodology:
[docs/BENCHMARKS.md](https://github.com/tonythetiger168/helioslm/blob/main/docs/BENCHMARKS.md) — reproducible on CPU via
`python benchmarks/bench_cpu.py`.

**Sparse × MTP acceptance sweep** (`benchmarks/bench_sparse_mtp.py`):
extends the v5.16 break-even sweep with the missing sparse_top_k axis —
MTP acceptance, CPU tok/s, and output overlap vs dense under DSA-style
top-k decode; k ≥ L row is bitwise-equal to dense (test-enforced oracle).
`indexer="learned"` rows need a checkpoint with indexer weights —
`examples/train_indexer_distill.py` distills one from the toy checkpoint
(DSA recipe: teacher = the head-mean free indexer, trunk frozen
bit-exact).

**v5.28 serving Pareto** (`benchmarks/disagg_pareto_2026-09-25.json`, regenerate via
`python examples/disagg_pareto.py`): latency-cost curves for cache-heavy / cold / mixed
workloads — the cost-axis alignment artifact, see
[docs/benchmark_alignment.md](https://github.com/tonythetiger168/helioslm/blob/main/helioslm_v5/docs/benchmark_alignment.md).

## Roadmap

See the [GitHub Project board](https://github.com/tonythetiger168/helioslm/projects) for the live plan. Highlights:

- [x] Pre-trained toy checkpoints (v5.13 text, v5.27 tool-tuned) — `load` and `generate()` / agent-loop immediately
- [ ] Epoch-2 + scaled tool-tuning (T17 parse 0.15 → target 0.4+; trainer resume-ready)
- [x] Fused quantization kernels (v5.11; measured in v5.84)
- [x] CUDA end-to-end verification: `cuda_smoke.py` 23/23 on an RTX 6000 Ada (v5.91)
- [x] Hugging Face Hub: `chienhsinlin/helioslm-agent` hosts the agent layer + tool-tuned artifacts
- [ ] Example notebooks: "Train a tiny HeliosLM on your laptop" / "Add a new attention variant in 30 lines"

## Contributing

Contributions are very welcome — see [CONTRIBUTING.md](https://github.com/tonythetiger168/helioslm/blob/main/CONTRIBUTING.md). Issues labeled [`good first issue`](https://github.com/tonythetiger168/helioslm/labels/good%20first%20issue) are the best entry points.

## Known Limitations

As of 2026-10-31:

- **`helioslm_v5` is the only package name.** v5.199 removed the last
  compatibility aliases of the v5.134 Evastar rename (the package itself
  was renamed back in v5.164), so `evastar` imports no longer work.
- **No trained product weights yet.** The checkpoints in this repo are toy
  and pilot models; the deployment series below are a plan until each
  generation is trained and passes its pre-registered evaluation.
- **Hybrid-attention GGUF files need a recent runtime.** They use llama.cpp's
  `kimi-k3` architecture id, available since f5027fb; Ollama builds that bundle an older llama.cpp
  cannot load them. Files with the `deepseek2` architecture id load everywhere.
- **The older HeliosBPE tokenizer stays token-id only** in llama.cpp (no
  equivalent pre-tokenizer); byte-level BPE `tokenizer.json` files embed fine.
- **Q4_K at non-256 widths falls back to Q8_0** for most hybrid-attention tensors (pilot
  width 640); real model widths are multiples of 256.
- **`moe.dispatch="grouped"` is not the default** until it is measured on a
  GPU; `batched` stays the default.

## Recent fixes (2026-10-23 to 2026-10-26)

- **Test gate after the rename (v5.153):** `python -m helioslm_v5.tests.test_v5`
  failed after the v5.134 rename because the alias loader had no `get_code`;
  it now serves the real `helioslm_v5` files, and the suite gains a `--list` probe.
- **Daily gate covers every suite (v5.155):** the zh-TW corpus, API
  accounting and MoE dispatch tests used to run only under pytest; the daily
  `test_v5` gate now runs them too and fails if a new test is not registered.
  `test_zhtw_corpus.py` reads its files as UTF-8 (it failed on cp950 Windows
  locales), and MoE balance state resumes bit for bit under batched and
  grouped dispatch.
- **Six review findings (#114):** `cpt_hf.py` never takes an optimizer step
  on a NaN/inf loss or gradient, on any rank; prefix-pool eviction no longer breaks a running
  generation; mixed KD keeps unaligned and masked tokens; pretraining without
  teacher targets equals plain cross-entropy; session-store updates are atomic
  under concurrency and listeners get detached events; the release zip keeps
  the `helioslm_v5` alias importable. Each has a regression test in `tests/test_review_regressions.py`.
- **Gated-conv models in the engine and MTP:** LFM2-style conv layers are
  kept off the batched pad-prefix path, and MTP speculative rollback never
  truncates conv state (clone-replay equals a fresh decode; MTP greedy equals
  plain decoding bit for bit, with a rejection taken).
- **Memory and speed (v5.139–v5.152):** MLA trains on the expanded SDPA path
  (2.1x tokens/s, -40% memory at seq 1024 on an RTX 4060); KDA chunks no
  longer build the pair-decay tensor (5.7x faster on CPU at T=1024); the output
  head and cross-entropy run a chunk at a time in `pretrain` and in `cpt_hf.py
  --ce-chunk`, so the full [tokens, vocab] logits never exist.
- **`cpt_hf.py` from the RTX 4060 smoke run (v5.138):** short runs keep the
  WSD decay, `dtype=` for transformers 5, and a `--dry-run` freeze check.
- **Pilot pod safety (v5.144, v5.146):** Hub access is checked before any GPU
  work, and the checkpoint is uploaded off the pod before it stops.
- **Offline API cost audit (#131):** `examples/analyze_api_usage.py` reports
  cache-aware token cost and evaluation provenance from saved responses, with
  **unknown** instead of a guess when a counter or rate is missing.

## Version history

The last five releases; every earlier release is in [CHANGELOG.md](https://github.com/tonythetiger168/helioslm/blob/main/helioslm_v5/CHANGELOG.md), and the official releases and the V1–V4 prototypes are in [docs/RELEASES.md](docs/RELEASES.md).

- **v5.292** — five more sidecar suites folded into the daily gate (T37 continuous Noul, T38 TrustGate, v5.42 TrustGate v2, T52 GitHub/PG plugins, T84 probe_api mock endpoint; 155 folded / 63 exempt, TESTS 269)
- **v5.291** — offline paired evaluation comparison audit (#343): fail-closed provenance/generation/paired-coverage validation before any comparison is reported; 18 dependency-free cases
- **v5.290** — one-click "Publish release" workflow (#337): verifies SHA256SUMS against the ML-DSA-65 signature, checks every hash, then `gh release create`
- **v5.289** — harness SFT: generated Python bug-fix trajectories (swe_gen) (#336), same generate-verify-isolate discipline as term_bench_gen
- **v5.288** — term_bench: binary command output no longer crashes a run (#335)

## License

Apache License 2.0 — see [LICENSE](https://github.com/tonythetiger168/helioslm/blob/main/LICENSE).


<!-- HELIOSLM_PRODUCT_ROADMAP_START -->
## Product roadmap (proposed; not a release claim)

> **Planning baseline: October 2026.** This roadmap describes **future product generations**, not the existing `helioslm_v5` Python package, historical v5.x research iterations, or harness plugin releases. The current repository is primarily a correctness-focused reference implementation. None of the model sizes below should be interpreted as already-trained checkpoints or committed delivery dates. Promotion requires benchmark, reproducibility, security and budget gates.

### Vision and product portfolio

HeliosLM aims to evolve from a verifiable, modifiable LLM research stack into an independent model and agent platform. Commercial rollout priority: **HeliosLM Code → HeliosLM Cloud → HeliosLM Enterprise → Frontier research commercialization**.

| Product | Audience | Proposed offering |
| --- | --- | --- |
| **HeliosLM Models** | Researchers and developers | Open research components, independent model weights when trained and licensed, SDK and inference |
| **HeliosLM Code** | Software engineers and teams | Auditable GitHub coding agent, sandboxed tools, tests, patch review and rollback |
| **HeliosLM Cloud** | AI application builders | Model-serving API, routing, metering, monitoring and usage-based billing |
| **HeliosLM Enterprise** | Organizations | Private deployment, RBAC, audit trails, enterprise integrations and support |

### Six proposed product generations and parameter targets

**B = billion (10^9) parameters; T = trillion (10^12) parameters.** *Active parameters* denotes the approximate per-token compute path in an MoE model, **not** the amount of weight memory required to load the model. Exact counts depend on final shared layers, experts and routing configuration.

| Product generation | Target model | Total parameters | Active parameters / token | Architecture | Proposed deliverable |
| --- | --- | ---: | ---: | --- | --- |
| **v1.0 — Foundation** | HeliosLM Lite | **0.5B** | 0.5B | Dense | Reproducible training/inference, CLI, tests, developer preview |
| **v2.0 — Training & API** | HeliosLM Base | **3B** | ~0.5B | MoE (proposed native stage 2) | Data pipeline, SFT/LoRA, checkpoints, evaluation, SDK/API |
| **v3.0 — Advanced MoE / Code** | HeliosLM MoE | **30B** | ~3B | MoE | Expert routing, quantized serving, HeliosLM Code beta |
| **v4.0 — Reasoning / Cloud** | HeliosLM Reasoner | **100B** | ~10B | MoE | Reasoning, coding agent, cloud API, metering and safety gates |
| **v5.0 — Pro / Enterprise** | HeliosLM Pro | **300B** | ~20B | MoE | Multimodal/long-context R&D, enterprise pilot, distributed serving |
| **v6.0 — Frontier** | HeliosLM Frontier | **1T (1,000B)** | ~40B | MoE | Frontier research candidate; competitive performance on defined evaluations |

**None of these six product generations has passed product promotion; all are planned (v6.0 is not scheduled).** The downloadable research checkpoints include the Gemma 4–based previews and the native 0.5B dense base below. These are **stretch targets, not mandatory training commitments**. A version may ship with a smaller verified model if quality, economics or safety gates are not met. The 1T target is contingent on major external funding, training data rights, infrastructure and distributed-systems validation; matching parameter count alone does not imply matching the capabilities of any existing frontier model.

### Native model scale-up path (proposed, updated 2026-12-22) · 自研模型擴展路線

This path covers HeliosLM's own from-scratch (native) models, separate from the Gemma 4–based previews. Stage 1 is a dense model, trained and public as [`chienhsinlin/helioslm-native-0.5b-base`](https://huggingface.co/chienhsinlin/helioslm-native-0.5b-base) (built with `examples/native_05b.py` and `examples/native_pretrain.py`). **From stage 2 on, the native models are mixture-of-experts (MoE)** (`examples/native_moe.py`, `examples/native_pretrain.py --arch moe`): many small routed experts per layer, a few chosen per token, plus an always-on shared expert, with sigmoid routing and aux-loss-free load balancing. "16B-A2B" means 16B parameters in total, about 2B used per token. Every stage after stage 1 is **planned, not trained**.

**Why MoE from stage 2.** Two native pretraining runs on the same corpus and the same held-out set (both 32,768 tokens per step on one RTX 4090; logs in the run directories):

| Run | Parameters (total / per token) | Training tokens | GPU-hours | Final val loss (nats/token) | Val bits/byte |
| --- | --- | ---: | ---: | ---: | ---: |
| B2 (MoE, `examples/pilot_100m.py --arch moe`) | 380M / 280M | 7.0B | 76.8 | 2.896 | 0.953 |
| Stage 1 (dense, `examples/native_pretrain.py`) | 496M / 496M | 10.0B | 121.2 | 2.836 | 0.934 |

The dense run used about 2.5 times the training compute (6 × per-token parameters × tokens) for a 0.06 lower loss. B2 was only mildly sparse (total 1.36 times per-token) and ran at 25.8k tokens/s against 23.5k for the dense run, so the next MoE uses finer experts (default 48 experts, 6 chosen, 1 shared: 1.20B total / 0.25B per token) and the unpadded grouped-GEMM dispatch (`--moe-dispatch grouped`, `F.grouped_mm`). Stage M0 checks this at small scale before any larger run.

**How the cost is estimated.** Stage 1 is the measured run: 121.2 h on one RTX 4090 (RunPod secure cloud, US$0.89/h). Later stages are **rough estimates**: training compute = 6 × per-token parameters × tokens, on H100 SXM 80GB at RunPod's secure-cloud on-demand price of **US$4.39 per GPU-hour** (checked 2026-12-20; community cloud was US$2.69), assuming 300 TFLOP/s sustained per GPU for MoE (400 for dense; routing and expert dispatch lower utilization). Restarts, evaluation and storage typically add 10–20%. Prices change; these are not quotes or commitments.

| Stage | Size (total / per token) | Architecture | Training tokens | GPU-hours | From-scratch cost (est.) | BF16 weights | 8-bit | 4-bit | Runs on |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1** (trained) | 0.5B / 0.5B | Dense | 10B | 121 (RTX 4090) | US$108 (measured) | 1 GB | 0.5 GB | 0.3 GB | phone, CPU |
| **M0** (ablation) | 1.2B-A0.25B vs 0.5B dense | MoE vs dense | 2B each | ~7 (H100) | ~US$30 | – | – | – | research only |
| **2** | 3B-A0.5B | MoE | 60B | ~170 (H100) | ~US$730 | 6 GB | 3 GB | 2 GB | laptop, Jetson |
| **3** | 8B-A1B | MoE | 150B | ~830 (H100) | ~US$3,700 | 16 GB | 8 GB | 5 GB | 8–12 GB GPU, 16 GB laptop |
| **4** | 16B-A2B | MoE | 300B | ~3,300 (H100, multi-GPU) | ~US$15,000 | 32 GB | 16 GB | 10 GB | 12–16 GB GPU |
| **5** | 30B-A3B | MoE | 600B | ~10,000 (H100, multi-GPU) | ~US$44,000 | 60 GB | 30 GB | 18 GB | 24 GB GPU |
| **6** | 100B-A10B | MoE | 2T | ~111,000 (H100 cluster) | ~US$490,000 | 200 GB | 100 GB | 61 GB | 80 GB GPU (4-bit) or 2× |

- Memory figures are weights only and count **all** parameters: an MoE model must hold every expert even though each token uses a few. Leave another 20–30% for the context (KV cache). On a small GPU, llama.cpp can keep the routed experts in system RAM (`--cpu-moe`, see "Expert offload" below).
- Training memory also follows the total: AdamW in fp32 needs about 16 bytes per parameter, so M0 and stage 2 fit one 48–80 GB GPU, stage 3 needs 2 or more, stages 4 and up need expert parallelism across several GPUs.
- 4-bit quantization costs a little accuracy; below 3 bits the loss becomes clear.
- The 1B–16B native milestones (M0 1.2B, stage 2 3B, stage 3 8B, stage 4 16B) are research stages, not six product releases. The 3B-A0.5B target aligns with proposed product v2.0; 8B/16B are intermediate research gates before the larger product targets. No intermediate size is claimed trained.
- Each stage starts only after the previous stage's evaluation is reviewed; stage 2 starts only if M0 shows the MoE reaching a lower held-out loss than the dense model for the same training compute. The 2B-token-each table is an equal-token comparison, not equal compute. Report a separate matched-compute comparison (actual measured FLOPs where feasible; otherwise explicitly labeled active-parameter proxy). B2/stage 1 used different token budgets and active sizes; their comparison is directional, not a controlled ablation.
- From stage 4 up, training from scratch is costly; the practical route there is fine-tuning an open base model, while native models up to stage 3 are kept as in-house technology.

### Deployment series (proposed, 2026-10-23)

Each generation above is trained once; the deployment series below are cut from those checkpoints by quantization and context length, so the product line adds no training runs. **All sizes and speeds are estimates** (weights = parameters × bytes per weight: Q4_K_M ≈ 0.61, Q8_0 ≈ 1.06, BF16 = 2; decode speed from memory bandwidth). None is measured, and no series is supported until it passes its own pre-registered evaluation (E5) on the quantized file it ships.

**Local series (by GPU memory)**

| Series | GPU memory | Example hardware | Model | Quantization | Weights (est.) | Default context | Source generation |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| **L-Edge** | none, ≤ 8 GB RAM | laptop CPU, Raspberry Pi 5, phone NPU | 0.5B dense | Q4_K_M / Q8_0 | 0.3 / 0.5 GB | 8K | v1.0 |
| **L8** | 8 GB | RTX 4060, 3060 Ti | 3B-A0.5B MoE (planned) | Q4_K_M (Q8_0 optional) | 1.8 / 3.2 GB | 32K | v2.0 |
| **L16** | 12–16 GB | RTX 3060 12GB, 4070, 4060 Ti / 5060 Ti 16GB | 3B-A0.5B MoE, or 30B-A3B with routed experts in system RAM | BF16; Q4_K_M | 6.0 GB; 18 GB | 128K; 16K | v2.0, v3.0 |
| **L24** | 24–32 GB | RTX 3090, 4090, 5090; 32 GB unified memory (RTX Spark laptops, Ryzen AI Max+ 395, Mac) | 30B-A3B MoE | Q4_K_M (Q6_K on 32 GB) | 18 GB | 32K (128K on 32 GB) | v3.0 |
| **L48+** | 48–96 GB | RTX PRO 6000 96GB, 2×24 GB, 64–96 GB unified memory (RTX Spark laptops, Ryzen AI Max+ 395, Mac) | 30B-A3B, or 100B-A10B | Q8_0 / BF16; Q4_K_M | 32 / 60 GB; 61 GB | 128K | v3.0, v4.0 |
| **L128** | 128 GB unified memory | NVIDIA DGX Spark, AMD Ryzen AI Max+ 395, Mac (M4 / M5 series incl. Max / Ultra) 128 GB | 100B-A10B, or 30B-A3B | Q4_K_M; Q8_0 / BF16 | 61 GB; 32 / 60 GB | 128K | v4.0, v3.0 |
| **L256** | 256 GB unified memory | Mac (M4 / M5 series incl. Ultra; Mac Studio M3 Ultra) 256 GB | 100B-A10B, or 300B-A20B | Q8_0; Q4_K_M | 106 GB; 183 GB | 128K; 32K | v4.0, v5.0 |
| **L512** | 512 GB unified memory | Mac (M4 / M5 series incl. Ultra; Mac Studio M3 Ultra) 512 GB | 300B-A20B MoE | Q8_0; Q4_K_M | 318 GB; 183 GB | 128K | v5.0 |

**Cloud series (by GPUs per replica)**

| Series | One replica | Model | Precision | Weights (est.) | Role | Source generation |
| --- | --- | --- | --- | ---: | --- | --- |
| **C1-Lite** | 1× RTX 4090 / 5090 | 0.5B, 3B | BF16 | 1 / 6 GB | Low-cost API, decision-head serving, speculative-decoding draft | v1.0, v2.0 |
| **C1** | 1× H100 80GB | 30B-A3B | FP8 | 31 GB | Main API tier; ~45 GB left for KV cache | v3.0 |
| **C8** | one 8-GPU NVLink node | 100B-A10B; 300B-A20B | FP8 | 100 GB; 300 GB | Reasoning and code agents, private deployment; expert parallelism inside the node | v4.0, v5.0 |
| **CX** | 8× B200 and up, multi-node or NVL72 | 1T-A40B | FP8 or MXFP4 | 1,000 GB; 530 GB | Flagship; prefill/decode disaggregation, cross-node experts | v6.0 |

Context sizes assume the default MLA cache (latent 512 + RoPE 64, about 37 KB per token for a 3B model); plain 8-head GQA needs about 3.5x more. The local series need checkpoints that llama.cpp-family runtimes can load: `src/export/gguf.py` writes Q8_0 / Q4_K blocks since v5.122, and since v5.130 `src/export/llamacpp.py` writes a model as llama.cpp's `deepseek2` architecture when `llamacpp_incompatibilities(config)` is empty (no KDA, NoPE, cross-layer KV, LatentMoE, per-layer embeddings or conv layers). Since v5.135, passing the pretraining `tokenizer.json` embeds the vocabulary, so llama.cpp and Ollama take text; the older HeliosBPE (space-only splitting) has no llama.cpp equivalent and stays id-only. Since v5.142, hybrid KDA + MLA and hybrid-block configs export as llama.cpp's `kimi-k3` architecture instead of being refused (`llamacpp_arch(config)` picks `deepseek2` or `kimi-k3`). A series whose source generation is still gated (v4.0 and later) inherits that gate.

**Status of the local series (2026-10-29)**

| Series | Package tooling | Runtime check | Weights |
| --- | --- | --- | --- |
| **L-Edge** | `package_tier(..., "L-Edge")`: Q4_K + Q8_0, CPU only, 8K | pilot files load and run in llama.cpp f5027fb | v1.0 0.5B paused (2026-11-07): a pruned and distilled Gemma 4 E2B pilot scored at chance on TMMLU+; L-Edge ships the HeliosLM TW E4B Q4_K preview instead |
| **L8** | Q4_K + Q8_0, `-ngl 99`, 32K | same | v2.0 3B not trained yet |
| **L16** | F16 + Q4_K, 32K | same | v2.0 / v3.0 not trained yet |
| **L24** | Q4_K, 32K | same | v3.0 not trained yet |
| **L48+** | Q8_0 + F16 + Q4_K, 128K | same | v3.0 / v4.0 not trained yet |
| **L128** | Q4_K + Q8_0 + F16, 128K (v5.190) | same (GGUF on CUDA / Vulkan / ROCm / Metal) | v3.0 / v4.0 not trained yet |
| **L256** | Q8_0 + Q4_K, 128K (v5.190) | same (GGUF on Metal; MLX export not yet) | v4.0 / v5.0 not trained yet |
| **L512** | Q8_0 + Q4_K, 128K (v5.190) | same (GGUF on Metal; MLX export not yet) | v5.0 not trained yet |

**Download packages by version (updated 2026-11-04).** The preview packages that are downloadable now are listed under [Local models](#local-models-by-gpu-memory). HeliosLM's own generations v1.0–v6.0 are planned (規劃中) and not trained; none of them is downloadable yet.

| Version | Packages (tiers) | Quantizations | Status |
| --- | --- | --- | --- |
| **Preview (based on Google Gemma 4)** | L-Edge, L8, L16 (E4B); L24, L48+, L128 (26B-A4B) | Q4_K; Q8_0; F16 | downloadable as preview builds, see [Local models](#local-models-by-gpu-memory); not yet past the release evaluation |
| **v1.0** Lite 0.5B | L-Edge | Q4_K + Q8_0 | planned (規劃中), not trained |
| **v2.0** Base 3B | L8, L16 | Q4_K + Q8_0; F16 + Q4_K | planned (規劃中), not trained |
| **v3.0** MoE 30B-A3B | L16 (experts in RAM), L24, L48+, L128 | Q4_K; Q8_0 / F16 | planned (規劃中), not trained |
| **v4.0** Reasoner 100B-A10B | L48+, L128, L256 | Q4_K; Q8_0 | planned (規劃中), not trained |
| **v5.0** Pro 300B-A20B | L256, L512 | Q4_K; Q8_0 | planned (規劃中), not trained |
| **v6.0** Frontier 1T-A40B | cloud only (CX) | FP8 / MXFP4 | not scheduled (未排程), not trained |
| **HDL** (Verilog / SystemVerilog / UVM) | follows its source generation | same | in development (開發中): eval harness (VerilogEval, RTLLM, CVDP, UVM) and data tools done; a preview based on Google Gemma 4 is on https://helioslm.pages.dev/hdl/ |

`examples/package_tiers.py --run <pilot run> --out dist/` (v5.148) writes each tier's GGUF files, an Ollama `Modelfile` (when a tokenizer is embedded), the `llama-cli` / `llama-server` commands and a `manifest.json` with sizes, sha256 and whether the weights fit in 75% of the tier's memory. F16 stands in for the table's BF16 and Q4_K for Q4_K_M / Q6_K. On the pilots, llama.cpp logits match PyTorch at cosine 1.0000 (F16), ≥ 0.989 (Q8_0) and ≥ 0.983 (Q4_K). The cloud series has no packaging step yet; it serves the same checkpoints.

**Downloads (v5.188).** `examples/publish_cloudflare.py --packages dist/ --out cf/ --base-url https://<R2 download domain> --version <v>` zips each tier package once per quantization (GGUF + Modelfile + README + manifest) and writes a static page listing every local tier by GPU memory; `scripts/cloudflare_publish.sh cf/` uploads the zips to R2 (S3 API, multipart) and the page with `wrangler pages deploy` (direct upload, no Git integration). Credentials come only from environment variables (kept as RunPod secrets, since the upload runs on a pod). Download links never point at GitHub; they use the R2 bucket's own custom download domain.

**Packages from a Hugging Face checkpoint (v5.196).** Route-B checkpoints are not HeliosLM models, so `examples/package_hf.py --hf <checkpoint> --llama-cpp <checkout> --out dist/ --tiers L8 L16 --name <name> --arch gemma4 --base google/gemma-4-E2B` converts them with llama.cpp's `convert_hf_to_gguf.py` (F16) and `llama-quantize` (Q8_0, Q4_K_M), then writes the same tier layout (`package_gguf`), so `publish_cloudflare.py` bundles them unchanged. With `--imatrix-data calib.txt` (v5.208) it first runs `llama-imatrix` on the F16 file and makes Q4_K_M with that importance matrix (Q8_0 / F16 are unchanged); the manifest records the matrix's sha256. `examples/imatrix_calib.py --src <txt/jsonl ...> --out calib.txt` interleaves calibration sources (default 600k characters). With `--imatrix-data calib.txt` (v5.208) it first runs `llama-imatrix` on the F16 file and makes Q4_K_M with that importance matrix (Q8_0 / F16 are unchanged); the manifest records the matrix's sha256. `examples/imatrix_calib.py --src <txt/jsonl ...> --out calib.txt` interleaves calibration sources (default 600k characters).

**Speculative decoding (v5.209).** A cheap drafter proposes tokens that the main model checks in one batch, so generation is faster and the output stays the main model's own. `package_hf.py --draft L24=<drafter GGUF> --draft-base <id>` copies the drafter into the tier package and its zips and writes the `llama-server --spec-type ... -md <drafter>` command into the package README (llama.cpp only; Ollama has no draft models). The default kind, `--spec-type draft-mtp`, is the main model's multi-token-prediction head: Gemma 4 ships one per size (`google/gemma-4-*-it-assistant`, GGUF architecture `gemma4-assistant`), it reuses the main model's KV cache; measured on an A40, 26B-A4B Q4_K_M goes from 95.9 to 152.9 tok/s (1.60x, acceptance 0.59). `draft-simple` takes a smaller model with the same vocabulary, checked the way llama.cpp does (`speculative.vocab_mismatch`: same tokenizer and special tokens, vocab sizes within 128, token texts equal from id 5). Gemma 4 E2B as such a drafter for 26B-A4B was slower (68.1 tok/s, 0.71x), so it is not shipped. `--spec-type ngram-mod` needs no drafter (147.8 tok/s, 1.54x) and suits code and HDL. `examples/spec_bench.py --server <llama-server> --target <main> --draft <drafter> --spec-type draft-mtp` reports tokens/s with and without speculation, the acceptance rate and whether greedy outputs match.

**KV-cache quantization (v5.210).** At long context the KV cache can outgrow the weights. Every package README now gives the llama.cpp flags `-fa on -ctk q8_0 -ctv q8_0` (half the KV memory, near-lossless; the recommended setting, also in the manifest's `kv_cache`) and `q4_0` (a quarter, some loss), plus Ollama's `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0`. `examples/quant_bench.py --bin <llama.cpp bin> --gguf q4=<a> q4_imatrix=<b> --text <eval text> --kv f16 q8_0 q4_0` runs `llama-perplexity` over each GGUF and KV type and reports perplexity and allocated KV size, so imatrix and KV choices are measured, not assumed.

**Expert offload for MoE models (v5.211).** When a package's GGUF is a mixture-of-experts model (its `<arch>.expert_count` metadata), `package_gguf` records the expert count in the manifest and the package README explains llama.cpp's `--cpu-moe` (all expert weights in system RAM, attention and shared weights on the GPU) and `--n-cpu-moe N` (only the first N layers' experts), e.g. Gemma 4 26B-A4B Q4_K_M on a 16 GB card. Unified-memory machines need neither.

**Packages from a Hugging Face checkpoint (v5.196).** Route-B checkpoints are not HeliosLM models, so `examples/package_hf.py --hf <checkpoint> --llama-cpp <checkout> --out dist/ --tiers L8 L16 --name <name> --arch gemma4 --base google/gemma-4-E2B` converts them with llama.cpp's `convert_hf_to_gguf.py` (F16) and `llama-quantize` (Q8_0, Q4_K_M), then writes the same tier layout (`package_gguf`), so `publish_cloudflare.py` bundles them unchanged.

### Tentative product windows (subject to gates)

| Window | Product milestone | Exit criteria |
| --- | --- | --- |
| **2026 Q4** | Foundation developer preview | Windows/Linux CI, reproducible test suite, documented local inference |
| **2027 Q1** | Training & SDK/API | End-to-end train → save → restore → evaluate reproducibility |
| **2027 Q2** | HeliosLM Code beta | Auditable tool execution, human approval for writes, benchmarked real-repo tasks |
| **2027 H2** | HeliosLM Cloud pilot | API reliability, authentication, tenant isolation, billing reconciliation |
| **2028 (tentative)** | Enterprise pilots and Pro research | Private deployment security review and paid pilot validation |
| **2029+ (conditional)** | Frontier challenger research | Pre-registered, reproducible domain-specific evaluation against current baselines |

### Engineering priorities and acceptance gates

- **P0 — Correctness and security:** fix outstanding pytest failures; verify Windows RTX 4060 and Linux CUDA paths; reproducible seeds/checkpoints; sandbox tools, approval gates, rollback and secrets handling.
- **P1 — Usable product:** training/data pipeline, model registry, OpenAI-compatible API, agent task execution, observability, token/GPU cost reporting and user documentation.
- **P2 — Scale research:** MLA/KDA/DSA ablations, expert parallelism, long-context evaluations, distributed training, quantization and multimodal experiments.
- **Evaluation:** publish methodology and comparable baselines for coding (e.g. SWE-bench Verified), reasoning, tool-use, latency, VRAM, reliability and cost; report limitations and negative results.
- **Go/no-go:** do not scale parameter count or launch paid services until quality, security, repeatability, licensing and unit economics meet predeclared thresholds.

### Compute and model strategy

- **Local RTX 4060:** development, CPU/CUDA oracles, tiny-model training and CI reproduction.
- **On-demand RTX PRO 6000 Blackwell 96GB:** prototyping, fine-tuning/quantized inference for suitably sized models, memory and performance measurements; **not** a single-GPU path to training 300B–1T models.
- **Multi-GPU clusters:** only after measured throughput, interconnect, memory, data, reliability and cost justify the scale.
- **Independent model + optional external APIs:** research open architectures while using properly licensed OpenAI/Anthropic or other APIs for routing/benchmarks where permitted. Do not present external model output as an independently trained HeliosLM model or assume API outputs may be used for competitive training.

### Roadmap governance

This section tracks **intent**, not verified implementation status. Track actual completion in GitHub Issues/Milestones and link benchmark artifacts, commit SHAs, reproducible commands and release notes before marking an item complete. Keep the historical `helioslm_v5` code/release numbering distinct from these forward-looking product-generation labels.
<!-- HELIOSLM_PRODUCT_ROADMAP_END -->

## Offline API cost and comparison audit

`examples/analyze_api_usage.py` analyzes saved response JSON without network
access or API credentials. It separates ordinary input, cached reads, cache
writes by lifetime, and output tokens for OpenAI and Anthropic usage formats.
Supply a model-specific rate card with its source and date; missing counters,
missing rates, or mismatched model/tier/context scope yield **unknown** cost.
Estimates cover token charges only, not tool/search fees or an actual invoice.

```bash
python examples/analyze_api_usage.py --records saved_records.json \
  --corpus tasks.jsonl --harness-revision <evaluation-commit> \
  --tokenizer <name-and-revision> --settings evaluation_settings.json \
  --rates rates.json --out api_cost_audit.json
```

The report preserves requested/reported model names and fingerprints, the
corpus SHA-256 and UTF-8 byte count, declared tokenizer and evaluation settings,
and supplied rate assumptions. Labels are not proof of an immutable snapshot
or verified tokenizer. Optional `--outcomes` counts successful **tasks**, so
multiple calls in one task do not inflate the denominator. See `--help` for
input schemas. Legacy aggregate probe summaries cannot recover cache details;
the existing live probe client and historical presets remain unchanged.

For a model-specific comparison, repeat `--expected-reported-model <id>` to
allow exact returned IDs (including explicitly accepted snapshots). An
unexpected or missing returned ID marks `model_identity.status` as `mismatch`
and suppresses `cost_per_correct_usd`; the billed model's token cost remains
visible. Without an allowlist identity is `unverified`. A matching returned
name alone cannot prove the actual weights or detect a hidden provider fallback.

For paired generation evaluations, `examples/analyze_eval_comparison.py` checks
declared checkpoint/tokenizer/data/prompt hashes, harness/grader revisions,
thinking mode, sampling settings, token caps and every planned question/seed/sample.
Missing metadata or attempts block comparison; empty/error attempts remain in the
denominator and unobserved metrics stay unknown. Fixture correctness scores are
suppressed. See [the offline comparison schema and commands](docs/EVAL_COMPARISON.md).

## Appendix: AI EDA closed-loop plan (HeliosLM + minisim tools)

Plan agreed on 2026-12-28. Each minisim tool's README can carry a short
roadmap paragraph that points here. The free minisim tools are Apache-2.0;
the implementation and signoff tools named below are minisim's separately
licensed product. This is a plan, not a release claim.

Four lines of work, in order of priority:

1. v1.0.0: simulator speed gate
2. An AI closed loop from RTL to tapeout
3. Gaps being filled for that flow
4. After v1.0.0

### A.1 v1.0.0: simulator speed gate

v1.0.0 is the finished version of the simulator. It is tagged when all of
the following hold on `main`:

- `msim -compile` passes the speed gate on **every** design in the speed
  table. Each design is run on `msim -compile` and on Verilator on the same
  host, with the same stimulus and the same result checked; the gate's pass
  condition is defined in minisim's `bench/` documentation.
  - the current designs: PicoRV32, Ibex, OpenTitan Earl Grey, Rocket, BOOM,
    OpenC910, NVDLA, OpenPiton, XiangShan;
  - the designs being added, using RTLMeter setups where they exist: CVA6,
    VeeR EH1 and EL2, Vortex, BlackParrot, Caliptra, NaxRiscv / VexRiscv,
    Snitch / Occamy.
- The new designs pass the gate too, not only the original ones: the tag
  waits for them.
- The full test suite passes.

How the work is done: a pure 2-state compiled back end
(`msim -compile -2state-only`, 2-state semantics), smaller per-signal
storage so hot data stays in cache, and cheaper scheduling of clocked
logic. Each change is measured with `bench/` and on the big designs before
it lands. Numbers are published in minisim's speed table once a full
re-measure is done; this page carries no numbers of its own.

### A.2 An AI closed loop from RTL to tapeout

An agent drives every tool, reads what failed, changes the design,
constraints or scripts, and runs again until every check passes. The tools,
not the model, decide whether a step passed: a change is kept only when a
tool measures it as better, as `magent` already does for lint and coverage
(minisim `docs/AGENTS.md`).

The model is pluggable. HeliosLM is to be built into all the tools, so each
tool can explain its own failures and propose fixes; other models work
through the same interface.

The loop converges in three stages. A stage starts only when the one before
it is clean.

#### Stage 1: front end (RTL is correct)

| Step | Tools |
|---|---|
| Simulation and regression | msim, mregress, mbug |
| Lint, clock- and reset-domain crossings | mlint |
| Coverage closure | mcov, mplan |
| Formal properties and equivalence | mformal, mequiv |
| Low-power intent (UPF) | msim -upf, mlint -upf |
| Timing constraints (SDC) | msdc |
| Analog and mixed-signal simulation | mspice with msim co-simulation, real-number models in msim |

#### Stage 2: synthesis to timing and power closure

| Step | Tools |
|---|---|
| Logic synthesis | msynth |
| Timing closure across corners and modes | msta |
| Power at every corner, power optimization | mpower, mpopt |
| FPGA synthesis | mfpga |
| FPGA prototype simulation and regression | msim, mregress on the FPGA netlist |
| Gate-level netlist simulation | msim |
| Equivalence RTL to netlist | mequiv |
| Scan, boundary scan, memory BIST | mdft, mdfti |
| ATPG and fault coverage | matpg |

#### Stage 3: physical implementation to GDS

| Step | Tools |
|---|---|
| Floorplan, IO pad ring, placement, clock tree, routing | mpnr |
| Parasitic extraction | mrcx |
| Signoff timing, multi-corner multi-mode, hold, signal integrity | msta |
| IR drop and electromigration | mpower |
| Timing and functional ECO, then equivalence again | meco, mequiv |
| Gate-level simulation with SDF delays | msim |
| DRC, LVS, antenna, density fill | mpv |
| GDS out | mpnr, mpv |

The work is done in the tools themselves (an agent-facing command per tool
through `mmcp`) and in `magent` (one agent per stage, and one that walks all
three).

### A.3 Gaps being filled for that flow

- **IO pad ring** in place and route, with pad cells in the mini45 library.
- **Real-number modelling (RNM)** in SystemVerilog: `real` ports,
  user-defined nettypes with resolution functions, ADC and DAC models, so
  analog blocks run at close to digital speed in a full-chip regression.
  This is the mixed-signal path for now; full Verilog-AMS is not scheduled.
- **Process libraries that can tape out**: the full flow is proven on open
  PDKs that are fabricated through multi-project wafers: sky130 (in use),
  gf180mcu and sg13g2 (being added). Predictive kits that cannot be
  fabricated (ASAP7 and the like) are not used.
- **Fast regression libraries**: mini45 (our own 45 nm-class test library,
  not fabricable) stays for quick daily regression; mini28, mini16 and
  mini07 test libraries follow later, after the three open PDKs.

### A.4 After v1.0.0

- **AI HDL generation**: generate RTL from a description or a
  specification, then check and repair it with our own lint, simulation and
  formal tools in the same closed loop.
- **FIRRTL / CIRCT input**: read Chisel's intermediate form directly, with
  source locations mapped back to the Scala source for debug.

Decided against: a new hardware description language of our own. Chisel,
SpinalHDL, Amaranth and others already cover that; the work is making the
Verilog they produce simulate and implement better.
