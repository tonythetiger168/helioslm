# Request: a translation edge model (phone / browser)

Status: requested 2026-11-29 by the LinkUp messenger project. Not started.

## Why

LinkUp translates chat messages with the HeliosLM chat 26B model on a server.
In end-to-end encrypted chats the server cannot read messages, so today the
reader must agree to send the decrypted text to the server. A model that runs
on the phone (or in the browser with WebGPU) would translate those messages
without them leaving the device, and would take load off the server GPUs.

No current HeliosLM checkpoint fits this:

| Checkpoint | Why it does not fit |
|---|---|
| `helioslm-chat-e4b` | General chat model; only a 16 GB BF16 build, no quantized or on-device format. |
| `helioslm-guard-e4b` | Content-safety classifier, not a translator. |
| `helioslm-own-0p3b` | Research base model, no chat or translation tuning. |
| `helioslm-asr-tw-v5` / `v6m` | Speech recognition, 1.55B parameters, Chinese and Taiwanese only. |
| `helioslm-tts-tw-r6` | Speech synthesis, about 3B parameters (6.6 GB). |

## What is asked

A translation model in two sizes, built from the E2B and E4B bases already used
by `helioslm-chat-e4b`, with translation distilled from HeliosLM chat 26B.

| | E2B size | E4B size |
|---|---|---|
| Download | at most 2.2 GB | at most 3.2 GB |
| Formats | LiteRT-LM (`.litertlm`, GPU + web builds) and GGUF Q4 | same |
| Quantization | quantization-aware 4-bit (mixed 2/4/8-bit allowed) | same |
| Languages | the 26 below, any direction, including direct zh-TW <-> X without English pivot | same |
| Quality target (chrF++, FLORES-200, vs chat 26B 4-bit) | within 2 points on every language | within 1 point on every language |
| X -> Traditional Chinese | not below chat 26B | not below chat 26B |
| Simplified characters in zh-TW output | 0% | 0% |
| Speed target | one chat message (about 30 output tokens) in 1 s on a current flagship phone GPU | 2 s |

Languages: zh-TW, zh-CN, yue, en, es, hi, ar, pt (Brazil), bn, ru, ja, fr, de,
ur, id, ko, vi, tr, it, th, fa, fil, ms, sw, pl, uk.

Weakest today, where most of the training data should go: Swahili, Bengali,
Filipino, Urdu, Persian, and X -> Traditional Chinese.

Prompt contract (so the app needs no per-model code): one user turn
"Translate the following chat message into <language name>. Keep names, emoji,
links and @mentions as they are. Reply with only the translation.\n\n<text>",
thinking off, reply = translation only, no quotes or labels.

Optional, higher value: the E2B/E4B bases also take audio input. If the edge
model also transcribes Chinese and Cantonese speech well (character error rate
near 9% on FLEURS Mandarin, today 14-24%), one model can both listen and
translate on the phone.

## Measured baseline

A baseline (FLORES-200 chrF++ per language, on-device size and speed) was
measured on 2026-11-29 and is kept with the project's internal results.

## Reproduce

Benchmark code is in the LinkUp repository
(`tonythetiger168/linkup-messenger`): `scripts/edge-bench/` (FLORES and FLEURS
runners, model list, pod launcher).

```
python scripts/edge-bench/edge_translate.py --base-url http://localhost:8000/v1 --out results/x.json
python scripts/edge-bench/edge_translate.py ... --only x_zh --m 40   # into zh-TW only
```

The LinkUp web app already has an experimental on-device translation path
(WebGPU, LiteRT-LM via the browser runtime). A HeliosLM edge build in
`.litertlm` format can be dropped in by adding its URL to the app's model list.
