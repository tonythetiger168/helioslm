# Route A report: A1 smoke (acceptance) + A2 outcome + stop decision

Route A = prune a Gemma 4 family model, then full-logit KD from the 31B model.
Anchor helioslm 116f39f6b2672173b23ebe6df1ee969436fd9160 (verified on pod, helioslm_commit.txt).
No capability claims: this is a run status report only.

## Cost / GPU
| stage | pod | GPU | hours | USD |
|---|---|---|---|---|
| A1 smoke | t6qrq6vuymjslm | H200 SXM community $3.59/h | 1.459 (job run, excl. boot) | **5.24** |
| A2 attempts that died before results (no logs / missing `datasets`) | xk9v5hde5kssb0, 3i2ozb5r0l4z1j, CPU fetch pod | H200 / PRO 6000 / CPU | — | ~5 |
| A2 (prune + KD + SFT both arms + eval) | jq37spe19kzyel | RTX PRO 6000 secure $2.69/h | 8.781 | **23.62** |
| **total route A** | | | | **~US$34** |

All pods removed (pod query returns null).

## A1 results at a glance (gate: smoke only, report s/step)
| check | result |
|---|---|
| steps | 280 (WSD: warmup 30, decay 20%), 9,175,040 tokens |
| speed | **9.62 s/step** at 32,768 tok/step = 3,409 tok/s (teacher forward dominates) → KD ≈ US$0.29/M tok on H200 |
| KL (forward, T=1) | step 0 6.87; first 10% mean 1.85 → last 10% mean **0.58**; final EMA 0.71 |
| stability | no NaN/Inf (any_nonfinite false); grad-norm spikes only in warmup (max 775 at step 1), then 3–8 at the end |
| reload | HF reload finite (logit absmax 28.75), 2,921,792,512 params, sensible Verilog sample (`if (rst) q = 8'h00; else q = q + 1;`) |
| verdict | **A1 PASS** (2026-12-05 10:44Z) |

KL curve (mean per 10% of steps, from log.jsonl):

| % of run | steps | mean KL | max grad-norm |
|---|---|---|---|
| 0–10 | 0–27 | 1.846 | 775.4 |
| 10–20 | 28–55 | 0.975 | 97.0 |
| 20–30 | 56–83 | 0.838 | 40.6 |
| 30–40 | 84–111 | 0.858 | 43.0 |
| 40–50 | 112–139 | 0.840 | 48.2 |
| 50–60 | 140–167 | 0.780 | 28.0 |
| 60–70 | 168–195 | 0.805 | 76.0 |
| 70–80 | 196–223 | 0.756 | 24.4 |
| 80–90 | 224–251 | 0.728 | 19.8 |
| 90–100 | 252–279 | 0.580 | 14.6 |

## A1 setup
- Student: Gemma 4 E2B pruned by block influence to 12 KV layers [0–4, 8–14] + 12 shared layers [15–24, 33, 34], hidden 1536, FFN 6144 (no width cut). 2.92B total / **1.31B effective** (source E2B 5.10B / 2.76B). Calibration 131,072 tokens, prune 131 s.
- Teacher: google/gemma-4-31B-it bf16.
- KD: forward KL on full logits, chunk 1024, lr 1e-4, wd 0.1, clip 1.0, seq 2048, micro-batch 2 × accum 8 = 32,768 tok/step, PLE frozen, grad checkpointing, 0.75 h budget.
- Data (mix_a1.json, throwaway smoke mix): shailja/Verilog_GitHub 0.7, each row gated (Verilator lint + Yosys synth; ~18% of rows pass) + FineWeb-Edu 0.3.

## Artifacts (HF dataset chienhsinlin/helios-pod-logs, hdl/t6qrq6vuymjslm/a1/)
Checkpoint `final/` (hashes from SHA256SUMS.final, written on the pod after save; the 5.8 GB weights were not re-downloaded for this report):
| file | sha256 |
|---|---|
| model.safetensors (5,843,628,800 B) | f7ff523510ac419035ced28ac80b01e3fb208502355a417babcdb6e6b0593cd3 |
| config.json | d960140fb9b5b740836502e60337db3756cbe63d526e65175f7a366a3b8c3f56 |
| generation_config.json | 8cb828ae33739e804f6b3b57d0c31cb1fa56c3cb1741126e8fd04504ec18a44e |
| tokenizer.json | 9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b |
| tokenizer_config.json | eb8420c7e6bff5bd29009594d8849512d925c9b268ecf3194575c2bc36e2eddb |

Run files (SHA256SUMS; 12 files re-verified 2026-12-08 from the HF copies, all OK; the 10 main ones below):
| file | sha256 |
|---|---|
| smoke_summary.json | c492191f33a58aa6cede3c72ab5e82d865c9e274b39d4509c4e7419f3ce3cd34 |
| cost_report.json | fc0ca9dfe0b488638ca04a2f1cf15834cc2dbad3e4f69031b4e5e5d4b5978242 |
| reload.json | a464b0b17b039f6d48fa4b9719aae72225c12f2778bf75acc70d99de8c20d012 |
| result.json | eef41dd65a838362ff7b1a8100515d87ecb8682daf465adb1746c5f55f0dc82f |
| run.json | c411e36b0d0ee6ab04905e8efa78933efa99a871d65673dff7d4ff56b189d47e |
| prune.json | a7c9ea874193c30a1a0f766d6cd488af6721d57369b91f9089e5de2c4f9fa232 |
| log.jsonl (per-step KL) | 51d744ee7f5fb71a4b1750803a00edad6068056a243b2620394f55a6cb264c9e |
| kd.log | 3f35acd4e1a313c88c1d0c89136228e377802f4bbb52615bf61f41e71cea1f07 |
| mix_a1.json | 42b42f90fc2c272120327dc78fbbd7dbcf6798fa40098c7ea6910a26a218982a |
| helioslm_commit.txt | 2ab0f65450044c6542be8f1d254d16c22966fae066d5ec8268d5a6802d7f2031 |
Also verified OK: prune.log, reload.err. On HF, listed in SHA256SUMS but not re-downloaded here: run.log, dl.log, fetch.log, data_manifest.json.

## A2 outcome (longer KD, then SFT, started 2026-12-05)
Pod jq37spe19kzyel, logs hdl/jq37spe19kzyel/a2/ (SHA256SUMS there). Same prune config re-done; KD data fetched on the GPU pod (the CPU prefetch pod vanished): ~42M tokens (Stack SV 12M, FineWeb-Edu 21.6M, FineMath 8M; verilog-github fetch failed, so HDL only ~29%), 13-gram decontaminated against VerilogEval / RTLLM / OT-179.
- KD: 1,419 steps / 46.5M tokens / 5.98 h, 15.22 s/step on PRO 6000, KL 1.70 → 0.91 (EMA).
- SFT (CodeV 8,000 rows) on both arms, same recipe; eval on the 3 tiers:

| arm | VerilogEval v2 pass@1 | RTLLM pass@1 (own Icarus harness) | OT-179 pass |
|---|---|---|---|
| prune → KD → SFT | 0.096 | 0.089 | 0 / 179 |
| prune → SFT (control, no KD) | 0.058 | 0.067 | 4 / 179 |

- Gate for A3 (RL) is OT ≥ 59/179 → not reachable; A3 not run (no reward audit started, no RL).
- Weights: HF private chienhsinlin/helios-hdl-routeA kd70m/, sft_kd/, sft_prune/.

## Stop decision
- 2026-12-06 12:30Z decision: stop here, do not run A3 → **route A stopped**. Route A total ~US$34.
- Reading: KD helps the pruned student a little over SFT alone (VE +3.8 pts, RTLLM +2.2 pts) but the 1.3B-effective student is far below the gate. A larger student was not pursued.
