"""native_pretrain.py - bounded, resumable pretraining of the native model.

Trains ``examples/native_05b.NativeLM`` (``--arch dense``, default) or the
mixture-of-experts ``examples/native_moe.NativeMoELM`` (``--arch moe``)
(random initialization, no pretrained weights) with the same loop as ``examples/pilot_100m.py``
(``helioslm_v5.src.training.pretrain.pretrain``): AdamW, cosine/WSD LR,
bf16 autocast on CUDA, held-out bits per byte, checkpoint every
``--ckpt-every`` steps. Batches are a function of (seed, step), so the
data cursor is the step counter and a kill + rerun of the same command
continues exactly where the last checkpoint left off.

Data: a directory made by ``examples/pilot_prepare_data.py`` (or the same
format): ``train.bin`` / ``val.bin`` uint16 token streams and
``meta.json`` with ``vocab_size``, ``tokenizer_sha256`` and
``val_bytes_per_token``.

Bounds: ``--steps`` (optimizer steps this invocation may reach),
``--max-hours`` (wall clock; checked every ``--chunk-steps`` steps) and ``--min-free-gb`` (stops before a checkpoint chunk
when the output disk is short). A run stops, it never skips.

Run identity: the first start writes ``identity.json`` (model config,
data sizes and head/tail digests, tokenizer digest, seed, batch shape,
LR plan, source digests). A later start in the same directory refuses to
resume when any of it differs, or when a checkpoint exists without an
identity. ``--steps`` may grow between starts; the LR plan is fixed by
``--schedule-total``.

Capacity probe: ``--bench-steps N`` trains N steps in a scratch
directory under ``--out`` and prints tokens/s, peak memory, checkpoint
size and save+reload seconds, then exits. Use it before sizing a run.

Optimizer: ``--optim asm`` (v5.304) trains the hidden weight matrices
with Angle-Scheduled Muon (``helioslm_v5/src/training/asm_optim.py``,
vendored, Apache-2.0) instead of AdamW, for an A/B against the default
on the same data and steps. Its recipe is recorded in ``identity.json``.

MoE runs: the routing biases are updated after every optimizer step by
``pretrain`` (aux-loss-free balancing); after each chunk the per-layer
bias spread (``NativeMoELM.routing_stats``) is appended to
``routing.jsonl`` so expert-load drift can be watched during the run.

Example (single 24 GB GPU, B2-format data):
  python examples/native_pretrain.py --data data/b2 --out runs/native05b \\
      --schedule-total 220000 --steps 220000 --batch 4 --grad-accum 8 \\
      --seq 1024 --max-hours 150

Example (MoE, M0 size 1.2B total / 0.25B active, one 48-80 GB GPU):
  python examples/native_pretrain.py --arch moe --data data/b2 \\
      --out runs/m0_moe --schedule-total 61000 --steps 61000 --bench-steps 0
"""
import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from examples.native_05b import NativeConfig, NativeLM  # noqa: E402
from examples.native_moe import NativeMoEConfig, NativeMoELM  # noqa: E402
from helioslm_v5.src.training.pretrain import TokenShard, pretrain  # noqa: E402
from helioslm_v5.src.training.asm_optim import asm_plan  # noqa: E402

SOURCES = (_REPO / "examples" / "native_05b.py",
           _REPO / "examples" / "native_pretrain.py",
           _REPO / "helioslm_v5" / "src" / "training" / "pretrain.py")
ASM_SOURCES = (_REPO / "helioslm_v5" / "src" / "training" / "asm_optim.py",)
MOE_SOURCES = (_REPO / "examples" / "native_moe.py",
               _REPO / "helioslm_v5" / "src" / "moe" / "sigmoid_moe.py",
               _REPO / "helioslm_v5" / "configs" / "config_v5.py")
EDGE = 16 * 2**20          # bytes hashed at each end of a token file


class NativeTrainLM(NativeLM):
    """NativeLM with the ``pretrain`` interface: forward returns a tuple."""

    def forward(self, input_ids):
        return (super().forward(input_ids),)


class NativeMoETrainLM(NativeMoELM):
    """NativeMoELM with the ``pretrain`` interface: forward returns a tuple."""

    def forward(self, input_ids):
        return (super().forward(input_ids),)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def edge_digest(path):
    """sha256 of size + first and last 16 MiB: cheap identity for big shards."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(EDGE))
        if size > EDGE:
            f.seek(max(EDGE, size - EDGE))
            h.update(f.read())
    return {"bytes": size, "edge_sha256": h.hexdigest()}


def native_config(meta, args):
    common = dict(vocab_size=int(meta["vocab_size"]), hidden_size=args.hidden,
                  intermediate_size=args.intermediate,
                  num_heads=args.heads, num_kv_heads=args.kv_heads,
                  max_context=args.seq)
    if args.arch == "dense":
        return NativeConfig(num_layers=args.layers or NativeConfig().num_layers,
                            **common)
    return NativeMoEConfig(num_layers=args.layers or NativeMoEConfig().num_layers, num_experts=args.experts,
                           top_k=args.top_k,
                           num_shared_experts=args.shared_experts,
                           expert_hidden_size=args.expert_hidden,
                           first_dense_layers=args.first_dense,
                           dispatch=args.moe_dispatch,
                           balance_strategy=args.balance,
                           bias_update_rate=args.bias_rate, **common)


def run_identity(cfg, data, meta, args):
    moe = isinstance(cfg, NativeMoEConfig)
    asm = getattr(args, "optim", "adamw") == "asm"
    sources = SOURCES + (MOE_SOURCES if moe else ()) + (ASM_SOURCES if asm else ())
    ident = {"schema": 1,
             "model": "native_moe.NativeMoELM" if moe else "native_05b.NativeLM",
             "config": asdict(cfg), "parameters": cfg.parameter_count(),
            "tokenizer_sha256": meta.get("tokenizer_sha256"),
            "train": edge_digest(data / "train.bin"),
            "val": edge_digest(data / "val.bin"),
            "seed": args.seed, "batch": args.batch, "seq": args.seq,
            "grad_accum": args.grad_accum, "lr": args.lr,
            "warmup": args.warmup, "schedule": args.schedule,
            "schedule_total": args.schedule_total,
            "sources": {p.name: _sha(p) for p in sources}}
    if moe:
        ident["active_parameters"] = cfg.active_parameter_count()
    if asm:
        # only written for ASM runs, so the AdamW identity schema is unchanged
        # (its source digests still change whenever a hashed file changes)
        ident["optim"] = {"name": "asm", **asm_plan(args.schedule_total, args.warmup,
                                                    **asm_cfg(args))}
    return ident


def asm_cfg(args):
    return {"peak": args.asm_peak, "b": args.asm_b,
            "transition_frac": args.asm_transition_frac}


def check_asm(args):
    """Reject an invalid ASM recipe before any output is written."""
    if getattr(args, "optim", "adamw") != "asm":
        return
    try:
        asm_plan(args.schedule_total, args.warmup, **asm_cfg(args))
    except ValueError as exc:
        raise SystemExit(f"--optim asm: {exc}") from None


def check_identity(out, ident):
    """Write identity.json on a fresh run; refuse a mismatched resume."""
    path = out / "identity.json"
    ckpt = out / "ckpt.pt"
    if path.exists():
        old = json.loads(path.read_text())
        diff = sorted(k for k in set(old) | set(ident) if old.get(k) != ident.get(k))
        if diff:
            raise SystemExit(f"refusing to resume {out}: run identity differs in {diff}")
        return "resume" if ckpt.exists() else "fresh"
    if ckpt.exists():
        raise SystemExit(f"refusing to resume {out}: checkpoint without identity.json")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ident, indent=2) + "\n")
    return "fresh"


def _done_steps(out):
    ckpt = out / "ckpt.pt"
    if not ckpt.exists():
        return 0
    return int(torch.load(ckpt, map_location="cpu", weights_only=True)["step"])


def train(args, log=print):
    data, out = Path(args.data), Path(args.out)
    meta = json.loads((data / "meta.json").read_text())
    cfg = native_config(meta, args)
    if args.schedule_total < args.steps:
        raise SystemExit("--schedule-total must be >= --steps")
    check_asm(args)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if args.dtype == "bf16" and device != "cpu"
             else torch.float32)
    ident = run_identity(cfg, data, meta, args)
    mode = check_identity(out, ident)
    moe = isinstance(cfg, NativeMoEConfig)
    active = f", {cfg.active_parameter_count()} active" if moe else ""
    log(f"{mode} run, {cfg.parameter_count()} parameters{active}, device {device}")
    factory = NativeMoETrainLM if moe else NativeTrainLM
    built = []

    def model_factory(c):
        built.append(factory(c))
        return built[-1]

    trainset, valset = TokenShard(data / "train.bin"), TokenShard(data / "val.bin")
    t0 = time.monotonic()
    done = _done_steps(out)
    summary = {"steps": done, "stopped": None}
    try:
        while done < args.steps:
            # 2026-12-27 (v5.301): honor sub-tick budgets. On coarse
            # monotonic clocks (observed on Windows: two consecutive
            # time.monotonic() calls return the SAME value, so the first
            # elapsed>=budget comparison is False even for a 3.6 ns
            # budget) a --max-hours budget smaller than one clock tick
            # could never expire before the first chunk ran to
            # completion. Such a budget means "no usable time at all";
            # the only honest behavior a sub-tick budget supports is to
            # stop immediately.
            if args.max_hours:
                budget_s = args.max_hours * 3600
                if (time.monotonic() - t0) >= budget_s or \
                        budget_s < time.get_clock_info("monotonic").resolution:
                    summary["stopped"] = "max_hours"
                    break
            free_gb = shutil.disk_usage(out).free / 2**30
            if free_gb < args.min_free_gb:
                summary["stopped"] = f"low_disk_{free_gb:.1f}GB"
                break
            target = min(done + max(args.chunk_steps, args.ckpt_every), args.steps)
            summary = pretrain(
                cfg, trainset, valset, out, steps=target, batch=args.batch,
                seq=args.seq, grad_accum=args.grad_accum, lr=args.lr,
                warmup=args.warmup, schedule=args.schedule,
                schedule_total=args.schedule_total,
                eval_every=args.eval_every, eval_windows=args.eval_windows,
                ckpt_every=args.ckpt_every, seed=args.seed, device=device,
                dtype=dtype, bytes_per_token=meta["val_bytes_per_token"],
                peak_flops=args.peak_tflops * 1e12 if args.peak_tflops else None,
                model_factory=model_factory, optim=args.optim,
                asm_cfg=asm_cfg(args) if args.optim == "asm" else None, log=log)
            done = summary["steps"]
            if moe and built:
                with (out / "routing.jsonl").open("a") as f:
                    f.write(json.dumps({"step": done,
                                        "bias_spread": built[-1].routing_stats()}) + "\n")
            built.clear()
            # free the finished chunk's model and optimizer before the next
            # chunk builds its own (they are not needed for the resume)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if summary.get("stopped"):
                break
    finally:
        trainset.close()
        valset.close()
    summary["identity"] = "identity.json"
    (out / "native_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def bench(args, log=print):
    """Short capacity probe in a scratch directory; prints one JSON line."""
    scratch = Path(args.out) / f"bench_{int(time.time())}"
    b = argparse.Namespace(**vars(args))
    b.out, b.steps, b.schedule_total = str(scratch), args.bench_steps, args.bench_steps
    b.ckpt_every = b.eval_every = b.chunk_steps = args.bench_steps
    b.max_hours = 0
    b.eval_windows = min(args.eval_windows, 4)
    t = time.monotonic()
    s = train(b, log=lambda *_: None)
    elapsed = time.monotonic() - t
    recs = [json.loads(x) for x in (scratch / "log.jsonl").read_text().splitlines() if x]
    step_tps = [r["step_tokens_per_s"] for r in recs[1:] if "step_tokens_per_s" in r]
    ck = scratch / "ckpt.pt"
    t = time.monotonic()
    torch.load(ck, map_location="cpu", weights_only=True)
    reload_s = time.monotonic() - t
    res = {"steps": s["steps"], "stopped": s.get("stopped"),
           "tokens_per_step": args.batch * args.seq * args.grad_accum,
           "median_step_tokens_per_s": (sorted(step_tps)[len(step_tps) // 2]
                                        if step_tps else None),
           "peak_mem_gb": max((r.get("peak_mem_gb", 0) for r in recs), default=None),
           "ckpt_gb": round(ck.stat().st_size / 2**30, 3),
           "ckpt_reload_s": round(reload_s, 2), "wall_s": round(elapsed, 1),
           "val_bits_per_byte": recs[-1].get("val_bits_per_byte")}
    log(json.dumps(res))
    if not args.keep_bench:
        shutil.rmtree(scratch)
    return res


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    d = NativeConfig()
    ap.add_argument("--hidden", type=int, default=d.hidden_size)
    ap.add_argument("--intermediate", type=int, default=d.intermediate_size)
    ap.add_argument("--layers", type=int, default=None,
                    help=f"default {d.num_layers} (dense) / {NativeMoEConfig().num_layers} (moe)")
    ap.add_argument("--heads", type=int, default=d.num_heads)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--arch", choices=["dense", "moe"], default="dense")
    m = NativeMoEConfig()
    ap.add_argument("--experts", type=int, default=m.num_experts)
    ap.add_argument("--top-k", type=int, default=m.top_k)
    ap.add_argument("--shared-experts", type=int, default=m.num_shared_experts)
    ap.add_argument("--expert-hidden", type=int, default=m.expert_hidden_size)
    ap.add_argument("--first-dense", type=int, default=m.first_dense_layers)
    ap.add_argument("--moe-dispatch", choices=["grouped", "batched", "blocked"],
                    default=m.dispatch)
    ap.add_argument("--balance", choices=["heuristic", "smebu", "quantile_balancing"],
                    default=m.balance_strategy)
    ap.add_argument("--bias-rate", type=float, default=m.bias_update_rate)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--optim", choices=["adamw", "asm"], default="adamw",
                    help="asm: Angle-Scheduled Muon on hidden matrices (ablation arm; "
                         "embeddings/routers/1-D stay AdamW at --lr)")
    ap.add_argument("--asm-peak", type=float, default=0.016,
                    help="ASM angle at the transition step (upstream GPT recipe)")
    ap.add_argument("--asm-b", type=float, default=1.0,
                    help="ASM decay exponent after the transition")
    ap.add_argument("--asm-transition-frac", type=float, default=0.125,
                    help="transition step as a fraction of --schedule-total")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine")
    ap.add_argument("--schedule-total", type=int, required=True,
                    help="optimizer steps the LR plan is laid out for (fixed per run)")
    ap.add_argument("--steps", type=int, required=True,
                    help="stop at this optimizer step (may grow on later starts)")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-windows", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--chunk-steps", type=int, default=10000,
                    help="steps per pretrain() call; --max-hours / --min-free-gb "
                         "are checked between calls")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--peak-tflops", type=float)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--keep-bench", action="store_true")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.bench_steps:
        bench(args)
    else:
        print("done", json.dumps(train(args)))


if __name__ == "__main__":
    main()
