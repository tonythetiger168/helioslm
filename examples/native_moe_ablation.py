"""Bounded, CPU-only native MoE routing and matched-active-parameter probe.

Synthetic cyclic tokens diagnose the implementation, not language quality.
Run from the repository root: python -m examples.native_moe_ablation --steps 1000
With no seed flags, the routing gate uses the fixed seeds 7, 31, and 73.
Use --seed SEED or --seeds SEED [SEED ...] for the shared A/B report format.
No model downloads, checkpoints, network, or GPU allocation.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path


DEFAULT_SEEDS = (7, 31, 73)


def routing_metrics(counts):
    """Population CV, normalized entropy and Gini of routed-slot counts."""
    if not counts or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("expected nonnegative integer expert counts")
    total = sum(counts)
    if not total:
        raise ValueError("no routed slots; metrics are undefined")
    n = len(counts)
    mean = total / n
    probabilities = [c / total for c in counts]
    return {
        "counts": list(counts),
        "routed_slots": total,
        "cv": math.sqrt(sum((c - mean) ** 2 for c in counts) / n) / mean,
        "entropy": (-sum(p * math.log(p) for p in probabilities if p)
                    / math.log(n) if n > 1 else 1.0),
        "gini": sum(abs(a - b) for a in counts for b in counts) / (2 * n * total),
        "dead_experts": sum(c == 0 for c in counts),
    }


def routing_gate(baseline, candidate):
    """Provisional diagnostic gate, not a model promotion or accuracy claim."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("matched nonempty seed lists required")
    for a, b in zip(baseline, candidate):
        if a["seed"] != b["seed"] or not a["layers"] or len(a["layers"]) != len(b["layers"]):
            raise ValueError("seed/layer mismatch")
        if any(not math.isfinite(r["val_loss"]) or r["val_loss"] <= 0 for r in (a, b)):
            raise ValueError("invalid validation loss")
    base_cv = statistics.median(statistics.mean(x["cv"] for x in r["layers"])
                                for r in baseline)
    candidate_cv = statistics.median(statistics.mean(x["cv"] for x in r["layers"])
                                     for r in candidate)
    max_loss_ratio = max(b["val_loss"] / a["val_loss"]
                         for a, b in zip(baseline, candidate))
    no_dead = all(x["dead_experts"] == 0 for r in candidate for x in r["layers"])
    return {"baseline_median_layer_cv": base_cv,
            "candidate_median_layer_cv": candidate_cv,
            "max_paired_loss_ratio": max_loss_ratio,
            "no_dead_experts": no_dead,
            "passes": base_cv > 0 and candidate_cv <= .8 * base_cv
            and max_loss_ratio <= 1.01 and no_dead}


def run(steps, seeds=DEFAULT_SEEDS):
    import torch
    from examples.native_05b import NativeConfig, NativeLM
    from examples.native_moe import NativeMoEConfig, NativeMoELM
    from helioslm_v5.src.training.pretrain import update_router_biases

    torch.set_num_threads(1)
    batch, seq, vocab = 2, 12, 41
    dims = dict(vocab_size=vocab, hidden_size=32, num_layers=3,
                num_heads=4, num_kv_heads=2, max_context=16)
    moe_dims = dict(**dims, intermediate_size=64, num_experts=8, top_k=2,
                    expert_hidden_size=16, first_dense_layers=1,
                    num_shared_experts=1, dispatch="blocked")
    target = NativeMoEConfig(**moe_dims).active_parameter_count()
    # Same depth, widths, attention and token count; only FFN width differs.
    dense_cfg = min((NativeConfig(**dims, intermediate_size=f) for f in range(1, 129)),
                    key=lambda c: abs(c.parameter_count() - target))
    proxy_delta = abs(dense_cfg.parameter_count() - target) / target
    if proxy_delta > .01:
        raise RuntimeError("active-parameter proxy match exceeds 1%")

    def sample(generator):
        start = torch.randint(vocab, (batch, 1), generator=generator)
        stride = torch.randint(1, 5, (batch, 1), generator=generator)
        return (start + stride * torch.arange(seq + 1)) % vocab

    def trial(seed, mode):
        torch.manual_seed(seed)
        training_rng = torch.Generator().manual_seed(seed + 100)
        validation_rng = torch.Generator().manual_seed(seed + 10000)
        if mode == "dense":
            model = NativeLM(dense_cfg)
            experts = []
        else:
            model = NativeMoELM(NativeMoEConfig(
                **moe_dims, bias_update_rate=0 if mode == "no_bias" else .001))
            experts = model.moe_modules()
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
        counts = [[0] * 8 for _ in experts]
        window = min(100, steps)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(sample(training_rng))
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: seed={seed} mode={mode} step={step}")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in model.parameters()):
                raise RuntimeError(f"nonfinite gradients: seed={seed} mode={mode} step={step}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            for layer, mod in enumerate(experts):
                observed = mod.expert_load.tolist()
                if any(v < 0 or int(v) != v for v in observed) or sum(observed) != batch * seq * 2:
                    raise RuntimeError("router load accounting mismatch")
                if step >= steps - window:
                    counts[layer] = [a + int(b) for a, b in zip(counts[layer], observed)]
            if experts:
                update_router_biases(model)
                if any(mod.expert_load.sum().item() != 0 for mod in experts):
                    raise RuntimeError("router load was not consumed by update")
        model.eval()
        with torch.no_grad():
            val = statistics.mean(float(model.loss(sample(validation_rng))) for _ in range(16))
        if not math.isfinite(val):
            raise RuntimeError("nonfinite held-out loss")
        return {"seed": seed, "mode": mode, "val_loss": val,
                "training_tokens": steps * batch * seq,
                "window_steps": window, "layers": [routing_metrics(c) for c in counts]}

    rows = {mode: [trial(seed, mode) for seed in seeds]
            for mode in ("no_bias", "heuristic", "dense")}
    paired_ratios = [m["val_loss"] / d["val_loss"]
                     for m, d in zip(rows["heuristic"], rows["dense"])]
    return {"scope": "synthetic_cpu_probe_not_language_quality_or_measured_flops",
            "torch_version": torch.__version__, "steps_per_run": steps,
            "moe_active_params": target, "dense_params": dense_cfg.parameter_count(),
            "active_parameter_proxy_relative_delta": proxy_delta,
            "runs": rows, "routing_gate": routing_gate(rows["no_bias"], rows["heuristic"]),
            "dense_proxy_gate": {"median_paired_loss_ratio": statistics.median(paired_ratios),
                                 "passes": statistics.median(paired_ratios) <= 1.01}}


def experiment(args):
    """Return all three paired arms and their diagnostics for one seed."""
    return {"experiment": "native MoE routing and matched-active-parameter probe",
            "results": run(args.steps, (args.seed,))}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from helioslm_v5.eval import multiseed

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=100)
    multiseed.add_seed_args(ap, default=None)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if not 1 <= args.steps <= 1000:
        ap.error("--steps must be between 1 and 1000")

    if args.seed is None and args.seeds is None:
        payload = run(args.steps)
    else:
        payload = multiseed.run(args, experiment)
    report = json.dumps(payload, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
