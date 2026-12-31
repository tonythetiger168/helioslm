"""examples/native_pretrain.py: bounded, resumable native pretraining (CPU, tiny)."""
import gc
import importlib
import json

import numpy as np
try:
    import pytest
except ImportError:
    # v5.301: also executed directly by the daily gate (no pytest installed).
    from helioslm_v5.tests._pytest_shim import pytest
import torch

from examples.native_pretrain import NativeTrainLM, bench, parser, train
from helioslm_v5.src.training.pretrain import TokenShard, count_params, pretrain

TINY = ["--hidden", "32", "--intermediate", "64", "--layers", "2", "--heads", "4",
        "--kv-heads", "2", "--seq", "16", "--batch", "2", "--grad-accum", "2",
        "--warmup", "2", "--eval-every", "2", "--eval-windows", "3",
        "--device", "cpu", "--dtype", "fp32", "--min-free-gb", "0"]


def make_data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(0)
    rng.integers(0, 61, 4000, dtype=np.uint16).tofile(d / "train.bin")
    rng.integers(0, 61, 400, dtype=np.uint16).tofile(d / "val.bin")
    (d / "meta.json").write_text(json.dumps(
        {"vocab_size": 61, "tokenizer_sha256": "t" * 64, "val_bytes_per_token": 3.0}))
    return d


def args(data, out, *extra, steps=4, total=4, ckpt=4, chunk=None):
    torch.set_num_threads(1)
    return parser().parse_args(["--data", str(data), "--out", str(out), *TINY,
                                "--steps", str(steps), "--schedule-total", str(total),
                                "--ckpt-every", str(ckpt),
                                "--chunk-steps", str(chunk or ckpt), *extra])


def weights(out):
    return torch.load(out / "ckpt.pt", map_location="cpu", weights_only=True)


def same_nested(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same_nested(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for left, right in zip(a, b):
            same_nested(left, right)
    else:
        assert a == b


def same_state(a, b):
    assert a["step"] == b["step"]
    same_nested(a["model"], b["model"])
    same_nested(a["opt"], b["opt"])
    assert a["config"] == b["config"]


def test_chunked_and_killed_runs_match_uninterrupted(tmp_path):
    data = make_data(tmp_path)
    one = tmp_path / "one"
    assert train(args(data, one), log=lambda *_: None)["steps"] == 4
    chunked = tmp_path / "chunked"
    train(args(data, chunked, ckpt=1), log=lambda *_: None)
    same_state(weights(one), weights(chunked))
    killed = tmp_path / "killed"
    assert train(args(data, killed, steps=2, ckpt=2), log=lambda *_: None)["steps"] == 2
    assert weights(killed)["step"] == 2
    train(args(data, killed, steps=4, ckpt=2), log=lambda *_: None)
    same_state(weights(one), weights(killed))
    steps = [json.loads(x)["step"] for x in (killed / "log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4]
    assert json.loads((killed / "identity.json").read_text())["parameters"] > 0


def test_mismatched_resume_is_refused(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "run"
    train(args(data, out, steps=2, ckpt=2), log=lambda *_: None)
    with pytest.raises(SystemExit, match="seed"):
        train(args(data, out, "--seed", "5"), log=lambda *_: None)
    with pytest.raises(SystemExit, match="schedule_total"):
        train(args(data, out, total=8), log=lambda *_: None)
    with (data / "train.bin").open("r+b") as f:
        f.write(b"\x01\x00")
    with pytest.raises(SystemExit, match="train"):
        train(args(data, out), log=lambda *_: None)
    (out / "identity.json").unlink()
    with pytest.raises(SystemExit, match="without identity"):
        train(args(data, out), log=lambda *_: None)
    with pytest.raises(SystemExit, match="schedule-total"):
        train(args(data, tmp_path / "x", steps=8, total=4), log=lambda *_: None)


def test_bounds_stop_without_skipping(tmp_path):
    data = make_data(tmp_path)
    s = train(args(data, tmp_path / "h", "--max-hours", "1e-12"), log=lambda *_: None)
    assert s["stopped"] == "max_hours" and s["steps"] == 0
    s = train(args(data, tmp_path / "d", "--min-free-gb", "1e9"), log=lambda *_: None)
    assert s["stopped"].startswith("low_disk") and s["steps"] == 0


def test_bench_reports_capacity_and_cleans_up(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "b"
    res = bench(args(data, out, "--bench-steps", "3"), log=lambda *_: None)
    assert res["steps"] == 3 and res["tokens_per_step"] == 64
    assert res["ckpt_gb"] >= 0 and res["val_bits_per_byte"] > 0
    assert not any(out.glob("bench_*"))


def test_pretrain_factory_interface(tmp_path):
    data = make_data(tmp_path)
    from examples.native_05b import NativeConfig
    cfg = NativeConfig(vocab_size=61, hidden_size=32, intermediate_size=64,
                       num_layers=2, num_heads=4, num_kv_heads=2, max_context=16)
    p = count_params(NativeTrainLM(cfg))
    assert p["total"] == p["active"] == cfg.parameter_count()
    with TokenShard(data / "train.bin") as tr, TokenShard(data / "val.bin") as va:
        with pytest.raises(ValueError, match="ce_chunk"):
            pretrain(cfg, tr, va, tmp_path / "c", steps=1, batch=1, seq=8,
                     ce_chunk=4, model_factory=NativeTrainLM)


def test_chunks_resume_from_cpu_and_match(tmp_path):
    data = make_data(tmp_path)
    one = tmp_path / "one"
    train(args(data, one), log=lambda *_: None)
    lines = []
    train(args(data, tmp_path / "c", ckpt=1, chunk=2), log=lines.append)
    assert sum("resumed at step" in str(x) for x in lines) == 1   # chunks 0-2, 2-4
    same_state(weights(one), weights(tmp_path / "c"))


def test_resume_loads_checkpoint_on_cpu_and_releases_container(tmp_path):
    """Regression for #352: no checkpoint container survives the resume load."""
    data = make_data(tmp_path)
    out = tmp_path / "resume"
    train(args(data, out, steps=2, total=4, ckpt=2), log=lambda *_: None)

    module = importlib.import_module("helioslm_v5.src.training.pretrain")
    real_load = torch.load
    calls = []
    released = []

    class TrackedCheckpoint(dict):
        def __del__(self):
            released.append(True)

    def tracked_load(path, *load_args, **load_kwargs):
        loaded = real_load(path, *load_args, **load_kwargs)
        if str(path).endswith("ckpt.pt"):
            calls.append((load_kwargs.get("map_location"),
                          load_kwargs.get("weights_only")))
            # The first read is _done_steps(); the second is pretrain()'s
            # model/optimizer restore. Track only the latter container.
            if len(calls) == 2:
                return TrackedCheckpoint(loaded)
        return loaded

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(module.torch, "load", tracked_load)
        train(args(data, out, steps=4, total=4, ckpt=2), log=lambda *_: None)
    gc.collect()

    assert calls[:2] == [("cpu", True), ("cpu", True)]
    assert released == [True]
    assert [json.loads(line)["step"]
            for line in (out / "log.jsonl").read_text().splitlines()] == [1, 2, 3, 4]


def test_harness_loads_native_run(tmp_path):
    import hashlib
    from tokenizers import Tokenizer, models
    from helioslm_v5.eval.lm_harness import load_pilot
    data = make_data(tmp_path)
    vocab = {f"t{i}": i for i in range(61)}
    Tokenizer(models.WordLevel(vocab, unk_token="t0")).save(str(data / "tokenizer.json"))
    sha = hashlib.sha256((data / "tokenizer.json").read_bytes()).hexdigest()
    meta = json.loads((data / "meta.json").read_text())
    meta["tokenizer_sha256"] = sha
    (data / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "run"
    train(args(data, out, steps=2, ckpt=2), log=lambda *_: None)
    model, tok, max_len = load_pilot(out, data)
    assert max_len == 16 and tok.get_vocab_size() == 61
    ref = NativeTrainLM(model.config)
    ref.load_state_dict(weights(out)["model"])
    x = torch.tensor([[1, 2, 3, 4]])
    assert torch.equal(model(x)[0], ref.eval()(x)[0])
    (data / "tokenizer.json").write_text((data / "tokenizer.json").read_text() + " ")
    with pytest.raises(ValueError, match="tokenizer"):
        load_pilot(out, data)


# ----- v5.304: --optim asm (Angle-Scheduled Muon ablation arm) -----------

MOE_TINY = ["--arch", "moe", "--experts", "4", "--top-k", "2", "--expert-hidden", "16",
            "--first-dense", "1"]


@pytest.mark.parametrize("arch", ["dense", "moe"])
def test_asm_trains_and_resumes_exactly(tmp_path, arch):
    extra = (["--optim", "asm"] + (MOE_TINY if arch == "moe" else []))
    data = make_data(tmp_path)
    one = tmp_path / "asm_one"
    assert train(args(data, one, *extra), log=lambda *_: None)["steps"] == 4
    st = weights(one)
    assert set(st["opt"]) == {"adamw", "asm"}
    assert st["opt"]["asm"]["param_groups"][0]["step"] == 4   # ASM counter
    assert all(s["step"] == 4 for s in st["opt"]["adamw"]["state"].values())
    ident = json.loads((one / "identity.json").read_text())
    # default warmup 2 on a 4-step plan: transition normalized into [2, 3]
    assert ident["optim"] == {"name": "asm", "steps": 4, "warmup": 1, "transition": 2,
                              "lr": 0.02, "peak": 0.016, "b": 1.0, "preserve": False,
                              "transition_frac": 0.125}
    assert "asm_optim.py" in ident["sources"]
    for name, chunk in (("killed", 2), ("chunked", 1)):
        d = tmp_path / name
        train(args(data, d, *extra, steps=2, ckpt=chunk), log=lambda *_: None)
        st2 = weights(d)
        assert st2["opt"]["asm"]["param_groups"][0]["step"] == 2
        train(args(data, d, *extra, steps=4, ckpt=chunk), log=lambda *_: None)
        same_state(st, weights(d))
    # recipe binding: a different recipe or the other optimizer is refused
    with pytest.raises(SystemExit, match="optim"):
        train(args(data, one, *extra, "--asm-peak", "0.02", steps=4), log=lambda *_: None)
    with pytest.raises(SystemExit, match="optim"):
        train(args(data, one, *(MOE_TINY if arch == "moe" else [])), log=lambda *_: None)


def test_asm_differs_from_adamw_and_adamw_schema_unchanged(tmp_path):
    data = make_data(tmp_path)
    adam, asm = tmp_path / "adam", tmp_path / "asm"
    train(args(data, adam), log=lambda *_: None)
    train(args(data, asm, "--optim", "asm"), log=lambda *_: None)
    ia = json.loads((adam / "identity.json").read_text())
    assert "optim" not in ia and "asm_optim.py" not in ia["sources"]
    assert not torch.equal(weights(adam)["model"]["layers.0.q.weight"],
                           weights(asm)["model"]["layers.0.q.weight"])
    with pytest.raises(SystemExit, match="optim"):
        train(args(data, adam, "--optim", "asm"), log=lambda *_: None)


def test_run_dir_from_older_sources_is_refused_untouched(tmp_path):
    """A run started before a hashed source changed (as every run started
    before v5.304 is) is refused on resume, and nothing in it changes."""
    data = make_data(tmp_path)
    old = tmp_path / "old"
    train(args(data, old, steps=2, ckpt=2), log=lambda *_: None)
    ident = json.loads((old / "identity.json").read_text())
    ident["sources"]["pretrain.py"] = "0" * 64      # digest of the older file
    (old / "identity.json").write_text(json.dumps(ident, indent=2) + "\n")
    before = {p.name: p.read_bytes() for p in old.iterdir() if p.is_file()}
    with pytest.raises(SystemExit, match="sources"):
        train(args(data, old, steps=4, ckpt=2), log=lambda *_: None)
    assert {p.name: p.read_bytes() for p in old.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("bad", [
    ["--asm-peak", "nan"], ["--asm-peak", "inf"], ["--asm-peak", "0"],
    ["--asm-b", "-1"], ["--asm-b", "inf"],
    ["--asm-transition-frac", "1"], ["--asm-transition-frac", "0"],
    ["--asm-transition-frac", "nan"]])
def test_asm_invalid_recipe_refused_before_any_output(tmp_path, bad):
    data = make_data(tmp_path)
    out = tmp_path / "never"
    with pytest.raises(SystemExit, match="--optim asm"):
        train(args(data, out, "--optim", "asm", *bad), log=lambda *_: None)
    assert not out.exists()


def test_asm_plan_too_short_refused_before_any_output(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "never2"
    with pytest.raises(SystemExit, match="at least 3"):
        train(args(data, out, "--optim", "asm", steps=2, total=2, ckpt=2),
              log=lambda *_: None)
    assert not out.exists()
    with pytest.raises(ValueError, match="at least 3"):
        pretrain(None, None, None, tmp_path / "never3", steps=2, batch=1, seq=1,
                 optim="asm")
    assert not (tmp_path / "never3").exists()


def test_asm_plan_short_schedules_with_default_warmup_are_finite():
    import math
    from helioslm_v5.src.training.asm_optim import asm_plan, recipe_for
    for steps in list(range(3, 1003)) + [5000, 16000, 305000]:
        p = asm_plan(steps, 1000)              # native_pretrain default warmup
        assert 1 <= p["warmup"] < p["transition"] < steps
        r = recipe_for(steps, 1000)
        ts = range(1, steps + 1) if steps <= 1002 else (1, p["transition"], steps - 1, steps)
        assert all(math.isfinite(r.theta(t)) and r.theta(t) >= 0 for t in ts)
    r = recipe_for(16000, 160)                 # upstream 127m shape
    assert r.transition == 2000 and abs(r.theta(2000) - 0.016) < 1e-12
    assert r.theta(16000) == 0.0
    for bad in (dict(peak=float("nan")), dict(b=float("inf")), dict(lr=0.0),
                dict(transition_frac=1.0), dict(transition_frac=-0.1), dict(peak=True)):
        with pytest.raises(ValueError):
            asm_plan(100, 10, **bad)
    for steps in (2, 1, 0, 2.5, True):
        with pytest.raises(ValueError):
            asm_plan(steps, 10)


def test_asm_routing_keeps_embeddings_and_routers_in_adamw():
    from helioslm_v5.src.training.pretrain import _adamw_only
    assert _adamw_only("embedding.weight") and _adamw_only("lm_head.weight")
    assert _adamw_only("layers.1.moe.router.weight")
    assert not _adamw_only("layers.0.q.weight")
    assert not _adamw_only("layers.1.moe.experts.3.w13.weight")
    with pytest.raises(ValueError):
        pretrain(None, None, None, "/nonexistent-unused", steps=1, batch=1, seq=1,
                 optim="sgd")
