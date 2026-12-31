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


# ----- v5.303: --optim asm (Angle-Scheduled Muon ablation arm) -----------

def test_asm_optim_trains_resumes_exactly_and_is_recorded(tmp_path):
    data = make_data(tmp_path)
    one = tmp_path / "asm_one"
    s = train(args(data, one, "--optim", "asm"), log=lambda *_: None)
    assert s["steps"] == 4
    st = weights(one)
    assert set(st["opt"]) == {"adamw", "asm"}
    assert st["opt"]["asm"]["param_groups"][0]["step"] == 4
    ident = json.loads((one / "identity.json").read_text())
    assert ident["optim"] == {"name": "asm", "peak": 0.016, "b": 1.0,
                              "transition_frac": 0.125}
    assert "asm_optim.py" in ident["sources"]
    # kill + resume == uninterrupted (bitwise on CPU)
    killed = tmp_path / "asm_killed"
    train(args(data, killed, "--optim", "asm", steps=2, ckpt=2), log=lambda *_: None)
    train(args(data, killed, "--optim", "asm", steps=4, ckpt=2), log=lambda *_: None)
    same_state(st, weights(killed))
    # differs from the AdamW run, and an AdamW resume of an ASM dir is refused
    adam = tmp_path / "adam"
    train(args(data, adam), log=lambda *_: None)
    assert "optim" not in json.loads((adam / "identity.json").read_text())
    assert not torch.equal(weights(adam)["model"]["layers.0.q.weight"],
                           st["model"]["layers.0.q.weight"])
    with pytest.raises(SystemExit):
        train(args(data, killed, steps=6, total=4, ckpt=2), log=lambda *_: None)


def test_asm_routing_keeps_embeddings_and_routers_in_adamw():
    from helioslm_v5.src.training.pretrain import _adamw_only
    assert _adamw_only("embedding.weight") and _adamw_only("lm_head.weight")
    assert _adamw_only("layers.1.moe.router.weight")
    assert not _adamw_only("layers.0.q.weight")
    assert not _adamw_only("layers.1.moe.experts.3.w13.weight")


def test_asm_recipe_for_plan():
    from helioslm_v5.src.training.asm_optim import recipe_for
    r = recipe_for(1000, 20)
    assert r.transition == 125 and abs(r.theta(125) - 0.016) < 1e-12
    assert r.theta(1000) == 0.0
    with pytest.raises(ValueError):
        recipe_for(1, 1)
    with pytest.raises(ValueError):
        pretrain(None, None, None, "/nonexistent-unused", steps=1, batch=1, seq=1,
                 optim="sgd")
