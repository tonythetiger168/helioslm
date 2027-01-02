"""examples/native_moe.py and native_pretrain.py --arch moe (CPU, tiny)."""
import json
from dataclasses import replace

try:
    import pytest
except ImportError:
    # v5.302: also executed directly by the daily gate (no pytest installed).
    from helioslm_v5.tests._pytest_shim import pytest
import torch

from examples.native_moe import NativeMoEConfig, NativeMoELM
from examples.native_pretrain import parser, train
from helioslm_v5.src.training.pretrain import count_params, update_router_biases
from helioslm_v5.tests.test_native_pretrain import TINY, make_data, same_state, weights


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny(**kw):
    base = dict(vocab_size=41, hidden_size=32, intermediate_size=64, num_layers=3,
                num_heads=4, num_kv_heads=2, max_context=16, num_experts=8,
                top_k=2, expert_hidden_size=16, first_dense_layers=1)
    base.update(kw)
    return NativeMoEConfig(**base)


def test_default_m0_size_meta_count():
    c = NativeMoEConfig()
    with torch.device('meta'):
        m = NativeMoELM()
    p = count_params(m)
    assert p["total"] == c.parameter_count() == 1195435920
    assert p["active"] == c.active_parameter_count() == 254076816
    assert c.num_layers == 20 and c.moe_layers == 19
    assert len(m.moe_modules()) == 19 and m.layers[0].dense
    assert m.output.weight is m.embedding.weight


def test_counts_match_modules_for_tiny_variants():
    for kw in ({}, {"num_shared_experts": 0}, {"first_dense_layers": 0},
               {"num_shared_experts": 2, "top_k": 8}):
        c = tiny(**kw)
        m = NativeMoELM(c)
        p = count_params(m)
        assert p["total"] == c.parameter_count()
        assert p["active"] == c.active_parameter_count()
        assert p["embedding"] == m.embedding.weight.numel()
        assert p["non_embedding"] == p["total"] - p["embedding"]


def test_routing_diagnostic():
    from examples.native_moe_ablation import routing_metrics, routing_gate, run

    uniform = routing_metrics([4, 4, 4, 4])
    assert uniform["cv"] == 0 and uniform["entropy"] == 1
    assert uniform["gini"] == 0 and uniform["dead_experts"] == 0
    collapsed = routing_metrics([16, 0, 0, 0])
    assert collapsed["gini"] == .75 and collapsed["dead_experts"] == 3
    assert collapsed["entropy"] == 0
    base = [{"seed": 1, "layers": [collapsed], "val_loss": 1.0}]
    balanced = [{"seed": 1, "layers": [uniform], "val_loss": 1.0}]
    assert routing_gate(base, balanced)["passes"]
    assert not routing_gate(base, base)["passes"]
    with pytest.raises(ValueError):
        routing_metrics([0, 0])
    report = run(2)
    assert report["active_parameter_proxy_relative_delta"] <= .01
    assert len(report["runs"]) == 3
    for mode, rows in report["runs"].items():
        assert len(rows) == 3
        for row in rows:
            assert row["training_tokens"] == 48
            if mode != "dense":
                assert len(row["layers"]) == 2
                assert all(layer["routed_slots"] == 96 for layer in row["layers"])


def test_dispatch_paths_agree():
    from unittest.mock import patch
    from helioslm_v5.src.moe import sigmoid_moe

    torch.manual_seed(7)
    ref = NativeMoELM(tiny(dispatch="blocked")).eval()
    ids = torch.randint(0, 41, (2, 12))

    def run(model):
        logits = model(ids)
        logits.square().mean().backward()
        return logits.detach(), {name: p.grad for name, p in model.named_parameters()}

    want, grads = run(ref)

    def check(disp):
        other = NativeMoELM(tiny(dispatch=disp)).eval()
        other.load_state_dict(ref.state_dict())
        got, other_grads = run(other)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        assert other_grads.keys() == grads.keys()
        for name, expected in grads.items():
            actual = other_grads[name]
            if expected is None:
                assert actual is None, name
            else:
                assert actual is not None and torch.isfinite(actual).all(), name
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    check("batched")
    with patch.object(sigmoid_moe, "HAS_GROUPED_MM", False):
        check("grouped")  # explicit padded fallback

    def reference_grouped_mm(x, weights, *, offs):
        # Independent, differentiable segment-wise matmul oracle. This exercises
        # the unpadded dispatch algorithm, not a hardware grouped-mm kernel.
        ends = offs.tolist()
        assert ends[-1] == x.shape[0]
        starts = [0] + ends[:-1]
        assert all(a < b for a, b in zip(starts, ends))
        assert weights.shape[0] == len(ends)
        return torch.cat([x[a:b] @ weights[i]
                          for i, (a, b) in enumerate(zip(starts, ends))])

    with patch.object(sigmoid_moe, "HAS_GROUPED_MM", True), patch.object(
            sigmoid_moe.F, "grouped_mm", create=True, side_effect=reference_grouped_mm) as spy:
        check("grouped")
        assert spy.call_count == 2 * tiny().moe_layers

    native = getattr(sigmoid_moe.F, "grouped_mm", None)
    if native is None:
        print("grouped_mm native kernel unavailable; only algorithm oracle/fallback verified")
    else:
        # Never count fallback or the reference implementation as native evidence.
        with patch.object(sigmoid_moe, "HAS_GROUPED_MM", True), patch.object(
                sigmoid_moe.F, "grouped_mm", wraps=native) as spy:
            check("grouped")
            assert spy.call_count == 2 * tiny().moe_layers


def test_causal_prefix_gradients_and_router_bias_update():
    torch.manual_seed(31)
    m = NativeMoELM(tiny())
    ids = torch.randint(0, 41, (2, 10))
    prefix_len = 6
    other = ids.clone()
    other[:, prefix_len:] = (other[:, prefix_len:] + 1) % 41

    # The grouped/padded GEMM shape depends on how many tokens use each
    # expert. Compare to a blocked run that never sees the suffix, while
    # checking causal isolation separately with a zero-gradient oracle.
    reference = NativeMoELM(tiny(dispatch="blocked")).eval()
    reference.load_state_dict(m.state_dict())
    m.eval()
    with torch.no_grad():
        expected = reference(ids[:, :prefix_len])
        for inputs in (ids, other):
            torch.testing.assert_close(
                m(inputs)[:, :prefix_len], expected, rtol=1e-6, atol=1e-7,
            )

    # Differentiate through the actual forward, using the per-position
    # embedding output rather than the shared input/output weight.
    embeddings = []
    with m.embedding.register_forward_hook(
            lambda _module, _args, output: embeddings.append(output)):
        logits = m(ids)
    assert len(embeddings) == 1
    (grad,) = torch.autograd.grad(logits[:, :prefix_len].square().sum(), embeddings[0])
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[:, :prefix_len]) > 0
    assert torch.count_nonzero(grad[:, prefix_len:]) == 0

    m.train()
    loss = m.loss(ids); loss.backward()
    assert torch.isfinite(loss)
    for name, p in m.named_parameters():
        if name.endswith("route_bias"):
            assert not p.requires_grad and p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # training forwards counted the load; the aux-free update moves the bias
    assert all(mod.expert_load.sum() > 0 for mod in m.moe_modules())
    assert update_router_biases(m) == 2
    assert all(s > 0 for s in m.routing_stats())


def test_config_validation():
    for bad in ({"top_k": 9}, {"num_experts": 0}, {"first_dense_layers": 4},
                {"num_shared_experts": -1}, {"dispatch": "x"},
                {"balance_strategy": "quantile"}, {"bias_update_rate": float("nan")}):
        with pytest.raises(ValueError):
            tiny(**bad)
    assert replace(tiny(), top_k=8).top_k == 8


MOE = ["--arch", "moe", "--layers", "3", "--experts", "8", "--top-k", "2",
       "--expert-hidden", "16", "--first-dense", "1", "--moe-dispatch", "blocked"]


def margs(data, out, *extra, steps=4, total=4, ckpt=4, chunk=None):
    return parser().parse_args(["--data", str(data), "--out", str(out), *TINY, *MOE,
                                "--steps", str(steps), "--schedule-total", str(total),
                                "--ckpt-every", str(ckpt),
                                "--chunk-steps", str(chunk or ckpt), *extra])


def test_moe_pretrain_resume_identity_and_routing_log(tmp_path):
    data = make_data(tmp_path)
    one = tmp_path / "one"
    s = train(margs(data, one), log=lambda *_: None)
    assert s["steps"] == 4
    ident = json.loads((one / "identity.json").read_text())
    assert ident["model"] == "native_moe.NativeMoELM"
    assert ident["active_parameters"] < ident["parameters"]
    assert {"native_moe.py", "sigmoid_moe.py"} <= set(ident["sources"])
    biases = [v for k, v in weights(one)["model"].items() if k.endswith("route_bias")]
    assert len(biases) == 2 and all(b.abs().sum() > 0 for b in biases)
    rows = [json.loads(x) for x in (one / "routing.jsonl").read_text().splitlines()]
    assert rows[-1]["step"] == 4 and len(rows[-1]["bias_spread"]) == 2
    killed = tmp_path / "killed"
    train(margs(data, killed, steps=2, ckpt=2), log=lambda *_: None)
    train(margs(data, killed, steps=4, ckpt=2), log=lambda *_: None)
    same_state(weights(one), weights(killed))
    with pytest.raises(SystemExit, match="config"):
        train(margs(data, one, "--top-k", "3"), log=lambda *_: None)


def test_dense_identity_has_no_moe_sources(tmp_path):
    data = make_data(tmp_path)
    out = tmp_path / "dense"
    a = parser().parse_args(["--data", str(data), "--out", str(out), *TINY,
                             "--steps", "1", "--schedule-total", "1",
                             "--ckpt-every", "1", "--chunk-steps", "1"])
    train(a, log=lambda *_: None)
    ident = json.loads((out / "identity.json").read_text())
    assert ident["model"] == "native_05b.NativeLM"
    assert set(ident["sources"]) == {"native_05b.py", "native_pretrain.py", "pretrain.py"}
    assert "active_parameters" not in ident and not (out / "routing.jsonl").exists()


def test_harness_loads_moe_run(tmp_path):
    import hashlib
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models
    from examples.native_pretrain import NativeMoETrainLM
    from helioslm_v5.eval.lm_harness import load_pilot
    data = make_data(tmp_path)
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(61)}, unk_token="t0")
              ).save(str(data / "tokenizer.json"))
    meta = json.loads((data / "meta.json").read_text())
    meta["tokenizer_sha256"] = hashlib.sha256((data / "tokenizer.json").read_bytes()).hexdigest()
    (data / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "run"
    train(margs(data, out, steps=2, ckpt=2), log=lambda *_: None)
    model, _, max_len = load_pilot(out, data)
    assert isinstance(model, NativeMoETrainLM) and max_len == 16
    ref = NativeMoETrainLM(model.config)
    ref.load_state_dict(weights(out)["model"])
    x = torch.tensor([[1, 2, 3, 4]])
    assert torch.equal(model(x)[0], ref.eval()(x)[0])
