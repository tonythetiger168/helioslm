"""Generation context-window regression without optional lm-eval dependencies."""

from types import SimpleNamespace

try:
    import pytest
except ImportError:
    from helioslm_v5.tests._pytest_shim import pytest
import torch

from helioslm_v5.eval.lm_harness import HeliosHarnessLM


@pytest.mark.parametrize("max_new, expected_windows", [
    (2, [[7, 8], [7, 8, 1]]),
    (4, [[5, 6, 7, 8], [6, 7, 8, 1], [7, 8, 1, 1], [8, 1, 1, 1]]),
    (6, [[5, 6, 7, 8], [6, 7, 8, 1], [7, 8, 1, 1], [8, 1, 1, 1],
         [1, 1, 1, 1], [1, 1, 1, 1]]),
])
def test_generate_until_keeps_model_inputs_within_context(max_new, expected_windows):
    windows = []

    def logprobs(ids):
        windows.append(ids)
        assert len(ids) <= 4
        return torch.tensor([[0.0, 1.0]])

    adapter = SimpleNamespace(
        max_length=4, eot_token_id=0,
        tok_encode=lambda _: [3, 4, 5, 6, 7, 8],
        tok_decode=lambda ids: "x" * len(ids),
        _logprobs=logprobs,
    )

    request = SimpleNamespace(args=("prompt", {"max_gen_toks": max_new}))
    result = HeliosHarnessLM.generate_until(adapter, [request])
    assert result == ["x" * max_new]
    assert windows == expected_windows


def test_score_keeps_all_continuation_targets():
    windows = []
    def logprobs(ids):
        windows.append(ids)
        assert 0 < len(ids) <= 4
        logits = torch.zeros(len(ids), 16)
        for i, token in enumerate(ids):
            logits[i, (token + 1) % 16] = 1.0
        return torch.log_softmax(logits, dim=-1)

    adapter = SimpleNamespace(max_length=4, eot_token_id=0,
                              _device=torch.device("cpu"), _logprobs=logprobs)
    unit = logprobs([0])[0, 1].item()
    windows.clear()
    score, greedy = HeliosHarnessLM._score(adapter, [1, 2], list(range(3, 13)))
    assert abs(score - 10 * unit) < 1e-5
    assert greedy
    assert windows == [[2, 3, 4, 5], [6, 7, 8, 9], [8, 9, 10, 11]]
    windows.clear()
    short, greedy = HeliosHarnessLM._score(adapter, [], [1])
    assert abs(short - unit) < 1e-5 and greedy
    assert windows == [[0]]
    assert HeliosHarnessLM._score(adapter, [1], []) == (0.0, True)
    _, greedy = HeliosHarnessLM._score(adapter, [1], [2, 3, 4, 5, 8])
    assert not greedy
