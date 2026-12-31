"""Development-only CPU trainer recovery contracts, using synthetic token IDs."""
import shutil
import torch
try:
    import pytest
except ImportError:
    # v5.301: also executed directly by the daily gate (no pytest installed).
    from helioslm_v5.tests._pytest_shim import pytest
from examples.native_cpu_runner import CpuRun, tiny_config


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


def test_real_new_directory_resume_matches_continuous(tmp_path):
    torch.set_num_threads(1)
    tokens = list(range(17)) * 5
    run = CpuRun(tokens, tiny_config(), seed=71)
    run.step()
    run.save(tmp_path / 'first')
    expected_loss = run.step()
    expected_model = run.model.state_dict()
    expected_optimizer = run.optimizer.state_dict()
    expected_rng = torch.get_rng_state().clone()
    shutil.copytree(tmp_path / 'first', tmp_path / 'new directory')
    resumed = CpuRun.restore(tmp_path / 'new directory', tokens)
    assert resumed.cursor == 8 and resumed.steps == 1
    assert resumed.step() == expected_loss
    assert resumed.cursor == 16 and resumed.steps == 2
    same(expected_model, resumed.model.state_dict())
    same(expected_optimizer, resumed.optimizer.state_dict())
    same(expected_rng, torch.get_rng_state())
    assert resumed.model.output.weight is resumed.model.embedding.weight


def test_reject_changed_data_and_corrupt_checkpoint(tmp_path):
    run = CpuRun(list(range(17)) * 3, tiny_config(), seed=71)
    run.step()
    run.save(tmp_path / 'checkpoint')
    with pytest.raises(ValueError, match='data provenance'):
        CpuRun.restore(tmp_path / 'checkpoint', list(range(16)) * 3)
    path = tmp_path / 'checkpoint' / 'state.pt'
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='checkpoint digest'):
        CpuRun.restore(tmp_path / 'checkpoint', list(range(17)) * 3)


def test_bounds_no_overwrite_and_exhaustion(tmp_path):
    with pytest.raises(ValueError):
        CpuRun([True] * 10, tiny_config())
    run = CpuRun(list(range(9)), tiny_config())
    run.step()
    before = run.steps
    with pytest.raises(StopIteration):
        run.step()
    assert run.steps == before
    run.save(tmp_path / 'saved')
    with pytest.raises(FileExistsError):
        run.save(tmp_path / 'saved')


def test_changed_source_and_invalid_cursor_refused(tmp_path):
    import hashlib
    import json

    tokens = list(range(17)) * 3
    run = CpuRun(tokens, tiny_config())
    run.step()
    directory = tmp_path / 'checkpoint'
    run.save(directory)
    state_path = directory / 'state.pt'
    original = state_path.read_bytes()
    for fault in ('source', 'cursor'):
        state_path.write_bytes(original)
        state = torch.load(state_path, weights_only=True)
        if fault == 'source':
            state['source_sha']['native_05b.py'] = '0' * 64
        else:
            state['cursor'] += 1
        torch.save(state, state_path)
        manifest_path = directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['state_sha256'] = hashlib.sha256(state_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        # A matching digest must not bypass provenance or cursor validation.
        with pytest.raises(ValueError, match='source or torch' if fault == 'source' else 'invalid data cursor'):
            CpuRun.restore(directory, tokens)
