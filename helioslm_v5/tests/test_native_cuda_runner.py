"""Actual CUDA cross-process resume; skipped explicitly when CUDA unavailable."""
import os
from pathlib import Path
import subprocess
import sys
import torch
import pytest


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable; not validated')
def test_cuda_resume_in_fresh_process(tmp_path):
    code = '''
import sys, torch
from examples.native_cpu_runner import CpuRun, tiny_config
from pathlib import Path
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
root = Path(sys.argv[1])
tokens = list(range(17))*5
if sys.argv[2] == 'baseline':
    run = CpuRun(tokens, tiny_config(), device='cuda:0')
    run.step()
    run.save(root/'interrupted')
else:
    run = CpuRun.restore(root/'new directory', tokens)
# Exercise both RNG streams explicitly, in addition to training state.
probe_cpu = torch.rand(7)
probe_cuda = torch.rand(7, device='cuda:0').cpu()
loss = run.step()
run.save(root/sys.argv[2])
torch.save({'loss': loss, 'cpu': probe_cpu, 'cuda': probe_cuda}, root/(sys.argv[2]+'.pt'))
'''
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
    root = Path(__file__).resolve().parents[2]
    first = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path), 'baseline'],
                           cwd=root, env=env, capture_output=True, text=True, timeout=90)
    assert first.returncode == 0, first.stderr
    import shutil
    shutil.copytree(tmp_path/'interrupted', tmp_path/'new directory')
    second = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path), 'resumed'],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90)
    assert second.returncode == 0, second.stderr
    from helioslm_v5.tests.test_native_cpu_runner import same
    load = lambda p: torch.load(p, map_location='cpu', weights_only=True)
    same(load(tmp_path/'baseline.pt'), load(tmp_path/'resumed.pt'))
    same(load(tmp_path/'baseline'/'state.pt'), load(tmp_path/'resumed'/'state.pt'))
