"""Bounded CPU/CUDA recovery groundwork; synthetic IDs only, not production training.

No downloads, full-size training, pretrained weights, wrapping dataset, or paid APIs.
Checkpoint SHA detects accidental damage, not authenticity of untrusted files.
"""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import shutil

import torch
from examples.native_05b import NativeConfig, NativeLM


def tiny_config():
    return NativeConfig(vocab_size=41, hidden_size=32, intermediate_size=64,
                        num_layers=2, num_heads=4, num_kv_heads=2, max_context=16)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def provenance(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()


def source_hashes():
    return {name: digest(Path(__file__).with_name(name))
            for name in ('native_05b.py', 'native_cpu_runner.py')}


class CpuRun:
    def __init__(self, tokens, config, seed=71, window=8, lr=0.001, device="cpu"):
        if config.parameter_count() > 1000000:
            raise ValueError('development runner limited to one million parameters')
        if type(window) is not int or not 1 <= window < config.max_context:
            raise ValueError('invalid training window')
        if not isinstance(tokens, list) or any(type(x) is not int or not 0 <= x < config.vocab_size for x in tokens):
            raise ValueError('integer token IDs within vocabulary required')
        if len(tokens) < window + 1:
            raise ValueError('insufficient tokens')
        if type(seed) is not int or not math.isfinite(lr) or lr <= 0:
            raise ValueError('invalid seed or learning rate')
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('CPU or CUDA required')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA unavailable')
            if not torch.are_deterministic_algorithms_enabled() or os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
                raise ValueError('deterministic algorithms and CUBLAS workspace required')
            self.device = torch.device('cuda', self.device.index or 0)
        self.tokens = list(tokens)
        self.config, self.seed, self.window, self.lr = config, seed, window, lr
        self.cursor = self.steps = 0
        torch.manual_seed(seed)
        self.model = NativeLM(config).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, foreach=False)

    def step(self):
        if self.cursor + self.window >= len(self.tokens):
            raise StopIteration('data exhausted; no automatic replay')
        ids = torch.tensor([self.tokens[self.cursor:self.cursor + self.window + 1]], dtype=torch.long, device=self.device)
        self.optimizer.zero_grad(set_to_none=True)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            loss = self.model.loss(ids)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise ValueError('nonfinite or missing gradient')
        self.optimizer.step()
        self.cursor += self.window
        self.steps += 1
        return loss.item()

    def save(self, destination):
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.native-stage-', dir=destination.parent))
        try:
            state = {'schema': 2, 'config': asdict(self.config), 'seed': self.seed,
                     'window': self.window, 'lr': self.lr, 'cursor': self.cursor,
                     'steps': self.steps, 'data_sha': provenance(self.tokens),
                     'source_sha': source_hashes(), 'torch_version': str(torch.__version__),
                     'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                     'rng': torch.get_rng_state(), 'device': str(self.device),
                     'cuda_rng': (torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None),
                     'cuda_version': torch.version.cuda,
                     'device_name': (torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'cpu'),
                     'deterministic': torch.are_deterministic_algorithms_enabled()}
            with (staging / 'state.pt').open('wb') as output:
                torch.save(state, output)
                output.flush()
                os.fsync(output.fileno())
            manifest = {'schema': 1, 'state_sha256': digest(staging / 'state.pt'),
                        'scope': 'tiny CPU/CUDA synthetic development; not formal weights'}
            with (staging / 'manifest.json').open('w', encoding='utf-8') as output:
                json.dump(manifest, output, indent=2)
                output.flush()
                os.fsync(output.fileno())
            # Publish only a complete checkpoint directory on the same filesystem.
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    @classmethod
    def restore(cls, directory, tokens):
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('schema') != 1:
            raise ValueError('unsupported manifest schema')
        # Hash and load the same opened file; only restore locally trusted checkpoints.
        with (directory / 'state.pt').open('rb') as source:
            h = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                h.update(chunk)
            if h.hexdigest() != manifest.get('state_sha256'):
                raise ValueError('checkpoint digest mismatch')
            source.seek(0)
            state = torch.load(source, map_location='cpu', weights_only=True)
        if state.get('schema') != 2 or state['data_sha'] != provenance(tokens):
            raise ValueError('data provenance mismatch')
        if state['source_sha'] != source_hashes() or state['torch_version'] != str(torch.__version__):
            raise ValueError('source or torch version mismatch')
        run = cls(tokens, NativeConfig(**state['config']), state['seed'], state['window'], state['lr'], state['device'])
        name = torch.cuda.get_device_name(run.device) if run.device.type == 'cuda' else 'cpu'
        if (state['device_name'] != name or state['cuda_version'] != torch.version.cuda
                or state['deterministic'] != torch.are_deterministic_algorithms_enabled()):
            raise ValueError('runtime mismatch')
        cursor, steps = state['cursor'], state['steps']
        if (type(cursor) is not int or type(steps) is not int or steps < 0
                or cursor != steps * run.window or not 0 <= cursor < len(tokens)):
            raise ValueError('invalid data cursor')
        run.model.load_state_dict(state['model'], strict=True)
        run.optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if run.device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], run.device)
        run.cursor, run.steps = cursor, steps
        return run
