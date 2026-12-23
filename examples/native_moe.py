"""Native mixture-of-experts decoder, random initialization only.

Same attention, norms, rotary embedding and tied output as the dense
``examples/native_05b.NativeLM``; the feed-forward of every layer after the
first ``first_dense_layers`` is a routed MoE
(``helioslm_v5.src.moe.sigmoid_moe.DeviceLimitedMoE``): many small experts,
``top_k`` of them per token, plus always-on shared experts. Routing is
sigmoid scoring with an aux-loss-free selection bias (``route_bias``,
updated by ``helioslm_v5.src.training.pretrain.update_router_biases`` after
each optimizer step), so no balancing loss term is added to the objective.

The default configuration is the planned M0 ablation size:
1,195,435,920 total parameters, 254,076,816 active per token
(``NativeMoEConfig().parameter_count()`` / ``.active_parameter_count()``).
It is a development architecture, not a release.

Dispatch: ``"grouped"`` runs each layer's experts as two ``F.grouped_mm``
calls over expert-sorted tokens with no padding (falls back to the padded
``"batched"`` bmm path on a torch without ``F.grouped_mm``); ``"blocked"``
is the per-expert reference loop. All three give the same output up to
floating-point summation order (``helioslm_v5/tests/test_native_moe.py``).
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from examples.native_05b import NativeConfig, RMSNorm, rotary
from helioslm_v5.configs.config_v5 import MoEConfig
from helioslm_v5.src.moe.sigmoid_moe import DeviceLimitedMoE

DISPATCH = ("grouped", "batched", "blocked")
BALANCE = ("heuristic", "smebu", "quantile_balancing")


@dataclass(frozen=True)
class NativeMoEConfig(NativeConfig):
    num_layers: int = 20
    # dense feed-forward width of the first ``first_dense_layers`` layers
    intermediate_size: int = 3328
    num_experts: int = 48
    top_k: int = 6
    num_shared_experts: int = 1
    expert_hidden_size: int = 384
    first_dense_layers: int = 1
    dispatch: str = "grouped"
    balance_strategy: str = "heuristic"
    bias_update_rate: float = 1e-3

    def __post_init__(self):
        super().__post_init__()
        ints = (self.num_experts, self.top_k, self.expert_hidden_size)
        if any(type(x) is not int or x <= 0 for x in ints):
            raise ValueError('positive integer expert dimensions required')
        if self.top_k > self.num_experts:
            raise ValueError('top_k must not exceed num_experts')
        for name in ('num_shared_experts', 'first_dense_layers'):
            v = getattr(self, name)
            if type(v) is not int or v < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        if self.first_dense_layers > self.num_layers:
            raise ValueError('first_dense_layers must not exceed num_layers')
        if self.dispatch not in DISPATCH:
            raise ValueError(f'dispatch must be one of {DISPATCH}')
        if self.balance_strategy not in BALANCE:
            raise ValueError(f'balance_strategy must be one of {BALANCE}')
        if not math.isfinite(self.bias_update_rate) or self.bias_update_rate < 0:
            raise ValueError('bias_update_rate must be finite and >= 0')

    @property
    def moe_layers(self):
        return self.num_layers - self.first_dense_layers

    def _attention(self):
        d = self.hidden_size
        return 2 * d * (d + self.num_kv_heads * (d // self.num_heads))

    def _expert(self):
        return 3 * self.hidden_size * self.expert_hidden_size

    def parameter_count(self):
        """Every parameter, including the (non-trained) routing biases."""
        d = self.hidden_size
        dense = self._attention() + 3 * d * self.intermediate_size + 2 * d
        moe = (self._attention() + 2 * d
               + (self.num_experts + self.num_shared_experts) * self._expert()
               + d * self.num_experts + self.num_experts)
        return (self.vocab_size * d + self.first_dense_layers * dense
                + self.moe_layers * moe + d)

    def active_parameter_count(self):
        """Parameters one token passes through (top_k + shared experts)."""
        d = self.hidden_size
        dense = self._attention() + 3 * d * self.intermediate_size + 2 * d
        moe = (self._attention() + 2 * d
               + (self.top_k + self.num_shared_experts) * self._expert()
               + d * self.num_experts + self.num_experts)
        return (self.vocab_size * d + self.first_dense_layers * dense
                + self.moe_layers * moe + d)

    @property
    def moe(self):
        """``MoEConfig`` view, so ``pretrain.count_params`` sees top_k / E."""
        return self.moe_shim().moe

    def moe_shim(self):
        """The config object ``DeviceLimitedMoE`` reads."""
        return SimpleNamespace(
            hidden_size=self.hidden_size, rms_norm_eps=self.norm_eps,
            moe=MoEConfig(num_experts=self.num_experts,
                          num_activated_experts=self.top_k,
                          num_shared_experts=self.num_shared_experts,
                          expert_hidden_size=self.expert_hidden_size,
                          device_group_size=1,
                          balance_strategy=self.balance_strategy,
                          bias_update_rate=self.bias_update_rate,
                          dispatch=self.dispatch))


class MoEBlock(nn.Module):
    """Pre-norm block: GQA attention, then a dense or routed feed-forward."""

    def __init__(self, c, dense):
        super().__init__(); self.config = c; self.dense = dense
        d = c.hidden_size
        self.norm1 = RMSNorm(d, c.norm_eps); self.norm2 = RMSNorm(d, c.norm_eps)
        kv_width = c.num_kv_heads * (d // c.num_heads)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv_width, bias=False)
        self.v = nn.Linear(d, kv_width, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        if dense:
            f = c.intermediate_size
            self.gate = nn.Linear(d, f, bias=False)
            self.up = nn.Linear(d, f, bias=False)
            self.down = nn.Linear(f, d, bias=False)
        else:
            self.moe = DeviceLimitedMoE(c.moe_shim())

    def out_projections(self):
        """Matrices that write into the residual stream (scaled init)."""
        if self.dense:
            return [self.o, self.down]
        return [self.o] + [e.w2 for e in (*self.moe.experts, *self.moe.shared_experts)]

    def forward(self, x):
        b, t, d = x.shape; c = self.config
        z = self.norm1(x)
        head_dim = d // c.num_heads

        def heads(projection, count):
            return projection(z).view(b, t, count, head_dim).transpose(1, 2)

        q = rotary(heads(self.q, c.num_heads), c.rope_theta)
        k = rotary(heads(self.k, c.num_kv_heads), c.rope_theta)
        v = heads(self.v, c.num_kv_heads)
        value = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=c.num_heads != c.num_kv_heads,
        )
        x = x + self.o(value.transpose(1, 2).contiguous().view(b, t, d))
        z = self.norm2(x)
        if self.dense:
            return x + self.down(F.silu(self.gate(z)) * self.up(z))
        return x + self.moe(z)


class NativeMoELM(nn.Module):
    def __init__(self, config=None):
        super().__init__(); self.config = config or NativeMoEConfig(); c = self.config
        self.embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(MoEBlock(c, i < c.first_dense_layers)
                                    for i in range(c.num_layers))
        self.final_norm = RMSNorm(c.hidden_size, c.norm_eps)
        self.output = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        nn.init.normal_(self.embedding.weight, mean=0, std=c.init_std)
        for layer in self.layers:
            scaled = {id(m.weight) for m in layer.out_projections()}
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    std = (c.init_std / math.sqrt(2 * c.num_layers)
                           if id(module.weight) in scaled else c.init_std)
                    nn.init.normal_(module.weight, mean=0, std=std)
        self.output.weight = self.embedding.weight

    def moe_modules(self):
        return [layer.moe for layer in self.layers if not layer.dense]

    @torch.no_grad()
    def routing_stats(self):
        """Per-MoE-layer spread of the selection bias (max - min).

        The aux-free balancer raises the bias of under-loaded experts, so a
        spread that keeps growing means the router keeps preferring a few
        experts; a bounded spread means the load is being held level.
        """
        return [round(float(m.route_bias.max() - m.route_bias.min()), 6)
                for m in self.moe_modules()]

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.shape[1] < 1 or input_ids.shape[1] > self.config.max_context:
            raise ValueError('expected nonempty batch x sequence within context')
        if input_ids.dtype != torch.long: raise ValueError('int64 token IDs required')
        x = self.embedding(input_ids)
        for layer in self.layers: x = layer(x)
        return self.output(self.final_norm(x))

    def loss(self, input_ids):
        if input_ids.shape[1] < 2: raise ValueError('next-token loss requires at least 2 tokens')
        logits = self(input_ids[:, :-1])
        return F.cross_entropy(logits.float().reshape(-1, self.config.vocab_size),
                               input_ids[:, 1:].reshape(-1))
