"""Angle-Scheduled Muon (ASM) optimizer, vendored for native pretraining.

Source: https://github.com/AMAP-ML/ASM (Apache-2.0), file ``asm.py`` at
commit b99968b5519a2979a13d7f01c82bba262a600608, paper arXiv 2612.34357.
Changes here: this docstring; ``recipe_for`` (a recipe laid out on a
HeliosLM run plan). The optimizer code below is unchanged. The
Newton-Schulz ``orthogonalize`` is itself adapted by the upstream authors
from MIT-licensed code; that notice is kept in
``third_party_licenses/ASM_NewtonSchulz_MIT.txt``.

Upstream's results are from-scratch pretraining of 127M-300M dense
models against Muon; nothing upstream covers fine-tuning or MoE. Use it
in ``examples/native_pretrain.py --optim asm`` as an ablation arm, not
as a default.

---- upstream module docstring ----
Angle-Scheduled Muon and the matched Muon direction baseline.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Recipe:
    steps: int
    batch: int
    lr: float
    warmup: int
    transition: int
    peak: float
    b: float
    preserve: bool
    length: int = 0  # sequence length, zero for images
    a: float = 0.46

    def factor(self, index):
        """Zero-based LR scheduler, also evaluated at t and t_p in Eq. 8."""
        if not 0 <= index <= self.steps:
            raise ValueError("schedule index outside the recipe")
        if index < self.warmup:
            return (index + 1) / self.warmup
        if not self.preserve:
            return min(1.0, (self.steps - index) / (self.steps * 0.2))
        progress = (index - self.warmup) / (self.steps - self.warmup)
        return 0.55 + 0.45 * math.cos(math.pi * progress)

    def theta(self, t):
        """Angular target for update t, starting with t=1."""
        if not 1 <= t <= self.steps:
            raise ValueError("update outside the recipe")
        exponent = self.a if t < self.transition else -self.b
        shape = (t / self.transition) ** exponent
        return self.peak * shape * self.factor(t) / self.factor(self.transition)


RECIPES = {
    "127m": Recipe(16000, 512, 0.02, 160, 2000, 0.016, 1.0, False, 1024),
    "300m": Recipe(16000, 512, 0.02, 160, 2000, 0.016, 1.2, False, 1024),
    "170m": Recipe(50863, 96, 0.00095, 2543, 9537, 0.0077, 0.7, True, 2048),
    "resnet50": Recipe(17400, 512, 0.001, 870, 3262, 0.0154, 0.9, True),
    "vit-s": Recipe(17400, 512, 0.001, 870, 3262, 0.01155, 0.7, True),
}


# Adapted from the non-Triton reference in the training package (licenses/MIT.txt).
def orthogonalize(h):
    """Five Newton–Schulz iterations on a matrix or flattened convolution."""
    x = h.flatten(1)
    if x.is_cuda:
        x = x.bfloat16()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for a, b, c in (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.T if tall else x).reshape_as(h).to(h.dtype)


def _nonzero(norm):
    return torch.where(norm == 0, torch.ones_like(norm), norm)


def angular_delta(weight, direction, theta):
    """Eq. 6, before decoupled decay or projection. Zero inputs give zero."""
    return direction * (-theta * weight.norm() / _nonzero(direction.norm()))


def half_start_theta(recipe, t):
    """Start at half the scheduled angle, then ramp from 20% to 50% of training."""
    u = min(1.0, max(0.0, (t / recipe.steps - 0.2) / 0.3))
    return recipe.theta(t) * (0.75 - 0.25 * math.cos(math.pi * u))


class ASM(torch.optim.Optimizer):
    """Matrix parameters only. Keep embeddings, heads and vectors in AdamW."""

    def __init__(self, params, recipe, *, baseline=False, momentum=0.95, half_start=False):
        super().__init__(params, {"momentum": momentum, "step": 0, "baseline": baseline})
        self.recipe = recipe
        self.half_start = half_start
        if any(p.ndim < 2 for group in self.param_groups for p in group["params"]):
            raise ValueError("ASM requires matrix or convolution weights")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        r = self.recipe
        for group in self.param_groups:
            t = group["step"] + 1
            theta = half_start_theta(r, t) if self.half_start else r.theta(t)
            lr = r.lr * r.factor(t - 1)
            mu = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "buffer" not in state:
                    state["buffer"] = torch.zeros_like(p)
                m = state["buffer"].mul_(mu).add_(p.grad)
                y = orthogonalize(p.grad.add(m, alpha=mu))
                if group["baseline"]:
                    rows, cols = p.shape[0], p.numel() // p.shape[0]
                    scale = (
                        0.2 * math.sqrt(max(rows, cols)) if r.preserve else math.sqrt(rows / cols)
                    )
                    decay = 0.1 if r.preserve else 0.01
                    p.mul_(1 - lr * decay).add_(y, alpha=-lr * scale)
                else:
                    delta = angular_delta(p, y, theta)
                    if r.preserve:
                        z = p + delta
                        radius = z.norm()
                        projected = z * (p.norm() / _nonzero(radius))
                        p.copy_(torch.where(radius == 0, z, projected))
                    else:
                        p.mul_(1 - lr * 0.01).add_(delta)
            group["step"] = t
        return loss


def recipe_for(steps, warmup, lr=0.02, peak=0.016, b=1.0, transition_frac=0.125,
               preserve=False):
    """A ``Recipe`` laid out on a run of ``steps`` optimizer updates.

    Defaults follow upstream's GPT 127M/300M recipes (peak 0.016, b 1.0,
    transition at 2000/16000 = 1/8 of the run, decoupled decay instead of
    norm preservation). ``lr`` only drives that decay in non-preserve mode.
    Not tuned for HeliosLM models."""
    if steps < 2:
        raise ValueError("ASM needs a run of at least 2 updates")
    warmup = max(1, min(int(warmup), steps - 1))
    transition = min(steps, max(warmup + 1, int(round(steps * transition_frac))))
    return Recipe(int(steps), 0, float(lr), warmup, transition, float(peak),
                  float(b), bool(preserve))
