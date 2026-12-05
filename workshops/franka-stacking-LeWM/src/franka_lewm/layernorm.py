"""A replacement for torch.nn.LayerNorm whose weight and bias gradients are right on this graphics processor.

The fault (measured 2026-12-05, PyTorch 2.12.0 for ROCm 7.14, Radeon 8060S, gfx1151):
torch.nn.LayerNorm returns wrong gradients for its weight and bias on the graphics
processor when the number of normalised rows is 128 up to at least 8,224. Its output
and the gradient of its input are right. With LeWM's batch of 128 clips the loss became
NaN (not a number) after 12 training steps.

The replacement keeps PyTorch's own normalisation, called without weight and bias (that
part is right), and applies weight and bias as a plain multiplication and addition, whose
gradients autograd derives itself. Parameter names and shapes are those of
torch.nn.LayerNorm, so saved weights load into either module.

`layernorm_gradient_report` is the one check of the fault. The tests and the gate before
every training launch (franka_lewm.train_gates) both call it.
"""

from __future__ import annotations

import torch


class LayerNormOwnAffine(torch.nn.Module):
    """LayerNorm over the last axis: PyTorch's normalisation, then weight and bias as elementary operations."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.bias = torch.nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.nn.functional.layer_norm(x, self.normalized_shape, None, None, self.eps) * self.weight
        return y if self.bias is None else y + self.bias


def replace_layernorm(model: torch.nn.Module) -> int:
    """Replace every torch.nn.LayerNorm that has a weight, in place. Returns how many were replaced.

    The names of the model's weights do not change. A LayerNorm over more than the last
    axis is refused instead of being left in place silently.
    """
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if not isinstance(child, torch.nn.LayerNorm) or not child.elementwise_affine:
                continue
            if len(child.normalized_shape) != 1:
                raise ValueError(f'replace_layernorm: {name} normalises over {child.normalized_shape}; only one axis is supported')
            new = LayerNormOwnAffine(child.normalized_shape[0], child.eps, bias=child.bias is not None)
            new.load_state_dict(child.state_dict())
            new.to(device=child.weight.device, dtype=child.weight.dtype)
            setattr(parent, name, new)
            count += 1
    return count


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    if not torch.isfinite(b).all():
        return float('inf')
    return float((a - b).norm() / (a.norm() + 1e-12))


def layernorm_gradient_report(make, rows: int = 8224, dim: int = 192, device: str = 'cuda', autocast: bool = False) -> dict:
    """Compare one module's output and gradients between the processor and `device`.

    `make(dim)` builds the module (torch.nn.LayerNorm, or LayerNormOwnAffine). The same
    weights and the same input are used on both sides. Returns the relative differences;
    'wrong' is True when the weight or bias gradient differs by more than 5 percent.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, dim, generator=generator)
    target = torch.randn(rows, dim, generator=generator)
    weight = 1.0 + 0.1 * torch.randn(dim, generator=generator)
    bias = 0.1 * torch.randn(dim, generator=generator)
    result = {}
    for where in ('cpu', device):
        module = make(dim)
        with torch.no_grad():
            module.weight.copy_(weight)
            module.bias.copy_(bias)
        module = module.to(where)
        xi = x.detach().clone().to(where).requires_grad_(True)
        with torch.autocast(torch.device(where).type, dtype=torch.bfloat16, enabled=autocast and where != 'cpu'):
            y = module(xi)
        (y.float() * target.to(where)).sum().backward()
        result[where] = [t.detach().float().cpu() for t in (y, module.weight.grad, module.bias.grad, xi.grad)]
    names = ('output', 'weight_gradient', 'bias_gradient', 'input_gradient')
    report = {name: _relative(c, g) for name, c, g in zip(names, result['cpu'], result[device])}
    report['wrong'] = max(report['weight_gradient'], report['bias_gradient']) > 5e-2
    report['rows'] = rows
    return report


# The largest relative difference between the processor and the graphics processor at which the replacement
# counts as right: in 32-bit floating point, and under bf16 (16-bit) autocast on the graphics processor.
REPLACEMENT_LIMIT = {False: 1e-4, True: 2e-2}


def replacement_matches(report: dict, autocast: bool) -> bool:
    """Is a report of `layernorm_gradient_report` on the replacement within the limit, in all four figures?"""
    limit = REPLACEMENT_LIMIT[autocast]
    return all(report[name] < limit for name in ('output', 'weight_gradient', 'bias_gradient', 'input_gradient'))
