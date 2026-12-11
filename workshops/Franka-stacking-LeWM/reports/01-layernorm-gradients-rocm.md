# Draft, not sent: `torch.nn.LayerNorm` returns wrong weight and bias gradients on a Radeon 8060S (gfx1151)

For: the makers of ROCm (AMD's computing software for graphics processors)
and of PyTorch for ROCm. Status: draft of 5 December 2026. Nothing was sent.

## What happens

On the graphics processor, `torch.nn.LayerNorm` returns wrong gradients for
its own weight and bias when the input has 128 or more rows (measured up to
8,224 rows). Its output and the gradient of its input are right. Training a
small vision transformer with a batch of 128 clips ended in a loss of "not a
number" after 12 steps.

## Where

- AMD Ryzen AI Max+ PRO 395, Radeon 8060S (gfx1151), Linux 7.0.0-38-generic
- PyTorch 2.12.0 for ROCm 7.14, in a container

## Measured

At the start of the training run of this workshop
(`runs/train-franka_run1-20261205-164553/job.log`, lines 8 to 12), relative
difference between the processor and the graphics processor for the same
weights and the same input of 192 columns:

| Module | Rows | Output | Weight gradient | Bias gradient | Input gradient |
|---|---|---|---|---|---|
| `torch.nn.LayerNorm` | 8,224 | 7.4e-08 | **6.3e-01** | **6.6e-01** | 1.0e-07 |
| replacement (below) | 128 | 7.7e-08 | 1.2e-07 | 1.3e-07 | 9.4e-08 |
| replacement (below) | 8,224 | 7.5e-08 | 1.8e-07 | 1.8e-07 | 9.5e-08 |

## How to see it

The check is the function `layernorm_gradient_report` in
`src/franka_lewm/layernorm.py`. As a program of its own:

```python
import torch

rows, dim = 8224, 192
generator = torch.Generator().manual_seed(0)
x = torch.randn(rows, dim, generator=generator)
target = torch.randn(rows, dim, generator=generator)
weight = 1.0 + 0.1 * torch.randn(dim, generator=generator)
bias = 0.1 * torch.randn(dim, generator=generator)
gradients = {}
for where in ('cpu', 'cuda'):
    module = torch.nn.LayerNorm(dim)
    with torch.no_grad():
        module.weight.copy_(weight)
        module.bias.copy_(bias)
    module = module.to(where)
    (module(x.to(where)) * target.to(where)).sum().backward()
    gradients[where] = (module.weight.grad.cpu(), module.bias.grad.cpu())
for name, cpu, gpu in zip(('weight', 'bias'), gradients['cpu'], gradients['cuda']):
    print(name, 'gradient, relative difference:', float((cpu - gpu).norm() / cpu.norm()))
```

Expected: both differences near 1e-07. Measured with the workshop's function:
0.63 and 0.66. (The program above is the function written out; it was not run
in this form. Run it once before sending.)

## What works in its place

Calling PyTorch's normalisation without weight and bias and applying them as
a plain multiplication and addition (`LayerNormOwnAffine` in the same file):

```python
y = torch.nn.functional.layer_norm(x, (dim,), None, None, eps) * weight + bias
```

So the fault is in the backward pass of the affine part of the layer-norm
kernel, not in the normalisation.

## Not known

- Whether other graphics processors or other versions of ROCm show it.
- The smallest size below 128 rows at which the gradients are right was not
  searched for in the logs that are kept.
