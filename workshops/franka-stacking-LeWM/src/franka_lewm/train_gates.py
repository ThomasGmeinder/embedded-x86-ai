"""The checks that must pass before a training launch (scripts/train_in_container.sh runs them in this order).

  dataset    the dataset's record says that the file, as it is now, passed every dataset
             check (franka_lewm.dataset_checks.passed_record decides; nothing is decided here)
  layernorm  torch.nn.LayerNorm still gives wrong gradients on this graphics processor, and
             the replacement gives right ones (franka_lewm.layernorm decides, as in the tests)
  gradients  one training batch through the whole model: the gradients of the training loss
             on the graphics processor equal those on the processor

Two more conditions of a launch have their own owners and are not repeated here:
scripts/in_container.sh refuses to run without the allocator setting, and
scripts/run_in_container.sh refuses to start while another container runs.

The gradients gate uses the training script's own code: the script's configuration with
the same overrides the training gets, its picture preprocessing, its loss function
(`lejepa_forward`) and the library's model. What differs from a training step, so that two
devices can be compared number by number: 32-bit floating point on both, no dropout, and
the same random projections for SIGReg (the loss draws them on the device it runs on).

usage (in the container):
  python -m franka_lewm.train_gates dataset --name franka_train
  python -m franka_lewm.train_gates layernorm
  python -m franka_lewm.train_gates gradients [--batch N] [-- training overrides ...]
exit status: 0 passed, 1 not passed, 3 the gate could not be run
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import math
import os
import sys
import time
from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import torch

from franka_lewm.layernorm import LayerNormOwnAffine, layernorm_gradient_report, replace_layernorm, replacement_matches
from franka_lewm.progress import stage

TRAIN_SCRIPT = '/opt/stable-worldmodel/scripts/train/lewm.py'
# With the stock LayerNorm the gradients of whole parts of the model differed by 0.66 to 250 times their size, or
# were not finite; with the replacement by at most 1.3e-5 (probe_grad.log and probe_grad_fix.log of 2026-12-05).
GRADIENT_LIMIT = 1e-3
LAYERNORM_ROWS = (128, 8224)


def dataset_gate(name: str) -> list[str]:
    from franka_lewm.collect import dataset_path
    from franka_lewm.dataset_checks import passed_record

    passed, reason = passed_record(dataset_path(name))
    print(f'[gate dataset] {reason}', flush=True)
    return [] if passed else [reason]


def layernorm_gate(device: str = 'cuda') -> list[str]:
    problems = []
    stock = layernorm_gradient_report(torch.nn.LayerNorm, rows=max(LAYERNORM_ROWS), device=device)
    print(f'[gate layernorm] stock torch.nn.LayerNorm, {stock["rows"]} rows: {_figures(stock)}', flush=True)
    if not stock['wrong']:
        problems.append('the stock torch.nn.LayerNorm gives right gradients on this graphics processor: the fault is '
                        'gone and the replacement is no longer needed. That is a finding to report; the launch stops '
                        'so that it is seen.')
    for rows in LAYERNORM_ROWS:
        for autocast in (False, True):
            report = layernorm_gradient_report(LayerNormOwnAffine, rows=rows, device=device, autocast=autocast)
            kind = 'bf16' if autocast else '32-bit'
            print(f'[gate layernorm] replacement, {rows} rows, {kind}: {_figures(report)}', flush=True)
            if not replacement_matches(report, autocast):
                problems.append(f'the replacement differs from the processor with {rows} rows in {kind}: {_figures(report)}')
    return problems


def _figures(report: dict) -> str:
    return ', '.join(f'{name.replace("_", " ")} {report[name]:.1e}'
                     for name in ('output', 'weight_gradient', 'bias_gradient', 'input_gradient'))


# ---- the gradients gate ----------------------------------------------------------------

def load_train_script(path: str = TRAIN_SCRIPT):
    """The training script as a module (it runs nothing on import)."""
    spec = importlib.util.spec_from_file_location('lewm_train_script', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compose_training_config(overrides: list[str], script: str = TRAIN_SCRIPT):
    """The configuration the training script gets with these command-line overrides."""
    import stable_pretraining  # noqa: F401  (registers the resolver "eval" that the configuration uses)
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=os.path.join(os.path.dirname(script), 'config'), version_base=None):
        return compose(config_name='lewm', overrides=list(overrides))


def one_training_batch(cfg, train_script, batch_size: int) -> tuple[dict, int]:
    """One batch as the training gets it, and the number of action inputs per model step.

    The dataset and its transforms are put together the way lewm.py does it (lines 97 to
    125 at the pinned commit); the functions are the script's and the library's own.
    """
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from stable_worldmodel.data import column_normalizer

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = dataset_cfg.pop('name')
    dataset = swm.data.load_dataset(name, transform=None, cache_dir=os.environ.get('LOCAL_DATASET_DIR'), **dataset_cfg)
    transforms = [train_script.get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    for column in cfg.data.dataset.keys_to_load:
        if not column.startswith('pixels'):
            transforms.append(column_normalizer(dataset, column, column))
    dataset.transform = spt.data.transforms.Compose(*transforms)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                                         generator=torch.Generator().manual_seed(int(cfg.seed)))
    batch = next(iter(loader))
    return batch, int(cfg.data.dataset.frameskip) * int(dataset.get_dim('action'))


class SameProjections(torch.nn.Module):
    """Runs the library's SIGReg with random projections that are the same on every device.

    SIGReg draws its projections with torch.randn on the device of its input, so two devices
    get different ones. While SIGReg runs, torch.randn is replaced by a version that draws
    on the processor from a fixed seed and moves the numbers to the device asked for.
    """

    def __init__(self, sigreg: torch.nn.Module, seed: int = 0):
        super().__init__()
        self.sigreg = sigreg
        self.seed = seed

    def forward(self, proj):
        randn = torch.randn

        def same_on_every_device(*size, device=None, **kwargs):
            return randn(*size, generator=torch.Generator().manual_seed(self.seed), **kwargs).to(device)

        with mock.patch.object(torch, 'randn', same_on_every_device):
            return self.sigreg(proj)


def loss_gradients(model, sigreg, forward, cfg, batch: dict, device: str) -> tuple[dict, dict]:
    """The script's losses for one batch on `device`, and the gradient of the training loss per weight."""
    model = model.to(device).train()
    model.zero_grad(set_to_none=True)
    holder = SimpleNamespace(model=model, sigreg=sigreg.to(device), log_dict=lambda *args, **kwargs: None)
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    output = forward(holder, data, 'fit', cfg)
    output['loss'].backward()
    losses = {key: float(value.detach()) for key, value in output.items() if 'loss' in key}
    gradients = {name: p.grad.detach().float().cpu() for name, p in model.named_parameters() if p.grad is not None}
    return losses, gradients


def compare_gradients(reference: dict, other: dict) -> dict:
    """Per part of the model (the first two words of a weight's name): the gradient's size in both and their relative difference."""
    parts = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for name, gradient in reference.items():
        part = parts['.'.join(name.split('.')[:2])]
        part[0] += float(gradient.norm()) ** 2
        part[1] += float(other[name].norm()) ** 2
        part[2] += float((gradient - other[name]).norm()) ** 2
        part[3] += int(not bool(torch.isfinite(other[name]).all()) or not bool(torch.isfinite(gradient).all()))
    return {name: {'reference': a ** 0.5, 'other': b ** 0.5, 'not_finite': bad,
                   'relative_difference': float('inf') if bad else d ** 0.5 / (a ** 0.5 + 1e-12)}
            for name, (a, b, d, bad) in parts.items()}


def gradient_problems(losses_cpu: dict, losses_gpu: dict, parts: dict, limit: float = GRADIENT_LIMIT) -> list[str]:
    problems = []
    for name, value in losses_cpu.items():
        other = losses_gpu[name]
        if not (math.isfinite(value) and math.isfinite(other)):
            problems.append(f'{name} is not finite: processor {value}, graphics processor {other}')
        elif abs(value - other) > limit * max(abs(value), 1e-12):
            problems.append(f'{name} differs: processor {value:.6f}, graphics processor {other:.6f}')
    if not parts:
        problems.append('no weight of the model got a gradient')
    for name, part in parts.items():
        if not part['relative_difference'] < limit:  # also true for "not a number"
            problems.append(f'the gradients of {name} differ by {part["relative_difference"]:.2e} of their size '
                            f'(processor {part["reference"]:.4e}, graphics processor {part["other"]:.4e}, '
                            f'{part["not_finite"]} weights not finite); the limit is {limit:.0e}')
    return problems


def gradients_gate(overrides: list[str], batch_size: int | None = None, device: str = 'cuda') -> list[str]:
    import hydra
    from omegaconf import open_dict
    from stable_worldmodel.wm.loss import SIGReg

    train_script = load_train_script()
    cfg = compose_training_config(overrides)
    batch_size = int(cfg.loader.batch_size) if batch_size is None else batch_size
    stage(f'gradients gate: reading one batch of {batch_size} clips from {cfg.data.dataset.name}')
    batch, action_inputs = one_training_batch(cfg, train_script, batch_size)
    with open_dict(cfg):
        cfg.model.action_encoder.input_dim = action_inputs
        cfg.model.predictor.dropout = 0.0
    torch.manual_seed(int(cfg.seed))
    cpu_model = hydra.utils.instantiate(cfg.model)
    print(f'[gate gradients] LayerNorm modules replaced: {replace_layernorm(cpu_model)}', flush=True)
    gpu_model = copy.deepcopy(cpu_model)
    sigreg = SameProjections(SIGReg(**cfg.loss.sigreg.kwargs))

    stage('gradients gate: one step on the processor')
    t0 = time.perf_counter()
    losses_cpu, gradients_cpu = loss_gradients(cpu_model, sigreg, train_script.lejepa_forward, cfg, batch, 'cpu')
    cpu_s = time.perf_counter() - t0
    stage('gradients gate: one step on the graphics processor')
    t0 = time.perf_counter()
    losses_gpu, gradients_gpu = loss_gradients(gpu_model, copy.deepcopy(sigreg), train_script.lejepa_forward, cfg, batch, device)
    gpu_s = time.perf_counter() - t0

    parts = compare_gradients(gradients_cpu, gradients_gpu)
    print(f'[gate gradients] losses on the processor {losses_cpu} ({cpu_s:.1f} s), on the graphics processor '
          f'{losses_gpu} ({gpu_s:.1f} s)', flush=True)
    for name, part in parts.items():
        print(f'[gate gradients]   {name:28s} processor {part["reference"]:.4e}  graphics processor {part["other"]:.4e}  '
              f'relative difference {part["relative_difference"]:.2e}', flush=True)
    del gpu_model
    torch.cuda.empty_cache()
    return gradient_problems(losses_cpu, losses_gpu, parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='The checks before a training launch.')
    parser.add_argument('gate', choices=['dataset', 'layernorm', 'gradients'])
    parser.add_argument('--name', help='dataset name, for the gate "dataset"')
    parser.add_argument('--batch', type=int, default=None, help='clips in the batch of the gate "gradients" (default: as in training)')
    # The training overrides follow "--" and are cut off here. As an optional list of positional arguments
    # argparse fills them, with nothing, when it reads the gate's name, and then refuses what follows "--"
    # (runs/gate-gradients-16-20261205-163411/job.log: "unrecognized arguments").
    argv = list(sys.argv[1:] if argv is None else argv)
    overrides = []
    if '--' in argv:
        cut = argv.index('--')
        argv, overrides = argv[:cut], argv[cut + 1:]
    args = parser.parse_args(argv)
    if overrides and args.gate != 'gradients':
        print(f'SETUP FAILURE: training overrides after "--" belong to the gate "gradients", not to "{args.gate}"', flush=True)
        return 3
    if args.gate == 'dataset' and not args.name:
        print('SETUP FAILURE: the gate "dataset" needs --name', flush=True)
        return 3
    if args.gate != 'dataset' and not torch.cuda.is_available():
        print('SETUP FAILURE: no graphics processor in this container', flush=True)
        return 3
    t0 = time.perf_counter()
    if args.gate == 'dataset':
        problems = dataset_gate(args.name)
    elif args.gate == 'layernorm':
        problems = layernorm_gate()
    else:
        problems = gradients_gate(overrides, args.batch)
    for problem in problems:
        print(f'[gate {args.gate}] PROBLEM: {problem}', flush=True)
    print(f'[gate {args.gate}] {"NOT PASSED" if problems else "PASSED"} in {time.perf_counter() - t0:.1f} s', flush=True)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
