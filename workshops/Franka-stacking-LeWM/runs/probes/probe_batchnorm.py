"""Probe: why does a training run's validation give much larger losses than its training steps?

Seen in runs/train-franka_run1-20261205-164553/job.log: the last training steps of epoch 1 gave
prediction 0.052 and SIGReg 2.66, the validation right after it 0.119 and 40.2. Both use the
training script's own `lejepa_forward`. What differs is the model's mode: in validation (and in
planning) the two BatchNorm layers of LeWM (projector and pred_proj) use their stored running
averages instead of the statistics of the batch, and dropout is off.

The probe measures, on clips of the training file:
  1. the script's losses with the weights of one epoch in several settings: the device, 32-bit or
     bf16, and where the BatchNorm layers take their statistics from (the batch; the stored
     averages; averages measured afresh on other batches by this probe);
  2. how far the stored averages are from the statistics of real batches (computed on the
     processor in 32-bit), and how much those statistics vary from batch to batch;
  3. whether the graphics processor computes one BatchNorm layer's output and batch statistics
     like the processor does, in 32-bit and in bf16, on the layer's real input.

It decides nothing and changes no file of the run; it writes probe_batchnorm.json into the
folder it runs in.

usage (in the container): python3 -u /workshop/runs/probes/probe_batchnorm.py RUN EPOCH [BATCHES]
"""

import copy
import json
import sys
import time
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from franka_lewm import trained
from franka_lewm.progress import Progress, stage
from franka_lewm.train_gates import SameProjections, load_train_script, one_training_batch

CLIPS = 128  # per batch, as in the training


def split(batch: dict, count: int) -> list[dict]:
    return [{key: value[k * CLIPS:(k + 1) * CLIPS] if torch.is_tensor(value) else value for key, value in batch.items()}
            for k in range(count)]


def batchnorms(model) -> dict:
    return {name: module for name, module in model.named_modules()
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)}


def in_setting(model, statistics: str, dropout: bool):
    """A copy of the model: BatchNorm with the statistics of the batch or with its stored averages; dropout on or off."""
    model = copy.deepcopy(model)
    model.train(dropout)
    for module in batchnorms(model).values():
        module.train(statistics == 'batch')
    return model


def losses(model, sigreg, forward, cfg, batch: dict, device: str, bf16: bool) -> dict:
    """The training script's losses for one batch, and three figures of the embeddings."""
    holder = SimpleNamespace(model=model, sigreg=sigreg, log_dict=lambda *args, **kwargs: None)
    data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    with torch.no_grad(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
        output = forward(holder, data, 'fit', cfg)
    emb = output['emb'].float()
    context, ahead = int(cfg.wm.history_size), int(cfg.wm.num_preds)
    flat = emb.reshape(-1, emb.shape[-1])
    return {
        'prediction': float(output['pred_loss']), 'sigreg': float(output['sigreg_loss']),
        'no_change': float((emb[:, :context] - emb[:, ahead:]).pow(2).mean()),
        'spread_per_dimension': float(flat.std(dim=0).mean()),
        'size_of_the_mean_per_dimension': float(flat.mean(dim=0).abs().mean()),
    }


def mean_of(rows: list[dict]) -> dict:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def quantiles(values: torch.Tensor, at=(0.05, 0.5, 0.95)) -> list[float]:
    return [float(q) for q in torch.quantile(values.double().flatten(), torch.tensor(at, dtype=torch.float64))]


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30))


def main() -> int:
    run_name, epoch = sys.argv[1], int(sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    half = count // 2
    from stable_worldmodel.wm.loss import SIGReg

    run = trained.find_run(run_name, epoch)
    cfg = OmegaConf.load(trained.checkpoints_dir() / run_name / 'config.yaml')
    script = load_train_script()
    stage(f'batch-normalisation probe of {run.weights}: reading {count} batches of {CLIPS} clips from {run.train_dataset}')
    t0 = time.perf_counter()
    whole, _ = one_training_batch(cfg, script, CLIPS * count)
    batches = split(whole, count)
    del whole
    print(f'[probe] {count} batches read in {time.perf_counter() - t0:.1f} s', flush=True)
    calibration, evaluation = batches[:half], batches[half:]

    stage('loading the model')
    model = trained.load_model(run, 'cpu')
    names = list(batchnorms(model))
    stored = {name: (module.running_mean.clone(), module.running_var.clone(), int(module.num_batches_tracked))
              for name, module in batchnorms(model).items()}
    for name, (mean, var, tracked) in stored.items():
        print(f'[probe] {name}: stored averages over {tracked} batches; momentum {batchnorms(model)[name].momentum}; '
              f'stored mean from {float(mean.min()):.3f} to {float(mean.max()):.3f}; stored variance 5 %, median, 95 %: '
              + ', '.join(f'{q:.4g}' for q in quantiles(var)), flush=True)
    sigreg = SameProjections(SIGReg(**cfg.loss.sigreg.kwargs))
    forward = script.lejepa_forward
    result = {'run': run.name, 'epoch': run.epoch, 'batches': count, 'clips_per_batch': CLIPS, 'layers': {}, 'losses': {}}

    # ---- the statistics of real batches, on the processor in 32-bit, with dropout as in training off -------
    captured = {name: [] for name in names}
    cpu_batch_model = in_setting(model, 'batch', dropout=False)
    hooks = [module.register_forward_pre_hook(lambda module, args, name=name: captured[name].append(args[0].detach().float().cpu()))
             for name, module in batchnorms(cpu_batch_model).items()]
    progress = Progress(count, 'batch on the processor')
    cpu_batch_losses = []
    for batch in batches:
        t0 = time.perf_counter()
        cpu_batch_losses.append(losses(cpu_batch_model, sigreg, forward, cfg, batch, 'cpu', bf16=False))
        progress.done(f'{time.perf_counter() - t0:.1f} s')
    for hook in hooks:
        hook.remove()

    fresh = {}
    for name in names:
        means = torch.stack([x.mean(dim=0) for x in captured[name]])
        variances = torch.stack([x.var(dim=0, unbiased=True) for x in captured[name]])
        mean, var, _ = stored[name]
        spread = variances.mean(dim=0).sqrt()
        fresh[name] = (means[:half].mean(dim=0), variances[:half].mean(dim=0))
        layer = {
            'rows_per_batch': int(captured[name][0].shape[0]),
            'stored_mean_minus_batch_mean_in_spreads_5_50_95': quantiles((mean - means.mean(dim=0)).abs() / spread),
            'stored_variance_over_batch_variance_5_50_95': quantiles(var / variances.mean(dim=0)),
            'batch_to_batch_spread_of_the_mean_in_spreads_5_50_95': quantiles(means.std(dim=0) / spread),
            'batch_to_batch_spread_of_the_variance_as_a_share_5_50_95': quantiles(variances.std(dim=0) / variances.mean(dim=0)),
            'size_of_the_mean_in_spreads_5_50_95': quantiles(means.mean(dim=0).abs() / spread),
        }
        result['layers'][name] = layer
        print(f'[probe] {name}, {layer["rows_per_batch"]} rows per batch, {count} batches on the processor in 32-bit; '
              'each figure for the layer\'s 2048 units as 5 %, median, 95 %:', flush=True)
        for key, values in layer.items():
            if key != 'rows_per_batch':
                print(f'[probe]   {key.replace("_5_50_95", "").replace("_", " ")}: ' + ', '.join(f'{v:.4g}' for v in values), flush=True)

    # ---- one BatchNorm layer on its real input: the graphics processor against the processor ----------------
    stage('one batch-normalisation layer on its real input: processor against graphics processor')
    for name in names:
        module = batchnorms(model)[name]
        x = captured[name][half]
        answers = {}
        for device, dtype in (('cpu', torch.float32), ('cpu', torch.bfloat16), ('cuda', torch.float32), ('cuda', torch.bfloat16)):
            running_mean = torch.zeros_like(module.running_mean, device=device)
            running_var = torch.ones_like(module.running_var, device=device)
            key = (device, str(dtype).replace('torch.', ''))
            try:
                with torch.no_grad():
                    y = torch.nn.functional.batch_norm(
                        x.to(device=device, dtype=dtype), running_mean, running_var, module.weight.to(device),
                        module.bias.to(device), training=True, momentum=1.0, eps=module.eps)
            except RuntimeError as error:
                if key == ('cpu', 'float32'):
                    raise
                print(f'[probe] {name} on {key[0]} in {key[1]}: COULD NOT BE COMPUTED: {error}', flush=True)
                continue
            answers[key] = (y.float().cpu(), running_mean.cpu(), running_var.cpu())
        reference = answers[('cpu', 'float32')]
        rows = {}
        for key, (y, running_mean, running_var) in answers.items():
            if key == ('cpu', 'float32'):
                continue
            rows[f'{key[0]} {key[1]}'] = {
                'output': relative(y, reference[0]), 'batch_mean': relative(running_mean, reference[1]),
                'batch_variance': relative(running_var, reference[2]),
                'batch_variance_ratio_5_50_95': quantiles(running_var / reference[2]),
            }
            row = rows[f'{key[0]} {key[1]}']
            print(f'[probe] {name} on {key[0]} in {key[1]}, relative difference to the processor in 32-bit: output '
                  f'{row["output"]:.2e}, batch mean {row["batch_mean"]:.2e}, batch variance {row["batch_variance"]:.2e}; '
                  'variance ratio 5 %, median, 95 %: ' + ', '.join(f'{v:.4g}' for v in row['batch_variance_ratio_5_50_95']), flush=True)
        result['layers'][name]['one_layer_against_the_processor'] = rows

    # ---- the losses in each setting, on the batches the fresh averages were not measured on -----------------
    refreshed = copy.deepcopy(model)
    for name, module in batchnorms(refreshed).items():
        module.running_mean.copy_(fresh[name][0])
        module.running_var.copy_(fresh[name][1])
    settings = [
        ('graphics processor, bf16, batch statistics, dropout on (a training step)', model, 'cuda', True, 'batch', True),
        ('graphics processor, bf16, batch statistics, dropout off', model, 'cuda', True, 'batch', False),
        ('graphics processor, bf16, stored averages (the validation)', model, 'cuda', True, 'stored', False),
        ('graphics processor, bf16, averages measured afresh', refreshed, 'cuda', True, 'stored', False),
        ('graphics processor, 32-bit, batch statistics, dropout off', model, 'cuda', False, 'batch', False),
        ('graphics processor, 32-bit, stored averages (the checks and the planner)', model, 'cuda', False, 'stored', False),
        ('graphics processor, 32-bit, averages measured afresh', refreshed, 'cuda', False, 'stored', False),
        ('processor, 32-bit, stored averages', model, 'cpu', False, 'stored', False),
    ]
    result['losses']['processor, 32-bit, batch statistics, dropout off'] = mean_of(cpu_batch_losses[half:])
    progress = Progress(len(settings), 'setting')
    for label, source, device, bf16, statistics, dropout in settings:
        torch.manual_seed(0)
        candidate = in_setting(source, statistics, dropout).to(device)
        device_sigreg = copy.deepcopy(sigreg).to(device)
        rows = [losses(candidate, device_sigreg, forward, cfg, batch, device, bf16) for batch in evaluation]
        result['losses'][label] = mean_of(rows)
        del candidate
        progress.done(label)
    print(f'[probe] losses, mean over {len(evaluation)} batches of {CLIPS} clips (the same batches in every line):', flush=True)
    for label, row in result['losses'].items():
        print(f'[probe]   {label}: prediction {row["prediction"]:.4f}, SIGReg {row["sigreg"]:.3f}, "no change" {row["no_change"]:.4f}, '
              f'prediction over "no change" {row["prediction"] / max(row["no_change"], 1e-12):.2f}; embedding: spread per dimension '
              f'{row["spread_per_dimension"]:.3f}, size of the mean per dimension {row["size_of_the_mean_per_dimension"]:.3f}', flush=True)
    with open('probe_batchnorm.json', 'w') as f:
        json.dump(result, f, indent=2)
    print('[probe] report probe_batchnorm.json', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
