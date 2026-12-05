"""Four checks of a trained LeWM on held-out episodes, before any planning is tried with it.

A planner can only work when the model's predictions depend on the actions and when the
goal picture can be told from other pictures. Each check asks one such question on
episodes the training never saw (they were recorded from other seeds):

  one step    Is the predicted next embedding closer to the true next one than the last
              context picture's embedding is ("the picture does not change")? With 1, 2
              and 3 context pictures, because the planner starts an episode with 1.
  rollout     Over 1 to 10 model steps: is the prediction with the true actions closer to
              the truth than the prediction with the actions of another clip? If both are
              equal, the model ignores the actions.
  rank        Among 300 action sequences (the true one and 299 drawn the way the planner
              draws its first round), does the true one get one of the 30 lowest costs,
              with the planner's own cost and the picture 5 model steps ahead as the goal?
              The planner keeps the best 30 of 300.
  positions   Can the hand's and the cubes' positions be read from the embedding with a
              straight-line fit? With `--fit-on NAME` (the training file) the fit is made
              on pictures of every episode of that file and measured on all held-out
              episodes. Without it, the fit is made on two thirds of the held-out episodes
              and measured on the other third. That is too little for the cubes: a cube
              lies still in most pictures of an episode, so the fit sees about as many
              cube positions as it has episodes, for 193 numbers per coordinate, and a
              low figure can then come from the fit and not from the model.

What counts as passed is defined once, in `verdicts`. The second long training run is
started only when all four pass.

The model is used through its own `rollout` and through the planner's own cost
(`ShootingCostEvaluator` with `GoalMSE`), not through a re-implementation.

usage (in the container): python -m franka_lewm.model_checks --run RUN --epoch N --heldout NAME
exit status: 0 all four passed, 1 not all passed, 3 the checks could not be run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from franka_lewm import trained
from franka_lewm.progress import Progress, stage

HORIZONS = 10  # model steps of the rollout check
PLAN_HORIZON = 5  # model steps the planner looks ahead
SAMPLES = 300  # action sequences per planning round
ELITE = 30  # how many of them the planner keeps
STARTS_PER_EPISODE = 8
FIT_STARTS_PER_EPISODE = 3  # clips per episode of the dataset the positions fit is made on: its start, middle and end
BATCH = 16


def wilson_lower(successes: int, trials: int, z: float = 1.96) -> float:
    """Lower end of the 95 % range of a share measured as `successes` of `trials`."""
    if trials == 0:
        return 0.0
    share = successes / trials
    centre = share + z * z / (2 * trials)
    spread = z * math.sqrt(share * (1 - share) / trials + z * z / (4 * trials * trials))
    return max(0.0, (centre - spread) / (1 + z * z / trials))


def chosen_clips(clip_indices, starts_per_episode: int) -> list[tuple[int, int]]:
    """(clip index, episode) drawn evenly over every episode's starts.

    Ordered by the rank of the start first and the episode second, so that neighbours
    in the list come from different episodes.
    """
    by_episode = defaultdict(list)
    for index, (episode, _) in enumerate(clip_indices):
        by_episode[int(episode)].append(index)
    picks = {}
    for episode, indexes in by_episode.items():
        spots = np.linspace(0, len(indexes) - 1, min(starts_per_episode, len(indexes))).round().astype(int)
        picks[episode] = [indexes[spot] for spot in sorted(set(spots.tolist()))]
    chosen = []
    for rank in range(starts_per_episode):
        for episode in sorted(picks):
            if rank < len(picks[episode]):
                chosen.append((picks[episode][rank], episode))
    return chosen


def _expand(tensor: torch.Tensor, samples: int) -> torch.Tensor:
    """(B, ...) to (B, S, ...) without copying."""
    return tensor[:, None].expand(tensor.shape[0], samples, *tensor.shape[1:])


@torch.no_grad()
def predict(model, pixels, embeddings, actions, context: int, candidates) -> torch.Tensor:
    """The model's own rollout from `context` pictures: (B, S, context + T, D).

    `pixels` (B, >=context, C, h, w), `embeddings` their embeddings, `actions`
    (B, >=context-1, A) the action blocks that were executed between the context
    pictures, `candidates` (B, S, T, A) the action blocks from the last context picture on.
    """
    samples = candidates.shape[1]
    info = {
        'pixels': _expand(pixels[:, :context], samples),
        'emb': _expand(embeddings[:, :context], samples),
        'action_history': _expand(actions[:, :context - 1], samples),
    }
    return model.rollout(info, candidates)['predicted_emb']


def _squared(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).pow(2).mean(dim=-1)


@torch.no_grad()
def measure_batch(model, cost, batch: dict, history: int, generator: torch.Generator) -> dict:
    """Everything the four checks need from one batch of clips of `history + HORIZONS` model steps."""
    device = next(model.parameters()).device
    pixels = batch['pixels'].to(device)
    actions = batch['action'].to(device)
    embeddings = model.encode({'pixels': pixels})['emb']  # (B, history + HORIZONS, D)
    out = {'embeddings': embeddings.cpu().numpy()}

    # one step, with 1 to `history` context pictures
    for context in range(1, history + 1):
        predicted = predict(model, pixels, embeddings, actions, context, actions[:, None, context - 1:context])
        out[f'one_step_model_{context}'] = _squared(predicted[:, 0, -1], embeddings[:, context]).cpu().numpy()
        out[f'one_step_no_change_{context}'] = _squared(embeddings[:, context - 1], embeddings[:, context]).cpu().numpy()

    # rollout over HORIZONS model steps: the true actions, and the actions of the neighbouring clip
    future = actions[:, history - 1:history - 1 + HORIZONS]
    both = torch.stack([future, future.roll(1, dims=0)], dim=1)
    predicted = predict(model, pixels, embeddings, actions, history, both)[:, :, history:]
    truth = embeddings[:, history:history + HORIZONS]
    out['rollout_true'] = _squared(predicted[:, 0], truth).cpu().numpy()  # (B, HORIZONS)
    out['rollout_other'] = _squared(predicted[:, 1], truth).cpu().numpy()
    out['rollout_no_change'] = _squared(embeddings[:, history - 1:history], truth).cpu().numpy()

    # rank of the true sequence among SAMPLES, with the planner's cost and the picture PLAN_HORIZON steps ahead
    true_plan = actions[:, history - 1:history - 1 + PLAN_HORIZON]
    drawn = torch.randn(len(pixels), SAMPLES - 1, *true_plan.shape[1:], generator=generator).to(device)
    candidates = torch.cat([true_plan[:, None], drawn], dim=1)
    info = {
        'pixels': _expand(pixels[:, :history], SAMPLES),
        'emb': _expand(embeddings[:, :history], SAMPLES),
        'action_history': _expand(actions[:, :history - 1], SAMPLES),
        'goal_emb': embeddings[:, history - 1 + PLAN_HORIZON][:, None],
    }
    costs = cost.get_cost(info, candidates)  # (B, SAMPLES); the true sequence is the first
    out['rank'] = (1 + (costs[:, 1:] < costs[:, :1]).sum(dim=1)).cpu().numpy()
    return out


def fit_positions(embeddings, positions, fit_rows, test_rows) -> dict:
    """Straight-line fit from embedding to a position (N, 3): fitted on `fit_rows`, measured on `test_rows`."""
    def with_one(x):
        return np.concatenate([x, np.ones((len(x), 1))], axis=1)

    x_fit, y_fit = embeddings[fit_rows].astype(np.float64), positions[fit_rows].astype(np.float64)
    x_test, y_test = embeddings[test_rows].astype(np.float64), positions[test_rows].astype(np.float64)
    weights, *_ = np.linalg.lstsq(with_one(x_fit), y_fit, rcond=None)
    error = with_one(x_test) @ weights - y_test
    spread = y_test - y_fit.mean(axis=0)  # the error of always answering the mean position of the fitted episodes
    return {
        'explained': float(1.0 - (error ** 2).sum() / max((spread ** 2).sum(), 1e-12)),
        'mean_error_cm': float(100.0 * np.linalg.norm(error, axis=1).mean()),
        'mean_error_of_the_mean_position_cm': float(100.0 * np.linalg.norm(spread, axis=1).mean()),
        'fit_pictures': int(len(x_fit)), 'test_pictures': int(len(x_test)),
    }


def position_targets(proprio: np.ndarray, cube_pos: np.ndarray) -> dict:
    """The three positions the fit is asked for, one row of 3 numbers per picture."""
    return {'hand': proprio[..., :3].reshape(-1, 3), 'red cube': cube_pos[..., :3].reshape(-1, 3),
            'green cube': cube_pos[..., 3:6].reshape(-1, 3)}


def load_clips(dataset: str, found, action_transform):
    """Clips of `history + HORIZONS` model steps of a dataset, preprocessed as in the training."""
    import stable_worldmodel as swm

    return swm.data.load_dataset(
        dataset, frameskip=found.frameskip, num_steps=found.history + HORIZONS,
        keys_to_load=['pixels', 'action', 'proprio', 'cube_pos'], keys_to_cache=['action', 'proprio', 'cube_pos'],
        transform=trained.clip_transform(action_transform))


@torch.no_grad()
def position_fit_set(model, dataset: str, found, action_transform, starts_per_episode: int) -> dict:
    """Embeddings and positions of pictures from every episode of `dataset`, for the positions fit."""
    clips = load_clips(dataset, found, action_transform)
    chosen = chosen_clips(clips.clip_indices, starts_per_episode)
    if not chosen:
        raise ValueError(f'{dataset} gives no clip of {found.history + HORIZONS} model steps for the positions fit')
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(clips, [index for index, _ in chosen]),
                                         batch_size=BATCH, shuffle=False, num_workers=0)
    device = next(model.parameters()).device
    progress = Progress(len(loader), 'batch of clips for the positions fit')
    embeddings, proprio, cube_pos = [], [], []
    for batch in loader:
        embeddings.append(model.encode({'pixels': batch['pixels'].to(device)})['emb'].cpu().numpy())
        proprio.append(batch['proprio'].numpy())
        cube_pos.append(batch['cube_pos'].numpy())
        progress.done(f'{len(batch["pixels"])} clips')
    embeddings = np.concatenate(embeddings)
    return {'name': Path(dataset).name, 'episodes': len({episode for _, episode in chosen}),
            'embeddings': embeddings.reshape(-1, embeddings.shape[-1]),
            **position_targets(np.concatenate(proprio), np.concatenate(cube_pos))}


def figures_from(parts: list[dict], episodes: np.ndarray, proprio: np.ndarray, cube_pos: np.ndarray, history: int,
                 fit: dict | None = None) -> dict:
    """The figures of the four checks from the per-batch measurements.

    `fit`: what `position_fit_set` returns. With it the positions are fitted on its pictures
    and measured on every picture of the held-out clips.
    """
    def joined(name):
        return np.concatenate([part[name] for part in parts])

    clips = len(episodes)
    figures = {'clips': int(clips), 'episodes': int(len(set(episodes.tolist())))}

    figures['one_step'] = {}
    for context in range(1, history + 1):
        model, same = joined(f'one_step_model_{context}'), joined(f'one_step_no_change_{context}')
        figures['one_step'][str(context)] = {
            'model': float(model.mean()), 'no_change': float(same.mean()),
            'model_over_no_change': float(model.mean() / max(same.mean(), 1e-12)),
            'share_of_clips_where_the_model_is_closer': float((model < same).mean()),
        }

    true, other, same = joined('rollout_true'), joined('rollout_other'), joined('rollout_no_change')
    figures['rollout'] = {}
    for step in range(HORIZONS):
        wins = int((true[:, step] < other[:, step]).sum())
        figures['rollout'][str(step + 1)] = {
            'true_actions': float(true[:, step].mean()), 'other_actions': float(other[:, step].mean()),
            'no_change': float(same[:, step].mean()),
            'clips_where_true_is_closer': wins, 'share': wins / clips, 'share_lower_end': wilson_lower(wins, clips),
        }

    rank = joined('rank')
    in_elite = int((rank <= ELITE).sum())
    figures['rank'] = {
        'cases': int(clips), 'samples': SAMPLES, 'elite': ELITE, 'horizon_model_steps': PLAN_HORIZON,
        'cases_in_the_elite': in_elite, 'share': in_elite / clips, 'share_lower_end': wilson_lower(in_elite, clips),
        'share_by_chance': ELITE / SAMPLES, 'median_rank': float(np.median(rank)),
        'cases_ranked_first': int((rank == 1).sum()),
    }

    embeddings = joined('embeddings')
    per_clip = embeddings.shape[1]
    rows_episode = np.repeat(episodes, per_clip)
    flat = embeddings.reshape(-1, embeddings.shape[-1])
    order = sorted(set(episodes.tolist()))
    targets = position_targets(proprio, cube_pos)
    if fit is None:
        test_episodes = set(order[2::3])  # every third episode is kept for measuring
        test_rows = np.isin(rows_episode, list(test_episodes))
        figures['positions'] = {'fitted_on': 'the held-out episodes that are not measured',
                                'fit_episodes': len(order) - len(test_episodes), 'test_episodes': len(test_episodes)}
    else:
        test_rows = np.arange(len(fit['embeddings']) + len(flat)) >= len(fit['embeddings'])
        flat = np.concatenate([fit['embeddings'], flat])
        targets = {name: np.concatenate([fit[name], target]) for name, target in targets.items()}
        figures['positions'] = {'fitted_on': fit['name'], 'fit_episodes': fit['episodes'], 'test_episodes': len(order)}
    for name, target in targets.items():
        figures['positions'][name] = fit_positions(flat, target, ~test_rows, test_rows)
    return figures


def verdicts(figures: dict, history: int) -> list[dict]:
    """What counts as passed, for each of the four checks. The one place where that is decided."""
    one = figures['one_step'][str(history)]
    roll = figures['rollout'][str(PLAN_HORIZON)]
    rank = figures['rank']
    positions = {name: figures['positions'][name] for name in ('hand', 'red cube', 'green cube')}
    return [
        {'check': 'one step',
         'passed': one['model'] < one['no_change'],
         'rule': f'with {history} context pictures the prediction is closer to the next embedding than the last '
                 'context picture is',
         'measured': f'model {one["model"]:.4f}, no change {one["no_change"]:.4f} (mean squared difference)'},
        {'check': 'rollout',
         'passed': roll['share_lower_end'] > 0.5,
         'rule': f'after {PLAN_HORIZON} model steps the prediction with the true actions is closer to the truth than '
                 'the one with another clip\'s actions in more than half of the clips (lower end of the 95 % range)',
         'measured': f'{roll["clips_where_true_is_closer"]} of {figures["clips"]} clips, lower end '
                     f'{roll["share_lower_end"]:.3f}; error {roll["true_actions"]:.4f} against {roll["other_actions"]:.4f}'},
        {'check': 'rank',
         'passed': rank['median_rank'] <= ELITE,
         'rule': f'in at least half of the cases the true action sequence is among the best {ELITE} of {SAMPLES}',
         'measured': f'{rank["cases_in_the_elite"]} of {rank["cases"]} cases ({rank["share"]:.1%}; by chance '
                     f'{rank["share_by_chance"]:.0%}), median rank {rank["median_rank"]:.0f}'},
        {'check': 'positions',
         'passed': all(p['explained'] > 0.5 for p in positions.values()),
         'rule': 'a straight-line fit on the embedding explains more than half of the spread of the position of the '
                 'hand, of the red cube and of the green cube, on episodes the fit has not seen',
         'measured': f'fitted on {figures["positions"]["fit_episodes"]} episodes of {figures["positions"]["fitted_on"]}, '
                     f'measured on {figures["positions"]["test_episodes"]} held-out episodes: '
                     + '; '.join(f'{name}: {p["explained"]:.2f} explained, {p["mean_error_cm"]:.1f} cm mean error '
                                 f'(mean position: {p["mean_error_of_the_mean_position_cm"]:.1f} cm)'
                                 for name, p in positions.items())},
    ]


def run(run_name: str, epoch: int, heldout: str, out_dir, starts_per_episode: int = STARTS_PER_EPISODE,
        device: str = 'cuda', report=print, fit_on: str | None = None,
        fit_starts_per_episode: int = FIT_STARTS_PER_EPISODE) -> dict:
    """Run the four checks for the weights of one epoch of one run; writes model_checks.json into `out_dir`.

    `fit_on`: a dataset (the training file) on whose episodes the positions fit is made.
    """
    from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator

    t0 = time.perf_counter()
    found = trained.find_run(run_name, epoch)
    stage(f'model checks of {found.weights}: fitting the action scaling on {found.train_dataset}')
    action_transform, _ = trained.action_normalizer(found.train_dataset)
    dataset = load_clips(heldout, found, action_transform)
    chosen = chosen_clips(dataset.clip_indices, starts_per_episode)
    if len(chosen) % BATCH == 1:
        chosen = chosen[:-1]  # a batch of one clip has no other clip to take actions from
    if len(chosen) < 2:
        raise ValueError(f'{heldout} gives {len(chosen)} clips of {found.history + HORIZONS} model steps; at least 2 are needed')
    stage(f'loading the model; {len(chosen)} clips of {found.history + HORIZONS} model steps from '
          f'{len({episode for _, episode in chosen})} held-out episodes')
    model = trained.load_model(found, device)
    cost = ShootingCostEvaluator(model, GoalMSE())
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [index for index, _ in chosen]),
                                         batch_size=BATCH, shuffle=False, num_workers=0)
    generator = torch.Generator().manual_seed(0)
    progress = Progress(len(loader), 'batch of clips')
    parts, proprio, cube_pos = [], [], []
    for batch in loader:
        parts.append(measure_batch(model, cost, batch, found.history, generator))
        proprio.append(batch['proprio'].numpy())
        cube_pos.append(batch['cube_pos'].numpy())
        progress.done(f'{len(batch["pixels"])} clips')
    episodes = np.array([episode for _, episode in chosen])
    fit = None
    if fit_on is not None:
        stage(f'the positions fit: loading {fit_on}')
        fit = position_fit_set(model, fit_on, found, action_transform, fit_starts_per_episode)
    figures = figures_from(parts, episodes, np.concatenate(proprio), np.concatenate(cube_pos), found.history, fit)
    checks = verdicts(figures, found.history)
    result = {
        'run': found.name, 'epoch': found.epoch, 'weights': found.weights, 'train_dataset': found.train_dataset,
        'heldout': str(heldout), 'frameskip': found.frameskip, 'context_pictures': found.history,
        'passed': all(check['passed'] for check in checks), 'checks': checks, 'figures': figures,
        'seconds': round(time.perf_counter() - t0, 1), 'checked_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    out_dir = Path(out_dir)
    (out_dir / 'model_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    for check in checks:
        report(f'[model checks] {check["check"]}: {"PASSED" if check["passed"] else "NOT PASSED"}. '
               f'Rule: {check["rule"]}. Measured: {check["measured"]}')
    one = figures['one_step']
    report('[model checks] one step, model error over no-change error with 1, 2, ... context pictures: '
           + ', '.join(f'{one[key]["model_over_no_change"]:.2f}' for key in sorted(one)))
    roll = figures['rollout']
    report('[model checks] rollout, model steps 1 to 10, error with true actions / other actions / no change:')
    for step in sorted(roll, key=int):
        report(f'[model checks]   {int(step):2d}: {roll[step]["true_actions"]:.4f} / {roll[step]["other_actions"]:.4f} / '
               f'{roll[step]["no_change"]:.4f}; true closer in {roll[step]["share"]:.1%} of the clips')
    report(f'[model checks] {found.weights}: {"ALL FOUR PASSED" if result["passed"] else "NOT ALL PASSED"} '
           f'in {result["seconds"]} s; report {out_dir / "model_checks.json"}')
    return result


def main(argv=None) -> int:
    from franka_lewm import collect

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, help='run name: the folder under STABLEWM_HOME/checkpoints')
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--heldout', required=True, help='name of the held-out dataset')
    parser.add_argument('--starts-per-episode', type=int, default=STARTS_PER_EPISODE)
    parser.add_argument('--fit-on', help='name of the dataset (the training file) on whose episodes the positions '
                                         'fit is made; without it: two thirds of the held-out episodes')
    parser.add_argument('--fit-starts-per-episode', type=int, default=FIT_STARTS_PER_EPISODE)
    args = parser.parse_args(argv)
    heldout = collect.dataset_path(args.heldout)
    fit_on = collect.dataset_path(args.fit_on) if args.fit_on else None
    if fit_on is not None and not fit_on.exists():
        print(f'SETUP FAILURE: {fit_on} does not exist', flush=True)
        return 3
    if fit_on is not None and fit_on.stem == heldout.stem:
        print(f'SETUP FAILURE: {fit_on.name} is the held-out file; the positions fit needs other episodes than '
              'the ones it is measured on', flush=True)
        return 3
    try:
        found = trained.find_run(args.run, args.epoch)
    except FileNotFoundError as error:
        print(f'SETUP FAILURE: {error}', flush=True)
        return 3
    if not heldout.exists():
        print(f'SETUP FAILURE: {heldout} does not exist', flush=True)
        return 3
    if Path(found.train_dataset).stem == heldout.stem:
        print(f'SETUP FAILURE: {heldout.name} is the file the run was trained on; the checks need held-out episodes', flush=True)
        return 3
    result = run(args.run, args.epoch, str(heldout), Path.cwd(), args.starts_per_episode,
                 fit_on=str(fit_on) if fit_on else None, fit_starts_per_episode=args.fit_starts_per_episode)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
