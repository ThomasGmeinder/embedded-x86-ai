"""Where does the part of a cube's position that the positions check finds come from?

The positions check (franka_lewm/model_checks.py) reads about half of the spread of
a cube's position from the embedding. A cube moves with the hand while it is carried,
and the embedding holds the hand's position well. This probe asks two things with the
check's own fit (`fit_positions`) and the check's own embeddings (`position_fit_set`):

  hand alone   How much of a cube's position does a straight-line fit on the hand's
               position (3 numbers) explain, on the same pictures?
  lying cube   In the first two pictures of an episode the cubes lie where the episode
               put them and the hand has not reached them. Can the embedding tell where
               they lie? Fitted (a) on all pictures of the training episodes, (b) on the
               first two pictures of the training episodes only.

usage (in the container): python3 -u probe_cube_source.py RUN EPOCH TRAIN HELDOUT
"""

import json
import sys
from pathlib import Path

import numpy as np

from franka_lewm import collect, model_checks, trained
from franka_lewm.progress import stage

CUBES = ('red cube', 'green cube')
START_PICTURES = (0, 1)  # of the first clip of an episode: environment steps 0 and `frameskip`


def start_rows(part: dict, pictures_per_clip: int) -> np.ndarray:
    """Rows of the first pictures of every episode: `chosen_clips` lists the first clip of every episode first."""
    rows = np.zeros(len(part['embeddings']), dtype=bool)
    for clip in range(part['episodes']):
        for picture in START_PICTURES:
            rows[clip * pictures_per_clip + picture] = True
    return rows


def fit(features_fit, features_test, target_fit, target_test) -> dict:
    """`fit_positions` on rows of two sets: fitted on the first, measured on the second."""
    fit_rows = np.arange(len(features_fit) + len(features_test)) < len(features_fit)
    return model_checks.fit_positions(np.concatenate([features_fit, features_test]),
                                      np.concatenate([target_fit, target_test]), fit_rows, ~fit_rows)


def main() -> int:
    run_name, epoch, train_name, heldout_name = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    found = trained.find_run(run_name, epoch)
    action_transform, _ = trained.action_normalizer(found.train_dataset)
    stage(f'loading {found.weights}')
    model = trained.load_model(found, 'cuda')
    pictures_per_clip = found.history + model_checks.HORIZONS
    stage('embedding the training pictures')
    train = model_checks.position_fit_set(model, str(collect.dataset_path(train_name)), found, action_transform,
                                          model_checks.FIT_STARTS_PER_EPISODE)
    stage('embedding the held-out pictures')
    held = model_checks.position_fit_set(model, str(collect.dataset_path(heldout_name)), found, action_transform,
                                         model_checks.STARTS_PER_EPISODE)
    train_start, held_start = start_rows(train, pictures_per_clip), start_rows(held, pictures_per_clip)

    result = {'run': run_name, 'epoch': epoch, 'train_episodes': train['episodes'], 'heldout_episodes': held['episodes']}
    for cube in CUBES:
        start_spread = held[cube][held_start] - train[cube][train_start].mean(axis=0)
        result[cube] = {
            'all pictures, from the embedding': fit(train['embeddings'], held['embeddings'], train[cube], held[cube]),
            'all pictures, from the hand position alone': fit(train['hand'], held['hand'], train[cube], held[cube]),
            'start pictures, fit on all training pictures': fit(
                train['embeddings'], held['embeddings'][held_start], train[cube], held[cube][held_start]),
            'start pictures, fit on the training start pictures': fit(
                train['embeddings'][train_start], held['embeddings'][held_start],
                train[cube][train_start], held[cube][held_start]),
            'start pictures, mean error of the mean start position_cm': float(
                100.0 * np.linalg.norm(start_spread, axis=1).mean()),
        }
    Path('probe_cube_source.json').write_text(json.dumps(result, indent=2) + '\n')
    for cube in CUBES:
        for name, figures in result[cube].items():
            if isinstance(figures, dict):
                print(f'[probe] {cube}; {name}: {figures["explained"]:.2f} explained, {figures["mean_error_cm"]:.1f} cm '
                      f'mean error (mean position: {figures["mean_error_of_the_mean_position_cm"]:.1f} cm); '
                      f'{figures["fit_pictures"]} pictures fitted, {figures["test_pictures"]} measured', flush=True)
            else:
                print(f'[probe] {cube}; {name}: {figures:.1f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
