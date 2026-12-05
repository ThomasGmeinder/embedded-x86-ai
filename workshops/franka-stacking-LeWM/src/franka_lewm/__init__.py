"""Franka cube stacking with LeWorldModel (LeWM): environment, scripted expert, dataset, checks, evaluation."""

import gymnasium as _gym

ENV_ID = 'swm/FrankaStack-v0'

# Importing the package makes the environment known to gymnasium, and so to stable-worldmodel's World.
if ENV_ID not in _gym.registry:
    _gym.register(id=ENV_ID, entry_point='franka_lewm.env:FrankaStackEnv')
