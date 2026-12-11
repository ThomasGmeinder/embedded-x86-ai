"""The Franka cube scene as a gymnasium environment for stable-worldmodel.

The scene is the one of the workshop franka-capx-gap: robosuite's `Stack` task with the
Panda arm, a red cube with 4 cm edges and a green cube with 5 cm edges on a table, 20
control steps per second, and the cubes placed at random within x +-0.18 m, y +-0.12 m
of the table's centre (CaP-X: capx/envs/simulators/robosuite_cubes.py:103-114).

What differs from CaP-X is the controller. CaP-X drives absolute joint angles; here the
arm is driven by robosuite's default hand-step controller (OSC_POSE in "delta" mode,
robosuite/controllers/config/robots/default_panda.json): each action moves the hand's
target by at most 5 cm per axis, relative to where the hand is. A planner that samples
small steps around zero needs such a controller.

Action (4 numbers, each -1 to 1): dx, dy, dz of the hand, and the gripper (-1 open,
+1 closed). The hand's rotation gets no command.

What an episode step gives:
  observation  {'proprio': hand x, y, z and the gripper's opening in metres}
  info         'state'      MuJoCo's full integration state (restores the scene exactly)
               'cube_pos'   red cube x, y, z, green cube x, y, z
               'success'    is the task's condition true right now
               'stacked'    robosuite's own success check of the Stack task
               'goal_distance'  metres to the task's goal (not a number when there is none)
  render()     the 224x224 picture of the camera `agentview`

Tasks (what ends an episode as a success; the condition has to hold for `hold_steps`
control steps in a row, so that passing by does not count):
  free    nothing; used for recording
  reach   the hand is within 2 cm of the goal's hand position
  cubes   both cubes are within 2 cm of their goal positions
  stack   robosuite's check: red on green, lifted off the table, not held by the gripper
The goal of `reach` and `cubes` comes with reset(options=...).
"""

from __future__ import annotations

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
# Without this switch of the Radeon's driver (radeonsi, Mesa 25.2.8), the first 18 to 32 pictures a process
# renders can differ from all its later pictures of the same state: one pixel, 3 colour steps, in 1 of
# 210,000 recorded states (measured 2026-12-05: runs/probe-picture3-20261205-160757/job.log). With it the
# first picture equals the later ones (runs/probe-picture4-20261205-160939/job.log, 2 of 2 processes); the
# first picture then takes about 150 ms longer, once per process. tests/test_env.py checks both.
os.environ.setdefault('radeonsi_sync_compile', 'true')

import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CONTROL_HZ = 20
PLACEMENT_X_M = (-0.18, 0.18)
PLACEMENT_Y_M = (-0.12, 0.12)
CAMERA = 'agentview'
IMAGE_SIZE = 224
ACTION_DIM = 4
TASKS = ('free', 'reach', 'cubes', 'stack')
REACH_TOLERANCE_M = 0.02
CUBE_TOLERANCE_M = 0.02
HOLD_STEPS = 10
SETTLE_STEPS = 10  # the cubes are dropped from 1 cm; they lie still after half a second
GRIPPER_OPEN, GRIPPER_CLOSED = -1.0, 1.0
_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

_numba_is_warm = False


def _make_robosuite(render: bool):
    import robosuite as suite
    from robosuite.controllers.composite.composite_controller_factory import load_composite_controller_config
    from robosuite.utils.placement_samplers import UniformRandomSampler

    env = suite.make(
        'Stack', robots='Panda', controller_configs=load_composite_controller_config(robot='Panda'),
        has_renderer=False, has_offscreen_renderer=render, use_camera_obs=False,
        control_freq=CONTROL_HZ, horizon=10**9, ignore_done=True, reward_shaping=True,
        # No random offset on the arm's starting joint angles: robosuite's controller keeps the starting
        # angles as its rest posture (robot.py:256-271), which would be state outside MuJoCo that a stored
        # state could not bring back. Variety of the hand's start comes from the recorded behaviours.
        initialization_noise=None,
        # Keep the same MuJoCo model over resets (cube sizes are fixed, so nothing would change).
        hard_reset=False,
    )
    env.placement_initializer = UniformRandomSampler(
        name='ObjectSampler', mujoco_objects=[env.cubeA, env.cubeB],
        x_range=list(PLACEMENT_X_M), y_range=list(PLACEMENT_Y_M), rotation=None,
        ensure_object_boundary_in_range=False, ensure_valid_placement=True,
        reference_pos=env.table_offset, z_offset=0.01, rng=env.rng,
    )
    return env


def project_to_picture(points, camera_matrix) -> np.ndarray:
    """Where points of the scene appear in the picture.

    `points` is (N, 3) in metres, `camera_matrix` comes from `FrankaStackEnv.camera_matrix`.
    Returns (N, 3): column and row in the picture as `render` gives it, and the distance
    from the camera along its line of sight. A point is in the picture when column and row
    are from 0 to IMAGE_SIZE and the distance is positive.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    projected = np.concatenate([points, np.ones((len(points), 1))], axis=1) @ np.asarray(camera_matrix).T
    return np.column_stack([projected[:, 0] / projected[:, 2], projected[:, 1] / projected[:, 2], projected[:, 2]])


def warm_up_numba() -> None:
    """One simulator step in a scene without a renderer, once per process.

    robosuite compiles parts of its controller with numba during its first step. When that
    happens while a renderer exists, camera pictures of that process come out wrong (found
    2026-12-05 with probe_render4.py; tests/test_env.py checks the pictures of this class).
    """
    global _numba_is_warm
    if _numba_is_warm:
        return
    env = _make_robosuite(render=False)
    env.reset()
    env.step(np.zeros(env.action_dim))
    env.close()
    _numba_is_warm = True


class FrankaStackEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': CONTROL_HZ}

    def __init__(self, render_mode: str = 'rgb_array', task: str = 'free', hold_steps: int = HOLD_STEPS):
        if task not in TASKS:
            raise ValueError(f'task must be one of {TASKS}, got {task!r}')
        if render_mode != 'rgb_array':
            raise ValueError("render_mode must be 'rgb_array'")
        self.render_mode = render_mode
        self.task = task
        self.hold_steps = hold_steps
        warm_up_numba()
        self._env = _make_robosuite(render=True)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {'proprio': gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)}
        )
        self._picture = None
        self._goal_hand = None
        self._goal_cubes = None
        self._held = 0
        self.metrics: dict = {}

    # ---- what the simulator holds -------------------------------------------------

    @property
    def robosuite_env(self):
        return self._env

    @property
    def cube_half_sizes_m(self) -> tuple[float, float]:
        """Half the edge of the red and of the green cube."""
        return float(self._env.cube_A_length), float(self._env.cube_B_length)

    def _model_data(self):
        return self._env.sim.model._model, self._env.sim.data._data

    def get_state(self) -> np.ndarray:
        """Everything the next step depends on, as one row of numbers.

        MuJoCo's full integration state (time, positions, velocities, controls, solver warm
        start), followed by one number that robosuite keeps outside MuJoCo: the gripper's
        running command, which moves by 0.2 per control step towards the commanded side
        (robosuite/models/grippers/panda_gripper.py:54-57).
        """
        model, data = self._model_data()
        size = mujoco.mj_stateSize(model, _STATE_SPEC)
        state = np.empty(size + 1, dtype=np.float64)
        mujoco.mj_getState(model, data, state[:size], _STATE_SPEC)
        state[size] = self._gripper().current_action[-1]
        return state

    def set_state(self, state: np.ndarray) -> None:
        """Put the scene into a state returned by `get_state` (of this or of another episode)."""
        model, data = self._model_data()
        size = mujoco.mj_stateSize(model, _STATE_SPEC)
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (size + 1,):
            raise ValueError(f'a state of this scene has {size + 1} numbers, got shape {state.shape}')
        mujoco.mj_setState(model, data, np.ascontiguousarray(state[:size]), _STATE_SPEC)
        self._gripper().current_action = np.array([-state[size], state[size]])
        # robosuite makes new controllers at every reset; each reads the arm's pose once when it is made and
        # then takes its reading as current for the first control step (controllers/parts/controller.py:126-130
        # and :211-232). After a state is put in, that reading is of another pose, so it is marked as old.
        for controller in self._env.robots[0].part_controllers.values():
            controller.new_update = True
        self._refresh()

    def _gripper(self):
        return self._env.robots[0].gripper['right']

    def _refresh(self) -> None:
        """Bring positions of bodies and sites up to date with the joint positions.

        robosuite steps with MuJoCo's two half steps and leaves body positions one physics
        step behind. mj_forward brings them up to date; it also replaces the solver's warm
        start, which is part of the state, so the warm start is put back afterwards.
        """
        model, data = self._model_data()
        warm_start = data.qacc_warmstart.copy()
        mujoco.mj_forward(model, data)
        data.qacc_warmstart[:] = warm_start
        self._picture = None

    def hand_pos(self) -> np.ndarray:
        robot = self._env.robots[0]
        return np.array(self._env.sim.data.site_xpos[robot.eef_site_id['right']], dtype=np.float64)

    def gripper_opening_m(self) -> float:
        robot = self._env.robots[0]
        q = self._env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes['right']]
        return float(q[0] - q[1])

    def finger_pad_pos(self) -> np.ndarray:
        """The centres of the two finger pads, (2, 3). The fingers open and close along the line between them."""
        sim, geoms = self._env.sim, self._gripper().important_geoms
        names = [geoms[side][0] for side in ('left_fingerpad', 'right_fingerpad')]
        return np.array([sim.data.geom_xpos[sim.model.geom_name2id(name)] for name in names], dtype=np.float64)

    def cube_pos(self) -> np.ndarray:
        """Red cube x, y, z, then green cube x, y, z."""
        sim = self._env.sim
        return np.concatenate([sim.data.body_xpos[self._env.cubeA_body_id], sim.data.body_xpos[self._env.cubeB_body_id]]).astype(np.float64)

    def set_cube_pos(self, cube: int, position) -> None:
        """Put one cube (0 red, 1 green) at a position, upright and at rest. Used for rare starting scenes."""
        obj = (self._env.cubeA, self._env.cubeB)[cube]
        sim = self._env.sim
        qpos = np.array(sim.data.get_joint_qpos(obj.joints[0]))
        qpos[:3] = position
        qpos[3:] = [1.0, 0.0, 0.0, 0.0]
        sim.data.set_joint_qpos(obj.joints[0], qpos)
        sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
        self._refresh()

    def table_height_m(self) -> float:
        return float(self._env.table_offset[2])

    def camera_matrix(self) -> np.ndarray:
        """The 4x4 matrix that takes a point of the scene to the picture (see `project_to_picture`).

        The camera does not move, so one matrix holds for every picture of this scene.
        """
        from robosuite.utils import camera_utils

        return np.asarray(camera_utils.get_camera_transform_matrix(self._env.sim, CAMERA, IMAGE_SIZE, IMAGE_SIZE))

    # ---- the task ------------------------------------------------------------------

    def goal_distance(self) -> float:
        """Metres to the task's goal; not a number when the task has none."""
        if self.task == 'reach' and self._goal_hand is not None:
            return float(np.linalg.norm(self.hand_pos() - self._goal_hand))
        if self.task == 'cubes' and self._goal_cubes is not None:
            difference = (self.cube_pos() - self._goal_cubes).reshape(2, 3)
            return float(np.linalg.norm(difference, axis=1).max())
        if self.task == 'stack':
            cubes = self.cube_pos()
            on_green = cubes[3:] + [0.0, 0.0, sum(self.cube_half_sizes_m)]
            return float(np.linalg.norm(cubes[:3] - on_green))
        return float('nan')

    def _success_now(self) -> bool:
        if self.task == 'stack':
            return bool(self._env._check_success())
        if self.task == 'reach':
            return self.goal_distance() < REACH_TOLERANCE_M
        if self.task == 'cubes':
            return self.goal_distance() < CUBE_TOLERANCE_M
        return False

    def _observe(self):
        hand = self.hand_pos()
        observation = {'proprio': np.array([*hand, self.gripper_opening_m()], dtype=np.float32)}
        success = self._success_now()
        info = {
            'state': self.get_state(),
            'cube_pos': self.cube_pos().astype(np.float32),
            'success': success,
            'stacked': bool(self._env._check_success()),
            'goal_distance': np.float32(self.goal_distance()),
        }
        return observation, info, success

    def reset_options_from_dataset(self, init_row: dict, goal_row: dict) -> dict:
        """stable-worldmodel's hook for evaluation from a dataset: one row to start from, one row as the goal."""
        return {
            'state': np.asarray(init_row['state']),
            'goal_proprio': np.asarray(goal_row['goal_proprio']),
            'goal_cube_pos': np.asarray(goal_row['goal_cube_pos']),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if seed is not None:
            rng = np.random.default_rng(seed)
            self._env.rng = rng
            self._env.placement_initializer.rng = rng
        self._env.reset()
        if 'state' in options:
            self.set_state(options['state'])
        else:
            rest = np.zeros(self._env.action_dim)
            rest[-1] = GRIPPER_OPEN
            for _ in range(SETTLE_STEPS):
                self._env.step(rest)
            self._refresh()
        self._goal_hand = np.asarray(options['goal_proprio'], dtype=np.float64)[:3] if 'goal_proprio' in options else None
        self._goal_cubes = np.asarray(options['goal_cube_pos'], dtype=np.float64) if 'goal_cube_pos' in options else None
        if self.task in ('reach', 'cubes') and (self._goal_hand is None or self._goal_cubes is None):
            raise ValueError(f"task {self.task!r} needs reset(options={{'goal_proprio': ..., 'goal_cube_pos': ...}})")
        self._held = 0
        observation, info, success = self._observe()
        distance = float(info['goal_distance'])
        self.metrics = {
            'steps': 0, 'ended_as_success': False, 'condition_was_true_at_some_step': bool(success),
            'start_distance_m': distance, 'smallest_distance_m': distance, 'last_distance_m': distance,
        }
        return observation, info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        full = np.zeros(self._env.action_dim)
        full[:3] = action[:3]
        full[-1] = action[3]
        self._env.step(full)
        self._refresh()
        observation, info, success = self._observe()
        self._held = self._held + 1 if success else 0
        terminated = self.task != 'free' and self._held >= self.hold_steps
        distance = float(info['goal_distance'])
        self.metrics['steps'] += 1
        self.metrics['ended_as_success'] = bool(terminated)
        self.metrics['condition_was_true_at_some_step'] |= bool(success)
        self.metrics['last_distance_m'] = distance
        if distance == distance:  # not a number compares unequal to itself
            self.metrics['smallest_distance_m'] = min(self.metrics['smallest_distance_m'], distance)
        return observation, float(success), bool(terminated), False, info

    def render(self) -> np.ndarray:
        if self._picture is None:
            picture = self._env.sim.render(width=IMAGE_SIZE, height=IMAGE_SIZE, camera_name=CAMERA)
            self._picture = np.ascontiguousarray(picture[::-1])
        return self._picture

    def close(self) -> None:
        self._env.close()
