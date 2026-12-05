"""Scripted behaviours for the Franka cube scene, written on the simulator's state.

They produce the training data. A planner compares hundreds of mostly wrong action
sequences, so the world model has to have seen what wrong actions do: besides clean
stacking there are near misses, pushes, drops and aimless motion.

A behaviour is a Python generator. It yields one `Command` per control step (the
4-number action, and which task and phase it belongs to) and reads the scene again
every time it is resumed, so every step is re-targeted on where the hand and the cubes
are now. Phases end on a distance or on a step cap; a behaviour never waits on time.

Behaviours (one per episode, handed out by `assign_behaviours` with the shares in BEHAVIOUR_SHARES):
  play           stack, unstack to a free spot, move either cube, with action noise
  near miss      edge grasps (aim 1 to 4 cm off), half-on releases, drops from a height, pushes
                 (drawn with the weights in NEAR_MISS_WEIGHTS)
  wander         smooth random hand motion with gripper toggles, half of it close to a cube
  start stacked  the episode starts with red already on green
  start in hand  the episode starts with a cube already in the closed gripper
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np

from franka_lewm.env import GRIPPER_CLOSED, GRIPPER_OPEN, PLACEMENT_X_M, PLACEMENT_Y_M

RED, GREEN = 0, 1
GAIN = 10.0  # action per metre of distance; an action of 1 moves the hand's target by 5 cm
ABOVE_M = 0.08  # height above a grasp or release point from which the hand comes down
LIFT_M = 0.12
RETREAT_M = 0.10
GRIP_STEPS = 12  # the gripper's command needs 5 steps from one end to the other, the fingers a few more
RELEASE_GAP_M = 0.004
GRIPPER_OPEN_ABOVE_M = 0.06  # the fingers count as open when they are further apart than this (fully open: 0.077 m)
MAX_NOISE = 0.3  # largest per-episode standard deviation of the noise on dx, dy, dz
OFF_AIM_M = (0.01, 0.04)
WORKSPACE_HALF_M = (0.25, 0.20)  # the wander box around the table's centre
WORKSPACE_HEIGHT_M = (0.01, 0.30)  # above the table
# From one finger pad to the other with the gripper open: 0.084 m in the rest pose, 0.086 to 0.087 m at the start
# of ten open pushes (runs/probe-push-20261205-152536/job.log). Used only to choose the pad that pushes; the
# hand is steered on the pads' positions read from the scene.
OPEN_PAD_DISTANCE_M = 0.086

PHASES = ('above', 'down', 'close', 'lift', 'carry', 'lower', 'open', 'retreat', 'push start', 'push', 'wander')
TASKS = ('stack', 'unstack', 'move red', 'move green', 'edge grasp', 'half-on release', 'drop', 'push', 'wander')
BEHAVIOURS = ('play', 'near miss', 'wander', 'start stacked', 'start in hand')
# The shares with which the plan started were 50 % play, 20 % near miss, 20 % wander, 5 % and 5 % rare starts,
# and the four kinds of near miss were drawn with equal weight. The coverage report of 20 episodes recorded that
# way (runs/check-franka_smoke-20261205-151721/report.json) showed 60.5 % of the steps in clean pick and place
# (stack, unstack, move), drops in 3 of the 20 episodes, and 1 step of 6,000 in a deliberate push. A planner's
# random action sequences mostly end in such contacts, so weight was moved to them.
BEHAVIOUR_SHARES = {'play': 0.45, 'near miss': 0.25, 'wander': 0.2, 'start stacked': 0.05, 'start in hand': 0.05}
NEAR_MISS_WEIGHTS = {'edge grasp': 0.2, 'half-on release': 0.2, 'drop': 0.2, 'push': 0.4}

Command = namedtuple('Command', 'action task phase')  # action: 4 float32; task, phase: indexes into TASKS, PHASES


def red_on_green(red, green, half_sizes_m):
    """Is the red cube's centre where it is when the cube sits on the green one?

    Works on one position each or on rows of positions (..., 3); `half_sizes_m` is
    (red, green). This is geometry only: it also holds while the gripper still holds the
    red cube. robosuite's own check of the task (the dataset's column `stacked`)
    asks in addition that the gripper has let go.
    """
    red, green = np.asarray(red, dtype=np.float64), np.asarray(green, dtype=np.float64)
    level = np.abs(red[..., 2] - green[..., 2] - half_sizes_m[0] - half_sizes_m[1]) < 0.01
    return level & (np.linalg.norm(red[..., :2] - green[..., :2], axis=-1) < half_sizes_m[1])


def _distance_to_path(point, start, end) -> float:
    """Distance in the table's plane from a point to the straight path from `start` to `end` (each x, y)."""
    point, start, end = (np.asarray(v, dtype=np.float64)[:2] for v in (point, start, end))
    path = end - start
    along = np.clip(np.dot(point - start, path) / max(float(np.dot(path, path)), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(start + along * path - point))


class Script:
    """The scripted hand: primitives, tasks and behaviours as generators of commands."""

    def __init__(self, env, rng: np.random.Generator, noise: float = 0.0):
        self.env = env
        self.rng = rng
        self.noise = float(noise)
        self.task = 'wander'

    # ---- the scene, read fresh at every use --------------------------------------

    def hand(self) -> np.ndarray:
        return self.env.hand_pos()

    def cube(self, cube: int) -> np.ndarray:
        return self.env.cube_pos()[3 * cube:3 * cube + 3]

    def half(self, cube: int) -> float:
        return self.env.cube_half_sizes_m[cube]

    def table(self) -> float:
        return self.env.table_height_m()

    def centre(self) -> np.ndarray:
        return np.asarray(self.env.robosuite_env.table_offset, dtype=np.float64)[:2]

    def on_table(self, cube: int) -> bool:
        """False once a cube has been pushed off the table's edge."""
        return self.cube(cube)[2] > self.table() - 0.02

    def red_is_on_green(self) -> bool:
        return bool(red_on_green(self.cube(RED), self.cube(GREEN), self.env.cube_half_sizes_m))

    def gripper_is_open(self) -> bool:
        return self.env.gripper_opening_m() > GRIPPER_OPEN_ABOVE_M

    def on_green(self) -> np.ndarray:
        """Where the hand releases the red cube so that it sits on the green one."""
        return self.cube(GREEN) + [0.0, 0.0, self.half(GREEN) + self.half(RED) + RELEASE_GAP_M]

    def free_spot(self, cube: int) -> np.ndarray:
        """A release point on the table for a cube, clear of the other cube."""
        other = self.cube(1 - cube)[:2]
        spot = None
        for _ in range(100):
            spot = self.centre() + [self.rng.uniform(*PLACEMENT_X_M), self.rng.uniform(*PLACEMENT_Y_M)]
            if np.linalg.norm(spot - other) > 0.09:
                break
        return np.array([spot[0], spot[1], self.table() + self.half(cube) + RELEASE_GAP_M])

    def off_aim(self) -> np.ndarray:
        """A horizontal offset of 1 to 4 cm in a random direction."""
        angle = self.rng.uniform(0.0, 2.0 * np.pi)
        return self.rng.uniform(*OFF_AIM_M) * np.array([np.cos(angle), np.sin(angle), 0.0])

    def waypoint(self) -> np.ndarray:
        """A point to wander to: half of the time close to a cube, else anywhere above the table."""
        cubes = [c for c in (RED, GREEN) if self.on_table(c)]
        if cubes and self.rng.random() < 0.5:
            point = self.cube(self.rng.choice(cubes)) + [
                self.rng.uniform(-0.06, 0.06), self.rng.uniform(-0.06, 0.06), self.rng.uniform(0.0, 0.10)]
        else:
            xy = self.centre() + self.rng.uniform(-1.0, 1.0, 2) * WORKSPACE_HALF_M
            point = np.array([xy[0], xy[1], self.table() + self.rng.uniform(*WORKSPACE_HEIGHT_M)])
        point[2] = max(point[2], self.table() + 0.008)
        return point

    # ---- primitives ----------------------------------------------------------------

    def command(self, motion, grip: float, phase: str) -> Command:
        motion = np.asarray(motion, dtype=np.float64)
        if self.noise > 0.0:
            motion = motion + self.rng.normal(0.0, self.noise, 3)
        action = np.clip([motion[0], motion[1], motion[2], grip], -1.0, 1.0).astype(np.float32)
        return Command(action, TASKS.index(self.task), PHASES.index(phase))

    def move(self, target, grip: float, tolerance_m: float, cap: int, phase: str):
        """Towards `target()` until the hand is within the tolerance, for at most `cap` steps."""
        for _ in range(cap):
            delta = np.asarray(target(), dtype=np.float64) - self.hand()
            if np.linalg.norm(delta) < tolerance_m:
                return
            yield self.command(np.clip(delta * GAIN, -1.0, 1.0), grip, phase)

    def hold(self, grip: float, steps: int, phase: str):
        for _ in range(steps):
            yield self.command(np.zeros(3), grip, phase)

    def pick(self, cube: int, offset=(0.0, 0.0, 0.0), retarget: bool = True):
        """Above the cube, down, close, lift. With `retarget` off the aim is fixed at the start."""
        offset = np.asarray(offset, dtype=np.float64)
        fixed = self.cube(cube) + offset

        def aim():
            return self.cube(cube) + offset if retarget else fixed

        yield from self.move(lambda: aim() + [0.0, 0.0, ABOVE_M], GRIPPER_OPEN, 0.012, 80, 'above')
        yield from self.move(aim, GRIPPER_OPEN, 0.006, 40, 'down')
        yield from self.hold(GRIPPER_CLOSED, GRIP_STEPS, 'close')
        top = self.hand() + [0.0, 0.0, LIFT_M]
        yield from self.move(lambda: top, GRIPPER_CLOSED, 0.015, 40, 'lift')

    def place(self, release_point, extra_height_m: float = 0.0):
        """Carry to above `release_point()`, lower, open, retreat. `extra_height_m` releases from higher up."""
        def point():
            return np.asarray(release_point(), dtype=np.float64) + [0.0, 0.0, extra_height_m]

        yield from self.move(lambda: point() + [0.0, 0.0, ABOVE_M], GRIPPER_CLOSED, 0.012, 100, 'carry')
        yield from self.move(point, GRIPPER_CLOSED, 0.006, 40, 'lower')
        yield from self.hold(GRIPPER_OPEN, GRIP_STEPS, 'open')
        top = self.hand() + [0.0, 0.0, RETREAT_M]
        yield from self.move(lambda: top, GRIPPER_OPEN, 0.015, 40, 'retreat')

    # ---- tasks ---------------------------------------------------------------------

    def stack(self):
        self.task = 'stack'
        yield from self.pick(RED)
        yield from self.place(self.on_green)

    def unstack(self):
        self.task = 'unstack'
        spot = self.free_spot(RED)
        yield from self.pick(RED)
        yield from self.place(lambda: spot)

    def move_cube(self, cube: int):
        self.task = ('move red', 'move green')[cube]
        spot = self.free_spot(cube)
        yield from self.pick(cube)
        yield from self.place(lambda: spot)

    def edge_grasp(self, cube: int):
        """Close the gripper 1 to 4 cm beside the cube's centre and up to 2 cm above it, then carry on as if it held."""
        self.task = 'edge grasp'
        offset = self.off_aim() + [0.0, 0.0, self.rng.uniform(0.0, 0.02)]
        to_green = cube == RED and self.rng.random() < 0.5
        spot = self.free_spot(cube)
        yield from self.pick(cube, offset=offset, retarget=False)
        yield from self.place(self.on_green if to_green else (lambda: spot))

    def half_on_release(self):
        """Release the red cube 1 to 4 cm beside the middle of the green one."""
        self.task = 'half-on release'
        offset = self.off_aim()
        yield from self.pick(RED)
        yield from self.place(lambda: self.on_green() + offset)

    def drop(self, cube: int):
        """Open the gripper 3 to 12 cm above where the cube would be set down."""
        self.task = 'drop'
        height = self.rng.uniform(0.03, 0.12)
        to_green = cube == RED and self.rng.random() < 0.5
        spot = self.free_spot(cube)
        yield from self.pick(cube)
        yield from self.place(self.on_green if to_green else (lambda: spot), extra_height_m=height)

    def pad_to_push_with(self, cube: int, start, end, along) -> float:
        """Which finger pad of the open gripper is steered along the path from `start` to `end`.

        +1 is the second pad of `env.finger_pad_pos()`, -1 the first. Taken is the pad that
        leaves more room: the other finger must not come down on the pushed cube, and
        neither finger's path may lead over the other cube. When both leave the same room
        (within 1 mm), the pad in front in the direction of the push is taken. The choice
        is made once per push: made anew at every step it jumps from side to side when the
        push runs across the line of the fingers.
        """
        pads = self.env.finger_pad_pos()
        line = (pads[1] - pads[0])[:2]
        line = line / max(float(np.linalg.norm(line)), 1e-9)
        start, end = np.asarray(start, dtype=np.float64)[:2], np.asarray(end, dtype=np.float64)[:2]
        other_cube = self.cube(1 - cube)[:2] if self.on_table(1 - cube) else None
        room = {}
        for side in (1.0, -1.0):
            to_other_pad = -side * OPEN_PAD_DISTANCE_M * line
            distances = [float(np.linalg.norm(start + to_other_pad - self.cube(cube)[:2]))]
            if other_cube is not None:
                distances.append(_distance_to_path(other_cube, start, end))
                distances.append(_distance_to_path(other_cube, start + to_other_pad, end + to_other_pad))
            room[side] = min(distances)
        if abs(room[1.0] - room[-1.0]) < 0.001:
            return 1.0 if float(np.dot(line, np.asarray(along)[:2])) >= 0.0 else -1.0
        return max(room, key=room.get)

    def push(self, cube: int, angle: float | None = None, grip: float | None = None):
        """Run the gripper, open or closed, through the place where the cube lies.

        The direction (`angle`, radians in the table's plane) and the gripper (`grip`) are
        drawn at random when they are not given.

        Closed, the fingers form one bar and the point between them is steered through the
        cube's place. Open, that would let the cube pass between the fingers (measured
        2026-12-05, runs/probe-push-20261205-152252/job.log: 6 of 10 open pushes moved the
        cube by less than 1 cm, all 10 closed ones by 4 cm or more), so the path is shifted
        sideways until one finger pad runs through the cube's place (`pad_to_push_with`).
        """
        self.task = 'push'
        angle = self.rng.uniform(0.0, 2.0 * np.pi) if angle is None else float(angle)
        along = np.array([np.cos(angle), np.sin(angle), 0.0])
        grip = float(self.rng.choice([GRIPPER_OPEN, GRIPPER_CLOSED])) if grip is None else float(grip)
        centre = self.cube(cube).copy()
        centre[2] = max(centre[2] + self.rng.uniform(-0.005, 0.01), self.table() + 0.008)
        start = centre - 0.07 * along
        end = centre + self.rng.uniform(0.02, 0.08) * along
        side = self.pad_to_push_with(cube, start, end, along) if grip == GRIPPER_OPEN else 0.0

        def to_pushing_pad() -> np.ndarray:
            """From the point between the fingers to the pad that pushes; read from the scene at every step."""
            pads = self.env.finger_pad_pos()
            half = (pads[1] - pads[0]) / 2.0
            half[2] = 0.0
            return side * half

        yield from self.move(lambda: start - to_pushing_pad() + [0.0, 0.0, ABOVE_M], grip, 0.015, 80, 'above')
        yield from self.move(lambda: start - to_pushing_pad(), grip, 0.008, 40, 'push start')
        yield from self.move(lambda: end - to_pushing_pad(), grip, 0.008, 60, 'push')
        top = self.hand() + [0.0, 0.0, RETREAT_M]
        yield from self.move(lambda: top, grip, 0.015, 40, 'retreat')

    def wander(self, steps: int, grip: float | None = None, toggles: bool = True):
        """Smooth random motion from waypoint to waypoint at changing speed; the gripper toggles about every 30 steps."""
        self.task = 'wander'
        if grip is None:
            grip = GRIPPER_OPEN if self.gripper_is_open() else GRIPPER_CLOSED
        left = steps
        while left > 0:
            point = self.waypoint()
            speed = self.rng.uniform(0.2, 1.0)
            for _ in range(min(left, int(self.rng.integers(10, 50)))):
                delta = point - self.hand()
                if np.linalg.norm(delta) < 0.02:
                    break
                if toggles and self.rng.random() < 1.0 / 30.0:
                    grip = -grip
                yield self.command(np.clip(delta * GAIN, -1.0, 1.0) * speed, grip, 'wander')
                left -= 1

    # ---- behaviours: generators without an end -------------------------------------

    def play(self):
        while True:
            red, green = self.on_table(RED), self.on_table(GREEN)
            if red and green and self.red_is_on_green():
                yield from self.unstack()
                continue
            choices, weights = [], []
            if red and green:
                choices.append(self.stack)
                weights.append(0.5)
            if red:
                choices.append(lambda: self.move_cube(RED))
                weights.append(0.25)
            if green:
                choices.append(lambda: self.move_cube(GREEN))
                weights.append(0.25)
            if not choices:
                yield from self.wander(50)
                continue
            weights = np.array(weights) / sum(weights)
            yield from choices[int(self.rng.choice(len(choices), p=weights))]()

    def near_miss(self):
        while True:
            cubes = [c for c in (RED, GREEN) if self.on_table(c)]
            if not cubes:
                yield from self.wander(50)
                continue
            stacked = len(cubes) == 2 and self.red_is_on_green()
            cube = RED if stacked else int(self.rng.choice(cubes))  # under a stack the green cube cannot be grasped
            variant = self.rng.choice(list(NEAR_MISS_WEIGHTS), p=list(NEAR_MISS_WEIGHTS.values()))
            if variant == 'edge grasp':
                yield from self.edge_grasp(cube)
            elif variant == 'half-on release' and len(cubes) == 2:
                if stacked:
                    yield from self.unstack()
                yield from self.half_on_release()
            elif variant == 'drop':
                yield from self.drop(cube)
            else:
                yield from self.push(cube)

    def wander_on(self):
        while True:
            yield from self.wander(300)


def assign_behaviours(episodes: int, rng: np.random.Generator, shares: dict | None = None) -> list[str]:
    """One behaviour per episode, so that the counts match the shares as closely as whole episodes allow.

    A free draw per episode can leave a small set without a behaviour (20 episodes drawn
    on 2026-12-05 held no near miss and no rare start). Here every behaviour gets the
    whole part of episodes x share, the episodes left over go to the largest remainders,
    and the order is shuffled.
    """
    shares = BEHAVIOUR_SHARES if shares is None else shares
    unknown = set(shares) - set(BEHAVIOURS)
    if unknown:
        raise ValueError(f'unknown behaviours {sorted(unknown)}; known: {BEHAVIOURS}')
    names = [name for name in BEHAVIOURS if shares.get(name, 0.0) > 0.0]
    weights = np.array([shares[name] for name in names], dtype=np.float64)
    if not names or np.any(weights < 0.0) or abs(weights.sum() - 1.0) > 1e-6:
        raise ValueError(f'the shares must be positive and add up to 1, got {shares}')
    exact = weights * episodes
    counts = np.floor(exact + 1e-9).astype(int)
    for index in np.argsort(-(exact - counts), kind='stable')[:episodes - int(counts.sum())]:
        counts[index] += 1
    assigned = [name for name, count in zip(names, counts) for _ in range(count)]
    return [assigned[k] for k in rng.permutation(episodes)]


def _run_unrecorded(env, commands) -> None:
    for command in commands:
        env.step(command.action)


def begin(env, rng: np.random.Generator, behaviour: str, noise: float):
    """Prepare the scene for a behaviour and return the generator of the commands to record.

    `env` has been reset. What happens here is not recorded: the hand goes to a random
    start point (for up to 25 steps), and the two rare starts are set up (red put on
    green; a cube picked up without noise).
    """
    if behaviour not in BEHAVIOURS:
        raise ValueError(f'unknown behaviour {behaviour!r}; known: {BEHAVIOURS}')
    quiet = Script(env, rng, noise=0.0)
    script = Script(env, rng, noise=noise)

    if behaviour == 'start in hand':
        cube = RED if rng.random() < 0.7 else GREEN
        _run_unrecorded(env, quiet.pick(cube))
        _run_unrecorded(env, quiet.wander(int(rng.integers(0, 30)), grip=GRIPPER_CLOSED, toggles=False))
        return _start_in_hand(script, cube)

    _run_unrecorded(env, quiet.wander(int(rng.integers(0, 26)), grip=GRIPPER_OPEN, toggles=False))

    if behaviour == 'start stacked':
        # The hand goes up first, so that the red cube is not put into the gripper and the stack stands.
        clear = quiet.hand()
        clear[2] = max(clear[2], quiet.table() + 0.20)
        _run_unrecorded(env, quiet.move(lambda: clear, GRIPPER_OPEN, 0.015, 40, 'retreat'))
        env.set_cube_pos(RED, quiet.cube(GREEN) + [0.0, 0.0, quiet.half(GREEN) + quiet.half(RED) + 0.002])
        _run_unrecorded(env, quiet.hold(GRIPPER_OPEN, 10, 'wander'))
        return _start_stacked(script)
    return {'play': script.play, 'near miss': script.near_miss, 'wander': script.wander_on}[behaviour]()


def _start_stacked(script: Script):
    """From a finished stack: unstack it, push it, or wander around it; then play on."""
    what = script.rng.choice(['unstack', 'push', 'wander'], p=[0.5, 0.25, 0.25])
    if what == 'push':
        yield from script.push(int(script.rng.choice([RED, GREEN])))
    elif what == 'wander':
        yield from script.wander(int(script.rng.integers(40, 120)))
    yield from script.play()


def _start_in_hand(script: Script, cube: int):
    """With a cube in the closed gripper: set it down, stack it, let it fall, or carry it around; then play on."""
    what = script.rng.choice(['set down', 'stack', 'let go', 'carry'], p=[0.4, 0.2, 0.2, 0.2])
    if what == 'carry':
        yield from script.wander(int(script.rng.integers(30, 90)), grip=GRIPPER_CLOSED, toggles=False)
        what = 'set down'
    if what == 'stack' and cube == RED and script.on_table(GREEN):
        script.task = 'stack'
        yield from script.place(script.on_green)
    elif what == 'let go':
        script.task = 'drop'
        yield from script.hold(GRIPPER_OPEN, GRIP_STEPS, 'open')
    else:
        script.task = ('move red', 'move green')[cube]
        spot = script.free_spot(cube)
        yield from script.place(lambda: spot)
    yield from script.play()


def stack_trial(env, seed: int, noise: float = 0.0, max_steps: int = 250) -> dict:
    """One attempt of the task `stack` from a fresh scene; success is robosuite's check after the hand has left."""
    rng = np.random.default_rng((seed, 7))
    _, info = env.reset(seed=seed)
    script = Script(env, rng, noise=noise)
    steps = 0
    for command in script.stack():
        _, _, _, _, info = env.step(command.action)
        steps += 1
        if steps >= max_steps:
            break
    rest = np.array([0.0, 0.0, 0.0, GRIPPER_OPEN], dtype=np.float32)
    for _ in range(10):  # let the cube come to rest
        _, _, _, _, info = env.step(rest)
    return {'seed': seed, 'noise': noise, 'stacked': bool(info['stacked']), 'steps': steps}
