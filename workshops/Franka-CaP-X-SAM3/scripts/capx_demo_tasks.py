"""The live demo's two tasks, one per order of the two cubes. It is loaded
INSIDE the Ryzers image, by CaP-X: the settings files of the kinds
demo-red-on-green and demo-green-on-red (capx_stack_check_config.py) name
one of the two classes here as the environment class.

Both are CaP-X's task class for stacking the two cubes
(FrankaPickPlaceCodeEnv, capx/envs/tasks/franka/franka_pick_place.py:52-56;
CaP-X commit 53e9966) with one addition: at each trial's reset the task tells
the simulation which order it asks for, so that the simulation's success
check and reward answer for that order (capx_demo_scene.py, 3. in its text).
The simulation must be the demo's scene; with another one the reset stops.

- StackRedOnGreen: CaP-X's own prompt and reference program.
- StackGreenOnRed: the same two texts with the colour words exchanged by the
  one function for that (colours_exchanged in capx_stack_check_config.py).
  The settings file carries the prompt with the retract rule added, as for
  every run of this workshop with a written program; the class's prompt is
  what CaP-X would use without one. The reference program is what a run
  started with CaP-X's option --use-oracle-code executes.

Loading this module loads the scene (which registers it with CaP-X) and the
interface with this workshop's two fixes (which registers that), so the
settings file's one name brings all three.
"""

from capx.envs.tasks.franka.franka_pick_place import ORACLE_CODE, PROMPT, FrankaPickPlaceCodeEnv

import capx_demo_scene as scene
import capx_franka_api_with_fixes  # noqa: F401  (registers the interface the settings name)
import capx_stack_check_config as check


class _StackInOrder(FrankaPickPlaceCodeEnv):
    ORDER = None

    def reset(self, *, seed=None, options=None):
        if not isinstance(self.low_level_env, scene.DemoCubesScene):
            raise RuntimeError(f"the task {type(self).__name__} needs the simulation {check.DEMO_SCENE}; "
                               f"the settings gave it {type(self.low_level_env).__name__}")
        self.low_level_env.set_order(self.ORDER)
        return super().reset(seed=seed, options=options)


class StackRedOnGreen(_StackInOrder):
    ORDER = check.DEMO_KINDS["demo-red-on-green"][0]


class StackGreenOnRed(_StackInOrder):
    ORDER = check.DEMO_KINDS["demo-green-on-red"][0]
    prompt = check.colours_exchanged(PROMPT)
    oracle_code = check.colours_exchanged(ORACLE_CODE)
