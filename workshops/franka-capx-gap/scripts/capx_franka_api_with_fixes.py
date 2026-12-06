"""CaP-X's Franka functions with this workshop's two fixes, for a program that
a language model writes. It is loaded INSIDE the Ryzers image, by CaP-X.

What a program gets: the six functions of CaP-X's FrankaControlApi
(capx/integrations/franka/control.py:89-101). Two of them answer differently:

- get_object_pose renews the camera picture and returns the center and the
  sides of the box along the robot base's axes around the masked points, in
  place of the box open3d fits (base_box_object_pose in BASE_BOX_HELPER of
  capx_stack_check_config.py; RESULTS.md, "Why CaP-X's cube position is
  off").
- sample_grasp_pose renews the camera picture and returns that center and
  "straight down, fingers square to two faces", in place of the grasp
  planner's highest-scored grasp (top_grasp_pose in TOP_GRASP_HELPER;
  RESULTS.md, "The reference program with a straight-down grasp").

Both are run from those helper texts, the same texts the fixed-program runs
put before CaP-X's reference program, so the logic exists once. The picture
is renewed before the cube position too (the fixed-program runs renewed it
only before the grasp): CaP-X's reference program takes only the cubes' sizes
from its first calls, but a written program may take the place position from
them, and the picture a program starts with shows the cubes 12 mm too high
(capx/envs/simulators/robosuite_cubes.py:112 and :133-136).

What the program writer reads is unchanged. CaP-X prints, for each function,
its signature and its description into the prompt
(capx/integrations/base_api.py:107-119, inspect.signature and
inspect.getdoc). The two functions here are declared as wrappers of CaP-X's
(functools.wraps), so both come out as CaP-X's own; prompt_differences()
checks that when this file is loaded and the load fails if they differ.

How CaP-X comes to use it, with nothing of CaP-X edited: the settings file
that capx_stack_check_config.py writes for the kind gpt-oss-fixes names the
environment class through this file (<this module>.FrankaPickPlaceCodeEnv,
CaP-X's own class) and the interface FrankaControlApiWithFixes. CaP-X imports
the module to find the class (capx/envs/configs/instantiate.py:185-187), and
importing it registers the interface with CaP-X's own register_api
(capx/integrations/base_api.py:127-128) in the process that then builds the
environment (capx/envs/tasks/base.py:98). The container script puts this
file's folder on Python's search path.
"""

import functools
import inspect

from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv  # noqa: F401  (named by the settings file)
from capx.integrations.base_api import register_api
from capx.integrations.franka.control import FrankaControlApi

import capx_stack_check_config as check

REPLACED = ("get_object_pose", "sample_grasp_pose")


class FrankaControlApiWithFixes(FrankaControlApi):
    def __init__(self, env, **options):
        super().__init__(env, **options)
        # The helper texts expect the names a program has: get_object_pose is
        # CaP-X's function bound to the API object (they reach the SAM 3
        # client and the observation through it), env is the low-level
        # environment. CaP-X gives a program the same object as env that it
        # gives the API (capx/envs/tasks/base.py:98 and :157).
        names = {"get_object_pose": super().get_object_pose, "env": env}
        text = (check.BASE_BOX_HELPER + check.TOP_GRASP_HELPER
                + "def renew_picture():\n    " + check.SAM3_PROBE_RENEW + "\n")
        exec(compile(text, "helper texts of capx_stack_check_config.py", "exec"), names, names)
        self._fixes = names

    @functools.wraps(FrankaControlApi.get_object_pose)
    def get_object_pose(self, object_name, return_bbox_extent=False):
        self._fixes["renew_picture"]()
        return self._fixes["base_box_object_pose"](object_name, return_bbox_extent)

    @functools.wraps(FrankaControlApi.sample_grasp_pose)
    def sample_grasp_pose(self, object_name):
        return self._fixes["top_grasp_pose"](object_name)


def prompt_differences(with_fixes=FrankaControlApiWithFixes, capx=FrankaControlApi):
    """What would make the prompt of the class with the fixes differ from
    CaP-X's: an empty list when nothing does."""
    found = []
    for name in ("functions", "combined_doc"):
        if getattr(with_fixes, name) is not getattr(capx, name):
            found.append(f"{name}() is not CaP-X's own")
    for name in REPLACED:
        ours, theirs = getattr(with_fixes, name), getattr(capx, name)
        if ours is theirs:
            found.append(f"{name} is not replaced")
        if str(inspect.signature(ours)) != str(inspect.signature(theirs)):
            found.append(f"{name}: signature {inspect.signature(ours)} instead of {inspect.signature(theirs)}")
        if inspect.getdoc(ours) != inspect.getdoc(theirs):
            found.append(f"{name}: its description is not CaP-X's")
    return found


_differences = prompt_differences()
if _differences:
    raise RuntimeError("the program writer's prompt would differ from CaP-X's: " + "; ".join(_differences))

# As CaP-X registers its own (capx/integrations/__init__.py:28): with SAM 3.
register_api(check.FIXES_API, lambda env: FrankaControlApiWithFixes(env, use_sam3=True))
