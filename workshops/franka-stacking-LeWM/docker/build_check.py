"""Build-time check of the workshop image (run by the Dockerfile, without a graphics processor).

1. The packages the workshop uses import, with the versions of the base image untouched.
2. One step of robosuite's Stack scene without a renderer, so that numba's compiled
   controller functions are stored in the image.
"""

import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import hdf5plugin  # noqa: F401,E402
import numpy  # noqa: E402
import pyarrow  # noqa: E402
import sklearn  # noqa: E402
import stable_pretraining  # noqa: F401,E402
import stable_worldmodel  # noqa: F401,E402
import torch  # noqa: E402
import transformers  # noqa: E402

print('torch', torch.__version__, '| numpy', numpy.__version__, '| transformers', transformers.__version__,
      '| pyarrow', pyarrow.__version__, '| scikit-learn', sklearn.__version__, flush=True)
assert os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:False', 'the allocator variable is not set'

import robosuite as suite  # noqa: E402
from robosuite.controllers.composite.composite_controller_factory import load_composite_controller_config  # noqa: E402

env = suite.make(
    'Stack', robots='Panda', controller_configs=load_composite_controller_config(robot='Panda'),
    has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, control_freq=20,
)
env.reset()
for attempt in ('first (compiles)', 'second'):
    t0 = time.time()
    env.step(numpy.zeros(env.action_dim))
    print(f'simulator step without renderer, {attempt}: {time.time() - t0:.2f} s', flush=True)
env.close()
print('build check passed', flush=True)
