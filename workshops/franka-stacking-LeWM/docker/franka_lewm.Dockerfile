# Image of the workshop: ryzerdocker:latest (the CaP-X image of the workshop
# franka-capx-gap, with PyTorch for ROCm, robosuite and MuJoCo) plus
# stable-worldmodel, the library that holds LeWM (LeWorldModel), its training
# script and its planner.
#
# Built by scripts/build_image.sh. ryzerdocker:latest itself is not changed.
#
# Three things in here exist because of faults measured on this computer
# (Radeon 8060S, PyTorch 2.12.0 for ROCm 7.14, 2026-12-05); the README has the
# measurements:
# - the constraints file and the pyarrow pin: without them pip replaces numpy,
#   transformers and huggingface_hub and breaks the base image;
# - PYTORCH_CUDA_ALLOC_CONF: stable_pretraining switches on "expandable
#   segments" on import, and training then runs out of graphics memory at
#   19 of 47 GiB;
# - the patch of the training script: torch.nn.LayerNorm returns wrong
#   gradients on this graphics processor (src/franka_lewm/layernorm.py).
FROM ryzerdocker:latest

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# The commit of stable-worldmodel every measurement of this workshop was made with.
ARG SWM_COMMIT=21446f1ede6d5284e981bd7b47f432b994e6d812
RUN git clone https://github.com/galilai-group/stable-worldmodel /opt/stable-worldmodel \
 && git -C /opt/stable-worldmodel checkout --detach "${SWM_COMMIT}" \
 && test "$(git -C /opt/stable-worldmodel rev-parse HEAD)" = "${SWM_COMMIT}"

# The base image's own package list is the constraints file, made here from the
# image, so that there is no second copy of it that could go stale. pyarrow 26
# needs NumPy 2 and the base image has NumPy 1.26.4, hence the pin. The "env"
# extra is not installed: it asks for a different MuJoCo.
# The last command fails the build if any package of the base image was
# replaced.
RUN mkdir -p /opt/franka-lewm \
 && pip freeze --exclude-editable | grep -E '^[A-Za-z0-9_.-]+==[^ ]+$' > /opt/franka-lewm/base-image-packages.txt \
 && test "$(wc -l < /opt/franka-lewm/base-image-packages.txt)" -gt 200 \
 && pip install --no-cache-dir -c /opt/franka-lewm/base-image-packages.txt \
        "/opt/stable-worldmodel[train,data]" hdf5plugin "pyarrow==25.0.1" \
 && pip freeze --exclude-editable | grep -E '^[A-Za-z0-9_.-]+==[^ ]+$' > /opt/franka-lewm/packages-after-install.txt \
 && test -z "$(comm -23 <(sort /opt/franka-lewm/base-image-packages.txt) <(sort /opt/franka-lewm/packages-after-install.txt))"

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    STABLEWM_HOME=/workshop/data \
    PYTHONPATH=/workshop/src \
    PYTHONDONTWRITEBYTECODE=1

# stable-worldmodel's own training script stays the only one. The patch fails
# the build if one of its places is not found exactly once.
COPY patch_lewm_train.py /opt/franka-lewm/patch_lewm_train.py
RUN python3 /opt/franka-lewm/patch_lewm_train.py /opt/stable-worldmodel/scripts/train/lewm.py

# Build-time check: the packages import, and one simulator step without a
# renderer. robosuite compiles parts of its controller with numba during the
# first step and keeps the result on disk; with the result in the image, no
# later process compiles while a renderer exists (that is when camera pictures
# came out wrong; src/franka_lewm/env.py still makes its own warm-up step).
COPY build_check.py /opt/franka-lewm/build_check.py
RUN python3 /opt/franka-lewm/build_check.py

WORKDIR /workshop
ENTRYPOINT []
CMD ["bash"]
