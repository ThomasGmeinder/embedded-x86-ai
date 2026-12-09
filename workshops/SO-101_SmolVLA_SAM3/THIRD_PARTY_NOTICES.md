# Third-party material in this folder

The workshop's own code and documents are BSD 3-Clause (the repository's
`LICENSE`). The files named below are other people's work, or are made from
it. They keep their own licence; the BSD 3-Clause does not apply to them.

Written on 2026-11-29 from the sources named in each section. It records
what was read; it is not legal advice. What is downloaded during setup and
not stored here (the SmolVLA checkpoint, SAM 3, Gemma 4 and the rest) is in
`README.md`, section "Licences".

A copy of the Apache License, Version 2.0 is in this folder as
`assets/robotstudio_so101/LICENSE`. It is the licence text for sections 1, 2
and 4.

## 1. The SO-101 robot model

- **Files:** `assets/robotstudio_so101/`, except the two mesh files of
  section 3.
- **From:** MuJoCo Menagerie, model `robotstudio_so101`, commit
  `370c43965323c0944b433b202aac5058b5f907a9` (`assets/PINS.txt`).
- **Licence:** Apache-2.0, `assets/robotstudio_so101/LICENSE`.
- **Changed here:** compared on 2026-11-29 with Menagerie at the pinned
  commit, file by file, by git's content hash.
  - When the folder was added (commit `d0cdaca`), 25 of its 28 files were
    identical to Menagerie's: the 19 mesh files, `CHANGELOG.md`, `LICENSE`,
    `README.md`, `scene.xml`, `scene_box.xml` and `so101.png`. They still
    are.
  - `so101.xml` already differed from Menagerie's when it was added, and was
    changed again in commits `80a4ec2` (the wrist camera and its holder) and
    `1766023` (joint ranges, the actuators' force range).
  - `scene_task.xml` and `scene_stack.xml` are not in Menagerie; they are
    this workshop's scenes. `scene_task.xml` was changed in `1b5efa6` and
    `b812bc5`.
  - The simulation timestep is overridden to 1/480 s (`assets/PINS.txt`).
    `COMPARISON.md` says what was changed and why.

## 2. The printed camera holders

- **Files:** `assets/so_arm_mounts/` (two guides and five print files).
- **From:** TheRobotStudio SO-ARM100, commit
  `a758567c3978dfeefe282ede0500085a48fe8f78` (`assets/PINS.txt`).
- **Licence:** Apache-2.0, read in that repository's `LICENSE` at the pinned
  commit on 2026-11-29.
- **Changed here:** nothing since they were added in commit `d0cdaca`. They
  were not compared with the SO-ARM100 repository's files. The pictures the
  two guides link to are not in this folder.

## 3. Two mesh files from the simulator of the checkpoint's authors

- **Files:** `assets/robotstudio_so101/assets/wrist_camera_mount.stl` and
  `assets/robotstudio_so101/assets/bin_2_visual.obj`.
- **From:** Xbotics-SO101-Sim
  (https://github.com/Xbotics-Embodied-AI-club/Xbotics-SO101-Sim), commit
  `239b38e076387b11d5c0b0da29487edcbde5f905`.
  - `wrist_camera_mount.stl` is byte for byte that repository's
    `so101_sim/robots/kit_assets/assets/wrist_camera_mount.stl` (compared on
    2026-11-29).
  - `bin_2_visual.obj` has no identical file there. The repository holds
    `so101_sim/robots/kit_assets/objects/bin_2_visual.glb`; the commit that
    added the `.obj` (`1b5efa6`) calls it "the published bin mesh". That it
    was converted from the `.glb` is read from the name, not verified.
- **Licence:** MIT, as that repository's `LICENSE` says. Whether its
  `kit_assets` folder carries terms of its own was not checked.
- **Its notice, which the MIT licence asks to keep with copies:**

  > MIT License
  >
  > Copyright (c) 2026 Xbotics Embodied AI Club
  > Copyright (c) 2026 Abdulaziz Almuzairee (portions, see NOTICE)
  >
  > Permission is hereby granted, free of charge, to any person obtaining a
  > copy of this software and associated documentation files (the
  > "Software"), to deal in the Software without restriction, including
  > without limitation the rights to use, copy, modify, merge, publish,
  > distribute, sublicense, and/or sell copies of the Software, and to
  > permit persons to whom the Software is furnished to do so, subject to
  > the following conditions:
  >
  > The above copyright notice and this permission notice shall be included
  > in all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
  > OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
  > MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
  > IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
  > CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
  > TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
  > SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

  The first three lines were read in that repository's `LICENSE`; the rest
  is the standard text of the MIT licence and was not compared with the
  file line by line.

## 4. Files made from real-robot recordings

- **Files:**
  - `configs/sapien_stack_initial_states.json`
  - `configs/sapien_stack_recording_rig.json`
  - `assets/sapien_stack_recording_table.png`
- **From:** the data set `zhuzhuangtian/so101-pick-place-tasks` on
  ModelScope (https://modelscope.cn/datasets/zhuzhuangtian/so101-pick-place-tasks),
  revision `f64493c40239802946d816e85200e64978447eed`, its recordings of
  the task "Stack the smaller cube on the larger one".
- **Licence:** Apache-2.0, as the data set's licence field and its card
  say. The data set has no NOTICE and no LICENSE file: at that revision its
  top level holds nine task folders, `.gitattributes`, `.gitignore` and
  `README.md` (its file listing, read on 2026-11-29).
- **What was made from it here** (the statement of changes the licence asks
  for):
  - the first file holds the joint readings of the first frame of 200
    recordings, copied as numbers;
  - the second holds values measured from the recordings' pictures and
    joint readings: the two cameras' poses and fields of view, the joint
    zero points, the table's height and the arm's drive settings. The
    scripts that measured them are in `vla_testing/diagnostics/` and are
    named in the file;
  - the third is a picture computed from 104 top-camera pictures of one
    recording (episode 33): the median of each pixel, with the robot's and
    the cube's pixels left out.
- **How sure the origin is:** the first file names the data set and its
  revision. The second names its recordings as "the real stacking
  recordings of `Harrysunshine/so101-smolvla-sim-real-10task`"; that these
  are the ModelScope data set is this workshop's reading of the tasks and
  their counts (`DEVELOPMENT_LEDGER.md`, "The ten sentences"). The
  checkpoint's own model card does not name the data set.

## 5. Recordings of the simulated scene: an open question

- **Files:** `media/three-cubes-sam3-fast/seed-00000-feeds.gif` and
  `seed-00000-feeds.mp4`, shown in `README.md`.
- **What they are:** recordings made by this workshop's own runner of its
  three-cube scene in the SAPIEN twin. They are this workshop's work.
- **What the scene is built from**, none of it stored in this repository:
  the robot model and the objects of `Xbotics-SO101-Sim` (MIT), and a table
  built by ManiSkill's `TableSceneBuilder`, which loads the model
  `table.glb` from the installed ManiSkill package.
- **The question:** ManiSkill's own description says "The assets are
  licensed under CC BY-NC 4.0", a licence that does not allow commercial
  use; its code is Apache-2.0. The table model carries no licence note of
  its own. Whether that statement covers this model, and whether a
  recording of a scene that contains it is affected, was not settled here.
  It is put to the legal review.
