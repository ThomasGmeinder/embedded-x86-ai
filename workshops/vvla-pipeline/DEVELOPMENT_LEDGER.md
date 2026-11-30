# Development ledger

What was decided or found in this workshop and why, with the measurement
behind it. The measurements themselves, with their commands and logs, are in
`TESTING_LEDGER.md`. The newest entry is last. An entry is corrected with a
marked amendment, not rewritten.

## 2026-11-27 — The faster shoulder lift holds on the twin; the physical arm is not measured

**The change.** Since commit `4d820e4` (2026-11-26) the shoulder lift may run
at 2.14152 rad/s, the pan joint's limit, instead of 0.30543 rad/s. A planned
move runs all joints in step, so the lift had paced most of the time the arm
spent moving. The elbow and the wrist keep their limits; the reason is in the
comment of `so_arm101_moveit_config/config/joint_limits.yaml`.

**What the logs say** (`TESTING_LEDGER.md`, entry of 2026-11-27, read from
the controller logs of the twin):

- The same session of 335 planned moves spends 233.3 s in those moves instead
  of 512.1 to 513.6 s: 2.2 times less. No move takes 3 s or more any longer;
  50 or 51 did.
- Nothing in the logs points to lost accuracy: the same 331 of 335 moves
  reach their goal, the same 4 are cancelled, no move is aborted for a
  tolerance, and Servo's position-limit warnings are fewer, not more.

**How far that goes.** It is a statement about the twin and about what the
controller reports. It is not a measurement of position error, and it says
nothing about the physical arm.

**Open.**

1. The physical arm at the new limit with the heaviest prop in the jaws:
   commanded against measured joint positions over one pick. The old limit
   was the speed the servo can still hold in that case.
2. The tier-1 twin tests run again, so that their result files can be set
   beside those of 2026-11-25 for where the gripper ends up.
3. The controller's goal tolerance: where it is set and what it is.
4. The lag of 0.011 rad behind the commanded path (0.003 rad before) is
   recorded in `joint_limits.yaml` only; its log is gone. It was measured with
   nothing in the jaws.

## 2026-11-29 — The voice model is warmed up with a clip: the first spoken command comes after 0.56 s, not 0.86 s

**The change.** Since commit `0b44ffe` (2026-11-26) the voice session sends the
server half a second of silence as a clip when it opens, and throws the answer
away. Before, the warm-up was the typed word "hello". A typed request does not
run the part of the model that hears, so the first spoken command paid for
that part.

**What the measurement says** (`TESTING_LEDGER.md`, entry of 2026-11-29, the
live voice test against the real Gemma 4): from the last word to the command,
0.45 s at the least, 0.46 s in the middle and 0.56 s at the most over five
commands. The 0.56 s is the first command after start; it was 0.86 s with the
typed warm-up.

**How far that goes.** One run, a synthetic voice, and nothing else running on
the machine. The first command is still the slowest of a session: its request
takes 0.24 s up to the command, the later ones 0.14 to 0.19 s.

**Open.**

1. Why the first request after the clip is still slower than the later ones.
   The commit measured 0.17 s for it on a bare server; through the whole voice
   session it is 0.24 s. Not looked into.
2. The same figures with the arm, the twin and the vision models running, and
   with a person's voice.

## 2026-11-29 — A streamed joint brakes before its target, and one factor scales all joints of a stream (commit `4d820e4`, entered late)

**The change.** The commit of 2026-11-26 that raised the shoulder lift's speed
also changed how mimic's streamed setpoints are turned into speeds
(`jog_velocity` and `jog_velocities` in `vla_pipeline/robot/moveit_arm.py`).
It had no entry here.

- **Braking.** A stream asked for full speed until one MoveIt Servo period
  before the target. Servo also limits acceleration, so the joint arrived too
  fast, ran past the target and came back. Now a joint is asked for the speed
  it can still stop from, braking with half of its `max_acceleration`
  (`STREAM_BRAKE`).
- **A margin under the speed limit.** The fastest joint of a stream is asked
  for 0.9 of its `max_velocity` (`STREAM_SPEED`): the arm's speed swings
  around what Servo commands, and asked for the limit itself it peaked above
  it.
- **One factor for all joints.** The margin is applied as one factor over all
  joints of a stream, as Servo scales a command that is over a limit, so the
  joints keep their proportions and arrive together. Limited joint by joint,
  mimic froze at a joint's end stop.

**Where the figures are.** `TESTING_LEDGER.md`, entry of 2026-11-29, under
"Not measured here": they are copied from the commit message and the code
comments, and none was measured again.

**What it means for the speed limits.** The elbow and the wrist keep their old
limits because streams use `joint_limits.yaml` as well, and what stops a
streamed joint before a self-collision is Servo's check, 10 times a second,
3 mm before contact; with the elbow at the pan's speed that check missed it in
1 of 5 runs (the comment in `joint_limits.yaml`).

**Open.** How long a 1 rad streamed step takes to settle now. Before the
change it was 1.7 to 5.5 s; the figure after it is not written down.

## 2026-11-29 — The documents brought in line with the code

Read against the code on this date and corrected: `README.md` and the
docstring of `vla_pipeline/main.py`.

- **From the two commits of 2026-11-26:** the voice latency figures and the
  warm-up; that streamed setpoints go through MoveIt Servo, with the braking
  and the margin; a "Joint speed" note with the shoulder lift's limit; the
  tests the README did not list (14 of the 34 files in `tests/sim`) and the
  eight pytest runs of `./run_sim_tests.sh`, which it gave as three.
- **Older, from the split into three processes (2026-11-16):** the README
  called the pipeline "one plain program" and named ROS nodes the pipeline no
  longer creates (`camera_client_mount`, `camera_client_arm`,
  `so101_arm_client`); the nodes are `perception`, `vla_arm` and
  `twin_console`. Its layout lacked `perception.py`, `console_main.py`,
  `ipc.py`, `wire.py` and `single_instance.py`. It said the launcher runs a
  first-time calibration; the launcher runs none.
- **Not changed:** `workshop/README.md`, `workshop/MONITOR.md`,
  `workshop/project/README.md` and the notebooks' text, which match the code.

## 2026-11-30 — A twin beside the real arm (`--with-twin`) measures the gap per joint, and a fit proposes motor parameters. No physical arm was measured

**The change.** `./run_pipeline.sh --with-twin` runs the arm as before and,
beside it, one process that steps the twin's MuJoCo model with the positions
the trajectory controller writes to the motors
(`so101_sim/src/so101_sim/shadow.py`, `shadow_node.py`). It records command,
arm and twin per controller cycle and reports the gap per joint.
`python -m so101_sim.fit` (`fit.py`) fits the twin's motor parameters to such
a recording and writes a proposal. The README section "The twin beside the
real arm" is the description for a user. Nothing of this was committed when
this entry was written.

**Decisions, and what each rests on.**

1. **One process that steps MuJoCo itself, not a second controller stack.**
   The plan was a second, namespaced ros2_control twin fed through its
   `forward_position_controller`. The upstream bringup cannot do that: its
   controller manager is remapped to the global `/robot_description`
   (`controllers_bringup.launch.py`, the `remappings` of the ros2_control
   node), so a namespaced twin would load the real arm's description and open
   the motor bus, and its namespace becomes a joint-name prefix that the
   MuJoCo model does not have. One function, `ShadowTwin.observe`, is now the
   only place that turns a command into the twin's motion; the live process,
   the replay of a recording and the fit all call it.
2. **The twin runs on the controller's stamps.** It advances by the time
   between two state messages. No timer, no wall clock, and the same whether
   the arm's clock is the system's or the ROS twin's.
3. **The command is the message's `output`, not its `reference`.** The
   controller writes the trajectory's position one cycle ahead of the
   reference it publishes (`command_next_`, sampled at `traj_time_ +
   update_period_`, in ros2_controllers' `joint_trajectory_controller.cpp`,
   jazzy branch, read on this date). Found by the test: fed the reference, the
   twin ran 20 ms behind an arm with the same motors.
4. **The model is the scene of `--digital-twin` without its loose objects.**
   The arm file alone lacks the scene's collision exclusion for the folded
   rest pose (`scene_vvla.xml:107`) and stopped the elbow 0.70 degrees short.
   The ball, bottle, book and toothbrush are removed because the twin does not
   know where the real ones are.
5. **SciPy, not `mujoco.sysid`.** MuJoCo's fitting toolbox does not import
   here: it needs `tabulate` and five more packages
   (`AGENT_MISTAKES.md`, 2026-11-30). The method is the same, bounded
   nonlinear least squares over replays; SciPy is already a dependency. No
   package was added while the licence review of this repository is open.
6. **Five parameters per joint, and the torque limit is one of them.** Position
   gain, torque limit, damping, friction, rotor inertia. The model's motor is
   at its limit of 1.91 N·m from 0.11 degrees of error on, so the limit sets
   how fast a joint follows; it is also what differs between the 7.4 V and
   12 V servos. The actuator's `kv` is left out: it and the joint damping are
   the same kind of torque.
7. **The delay is tried on a grid; the slopes are taken over 1%.** With the
   delay as one more variable the solver settled on a stiffer motor behind a
   longer delay (38 or 42 ms for a true 20 ms). Each delay from 0 to 60 ms in
   steps of 10 ms now gets its own fit. With slopes over 0.1% of a parameter
   the fit of the stand-in arm stopped at 0.58 degrees rms; over 1% either
   side at 0.07.
8. **A proposal is judged on held-out motion and written to a file only.**
   Different parameter sets give nearly the same motion, so the values are not
   "the motor". `so101.xml` is not touched. This was my recommendation; the
   user had not answered the point.
9. **The gripper is not part of the gap.** Its controller publishes no
   commanded position. The twin's jaw follows the measured jaw.
10. **The window.** MuJoCo's passive viewer. Two defects found and fixed: the
    process died with a segmentation fault in libEGL at exit unless the
    viewer's thread is joined first; on Wayland the window had no title bar
    until GLFW's X11 library is chosen before MuJoCo is imported.

**What the measurements say** (`TESTING_LEDGER.md`, entry of 2026-11-30).
With the same motors on both sides, the twin beside the ROS twin stays within
0.02 degrees rms. With a stand-in arm whose pan and elbow motors are weaker
and more damped behind a 20 ms delay, the report shows 15.4 and 4.3 degrees
rms on those two joints and none on the others, and the fit finds the 20 ms.

**How far that goes.** Every "arm" here is a simulation. The stand-in differs
from the twin only in parameters the fit can change, so the fit can close
that gap almost completely. A real SO-101 also has backlash, which the model
does not have, and which NVIDIA's SO-101 course names as its main cause of the
actuation gap. What the fit leaves on a real arm is not known.

**Where the method comes from.** Read on this date: NVIDIA's "Sim-to-Real
SO-101" course, section "Measure the Actuation Gap" (the same motions on both,
compared per joint; its fix is a network trained on 8 hours of real
trajectories); the abstracts of ALOHA 2 (arXiv 2405.02292, "a MuJoCo model of
ALOHA 2 with system identification") and of "Extended Friction Models for the
Physics Simulation of Servo Actuators" (arXiv 2410.08650). From an agent's
reading on 2026-11-29, done without web search and not read again: SIMPLER
(arXiv 2405.05941), Real-is-Sim (2504.03597), ASAP (2502.01143), UMI
(2402.10329, delay from sinusoids).

**Open.**

1. A session beside the physical arm: the gap per joint, the fit, and what is
   left with the proposal. This is the measurement the feature exists for.
2. Whether a proposal that holds up goes into `so101.xml`, and who decides.
   The ROS twin runs MuJoCo 3.12; whether it can take a command delay was not
   looked into.
3. Backlash in the model: `so101.xml` has a `backlash` joint class that no
   joint uses.
4. A motion made for fitting (sine sweeps to each joint's limits) instead of
   "dance" and "wave". It would move a real arm, so it was not written
   without one to test on.
5. The gripper's commanded position, if its controller's command can be read.

## 2026-11-30 — The laptop webcam only worked on the first start after its format had been changed. The guard now makes the camera node set its format every time; not yet run on the real webcam

**What was found.** The webcam driver deadlocked again on this date
(`TESTING_LEDGER.md`, item 6 of the entry of this date). This time the cause
was read from the driver's source and from the camera node's own logs, not
guessed from the timing.

1. **The driver forgets its format when a stream stops.**
   `isp4sd_stop_stream` calls `isp4sd_uninit_stream`, which zeroes the format
   the driver holds. `isp4sd_setup_output` then fails the next start with "fail
   to get out prop" unless a program has set the format again
   (`VIDIOC_S_FMT`). Read in the mainline copy,
   `drivers/media/platform/amd/isp4/isp4_subdev.c` and `isp4_video.c`; this
   machine runs Ubuntu's 7.0.0-38 kernel, whose copy was not read.
2. **A failed start never returns.** `isp4sd_start_stream` holds `ops_mutex`
   and on failure calls `isp4sd_stop_stream`, which takes `ops_mutex` again.
   The kernel's own line says it: "blocked on a mutex likely owned by task
   v4l2_camera_nod:3410261", the task itself.
3. **The camera node does not set the format when it already matches.**
   `v4l2_camera` (0.7.3 installed; source read on its `rolling` branch): "Do
   not apply if camera already runs at given pixel format", and the same for
   the size. The camera reports the format the last program left. After one
   run of the pipeline that is YUYV at 640x480, what the node wants.
4. **The logs agree without exception.** `~/.ros/log` holds 43 starts of the
   camera node since 2026-11-15. The 5 that found another format (NV12 at
   1920x1080 or 1280x720) set their own and streamed. The 38 that found YUYV
   at 640x480 set none, and none of them logged a frame.

So the webcam worked on the first start after a restart of the machine, or
after another program had changed its format, and on no start after that.

**What earlier entries got wrong.** The fix of 2026-11-17 (`7214fdf`, one stop
signal to the webcam) explains the stuck driver by a second signal during the
stop. The lesson of 2026-11-26 in `AGENT_MISTAKES.md` was not to open the
webcam right after another process released it. Neither was the cause seen
today, and the logs show the failure on starts hours apart. Whether a second
signal at the stop can also wedge the driver was not re-examined; the guard
keeps forwarding one signal.

**The change.**

- `so101_sim/src/so101_sim/webcam.py`, new: everything that knows about this
  driver. `prepare` leaves the camera in the driver's other pixel format
  before the node starts, so the node finds a format it does not want and
  sets its own, which is the sequence the 5 working starts had. It does this
  only for the driver `amd_isp_capture`. `deadlocked` reads from `/proc`
  which tasks the kernel holds uninterruptibly inside the driver; `prepare`
  refuses before opening the device when there is one.
  `python -m so101_sim.webcam` prints who has the webcam open and whether the
  driver is deadlocked.
- `so101_sim/src/so101_sim/device_stop.py`: the guard in front of the camera
  node calls `prepare` and does not start the node when it raises.
  `launch/strix_vla.launch.py` gives the guard the config's device and size,
  and one pixel format for guard and node.
- `vla_pipeline/vision/camera.py`: the direct OpenCV camera does not open the
  device while the driver is deadlocked.
- `workshop/run_notebooks.sh`: `--test` stops before the tests when the driver
  is deadlocked; without `--test` it warns.

**Why this way.** The format is set by the node itself, right before it starts
the stream, and not by the guard on the node's behalf: that is the one
sequence with evidence behind it. Leaving the other format is what makes the
node do it. A task in state `D` inside a function of the driver is taken as
the deadlock without waiting to see whether it returns: a stream is started
and stopped under the video queue's lock, so in normal use nothing waits on
the driver's own lock.

**How far that goes.** The deadlock check and the refusal ran against the real
deadlocked driver on this date. The cure did not: the webcam cannot be opened
until the machine is restarted, so `tests/sim/test_webcam_live.py` (three
starts in a row, a frame each time) is written and has never run. The driver
bug itself is not fixed by anything here; a program outside this repository
that starts a stream without setting the format still deadlocks the driver.

**Amendment, 2026-11-30 after the restart of 17:35.** The cure ran on the real
webcam: `tests/sim/test_webcam_live.py` passed on its third run, with three
camera starts in a row each delivering a frame and shutting down cleanly, and
all seven camera starts of the three runs streamed
(`TESTING_LEDGER.md`, the amendment to item 6). The first two runs failed in
the test's own frame check, not in the camera. Of point 1 below, the notebook
tier is what remains.

**Open.**

1. Run `tests/sim/test_webcam_live.py` and the notebook tier after a restart.
2. Report the two driver faults to the driver's authors (the kernel module
   names Pratap Nirujogi and Bin Du of AMD): the recursive `ops_mutex` in the
   error path of `isp4sd_start_stream`, and the format reset in
   `isp4sd_uninit_stream` that makes a start without `VIDIOC_S_FMT` fail.
3. The notebooks that open the webcam with OpenCV directly are not behind the
   check. OpenCV sets the format on every open, so they should not trigger
   the deadlock; that was not verified against the driver.
4. `gemma4-e4b-it_voice_intent` and `d1-omni-2b-voice_intent` start the webcam
   through their own OpenCV camera node, not `v4l2_camera`. They do not have
   this trigger as far as the code shows; nothing was run there.
