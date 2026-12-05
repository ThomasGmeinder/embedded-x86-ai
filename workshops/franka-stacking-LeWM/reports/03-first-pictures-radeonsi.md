# Draft, not sent: the first pictures a process draws differ from its later pictures of the same scene (Mesa `radeonsi`)

For: the makers of Mesa (the driver `radeonsi`). Status: draft of
5 December 2026. Nothing was sent.

## What happens

A process that draws the same scene again and again with OpenGL through EGL
(MuJoCo's renderer, no window) gets a slightly different picture for its
first 18 to 32 pictures than for all later ones. The difference is one pixel,
3 colour values. With the driver's switch `radeonsi_sync_compile=true` the
first picture equals the later ones.

A likely reading, not checked in the driver's code: the first pictures are
drawn with a shader variant that is compiled quickly, and the later ones with
the optimised variant that the driver compiles in the background; the two
round one pixel differently.

## Where

From the probe's log, renderer line:

    Radeon 8060S Graphics (radeonsi, gfx1151, LLVM 20.1.2, DRM 3.64, 7.0.0-38-generic) | 4.6 (Compatibility Profile) Mesa 25.2.8-0ubuntu0.24.04.5

## Measured

`runs/probes/probe_picture3.py`, log
`runs/probe-picture3-20261205-160757/job.log`: three fresh processes each
restore one stored simulator state and draw it 400 times; the picture is
compared, value for value, with the picture stored when the dataset was
recorded.

| Process | What it drew first | Result |
|---|---|---|
| 1 | the state at once | pictures 0 to 31: 3 colour values differ; from picture 32 (23 ms) on: 0 |
| 2 | the state at once | pictures 0 to 17: 3 colour values differ; from picture 18 (17 ms) on: 0 |
| 3 | 890 pictures of another state for 400 ms | picture 0 of the state: 0 colour values differ |

It showed in 1 of the 210,000 recorded states of the training file; the
dataset's check that draws every stored state again in a second process found
it.

## What the workshop does

`src/franka_lewm/env.py` sets `radeonsi_sync_compile=true` before MuJoCo is
imported. Two tests in `tests/test_env.py` hold both sides: with the switch
the pictures are equal, without it they differ.

## Why it matters

Recorded pictures cannot be reproduced bit for bit by a second process, which
is what a dataset check or a replay test relies on. Whether a difference of
one pixel is within what the driver promises is the question to the makers.

## Before sending

A program without MuJoCo and robosuite (plain EGL and OpenGL, one scene drawn
400 times) would make the report much easier to act on. It was not written.
