# Draft, not sent: out of graphics memory at 19 of 47 GiB with PyTorch's "expandable segments" on a Radeon 8060S

For: the makers of PyTorch for ROCm (AMD's computing software for graphics
processors); a second note goes to the library `stable_pretraining`, see
`04-stable-worldmodel-notes.md`. Status: draft of 5 December 2026. Nothing
was sent.

## What happens

With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, training LeWM
(a vision transformer of 18 million parameters, batches of 128 clips of 4
pictures of 224 x 224 pixels, 16-bit floating point) stops with an
out-of-memory error when 19 GiB of the graphics processor's 47 GiB are in
use. With `expandable_segments:False` the same training runs for three
epochs (8,533 s) without it.

The setting was not chosen by the user: the library `stable_pretraining`
(0.1.8) switches it on when it is imported.

## Where

- AMD Ryzen AI Max+ PRO 395, Radeon 8060S (gfx1151), 94 GB of memory shared
  with the processor, Linux 7.0.0-38-generic
- PyTorch 2.12.0 for ROCm 7.14, in a container

## What the workshop does

Its image sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`
(`docker/franka_lewm.Dockerfile`), and every job refuses to start without it
(`scripts/in_container.sh`).

## Before sending

The error message of the failed run is not in the logs that this workshop
keeps; the figures "19 of 47 GiB" are from the note made when it was
measured. Run the training once with `expandable_segments:True` and copy the
message, the allocated and the reserved memory into this report.
