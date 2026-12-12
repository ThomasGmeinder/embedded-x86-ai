"""Voice control of the cube-stacking demo: spoken commands, heard by Gemma 4 on the NPU.

Copied from the project listening_and_seeing at commit 1777151 (each file
names its source file and what was changed in it):

- ``commands``: the words Gemma answers with, the instructions, the decoding.
  The one place that knows the commands.
- ``continuous``: the newest sound of the microphone and which of Gemma's
  answers is delivered as a command.
- ``gemma_robot_voice``: the microphone loop and the requests to Gemma.
- ``flm_server``: a FastFlowLM server of one's own, started and stopped.
"""
