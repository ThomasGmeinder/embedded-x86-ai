A data point from another cube scene, with success rules that require the object to move.

**Setup.** robosuite's `Stack` task with a Franka Panda (red cube 4 cm, green cube 5 cm), one 224x224 camera, actions of 4 numbers (hand step in x, y, z and the gripper). LeWM trained from scratch with the library's own training script (stable-worldmodel at commit 21446f1) on 700 episodes of 300 steps recorded with a scripted policy (stacks, near misses, pushes, random motion), for 3 epochs with the learning-rate schedule laid out for 3 epochs. This is far less than the paper's recipe (about 3 % of its gradient steps, a tenth of its data), so it is not a reproduction. Hardware: AMD Radeon 8060S, PyTorch for ROCm.

**Evaluation.** Starts and goal pictures come from 70 held-out episodes (no episode shared with training). CEM with 300 samples, 30 kept, 30 iterations, horizon 5. Every trial is one in which the hand or a cube has to move, and success has to hold for 10 control steps in a row. 30 trials per task, each also run with a random policy and with a scripted expert that reads the simulator's state:

| Task | random | scripted expert | LeWM + CEM |
|---|---|---|---|
| reach: goal 25 steps ahead, hand within 2 cm | 0 | 30 | 11 |
| push or lift: goal 25 steps ahead, both cubes within 2 cm | 1 | 28 | 4 |
| pick and place: goal 150 steps ahead, both cubes within 2 cm | 0 | 30 | 0 |
| stack: goal is the first picture of the finished stack, robosuite's own success check | 0 | 30 | 0 |

**Linear probe** on the 192-number embedding (fit on the training episodes, measured on held-out pictures), mean error: hand 2.1 cm, red cube 8.4 cm, green cube 7.3 cm. Always answering the mean position gives 12.6, 12.7 and 11.8 cm. The cube figures did not change from epoch 1 to epoch 3 while the prediction error kept falling.

So in this small run the model follows the arm and knows little about where the cubes are. Related to the question in this issue: arXiv 2610.01224 reports for LeWM on the OGBench cube task 68.5 % overall, with 745 of 2,000 trials already solved at their start and 49.7 % of the 1,255 trials in which the cube has to move.

(Measured with the help of an AI coding agent.)
