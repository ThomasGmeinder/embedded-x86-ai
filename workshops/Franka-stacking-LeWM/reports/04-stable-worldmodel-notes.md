# Draft, not sent: points for the LeWM repository (stable-worldmodel) and for stable_pretraining

Found while training LeWM here with stable-worldmodel at commit
`21446f1ede6d5284e981bd7b47f432b994e6d812` and stable_pretraining 0.1.8.
Status: draft of 5 December 2026. Nothing was sent. Each point can become an
issue; points 1, 2 and 5 can also become a small pull request.

**Checked on 5 December 2026 at 22:16 against the repositories' issues:
points 1 and 2 are already reported and closed, so they are not to be sent.**
Point 1 is issue 280 of `galilai-group/stable-worldmodel` (its reporter
measured that the two settings give the same learning-rate curve). Point 2
is issue 52 of `lucas-maes/le-wm`; the author's answer there: "we did setup
training for 100 epoch but stop after 10 epoch". Points 3 to 5 have no issue
of their own (by the issues' titles).

1. **The scheduler's `'interval': 'epoch'` has no effect.**
   `scripts/train/lewm.py` (lines 152 to 163) builds
   `LinearWarmupCosineAnnealingLR` with its lengths in optimizer steps and
   marks it `'interval': 'epoch'`. `stable_pretraining/module.py` (lines 588
   to 590) steps every scheduler after every optimizer step, so the schedule
   runs as its lengths say and the mark is misleading. Proposal: write
   `'interval': 'step'`, or drop the key.

2. **The settings file and the paper disagree on the number of epochs.**
   `scripts/train/config/lewm.yaml` has `max_epochs: 100`; the paper
   (arXiv 2603.19312 v3, appendix E) says 10 epochs per environment. Because
   the learning rate goes to zero at the last step of the last epoch, the
   number of epochs changes the whole schedule. Proposal: say in the settings
   file or in the README which figure reproduces the paper.

3. **Weights saved early in a run look much worse in evaluation than they
   are.** The two batch-normalisation layers (the projector's and the
   predictor's projector's) use stored averages in evaluation, and those lag
   behind while the weights move fast. Measured here after the first epoch:
   SIGReg 2.82 with the batch's statistics and 42.90 with the stored
   averages; prediction error 0.048 and 0.110. After the third epoch: 2.20
   and 2.75; 0.030 and 0.027 (RESULTS.md, `runs/probes/probe_batchnorm.py`).
   An independent reproduction describes the same (arXiv 2608.10145,
   section 4.3). Proposal: a note in the README, or a recalibration of the
   stored averages before weights are saved.

4. **The validation set shares episodes with the training set.** The data is
   split by clip, not by episode (`train_split: 0.9`), so the validation loss
   is measured on pictures whose neighbours were trained on. Proposal: an
   option to split by episode.

5. **stable_pretraining switches on PyTorch's "expandable segments" when it
   is imported.** On a Radeon 8060S with PyTorch 2.12.0 for ROCm 7.14 the
   training then runs out of graphics memory at 19 of 47 GiB (see
   `02-expandable-segments-out-of-memory.md`). Setting
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` before the import
   avoids it, so the library keeps a value that is already set. Proposal: say
   in the README that the library sets the variable and how to switch that
   off. The place in the library's code was not read; find it before sending.

Not for this repository: the LayerNorm fault (`01-...`) is a fault of
PyTorch for ROCm; the workshop's replacement of LayerNorm is a detour around
it, not a change the library should carry.

Before sending any of these, check each against the newest commit of the
repository; they were read at the commit named above.
