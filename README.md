# Embedded x86 AI

Tutorials, demos, workshops, and enablement material for AI development with ROCm and Ryzen AI on AMD embedded x86 platforms.

## Labs

| Name | Description |
|------|-------------|
| [reachymini-lab](labs/reachymini-lab/) | Reachy Mini robot that sees, listens, and answers — running fully local on AMD |

## Skills

| Name | Description |
|------|-------------|
| [cuda-to-hip-porting](skills/) | Claude Code skill that ports NVIDIA CUDA codebases to AMD HIP/ROCm end-to-end |

## Workshops

| Name | Event | Description |
|------|-------|-------------|
| [vvla-pipeline](workshops/vvla-pipeline/) | Advancing AI 2026 | Voice-vision-language-action pipeline driving a physical SO-101 arm (NPU + iGPU + CPU) |
| [vision-kernels-rocm](workshops/vision-kernels-rocm/) | Advancing AI 2026 | Write custom HIP/ROCm vision kernels feeding a simulated robot arm (iGPU) |
| [ryzen-ai-always-on](workshops/ryzen-ai-always-on/) | Advancing AI 2026 | Always-on inference on the Ryzen AI NPU — YOLO26 pose and pinch-to-teleop of a simulated SO-101 arm (MuJoCo) |
| [Franka-CaP-X-SAM3](workshops/Franka-CaP-X-SAM3/) | – | Cube stacking on a simulated Franka Panda arm with CaP-X ([Code-as-Policy](https://arxiv.org/abs/2603.22435), arXiv:2603.22435) from AMD's Ryzers package, every model on one Ryzen AI chip and no hosted service: GPT-OSS-20B writes the robot program, SAM 3 finds the cubes (iGPU). With CaP-X as shipped in [capgym/cap-x](https://github.com/capgym/cap-x), which is the code AMD's [Ryzers package for CaP-X](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx) builds, the written programs stacked the cube in 1 and 2 of 10 trials: four faults in that code lose the trials, in both places. With this workshop's four measured repairs to that code they stacked it in 10 of 10, twice. **[What we fixed in CaP-X, and what each fix gained in cube stacking](workshops/Franka-CaP-X-SAM3/RESEARCH.md#what-we-fixed-and-what-each-fix-gained-in-cube-stacking)**. Also holds the baseline of GaP (Graph-as-Policy) as shipped; all counts are in its RESULTS.md |

For the VVLA workshop, follow the [workshop README](workshops/vvla-pipeline/).

## Issues and Support

Open a [GitHub issue](../../issues) to report bugs or ask questions.

## License

**NOTICE:** The user acknowledges and agrees that use of certain materials in this repo requires installation of Ryzen AI software which is subject to the EULA available [here](https://ryzenai.docs.amd.com/en/latest/licenses.html) (the "Ryzen AI EULA"). The user understands that once the user compiles the open source files offered in this GitHub repo, any use of such compiled product must comply with the terms of the Ryzen AI EULA.

Workshops and labs: [BSD 3-Clause](LICENSE) — Copyright (C) 2026 Advanced Micro Devices, Inc.

