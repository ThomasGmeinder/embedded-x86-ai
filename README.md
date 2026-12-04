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
| [franka-capx-gap](workshops/franka-capx-gap/) | – | A measured baseline of two published ways to control a robot arm with language models, CaP-X (Code-as-Policy) and GaP (Graph-as-Policy), run as AMD's Ryzers packages ship them on a simulated Franka Panda arm. GPT-OSS-20B writes the robot programs and Gemma 4 E4B answers the picture questions, both on the iGPU with SAM 3, with no hosted service; how often each shipped setup succeeds is in its RESULTS.md |

For the VVLA workshop, follow the [workshop README](workshops/vvla-pipeline/).

## Issues and Support

Open a [GitHub issue](../../issues) to report bugs or ask questions.

## License

**NOTICE:** The user acknowledges and agrees that use of certain materials in this repo requires installation of Ryzen AI software which is subject to the EULA available [here](https://ryzenai.docs.amd.com/en/latest/licenses.html) (the "Ryzen AI EULA"). The user understands that once the user compiles the open source files offered in this GitHub repo, any use of such compiled product must comply with the terms of the Ryzen AI EULA.

Workshops and labs: [BSD 3-Clause](LICENSE) — Copyright (C) 2026 Advanced Micro Devices, Inc.

