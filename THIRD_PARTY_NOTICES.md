# Third-party notices

This repository contains only glue code and configuration. It does not
redistribute model weights or dependency source code. The versions listed below
are the ones tested together; their own licenses apply.

- **Qwen3-TTS** — model and official inference package, by the Qwen team at
  Alibaba Cloud. The repository is Apache-2.0. This project uses
  `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`; model weights are downloaded
  separately from Hugging Face or ModelScope and are not included here.
  <https://github.com/QwenLM/Qwen3-TTS>
- **qwen3-tts-triton** — Triton kernel fusion and runner wrappers, Apache-2.0.
  <https://github.com/newgrit1004/qwen3-tts-triton>
- **faster-qwen3-tts** — CUDA Graph inference for Qwen3-TTS, MIT.
  <https://github.com/andimarafioti/faster-qwen3-tts>
- **Triton / triton-windows** — Triton compiler and its community Windows
  fork, MIT (see the project for details).
  <https://github.com/triton-lang/triton-windows>
- **PyTorch** — BSD-3-Clause. <https://pytorch.org/>
- **SoX / PySox** — used by the upstream Qwen3-TTS dependency chain for some
  audio utilities; see their respective project licenses.

The upstream implementation of the Triton-fused runner was only verified on
Linux/WSL2 by its author. The Windows test results in this repository refer to
our native Windows 11 setup described in the README.
