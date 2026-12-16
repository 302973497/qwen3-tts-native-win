# Benchmark notes

Test date: 2026-12-17 (Asia/Shanghai)  
Machine: Windows 11, NVIDIA GeForce RTX 5090 D 32 GB, Basalt Qwen4 (~23 GB VRAM) also loaded.

## Software

| Component | Version |
|---|---|
| Python | 3.12.14 |
| PyTorch / torchaudio | 2.9.1+cu128 |
| qwen-tts | 0.1.1 |
| transformers | 4.57.3 |
| Triton (triton-windows) | 3.5.1 |
| faster-qwen3-tts | 0.2.6 |
| qwen3-tts-triton | 0.3.0 |
| Model | Qwen3-TTS-12Hz-1.7B-VoiceDesign |

## Old backend: stock qwen-tts

The old service used `qwen-tts 0.1.1` with the same VoiceDesign model and the
low-temperature defaults. It returned a full WAV after generation. The
following entries are from the HTTP service logs; the test sentences were
different lengths (13 and 26 Chinese characters), so these are RTF comparisons,
not identical-text comparisons.

| Text length | Audio | Wall time | RTF |
|---:|---:|---:|---:|
| 13 characters | 3.44 s | 8.37 s | 0.41 |
| 26 characters | 6.00 s | 14.25 s | 0.42 |

Earlier sample generation of 12 voice profiles took roughly 5–12 seconds for
2.3–5.8 seconds of audio.

## New backend: Triton + CUDA Graph

Model load: **5.1 s**. First generation (Triton kernel compile + CUDA Graph
capture): **7.78 s** for a short warm-up, peak VRAM **4.26 GB**. All following
runs used the same low-temperature settings (main and sub-talker temperature
0.65, top-p 0.9, top-k 50).

Model-level runs (text: “你终于来了，我等了你好久呢。”, voice: “色气系少女”):

| Audio | Wall time | RTF |
|---:|---:|---:|
| 3.36 s | 1.02 s | 3.28 |
| 3.84 s | 1.09 s | 3.53 |
| 2.80 s | 0.81 s | 3.44 |

HTTP runs through `/v1/audio/speech` (same payload as the Luna client):

| Audio | HTTP wall time | RTF |
|---:|---:|---:|
| 2.96 s | 0.91 s | 3.26 |
| 3.04 s | 0.90 s | 3.36 |

The service process reported about 28,151 MiB GPU memory in use with Basalt and
the TTS model both loaded (32,607 MiB total).

## Notes

- RTF here is `audio duration / generation wall time`; > 1.0 is faster than
  real time.
- The new backend's first request after launch is intentionally warmed up
  inside `server.py`; without that, the first request would include Triton
  compilation and CUDA graph capture time.
- The test machine also ran Basalt Qwen4, so absolute times include normal GPU
  contention. The official `qwen-tts` and optimized runs were not executed at
  the same instant.
- `docs/samples/official-lowtemp.wav` and
  `docs/samples/triton-lowtemp.wav` are short A/B listening samples made with
  the same style profile. They are intentionally not included in performance
  measurements.
