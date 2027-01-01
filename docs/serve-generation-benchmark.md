# Unified Serve generation benchmark

All benchmarks send real requests to the FastAPI gateway (`build_h3_serve_app`) in process via `TestClient`. Latency includes request parsing, audio/image decoding or prompt preparation, scheduling, prefill, generation, codec/token decoding, and response serialization. It excludes network transit and model loading (reported separately).

Measurements ran on a single Nebius RTX PRO 6000 Blackwell Server Edition (96 GiB), PyTorch 2.11.0+cu130, using each checkpoint's native precision (BF16 / FP8 / NVFP4) and default runner settings without cutting sampling quality, precision, or generation limits.

## 1. Batched translation and ASR (`scripts/benchmark_serve_generation.py`)

Each configuration ran twice in fresh processes, with two warmups followed by nine timed requests per workload per process (medians over 18 measurements per cell; baseline includes the earlier single-turn executor dispatch and cohort retry buffer-release fixes).

| Model and workload | Inputs | Before | After | Speedup | Parity |
|---|---:|---:|---:|---:|---|
| Hy-MT2-1.8B English to Chinese | 1 | 63.6 ms | 58.5 ms | 1.09× (-8.0%) | Exact token SHA-256 |
| Hy-MT2-1.8B English to Chinese | 8 | 184.6 ms | 153.3 ms | 1.20× (-17.0%) | Exact token SHA-256 |
| Qwen3-ASR-1.7B English speech | 1 | 75.9 ms | 73.8 ms | 1.03× (-2.7%) | Exact token SHA-256 |
| Qwen3-ASR-1.7B English speech | 8 | 596.0 ms | 193.3 ms | 3.08× (-67.6%) | Exact token SHA-256 (+ fixed `<asr_text>` split) |

## 2. Stochastic TTS workloads (`scripts/benchmark_serve_speech.py`)

Each TTS model ran one warmup (`seed=11`) plus three seeds (`17, 83, 109`) on both a short sentence (~3.4–4.7 s audio) and a long 4-sentence passage (~23.5–32.3 s audio). Table shows medians across the three seeds per case. Every generated WAV was transcribed with Qwen3-ASR-1.7B and matched the source text verbatim.

| Model | Case | Before (RTF) | After (RTF) | Speedup | Parity & sleep/wake |
|---|---|---:|---:|---:|---|
| Qwen3-TTS-12Hz-1.7B-VoiceDesign (`qwen_voice`) | Short | 1.448 s (0.413) | 0.414 s (0.123) | 3.50× | Byte-exact WAVs (7/7), sleep/wake exact, batch 1/2/4 graph == eager |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign (`qwen_voice`) | Long | 11.263 s (0.403) | 2.895 s (0.105) | 3.89× | Byte-exact WAVs (7/7), ASR verbatim |
| ZONOS3-Small NVFP4 (`zonos3`) | Short | 5.601 s (1.334) | 1.146 s (0.269) | 4.89× | Byte-exact WAVs (7/7), sleep/wake exact |
| ZONOS3-Small NVFP4 (`zonos3`) | Long | 33.204 s (1.249) | 5.476 s (0.221) | 6.06× | Byte-exact WAVs (7/7), ASR verbatim |
| Fish Audio S2-Pro (`s2pro`) | Short | 1.349 s (0.323) | 1.312 s (0.313) | 1.03× | Byte-exact WAVs (7/7) |
| Fish Audio S2-Pro (`s2pro`) | Long | 8.117 s (0.318) | 7.815 s (0.307) | 1.04× | Byte-exact WAVs (7/7), ASR verbatim (cold-HBM GEMV bound) |
| Fish Audio Drama-3 FP8 (`drama3`) | Short | 0.986 s (0.213) | 0.986 s (0.213) | 1.00× | Baseline already CUDA-graphed; ASR verbatim |
| Fish Audio Drama-3 FP8 (`drama3`) | Long | 5.229 s (0.202) | 5.229 s (0.202) | 1.00× | Baseline already CUDA-graphed; ASR verbatim |

## 3. Speech, audio, realtime, and vision runners (`scripts/benchmark_serve_endpoints.py`, `scripts/benchmark_serve_realtime.py`)

Each endpoint ran one warmup (`run=0`) followed by three timed runs (`seeds 101–103`, medians shown). Audio endpoints used the 29.92 s `qwen_voice-long-17.wav` passage.

| Model | Workload | Before | After | Speedup | Parity & reliability |
|---|---|---:|---:|---:|---|
| Cohere Transcribe 2.0 (`cohere_transcribe`) | 29.9 s ASR | 0.816 s | 0.269 s | 3.03× | Bit-exact SHA-256, sleep/wake exact |
| Voice Isolator v1.5 (`voice_isolator`) | 29.9 s 48 kHz separation | 2.163 s | 0.799 s | 2.71× | Float32 `max_diff=5.96e-8`, 147.7 dB SNR (99.994% exact PCM16, ≤1 LSB), sleep/wake exact |
| Nemotron 3.5 Transcribe 30B-A4B NVFP4 (`nemotron_transcribe`) | 29.9 s ASR (81 tok) | 2.948 s (30.0 tok/s) | 1.120 s (94.9 tok/s) | 2.63× (3.16× decode) | Bit-exact SHA-256, sleep/wake exact |
| Unlimited-SVG (`unlimited_svg`) | 512×512 PNG → SVG | Failed (incomplete `<svg>`) | 0.638 s | Fixed + 1.13× vs RoPE-only (`0.719 s`) | Fixed `use_mla=False` Llama RoPE + `bf16_moe_forward`, valid SVG, sleep/wake exact |
| MiniCPM-o 5.5 BF16 (`minicpm_o`) | WS full-duplex turn + 24 kHz audio | Crashed (graph capture / RNG error) | 3.976 s | Fixed + CUDA graph | Fixed BF16 MoE via `bf16_moe_forward` + graph-safety guard; audible 24 kHz PCM (222–351 KB/turn) |
| Qwen3-ForcedAligner-0.6B (`qwen_aligner`) | 29.9 s word alignment | 0.053 s | 0.050 s | 1.06× | Bit-exact SHA-256 |

### Remaining real models verified end-to-end (warmed medians)

| Model | Workload | Warmed median |
|---|---|---:|
| WeSpeaker ResNet34-LM (`wespeaker`) | 29.9 s speaker embedding | 0.040 s |
| Nemotron-3 Diarization (`nemotron_diar`) | 29.9 s diarization | 0.060 s |
| DepthPro2-L (`depth_pro2`) | 512×512 depth | 0.060 s |
| SAM 3.1 Multiplex (`sam31`) | 512×512 text segmentation | 0.078 s |
| MoGe-3 ViT-g (`moge3`) | 512×512 geometry | 0.184 s |
| Hy-MT2-1.8B (`hymt2`) | Long stochastic chat (`T=0.7`) | 0.359 s |
| MOSS Transcribe-Diarize (`moss`) | 29.9 s diarized ASR | 0.376 s |
| Haru-4B (`haru`) | WS realtime audio turn | 0.440 s |
| Kandinsky ImageSR 2.0 (`kandinsky_imagesr`) | 512×512 → 4× upscale | 0.457 s |
| SR-CorrNet 2-spk (`sr_corrnet`) | 29.9 s 2-speaker separation | 0.597 s |
| Fish Realtime1-Mini Thinker (`fish_realtime`) | Long stochastic chat (`T=0.7`) | 0.682 s |
| AmphionLive-1.0-9B (`amphion_live`) | WS text → Thinker + S2-Pro audio | 6.460 s (Thinker 0.46–0.93 s) |
| Kandinsky3D Texture (`kandinsky3d_tex`) | Native 6-view texture (1 warmed run) | 27.113 s |

### External checkpoint access exclusions

The temporary Nebius VM ran without workstation credentials (`HF_TOKEN` never left the workstation):
- `stable_audio3` (`stabilityai/stable-audio-3-medium`) returned HTTP 401.
- `kandinsky3d_geo` requires gated `facebook/dinov3-vitl16-pretrain-lvd1689m`, which returned HTTP 401.

## Reproduce

```sh
python -m scripts.benchmark_serve_generation --hymt2 /models/Hy-MT2-1.8B --qwen-asr /models/Qwen3-ASR-1.7B
python -m scripts.benchmark_serve_speech qwen_voice /models/qwen_voice --out out/
python -m scripts.benchmark_serve_endpoints cohere_transcribe /models/cohere_transcribe --audio out/qwen_voice-long-17.wav
python -m scripts.benchmark_serve_realtime minicpm_o /models out/qwen_voice-long-17.wav
```

## Phase 1 raw samples in milliseconds (`benchmark_serve_generation.py`)

### hymt2 with 1 input

- Before — 63.77, 63.16, 63.85, 63.61, 62.65, 63.5, 63.84, 62.4, 63.47, 63.84, 63.45, 63.98, 63.57, 62.68, 63.9, 63.97, 63.69, 63.46
- After — 58.82, 58.36, 59.12, 58.53, 58.87, 56.91, 58, 58.12, 58.42, 57.85, 58.57, 59, 58.09, 58.01, 58.37, 58.67, 58.74, 59.02
- Token SHA-256 — `522e4a3dc8af0e59f6a37484e457a899dbb57dba6e84521b9d914393c247d4ed`

### hymt2 with 8 inputs

- Before — 182.88, 183.39, 185.6, 182.67, 196.81, 182.42, 183.51, 182.58, 185.68, 185.44, 189.05, 183.84, 187.31, 185.76, 186.22, 186.07, 183.67, 182.85
- After — 159.93, 150.5, 152.33, 160.12, 151.76, 150.87, 152.25, 151.82, 151.12, 155.14, 155.46, 153.79, 154.7, 152.54, 153.02, 153.94, 153.65, 158.12
- Token SHA-256 — `55ec45e0f5f795e56889ee0a61c9be9c35a79bd795c33451e9bd0cf05f217370`

### qwen_asr with 1 input

- Before — 77.1, 77.94, 74.51, 75.73, 75.4, 78.03, 73.61, 73.92, 75.68, 77.44, 75.44, 76.66, 76.05, 76.19, 74.29, 73.54, 76.81, 76.21
- After — 74.19, 73.87, 74.71, 73.98, 74.61, 73.96, 71.54, 73.57, 73.78, 73.99, 73.42, 71.61, 72.97, 74.39, 73.12, 73.7, 73.83, 73.96
- Token SHA-256 — `95d0ca363f9d5d19117e3c9f4cd62546a84e8b925f4ca06c1d3bdbef3c5d9eaf`

### qwen_asr with 8 inputs

- Before — 590.95, 596.4, 592.43, 592.07, 588.67, 590.35, 591.23, 591.82, 590.91, 597.83, 595.51, 599.47, 602.64, 599.76, 596.8, 596.9, 597.31, 596.62
- After — 191.87, 191.85, 192.38, 192.52, 191.4, 196.86, 191.09, 191.27, 200.79, 194.19, 194.01, 196.17, 193.84, 193.42, 193.12, 194.65, 193.12, 193.59
- Token SHA-256 — `60f01693f8d51d1329a3775382de8a9f1f656d39b38854eb9eac52d87cc4d21d`
