# ZONOS3-Small on Unified `h3-serve`

New Soundstage projects use ZONOS3-Small for voice design and speech. GPU-enabled Dubbing defaults to it for transcription and dub generation. Saved engine choices, explicit backend settings, and remote URLs take precedence.

The local backend is unified `h3-serve` (`h3_app/serve/models/zonos3.py` + `h3_app/serve/codecs/zac1.py`), running directly in the Studio host's CUDA 13 (`torch==2.11.0+cu130`) Python runtime across SM80–SM120 GPUs (`A100`, `L40S`, `RTX PRO 6000`, `H100`, `H200`, `B200`, `B300`). It shares `h3-serve`'s `mincore(2)` cold-disk prefetcher, `PinnedBulkLoader` H2D DMA safetensors loader, Copy-on-Write `PagedKVPool` + `HybridRecurrentPool`, lockstep CFG twins (`reference_cfg`, `instruction_cfg`, `tag_cfg`), 96×6 distinct-code repetition penalty, `>300 s` windowed ASR/translation, and checkpoint-backed `/sleep` and `/wake_up`.

On Linux GPU hosts, choose **Unified h3-serve**, **NVFP4** (the default), **Q8** for faster sustained generation on GPUs with sufficient VRAM, or **BF16** on higher-VRAM cards, model `Zyphra/ZONOS3-Small`, and an empty URL in System settings. Remote OpenAI-compatible `h3-serve` / `zonos3-serve` endpoints and Zyphra Cloud API endpoints are configured under **Remote URL / Zyphra Cloud API**.

Run `./run_h3.sh --prepare zonos3` to pre-download the official `zonos3/` checkpoint (`lm_dense.safetensors`, `lm_experts_<precision>.safetensors`, `wave_encoder.safetensors`, `refcomp.safetensors`, `codec_decoder.safetensors`, `config.json`, `tokenizer.json`) before first use. Keep the Hugging Face cache and `H3_ZONOS3_CACHE` on persistent storage for instant warm starts.

Keep the loaded safetensors files in place while the runner sleeps. On CUDA, sleep releases weights and wake-up streams them again using the same precision. Cold storage can slow wake-up. If a weight file is missing or changed before sleep, the runner falls back to host memory offload. If it changes during sleep, restore the original file or reload the model.

## Speech behavior

New installations default to NVFP4 on all GPU profiles. When multiple expert files are available, automatic selection prefers NVFP4, then Q8, then BF16. Use a remote server if the GPU cannot fit the weights and inference state. Saved precision choices and `H3_ZONOS3_PRECISION` still apply. Use the same checkpoint, precision, reference WAV, transcript, directions and seed when comparing engines. Compare raw WAV responses before Soundstage mixing.

Speech defaults to pause mode. Set `pauses` to false for the single-exchange layout without pause tags. A pause tag of at least 0.35 seconds enables pause mode. In that mode, label every turn in a dialogue starting with the first speaker. Each turn continues from the preceding audio. References are numbered from 1 in request order. Allow one stream for the main request plus one per active guidance scale above 1.

Provide `language` for spoken-form normalization through `zyphra-textnorm==0.3.2`. Omit it or use `auto` to leave numbers as written. Voice Design uses the supplied description directly. Soundstage keeps delivery cues in the spoken text and applies scene effects in the mixer. Optional isolation and alignment-based removal of stray speech remain available.

The speech endpoint accepts up to 16 history entries with `text` and a 1-based `speaker`. History with base64 `audio` additionally requires the official Zyphra codec encoder package and `codec_encoder.safetensors` and `teacher.safetensors` beside the decoder. The normal H3 download omits these optional files. Ordinary voice cloning uses the bundled WaveEncoder.

## Startup and generation timing

With CUDA graphs enabled, the runner captures each decode batch size on first use after prefill. A new size, KV storage replacement, or wake-up can add latency to the next request. A capture failure logs a warning and switches to eager decoding. For latency-sensitive deployments, warm up with the guidance settings used in production.

These measurements compare baseline `da3b083c` with on-demand capture, packed decode inputs and device-resident repetition history. Times are seconds on single-GPU Nebius VMs with PyTorch 2.11.0+cu130 and Triton 3.6.0. The weights were in the OS page cache. Each reported startup measurement used a fresh Triton cache and a synchronized timer starting just before `Zonos3SmallRunner.load`. The first clip column includes loading. Warm times are medians of 12 subsequent requests per configuration across three processes.

| GPU | Precision | Load before → after | Through first clip before → after | Warm clip before → after |
| --- | --- | ---: | ---: | ---: |
| RTX PRO 6000 | Q8 | 6.46 → 1.87 | 8.39 → 7.18 | 1.268 → 1.159 |
| RTX PRO 6000 | NVFP4 | 5.67 → 1.46 | 7.53 → 6.74 | 1.390 → 1.302 |
| H200 | Q8 | 6.36 → 2.16 | 8.39 → 7.49 | 1.090 → 1.042 |
| H200 | NVFP4 | 5.45 → 1.50 | 7.80 → 7.03 | 1.431 → 1.381 |

The workload was one `synthesize_wav_samples` request at a time with no reference voices, instruction CFG 2, seed 123 and a 60-frame cap (4 seconds). Each GPU and precision reproduced its own baseline waveform hash. These measurements exclude downloads, HTTP overhead and audio mixing. Startup samples are single runs and can vary.

Q8 generated repeated clips faster on both GPUs. NVFP4 reduced peak PyTorch allocation from about 62.6 GiB to 38.3 GiB.

### Q8 sleep on RTX PRO 6000

With the checkpoint in the OS page cache, three cycles took 0.170–0.173 seconds to sleep and 1.71–1.77 seconds to wake. The earlier pinned-memory path took 71.62 seconds to sleep and 1.18 seconds to wake on the same GPU model. PyTorch allocated less than 0.06 GiB during sleep. The first four-second clip after each wake took another 1.43–1.45 seconds and matched the original waveform hash.

### Concurrent NVFP4 generation on RTX PRO 6000

The runner had 16 stream slots. Each simultaneous request used two slots with instruction guidance and a distinct seed. Each row reports medians of three timed batches after a warm-up batch at that concurrency. Throughput is total audio duration divided by elapsed wall time.

With burst-wave admission (`idle_batch_wait_s`), CPU-only prompt assembly, batched audio sampling, fused Triton `_mix_norm`, and vectorized NVFP4 MoE decode/reduction kernels, all concurrent bursts stayed intact (`{1: 69}`, `{2: 69}`, `{4: 69}`, `{8: 69}`) with deterministic hashes within each concurrency:

| Requests | Audio per batch | Batch time (before → after) | Aggregate throughput (before → after) | Peak PyTorch allocation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 s | 1.32 s → 0.844 s | 3.04× → 4.74× real time | 38.72 GiB |
| 2 | 8 s | 1.87 s → 1.088 s | 4.27× → 7.35× real time | 38.73 GiB |
| 4 | 16 s | 3.75 s → 1.617 s | 4.27× → 9.90× real time | 38.75 GiB |
| 8 | 32 s | 5.84 s → 2.553 s | 5.48× → 12.54× real time | 38.79 GiB |

### Drama 3 NVFP4 vs ZONOS3-Small NVFP4 on RTX PRO 6000

Measured on the same RTX PRO 6000 VM (`PyTorch 2.11.0+cu130`, `Triton 3.6.0`) with the same narration prompt and a 4-second cap (`max_new_tokens=86` @ 21.53 Hz for `dangvansam/drama-3-nvfp4` with `max_streams=16`, `max_new_tokens=60` @ 15 Hz with instruction CFG 2 for `Zyphra/ZONOS3-Small` with `max_streams=32`). Drama 3 uses one stream per request (no CFG twin) and benefits from the same NVFP4 MoE kernel optimization (`0.934 s → 0.791 s` at `n=1`, `2.622 s → 1.642 s` at `n=8`, `4.331 s → 2.543 s` at `n=16`):

| Requests | ZONOS3-Small NVFP4 (CFG 2, 32 slots) | Drama 3 NVFP4 (16 slots) | ZONOS3 Peak VRAM | Drama 3 Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 1 (4 s) | 0.826 s (4.84×) | 0.791 s (5.05×) | 39.60 GiB | 26.46 GiB |
| 2 (8 s) | 1.069 s (7.48×) | 0.964 s (8.28×) | 39.61 GiB | 26.47 GiB |
| 4 (16 s) | 1.544 s (10.37×) | 1.200 s (13.31×) | 39.62 GiB | 26.48 GiB |
| 8 (32 s) | 2.564 s (12.48×) | 1.642 s (19.46×) | 39.66 GiB | 26.52 GiB |
| 16 (64 s) | 4.474 s (14.30×) | 2.543 s (25.13×) | 39.74 GiB | 26.59 GiB |

Warm-cache model load took 1.35 s for ZONOS3-Small NVFP4 (lazy graph capture) versus 4.65–4.84 s for Drama 3 NVFP4 (upfront graph capture). Use a single request at a time for strict seed-to-seed reproducibility comparisons across concurrencies.

## Verification

Run `python -m pytest tests/test_zonos3_prompt_parity.py tests/test_h3_serve_stage3.py -k zonos3`. For the optional upstream comparisons put the [official source checkout](https://github.com/Zyphra/ZONOS3-Small/tree/1b24d6cd63e5d6dc9cf3f7a8475d84a6b1a5b05c) on `PYTHONPATH`. These tests check token layouts with a shared tokenizer and synthetic expert arithmetic. They do not establish end-to-end acoustic parity.

For a live integration check, set `H3_TEST_ZONOS3_URL` and run `python -m pytest tests/test_zonos3_native_live.py`.
