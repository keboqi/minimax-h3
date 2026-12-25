# ZONOS3-Small on RTX PRO 6000

New Soundstage projects use ZONOS3-Small for voice design and speech. GPU-enabled Dubbing defaults to it for transcription and dub generation. Saved engine choices, explicit backend settings and remote URLs take precedence.

The default local backend is native (`h3_app/audio/serving/zonos3_native.py`). H100 and H200 run the Hopper CuTe DSL kernels with vectorized NVFP4 MoE repacking, while a single SM120 GPU with NVFP4 installs the SM120 adapter (`zonos3_sm120.py`). Both paths share offline local snapshot resolution, persistent CuTe/Triton/CUDA ComputeCache directories, cold-reboot library prefetching (`hot_files.json`), zero-page-fault pinned-ring bulk safetensors streaming, and lazy fallback codec-encoder loading when `wave_encoder.safetensors` is present. Other detected local GPU configurations fall back to vLLM-Omni.

On Linux, choose **Native zonos3-serve**, **NVFP4**, model `Zyphra/ZONOS3-Small`, one device and an empty URL in System settings. An explicit vLLM-Omni choice stays active. New single-device SM120 NVFP4 configurations default to the native engine. Startup requires enough free GPU memory for weights, KV pages, graphs and the codec. The 16-stream, 1024-page configuration used about 64 GiB on a 96 GB RTX PRO 6000 Server Edition.

Run `./run_h3.sh --prepare zonos3` to install dependencies and download the native artifact before first use. Keep the Hugging Face cache and `H3_ZONOS3_CACHE` on persistent storage for repeat starts. The native checkpoint lives under `zonos3/` in the official repo and occupies about 41 GiB. The compressed-tensors vLLM checkpoint is separate. The native launcher reuses a complete cached official snapshot. To refresh the snapshot, repeat preparation.

## Maintaining the adapter

The SM120 worker uses the pinned Zyphra server in its own Python environment. It retargets portable CuTe kernels to SM120a, uses Triton for the interleaved NVFP4 experts, DeltaNet prefill and paged attention, and uses PyTorch for dense projections and text sampling. The original audio sampler stays active. The expert kernel decodes W4A16 in registers and keeps activations in BF16. Its per-route implementation favors small batches. Benchmark high concurrency before sizing a deployment.

When updating `ZONOS3_REF`, verify the hooks in `h3_app/audio/serving/zonos3_sm120.py` against upstream and run `.venvs/zonos3-serve/bin/python scripts/check_zonos3_sm120.py` on the GPU. Check `/health`, a speech request and transcription after a cold launch and a cached restart. The native log is `zonos3_serve.log` under `H3_ZONOS3_DATA`.

For a live integration check, set `H3_TEST_ZONOS3_URL` to a disposable native server and run `python -m pytest tests/test_zonos3_native_live.py` in the app environment. The test registers a synthetic narrator on that server and exercises speech, speaker-labeled transcription, translation, chat and dub synthesis. It skips word alignment.
