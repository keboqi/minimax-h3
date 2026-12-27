# ZONOS3-Small on Unified `h3-serve`

New Soundstage projects use ZONOS3-Small for voice design and speech. GPU-enabled Dubbing defaults to it for transcription and dub generation. Saved engine choices, explicit backend settings, and remote URLs take precedence.

The local backend is unified `h3-serve` (`h3_app/serve/models/zonos3.py` + `h3_app/serve/codecs/zac1.py`), running directly in the Studio host's CUDA 13 (`torch==2.11.0+cu130`) Python runtime across SM80–SM120 GPUs (`A100`, `L40S`, `RTX PRO 6000`, `H100`, `H200`, `B200`, `B300`). It shares `h3-serve`'s `mincore(2)` cold-disk prefetcher, `PinnedBulkLoader` H2D DMA safetensors loader, Copy-on-Write `PagedKVPool` + `HybridRecurrentPool`, lockstep CFG twins (`reference_cfg`, `instruction_cfg`, `tag_cfg`), 96×6 distinct-code repetition penalty, `>300 s` windowed ASR/translation, and `<0.5 s` pinned-host-RAM `/sleep` and `/wake_up`.

On Linux GPU hosts, choose **Unified h3-serve**, **NVFP4** (or **Q8** / **BF16** on higher-VRAM cards), model `Zyphra/ZONOS3-Small`, and an empty URL in System settings. Remote OpenAI-compatible `h3-serve` / `zonos3-serve` endpoints and Zyphra Cloud API endpoints are configured under **Remote URL / Zyphra Cloud API**.

Run `./run_h3.sh --prepare zonos3` to pre-download the official `zonos3/` checkpoint (`lm_dense.safetensors`, `lm_experts_<precision>.safetensors`, `wave_encoder.safetensors`, `refcomp.safetensors`, `codec_decoder.safetensors`, `config.json`, `tokenizer.json`) before first use. Keep the Hugging Face cache and `H3_ZONOS3_CACHE` on persistent storage for instant warm starts.

For a live integration check against a running `h3-serve` or remote ZONOS3-Small endpoint, set `H3_TEST_ZONOS3_URL` and run `python -m pytest tests/test_zonos3_native_live.py`. For bit-exact offline unit verification of `Zonos3SmallRunner` and ZAC-1 codec blocks, run `python -m pytest tests/test_h3_serve_stage3.py`.
