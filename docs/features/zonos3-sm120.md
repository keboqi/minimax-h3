# ZONOS3-Small on Unified `h3-serve`

New Soundstage projects use ZONOS3-Small for voice design and speech. GPU-enabled Dubbing defaults to it for transcription and dub generation. Saved engine choices, explicit backend settings, and remote URLs take precedence.

The local backend is unified `h3-serve` (`h3_app/serve/models/zonos3.py` + `h3_app/serve/codecs/zac1.py`), running directly in the Studio host's CUDA 13 (`torch==2.11.0+cu130`) Python runtime across SM80–SM120 GPUs (`A100`, `L40S`, `RTX PRO 6000`, `H100`, `H200`, `B200`, `B300`). It shares `h3-serve`'s `mincore(2)` cold-disk prefetcher, `PinnedBulkLoader` H2D DMA safetensors loader, Copy-on-Write `PagedKVPool` + `HybridRecurrentPool`, lockstep CFG twins (`reference_cfg`, `instruction_cfg`, `tag_cfg`), 96×6 distinct-code repetition penalty, `>300 s` windowed ASR/translation, and `<0.5 s` pinned-host-RAM `/sleep` and `/wake_up`.

On Linux GPU hosts, choose **Unified h3-serve**, **Q8** (the default, about 66 GiB for weights), **NVFP4** for smaller cards, or **BF16** on higher-VRAM cards, model `Zyphra/ZONOS3-Small`, and an empty URL in System settings. Remote OpenAI-compatible `h3-serve` / `zonos3-serve` endpoints and Zyphra Cloud API endpoints are configured under **Remote URL / Zyphra Cloud API**.

Run `./run_h3.sh --prepare zonos3` to pre-download the official `zonos3/` checkpoint (`lm_dense.safetensors`, `lm_experts_<precision>.safetensors`, `wave_encoder.safetensors`, `refcomp.safetensors`, `codec_decoder.safetensors`, `config.json`, `tokenizer.json`) before first use. Keep the Hugging Face cache and `H3_ZONOS3_CACHE` on persistent storage for instant warm starts.

## Speech behavior

New installations default to Q8 except on the L4 and L40S profiles, which retain NVFP4. Use a remote server if the GPU cannot fit the weights and inference state. Saved precision choices and `H3_ZONOS3_PRECISION` still apply. Use the same checkpoint, precision, reference WAV, transcript, directions and seed when comparing engines. Compare raw WAV responses before Soundstage mixing.

Speech defaults to pause mode. Set `pauses` to false for the single-exchange layout without pause tags. A pause tag of at least 0.35 seconds enables pause mode. In that mode, label every turn in a dialogue starting with the first speaker. Each turn continues from the preceding audio. References are numbered from 1 in request order. Allow one stream for the main request plus one per active guidance scale above 1.

Provide `language` for spoken-form normalization through `zyphra-textnorm==0.3.2`. Omit it or use `auto` to leave numbers as written. Voice Design uses the supplied description directly. Soundstage keeps delivery cues in the spoken text and applies scene effects in the mixer. Optional isolation and alignment-based removal of stray speech remain available.

The speech endpoint accepts up to 16 history entries with `text` and a 1-based `speaker`. History with base64 `audio` additionally requires the official Zyphra codec encoder package and `codec_encoder.safetensors` and `teacher.safetensors` beside the decoder. The normal H3 download omits these optional files. Ordinary voice cloning uses the bundled WaveEncoder.

## Verification

Run `python -m pytest tests/test_zonos3_prompt_parity.py tests/test_h3_serve_stage3.py -k zonos3`. For the optional upstream comparisons put the [official source checkout](https://github.com/Zyphra/ZONOS3-Small/tree/1b24d6cd63e5d6dc9cf3f7a8475d84a6b1a5b05c) on `PYTHONPATH`. These tests check token layouts with a shared tokenizer and synthetic expert arithmetic. They do not establish end-to-end acoustic parity.

For a live integration check, set `H3_TEST_ZONOS3_URL` and run `python -m pytest tests/test_zonos3_native_live.py`.
