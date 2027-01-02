# Smear on RTX PRO 6000

Keep FFmpeg installed. Pilot smear-probe for the two JSON queries in
[h3_app/media_tools.py](../h3_app/media_tools.py) and Smear for the single-clip,
no-subtitle copy branch in [Storyboard export](../h3_app/storyboard/service.py).
Restrict an initial rollout to tested formats and fall back on errors or missing
fields. Before enabling by default, compare rotated phone video, variable frame
rates, edit lists, multiple tracks, missing tags and longer production files.
A successful exit alone cannot detect plausible but incorrect metadata.

## Measurements

Median wall time in milliseconds, lower is better. The first column of times
uses FFmpeg or ffprobe directly. The second uses Smear or smear-probe with
default routing. Each pair ran once to warm up and log routing with SMEAR_SAY=1,
then five times with alternating order. Differences on delegated rows reflect
run variation and wrapper overhead. All commands include process startup.
The [raw results](smear-rtx6000.jsonl) contain every timing and the last output
checks from each pair.

| Case | Direct ms | Smear ms | Executed by | Checks match |
|---|---:|---:|---|---|
| remake_color | 198.7 | 203.4 | FFmpeg | Yes |
| remake_frame | 185.0 | 30.5 | Native 6.1× | No |
| remake_strip | 215.7 | 221.0 | FFmpeg | Yes |
| story_thumb | 244.0 | 248.2 | FFmpeg | Yes |
| story_copy | 57.7 | 4.2 | Native 13.8× | Yes |
| dub_pcm | 75.1 | 20.4 | Native 3.7× | No |
| asr | 176.3 | 20.8 | Native 8.5× | No |
| tempo | 133.2 | 149.1 | FFmpeg | Yes |
| mp3 | 844.6 | 761.7 | FFmpeg | Yes |
| decode | 139.9 | 10.8 | Native 13.0× | No |
| nvenc | 1122.7 | 1131.1 | FFmpeg | Yes |
| burn | 1136.4 | 1136.5 | FFmpeg | Yes |
| scale_x264 | 737.7 | 727.9 | FFmpeg | Yes |
| duration | 38.4 | 1.7 | Native 22.5× | Yes |
| video | 45.1 | 2.5 | Native 18.1× | Yes |

## What changes

- The remux saved about 54 ms. Both files had moov before mdat, matching
  packet payload hashes and timestamps, decoded stream hashes and selected
  stream metadata. Probe results matched as parsed JSON.
- [Remake](../h3_app/remake/media.py) normally supplies a color filter.
  Smear delegated that command, the tiled strip and the
  [Storyboard thumbnail](../h3_app/storyboard/clip.py). The unfiltered PNG
  had identical RGB samples but lost BT.709 transfer and primaries tags.
- [Dubbing](../h3_app/dubbing/pipeline.py) AAC extraction added one stereo
  sample frame at 44.1 kHz. The 16 kHz ASR downsample preserved length but
  had RMS error 123.76 against signal RMS 1563.33 on synthetic noise.
  Test real speech and transcription accuracy before switching. MP3 decoding
  in [audio PCM](../h3_app/audio/pcm.py) preserved length with RMS error
  0.061 in signed 16-bit units. Keep FFmpeg where exact samples matter.
- [Soundstage](../h3_app/soundstage/visuals.py) MJPEG input with and without
  ASS burn-in went to FFmpeg because Smear rejected the NVENC -cq option.
  The scaled x264 case isolates a subset of Storyboard conform work.
  It also delegated, as did tempo changes and MP3 export. No native GPU
  speedup was demonstrated. The H3Acceleration PyAV encoder is separate
  from CLI dispatch.
- Multi-clip filter graphs, HDR conversion, scene detection, interpolation,
  complex audio mixes and subtitle muxing remain unverified. Keep their
  existing implementations. These short-file results do not measure
  end-to-end application latency or predict large-file throughput.

## Reproduce

On Ubuntu 24.04 with Python 3.12, FFmpeg 6.1.1-3ubuntu5 and
[Smear v0.1.0](https://github.com/alecharmon/smear/releases/tag/v0.1.0)
on PATH, run `python3 scripts/benchmark_smear.py > results.jsonl`.
The Linux x86-64 archive SHA-256 was
`0a4447f9ce416a08e56fd7d7bf7e5f71f4d4000358f03e226e076ddd1c2b1ad2`.
The Nebius eu-south1 host had 24 vCPUs (Xeon 6776P), one RTX PRO 6000
Blackwell Server Edition and driver 580.196.07. Inputs are generated in
a temporary directory, including a 6 s 720p24 limited-range BT.709 H.264/AAC
clip and 30 s of seeded stereo noise. The MJPEG pipe uses a redirected
file to exclude frame generation. WAV errors compare overlapping interleaved
samples. Routing comes from the warm-up diagnostic. See
[Smear's routing guide](https://github.com/alecharmon/smear/blob/main/docs/dropin.md).
