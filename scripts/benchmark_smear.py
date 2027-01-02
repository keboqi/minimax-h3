"""Run in a scratch directory with Smear v0.1.0 and FFmpeg on PATH."""

from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import tempfile
import time

COMMON = "-y -hide_banner -loglevel error"
CASES = {
    "remake_color": "-y -v error -ss 3.125 -i in.mp4 -vf scale=iw:ih:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24 -frames:v 1 out.png",
    "remake_frame": "-y -v error -ss 3.125 -i in.mp4 -frames:v 1 out.png",
    "remake_strip": "-y -v error -ss 1.000 -t 4.000 -i in.mp4 -vf fps=2.000000,scale=-2:72:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=tv:out_color_matrix=bt601:out_range=pc,tile=8x1 -frames:v 1 -q:v 5 out.jpg",
    "story_thumb": COMMON
    + """ -ss 3.125 -i in.mp4 -map 0:v:0 -frames:v 1 -vf "scale='min(640,iw)':-2:flags=lanczos+accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=tv:out_color_matrix=bt601:out_range=pc" -q:v 3 out.jpg""",
    "story_copy": COMMON
    + " -i in.mp4 -map 0:v:0 -map 0:a:0 -c:v copy -c:a copy -movflags +faststart out.mp4",
    "dub_pcm": COMMON + " -i in.mp4 -vn -ac 2 -ar 44100 -c:a pcm_s16le out.wav",
    "asr": COMMON + " -i in.wav -ac 1 -ar 16000 -c:a pcm_s16le out.wav",
    "tempo": COMMON + " -i in.wav -af atempo=1.100000 -ar 44100 -ac 1 out.wav",
    "mp3": COMMON + " -i in.wav -c:a libmp3lame -b:a 256k -f mp3 out.mp3",
    "decode": COMMON + " -i in.mp3 -ac 2 -ar 44100 -f wav out.wav",
}

PIPE = "-nostdin -y -v error -f image2pipe -framerate 24 -c:v mjpeg -i pipe:0 -i track.wav -map 0:v:0 -map 1:a:0 "
ENC = "-c:v h264_nvenc -preset p4 -cq 20 -pix_fmt yuv420p -c:a aac -b:a 256k -movflags +faststart out.mp4"
CASES.update(
    {
        "nvenc": PIPE + ENC,
        "burn": PIPE + "-vf ass=subtitles.ass " + ENC,
        "scale_x264": COMMON
        + " -i in.mp4 -vf scale=640:360 -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart out.mp4",
        "duration": "-v error -show_entries format=duration -of json in.mp3",
        "video": "-v error -show_entries stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt,color_space,color_transfer,color_primaries,color_range:stream_side_data=rotation:format=duration -of json in.mp4",
    }
)


def fixtures():
    for spec in [
        "-f lavfi -i testsrc2=size=1280x720:rate=24 -f lavfi -i sine=frequency=473:sample_rate=48000 -t 6 -c:v libx264 -preset fast -g 48 -colorspace bt709 -color_range tv -color_trc bt709 -color_primaries bt709 -ac 2 -c:a aac in.mp4",
        "-f lavfi -i anoisesrc=d=30:r=44100:seed=43:a=0.2 -ac 2 in.wav",
        "-i in.wav -b:a 256k in.mp3",
        "-i in.wav -t 6 track.wav",
        "-i in.mp4 -an -q:v 3 -f mjpeg frames.mjpg",
        "-i test.srt subtitles.ass",
    ]:
        subprocess.run(
            ["ffmpeg", "-v", "error", *shlex.split(spec)], check=True, timeout=60
        )


def inspect_output(path):
    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,duration,color_space,color_range,color_transfer,color_primaries,nb_frames,sample_rate,channels,start_time",
            "-of",
            "json",
            path,
        ]
    )
    hashes = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-map",
            "0",
            "-f",
            "streamhash",
            "-",
        ]
    )
    data = path.read_bytes() if path.suffix == ".mp4" else b""
    checks = dict(metadata=json.loads(info), decoded=hashes.decode().strip())
    if data:
        checks["faststart"] = 0 < data.find(b"moov") < data.find(b"mdat")
        packets = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_packets",
                "-show_data_hash",
                "sha256",
                "-show_entries",
                "packet=stream_index,pts_time,dts_time,duration_time,data_hash",
                "-of",
                "csv",
                path,
            ]
        )
        checks["packets"] = hashlib.sha256(packets).hexdigest()
    return checks


def benchmark(name, spec):
    probe = name in ("video", "duration")
    pair = ["ffprobe", "smear-probe"] if probe else ["ffmpeg", "smear"]
    args = shlex.split(spec)
    times = {key: [] for key in pair}
    results = {}
    audio = {}
    for i in range(6):
        for tool in pair[:: 1 if i % 2 else -1]:
            if not probe:
                Path(args[-1]).unlink(missing_ok=True)
            env = dict(os.environ)
            if not i:
                env["SMEAR_SAY"] = "1"
            with open("frames.mjpg" if "pipe:0" in args else os.devnull, "rb") as src:
                start = time.perf_counter()
                p = subprocess.run(
                    [tool, *args], stdin=src, capture_output=True, env=env, timeout=60
                )
                ms = round((time.perf_counter() - start) * 1000, 3)
            if not i and tool == pair[1]:
                route = p.stderr.decode(errors="replace").strip()[-300:]
            if p.returncode:
                raise RuntimeError(tool + str(p.stderr[-300:]))
            if i:
                times[tool].append(ms)
            if i == 5:
                results[tool] = (
                    json.loads(p.stdout) if probe else inspect_output(Path(args[-1]))
                )
                if not probe and args[-1].endswith(".wav"):
                    audio[tool] = subprocess.check_output(
                        ["ffmpeg", "-v", "error", "-i", args[-1], "-f", "s16le", "-"]
                    )
    delta = None
    if audio:
        a, b = (array("h", audio[key]) for key in pair)
        n = min(len(a), len(b))
        delta = dict(
            samples=[len(a), len(b)],
            rms=math.sqrt(sum(x * x for x in a) / len(a)),
            error_rms=math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / n),
        )
    medians = [statistics.median(times[k]) for k in pair]
    same = results[pair[0]] == results[pair[1]]
    return dict(
        name=name,
        route=route,
        ms=times,
        medians=medians,
        equal=same,
        pcm=delta,
        outputs=results,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        os.environ.pop("SMEAR_SAY", None)
        os.environ["SMEAR_USE"] = "best"
        Path("test.srt").write_text("1\n00:00:01,000 --> 00:00:04,000\nCaption\n")
        fixtures()
        for case, command in CASES.items():
            try:
                row = benchmark(case, command)
            except Exception as exc:
                row = dict(name=case, error=str(exc))
            print(json.dumps(row), flush=True)
