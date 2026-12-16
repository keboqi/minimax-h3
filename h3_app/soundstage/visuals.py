"""Plan illustrated shots on the finished mix, manage stills/plans on disk, and render video."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
from itertools import count
import json
from pathlib import Path
from shutil import copyfile, copytree
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import Callable
from uuid import uuid4

from h3_app.soundstage.visual_styles import DEFAULT_STYLE, STYLE_PRESETS, reference_direction
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled, check_cancelled
from h3_app.processes import run_process


FPS = 24
VIDEO_SIZES = {"landscape": (1280, 720), "portrait": (720, 1280)}
EXPORT_RESOLUTIONS = ("720p", "1080p")
VIDEO_SIZES_BY_RESOLUTION = {
    "720p": {"landscape": (1280, 720), "portrait": (720, 1280)},
    "1080p": {"landscape": (1920, 1080), "portrait": (1080, 1920)},
}
EXPORT_STOPPED: ContextVar[Callable[[], bool] | None] = ContextVar("soundstage_export_stopped", default=None)
TRANSITIONS = ("cut", "dissolve", "depth_dissolve", "rack_dissolve", "whip_pan")
TRANSITION_LABELS = {
    "cut": "Cut",
    "dissolve": "Dissolve",
    "depth_dissolve": "Depth dissolve",
    "rack_dissolve": "Rack dissolve",
    "whip_pan": "Whip pan",
}
TRANSITION_FADE_FRAMES = {
    "cut": 0,
    "dissolve": 12,
    "depth_dissolve": 16,
    "rack_dissolve": 16,
    "whip_pan": 10,
}


def normalize_transition(value) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = "_".join(value.strip().lower().replace("-", "_").split())
    return cleaned if cleaned in TRANSITIONS else None


def resolution_of(value) -> str:
    return value if value in EXPORT_RESOLUTIONS else "720p"


def video_size_for(orientation, resolution="720p") -> tuple[int, int]:
    return VIDEO_SIZES_BY_RESOLUTION[resolution_of(resolution)][orientation_of(orientation)]


def _check_export_cancelled() -> None:
    check_cancelled()
    stopped = EXPORT_STOPPED.get()
    if stopped is not None and stopped():
        raise JobCancelled("Video export interrupted.")


@dataclass(frozen=True)
class Shot:
    first: int
    frames: int
    dissolve: bool
    prompt: str
    beat: str = ""
    references: tuple[str, ...] = ()
    # The scene text with a slot after each subject's name, ⟦key⟧, where an edit puts that subject's
    # reference tag (<image2>, <Picture 2>...) so the model knows which input is which person.
    tagged: str = ""
    id: str = ""  # Stable across timing changes and wording corrections.
    transition: str = ""  # Canonical transition ID ("cut", "dissolve", "depth_dissolve", "rack_dissolve", "whip_pan").
    mode: str = "image"  # Visual mode: "image" (Image + VFX), "motion" (HyperFrame), or "hybrid".
    hyperframe: dict | None = field(default=None, hash=False)
    video: dict | None = field(default=None, hash=False)


def shot_transition(shot: Shot) -> str:
    if not shot.dissolve:
        return "cut"
    norm = normalize_transition(shot.transition)
    return norm if norm and norm != "cut" else "dissolve"


def still_transition(item: dict) -> str:
    if not item.get("dissolve"):
        return "cut"
    norm = normalize_transition(item.get("transition"))
    return norm if norm and norm != "cut" else "dissolve"


def orientation_of(value):
    """A known frame (``landscape`` or ``portrait``); anything else is the original landscape."""
    from h3_app.soundstage.visual_plan import ORIENTATIONS

    return value if value in ORIENTATIONS else "landscape"


def _encode(arguments, cwd=None):
    _check_export_cancelled()
    result = run_process(["ffmpeg", "-nostdin", "-y", "-v", "error", *arguments],
                         timeout=7200, cwd=cwd, check_cancelled=_check_export_cancelled)
    if result.returncode:
        raise H3Error(f"Illustrated video export failed: {result.stderr.strip()[-600:]}")


def _encode_mjpeg_pipe(batches, soundtrack: Path, output: Path, subtitles: str | None, folder: Path) -> None:
    """Stream composited MJPEG frame batches into a single FFmpeg encode pass (no temp MP4s, no dual x264)."""
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error",
           "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "pipe:0",
           "-i", str(soundtrack), "-map", "0:v:0", "-map", "1:a:0"]
    if subtitles:
        (folder / "subtitles.ass").write_text(subtitles, encoding="utf-8")
        cmd += ["-vf", "ass=subtitles.ass"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(output)]
    timeout = 7200
    deadline = time.monotonic() + timeout

    def check():
        _check_export_cancelled()
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(cmd, timeout)

    def feed(source):
        if isinstance(source, (bytes, bytearray, memoryview)):
            proc.stdin.write(source)
        elif isinstance(source, (str, Path)):
            with Path(source).open("rb") as stream:
                while chunk := stream.read(1 << 20):
                    proc.stdin.write(chunk)
        else:
            for chunk in source:
                proc.stdin.write(chunk)
        proc.stdin.flush()

    def failure(log):
        end = log.seek(0, 2)
        log.seek(max(0, end - 4096))
        detail = log.read().decode("utf-8", errors="replace").strip()
        return H3Error(f"Illustrated video export failed: {detail[-600:] or 'FFmpeg closed its input'}")

    with (folder / "ffmpeg.log").open("w+b") as log, ThreadPoolExecutor(max_workers=1) as writer:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log, cwd=folder)
        try:
            for file_path, _frames in batches:
                check()
                batch = writer.submit(feed, file_path)
                while not wait([batch], timeout=0.1).done:
                    check()
                batch.result()
            # Every feed is complete, so closing stdin only signals EOF.
            check()
            proc.stdin.close()
            while proc.poll() is None:
                check()
                time.sleep(0.1)
            _check_export_cancelled()
            if proc.returncode:
                raise failure(log)
        except BrokenPipeError as exc:
            raise failure(log) from exc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            try:
                proc.stdin.close()
            except OSError:
                pass


def render_video(audio, shots, images, output_dir, subtitles: str | None = None, size=(1280, 720),
                 *, frame_batches=None, soundtrack=None):
    """Encode stills or batches of composited JPEG frames, then mux the uninterrupted mix.

    ``frame_batches`` produces (JPEG stream, frame count) pairs in the temporary workspace.
    ``subtitles``, an ASS script (``h3_app.burned_subtitles``), is burned in over the joined
    shots in one pass for piped effect frames or over concatenated still segments.
    """
    width, height = (int(side) for side in size)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audio = Path(audio).resolve()  # the final step runs in the work folder
    soundtrack = Path(soundtrack).resolve() if soundtrack else audio
    # Scale the still once, then repeat that frame until the shot ends.
    canvas = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
              f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,tpad=stop_mode=clone:stop=-1")
    with TemporaryDirectory(dir=output_dir, prefix=".illustrated-") as temp, ExitStack() as stack:
        folder = Path(temp)
        partial = folder / "video.mp4"
        if frame_batches is not None:
            batches = frame_batches(folder)
            stack.callback(batches.close)
            _encode_mjpeg_pipe(batches, soundtrack, partial, subtitles, folder)
        else:
            entries = []
            for i, (args, frames) in enumerate(_still_segments(shots, images, canvas)):
                segment = folder / f"segment-{i}.mp4"
                _encode([*args, "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-preset", "veryfast", str(segment)])
                entries.append(f"file '{segment.name}'")
            playlist = folder / "shots.txt"
            playlist.write_text("\n".join(entries), encoding="ascii")
            video = ["-c:v", "copy"]
            if subtitles:
                # Named relative to the working folder: a Windows drive colon would break the filter's syntax.
                (folder / "subtitles.ass").write_text(subtitles, encoding="utf-8")
                video = ["-vf", "ass=subtitles.ass", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast"]
            _encode(["-f", "concat", "-i", playlist.name, "-i", str(soundtrack), "-map", "0:v:0", "-map", "1:a:0",
                     *video, "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(partial)], cwd=folder)
        output = output_dir / f"{audio.stem}_illustrated_{uuid4().hex[:8]}.mp4"
        _check_export_cancelled()
        partial.replace(output)
    return output


_FFMPEG_XFADE_BY_TRANSITION = {
    "depth_dissolve": "smoothup",
    "whip_pan": "slideleft",
}


def _still_segments(shots, images, canvas):
    still_input = ["-framerate", str(FPS), "-i"]
    for i, (shot, image) in enumerate(zip(shots, images, strict=True)):
        args = [*still_input, str(image)]
        if shot.dissolve and shot.frames > 1:
            # The first frame belongs to the outgoing still. Leave a full incoming frame.
            mode = shot_transition(shot)
            fade_frames = TRANSITION_FADE_FRAMES.get(mode, 12)
            seconds = min(fade_frames, shot.frames - 1) / FPS
            xfade_mode = _FFMPEG_XFADE_BY_TRANSITION.get(mode)
            xfade_opts = f"transition={xfade_mode}:" if xfade_mode else ""
            args += [*still_input, str(images[i - 1]), "-filter_complex_threads", "1", "-filter_complex",
                     f"[1:v]{canvas}[prev];[0:v]{canvas}[next];"
                     f"[prev][next]xfade={xfade_opts}duration={seconds}:offset=0"]
        else:
            args += ["-vf", canvas]
        yield args, shot.frames


def plan_path(audio):
    """The shot plan saved beside a Sound Stage mix."""
    audio = Path(audio)
    return audio.with_name(f".{audio.stem}.visual_plan.json")


def write_plan(audio, style, limit, plan):
    """Save the plan with the art direction chosen when it was made, which only an older plan's own
    planner-written style depends on, and the Minimum shots it was made for."""
    path = plan_path(audio)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"style": style, "limit": int(limit), "plan": plan}, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def plan_satisfies_limit(saved, limit=None) -> bool:
    """True when ``saved`` was made for ``limit`` or already holds at least ``limit`` shots."""
    if limit is None:
        return True
    target = int(limit)
    if saved.get("limit") == target:
        return True
    shots = (saved.get("plan") or {}).get("shots")
    return isinstance(shots, list) and len(shots) >= target


def read_plan(audio, limit=None):
    """The plan saved with this mix, or None; with ``limit``, any plan meeting that Minimum shots.
    The art direction and frame are added when drawing, so any of them use the same plan."""
    try:
        saved = json.loads(plan_path(audio).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or not isinstance(saved.get("plan"), dict):
        return None
    if not plan_satisfies_limit(saved, limit):
        return None
    return saved


# The newest planning run per mix. A run only saves its plan while it is still the newest, so a slow
# writer's late reply never replaces a plan made or pasted after that run started.
_PLAN_RUNS: dict[str, int] = {}
_PLAN_LOCK = Lock()
_RUN_IDS = count(1)


def claim_plan(audio):
    """Start a planning run for this mix; runs started before it can no longer save."""
    with _PLAN_LOCK:
        run = next(_RUN_IDS)
        _PLAN_RUNS[str(Path(audio))] = run
    return run


def save_plan(audio, style, limit, plan, run):
    """Save a run's plan unless a newer run started since; True when it was saved."""
    with _PLAN_LOCK:
        if _PLAN_RUNS.get(str(Path(audio))) != run:
            return False
        write_plan(audio, style, limit, plan)
        return True


STILLS_RECORD = "stills.json"
STILLS_QUALITY = 92  # JPEG quality of the web copies: close to the drawn image, a fraction of its size.
STILL_METADATA_FIELDS = ("draft", "characters", "matching", "portrait_versions", "portrait_stale")


def stills_dir(audio, root):
    """Where a mix's stills are kept: under ``root``'s ``.soundstage`` folder, which Media leaves alone."""
    return Path(root) / ".soundstage" / "stills" / Path(audio).stem


def prompt_key(prompt):
    """A short fingerprint of a portrait prompt: a kept portrait is reused while its prompt is unchanged."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def portrait_version(path):
    """Identity of the pixels, independent of PNG metadata or re-encoding."""
    from PIL import Image

    with Image.open(path) as image:
        pixels = image.convert("RGBA")
        return hashlib.sha256(str(pixels.size).encode() + pixels.tobytes()).hexdigest()[:16]


def _keep_portraits(folder, portraits):
    """Publish immutable portraits, preserving existing names while their pixels match."""
    from PIL import Image

    kept = {}
    for key, (image, fingerprint) in (portraits or {}).items():
        image = Path(image)
        version = portrait_version(image)
        name = f"portrait-{fingerprint}-{version}.png"
        if image.name.startswith("portrait-") and image.suffix.lower() == ".png":
            target = folder / image.name
            if image.resolve() == target.resolve() or not target.exists() or portrait_version(target) == version:
                name = image.name
        target = folder / name
        if not target.exists():
            with Image.open(image) as picture:
                picture.save(target, "PNG")
        kept[key] = {"image": name, "prompt": fingerprint, "version": version}
    return kept


def still_metadata(item, *, folder=None, previous_versions=None):
    """Keep drawing provenance through checkpoints, partial redraws and mix retiming."""
    extra = {key: item[key] for key in STILL_METADATA_FIELDS if item.get(key) is not None}
    if folder is not None and extra.get("draft"):
        extra["draft"] = str(folder / extra["draft"])
    if previous_versions is not None and "portrait_versions" not in extra:
        extra["portrait_versions"] = {name: previous_versions[name] for name in item.get("characters") or []
                                       if name in previous_versions}
    return extra


_still_metadata = still_metadata


def _write_stills_record(folder, record):
    """Replace the stills record in one step, so a reader never sees half of it."""
    temporary = folder / f".{record['revision']}.tmp"
    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    temporary.replace(folder / STILLS_RECORD)
    return folder / STILLS_RECORD


def keep_stills(audio, root, shots, images, details, *, extras=None, total_frames=None, portraits=None,
                orientation="landscape"):
    """Keep a web copy of each drawn image with its shot's time on the mix; returns the stills record."""
    from PIL import Image

    folder = stills_dir(audio, root)
    folder.mkdir(parents=True, exist_ok=True)
    revision = uuid4().hex[:12]
    extras = extras or [{} for _ in shots]
    entries = sorted(zip(shots, images, extras, strict=True), key=lambda entry: entry[0].first)
    records = []
    for index, (shot, image, extra) in enumerate(entries):
        name = f"{revision}-{index + 1:03d}.jpg"
        image = Path(image)
        if image.parent.resolve() == folder.resolve():
            name = image.name  # Reuse immutable web copies while publishing subsequent shots.
        else:
            with Image.open(image) as picture:
                picture.convert("RGB").save(folder / name, "JPEG", quality=STILLS_QUALITY, optimize=True)
        extra = dict(extra)
        if extra.get("draft"):
            draft = Path(extra["draft"])
            if not draft.is_absolute():
                draft = folder / draft
            if draft.is_file():
                draft_name = f"{revision}-{index + 1:03d}-draft.png"
                if draft.parent.resolve() == folder.resolve():
                    draft_name = draft.name
                elif draft.suffix.lower() == ".png":
                    copyfile(draft, folder / draft_name)
                else:
                    with Image.open(draft) as picture:
                        picture.save(folder / draft_name, "PNG")
                extra["draft"] = draft_name
        mode = shot_transition(shot)
        records.append({"first_frame": shot.first, "frames": shot.frames, "dissolve": shot.dissolve,
                        "transition": mode,
                        "beat": shot.beat, "prompt": shot.prompt, "image": name,
                        **({"shot_id": shot.id} if shot.id else {}), **extra})
    kept = _keep_portraits(folder, portraits)
    for item in records:
        versions = item.get("portrait_versions") or {}
        if versions:
            item["portrait_stale"] = any((kept.get(name) or {}).get("version") != version
                                         for name, version in versions.items())
    record = _write_stills_record(folder, {"revision": revision, "source": Path(audio).name, "fps": FPS,
                                           "total_frames": total_frames, "shots": records, "portraits": kept,
                                           "orientation": orientation_of(orientation), "details": details})
    keep = {item["image"] for item in kept.values()}
    keep.update(item["image"] for item in records)
    keep.update(item["draft"] for item in records if item.get("draft"))
    for old in [*folder.glob("*.jpg"), *folder.glob("*.png")]:
        if not old.name.startswith(f"{revision}-") and old.name not in keep:
            old.unlink(missing_ok=True)
    from .effect_cache import SIDECAR_FOLDERS

    active_prefixes = tuple(f"{name}." for name in keep)
    for sub_name in (*SIDECAR_FOLDERS, ".thumbs"):
        directory = folder / sub_name
        if directory.is_dir() and not directory.is_symlink():
            for artifact in directory.iterdir():
                if (
                    artifact.is_file()
                    and not artifact.name.startswith("_")
                    and not artifact.name.startswith(active_prefixes)
                ):
                    artifact.unlink(missing_ok=True)
    return record


def kept_portraits(record, root, audio):
    """The record's portraits as ``{key: (path, prompt fingerprint)}``, those whose file still exists."""
    folder = stills_dir(audio, root)
    found = {}
    for key, item in ((record or {}).get("portraits") or {}).items():
        path = folder / str(item.get("image") or "")
        if item.get("image") and path.is_file():
            found[key] = (path, item.get("prompt"))
    return found


def match_stills(shots, record):
    """Match stable shot identity; only older records may fall back to their clock."""
    items = (record or {}).get("shots") or []
    by_time = {(int(item["first_frame"]), int(item["frames"])): item for item in items}
    legacy = {key: item for key, item in by_time.items() if not item.get("shot_id")}
    by_id = {item["shot_id"]: item for item in items if item.get("shot_id")}
    return [(by_id.get(shot.id) or legacy.get((shot.first, shot.frames))) if shot.id
            else by_time.get((shot.first, shot.frames)) for shot in shots]


def carry_shot_assets(previous_audio, audio, root):
    """Carry HyperFrame bundles and attached shot videos when a mix moves to a new audio file."""
    if not previous_audio or not audio or Path(previous_audio) == Path(audio):
        return
    src_folder = stills_dir(previous_audio, root)
    dst_folder = stills_dir(audio, root)
    for sub in ("hyperframes", "videos"):
        src_sub = src_folder / sub
        if src_sub.is_dir():
            dst_sub = dst_folder / sub
            dst_sub.parent.mkdir(parents=True, exist_ok=True)
            copytree(src_sub, dst_sub, dirs_exist_ok=True)


def _rebound_pairs(record, shots, previous_shots):
    old_shots = previous_shots if previous_shots is not None else shots
    old_items = match_stills(old_shots, record)
    by_id = {shot.id: item for shot, item in zip(old_shots, old_items) if shot.id and item}
    if len(old_shots) == len(shots):
        for old_shot, shot, item in zip(old_shots, shots, old_items):
            if item and not old_shot.id and old_shot.beat == shot.beat:
                by_id.setdefault(shot.id, item)
    pairs = []
    for shot, item in zip(shots, match_stills(shots, record)):
        item = by_id.get(shot.id) or item
        if item is not None:
            pairs.append((shot, item))
    return pairs


def _same_still_clock(record, total, pairs):
    return record.get("total_frames") == total and all(
            (item["first_frame"], item["frames"], bool(item["dissolve"]), still_transition(item), item.get("shot_id", "")) ==
            (shot.first, shot.frames, shot.dissolve, shot_transition(shot), shot.id) for shot, item in pairs)


def project_stills(record, shots, previous_shots):
    """Preview the same shot identity and clock changes as rebind_stills without writing."""
    pairs = _rebound_pairs(record, shots, previous_shots)
    if not pairs:
        return record
    total = shots[-1].first + shots[-1].frames
    if _same_still_clock(record, total, pairs):
        return record
    items = [{**item, "first_frame": shot.first, "frames": shot.frames, "dissolve": shot.dissolve,
              "transition": shot_transition(shot), "beat": shot.beat, "shot_id": shot.id}
             for shot, item in pairs]
    # A render made against the persisted clock is stale until the new clock is published.
    clock = [(item["shot_id"], item["first_frame"], item["frames"], item["transition"]) for item in items]
    digest = hashlib.sha256(json.dumps([record["revision"], total, clock]).encode()).hexdigest()
    return {**record, "shots": items, "total_frames": total, "revision": digest[:12]}


def rebind_stills(audio, root, shots, *, previous_audio=None, previous_shots=None):
    """Move existing drawings to a new clock, including a regenerated mix's new file."""
    previous_audio = previous_audio or audio
    carry_shot_assets(previous_audio, audio, root)
    record = read_stills(previous_audio, root)
    if record is None:
        return
    pairs = _rebound_pairs(record, shots, previous_shots)
    if not pairs:
        return
    total = shots[-1].first + shots[-1].frames
    same = Path(previous_audio) == Path(audio)
    from .effect_cache import SIDECAR_FOLDERS

    if same and _same_still_clock(record, total, pairs):
        return
    folder = stills_dir(previous_audio, root)
    images = [folder / item["image"] for _, item in pairs]
    if not same:
        destination = stills_dir(audio, root)
        destination.mkdir(parents=True, exist_ok=True)
        sidecar_entries = []
        for sub_name in (*SIDECAR_FOLDERS, ".thumbs"):
            src_sub = folder / sub_name
            files = (
                [entry for entry in src_sub.iterdir() if not entry.is_symlink() and entry.is_file()]
                if src_sub.is_dir()
                else []
            )
            if files:
                sidecar_entries.append((files, destination / sub_name))
        for index, image in enumerate(images):
            target = destination / image.name
            copyfile(image, target)
            prefix = f"{image.name}."
            for files, dst_sub in sidecar_entries:
                for sidecar_file in files:
                    if sidecar_file.name.startswith(prefix):
                        dst_sub.mkdir(parents=True, exist_ok=True)
                        copyfile(sidecar_file, dst_sub / sidecar_file.name)
            images[index] = target
    drawings = [Shot(shot.first, shot.frames, shot.dissolve, item.get("prompt", ""),
                     shot.beat, id=shot.id, transition=shot_transition(shot)) for shot, item in pairs]
    extras = [still_metadata(item, folder=folder) for _, item in pairs]
    keep_stills(audio, root, drawings, images, record.get("details") or {},
                extras=extras, total_frames=total, portraits=kept_portraits(record, root, previous_audio),
                orientation=record.get("orientation", "landscape"))


def retime_stills(audio, root, shots):
    """Give each kept still its plan shot's incoming transition, which needs no redrawing."""
    record = read_stills(audio, root)
    if record is None:
        return
    changed = False
    for shot, still in zip(shots, match_stills(shots, record)):
        if still is None:
            continue
        target_mode = shot_transition(shot)
        if bool(still.get("dissolve")) != shot.dissolve or still_transition(still) != target_mode:
            still["dissolve"] = shot.dissolve
            still["transition"] = target_mode
            changed = True
    if changed:
        _write_stills_record(stills_dir(audio, root), {**record, "revision": uuid4().hex[:12]})


def shot_status(shot, still):
    """``drawn``, ``changed`` (drawn from another prompt) or ``todo`` (nothing drawn for its time).

    Pure ``motion`` (HyperFrame) shots do not require a drawn still image and are ready immediately.
    """
    if getattr(shot, "mode", "image") == "motion":
        return "drawn"
    if still is None:
        return "todo"
    return "drawn" if still.get("prompt") == shot.prompt and not still.get("portrait_stale") else "changed"


def read_stills(audio, root):
    """The mix's stills record, or None when it has none or an image is missing."""
    from .effect_cache import dir_file_names

    folder = stills_dir(audio, root)
    try:
        record = json.loads((folder / STILLS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    shots = record.get("shots") if isinstance(record, dict) else None
    if not shots or record.get("source") != Path(audio).name:
        return None
    existing = dir_file_names(folder)
    if not all(str(shot.get("image") or "") in existing for shot in shots):
        return None
    return record


def stills_shots(record):
    """A stills record as the shots and image file names the renderer takes."""
    items = sorted(record["shots"], key=lambda item: int(item["first_frame"]))
    starts = [0, *(int(item["first_frame"]) for item in items[1:])]
    last = int(items[-1]["first_frame"]) + int(items[-1]["frames"])
    ends = [*starts[1:], max(last, int(record.get("total_frames") or 0))]
    shots = [Shot(start, end - start, bool(item["dissolve"]) and index > 0, item.get("prompt") or "",
                  item.get("beat") or "", transition=still_transition(item) if index > 0 else "cut")
             for index, (item, start, end) in enumerate(zip(items, starts, ends))]
    return shots, [item["image"] for item in items]


def legacy_art_style(saved, style):
    """An older plan's planner-written style, while the art direction it was written for is chosen."""
    from h3_app.soundstage.visual_plan import plan_art_style

    same = (saved.get("style") or "").strip() == (style or "").strip()
    return plan_art_style(saved["plan"]) if same else None


def plan_shots_for(saved, duration, style, orientation="landscape"):
    """The saved plan's shots as drawing uses them: in the chosen frame and art direction."""
    from h3_app.soundstage.visual_plan import compile_plan, shot_cap

    return compile_plan(saved["plan"], duration, style, shot_cap(duration, saved["limit"]),
                        orientation=orientation_of(orientation), art_style=legacy_art_style(saved, style))


def portrait_prompts(saved, style, *, with_setting=False):
    """Each character's portrait prompt, from the saved plan's looks in the chosen art direction."""
    from h3_app.soundstage.visual_plan import sheet_prompt, subjects

    art_style = legacy_art_style(saved, style)
    direction = style if with_setting else reference_direction(style)
    return {name: sheet_prompt(kind, name, anchor, art_style, direction)
            for name, (kind, anchor) in subjects(saved["plan"]).items() if kind == "characters"}


def portrait_keys(saved, style):
    """The prompt fingerprints a kept portrait may carry and still be current, by character."""
    from h3_app.soundstage.visual_plan import sheet_prompt, subjects

    old = portrait_prompts(saved, style, with_setting=True)
    keys = {name: {prompt_key(prompt), prompt_key(old[name])}
            for name, prompt in portrait_prompts(saved, style).items()}
    art_style = legacy_art_style(saved, style)
    for name, (kind, anchor) in subjects(saved["plan"]).items():
        if kind == "characters":
            legacy = "\n".join(filter(None, [sheet_prompt(kind, name, anchor, None, ""),
                                             f"Art style: {art_style}", style]))
            keys[name].add(prompt_key(legacy))
    return keys


def chosen_shots(shots, stills, only):
    """The shot indexes a drawing draws: ``all``, ``missing``, or a list of indexes.

    Pure ``motion`` (HyperFrame) shots need no illustrated still image, so ``all`` and ``missing``
    skip them automatically.
    """
    if only in (None, "all"):
        return [i for i, shot in enumerate(shots) if getattr(shot, "mode", "image") != "motion"]
    if only == "missing":
        return [i for i, (shot, still) in enumerate(zip(shots, stills))
                if getattr(shot, "mode", "image") != "motion" and shot_status(shot, still) != "drawn"]
    if not isinstance(only, list) or not only or not all(type(i) is int and 0 <= i < len(shots) for i in only):
        raise H3Error("Those shots are not in the current shot plan. Reload the page and try again.")
    return sorted({i for i in only if getattr(shots[i], "mode", "image") != "motion"})
