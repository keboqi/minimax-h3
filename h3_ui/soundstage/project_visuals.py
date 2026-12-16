"""Keep Workshop shot plans in the shared project and bind them to generated speech."""

from dataclasses import dataclass
from pathlib import Path

from h3_app.soundstage.results import planning_audio, result_settings
from h3_app.soundstage.visual_timing import (adapt_plan, anchor_plan, bind_plan, mix_cues,
                                        preview_settings, same_dialogue, script_cues)
from h3_app.errors import H3Error
from . import visuals
from .page_cast import cast_voices, speakers_payload
from .page_store import editing, project_lock


def project_cast(data, runtime=None):
    """Parser defaults shared by the script preview and illustration cue planner."""
    from h3_app.workflows.drama3 import resolve_speaker, speaker_label

    speakers = speakers_payload("", data, lambda _audio: None, runtime)
    names = {entry["slot"]: entry["name"] for entry in speakers}
    configured = any(name != f"Speaker {slot}" for slot, name in names.items())
    voiced = [entry["slot"] for entry in speakers if entry["ready"] or data.get(f"voice_{entry['slot']}_audio")]
    default = speaker_label(voiced[0] if voiced else 0, names)
    return dict(default_speaker=default, resolve=lambda name: resolve_speaker(name, names) or
                (None if configured else " ".join(name.split())))


def project_cues(data, runtime=None):
    """Use the same Cast labels for names, numeric tags and unlabelled dialogue."""
    text = data.get("text") or ""
    if (data.get("script_mode") or "Basic") == "Basic":
        from h3_app.drama3.serving.tree import strip_drama3_sound_tags
        text = strip_drama3_sound_tags(text)
    return script_cues(text, **project_cast(data, runtime))


def commit_render_binding(name, data, result, export, *, strict=False, store=None, result_snapshot=None):
    """Explicit write path: bind plan timings to speech and persist sidecars + canonical SQLite plan."""
    with project_lock(name):
        if store is not None:
            data = store.soundstage_project(name)[0]
        view = resolve_render_view(name, data, result, export, strict=strict, result_snapshot=result_snapshot)
        view.audio.parent.mkdir(parents=True, exist_ok=True)
        if view.shots is not None:
            visuals.write_plan(view.audio, view.saved["style"], view.saved["limit"], view.saved["plan"])
            visuals.rebind_stills(view.audio, export.deps.runtime_config().output_dir, view.shots,
                                  previous_shots=view.previous_shots)
        if view.canonical is not None and store is not None and view.canonical != data.get("visual_plan"):
            with editing(store, name) as current:
                current["visual_plan"] = view.canonical
        return view.audio, view.settings


planning_mix = commit_render_binding


def _shots(saved, duration, data):
    style = data.get("video_style")
    if style is None:
        style = visuals.STYLE_PRESETS[visuals.DEFAULT_STYLE]
    return visuals.plan_shots_for(saved, duration, style, data.get("video_orientation") or "landscape")


@dataclass(frozen=True)
class MixProjection:
    audio: Path
    settings: dict
    saved: dict | None
    canonical: dict | None = None
    shots: list | None = None
    previous_shots: list | None = None

    @property
    def needs_rebind(self) -> bool:
        return self.shots is not None


def bind_mix(audio, data, settings, current, proposed, *, spoken, strict):
    """Resolve a single snapshot. Only the publishing path applies proposed repairs."""
    source = data.get("visual_plan") or (current if spoken else None)
    settings = dict(settings)
    if source:
        try:
            if spoken:
                actual = mix_cues(settings)
                original = source["plan"].get("script_cues") or []
                settings["script_cues"] = (proposed if same_dialogue(proposed, actual) else
                                           original if same_dialogue(original, actual) else actual)
            anchored = adapt_plan(anchor_plan(source["plan"], settings), settings["script_cues"])
            saved = {**source, "plan": bind_plan(anchored, settings)}
            shots = _shots(saved, settings["duration"], data)
            canonical = {"style": source["style"], "limit": source["limit"], "plan": anchored}
            previous = None
            if current and current != saved:
                try:
                    previous = _shots(current, settings["duration"], data)
                except H3Error:
                    pass  # Stable IDs still work with an invalid old clock.
            return MixProjection(audio, settings, saved, canonical, shots if current != saved else None, previous)
        except H3Error as exc:
            if strict:
                raise
            settings["visual_timing_error"] = str(exc)
    return MixProjection(audio, settings, current)


def resolve_render_view(name, data, result, export, *, strict=False, result_snapshot=None) -> MixProjection:
    """Pure read-only projection: resolve bound timings & adaptation status without touching disk or SQLite."""
    voices = cast_voices(data, export.deps.runtime_config)
    if result:
        audio = Path(result)
        settings = {**(result_settings(audio) if result_snapshot is None else result_snapshot), "voices": voices}
    else:
        audio = planning_audio(name, export.deps.runtime_config().output_dir)
        settings = preview_settings(data.get("text") or "", data.get("title") or "", voices,
                                    cues=project_cues(data, export.deps.runtime_config))
    current = visuals.read_plan(audio)
    proposed = None
    if result and (data.get("visual_plan") or current):
        try:
            proposed = project_cues(data, export.deps.runtime_config)
        except H3Error as exc:
            if strict:
                raise
            return MixProjection(audio, {**settings, "visual_timing_error": str(exc)}, current)
    return bind_mix(audio, data, settings, current, proposed, spoken=bool(result), strict=strict)


project_mix = resolve_render_view


def can_reuse_script(data, result=None, runtime=None):
    """Existing shots or previously spoken dialogue protect wording fixes from Auto's writer."""
    plan = (data.get("visual_plan") or {}).get("plan") or {}
    if not plan and result:
        settings = result_settings(result)
        plan = {"script_cues": mix_cues(settings), "shots": []}
    try:
        adapt_plan(plan, project_cues(data, runtime))
    except H3Error:
        return False
    return True


def carry_project_stills(store, name, previous_result, result, export):
    """Reuse illustrations after speaking/remixing changes the mix file and clock."""
    if not result or (previous_result and Path(result) == Path(previous_result)):
        return
    data = store.soundstage_project(name)[0]
    if not previous_result:
        previous_result = planning_audio(name, export.deps.runtime_config().output_dir)
    root = export.deps.runtime_config().output_dir
    visuals.carry_shot_assets(previous_result, result, root)
    audio, settings = planning_mix(name, data, result, export, strict=True, store=store)
    saved = visuals.read_plan(audio)
    old = visuals.read_plan(previous_result)
    if not saved or not old:
        return
    old_duration = result_settings(previous_result).get("duration")
    if not old_duration:
        record = visuals.read_stills(previous_result, export.deps.runtime_config().output_dir)
        if record and record.get("shots"):
            frames = record.get("total_frames") or max(
                item["first_frame"] + item["frames"] for item in record["shots"])
            old_duration = frames / visuals.FPS
    if not old_duration:
        return
    shots = _shots(saved, settings["duration"], data)
    old_shots = _shots(old, old_duration, data)
    visuals.rebind_stills(audio, export.deps.runtime_config().output_dir, shots,
                          previous_audio=previous_result, previous_shots=old_shots)


def save_project_plan(store, name, audio, style, limit, plan, *, run=None, runtime=None):
    """Publish both copies under the same lock used when a refresh resolves the plan.

    Reading the sidecar back after releasing this lock lets a refresh restore the old project
    plan before the new one reaches the database.
    """
    with project_lock(name):
        snapshot = result_settings(audio)
        if not snapshot.get("duration"):
            data = store.soundstage_project(name)[0]
            snapshot = preview_settings(data.get("text") or "", cues=plan.get("script_cues") or project_cues(data, runtime))
        plan = anchor_plan(plan, snapshot)
        bound = bind_plan(plan, snapshot)
        if run is None:
            visuals.write_plan(audio, style, limit, bound)
        elif not visuals.save_plan(audio, style, limit, bound, run):
            return False
        with editing(store, name, bump="render") as data:
            data["visual_plan"] = {"style": style, "limit": int(limit), "plan": plan}
    return True


def planning_export(runtime):
    """Workshop exposes planning and art settings; GPU drawing remains in Studio."""
    from types import SimpleNamespace
    return SimpleNamespace(engines=[], deps=SimpleNamespace(runtime_config=lambda: runtime))
