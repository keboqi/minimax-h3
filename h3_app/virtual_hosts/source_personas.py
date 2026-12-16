"""Extract character/speaker/director dossiers from Storyboard, Soundstage, and Dubbing projects
to generate grounded Virtual Host live persona presets."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.config import RuntimeConfig
from h3_app.dubbing import projects as dubbing_projects
from h3_app.dubbing import session as dubbing_session
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.podcast.schema import PODCAST_LANGUAGE_LABELS, normalize_language_code
from h3_app.soundstage import results as soundstage_results
from h3_app.soundstage import slots as soundstage_slots
from h3_app.soundstage import speakers as soundstage_speakers
from h3_app.workspace_store import WorkspaceStore
from h3_app.workflows.drama3 import SPEAKER_TAG

from .personas import (
    VIRTUAL_HOST_PERSONA_SYSTEM_PROMPT,
    generate_persona_preset,
    parse_persona_reply,
)

SOURCE_TYPES = ("soundstage", "dubbing", "storyboard")
_SOUND_TAG_RE = re.compile(r"<sound\b[^>]*>.*?</sound>", re.IGNORECASE | re.DOTALL)
_XML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_SPEAKER_RE = re.compile(r"^\[S([0-9]+)\]\s*", re.IGNORECASE)


def _workspace_store(runtime: RuntimeConfig) -> WorkspaceStore | None:
    store = getattr(JOBS, "store", None)
    if store is not None:
        return store
    try:
        import os

        env_dir = os.environ.get("H3_WORKSPACE_DIR")
        root = Path(env_dir) if env_dir else (Path(runtime.outputs_dir) / ".h3-workspace")
        if (root / "workspace.db").is_file():
            return WorkspaceStore(root)
    except Exception:
        pass
    return None


def _clean_script_text(raw: str) -> str:
    txt = _SOUND_TAG_RE.sub("", str(raw or ""))
    txt = _XML_TAG_RE.sub("", txt)
    return " ".join(txt.split()).strip()


def _parse_soundstage_speakers_and_lines(
    data: dict[str, Any],
    runtime: RuntimeConfig,
) -> tuple[list[dict[str, Any]], list[tuple[int | None, str, str]]]:
    """Return ``(speaker_slots, parsed_lines)`` from a saved Soundstage project payload."""
    script_text = str(data.get("text") or data.get("drama3_text") or "")
    shown = int(data.get("shown_slots") or 0)
    slot_meta: dict[int, dict[str, Any]] = {}
    max_slot = min(max(shown, 0), soundstage_slots.SOUNDSTAGE_VOICE_SLOTS)

    for slot in range(soundstage_slots.SOUNDSTAGE_VOICE_SLOTS):
        save_name = str(data.get(f"voice_{slot}_save_name") or "").strip()
        preset_key = str(data.get(f"voice_{slot}_preset") or "").strip()
        desc = str(data.get(f"voice_{slot}_description") or "").strip()
        avatar_id = str(data.get(f"voice_{slot}_avatar_id") or "").strip()
        lang = str(data.get(f"voice_{slot}_language") or "").strip()
        saved_name = ""
        resolved_voice_key = ""
        if preset_key and preset_key != soundstage_slots.UPLOAD_VOICE:
            resolved_voice_key = preset_key
            try:
                loaded = soundstage_speakers.load_speaker(preset_key, runtime)
                saved_name = loaded.name
                desc = desc or loaded.description
            except Exception:
                _, saved_name = soundstage_speakers.split_key(preset_key)
        name = save_name or saved_name
        if slot < max_slot or name or desc or resolved_voice_key or avatar_id:
            slot_meta[slot] = {
                "slot": slot,
                "name": name or f"Speaker {slot}",
                "description": desc,
                "voice_key": resolved_voice_key,
                "avatar_id": avatar_id,
                "language": lang,
                "line_count": 0,
            }

    lines: list[tuple[int | None, str, str]] = []
    # Support both Drama3 `<|speaker:N|>` tags (possibly multiple per line) and `[SN]` / `Name: text` lines.
    if SPEAKER_TAG.search(script_text):
        chunks = SPEAKER_TAG.split(script_text)
        # chunks = [leading, idx0, body0, idx1, body1, ...]
        leading = _clean_script_text(chunks[0])
        if leading:
            if 0 not in slot_meta:
                slot_meta[0] = {
                    "slot": 0,
                    "name": "Speaker 0",
                    "description": "",
                    "voice_key": "",
                    "avatar_id": "",
                    "language": "",
                    "line_count": 0,
                }
            slot_meta[0]["line_count"] += 1
            lines.append((0, slot_meta[0]["name"], leading))
        for i in range(1, len(chunks) - 1, 2):
            idx = int(chunks[i])
            body = _clean_script_text(chunks[i + 1])
            if not body:
                continue
            if idx not in slot_meta:
                slot_meta[idx] = {
                    "slot": idx,
                    "name": f"Speaker {idx}",
                    "description": "",
                    "voice_key": "",
                    "avatar_id": "",
                    "language": "",
                    "line_count": 0,
                }
            slot_meta[idx]["line_count"] += 1
            lines.append((idx, slot_meta[idx]["name"], body))
    else:
        for raw_line in script_text.replace("\r\n", "\n").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            bm = _BRACKET_SPEAKER_RE.match(line)
            if bm:
                idx = int(bm.group(1))
                body = _clean_script_text(line[bm.end() :])
                if not body:
                    continue
                if idx not in slot_meta:
                    slot_meta[idx] = {
                        "slot": idx,
                        "name": f"Speaker {idx}",
                        "description": "",
                        "voice_key": "",
                        "avatar_id": "",
                        "language": "",
                        "line_count": 0,
                    }
                slot_meta[idx]["line_count"] += 1
                lines.append((idx, slot_meta[idx]["name"], body))
                continue
            if line.startswith("<"):
                continue
            if ":" in line or "：" in line:
                sep = "：" if "：" in line and (":" not in line or line.index("：") < line.index(":")) else ":"
                who, body_raw = line.split(sep, 1)
                who = who.strip()
                body = _clean_script_text(body_raw)
                if who and body and len(who) <= 48:
                    matched_slot = next(
                        (s for s, info in slot_meta.items() if info["name"].casefold() == who.casefold()),
                        None,
                    )
                    if matched_slot is not None:
                        slot_meta[matched_slot]["line_count"] += 1
                    lines.append((matched_slot, who, body))

    ordered = [slot_meta[k] for k in sorted(slot_meta)]
    return ordered, lines


def _list_soundstage_sources(runtime: RuntimeConfig) -> list[dict[str, Any]]:
    store = _workspace_store(runtime)
    if store is None:
        return []
    out: list[dict[str, Any]] = []
    for proj_name, _generated in store.soundstage_projects():
        try:
            data, _res = store.soundstage_project(proj_name)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        title = str(data.get("title") or data.get("drama3_title") or proj_name).strip() or proj_name
        speakers, lines = _parse_soundstage_speakers_and_lines(data, runtime)
        characters: list[dict[str, Any]] = []
        for spk in speakers:
            if not spk["name"] and spk["line_count"] == 0:
                continue
            role = "Narrator" if soundstage_results.is_narrator(spk["name"]) else "Speaker"
            characters.append({
                "id": f"speaker:{spk['slot']}",
                "name": spk["name"],
                "role": role,
                "line_count": spk["line_count"],
                "voice_key": spk["voice_key"],
                "avatar_id": spk["avatar_id"],
                "summary": f"{role} · {spk['line_count']} lines" + (" · Voice linked" if spk["voice_key"] else ""),
            })
        characters.append({
            "id": "director",
            "name": f"{title} Director",
            "role": "Director",
            "line_count": len(lines),
            "voice_key": "",
            "avatar_id": "",
            "summary": f"Audio Drama Director · {len(speakers)} cast · {len(lines)} lines",
        })
        out.append({
            "id": proj_name,
            "label": title if title == proj_name else f"{proj_name} — {title}",
            "characters": characters,
        })
    return out


def _load_dubbing_session_data(runtime: RuntimeConfig, project_id: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Load `(label, session_data, settings)` for a named dubbing project or raw session ID."""
    sess_root = dubbing_session.sessions_dir(runtime)
    if project_id.startswith("session:"):
        sid = project_id.split(":", 1)[1]
        manifest = sess_root / sid / dubbing_session.MANIFEST
        if not manifest.is_file():
            raise H3Error(f'Dubbing session "{sid}" was not found.')
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return str(data.get("source_name") or sid), data, {}

    for item in dubbing_projects.summaries(runtime):
        if item["name"] == project_id:
            sid = item["session"]
            manifest = sess_root / sid / dubbing_session.MANIFEST
            if not manifest.is_file():
                raise H3Error(f'Dubbing project "{project_id}" has no analyzed session yet.')
            data = json.loads(manifest.read_text(encoding="utf-8"))
            try:
                settings = dubbing_projects.read_project(dubbing_projects.project_path(runtime, project_id)).get("settings") or {}
            except Exception:
                settings = {}
            return item["name"], data, settings
    raise H3Error(f'Dubbing project "{project_id}" was not found.')


def _dubbing_speakers_from_session(sess_data: dict[str, Any], settings: dict[str, Any]) -> list[dict[str, Any]]:
    segments = sess_data.get("segments") or []
    counts: dict[str, int] = {}
    order: list[str] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        spk = str(seg.get("speaker") or "speaker1").strip() or "speaker1"
        if spk not in counts:
            order.append(spk)
            counts[spk] = 0
        counts[spk] += 1

    overrides = settings.get("speaker_voices") or sess_data.get("speaker_voices") or {}
    characters: list[dict[str, Any]] = []
    for spk in order:
        voice_key = ""
        ov = overrides.get(spk) if isinstance(overrides, dict) else None
        if isinstance(ov, dict) and ov.get("kind") == "library":
            voice_key = str(ov.get("key") or "")
        elif isinstance(ov, str) and ov.strip():
            voice_key = ov.strip()
        characters.append({
            "id": f"speaker:{spk}",
            "name": spk,
            "role": "Speaker",
            "line_count": counts[spk],
            "voice_key": voice_key,
            "avatar_id": "",
            "summary": f"Dubbing Speaker · {counts[spk]} lines" + (" · Voice linked" if voice_key else ""),
        })
    return characters


def _list_dubbing_sources(runtime: RuntimeConfig) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_sessions: set[str] = set()
    sess_root = dubbing_session.sessions_dir(runtime)
    for item in dubbing_projects.summaries(runtime):
        sid = item["session"]
        seen_sessions.add(sid)
        manifest = sess_root / sid / dubbing_session.MANIFEST
        try:
            sess_data = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        try:
            settings = dubbing_projects.read_project(dubbing_projects.project_path(runtime, item["name"])).get("settings") or {}
        except Exception:
            settings = {}
        chars = _dubbing_speakers_from_session(sess_data, settings)
        if not chars:
            continue
        chars.append({
            "id": "director",
            "name": f"{item['name']} Host / Commentator",
            "role": "Director",
            "line_count": int(item.get("segments") or 0),
            "voice_key": "",
            "avatar_id": "",
            "summary": f"Dubbing Director · {len(chars)} speakers · {item.get('segments', 0)} lines",
        })
        out.append({
            "id": item["name"],
            "label": item["name"],
            "characters": chars,
        })

    # Include recent analyzed dubbing sessions not yet saved as named projects.
    for sess_data in dubbing_session.recent(runtime, limit=10):
        sid = str(sess_data.get("id") or "")
        if not sid or sid in seen_sessions:
            continue
        chars = _dubbing_speakers_from_session(sess_data, {})
        if not chars:
            continue
        label = str(sess_data.get("source_name") or f"Session {sid[:8]}").strip()
        out.append({
            "id": f"session:{sid}",
            "label": f"{label} (recent session)",
            "characters": chars,
        })
    return out


def _list_storyboard_sources(runtime: RuntimeConfig, owner: str) -> list[dict[str, Any]]:
    store = _workspace_store(runtime)
    if store is None:
        return []
    out: list[dict[str, Any]] = []
    for row in store.storyboards(owner):
        sid = str(row.get("id") or "")
        if not sid:
            continue
        try:
            board = store.storyboard(owner, sid)
        except Exception:
            continue
        if not isinstance(board, dict):
            continue
        name = str(board.get("name") or row.get("name") or sid).strip()
        scenes = board.get("scenes") or []
        cast = board.get("cast") or []
        characters: list[dict[str, Any]] = [
            {
                "id": "director",
                "name": f"{name} Director",
                "role": "Director",
                "scene_count": len(scenes),
                "voice_key": "",
                "avatar_id": "",
                "summary": f"Storyboard Director · {len(scenes)} scenes · {len(cast)} cast",
            }
        ]
        seen_names: set[str] = set()
        for member in cast:
            cname = str(member.get("name") or "").strip() if isinstance(member, dict) else str(member or "").strip()
            if not cname or cname.casefold() in seen_names:
                continue
            seen_names.add(cname.casefold())
            appearances = sum(
                1
                for sc in scenes
                if isinstance(sc, dict)
                and (
                    cname in (sc.get("cast") or ())
                    or cname.casefold() in str(sc.get("prompt") or "").casefold()
                )
            )
            characters.append({
                "id": f"character:{cname}",
                "name": cname,
                "role": "Character",
                "scene_count": appearances,
                "voice_key": "",
                "avatar_id": "",
                "summary": f"Storyboard Character · {appearances}/{len(scenes)} scenes",
            })
        out.append({
            "id": sid,
            "label": f"{name} ({len(scenes)} scenes)",
            "characters": characters,
        })
    return out


def list_persona_sources(runtime: RuntimeConfig, owner: str = "") -> dict[str, list[dict[str, Any]]]:
    """Return available Soundstage, Dubbing, and Storyboard projects and their selectable characters/directors."""
    return {
        "soundstage": _list_soundstage_sources(runtime),
        "dubbing": _list_dubbing_sources(runtime),
        "storyboard": _list_storyboard_sources(runtime, owner),
    }


def extract_source_character_dossier(
    *,
    source_type: str,
    project_id: str,
    character_id: str,
    runtime: RuntimeConfig,
    owner: str = "",
) -> dict[str, Any]:
    """Extract a rich textual dossier + linked voice/avatar metadata for a character/speaker/director."""
    stype = str(source_type or "").strip().lower()
    pid = str(project_id or "").strip()
    cid = str(character_id or "").strip()
    if stype not in SOURCE_TYPES:
        raise H3Error(f'Unsupported persona source type "{stype}". Choose soundstage, dubbing, or storyboard.')
    if not pid:
        raise H3Error(f"Choose a {stype} project first.")
    if not cid:
        raise H3Error("Choose a character, speaker, or director first.")

    if stype == "soundstage":
        store = _workspace_store(runtime)
        if store is None:
            raise H3Error("Workspace store is unavailable for Soundstage projects.")
        try:
            data, _res = store.soundstage_project(pid)
        except Exception as exc:
            raise H3Error(f'Soundstage project "{pid}" was not found.') from exc
        title = str(data.get("title") or data.get("drama3_title") or pid).strip()
        speakers, lines = _parse_soundstage_speakers_and_lines(data, runtime)
        cast_summary = "\n".join(
            f"- {s['name']}: {s['description'] or 'Voice role in the audio drama'}"
            for s in speakers
        )

        if cid == "director":
            excerpt = "\n".join(f"{who}: {body}" for _s, who, body in lines[:36])
            dossier = (
                f"Source: Soundstage Audio Drama \"{title}\" (project: {pid})\n"
                f"Target Role: Show Director / Audio Drama Creator who directed the full production and loves talking "
                f"about the story, cast performances, soundscape, and creative choices.\n"
                f"Cast:\n{cast_summary or '(none listed)'}\n\n"
                f"Script Excerpt:\n{excerpt[:3200]}"
            )
            return {
                "source_type": "soundstage",
                "project_id": pid,
                "project_label": title,
                "character_id": "director",
                "character_name": f"{title} Director",
                "role_kind": "Director",
                "dossier": dossier,
                "voice_key": "",
                "avatar_id": "",
            }

        slot_num = int(cid.split(":", 1)[1]) if cid.startswith("speaker:") and cid.split(":", 1)[1].isdigit() else None
        target = next(
            (s for s in speakers if (slot_num is not None and s["slot"] == slot_num) or s["name"].casefold() == cid.casefold()),
            None,
        )
        if target is None:
            raise H3Error(f'Speaker "{cid}" was not found in Soundstage project "{pid}".')

        own_lines = [body for sl, who, body in lines if sl == target["slot"] or who.casefold() == target["name"].casefold()]
        context_lines: list[str] = []
        for idx, (sl, who, body) in enumerate(lines):
            if sl == target["slot"] or who.casefold() == target["name"].casefold():
                if idx > 0:
                    p_who, p_body = lines[idx - 1][1], lines[idx - 1][2]
                    if p_who.casefold() != target["name"].casefold():
                        context_lines.append(f"  [{p_who}]: {p_body}")
                context_lines.append(f"  {who}: {body}")
            if len(context_lines) >= 42:
                break

        role_lbl = "Narrator" if soundstage_results.is_narrator(target["name"]) else "Character / Speaker"
        dossier = (
            f"Source: Soundstage Audio Drama \"{title}\" (project: {pid})\n"
            f"Target Character: {target['name']} ({role_lbl})\n"
            f"Voice & Character Description: {target['description'] or '(infer from dialogue below)'}\n"
            f"Other Cast Members:\n{cast_summary or '(none)'}\n\n"
            f"Dialogue & Exchanges featuring {target['name']} ({len(own_lines)} total lines):\n"
            + ("\n".join(context_lines)[:3400] or "(no script lines yet)")
        )
        return {
            "source_type": "soundstage",
            "project_id": pid,
            "project_label": title,
            "character_id": f"speaker:{target['slot']}",
            "character_name": target["name"],
            "role_kind": role_lbl,
            "dossier": dossier,
            "voice_key": target["voice_key"],
            "avatar_id": target["avatar_id"],
        }

    if stype == "dubbing":
        label, sess_data, settings = _load_dubbing_session_data(runtime, pid)
        segments = sess_data.get("segments") or []
        src_lang = str(sess_data.get("source_language") or "").strip()
        tgt_lang = str(settings.get("target_language") or sess_data.get("target_language") or "").strip()
        chars = _dubbing_speakers_from_session(sess_data, settings)
        speakers_summary = ", ".join(f"{c['name']} ({c['line_count']} lines)" for c in chars)

        if cid == "director":
            sample_lines = []
            for seg in segments[:36]:
                if not isinstance(seg, dict):
                    continue
                who = str(seg.get("speaker") or "speaker1")
                txt = str(seg.get("translation") or seg.get("source") or "").strip()
                if txt:
                    sample_lines.append(f"{who}: {txt}")
            dossier = (
                f"Source: Dubbing Project \"{label}\" (source language: {src_lang or 'auto'}, target: {tgt_lang or 'same'})\n"
                f"Target Role: Dubbing Director / Commentator who knows every line, speaker dynamic, and scene of this video.\n"
                f"Speakers: {speakers_summary}\n\n"
                f"Transcript Excerpt:\n" + "\n".join(sample_lines)[:3200]
            )
            return {
                "source_type": "dubbing",
                "project_id": pid,
                "project_label": label,
                "character_id": "director",
                "character_name": f"{label} Director",
                "role_kind": "Director",
                "dossier": dossier,
                "voice_key": "",
                "avatar_id": "",
            }

        target_spk = cid.split(":", 1)[1] if cid.startswith("speaker:") else cid
        matched = next((c for c in chars if c["name"].casefold() == target_spk.casefold()), None)
        if matched is None:
            raise H3Error(f'Speaker "{target_spk}" was not found in Dubbing project "{label}".')

        own_exchanges: list[str] = []
        own_count = 0
        for idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue
            spk = str(seg.get("speaker") or "speaker1").strip()
            if spk.casefold() != matched["name"].casefold():
                continue
            own_count += 1
            if len(own_exchanges) < 40:
                if idx > 0 and isinstance(segments[idx - 1], dict):
                    prev_spk = str(segments[idx - 1].get("speaker") or "")
                    prev_txt = str(segments[idx - 1].get("translation") or segments[idx - 1].get("source") or "").strip()
                    if prev_spk.casefold() != matched["name"].casefold() and prev_txt:
                        own_exchanges.append(f"  [{prev_spk}]: {prev_txt}")
                src_t = str(seg.get("source") or "").strip()
                tr_t = str(seg.get("translation") or "").strip()
                line_txt = tr_t if (tr_t and tr_t != src_t) else src_t
                if tr_t and src_t and tr_t != src_t:
                    own_exchanges.append(f"  {spk}: {tr_t} (orig: {src_t})")
                elif line_txt:
                    own_exchanges.append(f"  {spk}: {line_txt}")

        dossier = (
            f"Source: Dubbing Project \"{label}\" (source language: {src_lang or 'auto'}, target: {tgt_lang or 'same'})\n"
            f"Target Speaker: {matched['name']} ({own_count} lines in video)\n"
            f"All Speakers in Video: {speakers_summary}\n\n"
            f"Representative Lines & Context for {matched['name']}:\n"
            + ("\n".join(own_exchanges)[:3400] or "(no transcript lines)")
        )
        return {
            "source_type": "dubbing",
            "project_id": pid,
            "project_label": label,
            "character_id": f"speaker:{matched['name']}",
            "character_name": matched["name"],
            "role_kind": "Dubbing Speaker",
            "dossier": dossier,
            "voice_key": matched["voice_key"],
            "avatar_id": "",
        }

    # Storyboard
    store = _workspace_store(runtime)
    if store is None:
        raise H3Error("Workspace store is unavailable for Storyboard projects.")
    try:
        board = store.storyboard(owner, pid)
    except Exception as exc:
        raise H3Error(f'Storyboard "{pid}" was not found.') from exc
    name = str(board.get("name") or pid).strip()
    scenes = board.get("scenes") or []
    cast = board.get("cast") or []
    cast_names = [
        str(m.get("name") or "").strip() if isinstance(m, dict) else str(m or "").strip()
        for m in cast
    ]
    cast_names = [c for c in cast_names if c]

    if cid == "director":
        scene_lines = []
        for idx, sc in enumerate(scenes[:24], 1):
            if not isinstance(sc, dict):
                continue
            sc_title = str(sc.get("title") or f"Scene {idx}").strip()
            sc_prompt = " ".join(str(sc.get("prompt") or "").split()).strip()
            sc_cast = ", ".join(sc.get("cast") or ())
            cast_tag = f" [Cast: {sc_cast}]" if sc_cast else ""
            scene_lines.append(f"Scene {idx} ({sc_title}, {sc.get('seconds', 5)}s){cast_tag}: {sc_prompt[:280]}")
        dossier = (
            f"Source: Storyboard Film \"{name}\" ({len(scenes)} scenes)\n"
            f"Target Role: Film Director of \"{name}\" — deeply knows every shot, visual motif, character arc, "
            f"camera language, and creative decision behind the storyboard.\n"
            f"Cast: {', '.join(cast_names) or '(no named cast)'}\n\n"
            f"Shot / Scene Breakdown:\n" + "\n".join(scene_lines)[:3400]
        )
        return {
            "source_type": "storyboard",
            "project_id": pid,
            "project_label": name,
            "character_id": "director",
            "character_name": f"{name} Director",
            "role_kind": "Film Director",
            "dossier": dossier,
            "voice_key": "",
            "avatar_id": "",
        }

    target_char = cid.split(":", 1)[1] if cid.startswith("character:") else cid
    matched_name = next((c for c in cast_names if c.casefold() == target_char.casefold()), target_char)
    rel_scenes: list[str] = []
    for idx, sc in enumerate(scenes, 1):
        if not isinstance(sc, dict):
            continue
        sc_cast = [str(c) for c in (sc.get("cast") or ())]
        sc_prompt = " ".join(str(sc.get("prompt") or "").split()).strip()
        if any(c.casefold() == matched_name.casefold() for c in sc_cast) or matched_name.casefold() in sc_prompt.casefold():
            sc_title = str(sc.get("title") or f"Scene {idx}").strip()
            rel_scenes.append(f"Scene {idx} ({sc_title}): {sc_prompt[:320]}")
    if not rel_scenes:
        for idx, sc in enumerate(scenes[:12], 1):
            if isinstance(sc, dict):
                rel_scenes.append(f"Scene {idx} ({sc.get('title', '')}): {' '.join(str(sc.get('prompt') or '').split())[:240]}")

    dossier = (
        f"Source: Storyboard Film \"{name}\" ({len(scenes)} scenes)\n"
        f"Target Character: {matched_name} (Character from the storyboard)\n"
        f"Co-Stars in Storyboard: {', '.join(c for c in cast_names if c.casefold() != matched_name.casefold()) or '(solo lead)'}\n\n"
        f"Scenes featuring {matched_name}:\n" + "\n".join(rel_scenes)[:3400]
    )
    return {
        "source_type": "storyboard",
        "project_id": pid,
        "project_label": name,
        "character_id": f"character:{matched_name}",
        "character_name": matched_name,
        "role_kind": "Storyboard Character",
        "dossier": dossier,
        "voice_key": "",
        "avatar_id": "",
    }


def build_source_persona_prompt(
    dossier_info: dict[str, Any],
    *,
    extra_idea: str = "",
    tone_hint: str = "",
    context_hint: str = "",
    language: str = "auto",
    avatar_name: str = "",
    avatar_look: str = "",
) -> str:
    """Build an LLM prompt that turns a Storyboard/Soundstage/Dubbing character/director into a live Virtual Host persona."""
    lang_code = normalize_language_code(language, allow_auto=True)
    if lang_code in PODCAST_LANGUAGE_LABELS:
        lang_label = PODCAST_LANGUAGE_LABELS[lang_code]
        lang_line = f"Target language: {lang_label} (`{lang_code}`). Write EVERY field strictly in {lang_label}."
    else:
        lang_line = (
            "Target language: Match the primary language of the source material below (or user notes) and set "
            "`language` to its 2-letter code (`en`, `zh`, `ja`, `ko`, `es`, `fr`, `de`, `pt`, `ru`)."
        )

    char_name = dossier_info["character_name"]
    role_kind = dossier_info["role_kind"]
    parts = [
        lang_line,
        (
            f"GROUNDING INSTRUCTION: Build a live 1-on-1 conversational Virtual Host persona embodying "
            f"**{char_name}** ({role_kind}) faithfully based on the source dossier below. "
            f"Reflect their real personality, worldview, speaking rhythm, emotional subtext, relationships, and memories "
            f"from the source material—without quoting verbatim script lines as repetitive catchphrases. "
            f"Make the 3-4 runtime `beats` authentic in-world reveals, callbacks, or behind-the-scenes prompts from this source."
        ),
        f"SOURCE DOSSIER:\n{dossier_info['dossier']}",
    ]
    if str(avatar_name or "").strip() or str(avatar_look or "").strip():
        look_note = f" ({avatar_look.strip()})" if str(avatar_look or "").strip() else ""
        parts.append(f"Visual Virtual Host avatar performing this persona: {(avatar_name or 'Virtual Host').strip()}{look_note}.")
    if str(extra_idea or "").strip():
        parts.append(f"Extra direction from user:\n{str(extra_idea).strip()}")
    if str(tone_hint or "").strip():
        parts.append(f"Speaking tone / relationship hint:\n{str(tone_hint).strip()}")
    if str(context_hint or "").strip():
        parts.append(f"Additional setting / context hint:\n{str(context_hint).strip()}")
    user_block = "\n\n".join(parts)
    return f"{VIRTUAL_HOST_PERSONA_SYSTEM_PROMPT}\n\n---\n\n{user_block}"


def generate_source_persona_preset(
    *,
    source_type: str,
    project_id: str,
    character_id: str,
    runtime: RuntimeConfig,
    owner: str = "",
    extra_idea: str = "",
    tone_hint: str = "",
    context_hint: str = "",
    language: str = "auto",
    avatar_name: str = "",
    avatar_look: str = "",
    default_avatar_id: str = "",
    default_voice_id: str = "",
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Extract a character/speaker/director dossier and generate a grounded persona preset via built-in LLM."""
    from h3_app.prompt_writers import common as writer_common

    dossier_info = extract_source_character_dossier(
        source_type=source_type,
        project_id=project_id,
        character_id=character_id,
        runtime=runtime,
        owner=owner,
    )
    full_prompt = build_source_persona_prompt(
        dossier_info,
        extra_idea=extra_idea,
        tone_hint=tone_hint,
        context_hint=context_hint,
        language=language,
        avatar_name=avatar_name,
        avatar_look=avatar_look,
    )
    user_part = full_prompt.split("\n\n---\n\n", 1)[-1]
    raw_reply, status = writer_common.write_prompt(
        prompt=user_part,
        request_text=user_part,
        backend=writer_backend,
        model=gemini_model,
        temporary_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        target="Virtual Host Source Persona Generator",
        system_path=Path(__file__),
        media_values=(),
        context="",
        temperature=0.72,
        json_output=True,
        system_prompt_override=VIRTUAL_HOST_PERSONA_SYSTEM_PROMPT,
    )
    if status.startswith("Prompt enhancement failed"):
        raise H3Error(status)
    parsed = parse_persona_reply(
        raw_reply,
        fallback_language=language,
        default_avatar_id=dossier_info.get("avatar_id") or default_avatar_id,
        default_voice_id=dossier_info.get("voice_key") or default_voice_id,
    )
    parsed["source_ref"] = {
        "source_type": dossier_info["source_type"],
        "project_id": dossier_info["project_id"],
        "project_label": dossier_info["project_label"],
        "character_id": dossier_info["character_id"],
        "character_name": dossier_info["character_name"],
    }
    parsed["status"] = status
    return parsed
