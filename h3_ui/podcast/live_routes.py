"""Live Studio HTTP/WebSocket routes and thread-safe session/take registry."""

from __future__ import annotations

import asyncio
import json
import queue as std_queue
import threading
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from h3_app.errors import H3Error
from h3_app.llm.gemini import owner_context
from h3_app.podcast import haru_serving, live as podcast_live, planner
from h3_app.podcast import schema as podcast_schema
from h3_app.podcast import speakers as podcast_speakers
from h3_app.virtual_hosts import live as vh_live
from h3_gpu import is_cpu_only

from ..page_routes import PageRun, owner_of, session_of
from ..page_runs import guarded

MAX_RETAINED_LIVE_TAKES = 2


def _scenario_options(body: dict[str, Any], host_a: str, host_b: str) -> dict[str, Any]:
    return {
        "topic_idea": str(body.get("topic") or body.get("topic_idea") or ""),
        "persona_hint": str(body.get("persona_hint") or body.get("personas") or ""),
        "background_hint": str(body.get("background_hint") or body.get("background") or ""),
        "language": str(body.get("language") or "auto"),
        "host_a_name": host_a,
        "host_b_name": host_b,
    }


class LiveSessionManager:
    """Tracks active Live Studio runners, MP3 stream subscriptions, and retained takes per owner/project."""

    def __init__(self, *, max_retained_takes: int = MAX_RETAINED_LIVE_TAKES) -> None:
        self._lock = threading.RLock()
        self._max_retained_takes = max(1, int(max_retained_takes))
        self._takes: dict[tuple[str, str], tuple[str, podcast_live.LiveTakeRecord]] = {}
        self._active_runner: podcast_live.LiveSimulatorRunner | None = None
        self._sessions: dict[str, tuple[str, str, podcast_live.LiveSimulatorRunner]] = {}

    def take_id_for(self, owner: str, project_id: str) -> str | None:
        with self._lock:
            entry = self._takes.get((owner, project_id))
            return entry[0] if entry and entry[1].frames_b else None

    def register(
        self,
        owner: str,
        project_id: str,
        runner: podcast_live.LiveSimulatorRunner,
        *,
        verify_project: Callable[[], Any] | None = None,
    ) -> None:
        with self._lock:
            if verify_project is not None:
                verify_project()
            # Stop any previous live runner on this server so Haru's 2 session slots stay free.
            if self._active_runner is not None:
                self._active_runner.stop()
            self._active_runner = runner
            self._sessions[runner.session_id] = (owner, project_id, runner)
            key = (owner, project_id)
            self._takes.pop(key, None)
            while len(self._takes) >= self._max_retained_takes:
                del self._takes[next(iter(self._takes))]
            self._takes[key] = (runner.session_id, runner.record)

    def unregister(self, runner: podcast_live.LiveSimulatorRunner) -> None:
        with self._lock:
            if self._active_runner is runner:
                self._active_runner = None
            self._sessions.pop(runner.session_id, None)

    def get_session(self, owner: str, project_id: str, session_id: str) -> podcast_live.LiveSimulatorRunner | None:
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None or entry[0] != owner or entry[1] != project_id:
                return None
            return entry[2]

    def has_active_session(self, project_id: str) -> bool:
        with self._lock:
            return any(pid == project_id for _, pid, _ in self._sessions.values())

    def snapshot_take(
        self,
        owner: str,
        project_id: str,
        expected_session_id: str | None = None,
    ) -> tuple[str, podcast_live.LiveTakeRecord]:
        with self._lock:
            entry = self._takes.get((owner, project_id))
            if entry is None:
                raise H3Error("No recorded live session found for this project yet. Go Live first.")
            sid, rec = entry
            if expected_session_id and expected_session_id != sid:
                raise H3Error("The selected live take has been replaced. Reload the project.")
            snapshot = podcast_live.LiveTakeRecord(
                project_id=rec.project_id,
                title=rec.title,
                direction=rec.direction,
                frames_a=list(rec.frames_a),
                frames_b=list(rec.frames_b),
                transcript_log=list(rec.transcript_log),
                pivots=list(rec.pivots),
            )
            return sid, snapshot

    def consume_take(self, owner: str, project_id: str, session_id: str) -> None:
        with self._lock:
            entry = self._takes.get((owner, project_id))
            if entry is not None and entry[0] == session_id and session_id not in self._sessions:
                del self._takes[(owner, project_id)]

    def delete_project_and_cleanup(self, store: podcast_schema.PodcastStore, project_id: str) -> None:
        with self._lock:
            store.delete(project_id)
            for _, pid, runner in self._sessions.values():
                if pid == project_id:
                    runner.stop()
            for key in list(self._takes):
                if key[1] == project_id:
                    del self._takes[key]


def install_live_routes(
    app: FastAPI,
    *,
    api: str,
    services: Any,
    store: Callable[[], podcast_schema.PodcastStore],
    scenario_store: Callable[[], podcast_live.LiveScenarioStore],
    project_payload: Callable[[str, str], dict[str, Any]],
    launch_job: Callable[..., PageRun],
    live_manager: LiveSessionManager,
    writer_kwargs: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """Register Live Studio Scenario CRUD, LLM generator, prepare/save, MP3 stream, and WebSocket routes."""

    def _host_names_for_project(project_id: str | None) -> tuple[str, str]:
        if project_id:
            try:
                proj = store().load(project_id)
                return (
                    str(proj["speakers"]["host_a"].get("name") or "Alex"),
                    str(proj["speakers"]["host_b"].get("name") or "Maya"),
                )
            except Exception:
                pass
        return ("Alex", "Maya")

    @app.get(f"{api}/live/scenarios", include_in_schema=False)
    @guarded
    def list_live_scenarios_route(request: Request):
        owner_of(request)
        return {"scenarios": scenario_store().list_scenarios()}

    @app.post(f"{api}/live/scenarios", include_in_schema=False)
    @guarded
    def create_live_scenario_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        scn_store = scenario_store()
        created = scn_store.create(body)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Saved live scenario "{created["name"]}".',
        }

    @app.patch(f"{api}/live/scenarios/{{scenario_id}}", include_in_schema=False)
    @guarded
    def update_live_scenario_route(scenario_id: str, request: Request, body: dict = Body(...)):
        owner_of(request)
        scn_store = scenario_store()
        updated = scn_store.update(scenario_id, body)
        return {
            "scenario": updated,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Updated live scenario "{updated["name"]}".',
        }

    @app.delete(f"{api}/live/scenarios/{{scenario_id}}", include_in_schema=False)
    @guarded
    def delete_live_scenario_route(scenario_id: str, request: Request):
        owner_of(request)
        scn_store = scenario_store()
        scn_store.delete(scenario_id)
        return {
            "deleted": scenario_id,
            "scenarios": scn_store.list_scenarios(),
            "status": "Deleted live scenario.",
        }

    @app.post(f"{api}/live/scenarios/reset", include_in_schema=False)
    @guarded
    def reset_live_scenarios_route(request: Request):
        owner_of(request)
        restored = scenario_store().reset_defaults()
        return {
            "scenarios": restored,
            "status": "Restored built-in Live Studio scenarios.",
        }

    @app.post(f"{api}/live/scenarios/prompt", include_in_schema=False)
    @guarded
    def live_scenario_prompt_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        prompt = planner.build_live_scenario_prompt(**_scenario_options(body, name_a, name_b))
        return {"prompt": prompt}

    @app.post(f"{api}/live/scenarios/parse", include_in_schema=False)
    @guarded
    def live_scenario_parse_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        parsed = planner.parse_live_scenario_reply(
            str(body.get("reply") or ""),
            fallback_language=str(body.get("language") or "auto"),
            host_a_name=name_a,
            host_b_name=name_b,
        )
        scn_store = scenario_store()
        created = scn_store.create(parsed)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Parsed & saved live scenario "{created["name"]}".',
        }

    @app.post(f"{api}/live/scenarios/generate", include_in_schema=False)
    @guarded
    def live_scenario_generate_route(request: Request, id: str | None = None, body: dict = Body(...)):
        owner = owner_of(request)
        name_a, name_b = _host_names_for_project(id)
        with owner_context(owner):
            generated = planner.generate_live_scenario(
                **_scenario_options(body, name_a, name_b),
                **writer_kwargs(body),
            )
        scn_store = scenario_store()
        created = scn_store.create(generated)
        return {
            "scenario": created,
            "scenarios": scn_store.list_scenarios(),
            "status": f'Generated & saved live scenario "{created["name"]}".',
        }

    @app.post(f"{api}/live/prepare", include_in_schema=False)
    @guarded
    def live_prepare_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        session = session_of(request)
        proj = store().load(id)
        serving = proj.get("serving") or {}
        has_remote = bool(str(serving.get("endpoint_url") or "").strip())
        is_cloud = podcast_schema.is_cloud_serving_backend(serving.get("backend"))
        if is_cpu_only() and not has_remote and not is_cloud:
            raise H3Error(
                "Live Studio requires Studio (GPU), a cloud backend (Gemini Live), or a configured remote Haru Server URL. "
                "You can still author and generate Live Scenarios here in Workshop."
            )
        rt = services.runtime()
        cfg = haru_serving.HaruServerConfig.from_project(proj)
        human_role = str((body or {}).get("human_role") or "").strip().lower()
        if not is_cloud:
            if human_role in {"host_a", "host_b"}:
                ai_role = "host_b" if human_role == "host_a" else "host_a"
                ai_cfg = proj["speakers"][ai_role]
                ai_preset = str(ai_cfg.get("preset_id") or "").strip()
                if ai_preset:
                    podcast_speakers.resolve_preset_audio(ai_preset, rt)
                elif vh_live.backend_requires_voice_preset(cfg.backend):
                    ai_lbl = "Host A" if ai_role == "host_a" else "Host B"
                    raise H3Error(
                        f"{ai_lbl} ({ai_cfg.get('name') or ai_lbl}) needs a bound Voice Preset in Step 2 "
                        f"for {vh_live.backend_display_name(cfg.backend)}."
                    )
            else:
                # Validate both speaker presets before warming up Haru.
                podcast_speakers.resolve_preset_audio(proj["speakers"]["host_a"].get("preset_id") or "", rt)
                podcast_speakers.resolve_preset_audio(proj["speakers"]["host_b"].get("preset_id") or "", rt)

        with owner_context(owner):
            srv = haru_serving.shared_haru_server(rt, cfg)
            if srv.healthy(timeout=1.0) and not srv.sleeping:
                return {"ready": True, "vram": haru_serving.vram_lifecycle_status(proj)}
            if is_cloud:
                srv.ensure_ready(None, report=lambda _m: None)
                return {"ready": True, "vram": haru_serving.vram_lifecycle_status(proj, fresh=True)}

        engine_name = (
            "AmphionLive"
            if cfg.backend == "amphion_live"
            else (
                "Fish Realtime1-Mini"
                if cfg.backend == "fish_realtime1_mini"
                else (
                    "MiniCPM-o 5.5"
                    if cfg.backend == "minicpm_o"
                    else (
                        "Gemini Live 1"
                        if cfg.backend == "gemini_live"
                        else ("Gemini Live Duplex 1" if cfg.backend == "gemini_live_duplex" else "Haru")
                    )
                )
            )
        )

        def _do(active_run: PageRun):
            srv.ensure_ready(
                services.free_gpu,
                hf_token=services.hf_token(),
                report=lambda m: setattr(active_run, "status", m),
            )
            active_run.message = f"{engine_name} server is warm and ready for Live Simulator."
            active_run.status = "Done."
            yield active_run.status

        run = launch_job(
            owner=owner,
            session=session,
            project_id=id,
            kind="render",
            family="podcast_haru",
            values=[id, "live_prepare"],
            status=f"Preparing {engine_name} for Live Simulator…",
            work_gen=_do,
        )
        return {"ready": False, "run": run.public(id)}

    @app.post(f"{api}/live/save", include_in_schema=False)
    @guarded
    def live_save_route(id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        st = store()
        # A second request must see the first save consume the recording.
        with podcast_schema.path_lock(st.project_dir(id) / "live-save"):
            sid, snapshot = live_manager.snapshot_take(owner, id, expected_session_id=body.get("session_id"))
            target_scene_id = str(body.get("target_scene_id") or "").strip()
            saved = podcast_live.save_live_take_to_project(
                st,
                id,
                snapshot,
                chapter_title=str(body.get("title") or "").strip(),
                target_scene_id=target_scene_id,
            )
            live_manager.consume_take(owner, id, sid)
        if saved.get("mode") == "take":
            arch = str(saved.get("archived_take_id") or "")
            arch_note = f"; previous take archived as {arch}" if arch else ""
            status_msg = f"Saved live take to {saved['scene_id']} ({saved['duration_s']:.1f}s dual stems{arch_note})."
        else:
            status_msg = f"Saved live recording as {saved['scene_id']} ({saved['duration_s']:.1f}s isolated dual stems)."
        return {
            **project_payload(owner, id),
            "projects": st.list_projects(),
            "saved_scene_id": saved["scene_id"],
            "saved_mode": saved.get("mode", "chapter"),
            "archived_take_id": saved.get("archived_take_id", ""),
            "status": status_msg,
        }

    @app.get(f"{api}/live/stream.mp3", include_in_schema=False)
    async def live_stream_mp3_route(id: str, sid: str, request: Request):
        owner = owner_of(request)
        runner = live_manager.get_session(owner, id, sid)
        if runner is None:
            raise HTTPException(status_code=404, detail="Live MP3 stream not found")
        sub_q = runner.subscribe_mp3()

        async def _iter_mp3():
            loop = asyncio.get_running_loop()
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        chunk = await loop.run_in_executor(None, lambda: sub_q.get(timeout=0.5))
                    except std_queue.Empty:
                        if runner.stop_event.is_set():
                            break
                        continue
                    if chunk is None:
                        break
                    yield chunk
            finally:
                runner.unsubscribe_mp3(sub_q)

        return StreamingResponse(
            _iter_mp3(),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket(f"{api}/live/ws")
    async def live_ws_route(ws: WebSocket, id: str):
        try:
            owner = owner_of(ws)
        except Exception:
            await ws.close(code=1008, reason="Unauthorized")
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=256)
        runner: podcast_live.LiveSimulatorRunner | None = None
        worker_thread: threading.Thread | None = None

        def _enqueue(kind: str, payload: Any) -> None:
            def _put() -> None:
                if out_q.full():
                    # Never drop MP3 audio bytes or control events; only shed stale frame meter JSON if backlogged.
                    if kind == "json" and isinstance(payload, dict) and payload.get("type") == "frame":
                        return
                    try:
                        out_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    out_q.put_nowait((kind, payload))
                except asyncio.QueueFull:
                    pass

            loop.call_soon_threadsafe(_put)

        def _push(ev: dict[str, Any] | None) -> None:
            _enqueue("eof", None) if ev is None else _enqueue("json", ev)

        def _push_audio(chunk: bytes) -> None:
            _enqueue("bytes", chunk)

        try:
            init_msg = await ws.receive_json()
            if init_msg.get("type") != "start":
                await ws.send_json({"type": "error", "error": "Expected initial 'start' message."})
                await ws.close(code=1003)
                return

            st = store()
            proj = st.load(id)
            serving = proj.get("serving") or {}
            has_remote = bool(str(serving.get("endpoint_url") or "").strip())
            is_cloud = podcast_schema.is_cloud_serving_backend(serving.get("backend"))
            if is_cpu_only() and not has_remote and not is_cloud:
                await ws.send_json({
                    "type": "error",
                    "error": "Live Studio requires Studio (GPU), a cloud backend (Gemini Live), or a configured remote Haru Server URL.",
                })
                await ws.close(code=1008)
                return
            rt = services.runtime()
            default_dir = podcast_live.LiveDirection(
                topic=str(proj.get("topic_or_draft") or proj.get("title") or ""),
                background="",
                relationship=str(proj.get("relationship") or ""),
                persona_a=str(proj["speakers"]["host_a"].get("speaking_style") or ""),
                persona_b=str(proj["speakers"]["host_b"].get("speaking_style") or ""),
                first_speaker="host_a",
            )
            direction = podcast_live.LiveDirection.from_dict(init_msg, fallback=default_dir)
            pace_rt = bool(init_msg.get("pace_realtime", True))
            max_ticks = int(init_msg["max_ticks"]) if init_msg.get("max_ticks") is not None else None
            transport = str(init_msg.get("audio_transport") or "ws_mp3").strip().lower()
            audio_mode = "pcm16" if transport == "pcm16" else "mp3"
            bitrate_kbps = int(init_msg.get("bitrate_kbps") or podcast_live.LIVE_MP3_BITRATE_KBPS)
            human_role = str(init_msg.get("human_role") or "").strip().lower()

            if human_role in {"host_a", "host_b"}:
                runner = podcast_live.LiveInteractiveHostRunner(
                    proj,
                    rt,
                    direction,
                    human_role=human_role,
                    vad_mode=str(init_msg.get("vad_mode") or "auto"),
                    on_event=_push,
                    vol_a=float(init_msg.get("vol_a", 1.0)),
                    vol_b=float(init_msg.get("vol_b", 1.0)),
                    mute_a=bool(init_msg.get("mute_a", False)),
                    mute_b=bool(init_msg.get("mute_b", False)),
                    anti_loop=bool(init_msg.get("anti_loop", True)),
                )
            else:
                runner = podcast_live.LiveSimulatorRunner(
                    proj,
                    rt,
                    direction,
                    on_event=_push,
                    on_audio_chunk=_push_audio if transport == "ws_mp3" else None,
                    audio_mode=audio_mode,
                    bitrate_kbps=bitrate_kbps,
                    vol_a=float(init_msg.get("vol_a", 1.0)),
                    vol_b=float(init_msg.get("vol_b", 1.0)),
                    mute_a=bool(init_msg.get("mute_a", False)),
                    mute_b=bool(init_msg.get("mute_b", False)),
                    anti_loop=bool(init_msg.get("anti_loop", True)),
                )
            # Re-verify project existence under manager lock in case deletion raced runner setup.
            live_manager.register(owner, id, runner, verify_project=lambda: st.load(id))

            def _run_worker() -> None:
                try:
                    assert runner is not None
                    with owner_context(owner):
                        runner.run(pace_realtime=pace_rt, max_ticks=max_ticks)
                except Exception as exc:
                    print(f"[podcast:live] ERROR: {exc}", flush=True)
                    _push({"type": "error", "error": str(exc)})
                finally:
                    _push({"type": "ended", "duration_s": round(runner.record.duration_seconds, 2) if runner else 0.0})
                    _push(None)

            worker_thread = threading.Thread(target=_run_worker, name="podcast-live-sim", daemon=True)
            worker_thread.start()

            async def _sender() -> None:
                while True:
                    kind, payload = await out_q.get()
                    if kind == "eof":
                        break
                    if kind == "bytes":
                        await ws.send_bytes(payload)
                    else:
                        await ws.send_json(payload)

            async def _receiver() -> None:
                assert runner is not None
                while True:
                    packet = await ws.receive()
                    if packet.get("type") == "websocket.disconnect":
                        break
                    raw_bytes = packet.get("bytes")
                    if raw_bytes is not None:
                        push_mic = getattr(runner, "push_user_pcm16", None)
                        if callable(push_mic):
                            push_mic(raw_bytes)
                        continue
                    raw_text = packet.get("text")
                    if raw_text is None:
                        continue
                    try:
                        msg = json.loads(raw_text)
                    except Exception:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    mtype = str(msg.get("type") or "")
                    if mtype == "pivot":
                        runner.request_pivot(msg, immediate=bool(msg.get("immediate", False)))
                    elif mtype == "nudge":
                        runner.request_fresh_angle(str(msg.get("nudge") or ""))
                    elif mtype == "trigger_beat":
                        runner.request_beat_trigger(msg)
                    elif mtype == "user_text":
                        send_txt = getattr(runner, "send_user_text", None)
                        if callable(send_txt):
                            send_txt(str(msg.get("text") or ""))
                    elif mtype == "user_turn_end":
                        end_turn = getattr(runner, "signal_user_turn_end", None)
                        if callable(end_turn):
                            end_turn()
                    elif mtype == "mix":
                        runner.update_mix(
                            vol_a=msg.get("vol_a"),
                            vol_b=msg.get("vol_b"),
                            mute_a=msg.get("mute_a"),
                            mute_b=msg.get("mute_b"),
                        )
                    elif mtype == "config":
                        if "anti_loop" in msg:
                            runner.set_anti_loop(bool(msg["anti_loop"]))
                    elif mtype == "stop":
                        runner.stop()
                        # Keep listening for disconnect while _sender drains the final `ended` event.

            send_task = asyncio.create_task(_sender())
            recv_task = asyncio.create_task(_receiver())
            done, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
            if runner is not None:
                runner.stop()
            for task in pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, WebSocketDisconnect):
                    pass
            for task in done:
                exc = task.exception() if not task.cancelled() else None
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    raise exc
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            print(f"[podcast:live_ws] ERROR: {exc}", flush=True)
            try:
                await ws.send_json({"type": "error", "error": str(exc)})
            except Exception:
                pass
        finally:
            if runner is not None:
                runner.stop()
                live_manager.unregister(runner)
            if worker_thread is not None and worker_thread.is_alive():
                worker_thread.join(timeout=5.0)
            try:
                await ws.close()
            except Exception:
                pass
