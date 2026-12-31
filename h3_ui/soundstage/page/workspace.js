import {createProduction} from "./production.js";
import {createReviewMode} from "./review.js";
import {atTime, bindEditing} from "./editing.js";
import {createPlayback, mixAudioUrl} from "./mix_audio.js";
import {activeSpeech, highlightWords, shotStartTime} from "./stage.js";
import {DEFAULT_DIALOGUE_STYLE, createDialogueStage, isNarratorSpeaker} from "./dialogue_stage.js";
import {createScript} from "./script.js";
import {createScriptView} from "./scriptview.js";
import {createJump} from "./jump.js";
import {createCast, takePicker} from "./cast.js";
import {createMix, lineTakes} from "./mix.js";
import {exportStats} from "./export_settings.js";
import {createVideo} from "./video.js";
import {createLibrary} from "./library.js";
import {createBatch} from "./batch.js";
import {computeGenerationOverview, createGenerationCenter} from "./generation_center.js";
import {createLayout, readPref, writePref} from "./layout.js";
import {createProjects} from "./project.js";
import {createApi, createPoller, interruptedRun, submitAudioRun, StaleResponse} from "./transport.js";

// The Soundstage page: a saved project's mix, its lines and takes, played and reviewed in the browser.
// Playing, seeking and picking a line ask the server for nothing; speaking runs as a job the page polls.
export function startWorkspace() {
  "use strict";
  const API = "/soundstage/api";
  const POLL_MS = 1500;
  const LAST_PROJECT = "h3-soundstage-project";
  const FILTERS = [["all", "All"], ["new", "New"], ["reused", "Reused"], ["flagged", "Flagged"]];
  const STATUS_LABELS = {new: "New", reused: "Reused", flagged: "Flagged"};
  const $ = (id) => document.getElementById(id);
  const mixAudio = $("mix-audio");
  const mixVideo = $("mix-video");
  // The player plays the mix, or its illustrated video, which carries the same soundtrack.
  let mix = mixAudio;
  const takeAudio = $("take-audio");
  const previewAudio = $("preview-audio");

  const state = {boot: null, project: null, picked: 0, filter: "all", run: null, busy: false,
                 screen: "script", saving: null, writing: false, writerResult: null,
                 estimate: null, estimateTimer: null, castRun: null, castPick: null, castSource: null, castSoundFilter: "all",
                 videoRun: null, shotPick: 0, illustrateView: "shots", shotFilter: "all", planReply: ""};
  const SCREENS = ["script", "cast", "mix", "illustrate", "timeline"];
  // The steps that show the mix player; it moves to whichever of them is open.
  const PLAYER_SCREENS = ["mix", "illustrate", "timeline"];
  const DOCKED_PLAYER_SCREENS = ["script", "cast", "mix", "illustrate"];

  // -- Helpers ---------------------------------------------------------------
  const NO_GPU = "This needs the GPU: open the project in Studio to run it.";

  function hasGpuCapability(cap) {
    if (!state.boot) return true;
    if (state.boot.gpu) return true;
    if (cap === "voice_design") return Boolean(state.boot.voice_design_gpu);
    if (cap === "stable_audio") return Boolean(state.boot.stable_audio_gpu);
    if (cap === "align") return Boolean(state.boot.align_gpu);
    return false;
  }

  function h(tag, attrs = {}, ...children) {
    const element = document.createElement(tag);
    if (attrs["data-gpu"] !== undefined && !hasGpuCapability(attrs["data-gpu"])) {
      attrs = {...attrs, disabled: true, title: NO_GPU};
    }
    for (const [key, value] of Object.entries(attrs)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") element.className = value;
      else if (key === "style") {
        if (typeof value === "string") {
          element.style.cssText = value;
        } else {
          for (const [name, setting] of Object.entries(value)) {
            if (name.startsWith("--")) element.style.setProperty(name, String(setting));
            else element.style[name] = setting;
          }
        }
      }
      else if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
      // A textarea ignores a value attribute; every field takes the property.
      else if (key === "value") element.value = value;
      else if (key in element && typeof value !== "string") element[key] = value;
      else element.setAttribute(key, value === true ? "" : value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      element.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return element;
  }

  function svg(path, size = 16, fill = false) {
    const ns = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(ns, "svg");
    icon.setAttribute("width", size);
    icon.setAttribute("height", size);
    icon.setAttribute("viewBox", "0 0 24 24");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("fill", fill ? "currentColor" : "none");
    if (!fill) {
      icon.setAttribute("stroke", "currentColor");
      icon.setAttribute("stroke-width", "2");
      icon.setAttribute("stroke-linecap", "round");
    }
    const shape = document.createElementNS(ns, "path");
    shape.setAttribute("d", path);
    icon.append(shape);
    return icon;
  }
  const ICONS = {
    play: "M7 4v16l13-8z",
    pause: "M6 4h4v16H6zM14 4h4v16h-4z",
    prev: "m15 6-6 6 6 6",
    next: "m9 6 6 6-6 6",
  };

  function clock(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
    const whole = Math.floor(seconds);
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  }

  let projectEpoch = 0;
  const scope = () => `${state.project?.name || ""}:${projectEpoch}`;
  const api = createApi(API, scope);
  const named = (path, name = state.project.name) => `${path}${path.includes("?") ? "&" : "?"}name=${encodeURIComponent(name)}`;
  const offline = new Set();
  const poller = (step, options = {}) => createPoller(async again => {
    await step(again);
    if (offline.delete(step)) $("ss-reconnect").hidden = !offline.size;
  }, {
    delay: POLL_MS, scope, failed: (error) => {
      offline.add(step);
      $("ss-reconnect").hidden = false;
      $("ss-reconnect").title = error.message;
    }, ...options,
  });

  /** Say how a run that was going ended. */
  const toastEnded = (run) => toast(run?.error ? `Stopped: ${run.error}` : (run?.status || "Done."));

  let toastTimer = null;
  function toast(message) {
    const box = $("toast");
    box.textContent = message;
    clearTimeout(toastTimer);
    // Shown again each time, so it lands above a window opened since the last message.
    if (box.matches(":popover-open")) box.hidePopover();
    box.showPopover();
    toastTimer = setTimeout(() => { if (box.matches(":popover-open")) box.hidePopover(); }, 5000);
  }

  const toneColor = (tone) => `var(--tone-${tone})`;
  function speakerTone(name) {
    const speaker = state.project?.result?.speakers.find((item) => item.name === name);
    return speaker ? speaker.tone : "narrator";
  }

  // -- Derived data ----------------------------------------------------------
  /** Rows so that clips playing at the same time stack instead of overlapping. */
  function rows(spans) {
    const ends = [];
    const placed = spans.map(() => 0);
    [...spans.keys()].sort((a, b) => spans[a].start - spans[b].start).forEach((index) => {
      const {start, end} = spans[index];
      let row = ends.findIndex((last) => last <= start + 0.01);
      if (row < 0) { row = ends.length; ends.push(end); } else { ends[row] = end; }
      placed[index] = row;
    });
    return {placed, count: Math.max(ends.length, 1)};
  }

  // -- Rendering -------------------------------------------------------------
  function renderProjectSelection() {
    $("project").value = openingProject ?? state.project?.name ?? "";
    $("project-state").textContent = openingProject !== null ? "Opening…" : state.project?.result ? "Generated" : "Draft";
  }

  function renderHeader() {
    const select = $("project");
    select.replaceChildren(...state.boot.projects.map((project) =>
      h("option", {value: project.name},
        project.name + (project.generated ? "" : " · Draft"))));
    renderProjectSelection();
    const gpu = $("gpu");
    const hasLocalCast = Boolean(state.boot.voice_design_gpu || state.boot.stable_audio_gpu);
    gpu.dataset.ready = String(Boolean(state.boot.gpu || hasLocalCast));
    gpu.textContent = state.boot.gpu ? "GPU ready" : hasLocalCast ? "Local GPU · Cast & SFX" : "Prepare only";
    gpu.title = state.boot.gpu
      ? ""
      : hasLocalCast
        ? "Local GPU active for VoiceDesign, Stable Audio SFX and word alignment. Speech rendering needs full Studio GPU."
        : "No GPU here: write, cast and manage voices, then speak the project in Studio.";
    const engineChip = $("engine-chip");
    if (engineChip) {
      const engId = state.project?.settings?.tts_engine || "drama3";
      const eng = state.boot.tts_engines?.find((item) => item.id === engId);
      engineChip.hidden = !eng;
      if (eng) {
        engineChip.textContent = `${eng.label} ↗`;
        engineChip.title = `Speech engine: ${eng.label} — click to open Speech settings`;
      }
    }
    layout.renderScriptOverview(state.project, state.estimate);
  }

  function renderSteps() {
    const project = state.project;
    for (const screen of SCREENS) {
      const step = $(`step-${screen}`);
      if (screen === state.screen) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    }
    $("script-summary").textContent = project.lines ? `${project.lines} line${project.lines === 1 ? "" : "s"}` : "No script yet";
    $("step-script").dataset.state = project.lines ? "done" : "needs";
    const readiness = generationCenter.summary();
    const missing = readiness.cast.voicesTotal - readiness.cast.voicesReady;
    const sounds = project.sounds.length;
    const silent = project.sounds.filter((sound) => !sound.ready).length;
    const parts = [!readiness.cast.voicesTotal ? "No cast yet"
                   : missing ? `${missing} voice${missing > 1 ? "s" : ""} missing`
                   : `${readiness.cast.voicesTotal} voice${readiness.cast.voicesTotal === 1 ? "" : "s"}`];
    if (sounds) parts.push(silent ? `${silent} sound${silent > 1 ? "s" : ""} to make` : `${sounds} sounds`);
    $("cast-summary").textContent = parts.join(" · ");
    $("step-cast").dataset.state = readiness.cast.ready && (!readiness.music.enabled || readiness.music.ready) ? "done" : "needs";
    const result = project.result;
    $("mix-summary").textContent = result ? `${clock(result.duration)} · ${result.takes.length} takes` : "Not spoken yet";
    $("step-mix").dataset.state = readiness.mixReady ? "done" : "needs";
    if (result?.script_outdated) $("mix-summary").textContent = "Script changed";
    else if (result && readiness.music.pending) $("mix-summary").textContent = "Remix pending";
    // Illustrate is there only where images can be drawn or played.
    $("step-illustrate").hidden = !state.boot.video;
    $("step-illustrate").previousElementSibling.hidden = !state.boot.video;
    const pictures = state.boot.video ? illustrateSummary() : {text: "", state: null};
    $("illustrate-summary").textContent = pictures.text;
    if (readiness.videoSlots.planned) $("illustrate-summary").textContent += ` · ${readiness.videoSlots.planned} videos pending`;
    if (pictures.state) $("step-illustrate").dataset.state = readiness.visuals.ready ? "done" : "needs";
    else delete $("step-illustrate").dataset.state;
    const timelineSummary = $("timeline-summary");
    if (timelineSummary) {
      const planCount = project.video?.plan?.rows?.length || 0;
      timelineSummary.textContent = result
        ? `${clock(result.duration)}${planCount ? ` · ${planCount} shots` : ""}`
        : "Not spoken yet";
      if (readiness.mixReady && (!readiness.visuals.available || (readiness.canRender && readiness.exportInfo.current))) $("step-timeline").dataset.state = "done";
      else delete $("step-timeline").dataset.state;
    }
    layout.renderScriptOverview(state.project, state.estimate);
    generationCenter.render();
  }

  // -- Subtitles on the video: shown or hidden (C), and their size ------------
  function saveVideo(body, {later = false} = {}) {
    saves.queue(state.project.name, "video", body, later ? 700 : 0);
  }
  const flushStage = () => flushEdits();

  async function videoCall(path, body) {
    const owner = scope();
    try {
      await flushStage();
      const data = await api(named(path), {method: "POST", body: body ?? {}});
      if (owner !== scope()) return null;
      if (data.video_run) state.videoRun = data.video_run;
      if (data.video) state.project.video = data.video;
      if (data.message) toast(data.message);
      renderVideo();
      renderSteps();
      renderActions();
      if ((path.startsWith("/project/video/effects/") || path === "/project/video/stock") && data.video) {
        renderPlayer();
        sync();
      }
      if (state.videoRun?.active) pollVideo();
      return data;
    } catch (error) {
      toast(error.message);
      return null;
    }
  }

  const planShots = () => videoCall("/project/video/plan", {writer: writerService()});
  /** Draw ``only`` the shots it names: "missing", "all" or a list of shot indexes. */
  const drawImages = (only = "missing", shot_ids) => videoCall("/project/video/draw", {only, shot_ids});
  /** Draw style previews with the project's image model: "missing" or a list of preset names. */
  const drawPreviews = (presets = "missing") => videoCall("/project/video/preview", {presets});
  /** Estimate missing depth maps for drawn stills with the selected depth model. */
  const generateDepth = (body = {}) => videoCall("/project/video/depth", body);
  /** Estimate missing MoGe-3 surface normal maps for drawn stills with the selected normal model. */
  const generateNormal = (body = {}) => videoCall("/project/video/normal", body);

  /** Change the plan (a shot's prompt or transition, or how a subject looks); drawn shots it touches show as changed. */
  // A separate channel per operation preserves nested changes (video rect, window, etc.)
  // in submission order, even when several controls edit the same shot.
  let planSequence = 0;
  function editPlan(kind, body) {
    const name = state.project.name;
    const shotId = kind === "shot" ? state.project.video?.plan?.rows?.[body.index]?.shot_id : null;
    saves.queue(name, `plan:${kind}:${Date.now()}-${++planSequence}`, {body, shotId}, 0);
    return saves.flush(name).then(() => true, () => false);
  }
  const editShot = (body) => editPlan("shot", body);
  const editSubject = (body) => editPlan("subject", body);
  let savePending = false;
  async function runSaveVideoToMedia(includeEffects) {
    if (savePending || videoRunning("save")) return;
    savePending = true;
    const btn = $("video-file");
    if (btn && btn.tagName === "BUTTON") {
      btn.disabled = true;
      btn.textContent = "Saving to Media…";
    }
    try {
      await videoCall("/project/video/save", {include_effects: includeEffects});
      renderPlayer();
      sync();  // A new player shows nothing until it is painted at the playhead.
    } finally {
      savePending = false;
    }
  }
  async function saveVideoToMedia(includeEffects) {
    if (savePending || videoRunning("save")) return;
    if (state.review) {
      const overview = computeGenerationOverview(state.project, state.boot, {
        writing: state.writing,
        run: state.run,
        castRun: state.castRun,
        videoRun: state.videoRun,
      });
      await state.review.confirmExport(overview, () => runSaveVideoToMedia(includeEffects));
      return;
    }
    await runSaveVideoToMedia(includeEffects);
  }
  const interruptVideo = () => videoCall("/project/video/interrupt");

  /** Put ``text`` on the clipboard. The clipboard API is missing on a plain-HTTP page served from
   *  another machine and can be refused, so a selected hidden text box copies it instead; that box
   *  goes in the open window, if any, since the page behind a modal window can't be selected. */
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch (error) {
      const box = h("textarea", {value: text, readonly: true, "aria-hidden": "true",
                                 style: {position: "fixed", top: "0", left: "0", width: "1px", height: "1px", opacity: "0"}});
      (document.querySelector("dialog[open]") || document.body).append(box);
      box.focus({preventScroll: true});
      box.select();
      box.setSelectionRange(0, text.length);
      const copied = document.execCommand("copy");
      box.remove();
      if (!copied) throw error;
    }
  }

  /** Copy the full planner prompt; true once it's on the clipboard. */
  async function copyPlannerPrompt() {
    try {
      await flushEdits();
      const {prompt} = await api(named("/project/video/prompt"), {method: "POST"});
      await copyText(prompt);
      toast("Planner prompt copied. Paste it into any chat model.");
      return true;
    } catch (error) {
      toast(`Could not copy the prompt: ${error.message}`);
      return false;
    }
  }

  async function applyPlannerReply() {
    const data = await videoCall("/project/video/reply", {reply: $("plan-reply")?.value || ""});
    if (data) {
      state.planReply = "";
      if ($("plan-reply")) $("plan-reply").value = "";
    }
    return Boolean(data);
  }

  async function copyEffectsPrompt(action, body) {
    const data = await videoCall(`/project/video/effects/${action}`, body);
    if (!data?.prompt) return;
    try {
      await copyText(data.prompt);
      toast("Effects prompt copied.");
    } catch (error) {
      toast(`Could not copy the prompt: ${error.message}`);
    }
  }

  const pollVideo = poller(async (again) => {
    const name = state.project.name;
    const project = await api(named("/project", name));
    if (state.project.name !== name) return;
    const before = state.videoRun;
    const hadStills = state.project.video?.stills?.revision;
    state.videoRun = project.video_run;
    reconcile(project);
    if (project.video?.stills?.revision !== hadStills && project.video?.stills?.shots?.length) {
      loadVideoSource();
      renderSteps();
      renderPlayer();
      sync();
    }
    if (project.video_run?.active) { renderVideo(); renderActions(); again(); return; }
    if (before?.active) {
      const run = project.video_run;
      if (run?.kind === "save" && !run.error && run.elapsed_seconds != null) {
        toast(run.status + " · " + exportStats(clock, run.elapsed_seconds, run.rendered_seconds));
      } else toastEnded(run);
    }
    loadVideoSource();
    renderVideo();
    renderSteps();
    renderActions();
    renderPlayer();
    sync();
  });

  /** Load the rendered video only for a mix that has no stills to slide; otherwise the page never fetches it. */
  function loadVideoSource() {
    const source = visualSource();
    if (source === "file") {
      const latest = state.project.video.latest;
      if (mixVideo.dataset.url !== latest.url) {
        mixVideo.src = latest.url;
        mixVideo.dataset.url = latest.url;
      }
    } else if (mixVideo.dataset.url) {
      mixVideo.pause();
      mixVideo.removeAttribute("src");
      delete mixVideo.dataset.url;
      mixVideo.load();
    }
    // Keep the player on what can show now: the stills play on the mix's audio.
    const player = source === "file" ? mixVideo : mixAudio;
    if (player !== mix) {
      const time = mix.currentTime || 0;
      playback.pause();
      mix = player;
      try { mix.currentTime = time; } catch { /* Not loaded yet. */ }
    }
  }

  // -- Word timing -----------------------------------------------------------
  function renderWordRepair() {
    const box = $("word-repair");
    const result = state.project.result;
    if (!result || !result.lines.length) { box.replaceChildren(); return; }
    const timed = result.lines.filter((line) => line.words).length;
    const aligning = isRunning() && state.run.task === "words";
    box.replaceChildren(
      h("span", {class: "small"}, h("strong", {}, "Word timing: "),
        timed === result.lines.length ? `every line (${timed})` : `${timed} of ${result.lines.length} lines`),
      h("span", {class: "muted small"}, "Times this mix's words from its saved takes, without speaking or remixing. "
        + "Lines already timed are kept; missing ones are tried again."),
      h("button", {type: "button", class: "btn btn-small", style: {alignSelf: "flex-start"},
                   "data-gpu": "align", disabled: isRunning() || !(state.boot.gpu || state.boot.align_gpu), onclick: repairWords},
        aligning ? "Aligning…" : timed ? "Repair word timing" : "Time every word"));
  }

  // Guard the save and POST as well as the running job against double clicks.
  function startRun(path, makeBody, render, task = path.slice(1)) {
    return submitAudioRun({
      state, key: "run", pending: {task}, flush: flushStage,
      submit: async () => {
        const body = makeBody();
        if (!body) return;
        const {run} = await api(named(path), {method: "POST", body});
        return run;
      },
      poll: () => {
        if (state.run.auto) autoRevision = state.run.revision ?? 0;
        poll();
      },
      render: () => { renderActions(); render(); },
      failed: (error) => toast(error.message),
    });
  }

  const repairWords = () => startRun("/words", () => ({}), renderWordRepair);
  const speak = (action, line, lines = null, speechPick = null) => startRun(
    "/speak",
    () => ({action, line, ...(lines ? {lines} : {}), ...(speechPick ? {speech_pick: speechPick} : {}), writer: writerService()}),
    () => { renderInspector(); renderFilters(); }, action,
  );

  const AUTO_STAGES = {script: "Script", cast: "Voices and sounds", music: "Background music", speak: "Speaking", plan: "Planning shots", illustrate: "Illustrating", vfx: "4B VFX", layers: "4C 2.5D Layers"};
  function autoRunning() { return Boolean(state.run?.active && state.run.auto); }

  function renderAuto() {
    const running = autoRunning();
    $("auto-status").hidden = !running;
    $("auto-split").hidden = running;
    if (running) {
      $("auto-status-text").textContent = `Auto · ${AUTO_STAGES[state.run.stage] || "Starting"}: ${state.run.status || "…"}`;
    }
    $("auto").disabled = !state.boot.gpu || isRunning() || castRunning();
    $("auto").title = !state.boot.gpu ? "Auto needs the GPU: open Soundstage in Studio."
      : "Rewrite the script if it needs it, make every missing voice and sound, then speak";
  }

  async function startAuto() {
    $("auto-menu").open = false;
    return startRun("/auto", () => {
      if (castRunning()) return;
      const text = state.project?.script?.text || "";
      const hasNamedLines = text.split("\n").some((line) => NAME.test(line));
      const hasShotPlan = Boolean(state.project?.video?.plan?.rows?.length);
      if (!state.project?.script?.prepared && !state.project?.result && hasNamedLines) {
        if (hasShotPlan) {
          return {writer: writerService(), stages: ["cast_and_audio", "speech", "illustrate", "vfx_layers"]};
        }
        if (!confirm("This script already has speaker lines (Draft).\n\nPress OK to produce your exact script without rewriting, or Cancel to stop (use Rewrite script if you want AI to rewrite it first).")) {
          return;
        }
        return {writer: writerService(), stages: ["cast_and_audio", "speech", "illustrate", "vfx_layers"]};
      }
      return {writer: writerService()};
    }, renderAuto);
  }

  function isRunning() { return Boolean(state.run?.active); }
  let autoRevision = 0;

  function generateBackgroundMusic() {
    return startRun("/project/music", () => {
      if (videoRunning() || !state.boot.gpu) return;
      const model = $("music-model")?.value || state.project?.music_model || "music";
      return {writer: writerService(), model};
    }, renderBackgroundMusic, "music");
  }

  async function uploadBackgroundMusic(file) {
    if (!file || isRunning() || videoRunning()) return;
    try {
      await flushEdits();
      const fd = new FormData();
      fd.append("music_name", file.name.replace(/\.[^.]+$/, ""));
      fd.append("description", "");
      fd.append("save_to_library", "true");
      fd.append("file", file);
      const resp = await fetch(`${API}${named("/project/music/upload")}`, {method: "POST", credentials: "same-origin", body: fd});
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || data.detail || "Upload failed");
      reconcile(data);
      musicUpdated();
      renderActions();
      notifyMusicLibrary();
      toast(data.message || "Background music uploaded.");
    } catch (error) {
      toast(error.message);
    } finally {
      const input = $("music-upload-input");
      if (input) input.value = "";
    }
  }

  async function applySavedBackgroundMusic(presetName) {
    if (!presetName || isRunning() || videoRunning()) return;
    try {
      await flushEdits();
      const data = await api(named("/project/music/apply"), {method: "POST", body: {preset_name: presetName}});
      reconcile(data);
      musicUpdated();
      renderActions();
      toast(data.message || `Applied "${presetName}".`);
    } catch (error) {
      toast(error.message);
    }
  }

  async function saveBackgroundMusicToLibrary() {
    if (isRunning() || videoRunning() || !state.project?.background_music) return;
    const suggested = state.project.music_preset || state.project.title || state.project.name || "Background Music";
    const name = prompt("Save background music to shared library (Soundstage & Podcast) as:", suggested);
    if (!name || !name.trim()) return;
    try {
      const data = await api(named("/project/music/save-preset"), {method: "POST", body: {name: name.trim()}});
      reconcile(data);
      musicUpdated();
      notifyMusicLibrary();
      toast(data.message || `Saved "${name.trim()}" to shared library.`);
    } catch (error) {
      toast(error.message);
    }
  }

  async function removeBackgroundMusic() {
    if (isRunning() || videoRunning()) return;
    if (!confirm("Remove the background music track from this project?")) return;
    try {
      await flushEdits();
      const project = await api(named("/project/music"), {method: "DELETE"});
      reconcile(project);
      musicUpdated();
      renderActions();
      toast("Background music removed.");
    } catch (error) {
      toast(error.message);
    }
  }

  function musicUpdated() {
    renderBackgroundMusic();
    if (state.project && loadedMixVersion !== state.project.result?.version) {
      loadMixAudio(state.project.name, state.project.result);
      renderMix();
    }
  }

  function renderTakes(kind, slot, takes) {
    const music = kind === "music";
    const query = `kind=${kind}&slot=${slot}`;
    return takePicker(h, takes, {
      busy: castRunning() || isRunning() || videoRunning(),
      url: (id) => API + named(`/project/take/audio?${query}&id=${encodeURIComponent(id)}`),
      pick: async (id) => {
        const path = music ? "/project/music/take" : `/project/slot/take?${query}`;
        const updated = await castCall(path, {method: "POST", body: {id}});
        if (!updated || updated.name !== state.project?.name) return;
        if (music) musicUpdated();
        renderActions();
      },
    });
  }

  function renderBackgroundMusic() {
    const project = state.project;
    const settings = project.music_settings;
    const history = $("music-takes");
    const key = JSON.stringify([project.name, project.music_takes, castRunning(), isRunning(), videoRunning()]);
    if (history.dataset.key !== key) {
      const picker = renderTakes("music", 0, project.music_takes);
      history.replaceChildren(...(picker ? [picker] : []));
      history.hidden = !picker;
      history.dataset.key = key;
    }
    const models = state.boot.music_models || [
      {id: "music", label: "MiniMax Music 3", available: Boolean(state.boot.background_music)},
      {id: "yue2", label: "YuE2", available: false},
      {id: "ace_music_flash", label: "ACE Music V1 Flash", available: false},
      {id: "stable_audio", label: "Stable Audio 3 Medium", available: false},
    ];
    const enabled = $("music-enabled");
    enabled.checked = settings.music_enabled;
    enabled.disabled = false;
    $("music-controls").hidden = !settings.music_enabled;
    const modelSel = $("music-model");
    if (modelSel) {
      if (modelSel.options.length !== models.length) {
        modelSel.replaceChildren(...models.map((m) =>
          h("option", {value: m.id}, m.available ? m.label : `${m.label} (Studio GPU)`)));
      }
      const chosen = project.music_model && project.music_model !== "upload" && models.some((m) => m.id === project.music_model)
        ? project.music_model
        : (models.find((m) => m.available)?.id || models[0].id);
      if (document.activeElement !== modelSel) modelSel.value = chosen;
    }
    const activeModel = models.find((m) => m.id === (modelSel?.value || project.music_model || "music")) || models[0];
    const musicModelLink = $("music-model-link");
    if (musicModelLink) {
      const musicLabel = project.music_model === "upload" ? "Uploaded track" : (activeModel?.label || "MiniMax Music 3");
      musicModelLink.hidden = false;
      musicModelLink.textContent = `${musicLabel} ↗`;
      musicModelLink.title = `Background music: ${musicLabel} — click to jump to model settings`;
    }
    const canMusic = Boolean(activeModel?.available && (state.boot.gpu || (activeModel.id === "stable_audio" && state.boot.stable_audio_gpu)));
    if (settings.music_enabled) {
      const volume = $("music-volume");
      const ducking = $("music-ducking");
      volume.value = settings.music_volume;
      $("music-volume-value").value = `${volume.value}%`;
      ducking.checked = settings.music_ducking;
      const preview = $("music-preview");
      if (preview) {
        preview.hidden = !project.background_music;
        if (project.background_music) {
          const url = `${API}${named(`/project/music/audio?v=${encodeURIComponent(project.background_music_file || "")}`)}`;
          if (preview.dataset.url !== url) { preview.src = url; preview.dataset.url = url; }
        } else if (preview.dataset.url) {
          preview.pause();
          preview.removeAttribute("src");
          delete preview.dataset.url;
        }
      }
      const genBtn = $("generate-background-music");
      if (genBtn) {
        const makingMusic = isRunning() && (state.run.task === "music" || state.run.stage === "music");
        genBtn.hidden = !state.boot.background_music && !activeModel?.available;
        genBtn.disabled = !canMusic || isRunning() || videoRunning();
        genBtn.textContent = makingMusic ? "Generating track…" : project.background_music ? "Generate new track" : "Generate track";
      }
      const upBtn = $("upload-background-music");
      if (upBtn) upBtn.disabled = isRunning() || videoRunning();
      const libBtn = $("choose-background-music");
      if (libBtn) libBtn.disabled = isRunning() || videoRunning();
      const saveBtn = $("save-background-music");
      if (saveBtn) {
        saveBtn.hidden = !project.background_music;
        saveBtn.disabled = isRunning() || videoRunning();
        saveBtn.textContent = project.music_preset ? `Saved: ${project.music_preset}` : "Save to library";
      }
      const remBtn = $("remove-background-music");
      if (remBtn) {
        remBtn.hidden = !project.background_music;
        remBtn.disabled = isRunning() || videoRunning();
      }
    }
    const status = $("background-music-status");
    const needsMusicGen = settings.music_enabled && !project.background_music;
    status.hidden = !settings.music_enabled && !project.music_pending;
    status.textContent = needsMusicGen && !state.boot.background_music
      ? "Upload a track, pick from the shared Library, or open Soundstage in Studio (GPU) to generate."
      : project.music_pending ? "Remix to apply the changes."
      : !settings.music_volume ? "Background music is muted."
      : project.result ? "Loops under the full timeline." : "Applied when you speak the project.";
    const remix = $("remix-background-music");
    remix.hidden = !project.music_pending;
    remix.disabled = isRunning() || videoRunning() || (needsMusicGen && !canMusic);
    layout.renderCastOverview(project);
  }

  function renderActions() {
    const onScript = state.screen === "script";
    const onCast = state.screen === "cast";
    const onTimeline = state.screen === "timeline";
    const onDockedScreen = DOCKED_PLAYER_SCREENS.includes(state.screen);
    const onMixOrTimeline = state.screen === "mix" || onTimeline;
    const running = isRunning();
    const savingVideo = Boolean(state.videoRun?.active && state.videoRun.kind === "save");
    const castBusyOrError = onCast && (castRunning() || Boolean(state.castRun?.error));
    const busyOrError = running || savingVideo || castBusyOrError || Boolean(state.run?.error) || Boolean(state.videoRun?.active) || Boolean(state.videoRun?.error);
    const showDockedPlayer = onDockedScreen && Boolean(state.project?.result);
    const showTimelineQuickJumps = onTimeline && Boolean(state.project?.result) && !running && !savingVideo;
    $("estimate").hidden = !onScript || showDockedPlayer;
    const dockedSlot = $("actionbar-player");
    if (dockedSlot) dockedSlot.hidden = !showDockedPlayer;
    $("action-text").hidden = onScript || showTimelineQuickJumps || (showDockedPlayer && !busyOrError);
    const actionButtons = $("action-buttons");
    if (actionButtons) actionButtons.hidden = showTimelineQuickJumps;
    const tlBar = $("timeline-selection-bar");
    if (tlBar && !showTimelineQuickJumps) tlBar.hidden = true;
    for (const id of ["speak", "remix", "interrupt", "send-to-avatar"]) if (!onMixOrTimeline) $(id).hidden = true;
    for (const id of ["to-script", "cast-interrupt", "make-missing"]) $(id).hidden = !onCast;
    for (const id of ["plan-shots", "draw-shots", "video-interrupt", "drawn-chip", "auto-generate-videos"]) {
      const el = $(id);
      if (el) el.hidden = true;
    }
    $("to-mix").hidden = PLAYER_SCREENS.includes(state.screen);
    const toTimeline = $("to-timeline");
    if (toTimeline) {
      toTimeline.hidden = !state.project?.result || onTimeline || onScript || onCast;
    }
    $("to-cast").hidden = !onScript;
    if (state.screen === "illustrate") { renderIllustrateActions(NO_GPU); generationCenter.render(); return; }
    if (onScript) {
      $("to-mix").className = "btn";
      $("to-mix").textContent = "Speech tracks";
      renderEstimate();
      generationCenter.render();
      return;
    }
    if (onCast) { renderBackgroundMusic(); renderCastActions(); generationCenter.render(); return; }
    if (showTimelineQuickJumps) {
      renderTimelineSelectionBar();
      generationCenter.render();
      return;
    }
    $("speak").hidden = false;
    const project = state.project;
    const result = project.result;
    const title = $("action-title");
    const detail = $("action-detail");
    detail.classList.remove("error");
    if (savingVideo) {
      title.textContent = "Saving video to Media…";
      detail.textContent = state.videoRun.status || "Rendering…";
    } else if (!running && state.videoRun?.kind === "save" && state.videoRun?.error) {
      title.textContent = "Video save stopped";
      detail.textContent = state.videoRun.error;
      detail.classList.add("error");
    } else if (running && state.run.connectionLost) {
      title.textContent = "Lost connection to Soundstage";
      detail.textContent = "Reconnecting… Job status is unknown. No new job will be started.";
      detail.classList.add("error");
    } else if (running && state.run.task === "remix") {
      title.textContent = "Remixing…";
      detail.textContent = state.run.status || "Reading saved takes…";
    } else if (running && (state.run.stage === "music" || state.run.task === "music")) {
      title.textContent = "Making background music…";
      detail.textContent = state.run.status || "Waiting to start…";
    } else if (running && state.run.task === "words") {
      title.textContent = "Timing every word…";
      detail.textContent = state.run.status || "Waiting for the GPU…";
    } else if (running && state.run.auto) {
      title.textContent = `Auto · ${AUTO_STAGES[state.run.stage] || "Starting"}`;
      detail.textContent = state.run.status || "Waiting for the GPU…";
    } else if (running) {
      title.textContent = "Speaking…";
      detail.textContent = state.run.status || "Waiting for the GPU…";
    } else if (state.run?.error) {
      title.textContent = state.run.stage === "music" || state.run.task === "music" ? "Background music stopped" : "Speaking stopped";
      detail.textContent = state.run.error;
      detail.classList.add("error");
    } else if (!state.boot.gpu) {
      title.textContent = "Speaking needs the GPU";
      detail.textContent = result
        ? "Remix uses saved takes here in Workshop. Open Studio to generate new speech."
        : "Open Soundstage in Studio to speak or regenerate lines.";
    } else {
      const readiness = generationCenter.summary();
    const missing = readiness.cast.voicesTotal - readiness.cast.voicesReady;
      if (!result) {
        const usingZonos3 = project.settings?.tts_engine === "zonos3_small";
        title.textContent = missing ? `${missing} speaker${missing > 1 ? "s have" : " has"} no voice yet` : "Ready to speak";
        detail.textContent = missing ? "Give them voices in Cast & sounds, then speak."
          : usingZonos3
            ? "Speak renders the Drama 3 script directly on ZONOS3-Small (auto-handling tags & pauses), then mixes."
            : "Speak renders every line with its speaker's voice, then mixes in the sounds.";
      } else {
        const takes = result.takes;
        const flagged = takes.filter((take) => take.status === "flagged").length;
        title.textContent = flagged ? `${flagged} take${flagged > 1 ? "s" : ""} flagged` : "Mix ready";
        detail.textContent = "Speak again reuses unchanged lines from the project as last saved. "
          + "Remix only rebuilds sounds, staging and effects.";
      }
    }
    $("speak").textContent = result ? "Speak again" : "Speak";
    $("speak").disabled = running || savingVideo || !state.boot.gpu;
    $("remix").disabled = running || savingVideo || !result;
    $("speak").title = state.boot.gpu ? "" : NO_GPU;
    $("remix").hidden = !result;
    $("send-to-avatar").hidden = !result;
    $("send-to-avatar").disabled = running || savingVideo || !result;
    $("interrupt").hidden = !running || Boolean(state.run?.starting);
    $("video-interrupt").hidden = !savingVideo;
    const regenerate = $("regenerate");
    if (regenerate) regenerate.disabled = running || !state.boot.gpu || !lineTakes(result)[state.picked];
    const regenSelected = $("regenerate-selected-lines");
    if (regenSelected) {
      const hasCount = /\(\d+\)/.test(regenSelected.textContent || "");
      regenSelected.disabled = running || !state.boot.gpu || !hasCount;
    }
    generationCenter.render();
  }

  function renderAll() {
    $("screen-script").hidden = state.screen !== "script";
    $("screen-mix").hidden = state.screen !== "mix";
    $("screen-cast").hidden = state.screen !== "cast";
    $("screen-illustrate").hidden = state.screen !== "illustrate";
    const screenTimeline = $("screen-timeline");
    if (screenTimeline) screenTimeline.hidden = state.screen !== "timeline";
    $("layout").hidden = state.screen !== "script";
    const kbdHints = $("kbd-hints");
    if (kbdHints) kbdHints.hidden = !Boolean(state.project?.result);
    // One player for the mix: docked in the bottom actionbar on Script / Cast / Speech tracks / Visual shots, full-width on Stage.
    if (state.screen !== "illustrate") mountStageVideo(null);
    if (state.screen === "timeline" || DOCKED_PLAYER_SCREENS.includes(state.screen)) {
      const host = state.screen === "timeline"
        ? $("screen-timeline")
        : ($("actionbar-player") || $("screen-mix"));
      if ($("player").parentElement !== host) host.prepend($("player"));
    }
    renderHeader();
    renderSteps();
    renderScript();
    if (state.screen === "cast") renderCast();
    renderPlayer();
    if (state.screen === "mix") {
      renderFilters();
      renderLines();
      renderInspector();
      renderWordRepair();
    }
    renderSettings();
    renderVideo();
    renderAuto();
    renderActions();
    generationCenter.render();
    sync();
  }

  // -- Playback --------------------------------------------------------------
  const playback = createPlayback(() => mix, sync, toast);
  playback.observe(mixAudio);
  playback.observe(mixVideo);

  function scrollLineIntoView(index, {behavior = "smooth"} = {}) {
    if (state.screen !== "mix" || index < 0) return false;
    const list = $("lines");
    const row = list?.querySelector?.(`.line[data-line="${index}"]`);
    if (!list || !row) return false;
    const listRect = list.getBoundingClientRect?.();
    const rowRect = row.getBoundingClientRect?.();
    let rowTop, rowHeight;
    if (listRect && rowRect && listRect.height > 0) {
      rowTop = list.scrollTop + (rowRect.top - listRect.top);
      rowHeight = rowRect.height;
    } else {
      rowTop = row.offsetTop - list.offsetTop;
      rowHeight = row.offsetHeight;
    }
    const top = Math.max(0, rowTop - (list.clientHeight - rowHeight) / 2);
    list.scrollTo?.({top, behavior});
    return true;
  }

  function seek(time, play = false, {scroll = true, behavior = "smooth"} = {}) {
    if (!state.project?.result) return;
    const targetTime = Math.max(0, time);
    mix.currentTime = targetTime;
    if (play) playback.play();
    sync({scrollToLine: scroll, scrollBehavior: behavior, seekTime: targetTime});
  }

  function pick(index, {seek: andSeek = false, scroll = true} = {}) {
    const result = state.project.result;
    if (!result || !result.lines[index]) return;
    state.picked = index;
    takeAudio.pause();
    jump.clearTimelinePick();
    for (const button of $("lines").querySelectorAll(".line")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.line) === index));
    }
    layout.selectMixTab("mix-tab-line");
    renderInspector();
    renderActions();
    if (andSeek) {
      seek(result.lines[index].start, false, {scroll: false});
      if (scroll && scrollLineIntoView(index)) lastScrolledActive = index;
    } else if (scroll && scrollLineIntoView(index)) {
      lastScrolledActive = index;
    }
    if (state.screen === "script") {
      const source = jump.findScriptLine("line", index);
      if (source) scriptView.locate(source);
    }
    const pickedLine = result.lines[index];
    if (pickedLine && pickedLine.start != null && pickedLine.end != null) {
      syncTimelineScroll({time: (pickedLine.start + pickedLine.end) / 2, reason: "pick"});
    }
  }

  function takeUrl(take) {
    return `${API}${named(`/take?key=${encodeURIComponent(take.key)}&v=${encodeURIComponent(take.key)}`)}`;
  }

  function toggleTake(take) {
    const url = takeUrl(take);
    if (!takeAudio.paused && takeAudio.dataset.key === take.key) { takeAudio.pause(); return; }
    playback.pause();
    if (takeAudio.dataset.key !== take.key) {
      takeAudio.src = url;
      takeAudio.dataset.key = take.key;
    }
    takeAudio.play().catch((error) => {
      if (error.name !== "AbortError") toast(`The take could not play: ${error.message}`);
    });
  }

  let lastActive = -1;
  let lastScrolledActive = -1;
  let wasMixPlaying = false;
  let lastLit, lastLanes, lastCompact, lastRow;
  let playingRows = [];
  function syncMiniPlayer() {
    const pill = $("mini-player");
    if (!pill) return;
    const result = state.project?.result;
    const playing = Boolean(result && playback.requested());
    const showPill = Boolean(result && state.screen !== "timeline" && !DOCKED_PLAYER_SCREENS.includes(state.screen));
    pill.hidden = !showPill;
    if (!showPill) return;
    const btn = $("mini-play");
    if (btn) {
      btn.textContent = playing ? "❚❚" : "▶";
      btn.setAttribute("aria-label", playing ? "Pause mix" : "Play mix");
    }
    const slider = $("mini-seek");
    slider.max = result.duration || mix.duration || 0;
    slider.value = mix.currentTime || 0;
    slider.setAttribute("aria-valuetext", clock(mix.currentTime || 0));
    const clk = $("mini-clock");
    if (clk) clk.textContent = playback.status() || `${clock(mix.currentTime || 0)} / ${clock(result.duration || mix.duration || 0)}`;
  }

  function sync(options = null) {
    const scrollToLine = Boolean(options && typeof options === "object" && "scrollToLine" in options && options.scrollToLine);
    const scrollBehavior = (options && typeof options === "object" && options.scrollBehavior) || "smooth";
    const seekTime = options && typeof options === "object" && typeof options.seekTime === "number" ? options.seekTime : null;
    const result = state.project?.result;
    state.production?.monitor();
    syncMiniPlayer();
    if (!result) return;
    const time = (seekTime != null && mix.readyState === 0)
      ? Math.min(seekTime, result.duration || seekTime)
      : (mix.currentTime || 0);
    const stageEl = PLAYER_SCREENS.includes(state.screen) ? $("video-stage") : null;
    const videoCfg = state.project.video || {};
    const portrait = (videoCfg.stills?.orientation || videoCfg.orientation) === "portrait";
    const subStyle = videoCfg.subtitle_style || DEFAULT_DIALOGUE_STYLE;
    const displayMode = videoCfg.subtitle_translation_display || "bilingual";
    const bilingualOrder = videoCfg.subtitle_bilingual_order || "original_first";
    const autoSplit = videoCfg.subtitle_auto_split === true;
    const RS = window.H3RichSubtitles;
    let displayLines = result.lines;
    if (RS?.buildTranslatedLines && Array.isArray(result.lines)) {
      const cacheKey = `${displayMode}|${bilingualOrder}|${autoSplit}|${subStyle}|${portrait}|${videoCfg.subtitle_translation_language || ""}`;
      if (result._richLinesKey !== cacheKey || result._richLinesSrc !== result.lines) {
        result._richLinesSrc = result.lines;
        result._richLinesKey = cacheKey;
        result._richLines = RS.buildTranslatedLines(result.lines, {
          display: displayMode,
          order: bilingualOrder,
          autoSplit,
          portrait,
          style: subStyle,
        });
      }
      displayLines = result._richLines;
    }
    const dialogueActive = dialogueStage.sync({
      stageEl,
      style: subStyle,
      subtitles: Boolean(videoCfg.subtitles),
      subtitleSize: videoCfg.subtitle_size ?? 100,
      avatarSize: videoCfg.avatar_size,
      avatarHold: videoCfg.avatar_hold,
      dialogueOpacity: videoCfg.dialogue_opacity,
      secondarySize: videoCfg.subtitle_secondary_size ?? 78,
      time,
      playing: !mix.paused,
      lines: displayLines,
      speakers: state.project.speakers || [],
      sounds: result.sounds || [],
      portrait,
      projectName: state.project.name,
      mixVersion: result.version,
    });
    const hostStatus = dialogueActive && dialogueStage.status();
    const duration = result.duration || mix.duration || 0;
    const playheadPct = duration > 0 ? `${Math.round(Math.min(100, time / duration * 100) * 20) / 20}%` : "";
    const playhead = $("playhead");
    if (playhead && duration > 0) {
      if (playhead.hidden) playhead.hidden = false;
      if (playhead.style.left !== playheadPct) playhead.style.left = playheadPct;
    }
    const compactPlayhead = $("compact-playhead");
    if (compactPlayhead && duration > 0) {
      if (compactPlayhead.hidden) compactPlayhead.hidden = false;
      if (compactPlayhead.style.left !== playheadPct) compactPlayhead.style.left = playheadPct;
    }
    const clockText = $("clock");
    if (clockText) {
      const nextClock = `${clock(time)} / ${clock(duration)}`;
      if (clockText.textContent !== nextClock) clockText.textContent = nextClock;
    }
    const status = $("playback-status");
    const message = playback.status() || hostStatus?.message || "";
    if (status && status.textContent !== message) {
      status.textContent = message;
      status.hidden = !message;
    }
    const retry = $("retry-stage-host");
    if (retry) {
      retry.hidden = !hostStatus?.retryId;
      retry.title = hostStatus?.error || "";
    }
    const play = $("play");
    if (play) {
      const playing = playback.requested();
      if (play.dataset.playing !== String(playing)) {
        play.dataset.playing = String(playing);
        play.setAttribute("aria-label", playing ? "Pause" : "Play");
        play.replaceChildren(svg(playing ? ICONS.pause : ICONS.play, 18, true));
      }
    }
    // Overlapping speech lights together; during a gap the last line started stays lit.
    const {lit, active} = activeSpeech(result.lines, time);
    const lanes = $("lanes"), compact = $("compact-lanes");
    if (lit !== lastLit || lanes !== lastLanes || compact !== lastCompact) {
      for (const clip of document.querySelectorAll("#lanes .clip[data-line], #compact-lanes .clip[data-line]")) {
        clip.classList.toggle("active", lit.has(Number(clip.dataset.line)));
      }
      lastLanes = lanes;
      lastCompact = compact;
    }
    if (state.screen === "mix") {
      const list = $("lines");
      if (lit !== lastLit || lastRow !== list.firstChild) {
        for (const row of playingRows) highlightWords(row, -Infinity);
        playingRows = [];
        lastRow = list.firstChild;
        for (const button of list.querySelectorAll(".line")) {
          const index = Number(button.dataset.line);
          const isLit = lit.has(index);
          button.classList.toggle("playing", isLit);
          button.classList.toggle("past", result.lines[index]?.end <= time && !isLit);
          if (isLit) playingRows.push(button);
        }
      }
      for (const row of playingRows) highlightWords(row, time);
      const playingNow = !mix.paused;
      if (scrollToLine) {
        const target = seekTime != null ? activeSpeech(result.lines, seekTime).active : active;
        if (target >= 0 && scrollLineIntoView(target, {behavior: scrollBehavior})) {
          lastScrolledActive = target;
        }
      } else if (playingNow && $("follow")?.checked && active >= 0 && (active !== lastScrolledActive || !wasMixPlaying)) {
        if (scrollLineIntoView(active, {behavior: "smooth"})) {
          lastScrolledActive = active;
        }
      }
      wasMixPlaying = playingNow;
    } else {
      lastRow = undefined;
      lastScrolledActive = -1;
      wasMixPlaying = false;
    }
    lastLit = lit;
    lastActive = state.screen === "mix" ? active : -1;
    if (duration > 0) {
      syncTimelineScroll({
        time: seekTime != null ? seekTime : time,
        behavior: scrollBehavior,
        reason: scrollToLine ? "seek" : (!mix.paused ? "play" : "sync"),
      });
    }
    paintStills(time);
    const caption = $("video-caption");
    if (caption) {
      const line = active >= 0 ? result.lines[active] : null;
      const show = Boolean(state.project.video?.subtitles && line && line.end + 0.6 > time);
      caption.hidden = !show;
      // Subtitles are drawn by the single-authority canvas renderer; keep #video-caption
      // populated as a visually-hidden accessible text mirror for screen readers & tests.
      caption.classList.toggle("is-canvas-mirror", dialogueActive);
      if (show && caption.dataset.line !== String(active)) {
        caption.dataset.line = String(active);
        const narrator = isNarratorSpeaker(line.speaker);
        caption.classList.toggle("is-narrator", narrator);
        const nodes = narrator || !line.speaker
          ? wordNodes(line)
          : [h("strong", {class: "caption-speaker"}, `${line.speaker}: `), ...wordNodes(line)];
        caption.replaceChildren(...nodes);
      }
      if (show && !dialogueActive) highlightWords(caption, time);
    }
    const progress = state.screen === "mix" ? $("take-progress") : null;
    if (progress) {
      const current = lineTakes(result)[state.picked];
      const own = current && takeAudio.dataset.key === current.key && takeAudio.duration;
      progress.style.width = own ? `${takeAudio.currentTime / takeAudio.duration * 100}%` : "0";
      const button = $("take-play");
      const playing = own && !takeAudio.paused;
      if (button && button.dataset.playing !== String(Boolean(playing))) {
        button.dataset.playing = String(Boolean(playing));
        button.setAttribute("aria-label", playing ? "Pause this take" : "Play this take");
        button.replaceChildren(svg(playing ? ICONS.pause : ICONS.play, 14, true));
      }
    }
  }

  let following = false;
  function follow() {
    if (following) return;
    following = true;
    const frame = () => {
      try {
        sync();
      } catch (err) {
        console.error("[soundstage] sync frame error:", err);
      } finally {
        following = (!mix.paused && mix.readyState >= 3) || (!takeAudio.paused && takeAudio.readyState >= 3);
        if (following) requestAnimationFrame(frame);
      }
    };
    requestAnimationFrame(frame);
  }
  const players = [mixAudio, mixVideo, takeAudio, previewAudio].filter(Boolean);
  for (const element of players) {
    // One thing plays at a time.
    element.addEventListener("play", () => {
      if (element.paused) return; // Ignore a queued event after the user changed sources.
      if (element !== mix && playback.requested()) playback.pause();
      for (const other of players) if (other !== element && other !== mix && !other.paused) other.pause();
    });
    if (element === mixAudio || element === mixVideo) element.addEventListener("ended", () => { if (element === mix) state.production?.monitor(); });
    if (element !== previewAudio) {
      element.addEventListener("playing", follow);
      const events = element === takeAudio ? ["pause", "seeked", "loadedmetadata", "ended"] : ["seeked", "loadedmetadata"];
      for (const event of events) element.addEventListener(event, sync);
    }
  }
  $("follow")?.addEventListener("change", () => {
    if (!$("follow").checked) return;
    if (state.screen === "mix") {
      lastScrolledActive = -1;
      const result = state.project?.result;
      if (result) {
        const {active} = activeSpeech(result.lines, mix.currentTime || 0);
        if (active >= 0 && scrollLineIntoView(active, {behavior: "smooth"})) {
          lastScrolledActive = active;
        }
      }
    }
    syncTimelineScroll({time: mix.currentTime || 0, force: true, reason: "center"});
  });

  // -- Projects and runs -----------------------------------------------------
  let projectLoad = 0;
  let projectFetchController = null;
  let openingProject = null;
  let loadedMixVersion;
  function loadMixAudio(name, result) {
    loadedMixVersion = result?.version;
    lastLit = lastLanes = lastCompact = lastRow = undefined;
    lastScrolledActive = -1;
    wasMixPlaying = false;
    playingRows = [];
    const caption = $("video-caption");
    if (caption) delete caption.dataset.line;
    dialogueStage.clearTracks();
    playback.pause();
    if (mix !== mixAudio) mixAudio.pause();
    if (mix !== mixVideo) mixVideo.pause();
    takeAudio.pause();
    takeAudio.removeAttribute("src");
    delete takeAudio.dataset.key;
    scriptView.stopPreview({clear: true});
    const nextUrl = result ? mixAudioUrl(API, name, result.version) : "";
    if (nextUrl) {
      if (mixAudio.dataset.url !== nextUrl) {
        mixAudio.src = nextUrl;
        mixAudio.dataset.url = nextUrl;
      }
    } else if (mixAudio.dataset.url || mixAudio.getAttribute("src")) {
      mixAudio.removeAttribute("src");
      delete mixAudio.dataset.url;
      mixAudio.load();
    }
    lastActive = -1;
  }

  async function loadProject(name, {keepPick = false, background = false, snapshot = null} = {}) {
    if (background && openingProject !== null) return;
    const load = ++projectLoad;
    if (!background) {
      projectFetchController?.abort();
      projectFetchController = null;
      openingProject = name;
      renderProjectSelection();
    }
    try {
      await readProject(name, load, keepPick, snapshot);
    } catch (error) {
      if (load === projectLoad && error?.name !== "AbortError") throw error;
    } finally {
      if (!background && load === projectLoad) {
        openingProject = null;
        renderProjectSelection();
      }
    }
  }

  async function readProject(name, load, keepPick, snapshot) {
    let project, revision;
    do {
      await flushEdits();
      if (load !== projectLoad) return;
      revision = saves.revision(name);
      project = snapshot;
      snapshot = null;
      const preloaded = window.__soundstageProject;
      if (!project && preloaded && preloaded.name === name) {
        delete window.__soundstageProject;
        project = await preloaded.promise;
      }
      if (!project) {
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        projectFetchController = controller;
        try {
          project = await api(named("/project", name), {unscoped: true, ...(controller ? {signal: controller.signal} : {})});
        } finally {
          if (projectFetchController === controller) projectFetchController = null;
        }
      }
      if (load !== projectLoad) return;
      // A save during this read makes its snapshot obsolete, even once edits are clean.
      await flushEdits();
      if (load !== projectLoad) return;
    } while (revision !== saves.revision(name));
    const switched = state.project?.name !== project.name;
    const changed = switched || loadedMixVersion !== project.result?.version;
    if (switched) {
      projectEpoch++;
      offline.clear(); $("ss-reconnect").hidden = true;
      poll.stop(); pollCast.stop(); pollVideo.stop();
    }
    state.project = project;
    reconcile(project);
    const entry = state.boot.projects.find((item) => item.name === name);
    if (entry) entry.generated = Boolean(project.result);
    state.saving = saves.status(name);
    if (changed) { state.production.reset(); state.review?.reset(); }
    state.review?.renderTrigger();
    if (switched) { scrollPositions.clear(); state.offerRecovery?.(); }
    if (switched || !state.run?.starting) state.run = project.run;
    if (switched || !state.castRun?.starting) state.castRun = project.cast_run;
    if (!keepPick || !project.result || state.picked >= project.result.lines.length) state.picked = 0;
    if (switched) {
      state.castPick = null;
      state.castSource = null;
      state.castSoundFilter = "all";
      state.writerResult = null;
      state.writing = false;
      state.estimate = null;
      if (!location.hash) state.screen = project.result ? "timeline" : "script";
    }
    writePref(LAST_PROJECT, name);
    state.videoRun = project.video_run;
    if (switched) {
      mix = mixAudio;
      state.shotPick = 0;
      state.illustrateView = "shots";
      state.shotFilter = "all";
      resetStageViews();
    }
    if (changed) loadMixAudio(project.name, project.result);
    loadVideoSource();
    renderAll();
    const targetGroup = project.cast_settings.speaker_group || "Global";
    if (!library || libraryGroup !== targetGroup) {
      loadLibrary(targetGroup).then((loaded) => {
        if (loaded && state.screen === "cast") renderCast();
      });
    }
    // A new mix replaces the estimate with its real timings, when it is of this script.
    if (changed) queueEstimate(0);
    if (isRunning() && !state.run.starting) poll();
    if (castRunning() && !state.castRun?.starting) pollCast();
    if (videoRunning()) pollVideo();
  }

  function navigateIssue({screen, kind, slot, line, source, shot}) {
    if (kind === "music") return openCastMusic();
    if (screen === "illustrate") {
      state.illustrateView = "shots";
      state.shotFilter = "all";
    }
    if (screen === "mix") state.filter = kind === "flagged" ? "flagged" : "all";
    if (["cast", "mix", "illustrate"].includes(screen)) layout.ensureInspectorLayout(screen);
    show(screen, {follow: false});
    if (slot != null) {
      layout.ensureCastSection(kind);
      pickSlot(kind, slot);
    }
    if (line != null) pick(line, {seek: true});
    if (shot != null) pickShot(shot);
    if (source != null) scriptView.locate(source);
  }

  const scrollPositions = new Map();
  function show(screen, {replace = false, follow = true} = {}) {
    if (!SCREENS.includes(screen) || !state.project) return;
    if (screen === "illustrate" && !state.boot?.video) screen = "mix";
    const switching = screen !== state.screen;
    const time = mix.currentTime || 0;
    const followPlayhead = follow && switching && state.project.result && (time > 0 || playback.requested() || PLAYER_SCREENS.includes(state.screen));
    const line = followPlayhead ? atTime(state.project.result.lines, time, state.picked) : -1;
    const shot = followPlayhead && !state.project.video?.timing_pending
      ? atTime(state.project.video?.plan?.rows, time, state.shotPick) : -1;
    if (line >= 0 && screen === "mix") state.picked = line;
    if (line >= 0 && screen === "cast") {
      const speaker = state.project.result.lines[line].speaker;
      const voice = state.project.speakers.find(item => speaker && [item.name, item.save_name, item.saved_name].includes(speaker));
      if (voice) state.castPick = {kind: "voice", slot: voice.slot};
    }
    if (shot >= 0 && screen === "illustrate") state.shotPick = shot;
    if (switching) {
      const previous = $("screen-" + state.screen);
      for (const node of previous.querySelectorAll("[id]")) {
        if (node.scrollHeight > node.clientHeight && node.clientHeight) scrollPositions.set(node.id, node.scrollTop);
      }
      window.scrollTo({top: 0});
    }
    state.screen = screen;
    if (location.hash !== `#${screen}`) {
      if (replace) history.replaceState(null, "", `#${screen}`);
      else history.pushState(null, "", `#${screen}`);
    }
    if (!PLAYER_SCREENS.includes(screen)) {
      if (mix === mixVideo) playback.pause();
      takeAudio.pause();
    }
    if (screen !== "script") scriptView.stopPreview();
    if (screen !== "cast") flushEdits().catch(() => {});
    loadVideoSource();
    renderAll();
    if (screen === "script") queueEstimate(0);
    if (switching && follow) {
      for (const node of $("screen-" + screen).querySelectorAll("[id]")) {
        if (scrollPositions.has(node.id)) node.scrollTop = scrollPositions.get(node.id);
      }
    }
    if (followPlayhead) {
      if (screen === "script" && line >= 0) {
        const source = jump.findScriptLine("line", line);
        if (source) scriptView.locate(source);
      }
      if (screen === "mix" && line >= 0) scrollLineIntoView(line);
      if (screen === "illustrate" && shot >= 0 && state.illustrateView === "shots") pickShot(shot, {jump: false, syncTimeline: false});
      if (screen === "timeline") syncTimelineScroll({time, force: true, reason: "center"});
    }
  }

  // -- Script ----------------------------------------------------------------
  function renderSaveState() {
    const labels = {pending: "Unsaved changes", saving: "Saving…", saved: "All changes saved", failed: "Not saved"};
    $("save-state").textContent = labels[state.saving] || "";
    $("retry-edits").hidden = state.saving !== "failed";
    $("review-failure").hidden = state.saving !== "failed";
    $("save-state").title = (state.project ? saves.failure(state.project.name)?.error.message : "") || "";
  }

  // Script edits save on their own, a moment after typing stops.
  function saveScript(body, {now = false} = {}) {
    const patch = state.boot?.advanced && state.project?.script?.script_mode !== state.boot.advanced
      ? {script_mode: state.boot.advanced, ...body}
      : body;
    saves.queue(state.project.name, "script", patch, now ? 0 : 800);
  }

  function writerService() {
    return {prompt_writer_backend: "global"};
  }
  function storeWriterService() {
    // Global LLM settings are managed centrally in System.
  }

  /** Apply a writer, pasted-reply or example answer: the project changed on the server. */
  function writerAnswered(data, label) {
    const {status, failed, previous, ...project} = data;
    state.writerResult = {status, failed, previous, label};
    if (project.name !== state.project.name) return;
    reconcile(project);
    if (!failed) {
      $("script-text").value = state.project.script.text;
      queueEstimate(0);
    }
    renderAll();
  }

  async function rewrite() {
    if (state.writing) return;
    try { await flushEdits(); } catch (error) { toast(error.message); return; }
    const writingScope = scope();
    state.writing = true;
    const button = $("rewrite");
    const started = Date.now();
    const tick = () => { button.textContent = `Rewriting… ${Math.round((Date.now() - started) / 1000)} s`; };
    tick();
    const timer = setInterval(tick, 1000);
    renderWriter();
    generationCenter.render();
    button.textContent = "Rewriting… 0 s";
    try {
      const data = await api(named("/project/rewrite"), {method: "POST", body: {writer: writerService()}});
      writerAnswered(data, `Rewritten in ${Math.round((Date.now() - started) / 1000)} s`);
    } catch (error) {
      if (writingScope !== scope()) return;
      state.writerResult = {status: error.message, failed: true};
      renderWriterResult();
    } finally {
      clearInterval(timer);
      if (writingScope === scope()) { state.writing = false; renderWriter(); generationCenter.render(); }
    }
  }

  function proposalDialog(title, contents, apply) {
    const dialog = h("dialog", {class: "dialog"}, h("h2", {}, title), contents,
      h("div", {class: "dialog-buttons"},
        h("button", {type: "button", class: "btn", onclick: () => dialog.close()}, "Close"),
        h("button", {type: "button", class: "btn btn-primary", onclick: async () => {
          try { await flushEdits(); await apply(); dialog.close(); }
          catch (error) { toast(error.message); }
        }}, "Apply saved result")));
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog); dialog.showModal();
  }

  async function reviewWriterProposal() {
    try {
      const path = named("/project/proposal"), owner = scope();
      const answer = await api(path);
      proposalDialog("Saved writer answer", h("textarea", {readOnly: true, value: answer.text, rows: 16}), async () => {
        if (scope() !== owner) throw new StaleResponse("Open the original project to apply this answer.");
        writerAnswered(await api(path, {method: "POST", body: {id: answer.id}}), "Saved answer applied");
      });
    } catch (error) { toast(error.message); }
  }

  async function reviewSlotProposal(kind, slot) {
    try {
      const path = named(`/project/slot/proposal?kind=${kind}&slot=${slot}`), owner = scope();
      const answer = await api(path);
      proposalDialog("Saved generated result", h("div", {},
        answer.audio ? h("audio", {controls: true, src: `${API}${named(`/project/slot/proposal/audio?kind=${kind}&slot=${slot}&id=${encodeURIComponent(answer.id)}`)}`}) : null,
        h("p", {}, answer.transcript || "Listen before replacing this slot's clip.")), async () => {
        if (scope() !== owner) throw new StaleResponse("Open the original project to apply this result.");
        castAnswered(await api(path, {method: "POST", body: {id: answer.id}}), {editor: true});
      });
    } catch (error) { toast(error.message); }
  }

  async function undoWriter() {
    const previous = state.writerResult?.previous;
    if (previous === undefined) return;
    $("script-text").value = previous;
    state.project.script.text = previous;
    state.writerResult = null;
    saveScript({text: previous}, {now: true});
    renderScript();
    toast("Script put back. The cast keeps the writer's changes; edit them in Cast & sounds.");
  }

  async function copyPrompt() {
    try {
      await flushEdits();
      const {prompt} = await api(named("/project/writer-prompt"), {method: "POST", body: {}});
      await copyText(prompt);
      toast("Writer prompt copied. Paste it into any chat model.");
    } catch (error) {
      toast(`Could not copy the prompt: ${error.message}`);
    }
  }

  async function applyReply() {
    try {
      await flushEdits();
      const data = await api(named("/project/reply"), {method: "POST", body: {reply: $("reply").value}});
      writerAnswered(data, "Reply applied");
      if (!data.failed) $("reply").value = "";
    } catch (error) {
      toast(error.message);
    }
  }

  async function loadExample(example) {
    $("examples").open = false;
    const text = $("script-text").value.trim();
    const hasMix = Boolean(state.project.result);
    if ((text || hasMix || state.project.video?.plan?.saved) &&
        !confirm(`Replace this project's script, cast, sounds, and shot plan with “${example.label}”?`
          + (hasMix ? " The current mix will be detached from the project." : ""))) return;
    try {
      await flushEdits();
      const data = await api(named("/project/example"), {method: "POST", body: {example: example.id}});
      if (hasMix) loadMixAudio(data.name, data.result);
      const project = state.boot.projects.find(({name}) => name === data.name);
      if (project) project.generated = Boolean(data.result);
      state.castPick = null;
      state.picked = 0;
      state.shotPick = 0;
      state.shotFilter = "all";
      state.illustrateView = "shots";
      writerAnswered(data, "Example loaded");
      loadVideoSource();
    } catch (error) {
      toast(error.message);
    }
  }

  // The script's timeline follows the saved script: the spoken mix's timings while they fit it, else an estimate.
  function queueEstimate(delay = 400) {
    clearTimeout(state.estimateTimer);
    state.estimateTimer = setTimeout(async () => {
      if (!state.project) return;
      const name = state.project.name;
      try {
        const estimate = await api(named("/preview", name), {method: "POST", body: {text: $("script-text").value,
                                                                         script_mode: state.boot?.advanced || state.project.script.script_mode}});
        if (state.project.name !== name) return;
        state.estimate = estimate;
        renderEstimate();
      } catch { /* The bar keeps its last estimate. */ }
    }, delay);
  }

  async function newProject() {
    const dialog = $("new-dialog");
    $("new-name").value = "";
    dialog.showModal();
  }

  async function createProject(name) {
    try {
      const project = await api("/projects", {method: "POST", body: {name}});
      state.boot.projects.unshift({name: project.name, generated: false});
      $("empty").hidden = true;
      $("app").hidden = false;
      history.replaceState(null, "", "#script");
      state.screen = "script";
      await loadProject(project.name, {snapshot: project});
    } catch (error) {
      toast(error.message);
    }
  }

  async function renameProject() {
    $("project-menu").open = false;
    if (!state.project) return;
    const next = prompt("New project name:", state.project.name);
    if (!next || !next.trim() || next.trim() === state.project.name) return;
    try {
      await flushEdits();
      const {projects, ...data} = await api(named("/project/rename"), {method: "PATCH", body: {new_name: next.trim()}});
      if (projects) state.boot.projects = projects;
      await loadProject(data.name, {keepPick: true, snapshot: data});
      toast(`Renamed project to “${data.name}”.`);
    } catch (error) {
      toast(error.message);
    }
  }

  async function duplicateProject() {
    $("project-menu").open = false;
    if (!state.project) return;
    const next = prompt("Name for the duplicated project:", `${state.project.name} (copy)`);
    if (!next || !next.trim()) return;
    try {
      await flushEdits();
      const {projects, ...data} = await api(named("/project/duplicate"), {method: "POST", body: {new_name: next.trim()}});
      if (projects) state.boot.projects = projects;
      await loadProject(data.name, {snapshot: data});
      toast(`Duplicated to “${data.name}”.`);
    } catch (error) {
      toast(error.message);
    }
  }

  async function deleteProject() {
    $("project-menu").open = false;
    if (!state.project) return;
    const target = state.project.name;
    if (!confirm(`Delete project “${target}”? Saved mix files stay in Media, but the project draft and plan will be removed.`)) return;
    try {
      await flushEdits();
      const data = await api(named("/project", target), {method: "DELETE"});
      state.boot.projects = data.projects || [];
      toast(`Deleted “${target}”.`);
      if (!state.boot.projects.length) {
        projectEpoch++;
        poll.stop(); pollCast.stop(); pollVideo.stop();
        loadMixAudio(target, null);
        state.project = null;
        $("app").hidden = true;
        showEmpty();
      } else {
        await loadProject(state.boot.projects[0].name);
      }
    } catch (error) {
      toast(error.message);
    }
  }

  // -- Cast & sounds ---------------------------------------------------------
  let library = null;
  let libraryGroup = null;
  let libraryLoad = 0;
  async function loadLibrary(group) {
    const target = group || "Global";
    const load = ++libraryLoad;
    const owner = scope();
    let data;
    try {
      data = await api(`/library?group=${encodeURIComponent(target)}`);
    } catch (error) {
      data = {groups: ["Global"], speakers: [], sounds: [], error: error.message};
    }
    if (load !== libraryLoad || owner !== scope()) return;
    library = data;
    libraryGroup = target;
    return library;
  }

  function saveSlot(kind, slot, body, {now = false} = {}) {
    saves.queue(state.project.name, `slot:${kind}:${slot}`, body, now ? 0 : 700);
  }

  /** The project changed on the server: keep the screen, refresh what it shows. */
  function castAnswered(project, {editor = false} = {}) {
    if (!project) return;
    const {message, ...rest} = project;
    if (!reconcile(rest)) return;
    if (!state.castRun?.starting && project.cast_run !== undefined) state.castRun = project.cast_run;
    renderSteps();
    renderAuto();
    if (state.screen === "cast") {
      renderCastLists();
      renderSlotEditor(editor);
      renderCastActions();
    }
    if (message) toast(message);
  }

  async function castCall(path, options, {editor = true} = {}) {
    try {
      await flushEdits();
      const project = await api(named(path), options);
      castAnswered(project, {editor});
      return project;
    } catch (error) {
      toast(error.message);
      return null;
    }
  }

  async function saveCastSettings(body) {
    const project = await castCall("/project/cast-settings", {method: "PATCH", body});
    if (project && body.speaker_group) { await loadLibrary(body.speaker_group); renderCast(); }
    else if (project) renderSlotEditor(true);
  }

  function resizeSlots(kind, add) {
    castCall(`/project/slots?kind=${kind}`, {method: "POST", body: {add}}).then((project) => {
      if (!project) return;
      const list = kind === "voice" ? project.speakers : project.sounds;
      const added = kind === "sound" ? list.find((sound) => sound.open) : list.at(-1);
      if (add && added) { layout.ensureCastSection(kind); pickSlot(kind, added.slot); }
      else { state.castPick = null; renderCast(); }
    });
  }

  function deleteSlot(kind, slot) {
    castCall(`/project/slot?kind=${kind}&slot=${slot}`, {method: "DELETE"}).then((project) => {
      if (!project) return;
      state.castPick = null;
      renderCast();
      toast(kind === "voice" ? "Speaker slot removed." : "Sound slot removed.");
    });
  }

  async function syncCastFromScript() {
    try {
      await flushEdits();
      const project = await api(named("/project/cast/sync-from-script"), {method: "POST"});
      if (project) {
        reconcile(project);
        renderAll();
        toast("Added missing script speakers to Cast & sounds.");
      }
    } catch (error) {
      toast(error.message);
    }
  }

  function useSaved(kind, slot, key) {
    state.castSource = {...(state.castSource || {}), [`${kind}:${slot}`]: "saved"};
    castCall(`/project/slot/use-saved?kind=${kind}&slot=${slot}`, {method: "POST", body: {key}});
  }

  const notifySharedLibrary = () => {
    try {
      const ch = new BroadcastChannel("h3_voice_library");
      ch.postMessage({type: "changed", source: "soundstage", at: Date.now()});
      ch.close();
    } catch { /* BroadcastChannel unavailable */ }
  };

  function saveToLibrary(kind, slot) {
    castCall(`/project/slot/save?kind=${kind}&slot=${slot}`, {method: "POST", body: {}}).then(() => {
      notifySharedLibrary();
      loadLibrary(state.project.cast_settings.speaker_group).then(() => renderSlotEditor(true));
    });
  }

  function removeClip(kind, slot) {
    castCall(`/project/slot/clip?kind=${kind}&slot=${slot}`, {method: "DELETE"});
  }

  let clipTarget = null;
  function chooseClip(kind, slot) {
    clipTarget = {kind, slot, name: state.project.name, owner: scope()};
    const input = $("clip-input");
    input.value = "";
    input.click();
  }

  async function uploadClip(file) {
    if (!clipTarget || !file) return;
    const {kind, slot, name, owner} = clipTarget;
    clipTarget = null;
    try {
      await saves.flush(name);
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${API}${named(`/project/slot/upload?kind=${kind}&slot=${slot}`, name)}`, {method: "POST", body: form});
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || data.detail || "Upload failed.");
      castAnswered(data, {editor: true});
      if (scope() === owner) {
        toast(kind === "voice" ? "Clip uploaded. Add its exact transcript, or click Transcribe." : "Clip uploaded.");
      }
    } catch (error) {
      if (scope() === owner) toast(error.message);
    }
  }

  function make(target, slot, extra = null) {
    if (castRunning()) return;
    return submitAudioRun({
      state, key: "castRun", pending: {target: slot == null ? target : `${target}:${slot}`},
      flush: flushEdits,
      submit: async () => {
        const body = {target, slot, ...extra};
        const data = await api(named("/project/make"), {method: "POST", body});
        return data.cast_run;
      },
      render: () => {
        if (state.screen === "cast") {
          renderCastLists();
          renderSlotEditor(true);
        }
        renderActions();
        renderAuto();
      },
      poll: pollCast, failed: (error) => toast(error.message),
    });
  }

  async function interruptCast() {
    try {
      toast((await api(named("/project/make/interrupt"), {method: "POST"})).message);
    } catch (error) {
      toast(error.message);
    }
  }

  const pollCast = poller(async (again) => {
    const name = state.project.name;
    const project = await api(named("/project", name));
    if (state.project.name !== name) return;
    const before = state.castRun;
    castAnswered(project);
    if (state.screen !== "cast") renderSteps();
    if (project.cast_run?.active) { again(); return; }
    if (before?.active) toastEnded(project.cast_run);
    renderSlotEditor(true);
  });

  async function newGroup() {
    const name = prompt("Name the speaker group, such as a series or book:");
    if (!name || !name.trim()) return;
    try {
      const data = await api("/library/groups", {method: "POST", body: {name: name.trim()}});
      library = {...(library || {}), groups: data.groups};
      notifySharedLibrary();
      await saveCastSettings({speaker_group: data.group});
    } catch (error) {
      toast(error.message);
    }
  }

  const poll = poller(async (again) => {
    const name = state.project.name;
    const {run} = await api(named("/run", name));
    if (name !== state.project.name) return;
    if (openingProject !== null) { again(); return; }
    const before = state.run;
    state.run = run;
    if (!run && before?.active) {
      toast("The server no longer has this job. Checking the last saved result.");
      await loadProject(name, {keepPick: true, background: true});
      return;
    }
    if (run && !run.active) {
      if (interruptedRun(run)) {
        if (before?.active) toast(run.auto ? "Auto interrupted." : "Interrupted.");
      } else if (run.auto) {
        if (run.error) toast(`Auto stopped: ${run.error}`);
        else if (before?.active) toast(run.message ? `Auto finished. ${run.message}` : "Auto finished.");
        if (!run.error && before?.active) show("timeline");
      } else if (run.task === "words") {
        if (run.error) toast(`Word timing stopped: ${run.error}`);
        else if (before?.active) toast(run.status || "Word timing ready.");
      } else if (run.stage === "music" || run.task === "music") {
        if (run.error) toast(`Background music stopped: ${run.error}`);
        else if (before?.active) toast("Background music ready.");
      } else if (run.task === "remix") {
        toast(run.error ? `Remix stopped: ${run.error}` : "Remix ready.");
      } else if (run.error) toast(`Speaking stopped: ${run.error}`);
      else if (before?.active) toast("Speech ready.");
      await loadProject(name, {keepPick: true, background: true});
      return;
    }
    if (run?.auto && run.revision !== autoRevision) {
      autoRevision = run.revision;
      await loadProject(name, {keepPick: true, background: true});
    }
    renderAuto();
    renderActions();
    if (state.screen === "cast") { renderCastLists(); renderSlotEditor(false); }
    if (run?.active) again();
  }, {failed(error) {
    if (!(error instanceof TypeError) || !state.run?.active) { toast(error.message); return; }
    state.run.connectionLost = true;
    renderActions();
  }});

  async function interruptRun() {
    try {
      const data = await api(named("/interrupt"), {method: "POST"});
      toast(data.message);
      state.run = data.run;
      renderActions();
    } catch (error) {
      toast(error.message);
    }
  }

  // -- Start -----------------------------------------------------------------

  function showEmpty() {
    $("loading").hidden = true;
    $("empty").hidden = false;
    const examples = state.boot?.examples || [];
    const startWithExample = async (example) => {
      const base = example.label.replace(/^[^:：]+[:：]\s*/, "").trim() || "Example";
      await createProject(base);
      if (state.project) await loadExample(example);
    };
    $("empty").replaceChildren(
      h("h1", {}, "Start a Soundstage production"),
      h("p", {}, "Write or paste a story, let the writer cast speakers and stage sounds, then speak and illustrate it."),
      h("p", {style: {marginTop: "14px"}},
        h("button", {type: "button", class: "btn btn-primary", onclick: newProject}, "New project")),
      examples.length ? h("div", {class: "empty-examples"},
        examples.map((example) => h("button", {type: "button", class: "empty-example-card", onclick: () => startWithExample(example)},
          h("strong", {}, example.label),
          h("span", {}, "Create project from built-in example")))) : null,
      h("p", {class: "small muted"}, state.boot?.gpu ? "GPU ready · Full voice, speech, music and illustration pipeline available."
        : "Prepare only (CPU Workshop) · Write scripts, cast voices and plan shots here, then open Studio to generate."));
  }

  async function start() {
    window.addEventListener("unhandledrejection", (event) => {
      if (event.reason instanceof Error) { event.preventDefault(); toast(event.reason.message); }
    });
    $("project").addEventListener("change", (event) => loadProject(event.target.value).catch((error) => toast(error.message)));
    $("new-project").addEventListener("click", newProject);
    $("project-rename")?.addEventListener("click", renameProject);
    $("project-duplicate")?.addEventListener("click", duplicateProject);
    $("project-delete")?.addEventListener("click", deleteProject);
    $("mini-seek").addEventListener("input", event => seek(Number(event.target.value), false, {scroll: false}));
    $("mini-play")?.addEventListener("click", playback.toggle);
    $("mini-open")?.addEventListener("click", () => show("timeline"));
    $("to-timeline")?.addEventListener("click", () => show("timeline"));
    $("cast-sound-filter")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-sound-filter]");
      if (!btn) return;
      state.castSoundFilter = btn.dataset.soundFilter || "all";
      renderCastLists();
    });
    $("cast-music-head")?.addEventListener("dblclick", (event) => {
      if (event.target.closest("label, input, select, button")) return;
      event.preventDefault();
      window.getSelection?.()?.removeAllRanges();
      focusTimelineMusic();
    });
    $("new-cancel").addEventListener("click", () => $("new-dialog").close());
    $("new-form").addEventListener("submit", (event) => {
      event.preventDefault();
      const name = $("new-name").value.trim();
      if (!name) return;
      $("new-dialog").close();
      createProject(name);
    });
    for (const screen of SCREENS) $(`step-${screen}`).addEventListener("click", () => show(screen));
    $("to-mix").addEventListener("click", () => show("mix"));
    $("plan-shots").addEventListener("click", planShots);
    $("draw-shots").addEventListener("click", () => drawImages("missing"));
    $("video-interrupt").addEventListener("click", interruptVideo);
    $("to-cast").addEventListener("click", () => show("cast"));
    $("auto").addEventListener("click", startAuto);
    $("auto-interrupt").addEventListener("click", interruptRun);
    $("auto-illustrate").addEventListener("change", (event) => saveSettings({auto_illustrate: event.target.checked}));
    $("auto-vfx-layers")?.addEventListener("change", (event) => saveSettings({auto_vfx_layers: event.target.checked}));
    $("auto-save").addEventListener("change", (event) => saveSettings({auto_save_speakers: event.target.checked}));
    $("to-script").addEventListener("click", () => show("script"));
    $("make-missing").addEventListener("click", () => make("prepare"));
    $("cast-interrupt").addEventListener("click", interruptCast);
    $("new-group").addEventListener("click", newGroup);
    $("open-library").addEventListener("click", () => openLibrary());
    $("library-close").addEventListener("click", () => $("library-dialog").close());
    batch.bind();
    generationCenter.bind();
    state.production = createProduction({state, h, $, api, named, seek, player: () => mix, playback,
      flush: flushStage, videoCall, editShot, drawImages, loadProject, navigate: navigateIssue, toast, writerService});
    state.review = createReviewMode({state, h, $, api, named, seek, player: () => mix, playback,
      flush: flushStage, editShot, navigate: navigateIssue, openEffectsPass, toast});
    bindEditing({$, h, state, reload: () => loadProject(state.project.name, {keepPick: true}), navigate: navigateIssue, saves, toast, save: async () => {
      try {
        await flushStage();
        toast("All changes saved");
      } catch (error) { toast(error.message); }
    }});
    $("add-sound").addEventListener("click", () => resizeSlots("sound", true));
    $("speaker-group").addEventListener("change", (event) => saveCastSettings({speaker_group: event.target.value}));
    $("clip-input").addEventListener("change", (event) => uploadClip(event.target.files[0]));
    window.addEventListener("hashchange", () => show(location.hash.slice(1), {replace: true}));
    window.addEventListener("popstate", () => {
      const target = location.hash.slice(1);
      if (SCREENS.includes(target)) show(target, {replace: true});
    });
    $("speak").addEventListener("click", () => speak("generate"));
    $("remix").addEventListener("click", () => speak("remix"));
    $("send-to-avatar")?.addEventListener("click", async () => {
      if (!state.project?.name) return;
      try {
        await post("/project/send-to-avatar", {name: state.project.name});
        toast("Sent Soundstage mix to Avatar Studio.");
        try {
          const pick = [...window.parent.document.querySelectorAll(".h3-task-picker label")]
            .find((l) => l.textContent.trim() === "Avatar");
          pick?.querySelector("input")?.click();
        } catch { window.open("/avatar/", "_blank"); }
      } catch (err) {
        toast(err.message || "Could not send Soundstage mix to Avatar.", true);
      }
    });
    $("engine-chip")?.addEventListener("click", () => openSpeechSettings());
    $("music-model-link")?.addEventListener("click", () => openCastMusic());
    $("music-enabled").addEventListener("change", (event) => {
      const music_enabled = event.target.checked;
      state.project.music_settings.music_enabled = music_enabled;
      saves.queue(state.project.name, "music", {music_enabled}, 0);
      renderBackgroundMusic();
    });
    $("music-model")?.addEventListener("change", (event) => {
      const music_model = event.target.value;
      state.project.music_model = music_model;
      saves.queue(state.project.name, "music", {music_model}, 0);
      renderBackgroundMusic();
    });
    $("generate-background-music")?.addEventListener("click", generateBackgroundMusic);
    $("upload-background-music")?.addEventListener("click", () => $("music-upload-input")?.click());
    $("music-upload-input")?.addEventListener("change", (event) => uploadBackgroundMusic(event.target.files?.[0]));
    $("choose-background-music")?.addEventListener("click", () => openLibrary("music"));
    $("save-background-music")?.addEventListener("click", saveBackgroundMusicToLibrary);
    $("remove-background-music")?.addEventListener("click", removeBackgroundMusic);
    $("remix-background-music").addEventListener("click", () => { show("mix"); speak("remix"); });
    $("music-volume").addEventListener("input", (event) => {
      $("music-volume-value").value = `${event.target.value}%`;
    });
    $("music-volume").addEventListener("change", (event) => {
      saves.queue(state.project.name, "music", {music_volume: Number(event.target.value)}, 250);
    });
    $("music-ducking").addEventListener("change", (event) => {
      saves.queue(state.project.name, "music", {music_ducking: event.target.checked}, 0);
    });
    $("interrupt").addEventListener("click", interruptRun);
    $("word-timing").addEventListener("change", (event) => saveSettings({word_timing: event.target.checked}));
    const area = $("script-text");
    area.addEventListener("input", () => { paintEditor(); saveScript({text: area.value}); });
    area.addEventListener("blur", () => flushEdits().catch(() => {}));
    $("syntax-strip")?.addEventListener("click", (event) => {
      const chip = event.target.closest(".syntax-chip[data-insert]");
      if (chip) insertSyntax(chip.dataset.insert);
    });
    scriptView.bind();
    $("title").addEventListener("input", (event) => saveScript({title: event.target.value}));
    $("strict").addEventListener("change", (event) => saveScript({strict_source: event.target.checked}, {now: true}));
    $("rewrite").addEventListener("click", rewrite);
    layout.bind();
    $("copy-prompt").addEventListener("click", copyPrompt);
    $("apply-reply").addEventListener("click", applyReply);
    document.addEventListener("click", (event) => {
      if (!event.target.closest("#examples")) $("examples").open = false;
      if (!event.target.closest("#auto-menu")) $("auto-menu").open = false;
      if (!event.target.closest("#project-menu") && $("project-menu")) $("project-menu").open = false;
    });
    const refreshExternalLibrary = () => {
      const group = state.project?.cast_settings?.speaker_group;
      if (!group) return;
      loadLibrary(group).then((loaded) => {
        if (loaded && state.screen === "cast") renderCast();
        if ($("library-dialog")?.open) refreshLibrary();
      });
    };
    try {
      const libChannel = new BroadcastChannel("h3_voice_library");
      libChannel.addEventListener("message", (ev) => {
        if (ev.data?.source !== "soundstage") refreshExternalLibrary();
      });
    } catch { /* BroadcastChannel unavailable */ }
    try {
      const musicChannel = new BroadcastChannel("h3_music_library");
      musicChannel.addEventListener("message", (ev) => {
        if (ev.data?.source !== "soundstage" && $("library-dialog")?.open) refreshLibrary();
      });
    } catch { /* BroadcastChannel unavailable */ }
    const flushOnLeave = () => flushEdits().catch(() => {});
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) flushOnLeave();
      else refreshExternalLibrary();
    });
    window.addEventListener("pagehide", flushOnLeave);
    document.addEventListener("keydown", (event) => {
      if (event.defaultPrevented || event.isComposing || document.querySelector("dialog[open]")) return;
      const typing = Boolean(event.target.closest("input, select, textarea, [contenteditable]"));
      if (!typing && (event.ctrlKey || event.metaKey) && event.key === "Enter" && state.boot?.gpu && state.project && !isRunning()) {
        event.preventDefault();
        if (state.screen === "mix" || state.screen === "timeline") speak("generate");
        else if (state.screen === "script" || state.screen === "cast") { show("mix"); speak("generate"); }
        return;
      }
      if (typing || !state.project?.result) return;
      const onInteractiveButton = event.target.closest("button")
        && !event.target.closest(".line, .clip, .shot-row, .shot-clip, #play");
      if (event.key === " " && !onInteractiveButton && !event.target.closest("summary, a, [role=tab]")) {
        event.preventDefault();
        if (!event.repeat) playback.toggle();
        return;
      }
      if (event.target.closest("button") && !event.target.closest(".line, .clip, .shot-row, .shot-clip")) return;
      if (event.ctrlKey || event.metaKey || event.altKey || event.target.closest("summary, a, [role=tab]")) return;
      if (["cast", "mix", "illustrate"].includes(state.screen) && (event.key === "1" || event.key === "2" || event.key === "3")) {
        event.preventDefault();
        const preset = event.key === "1" ? "overview" : event.key === "2" ? "split" : "finetune";
        layout.setScreenLayout(state.screen, preset);
        return;
      }
      if ((event.key === "c" || event.key === "C") && visualSource() && state.project.video) {
        setSubtitles(!state.project.video.subtitles);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        seek(Math.max(0, (mix.currentTime || 0) - 5));
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        seek(Math.min(state.project.result.duration || mix.duration || 0, (mix.currentTime || 0) + 5));
      } else if (state.screen === "mix" && (event.key === "j" || event.key === "J")) {
        const total = state.project.result.lines.length;
        if (total) pick(Math.min(total - 1, state.picked + 1), {seek: true});
      } else if (state.screen === "mix" && (event.key === "k" || event.key === "K")) {
        if (state.project.result.lines.length) pick(Math.max(0, state.picked - 1), {seek: true});
      } else if (state.screen === "illustrate" && (event.key === "j" || event.key === "J")) {
        const total = state.project.video?.plan?.rows?.length || 0;
        if (total) pickShot(Math.min(total - 1, (state.shotPick || 0) + 1));
      } else if (state.screen === "illustrate" && (event.key === "k" || event.key === "K")) {
        const total = state.project.video?.plan?.rows?.length || 0;
        if (total) pickShot(Math.max(0, (state.shotPick || 0) - 1));
      }
    });
    try {
      const preloadedBoot = window.__soundstageBoot ? await window.__soundstageBoot : null;
      delete window.__soundstageBoot;
      state.boot = preloadedBoot || await api("/boot");
    } catch (error) {
      $("loading").textContent = `Soundstage could not open: ${error.message}`;
      return;
    }
    const projects = state.boot.projects;
    if (!projects.length) { showEmpty(); return; }
    const requestedScreen = location.hash.slice(1);
    if (SCREENS.includes(requestedScreen) && (requestedScreen !== "illustrate" || state.boot.video)) {
      state.screen = requestedScreen;
    }
    const last = readPref(LAST_PROJECT);
    const first = projects.find((project) => project.name === last) ?? projects.find((project) => project.generated) ?? projects[0];
    if (window.__soundstageProject && window.__soundstageProject.name !== first.name) {
      delete window.__soundstageProject;
    }
    $("loading").textContent = `Opening ${first.name}…`;
    try {
      await loadProject(first.name);
    } catch (error) {
      $("loading").textContent = `Soundstage could not open ${first.name}: ${error.message}`;
      return;
    }
    $("loading").hidden = true;
    $("app").hidden = false;
    paintEditor();  // Sizes the editor now that it can be measured.
    batch.resume();
  }


  const layout = createLayout({
    $: (...args) => $(...args),
    clock,
    onLayoutChange: (screen, mode) => {
      if (!state.project) return;
      if (screen === "cast" && state.screen === "cast") {
        if (mode === "finetune") {
          layout.setCastView(state.castPick?.kind === "sound" ? "sounds" : "voices");
        } else {
          layout.setCastView("split");
        }
        renderCast();
      } else if (screen === "mix" && state.screen === "mix") {
        renderPlayer();
        renderLines();
        renderInspector();
        sync();
      } else if (screen === "illustrate" && state.screen === "illustrate") {
        renderIllustrate();
        renderPlayer();
        sync();
      }
    },
  });
  const {scriptSpeakers, highlight, paintEditor, insertSyntax, renderWriter, renderWriterResult, renderScript, NAME, TOKEN} = createScript({
    state,
    $: (...args) => $(...args),
    h,
    toneColor,
    saveScript,
    writerService,
    storeWriterService,
    reviewWriterProposal,
    undoWriter,
    loadExample,
    renderSaveState,
    painted: () => scriptView.painted(),
    showCast: () => show("cast"),
    openCastSpeaker,
    openSpeechSettings,
    syncCastFromScript,
  });
  const scriptView = createScriptView({
    state, $: (...args) => $(...args), h, svg, toneColor, scriptSpeakers, paintEditor, NAME, clock, rows,
    previewAudio,
    takeUrl,
    toast,
    onEstimate: () => layout.renderScriptOverview(state.project, state.estimate),
    onJumpToTimeline: (info) => jump.jumpToTimeline(info),
    onOpenLine: (index) => openLine(index),
    onOpenCastSound: (name) => openCastSound(name),
  });
  const {renderEstimate} = scriptView;
  const dialogueStage = createDialogueStage({
    apiBase: API,
    onHostChange: sync,
    async loadHost(id, priority) {
      await initialCatalog;
      const assetRev = avatarPicker?.findAvatar(id)?.asset_rev;
      return window.H3PodcastAvatar.loadPuppet(id, API, true, {priority, assetRev});
    },
    h,
    wordNodes: (line) => wordNodes(line),
  });
  const avatarPicker = window.H3AvatarPicker?.createPicker({
    apiBase: API,
    onCatalogChange: () => {
      if (state.project && state.screen === "cast") renderCast();
      if (state.project && state.screen === "video") renderVideo();
    },
  });
  // Revisions enable immutable caching. If the catalog stalls, previews can still revalidate by ETag.
  const initialCatalog = Promise.race([
    avatarPicker?.loadCatalog().catch(() => {}),
    new Promise(resolve => setTimeout(resolve, 2000)),
  ]);

  function openAddExistingCharacter() {
    if (!avatarPicker || !state.project) return;
    let added = false;
    avatarPicker.open({
      speakerName: "Add Existing Character",
      avatarId: "",
      enabled: true,
      flipX: false,
      projectId: state.project.name,
      previewHint: "Pick an existing virtual host to add as a speaker (pre-fills name, avatar & default voice).",
      onSelect: async (nextCfg) => {
        const aid = String(nextCfg?.avatar_id || "").trim();
        if (!aid || added) return;
        added = true;
        try {
          await flushEdits();
          const res = await api(named("/project/cast/add-character"), {method: "POST", body: {avatar_id: aid}});
          if (!res) return;
          const {added_slot: addedSlot, ...rest} = res;
          if (!reconcile(rest)) return;
          avatarPicker.close?.();
          if (typeof addedSlot === "number") pickSlot("voice", addedSlot);
          renderAll();
          const meta = avatarPicker.findAvatar(aid);
          toast(`Added existing character "${meta?.name || aid}" to Cast.`);
        } catch (error) {
          added = false;
          toast(error.message || "Could not add existing character.");
        }
      },
    });
  }

  function openCharacterAvatar(item) {
    if (!avatarPicker || !state.project || !item) return;
    avatarPicker.open({
      speakerName: `${item.key} (Visual Reference)`,
      avatarId: item.avatar_id || "",
      enabled: true,
      flipX: false,
      projectId: state.project.name,
      previewHint: "Choose an existing virtual host to lock this character's face & identity across shots (or None to clear).",
      onSelect: (nextCfg) => {
        editSubject({kind: "characters", key: item.key, avatar_id: nextCfg?.avatar_id || ""});
      },
    });
  }

  async function setHostDefaultVoice(slot) {
    if (!state.project) return;
    try {
      await flushEdits();
      const res = await api(`${named("/project/cast/set-host-default-voice")}&slot=${encodeURIComponent(slot)}`, {method: "POST"});
      if (!res) return;
      const {avatar: _av, avatars, voice_key: _vk, status, ...rest} = res;
      if (avatars) avatarPicker?.setCatalog?.(avatars);
      reconcile(rest);
      renderAll();
      toast(status || "Updated virtual host default voice.");
    } catch (error) {
      toast(error.message || "Could not set host default voice.");
    }
  }

  function openSpeakerAvatar(speaker) {
    if (!avatarPicker || !state.project || !speaker) return;
    const av = speaker.avatar || {avatar_id: "", enabled: true, flip_x: false};
    avatarPicker.open({
      speakerName: speaker.name,
      avatarId: av.avatar_id || "",
      enabled: av.enabled !== false,
      flipX: Boolean(av.flip_x),
      projectId: state.project.name,
      role: `voice:${speaker.slot}`,
      previewAudioUrl: speaker.clip || "",
      previewHint: speaker.clip
        ? `Ready to audition with ${speaker.name}'s voice clip.`
        : "No voice clip yet — clicking Try runs a 5 s lip-sync demo.",
      onSelect: (nextCfg) => {
        saveSlot("voice", speaker.slot, {
          avatar_id: nextCfg.avatar_id || "",
          avatar_enabled: nextCfg.enabled !== false,
          avatar_flip: Boolean(nextCfg.flip_x),
        }, {now: true});
      },
    });
  }

  const {castRunning, castJob, slotNote, slotWorking, speakerLines, missingItems, pickSlot, ensurePick, renderCast, renderCastLists, field, renderSlotEditor, noteBox, sourceSwitch, voiceEditor, soundEditor, renderGeneratorSettings, renderCastActions} = createCast({
    state,
    $: (...args) => $(...args),
    h,
    toneColor,
    svg,
    NO_GPU,
    AUTO_STAGES,
    autoRunning,
    flushSlots: () => flushEdits(),
    saveSlot,
    reviewSlotProposal,
    saveCastSettings,
    renderTakes,
    resizeSlots,
    deleteSlot,
    useSaved,
    make,
    chooseClip,
    saveToLibrary,
    removeClip,
    scriptSpeakers,
    NAME,
    TOKEN,
    getLibrary: () => library,
    previewAudio,
    ICONS,
    onCastRendered: () => layout.renderCastOverview(state.project),
    openAvatarPicker: avatarPicker ? openSpeakerAvatar : null,
    openAddExistingCharacter: avatarPicker ? openAddExistingCharacter : null,
    openAvatarCreator: avatarPicker?.openCreator,
    setHostDefaultVoice: avatarPicker ? setHostDefaultVoice : null,
    avatarMeta: avatarPicker?.findAvatar,
    avatarThumb: avatarPicker?.thumbUrl,
    openLine: (index) => openLine(index),
    jumpToScriptLine: (lineNum) => jumpToScriptLine(lineNum),
    focusTimelineSpeaker: (name) => focusTimelineSpeaker(name),
    focusTimelineSound: (name, startTime) => focusTimelineSound(name, startTime),
    lineTakes,
    clock,
    getCastLayout: () => layout.getScreenLayout("cast"),
    setCastLayout: (mode) => layout.setCastLayout(mode),
    syncFinetuneSection: (kind) => layout.setCastView(kind === "sound" ? "sounds" : "voices"),
    openCastGeneratorSettings: (which) => openCastGeneratorSettings(which),
  });
  async function clearHistoryTakes() {
    if (!state.project || isRunning()) return;
    if (!confirm(`Clear history takes for "${state.project.title || state.project.name}"? Unused takes on disk will be removed; this mix's active takes and Media outputs stay.`)) return;
    try {
      await flushEdits();
      const project = await api(named("/project/clear-history-takes"), {method: "POST"});
      if (!project) return;
      const {message, outcome, ...rest} = project;
      if (!reconcile(rest)) return;
      renderAll();
      toast(message || outcome?.message || "Cleared history takes.");
    } catch (error) {
      toast(error.message);
    }
  }

  function jumpToScriptLine(lineNum) {
    if (!lineNum) return;
    show("script");
    scriptView.locateVisual(lineNum);
  }

  function openCastSpeaker(name) {
    const key = String(name || "").trim().toLowerCase();
    const speakers = state.project?.speakers || [];
    const found = speakers.find((s) =>
      [s.name, s.save_name, s.saved_name].some((cand) => String(cand || "").trim().toLowerCase() === key));
    show("cast");
    layout.ensureInspectorLayout("cast");
    layout.ensureCastSection("voice");
    if (!found) {
      toast(`"${name}" isn't in Cast & sounds yet.`);
      return;
    }
    pickSlot("voice", found.slot);
    const card = $("cast-grid")?.querySelector?.(`.cast-card[data-speaker-slot="${found.slot}"]`);
    card?.scrollIntoView?.({block: "nearest", behavior: "smooth"});
  }

  function openCastSound(name) {
    const key = String(name || "").trim().toLowerCase();
    const sounds = state.project?.sounds || [];
    const found = sounds.find((s) =>
      [s.name, s.save_name, s.preset].some((cand) => String(cand || "").trim().toLowerCase() === key));
    show("cast");
    layout.ensureInspectorLayout("cast");
    layout.ensureCastSection("sound");
    if (!found) {
      toast(`Sound "${name}" isn't in Cast & sounds yet.`);
      return;
    }
    if (state.castSoundFilter !== "all") {
      state.castSoundFilter = "all";
    }
    pickSlot("sound", found.slot);
    const row = $("sound-table")?.querySelector?.(`tr[data-sound-slot="${found.slot}"]`);
    row?.scrollIntoView?.({block: "nearest", behavior: "smooth"});
  }

  function pulseElement(el) {
    if (!el) return;
    el.scrollIntoView?.({block: "nearest", behavior: "smooth"});
    el.classList.remove("flash-highlight");
    void el.offsetWidth;
    el.classList.add("flash-highlight");
    setTimeout(() => el.classList.remove("flash-highlight"), 1400);
  }

  function openCastMusic() {
    show("cast");
    layout.ensureInspectorLayout("cast");
    layout.ensureCastSection("sound");
    const card = $("cast-music-card");
    pulseElement(card);
    const focusEl = state.project?.music_settings?.music_enabled ? $("music-model") : $("music-enabled");
    focusEl?.focus?.({preventScroll: true});
  }

  function openWriterSettings() {
    show("script");
    const screen = $("screen-script");
    if (screen?.classList.contains("hide-writer")) $("toggle-writer")?.click();
    $("writer-tab-built")?.click();
    const more = document.querySelector("#writer-built details.more");
    if (more) more.open = true;
    pulseElement(document.querySelector("#writer-col .writer"));
  }

  function openCastGeneratorSettings(which = null) {
    show("cast");
    layout.ensureInspectorLayout("cast");
    const details = document.querySelector(".cast-side details.generator-settings");
    if (details) {
      details.open = true;
      pulseElement(details);
      const selects = details.querySelectorAll("select");
      if (which === "voice" && selects[0]) selects[0].focus({preventScroll: true});
      else if (which === "sfx") {
        layout.ensureCastSection("sound");
        pulseElement($("cast-sounds-card"));
        $("sound_takes")?.focus({preventScroll: true});
      } else if (which === "sfx-settings") {
        const checks = details.querySelectorAll("input[type='checkbox']");
        checks[checks.length - 1]?.focus({preventScroll: true});
      }
      else if (which === "asr" && selects[1]) selects[1].focus({preventScroll: true});
    }
  }

  function openSpeechSettings() {
    show("mix");
    layout.selectMixTab("mix-tab-sound", true);
    pulseElement($("speech-engine-controls"));
  }

  function openEffectsSettings(focusId = null) {
    openEffectsPass();
    if (focusId) {
      setTimeout(() => {
        const target = $(focusId);
        if (target) {
          target.scrollIntoView?.({block: "nearest", behavior: "smooth"});
          target.focus?.({preventScroll: true});
        }
      }, 30);
    }
  }

  function focusTimelineSpeaker(name) {
    const result = state.project?.result;
    if (!result) {
      toast("Speak the project first to view it on the timeline.");
      return;
    }
    const key = String(name || "").trim().toLowerCase();
    const firstIdx = result.lines.findIndex((l) => String(l.speaker || "").trim().toLowerCase() === key);
    if (firstIdx < 0) {
      toast(`"${name}" has no spoken lines in the current mix.`);
      return;
    }
    show("timeline");
    seek(result.lines[firstIdx].start);
    setTimelineSelection({kind: "speaker", name: result.lines[firstIdx].speaker});
    highlightTimeline({speaker: result.lines[firstIdx].speaker});
  }

  function focusTimelineSound(name, startTime = null) {
    const result = state.project?.result;
    if (!result) {
      toast("Speak the project first to view it on the timeline.");
      return;
    }
    const key = String(name || "").trim().toLowerCase();
    const idx = (result.sounds || []).findIndex((s) => String(s.name || "").trim().toLowerCase() === key);
    if (idx < 0) {
      toast(`Sound "${name}" isn't in the current mix yet.`);
      return;
    }
    const targetSound = result.sounds[idx];
    show("timeline");
    seek(startTime != null ? startTime : targetSound.start);
    setTimelineSelection({kind: "sound", index: idx, name: targetSound.name});
    highlightTimeline({soundName: targetSound.name});
  }

  function focusTimelineMusic() {
    const result = state.project?.result;
    if (!result) {
      toast("Speak the project first to view it on the timeline.");
      return;
    }
    if (!result.music) {
      toast("Background music isn't mixed into the current timeline yet.");
      return;
    }
    show("timeline");
    seek(0);
    setTimelineSelection({kind: "music"});
    highlightTimeline({music: true});
  }

  function focusTimelineShot(index) {
    const result = state.project?.result;
    if (!result) {
      toast("Speak the project first to view it on the timeline.");
      return;
    }
    const row = state.project?.video?.plan?.rows?.[index];
    show("timeline");
    if (row) seek(shotStartTime(state.project?.video?.stills?.shots, row));
    setTimelineSelection({kind: "shot", index});
    focusTimelineClip(`.shot-clip[data-shot="${index}"]`);
  }

  function openLine(index) {
    const result = state.project?.result;
    if (!result || !result.lines[index]) return;
    if (state.screen !== "mix") show("mix");
    layout.ensureInspectorLayout("mix");
    if (state.filter !== "all") {
      const take = lineTakes(result)[index];
      if (take?.status !== state.filter) {
        state.filter = "all";
        renderFilters();
        renderLines();
      }
    }
    pick(index, {seek: true});
    const list = $("lines");
    const row = list?.querySelector?.(`.line[data-line="${index}"]`);
    if (row) row.focus?.({preventScroll: true});
  }

  function openSound(index) {
    const sound = state.project?.result?.sounds?.[index];
    if (!sound) return;
    if (state.screen !== "mix") show("mix");
    layout.selectMixTab("mix-tab-line");
    renderInspector();
    seek(sound.start);
  }

  function openShot(index) {
    const planRows = state.project?.video?.plan?.rows || [];
    if (!planRows[index]) return;
    if (state.screen !== "illustrate") show("illustrate");
    layout.ensureInspectorLayout("illustrate");
    state.illustrateView = "shots";
    if (state.shotFilter === "needs" && planRows[index].status === "drawn") {
      state.shotFilter = "all";
    }
    renderIllustrate();
    pickShot(index);
    const list = $("shot-list");
    const item = list?.querySelector?.(`.shot-row[data-shot="${index}"]`);
    if (item) {
      list.scrollTo?.({top: Math.max(0, item.offsetTop - list.offsetTop - (list.clientHeight - item.offsetHeight) / 2), behavior: "smooth"});
      item.focus?.({preventScroll: true});
    }
  }

  const {setSubtitles, sizeLimit, setSubtitleSize, subtitleControls, mountStageVideo, renderPlayer, showTimeline, resetStageViews, focusTimelineClip, highlightTimeline, setTimelineSelection, renderTimelineSelectionBar, syncTimelineScroll, getTimelineAutoScroll, wordNodes, renderFilters, renderLines, renderInspector, renderSettings} = createMix({
    api,
    retryHost: dialogueStage.retry,
    state,
    $: (...args) => $(...args),
    h,
    API,
    STATUS_LABELS,
    FILTERS,
    ICONS,
    takeAudio,
    mixVideo,
    clock,
    isRunning,
    lineTakes,
    flushStage,
    named,
    pick,
    rows,
    saveSettings: (...args) => saveSettings(...args),
    saveVideo,
    seek,
    speak,
    speakerTone,
    svg,
    sync,
    toggleTake,
    toneColor,
    videoFileButton: (...args) => videoFileButton(...args),
    visualSource: (...args) => visualSource(...args),
    shotLanes: (...args) => shotLanes(...args),
    pickShot: (...args) => pickShot(...args),
    playback,
    getPlayer: () => mix,
    toast,
    clearHistoryTakes,
    jumpToScript: (kind, index) => jump.jumpToScript(kind, index),
    openLine,
    openSound,
    openShot,
    focusTimelineShot,
    openCastSpeaker,
    openSpeechSettings,
    openCastSound,
    openCastMusic,
    show: (...args) => show(...args),
    previewAudio,
    findScriptLine: (kind, index) => jump.findScriptLine(kind, index),
    selectMixTab: (tabId) => layout.selectMixTab(tabId),
    stageInteraction: () => stageInteraction,
    setMixLayout: (mode) => layout.setMixLayout(mode),
  });
  const {videoRunning, visualSource, videoFileButton, paintStills, videoField, renderVideo, renderIllustrate,
         renderIllustrateActions, illustrateSummary, shotLanes, pickShot, stageInteraction,
         openDrawing, openEffectsPass, generateSegments, generateAllVfx, generateVideos, generateModels3d} = createVideo({
    state,
    $: (...args) => $(...args),
    h,
    API,
    api,
    named,
    mixAudio,
    mixVideo,
    playback,
    clock,
    saveVideo,
    seek,
    renderPlayer,
    sync,
    saveVideoToMedia,
    planShots,
    drawImages,
    drawPreviews,
    generateDepth,
    generateNormal,
    interruptVideo,
    copyPlannerPrompt,
    applyPlannerReply,
    effectCall: videoCall,
    copyEffectsPrompt,
    writerService,
    editShot,
    editSubject,
    openCharacterAvatar: avatarPicker ? openCharacterAvatar : null,
    avatarMeta: avatarPicker?.findAvatar,
    avatarThumb: avatarPicker?.thumbUrl,
    show: (...args) => show(...args),
    toneColor: (...args) => toneColor(...args),
    speakerTone: (...args) => speakerTone(...args),
    getPlayer: () => mix,
    setPlayer: (player) => { mix = player; },
    toast,
    openShot,
    openLine,
    openCastSpeaker,
    openSpeechSettings,
    jumpToScript: (kind, index) => jump.jumpToScript(kind, index),
    focusTimelineShot,
    mountStageVideo: (...args) => mountStageVideo(...args),
    onPickShot: (index) => setTimelineSelection({kind: "shot", index}),
    getIllustrateLayout: () => layout.getScreenLayout("illustrate"),
    setIllustrateLayout: (mode) => layout.setIllustrateLayout(mode),
    syncTimelineScroll,
    getTimelineAutoScroll,
  });
  const jump = createJump({
    state, $: (...args) => $(...args), show, pick, seek, toast, showTimeline, visualSource, scriptView,
  });
  const generationCenter = createGenerationCenter({
    state,
    $: (...args) => $(...args),
    h,
    clock,
    api,
    onSubtitleUpdate: (updated) => {
      state.project = updated;
      renderMix();
      sync();
    },
    isRunning,
    castRunning,
    videoRunning,
    rewrite,
    setScriptPrepared: (prepared) => {
      if (!state.project?.script) return;
      state.project.script.prepared = Boolean(prepared);
      saveScript({prepared: Boolean(prepared)}, {now: true});
      renderScript();
      generationCenter.render();
    },
    make,
    generateBackgroundMusic,
    speak,
    repairWords,
    planShots,
    drawImages,
    generateDepth,
    generateNormal,
    generateSegments,
    generateAllVfx,
    generateLayers: (mode = "missing_and_outdated") => videoCall("/project/video/effects/layers", {mode}),
    generateVideos,
    generateModels3d,
    saveVideoToMedia,
    openDrawing,
    openEffectsPass,
    startAuto,
    openBatch: () => $("batch-open")?.click(),
    interruptRun,
    interruptCast,
    interruptVideo,
    show, navigateIssue,
    openCastMusic,
    openWriterSettings,
    openCastGeneratorSettings,
    openSpeechSettings,
    openEffectsSettings,
    NO_GPU,
  });
  const {openLibrary, refreshLibrary, libraryCall, renderLibrary, speakerLibrary, soundLibrary, tryVoices, libraryState, pollTakes, notifyMusicLibrary} = createLibrary({
    state,
    $: (...args) => $(...args),
    h,
    API,
    api,
    castAnswered,
    loadLibrary,
    renderSlotEditor,
    field,
    toast,
    poller,
    useSaved,
    applySavedMusic: applySavedBackgroundMusic,
  });

  const batch = createBatch({
    state,
    $: (...args) => $(...args),
    h,
    api,
    toast,
    NO_GPU,
    flushEdits: () => flushEdits(),
    isRunning,
    writerService,
    openProject: (name, {background = false} = {}) =>
      loadProject(name, {background, keepPick: name === state.project?.name}).catch((error) => toast(error.message)),
    refreshProjects: async () => {
      try {
        state.boot.projects = (await api("/boot", {unscoped: true})).projects;
        if (state.project) renderHeader();
      } catch { /* The picker catches up on the next load. */ }
    },
  });

  const {saves, reconcile, saveSettings, flushEdits} = createProjects({
    state, api, named, scope, renderSaveState, renderHeader, renderSteps, renderSettings, renderScript, queueEstimate, renderVideo, renderActions, renderPlayer, sync, castAnswered, musicSaved: musicUpdated, toast
  });

  if (window.H3PageCommon?.watchGlobalLlm) {
    window.H3PageCommon.watchGlobalLlm((llm) => {
      if (state.boot) state.boot.global_llm = llm;
      if (state.project) renderScript();
    });
  }
  return start();
}
