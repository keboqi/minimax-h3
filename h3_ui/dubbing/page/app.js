// The Dubbing page: five steps over one dubbing session (Source, Review lines, Dub, Lip sync, Result).
// The session and every run live on the server; this keeps what the viewer is looking at and the
// settings of the next analysis and dub, and polls the runs it started.

import {api} from "./api.js";
import {esc, icon, plural, toast} from "./ui.js";
import {renderSource, bindSource, autoBody} from "./source.js";
import {bindBatch} from "./batch.js";
import {renderReview, bindReview} from "./review.js";
import {renderDub, bindDub, selectedTiming} from "./dub.js";
import {renderLipSync, bindLipSync, afterLipSync, loadLipSyncPlan, syncLipSyncShotProgress} from "./lipsync.js";
import {renderResult, bindResult, afterResult, pauseResultPlayer, getActiveResultLineIndex} from "./result.js";

const STORE = "h3-dubbing-page";
const SCREENS = [["source", "Source"], ["review", "Review lines"], ["dub", "Dub"], ["lipsync", "Lip sync"], ["result", "Result"]];
const SAVED = ["settings", "sessionId", "project", "projectSettings", "projectSource",
  "screen", "sourceTab", "source", "pendingRuns", "completedAuto"];

export const app = {
  boot: null,
  settings: {},
  apiKey: "",
  manualReply: "",
  source: null,
  sourceTab: "upload",
  media: [],
  recent: [],
  session: null,
  sessionId: null,
  project: null,
  projectSettings: null,
  projectSource: null,
  projects: [],
  screen: "source",
  runs: {},
  pendingRuns: {},
  completedAuto: null,
  focus: 0,
  picks: new Set(),
  mergeGroups: [],
  // The lines as they were when the picks and mergeGroups were made; see lineSignature.
  linesSignature: "",
  mergeRelabel: false,
  checking: false,
  filter: "all",
  table: false,
  linesRequest: null,
  manualLinesOpen: false,
  plan: [],
  optionsOpen: false,
  search: "",
  follow: true,
  previewRun: null,
  previewLine: null,
  autoPlayPreview: false,
  originalLine: null,
  timelineSpan: 0,
  videoOpen: true,
  flushEdits: null,
  hasPendingInput: null,
  isDirty: isProjectDirty,
  needsSave: needsExplicitSave,
  settingsChanged: scheduleSettingsSave,
  flushSettings: flushSettingsSave,
  promptSaveProject: () => { if (app.project?.name) saveProject(app.project.name); else void askName(); },
  promptText,
  confirmAction,
  render,
  renderSteps,
  updateRunViews,
  applyEditResponse,
  refresh,
  go,
  startRun,
  saveSettings,
  setSession,
  watchRuns: watch,
  openProject: loadProject,
};

function defaults(boot) {
  const hasLocalTools = Boolean(boot.gpu || boot.local_tools);
  const local = (key, cloud) => (hasLocalTools ? key : cloud);
  return {
    source_language: "Auto-detect", target_language: "English", style: boot.default_style, notes: "",
    pipeline: local(boot.default_pipeline || boot.pipelines[0].key, boot.pipelines.find((p) => p.cloud)?.key),
    moss_backend: boot.moss_backends[0].key,
    moss_model: boot.default_moss_model,
    cohere_transcript_mode: boot.default_cohere_transcript_mode || "verbatim",
    cohere_vad: true,
    diarize_speakers: true,
    diarization_backend: boot.default_diarization_backend || "nemotron",
    separate_overlaps: false,
    match_voices: false,
    voice_group: "",
    identity_scope: "",
    min_speakers: 0,
    max_speakers: 0,
    translate: true, translator: local(boot.translators[0].key, boot.translators[1].key),
    gemini_model: boot.default_gemini_model,
    gemini_transcribe_tier: boot.gemini_transcribe?.default_tier || "free",
    separate: true, separator_model: boot.default_separator, reuse: true,
    aligner: true, merge_gap: 0.35, refine_timestamps: true, translation_context: false,
    // Gemini prompt options (Drama 3 tags on by default).
    shorten_lines: false, readings: false, drama3_tags: true,
    enhance_target: boot.default_enhance_target || "drama3",
    enhance_refine: false,
    manual_lines_mode: "translate",
    manual_drama3_tags: false,
    voice_mode: boot.voice_modes[0], preset: "Balance", tts_engine: boot.default_tts_engine || "drama3",
    timing: boot.timings[0].key, max_speed: 1.35,
    speech_volume: 100, background_volume: 100, keep_original: true, regenerate: "", parallel: 16, speech_takes: 1,
    word_timing: true, fallback_failed_takes: false, fill_empty_with_original: false, denoise_references: false,
    rewrite: false, rewrite_style: boot.default_rewrite_style, rewrite_by_hand: false,
    // Auto-detect combine confirms neighbouring lines by context with Gemini Decision.
    combine_context: true, auto_mode: false,
  };
}

function restore() {
  try {
    return JSON.parse(localStorage.getItem(STORE) || "{}") || {};
  } catch (_) {
    return {};
  }
}

export function saveSettings() {
  try {
    localStorage.setItem(STORE, JSON.stringify(Object.fromEntries(SAVED.map((key) => [key, app[key]]))));
  } catch (_) { /* Private windows keep the page working without it. */ }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function attention(session) {
  if (!session) return 0;
  let count = 0;
  for (const line of session.board.lines) {
    if (line.flags.some((flag) => flag !== "off")) count++;
  }
  return count;
}

function renderSteps() {
  const session = app.session;
  const result = session?.result;
  const hasLipSync = !!result?.lip_sync?.video;
  const hasLipSyncOut = !!result?.lip_sync?.output;
  const att = attention(session);
  const reviewReady = !!session && (!!result || (att === 0 && (session.readiness?.voiced || 0) > 0));
  const done = {source: !!session, review: reviewReady, dub: !!result, lipsync: hasLipSyncOut, result: false};
  const notes = {
    source: app.source?.name || session?.source?.name || "",
    review: session ? (att ? `<span class="chip chip-warn">${att} need attention</span>` : "") : "",
    dub: "",
    lipsync: hasLipSync && !hasLipSyncOut ? '<span class="muted small">Optional</span>' : "",
    result: "",
  };
  document.getElementById("steps").innerHTML = SCREENS.map(([key, title], index) => {
    const optional = key === "lipsync" && hasLipSync && !hasLipSyncOut;
    const isDone = done[key] && app.screen !== key;
    const stepBtn = `
      <button type="button" class="step${optional ? " optional" : ""}" data-screen="${key}" ${app.screen === key ? 'aria-current="step"' : ""}
        ${(!session && key !== "source") || (key === "lipsync" && !hasLipSync) ? "disabled" : ""}>
        <span class="step-mark ${isDone ? "done" : ""}" aria-hidden="true">${isDone ? icon("check", 13) : index + 1}</span>
        ${title}${key === "source" && notes.source ? `<span class="muted small step-note">${esc(notes.source)}</span>` : ""}${notes[key] && key !== "source" ? notes[key] : ""}
      </button>`;
    const rail = index < SCREENS.length - 1 ? `<span class="step-rail${done[key] ? " done" : ""}" aria-hidden="true"></span>` : "";
    return stepBtn + rail;
  }).join("");

  const langEl = document.getElementById("step-lang");
  const target = session?.target_language || app.settings.target_language;
  const spoken = session?.spoken || app.settings.source_language;
  if (target === app.boot.same) {
    langEl.textContent = "Same language";
    langEl.hidden = false;
  } else if (spoken || target) {
    langEl.textContent = `${spoken || "Auto-detect"} → ${target || "…"}`;
    langEl.hidden = false;
  } else {
    langEl.hidden = true;
  }

  const ctaEl = document.getElementById("step-cta");
  const ctaByScreen = {
    source: session ? {label: "Review lines →", go: "review", primary: false} : null,
    review: session ? {label: "Next: Dub →", go: "dub", primary: true} : null,
    dub: result ? {label: "Watch result →", go: "result", primary: true} : null,
    lipsync: result ? {label: hasLipSyncOut ? "Watch Result →" : "Skip to Result →", go: "result", primary: hasLipSyncOut} : null,
    result: session ? {label: "Edit lines", go: "review", primary: false} : null,
  };
  const cta = ctaByScreen[app.screen] || null;
  ctaEl.hidden = !cta;
  if (cta) {
    ctaEl.textContent = cta.label;
    ctaEl.dataset.go = cta.go;
    ctaEl.className = cta.primary ? "btn btn-small btn-primary" : "btn btn-small";
  }
}

function renderTop() {
  const list = document.getElementById("project-list");
  const current = app.project?.name || "";
  const showPlaceholder = !current || !app.projects.includes(current);
  list.innerHTML = (showPlaceholder
    ? `<option value="">${app.projects.length ? "Choose a project…" : "No saved projects"}</option>`
    : "")
    + app.projects.map((name) => `<option value="${esc(name)}" ${name === current ? "selected" : ""}>${esc(name)}</option>`).join("");
  document.getElementById("project-status").textContent = current ? `Project: ${current}` : "Unsaved draft";
  const renameBtn = document.getElementById("project-rename");
  const deleteBtn = document.getElementById("project-delete");
  if (renameBtn) renameBtn.hidden = !current;
  if (deleteBtn) deleteBtn.hidden = !current;
  document.title = `Dubbing${current ? ` · ${current}` : ""}`;
  const mode = document.getElementById("mode");
  const hasLocalTools = Boolean(app.boot.gpu || app.boot.local_tools);
  mode.dataset.mode = app.boot.gpu ? "studio" : hasLocalTools ? "local-gpu" : "workshop";
  mode.innerHTML = `<span class="dot ${hasLocalTools ? "ready" : "prepare"}"></span>${app.boot.gpu ? "GPU ready" : hasLocalTools ? "Local GPU · ASR & tools" : "Workshop · Prepare only"}`;
  const banner = document.getElementById("banner");
  banner.hidden = app.boot.gpu;
  if (!app.boot.gpu && hasLocalTools) {
    const strongEl = banner.querySelector("strong");
    const spanEl = banner.querySelector("span");
    if (strongEl) strongEl.textContent = "Local GPU";
    if (spanEl) {
      spanEl.textContent = "Qwen3-ASR, Cohere Transcribe 2.0, speaker diarization, vocal separation, Hy-MT2 translation, and word alignment run locally. Voice dubbing & lip sync require full GPU Studio.";
    }
  }
  document.getElementById("auto-dub").disabled = !app.boot.gpu || !!app.runs.auto?.active;
}

const SETTINGS_AUTOSAVE_MS = 350;
let settingsSaveTimer = null;
let settingsSaveInFlight = null;
let settingsSaveQueued = false;
let settingsSaveError = false;

function savedProjectSettings() {
  return {...defaults(app.boot), ...JSON.parse(app.project ? app.projectSettings : null)};
}

function isSourceDirty() {
  if (!app.boot) return false;
  const source = app.source?.path;
  return Boolean(app.project
    ? source && source !== app.projectSource && source !== app.session?.source?.path
    : source || app.sessionId);
}

function areSettingsDirty() {
  if (!app.boot) return false;
  const saved = savedProjectSettings();
  return app.boot.project_keys.some((key) => app.settings[key] !== saved[key]);
}

function isProjectDirty() {
  return isSourceDirty() || areSettingsDirty();
}

function needsExplicitSave() {
  return !app.project || isSourceDirty() || settingsSaveError;
}

function cancelSettingsAutoSave() {
  clearTimeout(settingsSaveTimer);
  settingsSaveTimer = null;
  settingsSaveQueued = false;
  settingsSaveError = false;
}

function canAutoSaveSettings() {
  return Boolean(app.boot && app.project?.name && !isSourceDirty() && areSettingsDirty());
}

function scheduleSettingsSave({immediate = false} = {}) {
  settingsSaveError = false;
  renderProjectSave();
  if (!canAutoSaveSettings()) {
    clearTimeout(settingsSaveTimer);
    settingsSaveTimer = null;
    return;
  }
  clearTimeout(settingsSaveTimer);
  if (immediate) {
    settingsSaveTimer = null;
    void flushSettingsSave();
  } else {
    settingsSaveTimer = setTimeout(() => {
      settingsSaveTimer = null;
      void flushSettingsSave();
    }, SETTINGS_AUTOSAVE_MS);
  }
}

async function flushSettingsSave() {
  if (settingsSaveTimer) {
    clearTimeout(settingsSaveTimer);
    settingsSaveTimer = null;
  }
  if (settingsSaveInFlight) {
    if (canAutoSaveSettings()) settingsSaveQueued = true;
    await settingsSaveInFlight;
    return;
  }
  if (!canAutoSaveSettings()) return;
  const targetName = app.project.name;
  const targetSession = app.project.session;
  const snapshot = {...app.settings};
  const run = (async () => {
    try {
      const data = await api.patch("project/settings", {
        name: targetName,
        settings: snapshot,
        expected_session: targetSession,
      });
      if (app.project?.name === targetName && app.project?.session === targetSession) {
        app.projectSettings = projectSettingsKey(data.settings);
        settingsSaveError = false;
        saveSettings();
        renderProjectSave();
      }
    } catch (error) {
      if (app.project?.name === targetName && app.project?.session === targetSession) {
        settingsSaveError = true;
        renderProjectSave();
        toast(`Settings not saved: ${error.message}`, {error: true});
      }
    }
  })();
  settingsSaveInFlight = run;
  try {
    await run;
  } finally {
    settingsSaveInFlight = null;
  }
  if (settingsSaveQueued) {
    settingsSaveQueued = false;
    if (canAutoSaveSettings() && !settingsSaveError) await flushSettingsSave();
  }
}

function renderProjectSave() {
  const dirty = isProjectDirty();
  const sourceDirty = isSourceDirty();
  const showSaveButton = needsExplicitSave();
  const showUnsaved = app.project ? (sourceDirty || settingsSaveError) : dirty;
  const saveBtn = document.getElementById("project-save");
  saveBtn.hidden = !showSaveButton;
  saveBtn.classList.toggle("is-dirty", showSaveButton && (app.project ? (sourceDirty || settingsSaveError) : dirty));
  document.getElementById("project-unsaved").hidden = !showUnsaved;
}

function captureFocusedEditor(screen) {
  const active = document.activeElement;
  if (!active || !screen.contains(active) || !active.matches("input[type='text'], input:not([type]), textarea")) return null;
  if (active.dataset.lineField) {
    return {
      kind: "inspector",
      field: active.dataset.lineField,
      line: document.querySelector("[data-inspector]")?.dataset.inspector,
      value: active.value,
      start: active.selectionStart,
      end: active.selectionEnd,
      dirty: Boolean(app.hasPendingInput?.()),
    };
  }
  if (active.dataset.cell) {
    const tr = active.closest("tr");
    return {
      kind: "table",
      cell: active.dataset.cell,
      row: tr?.dataset.row,
      newRow: tr?.dataset.new,
      value: active.value,
      start: active.selectionStart,
      end: active.selectionEnd,
      dirty: Boolean(app.hasPendingInput?.()),
    };
  }
  return null;
}

function restoreFocusedEditor(screen, snap) {
  if (!snap) return;
  let el = null;
  if (snap.kind === "inspector" && document.querySelector("[data-inspector]")?.dataset.inspector === snap.line) {
    el = screen.querySelector(`[data-line-field="${snap.field}"]`);
  } else if (snap.kind === "table") {
    const rowSel = snap.row !== undefined ? `tr[data-row="${snap.row}"]` : `tr[data-new="${snap.newRow}"]`;
    el = screen.querySelector(`.lines-table ${rowSel} [data-cell="${snap.cell}"]`);
  }
  if (!el) return;
  if (snap.dirty) el.value = snap.value;
  el.focus({preventScroll: true});
  if (typeof snap.start === "number" && typeof el.setSelectionRange === "function") {
    try { el.setSelectionRange(snap.start, snap.end ?? snap.start); } catch (_) { /* ignore */ }
  }
}

export function render() {
  renderTop();
  renderSteps();
  const screen = document.getElementById("screen");
  const renderers = {source: renderSource, review: renderReview, dub: renderDub, lipsync: renderLipSync, result: renderResult};
  if (app.screen !== "source" && !app.session) app.screen = "source";
  if (app.screen !== "result") pauseResultPlayer();
  const editorSnap = app.screen === "review" ? captureFocusedEditor(screen) : null;
  for (const media of screen.querySelectorAll("audio, video")) {
    if (media.closest(".player-host")) continue;
    try { media.pause(); } catch (_) { /* ignore */ }
  }
  screen.innerHTML = renderers[app.screen](app);
  screen.dataset.screen = app.screen;
  if (editorSnap) restoreFocusedEditor(screen, editorSnap);
  if (app.screen === "result") afterResult(app);
  afterLipSync(app);
  if (app.afterReview && app.screen === "review") app.afterReview(app);
  updateRunViews();
  renderProjectSave();
  saveSettings();
}

export async function go(screen) {
  if (app.screen === "review" && screen !== "review" && app.flushEdits) {
    await app.flushEdits();
  }
  app.screen = screen;
  render();
  const workspace = document.getElementById("screen");
  if (!document.querySelector("dialog[open]")) workspace.focus({preventScroll: true});
  window.scrollTo({top: 0});
}

// ---------------------------------------------------------------------------
// Sessions, projects and runs
// ---------------------------------------------------------------------------

// What identifies each line by position: its start, speaker and original text. Picks and combine
// suggestions hold line numbers, so they are only valid while this is unchanged; translations,
// Dub switches and end times may still be edited.
export function lineSignature(session) {
  return JSON.stringify((session?.board.lines || []).map((line) => [line.s, line.speakerId, line.source]));
}

function computeReadiness(board) {
  const lines = board?.lines || [];
  let voiced = 0, kept = 0, untranslated = 0, drama3_enhanced = 0, voice_overrides = 0;
  const failed = [], rushed = [], long = [], issues = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.dub) { kept++; continue; }
    if (!line.translation) { untranslated++; continue; }
    voiced++;
    if (line.drama3_text) drama3_enhanced++;
    if (line.voice) voice_overrides++;
    const flags = line.flags || [];
    if (flags.includes("failed")) failed.push(i);
    if (flags.includes("rushed")) rushed.push(i);
    if (flags.includes("long")) long.push(i);
    if (flags.includes("translation")) issues.push(i);
  }
  return {
    voiced, kept, untranslated,
    speakers: (board?.speakers || []).length,
    drama3_enhanced, voice_overrides,
    failed, rushed, long, issues,
  };
}

export function applyEditResponse(data, {focus, prevLine} = {}) {
  if (!data?.lite || !app.session) {
    if (data?.session) setSession(data.session, {focus});
    return {patch: "session", picksCleared: false};
  }
  if (data.patch === "line" && typeof data.index === "number" && data.line) {
    const board = app.session.board;
    const before = prevLine || board.lines[data.index];
    board.lines[data.index] = data.line;
    if (data.rev !== undefined) board.rev = data.rev;
    if (typeof data.duration === "number") board.duration = data.duration;
    app.session.readiness = computeReadiness(board);
    const identityChanged = !before
      || before.s !== data.line.s
      || before.speakerId !== data.line.speakerId
      || before.source !== data.line.source;
    let picksCleared = false;
    if (identityChanged) {
      app.linesSignature = lineSignature(app.session);
      if (app.picks.size || app.mergeGroups.length || app.filter === "combine") {
        app.picks = new Set();
        app.mergeGroups = [];
        if (app.filter === "combine") app.filter = "all";
        picksCleared = true;
      }
    }
    if (typeof focus === "number") app.focus = focus;
    const count = board.lines.length;
    app.focus = count ? Math.min(Math.max(0, app.focus), count - 1) : 0;
    return {patch: "line", index: data.index, picksCleared};
  }
  if (data.patch === "board" && data.board) {
    app.session.board = data.board;
    if (data.readiness) app.session.readiness = data.readiness;
    if ("speakers" in data) app.session.speakers = data.speakers;
    setSession(app.session, {focus, keepSettings: true});
    return {patch: "board", picksCleared: false};
  }
  if (data.session) setSession(data.session, {focus});
  return {patch: "session", picksCleared: false};
}

export function setSession(session, {focus, keepSettings = false} = {}) {
  const previousId = app.session?.id;
  const changed = !app.session || app.session.id !== session?.id;
  app.session = session;
  app.sessionId = session?.id || null;
  const signature = lineSignature(session);
  if (changed || signature !== app.linesSignature) {
    // A new session, or lines added, deleted, moved or changed: picked and detected line numbers no longer fit.
    app.picks = new Set();
    app.mergeGroups = [];
    if (app.filter === "combine") app.filter = "all";
  }
  if (changed) {
    if (previousId && previousId !== session?.id) {
      for (const kind of Object.keys(app.pendingRuns)) {
        if (kind !== "analyze" && kind !== "auto") delete app.pendingRuns[kind];
      }
    }
    app.focus = 0;
    app.linesRequest = null;
    app.previewRun = null;
    app.previewLine = null;
    app.originalLine = null;
    if (app.resetReviewHistory) app.resetReviewHistory();
    if (app.playerView) delete app.playerView.video;
    if (session && !keepSettings) {
      app.settings.voice_mode = session.voice_default;
      app.settings.regenerate = "";
    }
  }
  if (session?.pipeline && session.voice_modes && !session.voice_modes.includes(app.settings.voice_mode)) {
    app.settings.voice_mode = session.voice_default;
  }
  app.linesSignature = signature;
  if (typeof focus === "number") app.focus = focus;
  const count = session?.board.lines.length || 0;
  app.focus = count ? Math.min(Math.max(0, app.focus), count - 1) : 0;
  app.picks = new Set([...app.picks].filter((index) => index < count));
}

export async function refresh({includePlayer = true, followProject = false, preserveSession = false} = {}) {
  const {sessionId, project, source} = app;
  if (!sessionId) return false;
  const isCurrent = () => sessionId === app.sessionId && project === app.project && source === app.source;
  try {
    if (followProject && project?.session === sessionId && app.projects.includes(project.name)) {
      const data = await api.post("project/load", {name: project.name, include_player: includePlayer});
      if (!isCurrent()) return false;
      if (data.session.id !== sessionId) {
        applyProject(data);
      } else {
        const saved = projectSettingsKey(data.settings);
        // Refresh saved values while keeping fields the user has edited locally.
        if (app.projectSettings !== null && saved !== app.projectSettings) {
          const previous = savedProjectSettings();
          const edited = Object.entries(app.settings).filter(([key, value]) => value !== previous[key]);
          app.settings = {...defaults(app.boot), ...data.settings, ...Object.fromEntries(edited)};
        }
        app.projectSettings = saved;
        if (app.source?.path === app.projectSource) app.source = data.session.source;
        app.projectSource = data.session.source?.path || null;
        setSession(data.session, {keepSettings: true});
      }
    } else {
      const data = await api.get("session", {id: sessionId, include_player: includePlayer});
      if (!isCurrent()) return false;
      setSession(data.session);
    }
  } catch (error) {
    if (!isCurrent()) return false;
    if (preserveSession) throw error;
    toast(error.message, {error: true});
    app.session = null;
    app.sessionId = null;
  }
  render();
  return true;
}

const POLL_MS = 1000;
let polling = null;
let pollInFlight = false;

async function poll() {
  if (pollInFlight) return;
  clearTimeout(polling);
  polling = null;
  pollInFlight = true;
  let retry = false;
  try {
    const requestedSession = app.sessionId || "";
    const data = await api.get("run", {session: requestedSession});
    app.runs = data.runs;
    // A batch can finish between polls, or while this page is closed.
    const auto = app.runs.auto;
    if (auto && auto.id !== app.completedAuto) app.pendingRuns.auto = auto.id;
    // Adopt active runs started in another browser tab for this session.
    for (const [kind, run] of Object.entries(app.runs)) {
      if (run?.active && !app.pendingRuns[kind]) app.pendingRuns[kind] = run.id;
    }
    if ((app.sessionId || "") === requestedSession) {
      let expired = false;
      for (const kind of Object.keys(app.pendingRuns)) {
        if (!(kind in app.runs) || app.runs[kind] === null) {
          delete app.pendingRuns[kind];
          expired = true;
        }
      }
      if (expired && app.sessionId) {
        // Finished runs expire after retention; refresh session state instead of false-alarming if saved.
        await refresh({includePlayer: app.screen === "result"});
      }
    }
    saveSettings();
    for (const [kind, run] of Object.entries(app.runs)) {
      await handleCompletion(kind, run);
    }
    await syncLipSyncShotProgress(app);
    updateRunViews();
  } catch (_) {
    retry = true;
  } finally {
    pollInFlight = false;
    if (retry || Object.values(app.runs).some((run) => run?.active)) {
      watch(retry ? POLL_MS * 3 : POLL_MS);
    }
  }
}

function watch(delay = 150) {
  if (!polling && !pollInFlight) polling = setTimeout(poll, delay);
}

// A pending ID survives reloads until its completion is consumed.
async function handleCompletion(kind, run) {
  if (!run || run.active || app.pendingRuns[kind] !== run.id) return;
  await finished(kind, run);
  delete app.pendingRuns[kind];
  if (kind === "auto") app.completedAuto = run.id;
  saveSettings();
}

async function restoreAutoSession(run) {
  const keepSettings = !run.batch && run.project && app.project?.name === run.project;
  app.sessionId = run.session;
  app.project = null;
  if (run.project) {
    const data = await api.post("project/load", {name: run.project});
    if (data.session.id === run.session) {
      applyProject(data, {keepSettings});
      return;
    }
  }
  setSession((await api.get("session", {id: run.session})).session);
  app.source = app.session.source;
}

async function finished(kind, run) {
  if (run.error) toast(run.error, {error: true});
  else if (run.status && run.status !== "Done.") toast(run.status);
  if (kind === "analyze" && run.task === "analyze" && run.session && !run.error) {
    if (app.project?.name !== run.project) {
      app.projectSettings = null;
      app.projectSource = null;
    }
    app.project = run.project ? {name: run.project, session: run.session} : null;
    app.sessionId = run.session;
    await refresh({followProject: true});
    go("review");
    return;
  }
  if (kind === "lines" && (run.task === "preview" || run.task === "take") && run.audio) {
    app.previewRun = run.id;
    app.autoPlayPreview = true;
  }
  if (kind === "auto" && run.session) await restoreAutoSession(run);
  if (["dub", "auto"].includes(kind) && !run.error && !run.stop_requested && run.status !== "Interrupted.") {
    if (kind === "dub") app.settings.regenerate = "";
    if (kind !== "auto") await refresh();
    go("result");
    return;
  }
  if (kind === "lip-sync-detect" && !run.error && !run.stop_requested) {
    if (run.session === app.session?.id && run.dub_video === app.session.result?.lip_sync?.video) {
      await loadLipSyncPlan(app, {silent: true});
    }
    return;
  }
  if (kind === "lip-sync" && run.task === "lip-sync-shots") {
    if (run.session !== app.session?.id || run.dub_video !== app.session.result?.lip_sync?.video) return;
    const completed = !run.error && !run.stop_requested && run.status !== "Interrupted.";
    const previewKey = completed ? Object.keys(run.shot_progress || {}).find((key) => run.shot_progress[key].state === "rendered") : null;
    await loadLipSyncPlan(app, {silent: true, previewKey, preserveVideo: !previewKey});
    return;
  }
  if (kind === "lip-sync" && run.task === "lip-sync-score-takes") {
    if (run.session === app.session?.id && run.dub_video === app.session.result?.lip_sync?.video) {
      await loadLipSyncPlan(app, {silent: true, preserveVideo: true});
    }
    return;
  }
  if (kind === "lip-sync" && !run.error && !run.stop_requested && run.status !== "Interrupted.") {
    if (run.session !== app.session?.id || run.dub_video !== app.session.result?.lip_sync?.video) return;
    await refresh();
    if (run.session !== app.session?.id || run.dub_video !== app.session.result?.lip_sync?.video) return;
    await loadLipSyncPlan(app, {silent: true});
    app.playerView = {...(app.playerView || {voice: "dub", music: "on", subtitles: "translation"}), video: "lipsync"};
    go("result");
    return;
  }
  if (["lines", "dub", "words", "export", "remix", "lip-sync"].includes(kind)) await refresh();
  else render();
}

function syncRunProgressBar(host, run) {
  if (!host) return;
  const hasProg = Boolean(run?.active && typeof run.progress === "number" && Number.isFinite(run.progress));
  let wrap = host.querySelector("[data-run-progress]");
  let pctEl = host.querySelector("[data-run-pct]");
  if (!hasProg) {
    wrap?.remove();
    pctEl?.remove();
    return;
  }
  const pct = Math.max(0, Math.min(100, Math.round(run.progress * 100)));
  if (!wrap) {
    wrap = document.createElement("span");
    wrap.className = "run-progress-wrap";
    wrap.setAttribute("data-run-progress", "");
    wrap.setAttribute("aria-hidden", "true");
    wrap.innerHTML = '<span class="run-progress-fill"></span>';
    const stopBtn = host.querySelector("[data-stop], #auto-stop");
    if (stopBtn) stopBtn.before(wrap);
    else host.appendChild(wrap);
  }
  const fill = wrap.querySelector(".run-progress-fill");
  if (fill) fill.style.width = `${pct}%`;
  if (!pctEl) {
    pctEl = document.createElement("span");
    pctEl.className = "mono small run-progress-pct";
    pctEl.setAttribute("data-run-pct", "");
    wrap.after(pctEl);
  }
  pctEl.textContent = `${pct}%`;
}

// The run cards update their status in place, so typing elsewhere on the screen is never interrupted.
function updateRunViews(root = document) {
  const auto = app.runs.auto;
  if (root === document) {
    const status = document.getElementById("auto-status");
    status.hidden = !auto?.active && !auto?.error;
    status.classList.toggle("active", !!auto?.active);
    status.classList.toggle("error", !!auto?.error);
    document.getElementById("auto-message").textContent = auto ? `Auto · ${auto.error || auto.status}` : "";
    document.getElementById("auto-stop").disabled = !auto?.active;
    syncRunProgressBar(status, auto);
    const autoDub = document.getElementById("auto-dub");
    autoDub.disabled = !app.boot.gpu || !!auto?.active;
    autoDub.hidden = !!auto?.active;
  }
  for (const box of root.querySelectorAll("[data-run]")) {
    const run = app.runs[box.dataset.run];
    const task = box.dataset.task;
    const show = run && (!task || task.split(",").includes(run.task))
      && (!box.dataset.dubVideo || box.dataset.dubVideo === run.dub_video);
    box.hidden = !show || (!run.active && !run.error && !run.status);
    if (!show) continue;
    box.querySelector("[data-run-status]").textContent = run.error || run.status || "";
    box.classList.toggle("error", !!run.error);
    box.classList.toggle("active", !!run.active);
    syncRunProgressBar(box, run);
  }
  for (const button of root.querySelectorAll("[data-busy]")) {
    const run = app.runs[button.dataset.busy];
    const lipSyncBusy = ["lip-sync", "lip-sync-detect"].includes(button.dataset.busy)
      && (app.runs["lip-sync"]?.active || app.runs["lip-sync-detect"]?.active);
    button.disabled = !!auto?.active || !!run?.active || !!lipSyncBusy || button.dataset.locked === "true";
  }
  for (const button of root.querySelectorAll("[data-stop]")) {
    const run = app.runs[button.dataset.stop];
    button.disabled = !(run && run.active && run.id);
  }
  if (root === document && app.screen === "source") {
    const run = app.runs.analyze;
    const active = run?.active && run.task === "analyze" ? run.step : null;
    for (const item of document.querySelectorAll("[data-plan-step]")) {
      const keys = [...document.querySelectorAll("[data-plan-step]")].map((node) => node.dataset.planStep);
      const at = active ? keys.indexOf(active) : -1;
      const mine = keys.indexOf(item.dataset.planStep);
      item.dataset.state = at < 0 ? "" : mine < at ? "done" : mine === at ? "current" : "";
    }
  }
}

const RUN_KIND_FOR_PATH = {
  "prepare-audio": "analyze",
  "translate": "lines",
  "refine": "lines",
  "shorten": "lines",
  "enhance": "lines",
  "preview": "lines",
  "align": "words",
  "remix-gaps": "remix",
  "remix-mix": "remix",
  "lip-sync-shots": "lip-sync",
  "lip-sync-score-takes": "lip-sync",
  "lip-sync-assemble": "lip-sync",
};

export async function startRun(path, body) {
  const optimisticKind = RUN_KIND_FOR_PATH[path] || path;
  const previousRun = app.runs[optimisticKind];
  if (previousRun?.active) return null;
  const optimisticTask = path === "prepare-audio" ? "prepare"
    : path === "preview" ? (body?.fresh ? "take" : "preview")
    : path === "align" ? "words"
    : (path === "remix-gaps" || path === "remix-mix") ? "remix"
    : path;
  app.runs = {
    ...app.runs,
    [optimisticKind]: {
      id: null,
      kind: optimisticKind,
      task: optimisticTask,
      active: true,
      status: "Starting…",
      error: null,
      dub_video: body?.dub_video || null,
    },
  };
  updateRunViews();
  try {
    if (app.screen === "review" && app.flushEdits) {
      await app.flushEdits();
    }
    await flushSettingsSave();
    if (path === "preview") {
      app.previewLine = typeof body?.line === "number" ? body.line : app.focus;
    }
    const data = await api.post(path, body);
    const run = data.run;
    app.runs = {...app.runs, [run.kind]: run};
    app.pendingRuns[run.kind] = run.id;
    saveSettings();
    updateRunViews();
    await handleCompletion(run.kind, run);
    watch();
    return run;
  } catch (error) {
    if (previousRun === undefined) {
      const next = {...app.runs};
      delete next[optimisticKind];
      app.runs = next;
    } else {
      app.runs = {...app.runs, [optimisticKind]: previousRun};
    }
    updateRunViews();
    toast(error.message, {error: true});
    return null;
  }
}

function projectSettingsKey(settings) {
  return JSON.stringify(settings, Object.keys(settings).sort());
}

function applyProject(data, {keepSettings = false} = {}) {
  cancelSettingsAutoSave();
  app.project = data.project;
  app.projectSettings = projectSettingsKey(data.settings);
  app.projectSource = data.session.source?.path || null;
  if (!keepSettings) app.settings = {...defaults(app.boot), ...data.settings};
  app.source = data.session.source;
  setSession(data.session, {keepSettings: true});
}

let projectLoadSeq = 0;
let activePromptResolver = null;
let activeConfirmResolver = null;

function promptText({
  title = "Save project as",
  label = "Project name",
  initial = "",
  placeholder = "",
  submitLabel = "Save",
} = {}) {
  const dialog = document.getElementById("name-dialog");
  const heading = document.getElementById("name-heading");
  const labelEl = document.getElementById("name-label");
  const input = document.getElementById("name-input");
  const submit = document.getElementById("name-submit");
  if (!dialog || !input || typeof dialog.showModal !== "function") {
    return Promise.resolve(window.prompt(`${title}:`, initial)?.trim() || null);
  }
  if (activePromptResolver) {
    const prev = activePromptResolver;
    activePromptResolver = null;
    prev(null);
  }
  if (heading) heading.textContent = title;
  if (labelEl) labelEl.textContent = label;
  if (submit) submit.textContent = submitLabel;
  input.placeholder = placeholder;
  input.value = initial;
  dialog.returnValue = "";
  return new Promise((resolve) => {
    activePromptResolver = resolve;
    dialog.showModal();
    input.focus();
    input.select();
  });
}

function confirmAction({
  title = "Confirm",
  message = "",
  confirmLabel = "Continue",
  danger = false,
} = {}) {
  const dialog = document.getElementById("confirm-dialog");
  const heading = document.getElementById("confirm-heading");
  const msgEl = document.getElementById("confirm-message");
  const submit = document.getElementById("confirm-submit");
  if (!dialog || typeof dialog.showModal !== "function") {
    return Promise.resolve(window.confirm(message || title));
  }
  if (activeConfirmResolver) {
    const prev = activeConfirmResolver;
    activeConfirmResolver = null;
    prev(false);
  }
  if (heading) heading.textContent = title;
  if (msgEl) msgEl.textContent = message;
  if (submit) {
    submit.textContent = confirmLabel;
    submit.className = danger ? "btn btn-fail" : "btn btn-primary";
  }
  dialog.returnValue = "";
  return new Promise((resolve) => {
    activeConfirmResolver = resolve;
    dialog.showModal();
    submit?.focus();
  });
}

function resetToNewProject() {
  cancelSettingsAutoSave();
  pauseResultPlayer();
  app.project = null;
  app.projectSettings = null;
  app.projectSource = null;
  app.source = null;
  app.sourceAudition = false;
  app.manualReply = "";
  app.reviewSearch = "";
  app.replaceOpen = false;
  app.castOpen = false;
  app.resultEditLine = null;
  app.resultEditDraft = null;
  delete app.liveMixSpeech;
  delete app.liveMixBg;
  app.sourceTab = "upload";
  app.screen = "source";
  app.settings = defaults(app.boot);
  app.completedAuto = app.runs.auto?.id || app.completedAuto;
  for (const kind of Object.keys(app.pendingRuns)) {
    if (kind !== "auto") delete app.pendingRuns[kind];
  }
  setSession(null, {keepSettings: true});
  render();
}

async function loadProject(name = document.getElementById("project-list").value) {
  if (!name) {
    renderTop();
    return;
  }
  await flushSettingsSave();
  if (isProjectDirty() && (app.source || app.sessionId)
      && !(await confirmAction({
        title: "Discard unsaved changes?",
        message: `Open "${name}" and discard your unsaved changes in the current workspace?`,
        confirmLabel: "Discard & open",
        danger: true,
      }))) {
    renderTop();
    return;
  }
  const seq = ++projectLoadSeq;
  try {
    const data = await api.post("project/load", {name, include_player: false});
    if (seq !== projectLoadSeq) return;
    applyProject(data);
    toast(`Opened ${name}.`);
    go(data.session.board.lines.length ? "review" : "source");
  } catch (error) {
    if (seq !== projectLoadSeq) return;
    renderTop();
    toast(error.message, {error: true});
  }
}

async function renameProject() {
  if (!app.project?.name) return;
  await flushSettingsSave();
  const oldName = app.project.name;
  const next = (await promptText({
    title: "Rename project",
    label: "New project name",
    initial: oldName,
    submitLabel: "Rename",
  }))?.trim();
  if (!next || next === oldName) return;
  try {
    const data = await api.post("project/rename", {old_name: oldName, name: next});
    app.project = data.project;
    app.projects = data.projects;
    toast(`Renamed project to ${next}.`);
    render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

async function deleteProject() {
  if (!app.project?.name) return;
  const name = app.project.name;
  if (!(await confirmAction({
    title: `Delete project "${name}"?`,
    message: "The saved project record will be removed. Any generated video, audio, and subtitle files in Media are kept.",
    confirmLabel: "Delete project",
    danger: true,
  }))) return;
  try {
    cancelSettingsAutoSave();
    const data = await api.post("project/delete", {name});
    app.projects = data.projects;
    app.project = null;
    app.projectSettings = null;
    app.projectSource = null;
    toast(`Deleted project ${name}.`);
    render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

async function saveProject(name) {
  try {
    cancelSettingsAutoSave();
    const data = await api.post("project/save", {
      name, session: app.sessionId, source: app.source?.path || null, settings: app.settings,
      expected_session: app.project?.name === name ? app.project.session : undefined,
    });
    app.projects = data.projects;
    applyProject(data, {keepSettings: true});
    toast(`Saved ${name}. Settings, line, and speaker edits save automatically.`);
    render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

async function askName() {
  const initial = app.project?.name || app.session?.name || app.source?.name?.replace(/\.[^.]+$/, "") || "";
  const name = (await promptText({
    title: "Save project as",
    label: "Project name",
    initial,
    submitLabel: "Save",
  }))?.trim();
  if (name) await saveProject(name);
}

let studioSyncInFlight = false;

async function syncFromStudio({opening = false, showRecent = false} = {}) {
  if (studioSyncInFlight) return;
  studioSyncInFlight = true;
  const retry = document.getElementById("reload-studio");
  if (retry) retry.disabled = true;
  const refreshOptions = {includePlayer: app.screen === "result", followProject: true, preserveSession: true};
  try {
    try {
      await api.post("reload-volume");
    } catch (error) {
      if (error.status !== 409 && error.status !== 503) throw error;
      await new Promise((resolve) => setTimeout(resolve, 600));
      await api.post("reload-volume");
    }
    app.projects = (await api.get("projects")).projects;
    app.recentLoaded = false;
    if (app.sessionId) {
      const previousId = app.sessionId;
      const wasEmpty = app.session?.board.lines.length === 0;
      const refreshed = await refresh(refreshOptions);
      if (refreshed && app.screen === "source" && app.session?.board.lines.length
          && (wasEmpty || app.sessionId !== previousId)) {
        go("review");
      }
    } else {
      if (showRecent && !app.source) {
        app.recent = (await api.get("recent")).sessions;
        app.recentLoaded = true;
        if (app.recent.length) app.sourceTab = "sessions";
      }
      render();
    }
    if (retry) retry.hidden = true;
  } catch (error) {
    if (retry) retry.hidden = false;
    if (opening) {
      try {
        if (app.sessionId) await refresh(refreshOptions);
        else render();
      } catch (_) {
        // The current mount may not contain the remembered session yet.
        render();
      }
    }
    toast(error.message, {error: true});
  } finally {
    studioSyncInFlight = false;
    if (retry) retry.disabled = false;
  }
}

function watchWorkshop(showRecent) {
  const frame = window.frameElement;
  let visible = false;
  let opened = false;
  const check = () => {
    const shown = !document.hidden && (!frame || frame.getClientRects().length > 0);
    const entered = shown && !visible;
    visible = shown;
    if (!entered) return;
    const opening = !opened;
    opened = true;
    syncFromStudio({opening, showRecent: opening && showRecent}).then(() => {
      if (opening) poll();
    });
  };
  if (frame) new window.parent.ResizeObserver(check).observe(frame);
  document.addEventListener("visibilitychange", check);
  check();
}

function bindChrome() {
  bindBatch(app);
  document.getElementById("reload-studio").addEventListener("click", () => syncFromStudio({
    showRecent: !app.sessionId && !app.source && app.sourceTab === "sessions",
  }));
  document.getElementById("auto-dub").addEventListener("click", () => {
    const body = autoBody(app);
    if (app.screen !== "source" && app.sessionId) {
      body.session = app.sessionId;
      body.timing = selectedTiming(app);
    }
    app.startRun("auto", body);
  });
  document.getElementById("auto-stop").addEventListener("click", async () => {
    try { toast((await api.post("interrupt", {kind: "auto"})).message); }
    catch (error) { toast(error.message, {error: true}); }
  });
  document.getElementById("steps").addEventListener("click", (event) => {
    const step = event.target.closest("[data-screen]");
    if (step && !step.disabled) go(step.dataset.screen);
  });
  document.getElementById("project-list").addEventListener("change", (event) => {
    const name = event.target.value;
    if (!name) {
      renderTop();
      return;
    }
    if (name === app.project?.name) return;
    loadProject(name);
  });
  document.getElementById("project-new").addEventListener("click", async () => {
    await flushSettingsSave();
    if (!app.project && (app.source || app.sessionId || app.manualReply)
        && !(await confirmAction({
          title: "Start a new project?",
          message: "Leave this unsaved draft and open a blank Source workspace?",
          confirmLabel: "Start new project",
          danger: true,
        }))) return;
    resetToNewProject();
  });
  document.getElementById("project-save").addEventListener("click", () => {
    if (app.project?.name) saveProject(app.project.name); else void askName();
  });
  const saveMenu = document.getElementById("save-menu");
  document.getElementById("project-save-as").addEventListener("click", () => {
    if (saveMenu) saveMenu.open = false;
    void askName();
  });
  document.getElementById("project-rename")?.addEventListener("click", () => {
    if (saveMenu) saveMenu.open = false;
    void renameProject();
  });
  document.getElementById("project-delete")?.addEventListener("click", () => {
    if (saveMenu) saveMenu.open = false;
    void deleteProject();
  });
  document.addEventListener("click", (event) => {
    if (saveMenu?.open && !saveMenu.contains(event.target)) saveMenu.open = false;
    for (const ioMenu of document.querySelectorAll("[data-review-io-menu][open]")) {
      if (!ioMenu.contains(event.target)) ioMenu.open = false;
    }
  });
  document.getElementById("step-lang").addEventListener("click", () => go("source"));
  const stepCta = document.getElementById("step-cta");
  stepCta.addEventListener("click", async () => {
    if (!stepCta.dataset.go) return;
    if (app.screen === "result" && stepCta.dataset.go === "review") {
      const activeIdx = getActiveResultLineIndex(app);
      if (typeof activeIdx === "number") app.focus = activeIdx;
      await go("review");
      document.querySelector(".line-row.selected")?.scrollIntoView({block: "center"});
      return;
    }
    go(stepCta.dataset.go);
  });
  const chrome = document.getElementById("dub-chrome");
  const syncChromeHeight = () => {
    if (chrome) document.documentElement.style.setProperty("--chrome-h", `${Math.ceil(chrome.getBoundingClientRect().height)}px`);
  };
  syncChromeHeight();
  if (chrome && typeof ResizeObserver !== "undefined") new ResizeObserver(syncChromeHeight).observe(chrome);
  const dialog = document.getElementById("name-dialog");
  document.getElementById("name-cancel").addEventListener("click", () => dialog.close("cancel"));
  dialog.addEventListener("close", () => {
    const resolver = activePromptResolver;
    activePromptResolver = null;
    const name = document.getElementById("name-input").value.trim();
    if (resolver) {
      resolver(dialog.returnValue === "save" && name ? name : null);
    } else if (dialog.returnValue === "save" && name) {
      saveProject(name);
    }
  });
  const confirmDialog = document.getElementById("confirm-dialog");
  document.getElementById("confirm-cancel")?.addEventListener("click", () => confirmDialog.close("cancel"));
  confirmDialog?.addEventListener("close", () => {
    const resolver = activeConfirmResolver;
    activeConfirmResolver = null;
    if (resolver) resolver(confirmDialog.returnValue === "confirm");
  });
  const shortcutsDialog = document.getElementById("shortcuts-dialog");
  document.getElementById("shortcuts-open")?.addEventListener("click", () => shortcutsDialog?.showModal());
  document.getElementById("shortcuts-close")?.addEventListener("click", () => shortcutsDialog?.close());
  shortcutsDialog?.addEventListener("click", (event) => {
    if (event.target === shortcutsDialog) shortcutsDialog.close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "?" && !event.ctrlKey && !event.metaKey && !event.altKey) {
      if (event.target.matches("input, textarea, select, [contenteditable='true']")) return;
      event.preventDefault();
      if (shortcutsDialog?.open) shortcutsDialog.close();
      else shortcutsDialog?.showModal();
    }
  });
  // Segmented controls write the setting they name, then the screen draws itself again.
  document.getElementById("screen").addEventListener("click", (event) => {
    const button = event.target.closest("[data-seg]");
    if (!button || button.disabled || !(button.dataset.seg in app.settings)) return;
    if (button.dataset.value === "__custom") return;  // "Your own…" opens a field (source.js).
    const raw = button.dataset.value;
    const current = app.settings[button.dataset.seg];
    app.settings[button.dataset.seg] = typeof current === "boolean" ? raw === "true"
      : typeof current === "number" ? Number(raw) : raw;
    render();
    scheduleSettingsSave({immediate: true});
  });
  // Setting fields: [data-setting] inputs save as they change, without drawing the screen again.
  document.getElementById("screen").addEventListener("input", (event) => {
    const field = event.target.closest("[data-setting]");
    if (!field) return;
    const key = field.dataset.setting;
    app.settings[key] = field.type === "checkbox" ? field.checked
      : field.type === "range" || field.type === "number" ? Number(field.value) : field.value;
    for (const mirror of document.querySelectorAll(`[data-setting="${key}"]`)) {
      if (mirror === field) continue;
      if (mirror.tagName === "SELECT") mirror.value = field.value;
      else if (mirror.type === "checkbox") mirror.checked = field.checked;
    }
    const out = document.querySelector(`[data-output="${key}"]`);
    if (out) out.textContent = field.dataset.format === "x" ? `${Number(field.value).toFixed(2)}×`
      : field.dataset.format === "%" ? `${field.value}%` : field.dataset.format === "s" ? `${Number(field.value).toFixed(2)} s` : field.value;
    saveSettings();
    scheduleSettingsSave({immediate: field.tagName === "SELECT" || field.type === "checkbox"});
  });
  document.getElementById("screen").addEventListener("change", (event) => {
    const field = event.target.closest("[data-setting]");
    if (!field) return;
    if (field.hasAttribute("data-redraw")) render();
    scheduleSettingsSave({immediate: true});
  });
  bindSource(app);
  bindReview(app);
  bindDub(app);
  bindLipSync(app);
  bindResult(app);
}

async function start() {
  try {
    app.boot = await api.get("boot");
  } catch (error) {
    document.getElementById("screen").innerHTML = `<p class="card empty">${esc(error.message)}</p>`;
    return;
  }
  const refreshGlobalLlm = async () => {
    try {
      const resp = await fetch("/api/llm/active", {cache: "no-store"});
      if (resp.ok && app.boot) {
        const data = await resp.json();
        if (data?.llm) {
          app.boot.llm = data.llm;
          render();
        }
      }
    } catch { /* ignore */ }
  };
  window.addEventListener("storage", (e) => { if (e.key === "h3:llm-updated-at") refreshGlobalLlm(); });
  try {
    if (window.parent && window.parent !== window) {
      window.parent.addEventListener("h3-llm-changed", refreshGlobalLlm);
    }
  } catch { /* cross-origin */ }
  const saved = restore();
  app.settings = {...defaults(app.boot), ...(saved.settings || {})};
  app.projects = app.boot.projects;
  app.pendingRuns = saved.pendingRuns || {};
  app.completedAuto = saved.completedAuto || null;
  app.project = saved.project || null;
  app.projectSettings = saved.projectSettings || null;
  app.projectSource = saved.projectSource || null;
  app.sourceTab = saved.sourceTab || "upload";
  app.source = saved.source || null;
  app.sessionId = saved.sessionId || null;
  app.screen = saved.screen || "source";
  bindChrome();
  if (app.boot.reload_volume) {
    watchWorkshop(!saved.sourceTab);
  } else {
    if (app.sessionId) await refresh({includePlayer: app.screen === "result", followProject: true});
    else render();
    poll();
  }
  document.title = `Dubbing${app.project ? ` · ${app.project.name}` : ""}`;
}

export const summaryLine = (session) => {
  const lines = session.board.lines;
  return `${plural(lines.length, "line")} · ${plural(session.board.speakers.length, "speaker")}`;
};

start();
