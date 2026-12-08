import {createPicturesAndPromptUI} from "./pictures_prompt.js";
import {bindFullscreen} from "./fullscreen.js";
import {
  API, POLL_MS, PULSE_MS, CHECK_DELAY_MS, DRAG_PX, MIN_SELECTION_S, PREFS, SESSION, BRIDGE, QUEUED,
  CHECK, CROSS, CHEVRON, PLAY_SVG, PAUSE_SVG, VOLUME_SVG, MUTE_SVG,
  svg, stored, loadPrefs, formatClock, fileUrl, computeRenderSize,
} from "./helpers.js";

// The Remake page. The browser holds the editor; a long selection's windows live in their project,
// and scrubbing asks the server for nothing unless a source can't play here.
(() => {
  const {$, h, visibleArea, createToast, createClient, activeLlmBanner, watchGlobalLlm} = globalThis.H3PageCommon;
  const {request, post} = createClient(API);
  const {toast, guard: safely} = createToast();
  const button = (label, onclick, className = "btn", extra = {}) =>
    h("button", {type: "button", className, onclick, ...extra}, label);

  const state = {
    boot: null, source: null, start: 0, end: 0, lastStart: 0, shortEdge: 480, maxWindow: 226, mix: 0,
    long: false, text: "", project: null, index: 0, frame: 0, mode: "Swap", pinned: true, smart: true, auto: true,
    viduVariant: "mini", viduResolution: "512", viduSeed: 42, viduDraft: false, viduDraftVideo: null,
    viduSegments: [], viduSegIndex: 0, viduEngineDrawerOpen: false, viduPromptView: "structured",
    keepRest: false, outputSpliced: false, renderFrames: null,
    slots: [null, null, null, null], useCarried: true, suggestion: "", previous: null, view: "source", wipe: 50,
    alignSlot: null, alignView: "Overlay", alignOpacity: 50, alignBlink: false, check: null, run: null, runSeen: -1, output: null, playing: false,
    muted: false, saveLabel: "All changes saved", projectFilter: "all", projectQuery: "", mobileTab: "frames",
    menu: false, renaming: null, confirming: null, confirmingClear: null, target: null, settings: null, quick: null,
  };
  const prefs = loadPrefs();
  const savePrefs = () => {
    const kept = {mode: state.mode, outputEdge: state.shortEdge, maxWindow: state.maxWindow, smart: state.smart,
                  viduVariant: state.viduVariant, viduResolution: state.viduResolution, viduSeed: state.viduSeed, viduDraft: state.viduDraft,
                  editWith: $("edit-model").value, muted: state.muted,
                  auto: state.auto, pinned: state.pinned};
    try { localStorage.setItem(PREFS, JSON.stringify(kept)); } catch { /* Private windows refuse it. */ }
  };

  // Timing -----------------------------------------------------------------
  const gpu = () => state.boot?.gpu !== false;
  const fps = () => state.boot.fps;
  const clock = (frames) => formatClock(frames, fps());
  const selectionFrames = () => Math.max(1, Math.floor((state.end - state.start) * fps() + 1e-6));
  const total = () => state.project?.frames ?? Math.min(selectionFrames(), state.maxWindow);
  const single = () => ({index: 0, own: [0, total()], render: [0, total()], hold: 0, kind: "start",
                         state: state.output ? "done" : "pending", state_name: state.output ? "Done" : "Not generated",
                         take: state.output, carried: null, prompt_auto: false, prompt: ""});
  const windows = () => state.project?.windows ?? [single()];
  const openWindow = () => windows()[state.index] ?? windows()[0];
  const windowAt = (frame) => {
    const found = windows().findIndex((window) => frame >= window.own[0] && frame < window.own[1]);
    return found < 0 ? windows().length - 1 : found;
  };
  // Pins, and the frames extraction reads, count from the start of what this window renders.
  const base = () => videoStart() + openWindow().render[0] / fps();
  const running = () => Boolean(state.run?.active);
  const playheadPin = () => state.frame - openWindow().render[0];
  const videoStart = () => state.project?.start ?? state.start;

  const selection = () => ({sha: state.source?.sha, start: state.start, end: state.end, short_edge: state.shortEdge,
                            mix: state.mix, max_window: state.maxWindow});
  const writer = () => ({backend: "global"});
  const originals = () => Object.fromEntries(state.slots.flatMap((slot, index) =>
    (slot?.original && slot.untouched ? [[index + 1, slot.original]] : [])));
  const beforeMap = () => Object.fromEntries(state.slots.flatMap((slot, index) =>
    (slot?.before?.path ? [[index + 1, {path: slot.before.path, untouched: Boolean(slot.before.untouched)}]] : [])));
  const viduSpan = () => Math.max(0.5, Number(((state.end || 0) - (state.start || 0)).toFixed(2)));
  const syncActiveViduSegment = () => {
    if (state.mode !== "Vidu S3") return;
    if (!state.viduSegments.length) {
      state.viduSegments = [{
        start: 0, end: viduSpan(),
        request: $("request").value, prompt: $("prompt").value,
        references: state.slots.filter(Boolean).map((s) => s.path).slice(0, 2),
      }];
      state.viduSegIndex = 0;
      return;
    }
    const idx = Math.max(0, Math.min(state.viduSegments.length - 1, state.viduSegIndex));
    state.viduSegIndex = idx;
    const seg = state.viduSegments[idx];
    seg.request = $("request").value;
    seg.prompt = $("prompt").value;
    seg.references = state.slots.filter(Boolean).map((s) => s.path).slice(0, 2);
  };
  const ensureViduSegments = () => {
    const span = viduSpan();
    if (!state.viduSegments.length) {
      state.viduSegments = [{
        start: 0, end: span,
        request: $("request").value, prompt: $("prompt").value,
        references: state.slots.filter(Boolean).map((s) => s.path).slice(0, 2),
      }];
      state.viduSegIndex = 0;
    } else if (state.viduSegments.length === 1) {
      state.viduSegments[0].start = 0;
      state.viduSegments[0].end = span;
    } else {
      state.viduSegments[0].start = 0;
      state.viduSegments[state.viduSegments.length - 1].end = Math.max(
        state.viduSegments[state.viduSegments.length - 1].start + 0.5, span,
      );
    }
    state.viduSegIndex = Math.max(0, Math.min(state.viduSegments.length - 1, state.viduSegIndex));
  };
  const viduSegmentsPayload = () => {
    if (state.mode !== "Vidu S3") return null;
    ensureViduSegments();
    syncActiveViduSegment();
    return state.viduSegments.map((seg) => ({
      time_range: [Number(seg.start || 0), Number(seg.end || viduSpan())],
      request: String(seg.request || ""),
      prompt: String(seg.prompt || ""),
      references: (seg.references || []).filter(Boolean).slice(0, 2),
    }));
  };
  const editFields = () => ({
    video: state.source?.path, selection: selection(), prompt: $("prompt").value, request: $("request").value,
    pinned: state.pinned, smart: state.smart, auto_prompts: state.auto, keep_rest: state.keepRest,
    window: state.index, mode: state.mode, originals: originals(), before: beforeMap(), use_carried: state.useCarried,
    vidu_variant: state.viduVariant, vidu_resolution: state.viduResolution, vidu_seed: state.viduSeed, vidu_draft: state.viduDraft,
    vidu_segments: viduSegmentsPayload(),
    vidu_segment_index: state.mode === "Vidu S3" ? state.viduSegIndex : null,
  });

  // Draft recovery for single-window (unsaved) sessions so reloads or Edit in Image round-trips never lose work.
  const saveDraft = () => {
    if (state.project || !state.source) return;
    const draft = {
      source: state.source, start: state.start, end: state.end, shortEdge: state.shortEdge,
      maxWindow: state.maxWindow, mix: state.mix, mode: state.mode, pinned: state.pinned,
      smart: state.smart, auto: state.auto, keepRest: state.keepRest,
      output: state.output, outputSpliced: state.outputSpliced,
      prompt: $("prompt").value, request: $("request").value,
      slots: state.slots.map((slot) => (slot ? {
        path: slot.path, pin: slot.pin, original: slot.original, untouched: Boolean(slot.untouched),
        before: slot.before || null, sent: Boolean(slot.sent),
      } : null)),
    };
    stored.set(SESSION.draft, JSON.stringify(draft));
  };
  const clearDraft = () => stored.remove(SESSION.draft);

  const reuseBreakdown = () => {
    if (!state.source || !state.keepRest) return null;
    const duration = Number(state.source.duration || 0);
    const startFrame = Math.max(0, Math.round(videoStart() * fps()));
    const remadeFrames = state.project?.frames ?? state.renderFrames;
    if (!remadeFrames) return null;
    const remadeStart = startFrame / fps();
    const remadeEnd = (startFrame + remadeFrames) / fps();
    const hasBefore = startFrame > 0;
    const hasAfter = startFrame + remadeFrames < Math.round(duration * fps());
    return {
      duration, startFrame, remadeFrames, remadeStart, remadeEnd, hasBefore, hasAfter,
      reusesAny: hasBefore || hasAfter,
    };
  };
  const editor = () => ({...editFields(), slots: state.slots, writer: writer()});

  // Saving and checking ----------------------------------------------------
  const setSaveLabel = (label) => {
    state.saveLabel = label;
    const node = $("save-state");
    if (node) {
      node.textContent = label;
      node.hidden = !state.project;
      node.dataset.state = label.startsWith("Saving") ? "saving" : label.startsWith("Couldn") ? "error" : "saved";
    }
  };

  let checkTimer;
  let checkRevision = 0;
  const queueCheck = () => {
    const revision = ++checkRevision;
    clearTimeout(checkTimer);
    checkTimer = setTimeout(safely(async () => {
      if (!state.source) return;
      const check = await post("/check", editor());
      if (revision !== checkRevision || !state.source) return;
      state.check = check;
      renderAction();
      renderNextRun();
    }), CHECK_DELAY_MS);
  };
  // Saves run one at a time: moving quickly across windows must keep them in order.
  let saving = Promise.resolve();
  let savedEditor;
  let pendingSaves = 0;
  const saveSession = crypto.getRandomValues(new Uint32Array(4)).join("-");
  let saveRevision = 0;
  const saveBody = (project) => ({
    ...editFields(), slots: state.slots.map((slot) => slot && {path: slot.path, pin: slot.pin}), project,
  });
  const saveWindow = (create = false) => {
    if (!state.project && !create) return Promise.resolve();
    // Autosave belongs to the open project, even while a selection change is pending.
    const body = saveBody(create ? null : state.project.key);
    const snapshot = JSON.stringify(body);
    const saveOrder = [saveSession, ++saveRevision];
    pendingSaves++;
    saving = saving.catch(() => {}).then(async () => {
      if (!create && snapshot === savedEditor) return;
      setSaveLabel("Saving…");
      try {
        const result = await post("/save", {...body, save_order: saveOrder});
        savedEditor = JSON.stringify({...body, project: result.key});
        setSaveLabel("All changes saved");
        return result;
      } catch (error) {
        setSaveLabel("Couldn't save");
        throw error;
      }
    }).finally(() => { pendingSaves--; });
    return saving;
  };
  // A save can finish after the selection has moved on to another project.
  const adoptSaved = (project) => {
    if (!project || project.key !== state.project?.key) return false;
    state.project = project;
    return true;
  };
  // Reports a failure instead of raising it. Leaving never depended on saving, so a
  // save that keeps failing must not trap anyone in a project.
  const autosave = async () => {
    try {
      if (adoptSaved(await saveWindow())) {
        renderTimeline();
        renderAction();
      }
    } catch (error) {
      toast(`This window's latest edits weren't saved: ${error.message}`, true);
    }
  };
  const flushNow = () => {
    if (!state.source) return;
    if (!state.project) { saveDraft(); return; }
    const body = saveBody(state.project.key);
    // A pending write can still replace the last acknowledged snapshot during unload.
    if (!pendingSaves && JSON.stringify(body) === savedEditor) return;
    post("/save", {...body, save_order: [saveSession, ++saveRevision]}, {keepalive: true}).catch(() => {});
  };
  const changed = () => { queueCheck(); savePrefs(); saveDraft(); };

  const loadEditor = (window) => {
    const pictures = window.pictures ?? [];
    state.slots = [0, 1, 2, 3].map((index) => (pictures[index]
      ? {path: pictures[index], pin: window.pins?.[index] ?? null,
         original: window.originals?.[index], untouched: Boolean(window.originals?.[index]),
         before: window.before?.[index] ?? null} : null));
    $("prompt").value = window.prompt ?? "";
    state.useCarried = window.use_carried ?? true;
    state.suggestion = "";
    state.previous = null;
    state.alignSlot = null;
    if (state.view === "align") state.view = "source";
  };

  const goToWindow = safely(async (index) => {
    if (index === state.index || !state.project) return;
    const key = state.project.key;
    adoptSaved(await saveWindow());
    if (state.project?.key !== key) return;
    state.index = index;
    stored.set(SESSION.window, String(index));
    loadEditor(openWindow());
    renderAll();
    queueCheck();
  });

  const setFrame = (frame, {follow = true} = {}) => {
    state.frame = Math.max(0, Math.min(total() - 1, Math.round(frame)));
    const index = windowAt(state.frame);
    if (follow && index !== state.index) goToWindow(index);
    renderPlayhead();
    seekVideos();
  };

  // Source and selection ---------------------------------------------------
  const showEditor = (open) => {
    $("editor").hidden = !open;
    $("start").hidden = open;
    queueFit();
  };
  const applySelection = (data) => {
    state.text = data.text;
    state.long = data.long;
    state.renderFrames = data.frames;
    const previous = state.project?.key;
    state.project = data.project;
    if (data.project) stored.set(SESSION.project, data.project.key);
    if (data.project && data.project.key !== previous) {
      state.index = 0;
      loadEditor(openWindow());
      state.mode = data.project.mode;
    } else if (!data.project && previous) {
      // A later window's frames belong to its old plan; window 1's become the new selection's.
      if (state.index) loadEditor({});
      state.index = 0;
    }
    state.frame = Math.min(state.frame, total() - 1);
  };
  let selectionRevision = 0;
  const refreshSelection = safely(async () => {
    if (!state.source) return;
    const revision = ++selectionRevision;
    const data = await post("/selection", {selection: selection()});
    if (revision !== selectionRevision) return;
    applySelection(data);
    renderAll();
    queueCheck();
  });

  const updateSizeOptions = () => {
    if (!state.boot) return;
    const w = state.source?.width || 0;
    const hVal = state.source?.height || 0;
    const autoSize = computeRenderSize(0, w, hVal);
    const autoLabel = autoSize
      ? `Auto · ${autoSize.outW}×${autoSize.outH}${autoSize.upscale ? " (2×)" : ""}`
      : "Auto, match source";
    $("short-edge").replaceChildren(
      h("option", {value: 0}, autoLabel),
      ...state.boot.short_edges.map((edge) => {
        const computed = computeRenderSize(edge, w, hVal);
        return h("option", {value: edge}, computed ? `${edge} · ${computed.sampledW}×${computed.sampledH}` : String(edge));
      }),
    );
    $("short-edge").value = String(state.shortEdge);
  };

  const renderCropGuide = () => {
    const guide = $("crop-guide");
    if (!guide) return;
    const showInView = state.view === "source" && state.source?.width > 0 && state.source?.height > 0;
    const computed = showInView ? computeRenderSize(state.shortEdge, state.source.width, state.source.height) : null;
    if (!computed) { guide.hidden = true; return; }
    const srcRatio = state.source.width / state.source.height;
    const dstRatio = computed.sampledW / computed.sampledH;
    const diff = Math.abs(srcRatio - dstRatio) / Math.max(srcRatio, dstRatio);
    if (diff <= 0.015) { guide.hidden = true; return; }
    guide.hidden = false;
    let widthPct = 100;
    let heightPct = 100;
    if (srcRatio > dstRatio) widthPct = (dstRatio / srcRatio) * 100;
    else heightPct = (srcRatio / dstRatio) * 100;
    guide.style.width = `${widthPct.toFixed(2)}%`;
    guide.style.height = `${heightPct.toFixed(2)}%`;
    guide.style.left = `${((100 - widthPct) / 2).toFixed(2)}%`;
    guide.style.top = `${((100 - heightPct) / 2).toFixed(2)}%`;
    $("crop-label").textContent = `Canvas crop ${computed.outW}×${computed.outH}`;
  };

  const applyStageAspect = (width, height) => {
    if (width > 0 && height > 0) {
      $("stage").style.aspectRatio = `${width} / ${height}`;
    } else {
      $("stage").style.aspectRatio = "";
    }
  };

  const showSource = (source) => {
    state.source = source;
    applyStageAspect(source.width, source.height);
    updateSizeOptions();
    $("audio-note").textContent = source.has_audio === false ? "No audio" : source.audio_note ? "Audio kept" : "";
    $("audio-note").title = source.audio_note ?? "";
    const extractAudioBtn = $("extract-audio");
    if (extractAudioBtn) extractAudioBtn.hidden = source.has_audio === false;
    const video = $("source-video");
    delete video.dataset.failed;
    video.src = fileUrl(source.path);
    const result = $("result-video");
    if (result.dataset.url) {
      delete result.dataset.url;
      result.removeAttribute("src");
      result.load();
    }
    $("run-status").hidden = !running();
    showEditor(true);
  };

  const useSource = safely(async (source) => {
    stored.remove(SESSION.project);
    stored.remove(SESSION.window);
    clearDraft();
    if (source.mode) {
      state.mode = source.mode;
      savePrefs();
    }
    state.start = state.lastStart = 0;
    state.end = state.mode === "Vidu S3" ? Number(source.duration || source.end) : source.end;
    state.mix = 0;
    state.frame = 0;
    state.index = 0;
    state.project = null;
    state.output = null;
    state.viduDraftVideo = null;
    state.keepRest = false;
    state.outputSpliced = false;
    state.view = "source";
    state.viduSegments = [];
    state.viduSegIndex = 0;
    loadEditor({});
    showSource(source);
    await refreshSelection();
    saveDraft();
  });

  const upload = safely(async (file) => {
    if (!file) return;
    $("upload-status").textContent = `Uploading ${file.name}…`;
    const form = new FormData();
    form.append("file", file);
    try {
      await useSource(await request("POST", "/source", form, {form: true}));
    } finally {
      $("upload-status").textContent = "";
    }
  });

  const openProject = safely(async (key, {initialWindow = 0} = {}) => {
    await autosave();
    const data = await post(`/projects/${key}/load`);
    const chosen = data.selection;
    const targetWindow = Math.max(0, Math.min((data.windows?.length || 1) - 1, Number(initialWindow) || 0));
    Object.assign(state, {start: chosen.start, lastStart: chosen.start, end: chosen.end, shortEdge: chosen.short_edge,
                          mix: chosen.mix, maxWindow: chosen.max_window, mode: data.mode, smart: data.smart,
                          pinned: data.pinned, auto: data.auto_prompts, keepRest: Boolean(data.keep_rest),
                          long: data.long, project: data, index: targetWindow,
                          frame: data.windows?.[targetWindow]?.own?.[0] ?? 0, output: data.output,
                          outputSpliced: Boolean(data.output_spliced), view: "source",
                          viduVariant: data.vidu_variant || state.viduVariant,
                          viduResolution: data.vidu_resolution || state.viduResolution,
                          viduSeed: data.vidu_seed != null ? Number(data.vidu_seed) : state.viduSeed,
                          viduDraft: Boolean(data.vidu_draft),
                          viduSegments: Array.isArray(data.vidu_segments) && data.vidu_segments.length
                            ? data.vidu_segments.map((seg) => ({
                              start: Number(seg.time_range?.[0] ?? seg.start ?? 0),
                              end: Number(seg.time_range?.[1] ?? seg.end ?? Math.max(0.5, chosen.end - chosen.start)),
                              request: String(seg.request || ""),
                              prompt: String(seg.prompt || ""),
                              references: Array.isArray(seg.references) ? seg.references.filter(Boolean).slice(0, 2) : [],
                            }))
                            : [],
                          viduSegIndex: 0,
                          menu: false, check: null, saveLabel: "All changes saved"});
    if ($("vidu-variant")) $("vidu-variant").value = state.viduVariant;
    if ($("vidu-resolution")) $("vidu-resolution").value = state.viduResolution;
    if ($("vidu-seed")) $("vidu-seed").value = String(state.viduSeed);
    if ($("vidu-draft")) $("vidu-draft").checked = state.viduDraft;
    stored.set(SESSION.project, data.key);
    stored.set(SESSION.window, String(targetWindow));
    clearDraft();
    $("request").value = data.request;
    loadEditor(openWindow());
    if (state.mode === "Vidu S3") loadActiveViduSegmentIntoEditor();
    showSource(data.source_info);
    savedEditor = JSON.stringify(saveBody(data.key));
    renderAll();
    queueCheck();
    if (data.note) toast(data.note);
  });

  const closeProject = safely(async ({save = true} = {}) => {
    if (save) await autosave();
    stored.remove(SESSION.project);
    stored.remove(SESSION.window);
    clearDraft();
    state.source = null;
    state.project = null;
    state.menu = false;
    showEditor(false);
    await refreshProjects();
  });

  const refreshProjects = safely(async () => {
    state.boot.projects = (await request("GET", "/projects")).projects;
    renderMenu();
    renderStart();
  });

  // Pictures ---------------------------------------------------------------
  const emptySlot = () => state.slots.findIndex((slot) => !slot);

  const measure = safely(async (index, view = "Overlay") => {
    const slot = state.slots[index];
    if (!slot || slot.untouched || slot.pin === null || slot.pin === undefined) return;
    slot.align = await post("/align/check", {video: state.source.path, base: base(), picture: slot.path,
                                             pin: slot.pin, view});
    renderPictures();
    if (state.view === "align") renderViewer();
  });

  const replacePicture = (index, path, {before = null, untouched = false} = {}) => {
    const slot = state.slots[index];
    // Undoing passes ``before: false``: the picture it replaces isn't kept to undo again.
    const previous = before === false ? null
      : before ?? (slot?.path ? {path: slot.path, untouched: Boolean(slot.untouched)} : null);
    // A picture for an empty slot belongs at the playhead, like an extracted frame.
    state.slots[index] = {...slot, path, pin: slot?.pin ?? playheadPin(), untouched, sent: false, align: null, before: previous};
    afterPictures();
    measure(index);
  };
  const addPicture = (path, pin = playheadPin()) => {
    const index = state.target ?? emptySlot();
    state.target = null;
    if (index < 0) throw new Error("All four slots are full. Remove a picture first.");
    state.slots[index] = {path, pin: state.slots[index]?.pin ?? pin};
    afterPictures();
    measure(index);
  };
  const afterPictures = () => {
    syncActiveViduSegment();
    renderPictures();
    renderViduSegments();
    renderTimeline();
    changed();
    autosave();
  };

  const uploadPictureFile = safely(async (file, targetSlot = null) => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const {path} = await request("POST", "/picture", form, {form: true});
    const slot = targetSlot ?? state.target;
    state.target = null;
    if (slot !== null && slot !== undefined && state.slots[slot]) {
      replacePicture(slot, path);
    } else {
      state.target = slot;
      addPicture(path);
    }
  });

  const extractFrame = safely(async () => {
    const index = emptySlot();
    if (index < 0) throw new Error("All four slots are full. Remove a picture first.");
    const data = await post("/extract", {video: state.source.path, base: base(), frame: playheadPin()});
    state.slots[index] = {path: data.path, pin: data.pin, original: data.original, untouched: true};
    afterPictures();
  });

  const sleep = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

  // Repaints the picture where it is. It finishes on its own if you move on, and only lands if its slot still holds it.
  const quickEdit = safely(async (index) => {
    const slot = state.slots[index];
    const prompt = (slot.quick ?? "").trim();
    if (!prompt) throw new Error("Write what to change in the frame.");
    const opened = state.index;
    state.quick = {index, status: "Starting image edit…"};
    renderPictures();
    try {
      let {run} = await post("/quick-edit", {picture: slot.path, prompt, engine: gpu() && $("edit-model").value !== "gpt_image" ? "qwen" : "gpt_image"});
      while (run.active) {
        await sleep(POLL_MS);
        ({run} = await request("GET", "/quick-edit/run"));
        state.quick.status = run.status;
        const line = $("quick-status");
        if (line) line.textContent = run.status;
      }
      if (run.error) throw new Error(run.error);
      if (!run.result_url) return;
      if (state.index !== opened || state.slots[index]?.path !== slot.path) {
        toast("The edit finished after the picture changed, so it's in Media instead.");
        return;
      }
      replacePicture(index, run.result_url, {before: {path: slot.path, untouched: Boolean(slot.untouched)}});
    } finally {
      state.quick = null;
      renderPictures();
    }
  });

  const sendToImage = safely(async (index) => {
    const slot = state.slots[index];
    const model = $("edit-model").value;
    await autosave();
    saveDraft();
    const sent = await post("/send-to-image", {path: slot.path, model});
    const bridge = window.parent === window ? null : window.parent.document.getElementById(BRIDGE.edit(model));
    if (!sent.url && !bridge) throw new Error("Open Remake in the app to edit in Image.");
    slot.sent = true;
    saveDraft();
    renderPictures();
    if (sent.url) window.open(sent.url, "_blank");
    else bridge.click();
  });

  const openVideoLibrary = safely(async () => {
    const dialog = $("library");
    const grid = h("div", {className: "library-grid"});
    const search = async (query = "") => {
      const {items} = await request("GET", `/library?limit=60&kind=video&query=${encodeURIComponent(query)}`);
      if (!items.length) {
        grid.replaceChildren(h("p", {className: "small muted"}, "No videos found in Media."));
        return;
      }
      grid.replaceChildren(...items.map((item, idx) => h("button", {
        type: "button", className: idx === 0 && !query ? "latest" : "",
        title: item.caption || "Video",
        "aria-label": item.caption || "Video",
        onclick: safely(async () => {
          dialog.close();
          $("upload-status").textContent = "Loading video from Media…";
          try {
            const source = await post("/source/library", {source: item.path});
            await useSource(source);
          } finally {
            $("upload-status").textContent = "";
          }
        }),
      }, h("img", {src: item.thumb, alt: ""}),
         idx === 0 && !query ? h("span", {className: "lib-newest"}, "Newest") : null,
         h("span", {className: "lib-caption"}, item.caption || ""))));
    };
    dialog.replaceChildren(
      h("div", {className: "row between"}, h("h2", {}, "Choose video from Media"), button("Close", () => dialog.close(), "btn quiet")),
      h("input", {className: "field", placeholder: "Search videos", "aria-label": "Search videos",
                  onchange: safely((event) => search(event.target.value))}),
      grid,
      h("div", {}, button("Upload a video", () => { dialog.close(); $("video-input").click(); })),
    );
    await search();
    const area = visibleArea();
    dialog.style.marginTop = `${Math.max(16, area.top + 24)}px`;
    dialog.showModal();
  });

  const useLatestFromLibrary = safely(async (slot) => {
    const {items} = await request("GET", "/library?limit=1");
    if (!items.length) throw new Error("No images in Media yet.");
    const {path} = await post("/picture/library", {source: items[0].path});
    if (slot !== null && slot !== undefined && state.slots[slot]) replacePicture(slot, path);
    else { state.target = slot; addPicture(path); }
  });

  const openLibrary = safely(async (slot = null) => {
    state.target = slot;
    const dialog = $("library");
    const grid = h("div", {className: "library-grid"});
    const search = async (query = "") => {
      const {items} = await request("GET", `/library?limit=60&query=${encodeURIComponent(query)}`);
      grid.replaceChildren(...items.map((item, idx) => h("button", {
        type: "button", className: idx === 0 && !query ? "latest" : "",
        title: idx === 0 && !query ? `${item.caption || "Latest image"} (Newest)` : item.caption,
        "aria-label": item.caption || "Image",
        onclick: safely(async () => {
          const {path} = await post("/picture/library", {source: item.path});
          dialog.close();
          if (slot !== null && state.slots[slot]) replacePicture(slot, path);
          else addPicture(path);
        }),
      }, h("img", {src: item.thumb, alt: ""}),
         idx === 0 && !query ? h("span", {className: "lib-newest"}, "Newest") : null,
         item.caption ? h("span", {className: "lib-caption"}, item.caption) : null)));
    };
    dialog.replaceChildren(
      h("div", {className: "row between"}, h("h2", {}, "Choose from Media"), button("Close", () => dialog.close(), "btn quiet")),
      h("input", {className: "field", placeholder: "Search images", "aria-label": "Search images",
                  onchange: safely((event) => search(event.target.value))}),
      grid,
      h("div", {}, button("Upload an image", () => { dialog.close(); $("picture-input").click(); })),
    );
    await search();
    const area = visibleArea();
    dialog.style.marginTop = `${Math.max(16, area.top + 24)}px`;
    dialog.showModal();
  });

  // Running ----------------------------------------------------------------
  const queue = () => (state.project ? state.project.windows.filter((window) => QUEUED.includes(window.state)) : []);
  const allTaken = () => Boolean(state.project) && state.project.windows.every((window) => window.take);

  let shownRendering = -1;
  const activeRenderingWindow = () => {
    if (!running()) return -1;
    if (state.run.project && state.run.project !== state.project?.key) return -1;
    const match = /^Window\s+(\d+)\s+of\s+\d+/i.exec(state.run?.status || "");
    return match ? Number(match[1]) - 1 : -1;
  };

  const startRun = safely(async () => {
    const {run} = await post("/generate", {...editor(), project: state.project?.key});
    watchRun(run);
  });

  const startViduRefine = safely(async () => {
    if (!state.viduDraftVideo) return;
    const {run} = await post("/vidu-refine", {video: state.viduDraftVideo, project: state.project?.key});
    watchRun(run);
  });

  const testActiveViduSegment = safely(async () => {
    if (state.mode !== "Vidu S3" || !state.source) return;
    ensureViduSegments();
    syncActiveViduSegment();
    const seg = state.viduSegments[state.viduSegIndex];
    if (!seg) return;
    const segSpan = Math.max(0.5, Number((seg.end - seg.start).toFixed(2)));
    const absStart = Number((state.start + seg.start).toFixed(2));
    const absEnd = Number((absStart + segSpan).toFixed(2));
    const payload = {
      ...editor(),
      selection: {...selection(), start: absStart, end: absEnd},
      prompt: seg.prompt || "",
      vidu_draft: true,
      vidu_segments: [{
        time_range: [0, segSpan],
        request: seg.request || "",
        prompt: seg.prompt || "",
        references: (seg.references || []).filter(Boolean).slice(0, 2),
      }],
      project: state.project?.key,
    };
    const {run} = await post("/generate", payload);
    watchRun(run);
  });

  const regenActiveViduSegment = safely(async () => {
    if (state.mode !== "Vidu S3" || !state.source || !state.viduDraftVideo) return;
    ensureViduSegments();
    syncActiveViduSegment();
    const payload = {
      ...editor(),
      vidu_draft: true,
      vidu_patch_video: state.viduDraftVideo,
      vidu_patch_segment_index: state.viduSegIndex,
      project: state.project?.key,
    };
    const {run} = await post("/generate", payload);
    watchRun(run);
  });

  const renderViduCache = (stats) => {
    const btn = $("vidu-clear-cache");
    if (!btn) return;
    const files = Number(stats?.files || 0);
    const mb = Number(stats?.mb || 0);
    btn.hidden = files <= 0;
    btn.textContent = `Clear cache (${mb.toFixed(1)} MB)`;
  };

  const refreshViduCache = async () => {
    try {
      const data = await request("GET", "/vidu-cache");
      renderViduCache(data.cache);
    } catch { /* ignore */ }
  };

  const combine = safely(async () => {
    $("run-status").hidden = false;
    $("run-status").textContent = "Joining the windows…";
    const {output, status, spliced} = await post("/combine", {selection: selection(), keep_rest: state.keepRest});
    $("run-status").textContent = status;
    state.project = (await request("GET", `/projects/${state.project.key}`));
    state.output = output;
    state.outputSpliced = Boolean(spliced ?? state.project?.output_spliced);
    state.view = "result";
    renderAll();
  });

  const primary = () => {
    if (state.mode !== "Vidu S3" && state.project && !queue().length) return combine();
    return startRun();
  };

  const regenerate = safely(async () => {
    state.project = await post("/window/mark", {...editor(), project: state.project?.key});
    renderTimeline();
    await startRun();
  });

  const regenerateChain = safely(async () => {
    if (!state.project) return;
    state.project = await post("/window/mark", {...editor(), project: state.project.key, chain: true});
    renderTimeline();
    renderInspector();
    await startRun();
  });

  const selectTake = safely(async (takePath) => {
    if (!state.project) return;
    state.project = await post("/window/take", {
      selection: selection(), project: state.project.key, window: state.index, take: takePath,
    });
    state.output = state.project.output;
    state.outputSpliced = Boolean(state.project.output_spliced);
    renderAll();
    queueCheck();
    toast("Switched active take for this window.");
  });

  const extractAudio = safely(async () => {
    if (!state.source) return;
    const btn = $("extract-audio");
    btn.disabled = true;
    try {
      const open = openWindow();
      const startSec = base();
      const endSec = startSec + (open.render[1] - open.render[0]) / fps();
      const data = await post("/extract-audio", {video: state.source.path, start: startSec, end: endSec});
      toast(`Extracted audio to ${data.audio_path.split(/[\\/]/).pop()}. Opening Audio Studio…`);
      if (data.audio_studio_url) window.open(data.audio_studio_url, "_blank");
    } finally {
      btn.disabled = false;
    }
  });

  const syncProject = safely(async () => {
    if (!state.project) return;
    const project = await request("GET", `/projects/${state.project.key}`);
    state.project = project;
    const open = openWindow();
    // A prompt the run wrote reaches the editor; one you're typing stays yours.
    if (open.prompt_auto && document.activeElement !== $("prompt")) $("prompt").value = open.prompt;
    if (project.output) {
      state.output = project.output;
      state.outputSpliced = Boolean(project.output_spliced);
    }
  });

  let pollTimer;
  const watchRun = (run) => {
    const wasActive = running();
    state.run = run;
    const status = $("run-status");
    status.hidden = !run;
    if (run) {
      status.textContent = run.error || run.status;
      status.className = run.error ? "status error" : "status";
    }
    renderAction();
    renderRunBar();
    if (run && run.revision !== state.runSeen) {
      state.runSeen = run.revision;
      syncProject().then(() => {
        const isViduRun = run.kind === "generate_vidu_s3" || run.kind === "refine_vidu_s3" || state.mode === "Vidu S3";
        if (run.result_url && (!state.project || isViduRun)) {
          state.output = run.result_url;
          state.outputSpliced = Boolean(run.spliced);
          if (isViduRun) state.viduDraftVideo = run.draft ? (run.draft_video || null) : null;
          saveDraft();
        }
        if (wasActive && !run.active && !run.error && state.output) state.view = "result";
        if (isViduRun && !run.active) refreshViduCache();
        renderAll();
        queueCheck();
        refreshProjects();
      });
    } else if (state.project && activeRenderingWindow() !== shownRendering) {
      renderTimeline();
    }
    clearTimeout(pollTimer);
    if (run?.active) {
      pollTimer = setTimeout(safely(async () => watchRun((await request("GET", "/run")).run)), POLL_MS);
    }
  };

  let pulseInFlight = false;
  const pulseNow = async () => {
    if (pulseInFlight) return;
    pulseInFlight = true;
    try {
      const frame = window.frameElement;
      if (!document.hidden && (!frame || frame.offsetParent !== null)) {
        const data = await request("GET", `/pulse?collect=${Boolean(state.source)}&accept_source=${!running()}`);
        if (data.incoming_source) {
          await autosave();
          await useSource(data.incoming_source);
          toast(`Loaded "${data.incoming_source.name}" from Storyboard.`);
          return;
        }
        for (const {slot, path} of data.inbox) replacePicture(slot - 1, path);
        if (data.settings !== state.settings) {
          state.settings = data.settings;
          queueCheck();
        }
      }
    } catch { /* The next pulse tries again. */ }
    finally { pulseInFlight = false; }
  };
  const pulse = async () => {
    await pulseNow();
    setTimeout(pulse, PULSE_MS);
  };

  // Rendering --------------------------------------------------------------
  const pressed = (list, current, pick) => list.map(([value, label]) =>
    h("button", {type: "button", "aria-pressed": String(value === current), onclick: () => pick(value)}, label));

  const bold = (text) => String(text).split("**").map((part, index) => (index % 2 ? h("strong", {}, part) : part));

  const projectDone = (row) => Boolean(row.states?.length) && row.states.every((value) => value === "done");
  const projectBadge = (row) => {
    if (!row.states?.length) return "";
    const done = row.states.filter((value) => value === "done").length;
    if (done === row.states.length) return "Completed";
    const outdated = row.states.filter((value) => value === "outdated").length;
    return outdated ? `${done}/${row.states.length} done · ${outdated} outdated` : `${done}/${row.states.length} done`;
  };
  const projectRow = (row, onclick) => {
    const badge = projectBadge(row);
    return h("button", {type: "button", className: "project-row", onclick},
      h("span", {className: "thumb"},
        row.thumb ? h("img", {src: fileUrl(row.thumb), alt: ""}) : null,
        badge ? h("span", {className: "thumb-badge", "aria-hidden": "true"}, badge) : null),
      h("span", {className: "about"},
        h("strong", {}, row.name),
        row.states?.length ? h("span", {className: "states", "aria-hidden": "true"},
          row.states.map((value) => h("i", {className: value}))) : null,
        h("span", {className: "small muted"}, row.meta)));
  };

  const SWAP_SVG = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';
  const EDIT_SVG = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
  const VIDU_SVG = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2L12 3z"/></svg>';
  const MODES = [["Swap", "Replace a character or subject. Their moves and lip sync stay.", "Viggle · Swap LoRA", SWAP_SVG],
                 ["Edit", "Change objects, background, weather or light around the action.", "Viggle · Edit LoRA", EDIT_SVG],
                 ["Vidu S3", "Direct full-clip editing with text and 0–2 raw reference images — no keyframe repainting needed.", "S3-Editing · Mini / Pro", VIDU_SVG]];
  const renderStart = () => {
    const allProjects = state.boot.projects || [];
    $("no-projects").hidden = allProjects.length > 0;
    const controls = $("projects-controls");
    if (controls) controls.hidden = allProjects.length === 0;
    const doneCount = allProjects.filter(projectDone).length;
    const progressCount = allProjects.length - doneCount;
    const filterEl = $("project-filter");
    if (filterEl) {
      filterEl.replaceChildren(...pressed([
        ["all", `All (${allProjects.length})`],
        ["progress", `In progress (${progressCount})`],
        ["done", `Completed (${doneCount})`],
      ], state.projectFilter, (value) => { state.projectFilter = value; renderStart(); }));
    }
    const q = state.projectQuery.trim().toLowerCase();
    const filtered = allProjects.filter((row) => {
      if (state.projectFilter === "done" && !projectDone(row)) return false;
      if (state.projectFilter === "progress" && projectDone(row)) return false;
      if (q && !String(row.name || "").toLowerCase().includes(q) && !String(row.meta || "").toLowerCase().includes(q)) return false;
      return true;
    });
    $("start-projects").replaceChildren(...(filtered.length
      ? filtered.map((row) => projectRow(row, () => openProject(row.key)))
      : allProjects.length
        ? [h("p", {className: "small muted"}, "No projects match that filter.")]
        : []));
    $("start-mode").replaceChildren(...MODES.map(([mode, line, badge, icon]) => h("button", {
      type: "button", className: "mode-card", "aria-pressed": String(state.mode === mode),
      onclick: () => { state.mode = mode; savePrefs(); renderStart(); },
    },
    h("span", {className: "mode-card-head"},
      h("span", {className: "mode-card-title"}, h("span", {className: "mode-card-icon"}, svg(icon)), h("strong", {}, mode)),
      h("span", {className: "mode-card-pill mono"}, badge)),
    h("span", {className: "small muted"}, line))));
  };

  const renderMenu = () => {
    const menu = $("menu");
    menu.hidden = !state.menu;
    $("project-button").setAttribute("aria-expanded", String(state.menu));
    if (!state.menu) return;
    const rows = state.boot.projects.map((row) => {
      const open = row.key === state.project?.key;
      const renaming = state.renaming === row.key;
      const confirmingClear = state.confirmingClear === row.key;
      const confirming = state.confirming === row.key;
      const name = renaming
        ? h("input", {className: "field", value: row.name, "aria-label": "Project name",
                      onchange: safely(async (event) => {
                        const data = await request("PATCH", `/projects/${row.key}`, {name: event.target.value});
                        state.boot.projects = data.projects;
                        state.renaming = null;
                        if (open) state.project.name = event.target.value;
                        renderAction();
                        renderMenu();
                      })})
        : button(row.name, () => openProject(row.key), "btn quiet");
      return h("div", {className: open ? "menu-row on" : "menu-row"},
        h("div", {className: "grow"}, name, h("div", {className: "small muted"}, row.meta)),
        confirming
          ? h("div", {className: "row menu-confirm danger-confirm"},
            h("span", {className: "small muted grow"}, "Deletes its renders and copy of the source. Combined videos stay in Media."),
            button("Delete project", safely(async () => {
              await saving.catch(() => {});
              const data = await request("DELETE", `/projects/${row.key}`);
              state.boot.projects = data.projects;
              state.confirming = null;
              if (open) await closeProject({save: false});
              renderMenu();
            }), "btn compact danger"),
            button("Keep it", () => { state.confirming = null; renderMenu(); }, "btn quiet compact"))
          : confirmingClear
            ? h("div", {className: "row menu-confirm"},
              h("span", {className: "small muted grow"}, "Removes unused history takes. Active window takes and Media outputs stay."),
              button("Clear history takes", safely(async () => {
                await saving.catch(() => {});
                const data = await post(`/projects/${row.key}/clear-history-takes`, {});
                state.boot.projects = data.projects;
                state.confirmingClear = null;
                renderMenu();
                toast(data.message || "Cleared history takes.");
              }), "btn compact"),
              button("Keep them", () => { state.confirmingClear = null; renderMenu(); }, "btn quiet compact"))
            : h("div", {className: "row tightrow"},
              button(renaming ? "Done" : "Rename", () => { state.renaming = renaming ? null : row.key; state.confirmingClear = null; renderMenu(); }, "btn quiet compact"),
              button("Clear takes", () => { state.confirmingClear = row.key; state.confirming = null; state.renaming = null; renderMenu(); }, "btn quiet compact"),
              button("Delete", () => { state.confirming = row.key; state.confirmingClear = null; state.renaming = null; renderMenu(); }, "btn quiet compact")));
    });
    menu.replaceChildren(
      h("div", {className: "row between menu-head"}, h("span", {className: "small muted strong"}, "Projects"),
        h("div", {className: "row tightrow"},
          state.boot.has_library ? button("From Media", () => { state.menu = false; renderMenu(); openVideoLibrary(); }, "btn quiet compact") : null,
          button("New from a video", closeProject, "btn compact"))),
      ...rows);
  };

  const renderAction = () => {
    const name = state.project?.name ?? state.source?.name ?? "";
    const line = state.project
      ? `${(state.project.frames / fps()).toFixed(1)} s · ${state.project.rendered} of ${windows().length} windows rendered`
      : `${state.source?.info ?? ""}`;
    $("project-button").replaceChildren(h("strong", {}, name, svg(CHEVRON)), h("span", {className: "small muted"}, line));
    $("mode").replaceChildren(...pressed([["Swap", "Swap"], ["Edit", "Edit"], ["Vidu S3", "Vidu S3"]], state.mode, (mode) => {
      if (state.mode === "Vidu S3" && mode !== "Vidu S3") syncActiveViduSegment();
      state.mode = mode;
      if (mode === "Vidu S3") {
        ensureViduSegments();
        loadActiveViduSegmentIntoEditor();
      }
      applyModeVisibility();
      renderAction();
      renderPictures();
      renderViduSegments();
      renderPromptMeta();
      changed();
      autosave();
    }));
    MODES.forEach(([, line], index) => { $("mode").children[index].title = line; });
    applyModeVisibility();

    const check = state.check;
    const step = check?.step;
    const order = ["source", "frames", "prompt"];
    const reached = step ? order.indexOf(step) : order.length;
    const isVidu = state.mode === "Vidu S3";
    const filled = state.slots.filter(Boolean);
    const edited = filled.filter((slot) => !slot.untouched).length;
    const sections = presentSections($("prompt").value).length;
    const segCount = isVidu ? Math.max(1, state.viduSegments.length) : 1;
    const totalRefs = isVidu
      ? new Set(state.viduSegments.flatMap((s) => s.references || []).filter(Boolean)).size
      : filled.length;
    const names = isVidu ? ["Source", "Segments & Refs", "6-Section Prompt"] : ["Source", "Frames", "Prompt"];
    const labels = isVidu
      ? [
        names[0],
        `${segCount} seg${segCount === 1 ? "" : "s"} · ${totalRefs} ref${totalRefs === 1 ? "" : "s"}`,
        `${names[2]} · ${sections} of 6`,
      ]
      : [names[0],
         filled.length ? `${names[1]} · ${edited} of ${filled.length} edited` : names[1],
         `${names[2]} · ${sections} of 6`];
    $("steps").replaceChildren(...order.map((key, index) => {
      const done = index < reached;
      const now = index === reached;
      return h("button", {type: "button", className: done ? "step done" : now ? "step now" : "step",
                          title: now && check?.message ? `${check.message} Click to go there.` : `Go to ${names[index]}`,
                          "aria-label": `${labels[index]} step, ${done ? "done" : now ? "needed next" : "to do"}`,
                          onclick: () => jumpTo(key)},
        done ? svg(CHECK) : h("span", {className: "dot"}), labels[index]);
    }));
    $("readiness").textContent = check?.message ?? "";
    setSaveLabel(state.saveLabel);

    const action = $("primary");
    const waiting = queue().length;
    const isDraft = isVidu && state.viduDraft;
    let label = isVidu
      ? (isDraft
        ? (segCount > 1 ? `Draft ${segCount} segments (1×)` : "Draft with Vidu S3 (1×)")
        : (segCount > 1 ? `Render ${segCount} segments` : "Edit with Vidu S3"))
      : "Generate remake";
    let blocked = !check?.ready;
    if (!isVidu && state.project) {
      if (waiting) label = waiting === 1 ? "Render 1 window" : `Render ${waiting} windows`;
      else if (allTaken() && !state.project.output) { label = "Combine final video"; blocked = false; }
      else { label = "All windows rendered"; blocked = true; }
    } else if (state.output) {
      label = isVidu
        ? (isDraft ? "Draft again (1×)" : (segCount > 1 ? `Render ${segCount} segments again` : "Edit again"))
        : "Generate again";
    }
    action.textContent = running() ? "Generating…" : label;
    action.disabled = !gpu() || blocked || running();
    if (!gpu()) action.textContent = "Render in Studio";
    $("stop").hidden = !running();
    const refineBtn = $("vidu-refine-btn");
    const showDraftRefine = Boolean(isVidu && state.viduDraftVideo && gpu() && !running());
    if (refineBtn) {
      refineBtn.hidden = !showDraftRefine;
      refineBtn.disabled = running();
    }
    const draftBanner = $("vidu-draft-banner");
    if (draftBanner) {
      draftBanner.hidden = !showDraftRefine;
      if ($("vidu-banner-refine")) $("vidu-banner-refine").disabled = running();
    }
    $("primary-detail").textContent = primaryDetail(waiting);
  };

  const loadActiveViduSegmentIntoEditor = () => {
    if (state.mode !== "Vidu S3") return;
    ensureViduSegments();
    const seg = state.viduSegments[state.viduSegIndex];
    if (!seg) return;
    $("request").value = seg.request || "";
    $("prompt").value = seg.prompt || "";
    const refs = (seg.references || []).filter(Boolean).slice(0, 2);
    state.slots = [
      refs[0] ? {path: refs[0], pin: 0, untouched: false} : null,
      refs[1] ? {path: refs[1], pin: 0, untouched: false} : null,
      null,
      null,
    ];
  };

  const selectViduSegment = (index, {seek = false} = {}) => {
    if (state.mode !== "Vidu S3") return;
    syncActiveViduSegment();
    state.viduSegIndex = Math.max(0, Math.min(state.viduSegments.length - 1, index));
    loadActiveViduSegmentIntoEditor();
    if (seek && state.source) {
      const seg = state.viduSegments[state.viduSegIndex];
      setFrame(Math.round((seg.start || 0) * fps()), {follow: false});
    }
    renderPictures();
    renderViduSegments();
    renderPromptMeta();
    queueCheck();
  };

  const splitViduSegmentAtPlayhead = () => {
    if (state.mode !== "Vidu S3" || !state.source) return;
    ensureViduSegments();
    syncActiveViduSegment();
    const relTime = Number((state.frame / fps()).toFixed(1));
    const idx = state.viduSegIndex;
    const seg = state.viduSegments[idx];
    const cut = (relTime > seg.start + 0.4 && relTime < seg.end - 0.4)
      ? relTime
      : Number(((seg.start + seg.end) / 2).toFixed(1));
    if (cut <= seg.start + 0.3 || cut >= seg.end - 0.3) {
      toast("Selected segment is too short to split.", true);
      return;
    }
    const origEnd = seg.end;
    seg.end = cut;
    state.viduSegments.splice(idx + 1, 0, {
      start: cut,
      end: origEnd,
      request: "",
      prompt: "",
      references: [...(seg.references || [])],
    });
    selectViduSegment(idx + 1);
    toast(`Split segment at ${cut.toFixed(1)} s. Swap or clear references for Segment ${idx + 2}.`);
  };

  const addViduSegment = () => {
    if (state.mode !== "Vidu S3") return;
    ensureViduSegments();
    syncActiveViduSegment();
    const last = state.viduSegments[state.viduSegments.length - 1];
    const span = viduSpan();
    if (last.end - last.start >= 1.0) {
      const mid = Number(((last.start + last.end) / 2).toFixed(1));
      const oldEnd = last.end;
      last.end = mid;
      state.viduSegments.push({start: mid, end: Math.max(mid + 0.5, oldEnd, span), request: "", prompt: "", references: []});
    } else {
      state.viduSegments.push({start: last.end, end: Number((last.end + 2.0).toFixed(1)), request: "", prompt: "", references: []});
    }
    selectViduSegment(state.viduSegments.length - 1);
  };

  const duplicateViduSegment = () => {
    if (state.mode !== "Vidu S3") return;
    ensureViduSegments();
    syncActiveViduSegment();
    const seg = state.viduSegments[state.viduSegIndex];
    const mid = Number(((seg.start + seg.end) / 2).toFixed(1));
    const origEnd = seg.end;
    if (origEnd - seg.start < 1.0) {
      toast("Segment is too short to split-duplicate.", true);
      return;
    }
    seg.end = mid;
    state.viduSegments.splice(state.viduSegIndex + 1, 0, {
      start: mid, end: origEnd,
      request: seg.request, prompt: seg.prompt,
      references: [...(seg.references || [])],
    });
    selectViduSegment(state.viduSegIndex + 1);
  };

  const removeViduSegment = () => {
    if (state.mode !== "Vidu S3" || state.viduSegments.length <= 1) return;
    syncActiveViduSegment();
    const idx = state.viduSegIndex;
    const removed = state.viduSegments.splice(idx, 1)[0];
    if (idx > 0) state.viduSegments[idx - 1].end = removed.end;
    else state.viduSegments[0].start = 0;
    state.viduSegIndex = Math.max(0, idx - 1);
    loadActiveViduSegmentIntoEditor();
    renderPictures();
    renderViduSegments();
    renderPromptMeta();
    queueCheck();
  };

  const VIDU_EDIT_SECTIONS = [
    "Multimodal Input Description",
    "Visual Style",
    "Static Description",
    "Retention Analysis",
    "Shot Overview",
    "Frame Overlays",
  ];
  const parseViduEditingSections = (text) => {
    const names = state.boot?.vidu_s3?.sections?.length ? state.boot.vidu_s3.sections : VIDU_EDIT_SECTIONS;
    const map = Object.fromEntries(names.map((n) => [n, ""]));
    const raw = String(text || "");
    if (!raw.trim()) return map;
    const escaped = names.map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const headerRe = new RegExp(`^[ \\t]*(?:#+[ \\t]*)?(${escaped})[ \\t]*:?[ \\t]*(.*)$`, "gim");
    const matches = [];
    let m;
    while ((m = headerRe.exec(raw)) !== null) {
      const canonical = names.find((n) => n.toLowerCase() === m[1].toLowerCase()) || m[1];
      matches.push({name: canonical, inline: (m[2] || "").trim(), start: m.index, end: headerRe.lastIndex});
    }
    if (!matches.length) {
      map[names[0]] = raw.trim();
      return map;
    }
    for (let i = 0; i < matches.length; i++) {
      const cur = matches[i];
      const nextStart = i + 1 < matches.length ? matches[i + 1].start : raw.length;
      const body = raw.slice(cur.end, nextStart).trim();
      map[cur.name] = [cur.inline, body].filter(Boolean).join("\n").trim();
    }
    return map;
  };
  const serializeViduEditingSections = (map) => {
    const names = state.boot?.vidu_s3?.sections?.length ? state.boot.vidu_s3.sections : VIDU_EDIT_SECTIONS;
    return names
      .map((name) => {
        const val = String(map[name] || "").trim();
        return val ? `# ${name}\n${val}` : "";
      })
      .filter(Boolean)
      .join("\n\n");
  };

  const renderViduEngineSummaryAndPipeline = () => {
    const variantInfo = (state.boot?.vidu_s3?.variants || []).find((v) => v.id === state.viduVariant);
    const backend = variantInfo?.gemm_backend ? variantInfo.gemm_backend.toUpperCase() : (state.viduVariant === "pro" ? "W4A8" : "INT8");
    const resShort = state.viduResolution === "384" ? "384→768" : state.viduResolution === "512" ? "512→1080p" : state.viduResolution === "768" ? "768→1536" : state.viduResolution;
    if ($("vidu-engine-summary")) {
      $("vidu-engine-summary").textContent = `${state.viduVariant === "pro" ? "Pro" : "Mini"} ${backend} · ${resShort} · Seed ${state.viduSeed}${state.viduDraft ? " · Draft 1×" : " · 2× HD"}`;
    }
    const strip = $("vidu-pipeline-strip");
    if (!strip) return;
    const bbGb = variantInfo?.approx_backbone_gb ?? (state.viduVariant === "pro" ? 76.1 : 16.8);
    const rfGb = variantInfo?.approx_refiner_gb ?? 7.9;
    const isCpu = !gpu();
    const stages = [
      {step: "Stage 1", title: "T5Gemma-9B", meta: isCpu ? "CPU Prep (Deferred)" : "18.0 GB → release VRAM", cls: isCpu ? "skipped" : "active"},
      {step: "Stage 2", title: "Wan2.2 Video VAE", meta: isCpu ? "CPU Prep (Deferred)" : "1.4 GB → release VRAM", cls: isCpu ? "skipped" : "active"},
      {step: "Stage 3", title: `Backbone (${state.viduVariant === "pro" ? "Pro MoE" : "Mini"})`, meta: isCpu ? "Renders in Studio GPU" : `${Number(bbGb).toFixed(1)} GB (${backend}) · continuous`, cls: isCpu ? "skipped" : "active"},
      {step: "Stage 4", title: state.viduDraft ? "LightVAE 1× + Cache" : "Refiner 2× HD + Mux", meta: isCpu ? "Renders in Studio GPU" : (state.viduDraft ? "Skips 2× Refiner · writes .pt" : `${Number(rfGb).toFixed(1)} GB · auto-clears cache`), cls: isCpu ? "skipped" : (state.viduDraft ? "draft" : "active")},
    ];
    strip.replaceChildren(...stages.map((st) => h("div", {className: `vidu-pipe-stage ${st.cls}`},
      h("div", {className: "vidu-pipe-head mono"},
        h("span", {}, st.step),
        h("span", {}, st.cls === "draft" ? "1× DRAFT" : st.cls === "skipped" ? "DEFERRED" : "ACTIVE")),
      h("strong", {}, st.title),
      h("span", {className: "muted"}, st.meta))));
  };

  const renderViduSpliceOverview = () => {
    const box = $("vidu-splice-overview");
    if (!box) return;
    const dur = Number(state.source?.duration || 0);
    if (!dur || state.mode !== "Vidu S3") {
      box.hidden = true;
      return;
    }
    const startPct = Math.max(0, Math.min(100, (state.start / dur) * 100));
    const endPct = Math.max(startPct + 1, Math.min(100, (state.end / dur) * 100));
    const widthPct = Math.max(1, endPct - startPct);
    const tailPct = Math.max(0, 100 - endPct);
    const span = viduSpan();
    box.hidden = false;
    box.replaceChildren(
      h("div", {className: "row between small muted mono"},
        h("span", {}, `0.0s`),
        h("span", {}, state.keepRest
          ? `Edit span ${state.start.toFixed(1)}–${state.end.toFixed(1)}s (${span.toFixed(1)}s) · Untouched video spliced back`
          : `Continuous Vidu S3 span ${state.start.toFixed(1)}–${state.end.toFixed(1)}s (${span.toFixed(1)}s)`),
        h("span", {}, `${dur.toFixed(1)}s`)),
      h("div", {className: "vidu-splice-track"},
        startPct > 0.5 ? h("div", {className: "vidu-splice-untouched", style: `width:${startPct.toFixed(1)}%`}) : null,
        h("div", {className: "vidu-splice-active mono", style: `width:${widthPct.toFixed(1)}%`}, `VIDU S3 · ${span.toFixed(1)}s`),
        tailPct > 0.5 ? h("div", {className: "vidu-splice-untouched", style: `width:${tailPct.toFixed(1)}%`}) : null));
  };

  const renderViduStructuredPrompt = () => {
    const box = $("vidu-structured-fields");
    const rawWrap = $("prompt-raw-wrap");
    const tagChip = $("vidu-tag-check");
    const pvSeg = $("vidu-prompt-view-seg");
    const isVidu = state.mode === "Vidu S3";
    if (pvSeg) pvSeg.hidden = !isVidu;
    if (tagChip) tagChip.hidden = !isVidu;
    if (!isVidu) {
      if (box) box.hidden = true;
      if (rawWrap) rawWrap.hidden = false;
      return;
    }
    for (const btn of document.querySelectorAll("#vidu-prompt-view-seg [data-vidu-pv]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.viduPv === state.viduPromptView));
    }
    const activeSeg = state.viduSegments[state.viduSegIndex];
    const refCount = (activeSeg?.references || []).filter(Boolean).length;
    const promptVal = $("prompt").value || "";
    if (tagChip) {
      const tags = [...promptVal.matchAll(/<Image(\d+)>/gi)].map((m) => Number(m[1]));
      const bad = [...new Set(tags.filter((n) => n < 1 || n > refCount))].sort((a, b) => a - b);
      if (bad.length) {
        tagChip.className = "chip warn mono";
        tagChip.textContent = `Out-of-range ${bad.map((n) => `<Image${n}>`).join(", ")}`;
      } else {
        tagChip.className = refCount ? "chip good mono" : "chip mono";
        tagChip.textContent = refCount ? `${refCount} ref tag${refCount === 1 ? "" : "s"} valid` : "TV2V · 0 refs";
      }
    }
    const structured = state.viduPromptView === "structured";
    if (rawWrap) rawWrap.hidden = structured;
    if (!box) return;
    box.hidden = !structured;
    if (!structured) return;

    const parsed = parseViduEditingSections(promptVal);
    const defs = [
      {name: "Multimodal Input Description", rows: 2, primary: true, placeholder: refCount ? "<Video1>: source clip. <Image1>: outfit/prop/backdrop reference." : "<Video1>: source clip (text-only TV2V, no reference images)."},
      {name: "Visual Style", rows: 1, primary: false, placeholder: "Lighting, color grade, lens & texture aesthetic…"},
      {name: "Static Description", rows: 2, primary: false, placeholder: "Target subject appearance, garments, props, and environment…"},
      {name: "Retention Analysis", rows: 2, primary: false, placeholder: "Exact choreography, camera motion, identity, and elements to preserve…"},
      {name: "Shot Overview", rows: 1, primary: false, placeholder: "Framing, camera trajectory, and key edit intent…"},
      {name: "Frame Overlays", rows: 1, primary: false, placeholder: "Preserve or keep clean frame without overlays."},
    ];
    box.replaceChildren(...defs.map((d) => h("div", {className: `vidu-sf-card${d.primary ? " primary-sec" : ""}`},
      h("span", {className: "vidu-sf-label"}, d.name),
      h("textarea", {
        className: "vidu-sf-input",
        rows: d.rows,
        value: parsed[d.name] || "",
        placeholder: d.placeholder,
        "aria-label": `Vidu S3 ${d.name}`,
        oninput: (e) => {
          parsed[d.name] = e.target.value;
          $("prompt").value = serializeViduEditingSections(parsed);
          syncActiveViduSegment();
          renderPromptMeta();
          queueCheck();
          saveDraft();
        },
      }))));
  };

  const renderViduSegments = () => {
    const panel = $("vidu-segments-panel");
    const bar = $("vidu-seg-bar");
    const isVidu = state.mode === "Vidu S3";
    if (panel) panel.hidden = !isVidu;
    if (bar) bar.hidden = !isVidu;
    if (!isVidu) return;
    ensureViduSegments();
    const span = viduSpan();
    if ($("vidu-span-pill")) $("vidu-span-pill").textContent = `0.0–${span.toFixed(1)} s`;

    const variantInfo = (state.boot?.vidu_s3?.variants || []).find((v) => v.id === state.viduVariant);
    const gpuBadge = $("vidu-gpu-badge");
    if (gpuBadge && variantInfo) {
      gpuBadge.className = variantInfo.recommended ? "chip good" : "chip warn";
      gpuBadge.textContent = state.viduVariant === "pro"
        ? (variantInfo.recommended ? "Pro MoE · GPU Ready" : "Pro MoE · H200/B200/B300 recommended")
        : "Mini · Default Single-GPU";
      gpuBadge.title = variantInfo.note || "";
    }
    renderViduEngineSummaryAndPipeline();
    renderViduSpliceOverview();

    const strip = $("vidu-segment-strip");
    if (strip) {
      strip.replaceChildren(...state.viduSegments.map((seg, idx) => {
        const active = idx === state.viduSegIndex;
        const refCount = (seg.references || []).filter(Boolean).length;
        const modeText = refCount ? `IV2V · ${refCount} ref${refCount === 1 ? "" : "s"}` : "TV2V · Text-only";
        const secCount = presentSections(seg.prompt || "").length;
        const segDur = Math.max(0.5, Number(seg.end || 0) - Number(seg.start || 0));
        const title = (seg.request || "").trim() || (seg.prompt || "").split(/\r?\n/)[0]?.replace(/^#+\s*/, "") || `Edit segment ${idx + 1}`;
        return h("button", {
          type: "button",
          role: "listitem",
          className: `vidu-seg-card${active ? " active" : ""}`,
          style: `flex: ${segDur} 1 180px`,
          onclick: () => selectViduSegment(idx, {seek: true}),
        },
          h("div", {className: "vidu-seg-card-top"},
            h("span", {className: "mono small strong"}, `${Number(seg.start || 0).toFixed(1)}–${Number(seg.end || 0).toFixed(1)} s`),
            h("span", {className: refCount ? "chip good" : "chip"}, modeText)),
          h("div", {className: "vidu-seg-card-title"}, title),
          h("div", {className: "vidu-seg-card-meta"},
            h("span", {}, state.viduDraftVideo ? `Patchable · ${secCount}/6` : `${secCount}/6 sections`),
            h("span", {className: "mono"}, `Seg ${idx + 1}`)));
      }));
    }

    const activeSeg = state.viduSegments[state.viduSegIndex];
    if (activeSeg) {
      const refCount = (activeSeg.references || []).filter(Boolean).length;
      if ($("vidu-seg-badge")) $("vidu-seg-badge").textContent = `Seg ${state.viduSegIndex + 1} / ${state.viduSegments.length}`;
      if ($("vidu-seg-mode-pill")) {
        $("vidu-seg-mode-pill").className = refCount ? "chip good" : "chip";
        $("vidu-seg-mode-pill").textContent = refCount ? `IV2V · ${refCount} ref${refCount === 1 ? "" : "s"}` : "TV2V · Text-only";
      }
      if ($("vidu-seg-start")) $("vidu-seg-start").value = String(Number(activeSeg.start || 0).toFixed(1));
      if ($("vidu-seg-end")) $("vidu-seg-end").value = String(Number(activeSeg.end || span).toFixed(1));
      if ($("vidu-seg-rm")) $("vidu-seg-rm").disabled = state.viduSegments.length <= 1;
      if ($("vidu-test-seg")) {
        $("vidu-test-seg").hidden = !gpu();
        $("vidu-test-seg").disabled = running() || !(activeSeg.prompt || "").trim();
      }
      if ($("vidu-regen-seg")) {
        const canPatch = Boolean(state.viduDraftVideo && state.viduSegments.length > 1 && gpu());
        $("vidu-regen-seg").hidden = !canPatch;
        $("vidu-regen-seg").disabled = running() || !(activeSeg.prompt || "").trim();
      }
      const hasSegPrompt = Boolean((activeSeg.prompt || "").trim());
      if ($("vidu-refine-prompt")) $("vidu-refine-prompt").hidden = !hasSegPrompt;
      if ($("vidu-refine-row")) $("vidu-refine-row").hidden = !hasSegPrompt;
    }
    renderViduStructuredPrompt();
  };

  const applyModeVisibility = () => {
    const vidu = state.mode === "Vidu S3";
    if ($("editor")) $("editor").dataset.remakeMode = vidu ? "vidu" : "viggle";
    const viduSummary = $("vidu-bar-summary");
    if (viduSummary) viduSummary.hidden = !vidu;
    const viduDrawer = $("vidu-engine-drawer");
    if (viduDrawer) viduDrawer.hidden = !(vidu && state.viduEngineDrawerOpen);
    const viduZero = $("vidu-zero-repaint-chip");
    if (viduZero) viduZero.hidden = !vidu;
    const viduPanel = $("vidu-segments-panel");
    if (viduPanel) viduPanel.hidden = !vidu;
    const viduBar = $("vidu-seg-bar");
    if (viduBar) viduBar.hidden = !vidu;
    if (!vidu) {
      if ($("vidu-refine-prompt")) $("vidu-refine-prompt").hidden = true;
      if ($("vidu-refine-row")) $("vidu-refine-row").hidden = true;
      renderViduStructuredPrompt();
    }
    const edgeWrap = $("short-edge-wrap");
    if (edgeWrap) edgeWrap.hidden = vidu;
    const pinnedWrap = $("pinned-wrap");
    if (pinnedWrap) pinnedWrap.hidden = vidu;
    const editModelRow = $("edit-model-row");
    if (editModelRow) editModelRow.hidden = vidu;
    const viduNote = $("vidu-refs-note");
    if (viduNote) viduNote.hidden = !vidu;
    const extractBtn = $("extract");
    if (extractBtn) extractBtn.hidden = vidu;
    const extractHint = $("extract-hint");
    if (extractHint) extractHint.hidden = vidu;
    const maxWinLabel = $("max-window")?.closest("label");
    if (maxWinLabel) maxWinLabel.hidden = vidu;
    const winOpts = $("window-options");
    if (winOpts && vidu) winOpts.hidden = true;
    const h3Inherit = document.querySelector(".h3-inheritance");
    if (h3Inherit) h3Inherit.hidden = vidu;
    if (vidu) renderViduSegments();
  };

  // What the primary button will render, in seconds of video.
  const primaryDetail = (waiting) => {
    if (running() || !state.source || !gpu()) return "";
    if (state.mode === "Vidu S3") {
      const span = Math.max(0, state.end - state.start);
      const count = Math.max(1, state.viduSegments.length);
      return `${span.toFixed(1)} s · ${count > 1 ? `${count} segs · ` : ""}Vidu S3 ${state.viduVariant} (${state.viduResolution}${state.viduDraft ? " · 1× draft" : " → 2× HD"})`;
    }
    const seconds = (frames) => `${(frames / fps()).toFixed(1)} s`;
    const reuse = reuseBreakdown();
    if (state.project) {
      if (!waiting) return "";
      const frames = queue().reduce((sum, window) => sum + window.own[1] - window.own[0], 0);
      return `${seconds(frames)} of video`;
    }
    if (reuse?.reusesAny) {
      return `${seconds(reuse.remadeFrames)} remade → ${reuse.duration.toFixed(1)} s full video`;
    }
    if (!state.renderFrames) return "";
    if (state.long) return `${seconds(state.renderFrames)} · a run splits it into windows`;
    return `${seconds(state.renderFrames)} · one render`;
  };

  // The readiness steps take you to what's missing.
  const setMobileTab = (tab) => {
    state.mobileTab = tab;
    const inspector = $("inspector");
    if (inspector) inspector.dataset.mobileTab = tab;
    for (const btn of document.querySelectorAll(".mobile-tab")) {
      btn.setAttribute("aria-selected", String(btn.dataset.tab === tab));
    }
  };
  const jumpTo = (key) => {
    const go = (node, focus = node) => {
      if (!node) return;
      node.scrollIntoView({block: "center", behavior: "smooth"});
      focus?.focus({preventScroll: true});
    };
    if (key === "source") go($("stage"), null);
    else if (key === "frames") {
      setMobileTab("frames");
      const unedited = state.slots.findIndex((slot) => slot?.untouched);
      if (!state.slots.some(Boolean)) go($("extract"));
      else if (unedited >= 0) go(document.querySelector(`[aria-label="Quick edit for picture ${unedited + 1}"]`) ?? $("pictures"));
      else go($("pictures"), null);
    } else {
      setMobileTab("prompt");
      if (!$("request").value.trim() && !$("prompt").value.trim()) go($("request"));
      else go($("prompt"));
    }
  };

  const renderNextRun = () => {
    const details = state.check?.next_run;
    if (!details) return;
    $("next-output").replaceChildren(...[`Remake ${state.mode}`, details.profile, details.output, details.sampling]
      .map((part) => h("span", {className: "chip"}, part)));
    $("next-context").textContent = details.context.slice(1).join(" · ");
    $("next-notes").replaceChildren(...details.notes.map((note) => h("p", {className: "small muted"}, note)));
  };

  const resultSource = () => (
    state.mode === "Vidu S3"
      ? (state.output ?? state.project?.output ?? null)
      : (state.project?.output ?? (state.project ? openWindow().take : state.output))
  );

  const seekVideos = () => {
    if (state.view === "full") return;
    const source = $("source-video");
    const time = videoStart() + state.frame / fps();
    const seek = (video, value) => {
      if (Math.abs(video.currentTime - value) < 0.02) return;
      if (video.readyState >= 1) video.currentTime = value;
      else video.addEventListener("loadedmetadata", () => { video.currentTime = value; }, {once: true});
    };
    if (!state.playing) seek(source, time);
    const result = $("result-video");
    if (!result.hidden && !state.playing) {
      const whole = state.mode === "Vidu S3" || Boolean(state.project?.output) || !state.project;
      const resultTime = whole && state.outputSpliced
        ? videoStart() + state.frame / fps()
        : (whole ? state.frame : state.frame - openWindow().render[0]) / fps();
      seek(result, resultTime);
    }
    const fallback = $("fallback");
    if (!fallback.hidden) {
      fallback.src = `${API}/frame?path=${encodeURIComponent(state.source.path)}&base=${videoStart()}&frame=${state.frame}`;
    }
  };

  const renderMute = () => {
    const muteBtn = $("mute");
    if (!muteBtn) return;
    muteBtn.replaceChildren(svg(state.muted ? MUTE_SVG : VOLUME_SVG));
    muteBtn.setAttribute("aria-label", state.muted ? "Unmute" : "Mute");
    muteBtn.setAttribute("aria-pressed", String(state.muted));
    for (const video of [$("source-video"), $("result-video")]) {
      video.muted = state.muted || video !== activeVideo();
    }
  };

  const renderViewer = () => {
    const take = resultSource();
    const canFull = Boolean(state.outputSpliced && take);
    if (state.view === "full" && !canFull) state.view = "result";
    const view = state.view;
    const align = view === "align";
    const tabs = [["source", "Source"], ["result", "Result"], ["compare", "Compare"]];
    if (canFull) tabs.push(["full", "Full result"]);
    if (state.alignSlot !== null) tabs.push(["align", "Alignment"]);
    $("tabs").replaceChildren(...pressed(tabs, view, (value) => { state.view = value; renderViewer(); }));
    // Keys 1–3 switch the first three views.
    [...$("tabs").children].slice(0, 3).forEach((tab, index) => { tab.title = `${tabs[index][1]} (${index + 1})`; });
    const wantsResult = view === "result" || view === "compare" || view === "full";
    const result = $("result-video");
    const url = take ? fileUrl(take) : "";
    if (wantsResult && take && result.dataset.url !== url) {
      result.src = url;
      result.dataset.url = url;
    }
    result.hidden = !(wantsResult && take);
    result.controls = view === "full";
    $("source-video").hidden = view === "result" || view === "full" || align || $("source-video").dataset.failed === "true";
    $("fallback").hidden = view === "result" || view === "full" || align || $("source-video").dataset.failed !== "true";
    $("stage-empty").hidden = !(wantsResult && !take);
    $("empty-line").textContent = state.project
      ? `Window ${state.index + 1} has no render. The source is still in the Source view.`
      : "Your result appears here, beside the source.";
    $("wipe-parts").hidden = !(view === "compare" && take);
    result.style.clipPath = view === "compare" ? `inset(0 0 0 ${state.wipe}%)` : "";
    $("wipe-line").style.left = `${state.wipe}%`;

    const slot = align ? state.slots[state.alignSlot] : null;
    const check = slot?.align;
    const isBlend = align && state.alignView === "Blend" && Boolean(slot);
    $("align-image").hidden = !align || isBlend || !check;
    if (check && !isBlend) $("align-image").src = fileUrl(check.preview);
    const liveSrc = $("align-live-source");
    const liveEdit = $("align-live-edited");
    liveSrc.hidden = !isBlend;
    liveEdit.hidden = !isBlend;
    if (isBlend && state.source) {
      const frameUrl = `${API}/frame?path=${encodeURIComponent(state.source.path)}&base=${base()}&frame=${slot.pin ?? 0}`;
      if (liveSrc.dataset.url !== frameUrl) { liveSrc.src = frameUrl; liveSrc.dataset.url = frameUrl; }
      const editUrl = fileUrl(slot.path);
      if (liveEdit.dataset.url !== editUrl) { liveEdit.src = editUrl; liveEdit.dataset.url = editUrl; }
      liveEdit.style.opacity = state.alignBlink ? "0" : String(state.alignOpacity / 100);
    }
    $("align-opacity-wrap").hidden = !isBlend;
    $("align-blink").hidden = !isBlend;
    if (isBlend) {
      $("align-opacity").value = String(state.alignOpacity);
      const valNode = $("align-opacity-val");
      if (valNode) valNode.textContent = `${state.alignOpacity}%`;
      $("align-blink").setAttribute("aria-pressed", String(state.alignBlink));
      $("align-blink").textContent = state.alignBlink ? "Showing: Source" : "A / B";
    }
    $("align-bar").hidden = !align;
    $("transport").hidden = align || view === "full";
    if (align) {
      $("align-views").replaceChildren(...pressed([["Overlay", "Overlay"], ["Difference", "Difference"], ["Blend", "Blend"]], state.alignView, (value) => {
        state.alignView = value;
        state.alignBlink = false;
        renderViewer();
        if (value !== "Blend") measure(state.alignSlot, value);
      }));
      const alignNote = $("align-note");
      alignNote.textContent = check?.note ?? "Measuring…";
      alignNote.className = `small align-note${check?.state === "shifted" ? " shifted" : check?.state === "lined_up" ? " lined-up" : ""}`;
      $("align-apply").hidden = check?.state !== "shifted";
    }
    renderCropGuide();
    renderMute();
    seekVideos();
  };

  const renderPlayhead = () => {
    const last = Math.max(1, total() - 1);
    const percent = `${state.frame / last * 100}%`;
    $("playhead").style.left = percent;
    $("scrub").max = last;
    $("scrub").value = state.frame;
    $("viewer-line").textContent = `${clock(state.frame)} · frame ${playheadPin()} of ${state.project ? `window ${state.index + 1}` : "selection"}`;
    $("timecode").textContent = `Source ${clock(state.frame + videoStart() * fps())}`;
    for (const mark of $("marks").children) mark.classList.toggle("on", Number(mark.dataset.frame) === state.frame);
  };

  const pinMarks = () => {
    const open = openWindow();
    const marks = [];
    state.slots.forEach((slot, index) => {
      if (slot && slot.pin !== null && slot.pin !== undefined) {
        marks.push({slot: index + 1, slotIndex: index, at: open.render[0] + slot.pin, untouched: slot.untouched, window: state.index});
      }
    });
    windows().forEach((window, index) => {
      if (index === state.index) return;
      (window.pins ?? []).forEach((pin, slot) => {
        if (pin !== null) marks.push({slot: slot + 1, slotIndex: slot, at: window.render[0] + pin, window: index});
      });
    });
    return marks;
  };

  const showSelection = () => {
    const duration = state.source?.duration || 1;
    $("band").style.left = `${state.start / duration * 100}%`;
    $("band").style.width = `${Math.min(100, (state.end - state.start) / duration * 100)}%`;
    $("start-time").value = state.start;
    $("end-time").value = state.end;
  };

  const renderTimeline = () => {
    const last = Math.max(1, total() - 1);
    const frames = total();
    const start = videoStart();
    if (state.source) {
      const seconds = frames / fps();
      $("strip").style.backgroundImage = `url("${API}/strip?path=${encodeURIComponent(state.source.path)}&start=${start}&seconds=${seconds}")`;
      $("source-length").textContent = `${(state.source.duration || 1).toFixed(1)} s source`;
    }
    showSelection();
    $("short-edge").value = state.shortEdge;
    $("max-window").value = state.maxWindow;
    $("smart").checked = state.smart;
    $("auto-prompts").checked = state.auto;
    $("keep-rest").checked = state.keepRest;
    $("overview").classList.toggle("reusing", state.keepRest);
    $("select-full").disabled = !state.source || (state.start <= 0.001 && state.end >= (state.source.duration || 0) - 0.05);
    $("window-options").hidden = !state.long;
    const line = state.project ? state.project.summary : state.text;
    $("summary").replaceChildren(...bold(`${line}${state.project ? " · hatched frames are held from the window before" : ""}`));
    const reuse = reuseBreakdown();
    const reuseLine = $("reuse-summary");
    if (reuse) {
      const parts = [];
      if (reuse.hasBefore) parts.push(`keep 0.00–${reuse.remadeStart.toFixed(2)} s`);
      parts.push(`remake ${reuse.remadeStart.toFixed(2)}–${reuse.remadeEnd.toFixed(2)} s (${reuse.remadeFrames} frames)`);
      if (reuse.hasAfter) parts.push(`keep ${reuse.remadeEnd.toFixed(2)}–${reuse.duration.toFixed(2)} s`);
      reuseLine.textContent = reuse.reusesAny
        ? `Output splices into the full source: ${parts.join(" · ")}.`
        : "Selected window already covers the full source video.";
      reuseLine.hidden = false;
    } else {
      reuseLine.hidden = true;
      reuseLine.textContent = "";
    }

    renderRuler(frames, last, start);
    $("legend").hidden = !state.project;
    $("joins").hidden = !state.project;
    $("joins").replaceChildren(...(state.project ? windows().slice(1) : []).map((window, offset) => {
      const continues = window.kind === "continues";
      const node = h("button", {
        type: "button",
        className: continues ? "join warn" : "join",
        title: (continues
          ? `Window ${offset + 2} continues the shot: its first ${window.hold} frames are held from window ${offset + 1}, so they meet in a plain cut.`
          : `Window ${offset + 2} starts on the source's cut at ${clock(window.own[0])}.`) + " Click to preview this join.",
        onclick: () => {
          const previewStart = Math.max(0, window.own[0] - Math.round(1.5 * fps()));
          setFrame(previewStart, {follow: false});
          if (state.project?.output && state.view === "source") {
            state.view = "result";
            renderViewer();
          }
          setPlaying(true);
        },
      }, continues ? `Shot continues · ${window.hold} held` : "On a cut");
      node.style.left = `${window.own[0] / last * 100}%`;
      return node;
    }));
    $("cuts").replaceChildren(...windows().slice(1).filter((window) => window.kind === "new shot")
      .map((window) => h("div", {className: "cut", title: `Scene cut at frame ${window.own[0]} (${clock(window.own[0])})`,
                                 style: `left:${window.own[0] / last * 100}%`})));
    const activeWin = activeRenderingWindow();
    shownRendering = activeWin;
    $("wins").replaceChildren(...windows().map((window, index) => {
      const span = window.own[1] - window.own[0];
      const label = state.project ? String(index + 1) : state.long ? "Not split yet" : "One render";
      const isRendering = index === activeWin;
      const holdTitle = window.hold
        ? `First ${window.hold} frames held from window ${index} (${clock(window.render[0])}–${clock(window.own[0])}) for a seamless join.`
        : "";
      const takesCount = state.project ? (window.takes?.length || 0) : 0;
      const node = h("button", {type: "button", className: `win ${window.state}${isRendering ? " rendering" : ""}`,
                                "aria-pressed": String(index === state.index),
                                title: holdTitle || `${state.project ? `Window ${index + 1} (${clock(window.own[0])}–${clock(window.own[1])})` : "Selection"}`,
                                "aria-label": `${state.project ? `Window ${index + 1}, ${window.kind}, ` : ""}${window.state_name}`,
                                onclick: () => setFrame(window.own[0])},
        window.hold ? h("span", {className: "hold", style: `width:${window.hold / span * 100}%`}) : null,
        h("span", {className: "top"},
          h("span", {className: "top-left"}, h("strong", {}, label), state.project ? h("span", {className: "kind"}, window.kind) : null),
          takesCount > 1 ? h("span", {className: "takes-tag"}, `${takesCount} takes`) : null),
        h("span", {className: "state"}, isRendering ? "Rendering…" : window.state_name),
        isRendering ? h("span", {className: "bar"}, h("i")) : null);
      node.style.left = `calc(${window.own[0] / frames * 100}% + 2px)`;
      node.style.width = `calc(${span / frames * 100}% - 4px)`;
      return node;
    }));
    $("marks").replaceChildren(...pinMarks().map((mark) => {
      const isCurrentWindow = mark.window === state.index;
      const node = button(String(mark.slot), () => setFrame(mark.at), `pinmark${mark.untouched ? " unedited" : ""}`,
        {title: `Picture ${mark.slot} at frame ${mark.at} (${clock(mark.at)})${isCurrentWindow ? " · drag to move pin" : ""}`,
         "aria-label": `Picture ${mark.slot}`});
      node.style.left = `${Math.min(100, mark.at / last * 100)}%`;
      node.dataset.frame = mark.at;
      if (isCurrentWindow) {
        node.addEventListener("pointerdown", (event) => {
          if (event.button !== 0) return;
          event.stopPropagation();
          const track = $("marks");
          const rect = track.getBoundingClientRect();
          const open = openWindow();
          const windowSpan = open.render[1] - open.render[0];
          const startX = event.clientX;
          const grab = startX - rect.left - mark.at / last * rect.width;
          let moved = false;
          const onMove = (moveEvent) => {
            // A shaky click is still a click, and seeks.
            if (!moved && Math.abs(moveEvent.clientX - startX) < DRAG_PX) return;
            moved = true;
            const ratio = Math.max(0, Math.min(1, (moveEvent.clientX - grab - rect.left) / Math.max(1, rect.width)));
            const globalFrame = Math.round(ratio * last);
            const newPin = Math.max(0, Math.min(windowSpan - 1, globalFrame - open.render[0]));
            const slot = state.slots[mark.slotIndex];
            if (slot && slot.pin !== newPin) {
              slot.pin = newPin;
              slot.align = null;
              const newAt = open.render[0] + newPin;
              node.style.left = `${Math.min(100, newAt / last * 100)}%`;
              node.dataset.frame = newAt;
              setFrame(newAt, {follow: false});
            }
          };
          const onUp = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            if (moved) {
              afterPictures();
              measure(mark.slotIndex);
            }
          };
          window.addEventListener("pointermove", onMove);
          window.addEventListener("pointerup", onUp);
        });
      }
      return node;
    }));
    $("final").hidden = !(state.long || (state.project && allTaken()));
    $("split").hidden = Boolean(state.project);
    $("combine").hidden = !state.project;
    $("combine").disabled = !allTaken() || Boolean(state.project?.output) || running();
    $("final-line").textContent = !state.project ? "Longer than one window. A run splits it, or split now to edit each window first."
      : state.project.output ? (state.project.output_spliced ? "Spliced into the full source with its soundtrack and saved to Media." : "Joined with the source's soundtrack and saved to Media.")
      : allTaken() ? "Every window has a take. A run joins them itself, or combine now."
      : `Joins when every window has a take: ${state.project.windows.filter((window) => window.take).length} of ${windows().length} so far.`;
    renderRunBar();
    renderPlayhead();
  };

  // Seconds of the source above the strip, about a dozen ticks whatever the length.
  const renderRuler = (frames, last, start) => {
    const seconds = frames / fps();
    const step = [0.5, 1, 2, 5, 10, 15, 30, 60, 120].find((value) => seconds / value <= 12) ?? 300;
    const ticks = [];
    for (let at = Math.ceil(start / step) * step; at <= start + seconds + 1e-6; at += step) {
      const node = h("span", {}, `${at.toFixed(step < 1 ? 1 : 0)}s`);
      const ratio = Math.min(1, (at - start) * fps() / last);
      node.style.left = `${ratio * 100}%`;
      if (ratio < 0.02) node.classList.add("first");
      else if (ratio > 0.98) node.classList.add("last");
      ticks.push(node);
    }
    $("ruler").replaceChildren(...ticks);
  };

  // While a project renders: one segment per window, sized by its length.
  const renderRunBar = () => {
    const bar = $("run-bar");
    bar.hidden = !(running() && state.project);
    if (bar.hidden) return;
    const active = activeRenderingWindow();
    bar.replaceChildren(...windows().map((window, index) => {
      const kind = index === active ? "rendering" : QUEUED.includes(window.state) ? "queued" : "done";
      const node = h("span", {className: kind, title: `Window ${index + 1} · ${index === active ? "Rendering" : window.state_name}`},
        kind === "rendering" ? h("i") : null);
      node.style.flexGrow = String(window.own[1] - window.own[0]);
      return node;
    }));
  };

  const {
    sectionSpans,
    presentSections,
    renderPictures,
    renderPromptMeta,
    focusPrompt,
    addSection,
    renderOutline,
  } = createPicturesAndPromptUI({
    state, $, h, button, toast, safely, post, gpu,
    openWindow: (...a) => openWindow(...a),
    windows: (...a) => windows(...a),
    clock: (...a) => clock(...a),
    playheadPin: (...a) => playheadPin(...a),
    emptySlot: (...a) => emptySlot(...a),
    selection: (...a) => selection(...a),
    uploadPictureFile: (...a) => uploadPictureFile(...a),
    afterPictures: (...a) => afterPictures(...a),
    measure: (...a) => measure(...a),
    quickEdit: (...a) => quickEdit(...a),
    setFrame: (...a) => setFrame(...a),
    renderViewer: (...a) => renderViewer(...a),
    replacePicture: (...a) => replacePicture(...a),
    sendToImage: (...a) => sendToImage(...a),
    useLatestFromLibrary: (...a) => useLatestFromLibrary(...a),
    openLibrary: (...a) => openLibrary(...a),
    addPicture: (...a) => addPicture(...a),
    changed: (...a) => changed(...a),
    autosave: (...a) => autosave(...a),
    queueCheck: (...a) => queueCheck(...a),
  });
  const renderInspector = () => {
    const open = openWindow();
    const count = windows().length;
    for (const [id, step] of [["prev-window", -1], ["next-window", 1]]) {
      $(id).hidden = !state.project;
      $(id).disabled = state.index + step < 0 || state.index + step >= count;
    }
    $("scope-title").textContent = state.project ? `Window ${state.index + 1}` : "Selection";
    $("scope-time").textContent = `${clock(open.own[0])}–${clock(open.own[1])}${state.project ? ` · ${open.kind} · ${open.state_name}` : ""}`;
    $("regenerate").hidden = !gpu() || !state.project;
    $("regenerate").disabled = running() || !state.check?.ready;
    const takesRow = $("window-takes");
    const takes = state.project ? (open.takes || []) : [];
    if (takes.length > 1) {
      takesRow.hidden = false;
      takesRow.replaceChildren(
        h("span", {className: "small muted"}, "Takes"),
        ...takes.map((takePath, idx) => h("button", {
          type: "button",
          className: "btn compact",
          "aria-pressed": String(takePath === open.take),
          disabled: running(),
          title: takePath === open.take ? "Active take for this window" : `Switch window ${state.index + 1} to Take ${idx + 1}`,
          onclick: () => selectTake(takePath),
        }, `Take ${idx + 1}`)),
      );
    } else {
      takesRow.hidden = true;
      takesRow.replaceChildren();
    }
    let notice = "";
    let showChain = false;
    if (open.state === "outdated") {
      notice = open.kind === "continues"
        ? `Window ${state.index} changed. This take still joins, but regenerate it to remove the jump at that join.`
        : `Window ${state.index} changed. This take still joins, and you decide whether to regenerate it.`;
      showChain = gpu() && open.kind === "continues";
    } else if (open.state === "failed") {
      notice = "This window failed. Regenerate it to try again.";
    }
    $("notice-wrap").hidden = !notice;
    $("notice").textContent = notice;
    $("regenerate-chain").hidden = !showChain;
    $("regenerate-chain").disabled = running() || !state.check?.ready;
    renderPictures();
    renderPromptMeta();
  };

  const renderAll = () => {
    if (!state.source) return;
    renderAction();
    renderTimeline();
    renderInspector();
    renderViewer();
    renderMenu();
    renderNextRun();
  };

  // Playback ---------------------------------------------------------------
  const activeVideo = () => (["result", "full"].includes(state.view) && !$("result-video").hidden ? $("result-video") : $("source-video"));
  const setPlaying = (playing) => {
    state.playing = playing;
    const videos = [$("source-video"), $("result-video")].filter((video) => !video.hidden && video.src);
    for (const video of videos) {
      video.muted = state.muted || video !== activeVideo();
      if (playing) video.play().catch(() => {});
      else video.pause();
    }
    $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
    $("play").replaceChildren(svg(playing ? PAUSE_SVG : PLAY_SVG));
    if (!playing) setFrame(state.frame);
  };
  const followPlayback = (event) => {
    if (!state.playing || state.view === "full" || event.target !== activeVideo()) return;
    const whole = event.target.id === "source-video" || Boolean(state.project?.output) || !state.project;
    const zero = event.target.id === "source-video" || (whole && state.outputSpliced) ? videoStart() : 0;
    const offset = whole ? 0 : openWindow().render[0];
    const frame = (event.target.currentTime - zero) * fps() + offset;
    if (frame >= total() - 1) { state.frame = total() - 1; setPlaying(false); return; }
    state.frame = Math.round(frame);
    if (state.view === "compare" && event.target.id === "source-video") {
      const result = $("result-video");
      if (!result.hidden && result.readyState >= 1) {
        const resultWhole = Boolean(state.project?.output) || !state.project;
        const expected = resultWhole && state.outputSpliced
          ? event.target.currentTime
          : (resultWhole ? frame : frame - openWindow().render[0]) / fps();
        if (Math.abs(result.currentTime - expected) > 0.05) {
          result.currentTime = Math.max(0, expected);
        }
      }
    }
    renderPlayhead();
  };

  // Pins and the playhead count from Start, so each stays on its source frame.
  const followStart = () => {
    const moved = Math.round((state.start - state.lastStart) * fps());
    for (const slot of state.slots) {
      if (slot && slot.pin !== null && slot.pin !== undefined) slot.pin = slot.pin >= moved ? slot.pin - moved : null;
    }
    state.frame = Math.max(0, state.frame - moved);
    state.lastStart = state.start;
  };

  const selectionLocked = () => {
    if (running()) toast("Wait for the render to finish before changing the selection.", true);
    return running();
  };
  // A new selection leaves the open project's windows, so a single key or click asks first.
  const leavesProject = () => Boolean(state.project)
    && !confirm("Change the selection? This leaves the open project, which stays saved in Projects.");
  const selectionRefused = (ask) => selectionLocked() || (ask && leavesProject());

  const applyStartChange = (newStart, {ask = false} = {}) => {
    if (selectionRefused(ask)) { showSelection(); return; }
    const start = Math.max(0, Math.round(Number(newStart) * 100) / 100 || 0);
    state.start = Math.min(start, Math.max(0, state.end - MIN_SELECTION_S));
    followStart();
    refreshSelection();
  };

  const applyEndChange = (newEnd, {ask = false} = {}) => {
    if (selectionRefused(ask)) { showSelection(); return; }
    const duration = state.source?.duration || 9999;
    state.end = Math.min(duration, Math.max(state.start + MIN_SELECTION_S, Math.round((Number(newEnd) || 0) * 100) / 100));
    refreshSelection();
  };

  // Wiring -----------------------------------------------------------------
  const bind = () => {
    $("choose-video").addEventListener("click", () => $("video-input").click());
    $("choose-video-library").addEventListener("click", openVideoLibrary);
    $("video-input").addEventListener("change", (event) => { upload(event.target.files[0]); event.target.value = ""; });
    $("picture-input").addEventListener("change", (event) => {
      const file = event.target.files[0];
      event.target.value = "";
      uploadPictureFile(file);
    });
    const drop = $("drop");
    drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (event) => {
      event.preventDefault();
      drop.classList.remove("over");
      upload(event.dataTransfer.files[0]);
    });

    document.addEventListener("paste", (event) => {
      if (!state.source) return;
      const active = document.activeElement;
      if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA")) return;
      const items = [...(event.clipboardData?.items || [])];
      const imageItem = items.find((item) => item.type.startsWith("image/"));
      if (imageItem) {
        event.preventDefault();
        uploadPictureFile(imageItem.getAsFile());
      }
    });

    document.addEventListener("click", (event) => {
      if (state.menu && event.target.isConnected && !event.target.closest(".project-menu")) {
        state.menu = false;
        renderMenu();
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && state.menu) {
        state.menu = false;
        renderMenu();
        return;
      }
      if (!state.source || $("editor").hidden || $("library").open) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (event.repeat && !event.key.startsWith("Arrow")) return;
      // Space belongs to a focused control; playback has the rest of the page.
      if (event.key === " " && event.target.closest("button, a, summary")) return;
      if (event.key === " ") {
        event.preventDefault();
        setPlaying(!state.playing);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        if (state.playing) setPlaying(false);
        setFrame(state.frame - (event.shiftKey ? 10 : 1));
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        if (state.playing) setPlaying(false);
        setFrame(state.frame + (event.shiftKey ? 10 : 1));
      } else if (event.key === "e" || event.key === "E") {
        if (!$("extract").disabled) {
          event.preventDefault();
          extractFrame();
        }
      } else if (event.key === "m" || event.key === "M") {
        event.preventDefault();
        state.muted = !state.muted;
        renderMute();
        savePrefs();
      } else if (event.key === "[") {
        event.preventDefault();
        applyStartChange(videoStart() + state.frame / fps(), {ask: true});
      } else if (event.key === "]") {
        event.preventDefault();
        applyEndChange(videoStart() + (state.frame + 1) / fps(), {ask: true});
      } else if (event.key === "1") {
        state.view = "source";
        renderViewer();
      } else if (event.key === "2") {
        state.view = "result";
        renderViewer();
      } else if (event.key === "3") {
        state.view = "compare";
        renderViewer();
      } else if (event.key === "4" && state.outputSpliced && resultSource()) {
        state.view = "full";
        renderViewer();
      } else if (event.key === "5" && state.alignSlot !== null) {
        state.view = "align";
        renderViewer();
      }
    });

    $("project-button").addEventListener("click", () => { state.menu = !state.menu; renderMenu(); });
    $("short-edge").addEventListener("change", safely(async (event) => {
      const nextEdge = Number(event.target.value);
      if (selectionLocked()) { $("short-edge").value = String(state.shortEdge); return; }
      if (state.project) {
        await autosave();
        state.project = await post(`/projects/${state.project.key}/resize`, {short_edge: nextEdge});
        state.shortEdge = nextEdge;
        savePrefs();
        savedEditor = JSON.stringify(saveBody(state.project.key));
        renderAll();
        queueCheck();
        toast("Updated project size; rendered windows queued to re-render.");
        return;
      }
      state.shortEdge = nextEdge;
      savePrefs();
      saveDraft();
      renderCropGuide();
      refreshSelection();
    }));
    $("max-window").addEventListener("change", (event) => {
      if (selectionRefused(true)) { $("max-window").value = String(state.maxWindow); return; }
      state.maxWindow = Number(event.target.value);
      savePrefs();
      saveDraft();
      refreshSelection();
    });
    $("start-time").addEventListener("change", (event) => applyStartChange(event.target.value));
    $("end-time").addEventListener("change", (event) => applyEndChange(event.target.value));
    $("set-start").addEventListener("click", () => applyStartChange(videoStart() + state.frame / fps(), {ask: true}));
    $("set-end").addEventListener("click", () => applyEndChange(videoStart() + (state.frame + 1) / fps(), {ask: true}));

    $("overview").addEventListener("pointerdown", (event) => {
      if (!state.source || event.button !== 0 || selectionLocked()) return;
      const bar = $("overview");
      const rect = bar.getBoundingClientRect();
      const duration = state.source.duration || 1;
      const edge = event.target.dataset?.edge;
      const initialStart = state.start;
      const initialEnd = state.end;
      const span = Math.max(0.5, initialEnd - initialStart);
      const startX = event.clientX;
      let dragging = false;

      if (!edge && event.target !== $("band")) {
        const clickTime = Math.max(0, Math.min(duration - span, (event.clientX - rect.left) / Math.max(1, rect.width) * duration - span / 2));
        state.start = Math.round(clickTime * 10) / 10;
        state.end = Math.min(duration, Math.round((state.start + span) * 10) / 10);
        showSelection();
      }

      const onMove = (moveEvent) => {
        if (!dragging && Math.abs(moveEvent.clientX - startX) < DRAG_PX) return;
        dragging = true;
        const deltaSec = (moveEvent.clientX - startX) / Math.max(1, rect.width) * duration;
        if (edge === "start") {
          state.start = Math.max(0, Math.min(state.end - 0.5, Math.round((initialStart + deltaSec) * 10) / 10));
        } else if (edge === "end") {
          state.end = Math.min(duration, Math.max(state.start + 0.5, Math.round((initialEnd + deltaSec) * 10) / 10));
        } else {
          const nextStart = Math.max(0, Math.min(duration - span, Math.round((initialStart + deltaSec) * 10) / 10));
          state.start = nextStart;
          state.end = Math.min(duration, Math.round((nextStart + span) * 10) / 10);
        }
        showSelection();
      };

      const onUp = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        if (state.start === initialStart && state.end === initialEnd) return;
        if (leavesProject()) {
          state.start = initialStart;
          state.end = initialEnd;
          showSelection();
          return;
        }
        followStart();
        refreshSelection();
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    });

    $("smart").addEventListener("change", (event) => { state.smart = event.target.checked; renderPictures(); changed(); autosave(); });
    $("auto-prompts").addEventListener("change", (event) => { state.auto = event.target.checked; changed(); autosave(); });
    $("keep-rest").addEventListener("change", (event) => {
      state.keepRest = event.target.checked;
      renderTimeline();
      renderViduSpliceOverview();
      renderAction();
      changed();
      autosave();
    });
    $("select-full").addEventListener("click", () => {
      if (!state.source || selectionRefused(true)) return;
      state.start = 0;
      state.end = Math.round((state.source.duration || 0) * 100) / 100;
      followStart();
      refreshSelection();
    });
    $("pinned").addEventListener("change", (event) => { state.pinned = event.target.checked; renderPictures(); changed(); autosave(); });
    $("scrub").addEventListener("input", (event) => setFrame(Number(event.target.value)));
    $("wipe").addEventListener("input", (event) => { state.wipe = Number(event.target.value); renderViewer(); });
    $("back").addEventListener("click", () => setFrame(state.frame - 1));
    $("next").addEventListener("click", () => setFrame(state.frame + 1));
    $("play").addEventListener("click", () => setPlaying(!state.playing));
    $("stage").addEventListener("click", (event) => {
      if (state.view === "source" || state.view === "result") {
        if (event.target.tagName === "VIDEO" || event.target.id === "stage") setPlaying(!state.playing);
      }
    });
    $("align-opacity").addEventListener("input", (event) => {
      state.alignOpacity = Number(event.target.value);
      state.alignBlink = false;
      renderViewer();
    });
    $("align-blink").addEventListener("click", () => {
      state.alignBlink = !state.alignBlink;
      renderViewer();
    });
    $("align-close")?.addEventListener("click", () => {
      state.view = "source";
      renderViewer();
      renderPictures();
    });
    $("project-search")?.addEventListener("input", (event) => {
      state.projectQuery = event.target.value;
      renderStart();
    });
    for (const tabBtn of document.querySelectorAll(".mobile-tab")) {
      tabBtn.addEventListener("click", () => setMobileTab(tabBtn.dataset.tab));
    }
    $("extract-audio").addEventListener("click", extractAudio);
    bindFullscreen($("viewer"), $("viewer-fullscreen"), (message) => toast(message, true));
    $("mute").addEventListener("click", () => {
      state.muted = !state.muted;
      renderMute();
      savePrefs();
    });
    $("extract").addEventListener("click", extractFrame);
    $("save-project").addEventListener("click", safely(async () => {
      const control = $("save-project");
      control.disabled = true;
      try {
        state.project = await saveWindow(true);
        stored.set(SESSION.project, state.project.key);
        clearDraft();
        await refreshProjects();
        renderAll();
        queueCheck();
        toast(gpu() ? "Project saved." : "Project saved. Reopen it in Studio to render.");
      } finally { control.disabled = false; }
    }));
    $("primary").addEventListener("click", primary);
    // Moving the playhead into a window opens it, as clicking the window does.
    const stepWindow = (delta) => windows()[state.index + delta] && setFrame(windows()[state.index + delta].own[0]);
    $("prev-window").addEventListener("click", () => stepWindow(-1));
    $("next-window").addEventListener("click", () => stepWindow(1));
    $("regenerate").addEventListener("click", regenerate);
    $("regenerate-chain").addEventListener("click", regenerateChain);
    $("combine").addEventListener("click", combine);
    $("split").addEventListener("click", safely(async () => {
      state.project = await post("/split", {selection: selection(), video: state.source.path});
      stored.set(SESSION.project, state.project.key);
      clearDraft();
      state.index = 0;
      renderAll();
      queueCheck();
      refreshProjects();
    }));
    $("stop").addEventListener("click", safely(async () => {
      const data = await post("/interrupt");
      toast(data.message);
      watchRun(data.run);
    }));
    $("align-apply").addEventListener("click", safely(async () => {
      const index = state.alignSlot;
      const slot = state.slots[index];
      const {path} = await post("/align/apply", {video: state.source.path, base: base(), picture: slot.path, pin: slot.pin});
      replacePicture(index, path);
    }));
    $("source-video").addEventListener("timeupdate", followPlayback);
    $("result-video").addEventListener("timeupdate", followPlayback);
    $("source-video").addEventListener("error", () => {
      $("source-video").dataset.failed = "true";
      renderViewer();
    });
    $("request").addEventListener("input", () => { syncActiveViduSegment(); renderViduSegments(); queueCheck(); saveDraft(); });
    $("request").addEventListener("change", autosave);
    $("prompt").addEventListener("input", () => { syncActiveViduSegment(); renderViduSegments(); renderPromptMeta(); queueCheck(); saveDraft(); });
    $("prompt").addEventListener("change", autosave);
    $("edit-model").addEventListener("change", () => { savePrefs(); renderPictures(); });
    $("rewrite").addEventListener("click", safely(async (event) => {
      const control = event.currentTarget;
      control.disabled = true;
      control.textContent = "Writing…";
      try {
        const payload = state.mode === "Vidu S3"
          ? {...editor(), prompt_mode: ($("prompt").value.trim() ? "rewrite" : "generate")}
          : editor();
        const {suggestion, status} = await post("/rewrite", payload);
        state.suggestion = suggestion;
        renderPromptMeta();
        if (!suggestion) toast(status, true);
      } finally {
        control.disabled = false;
        control.textContent = "Rewrite / enhance";
      }
    }));
    $("vidu-refine-prompt")?.addEventListener("click", safely(async (event) => {
      const control = event.currentTarget;
      control.disabled = true;
      control.textContent = "Refining…";
      try {
        const feedback = ($("vidu-refine-feedback")?.value || "").trim() || $("request").value.trim();
        const {suggestion, status} = await post("/rewrite", {
          ...editor(),
          prompt_mode: "refine",
          feedback,
          partial_regen: state.viduSegments.length > 1,
        });
        state.suggestion = suggestion;
        renderPromptMeta();
        if (!suggestion) toast(status, true);
      } finally {
        control.disabled = false;
        control.textContent = "Refine seg";
      }
    }));
    $("accept").addEventListener("click", () => {
      state.previous = $("prompt").value;
      $("prompt").value = state.suggestion;
      state.suggestion = "";
      syncActiveViduSegment();
      renderViduSegments();
      renderPromptMeta();
      queueCheck();
      autosave();
    });
    $("keep").addEventListener("click", () => { state.suggestion = ""; renderPromptMeta(); });
    $("undo").addEventListener("click", () => {
      $("prompt").value = state.previous;
      state.previous = null;
      syncActiveViduSegment();
      renderViduSegments();
      renderPromptMeta();
      queueCheck();
      autosave();
    });
    $("insert-template").addEventListener("click", () => {
      const current = $("prompt").value;
      const present = presentSections(current);
      const list = state.mode === "Vidu S3" && state.boot?.vidu_s3?.sections?.length
        ? state.boot.vidu_s3.sections
        : state.boot.sections;
      const missing = list.filter((name) => !present.includes(name));
      if (!missing.length) return;
      state.previous = current;
      const block = state.mode === "Vidu S3"
        ? missing.map((name) => `# ${name}\n`).join("\n")
        : missing.map((name) => `${name}:\n`).join("\n");
      $("prompt").value = current.trim() ? `${current.trimEnd()}\n\n${block}` : block;
      syncActiveViduSegment();
      renderViduSegments();
      renderPromptMeta();
      queueCheck();
      autosave();
      $("prompt").focus();
    });
    $("vidu-split-playhead")?.addEventListener("click", splitViduSegmentAtPlayhead);
    $("vidu-add-segment")?.addEventListener("click", addViduSegment);
    $("vidu-seg-dup")?.addEventListener("click", duplicateViduSegment);
    $("vidu-seg-rm")?.addEventListener("click", removeViduSegment);
    $("vidu-seg-seek")?.addEventListener("click", () => {
      const seg = state.viduSegments[state.viduSegIndex];
      if (seg && state.source) setFrame(Math.round((seg.start || 0) * fps()), {follow: false});
    });
    $("vidu-seg-start")?.addEventListener("change", (event) => {
      const seg = state.viduSegments[state.viduSegIndex];
      if (!seg) return;
      const val = Math.max(0, Number(event.target.value) || 0);
      seg.start = Math.min(val, Math.max(0, seg.end - 0.5));
      renderViduSegments();
      queueCheck();
    });
    $("vidu-seg-end")?.addEventListener("change", (event) => {
      const seg = state.viduSegments[state.viduSegIndex];
      if (!seg) return;
      const val = Math.max(seg.start + 0.5, Number(event.target.value) || (seg.start + 1));
      seg.end = Math.min(val, viduSpan());
      renderViduSegments();
      queueCheck();
    });
    $("vidu-rewrite-all")?.addEventListener("click", safely(async (event) => {
      const control = event.currentTarget;
      control.disabled = true;
      control.textContent = "Writing all…";
      try {
        const data = await post("/rewrite", {...editor(), rewrite_all: true});
        if (Array.isArray(data.segments) && data.segments.length) {
          data.segments.forEach((item, idx) => {
            if (state.viduSegments[idx]) state.viduSegments[idx].prompt = item.prompt || "";
          });
          loadActiveViduSegmentIntoEditor();
          renderViduSegments();
          renderPromptMeta();
          queueCheck();
          autosave();
        }
        toast(data.status || "Updated segment prompts.", !(data.segments && data.segments.length));
      } finally {
        control.disabled = false;
        control.textContent = "Write all with AI";
      }
    }));
    $("vidu-engine-toggle")?.addEventListener("click", () => {
      state.viduEngineDrawerOpen = !state.viduEngineDrawerOpen;
      if ($("vidu-engine-drawer")) $("vidu-engine-drawer").hidden = !state.viduEngineDrawerOpen;
      $("vidu-engine-toggle").setAttribute("aria-expanded", String(state.viduEngineDrawerOpen));
      queueFit();
    });
    for (const btn of document.querySelectorAll("#vidu-prompt-view-seg [data-vidu-pv]")) {
      btn.addEventListener("click", () => {
        state.viduPromptView = btn.dataset.viduPv;
        renderViduStructuredPrompt();
        queueFit();
      });
    }
    $("vidu-variant")?.addEventListener("change", (event) => {
      state.viduVariant = event.target.value;
      savePrefs();
      renderViduSegments();
      queueCheck();
    });
    $("vidu-resolution")?.addEventListener("change", (event) => {
      state.viduResolution = event.target.value;
      savePrefs();
      renderViduEngineSummaryAndPipeline();
      queueCheck();
    });
    $("vidu-seed")?.addEventListener("change", (event) => {
      state.viduSeed = Math.max(0, Math.round(Number(event.target.value) || 0));
      event.target.value = String(state.viduSeed);
      savePrefs();
      renderViduEngineSummaryAndPipeline();
      queueCheck();
    });
    $("vidu-draft")?.addEventListener("change", (event) => {
      state.viduDraft = event.target.checked;
      savePrefs();
      renderViduEngineSummaryAndPipeline();
      renderAction();
      queueCheck();
    });
    $("vidu-refine-btn")?.addEventListener("click", startViduRefine);
    $("vidu-banner-refine")?.addEventListener("click", startViduRefine);
    $("vidu-banner-clear")?.addEventListener("click", () => $("vidu-clear-cache")?.click());
    $("vidu-test-seg")?.addEventListener("click", testActiveViduSegment);
    $("vidu-regen-seg")?.addEventListener("click", regenActiveViduSegment);
    $("vidu-clear-cache")?.addEventListener("click", safely(async () => {
      const data = await post("/vidu-cache/clear", {});
      state.viduDraftVideo = null;
      renderViduCache(data.cache);
      renderAction();
      renderViduSegments();
      toast(`Cleared Vidu S3 cache (${data.cleared?.freed_mb ?? 0} MB freed).`);
    }));
    $("open-settings").addEventListener("click", () => {
      window.parent.document.getElementById(BRIDGE.settings)?.click();
    });
  };

  const renderGlobalLlm = () => {
    const box = $("remake-llm-banner");
    if (!box) return;
    const llm = state.boot?.global_llm;
    const note = llm?.supports_video
      ? "Reads the source clip and painted frames."
      : "This provider reads painted frames only (switch to Local Basalt or Gemini in System for video).";
    box.replaceChildren(activeLlmBanner(llm, {note, onFallback: toast}));
  };

  // In the tab, the frame grows or shrinks to fit, so the app's page is the only thing that scrolls.
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    const height = Math.max(860, document.body.scrollHeight + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };

  // Follows the surrounding app's theme when framed; a page of its own follows the system.
  const applyTheme = () => {
    let dark = matchMedia("(prefers-color-scheme: dark)").matches;
    try {
      if (window.parent !== window) dark = window.parent.document.body.classList.contains("dark");
    } catch { /* Framed by another origin. */ }
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  };

  const start = async () => {
    applyTheme();
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    try {
      new MutationObserver(applyTheme).observe(window.parent.document.body, {attributes: true, attributeFilter: ["class"]});
    } catch { /* Framed by another origin. */ }
    window.addEventListener("beforeunload", flushNow);
    new MutationObserver(queueFit).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"]});
    document.addEventListener("toggle", queueFit, true);
    window.addEventListener("resize", queueFit);
    try {
      const frame = window.frameElement;
      if (frame) {
        let shown = frame.getClientRects().length > 0;
        new window.parent.ResizeObserver(() => {
          const visible = frame.getClientRects().length > 0;
          if (visible && !shown) {
            queueFit();
            if (state.boot) pulseNow();
          }
          shown = visible;
        }).observe(frame);
      }
    } catch { /* Framed by another origin. */ }
    try {
      state.boot = await request("GET", "/boot");
      $("workshop-note").hidden = gpu();
      $("choose-video-library").hidden = !state.boot.has_library;
      $("edit-model").closest("label").hidden = !state.boot.edit_models.length;
      $("open-settings").hidden = !gpu();
      if (!gpu()) $("no-projects").textContent = "Save any selection as a project, then reopen it in Studio to render.";
      state.shortEdge = prefs.outputEdge ?? state.boot.short_edge;
      state.maxWindow = prefs.maxWindow ?? state.boot.max_window;
      Object.assign(state, {mode: prefs.mode ?? "Swap", smart: prefs.smart ?? true, auto: prefs.auto ?? true,
                            viduVariant: prefs.viduVariant ?? state.boot.vidu_s3?.default_variant ?? "mini",
                            viduResolution: prefs.viduResolution ?? state.boot.vidu_s3?.default_resolution ?? "512",
                            viduSeed: Number.isFinite(Number(prefs.viduSeed)) ? Number(prefs.viduSeed) : 42,
                            viduDraft: Boolean(prefs.viduDraft),
                            pinned: prefs.pinned ?? true, muted: Boolean(prefs.muted)});
      if (state.boot.vidu_s3) {
        $("vidu-variant")?.replaceChildren(...state.boot.vidu_s3.variants.map((item) =>
          h("option", {value: item.id, title: item.note}, item.label)));
        $("vidu-resolution")?.replaceChildren(...state.boot.vidu_s3.resolutions.map((item) =>
          h("option", {value: item.id}, item.label)));
        if ($("vidu-variant")) $("vidu-variant").value = state.viduVariant;
        if ($("vidu-resolution")) $("vidu-resolution").value = state.viduResolution;
        if ($("vidu-seed")) $("vidu-seed").value = String(state.viduSeed);
        if ($("vidu-draft")) $("vidu-draft").checked = state.viduDraft;
        renderViduCache(state.boot.vidu_s3.cache);
      }
      updateSizeOptions();
      $("edit-model").replaceChildren(...state.boot.edit_models.map((model) => h("option", {value: model.id}, model.label)));
      // Not `editModel`: that was saved for everyone, so it would hold them on the old default.
      if (state.boot.edit_models.some((model) => model.id === prefs.editWith)) $("edit-model").value = prefs.editWith;
      const singleMax = state.boot.single_window_max ?? 345;
      $("max-window").replaceChildren(...state.boot.lengths.map((length) =>
        h("option", {value: length},
          `${(length / fps()).toFixed(1)} s (${length} frames${length > singleMax ? " · sequential windows" : ""})`)));
      renderGlobalLlm();
      watchGlobalLlm((llm) => {
        if (state.boot) state.boot.global_llm = llm;
        renderGlobalLlm();
        renderPromptMeta();
      });
      renderMute();
      bind();
      renderStart();
      if (state.boot.incoming_source) {
        await useSource(state.boot.incoming_source);
        toast(`Loaded "${state.boot.incoming_source.name}" from Storyboard.`);
      } else {
        const urlProject = new URLSearchParams(window.location.search).get("project");
        const savedKey = urlProject || stored.get(SESSION.project);
        if (savedKey && state.boot.projects.some((row) => row.key === savedKey)) {
          await openProject(savedKey, {initialWindow: urlProject ? 0 : Number(stored.get(SESSION.window) || 0)});
        } else {
          const rawDraft = stored.get(SESSION.draft);
          if (rawDraft) {
            try {
              const draft = JSON.parse(rawDraft);
              if (draft?.source?.path) {
                const probe = await fetch(fileUrl(draft.source.path), {headers: {Range: "bytes=0-0"}});
                if (probe.ok) {
                  Object.assign(state, {
                    start: draft.start ?? 0, lastStart: draft.start ?? 0, end: draft.end ?? draft.source.end,
                    shortEdge: draft.shortEdge ?? state.shortEdge, maxWindow: draft.maxWindow ?? state.maxWindow,
                    mix: draft.mix ?? 0, mode: draft.mode ?? state.mode, pinned: draft.pinned ?? true,
                    smart: draft.smart ?? true, auto: draft.auto ?? true, keepRest: Boolean(draft.keepRest),
                    output: draft.output ?? null, outputSpliced: Boolean(draft.outputSpliced),
                    slots: Array.isArray(draft.slots) ? [...draft.slots, null, null, null, null].slice(0, 4) : [null, null, null, null],
                  });
                  $("prompt").value = draft.prompt ?? "";
                  $("request").value = draft.request ?? "";
                  showSource(draft.source);
                  await refreshSelection();
                } else {
                  clearDraft();
                }
              }
            } catch { clearDraft(); }
          }
        }
      }
      if (!state.source) {
        stored.remove(SESSION.project);
        stored.remove(SESSION.window);
        showEditor(false);
      }
      if (state.boot.run) watchRun(state.boot.run);
      pulse();
    } catch (error) {
      toast(error.message, true);
    }
    $("loading").hidden = true;
  };
  start();
})();
