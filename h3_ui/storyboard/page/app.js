// The Storyboard page. The browser holds the whole storyboard: moving between scenes
// asks the server for nothing, and edits save one field in the background.
(() => {
  const API = "/storyboard/api";
  const SAVE_DELAY_MS = 400;
  const SAVE_RETRY_MS = 3000;
  const POLL_MS = 1500;
  const {$, h, createToast, createClient, openStudio, scoreTone, scoreLevel, decisionScoreChips, decisionScoreRadar, llmReviewNodes, copyToClipboard, watchGlobalLlm} = globalThis.H3PageCommon;
  const {toast} = createToast();
  const chip = (label, pressed, onclick) =>
    h("button", {type: "button", className: "chip", "aria-pressed": String(pressed), onclick}, label);
  const button = (label, onclick, className = "btn", extra = {}) =>
    h("button", {type: "button", className, onclick, ...extra}, label);
  const icon = (path) => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", 18); svg.setAttribute("height", 18); svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none"); svg.setAttribute("stroke", "currentColor"); svg.setAttribute("stroke-width", 2);
    svg.setAttribute("aria-hidden", "true");
    const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
    line.setAttribute("d", path); line.setAttribute("stroke-linecap", "round"); line.setAttribute("stroke-linejoin", "round");
    svg.append(line);
    return svg;
  };
  const stored = {
    get(key) { try { return sessionStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { sessionStorage.setItem(key, value); } catch { /* Private windows refuse it. */ } },
  };
  const persistent = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch { /* Storage unavailable. */ } },
    remove(key) { try { localStorage.removeItem(key); } catch { /* Storage unavailable. */ } },
  };
  const draftStorageKey = (boardId) => `h3-storyboard-drafts:${boardId}`;

  const state = {
    boot: null, board: null, sceneId: null, previewTake: null, compareTakeId: null, pendingSeekTime: null,
    panel: null, inspectorTab: "prompt", question: null,
    confirmProfile: false, skipProfileResolution: true, confirmResolution: false, resolutionDraft: null,
    confirmClearTakes: false, confirmDeleteBoard: false, confirmDeleteScene: false,
    confirmExport: null,
    editingCast: null, confirmVersionAction: null, pendingMove: null, storage: null,
    previousPrompts: new Map(), dragSceneId: null, dragInsertAfter: false, deletingTake: null, addingTake: false,
    manualTakeFit: "resize",
    includeOutdated: true, showSubtitles: true, burnSubtitles: false,
    showTranslation: true, exportTranslation: stored.get("h3-storyboard-translate-subtitles") === "true",
    hymtContext: stored.get("h3-storyboard-hymt-context") === "true",
    subtitleCues: null, subtitleCuesKey: null, subtitleCuesLoading: false,
    autoBurnSubtitles: false, autoTranslateSubtitles: false,
    saveStatus: "saved", saveLabel: "All changes saved", saveError: "", lastSavedAt: null,
    pendingDraft: null, undoStack: [], redoStack: [],
    compactTimeline: persistent.get("h3-storyboard-timeline-compact") !== "false",
    inspectorWidth: Number(persistent.get("h3-storyboard-inspector-width")) || 460,
    focusMode: null, sceneScrollPos: new Map(), stripFilter: "all",
    pendingImpact: null,
    run: null, seenRevision: null, pollTimer: null, reviewTimer: null, previewKey: null,
    stripKey: null, topbarKey: null, pendingJoinPreview: false,
    auto: null, autoBoards: null, autoSelected: new Set(), autoTimer: null,
    reviewAdvice: new Map(), reviewBusy: new Map(), reviewError: new Map(),
    reviewModel: stored.get("h3-storyboard-review-model") || "", takeReviewKey: null,
    batchScoreBusy: null,
  };
  const scenes = () => state.board.scenes;
  const scene = () => scenes().find((item) => item.id === state.sceneId) || scenes()[0];
  const findTake = (takeId, matchSubtitles = undefined) => {
    for (const item of scenes()) {
      const found = (item.takes || []).find((take) => take.id === takeId
        && (matchSubtitles === undefined || take.subtitles === matchSubtitles));
      if (found) return found;
    }
    return null;
  };
  const clearPanelState = () => {
    state.confirmProfile = false;
    state.confirmResolution = false;
    state.resolutionDraft = null;
    state.confirmClearTakes = false;
    state.confirmDeleteBoard = false;
    state.editingCast = null;
    state.confirmVersionAction = null;
  };
  const resetSceneViewState = () => {
    state.previewTake = null;
    state.compareTakeId = null;
    state.pendingSeekTime = null;
    state.question = null;
    state.deletingTake = null;
    state.confirmDeleteScene = false;
    state.pendingMove = null;
    state.pendingImpact = null;
    state.batchScoreBusy = null;
  };
  const boardUrl = (path = "") => `${API}/boards/${state.board.id}${path}`;
  const sceneUrl = (path = "") => boardUrl(`/scenes/${state.sceneId}${path}`);

  const {request} = createClient("");

  // Any action on the server: a failure reports itself and leaves the page as it is.
  const act = async (work, done) => {
    try {
      const result = await work();
      if (done) toast(done);
      return result;
    } catch (error) {
      toast(error.message, true);
      return undefined;
    }
  };

  // Saving ----------------------------------------------------------------
  const dirty = new Map();  // Waiting for their turn, by URL.
  const sending = new Map();  // The one request under way.
  const rejectedEdits = new Map();  // 4xx rejected edits retained for user correction/retry.
  let saveTimer = null;
  let saves = Promise.resolve();
  let savesFinished = 0;

  const hasUnsavedChanges = () => dirty.size > 0 || sending.size > 0 || rejectedEdits.size > 0;
  const formatSavedTime = (ts) => {
    if (!ts) return "";
    try {
      return new Date(ts).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
    } catch { return ""; }
  };
  const saveStatusClass = (label, status = state.saveStatus) => {
    if (status === "error" || label.includes("Couldn't") || label.includes("failed")) return "save-status is-error";
    if (status === "offline" || label.includes("retrying") || label.includes("Offline")) return "save-status is-offline";
    if (status === "saving" || status === "editing" || label.includes("Saving") || label.includes("Unsaved")) return "save-status is-saving";
    return "save-status is-saved";
  };
  const persistDrafts = (boardId) => {
    if (!boardId) return;
    const entries = [];
    for (const [url, entry] of [...dirty.entries(), ...sending.entries(), ...rejectedEdits.entries()]) {
      if (entry.boardId === boardId) {
        entries.push({url, method: entry.method, sceneId: entry.sceneId, fields: entry.fields});
      }
    }
    if (entries.length) {
      persistent.set(draftStorageKey(boardId), JSON.stringify({savedAt: Date.now(), entries}));
    } else {
      persistent.remove(draftStorageKey(boardId));
    }
  };
  const checkDraftRecovery = (boardData) => {
    state.pendingDraft = null;
    if (!boardData?.id) return;
    const raw = persistent.get(draftStorageKey(boardData.id));
    if (!raw) return;
    try {
      const parsed = JSON.parse(raw);
      const entries = Array.isArray(parsed?.entries) ? parsed.entries : [];
      const changed = entries.filter((entry) => {
        const target = entry.sceneId
          ? (boardData.scenes || []).find((item) => item.id === entry.sceneId)
          : boardData;
        if (!target || !entry.fields) return false;
        return Object.entries(entry.fields).some(([k, v]) => JSON.stringify(target[k]) !== JSON.stringify(v));
      });
      if (changed.length) {
        state.pendingDraft = {boardId: boardData.id, savedAt: parsed.savedAt || Date.now(), entries: changed};
      } else {
        persistent.remove(draftStorageKey(boardData.id));
      }
    } catch {
      persistent.remove(draftStorageKey(boardData.id));
    }
  };
  const restorePendingDraft = async () => {
    const draft = state.pendingDraft;
    if (!draft || draft.boardId !== state.board?.id) return;
    state.pendingDraft = null;
    for (const entry of draft.entries) {
      const target = entry.sceneId
        ? scenes().find((item) => item.id === entry.sceneId)
        : state.board;
      if (!target) continue;
      for (const [field, value] of Object.entries(entry.fields || {})) {
        target[field] = value;
        queueSave(entry.method || "PATCH", entry.url, field, value, entry.sceneId);
      }
    }
    render();
    const res = await flush();
    if (res.ok) toast("Restored and saved unsaved edits.");
  };
  const discardPendingDraft = () => {
    if (state.board?.id) persistent.remove(draftStorageKey(state.board.id));
    state.pendingDraft = null;
    renderStage();
  };
  const retryFailedSaves = async () => {
    for (const [url, entry] of rejectedEdits.entries()) {
      const existing = dirty.get(url);
      dirty.set(url, {...entry, fields: {...entry.fields, ...existing?.fields}});
    }
    rejectedEdits.clear();
    const res = await flush();
    if (res.ok) toast("All changes saved.");
    else toast(res.error || "Save still failed.", true);
  };
  const discardFailedSaves = async () => {
    const boardId = state.board?.id;
    rejectedEdits.clear();
    for (const [url, entry] of [...dirty.entries()]) {
      if (entry.boardId === boardId) dirty.delete(url);
    }
    if (boardId) persistent.remove(draftStorageKey(boardId));
    setSaveState("saved", "All changes saved");
    await refreshBoard();
    toast("Reverted unsaved edits.");
  };
  const syncSaveControls = () => {
    const node = $("save-state");
    if (node) node.textContent = state.saveLabel;
    const wrap = $("save-state-wrap");
    if (wrap) {
      wrap.className = saveStatusClass(state.saveLabel, state.saveStatus);
      wrap.title = state.saveError
        ? state.saveError
        : (state.lastSavedAt ? `Last saved at ${formatSavedTime(state.lastSavedAt)}` : state.saveLabel);
      const retryBtn = $("save-retry-btn");
      if (retryBtn) retryBtn.hidden = !(state.saveStatus === "offline" || state.saveStatus === "error");
      const discardBtn = $("save-discard-btn");
      if (discardBtn) discardBtn.hidden = state.saveStatus !== "error";
    }
  };
  const setSaveState = (status, label, error = "") => {
    state.saveStatus = status;
    state.saveLabel = label;
    state.saveError = error;
    if (status === "saved") state.lastSavedAt = Date.now();
    syncSaveControls();
  };
  const setSaveLabel = (label) => {
    const status = label.includes("Couldn't") || label.includes("failed")
      ? "error"
      : label.includes("retrying") || label.includes("Offline")
        ? "offline"
        : label.includes("Saving")
          ? "saving"
          : label.includes("Unsaved")
            ? "editing"
            : "saved";
    setSaveState(status, label, status === "saved" ? "" : state.saveError);
  };
  const recordUndo = (sceneId, field, before, after) => {
    if (JSON.stringify(before) === JSON.stringify(after)) return;
    const now = Date.now();
    const last = state.undoStack[state.undoStack.length - 1];
    if (last && last.sceneId === sceneId && last.field === field && (now - last.at) < 1000) {
      last.after = after;
      last.at = now;
    } else {
      state.undoStack.push({sceneId, field, before, after, at: now});
      if (state.undoStack.length > 50) state.undoStack.shift();
    }
    state.redoStack = [];
  };
  const applyHistoryEntry = (entry, direction) => {
    const target = scenes().find((item) => item.id === entry.sceneId);
    if (!target) return false;
    const val = direction === "undo" ? entry.before : entry.after;
    target[entry.field] = val;
    queueSave("PATCH", boardUrl(`/scenes/${target.id}`), entry.field, val, target.id);
    if (state.sceneId !== target.id) state.sceneId = target.id;
    render();
    return true;
  };
  const undoEdit = () => {
    const entry = state.undoStack.pop();
    if (!entry) return false;
    if (applyHistoryEntry(entry, "undo")) {
      state.redoStack.push(entry);
      toast(`Undid ${entry.field.replace(/_/g, " ")} change.`);
      return true;
    }
    return false;
  };
  const redoEdit = () => {
    const entry = state.redoStack.pop();
    if (!entry) return false;
    if (applyHistoryEntry(entry, "redo")) {
      state.undoStack.push(entry);
      toast(`Redid ${entry.field.replace(/_/g, " ")} change.`);
      return true;
    }
    return false;
  };
  const edit = (field, value, {recordHistory = true} = {}) => {
    const item = scene();
    if (recordHistory) recordUndo(item.id, field, item[field], value);
    item[field] = value;
    queueSave("PATCH", boardUrl(`/scenes/${item.id}`), field, value, item.id);
  };
  const queueSave = (method, url, field, value, sceneId = null) => {
    const rejected = rejectedEdits.get(url);
    if (rejected) rejectedEdits.delete(url);
    const entry = dirty.get(url) || {method, boardId: state.board.id, sceneId, fields: {...(rejected?.fields || {})}};
    entry.fields[field] = value;
    dirty.set(url, entry);
    persistDrafts(entry.boardId);
    setSaveState("saving", "Saving…");
    clearTimeout(saveTimer);
    saveTimer = setTimeout(flush, SAVE_DELAY_MS);
  };
  const saveEdit = async (url) => {
    const entry = dirty.get(url);
    if (!entry) return;
    const {method, boardId, fields} = entry;
    dirty.delete(url);
    sending.set(url, entry);
    try {
      const data = await request(method, url, fields, {keepalive: true});
      sending.delete(url);
      savesFinished += 1;
      persistDrafts(boardId);
      if (state.board?.id === boardId) applyBoard(data, {keepInspector: true});
      if (!dirty.size && !sending.size && !rejectedEdits.size) {
        setSaveState("saved", "All changes saved");
      }
    } catch (error) {
      sending.delete(url);
      const status = Number(error?.status || 0);
      if (status >= 400 && status < 500) {
        // Retain rejected edits locally so users can fix or discard them rather than silently losing work.
        const newer = dirty.get(url);
        rejectedEdits.set(url, {...entry, fields: {...fields, ...newer?.fields}});
        persistDrafts(boardId);
        setSaveState("error", "Couldn't save", error.message || `HTTP ${status}`);
        toast(error.message || "Couldn't save changes.", true);
        return;
      }
      // A lost connection or 5xx loses nothing: the edit waits for the next try, under anything newer.
      const newer = dirty.get(url);
      dirty.set(url, {...entry, fields: {...fields, ...newer?.fields}});
      persistDrafts(boardId);
      setSaveState("offline", "Connection lost, retrying…", error.message || "Server unavailable");
      clearTimeout(saveTimer);
      saveTimer = setTimeout(flush, SAVE_RETRY_MS);
    }
  };
  const flush = async () => {
    clearTimeout(saveTimer);
    for (const url of dirty.keys()) saves = saves.then(() => saveEdit(url));
    // Another flush may queue edits while an earlier request is in flight.
    let batch;
    do {
      batch = saves;
      await batch;
    } while (saves !== batch);
    const ok = !hasUnsavedChanges() && state.saveStatus !== "error" && state.saveStatus !== "offline";
    return {ok, error: ok ? "" : (state.saveError || state.saveLabel || "Unsaved changes could not be saved.")};
  };
  const ensureSaved = async (actionLabel = "continue") => {
    const res = await flush();
    if (!res.ok) {
      toast(`Cannot ${actionLabel} while changes are unsaved (${res.error}). Retry saving first.`, true);
      return false;
    }
    return true;
  };
  // The page is closing, so what's waiting can't take its turn behind the request under way.
  const flushNow = (event) => {
    clearTimeout(saveTimer);
    const unsaved = hasUnsavedChanges();
    if (state.board?.id) persistDrafts(state.board.id);
    for (const [url, {method, fields}] of dirty) {
      // Keepalive lets the request finish after the page has gone.
      request(method, url, fields, {keepalive: true}).catch(() => {});
    }
    dirty.clear();
    if (unsaved && event && typeof event.preventDefault === "function") {
      event.preventDefault();
      event.returnValue = "";
    }
  };
  const refreshBoard = async () => {
    const before = savesFinished;
    const data = await act(() => request("GET", boardUrl()));
    if (!data) return;
    // A save that finished meanwhile may be missing from this reply.
    if (before !== savesFinished) await refreshBoard();
    else applyBoard(data, {keepInspector: true});
  };
  // A server reply is older than anything typed since, so unsaved fields stay on top.
  const applyBoard = (data, {keepInspector = false} = {}) => {
    // An upload or writer reply may arrive after the user opens another storyboard.
    if (data.id !== state.board?.id) return;
    for (const edits of [rejectedEdits, sending, dirty]) {
      for (const {boardId, sceneId, fields} of edits.values()) {
        if (boardId !== data.id) continue;
        const target = sceneId ? data.scenes.find((item) => item.id === sceneId) : data;
        if (target) Object.assign(target, fields);
      }
    }
    state.board = data;
    const row = state.boot.boards.find((item) => item.id === data.id);
    if (row && data.generated !== undefined && row.generated !== data.generated) row.generated = data.generated;
    const sceneRemoved = !data.scenes.some((item) => item.id === state.sceneId);
    if (sceneRemoved) {
      state.sceneId = data.scenes[0].id;
      keepInspector = false;
    }
    if (data.run !== undefined) followRun(data.run);
    render({keepInspector});
    if (sceneRemoved) revealSelectedFrame();
  };

  // Rendering -------------------------------------------------------------
  const computeTopbarKey = () => JSON.stringify([
    state.board.id,
    state.board.name,
    scenes().length,
    state.board.total,
    state.board.done,
    state.saveLabel,
    state.panel,
    state.auto?.active ? autoSummary() : "",
    (state.boot?.boards || []).map((row) => [row.id, row.name, Boolean(row.generated)]),
  ]);

  const computeStripKey = () => {
    const lang = subtitleLanguage();
    return JSON.stringify([
      state.sceneId,
      activeGenerate()?.scene_id || "",
      lang,
      scenes().map((item) => {
        const inUse = (item.takes || []).find((take) => take.id === item.in_use) || null;
        const badge = takeBadgeInfo(item.kind === "media" || !inUse || inUse.missing ? null : inUse);
        return [
          item.id, item.number, item.title, item.kind, item.flow, item.seconds,
          item.added_seconds, item.start_seconds, item.end_seconds, item.state, item.state_label,
          Boolean(item.approved),
          item.mode, item.thumb, item.cast?.length || 0, item.ref_images?.length || 0,
          inUse?.id || "", inUse?.missing || false, inUse?.subtitle_source || "",
          Boolean(inUse?.subtitles && savedTranslation(inUse, lang)),
          badge.score, badge.pending,
        ];
      }),
    ]);
  };

  const render = ({keepInspector = false} = {}) => {
    const nextTopbarKey = keepInspector ? computeTopbarKey() : null;
    if (!keepInspector || nextTopbarKey !== state.topbarKey) {
      renderTopbar();
    }
    renderStage();
    const nextStripKey = keepInspector ? computeStripKey() : null;
    if (!keepInspector || nextStripKey !== state.stripKey) {
      renderStrip();
    }
    renderStripActions();
    if (!keepInspector) renderInspector();
    else renderInspectorDerived();
  };

  const closePanel = () => {
    if (!state.panel) return;
    state.panel = null;
    clearPanelState();
    renderTopbar();
    renderInspector();
  };

  const loadStorage = async () => {
    if (!state.board) return;
    const boardId = state.board.id;
    const data = await act(() => request("GET", `${API}/boards/${boardId}/storage`));
    if (data && state.board?.id === boardId) {
      state.storage = {boardId, data};
      if (state.panel === "settings") renderInspector();
    }
  };

  const renderTopbar = () => {
    state.topbarKey = computeTopbarKey();
    const panelButton = (name, label) => chip(label, state.panel === name, () => {
      state.panel = state.panel === name ? null : name;
      clearPanelState();
      renderTopbar();
      renderInspector();
      if (state.panel === "auto" && state.boot.gpu) loadAuto();
      if (state.panel === "settings") loadStorage();
    });
    const directorButton = chip("Director", state.panel === null, () => {
      state.panel = null;
      clearPanelState();
      renderTopbar();
      renderInspector();
    });
    const select = h("select", {"aria-label": "Storyboard", onchange: (event) => openBoard(event.target.value)},
      state.boot.boards.map((row) => h("option", {value: row.id, selected: row.id === state.board.id},
        row.name + (row.generated ? " · Generated" : ""))));
    const brand = h("div", {className: "topbar-brand"},
      h("span", {className: "topbar-brand-icon", "aria-hidden": "true"},
        icon("M4 6h16v12H4z M10 9.5l5 2.5-5 2.5z")),
      h("strong", {}, "Storyboard"));
    const preflightSummary = state.board.preflight?.summary;
    const preflightErrors = preflightSummary?.errors || 0;
    const preflightWarns = preflightSummary?.warnings || 0;
    const preflightLabel = preflightErrors
      ? ["Preflight", h("span", {className: "nav-pill-count is-error mono"}, String(preflightErrors))]
      : preflightWarns
        ? ["Preflight", h("span", {className: "nav-pill-count is-warn mono"}, String(preflightWarns))]
        : "Preflight";
    $("topbar").replaceChildren(...[
      brand,
      h("span", {className: "topbar-sep", "aria-hidden": "true"}),
      h("div", {className: "board-picker"}, select),
      button("New storyboard", showStart, "btn sm"),
      h("div", {className: "stat-pill mono small"},
        `${scenes().length} scenes · ${state.board.total} · ${state.board.done} done`),
      h("div", {className: saveStatusClass(state.saveLabel, state.saveStatus), id: "save-state-wrap",
        title: state.saveError || (state.lastSavedAt ? `Last saved at ${formatSavedTime(state.lastSavedAt)}` : state.saveLabel)},
        h("span", {className: "save-dot", "aria-hidden": "true"}),
        h("span", {id: "save-state", role: "status"}, state.saveLabel),
        button("Retry", retryFailedSaves, "btn xs save-inline-btn", {
          id: "save-retry-btn",
          hidden: !(state.saveStatus === "offline" || state.saveStatus === "error"),
        }),
        button("Discard", discardFailedSaves, "btn xs danger save-inline-btn", {
          id: "save-discard-btn",
          hidden: state.saveStatus !== "error",
        })),
      h("div", {className: "grow"}),
      state.auto?.active ? h("div", {className: "small muted", id: "auto-state", role: "status"}, autoSummary()) : null,
      h("nav", {className: "chips topbar-nav", role: "group", "aria-label": "Panels"},
        directorButton,
        panelButton("preflight", preflightLabel),
        panelButton("subtitles", "Subtitles"),
        panelButton("auto", "Auto render"),
        panelButton("cast", "Cast"), panelButton("versions", "Versions"), panelButton("settings", "Settings")),
      button("Play full video", playFullVideo, "btn quiet sm"),
    ].filter(Boolean));
  };

  const shownTake = () => {
    const item = scene();
    return item.takes.find((take) => take.id === (state.previewTake ?? item.in_use)) || null;
  };

  const renderStage = () => {
    const item = scene();
    const index = scenes().indexOf(item);
    const actionsOpen = $("scene-actions")?.open;
    const continuityLabel = item.kind === "media"
      ? "Media clip · Fresh start"
      : item.number === 1
        ? "Opening shot"
        : item.flow
          ? `Continues Scene ${item.number - 1}${item.overlap ? ` · ${item.overlap}f overlap` : ""}`
          : "Fresh cut";
    $("stage-head").replaceChildren(
      h("div", {className: "nav-group"},
        button(icon("M15 6l-6 6 6 6"), () => step(-1), "btn icon", {"aria-label": "Previous scene", disabled: index === 0}),
        button(icon("M9 6l6 6-6 6"), () => step(1), "btn icon",
          {"aria-label": "Next scene", disabled: index === scenes().length - 1})),
      h("h1", {id: "scene-heading"}, `Scene ${item.number} · ${item.title || "Untitled scene"}`),
      stateBadge(item, false, "scene-state"),
      item.approved ? h("span", {className: "approved-pill mono", id: "scene-approved-pill"}, "✓ Approved") : null,
      h("span", {className: "stage-continuity-pill mono"}, continuityLabel),
      h("span", {className: "small muted"}, `Runs as ${item.runs_as}`),
      item.backend_routing ? button(
        item.backend_routing.blocked
          ? "⚠ Tela blocked"
          : item.backend_routing.active_backend === "tela"
            ? "⚡ Tela"
            : "🧩 ComfyUI",
        () => { state.panel = "settings"; renderTopbar(); renderInspector(); },
        `btn sm mono stage-backend-pill ${
          item.backend_routing.blocked
            ? "backend-blocked"
            : item.backend_routing.active_backend === "tela"
              ? "backend-tela"
              : "backend-comfy"
        }`,
        {
          id: "scene-backend-pill",
          title: `${item.backend_routing.headline}: ${item.backend_routing.reason} (click to configure backend)`,
        },
      ) : null,
      index > 0 && item.previous_video && shownTake() && !shownTake().missing
        ? button("Play boundary", () => playBoundary(index), "btn sm", {
          id: "play-boundary-btn",
          title: `Play last 2s of Scene ${item.number - 1} into first 2s of Scene ${item.number} (shortcut: B)`,
        }) : null,
      button(state.focusMode === "cinema" ? "Exit cinema" : "Cinema", () => toggleFocusMode("cinema"), "btn sm", {
        id: "toggle-cinema-mode",
        title: "Expand preview to cinema width (shortcut: F)",
      }),
      h("details", {className: "stage-actions", id: "scene-actions", open: Boolean(actionsOpen)},
        h("summary", {className: "btn sm"}, "Scene actions"),
        h("div", {className: "stage-action-list", onclick: (event) => {
          if (!event.target.closest("button")) return;
          const actions = $("scene-actions");
          actions.open = false;
          actions.querySelector("summary").focus();
        }},
          button("Insert scene after", () => addScene(item.id), "btn sm"),
          button("Insert video after", () => addScene(item.id, "media"), "btn sm",
            {title: "Add a scene that plays a video from Media; the scene after it can continue it"}),
          button("Duplicate scene", duplicateScene, "btn sm"),
          button("Move earlier", () => moveScene(-1), "btn sm", {disabled: index === 0}),
          button("Move later", () => moveScene(1), "btn sm", {disabled: index === scenes().length - 1}),
          button("Delete scene", deleteScene, "btn sm danger", {disabled: scenes().length === 1}))),
    );
    renderPreview();
    const notes = [];
    if (state.pendingDraft && state.pendingDraft.boardId === state.board.id) {
      const count = state.pendingDraft.entries.length;
      notes.push(h("div", {className: "confirm draft-recovery-banner", role: "alertdialog", "aria-label": "Recover unsaved edits"},
        h("p", {}, `Found unsaved local edits for ${count} ${count === 1 ? "item" : "items"} from a previous session.`),
        button("Restore unsaved edits", restorePendingDraft, "btn primary sm"),
        button("Discard draft", discardPendingDraft, "btn sm")));
    }
    if (state.confirmExport) {
      const info = state.confirmExport;
      notes.push(h("div", {className: "confirm", role: "alertdialog", "aria-label": "Final export checklist"},
        h("p", {},
          `Final export check (${info.canvas} · ${info.total} · ${info.subtitled}/${info.totalScenes} subtitled): `
          + `${info.outdatedCount} scene${info.outdatedCount === 1 ? " is" : "s are"} out of date (${info.outdatedLabels}). `
          + "Regenerate outdated scenes first, or confirm exporting with outdated takes."),
        button("Export anyway (include outdated)", () => exportToMedia({confirmed: true}), "btn primary sm"),
        button("Cancel", () => { state.confirmExport = null; renderStage(); }, "btn sm")));
    }
    if (state.confirmDeleteScene) {
      notes.push(h("div", {className: "confirm", role: "alertdialog", "aria-label": "Delete scene"},
        h("p", {}, `Delete scene ${item.number} ("${item.title || "Untitled scene"}") and its unreferenced takes?`),
        button("Delete scene permanently", confirmDeleteScene, "btn danger sm"),
        button("Cancel", () => { state.confirmDeleteScene = false; renderStage(); }, "btn sm")));
    }
    if (state.pendingImpact && state.pendingImpact.sceneId === item.id) {
      const {fields, affected} = state.pendingImpact;
      const list = affected.map((n) => `Scene ${n}`).join(", ");
      notes.push(h("div", {className: "confirm", role: "alertdialog", "aria-label": "Downstream scene impact"},
        h("p", {}, `This change affects ${affected.length} downstream continuing scene${affected.length === 1 ? "" : "s"} (${list} will become out of date; existing takes are kept).`),
        button("Apply changes", () => executeChoose(item.id, fields), "btn primary sm"),
        state.boot.gpu ? button("Apply & regenerate", async () => {
          const ok = await executeChoose(item.id, fields);
          if (ok) startGeneration({action: "remaining"});
        }, "btn quiet sm") : null,
        button("Cancel", () => { state.pendingImpact = null; renderStage(); }, "btn sm")));
    }
    if (state.pendingMove) {
      const {fromNumber, toNumber, affectedCount, fromId, offset} = state.pendingMove;
      notes.push(h("div", {className: "confirm", role: "alertdialog", "aria-label": "Reorder scenes"},
        h("p", {}, `Moving Scene ${fromNumber} to position ${toNumber} will mark ${affectedCount} completed continuing scene${affectedCount === 1 ? "" : "s"} out of date.`),
        button("Move anyway", () => executeSceneMove(fromId, offset), "btn primary sm"),
        button("Cancel", () => { state.pendingMove = null; renderStage(); }, "btn sm")));
    }
    if (item.backend_routing?.blocked) {
      notes.push(h("div", {className: "warning", role: "status"},
        h("div", {}, `Tela-only mode cannot generate this scene: ${item.backend_routing.reason}`),
        h("div", {className: "chips", style: "margin-top:6px"},
          button("Switch backend to Auto (Tela + ComfyUI)", async () => {
            const data = await act(() => request("POST", boardUrl("/h3-backend"), {mode: "auto"}), "Switched backend to Auto.");
            if (data) applyBoard(data, {keepInspector: true});
          }, "btn sm primary"),
          button("Open backend settings", () => { state.panel = "settings"; renderTopbar(); renderInspector(); }, "btn sm"))));
    }
    if (item.state === "outdated") {
      const reasons = Array.isArray(item.outdated_reasons) ? item.outdated_reasons : [];
      notes.push(h("div", {className: "warning", role: "status"},
        h("div", {}, item.kind === "media"
          ? "This clip is out of date: its video, In, Out, Fit or the storyboard's size changed since it was prepared. Prepare it again to update it."
          : "This take is out of date: the scene, its settings, or the scene it continues from changed since it was made. Generate it again, or mark the selected take up to date."),
        reasons.length ? h("details", {className: "why-outdated"},
          h("summary", {className: "why-outdated-summary"}, "Why outdated?"),
          h("ul", {className: "why-outdated-list"}, reasons.map((r) => h("li", {}, r)))) : null));
    }
    if (item.takes.length) notes.push(h("div", {className: "small muted"}, state.board.take_note));
    if (state.board.queue.length && !activeGenerate()) {
      notes.push(h("div", {className: "small muted"},
        `${state.board.queue.length} scene(s) remain in the generation queue. Press Generate all remaining scenes to continue.`));
    }
    $("stage-notes").replaceChildren(...notes);
    renderTakes();
  };

  const subtitleTrack = (src) => src && h("track", {src, kind: "subtitles", srclang: "und", label: "Subtitles"});

  const setSubtitleTrack = (video, src, show) => {
    let track = video.querySelector("track");
    if (src !== (track?.getAttribute("src") ?? null)) {
      track?.remove();
      track = subtitleTrack(src);
      if (track) video.append(track);
    }
    if (track) track.track.mode = show ? "showing" : "disabled";
  };

  const pendingTranslations = new Map();
  const savedTranslation = (take, language) => take?.subtitle_translations?.[language];
  const translationKey = (boardId, take, language) => JSON.stringify([boardId, take.id, take.subtitles, language]);
  const requestTakeTranslation = (boardId, take, options, force = false) => {
    const {language} = options;
    const cached = savedTranslation(take, language);
    if (cached && !force) return Promise.resolve(cached);
    const key = translationKey(boardId, take, language);
    if (pendingTranslations.has(key)) return pendingTranslations.get(key);
    const url = `${API}/boards/${boardId}/subtitle-translations`;
    const pending = request("POST", url, {...options, force, take_ids: [take.id]}).then(({tracks}) => {
      const track = tracks[take.id];
      if (!track) throw new Error("This take has no subtitles to translate.");
      (take.subtitle_translations ??= {})[language] = track;
      if (state.board?.id === boardId) {
        const latest = findTake(take.id, take.subtitles);
        if (latest) (latest.subtitle_translations ??= {})[language] = track;
      }
      return track;
    }).finally(() => {
      pendingTranslations.delete(key);
      if (state.board?.id === boardId && !$("editor").hidden) renderPreview();
    });
    pendingTranslations.set(key, pending);
    return pending;
  };

  const {
    releaseVideo,
    clearPendingPosterQueue,
    sceneThumbVideo,
    resolvePosterSrc,
    posterImg,
  } = globalThis.H3StoryboardPosters.createPosterManager({h});
  const bulkTranslations = new Map();
  let refreshFullSubtitles = null;
  const subtitleTakes = () => scenes().map((item) => item.takes.find((take) =>
    take.id === item.in_use && !take.missing && take.subtitles)).filter(Boolean);
  const bulkTranslationKey = (boardId, language) => JSON.stringify([boardId, language]);

  const defaultSubtitleOptions = {
    layout: "bilingual",
    ...(globalThis.H3RichSubtitles?.videoSubtitleOptions() || { style: "classic", size: 100, opacity: 66, karaoke: true }),
  };

  const getRichSubtitleOptions = () => state.board?.subtitle_options || defaultSubtitleOptions;

  const previewOverlay = globalThis.H3RichSubtitles?.createRichSubtitleOverlay
    ? globalThis.H3RichSubtitles.createRichSubtitleOverlay({ avatarApiBase: "/avatar/api", linger: 0 })
    : null;
  const previewCueCache = new Map();
  let previewOverlayBound = { video: null, raf: 0, controller: null, cues: [] };

  const syncPreviewOverlayNow = () => {
    const bound = previewOverlayBound;
    const vid = bound.video;
    if (!previewOverlay || !vid || !vid.isConnected) return;
    const opts = getRichSubtitleOptions();
    const layout = state.showTranslation ? (opts.layout || opts.translation_display || "bilingual") : "original";
    const portrait = (vid.videoHeight || 0) > (vid.videoWidth || 0);
    const buildSig = `${layout}|${opts.bilingual_order || "original_first"}|${Boolean(opts.auto_split)}|${opts.style || "classic"}|${portrait}`;
    if (bound.buildSig !== buildSig || bound.source !== bound.cues) {
      bound.lines = globalThis.H3RichSubtitles.buildStoryboardLines(bound.cues, layout, {
        bilingual_order: opts.bilingual_order,
        auto_split: opts.auto_split,
        style: opts.style,
        portrait,
      });
      bound.source = bound.cues;
      bound.buildSig = buildSig;
    }
    const { lines } = bound;
    previewOverlay.sync({
      container: vid.parentElement,
      visible: Boolean(state.showSubtitles && lines.length),
      time: Number(vid.currentTime) || 0,
      playing: !vid.paused && !vid.ended,
      lines,
      options: opts,
    });
  };

  const applyRichSubtitleOptions = (next) => {
    if (!state.board) return;
    const options = { ...getRichSubtitleOptions(), ...next };
    options.backdrop = options.opacity > 0;
    state.board.subtitle_options = options;
    queueSave("PUT", boardUrl("/subtitle-settings"), "subtitle_options", options);
    syncPreviewOverlayNow();
    if (state.panel === "subtitles") renderInspector();
  };

  const bindPreviewOverlay = (video, take) => {
    if (!previewOverlay) return;
    if (previewOverlayBound.video !== video) {
      previewOverlayBound.controller?.abort();
      if (previewOverlayBound.raf) cancelAnimationFrame(previewOverlayBound.raf);
      previewOverlayBound = { video, raf: 0, controller: null, cues: [] };
      if (!video) {
        previewOverlay.sync({ visible: false });
        return;
      }
      const controller = new AbortController();
      const { signal } = controller;
      previewOverlayBound.controller = controller;
      const tick = () => {
        previewOverlayBound.raf = 0;
        if (!video.isConnected || video.paused || video.ended || signal.aborted) return;
        syncPreviewOverlayNow();
        previewOverlayBound.raf = requestAnimationFrame(tick);
      };
      video.addEventListener("play", () => { if (!previewOverlayBound.raf) tick(); }, { signal });
      for (const ev of ["pause", "ended", "seeked", "timeupdate", "loadedmetadata"]) {
        video.addEventListener(ev, syncPreviewOverlayNow, { signal });
      }
    }
    if (!video || !take || take.missing || !take.subtitles) {
      previewOverlayBound.key = null;
      previewOverlayBound.cues = [];
      previewOverlay.sync({ visible: false });
      return;
    }
    const lang = state.showTranslation ? subtitleLanguage() : "";
    const key = `${state.board?.id}:${take.id}:${take.subtitles}:${lang}:${savedTranslation(take, lang) || ""}`;
    const bound = previewOverlayBound;
    if (bound.key === key) {
      syncPreviewOverlayNow();
      return;
    }
    bound.key = key;
    if (previewCueCache.has(key)) {
      bound.cues = previewCueCache.get(key);
      syncPreviewOverlayNow();
      return;
    }
    bound.cues = [];
    previewOverlay.sync({ visible: false });
    const qs = lang ? `?translation=${encodeURIComponent(lang)}` : "";
    request("GET", boardUrl(`/takes/${take.id}/subtitles.json${qs}`))
      .then((data) => {
        const cues = Array.isArray(data?.cues) ? data.cues : [];
        previewCueCache.set(key, cues);
        if (previewCueCache.size > 32) previewCueCache.delete(previewCueCache.keys().next().value);
        if (previewOverlayBound === bound && bound.key === key) {
          bound.cues = cues;
          syncPreviewOverlayNow();
        }
      })
      .catch(() => {
        if (bound.key === key) bound.key = null;
      });
  };

  const updatePreviewSubtitles = (video, take) => {
    const src = take?.missing ? null : take?.subtitles || null;
    const translated = state.showTranslation && src && savedTranslation(take, subtitleLanguage());
    // When the unified rich canvas overlay is active, keep native <track> disabled to avoid double captions.
    const useNativeTrack = !previewOverlay;
    if (video) setSubtitleTrack(video, translated || src, useNativeTrack && state.showSubtitles);
    bindPreviewOverlay(video, take);
    refreshFullSubtitles?.();
  };

  const syncSubtitleVisibility = (visible) => {
    if (state.showSubtitles === visible) return;
    state.showSubtitles = visible;
    renderPreview();
    if (state.panel === "subtitles") renderInspector();
  };

  const translateScene = async () => {
    const take = shownTake();
    if (!take?.subtitles || take.missing) return;
    const options = translationOptions(), boardId = state.board.id;
    const force = Boolean(savedTranslation(take, options.language));
    const pending = requestTakeTranslation(boardId, take, options, force);
    renderPreview();
    if (state.panel === "subtitles") renderInspector();
    const track = await act(() => pending);
    if (track && !force && state.board?.id === boardId && shownTake()?.id === take.id
        && subtitleLanguage() === options.language) {
      state.showTranslation = true;
      renderPreview();
    }
    if (state.board?.id === boardId && state.panel === "subtitles") renderInspector();
  };

  const translateBoard = async () => {
    const options = translationOptions(), boardId = state.board.id;
    const key = bulkTranslationKey(boardId, options.language);
    if (bulkTranslations.get(key)?.running) return;
    const captioned = subtitleTakes();
    const missing = captioned.filter((take) => !savedTranslation(take, options.language));
    const force = !missing.length;
    const queue = force ? captioned : missing;
    if (!queue.length) return;

    const selected = queue.findIndex((take) => take.id === shownTake()?.id);
    if (selected > 0) queue.unshift(queue.splice(selected, 1)[0]);
    const progress = {running: true, done: 0, total: queue.length, error: ""};
    bulkTranslations.set(key, progress);
    state.showTranslation = true;
    const refresh = () => {
      if (state.board?.id === boardId && !$("editor").hidden) {
        renderPreview();
        if (state.panel === "subtitles") renderInspector();
      }
    };
    refresh();
    const translateNext = async () => {
      while (queue.length) {
        const take = queue.shift();
        const pending = requestTakeTranslation(boardId, take, options, force);
        refresh();
        try {
          await pending;
        } catch (error) {
          progress.error ||= error.message;
        }
        progress.done += 1;
        refresh();
      }
    };
    // Reserve browser connections for individual take requests while the batch runs.
    await Promise.all(Array.from({length: Math.min(4, queue.length)}, translateNext));
    progress.running = false;
    if (!progress.error) bulkTranslations.delete(key);
    refresh();
  };

  const usePreviousEndingFrame = async () => {
    const url = sceneUrl("/use-previous-frame");
    await flush();
    const data = await act(
      () => request("POST", url),
      "Switched to Start fresh with the previous scene's ending frame as First frame.",
    );
    if (data) applyBoard(data);
  };

  // Rebuilt only when the take changes, so playback survives saves and polls.
  const renderPreview = () => {
    const item = scene();
    const take = shownTake();
    const compareTake = state.compareTakeId
      ? item.takes.find((t) => t.id === state.compareTakeId && !t.missing && t.id !== take?.id) || null
      : null;
    if (state.compareTakeId && !compareTake) state.compareTakeId = null;
    const key = compareTake
      ? `compare:${take?.id || ""}:${compareTake.id}`
      : take ? (take.missing ? `missing:${take.id}:${Boolean(take.omitted)}` : take.id)
        : `empty:${item.id}:${item.mode}:${item.flow ? (item.previous_ending || "") : ""}:${item.first_image?.path || ""}:${item.last_image?.path || ""}:${(item.pictures || []).map((p) => p.path).join(",")}:${(item.ref_audios || []).length}:${(item.ref_videos || []).length}`;
    const node = $("preview");
    if (key === state.previewKey) {
      if (!compareTake) updatePreviewSubtitles(node.querySelector("video"), take);
      return;
    }
    state.previewKey = key;
    node.querySelectorAll("video").forEach(releaseVideo);
    if (take && !take.missing && compareTake) {
      updatePreviewSubtitles(null, take);
      const vidA = h("video", {
        src: take.video, poster: resolvePosterSrc(take.poster, take.video) || undefined,
        preload: "metadata", playsInline: true, "aria-label": `Take ${take.number} of scene ${item.number}`,
      });
      const vidB = h("video", {
        src: compareTake.video, poster: resolvePosterSrc(compareTake.poster, compareTake.video) || undefined,
        preload: "metadata", playsInline: true, muted: true, "aria-label": `Take ${compareTake.number} of scene ${item.number}`,
      });
      const scrubber = h("input", {type: "range", min: 0, max: 100, step: 0.05, value: 0, "aria-label": "Synced playhead"});
      const clockLabel = h("span", {className: "mono small muted"}, "0.0s / 0.0s");
      let playing = false;
      let audioSide = "A";
      const playBtn = button("Play both", () => {
        if (playing) {
          vidA.pause(); vidB.pause();
          playing = false; playBtn.textContent = "Play both";
        } else {
          if (Math.abs(vidA.currentTime - vidB.currentTime) > 0.08) vidB.currentTime = vidA.currentTime;
          vidA.play().catch(() => {}); vidB.play().catch(() => {});
          playing = true; playBtn.textContent = "Pause both";
        }
      }, "btn sm primary");
      const audioBtn = button("Audio: Take A", () => {
        audioSide = audioSide === "A" ? "B" : "A";
        vidA.muted = audioSide !== "A";
        vidB.muted = audioSide !== "B";
        audioBtn.textContent = `Audio: Take ${audioSide}`;
      }, "btn sm");
      const pickB = h("select", {"aria-label": "Compare with take", onchange: (event) => {
        state.compareTakeId = event.target.value;
        renderPreview();
        renderTakes();
      }}, item.takes.filter((t) => !t.missing && t.id !== take.id).map((t) =>
        h("option", {value: t.id, selected: t.id === compareTake.id}, `Take ${t.number}`)));
      const syncUi = () => {
        const dur = Math.max(vidA.duration || 0, vidB.duration || 0);
        if (dur > 0) {
          scrubber.max = dur.toFixed(2);
          scrubber.value = Math.min(dur, vidA.currentTime || 0).toFixed(2);
          clockLabel.textContent = `${(vidA.currentTime || 0).toFixed(1)}s / ${dur.toFixed(1)}s`;
        }
      };
      vidA.onloadedmetadata = syncUi;
      vidB.onloadedmetadata = syncUi;
      vidA.ontimeupdate = () => {
        syncUi();
        if (playing && Math.abs(vidA.currentTime - vidB.currentTime) > 0.18) vidB.currentTime = vidA.currentTime;
      };
      vidA.onended = () => { playing = false; vidB.pause(); playBtn.textContent = "Play both"; };
      scrubber.oninput = () => {
        const target = Number(scrubber.value) || 0;
        vidA.currentTime = target;
        vidB.currentTime = Math.min(target, vidB.duration || target);
        syncUi();
      };
      const stepBoth = (delta) => {
        vidA.pause(); vidB.pause();
        playing = false; playBtn.textContent = "Play both";
        const next = Math.max(0, (vidA.currentTime || 0) + delta);
        vidA.currentTime = next;
        vidB.currentTime = Math.min(next, vidB.duration || next);
        syncUi();
      };
      const badgeA = takeBadgeInfo(take);
      const badgeB = takeBadgeInfo(compareTake);
      node.replaceChildren(h("div", {className: "ab-compare"},
        h("div", {className: "ab-compare-grid"},
          h("div", {className: "ab-compare-pane"},
            h("span", {className: "ab-compare-label mono"}, `A · Take ${take.number}${take.id === item.in_use ? " (In use)" : ""}`),
            badgeA.score !== null ? h("span", {
              className: badgeA.level ? `ab-compare-score mono score-level-${badgeA.level}` : "ab-compare-score mono",
            }, `${badgeA.score}${badgeA.label ? ` · ${badgeA.label}` : ""}`) : null,
            vidA),
          h("div", {className: "ab-compare-pane"},
            h("span", {className: "ab-compare-label mono"}, `B · Take ${compareTake.number}${compareTake.id === item.in_use ? " (In use)" : ""}`),
            badgeB.score !== null ? h("span", {
              className: badgeB.level ? `ab-compare-score mono score-level-${badgeB.level}` : "ab-compare-score mono",
            }, `${badgeB.score}${badgeB.label ? ` · ${badgeB.label}` : ""}`) : null,
            vidB)),
        h("div", {className: "ab-compare-controls"},
          playBtn,
          button("‹ 1f", () => stepBoth(-1 / 24), "btn sm", {title: "Step back 1 frame"}),
          button("1f ›", () => stepBoth(1 / 24), "btn sm", {title: "Step forward 1 frame"}),
          scrubber,
          clockLabel,
          audioBtn,
          h("label", {className: "ab-compare-pick small muted"}, "B", pickB),
          button("Exit compare", () => { state.compareTakeId = null; renderPreview(); renderTakes(); }, "btn sm"))));
      return;
    }
    if (take && !take.missing) {
      const previewPoster = resolvePosterSrc(take.poster, take.video);
      const resumeAt = state.pendingSeekTime;
      state.pendingSeekTime = null;
      const video = h("video", {src: take.video, ...(previewPoster ? {poster: previewPoster} : {}),
        preload: previewPoster && resumeAt === null ? "none" : "metadata", controls: true,
        "aria-label": `Take ${take.number} of scene ${item.number}`,
        onplay: () => $("full-video").querySelector("video:not(.standby)")?.pause()});
      if (resumeAt !== null && resumeAt > 0) {
        video.onloadedmetadata = () => {
          if (Number.isFinite(video.duration) && video.duration > 0) {
            video.currentTime = Math.min(resumeAt, Math.max(0, video.duration - 0.05));
          }
        };
      }
      video.textTracks.addEventListener("change", () => {
        if (!node.contains(video)) return;
        const track = video.querySelector("track");
        if (track) syncSubtitleVisibility(track.track.mode === "showing");
      });
      node.replaceChildren(video);
      updatePreviewSubtitles(video, take);
    } else if (!take && item.kind !== "media" && item.flow && item.previous_ending && !item.last_image) {
      updatePreviewSubtitles(null, null);
      node.replaceChildren(h("div", {className: "prev-ending-preview"},
        h("img", {className: "prev-ending-img", src: item.previous_ending, alt: `Ending frame of Scene ${item.number - 1}`,
          onerror: (event) => { event.currentTarget.hidden = true; }}),
        h("div", {className: "prev-ending-overlay"},
          h("strong", {}, `Continues from Scene ${item.number - 1}'s ending`),
          h("span", {className: "small"}, state.boot.gpu
            ? "No take yet. This scene will pick up from the final frames shown behind."
            : "Prepare the prompt here, then generate on the GPU endpoint."),
          button("Use this frame as First frame (Start fresh)", usePreviousEndingFrame, "btn sm",
            {title: "Switch this scene to Start fresh and attach Scene N-1's ending frame as First frame"}))));
    } else if (!take && item.kind !== "media") {
      updatePreviewSubtitles(null, null);
      node.replaceChildren(renderConditioningPreview(item));
    } else {
      updatePreviewSubtitles(null, null);
      node.replaceChildren(h("div", {className: "empty"},
        h("strong", {}, take
          ? (take.omitted ? "Take kept on source server" : "This take is missing from disk")
          : item.kind === "media" ? "Not prepared yet" : "No take yet"),
        h("span", {}, take?.omitted
          ? "Imported without takes to skip transfer. Generate a new take here, or import back to keep existing takes."
          : item.kind === "media"
            ? "Choose a video, set In, Out and Fit, then press Prepare clip."
            : state.boot.gpu ? "Finish the scene, then generate it." : "Prepare it here, then generate it on the GPU endpoint.")));
    }
  };

  const EFFECTIVE_MODE_INFO = {
    T2VA: ["T2VA", "Generate directly from the prompt"],
    I2VA: ["I2VA", "Start from the supplied first frame"],
    FL2VA: ["FL2VA", "Connect the supplied first and last frames"],
    L2VA: ["L2VA", "Continue previous scene toward the target last frame"],
    Ref2VA: ["Ref2VA", "Preserve supplied identities, references, and voices"],
    MEDIA: ["Media", "Play the chosen video clip as-is"],
  };
  const effectiveModeInfo = (item) => {
    const code = item.effective_mode
      || (item.kind === "media" ? "MEDIA"
        : item.mode === "Reference media" ? "Ref2VA"
          : item.mode === "First / last frame"
            ? (item.flow ? "L2VA" : (item.first_image && item.last_image ? "FL2VA" : item.last_image ? "L2VA" : "I2VA"))
            : "T2VA");
    return EFFECTIVE_MODE_INFO[code] || [code, item.runs_as || ""];
  };

  const renderConditioningPreview = (item) => {
    const [modeCode, modeDesc] = effectiveModeInfo(item);
    const visuals = [];
    if (item.mode === "Reference media") {
      (item.pictures || []).slice(0, 6).forEach((pic) => {
        visuals.push(h("figure", {className: "cond-card"},
          h("img", {src: pic.thumb || pic.url, alt: pic.tag || pic.name, loading: "lazy"}),
          h("figcaption", {className: "mono"}, pic.tag || pic.name)));
      });
    } else if (item.mode === "First / last frame") {
      if (item.flow && item.previous_ending) {
        visuals.push(h("figure", {className: "cond-card"},
          h("img", {src: item.previous_ending, alt: `Scene ${item.number - 1} ending`}),
          h("figcaption", {className: "mono"}, `Scene ${item.number - 1} ending`)));
      } else if (item.first_image) {
        visuals.push(h("figure", {className: "cond-card"},
          h("img", {src: item.first_image.thumb || item.first_image.url, alt: "First frame"}),
          h("figcaption", {className: "mono"}, "First frame")));
      }
      if (item.last_image) {
        visuals.push(h("figure", {className: "cond-card"},
          h("img", {src: item.last_image.thumb || item.last_image.url, alt: "Last frame"}),
          h("figcaption", {className: "mono"}, "Last frame")));
      }
    }
    const audios = (item.ref_audios || []).slice(0, 2);
    const missingMedia = (item.mode === "First / last frame" && !visuals.length)
      || (item.mode === "Reference media" && !visuals.length && !audios.length && !(item.ref_videos || []).length);
    return h("div", {className: "cond-preview"},
      h("div", {className: "cond-preview-head"},
        h("span", {className: "cond-mode-pill mono"}, modeCode),
        h("span", {className: "small"}, modeDesc)),
      visuals.length
        ? h("div", {className: `cond-grid count-${Math.min(visuals.length, 3)}`}, visuals)
        : h("div", {className: "empty"},
          h("strong", {}, "No take yet"),
          h("span", {}, missingMedia
            ? `Attach conditioning media for ${modeCode} in the Media tab before generating.`
            : (state.boot.gpu ? "Review the prompt and generate this scene when ready." : "Prepare it here, then generate on the GPU endpoint."))),
      audios.length ? h("div", {className: "cond-audios"}, audios.map((aud, i) => h("div", {className: "cond-audio-pill"},
        h("span", {className: "mono"}, `<Audio ${i + 1}> ${aud.name}`),
        h("audio", {src: aud.url, controls: true, preload: "none"})))) : null,
      missingMedia ? button("Open Media tab", () => {
        state.inspectorTab = "media";
        renderInspector();
      }, "btn sm quiet") : null);
  };

  const activeGenerate = () => (state.run?.active && state.run.kind === "generate" ? state.run : null);
  const generateSceneLabel = (item) => item.takes.length ? "Generate another take" : "Generate this scene";
  const generateSceneDisabled = (item) => Boolean(state.run?.active) || item.issues.length > 0 || Boolean(item.backend_routing?.blocked);
  const generateSceneButton = (item, id) => state.boot.gpu && button(generateSceneLabel(item),
    () => startGeneration({action: "scene", scene_id: item.id}), "btn primary",
    {disabled: generateSceneDisabled(item), id});
  const generateWithH3Button = (item) => state.boot.gpu && button("Generate with H3 settings",
    () => startGeneration({action: "scene_h3_settings", scene_id: item.id}), "btn",
    {disabled: generateSceneDisabled(item), id: "inspector-generate-h3",
      title: "Generate one take using the settings last saved in MiniMax H3"});

  const syncInspectorGenerate = () => {
    const item = scene();
    const prepare = $("prepare-scene");
    if (prepare && item.kind === "media") {
      prepare.disabled = item.issues.length > 0 || Boolean(state.run?.active) || item.state === "done";
    }
    const generate = $("inspector-generate-scene");
    if (!generate) return;
    generate.disabled = generateSceneDisabled(item);
    const generateWithH3 = $("inspector-generate-h3");
    if (generateWithH3) generateWithH3.disabled = generate.disabled;
    const label = generateSceneLabel(item);
    if (generate.textContent !== label) generate.textContent = label;
  };

  const takeMetaLabel = (take) => {
    if (take.omitted) return "Not transferred";
    if (take.source === "upload") return "Uploaded";
    if (take.source === "library") return "Media";
    if (take.source === "h3_edit") return "H3 edit";
    const engineTag = take.backend === "tela" ? "⚡ Tela · " : take.backend === "comfyui" ? "🧩 ComfyUI · " : "";
    if (take.h3_settings) return `${engineTag}H3 settings · #${take.seed}`;
    if (take.seed !== undefined && take.seed !== null) return `${engineTag}#${take.seed}`;
    return engineTag.replace(/ · $/, "");
  };

  const takeBadgeInfo = (take) => {
    const doneReview = take?.review?.status === "done" ? take.review : null;
    const rawScore = doneReview ? (doneReview.score ?? doneReview.fit) : null;
    const numeric = rawScore === null || rawScore === undefined || rawScore === "" ? null : Number(rawScore);
    const score = Number.isFinite(numeric) ? numeric : null;
    const pending = score === null && take?.review?.status === "pending";
    const level = score !== null ? scoreLevel(score) : "";
    const label = doneReview?.score_label || doneReview?.label || "";
    return {score, pending, level, label};
  };

  const isImportedTake = (take) => ["upload", "library", "h3_edit"].includes(take?.source);
  const isTakeUnscored = (take) => Boolean(
    take && !take.missing && !isImportedTake(take) && take.review?.status !== "done" && take.review?.status !== "pending",
  );
  const isTakePendingScore = (take) => Boolean(take && !take.missing && !isImportedTake(take) && take.review?.status === "pending");

  const sceneScoreCounts = (item) => {
    if (!item || item.kind === "media") return {unscored: 0, pending: 0, total: 0};
    let unscored = 0;
    let pending = 0;
    let total = 0;
    for (const take of item.takes || []) {
      if (take.missing || isImportedTake(take)) continue;
      total += 1;
      if (isTakeUnscored(take)) unscored += 1;
      else if (isTakePendingScore(take)) pending += 1;
    }
    return {unscored, pending, total};
  };

  const boardInUseScoreSummary = () => {
    let unscored = 0;
    let pending = 0;
    let total = 0;
    let scoreSum = 0;
    let scoredCount = 0;
    for (const item of scenes()) {
      if (item.kind === "media") continue;
      const inUse = (item.takes || []).find((take) => take.id === item.in_use);
      if (!inUse || inUse.missing || isImportedTake(inUse)) continue;
      total += 1;
      const info = takeBadgeInfo(inUse);
      if (info.score !== null) {
        scoreSum += info.score;
        scoredCount += 1;
      } else if (info.pending) {
        pending += 1;
      } else {
        unscored += 1;
      }
    }
    return {
      unscored,
      pending,
      total,
      scoredCount,
      avgScore: scoredCount > 0 ? Math.round(scoreSum / scoredCount) : null,
    };
  };

  const scheduleReviewPoll = () => {
    clearTimeout(state.reviewTimer);
    state.reviewTimer = null;
    const anyPendingReview = (state.board?.scenes || []).some((s) => (s.takes || []).some((t) => t.review?.status === "pending"));
    // A take's score arrives after its run; look again until every pending score finishes.
    if (anyPendingReview && !activeGenerate()) {
      state.reviewTimer = setTimeout(() => refreshBoard().catch(() => {}), 4000);
    }
  };

  const batchScoreTakes = async (scope) => {
    if (state.batchScoreBusy) return;
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const url = scope === "scene"
      ? `${API}/boards/${boardId}/scenes/${sceneId}/score-takes`
      : `${API}/boards/${boardId}/score-takes`;
    state.batchScoreBusy = scope;
    if ($("take-row")) renderTakes();
    if ($("strip-actions")) renderStripActions();
    try {
      await flush();
      if (state.board?.id !== boardId) return;
      const data = await request("POST", url, {writer: writerSettings()});
      if (state.board?.id !== boardId) return;
      state.batchScoreBusy = null;
      applyBoard(data, {keepInspector: true});
      const scheduled = Number(data.scheduled || 0);
      const pending = Number(data.pending || 0);
      const already = Number(data.already_scored || 0);
      if (scheduled > 0) {
        toast(scope === "scene"
          ? `Scoring ${scheduled} take${scheduled === 1 ? "" : "s"} in this scene…`
          : `Scoring ${scheduled} in-use take${scheduled === 1 ? "" : "s"} in the background…`);
      } else if (pending > 0) {
        toast(`Scoring already in progress for ${pending} take${pending === 1 ? "" : "s"}.`);
      } else if (already > 0) {
        toast(scope === "scene" ? "All available takes in this scene are already scored." : "All in-use takes are already scored.");
      } else {
        toast("No unscored takes available to score.", true);
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      if (state.board?.id === boardId) {
        state.batchScoreBusy = null;
        if ($("take-row")) renderTakes();
        if ($("strip-actions")) renderStripActions();
      }
    }
  };

  const renderTakeToolbar = (item, busy) => {
    const scoreCounts = sceneScoreCounts(item);
    const sceneScoreBusy = state.batchScoreBusy === "scene";
    const scoreLabel = sceneScoreBusy
      ? "Scoring takes…"
      : scoreCounts.unscored > 0
        ? `Score unscored takes (${scoreCounts.unscored})`
        : scoreCounts.pending > 0
          ? `Scoring takes (${scoreCounts.pending})…`
          : "All takes scored";
    return h("div", {className: "take-toolbar"},
      h("div", {className: "take-toolbar-head"},
        h("strong", {className: "small"}, item.takes.length ? `Takes (${item.takes.length})` : "No takes yet"),
        !item.takes.length ? h("span", {className: "small muted"},
          "Generate, upload an edited clip, or pick one from Media.") : null),
      h("div", {className: "chips"},
        scoreCounts.total > 0 ? button(scoreLabel, () => batchScoreTakes("scene"), "btn sm", {
          id: "score-scene-takes",
          disabled: Boolean(state.batchScoreBusy) || scoreCounts.unscored === 0,
          title: "Score every unscored take in this scene in the background with Gemini Decision",
        }) : null,
        h("div", {className: "take-import-group"},
          h("select", {
            id: "manual-take-fit",
            className: "take-fit-select",
            "aria-label": "Imported take fit",
            title: "How uploaded or Media clips fit the storyboard canvas",
            disabled: busy,
            onchange: (event) => { state.manualTakeFit = event.target.value; },
          }, [
            h("option", {value: "resize", selected: state.manualTakeFit === "resize"}, "Fit: Resize"),
            h("option", {value: "crop", selected: state.manualTakeFit === "crop"}, "Fit: Crop"),
          ]),
          button(state.addingTake ? "Adding take…" : "Upload take", async () => {
            const [file] = await pickFiles("video/*", false);
            if (file) uploadTake(file);
          }, "btn sm", {id: "upload-take", disabled: busy, title: "Upload an edited or external video clip as a new take"}),
          state.boot?.h3_edit && button("H3 edits", openH3Edits, "btn sm", {
            id: "h3-edits-take", disabled: busy, title: "Preview and add results from MiniMax H3 for this scene",
          }),
          (state.boot?.library || projectMediaForKind("video").length > 0) && button("From Media",
            () => openLibrary(libraryTake, "video", "Add as new take", {defaultSource: state.boot?.library ? "global" : "project"}),
            "btn sm", {id: "library-take", disabled: busy, title: "Choose a video from Media as a new take"}))));
  };

  const renderTakeOriginMeta = (item, shown, busy) => {
    if (!shown) return [];
    if (isImportedTake(shown)) {
      const origin = shown.source === "library" ? "From Media" : takeMetaLabel(shown);
      const dur = shown.duration !== undefined && shown.duration !== null ? ` · ${seconds(shown.duration)}` : "";
      const nodes = [h("span", {className: "take-meta", title: shown.source_name || ""}, `${origin}${dur}`)];
      if (item.flow && !shown.missing && (shown.frames === undefined || shown.frames > item.overlap)) {
        nodes.push(h("label", {className: "check-label",
          title: "Drop the first overlap frames when joining or playing the full video, like a generated continuing take"},
          h("input", {type: "checkbox", checked: Boolean(shown.prefix_frames),
            disabled: busy,
            onchange: (event) => toggleTakeOverlap(shown, event.target.checked)}),
          `Skip ${item.overlap}-frame overlap`));
      }
      return nodes;
    }
    if (shown.seed !== undefined && shown.seed !== null) {
      return [h("span", {className: "take-meta mono"},
        `Seed ${shown.seed}`,
        button("Use seed", () => useSeed(shown.seed), "btn sm",
          {title: "Set this scene's seed to this take's seed"}))];
    }
    return [];
  };

  const renderTakes = () => {
    const item = scene();
    if (item.kind === "media") {
      const shown = shownTake();
      const statusText = item.state === "done"
        ? "Prepared: fitted to the storyboard, as it will play in the full video."
        : item.takes.length
          ? "In, Out, Fit or the storyboard size changed since it was prepared. Press Prepare again in the inspector."
          : "Choose a video, adjust In / Out and Fit, then press Prepare clip in the inspector.";
      const notes = [h("span", {className: "small muted"}, statusText)];
      if (shown?.subtitle_error) notes.push(h("span", {className: "small muted"}, shown.subtitle_error));
      $("take-row").replaceChildren(...notes);
      $("take-confirm").replaceChildren();
      $("take-review").replaceChildren();
      state.takeReviewKey = null;
      $("takes-panel").hidden = false;
      syncInspectorGenerate();
      scheduleReviewPoll();
      return;
    }
    const busy = Boolean(state.run?.active || state.addingTake);
    const toolbar = renderTakeToolbar(item, busy);
    const shown = shownTake();
    const cards = item.takes.map((take) => {
      const selected = shown?.id === take.id;
      const inUse = take.id === item.in_use;
      const thumbSrc = take.poster || item.thumb;
      const thumbVideo = take.missing ? null : take.video;
      const badge = takeBadgeInfo(take);
      const pillClass = badge.level ? `take-score-pill mono score-level-${badge.level}` : "take-score-pill mono";
      const pillTitle = badge.label
        ? `Gemini Decision score: ${badge.score} (${badge.label})`
        : `Gemini Decision score: ${badge.score}`;
      return h("button", {
        type: "button",
        className: "take-card",
        "aria-pressed": String(selected),
        onclick: () => {
          const currentVideo = document.querySelector?.("#preview video");
          if (currentVideo && Number.isFinite(currentVideo.currentTime) && currentVideo.currentTime > 0) {
            state.pendingSeekTime = currentVideo.currentTime;
          }
          state.previewTake = take.id;
          if (state.compareTakeId === take.id) state.compareTakeId = null;
          state.question = null;
          state.deletingTake = null;
          renderPreview();
          renderTakes();
        },
      },
      h("span", {className: "take-card-thumb"},
        thumbSrc ? posterImg(thumbSrc, thumbVideo, {alt: "", loading: "lazy"}) : null,
        inUse ? h("span", {className: "take-in-use"}, "In use") : null,
        badge.score !== null
          ? h("span", {className: pillClass, title: pillTitle}, String(badge.score))
          : badge.pending
            ? h("span", {className: "take-score-pill mono", title: "Scoring take in the background…"}, "…")
            : null),
      h("span", {className: "take-card-meta"},
        h("strong", {}, `Take ${take.number}`),
        h("span", {className: "mono small muted"}, takeMetaLabel(take))));
    });
    const chips = cards;
    const row = [];
    if (shown?.subtitle_error) row.push(h("span", {className: "small muted"}, shown.subtitle_error));
    const openReviewTab = () => {
      state.panel = null;
      state.inspectorTab = "review";
      if ($("topbar")) renderTopbar();
      if ($("inspector")) renderInspector();
    };
    const playableTakes = item.takes.filter((t) => !t.missing);
    const choices = [];
    if (shown && !shown.missing && playableTakes.length >= 2) {
      const comparing = Boolean(state.compareTakeId);
      choices.push(button(comparing ? "Exit compare" : "Compare A/B", () => {
        if (state.compareTakeId) {
          state.compareTakeId = null;
        } else {
          const other = playableTakes.find((t) => t.id !== shown.id);
          state.compareTakeId = other ? other.id : null;
        }
        renderPreview();
        renderTakes();
      }, comparing ? "btn sm quiet" : "btn sm", {id: "compare-takes-btn", title: "Compare two takes side by side with synced playback"}));
    }
    if (shown && !shown.missing && state.boot?.h3_edit) {
      choices.push(button("Edit in H3", () => sendTakeToH3(item, shown), "btn sm", {
        id: "edit-take-in-h3", disabled: busy || state.openingH3Edit,
        title: "Replace the MiniMax H3 prompt and reference media with a new draft using this take as Video 1",
      }));
    }
    if (shown && !shown.missing && state.boot?.remake) {
      choices.push(button("Remake", () => sendTakeToRemake(item, shown), "btn sm",
        {id: "remake-take", disabled: busy,
          title: "Create a new Remake project with this take as the original and open it"}));
      choices.push(button("Edit in Vidu S3", () => sendTakeToRemake(item, shown, "Vidu S3"), "btn sm",
        {id: "vidu-s3-edit-take", disabled: busy,
          title: "Open this take in Remake with Vidu S3-Editing (0–2 raw reference images, no keyframe repainting)"}));
    }
    choices.push(button("Avatar scene", () => sendSceneToAvatar(item), "btn sm quiet",
      {id: "avatar-scene-btn", disabled: busy,
        title: "Animate this scene's cast portrait + audio in Vidu S3 Avatar and import the take back"}));
    if (shown && !shown.missing) {
      choices.push(button("Inspect review →", openReviewTab, "btn sm quiet",
        {id: "inspect-take-review", title: "Open the Review & Score tab in the right inspector"}));
    }
    if (shown && shown.id === item.in_use && !shown.missing) {
      const isApproved = Boolean(item.approved && item.approved_take === shown.id);
      choices.push(button(isApproved ? "✓ Approved (Unlock)" : "Approve take", () => toggleApproveTake(shown),
        isApproved ? "btn sm approved-btn" : "btn sm", {
          id: "approve-take-btn",
          disabled: busy,
          title: isApproved
            ? "Unlock this approved take so it can be replaced"
            : "Mark this take as editorially approved and protect it from accidental replacement (shortcut: A)",
        }));
    }
    if (shown && shown.id === item.in_use && item.state === "outdated" && !shown.missing) {
      const blockedByPrev = item.flow && item.previous_done === false;
      choices.push(button("Mark up to date", () => markTakeCurrent(shown), "btn sm", {
        id: "mark-take-current",
        disabled: busy || blockedByPrev,
        title: blockedByPrev
          ? `Scene ${item.number - 1} isn't done yet. Mark or generate it first.`
          : "Keep this take as rendered for the scene's current settings and inputs",
      }));
    }
    if (shown && shown.id !== item.in_use) {
      choices.push(button("Use this take", useTake, "btn quiet"));
      choices.push(button("Delete take", () => { state.deletingTake = shown.id; renderTakes(); }, "btn sm danger",
        {disabled: Boolean(state.run?.active),
          title: state.run?.active ? "Wait for the current run to finish." : "Delete this take for good"}));
    }
    const review = shown?.review;
    if (review?.status === "pending") {
      row.push(h("span", {className: "small muted"}, "Scoring this take…"));
    } else if (review?.status === "done") {
      row.push(...decisionScoreChips(review, {chipClass: "review-chip", includeTags: false, includeBreakdown: false}));
    } else if (review?.status === "failed") {
      row.push(h("span", {className: "small muted", title: review.error || ""}, "Auto score failed."));
    }
    scheduleReviewPoll();
    row.push(...renderTakeOriginMeta(item, shown, Boolean(state.run?.active)));
    $("take-row").replaceChildren(...[
      toolbar,
      chips.length ? h("div", {className: "take-chips"}, chips) : null,
      row.length || choices.length ? h("div", {className: "take-detail"}, row, h("div", {className: "grow"}), choices) : null,
    ].filter(Boolean));
    const doomed = shown?.id === state.deletingTake && shown.id !== item.in_use ? shown : null;
    $("take-confirm").replaceChildren(...(state.question ? [h("div", {className: "confirm", role: "alertdialog", "aria-label": "Switch takes"},
      h("p", {}, state.question),
      state.boot.gpu && button("Switch and regenerate them", () => confirmTake(true), "btn primary"),
      button("Switch, regenerate later", () => confirmTake(false)),
      button("Cancel", () => { state.question = null; renderTakes(); }),
    )] : doomed ? [h("div", {className: "confirm", role: "alertdialog", "aria-label": "Delete take"},
      h("p", {}, deleteQuestion(doomed)),
      button("Delete permanently", () => deleteTake(doomed), "btn danger"),
      button("Cancel", () => { state.deletingTake = null; renderTakes(); }),
    )] : []));
    $("take-review").replaceChildren();
    if (!state.panel && $("inspector") && state.inspectorTab === "review") {
      const nextReviewKey = takeReviewRenderKey(item, shown);
      if (nextReviewKey !== state.takeReviewKey) {
        state.takeReviewKey = nextReviewKey;
        renderInspector();
      } else {
        syncInspectorReviewBadge(shown);
      }
    } else {
      state.takeReviewKey = null;
      syncInspectorReviewBadge(shown);
    }
    $("takes-panel").hidden = !$("take-row").children.length && !$("take-confirm").children.length && !$("take-review").children.length;
  };

  const selectedReviewModel = () => {
    const models = state.boot?.writer?.gemini_models || [];
    if (state.reviewModel && models.includes(state.reviewModel)) return state.reviewModel;
    const saved = writerSettings().gemini_prompt_model;
    if (saved && models.includes(saved)) return saved;
    return state.boot?.writer?.gemini_default || models[0] || "";
  };

  const applyTakeFinetunedPrompt = async (item, finetuned) => {
    if (!finetuned) return;
    state.previousPrompts.set(item.id, item.prompt);
    edit("prompt", finetuned);
    if (scene().id === item.id && !state.panel) renderInspector();
    await flush();
    toast(`Finetuned prompt applied to Scene ${item.number}. Generate another take or click Undo rewrite.`);
  };

  const runTakeReview = async (item, take, kind) => {
    if (state.reviewBusy.get(take.id)) return;
    const boardId = state.board.id;
    const advice = (state.reviewAdvice.get(take.id) || "").trim();
    const url = `${API}/boards/${boardId}/scenes/${item.id}/takes/${take.id}/${kind}`;
    const body = kind === "review"
      ? {advice, model: selectedReviewModel(), writer: writerSettings()}
      : {advice, writer: writerSettings()};
    state.reviewBusy.set(take.id, kind);
    state.reviewError.delete(take.id);
    renderTakes();
    try {
      const data = await request("POST", url, body);
      state.reviewBusy.delete(take.id);
      if (state.board?.id === boardId) {
        applyBoard(data, {keepInspector: true});
      }
      toast(kind === "review" ? `Take ${take.number} reviewed by Gemini.` : `Take ${take.number} scored by Gemini Decision.`);
    } catch (error) {
      state.reviewBusy.delete(take.id);
      state.reviewError.set(take.id, error.message);
      toast(error.message, true);
      if (state.board?.id === boardId) renderTakes();
    }
  };

  const takeReviewRenderKey = (item, shown) => {
    if (!shown || shown.missing || item.kind === "media") return `empty:${item.id}:${item.takes?.length || 0}`;
    const busy = state.reviewBusy.get(shown.id) || "";
    const err = state.reviewError.get(shown.id) || "";
    const llm = shown.llm_review || null;
    const rev = shown.review || null;
    return JSON.stringify([
      item.id, shown.id, shown.number, shown.ref_count || 0,
      busy, err, selectedReviewModel(),
      rev?.status || "", rev?.score ?? rev?.fit ?? "", rev?.error || "",
      llm?.finished || 0, llm?.finetuned_prompt?.length || 0,
    ]);
  };

  const syncInspectorReviewBadge = (shown) => {
    const badgeNode = $("inspector-review-badge");
    if (!badgeNode) return;
    const badge = takeBadgeInfo(shown && !shown.missing ? shown : null);
    if (badge.score !== null) {
      badgeNode.hidden = false;
      badgeNode.textContent = String(badge.score);
      badgeNode.className = badge.level ? `inspector-tab-badge mono score-level-${badge.level}` : "inspector-tab-badge mono";
    } else if (badge.pending) {
      badgeNode.hidden = false;
      badgeNode.textContent = "…";
      badgeNode.className = "inspector-tab-badge mono";
    } else {
      badgeNode.hidden = true;
      badgeNode.textContent = "";
    }
  };

  const takeGenerationSettings = (item, take) => {
    const url = boardUrl(`/scenes/${item.id}/takes/${take.id}/generation-settings`);
    const status = h("div", {className: "small muted", role: "status"});
    const settings = h("pre", {className: "take-generation-settings", hidden: true});
    let requested = false;
    return h("details", {ontoggle: async (event) => {
      if (!event.currentTarget.open || requested) return;
      requested = true;
      status.textContent = "Loading generation settings…";
      try {
        const data = await request("GET", url);
        settings.textContent = data.settings || "";
        settings.hidden = !data.settings;
        status.textContent = data.settings ? "" : "No generation settings were saved for this take.";
      } catch (error) {
        requested = false;
        status.textContent = error.message;
      }
    }},
    h("summary", {}, "Generation settings"),
    h("div", {className: "details-body"}, status, settings));
  };

  const buildTakeReviewNodes = (item, shown) => {
    if (!shown || shown.missing || item.kind === "media") {
      return [h("div", {className: "review-tab-empty"},
        item.takes?.length
          ? "This take is not available on disk to score or review."
          : "Generate or add a take to inspect Gemini Decision scores, radar dimensions, and prompt review.")];
    }
    const busy = state.reviewBusy.get(shown.id) || "";
    const err = state.reviewError.get(shown.id) || "";
    const llm = shown.llm_review || null;
    const model = selectedReviewModel();
    const review = shown.review;

    const nodes = [];
    if (review?.status === "pending") {
      nodes.push(h("div", {className: "small muted", role: "status"}, `Scoring Take ${shown.number} with Gemini Decision in the background…`));
    } else if (review?.status === "done") {
      const radar = decisionScoreRadar?.(review, {chipClass: "review-chip", includeTags: true, includeHeadline: true}) || null;
      if (radar) nodes.push(radar);
      else nodes.push(h("div", {className: "chips"}, ...decisionScoreChips(review, {chipClass: "review-chip", includeTags: true, includeBreakdown: true})));
    } else if (review?.status === "failed") {
      nodes.push(h("div", {className: "warning", role: "status"}, review.error || "Auto score failed."));
    }

    const models = state.boot?.writer?.gemini_models || [];
    const modelSelect = h("select", {
      "aria-label": "Gemini review model",
      onchange: (event) => {
        state.reviewModel = event.target.value;
        stored.set("h3-storyboard-review-model", state.reviewModel);
      },
    }, models.map((name) => h("option", {value: name, selected: name === model}, name)));

    const adviceInput = h("textarea", {
      className: "take-review-advice",
      rows: 2,
      value: state.reviewAdvice.get(shown.id) || "",
      placeholder: "Optional advice or fixes to focus on (sent to both Gemini review and Gemini Decision scoring)…",
      oninput: (event) => state.reviewAdvice.set(shown.id, event.target.value),
    });

    const refs = Number(shown.ref_count || 0);
    const hint = refs
      ? `Uses Take ${shown.number}, its prompt, ${refs} reference${refs === 1 ? "" : "s"}, and optional advice.`
      : `Uses Take ${shown.number}, its prompt, and optional advice.`;

    const llmCard = llm ? h("div", {className: "take-llm-card"}, llmReviewNodes(llm, {
      chipClass: "review-chip",
      headClass: "take-review-head",
      rowClass: "chips",
      listClass: "take-llm-list",
      issueListClass: "take-llm-list take-llm-issues",
      promptClass: "take-llm-prompt",
      primaryBtnClass: "btn primary sm",
      secondaryBtnClass: "btn sm",
      onApply: (text) => applyTakeFinetunedPrompt(item, text),
      onCopy: (text) => copyToClipboard(text, toast),
    })) : null;

    nodes.push(h("div", {className: "take-review-box"},
      h("div", {className: "take-review-head"},
        h("div", {className: "chips"},
          h("strong", {className: "small"}, `Review & score Take ${shown.number}`),
          h("span", {className: "review-chip", title: "Only Gemini natively inspects both generated video and audio"}, "Gemini · video + audio")),
        h("label", {className: "take-review-model"}, "Model", modelSelect)),
      adviceInput,
      h("div", {className: "chips"},
        button(busy === "review" ? "Reviewing…" : "Review & finetune prompt", () => runTakeReview(item, shown, "review"), "btn primary sm", {disabled: Boolean(busy)}),
        button(busy === "score" ? "Scoring…" : "Score take", () => runTakeReview(item, shown, "score"), "btn sm", {disabled: Boolean(busy)}),
        h("span", {className: "small muted"}, hint)),
      busy ? h("p", {className: "small muted", role: "status"},
        busy === "review" ? `Uploading Take ${shown.number} and references to ${model}…` : `Scoring Take ${shown.number} with Gemini Decision…`) : null,
      err ? h("div", {className: "warning", role: "status"}, err) : null,
      llmCard,
    ));
    nodes.push(takeGenerationSettings(item, shown));
    return nodes;
  };

  const deleteQuestion = (take) => {
    const later = take.continued_by;
    const scenesNote = later.length
      ? ` Scene ${later.join(" and ")} ${later.length === 1 ? "was" : "were"} made from it, and will stay out of date until regenerated.`
      : "";
    return `Delete take ${take.number} for good? Its video can't be recovered.${scenesNote}`;
  };

  const useSeed = (seed) => {
    edit("seed", seed);
    const input = $("scene-seed");
    if (input) input.value = String(seed);
    toast(`Scene seed set to ${seed}.`);
  };

  const addManualTake = async (sceneId, boardId, work) => {
    state.addingTake = true;
    renderTakes();
    let data;
    try {
      await flush();
      if (state.board?.id !== boardId) return;
      data = await act(work);
    } finally {
      state.addingTake = false;
    }
    if (!data || state.board?.id !== boardId) {
      if (state.board?.id === boardId) renderTakes();
      return;
    }
    if (state.sceneId === sceneId && data.take_id) {
      state.previewTake = data.take_id;
      state.question = null;
      state.deletingTake = null;
    }
    applyBoard(data, {keepInspector: true});
    const addedScene = data.scenes.find((item) => item.id === sceneId);
    const addedTake = addedScene?.takes.find((take) => take.id === data.take_id);
    const label = addedTake ? `Take ${addedTake.number}` : "new take";
    toast(addedScene?.in_use === data.take_id
      ? `Added ${label} and set it in use.`
      : `Added ${label}. Click Use this take to switch to it.`);
  };
  const uploadTake = async (file, fit = state.manualTakeFit) => {
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const form = new FormData();
    form.append("file", file);
    if (fit) form.append("fit", fit);
    toast("Uploading and preparing take…");
    await addManualTake(sceneId, boardId, () => request("POST", `${API}/boards/${boardId}/scenes/${sceneId}/takes`, form, {form: true}));
  };
  const libraryTake = async (source, scope = "global", fit = state.manualTakeFit) => {
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const body = {source, ...(scope === "project" ? {scope} : {}), ...(fit ? {fit} : {})};
    toast("Preparing take from Media…");
    await addManualTake(sceneId, boardId, () => request("PUT", `${API}/boards/${boardId}/scenes/${sceneId}/takes`, body));
  };
  const sendTakeToRemake = async (item, take, mode = null) => {
    const body = mode ? {mode} : {};
    const data = await act(() => request("POST", `${API}/boards/${state.board.id}/scenes/${item.id}/takes/${take.id}/send-to-remake`, body));
    if (!data) return;
    openStudio("Remake", "", () => window.open(data.url || "/remake/", "_blank"));
  };
  const sendSceneToAvatar = async (item) => {
    const data = await act(() => request("POST", `${API}/boards/${state.board.id}/scenes/${item.id}/send-to-avatar`, {}));
    if (!data) return;
    openStudio("Avatar", "", () => window.open(data.url || "/avatar/", "_blank"));
  };
  const sendTakeToH3 = async (item, take) => {
    if (state.openingH3Edit) return;
    const boardId = state.board.id;
    state.openingH3Edit = true;
    renderTakes();
    try {
      await flush();
      if (state.board?.id !== boardId || state.sceneId !== item.id) return;
      const data = await act(() => request("POST", `${API}/boards/${boardId}/scenes/${item.id}/takes/${take.id}/edit-in-h3`));
      if (data && state.board?.id === boardId && state.sceneId === item.id) {
        openStudio("Video", "MiniMax H3", () => window.location.assign(data.url), data.url);
      }
    } finally {
      state.openingH3Edit = false;
      if (state.board) renderTakes();
    }
  };
  const openH3Edits = async () => {
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const url = sceneUrl("/h3-edits");
    const data = await act(() => request("GET", url));
    if (!data || state.board?.id !== boardId || state.sceneId !== sceneId) return;
    const dialog = $("h3-edits");
    if (dialog.open) return;
    const header = h("div", {className: "library-bar"},
      h("strong", {}, "H3 edits"), button("Close", () => dialog.close()));
    if (data.videos.length) {
      let selected = data.videos[0];
      const preview = h("video", {src: selected.url, controls: true, preload: "metadata",
        style: "width: 100%; max-height: 50vh", "aria-label": "Selected H3 edit"});
      const options = h("select", {onchange: (event) => {
        selected = data.videos.find((video) => video.id === event.target.value);
        preview.src = selected.url;
      }}, data.videos.map((video, index) => h("option", {value: video.id}, `Video ${index + 1} · ${video.name}`)));
      const add = button("Add as new take", () => {
        dialog.close();
        toast("Preparing H3 edit…");
        addManualTake(sceneId, boardId, () => request("POST", url, {result_id: selected.id}));
      }, "btn primary");
      dialog.replaceChildren(header, h("label", {className: "field"}, "Edited video", options), preview, add);
    } else {
      dialog.replaceChildren(header, h("p", {className: "small muted"},
        "No H3 edits yet. Choose Edit in H3 on a take, then generate a video."));
    }
    dialog.showModal();
  };
  const toggleTakeOverlap = async (take, trimOverlap) => {
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const data = await act(() => request("PATCH", `${API}/boards/${boardId}/scenes/${sceneId}/takes/${take.id}`,
      {trim_overlap: trimOverlap}));
    if (data && state.board?.id === boardId) applyBoard(data, {keepInspector: true});
  };

  const markTakeCurrent = async (take) => {
    const boardId = state.board.id;
    const sceneId = state.sceneId;
    const data = await act(
      () => request("POST", `${API}/boards/${boardId}/scenes/${sceneId}/takes/${take.id}/mark-current`),
      `Marked take ${take.number} up to date.`,
    );
    if (data && state.board?.id === boardId) applyBoard(data, {keepInspector: true});
  };

  const deleteTake = async (take) => {
    state.deletingTake = null;
    const data = await act(
      () => request("DELETE", sceneUrl(`/takes/${take.id}`)),
      `Deleted take ${take.number}.`,
    );
    if (!data) return;
    state.previewTake = null;
    state.question = null;
    applyBoard(data, {keepInspector: true});
  };

  const toggleApproveTake = async (take) => {
    if (!take) return;
    const item = scene();
    const isApproved = Boolean(item.approved && item.approved_take === take.id);
    const data = await act(
      () => request("POST", sceneUrl("/approve"), {take_id: isApproved ? null : take.id}),
      isApproved ? "Take approval unlocked." : `Approved Take ${take.number} for Scene ${item.number}.`,
    );
    if (data) applyBoard(data, {keepInspector: true});
  };

  const useTake = async () => {
    const item = scene();
    const take = shownTake();
    if (!take || take.id === item.in_use) return;
    if (item.approved && !state.question) {
      state.question = `Scene ${item.number}'s current take is approved. Unlock and switch to Take ${take.number}?`;
      renderTakes();
      return;
    }
    const data = await act(() => request("POST", sceneUrl("/use-take"), {take_id: take.id}));
    if (!data) return;
    state.question = data.question ? `Use this take for scene ${scene().number}? ${data.question}` : null;
    if (!data.question) state.previewTake = null;
    applyBoard(data, {keepInspector: true});
  };
  const confirmTake = async (regenerate) => {
    const take = shownTake();
    const sceneId = state.sceneId;
    state.question = null;
    if (regenerate) {
      await startGeneration({action: "switch", scene_id: sceneId, take_id: take.id});
      state.previewTake = null;
      return;
    }
    const data = await act(() => request("POST", sceneUrl("/use-take"), {take_id: take.id, confirmed: true}),
      "Take in use changed. The scenes that continue from it are out of date.");
    state.previewTake = null;
    if (data) applyBoard(data, {keepInspector: true});
  };

  const stateClass = (item) => (item.state_label === "Needs input" ? "state-needs" : `state-${item.state}`);
  const statePrefix = (item, isRunning) => {
    if (isRunning) return "● ";
    if (item.state === "done") return "✓ ";
    if (item.state === "outdated") return "↻ ";
    if (item.state_label === "Needs input") return "! ";
    return "○ ";
  };
  const stateBadge = (item, isRunning, extraClass = "") => h("span", {className: `${stateClass(item)} ${extraClass}`.trim()},
    `${statePrefix(item, isRunning)}${isRunning ? "Generating" : item.state_label}`);

  const toggleSceneLink = async (item) => {
    const url = `${API}/boards/${state.board.id}/scenes/${item.id}`;
    await flush();
    const data = await act(() => request("PATCH", url, {link: item.flow ? "cut" : "flow"}));
    if (data) applyBoard(data, {keepInspector: item.id !== state.sceneId});
  };

  const formatTimecode = (sec) => {
    const total = Math.max(0, Math.round(Number(sec || 0)));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  };

  const sceneModeShort = (item) => {
    if (item.kind === "media") return "Clip";
    if (item.mode === "Reference media") {
      const n = (item.cast?.length || 0) + (item.ref_images?.length || 0);
      return n ? `Ref · ${n}` : "Ref";
    }
    if (item.mode === "First / last frame") return item.flow ? "Last" : "Frames";
    return "Text";
  };

  const flowAffectedByMove = (list, fromIndex, toIndex) => {
    const next = list.slice();
    const [moved] = next.splice(fromIndex, 1);
    next.splice(toIndex, 0, moved);
    const affected = new Set();
    for (let i = 0; i < next.length; i += 1) {
      const cur = next[i];
      const prev = i > 0 ? next[i - 1] : null;
      const oldIdx = list.indexOf(cur);
      const oldPrev = oldIdx > 0 ? list[oldIdx - 1] : null;
      if (cur.state === "done" && cur.link === "flow" && cur.kind !== "media" && prev?.id !== oldPrev?.id) {
        affected.add(cur.id);
        for (let j = i + 1; j < next.length; j += 1) {
          if (next[j].link !== "flow" || next[j].kind === "media") break;
          if (next[j].state === "done") affected.add(next[j].id);
        }
      }
    }
    return affected.size;
  };

  const executeSceneMove = async (fromId, offset) => {
    state.pendingMove = null;
    await flush();
    const data = await act(() => request("POST", `${API}/boards/${state.board.id}/scenes/${fromId}/move`, {offset}));
    if (data) applyBoard(data, {keepInspector: true});
  };

  const dropSceneOn = async (targetSceneId, insertAfter = false) => {
    const fromId = state.dragSceneId;
    state.dragSceneId = null;
    if (!fromId || fromId === targetSceneId) return;
    const list = scenes();
    const fromIndex = list.findIndex((item) => item.id === fromId);
    const rawTo = list.findIndex((item) => item.id === targetSceneId);
    if (fromIndex < 0 || rawTo < 0) return;
    let toIndex = insertAfter ? rawTo + 1 : rawTo;
    if (fromIndex < toIndex) toIndex -= 1;
    toIndex = Math.max(0, Math.min(list.length - 1, toIndex));
    if (fromIndex === toIndex) return;
    const affectedCount = flowAffectedByMove(list, fromIndex, toIndex);
    if (affectedCount > 0) {
      state.pendingMove = {
        fromId,
        offset: toIndex - fromIndex,
        fromNumber: list[fromIndex].number,
        toNumber: toIndex + 1,
        affectedCount,
      };
      renderStage();
      return;
    }
    await executeSceneMove(fromId, toIndex - fromIndex);
  };

  const VIDEO_ICON = "M5 5h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2zM10 9l5 3-5 3z";
  const LINK_FLOW_ICON = "M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71 M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71";
  const LINK_CUT_ICON = "M6 6m-2.5 0a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0 M6 18m-2.5 0a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0 M20 4L8.12 15.88 M14.47 14.48L20 20";
  const LINK_CLIP_ICON = "M4 6h16v12H4z M8 6v12 M16 6v12";

  const renderStrip = () => {
    state.stripKey = computeStripKey();
    $("strip-heading").textContent = `Timeline · ${scenes().length} scenes`;
    const ruler = $("filmstrip-ruler");
    if (ruler) {
      const list = scenes();
      ruler.hidden = list.length < 2;
      ruler.replaceChildren(...list.map((sc) => {
        const weight = Math.max(1, Number(sc.added_seconds || sc.seconds || 5));
        const stateCls = sc.id === state.sceneId
          ? "is-current"
          : sc.state === "done"
            ? "is-done"
            : sc.state === "outdated"
              ? "is-outdated"
              : sc.state_label === "Needs input" ? "is-needs" : "";
        return h("span", {
          className: `filmstrip-ruler-seg ${stateCls}`.trim(),
          style: `flex: ${weight} 1 0`,
          title: `Scene ${sc.number} · ${sc.title || "Untitled scene"} (${sc.seconds}s)`,
        });
      }));
    }
    const scorePill = $("board-score-pill");
    if (scorePill) {
      const summary = boardInUseScoreSummary();
      if (summary.avgScore !== null) {
        const lvl = scoreLevel(summary.avgScore);
        scorePill.hidden = false;
        scorePill.className = lvl ? `board-score-pill mono score-level-${lvl}` : "board-score-pill mono";
        scorePill.replaceChildren(
          "Board avg ",
          h("strong", {}, String(summary.avgScore)),
          ` · ${summary.scoredCount}/${summary.total} scored${summary.pending ? ` (${summary.pending} scoring…)` : ""}`,
        );
      } else if (summary.pending > 0) {
        scorePill.hidden = false;
        scorePill.className = "board-score-pill mono";
        scorePill.textContent = `Scoring ${summary.pending} in-use take${summary.pending === 1 ? "" : "s"}…`;
      } else {
        scorePill.hidden = true;
      }
    }
    const running = activeGenerate()?.scene_id;
    const items = [];
    scenes().forEach((item, index) => {
      if (index > 0 && item.kind === "media") {
        items.push(h("span", {className: "link-toggle cut", title: `Scene ${item.number} plays a video, so it always starts fresh.`,
          "aria-label": `Transition to scene ${item.number}: fresh start, a video from Media.`},
          icon(LINK_CLIP_ICON),
          h("span", {className: "link-pill-text"}, "CLIP")));
      } else if (index > 0) {
        items.push(h("button", {
          type: "button",
          className: `link-toggle ${item.flow ? "flow" : "cut"}`,
          title: item.flow
            ? `Scene ${item.number} continues scene ${item.number - 1}. Click to start fresh (cut).`
            : `Scene ${item.number} starts fresh (cut). Click to continue scene ${item.number - 1}.`,
          "aria-label": item.flow
            ? `Transition to scene ${item.number}: continues scene ${item.number - 1}. Click to switch to fresh start.`
            : `Transition to scene ${item.number}: fresh start. Click to switch to continue scene ${item.number - 1}.`,
          onclick: () => toggleSceneLink(item),
        }, icon(item.flow ? LINK_FLOW_ICON : LINK_CUT_ICON), h("span", {className: "link-pill-text"}, item.flow ? "CONT" : "CUT")));
      }
      const thumb = (item.thumb ? posterImg(item.thumb, sceneThumbVideo(item), {
        className: "thumb", alt: "", decoding: "async",
        loading: item.id === state.sceneId ? "eager" : "lazy",
      }) : null) || h("span", {className: "thumb"});
      thumb.draggable = false;
      const isRunning = item.id === running;
      const durationText = item.flow
        ? `${item.seconds}s (+${Number(item.added_seconds.toFixed(1))}s)`
        : `${item.seconds}s`;
      const tcText = item.start_seconds !== undefined && item.end_seconds !== undefined
        ? `${formatTimecode(item.start_seconds)}–${formatTimecode(item.end_seconds)}`
        : "";
      const inUseTake = item.kind === "media" ? null : (item.takes || []).find((take) => take.id === item.in_use) || null;
      const activeTakeForSub = (item.takes || []).find((take) => take.id === item.in_use && !take.missing) || null;
      const subSrc = activeTakeForSub?.subtitle_source;
      const subHasTr = Boolean(activeTakeForSub?.subtitles && savedTranslation(activeTakeForSub, subtitleLanguage()));
      const subBadgeText = subSrc === "aligned" ? (subHasTr ? "CC·T" : "CC")
        : subSrc === "manual" ? (subHasTr ? "CC·E" : "CC")
        : subSrc === "prompt" ? "CC~" : "";
      const subBadgeTitle = subSrc === "aligned"
        ? (subHasTr ? "Word-aligned subtitles + translation ready" : "Word-aligned subtitles")
        : subSrc === "manual" ? "Edited subtitles"
        : subSrc === "prompt" ? "Prompt-estimated subtitles (not yet audio-aligned)" : "";
      const badge = takeBadgeInfo(inUseTake && !inUseTake.missing ? inUseTake : null);
      const scoreBadgeClass = badge.level ? `thumb-score mono score-level-${badge.level}` : "thumb-score mono";
      const scoreBadgeTitle = badge.label
        ? `In-use take score: ${badge.score} (${badge.label})`
        : `In-use take score: ${badge.score}`;
      const thumbWrap = h("span", {className: "thumb-wrap"},
        thumb,
        h("span", {className: "thumb-num mono"}, String(item.number).padStart(2, "0")),
        badge.score !== null
          ? h("span", {className: scoreBadgeClass, title: scoreBadgeTitle}, String(badge.score))
          : badge.pending
            ? h("span", {className: "thumb-score mono", title: "Scoring in-use take in the background…"}, "…")
            : null,
        h("span", {className: "thumb-dur mono"}, durationText));
      const clearDropHighlight = () => {
        card.classList.remove("drag-over", "drag-over-before", "drag-over-after");
      };
      const card = h("button", {
        type: "button", className: "frame", draggable: true,
        "aria-current": String(item.id === state.sceneId), "data-scene": item.id,
        "aria-label": `Scene ${item.number}, ${item.title}, ${item.seconds} seconds, ${item.state_label}${badge.score !== null ? `, score ${badge.score}` : ""}. ${item.summary}`,
        onclick: () => select(item.id),
        ondragstart: (event) => {
          state.dragSceneId = item.id;
          state.dragInsertAfter = false;
          if (event.dataTransfer) event.dataTransfer.effectAllowed = "move";
        },
        ondragover: (event) => {
          if (!state.dragSceneId || state.dragSceneId === item.id) return;
          event.preventDefault();
          const rect = card.getBoundingClientRect?.();
          const after = rect ? event.clientX >= rect.left + rect.width / 2 : false;
          state.dragInsertAfter = after;
          card.classList.add("drag-over");
          card.classList.toggle("drag-over-after", after);
          card.classList.toggle("drag-over-before", !after);
        },
        ondragleave: clearDropHighlight,
        ondrop: (event) => {
          event.preventDefault();
          clearDropHighlight();
          dropSceneOn(item.id, state.dragInsertAfter);
        },
        ondragend: () => {
          state.dragSceneId = null;
          state.dragInsertAfter = false;
          document.querySelectorAll("#strip .frame").forEach((node) =>
            node.classList.remove("drag-over", "drag-over-before", "drag-over-after"));
        },
      }, thumbWrap,
      isRunning ? h("span", {className: "bar"}, h("i")) : null,
      h("span", {className: "frame-title-row"},
        h("span", {className: "title"}, item.title || "Untitled scene"),
        tcText ? h("span", {className: "frame-tc mono", title: `Timeline range ${tcText}`}, tcText) : null),
      h("span", {className: "meta"},
        stateBadge(item, isRunning),
        h("span", {className: "frame-meta-right"},
          subBadgeText ? h("span", {className: `thumb-sub mono ${subSrc}`, title: subBadgeTitle}, subBadgeText) : null,
          h("span", {className: "frame-mode-pill small muted"}, sceneModeShort(item)))));
      items.push(card);
    });
    items.push(h("div", {className: "filmstrip-add"},
      button([icon("M12 5v14M5 12h14"), "Add scene"], () => addScene(), "add-frame"),
      button([icon(VIDEO_ICON), "Add video from Media"], () => addScene(null, "media"), "add-frame",
        {title: "A scene that plays a video from Media; the next scene can continue it"})));
    $("strip").replaceChildren(...items);
  };

  const revealSelectedFrame = () => {
    const strip = $("strip");
    const selected = strip.querySelector('[aria-current="true"]');
    if (!selected || !strip.clientWidth) return;
    const viewport = strip.getBoundingClientRect();
    const card = selected.getBoundingClientRect();
    if (card.left < viewport.left) strip.scrollLeft += card.left - viewport.left;
    else if (card.right > viewport.right) strip.scrollLeft += card.right - viewport.right;
  };

  const renderStripActions = () => {
    const run = state.run;
    const busy = run?.active;
    const generating = activeGenerate();
    const pending = state.board.pending;
    const actions = [];
    if (state.boot.gpu) {
      if (generating) {
        actions.push(button("Interrupt", interrupt, "btn danger sm"));
        if ((state.board.queue?.length || 0) > 1 || pending > 1) {
          const stoppingAfter = Boolean(run.stop_after_current);
          actions.push(button(
            stoppingAfter ? "Stopping after this scene…" : "Stop after this scene",
            stopAfterScene,
            "btn sm",
            {id: "stop-after-scene", disabled: stoppingAfter, title: "Finish the currently running scene and pause the rest of the queue"},
          ));
        }
      } else {
        actions.push(button(pending ? `Generate all remaining scenes (${pending})` : "All scenes are done",
          () => startGeneration({action: "remaining"}), "btn primary sm", {disabled: !pending || busy}));
      }
      actions.push(h("span", {className: "strip-sep", "aria-hidden": "true"}));
    }
    const boardScores = boardInUseScoreSummary();
    const boardScoreBusy = state.batchScoreBusy === "board";
    const boardScoreLabel = boardScoreBusy
      ? "Scoring in-use takes…"
      : boardScores.unscored > 0
        ? `Score in-use takes (${boardScores.unscored})`
        : boardScores.pending > 0
          ? `Scoring in-use (${boardScores.pending})…`
          : boardScores.total > 0
            ? "In-use takes scored"
            : "Score in-use takes";
    actions.push(
      button(boardScoreLabel, () => batchScoreTakes("board"), "btn sm", {
        id: "score-board-takes",
        disabled: Boolean(state.batchScoreBusy) || boardScores.unscored === 0,
        title: "Score every unscored in-use generated take across this storyboard with Gemini Decision",
      }),
    );
    if (busy && run.kind === "subtitles") {
      actions.push(button("Interrupt subtitles", interrupt, "btn danger sm"));
    }
    actions.push(
      h("span", {className: "strip-sep", "aria-hidden": "true"}),
      button("Export to Media", exportToMedia, "btn sm", {disabled: busy}),
      h("label", {className: "check-label"},
        h("input", {type: "checkbox", checked: state.includeOutdated,
          onchange: (event) => { state.includeOutdated = event.target.checked; }}),
        "Include out-of-date scenes"),
    );
    if (busy) {
      actions.push(h("div", {className: "run-status", role: "status", id: "run-status"}, run.status));
    }
    actions.push(
      button(state.compactTimeline ? "Expand timeline" : "Compact timeline", toggleCompactTimeline, "btn sm", {
        id: "toggle-compact-timeline",
        title: "Switch between compact and expanded filmstrip height",
      }),
    );
    $("strip-actions").replaceChildren(...actions);
  };

  const closeFullVideo = () => {
    const root = $("full-video");
    const videos = root.querySelectorAll("video");
    refreshFullSubtitles = null;
    root.replaceChildren();
    videos.forEach(releaseVideo);
  };

  const playFullVideo = async () => {
    if (!state.includeOutdated && hasUnsavedChanges()) {
      const boardId = state.board.id;
      if (!(await ensureSaved("play full video"))) return;
      if (state.board.id !== boardId || $("editor").hidden) return;
    }
    const playlist = [];
    const playlistScenes = [];
    for (const item of scenes()) {
      const take = item.takes.find((take) => take.id === item.in_use);
      if (!take) return toast(`Scene ${item.number} has no take yet.`, true);
      if (item.state === "outdated" && !state.includeOutdated) {
        return toast(`Scene ${item.number} is outdated. Regenerate it or include out-of-date scenes.`, true);
      }
      if (take.missing) {
        return toast(
          take.omitted
            ? `Scene ${item.number}'s take wasn't transferred to this server.`
            : `Scene ${item.number}'s take is missing from disk.`,
          true,
        );
      }
      playlist.push(take);
      playlistScenes.push(item);
    }
    closeFullVideo();
    // Preload the next take and seek past its overlap before the handoff.
    let active = h("video", {preload: "auto", playsInline: true});
    let standby = h("video", {preload: "auto", playsInline: true, className: "standby"});
    const videos = [active, standby];
    const takesByVideo = new Map();
    let index = 0;
    let playSeq = 0;
    const position = h("span", {className: "small muted", role: "status"});
    const totalTimelineSec = playlistScenes.reduce((sum, s) => sum + Math.max(0.5, Number(s.added_seconds || s.seconds || 0)), 0);
    const prevBtn = button("← Prev", () => jumpToScene(Math.max(0, index - 1)), "btn sm");
    const nextBtn = button("Next →", () => jumpToScene(Math.min(playlist.length - 1, index + 1)), "btn sm");
    const clockNode = h("span", {className: "mono small muted"}, `0:00 / ${formatTimecode(totalTimelineSec)}`);
    const segments = playlistScenes.map((item, idx) => h("button", {
      type: "button",
      className: "full-timeline-seg",
      style: `flex: ${Math.max(0.5, Number(item.added_seconds || item.seconds || 1))} 1 0`,
      title: `Jump to Scene ${item.number} · ${item.title || "Untitled scene"}`,
      "aria-current": String(idx === 0),
      onclick: () => jumpToScene(idx),
    }, h("span", {className: "mono"}, String(item.number))));
    const updateTimelineUi = () => {
      segments.forEach((seg, idx) => seg.setAttribute("aria-current", String(idx === index)));
      prevBtn.disabled = index <= 0;
      nextBtn.disabled = index >= playlist.length - 1;
      const curScene = playlistScenes[index];
      const curTake = playlist[index];
      const inClip = Math.max(0, (active.currentTime || 0) - (curTake?.preview_start || 0));
      const elapsed = Number(curScene?.start_seconds || 0) + inClip;
      clockNode.textContent = `${formatTimecode(elapsed)} / ${formatTimecode(totalTimelineSec)}`;
    };
    const updateSubtitles = (video) => {
      const take = takesByVideo.get(video);
      const source = (take && findTake(take.id)) || take;
      const translated = state.showTranslation && savedTranslation(source, subtitleLanguage());
      setSubtitleTrack(video, translated || source?.subtitles || null, state.showSubtitles);
    };
    const loadClip = (video, take) => {
      takesByVideo.set(video, take);
      if (!take) {
        updateSubtitles(video);
        video.onloadedmetadata = null;
        video.onseeking = null;
        video.onseeked = null;
        releaseVideo(video);
        return;
      }
      video.onloadedmetadata = () => {
        if (take.preview_start && (video.currentTime || 0) < take.preview_start - 0.01) {
          video.currentTime = take.preview_start;
        }
      };
      video.onseeking = () => {
        if (take.preview_start && video.currentTime < take.preview_start - 0.01) {
          video.currentTime = take.preview_start;
        }
      };
      video.onseeked = null;
      video.src = take.video;
      updateSubtitles(video);
    };
    const startWhenReady = (video, take, seq) => {
      const triggerPlay = () => {
        if (seq !== playSeq || video !== active || !video.isConnected) return;
        video.play().catch(() => {
          if (seq === playSeq && video === active && video.isConnected && video.error) {
            position.textContent = `Scene ${index + 1} could not be played.`;
          }
        });
      };
      const startAt = Number(take?.preview_start || 0);
      if (!startAt) {
        triggerPlay();
        return;
      }
      if ((video.readyState || 0) >= 1) {
        if ((video.currentTime || 0) < startAt - 0.01) {
          video.onseeked = () => { video.onseeked = null; triggerPlay(); };
          video.currentTime = startAt;
        } else {
          triggerPlay();
        }
        return;
      }
      video.onloadedmetadata = () => {
        if (seq !== playSeq || video !== active || !video.isConnected) return;
        if ((video.currentTime || 0) < startAt - 0.01) {
          video.onseeked = () => { video.onseeked = null; triggerPlay(); };
          video.currentTime = startAt;
        } else {
          triggerPlay();
        }
      };
    };
    const playScene = () => {
      const seq = ++playSeq;
      const current = active;
      current.classList.remove("standby");
      current.controls = true;
      current.setAttribute("aria-label", `Storyboard scene ${index + 1}`);
      standby.classList.add("standby");
      standby.controls = false;
      position.textContent = `Scene ${index + 1} of ${playlist.length}`;
      updateTimelineUi();
      startWhenReady(current, playlist[index], seq);
      loadClip(standby, playlist[index + 1]);
    };
    const jumpToScene = (targetIndex) => {
      if (targetIndex < 0 || targetIndex >= playlist.length) return;
      const prevMuted = active.muted;
      const prevVol = active.volume;
      const prevRate = active.playbackRate;
      active.pause();
      // Reuse already-preloaded standby video when stepping forward by one scene.
      if (targetIndex === index + 1 && takesByVideo.get(standby)?.id === playlist[targetIndex]?.id && standby.src) {
        index = targetIndex;
        [active, standby] = [standby, active];
      } else {
        index = targetIndex;
        loadClip(active, playlist[index]);
      }
      active.muted = prevMuted;
      active.volume = prevVol;
      active.playbackRate = prevRate;
      playScene();
    };
    for (const video of videos) {
      if (document.fullscreenEnabled) video.controlsList?.add("nofullscreen");
      video.disablePictureInPicture = true;
      video.onplay = () => {
        if (video.isConnected) $("preview").querySelector("video")?.pause();
      };
      video.ontimeupdate = () => {
        if (video === active && video.isConnected) updateTimelineUi();
      };
      video.onerror = () => {
        if (video === active && video.isConnected) position.textContent = `Scene ${index + 1} could not be played.`;
      };
      video.onended = () => {
        if (video !== active || !video.isConnected || index + 1 === playlist.length) return;
        index += 1;
        [active, standby] = [standby, active];
        active.muted = video.muted;
        active.volume = video.volume;
        active.playbackRate = video.playbackRate;
        playScene();
      };
      video.textTracks.addEventListener("change", () => {
        if (video !== active || !video.isConnected) return;
        const track = video.querySelector("track");
        if (!track) return;
        syncSubtitleVisibility(track.track.mode === "showing");
      });
    }
    const fullscreen = button("Fullscreen", () => {
      const change = document.fullscreenElement === panel
        ? document.exitFullscreen() : panel.requestFullscreen();
      change.catch(() => toast("Couldn't change fullscreen mode.", true));
    }, "btn sm");
    const hasAnySubs = playlist.some((t) => t.subtitles);
    const hasAnyTrans = playlist.some((t) => savedTranslation(t, subtitleLanguage()));
    const fullShowSubsInput = hasAnySubs ? h("input", {
      type: "checkbox",
      checked: state.showSubtitles,
      onchange: (event) => syncSubtitleVisibility(event.target.checked),
    }) : null;
    const fullShowSubs = fullShowSubsInput ? h("label", {className: "check-label small"}, fullShowSubsInput, "Subtitles") : null;
    const fullShowTransInput = hasAnyTrans ? h("input", {
      type: "checkbox",
      checked: state.showSubtitles && state.showTranslation,
      disabled: !state.showSubtitles,
      onchange: (event) => {
        state.showTranslation = event.target.checked;
        renderPreview();
        if (state.panel === "subtitles") renderInspector();
      },
    }) : null;
    const fullShowTrans = fullShowTransInput ? h("label", {className: "check-label small"}, fullShowTransInput, subtitleLanguage()) : null;
    const panel = h("div", {className: "full-video-panel", onfullscreenchange: () => {
      const expanded = document.fullscreenElement === panel;
      fullscreen.textContent = expanded ? "Exit fullscreen" : "Fullscreen";
    }},
      h("div", {className: "full-video-head"},
        h("strong", {className: "small"}, "Full storyboard preview"), position, h("div", {className: "grow"}),
        fullShowSubs,
        fullShowTrans,
        button("Render seamless preview", joinPreview, "btn sm",
          {disabled: Boolean(state.run?.active), title: "Render a single joined MP4 preview with exact overlap blends and audio crossfades"}),
        document.fullscreenEnabled && fullscreen,
        button("Close", closeFullVideo, "btn sm")),
      h("div", {className: "full-video-viewport"}, videos),
      h("div", {className: "full-timeline-bar", role: "group", "aria-label": "Scene navigation"},
        prevBtn,
        h("div", {className: "full-timeline-track"}, segments),
        nextBtn,
        clockNode));
    $("full-video").replaceChildren(panel);
    refreshFullSubtitles = () => {
      if (fullShowSubsInput) fullShowSubsInput.checked = state.showSubtitles;
      if (fullShowTransInput) {
        fullShowTransInput.checked = state.showSubtitles && state.showTranslation;
        fullShowTransInput.disabled = !state.showSubtitles;
      }
      videos.forEach(updateSubtitles);
    };
    loadClip(active, playlist[0]);
    playScene();
  };

  const showJoinedVideo = (run) => {
    closeFullVideo();
    const video = h("video", {
      src: run.result_url,
      controls: true,
      preload: "metadata",
      "aria-label": "Full video",
      onplay: () => $("preview").querySelector("video")?.pause(),
    });
    if (run.subtitles_url) {
      setSubtitleTrack(video, run.subtitles_url, state.showSubtitles);
      video.textTracks.addEventListener("change", () => {
        if (!video.isConnected) return;
        const track = video.querySelector("track");
        if (track) syncSubtitleVisibility(track.track.mode === "showing");
      });
      refreshFullSubtitles = () => setSubtitleTrack(video, run.subtitles_url, state.showSubtitles);
    }
    $("full-video").replaceChildren(h("div", {className: "full-video-panel"},
      h("div", {className: "full-video-head"},
        h("strong", {className: "small"}, "Full storyboard video"),
        h("span", {className: "small muted"}, "Continuing scenes drop their repeated opening; fresh starts cut."),
        h("div", {className: "grow"}),
        run.subtitles_url && h("a", {className: "btn sm", href: run.subtitles_url,
          download: `${state.board.name || "storyboard"}.vtt`}, "Download subtitles"),
        h("a", {className: "btn sm", href: run.result_url, download: `${state.board.name || "storyboard"}.mp4`}, "Download"),
        button("Close", closeFullVideo, "btn sm")),
      video));
  };

  const INSPECTOR_MIN_WIDTH = 340;
  const INSPECTOR_MAX_WIDTH = 760;
  const INSPECTOR_DEFAULT_WIDTH = 460;
  const clampInspectorWidth = (px) => {
    const workarea = document.querySelector?.(".workarea");
    const winW = typeof window !== "undefined" ? (window.innerWidth || 1280) : 1280;
    const avail = workarea?.clientWidth || winW;
    const maxW = Math.min(INSPECTOR_MAX_WIDTH, Math.max(440, Math.floor(avail * 0.62)));
    return Math.min(maxW, Math.max(INSPECTOR_MIN_WIDTH, Math.round(Number(px) || INSPECTOR_DEFAULT_WIDTH)));
  };
  const syncInspectorWidthUi = () => {
    const width = clampInspectorWidth(state.inspectorWidth);
    state.inspectorWidth = width;
    const tier = width >= 560 ? "Wide" : width < 420 ? "Compact" : "Balanced";
    const activePreset = width >= 560 ? "wide" : width < 420 ? "compact" : "balanced";
    const pinLabel = $("sb-inspector-pin-label");
    if (pinLabel) pinLabel.textContent = `Inspector · ${tier}`;
    const readout = $("sb-inspector-width-readout");
    if (readout) readout.textContent = `${width}px`;
    const resizer = $("inspector-resizer");
    if (resizer?.setAttribute) resizer.setAttribute("aria-valuenow", String(width));
    const presets = $("sb-inspector-width-presets");
    if (presets?.querySelectorAll) {
      for (const btn of presets.querySelectorAll("button[data-width-preset]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.widthPreset === activePreset));
      }
    }
  };
  const setInspectorWidth = (px, {save = true} = {}) => {
    state.inspectorWidth = clampInspectorWidth(px);
    if (save) persistent.set("h3-storyboard-inspector-width", String(state.inspectorWidth));
    applyLayoutPrefs();
  };
  const applyLayoutPrefs = () => {
    const filmstrip = document.querySelector?.(".filmstrip");
    if (filmstrip) filmstrip.classList.toggle("is-compact", Boolean(state.compactTimeline));
    const workarea = document.querySelector?.(".workarea");
    const width = clampInspectorWidth(state.inspectorWidth);
    state.inspectorWidth = width;
    if (workarea) {
      workarea.style.setProperty("--inspector-width", `${width}px`);
      workarea.classList.toggle("is-focus-prompt", state.focusMode === "prompt" && !state.panel);
      workarea.classList.toggle("is-cinema", state.focusMode === "cinema" && !state.panel);
    }
    syncInspectorWidthUi();
  };
  const toggleCompactTimeline = () => {
    state.compactTimeline = !state.compactTimeline;
    persistent.set("h3-storyboard-timeline-compact", String(state.compactTimeline));
    applyLayoutPrefs();
    renderStripActions();
    queueFit();
  };
  const toggleFocusMode = (mode) => {
    state.focusMode = state.focusMode === mode ? null : mode;
    applyLayoutPrefs();
    renderStage();
    renderInspector();
    queueFit();
  };
  const initInspectorResizer = () => {
    const resizer = $("inspector-resizer");
    if (!resizer || resizer.dataset.bound) return;
    resizer.dataset.bound = "true";
    let drag = null;
    resizer.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      drag = {startX: event.clientX, startW: state.inspectorWidth};
      resizer.classList.add("is-dragging");
      document.querySelector?.(".workarea")?.classList.add("is-resizing");
      if (resizer.setPointerCapture) resizer.setPointerCapture(event.pointerId);
    });
    resizer.addEventListener("pointermove", (event) => {
      if (!drag) return;
      setInspectorWidth(drag.startW + (drag.startX - event.clientX), {save: false});
    });
    const finishResize = (event) => {
      if (!drag) return;
      drag = null;
      resizer.classList.remove("is-dragging");
      document.querySelector?.(".workarea")?.classList.remove("is-resizing");
      if (resizer.hasPointerCapture?.(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
      setInspectorWidth(state.inspectorWidth, {save: true});
    };
    resizer.addEventListener("pointerup", finishResize);
    resizer.addEventListener("pointercancel", finishResize);
    resizer.addEventListener("dblclick", (event) => {
      event.preventDefault();
      setInspectorWidth(INSPECTOR_DEFAULT_WIDTH, {save: true});
    });
    resizer.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") { setInspectorWidth(state.inspectorWidth + 24); event.preventDefault(); }
      else if (event.key === "ArrowRight") { setInspectorWidth(state.inspectorWidth - 24); event.preventDefault(); }
      else if (event.key === "Home") { setInspectorWidth(360); event.preventDefault(); }
      else if (event.key === "End") { setInspectorWidth(660); event.preventDefault(); }
    });
  };

  // Moving between scenes -------------------------------------------------
  const select = (sceneId) => {
    if (sceneId === state.sceneId && !state.panel) return;
    const insp = $("inspector");
    if (insp && state.sceneId && !state.panel) state.sceneScrollPos.set(state.sceneId, insp.scrollTop);
    flush();
    state.sceneId = sceneId;
    resetSceneViewState();
    state.panel = null;
    clearPanelState();
    const actions = $("scene-actions");
    if (actions) actions.open = false;
    stored.set("h3-storyboard-scene", sceneId);
    document.querySelectorAll("#strip .frame").forEach((frame) => {
      frame.setAttribute("aria-current", String(frame.dataset.scene === sceneId));
    });
    renderTopbar();
    renderStage();
    renderInspector();
    if (insp) insp.scrollTop = state.sceneScrollPos.get(sceneId) || 0;
    revealSelectedFrame();
  };
  const playBoundary = (index) => {
    const list = scenes();
    if (index <= 0 || index >= list.length) return;
    const prev = list[index - 1];
    const curr = list[index];
    const prevTake = (prev.takes || []).find((t) => t.id === prev.in_use && !t.missing);
    const currTake = (curr.takes || []).find((t) => t.id === (state.previewTake ?? curr.in_use) && !t.missing);
    if (!prevTake?.video || !currTake?.video) {
      toast(`Need active video takes on both Scene ${prev.number} and Scene ${curr.number} to preview the transition.`, true);
      return;
    }
    closeFullVideo();
    const status = h("span", {className: "mono small muted"},
      `Boundary: Scene ${prev.number} → Scene ${curr.number} (${curr.flow ? `Flow · ${curr.overlap}f overlap` : "Fresh cut"})`);
    const vPrev = h("video", {src: prevTake.video, preload: "auto", controls: true, playsInline: true});
    const vCurr = h("video", {src: currTake.video, preload: "auto", controls: true, playsInline: true, hidden: true});
    const currStart = curr.flow ? Number(currTake.preview_start || 0) : 0;
    const startPlayback = () => {
      vCurr.pause();
      vCurr.hidden = true;
      vPrev.hidden = false;
      const beginPrev = () => {
        const dur = Number.isFinite(vPrev.duration) ? vPrev.duration : 0;
        vPrev.currentTime = Math.max(0, dur - 2.0);
        vPrev.play().catch(() => {});
      };
      if (vPrev.readyState >= 1) beginPrev();
      else vPrev.onloadedmetadata = beginPrev;
    };
    vPrev.onended = () => {
      vPrev.hidden = true;
      vCurr.hidden = false;
      const beginCurr = () => {
        vCurr.currentTime = currStart;
        vCurr.play().catch(() => {});
      };
      if (vCurr.readyState >= 1) beginCurr();
      else vCurr.onloadedmetadata = beginCurr;
    };
    vCurr.ontimeupdate = () => {
      if (vCurr.currentTime >= currStart + 2.2) vCurr.pause();
    };
    $("full-video").replaceChildren(h("div", {className: "full-video", id: "boundary-player"},
      h("div", {className: "row"},
        status,
        h("div", {className: "chips"},
          button("Replay boundary", startPlayback, "btn sm quiet"),
          button("Close", closeFullVideo, "btn sm"))),
      vPrev, vCurr));
    startPlayback();
  };

  const stepTake = (offset) => {
    const item = scene();
    const takes = item.takes || [];
    if (takes.length < 2) return;
    const currentId = state.previewTake ?? item.in_use;
    const idx = Math.max(0, takes.findIndex((t) => t.id === currentId));
    const next = takes[(idx + offset + takes.length) % takes.length];
    if (!next) return;
    state.previewTake = next.id === item.in_use ? null : next.id;
    renderPreview();
    renderTakes();
  };

  const toggleShortcutsHelp = () => {
    toast("Shortcuts: ←/→ Scene · Space Play/Pause · ,/. Frame ±1 · [/] Take · A Approve · C Compare · B Boundary · F Cinema · Ctrl+S Save · Ctrl+Z Undo");
  };

  const step = (offset) => {
    const next = scenes()[scenes().indexOf(scene()) + offset];
    if (next) select(next.id);
  };
  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || $("editor").hidden) return;
    if ((event.ctrlKey || event.metaKey) && !event.altKey) {
      const key = String(event.key || "").toLowerCase();
      if (key === "s") {
        event.preventDefault();
        flush().then((res) => {
          if (res.ok) toast("All changes saved.");
          else toast(res.error || "Couldn't save changes.", true);
        });
        return;
      }
      if (key === "z" && !event.target.closest("input, textarea, select, [contenteditable]")) {
        event.preventDefault();
        if (event.shiftKey) redoEdit();
        else undoEdit();
        return;
      }
      if (key === "y" && !event.target.closest("input, textarea, select, [contenteditable]")) {
        event.preventDefault();
        redoEdit();
        return;
      }
      return;
    }
    if (event.altKey) return;
    if (event.key === "Escape" && !$("library").open && !document.fullscreenElement) {
      const actions = $("scene-actions");
      if (state.panel) closePanel();
      else if (actions?.open) {
        actions.open = false;
        actions.querySelector("summary").focus();
      } else return;
      event.preventDefault();
      return;
    }
    if (event.target.closest("input, textarea, select, video, audio, dialog, [contenteditable]")) return;
    const key = event.key;
    if (key === "ArrowLeft") { step(-1); event.preventDefault(); return; }
    if (key === "ArrowRight") { step(1); event.preventDefault(); return; }
    if (key === " " && !event.target.closest("button, a, summary")) {
      const video = $("preview")?.querySelector("video");
      if (video) {
        event.preventDefault();
        if (video.paused) video.play().catch(() => {});
        else video.pause();
      }
      return;
    }
    if (key === "," || key === ".") {
      const video = $("preview")?.querySelector("video");
      if (video) {
        event.preventDefault();
        video.pause();
        video.currentTime = Math.max(0, (video.currentTime || 0) + (key === "." ? 1 / 24 : -1 / 24));
      }
      return;
    }
    if (key === "[") { stepTake(-1); event.preventDefault(); return; }
    if (key === "]") { stepTake(1); event.preventDefault(); return; }
    if (key === "a" || key === "A") {
      const shown = shownTake();
      if (shown && shown.id === scene().in_use && !shown.missing) {
        event.preventDefault();
        toggleApproveTake(shown);
      }
      return;
    }
    if (key === "c" || key === "C") {
      const item = scene();
      const shown = shownTake();
      const others = (item.takes || []).filter((t) => !t.missing && t.id !== shown?.id);
      if (shown && !shown.missing && others.length) {
        event.preventDefault();
        state.compareTakeId = state.compareTakeId ? null : others[0].id;
        renderPreview();
        renderTakes();
      }
      return;
    }
    if (key === "f" || key === "F") { event.preventDefault(); toggleFocusMode("cinema"); return; }
    if (key === "b" || key === "B") {
      const idx = scenes().indexOf(scene());
      if (idx > 0) { event.preventDefault(); playBoundary(idx); }
      return;
    }
    if (key === "?") { event.preventDefault(); toggleShortcutsHelp(); }
  });

  // Preflight & diagnostics -----------------------------------------------
  const navigateDiagnostic = (diag) => {
    if (!diag) return;
    const panelTabs = new Set(["cast", "settings", "subtitles", "versions"]);
    if (panelTabs.has(diag.tab) && !diag.scene_id) {
      state.panel = diag.tab;
      clearPanelState();
      renderTopbar();
      renderInspector();
      return;
    }
    if (diag.scene_id && scenes().some((s) => s.id === diag.scene_id)) {
      state.sceneId = diag.scene_id;
      stored.set("h3-storyboard-scene", diag.scene_id);
    }
    state.panel = null;
    clearPanelState();
    const validSceneTabs = new Set(["prompt", "media", "timing", "review"]);
    if (validSceneTabs.has(diag.tab)) state.inspectorTab = diag.tab;
    renderTopbar();
    renderStage();
    renderInspector();
    revealSelectedFrame();
    if (state.inspectorTab === "prompt") {
      const promptEl = $("scene-prompt");
      if (promptEl) promptEl.focus();
    }
  };

  const preflightPanel = () => {
    const preflight = state.board.preflight || {ok: true, summary: {}, diagnostics: []};
    const sum = preflight.summary || {};
    const diags = preflight.diagnostics || [];
    const blocking = diags.filter((d) => d.severity === "error");
    const warnings = diags.filter((d) => d.severity === "warning");
    const deps = diags.filter((d) => d.severity === "dependency");
    const readyCount = Number(sum.ready || 0);

    const renderGroup = (title, items, badgeClass, actionLabel) => {
      if (!items.length) return null;
      return h("div", {className: "preflight-group"},
        h("h3", {className: `preflight-group-title ${badgeClass}`}, `${title} (${items.length})`),
        h("div", {className: "preflight-list"}, items.map((d) => h("button", {
          type: "button",
          className: `preflight-item is-${d.severity}`,
          onclick: () => navigateDiagnostic(d),
        },
          h("span", {className: "preflight-scene mono"}, d.scene_number ? `Scene ${String(d.scene_number).padStart(2, "0")}` : "Board"),
          h("span", {className: "preflight-msg"}, d.message),
          h("span", {className: "preflight-action"}, `${actionLabel} →`)))));
    };

    return [
      h("div", {className: "row"},
        h("h2", {}, "Production preflight"),
        h("div", {className: "chips"},
          button("Run again", refreshBoard, "btn sm"),
          button("Close", closePanel, "btn sm"))),
      h("div", {className: "preflight-summary"},
        h("div", {className: "preflight-stat"}, h("strong", {className: "mono"}, String(sum.total_scenes ?? scenes().length)), h("span", {}, "scenes")),
        h("div", {className: "preflight-stat is-done"}, h("strong", {className: "mono"}, String(sum.done ?? state.board.done ?? 0)), h("span", {}, "done")),
        h("div", {className: "preflight-stat is-ready"}, h("strong", {className: "mono"}, String(readyCount)), h("span", {}, "ready")),
        h("div", {className: "preflight-stat is-error"}, h("strong", {className: "mono"}, String(blocking.length)), h("span", {}, "blocking")),
        h("div", {className: "preflight-stat is-warn"}, h("strong", {className: "mono"}, String(warnings.length)), h("span", {}, "warnings"))),
      blocking.length || warnings.length || deps.length
        ? h("div", {className: "column", style: "gap:12px"},
          renderGroup("Blocking", blocking, "is-error", "Fix"),
          renderGroup("Warnings", warnings, "is-warn", "Review"),
          renderGroup("Dependencies", deps, "is-dep", "Inspect"))
        : h("div", {className: "ready"}, "All checks passed. No blocking issues or warnings detected."),
      state.boot.gpu && readyCount > 0 ? h("div", {className: "row", style: "margin-top:8px"},
        button(`Generate ${readyCount} ready scene${readyCount === 1 ? "" : "s"}`, () => {
          closePanel();
          startGeneration({action: "remaining"});
        }, "btn primary")) : null,
    ];
  };

  // The inspector ---------------------------------------------------------
  const renderInspector = () => {
    const panels = {
      preflight: preflightPanel,
      cast: castPanel, versions: versionsPanel, settings: settingsPanel,
      auto: autoPanel, subtitles: subtitlesStudioPanel,
    };
    const isPanel = Boolean(panels[state.panel]);
    const workarea = document.querySelector(".workarea");
    if (workarea) workarea.classList.toggle("panel-open", isPanel);
    const nodes = (panels[state.panel] || scenePanel)();
    $("inspector").classList.toggle("scene-mode", !isPanel);
    $("inspector").replaceChildren(...nodes.flat().filter(Boolean));
  };

  // What depends on the server but sits beside fields being typed in.
  const renderInspectorDerived = () => {
    if (state.panel) return;  // Its inputs may hold what's being typed.
    const item = scene();
    const set = (id, text) => { const node = $(id); if (node) node.textContent = text; };
    set("prompt-hint", item.hint);
    set("added-seconds", item.added);
    set("seconds-label", `Length: ${item.seconds} s`);
    const meter = $("timing-meter-summary");
    if (meter) meter.replaceWith(timingMeterSummary(item));
    const check = $("checklist");
    if (check) check.replaceWith(checklist(item));
    syncInspectorGenerate();
    const previews = $("tag-hint");
    if (previews) previews.replaceWith(tagHintNode(item));
    const fit = $("fit-preview");
    if (fit && item.video) fit.replaceWith(fitPreview(item));
  };

  const checklist = (item) => {
    const diags = Array.isArray(item.diagnostics) ? item.diagnostics : [];
    const errors = diags.filter((d) => d.severity === "error");
    const deps = diags.filter((d) => d.severity === "dependency");
    const warnings = diags.filter((d) => d.severity === "warning");
    if (errors.length || deps.length || item.issues.length) {
      const list = (errors.length || deps.length)
        ? [...errors, ...deps].map((d) => h("li", {},
          h("button", {type: "button", className: "diag-inline-link", onclick: () => navigateDiagnostic(d)}, d.message)))
        : item.issues.map((issue) => h("li", {}, issue));
      return h("div", {className: "needs", id: "checklist"},
        h("ul", {}, list),
        warnings.length ? h("div", {className: "diag-warn-count small muted"},
          `${warnings.length} advisory warning${warnings.length === 1 ? "" : "s"} — `,
          h("button", {type: "button", className: "diag-inline-link", onclick: () => {
            state.panel = "preflight"; renderTopbar(); renderInspector();
          }}, "View preflight")) : null);
    }
    return h("div", {className: "ready", id: "checklist"},
      item.kind === "media" ? "Ready to prepare." : "Ready to generate.",
      warnings.length ? h("span", {className: "diag-warn-inline"},
        ` · ${warnings.length} warning${warnings.length === 1 ? "" : "s"} `,
        h("button", {type: "button", className: "diag-inline-link", onclick: () => {
          state.panel = "preflight"; renderTopbar(); renderInspector();
        }}, "(review)")) : null);
  };

  const escapeHtml = (text) => text.replace(/[&<>"]/g, (ch) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[ch]);
  const PROMPT_TOKEN = /(<d\b[^>]*>[\s\S]*?<\/d>|<\/?d\b[^>]*>)|(^[\t ]*[^\s:：<>[\]{}|][^:：<>[\]{}|\n]{0,47}?[\t ]*[:：])|(<(?:Picture|Video)\s+\d+>)|(<Audio\s+\d+>)|(<\|[^|]*\|>|<[^>\n]*>)|(\[[^\]\n]*\])|(\{[^{}\n]*\})/gim;
  const highlightPrompt = (text) => {
    let out = "";
    let cursor = 0;
    for (const match of text.matchAll(PROMPT_TOKEN)) {
      out += escapeHtml(text.slice(cursor, match.index));
      const raw = match[0];
      if (match[1]) {
        const inner = escapeHtml(raw).replace(/(\[[^\]\n]*\])/g, '<span class="tok-cue">$1</span>');
        out += `<span class="tok-dialogue">${inner}</span>`;
      } else if (match[2]) {
        const lead = raw.match(/^[\t ]*/)[0];
        out += `${escapeHtml(lead)}<span class="tok-key">${escapeHtml(raw.slice(lead.length))}</span>`;
      } else if (match[3]) {
        out += `<span class="tok-ref">${escapeHtml(raw)}</span>`;
      } else if (match[4]) {
        out += `<span class="tok-effect">${escapeHtml(raw)}</span>`;
      } else if (match[5]) {
        out += `<span class="tok-tag">${escapeHtml(raw)}</span>`;
      } else if (match[6]) {
        out += `<span class="tok-cue">${escapeHtml(raw)}</span>`;
      } else {
        out += `<span class="tok-effect">${escapeHtml(raw)}</span>`;
      }
      cursor = match.index + raw.length;
    }
    return out + escapeHtml(text.slice(cursor)) + "\n";
  };

  const syncPromptMirror = (textarea) => {
    const mirror = $("prompt-mirror");
    if (!mirror || !textarea) return;
    mirror.innerHTML = highlightPrompt(textarea.value ?? "");
    if (typeof textarea.scrollTop === "number") mirror.scrollTop = textarea.scrollTop;
    if (typeof textarea.scrollLeft === "number") mirror.scrollLeft = textarea.scrollLeft;
  };

  const insertIntoPrompt = (snippet) => {
    const fromMediaTab = state.inspectorTab === "media";
    if (fromMediaTab) {
      state.inspectorTab = "prompt";
      renderInspector();
    }
    const textarea = document.querySelector("#inspector textarea");
    if (!textarea) return;
    const start = fromMediaTab ? textarea.value.length : (textarea.selectionStart ?? textarea.value.length);
    const end = fromMediaTab ? start : (textarea.selectionEnd ?? textarea.value.length);
    const before = textarea.value.slice(0, start);
    const after = textarea.value.slice(end);
    const padBefore = before.length && !/\s$/.test(before) ? " " : "";
    const padAfter = after.length && !/^\s|^[.,;!?]/.test(after) ? " " : "";
    const next = `${before}${padBefore}${snippet}${padAfter}${after}`;
    textarea.value = next;
    edit("prompt", next);
    syncPromptMirror(textarea);
    textarea.focus();
    const cursor = (before + padBefore + snippet).length;
    textarea.setSelectionRange(cursor, cursor);
  };

  const AUDIO_ICON = "M11 5L6 9H2v6h4l5 4V5zM15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13";
  const PLAY_BADGE_ICON = "M8 5l11 7-11 7V5z";

  const tagHintNode = (item) => {
    const videos = item.mode === "Reference media" ? (item.ref_videos || []) : [];
    const audios = item.ref_audios || [];
    const picTags = item.mode === "Reference media" ? (item.tags || []) : [];
    const syntaxQuickBar = h("div", {className: "syntax-chips"},
      button("+ <d>", () => insertIntoPrompt("<d></d>"), "syntax-chip dialogue mono", {title: "Insert dialogue tag for synced speech and subtitles"}),
      button("+ [cue]", () => insertIntoPrompt("[]"), "syntax-chip cue mono", {title: "Insert vocal or emotion cue"}),
      button("+ {sfx}", () => insertIntoPrompt("{}"), "syntax-chip effect mono", {title: "Insert soundscape or SFX cue"}));
    if (!picTags.length && !videos.length && !audios.length) {
      return h("div", {className: "tag-bar", id: "tag-hint"},
        h("div", {className: "tag-bar-head"},
          h("span", {className: "small muted"}, "Tick cast or add media under Media, or insert prompt tags:"),
          syntaxQuickBar));
    }
    const thumbByTag = new Map((item.pictures || []).map((pic) => [pic.tag, pic.thumb]));
    const summaryLabels = [...picTags];
    const chips = picTags.map((entry, idx) => {
      const match = entry.match(/<Picture \d+>/);
      const tag = match ? match[0] : entry;
      const thumb = thumbByTag.get(entry) || item.pictures?.[idx]?.thumb;
      const content = thumb
        ? [h("img", {className: "tag-thumb", src: thumb, alt: "", loading: "lazy"}), `+ ${entry}`]
        : `+ ${entry}`;
      return button(content, () => insertIntoPrompt(tag), thumb ? "tag-chip with-thumb" : "tag-chip",
        {title: `Insert ${tag} into prompt`});
    });
    videos.forEach((video, idx) => {
      const tag = `<Video ${idx + 1}>`;
      const label = `video ${idx + 1} = ${tag}`;
      summaryLabels.push(label);
      const badge = h("span", {className: "tag-video-badge", "aria-hidden": "true"}, icon(PLAY_BADGE_ICON));
      const thumbNode = video.poster
        ? posterImg(video.poster, video.url, {className: "tag-thumb", alt: "", loading: "lazy"})
        : null;
      const thumb = h("span", {className: "tag-thumb-wrap"}, thumbNode, badge);
      chips.push(button([thumb, `+ ${label}`], () => insertIntoPrompt(tag), "tag-chip with-thumb",
        {title: `Insert ${tag}${video.name ? ` (${video.name})` : ""} into prompt`}));
    });
    audios.forEach((audio, idx) => {
      const tag = `<Audio ${idx + 1}>`;
      const label = `audio ${idx + 1} = ${tag}`;
      summaryLabels.push(label);
      const badge = h("span", {className: "tag-audio-icon", "aria-hidden": "true"}, icon(AUDIO_ICON));
      chips.push(button([badge, `+ ${label}`], () => insertIntoPrompt(tag), "tag-chip with-thumb",
        {title: `Insert ${tag}${audio.name ? ` (${audio.name})` : ""} into prompt`}));
    });
    return h("div", {className: "tag-bar", id: "tag-hint"},
      h("div", {className: "tag-bar-head"},
        h("span", {className: "tag-bar-title", title: summaryLabels.join(", ")}, "Click to insert"),
        syntaxQuickBar),
      h("div", {className: "chips"}, chips));
  };

  const textField = (label, field, attributes = {}, tag = "input") => h("label", {className: "field"}, label,
    h(tag, {value: scene()[field] ?? "", oninput: (event) => {
      edit(field, event.target.value);
      if (field === "title") {
        $("scene-heading").textContent = `Scene ${scene().number} · ${event.target.value || "Untitled scene"}`;
        const title = document.querySelector(`#strip [data-scene="${scene().id}"] .title`);
        if (title) title.textContent = event.target.value || "Untitled scene";
      }
    }, ...attributes}));

  const downstreamDoneScenes = (sceneId) => {
    const list = scenes();
    const idx = list.findIndex((item) => item.id === sceneId);
    if (idx < 0) return [];
    const affected = [];
    for (let i = idx + 1; i < list.length; i += 1) {
      if (!list[i].flow) break;
      if (list[i].state === "done") affected.push(list[i].number);
    }
    return affected;
  };
  const executeChoose = async (sceneId, fields) => {
    state.pendingImpact = null;
    const url = boardUrl(`/scenes/${sceneId}`);
    await flush();
    const data = await act(() => request("PATCH", url, fields));
    if (data) { applyBoard(data); return true; }
    return false;
  };
  const choose = async (fields) => {
    const item = scene();
    const structural = ["link", "mode", "cast"].some((k) => k in fields);
    if (structural && item.state === "done") {
      const affected = downstreamDoneScenes(item.id);
      if (affected.length > 0) {
        state.pendingImpact = {sceneId: item.id, fields, affected};
        renderStage();
        return;
      }
    }
    await executeChoose(item.id, fields);
  };

  const promptTokenCandidates = (item) => {
    const out = [];
    if (item.mode === "Reference media") {
      (item.pictures || []).forEach((pic, idx) => {
        const num = idx + 1;
        out.push({token: `<Picture ${num}>`, label: pic.tag || pic.name || `Picture ${num}`, thumb: pic.thumb || pic.url, kind: "Picture"});
      });
    } else if (item.mode === "First / last frame") {
      let n = 0;
      if (item.first_image && !item.flow) {
        n += 1;
        out.push({token: `<Picture ${n}>`, label: "First frame", thumb: item.first_image.thumb || item.first_image.url, kind: "Picture"});
      }
      if (item.last_image) {
        n += 1;
        out.push({token: `<Picture ${n}>`, label: "Last frame", thumb: item.last_image.thumb || item.last_image.url, kind: "Picture"});
      }
    }
    (item.ref_audios || []).forEach((aud, idx) => {
      out.push({token: `<Audio ${idx + 1}>`, label: aud.name || `Audio ${idx + 1}`, kind: "Audio"});
    });
    (item.ref_videos || []).forEach((vid, idx) => {
      out.push({token: `<Video ${idx + 1}>`, label: vid.name || `Video ${idx + 1}`, kind: "Video"});
    });
    out.push({token: "<d></d>", label: "Spoken dialogue", kind: "Syntax"});
    return out;
  };

  const promptField = (item) => {
    const mirror = h("div", {className: "prompt-mirror", id: "prompt-mirror", "aria-hidden": "true"});
    mirror.innerHTML = highlightPrompt(item.prompt ?? "");
    const menu = h("div", {className: "prompt-autocomplete", id: "prompt-autocomplete", role: "listbox", hidden: true});
    let activeIdx = 0;
    let currentMatches = [];
    let triggerStart = -1;

    const closeMenu = () => {
      menu.hidden = true;
      currentMatches = [];
      triggerStart = -1;
    };
    const applyToken = (candidate) => {
      const val = textarea.value;
      const caret = textarea.selectionStart ?? val.length;
      const start = triggerStart >= 0 ? triggerStart : caret;
      const next = val.slice(0, start) + candidate.token + val.slice(caret);
      textarea.value = next;
      const nextPos = candidate.token === "<d></d>" ? start + 3 : start + candidate.token.length;
      textarea.setSelectionRange?.(nextPos, nextPos);
      edit("prompt", next);
      mirror.innerHTML = highlightPrompt(next);
      closeMenu();
      textarea.focus();
    };
    const renderMenu = () => {
      if (!currentMatches.length) { closeMenu(); return; }
      menu.hidden = false;
      menu.replaceChildren(...currentMatches.map((cand, idx) => h("button", {
        type: "button",
        role: "option",
        className: `prompt-ac-item${idx === activeIdx ? " is-active" : ""}`,
        "aria-selected": String(idx === activeIdx),
        onmousedown: (event) => { event.preventDefault(); applyToken(cand); },
      },
        cand.thumb ? h("img", {className: "prompt-ac-thumb", src: cand.thumb, alt: ""}) : h("span", {className: "prompt-ac-kind mono"}, cand.kind),
        h("span", {className: "prompt-ac-tok mono"}, cand.token),
        h("span", {className: "prompt-ac-label muted"}, cand.label))));
    };
    const updateAutocomplete = () => {
      const val = textarea.value;
      const caret = textarea.selectionStart ?? val.length;
      const before = val.slice(0, caret);
      const match = before.match(/<([A-Za-z0-9 ]{0,14})$/);
      if (!match) { closeMenu(); return; }
      triggerStart = caret - match[0].length;
      const query = match[1].trim().toLowerCase();
      const all = promptTokenCandidates(scene());
      currentMatches = all.filter((c) => !query || c.token.toLowerCase().includes(query) || c.label.toLowerCase().includes(query));
      activeIdx = 0;
      renderMenu();
    };

    const textarea = h("textarea", {
      id: "scene-prompt",
      rows: 9,
      value: item.prompt ?? "",
      placeholder: "Describe what happens, the camera and the sound. Type < to insert references.",
      oninput: (event) => {
        edit("prompt", event.target.value);
        mirror.innerHTML = highlightPrompt(event.target.value);
        mirror.scrollTop = event.target.scrollTop;
        mirror.scrollLeft = event.target.scrollLeft;
        updateAutocomplete();
      },
      onkeydown: (event) => {
        if (menu.hidden || !currentMatches.length) return;
        if (event.key === "ArrowDown") {
          event.preventDefault();
          activeIdx = (activeIdx + 1) % currentMatches.length;
          renderMenu();
        } else if (event.key === "ArrowUp") {
          event.preventDefault();
          activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
          renderMenu();
        } else if (event.key === "Enter" || event.key === "Tab") {
          event.preventDefault();
          applyToken(currentMatches[activeIdx]);
        } else if (event.key === "Escape") {
          event.preventDefault();
          closeMenu();
        }
      },
      onblur: () => { setTimeout(closeMenu, 120); },
      onscroll: (event) => {
        mirror.scrollTop = event.target.scrollTop;
        mirror.scrollLeft = event.target.scrollLeft;
      },
    });
    return h("div", {className: "field prompt-field-wrap"}, h("label", {htmlFor: "scene-prompt"}, "Prompt"),
      h("div", {className: "prompt-editor"}, mirror, textarea), menu);
  };

  const timingMeterSummary = (item) => {
    const activeTake = item.takes.find((take) => take.id === item.in_use);
    const imported = activeTake?.duration != null && isImportedTake(activeTake);
    const overlapFrames = item.flow ? (imported ? activeTake.prefix_frames : item.overlap) : 0;
    const overlapSec = overlapFrames / 24;
    const duration = imported ? activeTake.duration : item.seconds;
    const width = duration > 0 ? Math.min(100, 100 * overlapSec / duration) : 0;
    const netSec = Number((item.end_seconds - item.start_seconds).toFixed(1));
    return h("div", {id: "timing-meter-summary"},
      h("div", {className: "timing-meter-bar", "aria-hidden": "true"},
        item.flow ? h("div", {className: "timing-meter-overlap", style: `width:${width}%`}) : null,
        h("div", {className: "timing-meter-net"})),
      h("div", {className: "timing-meter-legend mono"},
        h("span", {}, item.flow ? `Overlap: ${Number(overlapSec.toFixed(1))}s (${overlapFrames}f)` : "Fresh shot · No overlap"),
        h("span", {}, `Net added: +${netSec}s`)),
      !imported && item.seconds > 15
        ? h("p", {className: "small muted", id: "scene-long-note", style: "margin:6px 0 0"},
          "Over 15 s: sampled with sequential context windows + joint finish (sampling cache acceleration is turned off).")
        : null);
  };

  const scenePanel = () => {
    const item = scene();
    if (item.kind === "media") return mediaScenePanel(item);
    const [low, high] = state.boot.seconds;
    const previousPrompt = state.previousPrompts.get(item.id);
    const canUndoPrompt = previousPrompt !== undefined && previousPrompt !== item.prompt;
    const tab = state.inspectorTab;
    const refCount = item.mode === "Reference media"
      ? (item.pictures?.length || 0) + (item.ref_videos?.length || 0) + (item.ref_audios?.length || 0)
      : (item.first_image ? 1 : 0) + (item.last_image ? 1 : 0) + (item.ref_audios?.length || 0);
    const shown = shownTake();
    const reviewBadge = takeBadgeInfo(shown && !shown.missing ? shown : null);
    const reviewBadgeNode = h("span", {
      id: "inspector-review-badge",
      className: reviewBadge.score !== null && reviewBadge.level
        ? `inspector-tab-badge mono score-level-${reviewBadge.level}`
        : "inspector-tab-badge mono",
      hidden: reviewBadge.score === null && !reviewBadge.pending,
    }, reviewBadge.score !== null ? String(reviewBadge.score) : reviewBadge.pending ? "…" : "");
    const tabs = [
      ["prompt", "Prompt"],
      ["media", item.mode === "Text to video" ? "Media" : ["Media", h("span", {className: "inspector-tab-badge mono"}, String(refCount))]],
      ["timing", "Timing"],
      ["review", ["Review", reviewBadgeNode]],
    ];
    const activateTab = (id) => {
      if (state.inspectorTab !== id) {
        state.inspectorTab = id;
        renderInspector();
      }
      $(`inspector-tab-${id}`).focus();
    };

    const curWidth = clampInspectorWidth(state.inspectorWidth);
    const curTier = curWidth >= 560 ? "Wide" : curWidth < 420 ? "Compact" : "Balanced";
    const curPreset = curWidth >= 560 ? "wide" : curWidth < 420 ? "compact" : "balanced";
    const widthBar = h("div", {className: "inspector-width-bar", id: "sb-inspector-head-bar"},
      h("div", {className: "inspector-width-meta"},
        h("span", {className: "inspector-pin-dot", "aria-hidden": "true"}),
        h("span", {className: "inspector-pin-label", id: "sb-inspector-pin-label"}, `Inspector · ${curTier}`),
        h("span", {className: "mono inspector-width-readout", id: "sb-inspector-width-readout"}, `${curWidth}px`)),
      h("div", {className: "inspector-width-controls"},
        h("div", {className: "width-presets", role: "group", "aria-label": "Inspector width presets", id: "sb-inspector-width-presets"},
          [
            ["compact", "S", 360, "Compact right column (360px)"],
            ["balanced", "M", 480, "Balanced right column (480px)"],
            ["wide", "L", 660, "Wide two-column inspector (660px)"],
          ].map(([key, label, targetW, title]) => h("button", {
            type: "button",
            "data-width-preset": key,
            "aria-pressed": String(key === curPreset),
            title,
            onclick: () => setInspectorWidth(targetW, {save: true}),
          }, label))),
        button(state.focusMode === "prompt" ? "Exit focus" : "Focus", () => toggleFocusMode("prompt"), "btn sm", {
          id: "toggle-focus-prompt",
          title: "Expand inspector for focused prompt editing",
        })));

    const headerBar = h("div", {className: "inspector-head"},
      h("div", {className: "inspector-tabs", role: "tablist", "aria-label": "Inspector sections"},
        tabs.map(([id, label], index) => h("button", {
          type: "button",
          id: `inspector-tab-${id}`,
          role: "tab",
          className: "inspector-tab",
          tabIndex: tab === id ? 0 : -1,
          "aria-selected": String(tab === id),
          "aria-controls": "inspector-tab-panel",
          onclick: () => activateTab(id),
          onkeydown: (event) => {
            if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
            let next;
            switch (event.key) {
              case "ArrowLeft": next = (index + tabs.length - 1) % tabs.length; break;
              case "ArrowRight": next = (index + 1) % tabs.length; break;
              case "Home": next = 0; break;
              case "End": next = tabs.length - 1; break;
              default: return;
            }
            event.preventDefault();
            activateTab(tabs[next][0]);
          },
        }, label))));

    const titleField = textField("Scene title", "title", {maxLength: 120});

    const promptTab = [
      h("div", {className: "column"}, [
        h("div", {className: "sb-prompt-config-grid"}, [
          h("div", {className: "sb-config-col"}, [
            titleField,
            item.number > 1 && h("fieldset", {}, h("legend", {}, "How does this scene start?"),
              h("div", {className: "segmented two"},
                chip(`Continue scene ${item.number - 1}`, item.link === "flow", () => choose({link: "flow"})),
                chip("Start fresh", item.link === "cut", () => choose({link: "cut"})))),
          ].filter(Boolean)),
          h("div", {className: "sb-config-col"}, [
            h("div", {className: "inspector-config-card"}, [
              h("fieldset", {},
                h("div", {className: "inspector-config-head"},
                  h("legend", {}, "Conditioning"),
                  item.flow ? h("span", {className: "inspector-config-rec"}, "References recommended") : null),
                h("div", {className: "segmented three"},
                  chip("Text", item.mode === "Text to video", () => choose({mode: "Text to video"})),
                  chip(item.flow ? "Last frame" : "Frames", item.mode === "First / last frame", () => choose({mode: "First / last frame"})),
                  chip(item.flow ? "References ★" : "References", item.mode === "Reference media", () => choose({mode: "Reference media"}))),
                (() => {
                  const [code, desc] = effectiveModeInfo(item);
                  return h("div", {className: "mode-explain small muted"},
                    h("strong", {className: "mono"}, code), ` — ${desc}`);
                })()),
              h("fieldset", {},
                h("div", {className: "inspector-config-head"},
                  h("legend", {}, "Silent acting"),
                  item.silent_acting
                    ? button("Reset to 0.50", () => choose({silent_acting_strength: 0.5}), "btn sm")
                    : h("span", {className: "small muted"}, "Suppress unwanted lip/jaw speech")),
                h("div", {className: "segmented two"},
                  chip("Off", !item.silent_acting, () => choose({silent_acting: false})),
                  chip("On", Boolean(item.silent_acting), () => choose({silent_acting: true}))),
                item.silent_acting && h("div", {className: "row", style: "margin-top:8px;align-items:center;gap:8px"},
                  h("span", {className: "small muted"}, "Strength"),
                  h("input", {
                    type: "range", min: 0, max: 2, step: 0.05,
                    value: Number(item.silent_acting_strength ?? 0.5),
                    style: "flex:1",
                    "aria-label": "Silent acting LoRA strength",
                    oninput: (event) => {
                      const val = Number(event.target.value);
                      edit("silent_acting_strength", val);
                      const lbl = $("scene-silent-acting-strength");
                      if (lbl) lbl.textContent = val.toFixed(2);
                    },
                  }),
                  h("span", {id: "scene-silent-acting-strength", className: "mono small"},
                    Number(item.silent_acting_strength ?? 0.5).toFixed(2)))),
            ].filter(Boolean)),
          ]),
        ]),
        tagHintNode(item),
        promptField(item),
        h("div", {className: "row"},
          h("span", {className: "small muted", id: "prompt-hint"}, item.hint || item.context),
          h("div", {className: "chips"},
            canUndoPrompt && button("Undo rewrite", () => {
              state.previousPrompts.delete(item.id);
              edit("prompt", previousPrompt);
              renderInspector();
            }, "btn sm"),
            state.boot.enhance && button("Improve with the prompt writer", enhance, "btn sm quiet"),
            button("3D Motion Guide", () => openMotionGuide(), "btn sm"))),
      ]),
    ];

    const mediaTab = [
      h("div", {className: "column"}, [
        item.mode === "Text to video"
          ? h("div", {className: "media-empty-card"},
            h("strong", {}, "Text-to-video uses the prompt only"),
            h("p", {className: "small muted"}, "Switch Conditioning to attach Cast portraits, reference clips, or frames."),
            h("div", {className: "chips"},
              button("Switch to References", () => choose({mode: "Reference media"}), "btn primary sm"),
              button(item.flow ? "Switch to Last frame" : "Switch to Frames", () => choose({mode: "First / last frame"}), "btn sm")))
          : null,
        item.mode === "First / last frame" && h("div", {className: "split"},
          item.flow ? h("p", {className: "small muted"},
            `No first frame. This scene opens on scene ${item.number - 1}'s last frames. To open on a picture of your own, choose Start fresh.`)
            : mediaSlot("First frame", "first_image", {optional: true}),
          mediaSlot(item.flow ? "Last frame (required)" : "Last frame", "last_image", {optional: !item.flow})),
        item.mode === "Reference media" && [
          state.board.cast.length ? h("fieldset", {}, h("legend", {}, "Cast in this scene"),
            h("div", {className: "chips"}, state.board.cast.map((member) => {
              const on = item.cast.includes(member.name);
              const content = member.thumb
                ? [h("img", {className: "cast-chip-avatar", src: member.thumb, alt: "", loading: "lazy"}), member.name]
                : member.name;
              return h("button", {
                type: "button",
                className: member.thumb ? "chip cast-chip" : "chip",
                "aria-pressed": String(on),
                onclick: () => choose({cast: on ? item.cast.filter((name) => name !== member.name) : [...item.cast, member.name]}),
              }, content);
            }))) : h("p", {className: "small muted"}, "No cast yet: add people under Cast."),
          castPictures(item),
          h("div", {className: "split"},
            mediaSlot("Extra images", "ref_images", {multiple: true}),
            mediaSlot("Reference videos (up to 3)", "ref_videos", {multiple: true})),
        ],
        item.mode !== "Text to video" && mediaSlot(
          item.mode === "First / last frame" ? "Voices (up to 3): <Audio 1> to <Audio 3>" : "Reference audio (up to 3)",
          "ref_audios", {multiple: true}),
      ]),
    ];

    const timingTab = [
      h("div", {className: "sb-timing-grid"}, [
        h("div", {className: "timing-meter-card"},
          h("div", {className: "timing-meter-head"},
            h("span", {id: "seconds-label", style: "font-weight:700;font-size:13px"}, `Length: ${item.seconds} s`),
            h("span", {className: "mono small", style: "color:var(--accent)", id: "added-seconds"},
              item.added)),
          h("input", {type: "range", min: low, max: high, step: 1, value: item.seconds, "aria-label": "Scene length in seconds", oninput: (event) => {
            const val = Number(event.target.value);
            edit("seconds", val);
            $("seconds-label").textContent = `Length: ${val} s`;
            const summary = $("timing-meter-summary");
            if (summary) summary.replaceWith(timingMeterSummary(scene()));
          }}),
          timingMeterSummary(item)),
        h("div", {className: "sb-timing-controls-card"}, [
          h("div", {className: "split"},
            h("label", {className: "field"}, "Frames shared with the previous scene",
              h("select", {disabled: !item.flow, onchange: (event) => edit("overlap", Number(event.target.value))},
                state.boot.overlaps.map((frames) => h("option", {value: frames, selected: frames === item.overlap}, `${frames} frames`)))),
            h("label", {className: "field"}, "Takes per click",
              h("select", {onchange: (event) => edit("takes_per_run", Number(event.target.value))},
                Array.from({length: state.boot.max_takes}, (_, i) => h("option", {value: i + 1, selected: i + 1 === item.takes_per_run}, String(i + 1)))))),
          h("label", {className: "field"}, "Seed (-1 is random)",
            h("div", {className: "seed-input-row"},
              h("input", {type: "number", step: 1, id: "scene-seed", value: item.seed,
                onchange: (event) => {
                  const seed = Number.parseInt(event.target.value, 10);
                  edit("seed", Number.isNaN(seed) ? -1 : seed);
                }}),
              button("Randomize", () => {
                edit("seed", -1);
                const input = $("scene-seed");
                if (input) input.value = "-1";
              }, "btn sm"))),
        ]),
      ]),
    ];

    if (tab === "review") state.takeReviewKey = takeReviewRenderKey(item, shown);
    const reviewTab = [
      h("div", {className: "column sb-review-grid"}, buildTakeReviewNodes(item, shown)),
    ];

    const footer = h("div", {className: "inspector-footer"},
      h("div", {className: "inspector-footer-top"},
        checklist(item),
        h("div", {className: "small muted mono"},
          h("strong", {style: "color:var(--text)"}, `${item.seconds}s`),
          ` · ${item.added || item.runs_as}`),
        item.backend_routing ? (() => {
          const eff = item.backend_routing.effective;
          const loras = Array.isArray(eff?.loras) && eff.loras.length
            ? eff.loras.map((l) => l.label).join(" + ")
            : "No LoRA";
          const actualSummary = eff && !item.backend_routing.blocked
            ? `Model: ${eff.model_label} · LoRA: ${loras}`
            : item.backend_routing.reason;
          const actualTitle = eff && !item.backend_routing.blocked
            ? `Actual model: ${eff.model_label} (${eff.model_file})\nActual LoRAs: ${
                Array.isArray(eff.loras) && eff.loras.length
                  ? eff.loras.map((l) => `${l.label} (${l.file})`).join(", ")
                  : "None"
              }\n${item.backend_routing.reason}\n(Click to open MiniMax H3 Execution Backend settings)`
            : "Click to open MiniMax H3 Execution Backend settings & capability reference";
          return h("button", {
            type: "button",
            className: `inspector-backend-line small mono ${
              item.backend_routing.blocked
                ? "backend-blocked"
                : item.backend_routing.active_backend === "tela"
                  ? "backend-tela"
                  : "backend-comfy"
            }`,
            onclick: () => { state.panel = "settings"; renderTopbar(); renderInspector(); },
            title: actualTitle,
          },
            h("strong", {}, item.backend_routing.blocked
              ? "⚠ Tela blocked"
              : item.backend_routing.active_backend === "tela"
                ? "⚡ Tela C++"
                : "🧩 ComfyUI"),
            ` · ${actualSummary}`);
        })() : null),
      state.boot.gpu ? h("div", {className: "inspector-footer-actions"},
        generateSceneButton(item, "inspector-generate-scene"),
        generateWithH3Button(item)) : null);

    const body = tab === "media" ? mediaTab : (tab === "timing" ? timingTab : (tab === "review" ? reviewTab : promptTab));
    const panel = h("div", {id: "inspector-tab-panel", role: "tabpanel", "aria-labelledby": `inspector-tab-${tab}`}, body);
    return [widthBar, headerBar, panel, footer];
  };

  // The ticked cast, first in the prompt's picture order; the scene's own images follow below.
  const castPictures = (item) => {
    const ticked = item.pictures.slice(0, item.pictures.length - item.ref_images.length);
    return ticked.length ? h("div", {className: "tiles"}, ticked.map((picture) => {
      const match = picture.tag.match(/<Picture \d+>/);
      const tag = match ? match[0] : picture.tag;
      return h("div", {className: "tile"},
        h("img", {src: picture.thumb, alt: picture.tag, loading: "lazy",
          title: `Click to insert ${tag} into prompt`, onclick: () => insertIntoPrompt(tag)}),
        button(picture.tag, () => insertIntoPrompt(tag), "tag", {title: `Insert ${tag} into prompt`}));
    })) : null;
  };

  // A scene from Media ----------------------------------------------------
  const FITS = [
    ["resize", "Resize", "The whole frame, stretched or squeezed to the storyboard's shape."],
    ["crop", "Crop", "Keeps proportions; the edges that don't fit are cut off, centred."],
  ];
  const seconds = (value) => `${Number(value).toFixed(2)} s`;

  // The first and last frame drawn as the chosen Fit will make them: switching Fit only redraws.
  const fitPreview = (item) => {
    const video = item.video;
    const [width, height] = video.canvas;
    const clip = video.clip;
    if (!clip) return h("div", {id: "fit-preview"});
    const same = clip.width && clip.height && Math.abs(clip.width / clip.height - width / height) < 0.01;
    const [targetW, targetH] = video.grid_size || [clip.width, clip.height];
    const sameResolution = Boolean(targetW && targetH && targetW === width && targetH === height);
    const busy = Boolean(state.run?.active);
    const gridAdjusted = Boolean(targetW && targetH && (targetW !== clip.width || targetH !== clip.height));
    const frame = (label, url) => h("figure", {className: "fit-frame"},
      h("div", {className: "fit-box", style: `aspect-ratio:${width} / ${height}`},
        h("img", {src: url, alt: `${label} frame, ${video.fit === "crop" ? "cropped" : "resized"} to ${width}×${height}`,
          className: `fit-${video.fit}`})),
      h("figcaption", {className: "small muted"}, label));
    const actions = [
      !sameResolution && targetW && targetH && button(
        `Use this video's resolution (${targetW}×${targetH})`,
        () => matchResolution(item.id, targetW, targetH),
        "btn sm",
        {
          id: "match-video-resolution",
          disabled: busy,
          title: gridAdjusted
            ? `Set storyboard resolution to ${targetW}×${targetH} (nearest 32px grid to ${clip.width}×${clip.height})`
            : `Set storyboard resolution to ${targetW}×${targetH}`,
        },
      ),
      !same && video.can_reshape && button("Match the storyboard to this video's shape", matchShape, "btn sm",
        {disabled: busy, title: "Reshape the storyboard, keeping about its pixel count, so the video fits without stretching or cropping"}),
    ].filter(Boolean);
    return h("div", {id: "fit-preview", className: "fit-preview"},
      h("div", {className: "fit-frames"},
        frame(`First · ${seconds(video.in)}`, video.stills.first),
        frame(`Last · ${seconds(video.out)}`, video.stills.last)),
      h("p", {className: "small muted"},
        `Storyboard ${width}×${height} · video ${clip.width}×${clip.height}. `,
        same ? "Same shape, so Fit changes nothing."
          : video.fit === "crop" ? "Crop cuts off what's outside the box." : "Resize changes the proportions to fill the box."),
      actions.length ? h("div", {className: "chips"}, ...actions) : null);
  };
  const matchShape = async () => {
    const url = sceneUrl("/match-shape");
    await flush();
    const data = await act(() => request("POST", url), "The storyboard now has this video's shape.");
    if (data) {
      state.resolutionDraft = null;
      state.confirmResolution = false;
      applyBoard(data);
    }
  };
  const matchResolution = async (sceneId = state.sceneId, targetW = null, targetH = null) => {
    const url = boardUrl(`/scenes/${sceneId}/match-resolution`);
    await flush();
    const sizeText = targetW && targetH ? `${targetW}×${targetH}` : "this video's resolution";
    const hadDone = state.board.done > 0;
    const message = hadDone
      ? `Storyboard resolution set to ${sizeText}. Scenes made at the old size are out of date.`
      : `Storyboard resolution set to ${sizeText}.`;
    const data = await act(() => request("POST", url), message);
    if (data) {
      state.resolutionDraft = null;
      state.confirmResolution = false;
      applyBoard(data);
    }
  };

  const setFit = (fit) => {
    const item = scene();
    item.video.fit = fit;
    edit("fit", fit);
    document.querySelectorAll("#fit-chips .chip").forEach((node) => node.setAttribute("aria-pressed", String(node.dataset.fit === fit)));
    $("fit-preview").replaceWith(fitPreview(item));
  };

  const rangeField = (label, field, key) => {
    const item = scene();
    const clip = item.video.clip;
    const input = h("input", {type: "number", min: 0, max: clip.seconds, step: 0.04, value: Number(item.video[key]).toFixed(2),
      onchange: (event) => {
        const value = Math.max(0, Math.min(clip.seconds, Number(event.target.value) || 0));
        item.video[key] = value;
        edit(field, field === "video_out" && value >= clip.seconds - 0.001 ? null : value);
      }});
    return h("label", {className: "field"}, label,
      h("div", {className: "row"}, input,
        button("Set from player", () => {
          const player = $("clip-player");
          if (!player) return;
          input.value = player.currentTime.toFixed(2);
          input.dispatchEvent(new Event("change"));
        }, "btn sm", {title: `Use the player's position as ${label}`})));
  };

  const mediaScenePanel = (item) => {
    const video = item.video;
    const clip = video.clip;
    const fromLibrary = (Boolean(state.boot?.library) || projectMediaForKind("video").length > 0)
      && button("Media library", () => openLibrary((path, scope) => libraryVideo(path, scope), "video"), "btn sm");
    const upload = button(clip ? "Replace" : "Upload", async () => {
      const [file] = await pickFiles("video/*", false);
      if (file) uploadVideo(file);
    }, "btn sm");
    const inputs = [
      h("p", {className: "small muted"}, item.context),
      textField("Scene title", "title", {maxLength: 120}),
      h("div", {className: "slot"}, h("div", {className: "slot-head"}, h("span", {}, "Video")),
        h("div", {className: "drop",
          ondragover: (event) => { event.preventDefault(); event.currentTarget.classList.add("over"); },
          ondragleave: (event) => event.currentTarget.classList.remove("over"),
          ondrop: (event) => {
            event.preventDefault();
            event.currentTarget.classList.remove("over");
            const [file] = event.dataTransfer.files;
            if (file) uploadVideo(file);
          }},
        clip ? h("video", {id: "clip-player", src: clip.url, poster: clip.poster, preload: "metadata", controls: true,
          className: "clip-player", "aria-label": clip.name}) : null,
        clip ? h("p", {className: "small muted"},
          `${clip.name} · ${clip.width}×${clip.height} · ${seconds(clip.seconds)}${clip.audio ? "" : " · no sound (plays silent)"}`) : null,
        h("div", {className: "slot-actions"}, upload, fromLibrary))),
      clip && h("div", {className: "split"}, rangeField("In (seconds)", "video_in", "in"), rangeField("Out (seconds)", "video_out", "out")),
      clip && h("p", {className: "small muted", id: "added-seconds"}, item.added),
    ];
    const fitting = clip ? [
      h("fieldset", {}, h("legend", {}, "Fit to the storyboard"),
        h("div", {className: "chip-grid two", id: "fit-chips"}, FITS.map(([value, label, hint]) => {
          const node = chip(label, video.fit === value, () => setFit(value));
          node.dataset.fit = value;
          node.title = hint;
          return node;
        }))),
      fitPreview(item),
      video.continued && h("p", {className: "small muted"},
        `Scene ${item.number + 1} continues from the last ${video.tail_frames} frames (${seconds(video.min_seconds)}), as Fit shows them.`),
    ] : [h("p", {className: "small muted"}, "Choose a video to set its range and how it fits the storyboard.")];
    const busy = Boolean(state.run?.active);
    const footer = h("div", {className: "inspector-footer"},
      h("div", {className: "inspector-footer-top"},
        checklist(item),
        h("div", {className: "small muted mono"},
          h("strong", {style: "color:var(--text)"}, `${item.seconds}s`),
          ` · ${item.added || item.runs_as}`)),
      h("div", {className: "inspector-footer-actions"},
        button(item.takes.length ? "Prepare again" : "Prepare clip", startPrepare, "btn primary",
          {disabled: item.issues.length > 0 || busy || item.state === "done", id: "prepare-scene",
            title: busy ? "Wait for the current run to finish." : "Fit the clip to the storyboard and cut its ending for the next scene"})));
    return [
      h("div", {className: "inspector-width-bar", id: "sb-inspector-head-bar"},
        h("div", {className: "inspector-width-meta"},
          h("span", {className: "inspector-pin-dot", "aria-hidden": "true"}),
          h("span", {className: "inspector-pin-label", id: "sb-inspector-pin-label"},
            `Inspector · ${clampInspectorWidth(state.inspectorWidth) >= 560 ? "Wide" : clampInspectorWidth(state.inspectorWidth) < 420 ? "Compact" : "Balanced"}`),
          h("span", {className: "mono inspector-width-readout", id: "sb-inspector-width-readout"}, `${clampInspectorWidth(state.inspectorWidth)}px`)),
        h("div", {className: "inspector-width-controls"},
          h("div", {className: "width-presets", role: "group", "aria-label": "Inspector width presets", id: "sb-inspector-width-presets"},
            [
              ["compact", "S", 360, "Compact right column (360px)"],
              ["balanced", "M", 480, "Balanced right column (480px)"],
              ["wide", "L", 660, "Wide two-column inspector (660px)"],
            ].map(([key, label, targetW, title]) => h("button", {
              type: "button",
              "data-width-preset": key,
              "aria-pressed": String(key === (clampInspectorWidth(state.inspectorWidth) >= 560 ? "wide" : clampInspectorWidth(state.inspectorWidth) < 420 ? "compact" : "balanced")),
              title,
              onclick: () => setInspectorWidth(targetW, {save: true}),
            }, label))))),
      h("div", {className: "media-clip-stack"},
        h("div", {className: "column"}, inputs),
        h("div", {className: "column"}, fitting)),
      footer,
    ];
  };

  const uploadVideo = async (file) => {
    const sceneId = state.sceneId;
    const form = new FormData();
    form.append("file", file);
    toast("Uploading…");
    const data = await act(() => request("POST", boardUrl(`/scenes/${sceneId}/video`), form, {form: true}), "Video added.");
    if (data) applyBoard(data, {keepInspector: sceneId !== state.sceneId});
  };
  const libraryVideo = async (source, scope = "global") => {
    const url = sceneUrl("/video");
    await flush();
    const body = scope === "project" ? {source, scope} : {source};
    const data = await act(() => request("PUT", url, body), "Video added.");
    if (data) applyBoard(data);
  };
  const startPrepare = async () => {
    const url = sceneUrl("/prepare");
    await flush();
    const data = await act(() => request("POST", url));
    if (data) followRun(data.run, {started: true});
    renderTakes();
    renderStripActions();
  };

  const addScene = async (afterId = null, kind = null) => {
    await flush();
    const body = {...(afterId ? {after: afterId} : {}), ...(kind ? {kind} : {})};
    const data = await act(() => request("POST", boardUrl("/scenes"), body));
    if (!data) return;
    state.sceneId = data.scene_id;
    state.previewTake = null;
    applyBoard(data);
    revealSelectedFrame();
  };
  const duplicateScene = async () => {
    const url = sceneUrl("/duplicate");
    await flush();
    const data = await act(() => request("POST", url), "Scene duplicated.");
    if (!data) return;
    state.sceneId = data.scene_id;
    applyBoard(data);
    revealSelectedFrame();
  };
  const moveScene = async (offset) => {
    const url = sceneUrl("/move");
    await flush();
    const data = await act(() => request("POST", url, {offset}));
    if (data) {
      applyBoard(data);
      revealSelectedFrame();
    }
  };
  const deleteScene = () => {
    state.confirmDeleteScene = true;
    state.pendingMove = null;
    renderStage();
  };
  const confirmDeleteScene = async () => {
    state.confirmDeleteScene = false;
    dirty.delete(sceneUrl());
    const data = await act(() => request("DELETE", sceneUrl()), "Scene deleted.");
    if (data) applyBoard(data);
  };
  const enhance = async (event) => {
    const control = event.currentTarget;
    control.disabled = true;
    const currentScene = scene();
    const sceneId = currentScene.id;
    const previousPrompt = currentScene.prompt;
    const url = sceneUrl("/enhance");
    await flush();
    const data = await act(() => request("POST", url, {writer: writerSettings()}));
    control.disabled = false;
    if (!data) return;
    state.previousPrompts.set(sceneId, previousPrompt);
    toast("Prompt improved. Edit it further or click Undo rewrite.");
    applyBoard(data);
  };

  // Media -----------------------------------------------------------------
  const ACCEPT = {first_image: "image/*", last_image: "image/*", ref_images: "image/*", ref_videos: "video/*", ref_audios: "audio/*"};
  const MEDIA_KIND = {first_image: "image", last_image: "image", ref_images: "image", ref_videos: "video", ref_audios: "audio"};

  const collectProjectMedia = ({includeCast = true} = {}) => {
    const byKey = new Map();
    const addAsset = (kind, media, usageLabel) => {
      if (!media) return;
      const key = `${kind}:${media.path || media.url || media.name}`;
      if (!byKey.has(key)) {
        byKey.set(key, {
          kind,
          name: media.name || "Untitled asset",
          thumb: media.thumb || media.poster || "",
          url: media.url || "",
          path: media.path || "",
          usages: [],
        });
      }
      const entry = byKey.get(key);
      if (usageLabel && !entry.usages.includes(usageLabel)) entry.usages.push(usageLabel);
    };
    if (includeCast) {
      (state.board?.cast || []).forEach((member) => addAsset("image", member, `Cast (${member.name})`));
    }
    scenes().forEach((s) => {
      if (s.first_image) addAsset("image", s.first_image, `Scene ${s.number} (First frame)`);
      if (s.last_image) addAsset("image", s.last_image, `Scene ${s.number} (Last frame)`);
      (s.ref_images || []).forEach((m) => addAsset("image", m, `Scene ${s.number} (Ref image)`));
      (s.ref_videos || []).forEach((m) => addAsset("video", m, `Scene ${s.number} (Ref video)`));
      if (s.video?.clip) addAsset("video", s.video.clip, `Scene ${s.number} (Media clip)`);
      (s.ref_audios || []).forEach((m) => addAsset("audio", m, `Scene ${s.number} (Audio)`));
    });
    return [...byKey.values()];
  };

  const projectMediaForKind = (kind, opts = {}) =>
    collectProjectMedia(opts).filter((entry) => entry.kind === kind && entry.path);

  const pickFiles = (accept, multiple) => new Promise((resolve) => {
    const input = $("file-input");
    input.accept = accept;
    input.multiple = multiple;
    input.value = "";
    input.onchange = () => resolve([...input.files]);
    input.click();
  });
  const uploadMedia = async (field, files) => {
    if (!files.length) return;
    const sceneId = state.sceneId;
    const form = new FormData();
    files.forEach((file) => form.append("files", file));
    toast("Uploading…");
    const data = await act(() => request("POST", boardUrl(`/scenes/${sceneId}/media/${field}`), form, {form: true}), "Added.");
    if (data) applyBoard(data, {keepInspector: sceneId !== state.sceneId});
  };
  const removeMedia = async (field, path) => {
    const data = await act(() => request("DELETE", `${sceneUrl(`/media/${field}`)}?path=${encodeURIComponent(path)}`));
    if (data) applyBoard(data);
  };
  const removeButton = (field, path) => h("button", {type: "button", className: "remove", "aria-label": "Remove", onclick: () => removeMedia(field, path)}, "×");

  const openMediaPreview = (media, {kind = "image", label = ""} = {}) => {
    const dialog = $("media-preview");
    const src = media?.url || media?.thumb || media?.poster;
    if (!dialog || !src) return;
    if (!dialog.dataset.wired) {
      dialog.dataset.wired = "1";
      dialog.addEventListener("click", (event) => {
        if (event.target === dialog) dialog.close();
      });
      dialog.addEventListener("close", () => {
        const vid = dialog.querySelector("video");
        if (vid) releaseVideo(vid);
        dialog.replaceChildren();
      });
    }
    const title = label || media.name || (kind === "video" ? "Video preview" : "Image preview");
    const node = kind === "video"
      ? h("video", {src, poster: media.poster, controls: true, autoplay: true, loop: true, playsInline: true, "aria-label": title})
      : h("img", {src, alt: title});
    dialog.replaceChildren(
      h("div", {className: "media-preview-head"},
        h("div", {className: "row"},
          h("strong", {}, title),
          media.name && media.name !== title ? h("span", {className: "muted", style: "font-size:12px;"}, media.name) : null),
        button("Close", () => dialog.close(), "btn sm")),
      h("div", {className: "media-preview-stage"}, node)
    );
    dialog.showModal();
  };

  const mediaSlot = (label, field, {multiple = false, optional = false} = {}) => {
    const item = scene();
    const value = item[field];
    const list = Array.isArray(value) ? value : value ? [value] : [];
    const kind = MEDIA_KIND[field];
    const canOpenLibrary = Boolean(state.boot?.library) || projectMediaForKind(kind).length > 0;
    const castOffset = Math.max(0, item.pictures.length - item.ref_images.length);
    const tiles = list.map((media, index) => {
      if (field === "ref_audios") {
        const audioTag = `<Audio ${index + 1}>`;
        return h("div", {className: "audio-line"},
          button(audioTag, () => insertIntoPrompt(audioTag), "tag-chip mono",
            {title: `Insert ${audioTag} into prompt`}),
          h("audio", {src: media.url, controls: true, preload: "metadata", "aria-label": media.name}),
          button("Remove", () => removeMedia(field, media.path), "btn sm"));
      }
      if (field === "ref_videos") {
        const videoTag = `<Video ${index + 1}>`;
        const guideInfo = window.MotionGuideKit?.registry?.get(media.name || media.path);
        const videoSrc = media.poster ? media.url : `${media.url}#t=0.1`;
        return h("div", {className: "tile video-tile"},
          h("button", {
            type: "button",
            className: "video-thumb-btn",
            title: `Preview ${videoTag}`,
            onclick: () => openMediaPreview(media, {kind: "video", label: videoTag}),
          },
            h("video", {src: videoSrc, poster: media.poster, preload: "metadata", muted: true, playsInline: true, "aria-hidden": "true"}),
            h("span", {className: "video-thumb-play", "aria-hidden": "true"}, "▶")),
          removeButton(field, media.path),
          guideInfo ? h("span", {className: "mg-guide-badge video-guide-badge"}, "3D GUIDE") : null,
          h("div", {className: "video-tile-foot"},
            button(videoTag, () => insertIntoPrompt(videoTag), "tag", {title: `Insert ${videoTag} into prompt`}),
            button("Edit 3D", () => openMotionGuide({editSlotIndex: index + 1, scriptId: guideInfo?.scriptId || null}), "btn sm video-edit-3d",
              {title: guideInfo ? `Edit linked 3D script (${guideInfo.title})` : `Open 3D Motion Guide for ${videoTag}`})));
      }
      const picTag = field === "ref_images" ? `<Picture ${castOffset + index + 1}>` : null;
      const picLabel = picTag || label;
      return h("div", {className: "tile"},
        h("img", {
          src: media.thumb || media.poster, alt: media.name, loading: "lazy",
          title: `Click to preview ${picLabel}`,
          onclick: () => openMediaPreview(media, {kind: "image", label: picLabel}),
        }),
        removeButton(field, media.path),
        picTag ? button(picTag, () => insertIntoPrompt(picTag), "tag", {title: `Insert ${picTag} into prompt`}) : null);
    });
    const drop = h("div", {className: "drop",
      ondragover: (event) => { event.preventDefault(); drop.classList.add("over"); },
      ondragleave: () => drop.classList.remove("over"),
      ondrop: (event) => {
        event.preventDefault();
        drop.classList.remove("over");
        uploadMedia(field, [...event.dataTransfer.files]);
      },
    },
    tiles.length ? h("div", {className: field === "ref_audios" ? "audio-list" : "tiles"}, tiles) : null,
    h("div", {className: "slot-actions"},
      button(list.length && !multiple ? "Replace" : "Upload", async () => uploadMedia(field, await pickFiles(ACCEPT[field], multiple)), "btn sm"),
      field === "ref_videos" && button("+ 3D Guide", () => openMotionGuide(), "btn sm"),
      field === "ref_videos" && button("3D Library", () => openMotionGuide({initialTab: "library"}), "btn sm"),
      canOpenLibrary && button("Media library", () => openLibrary((path, scope) => libraryMedia(sceneUrl(`/media/${field}`), path, scope), kind), "btn sm")));
    return h("div", {className: "slot"}, h("div", {className: "slot-head"}, h("span", {}, label),
      optional ? h("span", {className: "muted"}, "Optional") : null), drop);
  };

  const openMotionGuide = ({editSlotIndex = null, scriptId = null, initialTab = "studio"} = {}) => {
    if (!window.MotionGuideKit) return toast("3D Motion Guide kit is not loaded.", true);
    const item = scene();
    if (!item || item.kind === "media") return;
    const existingVideos = (item.ref_videos || []).map((m, idx) => ({
      index: idx + 1,
      slot: `ref_video_${idx + 1}`,
      tag: `<Video ${idx + 1}>`,
      name: m.name,
      path: m.path,
    }));
    const url = sceneUrl("/motion-guide");
    const originalPrompt = item.prompt || "";
    window.MotionGuideKit.open({
      host: "storyboard",
      contextLabel: `Scene ${item.number}${item.title ? ` · ${item.title}` : ""}`,
      prompt: item.prompt || "",
      duration: Number(item.seconds) || 6.0,
      width: Number(state.board?.canvas?.[0]) || 832,
      height: Number(state.board?.canvas?.[1]) || 480,
      mode: item.mode,
      existingVideos,
      editSlotIndex,
      scriptId,
      initialTab,
      onApply: async ({videoBlob, filename, targetSlotIndex, videoTag, updatedPrompt, linkMedia}) => {
        await flush();
        if (sceneUrl("/motion-guide") !== url || dirty.has(sceneUrl())) {
          throw new Error("Scene changed or has unsaved edits. Reopen the guide after saving.");
        }
        const form = new FormData();
        form.append("file", videoBlob, filename);
        form.append("slot", String(targetSlotIndex));
        form.append("expected_path", existingVideos[targetSlotIndex - 1]?.path || "");
        if (updatedPrompt) {
          form.append("expected_prompt", originalPrompt);
          form.append("prompt", updatedPrompt);
        }
        const data = await request("POST", url, form, {form: true});
        const saved = data.scenes.find((s) => s.id === item.id);
        linkMedia(saved.ref_videos[targetSlotIndex - 1].name);
        if (updatedPrompt) state.previousPrompts.set(item.id, originalPrompt);
        if (state.board?.id === data.id) applyBoard(data, {keepInspector: state.sceneId !== item.id});
        toast(`Attached ${videoTag} to Scene ${item.number}${updatedPrompt ? " and updated its prompt" : ""}.`);
      },
    });
  };
  const libraryMedia = async (url, source, scope = "global") => {
    const body = scope === "project" ? {source, scope} : {source};
    const data = await act(() => request("PUT", url, body), "Added.");
    if (data) applyBoard(data);
  };

  const openLibrary = (onPick, kind = "image", attachLabel = "", {defaultSource = null, includeCast = true} = {}) => {
    const dialog = $("library");
    let limit = 24;
    let selectedPath = null;
    let selectedScope = null;
    let requestSeq = 0;
    const NOUNS = {image: "images", video: "videos", audio: "audio clips"};
    const noun = NOUNS[kind] || "images";
    const projectItems = projectMediaForKind(kind, {includeCast});
    const hasGlobal = Boolean(state.boot?.library) || defaultSource === "global";
    let sourceScope = (defaultSource === "global" && hasGlobal)
      ? "global"
      : defaultSource === "project"
        ? "project"
        : projectItems.length > 0
          ? "project"
          : (hasGlobal ? "global" : "project");

    const grid = h("div", {className: "library-grid"});
    const status = h("p", {className: "small muted", role: "status"}, "");
    const pick = (path, scope) => { dialog.close(); onPick(path, scope, state.manualTakeFit); };
    const attach = attachLabel ? button(attachLabel, () => pick(selectedPath, selectedScope), "btn primary sm", {disabled: true}) : null;
    const sidecar = attach ? h("aside", {className: "library-sidecar", "aria-label": "Selected media preview"}) : null;
    const more = button(`Show more ${noun}`, () => { limit += 24; loadGlobal(); }, "btn sm", {hidden: true});
    const searchLabel = h("span", {}, "");
    const query = h("input", {
      type: "search",
      value: "",
      placeholder: "",
      oninput: () => { if (sourceScope === "project") renderProject(); },
      onkeydown: (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          if (sourceScope === "project") renderProject();
          else loadGlobal();
        }
      },
    });
    const searchBtn = button("Search", () => loadGlobal());

    const renderSidecar = (meta = null) => {
      if (!sidecar) return;
      const isTakePick = kind === "video" && attachLabel === "Add as new take";
      const fitPicker = isTakePick ? h("div", {className: "column", style: "gap:5px"},
        h("span", {className: "small muted"}, "Fit to storyboard canvas"),
        h("div", {className: "segmented two"},
          chip("Resize", state.manualTakeFit === "resize", () => {
            state.manualTakeFit = "resize";
            const sel = $("manual-take-fit");
            if (sel) sel.value = "resize";
            renderSidecar(meta);
          }),
          chip("Crop", state.manualTakeFit === "crop", () => {
            state.manualTakeFit = "crop";
            const sel = $("manual-take-fit");
            if (sel) sel.value = "crop";
            renderSidecar(meta);
          }))) : null;
      if (!meta) {
        sidecar.replaceChildren(...[
          h("strong", {className: "small muted"}, "Selected preview"),
          h("p", {className: "small muted"}, `Select one of the ${noun} on the left to preview details before confirming.`),
          fitPicker,
          attach,
        ].filter(Boolean));
        return;
      }
      const previewMedia = meta.thumb
        ? (kind === "video" && meta.url
          ? posterImg(meta.thumb, meta.url, {alt: meta.name || ""})
          : h("img", {src: meta.thumb, alt: meta.name || ""}))
        : null;
      const previewBox = previewMedia
        ? h("div", {className: "library-sidecar-preview"}, previewMedia)
        : h("div", {className: "library-sidecar-preview mono small muted"}, kind.toUpperCase());
      const audioPlayer = kind === "audio" && meta.url
        ? h("audio", {src: meta.url, controls: true, preload: "none", style: "width:100%;height:32px"})
        : null;
      const note = isTakePick
        ? h("div", {className: "library-sidecar-note"}, "Conforms on CPU to the storyboard size at 24 fps and keeps its last 73 frames for continuation.")
        : null;
      sidecar.replaceChildren(...[
        h("strong", {className: "small muted"}, "Selected preview"),
        previewBox,
        audioPlayer,
        h("div", {className: "library-sidecar-meta"},
          h("strong", {}, meta.name || "Selected item"),
          meta.detail ? h("span", {className: "small muted"}, meta.detail) : null),
        fitPicker,
        note,
        attach,
      ].filter(Boolean));
    };

    const clearSelection = () => {
      if (!attach) return;
      selectedPath = null;
      selectedScope = null;
      attach.disabled = true;
      renderSidecar(null);
    };

    const selectCard = (buttonNode, path, scope, meta = null) => {
      if (!attach) return pick(path, scope);
      grid.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      buttonNode.setAttribute("aria-pressed", "true");
      selectedPath = path;
      selectedScope = scope;
      attach.disabled = false;
      renderSidecar(meta || {name: path, detail: scope === "project" ? "Project Media Library" : "Global Media Library"});
    };

    const renderProject = () => {
      requestSeq += 1;
      more.hidden = true;
      grid.className = "library-grid project-mode";
      clearSelection();
      const q = (query.value || "").trim().toLowerCase();
      const filtered = projectItems.filter((entry) => !q
        || entry.name.toLowerCase().includes(q)
        || entry.usages.some((u) => u.toLowerCase().includes(q)));
      const hint = attach ? " Select an item, then confirm the attachment."
        : onPick ? " Select an item to use it." : "";
      if (filtered.length) {
        status.textContent = `${filtered.length} ${noun} in "${state.board?.name || "this storyboard"}".${hint}`;
      } else if (!projectItems.length) {
        status.textContent = `No ${noun} in this storyboard yet.${hasGlobal ? " Switch to Global Media Library to browse shared assets." : ""}`;
      } else {
        status.textContent = `No matching ${noun} in this storyboard.`;
      }
      grid.replaceChildren(...filtered.map((entry) => {
        const usageText = entry.usages.join(" · ");
        const meta = h("div", {className: "library-card-meta"},
          h("strong", {title: entry.name}, entry.name),
          usageText ? h("span", {className: "small muted library-card-usages", title: usageText}, usageText) : null);
        if (kind === "audio") {
          const head = [h("div", {className: "project-media-thumb mono small"}, "AUDIO"), meta];
          const picker = onPick
            ? button(head, (event) => selectCard(event.currentTarget, entry.path, "project", {name: entry.name, url: entry.url, detail: usageText}),
              "library-audio-pick", {title: `${entry.name} (${usageText})`, "aria-label": entry.name, "aria-pressed": attach ? "false" : null})
            : h("div", {className: "library-card-meta"}, ...head);
          return h("div", {className: "library-project-card library-audio-card"},
            picker,
            entry.url ? h("audio", {src: entry.url, controls: true, preload: "none", "aria-label": entry.name}) : null);
        }
        const preview = entry.kind === "video"
          ? ((entry.thumb ? posterImg(entry.thumb, entry.url, {alt: onPick ? "" : entry.name, loading: "lazy"}) : null)
            || h("div", {className: "project-media-thumb mono small"}, "VIDEO"))
          : h("img", {src: entry.thumb || entry.url, alt: onPick ? "" : entry.name, loading: "lazy"});
        const children = [preview, meta];
        if (!onPick) return h("div", {className: "library-project-card"}, ...children);
        return button(children, (event) => selectCard(event.currentTarget, entry.path, "project", {name: entry.name, thumb: entry.thumb || entry.url, url: entry.url, detail: usageText}),
          "library-project-card", {title: `${entry.name} (${usageText})`, "aria-label": entry.name, "aria-pressed": attach ? "false" : null});
      }));
    };

    const loadGlobal = async () => {
      const seq = ++requestSeq;
      grid.className = "library-grid";
      more.hidden = true;
      status.textContent = "Loading…";
      clearSelection();
      const data = await act(() => request("GET", `${API}/library?kind=${kind}&limit=${limit}&query=${encodeURIComponent(query.value)}`));
      if (!data || seq !== requestSeq || sourceScope !== "global") return;
      const hint = attach ? " Select an item, then confirm the attachment."
        : onPick ? " Select an item to use it." : "";
      status.textContent = `${data.total} matching ${noun}.${hint}`;
      more.hidden = !data.more;
      grid.replaceChildren(...data.items.map((row) => {
        const thumbnail = h("img", {src: row.thumb, alt: onPick ? "" : row.caption, loading: "lazy"});
        const content = kind === "audio"
          ? [thumbnail, h("span", {className: "library-global-caption"}, row.caption)]
          : thumbnail;
        if (!onPick) {
          return kind === "audio" ? h("div", {className: "library-project-card"}, ...content) : thumbnail;
        }
        return button(content, (event) => selectCard(event.currentTarget, row.path, "global", {name: row.caption, thumb: row.thumb, detail: "Global Media Library"}),
          "", {title: row.caption, "aria-label": row.caption, "aria-pressed": attach ? "false" : null});
      }));
    };

    const projectTab = chip(`Project Media Library (${projectItems.length})`, sourceScope === "project", () => setScope("project"));
    const globalTab = hasGlobal ? chip("Global Media Library", sourceScope === "global", () => setScope("global")) : null;

    const syncControls = () => {
      projectTab.setAttribute("aria-pressed", String(sourceScope === "project"));
      if (globalTab) globalTab.setAttribute("aria-pressed", String(sourceScope === "global"));
      if (sourceScope === "project") {
        searchLabel.textContent = `Filter project ${noun}`;
        query.placeholder = "Filter by name or scene…";
        searchBtn.hidden = true;
      } else {
        searchLabel.textContent = `Search library ${noun}`;
        query.placeholder = "Filename, tags or settings";
        searchBtn.hidden = false;
      }
    };

    const setScope = (nextScope) => {
      if (nextScope === sourceScope) return;
      sourceScope = nextScope;
      limit = 24;
      syncControls();
      if (sourceScope === "project") renderProject();
      else loadGlobal();
    };

    dialog.replaceChildren(
      h("div", {className: "library-bar"},
        globalTab
          ? h("div", {className: "segmented two library-source-tabs", role: "group", "aria-label": "Media library source"}, projectTab, globalTab)
          : h("div", {className: "chips"}, projectTab),
        button("Close", () => dialog.close())),
      h("div", {className: "library-head"},
        h("label", {className: "field grow"}, searchLabel, query),
        searchBtn),
      attach
        ? h("div", {className: "library-body"},
          h("div", {className: "library-main"}, status, grid, more),
          sidecar)
        : h("div", {className: "library-main"}, status, grid, more));
    syncControls();
    dialog.showModal();
    if (sourceScope === "project") renderProject();
    else loadGlobal();
  };

  const browseGlobalMedia = () => {
    const item = scene();
    if (item.kind === "media" || item.mode !== "Reference media") return openLibrary(null, "image", "", {defaultSource: "global"});
    const url = sceneUrl("/media/ref_images");
    openLibrary((path, scope) => libraryMedia(url, path, scope), "image", `Add image to Scene ${item.number}`, {defaultSource: "global"});
  };

  // Long work -------------------------------------------------------------
  const startGeneration = async (body) => {
    if (!(await ensureSaved("generate"))) return;
    const data = await act(() => request("POST", boardUrl("/generate"), body));
    if (data) followRun(data.run, {started: true});
    renderStage();
    renderStrip();
    renderStripActions();
  };
  const joinPreview = async () => {
    if (!(await ensureSaved("render preview"))) return;
    const data = await act(() => request("POST", boardUrl("/join"), {
      include_outdated: state.includeOutdated,
      export: false,
    }), "Rendering seamless preview…");
    if (data) {
      state.pendingJoinPreview = true;
      followRun(data.run, {started: true});
    }
    renderStripActions();
  };
  const exportToMedia = async ({confirmed = false} = {}) => {
    if (!(await ensureSaved("export"))) return;
    const allScenes = scenes();
    const missing = allScenes.filter((item) => {
      const tk = (item.takes || []).find((t) => t.id === item.in_use);
      return !tk || tk.missing;
    });
    if (missing.length) {
      toast(`Cannot export: ${missing.length} scene(s) are missing active video media (Scene ${missing.map((s) => s.number).join(", ")}).`, true);
      return;
    }
    const outdated = allScenes.filter((item) => item.state === "outdated");
    if (outdated.length && !confirmed) {
      const [w, hVal] = state.board.canvas || [0, 0];
      state.confirmExport = {
        canvas: w && hVal ? `${w}×${hVal}` : "default",
        total: state.board.total || "",
        totalScenes: allScenes.length,
        subtitled: subtitleTakes().length,
        outdatedCount: outdated.length,
        outdatedLabels: outdated.map((s) => `Scene ${s.number}`).join(", "),
      };
      renderStage();
      return;
    }
    state.confirmExport = null;
    const hasSubtitles = subtitleTakes().length > 0;
    const data = await act(() => request("POST", boardUrl("/join"), {
      include_outdated: outdated.length > 0 ? true : state.includeOutdated,
      export: true,
      burn_subtitles: state.burnSubtitles && hasSubtitles,
      ...(hasSubtitles ? {
        subtitle_options: getRichSubtitleOptions(),
      } : {}),
      ...(state.exportTranslation && hasSubtitles ? {translation: translationOptions()} : {}),
    }));
    if (data) followRun(data.run, {started: true});
    renderStage();
    renderStripActions();
  };
  const startSubtitles = async (force = false, target = null) => {
    const body = {force: Boolean(force)};
    if (target?.sceneId) body.scene_id = target.sceneId;
    if (target?.takeId) body.take_id = target.takeId;
    const data = await act(() => request("POST", boardUrl("/subtitles"), body));
    if (data) {
      followRun(data.run, {started: true});
      if (!data.run.active) {
        state.subtitleCuesKey = null;
        await refreshBoard();
      }
    }
    renderStage();
    renderStripActions();
    if (state.panel === "subtitles") renderInspector();
  };
  const interrupt = async () => {
    const data = await act(() => request("POST", boardUrl("/interrupt")));
    if (data) toast(data.message);
  };
  const stopAfterScene = async () => {
    const data = await act(() => request("POST", boardUrl("/stop-after-scene")));
    if (data) {
      if (data.run) followRun(data.run);
      toast(data.message);
      renderStripActions();
    }
  };

  // Auto render ------------------------------------------------------------
  const AUTO_POLL_MS = 3000;
  const autoKey = (auto) => auto
    ? JSON.stringify([auto.id, auto.active, auto.stopping, auto.current, auto.items.map((item) => [item.state, item.detail])])
    : "";
  const loadAuto = async () => {
    let data;
    try {
      data = await request("GET", `${API}/auto`);
    } catch (error) {
      toast(error.message, true);
      return;
    }
    state.autoBoards = data.boards;
    followAuto(data.auto, {render: true});
  };
  const followAuto = (auto, {render = false} = {}) => {
    const before = state.auto;
    const changed = autoKey(auto) !== autoKey(before);
    state.auto = auto;
    if (auto?.active && !state.autoTimer) state.autoTimer = setTimeout(pollAuto, AUTO_POLL_MS);
    if (!state.board) return;
    const sameQueue = before && auto && before.id === auto.id;
    if (sameQueue && before.active && !auto.active) announceAuto(auto);
    // The page moves on with the queue while it shows the storyboard the queue just left,
    // but not away from a new storyboard being written.
    if (sameQueue && auto.active && auto.current && before.current !== auto.current
        && state.board.id === before.current && !$("editor").hidden) {
      openBoard(auto.current);
    } else if (changed && auto && (auto.current === state.board.id || before?.current === state.board.id)
               && !state.run?.active) {
      // A run the queue started here since this page last looked.
      refreshBoard();
    }
    if (render || changed || Boolean(before?.active) !== Boolean(auto?.active)) {
      renderTopbar();
      if (state.panel === "auto") renderInspector();
    } else {
      const summary = $("auto-state");
      if (summary && auto?.active) summary.textContent = autoSummary();
      const status = $("auto-status");
      if (status && auto?.status) status.textContent = auto.status;
    }
  };
  const pollAuto = async () => {
    state.autoTimer = null;
    let auto;
    try {
      ({auto} = await request("GET", `${API}/auto?boards=false`));
    } catch {
      state.autoTimer = setTimeout(pollAuto, AUTO_POLL_MS * 2);
      return;
    }
    const wasActive = state.auto?.active;
    followAuto(auto);
    // Finished: the list's counts changed.
    if (wasActive && !auto?.active && state.panel === "auto") loadAuto();
  };
  const announceAuto = (auto) => {
    const count = (name) => auto.items.filter((item) => item.state === name).length;
    const parts = [`${count("exported")} exported`];
    if (count("incomplete")) parts.push(`${count("incomplete")} not exported (scenes need input)`);
    if (count("failed")) parts.push(`${count("failed")} failed`);
    if (count("stopped")) parts.push(`${count("stopped")} stopped`);
    toast(`Auto render finished: ${parts.join(", ")}.`, Boolean(count("failed") || auto.error));
  };
  const startAuto = async (options = {}) => {
    if (!(await ensureSaved("start auto render"))) return;
    const ids = state.autoBoards.filter((board) => state.autoSelected.has(board.id)).map((board) => board.id);
    const data = await act(() => request("POST", `${API}/auto`, {ids, ...options}), "Auto render started.");
    if (!data) return;
    state.autoSelected.clear();
    followAuto(data.auto, {render: true});
    const first = data.auto.current || data.auto.items[0]?.id;
    if (first && first !== state.board.id) openBoard(first);
  };
  const stopAuto = async () => {
    const data = await act(() => request("POST", `${API}/auto/stop`));
    if (!data) return;
    toast(data.message);
    followAuto(data.auto, {render: true});
  };
  const resumeAuto = async () => {
    if (!(await ensureSaved("resume auto render"))) return;
    const data = await act(() => request("POST", `${API}/auto/resume`), "Resumed auto render.");
    if (!data) return;
    followAuto(data.auto, {render: true});
    const first = data.auto.current || data.auto.items.find((item) => item.state === "waiting")?.id;
    if (first && first !== state.board.id) openBoard(first);
  };

  // Runs already reported in this tab, so a reload or a board switch doesn't repeat them.
  const ANNOUNCED_KEY = "h3-storyboard-announced";
  const announced = new Set((() => {
    try { return JSON.parse(stored.get(ANNOUNCED_KEY)) || []; } catch { return []; }
  })());
  const followRun = (run, {started = false} = {}) => {
    const changed = run?.id !== state.run?.id;
    state.run = run;
    syncInspectorGenerate();
    if (changed) state.seenRevision = started || run?.active ? 0 : run?.revision ?? null;
    if (run?.active && !state.pollTimer) state.pollTimer = setTimeout(poll, POLL_MS);
    // A run that ended while this page wasn't watching still reports, once.
    if (run && !run.active && !announced.has(run.id)) announce(run);
  };
  const announce = (run) => {
    announced.add(run.id);
    stored.set(ANNOUNCED_KEY, JSON.stringify([...announced].slice(-50)));
    if (run.error) toast(run.error, true);
    else if (run.message || run.status) toast(run.message || run.status);
    const requestedPreview = state.pendingJoinPreview && run.kind === "join";
    if (run.kind === "join") state.pendingJoinPreview = false;
    if (run.result_url && (requestedPreview || !$("full-video").querySelector(".full-video-viewport"))) {
      showJoinedVideo(run);
    }
  };
  const poll = async () => {
    state.pollTimer = null;
    if (!state.board) return;
    const boardId = state.board.id;
    let run = null;
    try {
      ({run} = await request("GET", boardUrl("/run")));
    } catch {
      // The next poll tries again; a run doesn't depend on this page.
      state.pollTimer = setTimeout(poll, POLL_MS * 2);
      return;
    }
    if (state.board.id !== boardId) return;
    const revised = run && run.revision !== state.seenRevision;
    const sceneChanged = run?.scene_id !== state.run?.scene_id;
    followRun(run);
    if (revised) {
      state.seenRevision = run.revision;
      if (run.kind === "subtitles") state.subtitleCuesKey = null;
      await refreshBoard();
      if (run.kind === "subtitles" && state.panel === "subtitles") renderInspector();
    } else {
      // Only what changed: a rebuilt button loses a click landing on it.
      const status = $("run-status");
      if (status) status.textContent = run.status;
      if (sceneChanged) renderStrip();
    }
  };

  // Starting --------------------------------------------------------------
  const parseScenes = (text) => {
    const pattern = /^[ \t]*---(?:[ \t]*(\d+)[ \t]*---)?[ \t]*\r?$/gm;
    const found = [];
    let seconds = null;
    let start = 0;
    for (const match of text.matchAll(pattern)) {
      const prompt = text.slice(start, match.index).trim();
      if (prompt) { found.push([prompt, seconds]); seconds = null; }
      if (match[1] !== undefined) seconds = Number(match[1]);
      start = match.index + match[0].length;
    }
    const prompt = text.slice(start).trim();
    if (prompt) found.push([prompt, seconds]);
    return found;
  };

  const showStart = () => {
    flush();
    closeFullVideo();
    clearTimeout(state.reviewTimer);
    state.reviewTimer = null;
    $("editor").hidden = true;
    const root = $("start");
    root.hidden = false;
    let connect = "flow";
    let previousStory = null;
    const name = h("input", {placeholder: "Rooftop chase", maxLength: 120});
    const story = h("textarea", {rows: 14, placeholder: "---8---\n\nWide shot over neon rooftops at dusk. Mei stands at the edge as sirens close in.\n\n---6---\n\nShe sprints and leaps across the gap to the next roof.\n\n---5---\n\nClose-up: she lands hard and catches her breath.", oninput: () => preview()});
    const usual = h("input", {type: "range", min: state.boot.seconds[0], max: state.boot.seconds[1], step: 1, value: 10,
      oninput: () => { usualLabel.textContent = `Usual scene length: ${usual.value} s`; preview(); }});
    const usualLabel = h("span", {}, "Usual scene length: 10 s");
    const count = h("input", {type: "number", min: 2, max: 24, value: 5});
    const previewRoot = h("div", {style: "display:contents"});
    const connectChips = h("div", {className: "chip-grid two"});
    const status = h("p", {className: "small muted", role: "status"});
    const undoBtn = button("Undo rewrite", () => {
      if (previousStory === null) return;
      story.value = previousStory;
      previousStory = null;
      undoBtn.hidden = true;
      status.textContent = "Restored your original story.";
      preview();
    }, "btn sm", {hidden: true});
    const renderConnect = () => connectChips.replaceChildren(
      chip("Continue one into the next", connect === "flow", () => { connect = "flow"; renderConnect(); preview(); }),
      chip("Every scene starts fresh", connect === "cut", () => { connect = "cut"; renderConnect(); preview(); }));
    const preview = () => {
      const found = parseScenes(story.value);
      const overlapSec = 39 / 24;
      const total = found.reduce((sum, [, sec], idx) => {
        const len = sec ?? Number(usual.value);
        return sum + Math.max(0.5, idx > 0 && connect === "flow" ? len - overlapSec : len);
      }, 0);
      previewRoot.replaceChildren(
        h("div", {className: "row"}, h("h3", {}, `${found.length} ${found.length === 1 ? "scene" : "scenes"}`),
          h("span", {className: "mono small muted"}, formatTimecode(total))),
        ...found.flatMap(([text, sec], index) => {
          const len = sec ?? Number(usual.value);
          const added = index > 0 && connect === "flow" ? Math.max(0.5, len - overlapSec) : len;
          const durLabel = index > 0 && connect === "flow"
            ? `${len}s (+${Number(added.toFixed(1))}s)`
            : `${len}s`;
          return [
            index > 0 ? h("span", {className: `start-conn mono ${connect === "cut" ? "cut" : ""}`},
              connect === "flow" ? "CONTINUE" : "CUT") : null,
            h("article", {className: "card"},
              h("div", {className: "card-head"},
                h("span", {}, `Scene ${index + 1} · ${index === 0 ? "Opening" : connect === "flow" ? "Continues" : "Fresh start"}`),
                h("span", {className: "mono muted"}, durLabel)),
              h("p", {}, text)),
          ].filter(Boolean);
        }));
    };
    const soundstageSlot = h("div", {className: "start-soundstage", hidden: true});
    const loadSoundstageProjects = async () => {
      try {
        const res = await request("GET", `${API}/soundstage-projects`);
        const projects = res?.projects || [];
        if (!projects.length || $("start").hidden) return;
        const pick = h("select", {"aria-label": "Soundstage project"},
          projects.map((p) => h("option", {value: p.name}, p.name + (p.has_result ? " · Rendered" : ""))));
        const importBtn = button("Import from Soundstage", async () => {
          importBtn.disabled = true;
          const data = await act(
            () => request("POST", `${API}/boards/from-soundstage`, {project: pick.value, seconds: Number(usual.value)}),
            `Created storyboard from Soundstage project "${pick.value}".`,
          );
          importBtn.disabled = false;
          if (data) adoptBoard(data);
        }, "btn quiet sm");
        soundstageSlot.hidden = false;
        soundstageSlot.replaceChildren(
          h("div", {className: "start-writer-bar"},
            h("label", {className: "field grow"}, "Or import a Soundstage project", pick),
            importBtn));
      } catch { /* Soundstage project listing is optional. */ }
    };
    const rewrite = async (event) => {
      const control = event.currentTarget;
      const before = story.value;
      control.disabled = true;
      status.textContent = "Rewriting…";
      const data = await act(() => request("POST", `${API}/rewrite`, {story: story.value, connect, seconds: Number(usual.value), count: Number(count.value), writer: writerSettings()}));
      control.disabled = false;
      status.textContent = "";
      if (!data) return;
      previousStory = before;
      undoBtn.hidden = false;
      story.value = data.story;
      status.textContent = `Wrote ${count.value} scenes; each ---N--- line gives the next scene's length. Review or edit them, then choose Create storyboard.`;
      preview();
    };
    const create = async () => {
      const data = await act(() => request("POST", `${API}/boards`, {name: name.value, story: story.value, connect, seconds: Number(usual.value)}),
        "Storyboard created. Check each scene, then generate it.");
      if (data) adoptBoard(data);
    };
    root.replaceChildren(
      h("header", {className: "topbar"},
        h("h1", {}, "New storyboard"), h("div", {className: "grow"}),
        state.boot.boards.length ? button("Cancel", () => openBoard(state.board?.id || state.boot.boards[0].id)) : null,
        button("Create storyboard", create, "btn primary")),
      h("div", {className: "start-grid"},
        h("main", {className: "start-form"},
          h("label", {className: "field"}, "Name", name),
          h("label", {className: "field grow"}, "Story", story),
          h("p", {className: "small muted"}, "Enter a full story or short idea, then use Rewrite / extend into scenes. Or separate your own scenes with --- on its own line; ---6--- also makes the scene after it 6 seconds long."),
          h("div", {className: "start-writer-bar"},
            h("label", {className: "field grow"}, usualLabel, usual),
            h("label", {className: "field", style: "width:120px"}, "Scenes to write", count),
            button("Rewrite / extend into scenes", rewrite, "btn quiet"),
            undoBtn),
          soundstageSlot,
          status, writerForm()),
        h("aside", {className: "start-preview", "aria-label": "Scene preview"},
          h("h2", {}, "Scene breakdown"),
          h("fieldset", {}, h("legend", {}, "How should the scenes connect?"), connectChips),
          previewRoot,
          h("p", {className: "small muted"}, state.boot.gpu
            ? "Videos use your current MiniMax H3 settings, kept for this storyboard so every scene matches. Prompts and pictures are saved on this server."
            : "Videos use MiniMax H3's default settings, kept for this storyboard so every scene matches. To use your own, open the storyboard on the GPU endpoint and choose Storyboard settings › Use my current MiniMax H3 settings."))));
    renderConnect();
    preview();
    loadSoundstageProjects();
    name.focus();
  };

  // Boards ----------------------------------------------------------------
  const adoptBoard = (data) => {
    state.boot.boards = [{id: data.id, name: data.name, generated: Boolean(data.generated)},
      ...state.boot.boards.filter((row) => row.id !== data.id)];
    showBoard(data);
  };
  const showBoard = (data, preferredScene) => {
    closeFullVideo();
    clearPendingPosterQueue();
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
    clearTimeout(state.reviewTimer);
    state.reviewTimer = null;
    state.run = null;
    state.board = data;
    state.undoStack = [];
    state.redoStack = [];
    checkDraftRecovery(data);
    state.previewKey = null;
    state.stripKey = null;
    state.topbarKey = null;
    state.pendingJoinPreview = false;
    resetSceneViewState();
    state.storage = null;
    // Auto render follows the queue from board to board, so its panel stays open.
    state.panel = state.panel === "auto" ? "auto" : null;
    clearPanelState();
    stored.set("h3-storyboard-board", data.id);
    const saved = preferredScene || stored.get("h3-storyboard-scene");
    state.sceneId = data.scenes.some((item) => item.id === saved) ? saved : data.scenes[0].id;
    if (preferredScene) stored.set("h3-storyboard-scene", state.sceneId);
    followRun(data.run ?? null);
    $("start").hidden = true;
    $("editor").hidden = false;
    applyLayoutPrefs();
    initInspectorResizer();
    render();
    revealSelectedFrame();
  };
  const openBoard = async (storyboardId, preferredScene) => {
    await flush();
    const data = await act(() => request("GET", `${API}/boards/${storyboardId}`));
    if (data) showBoard(data, preferredScene);
  };

  // In the tab, the frame sizes to fit the active view so only the parent window scrolls.
  // It never ends above the window's bottom edge: that would move the page under the reader,
  // so a shorter view gives the space back as they scroll up.
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame || frame.offsetParent === null) return;
    const active = $("editor").hidden ? $("start") : $("editor");
    let height = Math.max(860, Math.ceil(active.getBoundingClientRect().height));
    let scrollY = null;
    try {
      scrollY = window.parent.scrollY;
      const toWindowBottom = Math.ceil(window.parent.innerHeight - frame.getBoundingClientRect().top);
      height = Math.max(height, Math.min(frame.offsetHeight, toWindowBottom));
    } catch { /* Framed by another origin. */ }
    if (Math.abs(height - frame.offsetHeight) > 2) {
      frame.style.height = `${height}px`;
      if (scrollY !== null) {
        try { window.parent.scrollTo({top: scrollY, behavior: "instant"}); } catch { /* Framed by another origin. */ }
      }
    }
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };


  const start = async () => {
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    window.addEventListener("beforeunload", flushNow);
    // Anything that changes a view's height reaches the frame, or the frame would clip it.
    const views = new ResizeObserver(queueFit);
    views.observe($("editor"));
    views.observe($("start"));
    window.addEventListener("resize", () => {
      applyLayoutPrefs();
      queueFit();
    });
    try {
      window.parent.addEventListener("scroll", queueFit, {passive: true});
    } catch { /* Framed by another origin. */ }
    try {
      state.boot = await request("GET", `${API}/boot`);
      watchGlobalLlm?.((llm) => {
        if (state.boot) state.boot.global_llm = llm;
        if (state.panel === "settings" || state.panel === "subtitles") renderInspector();
      });
      $("gpu-note").hidden = state.boot.gpu;
      state.auto = state.boot.auto ?? null;
      if (state.auto?.active) state.autoTimer = setTimeout(pollAuto, AUTO_POLL_MS);
      const boards = state.boot.boards;
      if (!boards.length) {
        showStart();
      } else {
        const params = new URLSearchParams(window.location.search);
        const target = params.get("board");
        const saved = stored.get("h3-storyboard-board");
        if (boards.some((row) => row.id === target)) {
          await openBoard(target, params.get("scene"));
        } else {
          await openBoard(boards.some((row) => row.id === saved) ? saved : boards[0].id);
        }
      }
    } catch (error) {
      toast(error.message, true);
    }
    $("loading").hidden = true;
    window.MotionGuideKit?.registry?.sync?.().then((changed) => {
      if (changed && state.board) renderInspector();
    });
  };
  const {
    castPanel, versionsPanel, autoSummary, autoPanel, writerSettings,
    subtitleLanguage, subtitleTranslator, translationOptions,
    subtitlesStudioPanel, writerForm, settingsPanel,
  } = globalThis.H3StoryboardPanels.createStoryboardPanels({
    state, h, $, button, chip, toast, stored, act, request, boardUrl,
    scenes, scene, closePanel, applyBoard, adoptBoard, flush, ensureSaved, dirty,
    openBoard, showStart, pickFiles, openLibrary, collectProjectMedia,
    projectMediaForKind, browseGlobalMedia, posterImg, queueSave,
    renderPreview, renderInspector, renderTopbar, translateScene, translateBoard,
    syncSubtitleVisibility, getRichSubtitleOptions, applyRichSubtitleOptions, startAuto, stopAuto, resumeAuto, loadStorage,
    startSubtitles, interrupt, exportToMedia, shownTake, savedTranslation, matchResolution,
    pendingTranslations, translationKey, bulkTranslations, bulkTranslationKey,
  });

  start();
})();
