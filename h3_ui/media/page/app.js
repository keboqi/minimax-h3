"use strict";
// The Media page. The server owns the library, annotations, deletion checks and long work; this draws what it answers.
(() => {
  const API = "/media/api";
  const {$, h, createClient, createToast, copyToClipboard} = globalThis.H3PageCommon;
  const {request, post: rawPost} = createClient(API);
  const post = (path, body = {}) => rawPost(path, body);
  const query = (params) => new URLSearchParams(params).toString();
  const {toast, guard} = createToast({duration: 3500, errorDuration: 6000});

  const STAR_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M12 3.5l2.6 5.3 5.9.9-4.3 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8-4.3-4.1 5.9-.9z"></path></svg>';
  const AUDIO_WAVE_SVG = '<svg viewBox="0 0 220 56" fill="none" role="img" aria-label="Audio waveform preview">'
    + '<rect x="6" y="24" width="4" height="8" rx="2" fill="currentColor" opacity="0.5"></rect>'
    + '<rect x="14" y="17" width="4" height="22" rx="2" fill="currentColor" opacity="0.7"></rect>'
    + '<rect x="22" y="10" width="4" height="36" rx="2" fill="currentColor"></rect>'
    + '<rect x="30" y="19" width="4" height="18" rx="2" fill="currentColor" opacity="0.82"></rect>'
    + '<rect x="38" y="5" width="4" height="46" rx="2" fill="currentColor"></rect>'
    + '<rect x="46" y="13" width="4" height="30" rx="2" fill="currentColor" opacity="0.9"></rect>'
    + '<rect x="54" y="21" width="4" height="14" rx="2" fill="currentColor" opacity="0.7"></rect>'
    + '<rect x="62" y="9" width="4" height="38" rx="2" fill="currentColor"></rect>'
    + '<rect x="70" y="15" width="4" height="26" rx="2" fill="currentColor" opacity="0.9"></rect>'
    + '<rect x="78" y="22" width="4" height="12" rx="2" fill="currentColor" opacity="0.65"></rect>'
    + '<rect x="86" y="11" width="4" height="34" rx="2" fill="currentColor"></rect>'
    + '<rect x="94" y="4" width="4" height="48" rx="2" fill="currentColor"></rect>'
    + '<rect x="102" y="14" width="4" height="28" rx="2" fill="currentColor" opacity="0.85"></rect>'
    + '<rect x="110" y="20" width="4" height="16" rx="2" fill="currentColor" opacity="0.75"></rect>'
    + '<rect x="118" y="8" width="4" height="40" rx="2" fill="currentColor"></rect>'
    + '<rect x="126" y="16" width="4" height="24" rx="2" fill="currentColor" opacity="0.8"></rect>'
    + '<rect x="134" y="23" width="4" height="10" rx="2" fill="currentColor" opacity="0.45"></rect>'
    + '<rect x="142" y="13" width="4" height="30" rx="2" fill="currentColor" opacity="0.6"></rect>'
    + '<rect x="150" y="7" width="4" height="42" rx="2" fill="currentColor" opacity="0.7"></rect>'
    + '<rect x="158" y="17" width="4" height="22" rx="2" fill="currentColor" opacity="0.55"></rect>'
    + '<rect x="166" y="21" width="4" height="14" rx="2" fill="currentColor" opacity="0.45"></rect>'
    + '<rect x="174" y="11" width="4" height="34" rx="2" fill="currentColor" opacity="0.65"></rect>'
    + '<rect x="182" y="18" width="4" height="20" rx="2" fill="currentColor" opacity="0.55"></rect>'
    + '<rect x="190" y="23" width="4" height="10" rx="2" fill="currentColor" opacity="0.4"></rect>'
    + '<rect x="198" y="15" width="4" height="26" rx="2" fill="currentColor" opacity="0.55"></rect>'
    + '<rect x="206" y="25" width="4" height="6" rx="2" fill="currentColor" opacity="0.4"></rect>'
    + '</svg>';
  const NOUN = {All: "media item", Video: "video", Image: "image", Audio: "audio"};

  const readSavedDensity = () => {
    try { return localStorage.getItem("h3_media_density") === "compact" ? "compact" : "comfort"; }
    catch { return "comfort"; }
  };
  const VALID_LAYOUTS = new Set(["catalog", "stage", "table"]);
  const DEFAULT_SPLIT_WIDTHS = {catalog: 430, stage: 380, table: 380};
  const readSavedLayout = () => {
    try {
      const saved = localStorage.getItem("h3_media_layout");
      return VALID_LAYOUTS.has(saved) ? saved : "catalog";
    } catch { return "catalog"; }
  };
  const readSavedSplitWidth = (layout) => {
    try {
      const val = Number(localStorage.getItem(`h3_media_split_width_${layout}`));
      if (Number.isFinite(val) && val >= 310 && val <= 760) return Math.round(val);
    } catch { /* Storage unavailable. */ }
    return DEFAULT_SPLIT_WIDTHS[layout] || 430;
  };
  const formatBytesCompact = (bytes) => {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return "";
    if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(1)} GB`;
    if (n >= 1024 ** 2) return `${(n / (1024 ** 2)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(n / 1024))} KB`;
  };

  const app = {
    boot: null, source: "local", remote: null, remoteScan: null, remoteDialogMode: "url", remoteSwitchOnConnect: false,
    tsPeers: [], tsSelectedPeerId: null,
    mode: "All", query: "", favorite: false, engine: "", sort: "newest", limit: 48, total: 0,
    density: readSavedDensity(),
    layout: readSavedLayout(),
    splitWidths: {
      catalog: readSavedSplitWidth("catalog"),
      stage: readSavedSplitWidth("stage"),
      table: readSavedSplitWidth("table"),
    },
    inspectorOpen: {catalog: true, stage: true, table: true},
    stageZoom: "fit",
    stageBgByKind: {image: "dark", layered: "grid", svg: "light"},
    stageRate: 1,
    stageLoop: false,
    counts: {Video: 0, Image: 0, Audio: 0}, view: "browse", compareZoom: "fit", diffOnly: false,
    items: [], selected: null, item: null, tab: "details", stage: "audio", batch: null,
    pair: {kind: null, a: null, b: null}, pairMessage: null,
    runs: {}, seen: {}, baselined: false, polling: false, results: null,
  };

  // Helpers -------------------------------------------------------------------
  const isRemote = () => app.source === "remote";
  const canManage = () => !isRemote() || Boolean(app.remote?.manage);
  const hasActiveFilters = () => Boolean(app.query || app.favorite || app.engine);

  const batchEnhanceMode = () => {
    if (isRemote() || !app.boot?.enhance.on) return null;
    if (app.batch?.size) {
      const kinds = new Set(Array.from(app.batch.values(), (it) => it.mode || app.mode));
      if (kinds.size !== 1) return null;
      const [only] = kinds;
      return app.boot.enhance.methods[only]?.length ? only : null;
    }
    return app.mode !== "All" && app.boot.enhance.methods[app.mode]?.length ? app.mode : null;
  };

  const downloadUrlFor = (entry) => {
    const mode = entry.mode || app.mode;
    if (isRemote() || entry.remote) {
      return `${API}/remote/file?${query({c: app.remote?.id || "", mode, path: entry.path, download: "1"})}`;
    }
    if (entry.layered) {
      return `${API}/layers/png?${query({path: entry.path, download: "1"})}`;
    }
    return `${API}/file?${query({mode, path: entry.path, download: "1"})}`;
  };

  const parseCardMeta = (item) => {
    const rawParts = String(item.caption || "").split(" · ").map((part) => part.trim()).filter(Boolean);
    const engine = item.engine || rawParts[0] || item.mode || app.mode;
    const rest = rawParts.filter((part, index) => part !== item.name && !(index === 0 && part === engine));
    return {engine, meta: rest.join(" · ") || item.caption || item.mode || app.mode};
  };

  const syncFilterChrome = () => {
    const active = hasActiveFilters();
    $("reset-filters").hidden = !active;
    $("empty-reset").hidden = !active;
    $("query-clear").hidden = !$("query").value;
    $("favorite-only").setAttribute("aria-pressed", String(app.favorite));
  };

  let remoteApi = null;
  const syncSourceChrome = () => {
    const remote = isRemote();
    const conn = app.remote;
    $("source-local").setAttribute("aria-pressed", String(!remote));
    $("source-remote").setAttribute("aria-pressed", String(remote));
    $("remote-dot").hidden = !conn;
    $("source-remote-label").textContent = conn ? conn.label : "Remote";
    $("remote-open-label").textContent = conn ? "Remote ✓" : "Remote…";
    $("add-open").hidden = remote;
    $("upkeep-open").hidden = remote;
    $("empty-add").hidden = remote;
    if (remoteApi) remoteApi.syncRemoteBanner();
    else $("remote-banner").hidden = !remote;
  };

  const clampSplitWidth = (px) => {
    const work = $("browse-workarea");
    const avail = work?.clientWidth || window.innerWidth || 1280;
    const maxW = Math.min(720, Math.max(420, Math.floor(avail * 0.62)));
    return Math.min(maxW, Math.max(310, Math.round(px)));
  };

  const applyInspectorWidth = (px, {save = false} = {}) => {
    const layout = app.layout;
    const width = clampSplitWidth(px ?? app.splitWidths[layout] ?? DEFAULT_SPLIT_WIDTHS[layout]);
    app.splitWidths[layout] = width;
    const work = $("browse-workarea");
    if (work) work.style.setProperty("--inspector-width", `${width}px`);
    const tier = width >= 520 ? "Wide" : width < 380 ? "Compact" : "Balanced";
    const roleLabel = layout === "stage" ? "Finishing Rail" : layout === "table" ? "Quick Inspect" : "Inspector";
    if ($("inspector-pin-label")) $("inspector-pin-label").textContent = `${roleLabel} · ${tier}`;
    if ($("inspector-width-readout")) $("inspector-width-readout").textContent = `${width}px`;
    const activePreset = width >= 520 ? "wide" : width < 380 ? "compact" : "balanced";
    for (const btn of $("inspector-width-presets")?.querySelectorAll("button[data-width-preset]") || []) {
      btn.setAttribute("aria-pressed", String(btn.dataset.widthPreset === activePreset));
    }
    if (save) {
      try { localStorage.setItem(`h3_media_split_width_${layout}`, String(width)); } catch { /* Storage unavailable. */ }
    }
  };

  const formatClock = (seconds) => {
    const s = Number(seconds);
    if (!Number.isFinite(s) || s < 0) return "0:00";
    const whole = Math.floor(s);
    const hrs = Math.floor(whole / 3600);
    const mins = Math.floor((whole % 3600) / 60);
    const secs = whole % 60;
    return hrs > 0
      ? `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`
      : `${mins}:${String(secs).padStart(2, "0")}`;
  };

  let stagePan = {x: 0, y: 0};
  const applyStagePan = () => {
    const mount = $("stage-hero-mount");
    if (!mount) return;
    mount.style.setProperty("--pan-x", `${Math.round(stagePan.x)}px`);
    mount.style.setProperty("--pan-y", `${Math.round(stagePan.y)}px`);
  };
  const resetStagePan = () => {
    stagePan = {x: 0, y: 0};
    applyStagePan();
  };

  const resolveStageMediaKind = () => {
    const item = app.item;
    if (!item) {
      const listed = app.items.find((it) => it.path === app.selected);
      if (!listed) return "empty";
      const m = listed.mode || app.mode;
      if (m === "Video") return "video";
      if (m === "Audio") return "audio";
      if (listed.model3d) return "model3d";
      if (listed.svg) return "svg";
      if (listed.layered) return "layered";
      return "image";
    }
    const views = item.views || {};
    if (views.dub) return "dub";
    if (views.soundstage || views.stage) return "soundstage";
    if (item.mode === "Video") return "video";
    if (item.mode === "Audio") return "audio";
    if (item.model3d) return "model3d";
    if (item.svg) return "svg";
    if (item.layered) return "layered";
    return "image";
  };

  const STAGE_KIND_LABELS = {
    image: "Image",
    layered: "Layered",
    svg: "Vector SVG",
    model3d: "3D Object",
    video: "Video",
    audio: "Audio",
    dub: "Dubbing",
    soundstage: "Soundstage",
  };

  const syncStagePlaybackProps = () => {
    const media = $("preview")?.querySelector("video, audio");
    if (!media) return;
    try { media.playbackRate = app.stageRate || 1; } catch { /* Unsupported rate. */ }
    media.loop = Boolean(app.stageLoop);
  };

  const applyStageMediaAdaptation = () => {
    const mount = $("stage-hero-mount");
    if (!mount) return;
    const kind = resolveStageMediaKind();
    const isImageLike = kind === "image" || kind === "layered" || kind === "svg";
    const isTimeMedia = kind === "video" || kind === "audio";
    const item = app.item;
    const views = item?.views || {};
    const showStageVideo = Boolean(views.stage) && (!views.switch || app.stage === "video");

    mount.dataset.mediaKind = kind;
    mount.dataset.stageMode = kind === "soundstage" ? (showStageVideo ? "video" : "audio") : "";
    mount.dataset.zoom = isImageLike ? app.stageZoom : "fit";
    const bg = isImageLike ? (app.stageBgByKind[kind] || "dark") : "";
    mount.dataset.stageBg = bg;

    const badge = $("stage-kind-badge");
    if (badge) {
      badge.hidden = kind === "empty";
      badge.dataset.kind = kind;
      badge.textContent = STAGE_KIND_LABELS[kind] || "";
    }
    if ($("stage-zoom-group")) $("stage-zoom-group").hidden = !isImageLike;
    if ($("stage-bg-group")) {
      $("stage-bg-group").hidden = !isImageLike;
      for (const btn of $("stage-bg-group").querySelectorAll("button[data-stage-bg]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.stageBg === bg));
      }
    }
    if ($("stage-playback-group")) {
      $("stage-playback-group").hidden = !isTimeMedia;
      for (const btn of $("stage-rate-group")?.querySelectorAll("button[data-stage-rate]") || []) {
        btn.setAttribute("aria-pressed", String(Number(btn.dataset.stageRate) === Number(app.stageRate)));
      }
      if ($("stage-loop-toggle")) {
        $("stage-loop-toggle").setAttribute("aria-pressed", String(Boolean(app.stageLoop)));
      }
    }
    if ($("stage-open-layers")) $("stage-open-layers").hidden = !(kind === "layered" && !isRemote() && item?.layered);
    if ($("stage-open-svg")) $("stage-open-svg").hidden = !(kind === "svg" && item?.svg);
    if ($("stage-open-glb")) $("stage-open-glb").hidden = !(kind === "model3d" && item?.model3d);
    if ($("stage-fullscreen")) $("stage-fullscreen").hidden = kind === "empty" || kind === "audio";
    if ($("stage-audio-deck")) $("stage-audio-deck").hidden = !(kind === "audio" && app.layout === "stage" && item);

    const hint = $("stage-keys-hint");
    if (hint) {
      hint.textContent = kind === "model3d"
        ? "Drag to orbit · Right/Shift-drag pan · Scroll zoom · Dbl-click reset · ←/→ Step · S Star"
        : isImageLike
          ? "←/→ Step · Dbl-click Zoom · Drag pan at 200% · S Star · E Enhance · F Fullscreen"
          : isTimeMedia
            ? "←/→ Step · Space Play/Pause · S Star · E Enhance · F Fullscreen"
            : (kind === "dub" || kind === "soundstage")
              ? "←/→ Step · Click cues or timeline to seek · S Star · F Fullscreen"
              : "←/→ Step · S Star · E Enhance · F Fullscreen";
    }
    syncStagePlaybackProps();
  };

  const renderStageAudioDeck = () => {
    const deck = $("stage-audio-deck");
    const wave = $("stage-audio-wave");
    const item = app.item;
    if (!deck || !wave || !item || resolveStageMediaKind() !== "audio") return;
    const ext = (item.name.split(".").pop() || "AUDIO").toUpperCase();
    $("stage-audio-format").textContent = ext;
    $("stage-audio-title").textContent = item.name;
    const eng = item.summary?.engine || parseCardMeta(item).engine || "";
    $("stage-audio-engine").hidden = !eng;
    $("stage-audio-engine").textContent = eng;
    const sz = item.summary?.file_size || "";
    $("stage-audio-size").hidden = !sz;
    $("stage-audio-size").textContent = sz;
    const prompt = String(item.prompt || "").trim();
    $("stage-audio-prompt").hidden = !prompt;
    $("stage-audio-prompt").textContent = prompt;
    $("stage-audio-clock").textContent = "0:00 / 0:00";
    wave.dataset.playing = "false";
    wave.setAttribute("aria-valuenow", "0");

    // Deterministic silhouette per track so each audio file has a distinct waveform signature.
    let hash = 2166136261;
    for (let i = 0; i < item.name.length; i++) {
      hash ^= item.name.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
    const barCount = 40;
    const bars = [];
    for (let i = 0; i < barCount; i++) {
      hash = Math.imul(hash ^ (i * 2654435761), 1597334677);
      const norm = ((hash >>> 0) % 1000) / 1000;
      const env = Math.sin(((i + 0.5) / barCount) * Math.PI);
      const pct = Math.round(18 + (0.28 + 0.72 * env) * (0.25 + 0.75 * norm) * 78);
      const bar = h("span", {class: "stage-audio-bar"});
      bar.style.setProperty("--h", `${pct}%`);
      bar.style.setProperty("--d", `${(i % 7) * 90}ms`);
      bars.push(bar);
    }
    wave.replaceChildren(...bars);
  };

  const updateStageAudioProgress = (audio) => {
    const wave = $("stage-audio-wave");
    if (!wave || !audio) return;
    const dur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 0;
    const cur = Number.isFinite(audio.currentTime) ? audio.currentTime : 0;
    const ratio = dur > 0 ? Math.min(1, Math.max(0, cur / dur)) : 0;
    const playing = !audio.paused && !audio.ended;
    wave.dataset.playing = String(playing);
    wave.setAttribute("aria-valuenow", String(Math.round(ratio * 100)));
    if ($("stage-audio-clock")) {
      $("stage-audio-clock").textContent = `${formatClock(cur)} / ${dur > 0 ? formatClock(dur) : "0:00"}`;
    }
    const bars = wave.children;
    const lit = Math.round(ratio * bars.length);
    for (let i = 0; i < bars.length; i++) {
      bars[i].classList.toggle("played", i < lit);
    }
    if (dur > 0 && $("stage-meta-pill") && resolveStageMediaKind() === "audio") {
      $("stage-meta-pill").hidden = false;
      $("stage-meta-pill").textContent = formatClock(dur);
    }
  };

  const mountPreviewForLayout = () => {
    const inStage = app.layout === "stage" && app.view !== "compare" && !app.batch;
    const target = inStage ? $("stage-hero-mount") : $("inspector-preview-slot");
    const switchRow = $("stage-switch-row");
    const well = $("stage-well");
    const views = $("views");
    if (target && well && well.parentElement !== target) {
      if (switchRow) target.append(switchRow);
      target.append(well);
      if (views) target.append(views);
    }
    if ($("stage-empty")) $("stage-empty").hidden = Boolean(app.item || app.selected);
    applyStageMediaAdaptation();
  };

  const openOnStage = (item) => {
    if (!item || app.view === "batch") return;
    const itemMode = item.mode || app.mode;
    if (app.batch) app.batch = null;
    select(item.path, {itemMode});
    setLayout("stage");
  };

  const syncWorkspaceChrome = () => {
    syncSourceChrome();
    const isCompare = app.view === "compare";
    const isBatch = app.view === "batch";
    const isStage = app.layout === "stage" && !isCompare && !isBatch;
    const isTable = app.layout === "table" && !isCompare;
    const isCatalog = !isStage && !isTable && !isCompare;

    $("app").dataset.view = app.view;
    $("mode-browse").setAttribute("aria-pressed", String(app.view === "browse"));
    $("mode-compare").setAttribute("aria-pressed", String(isCompare));
    $("mode-batch").hidden = false;
    $("mode-batch").setAttribute("aria-pressed", String(isBatch));
    const pairCount = (app.pair.a ? 1 : 0) + (app.pair.b ? 1 : 0);
    $("compare-mode-count").textContent = `${pairCount}/2`;
    $("batch-mode-count").hidden = !app.batch?.size;
    $("batch-mode-count").textContent = String(app.batch?.size ?? 0);

    for (const btn of $("layout-switch")?.querySelectorAll("button[data-layout]") || []) {
      btn.setAttribute("aria-pressed", String(btn.dataset.layout === app.layout));
    }

    const work = $("browse-workarea");
    if (work) {
      work.dataset.layout = isBatch && app.layout === "stage" ? "catalog" : app.layout;
      const allowHideRight = (isStage || isTable) && !isBatch;
      const collapsed = allowHideRight && !app.inspectorOpen[app.layout];
      work.classList.toggle("inspector-collapsed", collapsed);
      const toggleBtn = $("inspector-toggle");
      if (toggleBtn) {
        toggleBtn.hidden = !allowHideRight;
        toggleBtn.setAttribute("aria-pressed", String(!collapsed));
        toggleBtn.textContent = isStage
          ? (collapsed ? "Show rail" : "Hide rail")
          : (collapsed ? "Inspect drawer" : "Hide drawer");
      }
    }

    $("tray").hidden = !isCompare;
    $("browse-workarea").hidden = isCompare;
    if ($("stage-workspace")) $("stage-workspace").hidden = !isStage;
    if ($("browse-scroll")) $("browse-scroll").hidden = isStage;
    if ($("grid")) $("grid").hidden = isTable || isStage;
    if ($("table-view")) {
      $("table-view").hidden = !isTable || app.items.length === 0;
      $("table-view").dataset.density = app.density;
    }

    mountPreviewForLayout();
    applyInspectorWidth(app.splitWidths[app.layout]);
    renderStageHeader();
    applyStageMediaAdaptation();

    const hasPair = Boolean(app.pair.a || app.pair.b);
    $("compare-dock").hidden = isCompare || isBatch || isStage || !hasPair;
    $("mobile-bar").hidden = isCompare || isBatch || isStage || !app.item || hasPair;
    if (app.item) $("mobile-selected-name").textContent = app.item.name;
    const densityBtn = $("density-toggle");
    if (densityBtn) {
      densityBtn.hidden = isStage;
      const compact = app.density === "compact";
      densityBtn.setAttribute("aria-pressed", String(compact));
      densityBtn.textContent = compact ? "Compact" : "Comfort";
      $("grid").dataset.density = app.density;
    }
    for (const btn of $("stage-zoom-group")?.querySelectorAll("button[data-stage-zoom]") || []) {
      btn.setAttribute("aria-pressed", String(btn.dataset.stageZoom === app.stageZoom));
    }
  };

  const setLayout = (nextLayout) => {
    if (!VALID_LAYOUTS.has(nextLayout)) return;
    if (app.view === "compare") app.view = "browse";
    if (nextLayout === "stage" && app.batch) {
      app.view = "browse";
      app.batch = null;
    }
    app.layout = nextLayout;
    try { localStorage.setItem("h3_media_layout", nextLayout); } catch { /* Storage unavailable. */ }
    if (nextLayout === "stage" && !app.selected && app.items.length) {
      const first = app.items[0];
      select(first.path, {itemMode: first.mode || app.mode});
    }
    renderGrid();
    renderSelection();
    syncWorkspaceChrome();
    queueFit();
  };

  const setWorkspaceView = (nextView) => {
    if (nextView === "batch") {
      app.view = "batch";
      if (!app.batch) app.batch = new Map();
    } else if (nextView === "compare") {
      app.view = "compare";
      app.batch = null;
    } else {
      app.view = "browse";
      app.batch = null;
    }
    hideConfirm();
    renderGrid();
    renderTray();
    renderSelection();
    syncWorkspaceChrome();
    queueFit();
  };

  // Browsing ------------------------------------------------------------------
  const renderKinds = (counts = app.counts) => {
    app.counts = {...app.counts, ...counts};
    const total = ["Video", "Image", "Audio"].reduce((sum, k) => sum + Number(app.counts[k] || 0), 0);
    $("total-summary").textContent = isRemote() && app.remote
      ? `${total.toLocaleString("en")} remote output${total === 1 ? "" : "s"} · ${app.remote.label}`
      : `${total.toLocaleString("en")} indexed output${total === 1 ? "" : "s"}`;
    $("kinds").replaceChildren(...app.boot.kinds.map((kind) => {
      const count = kind === "All" ? total : (app.counts[kind] ?? 0);
      return h("button", {
        type: "button", "aria-pressed": String(kind === app.mode), onclick: () => switchMode(kind),
      }, kind, " ", h("span", {class: "count", text: String(count)}));
    }));
    if (app.mode === "All") {
      $("empty-library").disabled = true;
      $("empty-library").textContent = "Switch to Video, Image, or Audio to empty a library";
    } else {
      const kindCount = app.counts[app.mode] ?? 0;
      $("empty-library").disabled = false;
      $("empty-library").textContent = `Empty ${NOUN[app.mode]} library (${kindCount})…`;
    }
  };

  const renderEngines = (engines, engine) => {
    const select = $("engine");
    select.replaceChildren(h("option", {value: "", text: "All engines"}),
      ...engines.map((name) => h("option", {value: name, text: name})));
    select.value = engine;
    app.engine = engine;
  };

  const toggleCardFavorite = guard((entry) =>
    saveAnnotation(entry, {favorite: !entry.favorite}));

  const thumbCard = (item, batchOrder) => {
    const isA = app.pair.a?.path === item.path;
    const isB = app.pair.b?.path === item.path;
    const mark = isA ? "Slot A" : isB ? "Slot B" : "";
    const inBatch = Boolean(app.batch);
    const isSelected = inBatch ? batchOrder >= 0 : item.path === app.selected;
    const {engine, meta} = parseCardMeta(item);

    const makeAudioWave = () => h("div", {class: "audio-wave-stage"},
      h("span", {innerHTML: AUDIO_WAVE_SVG}),
      h("span", {class: "audio-wave-meta", text: meta || "Audio"}));
    const itemMode = item.mode || app.mode;
    const thumbContent = item.thumb
      ? h("img", {
          loading: "lazy", decoding: "async", alt: "", src: item.thumb,
          onerror: itemMode === "Audio" ? (e) => e.currentTarget.replaceWith(makeAudioWave()) : undefined,
        })
      : (itemMode === "Audio" ? makeAudioWave() : null);
    const thumb = h("div", {class: "thumb"}, thumbContent);
    if (mark) thumb.append(h("span", {class: "mark", "data-slot": isA ? "a" : "b", text: mark}));
    if (!inBatch && app.mode === "All" && itemMode && itemMode !== "All") {
      thumb.append(h("span", {class: "kind-badge", "data-kind": itemMode, text: itemMode}));
    }
    if (item.layered) thumb.append(h("span", {class: "feature-pill", text: "Layered"}));
    if (item.model3d) thumb.append(h("span", {class: "feature-pill is-3d", text: "3D GLB"}));
    if (inBatch) {
      thumb.append(h("span", {
        class: "batch-check", "aria-hidden": "true",
        text: batchOrder >= 0 ? `#${batchOrder + 1}` : "+",
      }));
    }

    const mainButton = h("button", {
      type: "button", class: "card-main", title: item.caption,
      "aria-pressed": String(isSelected),
      onclick: () => {
        if (!app.batch) return select(item.path, {itemMode});
        if (app.batch.has(item.path)) app.batch.delete(item.path);
        else app.batch.set(item.path, item);
        renderGrid();
        renderSelection();
        syncWorkspaceChrome();
      },
      ondblclick: () => {
        if (!app.batch) openOnStage(item);
      },
    }, thumb, h("span", {class: "label"},
      h("span", {class: "name", text: item.name}),
      h("span", {class: "meta", text: meta})));

    const starButton = !inBatch && canManage() && h("button", {
      type: "button",
      class: "card-star",
      innerHTML: STAR_SVG,
      onclick: (event) => {
        event.stopPropagation();
        toggleCardFavorite(item);
      },
    });

    const setFavorite = (favorite) => {
      item.favorite = favorite;
      if (!starButton) return;
      starButton.setAttribute("aria-pressed", String(Boolean(favorite)));
      starButton.setAttribute("aria-label", `${favorite ? "Remove star from" : "Star"} ${item.name}`);
      starButton.title = favorite ? "Starred" : "Star output";
    };
    setFavorite(item.favorite);

    const canCompare = !inBatch && itemMode !== "Audio" && !item.model3d;
    const footer = !inBatch && h("div", {class: "card-foot"},
      h("span", {class: "engine-chip", text: engine, title: engine}),
      canCompare && h("div", {class: "card-ab"},
        h("button", {
          type: "button", class: "ab-btn", "data-slot": "a", "aria-pressed": String(isA),
          "aria-label": `Assign ${item.name} to compare slot A`, title: "Set as Compare Slot A", text: "A",
          onclick: (event) => { event.stopPropagation(); assignEntry("a", item); },
        }),
        h("button", {
          type: "button", class: "ab-btn", "data-slot": "b", "aria-pressed": String(isB),
          "aria-label": `Assign ${item.name} to compare slot B`, title: "Set as Compare Slot B", text: "B",
          onclick: (event) => { event.stopPropagation(); assignEntry("b", item); },
        })));

    const node = h("article", {class: "card", "data-selected": String(isSelected)}, starButton, mainButton, footer);
    const setSelected = (selected) => {
      node.dataset.selected = String(selected);
      mainButton.setAttribute("aria-pressed", String(selected));
    };
    const setOrder = (order) => {
      if (batchOrder === order) return;
      batchOrder = order;
      setSelected(order >= 0);
      thumb.querySelector(".batch-check").textContent = order >= 0 ? `#${order + 1}` : "+";
    };
    return {node, item, inBatch, isRemote: isRemote(), canManage: canManage(), isA, isB, setSelected, setOrder, setFavorite};
  };

  let cards = new Map();
  const setSelectedPath = (path) => {
    if (!app.batch) {
      cards.get(app.selected)?.setSelected(false);
      cards.get(path)?.setSelected(true);
    }
    app.selected = path;
    syncSecondarySelection();
  };

  const syncSecondarySelection = () => {
    for (const tr of $("table-body")?.querySelectorAll("tr[data-path]") || []) {
      tr.dataset.selected = String(!app.batch && tr.dataset.path === app.selected);
    }
    for (const btn of $("stage-filmstrip-items")?.querySelectorAll("button[data-path]") || []) {
      const active = btn.dataset.path === app.selected;
      btn.setAttribute("aria-pressed", String(active));
      if (active && app.layout === "stage") {
        btn.scrollIntoView({inline: "nearest", block: "nearest"});
      }
    }
    renderStageHeader();
  };

  const renderStageHeader = () => {
    const idx = app.items.findIndex((it) => it.path === app.selected);
    const total = app.total || app.items.length;
    if ($("stage-counter")) {
      $("stage-counter").textContent = app.items.length ? `${idx >= 0 ? idx + 1 : 0} / ${app.items.length}` : "0 / 0";
    }
    if ($("stage-prev")) $("stage-prev").disabled = app.items.length < 2;
    if ($("stage-next")) $("stage-next").disabled = app.items.length < 2;
    const activeEntry = idx >= 0 ? app.items[idx] : app.item;
    if ($("stage-title")) {
      $("stage-title").textContent = activeEntry ? activeEntry.name : "Select a take to screen";
    }
    const pill = $("stage-engine-pill");
    if (pill) {
      const eng = activeEntry ? (parseCardMeta(activeEntry).engine || activeEntry.engine || "") : "";
      pill.hidden = !eng;
      pill.textContent = eng;
    }
    const metaPill = $("stage-meta-pill");
    if (metaPill) {
      const specFallback = activeEntry?.specs || "";
      if (!metaPill.dataset.liveFor || metaPill.dataset.liveFor !== (activeEntry?.path || "")) {
        metaPill.textContent = specFallback;
        metaPill.hidden = !specFallback;
      }
    }
    const cmpBtn = $("stage-open-compare");
    if (cmpBtn) {
      const readyPair = Boolean(app.pair.a && app.pair.b);
      cmpBtn.hidden = !readyPair;
      cmpBtn.textContent = "A/B Split Compare";
    }
    if ($("stage-filmstrip-label")) {
      $("stage-filmstrip-label").textContent = hasMore
        ? `Filmstrip · ${app.items.length} of ${total.toLocaleString("en")} loaded (scroll right auto-loads)`
        : `Filmstrip · ${app.items.length} take${app.items.length === 1 ? "" : "s"} in view`;
    }
    if ($("stage-filmstrip-sentinel")) {
      $("stage-filmstrip-sentinel").hidden = !hasMore;
      if ($("stage-filmstrip-sentinel-text")) {
        $("stage-filmstrip-sentinel-text").textContent = loadingMore ? "Loading…" : "Auto +48";
      }
    }
  };

  const renderStageFilmstrip = () => {
    const holder = $("stage-filmstrip-items");
    if (!holder) return;
    if (app.layout !== "stage") return;
    holder.replaceChildren(...app.items.map((item) => {
      const itemMode = item.mode || app.mode;
      const isSelected = item.path === app.selected;
      const isA = app.pair.a?.path === item.path;
      const isB = app.pair.b?.path === item.path;
      const thumbNode = item.thumb
        ? h("img", {
            loading: "lazy", decoding: "async", alt: "", src: item.thumb,
            onerror: itemMode === "Audio"
              ? (e) => e.currentTarget.replaceWith(h("span", {class: "strip-wav", innerHTML: AUDIO_WAVE_SVG}))
              : undefined,
          })
        : (itemMode === "Audio"
            ? h("span", {class: "strip-wav", innerHTML: AUDIO_WAVE_SVG})
            : h("span", {class: "strip-wav", text: itemMode}));
      const thumbWrap = h("div", {class: "strip-thumb"}, thumbNode);
      const shortKind = {Image: "IMG", Video: "VID", Audio: "AUD"}[itemMode] || itemMode.slice(0, 3).toUpperCase();
      const kindTag = item.model3d ? "3D" : item.svg ? "SVG" : item.layered ? "LAY" : (app.mode === "All" ? shortKind : "");
      if (kindTag) {
        thumbWrap.append(h("span", {class: "strip-kind", text: kindTag}));
      }
      if (item.favorite) {
        thumbWrap.append(h("span", {class: "strip-star", "aria-hidden": "true", innerHTML: STAR_SVG}));
      }
      if (isA || isB) {
        thumbWrap.append(h("span", {class: "strip-badge", "data-slot": isA ? "a" : "b", text: isA ? "A" : "B"}));
      }
      return h("button", {
        type: "button", class: "strip-card", "data-path": item.path,
        "aria-pressed": String(isSelected), title: item.caption || item.name,
        onclick: () => select(item.path, {itemMode}),
      }, thumbWrap, h("span", {class: "strip-name", text: item.name}));
    }));
    renderStageHeader();
  };

  const parseSizeText = (item) => {
    if (item.size_bytes) return formatBytesCompact(item.size_bytes);
    const match = String(item.caption || "").match(/(\d+(?:\.\d+)?\s*(?:GB|MB|KB))\b/i);
    return match ? match[1] : "—";
  };

  const renderTable = () => {
    const tbody = $("table-body");
    if (!tbody) return;
    if (app.layout !== "table") return;
    const manageable = canManage();
    const selAll = $("table-select-all");
    if (selAll) {
      const checkedInView = app.batch ? app.items.filter((it) => app.batch.has(it.path)).length : 0;
      selAll.checked = app.items.length > 0 && checkedInView === app.items.length;
      selAll.indeterminate = checkedInView > 0 && checkedInView < app.items.length;
    }
    tbody.replaceChildren(...app.items.map((item) => {
      const itemMode = item.mode || app.mode;
      const {engine, meta} = parseCardMeta(item);
      const isSelected = !app.batch && item.path === app.selected;
      const isChecked = Boolean(app.batch?.has(item.path));
      const isA = app.pair.a?.path === item.path;
      const isB = app.pair.b?.path === item.path;
      const canCompare = itemMode !== "Audio" && !item.model3d;
      const specsText = [item.specs, item.seed ? `Seed ${item.seed}` : ""].filter(Boolean).join(" · ") || meta;
      const tags = Array.isArray(item.tags) ? item.tags : [];

      const checkbox = h("input", {
        type: "checkbox",
        checked: isChecked,
        "aria-label": `Select ${item.name} for batch actions`,
        onchange: (event) => {
          event.stopPropagation();
          if (!app.batch) app.batch = new Map();
          if (checkbox.checked) app.batch.set(item.path, item);
          else app.batch.delete(item.path);
          if (!app.batch.size && app.view !== "batch") app.batch = null;
          renderGrid();
          renderSelection();
          syncWorkspaceChrome();
        },
      });

      const badges = h("div", {class: "table-badges"});
      if (item.layered) badges.append(h("span", {class: "table-badge accent", text: "Layered"}));
      if (item.svg) badges.append(h("span", {class: "table-badge accent", text: "SVG"}));
      if (item.model3d) badges.append(h("span", {class: "table-badge accent", text: "3D GLB"}));
      if (item.protected) badges.append(h("span", {class: "table-badge accent", text: "Job Lock"}));
      if (isA) badges.append(h("span", {class: "table-badge accent", text: "Slot A"}));
      if (isB) badges.append(h("span", {class: "table-badge slot-b", text: "Slot B"}));

      const openRow = () => {
        if (app.view === "batch") {
          if (!app.batch) app.batch = new Map();
          if (app.batch.has(item.path)) app.batch.delete(item.path);
          else app.batch.set(item.path, item);
          renderGrid();
          renderSelection();
          syncWorkspaceChrome();
          return;
        }
        if (app.batch) {
          app.batch = null;
          renderGrid();
          renderSelection();
        }
        app.inspectorOpen.table = true;
        select(item.path, {itemMode});
        syncWorkspaceChrome();
      };

      const thumbBox = h("div", {
        class: "table-thumb",
        onclick: openRow,
      },
        item.thumb
          ? h("img", {loading: "lazy", decoding: "async", alt: "", src: item.thumb})
          : h("span", {class: "table-wav", text: itemMode === "Audio" ? "WAV" : (itemMode === "Image" ? "IMG" : itemMode.slice(0, 3).toUpperCase())}));

      const starBtn = manageable && h("button", {
        type: "button", class: "table-star-btn",
        "aria-pressed": String(Boolean(item.favorite)),
        "aria-label": `${item.favorite ? "Remove star from" : "Star"} ${item.name}`,
        title: item.favorite ? "Starred" : "Star output",
        innerHTML: STAR_SVG,
        onclick: (event) => { event.stopPropagation(); toggleCardFavorite(item); },
      });

      const tagsWrap = h("div", {class: "table-tags"},
        ...tags.slice(0, 2).map((tg) => h("span", {class: "table-tag", text: `#${tg}`})),
        tags.length > 2 && h("span", {class: "small muted", text: `+${tags.length - 2}`}));

      const actionsWrap = h("div", {class: "table-row-actions"},
        starBtn,
        canCompare && h("button", {
          type: "button", class: "ab-btn", "data-slot": "a", "aria-pressed": String(isA),
          "aria-label": `Assign ${item.name} to compare slot A`, text: "A",
          onclick: (event) => { event.stopPropagation(); assignEntry("a", item); },
        }),
        canCompare && h("button", {
          type: "button", class: "ab-btn", "data-slot": "b", "aria-pressed": String(isB),
          "aria-label": `Assign ${item.name} to compare slot B`, text: "B",
          onclick: (event) => { event.stopPropagation(); assignEntry("b", item); },
        }),
        h("button", {
          type: "button", class: "btn compact quiet", text: "Stage",
          title: `Screen ${item.name} on Stage`,
          onclick: (event) => {
            event.stopPropagation();
            openOnStage(item);
          },
        }));

      return h("tr", {
        "data-path": item.path,
        "data-selected": String(isSelected),
        "data-checked": String(isChecked),
        ondblclick: (event) => {
          if (app.view === "batch") return;
          if (event.target.closest(".col-sel, .table-row-actions, input")) return;
          event.preventDefault();
          openOnStage(item);
        },
      },
      h("td", {class: "col-sel"}, checkbox),
      h("td", {class: "col-asset"},
        h("div", {class: "table-asset-cell"},
          thumbBox,
          h("div", {class: "table-asset-copy"},
            h("button", {type: "button", class: "table-asset-btn", text: item.name, title: item.caption || item.name, onclick: openRow}),
            badges.childElementCount ? badges : null))),
      h("td", {class: "col-kind"}, h("span", {class: "table-kind-pill", text: itemMode})),
      h("td", {class: "col-engine"}, h("span", {text: engine})),
      h("td", {class: "col-specs"}, h("span", {class: "table-specs", text: specsText, title: specsText})),
      h("td", {class: "col-tags"}, tags.length ? tagsWrap : h("span", {class: "muted", text: "—"})),
      h("td", {class: "col-size", text: parseSizeText(item)}),
      h("td", {class: "col-actions"}, actionsWrap));
    }));
  };

  const renderGrid = () => {
    const grid = $("grid");
    const next = new Map();
    const orders = new Map();
    app.batch?.forEach((_, path) => orders.set(path, orders.size));
    for (const item of app.items) {
      const order = orders.get(item.path) ?? -1;
      let card = cards.get(item.path);
      const prev = card?.item;
      if (!card || card.inBatch !== Boolean(app.batch) || card.isRemote !== isRemote()
          || card.canManage !== canManage()
          || card.isA !== (app.pair.a?.path === item.path) || card.isB !== (app.pair.b?.path === item.path)
          || prev.caption !== item.caption || prev.thumb !== item.thumb || prev.engine !== item.engine
          || prev.layered !== item.layered || prev.mode !== item.mode) {
        card?.node.remove();
        card = thumbCard(item, order);
      } else {
        // Keep the data captured by the existing click handlers current.
        if (prev.favorite !== item.favorite) card.setFavorite(item.favorite);
        Object.assign(prev, item);
        card.setOrder(order);
      }
      next.set(item.path, card);
    }
    for (const [path, card] of cards) if (!next.has(path)) card.node.remove();
    let cursor = grid.firstChild;
    for (const {node} of next.values()) {
      if (node === cursor) cursor = cursor.nextSibling;
      else grid.insertBefore(node, cursor);
    }
    cards = next;
    $("empty").hidden = app.items.length > 0;
    if ($("table-view")) $("table-view").hidden = app.layout !== "table" || app.items.length === 0;
    renderTable();
    renderStageFilmstrip();
    renderInfiniteSentinel();
    syncFilterChrome();
  };

  // A newer read supersedes both the result and any error from the previous read.
  let listing;
  let hasMore = false;
  let loadingMore = false;
  let lastAutoLoadLen = -1;

  const renderInfiniteSentinel = () => {
    const sentinel = $("infinite-sentinel");
    if (!sentinel) return;
    const count = app.items.length;
    const total = Math.max(count, Number(app.total || 0));
    sentinel.hidden = count === 0;
    if (count === 0) return;
    const state = loadingMore ? "loading" : (hasMore ? "more" : "done");
    sentinel.dataset.state = state;
    $("infinite-dot")?.classList.toggle("pulse", loadingMore);
    if ($("infinite-status")) {
      $("infinite-status").textContent = loadingMore
        ? `Loading more outputs… (${count.toLocaleString("en")} of ${total.toLocaleString("en")})`
        : hasMore
          ? `Loaded ${count.toLocaleString("en")} of ${total.toLocaleString("en")} · Scroll down to load more automatically`
          : `All ${count.toLocaleString("en")} matching output${count === 1 ? "" : "s"} loaded`;
    }
    const pct = total > 0 ? Math.min(100, Math.round((count / total) * 100)) : 100;
    if ($("infinite-bar-fill")) $("infinite-bar-fill").style.width = `${pct}%`;
    if ($("infinite-bar")) $("infinite-bar").hidden = total <= count;
    $("more").hidden = !hasMore;
    $("more").disabled = !hasMore || loadingMore;
    renderStageHeader();
  };

  const loadItems = async ({reset = false, more = false} = {}) => {
    if (more && (loadingMore || !hasMore)) return false;
    listing?.abort();
    const controller = listing = new AbortController();
    const useRemoteOffset = isRemote() && more && !reset && app.items.length > 0;
    const limit = reset ? app.boot.page_size : app.limit + (more ? app.boot.page_size : 0);
    if (reset) {
      lastAutoLoadLen = -1;
      if ($("browse-scroll")) $("browse-scroll").scrollTop = 0;
      if ($("scroll-top-btn")) $("scroll-top-btn").hidden = true;
    }
    loadingMore = Boolean(more);
    $("grid").setAttribute("aria-busy", "true");
    $("empty").hidden = $("more").disabled = true;
    if (!more) $("status").textContent = "Loading media…";
    renderInfiniteSentinel();
    try {
      const endpoint = isRemote() ? "/remote/items" : "/items";
      const params = {
        mode: app.mode, query: app.query, favorite: app.favorite, engine: app.engine, sort: app.sort,
        limit: useRemoteOffset ? app.boot.page_size : limit,
      };
      if (useRemoteOffset) params.offset = app.items.length;
      const found = await request("GET", `${endpoint}?${query(params)}`, undefined, {signal: controller.signal});
      if (controller.signal.aborted) return false;
      if (!Array.isArray(found?.items)) throw new Error("Invalid media list.");
      if (found.remote) app.remote = found.remote;
      const prevLen = app.items.length;
      if (useRemoteOffset) {
        const seen = new Set(app.items.map((it) => it.path));
        const appended = found.items.filter((it) => !seen.has(it.path));
        app.items = [...app.items, ...appended];
        app.limit = Math.max(limit, app.items.length);
      } else {
        app.limit = limit;
        app.items = found.items;
      }
      hasMore = Boolean(found.more);
      app.total = Number.isFinite(Number(found.total)) ? Number(found.total) : app.items.length;
      if (more && app.items.length <= prevLen) hasMore = false;
      $("status").textContent = found.status;
      renderKinds(found.counts);
      renderEngines(found.engines, found.engine);
      renderGrid();
      renderFilmstrip();
      if (app.selected && !cards.has(app.selected)) clearSelection();
      if (app.layout === "stage" && !app.selected && app.items.length) {
        const first = app.items[0];
        select(first.path, {itemMode: first.mode || app.mode});
      }
      syncWorkspaceChrome();
      return true;
    } catch (error) {
      if (controller.signal.aborted) return false;
      if (more) lastAutoLoadLen = -1;
      if (!more) $("status").textContent = "Couldn’t load media. Use Refresh library to retry.";
      throw error;
    } finally {
      if (!controller.signal.aborted) {
        loadingMore = false;
        $("grid").setAttribute("aria-busy", "false");
        renderInfiniteSentinel();
      }
    }
  };

  const maybeAutoLoadMore = () => {
    if (!hasMore || loadingMore || app.view === "compare") return;
    if (app.items.length === lastAutoLoadLen) return;
    lastAutoLoadLen = app.items.length;
    guard(() => loadItems({more: true}))();
  };

  const changeMode = (mode) => {
    if (mode !== app.mode) $("method").selectedIndex = -1;
    app.mode = mode;
    app.engine = "";
    app.view = "browse";
    app.batch = null;
    app.items = [];
    hasMore = false;
    renderKinds();
    renderEngines([], "");
    hideUpkeepConfirm();
    clearSelection();
    renderGrid();
    syncWorkspaceChrome();
  };

  const switchMode = guard(async (mode) => {
    if (mode === app.mode) {
      if (app.view !== "browse") setWorkspaceView("browse");
      return;
    }
    changeMode(mode);
    await loadItems({reset: true});
  });

  const resetFilters = guard(async () => {
    clearTimeout(searchTimer);
    $("query").value = "";
    app.query = "";
    app.favorite = false;
    app.engine = "";
    syncFilterChrome();
    await loadItems({reset: true});
  });

  let searchTimer = null;
  const liveSearch = () => {
    $("query-clear").hidden = !$("query").value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(guard(async () => {
      app.query = $("query").value.trim();
      await loadItems({reset: true});
    }), 260);
  };

  // The selected item ---------------------------------------------------------
  let picking;
  const clearSelection = () => {
    picking?.abort();
    setSelectedPath(null);
    app.item = null;
    $("inspector").setAttribute("aria-busy", "false");
    $("selection-loading").hidden = true;
    hideConfirm();
    renderSelection();
    syncWorkspaceChrome();
  };

  const select = guard(async (path, {mode = null, itemMode = null} = {}) => {
    if (mode && app.mode !== "All" && mode !== app.mode) {
      changeMode(mode);
      if (!await loadItems({reset: true})) return;
    }
    if (app.selected === path) return;
    clearSelection();
    setSelectedPath(path);
    $("inspector").setAttribute("aria-busy", "true");
    $("no-selection").hidden = true;
    $("selection-loading").hidden = false;
    const controller = picking = new AbortController();
    let item;
    try {
      const listed = app.items.find((entry) => entry.path === path);
      const resolvedMode = itemMode || mode || listed?.mode || app.mode;
      const endpoint = isRemote() ? "/remote/item" : "/item";
      item = await request("GET", `${endpoint}?${query({mode: resolvedMode, path})}`, undefined, {signal: controller.signal});
      if (controller.signal.aborted) return;
      if (!item?.path) throw new Error("Couldn’t load this output. Select it to retry.");
    } catch (error) {
      if (controller.signal.aborted) return;
      clearSelection();
      throw error;
    }
    $("inspector").setAttribute("aria-busy", "false");
    $("selection-loading").hidden = true;
    // Job results can use a different spelling of the catalog's resolved path.
    if (item.path !== path) setSelectedPath(item.path);
    app.item = item;
    app.stage = "audio";
    $("set-as-status").textContent = "Single images replace; references fill the first empty slot or append to the list.";
    $("tags-status").textContent = "";
    for (const slot of ["a", "b"]) {
      if (app.pair[slot]?.path === item.path) {
        app.pair[slot].parameters = item.parameters || [];
        app.pair[slot].favorite = item.favorite;
      }
    }
    renderSelection();
    renderCompareDiff();
    syncWorkspaceChrome();
  });

  const pausePreview = () => {
    for (const media of document.querySelectorAll(".inspector video, .inspector audio, #stage-hero-mount video, #stage-hero-mount audio")) media.pause();
  };

  let inlineGlbViewer = null;
  const disposeInlineGlb = () => {
    if (inlineGlbViewer) {
      try { inlineGlbViewer.dispose(); } catch { /* ignore */ }
      inlineGlbViewer = null;
    }
  };

  const triggerBlobDownload = (blob, filename) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  };

  const saveGlbSnapshotToMedia = async (blob, item, kind) => {
    const stem = (item?.name || "model3d").replace(/\.[^.]+$/, "");
    const form = new FormData();
    form.append("file", blob, `${stem}-${kind}.png`);
    form.append("source_path", item?.path || "");
    form.append("kind", kind);
    const answer = await request("POST", "/model3d/snapshot", form, {form: true});
    toast(answer.message || "Saved 3D snapshot to Media.");
    await loadItems();
    return answer;
  };

  const mountInlineGlbPreview = (preview, item, metaPill) => {
    disposeInlineGlb();
    const canvas = h("canvas", {class: "glb-inline-canvas", "aria-label": `Interactive 3D view of ${item.name}`});
    const status = h("span", {class: "glb-inline-status mono small"}, "Loading 3D mesh…");
    let spinning = true;
    let wireframe = false;
    let lighting = "studio";
    const lights = ["studio", "warm", "dramatic", "clay"];

    const spinBtn = h("button", {type: "button", class: "btn compact", "aria-pressed": "true", title: "Toggle auto-rotate"}, "Spin");
    const wireBtn = h("button", {type: "button", class: "btn compact", "aria-pressed": "false", title: "Toggle wireframe"}, "Wire");
    const lightBtn = h("button", {type: "button", class: "btn compact", title: "Cycle lighting preset"}, "Studio");
    const resetBtn = h("button", {type: "button", class: "btn compact", title: "Reset camera"}, "Reset");
    const snapBtn = h("button", {type: "button", class: "btn compact", title: "Save current 3D view as a PNG image in Media"}, "Save View");
    const expandBtn = h("button", {type: "button", class: "btn compact primary", title: "Open Fullscreen 3D Inspector & Export"}, "Inspector");

    const wrap = h("div", {class: "glb-inline-stage"},
      canvas,
      h("div", {class: "glb-inline-hud"},
        status,
        h("div", {class: "row tight"},
          spinBtn, wireBtn, lightBtn, resetBtn,
          !isRemote() ? snapBtn : null,
          expandBtn)));
    preview.append(wrap);

    if (!globalThis.H3GlbViewer) {
      status.textContent = "3D viewer script unavailable.";
      return;
    }
    try {
      const viewer = globalThis.H3GlbViewer.createViewer(canvas, {
        interactive: true,
        autoRotate: true,
        autoRotateSpeed: 22,
        lighting: "studio",
        background: "dark",
      });
      inlineGlbViewer = viewer;
      spinBtn.addEventListener("click", () => {
        spinning = !spinning;
        spinBtn.setAttribute("aria-pressed", String(spinning));
        viewer.setOptions({autoRotate: spinning});
      });
      wireBtn.addEventListener("click", () => {
        wireframe = !wireframe;
        wireBtn.setAttribute("aria-pressed", String(wireframe));
        viewer.setOptions({wireframe});
      });
      lightBtn.addEventListener("click", () => {
        lighting = lights[(lights.indexOf(lighting) + 1) % lights.length];
        lightBtn.textContent = lighting[0].toUpperCase() + lighting.slice(1);
        viewer.setOptions({lighting});
      });
      resetBtn.addEventListener("click", () => viewer.resetView());
      snapBtn.addEventListener("click", guard(async () => {
        snapBtn.disabled = true;
        try {
          const blob = await viewer.captureSnapshotBlob({width: 1280, height: 1280, background: "dark"});
          await saveGlbSnapshotToMedia(blob, item, "view");
        } finally {
          snapBtn.disabled = false;
        }
      }));
      expandBtn.addEventListener("click", () => openGlbViewer(item));
      viewer.loadUrl(item.url).then((info) => {
        if (inlineGlbViewer !== viewer || app.item?.path !== item.path) return;
        const stats = info?.stats;
        if (stats) {
          const text = `${stats.triangles.toLocaleString("en")} tris · ${stats.hasTextures ? "PBR" : "Mesh"}`;
          status.textContent = `Drag to orbit · ${text}`;
          if (metaPill) {
            metaPill.dataset.liveFor = item.path;
            metaPill.textContent = text;
            metaPill.hidden = false;
          }
        } else {
          status.textContent = "Drag to orbit · Scroll to zoom";
        }
      }).catch((err) => {
        if (inlineGlbViewer === viewer) status.textContent = err?.message || "Could not load 3D model.";
      });
    } catch (err) {
      status.textContent = err?.message || "WebGL2 3D preview unavailable.";
    }
  };

  const renderPreview = () => {
    const item = app.item, views = item.views;
    const dub = Boolean(views.dub), switchable = views.switch && Boolean(views.stage);
    const illustrated = Boolean(views.stage) && !views.switch;
    const showStage = illustrated || (switchable && app.stage === "video");
    $("stage-switch-row").hidden = !switchable;
    for (const button of $("stage-switch").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.stage === app.stage));
    }
    const preview = $("preview");
    disposeInlineGlb();
    preview.replaceChildren();
    resetStagePan();
    const metaPill = $("stage-meta-pill");
    if (metaPill) {
      metaPill.dataset.liveFor = "";
    }
    if (!dub && !showStage) {
      if (item.model3d) {
        mountInlineGlbPreview(preview, item, metaPill);
      } else {
      const node = item.mode === "Image" ? h("img", {alt: item.name})
        : item.mode === "Audio" ? h("audio", {controls: true, preload: "metadata"})
          : h("video", {controls: true, preload: "metadata", playsInline: true});
      node.src = item.url;
      if (item.mode === "Image") {
        node.addEventListener("load", () => {
          if (app.item?.path !== item.path || !metaPill) return;
          if (node.naturalWidth && node.naturalHeight) {
            metaPill.dataset.liveFor = item.path;
            metaPill.textContent = `${node.naturalWidth} × ${node.naturalHeight}`;
            metaPill.hidden = false;
          }
        });
        if (item.svg) {
          node.dataset.svg = "true";
          node.title = "Click to open fullscreen & zoom";
          node.addEventListener("click", () => openSvgViewer({url: item.url, title: item.name, live: false}));
        } else {
          node.addEventListener("dblclick", () => {
            if (app.layout !== "stage") return;
            app.stageZoom = app.stageZoom === "200" ? "fit" : "200";
            resetStagePan();
            syncWorkspaceChrome();
          });
        }
      } else if (item.mode === "Video") {
        node.addEventListener("loadedmetadata", () => {
          if (app.item?.path !== item.path || !metaPill) return;
          const parts = [];
          if (node.videoWidth && node.videoHeight) parts.push(`${node.videoWidth} × ${node.videoHeight}`);
          if (Number.isFinite(node.duration) && node.duration > 0) parts.push(formatClock(node.duration));
          if (parts.length) {
            metaPill.dataset.liveFor = item.path;
            metaPill.textContent = parts.join(" · ");
            metaPill.hidden = false;
          }
        });
      } else if (item.mode === "Audio") {
        for (const ev of ["loadedmetadata", "timeupdate", "play", "pause", "ended", "seeked"]) {
          node.addEventListener(ev, () => {
            if (app.item?.path === item.path) updateStageAudioProgress(node);
          });
        }
      }
      preview.append(node);
      }
    }
    const holder = $("views");
    holder.replaceChildren();
    renderStageAudioDeck();
    applyStageMediaAdaptation();
    const mount = (html, bind) => {
      if (!html) return;
      const box = h("div", {class: "view", innerHTML: html});
      holder.append(box);
      if (bind && app.results) {
        try { bind(box); } catch { /* Non-fatal view binding failure. */ }
      }
    };
    if (dub) mount(views.dub, app.results?.bindPlayer);
    if (showStage) mount(views.stage, app.results?.bindStage);
    mount(views.soundstage);
  };

  const renderTagChips = (tagsText, enabled) => {
    const list = String(tagsText || "").split(",").map((tag) => tag.trim()).filter(Boolean);
    $("tag-chips").replaceChildren(...list.map((tag) => h("span", {class: "tag-chip"},
      h("span", {text: `#${tag}`}),
      enabled && h("button", {
        type: "button",
        "aria-label": `Remove tag ${tag}`,
        title: `Remove #${tag}`,
        text: "×",
        onclick: () => {
          const remaining = list.filter((entry) => entry !== tag).join(", ");
          annotate({tags: remaining}, `Removed #${tag}.`);
        },
      }))));
  };

  const renderLineage = (steps) => {
    if (!steps?.length) {
      $("lineage").replaceChildren(h("li", {class: "none", text: "Select an output to see where it came from."}));
      return;
    }
    $("lineage").replaceChildren(...steps.map((step) => h("li",
      {"aria-current": step.current ? "true" : null},
      h("span", {class: "lineage-dot", "aria-hidden": "true"}),
      h("div", {class: "lineage-step-body"},
        h("strong", {text: step.name}),
        h("span", {text: step.note})),
      step.target_path && !step.current && h("button", {
        type: "button",
        class: "btn compact",
        text: "Inspect →",
        onclick: () => select(step.target_path, {mode: step.target_mode || app.mode}),
      }))));
  };

  const renderSelection = () => {
    const item = app.item;
    const remote = isRemote();
    const manageable = canManage();
    const enhMode = batchEnhanceMode();
    renderBatch();
    $("no-selection").hidden = Boolean(item || app.batch);
    $("selection").hidden = !item || Boolean(app.batch);
    $("manage").hidden = !manageable || $("selection").hidden;
    $("delete-selected").textContent = remote ? "Delete remote item…" : "Delete item…";
    pausePreview();
    if (app.batch && enhMode) fillMethods(enhMode);
    if (!item || app.batch) { renderTabs(); return; }

    renderPreview();
    $("item-name").textContent = item.name;
    const listed = app.items.find((entry) => entry.path === item.path);
    const summaryParts = [item.summary?.engine, item.summary?.created, item.summary?.file_size].filter(Boolean);
    $("item-caption").textContent = summaryParts.length ? summaryParts.join(" · ") : (listed?.caption || "");

    $("favorite").setAttribute("aria-pressed", String(item.favorite));
    $("favorite-label").textContent = item.favorite ? "Starred" : "Favorite";
    $("favorite").disabled = !manageable || !item.asset_id;

    $("download").href = item.download;
    $("download").setAttribute("download", item.name);
    $("download-label").textContent = item.layered ? "Download composite PNG"
      : item.model3d ? "Download 3D (.glb)"
      : item.svg ? "Download SVG"
      : item.mode === "Image" ? "Download original image"
        : item.mode === "Audio" ? "Download audio" : "Download video";

    const transferBtn = $("remote-item-transfer");
    if (remote) {
      transferBtn.hidden = false;
      transferBtn.textContent = "Import to this server";
      transferBtn.disabled = Boolean(app.runs.transfer?.active);
    } else if (app.remote?.push) {
      transferBtn.hidden = false;
      transferBtn.textContent = `Push to ${app.remote.label}`;
      transferBtn.disabled = Boolean(app.runs.transfer?.active);
    } else {
      transferBtn.hidden = true;
    }

    $("layers-open").hidden = remote || !item.layered;
    $("svg-fullscreen").hidden = !item.svg;
    $("glb-fullscreen").hidden = !item.model3d;
    const comparable = item.mode !== "Audio" && !item.model3d && Boolean(item.asset_id);
    $("add-a").hidden = $("add-b").hidden = item.mode === "Audio" || Boolean(item.model3d);
    $("add-a").disabled = $("add-b").disabled = !comparable;
    $("set-as").hidden = remote || item.mode !== "Image" || Boolean(item.svg) || Boolean(item.model3d) || !app.boot.set_as.length;

    // Structured Overview: Prompt, Parameters, Tag Chips, Lineage & Collapsible Raw JSON
    const promptText = String(item.prompt || "").trim();
    $("prompt-card").hidden = !promptText;
    $("prompt-text").textContent = promptText;

    const params = Array.isArray(item.parameters) ? item.parameters : [];
    $("param-grid").hidden = !params.length;
    $("param-grid").replaceChildren(...params.map((entry) => h("div", {class: "param-tile"},
      h("span", {text: entry.label}),
      h("strong", {text: entry.value, title: entry.value}))));

    $("tags").value = item.tags;
    $("tags").disabled = $("tags-save").disabled = !manageable || !item.asset_id;
    $("tags").closest(".row").hidden = !manageable;
    renderTagChips(item.tags, manageable && Boolean(item.asset_id));
    renderLineage(item.lineage);

    $("settings-title").textContent = `Raw snapshot & identity JSON · ${item.name}`;
    $("settings").textContent = item.settings;
    $("identity").hidden = !item.identity;
    $("identity").textContent = item.identity || "";

    // Protection status
    $("protection-note").textContent = item.summary?.protected
      ? "Protected — referenced by an active or queued job."
      : "Media used by queued or active jobs stays protected.";

    // Enhance tab
    const enhance = !remote && app.boot.enhance.on && item.mode !== "Audio" && !item.model3d;
    $("tab-enhance").hidden = !enhance;
    $("tab-enhance").textContent = item.mode === "Image" ? "Process image" : "Enhance selected media";
    if (!enhance && app.tab === "enhance") app.tab = "details";
    if (enhance) fillMethods(item.mode);
    renderTabs();
    queueFit();
  };

  const renderTabs = () => {
    for (const button of $("tabs").querySelectorAll("button")) {
      button.setAttribute("aria-selected", String(button.dataset.tab === app.tab));
    }
    const showBatchEnhance = Boolean(app.batch && batchEnhanceMode());
    $("panel-details").hidden = Boolean(app.batch) || !app.item || app.tab !== "details";
    $("panel-enhance").hidden = app.batch ? !showBatchEnhance : (!app.item || app.tab !== "enhance");
    if (app.batch) $("panel-enhance").removeAttribute("role");
    else $("panel-enhance").setAttribute("role", "tabpanel");
  };

  // Each server write reads the other annotation fields first. Serialize writes
  // to the same asset while allowing unrelated assets to save independently.
  const saves = new Map();
  const saveAnnotation = async (entry, changes, message) => {
    const {path, mode = app.mode} = entry;
    const draft = $("tags").value;
    const endpoint = (isRemote() || entry.remote) ? "/remote/annotate" : "/annotate";
    const previous = saves.get(path);
    const pending = (previous || Promise.resolve()).catch(() => {}).then(() =>
      post(endpoint, {mode, path, ...changes}));
    saves.set(path, pending);
    let updated;
    try {
      updated = await pending;
    } finally {
      if (saves.get(path) === pending) saves.delete(path);
    }
    const listed = app.items.find((item) => item.path === path);
    if (listed) listed.favorite = updated.favorite;
    if (listed && changes.tags !== undefined && typeof updated.tags === "string") {
      listed.tags = updated.tags.split(",").map((s) => s.trim()).filter(Boolean);
    }
    cards.get(path)?.setFavorite(updated.favorite);
    if (app.layout === "table") renderTable();
    if (app.layout === "stage") renderStageFilmstrip();
    for (const slot of ["a", "b"]) {
      if (app.pair[slot]?.path === path) app.pair[slot].favorite = updated.favorite;
    }
    if (app.item?.path === path) {
      app.item.favorite = updated.favorite;
      $("favorite").setAttribute("aria-pressed", String(updated.favorite));
      $("favorite-label").textContent = updated.favorite ? "Starred" : "Favorite";
      if (changes.tags !== undefined) {
        app.item.tags = updated.tags;
        if ($("tags").value === draft) $("tags").value = updated.tags;
        renderTagChips(updated.tags, canManage() && Boolean(updated.asset_id));
        if (message) $("tags-status").textContent = message;
      }
    }
    renderCompareDecisions();
    if ((app.mode === "All" || app.mode === mode) && app.favorite && !updated.favorite) await loadItems();
  };

  const annotate = guard((changes, message) => {
    if (app.item) return saveAnnotation(app.item, changes, message);
  });

  // Enhance & Batch Queue -----------------------------------------------------
  const renderBatch = () => {
    const batch = app.batch;
    const remote = isRemote();
    const enhMode = batchEnhanceMode();
    const count = batch?.size ?? 0;
    const transferBusy = Boolean(app.runs.transfer?.active);

    $("batch-toggle").hidden = false;
    $("batch-toggle").setAttribute("aria-pressed", String(Boolean(batch)));
    $("batch-toggle").textContent = batch ? "Exit batch mode" : "Select for batch";
    $("batch-toolbar").hidden = !batch;
    $("batch-headline").textContent = remote ? "Batch Import & Download" : "Batch Actions";
    $("batch-count").textContent = count
      ? `${count} ${NOUN[app.mode]}${count === 1 ? "" : "s"} selected in order.`
      : remote
        ? "Click remote thumbnails to import to this server or download."
        : "Click thumbnails to download, push to a remote server, or run GPU enhancement.";
    $("batch-clear").hidden = !count;
    if ($("batch-download")) {
      $("batch-download").hidden = !count;
      $("batch-download").textContent = count ? `Download ZIP (${count})` : "Download ZIP";
    }
    if ($("batch-download-each")) {
      $("batch-download-each").hidden = !count;
      $("batch-download-each").textContent = count ? `Download one by one (${count})` : "Download one by one";
    }
    if ($("batch-transfer")) {
      $("batch-transfer").hidden = !count;
      $("batch-transfer").disabled = transferBusy || (!remote && app.remote && !app.remote.push);
      $("batch-transfer").textContent = remote
        ? `Import to this server (${count})`
        : app.remote
          ? `Push to ${app.remote.label} (${count})`
          : `Push to remote (${count})…`;
    }
    $("batch-settings").hidden = !(count >= 2 && enhMode);
    $("batch-selection").hidden = !batch;
    $("batch-picks").hidden = !count;
    $("batch-picks").replaceChildren(...Array.from(batch?.values() ?? [], (entry, idx) =>
      h("li", {class: "batch-pick-row"},
        h("span", {class: "batch-pick-idx", text: `#${idx + 1}`}),
        entry.thumb ? h("img", {
          class: "batch-pick-thumb", src: entry.thumb, alt: "",
          onerror: (e) => e.currentTarget.remove(),
        }) : null,
        h("span", {
          class: "batch-pick-name mono",
          title: entry.name,
          text: app.mode === "All" && entry.mode ? `[${entry.mode}] ${entry.name}` : entry.name,
        }),
        h("button", {
          type: "button",
          class: "batch-pick-remove",
          "aria-label": `Remove ${entry.name} from batch queue`,
          text: "×",
          onclick: () => {
            if (!app.batch) return;
            app.batch.delete(entry.path);
            renderGrid();
            renderSelection();
            syncWorkspaceChrome();
          },
        }))));

    // Inspector Batch Transfer box
    $("batch-panel-title").textContent = remote ? "Batch Import from Remote" : "Batch Selection";
    $("batch-panel-copy").textContent = remote
      ? "Select remote items in the grid to import them into this server's local library or download them."
      : enhMode
        ? "Download selected items, push them to a remote server, or configure a GPU recipe below (2+ items of the same type)."
        : "Download selected items (ZIP or one by one) or push them to a connected remote server.";

    $("batch-transfer-title").textContent = remote ? "Import from Remote" : "Push to Remote";
    if (remote && app.remote) {
      $("batch-transfer-target").textContent = `From ${app.remote.label}`;
      $("batch-transfer-note").textContent = "Copies selected remote media, provenance snapshots, reviews, layers, tags, and stars into this server's local library.";
      $("batch-transfer-run").textContent = count ? `Import ${count} item${count === 1 ? "" : "s"} to this server` : "Select items to import";
      $("batch-transfer-run").disabled = !count || transferBusy;
      $("batch-transfer-connect").textContent = "Change…";
    } else if (app.remote) {
      $("batch-transfer-target").textContent = `To ${app.remote.label}`;
      $("batch-transfer-note").textContent = app.remote.push
        ? `Uploads selected local media, snapshots, reviews, layers, tags, and stars to ${app.remote.label}.`
        : `${app.remote.label} does not support pushing media yet.`;
      $("batch-transfer-run").textContent = count ? `Push ${count} item${count === 1 ? "" : "s"} to ${app.remote.label}` : "Select items to push";
      $("batch-transfer-run").disabled = !count || transferBusy || !app.remote.push;
      $("batch-transfer-connect").textContent = "Change…";
    } else {
      $("batch-transfer-target").textContent = "Not connected";
      $("batch-transfer-note").textContent = "Connect an Endpoint URL or Persistent Tailscale Workshop to push selected media.";
      $("batch-transfer-run").textContent = "Connect & push…";
      $("batch-transfer-run").disabled = !count;
      $("batch-transfer-connect").textContent = "Connect…";
    }

    // Batch Organize & Delete box (Local AND manageable Remote!)
    const orgBox = $("batch-organize-box");
    if (orgBox) {
      const manageable = canManage();
      orgBox.hidden = !manageable;
      $("batch-organize-scope").textContent = remote && app.remote ? `Remote · ${app.remote.label}` : "Local library";
      $("batch-star").disabled = !count;
      $("batch-unstar").disabled = !count;
      $("batch-tags-add").disabled = !count;
      $("batch-tags-remove").disabled = !count;
      $("batch-delete-ask").disabled = !count;
      $("batch-delete-ask").textContent = count
        ? `Delete ${count} selected${remote ? " on remote" : ""}…`
        : "Delete selected…";
      if (!count) hideBatchDeleteConfirm();
    }
  };

  const fillSelect = (select, values, value) => {
    const current = select.value;
    select.replaceChildren(...values.map((entry) => h("option", {value: entry, text: entry})));
    select.value = values.includes(current) ? current : (value ?? values[0] ?? "");
  };

  const fillMethods = (mode) => {
    const {methods, default_methods} = app.boot.enhance;
    fillSelect($("method"), methods[mode] || [], default_methods?.[mode]);
    renderMethod();
  };

  let enhancePending = false;
  const renderEnhanceActions = () => {
    const run = app.runs.enhance;
    $("enhance-run").disabled = enhancePending || Boolean(run?.active) || Boolean(app.batch && app.batch.size < 2);
    $("enhance-stop").hidden = Boolean(app.batch || run?.batch);
    $("enhance-status").hidden = Boolean(app.batch || run?.batch);
  };

  let k3dInspectPath = "";
  let k3dInspectInfo = null;
  let k3dUserPickedMode = false;

  const syncK3dControls = () => {
    const facePresetEl = $("k3d-face-preset");
    const facePreset = facePresetEl?.value || "standard_prop";
    if ($("k3d-custom-faces-box")) $("k3d-custom-faces-box").hidden = facePreset !== "custom";
    if (facePreset !== "custom" && facePresetEl && $("k3d-faces")) {
      const presetFaces = Number(facePresetEl.selectedOptions?.[0]?.dataset?.faces || 0);
      if (presetFaces > 0) $("k3d-faces").value = String(presetFaces);
    }
    const mode = $("k3d-bg-mode")?.value || "auto";
    const bgKind = k3dInspectInfo?.background_kind || "";
    const showPrompt = mode === "sam31" || (mode === "auto" && bgKind === "scene");
    const showTol = mode === "clean_bg" || (mode === "auto" && (bgKind === "checkerboard" || bgKind === "solid"));
    if ($("k3d-sam-prompt-box")) $("k3d-sam-prompt-box").hidden = !showPrompt;
    if ($("k3d-tol-box")) $("k3d-tol-box").hidden = !showTol;
    if ($("k3d-tol-val") && $("k3d-tol")) $("k3d-tol-val").textContent = $("k3d-tol").value;
    if ($("k3d-cutout-actions")) $("k3d-cutout-actions").hidden = Boolean(app.batch) || mode === "rmbg";
  };

  const resetK3dPreview = () => {
    if ($("k3d-cutout-preview")) $("k3d-cutout-preview").hidden = true;
    if ($("k3d-cutout-img")) $("k3d-cutout-img").removeAttribute("src");
  };

  const inspectK3dSource = async () => {
    const guide = $("k3d-guide");
    if (!guide) return;
    const item = !app.batch ? app.item : null;
    if (!item || item.mode !== "Image" || item.model3d || isRemote()) {
      k3dInspectPath = "";
      k3dInspectInfo = null;
      guide.hidden = true;
      resetK3dPreview();
      syncK3dControls();
      return;
    }
    if (k3dInspectPath === item.path && k3dInspectInfo) {
      guide.hidden = false;
      syncK3dControls();
      return;
    }
    const targetPath = item.path;
    k3dInspectPath = targetPath;
    k3dUserPickedMode = false;
    resetK3dPreview();
    guide.hidden = false;
    guide.dataset.kind = "checking";
    $("k3d-guide-badge").textContent = "Checking source image…";
    $("k3d-guide-meta").textContent = "";
    $("k3d-guide-text").textContent = "";
    try {
      const info = await request("GET", `/kandinsky3d/inspect?path=${encodeURIComponent(targetPath)}`);
      if (app.item?.path !== targetPath) return;
      k3dInspectInfo = info;
      const badges = {
        alpha: "✓ Transparent RGBA ready",
        checkerboard: "Checkerboard BG → Clean RGBA",
        solid: "Clean studio BG → Clean RGBA",
        scene: "Complex scene · Confirm cutout",
      };
      guide.dataset.kind = info.background_kind || "scene";
      $("k3d-guide-badge").textContent = badges[info.background_kind] || "Source checked";
      $("k3d-guide-meta").textContent = `${info.width}×${info.height} · ${info.mode}`;
      $("k3d-guide-text").textContent = info.summary || "";
      if (!k3dUserPickedMode && $("k3d-bg-mode") && info.recommended_mode) {
        $("k3d-bg-mode").value = info.recommended_mode;
      }
      syncK3dControls();
      queueFit();
    } catch {
      if (app.item?.path !== targetPath) return;
      guide.hidden = true;
      syncK3dControls();
    }
  };

  const k3dCutoutParams = () => ({
    background_mode: $("k3d-bg-mode")?.value || "auto",
    sam31_prompt: ($("k3d-sam-prompt")?.value || "").trim(),
    bg_tolerance: ($("k3d-tol-box") && !$("k3d-tol-box").hidden && $("k3d-tol")) ? Number($("k3d-tol").value) : null,
  });

  const prepareK3dCutout = guard(async ({saveToMedia = false} = {}) => {
    const item = app.item;
    if (!item || item.mode !== "Image" || item.model3d) return;
    const btn = saveToMedia ? $("k3d-save-rgba-btn") : $("k3d-preview-btn");
    const prevText = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      btn.textContent = saveToMedia ? "Saving RGBA…" : "Extracting cutout…";
    }
    try {
      const res = await post("/kandinsky3d/prepare", {
        path: item.path,
        ...k3dCutoutParams(),
        save_to_media: saveToMedia,
      });
      if ($("k3d-cutout-img")) $("k3d-cutout-img").src = res.preview_data_url;
      if ($("k3d-cutout-preview")) $("k3d-cutout-preview").hidden = false;
      const pct = Math.round((Number(res.fg_coverage) || 0) * 100);
      if ($("k3d-cutout-meta")) $("k3d-cutout-meta").textContent = `Method: ${res.method_used} · Foreground: ${pct}%`;
      if ($("k3d-cutout-note")) {
        $("k3d-cutout-note").textContent = res.warning || "Confirmed transparent RGBA cutout — this is exactly what Kandinsky3D will see.";
        $("k3d-cutout-note").className = res.warning ? "small warn-text" : "small muted";
      }
      if (saveToMedia && res.saved_path) {
        toast(res.message || "Saved clean RGBA cutout to Media.");
        await loadItems({reset: true, select: res.saved_path});
      }
      queueFit();
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = prevText;
      }
    }
  });

  const renderMethod = () => {
    const method = $("method").value, fields = app.boot.enhance.fields[method] || {};
    $("method-help").textContent = fields.layers
      ? "Ming-Image 0.2 Design-Layer creates editable transparent layers. Model weights download on first use."
      : fields.svg
        ? "Baidu Unlimited-SVG redraws the selected image into an editable SVG vector file. Model weights download on first use."
        : fields.kandinsky3d
          ? "Kandinsky3D generates an interactive 3D mesh + PBR textured .glb object from this image via unified h3-serve."
          : fields.kandinsky_model
            ? "Kandinsky ImageSR 2.0 prompt-free image enhancement — choose 4B or Flash 2B model below."
            : app.boot.enhance.method_help;
    const targetMode = app.batch ? (batchEnhanceMode() || app.mode) : (app.item?.mode || app.mode);
    $("enhance-run").textContent = fields.layers ? "Configure layers"
      : fields.svg ? (app.batch ? `Convert ${app.batch.size} images to SVG` : "Convert selected image to SVG")
      : fields.kandinsky3d ? (app.batch ? `Generate 3D for ${app.batch.size} images` : "Generate 3D object (.glb)")
      : app.batch ? `Enhance ${app.batch.size} ${NOUN[targetMode]}s`
        : targetMode === "Image" ? "Enhance selected image" : "Enhance selected media";
    $("enhance-copy").textContent = app.batch ? "Each processed copy joins the library linked to its source."
      : "Processing creates a new library item linked in lineage.";
    $("resolution-box").hidden = !fields.resolution;
    $("seedvr2-box").hidden = !fields.seedvr2;
    $("ltx-box").hidden = !fields.ltx_model;
    $("kandinsky-box").hidden = !fields.kandinsky_model;
    $("creativity-box").hidden = !fields.creativity;
    $("temperature-box").hidden = !fields.temperature;
    if ($("kandinsky3d-box")) $("kandinsky3d-box").hidden = !fields.kandinsky3d;
    if (fields.kandinsky3d) inspectK3dSource();
    $("prompt-box").hidden = !fields.prompt;
    $("prompt-help").textContent = fields.prompt_hint || "";
    $("seed-box").hidden = !fields.seed || fields.layers;
    renderEnhanceActions();
    queueFit();
  };

  const enhance = guard(async () => {
    const enhMode = app.batch ? batchEnhanceMode() : app.item?.mode;
    if (app.batch ? (app.batch.size < 2 || !enhMode) : !app.item) return;
    const method = $("method").value;
    const source = app.batch ? {mode: enhMode, paths: [...app.batch.keys()]}
      : {mode: app.item.mode, path: app.item.path};
    if (app.boot.enhance.fields[method]?.layers) {
      openDecomposition(source, method, app.batch ? app.batch.values().next().value : app.item);
      return;
    }
    enhancePending = true;
    renderEnhanceActions();
    try {
      const answer = await post("/enhance", {
        ...source, method,
        seed: Number($("seed").value || -1),
        seedvr2_model: $("seedvr2").value, ltx_model: $("ltx").value,
        kandinsky_model: $("kandinsky")?.value,
        creativity: Number($("creativity").value ?? 4),
        temperature: Number($("temperature").value || 0),
        with_texture: Boolean($("k3d-texture")?.checked ?? true),
        face_preset: $("k3d-face-preset")?.value || "standard_prop",
        max_faces: Number($("k3d-faces")?.value || 36000),
        renderer: $("k3d-renderer")?.value || "auto",
        ...k3dCutoutParams(),
        prompt: $("prompt").value, force_offload: $("offload").checked, resolution: $("resolution").value,
      });
      takeRuns(answer.runs);
    } finally {
      enhancePending = false;
      renderEnhanceActions();
    }
  });

  // Deletion (Single-item in Inspector, Batch Organize, vs Quarantined Library Upkeep)
  const hideConfirm = () => { $("confirm").hidden = true; $("manage-actions").hidden = false; };
  const hideUpkeepConfirm = () => { $("upkeep-confirm").hidden = true; $("upkeep-actions").hidden = false; };
  const hideBatchDeleteConfirm = () => {
    if ($("batch-delete-confirm")) $("batch-delete-confirm").hidden = true;
    if ($("batch-delete-actions")) $("batch-delete-actions").hidden = false;
  };

  const askSelectedDeletion = guard(async () => {
    const item = app.item;
    if (!item) return;
    if (isRemote()) {
      $("confirm-text").textContent =
        `Permanently delete ${item.name} from ${app.remote?.label || "remote server"}? Sidecars and previews are removed too.`;
      $("confirm").hidden = false;
      $("manage-actions").hidden = true;
      queueFit();
      return;
    }
    const answer = await post("/delete/prepare", {mode: item.mode, path: item.path, action: "selected"});
    if (app.item !== item) return;
    $("confirm-text").textContent = answer.message;
    $("confirm").hidden = false;
    $("manage-actions").hidden = true;
    queueFit();
  });

  const confirmSelectedDeletion = guard(async () => {
    const path = app.selected;
    const mode = app.item?.mode || app.mode;
    try {
      if (isRemote()) {
        const answer = await post("/remote/delete", {items: [{mode, path}]});
        if (answer.remote) app.remote = answer.remote;
        toast(answer.message || "Deleted remote item.");
        if (app.selected === path) clearSelection();
      } else {
        const answer = await post("/delete/confirm", {mode, path});
        toast(answer.message);
        if (app.selected === path) clearSelection();
      }
    } finally {
      hideConfirm();
      await loadItems();
    }
  });

  const runBatchAnnotate = guard(async (changes) => {
    if (!app.batch?.size) return;
    const items = Array.from(app.batch.values(), (entry) => ({
      mode: entry.mode || app.mode,
      path: entry.path,
    }));
    const endpoint = isRemote() ? "/remote/annotate" : "/annotate-batch";
    const answer = await post(endpoint, {items, ...changes});
    for (const upd of answer.updated || []) {
      const listed = app.items.find((it) => it.path === upd.path);
      if (listed) {
        listed.favorite = upd.favorite;
        if (Array.isArray(upd.tags)) listed.tags = upd.tags;
      }
      cards.get(upd.path)?.setFavorite(upd.favorite);
    }
    toast(answer.message || "Updated selected items.");
    if (app.favorite && changes.favorite === false) await loadItems();
  });

  const askBatchDeletion = () => {
    const count = app.batch?.size ?? 0;
    if (!count) return;
    const where = isRemote() ? `on ${app.remote?.label || "the remote server"}` : "from the local library";
    $("batch-delete-confirm-text").textContent =
      `Permanently delete ${count} selected item${count === 1 ? "" : "s"} ${where}? Items used by active jobs stay protected.`;
    $("batch-delete-confirm").hidden = false;
    $("batch-delete-actions").hidden = true;
    queueFit();
  };

  const confirmBatchDeletion = guard(async () => {
    if (!app.batch?.size) return;
    const items = Array.from(app.batch.values(), (entry) => ({
      mode: entry.mode || app.mode,
      path: entry.path,
    }));
    const endpoint = isRemote() ? "/remote/delete" : "/delete-batch";
    try {
      const answer = await post(endpoint, {items});
      if (answer.remote) app.remote = answer.remote;
      for (const del of answer.deleted || []) {
        app.batch?.delete(del.path);
      }
      toast(answer.message || "Deleted selected media.");
    } finally {
      hideBatchDeleteConfirm();
      await loadItems({reset: true});
    }
  });

  const askLibraryDeletion = guard(async () => {
    const answer = await post("/delete/prepare", {mode: app.mode, path: app.selected, action: "library"});
    $("upkeep-confirm-text").textContent = answer.message;
    $("upkeep-confirm").hidden = false;
    $("upkeep-actions").hidden = true;
  });

  const confirmLibraryDeletion = guard(async () => {
    const path = app.selected;
    try {
      const answer = await post("/delete/confirm", {mode: app.mode, path});
      toast(answer.message);
      if (app.selected === path) clearSelection();
      $("add-dialog").close();
    } finally {
      hideUpkeepConfirm();
      await loadItems({reset: true});
    }
  });

  // Long work -----------------------------------------------------------------
  const RUN_STATUS = {scan: "scan-status", download: "download-status", enhance: "enhance-status", transfer: "transfer-status"};
  let lastLivePreviewUrl = null;
  let livePreviewBlobUrl = null;
  let livePreviewInFlight = false;
  let pendingLivePreviewUrl = null;

  const clearLivePreview = () => {
    lastLivePreviewUrl = null;
    pendingLivePreviewUrl = null;
    $("enhance-live-box").hidden = true;
    if (livePreviewBlobUrl) {
      URL.revokeObjectURL(livePreviewBlobUrl);
      livePreviewBlobUrl = null;
    }
  };

  const pumpLivePreview = async () => {
    if (livePreviewInFlight || !pendingLivePreviewUrl) return;
    const targetUrl = pendingLivePreviewUrl;
    pendingLivePreviewUrl = null;
    livePreviewInFlight = true;
    try {
      const response = await fetch(targetUrl, {credentials: "same-origin"});
      if (!response.ok) return;
      const blob = await response.blob();
      if (!lastLivePreviewUrl) return; // Run finished while fetching.
      const nextBlobUrl = URL.createObjectURL(blob);
      const prevBlobUrl = livePreviewBlobUrl;
      livePreviewBlobUrl = nextBlobUrl;
      const img = $("enhance-live-preview");
      img.onload = () => {
        if (prevBlobUrl && prevBlobUrl !== livePreviewBlobUrl) URL.revokeObjectURL(prevBlobUrl);
      };
      img.src = nextBlobUrl;
      if (svgViewer.live && $("svg-viewer-dialog").open) {
        updateLiveSvgViewer(nextBlobUrl, app.runs.enhance?.status || "");
      }
    } catch {
      // Transient fetch errors will retry on the next poll tick.
    } finally {
      livePreviewInFlight = false;
      if (pendingLivePreviewUrl && lastLivePreviewUrl) pumpLivePreview();
    }
  };

  const anyActive = () => Object.values(app.runs).some((run) => run?.active);
  const takeRuns = (runs) => {
    app.runs = runs || {};
    for (const [kind, run] of Object.entries(app.runs)) {
      if (!run) continue;
      const node = $(kind === "transfer" ? "transfer-status" : (run.batch ? "batch-status" : RUN_STATUS[kind]));
      if (node) {
        node.textContent = run.error ? `${run.status} ${run.error}` : run.status;
        node.hidden = false;
      }
      const seen = app.seen[kind];
      const watched = seen && seen.id === run.id && seen.active;
      const unseen = app.baselined && (!seen || seen.id !== run.id);
      if (!run.active && (watched || unseen)) finished(run, kind);
      app.seen[kind] = {id: run.id, active: run.active};
    }
    app.baselined = true;
    $("scan").disabled = Boolean(app.runs.scan?.active);
    $("download-run").disabled = Boolean(app.runs.download?.active);
    const enhancement = app.runs.enhance;
    $("batch-progress").hidden = !enhancement?.batch;
    $("batch-stop").hidden = !enhancement?.active;
    $("batch-stop").disabled = Boolean(enhancement?.stopping);
    const transfer = app.runs.transfer;
    remoteApi?.renderTransferProgress(transfer);
    renderBatch();
    if (app.item) {
      $("remote-item-transfer").disabled = Boolean(transfer?.active);
    }
    const liveUrl = enhancement?.active ? enhancement.preview_url || null : null;
    if (liveUrl) {
      $("enhance-live-box").hidden = false;
      if (liveUrl !== lastLivePreviewUrl) {
        lastLivePreviewUrl = liveUrl;
        pendingLivePreviewUrl = liveUrl;
        pumpLivePreview();
      } else if (svgViewer.live && $("svg-viewer-dialog").open && enhancement?.status) {
        $("svg-viewer-status").textContent = enhancement.status;
      }
    } else if (lastLivePreviewUrl) {
      clearLivePreview();
    } else {
      $("enhance-live-box").hidden = true;
    }
    renderEnhanceActions();
    if (app.runs.scan?.active) $("status").textContent = app.runs.scan.status;
    if (anyActive()) poll();
  };

  const finished = guard(async (run, kind = "") => {
    if (run.error) toast(run.error, true);
    else if (kind === "transfer" && run.status) toast(run.status);
    if (kind === "transfer") {
      const dir = run.direction;
      if ((dir === "pull" || !dir) && !isRemote()) {
        await loadItems();
      } else if (dir === "push" && isRemote()) {
        await loadItems();
      } else if (dir === "push" && !isRemote() && app.remote) {
        try {
          const st = await request("GET", "/remote/status");
          if (st?.remote) { app.remote = st.remote; syncWorkspaceChrome(); }
        } catch { /* Non-fatal status refresh. */ }
      }
      return;
    }
    if (run.result && run.mode && !app.batch && !isRemote()) {
      if (app.mode !== "All" && app.mode !== run.mode) changeMode(run.mode);
      if (await loadItems({reset: true})) await select(run.result, {itemMode: run.mode});
      if (svgViewer.live && $("svg-viewer-dialog").open && app.item?.svg) {
        openSvgViewer({url: app.item.url, title: app.item.name, live: false, keepOpen: true});
      }
      return;
    }
    await loadItems();
  });

  const poll = async () => {
    if (app.polling) return;
    app.polling = true;
    let failures = 0;
    try {
      while (anyActive()) {
        const delay = app.runs.transfer?.active ? 450 : (app.runs.enhance?.active ? 600 : 1200);
        await new Promise((resolve) => setTimeout(resolve, delay * 2 ** failures));
        let result;
        try {
          result = await request("GET", "/run");
          if (!result?.runs) throw new Error("Missing media job status.");
        } catch (error) {
          if (error.status && error.status < 500 && error.status !== 429) throw error;
          if (++failures > 3) throw error;
          continue;
        }
        failures = 0;
        takeRuns(result.runs);
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      app.polling = false;
    }
  };

  // Fullscreen SVG Zoom & Pan Viewer ------------------------------------------
  const SVG_MIN_ZOOM = 0.1;
  const SVG_MAX_ZOOM = 20;
  const SVG_HINT = "Scroll to zoom · Drag to pan · Double-click to toggle 200%";
  const svgViewer = {zoom: 1, baseW: 1024, baseH: 1024, live: false, url: "", fitted: true};

  const applySvgZoom = (nextZoom, {anchorX = null, anchorY = null} = {}) => {
    const vp = $("svg-viewer-viewport");
    const img = $("svg-viewer-img");
    const prevZoom = svgViewer.zoom || 1;
    const clamped = Math.min(SVG_MAX_ZOOM, Math.max(SVG_MIN_ZOOM, nextZoom));
    const ratio = clamped / prevZoom;
    const rect = vp.getBoundingClientRect();
    const cx = anchorX !== null ? anchorX - rect.left : vp.clientWidth / 2;
    const cy = anchorY !== null ? anchorY - rect.top : vp.clientHeight / 2;
    const prevScrollLeft = vp.scrollLeft;
    const prevScrollTop = vp.scrollTop;

    svgViewer.zoom = clamped;
    img.style.width = `${Math.max(1, Math.round(svgViewer.baseW * clamped))}px`;
    img.style.height = `${Math.max(1, Math.round(svgViewer.baseH * clamped))}px`;
    $("svg-zoom-level").textContent = `${Math.round(clamped * 100)}%`;

    if (Math.abs(ratio - 1) > 1e-4) {
      vp.scrollLeft = Math.max(0, (prevScrollLeft + cx) * ratio - cx);
      vp.scrollTop = Math.max(0, (prevScrollTop + cy) * ratio - cy);
    }
  };

  const fitSvgViewer = () => {
    const vp = $("svg-viewer-viewport");
    const availW = Math.max(120, vp.clientWidth - 48);
    const availH = Math.max(120, vp.clientHeight - 48);
    const scale = Math.min(availW / svgViewer.baseW, availH / svgViewer.baseH);
    svgViewer.fitted = true;
    applySvgZoom(scale);
    vp.scrollLeft = Math.max(0, (vp.scrollWidth - vp.clientWidth) / 2);
    vp.scrollTop = Math.max(0, (vp.scrollHeight - vp.clientHeight) / 2);
  };

  const updateLiveSvgViewer = (url, statusText = "") => {
    const img = $("svg-viewer-img");
    svgViewer.url = url;
    img.src = url;
    $("svg-viewer-status").textContent = statusText || SVG_HINT;
  };

  const openSvgViewer = ({url, title, live = false, status = "", keepOpen = false}) => {
    const dialog = $("svg-viewer-dialog");
    const img = $("svg-viewer-img");
    svgViewer.live = Boolean(live);
    svgViewer.url = url;
    $("svg-viewer-title").textContent = title || "SVG Viewer";
    $("svg-viewer-live").hidden = !svgViewer.live;
    $("svg-viewer-status").textContent = status || SVG_HINT;
    if (!keepOpen && !dialog.open) dialog.showModal();
    img.onload = () => {
      const nw = img.naturalWidth || 1024;
      const nh = img.naturalHeight || 1024;
      svgViewer.baseW = nw;
      svgViewer.baseH = nh;
      $("svg-viewer-dims").textContent = `${nw} × ${nh}`;
      if (!keepOpen || svgViewer.fitted) {
        fitSvgViewer();
      } else {
        applySvgZoom(svgViewer.zoom);
      }
    };
    img.src = url;
  };

  const bindSvgViewer = () => {
    const dialog = $("svg-viewer-dialog");
    const vp = $("svg-viewer-viewport");
    const fsBtn = $("svg-native-fullscreen");

    $("svg-fullscreen").addEventListener("click", () => {
      if (app.item?.svg) openSvgViewer({url: app.item.url, title: app.item.name, live: false});
    });
    const openLiveViewer = () => {
      const run = app.runs.enhance;
      const src = livePreviewBlobUrl || lastLivePreviewUrl;
      if (!src) return;
      openSvgViewer({
        url: src,
        title: app.item?.name ? `${app.item.name} → SVG` : "Live SVG drawing",
        live: true,
        status: run?.status || "",
      });
    };
    $("enhance-live-fullscreen").addEventListener("click", openLiveViewer);
    $("enhance-live-preview").addEventListener("click", openLiveViewer);

    $("svg-zoom-in").addEventListener("click", () => { svgViewer.fitted = false; applySvgZoom(svgViewer.zoom * 1.25); });
    $("svg-zoom-out").addEventListener("click", () => { svgViewer.fitted = false; applySvgZoom(svgViewer.zoom / 1.25); });
    $("svg-zoom-fit").addEventListener("click", fitSvgViewer);
    $("svg-zoom-100").addEventListener("click", () => { svgViewer.fitted = false; applySvgZoom(1); });
    $("svg-viewer-close").addEventListener("click", () => dialog.close());

    $("svg-bg-switch").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-bg]");
      if (!button) return;
      for (const other of $("svg-bg-switch").querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
      vp.dataset.bg = button.dataset.bg;
    });

    const syncNativeFs = () => {
      const active = document.fullscreenElement === dialog;
      fsBtn.setAttribute("aria-pressed", String(active));
      fsBtn.textContent = active ? "Exit fullscreen" : "Fullscreen";
      if (dialog.open && svgViewer.fitted) requestAnimationFrame(fitSvgViewer);
    };
    fsBtn.hidden = typeof dialog.requestFullscreen !== "function";
    fsBtn.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement === dialog) await document.exitFullscreen();
        else await dialog.requestFullscreen();
      } catch { /* Fullscreen may be blocked by browser policy. */ }
    });
    document.addEventListener("fullscreenchange", syncNativeFs);
    dialog.addEventListener("close", () => {
      svgViewer.live = false;
      if (document.fullscreenElement === dialog) document.exitFullscreen().catch(() => {});
    });

    vp.addEventListener("wheel", (event) => {
      event.preventDefault();
      svgViewer.fitted = false;
      const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
      applySvgZoom(svgViewer.zoom * factor, {anchorX: event.clientX, anchorY: event.clientY});
    }, {passive: false});

    vp.addEventListener("dblclick", (event) => {
      if (svgViewer.fitted) {
        svgViewer.fitted = false;
        applySvgZoom(2, {anchorX: event.clientX, anchorY: event.clientY});
      } else {
        fitSvgViewer();
      }
    });

    let drag = null;
    vp.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      drag = {x: event.clientX, y: event.clientY, left: vp.scrollLeft, top: vp.scrollTop};
      vp.classList.add("dragging");
      vp.setPointerCapture(event.pointerId);
    });
    vp.addEventListener("pointermove", (event) => {
      if (!drag) return;
      vp.scrollLeft = drag.left - (event.clientX - drag.x);
      vp.scrollTop = drag.top - (event.clientY - drag.y);
    });
    const endDrag = (event) => {
      if (!drag) return;
      drag = null;
      vp.classList.remove("dragging");
      if (vp.hasPointerCapture(event.pointerId)) vp.releasePointerCapture(event.pointerId);
    };
    vp.addEventListener("pointerup", endDrag);
    vp.addEventListener("pointercancel", endDrag);

    dialog.addEventListener("keydown", (event) => {
      if (event.key === "+" || event.key === "=") {
        event.preventDefault();
        svgViewer.fitted = false;
        applySvgZoom(svgViewer.zoom * 1.25);
      } else if (event.key === "-" || event.key === "_") {
        event.preventDefault();
        svgViewer.fitted = false;
        applySvgZoom(svgViewer.zoom / 1.25);
      } else if (event.key === "0") {
        event.preventDefault();
        fitSvgViewer();
      } else if (event.key === "1") {
        event.preventDefault();
        svgViewer.fitted = false;
        applySvgZoom(1);
      } else if (event.key.toLowerCase() === "f" && !fsBtn.hidden) {
        event.preventDefault();
        fsBtn.click();
      }
    });
  };

  // Fullscreen Interactive 3D Object Inspector & Export ----------------------
  let modalGlbViewer = null;
  let modalGlbItem = null;
  const disposeModalGlb = () => {
    if (modalGlbViewer) {
      try { modalGlbViewer.dispose(); } catch { /* ignore */ }
      modalGlbViewer = null;
    }
    modalGlbItem = null;
  };

  const openGlbViewer = (item) => {
    if (!item?.model3d) return;
    const dialog = $("glb-viewer-dialog");
    const canvas = $("glb-viewer-canvas");
    const vp = $("glb-viewer-viewport");
    if (!dialog || !canvas || !globalThis.H3GlbViewer) return;
    disposeModalGlb();
    modalGlbItem = item;
    $("glb-viewer-title").textContent = item.name || "3D Object Inspector";
    $("glb-download").href = item.download;
    $("glb-download").setAttribute("download", item.name);
    $("glb-save-view").hidden = isRemote();
    $("glb-save-sheet").hidden = isRemote();
    $("glb-viewer-stats").textContent = "";
    $("glb-viewer-loading").hidden = false;
    $("glb-viewer-loading").textContent = "Loading 3D mesh…";
    $("glb-autorotate").setAttribute("aria-pressed", "false");
    $("glb-wireframe").setAttribute("aria-pressed", "false");
    for (const btn of $("glb-light-switch").querySelectorAll("button")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.light === "studio"));
    }
    for (const btn of $("glb-bg-switch").querySelectorAll("button")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.bg === "dark"));
    }
    vp.dataset.bg = "dark";
    if (!dialog.open) dialog.showModal();
    try {
      const viewer = globalThis.H3GlbViewer.createViewer(canvas, {
        interactive: true,
        autoRotate: false,
        lighting: "studio",
        background: "dark",
        wireframe: false,
      });
      modalGlbViewer = viewer;
      viewer.loadUrl(item.url).then((info) => {
        if (modalGlbViewer !== viewer) return;
        $("glb-viewer-loading").hidden = true;
        const stats = info?.stats;
        if (stats) {
          $("glb-viewer-stats").textContent =
            `${stats.vertices.toLocaleString("en")} verts · ${stats.triangles.toLocaleString("en")} tris · ${stats.hasTextures ? `${stats.textures} tex (PBR)` : "Untextured mesh"}`;
        }
      }).catch((err) => {
        if (modalGlbViewer === viewer) {
          $("glb-viewer-loading").hidden = false;
          $("glb-viewer-loading").textContent = err?.message || "Could not load 3D model.";
        }
      });
    } catch (err) {
      $("glb-viewer-loading").hidden = false;
      $("glb-viewer-loading").textContent = err?.message || "WebGL2 unavailable.";
    }
  };

  const bindGlbViewer = () => {
    const dialog = $("glb-viewer-dialog");
    if (!dialog) return;
    const vp = $("glb-viewer-viewport");
    const fsBtn = $("glb-native-fullscreen");

    $("glb-fullscreen")?.addEventListener("click", () => {
      if (app.item?.model3d) openGlbViewer(app.item);
    });
    $("stage-open-glb")?.addEventListener("click", () => {
      if (app.item?.model3d) openGlbViewer(app.item);
    });
    $("glb-viewer-close")?.addEventListener("click", () => dialog.close());
    $("glb-reset-view")?.addEventListener("click", () => modalGlbViewer?.resetView());
    $("glb-autorotate")?.addEventListener("click", (event) => {
      const next = event.currentTarget.getAttribute("aria-pressed") !== "true";
      event.currentTarget.setAttribute("aria-pressed", String(next));
      modalGlbViewer?.setOptions({autoRotate: next});
    });
    $("glb-wireframe")?.addEventListener("click", (event) => {
      const next = event.currentTarget.getAttribute("aria-pressed") !== "true";
      event.currentTarget.setAttribute("aria-pressed", String(next));
      modalGlbViewer?.setOptions({wireframe: next});
    });
    $("glb-light-switch")?.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-light]");
      if (!button) return;
      for (const other of $("glb-light-switch").querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
      modalGlbViewer?.setOptions({lighting: button.dataset.light});
    });
    $("glb-bg-switch")?.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-bg]");
      if (!button) return;
      for (const other of $("glb-bg-switch").querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
      const bg = button.dataset.bg;
      vp.dataset.bg = bg;
      modalGlbViewer?.setOptions({background: bg === "grid" ? "transparent" : bg});
    });

    const exportView = guard(async (saveToMedia) => {
      if (!modalGlbViewer || !modalGlbItem) return;
      const bg = vp.dataset.bg === "grid" ? "transparent" : vp.dataset.bg;
      const blob = await modalGlbViewer.captureSnapshotBlob({width: 1280, height: 1280, background: bg});
      if (saveToMedia) {
        await saveGlbSnapshotToMedia(blob, modalGlbItem, "view");
      } else {
        const stem = modalGlbItem.name.replace(/\.[^.]+$/, "");
        triggerBlobDownload(blob, `${stem}-view.png`);
        toast("Downloaded 3D view PNG.");
      }
    });
    const exportSheet = guard(async (saveToMedia) => {
      if (!modalGlbViewer || !modalGlbItem) return;
      const bg = vp.dataset.bg === "light" ? "light" : "dark";
      const blob = await modalGlbViewer.captureTurnaroundBlob({cellSize: 512, background: bg});
      if (saveToMedia) {
        await saveGlbSnapshotToMedia(blob, modalGlbItem, "turnaround");
      } else {
        const stem = modalGlbItem.name.replace(/\.[^.]+$/, "");
        triggerBlobDownload(blob, `${stem}-turnaround.png`);
        toast("Downloaded 6-view turnaround sheet PNG.");
      }
    });
    $("glb-export-png")?.addEventListener("click", () => exportView(false));
    $("glb-save-view")?.addEventListener("click", () => exportView(true));
    $("glb-export-sheet")?.addEventListener("click", () => exportSheet(false));
    $("glb-save-sheet")?.addEventListener("click", () => exportSheet(true));

    fsBtn.hidden = typeof dialog.requestFullscreen !== "function";
    fsBtn.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement === dialog) await document.exitFullscreen();
        else await dialog.requestFullscreen();
      } catch { /* ignore */ }
    });
    document.addEventListener("fullscreenchange", () => {
      const active = document.fullscreenElement === dialog;
      fsBtn.setAttribute("aria-pressed", String(active));
      fsBtn.textContent = active ? "Exit fullscreen" : "Fullscreen";
      if (dialog.open) requestAnimationFrame(() => modalGlbViewer?.render());
    });
    dialog.addEventListener("close", () => {
      disposeModalGlb();
      if (document.fullscreenElement === dialog) document.exitFullscreen().catch(() => {});
    });
    dialog.addEventListener("keydown", (event) => {
      if (event.key.toLowerCase() === "r") {
        event.preventDefault();
        modalGlbViewer?.resetView();
      } else if (event.key.toLowerCase() === "f" && !fsBtn.hidden) {
        event.preventDefault();
        fsBtn.click();
      }
    });
  };

  // Add media & Upkeep Sheet --------------------------------------------------
  const showAddTab = (name) => {
    for (const button of $("add-tabs").querySelectorAll("button")) {
      button.setAttribute("aria-selected", String(button.dataset.add === name));
    }
    $("add-file").hidden = name !== "file";
    $("add-link").hidden = name !== "link";
    $("add-upkeep").hidden = name !== "upkeep";
    if (name !== "upkeep") hideUpkeepConfirm();
  };

  const openAddSheet = (tab = "file") => {
    showAddTab(tab);
    $("add-dialog").showModal();
  };

  const IMPORT_IDLE = "The library switches to the last file's type and selects it.";
  let picked = [];
  const kindOf = (file) => {
    if (String(file.name || "").toLowerCase().endsWith(".glb")) return "3D";
    return ({video: "Video", image: "Image", audio: "Audio"})[file.type.split("/")[0]] || null;
  };
  const size = (bytes) => bytes >= 1 << 30 ? `${(bytes / (1 << 30)).toFixed(1)} GB`
    : bytes >= 1 << 20 ? `${(bytes / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;

  const renderPicked = () => {
    const list = $("picked");
    list.hidden = !picked.length;
    $("import-tags-box").hidden = !picked.length;
    list.replaceChildren(...picked.map((file, index) => {
      const kind = kindOf(file);
      return h("li", {},
        h("span", {class: kind ? "kind" : "kind bad", text: kind || "Other"}),
        h("span", {class: "file", text: file.name, title: file.name}),
        h("span", {class: "size", text: size(file.size)}),
        h("button", {
          type: "button", class: "btn quiet icon", "aria-label": `Remove ${file.name}`, text: "✕",
          onclick: () => { picked.splice(index, 1); renderPicked(); },
        }));
    }));
    const count = picked.length;
    $("import-run").disabled = !count;
    $("import-run").textContent = count > 1 ? `Add ${count} files to library` : "Add to library";
    $("import-clear").hidden = !count;
    const unsupported = picked.filter((file) => !kindOf(file)).length;
    $("import-status").textContent = !count ? IMPORT_IDLE
      : unsupported ? `${unsupported} file${unsupported > 1 ? "s aren't" : " isn't"} video, image or audio and may be refused.`
        : IMPORT_IDLE;
    queueFit();
  };

  const pickFiles = (files) => {
    const key = (file) => `${file.name}:${file.size}:${file.lastModified}`;
    const known = new Set(picked.map(key));
    picked = [...picked, ...[...files].filter((file) => !known.has(key(file)))];
    $("import-file").value = "";
    renderPicked();
  };

  const importFiles = guard(async () => {
    if (!picked.length) return;
    const form = new FormData();
    for (const file of picked) form.append("files", file);
    const batchTags = $("import-tags").value.trim();
    if (batchTags) form.append("tags", batchTags);
    $("import-run").disabled = true;
    $("import-status").textContent = picked.length > 1 ? `Adding ${picked.length} files…` : `Adding ${picked[0].name}…`;
    try {
      const answer = await request("POST", "/import", form, {form: true});
      toast(answer.status, answer.failed.length > 0);
      const refused = new Set(answer.failed.map((item) => item.name));
      picked = picked.filter((file) => refused.has(file.name));
      if (!picked.length) $("import-tags").value = "";
      renderPicked();
      $("import-status").textContent = answer.status;
      if (app.mode !== "All") changeMode(answer.mode);
      if (await loadItems({reset: true})) await select(answer.selected, {itemMode: answer.mode});
      if (!picked.length) $("add-dialog").close();
    } finally {
      $("import-run").disabled = !picked.length;
    }
  });

  const cookieSource = () => $("cookie-source").querySelector('[aria-pressed="true"]').dataset.cookie;
  const takeCookies = (answer) => {
    $("cookie-summary").textContent = answer.summary;
    $("cookie-count").hidden = !answer.sites.length;
    $("cookie-count").textContent = `${answer.sites.length} site${answer.sites.length === 1 ? "" : "s"} saved`;
    fillSelect($("cookie-site"), answer.sites, answer.sites[0]);
    $("cookie-delete").disabled = !answer.sites.length;
    if (answer.message) $("cookie-status").textContent = answer.message;
  };
  const saveCookies = guard(async () => {
    if (cookieSource() === "curl") {
      const answer = await post("/cookies/curl", {curl: $("curl").value, domain: $("cookie-domain").value});
      takeCookies(answer);
      if (answer.saved) $("curl").value = "";
    } else {
      const file = $("cookie-file").files?.[0];
      if (!file) throw new Error("Choose a cookies.txt file.");
      const form = new FormData();
      form.append("file", file);
      form.append("domain", $("cookie-domain").value);
      takeCookies(await request("POST", "/cookies/file", form, {form: true}));
    }
  });

  // Frame height -----------------------------------------------------------
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    const isDesktopSplit = window.innerWidth > 820 && app.view !== "compare";
    if (isDesktopSplit) {
      try {
        const parentWin = window.parent;
        const rect = frame.getBoundingClientRect();
        const topOffset = rect.top > 0 && rect.top < parentWin.innerHeight - 300 ? rect.top : 72;
        const targetH = Math.max(660, Math.floor(parentWin.innerHeight - topOffset - 12));
        if (Math.abs(frame.offsetHeight - targetH) > 4) frame.style.height = `${targetH}px`;
        return;
      } catch { /* Cross-origin parent fallback. */ }
    }
    const content = $("app");
    const measured = content && !content.hidden ? Math.ceil(content.scrollHeight) : document.body.scrollHeight;
    const height = Math.max(860, measured + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };

  const {compare, assign, assignEntry, renderTray, renderFilmstrip, renderCompareDecisions, renderCompareDiff, bindCompare} =
    globalThis.createMediaCompare({
      app, guard, toast, request, query, renderGrid, toggleCardFavorite,
      syncWorkspaceChrome, queueFit, pausePreview,
    });
  const {openDecomposition, bindLayers} = globalThis.createMediaLayers({
    API, guard, request, post, query, takeRuns,
    getItem: () => app.item,
    canEnhance: () => !isRemote() && Boolean(app.boot?.enhance?.on),
    onLayerSaved: (path, url) => {
      if (app.item?.path === path) {
        app.item.url = url;
        renderPreview();
      }
      for (const slot of ["a", "b"]) {
        if (app.pair[slot]?.path === path) app.pair[slot].url = url;
      }
      loadItems().catch(() => {});
    },
  });

  // Remote Media Connection, Management & Transfer ----------------------------
  remoteApi = globalThis.createMediaRemote({
    app,
    guard,
    toast,
    request,
    post,
    takeRuns,
    loadItems,
    clearSelection,
    renderKinds,
    renderEngines,
    renderGrid,
    renderTray,
    renderSelection,
    syncWorkspaceChrome,
    queueFit,
  });
  const {openRemoteDialog, runBatchTransfer, bindRemote} = remoteApi;

  const downloadBatchOneByOne = guard(async () => {
    if (!app.batch?.size) return;
    const entries = Array.from(app.batch.values());
    const btn = $("batch-download-each");
    const prevLabel = btn.textContent;
    btn.disabled = true;
    try {
      for (let i = 0; i < entries.length; i++) {
        const entry = entries[i];
        btn.textContent = `Downloading ${i + 1}/${entries.length}…`;
        const a = document.createElement("a");
        a.href = downloadUrlFor(entry);
        a.download = entry.name || "";
        document.body.appendChild(a);
        a.click();
        a.remove();
        if (i + 1 < entries.length) {
          await new Promise((resolve) => setTimeout(resolve, 220));
        }
      }
      toast(`Started ${entries.length} download${entries.length === 1 ? "" : "s"}.`);
    } finally {
      btn.disabled = false;
      btn.textContent = prevLabel;
    }
  });

  // Event Bindings ------------------------------------------------------------
  const bind = () => {
    $("search-form").addEventListener("submit", (event) => {
      event.preventDefault();
      clearTimeout(searchTimer);
      app.query = $("query").value.trim();
      syncFilterChrome();
      guard(() => loadItems({reset: true}))();
    });
    $("query").addEventListener("input", liveSearch);
    $("query-clear").addEventListener("click", guard(async () => {
      clearTimeout(searchTimer);
      $("query").value = "";
      app.query = "";
      syncFilterChrome();
      await loadItems({reset: true});
    }));

    $("favorite-only").addEventListener("click", guard(async () => {
      app.favorite = !app.favorite;
      syncFilterChrome();
      await loadItems({reset: true});
    }));
    $("reset-filters").addEventListener("click", resetFilters);
    $("empty-reset").addEventListener("click", resetFilters);
    $("empty-add").addEventListener("click", () => openAddSheet("file"));

    $("engine").addEventListener("change", guard(async (event) => {
      app.engine = event.target.value;
      syncFilterChrome();
      await loadItems({reset: true});
    }));
    $("sort").addEventListener("change", guard(async (event) => {
      app.sort = event.target.value;
      await loadItems({reset: true});
    }));
    $("refresh").addEventListener("click", guard(() => loadItems({reset: true})));
    $("density-toggle")?.addEventListener("click", () => {
      app.density = app.density === "compact" ? "comfort" : "compact";
      try { localStorage.setItem("h3_media_density", app.density); } catch { /* Storage unavailable. */ }
      syncWorkspaceChrome();
      queueFit();
    });
    $("layout-switch")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-layout]");
      if (!btn || btn.dataset.layout === app.layout) return;
      setLayout(btn.dataset.layout);
    });
    $("inspector-toggle")?.addEventListener("click", () => {
      app.inspectorOpen[app.layout] = !app.inspectorOpen[app.layout];
      syncWorkspaceChrome();
      queueFit();
    });
    $("open-on-stage")?.addEventListener("click", () => setLayout("stage"));
    $("inspector-width-presets")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-width-preset]");
      if (!btn) return;
      const preset = btn.dataset.widthPreset;
      const target = preset === "compact" ? 340 : preset === "wide" ? 580 : 430;
      applyInspectorWidth(target, {save: true});
    });

    // Storyboard / Soundstage-Style Draggable Split Resizer
    const resizer = $("workarea-resizer");
    if (resizer) {
      let drag = null;
      resizer.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        const work = $("browse-workarea");
        drag = {startX: event.clientX, startW: app.splitWidths[app.layout] || 430};
        work?.classList.add("is-resizing");
        resizer.setPointerCapture(event.pointerId);
      });
      resizer.addEventListener("pointermove", (event) => {
        if (!drag) return;
        applyInspectorWidth(drag.startW + (drag.startX - event.clientX), {save: false});
      });
      const finishResize = (event) => {
        if (!drag) return;
        drag = null;
        $("browse-workarea")?.classList.remove("is-resizing");
        if (resizer.hasPointerCapture(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
        applyInspectorWidth(app.splitWidths[app.layout], {save: true});
      };
      resizer.addEventListener("pointerup", finishResize);
      resizer.addEventListener("pointercancel", finishResize);
      resizer.addEventListener("dblclick", (event) => {
        event.preventDefault();
        applyInspectorWidth(DEFAULT_SPLIT_WIDTHS[app.layout] || 430, {save: true});
      });
      resizer.addEventListener("keydown", (event) => {
        const cur = app.splitWidths[app.layout] || 430;
        if (event.key === "ArrowLeft") { event.preventDefault(); applyInspectorWidth(cur + 24, {save: true}); }
        else if (event.key === "ArrowRight") { event.preventDefault(); applyInspectorWidth(cur - 24, {save: true}); }
        else if (event.key === "Home") { event.preventDefault(); applyInspectorWidth(340, {save: true}); }
        else if (event.key === "End") { event.preventDefault(); applyInspectorWidth(580, {save: true}); }
      });
    }

    // Stage controls: stepping, zoom, compare jump, fullscreen
    const stepStage = (delta) => {
      if (!app.items.length) return;
      const curIdx = app.items.findIndex((it) => it.path === app.selected);
      const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + app.items.length) % app.items.length;
      const next = app.items[nextIdx];
      select(next.path, {itemMode: next.mode || app.mode});
      if (delta > 0 && nextIdx >= app.items.length - 4) maybeAutoLoadMore();
    };
    $("stage-prev")?.addEventListener("click", () => stepStage(-1));
    $("stage-next")?.addEventListener("click", () => stepStage(1));
    $("stage-zoom-group")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-stage-zoom]");
      if (!btn) return;
      app.stageZoom = btn.dataset.stageZoom;
      resetStagePan();
      syncWorkspaceChrome();
    });
    $("stage-bg-group")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-stage-bg]");
      if (!btn) return;
      const kind = resolveStageMediaKind();
      if (kind === "image" || kind === "layered" || kind === "svg") {
        app.stageBgByKind[kind] = btn.dataset.stageBg;
        applyStageMediaAdaptation();
      }
    });
    $("stage-rate-group")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-stage-rate]");
      if (!btn) return;
      app.stageRate = Number(btn.dataset.stageRate) || 1;
      applyStageMediaAdaptation();
    });
    $("stage-loop-toggle")?.addEventListener("click", () => {
      app.stageLoop = !app.stageLoop;
      applyStageMediaAdaptation();
    });
    $("stage-open-layers")?.addEventListener("click", () => $("layers-open")?.click());
    $("stage-open-svg")?.addEventListener("click", () => $("svg-fullscreen")?.click());

    // Stage 200% zoom drag-to-pan on image well
    const stageWell = $("stage-well");
    if (stageWell) {
      let panDrag = null;
      stageWell.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || app.layout !== "stage" || app.stageZoom !== "200") return;
        const kind = resolveStageMediaKind();
        if (kind !== "image" && kind !== "layered" && kind !== "svg") return;
        panDrag = {x: event.clientX, y: event.clientY, startX: stagePan.x, startY: stagePan.y};
        $("stage-hero-mount")?.classList.add("is-panning");
        stageWell.setPointerCapture(event.pointerId);
      });
      stageWell.addEventListener("pointermove", (event) => {
        if (!panDrag) return;
        stagePan = {
          x: Math.max(-420, Math.min(420, panDrag.startX + (event.clientX - panDrag.x))),
          y: Math.max(-320, Math.min(320, panDrag.startY + (event.clientY - panDrag.y))),
        };
        applyStagePan();
      });
      const endPan = (event) => {
        if (!panDrag) return;
        panDrag = null;
        $("stage-hero-mount")?.classList.remove("is-panning");
        if (stageWell.hasPointerCapture(event.pointerId)) stageWell.releasePointerCapture(event.pointerId);
      };
      stageWell.addEventListener("pointerup", endPan);
      stageWell.addEventListener("pointercancel", endPan);
    }

    // Audio Studio Deck click/keyboard seek on waveform
    const audioWave = $("stage-audio-wave");
    const seekAudioRatio = (ratio) => {
      const audio = $("preview")?.querySelector("audio");
      if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) return;
      audio.currentTime = Math.min(audio.duration, Math.max(0, ratio * audio.duration));
      updateStageAudioProgress(audio);
    };
    audioWave?.addEventListener("click", (event) => {
      const rect = audioWave.getBoundingClientRect();
      if (rect.width <= 0) return;
      seekAudioRatio((event.clientX - rect.left) / rect.width);
    });
    audioWave?.addEventListener("keydown", (event) => {
      const audio = $("preview")?.querySelector("audio");
      if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) return;
      if (event.key === "ArrowRight") { event.preventDefault(); seekAudioRatio((audio.currentTime + 5) / audio.duration); }
      else if (event.key === "ArrowLeft") { event.preventDefault(); seekAudioRatio((audio.currentTime - 5) / audio.duration); }
    });
    $("stage-open-compare")?.addEventListener("click", () => {
      if (app.pair.a && app.pair.b && !$("compare-view").children.length) compare();
      else setWorkspaceView("compare");
    });
    $("stage-fullscreen")?.addEventListener("click", async () => {
      const mount = $("stage-hero-mount");
      if (!mount?.requestFullscreen) return;
      try {
        if (document.fullscreenElement === mount) await document.exitFullscreen();
        else await mount.requestFullscreen();
      } catch { /* Fullscreen blocked by browser policy. */ }
    });

    // Table select-all checkbox
    $("table-select-all")?.addEventListener("change", (event) => {
      if (event.target.checked) {
        if (!app.batch) app.batch = new Map();
        for (const entry of app.items) app.batch.set(entry.path, entry);
      } else if (app.batch) {
        for (const entry of app.items) app.batch.delete(entry.path);
        if (!app.batch.size && app.view !== "batch") app.batch = null;
      }
      renderGrid();
      renderSelection();
      syncWorkspaceChrome();
    });

    // Scroll-to-top + Automatic Infinite Scroll (both desktop pane & mobile viewport)
    const browseScroll = $("browse-scroll");
    const checkScrollNearBottom = () => {
      if (app.layout === "stage" || app.view === "compare") return;
      if (window.innerWidth > 820 && browseScroll) {
        const top = browseScroll.scrollTop;
        if ($("scroll-top-btn")) $("scroll-top-btn").hidden = top < 260;
        if (browseScroll.scrollHeight > browseScroll.clientHeight + 4
            && top + browseScroll.clientHeight >= browseScroll.scrollHeight - 280) {
          maybeAutoLoadMore();
        }
      } else {
        const doc = document.documentElement;
        if ($("scroll-top-btn")) $("scroll-top-btn").hidden = window.scrollY < 320;
        if (window.scrollY + window.innerHeight >= doc.scrollHeight - 320) {
          maybeAutoLoadMore();
        }
      }
    };
    browseScroll?.addEventListener("scroll", checkScrollNearBottom, {passive: true});
    window.addEventListener("scroll", checkScrollNearBottom, {passive: true});
    $("scroll-top-btn")?.addEventListener("click", () => {
      const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (window.innerWidth > 820 && browseScroll) {
        browseScroll.scrollTo({top: 0, behavior: smooth ? "smooth" : "auto"});
      } else {
        window.scrollTo({top: 0, behavior: smooth ? "smooth" : "auto"});
      }
    });
    if (typeof IntersectionObserver === "function") {
      const sentinel = $("infinite-sentinel");
      if (sentinel && browseScroll) {
        const paneObserver = new IntersectionObserver((entries) => {
          if (window.innerWidth > 820 && entries.some((entry) => entry.isIntersecting)) maybeAutoLoadMore();
        }, {root: browseScroll, rootMargin: "320px 0px"});
        paneObserver.observe(sentinel);
        const docObserver = new IntersectionObserver((entries) => {
          if (window.innerWidth <= 820 && entries.some((entry) => entry.isIntersecting)) maybeAutoLoadMore();
        }, {root: null, rootMargin: "320px 0px"});
        docObserver.observe(sentinel);
      }
      const strip = $("stage-filmstrip");
      const stripSentinel = $("stage-filmstrip-sentinel");
      if (strip && stripSentinel) {
        new IntersectionObserver((entries) => {
          if (app.layout === "stage" && entries.some((entry) => entry.isIntersecting)) maybeAutoLoadMore();
        }, {root: strip, rootMargin: "0px 240px 0px 0px"}).observe(stripSentinel);
      }
    }

    // Keyboard shortcuts (1/2/3 layouts, Stage stepping/star/enhance/fullscreen)
    document.addEventListener("keydown", (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (document.querySelector("dialog[open]")) return;
      const tag = event.target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || event.target?.isContentEditable) return;
      if (event.key === "1") { setLayout("catalog"); return; }
      if (event.key === "2") { setLayout("stage"); return; }
      if (event.key === "3") { setLayout("table"); return; }
      if (app.layout === "stage" && app.view === "browse") {
        if (event.key === "ArrowLeft") { event.preventDefault(); stepStage(-1); }
        else if (event.key === "ArrowRight") { event.preventDefault(); stepStage(1); }
        else if (event.key === " " && tag !== "BUTTON" && tag !== "A") {
          const media = $("preview")?.querySelector("video, audio");
          if (media) {
            event.preventDefault();
            if (media.paused) media.play().catch(() => {});
            else media.pause();
          }
        } else if (event.key.toLowerCase() === "s" && app.item && canManage()) {
          event.preventDefault();
          annotate({favorite: !app.item.favorite});
        } else if (event.key.toLowerCase() === "e" && !$("tab-enhance").hidden) {
          event.preventDefault();
          app.inspectorOpen.stage = true;
          app.tab = "enhance";
          renderTabs();
          syncWorkspaceChrome();
        } else if (event.key.toLowerCase() === "f" && !$("stage-fullscreen")?.hidden) {
          event.preventDefault();
          $("stage-fullscreen")?.click();
        }
      }
    });

    $("more").addEventListener("click", guard(async () => { await loadItems({more: true}); }));

    // Workspace View Switcher
    $("mode-browse").addEventListener("click", () => setWorkspaceView("browse"));
    $("mode-compare").addEventListener("click", () => {
      if (app.pair.a && app.pair.b && !$("compare-view").children.length) {
        compare();
      } else {
        setWorkspaceView("compare");
      }
    });
    $("mode-batch").addEventListener("click", () => setWorkspaceView(app.view === "batch" ? "browse" : "batch"));
    $("compare-back").addEventListener("click", () => setWorkspaceView("browse"));

    // Mobile Quick Jump
    $("mobile-inspect-jump").addEventListener("click", () => {
      const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
      $("inspector")?.scrollIntoView({behavior: smooth ? "smooth" : "auto", block: "start"});
    });
    $("mobile-back-grid").addEventListener("click", () => {
      const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
      $("browse-pane")?.scrollIntoView({behavior: smooth ? "smooth" : "auto", block: "start"});
    });

    // Inspector
    $("stage-switch").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-stage]");
      if (!button || button.dataset.stage === app.stage) return;
      pausePreview();
      app.stage = button.dataset.stage;
      renderPreview();
      queueFit();
    });
    $("favorite").addEventListener("click", () => annotate({favorite: !app.item?.favorite}));
    $("copy-prompt").addEventListener("click", () => {
      if (app.item?.prompt) copyToClipboard(app.item.prompt, toast, "Generation prompt copied.");
    });
    $("tags-save").addEventListener("click", () => annotate({tags: $("tags").value}, "Asset annotations saved."));
    $("tags").addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); $("tags-save").click(); }
    });
    $("add-a").addEventListener("click", () => assign("a"));
    $("add-b").addEventListener("click", () => assign("b"));

    bindCompare();
    bindLayers();
    bindSvgViewer();
    bindGlbViewer();

    // Set as & Inspector Tabs
    $("set-as-apply").addEventListener("click", guard(async () => {
      if (!$("set-as-name").value) throw new Error("Choose an image input from Set as.");
      const answer = await post("/set-as", {path: app.item.path, name: $("set-as-name").value});
      $("set-as-status").textContent = answer.message;
    }));
    $("tabs").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-tab]");
      if (!button) return;
      app.tab = button.dataset.tab;
      renderTabs();
      queueFit();
    });

    // Source switcher, Remote Connect Dialog & Transfer Progress
    bindRemote();

    // Batch Organize & Delete (Local + Manageable Remote)
    $("batch-star")?.addEventListener("click", () => runBatchAnnotate({favorite: true}));
    $("batch-unstar")?.addEventListener("click", () => runBatchAnnotate({favorite: false}));
    $("batch-tags-add")?.addEventListener("click", () => {
      const text = $("batch-tags-input").value.trim();
      if (!text) return toast("Enter one or more comma-separated tags first.", true);
      runBatchAnnotate({add_tags: text});
      $("batch-tags-input").value = "";
    });
    $("batch-tags-remove")?.addEventListener("click", () => {
      const text = $("batch-tags-input").value.trim();
      if (!text) return toast("Enter one or more comma-separated tags to remove.", true);
      runBatchAnnotate({remove_tags: text});
      $("batch-tags-input").value = "";
    });
    $("batch-delete-ask")?.addEventListener("click", askBatchDeletion);
    $("batch-delete-yes")?.addEventListener("click", confirmBatchDeletion);
    $("batch-delete-no")?.addEventListener("click", hideBatchDeleteConfirm);

    // Batch & Enhance
    $("method").addEventListener("change", renderMethod);
    $("k3d-face-preset")?.addEventListener("change", syncK3dControls);
    $("k3d-bg-mode")?.addEventListener("change", () => { k3dUserPickedMode = true; resetK3dPreview(); syncK3dControls(); });
    $("k3d-tol")?.addEventListener("input", () => { if ($("k3d-tol-val")) $("k3d-tol-val").textContent = $("k3d-tol").value; });
    $("k3d-preview-btn")?.addEventListener("click", () => prepareK3dCutout({saveToMedia: false}));
    $("k3d-save-rgba-btn")?.addEventListener("click", () => prepareK3dCutout({saveToMedia: true}));
    $("batch-toggle").addEventListener("click", () => setWorkspaceView(app.batch ? "browse" : "batch"));
    $("batch-exit")?.addEventListener("click", () => setWorkspaceView("browse"));
    $("batch-select-all").addEventListener("click", () => {
      if (!app.batch) app.batch = new Map();
      for (const entry of app.items) {
        if (!app.batch.has(entry.path)) app.batch.set(entry.path, entry);
      }
      renderGrid();
      renderSelection();
      syncWorkspaceChrome();
    });
    $("batch-clear").addEventListener("click", () => {
      if (!app.batch) return;
      app.batch.clear();
      renderGrid();
      renderSelection();
      syncWorkspaceChrome();
    });
    $("batch-download")?.addEventListener("click", guard(async () => {
      if (!app.batch?.size) return;
      const btn = $("batch-download");
      const prevLabel = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Packing ZIP…";
      try {
        const endpoint = isRemote() ? `${API}/remote/download-batch` : `${API}/download-batch`;
        const items = Array.from(app.batch.values(), (entry) => ({
          mode: entry.mode || app.mode,
          path: entry.path,
          name: entry.name,
        }));
        const res = await fetch(endpoint, {
          method: "POST",
          credentials: "same-origin",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({mode: app.mode, items}),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || err.message || `Download failed (${res.status})`);
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${isRemote() ? "remote-" : ""}media-batch-${app.batch.size}.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
      } finally {
        btn.disabled = false;
        btn.textContent = prevLabel;
      }
    }));
    $("batch-download-each")?.addEventListener("click", downloadBatchOneByOne);
    $("batch-transfer")?.addEventListener("click", runBatchTransfer);
    $("batch-transfer-run")?.addEventListener("click", runBatchTransfer);
    $("batch-transfer-connect")?.addEventListener("click", () => openRemoteDialog({switchOnConnect: false}));
    $("batch-settings").addEventListener("click", () => $("method").focus());
    $("enhance-run").addEventListener("click", enhance);
    const stopEnhancement = guard(async () => {
      const answer = await post("/enhance/stop");
      toast(answer.message);
      takeRuns(answer.runs);
    });
    $("enhance-stop").addEventListener("click", stopEnhancement);
    $("batch-stop").addEventListener("click", stopEnhancement);

    // Deletion (Single-item vs Quarantined Upkeep)
    $("delete-selected").addEventListener("click", askSelectedDeletion);
    $("confirm-yes").addEventListener("click", confirmSelectedDeletion);
    $("confirm-no").addEventListener("click", guard(async () => {
      hideConfirm();
      if (!isRemote()) await post("/delete/cancel");
    }));

    $("empty-library").addEventListener("click", askLibraryDeletion);
    $("upkeep-confirm-yes").addEventListener("click", confirmLibraryDeletion);
    $("upkeep-confirm-no").addEventListener("click", guard(async () => { hideUpkeepConfirm(); await post("/delete/cancel"); }));

    // Add media & Upkeep Sheet
    $("add-open").addEventListener("click", () => openAddSheet("file"));
    $("upkeep-open").addEventListener("click", () => openAddSheet("upkeep"));
    for (const id of ["add-close", "add-done"]) $(id).addEventListener("click", () => $("add-dialog").close());
    $("add-dialog").addEventListener("close", () => {
      if (! $("upkeep-confirm").hidden) {
        hideUpkeepConfirm();
        post("/delete/cancel").catch(() => {});
      }
    });
    $("add-tabs").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-add]");
      if (button) showAddTab(button.dataset.add);
    });
    $("import-file").addEventListener("change", (event) => pickFiles(event.target.files || []));
    const drop = $("drop");
    drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (event) => {
      event.preventDefault();
      drop.classList.remove("over");
      if (event.dataTransfer?.files?.length) pickFiles(event.dataTransfer.files);
    });
    $("import-run").addEventListener("click", importFiles);
    $("import-clear").addEventListener("click", () => { picked = []; $("import-tags").value = ""; renderPicked(); });
    $("download-run").addEventListener("click", guard(async () => {
      const answer = await post("/download", {url: $("url").value, quality: $("quality").value});
      takeRuns(answer.runs);
    }));
    $("download-info").addEventListener("click", guard(async () => {
      $("download-status").hidden = false;
      $("download-status").textContent = "Checking the link…";
      $("download-status").textContent = (await post("/download/info", {url: $("url").value})).message;
    }));
    $("download-stop").addEventListener("click", guard(async () => {
      const answer = await post("/download/stop");
      $("download-status").hidden = false;
      $("download-status").textContent = answer.message;
      takeRuns(answer.runs);
    }));
    $("cookies").addEventListener("toggle", guard(async () => {
      if ($("cookies").open) takeCookies(await request("GET", "/cookies"));
    }));
    $("cookie-source").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-cookie]");
      if (!button) return;
      for (const other of $("cookie-source").querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
      $("curl-box").hidden = button.dataset.cookie !== "curl";
      $("cookie-file-box").hidden = button.dataset.cookie !== "file";
      $("cookie-domain").placeholder = button.dataset.cookie === "curl" ? "Detected from the command" : "youtube.com";
    });
    $("cookie-save").addEventListener("click", saveCookies);
    $("cookie-delete").addEventListener("click", guard(async () => {
      takeCookies(await post("/cookies/delete", {domain: $("cookie-site").value}));
    }));
    $("scan").addEventListener("click", guard(async () => takeRuns((await post("/scan")).runs)));
  };

  const start = async () => {
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    new MutationObserver(queueFit).observe(document.body, {
      subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"],
    });
    document.addEventListener("toggle", queueFit, true);
    window.addEventListener("resize", () => {
      applyInspectorWidth(app.splitWidths[app.layout]);
      queueFit();
    });
    try {
      if (window.frameElement && window.parent && window.parent !== window) {
        window.parent.addEventListener("resize", queueFit);
      }
    } catch { /* Cross-origin parent. */ }

    const whenShown = (callback) => {
      let frame = null;
      try { frame = window.frameElement; } catch { /* Framed by another origin. */ }
      const isShown = () => (frame ? frame.getClientRects().length > 0 : innerWidth > 0);
      let shown = isShown();
      new (frame ? window.parent.ResizeObserver : ResizeObserver)(() => {
        const visible = isShown();
        if (visible && !shown) callback();
        shown = visible;
      }).observe(frame || document.documentElement);
    };
    whenShown(() => { if (app.boot) guard(() => loadItems())(); });

    try {
      app.results = await import("./results.js");
      app.results.followSubtitles();
    } catch { app.results = null; }

    try {
      app.boot = await request("GET", "/boot");
      app.remote = app.boot.remote || null;
      if (Array.isArray(app.boot.kinds) && !app.boot.kinds.includes(app.mode)) {
        app.mode = app.boot.kinds[0] || "Video";
      }
      const sort = $("sort");
      sort.replaceChildren(...app.boot.sorts.map(([label, value]) => h("option", {value, text: label})));
      sort.value = app.sort;
      fillSelect($("quality"), app.boot.qualities, app.boot.quality);
      $("set-as-name").replaceChildren(h("option", {value: "", text: "Choose an image input…"}),
        ...app.boot.set_as.map((name) => h("option", {value: name, text: name})));
      const enhance = app.boot.enhance;
      if (enhance.layer_count) {
        const {min, max, default: count} = enhance.layer_count;
        Object.assign($("layer-count"), {min, max, value: count});
      }
      fillSelect($("resolution"), enhance.resolutions, enhance.resolution);
      fillSelect($("seedvr2"), enhance.seedvr2, enhance.seedvr2_default);
      $("seedvr2-help").textContent = enhance.seedvr2_help;
      if (enhance.kandinsky) {
        fillSelect($("kandinsky"), enhance.kandinsky, enhance.kandinsky_default);
        $("kandinsky-help").textContent = enhance.kandinsky_help || "";
      }
      fillSelect($("ltx"), enhance.ltx, enhance.ltx_default);
      $("add-tab-link").hidden = !app.boot.downloads;
      showAddTab("file");
      bind();
      renderKinds();
      renderTray();
      renderSelection();
      $("loading").hidden = true;
      $("app").hidden = false;
      takeRuns(app.boot.runs);
      await guard(loadItems)({reset: true});
    } catch (error) {
      $("loading").textContent = `Media couldn't open: ${error.message}`;
    }
  };
  start();
})();
