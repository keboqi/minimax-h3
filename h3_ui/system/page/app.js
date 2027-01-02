"use strict";
// The System page. Server routes own GPU stats, Drama 3 settings, session Gemini key, project transfer,
// model presence, and media index maintenance; this renders the state and dispatches user actions.
(() => {
  const API = "/system/api";
  const {$, h, createClient, createToast, seg} = globalThis.H3PageCommon;
  const {request, post: rawPost} = createClient(API);
  const post = (path, body = {}) => rawPost(path, body);
  const {toast, guard} = createToast({duration: 4000, errorDuration: 7000});

  const PROJECT_KINDS = [
    ["all", "All"],
    ["soundstage", "Soundstage"],
    ["storyboard", "Storyboard"],
    ["dubbing", "Dubbing"],
    ["remake", "Remake"],
    ["podcast", "Podcast"],
    ["virtual_host", "Virtual Host"],
  ];
  const KIND_LABELS = Object.fromEntries(PROJECT_KINDS.filter(([kind]) => kind !== "all"));
  const CONFLICT_MODES = [
    ["rename", "Transfer as a copy", "Keep both. The incoming project gets a new name."],
    ["skip", "Skip existing", "Leave the project at the destination untouched."],
    ["overwrite", "Overwrite existing", "Replace it. Unchanged clips, stems, cast and takes are reused, so only changes move."],
  ];
  const STORYBOARD_TAKES_MODES = [
    ["all", "All takes"],
    ["in_use", "Takes in use only"],
    ["none", "Without takes"],
  ];
  const STORYBOARD_TAKES_NOTES = {
    all: "Every take, alternate and version history comes along.",
    in_use: "Transfers only each scene's active take, skipping alternate takes and version history. Re-importing back with Overwrite preserves existing local takes.",
    none: "Skips take videos while keeping scene states (Done / Out of date) and continuation latents needed by pending flow scenes. Generate outdated scenes, then re-import back with Overwrite to merge them in.",
  };
  const PRESENCE_FILTERS = [
    ["all", "All"],
    ["local", "Present locally"],
    ["ondemand", "Downloads when used"],
  ];
  const MANAGED_STATUS_FILTERS = [
    ["all", "All"],
    ["Installed", "Installed"],
    ["Missing", "Missing"],
    ["Unverified / incomplete", "Incomplete"],
  ];
  const JOB_STATUS_FILTERS = {
    all: () => true,
    queued: (job) => job.state === "queued",
    active: (job) => job.finished_at == null && job.state !== "queued",
    completed: (job) => job.state === "completed",
    needs_attention: (job) => ["failed", "submission_unknown", "recovering"].includes(job.state),
    cancelled: (job) => job.state === "cancelled",
  };
  const ENGINE_FILTERS = [
    ["all", "All"],
    ["video", "Video"],
    ["image", "Image"],
    ["audio", "Audio / Music"],
    ["production", "Production"],
  ];
  const MODEL_RUNTIME_FILTERS = [
    ["all", "All runtimes"],
    ["h3_serve", "Unified h3-serve"],
    ["tela", "Tela-accelerated"],
    ["comfyui", "ComfyUI"],
    ["selfhost", "Self-hosted"],
  ];
  const ENGINE_RUNTIME_FILTERS = [
    ["all", "All runtimes"],
    ["h3_serve", "Unified h3-serve"],
    ["tela", "Tela-accelerated"],
    ["comfyui", "ComfyUI"],
    ["selfhost", "Self-hosted"],
    ["cloud", "Cloud API"],
  ];
  const RUNTIME_SHORT_LABELS = {
    h3_serve: "h3-serve",
    tela: "Tela",
    comfyui: "ComfyUI",
    selfhost: "Self-hosted",
    cloud: "Cloud API",
  };

  const app = {
    tab: "runtime",
    runtimeTier: "h3_serve",
    servingSubtab: "speech",
    modelsSubtab: "models",
    backend: null,
    serve: null,
    serveBusy: false,
    tela: null,
    telaBusy: false,
    drama3: null,
    zonos3: null,
    llm: null,
    llmError: null,
    basaltBusy: false,
    drama3Error: null,
    geminiKey: null,
    decision: null,
    openaiKey: null,
    hfToken: null,
    projects: null,
    localKind: "all",
    localQuery: "",
    localSelected: new Set(),
    editingKey: null,
    renameDraft: "",
    confirmClearKey: null,
    confirmBatchClear: false,
    confirmDeleteKey: null,
    localClearResults: [],
    localClearing: false,
    localSort: "updated",
    menuKey: null,
    projectsView: "manage",
    reviewKind: "all",
    reviewShow: "all",
    reviewQuery: "",
    reviewShown: [],
    remoteServerApp: "",
    remoteApp: "",
    remoteLoadedUrl: "",
    remoteCanPush: false,
    remoteError: "",
    remoteProjects: [],
    remoteSelected: new Set(),
    tailscalePeers: [],
    tailscaleStatus: "",
    transferMode: "url",
    transferModeChosen: false,
    lastTransfer: null,
    confirmAbortAll: false,
    transferDirection: "pull",
    conflict: "rename",
    storyboardTakes: "all",
    models: null,
    modelRuntimeFilter: "all",
    presenceFilter: "all",
    familyFilter: "all",
    modelQuery: "",
    modelsSelectedOnly: false,
    selectedModels: new Set(),
    confirmModelAction: null,
    modelsRemoving: false,
    modelsFailed: [],
    modelsOpMessage: "",
    modelsOpError: false,
    jobs: null,
    jobsFilter: "all",
    selectedJobId: null,
    selectedFailedVariants: new Set(),
    selectedFinishingVariant: null,
    jobsActionStatus: "",
    jobsActionError: false,
    jobsRecoveryStatus: "",
    jobsRecoveryError: false,
    jobsBusy: false,
    jobsPollTimer: null,
    engines: [],
    engineRuntimeFilter: "all",
    engineFilter: "all",
    runs: {},
    startingRuns: new Set(),
    dismissedTransferRunId: null,
    polling: false,
  };

  // Frame height -------------------------------------------
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    const topbar = document.querySelector(".topbar");
    const shell = document.querySelector(".shell");
    const measured = (topbar?.offsetHeight || 0) + (shell?.scrollHeight || 0);
    const height = Math.max(760, (measured || document.body.scrollHeight) + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => {
      fitQueued = false;
      fitFrame();
    });
  };

  // Rendering helpers ----------------------------------------------------------
  const projectKey = (item) => `${item.kind}:${item.id}`;

  const groupRemoteProjects = (projects) => {
    const order = PROJECT_KINDS.filter(([kind]) => kind !== "all").map(([kind]) => kind);
    const buckets = new Map();
    for (const item of projects || []) {
      const kind = String(item.kind || "other");
      let group = buckets.get(kind);
      if (!group) {
        group = {
          kind,
          label: item.kind_label || (PROJECT_KINDS.find(([k]) => k === kind)?.[1]) || kind,
          items: [],
        };
        buckets.set(kind, group);
      }
      group.items.push(item);
    }
    const ordered = [];
    for (const kind of order) {
      const group = buckets.get(kind);
      if (group && group.items.length) ordered.push(group);
      buckets.delete(kind);
    }
    for (const kind of Array.from(buckets.keys()).sort()) {
      const group = buckets.get(kind);
      if (group && group.items.length) ordered.push(group);
    }
    return ordered;
  };

  const computeVramSegments = () => {
    const b = app.backend || {};
    const vram = b.vram;
    const total = vram && vram.total_gib > 0 ? Number(vram.total_gib) : 0;
    const used = vram && vram.used_gib !== null ? Math.max(0, Number(vram.used_gib)) : 0;
    if (!total) return {total: 0, used: 0, free: 0, serveGib: 0, telaGib: 0, comfyGib: 0, pct: () => 0};
    const serveReadyMib = (app.serve?.loaded_models || [])
      .filter((m) => m.state === "ready")
      .reduce((acc, m) => acc + (Number(m.footprint_mib) || 0), 0);
    const serveGib = Math.min(used, serveReadyMib / 1024);
    const remainder = Math.max(0, used - serveGib);
    const telaActive = Boolean(app.tela?.running && app.tela?.vram_loaded);
    const telaGib = telaActive ? remainder : 0;
    const comfyGib = telaActive ? 0 : remainder;
    const free = vram.free_gib !== null ? Math.max(0, Number(vram.free_gib)) : Math.max(0, total - used);
    const pct = (gib) => Math.min(100, Math.max(0, (gib / total) * 100));
    return {total, used, free, serveGib, telaGib, comfyGib, telaActive, pct};
  };

  const renderGpuCommandStrip = () => {
    const body = $("gpu-command-body");
    if (!body) return;
    const b = app.backend;
    if (!b) return;
    const isStudioLike = b.mode === "studio" || b.mode === "local_studio";
    const isWorkshopGpu = b.mode === "workshop" && Boolean(b.can_unload_vram);

    if (b.mode === "workshop" && !isWorkshopGpu) {
      body.replaceChildren(
        h("div", {class: "callout warn", role: "status"},
          h("div", {class: "row tight"},
            h("span", {class: "pill warn", text: "CPU Workshop"}),
            h("strong", {text: "No local GPU backend attached"})),
          h("p", {class: "small", text: "ComfyUI, Tela, and h3-serve GPU workers are disabled. All UI pages, Media library, Models manager, prompt writers, project transfer, and hosted APIs remain available."})));
      return;
    }

    if (b.mode === "attention") {
      body.replaceChildren(
        h("div", {class: "callout fail", role: "alert"},
          h("strong", {text: "Backend needs attention"}),
          h("p", {class: "mono small", text: b.message || "Backend unavailable."})));
      return;
    }

    const segs = computeVramSegments();
    const t = app.tela || {};
    const leaseNote = b.mode === "studio"
      ? (t.running && t.vram_loaded
        ? "Tela holds active VRAM · Exclusive ComfyUI handoff"
        : "ComfyUI ↔ Tela exclusive handoff · h3-serve capacity reclaim")
      : (isWorkshopGpu ? "Workshop Local GPU Assist" : "Local GPU workers · ComfyUI detached");

    const nodes = [
      h("div", {class: "gpu-cmd-head"},
        h("div", {class: "row tight"},
          h("span", {class: "pill", text: b.status_label || "Ready"}),
          h("strong", {class: "gpu-cmd-title", text: b.gpu || b.headline || "GPU ready"}),
          h("span", {class: "small muted", text: leaseNote})),
        segs.total > 0 && b.vram?.used_gib !== null
          ? h("div", {class: "gpu-cmd-readout mono"},
            h("span", {class: "gpu-cmd-num", text: segs.used.toFixed(1)}),
            h("span", {class: "small muted", text: `/ ${segs.total.toFixed(1)} GiB`}),
            h("span", {class: "gpu-cmd-free", text: `${segs.free.toFixed(1)} GiB free`}))
          : (segs.total > 0
            ? h("span", {class: "mono small muted", text: `${segs.total.toFixed(1)} GiB total VRAM`})
            : null)),
    ];

    if (segs.total > 0 && b.vram?.used_gib !== null) {
      const telaW = segs.pct(segs.telaGib);
      const serveW = segs.pct(segs.serveGib);
      const comfyW = segs.pct(segs.comfyGib);
      nodes.push(
        h("div", {class: "vram-command-bar", role: "img", "aria-label": `VRAM allocation: ${segs.used.toFixed(1)} of ${segs.total.toFixed(1)} GiB used`},
          h("div", {class: "vram-seg seg-tela", style: `width: ${telaW.toFixed(1)}%`}),
          h("div", {class: "vram-seg seg-serve", style: `width: ${serveW.toFixed(1)}%`}),
          h("div", {class: "vram-seg seg-comfy", style: `width: ${comfyW.toFixed(1)}%`})),
        h("div", {class: "vram-legend"},
          h("div", {class: "vram-legend-items"},
            h("span", {class: "vram-legend-item"},
              h("span", {class: "vram-swatch sw-tela", "aria-hidden": "true"}),
              "Tela ",
              h("strong", {class: "mono", text: segs.telaActive ? `${segs.telaGib.toFixed(1)} GiB` : "Idle"})),
            h("span", {class: "vram-legend-item"},
              h("span", {class: "vram-swatch sw-serve", "aria-hidden": "true"}),
              "h3-serve ",
              h("strong", {class: "mono", text: `${segs.serveGib.toFixed(1)} GiB`})),
            h("span", {class: "vram-legend-item"},
              h("span", {class: "vram-swatch sw-comfy", "aria-hidden": "true"}),
              "ComfyUI / Torch ",
              h("strong", {class: "mono", text: `${segs.comfyGib.toFixed(1)} GiB`}))),
          h("span", {class: "mono small muted", text: `${b.vram.used_pct ?? Math.round((segs.used / segs.total) * 100)}% allocated`})));
    }
    body.replaceChildren(...nodes);
  };

  const renderMaintenanceDiagnostics = () => {
    const dl = $("maint-diag-list");
    if (!dl) return;
    const b = app.backend || {};
    const s = app.serve || {};
    const t = app.tela || {};
    const m = app.models || {};
    const rows = [
      ["Runtime mode", b.status_label || "—"],
      ["h3-serve runners", s.runner_count != null ? `${s.runner_count} registered · ${s.state_label || "Standby"}` : "—"],
      ["Tela routing", t.mode_label ? `${t.mode_label} · ${t.state_label || "Standby"}` : "—"],
      ["Local checkpoints", app.models ? `${m.present_count ?? 0} / ${m.total_count ?? 0} local` : "—"],
      ["Saved projects", app.projects ? `${app.projects.projects.length} on this server` : "—"],
    ];
    dl.replaceChildren(...rows.map(([k, v]) =>
      h("div", {class: "diag-row"},
        h("dt", {text: k}),
        h("dd", {class: "mono", text: v}))));
  };

  const renderHeroAndTiles = () => {
    const b = app.backend || {};
    const m = app.models || {};
    const pCount = app.projects?.projects.length;

    // Header pill & ComfyUI actions
    const isStudioLike = b.mode === "studio" || b.mode === "local_studio";
    const isWorkshopGpu = b.mode === "workshop" && Boolean(b.can_unload_vram);
    const pill = $("header-status");
    pill.className = isStudioLike || isWorkshopGpu ? "pill status-pill" : b.mode === "workshop" ? "pill status-pill warn" : "pill status-pill muted-pill";
    if (b.mode === "attention") pill.className = "pill status-pill fail";
    $("header-status-text").textContent = isStudioLike && b.gpu ? `${b.status_label} · ${b.gpu}` : (b.status_label || "System");

    $("open-comfy-link").hidden = !b.can_open_comfyui;
    $("open-comfy-disabled").hidden = Boolean(b.can_open_comfyui);

    // Rail mode tag & ComfyUI heartbeat
    const modeTag = $("rail-mode-tag");
    if (modeTag) {
      modeTag.textContent = b.mode === "studio" ? "Studio" : b.mode === "local_studio" ? "Local GPU" : b.mode === "workshop" ? "CPU" : b.mode ? "Alert" : "—";
    }
    const rVal = $("tile-runtime-val");
    const rDot = $("hb-dot-comfy");
    if (rVal) {
      rVal.textContent = b.mode === "studio"
        ? "Connected"
        : b.mode === "local_studio"
          ? "Detached"
          : isWorkshopGpu
            ? "Local GPU"
            : b.mode === "workshop" ? "Disabled" : b.mode ? "Alert" : "—";
      rVal.className = `hb-val mono ${b.mode === "studio" ? "info" : b.mode === "workshop" ? "warn" : b.mode === "attention" ? "fail" : ""}`.trim();
    }
    if (rDot) {
      rDot.className = `hb-dot ${b.mode === "studio" ? "info" : b.mode === "workshop" ? "warn" : b.mode === "attention" ? "fail" : ""}`.trim();
    }

    const gpuBadge = $("rail-runtime-badge");
    if (gpuBadge) {
      let shortGpu = "";
      if (isStudioLike || isWorkshopGpu) {
        const g = String(b.gpu || b.headline || "");
        const match = g.match(/\b(B200|B100|H200|H100|L40S|L4|A100|RTX\s*\d+)\b/i);
        shortGpu = match ? match[1].toUpperCase().replace(/\s+/g, "") : "GPU";
      } else if (b.mode === "workshop") {
        shortGpu = "CPU";
      }
      gpuBadge.hidden = !shortGpu;
      gpuBadge.textContent = shortGpu;
    }

    // Inline topbar VRAM meter (segmented when breakdown available)
    const vram = b.vram;
    const vramWrap = $("vram-meter-wrap");
    if (isStudioLike && vram && vram.used_gib !== null) {
      if (vramWrap) vramWrap.hidden = false;
      $("tile-vram-val").textContent = `${vram.used_gib.toFixed(1)} / ${vram.total_gib.toFixed(1)} GiB used`;
      $("tile-vram-track").hidden = false;
      const segs = computeVramSegments();
      const hasSplit = segs.serveGib > 0 || segs.telaGib > 0;
      if ($("topbar-seg-tela")) $("topbar-seg-tela").style.width = hasSplit ? `${segs.pct(segs.telaGib).toFixed(1)}%` : "0%";
      if ($("topbar-seg-serve")) $("topbar-seg-serve").style.width = hasSplit ? `${segs.pct(segs.serveGib).toFixed(1)}%` : "0%";
      if ($("topbar-seg-comfy")) $("topbar-seg-comfy").style.width = hasSplit ? `${segs.pct(segs.comfyGib).toFixed(1)}%` : "0%";
      $("tile-vram-bar").style.width = hasSplit ? "0%" : `${Math.min(100, Math.max(0, vram.used_pct || 0))}%`;
      $("tile-vram-sub").textContent = `${vram.free_gib.toFixed(1)} GiB free`;
    } else if (isStudioLike && vram) {
      if (vramWrap) vramWrap.hidden = false;
      $("tile-vram-val").textContent = `${vram.total_gib.toFixed(1)} GiB total`;
      $("tile-vram-track").hidden = true;
      $("tile-vram-sub").textContent = "Usage unavailable";
    } else {
      if (vramWrap) vramWrap.hidden = b.mode === "workshop" && !isWorkshopGpu;
      $("tile-vram-val").textContent = isWorkshopGpu ? "Local GPU" : b.mode === "workshop" ? "Disabled" : "—";
      $("tile-vram-track").hidden = true;
      $("tile-vram-sub").textContent = isWorkshopGpu ? "On-demand VRAM" : b.mode === "workshop" ? "CPU mode active" : b.mode ? "VRAM stats unavailable" : "";
    }

    renderGpuCommandStrip();
    renderRuntimeOverview();
    renderWorkersInspector();
    renderMaintenanceDiagnostics();

    // Tab counts & active jobs jump pill
    const jCounts = app.jobs?.counts;
    const activeJobs = (jCounts?.queued || 0) + (jCounts?.active || 0);
    const totalJobs = jCounts?.total || 0;
    $("tab-jobs-count").hidden = !app.jobs || !totalJobs;
    $("tab-jobs-count").textContent = activeJobs > 0 ? String(activeJobs) : (totalJobs ? String(totalJobs) : "");
    const jobsBtn = $("topbar-jobs-btn");
    if (jobsBtn) {
      jobsBtn.hidden = activeJobs === 0;
      $("topbar-jobs-text").textContent = `${activeJobs} active job${activeJobs === 1 ? "" : "s"}`;
    }
    $("tab-projects-count").hidden = !app.projects;
    $("tab-projects-count").textContent = pCount ?? "";
    $("tab-models-count").hidden = !app.models;
    $("tab-models-count").textContent = app.models ? `${m.present_count}/${m.total_count}` : "";
    const qcEnabled = Boolean(app.decision?.enabled);
    const qcBadge = $("rail-qc-badge");
    if (qcBadge) qcBadge.hidden = !qcEnabled;
    const subQcBadge = $("subtab-qc-badge");
    if (subQcBadge) subQcBadge.hidden = !qcEnabled;
  };

  const selectRuntimeTier = (tier) => {
    app.runtimeTier = tier;
    const tabWrap = $("runtime-tier-tabs");
    if (tabWrap) {
      for (const btn of tabWrap.querySelectorAll("button[data-tier]")) {
        btn.setAttribute("aria-selected", String(btn.dataset.tier === tier));
      }
    }
    const map = {
      h3_serve: "serve-runtime-panel",
      tela: "tela-runtime-panel",
      comfyui: "comfy-runtime-panel",
      workers: "workers-runtime-panel",
    };
    for (const [key, panelId] of Object.entries(map)) {
      const el = $(panelId);
      if (el) el.hidden = key !== tier;
    }
    queueFit();
  };

  const renderWorkersInspector = () => {
    const b = app.backend || {};
    const l = app.llm || {};
    const bs = l.basalt_status || {};
    const st = bs.state || "stopped";

    const pill = $("workers-basalt-pill");
    if (pill) {
      const variant = st === "awake" || st === "remote" ? "" : (st === "asleep" || st === "starting" ? "warn" : (st === "unreachable" ? "fail" : "muted-pill"));
      const stateLabels = {
        awake: "Awake (VRAM)",
        asleep: "Asleep (RAM)",
        starting: "Starting…",
        remote: "Remote ready",
        unreachable: "Unreachable",
        stopped: "Stopped",
      };
      setPill(pill, variant, stateLabels[st] || st);
    }
    const meta = $("workers-basalt-meta");
    if (meta) {
      const bits = [
        bs.is_remote ? bs.base_url : `port ${l.basalt_port || 8095}`,
        l.basalt_model || "Qwen4-35B-A3B NVFP4",
        l.provider === "basalt" ? "Active Global LLM" : `Global LLM: ${l.provider_label || "Cloud"}`,
      ].filter(Boolean);
      meta.textContent = bits.join(" · ");
    }
    const disabled = app.basaltBusy || Boolean(bs.cpu_only && !bs.is_remote);
    if ($("workers-basalt-wake")) $("workers-basalt-wake").disabled = disabled || st === "awake";
    if ($("workers-basalt-sleep")) $("workers-basalt-sleep").disabled = disabled || st === "stopped" || st === "asleep";
    if ($("workers-basalt-stop")) $("workers-basalt-stop").disabled = disabled || st === "stopped" || Boolean(bs.is_remote);

    const cloudNote = $("workers-cloud-note");
    if (cloudNote) {
      const residentWhileCloud = Boolean(l.provider && l.provider !== "basalt" && ["awake", "asleep", "starting"].includes(st));
      cloudNote.hidden = !residentWhileCloud;
      if (residentWhileCloud) {
        cloudNote.textContent = `Global LLM is set to ${l.provider_label || l.provider}, while local Basalt is still ${st}. Use Sleep or Stop above to release it explicitly.`;
      }
    }

    const listEl = $("workers-slots-list");
    if (listEl) {
      const labels = {
        lip_sync: ["Lip-Sync Worker", "MuseTalk / LatentSync / TBDub runtime"],
        dub_tools: ["Dubbing DSP Worker", "Audio separation & forced alignment"],
      };
      const entries = Object.entries(b.workers || {});
      if (entries.length) {
        listEl.replaceChildren(...entries.map(([key, wState]) => {
          const [title, desc] = labels[key] || [key, "Dedicated local worker"];
          const isActive = ["running", "busy"].includes(wState);
          const isIdle = wState === "idle";
          const pillCls = isActive ? "pill" : (isIdle ? "pill info" : "pill muted-pill");
          return h("div", {class: "serve-model-row"},
            h("div", {class: "row tight"},
              h("span", {class: pillCls, text: String(wState || "stopped")}),
              h("div", {class: "stack-0"},
                h("strong", {class: "small-title", text: title}),
                h("span", {class: "small muted", text: desc}))),
            h("span", {class: "mono small muted", text: key}));
        }));
      } else {
        listEl.replaceChildren(
          h("div", {class: "callout soft small"}, "No dedicated local worker slots reported yet. Workers start on demand for Lip-Sync and Dubbing."));
      }
    }

    // Update heartbeat row for Workers
    const wVal = $("tile-workers-val");
    const wDot = $("hb-dot-workers");
    const workers = Object.entries(b.workers || {});
    const activeCount = workers.filter(([, s]) => ["running", "busy"].includes(s)).length;
    if (wVal) {
      wVal.textContent = b.mode === "workshop"
        ? "CPU"
        : (activeCount > 0 ? `${activeCount} active` : (st === "awake" ? "Basalt On" : (st === "asleep" ? "Asleep" : "Standby")));
      wVal.className = `hb-val mono ${activeCount > 0 || st === "awake" ? "ink" : (st === "asleep" ? "warn" : "")}`.trim();
    }
    if (wDot) {
      wDot.className = `hb-dot ${activeCount > 0 || st === "awake" ? "ok" : (st === "asleep" ? "warn" : "")}`.trim();
    }
  };

  const serveAction = (route, body = {}, busyText = "Updating h3-serve…") => guard(async () => {
    app.serveBusy = true;
    renderServe();
    toast(busyText);
    try {
      const data = await post(route, body);
      if (data.serve) app.serve = data.serve;
      toast(data.message || "Updated h3-serve.");
    } finally {
      app.serveBusy = false;
      renderServe();
      renderHeroAndTiles();
      reloadSection("backend");
      queueFit();
    }
  });

  const telaAction = (route, body = {}, busyText = "Updating Tela sidecar…") => guard(async () => {
    app.telaBusy = true;
    renderTela();
    toast(busyText);
    try {
      const data = await post(route, body);
      if (data.tela) app.tela = data.tela;
      toast(data.message || "Updated Tela sidecar.");
    } finally {
      app.telaBusy = false;
      renderTela();
      renderHeroAndTiles();
      reloadSection("backend");
      queueFit();
    }
  });

  const saveTelaMode = guard(async (mode) => {
    app.telaBusy = true;
    renderTela();
    try {
      const data = await post("/tela/mode", {mode});
      if (data.tela) app.tela = data.tela;
      toast(data.message || "Updated Tela routing mode.");
    } finally {
      app.telaBusy = false;
      renderTela();
      renderHeroAndTiles();
      reloadSection("backend");
      queueFit();
    }
  });

  const renderTela = () => {
    const t = app.tela;
    if (!t) return;
    const state = t.state || "standby";
    const variant = state === "running" || state === "idle"
      ? ""
      : (state === "disabled" || state === "bypassed" ? "warn" : "muted-pill");
    const label = t.state_label || "Standby";

    for (const id of ["tela-overview-pill", "tela-panel-pill"]) {
      const el = $(id);
      if (el) setPill(el, variant, label);
    }

    const endpoint = `port ${t.port || 8192}`;
    const metaEl = $("tela-overview-meta");
    if (metaEl) {
      const bits = [
        endpoint,
        `Mode: ${t.mode_label || t.mode || "Auto"}`,
        t.running
          ? (t.jobs_in_progress > 0 ? `${t.jobs_in_progress} active` : (t.vram_loaded ? "VRAM loaded" : "VRAM free"))
          : (t.binary_installed ? "binary ready" : (t.bundled_available ? "bundled sm_120" : (t.hardware_available ? "sm_120 ready" : "ComfyUI fallback"))),
      ];
      metaEl.textContent = bits.join(" · ");
    }

    const panelEp = $("tela-panel-endpoint");
    if (panelEp) {
      panelEp.textContent = [endpoint, t.version || ""].filter(Boolean).join(" · ");
    }

    const tileVal = $("tile-tela-val");
    const tileDot = $("hb-dot-tela");
    if (tileVal) {
      tileVal.textContent = state === "running"
        ? (t.vram_loaded ? "VRAM" : "Running")
        : (state === "idle" ? "Idle" : (state === "bypassed" ? "ComfyUI" : (state === "disabled" ? "Disabled" : (state === "unavailable" ? "Unavail" : "Standby"))));
      tileVal.className = `hb-val mono ${state === "running" || state === "idle" ? "tela" : (state === "disabled" || state === "bypassed" ? "warn" : "")}`.trim();
    }
    if (tileDot) {
      tileDot.className = `hb-dot ${state === "running" || state === "idle" ? "tela" : (state === "disabled" || state === "bypassed" ? "warn" : "")}`.trim();
    }

    const freeBtn = $("tela-free-btn");
    const stopBtn = $("tela-stop-btn");
    if (freeBtn) freeBtn.disabled = app.telaBusy || !t.can_free_vram;
    if (stopBtn) stopBtn.disabled = app.telaBusy || !t.can_control;

    const content = $("tela-content");
    if (content) content.hidden = false;

    const banner = $("tela-status-banner");
    if (banner) {
      const runtimeBits = [
        t.binary_installed ? "Binary installed" : (t.bundled_available ? "Bundled sm_120 archive ready (auto-extracts on first use)" : "Binary not installed"),
        t.hardware_reason || "",
      ].filter(Boolean).join(" · ");
      const calloutClass = state === "running" || state === "idle"
        ? "callout"
        : (state === "disabled" || state === "bypassed" ? "callout warn" : "callout soft");
      banner.replaceChildren(
        h("div", {class: calloutClass},
          h("div", {class: "row between"},
            h("div", {class: "row tight"},
              h("span", {class: variant ? `pill ${variant}` : "pill", text: label}),
              h("strong", {text: `Active mode: ${t.mode_label || t.mode || "Auto"}`})),
            h("span", {class: "mono small muted", text: t.base_url || `http://127.0.0.1:${t.port || 8192}`})),
          h("p", {class: "small muted", text: runtimeBits || t.routing_reason || ""})));
    }

    const modesEl = $("tela-modes");
    if (modesEl) {
      modesEl.replaceChildren(...(t.modes || []).map((opt) => {
        const checked = opt.id === t.mode;
        return h("button", {
          type: "button",
          class: "card-radio",
          role: "radio",
          disabled: app.telaBusy,
          "aria-checked": String(checked),
          onclick: () => {
            if (opt.id !== t.mode) saveTelaMode(opt.id);
          },
        },
        h("div", {class: "card-radio-head"},
          h("strong", {text: opt.label}),
          h("span", {class: checked ? "pill" : "pill muted-pill", text: opt.badge})),
        h("span", {class: "small muted", text: opt.description}));
      }));
    }

    const capsGrid = $("tela-caps-grid");
    const caps = t.capabilities || {};
    if (capsGrid && (caps.supported?.length || caps.comfyui_only?.length)) {
      capsGrid.replaceChildren(
        h("div", {class: "tela-caps-group"},
          h("span", {class: "eyebrow tela-ink", text: `Supported on Tela (${(caps.supported || []).length})`}),
          h("ul", {class: "tela-caps-list"}, ...(caps.supported || []).map((line) => h("li", {text: line})))),
        h("div", {class: "tela-caps-group"},
          h("span", {class: "eyebrow", text: `Automatically routed to ComfyUI (${(caps.comfyui_only || []).length})`}),
          h("ul", {class: "tela-caps-list"}, ...(caps.comfyui_only || []).map((line) => h("li", {text: line})))));
    }
  };

  const renderRuntimeOverview = () => {
    const b = app.backend || {};
    const l = app.llm || {};

    // ComfyUI card
    const comfyPill = $("comfy-overview-pill");
    const comfyMeta = $("comfy-overview-meta");
    const comfyLink = $("comfy-overview-link");
    if (comfyPill && comfyMeta) {
      if (b.mode === "studio") {
        setPill(comfyPill, "", "Connected");
        const v = b.vram;
        comfyMeta.textContent = [
          b.gpu || "GPU ready",
          v && v.free_gib !== null ? `${v.free_gib.toFixed(1)} / ${v.total_gib.toFixed(1)} GiB free` : "",
        ].filter(Boolean).join(" · ");
      } else if (b.mode === "local_studio") {
        setPill(comfyPill, "muted-pill", "Not attached");
        comfyMeta.textContent = b.gpu ? `${b.gpu} · Local Studio mode` : "ComfyUI not attached";
      } else if (b.mode === "workshop") {
        setPill(comfyPill, "warn", "Disabled");
        comfyMeta.textContent = "CPU Workshop · ComfyUI disabled";
      } else if (b.mode === "attention") {
        setPill(comfyPill, "fail", "Attention");
        comfyMeta.textContent = b.headline || "Backend unavailable";
      } else {
        setPill(comfyPill, "muted-pill", "Checking…");
        comfyMeta.textContent = "—";
      }
    }
    if (comfyLink) comfyLink.hidden = !b.can_open_comfyui;

    // Self-hosted services card
    const shPill = $("selfhost-overview-pill");
    const shMeta = $("selfhost-overview-meta");
    if (shPill && shMeta) {
      const bs = l.basalt_status || {};
      const st = bs.state || "stopped";
      if (st === "awake" || st === "remote") setPill(shPill, "", st === "remote" ? "Basalt Remote" : "Basalt Awake");
      else if (st === "asleep" || st === "starting") setPill(shPill, "warn", st === "asleep" ? "Basalt Asleep" : "Starting…");
      else if (st === "unreachable") setPill(shPill, "fail", "Basalt Unreachable");
      else setPill(shPill, "muted-pill", "Standby");
      const basaltBit = l.provider === "basalt"
        ? `Basalt :${l.basalt_port || 8095} (${st})`
        : `LLM: ${l.provider_label || "Gemini"}`;
      const labels = {lip_sync: "Lip-Sync", dub_tools: "Dubbing"};
      const workers = Object.entries(b.workers || {});
      const active = workers.filter(([, state]) => ["running", "busy"].includes(state));
      if (active.length) setPill(shPill, "", `${active.length} local worker${active.length === 1 ? "" : "s"}`);
      const details = workers.map(([key, state]) => `${labels[key] || key}: ${state}`);
      if (l.provider !== "basalt" && st !== "stopped") details.unshift(`Basalt: ${st}`);
      shMeta.textContent = [basaltBit, ...details].join(" · ");
    }
  };

  const renderServe = () => {
    const s = app.serve;
    if (!s) return;
    const state = s.state || "standby";
    const variant = state === "running" || state === "remote"
      ? ""
      : (state === "sleeping" || state === "disabled" ? "warn" : (state === "unreachable" ? "fail" : "muted-pill"));
    const label = s.state_label || "Standby";

    for (const id of ["serve-overview-pill", "serve-pool-pill", "serving-h3serve-pill"]) {
      const el = $(id);
      if (el) setPill(el, variant, label);
    }

    const loaded = Array.isArray(s.loaded_models) ? s.loaded_models : [];
    const endpoint = s.is_remote ? s.base_url : `port ${s.port || 8090}`;
    const metaEl = $("serve-overview-meta");
    if (metaEl) {
      const bits = [
        endpoint,
        loaded.length ? `${s.ready_count || 0} ready · ${s.sleeping_count || 0} sleeping` : `${s.runner_count ?? s.runners?.length ?? 0} runners`,
      ];
      if (s.free_vram_mib != null && s.total_vram_mib != null) {
        bits.push(`${(s.free_vram_mib / 1024).toFixed(1)} / ${(s.total_vram_mib / 1024).toFixed(1)} GiB free`);
      }
      metaEl.textContent = bits.join(" · ");
    }

    const poolEp = $("serve-pool-endpoint");
    if (poolEp) poolEp.textContent = endpoint;

    const tileVal = $("tile-serve-val");
    const tileDot = $("hb-dot-serve");
    if (tileVal) {
      tileVal.textContent = state === "running"
        ? (loaded.length ? `${s.ready_count || 0}r·${s.sleeping_count || 0}s` : "Running")
        : (state === "sleeping" ? "Sleeping" : (state === "remote" ? "Remote" : (state === "disabled" ? "Disabled" : "Standby")));
      tileVal.className = `hb-val mono ${state === "running" || state === "remote" ? "ink" : (state === "sleeping" || state === "disabled" ? "warn" : (state === "unreachable" ? "fail" : ""))}`.trim();
    }
    if (tileDot) {
      tileDot.className = `hb-dot ${state === "running" || state === "remote" ? "ok" : (state === "sleeping" || state === "disabled" ? "warn" : (state === "unreachable" ? "fail" : ""))}`.trim();
    }

    const canCtrl = Boolean(s.can_control) && !app.serveBusy;
    const hasReady = (s.ready_count || 0) > 0;
    const hasLoaded = loaded.length > 0;
    const sleepBtn = $("serve-sleep-btn");
    const unloadBtn = $("serve-unload-btn");
    const stopBtn = $("serve-stop-btn");
    if (sleepBtn) sleepBtn.disabled = !canCtrl || !hasReady;
    if (unloadBtn) unloadBtn.disabled = !canCtrl || !hasLoaded;
    if (stopBtn) stopBtn.disabled = !canCtrl || !s.actions?.includes("stop");

    // Loaded models list
    const listEl = $("serve-loaded-list");
    if (listEl) {
      if (loaded.length) {
        listEl.replaceChildren(...loaded.map((m) => {
          const isReady = m.state === "ready";
          const isSleeping = m.state === "sleeping";
          const fp = m.footprint_mib ? `${(Number(m.footprint_mib) / 1024).toFixed(1)} GiB est.` : "";
          const activeReq = m.active_requests > 0 ? `${m.active_requests} active` : "";
          return h("div", {class: "serve-model-row"},
            h("div", {class: "row tight"},
              h("span", {class: isReady ? "pill" : (isSleeping ? "pill warn" : "pill muted-pill"), text: isReady ? "Ready (VRAM)" : (isSleeping ? "Sleeping (RAM)" : m.state)}),
              h("strong", {class: "mono", text: m.id}),
              fp || activeReq ? h("span", {class: "small muted mono", text: [fp, activeReq].filter(Boolean).join(" · ")}) : null),
            h("div", {class: "row tight"},
              isReady
                ? h("button", {type: "button", class: "btn compact", disabled: !canCtrl, onclick: serveAction("/serve/sleep", {model: m.id}, `Sleeping ${m.id}…`)}, "Sleep")
                : h("button", {type: "button", class: "btn compact", disabled: app.serveBusy || !s.can_control, onclick: serveAction("/serve/wake", {model: m.id}, `Waking ${m.id}…`)}, "Wake"),
              h("button", {type: "button", class: "btn compact danger", disabled: !canCtrl, onclick: serveAction("/serve/unload", {model: m.id}, `Unloading ${m.id}…`)}, "Unload")));
        }));
      } else {
        const emptyText = state === "disabled"
          ? "Unified h3-serve is disabled in CPU Workshop mode."
          : (state === "unreachable"
            ? `Configured h3-serve endpoint (${s.base_url}) is currently unreachable.`
            : (["running", "remote"].includes(state) ? "Connected. No models are loaded."
              : "h3-serve starts automatically on the first request."));
        listEl.replaceChildren(h("div", {class: "callout soft small"}, emptyText));
      }
    }

    // Supported runners catalog grouped by domain
    const runners = Array.isArray(s.runners) ? s.runners : [];
    const summaryEl = $("serve-runners-summary");
    if (summaryEl) summaryEl.textContent = `Supported unified h3-serve runners (${runners.length})`;
    const gridEl = $("serve-runners-grid");
    if (gridEl && runners.length) {
      const grouped = new Map();
      for (const r of runners) {
        const grp = r.group || "Other";
        if (!grouped.has(grp)) grouped.set(grp, []);
        grouped.get(grp).push(r);
      }
      gridEl.replaceChildren(...[...grouped.entries()].map(([grp, items]) =>
        h("div", {class: "serve-runner-group"},
          h("span", {class: "eyebrow ink", text: `${grp} (${items.length})`}),
          h("ul", {class: "serve-runner-list"}, ...items.map((r) =>
            h("li", {class: "serve-runner-item"},
              h("strong", {text: r.label}),
              h("span", {class: "small muted", text: r.detail})))))));
    }
  };

  const refreshZonos3Fields = () => {
    const backend = $("zonos3-backend").value;
    const isLocalManaged = backend === "zonos3_serve";
    $("zonos3-native-wrap").hidden = !isLocalManaged;
    $("zonos3-precision").closest("label").hidden = !isLocalManaged;
    $("zonos3-url").required = !isLocalManaged;
  };

  const renderZonos3Settings = () => {
    const z = app.zonos3;
    $("zonos3-serving-form").hidden = !z;
    if (!z) return;
    for (const [id, choices, value] of [
      ["zonos3-backend", z.backends, z.backend],
      ["zonos3-precision", z.precisions, z.precision],
    ]) {
      $(id).replaceChildren(...choices.map(({key, label}) => h("option", {value: key, text: label})));
      $(id).value = value;
    }
    $("zonos3-model-id").value = z.model_id || "Zyphra/ZONOS3-Small";
    $("zonos3-url").value = z.url || "";
    $("zonos3-port").value = z.port || 8098;
    $("zonos3-max-streams").value = z.max_streams || 16;
    $("zonos3-devices").value = z.devices || "0";
    $("zonos3-api-key").value = "";
    $("zonos3-api-key").placeholder = z.api_key_set ? "API key saved (leave blank to keep)" : "Optional Bearer token";
    refreshZonos3Fields();
  };

  const renderUnload = () => {
    const unloadRun = app.runs.unload;
    const unloading = app.startingRuns.has("unload") || Boolean(unloadRun?.active);
    const disabled = !app.backend?.can_unload_vram || unloading;
    $("unload-btn").disabled = disabled;
    $("unload-btn").textContent = unloading ? "Unloading models…" : "Unload all models / free VRAM";
    const topBtn = $("topbar-unload-btn");
    if (topBtn) {
      topBtn.disabled = disabled;
      topBtn.textContent = unloading ? "Freeing…" : "Free VRAM";
    }

    const status = $("unload-status");
    const message = unloadRun?.active ? unloadRun.status : (unloadRun?.error || unloadRun?.message);
    status.hidden = !message;
    status.className = unloadRun?.error ? "callout fail small" : "callout soft small";
    if (status.textContent !== (message || "")) status.textContent = message || "";
  };

  const renderBackend = () => {
    const b = app.backend;
    $("backend-content").hidden = false;
    renderUnload();

    const banner = $("runtime-banner");
    if (b.mode === "studio") {
      const vram = b.vram;
      const nodes = [
        h("div", {class: "row between"},
          h("div", {class: "row tight"},
            h("span", {class: "pill", text: "Connected"}),
            h("strong", {text: b.gpu || "GPU ready"})),
          vram && vram.free_gib !== null
            ? h("span", {class: "mono small", text: `${vram.free_gib.toFixed(1)} / ${vram.total_gib.toFixed(1)} GiB VRAM free`})
            : null),
      ];
      if (vram && vram.free_gib !== null) {
        nodes.push(
          h("div", {class: "bar-track lg"}, h("div", {class: "bar-fill", style: `width: ${Math.min(100, Math.max(0, vram.used_pct || 0))}%`})),
          h("div", {class: "row between small muted"},
            h("span", {text: `${vram.used_gib.toFixed(1)} GiB allocated (${vram.used_pct}%)`}),
            h("span", {text: "ComfyUI + Torch allocator"})));
      }
      banner.replaceChildren(h("div", {class: "callout"}, ...nodes));
    } else if (b.mode === "workshop") {
      banner.replaceChildren(h("div", {class: "callout warn", role: "status"},
        h("strong", {text: "CPU Workshop · No GPU backend attached"}),
        h("p", {class: "small", text: "ComfyUI, h3-serve and GPU workers are disabled. All UI pages, Media library, Models manager (on Modal), prompt writers, project editing and GPT Image API remain available."})));
    } else {
      banner.replaceChildren(h("div", {class: "callout fail", role: "alert"},
        h("strong", {text: "Backend needs attention"}),
        h("p", {class: "mono small", text: b.message || "Backend unavailable."})));
    }

    // Capabilities grid
    const caps = b.capabilities || [];
    const capsEl = $("runtime-caps");
    if (capsEl) {
      capsEl.parentElement.hidden = !caps.length;
      capsEl.replaceChildren(...caps.map((cap) => {
        const val = String(cap.value || "");
        const lower = val.toLowerCase();
        const dotClass = (!val || val === "—" || lower.includes("unavailable") || lower === "disabled")
          ? "cap-dot off"
          : (lower.includes("cpu only") ? "cap-dot warn" : "cap-dot");
        return h("div", {class: "cap-item"},
          h("dt", {}, h("span", {text: cap.label}), h("span", {class: dotClass, "aria-hidden": "true"})),
          h("dd", {class: "mono", text: val}));
      }));
    }

    // Diagnostics & profiles
    const diagBody = $("diagnostics-body");
    const profiles = b.profiles || [];
    if (profiles.length) {
      diagBody.replaceChildren(...profiles.map((p) =>
        h("div", {class: "profile-row"},
          h("strong", {text: p.name}),
          h("span", {class: "mono muted small", text: p.detail}))));
    } else {
      diagBody.replaceChildren(h("p", {class: "small muted", text: b.raw || "No active model profiles reported."}));
    }

  };

  const notifyLlmChanged = () => {
    try {
      localStorage.setItem("h3:llm-updated-at", String(Date.now()));
    } catch { /* Ignore storage quota/origin errors. */ }
    try {
      window.parent?.dispatchEvent(new CustomEvent("h3-llm-changed", {detail: app.llm}));
    } catch { /* Ignore cross-origin parent. */ }
  };

  const saveLlm = guard(async (patch, successMessage = "Global LLM settings saved.") => {
    const data = await post("/llm", patch);
    app.llm = data.llm;
    app.llmError = data.error || null;
    if (data.llm?.openai_key) app.openaiKey = data.llm.openai_key;
    renderLlm();
    renderHeroAndTiles();
    queueFit();
    if (data.error) {
      toast(data.error, true);
    } else {
      notifyLlmChanged();
      toast(successMessage);
    }
  });

  const setPill = (el, variant, text) => {
    el.className = variant ? `pill ${variant}` : "pill";
    el.textContent = text;
  };

  const renderOpenAiKey = () => {
    const ok = app.openaiKey || app.llm?.openai_key;
    if (!ok) return;
    const pill = $("openai-key-pill");
    if (ok.session_set) setPill(pill, "", `Session key active · ${ok.masked}`);
    else if (ok.env_set) setPill(pill, "muted-pill", "Using server OPENAI_API_KEY");
    else setPill(pill, "warn", "Not configured");
    $("openai-key-clear").hidden = !ok.session_set;
  };

  const renderLlm = () => {
    const l = app.llm;
    if (!l) return;
    $("llm-content").hidden = false;
    const activePill = $("llm-active-pill");
    activePill.className = l.provider === "basalt" ? "pill" : "pill muted-pill";
    activePill.textContent = l.summary || l.provider_label || "Configured";

    $("llm-providers").replaceChildren(...(l.providers || []).map((opt) => {
      const checked = opt.id === l.provider;
      return h("button", {
        type: "button",
        class: "card-radio",
        role: "radio",
        "aria-checked": String(checked),
        onclick: () => {
          if (opt.id !== l.provider) saveLlm({provider: opt.id}, `Switched global LLM to ${opt.label}.`);
        },
      },
      h("div", {class: "card-radio-head"},
        h("strong", {text: opt.label}),
        h("span", {class: checked ? "pill" : "pill muted-pill", text: opt.badge})),
      h("span", {class: "small muted", text: opt.description}));
    }));

    $("llm-panel-gemini").hidden = l.provider !== "gemini";
    $("llm-panel-basalt").hidden = l.provider !== "basalt";
    $("llm-panel-openai").hidden = l.provider !== "openai";

    // Gemini panel
    const gemSel = $("llm-gemini-model");
    gemSel.replaceChildren(...(l.gemini_models || []).map((m) => h("option", {value: m, text: m})));
    gemSel.value = l.gemini_model || "";

    // Basalt panel
    const bSel = $("llm-basalt-model");
    bSel.replaceChildren(...(l.basalt_models || []).map((m) => h("option", {value: m.id, text: m.label})));
    bSel.value = l.basalt_model || "";
    $("llm-basalt-sleep-mode").value = l.basalt_sleep_mode || "auto";
    $("llm-basalt-idle-sleep").value = l.basalt_idle_sleep_seconds ?? 180;
    const ctxSel = $("llm-basalt-context");
    ctxSel.replaceChildren(...(l.context_presets || []).map((c) => h("option", {value: String(c.tokens), text: c.label})));
    ctxSel.value = String(l.basalt_max_context || 32768);
    const reasSel = $("llm-basalt-reasoning");
    reasSel.replaceChildren(...(l.reasoning_choices || []).map((r) => h("option", {value: r.id, text: r.label})));
    reasSel.value = l.basalt_reasoning || "off";
    $("llm-basalt-port").value = l.basalt_port || 8095;
    $("llm-basalt-url").value = l.basalt_url || "";
    $("llm-basalt-bin").value = l.basalt_bin || "";

    const bs = l.basalt_status || {};
    const statePill = $("llm-basalt-state-pill");
    const st = bs.state || "stopped";
    statePill.className = st === "awake" || st === "remote"
      ? "pill"
      : (st === "asleep" || st === "starting" ? "pill warn" : (st === "unreachable" ? "pill fail" : "pill muted-pill"));
    const stateLabels = {
      awake: "Awake (VRAM)",
      asleep: "Asleep (RAM · auto-wakes)",
      starting: "Starting…",
      remote: "Remote ready",
      unreachable: "Remote unreachable",
      stopped: "Stopped (starts on demand)",
    };
    statePill.textContent = stateLabels[st] || st;
    const metaBits = [
      bs.is_remote ? bs.base_url : `port ${l.basalt_port || 8095}`,
      bs.is_remote ? "" : (bs.binary_ready ? `Basalt ${bs.version || ""}` : "Basalt installs on first use"),
      bs.is_remote ? "" : (bs.model_present ? "pack local" : "pack downloads on first use"),
    ].filter(Boolean);
    $("llm-basalt-meta").textContent = metaBits.join(" · ");

    const basaltDisabled = app.basaltBusy || Boolean(bs.cpu_only && !bs.is_remote);
    $("llm-basalt-wake").disabled = basaltDisabled || st === "awake";
    $("llm-basalt-sleep").disabled = basaltDisabled || st === "stopped" || st === "asleep";
    $("llm-basalt-stop").disabled = basaltDisabled || st === "stopped" || Boolean(bs.is_remote);

    // OpenAI panel
    $("llm-openai-datalist").replaceChildren(...(l.openai_models || []).map((m) => h("option", {value: m})));
    $("llm-openai-model").value = l.openai_model || "";
    $("llm-openai-base-url").value = l.openai_base_url || "";
    renderOpenAiKey();

    $("llm-error").hidden = !app.llmError;
    $("llm-error").textContent = app.llmError || "";
    $("llm-summary-text").textContent = l.summary_plain || "";
  };

  const renderDrama3 = () => {
    const d = app.drama3;
    $("drama3-content").hidden = false;
    $("drama3-backends").replaceChildren(...(d.backends || []).map((opt) => {
      const checked = opt.id === d.backend;
      return h("button", {
        type: "button",
        class: "card-radio",
        role: "radio",
        "aria-checked": String(checked),
        onclick: () => saveDrama3(opt.id, d.model),
      },
      h("div", {class: "card-radio-head"},
        h("strong", {text: "Unified h3-serve"}),
        h("span", {class: checked ? "pill" : "pill muted-pill", text: opt.badge})),
      h("span", {class: "small muted", text: opt.description}));
    }));

    const modelSel = $("drama3-model");
    modelSel.replaceChildren(...(d.models || []).map((m) =>
      h("option", {value: m.id, text: m.label})));
    modelSel.value = d.model || "";

    $("drama3-experts-wrap").hidden = !d.show_comfy_experts;
    if (d.show_comfy_experts) {
      $("drama3-experts").replaceChildren(...(d.experts_choices || []).map((ex) => {
        const checked = ex.id === d.comfy_experts;
        return h("button", {
          type: "button",
          class: "card-radio",
          role: "radio",
          "aria-checked": String(checked),
          onclick: () => saveDrama3(d.backend, d.model, ex.id),
        },
        h("strong", {text: ex.id === "in VRAM" ? "In VRAM" : "In RAM"}),
        h("span", {class: "small muted", text: ex.label}));
      }));
    }

    $("drama3-error").hidden = !app.drama3Error;
    $("drama3-error").textContent = app.drama3Error || "";
    $("drama3-summary-text").textContent = d.summary_plain || "";

  };

  const renderDecision = () => {
    const d = app.decision;
    const box = $("decision-controls");
    if (!d || !box) return;
    box.hidden = false;
    $("decision-enabled").checked = Boolean(d.setting_enabled);
    $("decision-enabled").disabled = Boolean(d.env_disabled);
    $("decision-tier").value = d.tier === "paid" ? "paid" : "free";
    const pill = $("decision-status-pill");
    if (d.env_disabled) setPill(pill, "warn", "Disabled by H3_DECISION=0");
    else if (!d.enabled) setPill(pill, "muted-pill", "Off");
    else if (!d.key_ready) setPill(pill, "warn", "Waiting for Gemini key");
    else {
      const source = {session: "Session key", env: "GEMINI_API_KEY", free_env: "GEMINI_FREE_API_KEY"}[d.key_source];
      const tier = (d.effective_tier || d.tier) === "paid" ? "Paid" : "Free";
      setPill(pill, "", [source, tier + " limits", d.max_parallel && d.max_parallel + " parallel"].filter(Boolean).join(" · "));
    }
    const u = d.usage || {};
    const rpmUsed = Number(u.rpm_used ?? 0);
    const rpmLimit = Number(u.rpm_limit ?? (d.effective_tier === "paid" ? 4500 : 200));
    const tpmUsed = Number(u.tpm_used ?? 0);
    const tpmLimit = Number(u.tpm_limit ?? (d.effective_tier === "paid" ? 3000000 : 50000));
    const daily = 'Local today ' + Number(u.rpd_used ?? 0).toLocaleString() + ' / ' +
      Number(u.rpd_limit ?? 0).toLocaleString() + ' requests';
    const cost = d.paid_input || u.paid_input_tokens
      ? ' · ' + Number(u.paid_input_tokens ?? 0).toLocaleString() + ' paid input tokens · est. $' +
        Number(u.estimated_cost_usd ?? 0).toFixed(7)
      : '';
    $("decision-telemetry").textContent =
      daily + ' · Session calls ' + (u.requests ?? 0) + cost + ' · Errors ' + (u.errors ?? 0);
    const rpmVal = $("decision-rpm-val");
    if (rpmVal) rpmVal.textContent = `${rpmUsed.toLocaleString()} / ${rpmLimit.toLocaleString()}`;
    const rpmBar = $("decision-rpm-bar");
    if (rpmBar) rpmBar.style.width = `${rpmLimit > 0 ? Math.min(100, Math.round((rpmUsed / rpmLimit) * 100)) : 0}%`;
    const tpmVal = $("decision-tpm-val");
    if (tpmVal) tpmVal.textContent = `${tpmUsed.toLocaleString()} / ${tpmLimit.toLocaleString()}`;
    const tpmBar = $("decision-tpm-bar");
    if (tpmBar) tpmBar.style.width = `${tpmLimit > 0 ? Math.min(100, Math.round((tpmUsed / tpmLimit) * 100)) : 0}%`;
    const qcBadge = $("rail-qc-badge");
    if (qcBadge) qcBadge.hidden = !d.enabled;
    const subQcBadge = $("subtab-qc-badge");
    if (subQcBadge) subQcBadge.hidden = !d.enabled;
  };

  const renderGemini = () => {
    const gk = app.geminiKey;
    $("gemini-key-form").hidden = false;
    const gPill = $("gemini-key-pill");
    if (gk.session_set) {
      setPill(gPill, "", `Session key active · ${gk.masked}`);
    } else if (gk.env_set) {
      setPill(
        gPill,
        "muted-pill",
        gk.free_env_set
          ? "Using server GEMINI_API_KEY · GEMINI_FREE_API_KEY for light models"
          : "Using server GEMINI_API_KEY",
      );
    } else if (gk.free_env_set) {
      setPill(gPill, "muted-pill", "Using server GEMINI_FREE_API_KEY (light models only)");
    } else {
      setPill(gPill, "warn", "Not configured");
    }
    $("gemini-key-clear").hidden = !gk.session_set;
    renderDecision();
  };

  const renderHfToken = () => {
    const hf = app.hfToken;
    $("hf-token-form").hidden = false;
    const pill = $("hf-token-pill");
    if (hf.session_set) setPill(pill, "", `Session token active · ${hf.masked}`);
    else if (hf.env_set) setPill(pill, "muted-pill", "Using server HF_TOKEN");
    else if (hf.cli_set) setPill(pill, "muted-pill", "Using Hugging Face CLI login");
    else setPill(pill, "warn", "Not configured");
    $("hf-token-clear").hidden = !hf.session_set;
  };

  // Projects: helpers ------------------------------------------------------------
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const isVirtualHost = (item) => item?.kind === "virtual_host";
  const itemNoun = (items) => {
    if (!items || !items.length) return "project";
    const vhCount = items.filter(isVirtualHost).length;
    if (vhCount === items.length) return "virtual host";
    if (vhCount > 0) return "item";
    return "project";
  };
  const pluralItems = (items, prefix = "") => plural(items.length, `${prefix}${itemNoun(items)}`);
  const KIND_ABBR = {soundstage: "SS", storyboard: "SB", dubbing: "DB", remake: "RM", podcast: "PD", virtual_host: "VH"};
  const KIND_ORDER = Object.fromEntries(PROJECT_KINDS.map(([kind], index) => [kind, index]));
  const ICONS = {
    pencil: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    more: '<circle cx="5" cy="12" r="1.6" fill="currentColor"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/><circle cx="19" cy="12" r="1.6" fill="currentColor"/>',
    up: '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/>',
    eraser: '<path d="m7 21-4-4 10-10 8 8-6 6H7z"/><path d="M14 21h7"/>',
    trash: '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    close: '<path d="M6 6l12 12M18 6 6 18"/>',
  };
  const icon = (name, size = 16) => {
    const span = document.createElement("span");
    span.className = "icon";
    span.setAttribute("aria-hidden", "true");
    span.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
    return span;
  };
  const kindBadge = (kind, extra = "") => h("span", {
    class: `kind-badge kind-${kind} mono ${extra}`.trim(),
    "aria-hidden": "true",
    text: KIND_ABBR[kind] || String(kind || "?").slice(0, 2).toUpperCase(),
  });
  const projectVisual = (item, size = "") => {
    const url = item?.thumbnail_url;
    if (!url) return kindBadge(item?.kind, size);
    const isPortrait = item?.thumb_fit === "portrait" || item?.kind === "virtual_host";
    const wrap = h("span", {
      class: `project-thumb kind-${item?.kind || "other"} ${size} ${isPortrait ? "is-portrait" : ""}`.trim(),
      "aria-hidden": "true",
    });
    const img = h("img", {
      src: url,
      alt: "",
      loading: "lazy",
      decoding: "async",
    });
    img.addEventListener("error", () => {
      wrap.replaceWith(kindBadge(item?.kind, size));
    }, {once: true});
    wrap.append(img);
    return wrap;
  };
  const kindLabel = (item) => item.kind_label || KIND_LABELS[item.kind] || item.kind || "Project";
  const relativeTime = (seconds) => {
    const ts = Number(seconds) || 0;
    if (!ts) return "";
    const age = Date.now() / 1000 - ts;
    if (age < 60) return "Just now";
    if (age < 3600) return `${Math.floor(age / 60)} min ago`;
    if (age < 86400) return `${Math.floor(age / 3600)} h ago`;
    if (age < 172800) return "Yesterday";
    if (age < 604800) return `${Math.floor(age / 86400)} d ago`;
    if (age < 2592000) return `${Math.floor(age / 604800)} w ago`;
    return new Date(ts * 1000).toLocaleDateString();
  };
  // Returns a predicate telling whether an item matches a project in `projects` by id or name.
  const projectIndex = (projects) => {
    const ids = new Set();
    const names = new Set();
    for (const p of projects || []) {
      ids.add(projectKey(p));
      names.add(`${p.kind}:${String(p.name || "").toLowerCase()}`);
    }
    return (item) => ids.has(projectKey(item)) || names.has(`${item.kind}:${String(item.name || "").toLowerCase()}`);
  };
  const localProjects = () => app.projects?.projects || [];
  const isConnected = () => Boolean(app.remoteLoadedUrl);
  const canPush = () => Boolean(app.remoteLoadedUrl && (app.tailscalePeer || app.remoteCanPush));
  const transferBusy = () => Boolean(app.remoteLoading || app.startingRuns.has("import") || app.runs.import?.active);
  const peerById = (id) => (app.tailscalePeers || []).find((peer) => peer.id === id) || null;
  const peerLink = (peer) => {
    if (!peer) return "Tailscale";
    if (peer.direct) return "Tailscale direct";
    return peer.relay ? `Relayed via ${peer.relay.toUpperCase()}` : "Tailscale";
  };
  const remoteName = () => app.remoteServerApp || "remote server";
  const remoteSub = () => (app.tailscalePeer
    ? `${app.remoteApp || "Workshop"} · ${peerLink(peerById(app.tailscalePeer))}`
    : app.remoteLoadedUrl);
  const visibleRun = () => {
    const run = app.runs.import;
    return run && (run.active || app.dismissedTransferRunId !== run.id) ? run : null;
  };
  const resetRowState = () => {
    app.editingKey = null;
    app.confirmClearKey = null;
    app.confirmDeleteKey = null;
    app.menuKey = null;
  };

  const visibleLocalProjects = () => {
    const q = app.localQuery.trim().toLowerCase();
    const items = localProjects().filter((item) => {
      if (app.localKind !== "all" && item.kind !== app.localKind) return false;
      if (q && !String(item.name || "").toLowerCase().includes(q)
          && !String(item.summary || "").toLowerCase().includes(q)) return false;
      return true;
    });
    const newest = (a, b) => (Number(b.updated) || 0) - (Number(a.updated) || 0);
    if (app.localSort === "name") {
      return items.sort((a, b) => String(a.name || "").localeCompare(String(b.name || ""), undefined, {sensitivity: "base"}));
    }
    if (app.localSort === "kind") {
      return items.sort((a, b) => ((KIND_ORDER[a.kind] ?? 99) - (KIND_ORDER[b.kind] ?? 99)) || newest(a, b));
    }
    return items.sort(newest);
  };

  const selectedLocalProjects = () => localProjects()
    .filter((item) => app.localSelected.has(projectKey(item)));

  const selectedRemoteProjects = () => app.remoteProjects
    .filter((item) => app.remoteSelected.has(projectKey(item)));

  const syncSelectionWithProjects = () => {
    const valid = new Set(localProjects().map(projectKey));
    app.localSelected = new Set([...app.localSelected].filter((key) => valid.has(key)));
    if (!app.localSelected.size) app.confirmBatchClear = false;
  };

  // Projects: local list ---------------------------------------------------------
  const renderSelectionBar = (visible) => {
    const count = app.localSelected.size;
    $("local-select-hint").hidden = count > 0;
    $("local-selection-bar").hidden = count === 0;
    const selectAllBtn = $("local-select-all");
    selectAllBtn.textContent = `Select ${visible.length} shown`;
    selectAllBtn.disabled = !visible.length || app.localClearing;
    $("local-selection-count").textContent = String(count);
    $("local-clear-selection").disabled = app.localClearing;
    $("local-batch-clear-btn").disabled = !count || app.localClearing;
    $("local-batch-clear-label").textContent = app.localClearing ? "Clearing takes…" : "Clear history takes";
    const pushable = canPush();
    $("local-push-btn").hidden = !pushable;
    $("local-push-btn").disabled = !count || transferBusy();
    $("local-push-label").textContent = `Push ${count} to ${remoteName()}`;
    $("local-push-hint").hidden = pushable;
    $("local-push-hint").textContent = isConnected()
      ? "Connected server does not support push yet"
      : "Connect a server to push";

    const confirmBox = $("local-batch-confirm");
    confirmBox.hidden = !app.confirmBatchClear || count === 0;
    if (!confirmBox.hidden) {
      $("local-batch-confirm-text").textContent =
        `Clear history takes in ${pluralItems(selectedLocalProjects())}? Takes in use and published Media outputs are kept; alternate takes and version history are deleted.`;
      $("local-batch-confirm-cancel").disabled = app.localClearing;
      $("local-batch-confirm-go").disabled = app.localClearing;
    }

    const resultsEl = $("local-clear-results");
    if (!app.localClearResults.length) {
      resultsEl.hidden = true;
      resultsEl.replaceChildren();
    } else {
      resultsEl.hidden = false;
      resultsEl.replaceChildren(...app.localClearResults.map((row) => {
        const failed = row.ok === false || Boolean(row.error);
        return h("div", {class: failed ? "result-row is-fail" : "result-row"},
          kindBadge(row.kind, "sm"),
          h("strong", {class: "small", text: row.name || row.id || ""}),
          h("span", {class: failed ? "small fail-text grow" : "small muted grow", text: row.message || row.error || ""}));
      }));
    }
  };

  const menuItem = (iconName, label, onclick, extra = "") => h("button", {
    type: "button", role: "menuitem", class: `row-menu-item ${extra}`.trim(), onclick,
  }, icon(iconName), h("span", {text: label}));

  const renderProjectRow = (item, onRemote) => {
    const key = projectKey(item);
    const name = item.name || item.id || "";
    const selected = app.localSelected.has(key);
    const renaming = app.editingKey === key;
    const confirmingClear = app.confirmClearKey === key;
    const confirming = app.confirmDeleteKey === key;
    const menuOpen = app.menuKey === key;
    const busy = app.localClearing;
    const rerender = () => { renderLocalProjects(); queueFit(); };
    const rowClass = ["prow",
      selected ? "is-selected" : "",
      confirmingClear ? "is-warn" : "",
      confirming ? "is-danger" : "",
      menuOpen ? "is-menu" : ""].filter(Boolean).join(" ");

    const title = renaming
      ? h("div", {class: "rename-row"},
        h("input", {
          type: "text",
          class: "field grow local-rename-input",
          value: app.renameDraft,
          "aria-label": isVirtualHost(item) ? "New virtual host name" : "New project name",
          oninput: (event) => { app.renameDraft = event.target.value; },
          onkeydown: (event) => {
            if (event.key === "Enter") { event.preventDefault(); commitRename(item); }
            if (event.key === "Escape") { app.editingKey = null; rerender(); }
          },
        }),
        h("button", {type: "button", class: "btn compact primary", text: "Save", onclick: () => commitRename(item)}),
        h("button", {type: "button", class: "btn compact", text: "Cancel", onclick: () => { app.editingKey = null; rerender(); }}))
      : h("div", {class: "prow-title"},
        h("strong", {text: name}),
        h("span", {class: "prow-kind", text: kindLabel(item)}));

    const updated = Number(item.updated) || 0;
    const li = h("li", {class: rowClass},
      h("div", {class: "prow-line"},
        h("input", {
          type: "checkbox",
          class: "local-check-input",
          checked: selected,
          disabled: busy,
          "aria-label": `Select ${name}`,
          onchange: (event) => {
            if (event.target.checked) app.localSelected.add(key);
            else app.localSelected.delete(key);
            app.confirmBatchClear = false;
            rerender();
          },
        }),
        projectVisual(item),
        h("div", {class: "prow-main"},
          title,
          item.summary ? h("span", {class: "small muted", text: item.summary}) : null),
        h("div", {class: "prow-meta"},
          onRemote && onRemote(item)
            ? h("span", {class: "remote-chip", title: `A ${isVirtualHost(item) ? "virtual host" : "project"} with this id or name exists on ${remoteName()}`},
              icon("check", 12), `On ${remoteName()}`)
            : null,
          updated
            ? h("time", {
              class: "mono small muted prow-time",
              datetime: new Date(updated * 1000).toISOString(),
              title: new Date(updated * 1000).toLocaleString(),
              text: relativeTime(updated),
            })
            : null),
        h("div", {class: "prow-actions"},
          h("button", {
            type: "button",
            class: "icon-btn",
            disabled: busy,
            title: "Rename",
            "aria-label": `Rename ${name}`,
            onclick: () => {
              resetRowState();
              app.editingKey = key;
              app.renameDraft = item.name || "";
              rerender();
              $("local-projects-list").querySelector(".local-rename-input")?.focus();
            },
          }, icon("pencil")),
          h("button", {
            type: "button",
            class: "icon-btn row-more",
            disabled: busy,
            title: "More actions",
            "aria-label": `More actions for ${name}`,
            "aria-haspopup": "menu",
            "aria-expanded": String(menuOpen),
            onclick: () => {
              const opening = !menuOpen;
              resetRowState();
              app.menuKey = opening ? key : null;
              rerender();
              if (opening) $("local-projects-list").querySelector('.row-menu [role="menuitem"]')?.focus();
            },
          }, icon("more")))));

    if (menuOpen) {
      li.append(h("div", {
        class: "row-menu",
        role: "menu",
        "aria-label": `Actions for ${name}`,
        onkeydown: (event) => {
          if (event.key !== "Escape") return;
          app.menuKey = null;
          rerender();
          $("local-projects-list").querySelector(`button[aria-label="More actions for ${CSS.escape(name)}"]`)?.focus();
        },
      },
      canPush()
        ? menuItem("up", `Push to ${remoteName()}…`, () => {
          resetRowState();
          app.localSelected = new Set([key]);
          openReview("push");
        })
        : null,
      menuItem("eraser", "Clear history takes…", () => { resetRowState(); app.confirmClearKey = key; rerender(); }),
      h("div", {class: "row-menu-sep", role: "separator"}),
      menuItem("trash", isVirtualHost(item) ? "Remove virtual host…" : "Remove project…", () => { resetRowState(); app.confirmDeleteKey = key; rerender(); }, "danger")));
    }

    if (confirmingClear) {
      li.append(h("div", {class: "prow-confirm is-warn", role: "alert"},
        h("span", {class: "small"}, "Keep only the takes in use and published Media outputs for ", h("strong", {text: name}), "?"),
        h("div", {class: "row tight"},
          h("button", {type: "button", class: "btn compact", disabled: busy, text: "Cancel", onclick: () => { app.confirmClearKey = null; rerender(); }}),
          h("button", {type: "button", class: "btn compact solid-warn", disabled: busy, text: "Clear takes", onclick: () => commitClearTakes(item)}))));
    }

    if (confirming) {
      li.append(h("div", {class: "prow-confirm is-danger", role: "alert"},
        h("span", {class: "small"}, h("strong", {text: `Remove ${name} permanently?`}), " Clips, cast, takes and results on this server are deleted. This can't be undone."),
        h("div", {class: "row tight"},
          h("button", {type: "button", class: "btn compact", text: "Keep", onclick: () => { app.confirmDeleteKey = null; rerender(); }}),
          h("button", {type: "button", class: "btn compact solid-danger", text: "Remove permanently", onclick: () => commitDelete(item)}))));
    }
    return li;
  };

  const renderLocalProjects = () => {
    if (!app.projects) {
      renderTransferPanel();
      return;
    }
    syncSelectionWithProjects();
    $("projects-content").hidden = false;
    const counts = app.projects.counts || {};
    $("local-kind-filters").replaceChildren(...PROJECT_KINDS.map(([kind, label]) => h("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(app.localKind === kind),
      onclick: () => { app.localKind = kind; renderLocalProjects(); queueFit(); },
    }, label, " ", h("span", {class: "count mono", text: String(counts[kind] ?? 0)}))));
    $("local-sort").value = app.localSort;

    const visible = visibleLocalProjects();
    renderSelectionBar(visible);
    const onRemote = isConnected() ? projectIndex(app.remoteProjects) : null;

    const listEl = $("local-projects-list");
    const renameInput = document.activeElement;
    const restoreRenameFocus = renameInput && renameInput === listEl.querySelector(".local-rename-input");
    $("local-projects-empty").hidden = visible.length > 0;
    $("local-projects-empty").textContent = localProjects().length
      ? "No saved projects match this filter."
      : "No saved projects on this server yet.";
    $("local-shown-count").textContent = `Showing ${visible.length} of ${localProjects().length}`;
    listEl.replaceChildren(...visible.map((item) => renderProjectRow(item, onRemote)));
    if (restoreRenameFocus) {
      const replacement = listEl.querySelector(".local-rename-input");
      if (replacement) {
        replacement.focus({preventScroll: true});
        replacement.setSelectionRange(renameInput.selectionStart, renameInput.selectionEnd, renameInput.selectionDirection);
      }
    }
    renderTransferPanel();
  };

  // Projects: transfer rail ------------------------------------------------------
  const renderPeers = () => {
    const showTailscale = Boolean(app.tailscaleEnabled && app.transferMode === "tailscale");
    $("tailscale-projects").hidden = !showTailscale;
    if (!showTailscale) return;
    const peers = app.tailscalePeers || [];
    const busy = transferBusy();
    $("tailscale-refresh").disabled = Boolean(app.tailscaleDiscovering) || busy;
    $("tailscale-refresh").textContent = app.tailscaleDiscovering ? "Discovering…" : "Discover again";
    $("tailscale-peers").hidden = !peers.length;
    $("tailscale-peers").replaceChildren(...peers.map((peer) => {
      const connecting = app.remoteLoading && app.connectingPeer === peer.id;
      const relayed = !peer.direct && Boolean(peer.relay);
      return h("button", {
        type: "button",
        class: "peer-card",
        role: "radio",
        "aria-checked": String(app.tailscalePeer === peer.id),
        disabled: busy,
        onclick: guard(() => loadTransferProjects({peer_id: peer.id}, peer.id)),
      },
      h("span", {class: relayed ? "peer-dot relay" : "peer-dot", "aria-hidden": "true"}),
      h("span", {class: "peer-text"},
        h("strong", {class: "mono", text: peer.name || peer.id}),
        h("span", {
          class: "small muted",
          text: peer.direct ? "Direct connection" : (relayed ? `Relayed via ${peer.relay.toUpperCase()} · transfers may be slower` : "On your tailnet"),
        })),
      h("span", {class: "peer-cta", text: connecting ? "Connecting…" : "Connect"}));
    }));
    $("tailscale-status").textContent = app.tailscaleStatus || "";
    $("tailscale-status").hidden = !app.tailscaleStatus;
  };

  const renderTransferPanel = () => {
    const connected = isConnected();
    const busy = transferBusy();
    const mode = app.tailscaleEnabled ? app.transferMode : "url";
    $("transfer-mode-seg").hidden = !app.tailscaleEnabled;
    if (app.tailscaleEnabled) {
      $("transfer-mode-tailscale").setAttribute("aria-pressed", String(mode === "tailscale"));
      $("transfer-mode-url").setAttribute("aria-pressed", String(mode === "url"));
      $("transfer-mode-tailscale").disabled = busy;
      $("transfer-mode-url").disabled = busy;
    }
    $("transfer-connect").hidden = connected;
    $("transfer-connected").hidden = !connected;
    $("transfer-conn-label").textContent = app.remoteLoading ? "Connecting…" : (connected ? "Connected" : "Not connected");
    $("url-connect-section").hidden = mode !== "url";
    $("remote-load-btn").disabled = busy;
    $("remote-load-btn").textContent = app.remoteLoading && !app.connectingPeer ? "Connecting…" : "Connect";
    $("remote-error").hidden = !app.remoteError;
    $("remote-error").textContent = app.remoteError || "";
    $("transfer-connect-hint").textContent = mode === "tailscale"
      ? "Connect to a Workshop on your tailnet to import or push projects."
      : "Import and push work with any Studio or Workshop URL. Add Modal-Key / Modal-Secret if required.";
    renderPeers();
    if (!connected) return;

    $("conn-name").textContent = remoteName();
    $("conn-sub").textContent = [remoteSub(), pluralItems(app.remoteProjects)].filter(Boolean).join(" · ");
    $("remote-disconnect").disabled = busy;

    const pushable = canPush();
    const pushing = pushable && app.transferDirection === "push";
    $("transfer-direction").hidden = !pushable;
    $("transfer-push-unsupported").hidden = pushable;
    $("transfer-pull").setAttribute("aria-pressed", String(!pushing));
    $("transfer-push").setAttribute("aria-pressed", String(pushing));
    $("transfer-pull").disabled = busy;
    $("transfer-push").disabled = busy;
    $("transfer-pull-sub").textContent = `${remoteName()} → this server`;
    $("transfer-push-sub").textContent = `This server → ${remoteName()}`;
    $("transfer-pull-summary").hidden = pushing;
    $("transfer-push-summary").hidden = !pushing;

    if (!pushing) {
      const here = projectIndex(localProjects());
      const existing = app.remoteProjects.filter(here).length;
      $("pull-new-count").textContent = String(app.remoteProjects.length - existing);
      $("pull-exist-count").textContent = String(existing);
      $("open-import").disabled = !app.remoteProjects.length;
      $("open-import-label").textContent = app.remoteProjects.length
        ? "Choose projects to import"
        : `No transferable projects on ${remoteName()}`;
      return;
    }
    const selected = selectedLocalProjects();
    $("push-selection").hidden = !selected.length;
    $("push-empty").hidden = selected.length > 0;
    $("push-selection-list").replaceChildren(...selected.map((item) => h("li", {class: "push-chip"},
      item.thumbnail_url ? projectVisual(item, "xs") : kindBadge(item.kind, "sm"),
      h("span", {class: "push-chip-name", text: item.name || item.id}),
      h("button", {
        type: "button",
        class: "icon-btn sm",
        "aria-label": `Remove ${item.name || item.id} from selection`,
        onclick: () => { app.localSelected.delete(projectKey(item)); renderLocalProjects(); queueFit(); },
      }, icon("close", 14)))));
    $("open-push").disabled = !selected.length;
    $("open-push-label").textContent = selected.length
      ? `Review push of ${pluralItems(selected)}`
      : "Review push";
  };

  // Projects: pick & review ------------------------------------------------------
  const EXIST_OUTCOME = {
    rename: "Kept side by side as a renamed copy",
    skip: "Skipped — the destination stays as it is",
    overwrite: "Replaced — unchanged files are reused, only changes move",
  };

  const renderReview = () => {
    const pushing = app.transferDirection === "push";
    const name = remoteName();
    const list = pushing ? localProjects() : app.remoteProjects;
    const selected = pushing ? app.localSelected : app.remoteSelected;
    const existsAtDest = projectIndex(pushing ? app.remoteProjects : localProjects());
    const destLabel = pushing ? name : "this server";

    $("review-heading").textContent = pushing ? `Push to ${name}` : `Import from ${name}`;
    const here = {name: "This server", sub: pluralItems(localProjects())};
    const there = {name, sub: remoteSub()};
    const [from, to] = pushing ? [here, there] : [there, here];
    $("route-from-name").textContent = from.name;
    $("route-from-sub").textContent = from.sub;
    $("route-to-name").textContent = to.name;
    $("route-to-sub").textContent = to.sub;
    $("route-swap").hidden = !canPush();
    $("route-swap").disabled = transferBusy();
    $("review-pick-title").textContent = pushing ? "Projects on this server" : `Projects on ${name}`;
    $("review-pick-sub").textContent = `Grouped by type. Badges compare each project with ${destLabel}.`;

    const kindCounts = {all: list.length};
    for (const [kind] of PROJECT_KINDS) {
      if (kind !== "all") kindCounts[kind] = 0;
    }
    for (const p of list) {
      const k = String(p.kind || "");
      if (k in kindCounts) kindCounts[k] += 1;
    }
    $("review-kind-filters").replaceChildren(...PROJECT_KINDS.map(([kind, label]) => h("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(app.reviewKind === kind),
      onclick: () => { app.reviewKind = kind; renderReview(); queueFit(); },
    }, label, " ", h("span", {class: "count mono", text: String(kindCounts[kind] ?? 0)}))));

    const kindFiltered = app.reviewKind === "all"
      ? list
      : list.filter((p) => p.kind === app.reviewKind);
    const newTotal = kindFiltered.filter((p) => !existsAtDest(p)).length;
    seg($("review-show"), [
      [`All ${kindFiltered.length}`, "all"],
      [`New ${newTotal}`, "new"],
      [`Already there ${kindFiltered.length - newTotal}`, "exists"],
    ], app.reviewShow, (value) => { app.reviewShow = value; renderReview(); queueFit(); });

    const q = app.reviewQuery.trim().toLowerCase();
    const shown = kindFiltered.filter((p) => {
      const exists = existsAtDest(p);
      if (app.reviewShow === "new" && exists) return false;
      if (app.reviewShow === "exists" && !exists) return false;
      return !q || String(p.name || "").toLowerCase().includes(q) || String(p.summary || "").toLowerCase().includes(q);
    });
    app.reviewShown = shown;
    $("remote-select-all").textContent = `Select ${shown.length} shown`;
    $("remote-select-all").disabled = !shown.length;
    $("remote-clear").disabled = !selected.size;

    const groups = groupRemoteProjects(shown);
    const empty = $("remote-projects-empty");
    empty.hidden = groups.length > 0;
    empty.textContent = !list.length
      ? (pushing ? "No local projects to push." : "No transferable projects found on this server.")
      : "Nothing matches this filter.";

    const rerender = () => { renderReview(); queueFit(); };
    $("remote-projects-list").replaceChildren(...groups.map((group) => {
      const keys = group.items.map(projectKey);
      const picked = keys.filter((k) => selected.has(k)).length;
      const allOn = picked === keys.length;
      return h("section", {class: "remote-group", "data-kind": group.kind, "aria-label": group.label},
        h("div", {class: "remote-group-head"},
          h("div", {class: "row tight"},
            kindBadge(group.kind, "sm"),
            h("h4", {class: "group-title", text: group.label}),
            h("span", {
              class: "small muted mono",
              text: picked
                ? `${picked}/${keys.length} selected`
                : plural(keys.length, group.kind === "virtual_host" ? "virtual host" : "project"),
            })),
          h("button", {
            type: "button",
            class: "btn compact ghost remote-group-toggle",
            text: allOn ? "Clear" : "Select all",
            onclick: () => {
              for (const k of keys) {
                if (allOn) selected.delete(k);
                else selected.add(k);
              }
              rerender();
            },
          })),
        h("div", {class: "project-list"}, ...(() => {
          const groupHasThumb = group.items.some((it) => Boolean(it.thumbnail_url));
          return group.items.map((p) => {
            const key = projectKey(p);
            const checked = selected.has(key);
            const exists = existsAtDest(p);
            const [badgeText, badgeClass] = !exists
              ? ["New", "pill"]
              : app.conflict === "skip"
                ? ["Exists · will skip", "pill muted-pill"]
                : app.conflict === "overwrite"
                  ? ["Exists · incremental sync", "pill warn"]
                  : ["Exists · kept as a copy", "pill warn"];
            const meta = [p.summary, p.updated ? `updated ${relativeTime(p.updated)}` : ""].filter(Boolean).join(" · ");
            return h("label", {class: checked ? "project-check selected" : "project-check"},
              h("input", {
                type: "checkbox",
                checked,
                "aria-label": `Select ${p.name || p.id}`,
                onchange: (event) => {
                  if (event.target.checked) selected.add(key);
                  else selected.delete(key);
                  rerender();
                },
              }),
              groupHasThumb ? projectVisual(p, "md") : null,
              h("span", {class: "stack-4 grow"},
                h("strong", {class: "project-check-title", text: p.name || p.id}),
                meta ? h("span", {class: "small muted", text: meta}) : null),
              h("span", {class: `${badgeClass} status-badge`}, h("span", {class: "dot", "aria-hidden": "true"}), badgeText));
          });
        })()));
    }));

    const picked = list.filter((p) => selected.has(projectKey(p)));
    const existing = picked.filter(existsAtDest).length;
    $("review-selected-count").textContent = `${picked.length} selected`;
    $("review-new-count").textContent = String(picked.length - existing);
    $("review-new-label").textContent = `New at ${destLabel}`;
    $("review-exist-count").textContent = String(existing);
    $("review-exist-label").textContent = `Already at ${destLabel}`;
    $("review-exist-outcome").textContent = existing ? EXIST_OUTCOME[app.conflict] : "No conflicts in this selection";
    $("review-exist-row").classList.toggle("has-conflict", existing > 0);

    $("conflict-legend").textContent = `If a project already exists at ${destLabel}`;
    $("remote-conflict").replaceChildren(...CONFLICT_MODES.map(([mode, label, desc]) => h("button", {
      type: "button",
      class: "card-radio",
      role: "radio",
      "aria-checked": String(app.conflict === mode),
      onclick: () => { app.conflict = mode; rerender(); },
    }, h("strong", {class: "small-title", text: label}), h("span", {class: "small muted", text: desc}))));

    const storyboards = picked.filter((p) => p.kind === "storyboard").length;
    $("remote-storyboard-takes-wrap").hidden = !storyboards;
    if (storyboards) {
      $("storyboard-takes-legend").textContent = `Storyboard takes · ${plural(storyboards, "storyboard")} selected`;
      seg($("remote-storyboard-takes"), STORYBOARD_TAKES_MODES.map(([mode, label]) => [label, mode]),
        app.storyboardTakes, (mode) => { app.storyboardTakes = mode; rerender(); });
      $("storyboard-takes-note").textContent = STORYBOARD_TAKES_NOTES[app.storyboardTakes] || "";
    }

    $("transfer-destination").textContent = pushing
      ? `Destination: ${name}. Files it already has are reused when supported.`
      : "Destination: this server. Unchanged local clips, stems, cast and takes are reused.";
    const running = Boolean(app.runs.import?.active);
    const busy = transferBusy();
    $("remote-import-btn").hidden = pushing;
    $("remote-push-btn").hidden = !pushing;
    const button = pushing ? $("remote-push-btn") : $("remote-import-btn");
    button.disabled = busy || !picked.length;
    const emptyPickNoun = list.length && list.every(isVirtualHost) ? "virtual host" : "project";
    button.textContent = running
      ? "Another transfer is running"
      : (picked.length ? `${pushing ? "Push" : "Import"} ${pluralItems(picked)}` : `Select at least one ${emptyPickNoun}`);
  };

  // Projects: views --------------------------------------------------------------
  const renderProjectsView = () => {
    let view = app.projectsView;
    if (view === "review" && !isConnected()) view = "manage";
    if (view === "run" && !visibleRun() && !app.startingRuns.has("import")) view = "manage";
    app.projectsView = view;
    $("projects-manage").hidden = view !== "manage";
    $("projects-review").hidden = view !== "review";
    $("projects-run").hidden = view !== "run";
    renderLocalProjects();
    if (view === "review") renderReview();
  };
  const renderRemoteImport = () => renderProjectsView();

  const focusHeading = (id) => {
    const heading = $(id);
    try { heading.focus({preventScroll: true}); } catch { /* Ignore focus errors. */ }
    try { (window.frameElement ? window.parent : window).scrollTo({top: 0}); } catch { window.scrollTo(0, 0); }
  };

  const showProjectsView = (view) => {
    app.projectsView = view;
    resetRowState();
    renderProjectsView();
    queueFit();
    if (view === "run") focusHeading("run-heading");
  };

  const openReview = (direction = app.transferDirection) => {
    if (!isConnected()) return;
    app.transferDirection = direction === "push" && canPush() ? "push" : "pull";
    app.reviewKind = "all";
    app.reviewShow = "all";
    app.reviewQuery = "";
    $("review-search").value = "";
    showProjectsView("review");
    focusHeading("review-heading");
  };

  // Projects: transfer run -------------------------------------------------------
  const renderTransferControls = () => {
    if (app.projects) renderSelectionBar(visibleLocalProjects());
    renderTransferPanel();
    if (app.projectsView === "review" && isConnected()) renderReview();
  };

  const TRANSFER_TERMINAL_STATES = new Set(["done", "up_to_date", "skipped", "cancelled", "failed"]);

  const abortTransfer = guard(async (payload) => {
    const before = {...app.runs};
    const data = await post("/projects/import/cancel", payload);
    if (data?.runs) takeRuns(data.runs, before);
  });

  const transferPhaseClass = (state) => {
    if (state === "failed") return "pill fail transfer-phase";
    if (state === "active") return "pill solid-pill transfer-phase";
    if (state === "done" || state === "up_to_date") return "pill transfer-phase";
    return "pill muted-pill transfer-phase";
  };

  const transferItemClass = (state) => {
    const slug = String(state || "queued").replace(/_/g, "-");
    return `transfer-item is-${slug}`;
  };

  const ensureTransferCardDom = (prog, runId, items) => {
    if (prog.dataset.runId === runId && Number(prog.dataset.itemCount || -1) === items.length) {
      return;
    }
    prog.dataset.runId = runId;
    prog.dataset.itemCount = String(items.length);
    const abortAllBtn = h("button", {
      type: "button",
      class: "btn compact danger transfer-abort-all",
      "data-role": "abort-all",
      text: "Abort all",
      hidden: true,
      onclick: () => {
        app.confirmAbortAll = true;
        renderTransferRun(app.runs.import);
        queueFit();
      },
    });
    const dismissBtn = h("button", {
      type: "button",
      class: "btn compact transfer-dismiss",
      "data-role": "dismiss",
      text: "Dismiss",
      hidden: true,
      onclick: () => {
        app.dismissedTransferRunId = runId;
        app.projectsView = "manage";
        renderTransferRun(app.runs.import);
        renderProjectsView();
        queueFit();
      },
    });
    const confirmAbort = h("div", {class: "callout fail row between small", "data-role": "abort-confirm", role: "alert", hidden: true},
      h("span", {"data-role": "abort-confirm-text"}),
      h("div", {class: "row tight"},
        h("button", {
          type: "button", class: "btn compact", text: "Keep going",
          onclick: () => { app.confirmAbortAll = false; renderTransferRun(app.runs.import); queueFit(); },
        }),
        h("button", {
          type: "button", class: "btn compact solid-danger", "data-role": "abort-confirm-go", text: "Abort",
          onclick: () => { app.confirmAbortAll = false; abortTransfer({all: true}); },
        })));
    const listEl = h("ol", {class: "transfer-items", "data-role": "items", "aria-label": "Projects in this transfer"}, ...items.map((item, idx) =>
      h("li", {class: transferItemClass(item.state), "data-index": String(idx)},
        h("div", {class: "transfer-item-head"},
          h("div", {class: "transfer-item-left"},
            h("span", {class: "transfer-dot", "aria-hidden": "true"}),
            kindBadge(item.kind, "sm"),
            h("strong", {class: "transfer-item-name", "data-role": "name", text: item.name || item.id || ""})),
          h("div", {class: "row tight"},
            h("span", {class: transferPhaseClass(item.state), "data-role": "phase", text: item.phase || "Queued"}),
            h("button", {
              type: "button",
              class: "btn compact danger transfer-abort-item",
              "data-role": "abort-item",
              text: "Abort",
              "aria-label": `Abort ${item.name || item.id || (isVirtualHost(item) ? "virtual host" : "project")}`,
              hidden: true,
              onclick: () => abortTransfer({index: idx}),
            }))),
        h("div", {class: "transfer-item-bar", "data-role": "bar-wrap", hidden: true},
          h("div", {class: "bar-track sm"}, h("div", {class: "bar-fill", "data-role": "item-fill"})),
          h("div", {class: "transfer-item-meta"},
            h("span", {class: "mono", "data-role": "bar-detail"}),
            h("span", {class: "mono", "data-role": "item-pct"}))),
        h("div", {class: "transfer-item-detail", "data-role": "detail", hidden: true}))));

    prog.replaceChildren(
      h("div", {class: "transfer-head"},
        h("div", {class: "stack-4"},
          h("strong", {class: "transfer-title", "data-role": "title"}),
          h("span", {class: "transfer-sub", "data-role": "sub", hidden: true})),
        h("div", {class: "row tight"},
          h("span", {class: "mono transfer-pct ink", "data-role": "pct"}),
          abortAllBtn,
          dismissBtn)),
      h("div", {class: "transfer-overall", "data-role": "overall"},
        h("div", {class: "bar-track lg"}, h("div", {class: "bar-fill", "data-role": "overall-fill"}))),
      confirmAbort,
      listEl);
  };

  const renderTransferCard = (previous) => {
    const importRun = app.runs.import;
    const prog = $("remote-progress");
    const resBox = $("remote-results");

    if (!importRun || (!importRun.active && app.dismissedTransferRunId === importRun.id)) {
      prog.hidden = true;
      resBox.hidden = true;
      return;
    }

    const items = Array.isArray(importRun.items) ? importRun.items : null;
    if (!items || !items.length) {
      delete prog.dataset.runId;
      delete prog.dataset.itemCount;
      const percent = Number.isFinite(importRun.progress) ? ` · ${Math.round(importRun.progress * 100)}%` : "";
      const progText = importRun.active ? `${importRun.status}${percent}` : importRun.error;
      prog.hidden = !progText;
      prog.className = importRun.error ? "callout fail small" : "callout soft small";
      if (prog.textContent !== (progText || "")) prog.textContent = progText || "";

      const results = importRun.active ? null : importRun.results;
      resBox.hidden = !results || !results.length;
      if (!resBox.hidden && (previous?.id !== importRun.id || previous?.active)) {
        resBox.replaceChildren(
          h("strong", {text: importRun.message || `Transfer finished (${results.length} processed)`}),
          ...results.map((r) => h("span", {text: `· ${r.message}`})));
      }
      return;
    }

    resBox.hidden = true;
    prog.hidden = false;
    ensureTransferCardDom(prog, String(importRun.id || "transfer"), items);

    const active = Boolean(importRun.active);
    const total = items.length;
    const doneCount = items.filter((it) => TRANSFER_TERMINAL_STATES.has(it.state)).length;
    const activeCount = items.filter((it) => it.state === "active").length;
    const queuedCount = items.filter((it) => it.state === "queued").length;
    const failedCount = items.filter((it) => it.state === "failed").length;
    const allFailed = total > 0 && failedCount === total;

    if (active) {
      prog.className = "transfer-card";
    } else if (importRun.error || allFailed) {
      prog.className = "transfer-card is-fail";
    } else if (failedCount > 0) {
      prog.className = "transfer-card is-warn";
    } else {
      prog.className = "transfer-card is-done";
    }

    const verb = importRun.direction === "push" ? "Pushing" : "Importing";
    const titleText = active
      ? `${verb} ${pluralItems(items)}`
      : (importRun.error || importRun.message || `Transfer finished (${total} processed)`);
    const titleEl = prog.querySelector('[data-role="title"]');
    if (titleEl.textContent !== titleText) titleEl.textContent = titleText;

    const overallPct = Number.isFinite(importRun.progress)
      ? Math.round(Math.min(1, Math.max(0, importRun.progress)) * 100)
      : (active ? 0 : 100);
    const pctEl = prog.querySelector('[data-role="pct"]');
    pctEl.hidden = !active;
    if (active && pctEl.textContent !== `${overallPct}%`) pctEl.textContent = `${overallPct}%`;

    const abortAllBtn = prog.querySelector('[data-role="abort-all"]');
    const abortingAll = String(importRun.status || "").startsWith("Aborting");
    abortAllBtn.hidden = !active;
    if (active) {
      abortAllBtn.disabled = abortingAll;
      abortAllBtn.textContent = abortingAll ? "Aborting…" : (total > 1 ? "Abort all" : "Abort");
    }
    const unfinished = total - doneCount;
    const confirmBox = prog.querySelector('[data-role="abort-confirm"]');
    if (!active || abortingAll) app.confirmAbortAll = false;
    confirmBox.hidden = !app.confirmAbortAll;
    if (app.confirmAbortAll) {
      const unfinishedItems = items.filter((it) => !TRANSFER_TERMINAL_STATES.has(it.state));
      const finishedItems = items.filter((it) => TRANSFER_TERMINAL_STATES.has(it.state));
      prog.querySelector('[data-role="abort-confirm-text"]').textContent =
        `Abort ${pluralItems(unfinishedItems, "unfinished ")}?` + (finishedItems.length ? ` ${pluralItems(finishedItems, "finished ")} stay as they are.` : "");
      prog.querySelector('[data-role="abort-confirm-go"]').textContent = `Abort ${unfinished}`;
    }
    prog.querySelector('[data-role="dismiss"]').hidden = active;

    const overallWrap = prog.querySelector('[data-role="overall"]');
    overallWrap.hidden = !active;
    prog.querySelector('[data-role="overall-fill"]').style.width = `${active ? overallPct : 100}%`;

    const subEl = prog.querySelector('[data-role="sub"]');
    let subText = "";
    if (active) {
      const statusStr = String(importRun.status || "");
      if (/^(Indexing|Saving|Connecting)\b/.test(statusStr)) {
        subText = statusStr;
      } else if (total > 1) {
        subText = [
          activeCount ? `${activeCount} active` : "",
          queuedCount ? `${queuedCount} queued` : "",
          doneCount ? `${doneCount} done` : "",
        ].filter(Boolean).join(" · ");
      }
    } else if (total > 1) {
      const ok = items.filter((it) => it.state === "done" || it.state === "up_to_date").length;
      subText = [`${ok} of ${total} transferred`, failedCount ? `${failedCount} failed` : ""].filter(Boolean).join(" · ");
    }
    subEl.hidden = !subText;
    if (subEl.textContent !== subText) subEl.textContent = subText;

    const rows = prog.querySelectorAll(".transfer-item");
    items.forEach((item, idx) => {
      const row = rows[idx];
      if (!row) return;
      const state = item.state || "queued";
      const nextRowClass = transferItemClass(state);
      if (row.className !== nextRowClass) row.className = nextRowClass;

      const nameEl = row.querySelector('[data-role="name"]');
      const nextName = item.name || item.id || "";
      if (nameEl.textContent !== nextName) nameEl.textContent = nextName;

      const phaseEl = row.querySelector('[data-role="phase"]');
      const nextPhaseClass = transferPhaseClass(state);
      if (phaseEl.className !== nextPhaseClass) phaseEl.className = nextPhaseClass;
      const nextPhase = item.phase || "Queued";
      if (phaseEl.textContent !== nextPhase) phaseEl.textContent = nextPhase;

      const abortItemBtn = row.querySelector('[data-role="abort-item"]');
      const canAbortItem = active && total > 1 && !TRANSFER_TERMINAL_STATES.has(state);
      abortItemBtn.hidden = !canAbortItem;
      if (canAbortItem) {
        const abortingItem = nextPhase.startsWith("Aborting");
        abortItemBtn.disabled = abortingItem;
        abortItemBtn.textContent = abortingItem ? "Aborting…" : "Abort";
      }

      const barWrap = row.querySelector('[data-role="bar-wrap"]');
      const detailEl = row.querySelector('[data-role="detail"]');
      const itemDetail = String(item.detail || "");

      if (state === "active") {
        barWrap.hidden = false;
        detailEl.hidden = true;
        const itemPct = Math.round(Math.min(1, Math.max(0, Number(item.progress) || 0)) * 100);
        row.querySelector('[data-role="item-fill"]').style.width = `${itemPct}%`;
        const barDetailEl = row.querySelector('[data-role="bar-detail"]');
        if (barDetailEl.textContent !== itemDetail) barDetailEl.textContent = itemDetail;
        const itemPctEl = row.querySelector('[data-role="item-pct"]');
        const pctLabel = `${itemPct}%`;
        if (itemPctEl.textContent !== pctLabel) itemPctEl.textContent = pctLabel;
      } else {
        barWrap.hidden = true;
        const showDetail = TRANSFER_TERMINAL_STATES.has(state) && Boolean(itemDetail);
        detailEl.hidden = !showDetail;
        if (showDetail && detailEl.textContent !== itemDetail) detailEl.textContent = itemDetail;
      }
    });
  };

  const runStats = (run) => {
    const items = Array.isArray(run?.items) ? run.items : [];
    const count = (states) => items.filter((it) => states.includes(it.state)).length;
    return {items, total: items.length, ok: count(["done", "up_to_date"]), failed: count(["failed"])};
  };

  // Rail summary card, run-view heading, retry and settings.
  const renderRunChrome = () => {
    const run = visibleRun();
    const card = $("transfer-last");
    card.hidden = !run;
    if (!run) return;
    const stats = runStats(run);
    const pushing = run.direction === "push";
    const last = app.lastTransfer && app.lastTransfer.runId === run.id ? app.lastTransfer : null;
    const where = last?.remote || "";
    const pct = Number.isFinite(run.progress) ? Math.round(Math.min(1, Math.max(0, run.progress)) * 100) : 0;
    const failedAll = Boolean(run.error) || (stats.total > 0 && stats.failed === stats.total);
    const state = run.active ? "is-active" : (failedAll ? "is-fail" : (stats.failed ? "is-warn" : "is-done"));
    card.className = `panel transfer-last ${state}`;

    const noun = pushing ? "Push" : "Import";
    let title;
    if (run.active) title = `${pushing ? "Pushing" : "Importing"} ${stats.items.length ? pluralItems(stats.items) : plural(1, "project")}`;
    else if (run.error) title = `${noun} failed`;
    else if (stats.total) title = `${noun} finished · ${stats.ok} of ${stats.total} transferred`;
    else title = run.message || `${noun} finished`;
    $("transfer-last-title").textContent = title;
    const route = where ? (pushing ? `to ${where}` : `from ${where}`) : "";
    $("transfer-last-sub").textContent = run.active
      ? [`${pct}%`, route].filter(Boolean).join(" · ")
      : ([stats.failed ? `${stats.failed} failed` : "", route].filter(Boolean).join(" · ") || run.error || run.message || "");
    $("transfer-last-bar").hidden = !run.active;
    $("transfer-last-fill").style.width = `${pct}%`;

    $("run-heading").textContent = run.active
      ? (where ? `${pushing ? "Pushing to" : "Importing from"} ${where}` : `${pushing ? "Pushing" : "Importing"} ${itemNoun(stats.items)}s`)
      : `${noun} finished`;

    const retryable = !run.active && stats.failed > 0 && Boolean(last?.payload);
    $("run-retry").hidden = !retryable;
    $("run-retry").disabled = transferBusy();
    $("run-retry").textContent = `Retry ${stats.failed} failed`;
    $("run-new").hidden = run.active || !isConnected();

    const rows = [
      ["Direction", pushing ? "Push" : "Import"],
      where ? [pushing ? "To" : "From", where] : null,
      last?.conflict ? ["Existing projects", last.conflict] : null,
      last?.takes ? ["Storyboard takes", last.takes] : null,
      last?.startedAt ? ["Started", last.startedAt.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})] : null,
    ].filter(Boolean);
    $("run-settings").replaceChildren(...rows.map(([label, value]) => h("div", {},
      h("dt", {text: label}),
      h("dd", {text: value}))));
  };

  const renderTransferRun = (previous) => {
    renderTransferCard(previous);
    renderRunChrome();
    renderTransferControls();
    if (app.projectsView === "run" && ($("projects-run").hidden || (!visibleRun() && !app.startingRuns.has("import")))) {
      renderProjectsView();
    }
  };

  const formatBytes = (numBytes) => {
    const value = Number(numBytes) || 0;
    if (value <= 0) return "0 B";
    if (value >= 1024 ** 3) return `${(value / (1024 ** 3)).toFixed(2)} GiB`;
    if (value >= 1024 ** 2) return `${(value / (1024 ** 2)).toFixed(1)} MiB`;
    if (value >= 1024) return `${(value / 1024).toFixed(1)} KiB`;
    return `${Math.round(value)} B`;
  };

  const isManagedModels = () => Boolean(app.models?.managed);
  const modelsBusy = () => app.modelsRemoving || app.startingRuns.has("models") || Boolean(app.runs.models?.active);

  const selectModelKey = (key) => {
    const items = app.models?.items || [];
    const target = items.find((it) => it.key === key);
    if (!target) return;
    if (isManagedModels()) {
      const cid = target.canonical_id || target.key;
      for (const other of items) {
        if ((other.canonical_id || other.key) === cid && other.key !== key) {
          app.selectedModels.delete(other.key);
        }
      }
    }
    app.selectedModels.add(key);
  };

  const syncSelectedModels = () => {
    const items = app.models?.items || [];
    if (isManagedModels()) {
      const allKeys = new Set(items.map((it) => it.key));
      app.selectedModels = new Set([...app.selectedModels].filter((k) => allKeys.has(k)));
      if (app.confirmModelAction?.type === "managed-review") {
        const stillValid = (app.confirmModelAction.keys || []).every((k) => allKeys.has(k));
        if (!stillValid) app.confirmModelAction = null;
      }
      return;
    }
    const presentKeys = new Set(items.filter((it) => it.present).map((it) => it.key));
    app.selectedModels = new Set([...app.selectedModels].filter((k) => presentKeys.has(k)));
    if (app.confirmModelAction?.type === "selected" && !app.selectedModels.size) {
      app.confirmModelAction = null;
    }
    if (app.confirmModelAction?.type === "single" && !presentKeys.has(app.confirmModelAction.key)) {
      app.confirmModelAction = null;
    }
    if (app.confirmModelAction?.type === "clear" && !presentKeys.size) {
      app.confirmModelAction = null;
    }
  };

  const getVisibleModels = () => {
    const m = app.models;
    if (!m) return [];
    const managed = isManagedModels();
    const terms = app.modelQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return (m.items || []).filter((item) => {
      const rt = item.runtime || "comfyui";
      if (app.modelRuntimeFilter === "tela") {
        if (!item.tela_supported) return false;
      } else if (app.modelRuntimeFilter !== "all" && rt !== app.modelRuntimeFilter) {
        return false;
      }
      if (managed) {
        if (app.presenceFilter !== "all" && item.state !== app.presenceFilter) return false;
        if (app.modelsSelectedOnly && !app.selectedModels.has(item.key)) return false;
      } else {
        if (app.presenceFilter === "local" && !item.present) return false;
        if (app.presenceFilter === "ondemand" && item.present) return false;
      }
      if (app.familyFilter !== "all" && item.family !== app.familyFilter) return false;
      if (terms.length) {
        const haystack = [
          item.key,
          item.path,
          item.family,
          item.runtime_label || rt,
          item.tela_supported ? "tela" : "",
          item.repo || "",
          ...(item.uses || []),
        ].join(" ").toLowerCase();
        if (!terms.every((t) => haystack.includes(t))) return false;
      }
      return true;
    });
  };

  const selectedModelStats = () => {
    const seenIds = new Set();
    let totalBytes = 0;
    let localCount = 0;
    let unmeasured = false;
    for (const item of app.models?.items || []) {
      if (!app.selectedModels.has(item.key)) continue;
      if (!item.present) continue;
      localCount += 1;
      const dedupeKey = isManagedModels() ? (item.canonical_id || item.key) : item.path;
      if (seenIds.has(dedupeKey)) continue;
      seenIds.add(dedupeKey);
      if (item.size_bytes == null) unmeasured = true;
      else totalBytes += Number(item.size_bytes) || 0;
    }
    return {totalBytes, localCount, unmeasured};
  };

  const renderModelsRun = () => {
    const run = app.runs.models;
    const active = app.startingRuns.has("models") || Boolean(run?.active);
    const box = $("models-op-status");
    const hasMessage = Boolean(active || run?.error || run?.message || app.modelsOpMessage);
    box.hidden = !hasMessage;
    if (!hasMessage) return;

    const isError = Boolean(run?.error || (run?.failed && run.failed.length) || app.modelsOpError);
    box.className = isError ? "callout fail stack-4 small" : "callout soft stack-4 small";
    const pct = Number.isFinite(run?.progress) ? Math.round(Math.min(1, Math.max(0, run.progress)) * 100) : 0;
    $("models-op-title").textContent = active
      ? (run?.status || "Working on models…")
      : (run?.error ? "Model operation failed" : (app.modelsOpMessage ? "Model operation" : "Model operation finished"));
    $("models-op-pct").hidden = !active;
    if (active) $("models-op-pct").textContent = `${pct}%`;
    $("models-op-bar").hidden = !active;
    if (active) $("models-op-fill").style.width = `${pct}%`;

    const detailText = active ? "" : (run?.error || run?.message || app.modelsOpMessage || "");
    const detailEl = $("models-op-detail");
    detailEl.hidden = !detailText;
    if (detailText) detailEl.textContent = detailText;
  };

  const renderModels = () => {
    const m = app.models;
    if (!m) return;
    const managed = isManagedModels();
    const busy = modelsBusy();
    syncSelectedModels();
    renderModelsRun();
    $("models-content").hidden = false;

    // Header & Workshop controls
    $("models-heading").textContent = managed ? "Model catalog" : "Model readiness";
    $("models-subtitle").textContent = managed
      ? "Download, verify, or remove checkpoints on the shared volume."
      : "Check which registered model files are already local, or remove downloaded models to free space. Removed files download again when used (cached 30s).";
    $("models-workshop-note").hidden = !managed;

    const totalSizeTag = m.total_bytes > 0 ? ` · ${formatBytes(m.total_bytes)}` : "";
    if (managed) {
      const parts = [
        `${m.present_count ?? 0} installed`,
        `${m.missing_count ?? 0} missing`,
        `${m.incomplete_count ?? 0} incomplete`,
      ];
      if (m.unavailable_count > 0) parts.push(`${m.unavailable_count} unavailable`);
      if (m.total_bytes > 0) parts.push(formatBytes(m.total_bytes) + (m.has_unmeasured ? " + unmeasured" : ""));
      $("models-summary-pill").textContent = parts.join(" · ");
    } else {
      $("models-summary-pill").textContent = `${m.present_count ?? 0} present locally${totalSizeTag} · ${m.missing_count ?? 0} downloads when used`;
    }

    const kpiStrip = $("models-kpi-strip");
    if (kpiStrip) {
      kpiStrip.hidden = false;
      $("models-stat-local").textContent = `${m.present_count ?? 0} / ${m.total_count ?? 0}`;
      $("models-stat-size").textContent = m.total_bytes > 0
        ? formatBytes(m.total_bytes) + (m.has_unmeasured ? "+" : "")
        : "0 B";
      $("models-stat-missing-label").textContent = managed ? "Missing / Incomplete" : "On-Demand";
      $("models-stat-missing").textContent = managed
        ? `${m.missing_count ?? 0} / ${m.incomplete_count ?? 0}`
        : `${m.missing_count ?? 0}`;
    }
    const subModelsCount = $("models-subtab-count");
    if (subModelsCount) subModelsCount.textContent = `${m.present_count ?? 0}/${m.total_count ?? 0}`;

    const measureBtn = $("models-measure");
    measureBtn.hidden = !managed;
    measureBtn.disabled = busy || !(m.items?.length > 0);
    const clearAllBtn = $("models-clear-all");
    clearAllBtn.hidden = managed;
    clearAllBtn.disabled = busy || !(m.present_count > 0);
    clearAllBtn.textContent = app.modelsRemoving && app.confirmModelAction?.type === "clear"
      ? "Clearing models…"
      : "Clear downloaded models";
    $("models-refresh").textContent = managed ? "Refresh inventory" : "Refresh local model presence";
    $("models-refresh").disabled = busy;

    // Presets bar (managed mode)
    const presetsBar = $("models-presets-bar");
    presetsBar.hidden = !managed;
    if (managed) {
      const presetSel = $("models-preset");
      const currentPreset = presetSel.value;
      const presetNames = Object.keys(m.presets || {});
      presetSel.replaceChildren(
        h("option", {value: "", text: "Choose a preset…"}),
        ...presetNames.map((name) => h("option", {value: name, text: name})),
      );
      presetSel.value = presetNames.includes(currentPreset) ? currentPreset : "";
      presetSel.disabled = busy;
      $("models-add-preset").disabled = busy || !presetSel.value;
      $("models-retry-failed").hidden = !app.modelsFailed.length;
      $("models-retry-failed").disabled = busy;
      $("models-selected-only").checked = app.modelsSelectedOnly;
      $("models-selected-only").disabled = busy;
      $("models-reset-filters").disabled = busy;
    }

    // Runtime tier filters
    const rtCounts = m.runtime_counts || (() => {
      const counts = {all: (m.items || []).length, h3_serve: 0, tela: 0, comfyui: 0, selfhost: 0};
      for (const it of m.items || []) {
        const rt = it.runtime || "comfyui";
        counts[rt] = (counts[rt] || 0) + 1;
        if (it.tela_supported) counts.tela += 1;
      }
      return counts;
    })();
    const rtWrap = $("models-runtime-filters");
    if (rtWrap) {
      rtWrap.replaceChildren(...MODEL_RUNTIME_FILTERS.map(([id, label]) =>
        h("button", {
          type: "button",
          "aria-pressed": String(app.modelRuntimeFilter === id),
          disabled: busy,
          onclick: () => {
            app.modelRuntimeFilter = id;
            app.familyFilter = "all";
            renderModels();
            queueFit();
          },
        }, label, h("span", {class: "count mono", text: String(rtCounts[id] ?? 0)}))));
    }

    // Status / presence filters
    const filterChoices = managed
      ? [
        ...MANAGED_STATUS_FILTERS,
        ...(m.unavailable_count > 0 ? [["Unavailable", "Unavailable"]] : []),
      ]
      : PRESENCE_FILTERS;
    if (!filterChoices.some(([id]) => id === app.presenceFilter)) app.presenceFilter = "all";
    $("models-presence-filters").replaceChildren(...filterChoices.map(([id, label]) =>
      h("button", {
        type: "button",
        "aria-pressed": String(app.presenceFilter === id),
        disabled: busy,
        onclick: () => { app.presenceFilter = id; renderModels(); queueFit(); },
      }, label)));

    const scopedFamilies = app.modelRuntimeFilter === "all"
      ? (m.families || [])
      : (m.families || []).filter((f) => (m.items || []).some((it) => (
        it.family === f
        && (app.modelRuntimeFilter === "tela" ? Boolean(it.tela_supported) : (it.runtime || "comfyui") === app.modelRuntimeFilter)
      )));
    if (app.familyFilter !== "all" && !scopedFamilies.includes(app.familyFilter)) app.familyFilter = "all";
    const familySel = $("models-family");
    familySel.replaceChildren(
      h("option", {value: "all", text: "All families"}),
      ...scopedFamilies.map((f) => h("option", {value: f, text: f})));
    familySel.value = app.familyFilter;
    familySel.disabled = busy;
    $("models-search").placeholder = managed
      ? "Search name, file, repository or preset…"
      : "Search component or filename…";

    const visibleModels = getVisibleModels();
    const visibleLocal = visibleModels.filter((it) => it.present);

    // Selection bar & hint
    const selectedCount = app.selectedModels.size;
    const stats = selectedModelStats();
    $("models-select-hint").hidden = managed ? false : (selectedCount > 0 || !(m.present_count > 0));
    $("models-select-hint-text").textContent = managed
      ? "Select models to download, update, or remove."
      : "Select downloaded models to remove them and free disk space.";
    const selectLocalBtn = $("models-select-local");
    selectLocalBtn.hidden = managed;
    selectLocalBtn.textContent = `Select ${visibleLocal.length} shown local`;
    selectLocalBtn.disabled = busy || !visibleLocal.length;

    const bulkSpecs = [
      ["models-select-installed", "Installed", "installed"],
      ["models-select-missing", "Missing", "missing"],
      ["models-select-incomplete", "Unverified / incomplete", "incomplete"],
    ];
    for (const [btnId, stateName, word] of bulkSpecs) {
      const btn = $(btnId);
      btn.hidden = !managed;
      if (managed) {
        const selectedCids = new Set(
          (m.items || []).filter((i) => app.selectedModels.has(i.key)).map((i) => i.canonical_id || i.key)
        );
        const count = new Set(
          visibleModels.filter((i) => i.state === stateName && !selectedCids.has(i.canonical_id || i.key))
            .map((i) => i.canonical_id || i.key)
        ).size;
        btn.disabled = busy || !count;
        btn.textContent = `Select ${count} ${word}`;
      }
    }

    $("models-selection-bar").hidden = selectedCount === 0;
    $("models-selection-count").textContent = String(selectedCount);
    if (managed) {
      const outside = selectedCount - visibleModels.filter((i) => app.selectedModels.has(i.key)).length;
      const missingSel = selectedCount - stats.localCount;
      const parts = [
        "selected",
        `${missingSel} missing`,
        `${formatBytes(stats.totalBytes)}${stats.unmeasured ? " + unmeasured" : ""} local`,
      ];
      if (outside > 0) parts.push(`${outside} outside filters`);
      $("models-selection-label").textContent = parts.join(" · ");
    } else {
      $("models-selection-label").textContent = stats.totalBytes > 0 ? `selected (${formatBytes(stats.totalBytes)})` : "selected";
    }
    $("models-clear-selection").disabled = busy;

    const downloadSelBtn = $("models-download-selected");
    downloadSelBtn.hidden = !managed;
    downloadSelBtn.disabled = busy || !selectedCount;
    downloadSelBtn.textContent = (app.startingRuns.has("models") || app.runs.models?.active)
      ? "Downloading…"
      : "Download / update selected";

    const removeSelBtn = $("models-remove-selected");
    removeSelBtn.disabled = busy || (managed ? !stats.localCount : !selectedCount);
    removeSelBtn.textContent = managed
      ? "Review removal"
      : (app.modelsRemoving && app.confirmModelAction?.type === "selected"
        ? "Removing…"
        : `Remove ${selectedCount} selected`);

    // Inline confirmation bar
    const confirmBox = $("models-confirm");
    const action = app.confirmModelAction;
    confirmBox.hidden = !action;
    const detailPre = $("models-confirm-detail");
    detailPre.hidden = true;
    if (action) {
      let text = "";
      let goLabel = "Remove";
      if (action.type === "managed-review") {
        text = "Review the files below before confirming removal from the shared volume.";
        goLabel = "Confirm removal";
        detailPre.hidden = false;
        detailPre.textContent = action.review || "";
      } else if (action.type === "single") {
        const sizeNote = action.size > 0 ? ` (${formatBytes(action.size)})` : "";
        text = `Remove downloaded model "${action.key}"${sizeNote}? It will download again automatically when needed.`;
      } else if (action.type === "selected") {
        const sizeNote = stats.totalBytes > 0 ? ` (${formatBytes(stats.totalBytes)})` : "";
        text = `Remove ${plural(selectedCount, "selected model")}${sizeNote}? Removed models download again automatically when needed.`;
      } else if (action.type === "clear") {
        const sizeNote = m.total_bytes > 0 ? ` (${formatBytes(m.total_bytes)})` : "";
        text = `Clear all ${plural(m.present_count ?? 0, "downloaded model")}${sizeNote} and partial download caches? Models download again automatically when needed.`;
        goLabel = "Clear all models";
      }
      $("models-confirm-text").textContent = text;
      $("models-confirm-cancel").disabled = busy;
      const goBtn = $("models-confirm-go");
      goBtn.disabled = busy;
      goBtn.textContent = app.modelsRemoving ? "Removing…" : goLabel;
    }

    $("models-shown-count").textContent = `Showing ${visibleModels.length} of ${m.total_count ?? 0}`;
    $("models-empty").hidden = visibleModels.length > 0;
    $("models-tbody").replaceChildren(...visibleModels.map((item) => {
      const selectable = managed || item.present;
      const checked = selectable && app.selectedModels.has(item.key);
      let badgeClass = item.present ? "pill" : "pill warn";
      let badgeText = item.present ? "Present locally" : "Downloads when used";
      if (managed) {
        badgeText = item.state || (item.present ? "Installed" : "Missing");
        if (item.state === "Installed") badgeClass = "pill";
        else if (item.state === "Unverified / incomplete") badgeClass = "pill warn";
        else if (item.state === "Unavailable") badgeClass = "pill fail";
        else badgeClass = "pill muted-pill";
      }
      const sizeText = item.present
        ? (item.size_bytes == null ? "Unmeasured" : (item.size_bytes > 0 ? formatBytes(item.size_bytes) : "—"))
        : "—";
      const pathCell = h("td", {class: "mono path"},
        item.path,
        item.repo ? h("span", {class: "models-repo-sub", text: item.repo}) : null);

      return h("tr", {class: checked ? "is-selected" : ""},
        h("td", {class: "models-check-col"},
          selectable
            ? h("input", {
              type: "checkbox",
              checked,
              disabled: busy,
              "aria-label": managed ? item.key : `Select ${item.key}`,
              onchange: (event) => {
                if (event.target.checked) selectModelKey(item.key);
                else app.selectedModels.delete(item.key);
                if (app.confirmModelAction?.type === "selected" && !app.selectedModels.size) {
                  app.confirmModelAction = null;
                }
                if (app.confirmModelAction?.type === "managed-review") {
                  app.confirmModelAction = null;
                }
                renderModels();
                queueFit();
              },
            })
            : null),
        h("td", {class: "mono", text: item.key}),
        h("td", {},
          h("span", {class: "runtime-badges-cell"},
            h("span", {
              class: `runtime-badge runtime-${item.runtime || "comfyui"}`,
              text: RUNTIME_SHORT_LABELS[item.runtime || "comfyui"] || item.runtime_label || "ComfyUI",
            }),
            item.tela_supported
              ? h("span", {class: "runtime-badge runtime-tela", text: "⚡ Tela"})
              : null)),
        h("td", {class: "muted", text: item.family}),
        pathCell,
        h("td", {class: "mono small muted models-size-col", text: sizeText}),
        h("td", {},
          h("span", {class: badgeClass},
            h("span", {class: "dot", "aria-hidden": "true"}),
            badgeText)),
        h("td", {class: "models-action-col"},
          item.present
            ? h("button", {
              type: "button",
              class: "btn compact danger",
              disabled: busy,
              "aria-label": `Remove ${item.key}`,
              onclick: () => {
                if (managed) {
                  reviewManagedRemoval([item.key]);
                } else {
                  app.confirmModelAction = {type: "single", key: item.key, path: item.path, size: item.size_bytes || 0};
                  renderModels();
                  queueFit();
                }
              },
            }, "Remove")
            : h("span", {class: "small muted", text: "—"})));
    }));
  };

  const reviewManagedRemoval = guard(async (keys) => {
    if (!keys?.length || modelsBusy()) return;
    app.modelsRemoving = true;
    renderModels();
    try {
      const data = await post("/models/review", {keys});
      app.confirmModelAction = {
        type: "managed-review",
        keys,
        token: data.token,
        review: data.review,
      };
    } finally {
      app.modelsRemoving = false;
      renderModels();
      queueFit();
    }
  });

  const downloadSelectedModels = guard(async () => {
    const keys = [...app.selectedModels];
    if (!keys.length || modelsBusy()) return;
    app.confirmModelAction = null;
    app.modelsOpMessage = "";
    app.modelsOpError = false;
    await startRun("models", "/models/download", {keys});
  });

  const commitModelRemoval = guard(async () => {
    const action = app.confirmModelAction;
    if (!action || modelsBusy()) return;
    app.modelsRemoving = true;
    renderModels();
    try {
      let data;
      if (action.type === "managed-review") {
        data = await post("/models/remove", {keys: action.keys, token: action.token});
      } else if (action.type === "single") {
        data = await post("/models/remove", {key: action.key});
      } else if (action.type === "selected") {
        const keys = [...app.selectedModels];
        if (!keys.length) return;
        data = await post("/models/remove", {keys});
      } else if (action.type === "clear") {
        data = await post("/models/clear", {clear_caches: true});
      } else {
        return;
      }
      if (data.models) app.models = data.models;
      app.confirmModelAction = null;
      if (action.type === "selected" || action.type === "clear") app.selectedModels.clear();
      if (action.type === "managed-review") {
        for (const k of action.keys || []) app.selectedModels.delete(k);
        app.modelsFailed = data.outcome?.failed || [];
        app.modelsOpMessage = data.outcome?.message || "";
        app.modelsOpError = Boolean(app.modelsFailed.length);
      }
      syncSelectedModels();
      renderHeroAndTiles();
      renderModels();
      queueFit();
      const failed = Number(data.outcome?.failed_count) || 0;
      toast(data.outcome?.message || "Models updated.", failed > 0);
    } finally {
      app.modelsRemoving = false;
      renderModels();
      queueFit();
    }
  });

  // Jobs tab rendering, actions & 2s polling -----------------------------------
  const jobStateTone = (state) => {
    if (state === "completed") return "pill";
    if (state === "failed" || state === "submission_unknown") return "pill fail";
    if (state === "cancelled") return "pill muted-pill";
    if (state === "queued") return "pill warn";
    return "pill";
  };

  const renderJobs = () => {
    const data = app.jobs;
    if (!data) return;
    $("jobs-content").hidden = false;
    const counts = data.counts || {};
    if ($("jobs-count-all")) $("jobs-count-all").textContent = String(counts.total || 0);
    $("jobs-count-queued").textContent = String(counts.queued || 0);
    $("jobs-count-active").textContent = String(counts.active || 0);
    $("jobs-count-completed").textContent = String(counts.completed || 0);
    $("jobs-count-attention").textContent = String(counts.needs_attention || 0);
    if ($("jobs-count-cancelled")) $("jobs-count-cancelled").textContent = String(counts.cancelled || 0);
    $("jobs-filter").value = app.jobsFilter;
    const pillsWrap = $("jobs-filter-pills");
    if (pillsWrap) {
      for (const btn of pillsWrap.querySelectorAll("button[data-filter]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.filter === app.jobsFilter));
      }
    }

    const allJobs = data.jobs || [];
    if (app.selectedJobId && !allJobs.some((j) => j.id === app.selectedJobId)) {
      app.selectedJobId = null;
      app.selectedFailedVariants.clear();
      app.selectedFinishingVariant = null;
    }

    const match = JOB_STATUS_FILTERS[app.jobsFilter] || JOB_STATUS_FILTERS.all;
    const visible = allJobs.filter(match);
    $("jobs-table-wrap").hidden = !visible.length;
    $("jobs-empty").hidden = Boolean(visible.length);
    if (!visible.length) {
      $("jobs-empty-title").textContent = allJobs.length ? "No matching jobs" : "No jobs yet";
      $("jobs-empty-sub").textContent = allJobs.length
        ? "Choose another status to see more requests."
        : "Start a request in Create. Its progress and outputs will appear here.";
    }

    $("jobs-tbody").replaceChildren(...visible.map((job) => {
      const selected = job.id === app.selectedJobId;
      return h("tr", {class: selected ? "is-selected" : ""},
        h("td", {},
          h("button", {
            type: "button",
            class: "jobs-row-btn",
            "aria-current": String(selected),
            "aria-label": `Inspect job ${job.short_id}`,
            onclick: () => {
              app.selectedJobId = job.id;
              app.selectedFailedVariants = new Set((job.failed_variants || []).map((v) => v.index));
              app.selectedFinishingVariant = job.recoverable_sources?.[0]?.index ?? null;
              app.jobsActionStatus = "";
              renderJobs();
              queueFit();
            },
          },
          h("code", {class: "mono", text: job.short_id}),
          h("span", {class: "small muted", text: job.family}))),
        h("td", {},
          h("span", {class: jobStateTone(job.state)},
            h("span", {class: "dot", "aria-hidden": "true"}),
            String(job.state || "").replace(/_/g, " "))),
        h("td", {class: "small", text: job.stage || "—"}),
        h("td", {class: "mono small muted", text: `${job.elapsed_s ?? 0}s`}),
        h("td", {class: "mono small muted", text: String(job.output_count ?? 0)}));
    }));

    // Inspector
    const selected = allJobs.find((j) => j.id === app.selectedJobId) || null;
    $("jobs-detail-empty").hidden = Boolean(selected);
    $("jobs-detail-content").hidden = !selected;
    if (selected) {
      const pill = $("jobs-detail-state");
      pill.className = jobStateTone(selected.state);
      pill.textContent = String(selected.state || "").replace(/_/g, " ");
      $("jobs-detail-id").textContent = selected.short_id;
      $("jobs-detail-family").textContent = selected.family;
      $("jobs-detail-stage").textContent = selected.error || selected.stage || "—";

      const outputs = selected.outputs || [];
      $("jobs-outputs-wrap").hidden = !outputs.length;
      $("jobs-outputs-list").replaceChildren(...outputs.map((out) =>
        h("li", {}, h("a", {href: out.url, download: out.name, text: out.name}))));

      $("jobs-cancel-btn").disabled = app.jobsBusy || !selected.can_cancel;

      // Failed variants checkboxes
      const failed = selected.failed_variants || [];
      const validFailed = new Set(failed.map((f) => f.index));
      app.selectedFailedVariants = new Set([...app.selectedFailedVariants].filter((i) => validFailed.has(i)));
      if (!app.selectedFailedVariants.size && failed.length && !app._failedTouchedForJob?.[selected.id]) {
        for (const f of failed) app.selectedFailedVariants.add(f.index);
      }
      const failedWrap = $("jobs-failed-variants");
      if (failed.length) {
        failedWrap.replaceChildren(...failed.map((f) =>
          h("label", {class: "row tight small", style: "cursor:pointer;"},
            h("input", {
              type: "checkbox",
              checked: app.selectedFailedVariants.has(f.index),
              disabled: app.jobsBusy || !selected.can_retry,
              onchange: (event) => {
                app._failedTouchedForJob = {...(app._failedTouchedForJob || {}), [selected.id]: true};
                if (event.target.checked) app.selectedFailedVariants.add(f.index);
                else app.selectedFailedVariants.delete(f.index);
                $("jobs-retry-btn").disabled = app.jobsBusy || !selected.can_retry || !app.selectedFailedVariants.size;
              },
            }),
            f.label)));
      } else {
        failedWrap.replaceChildren(h("span", {class: "small muted", text: "No failed variants."}));
      }
      $("jobs-retry-btn").disabled = app.jobsBusy || !selected.can_retry || !app.selectedFailedVariants.size;

      // Finishing source variant
      const sources = selected.recoverable_sources || [];
      const finSel = $("jobs-finishing-variant");
      finSel.replaceChildren(
        ...(sources.length
          ? sources.map((s) => h("option", {value: String(s.index), text: s.label}))
          : [h("option", {value: "", text: "No retained source variants"})]),
      );
      if (sources.length) {
        const validSrc = sources.some((s) => s.index === app.selectedFinishingVariant);
        if (!validSrc) app.selectedFinishingVariant = sources[0].index;
        finSel.value = String(app.selectedFinishingVariant);
      } else {
        app.selectedFinishingVariant = null;
      }
      finSel.disabled = app.jobsBusy || !selected.can_retry_finishing;
      $("jobs-finishing-btn").disabled = app.jobsBusy || !selected.can_retry_finishing || app.selectedFinishingVariant == null;

      $("jobs-ledger-pre").textContent = JSON.stringify(selected.ledger || [], null, 2);

      const actBox = $("jobs-action-status");
      actBox.hidden = !app.jobsActionStatus;
      actBox.className = app.jobsActionError ? "callout fail small" : "callout soft small";
      if (app.jobsActionStatus) actBox.textContent = app.jobsActionStatus;
    }

    const recBox = $("jobs-recovery-status");
    recBox.hidden = !app.jobsRecoveryStatus;
    recBox.className = app.jobsRecoveryError ? "callout fail small" : "callout soft small";
    if (app.jobsRecoveryStatus) recBox.textContent = app.jobsRecoveryStatus;
  };

  const isFrameVisible = () => {
    let frame = null;
    try { frame = window.frameElement; } catch { /* Framed by another origin. */ }
    if (document.hidden) return false;
    return frame ? frame.getClientRects().length > 0 : innerWidth > 0;
  };

  const stopJobsPoll = () => {
    if (app.jobsPollTimer !== null) {
      clearTimeout(app.jobsPollTimer);
      app.jobsPollTimer = null;
    }
  };

  const scheduleJobsPoll = (delay = 2000) => {
    stopJobsPoll();
    const counts = app.jobs?.counts || {};
    const hasUnfinished = (counts.queued || 0) + (counts.active || 0) > 0;
    const shouldPoll = isFrameVisible() && (app.tab === "jobs" || hasUnfinished);
    if (!shouldPoll) return;
    app.jobsPollTimer = setTimeout(async () => {
      app.jobsPollTimer = null;
      try {
        const data = await request("GET", "/jobs");
        app.jobs = data;
        renderHeroAndTiles();
        renderJobs();
      } catch { /* Retry on next tick. */ }
      scheduleJobsPoll(2000);
    }, delay);
  };

  const renderEngines = () => {
    const engines = app.engines;
    $("engines-grid").hidden = false;
    $("engines-heading").textContent = `Engine capabilities (${engines.length})`;
    const subEngCount = $("engines-subtab-count");
    if (subEngCount) subEngCount.textContent = String(engines.length);

    const rtCounts = {all: engines.length, h3_serve: 0, tela: 0, comfyui: 0, selfhost: 0, cloud: 0};
    for (const eng of engines) {
      const rt = eng.runtime || "comfyui";
      rtCounts[rt] = (rtCounts[rt] || 0) + 1;
      if (eng.tela_supported) rtCounts.tela += 1;
    }
    const rtFilterEl = $("engine-runtime-filters");
    if (rtFilterEl) {
      rtFilterEl.replaceChildren(...ENGINE_RUNTIME_FILTERS.map(([rt, label]) =>
        h("button", {
          type: "button",
          "aria-pressed": String(app.engineRuntimeFilter === rt),
          onclick: () => { app.engineRuntimeFilter = rt; renderEngines(); queueFit(); },
        }, label, h("span", {class: "count mono", text: String(rtCounts[rt] ?? 0)}))));
    }

    $("engine-task-filters").replaceChildren(...ENGINE_FILTERS.map(([group, label]) =>
      h("button", {
        type: "button",
        "aria-pressed": String(app.engineFilter === group),
        onclick: () => { app.engineFilter = group; renderEngines(); queueFit(); },
      }, group === "all" ? `All ${engines.length}` : label)));

    const visibleEngines = engines.filter((eng) => {
      const rt = eng.runtime || "comfyui";
      if (app.engineRuntimeFilter === "tela") {
        if (!eng.tela_supported) return false;
      } else if (app.engineRuntimeFilter !== "all" && rt !== app.engineRuntimeFilter) {
        return false;
      }
      if (app.engineFilter === "all") return true;
      if (app.engineFilter === "image") return eng.tasks.includes("Image");
      if (app.engineFilter === "video") return eng.tasks.includes("Video");
      return eng.group === app.engineFilter;
    });
    $("engines-grid").replaceChildren(...visibleEngines.map((eng) => {
      const rt = eng.runtime || "comfyui";
      return h("article", {class: "engine-card"},
        h("div", {class: "engine-head"},
          h("strong", {text: eng.label}),
          h("div", {class: "row tight"},
            h("span", {class: `runtime-badge runtime-${rt}`, text: eng.runtime_label || RUNTIME_SHORT_LABELS[rt] || rt}),
            eng.tela_supported
              ? h("span", {class: "runtime-badge runtime-tela", text: "⚡ Tela"})
              : null,
            h("span", {class: "pill", text: eng.tasks_display}))),
        h("p", {class: "small muted", text: eng.description}));
    }));
  };

  const renderMaintenance = () => {
    const scanRun = app.runs.scan;
    const scanning = app.startingRuns.has("scan") || Boolean(scanRun?.active);
    $("scan-btn").disabled = scanning;
    $("scan-btn").textContent = scanning ? "Scanning historical media…" : "Scan historical media";

    const box = $("scan-status");
    const msg = scanRun ? (scanRun.error || scanRun.status) : "";
    box.hidden = !msg;
    box.className = scanRun?.error ? "callout fail small" : "callout soft small";
    if (box.textContent !== msg) box.textContent = msg;
  };

  const switchServingSubtab = (subtab) => {
    app.servingSubtab = subtab === "credentials" ? "credentials" : "speech";
    const wrap = $("serving-subtabs");
    if (wrap) {
      for (const btn of wrap.querySelectorAll("button[data-subtab]")) {
        btn.setAttribute("aria-selected", String(btn.dataset.subtab === app.servingSubtab));
      }
    }
    if ($("serving-subpanel-speech")) $("serving-subpanel-speech").hidden = app.servingSubtab !== "speech";
    if ($("panel-credentials")) $("panel-credentials").hidden = app.servingSubtab !== "credentials";
    queueFit();
  };

  const switchModelsSubtab = (subtab) => {
    app.modelsSubtab = subtab === "engines" ? "engines" : "models";
    const wrap = $("models-subtabs");
    if (wrap) {
      for (const btn of wrap.querySelectorAll("button[data-subtab]")) {
        btn.setAttribute("aria-selected", String(btn.dataset.subtab === app.modelsSubtab));
      }
    }
    if ($("models-subpanel-models")) $("models-subpanel-models").hidden = app.modelsSubtab !== "models";
    if ($("models-subpanel-engines")) $("models-subpanel-engines").hidden = app.modelsSubtab !== "engines";
    queueFit();
  };

  const switchTab = (tabId) => {
    let targetTab = tabId;
    if (tabId === "credentials") {
      targetTab = "serving";
      switchServingSubtab("credentials");
    }
    app.tab = targetTab;
    for (const button of $("section-tabs").querySelectorAll("button[data-tab]")) {
      button.setAttribute("aria-selected", String(button.dataset.tab === targetTab));
    }
    for (const id of ["runtime", "serving", "jobs", "projects", "models", "maintenance"]) {
      const panel = $(`panel-${id}`);
      if (panel) panel.hidden = id !== targetTab;
    }
    if (targetTab === "projects" && app.tailscaleEnabled && !app.tailscaleDiscovered) discoverWorkshop();
    if (targetTab === "jobs") loadSection("jobs");
    scheduleJobsPoll(2000);
    queueFit();
  };

  const loadTransferProjects = async (payload, peer = null) => {
    if (app.remoteLoading) return;
    app.remoteLoading = true;
    app.connectingPeer = peer;
    app.remoteError = "";
    renderProjectsView();
    try {
      const data = await post("/projects/remote", payload);
      app.tailscalePeer = peer;
      app.remoteLoadedUrl = peer || payload.url;
      app.remoteCanPush = Boolean(peer || data.push !== false);
      app.transferMode = peer ? "tailscale" : "url";
      app.transferModeChosen = true;
      app.remoteApp = data.app || "";
      app.remoteServerApp = peer ? (peerById(peer)?.name || data.app || "Workshop") : (data.app || "remote server");
      app.remoteProjects = data.projects || [];
      app.remoteSelected = new Set();
      app.transferDirection = "pull";
      toast(`Connected to ${app.remoteServerApp} · ${pluralItems(app.remoteProjects)}.`);
    } catch (error) {
      const message = String(error?.message || "Could not connect.");
      const authHint = /\b(401|403)\b|unauthori[sz]ed|forbidden/i.test(message);
      app.remoteError = authHint && !peer
        ? `${message} Modal endpoints need a Modal-Key and Modal-Secret — add them under Authentication, then connect again.`
        : message;
      if (authHint && !peer) $("remote-auth").open = true;
      throw error;
    } finally {
      app.remoteLoading = false;
      app.connectingPeer = null;
      renderProjectsView();
      queueFit();
    }
  };

  const disconnectRemote = () => {
    if (transferBusy()) return;
    app.tailscalePeer = null;
    app.remoteLoadedUrl = "";
    app.remoteCanPush = false;
    app.remoteServerApp = "";
    app.remoteApp = "";
    app.remoteProjects = [];
    app.remoteSelected = new Set();
    app.reviewKind = "all";
    app.transferDirection = "pull";
    app.remoteError = "";
    if (app.projectsView === "review") app.projectsView = "manage";
    renderProjectsView();
    queueFit();
  };

  const switchTransferMode = (mode) => {
    if (transferBusy() || (mode !== "tailscale" && mode !== "url")) return;
    if (mode === "tailscale" && !app.tailscaleEnabled) return;
    const changingMode = app.transferMode !== mode;
    app.transferMode = mode;
    app.transferModeChosen = true;
    app.remoteError = "";
    const connectedWrongMode = isConnected() && (mode === "url" ? Boolean(app.tailscalePeer) : !app.tailscalePeer);
    if (connectedWrongMode) {
      disconnectRemote();
    } else if (changingMode) {
      renderTransferPanel();
      queueFit();
    }
    if (mode === "tailscale" && app.tailscaleEnabled && !app.tailscaleDiscovered) {
      discoverWorkshop({autoConnect: false});
    } else if (mode === "url" && !isConnected()) {
      $("remote-url").focus();
    }
  };

  const discoverWorkshop = async ({autoConnect = true} = {}) => {
    app.tailscaleDiscovered = true;
    app.tailscaleDiscovering = true;
    app.tailscaleStatus = "Looking for workshops on Tailscale…";
    renderTransferPanel();
    try {
      const {peers} = await request("GET", "/projects/tailscale");
      app.tailscalePeers = peers || [];
      app.tailscaleStatus = app.tailscalePeers.length ? "" : "No tagged workshop is online.";
      if (autoConnect && app.transferMode === "tailscale" && app.tailscalePeers.length === 1 && !app.remoteLoadedUrl) {
        app.tailscaleDiscovering = false;
        await loadTransferProjects({peer_id: app.tailscalePeers[0].id}, app.tailscalePeers[0].id);
      }
    } catch (error) {
      app.tailscaleStatus = error.message;
    } finally {
      app.tailscaleDiscovering = false;
      renderTransferPanel();
      queueFit();
    }
  };

  const launchTransfer = async (payload, meta) => {
    const previous = app.runs.import;
    if (previous && !previous.active) app.dismissedTransferRunId = previous.id;
    app.lastTransfer = {...meta, payload, runId: null, startedAt: new Date()};
    app.confirmAbortAll = false;
    app.projectsView = "run";
    resetRowState();
    try {
      await startRun("import", "/projects/import", payload);
    } finally {
      if (app.runs.import && app.runs.import.id !== previous?.id) app.lastTransfer.runId = app.runs.import.id;
      renderRunChrome();
      renderProjectsView();
      if (app.projectsView === "run") focusHeading("run-heading");
      queueFit();
    }
  };

  const startReviewedTransfer = guard(async () => {
    const pushing = app.transferDirection === "push";
    const picked = pushing ? selectedLocalProjects() : selectedRemoteProjects();
    if (!picked.length || (pushing && !canPush())) return;
    const items = picked.map((p) => ({kind: p.kind, id: p.id, name: p.name || ""}));
    const payload = app.tailscalePeer
      ? {
        peer_id: app.tailscalePeer,
        direction: pushing ? "push" : "pull",
        items,
        conflict: app.conflict,
        storyboard_takes: app.storyboardTakes,
      }
      : {
        url: app.remoteLoadedUrl,
        direction: pushing ? "push" : "pull",
        items,
        conflict: app.conflict,
        storyboard_takes: app.storyboardTakes,
        modal_key: $("modal-key").value,
        modal_secret: $("modal-secret").value,
      };
    const hasStoryboard = picked.some((p) => p.kind === "storyboard");
    await launchTransfer(payload, {
      direction: pushing ? "push" : "pull",
      remote: remoteName(),
      conflict: CONFLICT_MODES.find(([mode]) => mode === app.conflict)?.[1] || "",
      takes: hasStoryboard ? (STORYBOARD_TAKES_MODES.find(([mode]) => mode === app.storyboardTakes)?.[1] || "") : "",
    });
  });

  const retryFailedTransfer = guard(async () => {
    const run = app.runs.import;
    const last = app.lastTransfer;
    if (!run || run.active || !last?.payload || last.runId !== run.id) return;
    const failed = runStats(run).items
      .filter((it) => it.state === "failed")
      .map((it) => ({kind: it.kind, id: it.id, name: it.name || ""}));
    if (!failed.length) return;
    await launchTransfer({...last.payload, items: failed}, last);
  });

  // Actions & run polling -------------------------------------------------------
  const saveDrama3 = guard(async (backend, model, comfyExperts) => {
    const data = await post("/drama3", {backend, model, comfy_experts: comfyExperts});
    app.drama3 = data.drama3;
    app.drama3Error = data.error || null;
    renderHeroAndTiles();
    renderDrama3();
    queueFit();
    if (!data.error) toast(`Drama 3 set to ${data.drama3.backend_label} (${data.drama3.model_label}).`);
  });

  const commitRename = guard(async (item) => {
    const data = await post("/projects/rename", {
      kind: item.kind,
      id: item.id,
      name: app.renameDraft,
    });
    app.projects = {projects: data.projects, counts: data.counts};
    app.editingKey = null;
    renderHeroAndTiles();
    renderLocalProjects();
    renderRemoteImport();
    queueFit();
    toast(data.outcome?.message || (isVirtualHost(item) ? "Virtual host renamed." : "Project renamed."));
  });

  const runClearTakes = guard(async (payload, applyOutcome) => {
    app.localClearing = true;
    renderLocalProjects();
    try {
      const data = await post("/projects/clear-takes", payload);
      app.projects = {projects: data.projects, counts: data.counts};
      applyOutcome(data.outcome);
      renderHeroAndTiles();
      renderLocalProjects();
      renderRemoteImport();
      queueFit();
      toast(data.outcome?.message || "Cleared history takes.");
    } finally {
      app.localClearing = false;
      renderLocalProjects();
      queueFit();
    }
  });

  const commitClearTakes = (item) => runClearTakes(
    {kind: item.kind, id: item.id},
    (outcome) => {
      app.confirmClearKey = null;
      app.localClearResults = outcome ? [outcome] : [];
    },
  );

  const commitBatchClearTakes = () => {
    const selectedItems = (app.projects?.projects || [])
      .filter((item) => app.localSelected.has(projectKey(item)))
      .map((item) => ({kind: item.kind, id: item.id}));
    if (!selectedItems.length) return;
    return runClearTakes(
      {items: selectedItems},
      (outcome) => {
        app.confirmBatchClear = false;
        app.localSelected.clear();
        app.localClearResults = outcome?.results || [];
      },
    );
  };

  const commitDelete = guard(async (item) => {
    const data = await post("/projects/delete", {kind: item.kind, id: item.id});
    app.projects = {projects: data.projects, counts: data.counts};
    app.localSelected.delete(projectKey(item));
    app.confirmDeleteKey = null;
    renderHeroAndTiles();
    renderLocalProjects();
    renderRemoteImport();
    queueFit();
    toast(data.outcome?.message || (isVirtualHost(item) ? "Virtual host removed." : "Project removed."));
  });

  const refreshTransferDestination = guard(async (peerId, targetUrl) => {
    if (app.remoteLoading) return;
    let payload = null;
    if (peerId && app.tailscalePeer === peerId) {
      payload = {peer_id: peerId};
    } else if (targetUrl && !app.tailscalePeer && app.remoteLoadedUrl === targetUrl) {
      payload = {
        url: targetUrl,
        modal_key: $("modal-key").value,
        modal_secret: $("modal-secret").value,
      };
    } else {
      return;
    }
    const data = await post("/projects/remote", payload);
    if (peerId ? app.tailscalePeer !== peerId : (app.tailscalePeer || app.remoteLoadedUrl !== targetUrl)) return;
    if (app.remoteLoading) return;
    app.remoteProjects = data.projects || [];
    const keys = new Set(app.remoteProjects.map(projectKey));
    app.remoteSelected = new Set([...app.remoteSelected].filter((key) => keys.has(key)));
    renderRemoteImport();
    queueFit();
  });

  const runRenderers = {unload: renderUnload, import: renderTransferRun, scan: renderMaintenance, models: renderModels};
  const takeRuns = (runs, before, startedKind) => {
    for (const [kind, run] of Object.entries(runs)) {
      if (startedKind && kind !== startedKind) continue;
      const previous = app.runs[kind];
      if (!run) {
        if (previous?.active && previous === before[kind]) {
          delete app.runs[kind];
          runRenderers[kind](previous);
          toast("Operation status is no longer available.", true);
        }
        continue;
      }
      // A poll sent before a POST completed must not replace the newly started run.
      if (previous?.id === run.id) {
        if ((!previous.active && run.active) || previous.revision > run.revision
            || (previous.revision === run.revision && previous.active === run.active)) continue;
      } else if (!startedKind && previous !== before[kind]) continue;

      app.runs[kind] = run;
      runRenderers[kind](previous);
      const completedNow = !run.active && (startedKind || (previous?.id === run.id && previous.active));
      if (!completedNow) continue;

      if (run.error || run.message) toast(run.error || run.message, Boolean(run.error));
      if (run.error) continue;
      if (kind === "unload") {
        reloadSection("backend");
        reloadSection("serve");
        reloadSection("tela");
        reloadSection("llm");
      }
      if (kind === "import") {
        if (run.direction === "push") refreshTransferDestination(run.peer_id, run.url);
        else reloadSection("projects");
      }
      if (kind === "models") {
        app.modelsFailed = Array.isArray(run.failed) ? run.failed : [];
        reloadSection("models");
      }
    }
    schedulePoll();
    queueFit();
  };

  const schedulePoll = (delay = 650) => {
    if (!app.polling && Object.values(app.runs).some((run) => run?.active)) {
      app.polling = true;
      setTimeout(pollRuns, delay);
    }
  };

  const pollRuns = async () => {
    const before = {...app.runs};
    let delay = 650;
    try {
      const data = await request("GET", "/run");
      takeRuns(data.runs, before);
    } catch {
      delay = 1500;
    } finally {
      app.polling = false;
      schedulePoll(delay);
    }
  };

  const startRun = async (kind, path, payload) => {
    const before = {...app.runs};
    if (app.startingRuns.has(kind)) return;
    app.startingRuns.add(kind);
    runRenderers[kind](before[kind]);
    try {
      takeRuns((await post(path, payload)).runs, before, kind);
    } finally {
      app.startingRuns.delete(kind);
      runRenderers[kind](app.runs[kind]);
      queueFit();
    }
  };

  const sections = {
    backend: ["backend telemetry", "/backend", (data) => {
      app.backend = data.backend;
      renderBackend();
    }],
    serve: ["unified h3-serve status", "/serve", (data) => {
      app.serve = data.serve;
      renderServe();
    }],
    tela: ["Tela sidecar status", "/tela", (data) => {
      app.tela = data.tela;
      renderTela();
    }],
    drama3: ["Drama 3 settings", "/drama3", (data) => {
      app.drama3 = data.drama3;
      renderDrama3();
    }],
    zonos3: ["ZONOS3-Small settings", "/zonos3", (data) => {
      app.zonos3 = data.zonos3_small;
      renderZonos3Settings();
    }],
    llm: ["global LLM settings", "/llm", (data) => {
      app.llm = data.llm;
      if (data.llm?.openai_key) app.openaiKey = data.llm.openai_key;
      renderLlm();
    }],
    gemini: ["Gemini key status", "/gemini-key", (data) => {
      app.geminiKey = data.gemini_key;
      if (data.decision) app.decision = data.decision;
      renderGemini();
    }],
    hf: ["Hugging Face token status", "/hf-token", (data) => {
      app.hfToken = data.hf_token;
      renderHfToken();
    }],
    projects: ["local projects", "/projects", (data) => {
      app.projects = data;
      renderLocalProjects();
      renderRemoteImport();
    }],
    models: ["local model inventory", "/models", (data) => {
      app.models = data;
      renderModels();
    }],
    jobs: ["job history", "/jobs", (data) => {
      app.jobs = data;
      renderJobs();
      scheduleJobsPoll(2000);
    }],
    engines: ["engine capabilities", "/engines", (data) => {
      app.engines = data.engines;
      renderEngines();
    }],
    session: ["transfer discovery and operation status", "/session", (data, before) => {
      takeRuns(data.runs, before);
      app.tailscaleEnabled = Boolean(data.tailscale_projects);
      if (app.tailscaleEnabled && !app.transferModeChosen && !isConnected()) {
        app.transferMode = "tailscale";
      } else if (!app.tailscaleEnabled) {
        app.transferMode = "url";
      }
      renderTransferPanel();
      if (app.tab === "projects" && app.tailscaleEnabled && !app.tailscaleDiscovered) discoverWorkshop();
    }],
  };

  const pendingSections = new Map();
  const refreshButtons = {backend: "refresh-backend", serve: "serve-refresh", tela: "tela-refresh", projects: "projects-refresh", models: "models-refresh", jobs: "jobs-refresh"};
  const loadSection = (key, overridePath) => {
    if (pendingSections.has(key)) return pendingSections.get(key);
    const [label, path, apply] = sections[key];
    const box = $(`${key}-load`);
    const button = refreshButtons[key] ? $(refreshButtons[key]) : null;
    const before = {...app.runs};
    if (button) button.disabled = true;
    box.hidden = false;
    box.className = "small muted";
    box.textContent = `Loading ${label}…`;
    const load = (async () => {
      try {
        apply(await request("GET", overridePath || path), before);
        box.hidden = true;
        renderHeroAndTiles();
        return true;
      } catch (error) {
        box.className = "callout fail small row between";
        box.replaceChildren(
          h("span", {text: `Could not load ${label}. ${error.message}`}),
          h("button", {type: "button", class: "btn compact", text: "Retry", onclick: () => loadSection(key, overridePath)}));
        return false;
      } finally {
        if (button) button.disabled = false;
        pendingSections.delete(key);
        queueFit();
      }
    })();
    pendingSections.set(key, load);
    return load;
  };

  const reloadSection = async (key) => {
    if (pendingSections.has(key)) await pendingSections.get(key);
    return loadSection(key);
  };

  const resetBrowserSettings = () => {
    globalThis.H3PageCommon.clearBrowserSettings(window);
    try {
      (window.top || window.parent || window).location.reload();
    } catch {
      window.location.reload();
    }
  };

  const bind = () => {
    $("section-tabs").addEventListener("click", (event) => {
      const jump = event.target.closest("button[data-jump-tier]");
      if (jump) {
        switchTab("runtime");
        selectRuntimeTier(jump.dataset.jumpTier);
        return;
      }
      const button = event.target.closest("button[data-tab]");
      if (button) switchTab(button.dataset.tab);
    });

    $("topbar-vram-jump")?.addEventListener("click", () => switchTab("runtime"));

    $("runtime-tier-tabs")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-tier]");
      if (btn) selectRuntimeTier(btn.dataset.tier);
    });

    $("serving-subtabs")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-subtab]");
      if (btn) switchServingSubtab(btn.dataset.subtab);
    });

    $("models-subtabs")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-subtab]");
      if (btn) switchModelsSubtab(btn.dataset.subtab);
    });

    $("maint-goto-models")?.addEventListener("click", () => {
      switchTab("models");
      switchModelsSubtab("models");
    });
    $("maint-goto-projects")?.addEventListener("click", () => switchTab("projects"));
    $("maint-goto-recovery")?.addEventListener("click", () => {
      switchTab("jobs");
      const det = $("jobs-recovery-details");
      if (det) det.open = true;
    });

    $("refresh-backend").addEventListener("click", async () => {
      const [okBackend] = await Promise.all([loadSection("backend"), loadSection("serve"), loadSection("tela")]);
      if (okBackend) toast("Runtime telemetry refreshed.");
    });

    $("serve-refresh")?.addEventListener("click", async () => {
      if (await loadSection("serve")) toast("Unified h3-serve status refreshed.");
    });
    $("serve-sleep-btn")?.addEventListener("click", serveAction("/serve/sleep", {}, "Putting h3-serve models to sleep…"));
    $("serve-unload-btn")?.addEventListener("click", serveAction("/serve/unload", {}, "Unloading h3-serve models…"));
    $("serve-stop-btn")?.addEventListener("click", serveAction("/serve/stop", {}, "Stopping h3-serve daemon…"));
    $("serve-goto-serving")?.addEventListener("click", () => {
      switchTab("serving");
      switchServingSubtab("speech");
    });
    $("tela-refresh")?.addEventListener("click", async () => {
      if (await loadSection("tela")) toast("Tela sidecar status refreshed.");
    });
    $("tela-free-btn")?.addEventListener("click", telaAction("/tela/free", {}, "Releasing Tela VRAM…"));
    $("tela-stop-btn")?.addEventListener("click", telaAction("/tela/stop", {}, "Stopping Tela sidecar…"));
    $("tela-goto-models")?.addEventListener("click", () => {
      app.modelRuntimeFilter = "tela";
      app.familyFilter = "all";
      switchTab("models");
      switchModelsSubtab("models");
      renderModels();
    });
    $("selfhost-goto-llm")?.addEventListener("click", () => {
      switchTab("serving");
      switchServingSubtab("speech");
    });
    $("comfy-goto-models")?.addEventListener("click", () => {
      app.modelRuntimeFilter = "comfyui";
      app.familyFilter = "all";
      switchTab("models");
      switchModelsSubtab("models");
      renderModels();
    });
    $("selfhost-goto-models")?.addEventListener("click", () => {
      app.modelRuntimeFilter = "selfhost";
      app.familyFilter = "all";
      switchTab("models");
      switchModelsSubtab("models");
      renderModels();
    });

    const onUnload = guard(async () => {
      await startRun("unload", "/unload");
    });
    $("unload-btn").addEventListener("click", onUnload);
    $("topbar-unload-btn")?.addEventListener("click", onUnload);

    $("topbar-jobs-btn")?.addEventListener("click", () => switchTab("jobs"));
    $("serving-open-creds")?.addEventListener("click", () => switchTab("credentials"));
    for (const btn of document.querySelectorAll(".open-creds-link")) {
      btn.addEventListener("click", () => switchTab("credentials"));
    }

    $("drama3-model").addEventListener("change", (event) => {
      const d = app.drama3 || {};
      saveDrama3(d.backend, event.target.value, d.comfy_experts);
    });

    $("zonos3-backend").addEventListener("change", refreshZonos3Fields);
    $("zonos3-serving-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const payload = {
        backend: $("zonos3-backend").value,
        precision: $("zonos3-precision").value,
        model_id: $("zonos3-model-id").value.trim() || "Zyphra/ZONOS3-Small",
        url: $("zonos3-url").value.trim(),
        port: Number($("zonos3-port").value),
        max_streams: Number($("zonos3-max-streams").value),
        devices: $("zonos3-devices").value.trim() || "0",
      };
      const rawKey = $("zonos3-api-key").value.trim();
      if (rawKey) payload.api_key = rawKey;
      Object.assign(app.zonos3, await post("/zonos3", payload));
      renderZonos3Settings();
      toast("ZONOS3-Small serving settings saved.");
    }));

    $("llm-refresh").addEventListener("click", async () => {
      if (await loadSection("llm")) toast("LLM status refreshed.");
    });

    $("llm-gemini-model").addEventListener("change", (event) => {
      saveLlm({provider: "gemini", gemini_model: event.target.value}, `Gemini model set to ${event.target.value}.`);
    });

    $("llm-basalt-form").addEventListener("submit", (event) => {
      event.preventDefault();
      saveLlm({
        provider: "basalt",
        basalt_model: $("llm-basalt-model").value,
        basalt_sleep_mode: $("llm-basalt-sleep-mode").value,
        basalt_idle_sleep_seconds: Number($("llm-basalt-idle-sleep").value || 0),
        basalt_max_context: Number($("llm-basalt-context").value || 32768),
        basalt_reasoning: $("llm-basalt-reasoning").value,
        basalt_port: Number($("llm-basalt-port").value || 8095),
        basalt_url: $("llm-basalt-url").value.trim(),
        basalt_bin: $("llm-basalt-bin").value.trim(),
      }, "Local Basalt LLM settings saved.");
    });

    const basaltAction = (route, busyText) => guard(async () => {
      app.basaltBusy = true;
      renderLlm();
      renderWorkersInspector();
      toast(busyText);
      try {
        const data = await post(route, {});
        if (data.llm) app.llm = data.llm;
        toast(data.message || "Updated Basalt status.");
      } finally {
        app.basaltBusy = false;
        renderLlm();
        renderWorkersInspector();
        reloadSection("backend");
        queueFit();
      }
    });
    $("llm-basalt-wake").addEventListener("click", basaltAction("/llm/basalt/wake", "Waking / loading Basalt…"));
    $("llm-basalt-sleep").addEventListener("click", basaltAction("/llm/basalt/sleep", "Putting Basalt to sleep…"));
    $("llm-basalt-stop").addEventListener("click", basaltAction("/llm/basalt/stop", "Stopping Basalt…"));
    $("workers-basalt-wake")?.addEventListener("click", basaltAction("/llm/basalt/wake", "Waking / loading Basalt…"));
    $("workers-basalt-sleep")?.addEventListener("click", basaltAction("/llm/basalt/sleep", "Putting Basalt to sleep…"));
    $("workers-basalt-stop")?.addEventListener("click", basaltAction("/llm/basalt/stop", "Stopping Basalt…"));

    $("llm-openai-form").addEventListener("submit", (event) => {
      event.preventDefault();
      saveLlm({
        provider: "openai",
        openai_model: $("llm-openai-model").value.trim(),
        openai_base_url: $("llm-openai-base-url").value.trim(),
      }, "OpenAI-compatible LLM settings saved.");
    });

    $("openai-key-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const input = $("openai-key-input");
      const raw = input.value.trim();
      const data = await post("/openai-key", {api_key: raw});
      input.value = "";
      app.openaiKey = data.openai_key;
      if (data.llm) app.llm = data.llm;
      renderLlm();
      toast(data.message);
    }));

    $("openai-key-clear").addEventListener("click", guard(async () => {
      const data = await request("DELETE", "/openai-key");
      $("openai-key-input").value = "";
      app.openaiKey = data.openai_key;
      if (data.llm) app.llm = data.llm;
      renderLlm();
      toast(data.message);
    }));

    $("gemini-key-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const input = $("gemini-key-input");
      const raw = input.value.trim();
      const data = await post("/gemini-key", {api_key: raw});
      input.value = "";
      app.geminiKey = data.gemini_key;
      if (data.decision) app.decision = data.decision;
      renderGemini();
      toast(data.message);
    }));

    $("gemini-key-clear").addEventListener("click", guard(async () => {
      const data = await request("DELETE", "/gemini-key");
      $("gemini-key-input").value = "";
      app.geminiKey = data.gemini_key;
      if (data.decision) app.decision = data.decision;
      renderGemini();
      toast(data.message);
    }));

    $("decision-enabled").addEventListener("change", guard(async (event) => {
      const data = await post("/decision", {enabled: event.target.checked});
      app.decision = data.decision;
      renderDecision();
      toast(data.message);
    }));

    $("decision-tier").addEventListener("change", guard(async (event) => {
      const data = await post("/decision", {tier: event.target.value});
      app.decision = data.decision;
      renderDecision();
      toast(data.message);
    }));

    $("decision-reset-usage").addEventListener("click", guard(async () => {
      const data = await post("/decision", {reset_usage: true});
      app.decision = data.decision;
      renderDecision();
      toast(data.message);
    }));

    $("hf-token-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const input = $("hf-token-input");
      const raw = input.value.trim();
      const data = await post("/hf-token", {token: raw});
      input.value = "";
      app.hfToken = data.hf_token;
      renderHfToken();
      toast(data.message);
    }));

    $("hf-token-clear").addEventListener("click", guard(async () => {
      const data = await request("DELETE", "/hf-token");
      $("hf-token-input").value = "";
      app.hfToken = data.hf_token;
      renderHfToken();
      toast(data.message);
    }));

    $("projects-refresh").addEventListener("click", async () => {
      if (await loadSection("projects")) toast(`Showing ${plural(app.projects.projects.length, "local project")}.`);
    });

    $("local-search").addEventListener("input", (event) => {
      app.localQuery = event.target.value;
      renderLocalProjects();
      queueFit();
    });

    $("local-sort").addEventListener("change", (event) => {
      app.localSort = event.target.value;
      renderLocalProjects();
      queueFit();
    });

    $("local-select-all").addEventListener("click", () => {
      for (const item of visibleLocalProjects()) app.localSelected.add(projectKey(item));
      renderLocalProjects();
      queueFit();
    });

    $("local-clear-selection").addEventListener("click", () => {
      app.localSelected.clear();
      app.confirmBatchClear = false;
      renderLocalProjects();
      queueFit();
    });

    $("local-batch-clear-btn").addEventListener("click", () => {
      if (!app.localSelected.size) return;
      app.confirmBatchClear = !app.confirmBatchClear;
      resetRowState();
      renderLocalProjects();
      queueFit();
    });

    $("local-batch-confirm-cancel").addEventListener("click", () => {
      app.confirmBatchClear = false;
      renderLocalProjects();
      queueFit();
    });

    $("local-batch-confirm-go").addEventListener("click", commitBatchClearTakes);
    $("local-push-btn").addEventListener("click", () => openReview("push"));

    // Close an open row menu when clicking anywhere else.
    document.addEventListener("click", (event) => {
      if (!app.menuKey || event.target.closest(".row-menu, .row-more")) return;
      app.menuKey = null;
      renderLocalProjects();
      queueFit();
    });

    $("remote-load-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const url = $("remote-url").value.trim();
      if (!url) {
        app.remoteError = "Enter a Studio or Workshop URL first.";
        renderTransferPanel();
        $("remote-url").focus();
        return;
      }
      await loadTransferProjects({
        url,
        modal_key: $("modal-key").value,
        modal_secret: $("modal-secret").value,
      });
    }));

    $("tailscale-refresh").addEventListener("click", () => discoverWorkshop({autoConnect: false}));
    $("remote-disconnect").addEventListener("click", disconnectRemote);
    $("transfer-mode-tailscale").addEventListener("click", () => switchTransferMode("tailscale"));
    $("transfer-mode-url").addEventListener("click", () => switchTransferMode("url"));

    for (const direction of ["pull", "push"]) {
      $(`transfer-${direction}`).addEventListener("click", () => {
        app.transferDirection = direction;
        renderTransferPanel();
        queueFit();
      });
    }

    $("open-import").addEventListener("click", () => openReview("pull"));
    $("open-push").addEventListener("click", () => openReview("push"));
    $("review-back").addEventListener("click", () => showProjectsView("manage"));
    $("run-back").addEventListener("click", () => showProjectsView("manage"));
    $("transfer-last-open").addEventListener("click", () => showProjectsView("run"));
    $("run-new").addEventListener("click", () => openReview(app.transferDirection));
    $("run-retry").addEventListener("click", retryFailedTransfer);

    $("route-swap").addEventListener("click", () => {
      if (!canPush()) return;
      app.transferDirection = app.transferDirection === "push" ? "pull" : "push";
      app.reviewKind = "all";
      app.reviewShow = "all";
      renderReview();
      renderTransferPanel();
      queueFit();
    });

    $("review-search").addEventListener("input", (event) => {
      app.reviewQuery = event.target.value;
      renderReview();
      queueFit();
    });

    $("remote-select-all").addEventListener("click", () => {
      const selected = app.transferDirection === "push" ? app.localSelected : app.remoteSelected;
      for (const item of app.reviewShown || []) selected.add(projectKey(item));
      renderReview();
      queueFit();
    });

    $("remote-clear").addEventListener("click", () => {
      if (app.transferDirection === "push") app.localSelected.clear();
      else app.remoteSelected = new Set();
      renderReview();
      queueFit();
    });

    $("remote-import-btn").addEventListener("click", startReviewedTransfer);
    $("remote-push-btn").addEventListener("click", startReviewedTransfer);

    $("models-refresh").addEventListener("click", async () => {
      if (await loadSection("models", "/models?refresh=1")) {
        toast(isManagedModels()
          ? "Model inventory refreshed."
          : `Local model presence refreshed (${app.models.present_count}/${app.models.total_count} local).`);
      }
    });

    $("models-measure").addEventListener("click", async () => {
      if (await loadSection("models", "/models?refresh=1&measure=1")) {
        app.modelsOpMessage = "Local sizes updated.";
        app.modelsOpError = false;
        renderModelsRun();
        toast("Local sizes updated.");
      }
    });

    $("models-preset").addEventListener("change", (event) => {
      $("models-add-preset").disabled = modelsBusy() || !event.target.value;
    });

    $("models-add-preset").addEventListener("click", () => {
      const preset = $("models-preset").value;
      const keys = app.models?.presets?.[preset] || [];
      for (const key of keys) selectModelKey(key);
      app.confirmModelAction = null;
      renderModels();
      queueFit();
    });

    $("models-retry-failed").addEventListener("click", () => {
      app.selectedModels.clear();
      for (const key of app.modelsFailed) selectModelKey(key);
      app.modelRuntimeFilter = "all";
      app.presenceFilter = "all";
      app.familyFilter = "all";
      app.modelQuery = "";
      $("models-search").value = "";
      app.modelsSelectedOnly = true;
      app.confirmModelAction = null;
      renderModels();
      queueFit();
    });

    $("models-selected-only").addEventListener("change", (event) => {
      app.modelsSelectedOnly = event.target.checked;
      renderModels();
      queueFit();
    });

    $("models-reset-filters").addEventListener("click", () => {
      app.modelRuntimeFilter = "all";
      app.presenceFilter = "all";
      app.familyFilter = "all";
      app.modelQuery = "";
      app.modelsSelectedOnly = false;
      $("models-search").value = "";
      renderModels();
      queueFit();
    });

    for (const [btnId, stateName] of [
      ["models-select-installed", "Installed"],
      ["models-select-missing", "Missing"],
      ["models-select-incomplete", "Unverified / incomplete"],
    ]) {
      $(btnId).addEventListener("click", () => {
        const selectedCids = new Set(
          (app.models?.items || []).filter((i) => app.selectedModels.has(i.key)).map((i) => i.canonical_id || i.key)
        );
        for (const item of getVisibleModels()) {
          const cid = item.canonical_id || item.key;
          if (item.state === stateName && !selectedCids.has(cid)) {
            selectModelKey(item.key);
            selectedCids.add(cid);
          }
        }
        app.confirmModelAction = null;
        renderModels();
        queueFit();
      });
    }

    $("models-download-selected").addEventListener("click", downloadSelectedModels);

    $("models-clear-all").addEventListener("click", () => {
      if (!(app.models?.present_count > 0) || modelsBusy()) return;
      app.confirmModelAction = app.confirmModelAction?.type === "clear" ? null : {type: "clear"};
      renderModels();
      queueFit();
    });

    $("models-select-local").addEventListener("click", () => {
      for (const item of getVisibleModels()) {
        if (item.present) app.selectedModels.add(item.key);
      }
      renderModels();
      queueFit();
    });

    $("models-clear-selection").addEventListener("click", () => {
      app.selectedModels.clear();
      app.modelsSelectedOnly = false;
      if (app.confirmModelAction?.type === "selected" || app.confirmModelAction?.type === "managed-review") {
        app.confirmModelAction = null;
      }
      renderModels();
      queueFit();
    });

    $("models-remove-selected").addEventListener("click", () => {
      if (!app.selectedModels.size || modelsBusy()) return;
      if (isManagedModels()) {
        const localKeys = (app.models?.items || [])
          .filter((item) => app.selectedModels.has(item.key) && item.present)
          .map((item) => item.key);
        if (!localKeys.length) return;
        reviewManagedRemoval(localKeys);
        return;
      }
      app.confirmModelAction = app.confirmModelAction?.type === "selected" ? null : {type: "selected"};
      renderModels();
      queueFit();
    });

    // Jobs tab bindings
    $("jobs-refresh").addEventListener("click", async () => {
      if (await loadSection("jobs")) toast("Jobs refreshed.");
    });

    $("jobs-filter").addEventListener("change", (event) => {
      app.jobsFilter = event.target.value;
      renderJobs();
      queueFit();
    });

    $("jobs-filter-pills")?.addEventListener("click", (event) => {
      const btn = event.target.closest("button[data-filter]");
      if (!btn) return;
      app.jobsFilter = btn.dataset.filter;
      renderJobs();
      queueFit();
    });

    $("jobs-finishing-variant").addEventListener("change", (event) => {
      app.selectedFinishingVariant = event.target.value === "" ? null : Number(event.target.value);
      renderJobs();
    });

    $("jobs-cancel-btn").addEventListener("click", guard(async () => {
      if (!app.selectedJobId || app.jobsBusy) return;
      app.jobsBusy = true;
      renderJobs();
      try {
        const data = await post(`/jobs/${encodeURIComponent(app.selectedJobId)}/cancel`, {});
        app.jobs = {jobs: data.jobs, counts: data.counts};
        app.jobsActionStatus = data.message || "Cancellation requested.";
        app.jobsActionError = false;
        renderHeroAndTiles();
        renderJobs();
        scheduleJobsPoll(2000);
        toast(app.jobsActionStatus);
      } finally {
        app.jobsBusy = false;
        renderJobs();
        queueFit();
      }
    }));

    $("jobs-retry-btn").addEventListener("click", guard(async () => {
      const variants = [...app.selectedFailedVariants];
      if (!app.selectedJobId || !variants.length || app.jobsBusy) return;
      app.jobsBusy = true;
      renderJobs();
      try {
        const data = await post(`/jobs/${encodeURIComponent(app.selectedJobId)}/retry`, {variants});
        app.jobs = {jobs: data.jobs, counts: data.counts};
        if (data.job_id) app.selectedJobId = data.job_id;
        app.jobsActionStatus = data.message || "Retry started.";
        app.jobsActionError = false;
        renderHeroAndTiles();
        renderJobs();
        scheduleJobsPoll(2000);
        toast(app.jobsActionStatus);
      } finally {
        app.jobsBusy = false;
        renderJobs();
        queueFit();
      }
    }));

    $("jobs-finishing-btn").addEventListener("click", guard(async () => {
      if (!app.selectedJobId || app.selectedFinishingVariant == null || app.jobsBusy) return;
      app.jobsBusy = true;
      renderJobs();
      try {
        const data = await post(`/jobs/${encodeURIComponent(app.selectedJobId)}/retry-finishing`, {
          variant: app.selectedFinishingVariant,
        });
        app.jobs = {jobs: data.jobs, counts: data.counts};
        if (data.job_id) app.selectedJobId = data.job_id;
        app.jobsActionStatus = data.message || "Finishing retry started.";
        app.jobsActionError = false;
        renderHeroAndTiles();
        renderJobs();
        scheduleJobsPoll(2000);
        toast(app.jobsActionStatus);
      } finally {
        app.jobsBusy = false;
        renderJobs();
        queueFit();
      }
    }));

    $("jobs-show-key").addEventListener("click", guard(async () => {
      const data = await request("GET", "/jobs/recovery-key");
      const input = $("jobs-recovery-key");
      input.value = data.recovery_key || "";
      input.type = "text";
      $("jobs-toggle-key").hidden = false;
      $("jobs-toggle-key").textContent = "Hide";
      toast("Browser recovery key loaded.");
    }));

    $("jobs-toggle-key").addEventListener("click", () => {
      const input = $("jobs-recovery-key");
      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      $("jobs-toggle-key").textContent = showing ? "Reveal" : "Hide";
    });

    $("jobs-restore-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const key = $("jobs-recovery-input").value.trim();
      if (!key) {
        app.jobsRecoveryStatus = "Paste a browser recovery key first.";
        app.jobsRecoveryError = true;
        renderJobs();
        return;
      }
      const response = await fetch("/workspace/owner/recover", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({key}),
      });
      if (!response.ok) {
        app.jobsRecoveryStatus = "Invalid browser recovery key.";
        app.jobsRecoveryError = true;
        renderJobs();
        toast("Invalid browser recovery key.", true);
        return;
      }
      try {
        (window.top || window.parent || window).location.reload();
      } catch {
        window.location.reload();
      }
    }));

    $("jobs-reconcile").addEventListener("click", guard(async () => {
      const data = await post("/jobs/reconcile", {});
      app.jobs = {jobs: data.jobs, counts: data.counts};
      app.jobsRecoveryStatus = data.message || "Backend history reconciled.";
      app.jobsRecoveryError = false;
      renderHeroAndTiles();
      renderJobs();
      toast(app.jobsRecoveryStatus);
    }));

    $("models-confirm-cancel").addEventListener("click", () => {
      app.confirmModelAction = null;
      renderModels();
      queueFit();
    });

    $("models-confirm-go").addEventListener("click", commitModelRemoval);

    $("models-family").addEventListener("change", (event) => {
      app.familyFilter = event.target.value;
      renderModels();
      queueFit();
    });

    $("models-search").addEventListener("input", (event) => {
      app.modelQuery = event.target.value;
      renderModels();
      queueFit();
    });

    $("scan-btn").addEventListener("click", guard(async () => {
      await startRun("scan", "/scan");
    }));

    $("reset-arm").addEventListener("click", () => {
      $("reset-idle").hidden = true;
      $("reset-confirm").hidden = false;
      queueFit();
    });

    $("reset-cancel").addEventListener("click", () => {
      $("reset-confirm").hidden = true;
      $("reset-idle").hidden = false;
      queueFit();
    });

    $("reset-go").addEventListener("click", resetBrowserSettings);
  };

  const start = () => {
    if (window.frameElement) document.documentElement.dataset.framed = "true";

    new MutationObserver(queueFit).observe(document.body, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ["hidden"],
    });
    document.addEventListener("toggle", queueFit, true);
    window.addEventListener("resize", queueFit);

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
    whenShown(() => {
      for (const key of ["backend", "serve", "tela", "llm", "gemini", "hf", "projects", "jobs", "session"]) loadSection(key);
      scheduleJobsPoll(2000);
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopJobsPoll();
      else scheduleJobsPoll(2000);
    });

    bind();
    renderHeroAndTiles();
    for (const key of Object.keys(sections)) loadSection(key);
    queueFit();
  };

  start();
})();
