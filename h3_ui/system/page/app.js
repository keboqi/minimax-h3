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
  ];
  const KIND_LABELS = Object.fromEntries(PROJECT_KINDS.filter(([kind]) => kind !== "all"));
  const CONFLICT_MODES = [
    ["rename", "Transfer as a copy"],
    ["skip", "Skip existing"],
    ["overwrite", "Overwrite existing"],
  ];
  const STORYBOARD_TAKES_MODES = [
    ["all", "All takes"],
    ["in_use", "Takes in use only"],
    ["none", "Without takes"],
  ];
  const STORYBOARD_TAKES_NOTES = {
    in_use: "Transfers only each scene's active take, skipping alternate takes and version history. Re-importing back with Overwrite preserves existing local takes.",
    none: "Skips take videos while keeping scene states (Done / Out of date) and continuation latents needed by pending flow scenes. Generate outdated scenes, then re-import back with Overwrite to merge them in.",
  };
  const PRESENCE_FILTERS = [
    ["all", "All"],
    ["local", "Present locally"],
    ["ondemand", "Downloads when used"],
  ];
  const ENGINE_FILTERS = [
    ["all", "All"],
    ["video", "Video"],
    ["image", "Image"],
    ["audio", "Audio / Music"],
    ["production", "Production"],
  ];

  const app = {
    tab: "runtime",
    backend: null,
    drama3: null,
    breeze: null,
    drama3Error: null,
    geminiKey: null,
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
    remoteServerApp: "",
    remoteLoadedUrl: "",
    remoteProjects: [],
    remoteKind: "all",
    remoteSelected: new Set(),
    transferDirection: "pull",
    conflict: "rename",
    storyboardTakes: "all",
    models: null,
    presenceFilter: "all",
    familyFilter: "all",
    modelQuery: "",
    engines: [],
    engineFilter: "all",
    runs: {},
    startingRuns: new Set(),
    dismissedTransferRunId: null,
    polling: false,
  };

  // Frame height & parent theme sync -------------------------------------------
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    const height = Math.max(760, document.body.scrollHeight + 24);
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
  const applyTheme = () => {
    let dark = matchMedia("(prefers-color-scheme: dark)").matches;
    try {
      if (window.parent !== window) dark = window.parent.document.body.classList.contains("dark");
    } catch { /* Framed by another origin. */ }
    document.documentElement.dataset.theme = dark ? "dark" : "light";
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

  const visibleRemoteProjects = () => (
    app.remoteKind === "all"
      ? app.remoteProjects
      : app.remoteProjects.filter((rp) => rp.kind === app.remoteKind)
  );

  const renderHeroAndTiles = () => {
    const b = app.backend || {};
    const d = app.drama3 || {};
    const m = app.models || {};
    const pCount = app.projects?.projects.length;

    // Header pill & ComfyUI actions
    const pill = $("header-status");
    pill.className = b.mode === "studio" ? "pill" : b.mode === "workshop" ? "pill warn" : "pill muted-pill";
    if (b.mode === "attention") pill.className = "pill fail";
    pill.textContent = b.mode === "studio" && b.gpu ? `${b.status_label} · ${b.gpu}` : (b.status_label || "System");

    $("open-comfy-link").hidden = !b.can_open_comfyui;
    $("open-comfy-disabled").hidden = Boolean(b.can_open_comfyui);

    // Tile 1: Runtime
    const rVal = $("tile-runtime-val");
    rVal.textContent = b.mode === "studio" ? "Connected" : b.mode === "workshop" ? "CPU Workshop" : b.mode ? "Unavailable" : "—";
    rVal.className = b.mode === "studio" ? "ink" : b.mode === "workshop" ? "warn" : b.mode ? "fail" : "";
    $("tile-runtime-sub").textContent = b.mode === "studio"
      ? (b.gpu || "GPU worker ready")
      : b.mode === "workshop"
        ? "No GPU backend"
        : b.mode ? "Backend check failed" : "";

    // Tile 2: VRAM
    const vram = b.vram;
    if (b.mode === "studio" && vram && vram.used_gib !== null) {
      $("tile-vram-val").textContent = `${vram.used_gib.toFixed(1)} / ${vram.total_gib.toFixed(1)} GiB used`;
      $("tile-vram-track").hidden = false;
      $("tile-vram-bar").style.width = `${Math.min(100, Math.max(0, vram.used_pct || 0))}%`;
      $("tile-vram-sub").textContent = `${vram.free_gib.toFixed(1)} GiB free`;
    } else if (b.mode === "studio" && vram) {
      $("tile-vram-val").textContent = `${vram.total_gib.toFixed(1)} GiB total`;
      $("tile-vram-track").hidden = true;
      $("tile-vram-sub").textContent = "Usage unavailable";
    } else {
      $("tile-vram-val").textContent = b.mode === "workshop" ? "Disabled" : "—";
      $("tile-vram-track").hidden = true;
      $("tile-vram-sub").textContent = b.mode === "workshop" ? "CPU mode active" : b.mode ? "VRAM stats unavailable" : "";
    }

    // Tile 3: Drama 3 serving
    $("tile-drama-val").textContent = d.backend_label || "—";
    $("tile-drama-sub").textContent = [
      d.model_label,
      d.show_comfy_experts ? `experts ${d.comfy_experts}` : "",
    ].filter(Boolean).join(" · ");

    // Tile 4: Local readiness
    $("tile-ready-val").textContent = app.models ? `${m.present_count} / ${m.total_count} local` : "—";
    $("tile-ready-sub").textContent = [
      pCount === undefined ? "" : `${pCount} saved project${pCount === 1 ? "" : "s"}`,
      app.models ? `${m.missing_count} on demand` : "",
    ].filter(Boolean).join(" · ");

    // Tab counts
    $("tab-projects-count").hidden = !app.projects;
    $("tab-projects-count").textContent = pCount ?? "";
    $("tab-models-count").hidden = !app.models;
    $("tab-models-count").textContent = app.models ? `${m.present_count}/${m.total_count}` : "";
  };

  const refreshBreezeFields = () => {
    const backend = $("breeze-backend").value;
    $("breeze-model-wrap").hidden = backend !== "comfyui";
    $("breeze-omni-wrap").hidden = backend === "comfyui";
    $("breeze-omni-url").required = backend === "sglang_omni";
  };

  const renderBreezeSettings = () => {
    const b = app.breeze;
    $("breeze-serving-form").hidden = !b;
    if (!b) return;
    for (const [id, choices, value] of [
      ["breeze-backend", b.backends, b.backend],
      ["breeze-model", b.comfy_models, b.comfy_model],
    ]) {
      $(id).replaceChildren(...choices.map(({key, label}) => h("option", {value: key, text: label})));
      $(id).value = value;
    }
    $("breeze-omni-url").value = b.omni_url;
    $("breeze-omni-port").value = b.omni_port;
    $("breeze-sleep").value = b.sleep_mode;
    refreshBreezeFields();
  };

  const renderUnload = () => {
    const unloadRun = app.runs.unload;
    const unloading = app.startingRuns.has("unload") || Boolean(unloadRun?.active);
    $("unload-btn").disabled = !app.backend?.can_unload_vram || unloading;
    $("unload-btn").textContent = unloading ? "Unloading models…" : "Unload all models / free VRAM";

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
        h("p", {class: "small", text: "ComfyUI, SGLang-Omni and GPU workers are disabled. All UI pages, Media library, Models manager (on Modal), prompt writers, project editing and GPT Image API remain available."})));
    } else {
      banner.replaceChildren(h("div", {class: "callout fail", role: "alert"},
        h("strong", {text: "Backend needs attention"}),
        h("p", {class: "mono small", text: b.message || "Backend unavailable."})));
    }

    // Capabilities grid
    $("runtime-caps").replaceChildren(...(b.capabilities || []).map((cap) =>
      h("div", {class: "cap-item"},
        h("dt", {text: cap.label}),
        h("dd", {text: cap.value}))));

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
        onclick: () => saveDrama3(opt.id, d.model, d.comfy_experts),
      },
      h("div", {class: "card-radio-head"},
        h("strong", {text: opt.id === "sglang" ? "SGLang-Omni" : "ComfyUI"}),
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

  const renderGemini = () => {
    const gk = app.geminiKey;
    $("gemini-key-form").hidden = false;
    const gPill = $("gemini-key-pill");
    if (gk.session_set) {
      gPill.className = "pill";
      gPill.textContent = `Session key active · ${gk.masked}`;
    } else if (gk.env_set) {
      gPill.className = "pill muted-pill";
      gPill.textContent = "Using server GEMINI_API_KEY";
    } else {
      gPill.className = "pill warn";
      gPill.textContent = "Not configured";
    }
    $("gemini-key-clear").hidden = !gk.session_set;
  };

  const visibleLocalProjects = () => {
    const q = app.localQuery.trim().toLowerCase();
    return (app.projects?.projects || []).filter((item) => {
      if (app.localKind !== "all" && item.kind !== app.localKind) return false;
      if (q && !String(item.name || "").toLowerCase().includes(q)
          && !String(item.summary || "").toLowerCase().includes(q)) return false;
      return true;
    });
  };

  const selectedLocalProjects = () => (app.projects?.projects || [])
    .filter((item) => app.localSelected.has(projectKey(item)));

  const selectedRemoteProjects = () => app.remoteProjects
    .filter((item) => app.remoteSelected.has(projectKey(item)));

  const syncSelectionWithProjects = () => {
    const valid = new Set((app.projects?.projects || []).map(projectKey));
    app.localSelected = new Set([...app.localSelected].filter((key) => valid.has(key)));
    if (!app.localSelected.size) app.confirmBatchClear = false;
  };

  const renderBatchControls = (visible) => {
    const selectedCount = app.localSelected.size;
    const allVisibleSelected = visible.length > 0 && visible.every((item) => app.localSelected.has(projectKey(item)));
    $("local-selection-banner").textContent = selectedCount
      ? `${selectedCount} project(s) selected.`
      : "Select local projects to push or clear history takes.";
    const selectAllBtn = $("local-select-all");
    selectAllBtn.textContent = allVisibleSelected ? "Unselect visible" : "Select visible";
    selectAllBtn.disabled = !visible.length || app.localClearing;
    const clearSelBtn = $("local-clear-selection");
    clearSelBtn.hidden = selectedCount === 0;
    clearSelBtn.disabled = app.localClearing;
    const batchBtn = $("local-batch-clear-btn");
    batchBtn.disabled = selectedCount === 0 || app.localClearing;
    batchBtn.textContent = app.localClearing ? "Clearing takes…" : (selectedCount ? `Clear history takes (${selectedCount})` : "Clear history takes");

    const confirmBox = $("local-batch-confirm");
    confirmBox.hidden = !app.confirmBatchClear || selectedCount === 0;
    if (!confirmBox.hidden) {
      $("local-batch-confirm-text").textContent =
        `Clear history takes for ${selectedCount} selected project(s)? Only the take(s) currently in use and published Media outputs are kept.`;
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
        return h("div", {class: failed ? "project-item danger" : "project-item"},
          h("div", {class: "row between"},
            h("div", {class: "row tight"},
              h("span", {class: "pill", text: row.kind_label || KIND_LABELS[row.kind] || row.kind || "Project"}),
              h("strong", {text: row.name || row.id || ""})),
            h("span", {class: failed ? "small fail-text" : "small muted", text: row.message || row.error || ""})));
      }));
    }
  };

  const renderLocalProjects = () => {
    syncSelectionWithProjects();
    $("projects-content").hidden = false;
    renderTransferOptions();
    const counts = app.projects?.counts || {};
    $("local-kind-filters").replaceChildren(...PROJECT_KINDS.map(([kind, label]) => {
      const count = counts[kind] ?? 0;
      const pressed = app.localKind === kind;
      return h("button", {
        type: "button",
        "aria-pressed": String(pressed),
        onclick: () => { app.localKind = kind; renderLocalProjects(); queueFit(); },
      }, label, " ", h("span", {class: "count mono", text: String(count)}));
    }));

    const visible = visibleLocalProjects();
    renderBatchControls(visible);

    const listEl = $("local-projects-list");
    const renameInput = document.activeElement;
    const restoreRenameFocus = renameInput && renameInput === listEl.querySelector(".local-rename-input");
    $("local-projects-empty").hidden = visible.length > 0;
    listEl.replaceChildren(...visible.map((item) => {
      const key = projectKey(item);
      const selected = app.localSelected.has(key);
      const renaming = app.editingKey === key;
      const confirmingClear = app.confirmClearKey === key;
      const confirming = app.confirmDeleteKey === key;
      const cardClass = confirming
        ? "project-item danger"
        : (confirmingClear ? "project-item warn" : (selected ? "project-item selected" : "project-item"));

      const card = h("div", {class: cardClass},
        h("div", {class: "project-row"},
          h("div", {class: "row tight grow"},
            h("input", {
              type: "checkbox",
              class: "local-check-input",
              checked: selected,
              disabled: app.localClearing,
              "aria-label": `Select ${item.name || item.id}`,
              onchange: (event) => {
                if (event.target.checked) app.localSelected.add(key);
                else app.localSelected.delete(key);
                renderLocalProjects();
                queueFit();
              },
            }),
            h("div", {class: "stack-4 grow"},
              h("div", {class: "row tight"},
                h("span", {class: "pill", text: item.kind_label || item.kind}),
                h("strong", {text: item.name})),
              item.summary ? h("span", {class: "small muted", text: item.summary}) : null)),
          h("div", {class: "row tight"},
            h("button", {
              type: "button",
              class: "btn compact",
              disabled: app.localClearing,
              text: "Rename",
              onclick: () => {
                app.editingKey = key;
                app.confirmClearKey = null;
                app.confirmDeleteKey = null;
                app.renameDraft = item.name || "";
                renderLocalProjects();
                $("local-projects-list").querySelector(".local-rename-input")?.focus();
                queueFit();
              },
            }),
            h("button", {
              type: "button",
              class: "btn compact warn",
              disabled: app.localClearing,
              text: "Clear takes",
              onclick: () => {
                app.confirmClearKey = confirmingClear ? null : key;
                app.editingKey = null;
                app.confirmDeleteKey = null;
                renderLocalProjects();
                queueFit();
              },
            }),
            h("button", {
              type: "button",
              class: "btn compact danger",
              disabled: app.localClearing,
              text: "Remove",
              onclick: () => {
                app.confirmDeleteKey = key;
                app.confirmClearKey = null;
                app.editingKey = null;
                renderLocalProjects();
                queueFit();
              },
            }))));

      if (renaming) {
        const input = h("input", {
          type: "text",
          class: "field grow local-rename-input",
          value: app.renameDraft,
          "aria-label": "New project name",
          oninput: (event) => { app.renameDraft = event.target.value; },
          onkeydown: (event) => {
            if (event.key === "Enter") { event.preventDefault(); commitRename(item); }
            if (event.key === "Escape") { app.editingKey = null; renderLocalProjects(); queueFit(); }
          },
        });
        card.append(h("div", {class: "row tight line-above"},
          input,
          h("button", {type: "button", class: "btn compact primary", text: "Save name", onclick: () => commitRename(item)}),
          h("button", {type: "button", class: "btn compact", text: "Cancel", onclick: () => { app.editingKey = null; renderLocalProjects(); queueFit(); }})));
      }

      if (confirmingClear) {
        card.append(h("div", {class: "row between line-above", role: "alert"},
          h("span", {class: "small", text: `Clear history takes for "${item.name}"? Only the take(s) currently in use and published Media outputs are kept.`}),
          h("div", {class: "row tight"},
            h("button", {type: "button", class: "btn compact", disabled: app.localClearing, text: "Cancel", onclick: () => { app.confirmClearKey = null; renderLocalProjects(); queueFit(); }}),
            h("button", {type: "button", class: "btn compact solid-warn", disabled: app.localClearing, text: "Clear history takes", onclick: () => commitClearTakes(item)}))));
      }

      if (confirming) {
        card.append(h("div", {class: "row between line-above", role: "alert"},
          h("span", {class: "small", text: `Delete "${item.name}" permanently? Clips, cast, takes, and results will be removed.`}),
          h("div", {class: "row tight"},
            h("button", {type: "button", class: "btn compact", text: "Cancel", onclick: () => { app.confirmDeleteKey = null; renderLocalProjects(); queueFit(); }}),
            h("button", {type: "button", class: "btn compact solid-danger", text: "Remove permanently", onclick: () => commitDelete(item)}))));
      }
      return card;
    }));
    if (restoreRenameFocus) {
      const replacement = listEl.querySelector(".local-rename-input");
      if (replacement) {
        replacement.focus({preventScroll: true});
        replacement.setSelectionRange(renameInput.selectionStart, renameInput.selectionEnd, renameInput.selectionDirection);
      }
    }
  };

  const renderRemoteImport = () => {
    const hasLoaded = Boolean(app.remoteLoadedUrl);
    $("remote-idle").hidden = hasLoaded;
    $("remote-loaded").hidden = !hasLoaded;
    $("remote-load-btn").disabled = Boolean(app.remoteLoading || app.runs.import?.active);
    if (!hasLoaded) return;
    renderTransferOptions();
    if (app.transferDirection === "push") return;

    const groups = groupRemoteProjects(app.remoteProjects);
    if (app.remoteKind !== "all" && !groups.some((g) => g.kind === app.remoteKind)) {
      app.remoteKind = "all";
    }

    const total = app.remoteProjects.length;
    const selectedCount = app.remoteSelected.size;
    $("remote-server-banner").textContent =
      `Connected to ${app.remoteServerApp} · ${total} project${total === 1 ? "" : "s"}`
      + (selectedCount > 0 ? ` · ${selectedCount} selected` : "");

    const visibleItems = visibleRemoteProjects();
    const selectAllBtn = $("remote-select-all");
    selectAllBtn.textContent = app.remoteKind === "all" ? "Select all" : "Select shown";
    selectAllBtn.disabled = visibleItems.length === 0;
    $("remote-clear").disabled = selectedCount === 0;

    const filterEl = $("remote-kind-filters");
    filterEl.hidden = groups.length <= 1;
    if (groups.length > 1) {
      const filterButtons = [
        ["all", "All", total],
        ...groups.map((g) => [g.kind, g.label, g.items.length]),
      ];
      filterEl.replaceChildren(...filterButtons.map(([kind, label, itemCount]) =>
        h("button", {
          type: "button",
          "aria-pressed": String(app.remoteKind === kind),
          onclick: () => { app.remoteKind = kind; renderRemoteImport(); queueFit(); },
        }, label, " ", h("span", {class: "count mono", text: String(itemCount)}))));
    } else {
      filterEl.replaceChildren();
    }

    const visibleGroups = app.remoteKind === "all"
      ? groups
      : groups.filter((g) => g.kind === app.remoteKind);
    $("remote-projects-empty").hidden = visibleGroups.length > 0;

    const localProjects = app.projects?.projects || [];
    const localIds = new Set(localProjects.map((p) => `${p.kind}:${p.id}`));
    const localNames = new Set(
      localProjects.map((p) => `${p.kind}:${String(p.name || "").toLowerCase()}`),
    );
    $("remote-projects-list").replaceChildren(...visibleGroups.map((group) => {
      const groupKeys = group.items.map(projectKey);
      const selectedInGroup = groupKeys.filter((k) => app.remoteSelected.has(k)).length;
      const allGroupSelected = group.items.length > 0 && selectedInGroup === group.items.length;

      return h("section", {class: "remote-group", "data-kind": group.kind},
        h("div", {class: "remote-group-head"},
          h("div", {class: "row tight"},
            h("span", {class: "pill", text: group.label}),
            h("span", {
              class: "small muted mono",
              text: selectedInGroup > 0
                ? `${selectedInGroup}/${group.items.length} selected`
                : `${group.items.length} project${group.items.length === 1 ? "" : "s"}`,
            })),
          h("button", {
            type: "button",
            class: "btn compact remote-group-toggle",
            text: allGroupSelected ? "Clear" : "Select all",
            onclick: () => {
              if (allGroupSelected) {
                for (const k of groupKeys) app.remoteSelected.delete(k);
              } else {
                for (const k of groupKeys) app.remoteSelected.add(k);
              }
              renderRemoteImport();
              queueFit();
            },
          })),
        h("div", {class: "project-list"}, ...group.items.map((rp) => {
          const key = projectKey(rp);
          const checked = app.remoteSelected.has(key);
          const collides = localIds.has(`${rp.kind}:${rp.id}`)
            || localNames.has(`${rp.kind}:${String(rp.name || "").toLowerCase()}`);
          const matchBadge = collides
            ? (app.conflict === "overwrite" ? "Exists locally · incremental sync" : "Matches local")
            : "";
          return h("label", {class: checked ? "project-check selected" : "project-check"},
            h("input", {
              type: "checkbox",
              checked,
              onchange: (event) => {
                if (event.target.checked) app.remoteSelected.add(key);
                else app.remoteSelected.delete(key);
                renderRemoteImport();
                queueFit();
              },
            }),
            h("span", {class: "stack-4 grow"},
              h("span", {class: "row tight"},
                h("strong", {class: "project-check-title", text: rp.name}),
                matchBadge ? h("span", {class: app.conflict === "overwrite" ? "pill" : "pill warn", text: matchBadge}) : null),
              rp.summary ? h("span", {class: "small muted", text: rp.summary}) : null));
        })));
    }));

  };

  const renderTransferOptions = () => {
    if (!app.remoteLoadedUrl) return;
    const pushing = app.transferDirection === "push";
    const direction = $("transfer-direction");
    direction.hidden = !app.tailscalePeer;
    $("transfer-pull").setAttribute("aria-pressed", String(!pushing));
    $("transfer-push").setAttribute("aria-pressed", String(pushing));
    $("remote-pull-selection").hidden = pushing;

    const selected = pushing ? selectedLocalProjects() : selectedRemoteProjects();
    const hasStoryboard = selected.some((project) => project.kind === "storyboard");
    $("remote-storyboard-takes-wrap").hidden = !hasStoryboard;
    if (hasStoryboard) {
      seg($("remote-storyboard-takes"), STORYBOARD_TAKES_MODES.map(([mode, label]) => [label, mode]),
        app.storyboardTakes, (mode) => { app.storyboardTakes = mode; renderTransferOptions(); queueFit(); });
      const note = STORYBOARD_TAKES_NOTES[app.storyboardTakes] || "";
      $("storyboard-takes-note").hidden = !note;
      $("storyboard-takes-note").textContent = note;
    }

    seg($("remote-conflict"), CONFLICT_MODES.map(([mode, label]) => [label, mode]),
      app.conflict, (mode) => { app.conflict = mode; renderRemoteImport(); queueFit(); });

    const overwriteWarning = $("overwrite-warning");
    overwriteWarning.hidden = app.conflict !== "overwrite";
    overwriteWarning.textContent = app.tailscalePeer
      ? "Pull and push reuse unchanged files when supported by the destination. Overwrite replaces the matching project."
      : "Incremental sync downloads changed or new files and reuses unchanged local media.";

    $("transfer-destination").textContent = pushing
      ? `Destination: ${app.remoteServerApp}. Select projects in the local list.`
      : "Destination: This server.";
    $("remote-import-btn").hidden = pushing;
    $("remote-push-btn").hidden = !pushing;
    renderTransferActions();
  };

  const renderTransferActions = () => {
    const busy = Boolean(app.remoteLoading || app.startingRuns.has("import") || app.runs.import?.active);
    $("remote-load-btn").disabled = busy;
    $("transfer-pull").disabled = busy;
    $("transfer-push").disabled = busy;
    for (const [id, count, verb, emptyLabel] of [
      ["remote-import-btn", app.remoteSelected.size, "Import", "Select projects to import"],
      ["remote-push-btn", app.localSelected.size, "Push", "Select local projects to push"],
    ]) {
      const button = $(id);
      button.disabled = busy || count === 0;
      button.textContent = count ? `${verb} ${count} project${count === 1 ? "" : "s"}` : emptyLabel;
    }
  };

  const TRANSFER_TERMINAL_STATES = new Set(["done", "up_to_date", "skipped", "cancelled", "failed"]);

  const abortTransfer = guard(async (payload) => {
    const before = {...app.runs};
    const data = await post("/projects/import/cancel", payload);
    if (data?.runs) takeRuns(data.runs, before);
  });

  const transferPhaseClass = (state) => {
    if (state === "failed") return "pill fail transfer-phase";
    if (state === "active" || state === "done") return "pill transfer-phase";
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
      onclick: () => abortTransfer({all: true}),
    });
    const dismissBtn = h("button", {
      type: "button",
      class: "btn compact transfer-dismiss",
      "data-role": "dismiss",
      text: "Dismiss",
      hidden: true,
      onclick: () => {
        app.dismissedTransferRunId = runId;
        renderTransferRun(app.runs.import);
        queueFit();
      },
    });
    const listEl = h("div", {class: "transfer-items", "data-role": "items"}, ...items.map((item, idx) =>
      h("div", {class: transferItemClass(item.state), "data-index": String(idx)},
        h("div", {class: "transfer-item-head"},
          h("div", {class: "transfer-item-left"},
            h("span", {class: "transfer-dot", "aria-hidden": "true"}),
            h("span", {class: "pill transfer-kind", "data-role": "kind", text: item.kind_label || KIND_LABELS[item.kind] || item.kind || "Project"}),
            h("strong", {class: "transfer-item-name", "data-role": "name", text: item.name || item.id || ""})),
          h("div", {class: "row tight"},
            h("span", {class: transferPhaseClass(item.state), "data-role": "phase", text: item.phase || "Queued"}),
            h("button", {
              type: "button",
              class: "btn compact danger transfer-abort-item",
              "data-role": "abort-item",
              text: "Abort",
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
        h("strong", {class: "transfer-title", "data-role": "title"}),
        h("div", {class: "row tight"},
          h("span", {class: "mono small ink", "data-role": "pct"}),
          abortAllBtn,
          dismissBtn)),
      h("div", {class: "transfer-overall", "data-role": "overall"},
        h("div", {class: "bar-track lg"}, h("div", {class: "bar-fill", "data-role": "overall-fill"})),
        h("span", {class: "transfer-sub", "data-role": "sub", hidden: true})),
      listEl);
  };

  const renderTransferRun = (previous) => {
    const importRun = app.runs.import;
    renderTransferActions();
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
      ? `${verb} ${total} project${total === 1 ? "" : "s"}`
      : (importRun.error || importRun.message || `Transfer finished (${total} processed)`);
    const titleEl = prog.querySelector('[data-role="title"]');
    if (titleEl.textContent !== titleText) titleEl.textContent = titleText;

    const overallPct = Number.isFinite(importRun.progress)
      ? Math.round(Math.min(1, Math.max(0, importRun.progress)) * 100)
      : (active ? 0 : 100);
    const pctEl = prog.querySelector('[data-role="pct"]');
    pctEl.hidden = !active;
    if (active) {
      const pctText = total > 1 ? `${doneCount}/${total} done · ${overallPct}%` : `${overallPct}%`;
      if (pctEl.textContent !== pctText) pctEl.textContent = pctText;
    }

    const abortAllBtn = prog.querySelector('[data-role="abort-all"]');
    abortAllBtn.hidden = !active;
    if (active) {
      const abortingAll = String(importRun.status || "").startsWith("Aborting");
      abortAllBtn.disabled = abortingAll;
      abortAllBtn.textContent = abortingAll ? "Aborting…" : (total > 1 ? "Abort all" : "Abort");
    }
    prog.querySelector('[data-role="dismiss"]').hidden = active;

    const overallWrap = prog.querySelector('[data-role="overall"]');
    overallWrap.hidden = !active && Boolean(importRun.error);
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

  const renderModels = () => {
    const m = app.models;
    $("models-content").hidden = false;
    $("models-summary-pill").textContent = `${m.present_count ?? 0} present locally · ${m.missing_count ?? 0} downloads when used`;

    $("models-presence-filters").replaceChildren(...PRESENCE_FILTERS.map(([id, label]) =>
      h("button", {
        type: "button",
        "aria-pressed": String(app.presenceFilter === id),
        onclick: () => { app.presenceFilter = id; renderModels(); queueFit(); },
      }, label)));

    const familySel = $("models-family");
    familySel.replaceChildren(
      h("option", {value: "all", text: "All families"}),
      ...(m.families || []).map((f) => h("option", {value: f, text: f})));
    familySel.value = app.familyFilter;

    const q = app.modelQuery.trim().toLowerCase();
    const visibleModels = (m.items || []).filter((item) => {
      if (app.presenceFilter === "local" && !item.present) return false;
      if (app.presenceFilter === "ondemand" && item.present) return false;
      if (app.familyFilter !== "all" && item.family !== app.familyFilter) return false;
      if (q && !item.key.toLowerCase().includes(q)
          && !item.path.toLowerCase().includes(q)
          && !item.family.toLowerCase().includes(q)) return false;
      return true;
    });

    $("models-shown-count").textContent = `Showing ${visibleModels.length} of ${m.total_count ?? 0}`;
    $("models-tbody").replaceChildren(...visibleModels.map((item) =>
      h("tr", {},
        h("td", {class: "mono", text: item.key}),
        h("td", {class: "muted", text: item.family}),
        h("td", {class: "mono path", text: item.path}),
        h("td", {},
          h("span", {class: item.present ? "pill" : "pill warn"},
            h("span", {class: "dot", "aria-hidden": "true"}),
            item.present ? "Present locally" : "Downloads when used")))));

  };

  const renderEngines = () => {
    const engines = app.engines;
    $("engines-grid").hidden = false;
    $("engines-heading").textContent = `Engine capabilities (${engines.length})`;
    $("engine-task-filters").replaceChildren(...ENGINE_FILTERS.map(([group, label]) =>
      h("button", {
        type: "button",
        "aria-pressed": String(app.engineFilter === group),
        onclick: () => { app.engineFilter = group; renderEngines(); queueFit(); },
      }, group === "all" ? `All ${engines.length}` : label)));

    const visibleEngines = engines.filter((eng) => {
      if (app.engineFilter === "all") return true;
      if (app.engineFilter === "image") return eng.tasks.includes("Image");
      if (app.engineFilter === "video") return eng.tasks.includes("Video");
      return eng.group === app.engineFilter;
    });
    $("engines-grid").replaceChildren(...visibleEngines.map((eng) =>
      h("article", {class: "engine-card"},
        h("div", {class: "engine-head"},
          h("strong", {text: eng.label}),
          h("span", {class: "pill", text: eng.tasks_display})),
        h("p", {class: "small muted", text: eng.description}))));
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

  const switchTab = (tabId) => {
    app.tab = tabId;
    for (const button of $("section-tabs").querySelectorAll("button[data-tab]")) {
      button.setAttribute("aria-selected", String(button.dataset.tab === tabId));
    }
    for (const id of ["runtime", "projects", "models", "maintenance"]) {
      $(`panel-${id}`).hidden = id !== tabId;
    }
    if (tabId === "projects" && app.tailscaleEnabled && !app.tailscaleDiscovered) discoverWorkshop();
    queueFit();
  };

  const loadTransferProjects = async (payload, peer = null) => {
    if (app.remoteLoading) return;
    app.remoteLoading = true;
    renderRemoteImport();
    try {
      const data = await post("/projects/remote", payload);
      app.tailscalePeer = peer;
      app.remoteLoadedUrl = peer || payload.url;
      app.remoteServerApp = peer ? `${$("tailscale-peer").selectedOptions[0]?.textContent || "Workshop"} (Tailscale)`
        : data.app || "remote server";
      app.remoteProjects = data.projects || [];
      app.remoteKind = "all";
      app.remoteSelected = new Set();
      app.transferDirection = "pull";
      toast(`Loaded ${app.remoteProjects.length} project(s) from ${app.remoteServerApp}.`);
    } finally {
      $("tailscale-peer").value = app.tailscalePeer || "";
      app.remoteLoading = false;
      renderRemoteImport();
      queueFit();
    }
  };

  const discoverWorkshop = async () => {
    app.tailscaleDiscovered = true;
    const select = $("tailscale-peer");
    const status = $("tailscale-status");
    $("tailscale-refresh").disabled = true;
    select.disabled = true;
    status.textContent = "Looking for Workshop on Tailscale…";
    try {
      const {peers} = await request("GET", "/projects/tailscale");
      app.tailscalePeers = peers;
      select.replaceChildren(h("option", {value: "", text: "Select a Workshop"}),
        ...peers.map((peer) => {
          const linkNote = peer.direct
            ? " · Direct P2P"
            : (peer.relay ? ` · Relayed (${peer.relay.toUpperCase()})` : "");
          return h("option", {value: peer.id, text: `${peer.name}${linkNote}`});
        }));
      select.disabled = !peers.length;
      select.value = app.tailscalePeer || "";
      const activePeer = peers.find((peer) => peer.id === select.value) || (peers.length === 1 ? peers[0] : null);
      status.textContent = !peers.length
        ? "No tagged Workshop is online."
        : (activePeer && !activePeer.direct && activePeer.relay
          ? `Connected via Tailscale DERP relay (${activePeer.relay.toUpperCase()}) — direct P2P UDP not established yet.`
          : "");
      if (peers.length === 1 && !app.remoteLoadedUrl) {
        select.value = peers[0].id;
        await loadTransferProjects({peer_id: select.value}, select.value);
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      $("tailscale-refresh").disabled = false;
      queueFit();
    }
  };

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
    toast(data.outcome?.message || "Project renamed.");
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
    toast(data.outcome?.message || "Project removed.");
  });

  const refreshTransferDestination = guard(async (peerId) => {
    if (!peerId || app.tailscalePeer !== peerId || app.remoteLoading) return;
    const data = await post("/projects/remote", {peer_id: peerId});
    if (app.tailscalePeer !== peerId || app.remoteLoading) return;
    app.remoteProjects = data.projects || [];
    const keys = new Set(app.remoteProjects.map(projectKey));
    app.remoteSelected = new Set([...app.remoteSelected].filter((key) => keys.has(key)));
    renderRemoteImport();
    queueFit();
  });

  const runRenderers = {unload: renderUnload, import: renderTransferRun, scan: renderMaintenance};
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
      if (kind === "unload") reloadSection("backend");
      if (kind === "import") {
        if (run.direction === "push") refreshTransferDestination(run.peer_id);
        else reloadSection("projects");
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
    drama3: ["Drama 3 settings", "/drama3", (data) => {
      app.drama3 = data.drama3;
      renderDrama3();
    }],
    breeze: ["Breeze-TTS-2 settings", "/breeze", (data) => {
      app.breeze = data.breeze_tts2;
      renderBreezeSettings();
    }],
    gemini: ["Gemini key status", "/gemini-key", (data) => {
      app.geminiKey = data.gemini_key;
      renderGemini();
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
    engines: ["engine capabilities", "/engines", (data) => {
      app.engines = data.engines;
      renderEngines();
    }],
    session: ["transfer discovery and operation status", "/session", (data, before) => {
      takeRuns(data.runs, before);
      app.tailscaleEnabled = Boolean(data.tailscale_projects);
      $("tailscale-projects").hidden = !app.tailscaleEnabled;
      if (app.tab === "projects" && app.tailscaleEnabled && !app.tailscaleDiscovered) discoverWorkshop();
    }],
  };

  const pendingSections = new Map();
  const refreshButtons = {backend: "refresh-backend", projects: "projects-refresh", models: "models-refresh"};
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
    const clearStorage = (storage) => {
      try {
        if (!storage) return;
        Object.keys(storage)
          .filter((key) => key.startsWith("minimax-h3:"))
          .forEach((key) => storage.removeItem(key));
      } catch { /* Ignore storage access errors. */ }
    };
    clearStorage(window.localStorage);
    try {
      if (window.parent && window.parent !== window) clearStorage(window.parent.localStorage);
    } catch { /* Framed by another origin. */ }
    try {
      (window.top || window.parent || window).location.reload();
    } catch {
      window.location.reload();
    }
  };

  const bind = () => {
    $("section-tabs").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-tab]");
      if (button) switchTab(button.dataset.tab);
    });

    $("refresh-backend").addEventListener("click", async () => {
      if (await loadSection("backend")) toast("Backend telemetry refreshed.");
    });

    $("unload-btn").addEventListener("click", guard(async () => {
      await startRun("unload", "/unload");
    }));

    $("drama3-model").addEventListener("change", (event) => {
      const d = app.drama3 || {};
      saveDrama3(d.backend, event.target.value, d.comfy_experts);
    });

    $("breeze-backend").addEventListener("change", refreshBreezeFields);
    $("breeze-serving-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      Object.assign(app.breeze, await post("/breeze", {
        backend: $("breeze-backend").value,
        comfy_model: $("breeze-model").value,
        omni_url: $("breeze-omni-url").value.trim(),
        omni_port: Number($("breeze-omni-port").value),
        sleep_mode: $("breeze-sleep").value,
      }));
      renderBreezeSettings();
      toast("Breeze serving settings saved.");
    }));

    $("gemini-key-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const input = $("gemini-key-input");
      const raw = input.value.trim();
      const data = await post("/gemini-key", {api_key: raw});
      input.value = "";
      app.geminiKey = data.gemini_key;
      renderGemini();
      toast(data.message);
    }));

    $("gemini-key-clear").addEventListener("click", guard(async () => {
      const data = await request("DELETE", "/gemini-key");
      $("gemini-key-input").value = "";
      app.geminiKey = data.gemini_key;
      renderGemini();
      toast(data.message);
    }));

    $("projects-refresh").addEventListener("click", async () => {
      if (await loadSection("projects")) toast(`Showing ${app.projects.projects.length} local project(s).`);
    });

    $("local-search").addEventListener("input", (event) => {
      app.localQuery = event.target.value;
      renderLocalProjects();
      queueFit();
    });

    $("local-select-all").addEventListener("click", () => {
      const visible = visibleLocalProjects();
      const allSelected = visible.length > 0 && visible.every((item) => app.localSelected.has(projectKey(item)));
      for (const item of visible) {
        const key = projectKey(item);
        if (allSelected) app.localSelected.delete(key);
        else app.localSelected.add(key);
      }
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
      app.confirmClearKey = null;
      app.confirmDeleteKey = null;
      renderLocalProjects();
      queueFit();
    });

    $("local-batch-confirm-cancel").addEventListener("click", () => {
      app.confirmBatchClear = false;
      renderLocalProjects();
      queueFit();
    });

    $("local-batch-confirm-go").addEventListener("click", commitBatchClearTakes);

    $("remote-load-form").addEventListener("submit", guard(async (event) => {
      event.preventDefault();
      const url = $("remote-url").value.trim();
      await loadTransferProjects({
        url,
        modal_key: $("modal-key").value,
        modal_secret: $("modal-secret").value,
      });
    }));

    $("tailscale-refresh").addEventListener("click", discoverWorkshop);
    $("tailscale-peer").addEventListener("change", guard(async (event) => {
      const peer = event.target.value;
      if (peer) await loadTransferProjects({peer_id: peer}, peer);
      else if (app.tailscalePeer) {
        app.tailscalePeer = null;
        app.remoteLoadedUrl = "";
        renderRemoteImport();
        queueFit();
      }
    }));

    $("remote-select-all").addEventListener("click", () => {
      for (const rp of visibleRemoteProjects()) app.remoteSelected.add(projectKey(rp));
      renderRemoteImport();
      queueFit();
    });

    $("remote-clear").addEventListener("click", () => {
      app.remoteSelected = new Set();
      renderRemoteImport();
      queueFit();
    });

    for (const direction of ["pull", "push"]) {
      $(`transfer-${direction}`).addEventListener("click", () => {
        app.transferDirection = direction;
        renderRemoteImport();
        queueFit();
      });
    }

    $("remote-import-btn").addEventListener("click", guard(async () => {
      const items = selectedRemoteProjects()
        .map((rp) => ({kind: rp.kind, id: rp.id, name: rp.name || ""}));
      await startRun("import", "/projects/import", {
        url: app.tailscalePeer ? "" : app.remoteLoadedUrl,
        peer_id: app.tailscalePeer,
        items,
        conflict: app.conflict,
        storyboard_takes: app.storyboardTakes,
        modal_key: $("modal-key").value,
        modal_secret: $("modal-secret").value,
      });
    }));

    $("remote-push-btn").addEventListener("click", guard(async () => {
      const items = selectedLocalProjects();
      if (!items.length || !app.tailscalePeer) return;
      if (app.conflict === "overwrite" && !window.confirm(`Overwrite matching projects on ${app.remoteServerApp}?`)) return;
      await startRun("import", "/projects/import", {
        peer_id: app.tailscalePeer, direction: "push", items,
        conflict: app.conflict, storyboard_takes: app.storyboardTakes,
      });
    }));

    $("models-refresh").addEventListener("click", async () => {
      if (await loadSection("models", "/models?refresh=1")) {
        toast(`Local model presence refreshed (${app.models.present_count}/${app.models.total_count} local).`);
      }
    });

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
    applyTheme();
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    try {
      new MutationObserver(applyTheme).observe(window.parent.document.body, {
        attributes: true,
        attributeFilter: ["class"],
      });
    } catch { /* Framed by another origin. */ }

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
      for (const key of ["backend", "gemini", "projects", "session"]) loadSection(key);
    });

    bind();
    renderHeroAndTiles();
    for (const key of Object.keys(sections)) loadSection(key);
    queueFit();
  };

  start();
})();
