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
  const NOUN = {Video: "video", Image: "image", Audio: "audio"};
  const PAIR_EMPTY = "Choose two images or two videos in the library to compare them side by side.";

  const app = {
    boot: null, mode: "Video", query: "", favorite: false, engine: "", sort: "newest", limit: 48,
    counts: {Video: 0, Image: 0, Audio: 0}, view: "browse", compareZoom: "fit", diffOnly: false,
    items: [], selected: null, item: null, tab: "details", stage: "audio", batch: null,
    pair: {kind: null, a: null, b: null}, pairMessage: null,
    runs: {}, seen: {}, baselined: false, polling: false, results: null,
  };

  // Helpers -------------------------------------------------------------------
  const hasActiveFilters = () => Boolean(app.query || app.favorite || app.engine);

  const parseCardMeta = (item) => {
    const rawParts = String(item.caption || "").split(" · ").map((part) => part.trim()).filter(Boolean);
    const engine = item.engine || rawParts[0] || app.mode;
    const rest = rawParts.filter((part, index) => part !== item.name && !(index === 0 && part === engine));
    return {engine, meta: rest.join(" · ") || item.caption || app.mode};
  };

  const syncFilterChrome = () => {
    const active = hasActiveFilters();
    $("reset-filters").hidden = !active;
    $("empty-reset").hidden = !active;
    $("query-clear").hidden = !$("query").value;
    $("favorite-only").setAttribute("aria-pressed", String(app.favorite));
  };

  const syncWorkspaceChrome = () => {
    const enhanceAvailable = Boolean(app.boot?.enhance.on && app.boot?.enhance.methods[app.mode]?.length);
    if (app.view === "batch" && !enhanceAvailable) {
      app.view = "browse";
      app.batch = null;
    }
    const isCompare = app.view === "compare";
    const isBatch = app.view === "batch";
    $("mode-browse").setAttribute("aria-pressed", String(app.view === "browse"));
    $("mode-compare").setAttribute("aria-pressed", String(isCompare));
    $("mode-batch").hidden = !enhanceAvailable;
    $("mode-batch").setAttribute("aria-pressed", String(isBatch));
    const pairCount = (app.pair.a ? 1 : 0) + (app.pair.b ? 1 : 0);
    $("compare-mode-count").textContent = `${pairCount}/2`;
    $("batch-mode-count").hidden = !app.batch?.size;
    $("batch-mode-count").textContent = String(app.batch?.size ?? 0);

    $("tray").hidden = !isCompare;
    $("browse-workarea").hidden = isCompare;
    const hasPair = Boolean(app.pair.a || app.pair.b);
    $("compare-dock").hidden = isCompare || isBatch || !hasPair;
    $("mobile-bar").hidden = isCompare || isBatch || !app.item || hasPair;
    if (app.item) $("mobile-selected-name").textContent = app.item.name;
  };

  const setWorkspaceView = (nextView) => {
    if (nextView === "batch") {
      if (!app.boot?.enhance.on || !app.boot?.enhance.methods[app.mode]?.length) return;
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
    const total = Object.values(app.counts).reduce((sum, count) => sum + Number(count || 0), 0);
    $("total-summary").textContent = `${total.toLocaleString("en")} indexed output${total === 1 ? "" : "s"}`;
    $("kinds").replaceChildren(...app.boot.kinds.map((kind) => h("button", {
      type: "button", "aria-pressed": String(kind === app.mode), onclick: () => switchMode(kind),
    }, kind, " ", h("span", {class: "count", text: String(app.counts[kind] ?? 0)}))));
    const kindCount = app.counts[app.mode] ?? 0;
    $("empty-library").textContent = `Empty ${NOUN[app.mode]} library (${kindCount})…`;
  };

  const renderEngines = (engines, engine) => {
    const select = $("engine");
    select.replaceChildren(h("option", {value: "", text: "All engines"}),
      ...engines.map((name) => h("option", {value: name, text: name})));
    select.value = engine;
    app.engine = engine;
  };

  const toggleCardFavorite = guard(async (entry) => {
    const updated = await post("/annotate", {mode: app.mode, path: entry.path, favorite: !entry.favorite});
    entry.favorite = updated.favorite;
    if (app.item?.path === entry.path) {
      app.item = updated;
      renderSelection();
    }
    for (const slot of ["a", "b"]) {
      if (app.pair[slot]?.path === entry.path) app.pair[slot].favorite = updated.favorite;
    }
    if (app.favorite && !updated.favorite) {
      await loadItems();
      return;
    }
    renderGrid();
    renderCompareDecisions();
  });

  const thumbCard = (item) => {
    const isA = app.pair.a?.path === item.path;
    const isB = app.pair.b?.path === item.path;
    const mark = isA ? "Slot A" : isB ? "Slot B" : "";
    const inBatch = Boolean(app.batch);
    const batchOrder = inBatch ? [...app.batch.keys()].indexOf(item.path) : -1;
    const isSelected = inBatch ? batchOrder >= 0 : item.path === app.selected;
    const {engine, meta} = parseCardMeta(item);

    const thumb = h("div", {class: "thumb"}, h("img", {src: item.thumb, alt: "", loading: "lazy"}));
    if (mark) thumb.append(h("span", {class: "mark", text: mark}));
    if (item.layered) thumb.append(h("span", {class: "feature-pill", text: "Layered"}));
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
        if (!app.batch) return select(item.path);
        if (app.batch.has(item.path)) app.batch.delete(item.path);
        else app.batch.set(item.path, item);
        renderGrid();
        renderBatch();
        renderMethod();
        syncWorkspaceChrome();
      },
    }, thumb, h("span", {class: "label"},
      h("span", {class: "name", text: item.name}),
      h("span", {class: "meta", text: meta})));

    const starButton = !inBatch && h("button", {
      type: "button",
      class: "card-star",
      "aria-pressed": String(Boolean(item.favorite)),
      "aria-label": `${item.favorite ? "Remove star from" : "Star"} ${item.name}`,
      title: item.favorite ? "Starred" : "Star output",
      innerHTML: STAR_SVG,
      onclick: (event) => {
        event.stopPropagation();
        toggleCardFavorite(item);
      },
    });

    const canCompare = !inBatch && app.mode !== "Audio";
    const footer = !inBatch && h("div", {class: "card-foot"},
      h("span", {class: "engine-chip", text: engine, title: engine}),
      canCompare && h("div", {class: "card-ab"},
        h("button", {
          type: "button", class: "ab-btn", "aria-pressed": String(isA),
          "aria-label": `Assign ${item.name} to compare slot A`, title: "Set as Compare Slot A", text: "A",
          onclick: (event) => { event.stopPropagation(); assignEntry("a", item); },
        }),
        h("button", {
          type: "button", class: "ab-btn", "aria-pressed": String(isB),
          "aria-label": `Assign ${item.name} to compare slot B`, title: "Set as Compare Slot B", text: "B",
          onclick: (event) => { event.stopPropagation(); assignEntry("b", item); },
        })));

    return h("article", {class: "card", "data-selected": String(isSelected)}, starButton, mainButton, footer);
  };

  const renderGrid = () => {
    $("grid").replaceChildren(...app.items.map(thumbCard));
    $("empty").hidden = app.items.length > 0;
    syncFilterChrome();
  };

  let listing = 0;
  const loadItems = async ({reset = false} = {}) => {
    if (reset) app.limit = app.boot.page_size;
    const ticket = ++listing;
    const found = await request("GET", `/items?${query({
      mode: app.mode, query: app.query, favorite: app.favorite, engine: app.engine, sort: app.sort, limit: app.limit,
    })}`);
    if (ticket !== listing) return;
    app.items = found.items;
    $("status").textContent = found.status;
    $("more").disabled = !found.more;
    renderKinds(found.counts);
    renderEngines(found.engines, found.engine);
    renderGrid();
    renderFilmstrip();
    if (app.selected && !found.items.some((item) => item.path === app.selected)) clearSelection();
    syncWorkspaceChrome();
  };

  const changeMode = (mode) => {
    if (mode !== app.mode) $("method").selectedIndex = -1;
    app.mode = mode;
    app.engine = "";
    app.view = "browse";
    app.batch = null;
    app.items = [];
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
  const clearSelection = () => {
    picking += 1;
    app.selected = null;
    app.item = null;
    hideConfirm();
    renderSelection();
    syncWorkspaceChrome();
  };

  let picking = 0;
  const select = guard(async (path, {mode = null} = {}) => {
    if (mode && mode !== app.mode) {
      changeMode(mode);
      await loadItems({reset: true});
    }
    app.selected = path;
    hideConfirm();
    renderGrid();
    const ticket = ++picking;
    const item = await request("GET", `/item?${query({mode: app.mode, path})}`);
    if (ticket !== picking) return;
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
    for (const media of document.querySelectorAll(".inspector video, .inspector audio")) media.pause();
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
    preview.replaceChildren();
    if (!dub && !showStage) {
      const node = item.mode === "Image" ? h("img", {alt: item.name})
        : item.mode === "Audio" ? h("audio", {controls: true, preload: "metadata"})
          : h("video", {controls: true, preload: "metadata", playsInline: true});
      node.src = item.url;
      preview.append(node);
    }
    const holder = $("views");
    holder.replaceChildren();
    const mount = (html, bind) => {
      if (!html) return;
      const box = h("div", {class: "view", innerHTML: html});
      holder.append(box);
      if (bind && app.results) bind(box);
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
    renderBatch();
    $("no-selection").hidden = Boolean(item || app.batch);
    $("selection").hidden = !item || Boolean(app.batch);
    $("manage").hidden = $("selection").hidden;
    pausePreview();
    if (app.batch) fillMethods(app.mode);
    if (!item || app.batch) { renderTabs(); return; }

    renderPreview();
    $("item-name").textContent = item.name;
    const listed = app.items.find((entry) => entry.path === item.path);
    const summaryParts = [item.summary?.engine, item.summary?.created, item.summary?.file_size].filter(Boolean);
    $("item-caption").textContent = summaryParts.length ? summaryParts.join(" · ") : (listed?.caption || "");

    $("favorite").setAttribute("aria-pressed", String(item.favorite));
    $("favorite-label").textContent = item.favorite ? "Starred" : "Favorite";
    $("favorite").disabled = !item.asset_id;

    $("download").href = item.download;
    $("download").setAttribute("download", item.name);
    $("download-label").textContent = item.layered ? "Download composite PNG"
      : item.svg ? "Download SVG"
      : item.mode === "Image" ? "Download original image"
        : item.mode === "Audio" ? "Download audio" : "Download video";

    $("layers-open").hidden = !item.layered;
    const comparable = item.mode !== "Audio" && Boolean(item.asset_id);
    $("add-a").hidden = $("add-b").hidden = item.mode === "Audio";
    $("add-a").disabled = $("add-b").disabled = !comparable;
    $("set-as").hidden = item.mode !== "Image" || Boolean(item.svg) || !app.boot.set_as.length;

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
    $("tags").disabled = $("tags-save").disabled = !item.asset_id;
    renderTagChips(item.tags, Boolean(item.asset_id));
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
    const enhance = app.boot.enhance.on && item.mode !== "Audio";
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
    $("panel-details").hidden = Boolean(app.batch) || !app.item || app.tab !== "details";
    $("panel-enhance").hidden = !app.batch && (!app.item || app.tab !== "enhance");
    if (app.batch) $("panel-enhance").removeAttribute("role");
    else $("panel-enhance").setAttribute("role", "tabpanel");
  };

  const annotate = guard(async (changes, message) => {
    if (!app.item) return;
    app.item = await post("/annotate", {mode: app.item.mode, path: app.item.path, ...changes});
    const listed = app.items.find((entry) => entry.path === app.item.path);
    if (listed) listed.favorite = app.item.favorite;
    for (const slot of ["a", "b"]) {
      if (app.pair[slot]?.path === app.item.path) app.pair[slot].favorite = app.item.favorite;
    }
    renderGrid();
    $("favorite").setAttribute("aria-pressed", String(app.item.favorite));
    $("favorite-label").textContent = app.item.favorite ? "Starred" : "Favorite";
    $("tags").value = app.item.tags;
    renderTagChips(app.item.tags, Boolean(app.item.asset_id));
    renderCompareDecisions();
    if (message) $("tags-status").textContent = message;
    if (app.favorite && !app.item.favorite) await loadItems();
  });

  // Enhance & Batch Queue -----------------------------------------------------
  const renderBatch = () => {
    const batch = app.batch;
    const available = Boolean(app.boot.enhance.on && app.boot.enhance.methods[app.mode]?.length);
    $("batch-toggle").hidden = !available;
    $("batch-toggle").setAttribute("aria-pressed", String(Boolean(batch)));
    $("batch-toggle").textContent = batch ? "Exit batch mode" : "Select for batch";
    $("batch-toolbar").hidden = !batch;
    $("batch-count").textContent = batch?.size
      ? `${batch.size} ${NOUN[app.mode]}${batch.size === 1 ? "" : "s"} queued in selection order.`
      : "Click thumbnails in the order they should be processed.";
    $("batch-clear").hidden = !batch?.size;
    $("batch-settings").hidden = !(batch?.size >= 2);
    $("batch-selection").hidden = !batch;
    $("batch-picks").hidden = !batch?.size;
    $("batch-picks").replaceChildren(...Array.from(batch?.values() ?? [], ({name}) => h("li", {class: "mono", text: name})));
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

  const renderMethod = () => {
    const method = $("method").value, fields = app.boot.enhance.fields[method] || {};
    $("method-help").textContent = fields.layers
      ? "Ming-Image 0.1 Design-Layer creates editable transparent layers. Model weights download on first use."
      : fields.svg
        ? "Baidu Unlimited-SVG redraws the selected image into an editable SVG vector file. Model weights download on first use."
        : app.boot.enhance.method_help;
    $("enhance-run").textContent = fields.layers ? "Configure layers"
      : fields.svg ? (app.batch ? `Convert ${app.batch.size} images to SVG` : "Convert selected image to SVG")
      : app.batch ? `Enhance ${app.batch.size} ${NOUN[app.mode]}s`
        : app.mode === "Image" ? "Enhance selected image" : "Enhance selected media";
    $("enhance-copy").textContent = app.batch ? "Each processed copy joins the library linked to its source."
      : "Processing creates a new library item linked in lineage.";
    $("resolution-box").hidden = !fields.resolution;
    $("seedvr2-box").hidden = !fields.seedvr2;
    $("ltx-box").hidden = !fields.ltx_model;
    $("creativity-box").hidden = !fields.creativity;
    $("temperature-box").hidden = !fields.temperature;
    $("prompt-box").hidden = !fields.prompt;
    $("prompt-help").textContent = fields.prompt_hint || "";
    $("seed-box").hidden = !fields.seed || fields.layers;
    renderEnhanceActions();
    queueFit();
  };

  const enhance = guard(async () => {
    if (app.batch ? app.batch.size < 2 : !app.item) return;
    const method = $("method").value;
    const source = app.batch ? {mode: app.mode, paths: [...app.batch.keys()]}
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
        creativity: Number($("creativity").value ?? 4),
        temperature: Number($("temperature").value || 0),
        prompt: $("prompt").value, force_offload: $("offload").checked, resolution: $("resolution").value,
      });
      takeRuns(answer.runs);
    } finally {
      enhancePending = false;
      renderEnhanceActions();
    }
  });

  // Layer Decomposition & Editor ----------------------------------------------
  let decomposition = null;
  const updateLayerCount = () => {
    const count = $("layer-count");
    $("layer-fewer").disabled = count.valueAsNumber <= Number(count.min);
    $("layer-more").disabled = count.valueAsNumber >= Number(count.max);
  };
  const openDecomposition = (source, method, item) => {
    decomposition = {source, method, pending: false};
    const count = source.paths?.length;
    $("decompose-preview-title").textContent = count ? "First selected image" : "Source image";
    $("decompose-run").textContent = count ? `Decompose ${count} images` : "Decompose image";
    $("decompose-name").textContent = item.name;
    $("decompose-size").textContent = "";
    $("decompose-source").alt = item.name;
    $("decompose-source").src = `${API}/file?${query({mode: source.mode, path: item.path})}`;
    $("decompose-status").textContent = count ? "Creates an editable result for each image in Media."
      : "Creates a new editable result in Media.";
    updateLayerCount();
    $("decompose-dialog").showModal();
  };
  const startDecomposition = async (event) => {
    event.preventDefault();
    if (!decomposition || decomposition.pending) return;
    const {source, method} = decomposition;
    decomposition.pending = true;
    $("decompose-run").disabled = $("decompose-close").disabled = true;
    $("decompose-status").textContent = "Submitting…";
    try {
      const answer = await post("/enhance", {
        ...source, method, layer_count: $("layer-count").valueAsNumber,
        layer_plan: $("layer-plan").value, seed: $("layer-seed").value || "-1",
        force_offload: $("layer-offload").checked,
      });
      takeRuns(answer.runs);
      $("decompose-dialog").close();
    } catch (error) {
      $("decompose-status").textContent = error.message;
    } finally {
      decomposition.pending = false;
      $("decompose-run").disabled = $("decompose-close").disabled = false;
    }
  };

  let project = null;
  let openingLayers = false;
  const layerURL = (path, options = {}) => `${API}/layers/png?${query({path, ...options})}`;
  const selectedLayer = () => project.layers.find(({id}) => id === project.selected);
  const imageSize = (width, height) => `${width.toLocaleString("en")} × ${height.toLocaleString("en")} px`;
  const layerThumbnail = (image) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 60;
    const scale = 60 / Math.max(image.naturalWidth, image.naturalHeight);
    const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
    canvas.getContext("2d").drawImage(image, (60 - width) / 2, (60 - height) / 2, width, height);
    return canvas.toDataURL();
  };
  const setLayerPreview = (original) => {
    if (!project) return;
    original = original && Boolean(project.source);
    const changed = $("layers-preview").hidden !== original;
    $("layers-original").setAttribute("aria-pressed", String(original));
    $("layers-composite").setAttribute("aria-pressed", String(!original));
    $("layers-source").hidden = !original;
    $("layers-preview").hidden = original;
    $("layers-preview-status").textContent = original ? "Source image" : "Layer composite";
    if (changed) $("layers-stage").scrollTo(0, 0);
  };
  const setLayerZoom = (zoomed) => {
    $("layers-stage").toggleAttribute("data-zoom", zoomed);
    $("layers-zoom").setAttribute("aria-pressed", String(zoomed));
    $("layers-zoom").textContent = zoomed ? "Fit" : "Zoom in";
    if (!zoomed) $("layers-stage").scrollTo(0, 0);
  };
  const setLayerPanel = (panel) => {
    $("layer-list").closest(".layer-sidebar").dataset.panel = panel;
    $("layer-panel-list").setAttribute("aria-pressed", String(panel === "list"));
    $("layer-panel-adjust").setAttribute("aria-pressed", String(panel === "adjust"));
  };
  const drawLayers = () => {
    const canvas = $("layers-preview"), ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const layer of [...project.layers].reverse()) {
      if (!layer.visible) continue;
      ctx.globalAlpha = layer.opacity / 100;
      ctx.drawImage(project.images.get(layer.id), layer.x, layer.y);
    }
    ctx.globalAlpha = 1;
  };
  const renderLayerList = () => {
    const list = $("layer-list");
    const focused = document.activeElement?.dataset.layerControl;
    list.replaceChildren(...project.layers.map((layer) => {
      const name = layer.name || "Untitled layer";
      const control = `pick-${layer.id}`, visibility = `visibility-${layer.id}`;
      return h("div", {class: "layer-row"},
        h("button", {
          type: "button", class: "btn layer-pick", "data-layer-control": control,
          "aria-pressed": String(layer.id === project.selected), title: name, disabled: project.saving,
          onclick: () => {
            project.selected = layer.id;
            renderLayerControls();
          },
        }, h("img", {src: project.thumbnails.get(layer.id), alt: ""}), h("span", {class: "name", text: name})),
        h("button", {
          type: "button", class: "btn icon layer-visibility", "data-layer-control": visibility,
          "aria-pressed": String(layer.visible), "aria-label": `${layer.visible ? "Hide" : "Show"} ${name}`,
          title: `${layer.visible ? "Hide" : "Show"} ${name}`, disabled: project.saving,
          onclick: () => {
            layer.visible = !layer.visible;
            renderLayerList();
            layerChanged();
          },
          innerHTML: `<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="2.5"/>${layer.visible ? "" : '<path d="M3 21 21 3"/>'}</svg>`,
        }));
    }));
    if (focused) list.querySelector(`[data-layer-control="${focused}"]`)?.focus({preventScroll: true});
  };
  const renderLayerControls = () => {
    const layer = selectedLayer(), index = project.layers.indexOf(layer);
    $("layer-name").value = layer.name;
    $("layer-opacity").value = layer.opacity;
    $("layer-opacity-value").value = `${layer.opacity}%`;
    $("layer-x").value = layer.x;
    $("layer-y").value = layer.y;
    $("layer-up").disabled = project.saving || index === 0;
    $("layer-down").disabled = project.saving || index === project.layers.length - 1;
    renderLayerList();
    updateLayerExports();
  };
  const updateLayerExports = () => {
    const {path, filename, dirty, saving} = project;
    const layer = selectedLayer();
    const format = $("layers-format-options").querySelector(":checked").value;
    const stem = filename.replace(/\.[^.]+$/, "");
    const formats = {
      ora: {label: "Download OpenRaster", href: `${API}/layers/ora?${query({path})}`, name: `${stem}.ora`},
      composite: {label: "Download PNG", href: layerURL(path, {download: 1}), name: `${stem}-composite.png`},
      layer: {
        label: "Download PNG", href: layerURL(path, {layer: layer.id, download: 1}),
        name: `${stem}-layer-${String(layer.id).padStart(2, "0")}.png`,
      },
    };
    const needsSave = dirty && format !== "layer";
    const download = $("layers-download");
    download.textContent = formats[format].label;
    download.download = formats[format].name;
    download.hidden = needsSave || saving;
    if (download.hidden) download.removeAttribute("href");
    else download.href = formats[format].href;
    $("layer-export-name").textContent = `${layer.name || "Untitled layer"} · Original layer pixels`;
    $("layer-export-status").hidden = !needsSave && !project.saveError;
    $("layer-export-status").textContent = project.saveError
      || "Save your edits before exporting the updated project or composite.";
    $("layers-save-export").hidden = !needsSave;
    $("layers-save-export").disabled = saving;
    $("layers-save").disabled = !dirty || saving;
  };
  const layerChanged = () => {
    project.dirty = true;
    project.saveError = "";
    $("layers-status").textContent = "Unsaved edits";
    setLayerPreview(false);
    updateLayerExports();
    drawLayers();
  };
  const openLayers = guard(async () => {
    if (openingLayers || !app.item?.layered) return;
    const {path, name, layer_source: source} = app.item;
    openingLayers = true;
    $("layers-open").disabled = true;
    try {
      const model = await request("GET", `/layers?${query({path})}`);
      const images = await Promise.all(model.layers.map(async ({id}) => {
        const image = new Image();
        image.src = layerURL(path, {layer: id});
        await image.decode();
        return [id, image];
      }));
      if (app.item?.path !== path) return;
      project = {
        ...model, path, filename: name, source, images: new Map(images),
        thumbnails: new Map(images.map(([id, image]) => [id, layerThumbnail(image)])),
        selected: model.layers[0].id, dirty: false, saving: false,
      };
      const canvas = $("layers-preview");
      canvas.width = model.width;
      canvas.height = model.height;
      for (const [id, limit] of [["layer-x", model.width], ["layer-y", model.height]]) {
        $(id).min = -limit;
        $(id).max = limit;
      }
      $("layers-title").textContent = name;
      $("layers-dimensions").textContent = `${imageSize(model.width, model.height)} · ${model.layers.length} layers`;
      $("layers-status").textContent = "All edits saved";
      $("layers-original").hidden = !source;
      if (source) {
        $("layers-source").alt = source.name;
        $("layers-source").src = source.url;
      }
      $("layers-format-options").querySelector('[value="ora"]').checked = true;
      setLayerPanel("list");
      setLayerPreview(false);
      setLayerZoom(false);
      renderLayerControls();
      drawLayers();
      $("layers-dialog").showModal();
    } finally {
      openingLayers = false;
      $("layers-open").disabled = false;
    }
  });
  const closeLayers = () => {
    if (!project || project.saving || (project.dirty && !window.confirm("Discard unsaved layer edits?"))) return;
    $("layers-formats").hidePopover();
    $("layers-dialog").close();
    project = null;
    $("layers-source").removeAttribute("src");
  };
  const moveLayer = (direction) => {
    const index = project.layers.indexOf(selectedLayer()), to = index + direction;
    if (to < 0 || to >= project.layers.length) return;
    [project.layers[index], project.layers[to]] = [project.layers[to], project.layers[index]];
    renderLayerControls();
    layerChanged();
  };
  const showLayerSaveError = (message) => {
    project.saveError = message;
    $("layers-status").textContent = message;
    updateLayerExports();
  };
  const saveLayers = guard(async () => {
    if (!project?.dirty || project.saving) return;
    if (project.layers.some((item) => !item.name.trim())) {
      showLayerSaveError("Enter a name for every layer.");
      return;
    }
    const fromExport = document.activeElement === $("layers-save-export");
    project.saving = true;
    project.saveError = "";
    $("layer-controls").disabled = true;
    $("layers-close").disabled = true;
    $("layers-status").textContent = "Saving…";
    renderLayerControls();
    try {
      const saved = await post("/layers", {path: project.path, revision: project.revision, layers: project.layers});
      Object.assign(project, saved, {dirty: false});
      drawLayers();
      $("layers-status").textContent = "Layer edits saved.";
      if (app.item?.path === project.path) {
        app.item.url = layerURL(project.path, {revision: project.revision});
        renderPreview();
      }
      for (const slot of ["a", "b"]) {
        if (app.pair[slot]?.path === project.path) {
          app.pair[slot].url = layerURL(project.path, {revision: project.revision});
        }
      }
      loadItems().catch(() => {});
    } catch (error) {
      showLayerSaveError(error.message);
    } finally {
      project.saving = false;
      $("layer-controls").disabled = false;
      $("layers-close").disabled = false;
      renderLayerControls();
      if (fromExport && !project.dirty && $("layers-formats").matches(":popover-open")) {
        $("layers-download").focus();
      }
    }
  });

  // A/B Split Compare & Diff --------------------------------------------------
  const pairStatus = () => {
    const filled = ["a", "b"].filter((slot) => app.pair[slot]).map((slot) => slot.toUpperCase());
    if (filled.length === 2) return "Slots A and B ready for split comparison.";
    if (filled.length) return `Slot ${filled[0]} set — assign another output to ${filled[0] === "A" ? "B" : "A"}.`;
    return PAIR_EMPTY;
  };

  const renderCompareDecisions = () => {
    const {a, b} = app.pair;
    const ready = Boolean(a && b);
    $("compare-decisions").hidden = !ready;
    if (!ready) return;
    $("compare-star-a").textContent = a.favorite ? "Slot A Starred ★" : "Star Slot A";
    $("compare-star-b").textContent = b.favorite ? "Slot B Starred ★" : "Star Slot B";
  };

  const renderCompareDiff = () => {
    const {a, b} = app.pair;
    $("compare-diff-only").setAttribute("aria-pressed", String(app.diffOnly));
    if (!a || !b) {
      $("compare-diff-rows").replaceChildren(h("div", {
        class: "diff-empty",
        text: "Assign both Slot A and Slot B to compare their generation parameters.",
      }));
      renderCompareDecisions();
      return;
    }
    const mapOf = (entry) => new Map((entry?.parameters || []).map((p) => [p.label, p.value]));
    const mapA = mapOf(a), mapB = mapOf(b);
    const labels = [...new Set(["Filename", ...mapA.keys(), ...mapB.keys()])];
    const rows = labels.map((label) => {
      const valA = label === "Filename" ? a.name : (mapA.get(label) ?? "—");
      const valB = label === "Filename" ? b.name : (mapB.get(label) ?? "—");
      return {label, valA, valB, changed: valA !== valB};
    }).filter((row) => !app.diffOnly || row.changed);

    if (!rows.length) {
      $("compare-diff-rows").replaceChildren(h("div", {
        class: "diff-empty",
        text: app.diffOnly ? "All recorded parameters match between A and B." : "No snapshot metadata recorded.",
      }));
      renderCompareDecisions();
      return;
    }
    $("compare-diff-rows").replaceChildren(...rows.map((row) => h("div", {
      class: "diff-row", "data-changed": String(row.changed),
    },
    h("span", {class: "muted", text: row.label}),
    h("span", {class: "mono", text: row.valA}),
    h("span", {class: "mono diff-b", text: row.valB}))));
    renderCompareDecisions();
  };

  const renderFilmstrip = () => {
    const holder = $("compare-filmstrip");
    if (!holder) return;
    if (app.mode === "Audio" || !app.items.length) {
      holder.replaceChildren(h("span", {class: "small muted", text: "Switch to Video or Image to pick comparable outputs."}));
      return;
    }
    holder.replaceChildren(...app.items.slice(0, 8).map((entry) => {
      const isA = app.pair.a?.path === entry.path;
      const isB = app.pair.b?.path === entry.path;
      return h("div", {class: "filmstrip-item", "data-active": String(isA || isB)},
        h("span", {class: "mono grow", text: entry.name, title: entry.name}),
        h("div", {class: "card-ab"},
          h("button", {
            type: "button", class: "ab-btn", "aria-pressed": String(isA),
            "aria-label": `Set ${entry.name} as slot A`, text: "A",
            onclick: () => assignEntry("a", entry, {autoCompare: true}),
          }),
          h("button", {
            type: "button", class: "ab-btn", "aria-pressed": String(isB),
            "aria-label": `Set ${entry.name} as slot B`, text: "B",
            onclick: () => assignEntry("b", entry, {autoCompare: true}),
          })));
    }));
  };

  const renderTray = () => {
    const {a, b} = app.pair;
    const statusText = app.pairMessage || pairStatus();
    $("dock-a-name").textContent = a ? a.name : "Empty";
    $("dock-b-name").textContent = b ? b.name : "Empty";
    $("compare-dock-status").textContent = statusText;
    $("compare-status").textContent = statusText;
    $("compare-run").disabled = !(a && b);
    $("tray-compare-run").disabled = !(a && b);
    $("compare-swap").disabled = !(a && b);

    $("slots").replaceChildren(...[["a", a], ["b", b]].map(([slot, entry]) => h("div", {class: "slot"},
      h("div", {class: "slot-thumb"}, entry && h("img", {src: entry.thumb, alt: ""})),
      h("div", {class: "head"},
        h("span", {class: "badge", text: slot.toUpperCase()}),
        h("span", {class: "slot-name", text: entry ? entry.name : "Empty"}),
        entry && h("button", {
          type: "button", class: "btn compact quiet", text: `Clear ${slot.toUpperCase()}`,
          onclick: () => {
            app.pair[slot] = null;
            app.pairMessage = null;
            $("compare-view").replaceChildren();
            renderTray();
            renderGrid();
          },
        })))));

    renderFilmstrip();
    renderCompareDiff();
    syncWorkspaceChrome();
    queueFit();
  };

  const commitSlot = (slot, described, thumbUrl, {autoCompare = false} = {}) => {
    if (!described || !["Image", "Video"].includes(described.mode) || !described.asset_id) {
      toast("Select an indexed image or video in the library first.", true);
      return;
    }
    const other = slot === "a" ? "b" : "a";
    app.pairMessage = null;
    if (app.pair[other]) {
      if (app.pair.kind !== described.mode) {
        app.pair[other] = null;
        app.pairMessage = `Started a new ${described.mode.toLowerCase()} pair. Add another ${described.mode.toLowerCase()} to ${other.toUpperCase()}.`;
      } else if (app.pair[other].path === described.path) {
        toast("This media is already in the other slot. Choose a different thumbnail.", true);
        return;
      }
    }
    app.pair.kind = described.mode;
    app.pair[slot] = {
      path: described.path,
      mode: described.mode,
      name: described.name,
      url: described.url,
      thumb: thumbUrl || described.url,
      parameters: described.parameters || [],
      favorite: Boolean(described.favorite),
    };
    $("compare-view").replaceChildren();
    renderTray();
    renderGrid();
    if (autoCompare && app.pair.a && app.pair.b && app.view === "compare") compare();
  };

  const assign = (slot) => {
    const item = app.item;
    if (!item || !["Image", "Video"].includes(item.mode) || !item.asset_id) {
      toast("Select an image or video thumbnail in the library first.", true);
      return;
    }
    const listed = app.items.find((entry) => entry.path === item.path);
    commitSlot(slot, item, listed?.thumb || item.url);
  };

  const assignEntry = guard(async (slot, entry, options = {}) => {
    if (app.item?.path === entry.path) {
      commitSlot(slot, app.item, entry.thumb, options);
      return;
    }
    const described = await request("GET", `/item?${query({mode: app.mode, path: entry.path})}`);
    commitSlot(slot, described, entry.thumb, options);
  });

  const applyCompareZoom = (zoom) => {
    app.compareZoom = zoom;
    $("compare-zoom-fit").setAttribute("aria-pressed", String(zoom === "fit"));
    $("compare-zoom-200").setAttribute("aria-pressed", String(zoom === "200"));
    const slider = $("compare-view").querySelector(".slider");
    if (slider) {
      if (zoom === "200") slider.dataset.zoom = "200";
      else delete slider.dataset.zoom;
    }
  };

  const comparisonSlider = (a, b, kind) => {
    const range = h("input", {type: "range", min: "0", max: "100", value: "50", "aria-label": `Comparison ${kind} A / B`});
    const slider = h("div", {class: "slider"}, b, h("div", {class: "over"}, a),
      h("span", {class: "handle", "aria-hidden": "true"}),
      h("span", {class: "tag", style: "left: 10px", text: "A"}),
      h("span", {class: "tag", style: "right: 10px", text: "B"}), range);
    if (app.compareZoom === "200") slider.dataset.zoom = "200";
    range.addEventListener("input", () => slider.style.setProperty("--split", `${range.value}%`));
    return slider;
  };

  const bindCompareFullscreen = (viewer, button, reportError) => {
    if (app.results?.bindFullscreen) {
      return app.results.bindFullscreen(viewer, button, reportError);
    }
    if (!button || !document.fullscreenEnabled || !viewer?.requestFullscreen) return null;
    const active = () => document.fullscreenElement === viewer;
    const update = () => { button.textContent = active() ? "Exit fullscreen" : "Fullscreen"; };
    button.hidden = false;
    update();
    viewer.addEventListener("fullscreenchange", update);
    button.addEventListener("click", async () => {
      try {
        if (!active()) await viewer.requestFullscreen();
        else await document.exitFullscreen();
      } catch {
        reportError("Could not change fullscreen mode.");
      }
    });
    return null;
  };

  const imageSlider = (a, b) => {
    const imgA = h("img", {src: a.url, alt: `A · ${a.name}`});
    const imgB = h("img", {src: b.url, alt: `B · ${b.name}`});
    const slider = comparisonSlider(imgA, imgB, "image");
    slider.classList.add("image-slider");
    imgA.addEventListener("load", () => {
      if (!imgA.naturalWidth || !imgA.naturalHeight) return;
      slider.style.setProperty("--image-ratio", imgA.naturalWidth / imgA.naturalHeight);
      queueFit();
    });
    const caption = h("span", {class: "small muted mono grow", text: `A · ${a.name}  vs  B · ${b.name}`});
    const fullscreen = h("button", {type: "button", class: "btn", "data-fullscreen": true, hidden: true, text: "Fullscreen"});
    const state = h("p", {class: "small muted", role: "status", "aria-live": "polite", hidden: true});
    const viewer = h("div", {class: "stack", "data-fullscreen-pair": true}, slider,
      h("div", {class: "row tight"}, caption, fullscreen), state);
    bindCompareFullscreen(viewer, fullscreen, (message) => {
      state.hidden = false;
      state.textContent = message;
    });
    return viewer;
  };

  const videoPair = (left, right) => {
    const a = h("video", {preload: "metadata", playsInline: true, "aria-label": `A · ${left.name}`});
    const b = h("video", {preload: "metadata", playsInline: true, "aria-label": `B · ${right.name}`});
    const slider = comparisonSlider(a, b, "video");
    slider.classList.add("video-slider");
    a.addEventListener("resize", () => {
      if (!a.videoWidth || !a.videoHeight) return;
      slider.style.setProperty("--video-ratio", a.videoWidth / a.videoHeight);
      queueFit();
    });
    const play = h("button", {type: "button", class: "btn primary", text: "Play both"});
    const seek = h("input", {type: "range", min: "0", max: "0", step: "0.01", value: "0", class: "grow"});
    const audio = h("select", {class: "field", "aria-label": "Comparison audio"},
      h("option", {value: "mute", text: "Muted"}),
      h("option", {value: "a", text: "A only"}),
      h("option", {value: "b", text: "B only"}));
    const state = h("p", {class: "small muted", role: "status", "aria-live": "polite", text: "Loading media timing…"});
    const fullscreen = h("button", {type: "button", class: "btn", "data-fullscreen": true, hidden: true, text: "Fullscreen"});
    let playRequested = false;
    let playAttempt = 0;
    let buffering = null;
    const end = () => Number.isFinite(a.duration) && Number.isFinite(b.duration) ? Math.min(a.duration, b.duration) : 0;
    const showTiming = () => {
      const duration = end();
      seek.max = duration;
      state.textContent = duration ? `Shared timeline: ${duration.toFixed(2)} seconds. Audio: one source only.` : "Loading media timing…";
    };
    const pause = () => {
      playRequested = false;
      playAttempt++;
      buffering = null;
      a.pause();
      b.pause();
      play.textContent = "Play both";
      showTiming();
    };
    const playbackError = () => {
      pause();
      state.textContent = "Could not play both videos. Check that both files are available and supported by your browser.";
    };
    const start = (video) => {
      const attempt = playAttempt;
      video.play().catch((error) => {
        if (playRequested && attempt === playAttempt && error.name !== "AbortError") playbackError();
      });
    };
    const align = (video, time) => {
      if (!video.seeking && Math.abs(video.currentTime - time) > 0.08) video.currentTime = time;
    };
    const mute = () => { a.muted = audio.value !== "a"; b.muted = audio.value !== "b"; };
    audio.addEventListener("change", mute); mute();
    play.addEventListener("click", () => {
      if (playRequested) { pause(); return; }
      if (a.ended || b.ended || (end() && a.currentTime >= end())) {
        a.currentTime = b.currentTime = 0;
      } else {
        align(b, a.currentTime);
      }
      playRequested = true;
      play.textContent = "Pause both";
      showTiming();
      start(a);
      start(b);
    });
    seek.addEventListener("input", () => { pause(); a.currentTime = b.currentTime = Number(seek.value); });
    for (const [video, other] of [[a, b], [b, a]]) {
      video.addEventListener("loadedmetadata", () => { if (!buffering) showTiming(); });
      video.addEventListener("waiting", () => {
        if (!playRequested || video.paused) return;
        buffering = video;
        other.pause();
        state.textContent = "Buffering videos…";
      });
      video.addEventListener("playing", () => {
        if (!playRequested || buffering !== video) return;
        buffering = null;
        align(other, video.currentTime);
        start(other);
        showTiming();
      });
      video.addEventListener("error", playbackError);
      video.addEventListener("ended", pause);
    }
    a.addEventListener("timeupdate", () => {
      if (playRequested && end() && a.currentTime >= end()) pause();
      if (playRequested && !buffering && !a.seeking && b.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) {
        align(b, a.currentTime);
      }
      seek.value = a.currentTime;
    });
    const viewer = h("div", {class: "stack", "data-fullscreen-pair": true}, slider,
      h("div", {class: "row tight"}, play, h("label", {class: "inline small grow"}, "Comparison time", seek),
        h("label", {class: "inline small"}, "Audio", audio), fullscreen), state);
    bindCompareFullscreen(viewer, fullscreen, (message) => { state.textContent = message; });
    a.src = left.url;
    b.src = right.url;
    return viewer;
  };

  const compare = () => {
    const {a, b, kind} = app.pair;
    if (!a || !b) return;
    pausePreview();
    app.view = "compare";
    app.batch = null;
    $("compare-view").replaceChildren(kind === "Image" ? imageSlider(a, b) : videoPair(a, b));
    renderTray();
    queueFit();
  };

  const starCompareSlot = (slot) => guard(async () => {
    const target = app.pair[slot];
    if (!target) return;
    const updated = await post("/annotate", {
      mode: target.mode || app.pair.kind,
      path: target.path,
      favorite: !target.favorite,
    });
    target.favorite = updated.favorite;
    const listed = app.items.find((entry) => entry.path === target.path);
    if (listed) listed.favorite = updated.favorite;
    if (app.item?.path === target.path) {
      app.item = updated;
      renderSelection();
    }
    renderGrid();
    renderCompareDecisions();
  });

  // Deletion (Single-item in Inspector vs Quarantined Library Upkeep) ----------
  const hideConfirm = () => { $("confirm").hidden = true; $("manage-actions").hidden = false; };
  const hideUpkeepConfirm = () => { $("upkeep-confirm").hidden = true; $("upkeep-actions").hidden = false; };

  const askSelectedDeletion = guard(async () => {
    const answer = await post("/delete/prepare", {mode: app.mode, path: app.selected, action: "selected"});
    $("confirm-text").textContent = answer.message;
    $("confirm").hidden = false;
    $("manage-actions").hidden = true;
    queueFit();
  });

  const confirmSelectedDeletion = guard(async () => {
    try {
      const answer = await post("/delete/confirm", {mode: app.mode, path: app.selected});
      toast(answer.message);
      clearSelection();
    } finally {
      hideConfirm();
      await loadItems();
    }
  });

  const askLibraryDeletion = guard(async () => {
    const answer = await post("/delete/prepare", {mode: app.mode, path: app.selected, action: "library"});
    $("upkeep-confirm-text").textContent = answer.message;
    $("upkeep-confirm").hidden = false;
    $("upkeep-actions").hidden = true;
  });

  const confirmLibraryDeletion = guard(async () => {
    try {
      const answer = await post("/delete/confirm", {mode: app.mode, path: app.selected});
      toast(answer.message);
      clearSelection();
      $("add-dialog").close();
    } finally {
      hideUpkeepConfirm();
      await loadItems({reset: true});
    }
  });

  // Long work -----------------------------------------------------------------
  const RUN_STATUS = {scan: "scan-status", download: "download-status", enhance: "enhance-status"};
  const anyActive = () => Object.values(app.runs).some((run) => run?.active);
  const takeRuns = (runs) => {
    app.runs = runs || {};
    for (const [kind, run] of Object.entries(app.runs)) {
      if (!run) continue;
      const node = $(run.batch ? "batch-status" : RUN_STATUS[kind]);
      node.textContent = run.error ? `${run.status} ${run.error}` : run.status;
      node.hidden = false;
      const seen = app.seen[kind];
      const watched = seen && seen.id === run.id && seen.active;
      const unseen = app.baselined && (!seen || seen.id !== run.id);
      if (!run.active && (watched || unseen)) finished(run);
      app.seen[kind] = {id: run.id, active: run.active};
    }
    app.baselined = true;
    $("scan").disabled = Boolean(app.runs.scan?.active);
    $("download-run").disabled = Boolean(app.runs.download?.active);
    const enhancement = app.runs.enhance;
    $("batch-progress").hidden = !enhancement?.batch;
    $("batch-stop").hidden = !enhancement?.active;
    $("batch-stop").disabled = Boolean(enhancement?.stopping);
    renderEnhanceActions();
    if (app.runs.scan?.active) $("status").textContent = app.runs.scan.status;
    if (anyActive()) poll();
  };

  const finished = guard(async (run) => {
    if (run.error) toast(run.error, true);
    if (run.result && run.mode && !app.batch) {
      if (app.mode !== run.mode) changeMode(run.mode);
      await loadItems({reset: true});
      await select(run.result);
      return;
    }
    await loadItems();
  });

  const poll = async () => {
    if (app.polling) return;
    app.polling = true;
    try {
      while (anyActive()) {
        await new Promise((resolve) => setTimeout(resolve, 1200));
        takeRuns((await request("GET", "/run")).runs);
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      app.polling = false;
    }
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
  const kindOf = (file) => ({video: "Video", image: "Image", audio: "Audio"})[file.type.split("/")[0]] || null;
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
      changeMode(answer.mode);
      await loadItems({reset: true});
      await select(answer.selected);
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

  // Frame and theme -----------------------------------------------------------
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
  const detectParentDark = () => {
    try {
      if (window.parent !== window) return window.parent.document.body.classList.contains("dark");
      const saved = localStorage.getItem("h3_studio_theme");
      if (saved === "dark" || saved === "light") return saved === "dark";
    } catch { /* Storage or the parent document may be unavailable. */ }
    return matchMedia("(prefers-color-scheme: dark)").matches;
  };
  const applyTheme = () => {
    document.documentElement.dataset.theme = detectParentDark() ? "dark" : "light";
  };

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
    $("more").addEventListener("click", guard(async () => { app.limit += app.boot.page_size; await loadItems(); }));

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

    // Compare controls
    $("compare-run").addEventListener("click", compare);
    $("tray-compare-run").addEventListener("click", compare);
    $("dock-clear").addEventListener("click", () => {
      app.pair = {kind: null, a: null, b: null};
      app.pairMessage = null;
      $("compare-view").replaceChildren();
      renderTray();
      renderGrid();
    });
    $("compare-swap").addEventListener("click", () => {
      if (!app.pair.a || !app.pair.b) return;
      [app.pair.a, app.pair.b] = [app.pair.b, app.pair.a];
      renderTray();
      renderGrid();
      if ($("compare-view").children.length) compare();
    });
    $("compare-zoom-fit").addEventListener("click", () => applyCompareZoom("fit"));
    $("compare-zoom-200").addEventListener("click", () => applyCompareZoom("200"));
    $("compare-diff-only").addEventListener("click", () => {
      app.diffOnly = !app.diffOnly;
      renderCompareDiff();
    });
    $("compare-star-a").addEventListener("click", starCompareSlot("a"));
    $("compare-star-b").addEventListener("click", starCompareSlot("b"));

    // Layer Decomposition & Editor
    $("layer-count").addEventListener("input", updateLayerCount);
    for (const [id, direction] of [["layer-fewer", -1], ["layer-more", 1]]) {
      $(id).addEventListener("click", () => {
        const count = $("layer-count");
        if (direction < 0) count.stepDown();
        else count.stepUp();
        updateLayerCount();
      });
    }
    $("decompose-source").addEventListener("load", (event) => {
      const {naturalWidth, naturalHeight} = event.target;
      $("decompose-size").textContent = imageSize(naturalWidth, naturalHeight);
    });
    $("decompose-form").addEventListener("submit", startDecomposition);
    $("decompose-close").addEventListener("click", () => $("decompose-dialog").close());
    $("decompose-dialog").addEventListener("cancel", (event) => {
      if (decomposition?.pending) event.preventDefault();
    });
    $("decompose-dialog").addEventListener("close", () => {
      if ($("decompose-dialog").open) return;
      decomposition = null;
      $("decompose-source").removeAttribute("src");
    });
    $("layers-open").addEventListener("click", openLayers);
    $("layers-close").addEventListener("click", closeLayers);
    $("layers-dialog").addEventListener("cancel", (event) => {
      event.preventDefault();
      closeLayers();
    });
    $("layers-save").addEventListener("click", saveLayers);
    $("layers-save-export").addEventListener("click", saveLayers);
    $("layers-format-options").addEventListener("change", updateLayerExports);
    $("layers-formats").addEventListener("beforetoggle", (event) => {
      if (event.newState !== "open") return;
      const button = $("layers-export").getBoundingClientRect();
      event.target.style.setProperty("--export-top", `${button.bottom + 8}px`);
      event.target.style.setProperty("--export-right", `${innerWidth - button.right}px`);
    });
    $("layers-composite").addEventListener("click", () => setLayerPreview(false));
    $("layers-original").addEventListener("click", () => setLayerPreview(true));
    $("layers-source").addEventListener("error", () => {
      if (!project || !$("layers-source").hasAttribute("src")) return;
      project.source = null;
      $("layers-original").hidden = true;
      setLayerPreview(false);
    });
    $("layers-zoom").addEventListener("click", () => {
      setLayerZoom(!$("layers-stage").hasAttribute("data-zoom"));
    });
    $("layer-panel-list").addEventListener("click", () => setLayerPanel("list"));
    $("layer-panel-adjust").addEventListener("click", () => setLayerPanel("adjust"));
    $("layer-up").addEventListener("click", () => moveLayer(-1));
    $("layer-down").addEventListener("click", () => moveLayer(1));
    $("layer-name").addEventListener("input", (event) => {
      selectedLayer().name = event.target.value;
      renderLayerList();
      layerChanged();
    });
    $("layer-opacity").addEventListener("input", (event) => {
      selectedLayer().opacity = event.target.valueAsNumber;
      $("layer-opacity-value").value = `${event.target.value}%`;
      layerChanged();
    });
    for (const axis of ["x", "y"]) {
      const input = $(`layer-${axis}`);
      input.addEventListener("input", () => {
        if (!input.value || !input.checkValidity()) return;
        const value = input.valueAsNumber;
        if (!Number.isInteger(value) || value === selectedLayer()[axis]) return;
        selectedLayer()[axis] = value;
        layerChanged();
      });
      input.addEventListener("change", () => {
        if (!input.value || !input.reportValidity()) {
          input.value = selectedLayer()[axis];
          return;
        }
        if (input.valueAsNumber !== selectedLayer()[axis]) {
          selectedLayer()[axis] = input.valueAsNumber;
          layerChanged();
        }
      });
    }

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

    // Batch & Enhance
    $("method").addEventListener("change", renderMethod);
    $("batch-toggle").addEventListener("click", () => setWorkspaceView(app.batch ? "browse" : "batch"));
    $("batch-select-all").addEventListener("click", () => {
      if (!app.batch) app.batch = new Map();
      for (const entry of app.items) {
        if (!app.batch.has(entry.path)) app.batch.set(entry.path, entry);
      }
      renderGrid();
      renderBatch();
      renderMethod();
      syncWorkspaceChrome();
    });
    $("batch-clear").addEventListener("click", () => {
      if (!app.batch) return;
      app.batch.clear();
      renderGrid();
      renderBatch();
      renderMethod();
      syncWorkspaceChrome();
    });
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
    $("confirm-no").addEventListener("click", guard(async () => { hideConfirm(); await post("/delete/cancel"); }));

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
    applyTheme();
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    try {
      new MutationObserver(applyTheme).observe(window.parent.document.body, {attributes: true, attributeFilter: ["class"]});
    } catch { /* Framed by another origin. */ }
    new MutationObserver(queueFit).observe(document.body, {
      subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"],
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
    whenShown(() => { if (app.boot) guard(() => loadItems())(); });

    try {
      app.results = await import("./results.js");
      app.results.followSubtitles();
    } catch { app.results = null; }

    try {
      app.boot = await request("GET", "/boot");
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
      fillSelect($("ltx"), enhance.ltx, enhance.ltx_default);
      $("add-tab-link").hidden = !app.boot.downloads;
      showAddTab("file");
      bind();
      renderKinds();
      renderTray();
      renderSelection();
      $("loading").hidden = true;
      $("app").hidden = false;
      await loadItems({reset: true});
      takeRuns(app.boot.runs);
    } catch (error) {
      $("loading").textContent = `Media couldn't open: ${error.message}`;
    }
  };
  start();
})();
