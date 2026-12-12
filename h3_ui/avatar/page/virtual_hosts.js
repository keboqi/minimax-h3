// Shared 2D Virtual Host (.bcpuppet) Library & Creator Manager for Avatar Studio (/avatar/)

const $ = (id) => document.getElementById(id);
const h = (tag, attrs = {}, children = []) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") el.textContent = String(v);
    else if (k === "onClick") el.addEventListener("click", v);
    else if (k === "class") el.className = v;
    else if (k in el && typeof v === "boolean") el[k] = v;
    else el.setAttribute(k, String(v));
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) el.append(ch);
  }
  return el;
};

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch { /* fallback */ }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
}

export function initVirtualHostsManager({ apiBase = "/avatar/api", toast, isGpu }) {
  let catalog = [];
  let filter = "all";
  let selectedId = "";
  let flipX = false;
  let stagePreview = null;
  let draft = null;
  let busy = ""; // "" | "base" | "import" | "build"
  let layersBusy = false;
  let layersData = null; // { avatar_id, name, has_sources, dirty, layers: [...], cuts: [...] }
  let layersTab = "cuts"; // "cuts" | "sources"
  let layersSelected = new Set();
  let layersRev = 0;
  let sourceMode = "generate"; // "generate" | "import"
  let mediaItems = [];
  let mediaLoaded = false;
  let selectedMediaPath = "";
  let createConfig = null;
  let initialized = false;

  const isModelUsable = (modelId, listKey = "base_models") => {
    const canGpu = Boolean(isGpu?.());
    const list = createConfig?.[listKey];
    if (Array.isArray(list)) {
      const hit = list.find((m) => m.id === modelId);
      if (hit) return hit.requires_gpu ? canGpu : Boolean(hit.available);
    }
    if (modelId === "gpt_image" || modelId === "nano_banana" || modelId === "mai_image") return true;
    return canGpu;
  };

  const req = async (method, path, body = null, { form = false } = {}) => {
    const opts = { method, credentials: "same-origin" };
    if (body !== null) {
      if (form) {
        opts.body = body;
      } else {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = JSON.stringify(body);
      }
    }
    const res = await fetch(`${apiBase}${path}`, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || data.message || `Request failed (${res.status})`);
    return data;
  };

  const safely = (fn) => async (...args) => {
    try {
      return await fn(...args);
    } catch (err) {
      toast?.(err?.message || String(err), true);
    }
  };

  const waitForVhRun = async (runId, onProgress) => {
    for (;;) {
      const data = await req("GET", `/vh-runs/${encodeURIComponent(runId)}`);
      const r = data?.run;
      if (onProgress) onProgress(r);
      if (!r?.active) {
        if (r?.error) throw new Error(r.error);
        return r;
      }
      await new Promise((res) => setTimeout(res, 700));
    }
  };

  const showQuality = (quality) => {
    const warnings = quality?.warnings;
    for (const key of ["vh-quality", "vh-layers-quality"]) {
      const panel = $(key);
      panel.hidden = !Array.isArray(warnings);
      if (panel.hidden) continue;
      const summary = warnings.length
        ? `Bundled avatar · ${warnings.length} quality warning${warnings.length === 1 ? "" : "s"}`
        : "Bundled avatar · No quality warnings";
      panel.replaceChildren(
        h("summary", { text: summary }),
        h("ul", {}, (warnings.length ? warnings : ["Checked face position, eye masks, speech frames and portrait edges."])
          .map(text => h("li", { text }))),
      );
      panel.open = warnings.length > 0;
    }
  };

  const ensureStage = () => {
    if (stagePreview || !window.H3PodcastAvatar?.createSingleHostPreview) return stagePreview;
    const canvas = $("vh-stage-canvas");
    if (!canvas) return null;
    stagePreview = window.H3PodcastAvatar.createSingleHostPreview({
      canvas,
      apiBase,
      onLoadState: (id, loading, error, quality) => {
        showQuality(quality);
        $("vh-load-status").textContent = loading ? "Loading host…" : error?.message || "";
        $("btn-vh-retry").hidden = !error;
        for (const action of ["demo", "smile", "surprised"]) {
          $("btn-vh-" + action).disabled = !id || loading || Boolean(error);
        }
      },
      onStateChange: (playing) => {
        if ($("btn-vh-demo")) {
          $("btn-vh-demo").textContent = playing ? "■ Stop Demo" : "▶ Try Demo Speech";
        }
      },
    });
    stagePreview.startLoop();
    return stagePreview;
  };

  const selectHost = async (avatarId, { forceReload = false } = {}) => {
    selectedId = avatarId || "";
    const item = catalog.find((a) => a.id === selectedId) || null;
    renderGallery();
    if ($("vh-detail-name")) {
      $("vh-detail-name").textContent = item ? `${item.name}${item.zh ? ` · ${item.zh}` : ""}` : "Select a Virtual Host";
    }
    if ($("vh-detail-meta")) {
      $("vh-detail-meta").textContent = item
        ? `${item.style || "custom"} · ${item.source === "custom" ? "Custom (syncs via System → Projects)" : "BaoCut MIT Preset"} · ${item.id}`
        : "Click any portrait on the left to preview live 2D lip-sync & eye/head motion.";
    }
    if ($("vh-detail-look")) $("vh-detail-look").textContent = item?.look || "";
    if ($("vh-custom-actions")) $("vh-custom-actions").hidden = !(item && item.source === "custom");
    if ($("btn-vh-edit-layers")) {
      $("btn-vh-edit-layers").hidden = !(item && item.source === "custom");
      $("btn-vh-edit-layers").textContent = item?.has_sources ? "Edit Layers" : "Inspect Cuts";
    }
    const pv = ensureStage();
    if (pv) {
      await pv.setHost({ avatar_id: item?.id, flip_x: flipX, forceReload });
    }
  };

  const renderGallery = () => {
    const grid = $("vh-gallery");
    if (!grid) return;
    const filtered = catalog.filter((item) => {
      if (filter === "all") return true;
      if (filter === "custom") return item.source === "custom";
      return item.style === filter;
    });
    if ($("vh-count-pill")) {
      const customCount = catalog.filter((a) => a.source === "custom").length;
      $("vh-count-pill").textContent = `${catalog.length} hosts (${customCount} custom)`;
    }
    if (!filtered.length) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:24px;text-align:center",
        text: filter === "custom"
          ? "No custom virtual hosts yet. Click + Create Virtual Host or + Upload .bcpuppet above."
          : "No virtual hosts match this filter.",
      }));
      return;
    }
    grid.replaceChildren(...filtered.map((item) => {
      const isSel = item.id === selectedId;
      return h("button", {
        type: "button",
        class: `vh-card${isSel ? " is-selected" : ""}`,
        role: "option",
        "aria-selected": String(isSel),
        title: `${item.name} (${item.style})`,
        onClick: safely(() => selectHost(item.id)),
      }, [
        h("img", {
          src: `${apiBase}/avatars/${encodeURIComponent(item.id)}/thumb${item.updated_at ? `?v=${encodeURIComponent(item.updated_at)}` : ""}`,
          alt: item.name,
          loading: "lazy",
        }),
        item.source === "custom" ? h("span", { class: "vh-badge", text: "Custom" }) : null,
        h("div", { class: "vh-card-label" }, [
          h("span", { class: "vh-card-name", text: item.name }),
          item.zh ? h("span", { class: "vh-card-zh", text: item.zh }) : null,
        ]),
      ]);
    }));
  };

  const refresh = async (preferredId = "") => {
    const data = await req("GET", "/avatars");
    catalog = Array.isArray(data?.avatars) ? data.avatars : [];
    const target = preferredId && catalog.some((a) => a.id === preferredId)
      ? preferredId
      : (selectedId && catalog.some((a) => a.id === selectedId) ? selectedId : (catalog[0]?.id || ""));
    renderGallery();
    if (target) await selectHost(target);
  };

  // --- Creator Modal ---
  const syncCreatorButtons = (statusOverride = null) => {
    const canGpu = Boolean(isGpu?.());
    const baseModelId = $("vh-create-model")?.value || "qwen_image21";
    const editModelId = $("vh-create-edit-model")?.value || "ideogram46";
    const canBase = isModelUsable(baseModelId, "base_models");
    const canEdit = isModelUsable(editModelId, "edit_models");
    const isBusy = Boolean(busy);
    if ($("vh-create-cpu-note")) $("vh-create-cpu-note").hidden = canGpu || (canBase && canEdit);
    const baseBtn = $("btn-vh-create-base");
    if (baseBtn) {
      baseBtn.disabled = !canBase || isBusy;
      baseBtn.textContent = busy === "base"
        ? "Generating Base Portrait…"
        : (draft ? "1. Regenerate Base Portrait" : "1. Generate Base Portrait");
    }
    const buildBtn = $("btn-vh-create-build");
    if (buildBtn) {
      buildBtn.disabled = !canEdit || isBusy || !draft;
      buildBtn.textContent = busy === "build"
        ? "Auto-Generating Layers & Packing…"
        : "2. Auto-Generate Layers & Pack .bcpuppet";
    }
    for (const id of [
      "vh-create-model", "vh-create-edit-model", "vh-create-style", "vh-create-custom-style", "vh-create-custom-aspect",
      "vh-create-expr", "vh-create-prompt", "vh-create-ref", "vh-create-upload-base", "vh-create-name",
      "btn-vh-copy-prompt", "btn-vh-copy-prompt-import", "btn-vh-create-media-refresh",
    ]) {
      if ($(id)) $(id).disabled = isBusy;
    }
    if ($("vh-custom-style-box")) {
      $("vh-custom-style-box").hidden = ($("vh-create-style")?.value || "anime") !== "custom";
    }
    if (statusOverride !== null && $("vh-create-status")) {
      $("vh-create-status").textContent = statusOverride;
    }
  };

  const applyDraftPreview = (res) => {
    if (!res?.draft) return;
    draft = res.draft;
    if ($("vh-create-preview-img") && res.preview_url) {
      $("vh-create-preview-img").src = `${res.preview_url}?t=${Date.now()}`;
      $("vh-create-preview-img").hidden = false;
    }
    if ($("vh-create-preview-empty")) $("vh-create-preview-empty").hidden = true;
    if ($("vh-create-status")) $("vh-create-status").textContent = "Base ready ✓";
  };

  const renderMediaGrid = () => {
    const grid = $("vh-create-media-grid");
    if (!grid) return;
    if (!mediaItems.length) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:10px 4px;text-align:center",
        text: "No raster images found in Media library.",
      }));
      return;
    }
    grid.replaceChildren(...mediaItems.map((item) => {
      const sel = item.path === selectedMediaPath;
      return h("button", {
        type: "button",
        class: `vh-media-tile${sel ? " is-selected" : ""}`,
        role: "option",
        "aria-selected": String(sel),
        title: item.caption || item.path,
        onClick: safely(async () => {
          if (busy) return;
          selectedMediaPath = item.path;
          renderMediaGrid();
          const form = new FormData();
          form.append("media_path", item.path);
          form.append("style", $("vh-create-style")?.value || "anime");
          form.append("custom_aspect", $("vh-create-custom-aspect")?.value || "2:3");
          busy = "import";
          syncCreatorButtons("Loading image from Media…");
          try {
            const res = await req("POST", "/avatars/create/import-base", form, { form: true });
            applyDraftPreview(res);
            toast?.(res.status || "Base portrait loaded from Media!");
          } catch (err) {
            if ($("vh-create-status")) $("vh-create-status").textContent = "Failed";
            throw err;
          } finally {
            busy = "";
            syncCreatorButtons();
          }
        }),
      }, [
        h("img", { src: item.thumb, alt: item.caption || "Media image", loading: "lazy" }),
        h("span", { class: "vh-media-cap", text: item.caption || item.path.split(/[\\/]/).pop() || "Image" }),
      ]);
    }));
  };

  const loadMediaLibrary = async (query = "") => {
    const grid = $("vh-create-media-grid");
    if (grid) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:10px 4px;text-align:center",
        text: "Loading Media images…",
      }));
    }
    try {
      const res = await req("GET", `/avatars/media?query=${encodeURIComponent((query || "").trim())}&limit=36`);
      mediaItems = Array.isArray(res?.items) ? res.items : [];
      mediaLoaded = true;
      renderMediaGrid();
    } catch {
      mediaItems = [];
      if (grid) {
        grid.replaceChildren(h("div", {
          class: "small muted",
          style: "grid-column:1/-1;padding:10px 4px;text-align:center",
          text: "Media library unavailable here. Use Upload above instead.",
        }));
      }
    }
  };

  const setSourceMode = (mode) => {
    sourceMode = mode === "import" ? "import" : "generate";
    $("vh-create-source-seg")?.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.src === sourceMode));
    });
    if ($("vh-create-panel-generate")) $("vh-create-panel-generate").hidden = sourceMode !== "generate";
    if ($("vh-create-panel-import")) $("vh-create-panel-import").hidden = sourceMode !== "import";
    if ($("vh-create-mode-badge")) {
      if (sourceMode === "import") {
        $("vh-create-mode-badge").textContent = "Upload / Media";
      } else {
        $("vh-create-mode-badge").textContent = $("vh-create-ref")?.files?.[0] ? "I2I Reference" : "T2I";
      }
    }
    if (sourceMode === "import" && !mediaLoaded) {
      loadMediaLibrary($("vh-create-media-search")?.value || "");
    }
  };

  const copyPrompt = async ({ forceI2i = null } = {}) => {
    const prompt = ($("vh-create-prompt")?.value || "").trim();
    const style = $("vh-create-style")?.value || "anime";
    const customStyle = ($("vh-create-custom-style")?.value || "").trim();
    const customAspect = $("vh-create-custom-aspect")?.value || "2:3";
    const hasRef = forceI2i !== null ? Boolean(forceI2i) : Boolean($("vh-create-ref")?.files?.[0]);
    const res = await req("POST", "/avatars/create/prompt", {
      prompt,
      style,
      custom_style: customStyle,
      custom_aspect: customAspect,
      has_reference: hasRef,
    });
    if (!res?.prompt) throw new Error("Could not assemble base portrait prompt.");
    await copyText(res.prompt);
    toast?.("Base portrait prompt copied! Generate externally, then upload or select from Media.");
  };

  const bindOnce = () => {
    if (initialized) return;
    initialized = true;

    req("GET", "/avatars/create/config").then((cfg) => {
      createConfig = cfg || null;
      if (cfg?.base_system_prompt && $("vh-create-sysprompt")) {
        $("vh-create-sysprompt").textContent = cfg.base_system_prompt;
      }
      if (Array.isArray(cfg?.base_models) && $("vh-create-model")) {
        $("vh-create-model").replaceChildren(...cfg.base_models.map((m) =>
          h("option", { value: m.id, selected: m.id === cfg.default_base_model, text: m.label }),
        ));
      }
      if (Array.isArray(cfg?.edit_models)) {
        for (const selId of ["vh-create-edit-model", "vh-layers-edit-model"]) {
          if ($(selId)) {
            $(selId).replaceChildren(...cfg.edit_models.map((m) =>
              h("option", { value: m.id, selected: m.id === cfg.default_edit_model, text: m.label }),
            ));
          }
        }
      }
      if (Array.isArray(cfg?.styles) && $("vh-create-style")) {
        const curStyle = $("vh-create-style").value || "anime";
        $("vh-create-style").replaceChildren(...cfg.styles.map((s) =>
          h("option", { value: s.id, selected: s.id === curStyle, text: s.label }),
        ));
      }
      syncCreatorButtons();
    }).catch(() => {});

    $("vh-filter-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-filter]");
      if (!btn) return;
      filter = btn.dataset.filter;
      $("vh-filter-seg").querySelectorAll("button").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.filter === filter));
      });
      renderGallery();
    });

    $("btn-vh-upload")?.addEventListener("click", () => $("vh-upload-input")?.click());
    $("vh-upload-input")?.addEventListener("change", safely(async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      const form = new FormData();
      form.append("file", file);
      const res = await req("POST", "/avatars/upload", form, { form: true });
      if (Array.isArray(res.avatars)) catalog = res.avatars;
      await selectHost(res.avatar?.id || catalog[0]?.id || "");
      toast?.(res.status || "Imported custom .bcpuppet virtual host.");
    }));

    const syncLayersUi = (statusOverride = null) => {
      const editModelId = $("vh-layers-edit-model")?.value || "ideogram46";
      const canRegen = isModelUsable(editModelId, "edit_models");
      const hasSrc = Boolean(layersData?.has_sources);
      const isDirty = Boolean(layersData?.dirty);
      if ($("vh-layers-cpu-note")) $("vh-layers-cpu-note").hidden = canRegen || !hasSrc;
      if ($("vh-layers-dirty-pill")) $("vh-layers-dirty-pill").hidden = !isDirty;
      if ($("vh-layers-regen-bar")) $("vh-layers-regen-bar").hidden = !hasSrc;
      const rebundleBtn = $("btn-vh-layers-rebundle");
      if (rebundleBtn) {
        rebundleBtn.hidden = !hasSrc;
        rebundleBtn.disabled = layersBusy || !hasSrc;
        rebundleBtn.textContent = layersBusy
          ? "Working…"
          : (isDirty ? "Rebundle .bcpuppet *" : "Rebundle .bcpuppet");
      }
      const selBtn = $("btn-vh-layers-regen-sel");
      if (selBtn) {
        const cnt = layersSelected.size;
        selBtn.disabled = !canRegen || layersBusy || cnt === 0;
        selBtn.textContent = layersBusy ? "Regenerating…" : `Regenerate Selected (${cnt})`;
      }
      if ($("btn-vh-layers-clear")) $("btn-vh-layers-clear").disabled = layersBusy || layersSelected.size === 0;
      if ($("vh-layers-note")) $("vh-layers-note").disabled = layersBusy;
      if ($("vh-layers-edit-model")) $("vh-layers-edit-model").disabled = layersBusy;
      $("vh-layers-tab-seg")?.querySelectorAll("button[data-tab]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.tab === layersTab));
        if (b.dataset.tab === "sources") b.disabled = !hasSrc;
      });
      if ($("vh-layers-hint")) {
        $("vh-layers-hint").textContent = layersTab === "cuts"
          ? "Inspect transparent .bcpuppet cuts (checkerboard shows alpha & green edges). Regenerate any bad layer, then click Rebundle .bcpuppet when all look good."
          : "Raw source edits used to build .bcpuppet. Regenerating updates the raw layer without rebundling—click Rebundle .bcpuppet when ready.";
      }
      if (statusOverride !== null && $("vh-layers-status")) {
        $("vh-layers-status").textContent = statusOverride;
      }
    };

    const runRegenerateLayers = async (keys) => {
      if (layersBusy || !layersData?.avatar_id || !keys?.length) return;
      const avatarId = layersData.avatar_id;
      const customNote = ($("vh-layers-note")?.value || "").trim();
      const editModel = $("vh-layers-edit-model")?.value || "ideogram46";
      layersBusy = true;
      syncLayersUi(`Regenerating ${keys.length} layer${keys.length > 1 ? "s" : ""}…`);
      renderLayersGrid();
      try {
        const started = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/regenerate`, {
          layers: keys,
          custom_note: customNote,
          edit_model: editModel,
          rebundle: false,
        });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Regenerating…";
          const pct = typeof r?.progress?.percent === "number" ? ` (${r.progress.percent}%)` : "";
          if ($("vh-layers-status")) $("vh-layers-status").textContent = `${st}${pct}`;
        });
        const res = done?.result || {};
        if (Array.isArray(res.avatars)) catalog = res.avatars;
        if (res.layers) layersData = res.layers;
        layersRev = Date.now();
        layersSelected.clear();
        // Switch to Source Edits so the user can immediately inspect the regenerated raw layer(s) before rebundling
        layersTab = "sources";
        syncLayersUi("Regenerated · click Rebundle .bcpuppet when ready");
        toast?.(res.status || "Layer(s) regenerated! Click Rebundle .bcpuppet when ready.");
      } catch (err) {
        syncLayersUi("Failed");
        throw err;
      } finally {
        layersBusy = false;
        syncLayersUi();
        renderLayersGrid();
      }
    };

    const runRebundle = async () => {
      if (layersBusy || !layersData?.avatar_id || !layersData?.has_sources) return;
      const avatarId = layersData.avatar_id;
      layersBusy = true;
      syncLayersUi("Re-slicing & rebundling .bcpuppet…");
      renderLayersGrid();
      try {
        const res = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/rebundle`, {});
        if (Array.isArray(res.avatars)) catalog = res.avatars;
        if (res.layers) layersData = res.layers;
        layersRev = Date.now();
        await selectHost(avatarId, { forceReload: true });
        layersTab = "cuts";
        syncLayersUi("Rebundled ✓");
        toast?.(res.status || "Rebundled .bcpuppet!");
      } catch (err) {
        syncLayersUi(err.message || "Rebundle failed");
        throw err;
      } finally {
        layersBusy = false;
        syncLayersUi();
        renderLayersGrid();
      }
    };

    const renderLayersGrid = () => {
      const grid = $("vh-layers-grid");
      if (!grid) return;
      const editModelId = $("vh-layers-edit-model")?.value || "ideogram46";
      const canGpu = isModelUsable(editModelId, "edit_models");
      const hasSrc = Boolean(layersData?.has_sources);
      const vq = layersRev || Date.now();

      if (layersTab === "cuts") {
        const cuts = layersData?.cuts || [];
        if (!cuts.length) {
          grid.replaceChildren(h("div", {
            class: "small muted",
            style: "grid-column:1/-1;padding:24px;text-align:center",
            text: "No sliced cuts found inside this .bcpuppet package.",
          }));
          return;
        }
        grid.replaceChildren(...cuts.map((cut) => {
          const srcKey = cut.source_key || "";
          const canRegen = Boolean(hasSrc && srcKey);
          return h("div", { class: "vh-layer-card" }, [
            h("div", { class: "vh-layer-head" }, [
              h("span", { text: cut.label, title: `${cut.label} (${cut.texture})` }),
              h("span", { class: "small muted mono", text: `${cut.w}×${cut.h}` }),
            ]),
            h("div", { class: "vh-layer-thumb is-checker" }, [
              cut.image_url
                ? h("img", { src: `${cut.image_url}?v=${vq}`, alt: cut.label, loading: "lazy" })
                : h("span", { class: "small muted", text: "Missing" }),
            ]),
            h("div", { class: "vh-layer-actions" }, [
              h("span", { class: "small muted mono", text: srcKey || cut.id, title: cut.texture }),
              canRegen
                ? h("button", {
                    type: "button",
                    class: "btn compact",
                    disabled: layersBusy || !canGpu,
                    text: `Regen ${srcKey}`,
                    title: `Regenerate raw '${srcKey}' source layer (does not rebundle until you click Rebundle .bcpuppet)`,
                    onClick: safely(() => runRegenerateLayers([srcKey])),
                  })
                : null,
            ]),
          ]);
        }));
        return;
      }

      const layers = layersData?.layers || [];
      if (!layers.length) {
        grid.replaceChildren(h("div", {
          class: "small muted",
          style: "grid-column:1/-1;padding:24px;text-align:center",
          text: "No saved source layers found for this virtual host.",
        }));
        return;
      }
      grid.replaceChildren(...layers.map((layer) => {
        const isEditable = Boolean(layer.editable);
        const isSel = isEditable && layersSelected.has(layer.key);
        const cb = isEditable ? h("input", {
          type: "checkbox",
          checked: isSel,
          disabled: layersBusy || !canGpu,
        }) : null;
        if (cb) {
          cb.addEventListener("change", () => {
            if (cb.checked) layersSelected.add(layer.key);
            else layersSelected.delete(layer.key);
            syncLayersUi();
            renderLayersGrid();
          });
        }
        return h("div", {
          class: `vh-layer-card${isSel ? " is-selected" : ""}${!isEditable ? " is-reference" : ""}`,
        }, [
          h("div", { class: "vh-layer-head" }, [
            isEditable
              ? h("label", {}, [cb, h("span", { text: layer.label, title: layer.label })])
              : h("span", { text: layer.label, title: layer.label }),
          ]),
          h("div", { class: "vh-layer-thumb" }, [
            layer.exists && layer.image_url
              ? h("img", { src: `${layer.image_url}?v=${vq}`, alt: layer.label, loading: "lazy" })
              : h("span", { class: "small muted", text: "Not generated yet" }),
          ]),
          h("div", { class: "vh-layer-actions" }, [
            h("span", { class: "small muted mono", text: layer.key }),
            isEditable
              ? h("button", {
                  type: "button",
                  class: "btn compact",
                  disabled: layersBusy || !canGpu,
                  text: layer.exists ? "Regenerate" : "+ Generate",
                  onClick: safely(() => runRegenerateLayers([layer.key])),
                })
              : h("span", { class: "pill quiet-pill", text: "Base" }),
          ]),
        ]);
      }));
    };

    const openLayersModal = safely(async () => {
      const cur = catalog.find((a) => a.id === selectedId);
      if (!cur || cur.source !== "custom") return;
      if ($("vh-layers-host-pill")) $("vh-layers-host-pill").textContent = cur.name;
      if ($("vh-layers-status")) $("vh-layers-status").textContent = "Loading layers…";
      if ($("vh-layers-modal")) $("vh-layers-modal").hidden = false;
      layersSelected.clear();
      layersTab = "cuts";
      layersRev = Date.now();
      layersData = await req("GET", `/avatars/${encodeURIComponent(cur.id)}/layers`);
      syncLayersUi("");
      renderLayersGrid();
    });
    const closeLayersModal = () => {
      if ($("vh-layers-modal")) $("vh-layers-modal").hidden = true;
    };

    $("btn-vh-edit-layers")?.addEventListener("click", openLayersModal);
    $("btn-close-vh-layers")?.addEventListener("click", closeLayersModal);
    $("vh-layers-modal")?.addEventListener("click", (e) => {
      if (e.target === $("vh-layers-modal") && !layersBusy) closeLayersModal();
    });
    $("vh-layers-tab-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-tab]");
      if (!btn || btn.disabled) return;
      layersTab = btn.dataset.tab;
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-rebundle")?.addEventListener("click", safely(() => runRebundle()));
    $("vh-layers-edit-model")?.addEventListener("change", () => {
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-clear")?.addEventListener("click", () => {
      layersSelected.clear();
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-regen-sel")?.addEventListener("click", safely(async () => {
      if (!layersSelected.size) return;
      await runRegenerateLayers(Array.from(layersSelected));
    }));

    $("btn-vh-rename")?.addEventListener("click", safely(async () => {
      const cur = catalog.find((a) => a.id === selectedId);
      if (!cur || cur.source !== "custom") return;
      const next = window.prompt("Rename virtual host:", cur.name);
      if (!next || !next.trim() || next.trim() === cur.name) return;
      const res = await req("PATCH", `/avatars/${encodeURIComponent(cur.id)}`, { name: next.trim() });
      if (Array.isArray(res.avatars)) catalog = res.avatars;
      await selectHost(cur.id);
      toast?.(res.status || "Renamed virtual host.");
    }));

    $("btn-vh-delete")?.addEventListener("click", safely(async () => {
      const cur = catalog.find((a) => a.id === selectedId);
      if (!cur || cur.source !== "custom") return;
      if (!window.confirm(`Delete custom virtual host "${cur.name}"?`)) return;
      const res = await req("DELETE", `/avatars/${encodeURIComponent(cur.id)}`);
      if (Array.isArray(res.avatars)) catalog = res.avatars;
      await selectHost(catalog[0]?.id || "");
      toast?.(res.status || "Deleted virtual host.");
    }));

    $("btn-vh-retry")?.addEventListener("click", safely(() => selectHost(selectedId, { forceReload: true })));
    $("btn-vh-demo")?.addEventListener("click", () => {
      const pv = ensureStage();
      if (!pv) return;
      if (pv.playing) pv.stop();
      else pv.playDemoSpeech(5.5);
    });
    $("btn-vh-smile")?.addEventListener("click", () => ensureStage()?.triggerReaction("smile", 2.0, -4));
    $("btn-vh-surprised")?.addEventListener("click", () => ensureStage()?.triggerReaction("surprised", 1.6, 3));
    $("vh-flip-x")?.addEventListener("change", (e) => {
      flipX = Boolean(e.target.checked);
      if (selectedId) selectHost(selectedId);
    });

    const openModal = () => {
      if ($("vh-creator-modal")) $("vh-creator-modal").hidden = false;
      syncCreatorButtons();
    };
    const closeModal = () => {
      if ($("vh-creator-modal")) $("vh-creator-modal").hidden = true;
    };
    $("btn-vh-open-creator")?.addEventListener("click", openModal);
    $("btn-close-vh-creator")?.addEventListener("click", closeModal);
    $("vh-creator-modal")?.addEventListener("click", (e) => {
      if (e.target === $("vh-creator-modal")) closeModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && $("vh-creator-modal") && !$("vh-creator-modal").hidden) closeModal();
      if (e.key === "Escape" && $("vh-layers-modal") && !$("vh-layers-modal").hidden && !layersBusy) closeLayersModal();
    });

    $("vh-create-style")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-model")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-edit-model")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-source-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-src]");
      if (!btn || busy) return;
      setSourceMode(btn.dataset.src);
    });
    $("vh-create-ref")?.addEventListener("change", (e) => {
      if ($("vh-create-mode-badge")) $("vh-create-mode-badge").textContent = e.target.files?.[0] ? "I2I Reference" : "T2I";
    });
    $("btn-vh-copy-prompt")?.addEventListener("click", safely(() => copyPrompt()));
    $("btn-vh-copy-prompt-import")?.addEventListener("click", safely(() => copyPrompt({ forceI2i: Boolean($("vh-create-copy-i2i")?.checked) })));

    $("vh-create-upload-base")?.addEventListener("change", safely(async (e) => {
      const file = e.target.files?.[0];
      if (!file || busy) return;
      selectedMediaPath = "";
      renderMediaGrid();
      const form = new FormData();
      form.append("file", file);
      form.append("style", $("vh-create-style")?.value || "anime");
      form.append("custom_aspect", $("vh-create-custom-aspect")?.value || "2:3");
      busy = "import";
      syncCreatorButtons("Loading uploaded portrait…");
      try {
        const res = await req("POST", "/avatars/create/import-base", form, { form: true });
        applyDraftPreview(res);
        toast?.(res.status || "Base portrait uploaded!");
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = "Failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-create-media-refresh")?.addEventListener("click", safely(() => loadMediaLibrary($("vh-create-media-search")?.value || "")));
    let searchTimer = null;
    $("vh-create-media-search")?.addEventListener("input", (e) => {
      if (searchTimer) clearTimeout(searchTimer);
      const val = e.target.value || "";
      searchTimer = setTimeout(() => loadMediaLibrary(val), 220);
    });

    $("btn-vh-create-base")?.addEventListener("click", safely(async () => {
      if (busy) return;
      const prompt = ($("vh-create-prompt")?.value || "").trim();
      const refFile = $("vh-create-ref")?.files?.[0] || null;
      if (!prompt && !refFile) {
        toast?.("Enter a character description or choose a reference image first.", true);
        return;
      }
      const form = new FormData();
      form.append("prompt", prompt);
      form.append("style", $("vh-create-style")?.value || "anime");
      form.append("custom_style", ($("vh-create-custom-style")?.value || "").trim());
      form.append("custom_aspect", $("vh-create-custom-aspect")?.value || "2:3");
      form.append("base_model", $("vh-create-model")?.value || "qwen_image21");
      if (refFile) form.append("reference_image", refFile);
      busy = "base";
      syncCreatorButtons("Generating base portrait…");
      try {
        const started = await req("POST", "/avatars/create/base", form, { form: true });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Generating…";
          if ($("vh-create-status")) $("vh-create-status").textContent = st;
        });
        const res = done?.result || {};
        if (res.draft) {
          applyDraftPreview(res);
          toast?.(res.status || "Base portrait generated!");
        }
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = "Failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-create-build")?.addEventListener("click", safely(async () => {
      if (busy || !draft?.draft_id) {
        if (!draft?.draft_id) toast?.("Generate, upload, or select a base portrait first.", true);
        return;
      }
      const name = ($("vh-create-name")?.value || "AI Host").trim();
      const expr = $("vh-create-expr")?.value || "standard";
      const editModel = $("vh-create-edit-model")?.value || "ideogram46";
      busy = "build";
      syncCreatorButtons("Starting layer edits…");
      try {
        const started = await req("POST", "/avatars/create/build", {
          draft_id: draft.draft_id,
          name,
          expression_preset: expr,
          edit_model: editModel,
        });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Building layers…";
          const pct = typeof r?.progress?.percent === "number" ? ` (${r.progress.percent}%)` : "";
          if ($("vh-create-status")) $("vh-create-status").textContent = `${st}${pct}`;
        });
        const res = done?.result || {};
        if (Array.isArray(res.avatars)) catalog = res.avatars;
        await selectHost(res.avatar?.id || catalog[0]?.id || "");
        if ($("vh-create-status")) $("vh-create-status").textContent = "Packed ✓";
        toast?.(res.status || `Created virtual host '${name}'!`);
        closeModal();
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = "Failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));
  };

  return {
    async show() {
      bindOnce();
      if ($("virtual-hosts-workspace")) $("virtual-hosts-workspace").hidden = false;
      await refresh();
    },
    hide() {
      if ($("virtual-hosts-workspace")) $("virtual-hosts-workspace").hidden = true;
      stagePreview?.stop();
    },
    refresh,
  };
}
