"use strict";

// Shared in-page Virtual Host Avatar Selector Popup + AI Avatar Creator for Podcast & Sound Stage.
window.H3AvatarPicker = (() => {
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = String(v);
      else if (k === "text") node.textContent = String(v);
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
      else if (k in node && k !== "list" && k !== "type" && k !== "role") {
        try { node[k] = v; } catch { node.setAttribute(k, String(v)); }
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function createPicker({ apiBase = "/soundstage/api", onCatalogChange = () => {} } = {}) {
    let catalog = [];
    let catalogLoaded = false;
    let catalogPromise = null;
    let filter = "all";
    let search = "";
    let activeOpts = null;
    let currentCfg = { avatar_id: "", enabled: true, flip_x: false };
    let preview = null;
    let modal = null;
    let creatorModal = null;
    let creatorDraft = null;
    let creatorConfig = null;
    let creatorBusy = false;

    async function loadCatalog(force = false) {
      if (catalogLoaded && !force) return catalog;
      if (catalogPromise && !force) return catalogPromise;
      catalogPromise = (async () => {
        const res = await fetch(`${apiBase}/avatars`, { cache: "no-store" });
        if (!res.ok) throw new Error(`Failed to load avatars (${res.status})`);
        const data = await res.json();
        catalog = Array.isArray(data.avatars) ? data.avatars : [];
        catalogLoaded = true;
        onCatalogChange(catalog);
        return catalog;
      })();
      try {
        return await catalogPromise;
      } finally {
        catalogPromise = null;
      }
    }

    function getCatalog() {
      return catalog;
    }

    function findAvatar(id) {
      return catalog.find((a) => a.id === id) || null;
    }

    function thumbUrl(id) {
      return id ? `${apiBase}/avatars/${encodeURIComponent(id)}/thumb` : "";
    }

    function ensureModal() {
      if (modal) return modal;
      const backdrop = el("div", {
        class: "h3-av-backdrop",
        id: "h3-avatar-picker-modal",
        role: "dialog",
        "aria-modal": "true",
        "aria-labelledby": "h3-av-picker-title",
        hidden: true,
      });

      const titleEl = el("strong", { id: "h3-av-picker-title", text: "Choose Virtual Host Avatar" });
      const speakerPill = el("span", { class: "h3-av-speaker-pill" });
      const closeBtn = el("button", {
        type: "button",
        class: "h3-av-close",
        "aria-label": "Close avatar selector",
        title: "Close (Esc)",
        text: "✕",
        onclick: () => close(),
      });

      const searchInput = el("input", {
        type: "search",
        class: "h3-av-search",
        placeholder: "Search avatars by name, style, or look…",
        "aria-label": "Search avatars",
        oninput: (e) => {
          search = e.target.value || "";
          renderGrid();
        },
      });
      const filtersWrap = el("div", { class: "h3-av-filters", role: "group", "aria-label": "Filter avatars" });
      const uploadInput = el("input", {
        type: "file",
        accept: ".bcpuppet,.zip",
        hidden: true,
        onchange: (e) => handleUpload(e),
      });
      const uploadLabel = el("label", { class: "h3-av-btn", title: "Import a custom .bcpuppet package" }, "+ Upload", uploadInput);
      const createBtn = el("button", {
        type: "button",
        class: "h3-av-btn h3-av-btn-primary",
        text: "✨ Create AI Avatar",
        onclick: () => {
          if (typeof activeOpts?.onCreateAI === "function") {
            const cb = activeOpts.onCreateAI;
            close();
            cb();
          } else {
            openCreator();
          }
        },
      });

      const gridEl = el("div", { class: "h3-av-grid", role: "listbox", "aria-label": "Virtual host avatars" });
      const previewCanvas = el("canvas", { class: "avatar-canvas" });
      const stageEmpty = el("div", { class: "h3-av-stage-empty", text: "Select an avatar to preview" });
      const stageBox = el("div", { class: "h3-av-stage" }, previewCanvas, stageEmpty);

      const tryBtn = el("button", {
        type: "button",
        class: "h3-av-btn h3-av-btn-primary",
        text: "▶ Try with Voice",
        onclick: () => handleAudition(),
      });
      const smileBtn = el("button", {
        type: "button",
        class: "h3-av-btn",
        text: "☺ Smile",
        title: "Test smile expression",
        onclick: () => preview?.triggerReaction("smile", 1.5, -3),
      });
      const reactBtn = el("button", {
        type: "button",
        class: "h3-av-btn",
        text: "😮 React",
        title: "Test surprised expression",
        onclick: () => preview?.triggerReaction("surprised", 1.4, 3),
      });
      const auditionBtns = el("div", { class: "h3-av-audition-btns" }, tryBtn, smileBtn, reactBtn);

      const enabledInput = el("input", {
        type: "checkbox",
        onchange: () => {
          currentCfg.enabled = enabledInput.checked;
          emitSelection();
        },
      });
      const flipInput = el("input", {
        type: "checkbox",
        onchange: () => {
          currentCfg.flip_x = flipInput.checked;
          syncPreview();
          emitSelection();
        },
      });
      const togglesEl = el("div", { class: "h3-av-toggles" },
        el("label", {}, enabledInput, "Show on stage"),
        el("label", {}, flipInput, "Flip"),
      );
      const infoEl = el("div", { class: "h3-av-info" });
      const hintEl = el("div", { class: "h3-av-info" });

      const footStatus = el("span", { class: "h3-av-foot-status" });
      const doneBtn = el("button", {
        type: "button",
        class: "h3-av-btn h3-av-btn-primary",
        text: "Done",
        onclick: () => close(),
      });

      const dialog = el("div", { class: "h3-av-dialog" },
        el("div", { class: "h3-av-head" },
          el("div", { class: "h3-av-head-title" }, titleEl, speakerPill),
          closeBtn,
        ),
        el("div", { class: "h3-av-toolbar" },
          searchInput,
          filtersWrap,
          el("div", { class: "h3-av-actions" }, uploadLabel, createBtn),
        ),
        el("div", { class: "h3-av-body" },
          el("div", { class: "h3-av-grid-wrap" }, gridEl),
          el("aside", { class: "h3-av-side" }, stageBox, auditionBtns, togglesEl, infoEl, hintEl),
        ),
        el("div", { class: "h3-av-foot" }, footStatus, doneBtn),
      );

      backdrop.append(dialog);
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) close();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          if (creatorModal && !creatorModal.backdrop.hidden) {
            closeCreator();
          } else if (!backdrop.hidden) {
            close();
          }
        }
      });
      document.body.append(backdrop);

      if (window.H3PodcastAvatar) {
        preview = window.H3PodcastAvatar.createSingleHostPreview({
          canvas: previewCanvas,
          apiBase,
          onStateChange(playing, mode) {
            tryBtn.textContent = playing ? "■ Stop" : "▶ Try with Voice";
            if (playing && mode === "demo") {
              hintEl.textContent = "Playing 5 s synthetic lip-sync demo…";
            } else if (playing) {
              hintEl.textContent = "Auditioning with speaker voice…";
            } else {
              updateAuditionHint();
            }
          },
        });
        preview.startLoop();
      }

      modal = {
        backdrop,
        speakerPill,
        searchInput,
        filtersWrap,
        gridEl,
        stageEmpty,
        auditionBtns,
        tryBtn,
        enabledInput,
        flipInput,
        infoEl,
        hintEl,
        footStatus,
        uploadInput,
      };
      return modal;
    }

    function updateAuditionHint() {
      if (!modal) return;
      if (activeOpts?.previewHint) {
        modal.hintEl.textContent = activeOpts.previewHint;
      } else if (activeOpts?.previewAudioUrl) {
        modal.hintEl.textContent = "Click Try with Voice to audition with this speaker's voice clip.";
      } else {
        modal.hintEl.textContent = "No voice clip yet — clicking Try runs a 5 s lip-sync demo.";
      }
    }

    function syncPreview() {
      if (!modal) return;
      const hasId = Boolean(currentCfg.avatar_id);
      modal.stageEmpty.hidden = hasId;
      modal.auditionBtns.hidden = !hasId;
      modal.enabledInput.checked = Boolean(currentCfg.enabled);
      modal.flipInput.checked = Boolean(currentCfg.flip_x);
      const meta = findAvatar(currentCfg.avatar_id);
      if (meta) {
        modal.infoEl.textContent = `${meta.name}${meta.zh ? ` · ${meta.zh}` : ""}${meta.look ? ` — ${meta.look}` : ""}`;
        modal.footStatus.textContent = `Selected: ${meta.name}${meta.zh ? ` · ${meta.zh}` : ""} (${meta.source === "custom" ? "Custom" : meta.style || "preset"})`;
      } else if (currentCfg.avatar_id) {
        modal.infoEl.textContent = currentCfg.avatar_id;
        modal.footStatus.textContent = `Selected: ${currentCfg.avatar_id}`;
      } else {
        modal.infoEl.textContent = "No avatar assigned. This speaker will appear as text-only subtitles.";
        modal.footStatus.textContent = "Selected: None (no avatar)";
      }
      updateAuditionHint();
      if (preview) {
        preview.setHost(hasId ? currentCfg : { avatar_id: "" });
      }
    }

    function emitSelection() {
      if (typeof activeOpts?.onSelect === "function") {
        activeOpts.onSelect({ ...currentCfg });
      }
    }

    function renderFilters() {
      if (!modal) return;
      const hasCustom = catalog.some((a) => a.source === "custom");
      const styles = new Set(catalog.map((a) => a.style).filter(Boolean));
      const defs = [
        ["all", `All (${catalog.length})`],
        ...(styles.has("anime") ? [["anime", "Anime"]] : []),
        ...(styles.has("chibi") ? [["chibi", "Chibi"]] : []),
        ...(hasCustom ? [["custom", "Custom"]] : []),
      ];
      if (!defs.some(([k]) => k === filter)) filter = "all";
      modal.filtersWrap.replaceChildren(
        ...defs.map(([key, label]) =>
          el("button", {
            type: "button",
            class: "h3-av-pill",
            "aria-pressed": String(filter === key),
            text: label,
            onclick: () => {
              filter = key;
              renderFilters();
              renderGrid();
            },
          }),
        ),
      );
    }

    function renderGrid() {
      if (!modal) return;
      const q = search.trim().toLowerCase();
      const filtered = catalog.filter((a) => {
        if (filter === "custom" && a.source !== "custom") return false;
        if (filter !== "all" && filter !== "custom" && a.style !== filter) return false;
        if (!q) return true;
        const hay = `${a.name || ""} ${a.zh || ""} ${a.id || ""} ${a.style || ""} ${a.look || ""}`.toLowerCase();
        return hay.includes(q);
      });

      const selectId = (id) => {
        currentCfg.avatar_id = id || "";
        if (id) currentCfg.enabled = true;
        renderGrid();
        syncPreview();
        emitSelection();
      };

      const tiles = [
        el("button", {
          type: "button",
          role: "option",
          "aria-selected": String(!currentCfg.avatar_id),
          class: `h3-av-tile${!currentCfg.avatar_id ? " is-selected" : ""}`,
          title: "No avatar for this speaker",
          onclick: () => selectId(""),
        },
          el("div", { class: "h3-av-tile-none" }, el("span", { text: "○" }), el("span", { text: "None" })),
          el("div", { class: "h3-av-tile-meta" }, el("span", { class: "h3-av-tile-name", text: "No avatar" })),
          !currentCfg.avatar_id ? el("span", { class: "h3-av-tile-check", text: "✓", "aria-hidden": "true" }) : null,
        ),
        ...filtered.map((a) => {
          const isSel = currentCfg.avatar_id === a.id;
          return el("button", {
            type: "button",
            role: "option",
            "aria-selected": String(isSel),
            class: `h3-av-tile${isSel ? " is-selected" : ""}`,
            title: `${a.name}${a.zh ? ` · ${a.zh}` : ""}${a.look ? ` — ${a.look}` : ""}`,
            onclick: () => selectId(a.id),
          },
            el("img", {
              class: "h3-av-tile-img",
              src: thumbUrl(a.id),
              alt: a.name || a.id,
              loading: "lazy",
            }),
            el("div", { class: "h3-av-tile-meta" },
              el("span", { class: "h3-av-tile-name", text: a.name || a.id }),
              el("span", { class: "h3-av-tile-tag", text: a.source === "custom" ? "★" : a.style === "chibi" ? "Q" : (a.zh || "") }),
            ),
            isSel ? el("span", { class: "h3-av-tile-check", text: "✓", "aria-hidden": "true" }) : null,
          );
        }),
      ];
      modal.gridEl.replaceChildren(...tiles);
    }

    async function handleAudition() {
      if (!preview || !currentCfg.avatar_id) return;
      if (preview.playing) {
        preview.stop();
        return;
      }
      const audioUrl = typeof activeOpts?.getPreviewAudioUrl === "function"
        ? activeOpts.getPreviewAudioUrl()
        : activeOpts?.previewAudioUrl;
      if (audioUrl) {
        try {
          await preview.playAudioUrl(audioUrl);
          return;
        } catch {
          // Fallback to demo speech if audio fails
        }
      }
      preview.playDemoSpeech(5.0);
    }

    async function handleUpload(e) {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      if (typeof activeOpts?.onUpload === "function") {
        await activeOpts.onUpload(file);
        await loadCatalog(true);
        renderFilters();
        renderGrid();
        syncPreview();
        return;
      }
      modal.footStatus.textContent = "Uploading .bcpuppet…";
      const fd = new FormData();
      fd.append("file", file);
      if (activeOpts?.projectId) fd.append("project_id", activeOpts.projectId);
      if (activeOpts?.role) fd.append("role", activeOpts.role);
      try {
        const res = await fetch(`${apiBase}/avatars/upload`, { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
        if (Array.isArray(data.avatars)) {
          catalog = data.avatars;
          catalogLoaded = true;
          onCatalogChange(catalog);
        } else {
          await loadCatalog(true);
        }
        const newId = data.avatar?.id;
        if (newId) {
          currentCfg.avatar_id = newId;
          currentCfg.enabled = true;
          emitSelection();
        }
        renderFilters();
        renderGrid();
        syncPreview();
      } catch (err) {
        modal.footStatus.textContent = err.message || "Upload failed.";
      }
    }

    // ---- Built-in AI Avatar Creator Modal (used by Sound Stage) ----
    async function pollRun(runId, onProgress) {
      let delay = 900;
      for (let i = 0; i < 600; i++) {
        await new Promise((r) => setTimeout(r, delay));
        const res = await fetch(`${apiBase}/runs/${encodeURIComponent(runId)}`, { cache: "no-store" });
        if (!res.ok) throw new Error(`Job status failed (${res.status})`);
        const data = await res.json();
        const run = data.run || data;
        if (onProgress) onProgress(run);
        if (!run.active) {
          if (run.error) throw new Error(run.error);
          return run;
        }
        delay = Math.min(2000, delay + 100);
      }
      throw new Error("Timed out waiting for avatar generation.");
    }

    function ensureCreatorModal() {
      if (creatorModal) return creatorModal;
      const backdrop = el("div", {
        class: "h3-av-backdrop",
        id: "h3-avatar-creator-modal",
        role: "dialog",
        "aria-modal": "true",
        "aria-labelledby": "h3-av-creator-title",
        hidden: true,
      });

      const nameInput = el("input", { type: "text", placeholder: "Character name (e.g. Elena)" });
      const promptInput = el("textarea", { rows: 4, placeholder: "Describe appearance: hair, eyes, outfit, vibe…" });
      const styleSelect = el("select", {});
      const baseModelSelect = el("select", {});
      const editModelSelect = el("select", {});
      const exprSelect = el("select", {});
      const baseUploadInput = el("input", { type: "file", accept: "image/png,image/jpeg,image/webp", hidden: true });
      const baseUploadLabel = el("label", { class: "h3-av-btn" }, "Import Base Image", baseUploadInput);

      const genBaseBtn = el("button", { type: "button", class: "h3-av-btn h3-av-btn-primary", text: "1. Generate Base Portrait" });
      const buildBtn = el("button", { type: "button", class: "h3-av-btn h3-av-btn-primary", text: "2. Build Animated Avatar", disabled: true });
      const draftBox = el("div", { class: "h3-av-draft-box", text: "Generate or import a base portrait first." });
      const progressBox = el("div", { class: "h3-av-progress", hidden: true });

      const setProgress = (msg, isError = false) => {
        progressBox.hidden = !msg;
        progressBox.textContent = msg || "";
        progressBox.classList.toggle("is-error", Boolean(isError));
      };

      const setBusy = (busy) => {
        creatorBusy = busy;
        genBaseBtn.disabled = busy;
        buildBtn.disabled = busy || !creatorDraft;
      };

      baseUploadInput.addEventListener("change", async (e) => {
        const file = e.target.files?.[0];
        e.target.value = "";
        if (!file || creatorBusy) return;
        setBusy(true);
        setProgress("Importing base portrait…");
        try {
          const fd = new FormData();
          fd.append("file", file);
          fd.append("style", styleSelect.value || "anime");
          const res = await fetch(`${apiBase}/avatars/create/import-base`, { method: "POST", body: fd });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || "Could not import base portrait.");
          creatorDraft = data.draft;
          draftBox.replaceChildren(el("img", { src: `${data.preview_url}?t=${Date.now()}`, alt: "Base portrait" }));
          setProgress("Base portrait imported! Now click Build Animated Avatar.");
        } catch (err) {
          setProgress(err.message || "Import failed.", true);
        } finally {
          setBusy(false);
        }
      });

      genBaseBtn.addEventListener("click", async () => {
        if (creatorBusy) return;
        const prompt = promptInput.value.trim();
        if (!prompt) {
          setProgress("Enter a character appearance description first.", true);
          return;
        }
        setBusy(true);
        setProgress("Starting base portrait generation…");
        try {
          const fd = new FormData();
          fd.append("prompt", prompt);
          fd.append("style", styleSelect.value || "anime");
          fd.append("base_model", baseModelSelect.value || "");
          fd.append("project_id", activeOpts?.projectId || "soundstage");
          const res = await fetch(`${apiBase}/avatars/create/base`, { method: "POST", body: fd });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || "Could not start base generation.");
          const run = await pollRun(data.run.id, (r) => setProgress(r.stage || r.status || "Generating base portrait…"));
          if (!run.result?.draft) throw new Error("No draft returned.");
          creatorDraft = run.result.draft;
          draftBox.replaceChildren(el("img", { src: `${run.result.preview_url}?t=${Date.now()}`, alt: "Base portrait" }));
          setProgress(run.result.status || "Base portrait ready! Click Build Animated Avatar.");
        } catch (err) {
          setProgress(err.message || "Base portrait generation failed.", true);
        } finally {
          setBusy(false);
        }
      });

      buildBtn.addEventListener("click", async () => {
        if (creatorBusy || !creatorDraft) return;
        setBusy(true);
        setProgress("Building animated avatar layers…");
        try {
          const res = await fetch(`${apiBase}/avatars/create/build`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              draft_id: creatorDraft.draft_id,
              name: nameInput.value.trim() || activeOpts?.speakerName || "Character",
              expression_preset: exprSelect.value || "standard",
              edit_model: editModelSelect.value || "",
              project_id: activeOpts?.projectId || "",
              role: activeOpts?.role || "",
            }),
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || "Could not start avatar build.");
          const run = await pollRun(data.run.id, (r) => {
            const pct = Number.isFinite(r.percent) ? ` (${r.percent}%)` : "";
            setProgress(`${r.stage || r.status || "Building layers…"}${pct}`);
          });
          const created = run.result?.avatar;
          if (Array.isArray(run.result?.avatars)) {
            catalog = run.result.avatars;
            catalogLoaded = true;
            onCatalogChange(catalog);
          } else {
            await loadCatalog(true);
          }
          if (created?.id) {
            currentCfg.avatar_id = created.id;
            currentCfg.enabled = true;
            emitSelection();
          }
          closeCreator();
          renderFilters();
          renderGrid();
          syncPreview();
        } catch (err) {
          setProgress(err.message || "Avatar build failed.", true);
        } finally {
          setBusy(false);
        }
      });

      const dialog = el("div", { class: "h3-av-dialog h3-av-creator-dialog" },
        el("div", { class: "h3-av-head" },
          el("div", { class: "h3-av-head-title" }, el("strong", { id: "h3-av-creator-title", text: "✨ Create AI Character Avatar" })),
          el("button", { type: "button", class: "h3-av-close", "aria-label": "Close AI creator", text: "✕", onclick: () => closeCreator() }),
        ),
        el("div", { class: "h3-av-creator-body" },
          el("div", { class: "h3-av-form" },
            el("label", { class: "h3-av-field" }, el("span", { text: "Character Name" }), nameInput),
            el("label", { class: "h3-av-field" }, el("span", { text: "Appearance Prompt" }), promptInput),
            el("label", { class: "h3-av-field" }, el("span", { text: "Art Style" }), styleSelect),
            el("label", { class: "h3-av-field" }, el("span", { text: "Base Portrait Model" }), baseModelSelect),
            el("label", { class: "h3-av-field" }, el("span", { text: "Other layers · Partmap uses Nano Banana 3 (Gemini API)" }), editModelSelect),
            el("label", { class: "h3-av-field" }, el("span", { text: "Expressions" }), exprSelect),
            el("div", { class: "h3-av-audition-btns" }, genBaseBtn, baseUploadLabel),
          ),
          el("div", { class: "h3-av-creator-preview" },
            draftBox,
            progressBox,
            buildBtn,
          ),
        ),
      );
      backdrop.append(dialog);
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop && !creatorBusy) closeCreator();
      });
      document.body.append(backdrop);
      creatorModal = {
        backdrop, nameInput, promptInput, styleSelect, baseModelSelect, editModelSelect, exprSelect, draftBox, progressBox, buildBtn, setProgress,
      };
      return creatorModal;
    }

    async function openCreator(prefillOpts = null) {
      const m = ensureCreatorModal();
      const opts = prefillOpts || activeOpts || {};
      m.nameInput.value = opts.speakerName || "";
      m.promptInput.value = opts.description || "";
      creatorDraft = null;
      m.draftBox.textContent = "Generate or import a base portrait first.";
      m.buildBtn.disabled = true;
      m.setProgress("");
      m.backdrop.hidden = false;
      try {
        if (!creatorConfig) {
          const res = await fetch(`${apiBase}/avatars/create/config`, { cache: "no-store" });
          if (res.ok) creatorConfig = await res.json();
        }
        if (creatorConfig) {
          m.styleSelect.replaceChildren(...(creatorConfig.styles || []).map((s) => el("option", { value: s.id, text: s.label })));
          m.baseModelSelect.replaceChildren(...(creatorConfig.base_models || []).map((bm) =>
            el("option", { value: bm.id, selected: bm.id === creatorConfig.default_base_model, disabled: !bm.available, text: bm.available ? bm.label : `${bm.label} (unavailable)` }),
          ));
          m.editModelSelect.replaceChildren(...(creatorConfig.edit_models || []).map((em) =>
            el("option", { value: em.id, selected: em.id === creatorConfig.default_edit_model, disabled: !em.available, text: em.available ? em.label : `${em.label} (unavailable)` }),
          ));
          m.exprSelect.replaceChildren(...(creatorConfig.expression_presets || []).map((ep) =>
            el("option", { value: ep.id, selected: ep.id === "standard", text: ep.label }),
          ));
        }
      } catch (err) {
        m.setProgress(err.message || "Could not load creator config.", true);
      }
    }

    function closeCreator() {
      if (creatorModal && !creatorBusy) {
        creatorModal.backdrop.hidden = true;
      }
    }

    async function open(opts = {}) {
      activeOpts = opts;
      currentCfg = {
        avatar_id: String(opts.avatarId || "").trim(),
        enabled: opts.enabled !== false,
        flip_x: Boolean(opts.flipX),
      };
      const m = ensureModal();
      m.speakerPill.textContent = opts.speakerName || "Speaker";
      m.speakerPill.hidden = !opts.speakerName;
      m.searchInput.value = "";
      search = "";
      m.backdrop.hidden = false;
      m.footStatus.textContent = "Loading avatars…";
      try {
        await loadCatalog(Boolean(opts.refresh));
      } catch (err) {
        m.footStatus.textContent = err.message || "Could not load avatars.";
      }
      renderFilters();
      renderGrid();
      syncPreview();
      m.searchInput.focus();
    }

    function close() {
      preview?.stop();
      if (modal) modal.backdrop.hidden = true;
    }

    return {
      open,
      close,
      openCreator,
      loadCatalog,
      getCatalog,
      findAvatar,
      thumbUrl,
    };
  }

  return { createPicker };
})();
