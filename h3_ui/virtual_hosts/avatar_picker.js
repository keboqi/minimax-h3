"use strict";

// Shared virtual host selector for Podcast and Soundstage.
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
    const hosts = window.H3PodcastAvatar.createCatalog(apiBase, onCatalogChange);
    const { loadCatalog, setCatalog, findAvatar, thumbUrl } = hosts;
    let filter = "all";
    // The library may have changed in Avatar Studio while this tab was in the background.
    let refreshOnOpen = false;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) refreshOnOpen = true;
    });
    let search = "";
    let activeOpts = null;
    let currentCfg = { avatar_id: "", enabled: true, flip_x: false };
    let preview = null;
    let modal = null;

    function openCreator() {
      close();
      filter = "custom";
      refreshOnOpen = true;
      window.open("/avatar/?tab=virtual_hosts&create=1", "_blank", "noopener");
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
        text: "Create Virtual Host",
        title: "Create in Avatar Studio (opens in a new tab)",
        onclick: openCreator,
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
        if (e.key === "Escape" && !backdrop.hidden) close();
      });
      document.body.append(backdrop);

      if (window.H3PodcastAvatar) {
        preview = window.H3PodcastAvatar.createSingleHostPreview({
          canvas: previewCanvas,
          small: true,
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

    function defaultVoiceAudioUrl(meta) {
      const key = String(meta?.default_voice_key || "").trim();
      return key ? `${apiBase}/avatars/voices/audio?key=${encodeURIComponent(key)}` : "";
    }

    function updateAuditionHint() {
      if (!modal) return;
      const meta = findAvatar(currentCfg.avatar_id);
      if (activeOpts?.previewHint && activeOpts?.previewAudioUrl) {
        modal.hintEl.textContent = activeOpts.previewHint;
      } else if (activeOpts?.previewAudioUrl) {
        modal.hintEl.textContent = "Click Try with Voice to audition with this speaker's voice clip.";
      } else if (meta?.default_voice_key) {
        const label = meta.default_voice_key.includes("/")
          ? meta.default_voice_key.split("/").slice(1).join("/")
          : meta.default_voice_key;
        modal.hintEl.textContent = `Default host voice: ${label} — click Try with Voice to audition.`;
      } else if (activeOpts?.previewHint) {
        modal.hintEl.textContent = activeOpts.previewHint;
      } else {
        modal.hintEl.textContent = "No voice clip yet — clicking Try runs a 5 s lip-sync demo.";
      }
    }

    function syncPreview() {
      if (!modal || modal.backdrop.hidden) return;
      const hasId = Boolean(currentCfg.avatar_id);
      modal.stageEmpty.hidden = hasId;
      modal.auditionBtns.hidden = !hasId;
      modal.enabledInput.checked = Boolean(currentCfg.enabled);
      modal.flipInput.checked = Boolean(currentCfg.flip_x);
      const meta = findAvatar(currentCfg.avatar_id);
      if (meta) {
        const kindTag = meta.rig_type === "mesh_webgl2"
          ? "Next-Gen WebGL2"
          : (meta.source === "custom" ? "Custom" : (meta.style || "preset"));
        const voiceNote = meta.default_voice_key ? ` · Default voice: ${meta.default_voice_key}` : "";
        modal.infoEl.textContent = `${meta.name}${meta.zh ? ` · ${meta.zh}` : ""}${meta.look ? ` — ${meta.look}` : ""}${voiceNote}`;
        modal.footStatus.textContent = `Selected: ${meta.name}${meta.zh ? ` · ${meta.zh}` : ""} (${kindTag})`;
      } else if (currentCfg.avatar_id) {
        modal.infoEl.textContent = currentCfg.avatar_id;
        modal.footStatus.textContent = `Selected: ${currentCfg.avatar_id}`;
      } else {
        modal.infoEl.textContent = "No avatar assigned. This speaker will appear as text-only subtitles.";
        modal.footStatus.textContent = "Selected: None (no avatar)";
      }
      updateAuditionHint();
      if (preview) {
        preview.setHost({ ...currentCfg, asset_rev: meta?.asset_rev });
      }
    }

    function emitSelection() {
      if (typeof activeOpts?.onSelect === "function") {
        const meta = findAvatar(currentCfg.avatar_id);
        activeOpts.onSelect({ ...currentCfg, default_voice_key: meta?.default_voice_key || "" });
      }
    }

    function renderFilters() {
      if (!modal) return;
      const catalog = hosts.getCatalog();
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
      const filtered = hosts.filterHosts(filter, search);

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
              el("span", {
                class: "h3-av-tile-tag",
                text: a.rig_type === "mesh_webgl2" ? "GL2" : a.source === "custom" ? "★" : a.style === "chibi" ? "Q" : (a.zh || ""),
              }),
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
      const callerUrl = typeof activeOpts?.getPreviewAudioUrl === "function"
        ? activeOpts.getPreviewAudioUrl()
        : activeOpts?.previewAudioUrl;
      const meta = findAvatar(currentCfg.avatar_id);
      const audioUrl = callerUrl || defaultVoiceAudioUrl(meta);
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

    async function acceptUpload(data, owner) {
      if (data.avatars) setCatalog(data.avatars);
      else await loadCatalog(true);
      if (activeOpts !== owner) return;
      if (!data.avatar?.id) throw new Error("No avatar returned.");
      currentCfg.avatar_id = data.avatar.id;
      currentCfg.enabled = true;
      emitSelection();
      filter = "all";
      search = "";
      if (modal && !modal.backdrop.hidden) {
        modal.searchInput.value = "";
        renderFilters();
        renderGrid();
        syncPreview();
      }
    }

    async function handleUpload(e) {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      const owner = activeOpts;
      modal.footStatus.textContent = "Uploading .bcpuppet…";
      const fd = new FormData();
      fd.append("file", file);
      if (activeOpts?.projectId) fd.append("project_id", activeOpts.projectId);
      if (activeOpts?.role) fd.append("role", activeOpts.role);
      try {
        const res = await fetch(`${apiBase}/avatars/upload`, { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail || `Upload failed (${res.status})`);
        await acceptUpload(data, owner);
      } catch (err) {
        if (activeOpts === owner) modal.footStatus.textContent = err.message || "Upload failed.";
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
      let failure;
      try {
        await loadCatalog(refreshOnOpen || Boolean(opts.refresh));
        refreshOnOpen = false;
      } catch (err) {
        failure = err;
      }
      if (activeOpts !== opts || m.backdrop.hidden) return;
      renderFilters();
      renderGrid();
      syncPreview();
      if (failure) m.footStatus.textContent = failure.message || "Could not load avatars.";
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
      ...hosts,
    };
  }

  return { createPicker };
})();
