"use strict";
// Shared Rich Subtitle Controls UI (`/page-common/rich_subtitles_ui.js`)
// Renders consistent style, size, opacity, karaoke, speaker, and avatar controls
// across Storyboard, Dubbing, and any other video studio.

((globalScope) => {
  let cachedAvatars = null;
  let avatarFetchPromise = null;

  function fetchAvatarPresets(apiBase = "/avatar/api") {
    if (Array.isArray(cachedAvatars)) return Promise.resolve(cachedAvatars);
    if (avatarFetchPromise) return avatarFetchPromise;
    avatarFetchPromise = fetch(`${apiBase}/avatars`)
      .then((res) => (res.ok ? res.json() : { avatars: [] }))
      .then((data) => {
        cachedAvatars = Array.isArray(data?.avatars) ? data.avatars : [];
        return cachedAvatars;
      })
      .catch(() => {
        cachedAvatars = [];
        return cachedAvatars;
      })
      .finally(() => { avatarFetchPromise = null; });
    return avatarFetchPromise;
  }

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class" || k === "className") node.className = String(v);
      else if (k === "text") node.textContent = String(v);
      else if (k === "checked") node.checked = Boolean(v);
      else if (k === "disabled") node.disabled = Boolean(v);
      else if (k === "selected") node.selected = Boolean(v);
      else if (k === "value") node.value = String(v);
      else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  function renderRichSubtitleControls({
    options = {},
    hasSpeakerSeparation = false,
    avatarApiBase = "/avatar/api",
    onChange = () => {},
    compact = false,
  } = {}) {
    const RS = globalScope.H3RichSubtitles;
    const styleOptions = RS?.DIALOGUE_STYLE_OPTIONS || [
      { id: "classic", label: "Classic" },
      { id: "vn", label: "Visual Novel" },
      { id: "rpg", label: "RPG Box" },
      { id: "cinema", label: "Cinematic" },
      { id: "ensemble", label: "Ensemble Lanes" },
      { id: "bubble", label: "Speech Bubble" },
      { id: "kinetic", label: "Kinetic Pop" },
      { id: "lower_third", label: "Lower-Third" },
      { id: "caption", label: "Broadcast CC" },
    ];
    const style = RS ? RS.normalizeDialogueStyle(options.style, "classic") : (options.style || "classic");
    const size = Number.isFinite(Number(options.size)) ? Number(options.size) : 100;
    const opacity = Number.isFinite(Number(options.opacity))
      ? Number(options.opacity)
      : (style === "classic" ? 66 : 30);
    const karaoke = options.karaoke !== false;
    const showSpeaker = Boolean(options.show_speaker);
    const defaultSpeaker = String(options.default_speaker || "Narrator").trim() || "Narrator";
    const showAvatar = Boolean(options.show_avatar);
    const avatarMode = options.avatar_mode || (hasSpeakerSeparation ? "single" : "single");
    const avatarId = String(options.avatar_id || "").trim();
    const avatarSize = Number.isFinite(Number(options.avatar_size)) ? Number(options.avatar_size) : 50;
    const supportsAvatars = RS ? RS.styleUsesAvatars(style) : style !== "classic";

    const current = {
      style,
      size,
      opacity,
      karaoke,
      show_speaker: showSpeaker,
      default_speaker: defaultSpeaker,
      show_avatar: showAvatar,
      avatar_mode: avatarMode,
      avatar_id: avatarId,
      avatar_size: avatarSize,
    };
    const emit = (patch) => onChange({ ...current, ...patch });

    const sizeReadout = el("span", { class: "mono small muted" }, `${size}%`);
    const opacityReadout = el("span", { class: "mono small muted" }, `${opacity}%`);
    const avSizeReadout = el("span", { class: "mono small muted" }, `${avatarSize}%`);

    const styleSelect = el("select", {
      "aria-label": "Subtitle style",
      onchange: (e) => {
        const nextStyle = e.target.value;
        // Gently adapt default opacity when switching between Classic and rich styles if still at default.
        const nextPatch = { style: nextStyle };
        if (nextStyle === "classic" && opacity === 30) nextPatch.opacity = 66;
        else if (nextStyle !== "classic" && style === "classic" && opacity === 66) nextPatch.opacity = 30;
        emit(nextPatch);
      },
    }, styleOptions.map((opt) => el("option", { value: opt.id, selected: opt.id === style }, opt.label)));

    const avatarSelectWrap = el("div", {
      class: "h3-rs-avatar-picker",
      style: { display: supportsAvatars && showAvatar ? "flex" : "none", flexDirection: "column", gap: "6px" },
    });

    if (supportsAvatars && showAvatar) {
      const avSelect = el("select", {
        "aria-label": "Virtual host avatar",
        onchange: (e) => emit({ avatar_id: e.target.value, avatar_mode: "single" }),
      }, el("option", { value: "", selected: !avatarId }, "Choose a single avatar…"));

      const populate = (list) => {
        const currentVal = avatarId;
        avSelect.replaceChildren(
          el("option", { value: "", selected: !currentVal }, list.length ? "Select an avatar…" : "No avatars found (create in Avatar Studio)"),
          ...list.map((av) => el("option", { value: av.id, selected: av.id === currentVal }, av.name || av.id)),
        );
        if (currentVal && !list.some((a) => a.id === currentVal)) {
          avSelect.append(el("option", { value: currentVal, selected: true }, currentVal));
        }
      };

      if (Array.isArray(cachedAvatars)) populate(cachedAvatars);
      else fetchAvatarPresets(avatarApiBase).then(populate);

      avatarSelectWrap.append(
        el("label", { class: "field small", style: { display: "flex", flexDirection: "column", gap: "3px" } },
          el("span", { class: "small muted" }, hasSpeakerSeparation ? "Single avatar (shared)" : "Single avatar for all lines"),
          avSelect),
        el("div", { class: "row", style: { display: "flex", alignItems: "center", gap: "8px" } },
          el("span", { class: "small muted" }, "Avatar size"),
          el("input", {
            type: "range",
            min: "50",
            max: "160",
            step: "10",
            value: String(avatarSize),
            style: { flex: "1" },
            "aria-label": "Avatar size",
            oninput: (e) => {
              avSizeReadout.textContent = `${e.target.value}%`;
              emit({ avatar_size: Number(e.target.value) });
            },
          }),
          avSizeReadout),
      );
    }

    const root = el("div", {
      class: compact ? "h3-rs-controls h3-rs-compact" : "h3-rs-controls",
      style: { display: "flex", flexDirection: "column", gap: "8px" },
    },
      el("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" } },
        el("span", { class: "small muted" }, "Style"),
        styleSelect),
      el("div", { style: { display: "flex", alignItems: "center", gap: "8px" } },
        el("span", { class: "small muted", style: { minWidth: "56px" } }, "Text size"),
        el("input", {
          type: "range",
          min: "50",
          max: "200",
          step: "10",
          value: String(size),
          style: { flex: "1" },
          "aria-label": "Subtitle text size",
          oninput: (e) => {
            sizeReadout.textContent = `${e.target.value}%`;
            emit({ size: Number(e.target.value) });
          },
        }),
        sizeReadout),
      el("div", { style: { display: "flex", alignItems: "center", gap: "8px" } },
        el("span", { class: "small muted", style: { minWidth: "56px" } }, "Backdrop"),
        el("input", {
          type: "range",
          min: "0",
          max: "100",
          step: "5",
          value: String(opacity),
          style: { flex: "1" },
          "aria-label": "Subtitle backdrop opacity",
          oninput: (e) => {
            opacityReadout.textContent = `${e.target.value}%`;
            emit({ opacity: Number(e.target.value) });
          },
        }),
        opacityReadout),
      el("div", { style: { display: "flex", flexWrap: "wrap", gap: "10px", alignItems: "center" } },
        el("label", { class: "check-label small", style: { display: "inline-flex", alignItems: "center", gap: "5px" } },
          el("input", {
            type: "checkbox",
            checked: karaoke,
            onchange: (e) => emit({ karaoke: e.target.checked }),
          }),
          "Karaoke highlight"),
        el("label", {
          class: "check-label small",
          style: { display: "inline-flex", alignItems: "center", gap: "5px" },
          title: `Show speaker labels (unnamed lines default to "${defaultSpeaker}")`,
        },
          el("input", {
            type: "checkbox",
            checked: showSpeaker,
            onchange: (e) => emit({ show_speaker: e.target.checked }),
          }),
          hasSpeakerSeparation ? "Speaker names" : "Speaker (Narrator)"),
        supportsAvatars ? el("label", {
          class: "check-label small",
          style: { display: "inline-flex", alignItems: "center", gap: "5px" },
          title: "Overlay an animated Virtual Host avatar with this subtitle style",
        },
          el("input", {
            type: "checkbox",
            checked: showAvatar,
            onchange: (e) => emit({ show_avatar: e.target.checked }),
          }),
          "Virtual host avatar") : null),
      avatarSelectWrap);

    return root;
  }

  globalScope.H3RichSubtitleUI = Object.freeze({
    fetchAvatarPresets,
    renderRichSubtitleControls,
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
