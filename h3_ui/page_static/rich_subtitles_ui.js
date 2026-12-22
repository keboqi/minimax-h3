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
    speakerNames = [],
    avatarApiBase = "/avatar/api",
    onChange = () => {},
    compact = false,
    translation = null,
  } = {}) {
    const RS = globalScope.H3RichSubtitles;
    if (!RS) return null;
    const current = RS.videoSubtitleOptions(options);
    const {
      style, size, opacity, karaoke, show_speaker: showSpeaker, default_speaker: defaultSpeaker,
      show_avatar: showAvatar, avatar_id: avatarId, avatar_size: avatarSize,
      translation_display: translationDisplay, bilingual_order: bilingualOrder,
      secondary_size: secondarySize, secondary_karaoke: secondaryKaraoke,
      auto_split: autoSplit,
    } = current;
    const names = new Map();
    for (const speaker of [...Object.keys(current.speaker_avatars), ...speakerNames]) {
      const name = String(speaker || "").trim();
      if (name && !names.has(name.toLowerCase())) names.set(name.toLowerCase(), name);
    }
    const hasSpeakerSeparation = names.size > 0;
    const supportsAvatars = RS.styleUsesAvatars(style);
    const emit = (patch) => onChange({ ...current, ...patch });

    const sizeReadout = el("span", { class: "mono small muted" }, `${size}%`);
    const opacityReadout = el("span", { class: "mono small muted" }, `${opacity}%`);
    const avSizeReadout = el("span", { class: "mono small muted" }, `${avatarSize}%`);
    const secSizeReadout = el("span", { class: "mono small muted" }, `${secondarySize}%`);

    const transCfg = translation && typeof translation === "object" ? translation : null;
    const activeDisplay = transCfg?.display
      ? RS.normalizeTranslationDisplay(transCfg.display, translationDisplay)
      : translationDisplay;
    const isBilingual = activeDisplay === "bilingual";
    const transLabels = {
      original: transCfg?.labels?.original || "Original",
      bilingual: transCfg?.labels?.bilingual || "Bilingual",
      translated: transCfg?.labels?.translated || "Translated",
    };

    let translationSection = null;
    if (transCfg && transCfg.enabled !== false) {
      const displayPicker = transCfg.showDisplayMode !== false
        ? el("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" } },
          el("span", { class: "small muted" }, transCfg.label || "Translation display"),
          el("div", {
            class: transCfg.segClass || "seg",
            role: "group",
            "aria-label": transCfg.label || "Translation display",
            style: { display: "inline-flex", gap: "4px" },
          },
            ["original", "bilingual", "translated"].map((modeId) => el("button", {
              type: "button",
              "aria-pressed": String(activeDisplay === modeId),
              onclick: () => emit({ translation_display: modeId, layout: modeId }),
            }, transLabels[modeId]))))
        : null;

      const orderSelect = isBilingual && transCfg.showOrder !== false
        ? el("div", { style: { display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" } },
          el("span", { class: "small muted" }, "Top row"),
          el("select", {
            "aria-label": "Bilingual top row",
            onchange: (e) => emit({ bilingual_order: e.target.value }),
          },
            el("option", { value: "original_first", selected: bilingualOrder === "original_first" },
              `${transLabels.original} on top`),
            el("option", { value: "translation_first", selected: bilingualOrder === "translation_first" },
              `${transLabels.translated} on top`)))
        : null;

      const secSizeSlider = isBilingual && transCfg.showSecondarySize !== false
        ? el("div", { style: { display: "flex", alignItems: "center", gap: "8px" } },
          el("span", { class: "small muted", style: { minWidth: "56px" } }, "2nd size"),
          el("input", {
            type: "range",
            min: "60",
            max: "110",
            step: "5",
            value: String(secondarySize),
            style: { flex: "1" },
            "aria-label": "Secondary subtitle text size",
            oninput: (e) => {
              secSizeReadout.textContent = `${e.target.value}%`;
              emit({ secondary_size: Number(e.target.value) });
            },
          }),
          secSizeReadout)
        : null;

      const secKaraokeCheck = isBilingual && transCfg.showSecondaryKaraoke
        ? el("label", { class: "check-label small", style: { display: "inline-flex", alignItems: "center", gap: "5px" } },
          el("input", {
            type: "checkbox",
            checked: secondaryKaraoke,
            onchange: (e) => emit({ secondary_karaoke: e.target.checked }),
          }),
          "2nd row karaoke")
        : null;

      if (displayPicker || orderSelect || secSizeSlider || secKaraokeCheck) {
        translationSection = el("div", {
          class: "h3-rs-translation-controls",
          style: { display: "flex", flexDirection: "column", gap: "6px" },
        }, displayPicker, orderSelect, secSizeSlider, secKaraokeCheck);
      }
    }

    const styleSelect = el("select", {
      "aria-label": "Subtitle style",
      onchange: (e) => {
        const nextStyle = e.target.value;
        const nextPatch = { style: nextStyle };
        if (opacity === RS.defaultSubtitleOpacity(style)) {
          nextPatch.opacity = RS.defaultSubtitleOpacity(nextStyle);
        }
        emit(nextPatch);
      },
    }, RS.DIALOGUE_STYLE_OPTIONS.map((opt) => el("option", { value: opt.id, selected: opt.id === style }, opt.label)));

    const avatarSelectWrap = el("div", {
      class: "h3-rs-avatar-picker",
      style: { display: supportsAvatars && showAvatar ? "flex" : "none", flexDirection: "column", gap: "6px" },
    });

    if (supportsAvatars && showAvatar) {
      const picker = (label, selected, onSelect) => {
        const select = el("select", {
          "aria-label": label, onchange: e => onSelect(e.target.value),
        });
        const populate = list => {
          select.replaceChildren(
            el("option", { value: "", selected: !selected }, list.length ? "No avatar" : "No avatars available"),
            ...list.map(av => el("option", { value: av.id, selected: av.id === selected }, av.name || av.id)),
          );
          if (selected && !list.some(av => av.id === selected)) {
            select.append(el("option", { value: selected, selected: true }, selected));
          }
        };
        if (cachedAvatars) populate(cachedAvatars);
        else fetchAvatarPresets(avatarApiBase).then(populate);
        return el("label", { class: "field small" }, label, select);
      };
      const perSpeaker = current.avatar_mode === "per_speaker";
      avatarSelectWrap.append(el("label", { class: "field small" }, "Avatar assignment",
        el("select", { onchange: e => emit({ avatar_mode: e.target.value }) },
          el("option", { value: "single", selected: !perSpeaker }, "One shared avatar"),
          el("option", { value: "per_speaker", selected: perSpeaker }, "One avatar per speaker"))));
      if (perSpeaker) {
        if (!names.size) avatarSelectWrap.append(el("span", { class: "small muted" }, "Add speaker names to your captions to assign avatars."));
        for (const name of names.values()) {
          avatarSelectWrap.append(picker(name, current.speaker_avatars[name], id => {
            const next = { ...current.speaker_avatars, [name]: id };
            if (!id) delete next[name];
            emit({ speaker_avatars: next });
          }));
        }
      } else {
        avatarSelectWrap.append(picker("Virtual host avatar", avatarId, avatar_id => emit({ avatar_id })));
      }
      avatarSelectWrap.append(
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
        el("div", { class: "row", style: { display: "flex", alignItems: "center", gap: "5px", flexWrap: "wrap" },
          title: "Seconds to keep an idle avatar after speech ends. Set 0 to hide it immediately." },
          el("span", { class: "small muted" }, "Avatar hold"),
          el("input", {
            type: "number", min: "0", max: "86400", step: "1", value: String(current.avatar_hold),
            style: { width: "66px" }, "aria-label": "Avatar hold (seconds)",
            onchange: ({ target }) => {
              if (target.validity.valid && target.value !== "") emit({ avatar_hold: target.valueAsNumber });
              else target.value = String(current.avatar_hold);
            },
          }), "s",
          ...[0, 6, 12, RS.DEFAULT_AVATAR_HOLD].map(seconds => el("button", {
            type: "button", "aria-label": "Set avatar hold to " + seconds + " seconds",
            onclick: () => emit({ avatar_hold: seconds }),
          }, seconds + "s"))),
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
          title: "Automatically split long sentences into timed pages so text is never clipped",
        },
          el("input", {
            type: "checkbox",
            checked: autoSplit,
            onchange: (e) => emit({ auto_split: e.target.checked }),
          }),
          "Auto-split long lines"),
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
      translationSection,
      avatarSelectWrap);

    return root;
  }

  globalScope.H3RichSubtitleUI = Object.freeze({
    fetchAvatarPresets,
    renderRichSubtitleControls,
  });
})(typeof globalThis !== "undefined" ? globalThis : window);
