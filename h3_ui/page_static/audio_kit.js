"use strict";
// Shared Audio UI Kit (`/page-common/audio_kit.js`) reused by `/audio/`, Soundstage, Dubbing, Storyboard, Remake, H3 & Media.
(() => {
  const QUICK_TAGS_EN = [
    "(laughs)", "(chuckles)", "(sighs)", "(gasps)", "(whispers)",
    "(clears throat)", "(coughs)", "(pause)", "(scoffs)",
  ];
  const QUICK_TAGS_ZH = [
    "[笑]", "[轻笑]", "[叹气]", "[惊呼]", "[耳语]",
    "[清嗓]", "[咳嗽]", "[停顿]", "[冷笑]",
  ];

  const makeEl = (tag, attrs = {}, children = []) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    for (const child of children) {
      if (child !== null && child !== undefined && child !== false) {
        el.append(typeof child === "string" ? document.createTextNode(child) : child);
      }
    }
    return el;
  };

  /**
   * Bind a `<audio>` element to a clickable word-level karaoke highlight container.
   */
  const bindWordSyncStrip = (container, audioEl, words = [], {onWordClick} = {}) => {
    if (!container) return () => {};
    container.className = "h3-ak-words";
    container.replaceChildren();
    if (!Array.isArray(words) || !words.length) {
      container.append(makeEl("span", {text: "Word timestamps appear here when aligned.", style: "font-size:12px;color:#9db6ab"}));
      return () => {};
    }
    const buttons = words.map((w, idx) => {
      const btn = makeEl("button", {
        type: "button",
        class: "h3-ak-word",
        title: `${Number(w.start || 0).toFixed(2)}s – ${Number(w.end || 0).toFixed(2)}s`,
        text: String(w.text || ""),
        onclick: () => {
          if (audioEl && Number.isFinite(Number(w.start))) {
            audioEl.currentTime = Number(w.start);
            audioEl.play().catch(() => {});
          }
          if (onWordClick) onWordClick(w, idx);
        },
      });
      return btn;
    });
    container.append(...buttons);

    const update = () => {
      if (!audioEl) return;
      const t = audioEl.currentTime || 0;
      words.forEach((w, idx) => {
        const s = Number(w.start || 0);
        const e = Number(w.end || s);
        const btn = buttons[idx];
        btn.classList.toggle("is-active", t >= s && t <= e + 0.04);
        btn.classList.toggle("is-past", t > e + 0.04);
      });
    };
    if (audioEl) {
      audioEl.addEventListener("timeupdate", update);
      audioEl.addEventListener("seeked", update);
    }
    return () => {
      if (audioEl) {
        audioEl.removeEventListener("timeupdate", update);
        audioEl.removeEventListener("seeked", update);
      }
    };
  };

  /**
   * Render official Breeze-TTS-2 EN `(...)` or Simplified Chinese `[...]` tag insertion chips.
   */
  const renderBreezeTagBar = (container, {language = "en", onInsert} = {}) => {
    if (!container) return;
    const isZh = String(language || "").toLowerCase().startsWith("zh");
    const tags = isZh ? QUICK_TAGS_ZH : QUICK_TAGS_EN;
    container.className = "h3-ak-tagbar";
    container.replaceChildren(
      makeEl("span", {
        text: isZh ? "插入中文语音标签 (仅方括号):" : "Insert EN vocal tag (parentheses only):",
        style: "font-size:11.5px;font-weight:700;margin-right:4px;",
      }),
      ...tags.map((tag) => makeEl("button", {
        type: "button",
        class: "h3-ak-tag",
        text: tag,
        onclick: () => onInsert && onInsert(tag, isZh ? "zh" : "en"),
      })),
    );
  };

  /**
   * Shared Unified Voice Library Picker modal usable from `/audio/`, Soundstage, Dubbing, Storyboard, and H3.
   */
  const openVoicePickerModal = async ({apiBase = "/audio/api", onSelect} = {}) => {
    const resp = await fetch(`${apiBase}/voices`, {credentials: "same-origin"});
    const data = await resp.json();
    const voices = data?.voices || [];
    const backdrop = makeEl("div", {class: "h3-ak-modal-backdrop"});
    const close = () => backdrop.remove();
    backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) close(); });

    const list = makeEl("div", {style: "display:flex;flex-direction:column;gap:8px;"});
    if (!voices.length) {
      list.append(makeEl("p", {text: "No saved voices yet. Design or clone a voice in Audio Studio first."}));
    } else {
      for (const v of voices) {
        const previewAudio = makeEl("audio", {
          controls: true,
          preload: "none",
          src: `${apiBase}/voices/audio?key=${encodeURIComponent(v.key)}`,
          style: "height:30px;max-width:190px;",
        });
        const row = makeEl("div", {
          style: "display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:10px 12px;border:1px solid var(--line,#d4dfd9);border-radius:10px;background:var(--raised,#eaf1ee);",
        }, [
          makeEl("div", {style: "display:flex;flex-direction:column;gap:2px;min-width:160px;flex:1;"}, [
            makeEl("strong", {text: `${v.group !== "Global" ? v.group + " / " : ""}${v.name}`}),
            makeEl("span", {text: v.description || v.transcript || "", style: "font-size:12px;opacity:0.8;"}),
          ]),
          previewAudio,
          makeEl("button", {
            type: "button",
            class: "btn primary",
            text: "Use Voice",
            onclick: () => {
              close();
              if (onSelect) onSelect(v);
            },
          }),
        ]);
        list.append(row);
      }
    }

    const modal = makeEl("div", {class: "h3-ak-modal", role: "dialog", "aria-label": "Unified Voice Library"}, [
      makeEl("div", {style: "display:flex;align-items:center;justify-content:space-between;"}, [
        makeEl("strong", {text: `Unified Voice Library (${voices.length})`, style: "font-size:16px;"}),
        makeEl("button", {type: "button", class: "btn compact", text: "Close", onclick: close}),
      ]),
      list,
    ]);
    backdrop.append(modal);
    document.body.append(backdrop);
  };

  window.H3AudioKit = {
    QUICK_TAGS_EN,
    QUICK_TAGS_ZH,
    bindWordSyncStrip,
    renderBreezeTagBar,
    openVoicePickerModal,
  };
})();
