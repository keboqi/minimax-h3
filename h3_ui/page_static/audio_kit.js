"use strict";
// Shared Audio UI Kit (`/page-common/audio_kit.js`) reused by `/audio/`, Soundstage, Dubbing, Storyboard, Remake, H3 & Media.
(() => {
  const QUICK_TAGS_EN = [
    "(sighs)", "(laughs)", "(chuckles)", "(whispers)", "(gasps)",
    "(clears throat)", "(coughs)", "(pause)", "(scoffs)",
  ];
  const QUICK_TAGS_ZH = [
    "[叹气]", "[笑]", "[轻笑]", "[耳语]", "[惊呼]",
    "[清嗓]", "[咳嗽]", "[停顿]", "[冷笑]",
  ];

  const DEFAULT_CATEGORIES = [
    {
      name: "Popular",
      en: QUICK_TAGS_EN,
      zh: QUICK_TAGS_ZH,
    },
    {
      name: "Breathing",
      en: ["(sighs)", "(gasps)", "(inhales)", "(exhales)", "(breathing heavily)", "(yawns)"],
      zh: ["[叹气]", "[惊呼]", "[吸气]", "[呼气]", "[喘息]", "[打哈欠]"],
    },
    {
      name: "Laughter",
      en: ["(laughs)", "(chuckles)", "(giggles)", "(scoffs)", "(snorts)"],
      zh: ["[笑]", "[轻笑]", "[咯咯笑]", "[冷笑]", "[哼鼻子]"],
    },
    {
      name: "Vocal & Throat",
      en: ["(whispers)", "(shouts)", "(humming)", "(stutters)", "(clears throat)", "(coughs)", "(sniffs)"],
      zh: ["[耳语]", "[喊叫]", "[哼歌]", "[结巴]", "[清嗓]", "[咳嗽]", "[吸鼻子]"],
    },
    {
      name: "Emotion & Pause",
      en: ["(pause)", "(crying)", "(sobs)", "(whimpers)", "(groans)", "(gulps)"],
      zh: ["[停顿]", "[哭声]", "[抽泣]", "[呜咽]", "[呻吟]", "[吞咽]"],
    },
  ];

  const DRAMA3_CATEGORIES = [
    {
      name: "Audible",
      kind: "insert",
      tags: [
        "[sighs]", "[laughs]", "[chuckles]", "[small laugh]", "[gasps]",
        "[clears throat]", "[coughs]", "[sniffs]", "[scoffs]", "[groans]",
        "[shaky breath]", "[inhales]", "[exhales]",
      ],
    },
    {
      name: "Delivery",
      kind: "insert",
      tags: [
        "[hushed, uneasy]", "[warm, measured]", "[urgent, quiet]", "[soft smile]",
        "[dry amusement]", "[tight, strained]", "[slow, deliberate]", "[bright, relieved]",
      ],
    },
    {
      name: "Scoped Tags",
      kind: "wrap",
      tags: ["whisper", "soft", "emphasis", "stress", "forceful", "fast", "slow"],
    },
    {
      name: "Pronunciation",
      kind: "insert",
      tags: ["{yin2 hang2}", "{SH IH0 V AO1 N}"],
    },
  ];

  const DEFAULT_WAVE = [
    18, 28, 44, 36, 52, 68, 48, 30, 22, 40, 64, 78, 58, 42, 24, 16,
    38, 60, 74, 84, 62, 46, 32, 20, 14, 34, 56, 72, 66, 48, 36, 26,
    44, 68, 80, 54, 40, 28, 18, 32, 50, 64, 46, 34, 24, 18, 14, 12,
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
   * Insert a vocal cue at the textarea's caret/selection rather than always appending at the end.
   */
  const insertAtCursor = (textarea, token, language = "en") => {
    if (!textarea) return;
    const isZh = String(language || "").toLowerCase().startsWith("zh");
    const val = textarea.value || "";
    const start = typeof textarea.selectionStart === "number" ? textarea.selectionStart : val.length;
    const end = typeof textarea.selectionEnd === "number" ? textarea.selectionEnd : val.length;
    const before = val.slice(0, start);
    const after = val.slice(end);
    const needLeadSpace = !isZh && before.length > 0 && !/\s$/.test(before);
    const needTrailSpace = !isZh && after.length > 0 && !/^\s/.test(after);
    const inserted = `${needLeadSpace ? " " : ""}${token}${needTrailSpace ? " " : ""}`;
    textarea.value = before + inserted + after;
    const nextPos = before.length + inserted.length;
    textarea.focus();
    try { textarea.setSelectionRange(nextPos, nextPos); } catch { /* ignore */ }
    textarea.dispatchEvent(new Event("input", {bubbles: true}));
  };

  /**
   * Wrap selected text with `<tag>...</tag>` (or insert an empty pair and place the caret inside).
   */
  const wrapAtCursor = (textarea, tagName) => {
    if (!textarea) return;
    const open = `<${tagName}>`;
    const close = `</${tagName}>`;
    const val = textarea.value || "";
    const start = typeof textarea.selectionStart === "number" ? textarea.selectionStart : val.length;
    const end = typeof textarea.selectionEnd === "number" ? textarea.selectionEnd : val.length;
    const before = val.slice(0, start);
    const selected = val.slice(start, end);
    const after = val.slice(end);
    const needLeadSpace = before.length > 0 && !/\s$/.test(before);
    const needTrailSpace = after.length > 0 && !/^\s/.test(after);
    const lead = needLeadSpace ? " " : "";
    const trail = needTrailSpace ? " " : "";
    textarea.value = before + lead + open + selected + close + trail + after;
    const caretStart = before.length + lead.length + open.length;
    const caretEnd = caretStart + selected.length;
    textarea.focus();
    try { textarea.setSelectionRange(caretStart, caretEnd); } catch { /* ignore */ }
    textarea.dispatchEvent(new Event("input", {bubbles: true}));
  };

  /**
   * Bind a `<audio>` element to a 48-bar click-to-seek studio waveform display.
   */
  const bindWaveformBars = (container, audioEl, seedText = "") => {
    if (!container) return () => {};
    container.className = "h3-ak-wave";
    let hash = 0;
    const key = String(seedText || "");
    for (let i = 0; i < key.length; i += 1) hash = ((hash << 5) - hash + key.charCodeAt(i)) | 0;
    const shift = Math.abs(hash) % DEFAULT_WAVE.length;
    const bars = DEFAULT_WAVE.map((_, idx) => {
      const pct = DEFAULT_WAVE[(idx + shift) % DEFAULT_WAVE.length];
      const px = Math.max(5, Math.round((pct / 100) * 46));
      return makeEl("span", {class: "h3-ak-wave-bar", style: `height:${px}px`});
    });
    container.replaceChildren(...bars);

    const onSeekClick = (ev) => {
      if (!audioEl || !Number.isFinite(audioEl.duration) || audioEl.duration <= 0) return;
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      audioEl.currentTime = ratio * audioEl.duration;
      audioEl.play().catch(() => {});
    };
    container.onclick = onSeekClick;

    const syncProgress = () => {
      if (!audioEl || !Number.isFinite(audioEl.duration) || audioEl.duration <= 0) {
        bars.forEach((b) => b.classList.remove("is-past"));
        return;
      }
      const cutoff = Math.round(((audioEl.currentTime || 0) / audioEl.duration) * bars.length);
      bars.forEach((b, i) => b.classList.toggle("is-past", i < cutoff));
    };

    if (audioEl) {
      audioEl.addEventListener("timeupdate", syncProgress);
      audioEl.addEventListener("seeked", syncProgress);
      audioEl.addEventListener("loadedmetadata", syncProgress);
    }
    syncProgress();
    return () => {
      if (audioEl) {
        audioEl.removeEventListener("timeupdate", syncProgress);
        audioEl.removeEventListener("seeked", syncProgress);
        audioEl.removeEventListener("loadedmetadata", syncProgress);
      }
    };
  };

  /**
   * Bind a `<audio>` element to a clickable word-level karaoke highlight container.
   */
  const bindWordSyncStrip = (container, audioEl, words = [], {onWordClick, selectedIndex = -1} = {}) => {
    if (!container) return () => {};
    container.className = "h3-ak-words";
    container.replaceChildren();
    if (!Array.isArray(words) || !words.length) {
      container.append(makeEl("span", {
        text: "Word timestamps appear here when word sync is enabled.",
        style: "font-size:12px;color:#9fb8ad;",
      }));
      return () => {};
    }
    const buttons = words.map((w, idx) => {
      const btn = makeEl("button", {
        type: "button",
        class: `h3-ak-word${idx === selectedIndex ? " is-active" : ""}`,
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
   * Render categorized Breeze-TTS-2 EN `(...)` or Simplified Chinese `[...]` tag insertion palette.
   */
  const renderBreezeTagBar = (container, {language = "en", catalog = null, onInsert} = {}) => {
    if (!container) return;
    const isZh = String(language || "").toLowerCase().startsWith("zh");
    const categories = [
      {
        name: "Popular",
        tags: isZh ? QUICK_TAGS_ZH : QUICK_TAGS_EN,
      },
    ];
    if (catalog && Array.isArray(catalog.categories) && catalog.categories.length) {
      for (const cat of catalog.categories) {
        categories.push({
          name: cat.name,
          tags: (cat.events || []).map((ev) => (isZh ? ev.zh : ev.en)).filter(Boolean),
        });
      }
    } else {
      for (const cat of DEFAULT_CATEGORIES.slice(1)) {
        categories.push({
          name: cat.name,
          tags: isZh ? cat.zh : cat.en,
        });
      }
    }

    let activeCategory = container.dataset.activeCat || "Popular";
    if (!categories.some((c) => c.name === activeCategory)) activeCategory = "Popular";

    const draw = () => {
      container.dataset.activeCat = activeCategory;
      container.className = "h3-ak-tagbar";
      const picked = categories.find((c) => c.name === activeCategory) || categories[0];

      const catNav = makeEl("div", {class: "h3-ak-tag-cats", role: "group", "aria-label": "Vocal cue category"},
        categories.map((cat) => makeEl("button", {
          type: "button",
          class: "h3-ak-cat-btn",
          "aria-pressed": String(cat.name === activeCategory),
          text: cat.name,
          onclick: () => {
            activeCategory = cat.name;
            draw();
          },
        })),
      );

      const note = makeEl("span", {
        text: isZh ? "点击插入光标处 · 中文使用 [...]" : "Insert at cursor · English uses (...)",
        style: "font-size:11.5px;color:var(--muted,#4a5c56);",
      });

      const pills = makeEl("div", {class: "h3-ak-tag-list"},
        picked.tags.map((tag) => makeEl("button", {
          type: "button",
          class: "h3-ak-tag",
          text: tag,
          onclick: () => onInsert && onInsert(tag, isZh ? "zh" : "en"),
        })),
      );

      container.replaceChildren(
        makeEl("div", {class: "h3-ak-tagbar-head"}, [catNav, note]),
        pills,
      );
    };

    draw();
  };

  /**
   * Render categorized Drama 3 inline `[cues]`, `<scoped>` tags, and `{phoneme}` helpers.
   */
  const renderDrama3TagBar = (container, {onInsert, onWrap} = {}) => {
    if (!container) return;
    let activeCategory = container.dataset.activeDrama3Cat || "Audible";
    if (!DRAMA3_CATEGORIES.some((c) => c.name === activeCategory)) activeCategory = "Audible";

    const draw = () => {
      container.dataset.activeDrama3Cat = activeCategory;
      container.className = "h3-ak-tagbar";
      const picked = DRAMA3_CATEGORIES.find((c) => c.name === activeCategory) || DRAMA3_CATEGORIES[0];

      const catNav = makeEl("div", {class: "h3-ak-tag-cats", role: "group", "aria-label": "Drama 3 cue category"},
        DRAMA3_CATEGORIES.map((cat) => makeEl("button", {
          type: "button",
          class: "h3-ak-cat-btn",
          "aria-pressed": String(cat.name === activeCategory),
          text: cat.name,
          onclick: () => {
            activeCategory = cat.name;
            draw();
          },
        })),
      );

      const noteText = picked.kind === "wrap"
        ? "Select phrase to wrap · <tag>words</tag>"
        : picked.name === "Pronunciation"
          ? "Place right after a word · pinyin or CMU Arpabet"
          : "Insert at cursor · Drama 3 uses [...] inline";
      const note = makeEl("span", {
        text: noteText,
        style: "font-size:11.5px;color:var(--muted,#4a5c56);",
      });

      const pills = makeEl("div", {class: "h3-ak-tag-list"},
        picked.tags.map((tag) => makeEl("button", {
          type: "button",
          class: "h3-ak-tag",
          text: picked.kind === "wrap" ? `<${tag}>…</${tag}>` : tag,
          onclick: () => {
            if (picked.kind === "wrap") {
              if (onWrap) onWrap(tag);
            } else if (onInsert) {
              onInsert(tag, "en");
            }
          },
        })),
      );

      container.replaceChildren(
        makeEl("div", {class: "h3-ak-tagbar-head"}, [catNav, note]),
        pills,
      );
    };

    draw();
  };

  const LIBRARY_CHANNEL = "h3_voice_library";
  const notifyLibraryChanged = (source = "audio") => {
    try {
      const ch = new BroadcastChannel(LIBRARY_CHANNEL);
      ch.postMessage({type: "changed", source, at: Date.now()});
      ch.close();
    } catch { /* BroadcastChannel unavailable */ }
  };

  const onLibraryChanged = (handler) => {
    if (typeof handler !== "function") return () => {};
    let ch = null;
    try {
      ch = new BroadcastChannel(LIBRARY_CHANNEL);
      ch.addEventListener("message", (ev) => handler(ev.data || {}));
    } catch { /* ignore */ }
    return () => { try { ch?.close(); } catch { /* ignore */ } };
  };

  /**
   * Shared Voice & Sound Library Modal usable across `/audio/`, Soundstage, Dubbing, Storyboard, and H3.
   */
  const openVoicePickerModal = async ({
    apiBase = "/audio/api",
    initialTab = "voices",
    callerLabel = "Studio",
    onSelect,
    onSelectSound,
    onDesignNew,
    onChanged,
  } = {}) => {
    const postJson = async (path, body) => {
      const res = await fetch(`${apiBase}${path}`, {
        method: "POST",
        credentials: "same-origin",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data?.error || data?.detail || `Request failed (${res.status})`);
      return data;
    };

    const [voicesResp, soundsResp] = await Promise.all([
      fetch(`${apiBase}/voices`, {credentials: "same-origin"}),
      fetch(`${apiBase}/sounds`, {credentials: "same-origin"}).catch(() => null),
    ]);
    const voicesData = voicesResp.ok ? await voicesResp.json() : {};
    const soundsData = soundsResp && soundsResp.ok ? await soundsResp.json() : {};
    let voices = voicesData?.voices || [];
    let rawGroups = voicesData?.groups || ["Global"];
    let sounds = soundsData?.sounds || [];

    const groupsList = () => ["All", ...rawGroups.filter((g) => g !== "All")];

    if (onChanged) onChanged({voices, groups: rawGroups, sounds});

    let tab = initialTab === "sounds" ? "sounds" : "voices";
    let groupFilter = "All";
    let query = "";
    let editingKey = null;

    const backdrop = makeEl("div", {class: "h3-ak-modal-backdrop"});
    const close = () => backdrop.remove();
    backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) close(); });

    const statusLine = makeEl("p", {
      style: "font-size:12px;color:var(--warn-ink,#6e4700);margin:0;",
      hidden: true,
    });
    const setStatus = (msg = "") => {
      statusLine.textContent = msg;
      statusLine.hidden = !msg;
    };

    const listWrap = makeEl("div", {style: "display:flex;flex-direction:column;gap:8px;"});
    const filterWrap = makeEl("div", {style: "display:flex;flex-wrap:wrap;gap:6px;align-items:center;"});
    const tabWrap = makeEl("div", {class: "seg", role: "group", "aria-label": "Library type"});

    const searchInput = makeEl("input", {
      type: "search",
      class: "field",
      placeholder: "Filter by name, group, description, or transcript…",
      style: "flex:1 1 200px;min-height:36px;",
      oninput: (ev) => {
        query = (ev.target.value || "").trim().toLowerCase();
        renderRows();
      },
    });

    const syncChange = (next = {}) => {
      if (Array.isArray(next.voices)) voices = next.voices;
      if (Array.isArray(next.groups)) rawGroups = next.groups;
      if (Array.isArray(next.sounds)) sounds = next.sounds;
      if (groupFilter !== "All" && !rawGroups.includes(groupFilter)) groupFilter = "All";
      if (onChanged) onChanged({voices, groups: rawGroups, sounds});
      notifyLibraryChanged("modal");
      renderTabsAndGroups();
      renderRows();
    };

    const renderTabsAndGroups = () => {
      const groups = groupsList();
      const showSoundsTab = Boolean(onSelectSound || initialTab === "sounds" || sounds.length);
      tabWrap.replaceChildren(
        makeEl("button", {
          type: "button",
          "aria-pressed": String(tab === "voices"),
          text: `Voices (${voices.length})`,
          onclick: () => { tab = "voices"; setStatus(""); renderTabsAndGroups(); renderRows(); },
        }),
        showSoundsTab ? makeEl("button", {
          type: "button",
          "aria-pressed": String(tab === "sounds"),
          text: `Sounds & Beds (${sounds.length})`,
          onclick: () => { tab = "sounds"; setStatus(""); renderTabsAndGroups(); renderRows(); },
        }) : null,
      );

      filterWrap.replaceChildren(searchInput);
      if (tab === "voices" && groups.length > 1) {
        if (groups.length <= 5) {
          const groupBar = makeEl("div", {class: "seg"}, groups.map((g) => makeEl("button", {
            type: "button",
            "aria-pressed": String(groupFilter === g),
            text: g,
            onclick: () => { groupFilter = g; renderTabsAndGroups(); renderRows(); },
          })));
          filterWrap.append(groupBar);
        } else {
          const groupSelect = makeEl("select", {
            class: "field compact-select",
            "aria-label": "Voice group",
            onchange: (ev) => { groupFilter = ev.target.value; renderRows(); },
          }, groups.map((g) => makeEl("option", {
            value: g,
            selected: g === groupFilter,
            text: g === "All" ? `All groups (${rawGroups.length})` : g,
          })));
          filterWrap.append(groupSelect);
        }
      }
    };

    const renderRows = () => {
      listWrap.replaceChildren();
      if (tab === "voices") {
        const filtered = voices.filter((v) => {
          if (groupFilter !== "All" && v.group !== groupFilter) return false;
          if (!query) return true;
          const hay = `${v.name} ${v.group} ${v.description || ""} ${v.transcript || ""}`.toLowerCase();
          return hay.includes(query);
        });
        if (!filtered.length) {
          listWrap.append(makeEl("p", {
            text: voices.length
              ? "No voices match your filter."
              : "No saved voices yet. Save voices in Soundstage or design one in Audio Studio.",
            style: "font-size:13px;color:var(--muted,#4a5c56);margin:6px 0;",
          }));
          return;
        }
        for (const v of filtered) {
          const previewAudio = makeEl("audio", {
            controls: true,
            preload: "none",
            src: `${apiBase}/voices/audio?key=${encodeURIComponent(v.key)}${v.audio_version ? `&v=${encodeURIComponent(v.audio_version)}` : ""}`,
            style: "height:32px;max-width:200px;",
          });
          const isEditing = editingKey === v.key;
          const rowChildren = [
            makeEl("div", {style: "display:flex;flex-direction:column;gap:2px;min-width:170px;flex:1;"}, [
              makeEl("div", {style: "display:flex;align-items:center;gap:7px;flex-wrap:wrap;"}, [
                makeEl("strong", {text: v.name, style: "font-size:14px;"}),
                makeEl("span", {class: "badge soft", text: v.group || "Global"}),
              ]),
              makeEl("span", {
                text: v.description || (v.transcript ? `"${v.transcript}"` : ""),
                style: "font-size:12px;color:var(--muted,#4a5c56);",
              }),
            ]),
            previewAudio,
            makeEl("div", {style: "display:flex;gap:5px;flex-wrap:wrap;align-items:center;"}, [
              makeEl("button", {
                type: "button",
                class: "btn compact",
                text: isEditing ? "Cancel" : "Edit",
                onclick: () => {
                  editingKey = isEditing ? null : v.key;
                  setStatus("");
                  renderRows();
                },
              }),
              onSelect ? makeEl("button", {
                type: "button",
                class: "btn primary compact",
                text: callerLabel && callerLabel !== "Studio" ? `Use in ${callerLabel}` : "Use Voice",
                onclick: () => {
                  close();
                  onSelect(v);
                },
              }) : null,
            ]),
          ];
          const rowEl = makeEl("div", {class: "h3-ak-modal-row"}, rowChildren);
          listWrap.append(rowEl);

          if (isEditing) {
            const nameEl = makeEl("input", {type: "text", class: "field", value: v.name, placeholder: "Voice name"});
            const descEl = makeEl("input", {type: "text", class: "field", value: v.description || "", placeholder: "Voice description"});
            const transEl = makeEl("input", {type: "text", class: "field", value: v.transcript || "", placeholder: "Exact clip transcript"});
            const otherGroups = rawGroups.filter((g) => g !== (v.group || "Global"));
            const copySel = otherGroups.length
              ? makeEl("select", {class: "field compact-select"}, otherGroups.map((g) => makeEl("option", {value: g, text: g})))
              : null;

            const editor = makeEl("div", {
              style: "display:flex;flex-direction:column;gap:6px;padding:9px 11px;border-radius:8px;border:1px solid var(--dash,#a2bbb0);background:var(--surface,#ffffff);",
            }, [
              makeEl("div", {style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:6px;"}, [
                nameEl, descEl, transEl,
              ]),
              makeEl("div", {style: "display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;align-items:center;"}, [
                makeEl("div", {style: "display:flex;gap:6px;flex-wrap:wrap;align-items:center;"}, [
                  makeEl("button", {
                    type: "button",
                    class: "btn primary compact",
                    text: "Save changes",
                    onclick: async () => {
                      try {
                        setStatus("");
                        const res = await postJson("/voices/update", {
                          key: v.key,
                          name: nameEl.value,
                          description: descEl.value,
                          transcript: transEl.value,
                        });
                        editingKey = null;
                        syncChange(res);
                      } catch (err) { setStatus(err.message); }
                    },
                  }),
                  copySel,
                  copySel ? makeEl("button", {
                    type: "button",
                    class: "btn compact",
                    text: "Copy to group",
                    onclick: async () => {
                      try {
                        setStatus("");
                        const res = await postJson("/voices/copy", {key: v.key, group: copySel.value});
                        syncChange(res);
                      } catch (err) { setStatus(err.message); }
                    },
                  }) : null,
                ]),
                makeEl("button", {
                  type: "button",
                  class: "btn quiet compact",
                  text: "Delete",
                  onclick: async () => {
                    if (!confirm(`Delete saved voice "${v.name}" from ${v.group || "Global"}? This also removes it from Soundstage.`)) return;
                    try {
                      setStatus("");
                      const res = await postJson("/voices/delete", {key: v.key});
                      editingKey = null;
                      syncChange(res);
                    } catch (err) { setStatus(err.message); }
                  },
                }),
              ]),
            ]);
            listWrap.append(editor);
          }
        }
      } else {
        const filtered = sounds.filter((s) => {
          if (!query) return true;
          return `${s.name} ${s.description || ""}`.toLowerCase().includes(query);
        });
        if (!filtered.length) {
          listWrap.append(makeEl("p", {
            text: sounds.length ? "No sounds match your filter." : "No saved sounds yet. Generate sound effects or ambient beds first.",
            style: "font-size:13px;color:var(--muted,#4a5c56);margin:6px 0;",
          }));
          return;
        }
        for (const s of filtered) {
          const previewAudio = makeEl("audio", {
            controls: true,
            preload: "none",
            src: `${apiBase}/sounds/audio?name=${encodeURIComponent(s.name)}${s.audio_version ? `&v=${encodeURIComponent(s.audio_version)}` : ""}`,
            style: "height:32px;max-width:200px;",
          });
          listWrap.append(makeEl("div", {class: "h3-ak-modal-row"}, [
            makeEl("div", {style: "display:flex;flex-direction:column;gap:2px;min-width:170px;flex:1;"}, [
              makeEl("div", {style: "display:flex;align-items:center;gap:7px;"}, [
                makeEl("strong", {text: s.name, style: "font-size:14px;"}),
                makeEl("span", {class: "badge soft mono", text: `${s.duration}s`}),
              ]),
              makeEl("span", {text: s.description || "", style: "font-size:12px;color:var(--muted,#4a5c56);"}),
            ]),
            previewAudio,
            onSelectSound ? makeEl("button", {
              type: "button",
              class: "btn primary compact",
              text: "Use Sound",
              onclick: () => {
                close();
                onSelectSound(s);
              },
            }) : null,
          ]));
        }
      }
    };

    renderTabsAndGroups();
    renderRows();

    const footerLeft = makeEl("div", {style: "display:flex;gap:8px;flex-wrap:wrap;align-items:center;"}, [
      onDesignNew ? makeEl("button", {
        type: "button",
        class: "btn compact",
        text: "+ Design a new voice",
        onclick: () => {
          close();
          onDesignNew();
        },
      }) : null,
      makeEl("span", {
        text: "Shared with Soundstage Voice Library",
        style: "font-size:11.5px;color:var(--muted,#4a5c56);",
      }),
    ]);

    const modal = makeEl("div", {class: "h3-ak-modal", role: "dialog", "aria-label": "Voice and Sound Library"}, [
      makeEl("div", {style: "display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;"}, [
        makeEl("strong", {text: "Voice & Sound Library", style: "font-size:17px;"}),
        tabWrap,
      ]),
      filterWrap,
      statusLine,
      listWrap,
      makeEl("div", {style: "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding-top:8px;border-top:1px solid var(--line,#d6e1dc);"}, [
        footerLeft,
        makeEl("button", {type: "button", class: "btn compact", text: "Close", onclick: close}),
      ]),
    ]);

    backdrop.append(modal);
    document.body.append(backdrop);
  };

  /**
   * Clean Media & Session Clip Picker Modal (replaces raw `.wav`/`.mp4` file path boxes).
   */
  const openMediaClipModal = async ({
    apiBase = "/audio/api",
    kind = "all",
    title = "Choose Audio or Video Clip",
    sessionTakes = [],
    onPick,
  } = {}) => {
    const backdrop = makeEl("div", {class: "h3-ak-modal-backdrop"});
    const close = () => backdrop.remove();
    backdrop.addEventListener("click", (ev) => { if (ev.target === backdrop) close(); });

    let items = [];
    try {
      const res = await fetch(`${apiBase}/media?kind=${encodeURIComponent(kind)}&limit=48`, {credentials: "same-origin"});
      if (res.ok) items = (await res.json())?.items || [];
    } catch { /* ignore */ }

    let activeTab = sessionTakes.length ? "takes" : "media";
    let query = "";

    const tabBar = makeEl("div", {class: "seg", role: "group", "aria-label": "Clip source"});
    const listWrap = makeEl("div", {style: "display:flex;flex-direction:column;gap:8px;"});
    const searchInput = makeEl("input", {
      type: "search",
      class: "field",
      placeholder: "Filter clips by filename or title…",
      style: "min-height:36px;",
      oninput: (ev) => {
        query = (ev.target.value || "").trim().toLowerCase();
        draw();
      },
    });

    const draw = () => {
      tabBar.replaceChildren(
        makeEl("button", {
          type: "button",
          "aria-pressed": String(activeTab === "takes"),
          text: `Session Takes (${sessionTakes.length})`,
          onclick: () => { activeTab = "takes"; draw(); },
        }),
        makeEl("button", {
          type: "button",
          "aria-pressed": String(activeTab === "media"),
          text: `Media Library (${items.length})`,
          onclick: () => { activeTab = "media"; draw(); },
        }),
      );

      listWrap.replaceChildren();
      const sourceRows = activeTab === "takes"
        ? sessionTakes.map((t) => ({
            name: t.title || t.name,
            sub: `${t.meta || "Take"}${t.duration_seconds ? ` · ${t.duration_seconds}s` : ""}`,
            path: t.audio_path,
            url: t.audio_url,
            kind: "audio",
          }))
        : items.map((m) => ({
            name: m.name,
            sub: m.kind === "video" ? "Video clip" : "Audio clip",
            path: m.path,
            url: m.url,
            kind: m.kind,
          }));

      const filtered = sourceRows.filter((r) => !query || `${r.name} ${r.sub}`.toLowerCase().includes(query));
      if (!filtered.length) {
        listWrap.append(makeEl("p", {
          text: activeTab === "takes"
            ? "No takes generated in this session yet. Switch to Media Library or upload a file."
            : "No matching clips found in the Media Library.",
          style: "font-size:13px;color:var(--muted,#4a5c56);margin:6px 0;",
        }));
        return;
      }

      for (const row of filtered) {
        const preview = row.kind === "audio" && row.url
          ? makeEl("audio", {controls: true, preload: "none", src: row.url, style: "height:30px;max-width:190px;"})
          : null;
        listWrap.append(makeEl("div", {class: "h3-ak-modal-row"}, [
          makeEl("div", {style: "display:flex;flex-direction:column;gap:2px;min-width:160px;flex:1;"}, [
            makeEl("strong", {text: row.name, style: "font-size:13.5px;word-break:break-word;"}),
            makeEl("span", {text: row.sub, style: "font-size:12px;color:var(--muted,#4a5c56);"}),
          ]),
          preview,
          makeEl("button", {
            type: "button",
            class: "btn primary compact",
            text: "Choose",
            onclick: () => {
              close();
              if (onPick) onPick({name: row.name, path: row.path, url: row.url, kind: row.kind});
            },
          }),
        ]));
      }
    };

    draw();

    const modal = makeEl("div", {class: "h3-ak-modal", role: "dialog", "aria-label": title}, [
      makeEl("div", {style: "display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;"}, [
        makeEl("strong", {text: title, style: "font-size:17px;"}),
        tabBar,
      ]),
      searchInput,
      listWrap,
      makeEl("div", {style: "display:flex;justify-content:flex-end;padding-top:8px;border-top:1px solid var(--line,#d6e1dc);"}, [
        makeEl("button", {type: "button", class: "btn compact", text: "Cancel", onclick: close}),
      ]),
    ]);

    backdrop.append(modal);
    document.body.append(backdrop);
  };

  window.H3AudioKit = {
    QUICK_TAGS_EN,
    QUICK_TAGS_ZH,
    insertAtCursor,
    wrapAtCursor,
    bindWaveformBars,
    bindWordSyncStrip,
    renderBreezeTagBar,
    renderDrama3TagBar,
    openVoicePickerModal,
    openMediaClipModal,
    notifyLibraryChanged,
    onLibraryChanged,
  };
})();
