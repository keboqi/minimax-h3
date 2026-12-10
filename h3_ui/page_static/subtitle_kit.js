"use strict";
// Shared Subtitle & Translation UI Kit (`/page-common/subtitle_kit.js`)
// Reused by Audio Studio (`/audio/#transcribe`, `/audio/#align`) and Storyboard Subtitle Studio (`/storyboard/`).
(() => {
  const STORAGE_KEYS = {
    translator: ["h3-subtitle-translator", "h3-storyboard-subtitle-translator"],
    model: ["h3-subtitle-model", "h3-storyboard-subtitle-model"],
    hymtContext: ["h3-subtitle-hymt-context", "h3-storyboard-hymt-context"],
    language: ["h3-subtitle-language"],
    layout: ["h3-subtitle-layout"],
  };

  const DEFAULT_LAYOUTS = [
    ["Original", "original"],
    ["Bilingual", "bilingual"],
    ["Translated", "translated"],
  ];

  const readStorage = (keys, fallback = "") => {
    for (const key of keys) {
      try {
        const val = localStorage.getItem(key);
        if (val !== null && val !== "") return val;
      } catch { /* private browsing */ }
    }
    return fallback;
  };

  const writeStorage = (keys, value) => {
    for (const key of keys) {
      try {
        localStorage.setItem(key, String(value));
      } catch { /* ignore */ }
    }
  };

  const loadPrefs = () => ({
    translator: readStorage(STORAGE_KEYS.translator, ""),
    model: readStorage(STORAGE_KEYS.model, ""),
    includeContext: readStorage(STORAGE_KEYS.hymtContext, "false") === "true",
    language: readStorage(STORAGE_KEYS.language, ""),
    layout: readStorage(STORAGE_KEYS.layout, "bilingual"),
  });

  const savePref = (name, value) => {
    const keys = STORAGE_KEYS[name];
    if (keys) writeStorage(keys, value);
  };

  const resolveTranslator = ({translators = [], gpu = true, saved = ""} = {}) => {
    const supported = translators.map((t) => (typeof t === "string" ? t : t.key));
    const current = saved || loadPrefs().translator;
    if (current && supported.includes(current) && (current !== "hymt" || gpu)) {
      return current;
    }
    if (gpu && supported.includes("hymt")) return "hymt";
    if (supported.includes("llm")) return "llm";
    return supported[0] || "gemini";
  };

  const resolveModel = ({models = [], saved = ""} = {}) => {
    const current = saved || loadPrefs().model;
    if (current && models.includes(current)) return current;
    return models[0] || "";
  };

  const buildTranslationOptions = ({
    language,
    translator,
    model = "",
    includeContext = false,
  } = {}) => {
    if (translator === "hymt") {
      return {
        language,
        translator: "hymt",
        include_context: Boolean(includeContext),
      };
    }
    if (translator === "gemini") {
      return {
        language,
        translator: "gemini",
        ...(model ? {model} : {}),
      };
    }
    return {
      language,
      translator: "llm",
    };
  };

  const translatorBadgeLabel = (translator) => (
    translator === "hymt" ? "Local GPU"
      : translator === "llm" ? "System LLM"
        : "Gemini API"
  );

  // Simple internal DOM helper compatible with both Audio Studio and Storyboard.
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class" || k === "className") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k === "checked") node.checked = Boolean(v);
      else if (k === "disabled") node.disabled = Boolean(v);
      else if (k === "selected") node.selected = Boolean(v);
      else if (k === "value") node.value = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  };

  const renderTranslatorPicker = (opts = {}) => {
    const {
      gpu = true,
      translators = [],
      models = [],
      globalLlmSummary = "",
      translator: rawTranslator = "",
      model: rawModel = "",
      includeContext = false,
      onChange = () => {},
      classes = {},
    } = opts;

    const translator = resolveTranslator({translators, gpu, saved: rawTranslator});
    const model = resolveModel({models, saved: rawModel});
    const cls = {
      box: classes.box || "stack tight",
      header: classes.header || "row between gap-sm",
      seg: classes.seg || "seg three compact-seg",
      badge: classes.badge || "badge soft",
      badgeLocal: classes.badgeLocal || classes.badge || "badge soft",
      field: classes.field || "field",
      fieldWrap: classes.fieldWrap || "stack tight",
      check: classes.check || "check-row",
      note: classes.note || "small muted",
    };

    const emit = (patch) => {
      const next = {translator, model, includeContext, ...patch};
      if ("translator" in patch) savePref("translator", next.translator);
      if ("model" in patch) savePref("model", next.model);
      if ("includeContext" in patch) savePref("hymtContext", next.includeContext);
      onChange(next);
    };

    const segBtn = (label, key, {disabled = false, title = ""} = {}) => el("button", {
      type: "button",
      "aria-pressed": String(translator === key),
      disabled,
      title,
      onclick: () => emit({translator: key}),
    }, label);

    let detail;
    if (translator === "hymt") {
      detail = el("div", {class: "stack tight"},
        el("label", {class: cls.check},
          el("input", {
            type: "checkbox",
            checked: Boolean(includeContext),
            onchange: (ev) => emit({includeContext: ev.target.checked}),
          }),
          el("span", {}, "Include previous lines (slower)")),
        el("p", {class: cls.note}, "Runs local tencent/Hy-MT2-1.8B on the GPU worker. No API key needed."));
    } else if (translator === "llm") {
      detail = el("p", {class: cls.note},
        `Uses Global LLM: ${globalLlmSummary || "Configured in System"}.`);
    } else {
      detail = el("div", {class: "stack tight"},
        el("label", {class: cls.fieldWrap},
          el("span", {class: cls.note}, "Gemini model"),
          el("select", {
            class: cls.field,
            "aria-label": "Translation Gemini model",
            onchange: (ev) => emit({model: ev.target.value}),
          }, models.map((name) => el("option", {value: name, selected: name === model}, name)))),
        el("p", {class: cls.note}, "Uses System Gemini key or server GEMINI_API_KEY."));
    }

    return el("div", {class: cls.box},
      el("div", {class: cls.header},
        el("strong", {class: "small"}, "Translator"),
        el("span", {class: translator === "hymt" ? cls.badgeLocal : cls.badge}, translatorBadgeLabel(translator))),
      el("div", {class: cls.seg, role: "group", "aria-label": "Translation engine"},
        segBtn("Hy-MT2 1.8B", "hymt", {
          disabled: !gpu,
          title: gpu ? "Local tencent/Hy-MT2-1.8B on GPU (no API key)" : "Requires GPU endpoint",
        }),
        segBtn("Global LLM", "llm", {
          title: "Use the global LLM configured in System",
        }),
        segBtn("Gemini API", "gemini", {
          title: "Use a specific Gemini / Gemma model directly",
        })),
      detail);
  };

  const renderLayoutPicker = ({
    value = "bilingual",
    onChange = () => {},
    className = "seg three compact-seg",
    ariaLabel = "Subtitle export layout",
    layouts = DEFAULT_LAYOUTS,
  } = {}) => el("div", {class: className, role: "group", "aria-label": ariaLabel},
    layouts.map(([label, id]) => el("button", {
      type: "button",
      "aria-pressed": String(value === id),
      onclick: () => {
        savePref("layout", id);
        onChange(id);
      },
    }, label)));

  const populateLanguageSelect = (selectEl, languages = [], selected = "") => {
    if (!selectEl) return "";
    const list = Array.isArray(languages) ? languages : [];
    const chosen = list.includes(selected) ? selected : (list[0] || "");
    selectEl.replaceChildren(...list.map((name) => el("option", {
      value: name,
      selected: name === chosen,
    }, name)));
    if (chosen) selectEl.value = chosen;
    return chosen;
  };

  window.H3SubtitleKit = {
    DEFAULT_LAYOUTS,
    loadPrefs,
    savePref,
    resolveTranslator,
    resolveModel,
    buildTranslationOptions,
    translatorBadgeLabel,
    renderTranslatorPicker,
    renderLayoutPicker,
    populateLanguageSelect,
  };
})();
