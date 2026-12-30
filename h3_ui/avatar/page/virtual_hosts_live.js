// Real-time Interactive 1-on-1 Live Talk Controller for Avatar Studio -> Virtual Hosts (2D)
// Wires Haru (vLLM / Llama), AmphionLive-1.0, and Fish Audio Realtime1-Mini to the live 2D puppet stage.

const $ = (id) => document.getElementById(id);
const h = (tag, attrs = {}, children = []) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") el.textContent = String(v);
    else if (k === "onClick") el.addEventListener("click", v);
    else if (k === "onInput") el.addEventListener("input", v);
    else if (k === "onChange") el.addEventListener("change", v);
    else if (k === "class") el.className = v;
    else if (k in el && typeof v === "boolean") el[k] = v;
    else el.setAttribute(k, String(v));
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) el.append(ch);
  }
  return el;
};

const STORAGE_KEY = "h3_vh_live_prefs_v1";
const TARGET_SR = 24000;

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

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

function loadSavedPrefs() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function savePrefs(patch) {
  try {
    const prev = loadSavedPrefs();
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...prev, ...patch }));
  } catch { /* ignore storage quota */ }
}

function parseBeatAtS(raw) {
  if (raw === undefined || raw === null || raw === "") return undefined;
  const v = Number(raw);
  if (!Number.isFinite(v) || v < 0) return undefined;
  return Math.min(3600, Math.round(v * 10) / 10);
}

export function backendSupportsRuntimeBeats(backendId, backends = []) {
  const hit = (backends || []).find((b) => b.id === backendId);
  if (hit && typeof hit.supports_runtime_beats === "boolean") {
    return hit.supports_runtime_beats;
  }
  return backendId === "amphion_live" || backendId === "fish_realtime1_mini" || backendId === "minicpm_o" || backendId === "gemini_live";
}

export function backendSupportsVision(backendId, backends = []) {
  const hit = (backends || []).find((b) => b.id === backendId);
  if (hit && typeof hit.supports_vision === "boolean") {
    return hit.supports_vision;
  }
  return backendId === "minicpm_o" || backendId === "gemini_live" || backendId === "gemini_live_duplex";
}

export function backendIsCloud(backendId, backends = []) {
  const hit = (backends || []).find((b) => b.id === backendId);
  if (hit && typeof hit.is_cloud === "boolean") {
    return hit.is_cloud;
  }
  return backendId === "gemini_live" || backendId === "gemini_live_duplex";
}

function resampleFloatToPcm16(input, srcRate, dstRate = TARGET_SR) {
  if (!input || !input.length) return new Int16Array(0);
  if (Math.abs(srcRate - dstRate) < 1) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    }
    return out;
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] || 0;
    const b = input[Math.min(idx + 1, input.length - 1)] || a;
    const s = Math.max(-1, Math.min(1, a + (b - a) * frac));
    out[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
  }
  return out;
}

function b64Pcm16ToFloat32(b64) {
  const bin = atob(b64);
  const len = bin.length - (bin.length % 2);
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const samples = len / 2;
  const out = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768;
  }
  return out;
}

const MIC_WORKLET_CODE = `
class VhMicCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs && inputs[0] && inputs[0][0];
    if (ch && ch.length) {
      this.port.postMessage(ch.slice());
    }
    return true;
  }
}
registerProcessor("vh-mic-capture", VhMicCaptureProcessor);
`;

export function initVirtualHostLive({
  apiBase = "/avatar/api",
  req,
  waitForVhRun,
  toast,
  isGpu,
  getSelectedHost,
  getCatalog,
  selectHostById,
  getStagePreview,
  onCallStateChange = () => {},
}) {
  const prefs = loadSavedPrefs();
  const state = {
    initialized: false,
    loaded: false,
    viewMode: "library", // "library" | "live"
    consoleTab: ["cues", "persona", "engine"].includes(prefs.consoleTab) ? prefs.consoleTab : "cues",
    config: null,
    backends: [],
    modelsByBackend: {},
    speakers: [],
    geminiVoices: [],
    personas: [],
    languages: [],
    vram: null,

    // Selections
    backend: prefs.backend || "amphion_live",
    modelPath: prefs.modelPath || "",
    endpointUrl: prefs.endpointUrl || "",
    port: prefs.port || "",
    maxModelLen: prefs.maxModelLen || "",
    voiceKey: prefs.voiceKey || "",
    selectedPersonaId: prefs.personaId || "",
    userName: prefs.userName || "You",
    greetOnStart: prefs.greetOnStart !== false,
    vadMode: prefs.vadMode === "ptt" ? "ptt" : "auto", // "auto" | "ptt"
    seeEnabled: Boolean(prefs.seeEnabled), // user opt-in for 1 FPS camera vision

    // Camera / Vision runtime
    cameraStatus: "off", // "off" | "requesting" | "active" | "denied" | "unavailable" | "ended"
    cameraStream: null,
    cameraTimer: null,
    cameraCanvas: null,
    cameraError: "",

    // Persona editor working state
    beats: [],
    personaDrawerOpen: false,
    personaDrawerTab: "generate", // "generate" | "manage"
    personaLlmTab: "built", // "built" | "paste"
    personaSourceType: "scratch", // "scratch" | "soundstage" | "dubbing" | "storyboard"
    personaSources: { soundstage: [], dubbing: [], storyboard: [] },
    personaSourcesLoaded: false,
    personaSourceProjectId: "",
    personaSourceCharId: "",
    advancedServingOpen: false,

    // Live call runtime
    active: false,
    preparing: false,
    ws: null,
    sessionId: "",
    activeSupportsBeats: false,
    callElapsedS: 0,

    // Audio playback
    playCtx: null,
    playGain: null,
    playVolume: Number.isFinite(Number(prefs.playVolume)) ? Number(prefs.playVolume) : 1.0,
    playMuted: false,
    nextPlayTime: 0,
    playStartTime: 0,
    activeSources: new Set(),

    // Mic capture
    micStream: null,
    micCtx: null,
    micSource: null,
    micNode: null,
    micWorkletUrl: "",
    micMuted: false,
    pttHeld: false,
    micPending: [],
    micPendingSamples: 0,

    // Transcript state
    lastBubbleKind: "",
    lastHostBubbleEl: null,
    turnCount: 0,
  };

  const safely = (fn) => async (...args) => {
    try {
      return await fn(...args);
    } catch (err) {
      toast?.(err?.message || String(err), true);
    }
  };

  const currentBackendMeta = () =>
    (state.backends || []).find((b) => b.id === state.backend) || null;

  const currentSupportsBeats = () =>
    backendSupportsRuntimeBeats(state.backend, state.backends);

  const currentSupportsVision = () =>
    backendSupportsVision(state.backend, state.backends);

  const currentIsCloud = () =>
    backendIsCloud(state.backend, state.backends);

  const currentSupportsTextChat = () => {
    const meta = currentBackendMeta();
    if (meta && typeof meta.supports_text_chat === "boolean") return meta.supports_text_chat;
    return state.backend !== "gemini_live_duplex";
  };

  const currentPersonaObj = () =>
    (state.personas || []).find((p) => p.persona_id === state.selectedPersonaId) || null;

  function currentServingPayload() {
    const payload = { backend: state.backend };
    if (state.modelPath) payload.model_path = state.modelPath;
    if (state.endpointUrl.trim()) payload.endpoint_url = state.endpointUrl.trim();
    const portNum = Number(state.port);
    if (Number.isFinite(portNum) && portNum > 0) payload.port = Math.round(portNum);
    const ctxNum = Number(state.maxModelLen);
    if (Number.isFinite(ctxNum) && ctxNum >= 4096) payload.max_model_len = Math.round(ctxNum);
    return payload;
  }

  function currentPersonaPayload() {
    const cfgVal = Number($("vh-live-cfg")?.value || 1.7);
    return {
      persona_name: currentPersonaObj()?.name || $("vh-live-role")?.value?.trim() || "Custom Persona",
      role_title: ($("vh-live-role")?.value || "").trim(),
      language: $("vh-live-lang")?.value || "",
      persona: ($("vh-live-persona-text")?.value || "").trim(),
      user_relationship: ($("vh-live-relationship")?.value || "").trim(),
      context: ($("vh-live-context")?.value || "").trim(),
      greeting: ($("vh-live-greeting")?.value || "").trim(),
      backchannel_level: $("vh-live-backchannel")?.value || "mid",
      guidance_scale: Number.isFinite(cfgVal) ? cfgVal : 1.7,
      beats: (state.beats || [])
        .map((b) => {
          const item = { cue: String(b.cue || "").trim(), text: String(b.text || "").trim() };
          const atS = parseBeatAtS(b.at_s);
          if (atS !== undefined) item.at_s = atS;
          return item;
        })
        .filter((b) => b.text || b.cue),
    };
  }

  function setConsoleTab(tab) {
    const next = ["cues", "persona", "engine"].includes(tab) ? tab : "cues";
    state.consoleTab = next;
    savePrefs({ consoleTab: next });
    $("vh-live-console-tabs")?.querySelectorAll?.("button[data-console-tab]")?.forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.consoleTab === next));
    });
    if ($("vh-console-panel-cues")) $("vh-console-panel-cues").hidden = next !== "cues";
    if ($("vh-console-panel-persona")) $("vh-console-panel-persona").hidden = next !== "persona";
    if ($("vh-console-panel-engine")) $("vh-console-panel-engine").hidden = next !== "engine";
  }

  function syncRailSummary() {
    const enginePill = $("vh-rail-engine-pill");
    const summary = $("vh-rail-summary");
    if (enginePill) {
      const bk = currentBackendMeta()?.short || currentBackendMeta()?.label || state.backend || "";
      const vramSt = state.vram?.haru_state || "idle";
      enginePill.hidden = !bk;
      if (bk) enginePill.textContent = `${bk} · ${vramSt}`;
    }
    if (summary && state.viewMode === "live") {
      const hostName = getSelectedHost?.()?.name || "No host";
      const bk = currentBackendMeta()?.short || state.backend || "Backend";
      summary.replaceChildren(
        h("span", { class: "vh-status-dot", "aria-hidden": "true" }),
        h("span", { text: `Live Desk · ${hostName} · ${bk}` }),
      );
    } else if (summary) {
      summary.replaceChildren(
        h("span", { class: "vh-status-dot", "aria-hidden": "true" }),
        h("span", { text: "Synced with Podcast Studio & Soundstage" }),
      );
    }
  }

  function setViewMode(mode) {
    state.viewMode = mode === "live" ? "live" : "library";
    const wsEl = $("virtual-hosts-workspace");
    if (wsEl) wsEl.dataset.vhView = state.viewMode;
    document.querySelectorAll?.("#vh-mode-seg button[data-vh-view]")?.forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.vhView === state.viewMode));
    });
    if ($("vh-library-col")) $("vh-library-col").hidden = state.viewMode === "live";
    if ($("vh-live-transcript-col")) $("vh-live-transcript-col").hidden = state.viewMode !== "live";
    if ($("vh-live-console-col")) $("vh-live-console-col").hidden = state.viewMode !== "live";
    if ($("vh-preview-footer")) $("vh-preview-footer").hidden = state.viewMode === "live";
    if ($("vh-live-stage-dock")) $("vh-live-stage-dock").hidden = state.viewMode !== "live";
    if ($("vh-live-host-bar")) $("vh-live-host-bar").hidden = state.viewMode !== "live";

    if (state.viewMode === "live") {
      setConsoleTab(state.consoleTab);
      loadConfig().catch((err) => toast?.(err?.message || "Could not load Live Talk config.", true));
      syncHostSwitcher();
    } else if (!state.active) {
      teardownCamera();
    }
    syncRailSummary();
  }

  function syncHostSwitcher() {
    const sel = $("vh-live-host-select");
    const host = getSelectedHost?.();
    const list = getCatalog?.() || [];
    if (sel) {
      sel.replaceChildren(
        ...list.map((item) =>
          h("option", {
            value: item.id,
            selected: item.id === host?.id,
            text: `${item.name}${item.zh ? ` · ${item.zh}` : ""} (${item.style || "custom"})`,
          }),
        ),
      );
      if (host?.id) sel.value = host.id;
    }
    if ($("btn-vh-open-live-label")) {
      $("btn-vh-open-live-label").textContent = host ? `Talk Live with ${host.name}` : "Talk Live";
    }
    if ($("vh-live-chat-input")) {
      $("vh-live-chat-input").placeholder = host
        ? `Type a message to ${host.name}… (Enter to send)`
        : "Type a message to the virtual host…";
    }
    syncRailSummary();
  }

  async function loadConfig({ refreshVramOnly = false } = {}) {
    const qs = new URLSearchParams();
    if (state.backend) qs.set("backend", state.backend);
    if (state.modelPath) qs.set("model_path", state.modelPath);
    if (state.endpointUrl.trim()) qs.set("endpoint_url", state.endpointUrl.trim());
    if (state.port) qs.set("port", String(state.port));
    if (state.maxModelLen) qs.set("max_model_len", String(state.maxModelLen));
    const data = await req("GET", `/virtual-hosts/live/config?${qs.toString()}`);
    state.config = data;
    state.vram = data.vram || null;
    if (refreshVramOnly) {
      renderVramStatus();
      return data;
    }
    state.backends = data.backends || [];
    state.modelsByBackend = data.models_by_backend || {};
    state.speakers = data.speakers || [];
    state.geminiVoices = data.gemini_live_voices || [];
    state.personas = data.personas || [];
    state.languages = data.languages || [];
    state.loaded = true;

    if (!state.backends.some((b) => b.id === state.backend) && state.backends.length) {
      state.backend = state.backends[0].id;
    }
    const models = state.modelsByBackend[state.backend] || [];
    if (!state.modelPath || !models.some((m) => m.id === state.modelPath)) {
      state.modelPath = models[0]?.id || "";
    }
    if (currentIsCloud()) {
      const validGem = (state.geminiVoices || []).some((v) => `gemini:${v.id}` === state.voiceKey);
      if (state.voiceKey && !validGem) {
        state.voiceKey = "";
      }
    } else if (!state.voiceKey && state.speakers.length) {
      const firstValid = state.speakers.find((s) => s.valid_for_haru) || state.speakers[0];
      state.voiceKey = firstValid?.key || "";
    } else if (state.voiceKey && !state.speakers.some((s) => s.key === state.voiceKey)) {
      state.voiceKey = "";
    }

    renderBackendControls();
    renderVoiceControls();
    renderLanguageSelects();
    renderPersonasUI();
    if (!state.selectedPersonaId && state.personas.length) {
      applyPersonaToEditor(state.personas[0]);
    } else {
      const existing = currentPersonaObj();
      if (existing) applyPersonaToEditor(existing);
      else renderBeatsUI();
    }
    renderVramStatus();
    renderGlobalLlmBanner(data.global_llm);
    syncControlsEnabled();
    return data;
  }

  function renderGlobalLlmBanner(summary) {
    const slot = $("vh-persona-llm-banner");
    if (!slot || !globalThis.H3PageCommon?.activeLlmBanner) return;
    slot.replaceChildren(globalThis.H3PageCommon.activeLlmBanner(summary));
  }

  function renderVramStatus() {
    const pill = $("vh-live-vram-pill");
    if (!pill) return;
    const v = state.vram;
    if (currentIsCloud()) {
      const ready = Boolean(v?.api_key_ready ?? v?.haru_state === "warm");
      pill.textContent = ready ? "Cloud API · Ready (No GPU)" : "Cloud API · Set Gemini Key";
      pill.className = `pill mono ${ready ? "good" : "warn"}`;
      if ($("btn-vh-live-evict")) $("btn-vh-live-evict").disabled = true;
      syncRailSummary();
      return;
    }
    if (!v) {
      pill.textContent = "Server: idle";
      pill.className = "pill quiet-pill mono";
      return;
    }
    const st = String(v.haru_state || "evicted");
    const est = v.estimated_haru_gib ? ` · ~${v.estimated_haru_gib} GiB` : "";
    const free = typeof v.free_gib === "number" ? ` (${v.free_gib} GiB free)` : "";
    if (st === "warm") {
      pill.textContent = `Warm${v.restart_needed ? " · config changed" : ""}${free}`;
      pill.className = `pill mono ${v.restart_needed ? "warn" : "good"}`;
    } else if (st === "starting") {
      pill.textContent = `Starting…${est}`;
      pill.className = "pill info mono";
    } else if (st === "sleeping") {
      pill.textContent = `Sleeping in RAM${free}`;
      pill.className = "pill warn mono";
    } else {
      pill.textContent = v.cpu_only && !state.endpointUrl.trim()
        ? "CPU Workshop · Set remote URL"
        : `Cold${est}${free}`;
      pill.className = `pill mono ${v.cpu_only && !state.endpointUrl.trim() ? "warn" : "quiet-pill"}`;
    }
    if ($("btn-vh-live-evict")) {
      $("btn-vh-live-evict").disabled = state.active || state.preparing || st === "evicted";
    }
    syncRailSummary();
  }

  function renderBackendControls() {
    const backendSel = $("vh-live-backend");
    if (backendSel) {
      backendSel.replaceChildren(
        ...(state.backends || []).map((b) =>
          h("option", { value: b.id, selected: b.id === state.backend, text: b.label }),
        ),
      );
      backendSel.value = state.backend;
    }

    const modelSel = $("vh-live-model");
    const models = state.modelsByBackend[state.backend] || [];
    if (modelSel) {
      modelSel.replaceChildren(
        ...models.map((m) =>
          h("option", { value: m.id, selected: m.id === state.modelPath, text: m.label }),
        ),
      );
      if (state.modelPath) modelSel.value = state.modelPath;
    }

    const ctxSel = $("vh-live-ctx");
    if (ctxSel) {
      let opts = [];
      if (state.backend === "fish_realtime1_mini") {
        opts = (state.config?.fish_realtime_context_options || []).map((o) => ({
          value: String(o.tokens),
          label: o.label,
        }));
      } else if (state.backend === "minicpm_o") {
        opts = (state.config?.minicpm_context_options || []).map((o) => ({
          value: String(o.tokens),
          label: o.label,
        }));
      } else if (state.backend === "amphion_live") {
        opts = [
          { value: "16384", label: "16K slots (default · compact)" },
          { value: "32768", label: "32K slots (extended)" },
          { value: "65536", label: "64K slots (long session · 9B)" },
          { value: "131072", label: "128K slots (H200 / B200 · 9B)" },
        ];
      } else {
        opts = (state.config?.haru_context_options || []).map((o) => ({
          value: String(o.tokens),
          label: `${o.label}${o.locked ? " (locked)" : ""}`,
          disabled: Boolean(o.locked) && !state.endpointUrl.trim(),
        }));
      }
      ctxSel.replaceChildren(
        h("option", { value: "", text: "Auto (recommended for GPU)" }),
        ...opts.map((o) =>
          h("option", {
            value: o.value,
            disabled: Boolean(o.disabled),
            selected: String(state.maxModelLen) === o.value,
            text: o.label,
          }),
        ),
      );
      ctxSel.value = String(state.maxModelLen || "");
    }

    if ($("vh-live-endpoint")) $("vh-live-endpoint").value = state.endpointUrl || "";
    if ($("vh-live-port")) {
      $("vh-live-port").placeholder = String(currentBackendMeta()?.default_port || 8765);
      $("vh-live-port").value = state.port || "";
    }
    if ($("vh-live-user-name")) $("vh-live-user-name").value = state.userName || "You";
    if ($("vh-live-greet-start")) $("vh-live-greet-start").checked = Boolean(state.greetOnStart);

    // Capability badges
    const caps = $("vh-live-backend-caps");
    const meta = currentBackendMeta();
    const supportsBeats = currentSupportsBeats();
    const supportsVision = currentSupportsVision();
    const isCloud = currentIsCloud();
    const supportsText = currentSupportsTextChat();
    if (caps && meta) {
      const badges = [
        h("span", { class: "pill good mono", text: supportsText ? "Live Voice + Text" : "Full-Duplex Voice" }),
        h("span", {
          class: `pill mono ${supportsBeats ? "good" : "quiet-pill"}`,
          text: supportsBeats ? "Runtime Beats ✓" : "Runtime Beats: Embedded",
        }),
        h("span", {
          class: `pill mono ${supportsVision ? "good" : "quiet-pill"}`,
          text: supportsVision ? "Camera Vision (1 FPS) ✓" : "Audio Only",
        }),
      ];
      if (isCloud) {
        badges.push(h("span", { class: "pill info mono", text: "Cloud API · Built-in Voices" }));
      } else {
        badges.push(h("span", {
          class: `pill mono ${meta.requires_voice_preset ? "warn" : "quiet-pill"}`,
          text: meta.requires_voice_preset ? "Voice Clip Required" : "Voice Cloning Optional",
        }));
      }
      caps.replaceChildren(...badges);
    }

    if (!supportsVision && state.cameraStream) {
      teardownCamera();
    }
    syncCameraUI();
    renderBeatsUI();
  }

  function renderVoiceControls() {
    const sel = $("vh-live-voice");
    if (!sel) return;
    const meta = currentBackendMeta();
    if (currentIsCloud()) {
      const gVoices = state.geminiVoices || [];
      const groups = [
        { key: "male", label: "Gemini Live · Male Voices" },
        { key: "female", label: "Gemini Live · Female Voices" },
        { key: "default", label: "Gemini Live · Default Preset" },
      ];
      const children = [
        h("option", {
          value: "",
          selected: !state.voiceKey,
          text: "Auto Gemini Voice (match host gender)",
        }),
      ];
      const used = new Set();
      for (const grp of groups) {
        const list = gVoices.filter((v) => (v.gender || "default") === grp.key);
        if (!list.length) continue;
        list.forEach((v) => used.add(v.id));
        children.push(
          h("optgroup", { label: grp.label },
            list.map((v) => {
              const styleBit = v.style ? ` · ${v.style}` : "";
              const pitchBit = v.pitch ? ` (${v.pitch})` : "";
              const text = v.label || `${v.id}${styleBit}${pitchBit}`;
              return h("option", {
                value: `gemini:${v.id}`,
                selected: state.voiceKey === `gemini:${v.id}`,
                text,
              });
            }),
          ),
        );
      }
      const rest = gVoices.filter((v) => !used.has(v.id));
      if (rest.length) {
        children.push(
          ...rest.map((v) =>
            h("option", {
              value: `gemini:${v.id}`,
              selected: state.voiceKey === `gemini:${v.id}`,
              text: v.label || v.id,
            }),
          ),
        );
      }
      sel.replaceChildren(...children);
      sel.value = state.voiceKey || "";
      if ($("btn-vh-live-voice-preview")) $("btn-vh-live-voice-preview").disabled = true;
      return;
    }
    const reqVoice = Boolean(meta?.requires_voice_preset);
    const items = state.speakers || [];
    const grouped = new Map();
    for (const spk of items) {
      const grp = spk.group || "Global";
      if (!grouped.has(grp)) grouped.set(grp, []);
      grouped.get(grp).push(spk);
    }

    const children = [
      h("option", {
        value: "",
        selected: !state.voiceKey,
        text: reqVoice
          ? (items.length ? "— Select a Voice Preset (required for Haru) —" : "— Upload or create a Voice Preset first —")
          : "Default Backend Voice (no cloning)",
      }),
    ];
    for (const [grp, list] of grouped.entries()) {
      children.push(
        h("optgroup", { label: grp },
          list.map((spk) => {
            const durTag = typeof spk.duration_s === "number" ? ` · ${spk.duration_s.toFixed(1)}s` : "";
            const langTag = spk.language ? ` [${String(spk.language).toUpperCase()}]` : "";
            return h("option", {
              value: spk.key,
              selected: spk.key === state.voiceKey,
              text: `${spk.name}${langTag}${durTag}`,
            });
          }),
        ),
      );
    }
    sel.replaceChildren(...children);
    sel.value = state.voiceKey || "";

    if ($("btn-vh-live-voice-preview")) {
      $("btn-vh-live-voice-preview").disabled = !state.voiceKey;
    }
  }

  function renderLanguageSelects() {
    const langs = state.languages || [];
    for (const id of ["vh-live-lang", "vh-persona-llm-lang"]) {
      const sel = $(id);
      if (!sel) continue;
      const prev = sel.value;
      sel.replaceChildren(
        h("option", { value: "", text: id === "vh-live-lang" ? "Auto-detect" : "Auto (match prompt)" }),
        ...langs.map((l) => h("option", { value: l.code, text: `${l.label} (${l.code})` })),
      );
      if (prev) sel.value = prev;
    }
  }

  function applyPersonaToEditor(preset) {
    if (!preset) return;
    state.selectedPersonaId = preset.persona_id;
    savePrefs({ personaId: preset.persona_id });
    if ($("vh-live-role")) $("vh-live-role").value = preset.role_title || "";
    if ($("vh-live-lang")) $("vh-live-lang").value = preset.language || "";
    if ($("vh-live-persona-text")) $("vh-live-persona-text").value = preset.persona || "";
    if ($("vh-live-relationship")) $("vh-live-relationship").value = preset.user_relationship || "";
    if ($("vh-live-context")) $("vh-live-context").value = preset.context || "";
    if ($("vh-live-greeting")) $("vh-live-greeting").value = preset.greeting || "";
    if ($("vh-live-backchannel")) $("vh-live-backchannel").value = preset.backchannel_level || "mid";
    const cfg = Number(preset.guidance_scale || 1.7);
    if ($("vh-live-cfg")) $("vh-live-cfg").value = String(cfg);
    if ($("vh-live-cfg-val")) $("vh-live-cfg-val").textContent = cfg.toFixed(2);
    state.beats = (preset.beats || []).map((b) => ({
      cue: String(b.cue || ""),
      text: String(b.text || ""),
      ...(parseBeatAtS(b.at_s) !== undefined ? { at_s: parseBeatAtS(b.at_s) } : {}),
    }));
    if (preset.default_voice_id && state.speakers.some((s) => s.key === preset.default_voice_id) && !state.active) {
      state.voiceKey = preset.default_voice_id;
      savePrefs({ voiceKey: state.voiceKey });
      renderVoiceControls();
    }
    if (preset.default_avatar_id && !state.active) {
      const cat = getCatalog?.() || [];
      if (cat.some((a) => a.id === preset.default_avatar_id) && getSelectedHost?.()?.id !== preset.default_avatar_id) {
        selectHostById?.(preset.default_avatar_id).catch(() => {});
      }
    }
    if ($("vh-live-pivot-persona-name")) {
      $("vh-live-pivot-persona-name").textContent = preset.name
        ? `Active: ${preset.name} — push edits on air without reconnecting.`
        : "Push persona, context, or language changes without reconnecting.";
    }
    renderPersonasUI();
    renderBeatsUI();
  }

  async function loadPersonaSources(force = false) {
    if (state.personaSourcesLoaded && !force) {
      renderPersonaSourcePicker();
      return;
    }
    try {
      const data = await req("GET", "/virtual-hosts/personas/sources");
      state.personaSources = data?.sources || { soundstage: [], dubbing: [], storyboard: [] };
      state.personaSourcesLoaded = true;
    } catch {
      state.personaSources = { soundstage: [], dubbing: [], storyboard: [] };
    }
    renderPersonaSourcePicker();
  }

  function renderPersonaSourcePicker() {
    const srcType = state.personaSourceType || "scratch";
    const isSource = srcType !== "scratch";
    $("vh-persona-source-seg")?.querySelectorAll("button[data-psrc]")?.forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.psrc === srcType));
    });
    if ($("vh-persona-source-box")) $("vh-persona-source-box").hidden = !isSource;
    if ($("btn-vh-persona-source-refresh")) $("btn-vh-persona-source-refresh").hidden = !isSource;
    if ($("vh-persona-llm-idea-label")) {
      $("vh-persona-llm-idea-label").textContent = isSource
        ? "Extra Direction / Angle (optional · overrides or adds to source character)"
        : "Persona Concept / Role Idea";
    }
    if ($("vh-persona-llm-idea")) {
      $("vh-persona-llm-idea").placeholder = isSource
        ? "Optional: e.g. chatting backstage right after recording, extra playful about scene 3…"
        : "e.g. A cozy midnight ramen chef in Neo-Tokyo who gives surprisingly wise life and creative advice";
    }
    if (!isSource) return;

    const labels = {
      soundstage: { proj: "Soundstage Project", char: "Speaker / Director" },
      dubbing: { proj: "Dubbing Project / Session", char: "Speaker / Director" },
      storyboard: { proj: "Storyboard", char: "Character / Director" },
    };
    if ($("vh-persona-source-proj-label")) $("vh-persona-source-proj-label").textContent = labels[srcType]?.proj || "Project";
    if ($("vh-persona-source-char-label")) $("vh-persona-source-char-label").textContent = labels[srcType]?.char || "Character";

    const projects = state.personaSources?.[srcType] || [];
    const projSel = $("vh-persona-source-project");
    const charSel = $("vh-persona-source-char");
    const metaEl = $("vh-persona-source-meta");
    if (!projects.length) {
      state.personaSourceProjectId = "";
      state.personaSourceCharId = "";
      if (projSel) projSel.replaceChildren(h("option", { value: "", text: `No saved ${srcType} projects found` }));
      if (charSel) charSel.replaceChildren(h("option", { value: "", text: "—" }));
      if (metaEl) metaEl.textContent = `Create or save a ${srcType} project first, then click Refresh Sources.`;
      return;
    }

    if (!projects.some((p) => p.id === state.personaSourceProjectId)) {
      state.personaSourceProjectId = projects[0].id;
    }
    if (projSel) {
      projSel.replaceChildren(
        ...projects.map((p) => h("option", { value: p.id, selected: p.id === state.personaSourceProjectId, text: p.label })),
      );
      projSel.value = state.personaSourceProjectId;
    }

    const activeProj = projects.find((p) => p.id === state.personaSourceProjectId) || projects[0];
    const chars = activeProj?.characters || [];
    if (!chars.some((c) => c.id === state.personaSourceCharId)) {
      state.personaSourceCharId = chars[0]?.id || "";
    }
    if (charSel) {
      charSel.replaceChildren(
        ...chars.map((c) =>
          h("option", {
            value: c.id,
            selected: c.id === state.personaSourceCharId,
            text: `${c.name} (${c.role})`,
          }),
        ),
      );
      charSel.value = state.personaSourceCharId;
    }
    const activeChar = chars.find((c) => c.id === state.personaSourceCharId) || chars[0];
    if (metaEl) {
      metaEl.textContent = activeChar?.summary || "Ready to generate persona grounded in this source.";
    }
  }

  function renderPersonasUI() {
    const sel = $("vh-live-persona-select");
    const list = state.personas || [];
    if (sel) {
      sel.replaceChildren(
        h("option", { value: "", selected: !state.selectedPersonaId, text: "Custom (unsaved edits)" }),
        ...list.map((p) => {
          const langTag = p.language ? `[${String(p.language).toUpperCase()}] ` : "";
          const badge = p.builtin ? "" : " ★";
          return h("option", {
            value: p.persona_id,
            selected: p.persona_id === state.selectedPersonaId,
            text: `${langTag}${p.name}${badge}`,
          });
        }),
      );
      sel.value = list.some((p) => p.persona_id === state.selectedPersonaId) ? state.selectedPersonaId : "";
    }

    const manageList = $("vh-persona-manage-list");
    if (manageList) {
      if (!list.length) {
        manageList.replaceChildren(h("p", { class: "small muted", text: "No saved persona presets yet." }));
      } else {
        manageList.replaceChildren(
          ...list.map((p) => {
            const isSel = p.persona_id === state.selectedPersonaId;
            return h("div", { class: `vh-persona-row${isSel ? " is-selected" : ""}` }, [
              h("div", { class: "stack", style: "gap:2px;min-width:0;flex:1" }, [
                h("div", { class: "row tight wrap" }, [
                  h("strong", { class: "small", text: p.name }),
                  p.language ? h("span", { class: "pill quiet-pill mono", text: p.language.toUpperCase() }) : null,
                  h("span", { class: "pill quiet-pill", text: p.builtin ? "Built-in" : "Custom" }),
                  p.source_ref?.source_type
                    ? h("span", {
                        class: "pill info mono",
                        text: `${p.source_ref.source_type}: ${p.source_ref.character_name || p.source_ref.project_label}`,
                      })
                    : null,
                  (p.beats?.length)
                    ? h("span", { class: "small muted mono", text: `${p.beats.length} beats` })
                    : null,
                ]),
                p.role_title ? h("span", { class: "small muted", text: p.role_title }) : null,
              ]),
              h("div", { class: "row tight" }, [
                h("button", {
                  type: "button",
                  class: "btn compact",
                  text: isSel ? "Loaded" : "Load",
                  disabled: isSel,
                  onClick: () => {
                    applyPersonaToEditor(p);
                    toast?.(`Loaded persona "${p.name}".`);
                  },
                }),
                h("button", {
                  type: "button",
                  class: "btn compact quiet",
                  text: "Rename",
                  onClick: safely(async () => {
                    const nextName = prompt("Rename persona preset:", p.name);
                    if (!nextName || !nextName.trim() || nextName.trim() === p.name) return;
                    const res = await req("PATCH", `/virtual-hosts/personas/${encodeURIComponent(p.persona_id)}`, {
                      name: nextName.trim(),
                    });
                    state.personas = res.personas || [];
                    renderPersonasUI();
                    toast?.(res.status || `Renamed to "${nextName.trim()}".`);
                  }),
                }),
                h("button", {
                  type: "button",
                  class: "btn compact danger-outline",
                  text: "Delete",
                  onClick: safely(async () => {
                    if (!confirm(`Delete persona preset "${p.name}"?`)) return;
                    const res = await req("DELETE", `/virtual-hosts/personas/${encodeURIComponent(p.persona_id)}`);
                    state.personas = res.personas || [];
                    if (state.selectedPersonaId === p.persona_id) {
                      state.selectedPersonaId = state.personas[0]?.persona_id || "";
                      if (state.personas[0]) applyPersonaToEditor(state.personas[0]);
                    }
                    renderPersonasUI();
                    toast?.(res.status || "Deleted persona preset.");
                  }),
                }),
              ]),
            ]);
          }),
        );
      }
    }
  }

  function syncBeatsOverWs() {
    if (!state.active || !state.activeSupportsBeats || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    state.ws.send(JSON.stringify({
      type: "update_beats",
      beats: currentPersonaPayload().beats,
    }));
  }

  function triggerBeatNow(beat, idx = null) {
    if (!state.active || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
      toast?.("Go Live first before triggering a runtime beat.", true);
      return;
    }
    if (!state.activeSupportsBeats) {
      toast?.("This backend does not support runtime beat injection. Switch to AmphionLive or Fish Realtime1-Mini.", true);
      return;
    }
    const cue = String(beat?.cue || "").trim();
    const text = String(beat?.text || "").trim();
    if (!cue && !text) return;
    state.ws.send(JSON.stringify({
      type: "trigger_beat",
      index: idx,
      cue,
      text: text || cue,
      immediate: true,
    }));
    toast?.(`Injected runtime beat${idx !== null ? ` #${idx + 1}` : ""} live!`);
  }

  function renderBeatsUI() {
    const supported = state.active ? state.activeSupportsBeats : currentSupportsBeats();
    const badge = $("vh-live-beats-badge");
    const unsupportedBox = $("vh-live-beats-unsupported");
    const editorWrap = $("vh-live-beats-editor");
    const listEl = $("vh-live-beats-list");
    const countEl = $("vh-live-beats-count");
    const clearBtn = $("btn-vh-live-beats-clear");

    if (badge) {
      badge.textContent = supported ? "Live Inject · Zero Reconnect" : "Unavailable on Haru";
      badge.className = `pill mono ${supported ? "good" : "quiet-pill"}`;
    }
    if (unsupportedBox) unsupportedBox.hidden = supported;
    if (editorWrap) editorWrap.hidden = !supported;
    if ($("btn-vh-switch-amphion")) $("btn-vh-switch-amphion").disabled = state.active || state.preparing;

    if (!supported || !listEl) return;

    const beats = state.beats || [];
    const filled = beats.filter((b) => String(b.text || b.cue || "").trim()).length;
    if (countEl) countEl.textContent = `${filled} ${filled === 1 ? "beat" : "beats"}`;
    if (clearBtn) clearBtn.hidden = beats.length === 0;
    if ($("btn-vh-live-quick-beat")) $("btn-vh-live-quick-beat").disabled = !state.active;

    if (!beats.length) {
      listEl.replaceChildren(
        h("p", {
          class: "small muted",
          style: "margin:4px 0",
          text: "Add optional director beats to trigger on demand (▶) or auto-fire at an exact @Xs timestamp during your live conversation.",
        }),
      );
      return;
    }

    listEl.replaceChildren(
      ...beats.map((beat, idx) => {
        const atInput = h("input", {
          type: "number",
          class: "field tight mono vh-beat-at-input",
          min: "0",
          max: "3600",
          step: "1",
          placeholder: "manual",
          value: beat.at_s !== undefined && beat.at_s !== null && beat.at_s !== "" ? String(beat.at_s) : "",
          title: "Optional auto-trigger second (leave blank for manual ▶ trigger only)",
          onInput: (e) => {
            const raw = e.target.value.trim();
            if (!raw) delete state.beats[idx].at_s;
            else {
              const v = parseBeatAtS(raw);
              if (v !== undefined) state.beats[idx].at_s = v;
            }
            syncBeatsOverWs();
          },
        });
        const cueInput = h("input", {
          type: "text",
          class: "field tight",
          value: beat.cue || "",
          placeholder: "Short cue (e.g. Surprise reveal, Playful challenge…)",
          onInput: (e) => {
            state.beats[idx].cue = e.target.value;
            syncBeatsOverWs();
          },
        });
        const textInput = h("textarea", {
          class: "field tight",
          rows: 2,
          value: beat.text || "",
          placeholder: "Direction for what the virtual host should naturally weave into the conversation…",
          onInput: (e) => {
            state.beats[idx].text = e.target.value;
            syncBeatsOverWs();
          },
        });
        return h("div", { class: "vh-beat-card" }, [
          h("div", { class: "row between tight wrap" }, [
            h("div", { class: "row tight" }, [
              h("span", { class: "pill quiet-pill mono", text: `#${idx + 1}` }),
              h("label", { class: "row tight mono small muted" }, [
                h("span", { text: "@" }),
                atInput,
                h("span", { text: "s" }),
              ]),
            ]),
            h("div", { class: "row tight" }, [
              h("button", {
                type: "button",
                class: "btn primary compact",
                text: "▶ Trigger",
                disabled: !state.active || !String(beat.text || beat.cue || "").trim(),
                title: state.active ? "Inject this beat right now without reconnecting" : "Go Live to trigger mid-call",
                onClick: () => triggerBeatNow(state.beats[idx], idx),
              }),
              h("button", {
                type: "button",
                class: "btn compact quiet",
                text: "↑",
                disabled: idx === 0,
                onClick: () => {
                  const [m] = state.beats.splice(idx, 1);
                  state.beats.splice(idx - 1, 0, m);
                  renderBeatsUI();
                  syncBeatsOverWs();
                },
              }),
              h("button", {
                type: "button",
                class: "btn compact quiet",
                text: "↓",
                disabled: idx === beats.length - 1,
                onClick: () => {
                  const [m] = state.beats.splice(idx, 1);
                  state.beats.splice(idx + 1, 0, m);
                  renderBeatsUI();
                  syncBeatsOverWs();
                },
              }),
              h("button", {
                type: "button",
                class: "btn compact danger-outline",
                text: "×",
                onClick: () => {
                  state.beats.splice(idx, 1);
                  renderBeatsUI();
                  syncBeatsOverWs();
                },
              }),
            ]),
          ]),
          cueInput,
          textInput,
        ]);
      }),
    );
  }

  // ---- Audio Playback (Low-Latency 24 kHz PCM16 WebAudio) ----

  function ensurePlaybackAudio() {
    if (!state.playCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.playCtx = new AudioCtx({ sampleRate: TARGET_SR });
      state.playGain = state.playCtx.createGain();
      state.playGain.gain.value = state.playMuted ? 0 : state.playVolume;
      state.playGain.connect(state.playCtx.destination);
      state.nextPlayTime = 0;
      state.playStartTime = 0;
    }
    if (state.playCtx.state === "suspended") {
      state.playCtx.resume().catch(() => {});
    }
  }

  function flushPlaybackAudio() {
    for (const src of state.activeSources) {
      try { src.stop(); } catch { /* ignore */ }
    }
    state.activeSources.clear();
    if (state.playCtx) {
      state.nextPlayTime = state.playCtx.currentTime;
    }
    getStagePreview?.()?.clearLiveBuffer?.();
  }

  function scheduleHostAudioFrame(b64Pcm) {
    if (!b64Pcm) return;
    ensurePlaybackAudio();
    const samples = b64Pcm16ToFloat32(b64Pcm);
    if (!samples.length) return;
    const ctx = state.playCtx;
    const buf = ctx.createBuffer(1, samples.length, TARGET_SR);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(state.playGain);

    const now = ctx.currentTime;
    if (!state.playStartTime) {
      state.playStartTime = now + 0.04;
    }
    // Keep jitter buffer tight (~40–180 ms) for crisp conversational latency.
    if (state.nextPlayTime < now + 0.015) {
      state.nextPlayTime = now + 0.04;
    } else if (state.nextPlayTime > now + 0.65) {
      state.nextPlayTime = now + 0.12;
    }
    const when = state.nextPlayTime;
    state.nextPlayTime = when + buf.duration;
    state.activeSources.add(src);
    src.onended = () => state.activeSources.delete(src);
    src.start(when);
  }

  function teardownPlaybackAudio() {
    flushPlaybackAudio();
    if (state.playCtx) {
      state.playCtx.close().catch(() => {});
      state.playCtx = null;
      state.playGain = null;
    }
    state.nextPlayTime = 0;
    state.playStartTime = 0;
  }

  // ---- Microphone Capture (24 kHz PCM16 LE over WS binary) ----

  function handleMicSamples(floatChunk, srcRate) {
    if (!state.active || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    let sumSq = 0;
    for (let i = 0; i < floatChunk.length; i++) sumSq += floatChunk[i] * floatChunk[i];
    const level = Math.sqrt(sumSq / Math.max(1, floatChunk.length));

    const sending = !state.micMuted && (state.vadMode === "auto" || state.pttHeld);
    const displayRms = sending ? level : 0;
    if ($("vh-live-mic-meter")) {
      $("vh-live-mic-meter").style.width = `${Math.min(100, Math.round(displayRms * 550))}%`;
    }
    getStagePreview?.()?.setLivePartnerLevel?.(displayRms);
    if (!sending) return;

    const pcm16 = resampleFloatToPcm16(floatChunk, srcRate, TARGET_SR);
    if (!pcm16.length) return;
    state.micPending.push(pcm16);
    state.micPendingSamples += pcm16.length;

    // Send every ~1600 samples (~66.7 ms) for snappy full-duplex feel.
    if (state.micPendingSamples >= 1600) flushMicSamples();
  }

  function flushMicSamples() {
    if (!state.micPendingSamples) return;
    const merged = new Int16Array(state.micPendingSamples);
    let off = 0;
    for (const seg of state.micPending) {
      merged.set(seg, off);
      off += seg.length;
    }
    state.micPending = [];
    state.micPendingSamples = 0;
    try {
      state.ws.send(merged.buffer);
    } catch { /* ignore */ }
  }

  async function startMicrophone(ws) {
    teardownMicrophone();
    if (!navigator.mediaDevices?.getUserMedia) {
      toast?.("Browser microphone unavailable — you can still chat by typing below.", true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      if (state.ws !== ws) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.micStream = stream;
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      state.micCtx = ctx;
      const source = ctx.createMediaStreamSource(stream);
      let node = null;

      if (ctx.audioWorklet && typeof Blob === "function") {
        try {
          const blob = new Blob([MIC_WORKLET_CODE], { type: "application/javascript" });
          const url = URL.createObjectURL(blob);
          state.micWorkletUrl = url;
          await ctx.audioWorklet.addModule(url);
          if (state.ws !== ws) return;
          node = new AudioWorkletNode(ctx, "vh-mic-capture");
          node.port.onmessage = (ev) => {
            if (state.ws === ws && ev.data && ev.data.length) handleMicSamples(ev.data, ctx.sampleRate);
          };
          source.connect(node);
        } catch {
          node = null;
        }
      }
      if (state.ws !== ws) return;
      if (!node && typeof ctx.createScriptProcessor === "function") {
        node = ctx.createScriptProcessor(2048, 1, 1);
        node.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0);
          if (state.ws === ws && ch && ch.length) handleMicSamples(ch, ctx.sampleRate);
        };
        const zeroGain = ctx.createGain();
        zeroGain.gain.value = 0;
        source.connect(node);
        node.connect(zeroGain);
        zeroGain.connect(ctx.destination);
      }
      if (!node) throw new Error("Mic processor unavailable");
      state.micSource = source;
      state.micNode = node;
    } catch (err) {
      if (state.ws !== ws) return;
      teardownMicrophone();
      toast?.(`Mic unavailable (${err?.message || "permission denied"}) — using text chat mode.`, true);
    }
  }

  function teardownMicrophone() {
    state.pttHeld = false;
    state.micPending = [];
    state.micPendingSamples = 0;
    try { state.micNode?.disconnect?.(); } catch { /* ignore */ }
    try { state.micSource?.disconnect?.(); } catch { /* ignore */ }
    if (state.micStream) {
      for (const t of state.micStream.getTracks()) {
        try { t.stop(); } catch { /* ignore */ }
      }
    }
    if (state.micCtx) state.micCtx.close().catch(() => {});
    if (state.micWorkletUrl) {
      URL.revokeObjectURL(state.micWorkletUrl);
      state.micWorkletUrl = "";
    }
    state.micStream = null;
    state.micCtx = null;
    state.micSource = null;
    state.micNode = null;
    if ($("vh-live-mic-meter")) $("vh-live-mic-meter").style.width = "0%";
  }

  // ---- Camera / Vision Capture (1 FPS JPEG over WS for Vision-Capable Backends) ----

  function syncCameraUI() {
    const btn = $("btn-vh-live-camera");
    const statusEl = $("vh-live-camera-status");
    const box = $("vh-live-camera-box");
    const hint = $("vh-live-camera-hint");
    const canSee = currentSupportsVision();
    const camActive = state.cameraStatus === "active" && Boolean(state.cameraStream);
    const liveSeeing = Boolean(state.active && canSee && state.seeEnabled && camActive);

    if (btn) {
      btn.disabled = !canSee || state.cameraStatus === "requesting";
      btn.setAttribute("aria-pressed", String(Boolean(canSee && state.seeEnabled)));
      if (!canSee) {
        btn.textContent = "See: N/A";
        btn.title = "Camera vision requires Gemini Live 1 or Gemini Live Duplex 1";
      } else if (state.cameraStatus === "requesting") {
        btn.textContent = "Camera…";
        btn.title = "Requesting camera access";
      } else if (state.seeEnabled) {
        btn.textContent = camActive ? "See: On" : "See: Retry";
        btn.title = "Click to turn off live camera sharing";
      } else {
        btn.textContent = "See: Off";
        btn.title = "Click to let the virtual host see your camera (1 FPS)";
      }
    }

    if (statusEl) {
      if (!canSee) {
        statusEl.textContent = "Vision: N/A";
        statusEl.className = "pill quiet-pill mono";
      } else if (liveSeeing) {
        statusEl.textContent = "Seeing · 1 FPS";
        statusEl.className = "pill good mono";
      } else if (state.cameraStatus === "requesting") {
        statusEl.textContent = "Camera Starting…";
        statusEl.className = "pill info mono";
      } else if (state.cameraStatus === "active") {
        statusEl.textContent = "Camera Ready";
        statusEl.className = "pill good mono";
      } else if (state.cameraStatus === "denied") {
        statusEl.textContent = "Camera Denied";
        statusEl.className = "pill warn mono";
      } else if (state.cameraStatus === "unavailable") {
        statusEl.textContent = "No Camera";
        statusEl.className = "pill warn mono";
      } else if (state.cameraStatus === "ended") {
        statusEl.textContent = "Camera Lost";
        statusEl.className = "pill warn mono";
      } else {
        statusEl.textContent = "Camera Off";
        statusEl.className = "pill quiet-pill mono";
      }
    }

    if (box) {
      box.hidden = !(canSee && state.seeEnabled && camActive);
    }
    if (hint) {
      hint.textContent = liveSeeing
        ? "Sharing 1 FPS JPEG frames with host"
        : (camActive ? "Camera ready · will share at 1 FPS when you Go Live" : "Camera off");
    }
  }

  function stopVideoCaptureLoop() {
    if (state.cameraTimer) {
      clearInterval(state.cameraTimer);
      state.cameraTimer = null;
    }
  }

  function captureAndSendVideoFrame() {
    if (
      !state.active
      || !state.ws
      || state.ws.readyState !== WebSocket.OPEN
      || !currentSupportsVision()
      || !state.seeEnabled
      || state.cameraStatus !== "active"
    ) {
      return;
    }
    const video = $("vh-live-camera-preview");
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const maxDim = 768;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(64, Math.round(video.videoWidth * scale));
    const hPx = Math.max(64, Math.round(video.videoHeight * scale));
    if (!state.cameraCanvas && typeof document?.createElement === "function") {
      state.cameraCanvas = document.createElement("canvas");
    }
    const canvas = state.cameraCanvas;
    if (!canvas) return;
    canvas.width = w;
    canvas.height = hPx;
    const ctx = canvas.getContext?.("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, w, hPx);
    const dataUrl = canvas.toDataURL?.("image/jpeg", 0.72) || "";
    const comma = dataUrl.indexOf(",");
    if (comma < 0) return;
    const b64 = dataUrl.slice(comma + 1);
    if (!b64) return;
    try {
      state.ws.send(JSON.stringify({ type: "video_frame", mime_type: "image/jpeg", data: b64 }));
    } catch { /* ignore */ }
  }

  function startVideoCaptureLoop() {
    stopVideoCaptureLoop();
    if (!state.active || !currentSupportsVision() || !state.seeEnabled || state.cameraStatus !== "active") {
      return;
    }
    captureAndSendVideoFrame();
    state.cameraTimer = setInterval(captureAndSendVideoFrame, 1000);
  }

  function teardownCamera({ resetStatus = true } = {}) {
    stopVideoCaptureLoop();
    const video = $("vh-live-camera-preview");
    if (video && "srcObject" in video) {
      try { video.srcObject = null; } catch { /* ignore */ }
    }
    if (state.cameraStream) {
      for (const t of state.cameraStream.getTracks?.() || []) {
        try { t.onended = null; t.stop(); } catch { /* ignore */ }
      }
      state.cameraStream = null;
    }
    if (resetStatus) {
      state.cameraStatus = "off";
      state.cameraError = "";
    }
    if (state.active && state.ws && state.ws.readyState === WebSocket.OPEN) {
      try { state.ws.send(JSON.stringify({ type: "vision_state", enabled: false })); } catch { /* ignore */ }
    }
    syncCameraUI();
  }

  async function startCamera() {
    if (!currentSupportsVision()) {
      teardownCamera();
      return false;
    }
    if (state.cameraStream && state.cameraStatus === "active") {
      if (state.active && state.ws?.readyState === WebSocket.OPEN) {
        try { state.ws.send(JSON.stringify({ type: "vision_state", enabled: true })); } catch { /* ignore */ }
        startVideoCaptureLoop();
      }
      syncCameraUI();
      return true;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      state.cameraStatus = "unavailable";
      state.cameraError = "Browser camera API unavailable";
      syncCameraUI();
      toast?.("Camera unavailable in this browser — continuing with voice only.", true);
      return false;
    }
    state.cameraStatus = "requesting";
    state.cameraError = "";
    syncCameraUI();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 768 }, height: { ideal: 768 }, facingMode: "user" },
        audio: false,
      });
      if (!state.seeEnabled || !currentSupportsVision()) {
        for (const t of stream.getTracks?.() || []) {
          try { t.stop(); } catch { /* ignore */ }
        }
        state.cameraStatus = "off";
        syncCameraUI();
        return false;
      }
      state.cameraStream = stream;
      state.cameraStatus = "active";
      const video = $("vh-live-camera-preview");
      if (video) {
        video.srcObject = stream;
        video.play?.().catch?.(() => {});
      }
      const tracks = stream.getVideoTracks?.() || stream.getTracks?.() || [];
      for (const track of tracks) {
        track.onended = () => {
          if (state.cameraStream !== stream) return;
          teardownCamera({ resetStatus: false });
          state.cameraStatus = "ended";
          syncCameraUI();
          toast?.("Camera disconnected — continuing with voice only.", true);
        };
      }
      if (state.active && state.ws?.readyState === WebSocket.OPEN) {
        try { state.ws.send(JSON.stringify({ type: "vision_state", enabled: true })); } catch { /* ignore */ }
        startVideoCaptureLoop();
      }
      syncCameraUI();
      return true;
    } catch (err) {
      const name = String(err?.name || "");
      const denied = name === "NotAllowedError" || name === "PermissionDeniedError";
      state.cameraStatus = denied ? "denied" : "unavailable";
      state.cameraError = err?.message || name || "camera error";
      state.cameraStream = null;
      syncCameraUI();
      toast?.(
        denied
          ? "Camera permission denied — continuing with voice only."
          : `Camera unavailable (${state.cameraError}) — continuing with voice only.`,
        true,
      );
      return false;
    }
  }

  // ---- Transcript Helpers ----

  function syncTurnCount() {
    if ($("vh-live-turn-count")) {
      const n = state.turnCount || 0;
      $("vh-live-turn-count").textContent = `${n} ${n === 1 ? "turn" : "turns"}`;
    }
  }

  function appendMarker(text) {
    const feed = $("vh-live-transcript");
    if (!feed) return;
    state.lastBubbleKind = "marker";
    state.lastHostBubbleEl = null;
    feed.append(h("div", { class: "vh-live-marker mono", text }));
    feed.scrollTop = feed.scrollHeight;
  }

  function appendUserBubble(text) {
    const feed = $("vh-live-transcript");
    if (!feed || !text) return;
    state.lastBubbleKind = "user";
    state.lastHostBubbleEl = null;
    state.turnCount += 1;
    syncTurnCount();
    feed.append(
      h("div", { class: "vh-bubble is-user" }, [
        h("span", { class: "vh-bubble-who", text: state.userName || "You" }),
        h("p", { text }),
      ]),
    );
    feed.scrollTop = feed.scrollHeight;
  }

  function appendHostDelta(delta) {
    const feed = $("vh-live-transcript");
    if (!feed || !delta) return;
    const hostName = getSelectedHost?.()?.name || "Virtual Host";
    if (state.lastBubbleKind === "host" && state.lastHostBubbleEl) {
      const p = state.lastHostBubbleEl.querySelector("p");
      if (p) {
        p.textContent += delta;
        feed.scrollTop = feed.scrollHeight;
        return;
      }
    }
    const bubble = h("div", { class: "vh-bubble is-host" }, [
      h("span", { class: "vh-bubble-who", text: hostName }),
      h("p", { text: delta }),
    ]);
    state.lastBubbleKind = "host";
    state.lastHostBubbleEl = bubble;
    state.turnCount += 1;
    syncTurnCount();
    feed.append(bubble);
    feed.scrollTop = feed.scrollHeight;
  }

  // ---- Session Lifecycle ----

  function syncControlsEnabled() {
    const busy = state.active || state.preparing;
    if ($("btn-vh-live-start")) {
      $("btn-vh-live-start").hidden = state.active;
      $("btn-vh-live-start").disabled = state.preparing;
      $("btn-vh-live-start").textContent = state.preparing ? "Preparing Backend…" : "Go Live & Talk";
    }
    if ($("btn-vh-live-stop")) $("btn-vh-live-stop").hidden = !state.active;
    if ($("btn-vh-live-pivot")) $("btn-vh-live-pivot").disabled = !state.active;
    const textAllowed = state.active && currentSupportsTextChat();
    if ($("btn-vh-live-send")) $("btn-vh-live-send").disabled = !textAllowed;
    if ($("vh-live-chat-input")) {
      $("vh-live-chat-input").disabled = !textAllowed;
      if (!currentSupportsTextChat()) {
        $("vh-live-chat-input").placeholder = "Gemini Live Duplex 1 is voice + vision only (no mid-call text chat)";
      }
    }
    if ($("btn-vh-live-mic-mute")) {
      $("btn-vh-live-mic-mute").disabled = !state.active;
      $("btn-vh-live-mic-mute").setAttribute("aria-pressed", String(state.micMuted));
      $("btn-vh-live-mic-mute").textContent = state.micMuted ? "Mic Muted" : "Mic Live";
    }
    if ($("btn-vh-live-ptt")) {
      $("btn-vh-live-ptt").hidden = state.vadMode !== "ptt";
      $("btn-vh-live-ptt").disabled = !state.active;
      $("btn-vh-live-ptt").classList.toggle("is-holding", state.pttHeld);
      $("btn-vh-live-ptt").textContent = state.pttHeld ? "Listening… (Release to Send)" : "Hold to Talk (Space)";
    }
    document.querySelectorAll?.("#vh-live-vad-seg button[data-vad]")?.forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.vad === state.vadMode));
      b.disabled = state.active;
    });
    for (const id of ["vh-live-backend", "vh-live-model", "vh-live-voice", "vh-live-ctx", "vh-live-endpoint", "vh-live-port"]) {
      if ($(id)) $(id).disabled = busy;
    }
    if ($("vh-mode-live-dot")) $("vh-mode-live-dot").hidden = !state.active;
    if ($("vh-rail-live-badge")) {
      $("vh-rail-live-badge").textContent = state.active ? "ON AIR" : "READY";
      $("vh-rail-live-badge").classList?.toggle("is-live", state.active);
    }
    if ($("vh-live-clock")) {
      $("vh-live-clock").classList?.toggle("is-live", state.active);
    }
    syncCameraUI();
    renderBeatsUI();
  }

  function stopCall(silent = false) {
    if (state.ws) {
      const sock = state.ws;
      state.ws = null;
      try {
        if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ type: "stop" }));
        sock.close();
      } catch { /* ignore */ }
    }
    stopVideoCaptureLoop();
    teardownMicrophone();
    teardownPlaybackAudio();
    getStagePreview?.()?.stopLive?.();
    const wasActive = state.active;
    state.active = false;
    state.sessionId = "";
    state.activeSupportsBeats = false;
    if ($("vh-live-host-meter")) $("vh-live-host-meter").style.width = "0%";
    if ($("vh-live-mic-meter")) $("vh-live-mic-meter").style.width = "0%";
    if ($("vh-live-clock")) $("vh-live-clock").textContent = fmtClock(0);
    syncControlsEnabled();
    onCallStateChange(false);
    if (wasActive && !silent) toast?.("Ended live virtual host session.");
  }

  function openLiveWebSocket() {
    const host = getSelectedHost?.();
    if (!host) {
      toast?.("Select a Virtual Host first.", true);
      return;
    }
    ensurePlaybackAudio();

    const feed = $("vh-live-transcript");
    if (feed) feed.replaceChildren();
    state.lastBubbleKind = "";
    state.lastHostBubbleEl = null;
    state.turnCount = 0;
    syncTurnCount();
    state.callElapsedS = 0;

    appendMarker(`Connecting to ${currentBackendMeta()?.short || state.backend} for ${host.name}…`);

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}${apiBase}/virtual-hosts/live/ws`);
    ws.binaryType = "arraybuffer";
    state.ws = ws;
    state.active = true;
    state.activeSupportsBeats = currentSupportsBeats();
    syncControlsEnabled();
    onCallStateChange(true);

    const pv = getStagePreview?.();
    pv?.startLive?.(() => {
      if (!state.playCtx || !state.playStartTime) return state.callElapsedS;
      return Math.max(0, state.playCtx.currentTime - state.playStartTime);
    });

    ws.onopen = () => {
      if (state.ws !== ws) return;
      const visionRequested = Boolean(state.seeEnabled && currentSupportsVision());
      ws.send(JSON.stringify({
        type: "start",
        avatar_id: host.id,
        host_name: host.name,
        host_gender: host.gender || "",
        host_look: host.look || "",
        voice_key: state.voiceKey || "",
        user_name: state.userName || "You",
        greet_on_start: Boolean(state.greetOnStart),
        vad_mode: state.vadMode,
        see_enabled: visionRequested,
        serving: currentServingPayload(),
        persona: currentPersonaPayload(),
      }));
      startMicrophone(ws);
      if (visionRequested) {
        startCamera();
      }
    };

    ws.onmessage = (ev) => {
      if (state.ws !== ws) return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (msg.type === "status") {
        if ($("vh-load-status")) $("vh-load-status").textContent = msg.status || "Connecting…";
      } else if (msg.type === "ready") {
        state.sessionId = msg.session_id || "";
        state.activeSupportsBeats = Boolean(msg.supports_runtime_beats);
        syncControlsEnabled();
        if (msg.supports_vision && state.seeEnabled && state.cameraStatus === "active") {
          startVideoCaptureLoop();
        }
        const beatTag = state.activeSupportsBeats ? " · Runtime Beats ON" : "";
        const seeTag = msg.vision_active ? " · Camera Vision ON" : "";
        appendMarker(`● Live with ${msg.host_name} via ${msg.backend_label}${beatTag}${seeTag}`);
        if ($("vh-stage-tag")) $("vh-stage-tag").textContent = `ON AIR · ${String(msg.backend_label || "").toUpperCase()}`;
        if ($("vh-load-status")) $("vh-load-status").textContent = `On Air · Talk to ${msg.host_name}`;
      } else if (msg.type === "frame") {
        state.callElapsedS = Number(msg.elapsed_s || 0);
        if ($("vh-live-clock")) $("vh-live-clock").textContent = fmtClock(state.callElapsedS);
        if (msg.audio) scheduleHostAudioFrame(msg.audio);
        if ($("vh-live-host-meter")) {
          $("vh-live-host-meter").style.width = `${Math.min(100, Math.round((msg.rms || 0) * 650))}%`;
        }
        getStagePreview?.()?.pushLiveFrame?.(msg);
        if (msg.text) appendHostDelta(msg.text);
      } else if (msg.type === "barge_in") {
        flushPlaybackAudio();
        appendMarker(`✋ Interrupted at ${fmtClock(msg.elapsed_s)}`);
      } else if (msg.type === "user_transcript") {
        appendUserBubble(msg.text);
      } else if (msg.type === "beat_triggered") {
        getStagePreview?.()?.triggerReaction?.("smile", 1.5, -4);
        const num = typeof msg.index === "number" ? `#${msg.index + 1}` : "";
        const kind = msg.auto ? "⏱ Auto beat" : "▶ Beat";
        const snippet = String(msg.cue || msg.text || "").slice(0, 80);
        appendMarker(`${kind} ${num} at ${fmtClock(msg.elapsed_s)}: ${snippet}`);
      } else if (msg.type === "pivoting") {
        getStagePreview?.()?.triggerReaction?.("surprised", 1.1, 3);
        appendMarker(`⚡ Applying live persona pivot (${msg.persona_name || "updated"})…`);
      } else if (msg.type === "pivoted") {
        appendMarker(`✓ Live persona active${msg.inline_inject ? " (inline)" : ""} at ${fmtClock(msg.elapsed_s)}`);
      } else if (msg.type === "rollover") {
        appendMarker(`↻ Refreshed conversation memory at ${fmtClock(msg.elapsed_s)}`);
      } else if (msg.type === "notice") {
        toast?.(msg.message || "", true);
      } else if (msg.type === "error") {
        appendMarker(`⚠ ${msg.error || "Live session error"}`);
        toast?.(String(msg.error || "Live session error").split("\n")[0], true);
        stopCall(true);
      } else if (msg.type === "ended") {
        appendMarker(`■ Call ended (${msg.duration_s || 0}s)`);
        stopCall(true);
      }
    };

    ws.onerror = () => {
      if (state.ws !== ws) return;
      toast?.("Virtual Host live WebSocket error.", true);
      stopCall(true);
    };

    ws.onclose = () => {
      if (state.ws === ws) {
        state.ws = null;
        stopCall(true);
      }
    };
  }

  async function startCall() {
    if (state.active || state.preparing) return;
    const host = getSelectedHost?.();
    if (!host) {
      toast?.("Select a Virtual Host first.", true);
      return;
    }
    const meta = currentBackendMeta();
    if (meta?.requires_voice_preset && !state.voiceKey) {
      toast?.(`${meta.short} requires a Voice Preset. Pick one or upload a clip first.`, true);
      return;
    }
    if (!isGpu?.() && !state.endpointUrl.trim() && !currentIsCloud()) {
      toast?.("Live Talk requires Studio GPU, Gemini Live (Cloud), or a remote server URL under Serving Settings.", true);
      return;
    }
    state.preparing = true;
    syncControlsEnabled();
    try {
      const prep = await req("POST", "/virtual-hosts/live/prepare", {
        serving: currentServingPayload(),
        voice_key: state.voiceKey || "",
      });
      if (prep.vram) {
        state.vram = prep.vram;
        renderVramStatus();
      }
      if (!prep.ready && prep.run?.id) {
        if ($("vh-load-status")) $("vh-load-status").textContent = prep.run.status || "Starting realtime server…";
        const done = await waitForVhRun(prep.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Preparing realtime backend…";
          if ($("vh-load-status")) $("vh-load-status").textContent = st;
          if ($("btn-vh-live-start")) $("btn-vh-live-start").textContent = st.slice(0, 34);
        });
        if (done?.result?.vram) {
          state.vram = done.result.vram;
          renderVramStatus();
        }
      }
      state.preparing = false;
      openLiveWebSocket();
    } catch (err) {
      state.preparing = false;
      syncControlsEnabled();
      throw err;
    }
  }

  function sendChatMessage() {
    const input = $("vh-live-chat-input");
    const text = (input?.value || "").trim();
    if (!text) return;
    if (!state.active || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
      toast?.("Go Live first before sending messages.", true);
      return;
    }
    state.ws.send(JSON.stringify({ type: "user_text", text }));
    input.value = "";
  }

  function setPttHeld(held) {
    if (!state.active || state.vadMode !== "ptt") return;
    if (state.pttHeld === held || (held && state.micMuted)) return;
    state.pttHeld = held;
    syncControlsEnabled();
    if (!held && state.ws && state.ws.readyState === WebSocket.OPEN) {
      flushMicSamples();
      state.ws.send(JSON.stringify({ type: "user_turn_end" }));
    }
  }

  function bindOnce() {
    if (state.initialized) return;
    state.initialized = true;

    // Workspace mode switcher (Cast & Rig | Talk Live)
    $("vh-mode-seg")?.querySelectorAll?.("button[data-vh-view]")?.forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.vhView));
    });
    $("btn-vh-open-live")?.addEventListener("click", () => setViewMode("live"));
    $("btn-vh-back-library")?.addEventListener("click", () => setViewMode("library"));

    // Director Console 3-tab switcher (Live Cues | Persona | Voice & Engine)
    $("vh-live-console-tabs")?.querySelectorAll?.("button[data-console-tab]")?.forEach((btn) => {
      btn.addEventListener("click", () => setConsoleTab(btn.dataset.consoleTab));
    });
    setConsoleTab(state.consoleTab);

    // Clear live transcript
    $("btn-vh-live-clear-transcript")?.addEventListener("click", () => {
      const feed = $("vh-live-transcript");
      if (feed) feed.replaceChildren();
      state.lastBubbleKind = "";
      state.lastHostBubbleEl = null;
      state.turnCount = 0;
      syncTurnCount();
      appendMarker("Transcript cleared");
    });

    // Quick host switcher inside Talk Live
    $("vh-live-host-select")?.addEventListener("change", safely(async (e) => {
      await selectHostById?.(e.target.value);
      syncHostSwitcher();
    }));

    // Backend & serving settings
    $("vh-live-backend")?.addEventListener("change", safely(async (e) => {
      state.backend = e.target.value;
      const models = state.modelsByBackend[state.backend] || [];
      state.modelPath = models[0]?.id || "";
      state.port = "";
      state.maxModelLen = "";
      savePrefs({ backend: state.backend, modelPath: state.modelPath, port: "", maxModelLen: "" });
      renderBackendControls();
      renderVoiceControls();
      await loadConfig({ refreshVramOnly: true });
    }));

    $("vh-live-model")?.addEventListener("change", safely(async (e) => {
      state.modelPath = e.target.value;
      savePrefs({ modelPath: state.modelPath });
      await loadConfig({ refreshVramOnly: true });
    }));

    $("vh-live-ctx")?.addEventListener("change", safely(async (e) => {
      state.maxModelLen = e.target.value;
      savePrefs({ maxModelLen: state.maxModelLen });
      await loadConfig({ refreshVramOnly: true });
    }));

    $("vh-live-endpoint")?.addEventListener("change", safely(async (e) => {
      state.endpointUrl = e.target.value.trim();
      savePrefs({ endpointUrl: state.endpointUrl });
      renderBackendControls();
      await loadConfig({ refreshVramOnly: true });
    }));

    $("vh-live-port")?.addEventListener("change", safely(async (e) => {
      state.port = e.target.value.trim();
      savePrefs({ port: state.port });
      await loadConfig({ refreshVramOnly: true });
    }));

    $("vh-live-user-name")?.addEventListener("input", (e) => {
      state.userName = e.target.value.trim() || "You";
      savePrefs({ userName: state.userName });
    });

    $("vh-live-greet-start")?.addEventListener("change", (e) => {
      state.greetOnStart = Boolean(e.target.checked);
      savePrefs({ greetOnStart: state.greetOnStart });
    });

    $("btn-vh-live-serving-toggle")?.addEventListener("click", () => {
      state.advancedServingOpen = !state.advancedServingOpen;
      if ($("vh-live-serving-adv")) $("vh-live-serving-adv").hidden = !state.advancedServingOpen;
      $("btn-vh-live-serving-toggle")?.setAttribute("aria-expanded", String(state.advancedServingOpen));
    });

    $("btn-vh-live-evict")?.addEventListener("click", safely(async () => {
      const res = await req("POST", "/virtual-hosts/live/evict", { serving: currentServingPayload() });
      state.vram = res.vram || state.vram;
      renderVramStatus();
      toast?.(res.status || "Freed VRAM.");
    }));

    // Voice selector, preview, refresh & upload
    $("vh-live-voice")?.addEventListener("change", (e) => {
      state.voiceKey = e.target.value;
      savePrefs({ voiceKey: state.voiceKey });
      if ($("btn-vh-live-voice-preview")) $("btn-vh-live-voice-preview").disabled = !state.voiceKey;
    });

    $("btn-vh-live-voice-preview")?.addEventListener("click", safely(async () => {
      if (!state.voiceKey) return;
      const url = `${apiBase}/virtual-hosts/voices/audio?key=${encodeURIComponent(state.voiceKey)}`;
      const pv = getStagePreview?.();
      if (!state.active && pv?.playAudioUrl) {
        if (pv.playing && pv.mode === "audio") {
          pv.stop();
        } else {
          await pv.playAudioUrl(url);
        }
      } else {
        const audio = new Audio(url);
        await audio.play();
      }
    }));

    $("btn-vh-live-voice-refresh")?.addEventListener("click", safely(async () => {
      await loadConfig();
      toast?.("Refreshed voice presets & server status.");
    }));

    $("btn-vh-live-voice-upload")?.addEventListener("click", () => {
      if ($("vh-live-voice-file")) {
        $("vh-live-voice-file").value = "";
        $("vh-live-voice-file").click();
      }
    });

    $("vh-live-voice-file")?.addEventListener("change", safely(async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const baseName = file.name.replace(/\.[^.]+$/, "") || "Virtual Host Voice";
      const name = prompt("Save uploaded voice preset as:", baseName);
      if (!name || !name.trim()) return;
      const form = new FormData();
      form.append("file", file);
      form.append("name", name.trim());
      form.append("group", "Podcast");
      const res = await req("POST", "/virtual-hosts/voices/upload", form, { form: true });
      state.speakers = res.speakers || [];
      if (res.voice_key) {
        state.voiceKey = res.voice_key;
        savePrefs({ voiceKey: state.voiceKey });
      }
      renderVoiceControls();
      toast?.(res.status || `Saved voice preset "${name.trim()}".`);
    }));

    // Call start / stop / mic / volume / chat
    $("btn-vh-live-start")?.addEventListener("click", safely(startCall));
    $("btn-vh-live-stop")?.addEventListener("click", () => stopCall(false));

    $("btn-vh-live-mic-mute")?.addEventListener("click", () => {
      state.micMuted = !state.micMuted;
      if (state.micMuted) {
        state.micPending = [];
        state.micPendingSamples = 0;
        setPttHeld(false);
      }
      syncControlsEnabled();
    });

    $("btn-vh-live-camera")?.addEventListener("click", safely(async () => {
      if (!currentSupportsVision()) {
        toast?.("Camera vision requires Gemini Live 1 or Gemini Live Duplex 1.", true);
        return;
      }
      if (state.seeEnabled && state.cameraStatus === "active") {
        state.seeEnabled = false;
        savePrefs({ seeEnabled: false });
        teardownCamera();
      } else {
        state.seeEnabled = true;
        savePrefs({ seeEnabled: true });
        await startCamera();
      }
    }));

    $("vh-live-vad-seg")?.querySelectorAll("button[data-vad]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.active) return;
        state.vadMode = btn.dataset.vad === "ptt" ? "ptt" : "auto";
        savePrefs({ vadMode: state.vadMode });
        syncControlsEnabled();
      });
    });

    const pttBtn = $("btn-vh-live-ptt");
    if (pttBtn) {
      pttBtn.addEventListener("pointerdown", (e) => { e.preventDefault(); setPttHeld(true); });
      pttBtn.addEventListener("pointerup", () => setPttHeld(false));
      pttBtn.addEventListener("pointerleave", () => setPttHeld(false));
      pttBtn.addEventListener("pointercancel", () => setPttHeld(false));
    }

    document.addEventListener?.("keydown", (e) => {
      if (e.code !== "Space" || e.repeat || state.viewMode !== "live" || !state.active || state.vadMode !== "ptt") return;
      const tag = (document.activeElement?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      e.preventDefault();
      setPttHeld(true);
    });
    document.addEventListener?.("keyup", (e) => {
      if (e.code === "Space" && state.pttHeld) {
        e.preventDefault();
        setPttHeld(false);
      }
    });

    $("vh-live-vol")?.addEventListener("input", (e) => {
      state.playVolume = Number(e.target.value || 1);
      savePrefs({ playVolume: state.playVolume });
      if (state.playGain) state.playGain.gain.value = state.playMuted ? 0 : state.playVolume;
    });
    if ($("vh-live-vol")) $("vh-live-vol").value = String(state.playVolume);

    $("btn-vh-live-speaker-mute")?.addEventListener("click", (e) => {
      state.playMuted = !state.playMuted;
      e.currentTarget.setAttribute("aria-pressed", String(state.playMuted));
      e.currentTarget.textContent = state.playMuted ? "Muted" : "Speaker";
      if (state.playGain) state.playGain.gain.value = state.playMuted ? 0 : state.playVolume;
    });

    $("btn-vh-live-send")?.addEventListener("click", sendChatMessage);
    $("vh-live-chat-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
      }
    });

    // Persona Presets CRUD + AI Generator
    $("vh-live-persona-select")?.addEventListener("change", (e) => {
      const pid = e.target.value;
      if (!pid) {
        state.selectedPersonaId = "";
        return;
      }
      const p = (state.personas || []).find((x) => x.persona_id === pid);
      if (p) {
        applyPersonaToEditor(p);
        toast?.(
          state.active
            ? `Loaded "${p.name}" — click Apply Live Pivot to update on air.`
            : `Loaded persona "${p.name}".`,
        );
      }
    });

    $("vh-live-cfg")?.addEventListener("input", (e) => {
      if ($("vh-live-cfg-val")) $("vh-live-cfg-val").textContent = Number(e.target.value || 1.7).toFixed(2);
    });

    $("btn-vh-live-pivot")?.addEventListener("click", () => {
      if (!state.active || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
        toast?.("Go Live first before applying a live pivot.", true);
        return;
      }
      state.ws.send(JSON.stringify({ type: "pivot", ...currentPersonaPayload() }));
      toast?.("Applying live persona update…");
    });

    $("btn-vh-persona-save")?.addEventListener("click", safely(async () => {
      const payload = currentPersonaPayload();
      const cur = currentPersonaObj();
      if (cur) {
        const res = await req("PATCH", `/virtual-hosts/personas/${encodeURIComponent(cur.persona_id)}`, {
          ...payload,
          name: cur.name,
          default_voice_id: state.voiceKey || cur.default_voice_id || "",
        });
        state.personas = res.personas || [];
        renderPersonasUI();
        toast?.(res.status || `Saved changes to "${cur.name}".`);
        return;
      }
      const name = prompt("Name for this Persona Preset:", payload.role_title || "My Virtual Host Persona");
      if (!name || !name.trim()) return;
      const res = await req("POST", "/virtual-hosts/personas", {
        ...payload,
        name: name.trim(),
        default_voice_id: state.voiceKey || "",
        default_avatar_id: getSelectedHost?.()?.id || "",
      });
      state.personas = res.personas || [];
      if (res.persona) applyPersonaToEditor(res.persona);
      toast?.(res.status || `Saved "${name.trim()}".`);
    }));

    $("btn-vh-persona-save-as")?.addEventListener("click", safely(async () => {
      const payload = currentPersonaPayload();
      const cur = currentPersonaObj();
      const suggested = cur ? `${cur.name} (Copy)` : (payload.role_title || "New Persona Preset");
      const name = prompt("Save current persona as:", suggested);
      if (!name || !name.trim()) return;
      const res = await req("POST", "/virtual-hosts/personas", {
        ...payload,
        name: name.trim(),
        default_voice_id: state.voiceKey || "",
        default_avatar_id: getSelectedHost?.()?.id || "",
      });
      state.personas = res.personas || [];
      if (res.persona) applyPersonaToEditor(res.persona);
      toast?.(res.status || `Saved "${name.trim()}".`);
    }));

    $("btn-vh-persona-new")?.addEventListener("click", safely(async () => {
      const name = prompt("New blank persona preset name:", "Custom Virtual Host");
      if (!name || !name.trim()) return;
      const res = await req("POST", "/virtual-hosts/personas", {
        name: name.trim(),
        role_title: "",
        language: $("vh-live-lang")?.value || "",
        persona: "",
        user_relationship: "",
        context: "",
        greeting: "",
        beats: [],
        default_avatar_id: getSelectedHost?.()?.id || "",
      });
      state.personas = res.personas || [];
      if (res.persona) applyPersonaToEditor(res.persona);
      toast?.(`Created "${name.trim()}".`);
    }));

    $("btn-vh-persona-drawer-toggle")?.addEventListener("click", () => {
      state.personaDrawerOpen = !state.personaDrawerOpen;
      if ($("vh-persona-drawer")) $("vh-persona-drawer").hidden = !state.personaDrawerOpen;
      $("btn-vh-persona-drawer-toggle")?.setAttribute("aria-expanded", String(state.personaDrawerOpen));
      if (state.personaDrawerOpen) renderPersonasUI();
    });

    $("vh-persona-drawer-tabs")?.querySelectorAll("button[data-pdrawer-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.personaDrawerTab = btn.dataset.pdrawerTab === "manage" ? "manage" : "generate";
        $("vh-persona-drawer-tabs")?.querySelectorAll("button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.dataset.pdrawerTab === state.personaDrawerTab));
        });
        if ($("vh-pdrawer-generate")) $("vh-pdrawer-generate").hidden = state.personaDrawerTab !== "generate";
        if ($("vh-pdrawer-manage")) $("vh-pdrawer-manage").hidden = state.personaDrawerTab !== "manage";
      });
    });

    $("vh-persona-llm-tabs")?.querySelectorAll("button[data-pllm-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.personaLlmTab = btn.dataset.pllmTab === "paste" ? "paste" : "built";
        $("vh-persona-llm-tabs")?.querySelectorAll("button").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.dataset.pllmTab === state.personaLlmTab));
        });
        if ($("vh-pllm-built")) $("vh-pllm-built").hidden = state.personaLlmTab !== "built";
        if ($("vh-pllm-paste")) $("vh-pllm-paste").hidden = state.personaLlmTab !== "paste";
      });
    });

    $("btn-vh-persona-reset")?.addEventListener("click", safely(async () => {
      const res = await req("POST", "/virtual-hosts/personas/reset", {});
      state.personas = res.personas || [];
      renderPersonasUI();
      toast?.(res.status || "Restored built-in persona presets.");
    }));

    const personaGenBody = () => {
      const host = getSelectedHost?.();
      const body = {
        idea: ($("vh-persona-llm-idea")?.value || "").trim(),
        tone_hint: ($("vh-persona-llm-tone")?.value || "").trim(),
        context_hint: ($("vh-persona-llm-ctx")?.value || "").trim(),
        language: $("vh-persona-llm-lang")?.value || "auto",
        avatar_id: host?.id || "",
        avatar_name: host?.name || "",
        avatar_look: host?.look || "",
        voice_key: state.voiceKey || "",
      };
      if (state.personaSourceType !== "scratch") {
        body.source = {
          source_type: state.personaSourceType,
          project_id: state.personaSourceProjectId,
          character_id: state.personaSourceCharId,
        };
      }
      return body;
    };

    $("vh-persona-source-seg")?.querySelectorAll("button[data-psrc]")?.forEach((btn) => {
      btn.addEventListener("click", safely(async () => {
        state.personaSourceType = btn.dataset.psrc || "scratch";
        if (state.personaSourceType !== "scratch") {
          await loadPersonaSources(false);
        } else {
          renderPersonaSourcePicker();
        }
      }));
    });

    $("btn-vh-persona-source-refresh")?.addEventListener("click", safely(async () => {
      await loadPersonaSources(true);
      toast?.("Refreshed Soundstage, Dubbing & Storyboard sources.");
    }));

    $("vh-persona-source-project")?.addEventListener("change", (e) => {
      state.personaSourceProjectId = e.target.value;
      state.personaSourceCharId = "";
      renderPersonaSourcePicker();
    });

    $("vh-persona-source-char")?.addEventListener("change", (e) => {
      state.personaSourceCharId = e.target.value;
      renderPersonaSourcePicker();
    });

    $("btn-vh-persona-llm-generate")?.addEventListener("click", safely(async () => {
      const btn = $("btn-vh-persona-llm-generate");
      if (btn) btn.disabled = true;
      try {
        const res = await req("POST", "/virtual-hosts/personas/generate", personaGenBody());
        state.personas = res.personas || [];
        if (res.persona) applyPersonaToEditor(res.persona);
        toast?.(res.status || "Generated & loaded new persona preset!");
      } finally {
        if (btn) btn.disabled = false;
      }
    }));

    $("btn-vh-persona-llm-copy")?.addEventListener("click", safely(async () => {
      const res = await req("POST", "/virtual-hosts/personas/prompt", personaGenBody());
      await copyText(res.prompt || "");
      toast?.("Copied persona generator prompt! Paste into any LLM, then paste its JSON reply below.");
    }));

    $("btn-vh-persona-llm-parse")?.addEventListener("click", safely(async () => {
      const host = getSelectedHost?.();
      const body = {
        reply: $("vh-persona-llm-paste")?.value || "",
        language: $("vh-persona-llm-lang")?.value || "auto",
        avatar_id: host?.id || "",
        voice_key: state.voiceKey || "",
      };
      if (state.personaSourceType !== "scratch" && state.personaSourceProjectId && state.personaSourceCharId) {
        body.source = {
          source_type: state.personaSourceType,
          project_id: state.personaSourceProjectId,
          character_id: state.personaSourceCharId,
        };
      }
      const res = await req("POST", "/virtual-hosts/personas/parse", body);
      if ($("vh-persona-llm-paste")) $("vh-persona-llm-paste").value = "";
      state.personas = res.personas || [];
      if (res.persona) applyPersonaToEditor(res.persona);
      toast?.(res.status || "Parsed & loaded persona preset!");
    }));

    // Runtime Beats controls
    $("btn-vh-live-beat-add")?.addEventListener("click", () => {
      if ((state.beats || []).length >= 16) {
        toast?.("Maximum 16 runtime beats.", true);
        return;
      }
      state.beats.push({ cue: "", text: "" });
      renderBeatsUI();
    });

    $("btn-vh-live-beats-clear")?.addEventListener("click", () => {
      state.beats = [];
      renderBeatsUI();
      syncBeatsOverWs();
    });

    $("btn-vh-live-quick-beat")?.addEventListener("click", () => {
      const input = $("vh-live-quick-beat-input");
      const txt = (input?.value || "").trim();
      if (!txt) return;
      triggerBeatNow({ cue: "Live cue", text: txt }, null);
      input.value = "";
    });
    $("vh-live-quick-beat-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        $("btn-vh-live-quick-beat")?.click();
      }
    });

    $("btn-vh-switch-amphion")?.addEventListener("click", safely(async () => {
      if (state.active || state.preparing) return;
      state.backend = "amphion_live";
      const models = state.modelsByBackend.amphion_live || [];
      state.modelPath = models[0]?.id || "";
      savePrefs({ backend: state.backend, modelPath: state.modelPath });
      renderBackendControls();
      renderVoiceControls();
      await loadConfig({ refreshVramOnly: true });
      toast?.("Switched realtime backend to AmphionLive-1.0 (Runtime Beats enabled).");
    }));

    globalThis.H3PageCommon?.watchGlobalLlm?.(renderGlobalLlmBanner);
  }

  return {
    init() {
      bindOnce();
      syncHostSwitcher();
    },
    onHostChanged() {
      syncHostSwitcher();
      const host = getSelectedHost?.();
      const defaultVoice = String(host?.default_voice_key || "").trim();
      if (defaultVoice && !state.active && state.voiceKey !== defaultVoice) {
        const exists = (state.speakers || []).some((s) => s.key === defaultVoice);
        if (exists || !(state.speakers || []).length) {
          state.voiceKey = defaultVoice;
          savePrefs({ voiceKey: state.voiceKey });
          renderVoiceControls();
        }
      }
    },
    onCatalogChanged() {
      syncHostSwitcher();
    },
    setViewMode,
    stopCall,
    isActive: () => state.active,
  };
}
