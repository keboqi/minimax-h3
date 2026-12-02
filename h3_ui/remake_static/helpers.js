// Pure UI, storage, and timing helpers for the Remake standalone page.

export const API = "/remake/api";
export const POLL_MS = 1500;
export const PULSE_MS = 2500;
export const CHECK_DELAY_MS = 200;
export const DRAG_PX = 4;
export const MIN_SELECTION_S = 0.5;
export const PREFS = "h3-remake-prefs";
export const SESSION = {project: "h3-remake-project", window: "h3-remake-window", draft: "h3-remake-draft"};
export const BRIDGE = {edit: (model) => `remake-edit-bridge-${model}`, settings: "remake-settings-bridge"};
export const QUEUED = ["pending", "changed", "failed"];

export const CHECK = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M2 6.5l2.8 2.8L10 3.5"/></svg>';
export const CROSS = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7"/></svg>';
export const CHEVRON = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2 4l4 4 4-4"/></svg>';
export const UP_SVG = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2.5 7.5L6 4l3.5 3.5"/></svg>';
export const DOWN_SVG = '<svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M2.5 4.5L6 8l3.5-3.5"/></svg>';
export const PLAY_SVG = '<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><path d="M3 1.5v11l9-5.5z"/></svg>';
export const PAUSE_SVG = '<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true"><path d="M3 2h3v10H3zM8 2h3v10H8z"/></svg>';
export const VOLUME_SVG = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2 5.2h2.6L8 2.5v9L4.6 8.8H2z" fill="currentColor"/><path d="M10 4.5a3.5 3.5 0 0 1 0 5M11.6 2.8a6 6 0 0 1 0 8.4" stroke-linecap="round"/></svg>';
export const MUTE_SVG = '<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2 5.2h2.6L8 2.5v9L4.6 8.8H2z" fill="currentColor"/><path d="M9.8 5l3 4M12.8 5l-3 4" stroke-linecap="round"/></svg>';

export const svg = (markup) => {
  const holder = document.createElement("span");
  holder.innerHTML = markup;
  return holder.firstChild;
};

export const stored = {
  get(key) { try { return sessionStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { sessionStorage.setItem(key, value); } catch { /* Private windows refuse it. */ } },
  remove(key) { try { sessionStorage.removeItem(key); } catch { /* Private windows refuse it. */ } },
};

export const loadPrefs = () => {
  try { return JSON.parse(localStorage.getItem(PREFS)) || {}; } catch { return {}; }
};

export const formatClock = (frames, fpsValue) => {
  const seconds = frames / fpsValue;
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
};

export const fileUrl = (path) => `${API}/file?path=${encodeURIComponent(path)}`;

// Mirrors h3_app.remake.model.canvas_size / render_size for live Size dropdown labels and crop guides.
const GRID = 32;
const MAX_CANVAS_PIXELS = 1280 * 736;
const AUTO_MAX_OUTPUT_EDGE = 1088;

export const computeCanvasSize = (shortEdge, sourceW, sourceH) => {
  const se = Number(shortEdge);
  const shorter = Math.min(sourceW, sourceH);
  const longer = Math.max(sourceW, sourceH);
  const longEdge = Math.floor(Math.min(Math.floor(se * longer / shorter), Math.floor(MAX_CANVAS_PIXELS / se)) / GRID) * GRID;
  return sourceW >= sourceH ? [longEdge, se] : [se, longEdge];
};

export const computeRenderSize = (shortEdge, sourceW, sourceH) => {
  if (!sourceW || !sourceH) return null;
  const se = Number(shortEdge);
  if (se !== 0) {
    const [w, h] = computeCanvasSize(se, sourceW, sourceH);
    return {sampledW: w, sampledH: h, outW: w, outH: h, upscale: null};
  }
  const target = Math.min(sourceW, sourceH, AUTO_MAX_OUTPUT_EDGE);
  const upscale = target > 736;
  const wanted = (upscale ? target / 2 : target) + GRID / 2;
  const sampled = Math.max(480, Math.min(736, Math.floor(wanted / GRID) * GRID));
  const [w, h] = computeCanvasSize(sampled, sourceW, sourceH);
  return {sampledW: w, sampledH: h, outW: upscale ? w * 2 : w, outH: upscale ? h * 2 : h, upscale};
};

// Remap <Picture N> tags in a prompt according to oldOneBased -> newOneBased (or null when removed).
export const remapPictureTags = (prompt, mapping) => {
  if (!prompt || !mapping || !Object.keys(mapping).length) return {text: prompt, changed: false};
  let changed = false;
  const text = String(prompt).replace(/<Picture\s+(\d+)>/gi, (full, num) => {
    const key = Number(num);
    if (!Object.prototype.hasOwnProperty.call(mapping, key)) return full;
    const next = mapping[key];
    if (next === key || next == null) return full;
    changed = true;
    return `<Picture ${next}>`;
  });
  return {text, changed};
};
