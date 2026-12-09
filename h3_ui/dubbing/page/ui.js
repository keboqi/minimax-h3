// Small helpers every screen shares: escaping, formatting, icons and the status toast.

export const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => (
  {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

// Handler notes mark emphasis as **text**; everything else stays plain.
export const rich = (value) => esc(value).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\n+/g, " ");

export const clock = (seconds, tenths = true) => {
  const total = Math.max(0, Number(seconds) || 0);
  const minutes = Math.floor(total / 60);
  const rest = total - minutes * 60;
  return tenths ? `${minutes}:${rest.toFixed(1).padStart(4, "0")}` : `${minutes}:${String(Math.floor(rest)).padStart(2, "0")}`;
};

export const size = (bytes) => {
  if (!bytes && bytes !== 0) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
};

export const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

export const ranges = (indices) => {
  const sorted = [...new Set(indices)].sort((a, b) => a - b);
  const parts = [];
  for (const index of sorted) {
    const last = parts.at(-1);
    if (last && index === last[1] + 1) last[1] = index; else parts.push([index, index]);
  }
  return parts.map(([low, high]) => (low === high ? `${low + 1}` : `${low + 1}-${high + 1}`)).join(", ");
};

const PATHS = {
  play: '<path d="M7 4v16l13-8z" fill="currentColor" stroke="none"></path>',
  check: '<path d="M5 12l5 5 9-10"></path>',
  prev: '<path d="M15 6l-6 6 6 6"></path>',
  next: '<path d="M9 6l6 6-6 6"></path>',
  speaker: '<path d="M11 5L6 9H3v6h3l5 4V5z"></path>',
  download: '<path d="M12 4v12M7 11l5 5 5-5M5 20h14"></path>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5M5 20h14"></path>',
  search: '<circle cx="11" cy="11" r="7"></circle><path d="M20 20l-4-4"></path>',
  swap: '<path d="M7 7h13l-4-4M17 17H4l4 4"></path>',
  warn: '<path d="M12 3l9 16H3zM12 10v4M12 17v.5"></path>',
  link: '<path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1"></path>',
  chevron: '<path d="M9 6l6 6-6 6"></path>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"></path>',
  sparkle: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 16l.9 2.1L22 19l-2.1.9L19 22l-.9-2.1L16 19l2.1-.9z"></path>',
  scissors: '<circle cx="6" cy="6" r="3"></circle><circle cx="6" cy="18" r="3"></circle><path d="M20 4L8.12 15.88M14.47 14.48L20 20M8.12 8.12L12 12"></path>',
  undo: '<path d="M9 14L4 9l5-5"></path><path d="M4 9h10.5a5.5 5.5 0 015.5 5.5v0a5.5 5.5 0 01-5.5 5.5H11"></path>',
  redo: '<path d="M15 14l5-5-5-5"></path><path d="M20 9H9.5A5.5 5.5 0 004 14.5v0A5.5 5.5 0 009.5 20H13"></path>',
  video: '<rect x="2" y="5" width="14" height="14" rx="2"></rect><path d="M16 10l6-4v12l-6-4z"></path>',
};

export const icon = (name, px = 16) => `<svg width="${px}" height="${px}" viewBox="0 0 24 24" fill="none"
  stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${PATHS[name] || ""}</svg>`;

function visibleToastBottom() {
  try {
    const frame = window.frameElement;
    if (!frame || !window.parent) return 20;
    const rect = frame.getBoundingClientRect();
    const hiddenBelow = rect.bottom - window.parent.innerHeight;
    return Math.round(Math.max(20, hiddenBelow + 20));
  } catch (_) {
    return 20;
  }
}

let toastTimer = null;
export function toast(message, {error = false} = {}) {
  const box = document.getElementById("toast");
  if (!box) return;
  if (!message) {
    box.hidden = true;
    return;
  }
  box.style.bottom = `${visibleToastBottom()}px`;
  box.textContent = message;
  box.classList.toggle("error", error);
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, error ? 8000 : 4000);
}

export function syncParentTheme() {
  const apply = () => {
    try {
      const parentDoc = window.parent && window.parent !== window ? window.parent.document : null;
      if (!parentDoc) return;
      const isDark = parentDoc.documentElement.classList.contains("dark")
        || parentDoc.body?.classList.contains("dark")
        || parentDoc.documentElement.dataset.theme === "dark";
      const isLight = parentDoc.documentElement.classList.contains("light")
        || parentDoc.body?.classList.contains("light")
        || parentDoc.documentElement.dataset.theme === "light";
      if (isDark) document.documentElement.dataset.theme = "dark";
      else if (isLight) document.documentElement.dataset.theme = "light";
      else delete document.documentElement.dataset.theme;
    } catch (_) { /* Cross-origin parent frames keep prefers-color-scheme. */ }
  };
  apply();
  try {
    const parentDoc = window.parent && window.parent !== window ? window.parent.document : null;
    if (parentDoc && typeof MutationObserver !== "undefined") {
      const obs = new MutationObserver(apply);
      obs.observe(parentDoc.documentElement, {attributes: true, attributeFilter: ["class", "data-theme"]});
      if (parentDoc.body) obs.observe(parentDoc.body, {attributes: true, attributeFilter: ["class", "data-theme"]});
    }
  } catch (_) { /* ignore */ }
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    const area = document.createElement("textarea");
    area.value = text;
    document.body.append(area);
    area.select();
    const done = document.execCommand("copy");
    area.remove();
    return done;
  }
}

// A segmented control: options are [value, label] pairs.
export const seg = (name, options, current, {label = "", disabled = false} = {}) => `
  <div class="seg" role="group" aria-label="${esc(label || name)}">${options.map(([value, text]) => `
    <button type="button" data-seg="${esc(name)}" data-value="${esc(value)}" aria-pressed="${String(value) === String(current)}"
      ${disabled ? "disabled" : ""}>${esc(text)}</button>`).join("")}</div>`;

// Gemini prompt options, off by default: used by Gemini transcription, the Gemini translator or
// rewriter, and every copied prompt.
export const promptOptions = (
  settings,
  {same = false, translateOptions = true, transcribe = false, drama3Setting = "drama3_tags", drama3Desc = ""} = {},
) => `
  <div class="stack-8">
    ${translateOptions ? `
    <label class="check"><input type="checkbox" data-setting="shorten_lines" ${settings.shorten_lines ? "checked" : ""}>
      <span>Shorten long lines<br><span class="muted small">Gemini shortens a ${same ? "rewrite" : "translation"}
      only when it would take clearly longer to say than the original line.</span></span></label>
    <label class="check"><input type="checkbox" data-setting="readings" ${settings.readings ? "checked" : ""}>
      <span>Mark Chinese readings<br><span class="muted small">For Chinese dubs: Gemini adds pinyin only to easily
      misread characters, such as 还{huan2}. Subtitles show the characters only.</span></span></label>` : ""}
    ${transcribe ? `
    <label class="check"><input type="checkbox" data-setting="${esc(drama3Setting)}" data-redraw ${settings[drama3Setting] ? "checked" : ""}>
      <span>Add Drama 3 audio tags and emotion cues<br><span class="muted small">${esc(
        drama3Desc || "Gemini listens for vocal emotion, laughs, sighs, whispers and emphasis, keeping Translation in plain text and filling Drama 3 enhanced on each line.",
      )}</span></span></label>` : ""}
  </div>`;
