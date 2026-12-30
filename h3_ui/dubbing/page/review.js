// Step 2, Review lines: the board, a timeline per speaker, the inspector and the line actions.
// Edits save as soon as a field is left; the server answers with the session as saved.

import {api} from "./api.js";
import {clock, copyText, esc, icon, plural, promptOptions, ranges, rich, seg, toast} from "./ui.js";
import {
  CONTEXT_PAD_SECONDS,
  bindInspectorAudioVideoSync,
  countReplaceMatches,
  editTimeMs,
  matchesReviewSearch,
  mountWaveformStrip,
  renderCastDrawer,
  renderReplaceDrawer,
  renderSubtitlesMenu,
  renderWaveformStrip,
} from "./review_tools.js";

const TONES = ["#c92a2a", "#1864ab", "#2b8a3e", "#6741d9", "#d9480f", "#9c36b5", "#c2255c", "#a07800"];
const REVIEW_WIDTH_STORAGE_KEY = "h3-dubbing-review-width";
const REVIEW_DEFAULT_WIDTH = 460;
const REVIEW_MIN_WIDTH = 340;
const REVIEW_MAX_WIDTH = 760;

function readStoredReviewWidth() {
  try {
    const parsed = Number(localStorage.getItem(REVIEW_WIDTH_STORAGE_KEY));
    if (Number.isFinite(parsed) && parsed >= REVIEW_MIN_WIDTH) return parsed;
  } catch (_) { /* Storage unavailable. */ }
  return REVIEW_DEFAULT_WIDTH;
}

let reviewInspectorWidth = readStoredReviewWidth();

function clampReviewWidth(px) {
  const work = document.getElementById("review-workarea");
  const avail = work?.clientWidth || window.innerWidth || 1280;
  const maxW = Math.min(REVIEW_MAX_WIDTH, Math.max(440, Math.floor(avail * 0.62)));
  return Math.min(maxW, Math.max(REVIEW_MIN_WIDTH, Math.round(Number(px) || REVIEW_DEFAULT_WIDTH)));
}

function reviewTierOf(width) {
  return width >= 560 ? "Wide" : width < 420 ? "Compact" : "Balanced";
}

function reviewPresetOf(width) {
  return width >= 560 ? "wide" : width < 420 ? "compact" : "balanced";
}

function applyReviewWidth(px, {save = false} = {}) {
  const width = clampReviewWidth(px ?? reviewInspectorWidth);
  reviewInspectorWidth = width;
  const work = document.getElementById("review-workarea");
  if (work) work.style.setProperty("--inspector-width", `${width}px`);
  const tierEl = document.getElementById("review-tier-label");
  if (tierEl) tierEl.textContent = `Line Inspector · ${reviewTierOf(width)}`;
  const readoutEl = document.getElementById("review-width-readout");
  if (readoutEl) readoutEl.textContent = `${width}px`;
  const resizer = document.getElementById("review-resizer");
  if (resizer) resizer.setAttribute("aria-valuenow", String(width));
  const activePreset = reviewPresetOf(width);
  for (const btn of document.querySelectorAll('#review-width-presets button[data-width-preset]')) {
    btn.setAttribute("aria-pressed", String(btn.dataset.widthPreset === activePreset));
  }
  if (save) {
    try { localStorage.setItem(REVIEW_WIDTH_STORAGE_KEY, String(width)); } catch (_) { /* Storage unavailable. */ }
  }
}

function bindReviewResizer() {
  applyReviewWidth(reviewInspectorWidth, {save: false});
  const resizer = document.getElementById("review-resizer");
  if (!resizer || resizer.dataset.bound) return;
  resizer.dataset.bound = "true";
  let drag = null;
  resizer.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    drag = {startX: event.clientX, startW: reviewInspectorWidth};
    document.getElementById("review-workarea")?.classList.add("is-resizing");
    if (resizer.setPointerCapture) resizer.setPointerCapture(event.pointerId);
  });
  resizer.addEventListener("pointermove", (event) => {
    if (!drag) return;
    applyReviewWidth(drag.startW + (drag.startX - event.clientX), {save: false});
  });
  const finishResize = (event) => {
    if (!drag) return;
    drag = null;
    document.getElementById("review-workarea")?.classList.remove("is-resizing");
    if (resizer.hasPointerCapture?.(event.pointerId)) resizer.releasePointerCapture(event.pointerId);
    applyReviewWidth(reviewInspectorWidth, {save: true});
  };
  resizer.addEventListener("pointerup", finishResize);
  resizer.addEventListener("pointercancel", finishResize);
  resizer.addEventListener("dblclick", (event) => {
    event.preventDefault();
    applyReviewWidth(REVIEW_DEFAULT_WIDTH, {save: true});
  });
  resizer.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") { event.preventDefault(); applyReviewWidth(reviewInspectorWidth + 24, {save: true}); }
    else if (event.key === "ArrowRight") { event.preventDefault(); applyReviewWidth(reviewInspectorWidth - 24, {save: true}); }
    else if (event.key === "Home") { event.preventDefault(); applyReviewWidth(360, {save: true}); }
    else if (event.key === "End") { event.preventDefault(); applyReviewWidth(640, {save: true}); }
  });
}

function editTime(seconds) {
  const ms = Math.round(seconds * 1000);
  return `${Math.floor(ms / 60000)}:${((ms % 60000) / 1000).toFixed(3).padStart(6, "0")}`;
}

function flagOf(line, same) {
  const flags = line.flags;
  if (flags.includes("failed")) return ["Take failed", "flag-fail"];
  if (flags.includes("empty")) return [same ? "No new text" : "Not translated", "flag-warn"];
  if (flags.includes("translation")) return ["Check translation", "flag-warn"];
  if (flags.includes("rushed")) return ["Too long", "flag-warn"];
  if (flags.includes("long")) return ["May be too long", "flag-warn"];
  if (flags.includes("off")) return [same ? "Original audio" : "Original voice", "flag-quiet"];
  if (same) return ["Voiced · edited", "flag-ok"];
  return null;
}

const needsAttention = (line) => line.flags.some((flag) => flag !== "off");

function filters(app) {
  const session = app.session;
  const same = session.same;
  const list = [["all", "All"], ["attention", "Needs attention"]];
  if (same) list.push(["edited", "Edited"]);
  else list.push(["ready", "Ready"], ["untranslated", "Untranslated"]);
  if (session.board.lines.some((line) => line.flags.includes("failed"))) list.push(["failed", "Failed takes"]);
  if (app.mergeGroups?.length) list.push(["combine", "To combine"]);
  if (session.board.speakers.length > 1) list.push(...session.board.speakers.map((s) => [`speaker:${s.k}`, s.label]));
  return list;
}

function visible(app, line, index) {
  if (!matchesReviewSearch(app, line, index)) return false;
  const f = app.filter;
  if (f === "ready") return kindOf(line, app.session.same) === "ready";
  if (f === "attention") return needsAttention(line);
  if (f === "untranslated") return !line.translation;
  if (f === "edited") return line.dub && line.translation && line.edited;
  if (f === "failed") return line.flags.includes("failed");
  if (f === "combine") return groupOf(app, index) !== null;
  if (f.startsWith("speaker:")) return line.speaker === Number(f.slice(8));
  return true;
}

// Where each line stands, for the readiness bar: one kind per line. A same-language line that was
// not edited keeps its original audio.
function kindOf(line, same) {
  if (line.flags.includes("failed")) return "fail";
  if (needsAttention(line)) return "warn";
  if (!line.dub || !line.translation || (same && !line.edited)) return "off";
  return "ready";
}

// The take's speed against its slot, preferring numeric fit_speed from the backend with regex fallback.
function speedOf(line) {
  if (typeof line.fit_speed === "number" && Number.isFinite(line.fit_speed)) return line.fit_speed;
  const fast = /about ([\d.]+)×/.exec(line.fit || "");
  if (fast) return Number(fast[1]);
  const slow = /about (\d+)%/.exec(line.fit || "");
  return slow ? Number(slow[1]) / 100 : null;
}

// pipeline.TEMPO_WARNING's upper bound, where a take starts to sound rushed, and the speed that
// fills a meter; .meter-mark sits at RUSHED / METER_MAX.
const RUSHED = 2.0;
const METER_MAX = 3.2;

const meter = (speed) => `<span class="meter-fill ${speed > RUSHED ? "over" : ""}" style="width:${Math.min(speed / METER_MAX, 1) * 100}%"></span><span class="meter-mark"></span>`;

function legend(app, ready) {
  const r = app.session.readiness;
  const lines = app.session.board.lines;
  const speakers = app.session.board.speakers.length;
  const item = (tone, count, label, filterKey = "") => filterKey
    ? `<button type="button" class="legend-btn tone-${tone}" data-action="triage-filter" data-triage="${filterKey}"><span class="legend-swatch ${tone}"></span><b>${count}</b> ${label}</button>`
    : `<span class="legend-item"><span class="legend-swatch ${tone}"></span><b>${count}</b> ${label}</span>`;
  const enhancedParts = [
    r.drama3_enhanced ? `${r.drama3_enhanced} enhanced` : "",
  ].filter(Boolean);
  const enhancedNote = enhancedParts.length ? `<span class="legend-item">${enhancedParts.join(" · ")}</span>` : "";
  if (app.session.same) {
    return [
      item("ready", r.voiced, "edited · will be voiced", "edited"),
      item("off", r.kept, "unchanged · original audio"),
      r.failed.length ? item("fail", r.failed.length, "take failed", "failed") : "",
      r.long.length ? item("warn", r.long.length, "may be too long", "attention") : "",
      r.issues.length ? item("warn", r.issues.length, "to check", "attention") : "",
      enhancedNote,
    ].join("");
  }
  return [
    item("ready", ready, "ready", app.table ? "" : "ready"),
    r.untranslated ? item("warn", r.untranslated, "untranslated", "untranslated") : "",
    r.long.length ? item("warn", r.long.length, "may be too long", "attention") : "",
    r.issues.length ? item("warn", r.issues.length, "to check", "attention") : "",
    r.failed.length ? item("fail", r.failed.length, "take failed", "failed") : "",
    `<span class="legend-item">${plural(speakers, "speaker")} · ${plural(lines.length, "line")}</span>`,
    enhancedNote,
  ].join("");
}

function enhanceTargetOptions(app) {
  const targets = app.boot.enhance_targets || [
    {key: "drama3", label: "Drama 3 / ZONOS3-Small"},
  ];
  const current = app.settings.enhance_target || "drama3";
  return targets.map((t) => `<option value="${esc(t.key)}" ${t.key === current ? "selected" : ""}>${esc(t.label)}</option>`).join("");
}

function readiness(app) {
  const session = app.session;
  const lines = session.board.lines;
  const same = session.same;
  const counts = {ready: 0, warn: 0, fail: 0, off: 0};
  for (const line of lines) counts[kindOf(line, same)]++;
  const total = Math.max(1, lines.length);
  const headline = same
    ? `${plural(session.readiness.voiced, "edited line")} will be voiced`
    : `${counts.ready} of ${plural(lines.length, "line")} ready to dub`;
  const languages = same
    ? `Keeping ${esc(session.spoken || "the spoken language")}`
    : `${esc(session.spoken || session.source_language || "Original")} → ${esc(session.target_language || "the target language")}`;
  const fillable = !same && session.readiness.untranslated;
  return `
    <section class="card readiness" aria-label="Readiness">
      <div class="readiness-main">
        <div class="readiness-title"><h1>${headline}</h1>
          <span class="muted small">${languages} · ${clock(session.board.duration, false)}</span></div>
        <div class="readiness-bar" role="img" aria-label="${counts.ready} ready, ${counts.warn} need attention, ${counts.fail} take failed, ${counts.off} keep the original ${same ? "audio" : "voice"}">
          ${["ready", "warn", "fail", "off"].map((kind) => counts[kind] ? `<span class="${kind}" style="width:${counts[kind] / total * 100}%"></span>` : "").join("")}
        </div>
        <div class="legend">${legend(app, counts.ready)}</div>
      </div>
      <div class="readiness-actions">
        ${fillable ? `<button type="button" class="btn btn-small" data-action="fill" data-busy="lines">Fill untranslated (${session.readiness.untranslated})</button>` : ""}
        ${(() => {
          const rushedSet = new Set([...(session.readiness.long || []), ...(session.readiness.rushed || [])]);
          return rushedSet.size ? `<button type="button" class="btn btn-small btn-tentative" data-action="shorten-all" data-busy="lines"
            title="Shorten all ${rushedSet.size} rushed or over-long lines with the configured LLM so they fit their speaking slots naturally">Shorten long (${rushedSet.size})</button>` : "";
        })()}
        ${lines.some((line) => line.translation && line.dub) ? `
          <button type="button" class="btn btn-small" data-action="refine-all" data-busy="lines"
            title="Refine existing ${same ? "rewrites" : "translations"} with the configured LLM for natural spoken dubbing, accuracy, and timing. Uses picked lines, or every voiced line.">Refine${app.picks.size ? ` (${app.picks.size})` : same ? " rewrites" : " translations"}</button>
          <span class="combine-tools enhance-tools">
            <button type="button" class="btn btn-small" data-action="enhance-all" data-busy="lines"
              title="Optional step: auto-enhance plain translations with audio tags and emotion cues (shared by Drama 3 &amp; ZONOS3-Small).${app.settings.enhance_refine ? ` Also refines ${same ? "rewrites" : "translations"}.` : ""} Uses picked lines, or every voiced line.">${icon("sparkle", 14)} Enhance${app.picks.size ? ` (${app.picks.size})` : " lines"}</button>
            <select class="enhance-select" data-setting="enhance_target" aria-label="Enhance target">${enhanceTargetOptions(app)}</select>
            <label class="check small enhance-refine-check" title="Optional: also refine existing ${same ? "rewrites" : "translations"} for natural spoken dubbing, accuracy, and timing while enhancing.">
              <input type="checkbox" data-setting="enhance_refine" data-redraw ${app.settings.enhance_refine ? "checked" : ""}> Refine ${same ? "rewrites" : "translations"}</label>
          </span>
          <button type="button" class="btn btn-small" data-action="check-translations" ${app.checking ? "disabled" : ""}
            title="Ask Gemini Decision whether each ${same ? "rewritten" : "translated"} line keeps its meaning and sounds natural. Uses the picked lines, or every line.">${app.checking ? "Checking…" : same ? "Check rewrites" : "Check translations"}</button>` : ""}
        <span class="combine-tools">
          <button type="button" class="btn btn-small" data-action="detect-combine" ${app.detecting ? "disabled" : ""}
            title="Pick neighbouring lines that read as one sentence, to review and combine">${app.detecting ? "Detecting…" : "Auto-detect combine"}</button>
          <label class="check small" title="Confirm each pair with Gemini Decision from the lines around it, so missing or wrong speaker labels don't decide. Off, or without a Gemini key, fixed rules decide and trust the speaker labels.">
            <input type="checkbox" data-action="combine-context" ${app.settings.combine_context ? "checked" : ""}> By context</label>
          ${(() => {
            const {groups, count} = combinePlan(app);
            if (!groups.length) return "";
            const action = groups.length === 1 && !pickedGroups(app).length ? "merge-lines" : "merge-groups";
            const label = groups.length === 1 ? `Combine (${count})` : `Combine ${plural(groups.length, "group")}`;
            return `<button type="button" class="btn btn-small btn-primary" data-action="${action}"
              title="Combine selected neighbouring lines into one (keeps the speaker heard longest if speakers differ)">${label}</button>`;
          })()}
        </span>
        <button type="button" class="btn btn-small ${app.castOpen ? "ls-pill-active" : ""}" data-action="toggle-cast" aria-expanded="${!!app.castOpen}"
          title="Audition speaker voices, pin reference lines, or rename/merge speakers across the script">
          ${icon("speaker", 14)} Speakers (${session.board.speakers.length})
        </button>
        ${renderSubtitlesMenu(app)}
        <div class="seg" role="group" aria-label="View mode">
          <button type="button" data-action="table-close" aria-pressed="${!app.table}">Board</button>
          <button type="button" data-action="table-open" aria-pressed="${!!app.table}">Table</button>
        </div>
        <button type="button" class="btn btn-small btn-primary" data-action="to-dub">Next: dub ${icon("arrow", 15)}</button>
      </div>
    </section>`;
}

function computeOverlaps(lines) {
  const overlapped = new Uint8Array(lines.length);
  let maxEnd = -Infinity;
  let maxIdx = -1;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (maxIdx >= 0 && line.s < maxEnd - 0.02) {
      overlapped[i] = 1;
      overlapped[maxIdx] = 1;
    }
    if (line.e > maxEnd) {
      maxEnd = line.e;
      maxIdx = i;
    }
  }
  return overlapped;
}

function timelineWindow(app) {
  const board = app.session.board;
  const fullDuration = Math.max(1, board.duration);
  const focused = board.lines[app.focus];
  const span = Number(app.timelineSpan) || 0;
  let winStart = 0;
  let winEnd = fullDuration;
  if (span > 0 && focused && fullDuration > span) {
    const center = (focused.s + focused.e) / 2;
    winStart = Math.max(0, Math.min(fullDuration - span, center - span / 2));
    winEnd = winStart + span;
  }
  return {winStart, winEnd, winDur: Math.max(0.5, winEnd - winStart), fullDuration, span};
}

function timeline(app) {
  const board = app.session.board;
  const lines = board.lines;
  const focused = lines[app.focus];
  const win = timelineWindow(app);
  const {winStart, winEnd, winDur, fullDuration, span} = win;
  const ticks = 5;
  const collapsed = !!app.timelineCollapsed;
  const showWf = app.waveformOpen !== false;
  let lanesHtml = "";
  if (!collapsed) {
    const overlapped = computeOverlaps(lines);
    const bySpeaker = new Map(board.speakers.map((s) => [s.k, []]));
    for (let index = 0; index < lines.length; index++) {
      const line = lines[index];
      if (line.e < winStart || line.s > winEnd) continue;
      const bucket = bySpeaker.get(line.speaker);
      if (bucket) bucket.push(index);
    }
    lanesHtml = board.speakers.map((speaker) => {
      const indices = bySpeaker.get(speaker.k) || [];
      const blocks = indices.map((index) => {
        const line = lines[index];
        const clampedStart = Math.max(winStart, line.s);
        const clampedEnd = Math.min(winEnd, line.e);
        const leftPct = (clampedStart - winStart) / winDur * 100;
        const widthPct = Math.max(0.35, (clampedEnd - clampedStart) / winDur * 100);
        const isOver = overlapped[index] === 1;
        const placed = Array.isArray(line.placed) && line.placed.length === 2 ? line.placed : null;
        let placedHtml = "";
        if (placed && placed[1] > winStart && placed[0] < winEnd) {
          const p0 = Math.max(winStart, placed[0]);
          const p1 = Math.min(winEnd, placed[1]);
          const pLeft = (p0 - winStart) / winDur * 100;
          const pWidth = Math.max(0.35, (p1 - p0) / winDur * 100);
          placedHtml = `<span class="placed-bar" style="left:${pLeft}%;width:${pWidth}%" title="Fitted dub take: ${clock(placed[0])}–${clock(placed[1])}" aria-hidden="true"></span>`;
        }
        const label = `Line ${index + 1} (${speaker.label}, ${clock(line.s)}–${clock(line.e)})${placed ? ` · Dubbed ${clock(placed[0])}–${clock(placed[1])}` : ""}${isOver ? " · overlaps another line" : ""}`;
        return `${placedHtml}<button type="button" class="block ${needsAttention(line) ? "stripe" : ""} ${line.dub ? "" : "faded"} ${isOver ? "overlap" : ""} ${index === app.focus ? "focused" : ""}"
          style="left:${leftPct}%;width:${widthPct}%;background-color:${TONES[speaker.tone]}"
          title="${esc(label)}" aria-pressed="${index === app.focus}"
          data-action="focus" data-line="${index}" aria-label="${esc(label)}"></button>`;
      }).join("");
      return `
          <span class="lane-name"><span class="swatch" style="background:${TONES[speaker.tone]}"></span>${esc(speaker.label)}</span>
          <div class="lane">${blocks}</div>`;
    }).join("");
  }
  return `
    <section class="card timeline" aria-label="Speaker timeline" data-win-start="${winStart}" data-win-end="${winEnd}">
      <div class="timeline-head">
        <button type="button" class="timeline-toggle" data-action="toggle-timeline" aria-expanded="${!collapsed}">
          ${icon("chevron", 14)}<span>Speaker timeline</span>
        </button>
        <span class="muted small">Click a block to jump · drag waveform handles to trim Start/End. Striped = attention · bottom bar = fitted dub.</span>
        <span class="spacer"></span>
        ${!collapsed ? `<button type="button" class="btn btn-small seg-tiny-btn ${showWf ? "ls-pill-active" : ""}" data-action="toggle-waveform" aria-pressed="${showWf}">Waveform</button>` : ""}
        ${!collapsed && fullDuration > 8 ? `<div class="seg seg-tiny" role="group" aria-label="Timeline zoom">
          ${[[0, "All"], [120, "±60s"], [30, "±15s"], [12, "±6s"]].map(([val, lbl]) => `
            <button type="button" data-action="timeline-zoom" data-span="${val}" aria-pressed="${span === val}">${lbl}</button>`).join("")}
        </div>` : ""}
        ${focused ? `<span class="mono muted" data-timeline-focus>Line ${app.focus + 1} · ${clock(focused.s)} – ${clock(focused.e)}</span>` : ""}</div>
      ${collapsed ? "" : `<div class="lane-grid">
        <span></span>
        <div class="ticks mono">${Array.from({length: ticks}, (_, i) => `<span>${clock(winStart + winDur * i / (ticks - 1), false)}</span>`).join("")}</div>
        ${lanesHtml}
        ${showWf ? renderWaveformStrip(app, win) : ""}
        ${focused && focused.s >= winStart && focused.s <= winEnd ? `<span></span><div class="playhead-track" aria-hidden="true"><span class="playhead" style="left:${(focused.s - winStart) / winDur * 100}%"></span></div>` : ""}
      </div>`}
    </section>`;
}

// The detected group (its position in app.mergeGroups) a line belongs to, or null.
function buildGroupMap(app) {
  const map = new Map();
  const groups = app.mergeGroups || [];
  for (let g = 0; g < groups.length; g++) {
    for (const index of groups[g]) map.set(index, g);
  }
  return map;
}

function groupOf(app, index) {
  const found = (app.mergeGroups || []).findIndex((group) => group.includes(index));
  return found < 0 ? null : found;
}

// The detected groups as the viewer left them: each keeps its picked lines that are still next to
// each other, so unticking a line splits or drops its group. Runs of fewer than two lines are dropped.
function pickedGroups(app) {
  const groups = [];
  for (const group of app.mergeGroups || []) {
    let run = [];
    for (const index of group) {
      if (app.picks.has(index) && (!run.length || index === run.at(-1) + 1)) run.push(index);
      else {
        if (run.length > 1) groups.push(run);
        run = app.picks.has(index) ? [index] : [];
      }
    }
    if (run.length > 1) groups.push(run);
  }
  return groups;
}

// Consecutive runs of 2+ picked lines not already covered by detected groups (works across speaker labels).
function manualPickedRuns(app, excluded = new Set()) {
  const picks = [...app.picks].filter((i) => !excluded.has(i)).sort((a, b) => a - b);
  const lines = app.session.board.lines;
  const runs = [];
  let run = [];
  for (const index of picks) {
    if (!lines[index]) continue;
    if (!run.length || index === run.at(-1) + 1) run.push(index);
    else {
      if (run.length > 1) runs.push(run);
      run = [index];
    }
  }
  if (run.length > 1) runs.push(run);
  return runs;
}

// All combinable neighbouring groups: detected groups plus any manually picked adjacent runs.
function combinePlan(app) {
  const detected = pickedGroups(app);
  const covered = new Set(detected.flat());
  const manual = manualPickedRuns(app, covered);
  const groups = [...detected, ...manual].sort((a, b) => a[0] - b[0]);
  const count = groups.reduce((sum, g) => sum + g.length, 0);
  const relabel = manual.length > 0 || Boolean(app.mergeRelabel);
  return {groups, detected, manual, count, relabel};
}

function fitCell(line) {
  const speed = speedOf(line);
  if (!speed) return '<span class="fit-mini"><span class="mono muted small">—</span></span>';
  return `<span class="fit-mini" title="${esc((line.fit || "").replace(/\*\*/g, ""))}">
    <span class="meter small-meter" aria-hidden="true">${meter(speed)}</span>
    <span class="mono muted small">${speed.toFixed(1)}×</span></span>`;
}

function picksBarHtml(app) {
  const picksCount = app.picks.size;
  if (!picksCount) return "";
  const same = app.session.same;
  const speakers = [...new Set(app.session.board.lines.map((l) => l.speakerId))];
  return `
        <div class="picks-bar">
          <strong>${picksCount} picked</strong>
          <span class="muted small">Line actions use these; Listen and Preview play the first.</span>
          <span class="spacer"></span>
          <select class="picks-speaker-select" data-action="bulk-assign-speaker" aria-label="Assign speaker to picked lines">
            <option value="">Set speaker…</option>
            ${speakers.map((spk) => `<option value="${esc(spk)}">${esc(spk)}</option>`).join("")}
            <option value="__new__">+ New speaker…</option>
          </select>
          ${(() => {
            const {groups, detected, count} = combinePlan(app);
            if (groups.length === 1 && !detected.length) {
              return `<button type="button" class="btn btn-small btn-primary" data-action="merge-lines"
                title="Join these ${count} neighbouring lines into one line (keeps the speaker heard longest if speakers differ)">Combine ${count} lines</button>`;
            }
            if (groups.length > 0) {
              return `<button type="button" class="btn btn-small btn-primary" data-action="merge-groups"
                title="Join each neighbouring group (${count} lines) into one line">Combine ${plural(groups.length, "group")}</button>`;
            }
            return `<button type="button" class="btn btn-small" disabled
              title="Pick 2 or more neighbouring lines (or Shift+click a range) to combine">Combine</button>`;
          })()}
          <button type="button" class="btn btn-small" data-action="translate" data-busy="lines">${againLabel(app)}</button>
          <button type="button" class="btn btn-small" data-action="shorten-picked" data-busy="lines"
            title="Shorten picked lines to fit their available speaking slots">Shorten</button>
          <button type="button" class="btn btn-small" data-action="refine-picked" data-busy="lines"
            title="Refine picked ${same ? "rewrites" : "translations"} with the configured LLM">Refine ${same ? "rewrites" : "translations"}</button>
          <span class="combine-tools enhance-tools">
            <button type="button" class="btn btn-small" data-action="enhance-picked" data-busy="lines"
              title="Auto-enhance picked lines with Drama 3 / ZONOS3-Small audio tags">${icon("sparkle", 14)} Enhance</button>
            <select class="enhance-select" data-setting="enhance_target" aria-label="Enhance picked lines target">${enhanceTargetOptions(app)}</select>
            <label class="check small enhance-refine-check" title="Optional: also refine picked ${same ? "rewrites" : "translations"} while enhancing.">
              <input type="checkbox" data-setting="enhance_refine" data-redraw ${app.settings.enhance_refine ? "checked" : ""}> Refine</label>
          </span>
          ${app.boot.gpu ? '<button type="button" class="btn btn-small" data-action="take" data-busy="lines">New takes</button>' : ""}
          <button type="button" class="btn btn-small" data-action="copy-lines-prompt">${manualCopyLabel(app)}</button>
          <button type="button" class="btn btn-small" data-action="clear-picks">Clear</button>
        </div>`;
}

function renderLineRow(app, line, index, same, group) {
  const flag = flagOf(line, same);
  const picked = app.picks.has(index);
  const speed = speedOf(line);
  return `
        <div class="line-row ${index === app.focus ? "selected" : ""} ${picked ? "picked" : ""} ${group !== null ? `combine-group combine-${group % 2}` : ""}" data-line-row="${index}">
          <span><input type="checkbox" data-action="pick" data-line="${index}" ${picked ? "checked" : ""} aria-label="Pick line ${index + 1}"></span>
          <span class="mono muted">${index + 1}</span>
          <span class="mono muted small">${clock(line.s)}<br>${(line.e - line.s).toFixed(1)} s</span>
          <button type="button" class="line-text" data-action="focus" data-line="${index}" aria-label="Edit line ${index + 1}">
            <span class="line-meta"><span class="speaker" style="color:${TONES[line.tone]}">${esc(line.label)}</span>
              ${line.voice ? `<span class="chip chip-voice" title="Line voice override (priority over speaker settings)">${icon("speaker", 11)} ${esc(line.voice_label || line.voice.name || line.voice.key || "Custom voice")}</span>` : ""}
              <span class="board-inline-time mono muted small">${clock(line.s)} · ${(line.e - line.s).toFixed(1)}s</span>
              <span class="mobile-meta mono muted small">#${index + 1} · ${clock(line.s)}${speed ? ` · ${speed.toFixed(1)}×` : ""}${flag ? ` · ${esc(flag[0])}` : ""}</span>
              <span class="muted small ellipsis">${esc(line.source)}</span></span>
            <span class="line-new ${line.translation ? (line.dub ? "" : "muted") : "missing"}">${esc(line.translation || (same ? "No new text" : "Not translated yet"))}</span>
            ${line.drama3_text ? `
              <span class="enhance-row-meta">
                <span class="chip chip-quiet" title="${esc(line.drama3_text)}">Enhanced</span>
                <span class="muted small ellipsis">${esc(line.drama3_text)}</span>
              </span>` : ""}
            ${line.problem ? `<span class="small fail-text">${esc(line.problem)}</span>` : ""}
            ${line.check ? `<span class="small warn-text">${esc(line.check)}</span>` : ""}
          </button>
          ${fitCell(line)}
          <span class="status-cell">${speed ? `<span class="board-inline-fit mono small ${speed > RUSHED ? "warn-text" : "muted"}">${speed.toFixed(1)}×</span>` : ""}${flag ? `<span class="flag ${flag[1]}">${flag[0]}</span>` : ""}${group !== null ? '<span class="flag flag-info">To combine</span>' : ""}</span>
          <button type="button" class="switch" role="switch" aria-checked="${line.dub}" aria-label="Dub line ${index + 1}"
            data-action="dub" data-line="${index}"></button>
        </div>`;
}

function board(app) {
  const lines = app.session.board.lines;
  const same = app.session.same;
  const groupMap = buildGroupMap(app);
  const shown = [];
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (visible(app, line, index)) shown.push([line, index]);
  }
  const hasSearch = Boolean(String(app.reviewSearch || "").trim());
  return `
    <section class="card board" aria-label="Lines">
      <div class="board-head">
        <div class="seg" role="group" aria-label="Show">${filters(app).map(([key, label]) => `
          <button type="button" data-action="filter" data-filter="${esc(key)}" aria-pressed="${app.filter === key}">${esc(label)}</button>`).join("")}</div>
        <span class="spacer"></span>
        <div class="row align-center row-wrap">
          <label class="search review-search">
            ${icon("search", 14)}
            <input type="search" placeholder="Search lines… (Ctrl+F)" aria-label="Search review lines"
              data-review-search value="${esc(app.reviewSearch || "")}">
            ${hasSearch ? `<span class="mono small muted" data-review-search-count>${shown.length}/${lines.length}</span>` : ""}
          </label>
          <button type="button" class="btn btn-small ${app.replaceOpen ? "ls-pill-active" : ""}" data-action="toggle-replace" aria-expanded="${!!app.replaceOpen}" title="Find and replace across lines (Ctrl+H)">
            ${icon("replace", 14)} Replace
          </button>
          <button type="button" class="btn btn-small" data-action="undo" ${canUndo(app) ? "" : "disabled"} title="Undo line change (Ctrl+Z)">${icon("undo", 14)} Undo</button>
          <button type="button" class="btn btn-small" data-action="redo" ${canRedo(app) ? "" : "disabled"} title="Redo line change (Ctrl+Shift+Z)">${icon("redo", 14)} Redo</button>
        </div>
      </div>
      ${renderReplaceDrawer(app)}
      ${picksBarHtml(app)}
      <div class="line-row head">
        <span><input type="checkbox" data-action="pick-all" aria-label="Pick every shown line" ${shown.length && shown.every(([, i]) => app.picks.has(i)) ? "checked" : ""}></span>
        <span>#</span><span>Time</span><span>${same ? "What was said → new text" : `Original → ${esc(app.session.target_language || "translation")}`}</span><span>Fit</span><span>Status</span><span>Dub</span>
      </div>
      <div class="line-list">${shown.length ? shown.map(([line, index]) => renderLineRow(app, line, index, same, groupMap.has(index) ? groupMap.get(index) : null)).join("") : '<p class="empty muted">No line matches this filter.</p>'}</div>
    </section>`;
}

const TABLE_PAGE_SIZE = 100;

function tablePager(page, totalPages, startIdx, endIdx, totalLines, focusLine) {
  if (totalPages <= 1) return "";
  const focusPage = Math.floor(focusLine / TABLE_PAGE_SIZE);
  return `
      <div class="table-pager">
        <span class="muted small">Showing lines <b>${startIdx + 1}–${endIdx}</b> of ${totalLines}</span>
        <span class="spacer"></span>
        ${focusPage !== page ? `<button type="button" class="btn btn-small" data-action="table-page" data-page="${focusPage}">Jump to Line ${focusLine + 1}</button>` : ""}
        <button type="button" class="btn btn-small" data-action="table-page" data-page="${page - 1}" ${page <= 0 ? "disabled" : ""}>Previous</button>
        <span class="mono small muted">Page ${page + 1} / ${totalPages}</span>
        <button type="button" class="btn btn-small" data-action="table-page" data-page="${page + 1}" ${page >= totalPages - 1 ? "disabled" : ""}>Next</button>
      </div>`;
}

function table(app) {
  const same = app.session.same;
  const lines = app.session.board.lines;
  const showDrama3 = lines.some((line) => line.drama3_text);
  const totalPages = Math.max(1, Math.ceil(lines.length / TABLE_PAGE_SIZE));
  const page = Math.min(Math.max(0, Number(app.tablePage) || 0), totalPages - 1);
  app.tablePage = page;
  const startIdx = page * TABLE_PAGE_SIZE;
  const endIdx = Math.min(lines.length, startIdx + TABLE_PAGE_SIZE);
  const slice = lines.slice(startIdx, endIdx);
  const pager = tablePager(page, totalPages, startIdx, endIdx, lines.length, app.focus || 0);
  return `
    <section class="card board" aria-label="Every line as a table">
      <div class="card-head"><h2>Edit as a table</h2>
        <span class="muted small">Changes save as you leave a cell. A new row saves once it has a start, an end and text.</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-small" data-action="table-add">Add row</button>
        <button type="button" class="btn btn-small" data-action="table-close">Back to the board</button></div>
      ${pager}
      <div class="table-wrap"><table class="lines-table">
        <thead><tr><th>#</th><th>Start</th><th>End</th><th>Speaker</th><th>${same ? "What was said" : "Original"}</th>
          <th>${same ? "New text" : "Translation"}</th>${showDrama3 ? "<th>Drama 3 enhanced</th>" : ""}<th>Dub</th></tr></thead>
        <tbody>${slice.map((line, offset) => {
          const index = startIdx + offset;
          return `
          <tr data-row="${index}">
            <td class="mono">${index + 1}</td>
            <td><input class="mono" data-cell="1" value="${esc(editTime(line.s))}" aria-label="Start of line ${index + 1}"></td>
            <td><input class="mono" data-cell="2" value="${esc(editTime(line.e))}" aria-label="End of line ${index + 1}"></td>
            <td><input data-cell="3" value="${esc(line.speakerId)}" aria-label="Speaker of line ${index + 1}"></td>
            <td><textarea data-cell="4" rows="2" aria-label="Original of line ${index + 1}">${esc(line.source)}</textarea></td>
            <td><textarea data-cell="5" rows="2" aria-label="New text of line ${index + 1}">${esc(line.translation)}</textarea></td>
            ${showDrama3 ? `<td><textarea data-cell="7" rows="2" placeholder="Uses plain translation when empty" aria-label="Drama 3 enhanced of line ${index + 1}">${esc(line.drama3_text || "")}</textarea></td>` : ""}
            <td><input type="checkbox" data-cell="6" ${line.dub ? "checked" : ""} aria-label="Dub line ${index + 1}"></td>
          </tr>`;
        }).join("")}
          ${(app.newRows || []).map((row, n) => `
          <tr data-new="${n}">
            <td class="mono muted">new</td>
            <td><input class="mono" data-cell="1" value="${esc(row[1])}" placeholder="0:00.0" aria-label="Start"></td>
            <td><input class="mono" data-cell="2" value="${esc(row[2])}" placeholder="0:00.0" aria-label="End"></td>
            <td><input data-cell="3" value="${esc(row[3])}" aria-label="Speaker"></td>
            <td><textarea data-cell="4" rows="2" aria-label="Original">${esc(row[4])}</textarea></td>
            <td><textarea data-cell="5" rows="2" aria-label="New text">${esc(row[5])}</textarea></td>
            ${showDrama3 ? `<td><textarea data-cell="7" rows="2" placeholder="Uses plain translation when empty" aria-label="Drama 3 enhanced">${esc(row[7] || "")}</textarea></td>` : ""}
            <td><input type="checkbox" data-cell="6" ${row[6] ? "checked" : ""} aria-label="Dub"></td>
          </tr>`).join("")}
        </tbody></table></div>
      ${pager}
    </section>`;
}

const againLabel = (app) => (app.session.same ? (app.settings.rewrite ? "Rewrite again" : "Copy again") : "Translate again");

function manualLinesMode(app) {
  const mode = app.settings.manual_lines_mode || "translate";
  return ["translate", "refine", "enhance"].includes(mode) ? mode : "translate";
}

function manualCopyLabel(app) {
  const same = app.session.same;
  const mode = manualLinesMode(app);
  const withD3 = Boolean(app.settings.manual_drama3_tags);
  if (mode === "enhance") return "Copy Drama 3 prompt";
  if (mode === "refine") return withD3 ? "Copy refine + Drama 3 prompt" : "Copy refine prompt";
  return withD3 ? `Copy ${same ? "rewrite" : "translation"} + Drama 3 prompt` : `Copy ${same ? "rewrite" : "translation"} prompt`;
}

function manualApplyLabel(app) {
  const same = app.session.same;
  const mode = manualLinesMode(app);
  const withD3 = Boolean(app.settings.manual_drama3_tags);
  if (mode === "enhance") return "Apply pasted Drama 3 tags";
  if (mode === "refine") {
    return withD3 ? `Apply refined ${same ? "lines" : "translations"} & Drama 3 tags` : `Apply refined ${same ? "lines" : "translations"}`;
  }
  return withD3 ? `Apply pasted ${same ? "lines" : "translations"} & Drama 3 tags` : `Apply pasted ${same ? "lines" : "translations"}`;
}

function manualReplyPlaceholder(app) {
  const mode = manualLinesMode(app);
  if (mode === "enhance") return '[{"drama3_text": "First [warm] line"}, {"drama3_text": "Second line [sighs]"}]';
  if (app.settings.manual_drama3_tags) {
    return '[{"translation": "First line", "drama3_text": "First [warm] line"}]';
  }
  return '["First line", "Second line"]';
}

function availableLibraryVoices(app) {
  if (Array.isArray(app.session?.voices)) return app.session.voices;
  const fromSpeakers = app.session?.speakers?.voices;
  if (Array.isArray(fromSpeakers)) return fromSpeakers.filter(([, key]) => Boolean(key));
  return [];
}

function lineVoiceSection(app, line) {
  const voice = line.voice && typeof line.voice === "object" ? line.voice : null;
  const voiceLabel = line.voice_label || voice?.label || voice?.name || voice?.key || "";
  const voices = availableLibraryVoices(app);
  const hasVoiceModal = Boolean(app.boot.gpu && window.H3AudioKit?.openVoicePickerModal);
  const missingLibraryKey = voice?.kind === "library" && voice.key && !voices.some(([, k]) => k === voice.key);
  return `
          <div class="sub stack-8 line-voice-box">
            <div class="row row-wrap align-center">
              <div class="grow">
                <strong class="small">Line voice</strong>
                <span class="muted small"> · priority over speaker settings</span>
              </div>
              ${voice ? `<button type="button" class="linkish small" data-action="audition-line-voice" title="Listen to this line's override voice">${icon("speaker", 13)} Sample</button>` : ""}
              ${voice ? '<button type="button" class="linkish small" data-action="clear-line-voice">Reset</button>' : ""}
            </div>
            <div class="row row-wrap align-center">
              <select class="grow line-voice-select" data-action="line-voice-select" aria-label="Line voice override">
                <option value="" ${!voice ? "selected" : ""}>Default (follow speaker settings)</option>
                ${voice?.kind === "upload" ? `<option value="__upload__" selected>Uploaded: ${esc(voiceLabel)}</option>` : ""}
                ${voices.map(([label, key]) => `<option value="${esc(key)}" ${voice?.kind === "library" && voice.key === key ? "selected" : ""}>${esc(label)}</option>`).join("")}
                ${missingLibraryKey ? `<option value="${esc(voice.key)}" selected>${esc(voiceLabel)} (saved)</option>` : ""}
              </select>
              ${hasVoiceModal ? '<button type="button" class="btn btn-small" data-action="browse-line-voice" title="Pick a voice from the Voice Library">Library…</button>' : ""}
              <button type="button" class="btn btn-small" data-action="upload-line-voice" title="Upload an audio clip to clone for this line">${icon("upload", 14)} ${voice?.kind === "upload" ? "Replace" : "Upload"}</button>
              <input type="file" data-line-voice-file accept=".wav,.flac,.mp3,.ogg,.m4a,.aac,.opus,.webm,audio/*" hidden>
            </div>
            ${voice?.kind === "upload" ? `
              <label class="field small-label"><span>Reference transcript <span class="muted">(optional · improves cloning)</span></span>
                <input data-line-voice-transcript value="${esc(voice.transcript || "")}" placeholder="What is spoken in the uploaded clip…">
              </label>` : ""}
            <audio data-line-voice-audio controls preload="none" class="speaker-audio" hidden></audio>
          </div>`;
}

// The original slot against the take it needs: a take longer than its slot runs past the mark.
function fit(line) {
  const speed = speedOf(line);
  const scale = Math.max(1, speed || 1);
  const over = speed > RUSHED;
  const rawSpan = Math.max(0.05, Number(line.e || 0) - Number(line.s || 0));
  const slotAvail = typeof line.slot_s === "number" && line.slot_s > rawSpan + 0.08 ? line.slot_s : null;
  const placed = Array.isArray(line.placed) && line.placed.length === 2 ? line.placed : null;
  const canShorten = Boolean(line.dub && line.translation);
  return `
    <div class="fit">
      <div class="fit-head">
        <strong class="small">Fit in the slot</strong>
        <span class="spacer"></span>
        ${speed ? `<span class="mono small ${over ? "warn-text" : "ok-text"}">about ${speed.toFixed(1)}×</span>` : ""}
        ${canShorten ? `<button type="button" class="btn btn-small fit-shorten-btn ${speed > 1.25 ? "btn-tentative" : ""}" data-action="shorten-line" data-busy="lines"
          title="Shorten this line with the configured LLM to fit its ${(slotAvail || rawSpan).toFixed(1)}s speaking slot">Shorten to fit</button>` : ""}
      </div>
      ${speed ? `
      <div class="fit-bars" aria-hidden="true">
        <span class="small muted">Original</span><span class="fit-track"><span class="fit-slot" style="width:${100 / scale}%"></span></span>
        <span class="small muted">Dub take</span><span class="fit-track"><span class="fit-take ${over ? "over" : ""}" style="width:${speed / scale * 100}%"></span><span class="fit-edge" style="left:${100 / scale}%"></span></span>
      </div>` : ""}
      <p class="small">${rich(line.fit || "")}</p>
      ${(slotAvail || placed) ? `<div class="row row-wrap small muted fit-meta-strip">
        ${slotAvail ? `<span>Smart timing room: <strong class="mono">${slotAvail.toFixed(1)}s</strong> (+${(slotAvail - rawSpan).toFixed(1)}s gap)</span>` : ""}
        ${placed ? `<span>Last dub: <strong class="mono">${clock(placed[0])}–${clock(placed[1])}</strong> (${(placed[1] - placed[0]).toFixed(1)}s)</span>` : ""}
      </div>` : ""}
      ${speed ? `<span class="muted small">The mark is the end of the original slot. Past ${RUSHED}× a take starts to sound rushed.</span>` : ""}
    </div>`;
}

function takeHistory(app, line) {
  if (!line.auditions?.length) return "";
  const batches = [...new Set(line.auditions.map((row) => row.batch))];
  return `<details class="dub-auditions">
    <summary>Generated takes (${line.auditions.length}) · Google Decision</summary>
    <p class="small muted">Preview the raw voice. Use take selects it for the next dub with these voice settings.</p>
    ${line.auditions.map((row) => {
      const src = api.url("line-take", {session: app.session.id, line: app.focus, id: row.id, v: row.id});
      const title = `Batch ${batches.length - batches.indexOf(row.batch)} · Take ${row.number}`;
      const breakdown = row.breakdown;
      return `<div class="dub-performance ${row.active ? "active" : ""}">
        <div class="row row-wrap"><strong>${esc(title)}</strong>
          <span class="mono">${row.score == null ? "Unscored" : esc(row.score) + "/100"}</span>
          ${row.auto ? '<span class="small muted">Auto pick</span>' : ""}
          <button type="button" class="btn btn-small" data-action="use-take" data-id="${esc(row.id)}"
            ${row.active ? "disabled" : 'data-busy="lines"'}>${row.active ? "Active" : "Use take"}</button></div>
        ${breakdown?.metrics?.length ? `<details class="small"><summary>Score breakdown</summary>
          ${breakdown.metrics.map((m) => `<div>${esc(m.label)} · ${esc(m.score)}/100 · ${esc(m.weight)}%</div>`).join("")}
          ${breakdown.bonus ? `<div>Preference bonus +${esc(breakdown.bonus)} pts</div>` : ""}
        </details>` : ""}
        <audio controls preload="none" aria-label="Preview ${esc(title)}" src="${esc(src)}"></audio>
      </div>`;
    }).join("")}</details>`;
}

function inspector(app) {
  const lines = app.session.board.lines;
  const line = lines[app.focus];
  const same = app.session.same;
  if (!line) return '<aside class="card inspector empty"><p class="muted">Click a line or the timeline.</p></aside>';
  const flag = flagOf(line, same);
  const speakers = [...new Set(lines.map((item) => item.speakerId))];
  const hasMatchingPreview = app.previewRun && (app.previewLine === null || app.previewLine === undefined || app.previewLine === app.focus);
  const previewSrc = hasMatchingPreview ? api.url("run-audio", {id: app.previewRun}) : "";
  const sourceVer = app.session.source?.version || "";
  const padSec = app.previewContext ? CONTEXT_PAD_SECONDS : 0;
  const origVer = sourceVer ? `${sourceVer}:${line.s}:${line.e}` : `${line.s}-${line.e}`;
  const originalSrc = api.url("original", {
    session: app.session.id,
    line: app.focus,
    ...(padSec ? {pad: padSec} : {}),
    v: padSec ? `${origVer}:p${padSec}` : origVer,
  });
  const isVideo = app.session.source?.kind === "Video";
  const videoSrc = isVideo ? api.url("source-media", {session: app.session.id, ...(sourceVer ? {v: sourceVer} : {})}) : "";
  const activeEngine = app.settings.tts_engine || app.boot.default_tts_engine || "drama3";
  const hasEnhance = Boolean(line.drama3_text);
  const tab = app.inspectorTab === "enhance" ? "enhance" : "edit";
  const curWidth = clampReviewWidth(reviewInspectorWidth);
  const curTier = reviewTierOf(curWidth);
  const curPreset = reviewPresetOf(curWidth);
  return `
    <aside class="card inspector review-inspector" aria-label="Line inspector">
      <div class="review-width-bar" id="review-width-bar">
        <div class="review-width-meta">
          <span class="review-pin-dot" aria-hidden="true"></span>
          <span class="review-tier-label" id="review-tier-label">Line Inspector · ${curTier}</span>
          <span class="mono review-width-readout" id="review-width-readout">${curWidth}px</span>
        </div>
        <div class="review-width-presets" role="group" aria-label="Inspector width presets" id="review-width-presets">
          <button type="button" data-action="review-width-preset" data-width-preset="compact" aria-pressed="${curPreset === "compact"}" title="Compact right column (360px)">S</button>
          <button type="button" data-action="review-width-preset" data-width-preset="balanced" aria-pressed="${curPreset === "balanced"}" title="Balanced right column (460px)">M</button>
          <button type="button" data-action="review-width-preset" data-width-preset="wide" aria-pressed="${curPreset === "wide"}" title="Wide side-by-side ADR inspector (640px)">L</button>
        </div>
      </div>
      <div class="card-head">
        <h2>Line ${app.focus + 1}</h2>
        <span class="speaker small" style="color:${TONES[line.tone]}">${esc(line.label)}</span>
        ${flag ? `<span class="flag ${flag[1]}">${flag[0]}</span>` : ""}
        <span class="muted small" data-save-indicator aria-live="polite"></span>
        <span class="spacer"></span>
        ${isVideo ? `<button type="button" class="btn btn-icon" data-action="toggle-video" aria-pressed="${!!app.videoOpen}" title="${app.videoOpen ? "Hide video monitor" : "Show video monitor"}">${icon("video", 16)}</button>` : ""}
        <button type="button" class="btn btn-icon" data-action="step" data-step="-1" title="Previous line (Alt+Up)" aria-label="Previous line">${icon("prev")}</button>
        <button type="button" class="btn btn-icon" data-action="step" data-step="1" title="Next line (Alt+Down)" aria-label="Next line">${icon("next")}</button>
      </div>
      <div class="review-media-hero${isVideo && app.videoOpen ? " has-video" : ""}">
        ${isVideo && app.videoOpen ? `
          <div class="review-video-box" style="border:0;border-radius:0;border-bottom:1px solid var(--line-soft)">
            <div class="review-video-slot" data-review-video-slot data-src="${esc(videoSrc)}" data-start="${line.s}" data-end="${line.e}"></div>
            <div class="review-video-bar">
              <span class="mono small muted">${clock(line.s)} – ${clock(line.e)}</span>
              <span class="muted small">· synced with audio</span>
              <span class="spacer"></span>
              <button type="button" class="btn btn-small" data-action="play-video-span">${icon("play", 12)} Play clip</button>
            </div>
          </div>` : ""}
        <div class="inspector-audition">
          <button type="button" class="btn" data-action="listen" title="Play original audio${isVideo ? " synced with video" : ""} (Alt+O)">${icon("speaker")} Original</button>
          ${app.boot.gpu ? `<button type="button" class="btn btn-primary" data-action="preview" data-busy="lines" title="Play dubbed take${isVideo ? " synced with video" : ""} (Alt+P)">${icon("play", 14)} Preview dub</button>`
            : '<span class="small info-text" style="align-self:center">Preview runs in Studio</span>'}
          <button type="button" class="btn btn-small audition-ctx-btn ${app.previewContext ? "ls-pill-active" : ""}" data-action="toggle-preview-context" aria-pressed="${!!app.previewContext}"
            title="Include ±${CONTEXT_PAD_SECONDS}s surrounding context when listening to Original">±${CONTEXT_PAD_SECONDS}s context</button>
        </div>
      </div>
      <div class="inspector-tabs" role="tablist" aria-label="Inspector sections">
        <button type="button" role="tab" class="inspector-tab" data-action="inspector-tab" data-tab="edit" aria-selected="${tab === "edit"}">Edit &amp; Fit</button>
        <button type="button" role="tab" class="inspector-tab" data-action="inspector-tab" data-tab="enhance" aria-selected="${tab === "enhance"}">Speech Tags${hasEnhance ? '<span class="tab-dot" aria-hidden="true"></span>' : ""}</button>
      </div>
      <div class="card-body stack-14" data-inspector="${app.focus}">
        ${takeHistory(app, line)}
        ${line.problem ? `<div class="alert alert-fail" role="alert"><strong>Take failed, so the original voice was kept.</strong>
          ${esc(line.problem)} Use New take, then dub again.</div>` : ""}
        ${line.check ? `<div class="alert alert-warn" role="status">${esc(line.check)} Edit the line or translate it again; editing clears this.</div>` : ""}
        ${tab === "edit" ? `
        <div class="inspector-tab-body">
          <div class="grid-3 review-time-grid">
            <div class="field">
              <div class="row align-center">
                <label class="grow" for="insp-start">Start</label>
                <span class="nudge-group" role="group" aria-label="Nudge start time">
                  <button type="button" class="nudge-btn" data-action="nudge-time" data-field="start" data-delta="-0.05" title="Start 50ms earlier">−50</button>
                  <button type="button" class="nudge-btn" data-action="nudge-time" data-field="start" data-delta="0.05" title="Start 50ms later">+50</button>
                </span>
              </div>
              <input id="insp-start" class="mono" data-line-field="start" value="${esc(editTime(line.s))}">
            </div>
            <div class="field">
              <div class="row align-center">
                <label class="grow" for="insp-end">End</label>
                <span class="nudge-group" role="group" aria-label="Nudge end time">
                  <button type="button" class="nudge-btn" data-action="nudge-time" data-field="end" data-delta="-0.05" title="End 50ms earlier">−50</button>
                  <button type="button" class="nudge-btn" data-action="nudge-time" data-field="end" data-delta="0.05" title="End 50ms later">+50</button>
                </span>
              </div>
              <input id="insp-end" class="mono" data-line-field="end" value="${esc(editTime(line.e))}">
            </div>
            <label class="field review-speaker-field">Speaker<input data-line-field="speaker" list="speaker-list" value="${esc(line.speakerId)}">
              <datalist id="speaker-list">${speakers.map((s) => `<option value="${esc(s)}"></option>`).join("")}</datalist>
            </label>
          </div>
          <span class="muted small">Saves on Tab/blur · Ctrl+Enter saves &amp; steps next · Shift+click picks a range.</span>
          <div class="review-text-pair">
            <label class="field">${same ? "What was said" : "Original"}<textarea data-line-field="original" rows="2">${esc(line.source)}</textarea></label>
            <label class="field"><span>${same ? "New text" : "Translation"} <span class="muted small">· plain text for subtitles &amp; word timing</span></span><textarea data-line-field="translation" rows="3"
              placeholder="${same ? "Same as what was said" : "Not translated yet"}">${esc(line.translation)}</textarea></label>
          </div>
          ${line.drama3_text ? `
          <div class="field">
            <div class="row align-center">
              <label for="inspector-drama3-inline" class="small-label grow"><strong>Drama 3 enhanced</strong> · spoken script with cues &amp; tags</label>
              <button type="button" class="linkish small" data-action="inspector-tab" data-tab="enhance">Tags…</button>
              <button type="button" class="linkish small" data-action="clear-enhance" data-field="drama3">Clear</button>
            </div>
            <textarea id="inspector-drama3-inline" data-line-field="drama3_text" rows="2"
              placeholder="Optional — uses plain translation when empty">${esc(line.drama3_text)}</textarea>
          </div>` : ""}
          ${same && line.edited && line.translation ? '<button type="button" class="linkish small" data-action="revert">Revert to what was said</button>' : ""}
          ${fit(line)}
          <div class="row row-wrap">
            ${app.boot.gpu ? `<button type="button" class="btn btn-small grow" data-action="take" data-busy="lines">New take</button>` : ""}
            <button type="button" class="btn btn-small grow" data-action="translate" data-busy="lines">${againLabel(app)}</button>
            <button type="button" class="btn btn-small grow" data-action="refine-line" data-busy="lines"
              title="Refine ${app.picks.size ? "picked" : "this line's"} ${same ? "rewrite" : "translation"} with the configured LLM">Refine ${same ? "rewrite" : "translation"}</button>
          </div>
          <label class="check">
            <button type="button" class="switch" role="switch" aria-checked="${line.dub}" data-action="dub" data-line="${app.focus}" aria-label="Dub this line"></button>
            <span>Dub this line <span class="muted">· off keeps the original ${same ? "audio" : "voice"}</span></span>
          </label>
          ${lineVoiceSection(app, line)}
        </div>` : `
        <div class="sub stack-10 enhance-panel">
          <div class="row row-wrap align-center">
            <div class="grow">
              <strong>Speech enhancement</strong>
              <span class="muted small"> · engine: <strong>${activeEngine === "zonos3_small" ? "ZONOS3-Small" : (activeEngine === "s2_pro" ? "S2 Pro" : "Drama 3")}</strong></span>
              <button type="button" class="linkish small" data-action="switch-tts-engine" title="Switch active speech engine for Preview &amp; Dub">Switch</button>
            </div>
            <div class="row row-wrap enhance-btn-row">
              <button type="button" class="btn btn-small" data-action="enhance-line" data-target="drama3" data-busy="lines"
                title="Auto-generate Drama 3 / ZONOS3-Small delivery cues and audio tags for ${app.picks.size ? "picked lines" : "this line"}">${icon("sparkle", 13)} Enhance</button>
            </div>
          </div>
          <label class="check small" title="Optional: also refine existing ${same ? "rewrites" : "translations"} for natural spoken dubbing, accuracy, and timing while enhancing.">
            <input type="checkbox" data-setting="enhance_refine" data-redraw ${app.settings.enhance_refine ? "checked" : ""}>
            <span>Refine ${same ? "rewrites" : "translations"} while enhancing</span>
          </label>
          <div class="review-enhance-grid">
            <div class="field">
              <div class="row align-center">
                <label for="inspector-drama3" class="small-label grow"><strong>Expressive markup</strong> · [delivery cues], [sighs] &amp; &lt;scoped&gt; tags (Drama 3 &amp; ZONOS3-Small)</label>
                ${line.drama3_text ? '<button type="button" class="linkish small" data-action="clear-enhance" data-field="drama3">Clear</button>' : ""}
              </div>
              <textarea id="inspector-drama3" data-line-field="drama3_text" rows="3"
                placeholder="Optional — uses plain translation when empty">${esc(line.drama3_text || "")}</textarea>
            </div>
            <div class="review-tagbar-col" data-tagbar="drama3"></div>
          </div>
        </div>`}
        <div class="row align-center">
          <div class="run-status grow" data-run="lines" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
          <button type="button" class="btn btn-small" data-stop="lines" data-action="interrupt" data-kind="lines" disabled>Interrupt</button>
        </div>
        <div class="players">
          <label class="player-row"><span>Original segment</span><audio controls preload="none" src="${originalSrc}" data-player="original"></audio></label>
          ${app.boot.gpu ? `<label class="player-row"><span>Dub preview</span><audio controls preload="none" src="${previewSrc}" data-player="preview"></audio></label>` : ""}
        </div>
        <details class="sub" data-manual-lines ${app.manualLinesOpen ? "open" : ""}>
          <summary><strong>${same ? "Rewrite" : "Translate"} &amp; refine by hand in a chat model</strong></summary>
          <div class="stack-12 top-gap">
            <p class="muted small">Copies the picked lines, or every line, with their times, style and notes. No API key.
              Replies reach the copied lines even after other edits.</p>
            ${seg("manual_lines_mode", [
              ["translate", same ? "Rewrite" : "Translate"],
              ["refine", same ? "Refine rewrites" : "Refine translations"],
              ["enhance", "Drama 3 tags"],
            ], manualLinesMode(app), {label: "Chat model task"})}
            ${manualLinesMode(app) === "enhance" ? `
              <p class="muted small">Keeps every spoken word unchanged and adds Drama 3 delivery cues, audible events and scoped tags into Drama 3 enhanced.</p>`
            : promptOptions(app.settings, {
              same,
              translateOptions: true,
              transcribe: true,
              drama3Setting: "manual_drama3_tags",
              drama3Desc: "Adds Drama 3 [delivery cues], audible events ([sighs], [laughs]) and <scoped> tags into Drama 3 enhanced while keeping Translation in plain text.",
            })}
            <button type="button" class="btn btn-small" data-action="copy-lines-prompt">${manualCopyLabel(app)}</button>
            <label class="field">Reply<textarea class="mono" rows="4" data-action="lines-reply" placeholder="${esc(manualReplyPlaceholder(app))}">${esc(app.linesReply || "")}</textarea></label>
            <button type="button" class="btn btn-small" data-action="apply-lines-reply">${manualApplyLabel(app)}</button>
          </div>
        </details>
        <div class="row row-wrap top-line">
          <button type="button" class="btn btn-small" data-action="add-line">Add a line after</button>
          <button type="button" class="btn btn-small" data-action="split-line" title="Split line at cursor or midpoint">${icon("scissors", 14)} Split line</button>
          <button type="button" class="btn btn-small" data-action="combine-next" ${app.focus < lines.length - 1 ? "" : "disabled"}
            title="${app.focus < lines.length - 1 ? `Combine line ${app.focus + 1} with line ${app.focus + 2}` : "No next line to combine"}">Combine with next</button>
          <span class="spacer"></span>
          <button type="button" class="btn btn-small danger" data-action="delete-line">Delete line</button>
        </div>
      </div>
    </aside>`;
}

export function renderReview(app) {
  if (!app.session) return "";
  const curWidth = clampReviewWidth(reviewInspectorWidth);
  return `
    <div class="stack-16 wide">
      ${readiness(app)}
      ${renderCastDrawer(app)}
      ${timeline(app)}
      <div class="layout review-workarea" id="review-workarea" style="--inspector-width:${curWidth}px">
        <div class="main-col review-board-col">${app.table ? table(app) : board(app)}</div>
        <div class="workarea-resizer" id="review-resizer" role="separator" aria-orientation="vertical" aria-label="Resize lines board and inspector columns" aria-valuemin="${REVIEW_MIN_WIDTH}" aria-valuemax="${REVIEW_MAX_WIDTH}" aria-valuenow="${curWidth}" tabindex="0" title="Drag to resize columns · Double-click to reset"></div>
        ${inspector(app)}
      </div>
    </div>`;
}

// ---------------------------------------------------------------------------

function keyOf(line, index) {
  return {index, start: line.s, speaker: line.speakerId, source: line.source};
}

// Serialize blur saves. While newer typing is still in the DOM, leave that editor mounted.
let saveQueue = Promise.resolve();
let editVersion = 0;
let dirtyInputEl = null;
let pointerDownOnScreen = false;
let deferredSavePatch = null;
let mountedReviewVideo = {src: "", node: null, start: 0, end: 0};
let lastPickedIndex = null;
let lastSplitSelection = {field: null, pos: null};
const undoStack = [];
const redoStack = [];
const MAX_HISTORY = 30;
const savedInspectorLines = new WeakMap();
const savedTableRows = new WeakMap();

const TABLE_CELL_FIELDS = {
  1: "start",
  2: "end",
  3: "speaker",
  4: "original",
  5: "translation",
  6: "dub",
  7: "drama3_text",
};

function snapshotSegments(app) {
  if (!app.session) return null;
  const segments = app.session.board.lines.map((line) => ({
    start: line.s,
    end: line.e,
    speaker: line.speakerId,
    source: line.source,
    translation: line.translation,
    dub: Boolean(line.dub),
    ...(line.drama3_text ? {drama3_text: line.drama3_text} : {}),
    ...(line.voice ? {voice: line.voice} : {}),
  }));
  return {focus: app.focus, segments, key: JSON.stringify(segments)};
}

function syncHistoryButtons() {
  const undoBtn = document.querySelector('[data-action="undo"]');
  if (undoBtn) undoBtn.disabled = !canUndo();
  const redoBtn = document.querySelector('[data-action="redo"]');
  if (redoBtn) redoBtn.disabled = !canRedo();
}

function pushUndo(app) {
  const snap = snapshotSegments(app);
  if (!snap) return;
  const last = undoStack.at(-1);
  if (last && last.key === snap.key) return;
  undoStack.push(snap);
  if (undoStack.length > MAX_HISTORY) undoStack.shift();
  redoStack.length = 0;
  syncHistoryButtons();
}

const canUndo = () => undoStack.length > 0;
const canRedo = () => redoStack.length > 0;

function setSaveIndicator(text) {
  const el = document.querySelector("[data-save-indicator]");
  if (el) el.textContent = text;
}

function replaceInspector(app, {restoreFocus = false} = {}) {
  const screen = document.getElementById("screen");
  const current = screen?.querySelector(".inspector");
  if (!current) {
    app.render();
    return false;
  }
  const active = restoreFocus ? document.activeElement : null;
  const fieldName = active && current.contains(active) ? active.dataset?.lineField : null;
  const caretStart = fieldName ? active.selectionStart : null;
  const caretEnd = fieldName ? active.selectionEnd : null;
  for (const media of current.querySelectorAll("audio, video")) {
    if (media === mountedReviewVideo.node) continue;
    try { media.pause(); } catch (_) { /* ignore */ }
  }
  current.outerHTML = inspector(app);
  mountReviewEnhancements(app);
  const mounted = screen.querySelector(".inspector");
  if (mounted) app.updateRunViews?.(mounted);
  if (fieldName) {
    const field = screen.querySelector(`.inspector [data-line-field="${fieldName}"]`);
    if (field) {
      field.focus({preventScroll: true});
      if (typeof caretStart === "number" && typeof field.setSelectionRange === "function") {
        try { field.setSelectionRange(caretStart, caretEnd ?? caretStart); } catch (_) { /* ignore */ }
      }
    }
  }
  return true;
}

function patchTimelineFocus(app, prevFocus, nextFocus) {
  const screen = document.getElementById("screen");
  const tl = screen?.querySelector(".timeline");
  if (!tl) return;
  const board = app.session.board;
  const focused = board.lines[nextFocus];
  const win = timelineWindow(app);
  const {winStart, winEnd, winDur, span} = win;
  const oldStart = Number(tl.dataset.winStart);
  const oldEnd = Number(tl.dataset.winEnd);
  if (!app.timelineCollapsed && span > 0 && (Math.abs(oldStart - winStart) > 0.01 || Math.abs(oldEnd - winEnd) > 0.01)) {
    tl.outerHTML = timeline(app);
    return;
  }
  const prevBlock = tl.querySelector(`.block[data-line="${prevFocus}"]`);
  if (prevBlock) {
    prevBlock.classList.remove("focused");
    prevBlock.setAttribute("aria-pressed", "false");
  }
  const nextBlock = tl.querySelector(`.block[data-line="${nextFocus}"]`);
  if (nextBlock) {
    nextBlock.classList.add("focused");
    nextBlock.setAttribute("aria-pressed", "true");
  }
  const headInfo = tl.querySelector("[data-timeline-focus]");
  if (headInfo && focused) {
    headInfo.textContent = `Line ${nextFocus + 1} · ${clock(focused.s)} – ${clock(focused.e)}`;
  }
  const playhead = tl.querySelector(".playhead");
  if (playhead && focused && focused.s >= winStart && focused.s <= winEnd) {
    playhead.style.left = `${(focused.s - winStart) / winDur * 100}%`;
  }
  const wfStrip = tl.querySelector("[data-wf-strip]");
  if (wfStrip) {
    const labelEl = wfStrip.previousElementSibling;
    const temp = document.createElement("div");
    temp.innerHTML = renderWaveformStrip(app, win);
    const [newLabel, newStrip] = temp.children;
    if (labelEl?.classList.contains("wf-lane-label") && newLabel) labelEl.replaceWith(newLabel);
    if (newStrip) wfStrip.replaceWith(newStrip);
  }
  if (app.castOpen) {
    const castEl = screen.querySelector(".review-cast-drawer");
    if (castEl) castEl.outerHTML = renderCastDrawer(app);
  }
}

function patchFocus(app, prevFocus, nextFocus) {
  const screen = document.getElementById("screen");
  if (app.screen !== "review" || !screen?.querySelector(".inspector")) {
    app.render();
    return;
  }
  if (!app.table) {
    screen.querySelector(`.line-row[data-line-row="${prevFocus}"]`)?.classList.remove("selected");
    screen.querySelector(`.line-row[data-line-row="${nextFocus}"]`)?.classList.add("selected");
  }
  patchTimelineFocus(app, prevFocus, nextFocus);
  replaceInspector(app, {restoreFocus: false});
}

function patchTimelineLine(app, index, timeChanged) {
  const screen = document.getElementById("screen");
  const tl = screen?.querySelector(".timeline");
  if (!tl || app.timelineCollapsed) return;
  const board = app.session.board;
  const line = board.lines[index];
  if (!line) return;
  const {winStart, winEnd, winDur} = timelineWindow(app);
  const oldStart = Number(tl.dataset.winStart);
  const oldEnd = Number(tl.dataset.winEnd);
  if (Math.abs(oldStart - winStart) > 0.01 || Math.abs(oldEnd - winEnd) > 0.01) {
    tl.outerHTML = timeline(app);
    return;
  }
  const block = tl.querySelector(`.block[data-line="${index}"]`);
  if (!block) {
    if (line.e >= winStart && line.s <= winEnd) tl.outerHTML = timeline(app);
    return;
  }
  block.classList.toggle("stripe", needsAttention(line));
  block.classList.toggle("faded", !line.dub);
  if (timeChanged) {
    const clampedStart = Math.max(winStart, line.s);
    const clampedEnd = Math.min(winEnd, line.e);
    block.style.left = `${(clampedStart - winStart) / winDur * 100}%`;
    block.style.width = `${Math.max(0.35, (clampedEnd - clampedStart) / winDur * 100)}%`;
    const overlapped = computeOverlaps(board.lines);
    for (const el of tl.querySelectorAll(".block[data-line]")) {
      const i = Number(el.dataset.line);
      const isOver = overlapped[i] === 1;
      if (el.classList.contains("overlap") !== isOver) el.classList.toggle("overlap", isOver);
    }
    const isOver = overlapped[index] === 1;
    const label = `Line ${index + 1} (${line.label}, ${clock(line.s)}–${clock(line.e)})${isOver ? " · overlaps another line" : ""}`;
    block.title = label;
    block.setAttribute("aria-label", label);
    if (index === app.focus) patchTimelineFocus(app, index, index);
  }
}

function patchTableRowInPlace(tr, line) {
  if (!tr || !line) return;
  const active = document.activeElement;
  const setVal = (n, val) => {
    const el = tr.querySelector(`[data-cell="${n}"]`);
    if (!el || el === active) return;
    if (el.type === "checkbox") el.checked = Boolean(val);
    else if (el.value !== val) el.value = val;
  };
  setVal(1, editTime(line.s));
  setVal(2, editTime(line.e));
  setVal(3, line.speakerId);
  setVal(4, line.source);
  setVal(5, line.translation);
  setVal(6, line.dub);
  setVal(7, line.drama3_text || "");
}

function patchSingleLine(app, index, {updateInspector = true, timeChanged = false, picksCleared = false} = {}) {
  const screen = document.getElementById("screen");
  if (app.screen !== "review" || picksCleared || !screen?.querySelector(".readiness")) {
    app.render();
    return;
  }
  app.renderSteps?.();
  const readinessEl = screen.querySelector(".readiness");
  if (readinessEl) readinessEl.outerHTML = readiness(app);
  patchTimelineLine(app, index, timeChanged);
  const line = app.session.board.lines[index];
  if (line) {
    if (app.table) {
      const tr = screen.querySelector(`.lines-table tr[data-row="${index}"]`);
      patchTableRowInPlace(tr, line);
    } else {
      const shouldShow = visible(app, line, index);
      const rowEl = screen.querySelector(`.line-row[data-line-row="${index}"]`);
      if (shouldShow && rowEl) {
        rowEl.outerHTML = renderLineRow(app, line, index, app.session.same, groupOf(app, index));
      } else if (shouldShow !== Boolean(rowEl)) {
        const mainCol = screen.querySelector(".main-col");
        if (mainCol) mainCol.innerHTML = board(app);
      }
    }
  }
  syncHistoryButtons();
  if (updateInspector && index === app.focus) {
    replaceInspector(app, {restoreFocus: true});
  } else {
    app.updateRunViews?.();
  }
}

function patchPicks(app, changedIndices) {
  const screen = document.getElementById("screen");
  if (app.screen !== "review" || app.table || !screen?.querySelector(".board")) {
    app.render();
    return;
  }
  for (const idx of changedIndices) {
    const rowEl = screen.querySelector(`.line-row[data-line-row="${idx}"]`);
    if (!rowEl) continue;
    const picked = app.picks.has(idx);
    rowEl.classList.toggle("picked", picked);
    const cb = rowEl.querySelector('[data-action="pick"]');
    if (cb) cb.checked = picked;
  }
  const pickAll = screen.querySelector('[data-action="pick-all"]');
  if (pickAll) {
    const shown = visibleIndices(app);
    pickAll.checked = shown.length > 0 && shown.every((i) => app.picks.has(i));
  }
  const existingBar = screen.querySelector(".picks-bar");
  const nextHtml = picksBarHtml(app);
  if (nextHtml) {
    if (existingBar) existingBar.outerHTML = nextHtml;
    else screen.querySelector(".board-head")?.insertAdjacentHTML("afterend", nextHtml);
  } else if (existingBar) {
    existingBar.remove();
  }
  const readinessEl = screen.querySelector(".readiness");
  if (readinessEl) readinessEl.outerHTML = readiness(app);
  app.updateRunViews?.();
}

function enqueueSave(save) {
  const version = ++editVersion;
  setSaveIndicator("Saving…");
  saveQueue = saveQueue.then(() => save(() => version === editVersion))
    .then(() => { if (version === editVersion) setSaveIndicator("Saved"); })
    .catch((error) => {
      setSaveIndicator("");
      toast(error.message, {error: true});
    });
  return saveQueue;
}

function cellFieldEdit(el) {
  const field = TABLE_CELL_FIELDS[el.dataset.cell];
  if (!field) return null;
  return {[field]: el.type === "checkbox" ? el.checked : el.value};
}

function queueDirtyReviewEdit(app) {
  if (dirtyInputEl && dirtyInputEl.isConnected) {
    const el = dirtyInputEl;
    dirtyInputEl = null;
    if (el.dataset.lineField) {
      saveLine(app, {[el.dataset.lineField]: el.value});
    } else if (el.matches("[data-line-voice-transcript]")) {
      const box = document.querySelector("[data-inspector]");
      const idx = box ? Number(box.dataset.inspector) : app.focus;
      const curVoice = app.session?.board.lines[idx]?.voice;
      if (curVoice?.kind === "upload") {
        saveLine(app, {voice: {...curVoice, transcript: el.value.trim()}});
      }
    } else if (el.matches(".lines-table [data-cell]")) {
      const tr = el.closest("tr");
      if (tr?.dataset.row !== undefined) {
        const fields = cellFieldEdit(el);
        if (fields) saveTableRow(app, tr, fields);
      } else if (tr?.dataset.new !== undefined) {
        saveNewTableRow(app, tr);
      } else {
        saveTable(app);
      }
    }
  }
}

async function flushPendingReviewEdits(app) {
  queueDirtyReviewEdit(app);
  await saveQueue;
}

function applyOptimisticLineFields(line, fields) {
  if (!line || !fields) return;
  if ("original" in fields) line.source = String(fields.original ?? "").trim();
  if ("translation" in fields) {
    const next = String(fields.translation ?? "").trim();
    const changed = next !== line.translation;
    line.translation = next;
    if (changed && !("drama3_text" in fields)) {
      line.drama3_text = "";
    }
  }
  if ("dub" in fields) line.dub = Boolean(fields.dub);
  if ("drama3_text" in fields) line.drama3_text = String(fields.drama3_text ?? "").trim();
  if ("voice" in fields) {
    line.voice = fields.voice || null;
    line.voice_label = fields.voice ? (fields.voice.label || fields.voice.name || fields.voice.key || "") : "";
  }
}

function saveLine(app, fields) {
  const box = document.querySelector("[data-inspector]");
  if (!box) return;
  const index = Number(box.dataset.inspector);
  const session = app.session.id;
  const currentLine = app.session.board.lines[index];
  if (!currentLine) return;
  const initial = {line: {...currentLine}, index};
  const timeChanged = "start" in fields || "end" in fields;
  pushUndo(app);
  applyOptimisticLineFields(currentLine, fields);
  dirtyInputEl = null;
  enqueueSave(async (canRedraw) => {
    // A preceding save can change the source, speaker or position used to identify this line.
    const saved = savedInspectorLines.get(box) || initial;
    const {line} = saved;
    const matches = candidate => candidate && candidate.s === line.s &&
      candidate.source === line.source && candidate.speakerId === line.speakerId;
    const lines = app.session.board.lines;
    const matchedIndex = matches(lines[saved.index]) ? saved.index : lines.findIndex(matches);
    const key = keyOf(line, matchedIndex < 0 ? saved.index : matchedIndex);
    const data = await api.patch("line", {session, key, start: line.s, end: line.e, speaker: line.speakerId,
      original: line.source, translation: line.translation, dub: line.dub, ...fields, lite: true});
    const updatedLine = data.patch === "line" ? data.line : (data.board || data.session?.board)?.lines?.[data.focus];
    if (updatedLine) savedInspectorLines.set(box, {index: data.focus, line: updatedLine});
    if (app.sessionId !== session) return;
    // Saving changes one line and can move it across the selected line in time order.
    let focus = app.focus;
    if (focus === key.index) focus = data.focus;
    else if (key.index < focus && focus <= data.focus) focus--;
    else if (data.focus <= focus && focus < key.index) focus++;
    const applied = app.applyEditResponse(data, {focus, prevLine: line});
    const inspectorEl = document.querySelector("[data-inspector]");
    if (inspectorEl) inspectorEl.dataset.inspector = String(focus);
    if (!canRedraw()) return;
    if (pointerDownOnScreen || (dirtyInputEl && dirtyInputEl.isConnected)) {
      deferredSavePatch = applied.patch === "line" && !applied.picksCleared
        ? {kind: "line", index: applied.index, timeChanged}
        : {kind: "full"};
      return;
    }
    if (applied.patch === "line") {
      patchSingleLine(app, applied.index, {updateInspector: true, timeChanged, picksCleared: applied.picksCleared});
      return;
    }
    const next = document.activeElement?.dataset?.lineField;
    const caret = document.activeElement?.selectionStart;
    app.render();
    const field = next && document.querySelector(`[data-line-field="${next}"]`);
    if (field) {
      field.focus({preventScroll: true});
      if (typeof caret === "number") field.setSelectionRange(caret, caret);
    }
  });
}

async function uploadLineVoice(app, file) {
  const box = document.querySelector("[data-inspector]");
  if (!box || !file) return;
  const index = Number(box.dataset.inspector);
  const session = app.session.id;
  const currentLine = app.session.board.lines[index];
  if (!currentLine) return;
  const initial = {line: {...currentLine}, index};
  const payloadFile = new File([await file.arrayBuffer()], file.name, {type: file.type || "application/octet-stream"});
  pushUndo(app);
  dirtyInputEl = null;
  enqueueSave(async (canRedraw) => {
    const saved = savedInspectorLines.get(box) || initial;
    const {line} = saved;
    const matches = candidate => candidate && candidate.s === line.s &&
      candidate.source === line.source && candidate.speakerId === line.speakerId;
    const lines = app.session.board.lines;
    const matchedIndex = matches(lines[saved.index]) ? saved.index : lines.findIndex(matches);
    const key = keyOf(line, matchedIndex < 0 ? saved.index : matchedIndex);
    const form = new FormData();
    form.append("file", payloadFile, payloadFile.name);
    form.append("session", session);
    form.append("key", JSON.stringify(key));
    form.append("transcript", "");
    form.append("lite", "true");
    const data = await api.post("line/voice-upload", form);
    const updatedLine = data.patch === "line" ? data.line : (data.board || data.session?.board)?.lines?.[data.focus];
    if (updatedLine) savedInspectorLines.set(box, {index: data.focus, line: updatedLine});
    if (app.sessionId !== session) return;
    const applied = app.applyEditResponse(data, {focus: app.focus, prevLine: line});
    toast(`Line ${data.focus + 1} now uses uploaded voice "${file.name}".`);
    if (!canRedraw()) return;
    if (applied.patch === "line") {
      patchSingleLine(app, applied.index, {updateInspector: true, picksCleared: applied.picksCleared});
    } else {
      app.render();
    }
  });
}

function saveTableRow(app, tr, fields) {
  const index = Number(tr.dataset.row);
  const session = app.session.id;
  const currentLine = app.session.board.lines[index];
  if (!currentLine) return;
  const initial = {line: {...currentLine}, index};
  const timeChanged = "start" in fields || "end" in fields;
  pushUndo(app);
  applyOptimisticLineFields(currentLine, fields);
  dirtyInputEl = null;
  enqueueSave(async (canRedraw) => {
    const saved = savedTableRows.get(tr) || initial;
    const {line} = saved;
    const matches = candidate => candidate && candidate.s === line.s &&
      candidate.source === line.source && candidate.speakerId === line.speakerId;
    const lines = app.session.board.lines;
    const matchedIndex = matches(lines[saved.index]) ? saved.index : lines.findIndex(matches);
    const key = keyOf(line, matchedIndex < 0 ? saved.index : matchedIndex);
    const data = await api.patch("line", {session, key, start: line.s, end: line.e, speaker: line.speakerId,
      original: line.source, translation: line.translation, dub: line.dub, ...fields, lite: true});
    const updatedLine = data.patch === "line" ? data.line : (data.board || data.session?.board)?.lines?.[data.focus];
    if (updatedLine) savedTableRows.set(tr, {index: data.focus, line: updatedLine});
    if (app.sessionId !== session) return;
    let focus = app.focus;
    if (focus === key.index) focus = data.focus;
    else if (key.index < focus && focus <= data.focus) focus--;
    else if (data.focus <= focus && focus < key.index) focus++;
    const applied = app.applyEditResponse(data, {focus, prevLine: line});
    if (!canRedraw()) return;
    if (applied.patch === "line") {
      patchSingleLine(app, applied.index, {updateInspector: true, timeChanged, picksCleared: applied.picksCleared});
      return;
    }
    const next = document.activeElement?.closest(".lines-table [data-cell]");
    const row = next?.closest("tr")?.dataset;
    app.tablePage = Math.floor((data.focus ?? app.focus) / TABLE_PAGE_SIZE);
    app.render();
    if (next && row) {
      const selector = row.row !== undefined ? `[data-row="${row.row}"]` : `[data-new="${row.new}"]`;
      document.querySelector(`.lines-table tr${selector} [data-cell="${next.dataset.cell}"]`)?.focus();
    }
  });
}

function saveNewTableRow(app, tr) {
  const n = Number(tr.dataset.new);
  if (!app.newRows || !app.newRows[n]) return;
  const cell = (k) => tr.querySelector(`[data-cell="${k}"]`);
  const start = cell(1)?.value ?? "";
  const end = cell(2)?.value ?? "";
  const speaker = cell(3)?.value ?? "";
  const original = cell(4)?.value ?? "";
  const translation = cell(5)?.value ?? "";
  const dub = Boolean(cell(6)?.checked);
  const drama3Cell = cell(7);
  const drama3Text = drama3Cell ? drama3Cell.value : "";
  const updated = [null, start, end, speaker, original, translation, dub];
  if (drama3Cell) updated.push(drama3Text);
  app.newRows[n] = updated;
  dirtyInputEl = null;
  if (!start.trim() || !end.trim() || (!original.trim() && !translation.trim())) {
    setSaveIndicator("");
    return;
  }
  const session = app.session.id;
  pushUndo(app);
  enqueueSave(async (canRedraw) => {
    const data = await api.post("line/add", {
      session,
      rev: app.session.board.rev,
      lite: true,
      line: {
        start, end, speaker, original, translation, dub,
        ...(drama3Text.trim() ? {drama3_text: drama3Text} : {}),
      },
    });
    if (app.sessionId !== session) return;
    app.newRows.splice(n, 1);
    app.applyEditResponse(data, {focus: data.focus});
    app.tablePage = Math.floor((data.focus ?? app.focus) / TABLE_PAGE_SIZE);
    if (!canRedraw()) return;
    app.render();
  });
}

// Returns whether the edit was saved; a refusal is reported and leaves the page as it was.
async function edit(app, path, body, {recordUndo = true} = {}) {
  await flushPendingReviewEdits(app);
  if (recordUndo) pushUndo(app);
  try {
    // The revision names the lines these positions were drawn from; the server refuses stale ones.
    const data = await api.post(path, {session: app.session.id, rev: app.session.board.rev, lite: true, ...body});
    const applied = app.applyEditResponse(data, {focus: data.focus});
    if (data.status) toast(data.status.replace(/\*\*/g, ""));
    if (applied.patch === "line") {
      patchSingleLine(app, applied.index, {updateInspector: true, picksCleared: applied.picksCleared});
    } else {
      app.render();
    }
    return true;
  } catch (error) {
    if (recordUndo) {
      undoStack.pop();
      syncHistoryButtons();
    }
    toast(error.message, {error: true});
    // Show the lines as saved now, so a refused action can be retried on what is really there.
    await app.refresh();
    return false;
  }
}

async function applyHistoryStep(app, fromStack, toStack, label) {
  await flushPendingReviewEdits(app);
  const snap = fromStack.pop();
  if (!snap || !app.session) return;
  const current = snapshotSegments(app);
  if (current) toStack.push(current);
  const ok = await edit(app, "lines/restore", {segments: snap.segments, focus: snap.focus}, {recordUndo: false});
  if (ok) toast(label);
  else toStack.pop();
}

function visibleIndices(app) {
  const lines = app.session.board.lines;
  const indices = [];
  for (let i = 0; i < lines.length; i++) {
    if (visible(app, lines[i], i)) indices.push(i);
  }
  return indices;
}

function stepVisibleFocus(app, delta) {
  const shown = visibleIndices(app);
  if (!shown.length) return;
  const prevFocus = app.focus;
  const pos = shown.indexOf(app.focus);
  if (pos >= 0) {
    app.focus = shown[Math.min(Math.max(0, pos + delta), shown.length - 1)];
  } else {
    const next = delta > 0 ? shown.find((i) => i > app.focus) : [...shown].reverse().find((i) => i < app.focus);
    app.focus = next ?? (delta > 0 ? shown[0] : shown[shown.length - 1]);
  }
  if (app.table) {
    const targetPage = Math.floor(app.focus / TABLE_PAGE_SIZE);
    if (targetPage !== (app.tablePage || 0)) {
      app.tablePage = targetPage;
      const mainCol = document.querySelector("#screen .main-col");
      if (mainCol) mainCol.innerHTML = table(app);
    }
  }
  patchFocus(app, prevFocus, app.focus);
  document.querySelector(app.table ? `.lines-table tr[data-row="${app.focus}"]` : ".line-row.selected")?.scrollIntoView({block: "nearest"});
}

function lineNumbers(app) {
  return app.picks.size ? [...app.picks].sort((a, b) => a - b) : [app.focus];
}

function translateBody(app, picked) {
  const s = app.settings;
  const target = s.target_language || app.session.target_language;
  const same = target === app.boot.same;
  // A language change replaces every translation, even when some lines are picked.
  if (target !== app.session.target_language) picked = [];
  return {session: app.session.id, picked, target_language: target,
    translator: s.translator, gemini_model: s.gemini_model, api_key: app.apiKey, notes: s.notes,
    translation_context: s.translation_context, style: same && s.rewrite ? s.rewrite_style : s.style,
    rewrite: same && s.rewrite && !s.rewrite_by_hand, shorten_lines: s.shorten_lines, readings: s.readings};
}

function linesPromptBody(app, picked) {
  const mode = manualLinesMode(app);
  if (mode === "enhance") {
    return {
      ...translateBody(app, picked),
      picked,
      mode: "enhance",
      drama3_tags: true,
    };
  }
  return {
    ...translateBody(app, picked),
    mode,
    drama3_tags: Boolean(app.settings.manual_drama3_tags),
  };
}

function refineBody(app, picked) {
  const s = app.settings;
  const target = s.target_language || app.session.target_language;
  const same = target === app.boot.same;
  return {
    session: app.session.id,
    picked,
    target_language: target,
    gemini_model: s.gemini_model,
    api_key: app.apiKey,
    notes: s.notes,
    style: same && s.rewrite ? s.rewrite_style : s.style,
    shorten_lines: Boolean(s.shorten_lines),
    readings: Boolean(s.readings),
    drama3_tags: false,
  };
}

function enhanceBody(app, picked, targetOverride = "") {
  const s = app.settings;
  const targetLang = s.target_language || app.session.target_language;
  const same = targetLang === app.boot.same;
  return {
    session: app.session.id,
    picked,
    target: targetOverride || s.enhance_target || "drama3",
    gemini_model: s.gemini_model,
    api_key: app.apiKey,
    refine_translations: Boolean(s.enhance_refine),
    style: same && s.rewrite ? s.rewrite_style : s.style,
    notes: s.notes,
    shorten_lines: Boolean(s.shorten_lines),
    readings: Boolean(s.readings),
  };
}

function tableRows(app) {
  const rows = [];
  for (const tr of document.querySelectorAll(".lines-table tbody tr")) {
    const cell = (n) => tr.querySelector(`[data-cell="${n}"]`);
    const row = [tr.dataset.row !== undefined ? Number(tr.dataset.row) + 1 : null, cell(1).value, cell(2).value,
      cell(3).value, cell(4).value, cell(5).value, cell(6).checked];
    const drama3Cell = cell(7);
    if (drama3Cell && (tr.dataset.new !== undefined || drama3Cell.value !== drama3Cell.defaultValue)) {
      row.push(drama3Cell.value);
    }
    rows.push(row);
  }
  return rows;
}

function saveTable(app) {
  const rows = tableRows(app);
  const session = app.session.id;
  pushUndo(app);
  dirtyInputEl = null;
  enqueueSave(async (canRedraw) => {
    const data = await api.put("lines", {session, rows, lite: true});
    if (app.sessionId !== session) return;
    app.applyEditResponse(data);
    app.newRows = data.unfinished;
    if (data.status) toast(data.status.replace(/\*\*/g, ""));
    if (!canRedraw()) return;
    const next = document.activeElement?.closest(".lines-table [data-cell]");
    const row = next?.closest("tr").dataset;
    app.render();
    if (next) {
      const selector = row.row !== undefined ? `[data-row="${row.row}"]` : `[data-new="${row.new}"]`;
      document.querySelector(`.lines-table tr${selector} [data-cell="${next.dataset.cell}"]`)?.focus();
    }
  });
}

function mountReviewEnhancements(app) {
  bindReviewResizer();
  const kit = window.H3AudioKit;
  const langHint = (app.session?.target_language || "").toLowerCase().includes("chinese") ? "zh" : "en";
  const d3Bar = document.querySelector('[data-tagbar="drama3"]');
  const d3Text = document.getElementById("inspector-drama3");
  if (d3Bar && d3Text && kit?.renderDrama3TagBar) {
    const commitDrama3 = () => {
      dirtyInputEl = d3Text;
      editVersion++;
      saveLine(app, {drama3_text: d3Text.value});
    };
    kit.renderDrama3TagBar(d3Bar, {
      onInsert: (token) => {
        kit.insertAtCursor(d3Text, token, langHint);
        commitDrama3();
      },
      onWrap: (tag) => {
        kit.wrapAtCursor(d3Text, tag);
        commitDrama3();
      },
    });
  }
  const videoSlot = document.querySelector("[data-review-video-slot]");
  if (videoSlot) {
    const src = videoSlot.dataset.src || "";
    const startSec = Number(videoSlot.dataset.start) || 0;
    const endSec = Number(videoSlot.dataset.end) || 0;
    if (mountedReviewVideo.src !== src || !mountedReviewVideo.node) {
      if (mountedReviewVideo.node) {
        try { mountedReviewVideo.node.pause(); } catch (_) { /* ignore */ }
      }
      const vid = document.createElement("video");
      vid.setAttribute("data-review-video", "");
      vid.preload = "metadata";
      vid.playsInline = true;
      vid.muted = true;
      vid.src = src;
      vid.addEventListener("timeupdate", () => {
        const origAudio = document.querySelector('.inspector [data-player="original"]');
        const prevAudio = document.querySelector('.inspector [data-player="preview"]');
        const audioDriving = (origAudio && !origAudio.paused) || (prevAudio && !prevAudio.paused);
        if (!audioDriving && !vid.paused && mountedReviewVideo.end > mountedReviewVideo.start && vid.currentTime >= mountedReviewVideo.end) {
          vid.pause();
        }
      });
      mountedReviewVideo = {src, node: vid, start: startSec, end: endSec};
    } else {
      mountedReviewVideo.start = startSec;
      mountedReviewVideo.end = endSec;
    }
    const vid = mountedReviewVideo.node;
    vid.dataset.start = String(startSec);
    vid.dataset.end = String(endSec);
    videoSlot.replaceChildren(vid);
    const seek = () => {
      if (Math.abs(vid.currentTime - startSec) > 0.15) {
        try { vid.currentTime = startSec; } catch (_) { /* ignore */ }
      }
    };
    if (vid.readyState >= 1) seek();
    else vid.addEventListener("loadedmetadata", seek, {once: true});
  } else if (mountedReviewVideo.node) {
    try { mountedReviewVideo.node.pause(); } catch (_) { /* ignore */ }
  }
  bindInspectorAudioVideoSync(app, () => mountedReviewVideo.node);
  void mountWaveformStrip(app, {
    onCommitTrim: (fields) => saveLine(app, fields),
    onFocusLine: (nextIdx) => {
      queueDirtyReviewEdit(app);
      deferredSavePatch = null;
      const prev = app.focus;
      app.focus = nextIdx;
      patchFocus(app, prev, nextIdx);
    },
    onSeekTime: (sec) => {
      if (mountedReviewVideo.node && mountedReviewVideo.node.isConnected) {
        try { mountedReviewVideo.node.currentTime = Math.max(0, sec); } catch (_) { /* ignore */ }
      }
    },
  });
  if (app.autoPlayPreview) {
    app.autoPlayPreview = false;
    const player = document.querySelector('[data-player="preview"]');
    if (player && player.getAttribute("src")) {
      player.play().catch(() => {});
    }
  }
}

export function bindReview(app) {
  document.getElementById("screen").addEventListener("play", (event) => {
    if (event.target.matches(".dub-performance audio")) {
      for (const other of document.querySelectorAll(".inspector audio")) {
        if (other !== event.target && !other.paused) other.pause();
      }
    }
  }, true);
  window.H3AudioKit?.onLibraryChanged?.(async () => {
    if (app.sessionId && app.screen === "review") {
      try { await app.refresh({includePlayer: false}); } catch (_) { /* ignore */ }
    }
  });
  app.flushEdits = () => flushPendingReviewEdits(app);
  app.hasPendingInput = () => Boolean(dirtyInputEl && dirtyInputEl.isConnected);
  app.afterReview = mountReviewEnhancements;
  app.resetReviewHistory = () => {
    undoStack.length = 0;
    redoStack.length = 0;
    dirtyInputEl = null;
    deferredSavePatch = null;
    app.tablePage = 0;
    lastPickedIndex = null;
    if (mountedReviewVideo.node) {
      try { mountedReviewVideo.node.pause(); } catch (_) { /* ignore */ }
    }
    mountedReviewVideo = {src: "", node: null, start: 0, end: 0};
  };
  const screen = document.getElementById("screen");
  window.addEventListener("resize", () => {
    if (app.screen === "review") applyReviewWidth(reviewInspectorWidth, {save: false});
  });
  screen.addEventListener("click", (event) => {
    if (app.screen !== "review") return;
    const presetBtn = event.target.closest('button[data-action="review-width-preset"]');
    if (!presetBtn) return;
    const preset = presetBtn.dataset.widthPreset;
    const target = preset === "compact" ? 360 : preset === "wide" ? 640 : REVIEW_DEFAULT_WIDTH;
    applyReviewWidth(target, {save: true});
  });
  screen.addEventListener("pointerdown", () => {
    if (app.screen === "review") pointerDownOnScreen = true;
  });
  const releasePointer = () => {
    if (!pointerDownOnScreen) return;
    pointerDownOnScreen = false;
    if (deferredSavePatch && app.screen === "review" && !(dirtyInputEl && dirtyInputEl.isConnected)) {
      const patch = deferredSavePatch;
      deferredSavePatch = null;
      setTimeout(() => {
        if (app.screen === "review" && !pointerDownOnScreen && !(dirtyInputEl && dirtyInputEl.isConnected)) {
          if (patch.kind === "line") {
            patchSingleLine(app, patch.index, {updateInspector: true, timeChanged: patch.timeChanged});
          } else {
            app.render();
          }
        }
      }, 0);
    }
  };
  window.addEventListener("pointerup", releasePointer);
  window.addEventListener("pointercancel", releasePointer);
  screen.addEventListener("focusin", (event) => {
    if (app.screen !== "review") return;
    const field = event.target.dataset?.lineField;
    if (field === "translation" || field === "original") {
      lastSplitSelection = {field, pos: event.target.selectionStart};
    }
  });
  screen.addEventListener("select", (event) => {
    if (app.screen !== "review") return;
    const field = event.target.dataset?.lineField;
    if (field === "translation" || field === "original") {
      lastSplitSelection = {field, pos: event.target.selectionStart};
    }
  });
  screen.addEventListener("keyup", (event) => {
    if (app.screen !== "review") return;
    const field = event.target.dataset?.lineField;
    if (field === "translation" || field === "original") {
      lastSplitSelection = {field, pos: event.target.selectionStart};
    }
  });
  screen.addEventListener("click", async (event) => {
    if (app.screen !== "review" || !app.session) return;
    const fieldTarget = event.target.dataset?.lineField;
    if (fieldTarget === "translation" || fieldTarget === "original") {
      lastSplitSelection = {field: fieldTarget, pos: event.target.selectionStart};
    }
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const index = Number(target.dataset.line);
    if (action === "focus") {
      queueDirtyReviewEdit(app);
      deferredSavePatch = null;
      const prevFocus = app.focus;
      app.focus = index;
      const fromTimeline = target.classList.contains("block");
      let filterReset = false;
      if (fromTimeline && !app.table && !visible(app, app.session.board.lines[index], index)) {
        app.filter = "all";
        app.reviewSearch = "";
        filterReset = true;
      }
      if (filterReset) {
        app.render();
      } else {
        if (app.table) {
          const targetPage = Math.floor(index / TABLE_PAGE_SIZE);
          if (targetPage !== (app.tablePage || 0)) {
            app.tablePage = targetPage;
            const mainCol = screen.querySelector(".main-col");
            if (mainCol) mainCol.innerHTML = table(app);
          }
        }
        patchFocus(app, prevFocus, index);
      }
      if (fromTimeline) {
        const row = screen.querySelector(app.table ? `.lines-table tr[data-row="${index}"]` : ".line-row.selected");
        row?.scrollIntoView({block: "center", inline: "nearest"});
      }
    } else if (action === "timeline-zoom") {
      app.timelineSpan = Number(target.dataset.span) || 0;
      const tl = screen.querySelector(".timeline");
      if (tl) {
        tl.outerHTML = timeline(app);
        mountReviewEnhancements(app);
      } else {
        app.render();
      }
    } else if (action === "toggle-timeline") {
      app.timelineCollapsed = !app.timelineCollapsed;
      const tl = screen.querySelector(".timeline");
      if (tl) {
        tl.outerHTML = timeline(app);
        mountReviewEnhancements(app);
      } else {
        app.render();
      }
    } else if (action === "toggle-waveform") {
      app.waveformOpen = app.waveformOpen === false;
      const tl = screen.querySelector(".timeline");
      if (tl) {
        tl.outerHTML = timeline(app);
        mountReviewEnhancements(app);
      } else {
        app.render();
      }
    } else if (action === "toggle-cast") {
      app.castOpen = !app.castOpen;
      app.render();
    } else if (action === "review-audition-speaker") {
      const idx = Number(target.dataset.speaker);
      const audioEl = screen.querySelector(`[data-review-speaker-audio="${idx}"]`);
      const voiceSel = screen.querySelector(`[data-action="review-speaker-voice"][data-speaker="${idx}"]`);
      if (audioEl) {
        const chosenVoice = voiceSel?.value || "";
        const card = app.session.speakers?.cards?.[idx];
        const refTag = card?.upload?.file || (typeof card?.ref_line === "number" ? `ref${card.ref_line}` : "auto");
        const params = {session: app.session.id, speaker: idx, voice: chosenVoice};
        if (!chosenVoice) params.v = `${app.session.source?.version || "1"}:${refTag}`;
        const nextSrc = api.url("speaker-sample", params);
        audioEl.hidden = false;
        if (audioEl.dataset.src !== nextSrc) {
          audioEl.src = nextSrc;
          audioEl.dataset.src = nextSrc;
        }
        audioEl.currentTime = 0;
        audioEl.play().catch(() => {});
      }
    } else if (action === "pin-focus-ref") {
      const idx = Number(target.dataset.speaker);
      const card = app.session.speakers?.cards?.[idx];
      const nextRef = card && card.ref_line === app.focus ? null : app.focus;
      try {
        const data = await api.post("speaker/reference", {session: app.session.id, speaker: idx, ref_line: nextRef});
        app.setSession(data.session, {focus: app.focus, keepSettings: true});
        toast(nextRef === null ? "Restored automatic speaker reference." : `Pinned Line ${app.focus + 1} as speaker reference.`);
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "rename-speaker") {
      const fromSpk = target.dataset.fromSpeaker;
      const inputEl = screen.querySelector(`[data-rename-for="${CSS.escape(fromSpk)}"]`);
      const toSpk = inputEl?.value?.trim() || "";
      if (!toSpk) {
        toast("Enter a new speaker name (or choose an existing speaker to merge).", {error: true});
        inputEl?.focus();
        return;
      }
      await edit(app, "speaker/rename", {from_speaker: fromSpk, to_speaker: toSpk, focus: app.focus});
    } else if (action === "toggle-replace") {
      app.replaceOpen = !app.replaceOpen;
      app.render();
      if (app.replaceOpen) {
        screen.querySelector('[data-replace-input="find"]')?.focus();
      }
    } else if (action === "apply-replace") {
      const ok = await edit(app, "lines/replace", {
        find: app.replaceFind || "",
        replace: app.replaceWith ?? "",
        field: app.replaceField || "translation",
        case_sensitive: Boolean(app.replaceCase),
        picked_only: Boolean(app.replacePickedOnly && app.picks.size),
        picked: [...app.picks],
        focus: app.focus,
      });
      if (ok) app.render();
    } else if (action === "import-lines-file") {
      const menu = target.closest("details");
      if (menu) menu.open = false;
      app.pendingImportMode = target.dataset.importMode || "replace";
      screen.querySelector("[data-review-import-input]")?.click();
    } else if (action === "toggle-preview-context") {
      app.previewContext = !app.previewContext;
      replaceInspector(app, {restoreFocus: true});
    } else if (action === "nudge-time") {
      const line = app.session.board.lines[app.focus];
      if (!line) return;
      const field = target.dataset.field;
      const delta = Number(target.dataset.delta) || 0;
      if (field === "start") {
        const nextS = Math.max(0, Math.min(line.e - 0.06, line.s + delta));
        saveLine(app, {start: editTimeMs(nextS)});
      } else if (field === "end") {
        const nextE = Math.max(line.s + 0.06, line.e + delta);
        saveLine(app, {end: editTimeMs(nextE)});
      }
    } else if (action === "inspector-tab") {
      queueDirtyReviewEdit(app);
      deferredSavePatch = null;
      app.inspectorTab = target.dataset.tab === "enhance" ? "enhance" : "edit";
      replaceInspector(app, {restoreFocus: false});
    } else if (action === "toggle-video") {
      app.videoOpen = !app.videoOpen;
      replaceInspector(app, {restoreFocus: false});
    } else if (action === "play-video-span") {
      const origPlayer = screen.querySelector('.inspector [data-player="original"]');
      if (origPlayer) {
        if (!origPlayer.paused) {
          origPlayer.pause();
        } else {
          app.originalLine = app.focus;
          origPlayer.currentTime = 0;
          origPlayer.play().catch(() => {});
        }
      } else {
        const vid = screen.querySelector("[data-review-video]");
        if (vid) {
          vid.currentTime = Number(vid.dataset.start) || 0;
          vid.play().catch(() => {});
        }
      }
    } else if (action === "switch-tts-engine") {
      const order = (app.boot.tts_engines || []).map((e) => e.key);
      const engines = order.length ? order : ["drama3", "s2_pro", "zonos3_small"];
      const idx = engines.indexOf(app.settings.tts_engine || app.boot.default_tts_engine || "drama3");
      app.settings.tts_engine = engines[(idx + 1) % engines.length];
      app.saveSettings();
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "toggle-all-enhance") {
      app.showAllEnhance = !app.showAllEnhance;
      replaceInspector(app, {restoreFocus: false});
    } else if (action === "undo") {
      await applyHistoryStep(app, undoStack, redoStack, "Undid line change.");
    } else if (action === "redo") {
      await applyHistoryStep(app, redoStack, undoStack, "Redid line change.");
    } else if (action === "pick") {
      const changed = [];
      if (event.shiftKey && lastPickedIndex !== null && lastPickedIndex !== index) {
        const shown = visibleIndices(app);
        const a = shown.indexOf(lastPickedIndex);
        const b = shown.indexOf(index);
        if (a >= 0 && b >= 0) {
          const [lo, hi] = a < b ? [a, b] : [b, a];
          for (let k = lo; k <= hi; k++) {
            if (target.checked) app.picks.add(shown[k]); else app.picks.delete(shown[k]);
            changed.push(shown[k]);
          }
        } else {
          if (target.checked) app.picks.add(index); else app.picks.delete(index);
          changed.push(index);
        }
      } else {
        if (target.checked) app.picks.add(index); else app.picks.delete(index);
        changed.push(index);
      }
      lastPickedIndex = index;
      patchPicks(app, changed);
    } else if (action === "pick-all") {
      const shown = visibleIndices(app);
      if (target.checked) shown.forEach((i) => app.picks.add(i)); else shown.forEach((i) => app.picks.delete(i));
      patchPicks(app, shown);
    } else if (action === "clear-picks") {
      const prevPicks = [...app.picks];
      const hadCombine = app.mergeGroups.length > 0 || app.filter === "combine";
      app.picks.clear();
      app.mergeGroups = [];
      if (app.filter === "combine") app.filter = "all";
      if (hadCombine) app.render();
      else patchPicks(app, prevPicks);
    } else if (action === "combine-context") {
      app.settings.combine_context = target.checked;
      app.saveSettings();
      app.settingsChanged?.({immediate: true});
    } else if (action === "detect-combine") {
      app.detecting = true;
      app.render();
      try {
        const data = await api.post("combine-suggestions", {session: app.session.id,
          context: app.settings.combine_context, api_key: app.apiKey});
        app.mergeGroups = data.groups;
        app.mergeRelabel = data.context;
        app.picks = new Set(data.groups.flat());
        if (data.groups.length) app.filter = "combine";
        toast(data.groups.length ? `${data.status} Untick any to keep apart, then Combine.` : data.status);
      } catch (error) {
        toast(error.message, {error: true});
      } finally {
        app.detecting = false;
        app.render();
      }
    } else if (action === "merge-groups") {
      const {groups, relabel} = combinePlan(app);
      // The picks and groups are cleared only once the lines are combined, so a refusal keeps them.
      if (await edit(app, "line/merge-groups", {groups, relabel})) {
        app.picks.clear();
        app.mergeGroups = [];
        if (app.filter === "combine") app.filter = "all";
        app.render();
      }
    } else if (action === "check-translations") {
      app.checking = true;
      app.render();
      try {
        const data = await api.post("check-translations", {session: app.session.id, picked: [...app.picks], api_key: app.apiKey});
        app.setSession(data.session);
        toast(data.status);
      } catch (error) {
        toast(error.message, {error: true});
      } finally {
        app.checking = false;
        app.render();
      }
    } else if (action === "filter") {
      app.filter = target.dataset.filter;
      app.render();
    } else if (action === "triage-filter") {
      app.filter = target.dataset.triage || "all";
      app.render();
    } else if (action === "dub") {
      edit(app, "line/dub", {line: index, dub: target.getAttribute("aria-checked") !== "true"});
    } else if (action === "step") {
      queueDirtyReviewEdit(app);
      deferredSavePatch = null;
      stepVisibleFocus(app, Number(target.dataset.step));
    } else if (action === "revert") {
      saveLine(app, {translation: app.session.board.lines[app.focus].source});
    } else if (action === "listen") {
      const prevFocus = app.focus;
      app.originalLine = lineNumbers(app)[0];
      app.focus = app.originalLine;
      if (prevFocus !== app.focus) patchFocus(app, prevFocus, app.focus);
      document.querySelector('[data-player="original"]')?.play().catch(() => {});
    } else if (action === "use-take") {
      const session = app.session.id;
      const line = app.focus;
      try {
        await app.flushEdits();
        const data = await api.post("line-take", {session, line, id: target.dataset.id});
        if (app.session?.id !== session) return;
        app.previewRun = null;
        app.setSession(data.session, {focus: line, keepSettings: true});
        app.render();
        const history = document.querySelector(".dub-auditions");
        if (history) history.open = true;
        toast("Take selected. Generate the dub to apply it to the output.");
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "preview" || action === "take") {
      const s = app.settings;
      const targetLine = lineNumbers(app)[0];
      app.previewRun = null;
      app.previewLine = targetLine;
      app.startRun("preview", {session: app.session.id, line: targetLine, fresh: action === "take",
        ...(action === "take" ? {lines: lineNumbers(app)} : {}),
        voice_mode: s.voice_mode, preset: s.preset, timing: s.timing, max_speed: s.max_speed,
        parallel: s.parallel, speech_takes: Number(s.speech_takes || 1), tts_engine: s.tts_engine || app.boot.default_tts_engine || "drama3",
        denoise_references: !!s.denoise_references});
    } else if (action === "translate") {
      app.startRun("translate", translateBody(app, [...app.picks]));
    } else if (action === "fill") {
      app.startRun("translate", translateBody(app, []));
    } else if (action === "shorten-all") {
      app.startRun("shorten", refineBody(app, []));
    } else if (action === "shorten-picked") {
      app.startRun("shorten", refineBody(app, [...app.picks]));
    } else if (action === "shorten-line") {
      app.startRun("shorten", refineBody(app, lineNumbers(app)));
    } else if (action === "refine-all" || action === "refine-picked") {
      app.startRun("refine", refineBody(app, [...app.picks]));
    } else if (action === "refine-line") {
      app.startRun("refine", refineBody(app, lineNumbers(app)));
    } else if (action === "enhance-all" || action === "enhance-picked") {
      app.startRun("enhance", enhanceBody(app, [...app.picks]));
    } else if (action === "enhance-line") {
      app.startRun("enhance", enhanceBody(app, lineNumbers(app), target.dataset.target || ""));
    } else if (action === "clear-enhance") {
      if (target.dataset.field === "drama3") saveLine(app, {drama3_text: ""});
    } else if (action === "interrupt") {
      try {
        toast((await api.post("interrupt", {kind: "lines", session: app.session.id})).message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "copy-lines-prompt") {
      try {
        const data = await api.post("lines-prompt", linesPromptBody(app, [...app.picks]));
        app.linesRequest = data.request;
        toast(await copyText(data.prompt) ? data.status : "Copy failed.");
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "apply-lines-reply") {
      if (!app.linesRequest) {
        toast("Copy the prompt for these lines first.", {error: true});
        return;
      }
      try {
        const data = await api.post("lines-reply", {session: app.session.id, request: app.linesRequest,
          reply: app.linesReply || ""});
        app.setSession(data.session);
        app.linesReply = "";
        toast(data.status.replace(/\*\*/g, ""));
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "merge-lines") {
      const {groups} = combinePlan(app);
      const picked = groups.length === 1 ? groups[0] : [...app.picks].sort((a, b) => a - b);
      if (await edit(app, "line/merge", {picked, relabel: true})) {
        app.picks.clear();
        app.mergeGroups = [];
        app.render();
      }
    } else if (action === "combine-next") {
      const lines = app.session.board.lines;
      if (app.focus >= 0 && app.focus < lines.length - 1) {
        if (await edit(app, "line/merge", {picked: [app.focus, app.focus + 1], relabel: true})) {
          app.picks.clear();
          app.mergeGroups = [];
          app.render();
        }
      }
    } else if (action === "add-line") {
      edit(app, "line/add", {focus: app.focus});
    } else if (action === "split-line") {
      await flushPendingReviewEdits(app);
      const body = {focus: app.focus};
      if (lastSplitSelection.field === "translation" && typeof lastSplitSelection.pos === "number") {
        body.translation_split = lastSplitSelection.pos;
      } else if (lastSplitSelection.field === "original" && typeof lastSplitSelection.pos === "number") {
        body.original_split = lastSplitSelection.pos;
      }
      await edit(app, "line/split", body);
    } else if (action === "delete-line") {
      const ok = await (app.confirmAction?.({
        title: `Delete line ${app.focus + 1}?`,
        message: "You can undo this deletion anytime with Undo (Ctrl+Z).",
        confirmLabel: "Delete line",
        danger: true,
      }) ?? Promise.resolve(confirm(`Delete line ${app.focus + 1}?`)));
      if (ok) edit(app, "line/delete", {focus: app.focus});
    } else if (action === "table-open") {
      await flushPendingReviewEdits(app);
      app.table = true;
      app.tablePage = Math.floor((app.focus || 0) / TABLE_PAGE_SIZE);
      const mainCol = screen.querySelector(".main-col");
      const readinessEl = screen.querySelector(".readiness");
      if (mainCol && readinessEl) {
        readinessEl.outerHTML = readiness(app);
        mainCol.innerHTML = table(app);
      } else {
        app.render();
      }
    } else if (action === "table-close") {
      const hasTypedNew = (app.newRows || []).some((row) => row && (row[1] || row[2] || row[4] || row[5]));
      if (hasTypedNew && !(await (app.confirmAction?.({
        title: "Discard unfinished rows?",
        message: "New rows without a Start, End, and text have not been saved yet.",
        confirmLabel: "Discard rows",
        danger: true,
      }) ?? Promise.resolve(window.confirm("Discard unfinished new table rows?"))))) return;
      await flushPendingReviewEdits(app);
      app.table = false;
      app.newRows = [];
      const mainCol = screen.querySelector(".main-col");
      const readinessEl = screen.querySelector(".readiness");
      if (mainCol && readinessEl) {
        readinessEl.outerHTML = readiness(app);
        mainCol.innerHTML = board(app);
      } else {
        app.render();
      }
    } else if (action === "table-page") {
      await flushPendingReviewEdits(app);
      app.tablePage = Math.max(0, Number(target.dataset.page) || 0);
      const mainCol = screen.querySelector(".main-col");
      if (mainCol) mainCol.innerHTML = table(app);
      else app.render();
    } else if (action === "table-add") {
      app.newRows = [...(app.newRows || []), [null, "", "", app.session.board.lines.at(-1)?.speakerId || "speaker1", "", "", true]];
      const mainCol = screen.querySelector(".main-col");
      if (mainCol) mainCol.innerHTML = table(app);
      else app.render();
      const addedRow = screen.querySelector(`.lines-table tr[data-new="${app.newRows.length - 1}"] [data-cell="1"]`);
      addedRow?.scrollIntoView({block: "nearest"});
      addedRow?.focus();
    } else if (action === "browse-line-voice") {
      window.H3AudioKit?.openVoicePickerModal?.({
        callerLabel: "Dubbing line",
        onSelect: (voice) => {
          if (!voice?.key) return;
          const label = voice.group && voice.group !== "Global" ? `${voice.group} / ${voice.name}` : (voice.name || voice.key);
          if (Array.isArray(app.session?.voices) && !app.session.voices.some(([, k]) => k === voice.key)) {
            app.session.voices = [...app.session.voices, [label, voice.key]];
          }
          saveLine(app, {voice: {kind: "library", key: voice.key, label}});
        },
        onDesignNew: () => window.H3PageCommon?.openStudio?.("audio"),
      });
    } else if (action === "upload-line-voice") {
      screen.querySelector(".inspector [data-line-voice-file]")?.click();
    } else if (action === "clear-line-voice") {
      saveLine(app, {voice: null});
    } else if (action === "audition-line-voice") {
      const audioEl = screen.querySelector(".inspector [data-line-voice-audio]");
      const line = app.session.board.lines[app.focus];
      if (audioEl && line?.voice) {
        const ver = line.voice.kind === "upload" ? line.voice.file : line.voice.key;
        const nextSrc = api.url("line-voice", {session: app.session.id, line: app.focus, v: ver || "1"});
        audioEl.hidden = false;
        if (audioEl.dataset.src !== nextSrc) {
          audioEl.src = nextSrc;
          audioEl.dataset.src = nextSrc;
        }
        audioEl.currentTime = 0;
        audioEl.play().catch(() => {});
      }
    } else if (action === "to-dub") {
      app.go("dub");
    }
  });
  screen.addEventListener("change", async (event) => {
    if (app.screen !== "review" || !app.session) return;
    if (event.target.matches("[data-review-import-input]")) {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      await flushPendingReviewEdits(app);
      pushUndo(app);
      try {
        const form = new FormData();
        form.append("file", file, file.name);
        form.append("session", app.session.id);
        form.append("mode", app.pendingImportMode || "replace");
        form.append("rev", app.session.board.rev || "");
        form.append("lite", "true");
        const data = await api.post("lines/import", form);
        app.applyEditResponse(data, {focus: data.focus ?? 0});
        toast(data.status || `Imported ${file.name}.`);
        app.render();
      } catch (error) {
        undoStack.pop();
        syncHistoryButtons();
        toast(error.message, {error: true});
      }
      return;
    }
    if (event.target.matches('[data-action="bulk-assign-speaker"]')) {
      let chosen = event.target.value;
      event.target.value = "";
      if (!chosen) return;
      if (chosen === "__new__") {
        const typed = await (app.promptText?.({
          title: "Assign new speaker",
          label: `Speaker name for ${app.picks.size} picked line(s)`,
          placeholder: "e.g. Narrator",
        }) ?? Promise.resolve(window.prompt("New speaker name:")?.trim()));
        if (!typed) return;
        chosen = typed;
      }
      await edit(app, "lines/assign-speaker", {picked: [...app.picks], speaker: chosen, focus: app.focus});
      return;
    }
    if (event.target.matches('[data-action="review-speaker-voice"]')) {
      const idx = Number(event.target.dataset.speaker);
      const voice = event.target.value;
      const volume = app.session.speakers?.cards?.[idx]?.volume ?? 100;
      try {
        const data = await api.post("speaker", {session: app.session.id, index: idx, voice, volume});
        app.setSession(data.session, {focus: app.focus, keepSettings: true});
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
      return;
    }
    if (event.target.matches('[data-replace-input="field"], [data-replace-input="case"], [data-replace-input="picked"]')) {
      const kind = event.target.dataset.replaceInput;
      if (kind === "field") app.replaceField = event.target.value;
      else if (kind === "case") app.replaceCase = event.target.checked;
      else if (kind === "picked") app.replacePickedOnly = event.target.checked;
      const drawer = screen.querySelector("[data-replace-drawer]");
      if (drawer) drawer.outerHTML = renderReplaceDrawer(app);
      return;
    }
    if (event.target.matches("[data-line-voice-file]")) {
      const file = event.target.files?.[0];
      if (file) {
        uploadLineVoice(app, file).finally(() => { event.target.value = ""; });
      }
      return;
    }
    if (event.target.matches('[data-action="line-voice-select"]')) {
      const val = event.target.value;
      if (!val) {
        saveLine(app, {voice: null});
      } else if (val !== "__upload__") {
        const label = event.target.selectedOptions?.[0]?.textContent || val;
        saveLine(app, {voice: {kind: "library", key: val, label}});
      }
      return;
    }
    if (event.target.matches("[data-line-voice-transcript]")) {
      const box = document.querySelector("[data-inspector]");
      const idx = box ? Number(box.dataset.inspector) : app.focus;
      const curVoice = app.session.board.lines[idx]?.voice;
      if (curVoice?.kind === "upload") {
        saveLine(app, {voice: {...curVoice, transcript: event.target.value.trim()}});
      }
      return;
    }
    const field = event.target.dataset.lineField;
    if (field) {
      saveLine(app, {[field]: event.target.value});
    } else if (event.target.matches(".lines-table [data-cell]")) {
      const tr = event.target.closest("tr");
      if (tr?.dataset.row !== undefined) {
        const fields = cellFieldEdit(event.target);
        if (fields) saveTableRow(app, tr, fields);
      } else if (tr?.dataset.new !== undefined) {
        saveNewTableRow(app, tr);
      } else {
        saveTable(app);
      }
    }
  });
  screen.addEventListener("keydown", async (event) => {
    if (app.screen !== "review" || !app.session) return;
    const isMod = event.ctrlKey || event.metaKey;
    const inEditor = event.target.matches("input, textarea, select");
    if (isMod && !inEditor && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) await applyHistoryStep(app, redoStack, undoStack, "Redid line change.");
      else await applyHistoryStep(app, undoStack, redoStack, "Undid line change.");
      return;
    }
    if (isMod && !inEditor && event.key.toLowerCase() === "y") {
      event.preventDefault();
      await applyHistoryStep(app, redoStack, undoStack, "Redid line change.");
      return;
    }
    if (event.altKey && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const activeField = event.target.dataset?.lineField;
      queueDirtyReviewEdit(app);
      deferredSavePatch = null;
      stepVisibleFocus(app, event.key === "ArrowDown" ? 1 : -1);
      if (activeField) document.querySelector(`[data-line-field="${activeField}"]`)?.focus();
      return;
    }
    if (isMod && !event.altKey && event.key.toLowerCase() === "f") {
      const searchEl = screen.querySelector("[data-review-search]");
      if (searchEl) {
        event.preventDefault();
        searchEl.focus();
        searchEl.select();
        return;
      }
    }
    if (isMod && !event.altKey && event.key.toLowerCase() === "h") {
      event.preventDefault();
      if (!app.replaceOpen) {
        app.replaceOpen = true;
        app.render();
      }
      screen.querySelector('[data-replace-input="find"]')?.focus();
      return;
    }
    if (!inEditor && !isMod && !event.altKey && event.key === " ") {
      const onInteractive = event.target.matches("button, a, summary, [role='switch'], [role='tab']");
      if (!onInteractive) {
        event.preventDefault();
        const prevAudio = document.querySelector('.inspector [data-player="preview"]');
        const origAudio = document.querySelector('.inspector [data-player="original"]');
        if (prevAudio && !prevAudio.paused) prevAudio.pause();
        else if (origAudio && !origAudio.paused) origAudio.pause();
        else if (origAudio) origAudio.play().catch(() => {});
        return;
      }
    }
    if (event.altKey && event.key.toLowerCase() === "n" && app.boot.gpu) {
      event.preventDefault();
      document.querySelector('.inspector [data-action="take"]')?.click();
      return;
    }
    if (event.altKey && event.key.toLowerCase() === "d") {
      event.preventDefault();
      document.querySelector(`.inspector [data-action="dub"][data-line="${app.focus}"]`)?.click();
      return;
    }
    if (event.altKey && event.key.toLowerCase() === "p" && app.boot.gpu) {
      event.preventDefault();
      document.querySelector('.inspector [data-action="preview"]')?.click();
      return;
    }
    if (event.altKey && event.key.toLowerCase() === "o") {
      event.preventDefault();
      document.querySelector('.inspector [data-action="listen"]')?.click();
      return;
    }
    const field = event.target.dataset?.lineField;
    if (isMod && event.key === "Enter" && field) {
      event.preventDefault();
      saveLine(app, {[field]: event.target.value});
      deferredSavePatch = null;
      stepVisibleFocus(app, 1);
      (document.querySelector(`[data-line-field="${field}"]`)
        || document.querySelector('[data-line-field="translation"]'))?.focus();
      return;
    }
    if (event.key === "Enter" && (field === "start" || field === "end")) {
      event.preventDefault();
      saveLine(app, {[field]: event.target.value});
    }
  });
  screen.addEventListener("toggle", (event) => {
    if (event.target.matches?.("[data-manual-lines]")) {
      app.manualLinesOpen = Boolean(event.target.open);
    }
  }, true);
  screen.addEventListener("input", (event) => {
    if (event.target.matches("[data-review-search]")) {
      app.reviewSearch = event.target.value;
      const listEl = screen.querySelector(".board .line-list");
      if (listEl && !app.table) {
        const lines = app.session.board.lines;
        const same = app.session.same;
        const groupMap = buildGroupMap(app);
        const shown = [];
        for (let i = 0; i < lines.length; i++) {
          if (visible(app, lines[i], i)) shown.push([lines[i], i]);
        }
        listEl.innerHTML = shown.length
          ? shown.map(([ln, i]) => renderLineRow(app, ln, i, same, groupMap.has(i) ? groupMap.get(i) : null)).join("")
          : '<p class="empty muted">No line matches this search or filter.</p>';
        let countEl = screen.querySelector("[data-review-search-count]");
        const hasSearch = Boolean(String(app.reviewSearch || "").trim());
        if (hasSearch) {
          if (!countEl) {
            countEl = document.createElement("span");
            countEl.className = "mono small muted";
            countEl.setAttribute("data-review-search-count", "");
            event.target.after(countEl);
          }
          countEl.textContent = `${shown.length}/${lines.length}`;
        } else if (countEl) {
          countEl.remove();
        }
      }
      return;
    }
    if (event.target.matches("[data-replace-input]")) {
      const kind = event.target.dataset.replaceInput;
      if (kind === "find") app.replaceFind = event.target.value;
      else if (kind === "with") app.replaceWith = event.target.value;
      const {matches, lines} = countReplaceMatches(app);
      const countEl = screen.querySelector("[data-replace-count]");
      if (countEl) countEl.textContent = app.replaceFind ? `${matches} in ${plural(lines, "line")}` : "";
      const btn = screen.querySelector('[data-action="apply-replace"]');
      if (btn) btn.disabled = matches === 0;
      return;
    }
    if (event.target.matches("[data-line-field], [data-cell], [data-line-voice-transcript]")) {
      dirtyInputEl = event.target;
      editVersion++;
      setSaveIndicator("Edited");
    }
    if (app.screen === "review" && event.target.dataset.action === "lines-reply") app.linesReply = event.target.value;
  });
}

export const reviewRanges = ranges;
