// Step 2, Review lines: the board, a timeline per speaker, the inspector and the line actions.
// Edits save as soon as a field is left; the server answers with the session as saved.

import {api} from "./api.js";
import {clock, copyText, esc, icon, plural, promptOptions, ranges, rich, seg, toast} from "./ui.js";

const TONES = ["#c92a2a", "#1864ab", "#2b8a3e", "#6741d9", "#d9480f", "#9c36b5", "#c2255c", "#a07800"];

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
    r.drama3_enhanced ? `${r.drama3_enhanced} Drama 3 enhanced` : "",
    r.breeze_enhanced ? `${r.breeze_enhanced} Breeze-TTS-2 enhanced` : "",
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
    {key: "drama3", label: "Drama 3"},
    {key: "breeze_tts2", label: "Breeze-TTS-2"},
    {key: "both", label: "Drama 3 + Breeze-TTS-2"},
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
        ${lines.some((line) => line.translation && line.dub) ? `
          <button type="button" class="btn btn-small" data-action="refine-all" data-busy="lines"
            title="Refine existing ${same ? "rewrites" : "translations"} with the configured LLM for natural spoken dubbing, accuracy, and timing. Uses picked lines, or every voiced line.">Refine${app.picks.size ? ` (${app.picks.size})` : same ? " rewrites" : " translations"}</button>
          <span class="combine-tools enhance-tools">
            <button type="button" class="btn btn-small" data-action="enhance-all" data-busy="lines"
              title="Optional step: auto-enhance plain translations with audio tags and emotion cues, or translate Drama 3 tags to Breeze-TTS-2.${app.settings.enhance_refine ? ` Also refines ${same ? "rewrites" : "translations"}.` : ""} Uses picked lines, or every voiced line.">${icon("sparkle", 14)} Enhance${app.picks.size ? ` (${app.picks.size})` : " lines"}</button>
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
        <div class="seg" role="group" aria-label="View mode">
          <button type="button" data-action="table-close" aria-pressed="${!app.table}">Board</button>
          <button type="button" data-action="table-open" aria-pressed="${!!app.table}">Table</button>
        </div>
        <button type="button" class="btn btn-small btn-primary" data-action="to-dub">Next: dub ${icon("arrow", 15)}</button>
      </div>
    </section>`;
}

function timeline(app) {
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
  const winDur = Math.max(0.5, winEnd - winStart);
  const ticks = 5;
  const hasOverlap = (line, idx) => board.lines.some((other, j) => j !== idx && other.s < line.e - 0.02 && other.e > line.s + 0.02);
  const collapsed = !!app.timelineCollapsed;
  return `
    <section class="card timeline" aria-label="Speaker timeline">
      <div class="timeline-head">
        <button type="button" class="timeline-toggle" data-action="toggle-timeline" aria-expanded="${!collapsed}">
          ${icon("chevron", 14)}<span>Speaker timeline</span>
        </button>
        <span class="muted small">Click a block to jump. Striped = needs attention · amber = overlap · faded = original ${app.session.same ? "audio" : "voice"}.</span>
        <span class="spacer"></span>
        ${!collapsed && fullDuration > 20 ? `<div class="seg seg-tiny" role="group" aria-label="Timeline zoom">
          ${[[0, "All"], [120, "±60s"], [30, "±15s"]].map(([val, lbl]) => `
            <button type="button" data-action="timeline-zoom" data-span="${val}" aria-pressed="${span === val}">${lbl}</button>`).join("")}
        </div>` : ""}
        ${focused ? `<span class="mono muted">Line ${app.focus + 1} · ${clock(focused.s)} – ${clock(focused.e)}</span>` : ""}</div>
      ${collapsed ? "" : `<div class="lane-grid">
        <span></span>
        <div class="ticks mono">${Array.from({length: ticks}, (_, i) => `<span>${clock(winStart + winDur * i / (ticks - 1), false)}</span>`).join("")}</div>
        ${board.speakers.map((speaker) => `
          <span class="lane-name"><span class="swatch" style="background:${TONES[speaker.tone]}"></span>${esc(speaker.label)}</span>
          <div class="lane">${board.lines.map((line, index) => {
            if (line.speaker !== speaker.k || line.e < winStart || line.s > winEnd) return "";
            const clampedStart = Math.max(winStart, line.s);
            const clampedEnd = Math.min(winEnd, line.e);
            const leftPct = (clampedStart - winStart) / winDur * 100;
            const widthPct = Math.max(0.35, (clampedEnd - clampedStart) / winDur * 100);
            const overlapped = hasOverlap(line, index);
            const label = `Line ${index + 1} (${speaker.label}, ${clock(line.s)}–${clock(line.e)})${overlapped ? " · overlaps another line" : ""}`;
            return `<button type="button" class="block ${needsAttention(line) ? "stripe" : ""} ${line.dub ? "" : "faded"} ${overlapped ? "overlap" : ""} ${index === app.focus ? "focused" : ""}"
              style="left:${leftPct}%;width:${widthPct}%;background-color:${TONES[speaker.tone]}"
              title="${esc(label)}" aria-pressed="${index === app.focus}"
              data-action="focus" data-line="${index}" aria-label="${esc(label)}"></button>`;
          }).join("")}
          </div>`).join("")}
        ${focused && focused.s >= winStart && focused.s <= winEnd ? `<span></span><div class="playhead-track" aria-hidden="true"><span class="playhead" style="left:${(focused.s - winStart) / winDur * 100}%"></span></div>` : ""}
      </div>`}
    </section>`;
}

// The detected group (its position in app.mergeGroups) a line belongs to, or null.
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

function board(app) {
  const lines = app.session.board.lines;
  const same = app.session.same;
  const picks = [...app.picks];
  const shown = lines.map((line, index) => [line, index]).filter(([line, index]) => visible(app, line, index));
  return `
    <section class="card board" aria-label="Lines">
      <div class="board-head">
        <div class="seg" role="group" aria-label="Show">${filters(app).map(([key, label]) => `
          <button type="button" data-action="filter" data-filter="${esc(key)}" aria-pressed="${app.filter === key}">${esc(label)}</button>`).join("")}</div>
        <span class="spacer"></span>
        <div class="row align-center">
          <button type="button" class="btn btn-small" data-action="undo" ${canUndo(app) ? "" : "disabled"} title="Undo line change (Ctrl+Z)">${icon("undo", 14)} Undo</button>
          <button type="button" class="btn btn-small" data-action="redo" ${canRedo(app) ? "" : "disabled"} title="Redo line change (Ctrl+Shift+Z)">${icon("redo", 14)} Redo</button>
        </div>
      </div>
      ${picks.length ? `
        <div class="picks-bar">
          <strong>${picks.length} picked</strong>
          <span class="muted small">Line actions use these; Listen and Preview play the first.</span>
          <span class="spacer"></span>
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
          <button type="button" class="btn btn-small" data-action="refine-picked" data-busy="lines"
            title="Refine picked ${same ? "rewrites" : "translations"} with the configured LLM">Refine ${same ? "rewrites" : "translations"}</button>
          <span class="combine-tools enhance-tools">
            <button type="button" class="btn btn-small" data-action="enhance-picked" data-busy="lines"
              title="Auto-enhance picked lines or translate Drama 3 format to Breeze-TTS-2">${icon("sparkle", 14)} Enhance</button>
            <select class="enhance-select" data-setting="enhance_target" aria-label="Enhance picked lines target">${enhanceTargetOptions(app)}</select>
            <label class="check small enhance-refine-check" title="Optional: also refine picked ${same ? "rewrites" : "translations"} while enhancing.">
              <input type="checkbox" data-setting="enhance_refine" data-redraw ${app.settings.enhance_refine ? "checked" : ""}> Refine</label>
          </span>
          ${app.boot.gpu ? '<button type="button" class="btn btn-small" data-action="take" data-busy="lines">New takes</button>' : ""}
          <button type="button" class="btn btn-small" data-action="copy-lines-prompt">${manualCopyLabel(app)}</button>
          <button type="button" class="btn btn-small" data-action="clear-picks">Clear</button>
        </div>` : ""}
      <div class="line-row head">
        <span><input type="checkbox" data-action="pick-all" aria-label="Pick every shown line" ${shown.length && shown.every(([, i]) => app.picks.has(i)) ? "checked" : ""}></span>
        <span>#</span><span>Time</span><span>${same ? "What was said → new text" : `Original → ${esc(app.session.target_language || "translation")}`}</span><span>Fit</span><span>Status</span><span>Dub</span>
      </div>
      <div class="line-list">${shown.length ? shown.map(([line, index]) => {
        const flag = flagOf(line, same);
        const group = groupOf(app, index);
        return `
        <div class="line-row ${index === app.focus ? "selected" : ""} ${app.picks.has(index) ? "picked" : ""} ${group !== null ? `combine-group combine-${group % 2}` : ""}">
          <span><input type="checkbox" data-action="pick" data-line="${index}" ${app.picks.has(index) ? "checked" : ""} aria-label="Pick line ${index + 1}"></span>
          <span class="mono muted">${index + 1}</span>
          <span class="mono muted small">${clock(line.s)}<br>${(line.e - line.s).toFixed(1)} s</span>
          <button type="button" class="line-text" data-action="focus" data-line="${index}" aria-label="Edit line ${index + 1}">
            <span class="line-meta"><span class="speaker" style="color:${TONES[line.tone]}">${esc(line.label)}</span>
              <span class="mobile-meta mono muted small">#${index + 1} · ${clock(line.s)}${flag ? ` · ${esc(flag[0])}` : ""}</span>
              <span class="muted small ellipsis">${esc(line.source)}</span></span>
            <span class="line-new ${line.translation ? (line.dub ? "" : "muted") : "missing"}">${esc(line.translation || (same ? "No new text" : "Not translated yet"))}</span>
            ${(line.drama3_text || line.breeze_text || line.breeze_instructions) ? `
              <span class="enhance-row-meta">
                ${line.drama3_text ? `<span class="chip chip-quiet" title="${esc(line.drama3_text)}">Drama 3</span>` : ""}
                ${(line.breeze_text || line.breeze_instructions) ? `<span class="chip chip-quiet" title="${esc([line.breeze_instructions, line.breeze_text].filter(Boolean).join(" · "))}">Breeze-TTS-2</span>` : ""}
                <span class="muted small ellipsis">${esc(
                  (app.settings.tts_engine === "breeze_tts2" && (line.breeze_text || line.breeze_instructions))
                    ? [line.breeze_instructions && `[${line.breeze_instructions}]`, line.breeze_text].filter(Boolean).join(" ")
                    : (line.drama3_text || [line.breeze_instructions && `[${line.breeze_instructions}]`, line.breeze_text].filter(Boolean).join(" "))
                )}</span>
              </span>` : ""}
            ${line.problem ? `<span class="small fail-text">${esc(line.problem)}</span>` : ""}
            ${line.check ? `<span class="small warn-text">${esc(line.check)}</span>` : ""}
          </button>
          ${fitCell(line)}
          <span class="status-cell">${flag ? `<span class="flag ${flag[1]}">${flag[0]}</span>` : ""}${group !== null ? '<span class="flag flag-info">To combine</span>' : ""}</span>
          <button type="button" class="switch" role="switch" aria-checked="${line.dub}" aria-label="Dub line ${index + 1}"
            data-action="dub" data-line="${index}"></button>
        </div>`;
      }).join("") : '<p class="empty muted">No line matches this filter.</p>'}</div>
    </section>`;
}

function table(app) {
  const same = app.session.same;
  const showDrama3 = app.session.board.lines.some((line) => line.drama3_text);
  return `
    <section class="card board" aria-label="Every line as a table">
      <div class="card-head"><h2>Edit as a table</h2>
        <span class="muted small">Changes save as you leave a cell. A new row saves once it has a start, an end and text.</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-small" data-action="table-add">Add row</button>
        <button type="button" class="btn btn-small" data-action="table-close">Back to the board</button></div>
      <div class="table-wrap"><table class="lines-table">
        <thead><tr><th>#</th><th>Start</th><th>End</th><th>Speaker</th><th>${same ? "What was said" : "Original"}</th>
          <th>${same ? "New text" : "Translation"}</th>${showDrama3 ? "<th>Drama 3 enhanced</th>" : ""}<th>Dub</th></tr></thead>
        <tbody>${app.session.board.lines.map((line, index) => `
          <tr data-row="${index}">
            <td class="mono">${index + 1}</td>
            <td><input class="mono" data-cell="1" value="${esc(editTime(line.s))}" aria-label="Start of line ${index + 1}"></td>
            <td><input class="mono" data-cell="2" value="${esc(editTime(line.e))}" aria-label="End of line ${index + 1}"></td>
            <td><input data-cell="3" value="${esc(line.speakerId)}" aria-label="Speaker of line ${index + 1}"></td>
            <td><textarea data-cell="4" rows="2" aria-label="Original of line ${index + 1}">${esc(line.source)}</textarea></td>
            <td><textarea data-cell="5" rows="2" aria-label="New text of line ${index + 1}">${esc(line.translation)}</textarea></td>
            ${showDrama3 ? `<td><textarea data-cell="7" rows="2" placeholder="Uses plain translation when empty" aria-label="Drama 3 enhanced of line ${index + 1}">${esc(line.drama3_text || "")}</textarea></td>` : ""}
            <td><input type="checkbox" data-cell="6" ${line.dub ? "checked" : ""} aria-label="Dub line ${index + 1}"></td>
          </tr>`).join("")}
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

// The original slot against the take it needs: a take longer than its slot runs past the mark.
function fit(line) {
  const speed = speedOf(line);
  const scale = Math.max(1, speed || 1);
  const over = speed > RUSHED;
  return `
    <div class="fit">
      <div class="fit-head"><strong class="small">Fit in the slot</strong>
        ${speed ? `<span class="mono small ${over ? "warn-text" : "ok-text"}">about ${speed.toFixed(1)}×</span>` : ""}</div>
      ${speed ? `
      <div class="fit-bars" aria-hidden="true">
        <span class="small muted">Original</span><span class="fit-track"><span class="fit-slot" style="width:${100 / scale}%"></span></span>
        <span class="small muted">Dub take</span><span class="fit-track"><span class="fit-take ${over ? "over" : ""}" style="width:${speed / scale * 100}%"></span><span class="fit-edge" style="left:${100 / scale}%"></span></span>
      </div>` : ""}
      <p class="small">${rich(line.fit || "")}</p>
      ${speed ? `<span class="muted small">The mark is the end of the original slot. Past ${RUSHED}× a take starts to sound rushed.</span>` : ""}
    </div>`;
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
  const origVer = sourceVer ? `${sourceVer}:${line.start}:${line.end}` : `${line.start}-${line.end}`;
  const originalSrc = api.url("original", {session: app.session.id, line: app.focus, v: origVer});
  const isVideo = app.session.source?.kind === "Video";
  const videoSrc = isVideo ? api.url("source-media", {session: app.session.id, ...(sourceVer ? {v: sourceVer} : {})}) : "";
  const activeEngine = app.settings.tts_engine || "drama3";
  const showDrama3 = activeEngine !== "breeze_tts2" || !!app.showAllEnhance || !!line.drama3_text;
  const showBreeze = activeEngine === "breeze_tts2" || !!app.showAllEnhance || !!(line.breeze_text || line.breeze_instructions);
  const hasEnhance = Boolean(line.drama3_text || line.breeze_text || line.breeze_instructions);
  const tab = app.inspectorTab === "enhance" ? "enhance" : "edit";
  return `
    <aside class="card inspector" aria-label="Line inspector">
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
      ${isVideo && app.videoOpen ? `
        <div class="review-video-box" style="border:0;border-radius:0;border-bottom:1px solid var(--line-soft)">
          <div class="review-video-slot" data-review-video-slot data-src="${esc(videoSrc)}" data-start="${line.s}" data-end="${line.e}"></div>
          <div class="review-video-bar">
            <span class="mono small muted">${clock(line.s)} – ${clock(line.e)}</span>
            <span class="spacer"></span>
            <button type="button" class="btn btn-small" data-action="play-video-span">${icon("play", 12)} Play clip</button>
          </div>
        </div>` : ""}
      <div class="inspector-audition">
        <button type="button" class="btn" data-action="listen">${icon("speaker")} Original</button>
        ${app.boot.gpu ? `<button type="button" class="btn btn-primary" data-action="preview" data-busy="lines">${icon("play", 14)} Preview dub</button>`
          : '<span class="small info-text" style="align-self:center">Preview runs in Studio</span>'}
      </div>
      <div class="inspector-tabs" role="tablist" aria-label="Inspector sections">
        <button type="button" role="tab" class="inspector-tab" data-action="inspector-tab" data-tab="edit" aria-selected="${tab === "edit"}">Edit &amp; Fit</button>
        <button type="button" role="tab" class="inspector-tab" data-action="inspector-tab" data-tab="enhance" aria-selected="${tab === "enhance"}">Speech Tags${hasEnhance ? '<span class="tab-dot" aria-hidden="true"></span>' : ""}</button>
      </div>
      <div class="card-body stack-14" data-inspector="${app.focus}">
        ${line.problem ? `<div class="alert alert-fail" role="alert"><strong>Take failed, so the original voice was kept.</strong>
          ${esc(line.problem)} Use New take, then dub again.</div>` : ""}
        ${line.check ? `<div class="alert alert-warn" role="status">${esc(line.check)} Edit the line or translate it again; editing clears this.</div>` : ""}
        ${tab === "edit" ? `
        <div class="inspector-tab-body">
          <div class="grid-3">
            <label class="field">Start<input class="mono" data-line-field="start" value="${esc(editTime(line.s))}"></label>
            <label class="field">End<input class="mono" data-line-field="end" value="${esc(editTime(line.e))}"></label>
            <label class="field">Speaker<input data-line-field="speaker" list="speaker-list" value="${esc(line.speakerId)}">
              <datalist id="speaker-list">${speakers.map((s) => `<option value="${esc(s)}"></option>`).join("")}</datalist>
            </label>
          </div>
          <span class="muted small">Saves on Tab/blur · Ctrl+Enter saves &amp; steps next · Shift+click picks a range.</span>
          <label class="field">${same ? "What was said" : "Original"}<textarea data-line-field="original" rows="2">${esc(line.source)}</textarea></label>
          <label class="field"><span>${same ? "New text" : "Translation"} <span class="muted small">· plain text for subtitles &amp; word timing</span></span><textarea data-line-field="translation" rows="3"
            placeholder="${same ? "Same as what was said" : "Not translated yet"}">${esc(line.translation)}</textarea></label>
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
        </div>` : `
        <div class="sub stack-10 enhance-panel">
          <div class="row row-wrap align-center">
            <div class="grow">
              <strong>Speech enhancement</strong>
              <span class="muted small"> · engine: <strong>${activeEngine === "breeze_tts2" ? "Breeze-TTS-2" : "Drama 3"}</strong></span>
              <button type="button" class="linkish small" data-action="switch-tts-engine" title="Switch active speech engine for Preview &amp; Dub">Switch</button>
            </div>
            <div class="row row-wrap enhance-btn-row">
              <button type="button" class="btn btn-small" data-action="enhance-line" data-target="drama3" data-busy="lines"
                title="Auto-generate Drama 3 delivery cues and audio tags for ${app.picks.size ? "picked lines" : "this line"}">${icon("sparkle", 13)} Drama 3</button>
              <button type="button" class="btn btn-small" data-action="enhance-line" data-target="breeze_tts2" data-busy="lines"
                title="${line.drama3_text ? "Translate Drama 3 cues and tags into Breeze-TTS-2 voice direction and official tags" : "Auto-generate Breeze-TTS-2 voice direction and official audio tags"}">${icon("sparkle", 13)} ${line.drama3_text ? "Drama 3 → Breeze" : "Breeze-TTS-2"}</button>
              <button type="button" class="btn btn-small" data-action="enhance-line" data-target="both" data-busy="lines"
                title="Generate both Drama 3 enhanced and Breeze-TTS-2 enhanced">${icon("sparkle", 13)} Both</button>
            </div>
          </div>
          <label class="check small" title="Optional: also refine existing ${same ? "rewrites" : "translations"} for natural spoken dubbing, accuracy, and timing while enhancing.">
            <input type="checkbox" data-setting="enhance_refine" data-redraw ${app.settings.enhance_refine ? "checked" : ""}>
            <span>Refine ${same ? "rewrites" : "translations"} while enhancing</span>
          </label>
          ${showDrama3 ? `
          <div class="field">
            <div class="row align-center">
              <label for="inspector-drama3" class="small-label grow"><strong>Drama 3 enhanced</strong> · [delivery cues], [sighs] &amp; &lt;scoped&gt; tags</label>
              ${line.drama3_text ? '<button type="button" class="linkish small" data-action="clear-enhance" data-field="drama3">Clear</button>' : ""}
            </div>
            <textarea id="inspector-drama3" data-line-field="drama3_text" rows="2"
              placeholder="Optional — uses plain translation when empty">${esc(line.drama3_text || "")}</textarea>
            <div data-tagbar="drama3"></div>
          </div>` : ""}
          ${showBreeze ? `
          <div class="field">
            <div class="row align-center">
              <label for="inspector-breeze-text" class="small-label grow"><strong>Breeze-TTS-2 enhanced</strong> · direction &amp; (tags) / [标签]</label>
              ${(line.breeze_text || line.breeze_instructions) ? '<button type="button" class="linkish small" data-action="clear-enhance" data-field="breeze">Clear</button>' : ""}
            </div>
            <input id="inspector-breeze-inst" data-line-field="breeze_instructions"
              value="${esc(line.breeze_instructions || "")}"
              placeholder="Voice direction / emotion (same language as speech)…"
              aria-label="Breeze-TTS-2 voice direction">
            <textarea id="inspector-breeze-text" data-line-field="breeze_text" rows="2"
              placeholder="Optional — spoken text with official tags, e.g. (sighs) or [叹气]">${esc(line.breeze_text || "")}</textarea>
            <div data-tagbar="breeze"></div>
          </div>` : ""}
          ${(!showDrama3 || !showBreeze) ? `<button type="button" class="linkish small" data-action="toggle-all-enhance">Show ${!showDrama3 ? "Drama 3" : "Breeze-TTS-2"} fields too</button>` : ""}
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
  return `
    <div class="stack-16 wide">
      ${readiness(app)}
      ${timeline(app)}
      <div class="layout">
        <div class="main-col">${app.table ? table(app) : board(app)}</div>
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
let deferredSaveRender = false;
let mountedReviewVideo = {src: "", node: null, start: 0, end: 0};
let lastPickedIndex = null;
let lastSplitSelection = {field: null, pos: null};
const undoStack = [];
const redoStack = [];
const MAX_HISTORY = 30;
const savedInspectorLines = new WeakMap();

function snapshotSegments(app) {
  if (!app.session) return null;
  return {
    focus: app.focus,
    segments: app.session.board.lines.map((line) => ({
      start: line.s,
      end: line.e,
      speaker: line.speakerId,
      source: line.source,
      translation: line.translation,
      dub: Boolean(line.dub),
      ...(line.drama3_text ? {drama3_text: line.drama3_text} : {}),
      ...(line.breeze_text ? {breeze_text: line.breeze_text} : {}),
      ...(line.breeze_instructions ? {breeze_instructions: line.breeze_instructions} : {}),
    })),
  };
}

function pushUndo(app) {
  const snap = snapshotSegments(app);
  if (!snap) return;
  const last = undoStack.at(-1);
  if (last && JSON.stringify(last.segments) === JSON.stringify(snap.segments)) return;
  undoStack.push(snap);
  if (undoStack.length > MAX_HISTORY) undoStack.shift();
  redoStack.length = 0;
}

const canUndo = () => undoStack.length > 0;
const canRedo = () => redoStack.length > 0;

function setSaveIndicator(text) {
  const el = document.querySelector("[data-save-indicator]");
  if (el) el.textContent = text;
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

function queueDirtyReviewEdit(app) {
  if (dirtyInputEl && dirtyInputEl.isConnected) {
    const el = dirtyInputEl;
    dirtyInputEl = null;
    if (el.dataset.lineField) {
      saveLine(app, {[el.dataset.lineField]: el.value});
    } else if (el.matches(".lines-table [data-cell]")) {
      saveTable(app);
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
    if (changed && !("drama3_text" in fields) && !("breeze_text" in fields) && !("breeze_instructions" in fields)) {
      line.drama3_text = "";
      line.breeze_text = "";
      line.breeze_instructions = "";
    }
  }
  if ("drama3_text" in fields) line.drama3_text = String(fields.drama3_text ?? "").trim();
  if ("breeze_text" in fields) line.breeze_text = String(fields.breeze_text ?? "").trim();
  if ("breeze_instructions" in fields) line.breeze_instructions = String(fields.breeze_instructions ?? "").trim();
}

function saveLine(app, fields) {
  const box = document.querySelector("[data-inspector]");
  if (!box) return;
  const index = Number(box.dataset.inspector);
  const session = app.session.id;
  const currentLine = app.session.board.lines[index];
  if (!currentLine) return;
  const initial = {line: {...currentLine}, index};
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
      original: line.source, translation: line.translation, dub: line.dub, ...fields});
    savedInspectorLines.set(box, {index: data.focus, line: data.session.board.lines[data.focus]});
    if (app.sessionId !== session) return;
    // Saving changes one line and can move it across the selected line in time order.
    let focus = app.focus;
    if (focus === key.index) focus = data.focus;
    else if (key.index < focus && focus <= data.focus) focus--;
    else if (data.focus <= focus && focus < key.index) focus++;
    app.setSession(data.session, {focus});
    const inspector = document.querySelector("[data-inspector]");
    if (inspector) inspector.dataset.inspector = String(focus);
    if (!canRedraw()) return;
    if (pointerDownOnScreen || (dirtyInputEl && dirtyInputEl.isConnected)) {
      deferredSaveRender = true;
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

// Returns whether the edit was saved; a refusal is reported and leaves the page as it was.
async function edit(app, path, body, {recordUndo = true} = {}) {
  await flushPendingReviewEdits(app);
  if (recordUndo) pushUndo(app);
  try {
    // The revision names the lines these positions were drawn from; the server refuses stale ones.
    const data = await api.post(path, {session: app.session.id, rev: app.session.board.rev, ...body});
    app.setSession(data.session, {focus: data.focus});
    if (data.status) toast(data.status.replace(/\*\*/g, ""));
    app.render();
    return true;
  } catch (error) {
    if (recordUndo) undoStack.pop();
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
  return app.session.board.lines
    .map((line, i) => [line, i])
    .filter(([line, i]) => visible(app, line, i))
    .map(([, i]) => i);
}

function stepVisibleFocus(app, delta) {
  const shown = visibleIndices(app);
  if (!shown.length) return;
  const pos = shown.indexOf(app.focus);
  if (pos >= 0) {
    app.focus = shown[Math.min(Math.max(0, pos + delta), shown.length - 1)];
  } else {
    const next = delta > 0 ? shown.find((i) => i > app.focus) : [...shown].reverse().find((i) => i < app.focus);
    app.focus = next ?? (delta > 0 ? shown[0] : shown[shown.length - 1]);
  }
  app.render();
  document.querySelector(".line-row.selected")?.scrollIntoView({block: "nearest"});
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
    const data = await api.put("lines", {session, rows});
    if (app.sessionId !== session) return;
    app.setSession(data.session);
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
  const bzBar = document.querySelector('[data-tagbar="breeze"]');
  const bzText = document.getElementById("inspector-breeze-text");
  if (bzBar && bzText && kit?.renderBreezeTagBar) {
    kit.renderBreezeTagBar(bzBar, {
      language: langHint,
      onInsert: (token) => {
        kit.insertAtCursor(bzText, token, langHint);
        dirtyInputEl = bzText;
        editVersion++;
        saveLine(app, {breeze_text: bzText.value});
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
        if (!vid.paused && mountedReviewVideo.end > mountedReviewVideo.start && vid.currentTime >= mountedReviewVideo.end) {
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
  if (app.autoPlayPreview) {
    app.autoPlayPreview = false;
    const player = document.querySelector('[data-player="preview"]');
    if (player && player.getAttribute("src")) {
      player.play().catch(() => {});
    }
  }
}

export function bindReview(app) {
  app.flushEdits = () => flushPendingReviewEdits(app);
  app.hasPendingInput = () => Boolean(dirtyInputEl && dirtyInputEl.isConnected);
  app.afterReview = mountReviewEnhancements;
  app.resetReviewHistory = () => {
    undoStack.length = 0;
    redoStack.length = 0;
    dirtyInputEl = null;
    lastPickedIndex = null;
    if (mountedReviewVideo.node) {
      try { mountedReviewVideo.node.pause(); } catch (_) { /* ignore */ }
    }
    mountedReviewVideo = {src: "", node: null, start: 0, end: 0};
  };
  const screen = document.getElementById("screen");
  screen.addEventListener("pointerdown", () => {
    if (app.screen === "review") pointerDownOnScreen = true;
  });
  const releasePointer = () => {
    if (!pointerDownOnScreen) return;
    pointerDownOnScreen = false;
    if (deferredSaveRender && app.screen === "review" && !(dirtyInputEl && dirtyInputEl.isConnected)) {
      deferredSaveRender = false;
      setTimeout(() => {
        if (app.screen === "review" && !pointerDownOnScreen && !(dirtyInputEl && dirtyInputEl.isConnected)) {
          app.render();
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
      deferredSaveRender = false;
      app.focus = index;
      const fromTimeline = target.classList.contains("block");
      if (fromTimeline && !visible(app, app.session.board.lines[index], index)) app.filter = "all";
      app.render();
      if (fromTimeline) {
        const row = screen.querySelector(app.table ? `.lines-table tr[data-row="${index}"]` : ".line-row.selected");
        row?.scrollIntoView({block: "center", inline: "nearest"});
      }
    } else if (action === "timeline-zoom") {
      app.timelineSpan = Number(target.dataset.span) || 0;
      app.render();
    } else if (action === "toggle-timeline") {
      app.timelineCollapsed = !app.timelineCollapsed;
      app.render();
    } else if (action === "inspector-tab") {
      queueDirtyReviewEdit(app);
      deferredSaveRender = false;
      app.inspectorTab = target.dataset.tab === "enhance" ? "enhance" : "edit";
      app.render();
    } else if (action === "toggle-video") {
      app.videoOpen = !app.videoOpen;
      app.render();
    } else if (action === "play-video-span") {
      const vid = screen.querySelector("[data-review-video]");
      if (vid) {
        vid.currentTime = Number(vid.dataset.start) || 0;
        vid.play().catch(() => {});
      }
    } else if (action === "switch-tts-engine") {
      app.settings.tts_engine = (app.settings.tts_engine || "drama3") === "breeze_tts2" ? "drama3" : "breeze_tts2";
      app.saveSettings();
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "toggle-all-enhance") {
      app.showAllEnhance = !app.showAllEnhance;
      app.render();
    } else if (action === "undo") {
      await applyHistoryStep(app, undoStack, redoStack, "Undid line change.");
    } else if (action === "redo") {
      await applyHistoryStep(app, redoStack, undoStack, "Redid line change.");
    } else if (action === "pick") {
      if (event.shiftKey && lastPickedIndex !== null && lastPickedIndex !== index) {
        const shown = visibleIndices(app);
        const a = shown.indexOf(lastPickedIndex);
        const b = shown.indexOf(index);
        if (a >= 0 && b >= 0) {
          const [lo, hi] = a < b ? [a, b] : [b, a];
          for (let k = lo; k <= hi; k++) {
            if (target.checked) app.picks.add(shown[k]); else app.picks.delete(shown[k]);
          }
        } else {
          if (target.checked) app.picks.add(index); else app.picks.delete(index);
        }
      } else {
        if (target.checked) app.picks.add(index); else app.picks.delete(index);
      }
      lastPickedIndex = index;
      app.render();
    } else if (action === "pick-all") {
      const shown = app.session.board.lines.map((line, i) => [line, i]).filter(([line, i]) => visible(app, line, i)).map(([, i]) => i);
      if (target.checked) shown.forEach((i) => app.picks.add(i)); else shown.forEach((i) => app.picks.delete(i));
      app.render();
    } else if (action === "clear-picks") {
      app.picks.clear();
      app.mergeGroups = [];
      if (app.filter === "combine") app.filter = "all";
      app.render();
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
      deferredSaveRender = false;
      stepVisibleFocus(app, Number(target.dataset.step));
    } else if (action === "revert") {
      saveLine(app, {translation: app.session.board.lines[app.focus].source});
    } else if (action === "listen") {
      app.originalLine = lineNumbers(app)[0];
      app.focus = app.originalLine;
      app.render();
      document.querySelector('[data-player="original"]')?.play().catch(() => {});
    } else if (action === "preview" || action === "take") {
      const s = app.settings;
      const targetLine = lineNumbers(app)[0];
      app.previewRun = null;
      app.previewLine = targetLine;
      app.startRun("preview", {session: app.session.id, line: targetLine, fresh: action === "take",
        ...(action === "take" ? {lines: lineNumbers(app)} : {}),
        voice_mode: s.voice_mode, preset: s.preset, timing: s.timing, max_speed: s.max_speed,
        parallel: s.parallel, tts_engine: s.tts_engine || "drama3",
        denoise_references: !!s.denoise_references});
    } else if (action === "translate") {
      app.startRun("translate", translateBody(app, [...app.picks]));
    } else if (action === "fill") {
      app.startRun("translate", translateBody(app, []));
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
      else if (target.dataset.field === "breeze") saveLine(app, {breeze_text: "", breeze_instructions: ""});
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
      if (confirm(`Delete line ${app.focus + 1}?`)) edit(app, "line/delete", {focus: app.focus});
    } else if (action === "table-open") {
      await flushPendingReviewEdits(app);
      app.table = true;
      app.render();
    } else if (action === "table-close") {
      const hasTypedNew = (app.newRows || []).some((row) => row && (row[1] || row[2] || row[4] || row[5]));
      if (hasTypedNew && !window.confirm("Discard unfinished new table rows?")) return;
      await flushPendingReviewEdits(app);
      app.table = false;
      app.newRows = [];
      app.render();
    } else if (action === "table-add") {
      app.newRows = [...(app.newRows || []), [null, "", "", app.session.board.lines.at(-1)?.speakerId || "speaker1", "", "", true]];
      app.render();
    } else if (action === "to-dub") {
      app.go("dub");
    }
  });
  screen.addEventListener("change", (event) => {
    if (app.screen !== "review" || !app.session) return;
    const field = event.target.dataset.lineField;
    if (field) saveLine(app, {[field]: event.target.value});
    else if (event.target.matches(".lines-table [data-cell]")) saveTable(app);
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
      deferredSaveRender = false;
      stepVisibleFocus(app, event.key === "ArrowDown" ? 1 : -1);
      if (activeField) document.querySelector(`[data-line-field="${activeField}"]`)?.focus();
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
      deferredSaveRender = false;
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
    if (event.target.matches("[data-line-field], [data-cell]")) {
      dirtyInputEl = event.target;
      editVersion++;
      setSaveIndicator("Edited");
    }
    if (app.screen === "review" && event.target.dataset.action === "lines-reply") app.linesReply = event.target.value;
  });
}

export const reviewRanges = ranges;
