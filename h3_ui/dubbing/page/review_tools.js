// Interactive ADR & localization power tools for Step 2 (Review lines):
// - Live search + Find & Replace bar
// - Inline Speaker Cast, Reference Pinning & Global Rename/Merge drawer
// - Pre-dub SRT / VTT / CSV Import & Export menu
// - Interactive Vocal Waveform canvas with draggable Start/End trim handles
// - Video-synced Original & Dub Preview playback with ±1.2s context pre-roll

import {api} from "./api.js";
import {clock, esc, icon, plural, toast} from "./ui.js";

const TONES = ["#c92a2a", "#1864ab", "#2b8a3e", "#6741d9", "#d9480f", "#9c36b5", "#c2255c", "#a07800"];
const waveformCache = new Map();
let activeWfDrag = null;
let syncedAudioController = null;

export const CONTEXT_PAD_SECONDS = 1.2;

export function editTimeMs(seconds) {
  const ms = Math.max(0, Math.round(Number(seconds || 0) * 1000));
  return `${Math.floor(ms / 60000)}:${((ms % 60000) / 1000).toFixed(3).padStart(6, "0")}`;
}

export function matchesReviewSearch(app, line, index) {
  const q = String(app.reviewSearch || "").trim().toLowerCase();
  if (!q) return true;
  if (`#${index + 1}` === q || `${index + 1}` === q) return true;
  return (
    String(line.source || "").toLowerCase().includes(q)
    || String(line.translation || "").toLowerCase().includes(q)
    || String(line.label || "").toLowerCase().includes(q)
    || String(line.speakerId || "").toLowerCase().includes(q)
    || String(line.drama3_text || "").toLowerCase().includes(q)
  );
}

export function countReplaceMatches(app) {
  const needle = String(app.replaceFind || "");
  if (!needle || !app.session?.board?.lines) return {matches: 0, lines: 0};
  const field = app.replaceField || "translation";
  const caseSens = Boolean(app.replaceCase);
  const pickedOnly = Boolean(app.replacePickedOnly && app.picks?.size);
  const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(escaped, caseSens ? "g" : "gi");
  let matches = 0;
  let lines = 0;
  const all = app.session.board.lines;
  for (let i = 0; i < all.length; i++) {
    if (pickedOnly && !app.picks.has(i)) continue;
    const ln = all[i];
    let hit = 0;
    if (field === "original" || field === "both") {
      const m = String(ln.source || "").match(re);
      if (m) hit += m.length;
    }
    if (field === "translation" || field === "both") {
      const m = String(ln.translation || "").match(re);
      if (m) hit += m.length;
    }
    if (hit > 0) {
      matches += hit;
      lines += 1;
    }
  }
  return {matches, lines};
}

export function renderReplaceDrawer(app) {
  if (!app.replaceOpen) return "";
  const same = Boolean(app.session?.same);
  const field = app.replaceField || "translation";
  const {matches, lines} = countReplaceMatches(app);
  const hasPicks = Boolean(app.picks?.size);
  return `
    <div class="review-drawer replace-drawer" data-replace-drawer>
      <div class="row row-wrap align-center">
        <label class="field inline grow">
          <span class="small">Find</span>
          <input type="text" data-replace-input="find" value="${esc(app.replaceFind || "")}" placeholder="Term, name, or phrase…">
        </label>
        <label class="field inline grow">
          <span class="small">Replace</span>
          <input type="text" data-replace-input="with" value="${esc(app.replaceWith || "")}" placeholder="Replacement…">
        </label>
        <label class="field inline">
          <span class="small">In</span>
          <select data-replace-input="field" aria-label="Replace target field">
            <option value="translation" ${field === "translation" ? "selected" : ""}>${same ? "New text" : "Translation"}</option>
            <option value="original" ${field === "original" ? "selected" : ""}>${same ? "What was said" : "Original"}</option>
            <option value="both" ${field === "both" ? "selected" : ""}>Both</option>
          </select>
        </label>
        <label class="check small">
          <input type="checkbox" data-replace-input="case" ${app.replaceCase ? "checked" : ""}> Case
        </label>
        ${hasPicks ? `<label class="check small">
          <input type="checkbox" data-replace-input="picked" ${app.replacePickedOnly ? "checked" : ""}> Picked (${app.picks.size})
        </label>` : ""}
        <span class="mono small muted" data-replace-count>${app.replaceFind ? `${matches} in ${plural(lines, "line")}` : ""}</span>
        <button type="button" class="btn btn-small btn-primary" data-action="apply-replace" ${matches > 0 ? "" : "disabled"}>Replace all</button>
        <button type="button" class="btn btn-small" data-action="toggle-replace" aria-label="Close find and replace">Close</button>
      </div>
    </div>`;
}

export function renderCastDrawer(app) {
  if (!app.castOpen || !app.session) return "";
  const boardSpeakers = app.session.board.speakers || [];
  const panel = app.session.speakers;
  const cardsBySpk = new Map((panel?.cards || []).map((c, idx) => [c.speakerId, {...c, idx}]));
  const voices = panel?.voices || [["Cloned from the original", ""]];
  const focusedLine = app.session.board.lines[app.focus];
  const spkIds = boardSpeakers.map((s) => s.id || `speaker${s.k + 1}`);
  return `
    <section class="card review-cast-drawer stack-12" aria-label="Speakers and voice casting">
      <div class="row row-wrap align-center">
        <strong>Speakers &amp; Voice Casting (${boardSpeakers.length})</strong>
        <span class="muted small">Audition voices, pin Line ${app.focus + 1} as a speaker's reference, or rename/merge diarized speakers across the whole script.</span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-small" data-action="toggle-cast">Close</button>
      </div>
      <datalist id="review-cast-speakers">${spkIds.map((id) => `<option value="${esc(id)}"></option>`).join("")}</datalist>
      <div class="cast-mini-grid">
        ${boardSpeakers.map((spk, i) => {
          const spkId = spk.id || (app.session.board.lines.find((l) => l.speaker === spk.k)?.speakerId) || `speaker${i + 1}`;
          const card = cardsBySpk.get(spkId);
          const cardIdx = card ? card.idx : i;
          const canPinFocus = focusedLine && focusedLine.speakerId === spkId;
          const isPinnedFocus = card && card.ref_line === app.focus;
          return `
            <div class="cast-mini-card" data-cast-speaker="${esc(spkId)}" data-cast-idx="${cardIdx}">
              <div class="row align-center row-wrap">
                <span class="swatch" style="background:${TONES[spk.tone % TONES]}"></span>
                <strong>${esc(spk.label)}</strong>
                <span class="muted small">${plural(spk.count, "line")}</span>
                <span class="spacer"></span>
                ${card ? `<button type="button" class="btn btn-small" data-action="review-audition-speaker" data-speaker="${cardIdx}">${icon("speaker", 13)} Sample</button>` : ""}
              </div>
              <audio data-review-speaker-audio="${cardIdx}" controls preload="none" class="speaker-audio" hidden></audio>
              ${card ? `
                <div class="row align-center row-wrap">
                  <select class="grow cast-voice-select" data-action="review-speaker-voice" data-speaker="${cardIdx}" aria-label="Voice for ${esc(spk.label)}">
                    ${voices.map(([lbl, key]) => `<option value="${esc(key)}" ${key === card.voice ? "selected" : ""}>${esc(lbl)}</option>`).join("")}
                  </select>
                  ${!card.voice ? `
                    <button type="button" class="btn btn-small ${isPinnedFocus ? "btn-primary" : ""}" data-action="pin-focus-ref" data-speaker="${cardIdx}"
                      ${canPinFocus ? "" : "disabled"}
                      title="${canPinFocus ? (isPinnedFocus ? `Unpin Line ${app.focus + 1}` : `Use focused Line ${app.focus + 1} as ${spk.label}'s clone reference`) : `Focus a line spoken by ${spk.label} to pin it as reference`}">
                      ${icon("pin", 12)} ${isPinnedFocus ? `Ref: #${app.focus + 1}` : `Pin #${app.focus + 1}`}
                    </button>` : ""}
                </div>
                ${!card.voice && card.ref_label ? `<span class="muted small ellipsis" title="${esc(card.ref_label)}">${card.ref_line !== null && card.ref_line !== undefined ? "Pinned ref" : "Auto ref"}: ${esc(card.ref_label)}</span>` : ""}
              ` : ""}
              <div class="row align-center">
                <input type="text" class="cast-rename-input grow" list="review-cast-speakers" data-rename-for="${esc(spkId)}"
                  placeholder="Rename or merge into… (e.g. Narrator)">
                <button type="button" class="btn btn-small" data-action="rename-speaker" data-from-speaker="${esc(spkId)}">Rename / Merge</button>
              </div>
            </div>`;
        }).join("")}
      </div>
    </section>`;
}

export function renderSubtitlesMenu(app) {
  const sid = app.session?.id || "";
  const exportUrl = (fmt) => api.url("lines/export", {session: sid, format: fmt});
  return `
    <details class="chrome-menu review-io-menu" data-review-io-menu>
      <summary class="btn btn-small" title="Import or export SRT, VTT, or CSV subtitles before dubbing">
        ${icon("download", 14)} Subtitles ▾
      </summary>
      <div class="chrome-menu-panel review-io-panel">
        <button type="button" class="chrome-menu-item" data-action="import-lines-file" data-import-mode="replace">Import SRT / VTT / CSV (replace lines)…</button>
        <button type="button" class="chrome-menu-item" data-action="import-lines-file" data-import-mode="translations">Import translated SRT / CSV (match times)…</button>
        <div class="menu-sep"></div>
        <a class="chrome-menu-item review-io-link" href="${esc(exportUrl("srt_translation"))}" download>Export Translated SRT</a>
        <a class="chrome-menu-item review-io-link" href="${esc(exportUrl("srt_source"))}" download>Export Original SRT</a>
        <a class="chrome-menu-item review-io-link" href="${esc(exportUrl("srt_bilingual"))}" download>Export Bilingual SRT</a>
        <a class="chrome-menu-item review-io-link" href="${esc(exportUrl("csv"))}" download>Export CSV table</a>
      </div>
    </details>
    <input type="file" data-review-import-input accept=".srt,.vtt,.csv,.tsv,.json,text/plain,text/vtt,text/csv" hidden>`;
}

export function renderWaveformStrip(app, win) {
  const lines = app.session?.board?.lines || [];
  const focused = lines[app.focus];
  const {winStart, winEnd, winDur} = win;
  const inView = focused && focused.e > winStart && focused.s < winEnd;
  const leftPct = inView ? Math.max(0, Math.min(100, (focused.s - winStart) / winDur * 100)) : 0;
  const rightPct = inView ? Math.max(leftPct + 0.3, Math.min(100, (focused.e - winStart) / winDur * 100)) : 0;
  return `
    <span class="lane-name wf-lane-label"><span class="muted small">Waveform</span></span>
    <div class="wf-strip" data-wf-strip data-session="${esc(app.session.id)}"
         data-start="${winStart}" data-end="${winEnd}" data-focus="${app.focus}">
      <canvas class="wf-canvas" data-wf-canvas aria-label="Vocal waveform — click to seek or drag handles to trim focused line"></canvas>
      ${inView ? `
        <div class="wf-focus-box" data-wf-focus-box style="left:${leftPct}%;width:${Math.max(0.35, rightPct - leftPct)}%">
          <button type="button" class="wf-handle wf-handle-start" data-wf-handle="start"
            title="Drag to trim Line ${app.focus + 1} Start (${clock(focused.s)})" aria-label="Trim line start"></button>
          <button type="button" class="wf-handle wf-handle-end" data-wf-handle="end"
            title="Drag to trim Line ${app.focus + 1} End (${clock(focused.e)})" aria-label="Trim line end"></button>
        </div>` : ""}
      <span class="wf-readout mono small" data-wf-readout hidden></span>
    </div>`;
}

function drawWaveformCanvas(canvas, peaks, app, winStart, winEnd) {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(120, Math.floor(rect.width || 600));
  const h = Math.max(36, Math.floor(rect.height || 44));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const styles = getComputedStyle(document.documentElement);
  const accent = styles.getPropertyValue("--accent").trim() || "#066d5c";
  const muted = styles.getPropertyValue("--muted").trim() || "#60706a";
  const winDur = Math.max(0.1, winEnd - winStart);
  const lines = app.session?.board?.lines || [];
  const focused = lines[app.focus];

  // Lightly shade non-focused line regions so gaps/silences stand out clearly.
  ctx.fillStyle = "rgba(128, 145, 138, 0.11)";
  for (let i = 0; i < lines.length; i++) {
    if (i === app.focus) continue;
    const ln = lines[i];
    if (ln.e <= winStart || ln.s >= winEnd) continue;
    const x0 = Math.max(0, ((ln.s - winStart) / winDur) * w);
    const x1 = Math.min(w, ((ln.e - winStart) / winDur) * w);
    ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
  }

  if (!peaks || !peaks.length) {
    ctx.restore();
    return;
  }

  const fStart = activeWfDrag ? activeWfDrag.start : (focused ? focused.s : -1);
  const fEnd = activeWfDrag ? activeWfDrag.end : (focused ? focused.e : -1);
  const barStep = w / peaks.length;
  const barW = Math.max(1.2, barStep * 0.72);
  const midY = h / 2;

  for (let i = 0; i < peaks.length; i++) {
    const t = winStart + ((i + 0.5) / peaks.length) * winDur;
    const inFocus = fEnd > fStart && t >= fStart && t <= fEnd;
    const amp = Math.max(0.04, Math.min(1, Number(peaks[i]) || 0));
    const barH = Math.max(2, amp * (h - 6));
    ctx.fillStyle = inFocus ? accent : muted;
    ctx.globalAlpha = inFocus ? 0.92 : 0.42;
    ctx.fillRect(i * barStep, midY - barH / 2, barW, barH);
  }
  ctx.restore();
}

export async function mountWaveformStrip(app, {onCommitTrim, onFocusLine, onSeekTime} = {}) {
  const strip = document.querySelector("[data-wf-strip]");
  if (!strip || !app.session) return;
  const canvas = strip.querySelector("[data-wf-canvas]");
  if (!canvas) return;
  const sid = strip.dataset.session;
  const winStart = Number(strip.dataset.start) || 0;
  const winEnd = Number(strip.dataset.end) || Math.max(1, app.session.board.duration || 1);
  const winDur = Math.max(0.1, winEnd - winStart);
  const bins = 360;
  const cacheKey = `${sid}:${winStart.toFixed(2)}:${winEnd.toFixed(2)}:${bins}`;

  let peaks = waveformCache.get(cacheKey);
  drawWaveformCanvas(canvas, peaks || [], app, winStart, winEnd);
  if (!peaks) {
    try {
      const res = await api.get("waveform", {session: sid, start: winStart, end: winEnd, bins});
      peaks = Array.isArray(res?.peaks) ? res.peaks : [];
      if (waveformCache.size > 48) {
        const firstKey = waveformCache.keys().next().value;
        waveformCache.delete(firstKey);
      }
      waveformCache.set(cacheKey, peaks);
      if (strip.isConnected) drawWaveformCanvas(canvas, peaks, app, winStart, winEnd);
    } catch (_) {
      peaks = [];
    }
  }

  if (strip.dataset.bound === "true") return;
  strip.dataset.bound = "true";

  const focusBox = () => strip.querySelector("[data-wf-focus-box]");
  const readout = () => strip.querySelector("[data-wf-readout]");

  strip.addEventListener("pointerdown", (event) => {
    const handle = event.target.closest("[data-wf-handle]");
    const rect = strip.getBoundingClientRect();
    if (!rect.width) return;

    if (handle) {
      event.preventDefault();
      event.stopPropagation();
      const line = app.session?.board?.lines?.[app.focus];
      if (!line) return;
      const side = handle.dataset.wfHandle; // "start" | "end"
      activeWfDrag = {side, start: line.s, end: line.e};
      handle.setPointerCapture?.(event.pointerId);

      const onMove = (ev) => {
        if (!activeWfDrag) return;
        const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
        const rawT = Math.round((winStart + ratio * winDur) * 1000) / 1000;
        if (side === "start") {
          activeWfDrag.start = Math.max(0, Math.min(activeWfDrag.end - 0.06, rawT));
        } else {
          const maxDur = Math.max(winEnd, app.session?.board?.duration || winEnd);
          activeWfDrag.end = Math.min(maxDur + 5, Math.max(activeWfDrag.start + 0.06, rawT));
        }
        const box = focusBox();
        if (box) {
          const lPct = Math.max(0, Math.min(100, ((activeWfDrag.start - winStart) / winDur) * 100));
          const rPct = Math.max(lPct + 0.35, Math.min(100, ((activeWfDrag.end - winStart) / winDur) * 100));
          box.style.left = `${lPct}%`;
          box.style.width = `${Math.max(0.35, rPct - lPct)}%`;
        }
        const ro = readout();
        if (ro) {
          ro.hidden = false;
          ro.textContent = `${editTimeMs(activeWfDrag.start)} → ${editTimeMs(activeWfDrag.end)} (${(activeWfDrag.end - activeWfDrag.start).toFixed(2)}s)`;
        }
        const fieldInput = document.querySelector(`.inspector [data-line-field="${side}"]`);
        if (fieldInput) fieldInput.value = editTimeMs(side === "start" ? activeWfDrag.start : activeWfDrag.end);
        drawWaveformCanvas(canvas, waveformCache.get(cacheKey) || [], app, winStart, winEnd);
      };

      const onUp = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
        if (!activeWfDrag) return;
        const finished = activeWfDrag;
        activeWfDrag = null;
        const ro = readout();
        if (ro) ro.hidden = true;
        const origLine = app.session?.board?.lines?.[app.focus];
        if (!origLine) return;
        if (finished.side === "start" && Math.abs(finished.start - origLine.s) >= 0.01) {
          onCommitTrim?.({start: editTimeMs(finished.start)});
        } else if (finished.side === "end" && Math.abs(finished.end - origLine.e) >= 0.01) {
          onCommitTrim?.({end: editTimeMs(finished.end)});
        } else {
          drawWaveformCanvas(canvas, waveformCache.get(cacheKey) || [], app, winStart, winEnd);
        }
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
      return;
    }

    // Click on waveform body: jump to the line containing that timestamp, and seek video monitor.
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const clickedTime = winStart + ratio * winDur;
    onSeekTime?.(clickedTime);
    const lines = app.session?.board?.lines || [];
    const hitIdx = lines.findIndex((ln) => clickedTime >= ln.s && clickedTime <= ln.e);
    if (hitIdx >= 0 && hitIdx !== app.focus) {
      onFocusLine?.(hitIdx);
    }
  });
}

export function bindInspectorAudioVideoSync(app, getVideoNode) {
  syncedAudioController?.abort();
  syncedAudioController = new AbortController();
  const {signal} = syncedAudioController;
  const inspectorEl = document.querySelector(".inspector");
  if (!inspectorEl || !app.session) return;

  const origAudio = inspectorEl.querySelector('[data-player="original"]');
  const prevAudio = inspectorEl.querySelector('[data-player="preview"]');

  const syncWithAudio = (audioEl, getBaseOffset) => {
    if (!audioEl) return;
    let raf = 0;
    const step = () => {
      cancelAnimationFrame(raf);
      const vid = getVideoNode?.();
      if (!vid || !vid.isConnected || audioEl.paused || audioEl.ended || signal.aborted) return;
      const targetTime = Math.max(0, getBaseOffset() + (Number(audioEl.currentTime) || 0));
      if (Math.abs((vid.currentTime || 0) - targetTime) > 0.18) {
        try { vid.currentTime = targetTime; } catch (_) { /* ignore */ }
      }
      if (vid.paused) vid.play().catch(() => {});
      raf = requestAnimationFrame(step);
    };
    audioEl.addEventListener("play", () => {
      for (const other of inspectorEl.querySelectorAll("audio")) {
        if (other !== audioEl && !other.paused) other.pause();
      }
      const vid = getVideoNode?.();
      if (vid && vid.isConnected) {
        try { vid.currentTime = Math.max(0, getBaseOffset() + (Number(audioEl.currentTime) || 0)); } catch (_) { /* ignore */ }
        vid.play().catch(() => {});
      }
      step();
    }, {signal});
    for (const evName of ["pause", "ended"]) {
      audioEl.addEventListener(evName, () => {
        cancelAnimationFrame(raf);
        const vid = getVideoNode?.();
        if (vid && !vid.paused) vid.pause();
      }, {signal});
    }
    audioEl.addEventListener("seeked", () => {
      const vid = getVideoNode?.();
      if (vid && vid.isConnected) {
        try { vid.currentTime = Math.max(0, getBaseOffset() + (Number(audioEl.currentTime) || 0)); } catch (_) { /* ignore */ }
      }
    }, {signal});
  };

  syncWithAudio(origAudio, () => {
    const idx = typeof app.originalLine === "number" ? app.originalLine : app.focus;
    const line = app.session?.board?.lines?.[idx] || app.session?.board?.lines?.[app.focus];
    if (!line) return 0;
    const pad = app.previewContext ? CONTEXT_PAD_SECONDS : 0;
    return Math.max(0, line.s - pad);
  });

  syncWithAudio(prevAudio, () => {
    const idx = typeof app.previewLine === "number" ? app.previewLine : app.focus;
    const line = app.session?.board?.lines?.[idx] || app.session?.board?.lines?.[app.focus];
    return line ? Math.max(0, line.s) : 0;
  });
}
