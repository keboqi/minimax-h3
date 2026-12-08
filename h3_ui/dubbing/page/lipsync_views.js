// Pure HTML template builders for the Dubbing Lip-Sync workbench.
import {esc, icon, plural} from "./ui.js";
import {
  SIZE_PRESETS, ENGINE_OPTIONS, LS_SETTINGS_KEY, loadSavedLsSettings, saveLsSettings, lsState, stopOverlayLoop, reviewTarget, isLipSyncBusy, shotBatchRun, shotTakeEntry, activeTakeFor, assembledTakeId, shotTakeStatus, itemHasWindows, takeStatusBadge, isSkippedItem, isUncheckableItem, formatEngineShort, formatEngineTiny, enginePillSummary, formatTakeMeta, assemblySummary, speakerLabel, formatClock, planIndexes, getPlanIndex, findShotAtTime, findTurnAtTime, shotItems, assignedTrackId, isTrackInSizeRange, assignmentButtons, boxAtTime, trackMedianHeight, windowFaceSize, isWindowManual, sizeInRange, windowInSizeRange, filteredWindowsInfo, itemFaceSize, isItemSizeFiltered, shotCounts, formatFacePct, faceSizeShort, faceSizeLabel, shotTargetDescription,
} from "./lipsync_model.js";

export function renderSummaryHtml(plan, confirmedCount, uncertainCount, offCount) {
  const info = filteredWindowsInfo(plan);
  const winText = info.filtered > 0
    ? `${info.included} of ${info.total} windows (${info.filtered} size-ignored)`
    : plural(info.total, "window");
  return `<strong>${confirmedCount}</strong> matched · <strong>${uncertainCount}</strong> check · <strong>${offCount}</strong> off-screen · ${esc(winText)}`;
}

export function formatSettingOut(key, value) {
  if (key === "strength") return Number(value).toFixed(2);
  if (key === "guidanceScale") return Number(value).toFixed(1);
  if (key === "bboxShift") return `${value > 0 ? "+" : ""}${value} px`;
  if (key === "inferenceSteps") return `${value} steps`;
  return `${value} px`;
}

export function engineSettingsHtml() {
  const featherLabel = lsState.engine === "musetalk" ? "Fallback mask feather" : "Mask feather";
  const feather = `
    <label class="field">
      <span class="field-label">${featherLabel} <span class="mono" data-ls-out="feather">${formatSettingOut("feather", lsState.feather)}</span></span>
      <input type="range" min="2" max="16" step="1" value="${lsState.feather}" data-ls-setting="feather">
    </label>`;
  if (lsState.engine === "musetalk") {
    return `
      <label class="field">
        <span class="field-label">Mouth box shift <span class="mono" data-ls-out="bboxShift">${formatSettingOut("bboxShift", lsState.bboxShift)}</span></span>
        <input type="range" min="-15" max="15" step="1" value="${lsState.bboxShift}" data-ls-setting="bboxShift">
      </label>
      ${feather}`;
  }
  if (lsState.engine === "latentsync") {
    return `
      <label class="field">
        <span class="field-label">Diffusion steps <span class="mono" data-ls-out="inferenceSteps">${formatSettingOut("inferenceSteps", lsState.inferenceSteps)}</span></span>
        <input type="range" min="10" max="40" step="5" value="${lsState.inferenceSteps}" data-ls-setting="inferenceSteps">
      </label>
      <label class="field">
        <span class="field-label">Guidance scale <span class="mono" data-ls-out="guidanceScale">${formatSettingOut("guidanceScale", lsState.guidanceScale)}</span></span>
        <input type="range" min="1.0" max="3.0" step="0.1" value="${lsState.guidanceScale}" data-ls-setting="guidanceScale">
      </label>
      ${feather}`;
  }
  if (lsState.engine === "tbdub") {
    const isTeacher = lsState.tbdubMode === "teacher";
    return `
      <div class="field">
        <span class="field-label">TBDub model</span>
        <div class="seg" role="group" aria-label="TBDub model variant">
          <button type="button" data-ls-tbdub-mode="student" aria-pressed="${!isTeacher}">Student · 2-step</button>
          <button type="button" data-ls-tbdub-mode="teacher" aria-pressed="${isTeacher}">Teacher · 30-step</button>
        </div>
      </div>
      ${feather}`;
  }
  return `
    <label class="field">
      <span class="field-label">Denoise strength <span class="mono" data-ls-out="strength">${formatSettingOut("strength", lsState.strength)}</span></span>
      <input type="range" min="0.25" max="0.90" step="0.05" value="${lsState.strength}" data-ls-setting="strength">
    </label>
    ${feather}`;
}

export function detectLockedReason(ls, app) {
  if (!ls.ready) return "Generate this dub again to save its fitted dialogue.";
  if (!app.boot.lip_sync) return "Open this dub in Studio to detect faces and speakers.";
  return "";
}

export function renderLockedReason(ls, app, plan) {
  if (!ls.ready) return "Generate this dub again to save its fitted dialogue.";
  if (!app.boot.lip_sync) return "Open this dub in Studio to render lip sync.";
  if (plan && !plan.windows_count) return "No render windows. Review speaker assignments and choose a visible face.";
  if (plan && filteredWindowsInfo(plan).included === 0) {
    return "No windows match the face size range. Widen the range or manually select a face.";
  }
  return "";
}

export function failedWindowMap(app) {
  const ls = app.session?.result?.lip_sync;
  const failedWindows = Array.isArray(ls?.report?.failed_windows) ? ls.report.failed_windows : [];
  const map = new Map();
  for (const f of failedWindows) {
    const k = `${f.shot_index}:${f.speaker}`;
    if (!map.has(k)) map.set(k, f);
  }
  for (const [key, progress] of Object.entries(shotBatchRun(app)?.shot_progress || {})) {
    if (progress.state === "rendered") map.delete(key);
    else if (progress.state === "failed") map.set(key, progress);
  }
  return map;
}

export function stageTopHtml(activeItem, items, activeEntry, activeTake, isPreviewMode, canCompare) {
  const hasAnyTake = activeEntry.takes.length > 0;
  const siblings = activeItem ? items.filter((it) => it.shot.index === activeItem.shot.index) : [];
  const speakerControl = !activeItem ? "" : siblings.length > 1
    ? `<div class="seg ls-speaker-tabs" role="group" aria-label="Speakers in Shot ${activeItem.shot.index + 1}">
        ${siblings.map((sib) => `
          <button type="button" data-ls-speaker-tab="${sib.shot.index}" data-speaker="${esc(sib.speaker)}" data-time="${sib.seekTime}" aria-pressed="${sib.key === activeItem.key}">
            ${esc(speakerLabel(sib.speaker))}
          </button>`).join("")}
      </div>`
    : `<span class="chip ls-speaker-chip">${esc(speakerLabel(activeItem.speaker))}</span>`;

  return `
    <div class="row align-center row-wrap ls-stage-nav">
      <button type="button" class="btn btn-small ls-nav-icon" data-ls-action="prev-shot" aria-label="Previous shot" title="Previous shot">${icon("prev", 14)}</button>
      <button type="button" class="btn btn-small ls-nav-icon" data-ls-action="next-shot" aria-label="Next shot" title="Next shot">${icon("next", 14)}</button>
      ${activeItem ? `<strong class="ls-shot-heading">Shot ${activeItem.shot.index + 1}</strong>
        <span class="mono muted small">${formatClock(activeItem.shot.start)}–${formatClock(activeItem.shot.end)}</span>` : ""}
      ${speakerControl}
    </div>
    <span class="spacer"></span>
    <div class="row align-center row-wrap ls-stage-modes">
      <div class="seg" role="group" aria-label="Stage view mode">
        <button type="button" data-ls-stage="align" aria-pressed="${!isPreviewMode}">Align face</button>
        <button type="button" data-ls-stage="preview" aria-pressed="${isPreviewMode}" ${hasAnyTake ? "" : 'disabled title="Render this shot first to preview a take"'}>
          Preview${activeTake ? ` (T${activeTake.number})` : " take"}
        </button>
      </div>
      ${isPreviewMode && canCompare ? `
        <div class="seg ls-compare-seg" role="group" aria-label="Compare synced take with original">
          <button type="button" data-ls-compare="synced" aria-pressed="${!lsState.compareOriginal}">Synced</button>
          <button type="button" data-ls-compare="original" aria-pressed="${lsState.compareOriginal}">Original</button>
        </div>
      ` : ""}
      ${isPreviewMode ? `
        <button type="button" class="btn btn-small ${lsState.loopShot ? "btn-primary" : ""}" data-ls-action="toggle-loop" aria-pressed="${lsState.loopShot}">Loop</button>
      ` : ""}
    </div>`;
}

export function speakingSpanHtml(activeItem, plan) {
  if (!activeItem || !plan) return "";
  const dur = Math.max(0.05, Number(activeItem.shot.end) - Number(activeItem.shot.start));
  const wins = getPlanIndex(plan)?.windowsByKey.get(activeItem.key) || [];
  if (!wins.length) {
    const label = activeItem.assignment.status === "off_screen"
      ? "Off-screen · keeps original picture"
      : activeItem.assignment.status === "uncertain"
        ? "Confirm face above to plan speaking windows"
        : "Overlapping speech · no solo speaking frames in this shot";
    return `<div class="ls-span-bar is-empty"><span class="muted small">${esc(label)}</span></div>`;
  }
  let spokenSec = 0;
  const spans = wins.map((w) => {
    const left = Math.max(0, Math.min(100, ((w.active_start - activeItem.shot.start) / dur) * 100));
    const right = Math.max(left + 1.5, Math.min(100, ((w.active_end - activeItem.shot.start) / dur) * 100));
    spokenSec += Math.max(0, w.active_end - w.active_start);
    return `<span class="ls-span-seg" style="left:${left.toFixed(2)}%;width:${(right - left).toFixed(2)}%"></span>`;
  }).join("");
  return `
    <div class="ls-span-bar">
      <span class="mono muted small">${formatClock(activeItem.shot.start)}</span>
      <div class="ls-span-track" role="img" aria-label="Speaking window span ${spokenSec.toFixed(1)} seconds inside shot">
        ${spans}
      </div>
      <span class="mono muted small">${formatClock(activeItem.shot.end)}</span>
      <span class="muted small ls-span-meta">Speaking · ${spokenSec.toFixed(1)}s</span>
    </div>`;
}

export function stageHintsHtml(activeItem, activeStatus, plan) {
  if (!activeItem) return "";
  const parts = [];
  if (activeStatus === "outdated") {
    parts.push('<span class="chip chip-warn">Face changed</span>');
  } else if (activeItem.assignment.status !== "off_screen" && activeItem.assignment.status !== "uncertain" && !itemHasWindows(activeItem, plan)) {
    parts.push('<span class="chip chip-quiet">No solo frames</span>');
  }
  return parts.join("");
}

export function recoveryStripHtml(activeItem, plan, failedEntry, app) {
  if (!activeItem) return "";
  const busy = isLipSyncBusy(app);
  const canStudio = !!app.boot?.lip_sync && !!app.session?.result?.lip_sync?.ready;
  if (failedEntry) {
    return `
      <div class="ls-recovery-strip is-fail" role="alert">
        ${icon("warn", 16)}
        <span class="grow small"><strong>Last render failed:</strong> ${esc(failedEntry.error || "Render failed")} (original frames kept).</span>
        <button type="button" class="btn btn-small" data-ls-action="retry-musetalk" data-shot-key="${esc(activeItem.key)}" data-busy="lip-sync" data-locked="${!canStudio}" ${canStudio && !busy ? "" : "disabled"}>
          Retry with MuseTalk 1.5
        </button>
      </div>`;
  }
  if (plan && isItemSizeFiltered(activeItem, plan)) {
    const faceSize = itemFaceSize(activeItem, plan);
    const pct = formatFacePct(faceSize);
    const trackId = activeItem.assignment.track_id;
    return `
      <div class="ls-recovery-strip is-warn">
        <span class="grow small">Auto-matched face${pct ? ` (${pct})` : ""} is outside your <strong>${esc(faceSizeShort())}</strong> face size filter and will be skipped in batch renders.</span>
        ${trackId !== null && trackId !== undefined ? `
          <button type="button" class="btn btn-small" data-ls-assign="${esc(activeItem.key)}" data-track-id="${trackId}">Include shot manually</button>
        ` : ""}
        <button type="button" class="btn btn-small" data-ls-action="open-size-drawer">Adjust size filter</button>
      </div>`;
  }
  return "";
}

export function historyTakeCount(data) {
  const entries = Object.values(data?.takes?.shots || {});
  let removable = 0;
  for (const entry of entries) {
    const takes = Array.isArray(entry?.takes) ? entry.takes : [];
    const activeId = entry?.active_take_id || "";
    const keepId = activeId && activeId !== "original" ? activeId : "";
    for (const tk of takes) {
      if (tk?.id && tk.id !== keepId) removable += 1;
    }
  }
  return removable;
}

export function takeReviewHtml(take, recommended) {
  if (take.coverage === "partial") return '<div class="ls-review-chips"><span class="chip chip-warn">Partial render</span></div>';
  if (take.coverage === "outdated") return '<div class="ls-review-chips"><span class="chip chip-warn">Plan changed</span></div>';
  const review = take.review;
  if (!review) return "";
  const metrics = [["Mouth fit", "mouth_fit"], ["Face keep", "face_preservation"], ["Quality", "visual_quality"]];
  const percent = (score) => `${Math.round(100 * score)}%`;
  const chips = [
    recommended ? '<span class="chip">Recommended</span>' : "",
    review.status === "uncertain" ? '<span class="chip chip-warn">Needs review</span>' : "",
    review.status === "scored" && !review.correct_face ? '<span class="chip chip-warn">Check target face</span>' : "",
  ].filter(Boolean).join("");
  return `
    ${chips ? `<div class="ls-review-chips">${chips}</div>` : ""}
    ${review.excerpts < review.windows ? `<span class="muted small">Sampled ${review.excerpts} of ${review.windows} windows</span>` : ""}
    <div class="ls-score-list">
      ${metrics.map(([label, key]) => {
        const metric = review.metrics[key];
        const pct = Math.max(0, Math.min(100, Math.round(100 * metric.value)));
        return `<span class="ls-score-row" title="Gemini confidence ${percent(metric.confidence)}">
          <span>${label}</span>
          <span class="ls-score-track" aria-hidden="true"><span class="ls-score-fill ${pct < 65 ? "is-warn" : ""}" style="width:${pct}%"></span></span>
          <span class="ls-score-val">${pct}%</span>
        </span>`;
      }).join("")}
    </div>`;
}

export function takesPanelHtml(activeItem, activeEntry, activeStatus, data, busy) {
  if (!activeItem) return "";
  const histCount = historyTakeCount(data);
  const clearHistBtn = histCount > 0
    ? `<button type="button" class="btn btn-small" data-ls-action="clear-history-takes" ${lsState.saving ? "disabled" : ""} title="Remove unused lip-sync takes across every shot, keeping only each shot's active take">Clear history takes (${histCount})</button>`
    : "";
  if (!activeEntry.takes.length) {
    return `
      <div class="row align-center row-wrap">
        <strong class="small">Takes · Shot ${activeItem.shot.index + 1}</strong>
        <span class="muted small" id="ls-takes-empty-note">No takes yet — click Render shot above using ${esc(formatEngineShort(lsState.engine))}.</span>
        <span class="spacer"></span>
        ${clearHistBtn}
      </div>`;
  }
  const canScore = data?.take_scoring && activeEntry.takes.some((take) => take.coverage === "complete" && take.review?.status !== "scored");
  return `
    <div class="row align-center row-wrap">
      <strong class="small">Takes · Shot ${activeItem.shot.index + 1}</strong>
      <span class="muted small">Click a take to preview &amp; set active for assembly</span>
      <span class="spacer"></span>
      ${canScore ? `<button type="button" class="btn btn-small" data-ls-action="score-takes" data-busy="lip-sync" data-shot-key="${esc(activeItem.key)}" ${busy ? "disabled" : ""} title="Send short comparison clips with isolated dub dialogue to Gemini Decision">Score takes</button>` : ""}
      ${clearHistBtn}
      ${activeStatus === "outdated" ? '<span class="chip chip-warn">Face changed — render a new take</span>' : ""}
    </div>
    <div class="ls-takes-row">
      <div class="ls-take-card ${activeEntry.active_take_id === "original" ? "active" : ""}">
        <button type="button" class="ls-take-pick" data-ls-pick-take="original" data-shot-key="${esc(activeItem.key)}">
          <div class="row align-center">
            <strong class="small">Keep original</strong>
            <span class="spacer"></span>
            <span class="chip ${activeEntry.active_take_id === "original" ? "" : "chip-quiet"}">${activeEntry.active_take_id === "original" ? "Active" : "No sync"}</span>
          </div>
          <span class="muted small">Use source picture in export</span>
        </button>
      </div>
      ${activeEntry.takes.map((tk) => {
        const isActive = activeEntry.active_take_id === tk.id;
        const inExport = assembledTakeId(data, activeItem.key) === tk.id;
        const pillLabel = isActive ? "Active" : (inExport ? "In export" : "Saved");
        const pillCls = isActive ? "chip" : "chip chip-quiet";
        return `
          <div class="ls-take-card ${isActive ? "active" : ""}">
            <button type="button" class="ls-take-pick" data-ls-pick-take="${esc(tk.id)}" data-shot-key="${esc(activeItem.key)}">
              <div class="row align-center">
                <strong class="small">Take ${tk.number}</strong>
                <span class="spacer"></span>
                <span class="${pillCls}">${pillLabel}</span>
              </div>
              <span class="muted small">${esc(formatTakeMeta(tk, activeItem.shot))}</span>
              ${takeReviewHtml(tk, activeEntry.recommended_take_id === tk.id)}
            </button>
            <button type="button" class="ls-take-del" data-ls-delete-take="${esc(tk.id)}" data-shot-key="${esc(activeItem.key)}" title="Delete Take ${tk.number}" aria-label="Delete Take ${tk.number}">×</button>
          </div>`;
      }).join("")}
    </div>`;
}

export function queueBulkHtml(checkedCount, unrenderedCount, canRender, busy) {
  if (checkedCount > 0) {
    return `
      <div class="ls-queue-bulk">
        <div class="ls-bulk-meta">
          <strong class="small">${checkedCount} selected</strong>
          <span class="small" id="ls-bulk-engine-label">Using ${esc(formatEngineShort(lsState.engine))}</span>
        </div>
        <div class="row align-center">
          <button type="button" class="btn btn-small" data-ls-action="clear-checked">Clear</button>
          <button type="button" class="btn btn-small btn-primary" data-ls-action="render-selected" data-busy="lip-sync" data-locked="${!canRender}" ${canRender && !busy ? "" : "disabled"}>
            Render (${checkedCount})
          </button>
        </div>
      </div>`;
  }
  if (unrenderedCount > 0 && canRender) {
    return `
      <div class="ls-queue-hint">
        <span class="small muted">${plural(unrenderedCount, "shot")} ready to render</span>
        <button type="button" class="linkish small" data-ls-action="select-unrendered">Select all</button>
      </div>`;
  }
  return "";
}

export function assemblyDrawerHtml(items, data, plan, asm, failedByKey, canRender, canAssemble, assembleLabel, busy) {
  const {uncertainCount, confirmedCount, offCount} = shotCounts(items);
  const tiles = items.map((it) => {
    const failed = failedByKey.has(it.key);
    const active = activeTakeFor(data, it.key);
    const st = shotTakeStatus(it, data);
    const tone = failed ? "fail" : (st === "updated" || st === "outdated") ? "warn" : st === "in_export" ? "ok" : "quiet";
    const tag = failed ? "Fail" : active ? `T${active.number}` : st === "off_screen" ? "Off" : "Orig";
    return `
      <button type="button" class="ls-map-tile tone-${tone}" data-ls-map-shot="${it.shot.index}" data-speaker="${esc(it.speaker)}" data-time="${it.seekTime}"
        title="Shot ${it.shot.index + 1} · ${esc(speakerLabel(it.speaker))} (${esc(tag)})">
        <strong>S${it.shot.index + 1}</strong>
        <span>${esc(tag)}</span>
      </button>`;
  }).join("");

  const diffRows = asm.changedShots.map((it) => {
    const active = activeTakeFor(data, it.key);
    const prevId = assembledTakeId(data, it.key);
    const prevLabel = prevId ? `Take ${prevId.replace(/^t/i, "")}` : "Original picture";
    const nextLabel = active ? `Take ${active.number} (${formatTakeMeta(active, it.shot)})` : "Original picture";
    return `
      <div class="ls-diff-row">
        <div class="grow">
          <div class="row align-center row-wrap">
            <strong class="small">Shot ${it.shot.index + 1} · ${esc(speakerLabel(it.speaker))}</strong>
            <span class="mono muted small">${formatClock(it.shot.start)}–${formatClock(it.shot.end)}</span>
          </div>
          <span class="muted small">${esc(prevLabel)} → <strong>${esc(nextLabel)}</strong></span>
        </div>
        <button type="button" class="btn btn-small" data-ls-map-shot="${it.shot.index}" data-speaker="${esc(it.speaker)}" data-time="${it.seekTime}">Inspect</button>
      </div>`;
  }).join("");

  return `
    <div class="ls-assembly-drawer stack-12" id="ls-assembly-drawer" ${lsState.assemblyOpen ? "" : "hidden"}>
      <div class="row align-center row-wrap">
        <h3>Fast-splice assembly map</h3>
        <span class="muted small">Splices each shot's active take onto the dubbed MP4 on CPU — no GPU re-rendering.</span>
        <span class="spacer"></span>
        ${data?.output ? '<button type="button" class="btn btn-small" data-ls-action="watch-assembly">Watch assembled video →</button>' : ""}
      </div>
      <div class="ls-timeline-map">${tiles}</div>
      ${asm.changedShots.length ? `
        <div class="ls-diff-list stack-8">
          <span class="rail-label">Changed since last export (${asm.changedShots.length})</span>
          ${diffRows}
        </div>
      ` : ""}
      <div class="row align-center row-wrap top-line">
        <span class="small muted" data-ls-render-summary>
          ${renderSummaryHtml(plan, confirmedCount, uncertainCount, offCount)}
        </span>
        <span class="spacer"></span>
        <button type="button" class="btn btn-small" data-ls-action="render" data-busy="lip-sync" data-locked="${!canRender}" ${canRender && !busy ? "" : "disabled"}>
          Render all &amp; assemble
        </button>
        <button type="button" class="btn btn-small btn-primary" data-ls-action="assemble" data-busy="lip-sync" data-locked="${!canAssemble}" ${canAssemble && !busy ? "" : "disabled"}>
          ${esc(assembleLabel)}
        </button>
      </div>
    </div>`;
}

export function onboardingHtml(app, ls, data, detectReason) {
  const detecting = !!app.runs?.["lip-sync-detect"]?.active;
  const videoUrl = data?.video_url || "";
  return `
    <div class="ls-onboarding">
      <section class="card ls-onboarding-preview">
        <div class="ls-video-stage">
          ${videoUrl
            ? `<video src="${esc(videoUrl)}" muted playsinline preload="metadata"></video>`
            : '<div class="ls-onboarding-poster">Dubbed video ready</div>'}
        </div>
        <div class="ls-onboarding-steps">
          <div class="ls-onboard-step">
            <span class="ls-step-kicker">1 · Detect once</span>
            <strong>Shots, faces &amp; speakers</strong>
            <span class="muted small">Tracks faces with YOLO + mouth motion (MAR) and Gemini speaker hints.</span>
          </div>
          <div class="ls-onboard-step">
            <span class="ls-step-kicker">2 · Per-shot takes</span>
            <strong>Fix faces &amp; render selectively</strong>
            <span class="muted small">Preview each shot with dubbed audio and mix H3, MuseTalk, LatentSync, or TBDub takes.</span>
          </div>
          <div class="ls-onboard-step">
            <span class="ls-step-kicker">3 · Fast splice</span>
            <strong>Patch MP4 without re-render</strong>
            <span class="muted small">Splices active takes onto the dubbed MP4 in seconds on CPU.</span>
          </div>
        </div>
      </section>

      <aside class="card card-pad stack-14 ls-onboarding-launch">
        <div class="stack-6">
          <span class="rail-label">Optional Step 4</span>
          <h1>Prepare lip sync for this dub</h1>
          <p class="muted small">Scans shot cuts and speaker face tracks first. No GPU lip-sync video rendering starts until you confirm faces or render shots.</p>
        </div>
        ${app.boot.lip_sync ? "" : '<p class="alert alert-info small">Face detection runs in Studio. Once scanned in Studio, you can review face assignments, switch takes, and fast-splice here in Workshop.</p>'}
        <div class="run-status" data-run="lip-sync-detect" data-dub-video="${esc(ls.video)}" ${detecting ? "" : "hidden"}>
          <span class="spinner" aria-hidden="true"></span>
          <span data-run-status role="status"></span>
          <button type="button" class="btn btn-small" data-ls-action="interrupt" data-stop="lip-sync-detect" data-kind="lip-sync-detect">Interrupt</button>
        </div>
        <div class="stack-8">
          <button type="button" class="btn ${app.boot.lip_sync ? "btn-primary" : ""}" data-ls-action="detect" data-busy="lip-sync-detect" data-locked="${!!detectReason}" ${detectReason ? `disabled title="${esc(detectReason)}"` : ""}>
            Auto detect faces &amp; speakers
          </button>
          <button type="button" class="btn ${app.boot.lip_sync ? "" : "btn-primary"}" data-ls-action="to-result">Skip to Result</button>
        </div>
      </aside>
    </div>`;
}
