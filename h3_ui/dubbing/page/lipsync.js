// Step 4, Lip sync (optional): Unified Shot Studio Workbench.
// 1. Auto detect -> 2. Triage & confirm faces (live face-size filter) ->
// 3. Per-shot takes & non-destructive A/B preview -> 4. Fast-splice full video assembly.

import {api} from "./api.js";
import {esc, icon, plural, toast} from "./ui.js";

import {
  SIZE_PRESETS, ENGINE_OPTIONS, LS_SETTINGS_KEY, loadSavedLsSettings, saveLsSettings, lsState, stopOverlayLoop, reviewTarget, isLipSyncBusy, shotBatchRun, shotTakeEntry, activeTakeFor, assembledTakeId, shotTakeStatus, itemHasWindows, takeStatusBadge, isSkippedItem, isUncheckableItem, formatEngineShort, formatEngineTiny, enginePillSummary, formatTakeMeta, assemblySummary, speakerLabel, formatClock, planIndexes, getPlanIndex, findShotAtTime, findTurnAtTime, shotItems, assignedTrackId, isTrackInSizeRange, assignmentButtons, boxAtTime, trackMedianHeight, windowFaceSize, isWindowManual, sizeInRange, windowInSizeRange, filteredWindowsInfo, itemFaceSize, isItemSizeFiltered, shotCounts, formatFacePct, faceSizeShort, faceSizeLabel, shotTargetDescription,
} from "./lipsync_model.js";
import {
  renderSummaryHtml, formatSettingOut, engineSettingsHtml, detectLockedReason, renderLockedReason, failedWindowMap, stageTopHtml, speakingSpanHtml, stageHintsHtml, recoveryStripHtml, historyTakeCount, takeReviewHtml, takesPanelHtml, queueBulkHtml, assemblyDrawerHtml, onboardingHtml,
} from "./lipsync_views.js";

export async function syncLipSyncShotProgress(app) {
  const run = shotBatchRun(app);
  if (!run?.active || app.screen !== "lipsync" || !lsState.data) return;
  const progress = run.shot_progress || {};
  const key = JSON.stringify([run.id, progress]);
  if (key === lsState.shotProgressKey) return;
  const rendered = Object.values(progress).filter(({state}) => state === "rendered").length;
  const renderedKey = JSON.stringify([run.id, rendered]);
  if (rendered && renderedKey !== lsState.renderedBatchKey) {
    if (!await loadLipSyncPlan(app, {silent: true, preserveVideo: true})) return;
  } else {
    rerenderLipSync(app, {preserveVideo: true});
  }
  lsState.shotProgressKey = key;
  lsState.renderedBatchKey = renderedKey;
}

export async function loadLipSyncPlan(app, {silent = false, previewKey = null, preserveVideo = false} = {}) {
  const target = reviewTarget(app);
  if (!target) return;
  const key = JSON.stringify(target);
  if (lsState.targetKey !== key) {
    Object.assign(lsState, {
      targetKey: key, data: null, saving: false, selectedShot: 0, selectedSpeaker: null,
      stageMode: "align", compareOriginal: false, compareOffset: null, compareResume: false,
      sizeDrawerOpen: false, settingsOpen: false, assemblyOpen: false,
      checkedKeys: new Set(), shotProgressKey: null, renderedBatchKey: null, autoplayPreview: false,
      queueScrollTop: 0, videoTime: null,
    });
  }
  const request = Symbol();
  Object.assign(lsState, {request, loading: true, error: null});
  const isCurrent = () => lsState.request === request && JSON.stringify(reviewTarget(app)) === key;
  if (!silent) app.render();
  try {
    const data = await api.get("lip-sync-plan", target);
    if (isCurrent()) {
      lsState.data = data;
      if (previewKey) {
        const take = activeTakeFor(data, previewKey);
        if (take?.preview_url) {
          const sep = previewKey.indexOf(":");
          if (sep > 0) {
            lsState.selectedShot = Number(previewKey.slice(0, sep));
            lsState.selectedSpeaker = previewKey.slice(sep + 1);
            lsState.stageMode = "preview";
            lsState.compareOriginal = false;
            lsState.autoplayPreview = true;
          }
        }
      }
      return true;
    }
  } catch (error) {
    if (isCurrent()) lsState.error = error.message;
  } finally {
    if (lsState.request === request) lsState.loading = false;
    if (isCurrent() && app.screen === "lipsync") rerenderLipSync(app, {preserveVideo});
  }
}

export function renderLipSync(app) {
  const result = app.session?.result;
  const ls = result?.lip_sync;
  if (!ls?.video) {
    return `
      <div class="card card-pad stack-12">
        <h1>Lip sync</h1>
        <p class="muted">Generate a video dub first, then return here to detect speakers, confirm face alignment on the video, and render lip sync.</p>
        <div class="row"><button type="button" class="btn btn-primary" data-ls-action="to-dub">Back to Dub</button></div>
      </div>`;
  }

  const data = lsState.targetKey === JSON.stringify(reviewTarget(app)) ? lsState.data : null;
  const plan = data?.plan || null;
  const detectReason = detectLockedReason(ls, app);

  if (!plan) {
    return `
      <div class="ls-workspace stack-14">
        ${lsState.loading ? '<div class="card card-pad muted">Loading lip-sync plan…</div>' : ""}
        ${lsState.error ? `<div class="card card-pad fail-text">${esc(lsState.error)}</div>` : ""}
        ${!lsState.loading ? onboardingHtml(app, ls, data, detectReason) : ""}
      </div>`;
  }

  const items = shotItems(plan);
  const asm = assemblySummary(items, data, plan);
  const failedByKey = failedWindowMap(app);
  const {uncertainCount, confirmedCount, offCount} = shotCounts(items);
  const renderReason = renderLockedReason(ls, app, plan);
  const busy = isLipSyncBusy(app);
  const batchRun = shotBatchRun(app);
  const pendingProgress = batchRun?.active ? batchRun.shot_progress : null;
  const canRender = !!(plan.revision && !renderReason && !lsState.loading);
  const canAssemble = !!(asm.activeTakesCount > 0 && !lsState.loading);

  let attentionCount = 0;
  let pendingCount = 0;
  let readyCount = 0;
  let skippedCount = 0;
  for (const it of items) {
    const st = shotTakeStatus(it, data);
    const failed = failedByKey.has(it.key);
    const skipped = isSkippedItem(it, plan, data, failedByKey);
    if (skipped) skippedCount++;
    if (failed || st === "outdated" || it.assignment.status === "uncertain") attentionCount++;
    if (st === "updated" || st === "outdated" || (st === "unrendered" && !skipped)) pendingCount++;
    if (st === "in_export" || st === "updated") readyCount++;
  }

  const visible = items.filter((it) => {
    const st = shotTakeStatus(it, data);
    const failed = failedByKey.has(it.key);
    const skipped = isSkippedItem(it, plan, data, failedByKey);
    if (lsState.hideSkipped && skipped) return false;
    if (lsState.filter === "attention") return failed || st === "outdated" || it.assignment.status === "uncertain";
    if (lsState.filter === "pending") return st === "updated" || st === "outdated" || (st === "unrendered" && !skipped);
    if (lsState.filter === "ready") return st === "in_export" || st === "updated";
    return true;
  });

  const activeItem = items.find((it) => it.shot.index === lsState.selectedShot && (!lsState.selectedSpeaker || it.speaker === lsState.selectedSpeaker))
    || items[0] || null;
  if (activeItem) {
    lsState.selectedShot = activeItem.shot.index;
    lsState.selectedSpeaker = activeItem.speaker;
  }

  const canRenderShot = !!(
    plan.revision && app.boot.lip_sync && ls.ready && !lsState.loading
    && activeItem && activeItem.assignment.status !== "off_screen"
    && itemHasWindows(activeItem, plan)
  );

  const activeEntry = activeItem ? shotTakeEntry(data, activeItem.key) : {active_take_id: "original", takes: []};
  const activeTake = activeItem ? activeTakeFor(data, activeItem.key) : null;
  const activeStatus = activeItem ? shotTakeStatus(activeItem, data) : "unrendered";
  const hasAnyTake = activeEntry.takes.length > 0;
  const isPreviewMode = lsState.stageMode === "preview" && !!activeItem && hasAnyTake;
  const canCompare = isPreviewMode && !!activeTake?.preview_url;
  const showingOriginalCompare = canCompare && lsState.compareOriginal;
  const showingSyncedTake = canCompare && !lsState.compareOriginal;
  const stageVideoSrc = showingSyncedTake ? activeTake.preview_url : (data?.video_url || "");
  const activeFailed = activeItem ? failedByKey.get(activeItem.key) : null;

  const validKeys = new Set(items.filter((it) => !isUncheckableItem(it, plan)).map((it) => it.key));
  for (const k of Array.from(lsState.checkedKeys)) {
    if (!validKeys.has(k)) lsState.checkedKeys.delete(k);
  }
  const checkedCount = lsState.checkedKeys.size;
  const hasSizeFilter = lsState.minFaceSize > 0 || lsState.maxFaceSize < 100;

  const assembleLabel = asm.hasAssembled && asm.changedCount > 0
    ? `Update video (${plural(asm.changedCount, "shot")})`
    : asm.hasAssembled && asm.changedCount === 0
      ? "Re-assemble video"
      : `Assemble video (${plural(asm.activeTakesCount, "take")})`;

  const primaryCommandCta = asm.activeTakesCount > 0
    ? `<button type="button" class="btn btn-small ${lsState.assemblyOpen ? "btn-primary" : ""}" data-ls-action="toggle-assembly" aria-expanded="${lsState.assemblyOpen}">
        Assembly map
      </button>
      <button type="button" class="btn btn-small btn-primary" data-ls-action="assemble" data-busy="lip-sync" data-locked="${!canAssemble}" ${canAssemble && !busy ? "" : "disabled"}>
        ${esc(assembleLabel)}
      </button>`
    : `<button type="button" class="btn btn-small btn-primary" data-ls-action="render" data-busy="lip-sync" data-locked="${!canRender}" ${canRender && !busy ? "" : "disabled"}>
        Render all &amp; assemble
      </button>`;

  return `
    <div class="ls-workspace stack-12">
      <!-- Unified Studio Command Strip: Readiness + Live Face Size Filter + Assembly CTA -->
      <section class="card ls-stage-bar" aria-label="Lip sync status and assembly">
        <div class="ls-command-row">
          <div class="ls-readiness-cluster">
            <div class="ls-readiness-bar" role="img" aria-label="${asm.reused} synced, ${asm.changedCount} updated, ${failedByKey.size} failed, ${asm.unrendered} unrendered">
              ${asm.reused > 0 ? `<span class="ls-seg-reused" style="flex:${asm.reused}"></span>` : ""}
              ${asm.changedCount > 0 ? `<span class="ls-seg-updated" style="flex:${asm.changedCount}"></span>` : ""}
              ${failedByKey.size > 0 ? `<span class="ls-seg-failed" style="flex:${failedByKey.size}"></span>` : ""}
              ${asm.unrendered > 0 ? `<span class="ls-seg-unrendered" style="flex:${asm.unrendered}"></span>` : ""}
              ${asm.off > 0 ? `<span class="ls-seg-off" style="flex:${asm.off}"></span>` : ""}
            </div>
            <div class="ls-status-pills">
              ${asm.reused > 0 ? `<button type="button" class="ls-stat-pill tone-ok" data-ls-jump="ready">${asm.reused} synced</button>` : ""}
              ${asm.changedCount > 0 ? `<button type="button" class="ls-stat-pill tone-warn" data-ls-jump="pending">${asm.changedCount} updated</button>` : ""}
              ${failedByKey.size > 0 ? `<button type="button" class="ls-stat-pill tone-fail" data-ls-jump="failed">${failedByKey.size} failed</button>` : ""}
              ${uncertainCount > 0 ? `<button type="button" class="ls-stat-pill tone-warn" data-ls-jump="uncertain">${uncertainCount} check</button>` : ""}
              ${asm.reused === 0 && asm.changedCount === 0 && failedByKey.size === 0 && uncertainCount === 0
                ? `<span class="small muted">${plural(items.length, "shot")} detected</span>` : ""}
              <span class="ls-backend-tag" title="Auto-detection backend">${esc(plan.backend)}</span>
            </div>
          </div>

          <span class="ls-cmd-divider" aria-hidden="true"></span>

          <button type="button" id="ls-size-trigger" class="btn btn-small ${lsState.sizeDrawerOpen || hasSizeFilter ? "ls-pill-active" : ""}" data-ls-action="toggle-size-drawer" aria-expanded="${lsState.sizeDrawerOpen}">
            <span>Face size: <strong class="mono" data-ls-out="face-size-short">${esc(faceSizeShort())}</strong></span>
            <span class="ls-caret" aria-hidden="true">▾</span>
          </button>

          <span class="spacer"></span>

          <div class="row align-center row-wrap">
            <button type="button" class="btn btn-small" data-ls-action="detect" data-busy="lip-sync-detect" data-locked="${!!detectReason}" ${detectReason ? `disabled title="${esc(detectReason)}"` : ""}>
              Re-detect
            </button>
            ${data?.output ? '<button type="button" class="btn btn-small" data-ls-action="watch-assembly">Watch assembled video →</button>' : ""}
            ${primaryCommandCta}
          </div>
        </div>

        <!-- Inline Expandable Face Size Filter Bar (Directly above the video so overlay boxes update in view) -->
        <div class="ls-size-drawer" id="ls-size-drawer" ${lsState.sizeDrawerOpen ? "" : "hidden"}>
          <div class="row align-center row-wrap">
            <span class="field-label">Face size range <span class="mono" data-ls-out="face-size">${esc(faceSizeLabel(plan))}</span></span>
            <div class="ls-size-presets row row-wrap">
              ${SIZE_PRESETS.map(([lo, hi, label]) => `
                <button type="button" class="btn btn-small ${lsState.minFaceSize === lo && lsState.maxFaceSize === hi ? "btn-primary" : ""}"
                  data-ls-size-preset="${lo},${hi}">${label}</button>
              `).join("")}
            </div>
            <span class="spacer"></span>
            <span class="muted small">Filters video face boxes, face buttons &amp; batch selection live; manual picks stay kept.</span>
          </div>
          <div class="ls-range-dual">
            <div class="ls-range-track">
              <div class="ls-range-fill" id="ls-range-fill" style="left:${lsState.minFaceSize}%;width:${Math.max(0, lsState.maxFaceSize - lsState.minFaceSize)}%"></div>
            </div>
            <input type="range" min="0" max="100" step="1" value="${lsState.minFaceSize}" data-ls-range="min" aria-label="Minimum face height percent" style="z-index:${lsState.minFaceSize >= 95 ? 4 : 3}">
            <input type="range" min="0" max="100" step="1" value="${lsState.maxFaceSize}" data-ls-range="max" aria-label="Maximum face height percent" style="z-index:${lsState.minFaceSize >= 95 ? 3 : 4}">
          </div>
        </div>

        <!-- Inline Expandable Fast-Splice Assembly Diff Drawer -->
        ${asm.activeTakesCount > 0 ? assemblyDrawerHtml(items, data, plan, asm, failedByKey, canRender, canAssemble, assembleLabel, busy) : ""}

        <!-- Docked Live Progress Strips -->
        <div class="run-status ls-run-dock" data-run="lip-sync-detect" data-dub-video="${esc(ls.video)}" hidden>
          <span class="spinner" aria-hidden="true"></span>
          <span data-run-status role="status" class="grow"></span>
          <button type="button" class="btn btn-small" data-ls-action="interrupt" data-stop="lip-sync-detect" data-kind="lip-sync-detect">Interrupt</button>
        </div>
        <div class="run-status ls-run-dock" data-run="lip-sync" data-dub-video="${esc(ls.video)}" hidden>
          <span class="spinner" aria-hidden="true"></span>
          <span data-run-status role="status" class="grow"></span>
          <button type="button" class="btn btn-small" data-ls-action="interrupt" data-stop="lip-sync" data-kind="lip-sync">Interrupt</button>
        </div>
      </section>

      <p class="muted small" id="ls-render-reason" ${renderReason ? "" : "hidden"}>${esc(renderReason)}</p>
      ${lsState.error ? `<div class="card card-pad fail-text">${esc(lsState.error)}</div>` : ""}

      <!-- 2-Column Split Studio Workbench -->
      <div class="ls-grid">
        <!-- LEFT MAIN COLUMN: Unified Shot Stage + Inline Engine/Settings + Takes -->
        <section class="ls-main">
          <div class="card ls-player-card">
            <div class="ls-stage-top" id="ls-stage-top">
              ${stageTopHtml(activeItem, items, activeEntry, activeTake, isPreviewMode, canCompare)}
            </div>

            <div class="ls-video-stage" id="ls-video-stage">
              <video id="ls-video" src="${esc(stageVideoSrc)}" controls playsinline ${showingSyncedTake && lsState.loopShot ? "loop" : ""} preload="metadata"
                data-stage-mode="${isPreviewMode ? "preview" : "align"}"
                data-compare-orig="${showingOriginalCompare ? "true" : "false"}"
                data-seek-time="${activeItem ? activeItem.seekTime : 0}"
                data-clip-start="${activeItem ? activeItem.shot.start : 0}"
                data-clip-end="${activeItem ? activeItem.shot.end : 0}"></video>
              ${!isPreviewMode ? '<div class="ls-overlay" id="ls-overlay" aria-label="Tracked face boxes"></div><div class="ls-subtitle-bar" id="ls-subtitle" hidden></div>' : `
                <div class="ls-preview-hud">
                  <span class="ls-preview-dot ${showingSyncedTake ? "" : "orig"}"></span>
                  <span>${showingSyncedTake
                    ? `Take ${activeTake.number} · ${esc(formatTakeMeta(activeTake, activeItem.shot))}`
                    : showingOriginalCompare
                      ? `Comparing original · Take ${activeTake.number} stays active`
                      : "Original picture (Keep original in export)"}</span>
                </div>
              `}
            </div>

            <div id="ls-speaking-span">
              ${speakingSpanHtml(activeItem, plan)}
            </div>

            <!-- Unified Face Assignment + Engine Pill + Render CTA Ribbon -->
            <div class="ls-assign-bar">
              <div class="row align-center row-wrap ls-face-group">
                <span class="rail-label">Face</span>
                <div class="row row-wrap align-center" id="ls-quick-buttons" data-assign-key="${esc(activeItem?.key || "")}" data-range="${lsState.minFaceSize}-${lsState.maxFaceSize}">
                  ${assignmentButtons(activeItem?.shot, activeItem?.assignment, data.overrides, plan)}
                </div>
              </div>
              <div class="row align-center row-wrap ls-render-group">
                <span id="ls-stage-hints" class="row align-center">${stageHintsHtml(activeItem, activeStatus, plan)}</span>
                <button type="button" id="ls-engine-trigger" class="btn btn-small ${lsState.settingsOpen ? "ls-pill-active" : ""}" data-ls-action="toggle-settings" aria-expanded="${lsState.settingsOpen}" title="Choose engine and parameters for the next take">
                  <span id="ls-engine-pill-label">${esc(enginePillSummary())}</span>
                  <span class="ls-caret" aria-hidden="true">▾</span>
                </button>
                ${activeItem ? `
                  <button type="button" id="ls-render-shot-btn" class="btn btn-small btn-primary" data-ls-action="render-shot" data-shot-key="${esc(activeItem.key)}" data-busy="lip-sync" data-locked="${!canRenderShot}" ${canRenderShot && !busy ? "" : "disabled"}>
                    ${activeEntry.takes.length ? "New take" : "Render shot"}
                  </button>
                ` : ""}
              </div>
            </div>

            <!-- Inline Collapsible Next-Take Settings Drawer (Directly beside Render shot) -->
            <div class="ls-settings-drawer" id="ls-settings-drawer" ${lsState.settingsOpen ? "" : "hidden"}>
              <div class="row align-center row-wrap">
                <span class="field-label">Next-take engine</span>
                <div class="seg" role="group" aria-label="Lip-sync engine">
                  ${ENGINE_OPTIONS.map(([id, label]) => `
                    <button type="button" data-ls-engine="${id}" aria-pressed="${lsState.engine === id}">${esc(label)}</button>
                  `).join("")}
                </div>
                <span class="spacer"></span>
                <span class="muted small" id="ls-engine-desc">${(ENGINE_OPTIONS.find(([id]) => id === lsState.engine) || ENGINE_OPTIONS[0])[2]}</span>
              </div>
              <div class="ls-settings-row" id="ls-settings-row">
                ${engineSettingsHtml()}
              </div>
              <span class="muted small">Applies only to newly rendered takes; existing saved takes stay untouched.</span>
            </div>

            <!-- Contextual Failure / Size-Ignored Recovery Strip -->
            <div id="ls-recovery-slot">
              ${recoveryStripHtml(activeItem, plan, activeFailed, app)}
            </div>

            <!-- Compact Shot Takes Strip -->
            ${activeItem ? `<div class="ls-takes-panel" id="ls-takes-panel">${takesPanelHtml(activeItem, activeEntry, activeStatus, data, busy)}</div>` : ""}
          </div>
        </section>

        <!-- RIGHT RAIL: Smart Shot & Take Queue -->
        <aside class="card ls-queue" aria-label="Shots and takes queue">
          <div class="ls-queue-head stack-10">
            <div class="row align-center row-wrap">
              <h2>Shots (${items.length})</h2>
              <span class="spacer"></span>
              ${skippedCount > 0 ? `
                <button type="button" class="btn btn-small ${lsState.hideSkipped ? "ls-pill-active" : ""}" data-ls-action="toggle-hide-skipped" aria-pressed="${lsState.hideSkipped}">
                  ${lsState.hideSkipped ? `Hidden (${skippedCount})` : `Hide skipped (${skippedCount})`}
                </button>` : ""}
              <button type="button" class="btn btn-small" data-ls-action="select-unrendered">Select unrendered</button>
            </div>
            <div class="seg ls-filter-seg" role="group" aria-label="Filter shots">
              <button type="button" data-ls-filter="all" aria-pressed="${lsState.filter === "all"}">All (${items.length})</button>
              <button type="button" data-ls-filter="attention" aria-pressed="${lsState.filter === "attention"}">Attention (${attentionCount})</button>
              <button type="button" data-ls-filter="pending" aria-pressed="${lsState.filter === "pending"}">Pending (${pendingCount})</button>
              <button type="button" data-ls-filter="ready" aria-pressed="${lsState.filter === "ready"}">Ready (${readyCount})</button>
            </div>
            <div id="ls-queue-bulk-slot">
              ${queueBulkHtml(checkedCount, asm.unrenderedKeys.length, canRender, busy)}
            </div>
          </div>

          <div class="ls-queue-list">
            ${visible.map((it) => {
              const failedEntry = failedByKey.get(it.key);
              const progress = pendingProgress?.[it.key]?.state;
              const rendering = progress === "rendering";
              const badge = rendering
                ? {label: "Rendering…", cls: "chip", tone: "ok"}
                : progress === "queued"
                  ? {label: "Queued", cls: "chip chip-quiet", tone: "quiet"}
                  : failedEntry
                  ? {label: "Failed", cls: "chip chip-fail", tone: "fail"}
                  : takeStatusBadge(it, plan, data);
              const selected = activeItem && it.key === activeItem.key;
              const uncheckable = isUncheckableItem(it, plan);
              const checked = !uncheckable && lsState.checkedKeys.has(it.key);
              const tk = activeTakeFor(data, it.key);
              const shotLabel = it.turnCount > 1 ? `Shot ${it.shot.index + 1} · ${it.turnPosition}/${it.turnCount}` : `Shot ${it.shot.index + 1}`;
              const targetDesc = failedEntry
                ? `Failed: ${failedEntry.error}`
                : tk
                  ? `Take ${tk.number} · ${formatTakeMeta(tk, it.shot)}`
                  : shotTargetDescription(it, plan);
              return `
                <div class="ls-shot-row ${selected ? "selected" : ""} ${rendering ? "is-rendering" : ""}" data-ls-row-key="${esc(it.key)}">
                  <input type="checkbox" class="ls-shot-check" data-ls-check="${esc(it.key)}" ${checked ? "checked" : ""} ${uncheckable ? "disabled" : ""} aria-label="Select Shot ${it.shot.index + 1} ${esc(speakerLabel(it.speaker))}">
                  <button type="button" class="ls-shot-main" data-ls-shot="${it.shot.index}" data-ls-speaker="${esc(it.speaker)}" data-ls-time="${it.seekTime}">
                    <div class="row align-center">
                      <span class="ls-dot tone-${badge.tone}" data-ls-row-dot="${esc(it.key)}" aria-hidden="true"></span>
                      <strong class="small">${shotLabel}</strong>
                      <span class="mono muted small">${formatClock(it.shot.start)}–${formatClock(it.shot.end)}</span>
                      <span class="spacer"></span>
                      <span class="${badge.cls}" data-ls-row-badge="${esc(it.key)}">${badge.label}</span>
                    </div>
                    <div class="small ellipsis"><strong>${esc(speakerLabel(it.speaker))}</strong>${it.line ? ` · ${esc(it.line)}` : ""}</div>
                    <div class="small ${failedEntry ? "fail-text" : "muted"} ellipsis" data-ls-row-desc="${esc(it.key)}">${esc(targetDesc)}</div>
                  </button>
                </div>`;
            }).join("") || '<p class="muted small card-pad">No shots match this filter.</p>'}
          </div>
        </aside>
      </div>

      ${asm.activeTakesCount > 0 ? `
        <div class="ls-mobile-dock">
          <div class="ls-mobile-dock-meta">
            <strong class="small">${asm.changedCount > 0 ? `${plural(asm.changedCount, "shot")} changed` : `${plural(asm.activeTakesCount, "take")} ready`}</strong>
            <span class="muted small">Fast CPU splice</span>
          </div>
          <button type="button" class="btn btn-primary" data-ls-action="assemble" data-busy="lip-sync" data-locked="${!canAssemble}" ${canAssemble && !busy ? "" : "disabled"}>
            ${esc(assembleLabel)}
          </button>
        </div>
      ` : ""}
    </div>`;
}

function drawOverlay(app) {
  const video = document.getElementById("ls-video");
  const overlay = document.getElementById("ls-overlay");
  const subtitle = document.getElementById("ls-subtitle");
  const plan = lsState.data?.plan;
  if (!video || !overlay || !plan) return;
  if (!video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
  const width = video.videoWidth * scale;
  const height = video.videoHeight * scale;
  Object.assign(overlay.style, {
    left: `${(video.clientWidth - width) / 2}px`, top: `${(video.clientHeight - height) / 2}px`,
    width: `${width}px`, height: `${height}px`,
  });

  const t = Number(video.currentTime) || 0;
  const index = getPlanIndex(plan);
  const shot = findShotAtTime(plan, index, t);
  const turn = findTurnAtTime(plan, index, t);
  if (subtitle) {
    if (turn) {
      subtitle.hidden = false;
      subtitle.innerHTML = `<span class="ls-sub-spk">${esc(speakerLabel(turn.speaker))}</span> <span>${esc(turn.text)}</span>`;
    } else {
      subtitle.hidden = true;
    }
  }
  const aMap = index.assignments;
  const selected = shot?.index === lsState.selectedShot ? lsState.selectedSpeaker : null;
  const activeAssign = shot && (aMap.get(`${shot.index}:${selected}`) || aMap.get(`${shot.index}:${turn?.speaker}`)
    || index.firstAssignmentByShot.get(shot.index));
  const activeSpeaker = activeAssign?.speaker;
  const key = activeSpeaker ? `${shot.index}:${activeSpeaker}` : "";
  const buttons = document.getElementById("ls-quick-buttons");
  const rangeKey = `${lsState.minFaceSize}-${lsState.maxFaceSize}`;
  if (buttons && (buttons.dataset.assignKey !== key || buttons.dataset.range !== rangeKey)) {
    buttons.dataset.assignKey = key;
    buttons.dataset.range = rangeKey;
    buttons.innerHTML = assignmentButtons(shot, activeAssign, lsState.data.overrides, plan);
  }
  if (!shot) {
    if (overlay.childElementCount) overlay.textContent = "";
    return;
  }
  const activeTrackId = assignedTrackId(activeAssign);
  const activeWindow = key
    ? (index.windowsByKey.get(key) || []).find((win) => t >= win.start && t < win.end) || null
    : null;

  // Reuse existing box buttons keyed by shot/track so clicks complete across animation frames.
  const existing = new Map();
  for (const child of overlay.children) {
    if (child.dataset?.boxId) existing.set(child.dataset.boxId, child);
  }
  const seen = new Set();
  (shot.tracks || []).forEach((track, idx) => {
    const b = boxAtTime(track, t);
    if (!b) return;
    const [x, y, w, h] = b;
    const isSpeaking = activeTrackId !== null && track.track_id === activeTrackId;
    if (!isSpeaking && !isTrackInSizeRange(track, index, h)) return;
    const speakingWindow = isSpeaking ? activeWindow : null;
    const trackSize = (speakingWindow && windowFaceSize(speakingWindow)) ?? trackMedianHeight(track, index) ?? h;
    const pct = formatFacePct(trackSize);
    const isManual = speakingWindow ? isWindowManual(speakingWindow, plan) : activeAssign?.status === "manual";
    const inRange = speakingWindow ? sizeInRange(windowFaceSize(speakingWindow)) : sizeInRange(trackSize);
    const sizeIgnored = isSpeaking && !isManual && !inRange;
    const manualKept = isSpeaking && isManual && !inRange;
    const label = isSpeaking
      ? `${speakerLabel(activeSpeaker)} · ${pct}${sizeIgnored ? " (size ignored)" : manualKept ? " (manual)" : ""}`
      : `Face #${idx + 1} · ${pct}`;
    const boxId = `${shot.index}:${track.track_id}`;
    seen.add(boxId);
    let btn = existing.get(boxId);
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ls-face-box";
      btn.dataset.boxId = boxId;
      const tag = document.createElement("span");
      tag.className = "ls-face-tag";
      btn.appendChild(tag);
      overlay.appendChild(btn);
    }
    btn.classList.toggle("speaking", isSpeaking);
    btn.classList.toggle("size-ignored", sizeIgnored);
    btn.style.left = `${(x * 100).toFixed(2)}%`;
    btn.style.top = `${(y * 100).toFixed(2)}%`;
    btn.style.width = `${(w * 100).toFixed(2)}%`;
    btn.style.height = `${(h * 100).toFixed(2)}%`;
    if (key) {
      btn.dataset.lsAssign = key;
      btn.dataset.trackId = String(track.track_id);
    } else {
      delete btn.dataset.lsAssign;
      delete btn.dataset.trackId;
    }
    btn.disabled = !activeSpeaker;
    btn.title = `Click to assign ${speakerLabel(activeSpeaker)} to Face #${idx + 1}`;
    const tag = btn.firstElementChild;
    if (tag && tag.textContent !== label) tag.textContent = label;
  });
  for (const [boxId, node] of existing) {
    if (!seen.has(boxId)) node.remove();
  }
}

function captureQueueScroll() {
  const list = document.querySelector(".ls-queue-list");
  if (list) lsState.queueScrollTop = list.scrollTop;
}

function rerenderLipSync(app, {preserveVideo = false} = {}) {
  captureQueueScroll();
  const video = preserveVideo ? document.getElementById("ls-video") : null;
  const savedTime = video ? video.currentTime : null;
  const wasPaused = video ? video.paused : true;
  app.render();
  if (savedTime !== null) {
    const nextVideo = document.getElementById("ls-video");
    if (nextVideo && nextVideo.getAttribute("src") === video.getAttribute("src") && nextVideo.dataset.stageMode === video.dataset.stageMode) {
      const restore = () => {
        nextVideo.currentTime = savedTime;
        if (!wasPaused) nextVideo.play().catch(() => {});
        drawOverlay(app);
      };
      if (nextVideo.readyState >= 1) restore();
      else nextVideo.addEventListener("loadedmetadata", restore, {once: true});
    }
  }
}

export function afterLipSync(app) {
  stopOverlayLoop();
  const target = reviewTarget(app);
  if (app.screen !== "lipsync" || !target) return;
  if (lsState.targetKey !== JSON.stringify(target) || (!lsState.data && !lsState.loading && !lsState.error)) {
    loadLipSyncPlan(app);
    return;
  }
  const queueList = document.querySelector(".ls-queue-list");
  if (queueList) {
    queueList.scrollTop = lsState.queueScrollTop;
    queueList.addEventListener("scroll", () => {
      lsState.queueScrollTop = queueList.scrollTop;
    }, {passive: true});
  }
  const video = document.getElementById("ls-video");
  if (!video || !lsState.data?.plan) return;
  if (video.dataset.stageMode === "preview") {
    const clipStart = Number(video.dataset.clipStart) || 0;
    const clipEnd = Number(video.dataset.clipEnd) || 0;
    const isFullSource = !video.hasAttribute("loop") && clipEnd > clipStart;
    const compareOffset = lsState.compareOffset;
    const shouldResume = lsState.autoplayPreview || lsState.compareResume;
    lsState.compareOffset = null;
    lsState.compareResume = false;
    lsState.autoplayPreview = false;

    if (isFullSource) {
      const seekToStart = () => {
        const desired = compareOffset !== null
          ? Math.max(clipStart, Math.min(clipEnd - 0.05, clipStart + compareOffset))
          : clipStart;
        if (video.currentTime < clipStart || video.currentTime >= clipEnd || compareOffset !== null) {
          video.currentTime = desired;
        }
        if (shouldResume) video.play().catch(() => {});
      };
      if (video.readyState >= 1) seekToStart();
      else video.addEventListener("loadedmetadata", seekToStart, {once: true});
      video.addEventListener("timeupdate", () => {
        if (video.currentTime >= clipEnd) {
          if (lsState.loopShot) {
            video.currentTime = clipStart;
            video.play().catch(() => {});
          } else {
            video.pause();
            video.currentTime = clipStart;
          }
        }
      });
    } else {
      const startPlay = () => {
        if (compareOffset !== null && Number.isFinite(video.duration) && video.duration > 0) {
          video.currentTime = Math.max(0, Math.min(video.duration - 0.05, compareOffset));
        }
        if (shouldResume) video.play().catch(() => {});
      };
      if (video.readyState >= 1) startPlay();
      else video.addEventListener("loadedmetadata", startPlay, {once: true});
    }
    return;
  }

  const restoreAlignTime = () => {
    const targetTime = lsState.videoTime !== null ? lsState.videoTime : (Number(video.dataset.seekTime) || 0);
    if (targetTime > 0 && Math.abs(video.currentTime - targetTime) > 0.05) {
      video.currentTime = targetTime;
    }
    drawOverlay(app);
  };
  if (video.readyState >= 1) restoreAlignTime();
  else video.addEventListener("loadedmetadata", restoreAlignTime, {once: true});
  lsState.observer = new ResizeObserver(() => drawOverlay(app));
  lsState.observer.observe(video);
  const tick = () => {
    if (!video.isConnected || app.screen !== "lipsync") {
      stopOverlayLoop();
      return;
    }
    drawOverlay(app);
    if (!video.paused && !video.ended) {
      lsState.rafId = requestAnimationFrame(tick);
    } else {
      lsState.rafId = null;
    }
  };
  const rememberTime = () => {
    if (video.readyState >= 1) lsState.videoTime = video.currentTime;
  };
  video.addEventListener("play", () => { if (lsState.rafId === null) lsState.rafId = requestAnimationFrame(tick); });
  video.addEventListener("pause", () => { rememberTime(); drawOverlay(app); });
  video.addEventListener("seeked", () => { rememberTime(); drawOverlay(app); });
  video.addEventListener("timeupdate", () => { rememberTime(); if (lsState.rafId === null) drawOverlay(app); });
  video.addEventListener("resize", () => drawOverlay(app));
}

async function selectTake(app, shotKey, takeId, {remove = false} = {}) {
  const target = reviewTarget(app);
  const targetKey = JSON.stringify(target);
  if (!target || lsState.targetKey !== targetKey || lsState.loading || lsState.saving) return;
  lsState.saving = true;
  try {
    const resp = await api.post("lip-sync-take-select", {
      ...target,
      shot_key: shotKey,
      take_id: takeId,
      delete: remove,
    });
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    lsState.data = resp;
    lsState.compareOriginal = false;
    if (!remove) {
      lsState.stageMode = "preview";
      lsState.autoplayPreview = true;
    }
    rerenderLipSync(app);
    toast(remove ? "Take removed." : takeId === "original" ? "Set shot to keep original picture in export." : "Active take updated.");
  } catch (error) {
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    toast(error.message, {error: true});
  } finally {
    if (lsState.targetKey === targetKey) lsState.saving = false;
  }
}

async function clearHistoryTakes(app) {
  const target = reviewTarget(app);
  const targetKey = JSON.stringify(target);
  if (!target || lsState.targetKey !== targetKey || lsState.loading || lsState.saving || isLipSyncBusy(app)) return;
  const ok = await (app.confirmAction?.({
    title: "Clear unused lip-sync takes?",
    message: "Remove unused history takes across every shot in this dubbing project? Each shot keeps its active take.",
    confirmLabel: "Clear history takes",
    danger: true,
  }) ?? Promise.resolve(confirm("Clear unused lip-sync takes across every shot in this dubbing project? Each shot keeps only the take currently in use.")));
  if (!ok) return;
  lsState.saving = true;
  rerenderLipSync(app, {preserveVideo: true});
  try {
    const resp = await api.post("lip-sync-clear-history", target);
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    lsState.data = resp;
    lsState.compareOriginal = false;
    toast(resp.message || "Cleared history takes.");
  } catch (error) {
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    toast(error.message, {error: true});
  } finally {
    if (lsState.targetKey === targetKey) {
      lsState.saving = false;
      rerenderLipSync(app, {preserveVideo: true});
    }
  }
}

async function saveOverride(app, key, trackId) {
  const target = reviewTarget(app);
  const targetKey = JSON.stringify(target);
  const revision = lsState.data?.plan?.revision;
  if (!target || lsState.targetKey !== targetKey || !revision || lsState.loading || lsState.saving) return;
  const sep = key.indexOf(":");
  const shotIndex = Number(key.slice(0, sep));
  const speaker = key.slice(sep + 1);
  lsState.saving = true;
  try {
    const resp = await api.post("lip-sync-overrides", {
      ...target,
      plan_revision: revision,
      overrides: [{shot_index: shotIndex, speaker, ...(trackId === "auto" ? {reset: true} : {track_id: trackId})}],
    });
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    lsState.data = resp;
    lsState.selectedShot = shotIndex;
    lsState.selectedSpeaker = speaker;
    rerenderLipSync(app, {preserveVideo: true});
    toast(trackId === "auto" ? "Automatic assignment restored." : trackId === null ? `Shot ${shotIndex + 1} marked off-screen.` : `Shot ${shotIndex + 1} aligned to Face.`);
  } catch (error) {
    if (JSON.stringify(reviewTarget(app)) !== targetKey) return;
    toast(error.message, {error: true});
    await loadLipSyncPlan(app, {silent: true});
  } finally {
    if (lsState.targetKey === targetKey) lsState.saving = false;
  }
}

function patchDrawerUI() {
  const hasSizeFilter = lsState.minFaceSize > 0 || lsState.maxFaceSize < 100;
  const sizeDrawer = document.getElementById("ls-size-drawer");
  const sizeTrigger = document.getElementById("ls-size-trigger");
  if (sizeDrawer) sizeDrawer.hidden = !lsState.sizeDrawerOpen;
  if (sizeTrigger) {
    sizeTrigger.setAttribute("aria-expanded", String(lsState.sizeDrawerOpen));
    sizeTrigger.classList.toggle("ls-pill-active", lsState.sizeDrawerOpen || hasSizeFilter);
  }
  const settingsDrawer = document.getElementById("ls-settings-drawer");
  const engineTrigger = document.getElementById("ls-engine-trigger");
  if (settingsDrawer) settingsDrawer.hidden = !lsState.settingsOpen;
  if (engineTrigger) {
    engineTrigger.setAttribute("aria-expanded", String(lsState.settingsOpen));
    engineTrigger.classList.toggle("ls-pill-active", lsState.settingsOpen);
  }
  const asmDrawer = document.getElementById("ls-assembly-drawer");
  const asmBtn = document.querySelector('[data-ls-action="toggle-assembly"]');
  if (asmDrawer) asmDrawer.hidden = !lsState.assemblyOpen;
  if (asmBtn) {
    asmBtn.setAttribute("aria-expanded", String(lsState.assemblyOpen));
    asmBtn.classList.toggle("btn-primary", lsState.assemblyOpen);
  }
}

function syncFaceSizeUI(app) {
  const data = lsState.targetKey === JSON.stringify(reviewTarget(app)) ? lsState.data : null;
  const plan = data?.plan;
  if (!plan) return;
  const fill = document.getElementById("ls-range-fill");
  if (fill) {
    fill.style.left = `${lsState.minFaceSize}%`;
    fill.style.width = `${Math.max(0, lsState.maxFaceSize - lsState.minFaceSize)}%`;
  }
  const minInput = document.querySelector('[data-ls-range="min"]');
  const maxInput = document.querySelector('[data-ls-range="max"]');
  if (minInput) {
    if (Number(minInput.value) !== lsState.minFaceSize) minInput.value = String(lsState.minFaceSize);
    minInput.style.zIndex = lsState.minFaceSize >= 95 ? "4" : "3";
  }
  if (maxInput) {
    if (Number(maxInput.value) !== lsState.maxFaceSize) maxInput.value = String(lsState.maxFaceSize);
    maxInput.style.zIndex = lsState.minFaceSize >= 95 ? "3" : "4";
  }
  const out = document.querySelector('[data-ls-out="face-size"]');
  if (out) out.textContent = faceSizeLabel(plan);
  const shortOut = document.querySelector('[data-ls-out="face-size-short"]');
  if (shortOut) shortOut.textContent = faceSizeShort();
  patchDrawerUI();
  for (const btn of document.querySelectorAll("[data-ls-size-preset]")) {
    const [lo, hi] = btn.dataset.lsSizePreset.split(",").map(Number);
    btn.classList.toggle("btn-primary", lsState.minFaceSize === lo && lsState.maxFaceSize === hi);
  }
  const items = shotItems(plan);
  const {uncertainCount, confirmedCount, offCount} = shotCounts(items);
  const summary = document.querySelector("[data-ls-render-summary]");
  if (summary) summary.innerHTML = renderSummaryHtml(plan, confirmedCount, uncertainCount, offCount);
  const ls = app.session?.result?.lip_sync;
  const reason = ls ? renderLockedReason(ls, app, plan) : "";
  const reasonEl = document.getElementById("ls-render-reason");
  if (reasonEl) {
    reasonEl.textContent = reason;
    reasonEl.hidden = !reason;
  }
  const busy = isLipSyncBusy(app);
  for (const renderBtn of document.querySelectorAll('[data-ls-action="render"]')) {
    const locked = !(plan.revision && !reason && !lsState.loading);
    renderBtn.dataset.locked = String(locked);
    renderBtn.disabled = busy || locked;
  }
  const failedByKey = failedWindowMap(app);
  for (const it of items) {
    const badgeEl = document.querySelector(`[data-ls-row-badge="${CSS.escape(it.key)}"]`);
    if (badgeEl && !failedByKey.has(it.key)) {
      const badge = takeStatusBadge(it, plan, data);
      badgeEl.className = badge.cls;
      badgeEl.textContent = badge.label;
      const dotEl = document.querySelector(`[data-ls-row-dot="${CSS.escape(it.key)}"]`);
      if (dotEl) dotEl.className = `ls-dot tone-${badge.tone}`;
    }
    const descEl = document.querySelector(`[data-ls-row-desc="${CSS.escape(it.key)}"]`);
    if (descEl && !failedByKey.has(it.key)) {
      const tk = activeTakeFor(data, it.key);
      descEl.textContent = tk ? `Take ${tk.number} · ${formatTakeMeta(tk, it.shot)}` : shotTargetDescription(it, plan);
    }
    const chk = document.querySelector(`[data-ls-check="${CSS.escape(it.key)}"]`);
    if (chk) {
      const uncheckable = isUncheckableItem(it, plan);
      chk.disabled = uncheckable;
      if (uncheckable && lsState.checkedKeys.has(it.key)) {
        lsState.checkedKeys.delete(it.key);
        chk.checked = false;
      }
    }
  }
  const buttonsEl = document.getElementById("ls-quick-buttons");
  if (buttonsEl) {
    const assignKey = buttonsEl.dataset.assignKey || "";
    const sep = assignKey.indexOf(":");
    const idx = getPlanIndex(plan);
    const shot = sep > 0 ? idx?.shotsByIndex.get(Number(assignKey.slice(0, sep))) : null;
    const assign = assignKey ? idx?.assignments.get(assignKey) : null;
    buttonsEl.dataset.range = `${lsState.minFaceSize}-${lsState.maxFaceSize}`;
    buttonsEl.innerHTML = assignmentButtons(shot, assign, data.overrides, plan);
  }
  const activeItem = items.find((it) => it.shot.index === lsState.selectedShot && (!lsState.selectedSpeaker || it.speaker === lsState.selectedSpeaker)) || null;
  const recSlot = document.getElementById("ls-recovery-slot");
  if (recSlot) recSlot.innerHTML = recoveryStripHtml(activeItem, plan, activeItem ? failedByKey.get(activeItem.key) : null, app);
  patchBulkSelection(app);
  drawOverlay(app);
}

function patchBulkSelection(app) {
  const data = lsState.targetKey === JSON.stringify(reviewTarget(app)) ? lsState.data : null;
  const plan = data?.plan;
  const ls = app.session?.result?.lip_sync;
  const reason = ls && plan ? renderLockedReason(ls, app, plan) : "unavailable";
  const canRender = !!(plan?.revision && !reason && !lsState.loading);
  const busy = isLipSyncBusy(app);
  const items = shotItems(plan);
  const asm = assemblySummary(items, data, plan);
  const count = lsState.checkedKeys.size;
  const slot = document.getElementById("ls-queue-bulk-slot");
  if (slot) slot.innerHTML = queueBulkHtml(count, asm.unrenderedKeys.length, canRender, busy);
  for (const chk of document.querySelectorAll("[data-ls-check]")) {
    const shouldCheck = !chk.disabled && lsState.checkedKeys.has(chk.dataset.lsCheck);
    if (chk.checked !== shouldCheck) chk.checked = shouldCheck;
  }
}

function patchEngineUI() {
  for (const btn of document.querySelectorAll("[data-ls-engine]")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.lsEngine === lsState.engine));
  }
  const descEl = document.getElementById("ls-engine-desc");
  if (descEl) {
    descEl.innerHTML = (ENGINE_OPTIONS.find(([id]) => id === lsState.engine) || ENGINE_OPTIONS[0])[2];
  }
  const rowEl = document.getElementById("ls-settings-row");
  if (rowEl) rowEl.innerHTML = engineSettingsHtml();
  patchEngineSummaryLabels();
}

function patchEngineSummaryLabels() {
  const pill = document.getElementById("ls-engine-pill-label");
  if (pill) pill.textContent = enginePillSummary();
  const bulk = document.getElementById("ls-bulk-engine-label");
  if (bulk) bulk.textContent = `Using ${formatEngineShort(lsState.engine)}`;
  const emptyNote = document.getElementById("ls-takes-empty-note");
  if (emptyNote) emptyNote.textContent = `No takes yet — click Render shot above using ${formatEngineShort(lsState.engine)}.`;
}

function patchLoopUI() {
  const video = document.getElementById("ls-video");
  if (video && video.dataset.stageMode === "preview" && video.dataset.compareOrig !== "true") {
    video.loop = lsState.loopShot;
  }
  const btn = document.querySelector('[data-ls-action="toggle-loop"]');
  if (btn) {
    btn.classList.toggle("btn-primary", lsState.loopShot);
    btn.setAttribute("aria-pressed", String(lsState.loopShot));
  }
}

function selectShotInPlace(app, shotIndex, speaker, seekTime, {scroll = false} = {}) {
  captureQueueScroll();
  lsState.selectedShot = shotIndex;
  lsState.selectedSpeaker = speaker || null;
  lsState.videoTime = seekTime;
  lsState.compareOriginal = false;
  const data = lsState.targetKey === JSON.stringify(reviewTarget(app)) ? lsState.data : null;
  const plan = data?.plan;
  const key = `${shotIndex}:${speaker || ""}`;
  const entry = shotTakeEntry(data, key);
  if (lsState.stageMode === "preview" && !entry.takes.length) {
    lsState.stageMode = "align";
  }

  const video = document.getElementById("ls-video");
  const canPatchInPlace = !!(plan && video && lsState.stageMode === "align" && video.dataset.stageMode === "align");
  if (!canPatchInPlace) {
    app.render();
    if (scroll) {
      const row = document.querySelector(`.ls-shot-row[data-ls-row-key="${CSS.escape(key)}"]`);
      row?.scrollIntoView({block: "nearest"});
      captureQueueScroll();
    }
    return;
  }

  const items = shotItems(plan);
  const activeItem = items.find((it) => it.shot.index === shotIndex && (!speaker || it.speaker === speaker)) || null;
  const activeTake = activeItem ? activeTakeFor(data, activeItem.key) : null;
  const activeStatus = activeItem ? shotTakeStatus(activeItem, data) : "unrendered";
  const ls = app.session?.result?.lip_sync;
  const failedByKey = failedWindowMap(app);

  const stageTop = document.getElementById("ls-stage-top");
  if (stageTop) stageTop.innerHTML = stageTopHtml(activeItem, items, entry, activeTake, false, false);
  const spanEl = document.getElementById("ls-speaking-span");
  if (spanEl) spanEl.innerHTML = speakingSpanHtml(activeItem, plan);
  const buttonsEl = document.getElementById("ls-quick-buttons");
  if (buttonsEl) {
    buttonsEl.dataset.assignKey = activeItem?.key || "";
    buttonsEl.dataset.range = `${lsState.minFaceSize}-${lsState.maxFaceSize}`;
    buttonsEl.innerHTML = assignmentButtons(activeItem?.shot, activeItem?.assignment, data.overrides, plan);
  }
  const hintsEl = document.getElementById("ls-stage-hints");
  if (hintsEl) hintsEl.innerHTML = stageHintsHtml(activeItem, activeStatus, plan);
  const renderShotBtn = document.getElementById("ls-render-shot-btn");
  if (renderShotBtn && activeItem) {
    const canRenderShot = !!(
      plan.revision && app.boot?.lip_sync && ls?.ready && !lsState.loading
      && activeItem.assignment.status !== "off_screen"
      && itemHasWindows(activeItem, plan)
    );
    const busy = isLipSyncBusy(app);
    renderShotBtn.dataset.shotKey = activeItem.key;
    renderShotBtn.dataset.locked = String(!canRenderShot);
    renderShotBtn.disabled = busy || !canRenderShot;
    renderShotBtn.textContent = entry.takes.length ? "New take" : "Render shot";
  }
  const recSlot = document.getElementById("ls-recovery-slot");
  if (recSlot) recSlot.innerHTML = recoveryStripHtml(activeItem, plan, activeItem ? failedByKey.get(activeItem.key) : null, app);
  const takesEl = document.getElementById("ls-takes-panel");
  if (takesEl) takesEl.innerHTML = takesPanelHtml(activeItem, entry, activeStatus, data, isLipSyncBusy(app));
  for (const row of document.querySelectorAll(".ls-shot-row")) {
    const isSelected = row.dataset.lsRowKey === key;
    row.classList.toggle("selected", isSelected);
    if (isSelected && scroll) {
      row.scrollIntoView({block: "nearest"});
      captureQueueScroll();
    }
  }
  video.dataset.seekTime = String(seekTime);
  video.dataset.clipStart = String(activeItem ? activeItem.shot.start : 0);
  video.dataset.clipEnd = String(activeItem ? activeItem.shot.end : 0);
  const seek = () => {
    video.currentTime = seekTime;
    drawOverlay(app);
  };
  if (video.readyState >= 1) seek();
  else video.addEventListener("loadedmetadata", seek, {once: true});
}

function renderShotsPayload(app, shotKeys, {fresh = true, engineOverride = ""} = {}) {
  const target = reviewTarget(app);
  const revision = lsState.data?.plan?.revision;
  if (lsState.targetKey !== JSON.stringify(target) || !revision || lsState.saving || lsState.loading) return null;
  if (!shotKeys.length) return null;
  return {
    ...target,
    plan_revision: revision,
    shot_keys: shotKeys,
    fresh,
    engine: engineOverride || lsState.engine,
    strength: lsState.strength,
    feather: lsState.feather,
    bbox_shift: lsState.bboxShift,
    inference_steps: lsState.inferenceSteps,
    guidance_scale: lsState.guidanceScale,
    tbdub_mode: lsState.tbdubMode,
  };
}

function startShotRender(app, shotKeys, {engineOverride = ""} = {}) {
  const payload = renderShotsPayload(app, shotKeys, {fresh: true, engineOverride});
  if (!payload) return;
  app.startRun("lip-sync-shots", payload);
}

let lastLsCheckedKey = null;

export function bindLipSync(app) {
  const screen = document.getElementById("screen");
  screen.addEventListener("click", (event) => {
    if (app.screen !== "lipsync" || !app.session) return;
    const chk = event.target.closest("[data-ls-check]");
    if (!chk) return;
    const key = chk.dataset.lsCheck;
    if (event.shiftKey && lastLsCheckedKey && lastLsCheckedKey !== key) {
      const boxes = [...screen.querySelectorAll("input[data-ls-check]:not(:disabled)")];
      const a = boxes.findIndex((el) => el.dataset.lsCheck === lastLsCheckedKey);
      const b = boxes.findIndex((el) => el.dataset.lsCheck === key);
      if (a >= 0 && b >= 0) {
        const [lo, hi] = a < b ? [a, b] : [b, a];
        for (let i = lo; i <= hi; i++) {
          boxes[i].checked = chk.checked;
          if (chk.checked) lsState.checkedKeys.add(boxes[i].dataset.lsCheck);
          else lsState.checkedKeys.delete(boxes[i].dataset.lsCheck);
        }
        patchBulkSelection(app);
      }
    }
    lastLsCheckedKey = key;
  });
  screen.addEventListener("change", (event) => {
    if (app.screen !== "lipsync" || !app.session) return;
    const chk = event.target.closest("[data-ls-check]");
    if (chk) {
      const key = chk.dataset.lsCheck;
      if (chk.checked) lsState.checkedKeys.add(key);
      else lsState.checkedKeys.delete(key);
      patchBulkSelection(app);
    }
  });
  screen.addEventListener("click", async (event) => {
    if (app.screen !== "lipsync" || !app.session) return;

    const jumpBtn = event.target.closest("[data-ls-jump]");
    if (jumpBtn) {
      const kind = jumpBtn.dataset.lsJump;
      const plan = lsState.data?.plan;
      const items = shotItems(plan);
      const failedByKey = failedWindowMap(app);
      if (kind === "ready") lsState.filter = "ready";
      else if (kind === "pending") lsState.filter = "pending";
      else lsState.filter = "attention";
      let focus = null;
      if (kind === "failed") focus = items.find((it) => failedByKey.has(it.key));
      else if (kind === "uncertain") focus = items.find((it) => it.assignment.status === "uncertain");
      if (focus) {
        lsState.selectedShot = focus.shot.index;
        lsState.selectedSpeaker = focus.speaker;
        lsState.videoTime = focus.seekTime;
      }
      rerenderLipSync(app);
      return;
    }

    const compareBtn = event.target.closest("[data-ls-compare]");
    if (compareBtn) {
      const wantOrig = compareBtn.dataset.lsCompare === "original";
      if (wantOrig !== lsState.compareOriginal) {
        const video = document.getElementById("ls-video");
        if (video && video.readyState >= 1) {
          const clipStart = Number(video.dataset.clipStart) || 0;
          const wasOrig = lsState.compareOriginal;
          lsState.compareOffset = Math.max(0, video.currentTime - (wasOrig ? clipStart : 0));
          lsState.compareResume = !video.paused && !video.ended;
        }
        lsState.compareOriginal = wantOrig;
        rerenderLipSync(app);
      }
      return;
    }

    const stageBtn = event.target.closest("[data-ls-stage]");
    if (stageBtn) {
      const nextMode = stageBtn.dataset.lsStage;
      if (nextMode && nextMode !== lsState.stageMode) {
        lsState.stageMode = nextMode;
        lsState.compareOriginal = false;
        if (nextMode === "preview") lsState.autoplayPreview = true;
        rerenderLipSync(app);
      }
      return;
    }

    const pickTakeBtn = event.target.closest("[data-ls-pick-take]");
    if (pickTakeBtn) {
      await selectTake(app, pickTakeBtn.dataset.shotKey, pickTakeBtn.dataset.lsPickTake, {remove: false});
      return;
    }

    const delTakeBtn = event.target.closest("[data-ls-delete-take]");
    if (delTakeBtn) {
      await selectTake(app, delTakeBtn.dataset.shotKey, delTakeBtn.dataset.lsDeleteTake, {remove: true});
      return;
    }

    const engineBtn = event.target.closest("[data-ls-engine]");
    if (engineBtn) {
      const nextEngine = engineBtn.dataset.lsEngine;
      if (nextEngine && nextEngine !== lsState.engine) {
        lsState.engine = nextEngine;
        saveLsSettings();
        patchEngineUI();
      }
      return;
    }

    const tbdubModeBtn = event.target.closest("[data-ls-tbdub-mode]");
    if (tbdubModeBtn) {
      const nextMode = tbdubModeBtn.dataset.lsTbdubMode === "teacher" ? "teacher" : "student";
      if (nextMode !== lsState.tbdubMode) {
        lsState.tbdubMode = nextMode;
        saveLsSettings();
        for (const btn of document.querySelectorAll("[data-ls-tbdub-mode]")) {
          btn.setAttribute("aria-pressed", String(btn.dataset.lsTbdubMode === lsState.tbdubMode));
        }
        patchEngineSummaryLabels();
      }
      return;
    }

    const preset = event.target.closest("[data-ls-size-preset]");
    if (preset) {
      const [lo, hi] = preset.dataset.lsSizePreset.split(",").map(Number);
      lsState.minFaceSize = lo;
      lsState.maxFaceSize = hi;
      saveLsSettings();
      syncFaceSizeUI(app);
      return;
    }

    const filter = event.target.closest("[data-ls-filter]");
    if (filter) {
      lsState.filter = filter.dataset.lsFilter;
      rerenderLipSync(app, {preserveVideo: true});
      return;
    }

    const shotRow = event.target.closest("[data-ls-shot]");
    if (shotRow) {
      selectShotInPlace(app, Number(shotRow.dataset.lsShot), shotRow.dataset.lsSpeaker || null, Number(shotRow.dataset.lsTime) || 0);
      return;
    }

    const altShot = event.target.closest("[data-ls-speaker-tab], [data-ls-map-shot]");
    if (altShot) {
      const rawIdx = altShot.dataset.lsSpeakerTab ?? altShot.dataset.lsMapShot;
      selectShotInPlace(app, Number(rawIdx), altShot.dataset.speaker || null, Number(altShot.dataset.time) || 0, {scroll: true});
      return;
    }

    const assign = event.target.closest("[data-ls-assign]");
    if (assign) {
      const raw = assign.dataset.trackId;
      await saveOverride(app, assign.dataset.lsAssign, raw === "auto" ? "auto" : raw === "off" ? null : Number(raw));
      return;
    }

    const btn = event.target.closest("[data-ls-action]");
    if (!btn) return;
    const action = btn.dataset.lsAction;
    if (action === "to-result" || action === "watch-assembly") {
      if (action === "watch-assembly") app.playerView = {...app.playerView, video: "lipsync"};
      stopOverlayLoop();
      app.go("result");
    } else if (action === "to-dub") {
      stopOverlayLoop();
      app.go("dub");
    } else if (action === "toggle-size-drawer") {
      lsState.sizeDrawerOpen = !lsState.sizeDrawerOpen;
      patchDrawerUI();
    } else if (action === "open-size-drawer") {
      lsState.sizeDrawerOpen = true;
      patchDrawerUI();
      document.getElementById("ls-size-drawer")?.scrollIntoView({block: "nearest"});
    } else if (action === "toggle-settings") {
      lsState.settingsOpen = !lsState.settingsOpen;
      patchDrawerUI();
    } else if (action === "toggle-assembly") {
      lsState.assemblyOpen = !lsState.assemblyOpen;
      patchDrawerUI();
    } else if (action === "toggle-hide-skipped") {
      lsState.hideSkipped = !lsState.hideSkipped;
      saveLsSettings();
      rerenderLipSync(app, {preserveVideo: true});
    } else if (action === "toggle-loop") {
      lsState.loopShot = !lsState.loopShot;
      patchLoopUI();
    } else if (action === "select-unrendered") {
      const plan = lsState.data?.plan;
      const items = shotItems(plan);
      const next = new Set();
      for (const it of items) {
        if (!itemHasWindows(it, plan)) continue;
        const st = shotTakeStatus(it, lsState.data);
        if (st === "outdated" || (st === "unrendered" && !isItemSizeFiltered(it, plan))) next.add(it.key);
      }
      lsState.checkedKeys = next;
      patchBulkSelection(app);
      toast(next.size ? `Selected ${plural(next.size, "shot")}.` : "All on-screen shots already have up-to-date takes.");
    } else if (action === "clear-checked") {
      lsState.checkedKeys.clear();
      patchBulkSelection(app);
    } else if (action === "clear-history-takes") {
      await clearHistoryTakes(app);
    } else if (action === "score-takes") {
      const target = reviewTarget(app);
      const revision = lsState.data?.plan?.revision;
      if (lsState.targetKey !== JSON.stringify(target) || !revision || lsState.saving || lsState.loading || isLipSyncBusy(app)) return;
      app.startRun("lip-sync-score-takes", {...target, plan_revision: revision, shot_key: btn.dataset.shotKey, api_key: app.apiKey});
    } else if (action === "render-shot") {
      const shotKey = btn.dataset.shotKey;
      if (shotKey) startShotRender(app, [shotKey]);
    } else if (action === "retry-musetalk") {
      const shotKey = btn.dataset.shotKey;
      if (shotKey) {
        startShotRender(app, [shotKey], {engineOverride: "musetalk"});
      }
    } else if (action === "render-selected") {
      startShotRender(app, Array.from(lsState.checkedKeys));
    } else if (action === "assemble") {
      const target = reviewTarget(app);
      if (lsState.targetKey !== JSON.stringify(target) || lsState.saving || lsState.loading) return;
      app.startRun("lip-sync-assemble", {...target});
    } else if (action === "detect") {
      if (!lsState.saving && app.boot?.lip_sync && app.session?.result?.lip_sync?.ready) {
        app.startRun("lip-sync-detect", {...reviewTarget(app), api_key: app.apiKey, force: !!lsState.data?.plan});
      }
    } else if (action === "render") {
      const target = reviewTarget(app);
      const revision = lsState.data?.plan?.revision;
      if (lsState.targetKey !== JSON.stringify(target) || !revision || lsState.saving || lsState.loading) return;
      app.startRun("lip-sync", {
        ...target,
        plan_revision: revision,
        api_key: app.apiKey,
        engine: lsState.engine,
        strength: lsState.strength,
        feather: lsState.feather,
        bbox_shift: lsState.bboxShift,
        inference_steps: lsState.inferenceSteps,
        guidance_scale: lsState.guidanceScale,
        tbdub_mode: lsState.tbdubMode,
        min_face_size: lsState.minFaceSize / 100,
        max_face_size: lsState.maxFaceSize / 100,
      });
    } else if (action === "interrupt") {
      try {
        toast((await api.post("interrupt", {kind: btn.dataset.kind, session: app.session.id})).message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "prev-shot" || action === "next-shot") {
      const items = shotItems(lsState.data?.plan);
      if (!items.length) return;
      const idx = Math.max(0, items.findIndex((it) => it.shot.index === lsState.selectedShot && it.speaker === lsState.selectedSpeaker));
      const next = items[(idx + (action === "next-shot" ? 1 : -1) + items.length) % items.length];
      selectShotInPlace(app, next.shot.index, next.speaker, next.seekTime, {scroll: true});
    }
  });
  screen.addEventListener("input", (event) => {
    if (app.screen !== "lipsync") return;
    const rangeEl = event.target.closest("[data-ls-range]");
    if (rangeEl) {
      const val = Math.max(0, Math.min(100, Math.round(Number(rangeEl.value) || 0)));
      if (rangeEl.dataset.lsRange === "min") {
        lsState.minFaceSize = Math.min(val, lsState.maxFaceSize);
      } else {
        lsState.maxFaceSize = Math.max(val, lsState.minFaceSize);
      }
      saveLsSettings();
      syncFaceSizeUI(app);
      return;
    }
    const el = event.target.closest("[data-ls-setting]");
    if (!el) return;
    const key = el.dataset.lsSetting;
    lsState[key] = Number(el.value);
    saveLsSettings();
    const out = document.querySelector(`[data-ls-out="${key}"]`);
    if (out) out.textContent = formatSettingOut(key, lsState[key]);
    patchEngineSummaryLabels();
  });
}
