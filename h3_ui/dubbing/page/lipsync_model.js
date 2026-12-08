// Lip-sync state, localStorage persistence, and shot/window/track geometry helpers.
import {esc, plural} from "./ui.js";

export const SIZE_PRESETS = [[0, 100, "All"], [8, 100, "8%+"], [15, 100, "15%+"], [25, 100, "25%+"]];
export const ENGINE_OPTIONS = [
  ["tbdub", "TBDub · V1.1", "Multilingual 512×512 Wan-DiT dubbing · 2-step Student or 30-step Teacher"],
  ["h3", "MiniMax H3", "Balanced diffusion · MediaPipe landmark mouth mask"],
  ["musetalk", "MuseTalk 1.5 · Fast", "Fast single-step 256×256 inpainting · bbox fallback"],
  ["latentsync", "LatentSync 1.6 · Quality", "High-detail 512×512 Whisper-conditioned diffusion"],
];

export const LS_SETTINGS_KEY = "h3-dubbing-lipsync-settings";

export function loadSavedLsSettings() {
  try {
    const raw = JSON.parse(localStorage.getItem(LS_SETTINGS_KEY) || "{}");
    return raw && typeof raw === "object" ? raw : {};
  } catch {
    return {};
  }
}

export function saveLsSettings() {
  try {
    localStorage.setItem(LS_SETTINGS_KEY, JSON.stringify({
      engine: lsState.engine,
      strength: lsState.strength,
      feather: lsState.feather,
      bboxShift: lsState.bboxShift,
      inferenceSteps: lsState.inferenceSteps,
      guidanceScale: lsState.guidanceScale,
      tbdubMode: lsState.tbdubMode,
      minFaceSize: lsState.minFaceSize,
      maxFaceSize: lsState.maxFaceSize,
      hideSkipped: lsState.hideSkipped,
    }));
  } catch {
    // Ignore storage errors in private browsing.
  }
}

const savedLs = loadSavedLsSettings();
const savedMinFaceSize = Number.isFinite(savedLs.minFaceSize)
  ? Math.max(0, Math.min(100, Math.round(savedLs.minFaceSize)))
  : 0;
const savedMaxFaceSize = Number.isFinite(savedLs.maxFaceSize)
  ? Math.max(savedMinFaceSize, Math.min(100, Math.round(savedLs.maxFaceSize)))
  : 100;

export const lsState = {
  targetKey: null,
  data: null,
  loading: false,
  request: null,
  saving: false,
  error: null,
  filter: "all",
  hideSkipped: Boolean(savedLs.hideSkipped),
  selectedShot: 0,
  selectedSpeaker: null,
  stageMode: "align",
  compareOriginal: false,
  compareOffset: null,
  compareResume: false,
  loopShot: true,
  sizeDrawerOpen: false,
  settingsOpen: false,
  assemblyOpen: false,
  checkedKeys: new Set(),
  shotProgressKey: null,
  renderedBatchKey: null,
  autoplayPreview: false,
  queueScrollTop: 0,
  videoTime: null,
  engine: savedLs.engine || "tbdub",
  strength: Number.isFinite(savedLs.strength) ? savedLs.strength : 0.58,
  feather: Number.isFinite(savedLs.feather) ? savedLs.feather : 6,
  bboxShift: Number.isFinite(savedLs.bboxShift) ? savedLs.bboxShift : 0,
  inferenceSteps: Number.isFinite(savedLs.inferenceSteps) ? savedLs.inferenceSteps : 20,
  guidanceScale: Number.isFinite(savedLs.guidanceScale) ? savedLs.guidanceScale : 1.5,
  tbdubMode: savedLs.tbdubMode === "teacher" ? "teacher" : "student",
  minFaceSize: savedMinFaceSize,
  maxFaceSize: savedMaxFaceSize,
  rafId: null,
  observer: null,
};

export function stopOverlayLoop() {
  if (lsState.rafId !== null) {
    cancelAnimationFrame(lsState.rafId);
    lsState.rafId = null;
  }
  lsState.observer?.disconnect();
  lsState.observer = null;
}

export function reviewTarget(app) {
  const ls = app.session?.result?.lip_sync;
  return ls?.video ? {session: app.session.id, video: ls.video, video_version: ls.video_version} : null;
}

export function isLipSyncBusy(app) {
  return !!app.runs?.auto?.active || !!app.runs?.["lip-sync"]?.active || !!app.runs?.["lip-sync-detect"]?.active;
}

export function shotBatchRun(app) {
  const run = app.runs?.["lip-sync"];
  const target = reviewTarget(app);
  return target && run?.task === "lip-sync-shots" && run.session === target.session && run.dub_video === target.video ? run : null;
}

export function shotTakeEntry(data, key) {
  const entry = data?.takes?.shots?.[key];
  return entry && typeof entry === "object"
    ? {active_take_id: entry.active_take_id || "original", recommended_take_id: entry.recommended_take_id,
      takes: Array.isArray(entry.takes) ? entry.takes : []}
    : {active_take_id: "original", takes: []};
}

export function activeTakeFor(data, key) {
  const entry = shotTakeEntry(data, key);
  if (entry.active_take_id === "original") return null;
  return entry.takes.find((tk) => tk.id === entry.active_take_id) || null;
}

export function assembledTakeId(data, key) {
  return data?.takes?.assembled?.shot_takes?.[key] || null;
}

export function shotTakeStatus(it, data) {
  const active = activeTakeFor(data, it.key);
  const assembledId = assembledTakeId(data, it.key);
  const hasAssembled = !!data?.takes?.assembled;
  if (active) {
    if (it.assignment.status === "off_screen") return "updated";
    if (active.track_id !== null && active.track_id !== undefined
        && it.assignment.track_id !== null && it.assignment.track_id !== undefined
        && Number(active.track_id) !== Number(it.assignment.track_id)) {
      return "outdated";
    }
    if (hasAssembled && assembledId === active.id) return "in_export";
    return "updated";
  }
  if (hasAssembled && assembledId) return "updated";
  if (it.assignment.status === "off_screen") return "off_screen";
  return "unrendered";
}

export function itemHasWindows(it, plan) {
  return !!(it && (getPlanIndex(plan)?.windowsByKey.get(it.key) || []).length > 0);
}

export function takeStatusBadge(it, plan, data) {
  const active = activeTakeFor(data, it.key);
  const st = shotTakeStatus(it, data);
  if (st === "outdated") return {label: `T${active.number} · Outdated`, cls: "chip chip-warn", tone: "warn"};
  if (st === "updated") {
    return active
      ? {label: `T${active.number} · Updated`, cls: "chip chip-warn", tone: "warn"}
      : {label: "Original · Updated", cls: "chip chip-warn", tone: "warn"};
  }
  if (st === "in_export") return {label: `T${active.number} · In export`, cls: "chip", tone: "ok"};
  if (st === "off_screen") return {label: "Off-screen", cls: "chip chip-quiet", tone: "quiet"};
  if (isItemSizeFiltered(it, plan)) return {label: "Size ignored", cls: "chip chip-quiet", tone: "quiet"};
  if (it.assignment.status === "uncertain") return {label: "Needs check", cls: "chip chip-warn", tone: "warn"};
  if (!itemHasWindows(it, plan)) return {label: "No solo frames", cls: "chip chip-quiet", tone: "quiet"};
  return {label: "Not rendered", cls: "chip chip-quiet", tone: "quiet"};
}

export function isSkippedItem(it, plan, data, failedByKey) {
  if (failedByKey?.has(it.key)) return false;
  const st = shotTakeStatus(it, data);
  if (st === "off_screen") return true;
  if (st === "unrendered" && (isItemSizeFiltered(it, plan) || (it.assignment.status !== "uncertain" && !itemHasWindows(it, plan)))) {
    return true;
  }
  return false;
}

export function isUncheckableItem(it, plan) {
  if (it.assignment.status === "off_screen") return true;
  if (!itemHasWindows(it, plan)) return true;
  if (isItemSizeFiltered(it, plan)) return true;
  return false;
}

export function formatEngineShort(engine) {
  if (engine === "musetalk") return "MuseTalk 1.5";
  if (engine === "latentsync") return "LatentSync 1.6";
  if (engine === "tbdub") return "TBDub";
  return "MiniMax H3";
}

export function formatEngineTiny(engine) {
  if (engine === "musetalk") return "MuseTalk";
  if (engine === "latentsync") return "LatentSync";
  if (engine === "tbdub") return "TBDub";
  return "H3";
}

export function enginePillSummary() {
  if (lsState.engine === "musetalk") {
    const shift = `${lsState.bboxShift > 0 ? "+" : ""}${lsState.bboxShift}px`;
    return `MuseTalk · ${shift} · ${lsState.feather}px`;
  }
  if (lsState.engine === "latentsync") {
    return `LatentSync · ${lsState.inferenceSteps}st · ${lsState.feather}px`;
  }
  if (lsState.engine === "tbdub") {
    const variant = lsState.tbdubMode === "teacher" ? "Teacher 30st" : "Student 2st";
    return `TBDub · ${variant} · ${lsState.feather}px`;
  }
  return `H3 · ${Number(lsState.strength).toFixed(2)} · ${lsState.feather}px`;
}

export function formatTakeMeta(take, shot) {
  const eng = formatEngineTiny(take.engine);
  const idx = (shot?.tracks || []).findIndex((t) => Number(t.track_id) === Number(take.track_id));
  const face = idx >= 0 ? `Face #${idx + 1}` : "Face";
  const detail = take.engine === "h3" && take.settings?.strength != null
    ? `${eng} ${Number(take.settings.strength).toFixed(2)}`
    : take.engine === "latentsync" && take.settings?.inference_steps != null
      ? `${eng} ${take.settings.inference_steps}st`
      : take.engine === "tbdub"
        ? `${eng} ${take.settings?.tbdub_mode === "teacher" ? "Teacher" : "Student"}`
        : eng;
  return `${detail} · ${face}`;
}

export function assemblySummary(items, data, plan = null) {
  let reused = 0;
  let updated = 0;
  let outdated = 0;
  let unrendered = 0;
  let off = 0;
  let activeTakesCount = 0;
  const changedShots = [];
  const unrenderedKeys = [];
  for (const it of items) {
    const active = activeTakeFor(data, it.key);
    if (active) activeTakesCount++;
    const st = shotTakeStatus(it, data);
    if (st === "in_export") reused++;
    else if (st === "updated") { updated++; changedShots.push(it); }
    else if (st === "outdated") { outdated++; changedShots.push(it); }
    else if (st === "off_screen") off++;
    else if (plan && isItemSizeFiltered(it, plan)) off++;
    else if (plan && it.assignment.status !== "uncertain" && !itemHasWindows(it, plan)) off++;
    else {
      unrendered++;
      if (it.assignment.status !== "off_screen" && (!plan || itemHasWindows(it, plan))) {
        unrenderedKeys.push(it.key);
      }
    }
  }
  return {
    reused, updated, outdated, unrendered, off, activeTakesCount,
    hasAssembled: !!data?.takes?.assembled,
    changedCount: updated + outdated,
    changedShots,
    unrenderedKeys,
  };
}

export function speakerLabel(speaker) {
  return (lsState.data?.speakers && lsState.data.speakers[speaker]) || speaker || "Speaker";
}

export function formatClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = (s - m * 60).toFixed(1).padStart(4, "0");
  return `${m}:${r}`;
}

export const planIndexes = new WeakMap();

export function getPlanIndex(plan) {
  if (!plan) return null;
  let idx = planIndexes.get(plan);
  if (idx) return idx;
  const assignments = new Map();
  const firstAssignmentByShot = new Map();
  const assignmentsByShot = new Map();
  for (const a of plan.assignments || []) {
    assignments.set(`${a.shot_index}:${a.speaker}`, a);
    if (!firstAssignmentByShot.has(a.shot_index)) firstAssignmentByShot.set(a.shot_index, a);
    let shotList = assignmentsByShot.get(a.shot_index);
    if (!shotList) {
      shotList = [];
      assignmentsByShot.set(a.shot_index, shotList);
    }
    shotList.push(a);
  }
  const shotsByIndex = new Map();
  let shotsSorted = true;
  let prevShotStart = -Infinity;
  for (const shot of plan.shots || []) {
    shotsByIndex.set(shot.index, shot);
    if (shot.start < prevShotStart) shotsSorted = false;
    prevShotStart = shot.start;
  }
  const windowsByKey = new Map();
  for (const win of plan.windows || []) {
    const key = `${win.shot_index}:${win.speaker}`;
    let list = windowsByKey.get(key);
    if (!list) {
      list = [];
      windowsByKey.set(key, list);
    }
    list.push(win);
  }
  let turnsSorted = true;
  let prevTurnStart = -Infinity;
  let maxTurnDuration = 0;
  for (const ln of plan.turns || []) {
    if (ln.start < prevTurnStart) turnsSorted = false;
    prevTurnStart = ln.start;
    const dur = ln.end - ln.start;
    if (dur > maxTurnDuration) maxTurnDuration = dur;
  }
  idx = {
    assignments,
    firstAssignmentByShot,
    assignmentsByShot,
    shotsByIndex,
    shotsSorted,
    windowsByKey,
    turnsSorted,
    maxTurnDuration,
    trackMedians: new WeakMap(),
  };
  planIndexes.set(plan, idx);
  return idx;
}

export function findShotAtTime(plan, idx, t) {
  const shots = plan?.shots || [];
  if (!shots.length) return null;
  if (!idx?.shotsSorted) return shots.find((s) => t >= s.start && t < s.end) || null;
  let lo = 0;
  let hi = shots.length - 1;
  let candidate = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (shots[mid].start <= t) {
      candidate = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (candidate >= 0 && t >= shots[candidate].start && t < shots[candidate].end) return shots[candidate];
  return null;
}

export function findTurnAtTime(plan, idx, t) {
  const turns = plan?.turns || [];
  if (!turns.length) return null;
  if (!idx?.turnsSorted) return turns.find((ln) => t >= ln.start && t < ln.end) || null;
  let lo = 0;
  let hi = turns.length - 1;
  let candidate = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (turns[mid].start <= t) {
      candidate = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (candidate < 0) return null;
  const minStart = t - idx.maxTurnDuration;
  let firstMatch = null;
  for (let i = candidate; i >= 0 && turns[i].start >= minStart; i--) {
    const ln = turns[i];
    if (t >= ln.start && t < ln.end) firstMatch = ln;
  }
  return firstMatch;
}

export function shotItems(plan) {
  if (!plan?.shots) return [];
  const idx = getPlanIndex(plan);
  const turns = plan.turns || [];
  const items = [];
  for (const shot of plan.shots) {
    const shotAssignments = idx?.assignmentsByShot.get(shot.index) || [];
    if (!shotAssignments.length) continue;
    const shotTurns = turns.filter((t) => Math.min(t.end, shot.end) - Math.max(t.start, shot.start) >= 0.04);
    const totalInShot = shotAssignments.length;
    shotAssignments.forEach((a, pos) => {
      const firstTurn = shotTurns.find((t) => t.speaker === a.speaker);
      items.push({
        shot,
        assignment: a,
        speaker: a.speaker,
        turnPosition: pos + 1,
        turnCount: totalInShot,
        seekTime: firstTurn
          ? (Math.max(shot.start, firstTurn.start) + Math.min(shot.end, firstTurn.end)) / 2
          : Math.max(shot.start, Math.min(shot.end - 0.001, a.reference_time ?? shot.start)),
        line: firstTurn?.text || "",
        key: `${shot.index}:${a.speaker}`,
      });
    });
  }
  return items;
}

export function assignedTrackId(assignment) {
  if (!assignment || assignment.status === "off_screen") return null;
  return assignment.track_id !== null && assignment.track_id !== undefined ? assignment.track_id : null;
}

export function isTrackInSizeRange(track, index = null, fallbackHeight = null) {
  return sizeInRange(trackMedianHeight(track, index) ?? fallbackHeight);
}

export function assignmentButtons(shot, assignment, overrides, plan = null) {
  if (!shot || !assignment) return "";
  const index = getPlanIndex(plan);
  const key = `${shot.index}:${assignment.speaker}`;
  const activeTrackId = assignedTrackId(assignment);
  const isUncertain = assignment.status === "uncertain";
  const button = (id, label, selected, title = "", tentative = false) => `<button type="button" class="btn btn-small ${selected ? (tentative ? "btn-tentative" : "btn-primary") : ""}"
    data-ls-assign="${esc(key)}" data-track-id="${id}"${title ? ` title="${esc(title)}"` : ""}>${label}</button>`;
  const buttons = [];
  let hiddenCount = 0;
  (shot.tracks || []).forEach((track, idx) => {
    const selected = activeTrackId !== null && track.track_id === activeTrackId;
    if (!selected && !isTrackInSizeRange(track, index)) {
      hiddenCount++;
      return;
    }
    const pct = formatFacePct(trackMedianHeight(track, index));
    const hint = [
      selected && isUncertain ? "Tentative match — click to confirm" : "",
      pct ? `${pct} frame height` : "",
    ].filter(Boolean).join(" · ");
    buttons.push(button(track.track_id, `Face #${idx + 1}`, selected, hint, selected && isUncertain));
  });
  buttons.push(button("off", "Off-screen / Skip", assignment.status === "off_screen"));
  if (Object.hasOwn(overrides || {}, key)) buttons.push(button("auto", "Restore automatic match", false));
  if (hiddenCount > 0) {
    buttons.push(`<button type="button" class="linkish small ls-hidden-faces-btn" data-ls-action="open-size-drawer" data-ls-hidden-faces="${hiddenCount}">${plural(hiddenCount, "face")} hidden by size</button>`);
  }
  return buttons.join("");
}

export function boxAtTime(track, time) {
  const obs = track.obs || [];
  if (!obs.length) return track.box || null;
  let lo = 0;
  let hi = obs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (obs[mid][0] < time) lo = mid + 1;
    else hi = mid;
  }
  let best = obs[lo];
  let bestDt = Math.abs(best[0] - time);
  if (lo > 0) {
    const prev = obs[lo - 1];
    const dt = Math.abs(prev[0] - time);
    if (dt < bestDt) {
      bestDt = dt;
      best = prev;
    }
  }
  if (bestDt > 1.2) return null;
  return [best[1], best[2], best[3], best[4], best[5]];
}

export function trackMedianHeight(track, index = null) {
  if (!track) return null;
  if (index?.trackMedians.has(track)) return index.trackMedians.get(track);
  let median = null;
  const obs = track.obs || [];
  if (obs.length) {
    const heights = obs.map((o) => Number(o[4])).filter(Number.isFinite).sort((a, b) => a - b);
    if (heights.length) median = heights[Math.floor(heights.length / 2)];
  }
  if (median === null) {
    const boxH = Number(track.box?.[3]);
    if (Number.isFinite(boxH)) median = boxH;
  }
  index?.trackMedians.set(track, median);
  return median;
}

export function windowFaceSize(win) {
  return typeof win.face_size === "number" && Number.isFinite(win.face_size) ? win.face_size : null;
}

export function isWindowManual(win, plan) {
  if (typeof win?.manual === "boolean") return win.manual;
  const a = getPlanIndex(plan)?.assignments.get(`${win.shot_index}:${win.speaker}`);
  return a?.status === "manual";
}

export function sizeInRange(size) {
  if (size === null) return true;
  const min = lsState.minFaceSize / 100;
  const max = lsState.maxFaceSize / 100;
  return size >= min - 1e-6 && size <= max + 1e-6;
}

export function windowInSizeRange(win, plan) {
  if (isWindowManual(win, plan)) return true;
  return sizeInRange(windowFaceSize(win));
}

export function filteredWindowsInfo(plan) {
  const wins = plan?.windows || [];
  const total = plan?.windows_count ?? wins.length;
  if (!wins.length) return {total, included: total, filtered: 0};
  const included = wins.filter((w) => windowInSizeRange(w, plan)).length;
  return {total: wins.length, included, filtered: wins.length - included};
}

export function itemFaceSize(it, plan) {
  const idx = getPlanIndex(plan);
  const wins = idx?.windowsByKey.get(it.key) || [];
  const winSizes = wins.map(windowFaceSize).filter((v) => v !== null);
  if (winSizes.length) {
    winSizes.sort((a, b) => a - b);
    return winSizes[Math.floor(winSizes.length / 2)];
  }
  if (it.assignment.track_id !== null && it.assignment.track_id !== undefined) {
    const track = (it.shot.tracks || []).find((t) => t.track_id === it.assignment.track_id);
    if (track) return trackMedianHeight(track, idx);
  }
  return null;
}

export function isItemSizeFiltered(it, plan) {
  if (it.assignment.status !== "matched") return false;
  const wins = getPlanIndex(plan)?.windowsByKey.get(it.key) || [];
  return wins.length > 0 && wins.every((w) => !windowInSizeRange(w, plan));
}

export function shotCounts(items) {
  let uncertainCount = 0;
  let confirmedCount = 0;
  let offCount = 0;
  for (const it of items) {
    if (it.assignment.status === "uncertain") uncertainCount++;
    else if (it.assignment.status === "off_screen") offCount++;
    else confirmedCount++;
  }
  return {uncertainCount, confirmedCount, offCount};
}

export function formatFacePct(size) {
  return size === null ? "" : `${Math.round(size * 100)}%`;
}

export function faceSizeShort() {
  if (lsState.minFaceSize === 0 && lsState.maxFaceSize === 100) return "All";
  return `${lsState.minFaceSize}%–${lsState.maxFaceSize}%`;
}

export function faceSizeLabel(plan) {
  const minPct = lsState.minFaceSize;
  const maxPct = lsState.maxFaceSize;
  const h = Number(plan?.height);
  const px = Number.isFinite(h) && h > 0
    ? ` (~${Math.round((minPct / 100) * h)}–${Math.round((maxPct / 100) * h)} px)`
    : "";
  return `${minPct}% – ${maxPct}%${px}`;
}

export function shotTargetDescription(it, plan) {
  if (it.assignment.status === "off_screen") return "Skipped (off-screen)";
  if (!itemHasWindows(it, plan) && it.assignment.status !== "uncertain") {
    return "Overlapping dialogue · no solo speaking frames";
  }
  const trackIdx = (it.shot.tracks || []).findIndex((t) => t.track_id === it.assignment.track_id);
  if (trackIdx < 0) return it.assignment.reason || it.assignment.source;
  const faceSize = itemFaceSize(it, plan);
  const pct = formatFacePct(faceSize);
  const manualOutside = it.assignment.status === "manual" && !sizeInRange(faceSize);
  if (isItemSizeFiltered(it, plan)) {
    return `Face #${trackIdx + 1}${pct ? ` (${pct})` : ""} · outside ${faceSizeShort()} size filter`;
  }
  return `Face #${trackIdx + 1}${pct ? ` (${pct})` : ""} · ${manualOutside ? "Manual override" : it.assignment.source}`;
}
