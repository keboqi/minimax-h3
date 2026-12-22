// Sound Stage enhanced game-dialogue subtitle & multi-character virtual host stage.
// All subtitle styles share the same cast and speaker activity.

import {createHostLoader} from "./host_loader.js";
import {activeSpeech, recentSpeech} from "./stage.js";
import {activeSoundCaptions, createUnifiedSubtitleRenderer, fitMinCanvasSize, nextSubtitleWordChange} from "./subtitle_renderer.js";

const NARRATOR_RE = /^(narrator|旁白|storyteller|story teller)$/i;
export const DEFAULT_AVATAR_HOLD = 18;
const SEAT_PAIRING_WINDOW_SEC = 18;
const SEAT_ORDER = ["left", "right", "center"];
const SPEAKER_ACCENT_PALETTE = [
  "#fde047", // warm gold
  "#7dd3fc", // sky blue
  "#f9a8d4", // rose pink
  "#86efac", // soft mint
  "#c4b5fd", // lavender
  "#fdba74", // amber peach
  "#67e8f9", // ice cyan
  "#fda4af", // coral
];

export const DIALOGUE_STYLES = [
  "classic",
  "vn",
  "rpg",
  "cinema",
  "ensemble",
  "bubble",
  "kinetic",
  "lower_third",
  "caption",
];
export const DIALOGUE_STYLE_OPTIONS = Object.freeze([
  { id: "classic", label: "Classic" },
  { id: "vn", label: "Visual Novel" },
  { id: "rpg", label: "RPG Box" },
  { id: "cinema", label: "Cinematic" },
  { id: "ensemble", label: "Ensemble Lanes" },
  { id: "bubble", label: "Speech Bubble" },
  { id: "kinetic", label: "Kinetic Pop" },
  { id: "lower_third", label: "Lower-Third" },
  { id: "caption", label: "Broadcast CC" },
]);
export const AVATAR_FREE_STYLES = new Set();
export const DEFAULT_DIALOGUE_STYLE = "cinema";
export const DEFAULT_AVATAR_SIZE = 50;

export function avatarHoldControl(value = DEFAULT_AVATAR_HOLD, disabled, onChange) {
  const group = document.createElement("fieldset");
  group.className = "dialogue-slider avatar-hold";
  group.id = "dialogue-avatar-hold";
  group.disabled = disabled;
  group.title = "Seconds to keep an idle avatar after speech ends. Set 0 to hide it immediately.";
  const input = document.createElement("input");
  input.type = "number";
  input.min = "0";
  input.max = "86400";
  input.step = "1";
  input.setAttribute("aria-label", "Avatar hold (seconds)");
  input.value = String(value);
  function commit(seconds) {
    input.value = String(seconds);
    if (seconds === value) return;
    value = seconds;
    onChange(seconds);
  }
  input.onchange = () => commit(input.validity.valid && input.value !== "" ? input.valueAsNumber : value);
  group.append("Hold", input, "s");
  for (const seconds of [0, 6, 12, DEFAULT_AVATAR_HOLD]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = seconds + "s";
    button.setAttribute("aria-label", "Set avatar hold to " + seconds + " seconds");
    button.onclick = () => commit(seconds);
    group.append(button);
  }
  return group;
}

export const DEFAULT_DIALOGUE_OPACITY = 30;

export function styleUsesAvatars(style) {
  return !AVATAR_FREE_STYLES.has(normalizeDialogueStyle(style));
}

export function isNarratorSpeaker(speaker) {
  const key = String(speaker || "").trim();
  return !key || NARRATOR_RE.test(key);
}

export function speakerAccentColor(speaker) {
  const key = String(speaker || "").trim().toLowerCase();
  if (!key || NARRATOR_RE.test(key)) return "#93c5fd";
  let hash = 0;
  for (let i = 0; i < key.length; i++) {
    hash = ((hash << 5) - hash + key.charCodeAt(i)) | 0;
  }
  return SPEAKER_ACCENT_PALETTE[Math.abs(hash) % SPEAKER_ACCENT_PALETTE.length];
}

export function dialogueFontFamily(style) {
  const norm = normalizeDialogueStyle(style);
  if (norm === "rpg") {
    return 'Georgia, "Noto Serif CJK SC", "Songti SC", "SimSun", serif';
  }
  if (norm === "caption") {
    return '"SF Mono", "Cascadia Mono", Consolas, "PingFang SC", "Microsoft YaHei", monospace';
  }
  if (norm === "kinetic") {
    return '"Segoe UI", "Helvetica Neue", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif';
  }
  if (norm === "cinema" || norm === "lower_third") {
    return 'system-ui, -apple-system, "Helvetica Neue", "PingFang SC", "Microsoft YaHei", sans-serif';
  }
  return 'system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
}

export function dialogueHighlightColors(style) {
  const norm = normalizeDialogueStyle(style);
  if (norm === "rpg") {
    return {
      spoken: "#fde68a",
      activeBg: "rgba(251, 191, 36, 0.22)",
      unspoken: "#f5ebd8",
      narrator: "#e7d7bf",
    };
  }
  if (norm === "cinema" || norm === "lower_third") {
    return {
      spoken: "#ffffff",
      activeBg: "rgba(255, 255, 255, 0.14)",
      unspoken: "rgba(241, 245, 249, 0.68)",
      unspokenUntimed: "#f8fafc",
      narrator: "rgba(241, 245, 249, 0.88)",
    };
  }
  if (norm === "bubble") {
    return {
      spoken: "#fef08a",
      activeBg: "rgba(250, 204, 21, 0.24)",
      unspoken: "#f8fafc",
      narrator: "#e2e8f0",
    };
  }
  if (norm === "kinetic") {
    return {
      spoken: "#fde047",
      activeBg: "rgba(250, 204, 21, 0.28)",
      unspoken: "#ffffff",
      narrator: "#e2e8f0",
    };
  }
  if (norm === "caption") {
    return {
      spoken: "#fde047",
      activeBg: "rgba(253, 224, 71, 0.2)",
      unspoken: "#ffffff",
      narrator: "#cbd5e1",
    };
  }
  return {
    spoken: "#8ee6cf",
    activeBg: "rgba(142, 230, 207, 0.24)",
    unspoken: "#f8fafc",
    narrator: "rgba(226, 232, 240, 0.92)",
  };
}

export function normalizeDialogueStyle(style) {
  const key = String(style || DEFAULT_DIALOGUE_STYLE).trim().toLowerCase();
  return DIALOGUE_STYLES.includes(key) ? key : DEFAULT_DIALOGUE_STYLE;
}

/** Resolve the dialogue scene (cast, active lines, primary line, sounds, sfx) at a timestamp for any subtitle style. */
export function resolveDialogueFrame(lines, avatarMap, time, style, {portrait = false, sounds = [], avatarHold} = {}) {
  const norm = normalizeDialogueStyle(style);
  const sfx = norm === "caption" ? activeSoundCaptions(sounds, time) : [];
  return {...computeStageCast(lines, avatarMap, time, norm, {portrait, avatarHold}), sounds, sfx};
}

export function detectCueReaction(text, cues = "") {
  const shared = globalThis.H3PodcastAvatar?.detectTextReaction;
  if (typeof shared === "function") {
    return shared(text, { cues, allowSingleBang: true });
  }
  const combined = `${cues || ""} ${text || ""}`;
  const question = /[?？]/.test(String(text || ""));
  if (/surpris|gasp|shock|startl|amaz|stun|disbelie|panic|震惊|惊讶|天哪|[!！]{2,}/i.test(combined)) {
    return { expr: "surprised", laugh: false, question, nod: 6 };
  }
  if (/angr|furi|shout|yell|growl|accus|生气|愤怒|气死|可恶/i.test(combined)) {
    return { expr: "angry", laugh: false, question, nod: -2 };
  }
  if (/\bshy|blush|embarrass|bashful|害羞|脸红|不好意思/i.test(combined)) {
    return { expr: "shy", laugh: false, question, nod: -2 };
  }
  if (/\bsad|sigh|regret|sorrow|crie|cry|weep|vulnerab|难过|伤心|遗憾|舍不得/i.test(combined)) {
    return { expr: "sad", laugh: false, question, nod: -3 };
  }
  if (/laugh|chuckl|giggl|smil|happ|warm|cheer|fond|tender|reliev|哈哈|笑|开心/i.test(combined)) {
    return { expr: "smile", laugh: /laugh|chuckl|giggl|哈哈/i.test(combined), question, nod: -4 };
  }
  if (/[!！]/.test(String(text || ""))) {
    return { expr: "surprised", laugh: false, question, nod: 5 };
  }
  return question ? { expr: "", laugh: false, question: true, nod: 0 } : null;
}

export function applyLineReaction(rig, line) {
  if (!rig || !line) return null;
  const reaction = detectCueReaction(line.text, line.cues || "");
  if (!reaction) return null;
  const lineDur = Number.isFinite(line.end) && Number.isFinite(line.start) ? (line.end - line.start) : 1.8;
  const dur = Math.max(1.3, Math.min(3.2, lineDur * 0.85 || 1.8));
  if (reaction.question) {
    const inward = rig.mirrored ? rig.seat : -rig.seat;
    rig.tiltImpulse = inward * 8;
    rig.questionLift = 1;
  }
  if (reaction.expr) {
    rig.triggerReaction(reaction.expr, dur, reaction.nod || 0);
    if (reaction.laugh) rig.laughTime = Math.max(rig.laughTime || 0, 0.85);
    if (reaction.expr === "shy") {
      const inward = rig.mirrored ? rig.seat : -rig.seat;
      rig.tiltImpulse = inward * 5.5;
    }
  }
  return reaction;
}

/** Build a case-insensitive lookup map from speaker name -> speaker avatar config. */
export function buildSpeakerAvatarMap(speakers) {
  const map = new Map();
  for (const spk of speakers || []) {
    const av = spk?.avatar;
    const avatarId = String(av?.avatar_id || "").trim();
    if (!avatarId || av?.enabled === false) continue;
    const names = [spk.name, spk.save_name, spk.saved_name].filter(Boolean);
    for (const nm of names) {
      const key = String(nm).trim().toLowerCase();
      if (key && !map.has(key)) {
        map.set(key, {
          name: spk.name || nm,
          avatarId,
          flipX: Boolean(av?.flip_x),
          slotIndex: Number(spk.slot || 0),
        });
      }
    }
  }
  return map;
}

export function dialogueRoster(lines, speakers) {
  const avatarMap = buildSpeakerAvatarMap(speakers);
  const ids = new Set();
  for (const line of lines) {
    const speaker = avatarMap.get(String(line.speaker || "").trim().toLowerCase());
    if (speaker) ids.add(speaker.avatarId);
  }
  return {lines, speakers, avatarMap, ids};
}

const scenes = new WeakMap();
const seating = new WeakMap();

// Assign seats once per script, independent of playhead order. Prefer opposite
// sides for frequent partners, especially when they speak over one another.
function speakerSeats(lines, avatarMap) {
  const cached = seating.get(avatarMap);
  if (cached?.lines === lines) return cached.seats;
  const partners = new Map();
  let previous = null;
  for (const line of lines) {
    const id = avatarMap.get(String(line.speaker || "").trim().toLowerCase())?.avatarId;
    if (!id) continue;
    if (!partners.has(id)) partners.set(id, new Map());
    if (previous && previous.id !== id && line.start - previous.end <= SEAT_PAIRING_WINDOW_SEC) {
      const weight = line.start < previous.end ? 4 : 1;
      for (const [a, b] of [[id, previous.id], [previous.id, id]]) {
        const counts = partners.get(a);
        counts.set(b, (counts.get(b) || 0) + weight);
      }
    }
    previous = {id, end: line.end};
  }
  const seats = new Map();
  const usage = new Map(SEAT_ORDER.map(slot => [slot, 0]));
  for (const [id, counts] of partners) {
    const cost = new Map(SEAT_ORDER.map(slot => [slot, 0]));
    for (const [partner, weight] of counts) {
      const slot = seats.get(partner);
      if (slot) cost.set(slot, cost.get(slot) + weight);
    }
    const seat = [...SEAT_ORDER].sort((a, b) => cost.get(a) - cost.get(b) || usage.get(a) - usage.get(b))[0];
    seats.set(id, seat);
    usage.set(seat, usage.get(seat) + 1);
  }
  seating.set(avatarMap, {lines, seats});
  return seats;
}

/**
 * Determine which characters are on stage at `time` and which side/slot each occupies.
 * Keeps conversing characters in stable left/right slots instead of jumping every line.
 */
export function computeStageCast(lines, avatarMap, time, style, { portrait = false, avatarHold = DEFAULT_AVATAR_HOLD } = {}) {
  const normStyle = normalizeDialogueStyle(style);
  if (!lines?.length) {
    return { cast: [], activeLines: [], primaryLine: null };
  }
  const selection = activeSpeech(lines, time);
  avatarMap ??= new Map();
  const cached = scenes.get(avatarMap);
  if (cached && cached.selection === selection && cached.style === normStyle && cached.portrait === portrait &&
      time >= cached.from && time < cached.holdEnd && cached.avatarHold === avatarHold && time - avatarHold <= cached.oldestEnd) {
    return cached.scene;
  }
  const rawActive = [];
  for (const index of selection.lit) {
    if (lines[index].end > time) rawActive.push({index, line: lines[index]});
  }
  // Deduplicate consecutive split cues of the same speaker during the 50ms lookahead
  // window (or tiny rounding overlap) so a single speaker never triggers a 2-line flicker.
  const activeLines = [];
  const bySpeaker = new Map();
  for (const entry of rawActive) {
    const spk = String(entry.line?.speaker || "").trim().toLowerCase();
    const isStarted = (Number(entry.line?.start) || 0) <= time;
    if (spk && bySpeaker.has(spk)) {
      const prevIdx = bySpeaker.get(spk);
      const prevStarted = (Number(activeLines[prevIdx].line?.start) || 0) <= time;
      // Prefer the line that has actually started at `time` (or the later one if both started).
      if (isStarted || !prevStarted) {
        activeLines[prevIdx] = entry;
      }
    } else {
      if (spk) bySpeaker.set(spk, activeLines.length);
      activeLines.push(entry);
    }
  }
  // During gaps the timeline stays lit, but the dialogue box only holds for 0.6s.
  const index = selection.active;
  const held = !activeLines.length && index >= 0 && lines[index].end + 0.6 > time;
  const holdEnd = held ? lines[index].end + 0.6 : Infinity;
  const primaryLine = activeLines.at(-1) ?? (held ? {index, line: lines[index]} : null);
  let oldestEnd = Infinity;

  const speakingSet = new Set(activeLines.map(({ line }) => String(line.speaker || "").trim().toLowerCase()));
  const seats = speakerSeats(lines, avatarMap);
  const lastSpokenAt = new Map();
  for (const i of recentSpeech(lines, time, avatarHold)) {
    const ln = lines[i];
    if (avatarHold === 0 && ln.end <= time) continue;
    const key = String(ln.speaker || "").trim().toLowerCase();
    if (!avatarMap.has(key)) continue;
    oldestEnd = Math.min(oldestEnd, ln.end);
    lastSpokenAt.set(key, Math.max(lastSpokenAt.get(key) ?? -Infinity, ln.end));
  }

  // Replace only the occupant of the incoming speaker's seat, unless two actively
  // speaking characters map to the same static seat — in that case, let the displaced
  // active speaker claim an empty or idle (non-speaking) seat so active speakers stay visible.
  const primaryKey = String(primaryLine?.line.speaker || "").trim().toLowerCase();
  const priority = key => key === primaryKey ? 2 : Number(speakingSet.has(key));
  const occupants = new Map();
  const slots = ["left", "center", "right"];
  const displacedSpeaking = [];
  for (const key of lastSpokenAt.keys()) {
    const slot = seats.get(avatarMap.get(key).avatarId);
    const old = occupants.get(slot);
    if (!old) {
      occupants.set(slot, key);
    } else if (priority(key) > priority(old) ||
        (priority(key) === priority(old) && lastSpokenAt.get(key) > lastSpokenAt.get(old))) {
      if (priority(old) > 0) displacedSpeaking.push(old);
      occupants.set(slot, key);
    } else if (priority(key) > 0) {
      displacedSpeaking.push(key);
    }
  }
  if (displacedSpeaking.length) {
    displacedSpeaking.sort((a, b) => priority(b) - priority(a) || lastSpokenAt.get(b) - lastSpokenAt.get(a));
    for (const key of displacedSpeaking) {
      const targetSlot = SEAT_ORDER.find((slot) => !occupants.has(slot))
        ?? SEAT_ORDER
          .filter((slot) => priority(occupants.get(slot)) === 0)
          .sort((a, b) => lastSpokenAt.get(occupants.get(a)) - lastSpokenAt.get(occupants.get(b)))[0];
      // Add a position for simultaneous speech when every regular seat is busy.
      const slot = targetSlot || `extra-${slots.length}`;
      if (!targetSlot) slots.push(slot);
      occupants.set(slot, key);
    }
  }
  const cast = slots.filter(slot => occupants.has(slot)).map(slot => {
    const key = occupants.get(slot);
    const info = avatarMap.get(key);
    const speaking = speakingSet.has(key);
    const isPrimary = primaryLine && String(primaryLine.line.speaker || "").trim().toLowerCase() === key;
    return {
      key,
      name: info.name,
      avatarId: info.avatarId,
      flipX: info.flipX,
      slot,
      speaking,
      highlighted: speaking || Boolean(isPrimary && !activeLines.length),
    };
  });

  const scene = {cast, activeLines, primaryLine};
  scenes.set(avatarMap, {selection, style: normStyle, portrait, avatarHold, from: time, holdEnd, oldestEnd, scene});
  return scene;
}

/** Sample lip-sync `(mouthOpen, vowel)` for a speaker at `time` from 30Hz tracks or word/syllable fallback. */
export function sampleSpeakerLip(speakerKey, time, activeLines, tracks) {
  const spkTrack = tracks?.speakers?.[speakerKey];
  if (spkTrack && Array.isArray(spkTrack.mouth) && spkTrack.mouth.length) {
    const fps = Number(tracks.fps || 30);
    const idx = Math.max(0, Math.min(spkTrack.mouth.length - 1, Math.floor(time * fps)));
    return {
      mouthOpen: Number(spkTrack.mouth[idx] || 0),
      vowel: Number(spkTrack.vowel?.[idx] || 0),
    };
  }
  // Fallback: drive smooth natural syllables from active line + word timings while track loads.
  const lineEntry = activeLines.find(({ line }) => String(line.speaker || "").trim().toLowerCase() === speakerKey);
  if (!lineEntry) return { mouthOpen: 0, vowel: 0 };
  const ln = lineEntry.line;
  const words = ln.words?.items;
  if (Array.isArray(words) && words.length) {
    const w = words.find((item) => item.start <= time && time <= item.end + 0.05);
    if (!w) return { mouthOpen: 0.05, vowel: 0 };
    const dur = Math.max(0.06, (w.end || w.start + 0.15) - w.start);
    const phase = ((time - w.start) / dur) * Math.PI;
    return {
      mouthOpen: Math.max(0.18, Math.min(0.88, Math.sin(phase) * 0.85 + 0.15)),
      vowel: Math.sin(time * 4.2 + w.start * 3.1) * 0.7,
    };
  }
  const syll = Math.max(0, Math.sin(time * 10.5) * 0.55 + Math.sin(time * 5.1) * 0.45);
  return {
    mouthOpen: Math.min(0.85, 0.14 + syll * 0.72),
    vowel: Math.sin(time * 3.7) * 0.75,
  };
}

/**
 * Live interactive Sound Stage subtitle & multi-character virtual host overlay controller.
 * Renders all subtitle styles onto a single stage canvas via the
 * Single-Authority Render Spec (subtitle_renderer.js) so preview and export never drift.
 */
export function createDialogueStage({ apiBase = "/soundstage/api", h, onHostChange, loadHost }) {
  const loader = createHostLoader({
    load: loadHost || ((id, priority) => window.H3PodcastAvatar.loadPuppet(id, apiBase, true, {priority})),
    changed: () => {
      lastDrawSig = "";
      onHostChange?.();
    },
  });
  let roster = null;
  let stageKey = "";
  let status = null;
  let rootEl = null;
  let canvasEl = null;
  let ctx = null;
  let resizeObserver = null;
  let observedStage = null;
  let renderer = null;
  let tracks = null;
  let tracksKey = "";
  let tracksLoading = "";
  const tracksCache = new Map();
  let tracksController = null;
  let rafId = 0;
  let lastPerf = 0;
  let idleClock = 0;
  let stateRef = null;
  let lastDrawSig = "";
  let lastDrawTime = -Infinity;
  let nextWordChange = Infinity;
  let cssW = 0;
  let cssH = 0;

  function syncCanvasSize(stageEl) {
    if (!canvasEl || !stageEl) return {w: 0, h: 0};
    const liveW = stageEl.clientWidth || 0;
    const liveH = stageEl.clientHeight || 0;
    if (liveW > 0 && liveH > 0) {
      cssW = liveW;
      cssH = liveH;
    }
    const cw = liveW || cssW || 640;
    const ch = liveH || cssH || 360;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const {w, h} = fitMinCanvasSize(cw * dpr, ch * dpr, 68);
    if (canvasEl.width !== w || canvasEl.height !== h) {
      canvasEl.width = w;
      canvasEl.height = h;
      lastDrawSig = "";
    }
    return {w, h};
  }

  function ensureElements(stageEl) {
    if (!stageEl) return false;
    if (rootEl && rootEl.parentElement === stageEl) return true;
    if (rootEl) {
      stageEl.append(rootEl);
    } else {
      canvasEl = document.createElement("canvas");
      canvasEl.className = "gd-stage-canvas";
      canvasEl.id = "gd-stage-canvas";
      canvasEl.setAttribute("aria-hidden", "true");
      ctx = canvasEl.getContext("2d");
      rootEl = h("div", { class: "gd-overlay", id: "gd-overlay", "data-style": DEFAULT_DIALOGUE_STYLE, hidden: true },
        canvasEl,
      );
      stageEl.append(rootEl);
    }
    if (observedStage !== stageEl) {
      resizeObserver?.disconnect();
      observedStage = stageEl;
      cssW = stageEl.clientWidth || 0;
      cssH = stageEl.clientHeight || 0;
      if (typeof ResizeObserver === "function") {
        resizeObserver = new ResizeObserver((entries) => {
          for (const entry of entries) {
            if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
              cssW = entry.contentRect.width;
              cssH = entry.contentRect.height;
              lastDrawSig = "";
              onHostChange?.();
            }
          }
        });
        resizeObserver.observe(stageEl);
      }
    }
    if (!renderer) {
      const {w, h: ch} = syncCanvasSize(stageEl);
      renderer = createUnifiedSubtitleRenderer({
        video: {
          subtitle_style: DEFAULT_DIALOGUE_STYLE,
          subtitle_size: 100,
          avatar_size: DEFAULT_AVATAR_SIZE,
          dialogue_opacity: DEFAULT_DIALOGUE_OPACITY,
        },
        tracks,
        getPuppet: (id) => loader.get(id)?.puppet || null,
        width: w || 640,
        height: ch || 360,
        fps: 30,
        live: true,
      });
    }
    return true;
  }

  async function ensureTracks(projectName, mixVersion) {
    if (!projectName || !mixVersion) return;
    const key = `${projectName}:${mixVersion}`;
    if (tracksKey === key || tracksLoading === key) return;
    if (tracksCache.has(key)) {
      const cached = tracksCache.get(key);
      tracksCache.delete(key);
      tracksCache.set(key, cached);
      tracks = cached;
      renderer?.setTracks(tracks);
      tracksKey = key;
      tracksLoading = "";
      return;
    }
    tracksController?.abort();
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    tracksController = controller;
    tracks = null;
    renderer?.setTracks(null);
    tracksKey = "";
    tracksLoading = key;
    try {
      const url = `${apiBase}/avatar-tracks?name=${encodeURIComponent(projectName)}&v=${encodeURIComponent(mixVersion)}`;
      const res = await fetch(url, controller ? { signal: controller.signal } : undefined);
      if (!res.ok) return;
      const data = await res.json();
      if (tracksLoading !== key) return;
      tracks = data;
      renderer?.setTracks(tracks);
      tracksCache.set(key, data);
      while (tracksCache.size > 16) tracksCache.delete(tracksCache.keys().next().value);
    } catch {
      // Fallback lip-sync stays active
    } finally {
      if (tracksController === controller) tracksController = null;
      // Keep fallback lip-sync for this mix instead of retrying on every playback tick.
      if (tracksLoading === key) {
        tracksKey = key;
        tracksLoading = "";
      }
    }
  }

  function clearTracks() {
    tracksController?.abort();
    tracksController = null;
    tracks = null;
    renderer?.setTracks(null);
    renderer?.resetRigs();
    tracksKey = "";
    tracksLoading = "";
    roster = null;
    lastDrawSig = "";
  }

  function paintFrame(dt, nowPlaying) {
    if (!stateRef || !rootEl || rootEl.hidden || !ctx || !canvasEl || !renderer) return;
    const {time, scene} = stateRef;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    renderer(ctx, time, scene, {
      dt,
      playing: nowPlaying,
      animTime: nowPlaying ? time : idleClock,
    });
  }

  function updateCast(style, time, lines, speakers, sounds, portrait, playing, avatarHold) {
    const newRoster = roster?.lines !== lines || roster?.speakers !== speakers;
    if (newRoster) {
      roster = dialogueRoster(lines, speakers);
      lastDrawSig = "";
    }
    const { avatarMap, ids } = roster;
    const scene = {...computeStageCast(lines, avatarMap, time, style, {portrait, avatarHold}), sounds: sounds || []};
    const unchanged = stateRef?.scene === scene && stateRef?.style === style;
    stateRef = {time, playing, style, avatarMap, scene};
    if (unchanged && !status) return;
    const onStage = scene.cast.map(entry => entry.avatarId);
    const key = onStage.join("|");
    if (styleUsesAvatars(style) && (newRoster || stageKey !== key)) {
      stageKey = key;
      loader.schedule(onStage, ids);
    }
    status = null;
    for (const entry of scene.cast) {
      const host = loader.get(entry.avatarId);
      if (host?.state === "failed") {
        status = {message: `Couldn't load ${entry.name}`, error: host.error?.message, retryId: entry.avatarId};
        break;
      }
      if (host?.state !== "ready") status ||= {message: `Loading host · ${entry.name}…`};
    }
  }

  function stopIdle() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
  }

  // Playback follows the media clock in workspace.sync. Only paused hosts
  // need their own animation callback for breathing and blinking.
  function idle(now) {
    rafId = 0;
    if (!rootEl?.isConnected || rootEl.hidden || stateRef?.playing) return;
    if (now - lastPerf >= 66) {
      const dt = Math.min(0.1, (now - lastPerf) / 1000);
      lastPerf = now;
      idleClock += dt;
      paintFrame(dt, false);
    }
    rafId = requestAnimationFrame(idle);
  }

  function sync({
    stageEl,
    style,
    subtitles,
    subtitleSize = 100,
    avatarSize = DEFAULT_AVATAR_SIZE,
    avatarHold = DEFAULT_AVATAR_HOLD,
    dialogueOpacity = DEFAULT_DIALOGUE_OPACITY,
    secondarySize = 78,
    time,
    playing,
    lines,
    speakers,
    sounds = null,
    portrait,
    projectName,
    mixVersion,
  }) {
    const normStyle = normalizeDialogueStyle(style);
    const active = Boolean(subtitles && stageEl && (lines?.length || (normStyle === "caption" && sounds?.length)));
    if (!active) {
      stopIdle();
      stateRef = null;
      lastDrawSig = "";
      if (rootEl) rootEl.hidden = true;
      status = null;
      return false;
    }
    ensureElements(stageEl);
    if (rootEl.hidden) rootEl.hidden = false;
    if (rootEl.dataset.style !== normStyle) rootEl.dataset.style = normStyle;
    const {w, h: ch} = syncCanvasSize(stageEl);
    const configChanged = renderer.setConfig({
      subtitleStyle: normStyle,
      subtitleSize,
      avatarSize,
      dialogueOpacity,
      secondarySize,
      width: w,
      height: ch,
    });
    updateCast(normStyle, time, lines, speakers, sounds, portrait, playing, avatarHold);
    if (styleUsesAvatars(normStyle) && roster.ids.size > 0) {
      ensureTracks(projectName, mixVersion);
    }
    const {scene} = stateRef;
    const readyCast = scene.cast.filter((entry) => Boolean(loader.get(entry.avatarId)?.puppet));
    const hasAnimatedCast = readyCast.length > 0;
    const linesToShow = scene.activeLines.length ? scene.activeLines : (scene.primaryLine ? [scene.primaryLine] : []);
    const hasAnimatedArrow = normStyle === "vn" && playing && linesToShow.length === 1;
    const hasSfxClock = normStyle === "caption" && Array.isArray(sounds) && sounds.length > 0;
    const sfxSig = hasSfxClock ? Math.floor(time * 4) : 0;
    const sceneSig = `${normStyle}|${renderer.configRev()}|${sfxSig}|${linesToShow.map((x) => `${x.index}:${x.line.text}:${x.line.secondary?.text || ""}`).join(",")}|${readyCast.map((c) => `${c.key}:${c.slot}:${c.speaking ? 1 : 0}:${c.highlighted ? 1 : 0}`).join(",")}`;
    const wordDirty = time >= nextWordChange || time < lastDrawTime;
    const now = performance.now();
    const elapsedMs = lastPerf ? (now - lastPerf) : 33;
    const animTick = (hasAnimatedCast || hasAnimatedArrow) && (!playing || elapsedMs >= 32);

    if (configChanged || sceneSig !== lastDrawSig || wordDirty || animTick) {
      const dt = lastPerf ? Math.max(0.001, Math.min(0.1, elapsedMs / 1000)) : 0.033;
      lastPerf = now;
      lastDrawSig = sceneSig;
      lastDrawTime = time;
      nextWordChange = nextSubtitleWordChange(linesToShow.map((x) => x.line), time, {style: normStyle, sounds});
      paintFrame(dt, playing);
    }

    if (playing || !hasAnimatedCast) stopIdle();
    else if (!rafId) rafId = requestAnimationFrame(idle);
    return true;
  }

  function destroy() {
    stopIdle();
    resizeObserver?.disconnect();
    resizeObserver = null;
    observedStage = null;
    rootEl?.remove();
    rootEl = null;
    canvasEl = null;
    ctx = null;
    renderer?.resetRigs();
    renderer = null;
    stateRef = null;
    roster = null;
    lastDrawSig = "";
    loader.clear();
  }

  return { sync, clearTracks, destroy, status: () => status, retry: () => loader.retry(status?.retryId) };
}
