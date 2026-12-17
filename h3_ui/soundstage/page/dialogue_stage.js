// Sound Stage enhanced game-dialogue subtitle & multi-character virtual host stage.
// Supports 4 styles: classic, vn (Visual Novel), rpg (RPG Portrait Box), cinema (Cinematic Letterbox).

import {createHostLoader} from "./host_loader.js";
import {activeSpeech, highlightWords, recentSpeech} from "./stage.js";

const NARRATOR_RE = /^(narrator|旁白|storyteller|story teller)$/i;
const CONVERSATION_WINDOW_SEC = 18;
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

export const DIALOGUE_STYLES = ["classic", "vn", "rpg", "cinema"];
export const DEFAULT_DIALOGUE_STYLE = "cinema";
export const DEFAULT_AVATAR_SIZE = 50;
export const DEFAULT_DIALOGUE_OPACITY = 30;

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
  if (norm === "cinema") {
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
  if (norm === "cinema") {
    return {
      spoken: "#ffffff",
      activeBg: "rgba(255, 255, 255, 0.12)",
      unspoken: "rgba(241, 245, 249, 0.66)",
      unspokenUntimed: "#f8fafc",
      narrator: "rgba(241, 245, 249, 0.88)",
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

/**
 * Determine which characters are on stage at `time` and which side/slot each occupies.
 * Keeps conversing characters in stable left/right slots instead of jumping every line.
 */
export function computeStageCast(lines, avatarMap, time, style, { portrait = false } = {}) {
  if (!lines?.length || !avatarMap || style === "classic") {
    return { cast: [], activeLines: [], primaryLine: null };
  }
  const selection = activeSpeech(lines, time);
  const cached = scenes.get(avatarMap);
  if (cached && cached.selection === selection && cached.style === style && cached.portrait === portrait &&
      time >= cached.from && time < cached.holdEnd && time - CONVERSATION_WINDOW_SEC <= cached.oldestEnd) {
    return cached.scene;
  }
  const activeLines = [];
  for (const index of selection.lit) {
    if (lines[index].end > time) activeLines.push({index, line: lines[index]});
  }
  // During gaps the timeline stays lit, but the dialogue box only holds for 0.6s.
  const index = selection.active;
  const held = !activeLines.length && index >= 0 && lines[index].end + 0.6 > time;
  const holdEnd = held ? lines[index].end + 0.6 : Infinity;
  const primaryLine = activeLines.at(-1) ?? (held ? {index, line: lines[index]} : null);
  let oldestEnd = Infinity;

  const speakingSet = new Set(activeLines.map(({ line }) => String(line.speaker || "").trim().toLowerCase()));
  const maxSlots = (style === "vn" && !portrait) ? 3 : 2;

  // Gather avatar-backed speakers active now or recently in the conversation window,
  // preserving their first-seen order in the window for stable left/right placement.
  const recentOrder = [];
  const lastSpokenAt = new Map();
  for (const i of recentSpeech(lines, time, CONVERSATION_WINDOW_SEC)) {
    const ln = lines[i];
    const key = String(ln.speaker || "").trim().toLowerCase();
    if (!avatarMap.has(key)) continue;
    oldestEnd = Math.min(oldestEnd, ln.end);
    if (!lastSpokenAt.has(key)) recentOrder.push(key);
    lastSpokenAt.set(key, ln.end);
  }

  // Pick up to maxSlots speakers: always include anyone currently speaking, then most-recently-spoken.
  let chosenKeys = [];
  for (const key of recentOrder) {
    if (speakingSet.has(key)) chosenKeys.push(key);
  }
  const others = recentOrder
    .filter((k) => !speakingSet.has(k))
    .sort((a, b) => (lastSpokenAt.get(b) || 0) - (lastSpokenAt.get(a) || 0));
  for (const key of others) {
    if (chosenKeys.length >= maxSlots) break;
    chosenKeys.push(key);
  }
  chosenKeys = chosenKeys.slice(0, maxSlots);

  // Restore stable conversation order so characters don't swap sides when taking turns.
  chosenKeys.sort((a, b) => recentOrder.indexOf(a) - recentOrder.indexOf(b));

  // Assign visual slots based on style and count.
  const slotNames = (() => {
    if (style === "cinema") {
      return chosenKeys.length === 1 ? ["right"] : ["right", "left"];
    }
    if (chosenKeys.length === 1) {
      return style === "rpg" ? ["left"] : ["left"];
    }
    if (chosenKeys.length === 2) {
      return ["left", "right"];
    }
    return ["left", "center", "right"];
  })();

  const cast = chosenKeys.map((key, idx) => {
    const info = avatarMap.get(key);
    const slot = slotNames[idx] || "left";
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
  scenes.set(avatarMap, {selection, style, portrait, from: time, holdEnd, oldestEnd, scene});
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
 * Live interactive Sound Stage game-dialogue overlay controller.
 * Manages multi-character animated canvases + styled dialogue box inside `#video-stage`.
 */
export function createDialogueStage({ apiBase = "/soundstage/api", h, wordNodes, onHostChange, loadHost }) {
  const rigs = new Map();
  const loader = createHostLoader({
    load: loadHost || ((id, priority) => window.H3PodcastAvatar.loadPuppet(id, apiBase, true, {priority})),
    changed: onHostChange,
  });
  let roster = null;
  let stageKey = "";
  let status = null;
  let rootEl = null;
  let charsEl = null;
  let boxEl = null;
  let tracks = null;
  let tracksKey = "";
  let tracksLoading = "";
  const tracksCache = new Map();
  let tracksController = null;
  let rafId = 0;
  let lastPerf = 0;
  let idleClock = 0;
  let stateRef = null;
  let lastBoxSig = "";

  function ensureElements(stageEl) {
    if (!stageEl) return false;
    if (rootEl && rootEl.parentElement === stageEl) return true;
    if (rootEl) {
      stageEl.append(rootEl);
      return true;
    }
    rigs.clear();
    stateRef = null;
    lastBoxSig = "";

    const topBar = h("div", { class: "gd-letterbox-top", "aria-hidden": "true" });
    charsEl = h("div", { class: "gd-chars", "aria-hidden": "true" });
    boxEl = h("div", { class: "gd-box", "aria-live": "off" });
    rootEl = h("div", { class: "gd-overlay", id: "gd-overlay", "data-style": DEFAULT_DIALOGUE_STYLE, hidden: true },
      topBar,
      charsEl,
      boxEl,
    );
    stageEl.append(rootEl);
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
      tracksKey = key;
      tracksLoading = "";
      return;
    }
    tracksController?.abort();
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    tracksController = controller;
    tracks = null;
    tracksKey = "";
    tracksLoading = key;
    try {
      const url = `${apiBase}/avatar-tracks?name=${encodeURIComponent(projectName)}&v=${encodeURIComponent(mixVersion)}`;
      const res = await fetch(url, controller ? { signal: controller.signal } : undefined);
      if (!res.ok) return;
      const data = await res.json();
      if (tracksLoading !== key) return;
      tracks = data;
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
    tracksKey = "";
    tracksLoading = "";
    roster = null;
  }

  function getOrCreateRig(entry) {
    const Avatar = window.H3PodcastAvatar;
    if (!Avatar?.HostRigState || !Avatar?.PuppetCanvasRenderer) return null;
    let rec = rigs.get(entry.key);
    if (!rec) {
      const canvas = document.createElement("canvas");
      canvas.className = "gd-char-canvas";
      const nameplate = h("span", { class: "gd-char-nameplate" }, entry.name);
      const slotEl = h("div", { class: "gd-char-slot", "data-slot": entry.slot }, canvas, nameplate);
      const seat = entry.slot === "right" ? 1 : -1;
      const seed = (entry.key.charCodeAt(0) || 1) * 0.73 + rigs.size * 1.41;
      const rig = new Avatar.HostRigState(seat, seed);
      const renderer = new Avatar.PuppetCanvasRenderer(canvas);
      rec = { rig, renderer, canvas, slotEl, nameplate, lastLineIdx: -1 };
      rigs.set(entry.key, rec);
      charsEl?.append(slotEl);
    }
    if (rec.nameplate.textContent !== entry.name) rec.nameplate.textContent = entry.name;
    // Right-side characters naturally face left toward left-side speakers unless flipped.
    const autoFlip = entry.slot === "right" ? !entry.flipX : Boolean(entry.flipX);
    rec.renderer.flipX = autoFlip;
    rec.rig.seat = entry.slot === "right" ? 1 : -1;

    const puppet = loader.get(entry.avatarId)?.puppet;
    if (rec.renderer.puppet !== puppet) {
      rec.renderer.setPuppet(puppet, { flipX: autoFlip });
      rec.lastLineIdx = -1;
    }
    return rec;
  }

  function renderDialogueBox(style, activeLines, primaryLine, time, avatarMap, cast = []) {
    const linesToShow = activeLines.length ? activeLines : (primaryLine ? [primaryLine] : []);
    if (!linesToShow.length) {
      boxEl.hidden = true;
      lastBoxSig = "";
      return;
    }
    boxEl.hidden = false;
    const onStageKeys = cast.map((c) => c.key).join(",");
    const sig = `${style}|${onStageKeys}|${linesToShow.map((x) => x.index).join(",")}`;
    if (sig !== lastBoxSig) {
      lastBoxSig = sig;
      const single = linesToShow.length === 1;
      const primary = linesToShow[0].line;
      const spkKey = String(primary.speaker || "").trim().toLowerCase();
      const isNarrator = isNarratorSpeaker(primary.speaker);
      const onStage = cast.some((c) => c.key === spkKey);
      const accent = speakerAccentColor(primary.speaker);
      const hasWords = Boolean(primary.words?.items?.length);
      boxEl.style.setProperty("--gd-speaker-accent", accent);
      boxEl.classList.toggle("is-narrator", single && isNarrator);
      boxEl.classList.toggle("is-multi", !single);
      boxEl.classList.toggle("has-words", single && hasWords);
      boxEl.classList.toggle("has-onstage-speaker", single && onStage);

      if (single) {
        const children = [];
        if (style === "vn") {
          if (!isNarrator && primary.speaker) {
            children.push(h("div", { class: "gd-nameplate-tab" }, primary.speaker));
          }
          children.push(h("div", { class: "gd-dialogue-text" }, ...wordNodes(primary)));
          children.push(h("span", { class: "gd-continue-arrow", "aria-hidden": "true" }, "▾"));
        } else if (style === "rpg") {
          if (!onStage && !isNarrator && primary.speaker) {
            children.push(h("div", { class: "gd-speaker-name" }, primary.speaker));
          }
          children.push(h("div", { class: "gd-dialogue-text" }, ...wordNodes(primary)));
        } else {
          // Cinematic: tracked-out eyebrow for named speakers, clean centered/safe-area dialogue, no arrow.
          if (!isNarrator && primary.speaker) {
            children.push(h("div", { class: "gd-speaker-name" }, primary.speaker));
          }
          children.push(h("div", { class: "gd-dialogue-text" }, ...wordNodes(primary)));
        }
        boxEl.replaceChildren(...children);
      } else {
        boxEl.replaceChildren(
          h("div", { class: "gd-multi-lines" },
            linesToShow.map(({ line }) =>
              h("div", { class: "gd-multi-row" },
                isNarratorSpeaker(line.speaker)
                  ? null
                  : h("strong", {
                      class: "gd-multi-speaker",
                      style: `color:${speakerAccentColor(line.speaker)}`,
                    }, `${line.speaker}: `),
                h("span", { class: "gd-multi-text" }, ...wordNodes(line)),
              ),
            ),
          ),
        );
      }
    }
    highlightWords(boxEl, time);
  }

  function stepFrame(dt, nowPlaying) {
    if (!stateRef || !rootEl || rootEl.hidden) return;
    const {time, scene: {cast, activeLines}} = stateRef;

    // Check if anyone else is speaking (for listening reactions).
    const anySpeaking = activeLines.length > 0;
    const anyMouth = anySpeaking ? 0.45 : 0;

    for (const entry of cast) {
      if (!loader.get(entry.avatarId)?.puppet) continue;
      const rec = getOrCreateRig(entry);
      if (!rec) continue;
      rec.slotEl.hidden = false;
      rec.slotEl.classList.remove("is-leaving");
      if (rec.slotEl.dataset.slot !== entry.slot) rec.slotEl.dataset.slot = entry.slot;
      rec.slotEl.classList.toggle("is-speaking", entry.speaking);
      rec.slotEl.classList.toggle("is-dimmed", !entry.highlighted);

      // Trigger expression & performance cue reaction on new line start
      const spkLine = activeLines.find(({ line }) => String(line.speaker || "").trim().toLowerCase() === entry.key);
      if (spkLine && rec.lastLineIdx !== spkLine.index) {
        rec.lastLineIdx = spkLine.index;
        applyLineReaction(rec.rig, spkLine.line);
      }

      const selfIn = (nowPlaying && entry.speaking)
        ? sampleSpeakerLip(entry.key, time, activeLines, tracks)
        : { mouthOpen: 0, vowel: 0 };
      const partnerIn = (!entry.speaking && nowPlaying && anySpeaking)
        ? { mouthOpen: anyMouth, vowel: 0 }
        : { mouthOpen: 0, vowel: 0 };

      rec.rig.mirrored = rec.renderer.flipX;
      rec.rig.step(dt, nowPlaying ? time : idleClock, selfIn, partnerIn);
      rec.renderer.render(rec.rig, { speakingGlow: entry.speaking ? rec.rig.speechEnergy : 0 });
    }
  }

  function updateCast(style, time, lines, speakers, portrait, playing) {
    const newRoster = roster?.lines !== lines || roster?.speakers !== speakers;
    if (newRoster) {
      roster = dialogueRoster(lines, speakers);
      lastBoxSig = "";
    }
    const { avatarMap, ids } = roster;
    const scene = computeStageCast(lines, avatarMap, time, style, { portrait });
    const unchanged = stateRef?.scene === scene;
    stateRef = {time, playing, avatarMap, scene};
    if (unchanged && !status) return;
    rootEl.classList.toggle("has-left-char", scene.cast.some(c => c.slot === "left"));
    rootEl.classList.toggle("has-right-char", scene.cast.some(c => c.slot === "right"));
    const onStage = scene.cast.map(entry => entry.avatarId);
    const key = onStage.join("|");
    if (newRoster || stageKey !== key) {
      stageKey = key;
      loader.schedule(onStage, ids);
    }
    // A late result must never put an earlier speaker back into a reused slot.
    for (const [speaker, rec] of rigs) {
      const entry = scene.cast.find(item => item.key === speaker);
      rec.slotEl.hidden = !entry || !loader.get(entry.avatarId)?.puppet;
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
      stepFrame(dt, false);
    }
    rafId = requestAnimationFrame(idle);
  }

  function sync({ stageEl, style, subtitles, time, playing, lines, speakers, portrait, projectName, mixVersion }) {
    const normStyle = normalizeDialogueStyle(style);
    const active = Boolean(subtitles && normStyle !== "classic" && stageEl && lines?.length);
    if (!active) {
      stopIdle();
      stateRef = null;
      if (rootEl) rootEl.hidden = true;
      status = null;
      return false;
    }
    ensureElements(stageEl);
    if (rootEl.hidden) rootEl.hidden = false;
    if (rootEl.dataset.style !== normStyle) rootEl.dataset.style = normStyle;
    const isPortrait = Boolean(portrait);
    if (rootEl.classList.contains("is-portrait") !== isPortrait) rootEl.classList.toggle("is-portrait", isPortrait);
    const prevScene = stateRef?.scene;
    updateCast(normStyle, time, lines, speakers, portrait, playing);
    if (roster.ids.size > 0) {
      ensureTracks(projectName, mixVersion);
    }
    if (stateRef.scene.cast.length) {
      const now = performance.now();
      const elapsedMs = lastPerf ? (now - lastPerf) : 33;
      const sceneChanged = prevScene !== stateRef.scene;
      // Match the 30Hz lip-sync track cadence during continuous playback so avatar canvas
      // redraws don't compete with 60fps+ video/WebGPU compositing.
      if (!playing || sceneChanged || elapsedMs >= 32) {
        const dt = lastPerf ? Math.max(0.001, Math.min(0.1, elapsedMs / 1000)) : 0.033;
        lastPerf = now;
        stepFrame(dt, playing);
      }
    }
    renderDialogueBox(normStyle, stateRef.scene.activeLines, stateRef.scene.primaryLine, time, stateRef.avatarMap, stateRef.scene.cast);
    if (playing || !stateRef.scene.cast.length) stopIdle();
    else if (!rafId) rafId = requestAnimationFrame(idle);
    return true;
  }

  function destroy() {
    stopIdle();
    rootEl?.remove();
    rootEl = null;
    charsEl = null;
    boxEl = null;
    rigs.clear();
    stateRef = null;
    roster = null;
    loader.clear();
  }

  return { sync, clearTracks, destroy, status: () => status, retry: () => loader.retry(status?.retryId) };
}
