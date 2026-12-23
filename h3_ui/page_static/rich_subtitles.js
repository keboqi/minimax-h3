"use strict";
// Unified Rich Subtitle Engine (`/page-common/rich_subtitles.js`)
// Single-Authority Render Spec & Unified Canvas Renderer for all 9 subtitle styles:
//   classic, vn, rpg, cinema, ensemble, bubble, kinetic, lower_third, caption.
// Supports:
//   - Avatar ON/OFF, per-speaker avatars OR single-avatar mode (when no speaker separation)
//   - Speaker ON/OFF, defaulting unnamed speakers to "Narrator" when Speaker is ON
//   - Bilingual / Dual-row captions (with independent word-level karaoke timing)
//   - Karaoke word-highlight ON/OFF, Box Opacity (0-100%), Size (50-200%), Avatar Size (50-160%)
//   - Auto-adapting layout across all 8 rich styles for portrait/landscape, avatar/no-avatar, speaker/no-speaker.
// Works synchronously in browsers (`window.H3RichSubtitles`) and in Node.js (`module.exports`).

((globalScope) => {
  const NARRATOR_RE = /^(narrator|旁白|storyteller|story teller)$/i;
  const DEFAULT_AVATAR_HOLD = 18;
  const SEAT_PAIRING_WINDOW_SEC = 18;
  const SEAT_ORDER = ["left", "right", "center"];
  const DEFAULT_SPEAKER_NAME = "Narrator";
  const DEFAULT_AVATAR_SIZE = 50;
  const DEFAULT_DIALOGUE_OPACITY = 30;
  const DEFAULT_CLASSIC_OPACITY = 66;
  const DEFAULT_DIALOGUE_STYLE = "classic";
  const DEFAULT_SECONDARY_SIZE = 78;
  const TRANSLATION_DISPLAY_MODES = Object.freeze(["original", "bilingual", "translated"]);
  const BILINGUAL_ORDERS = Object.freeze(["original_first", "translation_first"]);
  const TRANSLATION_DISPLAY_ALIASES = Object.freeze({
    source: "original",
    both: "bilingual",
    translation: "translated",
  });

  function normalizeTranslationDisplay(value, fallback = "bilingual") {
    const raw = String(value || "").trim().toLowerCase();
    const mapped = TRANSLATION_DISPLAY_ALIASES[raw] || raw;
    return TRANSLATION_DISPLAY_MODES.includes(mapped) ? mapped : fallback;
  }

  function normalizeBilingualOrder(value, fallback = "original_first") {
    const raw = String(value || "").trim().toLowerCase();
    return BILINGUAL_ORDERS.includes(raw) ? raw : fallback;
  }

  const SPEAKER_ACCENT_PALETTE = Object.freeze([
    "#fde047", // warm gold
    "#7dd3fc", // sky blue
    "#f9a8d4", // rose pink
    "#86efac", // soft mint
    "#c4b5fd", // lavender
    "#fdba74", // amber peach
    "#67e8f9", // ice cyan
    "#fda4af", // coral
  ]);

  const DIALOGUE_STYLE_OPTIONS = Object.freeze([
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

  const DIALOGUE_STYLES = Object.freeze(DIALOGUE_STYLE_OPTIONS.map(({ id }) => id));

  function defaultSubtitleOpacity(style) {
    return style === "classic" ? DEFAULT_CLASSIC_OPACITY : DEFAULT_DIALOGUE_OPACITY;
  }

  function videoSubtitleOptions(options = {}) {
    const style = normalizeDialogueStyle(options.style, DEFAULT_DIALOGUE_STYLE);
    const rawSecSize = Number(options.secondary_size ?? options.secondarySize ?? DEFAULT_SECONDARY_SIZE);
    const secondary_size = Number.isFinite(rawSecSize) ? Math.max(60, Math.min(110, Math.round(rawSecSize))) : DEFAULT_SECONDARY_SIZE;
    return {
      style,
      size: Number(options.size ?? 100),
      opacity: Number(options.opacity ?? (options.backdrop == null
        ? defaultSubtitleOpacity(style) : options.backdrop ? DEFAULT_CLASSIC_OPACITY : 0)),
      karaoke: options.karaoke !== false,
      show_speaker: Boolean(options.show_speaker),
      default_speaker: String(options.default_speaker || "").trim() || DEFAULT_SPEAKER_NAME,
      show_avatar: Boolean(options.show_avatar),
      avatar_mode: options.avatar_mode || "single",
      speaker_avatars: options.speaker_avatars || {},
      avatar_id: String(options.avatar_id || "").trim(),
      avatar_flip_x: Boolean(options.avatar_flip_x),
      avatar_size: Number(options.avatar_size ?? DEFAULT_AVATAR_SIZE),
      avatar_hold: Number(options.avatar_hold ?? DEFAULT_AVATAR_HOLD),
      translation_display: normalizeTranslationDisplay(options.translation_display ?? options.layout, "bilingual"),
      bilingual_order: normalizeBilingualOrder(options.bilingual_order ?? options.bilingualOrder, "original_first"),
      secondary_size,
      secondary_karaoke: options.secondary_karaoke !== false && options.secondaryKaraoke !== false,
      auto_split: Boolean(options.auto_split ?? options.autoSplit ?? false),
    };
  }

  const AVATAR_FREE_STYLES = new Set();

  const SUBTITLE_RENDER_SPEC = Object.freeze({
    version: 2,
    styles: Object.freeze({
      classic: Object.freeze({
        bottomMarginFrac: 0.05,
        maxWidthFrac: 0.90,
        fontWidthFrac: 0.022,
        maxFontWidthFrac: 0.05,
        radiusPx: 10,
        speakerColor: "#fde68a",
        narratorColor: "#f1f5f9",
        textColor: "#ffffff",
        secondaryColor: "#e8f2ee",
      }),
      vn: Object.freeze({
        leftFrac: 0.04,
        widthFrac: 0.92,
        bottomMarginFrac: 0.03,
        heightBaseFrac: 0.20,
        heightMinFrac: 0.12,
        heightMaxFrac: 0.36,
        showContinueArrow: true,
      }),
      rpg: Object.freeze({
        leftFrac: 0.03,
        widthFrac: 0.94,
        bottomMarginFrac: 0.04,
        heightBaseFrac: 0.22,
        heightMinFrac: 0.14,
        heightMaxFrac: 0.38,
        speakerColor: "#fbbf24",
      }),
      cinema: Object.freeze({
        topBarBaseFrac: 0.10,
        topBarMinFrac: 0.07,
        topBarMaxFrac: 0.15,
        heightBaseFrac: 0.22,
        heightMinFrac: 0.14,
        heightMaxFrac: 0.38,
        vignetteEdgeThreshold: 0.55,
        eyebrowColor: "rgba(253, 230, 138, 0.92)",
      }),
      ensemble: Object.freeze({
        marginXFrac: 0.03,
        bottomMarginFrac: 0.03,
        gapFrac: 0.02,
        radiusPx: 11,
      }),
      bubble: Object.freeze({
        bottomMarginFrac: 0.05,
        radiusPx: 16,
        tailSizePx: 14,
      }),
      kinetic: Object.freeze({
        bottomMarginFrac: 0.07,
        wordsPerChunk: 5,
        activeScale: 1.16,
      }),
      lower_third: Object.freeze({
        marginXFrac: 0.035,
        bottomMarginFrac: 0.045,
        radiusPx: 10,
      }),
      caption: Object.freeze({
        bottomMarginFrac: 0.05,
        maxWidthFrac: 0.86,
        minOpaqueAlpha: 0.78,
        sfxColor: "#bae6fd",
      }),
    }),
  });

  function normalizeDialogueStyle(style, fallback = DEFAULT_DIALOGUE_STYLE) {
    const key = String(style || fallback || DEFAULT_DIALOGUE_STYLE).trim().toLowerCase();
    return DIALOGUE_STYLES.includes(key) ? key : (DIALOGUE_STYLES.includes(fallback) ? fallback : DEFAULT_DIALOGUE_STYLE);
  }

  function styleUsesAvatars(style) {
    return !AVATAR_FREE_STYLES.has(normalizeDialogueStyle(style));
  }

  function isNarratorSpeaker(speaker) {
    const key = String(speaker || "").trim();
    return !key || NARRATOR_RE.test(key);
  }

  function speakerAccentColor(speaker) {
    const key = String(speaker || "").trim().toLowerCase();
    if (!key || NARRATOR_RE.test(key)) return "#93c5fd";
    let hash = 0;
    for (let i = 0; i < key.length; i++) {
      hash = ((hash << 5) - hash + key.charCodeAt(i)) | 0;
    }
    return SPEAKER_ACCENT_PALETTE[Math.abs(hash) % SPEAKER_ACCENT_PALETTE.length];
  }

  function dialogueFontFamily(style) {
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

  function dialogueHighlightColors(style) {
    const norm = normalizeDialogueStyle(style);
    if (norm === "rpg") {
      return {
        spoken: "#fde68a",
        activeBg: "rgba(251, 191, 36, 0.22)",
        unspoken: "#f5ebd8",
        narrator: "#e7d7bf",
        secondary: "#ede2cc",
      };
    }
    if (norm === "cinema" || norm === "lower_third") {
      return {
        spoken: "#ffffff",
        activeBg: "rgba(255, 255, 255, 0.14)",
        unspoken: "rgba(241, 245, 249, 0.72)",
        unspokenUntimed: "#f8fafc",
        narrator: "rgba(241, 245, 249, 0.90)",
        secondary: "#e8f2ee",
      };
    }
    if (norm === "bubble") {
      return {
        spoken: "#fef08a",
        activeBg: "rgba(250, 204, 21, 0.24)",
        unspoken: "#f8fafc",
        narrator: "#e2e8f0",
        secondary: "#e6eef5",
      };
    }
    if (norm === "kinetic") {
      return {
        spoken: "#fde047",
        activeBg: "rgba(250, 204, 21, 0.28)",
        unspoken: "#ffffff",
        narrator: "#e2e8f0",
        secondary: "#edf2f7",
      };
    }
    if (norm === "caption") {
      return {
        spoken: "#fde047",
        activeBg: "rgba(253, 224, 71, 0.2)",
        unspoken: "#ffffff",
        narrator: "#cbd5e1",
        secondary: "#e6eef5",
      };
    }
    return {
      spoken: "#8ee6cf",
      activeBg: "rgba(142, 230, 207, 0.24)",
      unspoken: "#f8fafc",
      narrator: "rgba(226, 232, 240, 0.92)",
      secondary: "#d7e3de",
    };
  }

  // ---- Timeline indexing (self-contained, shared with Soundstage's speech lookup) ----

  const speechIndexes = new WeakMap();
  const startOf = (entry) => entry.start;

  function lastAtOrBefore(list, value, key) {
    let low = 0;
    let high = list.length - 1;
    let found = -1;
    while (low <= high) {
      const mid = (low + high) >> 1;
      if (key(list[mid]) <= value) {
        found = mid;
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }
    return found;
  }

  function speechIndex(lines) {
    let index = speechIndexes.get(lines);
    if (!index) {
      const entries = (lines || []).map((line, i) => ({
        i,
        start: Number(line.start) || 0,
        end: Number(line.end) || 0,
        through: 0,
        last: i,
      })).sort((a, b) => a.start - b.start || a.i - b.i);
      let through = -Infinity;
      let last = -1;
      for (const entry of entries) {
        entry.through = through = Math.max(through, entry.end);
        entry.last = last = Math.max(last, entry.i);
      }
      index = { entries };
      speechIndexes.set(lines, index);
    }
    return index;
  }

  function recentSpeech(lines, time, seconds) {
    if (!Array.isArray(lines) || !lines.length) return [];
    const { entries } = speechIndex(lines);
    const first = Math.max(0, time - seconds);
    const recent = [];
    for (let j = lastAtOrBefore(entries, time + 0.05, startOf); j >= 0 && entries[j].through >= first; j--) {
      if (entries[j].end >= first) recent.push(entries[j].i);
    }
    return recent.sort((a, b) => a - b);
  }

  function activeSpeech(lines, time) {
    if (!Array.isArray(lines) || !lines.length) {
      return { lit: new Set(), active: -1 };
    }
    const index = speechIndex(lines);
    const { entries, previous } = index;
    if (previous && time >= previous.from && time + 0.05 < previous.start && time < previous.end) {
      return previous.selection;
    }
    const pos = lastAtOrBefore(entries, time + 0.05, startOf);
    const start = entries[pos + 1]?.start ?? Infinity;
    let end = Infinity;
    const speaking = [];
    for (let j = pos; j >= 0 && entries[j].through > time; j--) {
      const entry = entries[j];
      if (entry.end > time) {
        speaking.push(entry.i);
        end = Math.min(end, entry.end);
      }
    }
    speaking.sort((a, b) => a - b);
    if (!speaking.length && pos >= 0) speaking.push(entries[pos].last);
    const selection = { lit: new Set(speaking), active: speaking.at(-1) ?? -1 };
    index.previous = { from: time, start, end, selection };
    return selection;
  }

  // ---- Word tokenization & timing ----

  const CLOSING_PUNCT_TOKEN_RE = /^\s*([.,!?;:…，。！？；：、)\]»”’]+)$/;
  const SPACE_BEFORE_PUNCT_RE = /\s+([.,!?;:…，。！？；：、)\]»”’])/g;
  const normalizedWordsCache = new WeakMap();

  /**
   * Normalize either `{ lead, items: [...] }` or a flat `[{ text, start, end }]` array
   * (such as Storyboard/Dubbing word lists) into `{ lead, items }` matched onto `text`.
   */
  function normalizeWordsObject(text, words) {
    if (!words) return null;
    if (Array.isArray(words.items)) return words;
    if (!Array.isArray(words) || !words.length) return null;
    const rawText = String(text || "");
    const cached = normalizedWordsCache.get(words);
    if (cached && cached.rawText === rawText) return cached.result;
    const result = (() => {
      const fold = (s) => String(s || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "");
      const timed = [];
      for (const w of words) {
        const unit = fold(w?.text);
        const start = Number(w?.start);
        const end = Number(w?.end);
        if (!Number.isFinite(start) || !Number.isFinite(end)) return null;
        if (unit) timed.push({ unit, start, end });
      }
      if (!timed.length) return null;
      const pieces = [];
      let index = 0;
      let cursor = 0;
      for (const item of timed) {
        let first = -1;
        let matched = "";
        while (index < rawText.length && matched.length < item.unit.length) {
          const ch = rawText[index];
          const f = fold(ch);
          if (f && first < 0) first = index;
          matched += f;
          index++;
        }
        if (matched !== item.unit || first < 0) return null;
        pieces.push({ first, start: item.start, end: item.end });
        cursor = index;
      }
      if (fold(rawText.slice(cursor))) return null;
      const items = pieces.map((p, idx) => ({
        text: rawText.slice(p.first, idx + 1 < pieces.length ? pieces[idx + 1].first : rawText.length),
        start: p.start,
        end: p.end,
      }));
      return { lead: rawText.slice(0, pieces[0].first), items };
    })();
    normalizedWordsCache.set(words, { rawText, result });
    return result;
  }

  function lineWordTokens(line) {
    const wordsObj = normalizeWordsObject(line?.text, line?.words);
    if (wordsObj && Array.isArray(wordsObj.items) && wordsObj.items.length) {
      const out = [];
      if (wordsObj.lead) {
        out.push({ text: String(wordsObj.lead).replace(SPACE_BEFORE_PUNCT_RE, "$1"), start: null, end: null });
      }
      for (const item of wordsObj.items) {
        const text = String(item.text ?? "").replace(SPACE_BEFORE_PUNCT_RE, "$1");
        if (out.length && CLOSING_PUNCT_TOKEN_RE.test(text)) {
          out[out.length - 1] = { ...out[out.length - 1], text: out[out.length - 1].text.replace(/\s+$/, "") };
          out.push({ text: text.replace(/^\s+/, ""), start: Number(item.start), end: Number(item.end) });
        } else {
          out.push({ text, start: Number(item.start), end: Number(item.end) });
        }
      }
      return out;
    }
    return [{ text: String(line?.text || "").replace(SPACE_BEFORE_PUNCT_RE, "$1"), start: null, end: null }];
  }

  function splitWrappablePieces(token) {
    const text = token?.text || "";
    if (!text) return [];
    const parts = text.match(/\s+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]|[^\s\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g) || [text];
    return parts.map((part) => ({
      text: part,
      start: token.start,
      end: token.end,
      isSpace: /^\s+$/.test(part),
    }));
  }

  function activeSoundCaptions(sounds, time) {
    if (!Array.isArray(sounds) || !sounds.length || !Number.isFinite(time)) return [];
    const out = [];
    const seen = new Set();
    for (const s of sounds) {
      const start = Number(s?.start);
      if (!Number.isFinite(start) || time < start) continue;
      const isLoop = Boolean(s?.loop);
      const rawEnd = Number.isFinite(Number(s?.end)) ? Number(s.end) : start + 2.4;
      const end = isLoop ? start + 2.5 : Math.min(rawEnd, start + 3.2);
      if (time > end) continue;
      const clean = String(s?.name || s?.label || "").replace(/[_-]+/g, " ").trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(isLoop ? `[♪ ${clean}]` : `[${clean}]`);
      if (out.length >= 2) break;
    }
    return out;
  }

  function extractCueBadge(cues) {
    const raw = String(cues || "").trim();
    if (!raw) return "";
    const match = raw.match(/\b(whisper|fast|slow|stress|angry|laugh|sigh|urgent|soft|sad|surprised|excited|calm|shout)\b/i);
    return match ? match[1].toUpperCase() : "";
  }

  function nextSubtitleWordChange(lines, time, { style = "", sounds = null, karaoke = true, secondaryKaraoke = true } = {}) {
    let next = Infinity;
    const scanLine = (wl, allowWords) => {
      if (!wl) return;
      if (allowWords || style === "kinetic") {
        const wordsObj = normalizeWordsObject(wl.text, wl.words);
        const items = wordsObj?.items;
        if (Array.isArray(items) && items.length) {
          for (const word of items) {
            if (word.start > time) next = Math.min(next, word.start);
            if (word.end + 0.08 > time) next = Math.min(next, word.end + 0.08);
          }
        } else if (style === "kinetic" && Number.isFinite(wl?.start) && Number.isFinite(wl?.end) && wl.end > wl.start) {
          if (wl.start > time) {
            next = Math.min(next, wl.start);
          } else if (time < wl.end) {
            const tokens = lineWordTokens(wl).flatMap(splitWrappablePieces).filter((p) => !p.isSpace);
            if (tokens.length > 1) {
              const dur = wl.end - wl.start;
              const prog = Math.max(0, (time - wl.start) / dur);
              const nextIdx = Math.floor(prog * tokens.length) + 1;
              if (nextIdx < tokens.length) {
                next = Math.min(next, wl.start + (nextIdx / tokens.length) * dur);
              }
            }
          }
        }
      }
      if (wl.secondary) scanLine(wl.secondary, allowWords && secondaryKaraoke);
    };
    for (const wl of lines || []) scanLine(wl, karaoke !== false);
    if (style === "caption" && Array.isArray(sounds)) {
      for (const s of sounds) {
        const start = Number(s?.start);
        if (!Number.isFinite(start)) continue;
        const isLoop = Boolean(s?.loop);
        const rawEnd = Number.isFinite(Number(s?.end)) ? Number(s.end) : start + 2.4;
        const end = isLoop ? start + 2.5 : Math.min(rawEnd, start + 3.2);
        if (start > time) next = Math.min(next, start);
        else if (end + 0.001 > time) next = Math.min(next, end + 0.001);
      }
    }
    return next;
  }

  // ---- Reactions & Avatar Cast / Single-Avatar Resolution ----

  function detectCueReaction(text, cues = "") {
    const shared = globalScope.H3PodcastAvatar?.detectTextReaction;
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

  function applyLineReaction(rig, line) {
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

  function buildSpeakerAvatarMap(speakers, { singleAvatar = null, defaultSpeaker = DEFAULT_SPEAKER_NAME } = {}) {
    const map = new Map();
    if (singleAvatar && String(singleAvatar.avatarId || "").trim()) {
      const id = String(singleAvatar.avatarId).trim();
      const entry = {
        name: String(singleAvatar.name || defaultSpeaker || DEFAULT_SPEAKER_NAME),
        avatarId: id,
        flipX: Boolean(singleAvatar.flipX),
        slotIndex: 0,
        isSingle: true,
      };
      map.set("__single__", entry);
      return map;
    }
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

  function videoAvatarMap(options, speakers = []) {
    if (!(options.show_avatar ?? options.showAvatar)) return new Map();
    if ((options.avatar_mode ?? options.avatarMode) === "per_speaker") {
      const assigned = Object.entries(options.speaker_avatars || {}).map(([name, avatar_id]) => ({
        name, avatar: { avatar_id },
      }));
      return buildSpeakerAvatarMap([...assigned, ...speakers]);
    }
    return buildSpeakerAvatarMap(speakers, {
      singleAvatar: {
        avatarId: options.avatar_id ?? options.avatarId,
        flipX: options.avatar_flip_x ?? options.avatarFlipX,
        name: options.default_speaker ?? options.defaultSpeaker,
      },
    });
  }

  function dialogueRoster(lines, speakers, opts = {}) {
    const avatarMap = buildSpeakerAvatarMap(speakers, opts);
    const ids = new Set();
    if (avatarMap.has("__single__")) {
      ids.add(avatarMap.get("__single__").avatarId);
      return { lines, speakers, avatarMap, ids };
    }
    for (const line of lines || []) {
      const speaker = avatarMap.get(String(line.speaker || "").trim().toLowerCase());
      if (speaker) ids.add(speaker.avatarId);
    }
    return { lines, speakers, avatarMap, ids };
  }

  const scenesCache = new WeakMap();
  const seatingCache = new WeakMap();

  function speakerSeats(lines, avatarMap) {
    const cached = seatingCache.get(avatarMap);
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
      previous = { id, end: line.end };
    }
    const seats = new Map();
    const usage = new Map(SEAT_ORDER.map((slot) => [slot, 0]));
    for (const [id, counts] of partners) {
      const cost = new Map(SEAT_ORDER.map((slot) => [slot, 0]));
      for (const [partner, weight] of counts) {
        const slot = seats.get(partner);
        if (slot) cost.set(slot, cost.get(slot) + weight);
      }
      const seat = [...SEAT_ORDER].sort((a, b) => cost.get(a) - cost.get(b) || usage.get(a) - usage.get(b))[0];
      seats.set(id, seat);
      usage.set(seat, usage.get(seat) + 1);
    }
    seatingCache.set(avatarMap, { lines, seats });
    return seats;
  }

  function computeStageCast(lines, avatarMap, time, style, {
    portrait = false,
    showAvatar = true,
    linger = 0.6,
    avatarHold = DEFAULT_AVATAR_HOLD,
    defaultSpeaker = DEFAULT_SPEAKER_NAME,
  } = {}) {
    const normStyle = normalizeDialogueStyle(style);
    if (!lines?.length) {
      return { cast: [], activeLines: [], primaryLine: null };
    }
    const selection = activeSpeech(lines, time);
    const rawActive = [];
    for (const index of selection.lit) {
      if (lines[index].end > time) rawActive.push({ index, line: lines[index] });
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
        if (isStarted || !prevStarted) {
          activeLines[prevIdx] = entry;
        }
      } else {
        if (spk) bySpeaker.set(spk, activeLines.length);
        activeLines.push(entry);
      }
    }
    const activeIdx = selection.active;
    const held = linger > 0 && !activeLines.length && activeIdx >= 0 && lines[activeIdx].end + linger > time;
    const primaryLine = activeLines.at(-1) ?? (held ? { index: activeIdx, line: lines[activeIdx] } : null);

    if (!showAvatar || !avatarMap || !avatarMap.size || !styleUsesAvatars(normStyle)) {
      return { cast: [], activeLines, primaryLine };
    }

    // Single-avatar mode: one shared virtual host speaks for all lines (even without speaker separation).
    if (avatarMap.has("__single__")) {
      const info = avatarMap.get("__single__");
      const speaking = activeLines.length > 0;
      const highlighted = speaking || Boolean(primaryLine);
      if (!speaking && (!avatarHold || !recentSpeech(lines, time, avatarHold).length)) {
        return { cast: [], activeLines, primaryLine };
      }
      const activeSpk = String(primaryLine?.line?.speaker || "").trim();
      return {
        cast: [{
          key: "__single__",
          name: activeSpk || info.name || defaultSpeaker,
          avatarId: info.avatarId,
          flipX: info.flipX,
          slot: "left",
          speaking,
          highlighted,
          isSingle: true,
        }],
        activeLines,
        primaryLine,
      };
    }

    const cached = scenesCache.get(avatarMap);
    const holdEnd = held ? lines[activeIdx].end + linger : Infinity;
    if (cached && cached.selection === selection && cached.style === normStyle && cached.portrait === portrait
        && time >= cached.from && time < cached.holdEnd && cached.avatarHold === avatarHold && time - avatarHold <= cached.oldestEnd) {
      return cached.scene;
    }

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

    const primaryKey = String(primaryLine?.line.speaker || "").trim().toLowerCase();
    const priority = (key) => (key === primaryKey ? 2 : Number(speakingSet.has(key)));
    const occupants = new Map();
    const slots = ["left", "center", "right"];
    const displacedSpeaking = [];
    for (const key of lastSpokenAt.keys()) {
      const slot = seats.get(avatarMap.get(key).avatarId);
      const old = occupants.get(slot);
      if (!old) {
        occupants.set(slot, key);
      } else if (priority(key) > priority(old)
          || (priority(key) === priority(old) && lastSpokenAt.get(key) > lastSpokenAt.get(old))) {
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
    const cast = slots.filter((slot) => occupants.has(slot)).map((slot) => {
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

    const scene = { cast, activeLines, primaryLine };
    scenesCache.set(avatarMap, { selection, style: normStyle, portrait, avatarHold, from: time, holdEnd, oldestEnd, scene });
    return scene;
  }

  function resolveDialogueFrame(lines, avatarMap, time, style, {
    portrait = false,
    sounds = [],
    showAvatar = true,
    linger = 0.6,
    avatarHold = DEFAULT_AVATAR_HOLD,
    defaultSpeaker = DEFAULT_SPEAKER_NAME,
  } = {}) {
    const norm = normalizeDialogueStyle(style);
    const sfx = norm === "caption" ? activeSoundCaptions(sounds, time) : [];
    const base = computeStageCast(lines, avatarMap, time, norm, { portrait, showAvatar, linger, avatarHold, defaultSpeaker });
    return { ...base, sounds, sfx };
  }

  function sampleSpeakerLip(speakerKey, time, activeLines, tracks) {
    const spkTrack = tracks?.speakers?.[speakerKey];
    if (spkTrack && Array.isArray(spkTrack.mouth) && spkTrack.mouth.length) {
      const fps = Number(tracks.fps || 30);
      const idx = Math.max(0, Math.min(spkTrack.mouth.length - 1, Math.floor(time * fps)));
      return {
        mouthOpen: Number(spkTrack.mouth[idx] || 0),
        vowel: Number(spkTrack.vowel?.[idx] || 0),
      };
    }
    const lineEntry = speakerKey === "__single__"
      ? activeLines[activeLines.length - 1]
      : activeLines.find(({ line }) => String(line.speaker || "").trim().toLowerCase() === speakerKey);
    if (!lineEntry) return { mouthOpen: 0, vowel: 0 };
    const ln = lineEntry.line;
    const wordsObj = normalizeWordsObject(ln.text, ln.words);
    const words = wordsObj?.items;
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

  // ---- Drawing utilities ----

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, r);
    } else {
      ctx.rect(x, y, w, h);
    }
  }

  function fitMinCanvasSize(width, height, minShortSide) {
    const safeW = Math.max(1, Number(width) || 1);
    const safeH = Math.max(1, Number(height) || 1);
    const minDim = Math.min(safeW, safeH);
    const upscale = minDim < minShortSide ? (minShortSide / minDim) : 1;
    return {
      w: Math.max(1, Math.round(safeW * upscale)),
      h: Math.max(1, Math.round(safeH * upscale)),
    };
  }

  // ---- Unified 9-Style Canvas Renderer ----

  function createUnifiedSubtitleRenderer({
    video = {},
    tracks: initialTracks = null,
    puppets = null,
    getPuppet = null,
    width: initialWidth = 1280,
    height: initialHeight = 720,
    fps = 30,
    live = false,
  } = {}) {
    let style = normalizeDialogueStyle(video?.subtitle_style ?? video?.style, DEFAULT_DIALOGUE_STYLE);
    let width = Math.max(1, Math.round(initialWidth || 1280));
    let height = Math.max(1, Math.round(initialHeight || 720));
    let portrait = height > width;
    let scale = (Number(video?.subtitle_size ?? video?.size) || 100) / 100;
    let avatarScale = (Number.isFinite(Number(video?.avatar_size)) ? Number(video.avatar_size) : DEFAULT_AVATAR_SIZE) / 100;
    // Start compact and let wrapped text determine how far the box grows.
    const boxScale = 0.75;
    const initialOpacityRaw = video?.dialogue_opacity ?? video?.opacity;
    const fallbackOpacity = defaultSubtitleOpacity(style);
    let boxAlpha = Math.max(0, Math.min(1, (Number.isFinite(Number(initialOpacityRaw)) ? Number(initialOpacityRaw) : fallbackOpacity) / 100));
    let karaoke = video?.karaoke !== false;
    let secondaryKaraoke = video?.secondary_karaoke !== false && video?.secondaryKaraoke !== false;
    const initialSecSize = Number(video?.secondary_size ?? video?.secondarySize ?? DEFAULT_SECONDARY_SIZE);
    let secondaryScale = (Number.isFinite(initialSecSize) ? Math.max(60, Math.min(110, initialSecSize)) : DEFAULT_SECONDARY_SIZE) / 100;
    let showSpeaker = video?.show_speaker !== undefined ? Boolean(video.show_speaker) : true;
    let defaultSpeaker = String(video?.default_speaker || DEFAULT_SPEAKER_NAME).trim() || DEFAULT_SPEAKER_NAME;
    let hideNarratorLabel = Boolean(video?.hide_narrator_label);
    let showAvatar = video?.show_avatar !== undefined ? Boolean(video.show_avatar) : true;

    let fontFamily = dialogueFontFamily(style);
    let palette = dialogueHighlightColors(style);
    let tracks = initialTracks;
    let configRev = 1;

    const rigs = new Map();
    const Avatar = () => globalScope.H3PodcastAvatar;
    const fixedDt = 1 / Math.max(1, fps || 30);
    const resolvePuppet = (id) => (typeof getPuppet === "function" ? getPuppet(id) : puppets?.get(id));

    function setConfig({
      subtitleStyle,
      subtitleSize,
      avatarSize,
      dialogueOpacity,
      karaoke: nextKaraoke,
      secondarySize: nextSecondarySize,
      secondaryKaraoke: nextSecondaryKaraoke,
      showSpeaker: nextShowSpeaker,
      defaultSpeaker: nextDefaultSpeaker,
      hideNarratorLabel: nextHideNarrator,
      showAvatar: nextShowAvatar,
      width: nextW,
      height: nextH,
    } = {}) {
      let changed = false;
      if (subtitleStyle !== undefined) {
        const nextStyle = normalizeDialogueStyle(subtitleStyle);
        if (nextStyle !== style) {
          style = nextStyle;
          fontFamily = dialogueFontFamily(style);
          palette = dialogueHighlightColors(style);
          changed = true;
        }
      }
      if (subtitleSize !== undefined) {
        const nextScale = (Number(subtitleSize) || 100) / 100;
        if (nextScale !== scale) { scale = nextScale; changed = true; }
      }
      if (avatarSize !== undefined) {
        const nextAv = (Number.isFinite(Number(avatarSize)) ? Number(avatarSize) : DEFAULT_AVATAR_SIZE) / 100;
        if (nextAv !== avatarScale) {
          avatarScale = nextAv;
          changed = true;
        }
      }
      if (dialogueOpacity !== undefined) {
        const raw = Number(dialogueOpacity);
        const defOp = defaultSubtitleOpacity(style);
        const nextAlpha = Math.max(0, Math.min(1, (Number.isFinite(raw) ? raw : defOp) / 100));
        if (nextAlpha !== boxAlpha) { boxAlpha = nextAlpha; changed = true; }
      }
      if (nextKaraoke !== undefined && Boolean(nextKaraoke) !== karaoke) {
        karaoke = Boolean(nextKaraoke);
        changed = true;
      }
      if (nextSecondarySize !== undefined) {
        const rawSec = Number(nextSecondarySize);
        const nextScale = (Number.isFinite(rawSec) ? Math.max(60, Math.min(110, rawSec)) : DEFAULT_SECONDARY_SIZE) / 100;
        if (nextScale !== secondaryScale) { secondaryScale = nextScale; changed = true; }
      }
      if (nextSecondaryKaraoke !== undefined && Boolean(nextSecondaryKaraoke) !== secondaryKaraoke) {
        secondaryKaraoke = Boolean(nextSecondaryKaraoke);
        changed = true;
      }
      if (nextShowSpeaker !== undefined && Boolean(nextShowSpeaker) !== showSpeaker) {
        showSpeaker = Boolean(nextShowSpeaker);
        changed = true;
      }
      if (nextDefaultSpeaker !== undefined) {
        const val = String(nextDefaultSpeaker || DEFAULT_SPEAKER_NAME).trim() || DEFAULT_SPEAKER_NAME;
        if (val !== defaultSpeaker) { defaultSpeaker = val; changed = true; }
      }
      if (nextHideNarrator !== undefined && Boolean(nextHideNarrator) !== hideNarratorLabel) {
        hideNarratorLabel = Boolean(nextHideNarrator);
        changed = true;
      }
      if (nextShowAvatar !== undefined && Boolean(nextShowAvatar) !== showAvatar) {
        showAvatar = Boolean(nextShowAvatar);
        changed = true;
      }
      if (nextW !== undefined || nextH !== undefined) {
        const rw = Math.max(1, Math.round(nextW || width));
        const rh = Math.max(1, Math.round(nextH || height));
        if (rw !== width || rh !== height) {
          width = rw;
          height = rh;
          portrait = height > width;
          changed = true;
        }
      }
      if (changed) configRev++;
      return changed;
    }

    function resolveDisplaySpeaker(line) {
      if (!showSpeaker) return "";
      const raw = String(line?.speaker || "").trim();
      if (!raw) {
        return hideNarratorLabel ? "" : defaultSpeaker;
      }
      if (hideNarratorLabel && isNarratorSpeaker(raw)) return "";
      return raw;
    }

    function lineIsNarratorStyle(line) {
      const raw = String(line?.speaker || "").trim();
      return Boolean(raw) && isNarratorSpeaker(raw);
    }

    function castEntryForLine(cast, line) {
      if (!cast || !cast.length) return null;
      if (cast.length === 1 && cast[0].isSingle) return cast[0];
      const key = String(line?.speaker || "").trim().toLowerCase();
      return cast.find((c) => c.key === key) || null;
    }

    function setTracks(nextTracks) { tracks = nextTracks; }
    function resetRigs() { rigs.clear(); }

    function getRig(entry, sw, sh) {
      const Av = Avatar();
      if (!Av?.HostRigState || !Av?.PuppetCanvasRenderer) return null;
      const puppet = resolvePuppet(entry.avatarId);
      if (!puppet) return null;
      const { w: targetW, h: targetH } = fitMinCanvasSize(sw, sh, 120);
      const autoFlip = entry.slot === "right" ? !entry.flipX : Boolean(entry.flipX);
      let rec = rigs.get(entry.key);
      if (!rec) {
        const canvas = document.createElement("canvas");
        canvas.width = targetW;
        canvas.height = targetH;
        const seat = entry.slot === "right" ? 1 : -1;
        const rig = new Av.HostRigState(seat, (entry.key.charCodeAt(0) || 1) * 0.73 + rigs.size * 1.41);
        const renderer = new Av.PuppetCanvasRenderer(canvas);
        renderer.setPuppet(puppet, { flipX: autoFlip });
        rec = { rig, renderer, canvas, lastLineIdx: -1 };
        rigs.set(entry.key, rec);
      }
      if (rec.canvas.width !== targetW || rec.canvas.height !== targetH) {
        rec.canvas.width = targetW;
        rec.canvas.height = targetH;
      }
      rec.renderer.flipX = autoFlip;
      rec.rig.seat = entry.slot === "right" ? 1 : -1;
      if (rec.renderer.puppet !== puppet) {
        rec.renderer.setPuppet(puppet, { flipX: autoFlip });
        rec.lastLineIdx = -1;
      }
      return rec;
    }

    const wrappedCache = new WeakMap();
    function wrapPieces(ctx, pieces, maxW, maxRows = 6) {
      const rows = [];
      let cur = [];
      let curW = 0;
      const pushRow = () => {
        while (cur.length && cur[cur.length - 1].isSpace) cur.pop();
        if (cur.length) rows.push(cur);
        cur = [];
        curW = 0;
      };
      for (const piece of pieces) {
        if (rows.length >= maxRows) break;
        if (!cur.length && piece.isSpace) continue;
        const pw = piece.width ?? ctx.measureText(piece.text).width;
        if (cur.length && curW + pw > maxW) {
          pushRow();
          if (rows.length >= maxRows) break;
          if (piece.isSpace) continue;
        }
        if (!cur.length && pw > maxW && piece.text.length > 1) {
          let chunk = "";
          let chunkW = 0;
          for (const ch of piece.text) {
            const next = chunk + ch;
            const nextW = ctx.measureText(next).width;
            if (nextW > maxW && chunk) {
              cur.push({ text: chunk, start: piece.start, end: piece.end, isSpace: false, isSpeaker: piece.isSpeaker, width: chunkW });
              pushRow();
              if (rows.length >= maxRows) break;
              chunk = ch;
              chunkW = ctx.measureText(ch).width;
            } else {
              chunk = next;
              chunkW = nextW;
            }
          }
          if (chunk && rows.length < maxRows) {
            cur.push({ text: chunk, start: piece.start, end: piece.end, isSpace: false, isSpeaker: piece.isSpeaker, width: chunkW });
            curW = chunkW;
          }
        } else {
          cur.push({ ...piece, width: pw });
          curW += pw;
        }
      }
      if (cur.length && rows.length < maxRows) pushRow();
      return rows;
    }

    function wrapPiecesBalanced(ctx, pieces, maxW, maxRows = 6) {
      const rows = wrapPieces(ctx, pieces, maxW, maxRows);
      if (rows.length === 2 && maxRows >= 2) {
        const w0 = rows[0].reduce((s, p) => s + (p.width ?? ctx.measureText(p.text).width), 0);
        const w1 = rows[1].reduce((s, p) => s + (p.width ?? ctx.measureText(p.text).width), 0);
        const nonSpace0 = rows[0].filter((p) => !p.isSpace).length;
        const nonSpace1 = rows[1].filter((p) => !p.isSpace).length;
        // Re-balance when row 2 is a short orphan (1-2 tiny tokens / < 26% of row 1 width).
        if (nonSpace0 >= 4 && (nonSpace1 <= 2 || w1 < w0 * 0.26)) {
          const targetW = Math.min(maxW, Math.max(w0 * 0.54, (w0 + w1) * 0.56));
          const balanced = wrapPieces(ctx, pieces, targetW, maxRows);
          if (balanced.length === 2) return balanced;
        }
      }
      return rows;
    }

    function wrapTimedLines(ctx, line, maxW, fontKey, maxRows = 6, prefixPieces = null) {
      const prefixKey = prefixPieces ? prefixPieces.map((p) => p.text).join("") : "";
      const cacheKey = `${maxW}|${fontKey}|${maxRows}|${prefixKey}|${line?.text || ""}`;
      const cached = wrappedCache.get(line);
      if (cached && cached.cacheKey === cacheKey) return cached.rows;
      const bodyPieces = lineWordTokens(line).flatMap(splitWrappablePieces);
      const pieces = prefixPieces ? [...prefixPieces, ...bodyPieces] : bodyPieces;
      const rows = wrapPiecesBalanced(ctx, pieces, maxW, maxRows);
      if (line && typeof line === "object") wrappedCache.set(line, { cacheKey, rows });
      return rows;
    }

    function wrapSecondaryRows(ctx, line, maxW, primaryFontPx, maxRows = 2) {
      const sec = line?.secondary;
      if (!sec || !String(sec.text || "").trim()) return null;
      const secFontPx = Math.max(12, Math.round(primaryFontPx * secondaryScale));
      const secFont = `500 ${secFontPx}px ${fontFamily}`;
      ctx.font = secFont;
      const rows = wrapTimedLines(ctx, sec, maxW, secFont, maxRows);
      if (!rows.length) return null;
      return { fontPx: secFontPx, font: secFont, rowH: secFontPx * 1.36, rows };
    }

    function applyTextShadow(ctx, fontPx, strong = false) {
      ctx.shadowColor = strong || boxAlpha < 0.45 ? "rgba(0, 0, 0, 0.96)" : "rgba(0, 0, 0, 0.90)";
      ctx.shadowBlur = Math.max(4, Math.round(fontPx * (strong || boxAlpha < 0.45 ? 0.26 : 0.18)));
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = Math.max(1, Math.round(fontPx * 0.06));
    }

    function clearTextShadow(ctx) {
      ctx.shadowColor = "transparent";
      ctx.shadowBlur = 0;
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = 0;
    }

    function drawWordRow(ctx, row, startX, y, fontPx, defaultColor, time, {
      alignCenter = false,
      alignRight = false,
      boxWidth = 0,
      speakerFont = null,
      bodyFont = null,
      outlineText = false,
      allowKaraoke = true,
    } = {}) {
      let rowW = 0;
      if (alignCenter || alignRight) {
        for (const piece of row) rowW += piece.width ?? ctx.measureText(piece.text).width;
      }
      let x = alignCenter
        ? startX + Math.max(0, (boxWidth - rowW) * 0.5)
        : alignRight
          ? startX + Math.max(0, boxWidth - rowW)
          : startX;
      const useKaraoke = karaoke && allowKaraoke;
      const canOutline = outlineText && typeof ctx.strokeText === "function";
      let shadowActive = false;
      let activeFont = null;
      if (canOutline) {
        ctx.lineWidth = Math.max(1.8, fontPx * 0.1);
        ctx.strokeStyle = "rgba(0, 0, 0, 0.86)";
        ctx.lineJoin = "round";
      }
      for (const piece of row) {
        const pw = piece.width ?? ctx.measureText(piece.text).width;
        const isSpk = Boolean(piece.isSpeaker);
        const spoken = useKaraoke && !isSpk && Number.isFinite(piece.start) && piece.start <= time;
        const current = spoken && Number.isFinite(piece.end) && time < piece.end + 0.08;
        if (current && !piece.isSpace) {
          if (shadowActive) {
            clearTextShadow(ctx);
            shadowActive = false;
          }
          ctx.fillStyle = palette.activeBg;
          drawRoundedRect(ctx, x - 2, y - fontPx * 0.06, pw + 4, fontPx * 1.18, 4);
          ctx.fill();
        }
        if (speakerFont && bodyFont) {
          const wantFont = isSpk ? speakerFont : bodyFont;
          if (activeFont !== wantFont) {
            ctx.font = wantFont;
            activeFont = wantFont;
          }
        }
        if (!shadowActive) {
          applyTextShadow(ctx, fontPx, outlineText);
          shadowActive = true;
        }
        if (canOutline) {
          ctx.strokeText(piece.text, x, y);
        }
        ctx.fillStyle = isSpk
          ? (piece.speakerColor || SUBTITLE_RENDER_SPEC.styles.classic.speakerColor)
          : spoken ? palette.spoken : defaultColor;
        ctx.fillText(piece.text, x, y);
        x += pw;
      }
    }

    function renderAvatarRig(ctx, entry, sx, sy, sw, sh, time, activeLines, stepDt, nowPlaying, {
      circular = false,
      ringColor = null,
    } = {}) {
      const rec = getRig(entry, sw, sh);
      if (!rec) return false;
      const spkLine = entry.isSingle
        ? activeLines[activeLines.length - 1]
        : activeLines.find(({ line }) => String(line.speaker || "").trim().toLowerCase() === entry.key);
      if (spkLine && rec.lastLineIdx !== spkLine.index) {
        rec.lastLineIdx = spkLine.index;
        applyLineReaction(rec.rig, spkLine.line);
      }
      const selfIn = (nowPlaying && entry.speaking)
        ? sampleSpeakerLip(entry.key, time, activeLines, tracks)
        : { mouthOpen: 0, vowel: 0 };
      const partnerIn = (!entry.speaking && nowPlaying && activeLines.length > 0)
        ? { mouthOpen: 0.45, vowel: 0 }
        : { mouthOpen: 0, vowel: 0 };
      rec.rig.mirrored = rec.renderer.flipX;
      rec.rig.step(stepDt, time, selfIn, partnerIn);
      rec.renderer.render(rec.rig, { speakingGlow: entry.speaking ? rec.rig.speechEnergy : 0 });

      ctx.save();
      if (circular) {
        const cx = sx + sw * 0.5;
        const cy = sy + sh * 0.5;
        const r = Math.min(sw, sh) * 0.5;
        ctx.beginPath();
        if (typeof ctx.arc === "function") ctx.arc(cx, cy, r, 0, Math.PI * 2);
        else ctx.rect(sx, sy, sw, sh);
        ctx.save();
        ctx.clip();
        ctx.fillStyle = "rgba(10, 16, 26, 0.92)";
        ctx.fillRect(sx, sy, sw, sh);
        if (!entry.highlighted) {
          ctx.filter = "brightness(0.75) saturate(0.84)";
          ctx.globalAlpha = 0.92;
        }
        ctx.drawImage(rec.canvas, sx, sy, sw, sh);
        ctx.restore();
        ctx.strokeStyle = ringColor || (entry.speaking ? speakerAccentColor(entry.name) : "rgba(255, 255, 255, 0.35)");
        ctx.lineWidth = Math.max(2, width * 0.0022);
        if (entry.speaking) {
          ctx.shadowColor = ringColor || speakerAccentColor(entry.name);
          ctx.shadowBlur = 10;
        }
        ctx.beginPath();
        if (typeof ctx.arc === "function") ctx.arc(cx, cy, r, 0, Math.PI * 2);
        else ctx.rect(sx, sy, sw, sh);
        ctx.stroke();
      } else {
        if (!entry.highlighted) {
          ctx.filter = "brightness(0.72) saturate(0.84)";
          ctx.globalAlpha = 0.92;
        }
        ctx.drawImage(rec.canvas, sx, sy, sw, sh);
      }
      ctx.restore();
      return true;
    }

    // Reserve space at the edges without moving the caption baseline.
    function flankDialogue(cast) {
      if (!cast.length) return [];
      const rpg = style === "rpg";
      const inset = width * (rpg ? 0.035 : 0.015);
      const gap = width * 0.008;
      const leftCount = cast.length === 1 && cast[0].slot === "right" ? 0 : Math.ceil(cast.length / 2);
      const columns = Math.max(leftCount, cast.length - leftCount);
      const limit = rpg || style === "cinema" ? 0.30 : 0.23;
      const available = width * limit - inset - gap * (columns - 1);
      const maxW = available / columns;
      const baseW = width * (portrait ? (rpg ? 0.30 : 0.32) : (rpg ? 0.22 : 0.24));
      const baseH = height * (portrait ? 0.34 : rpg ? 0.54 : 0.52);
      const fit = Math.min(avatarScale, maxW / baseW, height * 0.5 / baseH);
      const sw = baseW * fit, sh = baseH * fit;
      const bottom = rpg ? 0.95 : style === "cinema" ? 1 : 0.96;
      const sy = height * bottom - sh;
      // Keep the original outer seats even when additional speakers join.
      const ordered = [...cast].sort((a, b) => Number(a.slot === "right") - Number(b.slot === "right"));
      return ordered.map((entry, index) => {
        const left = index < leftCount;
        const offset = inset + (left ? index : cast.length - 1 - index) * (sw + gap);
        const sx = left ? offset : width - offset - sw;
        return { ...entry, slot: left ? "left" : "right", rect: { sx, sy, sw, sh }, reserve: offset + sw };
      });
    }

    // Preserve authored left/center/right seats in the visual novel and lane layouts.
    function stagePortraits(cast) {
      if (!cast.length) return [];
      const vn = style === "vn";
      const inset = width * 0.03;
      const maxW = (width - 2 * inset) / cast.length;
      const baseW = width * (vn ? (portrait ? 0.48 : 0.34) : (portrait ? 0.34 : 0.22));
      const baseH = height * (vn ? (portrait ? 0.46 : 0.76) : (portrait ? 0.36 : 0.48));
      const bottom = height * (vn ? 1 - 0.20 * boxScale : 0.83);
      return cast.map((entry, i) => {
        const center = entry.slot === "center";
        const size = Math.min(avatarScale * (center ? 0.84 : 1), maxW * 0.94 / baseW, height * (vn ? 0.60 : 0.42) / baseH);
        const sw = baseW * size, sh = baseH * size;
        const position = cast.length > 1 ? i / (cast.length - 1) : center ? 0.5 : entry.slot === "right" ? 1 : 0;
        const sx = inset + position * (width - 2 * inset - sw);
        return { ...entry, rect: { sx, sy: bottom - sh, sw, sh } };
      });
    }

    // Stack only cards that would actually overlap, keeping short exchanges
    // beside the corresponding speakers on opposite sides.
    function placeCard(cards, x, w, h, bottom, gap) {
      let y = bottom - h;
      for (const card of cards) {
        if (x < card.x + card.w + gap && x + w + gap > card.x) {
          y = Math.min(y, card.y - h - gap);
        }
      }
      y = Math.max(14, y);
      cards.push({ x, w, y });
      return y;
    }

    function captionWidth(cast) {
      if (!cast.length) return width;
      const edge = Math.max(...cast.map(entry => entry.reserve));
      return width - 2 * (edge + width * 0.015);
    }

    function drawCharSlot(ctx, entry, time, activeLines, stepDt, nowPlaying, baseline = null) {
      let { sx, sy, sw, sh } = entry.rect;
      if (baseline !== null) {
        const fit = Math.min(1, baseline / sh);
        sx += sw * (1 - fit) / 2;
        sw *= fit;
        sh *= fit;
        sy = baseline - sh;
      }
      if (!renderAvatarRig(ctx, entry, sx, sy, sw, sh, time, activeLines, stepDt, nowPlaying)) return;

      if (style === "rpg" && showSpeaker && entry.name) {
        const baseFontPx = Math.round(Math.min(width * 0.046, Math.max(width * 0.012, width * 0.0205 * scale)));
        const fontPx = Math.round(baseFontPx * 0.8);
        const padX = Math.round(fontPx * 0.85);
        const padY = Math.round(fontPx * 0.4);
        const strokeW = Math.max(1.5, width * 0.0012);
        const radius = Math.max(4, Math.round(width * 0.0045));
        ctx.save();
        ctx.font = `700 ${fontPx}px ${fontFamily}`;
        const tw = ctx.measureText(entry.name).width;
        const bw = Math.min(sw, tw + padX * 2);
        const bh = fontPx + padY * 2;
        const bx = sx + (sw - bw) * 0.5;
        const by = sy + sh - bh;
        if (typeof ctx.createLinearGradient === "function") {
          const ng = ctx.createLinearGradient(bx, by, bx + bw, by);
          ng.addColorStop(0, "rgba(64, 38, 19, 0.96)");
          ng.addColorStop(0.5, "rgba(108, 66, 30, 0.96)");
          ng.addColorStop(1, "rgba(64, 38, 19, 0.96)");
          ctx.fillStyle = ng;
        } else {
          ctx.fillStyle = "rgba(86, 52, 24, 0.96)";
        }
        ctx.strokeStyle = entry.speaking ? "rgba(253, 224, 71, 0.92)" : "rgba(245, 208, 128, 0.65)";
        ctx.lineWidth = strokeW;
        if (entry.speaking) {
          ctx.shadowColor = "rgba(245, 196, 81, 0.4)";
          ctx.shadowBlur = 10;
        }
        drawRoundedRect(ctx, bx, by, bw, bh, radius);
        ctx.fill();
        ctx.stroke();
        clearTextShadow(ctx);
        ctx.fillStyle = "#fef3c7";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(entry.name, bx + bw * 0.5, by + bh * 0.5, bw - padX);
        ctx.restore();
      }
    }

    // ---- Style 1: Classic ----

    function drawClassic(ctx, time, linesToShow, cast) {
      const spec = SUBTITLE_RENDER_SPEC.styles.classic;
      const baseFontPx = Math.round(Math.min(width * spec.maxFontWidthFrac, Math.max(12, width * spec.fontWidthFrac * scale)));
      const maxW = Math.min(width * spec.maxWidthFrac, captionWidth(cast));
      const padX = Math.round(baseFontPx * 0.72);
      const padY = Math.round(baseFontPx * 0.36);
      const innerMaxW = Math.max(80, maxW - padX * 2);
      const multi = linesToShow.length > 1;
      const visibleLines = multi ? linesToShow.slice(0, 3) : [linesToShow[linesToShow.length - 1]];

      let fontPx = baseFontPx;
      const blocks = [];
      if (!multi) {
        const primary = visibleLines[0].line;
        const narrator = lineIsNarratorStyle(primary);
        const speakerLabel = resolveDisplaySpeaker(primary);
        const fontStylePrefix = narrator ? "italic " : "";
        let rows = [];
        let bodyFont = "";
        let speakerFont = "";
        for (const factor of [1, 0.88, 0.78]) {
          fontPx = Math.max(12, Math.round(baseFontPx * factor));
          bodyFont = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
          speakerFont = `700 ${fontPx}px ${fontFamily}`;
          ctx.font = speakerFont;
          const spkW = speakerLabel ? ctx.measureText(`${speakerLabel}: `).width + Math.round(fontPx * 0.22) : 0;
          ctx.font = bodyFont;
          const prefixPieces = speakerLabel
            ? [{ text: `${speakerLabel}: `, start: null, end: null, isSpace: false, isSpeaker: true, speakerColor: spec.speakerColor, width: spkW }]
            : null;
          rows = wrapTimedLines(ctx, primary, innerMaxW, bodyFont, 6, prefixPieces);
          if (rows.length <= 3) break;
        }
        const secondary = wrapSecondaryRows(ctx, primary, innerMaxW, fontPx, 4);
        if (!rows.length && !secondary) return false;
        blocks.push({ rows, secondary, narrator, bodyFont, speakerFont });
      } else {
        fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length >= 3 ? 0.82 : 0.90)));
        const speakerFont = `700 ${fontPx}px ${fontFamily}`;
        for (const { line } of visibleLines) {
          const narrator = lineIsNarratorStyle(line);
          const speakerLabel = resolveDisplaySpeaker(line);
          const bodyFont = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
          ctx.font = speakerFont;
          const spkW = speakerLabel ? ctx.measureText(`${speakerLabel}: `).width + Math.round(fontPx * 0.22) : 0;
          ctx.font = bodyFont;
          const prefixPieces = speakerLabel
            ? [{ text: `${speakerLabel}: `, start: null, end: null, isSpace: false, isSpeaker: true, speakerColor: speakerAccentColor(speakerLabel), width: spkW }]
            : null;
          const rows = wrapTimedLines(ctx, line, innerMaxW, bodyFont, 4, prefixPieces);
          const secondary = wrapSecondaryRows(ctx, line, innerMaxW, fontPx, 2);
          if (rows.length || secondary) blocks.push({ rows, secondary, narrator, bodyFont, speakerFont });
        }
        if (!blocks.length) return false;
      }

      const rowH = fontPx * (multi ? 1.34 : 1.42);
      let totalH = 0;
      let contentW = 0;
      for (const block of blocks) {
        ctx.font = block.bodyFont;
        for (const row of block.rows) {
          totalH += rowH;
          let rw = 0;
          for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
          if (rw > contentW) contentW = rw;
        }
        if (block.secondary) {
          ctx.font = block.secondary.font;
          totalH += 3;
          for (const row of block.secondary.rows) {
            totalH += block.secondary.rowH;
            let rw = 0;
            for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
            if (rw > contentW) contentW = rw;
          }
        }
      }
      const bw = Math.min(maxW, contentW + padX * 2);
      const bh = totalH + padY * 2 - (rowH - fontPx) * 0.32;
      const bx = (width - bw) * 0.5;
      const by = Math.max(8, height * (1 - spec.bottomMarginFrac) - bh);
      const radius = Math.max(6, Math.round(width * 0.0078));

      ctx.save();
      if (boxAlpha > 0.001) {
        ctx.fillStyle = `rgba(8, 12, 18, ${boxAlpha.toFixed(3)})`;
        ctx.strokeStyle = `rgba(255, 255, 255, ${(boxAlpha * 0.16).toFixed(3)})`;
        ctx.lineWidth = Math.max(1, width * 0.0008);
        drawRoundedRect(ctx, bx, by, bw, bh, radius);
        ctx.fill();
        ctx.stroke();
      }
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      const outlineText = boxAlpha <= 0.35;
      let cursorY = by + padY;
      for (const block of blocks) {
        const defaultColor = block.narrator ? spec.narratorColor : spec.textColor;
        for (const row of block.rows) {
          drawWordRow(ctx, row, bx + padX, cursorY, fontPx, defaultColor, time, {
            alignCenter: !multi,
            boxWidth: bw - padX * 2,
            speakerFont: block.speakerFont,
            bodyFont: block.bodyFont,
            outlineText,
          });
          cursorY += rowH;
        }
        if (block.secondary) {
          cursorY += 3;
          ctx.font = block.secondary.font;
          for (const row of block.secondary.rows) {
            drawWordRow(ctx, row, bx + padX, cursorY, block.secondary.fontPx, spec.secondaryColor, time, {
              alignCenter: !multi,
              boxWidth: bw - padX * 2,
              outlineText,
              allowKaraoke: secondaryKaraoke,
            });
            cursorY += block.secondary.rowH;
          }
        }
      }
      ctx.restore();
      return true;
    }

    // ---- Style 5: Ensemble Lanes (auto-adapts to 1-speaker / no-avatar / no-speaker) ----

    function drawEnsemble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
      const spec = SUBTITLE_RENDER_SPEC.styles.ensemble;
      const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.019 * scale)));
      const visibleLines = linesToShow.slice(0, Math.max(3, cast.length));
      const count = visibleLines.length;
      const marginX = width * spec.marginXFrac;
      const gap = width * spec.gapFrac;
      const bottomY = height * (1 - spec.bottomMarginFrac);
      const outlineText = boxAlpha <= 0.35;
      const radius = Math.max(7, Math.round(width * 0.0085));
      const hasAvatars = cast.length > 0;

      if (!count) {
        for (const entry of cast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
        return cast.length > 0;
      }

      const fontPx = Math.max(12, Math.round(baseFontPx * (count === 3 ? 0.84 : count === 2 ? 0.92 : 1)));
      const headerPx = Math.max(11, Math.round(fontPx * 0.84));
      const padX = Math.round(fontPx * 0.85);
      const padY = Math.round(fontPx * 0.55);
      const rowH = fontPx * 1.36;
      const totalAvailW = width - marginX * 2;
      // Auto-adapt: when only 1 line is active and no flanking avatars, use a wider centered lane.
      const laneW = count === 1
        ? Math.min(totalAvailW, width * (hasAvatars ? 0.58 : (portrait ? 0.88 : 0.72)))
        : (totalAvailW - gap * (count - 1)) / count;

      // Keep each lane aligned with its speaker, including additional slots.
      const hostFor = line => castEntryForLine(cast, line);
      const ordered = [...visibleLines].sort((a, b) => cast.indexOf(hostFor(a.line)) - cast.indexOf(hostFor(b.line)));

      const cards = ordered.map(({ line }, idx) => {
        const narrator = lineIsNarratorStyle(line);
        const speakerLabel = resolveDisplaySpeaker(line);
        const accent = speakerAccentColor(speakerLabel || line.speaker);
        const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
        ctx.font = fontDecl;
        const innerW = Math.max(60, laneW - padX * 2);
        const rows = wrapTimedLines(ctx, line, innerW, fontDecl, count === 3 ? 4 : 6);
        const secondary = wrapSecondaryRows(ctx, line, innerW, fontPx, count === 3 ? 2 : 4);
        const headerH = speakerLabel ? headerPx * 1.45 : 0;
        const secH = secondary ? (4 + secondary.rows.length * secondary.rowH) : 0;
        const cardH = padY * 2 + headerH + Math.max(1, rows.length) * rowH + secH;
        let laneX;
        if (count === 1) {
          const slot = hostFor(line)?.slot;
          laneX = slot === "left" ? marginX : slot === "right" ? width - marginX - laneW : (width - laneW) * 0.5;
        } else {
          laneX = marginX + idx * (laneW + gap);
        }
        return { line, narrator, speakerLabel, accent, fontDecl, rows, secondary, headerH, cardH, laneX };
      });

      const unifiedH = Math.min(height * 0.38, Math.max(...cards.map((c) => c.cardH)));
      const cardY = Math.max(8, bottomY - unifiedH);
      for (const entry of cast) {
        const card = count === cast.length && cards.find(c => hostFor(c.line) === entry);
        const rect = card ? { ...entry.rect, sx: card.laneX + (laneW - entry.rect.sw) / 2 } : entry.rect;
        drawCharSlot(ctx, { ...entry, rect }, animTime, activeLines, stepDt, nowPlaying, cardY);
      }

      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (const card of cards) {
        const { line, narrator, speakerLabel, accent, fontDecl, rows, secondary, headerH, laneX } = card;
        if (boxAlpha > 0.001) {
          const bgAlpha = Math.max(0.28, boxAlpha);
          ctx.fillStyle = `rgba(11, 17, 28, ${bgAlpha.toFixed(3)})`;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(bgAlpha * 0.24).toFixed(3)})`;
          ctx.lineWidth = Math.max(1.2, width * 0.0011);
          drawRoundedRect(ctx, laneX, cardY, laneW, unifiedH, radius);
          ctx.fill();
          ctx.stroke();

          ctx.save();
          drawRoundedRect(ctx, laneX, cardY, laneW, unifiedH, radius);
          ctx.clip();
          ctx.fillStyle = accent;
          ctx.fillRect(laneX, cardY, laneW, Math.max(3, height * 0.005));
          ctx.restore();
        }

        let cursorY = cardY + padY + 2;
        if (speakerLabel) {
          const spkSlot = castEntryForLine(cast, line)?.slot;
          ctx.font = `700 ${headerPx}px ${fontFamily}`;
          applyTextShadow(ctx, headerPx, outlineText);
          ctx.fillStyle = accent;
          if (spkSlot === "right") {
            ctx.textAlign = "right";
            ctx.fillText(speakerLabel, laneX + laneW - padX, cursorY, laneW - padX * 2);
            ctx.textAlign = "left";
          } else if (spkSlot === "center" || (!hasAvatars && count === 1)) {
            ctx.textAlign = "center";
            ctx.fillText(speakerLabel, laneX + laneW * 0.5, cursorY, laneW - padX * 2);
            ctx.textAlign = "left";
          } else {
            ctx.fillText(speakerLabel, laneX + padX, cursorY, laneW - padX * 2);
          }
          cursorY += headerH;
        }

        ctx.font = fontDecl;
        const bodyColor = narrator ? palette.narrator : palette.unspoken;
        const maxBottom = cardY + unifiedH - padY * 0.4;
        const alignCenter = !hasAvatars && count === 1;
        for (const row of rows) {
          if (cursorY + fontPx > maxBottom) break;
          drawWordRow(ctx, row, laneX + padX, cursorY, fontPx, bodyColor, time, {
            alignCenter,
            boxWidth: laneW - padX * 2,
            outlineText,
          });
          cursorY += rowH;
        }
        if (secondary) {
          cursorY += 4;
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            if (cursorY + secondary.fontPx > maxBottom) break;
            drawWordRow(ctx, row, laneX + padX, cursorY, secondary.fontPx, palette.secondary, time, {
              alignCenter,
              boxWidth: laneW - padX * 2,
              outlineText,
              allowKaraoke: secondaryKaraoke,
            });
            cursorY += secondary.rowH;
          }
        }
      }
      ctx.restore();
      return true;
    }

    // ---- Style 6: Speech Bubble (auto-adapts tail when avatar is off) ----

    function drawSpeechBubblePath(ctx, bx, by, bw, bh, r, tailSide, tailY, tailLen) {
      const rad = Math.min(r, bw * 0.25, bh * 0.45);
      const hasTail = tailSide === "left" || tailSide === "right";
      const tailHalf = Math.min(Math.max(7, bh * 0.22), tailLen * 0.62);
      const ty = Math.max(by + rad + tailHalf + 2, Math.min(by + bh - rad - tailHalf - 2, tailY));
      ctx.beginPath();
      ctx.moveTo(bx + rad, by);
      ctx.lineTo(bx + bw - rad, by);
      if (typeof ctx.quadraticCurveTo === "function") ctx.quadraticCurveTo(bx + bw, by, bx + bw, by + rad);
      else ctx.lineTo(bx + bw, by + rad);
      if (hasTail && tailSide === "right" && typeof ctx.quadraticCurveTo === "function") {
        ctx.lineTo(bx + bw, ty - tailHalf);
        ctx.quadraticCurveTo(bx + bw + tailLen * 0.42, ty - tailHalf * 0.08, bx + bw + tailLen, ty + tailHalf * 0.22);
        ctx.quadraticCurveTo(bx + bw + tailLen * 0.46, ty + tailHalf * 0.76, bx + bw, ty + tailHalf);
      }
      ctx.lineTo(bx + bw, by + bh - rad);
      if (typeof ctx.quadraticCurveTo === "function") ctx.quadraticCurveTo(bx + bw, by + bh, bx + bw - rad, by + bh);
      else ctx.lineTo(bx + bw - rad, by + bh);
      ctx.lineTo(bx + rad, by + bh);
      if (typeof ctx.quadraticCurveTo === "function") ctx.quadraticCurveTo(bx, by + bh, bx, by + bh - rad);
      else ctx.lineTo(bx, by + bh - rad);
      if (hasTail && tailSide === "left" && typeof ctx.quadraticCurveTo === "function") {
        ctx.lineTo(bx, ty + tailHalf);
        ctx.quadraticCurveTo(bx - tailLen * 0.46, ty + tailHalf * 0.76, bx - tailLen, ty + tailHalf * 0.22);
        ctx.quadraticCurveTo(bx - tailLen * 0.42, ty - tailHalf * 0.08, bx, ty - tailHalf);
      }
      ctx.lineTo(bx, by + rad);
      if (typeof ctx.quadraticCurveTo === "function") ctx.quadraticCurveTo(bx, by, bx + rad, by);
      else ctx.lineTo(bx + rad, by);
      ctx.closePath();
    }

    function drawBubble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
      const spec = SUBTITLE_RENDER_SPEC.styles.bubble;
      const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.0195 * scale)));
      const outlineText = boxAlpha <= 0.35;
      const radius = Math.max(14, Math.round(width * 0.0155));
      const tailSize = Math.max(16, Math.round(width * 0.016));

      const visibleLines = linesToShow.slice(0, Math.max(3, cast.length));
      if (!visibleLines.length) return false;

      const fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length > 1 ? 0.88 : 1)));
      const padX = Math.round(fontPx * 1.0);
      const padY = Math.round(fontPx * 0.62);
      const rowH = fontPx * 1.38;
      const count = visibleLines.length;
      const laneW = width * 0.96 / count;
      const above = count > 2 || (count === 2 && (portrait || cast.some(c => c.slot === "center")));
      const fit = Math.min(avatarScale, count > 1 ? 0.70 : 1.1, laneW * 0.9 / (width * 0.30));
      const sw = width * (portrait ? 0.30 : 0.22) * fit;
      const sh = height * (portrait ? 0.32 : 0.48) * fit;
      const bubbleInset = width * 0.015 + sw + tailSize;
      const maxBubbleW = above ? laneW * 0.95 : count === 2 ? width * 0.49 - bubbleInset : width * 0.54;
      const drawn = new Set();

      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (const [index, { line }] of visibleLines.entries()) {
        const narrator = lineIsNarratorStyle(line);
        const speakerLabel = resolveDisplaySpeaker(line);
        const entry = castEntryForLine(cast, line);
        const av = entry && !drawn.has(entry.key) ? entry : null;
        const accent = speakerAccentColor(speakerLabel || line.speaker);
        const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
        ctx.font = fontDecl;
        const innerMaxW = Math.max(1, maxBubbleW - padX * 2);
        const rows = wrapTimedLines(ctx, line, innerMaxW, fontDecl, 6);
        const secondary = wrapSecondaryRows(ctx, line, innerMaxW, fontPx, 4);
        if (!rows.length && !secondary) continue;

        let contentW = 0;
        ctx.font = fontDecl;
        for (const row of rows) {
          let rw = 0;
          for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
          if (rw > contentW) contentW = rw;
        }
        if (secondary) {
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            let rw = 0;
            for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
            if (rw > contentW) contentW = rw;
          }
        }
        const secH = secondary ? (4 + secondary.rows.length * secondary.rowH) : 0;
        const bw = Math.min(maxBubbleW, Math.max(fontPx * 7, contentW + padX * 2));
        const bh = padY * 2 + rows.length * rowH + secH - (rowH - fontPx) * 0.3;

        const centered = above || !av || av.slot === "center";
        const right = av?.slot === "right";
        const centerX = width * 0.02 + laneW * (index + 0.5);
        const bx = centered ? centerX - bw / 2 : right ? width - bubbleInset - bw : bubbleInset;
        const by = height * (1 - spec.bottomMarginFrac) - bh;
        if (av) {
          drawn.add(av.key);
          const sx = centered ? centerX - sw / 2 : right ? width * 0.985 - sw : width * 0.015;
          const sy = centered ? by - sh - fontPx : height * 0.97 - sh;
          renderAvatarRig(ctx, av, sx, Math.max(0, sy), sw, sh, animTime, activeLines, stepDt, nowPlaying);
        }

        if (boxAlpha > 0.001) {
          const bubbleAlpha = Math.max(0.58, Math.min(0.95, boxAlpha + 0.42));
          const tailY = by + bh * 0.5;
          ctx.save();
          ctx.shadowColor = "rgba(0, 0, 0, 0.48)";
          ctx.shadowBlur = 14;
          ctx.shadowOffsetX = 0;
          ctx.shadowOffsetY = 4;
          if (typeof ctx.createLinearGradient === "function") {
            const g = ctx.createLinearGradient(0, by, 0, by + bh);
            g.addColorStop(0, narrator
              ? `rgba(22, 32, 52, ${bubbleAlpha.toFixed(3)})`
              : `rgba(26, 33, 52, ${bubbleAlpha.toFixed(3)})`);
            g.addColorStop(1, `rgba(12, 17, 29, ${Math.min(0.97, bubbleAlpha + 0.06).toFixed(3)})`);
            ctx.fillStyle = g;
          } else {
            ctx.fillStyle = `rgba(18, 24, 38, ${bubbleAlpha.toFixed(3)})`;
          }
          ctx.strokeStyle = narrator ? "rgba(148, 163, 184, 0.72)" : accent;
          ctx.lineWidth = Math.max(2, width * 0.0018);
          ctx.lineJoin = "round";
          drawSpeechBubblePath(ctx, bx, by, bw, bh, narrator ? 10 : radius, centered ? null : av.slot, tailY, tailSize);
          ctx.fill();
          ctx.shadowColor = "transparent";
          ctx.shadowBlur = 0;
          ctx.stroke();
          ctx.restore();
        }

        if (speakerLabel) {
          const badgePx = Math.max(10, Math.round(fontPx * 0.72));
          ctx.font = `700 ${badgePx}px ${fontFamily}`;
          const tw = ctx.measureText(speakerLabel).width;
          const bPadX = Math.round(badgePx * 0.65);
          const bW = Math.min(bw * 0.75, tw + bPadX * 2);
          const bH = Math.round(badgePx * 1.42);
          const bX = av?.slot === "right"
            ? bx + bw - bW - 12
            : (!av)
              ? bx + (bw - bW) * 0.5
              : bx + 12;
          const bY = by - bH * 0.62;
          ctx.fillStyle = "rgba(12, 18, 30, 0.94)";
          ctx.strokeStyle = accent;
          ctx.lineWidth = Math.max(1.3, width * 0.0012);
          drawRoundedRect(ctx, bX, bY, bW, bH, bH * 0.5);
          ctx.fill();
          ctx.stroke();
          clearTextShadow(ctx);
          ctx.fillStyle = accent;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(speakerLabel, bX + bW * 0.5, bY + bH * 0.52, bW - bPadX);
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
        }

        ctx.font = fontDecl;
        const bodyColor = narrator ? palette.narrator : palette.unspoken;
        const alignCenter = !av;
        let cursorY = by + padY;
        for (const row of rows) {
          drawWordRow(ctx, row, bx + padX, cursorY, fontPx, bodyColor, time, {
            alignCenter,
            boxWidth: bw - padX * 2,
            outlineText,
          });
          cursorY += rowH;
        }
        if (secondary) {
          cursorY += 4;
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            drawWordRow(ctx, row, bx + padX, cursorY, secondary.fontPx, palette.secondary, time, {
              alignCenter,
              boxWidth: bw - padX * 2,
              outlineText,
              allowKaraoke: secondaryKaraoke,
            });
            cursorY += secondary.rowH;
          }
        }
      }
      ctx.restore();
      return true;
    }

    // ---- Style 7: Kinetic Pop (with bilingual secondary strip & optional speaker/avatar) ----

    function drawKinetic(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
      const spec = SUBTITLE_RENDER_SPEC.styles.kinetic;
      const visibleLines = linesToShow.slice(0, 3);
      if (!visibleLines.length && !cast.length) return false;
      const multi = visibleLines.length > 1;
      const baseFontPx = Math.round(Math.min(width * 0.058, Math.max(15, width * (multi ? 0.023 : 0.032) * scale)));
      const chunkSize = multi ? 6 : spec.wordsPerChunk;

      ctx.save();
      let bottomAnchor = height * (1 - spec.bottomMarginFrac);
      const speaking = cast.filter(entry => entry.speaking || entry.highlighted);
      const hosts = speaking.length ? speaking : cast.slice(0, 1);
      const gap = width * 0.015;
      const baseW = width * (portrait ? 0.28 : 0.17);
      const baseH = height * (portrait ? 0.24 : 0.34);


      for (let li = visibleLines.length - 1; li >= 0; li--) {
        const { line } = visibleLines[li];
        const narrator = lineIsNarratorStyle(line);
        const speakerLabel = resolveDisplaySpeaker(line);
        const accent = speakerAccentColor(speakerLabel || line.speaker);

        // Optional bilingual secondary strip directly under kinetic words.
        const secondary = wrapSecondaryRows(ctx, line, width * 0.86, Math.round(baseFontPx * 0.92), 4);
        if (secondary) {
          const sPadX = Math.round(secondary.fontPx * 0.7);
          const sPadY = Math.round(secondary.fontPx * 0.26);
          let sMaxW = 0;
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            let rw = 0;
            for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
            if (rw > sMaxW) sMaxW = rw;
          }
          const sbw = Math.min(width * 0.88, sMaxW + sPadX * 2);
          const sbh = secondary.rows.length * secondary.rowH + sPadY * 2 - (secondary.rowH - secondary.fontPx) * 0.3;
          const sbx = (width - sbw) * 0.5;
          const sby = bottomAnchor - sbh;
          const secBgAlpha = Math.max(0.56, Math.min(0.88, boxAlpha + 0.28));
          ctx.fillStyle = `rgba(6, 10, 18, ${secBgAlpha.toFixed(3)})`;
          drawRoundedRect(ctx, sbx, sby, sbw, sbh, 8);
          ctx.fill();
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.font = secondary.font;
          let sy = sby + sPadY;
          for (const row of secondary.rows) {
            drawWordRow(ctx, row, sbx + sPadX, sy, secondary.fontPx, palette.secondary, time, {
              alignCenter: true,
              boxWidth: sbw - sPadX * 2,
              outlineText: boxAlpha <= 0.48,
              allowKaraoke: secondaryKaraoke,
            });
            sy += secondary.rowH;
          }
          bottomAnchor = sby - 10;
        }

        const tokens = lineWordTokens(line).flatMap(splitWrappablePieces).filter((p) => !p.isSpace);
        if (!tokens.length) continue;

        let activeIdx = -1;
        if (karaoke) {
          const hasTimes = tokens.some((t) => Number.isFinite(t.start));
          if (hasTimes) {
            for (let i = 0; i < tokens.length; i++) {
              if (Number.isFinite(tokens[i].start) && tokens[i].start <= time) activeIdx = i;
            }
          } else if (Number.isFinite(line.start) && Number.isFinite(line.end) && line.end > line.start) {
            const prog = Math.max(0, Math.min(0.999, (time - line.start) / (line.end - line.start)));
            activeIdx = Math.floor(prog * tokens.length);
          }
        }
        const focusIdx = Math.max(0, activeIdx);
        const chunkStart = Math.floor(focusIdx / chunkSize) * chunkSize;
        const chunk = tokens.slice(chunkStart, chunkStart + chunkSize);

        const spaceW = baseFontPx * 0.34;
        const measured = chunk.map((tok, i) => {
          const isCurrent = karaoke && (chunkStart + i) === activeIdx;
          const wordPx = isCurrent ? Math.round(baseFontPx * spec.activeScale) : baseFontPx;
          const weight = isCurrent ? 900 : 800;
          const decl = `${narrator ? "italic " : ""}${weight} ${wordPx}px ${fontFamily}`;
          ctx.font = decl;
          return {
            tok,
            isCurrent,
            spoken: !karaoke || (chunkStart + i) <= activeIdx,
            wordPx,
            decl,
            w: ctx.measureText(tok.text).width,
          };
        });

        const totalW = measured.reduce((sum, m, i) => sum + m.w + (i > 0 ? spaceW : 0), 0);
        const maxRowW = width * 0.88;
        const fitScale = totalW > maxRowW ? maxRowW / totalW : 1;
        const effW = totalW * fitScale;
        const rowH = baseFontPx * spec.activeScale * 1.15;
        const rowY = bottomAnchor - rowH;

        if (boxAlpha > 0.05) {
          const padX = baseFontPx * 0.7;
          const padY = baseFontPx * 0.25;
          ctx.fillStyle = `rgba(6, 10, 18, ${(boxAlpha * 0.72).toFixed(3)})`;
          drawRoundedRect(ctx, (width - effW) * 0.5 - padX, rowY - padY, effW + padX * 2, rowH + padY * 2, 12);
          ctx.fill();
        }

        let x = (width - effW) * 0.5;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        const midY = rowY + rowH * 0.52;
        for (let i = 0; i < measured.length; i++) {
          const m = measured[i];
          const scaledPx = Math.max(12, Math.round(m.wordPx * fitScale));
          const decl = `${narrator ? "italic " : ""}${m.isCurrent ? 900 : 800} ${scaledPx}px ${fontFamily}`;
          ctx.font = decl;
          const w = m.w * fitScale;
          if (m.isCurrent) {
            clearTextShadow(ctx);
            ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
            drawRoundedRect(ctx, x - 6, midY - scaledPx * 0.62, w + 12, scaledPx * 1.24, 8);
            ctx.fill();
          }
          applyTextShadow(ctx, scaledPx, true);
          if (typeof ctx.strokeText === "function") {
            ctx.lineWidth = Math.max(3, scaledPx * 0.14);
            ctx.strokeStyle = "rgba(0, 0, 0, 0.94)";
            ctx.lineJoin = "round";
            ctx.strokeText(m.tok.text, x, midY);
          }
          ctx.fillStyle = m.isCurrent ? accent : m.spoken ? "#ffffff" : "rgba(241, 245, 249, 0.78)";
          ctx.fillText(m.tok.text, x, midY);
          x += w + spaceW * fitScale;
        }

        if (speakerLabel) {
          const pillPx = Math.max(11, Math.round(baseFontPx * 0.46));
          ctx.font = `700 ${pillPx}px ${fontFamily}`;
          const label = String(speakerLabel).toUpperCase();
          const tw = ctx.measureText(label).width;
          const pW = tw + pillPx * 1.9;
          const pH = pillPx * 1.65;
          const pX = (width - pW) * 0.5;
          const pY = rowY - pH - 6;
          clearTextShadow(ctx);
          ctx.fillStyle = "rgba(10, 15, 26, 0.86)";
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.5;
          drawRoundedRect(ctx, pX, pY, pW, pH, pH * 0.5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = accent;
          ctx.beginPath();
          if (typeof ctx.arc === "function") ctx.arc(pX + pillPx * 0.7, pY + pH * 0.5, pillPx * 0.25, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#f8fafc";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(label, pX + pillPx * 1.25, pY + pH * 0.52);
          bottomAnchor = pY - 14;
        } else {
          bottomAnchor = rowY - 14;
        }
      }
      // The final word and name-pill positions determine the room above the text.
      if (hosts.length) {
        const fit = Math.min(avatarScale, (width * 0.94 / hosts.length - gap) / baseW, Math.max(0, bottomAnchor - 4) / baseH);
        const sw = baseW * fit, sh = baseH * fit;
        const start = (width - hosts.length * (sw + gap) + gap) / 2;
        hosts.forEach((entry, i) => {
          renderAvatarRig(ctx, entry, start + i * (sw + gap), bottomAnchor - sh, sw, sh, animTime, activeLines, stepDt, nowPlaying);
        });
      }
      ctx.restore();
      return true;
    }

    // ---- Style 8: Lower-Third (auto-adapts without medallion & without speaker header) ----

    function drawLowerThird(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
      const spec = SUBTITLE_RENDER_SPEC.styles.lower_third;
      const visibleLines = linesToShow.slice(0, Math.max(3, cast.length));
      if (!visibleLines.length) return false;
      const baseFontPx = Math.round(Math.min(width * 0.04, Math.max(12, width * 0.0185 * scale)));
      const marginX = width * spec.marginXFrac;
      const bottomY = height * (1 - spec.bottomMarginFrac);
      const radius = Math.max(6, Math.round(width * 0.0075));
      const outlineText = boxAlpha <= 0.48;
      const multi = visibleLines.length > 1;
      const fontPx = Math.max(12, Math.round(baseFontPx * (multi ? 0.88 : 1)));
      const rowH = fontPx * 1.36;
      const padX = Math.round(fontPx * 0.9);
      const padY = Math.round(fontPx * 0.52);
      const available = width - marginX * 2;
      const medallion = Math.min(width * 0.18, height * 0.22, Math.max(52, height * 0.135 * Math.max(0.75, avatarScale)));
      const slotWidth = multi && !portrait ? (available - width * 0.025) / 2 : width * (portrait ? 0.88 : 0.68);
      const drawn = new Set();
      const cards = [];
      const usedSides = new Set();

      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";

      visibleLines.forEach(({ line }, idx) => {
        const narrator = lineIsNarratorStyle(line);
        const speakerLabel = resolveDisplaySpeaker(line);
        const castEntry = castEntryForLine(cast, line);
        let side = castEntry?.slot || (idx === 1 ? "right" : "left");
        if (multi && !portrait) {
          if (side === "center") side = usedSides.has("left") ? "right" : "left";
          if (usedSides.has(side) && usedSides.size < 2) {
            side = side === "right" ? "left" : "right";
          }
        }
        usedSides.add(side);
        const badge = castEntry && !drawn.has(castEntry.key);
        const reserve = badge ? medallion + fontPx * 0.65 : 0;
        const cardMaxW = slotWidth - reserve;

        const accent = speakerAccentColor(speakerLabel || line.speaker);
        const cueTag = speakerLabel ? extractCueBadge(line.cues) : "";
        const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
        ctx.font = fontDecl;
        const innerW = Math.max(80, cardMaxW - padX * 2 - 6);
        const rows = wrapTimedLines(ctx, line, innerW, fontDecl, multi ? 4 : 6);
        const secondary = wrapSecondaryRows(ctx, line, innerW, fontPx, multi ? 2 : 4);
        if (!rows.length && !secondary) return;

        let contentW = 0;
        ctx.font = fontDecl;
        for (const row of rows) {
          let rw = 0;
          for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
          if (rw > contentW) contentW = rw;
        }
        if (secondary) {
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            let rw = 0;
            for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
            if (rw > contentW) contentW = rw;
          }
        }
        const namePx = Math.max(11, Math.round(fontPx * 0.82));
        const headerW = speakerLabel ? (String(speakerLabel).length * namePx * 0.72 + (cueTag ? cueTag.length * namePx * 0.6 + 26 : 0)) : 0;
        const cardW = Math.min(cardMaxW, Math.max(headerW + padX * 2 + 12, contentW + padX * 2 + 12));
        const headerH = speakerLabel ? namePx * 1.48 : 0;
        const secH = secondary ? (3 + secondary.rows.length * secondary.rowH) : 0;
        const cardH = padY * 2 + headerH + rows.length * rowH + secH;

        const groupW = cardW + reserve;
        const groupH = badge ? Math.max(cardH, medallion) : cardH;
        const groupX = side === "center" ? (width - groupW) / 2 : side === "right" ? width - marginX - groupW : marginX;
        const groupY = placeCard(cards, groupX, groupW, groupH, bottomY, 10);
        const cardX = side === "right" ? groupX : groupX + reserve;
        const cardY = groupY + (groupH - cardH) / 2;
        if (badge) {
          drawn.add(castEntry.key);
          const mx = side === "right" ? groupX + groupW - medallion : groupX;
          renderAvatarRig(ctx, castEntry, mx, groupY + (groupH - medallion) / 2, medallion, medallion,
            animTime, activeLines, stepDt, nowPlaying, { circular: true, ringColor: accent });
        }

        if (boxAlpha > 0.001) {
          const bgAlpha = Math.max(0.55, Math.min(0.94, boxAlpha + 0.35));
          ctx.fillStyle = `rgba(9, 14, 24, ${bgAlpha.toFixed(3)})`;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(bgAlpha * 0.2).toFixed(3)})`;
          ctx.lineWidth = Math.max(1, width * 0.0009);
          drawRoundedRect(ctx, cardX, cardY, cardW, cardH, radius);
          ctx.fill();
          ctx.stroke();

          ctx.save();
          drawRoundedRect(ctx, cardX, cardY, cardW, cardH, radius);
          ctx.clip();
          ctx.fillStyle = accent;
          const barW = Math.max(4, width * 0.0032);
          ctx.fillRect(side === "right" ? cardX + cardW - barW : cardX, cardY, barW, cardH);
          ctx.restore();
        }

        const innerX = cardX + padX + (side === "left" ? 4 : 0);
        let cursorY = cardY + padY;
        if (speakerLabel) {
          ctx.font = `700 ${namePx}px ${fontFamily}`;
          applyTextShadow(ctx, namePx, outlineText);
          ctx.fillStyle = accent;
          const label = String(speakerLabel).toUpperCase();
          ctx.fillText(label, innerX, cursorY, cardW - padX * 2);
          if (cueTag) {
            const lw = ctx.measureText(label).width;
            const tagPx = Math.max(9, Math.round(namePx * 0.72));
            ctx.font = `700 ${tagPx}px ${fontFamily}`;
            const tw = ctx.measureText(cueTag).width;
            const tx = innerX + lw + 10;
            if (tx + tw + 14 < cardX + cardW - padX) {
              clearTextShadow(ctx);
              ctx.fillStyle = "rgba(255, 255, 255, 0.14)";
              drawRoundedRect(ctx, tx, cursorY + 1, tw + 12, tagPx * 1.45, 4);
              ctx.fill();
              ctx.fillStyle = "#e2e8f0";
              ctx.fillText(cueTag, tx + 6, cursorY + 3);
            }
          }
          cursorY += headerH;
        }

        ctx.font = fontDecl;
        const bodyColor = narrator ? palette.narrator : palette.unspoken;
        for (const row of rows) {
          drawWordRow(ctx, row, innerX, cursorY, fontPx, bodyColor, time, { outlineText });
          cursorY += rowH;
        }
        if (secondary) {
          cursorY += 3;
          ctx.font = secondary.font;
          for (const row of secondary.rows) {
            drawWordRow(ctx, row, innerX, cursorY, secondary.fontPx, palette.secondary, time, { outlineText, allowKaraoke: secondaryKaraoke });
            cursorY += secondary.rowH;
          }
        }
      });

      ctx.restore();
      return true;
    }

    // ---- Style 9: Broadcast CC (auto-adapts without avatar & without speaker prefix) ----

    function drawCaption(ctx, time, animTime, cast, linesToShow, activeLines, sounds, stepDt, nowPlaying) {
      const spec = SUBTITLE_RENDER_SPEC.styles.caption;
      const sfxBadges = activeSoundCaptions(sounds, time);
      const visibleLines = linesToShow.slice(0, 3);
      if (!visibleLines.length && !sfxBadges.length && !cast.length) return false;

      const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.020 * scale)));
      const multi = visibleLines.length > 1;
      let fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length >= 3 ? 0.82 : multi ? 0.90 : 1)));
      const gap = width * 0.01;
      const baseW = width * (portrait ? 0.24 : 0.16);
      const fit = Math.min(avatarScale, (width * 0.34 / Math.max(1, cast.length) - gap) / baseW);
      const sw = baseW * fit, sh = height * (portrait ? 0.24 : 0.34) * fit;
      const reserve = cast.length * (sw + gap);
      const maxW = Math.min(width * spec.maxWidthFrac, width * 0.96 - reserve);
      const ccAlpha = boxAlpha > 0.001 ? Math.max(spec.minOpaqueAlpha, boxAlpha) : 0;

      // Auto-shrink slightly when a long bilingual caption needs more than 4 rows.
      const buildBlocks = (px) => {
        const pX = Math.round(px * 0.85);
        const iMaxW = Math.max(80, maxW - pX * 2);
        const rH = px * 1.38;
        const outBlocks = [];
        let tH = 0;
        let cW = 0;
        let rowCount = 0;
        for (const { line } of visibleLines) {
          const narrator = lineIsNarratorStyle(line);
          const speakerLabel = resolveDisplaySpeaker(line);
          const bodyFont = `${narrator ? "italic " : ""}500 ${px}px ${fontFamily}`;
          ctx.font = bodyFont;
          const prefixPieces = speakerLabel
            ? [{
                text: `● ${String(speakerLabel).toUpperCase()}: `,
                start: null,
                end: null,
                isSpace: false,
                isSpeaker: true,
                speakerColor: speakerAccentColor(speakerLabel),
              }]
            : null;
          const rows = wrapTimedLines(ctx, line, iMaxW, bodyFont, multi ? 4 : 6, prefixPieces);
          const secondary = wrapSecondaryRows(ctx, line, iMaxW, px, multi ? 2 : 4);
          if (rows.length || secondary) {
            outBlocks.push({ rows, secondary, narrator, bodyFont });
            rowCount += rows.length + (secondary ? secondary.rows.length : 0);
            ctx.font = bodyFont;
            for (const row of rows) {
              tH += rH;
              let rw = 0;
              for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
              if (rw > cW) cW = rw;
            }
            if (secondary) {
              ctx.font = secondary.font;
              tH += 3;
              for (const row of secondary.rows) {
                tH += secondary.rowH;
                let rw = 0;
                for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
                if (rw > cW) cW = rw;
              }
            }
          }
        }
        return { blocks: outBlocks, totalH: tH, contentW: cW, padX: pX, rowH: rH, rowCount };
      };

      let built = buildBlocks(fontPx);
      if (!multi && built.rowCount > 4) {
        for (const factor of [0.88, 0.78]) {
          fontPx = Math.max(12, Math.round(baseFontPx * factor));
          built = buildBlocks(fontPx);
          if (built.rowCount <= 4) break;
        }
      }
      const padX = built.padX;
      const padY = Math.round(fontPx * 0.42);
      const rowH = built.rowH;
      const blocks = built.blocks;
      let totalH = built.totalH;
      let contentW = built.contentW;
      const speakerFont = `700 ${fontPx}px ${fontFamily}`;

      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      let anchorBottom = height * (1 - spec.bottomMarginFrac);

      const bw = Math.min(maxW, contentW + padX * 2);
      const bx = Math.max(width * 0.02 + reserve, (width - bw) / 2);
      cast.forEach((entry, i) => {
        const x = bx - reserve + i * (sw + gap);
        renderAvatarRig(ctx, { ...entry, slot: "left" }, x, height * 0.98 - sh, sw, sh, animTime, activeLines, stepDt, nowPlaying);
      });
      if (blocks.length) {
        const bh = totalH + padY * 2 - (rowH - fontPx) * 0.3;
        const by = Math.max(8, anchorBottom - bh);
        if (ccAlpha > 0.001) {
          ctx.fillStyle = `rgba(0, 0, 0, ${ccAlpha.toFixed(3)})`;
          ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
          ctx.lineWidth = 1;
          drawRoundedRect(ctx, bx, by, bw, bh, 5);
          ctx.fill();
          ctx.stroke();
        }
        let cursorY = by + padY;
        for (const block of blocks) {
          const defaultColor = block.narrator ? palette.narrator : palette.unspoken;
          for (const row of block.rows) {
            drawWordRow(ctx, row, bx + padX, cursorY, fontPx, defaultColor, time, {
              alignCenter: !multi,
              boxWidth: bw - padX * 2,
              speakerFont,
              bodyFont: block.bodyFont,
              outlineText: ccAlpha < 0.35,
            });
            cursorY += rowH;
          }
          if (block.secondary) {
            cursorY += 3;
            ctx.font = block.secondary.font;
            for (const row of block.secondary.rows) {
              drawWordRow(ctx, row, bx + padX, cursorY, block.secondary.fontPx, palette.secondary, time, {
                alignCenter: !multi,
                boxWidth: bw - padX * 2,
                outlineText: ccAlpha < 0.35,
                allowKaraoke: secondaryKaraoke,
              });
              cursorY += block.secondary.rowH;
            }
          }
        }
        anchorBottom = by - 8;
      }

      if (sfxBadges.length) {
        const sfxPx = Math.max(11, Math.round(baseFontPx * 0.8));
        const sfxText = sfxBadges.join("  ");
        ctx.font = `italic 600 ${sfxPx}px ${fontFamily}`;
        const sw = Math.min(maxW - padX * 2, ctx.measureText(sfxText).width);
        const sPadX = Math.round(sfxPx * 0.72);
        const sPadY = Math.round(sfxPx * 0.32);
        const bw = sw + sPadX * 2;
        const bh = sfxPx + sPadY * 2;
        const bx = Math.max(width * 0.02 + reserve, (width - bw) * 0.5);
        const by = Math.max(8, anchorBottom - bh);
        if (ccAlpha > 0.001) {
          ctx.fillStyle = `rgba(4, 12, 22, ${Math.min(0.95, ccAlpha).toFixed(3)})`;
          ctx.strokeStyle = "rgba(186, 230, 253, 0.38)";
          ctx.lineWidth = 1;
          drawRoundedRect(ctx, bx, by, bw, bh, 5);
          ctx.fill();
          ctx.stroke();
        }
        applyTextShadow(ctx, sfxPx, true);
        ctx.fillStyle = spec.sfxColor;
        ctx.fillText(sfxText, bx + sPadX, by + sPadY, bw - sPadX * 2);
      }

      ctx.restore();
      return true;
    }

    // ---- Main Draw Entry Point (also covers vn, rpg, cinema) ----

    function draw(ctx, time, scene = {}, options = null) {
      const { activeLines = [], primaryLine = null, sounds = [] } = scene;
      const speakers = showAvatar ? scene.cast || [] : [];
      const linesToShow = activeLines.length ? activeLines : (primaryLine ? [primaryLine] : []);
      const stepDt = options?.dt ?? fixedDt;
      const nowPlaying = options?.playing !== undefined ? Boolean(options.playing) : true;
      const animTime = options?.animTime !== undefined ? options.animTime : time;

      if (style === "kinetic") {
        return drawKinetic(ctx, time, animTime, speakers, linesToShow, activeLines, stepDt, nowPlaying);
      }
      if (style === "caption") {
        return drawCaption(ctx, time, animTime, speakers, linesToShow, activeLines, sounds, stepDt, nowPlaying);
      }
      if (!speakers.length && !linesToShow.length) return false;
      if (style === "ensemble") {
        return drawEnsemble(ctx, time, animTime, stagePortraits(speakers), linesToShow, activeLines, stepDt, nowPlaying);
      }
      if (style === "bubble") {
        const speaking = speakers.filter(entry => entry.highlighted || entry.speaking);
        return drawBubble(ctx, time, animTime, speaking, linesToShow, activeLines, stepDt, nowPlaying);
      }
      if (style === "lower_third") {
        return drawLowerThird(ctx, time, animTime, speakers, linesToShow, activeLines, stepDt, nowPlaying);
      }
      const effectiveCast = style === "vn" ? stagePortraits(speakers) : flankDialogue(speakers);
      if (style === "classic") {
        for (const entry of effectiveCast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
        return linesToShow.length ? drawClassic(ctx, time, linesToShow, effectiveCast) : effectiveCast.length > 0;
      }
      const cinemaSpec = SUBTITLE_RENDER_SPEC.styles.cinema;
      const cinemaEdge = Math.max(0, (boxAlpha - cinemaSpec.vignetteEdgeThreshold) / (1 - cinemaSpec.vignetteEdgeThreshold)) * boxAlpha;

      if (style === "cinema" && boxAlpha > 0) {
        const topH = height * Math.max(cinemaSpec.topBarMinFrac, Math.min(cinemaSpec.topBarMaxFrac, cinemaSpec.topBarBaseFrac * boxScale));
        if (typeof ctx.createLinearGradient === "function") {
          const tg = ctx.createLinearGradient(0, 0, 0, topH);
          tg.addColorStop(0, `rgba(0, 0, 0, ${boxAlpha.toFixed(3)})`);
          tg.addColorStop(0.62, `rgba(0, 0, 0, ${(boxAlpha * 0.72 + cinemaEdge * 0.28).toFixed(3)})`);
          tg.addColorStop(1, `rgba(0, 0, 0, ${cinemaEdge.toFixed(3)})`);
          ctx.fillStyle = tg;
        } else {
          ctx.fillStyle = `rgba(0, 0, 0, ${boxAlpha.toFixed(3)})`;
        }
        ctx.fillRect(0, 0, width, topH);
      }

      if (style === "vn" && !linesToShow.length) {
        for (const entry of effectiveCast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
      }

      if (linesToShow.length) {
        const leftInset = Math.max(0, ...effectiveCast.map(c => c.slot === "left" ? c.reserve || 0 : 0));
        const rightInset = Math.max(0, ...effectiveCast.map(c => c.slot === "right" ? c.reserve || 0 : 0));
        const noChars = !effectiveCast.length;
        const baseFontPx = Math.round(Math.min(width * 0.046, Math.max(width * 0.012, width * 0.0205 * scale)));
        const strokeW = Math.max(1.5, width * 0.0014);
        const vnRadius = Math.max(7, Math.round(width * 0.0075));
        const rpgRadius = Math.max(8, Math.round(width * 0.0095));
        const single = linesToShow.length === 1;
        const primary = linesToShow[0].line;
        const primaryNarrator = lineIsNarratorStyle(primary);
        const primarySpeakerLabel = resolveDisplaySpeaker(primary);
        const primaryEntry = castEntryForLine(effectiveCast, primary);
        const primarySlot = primaryEntry?.slot;
        const primaryOnStage = Boolean(primarySlot);
        const primaryAccent = speakerAccentColor(primarySpeakerLabel || primary.speaker);

        let bx, by, bw, bh, padL, padR, bottomMargin, maxBh;
        if (style === "vn") {
          const vnSpec = SUBTITLE_RENDER_SPEC.styles.vn;
          bx = width * vnSpec.leftFrac;
          bw = width * vnSpec.widthFrac;
          const baseFrac = noChars ? vnSpec.heightMinFrac : vnSpec.heightBaseFrac * boxScale;
          bh = height * Math.max(vnSpec.heightMinFrac, Math.min(vnSpec.heightMaxFrac, baseFrac));
          maxBh = height * vnSpec.heightMaxFrac;
          bottomMargin = height * vnSpec.bottomMarginFrac;
          padL = baseFontPx * 1.35;
          padR = baseFontPx * 1.25;
        } else if (style === "rpg") {
          const rpgSpec = SUBTITLE_RENDER_SPEC.styles.rpg;
          bx = width * rpgSpec.leftFrac;
          bw = width * rpgSpec.widthFrac;
          const baseFrac = noChars ? rpgSpec.heightMinFrac : rpgSpec.heightBaseFrac * boxScale;
          bh = height * Math.max(rpgSpec.heightMinFrac, Math.min(rpgSpec.heightMaxFrac, baseFrac));
          maxBh = height * rpgSpec.heightMaxFrac;
          bottomMargin = height * rpgSpec.bottomMarginFrac;
          padL = leftInset ? leftInset + width * 0.045 - bx : baseFontPx * 1.35;
          padR = rightInset ? rightInset + width * 0.045 - bx : baseFontPx * 1.35;
        } else {
          bx = 0;
          bw = width;
          const baseFrac = noChars ? cinemaSpec.heightMinFrac : cinemaSpec.heightBaseFrac * boxScale;
          bh = height * Math.max(cinemaSpec.heightMinFrac, Math.min(cinemaSpec.heightMaxFrac, baseFrac));
          maxBh = height * cinemaSpec.heightMaxFrac;
          bottomMargin = 0;
          padL = leftInset ? leftInset + width * 0.045 - bx : width * (noChars ? 0.08 : 0.045);
          padR = rightInset ? rightInset + width * 0.045 - bx : width * (noChars ? 0.08 : 0.045);
        }

        const textX = bx + padL;
        const textMaxW = Math.max(80, bw - padL - padR);
        const cinemaCentered = style === "cinema" && noChars && single;
        const cinemaRight = style === "cinema" && single && primarySlot === "right";
        const innerPadY = baseFontPx * (style === "cinema" ? 0.48 : style === "vn" ? 0.58 : 0.66);
        const outlineText = boxAlpha <= 0.48;

        let singleLayout = null;
        let multiLayout = null;
        if (single) {
          const showInsideHeader =
            (style === "rpg" && !primaryOnStage && Boolean(primarySpeakerLabel))
            || (style === "cinema" && Boolean(primarySpeakerLabel));
          const hasWords = Boolean(normalizeWordsObject(primary.text, primary.words)?.items?.length);
          const bodyDefaultColor = primaryNarrator
            ? palette.narrator
            : (style === "cinema" && (!hasWords || !karaoke) ? (palette.unspokenUntimed || "#f8fafc") : palette.unspoken);
          const fontStylePrefix = primaryNarrator ? "italic " : "";
          const availHBase = Math.max(baseFontPx * 1.8, bh - innerPadY * 2);

          let fontPx = baseFontPx;
          let rows = [];
          let secondary = null;
          let headerH = 0;
          let rowH = fontPx * 1.38;
          for (const factor of [1, 0.90, 0.80, 0.72, 0.64]) {
            fontPx = Math.max(12, Math.round(baseFontPx * factor));
            headerH = showInsideHeader ? fontPx * (style === "cinema" ? 0.98 : 1.24) : 0;
            rowH = fontPx * 1.38;
            const fontDecl = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
            ctx.font = fontDecl;
            rows = wrapTimedLines(ctx, primary, textMaxW, fontDecl, 8);
            secondary = wrapSecondaryRows(ctx, primary, textMaxW, fontPx, 4);
            const secH = secondary ? (4 + secondary.rows.length * secondary.rowH) : 0;
            if (headerH + rows.length * rowH + secH <= availHBase + 2) break;
          }
          const secH = secondary ? (4 + secondary.rows.length * secondary.rowH) : 0;
          const neededBh = headerH + rows.length * rowH + secH + innerPadY * 2;
          if (neededBh > bh) bh = Math.min(maxBh, neededBh);
          const availH = Math.max(baseFontPx * 1.8, bh - innerPadY * 2);
          const maxFitRows = Math.max(1, Math.floor((availH - headerH - secH + 2) / rowH));
          if (rows.length > maxFitRows) rows = rows.slice(0, maxFitRows);
          singleLayout = { showInsideHeader, bodyDefaultColor, fontStylePrefix, fontPx, rows, secondary, headerH, rowH };
        } else {
          const multiCount = linesToShow.length;
          const multiFontPx = Math.max(12, Math.round(baseFontPx * (multiCount > 2 ? 0.76 : 0.88)));
          const eyebrowPx = Math.max(10, Math.round(multiFontPx * 0.74));
          const rowH = multiFontPx * (multiCount > 2 ? 1.26 : 1.34);
          const topPad = innerPadY * (multiCount > 2 ? 0.48 : 0.64);
          const bottomPad = innerPadY * 0.44;
          const blockGap = Math.max(4, Math.round(multiFontPx * 0.28));
          const items = [];
          let totalH = 0;
          for (const { line } of linesToShow) {
            const narrator = lineIsNarratorStyle(line);
            const spkLabel = resolveDisplaySpeaker(line);
            const right = !narrator && castEntryForLine(effectiveCast, line)?.slot === "right";
            const label = spkLabel ? String(spkLabel).toUpperCase() : "";
            const headerH = label ? Math.round(eyebrowPx * 1.26) : 0;
            const fontDecl = `${narrator ? "italic " : ""}500 ${multiFontPx}px ${fontFamily}`;
            ctx.font = fontDecl;
            const maxRowsPerSpeaker = multiCount > 2 ? 2 : 3;
            const rows = wrapTimedLines(ctx, line, textMaxW, fontDecl, maxRowsPerSpeaker);
            const secondary = wrapSecondaryRows(ctx, line, textMaxW, multiFontPx, 2);
            totalH += headerH + rows.length * rowH + (secondary ? (3 + secondary.rows.length * secondary.rowH) : 0) + blockGap;
            items.push({ line, narrator, spkLabel, right, label, headerH, eyebrowPx, fontDecl, rows, secondary });
          }
          if (items.length) totalH -= blockGap;
          const neededBh = topPad + bottomPad + totalH;
          if (neededBh > bh) bh = Math.min(maxBh, neededBh);
          multiLayout = { multiFontPx, rowH, topPad, bottomPad, blockGap, items };
        }

        by = height - bh - bottomMargin;

        if (style === "vn") {
          for (const entry of effectiveCast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying, by);
          if (boxAlpha > 0) {
            if (typeof ctx.createLinearGradient === "function") {
              const grad = ctx.createLinearGradient(0, by, 0, by + bh);
              grad.addColorStop(0, `rgba(13, 30, 44, ${boxAlpha.toFixed(3)})`);
              grad.addColorStop(1, `rgba(8, 19, 30, ${Math.min(1, boxAlpha * 1.12).toFixed(3)})`);
              ctx.fillStyle = grad;
            } else {
              ctx.fillStyle = `rgba(13, 30, 44, ${boxAlpha.toFixed(3)})`;
            }
            ctx.strokeStyle = `rgba(165, 224, 240, ${(boxAlpha * 0.58).toFixed(3)})`;
            ctx.lineWidth = strokeW;
            drawRoundedRect(ctx, bx, by, bw, bh, vnRadius);
            ctx.fill();
            ctx.stroke();

            ctx.save();
            drawRoundedRect(ctx, bx, by, bw, bh, vnRadius);
            ctx.clip();
            ctx.fillStyle = primaryAccent;
            ctx.fillRect(bx, by, Math.max(3, width * 0.0025), bh);
            ctx.restore();
          }

          if (single && primarySpeakerLabel) {
            const tabFontPx = Math.round(baseFontPx * 0.94);
            ctx.save();
            ctx.font = `700 ${tabFontPx}px ${fontFamily}`;
            const tw = ctx.measureText(primarySpeakerLabel).width;
            const tabPadX = Math.round(tabFontPx * 0.85);
            const tabPadY = Math.round(tabFontPx * 0.24);
            const tabW = Math.min(bw * 0.6, tw + tabPadX * 2);
            const tabH = tabFontPx + tabPadY * 2;
            const tabInset = baseFontPx * 1.05;
            const tabX = primarySlot === "right" ? bx + bw - tabW - tabInset
              : primarySlot === "center" ? bx + (bw - tabW) * 0.5 : bx + tabInset;
            const tabY = by - tabH;
            const tabAlpha = Math.min(1, boxAlpha * 0.88 + 0.34);
            ctx.fillStyle = `rgba(14, 34, 50, ${tabAlpha.toFixed(3)})`;
            ctx.strokeStyle = `rgba(165, 224, 240, ${(boxAlpha * 0.55 + 0.18).toFixed(3)})`;
            ctx.lineWidth = strokeW;
            drawRoundedRect(ctx, tabX, tabY, tabW, tabH, [7, 7, 0, 0]);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = primaryAccent;
            ctx.fillRect(tabX, tabY + 2, Math.max(3, width * 0.0025), tabH - 2);
            applyTextShadow(ctx, tabFontPx);
            ctx.fillStyle = primaryAccent;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(primarySpeakerLabel, tabX + tabPadX, tabY + tabH * 0.52, tabW - tabPadX * 1.6);
            ctx.restore();
          }
        } else if (style === "rpg") {
          if (boxAlpha > 0) {
            if (typeof ctx.createLinearGradient === "function") {
              const grad = ctx.createLinearGradient(0, by, 0, by + bh);
              grad.addColorStop(0, `rgba(26, 18, 12, ${boxAlpha.toFixed(3)})`);
              grad.addColorStop(1, `rgba(14, 10, 7, ${Math.min(1, boxAlpha * 1.12).toFixed(3)})`);
              ctx.fillStyle = grad;
            } else {
              ctx.fillStyle = `rgba(20, 15, 11, ${boxAlpha.toFixed(3)})`;
            }
            ctx.strokeStyle = `rgba(217, 173, 98, ${(boxAlpha * 0.68).toFixed(3)})`;
            ctx.lineWidth = strokeW;
            drawRoundedRect(ctx, bx, by, bw, bh, rpgRadius);
            ctx.fill();
            ctx.stroke();

            const inset = Math.max(4, Math.round(width * 0.0035));
            ctx.strokeStyle = `rgba(245, 208, 128, ${(boxAlpha * 0.3).toFixed(3)})`;
            ctx.lineWidth = Math.max(1, strokeW * 0.65);
            drawRoundedRect(ctx, bx + inset, by + inset, bw - inset * 2, bh - inset * 2, Math.max(4, rpgRadius - inset));
            ctx.stroke();

            const d = Math.max(2.5, width * 0.0022);
            ctx.fillStyle = `rgba(245, 208, 128, ${(boxAlpha * 0.65).toFixed(3)})`;
            const corners = [
              [bx + inset + d * 1.5, by + inset + d * 1.5],
              [bx + bw - inset - d * 1.5, by + inset + d * 1.5],
              [bx + inset + d * 1.5, by + bh - inset - d * 1.5],
              [bx + bw - inset - d * 1.5, by + bh - inset - d * 1.5],
            ];
            for (const [cx, cy] of corners) {
              ctx.beginPath();
              ctx.moveTo(cx, cy - d);
              ctx.lineTo(cx + d, cy);
              ctx.lineTo(cx, cy + d);
              ctx.lineTo(cx - d, cy);
              ctx.closePath();
              ctx.fill();
            }
          }
        } else {
          if (boxAlpha > 0) {
            if (typeof ctx.createLinearGradient === "function") {
              const bg = ctx.createLinearGradient(0, by + bh, 0, by);
              bg.addColorStop(0, `rgba(0, 0, 0, ${Math.min(1, boxAlpha * 1.15).toFixed(3)})`);
              bg.addColorStop(0.68, `rgba(0, 0, 0, ${(boxAlpha * 0.85 + cinemaEdge * 0.15).toFixed(3)})`);
              bg.addColorStop(1, `rgba(0, 0, 0, ${cinemaEdge.toFixed(3)})`);
              ctx.fillStyle = bg;
            } else {
              ctx.fillStyle = `rgba(0, 0, 0, ${boxAlpha.toFixed(3)})`;
            }
            ctx.fillRect(bx, by, bw, bh);
            if (cinemaEdge > 0.01) {
              ctx.strokeStyle = `rgba(255, 255, 255, ${(cinemaEdge * 0.16).toFixed(3)})`;
              ctx.lineWidth = Math.max(1, width * 0.0008);
              ctx.beginPath();
              ctx.moveTo(0, by);
              ctx.lineTo(width, by);
              ctx.stroke();
            }
          }
        }

        ctx.save();
        ctx.textAlign = "left";
        ctx.textBaseline = "top";

        if (single && singleLayout) {
          const { showInsideHeader, bodyDefaultColor, fontStylePrefix, fontPx, rows, secondary, headerH, rowH } = singleLayout;
          const secH = secondary ? (4 + secondary.rows.length * secondary.rowH) : 0;
          const contentH = headerH + rows.length * rowH + secH;
          let cursorY = (style === "cinema" || (noChars && !showInsideHeader))
            ? by + Math.max(innerPadY * 0.6, (bh - contentH) * 0.5)
            : by + innerPadY;

          if (showInsideHeader && primarySpeakerLabel) {
            applyTextShadow(ctx, fontPx, outlineText);
            if (style === "cinema") {
              const eyebrowPx = Math.max(10, Math.round(fontPx * 0.72));
              ctx.font = `600 ${eyebrowPx}px ${fontFamily}`;
              ctx.fillStyle = cinemaSpec.eyebrowColor;
              const label = String(primarySpeakerLabel).toUpperCase();
              ctx.textAlign = cinemaCentered ? "center" : primarySlot === "right" ? "right" : "left";
              const offset = cinemaCentered ? 0.5 : primarySlot === "right" ? 1 : 0;
              ctx.fillText(label, textX + textMaxW * offset, cursorY, textMaxW);
              ctx.textAlign = "left";
            } else {
              ctx.font = `700 ${Math.round(fontPx * 0.92)}px ${fontFamily}`;
              ctx.fillStyle = SUBTITLE_RENDER_SPEC.styles.rpg.speakerColor;
              ctx.fillText(primarySpeakerLabel, textX, cursorY, textMaxW);
            }
            cursorY += headerH;
          }

          ctx.font = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
          for (const row of rows) {
            drawWordRow(ctx, row, textX, cursorY, fontPx, bodyDefaultColor, time, {
              alignCenter: cinemaCentered,
              alignRight: cinemaRight,
              boxWidth: textMaxW,
              outlineText,
            });
            cursorY += rowH;
          }
          if (secondary) {
            cursorY += 4;
            ctx.font = secondary.font;
            for (const row of secondary.rows) {
              drawWordRow(ctx, row, textX, cursorY, secondary.fontPx, palette.secondary, time, {
                alignCenter: cinemaCentered,
                alignRight: cinemaRight,
                boxWidth: textMaxW,
                outlineText,
                allowKaraoke: secondaryKaraoke,
              });
              cursorY += secondary.rowH;
            }
          }

          if (style === "vn") {
            const bob = nowPlaying ? Math.sin(animTime * 5.2) * 2 : 0;
            applyTextShadow(ctx, fontPx);
            ctx.font = `700 ${Math.round(baseFontPx * 0.8)}px ${fontFamily}`;
            ctx.fillStyle = primaryAccent;
            ctx.textAlign = "right";
            ctx.textBaseline = "bottom";
            ctx.fillText("▾", bx + bw - baseFontPx * 0.7, by + bh - baseFontPx * 0.35 + bob);
          }
        } else if (multiLayout) {
          const { multiFontPx, rowH, topPad, bottomPad, blockGap, items } = multiLayout;
          let cursorY = by + topPad;
          const maxBottom = by + bh - bottomPad;
          for (let ii = 0; ii < items.length; ii++) {
            const item = items[ii];
            if (cursorY + multiFontPx > maxBottom) break;
            const { line, narrator, spkLabel, right, label, headerH, eyebrowPx, fontDecl, rows, secondary } = item;
            if (label) {
              ctx.font = `700 ${eyebrowPx}px ${fontFamily}`;
              applyTextShadow(ctx, eyebrowPx, outlineText);
              if (outlineText && typeof ctx.strokeText === "function") {
                ctx.lineWidth = Math.max(1.6, eyebrowPx * 0.11);
                ctx.strokeStyle = "rgba(0, 0, 0, 0.88)";
                ctx.lineJoin = "round";
                ctx.textAlign = right ? "right" : "left";
                ctx.strokeText(label, right ? textX + textMaxW : textX, cursorY, textMaxW);
              }
              ctx.fillStyle = speakerAccentColor(spkLabel || line.speaker);
              ctx.textAlign = right ? "right" : "left";
              ctx.fillText(label, right ? textX + textMaxW : textX, cursorY, textMaxW);
              ctx.textAlign = "left";
              cursorY += headerH;
            }
            ctx.font = fontDecl;
            const color = narrator ? palette.narrator : palette.unspoken;
            for (let r = 0; r < rows.length; r++) {
              if (cursorY + multiFontPx > maxBottom) break;
              const row = rows[r];
              drawWordRow(ctx, row, textX, cursorY, multiFontPx, color, time, {
                alignRight: right,
                boxWidth: textMaxW,
                outlineText,
              });
              cursorY += rowH;
            }
            if (secondary) {
              cursorY += 3;
              ctx.font = secondary.font;
              for (const row of secondary.rows) {
                if (cursorY + secondary.fontPx > maxBottom) break;
                drawWordRow(ctx, row, textX, cursorY, secondary.fontPx, palette.secondary, time, {
                  alignRight: right,
                  boxWidth: textMaxW,
                  outlineText,
                  allowKaraoke: secondaryKaraoke,
                });
                cursorY += secondary.rowH;
              }
            }
            if (ii < items.length - 1) cursorY += blockGap;
          }
        }
        ctx.restore();
      }

      if (style !== "vn") {
        for (const entry of effectiveCast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
      }
      return true;
    }

    draw.bandFor = (scene) => {
      if (scene?.cast?.length) return null;
      if (style === "classic") {
        const bandH = Math.ceil(height * 0.36);
        const top = Math.max(0, height - bandH);
        return { y: top, h: height - top };
      }
      if (style === "cinema" || style === "ensemble" || style === "bubble" || style === "lower_third" || style === "kinetic" || style === "caption") return null;
      const bh = style === "vn"
        ? height * SUBTITLE_RENDER_SPEC.styles.vn.heightMaxFrac
        : height * SUBTITLE_RENDER_SPEC.styles.rpg.heightMaxFrac;
      const margin = style === "vn" ? height * 0.03 : height * 0.04;
      const tabExtra = style === "vn" ? Math.ceil(width * 0.055 * scale) + 12 : 8;
      const top = Math.max(0, Math.floor(height - bh - margin - tabExtra));
      return { y: top, h: height - top };
    };
    draw.setConfig = setConfig;
    draw.setTracks = setTracks;
    draw.resetRigs = resetRigs;
    draw.configRev = () => configRev;
    draw.isLive = Boolean(live);
    return draw;
  }

  // ---- Reusable Live Video Overlay Controller ----

  // ---- Long-sentence timed auto-splitting (cue paging) ----

  const WIDE_CHAR_RE = /[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\ufe30-\ufe6f\uff00-\uffef]/;
  const SENTENCE_BREAK_RE = /[。！？.!?]/;
  const CLAUSE_BREAK_RE = /[，；,;—–:]/;

  function visualTextUnits(text) {
    let units = 0;
    for (const ch of String(text || "")) {
      units += WIDE_CHAR_RE.test(ch) ? 2 : 1;
    }
    return units;
  }

  function splitBudget({ portrait = false, style = DEFAULT_DIALOGUE_STYLE } = {}) {
    const norm = normalizeDialogueStyle(style);
    if (norm === "caption" || norm === "lower_third") return portrait ? 42 : 68;
    if (norm === "bubble" || norm === "ensemble") return portrait ? 44 : 74;
    return portrait ? 48 : 84;
  }

  function bestSplitIndex(text, targetIdx, minIdx, maxIdx) {
    const n = text.length;
    const lo = Math.max(1, Math.min(minIdx, n - 1));
    const hi = Math.max(lo, Math.min(maxIdx, n - 1));
    let bestSent = -1;
    let bestSentDist = n + 1;
    for (let i = lo; i <= hi; i++) {
      if (SENTENCE_BREAK_RE.test(text[i - 1])) {
        const d = Math.abs(i - targetIdx);
        if (d < bestSentDist) { bestSent = i; bestSentDist = d; }
      }
    }
    if (bestSent !== -1) return bestSent;

    let bestClause = -1;
    let bestClauseDist = n + 1;
    for (let i = lo; i <= hi; i++) {
      if (CLAUSE_BREAK_RE.test(text[i - 1])) {
        const d = Math.abs(i - targetIdx);
        if (d < bestClauseDist) { bestClause = i; bestClauseDist = d; }
      }
    }
    if (bestClause !== -1) return bestClause;

    let bestSpace = -1;
    let bestSpaceDist = n + 1;
    for (let i = lo; i <= hi; i++) {
      if (/\s/.test(text[i - 1]) || (i < n && /\s/.test(text[i]))) {
        const d = Math.abs(i - targetIdx);
        if (d < bestSpaceDist) { bestSpace = i; bestSpaceDist = d; }
      }
    }
    if (bestSpace !== -1) return bestSpace;

    return Math.max(lo, Math.min(hi, targetIdx));
  }

  function splitTextBalanced(text, pageCount) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean || pageCount <= 1) return clean ? [clean] : [];
    const pages = [];
    let remaining = clean;
    for (let left = pageCount; left > 1; left--) {
      if (!remaining) break;
      const remUnits = visualTextUnits(remaining);
      const targetUnits = remUnits / left;
      let acc = 0;
      let targetIdx = Math.max(1, Math.floor(remaining.length / left));
      for (let i = 0; i < remaining.length; i++) {
        acc += WIDE_CHAR_RE.test(remaining[i]) ? 2 : 1;
        if (acc >= targetUnits) { targetIdx = i + 1; break; }
      }
      const margin = Math.max(4, Math.floor((remaining.length * 0.28) / left) + 4);
      const splitAt = bestSplitIndex(
        remaining,
        targetIdx,
        Math.max(1, targetIdx - margin),
        Math.min(remaining.length - 1, targetIdx + margin),
      );
      const head = remaining.slice(0, splitAt).trim();
      const tail = remaining.slice(splitAt).trim();
      if (!head || !tail) {
        pages.push(remaining);
        remaining = "";
        break;
      }
      pages.push(head);
      remaining = tail;
    }
    if (remaining) pages.push(remaining);
    return pages;
  }

  function sliceWordsForPages(pages, words, start, end) {
    const dur = Math.max(0, end - start);
    const units = pages.map((p) => Math.max(1, visualTextUnits(p)));
    const totalUnits = units.reduce((a, b) => a + b, 0) || 1;
    const isDict = words && !Array.isArray(words) && Array.isArray(words.items);
    const wordItems = isDict ? words.items : (Array.isArray(words) && words.length ? words : null);
    const alnumCount = (s) => (String(s || "").match(/[\p{L}\p{N}]/gu) || []).length;

    if (wordItems && wordItems.length) {
      const pageCounts = pages.map(alnumCount);
      if (pageCounts.reduce((a, b) => a + b, 0) > 0) {
        const spans = [];
        const slicedWords = [];
        let cursor = 0;
        const totalItems = wordItems.length;
        for (let idx = 0; idx < pageCounts.length; idx++) {
          const targetChars = pageCounts[idx];
          let chunkItems = [];
          if (idx === pageCounts.length - 1) {
            chunkItems = wordItems.slice(cursor);
            cursor = totalItems;
          } else {
            let acc = 0;
            while (cursor < totalItems && (acc < targetChars || !chunkItems.length)) {
              const item = wordItems[cursor++];
              chunkItems.push(item);
              acc += alnumCount(item?.text);
              if (acc >= targetChars) break;
            }
          }
          if (chunkItems.length) {
            const cStart = Number(chunkItems[0]?.start ?? start);
            const cEnd = Number(chunkItems[chunkItems.length - 1]?.end ?? end);
            spans.push([Math.max(start, cStart), Math.min(end, Math.max(cStart, cEnd))]);
            slicedWords.push(isDict ? { lead: idx === 0 ? (words.lead || "") : "", items: chunkItems } : chunkItems);
          } else {
            const prevEnd = spans.length ? spans[spans.length - 1][1] : start;
            spans.push([prevEnd, Math.min(end, prevEnd + (dur * units[idx]) / totalUnits)]);
            slicedWords.push(null);
          }
        }
        if (spans.length) {
          spans[0][0] = start;
          for (let i = 1; i < spans.length; i++) {
            const mid = Math.max(spans[i - 1][1], spans[i][0]);
            spans[i - 1][1] = mid;
            spans[i][0] = mid;
            if (spans[i][1] < mid) spans[i][1] = mid;
          }
          spans[spans.length - 1][1] = end;
        }
        return { spans, slicedWords };
      }
    }

    const spans = [];
    let t = start;
    let cum = 0;
    for (let idx = 0; idx < units.length; idx++) {
      cum += units[idx];
      const nxt = idx === units.length - 1 ? end : start + (dur * cum) / totalUnits;
      spans.push([t, Math.max(t, nxt)]);
      t = nxt;
    }
    return { spans, slicedWords: pages.map(() => null) };
  }

  function autoSplitLongLines(lines, {
    enabled = true,
    portrait = false,
    style = DEFAULT_DIALOGUE_STYLE,
    maxUnits = null,
  } = {}) {
    if (!enabled || !Array.isArray(lines) || !lines.length) return Array.isArray(lines) ? lines : [];
    const budget = Number.isFinite(Number(maxUnits)) && Number(maxUnits) > 0
      ? Number(maxUnits)
      : splitBudget({ portrait, style });
    const out = [];
    for (const line of lines) {
      const text = String(line?.text || "").trim();
      const start = Number(line?.start) || 0;
      const end = Number(line?.end) || 0;
      const sec = line?.secondary && typeof line.secondary === "object" ? line.secondary : null;
      const secText = sec ? String(sec.text || "").trim() : "";

      const pUnits = visualTextUnits(text);
      const sUnits = secText ? visualTextUnits(secText) * 0.85 : 0;
      const peak = Math.max(pUnits, sUnits);
      if (peak <= budget || end <= start) {
        out.push(line);
        continue;
      }

      const pageCount = Math.max(2, Math.ceil(peak / budget));
      const pPages = text ? splitTextBalanced(text, pageCount) : Array(pageCount).fill("");
      if (pPages.length <= 1 && !secText) {
        out.push(line);
        continue;
      }
      const actualPages = pPages.length;
      const { spans: pSpans, slicedWords: pWords } = sliceWordsForPages(pPages, line.words, start, end);

      let sPages = [];
      let sSpans = [];
      let sWords = [];
      if (sec && secText) {
        const sStart = Number(sec.start ?? start);
        const sEnd = Number(sec.end ?? end);
        sPages = splitTextBalanced(secText, actualPages);
        while (sPages.length < actualPages) sPages.push("");
        const res = sliceWordsForPages(sPages, sec.words, sStart, sEnd);
        sSpans = res.spans;
        sWords = res.slicedWords;
      }

      for (let idx = 0; idx < actualPages; idx++) {
        const [pStart, pEnd] = pSpans[idx];
        const entry = {
          ...line,
          text: pPages[idx],
          start: pStart,
          end: pEnd,
          words: pWords[idx],
        };
        if (sec && secText) {
          const st = sPages[idx] || "";
          if (st) {
            const [ss, se] = sSpans[idx];
            entry.secondary = { ...sec, text: st, start: ss, end: se, words: sWords[idx] };
          } else {
            delete entry.secondary;
          }
        }
        out.push(entry);
      }
    }
    return out;
  }

  /**
   * Build unified subtitle lines for a Dubbing player cue list at the selected mode
   * ("translation" | "source" | "both"), respecting bilingual order, auto-split, and timestamps.
   */
  function buildDubLines(cues, mode = "translation", options = {}) {
    if (!Array.isArray(cues) || !cues.length || mode === "off") return [];
    const order = normalizeBilingualOrder(options?.bilingual_order ?? options?.bilingualOrder, "translation_first");
    const autoSplit = Boolean(options?.auto_split ?? options?.autoSplit ?? false);
    const out = [];
    for (const cue of cues) {
      const spk = String(cue.speaker || "").trim();
      const tStart = Number(cue.shown_start ?? cue.start) || 0;
      const tEnd = Number(cue.shown_end ?? cue.end) || 0;
      const sStart = Number(cue.start) || 0;
      const sEnd = Number(cue.end) || 0;
      const transText = String(cue.translation || "").trim();
      const srcText = String(cue.source || "").trim();
      if (mode === "source" || mode === "original") {
        if (!srcText || sEnd <= sStart) continue;
        out.push({
          speaker: spk,
          text: srcText,
          start: sStart,
          end: sEnd,
          words: cue.source_words || null,
        });
      } else if (mode === "translation" || mode === "translated") {
        if (!transText || tEnd <= tStart) continue;
        out.push({
          speaker: spk,
          text: transText,
          start: tStart,
          end: tEnd,
          words: cue.translation_words || null,
        });
      } else {
        // "both" / "bilingual": primary & secondary according to bilingual_order.
        const start = Math.min(transText ? tStart : sStart, srcText ? sStart : tStart);
        const end = Math.max(transText ? tEnd : sEnd, srcText ? sEnd : tEnd);
        if ((!transText && !srcText) || end <= start) continue;
        const origFirst = order === "original_first" && Boolean(srcText);
        if (origFirst) {
          out.push({
            speaker: spk,
            text: srcText,
            start,
            end,
            words: cue.source_words || null,
            secondary: transText ? {
              text: transText,
              start: tStart,
              end: tEnd,
              words: cue.translation_words || null,
            } : null,
          });
        } else {
          out.push({
            speaker: spk,
            text: transText || srcText,
            start,
            end,
            words: transText ? (cue.translation_words || null) : (cue.source_words || null),
            secondary: (transText && srcText) ? {
              text: srcText,
              start: sStart,
              end: sEnd,
              words: cue.source_words || null,
            } : null,
          });
        }
      }
    }
    return autoSplitLongLines(out, {
      enabled: autoSplit,
      portrait: Boolean(options?.portrait),
      style: options?.style ?? options?.subtitle_style ?? DEFAULT_DIALOGUE_STYLE,
    });
  }

  /**
   * Build unified subtitle lines for Storyboard or Soundstage cues at the selected display mode
   * ("original" | "bilingual" | "translated"), respecting bilingual_order & auto_split.
   */
  function buildTranslatedLines(cues, {
    display = "bilingual",
    order = "original_first",
    autoSplit = false,
    portrait = false,
    style = DEFAULT_DIALOGUE_STYLE,
  } = {}) {
    if (!Array.isArray(cues) || !cues.length) return [];
    const normDisplay = normalizeTranslationDisplay(display, "bilingual");
    const normOrder = normalizeBilingualOrder(order, "original_first");
    const hasTranslations = cues.some((c) => Boolean(String(c?.translation || "").trim()));
    const out = [];
    for (const cue of cues) {
      const start = Number(cue.start) || 0;
      const end = Number(cue.end) || 0;
      if (end <= start) continue;
      const spk = String(cue.speaker || "").trim();
      const orig = String(cue.text || "").trim();
      const trans = String(cue.translation || "").trim();
      const extra = {};
      if (cue.cues) extra.cues = cue.cues;
      if (cue.take !== undefined) extra.take = cue.take;

      if (normDisplay === "translated" && hasTranslations && trans) {
        out.push({ ...extra, speaker: spk, text: trans, start, end, words: null });
      } else if (normDisplay === "bilingual" && trans && orig) {
        if (normOrder === "translation_first") {
          out.push({
            ...extra,
            speaker: spk,
            text: trans,
            start,
            end,
            words: null,
            secondary: { text: orig, start, end, words: cue.words || null },
          });
        } else {
          out.push({
            ...extra,
            speaker: spk,
            text: orig,
            start,
            end,
            words: cue.words || null,
            secondary: { text: trans, start, end, words: null },
          });
        }
      } else {
        if (!orig) continue;
        out.push({
          ...extra,
          speaker: spk,
          text: orig,
          start,
          end,
          words: cue.words || null,
          secondary: null,
        });
      }
    }
    return autoSplitLongLines(out, { enabled: autoSplit, portrait, style });
  }

  function buildStoryboardLines(cues, layout = "bilingual", options = {}) {
    return buildTranslatedLines(cues, {
      display: layout,
      order: options?.bilingual_order ?? options?.bilingualOrder ?? "original_first",
      autoSplit: Boolean(options?.auto_split ?? options?.autoSplit ?? false),
      portrait: Boolean(options?.portrait),
      style: options?.style ?? options?.subtitle_style ?? DEFAULT_DIALOGUE_STYLE,
    });
  }

  /**
   * Attach a live DPR-scaled rich subtitle canvas over any video or poster container.
   * Handles ResizeObserver, playback rAF, paused avatar idle animation, and lazy avatar loading.
   */
  function createRichSubtitleOverlay({
    container,
    avatarApiBase = "/avatar/api",
    linger = 0,
  } = {}) {
    let hostEl = container || null;
    let canvas = null;
    let ctx = null;
    let renderer = null;
    let resizeObserver = null;
    let rafId = 0;
    let lastPerf = 0;
    let idleClock = 0;
    let lastDrawSig = "";
    let lastDrawTime = -Infinity;
    let nextWordChange = Infinity;
    let currentState = null;

    const puppets = new Map();
    const loadingPuppets = new Set();

    let avatarMap = new Map();
    let previousOptions, previousSpeakers;
    function ensureAvatarLoaded(avatarId) {
      const id = String(avatarId || "").trim();
      if (!id || puppets.has(id) || loadingPuppets.has(id)) return;
      const Av = globalScope.H3PodcastAvatar;
      if (!Av?.loadPuppet) return;
      loadingPuppets.add(id);
      Av.loadPuppet(id, avatarApiBase, true)
        .then((puppet) => {
          if (puppet) {
            puppets.set(id, puppet);
            lastDrawSig = "";
            if (currentState) renderNow(currentState);
          }
        })
        .catch(() => {})
        .finally(() => { loadingPuppets.delete(id); });
    }

    function ensureCanvas(targetContainer) {
      if (targetContainer) hostEl = targetContainer;
      if (!hostEl) return false;
      if (!canvas) {
        canvas = document.createElement("canvas");
        canvas.className = "h3-rich-sub-canvas";
        canvas.setAttribute("aria-hidden", "true");
        Object.assign(canvas.style, {
          position: "absolute",
          inset: "0",
          width: "100%",
          height: "100%",
          pointerEvents: "none",
          zIndex: "6",
        });
        ctx = canvas.getContext("2d");
      }
      if (canvas.parentElement !== hostEl) {
        const cs = globalScope.getComputedStyle?.(hostEl);
        if (cs && cs.position === "static") hostEl.style.position = "relative";
        hostEl.appendChild(canvas);
        resizeObserver?.disconnect();
        if (typeof ResizeObserver === "function") {
          resizeObserver = new ResizeObserver(() => {
            lastDrawSig = "";
            if (currentState) renderNow(currentState);
          });
          resizeObserver.observe(hostEl);
        }
      }
      const cw = hostEl.clientWidth || 640;
      const ch = hostEl.clientHeight || 360;
      const dpr = Math.min(globalScope.devicePixelRatio || 1, 1.5);
      const { w, h } = fitMinCanvasSize(cw * dpr, ch * dpr, 120);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        lastDrawSig = "";
      }
      if (!renderer) {
        renderer = createUnifiedSubtitleRenderer({
          width: w,
          height: h,
          fps: 30,
          live: true,
          getPuppet: (id) => puppets.get(id) || null,
        });
      }
      return true;
    }

    function stopIdle() {
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
    }

    function idleLoop(now) {
      rafId = 0;
      if (!canvas?.isConnected || canvas.hidden || currentState?.playing) return;
      if (!(typeof document !== "undefined" && document.hidden) && now - lastPerf >= 66) {
        const dt = Math.min(0.1, (now - lastPerf) / 1000);
        lastPerf = now;
        idleClock += dt;
        if (currentState && ctx && renderer) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          renderer(ctx, currentState.time, currentState.scene, { dt, playing: false, animTime: idleClock });
        }
      }
      rafId = requestAnimationFrame(idleLoop);
    }

    function renderNow(st) {
      if (!st || !ctx || !canvas || !renderer) return;
      const now = performance.now();
      const dt = lastPerf ? Math.max(0.001, Math.min(0.1, (now - lastPerf) / 1000)) : 0.033;
      lastPerf = now;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      renderer(ctx, st.time, st.scene, {
        dt,
        playing: st.playing,
        animTime: st.playing ? st.time : idleClock,
      });
    }

    function sync({
      container: nextContainer,
      visible = true,
      time = 0,
      playing = false,
      lines = [],
      speakers,
      sounds = [],
      options = {},
    } = {}) {
      if (!visible || (!lines?.length && !(options?.style === "caption" && sounds?.length))) {
        stopIdle();
        currentState = null;
        lastDrawSig = "";
        if (canvas) {
          canvas.hidden = true;
          ctx?.clearRect(0, 0, canvas.width, canvas.height);
        }
        return false;
      }
      if (!ensureCanvas(nextContainer)) return false;
      canvas.hidden = false;

      const style = normalizeDialogueStyle(options.style ?? options.subtitle_style, DEFAULT_DIALOGUE_STYLE);
      const showAvatar = Boolean(options.show_avatar ?? options.showAvatar);
      const defaultSpeaker = String(options.default_speaker ?? options.defaultSpeaker ?? DEFAULT_SPEAKER_NAME).trim() || DEFAULT_SPEAKER_NAME;

      const configChanged = renderer.setConfig({
        subtitleStyle: style,
        subtitleSize: options.size ?? options.subtitle_size ?? 100,
        avatarSize: options.avatar_size ?? options.avatarSize ?? DEFAULT_AVATAR_SIZE,
        dialogueOpacity: options.opacity ?? options.dialogue_opacity ?? defaultSubtitleOpacity(style),
        karaoke: options.karaoke !== false,
        secondarySize: options.secondary_size ?? options.secondarySize ?? DEFAULT_SECONDARY_SIZE,
        secondaryKaraoke: options.secondary_karaoke !== false && options.secondaryKaraoke !== false,
        showSpeaker: Boolean(options.show_speaker ?? options.showSpeaker),
        defaultSpeaker,
        hideNarratorLabel: Boolean(options.hide_narrator_label),
        showAvatar,
        width: canvas.width,
        height: canvas.height,
      });

      if (options !== previousOptions || speakers !== previousSpeakers) {
        avatarMap = videoAvatarMap(options, speakers);
        previousOptions = options;
        previousSpeakers = speakers;
        lastDrawSig = "";
      }
      const portrait = canvas.height > canvas.width;
      const scene = resolveDialogueFrame(lines, avatarMap, time, style, {
        portrait,
        sounds,
        showAvatar,
        linger,
        avatarHold: options.avatar_hold,
        defaultSpeaker,
      });
      for (const entry of scene.cast) ensureAvatarLoaded(entry.avatarId);

      const readyCast = scene.cast.filter((entry) => puppets.has(entry.avatarId));
      const linesToShow = scene.activeLines.length ? scene.activeLines : (scene.primaryLine ? [scene.primaryLine] : []);
      const hasAnimatedCast = readyCast.length > 0;
      const hasAnimatedArrow = style === "vn" && playing && linesToShow.length === 1;
      const sceneSig = `${style}|${renderer.configRev()}|${linesToShow.map((x) => `${x.index}:${x.line.text}:${x.line.secondary?.text || ""}`).join(",")}|${readyCast.map((c) => `${c.key}:${c.speaking ? 1 : 0}`).join(",")}`;
      const wordDirty = time >= nextWordChange || time < lastDrawTime;
      const now = performance.now();
      const elapsedMs = lastPerf ? (now - lastPerf) : 33;
      const animTick = (hasAnimatedCast || hasAnimatedArrow) && (!playing || elapsedMs >= 15);

      currentState = { time, playing, scene };
      if (configChanged || sceneSig !== lastDrawSig || wordDirty || animTick) {
        lastDrawSig = sceneSig;
        lastDrawTime = time;
        nextWordChange = nextSubtitleWordChange(linesToShow.map((x) => x.line), time, {
          style,
          sounds,
          karaoke: options.karaoke !== false,
          secondaryKaraoke: options.secondary_karaoke !== false && options.secondaryKaraoke !== false,
        });
        renderNow(currentState);
      }

      if (playing || !hasAnimatedCast) stopIdle();
      else if (!rafId) rafId = requestAnimationFrame(idleLoop);
      return true;
    }

    function destroy() {
      stopIdle();
      resizeObserver?.disconnect();
      resizeObserver = null;
      canvas?.remove();
      canvas = null;
      ctx = null;
      renderer?.resetRigs();
      renderer = null;
      currentState = null;
      lastDrawSig = "";
    }

    return { sync, destroy, getCanvas: () => canvas };
  }

  const api = Object.freeze({
    DIALOGUE_STYLES,
    DIALOGUE_STYLE_OPTIONS,
    defaultSubtitleOpacity,
    videoSubtitleOptions,
    AVATAR_FREE_STYLES,
    DEFAULT_DIALOGUE_STYLE,
    DEFAULT_SPEAKER_NAME,
    DEFAULT_AVATAR_HOLD,
    DEFAULT_AVATAR_SIZE,
    DEFAULT_DIALOGUE_OPACITY,
    DEFAULT_CLASSIC_OPACITY,
    DEFAULT_SECONDARY_SIZE,
    TRANSLATION_DISPLAY_MODES,
    BILINGUAL_ORDERS,
    normalizeTranslationDisplay,
    normalizeBilingualOrder,
    SUBTITLE_RENDER_SPEC,
    normalizeDialogueStyle,
    styleUsesAvatars,
    isNarratorSpeaker,
    speakerAccentColor,
    dialogueFontFamily,
    dialogueHighlightColors,
    activeSpeech,
    recentSpeech,
    activeSoundCaptions,
    normalizeWordsObject,
    lineWordTokens,
    splitWrappablePieces,
    nextSubtitleWordChange,
    visualTextUnits,
    splitTextBalanced,
    autoSplitLongLines,
    detectCueReaction,
    applyLineReaction,
    buildSpeakerAvatarMap,
    videoAvatarMap,
    dialogueRoster,
    computeStageCast,
    resolveDialogueFrame,
    sampleSpeakerLip,
    fitMinCanvasSize,
    createUnifiedSubtitleRenderer,
    buildTranslatedLines,
    buildDubLines,
    buildStoryboardLines,
    createRichSubtitleOverlay,
  });

  globalScope.H3RichSubtitles = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
