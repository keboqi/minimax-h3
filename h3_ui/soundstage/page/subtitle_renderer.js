// Single-Authority Render Spec & Unified Canvas Renderer for all 9 Soundstage subtitle styles
// (classic, vn, rpg, cinema, ensemble, bubble, kinetic, lower_third, caption).
// Consumed identically by live preview (dialogue_stage.js),
// browser WebCodecs export (browser_export.js), and headless server export (export_stage.html).

import {
  DEFAULT_AVATAR_SIZE,
  DEFAULT_DIALOGUE_OPACITY,
  applyLineReaction,
  dialogueFontFamily,
  dialogueHighlightColors,
  isNarratorSpeaker,
  normalizeDialogueStyle,
  sampleSpeakerLip,
  speakerAccentColor,
} from "./dialogue_stage.js";

export const SUBTITLE_RENDER_SPEC = Object.freeze({
  version: 1,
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
    }),
    vn: Object.freeze({
      leftFrac: 0.04,
      widthFrac: 0.92,
      bottomMarginFrac: 0.03,
      heightBaseFrac: 0.22,
      heightMinFrac: 0.15,
      heightMaxFrac: 0.32,
      showContinueArrow: true,
    }),
    rpg: Object.freeze({
      leftFrac: 0.03,
      widthFrac: 0.94,
      bottomMarginFrac: 0.04,
      heightBaseFrac: 0.25,
      heightMinFrac: 0.18,
      heightMaxFrac: 0.36,
      speakerColor: "#fbbf24",
    }),
    cinema: Object.freeze({
      topBarBaseFrac: 0.11,
      topBarMinFrac: 0.08,
      topBarMaxFrac: 0.16,
      heightBaseFrac: 0.25,
      heightMinFrac: 0.18,
      heightMaxFrac: 0.36,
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
      bottomMarginFrac: 0.08,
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

export function activeSoundCaptions(sounds, time) {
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

const CLOSING_PUNCT_TOKEN_RE = /^\s*([.,!?;:…，。！？；：、)\]»”’]+)$/;
const SPACE_BEFORE_PUNCT_RE = /\s+([.,!?;:…，。！？；：、)\]»”’])/g;

// Word-boundary wrapping that preserves per-word timing for karaoke highlighting and
// still breaks CJK or oversized tokens cleanly without splitting English words mid-word.
export function lineWordTokens(line) {
  if (line?.words && Array.isArray(line.words.items) && line.words.items.length) {
    const out = [];
    if (line.words.lead) out.push({text: String(line.words.lead).replace(SPACE_BEFORE_PUNCT_RE, "$1"), start: null, end: null});
    for (const item of line.words.items) {
      const text = String(item.text ?? "").replace(SPACE_BEFORE_PUNCT_RE, "$1");
      if (out.length && CLOSING_PUNCT_TOKEN_RE.test(text)) {
        out[out.length - 1] = {...out[out.length - 1], text: out[out.length - 1].text.replace(/\s+$/, "")};
        out.push({text: text.replace(/^\s+/, ""), start: Number(item.start), end: Number(item.end)});
      } else {
        out.push({text, start: Number(item.start), end: Number(item.end)});
      }
    }
    return out;
  }
  return [{text: String(line?.text || "").replace(SPACE_BEFORE_PUNCT_RE, "$1"), start: null, end: null}];
}

export function splitWrappablePieces(token) {
  const text = token?.text || "";
  if (!text) return [];
  // Split into whitespace runs, non-CJK word chunks, and individual CJK characters.
  const parts = text.match(/\s+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]|[^\s\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g) || [text];
  return parts.map((part) => ({text: part, start: token.start, end: token.end, isSpace: /^\s+$/.test(part)}));
}

export function nextSubtitleWordChange(lines, time, {style = "", sounds = null} = {}) {
  let next = Infinity;
  for (const wl of lines || []) {
    const items = wl?.words?.items;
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

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

/** Scale canvas dimensions uniformly so the shorter side is at least minShortSide pixels. */
export function fitMinCanvasSize(width, height, minShortSide) {
  const safeW = Math.max(1, Number(width) || 1);
  const safeH = Math.max(1, Number(height) || 1);
  const minDim = Math.min(safeW, safeH);
  const upscale = minDim < minShortSide ? (minShortSide / minDim) : 1;
  return {
    w: Math.max(1, Math.round(safeW * upscale)),
    h: Math.max(1, Math.round(safeH * upscale)),
  };
}

export function createUnifiedSubtitleRenderer({
  video = {},
  tracks: initialTracks = null,
  puppets = null,
  getPuppet = null,
  width: initialWidth = 1280,
  height: initialHeight = 720,
  fps = 30,
  live = false,
} = {}) {
  let style = normalizeDialogueStyle(video?.subtitle_style);
  let width = Math.max(1, Math.round(initialWidth || 1280));
  let height = Math.max(1, Math.round(initialHeight || 720));
  let portrait = height > width;
  let scale = (video?.subtitle_size || 100) / 100;
  let avatarScale = (video?.avatar_size ?? DEFAULT_AVATAR_SIZE) / 100;
  let boxScale = Math.max(0.75, Math.min(1.35, 0.5 + 0.5 * avatarScale));
  let boxAlpha = Math.max(0, Math.min(1, (video?.dialogue_opacity ?? DEFAULT_DIALOGUE_OPACITY) / 100));
  let fontFamily = dialogueFontFamily(style);
  let palette = dialogueHighlightColors(style);
  let tracks = initialTracks;
  let configRev = 1;

  const rigs = new Map();
  const Avatar = () => globalThis.H3PodcastAvatar;
  const fixedDt = 1 / Math.max(1, fps || 30);
  const resolvePuppet = (id) => (typeof getPuppet === "function" ? getPuppet(id) : puppets?.get(id));

  function setConfig({
    subtitleStyle,
    subtitleSize,
    avatarSize,
    dialogueOpacity,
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
        boxScale = Math.max(0.75, Math.min(1.35, 0.5 + 0.5 * avatarScale));
        changed = true;
      }
    }
    if (dialogueOpacity !== undefined) {
      const raw = Number(dialogueOpacity);
      const nextAlpha = Math.max(0, Math.min(1, (Number.isFinite(raw) ? raw : DEFAULT_DIALOGUE_OPACITY) / 100));
      if (nextAlpha !== boxAlpha) { boxAlpha = nextAlpha; changed = true; }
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

  function setTracks(nextTracks) {
    tracks = nextTracks;
  }

  function resetRigs() {
    rigs.clear();
  }

  function getRig(entry, sw, sh) {
    const Av = Avatar();
    if (!Av?.HostRigState || !Av?.PuppetCanvasRenderer) return null;
    const puppet = resolvePuppet(entry.avatarId);
    if (!puppet) return null;
    const {w: targetW, h: targetH} = fitMinCanvasSize(sw, sh, 120);
    const autoFlip = entry.slot === "right" ? !entry.flipX : Boolean(entry.flipX);
    let rec = rigs.get(entry.key);
    if (!rec) {
      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const seat = entry.slot === "right" ? 1 : -1;
      const rig = new Av.HostRigState(seat, (entry.key.charCodeAt(0) || 1) * 0.73 + rigs.size * 1.41);
      const renderer = new Av.PuppetCanvasRenderer(canvas);
      renderer.setPuppet(puppet, {flipX: autoFlip});
      rec = {rig, renderer, canvas, lastLineIdx: -1};
      rigs.set(entry.key, rec);
    }
    if (rec.canvas.width !== targetW || rec.canvas.height !== targetH) {
      rec.canvas.width = targetW;
      rec.canvas.height = targetH;
    }
    rec.renderer.flipX = autoFlip;
    rec.rig.seat = entry.slot === "right" ? 1 : -1;
    if (rec.renderer.puppet !== puppet) {
      rec.renderer.setPuppet(puppet, {flipX: autoFlip});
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
      const pw = ctx.measureText(piece.text).width;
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
            cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false, isSpeaker: piece.isSpeaker, width: chunkW});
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
          cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false, isSpeaker: piece.isSpeaker, width: chunkW});
          curW = chunkW;
        }
      } else {
        cur.push({...piece, width: pw});
        curW += pw;
      }
    }
    if (cur.length && rows.length < maxRows) pushRow();
    return rows;
  }

  function wrapTimedLines(ctx, line, maxW, fontKey, maxRows = 6, prefixPieces = null) {
    const cacheKey = `${maxW}|${fontKey}|${maxRows}|${prefixPieces ? 1 : 0}`;
    const cached = wrappedCache.get(line);
    if (cached && cached.cacheKey === cacheKey) return cached.rows;
    const bodyPieces = lineWordTokens(line).flatMap(splitWrappablePieces);
    const pieces = prefixPieces ? [...prefixPieces, ...bodyPieces] : bodyPieces;
    const rows = wrapPieces(ctx, pieces, maxW, maxRows);
    wrappedCache.set(line, {cacheKey, rows});
    return rows;
  }

  function applyTextShadow(ctx, fontPx, strong = false) {
    ctx.shadowColor = strong || boxAlpha < 0.25 ? "rgba(0, 0, 0, 0.96)" : "rgba(0, 0, 0, 0.88)";
    ctx.shadowBlur = Math.max(3, Math.round(fontPx * (strong || boxAlpha < 0.25 ? 0.24 : 0.16)));
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = Math.max(1, Math.round(fontPx * 0.05));
  }

  function clearTextShadow(ctx) {
    ctx.shadowColor = "transparent";
    ctx.shadowBlur = 0;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;
  }

  function drawCharSlot(ctx, entry, time, activeLines, stepDt, nowPlaying, rect = null) {
    let sw, sh, sx, sy;
    if (rect) {
      ({ sw, sh, sx, sy } = rect);
    } else if (style === "vn") {
      const centerMul = entry.slot === "center" ? 0.84 : 1;
      sw = width * (portrait ? 0.48 : 0.34) * avatarScale * centerMul;
      sh = height * (portrait ? 0.46 : 0.76) * avatarScale * centerMul;
      const vnBottom = Math.max(0.14, Math.min(0.32, (portrait ? 0.22 : 0.20) * boxScale));
      const centerLift = entry.slot === "center" ? height * 0.032 : 0;
      sy = height * (1 - vnBottom) - sh - centerLift;
      sx = entry.slot === "left" ? width * 0.03 : entry.slot === "right" ? width - sw - width * 0.03 : (width - sw) * 0.5;
    } else if (style === "rpg") {
      sw = width * (portrait ? 0.30 : 0.22) * avatarScale;
      sh = height * (portrait ? 0.34 : 0.54) * avatarScale;
      sy = height - sh - height * 0.05;
      sx = entry.slot === "left" ? width * 0.035 : width - sw - width * 0.035;
    } else {
      sw = width * (portrait ? 0.32 : 0.24) * avatarScale;
      sh = height * (portrait ? 0.34 : 0.52) * avatarScale;
      sy = height - sh;
      sx = entry.slot === "right" ? width - sw - width * 0.015 : width * 0.015;
    }
    if (!renderAvatarRig(ctx, entry, sx, sy, sw, sh, time, activeLines, stepDt, nowPlaying)) return;

    if (style === "rpg") {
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

  function drawWordRow(ctx, row, startX, y, fontPx, defaultColor, time, {
    alignCenter = false,
    alignRight = false,
    boxWidth = 0,
    speakerFont = null,
    bodyFont = null,
    outlineText = false,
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
    for (const piece of row) {
      const pw = piece.width ?? ctx.measureText(piece.text).width;
      const isSpk = Boolean(piece.isSpeaker);
      const spoken = !isSpk && Number.isFinite(piece.start) && piece.start <= time;
      const current = spoken && Number.isFinite(piece.end) && time < piece.end + 0.08;
      if (current && !piece.isSpace) {
        clearTextShadow(ctx);
        ctx.fillStyle = palette.activeBg;
        drawRoundedRect(ctx, x - 2, y - fontPx * 0.06, pw + 4, fontPx * 1.18, 4);
        ctx.fill();
      }
      if (speakerFont && bodyFont) {
        ctx.font = isSpk ? speakerFont : bodyFont;
      }
      applyTextShadow(ctx, fontPx, outlineText);
      if (outlineText && typeof ctx.strokeText === "function") {
        ctx.lineWidth = Math.max(1.8, fontPx * 0.1);
        ctx.strokeStyle = "rgba(0, 0, 0, 0.86)";
        ctx.lineJoin = "round";
        ctx.strokeText(piece.text, x, y);
      }
      ctx.fillStyle = isSpk
        ? (piece.speakerColor || SUBTITLE_RENDER_SPEC.styles.classic.speakerColor)
        : spoken ? palette.spoken : defaultColor;
      ctx.fillText(piece.text, x, y);
      x += pw;
    }
  }

  function drawClassic(ctx, time, linesToShow) {
    const spec = SUBTITLE_RENDER_SPEC.styles.classic;
    const baseFontPx = Math.round(Math.min(width * spec.maxFontWidthFrac, Math.max(12, width * spec.fontWidthFrac * scale)));
    const maxW = Math.max(100, width * spec.maxWidthFrac);
    const padX = Math.round(baseFontPx * 0.72);
    const padY = Math.round(baseFontPx * 0.34);
    const innerMaxW = Math.max(80, maxW - padX * 2);
    const multi = linesToShow.length > 1;
    const visibleLines = multi ? linesToShow.slice(0, 3) : [linesToShow[linesToShow.length - 1]];

    let fontPx = baseFontPx;
    const blocks = [];
    if (!multi) {
      const primary = visibleLines[0].line;
      const narrator = isNarratorSpeaker(primary.speaker);
      const fontStylePrefix = narrator ? "italic " : "";
      let rows = [];
      let bodyFont = "";
      let speakerFont = "";
      for (const factor of [1, 0.88, 0.78]) {
        fontPx = Math.max(12, Math.round(baseFontPx * factor));
        bodyFont = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
        speakerFont = `700 ${fontPx}px ${fontFamily}`;
        ctx.font = bodyFont;
        const prefixPieces = (!narrator && primary.speaker)
          ? [{text: `${primary.speaker}: `, start: null, end: null, isSpace: false, isSpeaker: true, speakerColor: spec.speakerColor}]
          : null;
        rows = wrapTimedLines(ctx, primary, innerMaxW, bodyFont, 4, prefixPieces);
        if (rows.length <= 3) break;
      }
      if (!rows.length) return false;
      blocks.push({rows, narrator, bodyFont, speakerFont});
    } else {
      fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length >= 3 ? 0.82 : 0.90)));
      const speakerFont = `700 ${fontPx}px ${fontFamily}`;
      for (const {line} of visibleLines) {
        const narrator = isNarratorSpeaker(line.speaker);
        const bodyFont = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
        ctx.font = bodyFont;
        const prefixPieces = (!narrator && line.speaker)
          ? [{text: `${line.speaker}: `, start: null, end: null, isSpace: false, isSpeaker: true, speakerColor: speakerAccentColor(line.speaker)}]
          : null;
        const rows = wrapTimedLines(ctx, line, innerMaxW, bodyFont, 2, prefixPieces);
        if (rows.length) blocks.push({rows, narrator, bodyFont, speakerFont});
      }
      if (!blocks.length) return false;
    }

    const rowH = fontPx * (multi ? 1.34 : 1.42);
    let totalRows = 0;
    let contentW = 0;
    for (const block of blocks) {
      for (const row of block.rows) {
        totalRows++;
        let rw = 0;
        for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
        if (rw > contentW) contentW = rw;
      }
    }
    const bw = Math.min(maxW, contentW + padX * 2);
    const bh = totalRows * rowH + padY * 2 - (rowH - fontPx) * 0.35;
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
    }
    ctx.restore();
    return true;
  }

  function renderAvatarRig(ctx, entry, sx, sy, sw, sh, time, activeLines, stepDt, nowPlaying, {
    circular = false,
    ringColor = null,
  } = {}) {
    const rec = getRig(entry, sw, sh);
    if (!rec) return false;
    const spkLine = activeLines.find(({line}) => String(line.speaker || "").trim().toLowerCase() === entry.key);
    if (spkLine && rec.lastLineIdx !== spkLine.index) {
      rec.lastLineIdx = spkLine.index;
      applyLineReaction(rec.rig, spkLine.line);
    }
    const selfIn = (nowPlaying && entry.speaking)
      ? sampleSpeakerLip(entry.key, time, activeLines, tracks)
      : {mouthOpen: 0, vowel: 0};
    const partnerIn = (!entry.speaking && nowPlaying && activeLines.length > 0)
      ? {mouthOpen: 0.45, vowel: 0}
      : {mouthOpen: 0, vowel: 0};
    rec.rig.mirrored = rec.renderer.flipX;
    rec.rig.step(stepDt, time, selfIn, partnerIn);
    rec.renderer.render(rec.rig, {speakingGlow: entry.speaking ? rec.rig.speechEnergy : 0});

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
      // Zoom slightly onto head/shoulders inside circular medallion.
      ctx.drawImage(rec.canvas, sx - sw * 0.16, sy - sh * 0.04, sw * 1.32, sh * 1.32);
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

  function drawEnsemble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
    const spec = SUBTITLE_RENDER_SPEC.styles.ensemble;
    const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.019 * scale)));
    const visibleLines = linesToShow.slice(0, 3);
    const count = visibleLines.length;
    const marginX = width * spec.marginXFrac;
    const gap = width * spec.gapFrac;
    const bottomY = height * (1 - spec.bottomMarginFrac);
    const outlineText = boxAlpha <= 0.35;
    const radius = Math.max(7, Math.round(width * 0.0085));

    // Draw compact bust avatars behind/above their respective lanes.
    for (const entry of cast) {
      const centerMul = entry.slot === "center" ? 0.82 : 0.92;
      const sw = width * (portrait ? 0.34 : 0.22) * avatarScale * centerMul;
      const sh = height * (portrait ? 0.36 : 0.48) * avatarScale * centerMul;
      const sy = Math.max(8, bottomY - height * 0.14 - sh);
      const sx = entry.slot === "left"
        ? marginX
        : entry.slot === "right"
          ? width - marginX - sw
          : (width - sw) * 0.5;
      renderAvatarRig(ctx, entry, sx, sy, sw, sh, animTime, activeLines, stepDt, nowPlaying);
    }

    if (!count) return cast.length > 0;

    // Assign each active line a lane box matching its speaker's slot when possible.
    const fontPx = Math.max(12, Math.round(baseFontPx * (count === 3 ? 0.84 : count === 2 ? 0.92 : 1)));
    const headerPx = Math.max(11, Math.round(fontPx * 0.84));
    const padX = Math.round(fontPx * 0.85);
    const padY = Math.round(fontPx * 0.55);
    const rowH = fontPx * 1.36;
    const totalAvailW = width - marginX * 2;
    const laneW = count === 1
      ? Math.min(totalAvailW, width * 0.58)
      : (totalAvailW - gap * (count - 1)) / count;

    // Order lines by cast slot (left -> center -> right) for visual spatial alignment.
    const slotRank = (line) => {
      const key = String(line.speaker || "").trim().toLowerCase();
      const s = cast.find((c) => c.key === key)?.slot;
      return s === "left" ? 0 : s === "center" ? 1 : s === "right" ? 2 : 1;
    };
    const ordered = [...visibleLines].sort((a, b) => slotRank(a.line) - slotRank(b.line));

    const cards = ordered.map(({line}, idx) => {
      const narrator = isNarratorSpeaker(line.speaker);
      const accent = speakerAccentColor(line.speaker);
      const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
      ctx.font = fontDecl;
      const innerW = Math.max(60, laneW - padX * 2);
      const rows = wrapTimedLines(ctx, line, innerW, fontDecl, count === 3 ? 3 : 4);
      const headerH = (!narrator && line.speaker) ? headerPx * 1.45 : 0;
      const cardH = padY * 2 + headerH + Math.max(1, rows.length) * rowH;
      let laneX;
      if (count === 1) {
        const rank = slotRank(line);
        laneX = rank === 0 ? marginX : rank === 2 ? width - marginX - laneW : (width - laneW) * 0.5;
      } else {
        laneX = marginX + idx * (laneW + gap);
      }
      return {line, narrator, accent, fontDecl, rows, headerH, cardH, laneX};
    });

    const unifiedH = Math.min(height * 0.34, Math.max(...cards.map((c) => c.cardH)));
    const cardY = Math.max(8, bottomY - unifiedH);

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    for (const card of cards) {
      const {line, narrator, accent, fontDecl, rows, headerH, laneX} = card;
      if (boxAlpha > 0.001) {
        const bgAlpha = Math.max(0.28, boxAlpha);
        ctx.fillStyle = `rgba(11, 17, 28, ${bgAlpha.toFixed(3)})`;
        ctx.strokeStyle = `rgba(255, 255, 255, ${(bgAlpha * 0.24).toFixed(3)})`;
        ctx.lineWidth = Math.max(1.2, width * 0.0011);
        drawRoundedRect(ctx, laneX, cardY, laneW, unifiedH, radius);
        ctx.fill();
        ctx.stroke();

        // Top speaker-accent bar
        ctx.save();
        drawRoundedRect(ctx, laneX, cardY, laneW, unifiedH, radius);
        ctx.clip();
        ctx.fillStyle = accent;
        ctx.fillRect(laneX, cardY, laneW, Math.max(3, height * 0.005));
        ctx.restore();
      }

      let cursorY = cardY + padY + 2;
      if (!narrator && line.speaker) {
        const spkKey = String(line.speaker).trim().toLowerCase();
        const spkSlot = cast.find((c) => c.key === spkKey)?.slot;
        ctx.font = `700 ${headerPx}px ${fontFamily}`;
        applyTextShadow(ctx, headerPx, outlineText);
        ctx.fillStyle = accent;
        if (spkSlot === "right") {
          ctx.textAlign = "right";
          ctx.fillText(line.speaker, laneX + laneW - padX, cursorY, laneW - padX * 2);
          ctx.textAlign = "left";
        } else if (spkSlot === "center") {
          ctx.textAlign = "center";
          ctx.fillText(line.speaker, laneX + laneW * 0.5, cursorY, laneW - padX * 2);
          ctx.textAlign = "left";
        } else {
          ctx.fillText(line.speaker, laneX + padX, cursorY, laneW - padX * 2);
        }
        cursorY += headerH;
      }
      ctx.font = fontDecl;
      const bodyColor = narrator ? palette.narrator : palette.unspoken;
      const maxBottom = cardY + unifiedH - padY * 0.5;
      for (const row of rows) {
        if (cursorY + fontPx > maxBottom) break;
        drawWordRow(ctx, row, laneX + padX, cursorY, fontPx, bodyColor, time, {outlineText});
        cursorY += rowH;
      }
    }
    ctx.restore();
    return true;
  }

  function drawSpeechBubblePath(ctx, bx, by, bw, bh, r, tailSide, tailY, tailLen) {
    const rad = Math.min(r, bw * 0.25, bh * 0.45);
    const hasTail = tailSide === "left" || tailSide === "right";
    const tailHalf = Math.min(Math.max(7, bh * 0.22), tailLen * 0.62);
    const ty = Math.max(by + rad + tailHalf + 2, Math.min(by + bh - rad - tailHalf - 2, tailY));
    ctx.beginPath();
    ctx.moveTo(bx + rad, by);
    ctx.lineTo(bx + bw - rad, by);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(bx + bw, by, bx + bw, by + rad);
    } else {
      ctx.lineTo(bx + bw, by + rad);
    }
    if (hasTail && tailSide === "right" && typeof ctx.quadraticCurveTo === "function") {
      ctx.lineTo(bx + bw, ty - tailHalf);
      ctx.quadraticCurveTo(bx + bw + tailLen * 0.42, ty - tailHalf * 0.08, bx + bw + tailLen, ty + tailHalf * 0.22);
      ctx.quadraticCurveTo(bx + bw + tailLen * 0.46, ty + tailHalf * 0.76, bx + bw, ty + tailHalf);
    }
    ctx.lineTo(bx + bw, by + bh - rad);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(bx + bw, by + bh, bx + bw - rad, by + bh);
    } else {
      ctx.lineTo(bx + bw - rad, by + bh);
    }
    ctx.lineTo(bx + rad, by + bh);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(bx, by + bh, bx, by + bh - rad);
    } else {
      ctx.lineTo(bx, by + bh - rad);
    }
    if (hasTail && tailSide === "left" && typeof ctx.quadraticCurveTo === "function") {
      ctx.lineTo(bx, ty + tailHalf);
      ctx.quadraticCurveTo(bx - tailLen * 0.46, ty + tailHalf * 0.76, bx - tailLen, ty + tailHalf * 0.22);
      ctx.quadraticCurveTo(bx - tailLen * 0.42, ty - tailHalf * 0.08, bx, ty - tailHalf);
    }
    ctx.lineTo(bx, by + rad);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(bx, by, bx + rad, by);
    } else {
      ctx.lineTo(bx + rad, by);
    }
    ctx.closePath();
  }

  function drawBubble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
    const spec = SUBTITLE_RENDER_SPEC.styles.bubble;
    const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.0195 * scale)));
    const outlineText = boxAlpha <= 0.35;
    const radius = Math.max(14, Math.round(width * 0.0155));
    const tailSize = Math.max(16, Math.round(width * 0.016));

    const avatarRects = new Map();
    for (const entry of cast) {
      const isCenter = entry.slot === "center";
      const centerMul = isCenter ? 0.84 : 1;
      const sw = width * (portrait ? 0.30 : 0.22) * avatarScale * centerMul;
      const sh = height * (portrait ? 0.32 : 0.48) * avatarScale * centerMul;
      const sx = entry.slot === "right"
        ? width - sw - width * 0.015
        : isCenter
          ? (width - sw) * 0.5
          : width * 0.015;
      const sy = isCenter
        ? Math.max(8, height * (1 - spec.bottomMarginFrac) - height * 0.11 - sh)
        : height - sh;
      renderAvatarRig(ctx, entry, sx, sy, sw, sh, animTime, activeLines, stepDt, nowPlaying);
      avatarRects.set(entry.key, {sx, sy, sw, sh, slot: entry.slot});
    }

    const visibleLines = linesToShow.slice(0, 3);
    if (!visibleLines.length) return cast.length > 0;

    const fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length > 1 ? 0.88 : 1)));
    const padX = Math.round(fontPx * 1.0);
    const padY = Math.round(fontPx * 0.66);
    const rowH = fontPx * 1.38;
    const maxBubbleW = width * (visibleLines.length > 1 ? 0.37 : 0.54);

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    let centerStackOffset = 0;

    for (const {line} of visibleLines) {
      const narrator = isNarratorSpeaker(line.speaker);
      const key = String(line.speaker || "").trim().toLowerCase();
      const av = !narrator ? avatarRects.get(key) : null;
      const accent = speakerAccentColor(line.speaker);
      const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
      ctx.font = fontDecl;
      const rows = wrapTimedLines(ctx, line, Math.max(90, maxBubbleW - padX * 2), fontDecl, 4);
      if (!rows.length) continue;

      let contentW = 0;
      for (const row of rows) {
        let rw = 0;
        for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
        if (rw > contentW) contentW = rw;
      }
      const bw = Math.min(maxBubbleW, Math.max(fontPx * 7, contentW + padX * 2));
      const bh = padY * 2 + rows.length * rowH - (rowH - fontPx) * 0.3;

      let bx, by;
      const flankAv = av && av.slot !== "center" ? av : null;
      if (flankAv) {
        const gap = Math.max(16, tailSize + 6);
        bx = flankAv.slot === "left"
          ? Math.min(width - bw - 12, flankAv.sx + flankAv.sw * 0.82 + gap)
          : Math.max(12, flankAv.sx + flankAv.sw * 0.18 - gap - bw);
        by = Math.max(16, Math.min(height * (1 - spec.bottomMarginFrac) - bh, flankAv.sy + flankAv.sh * 0.42 - bh * 0.5));
      } else {
        bx = (width - bw) * 0.5;
        by = Math.max(14, height * (1 - spec.bottomMarginFrac) - bh - centerStackOffset);
        centerStackOffset += bh + 12;
      }

      if (boxAlpha > 0.001) {
        const bubbleAlpha = Math.max(0.58, Math.min(0.95, boxAlpha + 0.42));
        const tailY = flankAv ? flankAv.sy + flankAv.sh * 0.44 : by + bh * 0.5;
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
        drawSpeechBubblePath(ctx, bx, by, bw, bh, narrator ? 8 : radius, flankAv?.slot || null, tailY, tailSize);
        ctx.fill();
        ctx.shadowColor = "transparent";
        ctx.shadowBlur = 0;
        ctx.stroke();
        ctx.restore();
      }

      // Speaker name pill on top edge of bubble
      if (!narrator && line.speaker) {
        const badgePx = Math.max(10, Math.round(fontPx * 0.72));
        ctx.font = `700 ${badgePx}px ${fontFamily}`;
        const tw = ctx.measureText(line.speaker).width;
        const bPadX = Math.round(badgePx * 0.65);
        const bW = Math.min(bw * 0.75, tw + bPadX * 2);
        const bH = Math.round(badgePx * 1.42);
        const bX = av?.slot === "right"
          ? bx + bw - bW - 12
          : av?.slot === "center"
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
        ctx.fillText(line.speaker, bX + bW * 0.5, bY + bH * 0.52, bW - bPadX);
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
      }

      ctx.font = fontDecl;
      const bodyColor = narrator ? palette.narrator : palette.unspoken;
      let cursorY = by + padY;
      for (const row of rows) {
        drawWordRow(ctx, row, bx + padX, cursorY, fontPx, bodyColor, time, {outlineText});
        cursorY += rowH;
      }
    }
    ctx.restore();
    return true;
  }

  function drawKinetic(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
    const spec = SUBTITLE_RENDER_SPEC.styles.kinetic;
    const visibleLines = linesToShow.slice(0, 3);
    if (!visibleLines.length && !cast.length) return false;
    const multi = visibleLines.length > 1;
    const baseFontPx = Math.round(Math.min(width * 0.058, Math.max(15, width * (multi ? 0.023 : 0.032) * scale)));
    const chunkSize = multi ? 6 : spec.wordsPerChunk;

    ctx.save();
    let bottomAnchor = height * (1 - spec.bottomMarginFrac);

    // Pre-estimate where the top of the kinetic speaker pill(s) will land so the active
    // avatar(s) can sit centered directly above/behind the speaker pill.
    const rowH = baseFontPx * spec.activeScale * 1.15;
    const pillPxEst = Math.max(11, Math.round(baseFontPx * 0.46));
    const perLineH = rowH + pillPxEst * 1.65 + 16;
    const stackTopY = bottomAnchor - visibleLines.length * perLineH;

    const speakingCast = cast.filter((c) => c.speaking || c.highlighted);
    const kineticCast = speakingCast.length ? speakingCast.slice(0, 2) : cast.slice(0, 1);
    if (kineticCast.length) {
      const sw = width * (portrait ? 0.28 : 0.17) * avatarScale;
      const sh = height * (portrait ? 0.24 : 0.34) * avatarScale;
      const gap = width * 0.02;
      const totalAvW = kineticCast.length * sw + (kineticCast.length - 1) * gap;
      const startAvX = (width - totalAvW) * 0.5;
      const avY = Math.max(8, stackTopY - sh + sh * 0.14);
      kineticCast.forEach((entry, idx) => {
        renderAvatarRig(ctx, entry, startAvX + idx * (sw + gap), avY, sw, sh, animTime, activeLines, stepDt, nowPlaying);
      });
    }

    if (!visibleLines.length) {
      ctx.restore();
      return kineticCast.length > 0;
    }

    for (let li = visibleLines.length - 1; li >= 0; li--) {
      const {line} = visibleLines[li];
      const narrator = isNarratorSpeaker(line.speaker);
      const accent = speakerAccentColor(line.speaker);
      const tokens = lineWordTokens(line).flatMap(splitWrappablePieces).filter((p) => !p.isSpace);
      if (!tokens.length) continue;

      // Determine active word index from karaoke timestamps or linear line progress.
      let activeIdx = -1;
      const hasTimes = tokens.some((t) => Number.isFinite(t.start));
      if (hasTimes) {
        for (let i = 0; i < tokens.length; i++) {
          if (Number.isFinite(tokens[i].start) && tokens[i].start <= time) activeIdx = i;
        }
      } else if (Number.isFinite(line.start) && Number.isFinite(line.end) && line.end > line.start) {
        const prog = Math.max(0, Math.min(0.999, (time - line.start) / (line.end - line.start)));
        activeIdx = Math.floor(prog * tokens.length);
      }
      const focusIdx = Math.max(0, activeIdx);
      const chunkStart = Math.floor(focusIdx / chunkSize) * chunkSize;
      const chunk = tokens.slice(chunkStart, chunkStart + chunkSize);

      const spaceW = baseFontPx * 0.34;
      const measured = chunk.map((tok, i) => {
        const isCurrent = (chunkStart + i) === activeIdx;
        const wordPx = isCurrent ? Math.round(baseFontPx * spec.activeScale) : baseFontPx;
        const weight = isCurrent ? 900 : 800;
        const decl = `${narrator ? "italic " : ""}${weight} ${wordPx}px ${fontFamily}`;
        ctx.font = decl;
        return {tok, isCurrent, spoken: (chunkStart + i) <= activeIdx, wordPx, decl, w: ctx.measureText(tok.text).width};
      });

      const totalW = measured.reduce((sum, m, i) => sum + m.w + (i > 0 ? spaceW : 0), 0);
      const maxRowW = width * 0.88;
      const fitScale = totalW > maxRowW ? maxRowW / totalW : 1;
      const effW = totalW * fitScale;
      const rowH = baseFontPx * spec.activeScale * 1.15;
      const rowY = bottomAnchor - rowH;

      // Optional subtle backdrop when user raises box opacity
      if (boxAlpha > 0.05) {
        const padX = baseFontPx * 0.7;
        const padY = baseFontPx * 0.25;
        ctx.fillStyle = `rgba(6, 10, 18, ${(boxAlpha * 0.72).toFixed(3)})`;
        drawRoundedRect(ctx, (width - effW) * 0.5 - padX, rowY - padY, effW + padX * 2, rowH + padY * 2, 12);
        ctx.fill();
      }

      // Draw kinetic words with active-word pop + glow pill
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

      // Compact speaker pill above kinetic phrase
      if (!narrator && line.speaker) {
        const pillPx = Math.max(11, Math.round(baseFontPx * 0.46));
        ctx.font = `700 ${pillPx}px ${fontFamily}`;
        const label = String(line.speaker).toUpperCase();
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
        bottomAnchor = pY - 10;
      } else {
        bottomAnchor = rowY - 12;
      }
    }
    ctx.restore();
    return true;
  }

  function drawLowerThird(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying) {
    const spec = SUBTITLE_RENDER_SPEC.styles.lower_third;
    const visibleLines = linesToShow.slice(0, 3);
    if (!visibleLines.length && !cast.length) return false;
    const baseFontPx = Math.round(Math.min(width * 0.04, Math.max(12, width * 0.0185 * scale)));
    const marginX = width * spec.marginXFrac;
    const bottomY = height * (1 - spec.bottomMarginFrac);
    const radius = Math.max(6, Math.round(width * 0.0075));
    const outlineText = boxAlpha <= 0.35;
    const multi = visibleLines.length > 1;
    const fontPx = Math.max(12, Math.round(baseFontPx * (multi ? 0.88 : 1)));
    const rowH = fontPx * 1.36;
    const padX = Math.round(fontPx * 0.9);
    const padY = Math.round(fontPx * 0.55);
    const medallionSize = Math.round(Math.min(height * 0.22, Math.max(52, height * 0.135 * Math.max(0.75, avatarScale))));

    if (!visibleLines.length) {
      // Idle cast medallions if paused between lines
      for (const entry of cast) {
        const mx = entry.slot === "right" ? width - marginX - medallionSize : marginX;
        const my = bottomY - medallionSize;
        renderAvatarRig(ctx, entry, mx, my, medallionSize, medallionSize, animTime, activeLines, stepDt, nowPlaying, {circular: true});
      }
      return true;
    }

    const slotMaxW = multi ? (width - marginX * 2 - width * 0.025) * 0.5 : width * 0.66;
    let extraOffsetY = 0;

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "top";

    visibleLines.forEach(({line}, idx) => {
      const narrator = isNarratorSpeaker(line.speaker);
      const key = String(line.speaker || "").trim().toLowerCase();
      const castEntry = !narrator ? cast.find((c) => c.key === key) : null;
      const side = castEntry?.slot === "right" || (multi && idx === 1 && !castEntry) ? "right" : "left";
      const accent = speakerAccentColor(line.speaker);
      const cueTag = extractCueBadge(line.cues);
      const hasMedallion = Boolean(castEntry);
      const medGap = hasMedallion ? Math.round(fontPx * 0.65) : 0;
      const cardMaxW = Math.max(140, slotMaxW - (hasMedallion ? medallionSize + medGap : 0));

      const fontDecl = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
      ctx.font = fontDecl;
      const rows = wrapTimedLines(ctx, line, Math.max(80, cardMaxW - padX * 2 - 6), fontDecl, multi ? 2 : 3);
      if (!rows.length) return;

      let contentW = 0;
      for (const row of rows) {
        let rw = 0;
        for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
        if (rw > contentW) contentW = rw;
      }
      const namePx = Math.max(11, Math.round(fontPx * 0.82));
      const headerW = (!narrator && line.speaker) ? (String(line.speaker).length * namePx * 0.72 + (cueTag ? cueTag.length * namePx * 0.6 + 26 : 0)) : 0;
      const cardW = Math.min(cardMaxW, Math.max(headerW + padX * 2 + 12, contentW + padX * 2 + 10));
      const headerH = (!narrator && line.speaker) ? namePx * 1.5 : 0;
      const cardH = Math.max(hasMedallion ? medallionSize * 0.84 : 0, padY * 2 + headerH + rows.length * rowH);

      const stackLift = idx >= 2 ? extraOffsetY : 0;
      const cardY = Math.max(10, bottomY - cardH - stackLift);
      if (idx === 0) extraOffsetY = cardH + 10;

      let cardX;
      if (idx >= 2) {
        cardX = (width - cardW) * 0.5;
      } else if (side === "right") {
        cardX = width - marginX - (hasMedallion ? medallionSize + medGap : 0) - cardW;
      } else {
        cardX = marginX + (hasMedallion ? medallionSize + medGap : 0);
      }

      if (boxAlpha > 0.001) {
        const bgAlpha = Math.max(0.55, Math.min(0.94, boxAlpha + 0.35));
        ctx.fillStyle = `rgba(9, 14, 24, ${bgAlpha.toFixed(3)})`;
        ctx.strokeStyle = `rgba(255, 255, 255, ${(bgAlpha * 0.2).toFixed(3)})`;
        ctx.lineWidth = Math.max(1, width * 0.0009);
        drawRoundedRect(ctx, cardX, cardY, cardW, cardH, radius);
        ctx.fill();
        ctx.stroke();

        // Crisp vertical accent bar on outer edge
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
      if (!narrator && line.speaker) {
        ctx.font = `700 ${namePx}px ${fontFamily}`;
        applyTextShadow(ctx, namePx, outlineText);
        ctx.fillStyle = accent;
        const label = String(line.speaker).toUpperCase();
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
        drawWordRow(ctx, row, innerX, cursorY, fontPx, bodyColor, time, {outlineText});
        cursorY += rowH;
      }

      if (hasMedallion) {
        const medX = side === "right" ? cardX + cardW + medGap : cardX - medGap - medallionSize;
        const medY = cardY + (cardH - medallionSize) * 0.5;
        renderAvatarRig(ctx, castEntry, medX, medY, medallionSize, medallionSize, animTime, activeLines, stepDt, nowPlaying, {
          circular: true,
          ringColor: accent,
        });
      }
    });

    ctx.restore();
    return true;
  }

  function drawCaption(ctx, time, animTime, cast, linesToShow, activeLines, sounds, stepDt, nowPlaying) {
    const spec = SUBTITLE_RENDER_SPEC.styles.caption;
    const sfxBadges = activeSoundCaptions(sounds, time);
    const visibleLines = linesToShow.slice(0, 3);
    if (!visibleLines.length && !sfxBadges.length && !cast.length) return false;

    const baseFontPx = Math.round(Math.min(width * 0.042, Math.max(12, width * 0.020 * scale)));
    const multi = visibleLines.length > 1;
    const fontPx = Math.max(12, Math.round(baseFontPx * (visibleLines.length >= 3 ? 0.82 : multi ? 0.90 : 1)));
    const padX = Math.round(fontPx * 0.85);
    const padY = Math.round(fontPx * 0.42);
    const avSw = width * (portrait ? 0.24 : 0.16) * avatarScale;
    const avSh = height * (portrait ? 0.24 : 0.34) * avatarScale;
    const primaryKey = String(visibleLines[visibleLines.length - 1]?.line?.speaker || "").trim().toLowerCase();
    const activeEntry = cast.find((c) => c.key === primaryKey)
      || cast.find((c) => c.speaking || c.highlighted)
      || cast[0]
      || null;
    const leftReserve = activeEntry ? avSw + width * 0.035 : 0;
    const maxW = Math.max(120, Math.min(width * spec.maxWidthFrac, width - leftReserve - width * 0.04));
    const innerMaxW = Math.max(80, maxW - padX * 2);
    const rowH = fontPx * 1.38;
    const ccAlpha = boxAlpha > 0.001 ? Math.max(spec.minOpaqueAlpha, boxAlpha) : 0;

    const blocks = [];
    let totalRows = 0;
    let contentW = 0;
    const speakerFont = `700 ${fontPx}px ${fontFamily}`;

    for (const {line} of visibleLines) {
      const narrator = isNarratorSpeaker(line.speaker);
      const bodyFont = `${narrator ? "italic " : ""}500 ${fontPx}px ${fontFamily}`;
      ctx.font = bodyFont;
      const prefixPieces = (!narrator && line.speaker)
        ? [{
            text: `● ${String(line.speaker).toUpperCase()}: `,
            start: null,
            end: null,
            isSpace: false,
            isSpeaker: true,
            speakerColor: speakerAccentColor(line.speaker),
          }]
        : null;
      const rows = wrapTimedLines(ctx, line, innerMaxW, bodyFont, 2, prefixPieces);
      if (rows.length) {
        blocks.push({rows, narrator, bodyFont});
        for (const row of rows) {
          totalRows++;
          let rw = 0;
          for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
          if (rw > contentW) contentW = rw;
        }
      }
    }

    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    let anchorBottom = height * (1 - spec.bottomMarginFrac);
    let boxLeft = (width - maxW) * 0.5;

    if (blocks.length) {
      const bw = Math.min(maxW, contentW + padX * 2);
      const bh = totalRows * rowH + padY * 2 - (rowH - fontPx) * 0.3;
      const minBx = activeEntry ? avSw + width * 0.028 : width * 0.02;
      const bx = Math.max(minBx, (width - bw) * 0.5);
      const by = Math.max(8, anchorBottom - bh);
      boxLeft = bx;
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
      }
      anchorBottom = by - 8;
    }

    // Draw only the single active speaker avatar on the left beside the Broadcast CC bar.
    if (activeEntry) {
      const sy = Math.max(8, height - avSh - height * 0.02);
      const sx = Math.max(width * 0.015, boxLeft - avSw - width * 0.012);
      renderAvatarRig(ctx, {...activeEntry, slot: "left"}, sx, sy, avSw, avSh, animTime, activeLines, stepDt, nowPlaying);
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
      const bx = (width - bw) * 0.5;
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

  // Keep native portrait positions where they fit. For larger casts, reserve
  // a strip below the captions so no two speakers share an avatar position.
  function draw(ctx, time, scene = {}, options = null) {
    const cast = scene.cast || [];
    const nativeLimit = style === "classic" ? 0
      : ["caption", "kinetic", "lower_third"].includes(style) ? 1
      : ["vn", "ensemble", "bubble"].includes(style) ? 3 : 2;
    const maxScale = portrait ? 0.65 : 0.9;
    if (!cast.length || (cast.length <= nativeLimit
        && (cast.length === 1 || avatarScale <= maxScale)
        && (!cast.some(entry => entry.slot === "center") || nativeLimit === 3))) {
      return drawContent(ctx, time, scene, options);
    }
    const cell = width * 0.94 / cast.length;
    const sw = Math.min(cell * 0.92, width * (portrait ? 0.34 : 0.21) * avatarScale, height * 0.24);
    const sh = Math.min(height * 0.32, sw * 1.36);
    const gap = height * 0.015;
    ctx.save();
    ctx.translate(0, -sh - gap);
    drawContent(ctx, time, {...scene, cast: []}, options);
    ctx.restore();
    cast.forEach((entry, index) => {
      const sx = width * 0.03 + cell * (index + 0.5) - sw / 2;
      drawCharSlot(ctx, entry, options?.animTime ?? time, scene.activeLines || [],
        options?.dt ?? fixedDt, options?.playing ?? true, { sx, sy: height - sh - gap, sw, sh });
    });
    return true;
  }

  const drawContent = function drawContent(ctx, time, {cast = [], activeLines = [], primaryLine = null, sounds = []} = {}, options = null) {
    const linesToShow = activeLines.length ? activeLines : (primaryLine ? [primaryLine] : []);
    if (style === "classic") {
      if (!linesToShow.length) return false;
      return drawClassic(ctx, time, linesToShow);
    }
    const stepDt = options?.dt ?? fixedDt;
    const nowPlaying = options?.playing !== undefined ? Boolean(options.playing) : true;
    const animTime = options?.animTime !== undefined ? options.animTime : time;

    if (style === "kinetic") {
      return drawKinetic(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying);
    }
    if (style === "caption") {
      return drawCaption(ctx, time, animTime, cast, linesToShow, activeLines, sounds, stepDt, nowPlaying);
    }
    if (!cast.length && !linesToShow.length) return false;

    if (style === "ensemble") {
      return drawEnsemble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying);
    }
    if (style === "bubble") {
      return drawBubble(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying);
    }
    if (style === "lower_third") {
      return drawLowerThird(ctx, time, animTime, cast, linesToShow, activeLines, stepDt, nowPlaying);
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

    if (style === "vn") {
      for (const entry of cast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
    }

    if (linesToShow.length) {
      const hasLeft = cast.some((c) => c.slot === "left");
      const hasRight = cast.some((c) => c.slot === "right");
      const baseFontPx = Math.round(Math.min(width * 0.046, Math.max(width * 0.012, width * 0.0205 * scale)));
      const strokeW = Math.max(1.5, width * 0.0014);
      const vnRadius = Math.max(7, Math.round(width * 0.0075));
      const rpgRadius = Math.max(8, Math.round(width * 0.0095));
      const single = linesToShow.length === 1;
      const primary = linesToShow[0].line;
      const primaryKey = String(primary.speaker || "").trim().toLowerCase();
      const primaryNarrator = isNarratorSpeaker(primary.speaker);
      const primarySlot = cast.find((c) => c.key === primaryKey)?.slot;
      const primaryOnStage = Boolean(primarySlot);
      const primaryAccent = speakerAccentColor(primary.speaker);

      let bx, by, bw, bh, padL, padR, bottomMargin, maxBh;
      if (style === "vn") {
        const vnSpec = SUBTITLE_RENDER_SPEC.styles.vn;
        bx = width * vnSpec.leftFrac;
        bw = width * vnSpec.widthFrac;
        bh = height * Math.max(vnSpec.heightMinFrac, Math.min(vnSpec.heightMaxFrac, vnSpec.heightBaseFrac * boxScale));
        maxBh = height * vnSpec.heightMaxFrac;
        bottomMargin = height * vnSpec.bottomMarginFrac;
        padL = baseFontPx * 1.35;
        padR = baseFontPx * 1.25;
      } else if (style === "rpg") {
        const rpgSpec = SUBTITLE_RENDER_SPEC.styles.rpg;
        bx = width * rpgSpec.leftFrac;
        bw = width * rpgSpec.widthFrac;
        bh = height * Math.max(rpgSpec.heightMinFrac, Math.min(rpgSpec.heightMaxFrac, rpgSpec.heightBaseFrac * boxScale));
        maxBh = height * rpgSpec.heightMaxFrac;
        bottomMargin = height * rpgSpec.bottomMarginFrac;
        const sidePad = Math.min(width * 0.46, width * (0.04 + (portrait ? 0.28 : 0.21) * avatarScale));
        padL = hasLeft ? sidePad : baseFontPx * 1.3;
        padR = hasRight ? sidePad : baseFontPx * 1.3;
      } else {
        bx = 0;
        bw = width;
        bh = height * Math.max(cinemaSpec.heightMinFrac, Math.min(cinemaSpec.heightMaxFrac, cinemaSpec.heightBaseFrac * boxScale));
        maxBh = height * cinemaSpec.heightMaxFrac;
        bottomMargin = 0;
        const noChars = !hasLeft && !hasRight;
        const sidePad = Math.min(width * 0.46, width * (0.03 + (portrait ? 0.31 : 0.23) * avatarScale));
        padL = hasLeft ? sidePad : width * (noChars ? 0.08 : 0.04);
        padR = hasRight ? sidePad : width * (noChars ? 0.08 : 0.04);
      }

      const textX = bx + padL;
      const textMaxW = Math.max(80, bw - padL - padR);
      const cinemaCentered = style === "cinema" && !hasLeft && !hasRight && single;
      const cinemaRight = style === "cinema" && single && primarySlot === "right";
      const innerPadY = baseFontPx * (style === "cinema" ? 0.48 : style === "vn" ? 0.65 : 0.72);
      const outlineText = boxAlpha <= 0.35;

      // Pre-layout text so long lines (e.g. Cinematic at low avatar scale) and 3-way
      // simultaneous speech expand the box cleanly up to maxBh instead of slicing lines.
      let singleLayout = null;
      let multiLayout = null;
      if (single) {
        const showInsideHeader =
          (style === "rpg" && !primaryOnStage && !primaryNarrator && Boolean(primary.speaker))
          || (style === "cinema" && !primaryNarrator && Boolean(primary.speaker));
        const hasWords = Boolean(primary.words?.items?.length);
        const bodyDefaultColor = primaryNarrator
          ? palette.narrator
          : (style === "cinema" && !hasWords ? (palette.unspokenUntimed || "#f8fafc") : palette.unspoken);
        const fontStylePrefix = primaryNarrator ? "italic " : "";
        const availHBase = Math.max(baseFontPx * 1.8, bh - innerPadY * 2);

        let fontPx = baseFontPx;
        let rows = [];
        let headerH = 0;
        let rowH = fontPx * 1.38;
        for (const factor of [1, 0.90, 0.80, 0.72]) {
          fontPx = Math.max(12, Math.round(baseFontPx * factor));
          headerH = showInsideHeader ? fontPx * (style === "cinema" ? 0.98 : 1.24) : 0;
          rowH = fontPx * 1.38;
          const fontDecl = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
          ctx.font = fontDecl;
          rows = wrapTimedLines(ctx, primary, textMaxW, fontDecl, 6);
          if (headerH + rows.length * rowH <= availHBase + 2) break;
        }
        const neededBh = headerH + rows.length * rowH + innerPadY * 2;
        if (neededBh > bh) bh = Math.min(maxBh, neededBh);
        const availH = Math.max(baseFontPx * 1.8, bh - innerPadY * 2);
        const maxFitRows = Math.max(1, Math.floor((availH - headerH + 2) / rowH));
        if (rows.length > maxFitRows) rows = rows.slice(0, maxFitRows);
        singleLayout = {showInsideHeader, bodyDefaultColor, fontStylePrefix, fontPx, rows, headerH, rowH};
      } else {
        const multiCount = linesToShow.length;
        const multiFontPx = Math.max(12, Math.round(baseFontPx * (multiCount > 2 ? 0.78 : 0.90)));
        const rowH = multiFontPx * (multiCount > 2 ? 1.28 : 1.36);
        const topPad = innerPadY * (multiCount > 2 ? 0.55 : 0.78);
        const bottomPad = innerPadY * 0.48;
        const items = [];
        let totalRows = 0;
        for (const {line} of linesToShow) {
          const narrator = isNarratorSpeaker(line.speaker);
          const key = String(line.speaker || "").trim().toLowerCase();
          const right = !narrator && cast.some(entry => entry.key === key && entry.slot === "right");
          let label = "";
          let pw = 0;
          let lineMaxW = textMaxW;
          if (!narrator && line.speaker) {
            label = right ? line.speaker : `${line.speaker}:`;
            ctx.font = `700 ${multiFontPx}px ${fontFamily}`;
            pw = Math.min(textMaxW * 0.4, ctx.measureText(label).width) + multiFontPx * 0.48;
            lineMaxW = Math.max(60, textMaxW - pw);
          }
          const fontDecl = `${narrator ? "italic " : ""}500 ${multiFontPx}px ${fontFamily}`;
          ctx.font = fontDecl;
          const maxRowsPerSpeaker = multiCount > 2 ? 1 : 2;
          const rows = wrapTimedLines(ctx, line, lineMaxW, fontDecl, maxRowsPerSpeaker);
          totalRows += rows.length;
          items.push({line, narrator, right, label, pw, lineMaxW, fontDecl, rows});
        }
        const neededBh = topPad + bottomPad + totalRows * rowH;
        if (neededBh > bh) bh = Math.min(maxBh, neededBh);
        multiLayout = {multiFontPx, rowH, topPad, bottomPad, items};
      }

      by = height - bh - bottomMargin;

      if (style === "vn") {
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

        if (single && !primaryNarrator && primary.speaker) {
          const tabFontPx = Math.round(baseFontPx * 0.94);
          ctx.save();
          ctx.font = `700 ${tabFontPx}px ${fontFamily}`;
          const tw = ctx.measureText(primary.speaker).width;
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
          ctx.fillText(primary.speaker, tabX + tabPadX, tabY + tabH * 0.52, tabW - tabPadX * 1.6);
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
        const {showInsideHeader, bodyDefaultColor, fontStylePrefix, fontPx, rows, headerH, rowH} = singleLayout;
        const contentH = headerH + rows.length * rowH;
        let cursorY = style === "cinema"
          ? by + Math.max(innerPadY * 0.6, (bh - contentH) * 0.5)
          : by + innerPadY;

        if (showInsideHeader) {
          applyTextShadow(ctx, fontPx, outlineText);
          if (style === "cinema") {
            const eyebrowPx = Math.max(10, Math.round(fontPx * 0.72));
            ctx.font = `600 ${eyebrowPx}px ${fontFamily}`;
            ctx.fillStyle = cinemaSpec.eyebrowColor;
            const label = String(primary.speaker).toUpperCase();
            ctx.textAlign = cinemaCentered ? "center" : primarySlot === "right" ? "right" : "left";
            const offset = cinemaCentered ? 0.5 : primarySlot === "right" ? 1 : 0;
            ctx.fillText(label, textX + textMaxW * offset, cursorY, textMaxW);
            ctx.textAlign = "left";
          } else {
            ctx.font = `700 ${Math.round(fontPx * 0.92)}px ${fontFamily}`;
            ctx.fillStyle = SUBTITLE_RENDER_SPEC.styles.rpg.speakerColor;
            ctx.fillText(primary.speaker, textX, cursorY, textMaxW);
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
        const {multiFontPx, rowH, topPad, bottomPad, items} = multiLayout;
        let cursorY = by + topPad;
        const maxBottom = by + bh - bottomPad;
        for (const item of items) {
          if (cursorY + multiFontPx > maxBottom) break;
          const {line, narrator, right, label, pw, lineMaxW, fontDecl, rows} = item;
          if (label) {
            ctx.font = `700 ${multiFontPx}px ${fontFamily}`;
            applyTextShadow(ctx, multiFontPx, outlineText);
            if (outlineText && typeof ctx.strokeText === "function") {
              ctx.lineWidth = Math.max(1.8, multiFontPx * 0.1);
              ctx.strokeStyle = "rgba(0, 0, 0, 0.86)";
              ctx.lineJoin = "round";
              ctx.textAlign = right ? "right" : "left";
              ctx.strokeText(label, right ? textX + textMaxW : textX, cursorY, textMaxW * 0.4);
            }
            ctx.fillStyle = speakerAccentColor(line.speaker);
            ctx.textAlign = right ? "right" : "left";
            ctx.fillText(label, right ? textX + textMaxW : textX, cursorY, textMaxW * 0.4);
            ctx.textAlign = "left";
          }
          ctx.font = fontDecl;
          const color = narrator ? palette.narrator : palette.unspoken;
          for (let r = 0; r < rows.length; r++) {
            if (cursorY + multiFontPx > maxBottom) break;
            const row = rows[r];
            if (right) {
              drawWordRow(ctx, row, textX, cursorY, multiFontPx, color, time, {
                alignRight: true,
                boxWidth: r === 0 ? lineMaxW : textMaxW,
                outlineText,
              });
            } else {
              drawWordRow(ctx, row, r === 0 ? textX + pw : textX, cursorY, multiFontPx, color, time, {
                outlineText,
              });
            }
            cursorY += rowH;
          }
        }
      }
      ctx.restore();
    }

    if (style !== "vn") {
      for (const entry of cast) drawCharSlot(ctx, entry, animTime, activeLines, stepDt, nowPlaying);
    }
    return true;
  };

  draw.bandFor = (scene) => {
    if (scene?.cast?.length) return null;
    if (style === "classic") {
      const bandH = Math.ceil(height * 0.36);
      const top = Math.max(0, height - bandH);
      return {y: top, h: height - top};
    }
    if (style === "cinema" || style === "ensemble" || style === "bubble" || style === "lower_third" || style === "kinetic" || style === "caption") return null;
    const bh = style === "vn"
      ? height * SUBTITLE_RENDER_SPEC.styles.vn.heightMaxFrac
      : height * SUBTITLE_RENDER_SPEC.styles.rpg.heightMaxFrac;
    const margin = style === "vn" ? height * 0.03 : height * 0.04;
    const tabExtra = style === "vn" ? Math.ceil(width * 0.055 * scale) + 12 : 8;
    const top = Math.max(0, Math.floor(height - bh - margin - tabExtra));
    return {y: top, h: height - top};
  };
  draw.setConfig = setConfig;
  draw.setTracks = setTracks;
  draw.resetRigs = resetRigs;
  draw.configRev = () => configRev;
  draw.isLive = Boolean(live);
  return draw;
}
