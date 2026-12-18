// Single-Authority Render Spec & Unified Canvas Renderer for all 4 Soundstage subtitle styles
// (classic, vn, rpg, cinema). Consumed identically by live preview (dialogue_stage.js),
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
  }),
});

// Word-boundary wrapping that preserves per-word timing for karaoke highlighting and
// still breaks CJK or oversized tokens cleanly without splitting English words mid-word.
export function lineWordTokens(line) {
  if (line?.words && Array.isArray(line.words.items) && line.words.items.length) {
    const out = [];
    if (line.words.lead) out.push({text: line.words.lead, start: null, end: null});
    for (const item of line.words.items) {
      out.push({text: item.text ?? "", start: Number(item.start), end: Number(item.end)});
    }
    return out;
  }
  return [{text: line?.text || "", start: null, end: null}];
}

export function splitWrappablePieces(token) {
  const text = token?.text || "";
  if (!text) return [];
  // Split into whitespace runs, non-CJK word chunks, and individual CJK characters.
  const parts = text.match(/\s+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]|[^\s\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g) || [text];
  return parts.map((part) => ({text: part, start: token.start, end: token.end, isSpace: /^\s+$/.test(part)}));
}

export function nextSubtitleWordChange(lines, time) {
  let next = Infinity;
  for (const wl of lines || []) {
    for (const word of wl?.words?.items || []) {
      if (word.start > time) next = Math.min(next, word.start);
      if (word.end + 0.08 > time) next = Math.min(next, word.end + 0.08);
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
    const targetW = Math.max(120, Math.round(sw));
    const targetH = Math.max(120, Math.round(sh));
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

  function drawCharSlot(ctx, entry, time, activeLines, stepDt, nowPlaying) {
    let sw, sh, sx, sy;
    if (style === "vn") {
      sw = width * (portrait ? 0.48 : 0.34) * avatarScale;
      sh = height * (portrait ? 0.46 : 0.76) * avatarScale;
      const vnBottom = Math.max(0.14, Math.min(0.32, (portrait ? 0.22 : 0.20) * boxScale));
      sy = height * (1 - vnBottom) - sh;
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
    const rec = getRig(entry, sw, sh);
    if (!rec) return;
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
    if (!entry.highlighted) {
      ctx.filter = "brightness(0.72) saturate(0.84)";
      ctx.globalAlpha = 0.92;
    }
    ctx.drawImage(rec.canvas, sx, sy, sw, sh);
    ctx.restore();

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
    boxWidth = 0,
    speakerFont = null,
    bodyFont = null,
    outlineText = false,
  } = {}) {
    let rowW = 0;
    if (alignCenter) {
      for (const piece of row) rowW += piece.width ?? ctx.measureText(piece.text).width;
    }
    let x = alignCenter ? startX + Math.max(0, (boxWidth - rowW) * 0.5) : startX;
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
        ctx.lineWidth = Math.max(2, fontPx * 0.11);
        ctx.strokeStyle = "rgba(0, 0, 0, 0.88)";
        ctx.lineJoin = "round";
        ctx.strokeText(piece.text, x, y);
      }
      ctx.fillStyle = isSpk
        ? SUBTITLE_RENDER_SPEC.styles.classic.speakerColor
        : spoken ? palette.spoken : defaultColor;
      ctx.fillText(piece.text, x, y);
      x += pw;
    }
  }

  function drawClassic(ctx, time, linesToShow) {
    const spec = SUBTITLE_RENDER_SPEC.styles.classic;
    const primary = linesToShow[linesToShow.length - 1].line;
    const narrator = isNarratorSpeaker(primary.speaker);
    const baseFontPx = Math.round(Math.min(width * spec.maxFontWidthFrac, Math.max(12, width * spec.fontWidthFrac * scale)));
    const maxW = Math.max(100, width * spec.maxWidthFrac);
    const padX = Math.round(baseFontPx * 0.72);
    const padY = Math.round(baseFontPx * 0.34);
    const innerMaxW = Math.max(80, maxW - padX * 2);
    const fontStylePrefix = narrator ? "italic " : "";

    let fontPx = baseFontPx;
    let rows = [];
    let bodyFont = "";
    let speakerFont = "";
    for (const factor of [1, 0.88, 0.78]) {
      fontPx = Math.max(12, Math.round(baseFontPx * factor));
      bodyFont = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
      speakerFont = `700 ${fontPx}px ${fontFamily}`;
      ctx.font = bodyFont;
      const prefixPieces = (!narrator && primary.speaker)
        ? [{text: `${primary.speaker}: `, start: null, end: null, isSpace: false, isSpeaker: true}]
        : null;
      rows = wrapTimedLines(ctx, primary, innerMaxW, bodyFont, 4, prefixPieces);
      if (rows.length <= 3) break;
    }
    if (!rows.length) return false;

    const rowH = fontPx * 1.42;
    let contentW = 0;
    for (const row of rows) {
      let rw = 0;
      for (const p of row) rw += p.width ?? ctx.measureText(p.text).width;
      if (rw > contentW) contentW = rw;
    }
    const bw = Math.min(maxW, contentW + padX * 2);
    const bh = rows.length * rowH + padY * 2 - (rowH - fontPx) * 0.35;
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
    const defaultColor = narrator ? spec.narratorColor : spec.textColor;
    const outlineText = boxAlpha < 0.2;
    let cursorY = by + padY;
    for (const row of rows) {
      drawWordRow(ctx, row, bx + padX, cursorY, fontPx, defaultColor, time, {
        alignCenter: true,
        boxWidth: bw - padX * 2,
        speakerFont,
        bodyFont,
        outlineText,
      });
      cursorY += rowH;
    }
    ctx.restore();
    return true;
  }

  const draw = function draw(ctx, time, {cast = [], activeLines = [], primaryLine = null} = {}, options = null) {
    const linesToShow = activeLines.length ? activeLines : (primaryLine ? [primaryLine] : []);
    if (style === "classic") {
      if (!linesToShow.length) return false;
      return drawClassic(ctx, time, linesToShow);
    }
    if (!cast.length && !linesToShow.length) return false;

    const stepDt = options?.dt ?? fixedDt;
    const nowPlaying = options?.playing !== undefined ? Boolean(options.playing) : true;
    const animTime = options?.animTime !== undefined ? options.animTime : time;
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

      let bx, by, bw, bh, padL, padR;
      if (style === "vn") {
        const vnSpec = SUBTITLE_RENDER_SPEC.styles.vn;
        bx = width * vnSpec.leftFrac;
        bw = width * vnSpec.widthFrac;
        bh = height * Math.max(vnSpec.heightMinFrac, Math.min(vnSpec.heightMaxFrac, vnSpec.heightBaseFrac * boxScale));
        by = height - bh - height * vnSpec.bottomMarginFrac;
        padL = baseFontPx * 1.35;
        padR = baseFontPx * 1.25;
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
            : primarySlot === "center" ? bx + (bw - tabW) / 2 : bx + tabInset;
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
        const rpgSpec = SUBTITLE_RENDER_SPEC.styles.rpg;
        bx = width * rpgSpec.leftFrac;
        bw = width * rpgSpec.widthFrac;
        bh = height * Math.max(rpgSpec.heightMinFrac, Math.min(rpgSpec.heightMaxFrac, rpgSpec.heightBaseFrac * boxScale));
        by = height - bh - height * rpgSpec.bottomMarginFrac;
        const sidePad = Math.min(width * 0.46, width * (0.04 + (portrait ? 0.28 : 0.21) * avatarScale));
        padL = hasLeft ? sidePad : baseFontPx * 1.3;
        padR = hasRight ? sidePad : baseFontPx * 1.3;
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
        bx = 0;
        bw = width;
        bh = height * Math.max(cinemaSpec.heightMinFrac, Math.min(cinemaSpec.heightMaxFrac, cinemaSpec.heightBaseFrac * boxScale));
        by = height - bh;
        const noChars = !hasLeft && !hasRight;
        const sidePad = Math.min(width * 0.46, width * (0.03 + (portrait ? 0.31 : 0.23) * avatarScale));
        padL = hasLeft ? sidePad : width * (noChars ? 0.08 : 0.04);
        padR = hasRight ? sidePad : width * (noChars ? 0.08 : 0.04);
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

      const textX = bx + padL;
      const textMaxW = Math.max(80, bw - padL - padR);
      const cinemaCentered = style === "cinema" && !hasLeft && !hasRight && single;
      const innerPadY = baseFontPx * (style === "vn" ? 0.72 : 0.78);
      const availH = Math.max(baseFontPx * 1.8, bh - innerPadY * 2);

      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";

      if (single) {
        const showInsideHeader =
          (style === "rpg" && !primaryOnStage && !primaryNarrator && Boolean(primary.speaker))
          || (style === "cinema" && !primaryNarrator && Boolean(primary.speaker));
        const hasWords = Boolean(primary.words?.items?.length);
        const bodyDefaultColor = primaryNarrator
          ? palette.narrator
          : (style === "cinema" && !hasWords ? (palette.unspokenUntimed || "#f8fafc") : palette.unspoken);
        const fontStylePrefix = primaryNarrator ? "italic " : "";

        let fontPx = baseFontPx;
        let rows = [];
        let headerH = 0;
        let rowH = fontPx * 1.42;
        for (const factor of [1, 0.88, 0.78, 0.68]) {
          fontPx = Math.max(12, Math.round(baseFontPx * factor));
          headerH = showInsideHeader ? fontPx * (style === "cinema" ? 1.08 : 1.28) : 0;
          rowH = fontPx * 1.42;
          const fontDecl = `${fontStylePrefix}500 ${fontPx}px ${fontFamily}`;
          ctx.font = fontDecl;
          rows = wrapTimedLines(ctx, primary, textMaxW, fontDecl, 6);
          if (headerH + rows.length * rowH <= availH + 2) break;
        }
        const maxFitRows = Math.max(1, Math.floor((availH - headerH) / rowH));
        if (rows.length > maxFitRows) rows = rows.slice(0, maxFitRows);

        const contentH = headerH + rows.length * rowH;
        let cursorY = style === "cinema"
          ? by + Math.max(innerPadY * 0.6, (bh - contentH) * 0.5)
          : by + innerPadY;

        if (showInsideHeader) {
          applyTextShadow(ctx, fontPx);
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
            boxWidth: textMaxW,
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
      } else {
        const multiFontPx = Math.max(12, Math.round(baseFontPx * (linesToShow.length > 2 ? 0.82 : 0.92)));
        const rowH = multiFontPx * 1.38;
        let cursorY = by + innerPadY * 0.85;
        const maxBottom = by + bh - innerPadY * 0.5;
        for (const {line} of linesToShow) {
          if (cursorY + multiFontPx > maxBottom) break;
          const narrator = isNarratorSpeaker(line.speaker);
          let lineX = textX;
          let lineMaxW = textMaxW;
          if (!narrator && line.speaker) {
            const key = String(line.speaker).trim().toLowerCase();
            const right = cast.some(entry => entry.key === key && entry.slot === "right");
            const label = right ? line.speaker : `${line.speaker}:`;
            ctx.font = `700 ${multiFontPx}px ${fontFamily}`;
            applyTextShadow(ctx, multiFontPx);
            ctx.fillStyle = speakerAccentColor(line.speaker);
            ctx.textAlign = right ? "right" : "left";
            ctx.fillText(label, right ? textX + textMaxW : textX, cursorY, textMaxW * 0.4);
            ctx.textAlign = "left";
            const pw = Math.min(textMaxW * 0.4, ctx.measureText(label).width) + multiFontPx * 0.45;
            if (!right) lineX += pw;
            lineMaxW = Math.max(60, textMaxW - pw);
          }
          const fontDecl = `${narrator ? "italic " : ""}500 ${multiFontPx}px ${fontFamily}`;
          ctx.font = fontDecl;
          const rows = wrapTimedLines(ctx, line, lineMaxW, fontDecl, 2);
          const color = narrator ? palette.narrator : palette.unspoken;
          for (const row of rows) {
            if (cursorY + multiFontPx > maxBottom) break;
            drawWordRow(ctx, row, lineX, cursorY, multiFontPx, color, time);
            cursorY += rowH;
            lineX = textX;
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
    if (style === "classic") {
      const bandH = Math.ceil(height * 0.34);
      const top = Math.max(0, height - bandH);
      return {y: top, h: height - top};
    }
    if (style === "cinema" || scene?.cast?.length) return null;
    const bh = style === "vn"
      ? height * Math.max(0.15, Math.min(0.32, 0.22 * boxScale))
      : height * Math.max(0.18, Math.min(0.36, 0.25 * boxScale));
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
