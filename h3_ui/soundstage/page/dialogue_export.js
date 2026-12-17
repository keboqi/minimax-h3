import {
  DEFAULT_AVATAR_SIZE,
  DEFAULT_DIALOGUE_OPACITY,
  normalizeDialogueStyle,
  sampleSpeakerLip,
  applyLineReaction,
} from "./dialogue_stage.js";

// Word-boundary wrapping that preserves per-word timing for karaoke highlighting and
// still breaks CJK or oversized tokens cleanly without splitting English words mid-word.
export function lineWordTokens(line) {
  if (line.words && Array.isArray(line.words.items) && line.words.items.length) {
    const out = [];
    if (line.words.lead) out.push({text: line.words.lead, start: null, end: null});
    for (const item of line.words.items) {
      out.push({text: item.text ?? "", start: Number(item.start), end: Number(item.end)});
    }
    return out;
  }
  return [{text: line.text || "", start: null, end: null}];
}

export function splitWrappablePieces(token) {
  const text = token.text || "";
  if (!text) return [];
  // Split into whitespace runs, non-CJK word chunks, and individual CJK characters.
  const parts = text.match(/\s+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]|[^\s\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g) || [text];
  return parts.map((part) => ({text: part, start: token.start, end: token.end, isSpace: /^\s+$/.test(part)}));
}

export function createDialogueExportRenderer({video, tracks, puppets, width, height, fps}) {
  const style = normalizeDialogueStyle(video?.subtitle_style);
  const portrait = height > width;
  const scale = (video?.subtitle_size || 100) / 100;
  const avatarScale = (video?.avatar_size ?? DEFAULT_AVATAR_SIZE) / 100;
  const boxScale = Math.max(0.75, Math.min(1.35, 0.5 + 0.5 * avatarScale));
  const boxAlpha = Math.max(0, Math.min(1, (video?.dialogue_opacity ?? DEFAULT_DIALOGUE_OPACITY) / 100));
  const rigs = new Map();
  const Avatar = globalThis.H3PodcastAvatar;
  const dt = 1 / Math.max(1, fps || 30);

  function getRig(entry, sw, sh) {
    if (!Avatar?.HostRigState || !Avatar?.PuppetCanvasRenderer) return null;
    const puppet = puppets?.get(entry.avatarId);
    if (!puppet) return null;
    const targetW = Math.max(120, Math.round(sw));
    const targetH = Math.max(120, Math.round(sh));
    let rec = rigs.get(entry.key);
    if (!rec) {
      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const seat = entry.slot === "right" ? 1 : -1;
      const rig = new Avatar.HostRigState(seat, (entry.key.charCodeAt(0) || 1) * 0.73 + rigs.size * 1.41);
      const renderer = new Avatar.PuppetCanvasRenderer(canvas);
      renderer.setPuppet(puppet, {flipX: entry.slot === "right" ? !entry.flipX : Boolean(entry.flipX)});
      rec = {rig, renderer, canvas, lastLineIdx: -1};
      rigs.set(entry.key, rec);
    }
    if (rec.canvas.width !== targetW || rec.canvas.height !== targetH) {
      rec.canvas.width = targetW;
      rec.canvas.height = targetH;
    }
    rec.renderer.flipX = entry.slot === "right" ? !entry.flipX : Boolean(entry.flipX);
    rec.rig.seat = entry.slot === "right" ? 1 : -1;
    return rec;
  }

  const wrappedTokens = new WeakMap();
  function wrapTimedLines(ctx, line, maxW) {
    const cached = wrappedTokens.get(line);
    if (cached?.maxW === maxW) return cached.rows;
    const pieces = lineWordTokens(line).flatMap(splitWrappablePieces);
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
      if (rows.length >= 3) break;
      if (!cur.length && piece.isSpace) continue;
      const pw = ctx.measureText(piece.text).width;
      if (cur.length && curW + pw > maxW) {
        pushRow();
        if (rows.length >= 3) break;
        if (piece.isSpace) continue;
      }
      if (!cur.length && pw > maxW && piece.text.length > 1) {
        // Only break inside a single token if it alone exceeds the entire line width.
        let chunk = "";
        let chunkW = 0;
        for (const ch of piece.text) {
          const next = chunk + ch;
          const nextW = ctx.measureText(next).width;
          if (nextW > maxW && chunk) {
            cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false, width: chunkW});
            pushRow();
            if (rows.length >= 3) break;
            chunk = ch;
            chunkW = ctx.measureText(ch).width;
          } else {
            chunk = next;
            chunkW = nextW;
          }
        }
        if (chunk && rows.length < 3) {
          cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false, width: chunkW});
          curW = chunkW;
        }
      } else {
        cur.push({...piece, width: pw});
        curW += pw;
      }
    }
    if (cur.length && rows.length < 3) pushRow();
    wrappedTokens.set(line, {maxW, rows});
    return rows;
  }

  function drawCharSlot(ctx, entry, time, activeLines) {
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
    const selfIn = entry.speaking ? sampleSpeakerLip(entry.key, time, activeLines, tracks) : {mouthOpen: 0, vowel: 0};
    const partnerIn = (!entry.speaking && activeLines.length > 0) ? {mouthOpen: 0.45, vowel: 0} : {mouthOpen: 0, vowel: 0};
    rec.rig.mirrored = rec.renderer.flipX;
    rec.rig.step(dt, time, selfIn, partnerIn);
    rec.renderer.render(rec.rig, {speakingGlow: entry.speaking ? rec.rig.speechEnergy : 0});

    ctx.save();
    if (!entry.highlighted) {
      ctx.filter = "brightness(0.62) saturate(0.82)";
      ctx.globalAlpha = 0.92;
    }
    ctx.drawImage(rec.canvas, sx, sy, sw, sh);
    ctx.restore();

    if (style === "rpg") {
      const baseFontPx = Math.round(Math.min(width * 0.046, Math.max(width * 0.012, width * 0.0205 * scale)));
      const fontPx = Math.round(baseFontPx * 0.82);
      const padX = Math.round(fontPx * 0.85);
      const padY = Math.round(fontPx * 0.42);
      const strokeW = Math.max(1.5, width * 0.0012);
      const radius = Math.max(4, Math.round(width * 0.004));
      ctx.save();
      ctx.font = `700 ${fontPx}px system-ui, sans-serif`;
      const tw = ctx.measureText(entry.name).width;
      const bw = Math.min(sw, tw + padX * 2);
      const bh = fontPx + padY * 2;
      const bx = sx + (sw - bw) * 0.5;
      const by = sy + sh - bh;
      ctx.fillStyle = "rgba(86, 52, 24, 0.94)";
      ctx.strokeStyle = "rgba(245, 208, 128, 0.7)";
      ctx.lineWidth = strokeW;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, radius);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fef3c7";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(entry.name, bx + bw * 0.5, by + bh * 0.5, bw - padX);
      ctx.restore();
    }
  }

  const draw = function draw(ctx, time, {cast, activeLines, primaryLine}) {
    const linesToShow = activeLines.length ? activeLines : (primaryLine ? [primaryLine] : []);
    if (!cast.length && !linesToShow.length) return false;

    if (style === "cinema") {
      ctx.fillStyle = `rgba(0, 0, 0, ${boxAlpha.toFixed(3)})`;
      ctx.fillRect(0, 0, width, height * Math.max(0.08, Math.min(0.16, 0.11 * boxScale)));
    }

    if (style === "vn") {
      for (const entry of cast) drawCharSlot(ctx, entry, time, activeLines);
    }

    if (linesToShow.length) {
      const hasLeft = cast.some(c => c.slot === "left");
      const hasRight = cast.some(c => c.slot === "right");
      const fontPx = Math.round(Math.min(width * 0.046, Math.max(width * 0.012, width * 0.0205 * scale)));
      const strokeW = Math.max(1.5, width * 0.0014);
      const vnRadius = Math.max(6, Math.round(width * 0.0065));
      const rpgRadius = Math.max(8, Math.round(width * 0.0095));
      let bx, by, bw, bh, padL, padR;
      if (style === "vn") {
        bx = width * 0.04; bw = width * 0.92; bh = height * Math.max(0.16, Math.min(0.34, 0.24 * boxScale)); by = height - bh - height * 0.03;
        padL = fontPx * 1.15; padR = fontPx * 1.15;
        if (boxAlpha > 0) {
          const grad = ctx.createLinearGradient(0, by, 0, by + bh);
          grad.addColorStop(0, `rgba(14, 34, 48, ${boxAlpha.toFixed(3)})`);
          grad.addColorStop(1, `rgba(10, 22, 34, ${Math.min(1, boxAlpha * 1.05).toFixed(3)})`);
          ctx.fillStyle = grad;
          ctx.strokeStyle = `rgba(165, 224, 240, ${(boxAlpha * 0.62).toFixed(3)})`;
          ctx.lineWidth = strokeW;
          ctx.beginPath();
          ctx.roundRect(bx, by, bw, bh, vnRadius);
          ctx.fill();
          ctx.stroke();
        }
      } else if (style === "rpg") {
        bx = width * 0.03; bw = width * 0.94; bh = height * Math.max(0.18, Math.min(0.36, 0.25 * boxScale)); by = height - bh - height * 0.04;
        const sidePad = Math.min(width * 0.46, width * (0.04 + (portrait ? 0.28 : 0.21) * avatarScale));
        padL = hasLeft ? sidePad : fontPx * 1.2;
        padR = hasRight ? sidePad : fontPx * 1.2;
        if (boxAlpha > 0) {
          ctx.fillStyle = `rgba(20, 15, 11, ${boxAlpha.toFixed(3)})`;
          ctx.strokeStyle = `rgba(217, 173, 98, ${(boxAlpha * 0.62).toFixed(3)})`;
          ctx.lineWidth = strokeW;
          ctx.beginPath();
          ctx.roundRect(bx, by, bw, bh, rpgRadius);
          ctx.fill();
          ctx.stroke();
        }
      } else {
        bx = 0; bw = width; bh = height * Math.max(0.18, Math.min(0.36, 0.25 * boxScale)); by = height - bh;
        const sidePad = Math.min(width * 0.46, width * (0.03 + (portrait ? 0.31 : 0.23) * avatarScale));
        padL = hasLeft ? sidePad : width * 0.04;
        padR = hasRight ? sidePad : width * 0.04;
        if (boxAlpha > 0) {
          ctx.fillStyle = `rgba(0, 0, 0, ${boxAlpha.toFixed(3)})`;
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeStyle = `rgba(255, 255, 255, ${(boxAlpha * 0.14).toFixed(3)})`;
          ctx.lineWidth = Math.max(1, width * 0.0008);
          ctx.beginPath();
          ctx.moveTo(0, by);
          ctx.lineTo(width, by);
          ctx.stroke();
        }
      }

      const textX = bx + padL;
      const textMaxW = Math.max(80, bw - padL - padR);
      let cursorY = by + fontPx * 0.8;
      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      for (const {line} of linesToShow) {
        const speakerLabel = style === "vn" ? `【${line.speaker}】` : style === "cinema" ? `${line.speaker}：` : line.speaker;
        ctx.font = `700 ${fontPx}px system-ui, sans-serif`;
        ctx.fillStyle = style === "vn" ? "#fde047" : "#fbbf24";
        ctx.fillText(speakerLabel, textX, cursorY, textMaxW);
        cursorY += fontPx * 1.32;
        ctx.font = `500 ${fontPx}px system-ui, sans-serif`;
        const defaultTextColor = style === "rpg" ? "#f8f1e5" : style === "cinema" ? "#f3f4f6" : "#ffffff";
        const bodyX = style === "cinema" ? textX + fontPx * 1.3 : textX;
        const bodyW = Math.max(60, textMaxW - (bodyX - textX));
        const rowH = fontPx * 1.38;
        for (const row of wrapTimedLines(ctx, line, bodyW)) {
          let x = bodyX;
          for (const piece of row) {
            const pw = piece.width ?? ctx.measureText(piece.text).width;
            const spoken = Number.isFinite(piece.start) && piece.start <= time;
            const current = spoken && Number.isFinite(piece.end) && time < piece.end + 0.08;
            if (current && !piece.isSpace) {
              ctx.fillStyle = "rgba(142, 230, 207, 0.26)";
              ctx.beginPath();
              ctx.roundRect(x - 2, cursorY - fontPx * 0.06, pw + 4, fontPx * 1.18, 3);
              ctx.fill();
            }
            ctx.fillStyle = spoken ? "#8ee6cf" : defaultTextColor;
            ctx.fillText(piece.text, x, cursorY);
            x += pw;
          }
          cursorY += rowH;
        }
      }
      ctx.restore();
    }

    if (style !== "vn") {
      for (const entry of cast) drawCharSlot(ctx, entry, time, activeLines);
    }
    return true;
  };
  // Dirty vertical band for GPU caption uploads when only the bottom dialogue box renders.
  draw.bandFor = (scene) => {
    if (style === "cinema" || scene?.cast?.length) return null;
    const bh = style === "vn"
      ? height * Math.max(0.16, Math.min(0.34, 0.24 * boxScale))
      : height * Math.max(0.18, Math.min(0.36, 0.25 * boxScale));
    const margin = style === "vn" ? height * 0.03 : height * 0.04;
    const top = Math.max(0, Math.floor(height - bh - margin - 8));
    return {y: top, h: height - top};
  };
  return draw;
}
