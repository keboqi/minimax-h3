import {exportConfig} from "./export_settings.js";
import {fetchMix} from "./mix_audio.js";
import {Muxer, ArrayBufferTarget} from "./mp4-muxer.js";
import {activeSpeech, stageLayers, stageTimeline, stageFrame, showStageStills, paintStage} from "./stage.js";
import {shotNeedsDynamicCompositor, syncStageHyperframe, videoSlotReady} from "./hyperframe_host.js";
import {dialogueRoster, computeStageCast, normalizeDialogueStyle, sampleSpeakerLip, applyLineReaction} from "./dialogue_stage.js";
import {createCaptionPass, createStillPass} from "./export_gpu.js";
import {requireExportGPU} from "./effects_webgpu.js";
import {needsStageEffects, clearEffectPreview, preloadEffectDepths, preloadEffectMasks, preloadEffectNormals, preloadRegionMasks} from "./effects.js";

const SAMPLE_RATE = 48000;

export function frameSize(video) {
  const {width, height} = exportConfig(video);
  return [width, height];
}

// Let app.css and the browser lay out the caption, including CJK line breaks.
// Cache the glyph runs for the whole line. Only the word colors change per frame.
function layoutCaption(host, caption, line) {
  const speaker = document.createElement("strong");
  speaker.textContent = line.speaker + ": ";
  const words = line.words ? [{text: line.words.lead}, ...line.words.items] : [{text: line.text}];
  caption.replaceChildren(speaker, ...words.map(word => {
    const span = document.createElement("span");
    span.className = "word";
    span.textContent = word.text;
    return span;
  }));
  const base = host.getBoundingClientRect(), box = caption.getBoundingClientRect();
  const runs = [], range = document.createRange();
  const segments = new Intl.Segmenter(undefined, {granularity: "grapheme"});
  for (const [i, el] of Array.from(caption.children).entries()) {
    const node = el.firstChild;
    if (!node) continue;
    const font = getComputedStyle(el);
    let run;
    for (const {segment, index} of segments.segment(node.data)) {
      range.setStart(node, index);
      range.setEnd(node, index + segment.length);
      const rect = range.getBoundingClientRect();
      if (!rect.width) continue;
      if (!run || rect.y !== run.top) {
        run = {text: "", word: words[i - 1], top: rect.y, height: rect.height,
          x: rect.x - base.x, y: rect.y - base.y, width: 0,
          font: font.fontWeight + " " + font.fontSize + " " + font.fontFamily};
        runs.push(run);
      }
      run.text += /\s/.test(segment) ? " " : segment;
      run.x = Math.min(run.x, rect.x - base.x);
      run.width = Math.max(run.width, rect.right - base.x - run.x);
    }
  }
  return (ctx, time) => {
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(box.x - base.x, box.y - base.y, box.width, box.height, 8);
    ctx.fillStyle = "rgba(0,0,0,.66)";
    ctx.fill();
    ctx.clip();
    ctx.textBaseline = "middle";
    for (const {word, font, x, y, width, height, text} of runs) {
      const spoken = word?.start <= time;
      if (spoken && time < word.end + 0.08) {
        ctx.fillStyle = "rgba(142,230,207,.25)";
        ctx.beginPath();
        ctx.roundRect(x, y, width, height, 3);
        ctx.fill();
      }
      ctx.font = font;
      ctx.fillStyle = spoken ? "#8ee6cf" : "#fff";
      ctx.fillText(text, x, y + height / 2);
    }
    ctx.restore();
  };
}

function createDialogueExportRenderer({video, tracks, puppets, width, height, fps}) {
  const style = normalizeDialogueStyle(video.subtitle_style);
  const portrait = height > width;
  const scale = (video.subtitle_size || 100) / 100;
  const avatarScale = (video.avatar_size ?? 100) / 100;
  const boxScale = Math.max(0.75, Math.min(1.35, 0.5 + 0.5 * avatarScale));
  const boxAlpha = Math.max(0, Math.min(1, (video.dialogue_opacity ?? 88) / 100));
  const rigs = new Map();
  const Avatar = globalThis.H3PodcastAvatar;
  const dt = 1 / Math.max(1, fps || 30);

  function getRig(entry, sw, sh) {
    if (!Avatar?.HostRigState || !Avatar?.PuppetCanvasRenderer) return null;
    const puppet = puppets.get(entry.avatarId);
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

  // Word-boundary wrapping that preserves per-word timing for karaoke highlighting and
  // still breaks CJK or oversized tokens cleanly without splitting English words mid-word.
  const wrappedTokens = new WeakMap();
  function lineWordTokens(line) {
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
  function splitWrappablePieces(token) {
    const text = token.text || "";
    if (!text) return [];
    // Split into whitespace runs, non-CJK word chunks, and individual CJK characters.
    const parts = text.match(/\s+|[\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]|[^\s\u3000-\u9fff\uf900-\ufaff\uac00-\ud7af]+/g) || [text];
    return parts.map((part) => ({text: part, start: token.start, end: token.end, isSpace: /^\s+$/.test(part)}));
  }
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
        for (const ch of piece.text) {
          const next = chunk + ch;
          if (ctx.measureText(next).width > maxW && chunk) {
            cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false});
            pushRow();
            if (rows.length >= 3) break;
            chunk = ch;
          } else {
            chunk = next;
          }
        }
        if (chunk && rows.length < 3) {
          cur.push({text: chunk, start: piece.start, end: piece.end, isSpace: false});
          curW = ctx.measureText(chunk).width;
        }
      } else {
        cur.push(piece);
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

  return function draw(ctx, time, {cast, activeLines, primaryLine}) {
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
            const pw = ctx.measureText(piece.text).width;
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
}

// Image decoding and GPU pipeline compilation may outlive a cancelled job.
async function abortable(promise, signal) {
  signal.throwIfAborted();
  let cancel;
  const aborted = new Promise((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener("abort", cancel, {once: true});
  });
  try { return await Promise.race([promise, aborted]); }
  finally { signal.removeEventListener("abort", cancel); }
}

function waitForCapacity(encoder, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const done = () => {
      clearTimeout(timer);
      encoder.removeEventListener("dequeue", done);
      signal.removeEventListener("abort", done);
      if (signal.aborted) reject(signal.reason);
      else resolve();
    };
    const timer = setTimeout(() => {
      reject(new Error("Encoder stalled: " + encoder.constructor.name));
      done();
    }, 10000);
    encoder.addEventListener("dequeue", done, {once: true});
    signal.addEventListener("abort", done, {once: true});
  });
}

// Rasterize same-origin HyperFrame HTML/SVG + embedded <video> layers onto an offscreen 2D canvas
// for WebGPU browser export without tainting the canvas.
function drawVideoInRect(ctx, videoEl, rect, width, height, {framed = true} = {}) {
  const vw = videoEl?.videoWidth || 0, vh = videoEl?.videoHeight || 0;
  if (!vw || !vh) return;
  const rx = Number(rect?.x) || 0;
  const ry = Number(rect?.y) || 0;
  const rw = Number(rect?.w) || 100;
  const rh = Number(rect?.h) || 100;
  const dx = (rx / 100) * width;
  const dy = (ry / 100) * height;
  const dw = (rw / 100) * width;
  const dh = (rh / 100) * height;
  if (dw <= 0 || dh <= 0) return;
  const isFull = rw >= 95 && rh >= 95;
  const radius = isFull ? 0 : Math.max(0, Number(rect?.radius) || 0);
  const fit = rect?.fit || "cover";

  let sx = 0, sy = 0, sw = vw, sh = vh;
  let ox = dx, oy = dy, ow = dw, oh = dh;
  const srcRatio = vw / vh, dstRatio = dw / dh;
  if (fit === "contain") {
    if (srcRatio > dstRatio) {
      oh = dw / srcRatio;
      oy = dy + (dh - oh) * 0.5;
    } else {
      ow = dh * srcRatio;
      ox = dx + (dw - ow) * 0.5;
    }
  } else {
    if (srcRatio > dstRatio) {
      sw = vh * dstRatio;
      sx = (vw - sw) * 0.5;
    } else {
      sh = vw / dstRatio;
      sy = (vh - sh) * 0.5;
    }
  }

  ctx.save();
  if (framed && !isFull) {
    ctx.shadowColor = "rgba(0, 0, 0, 0.38)";
    ctx.shadowBlur = 24;
    ctx.shadowOffsetY = 8;
    ctx.fillStyle = "#000";
    ctx.beginPath();
    ctx.roundRect(dx, dy, dw, dh, radius);
    ctx.fill();
    ctx.shadowColor = "transparent";
  }
  ctx.beginPath();
  ctx.roundRect(dx, dy, dw, dh, radius);
  ctx.clip();
  if (fit === "contain") {
    ctx.fillStyle = "#000";
    ctx.fillRect(dx, dy, dw, dh);
  }
  ctx.drawImage(videoEl, sx, sy, sw, sh, ox, oy, ow, oh);
  ctx.restore();

  if (framed && !isFull) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx.lineWidth = Math.max(1, width / 1280);
    ctx.beginPath();
    ctx.roundRect(dx + 0.5, dy + 0.5, dw - 1, dh - 1, radius);
    ctx.stroke();
    ctx.restore();
  }
}

function createDynamicCompositor(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const serializer = new XMLSerializer();
  const scratchImg = new Image();

  // Inside a standalone SVG <foreignObject> image, CSS vw/vh resolve to 0 because there is no browser viewport.
  // Convert vw/vh units to exact px for the export resolution so typography & layout match fullscreen 1:1.
  const resolveViewportUnits = (cssText) => String(cssText || "")
    .replace(/(-?\d+(?:\.\d+)?)vw\b/gi, (_, n) => `${((Number(n) / 100) * width).toFixed(2)}px`)
    .replace(/(-?\d+(?:\.\d+)?)vh\b/gi, (_, n) => `${((Number(n) / 100) * height).toFixed(2)}px`);

  async function drawHyperframeDom(iframe, {transparentStage = false} = {}) {
    const doc = iframe?.contentDocument;
    if (!doc?.documentElement) return;
    const clone = doc.documentElement.cloneNode(true);
    for (const s of clone.querySelectorAll("script")) s.remove();
    for (const styleEl of clone.querySelectorAll("style")) {
      styleEl.textContent = resolveViewportUnits(styleEl.textContent);
    }
    for (const styled of clone.querySelectorAll("[style]")) {
      const val = styled.getAttribute("style");
      if (val && /\d(?:vw|vh)\b/i.test(val)) {
        styled.setAttribute("style", resolveViewportUnits(val));
      }
    }
    const override = doc.createElement("style");
    override.textContent = [
      `html, body { width: ${width}px !important; height: ${height}px !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important; background: transparent !important; }`,
      ".hf-video-wrap { visibility: hidden !important; }",
      transparentStage ? "#stage, [data-composition-id] { background: transparent !important; }" : "",
    ].join("\n");
    (clone.querySelector("head") || clone).appendChild(override);
    const xhtml = serializer.serializeToString(clone);
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`
      + `<foreignObject x="0" y="0" width="100%" height="100%">${xhtml}</foreignObject></svg>`;
    const url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    await new Promise((resolve) => {
      scratchImg.onload = () => resolve();
      scratchImg.onerror = () => resolve();
      scratchImg.src = url;
    });
    if (scratchImg.naturalWidth > 0) {
      ctx.drawImage(scratchImg, 0, 0, width, height);
    }
  }

  return {
    async render(layers, shot) {
      ctx.clearRect(0, 0, width, height);
      const mode = shot?.mode || "image";
      if (mode === "motion" || mode === "hybrid") {
        const iframe = layers.hyperframe;
        const doc = iframe?.contentDocument;
        const stage = doc?.getElementById("stage") || doc?.querySelector("[data-composition-id]");
        const wrap = stage?.querySelector(".hf-video-wrap");
        const hfVideo = wrap?.querySelector("video.hf-video");
        const hasVisibleVideo = Boolean(
          stage?.dataset.hasVideo === "true"
          && wrap
          && wrap.style.display !== "none"
          && hfVideo
          && hfVideo.readyState >= 2
          && hfVideo.videoWidth > 0,
        );
        const rect = shot?.video?.rect || {
          x: parseFloat(wrap?.style.left) || 0,
          y: parseFloat(wrap?.style.top) || 0,
          w: parseFloat(wrap?.style.width) || 100,
          h: parseFloat(wrap?.style.height) || 100,
          radius: parseFloat(wrap?.style.borderRadius) || 0,
          fit: hfVideo?.style.objectFit || "cover",
        };
        const isFullBg = hasVisibleVideo && (wrap.dataset.full === "true" || ((Number(rect.w) || 0) >= 90 && (Number(rect.h) || 0) >= 90));
        if (isFullBg) {
          drawVideoInRect(ctx, hfVideo, rect, width, height, {framed: false});
        }
        await drawHyperframeDom(iframe, {transparentStage: isFullBg});
        if (hasVisibleVideo && !isFullBg) {
          drawVideoInRect(ctx, hfVideo, rect, width, height, {framed: true});
        }
      } else if (videoSlotReady(shot) && layers.videoWrap && !layers.videoWrap.hidden) {
        const stillVideo = layers.videoWrap.querySelector?.("video") || layers.videoWrap._video;
        if (stillVideo && stillVideo.readyState >= 2 && stillVideo.videoWidth > 0) {
          drawVideoInRect(ctx, stillVideo, shot.video.rect, width, height, {framed: true});
        }
      }
      return canvas;
    },
  };
}

function createRenderer({video, result, avatarMap, tracks, puppets, enabled, interaction, signal, fps}, width, height, gpu) {
  const timeline = stageTimeline(video.stills.shots, result.sounds);
  const layers = {...stageLayers(), exportSize: {width, height}};
  const host = document.createElement("div");
  host.className = "video-stage";
  host.setAttribute("aria-hidden", "true");
  host.style.cssText = `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;max-height:none;contain:strict;--caption-scale:${video.subtitle_size / 100}`;
  const caption = document.createElement("p");
  caption.className = "video-caption";
  host.append(...Object.values(layers), caption);
  let captions, dynamicPass, dynamicComp, stills, cachedFrame;
  document.body.append(host);
  const dialogueStyle = normalizeDialogueStyle(video.subtitle_style);
  const useGameDialogue = Boolean(video.subtitles && dialogueStyle !== "classic");
  const drawGameDialogue = useGameDialogue
    ? createDialogueExportRenderer({video, tracks, puppets, width, height, fps})
    : null;
  let previous, lastScene, lastLine, drawCaption, nextWordChange = Infinity;
  async function render(time, timing) {
    gpu.check();
    const frame = stageFrame(timeline, time);
    const {shot, background, fading, index} = frame;
    const dynamic = shotNeedsDynamicCompositor(shot);
    const scene = useGameDialogue
      ? computeStageCast(result.lines, avatarMap, time, dialogueStyle, {portrait: height > width})
      : null;
    const animated = scene?.cast.some(entry => puppets.has(entry.avatarId));
    const line = video.subtitles && !useGameDialogue ? result.lines[activeSpeech(result.lines, time).active] : null;
    const visible = line && line.end + 0.6 > time ? line : null;
    const cacheable = !dynamic && !animated && !fading && !shot.depth_url && (!enabled || (!shot.effects?.length && !shot.effect_layers?.length));
    const held = cacheable && previous?.shot === shot && !previous.fading;
    // A lone subtitle without hosts looks identical during its post-speech hold.
    const dialogueKey = scene && !scene.cast.length && scene.activeLines.length <= 1
      ? scene.primaryLine?.line : scene;
    const changed = useGameDialogue
      ? animated || dialogueKey !== lastScene || time >= nextWordChange
      : visible !== lastLine || time >= nextWordChange;
    lastScene = dialogueKey;
    // A WebGPU swap texture expires on presentation. Retain a VideoFrame for
    // holds so yielding to the encoder cannot turn repeated frames black.
    if (held && !changed && cachedFrame) return new VideoFrame(cachedFrame, timing);
    cachedFrame?.close();
    cachedFrame = null;
    if (changed) {
      nextWordChange = Infinity;
      const wordLines = useGameDialogue
        ? (scene?.activeLines?.length ? scene.activeLines.map(e => e.line) : (scene?.primaryLine ? [scene.primaryLine.line] : []))
        : (visible ? [visible] : []);
      for (const wl of wordLines) {
        for (const word of wl?.words?.items || []) {
          if (word.start > time) nextWordChange = Math.min(nextWordChange, word.start);
          if (word.end + 0.08 > time) nextWordChange = Math.min(nextWordChange, word.end + 0.08);
        }
      }
    }

    if (previous?.shot !== shot || previous.background !== background) {
      const assets = showStageStills(layers, frame).map(image => image.decode().catch(() => {}));
      const shots = fading ? [background, shot] : [shot];
      if (enabled || shot.depth_url || background.depth_url) assets.push(preloadEffectMasks(shots), preloadRegionMasks(shots.flatMap(s => s.regions || [])),
        preloadEffectDepths(shots), preloadEffectNormals(shots));
      if (timeline[index + 1]?.url && previous?.index !== index) {
        new Image().src = timeline[index + 1].url;
      }
      await abortable(Promise.all(assets), signal);
    }
    previous = frame;
    const showDialogue = scene && (scene.cast.length || scene.primaryLine);
    if ((showDialogue || visible) && !captions) captions = await createCaptionPass(gpu, width, height);
    if (dynamic && !dynamicPass) {
      dynamicPass = await createCaptionPass(gpu, width, height);
      dynamicComp = createDynamicCompositor(width, height);
    }
    if (!stills) stills = await createStillPass(gpu, width, height);
    // Prepare async HyperFrame & <video> layers BEFORE painting WebGPU so no await
    // occurs between paintStage() and VideoFrame creation (swap-chain textures expire on yield!).
    let dynCanvas = null;
    if (dynamic) {
      await abortable(syncStageHyperframe(layers, frame, {playing: false, exact: true, settle: false}), signal);
      dynCanvas = await abortable(dynamicComp.render(layers, shot), signal);
    }
    signal.throwIfAborted();
    let backend;
    const stageInter = enabled ? {...(interaction || {}), skipHyperframeSync: true} : {skipHyperframeSync: true};
    paintStage(layers, frame, enabled, value => { backend = value; }, stageInter);
    let surface;
    if (shot.mode === "motion" || backend === null) {
      surface = stills.draw(shot.mode === "motion" ? {back: null, front: null} : layers, shot.mode === "motion" ? false : fading);
    } else if (backend === "WebGPU") {
      surface = host.querySelector(".still-effects-gpu");
    }
    if (!surface || surface.width !== width || surface.height !== height) {
      throw new Error("WebGPU export surface unavailable.");
    }
    if (dynCanvas) {
      dynamicPass.composite(surface, dynCanvas);
    }
    if (useGameDialogue) {
      if (showDialogue) captions.draw(surface, changed ? ctx => drawGameDialogue(ctx, time, scene) : null);
    } else {
      if (visible !== lastLine) {
        lastLine = visible;
        drawCaption = visible && layoutCaption(host, caption, visible);
      }
      if (visible) captions.draw(surface, changed ? ctx => drawCaption(ctx, time) : null);
    }
    const output = new VideoFrame(surface, timing);
    if (cacheable) cachedFrame = output.clone();
    return output;
  }
  return {render, close() {
    cachedFrame?.close();
    captions?.close();
    dynamicPass?.close();
    stills?.close();
    clearEffectPreview(layers.overlay);
    host.remove();
  }};
}

async function loadAudio(url, signal, status) {
  const bytes = await fetchMix(url, signal, status);
  status?.("Preparing WebGPU…");
  const decoder = new OfflineAudioContext(2, 1, SAMPLE_RATE);
  return decoder.decodeAudioData(bytes);
}

export async function renderMP4(options) {
  const {video, audioUrl, signal, onProgress} = options;
  signal.throwIfAborted();
  if (!globalThis.VideoEncoder || !globalThis.AudioEncoder) {
    throw new Error("WebCodecs requires a supported browser on localhost or HTTPS.");
  }
  const {width, height, bitrate, codec, latencyMode, fps, audioBitrate} = exportConfig(video, options.settings);
  const micros = frame => Math.round(frame * 1e6 / fps);
  const config = {codec, width, height, framerate: fps, bitrate, latencyMode, avc: {format: "avc"}};
  if (!(await VideoEncoder.isConfigSupported(config)).supported) {
    throw new Error(`H.264 at ${width} × ${height}, ${fps} fps is unavailable. Try a lower resolution or frame rate.`);
  }
  const [audio, gpu] = await abortable(Promise.all([
    loadAudio(audioUrl, signal, options.onStatus), requireExportGPU(needsStageEffects(video.stills.shots, options.enabled)), document.fonts.ready,
  ]), signal);
  const channels = audio.numberOfChannels;
  const aac = {codec: "mp4a.40.2", numberOfChannels: channels, sampleRate: SAMPLE_RATE, bitrate: channels === 1 ? 160000 : audioBitrate};
  if (!(await AudioEncoder.isConfigSupported(aac)).supported) {
    aac.bitrate = 160000;
    if (!(await AudioEncoder.isConfigSupported(aac)).supported) throw new Error("AAC encoding unavailable.");
  }
  signal.throwIfAborted();
  const dialogueStyle = normalizeDialogueStyle(video.subtitle_style);
  let tracks = null, avatarMap;
  const puppets = new Map();
  if (video.subtitles && dialogueStyle !== "classic") {
    const roster = dialogueRoster(options.result.lines, options.speakers);
    avatarMap = roster.avatarMap;
    const uniqueIds = roster.ids;
    const loaders = [];
    if (globalThis.H3PodcastAvatar && uniqueIds.size) {
      const useSmall = width < 1920;
      for (const id of uniqueIds) {
        loaders.push(globalThis.H3PodcastAvatar.loadPuppet(id, "/soundstage/api", useSmall).then(async p => {
          if (!p) return;
          await p.ensureExpressions?.();
          puppets.set(id, p);
        }).catch(() => {}));
      }
    }
    if (options.projectName && uniqueIds.size) {
      const qs = options.mixVersion ? `&v=${encodeURIComponent(options.mixVersion)}` : "";
      loaders.push(fetch(`/soundstage/api/avatar-tracks?name=${encodeURIComponent(options.projectName)}${qs}`, {signal})
        .then(r => r.ok ? r.json() : null).then(d => { tracks = d; }).catch(() => {}));
    }
    if (loaders.length) await abortable(Promise.all(loaders), signal);
  }

  signal.throwIfAborted();
  const target = new ArrayBufferTarget();
  const mux = new Muxer({target, fastStart: "in-memory", firstTimestampBehavior: "offset",
    video: {codec: "avc", width, height, frameRate: fps},
    audio: {codec: "aac", numberOfChannels: channels, sampleRate: SAMPLE_RATE}});
  let failure;
  const error = e => { failure ??= e; };
  const output = add => (chunk, meta) => {
    try { add.call(mux, chunk, meta); } catch (e) { error(e); }
  };
  const picture = new VideoEncoder({output: output(mux.addVideoChunk), error});
  const sound = new AudioEncoder({output: output(mux.addAudioChunk), error});

  let renderer;
  try {
    picture.configure(config);
    sound.configure(aac);
    renderer = createRenderer({...options, avatarMap, tracks, puppets, fps}, width, height, gpu);
    const count = Math.ceil(audio.length * fps / SAMPLE_RATE);
    const pcm = new Float32Array(1024 * channels);
    const planes = Array.from({length: channels}, (_, c) => pcm.subarray(c * 1024, (c + 1) * 1024));
    let lastProgress = -1, offset = 0, lastYield = performance.now();
    // Both tracks advance on the mix's sample clock. Limit queued surfaces and
    // yield to input without waiting for playback, display refresh or timers per frame.
    for (let i = 0; i < count; i++) {
      signal.throwIfAborted();
      if (failure) throw failure;
      while (offset < Math.min(audio.length, (i + 1) * SAMPLE_RATE / fps)) {
        const n = Math.min(1024, audio.length - offset);
        // Only the final partial packet needs a different planar stride.
        for (let c = 0; c < channels; c++) {
          audio.copyFromChannel(n === 1024 ? planes[c] : pcm.subarray(c * n, (c + 1) * n), c, offset);
        }
        const data = new AudioData({format: "f32-planar", sampleRate: SAMPLE_RATE, numberOfChannels: channels,
          numberOfFrames: n, timestamp: Math.round(offset * 1e6 / SAMPLE_RATE), data: n === 1024 ? pcm : pcm.subarray(0, n * channels)});
        try { sound.encode(data); } finally { data.close(); }
        offset += n;
      }
      const frame = await renderer.render(i / fps, {timestamp: micros(i), duration: micros(i + 1) - micros(i)});
      try { picture.encode(frame, {keyFrame: i % (fps * 2) === 0}); } finally { frame.close(); }
      if (picture.encodeQueueSize >= 8) await waitForCapacity(picture, signal);
      if (sound.encodeQueueSize >= 32) await waitForCapacity(sound, signal);
      if (performance.now() - lastYield > 50) {
        await new Promise(resolve => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
      const progress = Math.floor((i + 1) * 100 / count);
      if (progress !== lastProgress) onProgress?.(progress);
      lastProgress = progress;
    }
    await abortable(Promise.all([picture.flush(), sound.flush()]), signal);
    if (failure) throw failure;
    signal.throwIfAborted();
    gpu.check();
    mux.finalize();
    return new Blob([target.buffer], {type: "video/mp4"});
  } finally {
    if (picture.state !== "closed") picture.close();
    if (sound.state !== "closed") sound.close();
    renderer?.close();
  }
}
