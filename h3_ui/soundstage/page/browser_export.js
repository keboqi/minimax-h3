import {createExportVideoReader, createExportProfile} from "./export_video.js";
import {exportConfig} from "./export_settings.js";
import {fetchMix} from "./mix_audio.js";
import {Muxer, StreamTarget, FileSystemWritableFileStreamTarget} from "./mp4-muxer.js";
import {stageLayers, stageTimeline, stageFrame, showStageStills, paintStage} from "./stage.js";
import {model3dSlotReady, shotNeedsDynamicCompositor, syncStageHyperframe, videoSlotReady} from "./hyperframe_host.js";
import {
  dialogueRoster,
  normalizeDialogueStyle,
  resolveDialogueFrame,
  styleUsesAvatars,
} from "./dialogue_stage.js";
import {buildTranslatedLines} from "./subtitle_renderer.js";
import {createDialogueExportRenderer, nextSubtitleWordChange} from "./dialogue_export.js";
import {createCaptionPass, createStillPass} from "./export_gpu.js";
import {requireExportGPU} from "./effects_webgpu.js";
import {needsStageEffects, clearEffectPreview, preloadShotAssets} from "./effects.js";

const SAMPLE_RATE = 48000;

export function frameSize(video) {
  const {width, height} = exportConfig(video);
  return [width, height];
}

// Image decoding and GPU pipeline compilation may outlive a cancelled job.
async function abortable(promise, signal) {
  if (!signal) return promise;
  signal.throwIfAborted();
  let cancel;
  const aborted = new Promise((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener("abort", cancel, {once: true});
  });
  try { return await Promise.race([promise, aborted]); }
  finally { signal.removeEventListener("abort", cancel); }
}

export function waitForCapacity(encoder, signal = null, timeoutMs = 10000) {
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const done = () => {
      clearTimeout(timer);
      encoder.removeEventListener("dequeue", done);
      signal?.removeEventListener("abort", done);
      if (signal?.aborted) reject(signal.reason);
      else resolve();
    };
    const timer = setTimeout(() => {
      reject(new Error("Encoder stalled: " + encoder.constructor.name));
      done();
    }, timeoutMs);
    encoder.addEventListener("dequeue", done, {once: true});
    signal?.addEventListener("abort", done, {once: true});
  });
}

// Rasterize same-origin HyperFrame HTML/SVG + embedded <video> layers onto an offscreen 2D canvas
// for WebGPU browser export without tainting the canvas.
function drawVideoInRect(ctx, videoEl, rect, width, height, {framed = true} = {}) {
  const vw = videoEl?.videoWidth || videoEl?.displayWidth, vh = videoEl?.videoHeight || videoEl?.displayHeight;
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
  if (videoEl.draw) videoEl.draw(ctx, sx, sy, sw, sh, ox, oy, ow, oh);
  else ctx.drawImage(videoEl, sx, sy, sw, sh, ox, oy, ow, oh);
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

function drawModel3dInRect(ctx, canvasEl, rect, width, height, {framed = true, transparentBg = true} = {}) {
  const cw = canvasEl?.width || 0, ch = canvasEl?.height || 0;
  if (!cw || !ch) return;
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
  const showFrame = framed && !isFull && !transparentBg;

  ctx.save();
  if (showFrame) {
    ctx.shadowColor = "rgba(0, 0, 0, 0.38)";
    ctx.shadowBlur = 24;
    ctx.shadowOffsetY = 8;
    ctx.fillStyle = "rgba(10, 16, 26, 0.9)";
    ctx.beginPath();
    ctx.roundRect(dx, dy, dw, dh, radius);
    ctx.fill();
    ctx.shadowColor = "transparent";
  }
  ctx.beginPath();
  ctx.roundRect(dx, dy, dw, dh, radius);
  ctx.clip();
  ctx.drawImage(canvasEl, 0, 0, cw, ch, dx, dy, dw, dh);
  ctx.restore();

  if (showFrame) {
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
    ctx.lineWidth = Math.max(1, width / 1280);
    ctx.beginPath();
    ctx.roundRect(dx + 0.5, dy + 0.5, dw - 1, dh - 1, radius);
    ctx.stroke();
    ctx.restore();
  }
}

export function createDynamicCompositor(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const hfCacheCanvas = document.createElement("canvas");
  hfCacheCanvas.width = width;
  hfCacheCanvas.height = height;
  const hfCacheCtx = hfCacheCanvas.getContext("2d");
  const serializer = new XMLSerializer();
  const scratchImg = new Image();
  let snapshot;
  let lastSample = null;
  let lastHfShotKey = "";
  let lastHfDomKey = "";
  let hasHfCache = false;
  let lastRenderedSig = "";

  // Inside a standalone SVG <foreignObject> image, CSS vw/vh resolve to 0 because there is no browser viewport.
  // Convert vw/vh units to exact px for the export resolution so typography & layout match fullscreen 1:1.
  const resolveViewportUnits = (cssText) => String(cssText || "")
    .replace(/(-?\d+(?:\.\d+)?)vw\b/gi, (_, n) => `${((Number(n) / 100) * width).toFixed(2)}px`)
    .replace(/(-?\d+(?:\.\d+)?)vh\b/gi, (_, n) => `${((Number(n) / 100) * height).toFixed(2)}px`);

  // Keep the sanitized tree across seeks. Templates mostly animate style
  // attributes and text. Structural edits require a fresh source-to-clone map.
  function captureTree(doc, transparentStage) {
    snapshot?.observer.disconnect();
    const clone = doc.documentElement.cloneNode(true);
    const copies = new WeakMap([[doc.documentElement, clone]]);
    const originals = doc.documentElement.querySelectorAll("*");
    clone.querySelectorAll("*").forEach((el, i) => copies.set(originals[i], el));
    for (const s of clone.querySelectorAll("script")) s.remove();
    const styleEls = clone.querySelectorAll("style");
    for (const el of styleEls) el.textContent = resolveViewportUnits(el.textContent);
    for (const styled of clone.querySelectorAll("[style]")) {
      const val = styled.getAttribute("style");
      if (val && /\d(?:vw|vh)\b/i.test(val)) {
        styled.setAttribute("style", resolveViewportUnits(val));
      }
    }
    const override = doc.createElement("style");
    override.textContent = [
      `html, body { width: ${width}px !important; height: ${height}px !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important; background: transparent !important; }`,
      ".hf-video-wrap, .hf-model3d-wrap { visibility: hidden !important; }",
      transparentStage ? "#stage, [data-composition-id] { background: transparent !important; }" : "",
    ].join("\n");
    (clone.querySelector("head") || clone).appendChild(override);
    const changes = [];
    const observer = new MutationObserver(records => changes.push(...records));
    observer.observe(doc, {attributes: true, characterData: true, childList: true, subtree: true});
    snapshot = {doc, transparentStage, copies, clone, changes, observer};
    return clone;
  }

  function updateTree(doc, transparentStage) {
    if (snapshot?.doc !== doc || snapshot.transparentStage !== transparentStage) {
      return captureTree(doc, transparentStage);
    }
    const {copies, clone, changes, observer} = snapshot;
    changes.push(...observer.takeRecords());
    let dirty = false;
    for (const record of changes) {
      const {target, attributeName: name} = record;
      const copy = copies.get(target);
      if (!copy || record.attributeNamespace) return captureTree(doc, transparentStage);
      if (record.type === "attributes") {
        let value = target.getAttribute(name);
        if (name === "style" && value) value = resolveViewportUnits(value);
        if (value === copy.getAttribute(name)) continue;
        if (value == null) copy.removeAttribute(name);
        else copy.setAttribute(name, value);
      } else if (record.type === "childList" && !target.childElementCount && !copy.childElementCount
                 && target.childNodes.length <= 1 && target.firstChild?.nodeType === 3) {
        const value = target.localName === "style" ? resolveViewportUnits(target.textContent) : target.textContent;
        if (value === copy.textContent) continue;
        copy.textContent = value;
      } else {
        return captureTree(doc, transparentStage);
      }
      dirty = true;
    }
    changes.length = 0;
    return dirty ? clone : null;
  }

  async function drawHyperframeDom(iframe, {transparentStage = false, shotKey = ""} = {}) {
    const doc = iframe?.contentDocument;
    if (!doc?.documentElement) return false;
    const modeKey = `${shotKey}|${transparentStage ? 1 : 0}`;
    const updated = updateTree(doc, transparentStage);
    if (!updated && hasHfCache && modeKey === lastHfShotKey) return false;
    const clone = updated || snapshot.clone;
    const xhtml = serializer.serializeToString(clone);
    const domKey = `${modeKey}|${xhtml.length}|${xhtml}`;
    if (hasHfCache && domKey === lastHfDomKey) {
      lastHfShotKey = modeKey;
      return false;
    }
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`
      + `<foreignObject x="0" y="0" width="100%" height="100%">${xhtml}</foreignObject></svg>`;
    const url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
    await new Promise((resolve) => {
      scratchImg.onload = () => resolve();
      scratchImg.onerror = () => resolve();
      scratchImg.src = url;
    });
    if (scratchImg.naturalWidth > 0) {
      hfCacheCtx.clearRect(0, 0, width, height);
      hfCacheCtx.drawImage(scratchImg, 0, 0, width, height);
      lastHfShotKey = modeKey;
      lastHfDomKey = domKey;
      hasHfCache = true;
      return true;
    }
    return false;
  }

  return {
    close() { snapshot?.observer.disconnect(); },
    async render(layers, shot) {
      const sample = layers.exportReader?.sample;
      const box = shot?.video?.rect;
      const nativeSize = sample && layers.exportReader.opaque && !sample.rotation
        && sample.displayWidth === width && sample.displayHeight === height
        && !Number(box?.x) && !Number(box?.y) && Number(box?.w) === 100 && Number(box?.h) === 100;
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
          && wrap.style.visibility !== "hidden"
          && (sample || (hfVideo?.readyState >= 2 && hfVideo.videoWidth > 0)),
        );
        const rect = shot?.video?.rect || {
          x: parseFloat(wrap?.style.left) || 0,
          y: parseFloat(wrap?.style.top) || 0,
          w: parseFloat(wrap?.style.width) || 100,
          h: parseFloat(wrap?.style.height) || 100,
          radius: parseFloat(wrap?.style.borderRadius) || 0,
          fit: hfVideo?.style.objectFit || "cover",
        };
        const m3dWrap = stage?.querySelector(".hf-model3d-wrap");
        const hfModel3dCanvas = m3dWrap?.querySelector("canvas.hf-model3d-canvas");
        const hasVisibleModel3d = Boolean(
          stage?.dataset.hasModel3d === "true"
          && m3dWrap
          && m3dWrap.style.display !== "none"
          && m3dWrap.style.visibility !== "hidden"
          && Number(m3dWrap.style.opacity || "1") > 0.01
          && hfModel3dCanvas
          && hfModel3dCanvas.width > 0,
        );
        const m3dRect = shot?.model3d?.rect || {
          x: parseFloat(m3dWrap?.style.left) || 50,
          y: parseFloat(m3dWrap?.style.top) || 10,
          w: parseFloat(m3dWrap?.style.width) || 46,
          h: parseFloat(m3dWrap?.style.height) || 54,
          radius: parseFloat(m3dWrap?.style.borderRadius) || 14,
        };
        const m3dTransparent = m3dWrap?.dataset.transparent !== "false";
        const isFullBg = hasVisibleVideo && (wrap.dataset.full === "true" || ((Number(rect.w) || 0) >= 90 && (Number(rect.h) || 0) >= 90));
        const shotKey = `${shot?.shot_id || shot?.index || ""}:${shot?.hyperframe_url || ""}`;
        const domChanged = await drawHyperframeDom(iframe, {transparentStage: isFullBg, shotKey});
        const sig = `${shotKey}|${isFullBg ? 1 : 0}|${hasVisibleVideo ? 1 : 0}|${hasVisibleModel3d ? 1 : 0}`;
        if (isFullBg && nativeSize && !hasVisibleModel3d) {
          const changed = domChanged || sig !== lastRenderedSig;
          lastRenderedSig = sig;
          return {video: sample, canvas: hfCacheCanvas, changed, hasVideo: true};
        }
        if (!hasVisibleVideo && !hasVisibleModel3d && !domChanged && hasHfCache && sig === lastRenderedSig) {
          return {canvas, changed: false, hasVideo: false};
        }
        ctx.clearRect(0, 0, width, height);
        if (isFullBg) {
          drawVideoInRect(ctx, sample || hfVideo, rect, width, height, {framed: false});
        }
        if (hasHfCache) {
          ctx.drawImage(hfCacheCanvas, 0, 0, width, height);
        }
        if (hasVisibleVideo && !isFullBg) {
          drawVideoInRect(ctx, sample || hfVideo, rect, width, height, {framed: true});
        }
        if (hasVisibleModel3d) {
          drawModel3dInRect(ctx, hfModel3dCanvas, m3dRect, width, height, {framed: true, transparentBg: m3dTransparent});
        }
        lastRenderedSig = sig;
        return {canvas, changed: true, hasVideo: hasVisibleVideo || hasVisibleModel3d};
      }
      const visible = videoSlotReady(shot) && layers.videoWrap && !layers.videoWrap.hidden;
      const m3dVisible = model3dSlotReady(shot) && layers.model3dWrap && !layers.model3dWrap.hidden;
      if (visible && nativeSize && !m3dVisible) {
        lastRenderedSig = "";
        return {video: sample, changed: true, hasVideo: true};
      }
      // Repeated source frame (for instance 24 fps into 60 fps).
      if (visible && !m3dVisible && sample && sample === lastSample && lastRenderedSig === shot) {
        return {canvas, changed: false, hasVideo: true};
      }
      lastSample = sample;
      lastRenderedSig = (visible && !m3dVisible) ? shot : "";
      ctx.clearRect(0, 0, width, height);
      let hasVideo = false;
      if (visible) {
        const stillVideo = layers.videoWrap.querySelector?.("video") || layers.videoWrap._video;
        if (sample || (stillVideo?.readyState >= 2 && stillVideo.videoWidth > 0)) {
          drawVideoInRect(ctx, sample || stillVideo, shot.video.rect, width, height, {framed: true});
          hasVideo = true;
        }
      }
      if (m3dVisible) {
        const stillM3dCanvas = layers.model3dWrap.querySelector?.("canvas") || layers.model3dWrap._canvas;
        if (stillM3dCanvas?.width > 0) {
          drawModel3dInRect(ctx, stillM3dCanvas, shot.model3d.rect, width, height, {
            framed: true,
            transparentBg: shot.model3d?.motion?.transparent_bg !== false,
          });
          hasVideo = true;
        }
      }
      return {canvas, changed: true, hasVideo};
    },
  };
}

export function shotIsStatic(shot, enabled = true, focusOn = true) {
  if (!shot) return false;
  if (enabled && (shot.effects?.length || shot.effect_layers?.length)) return false;
  if (shot.depth_url && focusOn && (shot.depth_meta?.focus_z || (shot.focus_cues?.length ?? 0) > 1)) return false;
  return true;
}

export function createLookaheadPrefetcher(timeline, enabled = true) {
  const inflight = new Map();
  const MAX_PREFETCH = 4;
  return function prefetchFrom(index) {
    for (let offset = 1; offset <= 2; offset++) {
      const next = timeline[index + offset];
      if (!next) break;
      const key = next.index ?? (index + offset);
      if (inflight.has(key)) continue;
      let img = null;
      if (next.url) {
        img = new Image();
        img.src = next.url;
        img.decode().catch(() => {});
      }
      if (enabled || next.depth_url) {
        preloadShotAssets([next]).catch(() => {});
      }
      inflight.set(key, img);
      while (inflight.size > MAX_PREFETCH) {
        inflight.delete(inflight.keys().next().value);
      }
    }
  };
}

export function createStageExportRenderer({
  shots,
  sounds = [],
  lines = [],
  dialogue = null,
  avatarMap = null,
  tracks = null,
  puppets = null,
  drawSubtitles: externalDrawSubtitles = null,
  enabled = true,
  interaction = null,
  signal = null,
  fps = 30,
  profile = null,
  layers: providedLayers = null,
  host: providedHost = null,
}, width, height, gpu) {
  const timeline = stageTimeline(shots, sounds);
  const prefetch = createLookaheadPrefetcher(timeline, enabled);
  const focusOn = interaction?.focus !== false;
  const ownsHost = !providedHost;
  const layers = providedLayers
    ? {...providedLayers, exportSize: {width, height}}
    : {...stageLayers(), exportSize: {width, height}};
  let host = providedHost;
  if (!host) {
    host = document.createElement("div");
    host.className = "video-stage";
    host.setAttribute("aria-hidden", "true");
    host.style.cssText = `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;max-height:none;contain:strict`;
    host.append(...Object.values(layers));
    document.body.append(host);
  }
  layers.exportReader = createExportVideoReader();
  let captions, dynamicPass, dynamicComp, stills, cachedFrame;
  // Kick off prefetch for the opening shots immediately while GPU/encoders configure.
  prefetch(-1);
  const dialogueStyle = normalizeDialogueStyle(dialogue?.subtitle_style);
  const useUnifiedSubtitles = Boolean(externalDrawSubtitles || dialogue?.subtitles);
  const drawSubtitles = externalDrawSubtitles || (useUnifiedSubtitles
    ? createDialogueExportRenderer({video: dialogue, tracks, puppets, width, height, fps})
    : null);
  let previous, lastScene = Symbol("init"), nextWordChange = Infinity;
  async function render(time, timing) {
    gpu.check();
    const frame = stageFrame(timeline, time);
    const {shot, background, fading, index} = frame;
    const dynamic = shotNeedsDynamicCompositor(shot);
    const scene = useUnifiedSubtitles
      ? resolveDialogueFrame(lines, avatarMap, time, dialogueStyle, {portrait: height > width, sounds, avatarHold: dialogue?.avatar_hold})
      : null;
    const animated = Boolean(puppets && scene?.cast.some(entry => puppets.has(entry.avatarId)));
    const baseStatic = !animated && !fading && shotIsStatic(shot, enabled, focusOn);
    const cacheable = !dynamic && baseStatic;
    const held = cacheable && previous?.shot === shot && !previous.fading;
    const sfxKey = scene?.sfx?.length ? scene.sfx.join("|") : "";
    // A lone subtitle without hosts looks identical during its post-speech hold.
    const dialogueKey = scene && !scene.cast.length && scene.activeLines.length <= 1
      ? (sfxKey ? `${scene.primaryLine?.index ?? -1}:${sfxKey}` : (scene.primaryLine?.line ?? null))
      : scene;
    const changed = useUnifiedSubtitles
      ? animated || dialogueKey !== lastScene || time >= nextWordChange
      : false;
    lastScene = dialogueKey;
    // A WebGPU swap texture expires on presentation. Retain a VideoFrame for
    // holds so yielding to the encoder cannot turn repeated frames black.
    if (held && !changed && cachedFrame) return new VideoFrame(cachedFrame, timing);

    const shotSwitched = previous?.shot !== shot || previous.background !== background;
    if (shotSwitched) {
      if (previous?.index !== index) layers.exportReader.prepare(timeline, index);
      const assets = showStageStills(layers, frame).map(image => image.decode().catch(() => {}));
      const activeShots = fading ? [background, shot] : [shot];
      if (enabled || shot.depth_url || background?.depth_url) assets.push(preloadShotAssets(activeShots));
      if (previous?.index !== index) prefetch(index);
      await abortable(Promise.all(assets), signal);
    }
    const showDialogue = Boolean(scene && (scene.cast.length || scene.primaryLine || scene.sfx?.length));
    if (showDialogue && !captions) captions = await createCaptionPass(gpu, width, height);
    if (dynamic && !dynamicPass) {
      dynamicPass = await createCaptionPass(gpu, width, height);
      dynamicComp = createDynamicCompositor(width, height);
    }
    if (!stills) stills = await createStillPass(gpu, width, height);
    // Prepare async HyperFrame & <video> layers BEFORE painting WebGPU so no await
    // occurs between paintStage() and VideoFrame creation (swap-chain textures expire on yield!).
    let dyn = null;
    if (dynamic) {
      profile?.mark("render");
      await abortable(syncStageHyperframe(layers, frame, {playing: false, exact: true, settle: false}), signal);
      profile?.mark("videoSync");
      dyn = await abortable(dynamicComp.render(layers, shot), signal);
      profile?.mark("composite");
      // Reuse settled HyperFrame video frames without re-compositing or re-uploading GPU textures.
      if (!dyn.changed && !dyn.hasVideo && !changed && !shotSwitched && !previous?.fading && cachedFrame
          && (shot.mode === "motion" || baseStatic)) {
        previous = frame;
        return new VideoFrame(cachedFrame, timing);
      }
    }
    cachedFrame?.close();
    cachedFrame = null;
    if (changed) {
      const wordLines = scene?.activeLines?.length
        ? scene.activeLines.map(e => e.line)
        : (scene?.primaryLine ? [scene.primaryLine.line] : []);
      nextWordChange = nextSubtitleWordChange(wordLines, time, {style: dialogueStyle, sounds});
    }
    previous = frame;
    signal?.throwIfAborted();
    let backend;
    const stageInter = enabled ? {...(interaction || {}), skipHyperframeSync: true} : {skipHyperframeSync: true};
    if (!dyn?.video) paintStage(layers, frame, enabled, value => { backend = value; }, stageInter);
    let surface;
    if (dyn?.video) {
      surface = stills.video(dyn.video);
    } else if (shot.mode === "motion" || backend === null) {
      surface = stills.draw(shot.mode === "motion" ? {back: null, front: null} : layers, shot.mode === "motion" ? false : fading);
    } else if (backend === "WebGPU") {
      surface = host.querySelector(".still-effects-gpu");
    }
    if (!surface || surface.width !== width || surface.height !== height) {
      throw new Error("WebGPU export surface unavailable.");
    }
    if (dyn?.canvas) {
      dynamicPass.composite(surface, dyn.canvas, dyn.changed);
    }
    if (showDialogue) {
      captions.draw(surface, changed ? ctx => drawSubtitles(ctx, time, scene) : null, drawSubtitles.bandFor?.(scene) ?? null);
    }
    const output = new VideoFrame(surface, timing);
    const canRetainDynamic = dynamic && !dyn?.hasVideo && !animated && (shot.mode === "motion" || baseStatic);
    if (cacheable || canRetainDynamic) cachedFrame = output.clone();
    return output;
  }
  return {render, close() {
    cachedFrame?.close();
    captions?.close();
    dynamicComp?.close();
    layers.exportReader.close();
    dynamicPass?.close();
    stills?.close();
    clearEffectPreview(layers.overlay);
    if (ownsHost) host.remove();
  }};
}

const MUX_CHUNK_BYTES = 4 * 1024 * 1024;
const OPFS_TEMP_PREFIX = "ss-export-";
const MP3_BITRATES_V1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0];
const MP3_BITRATES_V2_L3 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0];
const MP3_RATES = {
  3: [44100, 48000, 32000], // MPEG 1
  2: [22050, 24000, 16000], // MPEG 2
  0: [11025, 12000, 8000],  // MPEG 2.5
};

/** Fixed-block random-access StreamTarget avoiding contiguous multi-GB ArrayBuffer reallocation spikes. */
export function createChunkedStreamTarget(chunkSize = MUX_CHUNK_BYTES) {
  const blockSize = Math.max(4096, Math.floor(chunkSize));
  const blocks = [];
  let totalLength = 0;

  const writeAt = (data, position) => {
    let srcOff = 0;
    let dstPos = position;
    while (srcOff < data.byteLength) {
      const blockIndex = Math.floor(dstPos / blockSize);
      const blockOffset = dstPos - blockIndex * blockSize;
      while (blocks.length <= blockIndex) blocks.push(new Uint8Array(blockSize));
      const take = Math.min(data.byteLength - srcOff, blockSize - blockOffset);
      blocks[blockIndex].set(data.subarray(srcOff, srcOff + take), blockOffset);
      srcOff += take;
      dstPos += take;
    }
    if (dstPos > totalLength) totalLength = dstPos;
  };

  const target = new StreamTarget({
    chunked: true,
    chunkSize: blockSize,
    onData: (data, position) => writeAt(data, position),
  });

  return {
    target,
    get byteLength() { return totalLength; },
    toParts() {
      if (!totalLength) return [];
      const fullCount = Math.floor(totalLength / blockSize);
      const rem = totalLength - fullCount * blockSize;
      const parts = blocks.slice(0, fullCount);
      if (rem > 0 && blocks[fullCount]) parts.push(blocks[fullCount].subarray(0, rem));
      return parts;
    },
    toBlob(type = "video/mp4") {
      return new Blob(this.toParts(), {type});
    },
    release() {
      blocks.length = 0;
      totalLength = 0;
    },
  };
}

/**
 * Open the lowest-RAM MP4 mux destination available:
 * 1) caller-supplied FileSystemWritableFileStream (e.g. showSaveFilePicker),
 * 2) Origin Private File System (OPFS) disk-backed temp file returning a zero-copy File,
 * 3) chunked StreamTarget fallback writing fixed 4 MiB blocks.
 */
export async function openExportMuxTarget({
  fileStream = null,
  storage = globalThis.navigator?.storage,
  chunkSize = MUX_CHUNK_BYTES,
} = {}) {
  if (fileStream && typeof FileSystemWritableFileStream !== "undefined" && fileStream instanceof FileSystemWritableFileStream) {
    return {
      mode: "fs_writable",
      target: new FileSystemWritableFileStreamTarget(fileStream, {chunkSize}),
      fastStart: "fragmented",
      async finalize() {
        await fileStream.close();
        return null;
      },
      async abort() {
        try { await fileStream.abort?.(); } catch { /* ignore */ }
      },
    };
  }

  if (storage && typeof storage.getDirectory === "function" && typeof FileSystemWritableFileStream !== "undefined") {
    try {
      const root = await storage.getDirectory();
      // Best-effort cleanup of stale temp files left by previous exports.
      if (typeof root.entries === "function") {
        const cutoff = Date.now() - 3600 * 1000;
        for await (const [entryName] of root.entries()) {
          if (entryName.startsWith(OPFS_TEMP_PREFIX) && entryName.endsWith(".mp4")) {
            const stamp = Number(entryName.slice(OPFS_TEMP_PREFIX.length).split("-")[0]);
            if (!Number.isFinite(stamp) || stamp < cutoff) {
              root.removeEntry(entryName).catch(() => {});
            }
          }
        }
      }
      const fileName = `${OPFS_TEMP_PREFIX}${Date.now()}-${Math.random().toString(36).slice(2, 8)}.mp4`;
      const handle = await root.getFileHandle(fileName, {create: true});
      const writable = await handle.createWritable();
      if (writable instanceof FileSystemWritableFileStream) {
        const cleanup = () => root.removeEntry(fileName).catch(() => {});
        return {
          mode: "opfs",
          fileName,
          target: new FileSystemWritableFileStreamTarget(writable, {chunkSize}),
          fastStart: "fragmented",
          async finalize() {
            await writable.close();
            const file = await handle.getFile();
            // Release the temporary OPFS entry after the browser download finishes reading the File.
            setTimeout(cleanup, 60000).unref?.();
            return file;
          },
          async abort() {
            try { await writable.abort?.(); } catch { /* ignore */ }
            await cleanup();
          },
        };
      }
      await writable.close?.();
      await root.removeEntry(fileName).catch(() => {});
    } catch {
      // Fall through to chunked StreamTarget when OPFS is unavailable or restricted.
    }
  }

  const chunked = createChunkedStreamTarget(chunkSize);
  return {
    mode: "chunked_stream",
    target: chunked.target,
    fastStart: "fragmented",
    async finalize() {
      const blob = chunked.toBlob("video/mp4");
      chunked.release();
      return blob;
    },
    async abort() {
      chunked.release();
    },
  };
}

/** Parse RIFF/WAVE PCM header for bounded streaming reads without OfflineAudioContext. */
export function parseWavHeader(bytes) {
  const view = bytes instanceof Uint8Array
    ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
    : new DataView(bytes);
  if (view.byteLength < 44) return null;
  const tag = (off) => String.fromCharCode(view.getUint8(off), view.getUint8(off + 1), view.getUint8(off + 2), view.getUint8(off + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;
  let audioFormat = 0, channels = 0, sampleRate = 0, bitsPerSample = 0;
  let dataOffset = -1, dataSize = 0;
  let pos = 12;
  while (pos + 8 <= view.byteLength) {
    const id = tag(pos);
    const size = view.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === "fmt " && body + 16 <= view.byteLength) {
      audioFormat = view.getUint16(body, true);
      channels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
    } else if (id === "data") {
      dataOffset = body;
      dataSize = Math.min(size, view.byteLength - body);
      break;
    }
    pos = body + size + (size & 1);
  }
  if (dataOffset < 0 || !channels || !sampleRate || (audioFormat !== 1 && audioFormat !== 3)) return null;
  if (audioFormat === 1 && bitsPerSample !== 16) return null;
  if (audioFormat === 3 && bitsPerSample !== 32) return null;
  const bytesPerFrame = channels * (bitsPerSample / 8);
  const totalFrames = Math.floor(dataSize / bytesPerFrame);
  return {audioFormat, channels, sampleRate, bitsPerSample, dataOffset, dataSize, bytesPerFrame, totalFrames};
}

/** Index MPEG-1/2/2.5 Layer III frames without decoding PCM (typically <15-30 MB compressed for 30 min). */
export function scanMp3Frames(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  let pos = 0;
  if (bytes.byteLength >= 10 && bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) {
    const id3Size = ((bytes[6] & 0x7f) << 21) | ((bytes[7] & 0x7f) << 14) | ((bytes[8] & 0x7f) << 7) | (bytes[9] & 0x7f);
    pos = 10 + id3Size;
  }
  const frames = [];
  let sampleRate = 0;
  let channels = 0;
  let totalSamples = 0;
  while (pos + 4 <= bytes.byteLength) {
    if (bytes[pos] !== 0xff || (bytes[pos + 1] & 0xe0) !== 0xe0) {
      pos++;
      continue;
    }
    const b1 = bytes[pos + 1];
    const b2 = bytes[pos + 2];
    const b3 = bytes[pos + 3];
    const versionBits = (b1 >> 3) & 0x03;
    const layerBits = (b1 >> 1) & 0x03;
    if (versionBits === 1 || layerBits !== 1) { pos++; continue; }
    const bitrateIdx = (b2 >> 4) & 0x0f;
    const rateIdx = (b2 >> 2) & 0x03;
    const padding = (b2 >> 1) & 0x01;
    if (bitrateIdx === 0 || bitrateIdx === 15 || rateIdx === 3) { pos++; continue; }
    const kbps = versionBits === 3 ? MP3_BITRATES_V1_L3[bitrateIdx] : MP3_BITRATES_V2_L3[bitrateIdx];
    const sr = MP3_RATES[versionBits]?.[rateIdx];
    if (!kbps || !sr) { pos++; continue; }
    const samplesPerFrame = versionBits === 3 ? 1152 : 576;
    const frameLen = Math.floor(((samplesPerFrame / 8) * (kbps * 1000)) / sr) + padding;
    if (frameLen < 4 || pos + frameLen > bytes.byteLength) break;
    const ch = ((b3 >> 6) & 0x03) === 3 ? 1 : 2;
    if (!sampleRate) {
      sampleRate = sr;
      channels = ch;
    }
    frames.push({offset: pos, length: frameLen, samples: samplesPerFrame});
    totalSamples += samplesPerFrame;
    pos += frameLen;
  }
  if (!frames.length || !sampleRate) return null;
  return {frames, sampleRate, channels, totalSamples};
}

function resampleLinearPlanar(srcChannels, srcRate, dstRate) {
  if (srcRate === dstRate) return srcChannels;
  const srcLen = srcChannels[0]?.length || 0;
  if (!srcLen) return srcChannels.map(() => new Float32Array(0));
  const ratio = dstRate / srcRate;
  const dstLen = Math.max(1, Math.round(srcLen * ratio));
  return srcChannels.map((ch) => {
    const out = new Float32Array(dstLen);
    for (let i = 0; i < dstLen; i++) {
      const pos = i / ratio;
      const i0 = Math.min(srcLen - 1, Math.floor(pos));
      const i1 = Math.min(srcLen - 1, i0 + 1);
      const frac = pos - i0;
      out[i] = ch[i0] + (ch[i1] - ch[i0]) * frac;
    }
    return out;
  });
}

const IS_LITTLE_ENDIAN = new Uint16Array(new Uint8Array([1, 0]).buffer)[0] === 1;
const AUDIO_PACKET_FRAMES = 16384;

function createWavStreamingAudio(rawBytes, wav) {
  const bytes = new Uint8Array(rawBytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const channels = wav.channels;
  const totalOutFrames = Math.ceil((wav.totalFrames * SAMPLE_RATE) / wav.sampleRate);
  const fastInt16 = IS_LITTLE_ENDIAN && wav.audioFormat === 1 && ((bytes.byteOffset + wav.dataOffset) & 1) === 0
    ? new Int16Array(bytes.buffer, bytes.byteOffset + wav.dataOffset, Math.floor(wav.dataSize / 2))
    : null;
  let readSrcFrame = 0;
  let ring = Array.from({length: channels}, () => new Float32Array(0));
  let ringPos = 0;
  let scratch = new Float32Array(0);

  const refill = () => {
    if (readSrcFrame >= wav.totalFrames) return false;
    const batchSrc = Math.min(wav.sampleRate * 4, wav.totalFrames - readSrcFrame);
    const chBufs = Array.from({length: channels}, () => new Float32Array(batchSrc));
    if (fastInt16) {
      const inv = 1 / 32768;
      let idx = readSrcFrame * channels;
      if (channels === 2) {
        const c0 = chBufs[0], c1 = chBufs[1];
        for (let i = 0; i < batchSrc; i++) {
          c0[i] = fastInt16[idx++] * inv;
          c1[i] = fastInt16[idx++] * inv;
        }
      } else if (channels === 1) {
        const c0 = chBufs[0];
        for (let i = 0; i < batchSrc; i++) c0[i] = fastInt16[idx++] * inv;
      } else {
        for (let i = 0; i < batchSrc; i++) {
          for (let c = 0; c < channels; c++) chBufs[c][i] = fastInt16[idx++] * inv;
        }
      }
    } else {
      let bytePos = wav.dataOffset + readSrcFrame * wav.bytesPerFrame;
      if (wav.audioFormat === 1) {
        const inv = 1 / 32768;
        for (let i = 0; i < batchSrc; i++) {
          for (let c = 0; c < channels; c++) {
            chBufs[c][i] = view.getInt16(bytePos, true) * inv;
            bytePos += 2;
          }
        }
      } else {
        for (let i = 0; i < batchSrc; i++) {
          for (let c = 0; c < channels; c++) {
            chBufs[c][i] = view.getFloat32(bytePos, true);
            bytePos += 4;
          }
        }
      }
    }
    readSrcFrame += batchSrc;
    ring = resampleLinearPlanar(chBufs, wav.sampleRate, SAMPLE_RATE);
    ringPos = 0;
    return ring[0].length > 0;
  };

  return {
    mode: "wav_stream",
    numberOfChannels: channels,
    sampleRate: SAMPLE_RATE,
    length: totalOutFrames,
    async readPlanar(maxFrames) {
      if (ringPos >= ring[0].length && !refill()) return null;
      const avail = ring[0].length - ringPos;
      const n = Math.min(maxFrames, avail);
      const needed = n * channels;
      if (scratch.length < needed) scratch = new Float32Array(needed);
      const out = scratch.subarray(0, needed);
      for (let c = 0; c < channels; c++) {
        out.set(ring[c].subarray(ringPos, ringPos + n), c * n);
      }
      ringPos += n;
      return {data: out, frames: n};
    },
    close() {
      ring = [];
      scratch = new Float32Array(0);
    },
  };
}

async function tryCreateMp3StreamingAudio(rawBytes, mp3) {
  if (typeof globalThis.AudioDecoder !== "function" || typeof globalThis.EncodedAudioChunk !== "function") {
    return null;
  }
  const decConfig = {codec: "mp3", sampleRate: mp3.sampleRate, numberOfChannels: mp3.channels};
  let support;
  try {
    support = await AudioDecoder.isConfigSupported(decConfig);
  } catch {
    return null;
  }
  if (!support?.supported) return null;

  const bytes = new Uint8Array(rawBytes);
  const channels = mp3.channels;
  const totalOutFrames = Math.ceil((mp3.totalSamples * SAMPLE_RATE) / mp3.sampleRate);
  let frameCursor = 0;
  let queued = [];
  let qHead = 0;
  let qOff = 0;
  let decodeError = null;
  let decodedSampleCursor = 0;

  const decoder = new AudioDecoder({
    output(audioData) {
      try {
        const chCount = audioData.numberOfChannels;
        const n = audioData.numberOfFrames;
        const planes = [];
        for (let c = 0; c < channels; c++) {
          const buf = new Float32Array(n);
          audioData.copyTo(buf, {planeIndex: Math.min(c, chCount - 1), format: "f32-planar"});
          planes.push(buf);
        }
        const resampled = resampleLinearPlanar(planes, audioData.sampleRate, SAMPLE_RATE);
        queued.push(resampled);
      } finally {
        audioData.close();
      }
    },
    error(e) {
      decodeError ??= e;
    },
  });
  decoder.configure(decConfig);

  const refill = async () => {
    if (decodeError) throw decodeError;
    if (frameCursor >= mp3.frames.length) return false;
    // Decode ~8 seconds of MP3 frames per flush (~320 frames @ 48 kHz -> ~6 MB PCM in flight).
    const batchEnd = Math.min(mp3.frames.length, frameCursor + 320);
    for (; frameCursor < batchEnd; frameCursor++) {
      const f = mp3.frames[frameCursor];
      const ts = Math.round((decodedSampleCursor * 1e6) / mp3.sampleRate);
      const dur = Math.round((f.samples * 1e6) / mp3.sampleRate);
      decoder.decode(new EncodedAudioChunk({
        type: "key",
        timestamp: ts,
        duration: dur,
        data: bytes.subarray(f.offset, f.offset + f.length),
      }));
      decodedSampleCursor += f.samples;
    }
    await decoder.flush();
    if (decodeError) throw decodeError;
    return qHead < queued.length;
  };

  return {
    mode: "mp3_webcodecs_stream",
    numberOfChannels: channels,
    sampleRate: SAMPLE_RATE,
    length: totalOutFrames,
    async readPlanar(maxFrames) {
      while (qHead >= queued.length) {
        queued = [];
        qHead = 0;
        qOff = 0;
        const more = await refill();
        if (!more) return null;
      }
      const chunk = queued[qHead];
      const avail = chunk[0].length - qOff;
      const n = Math.min(maxFrames, avail);
      const out = new Float32Array(n * channels);
      for (let c = 0; c < channels; c++) {
        out.set(chunk[c].subarray(qOff, qOff + n), c * n);
      }
      qOff += n;
      if (qOff >= chunk[0].length) {
        queued[qHead] = null;
        qHead++;
        qOff = 0;
      }
      return {data: out, frames: n};
    },
    close() {
      queued = [];
      if (decoder.state !== "closed") {
        try { decoder.close(); } catch { /* ignore */ }
      }
    },
  };
}

async function openStreamingAudioSource(url, signal, status) {
  const bytes = await fetchMix(url, signal, status);
  status?.("Preparing WebGPU…");
  const wav = parseWavHeader(bytes);
  if (wav) return createWavStreamingAudio(bytes, wav);
  const mp3 = scanMp3Frames(bytes);
  if (mp3) {
    const streamed = await tryCreateMp3StreamingAudio(bytes, mp3);
    if (streamed) return streamed;
  }
  // Fallback for other container formats or browsers without MP3 AudioDecoder.
  const decoder = new OfflineAudioContext(2, 1, SAMPLE_RATE);
  let audioBuffer = await decoder.decodeAudioData(bytes);
  const channels = audioBuffer.numberOfChannels;
  const totalFrames = audioBuffer.length;
  let offset = 0;
  return {
    mode: "offline_audio_context",
    numberOfChannels: channels,
    sampleRate: SAMPLE_RATE,
    length: totalFrames,
    async readPlanar(maxFrames) {
      if (!audioBuffer || offset >= totalFrames) return null;
      const n = Math.min(maxFrames, totalFrames - offset);
      const out = new Float32Array(n * channels);
      for (let c = 0; c < channels; c++) {
        audioBuffer.copyFromChannel(out.subarray(c * n, (c + 1) * n), c, offset);
      }
      offset += n;
      return {data: out, frames: n};
    },
    close() {
      audioBuffer = null;
    },
  };
}

export async function selectH264EncoderConfig(baseConfig) {
  const hwConfig = {...baseConfig, hardwareAcceleration: "prefer-hardware"};
  try {
    if ((await VideoEncoder.isConfigSupported(hwConfig)).supported) return hwConfig;
  } catch { /* fall through to default config */ }
  try {
    if ((await VideoEncoder.isConfigSupported(baseConfig)).supported) return baseConfig;
  } catch { /* unsupported */ }
  return null;
}

export async function renderMP4(options) {
  const profile = createExportProfile();
  const {video, audioUrl, signal, onProgress} = options;
  signal.throwIfAborted();
  if (!globalThis.VideoEncoder || !globalThis.AudioEncoder) {
    throw new Error("WebCodecs requires a supported browser on localhost or HTTPS.");
  }
  const {width, height, bitrate, codec, latencyMode, fps, audioBitrate} = exportConfig(video, options.settings);
  const micros = frame => Math.round(frame * 1e6 / fps);
  const baseConfig = {codec, width, height, framerate: fps, bitrate, latencyMode, avc: {format: "avc"}};
  const config = await selectH264EncoderConfig(baseConfig);
  if (!config) {
    throw new Error(`H.264 at ${width} × ${height}, ${fps} fps is unavailable. Try a lower resolution or frame rate.`);
  }
  const dialogueStyle = normalizeDialogueStyle(video.subtitle_style);
  let tracks = null, avatarMap;
  const puppets = new Map();
  const loadDialogueAssets = async () => {
    if (!video.subtitles || !styleUsesAvatars(dialogueStyle)) return;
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
    if (loaders.length) await Promise.all(loaders);
  };

  let audio = null;
  let dest = null;
  let gpu = null;
  let picture = null;
  let sound = null;
  let renderer = null;
  let finalized = false;
  try {
    // Run audio fetch/decode, WebGPU init, font readiness, avatar loading, and OPFS target opening concurrently.
    const destPromise = openExportMuxTarget({fileStream: options.fileStream || null}).then(d => { dest = d; return d; });
    const [openedAudio, openedGpu] = await abortable(Promise.all([
      openStreamingAudioSource(audioUrl, signal, options.onStatus),
      requireExportGPU(needsStageEffects(video.stills.shots, options.enabled)),
      document.fonts.ready,
      loadDialogueAssets(),
      destPromise,
    ]), signal);
    audio = openedAudio;
    gpu = openedGpu;
    const channels = audio.numberOfChannels;
    const aac = {codec: "mp4a.40.2", numberOfChannels: channels, sampleRate: SAMPLE_RATE, bitrate: channels === 1 ? 160000 : audioBitrate};
    if (!(await AudioEncoder.isConfigSupported(aac)).supported) {
      aac.bitrate = 160000;
      if (!(await AudioEncoder.isConfigSupported(aac)).supported) {
        throw new Error("AAC encoding unavailable.");
      }
    }
    signal.throwIfAborted();
    const mux = new Muxer({
      target: dest.target,
      fastStart: dest.fastStart,
      firstTimestampBehavior: "offset",
      video: {codec: "avc", width, height, frameRate: fps},
      audio: {codec: "aac", numberOfChannels: channels, sampleRate: SAMPLE_RATE},
    });
    let failure;
    const error = e => { failure ??= e; };
    const output = add => (chunk, meta) => {
      try { add.call(mux, chunk, meta); } catch (e) { error(e); }
    };
    picture = new VideoEncoder({output: output(mux.addVideoChunk), error});
    sound = new AudioEncoder({output: output(mux.addAudioChunk), error});

    picture.configure(config);
    sound.configure(aac);
    const exportLines = buildTranslatedLines(options.result.lines || [], {
      display: video.subtitle_translation_display || "bilingual",
      order: video.subtitle_bilingual_order || "original_first",
      autoSplit: video.subtitle_auto_split === true,
      portrait: height > width,
      style: dialogueStyle,
    });
    renderer = createStageExportRenderer({
      shots: video.stills.shots,
      sounds: options.result.sounds || [],
      lines: exportLines,
      dialogue: {
        ...video,
        secondary_size: video.subtitle_secondary_size ?? 78,
      },
      avatarMap,
      tracks,
      puppets,
      enabled: options.enabled,
      interaction: options.interaction,
      signal,
      fps,
      profile,
    }, width, height, gpu);
    profile.mark("setup");
    const count = Math.ceil(audio.length * fps / SAMPLE_RATE);
    let lastProgress = -1, lastReport = 0, offset = 0, audioEof = false, lastYield = performance.now();
    // Both tracks advance on the mix's sample clock. Stream audio in bounded packets
    // and flush encoded MP4 chunks straight to disk (OPFS / FileSystemWritableFileStream).
    for (let i = 0; i < count; i++) {
      signal.throwIfAborted();
      if (failure) throw failure;
      const targetSample = Math.min(audio.length, Math.ceil((i + 1) * SAMPLE_RATE / fps));
      while (!audioEof && offset < targetSample) {
        const packet = await audio.readPlanar(AUDIO_PACKET_FRAMES);
        if (!packet || !packet.frames) {
          audioEof = true;
          break;
        }
        const data = new AudioData({
          format: "f32-planar",
          sampleRate: SAMPLE_RATE,
          numberOfChannels: channels,
          numberOfFrames: packet.frames,
          timestamp: Math.round(offset * 1e6 / SAMPLE_RATE),
          data: packet.data,
        });
        try { sound.encode(data); } finally { data.close(); }
        offset += packet.frames;
      }
      profile.mark("audioAndUI");
      const frame = await renderer.render(i / fps, {timestamp: micros(i), duration: micros(i + 1) - micros(i)});
      try { picture.encode(frame, {keyFrame: i % (fps * 2) === 0}); } finally { frame.close(); }
      profile.mark("render");
      if (picture.encodeQueueSize >= 8) {
        await waitForCapacity(picture, signal);
        lastYield = performance.now();
      }
      if (sound.encodeQueueSize >= 32) {
        await waitForCapacity(sound, signal);
        lastYield = performance.now();
      }
      profile.mark("encoderWait");
      if (performance.now() - lastYield > 80) {
        await new Promise(resolve => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
      const progress = Math.floor((i + 1) * 100 / count);
      // A single percent can span many seconds on long mixes.
      const now = performance.now();
      if (progress !== lastProgress || now - lastReport >= 500) {
        onProgress?.(progress, Math.min((i + 1) / fps, audio.length / SAMPLE_RATE));
        lastProgress = progress;
        lastReport = now;
      }
    }
    // Drain any trailing decoded audio samples beyond the final video frame boundary.
    while (!audioEof) {
      const packet = await audio.readPlanar(AUDIO_PACKET_FRAMES);
      if (!packet || !packet.frames) break;
      const data = new AudioData({
        format: "f32-planar",
        sampleRate: SAMPLE_RATE,
        numberOfChannels: channels,
        numberOfFrames: packet.frames,
        timestamp: Math.round(offset * 1e6 / SAMPLE_RATE),
        data: packet.data,
      });
      try { sound.encode(data); } finally { data.close(); }
      offset += packet.frames;
    }
    profile.mark("audioAndUI");
    await abortable(Promise.all([picture.flush(), sound.flush()]), signal);
    if (failure) throw failure;
    signal.throwIfAborted();
    profile.mark("encoderWait");
    gpu.check();
    mux.finalize();
    finalized = true;
    const result = await dest.finalize();
    const timings = profile.finish();
    console.info("[Soundstage] MP4 export (ms)", timings);
    options.onProfile?.(timings);
    return result;
  } finally {
    audio?.close();
    if (!finalized && dest) await dest.abort();
    if (picture && picture.state !== "closed") picture.close();
    if (sound && sound.state !== "closed") sound.close();
    renderer?.close();
  }
}
