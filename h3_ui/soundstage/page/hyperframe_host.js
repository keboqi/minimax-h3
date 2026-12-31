/**
 * Shared runtime host for Soundstage HyperFrame compositions and optional Stage Video Layer.
 *
 * Used by both live stage playback (stage.js) and deterministic headless export (export_stage.html).
 * Pre-planned video slots without an attached clip (state !== "ready" or missing video_url) are
 * strictly hidden in both runtime playback and video export.
 */

export function videoSlotReady(shot) {
  return Boolean(
    shot
    && shot.video
    && shot.video.enabled
    && shot.video.state === "ready"
    && shot.video_url
  );
}

export function model3dSlotReady(shot) {
  return Boolean(
    shot
    && shot.model3d
    && shot.model3d.enabled
    && shot.model3d.state === "ready"
    && shot.model3d_url
  );
}

export function shotNeedsDynamicCompositor(shot) {
  if (!shot) return false;
  const mode = shot.mode || "image";
  return mode === "motion" || mode === "hybrid" || videoSlotReady(shot) || model3dSlotReady(shot);
}

export function createHyperframeLayers() {
  const hyperframe = document.createElement("iframe");
  hyperframe.id = "still-hyperframe";
  hyperframe.className = "still-hyperframe";
  hyperframe.setAttribute("sandbox", "allow-scripts allow-same-origin");
  hyperframe.setAttribute("allow", "autoplay");
  hyperframe.setAttribute("allowtransparency", "true");
  hyperframe.setAttribute("aria-hidden", "true");
  hyperframe.hidden = true;

  const videoWrap = document.createElement("div");
  videoWrap.id = "still-video-wrap";
  videoWrap.className = "still-video-wrap";
  videoWrap.setAttribute("aria-hidden", "true");
  videoWrap.hidden = true;

  const videoEl = document.createElement("video");
  videoEl.id = "still-video";
  videoEl.className = "still-video";
  videoEl.muted = true;
  videoEl.playsInline = true;
  videoEl.preload = "auto";
  if (typeof videoWrap.append === "function") videoWrap.append(videoEl);
  else if (typeof videoWrap.appendChild === "function") videoWrap.appendChild(videoEl);
  videoWrap._video = videoEl;

  const model3dWrap = document.createElement("div");
  model3dWrap.id = "still-model3d-wrap";
  model3dWrap.className = "still-model3d-wrap";
  model3dWrap.setAttribute("aria-hidden", "true");
  model3dWrap.hidden = true;

  const model3dCanvas = document.createElement("canvas");
  model3dCanvas.id = "still-model3d";
  model3dCanvas.className = "still-model3d";
  if (typeof model3dWrap.append === "function") model3dWrap.append(model3dCanvas);
  else if (typeof model3dWrap.appendChild === "function") model3dWrap.appendChild(model3dCanvas);
  model3dWrap._canvas = model3dCanvas;

  return {hyperframe, videoWrap, model3dWrap};
}

function ensureIframeVideoReady(iframe, localTime, reader) {
  try {
    const doc = iframe?.contentDocument;
    const stage = doc?.getElementById("stage") || doc?.querySelector("[data-composition-id]");
    if (!stage || stage.dataset.hasVideo !== "true") return Promise.resolve();
    const wrap = stage.querySelector(".hf-video-wrap");
    const video = wrap?.querySelector("video.hf-video");
    if (!wrap || !video || !video.getAttribute("src")) return Promise.resolve();
    const start = Number(wrap.dataset.start) || 0;
    const totalDur = Math.max(0.2, Number(stage.dataset.duration) || 4);
    const dur = Math.max(0.1, Number(wrap.dataset.duration) || totalDur);
    const trim = Math.max(0, Number(wrap.dataset.trim) || 0);
    const inWindow = localTime >= start - 0.001 && localTime <= start + dur + 0.001;
    if (!inWindow) return Promise.resolve();
    const target = Math.max(0, localTime - start + trim);
    if (!reader && video.readyState === 0 && video.networkState === 0) {
      try { video.load(); } catch { /* ignore */ }
    }
    return seekVideoElement(video, target, {playing: false, exact: true, reader});
  } catch {
    return Promise.resolve();
  }
}

function seekIframeTimeline(iframe, localTime, {playing = false, exact = false, reader} = {}) {
  let promise = Promise.resolve();
  iframe.__hfLastSeekMutated = true;
  try {
    const win = iframe.contentWindow;
    if (!win) return promise;
    const timelines = win.__timelines;
    if (timelines && typeof timelines === "object") {
      const first = Object.values(timelines)[0];
      if (first && typeof first.seek === "function") {
        const res = first.seek(localTime, {playing, exact, externalVideo: Boolean(reader)});
        if (res && typeof res.then === "function") {
          promise = res.then((resolved) => {
            iframe.__hfLastSeekMutated = !(resolved && typeof resolved === "object" && resolved.mutated === false);
          });
        } else {
          iframe.__hfLastSeekMutated = !(res && typeof res === "object" && res.mutated === false);
        }
      }
    } else if (typeof win.renderHyperframe === "function") {
      const res = win.renderHyperframe(localTime, {playing, exact, externalVideo: Boolean(reader)});
      if (res && typeof res.then === "function") promise = res;
    } else {
      win.postMessage({type: "hf:seek", time: localTime, playing, exact}, "*");
    }
  } catch {
    try {
      iframe.contentWindow?.postMessage({type: "hf:seek", time: localTime, playing, exact}, "*");
    } catch { /* iframe not ready yet */ }
  }
  return exact ? promise.then(() => ensureIframeVideoReady(iframe, localTime, reader)) : promise;
}

function pauseIframe(iframe) {
  try {
    const win = iframe.contentWindow;
    if (!win) return;
    const timelines = win.__timelines;
    if (timelines && typeof timelines === "object") {
      for (const tl of Object.values(timelines)) {
        if (tl && typeof tl.pause === "function") tl.pause();
      }
    }
    win.postMessage({type: "hf:pause"}, "*");
  } catch { /* ignore */ }
}

function waitIframeLoad(iframe, url) {
  if (iframe.dataset.src === url && iframe.dataset.loaded === "true") {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      iframe.dataset.loaded = "true";
      resolve();
    };
    const timer = setTimeout(finish, 1800);
    iframe.addEventListener("load", () => {
      clearTimeout(timer);
      finish();
    }, {once: true});
    if (iframe.dataset.src !== url) {
      iframe.dataset.src = url;
      iframe.dataset.loaded = "false";
      iframe.src = url;
    }
  });
}

function twoAnimationFrames() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(resolve));
  });
}

async function seekVideoElement(videoEl, targetTime, {playing = false, exact = false, reader, src} = {}) {
  const raw = Math.max(0, Number(targetTime) || 0);
  // Avoid fetching the same MP4 a second time in the native video element.
  if (exact && reader) {
    reader.sample = await reader.read(src ? new URL(src, document.baseURI).href : videoEl.src, raw);
    if (reader.sample) return;
  }
  if (src && videoEl.dataset.src !== src) {
    videoEl.dataset.src = src;
    videoEl.src = src;
  }
  const wrapTarget = (val) => {
    const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0.05 ? videoEl.duration : Infinity;
    if (!Number.isFinite(dur)) return val;
    const wrapped = (videoEl.loop || val >= dur) ? (val % dur) : val;
    return Math.min(wrapped, Math.max(0, dur - 0.04));
  };
  if (exact) {
    if (!videoEl.paused) videoEl.pause();
    const waitMeta = videoEl.readyState >= 2
      ? Promise.resolve()
      : new Promise((resolve) => {
          let done = false;
          const finish = () => { if (!done) { done = true; resolve(); } };
          videoEl.addEventListener("loadeddata", finish, {once: true});
          videoEl.addEventListener("canplay", finish, {once: true});
          setTimeout(finish, 4000);
          if (videoEl.networkState === 0 && videoEl.getAttribute?.("src")) {
            try { videoEl.load(); } catch { /* ignore */ }
          }
        });
    return waitMeta.then(() => {
      const safeTarget = wrapTarget(raw);
      if (Math.abs((videoEl.currentTime || 0) - safeTarget) <= 0.015) return;
      return new Promise((resolve) => {
        let done = false;
        const finish = () => { if (!done) { done = true; resolve(); } };
        videoEl.addEventListener("seeked", finish, {once: true});
        setTimeout(finish, 450);
        try { videoEl.currentTime = safeTarget; } catch { finish(); }
      });
    });
  }
  const clamped = wrapTarget(raw);
  if (playing) {
    if (videoEl.readyState >= 1 && Math.abs((videoEl.currentTime || 0) - clamped) > 0.28) {
      try { videoEl.currentTime = clamped; } catch { /* ignore */ }
    }
    if (videoEl.paused && videoEl.readyState >= 2) {
      videoEl.play().catch(() => {});
    }
  } else {
    if (!videoEl.paused) videoEl.pause();
    if (videoEl.readyState >= 1 && Math.abs((videoEl.currentTime || 0) - clamped) > 0.03) {
      try { videoEl.currentTime = clamped; } catch { /* ignore */ }
    }
  }
  return Promise.resolve();
}

/**
 * Synchronize the HyperFrame iframe and optional Stage Video Layer with the active frame.
 *
 * When ``exact`` is true (headless export), awaits iframe readiness, deterministic seeking,
 * and two animation frames so DOM/SVG/video pixels are fully settled before screenshot capture.
 */
function syncStageModel3dOverlay(model3dWrap, shot, localTime, shotDuration, {exact = false} = {}) {
  if (!model3dWrap) return Promise.resolve();
  const canvas = model3dWrap.querySelector?.("canvas") || model3dWrap._canvas;
  if (!model3dSlotReady(shot) || !canvas) {
    model3dWrap.hidden = true;
    return Promise.resolve();
  }
  const slot = shot.model3d;
  const win = slot.window || {};
  const mStart = Math.max(0, Number(win.start) || 0);
  const mEnd = win.end != null ? Number(win.end) : shotDuration;
  const mDur = Math.max(0.1, mEnd - mStart);
  const inWindow = localTime >= mStart - 0.001 && localTime <= mEnd + 0.001;
  if (!inWindow) {
    model3dWrap.hidden = true;
    return Promise.resolve();
  }
  const rect = slot.rect || {x: 66, y: 32, w: 30, h: 32, radius: 14};
  const motion = slot.motion || {};
  const transparent = motion.transparent_bg !== false;
  model3dWrap.style.left = `${rect.x ?? 0}%`;
  model3dWrap.style.top = `${rect.y ?? 0}%`;
  model3dWrap.style.width = `${rect.w ?? 100}%`;
  model3dWrap.style.height = `${rect.h ?? 100}%`;
  model3dWrap.style.borderRadius = `${rect.radius ?? 0}px`;
  model3dWrap.dataset.transparent = transparent ? "true" : "false";
  canvas.style.borderRadius = `${rect.radius ?? 0}px`;
  model3dWrap.hidden = false;

  const GlbViewer = globalThis.H3GlbViewer;
  if (!GlbViewer?.createViewer) return Promise.resolve();
  if (!model3dWrap._viewer) {
    try {
      model3dWrap._viewer = GlbViewer.createViewer(canvas, {
        interactive: false,
        autoRotate: false,
        background: transparent ? "transparent" : "dark",
      });
    } catch {
      return Promise.resolve();
    }
  }
  const viewer = model3dWrap._viewer;
  if (model3dWrap._loadedUrl !== shot.model3d_url) {
    model3dWrap._loadedUrl = shot.model3d_url;
    model3dWrap._loadPromise = viewer.loadUrl(shot.model3d_url).catch(() => {});
  }
  const relTime = Math.max(0, Math.min(mDur, localTime - mStart));
  const apply = () => viewer.setTimelinePose(relTime, mDur, motion);
  if (exact) {
    return Promise.resolve(model3dWrap._loadPromise).then(apply);
  }
  apply();
  Promise.resolve(model3dWrap._loadPromise).then(apply);
  return Promise.resolve();
}

export function syncStageHyperframe(layers, frame, {playing = false, exact = false, settle = true} = {}) {
  const {hyperframe, videoWrap, model3dWrap, back, front, exportReader: reader} = layers || {};
  if (reader) reader.sample = null;
  const shot = frame?.shot;
  if (!hyperframe || !videoWrap || !shot) return Promise.resolve();

  const mode = shot.mode || "image";
  const shotDuration = Math.max(0.2, (Number(shot.end) || 0) - (Number(shot.start) || 0));
  const localTime = Math.max(0, Math.min(shotDuration, (Number(frame.time) || 0) - (Number(shot.start) || 0)));
  const videoEl = videoWrap.querySelector?.("video") || videoWrap._video;

  if (mode === "motion" || mode === "hybrid") {
    // Pure motion hides underlying still images; hybrid keeps still + VFX visible under transparent HyperFrame.
    if (back) back.style.visibility = mode === "motion" ? "hidden" : "";
    if (front) front.style.visibility = mode === "motion" ? "hidden" : "";
    // Hide the separate stage overlays: HyperFrame manages its native <video> and <canvas> internally.
    videoWrap.hidden = true;
    if (videoEl && !videoEl.paused) videoEl.pause();
    if (model3dWrap) model3dWrap.hidden = true;

    const url = shot.hyperframe_url || "";
    if (!url) {
      hyperframe.hidden = true;
      return Promise.resolve();
    }
    hyperframe.hidden = false;
    if (exact) {
      const p = waitIframeLoad(hyperframe, url)
        .then(() => seekIframeTimeline(hyperframe, localTime, {playing: false, exact: true, reader}));
      return settle ? p.then(twoAnimationFrames) : p;
    }
    if (hyperframe.dataset.src !== url) {
      hyperframe.dataset.src = url;
      hyperframe.dataset.loaded = "false";
      hyperframe.addEventListener("load", () => {
        hyperframe.dataset.loaded = "true";
        seekIframeTimeline(hyperframe, localTime, {playing, exact: false});
      }, {once: true});
      hyperframe.src = url;
      return Promise.resolve();
    }
    if (hyperframe.dataset.loaded === "true") {
      seekIframeTimeline(hyperframe, localTime, {playing, exact: false});
    }
    return Promise.resolve();
  }

  // Image + VFX mode: restore still visibility and hide HyperFrame iframe.
  if (back) back.style.visibility = "";
  if (front) front.style.visibility = "";
  if (!hyperframe.hidden) {
    pauseIframe(hyperframe);
    hyperframe.hidden = true;
  }

  const m3dPromise = syncStageModel3dOverlay(model3dWrap, shot, localTime, shotDuration, {exact});

  // Graceful-hide rule: planned or missing video slots remain strictly hidden at runtime & export.
  if (!videoSlotReady(shot) || !videoEl) {
    videoWrap.hidden = true;
    if (videoEl && !videoEl.paused) videoEl.pause();
    return exact && settle ? m3dPromise.then(twoAnimationFrames) : m3dPromise;
  }

  const slot = shot.video;
  const win = slot.window || {};
  const vStart = Math.max(0, Number(win.start) || 0);
  const vEnd = win.end != null ? Number(win.end) : shotDuration;
  const inWindow = localTime >= vStart - 0.001 && localTime <= vEnd + 0.001;
  if (!inWindow) {
    videoWrap.hidden = true;
    if (!videoEl.paused) videoEl.pause();
    return exact && settle ? m3dPromise.then(twoAnimationFrames) : m3dPromise;
  }

  const rect = slot.rect || {x: 66, y: 32, w: 30, h: 32, radius: 14, fit: "cover"};
  videoWrap.style.left = `${rect.x ?? 0}%`;
  videoWrap.style.top = `${rect.y ?? 0}%`;
  videoWrap.style.width = `${rect.w ?? 100}%`;
  videoWrap.style.height = `${rect.h ?? 100}%`;
  videoWrap.style.borderRadius = `${rect.radius ?? 0}px`;
  videoEl.style.objectFit = rect.fit || "cover";
  videoEl.style.borderRadius = `${rect.radius ?? 0}px`;
  videoEl.muted = win.muted !== false;
  videoEl.loop = true;
  videoWrap.hidden = false;
  const targetTime = Math.max(0, localTime - vStart + (Number(win.trim_start) || 0));
  const seekPromise = Promise.all([
    seekVideoElement(videoEl, targetTime, {playing, exact, reader, src: shot.video_url}),
    m3dPromise,
  ]).then(() => undefined);
  return exact && settle ? seekPromise.then(twoAnimationFrames) : seekPromise;
}
