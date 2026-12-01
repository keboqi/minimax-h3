// Client-side video poster extraction queue and fallback cache for Storyboard.
(() => {
  const createPosterManager = ({h}) => {
    const releaseVideo = (video) => {
      video.pause();
      video.removeAttribute("src");
      video.load();
    };

    // Client-side poster fallback when /video-posters is unavailable (e.g. a CPU-only Workshop
    // without ffmpeg viewing a storyboard imported without cached posters).
    const POSTER_FALLBACK_WIDTH = 480;
    const POSTER_FALLBACK_CONCURRENCY = 2;
    const POSTER_FALLBACK_CACHE_LIMIT = 256;
    const posterFallbacks = new Map();
    const posterPending = new Map();
    const posterQueue = [];
    let posterActive = 0;

    const rememberPosterFallback = (videoUrl, dataUrl) => {
      if (posterFallbacks.size >= POSTER_FALLBACK_CACHE_LIMIT && !posterFallbacks.has(videoUrl)) {
        posterFallbacks.delete(posterFallbacks.keys().next().value);
      }
      posterFallbacks.set(videoUrl, dataUrl);
    };

    const clearPendingPosterQueue = () => {
      while (posterQueue.length) {
        const entry = posterQueue.shift();
        posterPending.delete(entry.videoUrl);
        entry.resolve("");
      }
    };

    const extractVideoPoster = (videoUrl) => new Promise((resolve) => {
      if (!videoUrl || typeof document?.createElement !== "function") { resolve(""); return; }
      const video = document.createElement("video");
      let settled = false;
      let sought = false;
      let timer = null;
      const captureFrame = () => {
        const vw = video.videoWidth || 0;
        const vh = video.videoHeight || 0;
        if (!vw || !vh) return "";
        const scale = Math.min(1, POSTER_FALLBACK_WIDTH / vw);
        const width = Math.max(1, Math.round(vw * scale));
        const height = Math.max(1, Math.round(vh * scale));
        try {
          const canvas = document.createElement("canvas");
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext("2d");
          if (!ctx) return "";
          ctx.drawImage(video, 0, 0, width, height);
          return canvas.toDataURL("image/jpeg", 0.82);
        } catch {
          return "";
        }
      };
      const finish = (dataUrl) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        video.onloadedmetadata = video.onloadeddata = video.onseeked = video.onerror = null;
        releaseVideo(video);
        resolve(dataUrl);
      };
      const grabOrSeek = () => {
        if (settled) return;
        const target = Number.isFinite(video.duration) && video.duration > 0.2 ? 0.1 : 0;
        if (!sought && target > 0 && video.currentTime < target) {
          sought = true;
          try {
            video.currentTime = target;
            return;
          } catch { /* Fall through and capture current frame. */ }
        }
        if (video.readyState >= 2 && !video.seeking) finish(captureFrame());
      };
      timer = setTimeout(() => finish(video.readyState >= 2 ? captureFrame() : ""), 12000);
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      video.onloadedmetadata = grabOrSeek;
      video.onloadeddata = grabOrSeek;
      video.onseeked = () => { if (!settled && video.readyState >= 2 && !video.seeking) finish(captureFrame()); };
      video.onerror = () => finish("");
      video.src = videoUrl;
    });

    const drainPosterQueue = () => {
      while (posterActive < POSTER_FALLBACK_CONCURRENCY && posterQueue.length) {
        const {videoUrl, resolve} = posterQueue.shift();
        posterActive += 1;
        extractVideoPoster(videoUrl).then((dataUrl) => {
          rememberPosterFallback(videoUrl, dataUrl);
          posterPending.delete(videoUrl);
          posterActive -= 1;
          resolve(dataUrl);
          drainPosterQueue();
        });
      }
    };

    const fallbackPosterFor = (videoUrl) => {
      if (!videoUrl) return Promise.resolve("");
      if (posterFallbacks.has(videoUrl)) return Promise.resolve(posterFallbacks.get(videoUrl));
      if (posterPending.has(videoUrl)) return posterPending.get(videoUrl);
      const promise = new Promise((resolve) => {
        posterQueue.push({videoUrl, resolve});
        drainPosterQueue();
      });
      posterPending.set(videoUrl, promise);
      return promise;
    };

    const sceneThumbVideo = (item) => {
      const inUse = item.takes?.find((take) => take.id === item.in_use);
      if (inUse) return inUse.missing ? null : inUse.video;
      return item.video?.clip?.url || null;
    };

    const resolvePosterSrc = (posterSrc, videoUrl) => {
      if (videoUrl && posterFallbacks.has(videoUrl)) return posterFallbacks.get(videoUrl);
      return posterSrc || "";
    };

    const posterImg = (posterSrc, videoUrl, attrs = {}) => {
      const resolved = resolvePosterSrc(posterSrc, videoUrl);
      if (!resolved) return null;
      let triedFallback = false;
      const img = h("img", {
        ...attrs,
        src: resolved,
        onerror: () => {
          img.hidden = true;
          if (triedFallback || !videoUrl) return;
          triedFallback = true;
          fallbackPosterFor(videoUrl).then((dataUrl) => {
            if (!dataUrl) return;
            img.src = dataUrl;
            img.hidden = false;
            const stageVideo = document.querySelector?.("#preview video");
            if (stageVideo && stageVideo.getAttribute?.("src") === videoUrl) stageVideo.poster = dataUrl;
          });
        },
      });
      return img;
    };
    return {
      releaseVideo,
      clearPendingPosterQueue,
      sceneThumbVideo,
      resolvePosterSrc,
      posterImg,
    };
  };
  globalThis.H3StoryboardPosters = {createPosterManager};
})();
