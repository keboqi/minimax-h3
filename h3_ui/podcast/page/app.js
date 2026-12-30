"use strict";

(() => {
  const { $, h, createToast, createClient, activeLlmBanner, watchGlobalLlm } = window.H3PageCommon;
  const api = createClient("/podcast/api");
  const { toast, guard } = createToast();

  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch { /* fallback below */ }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  };

  const fmtTime = (ms) => {
    const s = Math.max(0, Number(ms || 0) / 1000);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(2)}`;
  };

  const fmtPan = (v) => {
    const n = Math.round(Number(v || 0) * 100);
    if (n === 0) return "Center";
    return n < 0 ? `L${Math.abs(n)}%` : `R${n}%`;
  };

  const fmtMusicGain = (db) => {
    const val = Math.max(-24, Math.min(6, Number(db || 0)));
    const pct = Math.round((10 ** (val / 20)) * 100);
    return `${val >= 0 ? "+" : ""}${val.toFixed(1)} dB (${pct}%)`;
  };

  // Deleted chapters and cues can leave their media on disk.
  const newMediaId = (prefix) => prefix + "_" + Array.from(
    crypto.getRandomValues(new Uint8Array(8)), (byte) => byte.toString(16).padStart(2, "0"),
  ).join("");

  const bindTabs = (pairs) => {
    const activate = (activeTabId) => {
      for (const [tabId, panelId] of pairs) {
        const selected = tabId === activeTabId;
        $(tabId)?.setAttribute("aria-selected", String(selected));
        const panel = $(panelId);
        if (panel) panel.hidden = !selected;
      }
    };
    for (const [tabId] of pairs) {
      $(tabId)?.addEventListener("click", () => activate(tabId));
    }
    return activate;
  };

  const state = {
    boot: null,
    projects: [],
    project: null,
    savedProject: null,
    timeline: null,
    exports: {},
    musicReady: false,
    musicLibrary: [],
    musicLibQuery: "",
    musicLibEditing: "",
    vram: null,
    step: "script",
    lastEpisodeStep: "script",
    plannerOpen: false,
    musicDrawerOpen: false,
    scriptLayout: "split",
    sceneIdx: 0,
    hostSlot: "host_a",
    speakerPath: "preset",
    presetGroup: "All",
    selectedWordId: "",
    selectedCueIdx: 0,
    subView: "live",
    subViewReqId: 0,
    showJson: false,
    showCardPreview: false,
    sfxScope: "all",
    sfxResolved: null,
    sfxPresetsAll: false,
    retryTakes: 1,
    dualMonitor: "both",
    dualRaf: 0,
    contextPreview: { sceneId: "", a: null, b: null, sfx: null, timer: null },
    takePreview: { sceneId: "", takeId: "", a: null, b: null },
    refineProposals: {},
    refinePreview: { sceneId: "", cutId: "", a: null, b: null, timer: null },
    dirty: false,
    autoSaveTimer: null,
    autoMixAttemptKey: "",
    busyOps: new Set(),
    activeRun: null,
    lastRunRevision: -1,
    pollTimer: null,
    elapsedTimer: null,
    progressStartedAt: 0,
  };

  const projectUrl = (path) => `${path}?id=${encodeURIComponent(state.project.project_id)}`;
  const hasGpu = () => Boolean(state.boot?.gpu);
  const hasLocalVoiceGpu = () => hasGpu() || Boolean(state.boot?.voice_design_gpu || state.boot?.local_gpu?.enabled);
  const hasLocalAlignGpu = () => hasGpu() || Boolean(state.boot?.align_gpu || state.boot?.sfx_gpu || state.boot?.local_gpu?.enabled);

  function syncAudioSrc(el, url, key) {
    if (!el) return;
    if (!url) {
      const curSrc = typeof el.getAttribute === "function" ? el.getAttribute("src") : el.src;
      if (el.dataset?.audioKey || curSrc) {
        try { el.pause?.(); } catch { /* ignore */ }
        try { el.removeAttribute?.("src"); } catch { /* ignore */ }
        if (el.dataset) el.dataset.audioKey = "";
        try { el.load?.(); } catch { /* ignore */ }
      }
      return;
    }
    const curSrc = typeof el.getAttribute === "function" ? el.getAttribute("src") : el.src;
    if (el.dataset?.audioKey === key && curSrc) return;
    if (el.dataset) el.dataset.audioKey = key;
    el.src = url;
  }

  function stopTakePreview() {
    const prev = state.takePreview;
    if (!prev) return;
    for (const key of ["a", "b"]) {
      const el = prev[key];
      if (el) {
        try { el.pause(); } catch { /* ignore */ }
        try { el.src = ""; } catch { /* ignore */ }
      }
      prev[key] = null;
    }
    prev.sceneId = "";
    prev.takeId = "";
  }

  function toggleTakePreview(sceneId, takeId) {
    if (!state.project || !sceneId || !takeId) return;
    const same = state.takePreview.sceneId === sceneId && state.takePreview.takeId === takeId;
    stopTakePreview();
    if (same) {
      renderStep3Render();
      return;
    }
    try { $("audio-scene-a")?.pause(); } catch { /* ignore */ }
    try { $("audio-scene-b")?.pause(); } catch { /* ignore */ }
    const startOffsetSec = Number($("audio-scene-a")?.currentTime || 0);
    const pid = encodeURIComponent(state.project.project_id);
    const sid = encodeURIComponent(sceneId);
    const tid = encodeURIComponent(takeId);
    const audioA = new Audio(`/podcast/api/project/audio/scene_a?id=${pid}&scene_id=${sid}&take_id=${tid}`);
    const audioB = new Audio(`/podcast/api/project/audio/scene_b?id=${pid}&scene_id=${sid}&take_id=${tid}`);
    state.takePreview = { sceneId, takeId, a: audioA, b: audioB };
    const startSynced = () => {
      if (state.takePreview.takeId !== takeId) return;
      if (startOffsetSec > 0.05) {
        try {
          if (Number.isFinite(audioA.duration) && startOffsetSec < audioA.duration - 0.1) audioA.currentTime = startOffsetSec;
          if (Number.isFinite(audioB.duration) && startOffsetSec < audioB.duration - 0.1) audioB.currentTime = startOffsetSec;
        } catch { /* ignore */ }
      }
      audioA.play().catch(() => {});
      audioB.play().catch(() => {});
    };
    const onEnd = () => {
      if (state.takePreview.takeId !== takeId) return;
      if ((audioA.ended || audioA.paused) && (audioB.ended || audioB.paused)) {
        stopTakePreview();
        if (state.step === "render") renderStep3Render();
      }
    };
    audioA.addEventListener("ended", onEnd);
    audioB.addEventListener("ended", onEnd);
    if (startOffsetSec > 0.05) {
      let ready = 0;
      const onMeta = () => { if (++ready >= 2) startSynced(); };
      audioA.addEventListener("loadedmetadata", onMeta, { once: true });
      audioB.addEventListener("loadedmetadata", onMeta, { once: true });
    } else {
      startSynced();
    }
    renderStep3Render();
  }

  function stopContextPreview() {
    const ctx = state.contextPreview;
    if (!ctx) return;
    if (ctx.timer) {
      clearTimeout(ctx.timer);
      ctx.timer = null;
    }
    for (const k of ["a", "b", "sfx"]) {
      const el = ctx[k];
      if (el) {
        try { el.pause(); } catch { /* ignore */ }
        try { el.src = ""; } catch { /* ignore */ }
      }
      ctx[k] = null;
    }
    ctx.sceneId = "";
  }

  function auditionSceneInContext(sc, startSec = 0, durationSec = 6.0) {
    if (!state.project || !sc) return;
    const row = (state.timeline?.scenes || []).find((r) => r.scene_id === sc.scene_id);
    if (!row?.rendered_stems) {
      toast("Render chapter stems in Step 3 before auditioning in context.", true);
      return;
    }
    stopContextPreview();
    stopRefinePreview();
    const pid = encodeURIComponent(state.project.project_id);
    const sid = encodeURIComponent(sc.scene_id);
    const stemVer = row.stems_sig ? `&v=${encodeURIComponent(row.stems_sig)}` : "";
    const audioA = new Audio(`/podcast/api/project/audio/scene_a?id=${pid}&scene_id=${sid}${stemVer}`);
    const audioB = new Audio(`/podcast/api/project/audio/scene_b?id=${pid}&scene_id=${sid}${stemVer}`);
    const audioSfx = row.rendered_sfx
      ? new Audio(`/podcast/api/project/audio/scene_sfx?id=${pid}&scene_id=${sid}${row.sfx_sig ? `&v=${encodeURIComponent(row.sfx_sig)}` : ""}`)
      : null;
    const targets = [audioA, audioB, ...(audioSfx ? [audioSfx] : [])];
    const clampedStart = Math.max(0, Number(startSec || 0));
    let readyCount = 0;
    const startAll = () => {
      if (state.contextPreview.a !== audioA) return;
      for (const el of targets) {
        try {
          if (Number.isFinite(el.duration) && clampedStart < el.duration) el.currentTime = clampedStart;
        } catch { /* ignore */ }
        el.play().catch(() => {});
      }
    };
    const onReady = () => {
      readyCount += 1;
      if (readyCount >= targets.length) startAll();
    };
    for (const el of targets) el.addEventListener("loadedmetadata", onReady, { once: true });
    const stopTimer = typeof setTimeout === "function"
      ? setTimeout(() => {
        if (state.contextPreview.a === audioA) stopContextPreview();
      }, Math.max(1500, Math.round(durationSec * 1000) + 400))
      : null;
    state.contextPreview = { sceneId: sc.scene_id, a: audioA, b: audioB, sfx: audioSfx, timer: stopTimer };
  }

  function stopRefinePreview() {
    const prev = state.refinePreview;
    if (!prev) return;
    if (prev.timer) {
      clearTimeout(prev.timer);
      prev.timer = null;
    }
    for (const key of ["a", "b"]) {
      const el = prev[key];
      if (el) {
        try { el.pause(); } catch { /* ignore */ }
        try { el.src = ""; } catch { /* ignore */ }
      }
      prev[key] = null;
    }
    prev.sceneId = "";
    prev.cutId = "";
  }

  function toggleRefineCutPreview(sceneId, cut) {
    if (!state.project || !sceneId || !cut) return;
    const same = state.refinePreview.sceneId === sceneId && state.refinePreview.cutId === cut.cut_id;
    stopRefinePreview();
    if (same) {
      if (state.step === "align") renderStep4Align();
      return;
    }
    const pid = encodeURIComponent(state.project.project_id);
    const sid = encodeURIComponent(sceneId);
    const row = (state.timeline?.scenes || []).find((r) => r.scene_id === sceneId);
    const sig = String(row?.stems_sig || "");
    const verQs = sig ? `&v=${encodeURIComponent(sig)}` : "";
    const startSec = Math.max(0, Number(cut.start_ms || 0) / 1000 - 0.8);
    const endSec = Math.max(startSec + 0.5, Number(cut.end_ms || 0) / 1000 + 0.8);
    const audioA = new Audio(`/podcast/api/project/audio/scene_a?id=${pid}&scene_id=${sid}${verQs}`);
    const audioB = new Audio(`/podcast/api/project/audio/scene_b?id=${pid}&scene_id=${sid}${verQs}`);
    const playFrom = () => {
      try { audioA.currentTime = startSec; } catch { /* ignore */ }
      try { audioB.currentTime = startSec; } catch { /* ignore */ }
      audioA.play().catch(() => {});
      audioB.play().catch(() => {});
    };
    let readyCount = 0;
    const onReady = () => {
      readyCount += 1;
      if (readyCount >= 2 && state.refinePreview.cutId === cut.cut_id) playFrom();
    };
    audioA.addEventListener("loadedmetadata", onReady, { once: true });
    audioB.addEventListener("loadedmetadata", onReady, { once: true });
    const stopTimer = setTimeout(() => {
      if (state.refinePreview.cutId === cut.cut_id) {
        stopRefinePreview();
        if (state.step === "align") renderStep4Align();
      }
    }, Math.max(800, Math.round((endSec - startSec) * 1000) + 450));
    state.refinePreview = { sceneId, cutId: cut.cut_id, a: audioA, b: audioB, timer: stopTimer };
    if (state.step === "align") renderStep4Align();
  }

  const DEFAULT_HARU_MODELS = [
    { id: "higurashi-ai/Haru-122B-A10B-Preview-NVFP4", label: "Haru-122B NVFP4 (1 Blackwell 96 GB GPU · h3-serve)" },
    { id: "higurashi-ai/Haru-4B", label: "Haru-4B (1 GPU · ~10 GiB · h3-serve)" },
    { id: "higurashi-ai/Haru-122B-A10B-Preview", label: "Haru-122B BF16 (4×80 GB GPUs · h3-serve)" },
  ];
  const DEFAULT_AMPHION_MODELS = [
    { id: "AmphionLive/AmphionLive-1.0-9B", label: "AmphionLive-1.0 9B (1 GPU · ~28 GiB BF16 / ~26 GiB NF4)" },
    { id: "AmphionLive/AmphionLive-1.0-4B", label: "AmphionLive-1.0 4B (1 GPU · ~20 GiB BF16 / ~18 GiB NF4)" },
    { id: "AmphionLive/AmphionLive-1.0-1.7B", label: "AmphionLive-1.0 1.7B (1 GPU · ~15 GiB BF16 / ~13 GiB NF4)" },
    { id: "AmphionLive/AmphionLive-1.0-0.6B", label: "AmphionLive-1.0 0.6B (1 GPU · ~13 GiB · lightweight)" },
  ];
  const DEFAULT_FISH_REALTIME_MODELS = [
    { id: "prithivMLmods/realtime1-mini-thinker-NVFP4", label: "Fish Audio Realtime1-Mini NVFP4 (Thinker 35B-A3B NVFP4 + S2-Pro + ATD · ~38 GiB)" },
    { id: "fishaudio/realtime1-mini-thinker", label: "Fish Audio Realtime1-Mini BF16 (Thinker 35B-A3B BF16 + S2-Pro + ATD · ~90 GiB)" },
  ];
  const DEFAULT_MINICPM_MODELS = [
    { id: "Xylolabs/MiniCPM-o-5_5-NVFP4", label: "MiniCPM-o 5.5 NVFP4 · Xylolabs Mixed (1 GPU · ~30 GiB · Vision + Audio · Recommended)" },
    { id: "prithivMLmods/MiniCPM-o-5_5-NVFP4", label: "MiniCPM-o 5.5 NVFP4 · prithivMLmods (1 GPU · ~30 GiB · Vision + Audio)" },
    { id: "tuevuong/MiniCPM-o-5.5-NVFP4", label: "MiniCPM-o 5.5 NVFP4 · tuevuong (1 GPU · ~30 GiB · Vision + Audio)" },
    { id: "openbmb/MiniCPM-o-5_5", label: "MiniCPM-o 5.5 BF16 · Official (96 GB+ GPU · ~76 GiB · Vision + Audio)" },
  ];
  const MINICPM_CONTEXT_OPTIONS = [
    { tokens: 8192, label: "8K tokens (~3 min omni · compact)" },
    { tokens: 16384, label: "16K tokens (~6 min omni · default)" },
    { tokens: 32768, label: "32K tokens (~12 min omni · 48–96 GB GPU)" },
    { tokens: 65536, label: "64K tokens (~24 min omni · H200 / B200 / B300)" },
  ];
  const minicpmGpuPeakContextTokens = () => {
    const bootCap = Number(state.boot?.minicpm_max_context_tokens || 0);
    if (bootCap >= 4096) return bootCap;
    const totalGib = Number(state.vram?.total_gib || state.boot?.vram?.total_gib || 0);
    if (!totalGib) return 32768;
    if (totalGib >= 130) return 65536;
    if (totalGib >= 44) return 32768;
    return 16384;
  };
  const FISH_REALTIME_CONTEXT_OPTIONS = [
    { tokens: 8192, label: "8K (~5 min audio · compact)" },
    { tokens: 16384, label: "16K (~10 min audio · default)" },
    { tokens: 32768, label: "32K (~20 min audio · 96 GB / RTX PRO 6000 peak)" },
    { tokens: 65536, label: "64K (~40 min audio · H200 / B200 / B300)" },
    { tokens: 131072, label: "128K (~80 min audio · H200 / B200 / B300)" },
  ];
  const fishGpuPeakContextTokens = () => {
    const bootCap = Number(state.boot?.fish_realtime_max_context_tokens || 0);
    if (bootCap >= 4096) return bootCap;
    const totalGib = Number(state.vram?.total_gib || state.boot?.vram?.total_gib || 0);
    if (!totalGib) return 32768;
    if (totalGib >= 130) return 131072;
    if (totalGib >= 90) return 32768;
    return 16384;
  };
  const AMPHION_CONTEXT_OPTIONS = [
    { tokens: 8192, minutes: 10.9, label: "8K slots (~11 min · low VRAM)" },
    { tokens: 16384, minutes: 21.8, label: "16K slots (~22 min · default)" },
    { tokens: 32768, minutes: 43.7, label: "32K slots (~44 min · 4B/1.7B/0.6B native peak)" },
    { tokens: 65536, minutes: 87.4, label: "64K slots (~1.5 hr · 9B hybrid · 96 GB peak)" },
    { tokens: 131072, minutes: 174.8, label: "128K slots (~2.9 hr · 9B hybrid · H200 / B200)" },
    { tokens: 262144, minutes: 349.5, label: "256K slots (~5.8 hr · 9B hybrid · B200 / B300)" },
  ];
  const amphionModelMaxSlots = (modelId = state.project?.serving?.model_path) => {
    const low = String(modelId || "").toLowerCase();
    if (/(?:^|[\/_-])(4b|1\.7b|0\.6b)\b/.test(low)) return 32768;
    return 262144;
  };
  const amphionGpuPeakSlots = (modelId = state.project?.serving?.model_path) => {
    const modelCap = amphionModelMaxSlots(modelId);
    const totalGib = Number(state.vram?.total_gib || state.boot?.vram?.total_gib || 0);
    if (!totalGib) return Math.min(modelCap, 65536);
    const gpuCap = totalGib >= 175 ? 262144
      : (totalGib >= 130 ? 131072
        : (totalGib >= 75 ? 65536
          : (totalGib >= 40 ? 32768 : 16384)));
    return Math.min(modelCap, gpuCap);
  };
  const isAmphionBackend = (backend = state.project?.serving?.backend) => backend === "amphion_live";
  const isFishRealtimeBackend = (backend = state.project?.serving?.backend) => backend === "fish_realtime1_mini";
  const isMiniCpmBackend = (backend = state.project?.serving?.backend) => backend === "minicpm_o";
  const isGeminiLiveBackend = (backend = state.project?.serving?.backend) => backend === "gemini_live";
  const isGeminiLiveDuplexBackend = (backend = state.project?.serving?.backend) => backend === "gemini_live_duplex";
  const isCloudBackend = (backend = state.project?.serving?.backend) => (
    backend === "gemini_live" || backend === "gemini_live_duplex"
  );
  const isTimedBeatBackend = (backend = state.project?.serving?.backend) => (
    backend === "amphion_live" || backend === "fish_realtime1_mini" || backend === "minicpm_o" || backend === "gemini_live"
  );
  const supportsParallelBackend = (backend = state.project?.serving?.backend) => (
    backend === "haru_vllm" || backend === "amphion_live" || backend === "fish_realtime1_mini" || backend === "minicpm_o" || backend === "gemini_live"
  );
  const engineDisplayName = (backend = state.project?.serving?.backend) => (
    isAmphionBackend(backend)
      ? "AmphionLive"
      : (isFishRealtimeBackend(backend)
        ? "Fish Realtime1-Mini"
        : (isMiniCpmBackend(backend)
          ? "MiniCPM-o 5.5"
          : (isGeminiLiveBackend(backend)
            ? "Gemini Live 1"
            : (isGeminiLiveDuplexBackend(backend) ? "Gemini Live Duplex 1" : "Haru"))))
  );
  const defaultContextForBackend = (backend = state.project?.serving?.backend) => (
    isCloudBackend(backend)
      ? 131072
      : ((isAmphionBackend(backend) || isFishRealtimeBackend(backend) || isMiniCpmBackend(backend)) ? 16384 : 32768)
  );
  const defaultPortForBackend = (backend) => {
    const fromBoot = (state.boot?.serving_backends || []).find((b) => b.id === backend)?.default_port;
    if (fromBoot) return Number(fromBoot);
    if (backend === "amphion_live") return 8765;
    if (backend === "fish_realtime1_mini") return 8093;
    if (backend === "minicpm_o") return 8094;
    if (isCloudBackend(backend)) return 443;
    if (backend === "haru_llama") return 8097;
    return 8098;
  };
  const DEFAULT_GEMINI_LIVE_MODELS = [
    { id: "gemini-live-1", label: "Gemini Live 1 (Cloud · 70+ langs · Runtime Beats · 1 FPS Vision)" },
  ];
  const DEFAULT_GEMINI_LIVE_DUPLEX_MODELS = [
    { id: "gemini-live-duplex-1", label: "Gemini Live Duplex 1 (Cloud · Full-Duplex Audio + 1 FPS Vision)" },
  ];
  const modelsForBackend = (backend = state.project?.serving?.backend) => (
    isAmphionBackend(backend)
      ? [...(state.boot?.amphion_models || DEFAULT_AMPHION_MODELS)]
      : (isFishRealtimeBackend(backend)
        ? [...(state.boot?.fish_realtime_models || DEFAULT_FISH_REALTIME_MODELS)]
        : (isMiniCpmBackend(backend)
          ? [...(state.boot?.minicpm_models || DEFAULT_MINICPM_MODELS)]
          : (isGeminiLiveBackend(backend)
            ? [...(state.boot?.gemini_live_models || DEFAULT_GEMINI_LIVE_MODELS)]
            : (isGeminiLiveDuplexBackend(backend)
              ? [...(state.boot?.gemini_live_duplex_models || DEFAULT_GEMINI_LIVE_DUPLEX_MODELS)]
              : [...(state.boot?.haru_models || DEFAULT_HARU_MODELS)]))))
  );
  const defaultModelForBackend = (backend = state.project?.serving?.backend) => (
    modelsForBackend(backend)[0]?.id || (isAmphionBackend(backend)
      ? "AmphionLive/AmphionLive-1.0-9B"
      : (isFishRealtimeBackend(backend)
        ? "fishaudio/realtime1-mini-thinker"
        : (isMiniCpmBackend(backend)
          ? "Xylolabs/MiniCPM-o-5_5-NVFP4"
          : (isGeminiLiveBackend(backend)
            ? "gemini-live-1"
            : (isGeminiLiveDuplexBackend(backend)
              ? "gemini-live-duplex-1"
              : "higurashi-ai/Haru-122B-A10B-Preview-NVFP4")))))
  );
  const isKnownModelForOtherBackend = (modelId, targetBackend) => {
    const clean = String(modelId || "").trim();
    if (!clean) return true;
    const allOther = [
      ...(isAmphionBackend(targetBackend) ? [] : [...(state.boot?.amphion_models || DEFAULT_AMPHION_MODELS)]),
      ...(isFishRealtimeBackend(targetBackend) ? [] : [...(state.boot?.fish_realtime_models || DEFAULT_FISH_REALTIME_MODELS)]),
      ...(isMiniCpmBackend(targetBackend) ? [] : [...(state.boot?.minicpm_models || DEFAULT_MINICPM_MODELS)]),
      ...(isGeminiLiveBackend(targetBackend) ? [] : [...(state.boot?.gemini_live_models || DEFAULT_GEMINI_LIVE_MODELS)]),
      ...(isGeminiLiveDuplexBackend(targetBackend) ? [] : [...(state.boot?.gemini_live_duplex_models || DEFAULT_GEMINI_LIVE_DUPLEX_MODELS)]),
      ...((!isAmphionBackend(targetBackend) && !isFishRealtimeBackend(targetBackend) && !isMiniCpmBackend(targetBackend) && !isCloudBackend(targetBackend)) ? [] : [...(state.boot?.haru_models || DEFAULT_HARU_MODELS)]),
    ];
    return allOther.some((m) => m.id === clean);
  };

  const DEFAULT_SERVING_BACKENDS = [
    { id: "haru_vllm", label: "Haru (h3-serve · Managed Full-Duplex)", default_port: 8090 },
    { id: "haru_llama", label: "haru_llama (GGUF CPU-Split · ~18 GiB)", default_port: 8097 },
    { id: "amphion_live", label: "AmphionLive-1.0 (h3-serve · Full-Duplex · 13–29 GiB)", default_port: 8090 },
    { id: "fish_realtime1_mini", label: "Fish Audio Realtime1-Mini (Thinker + S2-Pro + ATD · h3-serve)", default_port: 8090 },
    { id: "minicpm_o", label: "MiniCPM-o 5.5 NVFP4 (Omni Full-Duplex · Vision + Audio · ~30 GiB · h3-serve)", default_port: 8090 },
    { id: "gemini_live", label: "Gemini Live 1 (Cloud API · No GPU · Timed Beats)", default_port: 443, cloud: true },
    { id: "gemini_live_duplex", label: "Gemini Live Duplex 1 (Cloud API · Full-Duplex · Tier 1+ for 2 Hosts)", default_port: 443, cloud: true },
  ];
  const servingBackendsList = () => [...(state.boot?.serving_backends || DEFAULT_SERVING_BACKENDS)];
  const inferBackendForModel = (modelId, currentBackend = "haru_vllm") => {
    const clean = String(modelId || "").trim();
    if (!clean) return currentBackend;
    const ampList = [...(state.boot?.amphion_models || DEFAULT_AMPHION_MODELS)];
    if (ampList.some((m) => m.id === clean) || /^amphionlive\//i.test(clean)) {
      return "amphion_live";
    }
    const fishList = [...(state.boot?.fish_realtime_models || DEFAULT_FISH_REALTIME_MODELS)];
    if (fishList.some((m) => m.id === clean) || /realtime1-mini/i.test(clean)) {
      return "fish_realtime1_mini";
    }
    const minicpmList = [...(state.boot?.minicpm_models || DEFAULT_MINICPM_MODELS)];
    if (minicpmList.some((m) => m.id === clean) || /minicpm-?o/i.test(clean)) {
      return "minicpm_o";
    }
    if (/^gemini-live-duplex/i.test(clean)) {
      return "gemini_live_duplex";
    }
    if (/^gemini-live/i.test(clean)) {
      return "gemini_live";
    }
    const haruList = [...(state.boot?.haru_models || DEFAULT_HARU_MODELS)];
    if ((haruList.some((m) => m.id === clean) || /^higurashi-ai\/haru/i.test(clean)) && (isTimedBeatBackend(currentBackend) || isCloudBackend(currentBackend))) {
      return "haru_vllm";
    }
    return currentBackend;
  };
  function applyServingBackendSwitch(nextBackend, { nextModel = null } = {}) {
    if (!state.project) return;
    const prev = state.project.serving || {};
    const curPort = Number(prev.port || 0);
    const nextPort = (!curPort || curPort === 8098 || curPort === 8097 || curPort === 8765 || curPort === 8093 || curPort === 8094 || curPort === 443)
      ? defaultPortForBackend(nextBackend)
      : curPort;
    const resolvedModel = nextModel
      ? String(nextModel).trim()
      : (isKnownModelForOtherBackend(prev.model_path, nextBackend)
        ? defaultModelForBackend(nextBackend)
        : (prev.model_path || defaultModelForBackend(nextBackend)));
    const curCtx = Number(prev.max_model_len || defaultContextForBackend(nextBackend));
    let nextCtx = curCtx;
    if (isAmphionBackend(nextBackend)) {
      const ampModelCap = amphionModelMaxSlots(resolvedModel);
      nextCtx = Math.max(8192, Math.min(ampModelCap, curCtx));
    } else if (isFishRealtimeBackend(nextBackend)) {
      const fishCap = allowAllContextOptions() ? 131072 : fishGpuPeakContextTokens();
      nextCtx = Math.max(4096, Math.min(fishCap, curCtx <= fishCap ? curCtx : 16384));
    } else if (isMiniCpmBackend(nextBackend)) {
      const mcCap = allowAllContextOptions() ? 65536 : minicpmGpuPeakContextTokens();
      nextCtx = Math.max(4096, Math.min(mcCap, curCtx <= mcCap ? curCtx : 16384));
    }
    state.project.serving = {
      ...prev,
      backend: nextBackend,
      port: nextPort,
      model_path: resolvedModel,
      max_model_len: nextCtx,
      beat_mode: isTimedBeatBackend(nextBackend) ? "timed" : "embed",
    };
    const sb = $("serving-backend");
    if (sb) sb.value = nextBackend;
    const sp = $("serving-port");
    if (sp) sp.value = String(nextPort);
    const sm = $("serving-model");
    if (sm) sm.value = resolvedModel;
    syncServingPopoverForBackend(nextBackend, { switchDefaults: false });
    syncContextWindowSelect($("serving-context-window"), nextCtx, { backendOverride: nextBackend });
    updateContextWindowHint(nextCtx, { backendOverride: nextBackend });
    renderAll();
  }

  function syncRetryTakesControls() {
    const n = Math.max(1, Math.min(4, Math.round(Number(state.retryTakes || 1))));
    state.retryTakes = n;
    const noRetry = n <= 1 && Boolean(state.retryNoRetry);
    const backend = state.project?.serving?.backend || "haru_vllm";
    const canPar = supportsParallelBackend(backend);
    const sessLbl = isAmphionBackend(backend)
      ? "AmphionLive"
      : (isFishRealtimeBackend(backend)
        ? "Fish Realtime1-Mini"
        : (isMiniCpmBackend(backend)
          ? "MiniCPM-o 5.5"
          : (isGeminiLiveBackend(backend)
            ? "Gemini Live 1"
            : (isGeminiLiveDuplexBackend(backend) ? "Gemini Live Duplex 1" : "h3-serve"))));
    const sel = $("retry-takes");
    if (sel) sel.value = noRetry ? "1_no_retry" : String(n);
    const hint = $("retry-takes-hint");
    if (hint) {
      if (noRetry) {
        hint.textContent = "1 take · 2 sessions · no retry";
      } else if (n <= 1) {
        hint.textContent = "1 take · 2 sessions";
      } else if (canPar) {
        hint.textContent = `${n}× parallel · ${n * 2} ${sessLbl} sessions`;
      } else {
        hint.textContent = `${n} takes · sequential`;
      }
    }
    const btn = $("btn-render-one");
    if (btn) {
      if (noRetry) {
        btn.textContent = "Generate 1 Take (No Retry)";
      } else if (n <= 1) {
        btn.textContent = "Regenerate Selected Chapter";
      } else if (canPar) {
        btn.textContent = `Regenerate ${n} Takes in Parallel`;
      } else {
        btn.textContent = `Regenerate ${n} Takes`;
      }
    }
  }
  const hasRemoteHaru = () => Boolean((state.project?.serving?.endpoint_url || "").trim());
  const formatCtxK = (tokens) => `${Math.round(Number(tokens || 32768) / 1024)}K`;
  const gpuPeakContextTokens = () => Number(state.vram?.max_context_tokens || state.boot?.haru_max_context_tokens || 32768);
  const allowAllContextOptions = () => !hasGpu() || hasRemoteHaru();

  function syncContextWindowSelect(sel, rawTokens, { compact = false, remoteOverride = null, backendOverride = null, modelOverride = null } = {}) {
    if (!sel) return;
    const backend = backendOverride || state.project?.serving?.backend || "haru_vllm";
    if (isCloudBackend(backend)) {
      sel.replaceChildren?.(h("option", {
        value: "131072",
        selected: true,
        text: compact ? "Cloud Live (128K)" : "Cloud Live API (128K · managed by Google)",
      }));
      sel.value = "131072";
      return;
    }
    const allowAll = !hasGpu() || (remoteOverride !== null ? Boolean(remoteOverride) : hasRemoteHaru());
    if (isFishRealtimeBackend(backend)) {
      const baseFish = state.boot?.fish_realtime_context_options || FISH_REALTIME_CONTEXT_OPTIONS;
      const peak = allowAll ? 131072 : fishGpuPeakContextTokens();
      const cur = Math.max(4096, Math.min(allowAll ? 131072 : peak, Number(rawTokens || 16384)));
      const opts = baseFish.map((o) => ({ ...o, supported: allowAll ? true : Boolean(o.tokens <= peak) }));
      if (!opts.some((o) => Number(o.tokens) === cur)) {
        opts.unshift({ tokens: cur, label: `${formatCtxK(cur)} tokens`, supported: true });
      }
      sel.replaceChildren?.(...opts.map((o) => {
        const label = compact
          ? `Ctx ${formatCtxK(o.tokens)}${o.supported ? "" : " (locked)"}`
          : (o.supported ? o.label : `${o.label} [GPU limit]`);
        return h("option", {
          value: String(o.tokens),
          selected: Number(o.tokens) === cur,
          disabled: !o.supported,
          text: label,
        });
      }));
      sel.value = String(cur);
      return;
    }
    if (isMiniCpmBackend(backend)) {
      const baseMc = state.boot?.minicpm_context_options || MINICPM_CONTEXT_OPTIONS;
      const peak = allowAll ? 65536 : minicpmGpuPeakContextTokens();
      const cur = Math.max(4096, Math.min(allowAll ? 65536 : peak, Number(rawTokens || 16384)));
      const opts = baseMc.map((o) => ({ ...o, supported: allowAll ? true : Boolean(o.tokens <= peak) }));
      if (!opts.some((o) => Number(o.tokens) === cur)) {
        opts.unshift({ tokens: cur, label: `${formatCtxK(cur)} tokens`, supported: true });
      }
      sel.replaceChildren?.(...opts.map((o) => {
        const label = compact
          ? `Ctx ${formatCtxK(o.tokens)}${o.supported ? "" : " (locked)"}`
          : (o.supported ? o.label : `${o.label} [GPU limit]`);
        return h("option", {
          value: String(o.tokens),
          selected: Number(o.tokens) === cur,
          disabled: !o.supported,
          text: label,
        });
      }));
      sel.value = String(cur);
      return;
    }
    if (isAmphionBackend(backend)) {
      const modelId = modelOverride || state.project?.serving?.model_path || "AmphionLive/AmphionLive-1.0-9B";
      const modelCap = amphionModelMaxSlots(modelId);
      const peak = allowAll ? modelCap : amphionGpuPeakSlots(modelId);
      const cur = Number(rawTokens || 16384);
      const effective = Math.max(8192, Math.min(allowAll ? modelCap : peak, cur));
      const opts = AMPHION_CONTEXT_OPTIONS
        .filter((o) => o.tokens <= modelCap)
        .map((o) => ({ ...o, supported: allowAll ? true : Boolean(o.tokens <= peak) }));
      if (!opts.some((o) => Number(o.tokens) === effective)) {
        opts.unshift({ tokens: effective, label: `${formatCtxK(effective)} slots`, supported: true });
      }
      sel.replaceChildren?.(...opts.map((o) => {
        const label = compact
          ? `Ctx ${formatCtxK(o.tokens)}${o.supported ? "" : " (locked)"}`
          : (o.supported ? o.label : `${o.label} [GPU limit]`);
        return h("option", {
          value: String(o.tokens),
          selected: Number(o.tokens) === effective,
          disabled: !o.supported,
          text: label,
        });
      }));
      sel.value = String(effective);
      return;
    }
    const peak = gpuPeakContextTokens();
    const cur = Number(rawTokens || 32768);
    const effective = allowAll ? cur : Math.min(cur, peak);
    const baseOpts = state.boot?.haru_context_options || [
      { tokens: 8192, minutes: 18.2, label: "8K (~18 min · low VRAM)", supported: true },
      { tokens: 16384, minutes: 36.4, label: "16K (~36 min · compact)", supported: true },
      { tokens: 32768, minutes: 72.8, label: "32K (~72 min · default / 96 GB peak)", supported: true },
      { tokens: 65536, minutes: 145.6, label: "64K (~2.4 hr · H200 / B200 / B300)", supported: peak >= 65536 },
      { tokens: 131072, minutes: 291.3, label: "128K (~4.8 hr · H200 / B200 / B300)", supported: peak >= 131072 },
      { tokens: 262144, minutes: 582.5, label: "256K (~9.7 hr · B200 / B300 peak)", supported: peak >= 262144 },
    ];
    const opts = baseOpts.map((o) => ({
      ...o,
      supported: allowAll ? true : Boolean(o.tokens <= peak),
    }));
    if (!opts.some((o) => Number(o.tokens) === effective)) {
      opts.unshift({
        tokens: effective,
        minutes: Math.round((effective / 450) * 10) / 10,
        label: `${formatCtxK(effective)} (${effective} tokens)`,
        supported: true,
      });
    }
    sel.replaceChildren?.(...opts.map((o) => {
      const label = compact
        ? `Ctx ${formatCtxK(o.tokens)}${o.supported ? "" : " (locked)"}`
        : (o.supported ? o.label : `${o.label} [GPU limit]`);
      return h("option", {
        value: String(o.tokens),
        selected: Number(o.tokens) === effective,
        disabled: !o.supported,
        text: label,
      });
    }));
  }

  function updateContextWindowHint(rawTokens, { remoteOverride = null, backendOverride = null, modelOverride = null } = {}) {
    const hint = $("serving-context-hint");
    if (!hint) return;
    const backend = backendOverride || state.project?.serving?.backend || "haru_vllm";
    const isRemote = remoteOverride !== null ? Boolean(remoteOverride) : hasRemoteHaru();
    if (isFishRealtimeBackend(backend)) {
      const peak = fishGpuPeakContextTokens();
      hint.textContent = isRemote || !hasGpu()
        ? "Fish Realtime1-Mini Thinker context (8K–128K tokens, hybrid DeltaNet + 10 full-attn layers, paired with S2-Pro TTS)."
        : `Fish Realtime1-Mini Thinker context: peak ${formatCtxK(peak)} on this GPU (96 GB: 32K, H200/B200/B300 or 2× GPU: 128K).`;
      return;
    }
    if (isAmphionBackend(backend)) {
      const modelId = modelOverride || $("serving-model")?.value || state.project?.serving?.model_path || "AmphionLive/AmphionLive-1.0-9B";
      const modelCap = amphionModelMaxSlots(modelId);
      const peak = amphionGpuPeakSlots(modelId);
      if (isRemote || !hasGpu()) {
        hint.textContent = `AmphionLive Thinker cache (--max-slots up to ${formatCtxK(modelCap)} native, plus automatic continuation).`;
      } else {
        hint.textContent = `AmphionLive Thinker cache: peak ${formatCtxK(peak)} on this GPU (model native max ${formatCtxK(modelCap)}).`;
      }
      return;
    }
    const peak = gpuPeakContextTokens();
    const cur = Number(rawTokens || 32768);
    if (!hasGpu()) {
      hint.textContent = "Workshop CPU mode · Studio GPU enforces its peak at launch (96 GB: 32K, H200: 128K, B200/B300: 256K).";
      return;
    }
    if (isRemote) {
      hint.textContent = "Remote Haru URL · all context windows unlocked.";
      return;
    }
    const prof = (state.vram?.gpu_profile || state.boot?.gpu_profile || "default").toUpperCase();
    const gpuLabel = prof === "DEFAULT" ? "RTX PRO 6000 (96 GB)" : prof;
    const clampNote = cur > peak ? ` · project ${formatCtxK(cur)} capped to ${formatCtxK(peak)} locally` : "";
    hint.textContent = `Peak on ${gpuLabel}: ${formatCtxK(peak)}${clampNote}`;
  }

  function syncServingPopoverForBackend(backend, { switchDefaults = false } = {}) {
    const amp = isAmphionBackend(backend);
    const fish = isFishRealtimeBackend(backend);
    const mc = isMiniCpmBackend(backend);
    const gemLive = isGeminiLiveBackend(backend);
    const gemDuplex = isGeminiLiveDuplexBackend(backend);
    const titleEl = $("serving-engine-title");
    if (titleEl) {
      titleEl.textContent = amp
        ? "AmphionLive-1.0 Serving Engine"
        : (fish
          ? "Fish Audio Realtime1-Mini Serving Engine"
          : (mc
            ? "MiniCPM-o 5.5 Omni Serving Engine"
            : (gemLive
              ? "Gemini Live 1 (Cloud API)"
              : (gemDuplex ? "Gemini Live Duplex 1 (Cloud API)" : "Haru-122B Serving Engine"))));
    }
    const rateEl = $("serving-engine-rate");
    if (rateEl) {
      rateEl.textContent = amp
        ? "12.5 Hz full-duplex · Timed beats"
        : (fish
          ? "Audio Thinker + S2-Pro · Timed beats"
          : (mc
            ? "1 Hz Omni Full-Duplex · Vision + Audio + Token2wav · Timed beats"
            : (gemLive
              ? "Cloud Live API · 24 kHz PCM · Timed beats · No GPU"
              : (gemDuplex ? "Cloud Full-Duplex · 24 kHz PCM · Embedded beats · No GPU" : "7.5 Hz full-duplex · Embedded beats"))));
    }
    const urlLabel = $("serving-url-label");
    if (urlLabel) {
      urlLabel.textContent = amp
        ? "Endpoint URL (blank = local managed amphion_live)"
        : (fish
          ? "Thinker Endpoint URL (blank = local managed fish_realtime1_mini)"
          : (mc
            ? "Endpoint URL (blank = local managed minicpm_o on h3-serve)"
            : (gemLive || gemDuplex
              ? "Custom WebSocket Endpoint (optional · blank = Google Gemini API)"
              : "Endpoint URL (blank = local managed h3-serve)")));
    }
    const urlInput = $("serving-url");
    if (urlInput) {
      urlInput.placeholder = amp
        ? "ws://127.0.0.1:8765"
        : (fish
          ? "http://127.0.0.1:8093"
          : (mc
            ? "ws://127.0.0.1:8094"
            : (gemLive || gemDuplex ? "Auto (Gemini Live API via API key)" : "http://127.0.0.1:8098")));
    }
    const modelInput = $("serving-model");
    if (modelInput) modelInput.placeholder = defaultModelForBackend(backend);
    const presetsEl = $("haru-model-presets");
    if (presetsEl?.replaceChildren) {
      presetsEl.replaceChildren(...modelsForBackend(backend).map((m) =>
        h("option", { value: m.id, text: m.label }),
      ));
    }
    if (switchDefaults) {
      const portEl = $("serving-port");
      const curPort = Number(portEl?.value || 0);
      if (portEl && (!curPort || curPort === 8098 || curPort === 8097 || curPort === 8765 || curPort === 8093 || curPort === 8094 || curPort === 443)) {
        portEl.value = String(defaultPortForBackend(backend));
      }
      if (modelInput && isKnownModelForOtherBackend(modelInput.value, backend)) {
        modelInput.value = defaultModelForBackend(backend);
      }
    }
    const remote = Boolean(($("serving-url")?.value || "").trim()) || isCloudBackend(backend);
    const curModel = modelInput?.value || state.project?.serving?.model_path || defaultModelForBackend(backend);
    const curCtx = Number($("serving-context-window")?.value || state.project?.serving?.max_model_len || defaultContextForBackend(backend));
    syncContextWindowSelect($("serving-context-window"), curCtx, { remoteOverride: remote, backendOverride: backend, modelOverride: curModel });
    updateContextWindowHint(curCtx, { remoteOverride: remote, backendOverride: backend, modelOverride: curModel });
  }
  const canRunHaru = () => hasGpu() || hasRemoteHaru() || isCloudBackend();
  const isJobActive = () => Boolean(state.activeRun?.active);
  const isBusy = (op = null) => (op ? state.busyOps.has(op) : state.busyOps.size > 0);
  const NO_GPU_TIP = "Requires Studio (GPU). Save your changes here in Workshop, then open or push this project in Studio.";
  const NO_HARU_TIP = "Requires Studio (GPU) or a configured remote Haru Server URL. Save your notes here in Workshop, then render in Studio.";
  const JOB_BUSY_TIP = "Wait for the active background job to finish (or click Interrupt).";

  const SFX_ROLE_LABELS = {
    intro_stinger: "Intro",
    intro_bed: "Intro Bed",
    chapter_transition: "Transition",
    reveal_accent: "Reveal",
    comic_sting: "Comic",
    story_foley: "Foley",
    underscore_bed: "Underscore",
    ambience_bed: "Ambience",
    outro_stinger: "Outro",
    outro_bed: "Outro Bed",
  };

  const WORKSPACE_STORAGE_KEY = "h3_podcast_workspace_state";
  function saveWorkspacePrefs() {
    try {
      if (!window.localStorage || !state.project) return;
      window.localStorage.setItem(WORKSPACE_STORAGE_KEY, JSON.stringify({
        project_id: state.project.project_id,
        step: state.step,
        sceneIdx: state.sceneIdx,
      }));
    } catch { /* ignore */ }
  }
  function loadWorkspacePrefs() {
    try {
      const raw = window.localStorage?.getItem(WORKSPACE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch {
      return null;
    }
  }

  function scheduleAutoSave() {
    if (typeof setTimeout !== "function" || typeof clearTimeout !== "function") return;
    if (state.autoSaveTimer) clearTimeout(state.autoSaveTimer);
    state.autoSaveTimer = setTimeout(() => {
      state.autoSaveTimer = null;
      if (!state.dirty || !state.project || isJobActive() || pendingSave) return;
      persistProject().catch(() => {});
    }, 900);
  }

  function markDirty() {
    state.dirty = true;
    const el = $("save-state");
    if (el) el.textContent = "Unsaved edits";
    $("btn-save-script")?.classList.add("is-dirty");
    scheduleAutoSave();
  }

  function clearDirty() {
    state.dirty = false;
    if (state.autoSaveTimer && typeof clearTimeout === "function") {
      clearTimeout(state.autoSaveTimer);
      state.autoSaveTimer = null;
    }
    $("btn-save-script")?.classList.remove("is-dirty");
  }

  async function flushDirty() {
    const id = state.project?.project_id;
    if (pendingSave) await pendingSave;
    if (state.project?.project_id !== id) throw new Error("Episode changed during save.");
    if (state.dirty && state.project) await persistProject();
    if (state.project?.project_id !== id || state.dirty) throw new Error("Episode changed during save. Please retry.");
  }

  function fmtElapsed(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}:${rem < 10 ? "0" : ""}${rem}`;
  }

  function activeScene() {
    const scenes = state.project?.scenes || [];
    if (!scenes.length) return null;
    if (state.sceneIdx >= scenes.length) state.sceneIdx = scenes.length - 1;
    if (state.sceneIdx < 0) state.sceneIdx = 0;
    return scenes[state.sceneIdx];
  }

  function stopElapsedClock() {
    clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
    state.progressStartedAt = 0;
  }

  function showRunProgress(status, logText = "", meta = "", opts = {}) {
    const banner = $("run-progress-banner");
    const title = $("run-progress-title");
    const stageEl = $("run-progress-stage");
    const metaEl = $("run-progress-meta");
    const elapsedEl = $("run-progress-elapsed");
    const barEl = $("run-progress-bar");
    const trackEl = $("run-progress-track");
    const intBtn = $("btn-banner-interrupt");
    const logEl = $("run-progress-log");
    if (!banner || !title || !logEl) return;
    if (status) {
      title.textContent = String(status);
      if (stageEl) stageEl.textContent = String(opts.stage || state.activeRun?.progress?.stage || state.activeRun?.kind || "Working");
      const pct = typeof opts.percent === "number" ? Math.max(0, Math.min(100, Math.round(opts.percent))) : null;
      const countText = opts.current !== undefined && opts.total ? `${opts.current}/${opts.total}` : "";
      const metaBits = [meta, countText, pct !== null ? `${pct}%` : ""].filter(Boolean);
      if (metaEl) metaEl.textContent = metaBits.join(" · ");
      if (barEl && trackEl) {
        if (pct !== null) {
          barEl.classList.remove("is-indeterminate");
          barEl.style.width = `${Math.max(4, pct)}%`;
          trackEl.setAttribute("aria-valuenow", String(pct));
        } else {
          barEl.classList.add("is-indeterminate");
          barEl.style.width = "";
          trackEl.removeAttribute("aria-valuenow");
        }
      }
      if (intBtn) intBtn.hidden = !isJobActive();
      const started = Number(opts.startedAt || state.activeRun?.progress?.started_at || 0);
      if (!state.progressStartedAt || (started > 0 && Math.abs(state.progressStartedAt - started * 1000) > 2000)) {
        state.progressStartedAt = started > 0 ? started * 1000 : Date.now();
      }
      if (elapsedEl) {
        const tickElapsed = () => {
          elapsedEl.textContent = fmtElapsed((Date.now() - state.progressStartedAt) / 1000);
        };
        tickElapsed();
        if (!state.elapsedTimer) {
          state.elapsedTimer = setInterval(tickElapsed, 1000);
        }
      }
      banner.hidden = false;
      if (logText) {
        logEl.textContent = String(logText);
        logEl.hidden = false;
        logEl.scrollTop = logEl.scrollHeight;
      } else {
        logEl.hidden = true;
      }
    } else {
      stopElapsedClock();
      banner.hidden = true;
      if (elapsedEl) elapsedEl.textContent = "";
      if (intBtn) intBtn.hidden = true;
      logEl.textContent = "";
      logEl.hidden = true;
    }
  }

  async function withBusyOp(opName, btnId, workingLabel, fn, { bannerStage = "", bannerText = "" } = {}) {
    if (state.busyOps.has(opName)) return undefined;
    state.busyOps.add(opName);
    const btn = btnId ? $(btnId) : null;
    const origText = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      if (workingLabel) btn.textContent = workingLabel;
    }
    if (bannerText && !isJobActive()) {
      showRunProgress(bannerText, "", "", { stage: bannerStage || "Working", percent: null });
    }
    renderAll();
    try {
      return await fn();
    } finally {
      state.busyOps.delete(opName);
      if (btn && origText) btn.textContent = origText;
      if (bannerText && !isJobActive()) {
        showRunProgress("");
      }
      renderAll();
    }
  }

  function showRunError(message) {
    const banner = $("run-error-banner");
    const pre = $("run-error-text");
    if (!banner || !pre) return;
    if (message) {
      pre.textContent = String(message);
      banner.hidden = false;
    } else {
      pre.textContent = "";
      banner.hidden = true;
    }
  }

  function stopPollingRun() {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  function _progressOptsFromRun(run, fallbackStage = "") {
    const p = run?.progress || {};
    return {
      stage: p.stage || fallbackStage || run?.kind || "Working",
      percent: typeof p.percent === "number" ? p.percent : null,
      current: p.current,
      total: p.total,
      startedAt: p.started_at,
    };
  }

  async function waitForRun(runId, { initialStatus = "Working…", metaLabel = "", isCancelled = () => false, onProgress = null } = {}) {
    state.activeRun = { id: runId, active: true };
    $("run-pill").hidden = false;
    $("run-status-text").textContent = initialStatus;
    showRunProgress(initialStatus, "", metaLabel, { stage: metaLabel || "Working" });
    renderAll();
    while (!isCancelled()) {
      await new Promise((resolve) => setTimeout(resolve, 900));
      if (isCancelled()) return null;
      const res = await api.request("GET", `/runs/${encodeURIComponent(runId)}`);
      if (isCancelled()) return null;
      const run = res.run;
      if (res.vram) {
        state.vram = res.vram;
        renderVramPill();
      }
      state.activeRun = run;
      if (run.error) {
        showRunError(run.error);
        renderAll();
        throw new Error(run.error);
      }
      if (!run.active) {
        renderAll();
        return run;
      }
      const statusText = run.status || "Working…";
      $("run-status-text").textContent = statusText;
      showRunProgress(statusText, run.log || "", metaLabel || "", _progressOptsFromRun(run, metaLabel));
      if (typeof onProgress === "function") onProgress(run);
    }
    return null;
  }

  async function startProjectRun(path, body) {
    const projectId = state.project.project_id;
    const key = `launch:${projectId}`;
    if (isJobActive() || state.busyOps.has(key)) return false;
    state.busyOps.add(key);
    try {
      await flushDirty();
      if (isJobActive() || state.project?.project_id !== projectId) return false;
      const { run } = await api.post(projectUrl(path), body);
      if (state.project?.project_id !== projectId) return false;
      state.activeRun = run;
      startPollingRun(run.id);
      return true;
    } finally {
      state.busyOps.delete(key);
    }
  }

  function startPollingRun(runId) {
    stopPollingRun();
    showRunError("");
    state.activeRun = { ...(state.activeRun || {}), id: runId, active: true };
    state.lastRunRevision = Number(state.activeRun?.revision ?? -1);
    $("run-pill").hidden = false;
    showRunProgress(state.activeRun?.status || "Starting job…", "", "", _progressOptsFromRun(state.activeRun));
    renderAll();
    let polling = false;
    let failures = 0;
    const projectId = state.project?.project_id;
    const timer = setInterval(async () => {
      if (polling || state.pollTimer !== timer) return;
      polling = true;
      try {
        const res = await api.request("GET", `/runs/${encodeURIComponent(runId)}`);
        if (state.pollTimer !== timer) return;
        const run = res.run;
        if (res.vram) {
          state.vram = res.vram;
          renderVramPill();
        }
        const prevActiveScenes = JSON.stringify(state.activeRun?.progress?.active_scenes || []);
        state.activeRun = run;
        const statusText = run.status || "Working…";
        $("run-status-text").textContent = statusText;
        if (run.active) {
          showRunProgress(statusText, run.log || "", "", _progressOptsFromRun(run));
          const nextActiveScenes = JSON.stringify(run.progress?.active_scenes || []);
          const revChanged = typeof run.revision === "number" && run.revision > state.lastRunRevision;
          if (revChanged && state.project) {
            const fresh = await api.request("GET", projectUrl("/project"));
            if (state.pollTimer !== timer || state.project?.project_id !== projectId) return;
            state.lastRunRevision = run.revision;
            setProjectPayload(fresh, { keepPolling: true, preserveEdits: true });
          } else if (prevActiveScenes !== nextActiveScenes) {
            if (state.step === "render") renderStep3Render();
            if (state.step === "align") renderStep4Align();
          }
        } else {
          const [fresh, spk, lib] = await Promise.all([
            api.request("GET", projectUrl("/project")),
            run.kind === "voice_design" ? api.request("GET", "/speakers").catch(() => null) : null,
            run.kind === "music" ? api.request("GET", "/music-library").catch(() => null) : null,
          ]);
          if (state.pollTimer !== timer || state.project?.project_id !== projectId) return;
          stopPollingRun();
          $("run-pill").hidden = true;
          showRunProgress("");
          if (run.error) {
            showRunError(run.error);
            toast(run.error.split("\n")[0], true);
          } else if (run.message) {
            showRunError("");
            toast(run.message);
          }
          if (state.boot && spk) state.boot.speakers = spk.speakers;
          if (Array.isArray(lib?.music_library)) state.musicLibrary = lib.music_library;
          setProjectPayload(fresh, { preserveEdits: true });
          if (run.kind === "music") notifyMusicLibraryChanged();
        }
        failures = 0;
      } catch (err) {
        if (state.pollTimer !== timer || ++failures < 3) return;
        stopPollingRun();
        showRunError(err.message || "Unable to refresh generation progress.");
        state.activeRun = null;
        $("run-pill").hidden = true;
        showRunProgress("");
        renderAll();
      } finally {
        polling = false;
      }
    }, 900);
    state.pollTimer = timer;
  }

  function populateLanguageSelect(sel, { includeAuto = false, includeInherit = false, projectLang = "" } = {}) {
    if (!sel) return;
    const langs = state.boot?.languages || [
      { code: "en", label: "English" },
      { code: "zh", label: "中文 (Chinese)" },
      { code: "ja", label: "日本語 (Japanese)" },
      { code: "ko", label: "한국어 (Korean)" },
      { code: "es", label: "Español (Spanish)" },
      { code: "fr", label: "Français (French)" },
      { code: "de", label: "Deutsch (German)" },
      { code: "pt", label: "Português (Portuguese)" },
      { code: "ru", label: "Русский (Russian)" },
    ];
    const opts = [];
    if (includeAuto) opts.push(h("option", { value: "auto", text: "Auto-detect" }));
    if (includeInherit) {
      const tag = projectLang && projectLang !== "auto" ? projectLang.toUpperCase() : "Auto";
      opts.push(h("option", { value: "", text: `Inherit (${tag})` }));
    }
    for (const item of langs) {
      opts.push(h("option", { value: item.code, text: item.label }));
    }
    sel.replaceChildren(...opts);
  }

  function renderLanguageWarnings() {
    const warnings = state.languageWarnings || [];
    const text = warnings.join(" ");
    for (const id of ["speakers-lang-warning", "render-lang-warning", "live-lang-warning"]) {
      const el = $(id);
      if (!el) continue;
      if (text) {
        el.textContent = `Language mismatch: ${text}`;
        el.hidden = false;
      } else {
        el.textContent = "";
        el.hidden = true;
      }
    }
  }

  const currentWriterPayload = () => ({ backend: "global" });

  const renderGlobalLlmBanner = () => {
    const box = $("podcast-llm-banner");
    if (!box) return;
    box.replaceChildren(activeLlmBanner(state.boot?.global_llm, {
      note: "Script planner, SFX cues, and Live scenario writer use the global LLM configured in System.",
      onFallback: toast,
    }));
  };

  const mixer = window.H3PodcastMixer.createMixer({ $, h, toast, fmtTime, getState: () => state });
  const podcastAvatarPicker = window.H3AvatarPicker?.createPicker({ apiBase: "/podcast/api" });
  function showStageLoadState(canvas, id, loading, error) {
    // Keep the selected portrait visible until the animated layers are ready.
    canvas.style.backgroundImage = podcastAvatarPicker && id && (loading || error)
      ? `url("${podcastAvatarPicker?.thumbUrl(id)}")` : "";
    canvas.setAttribute("aria-busy", String(loading));
    const slot = canvas.parentElement;
    slot.querySelector(".avatar-retry")?.remove();
    if (error) {
      slot.append(h("button", {
        type: "button", class: "btn btn-xs avatar-retry", text: "Retry",
        title: error.message, "aria-label": `Retry avatar animation for ${id}`,
        onclick: () => {
          window.H3PodcastAvatar.invalidatePuppet(id);
          syncAvatarStages();
        },
      }));
    }
  }
  const mixAvatarStage = (window.H3PodcastAvatar && $("mix-avatar-a") && $("mix-avatar-b"))
    ? window.H3PodcastAvatar.createDualHostStage({
      canvasA: $("mix-avatar-a"),
      canvasB: $("mix-avatar-b"),
      onLoadState: showStageLoadState,
    })
    : null;
  const liveAvatarStage = (window.H3PodcastAvatar && $("live-avatar-a") && $("live-avatar-b"))
    ? window.H3PodcastAvatar.createDualHostStage({
      canvasA: $("live-avatar-a"),
      canvasB: $("live-avatar-b"),
      onLoadState: showStageLoadState,
    })
    : null;
  const liveSim = window.H3PodcastLive.createLiveController({
    $,
    h,
    api,
    toast,
    guard,
    fmtTime,
    copyText,
    getState: () => state,
    getActiveScene: activeScene,
    setActiveSceneId: (sceneId) => {
      const scenes = state.project?.scenes || [];
      const idx = scenes.findIndex((s) => s.scene_id === sceneId);
      if (idx >= 0) state.sceneIdx = idx;
    },
    populateLanguageSelect,
    renderLanguageWarnings,
    setProjectPayload,
    showRunProgress,
    showRunError,
    stopMixer: (reset) => mixer.stop(reset),
    currentWriterPayload,
    bindTabs,
    waitForRun,
    flushDirty,
    avatarStage: liveAvatarStage,
  });

  let avatarTrackLoadedKey = "";
  let avatarTrackInflightKey = "";

  function defaultAvatarCfg(role) {
    return {
      enabled: true,
      avatar_id: role === "host_a" ? "host-ren" : "host-rin",
      flip_x: false,
      scale: 1.0,
    };
  }

  function ensureHostAvatarCfg(cfg, role) {
    if (!cfg.avatar || typeof cfg.avatar !== "object") {
      cfg.avatar = defaultAvatarCfg(role);
    }
    return cfg.avatar;
  }

  function syncAvatarStages() {
    if (!state.project) return;
    const spkA = state.project.speakers.host_a;
    const spkB = state.project.speakers.host_b;
    const stageHost = (speaker, role) => {
      const cfg = ensureHostAvatarCfg(speaker, role);
      return { ...cfg, asset_rev: podcastAvatarPicker?.findAvatar(cfg.avatar_id)?.asset_rev };
    };
    const avA = stageHost(spkA, "host_a");
    const avB = stageHost(spkB, "host_b");
    if ($("mix-avatar-label-a")) $("mix-avatar-label-a").textContent = spkA.name || "Host A";
    if ($("mix-avatar-label-b")) $("mix-avatar-label-b").textContent = spkB.name || "Host B";
    if ($("live-avatar-label-a")) $("live-avatar-label-a").textContent = spkA.name || "Host A";
    if ($("live-avatar-label-b")) $("live-avatar-label-b").textContent = spkB.name || "Host B";
    mixAvatarStage?.setHosts(avA, avB);
    liveAvatarStage?.setHosts(avA, avB);
  }

  async function ensureOfflineAvatarTracks(force = false) {
    if (!mixAvatarStage || !state.project) return;
    if (!state.exports?.track_1_host_a || !state.exports?.track_2_host_b) {
      mixAvatarStage.setOfflineTrack(null);
      avatarTrackLoadedKey = "";
      if ($("mix-avatar-sync-badge")) $("mix-avatar-sync-badge").textContent = "Build 4-Bus Mix for 30 Hz Lip-Sync";
      return;
    }
    const stamp = state.mixStamp || "";
    const wCount = (state.timeline?.words || []).length;
    const key = `${state.project.project_id}:${stamp}:${wCount}`;
    if (!force && (avatarTrackLoadedKey === key || avatarTrackInflightKey === key)) return;
    avatarTrackInflightKey = key;
    if ($("mix-avatar-sync-badge")) $("mix-avatar-sync-badge").textContent = "Analyzing 30 Hz Lip-Sync…";
    try {
      const vq = stamp ? `&v=${encodeURIComponent(stamp)}` : "";
      const tr = await api.request("GET", `${projectUrl("/project/avatar-tracks")}${vq}`);
      if (avatarTrackInflightKey !== key) return;
      mixAvatarStage.setOfflineTrack(tr, state.timeline?.words);
      avatarTrackLoadedKey = key;
      if ($("mix-avatar-sync-badge")) {
        $("mix-avatar-sync-badge").textContent = wCount > 0 ? "30 Hz Word + Audio Lip-Sync" : "30 Hz Audio Lip-Sync";
      }
    } catch {
      if (avatarTrackInflightKey === key && $("mix-avatar-sync-badge")) {
        $("mix-avatar-sync-badge").textContent = "Live WebAudio Lip-Sync";
      }
    } finally {
      if (avatarTrackInflightKey === key) avatarTrackInflightKey = "";
    }
  }

  if (mixAvatarStage) {
    mixAvatarStage.startLoop(() => {
      const fb = mixer.playing ? mixer.sampleFallbackMouths() : { a: 0, b: 0 };
      return {
        mode: "offline",
        playing: mixer.playing,
        playheadSec: mixer.playing ? mixer.currentPlayheadSec() : mixer.offsetSec,
        fallbackMouthA: fb.a,
        fallbackMouthB: fb.b,
      };
    });
  }

  if (liveAvatarStage) {
    liveAvatarStage.startLoop(() => ({
      mode: "live",
      active: liveSim.active,
      audioClockSec: liveSim.getHeardAudioClockSec(),
    }));
  }

  function setProjectPayload(data, { keepPolling = false, preserveEdits = false, draft = null } = {}) {
    const switched = data.project && data.project.project_id !== state.project?.project_id;
    if (switched) {
      stopPollingRun();
      clearDirty();
      state.showCardPreview = false;
      $("run-pill").hidden = true;
      showRunProgress("");
      mixer.stop(true);
      stopTakePreview();
      stopRefinePreview();
      stopContextPreview();
      state.refineProposals = {};
      state.autoMixAttemptKey = "";
      syncAudioSrc($("audio-scene-a"), "", "");
      syncAudioSrc($("audio-scene-b"), "", "");
      syncAudioSrc($("audio-scene-sfx"), "", "");
      syncAudioSrc($("cue-edit-audio"), "", "");
      liveSim.resetForProjectSwitch();
      mixer.syncFromProject(data.project);
      state.plannerOpen = (data.project.scenes || []).length === 0;
    }
    if ("live_take_id" in data && (switched || !liveSim.active)) liveSim.takeId = data.live_take_id;
    if (data.projects) state.projects = data.projects;
    if (data.speakers && state.boot) state.boot.speakers = data.speakers;
    if (data.project) {
      state.project = draft || (preserveEdits && state.dirty && !switched
        ? mergeProjectEdits(state.savedProject, state.project, data.project)
        : structuredClone(data.project));
      state.savedProject = data.project;
    }
    if (data.timeline) state.timeline = data.timeline;
    if (data.sfx_resolved) state.sfxResolved = data.sfx_resolved;
    if (data.exports) {
      if (state.mixStamp && !data.mix_stamp && "mix_stamp" in data) {
        mixer.stop(true);
        mixer.invalidateCache();
        avatarTrackInflightKey = "";
        avatarTrackLoadedKey = "";
      }
      state.exports = data.exports;
    }
    if ("music_ready" in data) state.musicReady = Boolean(data.music_ready);
    if (Array.isArray(data.music_library)) state.musicLibrary = data.music_library;
    if ("mix_stamp" in data) state.mixStamp = data.mix_stamp || "";
    if (data.vram) state.vram = data.vram;
    if ("script_language" in data) state.scriptLanguage = data.script_language || "en";
    if ("language_warnings" in data) state.languageWarnings = data.language_warnings || [];
    if ("active_run" in data) state.activeRun = data.active_run;
    if (state.activeRun?.active && !keepPolling && !state.pollTimer) return startPollingRun(state.activeRun.id);
    renderAll();
  }

  const PERSISTED_KEYS = [
    "title",
    "language",
    "relationship",
    "topic_or_draft",
    "input_mode",
    "export_sample_rate",
    "serving",
    "speakers",
    "sfx_bus",
    "music_bus",
    "scenes",
  ];

  function mergeProjectEdits(base, local, fresh) {
    const merged = { ...fresh };
    const changed = (a, b) => JSON.stringify(a) !== JSON.stringify(b);
    for (const key of PERSISTED_KEYS) {
      if (key !== "scenes" && changed(local[key], base[key])) merged[key] = local[key];
    }
    const byId = (scenes) => new Map(scenes.map((scene) => [scene.scene_id, scene]));
    const savedScenes = byId(base.scenes);
    const localScenes = byId(local.scenes);
    const freshScenes = byId(fresh.scenes);
    const idsEdited = changed([...savedScenes.keys()], [...localScenes.keys()]);
    const addedOnServer = [...freshScenes.keys()].filter((id) => !savedScenes.has(id) && !localScenes.has(id));
    const ids = idsEdited ? [...localScenes.keys(), ...addedOnServer] : [...freshScenes.keys()];
    merged.scenes = ids.flatMap((id) => {
      const before = savedScenes.get(id);
      const edited = localScenes.get(id);
      const incoming = freshScenes.get(id);
      if (!before) return [edited || incoming];
      if (!incoming) return [];
      const scene = { ...incoming };
      for (const key of Object.keys(edited)) {
        if (changed(edited[key], before[key])) scene[key] = edited[key];
      }
      return [scene];
    });
    return structuredClone(merged);
  }

  let pendingSave = null;

  function persistProject(patch = null) {
    const id = state.project?.project_id;
    const write = () => {
      if (state.project?.project_id === id) return saveProjectNow(patch);
    };
    const task = pendingSave ? pendingSave.then(write, write) : write();
    pendingSave = task;
    const release = () => { if (pendingSave === task) pendingSave = null; };
    task.then(release, release);
    return task;
  }

  function saveProjectNow(patch) {
    if (!state.project) return Promise.resolve();
    $("save-state").textContent = "Saving…";
    const body = patch || Object.fromEntries(PERSISTED_KEYS.map((k) => [k, state.project[k]]));
    const submitted = structuredClone(state.project);
    return api.request("PATCH", `/project?id=${encodeURIComponent(submitted.project_id)}`, body).then((data) => {
      if (state.project?.project_id !== submitted.project_id) return;
      const base = { ...state.savedProject };
      for (const key of Object.keys(body)) base[key] = submitted[key];
      const merged = mergeProjectEdits(base, state.project, data.project);
      const pending = JSON.stringify(merged) !== JSON.stringify(data.project);
      $("save-state").textContent = pending ? "Unsaved edits" : "Saved";
      if (pending) markDirty();
      else clearDirty();
      setProjectPayload(data, { draft: merged });
    }, (err) => {
      if (state.project?.project_id === submitted.project_id) {
        $("save-state").textContent = "Save failed";
      }
      throw err;
    });
  }

  // --- Rendering ---

  function renderVramPill() {
    const v = state.vram || state.boot?.vram || {};
    const pill = $("vram-pill");
    const backend = v.backend || state.project?.serving?.backend || "haru_vllm";
    const engName = engineDisplayName(backend);
    const haruState = v.haru_state || "evicted";
    const isStarting = haruState === "starting";
    const isWarm = haruState === "warm";
    const gpuAvail = hasGpu();
    pill.classList.toggle("is-warm", isWarm || isStarting);
    const vramRow = $("vram-engine-row-label");
    if (vramRow) vramRow.textContent = `Step 3 · ${engName} (${backend})`;
    const btnLbl = $("serving-btn-label");
    if (btnLbl) btnLbl.textContent = `${engName} Server`;
    const evictBtn = $("btn-evict-haru");
    if (evictBtn) {
      evictBtn.textContent = isAmphionBackend(backend)
        ? "Stop / Evict AmphionLive"
        : (isFishRealtimeBackend(backend) ? "Stop / Evict Fish Realtime1-Mini" : "Sleep / Evict Haru");
    }
    const vramUsage = v.total_gib ? `${v.used_gib}/${v.total_gib} GiB` : (gpuAvail ? "Ready" : "CPU mode");
    if (!gpuAvail) {
      $("vram-label").textContent = hasRemoteHaru()
        ? `Workshop · Remote ${engName}`
        : "Workshop · CPU (0 GB GPU)";
      $("vram-usage-detail").textContent = "CPU Workshop";
      $("vram-haru-state").textContent = hasRemoteHaru() ? `remote (${v.haru_state || "ready"})` : "Studio GPU only";
    } else {
      const reqCtxK = Math.round((v.context_tokens || defaultContextForBackend(backend)) / 1024);
      const runCtxK = v.running_context_tokens ? Math.round(v.running_context_tokens / 1024) : null;
      const needsRestart = Boolean(v.restart_needed);
      if (isStarting) {
        $("vram-label").textContent = `${backend} · Starting ${runCtxK || reqCtxK}K (${vramUsage})`;
      } else if (isWarm && needsRestart && runCtxK) {
        $("vram-label").textContent = `${backend} · ${engName} ${runCtxK}K→${reqCtxK}K (${vramUsage})`;
      } else if (isWarm) {
        $("vram-label").textContent = `${backend} · ${engName} Warm (${vramUsage})`;
      } else {
        $("vram-label").textContent = `${backend} · ${haruState || "idle"} (${vramUsage})`;
      }
      $("vram-usage-detail").textContent = vramUsage;
      if (needsRestart && runCtxK) {
        $("vram-haru-state").textContent = `${haruState} (${runCtxK}K live → restarts for ${reqCtxK}K · ~${v.estimated_haru_gib || 86} GiB)`;
      } else {
        const shownCtxK = (isWarm || isStarting) && runCtxK ? runCtxK : reqCtxK;
        $("vram-haru-state").textContent = `${haruState} · ~${v.estimated_haru_gib || 86} GiB · ${shownCtxK}K ctx`;
      }
    }
  }

  function renderTopbarAndStepper() {
    const sel = $("project-select");
    sel.replaceChildren(
      ...state.projects.map((p) =>
        h("option", { value: p.project_id, selected: state.project?.project_id === p.project_id, text: `${p.title} (${p.scene_count} sc)` }),
      ),
    );

    renderVramPill();
    const evictBtn = $("btn-evict-haru");
    if (evictBtn) {
      evictBtn.disabled = !canRunHaru();
      evictBtn.title = canRunHaru() ? "" : NO_HARU_TIP;
    }
    const reloadVolBtn = $("btn-reload-volume");
    if (reloadVolBtn) reloadVolBtn.hidden = !state.boot?.volume_reload;

    if (state.project?.serving) {
      const s = state.project.serving;
      $("serving-backend").value = s.backend;
      $("serving-url").value = s.endpoint_url || "";
      $("serving-port").value = String(s.port || defaultPortForBackend(s.backend));
      $("serving-sleep").value = s.sleep_mode || "auto";
      $("serving-model").value = s.model_path || defaultModelForBackend(s.backend);
      syncServingPopoverForBackend(s.backend, { switchDefaults: false });
      syncContextWindowSelect($("serving-context-window"), s.max_model_len || defaultContextForBackend(s.backend), { backendOverride: s.backend });
      updateContextWindowHint(s.max_model_len || defaultContextForBackend(s.backend), { backendOverride: s.backend });
    }

    const scenes = state.project?.scenes || [];
    const tl = state.timeline || { scenes: [], total_seconds: 0, words: [], sfx_cues: [] };
    const rendered = tl.scenes.filter((s) => s.rendered_stems).length;
    const needsAlignCount = tl.scenes.filter((s) => s.needs_align).length;
    const bound = (state.project?.speakers?.host_a?.preset_id ? 1 : 0) + (state.project?.speakers?.host_b?.preset_id ? 1 : 0);

    $("step-sub-script").textContent = `${scenes.length} ch · ${fmtTime(tl.total_ms || 0)}`;
    $("step-sub-speakers").textContent = `${bound}/2 bound`;
    $("step-sub-render").textContent = `${rendered}/${scenes.length} stems`;
    $("step-sub-align").textContent = needsAlignCount > 0
      ? `${needsAlignCount} need align · ${tl.sfx_cues.length} SFX`
      : `${tl.words.length}w · ${tl.sfx_cues.length} SFX`;
    $("step-sub-mix").textContent = `${Math.round((state.project?.export_sample_rate || 32000) / 1000)} kHz`;

    const spkA = state.project?.speakers?.host_a;
    const spkB = state.project?.speakers?.host_b;
    if (spkA) {
      $("rail-host-a-name").textContent = spkA.name || "Host A";
      $("rail-host-a-meta").textContent = spkA.preset_id ? fmtPan(spkA.pan) : "Unbound";
      const liveA = $("live-bridge-host-a");
      if (liveA) liveA.textContent = `${spkA.name || "Host A"} (${spkA.preset_id ? fmtPan(spkA.pan) : "Unbound"})`;
    }
    if (spkB) {
      $("rail-host-b-name").textContent = spkB.name || "Host B";
      $("rail-host-b-meta").textContent = spkB.preset_id ? fmtPan(spkB.pan) : "Unbound";
      const liveB = $("live-bridge-host-b");
      if (liveB) liveB.textContent = `${spkB.name || "Host B"} (${spkB.preset_id ? fmtPan(spkB.pan) : "Unbound"})`;
    }
    const liveCh = $("live-bridge-chapter");
    if (liveCh) {
      const curSc = activeScene();
      liveCh.textContent = curSc ? `${curSc.scene_id} · ${curSc.title}` : "No chapters yet";
    }

    const doneMap = {
      script: scenes.length > 0,
      speakers: bound === 2,
      render: scenes.length > 0 && rendered === scenes.length,
      align: rendered > 0 && needsAlignCount === 0 && (tl.words || []).length > 0,
      mix: Boolean(state.exports?.podcast_master_stereo),
    };
    const isLiveMode = state.step === "live";
    $("btn-mode-episode").classList.toggle("is-active", !isLiveMode);
    $("btn-mode-episode").setAttribute("aria-pressed", String(!isLiveMode));
    $("btn-mode-live").classList.toggle("is-active", isLiveMode);
    $("btn-mode-live").setAttribute("aria-pressed", String(isLiveMode));
    $("pipeline-stepper").classList.toggle("is-live-mode", isLiveMode);

    const plannerBtn = $("btn-toggle-planner");
    if (plannerBtn) {
      plannerBtn.setAttribute("aria-pressed", String(state.plannerOpen));
    }
    const plannerRail = $("script-planner-rail");
    if (plannerRail) plannerRail.hidden = !state.plannerOpen;

    const nextMap = {
      script: ["speakers", "Next: Cast & Voices"],
      speakers: ["render", "Next: Dual-Stem Render"],
      render: ["align", "Next: Align & SFX"],
      align: ["mix", "Next: Mix & Export"],
    };
    const nextCfg = nextMap[state.step];
    const nextBtn = $("btn-step-next");
    if (nextCfg) {
      nextBtn.hidden = false;
      nextBtn.dataset.nextStep = nextCfg[0];
      $("step-next-label").textContent = nextCfg[1];
    } else {
      nextBtn.hidden = true;
    }

    document.querySelectorAll(".step").forEach((btn) => {
      const k = btn.dataset.step;
      btn.classList.toggle("is-done", Boolean(doneMap[k]) && k !== state.step);
      if (k === state.step) btn.setAttribute("aria-current", "step");
      else btn.removeAttribute("aria-current");
    });
    if (state.step !== "render" && state.takePreview?.takeId) stopTakePreview();
    if (state.step !== "align" && state.contextPreview?.sceneId) stopContextPreview();
    for (const k of ["script", "speakers", "render", "align", "mix", "live"]) {
      $(`screen-${k}`).hidden = state.step !== k;
    }

    const miniPlayer = $("mini-player");
    if (miniPlayer) {
      const hasBuiltMix = Boolean(state.exports?.track_1_host_a && state.exports?.track_2_host_b);
      miniPlayer.hidden = !hasBuiltMix || state.step === "mix" || state.step === "live";
      const miniPlay = $("btn-mini-play");
      if (miniPlay) miniPlay.textContent = mixer.playing ? "❚❚" : "▶";
    }
    const autoBtn = $("btn-auto-produce");
    if (autoBtn) {
      const canAuto = canRunHaru() && !isJobActive() && !isBusy();
      autoBtn.disabled = !canAuto;
      autoBtn.title = !canRunHaru()
        ? NO_HARU_TIP
        : (isJobActive() ? JOB_BUSY_TIP : "Run pending stages automatically (Voices → Render → Align → SFX → 4-Bus Mix)");
    }
    saveWorkspacePrefs();
  }

  function effectiveSceneLangCode(sc) {
    const scLang = (sc?.language || "").trim().toLowerCase();
    if (scLang) return scLang;
    const pLang = (state.project?.language || "auto").trim().toLowerCase();
    if (pLang && pLang !== "auto") return pLang;
    return state.scriptLanguage || "en";
  }

  function renderStep1Script() {
    if (!state.project) return;
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [], total_ms: 0 };

    $("episode-title").value = state.project.title || "";
    $("topic-or-draft").value = state.project.topic_or_draft || "";
    const projLangSel = $("project-language");
    if (projLangSel) {
      populateLanguageSelect(projLangSel, { includeAuto: true });
      projLangSel.value = state.project.language || "auto";
    }
    document.querySelectorAll("#input-mode-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.mode === (state.project.input_mode || "topic")));
    });
    $("source-input-label").textContent = state.project.input_mode === "draft"
      ? "Full draft manuscript to organize into podcast chapters"
      : "Episode topic & background notes";

    $("stat-duration").textContent = fmtTime(tl.total_ms || 0);
    $("stat-scenes").textContent = String(scenes.length);
    $("stat-avg").textContent = scenes.length ? `${(tl.total_seconds / scenes.length).toFixed(1)}s` : "0s";

    const pacingBar = $("episode-pacing-bar");
    if (pacingBar) {
      pacingBar.removeAttribute?.("aria-hidden");
      pacingBar.replaceChildren(...scenes.map((sc, idx) => {
        const dur = Math.max(15, Number(sc.target_duration_s || 60));
        return h("button", {
          type: "button",
          class: `pacing-seg ${idx === state.sceneIdx ? "is-active" : ""}`,
          style: `flex:${dur} 1 0`,
          title: `${sc.scene_id} · ${sc.title} (${dur}s)`,
          "aria-label": `Jump to ${sc.scene_id} ${sc.title} (${dur}s)`,
          "aria-current": idx === state.sceneIdx ? "true" : "false",
          onclick: () => { state.sceneIdx = idx; renderAll(); },
        });
      }));
    }

    const layout = state.scriptLayout || "split";
    document.querySelectorAll("#script-layout-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.layout === layout));
    });
    const dualGrid = $("script-dual-grid");
    const layerBeats = $("layer-talking-points");
    const layerBriefs = $("layer-direction-briefs");
    if (dualGrid && layerBeats && layerBriefs) {
      layerBeats.hidden = layout === "briefs";
      layerBriefs.hidden = layout === "beats";
      dualGrid.classList.toggle("is-single", layout !== "split");
    }

    const listEl = $("scene-list");
    const hasMixMaster = Boolean(state.exports?.podcast_master_stereo);
    listEl.replaceChildren(...scenes.map((sc, idx) => {
      const row = tl.scenes[idx] || {};
      const isB = sc.first_speaker === "host_b";
      const opener = isB ? state.project.speakers.host_b.name : state.project.speakers.host_a.name;
      const scriptOk = (sc.display_script || []).length > 0;
      const renderOk = Boolean(row.rendered_stems) && !sc.needs_retake;
      const renderWarn = Boolean(sc.needs_retake);
      const alignOk = Boolean(row.rendered_stems && !row.needs_align && ((sc.words || []).length > 0 || (row.word_count || 0) > 0));
      const alignWarn = Boolean(row.needs_align);
      return h("button", {
        type: "button",
        class: "scene-item",
        "aria-pressed": String(idx === state.sceneIdx),
        onclick: () => { state.sceneIdx = idx; renderAll(); },
      },
        h("div", { class: "row-between" },
          h("strong", { text: `${sc.scene_id} · ${sc.title}` }),
          h("span", { class: "mono small muted", text: `${((row.duration_ms || 0) / 1000).toFixed(1)}s` }),
        ),
        h("div", { class: "row-between small muted" },
          h("span", { class: "row-gap-sm" },
            h("span", { class: `host-dot ${isB ? "is-b" : "is-a"}`, "aria-hidden": "true" }),
            h("span", { text: `${opener} · ${sc.display_script.length} beats` }),
          ),
          h("span", { class: "scene-stage-dots", title: "Chapter stage status: Script · Render · Align · Mix" },
            h("span", { class: `stage-dot ${scriptOk ? "is-ok" : ""}`, text: "S" }),
            h("span", { class: `stage-dot ${renderOk ? "is-ok" : (renderWarn ? "is-warn" : "")}`, text: "R" }),
            h("span", { class: `stage-dot ${alignOk ? "is-ok" : (alignWarn ? "is-warn" : "")}`, text: "A" }),
            h("span", { class: `stage-dot ${hasMixMaster && renderOk ? "is-ok" : ""}`, text: "M" }),
          ),
        ),
      );
    }));

    const sc = activeScene();
    $("scene-editor-empty").hidden = Boolean(sc);
    $("scene-editor-body").hidden = !sc;

    const jobBusy = isJobActive();
    const genBusy = isBusy("script_gen");
    const parseBusy = isBusy("script_parse");
    const genBtn = $("btn-generate-script");
    if (genBtn) {
      genBtn.disabled = jobBusy || genBusy || parseBusy;
      genBtn.title = jobBusy ? JOB_BUSY_TIP : "";
    }
    const genStatus = $("script-gen-status");
    if (genStatus) genStatus.hidden = !genBusy;
    const parseBtn = $("btn-parse-script-reply");
    if (parseBtn) {
      parseBtn.disabled = jobBusy || genBusy || parseBusy;
      parseBtn.title = jobBusy ? JOB_BUSY_TIP : "";
    }
    const copyPromptBtn = $("btn-copy-script-prompt");
    if (copyPromptBtn) copyPromptBtn.disabled = isBusy("script_prompt") || genBusy;
    const saveScriptBtn = $("btn-save-script");
    if (saveScriptBtn) {
      saveScriptBtn.disabled = isBusy("save_script") || jobBusy;
      saveScriptBtn.classList.toggle("is-dirty", state.dirty);
    }
    const checkScriptBtn = $("btn-check-script");
    if (checkScriptBtn) {
      checkScriptBtn.disabled = isBusy("script_check") || jobBusy || !scenes.length;
    }

    if (!sc) return;

    const scriptDecBar = $("script-decision-bar");
    if (scriptDecBar) {
      const sd = sc.script_decision;
      if (sd && sd.status === "done") {
        const cls = sd.pass ? "chip chip-ok mono" : "chip chip-warn mono";
        const issueTxt = (sd.issues || []).length ? ` · ${sd.issues.join("; ")}` : " · Ready for Haru";
        scriptDecBar.replaceChildren(
          h("span", { class: cls, text: `${sd.score}/100 · ${sd.label || "Checked"}` }),
          h("span", { class: "small muted", text: issueTxt }),
        );
        scriptDecBar.hidden = false;
      } else {
        scriptDecBar.hidden = true;
      }
    }

    const nameA = state.project.speakers.host_a.name;
    const nameB = state.project.speakers.host_b.name;
    const moveUpSceneBtn = $("btn-move-scene-up");
    const moveDownSceneBtn = $("btn-move-scene-down");
    if (moveUpSceneBtn) moveUpSceneBtn.disabled = state.sceneIdx <= 0 || jobBusy;
    if (moveDownSceneBtn) moveDownSceneBtn.disabled = state.sceneIdx >= scenes.length - 1 || jobBusy;
    $("edit-scene-id").textContent = sc.scene_id;
    $("edit-scene-title").value = sc.title;
    $("edit-scene-duration").value = String(sc.target_duration_s || 60);
    const embedPrevCb = $("edit-embed-prev-summary");
    const embedPrevWrap = $("edit-embed-prev-wrap");
    if (embedPrevCb) embedPrevCb.checked = Boolean(sc.embed_prev_summary);
    if (embedPrevWrap) embedPrevWrap.hidden = state.sceneIdx <= 0;
    const scLangSel = $("edit-scene-language");
    if (scLangSel) {
      populateLanguageSelect(scLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      scLangSel.value = sc.language || "";
    }
    $("cue-label-a").textContent = nameA;
    $("cue-label-b").textContent = nameB;
    $("cue-role-a").textContent = sc.first_speaker === "host_a" ? "Opens conversation" : "Listens & responds";
    $("cue-role-b").textContent = sc.first_speaker === "host_b" ? "Opens conversation" : "Listens & responds";
    document.querySelectorAll("#first-speaker-seg button").forEach((b) => {
      const isA = b.dataset.first === "host_a";
      b.textContent = `${isA ? nameA : nameB} opens`;
      b.setAttribute("aria-pressed", String(b.dataset.first === sc.first_speaker));
    });

    if ($("edit-background")) $("edit-background").value = sc.haru_cues?.background || "";
    $("edit-situation-a").value = sc.haru_cues?.situation_a || "";
    $("edit-situation-b").value = sc.haru_cues?.situation_b || "";

    const previewBtn = $("btn-preview-haru-cards");
    const previewBox = $("haru-card-preview-box");
    if (previewBtn) previewBtn.setAttribute("aria-pressed", String(state.showCardPreview));
    if (previewBox) previewBox.hidden = !state.showCardPreview;

    const showBeatTime = isTimedBeatBackend();
    const beatBadge = $("beats-mode-badge");
    const beatDesc = $("beats-mode-desc");
    if (beatBadge) {
      beatBadge.textContent = isFishRealtimeBackend()
        ? "Timed beats · Fish Realtime"
        : (isAmphionBackend() ? "Timed beats · AmphionLive" : "Embedded beats · Haru");
      beatBadge.title = showBeatTime
        ? "Beat 1 seeds the opening turn; beats 2..N inject live at their @s trigger time (or auto-spaced evenly across the chapter)."
        : "All beats are compiled in order into Haru's opening [Situation] card.";
    }
    if (beatDesc) {
      beatDesc.textContent = isFishRealtimeBackend()
        ? "Beat 1 kicks off the chapter; remaining beats inject live as director cues on schedule (blank @ = auto-spaced)"
        : (isAmphionBackend()
          ? "Beat 1 kicks off the chapter; remaining beats inject live via input.text on schedule (blank @ = auto-spaced)"
          : "Compiled in sequence into Haru's [Situation] to steer both hosts");
    }
    $("display-turns").replaceChildren(...sc.display_script.map((turn, tIdx) => {
      const sel = h("select", {
        "aria-label": "Turn speaker",
        onchange: (e) => { sc.display_script[tIdx].speaker = e.target.value; markDirty(); renderStep1Script(); },
      },
        h("option", { value: "host_a", selected: turn.speaker === "host_a", text: `Host A · ${nameA}` }),
        h("option", { value: "host_b", selected: turn.speaker === "host_b", text: `Host B · ${nameB}` }),
      );
      const atWrap = showBeatTime
        ? h("label", {
            class: "beat-time-wrap mono",
            title: "Optional timed beat trigger second (leave blank to auto-space evenly across chapter duration)",
          },
            h("span", { text: "@" }),
            h("input", {
              type: "number",
              class: "beat-time-input mono",
              min: "0",
              max: "3600",
              step: "1",
              placeholder: "auto",
              value: turn.at_s !== undefined && turn.at_s !== null && turn.at_s !== "" ? String(turn.at_s) : "",
              "aria-label": `Beat ${tIdx + 1} trigger time in seconds`,
              oninput: (e) => {
                const raw = e.target.value.trim();
                if (!raw) {
                  delete sc.display_script[tIdx].at_s;
                } else {
                  const v = Number(raw);
                  if (Number.isFinite(v) && v >= 0) {
                    const clamped = Math.min(3600, Math.round(v * 10) / 10);
                    sc.display_script[tIdx].at_s = Number.isInteger(clamped) ? clamped : clamped;
                  }
                }
                markDirty();
              },
            }),
            h("span", { text: "s" }),
          )
        : null;
      const cueInput = h("input", {
        type: "text",
        class: "beat-cue-input",
        value: turn.cue || "",
        placeholder: "Beat intent / delivery cue (e.g. skeptical hook, concrete stat, playful pushback)…",
        "aria-label": `Beat ${tIdx + 1} delivery cue`,
        oninput: (e) => { sc.display_script[tIdx].cue = e.target.value; markDirty(); },
      });
      const ta = h("textarea", {
        rows: 2,
        value: turn.text,
        placeholder: "Concrete point, question, or punchline for this beat…",
        oninput: (e) => { sc.display_script[tIdx].text = e.target.value; markDirty(); },
      });
      const moveUp = h("button", {
        type: "button",
        class: "btn btn-xs",
        text: "↑",
        title: "Move beat up",
        disabled: tIdx === 0,
        onclick: () => {
          const [moved] = sc.display_script.splice(tIdx, 1);
          sc.display_script.splice(tIdx - 1, 0, moved);
          markDirty();
          renderStep1Script();
        },
      });
      const moveDown = h("button", {
        type: "button",
        class: "btn btn-xs",
        text: "↓",
        title: "Move beat down",
        disabled: tIdx === sc.display_script.length - 1,
        onclick: () => {
          const [moved] = sc.display_script.splice(tIdx, 1);
          sc.display_script.splice(tIdx + 1, 0, moved);
          markDirty();
          renderStep1Script();
        },
      });
      const del = h("button", {
        type: "button",
        class: "btn btn-xs danger-btn",
        text: "×",
        "aria-label": "Remove turn",
        onclick: () => { sc.display_script.splice(tIdx, 1); markDirty(); renderStep1Script(); },
      });
      return h("div", { class: `turn-card ${turn.speaker === "host_b" ? "is-b" : "is-a"}` },
        h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap-sm" },
            h("span", { class: "beat-num mono", text: String(tIdx + 1) }),
            sel,
            ...(atWrap ? [atWrap] : []),
          ),
          h("div", { class: "row-gap-sm" }, moveUp, moveDown, del),
        ),
        cueInput,
        ta,
      );
    }));

    const jsonBox = $("project-json-preview");
    jsonBox.hidden = !state.showJson;
    if (state.showJson) {
      jsonBox.textContent = JSON.stringify(state.project, null, 2);
    }
  }

  let previewRevision = 0;
  async function refreshCardPreview() {
    const sc = activeScene();
    if (!state.project || !sc) return;
    $("haru-card-preview-a").textContent = "Compiling Host A card…";
    $("haru-card-preview-b").textContent = "Compiling Host B card…";
    const revision = ++previewRevision;
    const res = await api.post(projectUrl("/project/cards/preview"), {
      scene_id: sc.scene_id,
      language: state.project.language,
      speakers: state.project.speakers,
      scene: sc,
    });
    if (revision !== previewRevision || activeScene() !== sc) return;
    $("haru-card-preview-a").textContent = res.card_a || "";
    $("haru-card-preview-b").textContent = res.card_b || "";
  }

  function renderStep2Speakers() {
    if (!state.project) return;
    renderLanguageWarnings();
    const gpuAvail = hasLocalVoiceGpu();
    const spkBanner = $("workshop-banner-speakers");
    if (spkBanner) {
      if (!gpuAvail) {
        spkBanner.textContent = "Workshop CPU Mode: Bind shared presets, upload & auto-trim 24 kHz voice clips, edit persona cards, and save Voice Design briefs here. Run Voice Design synthesis in Studio (GPU).";
        spkBanner.hidden = false;
      } else {
        spkBanner.hidden = true;
      }
    }
    const designOneBtn = $("btn-design-speaker");
    const designBothBtn = $("btn-design-both");
    const uploadBtn = $("btn-upload-speaker");
    const jobBusy = isJobActive();
    if (designOneBtn) {
      designOneBtn.disabled = !gpuAvail || jobBusy;
      designOneBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : "");
    }
    if (designBothBtn) {
      designBothBtn.disabled = !gpuAvail || jobBusy;
      designBothBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : "");
    }
    if (uploadBtn) {
      uploadBtn.disabled = isBusy("speaker_upload") || jobBusy;
      uploadBtn.title = jobBusy ? JOB_BUSY_TIP : "";
    }
    const spks = state.project.speakers;
    const rawPresets = state.boot?.speakers || [];
    const geminiVoiceCards = (state.boot?.gemini_live_voices || []).map((v) => {
      const genderTag = v.gender === "male" ? "Male" : (v.gender === "female" ? "Female" : "Default");
      const pitchTag = v.pitch ? ` · ${v.pitch}` : "";
      return {
        key: `gemini:${v.id}`,
        name: v.id,
        group: "Gemini Live",
        description: `${genderTag}${pitchTag}${v.style ? ` — ${v.style}` : ""}`,
        transcript: "",
        language: "multi",
        valid_for_haru: false,
        is_gemini_live: true,
        gender: genderTag,
        pitch: v.pitch || "",
        style: v.style || "",
      };
    });
    const presets = isCloudBackend() ? [...geminiVoiceCards, ...rawPresets] : [...rawPresets, ...geminiVoiceCards];
    const byKey = new Map(presets.map((p) => [p.key, p]));

    $("host-slots").replaceChildren(...["host_a", "host_b"].map((role) => {
      const cfg = spks[role];
      const preset = byKey.get(cfg.preset_id);
      const isA = role === "host_a";
      const active = state.hostSlot === role;
      const hasBrief = Boolean((cfg.voice_description || "").trim() && (cfg.preview_text || "").trim());
      return h("div", { class: `host-card ${isA ? "is-a" : "is-b"} ${active ? "is-active" : ""}` },
        h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap" },
            h("span", { class: `host-avatar ${isA ? "is-a" : "is-b"}`, text: isA ? "A" : "B", "aria-hidden": "true" }),
            h("div", {},
              h("div", { class: "row-gap-sm wrap-gap" },
                h("strong", { class: isA ? "host-a-text" : "host-b-text", text: `${isA ? "Host A" : "Host B"} · ${cfg.name}` }),
                preset
                  ? h("span", { class: "chip chip-ok mono", text: preset.is_gemini_live ? "Gemini Voice" : "24 kHz Ready" })
                  : (isCloudBackend() ? h("span", { class: "chip mono", text: "Auto Gemini Voice" }) : null),
              ),
              h("div", {
                class: "mono small muted",
                text: preset
                  ? (preset.is_gemini_live ? `${preset.name} (${preset.description})` : `${preset.name} (${preset.duration_s || "?"}s)`)
                  : (isCloudBackend()
                    ? "Auto-picked Gemini voice · or bind one below"
                    : (hasBrief ? "No preset bound · Voice Design brief ready" : "No shared preset bound yet")),
              }),
            ),
          ),
          h("div", { class: "row-gap" },
            !preset && hasBrief
              ? h("button", {
                type: "button",
                class: "btn btn-small",
                text: "Voice Design",
                onclick: () => { state.hostSlot = role; state.speakerPath = "design"; renderStep2Speakers(); },
              })
              : null,
            h("button", {
              type: "button",
              class: `btn btn-small ${active ? "btn-primary" : ""}`,
              text: active ? "Editing" : "Select",
              onclick: () => { state.hostSlot = role; renderStep2Speakers(); },
            }),
          ),
        ),
        preset
          ? h("div", { class: "host-stage-bar" },
            h("audio", {
              controls: true,
              preload: "none",
              class: "audio-bar audio-bar-dark",
              src: `/podcast/api/speakers/audio?key=${encodeURIComponent(preset.key)}${preset.audio_version ? `&v=${encodeURIComponent(preset.audio_version)}` : ""}`,
            }),
          )
          : h("span", {
            class: "small muted",
            text: hasBrief
              ? "Voice description & preview speech are pre-filled — switch to Voice Design to generate, or pick/upload a preset."
              : "Pick a shared preset, upload a 3 s–3 min clip, or synthesize a voice below.",
          }),
        h("div", { class: "row-between small muted wrap-gap" },
          h("span", { class: "mono", text: `Pan ${fmtPan(cfg.pan)} (${cfg.pan})` }),
          h("span", {
            text: `Backchannels: ${
              cfg.backchannel_level
                ? ({ low: "sparse", mid: "moderate", high: "frequent" }[cfg.backchannel_level] || cfg.backchannel_level)
                : ((cfg.backchannels || []).join(", ") || "auto")
            }`,
          }),
        ),
      );
    }));

    const activeCfg = spks[state.hostSlot];
    const slotLabel = state.hostSlot === "host_a" ? "Host A" : "Host B";
    $("bind-slot-heading").textContent = `Bind Voice for ${slotLabel} (${activeCfg.name})`;
    $("card-heading").textContent = `Haru render_card · ${slotLabel}`;
    $("card-name").value = activeCfg.name || "";
    $("card-pan").value = String(activeCfg.pan ?? (state.hostSlot === "host_a" ? -0.2 : 0.2));
    $("card-gender").value = activeCfg.gender || "";
    $("card-style").value = activeCfg.speaking_style || "";
    if ($("card-relationship")) $("card-relationship").value = state.project.relationship || "";
    if ($("card-backchannel-level")) $("card-backchannel-level").value = activeCfg.backchannel_level || "";
    $("card-backchannels").value = (activeCfg.backchannels || []).join(", ");

    const avCfg = ensureHostAvatarCfg(activeCfg, state.hostSlot);
    if ($("card-avatar-enabled")) $("card-avatar-enabled").checked = avCfg.enabled !== false;
    if ($("card-avatar-flip")) $("card-avatar-flip").checked = Boolean(avCfg.flip_x);
    const avMeta = podcastAvatarPicker?.findAvatar(avCfg.avatar_id);
    if ($("card-avatar-selected-label")) {
      $("card-avatar-selected-label").textContent = avMeta
        ? `${avMeta.name}${avMeta.zh ? ` · ${avMeta.zh}` : ""}`
        : (avCfg.avatar_id || "No avatar");
    }
    const avThumb = $("card-avatar-thumb");
    const avThumbNone = $("card-avatar-thumb-none");
    if (avThumb && avThumbNone) {
      if (avCfg.avatar_id && podcastAvatarPicker) {
        avThumb.src = podcastAvatarPicker?.thumbUrl(avCfg.avatar_id);
        avThumb.alt = avMeta?.name || avCfg.avatar_id;
        avThumb.hidden = false;
        avThumbNone.hidden = true;
      } else {
        avThumb.hidden = true;
        avThumbNone.hidden = false;
      }
    }
    if (document.activeElement !== $("design-spk-name")) $("design-spk-name").value = activeCfg.name || "";
    if (document.activeElement !== $("design-spk-desc")) $("design-spk-desc").value = activeCfg.voice_description || "";
    if (document.activeElement !== $("design-spk-text")) $("design-spk-text").value = activeCfg.preview_text || "";
    const langSel = $("design-spk-lang");
    if (langSel && document.activeElement !== langSel) {
      langSel.value = activeCfg.voice_language || "Auto";
    }
    const missingRoles = ["host_a", "host_b"].filter((r) => !spks[r]?.preset_id);
    const bothBtn = $("btn-design-both");
    if (bothBtn) {
      if (missingRoles.length === 2) bothBtn.textContent = "Synthesize Both Missing";
      else if (missingRoles.length === 1) bothBtn.textContent = `Synthesize Missing (${spks[missingRoles[0]].name})`;
      else bothBtn.textContent = "Regenerate Both Voices";
    }

    for (const p of ["preset", "upload", "design"]) {
      $(`path-${p}`).hidden = state.speakerPath !== p;
    }
    document.querySelectorAll("#speaker-path-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.path === state.speakerPath));
    });

    const groups = ["All", ...new Set(presets.map((p) => p.group))];
    $("preset-group-filters").replaceChildren(...groups.map((g) =>
      h("button", {
        type: "button",
        class: "btn btn-xs",
        "aria-pressed": String(state.presetGroup === g),
        text: g,
        onclick: () => { state.presetGroup = g; renderStep2Speakers(); },
      }),
    ));

    const filtered = state.presetGroup === "All" ? presets : presets.filter((p) => p.group === state.presetGroup);
    const grid = $("preset-grid");
    if (!filtered.length) {
      grid.replaceChildren(h("p", { class: "small muted", text: "No saved speaker presets yet. Upload a 3 s–3 min voice clip or generate one via Voice Design." }));
    } else {
      grid.replaceChildren(...filtered.map((p) => {
        const isBound = activeCfg.preset_id === p.key;
        return h("div", { class: `preset-card ${isBound ? "is-bound" : ""}` },
          h("div", { class: "row-between" },
            h("strong", { text: p.name }),
            h("span", { class: "mono small muted", text: p.duration_s ? `${p.duration_s}s` : p.group }),
          ),
          h("span", { class: "small muted", text: p.description || p.transcript || "Shared speaker preset" }),
          h("div", { class: "row-between" },
            h("span", {
              class: "small",
              text: p.is_gemini_live
                ? `Gemini Live · ${p.gender}${p.pitch ? ` · ${p.pitch}` : ""}`
                : `${p.group}${p.language ? ` · ${p.language.toUpperCase()}` : ""}${p.valid_for_haru ? " · Haru OK" : ""}`,
            }),
            h("button", {
              type: "button",
              class: `btn btn-xs ${isBound ? "btn-primary" : ""}`,
              text: isBound ? "Bound" : `Bind to ${slotLabel}`,
              onclick: guard(async () => {
                const slot = state.project.speakers[state.hostSlot];
                slot.preset_id = p.key;
                if (!p.is_gemini_live) {
                  slot.name = p.name;
                  if (p.description) {
                    slot.voice_description = p.description;
                    if (!slot.speaking_style) slot.speaking_style = p.description;
                  }
                }
                await persistProject();
                toast(`Bound "${p.name}" to ${slotLabel}.`);
              }),
            }),
          ),
        );
      }));
    }
  }

  function renderStep3Render() {
    if (!state.project) return;
    renderLanguageWarnings();
    const haruReady = canRunHaru();
    const renderBanner = $("workshop-banner-render");
    if (renderBanner) {
      if (!haruReady) {
        renderBanner.textContent = "Workshop CPU Mode: Review rendered dual stems below, add retake director notes, flag chapters for retake, and save — then push or open in Studio (GPU) to run Render Pending.";
        renderBanner.hidden = false;
      } else {
        renderBanner.hidden = true;
      }
    }
    const activeBackend = state.project.serving?.backend || "haru_vllm";
    const backendSel = $("render-backend-select");
    if (backendSel?.replaceChildren) {
      const backends = servingBackendsList();
      backendSel.replaceChildren(...backends.map((b) =>
        h("option", { value: b.id, selected: b.id === activeBackend, text: b.label }),
      ));
      backendSel.value = activeBackend;
    }
    const modelSel = $("render-model-select");
    if (modelSel?.replaceChildren) {
      const curModel = state.project.serving?.model_path || defaultModelForBackend(activeBackend);
      const haruOpts = [...(state.boot?.haru_models || DEFAULT_HARU_MODELS)];
      const ampOpts = [...(state.boot?.amphion_models || DEFAULT_AMPHION_MODELS)];
      const fishOpts = [...(state.boot?.fish_realtime_models || DEFAULT_FISH_REALTIME_MODELS)];
      const minicpmOpts = [...(state.boot?.minicpm_models || DEFAULT_MINICPM_MODELS)];
      const gemLiveOpts = [...(state.boot?.gemini_live_models || DEFAULT_GEMINI_LIVE_MODELS)];
      const gemDuplexOpts = [...(state.boot?.gemini_live_duplex_models || DEFAULT_GEMINI_LIVE_DUPLEX_MODELS)];
      const known = new Set([
        ...haruOpts.map((m) => m.id),
        ...ampOpts.map((m) => m.id),
        ...fishOpts.map((m) => m.id),
        ...minicpmOpts.map((m) => m.id),
        ...gemLiveOpts.map((m) => m.id),
        ...gemDuplexOpts.map((m) => m.id),
      ]);
      const groups = [];
      if (curModel && !known.has(curModel)) {
        groups.push(h("option", { value: curModel, selected: true, text: curModel }));
      }
      groups.push(
        h("optgroup", { label: "Haru (h3-serve / GGUF)" },
          ...haruOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
        ),
      );
      groups.push(
        h("optgroup", { label: "AmphionLive-1.0 (h3-serve · Full-Duplex)" },
          ...ampOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
        ),
      );
      groups.push(
        h("optgroup", { label: "Fish Audio Realtime1-Mini (h3-serve)" },
          ...fishOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
        ),
      );
      groups.push(
        h("optgroup", { label: "MiniCPM-o 5.5 (h3-serve · Omni Vision + Audio)" },
          ...minicpmOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
        ),
      );
      groups.push(
        h("optgroup", { label: "Gemini Live (Cloud API · No GPU)" },
          ...gemLiveOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
          ...gemDuplexOpts.map((m) => h("option", { value: m.id, selected: m.id === curModel, text: m.label })),
        ),
      );
      modelSel.replaceChildren(...groups);
      modelSel.value = curModel;
    }
    const evictAlignBtn = $("btn-render-evict");
    if (evictAlignBtn) evictAlignBtn.textContent = `Evict ${engineDisplayName(activeBackend)} & Align`;
    const ctxSel = $("render-context-select");
    if (ctxSel) {
      const curModel = state.project.serving?.model_path || defaultModelForBackend(activeBackend);
      syncContextWindowSelect(ctxSel, state.project.serving?.max_model_len || defaultContextForBackend(activeBackend), {
        compact: true,
        backendOverride: activeBackend,
        modelOverride: curModel,
      });
      ctxSel.disabled = isCloudBackend(activeBackend) || !supportsParallelBackend(activeBackend);
      const peak = isAmphionBackend(activeBackend) ? amphionGpuPeakSlots(curModel) : gpuPeakContextTokens();
      ctxSel.title = isAmphionBackend(activeBackend)
        ? `AmphionLive Thinker cache (--max-slots up to ${formatCtxK(amphionModelMaxSlots(curModel))} native; peak ${formatCtxK(peak)} on this GPU)`
        : (isFishRealtimeBackend(activeBackend)
          ? "Fish Realtime1-Mini Thinker context window (4K–16K tokens)"
          : (allowAllContextOptions()
            ? "Haru context window (max_model_len)"
            : `Haru context window (peaked at ${formatCtxK(peak)} on this GPU; H200: 128K, B200/B300: 256K)`));
    }
    const parSel = $("render-parallel-select");
    if (parSel) {
      parSel.value = String(state.project.serving?.parallel_scenes || 2);
      parSel.disabled = !supportsParallelBackend(activeBackend);
    }
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [] };
    const jobBusy = isJobActive();
    const activeSceneIds = new Set(state.activeRun?.progress?.active_scenes || []);
    const spkA = state.project.speakers?.host_a;
    const spkB = state.project.speakers?.host_b;
    const missingCast = [];
    if (!isCloudBackend(activeBackend)) {
      if (!spkA?.preset_id) missingCast.push(`Host A (${spkA?.name || "Alex"})`);
      if (!spkB?.preset_id) missingCast.push(`Host B (${spkB?.name || "Maya"})`);
    }
    const castReady = missingCast.length === 0;
    const prereqBanner = $("render-prereq-banner");
    if (prereqBanner) {
      if (!castReady) {
        $("render-prereq-text").textContent = `Bind voice presets for ${missingCast.join(" and ")} in Step 2 before rendering.`;
        prereqBanner.hidden = false;
      } else {
        prereqBanner.hidden = true;
      }
    }
    const canStartRender = haruReady && castReady && scenes.length > 0 && !jobBusy;
    const renderBlockTip = !haruReady
      ? NO_HARU_TIP
      : (!castReady ? `Bind voice presets for ${missingCast.join(" and ")} in Step 2 first.`
        : (!scenes.length ? "Plan at least one chapter in Step 1 first."
          : (jobBusy ? JOB_BUSY_TIP : "")));

    const pendingCount = scenes.filter((sc, idx) => !tl.scenes[idx]?.rendered_stems || Boolean(sc.needs_retake)).length;
    const pendingBtn = $("btn-render-pending");
    if (pendingBtn) {
      pendingBtn.textContent = pendingCount ? `Render Pending (${pendingCount})` : "Render Pending (0)";
      pendingBtn.disabled = !canStartRender || pendingCount === 0;
      pendingBtn.title = renderBlockTip || (pendingCount === 0 ? "All chapters are already rendered and none are flagged for retake." : "Render only unrendered chapters and chapters flagged for retake");
    }
    const renderAllBtn = $("btn-render-all");
    if (renderAllBtn) {
      renderAllBtn.disabled = !canStartRender;
      renderAllBtn.title = renderBlockTip;
    }
    const renderOneBtn = $("btn-render-one");
    if (renderOneBtn) {
      renderOneBtn.disabled = !canStartRender;
      renderOneBtn.title = renderBlockTip;
    }
    syncRetryTakesControls();
    const evictRenderBtn = $("btn-render-evict");
    if (evictRenderBtn) {
      evictRenderBtn.disabled = !haruReady || jobBusy;
      evictRenderBtn.title = !haruReady ? NO_HARU_TIP : (jobBusy ? JOB_BUSY_TIP : "");
    }
    const renderSum = $("render-chapters-summary");
    if (renderSum) {
      const doneCnt = tl.scenes.filter((r) => r.rendered_stems).length;
      renderSum.textContent = `${doneCnt}/${scenes.length} done`;
    }
    $("render-scene-strip").replaceChildren(...scenes.map((sc, idx) => {
      const row = tl.scenes[idx] || {};
      const effLang = effectiveSceneLangCode(sc).toUpperCase();
      const isRendering = jobBusy && activeSceneIds.has(sc.scene_id);
      const statusText = isRendering
        ? "Rendering…"
        : sc.needs_retake
          ? "Retake"
          : (row.rendered_stems ? "Stems Ready" : "Pending");
      const badgeCls = isRendering
        ? "chip"
        : sc.needs_retake
          ? "chip chip-warn"
          : (row.rendered_stems ? "chip chip-ok" : "chip-outline");
      const dec = sc.decision && sc.decision.status === "done" ? sc.decision : null;
      const scoreBadge = dec
        ? h("span", {
          class: `chip mono ${dec.pass ? "chip-ok" : "chip-warn"}`,
          text: `${dec.score}`,
          title: `Gemini Decision: ${dec.score}/100 (${dec.label || ""})`,
        })
        : null;
      const tailHint = idx === 0
        ? "12 s Cast Anchor"
        : `↓ 3.5 s ${scenes[idx - 1]?.scene_id || "prev"} tail`;
      return h("button", {
        type: "button",
        class: `strip-tile ${isRendering ? "is-rendering" : ""}`,
        "aria-pressed": String(idx === state.sceneIdx),
        onclick: () => {
          if (idx !== state.sceneIdx) stopTakePreview();
          state.sceneIdx = idx;
          renderStep3Render();
        },
      },
        h("div", { class: "row-between" },
          h("span", { class: "mono small", text: `${sc.scene_id} · ${effLang}` }),
          h("span", { class: "row-gap-sm" }, scoreBadge, h("span", { class: badgeCls, text: statusText })),
        ),
        h("strong", { text: sc.title }),
        h("div", { class: "row-between small muted" },
          h("span", { text: tailHint }),
          h("span", { class: "mono", text: `${((row.duration_ms || 0) / 1000).toFixed(1)}s` }),
        ),
      );
    }));

    const sc = activeScene();
    const row = tl.scenes[state.sceneIdx] || {};
    if (!sc) {
      $("render-inspector-title").textContent = "No scenes planned yet";
      return;
    }
    const effLang = effectiveSceneLangCode(sc).toUpperCase();
    $("render-inspector-title").textContent = `${sc.scene_id} · ${sc.title} [${effLang}]`;
    $("render-inspector-meta").textContent = `${row.frames || 0} frames · ${(row.duration_samples || 0).toLocaleString()} smp @ 24 kHz`;
    const prevId = state.sceneIdx > 0 ? scenes[state.sceneIdx - 1].scene_id : null;
    const parCount = Number(state.project.serving?.parallel_scenes || 2);
    $("render-chain-strip").textContent = parCount > 1 && state.project.serving?.backend === "haru_vllm"
      ? `h3-serve ${parCount}× parallel (${parCount * 2} duplex sessions · 0 extra VRAM) → [20 s Preset Anchor] → ${sc.scene_id} [${effLang}] → 5 PAD + 30 ms fade`
      : prevId
        ? `[20 s Shared Preset Anchor] + [3.5 s tail of ${prevId}] → ${sc.scene_id} [${effLang}] → 5 mutual PAD frames + 30 ms cosine fade`
        : `[20 s Shared Preset Anchor] (Cold start) → ${sc.scene_id} [${effLang}] → 5 mutual PAD frames + 30 ms cosine fade`;

    $("retry-duration-s").value = String(sc.target_duration_s || 60);
    const retryLangSel = $("retry-scene-language");
    if (retryLangSel) {
      populateLanguageSelect(retryLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      retryLangSel.value = sc.language || "";
    }
    $("retry-cfg").value = String(sc.guidance_scale || 1.7);
    $("retry-cfg-val").textContent = Number(sc.guidance_scale || 1.7).toFixed(2);
    $("retry-tweak").value = sc.director_tweak || "";
    const retakeChk = $("retry-needs-retake");
    if (retakeChk) retakeChk.checked = Boolean(sc.needs_retake);

    const pid = encodeURIComponent(state.project.project_id);
    const sid = encodeURIComponent(sc.scene_id);
    const stemsSig = String(row.stems_sig || row.duration_samples || "");
    const stemsVer = encodeURIComponent(stemsSig);
    const stemsKey = `${state.project.project_id}:${sc.scene_id}:${stemsSig}`;
    const playDualBtn = $("btn-play-dual-scene");
    if (playDualBtn) playDualBtn.disabled = !row.rendered_stems;
    const dualScrub = $("render-dual-scrub");
    if (dualScrub) dualScrub.disabled = !row.rendered_stems;
    const dualClock = $("render-dual-clock");
    if (dualClock) {
      const aEl = $("audio-scene-a");
      const curMs = Number(aEl?.currentTime || 0) * 1000;
      const totMs = Number(row.duration_ms || 0);
      dualClock.textContent = `${fmtTime(curMs)} / ${fmtTime(totMs)}`;
    }
    document.querySelectorAll("#render-monitor-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.mon === (state.dualMonitor || "both")));
    });
    const pinActiveBtn = $("btn-pin-active-take");
    if (pinActiveBtn) {
      const isActivePinned = Boolean(sc.take_pinned);
      pinActiveBtn.disabled = !row.rendered_stems || jobBusy || isBusy("pin_take");
      pinActiveBtn.setAttribute("aria-pressed", String(isActivePinned));
      pinActiveBtn.classList.toggle("is-pinned", isActivePinned);
      pinActiveBtn.textContent = isActivePinned ? "Pinned (Secured)" : "Pin Active Take";
      pinActiveBtn.title = isActivePinned
        ? "Secured: this take will remain pinned in history and will not be auto-pruned when you regenerate. Click to unpin."
        : "Secure this active take so it stays pinned in history and is never auto-pruned when regenerating.";
    }
    if (row.rendered_stems) {
      $("stem-a-status").textContent = `${(row.duration_samples || 0).toLocaleString()} smp · Ready`;
      $("stem-b-status").textContent = `${(row.duration_samples || 0).toLocaleString()} smp · Ready`;
      syncAudioSrc(
        $("audio-scene-a"),
        `/podcast/api/project/audio/scene_a?id=${pid}&scene_id=${sid}&v=${stemsVer}`,
        `${stemsKey}:a`,
      );
      syncAudioSrc(
        $("audio-scene-b"),
        `/podcast/api/project/audio/scene_b?id=${pid}&scene_id=${sid}&v=${stemsVer}`,
        `${stemsKey}:b`,
      );
    } else {
      $("stem-a-status").textContent = "Not rendered yet";
      $("stem-b-status").textContent = "Not rendered yet";
      syncAudioSrc($("audio-scene-a"), "", "");
      syncAudioSrc($("audio-scene-b"), "", "");
    }

    const reviewAllBtn = $("btn-review-all-chapters");
    const hasAnyRendered = tl.scenes.some((r) => r.rendered_stems);
    if (reviewAllBtn) {
      reviewAllBtn.disabled = !hasAnyRendered || isBusy("render_review") || jobBusy;
    }

    // Gemini Decision multimodal take QC card
    const decCard = $("render-decision-card");
    if (decCard) {
      const dec = sc.decision && sc.decision.status === "done" ? sc.decision : null;
      const reviewOneBtn = $("btn-review-one-chapter");
      if (reviewOneBtn) reviewOneBtn.disabled = !row.rendered_stems || isBusy("render_review") || jobBusy;
      if (row.rendered_stems || dec) {
        decCard.hidden = false;
        const scoreChip = $("decision-score-chip");
        const modelMeta = $("decision-model-meta");
        const metricsRow = $("decision-metrics-row");
        const flagsRow = $("decision-flags-row");
        const hintEl = $("decision-hint-text");
        const applyHintBtn = $("btn-apply-decision-hint");
        if (dec) {
          scoreChip.className = `chip mono ${dec.pass ? "chip-ok" : (dec.score < 55 ? "chip-danger" : "chip-warn")}`;
          scoreChip.textContent = `${dec.score}/100 · ${dec.label || "Scored"}`;
          const retryNote = dec.parallel_takes > 1
            ? ` · ${dec.parallel_takes}× parallel takes (take #${dec.kept_take || dec.kept_attempt || 1} kept)`
            : (dec.attempts > 1
              ? ` · auto-retried (${dec.kept_attempt === 2 ? `take 2 kept over ${dec.previous_score}` : `take 1 kept over ${dec.retry_score}`})`
              : "");
          modelMeta.textContent = `${dec.model || "gemini-decision-2"}${retryNote}`;
          const scores = dec.scores || {};
          const metricDefs = [
            ["Beats", scores.beats],
            ["Flow", scores.flow],
            ["Voice", scores.voice],
            ["Ending", scores.ending],
          ].filter(([, v]) => v !== undefined && v !== null);
          metricsRow.replaceChildren(...metricDefs.map(([lbl, val]) =>
            h("span", { class: "chip-outline mono", text: `${lbl} ${val}` }),
          ));
          const flags = dec.flags || [];
          if (flags.length) {
            flagsRow.replaceChildren(...flags.map((f) => h("span", { class: "chip chip-warn", text: f })));
            flagsRow.hidden = false;
          } else {
            flagsRow.hidden = true;
          }
          if (dec.retake_hint) {
            hintEl.textContent = `Suggested retake tweak: ${dec.retake_hint}`;
            hintEl.hidden = false;
            if (applyHintBtn) applyHintBtn.hidden = false;
          } else {
            hintEl.hidden = true;
            if (applyHintBtn) applyHintBtn.hidden = true;
          }
        } else {
          scoreChip.className = "chip mono";
          scoreChip.textContent = "Not scored";
          modelMeta.textContent = "Click Score Chapter to evaluate audio with Gemini Decision";
          metricsRow.replaceChildren();
          flagsRow.hidden = true;
          hintEl.hidden = true;
          if (applyHintBtn) applyHintBtn.hidden = true;
        }
      } else {
        decCard.hidden = true;
      }
    }

    // Saved Takes (A/B Compare & Rollback)
    const histBox = $("render-take-history-box");
    const histList = $("render-take-history");
    const histCount = $("render-take-history-count");
    if (histBox && histList) {
      const takes = sc.take_history || [];
      if (takes.length) {
        histBox.hidden = false;
        const pinnedCount = takes.filter((t) => Boolean(t.pinned)).length;
        if (histCount) {
          histCount.textContent = pinnedCount
            ? `${takes.length} saved · ${pinnedCount} pinned`
            : `${takes.length} saved`;
        }
        histList.replaceChildren(...takes.map((tk) => {
          const dec = tk.decision && tk.decision.status === "done" ? tk.decision : null;
          const isPinned = Boolean(tk.pinned);
          const scoreEl = dec
            ? h("span", {
              class: `chip mono ${dec.pass ? "chip-ok" : (dec.score < 55 ? "chip-danger" : "chip-warn")}`,
              text: `${dec.score}`,
              title: `QC: ${dec.score}/100${dec.label ? ` (${dec.label})` : ""}`,
            })
            : null;
          const pinBadge = isPinned
            ? h("span", {
              class: "chip chip-ok mono",
              text: "Pinned",
              title: "Secured: never auto-pruned when regenerating",
            })
            : null;
          const playingThis = state.takePreview.sceneId === sc.scene_id && state.takePreview.takeId === tk.take_id;
          const tkTitle = tk.label ? `${tk.label} · ${(tk.duration_s || 0).toFixed(1)}s` : `${tk.take_id} · ${(tk.duration_s || 0).toFixed(1)}s`;
          const txA = (tk.render_transcript?.host_a || "").trim();
          const txB = (tk.render_transcript?.host_b || "").trim();
          const tipBits = [
            tk.take_id,
            isPinned ? "PINNED (secured from auto-pruning)" : "",
            `cfg ${Number(tk.guidance_scale || 1.7).toFixed(2)}`,
            tk.director_tweak ? `tweak: ${tk.director_tweak}` : "",
            txA ? `A: ${txA.slice(0, 90)}` : "",
            txB ? `B: ${txB.slice(0, 90)}` : "",
          ].filter(Boolean).join(" · ");
          return h("div", { class: `row-between wrap-gap decision-bar ${isPinned ? "is-take-pinned" : ""}`, title: tipBits },
            h("span", { class: "row-gap-sm small mono" },
              pinBadge,
              scoreEl,
              h("span", { text: tkTitle }),
            ),
            h("span", { class: "row-gap-sm" },
              h("button", {
                type: "button",
                class: `btn btn-xs ${playingThis ? "btn-primary" : ""}`,
                text: playingThis ? "Stop" : "Play",
                onclick: () => toggleTakePreview(sc.scene_id, tk.take_id),
              }),
              h("button", {
                type: "button",
                class: `btn btn-xs ${isPinned ? "btn-pin-active" : ""}`,
                text: isPinned ? "Unpin" : "Pin",
                "aria-pressed": String(isPinned),
                title: isPinned ? "Unpin take so it can be pruned normally" : "Secure take so it is never auto-pruned",
                disabled: jobBusy || isBusy("pin_take"),
                onclick: guard(async () => {
                  await withBusyOp("pin_take", null, "", async () => {
                    await flushDirty();
                    const res = await api.post(projectUrl("/project/scene/pin_take"), {
                      scene_id: sc.scene_id,
                      take_id: tk.take_id,
                      pinned: !isPinned,
                    });
                    setProjectPayload(res);
                    toast(res.status || (isPinned ? `Unpinned take ${tk.take_id}.` : `Secured take ${tk.take_id}.`));
                  });
                }),
              }),
              h("button", {
                type: "button",
                class: "btn btn-xs",
                text: "Restore",
                disabled: jobBusy || isBusy("restore_take"),
                onclick: guard(async () => {
                  stopTakePreview();
                  await withBusyOp("restore_take", null, "", async () => {
                    await flushDirty();
                    const res = await api.post(projectUrl("/project/scene/restore_take"), {
                      scene_id: sc.scene_id,
                      take_id: tk.take_id,
                    });
                    setProjectPayload(res);
                    toast(res.status || `Restored take ${tk.take_id}.`);
                  });
                }),
              }),
            ),
          );
        }));
      } else {
        histBox.hidden = true;
        histList.replaceChildren();
      }
    }

    // Guided beats vs Actual spoken transcript check
    const nameA = state.project.speakers.host_a.name;
    const nameB = state.project.speakers.host_b.name;
    const beatsEl = $("render-guided-beats");
    if (beatsEl) {
      const beats = sc.display_script || [];
      if (!beats.length) {
        beatsEl.replaceChildren(h("span", { class: "muted", text: "No beats defined for this chapter." }));
      } else {
        const showAtTag = isTimedBeatBackend();
        beatsEl.replaceChildren(...beats.map((b, i) => {
          const isB = b.speaker === "host_b";
          const atTag = showAtTag && b.at_s !== undefined && b.at_s !== null && b.at_s !== "" ? ` @${b.at_s}s` : "";
          return h("div", { class: "compare-line" },
            h("strong", { class: isB ? "host-b-text" : "host-a-text", text: `${i + 1}.${atTag} ${isB ? nameB : nameA}${b.cue ? ` (${b.cue})` : ""}: ` }),
            h("span", { text: b.text }),
          );
        }));
      }
    }
    const actualEl = $("render-actual-transcript");
    if (actualEl) {
      const rtx = sc.render_transcript || {};
      const ta = (rtx.host_a || "").trim();
      const tb = (rtx.host_b || "").trim();
      if (ta || tb) {
        actualEl.replaceChildren(
          ta ? h("div", { class: "compare-line" }, h("strong", { class: "host-a-text", text: `${nameA}: ` }), h("span", { text: ta })) : null,
          tb ? h("div", { class: "compare-line" }, h("strong", { class: "host-b-text", text: `${nameB}: ` }), h("span", { text: tb })) : null,
        );
      } else if ((sc.words || []).length) {
        const wA = sc.words.filter((w) => w.speaker === "host_a").map((w) => w.word).join(" ");
        const wB = sc.words.filter((w) => w.speaker === "host_b").map((w) => w.word).join(" ");
        actualEl.replaceChildren(
          wA ? h("div", { class: "compare-line" }, h("strong", { class: "host-a-text", text: `${nameA}: ` }), h("span", { text: wA })) : null,
          wB ? h("div", { class: "compare-line" }, h("strong", { class: "host-b-text", text: `${nameB}: ` }), h("span", { text: wB })) : null,
        );
      } else {
        actualEl.replaceChildren(h("span", { text: row.rendered_stems ? "Rendered stems ready — align in Step 4 or re-render to capture live Haru transcript here." : "Render this chapter to see what Haru actually spoke compared to your guided beats." }));
      }
    }
  }

  function _estimateCompactSfxTokens(scenes) {
    // Mirrors backend compact turn-and-gap serialization (~340 sys tokens + ~1.35 tokens/word).
    let wordsTotal = 0;
    for (const sc of scenes) {
      if ((sc.words || []).length) {
        wordsTotal += sc.words.length;
      } else {
        for (const t of sc.display_script || []) {
          wordsTotal += String(t.text || "").split(/\s+/).filter(Boolean).length;
        }
      }
    }
    return Math.max(280, Math.round(320 + scenes.length * 24 + wordsTotal * 1.35));
  }

  function renderStep4Align() {
    if (!state.project) return;
    const gpuAvail = hasLocalAlignGpu();
    const jobBusy = isJobActive();
    const alignBanner = $("workshop-banner-align");
    if (alignBanner) {
      if (!gpuAvail) {
        alignBanner.textContent = "Workshop CPU Mode: Inspect aligned words, add quick presets or propose/edit Track 3 SFX cues, nudge offsets & gains, and Recomposite Track 3 on CPU. Run Stem Alignment and Stable Audio SFX synthesis in Studio (GPU).";
        alignBanner.hidden = false;
      } else {
        alignBanner.hidden = true;
      }
    }
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [], words: [], sfx_cues: [] };
    const renderedCount = tl.scenes.filter((s) => s.rendered_stems).length;
    const missingAlignRows = tl.scenes.filter((s, idx) => {
      if (typeof s.needs_align === "boolean") return s.needs_align;
      return Boolean(s.rendered_stems && !(scenes[idx]?.words || []).length);
    });
    const missingAlignCount = missingAlignRows.length;
    const totalSfxCount = (tl.sfx_cues || []).length;
    const missingSfxCount = (tl.sfx_cues || []).filter((c) => !c.rendered).length;

    const alignPrereq = $("align-prereq-banner");
    if (alignPrereq) {
      alignPrereq.hidden = renderedCount > 0;
    }
    const staleBanner = $("align-stale-banner");
    if (staleBanner) {
      const showStale = renderedCount > 0 && missingAlignCount > 0;
      staleBanner.hidden = !showStale;
      if (showStale) {
        const ids = missingAlignRows.map((s) => s.scene_id).join(", ");
        const staleTxt = $("align-stale-text");
        if (staleTxt) {
          staleTxt.textContent = `${missingAlignCount} chapter${missingAlignCount === 1 ? "" : "s"} need${missingAlignCount === 1 ? "s" : ""} word alignment (new or regenerated stems): ${ids}`;
        }
        const staleBtn = $("btn-align-stale-now");
        if (staleBtn) {
          staleBtn.disabled = !gpuAvail || jobBusy;
          staleBtn.textContent = `Align Missing (${missingAlignCount})`;
        }
      }
    }

    const alignMissBtn = $("btn-align-missing");
    if (alignMissBtn) {
      alignMissBtn.textContent = `Align Missing (${missingAlignCount})`;
      alignMissBtn.classList.toggle("btn-primary", missingAlignCount > 0);
      alignMissBtn.disabled = !gpuAvail || missingAlignCount === 0 || jobBusy;
      alignMissBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : (missingAlignCount === 0 ? "All rendered chapters already have up-to-date aligned words." : "Align only rendered chapters whose stems are unaligned or were regenerated"));
    }
    const alignAllBtn = $("btn-align-all");
    if (alignAllBtn) {
      alignAllBtn.disabled = !gpuAvail || renderedCount === 0 || jobBusy;
      alignAllBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : (renderedCount === 0 ? "Render at least one chapter in Step 3 first." : ""));
    }
    const alignedCount = tl.scenes.filter((s, idx) => Boolean(s.rendered_stems && (scenes[idx]?.words || []).length > 0)).length;
    const refineBusy = isBusy("refine_propose") || isBusy("refine_apply");
    const scCur = activeScene();
    const rowCur = tl.scenes[state.sceneIdx] || {};
    const curAligned = Boolean(scCur && rowCur.rendered_stems && (scCur.words || []).length > 0);
    const refineAnalyzeBtn = $("btn-refine-analyze");
    if (refineAnalyzeBtn) {
      refineAnalyzeBtn.disabled = !curAligned || jobBusy || refineBusy;
      refineAnalyzeBtn.title = jobBusy
        ? JOB_BUSY_TIP
        : (!curAligned
          ? "Align this chapter in Phase A first so AI Auto-Cut can inspect its word timeline."
          : `Analyze ${scCur?.scene_id || "chapter"} for repeats, off-topic tangents, stutters, and dead air (CPU + LLM)`);
    }
    const refineAllBtn = $("btn-refine-auto-all");
    if (refineAllBtn) {
      refineAllBtn.textContent = alignedCount > 0 ? `Auto-Cut All (${alignedCount})` : "Auto-Cut All";
      refineAllBtn.disabled = alignedCount === 0 || jobBusy || refineBusy;
      refineAllBtn.title = jobBusy
        ? JOB_BUSY_TIP
        : (alignedCount === 0
          ? "Align at least one rendered chapter in Phase A first."
          : "Analyze and auto-cut repeats/bad segments across all aligned chapters (archives each raw take first)");
    }
    const sfxMissBtn = $("btn-render-sfx-missing");
    if (sfxMissBtn) {
      sfxMissBtn.textContent = `Render Missing SFX (${missingSfxCount})`;
      sfxMissBtn.disabled = !gpuAvail || missingSfxCount === 0 || jobBusy;
      sfxMissBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : (missingSfxCount === 0 ? "No pending SFX cues to render." : "Synthesize only SFX cues that do not have audio files yet"));
    }
    const sfxAllBtn = $("btn-render-sfx-all");
    if (sfxAllBtn) {
      sfxAllBtn.disabled = !gpuAvail || totalSfxCount === 0 || jobBusy;
      sfxAllBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : (totalSfxCount === 0 ? "Add a preset or propose SFX cues first." : ""));
    }
    const compBtn = $("btn-composite-sfx");
    if (compBtn) {
      compBtn.disabled = totalSfxCount === 0 || jobBusy || isBusy("sfx_composite");
      compBtn.title = jobBusy ? JOB_BUSY_TIP : (totalSfxCount === 0 ? "Add at least one SFX cue first." : "");
    }
    const proposeBusy = isBusy("sfx_propose");
    const parseSfxBusy = isBusy("sfx_parse");
    const proposeBtn = $("btn-propose-sfx");
    if (proposeBtn) {
      proposeBtn.disabled = !scenes.length || jobBusy || proposeBusy || parseSfxBusy;
      proposeBtn.title = jobBusy ? JOB_BUSY_TIP : (!scenes.length ? "Plan chapters in Step 1 first." : "");
    }
    const copySfxBtn = $("btn-copy-sfx-prompt");
    if (copySfxBtn) copySfxBtn.disabled = !scenes.length || proposeBusy;
    const parseSfxBtn = $("btn-parse-sfx-reply");
    if (parseSfxBtn) parseSfxBtn.disabled = !scenes.length || jobBusy || proposeBusy || parseSfxBusy;
    const proposeStatus = $("sfx-propose-status");
    if (proposeStatus) proposeStatus.hidden = !proposeBusy;

    const alignSum = $("align-chapters-summary");
    if (alignSum) alignSum.textContent = `${totalSfxCount} SFX`;

    const activeSceneIds = new Set(state.activeRun?.progress?.active_scenes || []);
    $("align-scene-tabs").replaceChildren(...scenes.map((sc, idx) => {
      const isActiveJob = jobBusy && activeSceneIds.has(sc.scene_id);
      const tlRow = tl.scenes[idx] || {};
      const needsAlign = typeof tlRow.needs_align === "boolean"
        ? tlRow.needs_align
        : Boolean(tlRow.rendered_stems && !(sc.words || []).length);
      const wordCnt = (sc.words || []).length || tlRow.word_count || 0;
      const sfxCnt = (sc.sfx_cues || []).length;
      const badgeText = isActiveJob
        ? (state.activeRun?.kind === "refine" ? "Refining…" : "Aligning…")
        : needsAlign
          ? "Needs Align"
          : (tlRow.rendered_stems && wordCnt > 0 ? "Aligned" : (tlRow.rendered_stems ? "Stems Only" : "Pending Step 3"));
      const badgeCls = isActiveJob
        ? "chip"
        : needsAlign
          ? "chip chip-warn"
          : (tlRow.rendered_stems && wordCnt > 0 ? "chip chip-ok" : "chip-outline");
      return h("button", {
        type: "button",
        class: `strip-tile ${isActiveJob ? "is-rendering" : ""}`,
        "aria-pressed": String(idx === state.sceneIdx),
        title: needsAlign ? `${sc.scene_id} stems were rendered or regenerated and need alignment` : "",
        onclick: () => { stopRefinePreview(); state.sceneIdx = idx; state.selectedWordId = ""; state.selectedCueIdx = 0; renderStep4Align(); },
      },
        h("div", { class: "row-between" },
          h("span", { class: "mono small", text: sc.scene_id }),
          h("span", { class: badgeCls, text: badgeText }),
        ),
        h("strong", { text: sc.title }),
        h("div", { class: "row-between small muted mono" },
          h("span", { text: `${wordCnt}w${sc.last_refine?.removed_s > 0 ? ` · -${sc.last_refine.removed_s}s` : ""}` }),
          h("span", { class: sfxCnt ? "sfx-text" : "", text: `${sfxCnt} SFX` }),
        ),
      );
    }));

    const sc = activeScene();
    const alignTitle = $("align-inspector-title");
    if (alignTitle) {
      alignTitle.textContent = sc ? `Isolated Word Timeline · ${sc.scene_id} ${sc.title}` : "Isolated Word Timeline";
    }
    const activeRow = tl.scenes[state.sceneIdx] || {};
    const alignOneBtn = $("btn-align-one");
    if (alignOneBtn) {
      const needsOne = Boolean(activeRow.needs_align);
      alignOneBtn.textContent = needsOne ? `Align ${sc?.scene_id || "Chapter"}` : `Re-align ${sc?.scene_id || "Chapter"}`;
      alignOneBtn.classList.toggle("btn-primary", needsOne);
      alignOneBtn.disabled = !sc || !gpuAvail || !activeRow.rendered_stems || jobBusy;
      alignOneBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : (!activeRow.rendered_stems ? "Render this chapter in Step 3 first." : `Run isolated stem alignment for ${sc?.scene_id || "this chapter"}`));
    }
    const scopeSel = $("sfx-propose-scope");
    if (scopeSel) scopeSel.value = state.sfxScope || "all";
    const tokChip = $("sfx-token-estimate");
    if (tokChip) {
      const scoped = (state.sfxScope === "scene" && sc) ? [sc] : scenes;
      tokChip.textContent = `~${_estimateCompactSfxTokens(scoped)} tokens (compact)`;
    }

    // Adaptive Sound Style & SFX Level (Low -> Rich) controls
    const sfxBus = state.project.sfx_bus || { profile: "auto", level: "auto", gain_db: 0, pan: 0 };
    const profileSel = $("sfx-profile-select");
    if (profileSel) {
      const profiles = state.boot?.sfx_profiles || [];
      if (profiles.length && profileSel.options.length !== profiles.length) {
        profileSel.replaceChildren(...profiles.map((p) => h("option", { value: p.id, text: p.label })));
      }
      profileSel.value = sfxBus.profile || "auto";
      profileSel.disabled = jobBusy;
    }
    const levelSel = $("sfx-level-select");
    if (levelSel) {
      const levels = state.boot?.sfx_levels || [];
      if (levels.length && levelSel.options.length !== levels.length) {
        levelSel.replaceChildren(...levels.map((l) => h("option", { value: l.id, text: l.label })));
      }
      levelSel.value = sfxBus.level || "auto";
      levelSel.disabled = jobBusy;
    }
    const resolved = state.sfxResolved || {
      requested_profile: sfxBus.profile || "auto",
      requested_level: sfxBus.level || "auto",
      profile: "professional",
      profile_short_label: "Professional",
      level: "balanced",
      level_short_label: "Balanced",
      cue_budget: { min: 3, max: 6 },
      palette: "",
      reason: "",
    };
    const budgetChip = $("sfx-budget-chip");
    if (budgetChip) {
      const autoTag = resolved.requested_profile === "auto" ? "Auto → " : "";
      const bMin = resolved.cue_budget?.min ?? 3;
      const bMax = resolved.cue_budget?.max ?? 6;
      budgetChip.textContent = `${autoTag}${resolved.profile_short_label} · ${resolved.level_short_label} · ${bMin}–${bMax} cues`;
    }
    const summaryEl = $("sfx-adaptive-summary");
    if (summaryEl) {
      const ident = state.project.sfx_identity;
      const parts = [];
      if (resolved.reason) parts.push(resolved.reason);
      if (ident?.mood) parts.push(`Mood: ${ident.mood}`);
      const pal = ident?.palette || resolved.palette || "";
      if (pal) parts.push(`Palette: ${pal}`);
      summaryEl.textContent = parts.join(" · ") || "Auto-adapts instruments, beds, and cue density to episode content.";
    }

    // Quick-add zero-token style-matched SFX presets
    const presetBar = $("sfx-presets-bar");
    const presetsHeading = $("sfx-presets-heading");
    const allStylesBtn = $("btn-sfx-presets-all");
    if (allStylesBtn) {
      allStylesBtn.setAttribute("aria-pressed", String(Boolean(state.sfxPresetsAll)));
    }
    if (presetsHeading) {
      presetsHeading.textContent = state.sfxPresetsAll
        ? "Quick Presets · All Styles"
        : `Quick Presets · ${resolved.profile_short_label}`;
    }
    if (presetBar) {
      const allPresets = state.boot?.sfx_presets || [];
      const matching = state.sfxPresetsAll
        ? allPresets
        : allPresets.filter((p) => !p.profile || p.profile === resolved.profile);
      const visiblePresets = matching.length ? matching : allPresets;
      presetBar.replaceChildren(...visiblePresets.map((preset) =>
        h("button", {
          type: "button",
          class: "btn btn-xs",
          disabled: !sc || jobBusy,
          title: `${preset.reason} (${preset.duration_s}s, ${preset.gain_db} dB${preset.motif_id ? `, motif: ${preset.motif_id}` : ""})`,
          text: `+ ${preset.label}`,
          onclick: guard(async () => {
            if (!state.project || !sc) return;
            const words = sc.words || [];
            let anchorId = state.selectedWordId || (words[0]?.id || "");
            if (preset.anchor_hint === "start" && words.length) anchorId = words[0].id;
            else if (preset.anchor_hint === "end" && words.length) anchorId = words[words.length - 1].id;
            const cid = newMediaId("sfx");
            const motifId = String(preset.motif_id || "").trim();
            const newCue = {
              cue_id: cid,
              role: preset.role,
              reason: preset.reason,
              anchor_word_id: anchorId,
              offset_ms: preset.offset_ms,
              prompt: preset.prompt,
              duration_s: preset.duration_s,
              gain_db: preset.gain_db,
              pan: Number(preset.pan || 0),
              loop: Boolean(preset.loop),
              muted: false,
              file: motifId ? `scenes/_motifs/${motifId}.wav` : `scenes/${sc.scene_id}/${cid}.wav`,
            };
            if (motifId) newCue.motif_id = motifId;
            sc.sfx_cues.push(newCue);
            state.selectedCueIdx = sc.sfx_cues.length - 1;
            activateSfxTab("tab-sfx-cues");
            await persistProject();
            toast(`Added "${preset.label}" (${cid}) to ${sc.scene_id}.`);
          }),
        }),
      ));
    }

    if (!sc) return;
    const sceneWords = (tl.words || []).filter((w) => w.scene_id === sc.scene_id);
    const wordsA = sceneWords.filter((w) => w.speaker === "host_a");
    const wordsB = sceneWords.filter((w) => w.speaker === "host_b");
    if (!sceneWords.some((w) => w.id === state.selectedWordId)) {
      state.selectedWordId = sceneWords.length ? sceneWords[0].id : "";
    }

    $("align-count-a").textContent = `${wordsA.length} words`;
    $("align-count-b").textContent = `${wordsB.length} words`;

    const nameA = state.project.speakers?.host_a?.name || "Host A";
    const nameB = state.project.speakers?.host_b?.name || "Host B";
    const activeProposal = sc ? state.refineProposals[sc.scene_id] : null;
    const refineBox = $("align-refine-box");
    if (refineBox) {
      if (isBusy("refine_propose") && sc) {
        refineBox.hidden = false;
        refineBox.className = "refine-box stack-sm";
        refineBox.replaceChildren(
          h("div", { class: "inline-busy small muted" },
            h("span", { class: "spinner", "aria-hidden": "true" }),
            h("span", { text: `Analyzing ${sc.scene_id} isolated word timeline for repeats, hallucinations, and dead air…` }),
          ),
        );
      } else if (activeProposal && sc) {
        refineBox.hidden = false;
        refineBox.className = "refine-box stack-sm";
        const cuts = activeProposal.cuts || [];
        const enabledCuts = cuts.filter((c) => c.enabled !== false);
        const estRemovedS = enabledCuts
          .filter((c) => c.action === "delete_both")
          .reduce((acc, c) => acc + Math.max(0, Number(c.duration_ms || 0)) / 1000, 0);
        const origS = Number(activeProposal.original_duration_s || 0);
        const estNewS = Math.max(0, origS - estRemovedS);
        const catLabels = {
          repetition: "Repetition",
          hallucination: "Hallucination",
          stutter: "Stutter",
          dead_air: "Dead Air",
          bad_ending: "Bad Ending",
          clutter: "Clutter",
        };
        const headerEl = h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap-sm wrap-gap" },
            h("strong", { text: `AI Auto-Cut Proposal · ${sc.scene_id}` }),
            h("span", {
              class: "chip chip-warn mono",
              text: cuts.length
                ? `${enabledCuts.length}/${cuts.length} selected · ${origS.toFixed(1)}s → ${estNewS.toFixed(1)}s (-${estRemovedS.toFixed(1)}s)`
                : "Clean take · 0 cuts",
            }),
          ),
          h("div", { class: "row-gap-sm" },
            cuts.length
              ? h("button", {
                  type: "button",
                  class: "btn btn-xs",
                  text: enabledCuts.length === cuts.length ? "Uncheck All" : "Check All",
                  onclick: () => {
                    const nextVal = enabledCuts.length !== cuts.length;
                    for (const c of cuts) c.enabled = nextVal;
                    renderStep4Align();
                  },
                })
              : null,
            h("button", {
              type: "button",
              class: "btn btn-xs",
              text: "Dismiss",
              onclick: () => {
                stopRefinePreview();
                delete state.refineProposals[sc.scene_id];
                renderStep4Align();
              },
            }),
          ),
        );
        const summaryEl = activeProposal.summary
          ? h("div", { class: "small muted", text: activeProposal.summary })
          : null;
        const listNode = cuts.length
          ? h("div", { class: "refine-cut-list" }, ...cuts.map((cut) => {
              const isChecked = cut.enabled !== false;
              const isPlaying = state.refinePreview.sceneId === sc.scene_id && state.refinePreview.cutId === cut.cut_id;
              const actionTag = cut.action === "mute_host"
                ? `Mute ${cut.speaker === "host_b" ? nameB : nameA}`
                : "Cut Both";
              const actionCls = cut.action === "mute_host" ? "chip chip-warn" : "chip chip-danger";
              const durLbl = `${(Math.max(0, Number(cut.duration_ms || 0)) / 1000).toFixed(1)}s`;
              return h("div", { class: `refine-cut-row${isChecked ? "" : " is-unchecked"}` },
                h("input", {
                  type: "checkbox",
                  checked: isChecked,
                  "aria-label": `Toggle ${cut.cut_id}`,
                  onchange: (e) => {
                    cut.enabled = Boolean(e.target.checked);
                    renderStep4Align();
                  },
                }),
                h("div", { class: "refine-cut-body" },
                  h("div", { class: "row-between wrap-gap" },
                    h("div", { class: "row-gap-sm wrap-gap" },
                      h("span", { class: actionCls, text: actionTag }),
                      h("span", { class: "chip-outline mono", text: catLabels[cut.category] || cut.category || "Edit" }),
                      h("span", { class: "mono small muted", text: `${fmtTime(cut.start_ms)}–${fmtTime(cut.end_ms)} · -${durLbl}` }),
                    ),
                    h("button", {
                      type: "button",
                      class: "btn btn-xs mono",
                      text: isPlaying ? "■ Stop" : "▶ Audition",
                      title: "Listen to both stems around this cut region before applying",
                      onclick: () => toggleRefineCutPreview(sc.scene_id, cut),
                    }),
                  ),
                  cut.text ? h("div", { class: "refine-cut-text", text: `“${cut.text}”` }) : null,
                  cut.reason ? h("div", { class: "refine-cut-reason", text: cut.reason }) : null,
                ),
              );
            }))
          : null;
        const footerNode = cuts.length
          ? h("div", { class: "row-between wrap-gap" },
              h("span", { class: "small muted", text: "Original unedited stems are automatically archived in Saved Takes before splicing." }),
              h("button", {
                type: "button",
                class: "btn btn-primary btn-small",
                id: "btn-refine-apply-selected",
                disabled: enabledCuts.length === 0 || jobBusy || isBusy("refine_apply"),
                text: isBusy("refine_apply") ? "Splicing Stems…" : `Apply ${enabledCuts.length} Selected Edit${enabledCuts.length === 1 ? "" : "s"}`,
                onclick: guard(async () => {
                  stopRefinePreview();
                  await withBusyOp("refine_apply", "btn-refine-apply-selected", "Splicing Stems…", async () => {
                    const res = await api.post(projectUrl("/project/refine/apply"), {
                      scene_id: sc.scene_id,
                      cuts: enabledCuts,
                      summary: activeProposal.summary || "",
                    });
                    delete state.refineProposals[sc.scene_id];
                    setProjectPayload(res);
                    toast(res.status);
                  }, { bannerStage: "AI Auto-Cut", bannerText: `Splicing dual stems and remapping words for ${sc.scene_id}…` });
                }),
              }),
            )
          : null;
        refineBox.replaceChildren(...[headerEl, summaryEl, listNode, footerNode].filter(Boolean));
      } else if (sc?.last_refine) {
        const lr = sc.last_refine;
        const hasBackup = Boolean(
          lr.backup_take_id && (sc.take_history || []).some((tk) => tk.take_id === lr.backup_take_id),
        );
        refineBox.hidden = false;
        refineBox.className = "refine-box is-done";
        refineBox.replaceChildren(
          h("div", { class: "row-between wrap-gap" },
            h("div", { class: "row-gap-sm wrap-gap" },
              h("span", { class: "chip chip-ok", text: "AI Refined" }),
              h("span", {
                class: "mono small",
                text: `${lr.cuts_applied} edit${lr.cuts_applied === 1 ? "" : "s"} · ${Number(lr.original_duration_s || 0).toFixed(1)}s → ${Number(lr.refined_duration_s || 0).toFixed(1)}s (-${Number(lr.removed_s || 0).toFixed(1)}s)`,
              }),
              lr.summary ? h("span", { class: "small muted", text: lr.summary }) : null,
            ),
            h("div", { class: "row-gap-sm" },
              hasBackup
                ? h("button", {
                    type: "button",
                    class: "btn btn-xs",
                    disabled: jobBusy || refineBusy,
                    text: "Undo Cut (Restore Raw)",
                    title: `Restore pre-cut raw take ${lr.backup_take_id} (archived in Saved Takes)`,
                    onclick: guard(async () => {
                      stopRefinePreview();
                      const res = await api.post(projectUrl("/project/scene/restore_take"), {
                        scene_id: sc.scene_id,
                        take_id: lr.backup_take_id,
                      });
                      delete state.refineProposals[sc.scene_id];
                      setProjectPayload(res);
                      toast(`Restored raw pre-cut stems for ${sc.scene_id}.`);
                    }),
                  })
                : null,
            ),
          ),
        );
      } else {
        refineBox.hidden = true;
        refineBox.replaceChildren();
      }
    }

    const enabledProposedCuts = (activeProposal?.cuts || []).filter((c) => c.enabled !== false);
    const wordCutClass = (w) => {
      if (!enabledProposedCuts.length) return "";
      const mid = (Number(w.start_ms || 0) + Number(w.end_ms || 0)) / 2;
      for (const c of enabledProposedCuts) {
        if (mid >= Number(c.start_ms || 0) && mid <= Number(c.end_ms || 0)) {
          if (c.action === "delete_both") return "is-cut-proposed";
          if (c.action === "mute_host" && c.speaker === w.speaker) return "is-mute-proposed";
        }
      }
      return "";
    };

    const cueByWord = new Map((sc.sfx_cues || []).map((c) => [c.anchor_word_id, c.cue_id]));
    const row = tl.scenes[state.sceneIdx] || {};

    // Visual 2-Track Mini-Timeline for Step 4
    const miniTl = $("align-mini-timeline");
    if (miniTl) {
      const durMs = Math.max(1000, Number(row.duration_ms || 0));
      if (row.rendered_stems && (wordsA.length || wordsB.length)) {
        const makeLaneBlocks = (list, cls) => {
          const blocks = [];
          let cur = null;
          for (const w of list) {
            const s = Number(w.start_ms || 0);
            const e = Number(w.end_ms || s + 100);
            if (cur && s - cur.end <= 350) {
              cur.end = Math.max(cur.end, e);
            } else {
              cur = { start: s, end: e };
              blocks.push(cur);
            }
          }
          return blocks.map((b) => {
            const left = Math.max(0, Math.min(100, (b.start / durMs) * 100));
            const width = Math.max(0.4, Math.min(100 - left, ((b.end - b.start) / durMs) * 100));
            return h("span", {
              class: `align-tl-seg ${cls}`,
              style: `left:${left.toFixed(2)}%;width:${width.toFixed(2)}%`,
            });
          });
        };
        const cutBlocks = enabledProposedCuts.map((c) => {
          const left = Math.max(0, Math.min(100, (Number(c.start_ms || 0) / durMs) * 100));
          const width = Math.max(0.5, Math.min(100 - left, (Math.max(0, Number(c.end_ms || 0) - Number(c.start_ms || 0)) / durMs) * 100));
          return h("span", { class: "align-tl-seg is-cut", style: `left:${left.toFixed(2)}%;width:${width.toFixed(2)}%` });
        });
        const wordById = new Map(sceneWords.map((w) => [w.id, w]));
        const sfxPins = (sc.sfx_cues || []).filter((c) => !c.muted).map((c) => {
          const anchor = wordById.get(c.anchor_word_id || "");
          const tMs = Math.max(0, (anchor ? Number(anchor.start_ms || 0) : 0) + Number(c.offset_ms || 0));
          const left = Math.max(0, Math.min(99.5, (tMs / durMs) * 100));
          return h("span", { class: "align-tl-pin", style: `left:${left.toFixed(2)}%`, title: `${c.cue_id} @ ${fmtTime(tMs)}` });
        });
        const onSeekTimeline = (ev) => {
          const rect = ev.currentTarget?.getBoundingClientRect?.();
          if (!rect || rect.width <= 0) return;
          const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
          auditionSceneInContext(sc, (frac * durMs) / 1000, 6.0);
        };
        miniTl.replaceChildren(
          h("div", { class: "align-tl-head mono" },
            h("span", { text: `2-Track Speech + SFX Map · ${fmtTime(durMs)}` }),
            h("span", { text: "Click anywhere to audition dialogue + SFX" }),
          ),
          h("div", { class: "align-tl-lane", title: `${nameA} lane — click to audition`, onclick: onSeekTimeline },
            ...makeLaneBlocks(wordsA, "is-a"), ...cutBlocks, ...sfxPins,
          ),
          h("div", { class: "align-tl-lane", title: `${nameB} lane — click to audition`, onclick: onSeekTimeline },
            ...makeLaneBlocks(wordsB, "is-b"), ...cutBlocks, ...sfxPins,
          ),
        );
        miniTl.hidden = false;
      } else {
        miniTl.hidden = true;
      }
    }

    const audWordBtn = $("btn-align-audition-word");
    if (audWordBtn) audWordBtn.disabled = !row.rendered_stems || !state.selectedWordId;
    const editWordBtn = $("btn-align-edit-word");
    if (editWordBtn) editWordBtn.disabled = !state.selectedWordId || jobBusy;

    const editSelectedWord = (wordObj) => {
      if (!wordObj || typeof prompt !== "function") return;
      const next = prompt(`Edit aligned word (${wordObj.id} · ${wordObj.start_ms}–${wordObj.end_ms}ms):`, wordObj.word);
      if (next === null) return;
      const clean = next.trim();
      if (!clean || clean === wordObj.word) return;
      const target = (sc.words || []).find((item) => item.id === wordObj.id);
      if (!target) return;
      target.word = clean;
      markDirty();
      renderStep4Align();
      toast(`Updated word ${wordObj.id} → "${clean}".`);
    };

    const renderLane = (el, list) => {
      if (!list.length) {
        el.replaceChildren(h("span", {
          class: "small muted",
          text: row.rendered_stems
            ? "Stems were regenerated or not aligned yet — click Align Missing or Align Chapter above."
            : "No aligned words yet. Run Isolated Stem Alignment after Step 3.",
        }));
        return;
      }
      el.replaceChildren(
        ...(row.stale_alignment
          ? [h("span", { class: "chip chip-warn", text: "Stale words from earlier take — re-align this chapter" })]
          : []),
        ...list.map((w) => {
          const tag = cueByWord.get(w.id);
          const cutCls = wordCutClass(w);
          return h("button", {
            type: "button",
            class: `word-chip ${state.selectedWordId === w.id ? "is-picked" : ""} ${w.overlap ? "is-ovl" : ""} ${cutCls}`,
            title: `${w.id} · ${w.start_ms}–${w.end_ms}ms · Click to pin · Shift+Click to audition · Alt+Click to edit`,
            onclick: (ev) => {
              state.selectedWordId = w.id;
              if (ev?.altKey) {
                editSelectedWord(w);
                return;
              }
              if (ev?.shiftKey) {
                auditionSceneInContext(sc, Math.max(0, Number(w.start_ms || 0) / 1000 - 1.2), 5.0);
              }
              if (tag) {
                const cIdx = (sc.sfx_cues || []).findIndex((c) => c.cue_id === tag);
                if (cIdx >= 0) state.selectedCueIdx = cIdx;
              }
              renderStep4Align();
            },
          },
            h("span", { class: "word-chip-top" },
              h("span", { text: `${w.word}${w.overlap ? " [OVL]" : ""}` }),
              tag ? h("span", { class: "word-sfx-pin", text: tag }) : null,
            ),
            h("span", { class: "w-ms mono", text: `${w.id} · ${w.start_ms}–${w.end_ms}ms` }),
          );
        }),
      );
    };
    renderLane($("words-lane-a"), wordsA);
    renderLane($("words-lane-b"), wordsB);

    if (row.rendered_sfx) {
      const sfxSig = String(row.sfx_sig || "");
      const sfxUrl = `/podcast/api/project/audio/scene_sfx?id=${encodeURIComponent(state.project.project_id)}&scene_id=${encodeURIComponent(sc.scene_id)}&v=${encodeURIComponent(sfxSig)}`;
      syncAudioSrc($("audio-scene-sfx"), sfxUrl, `${state.project.project_id}:${sc.scene_id}:${sfxSig}:sfx`);
    } else {
      syncAudioSrc($("audio-scene-sfx"), "", "");
    }

    const cues = sc.sfx_cues || [];
    const tlCueMap = new Map((tl.sfx_cues || []).filter((c) => c.scene_id === sc.scene_id).map((c) => [c.cue_id, c]));
    if (state.selectedCueIdx >= cues.length) state.selectedCueIdx = Math.max(0, cues.length - 1);
    const listEl = $("sfx-cue-list");
    if (!cues.length) {
      listEl.replaceChildren(h("p", { class: "small muted", text: "No Track 3 SFX cues in this scene. Pick a 0-token Broadcast Preset above, pin to a word, or use AI Propose." }));
      $("sfx-cue-editor").hidden = true;
      return;
    }
    listEl.replaceChildren(...cues.map((c, idx) => {
      const tlCue = tlCueMap.get(c.cue_id);
      const roleLabel = SFX_ROLE_LABELS[c.role] || "";
      const panNote = Math.abs(Number(c.pan || 0)) >= 0.05 ? ` · ${fmtPan(Number(c.pan))}` : "";
      const loopNote = c.loop ? " · loop" : "";
      return h("div", { class: `cue-row ${idx === state.selectedCueIdx ? "is-active" : ""} ${c.muted ? "is-muted" : ""}` },
        h("button", {
          type: "button",
          style: "flex:1;border:0;background:transparent;text-align:left;padding:0;min-width:0",
          onclick: () => { state.selectedCueIdx = idx; renderStep4Align(); },
        },
          h("div", { class: "row-gap-sm wrap-gap" },
            h("strong", { class: "small", text: c.cue_id }),
            roleLabel ? h("span", { class: "chip", text: roleLabel }) : null,
            c.motif_id ? h("span", { class: "chip-outline mono", text: `#${c.motif_id}` }) : null,
            h("span", { class: `chip ${tlCue?.rendered ? "chip-ok" : "chip-outline"}`, text: tlCue?.rendered ? "Ready" : "Pending" }),
          ),
          h("div", { class: "small", text: c.reason || c.prompt.slice(0, 48) }),
          h("div", { class: "mono small muted", text: `${c.anchor_word_id || "start"} (${c.offset_ms >= 0 ? "+" : ""}${c.offset_ms}ms) · ${c.duration_s}s · ${c.gain_db} dB${panNote}${loopNote}` }),
        ),
        h("button", {
          type: "button",
          class: "btn btn-xs",
          "aria-pressed": String(Boolean(c.muted)),
          text: "M",
          onclick: guard(async () => {
            c.muted = !c.muted;
            await persistProject();
            const res = await api.post(projectUrl("/project/sfx/composite"), { scene_id: sc.scene_id });
            setProjectPayload(res, { preserveEdits: true });
          }),
        }),
      );
    }));

    const cue = cues[state.selectedCueIdx];
    $("sfx-cue-editor").hidden = !cue;
    if (cue) {
      const tlCue = tlCueMap.get(cue.cue_id);
      $("cue-edit-id").textContent = cue.cue_id;
      const roleBadge = $("cue-edit-role-badge");
      if (roleBadge) {
        const lbl = SFX_ROLE_LABELS[cue.role] || "";
        roleBadge.textContent = lbl;
        roleBadge.hidden = !lbl;
      }
      const roleSel = $("cue-edit-role");
      if (roleSel) {
        const roles = state.boot?.sfx_roles || [];
        if (roles.length && roleSel.options.length !== roles.length) {
          roleSel.replaceChildren(...roles.map((r) => h("option", { value: r.id, text: r.label })));
        }
        roleSel.value = cue.role || "reveal_accent";
      }
      const motifIn = $("cue-edit-motif");
      if (motifIn) motifIn.value = cue.motif_id || "";
      const reasonEl = $("cue-edit-reason");
      if (reasonEl) {
        reasonEl.textContent = cue.reason || "";
        reasonEl.hidden = !cue.reason;
      }
      const cueAudio = $("cue-edit-audio");
      if (cueAudio) {
        if (tlCue?.rendered) {
          const cueSig = String(tlCue.file_sig || "");
          const cueUrl = `/podcast/api/project/audio/cue?id=${encodeURIComponent(state.project.project_id)}&scene_id=${encodeURIComponent(sc.scene_id)}&cue_id=${encodeURIComponent(cue.cue_id)}&v=${encodeURIComponent(cueSig)}`;
          syncAudioSrc(cueAudio, cueUrl, `${state.project.project_id}:${sc.scene_id}:${cue.cue_id}:${cueSig}:cue`);
          cueAudio.hidden = false;
        } else {
          syncAudioSrc(cueAudio, "", "");
          cueAudio.hidden = true;
        }
      }
      const oneCueBtn = $("btn-render-one-cue");
      if (oneCueBtn) {
        oneCueBtn.disabled = !gpuAvail || jobBusy;
        oneCueBtn.title = !gpuAvail ? NO_GPU_TIP : (jobBusy ? JOB_BUSY_TIP : "Synthesize or re-roll only this SFX cue");
      }
      $("cue-edit-anchor").textContent = `Anchor: ${sc.scene_id} · ${cue.anchor_word_id || "0ms"}`;
      $("cue-edit-prompt").value = cue.prompt;
      $("cue-edit-offset").value = String(cue.offset_ms || 0);
      $("cue-edit-dur").value = String(cue.duration_s || 2.0);
      $("cue-edit-gain").value = String(cue.gain_db ?? -10.0);
      $("cue-edit-gain-val").textContent = `${Number(cue.gain_db ?? -10).toFixed(1)} dB`;
      const panIn = $("cue-edit-pan");
      const panVal = $("cue-edit-pan-val");
      if (panIn) panIn.value = String(cue.pan ?? 0.0);
      if (panVal) panVal.textContent = fmtPan(Number(cue.pan ?? 0.0));
      const loopIn = $("cue-edit-loop");
      if (loopIn) loopIn.checked = Boolean(cue.loop);
    }
  }

  async function loadSubtitlePreview(pid, fmt, reqId) {
    const box = $("sub-code-box");
    box.textContent = "Loading subtitles…";
    try {
      const resp = await fetch(`/podcast/api/project/subtitles/${fmt}?id=${pid}`, { credentials: "same-origin" });
      if (!resp.ok) throw new Error();
      const text = await resp.text();
      if (state.subViewReqId === reqId) box.textContent = text;
    } catch {
      if (state.subViewReqId === reqId) box.textContent = "Unable to load subtitle preview.";
    }
  }

  function renderStep5Mix() {
    if (!state.project) return;
    const pid = encodeURIComponent(state.project.project_id);
    const rate = state.project.export_sample_rate || 32000;
    const spkA = state.project.speakers.host_a;
    const spkB = state.project.speakers.host_b;

    $("bus-name-a").textContent = spkA.name;
    $("bus-name-b").textContent = spkB.name;
    $("k-spk-a").textContent = spkA.name;
    $("k-spk-b").textContent = spkB.name;
    syncAvatarStages();
    ensureOfflineAvatarTracks(false);
    $("export-rate-badge").textContent = `${Math.round(rate / 1000)} kHz WAV`;
    $("mix-total").textContent = fmtTime(state.timeline?.total_ms || 0);

    const tlScenes = state.timeline?.scenes || [];
    const allRendered = tlScenes.length > 0 && tlScenes.every((s) => s.rendered_stems);
    const mixPrereq = $("mix-prereq-banner");
    if (mixPrereq) mixPrereq.hidden = allRendered;
    const buildMixBtn = $("btn-build-mix");
    if (buildMixBtn) {
      const hasBuiltStems = Boolean(state.exports?.track_1_host_a && state.exports?.track_2_host_b);
      const musicMismatch = Boolean(state.musicReady && state.project.music_bus?.enabled && !state.exports?.track_4_music);
      const masterStale = hasBuiltStems && (!state.exports?.podcast_master_stereo || musicMismatch);
      buildMixBtn.disabled = !allRendered || isJobActive() || isBusy("mix_build");
      buildMixBtn.classList.toggle("is-stale", masterStale && !isBusy("mix_build"));
      if (!isBusy("mix_build")) {
        buildMixBtn.textContent = masterStale ? "Rebuild Master (Changes Pending)" : "Build 4-Bus Stems & Master";
      }
      buildMixBtn.title = !allRendered
        ? "Render all chapters in Step 3 before building the 4-bus master mix."
        : (isJobActive() ? JOB_BUSY_TIP : (masterStale ? "Mix levels or Track 4 music changed — click to update exported master WAV/MP3." : ""));
    }
    const playMixBtn = $("btn-mix-play");
    if (playMixBtn) {
      const hasBuilt = Boolean(state.exports?.track_1_host_a && state.exports?.track_2_host_b);
      const canBuild = allRendered && !isJobActive();
      if (hasBuilt) mixer.prepareStreams();
      playMixBtn.disabled = (!hasBuilt && !canBuild) || isBusy("mix_build");
      playMixBtn.title = isBusy("mix_build")
        ? "Preparing 4-bus stems for playback…"
        : (hasBuilt
          ? "Play or pause 4-bus mix"
          : (canBuild ? "Build 4-bus stems and play" : "Render all chapters in Step 3 before playing."));
      if (!hasBuilt && canBuild && !isBusy("mix_build")) {
        const autoKey = mixAutoBuildKey();
        if (autoKey && state.autoMixAttemptKey !== autoKey) {
          state.autoMixAttemptKey = autoKey;
          const schedule = typeof queueMicrotask === "function" ? queueMicrotask : (fn) => Promise.resolve().then(fn);
          schedule(() => {
            if (state.step !== "mix" || state.autoMixAttemptKey !== autoKey || isBusy("mix_build") || isJobActive()) return;
            void buildMixStems({ silentToast: true }).catch((err) => toast(err?.message || String(err), true));
          });
        }
      }
    }
    const activeSceneId = mixer._renderedSceneId || tlScenes[0]?.scene_id || "";
    $("mix-chapter-markers").replaceChildren(...(state.project.scenes || []).map((sc, idx) => {
      const row = tlScenes[idx] || {};
      const startSec = (row.start_ms || 0) / 1000;
      return h("button", {
        type: "button",
        class: `mix-chapter-marker ${sc.scene_id === activeSceneId ? "is-active" : ""}`,
        "data-scene-id": sc.scene_id,
        text: `${fmtTime(row.start_ms || 0)} · ${sc.scene_id} ${sc.title.slice(0, 22)}`,
        onclick: () => {
          mixer.renderTranscriptScene(sc.scene_id);
          if (mixer.playing) mixer.startAt(startSec);
          else { mixer.offsetSec = startSec; mixer.updateKaraokeAt(startSec); }
        },
      });
    }));

    const txSceneTabs = $("mix-transcript-scenes");
    if (txSceneTabs) {
      txSceneTabs.hidden = state.subView !== "live";
      txSceneTabs.replaceChildren(...(state.project.scenes || []).map((sc, idx) => {
        const row = tlScenes[idx] || {};
        const startSec = (row.start_ms || 0) / 1000;
        return h("button", {
          type: "button",
          class: "btn btn-xs",
          "data-scene-id": sc.scene_id,
          "aria-pressed": String(sc.scene_id === activeSceneId),
          text: `${sc.scene_id} · ${sc.title.slice(0, 18)} (${row.word_count || 0}w)`,
          onclick: () => {
            mixer.renderTranscriptScene(sc.scene_id, { force: true });
            if (mixer.playing) mixer.startAt(startSec);
            else { mixer.offsetSec = startSec; mixer.updateKaraokeAt(startSec); }
          },
        });
      }));
    }
    const txSummary = $("mix-transcript-summary");
    if (txSummary) {
      const totalWords = (state.timeline?.words || []).length;
      txSummary.textContent = totalWords
        ? `${totalWords} words across ${(state.project.scenes || []).length} chapters · click any word to seek`
        : "No aligned words yet";
    }

    document.querySelectorAll("#export-rate-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(Number(b.dataset.rate) === rate));
    });

    const mbus = state.project.music_bus || {};
    const busNameMusic = $("bus-name-music");
    if (busNameMusic) {
      if (state.musicReady && mbus.enabled) {
        busNameMusic.textContent = (mbus.name || "Active").slice(0, 22);
      } else if (state.musicReady) {
        busNameMusic.textContent = "Bypassed";
      } else {
        busNameMusic.textContent = "Off";
      }
    }

    for (const k of ["a", "b", "sfx", "music"]) {
      $(`bus-pan-${k}`).value = String(mixer.pan[k]);
      $(`bus-vol-${k}`).value = String(mixer.vol[k]);
      $(`bus-pan-label-${k}`).textContent = fmtPan(mixer.pan[k]);
      const dbVal = linearToDb(mixer.vol[k]);
      $(`bus-db-${k}`).textContent = `${dbVal >= 0 ? "+" : ""}${dbVal.toFixed(1)} dB`;
    }
    mixer.applyBusRouting();
    renderTrack4Music();

    const txDrawer = $("mix-transcript-drawer");
    const txBox = $("live-transcript-box");
    const codeBox = $("sub-code-box");
    document.querySelectorAll("#sub-view-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.sub === state.subView));
    });
    const reqId = ++state.subViewReqId;
    if (state.subView === "live") {
      if (txDrawer) txDrawer.hidden = false;
      txBox.hidden = false;
      codeBox.hidden = true;
      mixer.renderTranscriptScene(activeSceneId);
    } else {
      if (txDrawer) txDrawer.hidden = true;
      txBox.hidden = true;
      codeBox.hidden = false;
      loadSubtitlePreview(pid, state.subView, reqId);
    }

    const audioLinks = [
      ["track_1_host_a.mp3", "track_1_host_a", state.exports.track_1_host_a],
      ["track_2_host_b.mp3", "track_2_host_b", state.exports.track_2_host_b],
      ["track_3_sfx.mp3", "track_3_sfx", state.exports.track_3_sfx],
      ...(state.exports.track_4_music || (state.musicReady && state.project.music_bus?.enabled)
        ? [["track_4_music.mp3", "track_4_music", state.exports.track_4_music]]
        : []),
      ["podcast_master_stereo.mp3", "master", state.exports.podcast_master_stereo],
    ];
    $("export-audio-links").replaceChildren(...audioLinks.map(([label, kind, ok]) =>
      ok
        ? h("a", { class: "btn btn-xs mono", href: `/podcast/api/project/audio/${kind}?id=${pid}&download=1`, download: label, text: label })
        : h("span", { class: "btn btn-xs mono muted", text: `${label} (build mix)` }),
    ));

    const subLinks = [
      ["episode.ass (\\kf)", "ass"],
      ["episode.srt", "srt"],
      ["episode.vtt", "vtt"],
      ["words_aligned.json", "json"],
    ];
    $("export-sub-links").replaceChildren(...subLinks.map(([label, fmt]) =>
      h("a", { class: "btn btn-xs mono", href: `/podcast/api/project/subtitles/${fmt}?id=${pid}`, download: true, text: label }),
    ));
    const bundle = $("btn-download-bundle");
    const ready = allRendered;
    const readyStems = $("export-ready-stems");
    if (readyStems) {
      const doneStems = tlScenes.filter((s) => s.rendered_stems).length;
      readyStems.textContent = `${doneStems}/${tlScenes.length} Stems`;
      readyStems.className = `chip mono ${ready ? "chip-ok" : "chip-warn"}`;
    }
    const readyAlign = $("export-ready-align");
    if (readyAlign) {
      const wCnt = (state.timeline?.words || []).length;
      const sCnt = (state.timeline?.sfx_cues || []).length;
      readyAlign.textContent = `${wCnt} Words · ${sCnt} SFX`;
      readyAlign.className = `chip mono ${wCnt > 0 ? "chip-ok" : ""}`;
    }
    if (ready) bundle.href = `/podcast/api/project/export.zip?id=${pid}`;
    else bundle.removeAttribute("href");
    bundle.setAttribute("aria-disabled", String(!ready));
    bundle.textContent = ready ? "Download Production Bundle (.zip)" : "Render all chapters to download the bundle";
    for (const [btnId, track] of [["btn-avatar-host-a", "host_a"], ["btn-avatar-host-b", "host_b"], ["btn-avatar-mix", "mix"]]) {
      const btn = $(btnId);
      if (!btn) continue;
      const output = { host_a: "track_1_host_a", host_b: "track_2_host_b", mix: "podcast_master_stereo" }[track];
      btn.disabled = !state.exports[output];
      btn.onclick = async () => {
        try {
          await api.post("/project/send-to-avatar", { id: state.project.project_id, track });
          toast("Sent Podcast track to Avatar Studio.");
          try {
            const pick = [...window.parent.document.querySelectorAll(".h3-task-picker label")]
              .find((l) => l.textContent.trim() === "Avatar");
            pick?.querySelector("input")?.click();
          } catch { window.open("/avatar/", "_blank"); }
        } catch (err) {
          toast(err.message || "Could not send Podcast track to Avatar.", true);
        }
      };
    }
  }

  function musicModelMeta(modelId) {
    const models = state.boot?.music_models || [];
    return models.find((m) => m.id === modelId) || models[0] || {
      id: "music",
      label: "MiniMax Music 3",
      description: "",
      min_duration: 10,
      max_duration: 300,
      default_duration: 35,
      available: hasGpu(),
    };
  }

  function musicModelLabel(modelId) {
    if (modelId === "upload") return "Uploaded";
    const found = (state.boot?.music_models || []).find((m) => m.id === modelId);
    return found ? found.label : (modelId || "Music");
  }

  function notifyMusicLibraryChanged() {
    try {
      const ch = new BroadcastChannel("h3_music_library");
      ch.postMessage({ type: "changed", source: "podcast", at: Date.now() });
      ch.close();
    } catch { /* BroadcastChannel unavailable */ }
  }

  async function refreshMusicLibrary() {
    try {
      const res = await api.request("GET", "/music-library");
      state.musicLibrary = res.music_library || [];
      if (state.step === "mix") renderTrack4Music();
    } catch { /* ignore */ }
  }

  function syncMusicModelControls() {
    const sel = $("music-gen-model");
    if (!sel) return;
    const meta = musicModelMeta(sel.value);
    const descEl = $("music-gen-model-desc");
    if (descEl) descEl.textContent = meta.description || "";
    const durEl = $("music-gen-duration");
    if (durEl) {
      durEl.min = String(meta.min_duration || 5);
      durEl.max = String(meta.max_duration || 300);
      const cur = Number(durEl.value || meta.default_duration || 35);
      if (cur > meta.max_duration) durEl.value = String(meta.max_duration);
      if (cur < meta.min_duration) durEl.value = String(meta.min_duration);
    }
    const hintEl = $("music-gen-duration-hint");
    if (hintEl) {
      hintEl.textContent = `Loops seamlessly across the episode (${meta.min_duration}–${meta.max_duration} s).`;
    }
    const genBtn = $("btn-music-generate");
    if (genBtn) {
      genBtn.disabled = !meta.available || isJobActive();
      genBtn.title = !hasGpu()
        ? "Open Podcast Studio on GPU to generate background music (or upload / pick from library on CPU)."
        : (!meta.available ? `${meta.label} is unavailable here.` : (isJobActive() ? JOB_BUSY_TIP : ""));
    }
  }

  function renderTrack4Music() {
    if (!state.project) return;
    const drawerBody = $("music-drawer-body");
    const drawerBtn = $("btn-toggle-music-drawer");
    if (drawerBody) drawerBody.hidden = !state.musicDrawerOpen;
    if (drawerBtn) {
      drawerBtn.setAttribute("aria-expanded", String(state.musicDrawerOpen));
      drawerBtn.textContent = state.musicDrawerOpen ? "Hide Music Controls" : "Configure Music / Ducking";
    }
    const bus = state.project.music_bus || {};
    const pid = encodeURIComponent(state.project.project_id);
    const hasTrack = Boolean(state.musicReady && bus.file);

    const enabledEl = $("music-bus-enabled");
    if (enabledEl) {
      enabledEl.checked = Boolean(bus.enabled);
      enabledEl.disabled = !hasTrack && !bus.enabled;
    }
    const duckEl = $("music-bus-ducking");
    if (duckEl) duckEl.checked = Boolean(bus.ducking);

    const gainDb = bus.gain_db != null && Number.isFinite(Number(bus.gain_db)) ? Number(bus.gain_db) : linearToDb(mixer.vol.music);
    const gainEl = $("music-bus-gain");
    if (gainEl && document.activeElement !== gainEl) gainEl.value = String(gainDb);
    const gainValEl = $("music-bus-gain-val");
    if (gainValEl) gainValEl.textContent = fmtMusicGain(gainDb);

    const duckDepth = Number.isFinite(Number(bus.duck_depth_db)) ? Number(bus.duck_depth_db) : 7.5;
    const duckDepthEl = $("music-bus-duck-depth");
    if (duckDepthEl) {
      duckDepthEl.disabled = !bus.ducking;
      if (document.activeElement !== duckDepthEl) duckDepthEl.value = String(duckDepth);
    }
    const duckDepthValEl = $("music-bus-duck-depth-val");
    if (duckDepthValEl) duckDepthValEl.textContent = !bus.ducking ? "Off" : `−${duckDepth.toFixed(1)} dB`;

    const chip = $("music-status-chip");
    if (chip) {
      if (hasTrack && bus.enabled) {
        chip.textContent = state.exports.track_4_music ? "Track 4 Active" : "Ready (Build Mix)";
        chip.className = "chip chip-ok mono";
      } else if (hasTrack) {
        chip.textContent = "Track Attached (Bypassed)";
        chip.className = "chip mono";
      } else {
        chip.textContent = "No track";
        chip.className = "chip mono";
      }
    }

    const curBar = $("music-current-bar");
    if (curBar) {
      curBar.hidden = !hasTrack;
      if (hasTrack) {
        $("music-current-name").textContent = bus.name || "Background music";
        $("music-current-badge").textContent = bus.preset_name
          ? `${musicModelLabel(bus.model)} · Library: ${bus.preset_name}`
          : musicModelLabel(bus.model);
        const audioEl = $("music-current-audio");
        const srcUrl = `/podcast/api/project/audio/music_source?id=${pid}&v=${encodeURIComponent(bus.file || "")}`;
        if (audioEl && audioEl.dataset.src !== srcUrl) {
          audioEl.src = srcUrl;
          audioEl.dataset.src = srcUrl;
        }
        const saveNameEl = $("music-save-name");
        if (saveNameEl && document.activeElement !== saveNameEl && !saveNameEl.value) {
          saveNameEl.value = bus.preset_name || bus.name || state.project.title || "";
        }
        const promptEl = $("music-current-prompt");
        if (promptEl) {
          const ptext = String(bus.prompt || "").trim();
          promptEl.textContent = ptext ? `Brief: ${ptext.slice(0, 220)}${ptext.length > 220 ? "…" : ""}` : "";
          promptEl.hidden = !ptext;
        }
      }
    }

    const sel = $("music-gen-model");
    if (sel && sel.options.length && bus.model && bus.model !== "upload" && document.activeElement !== sel) {
      if ([...sel.options].some((o) => o.value === bus.model)) sel.value = bus.model;
    }
    syncMusicModelControls();

    const lib = state.musicLibrary || [];
    const tabCount = $("music-lib-tab-count");
    if (tabCount) tabCount.textContent = String(lib.length);

    const listEl = $("music-lib-list");
    if (!listEl) return;
    const q = (state.musicLibQuery || "").trim().toLowerCase();
    const filtered = q
      ? lib.filter((item) => `${item.name} ${item.description || ""} ${item.model || ""}`.toLowerCase().includes(q))
      : lib;
    if (!filtered.length) {
      listEl.replaceChildren(h("p", {
        class: "small muted",
        text: lib.length
          ? `No saved background music matching "${state.musicLibQuery}".`
          : "No saved background music yet. Generate or upload a track and save it to reuse across both Soundstage and Podcast.",
      }));
      return;
    }
    listEl.replaceChildren(...filtered.map((item) => {
      const isCurrent = Boolean(bus.preset_name && bus.preset_name.toLowerCase() === item.name.toLowerCase());
      const isEditing = state.musicLibEditing === item.name;
      const metaParts = [
        musicModelLabel(item.model),
        item.duration > 0 ? `${Math.round(item.duration)} s` : "",
        item.source === "uploaded" ? "Uploaded" : "Generated",
      ].filter(Boolean).join(" · ");

      const children = [
        h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap-sm wrap-gap" },
            h("strong", { text: item.name }),
            h("span", { class: "chip-outline mono", text: metaParts }),
            isCurrent ? h("span", { class: "chip chip-ok", text: "In Episode" }) : null,
          ),
          h("div", { class: "row-gap-sm wrap-gap" },
            h("button", {
              type: "button",
              class: "btn btn-xs btn-primary",
              disabled: isJobActive(),
              text: "Use on Track 4",
              onclick: guard(async () => {
                const res = await api.post(projectUrl("/project/music/apply"), { preset_name: item.name });
                mixer.invalidateCache();
                setProjectPayload(res);
                toast(res.status);
              }),
            }),
            h("button", {
              type: "button",
              class: "btn btn-xs",
              text: isEditing ? "Close" : "Edit",
              onclick: () => {
                state.musicLibEditing = isEditing ? "" : item.name;
                renderTrack4Music();
              },
            }),
            h("button", {
              type: "button",
              class: "btn btn-xs danger-btn",
              text: "Delete",
              onclick: guard(async () => {
                if (!confirm(`Delete saved background music "${item.name}" from the shared library?`)) return;
                const res = await api.post("/music-library/delete", { name: item.name });
                state.musicLibrary = res.music_library || [];
                if (state.musicLibEditing === item.name) state.musicLibEditing = "";
                notifyMusicLibraryChanged();
                renderTrack4Music();
                toast(res.status);
              }),
            }),
          ),
        ),
        item.description ? h("div", { class: "small muted", text: item.description.slice(0, 180) }) : null,
        h("audio", {
          controls: true,
          preload: "none",
          class: "audio-bar",
          src: `/podcast/api/music-library/audio?name=${encodeURIComponent(item.name)}${item.audio_version ? `&v=${encodeURIComponent(item.audio_version)}` : ""}`,
        }),
      ];

      if (isEditing) {
        const nameInput = h("input", { type: "text", value: item.name, maxlength: 64, "aria-label": "Rename background music" });
        const descInput = h("textarea", { rows: 2, value: item.description || "", "aria-label": "Edit background music description" });
        children.push(h("div", { class: "music-lib-edit-box" },
          h("label", { class: "field" }, h("span", { class: "label", text: "Name" }), nameInput),
          h("label", { class: "field" }, h("span", { class: "label", text: "Description / notes" }), descInput),
          h("div", { class: "row-gap-sm" },
            h("button", {
              type: "button",
              class: "btn btn-xs btn-primary",
              text: "Save Changes",
              onclick: guard(async () => {
                const res = await api.post("/music-library/update", {
                  old_name: item.name,
                  name: nameInput.value,
                  description: descInput.value,
                });
                state.musicLibrary = res.music_library || [];
                state.musicLibEditing = "";
                notifyMusicLibraryChanged();
                renderTrack4Music();
                toast(res.status);
              }),
            }),
            h("button", {
              type: "button",
              class: "btn btn-xs",
              text: "Cancel",
              onclick: () => {
                state.musicLibEditing = "";
                renderTrack4Music();
              },
            }),
          ),
        ));
      }

      return h("div", { class: `music-lib-item ${isCurrent ? "is-active" : ""}` }, ...children.filter(Boolean));
    }));
  }

  function renderAll() {
    renderTopbarAndStepper();
    if (state.step === "script") renderStep1Script();
    if (state.step === "speakers") renderStep2Speakers();
    if (state.step === "render") renderStep3Render();
    if (state.step === "align") renderStep4Align();
    if (state.step === "mix") renderStep5Mix();
    if (state.step === "live") {
      liveSim.render();
      syncAvatarStages();
    }
  }

  // --- Event Bindings ---

  document.querySelectorAll(".step").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextStep = btn.dataset.step;
      if (nextStep && nextStep !== "live") state.lastEpisodeStep = nextStep;
      state.step = nextStep;
      renderAll();
    });
  });

  $("btn-mode-episode").addEventListener("click", () => {
    state.step = state.lastEpisodeStep || "script";
    renderAll();
  });

  $("btn-rail-edit-cast").addEventListener("click", () => {
    state.lastEpisodeStep = "speakers";
    state.step = "speakers";
    renderAll();
  });

  const navToStep = (target) => {
    if (target && target !== "live") state.lastEpisodeStep = target;
    state.step = target;
    renderAll();
  };
  $("btn-script-goto-cast")?.addEventListener("click", () => navToStep("speakers"));
  $("btn-script-try-live")?.addEventListener("click", () => navToStep("live"));
  $("btn-speakers-try-live")?.addEventListener("click", () => navToStep("live"));
  $("btn-render-goto-script")?.addEventListener("click", () => navToStep("script"));
  $("btn-render-goto-align")?.addEventListener("click", () => navToStep("align"));
  $("btn-live-goto-cast")?.addEventListener("click", () => navToStep("speakers"));
  $("btn-live-goto-script")?.addEventListener("click", () => navToStep("script"));
  $("btn-live-goto-render")?.addEventListener("click", () => navToStep("render"));
  $("btn-toggle-music-drawer")?.addEventListener("click", () => {
    state.musicDrawerOpen = !state.musicDrawerOpen;
    renderTrack4Music();
  });

  document.querySelectorAll("#script-layout-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      state.scriptLayout = b.dataset.layout || "split";
      renderStep1Script();
    });
  });

  $("btn-step-next").addEventListener("click", (e) => {
    const next = e.currentTarget.dataset.nextStep;
    if (!next) return;
    state.lastEpisodeStep = next;
    state.step = next;
    renderAll();
  });

  const togglePlanner = () => {
    state.plannerOpen = !state.plannerOpen;
    $("script-planner-rail").hidden = !state.plannerOpen;
    $("btn-toggle-planner").setAttribute("aria-pressed", String(state.plannerOpen));
  };
  $("btn-toggle-planner").addEventListener("click", togglePlanner);
  $("btn-close-planner").addEventListener("click", togglePlanner);

  let selectionRevision = 0;
  $("project-select").addEventListener("change", guard(async (e) => {
    mixer.stop(true);
    const revision = ++selectionRevision;
    const id = e.target.value;
    await flushDirty();
    if (revision !== selectionRevision) return;
    const data = await api.request("GET", `/project?id=${encodeURIComponent(id)}`);
    if (revision !== selectionRevision) return;
    state.sceneIdx = 0;
    setProjectPayload(data);
  }));

  $("btn-new-project").addEventListener("click", guard(async () => {
    const title = prompt("New podcast episode title:", "New Episode");
    if (!title) return;
    mixer.stop(true);
    ++selectionRevision;
    await flushDirty();
    const data = await api.post("/projects", { title, example: false });
    state.sceneIdx = 0;
    setProjectPayload(data);
    toast(`Created "${data.project.title}".`);
  }));

  const loadExample = (lang = "en") => guard(async () => {
    mixer.stop(true);
    const menu = $("example-menu");
    if (menu) menu.open = false;
    ++selectionRevision;
    await flushDirty();
    const data = await api.post("/projects", { example: true, example_language: lang });
    state.sceneIdx = 0;
    setProjectPayload(data);
    const msg = lang === "zh"
      ? `已加载中文播客示例（${data.project.title}）。`
      : lang === "ja"
        ? `日本語ポッドキャストのサンプルを読み込みました（${data.project.title}）。`
        : "Loaded 122B MoE English example episode.";
    toast(msg);
  });
  $("btn-load-example").addEventListener("click", loadExample("en"));
  $("btn-empty-example").addEventListener("click", loadExample("en"));
  $("btn-load-example-zh")?.addEventListener("click", loadExample("zh"));
  $("btn-empty-example-zh")?.addEventListener("click", loadExample("zh"));
  $("btn-load-example-ja")?.addEventListener("click", loadExample("ja"));
  $("btn-empty-example-ja")?.addEventListener("click", loadExample("ja"));

  $("btn-reload-volume")?.addEventListener("click", guard(async () => {
    const btn = $("btn-reload-volume");
    btn.disabled = true;
    try {
      await api.post("/reload-volume", {});
      const [boot, fresh] = await Promise.all([
        api.request("GET", "/boot"),
        state.project ? api.request("GET", projectUrl("/project")) : Promise.resolve(null),
      ]);
      state.boot = boot;
      state.projects = boot.projects || [];
      liveSim.scenarios = boot.live_scenarios || [];
      if (fresh) {
        mixer.invalidateCache();
        setProjectPayload(fresh);
      } else {
        renderAll();
      }
      toast("Reloaded shared volume from Studio.");
    } finally {
      btn.disabled = false;
    }
  }));

  $("btn-duplicate-project").addEventListener("click", guard(async () => {
    if (!state.project) return;
    ++selectionRevision;
    await flushDirty();
    const data = await api.post(projectUrl("/project/duplicate"), {});
    $("project-menu").open = false;
    setProjectPayload(data);
    toast("Episode duplicated.");
  }));

  $("btn-delete-project").addEventListener("click", guard(async () => {
    if (!state.project || !confirm(`Delete "${state.project.title}"?`)) return;
    mixer.stop(true);
    const res = await api.request("DELETE", projectUrl("/project"));
    $("project-menu").open = false;
    state.projects = res.projects;
    if (state.projects.length) {
      const next = await api.request("GET", `/project?id=${encodeURIComponent(state.projects[0].project_id)}`);
      setProjectPayload(next);
    } else {
      const created = await api.post("/projects", { title: "Untitled Podcast" });
      setProjectPayload(created);
    }
    toast("Episode deleted.");
  }));

  const requestInterrupt = guard(async () => {
    if (!state.activeRun) return;
    await api.post(`/runs/${encodeURIComponent(state.activeRun.id)}/interrupt`, {});
    toast("Interrupt requested.");
  });
  $("btn-interrupt").addEventListener("click", requestInterrupt);
  $("btn-banner-interrupt")?.addEventListener("click", requestInterrupt);

  $("btn-goto-speakers")?.addEventListener("click", () => {
    state.lastEpisodeStep = "speakers";
    state.step = "speakers";
    renderAll();
  });
  const gotoRenderStep = () => {
    state.lastEpisodeStep = "render";
    state.step = "render";
    renderAll();
  };
  $("btn-goto-render")?.addEventListener("click", gotoRenderStep);
  $("btn-mix-goto-render")?.addEventListener("click", gotoRenderStep);

  $("btn-evict-haru").addEventListener("click", guard(async () => {
    const res = await api.post(`/vram/evict${state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : ""}`, {});
    state.vram = res.vram;
    renderTopbarAndStepper();
    toast(res.status);
  }));

  $("btn-render-evict").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(projectUrl("/vram/evict"), {});
    state.vram = res.vram;
    state.step = "align";
    renderAll();
    toast(res.status);
  }));

  $("btn-refresh-vram").addEventListener("click", guard(async () => {
    const res = await api.request("GET", `/vram${state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : ""}`);
    state.vram = res.vram;
    renderTopbarAndStepper();
  }));

  $("serving-backend")?.addEventListener("change", (e) => {
    const nextBackend = String(e.target.value || "haru_vllm");
    syncServingPopoverForBackend(nextBackend, { switchDefaults: true });
  });

  $("serving-url")?.addEventListener("input", (e) => {
    const remote = Boolean((e.target.value || "").trim());
    const backend = $("serving-backend")?.value || state.project?.serving?.backend || "haru_vllm";
    const curVal = Number($("serving-context-window")?.value || state.project?.serving?.max_model_len || defaultContextForBackend(backend));
    syncContextWindowSelect($("serving-context-window"), curVal, { remoteOverride: remote, backendOverride: backend });
    updateContextWindowHint(curVal, { remoteOverride: remote, backendOverride: backend });
  });

  $("btn-save-serving").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const nextBackend = $("serving-backend").value || "haru_vllm";
    const chosenCtx = Number($("serving-context-window")?.value || state.project.serving?.max_model_len || defaultContextForBackend(nextBackend));
    const nextModel = $("serving-model").value.trim() || defaultModelForBackend(nextBackend);
    state.project.serving = {
      ...state.project.serving,
      backend: nextBackend,
      endpoint_url: $("serving-url").value.trim(),
      port: Number($("serving-port").value || defaultPortForBackend(nextBackend)),
      sleep_mode: $("serving-sleep").value,
      model_path: nextModel,
      max_model_len: chosenCtx,
      beat_mode: isTimedBeatBackend(nextBackend) ? "timed" : "embed",
    };
    await persistProject();
    $("serving-menu").open = false;
    toast(`Saved ${engineDisplayName(nextBackend)} serving config (${state.project.serving.backend} · ${formatCtxK(state.project.serving.max_model_len)} ctx).`);
  }));

  // Step 1 controls
  $("episode-title").addEventListener("input", (e) => { if (state.project) { state.project.title = e.target.value; markDirty(); } });
  $("project-language").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.language = e.target.value || "auto";
    await persistProject();
    toast(`Project language set to ${e.target.selectedOptions[0]?.textContent || state.project.language}.`);
  }));
  const onSceneLanguageChange = guard(async (e) => {
    const sc = activeScene();
    if (!sc || !state.project) return;
    sc.language = e.target.value || "";
    await persistProject({ scenes: state.project.scenes });
    toast(`${sc.scene_id} language set to ${e.target.selectedOptions[0]?.textContent || "Inherit"}.`);
  });
  $("edit-scene-language").addEventListener("change", onSceneLanguageChange);
  $("retry-scene-language").addEventListener("change", onSceneLanguageChange);

  $("topic-or-draft").addEventListener("input", (e) => { if (state.project) { state.project.topic_or_draft = e.target.value; markDirty(); } });
  $("edit-scene-title").addEventListener("input", (e) => { const sc = activeScene(); if (sc) { sc.title = e.target.value; markDirty(); } });
  $("edit-embed-prev-summary")?.addEventListener("change", (e) => {
    const sc = activeScene();
    if (!sc) return;
    sc.embed_prev_summary = Boolean(e.target.checked);
    markDirty();
    if (state.showCardPreview) refreshCardPreview();
  });
  $("edit-background")?.addEventListener("input", (e) => { const sc = activeScene(); if (sc) { sc.haru_cues = sc.haru_cues || {}; sc.haru_cues.background = e.target.value; markDirty(); } });
  $("edit-situation-a").addEventListener("input", (e) => { const sc = activeScene(); if (sc) { sc.haru_cues = sc.haru_cues || {}; sc.haru_cues.situation_a = e.target.value; markDirty(); } });
  $("edit-situation-b").addEventListener("input", (e) => { const sc = activeScene(); if (sc) { sc.haru_cues = sc.haru_cues || {}; sc.haru_cues.situation_b = e.target.value; markDirty(); } });

  $("btn-preview-haru-cards")?.addEventListener("click", guard(async () => {
    state.showCardPreview = !state.showCardPreview;
    renderStep1Script();
    if (state.showCardPreview) await refreshCardPreview();
  }));
  $("btn-refresh-card-preview")?.addEventListener("click", guard(async () => {
    await refreshCardPreview();
  }));

  document.querySelectorAll("#input-mode-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      if (!state.project) return;
      state.project.input_mode = b.dataset.mode;
      markDirty();
      renderStep1Script();
    });
  });

  document.querySelectorAll("#first-speaker-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      const sc = activeScene();
      if (!sc) return;
      sc.first_speaker = b.dataset.first;
      markDirty();
      renderStep1Script();
    });
  });

  const addBlankScene = () => {
    if (!state.project) return;
    const idx = state.project.scenes.length;
    const sid = newMediaId("sc");
    state.project.scenes.push({
      scene_id: sid,
      order: idx,
      title: `Scene ${idx + 1}`,
      target_duration_s: 60,
      duration_samples: 0,
      first_speaker: "host_a",
      guidance_scale: 1.7,
      director_tweak: "",
      embed_prev_summary: false,
      display_script: [
        { speaker: "host_a", cue: "", text: "" },
        { speaker: "host_b", cue: "", text: "" },
      ],
      haru_cues: { background: "", situation_a: "", situation_b: "" },
      render_transcript: { host_a: "", host_b: "" },
      stems: { host_a_wav: `scenes/${sid}/host_a.wav`, host_b_wav: `scenes/${sid}/host_b.wav`, sfx_wav: `scenes/${sid}/sfx.wav` },
      words: [],
      sfx_cues: [],
    });
    state.sceneIdx = idx;
    markDirty();
    renderAll();
  };
  $("btn-add-scene").addEventListener("click", addBlankScene);
  $("btn-empty-add").addEventListener("click", addBlankScene);

  $("btn-delete-scene").addEventListener("click", () => {
    if (!state.project || !state.project.scenes.length) return;
    const sc = state.project.scenes[state.sceneIdx];
    const row = (state.timeline?.scenes || [])[state.sceneIdx];
    if (row?.rendered_stems && typeof confirm === "function") {
      if (!confirm(`Remove chapter "${sc.title || sc.scene_id}" and its rendered stems?`)) return;
    }
    state.project.scenes.splice(state.sceneIdx, 1);
    state.project.scenes.forEach((s, i) => { s.order = i; });
    state.sceneIdx = Math.max(0, state.sceneIdx - 1);
    markDirty();
    renderAll();
  });

  const moveActiveScene = (delta) => {
    if (!state.project) return;
    const scenes = state.project.scenes || [];
    const nextIdx = state.sceneIdx + delta;
    if (nextIdx < 0 || nextIdx >= scenes.length) return;
    const [moved] = scenes.splice(state.sceneIdx, 1);
    scenes.splice(nextIdx, 0, moved);
    scenes.forEach((s, i) => { s.order = i; });
    state.sceneIdx = nextIdx;
    markDirty();
    renderAll();
  };
  $("btn-move-scene-up")?.addEventListener("click", () => moveActiveScene(-1));
  $("btn-move-scene-down")?.addEventListener("click", () => moveActiveScene(1));

  $("btn-duplicate-scene")?.addEventListener("click", () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    const sid = newMediaId("sc");
    const copy = structuredClone(sc);
    copy.scene_id = sid;
    copy.title = `${sc.title || "Chapter"} (Copy)`;
    copy.duration_samples = 0;
    copy.needs_retake = false;
    copy.take_history = [];
    copy.take_pinned = false;
    copy.words = [];
    copy.aligned_stems_sig = "";
    copy.render_transcript = { host_a: "", host_b: "" };
    copy.stems = { host_a_wav: `scenes/${sid}/host_a.wav`, host_b_wav: `scenes/${sid}/host_b.wav`, sfx_wav: `scenes/${sid}/sfx.wav` };
    copy.sfx_cues = (copy.sfx_cues || []).map((c) => {
      const cid = newMediaId("sfx");
      return { ...c, cue_id: cid, file: c.motif_id ? c.file : `scenes/${sid}/${cid}.wav` };
    });
    delete copy.decision;
    delete copy.script_decision;
    delete copy.last_refine;
    state.project.scenes.splice(state.sceneIdx + 1, 0, copy);
    state.project.scenes.forEach((s, i) => { s.order = i; });
    state.sceneIdx += 1;
    markDirty();
    renderAll();
    toast(`Duplicated chapter as "${copy.title}".`);
  });

  $("btn-add-turn").addEventListener("click", () => {
    const sc = activeScene();
    if (!sc) return;
    sc.display_script.push({ speaker: sc.display_script.length % 2 === 0 ? "host_a" : "host_b", cue: "", text: "" });
    markDirty();
    renderStep1Script();
  });

  $("btn-toggle-json").addEventListener("click", () => {
    state.showJson = !state.showJson;
    $("btn-toggle-json").setAttribute("aria-pressed", String(state.showJson));
    renderStep1Script();
  });

  $("btn-save-script").addEventListener("click", guard(async () => {
    await withBusyOp("save_script", "btn-save-script", "Saving…", async () => {
      await persistProject();
      toast("Episode script saved.");
    });
  }));

  bindTabs([
    ["tab-writer-built", "panel-writer-built"],
    ["tab-writer-paste", "panel-writer-paste"],
  ]);

  $("btn-copy-script-prompt").addEventListener("click", guard(async () => {
    if (!state.project) return;
    await withBusyOp("script_prompt", "btn-copy-script-prompt", "Building Prompt…", async () => {
      const res = await api.post(projectUrl("/project/script/prompt"), {
        topic_or_draft: $("topic-or-draft").value,
        input_mode: state.project.input_mode,
        language: $("project-language")?.value || state.project.language || "auto",
        scene_count: Number($("plan-scene-count").value || 4),
        target_seconds: $("plan-target-sec").value,
      });
      await copyText(res.prompt);
      toast("Full planner prompt copied. Paste it into any chat model, then paste the JSON reply below.");
    });
  }));

  $("btn-parse-script-reply").addEventListener("click", guard(async () => {
    if (!state.project) return;
    await withBusyOp("script_parse", "btn-parse-script-reply", "Parsing Chapters…", async () => {
      await flushDirty();
      const projectId = state.project.project_id;
      const res = await api.post(projectUrl("/project/script/parse"), {
        reply: $("script-paste-reply").value,
        topic_or_draft: $("topic-or-draft").value,
        input_mode: state.project.input_mode,
      });
      if (state.project?.project_id !== projectId) return;
      $("script-paste-reply").value = "";
      state.sceneIdx = 0;
      if ((res.project?.scenes || []).length > 0) state.plannerOpen = false;
      setProjectPayload(res, { preserveEdits: true });
      const warn = (res.warnings || []).join(" ");
      toast(warn ? `${res.status || "Parsed pasted scenes."} Note: ${warn}` : (res.status || "Parsed pasted scenes."));
    });
  }));

  $("btn-generate-script").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const count = Number($("plan-scene-count").value || 4);
    const statusText = $("script-gen-status-text");
    if (statusText) statusText.textContent = `Planning ${count} chapters, beats & host voice briefs…`;
    await withBusyOp(
      "script_gen",
      "btn-generate-script",
      `Generating ${count} Chapters…`,
      async () => {
        await flushDirty();
        const projectId = state.project.project_id;
        const res = await api.post(projectUrl("/project/script/generate"), {
          topic_or_draft: $("topic-or-draft").value,
          input_mode: state.project.input_mode,
          language: $("project-language")?.value || state.project.language || "auto",
          scene_count: count,
          target_seconds: $("plan-target-sec").value,
          writer: currentWriterPayload(),
        });
        if (state.project?.project_id !== projectId) return;
        state.sceneIdx = 0;
        if ((res.project?.scenes || []).length > 0) state.plannerOpen = false;
        setProjectPayload(res, { preserveEdits: true });
        const warn = (res.warnings || []).join(" ");
        toast(warn ? `${res.status || "Generated scene plan."} Note: ${warn}` : (res.status || "Generated scene plan."));
      },
      { bannerStage: "AI Script Planner", bannerText: `Generating ${count} conversational chapters, ordered beats & host voice briefs…` },
    );
  }));

  // Step 2 Speaker controls
  document.querySelectorAll("#speaker-path-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      state.speakerPath = b.dataset.path;
      renderStep2Speakers();
    });
  });

  // Live-sync Step 2 Persona Card & Chemistry fields to state so switching Host A <-> Host B never loses edits.
  $("card-relationship")?.addEventListener("input", (e) => {
    if (!state.project) return;
    state.project.relationship = e.target.value;
    markDirty();
  });
  $("card-name")?.addEventListener("input", (e) => {
    if (!state.project) return;
    state.project.speakers[state.hostSlot].name = e.target.value;
    markDirty();
  });
  $("card-pan")?.addEventListener("input", (e) => {
    if (!state.project) return;
    const v = Number(e.target.value || 0);
    state.project.speakers[state.hostSlot].pan = v;
    mixer.pan[state.hostSlot === "host_a" ? "a" : "b"] = v;
    markDirty();
  });
  $("card-gender")?.addEventListener("input", (e) => {
    if (!state.project) return;
    state.project.speakers[state.hostSlot].gender = e.target.value;
    markDirty();
  });
  $("card-style")?.addEventListener("input", (e) => {
    if (!state.project) return;
    state.project.speakers[state.hostSlot].speaking_style = e.target.value;
    markDirty();
  });
  $("card-backchannel-level")?.addEventListener("change", (e) => {
    if (!state.project) return;
    state.project.speakers[state.hostSlot].backchannel_level = e.target.value || "";
    markDirty();
  });
  $("card-backchannels")?.addEventListener("input", (e) => {
    if (!state.project) return;
    state.project.speakers[state.hostSlot].backchannels = e.target.value.split(",").map((s) => s.trim()).filter(Boolean);
    markDirty();
  });

  $("btn-save-relationship")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    state.project.relationship = ($("card-relationship")?.value || "").trim();
    await persistProject({ relationship: state.project.relationship });
    toast("Saved shared host chemistry.");
  }));

  $("btn-save-host-card").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const cfg = state.project.speakers[state.hostSlot];
    cfg.name = $("card-name").value.trim() || cfg.name;
    cfg.pan = Number($("card-pan").value || 0);
    mixer.pan[state.hostSlot === "host_a" ? "a" : "b"] = cfg.pan;
    cfg.gender = $("card-gender").value.trim();
    cfg.speaking_style = $("card-style").value.trim();
    if ($("card-relationship")) state.project.relationship = $("card-relationship").value.trim();
    if ($("card-backchannel-level")) cfg.backchannel_level = $("card-backchannel-level").value || "";
    cfg.backchannels = $("card-backchannels").value.split(",").map((s) => s.trim()).filter(Boolean);
    const avCfg = ensureHostAvatarCfg(cfg, state.hostSlot);
    if ($("card-avatar-enabled")) avCfg.enabled = Boolean($("card-avatar-enabled").checked);
    if ($("card-avatar-flip")) avCfg.flip_x = Boolean($("card-avatar-flip").checked);
    await persistProject();
    syncAvatarStages();
    toast(`Saved Haru render_card for ${cfg.name}.`);
  }));

  const saveAvatarSelectionQuick = guard(async () => {
    if (!state.project) return;
    const cfg = state.project.speakers[state.hostSlot];
    const avCfg = ensureHostAvatarCfg(cfg, state.hostSlot);
    if ($("card-avatar-enabled")) avCfg.enabled = Boolean($("card-avatar-enabled").checked);
    if ($("card-avatar-flip")) avCfg.flip_x = Boolean($("card-avatar-flip").checked);
    renderStep2Speakers();
    syncAvatarStages();
    await persistProject({ speakers: { [state.hostSlot]: { avatar: avCfg } } });
  });
  $("card-avatar-enabled")?.addEventListener("change", saveAvatarSelectionQuick);
  $("card-avatar-flip")?.addEventListener("change", saveAvatarSelectionQuick);

  $("card-avatar-upload")?.addEventListener("change", guard(async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !state.project) return;
    const form = new FormData();
    form.append("file", file);
    form.append("project_id", state.project.project_id);
    form.append("role", state.hostSlot);
    const res = await api.post("/avatars/upload", form, { form: true });
    podcastAvatarPicker?.setCatalog(res.avatars);
    setProjectPayload(res);
    syncAvatarStages();
    toast(res.status || "Imported custom .bcpuppet virtual host.");
  }));

  $("btn-open-host-creator")?.addEventListener("click", podcastAvatarPicker?.openCreator);
  $("btn-open-avatar-picker")?.addEventListener("click", () => {
    if (!state.project) return;
    const role = state.hostSlot;
    const activeCfg = state.project.speakers[role];
    const avCfg = ensureHostAvatarCfg(activeCfg, role);
    const presets = state.boot?.speakers || [];
    const boundPreset = presets.find((p) => p.key === activeCfg.preset_id);
    const previewAudioUrl = activeCfg.preset_id
      ? `/podcast/api/speakers/audio?key=${encodeURIComponent(activeCfg.preset_id)}${boundPreset?.audio_version ? `&v=${encodeURIComponent(boundPreset.audio_version)}` : ""}`
      : "";
    podcastAvatarPicker?.open({
      speakerName: activeCfg.name || (role === "host_a" ? "Host A" : "Host B"),
      avatarId: avCfg.avatar_id || "",
      enabled: avCfg.enabled !== false,
      flipX: Boolean(avCfg.flip_x),
      projectId: state.project.project_id,
      role,
      previewAudioUrl,
      previewHint: boundPreset
        ? `Ready to audition with bound voice "${boundPreset.name}".`
        : "No voice bound yet — clicking Try runs a 5 s lip-sync demo.",
      onSelect: guard(async (nextCfg) => {
        if (!state.project) return;
        const cfg = state.project.speakers[role];
        const cur = ensureHostAvatarCfg(cfg, role);
        cur.avatar_id = nextCfg.avatar_id || "";
        cur.enabled = nextCfg.enabled !== false;
        cur.flip_x = Boolean(nextCfg.flip_x);
        const speakerPatch = { avatar: cur };
        const hostDefaultVoice = String(nextCfg.default_voice_key || "").trim();
        if (cur.avatar_id && !String(cfg.preset_id || "").trim() && hostDefaultVoice) {
          cfg.preset_id = hostDefaultVoice;
          speakerPatch.preset_id = hostDefaultVoice;
        }
        renderStep2Speakers();
        syncAvatarStages();
        await persistProject({ speakers: { [role]: speakerPatch } });
      }),
    });
  });
  const bindStageToggle = (btnId, gridId) => {
    $(btnId)?.addEventListener("click", (e) => {
      const grid = $(gridId);
      if (!grid) return;
      const nextHidden = !grid.hidden;
      grid.hidden = nextHidden;
      e.currentTarget.setAttribute("aria-pressed", String(!nextHidden));
      e.currentTarget.textContent = nextHidden ? "Show Hosts" : "Hide Hosts";
    });
  };
  bindStageToggle("btn-toggle-live-avatars", "live-avatar-grid");

  // Step 5 unified Avatar + Subtitles layout switcher: Cards (Option A) | Desk (Option B) | Hidden
  (() => {
    const stageEl = $("mix-avatar-stage");
    const segBtns = document.querySelectorAll("#mix-avatar-layout-seg button");
    const legacyBtn = $("btn-toggle-mix-avatars");
    const STORAGE_KEY = "h3_podcast_mix_host_layout";
    const VALID = new Set(["cards", "desk", "hidden"]);

    const applyMixHostLayout = (mode, persist = true) => {
      const next = VALID.has(mode) ? mode : "cards";
      if (stageEl) stageEl.dataset.hostLayout = next;
      segBtns.forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.hostLayout === next));
      });
      if (legacyBtn) {
        const shown = next !== "hidden";
        legacyBtn.setAttribute("aria-pressed", String(shown));
        legacyBtn.textContent = shown ? "Hide Hosts" : "Show Hosts";
      }
      if (persist) {
        try { window.localStorage?.setItem(STORAGE_KEY, next); } catch { /* ignore */ }
      }
    };

    let saved = "cards";
    try {
      const raw = window.localStorage?.getItem(STORAGE_KEY);
      if (VALID.has(raw)) saved = raw;
    } catch { /* ignore */ }
    applyMixHostLayout(saved, false);

    segBtns.forEach((btn) => {
      btn.addEventListener("click", () => applyMixHostLayout(btn.dataset.hostLayout || "cards", true));
    });
    legacyBtn?.addEventListener("click", () => {
      const cur = stageEl?.dataset.hostLayout || "cards";
      applyMixHostLayout(cur === "hidden" ? "cards" : "hidden", true);
    });
  })();

  // Step 5 collapsible word-level transcript (hidden by default; scroll-free dialogue turns when shown)
  (() => {
    const toggleBtn = $("btn-toggle-mix-transcript");
    const bodyEl = $("mix-transcript-body");
    const STORAGE_KEY = "h3_podcast_mix_transcript_open";
    const applyOpen = (open, persist = true) => {
      const isOpen = Boolean(open);
      if (bodyEl) bodyEl.hidden = !isOpen;
      if (toggleBtn) {
        toggleBtn.setAttribute("aria-expanded", String(isOpen));
        toggleBtn.textContent = isOpen ? "Hide Transcript" : "Show Transcript";
      }
      if (persist) {
        try { window.localStorage?.setItem(STORAGE_KEY, isOpen ? "1" : "0"); } catch { /* ignore */ }
      }
    };
    let savedOpen = false;
    try {
      savedOpen = window.localStorage?.getItem(STORAGE_KEY) === "1";
    } catch { /* ignore */ }
    applyOpen(savedOpen, false);
    toggleBtn?.addEventListener("click", () => {
      applyOpen(Boolean(bodyEl?.hidden), true);
    });
  })();

  $("btn-upload-speaker").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const file = $("upload-spk-file").files?.[0];
    if (!file) { toast("Choose an audio file first.", true); return; }
    await withBusyOp("speaker_upload", "btn-upload-speaker", "Trimming & Uploading…", async () => {
      const name = $("upload-spk-name").value.trim() || state.project.speakers[state.hostSlot].name;
      const form = new FormData();
      form.append("id", state.project.project_id);
      form.append("role", state.hostSlot);
      form.append("name", name);
      form.append("group", $("upload-spk-group").value.trim() || "Podcast");
      form.append("description", $("upload-spk-desc").value.trim());
      form.append("transcript", $("upload-spk-transcript").value.trim());
      form.append("file", file);
      const res = await api.post("/project/speakers/upload", form, { form: true });
      if (res.prepared) {
        $("upload-prep-summary").textContent = `${res.prepared.trimmed_seconds}s @ 24 kHz mono (trimmed ${res.prepared.lead_trimmed_s}s / ${res.prepared.trail_trimmed_s}s)`;
      }
      setProjectPayload(res);
      toast(res.status);
    });
  }));

  $("design-spk-name").addEventListener("input", (e) => { if (state.project) state.project.speakers[state.hostSlot].name = e.target.value; });
  $("design-spk-desc").addEventListener("input", (e) => { if (state.project) state.project.speakers[state.hostSlot].voice_description = e.target.value; });
  $("design-spk-text").addEventListener("input", (e) => { if (state.project) state.project.speakers[state.hostSlot].preview_text = e.target.value; });
  $("design-spk-lang").addEventListener("change", (e) => { if (state.project) state.project.speakers[state.hostSlot].voice_language = e.target.value; });

  $("btn-save-design-brief")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    const slot = state.project.speakers[state.hostSlot];
    slot.name = $("design-spk-name").value.trim() || slot.name;
    slot.voice_description = $("design-spk-desc").value.trim();
    slot.preview_text = $("design-spk-text").value.trim();
    slot.voice_language = $("design-spk-lang").value || "Auto";
    await persistProject({ speakers: state.project.speakers });
    toast(`Saved Voice Design brief for ${slot.name}.`);
  }));

  $("btn-design-speaker").addEventListener("click", guard(async () => {
    if (!state.project) return;
    if (!await startProjectRun("/project/speakers/design", {
      role: state.hostSlot,
      name: $("design-spk-name").value.trim() || state.project.speakers[state.hostSlot].name,
      engine: $("design-spk-engine").value,
      language: $("design-spk-lang").value || "Auto",
      description: $("design-spk-desc").value.trim(),
      preview_text: $("design-spk-text").value.trim(),
    })) return;
    toast("Synthesizing voice preset (worker will auto-unload after caching WAV)…");
  }));

  $("btn-design-both").addEventListener("click", guard(async () => {
    if (!state.project) return;
    await persistProject({ speakers: state.project.speakers });
    if (!await startProjectRun("/project/speakers/design", {
      role: "both",
      only_missing: true,
      engine: $("design-spk-engine").value,
    })) return;
    toast("Synthesizing missing host voices (worker will auto-unload once all WAVs are cached)…");
  }));

  // Step 3 Render controls
  $("render-backend-select")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    const nextBackend = String(e.target.value || "haru_vllm");
    applyServingBackendSwitch(nextBackend);
    await persistProject({ serving: state.project.serving });
    toast(`Switched podcast engine to ${engineDisplayName(nextBackend)} (${state.project.serving.model_path}).`);
  }));

  $("render-model-select").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    const chosenModel = String(e.target.value || "").trim();
    const curBackend = state.project.serving?.backend || "haru_vllm";
    const nextBackend = inferBackendForModel(chosenModel, curBackend);
    if (nextBackend !== curBackend) {
      applyServingBackendSwitch(nextBackend, { nextModel: chosenModel });
    } else {
      state.project.serving.model_path = chosenModel;
      $("serving-model").value = chosenModel;
      if (isAmphionBackend(nextBackend)) {
        const cap = amphionModelMaxSlots(chosenModel);
        if (Number(state.project.serving.max_model_len || 16384) > cap) {
          state.project.serving.max_model_len = cap;
        }
      }
    }
    await persistProject({ serving: state.project.serving });
    toast(`Switched ${engineDisplayName()} model to ${chosenModel}.`);
  }));

  $("render-context-select")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    const tokens = Number(e.target.value || 32768);
    state.project.serving.max_model_len = tokens;
    syncContextWindowSelect($("serving-context-window"), tokens);
    updateContextWindowHint(tokens);
    await persistProject({ serving: state.project.serving });
    toast(`${engineDisplayName()} context window set to ${formatCtxK(tokens)} (${tokens.toLocaleString()} tokens).`);
  }));

  $("render-parallel-select").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.serving.parallel_scenes = Math.max(1, Math.min(4, Number(e.target.value || 2)));
    renderStep3Render();
    await persistProject({ serving: state.project.serving });
    const sessLbl = isAmphionBackend()
      ? "AmphionLive"
      : (isFishRealtimeBackend() ? "Fish Realtime1-Mini" : "h3-serve");
    toast(`Batch concurrency set to ${state.project.serving.parallel_scenes}× chapter(s) (${state.project.serving.parallel_scenes * 2} ${sessLbl} sessions).`);
  }));

  const onDurationInput = (e) => {
    const sc = activeScene();
    const val = Math.max(20, Math.min(300, Math.round(Number(e.target.value || 60))));
    if (sc) { sc.target_duration_s = val; markDirty(); }
  };
  $("edit-scene-duration").addEventListener("input", onDurationInput);
  $("retry-duration-s").addEventListener("input", onDurationInput);

  $("retry-cfg").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    $("retry-cfg-val").textContent = val.toFixed(2);
    const sc = activeScene();
    if (sc) { sc.guidance_scale = val; markDirty(); }
  });
  $("retry-tweak").addEventListener("input", (e) => {
    const sc = activeScene();
    if (sc) { sc.director_tweak = e.target.value; markDirty(); }
  });
  $("retry-needs-retake")?.addEventListener("change", (e) => {
    const sc = activeScene();
    if (sc) { sc.needs_retake = Boolean(e.target.checked); markDirty(); }
  });
  $("retry-takes")?.addEventListener("change", (e) => {
    const raw = String(e.target.value || "1");
    if (raw === "1_no_retry") {
      state.retryTakes = 1;
      state.retryNoRetry = true;
    } else {
      state.retryNoRetry = false;
      state.retryTakes = Math.max(1, Math.min(4, Math.round(Number(raw || 1))));
    }
    syncRetryTakesControls();
  });

  $("btn-save-retake")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    sc.target_duration_s = Math.max(20, Math.min(300, Math.round(Number($("retry-duration-s").value || sc.target_duration_s || 60))));
    sc.guidance_scale = Number($("retry-cfg").value || sc.guidance_scale || 1.7);
    sc.director_tweak = $("retry-tweak").value.trim();
    sc.language = $("retry-scene-language")?.value ?? (sc.language || "");
    sc.needs_retake = Boolean($("retry-needs-retake")?.checked);
    await persistProject({ scenes: state.project.scenes });
    toast(`Saved retake direction for ${sc.scene_id}${sc.needs_retake ? " (flagged for Studio)" : ""}.`);
  }));

  $("btn-check-script")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    await flushDirty();
    await withBusyOp(
      "script_check",
      "btn-check-script",
      "Checking…",
      async () => {
        const res = await api.post(projectUrl("/project/script/check"), { writer: currentWriterPayload() });
        setProjectPayload(res);
        toast(res.status || "Script readiness checked with Gemini Decision.");
        if ((res.warnings || []).length) toast(res.warnings[0], true);
      },
      { bannerStage: "Gemini Decision", bannerText: "Checking script readiness with Gemini Decision…" },
    );
  }));

  $("btn-review-all-chapters")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    await withBusyOp(
      "render_review",
      "btn-review-all-chapters",
      "Scoring…",
      async () => {
        const res = await api.post(projectUrl("/project/render/review"), { writer: currentWriterPayload() });
        setProjectPayload(res);
        toast(res.status || "Chapters scored with Gemini Decision.");
      },
      { bannerStage: "Gemini Decision", bannerText: "Scoring rendered chapters with Gemini Decision…" },
    );
  }));

  $("btn-review-one-chapter")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    await withBusyOp(
      "render_review",
      "btn-review-one-chapter",
      "Scoring…",
      async () => {
        const res = await api.post(projectUrl("/project/render/review"), {
          scene_id: sc.scene_id,
          writer: currentWriterPayload(),
        });
        setProjectPayload(res);
        toast(res.status || `Scored ${sc.scene_id} with Gemini Decision.`);
      },
      { bannerStage: "Gemini Decision", bannerText: `Scoring ${sc.scene_id} with Gemini Decision…` },
    );
  }));

  $("btn-apply-decision-hint")?.addEventListener("click", () => {
    const sc = activeScene();
    const hint = sc?.decision?.retake_hint;
    if (!sc || !hint) return;
    $("retry-tweak").value = hint;
    sc.director_tweak = hint;
    markDirty();
    toast("Applied Gemini Decision retake tweak to director notes.");
  });

  const renderChapters = (onlyPending) => guard(async () => {
    if (!state.project) return;
    const parallel = Number($("render-parallel-select")?.value || state.project.serving?.parallel_scenes || 1);
    if (!await startProjectRun("/project/render", {
      parallel_scenes: parallel,
      only_pending: onlyPending,
      auto_qc: $("render-auto-qc")?.checked ?? true,
    })) return;
    toast(onlyPending ? "Rendering pending and flagged chapters." : `Rendering all chapters with ${engineDisplayName()} (${parallel} at a time).`);
  });
  $("btn-render-pending")?.addEventListener("click", renderChapters(true));
  $("btn-render-all").addEventListener("click", renderChapters(false));

  $("btn-render-one").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    stopTakePreview();
    const autoQc = $("render-auto-qc") ? Boolean($("render-auto-qc").checked) : true;
    const rawTakes = String($("retry-takes")?.value || (state.retryNoRetry ? "1_no_retry" : String(state.retryTakes || 1)));
    const noRetry = rawTakes === "1_no_retry";
    const takes = noRetry ? 1 : Math.max(1, Math.min(4, Math.round(Number(rawTakes || 1))));
    state.retryTakes = takes;
    state.retryNoRetry = noRetry;
    if (!await startProjectRun("/project/render", {
      scene_id: sc.scene_id,
      language: $("retry-scene-language")?.value ?? (sc.language || ""),
      target_duration_s: Math.max(20, Math.min(300, Math.round(Number($("retry-duration-s").value || sc.target_duration_s || 60)))),
      guidance_scale: Number($("retry-cfg").value),
      director_tweak: $("retry-tweak").value.trim(),
      auto_qc: autoQc,
      max_auto_retries: noRetry ? 0 : 1,
      takes,
    })) return;
    const durS = $("retry-duration-s").value || 60;
    const isVllm = (state.project.serving?.backend || "haru_vllm") === "haru_vllm";
    if (takes > 1) {
      toast(`Regenerating ${takes} takes ${isVllm ? "in parallel " : ""}for ${sc.scene_id} (${durS}s window; best active, alternates saved for A/B compare).`);
    } else {
      toast(`Regenerating ${sc.scene_id} (${durS}s window; downstream offsets will ripple automatically).`);
    }
  }));

  function applyDualMonitorVolumes() {
    const a = $("audio-scene-a");
    const b = $("audio-scene-b");
    const mode = state.dualMonitor || "both";
    if (a) a.muted = mode === "b";
    if (b) b.muted = mode === "a";
    document.querySelectorAll("#render-monitor-seg button").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(btn.dataset.mon === mode));
    });
  }

  function updateDualTransportUI() {
    const a = $("audio-scene-a");
    const b = $("audio-scene-b");
    const playing = Boolean((a && !a.paused) || (b && !b.paused));
    const lbl = $("btn-play-dual-label");
    if (lbl) lbl.textContent = playing ? "Pause Stems" : "Play Both Stems";
    const dur = Math.max(Number(a?.duration || 0), Number(b?.duration || 0), Number((state.timeline?.scenes?.[state.sceneIdx]?.duration_ms || 0) / 1000));
    const cur = Math.max(Number(a?.currentTime || 0), Number(b?.currentTime || 0));
    const clockEl = $("render-dual-clock");
    if (clockEl) clockEl.textContent = `${fmtTime(cur * 1000)} / ${fmtTime(dur * 1000)}`;
    const scrubEl = $("render-dual-scrub");
    if (scrubEl && dur > 0) scrubEl.value = String(Math.round(Math.min(1, cur / dur) * 1000));
    if (playing && typeof requestAnimationFrame === "function") {
      state.dualRaf = requestAnimationFrame(updateDualTransportUI);
    } else if (state.dualRaf && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(state.dualRaf);
      state.dualRaf = 0;
    }
  }

  document.querySelectorAll("#render-monitor-seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dualMonitor = btn.dataset.mon || "both";
      applyDualMonitorVolumes();
    });
  });

  $("render-dual-scrub")?.addEventListener("input", (e) => {
    const a = $("audio-scene-a");
    const b = $("audio-scene-b");
    const dur = Math.max(Number(a?.duration || 0), Number(b?.duration || 0), Number((state.timeline?.scenes?.[state.sceneIdx]?.duration_ms || 0) / 1000));
    if (!dur) return;
    const t = (Number(e.target.value) / 1000) * dur;
    try { if (a?.src) a.currentTime = t; } catch { /* ignore */ }
    try { if (b?.src) b.currentTime = t; } catch { /* ignore */ }
    updateDualTransportUI();
  });

  $("btn-play-dual-scene").addEventListener("click", () => {
    stopTakePreview();
    const a = $("audio-scene-a");
    const b = $("audio-scene-b");
    if (!a.src || !b.src) { toast("Render this scene first.", true); return; }
    const isPlaying = !a.paused || !b.paused;
    if (isPlaying) {
      try { a.pause(); } catch { /* ignore */ }
      try { b.pause(); } catch { /* ignore */ }
      updateDualTransportUI();
      return;
    }
    applyDualMonitorVolumes();
    const dur = Math.max(Number(a.duration || 0), Number(b.duration || 0));
    const restart = (dur > 0 && a.currentTime >= dur - 0.1) || a.ended;
    const startAtSec = restart ? 0 : Number(a.currentTime || 0);
    a.currentTime = startAtSec;
    b.currentTime = startAtSec;
    a.play()?.catch?.(() => {});
    b.play()?.catch?.(() => {});
    updateDualTransportUI();
  });

  $("btn-pin-active-take")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    const nextPinned = !Boolean(sc.take_pinned);
    await withBusyOp("pin_take", "btn-pin-active-take", nextPinned ? "Pinning…" : "Unpinning…", async () => {
      await flushDirty();
      const res = await api.post(projectUrl("/project/scene/pin_take"), {
        scene_id: sc.scene_id,
        pinned: nextPinned,
      });
      setProjectPayload(res);
      toast(res.status || (nextPinned ? "Secured active take." : "Unpinned active take."));
    });
  }));

  // Step 4 Align & SFX controls
  const activateSfxTab = bindTabs([
    ["tab-sfx-cues", "panel-sfx-cues"],
    ["tab-sfx-llm", "panel-sfx-llm"],
  ]);

  $("sfx-profile-select")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.sfx_bus = { ...(state.project.sfx_bus || {}), profile: e.target.value || "auto" };
    await persistProject({ sfx_bus: state.project.sfx_bus });
    const r = state.sfxResolved;
    toast(`SFX style set to ${r ? `${r.profile_short_label} (${r.level_short_label})` : e.target.value}.`);
  }));

  $("sfx-level-select")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.sfx_bus = { ...(state.project.sfx_bus || {}), level: e.target.value || "auto" };
    await persistProject({ sfx_bus: state.project.sfx_bus });
    const r = state.sfxResolved;
    toast(`SFX level set to ${r ? `${r.level_short_label} (target ${r.cue_budget?.min}–${r.cue_budget?.max} cues)` : e.target.value}.`);
  }));

  $("btn-sfx-presets-all")?.addEventListener("click", () => {
    state.sfxPresetsAll = !state.sfxPresetsAll;
    renderStep4Align();
  });

  $("sfx-propose-scope")?.addEventListener("change", (e) => {
    state.sfxScope = e.target.value === "scene" ? "scene" : "all";
    renderStep4Align();
  });

  const runAlignMissing = guard(async () => {
    if (!state.project) return;
    if (!await startProjectRun("/project/align", { engine: $("asr-engine").value, only_missing: true })) return;
    toast("Aligning unaligned or regenerated chapters…");
  });
  $("btn-align-missing")?.addEventListener("click", runAlignMissing);
  $("btn-align-stale-now")?.addEventListener("click", runAlignMissing);

  $("btn-align-one")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    if (!await startProjectRun("/project/align", {
      engine: $("asr-engine").value,
      scene_id: sc.scene_id,
    })) return;
    toast(`Aligning isolated stems for ${sc.scene_id}…`);
  }));

  $("btn-align-all").addEventListener("click", guard(async () => {
    if (!state.project) return;
    if (!await startProjectRun("/project/align", { engine: $("asr-engine").value })) return;
    toast("Evicting Haru & aligning isolated Host A / Host B stems…");
  }));

  $("btn-refine-analyze")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    stopRefinePreview();
    await withBusyOp(
      "refine_propose",
      "btn-refine-analyze",
      "Analyzing…",
      async () => {
        const res = await api.post(projectUrl("/project/refine/propose"), {
          scene_id: sc.scene_id,
          writer: currentWriterPayload(),
        });
        if (res.proposal) {
          state.refineProposals[sc.scene_id] = res.proposal;
        }
        renderStep4Align();
        toast(res.status);
      },
      { bannerStage: "AI Auto-Cut", bannerText: `Analyzing ${sc.scene_id} word timeline for repeats and bad segments…` },
    );
  }));

  $("btn-refine-auto-all")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    stopRefinePreview();
    state.refineProposals = {};
    if (!await startProjectRun("/project/refine/auto_all", {
      writer: currentWriterPayload(),
    })) return;
    toast("Running AI Auto-Cut across aligned chapters (raw takes archived automatically)…");
  }));

  $("btn-propose-sfx").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const sc = activeScene();
    const scopedId = state.sfxScope === "scene" && sc ? sc.scene_id : null;
    const reqProfile = $("sfx-profile-select")?.value || state.project.sfx_bus?.profile || "auto";
    const reqLevel = $("sfx-level-select")?.value || state.project.sfx_bus?.level || "auto";
    const statusText = $("sfx-propose-status-text");
    if (statusText) statusText.textContent = scopedId ? `Analyzing ${scopedId} vibe & pauses for adaptive SFX…` : "Analyzing episode vibe & pauses for adaptive SFX…";
    await withBusyOp(
      "sfx_propose",
      "btn-propose-sfx",
      "Proposing SFX…",
      async () => {
        await flushDirty();
        const res = await api.post(projectUrl("/project/sfx/propose"), {
          scene_id: scopedId,
          profile: reqProfile,
          level: reqLevel,
          writer: currentWriterPayload(),
        });
        setProjectPayload(res);
        activateSfxTab("tab-sfx-cues");
        toast(res.status);
      },
      { bannerStage: "SFX Planner", bannerText: scopedId ? `Proposing adaptive SFX for ${scopedId}…` : "Proposing content-adaptive SFX from compact turn/overlap/gap transcript…" },
    );
  }));

  $("btn-copy-sfx-prompt").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const sc = activeScene();
    const scopedId = state.sfxScope === "scene" && sc ? sc.scene_id : null;
    const reqProfile = $("sfx-profile-select")?.value || state.project.sfx_bus?.profile || "auto";
    const reqLevel = $("sfx-level-select")?.value || state.project.sfx_bus?.level || "auto";
    const res = await api.post(projectUrl("/project/sfx/prompt"), {
      scene_id: scopedId,
      profile: reqProfile,
      level: reqLevel,
    });
    await copyText(res.prompt);
    const tok = res.estimated_tokens ? ` (~${res.estimated_tokens} tokens)` : "";
    const tag = res.resolved ? ` [${res.resolved.profile_short_label} · ${res.resolved.level_short_label}]` : "";
    toast(`Adaptive SFX planner prompt copied${tag}${tok}. Paste into any chat model and paste its JSON reply below.`);
  }));

  $("btn-parse-sfx-reply").addEventListener("click", guard(async () => {
    if (!state.project) return;
    await withBusyOp("sfx_parse", "btn-parse-sfx-reply", "Applying Cues…", async () => {
      const res = await api.post(projectUrl("/project/sfx/parse"), { reply: $("sfx-paste-reply").value });
      $("sfx-paste-reply").value = "";
      setProjectPayload(res);
      activateSfxTab("tab-sfx-cues");
      toast(res.status);
    });
  }));

  $("btn-add-sfx-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    const cid = newMediaId("sfx");
    sc.sfx_cues.push({
      cue_id: cid,
      role: "reveal_accent",
      reason: "Subtle tonal accent pinned to selected word",
      anchor_word_id: state.selectedWordId || (sc.words?.[0]?.id || ""),
      offset_ms: -150,
      prompt: "Tasteful minimal podcast reveal accent, soft warm harmonic bell shimmer with gentle decay, clean dry studio mix, no speech, no vocals",
      duration_s: 1.8,
      gain_db: -11.0,
      muted: false,
      file: `scenes/${sc.scene_id}/${cid}.wav`,
    });
    state.selectedCueIdx = sc.sfx_cues.length - 1;
    activateSfxTab("tab-sfx-cues");
    await persistProject();
    toast(`Pinned ${cid} to ${state.selectedWordId || sc.scene_id}.`);
  }));

  $("cue-edit-gain").addEventListener("input", (e) => { $("cue-edit-gain-val").textContent = `${Number(e.target.value).toFixed(1)} dB`; });
  $("cue-edit-pan")?.addEventListener("input", (e) => { $("cue-edit-pan-val").textContent = fmtPan(Number(e.target.value)); });
  $("btn-nudge-minus").addEventListener("click", () => { $("cue-edit-offset").value = String(Number($("cue-edit-offset").value || 0) - 50); });
  $("btn-nudge-plus").addEventListener("click", () => { $("cue-edit-offset").value = String(Number($("cue-edit-offset").value || 0) + 50); });

  $("btn-align-audition-word")?.addEventListener("click", () => {
    const sc = activeScene();
    if (!sc) return;
    const w = (sc.words || []).find((item) => item.id === state.selectedWordId);
    const startSec = w ? Math.max(0, Number(w.start_ms || 0) / 1000 - 1.2) : 0;
    auditionSceneInContext(sc, startSec, 5.5);
  });

  $("btn-align-edit-word")?.addEventListener("click", () => {
    const sc = activeScene();
    if (!sc || typeof prompt !== "function") return;
    const w = (sc.words || []).find((item) => item.id === state.selectedWordId);
    if (!w) { toast("Select a word chip first.", true); return; }
    const next = prompt(`Edit aligned word (${w.id} · ${w.start_ms}–${w.end_ms}ms):`, w.word);
    if (next === null) return;
    const clean = next.trim();
    if (!clean || clean === w.word) return;
    w.word = clean;
    markDirty();
    renderStep4Align();
    toast(`Updated word ${w.id} → "${clean}".`);
  });

  $("btn-audition-cue-context")?.addEventListener("click", () => {
    const sc = activeScene();
    const cue = sc?.sfx_cues?.[state.selectedCueIdx];
    if (!sc || !cue) return;
    const w = (sc.words || []).find((item) => item.id === cue.anchor_word_id);
    const anchorMs = w ? Number(w.start_ms || 0) : 0;
    const triggerSec = Math.max(0, (anchorMs + Number(cue.offset_ms || 0)) / 1000);
    const startSec = Math.max(0, triggerSec - 1.5);
    const durSec = Math.max(4.5, Number(cue.duration_s || 2.0) + 3.0);
    auditionSceneInContext(sc, startSec, durSec);
  });

  function applyCueEditorTo(cue, sc) {
    cue.role = $("cue-edit-role")?.value || cue.role || "reveal_accent";
    const rawMotif = ($("cue-edit-motif")?.value || "").trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "").slice(0, 40);
    if (rawMotif) {
      cue.motif_id = rawMotif;
      cue.file = `scenes/_motifs/${rawMotif}.wav`;
    } else {
      delete cue.motif_id;
      cue.file = `scenes/${sc.scene_id}/${cue.cue_id}.wav`;
    }
    cue.prompt = $("cue-edit-prompt").value.trim() || cue.prompt;
    cue.offset_ms = Number($("cue-edit-offset").value || 0);
    cue.duration_s = Number($("cue-edit-dur").value || 2.0);
    cue.gain_db = Number($("cue-edit-gain").value || -10.5);
    cue.pan = Number($("cue-edit-pan")?.value || 0);
    cue.loop = Boolean($("cue-edit-loop")?.checked);
  }

  $("btn-render-one-cue")?.addEventListener("click", guard(async () => {
    const sc = activeScene();
    const cue = sc?.sfx_cues?.[state.selectedCueIdx];
    if (!state.project || !sc || !cue) return;
    applyCueEditorTo(cue, sc);
    await persistProject();
    if (!await startProjectRun("/project/sfx/render", { scene_id: sc.scene_id, cue_id: cue.cue_id })) return;
    toast(`Synthesizing ${sc.scene_id}/${cue.cue_id}…`);
  }));

  $("btn-save-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    const cue = sc?.sfx_cues?.[state.selectedCueIdx];
    if (!cue) return;
    applyCueEditorTo(cue, sc);
    markDirty();
    await withBusyOp("save_cue", "btn-save-cue", "Saving…", async () => {
      await persistProject();
      const res = await api.post(projectUrl("/project/sfx/composite"), { scene_id: sc.scene_id });
      setProjectPayload(res);
      toast("Updated cue and recomposited Track 3 stem.");
    });
  }));

  $("btn-delete-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!sc || !sc.sfx_cues?.length) return;
    sc.sfx_cues.splice(state.selectedCueIdx, 1);
    state.selectedCueIdx = Math.max(0, state.selectedCueIdx - 1);
    await persistProject();
    const res = await api.post(projectUrl("/project/sfx/composite"), { scene_id: sc.scene_id });
    setProjectPayload(res, { preserveEdits: true });
    toast("Deleted SFX cue.");
  }));

  $("btn-render-sfx-missing")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    if (!await startProjectRun("/project/sfx/render", { only_missing: true })) return;
    toast("Synthesizing missing Track 3 SFX cues…");
  }));

  $("btn-render-sfx-all").addEventListener("click", guard(async () => {
    if (!state.project) return;
    if (!await startProjectRun("/project/sfx/render", {})) return;
    toast("Synthesizing Track 3 SFX cues…");
  }));

  $("btn-composite-sfx").addEventListener("click", guard(async () => {
    if (!state.project) return;
    await withBusyOp("sfx_composite", "btn-composite-sfx", "Compositing…", async () => {
      const res = await api.post(projectUrl("/project/sfx/composite"), {});
      setProjectPayload(res);
      toast(res.status);
    });
  }));

  // Step 5 Mix & Export controls
  $("btn-mix-play").addEventListener("click", guard(async () => {
    if (mixer.playing) {
      mixer.stop(false);
      return;
    }
    const hasBuilt = Boolean(state.exports?.track_1_host_a && state.exports?.track_2_host_b);
    if (!hasBuilt) {
      mixer.unlockAudio?.();
      const built = await buildMixStems({ silentToast: false });
      if (!built) return;
    }
    await mixer.startAt(mixer.offsetSec);
  }));

  $("mix-scrub").addEventListener("input", (e) => {
    const frac = Number(e.target.value) / 1000;
    const targetSec = frac * (mixer.durationSec || (state.timeline?.total_seconds || 0));
    if (mixer.playing) mixer.startAt(targetSec);
    else { mixer.offsetSec = targetSec; mixer.updateKaraokeAt(targetSec); }
  });

  const syncMusicGainFromDb = (dbVal) => {
    const clamped = Math.max(-24, Math.min(6, Number(dbVal || 0)));
    const lin = Math.max(0, Math.min(2, Number((10 ** (clamped / 20)).toFixed(3))));
    mixer.vol.music = lin;
    const busVol = $("bus-vol-music");
    if (busVol) busVol.value = String(lin);
    const busDb = $("bus-db-music");
    if (busDb) busDb.textContent = `${clamped >= 0 ? "+" : ""}${clamped.toFixed(1)} dB`;
    const cardGain = $("music-bus-gain");
    if (cardGain) cardGain.value = String(clamped);
    const cardGainVal = $("music-bus-gain-val");
    if (cardGainVal) cardGainVal.textContent = fmtMusicGain(clamped);
    if (state.project?.music_bus) state.project.music_bus.gain_db = Number(clamped.toFixed(1));
    mixer.applyBusRouting();
  };

  for (const k of ["a", "b", "sfx", "music"]) {
    $(`bus-vol-${k}`).addEventListener("input", (e) => {
      mixer.vol[k] = Number(e.target.value);
      const dbVal = linearToDb(mixer.vol[k]);
      $(`bus-db-${k}`).textContent = `${dbVal >= 0 ? "+" : ""}${dbVal.toFixed(1)} dB`;
      if (k === "music") {
        const cardGain = $("music-bus-gain");
        if (cardGain) cardGain.value = String(dbVal);
        const cardGainVal = $("music-bus-gain-val");
        if (cardGainVal) cardGainVal.textContent = fmtMusicGain(dbVal);
        if (state.project?.music_bus) state.project.music_bus.gain_db = dbVal;
      }
      mixer.applyBusRouting();
    });
    const saveBus = guard(async () => {
      if (!state.project) return;
      const gain = linearToDb(mixer.vol[k]);
      const pan = mixer.pan[k];
      if (k === "a" || k === "b") {
        Object.assign(state.project.speakers[`host_${k}`], { pan, volume_db: gain });
        await persistProject({ speakers: state.project.speakers });
      } else {
        const key = `${k}_bus`;
        Object.assign(state.project[key], { pan, gain_db: gain });
        await persistProject({ [key]: state.project[key] });
      }
    });
    $(`bus-vol-${k}`).addEventListener("change", saveBus);
    $(`bus-pan-${k}`).addEventListener("change", saveBus);
    $(`bus-pan-${k}`).addEventListener("input", (e) => {
      mixer.pan[k] = Number(e.target.value);
      $(`bus-pan-label-${k}`).textContent = fmtPan(mixer.pan[k]);
      mixer.applyBusRouting();
    });
  }

  // Track 4 Background Music Studio controls
  bindTabs([
    ["tab-music-gen", "panel-music-gen"],
    ["tab-music-upload", "panel-music-upload"],
    ["tab-music-library", "panel-music-library"],
  ]);

  $("music-gen-model")?.addEventListener("change", () => {
    if (state.project?.music_bus) state.project.music_bus.model = $("music-gen-model").value;
    syncMusicModelControls();
  });

  $("music-bus-gain")?.addEventListener("input", (e) => {
    syncMusicGainFromDb(Number(e.target.value));
  });

  $("music-bus-gain")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    const dbVal = Number(Number(e.target.value).toFixed(1));
    syncMusicGainFromDb(dbVal);
    state.project.music_bus = { ...(state.project.music_bus || {}), gain_db: dbVal };
    await persistProject({ music_bus: state.project.music_bus });
  }));

  $("music-bus-duck-depth")?.addEventListener("input", (e) => {
    const depth = Number(e.target.value);
    const el = $("music-bus-duck-depth-val");
    if (el) el.textContent = `−${depth.toFixed(1)} dB`;
    if (state.project?.music_bus) state.project.music_bus.duck_depth_db = depth;
  });

  $("music-bus-duck-depth")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    const depth = Number(Number(e.target.value).toFixed(1));
    state.project.music_bus = { ...(state.project.music_bus || {}), duck_depth_db: depth };
    await persistProject({ music_bus: state.project.music_bus });
  }));

  $("music-bus-enabled")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.music_bus = { ...(state.project.music_bus || {}), enabled: e.target.checked };
    await persistProject({ music_bus: state.project.music_bus });
  }));

  $("music-bus-ducking")?.addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.music_bus = { ...(state.project.music_bus || {}), ducking: e.target.checked };
    await persistProject({ music_bus: state.project.music_bus });
  }));

  $("btn-music-generate")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    const model = $("music-gen-model")?.value || "music";
    const duration_s = Number($("music-gen-duration")?.value || 35);
    const notes = $("music-gen-notes")?.value || "";
    const save_to_library = Boolean($("music-gen-save-lib")?.checked);
    const save_name = $("music-gen-save-name")?.value || "";
    if (!await startProjectRun("/project/music/generate", {
      model,
      duration_s,
      notes,
      save_to_library,
      save_name,
      writer: currentWriterPayload(),
    })) return;
    toast(`Generating Track 4 background music with ${musicModelLabel(model)}…`);
  }));

  $("btn-music-upload")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    const fileInput = $("music-upload-file");
    const file = fileInput?.files?.[0];
    if (!file) {
      toast("Select an audio file to upload first.", true);
      return;
    }
    const fd = new FormData();
    fd.append("id", state.project.project_id);
    fd.append("name", $("music-upload-name")?.value || "");
    fd.append("description", $("music-upload-desc")?.value || "");
    fd.append("save_to_library", String(Boolean($("music-upload-save-lib")?.checked)));
    fd.append("file", file);
    await withBusyOp("music_upload", "btn-music-upload", "Uploading…", async () => {
      const resp = await fetch("/podcast/api/project/music/upload", {
        method: "POST",
        credentials: "same-origin",
        body: fd,
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.error || payload.detail || "Upload failed");
      if (fileInput) fileInput.value = "";
      mixer.invalidateCache();
      setProjectPayload(payload);
      notifyMusicLibraryChanged();
      toast(payload.status || "Background music uploaded.");
    });
  }));

  $("btn-music-save-preset")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    const name = $("music-save-name")?.value || "";
    const res = await api.post(projectUrl("/project/music/save-preset"), { name });
    setProjectPayload(res);
    notifyMusicLibraryChanged();
    toast(res.status);
  }));

  $("btn-music-remove")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    if (!confirm("Remove the background music track from Track 4 of this episode?")) return;
    const res = await api.request("DELETE", projectUrl("/project/music"));
    mixer.invalidateCache();
    setProjectPayload(res);
    toast(res.status);
  }));

  $("music-lib-search")?.addEventListener("input", (e) => {
    state.musicLibQuery = e.target.value;
    renderTrack4Music();
  });

  $("btn-music-lib-refresh")?.addEventListener("click", guard(async () => {
    await refreshMusicLibrary();
    toast("Background music library refreshed.");
  }));

  try {
    const musicChannel = new BroadcastChannel("h3_music_library");
    musicChannel.onmessage = (ev) => {
      if (ev?.data?.source !== "podcast") refreshMusicLibrary();
    };
  } catch { /* BroadcastChannel unavailable */ }
  document.querySelectorAll("[data-bus][data-ctl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.bus;
      const ctl = btn.dataset.ctl;
      mixer[ctl][k] = !mixer[ctl][k];
      mixer.applyBusRouting();
    });
  });

  document.querySelectorAll("#export-rate-seg button").forEach((btn) => {
    btn.addEventListener("click", guard(async () => {
      if (!state.project) return;
      state.project.export_sample_rate = Number(btn.dataset.rate);
      await persistProject();
    }));
  });

  document.querySelectorAll("#sub-view-seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.subView = btn.dataset.sub;
      renderStep5Mix();
    });
  });

  const linearToDb = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0.01) return -24.0;
    return Math.max(-24.0, Math.min(6.0, Number((20 * Math.log10(n)).toFixed(1))));
  };

  $("btn-download-bundle").addEventListener("click", guard(async (event) => {
    if (!state.dirty && !pendingSave) return;
    event.preventDefault();
    const link = event.currentTarget;
    await flushDirty();
    if (link.hasAttribute("href")) link.click();
  }));

  function mixAutoBuildKey() {
    if (!state.project) return "";
    const tlScenes = state.timeline?.scenes || [];
    const bus = state.project.music_bus || {};
    return JSON.stringify([
      state.project.project_id,
      state.project.export_sample_rate || 32000,
      Boolean(bus.enabled),
      bus.file || "",
      Boolean(bus.ducking),
      bus.duck_depth_db ?? 7.5,
      tlScenes.map((s) => [s.scene_id, s.stems_sig || "", s.sfx_sig || ""]),
    ]);
  }

  let inflightMixBuild = null;
  async function buildMixStems({ silentToast = false } = {}) {
    if (!state.project) return false;
    const projectId = state.project.project_id;
    if (inflightMixBuild && inflightMixBuild.projectId === projectId) {
      return inflightMixBuild.promise;
    }
    mixer.stop(true);
    const promise = (async () => {
      await withBusyOp(
        "mix_build",
        "btn-build-mix",
        "Building 4-Bus Master…",
        async () => {
          await flushDirty();
          if (state.project?.project_id !== projectId) return;
          const res = await api.post(projectUrl("/project/mix"), {
            export_sample_rate: state.project.export_sample_rate,
            speakers: {
              host_a: { pan: mixer.pan.a, volume_db: linearToDb(mixer.vol.a) },
              host_b: { pan: mixer.pan.b, volume_db: linearToDb(mixer.vol.b) },
            },
            sfx_bus: { pan: mixer.pan.sfx, gain_db: linearToDb(mixer.vol.sfx) },
            music_bus: {
              enabled: Boolean(state.project.music_bus?.enabled),
              ducking: Boolean(state.project.music_bus?.ducking),
              pan: mixer.pan.music,
              gain_db: linearToDb(mixer.vol.music),
            },
          });
          if (state.project?.project_id !== projectId) return;
          mixer.invalidateCache();
          avatarTrackLoadedKey = "";
          setProjectPayload(res, { preserveEdits: true });
          ensureOfflineAvatarTracks(true);
          if (!silentToast && res.status) toast(res.status);
        },
        { bannerStage: "4-Bus Mixdown", bannerText: "Building stems, mastering stereo output and preparing MP3 playback…" },
      );
      return Boolean(
        state.project?.project_id === projectId
        && state.exports?.track_1_host_a
        && state.exports?.track_2_host_b,
      );
    })();
    inflightMixBuild = { projectId, promise };
    try {
      return await promise;
    } finally {
      if (inflightMixBuild?.promise === promise) inflightMixBuild = null;
    }
  }

  $("btn-build-mix").addEventListener("click", guard(async () => {
    state.autoMixAttemptKey = mixAutoBuildKey();
    await buildMixStems({ silentToast: false });
  }));

  $("btn-mini-play")?.addEventListener("click", () => $("btn-mix-play")?.click());
  $("btn-mini-open")?.addEventListener("click", () => navToStep("mix"));

  $("btn-copy-chapters")?.addEventListener("click", guard(async () => {
    const scenes = state.project?.scenes || [];
    const tlScenes = state.timeline?.scenes || [];
    if (!scenes.length) { toast("No chapters to copy.", true); return; }
    const fmtChap = (ms) => {
      const totalSec = Math.max(0, Math.floor(Number(ms || 0) / 1000));
      const hVal = Math.floor(totalSec / 3600);
      const mVal = Math.floor((totalSec % 3600) / 60);
      const sVal = totalSec % 60;
      const pad = (n) => (n < 10 ? `0${n}` : String(n));
      return hVal > 0 ? `${hVal}:${pad(mVal)}:${pad(sVal)}` : `${pad(mVal)}:${pad(sVal)}`;
    };
    const lines = scenes.map((sc, idx) => `${fmtChap(tlScenes[idx]?.start_ms || 0)} ${sc.title || sc.scene_id}`);
    await copyText(lines.join("\n"));
    toast(`Copied ${lines.length} chapter timestamps for show notes.`);
  }));

  $("btn-auto-produce")?.addEventListener("click", guard(async () => {
    if (!state.project) return;
    const menu = $("auto-produce-menu");
    if (menu) menu.open = false;
    const body = {
      synthesize_voices: Boolean($("auto-opt-voices")?.checked ?? true),
      auto_qc: Boolean($("auto-opt-qc")?.checked ?? true),
      align_words: Boolean($("auto-opt-align")?.checked ?? true),
      auto_cut: Boolean($("auto-opt-refine")?.checked ?? false),
      include_sfx: Boolean($("auto-opt-sfx")?.checked ?? true),
      build_mix: Boolean($("auto-opt-mix")?.checked ?? true),
      writer: currentWriterPayload(),
    };
    if (!await startProjectRun("/project/auto-produce", body)) return;
    toast("Auto-Produce started — running pending stages end-to-end.");
  }));

  // Global DAW keyboard shortcuts & unsaved-changes guard
  document.addEventListener?.("keydown", (e) => {
    const tag = String(e.target?.tagName || "").toUpperCase();
    const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(e.target?.isContentEditable);
    if ((e.ctrlKey || e.metaKey) && String(e.key || "").toLowerCase() === "s") {
      e.preventDefault();
      if (state.project && !isJobActive()) {
        persistProject().then(() => toast("Saved.")).catch((err) => toast(err?.message || "Save failed.", true));
      }
      return;
    }
    if (isTyping || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === "Space") {
      if (state.step === "mix") {
        e.preventDefault();
        $("btn-mix-play")?.click();
      } else if (state.step === "render") {
        e.preventDefault();
        $("btn-play-dual-scene")?.click();
      }
    } else if (state.step === "mix" && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      e.preventDefault();
      const delta = e.key === "ArrowLeft" ? -5 : 5;
      const cur = mixer.playing ? mixer.currentPlayheadSec() : mixer.offsetSec;
      const dur = mixer.durationSec || (state.timeline?.total_seconds || 0);
      const next = Math.max(0, Math.min(dur || 0, cur + delta));
      if (mixer.playing) mixer.startAt(next);
      else { mixer.offsetSec = next; mixer.updateKaraokeAt(next); }
    } else if ((e.key === "[" || e.key === "]") && state.project?.scenes?.length) {
      const nextIdx = Math.max(0, Math.min(state.project.scenes.length - 1, state.sceneIdx + (e.key === "[" ? -1 : 1)));
      if (nextIdx !== state.sceneIdx) {
        state.sceneIdx = nextIdx;
        renderAll();
      }
    }
  });

  window.addEventListener?.("beforeunload", (e) => {
    if (state.dirty) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  // Live Studio event bindings (delegated to live.js)
  liveSim.bindEvents();

  // --- Boot ---
  $("btn-dismiss-error").addEventListener("click", () => showRunError(""));

  const init = guard(async () => {
    const boot = await api.request("GET", "/boot");
    state.boot = boot;
    state.projects = boot.projects || [];
    state.musicLibrary = boot.music_library || [];
    state.vram = boot.vram;
    liveSim.scenarios = boot.live_scenarios || [];
    podcastAvatarPicker?.loadCatalog().then(() => {
      if (state.project) {
        renderStep2Speakers();
        syncAvatarStages();
      }
    }).catch(() => {});

    const musicModelSel = $("music-gen-model");
    if (musicModelSel) {
      musicModelSel.replaceChildren(...(boot.music_models || []).map((m) =>
        h("option", { value: m.id, text: m.available ? m.label : `${m.label} (Studio GPU)` }),
      ));
    }

    $("serving-backend").replaceChildren(...(boot.serving_backends || []).map((b) =>
      h("option", { value: b.id, text: b.label }),
    ));
    renderGlobalLlmBanner();
    watchGlobalLlm((llm) => {
      if (state.boot) state.boot.global_llm = llm;
      renderGlobalLlmBanner();
    });
    $("asr-engine").replaceChildren(...(boot.asr_engines || []).map((e) =>
      h("option", { value: e.id, text: e.label }),
    ));
    $("design-spk-engine").replaceChildren(...(boot.voice_design_engines || []).map((e) =>
      h("option", { value: e, text: e }),
    ));
    $("design-spk-lang").replaceChildren(...(boot.voice_design_languages || ["Auto"]).map((lang) =>
      h("option", { value: lang, text: lang }),
    ));

    if (state.projects.length) {
      const savedPrefs = loadWorkspacePrefs();
      const preferred = savedPrefs?.project_id && state.projects.some((p) => p.project_id === savedPrefs.project_id)
        ? savedPrefs.project_id
        : state.projects[0].project_id;
      const first = await api.request("GET", `/project?id=${encodeURIComponent(preferred)}`);
      if (savedPrefs?.project_id === preferred) {
        const validSteps = new Set(["script", "speakers", "render", "align", "mix", "live"]);
        if (validSteps.has(savedPrefs.step)) {
          state.step = savedPrefs.step;
          if (savedPrefs.step !== "live") state.lastEpisodeStep = savedPrefs.step;
        }
        if (Number.isInteger(savedPrefs.sceneIdx) && savedPrefs.sceneIdx >= 0) {
          state.sceneIdx = savedPrefs.sceneIdx;
        }
      }
      setProjectPayload(first);
    } else {
      const created = await api.post("/projects", { example: true });
      setProjectPayload(created);
    }
  });

  init();
})();
