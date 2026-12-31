// Unified Generation Center: project-wide production overview & central resource generator.
import {effectsEnabled} from "./effects.js";

const AUTO_STAGE_LABELS = {
  script: "Rewriting script",
  cast: "Making voices & sounds",
  music: "Generating background music",
  speak: "Speaking mix",
  plan: "Planning shots",
  illustrate: "Drawing shots",
};

const VIDEO_KIND_LABELS = {
  plan: "Planning shots",
  draw: "Drawing shots",
  video_slot: "Generating video clips",
  model3d_slot: "Generating 3D objects",
  preview: "Drawing style previews",
  depth: "Estimating depth maps",
  normal: "Estimating surface normals",
  background: "Updating AI backgrounds",
  segment_effects: "Segmenting shots (SAM 3.1)",
  generate_vfx: "Generating depth, normals and SAM 3.1 masks",
  enhance_effects: "Enhancing visual effects",
  refine_effect_mask: "Updating segment mask",
  save: "Saving video to Media",
};

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

/** Pure summary of every generation stage's readiness and pending actions for a project. */
export function computeGenerationOverview(project, boot, runs = {}) {
  if (!project) {
    return {
      activeJob: null, jobs: [], issues: [], canRender: false,
      pendingCount: 0,
      stagesDone: 0,
      stagesTotal: 5,
      script: {lines: 0, ready: false, prepared: false, unknownSpeakers: 0},
      cast: {voicesReady: 0, voicesTotal: 0, soundsReady: 0, soundsTotal: 0, missingVoices: 0, missingSounds: 0, ready: false},
      music: {enabled: false, ready: false, pending: false},
      speech: {ready: false, duration: 0, lines: 0, takes: 0, flagged: 0, timedWords: 0, engine: "drama3", engineLabel: "Drama 3"},
      subtitles: {ready: false, hasActive: false, activeLanguage: "", canRevert: false, display: "bilingual", order: "original_first", autoSplit: false, wordAligned: false},
      visuals: {available: false, planned: 0, drawn: 0, needsDraw: 0, motion: 0, hybrid: 0, engine: "", engineLabel: "", isApiEngine: false, preset: "", ready: false},
      vfx: {drawnStills: 0, depthReady: 0, normalReady: 0, normalEnabled: true, segmented: 0, proposals: 0, ready: false,
        layersReady: 0, layersOutdated: 0, layersMissing: 0, layersTotal: 0},
      videoSlots: {enabled: 0, ready: 0, planned: 0, allReady: false},
      model3dSlots: {enabled: 0, ready: 0, planned: 0, allReady: false},
      exportInfo: {hasLatest: false, current: false, resolution: "720p"},
      settings: null,
    };
  }

  // Ignore unused spare slots while retaining unnamed voices with a real assignment.
  const speakers = (project.speakers ?? project.cast ?? []).filter(s =>
    s.ready || s.missing || s.save_name || s.saved_name || s.description ||
    (s.name && s.name !== `Speaker ${s.slot}`));
  const sounds = project.sounds || [];
  const voicesReady = speakers.filter((s) => s.ready).length;
  const soundsReady = sounds.filter((s) => s.ready).length;
  const missingVoices = speakers.filter((s) => !s.ready && (s.save_name || s.description)).length;
  const missingSounds = sounds.filter((s) => !s.ready).length;
  const castReady = speakers.length > 0 && voicesReady === speakers.length && soundsReady === sounds.length;

  const musicSettings = project.music_settings || {};
  const musicEnabled = Boolean(musicSettings.music_enabled);
  const musicReady = Boolean(project.background_music);
  const musicPending = Boolean(project.music_pending);

  const result = project.result || null;
  const resultLines = result?.lines || [];
  const resultTakes = result?.takes || [];
  const flagged = resultTakes.filter((t) => t.status === "flagged").length;
  const timedWords = resultLines.filter((l) => l.words).length;
  const engineId = project.settings?.tts_engine || "drama3";
  const engineLabel = boot?.tts_engines?.find((e) => e.id === engineId)?.label || engineId;

  const videoAvailable = Boolean(boot?.video && project.video);
  const video = project.video || {};
  const rows = video.plan?.rows || [];
  const drawn = rows.filter((r) => r.status === "drawn").length;
  const needsDraw = rows.filter((r) => r.status !== "drawn").length;
  const motion = rows.filter((r) => (r.mode || "image") === "motion").length;
  const hybrid = rows.filter((r) => (r.mode || "image") === "hybrid").length;
  const imageEngineLabel = boot?.video?.engines?.find((e) => e.id === video.engine)?.label || video.engine || "Image model";
  const isApiEngine = Boolean(boot?.video?.engines?.some((e) => e.id === video.engine && e.api) || video.engine === "gpt_image");

  const allStills = video.stills?.shots || [];
  const imageStills = allStills.filter((s) => (s.mode || "image") !== "motion");
  const enhancementShots = (video.effect_enhancement?.shots || []).filter((s) => (s.mode || "image") !== "motion");
  const drawnStills = imageStills.length || enhancementShots.length;
  // A plate belongs to a still/depth pair, even when several shots share it.
  const backgrounds = new Map();
  for (const shot of imageStills) {
    const key = shot.depth_file || shot.depth_url;
    if (key) backgrounds.set(key, shot);
  }
  const mapped = [...backgrounds.values()];
  const layerStatusOf = (s) => {
    if (s.depth_layers_status) return s.depth_layers_status;
    if (s.depth_layers?.count >= 2) return "ready";
    return "missing";
  };
  const layersReady = mapped.filter(s => ["ready", "single_layer"].includes(layerStatusOf(s))).length;
  const outdatedShots = mapped.filter(s => layerStatusOf(s) === "outdated");
  const layersOutdated = outdatedShots.length;
  const layersOutdatedReasons = [...new Set(outdatedShots.map(s => s.depth_layers_outdated_reason).filter(Boolean))];
  const layersMissing = mapped.filter(s => layerStatusOf(s) === "missing").length;
  const depthModel = video.depth_model || boot?.video?.default_depth_model || "moge3-vitg";
  const depthModelLabel = boot?.video?.depth_models?.find((m) => m.id === depthModel)?.label || depthModel;
  const normalModel = video.normal_model || boot?.video?.default_normal_model || "moge3-vitg";
  const normalEnabled = normalModel !== "off";
  const normalModelLabel = normalEnabled
    ? (boot?.video?.normal_models?.find((m) => m.id === normalModel)?.label || normalModel)
    : "Off";
  const musicModels = boot?.music_models || [
    {id: "music", label: "MiniMax Music 3"},
    {id: "yue2", label: "YuE2"},
    {id: "ace_music_flash", label: "ACE Music V1 Flash"},
    {id: "stable_audio", label: "Stable Audio 3 Medium"},
  ];
  const musicModelId = project.music_model && project.music_model !== "upload" ? project.music_model : "music";
  const musicModelLabel = project.music_model === "upload"
    ? "Uploaded track"
    : (musicModels.find((m) => m.id === musicModelId)?.label || musicModelId);
  const castSettings = project.cast_settings || {};
  const voiceEngine = castSettings.voice_engine || boot?.default_voice_engine || boot?.voice_engines?.[0] || "Qwen3-TTS VoiceDesign";
  const asrModel = castSettings.asr_model || boot?.asr_models?.[0] || "";
  const writerLlm = boot?.global_llm?.summary || "Global LLM";
  const writerWorkflow = project.script?.writer?.writer_workflow || "";
  const ttsPreset = project.settings?.preset || "Custom";
  const depthReady = video.depth_missing != null
    ? Math.max(0, drawnStills - Number(video.depth_missing || 0))
    : imageStills.filter((s) => Boolean(s.depth_url || s.depth_file)).length;
  const normalReady = !normalEnabled
    ? 0
    : (video.normal_missing != null
      ? Math.max(0, drawnStills - Number(video.normal_missing || 0))
      : imageStills.filter((s) => Boolean(s.normal_url || s.normal_file)).length);
  const segmented = enhancementShots.filter((s) => Boolean(s.segmented)).length;
  const proposals = enhancementShots.filter((s) => Boolean(s.proposal)).length;
  const vfxReady = drawnStills > 0 && depthReady >= drawnStills
    && (!normalEnabled || normalReady >= drawnStills) && segmented >= drawnStills;

  const enabledSlots = rows.filter((r) => Boolean(r.video?.enabled));
  const readySlots = enabledSlots.filter((r) => r.video?.state === "ready" && Boolean(r.video_url));
  const plannedSlots = enabledSlots.length - readySlots.length;
  const enabled3dSlots = rows.filter((r) => Boolean(r.model3d?.enabled));
  const ready3dSlots = enabled3dSlots.filter((r) => r.model3d?.state === "ready" && Boolean(r.model3d_url));
  const planned3dSlots = enabled3dSlots.length - ready3dSlots.length;

  const hasLatest = Boolean(video.latest);
  const exportCurrent = Boolean(video.latest?.current);
  const exportResolution = video.export_resolution || "720p";

  // Keep the first active job for the compact header and show all jobs in the dialog.
  const jobs = [];
  if (runs.writing) {
    jobs.push({kind: "writing", label: "Rewriting script…", detail: "The writer is updating the script and cast.", canInterrupt: false});
  }
  if (runs.run?.active) {
    const label = runs.run.auto
      ? `Auto · ${AUTO_STAGE_LABELS[runs.run.stage] || "Working"}`
      : runs.run.task === "words" ? "Timing words…"
      : (runs.run.task === "music" || runs.run.stage === "music") ? "Generating music…"
      : "Speaking mix…";
    jobs.push({kind: "run", label, detail: runs.run.status || "Running…", canInterrupt: !runs.run.starting});
  }
  if (runs.castRun?.active) {
    jobs.push({kind: "cast", label: "Generating cast assets…", detail: runs.castRun.status || "Running…", canInterrupt: !runs.castRun.starting});
  }
  if (runs.videoRun?.active) {
    const label = VIDEO_KIND_LABELS[runs.videoRun.kind] || "Generating visuals…";
    jobs.push({kind: "video", label: `${label}…`, detail: runs.videoRun.status || "Running…", canInterrupt: true});
  }

  const activeJob = jobs[0] || null;
  const scriptReady = Number(project.lines || 0) > 0;
  const speechReady = Boolean(result && result.duration > 0);
  const issues = [];
  const add = (screen, label, target = {}, severity = "missing") =>
    issues.push({screen, label, severity, ...target});
  if (!scriptReady) add("script", "Add dialogue");
  if (!speakers.length) add("cast", "Assign a speaker", {kind: "voice", slot: project.speakers?.[0]?.slot});
  for (const [kind, slots] of [["voice", speakers], ["sound", sounds]]) {
    for (const item of slots) if (!item.ready) {
      add("cast", `${item.name || item.save_name || (item.slot ?? 0) + 1} · ${kind}`, {kind, slot: item.slot});
    }
  }
  if (musicEnabled && !musicReady) add("cast", "Add background music", {kind: "music"});
  if (!speechReady) add("mix", "Generate speech");
  else if (musicPending) add("mix", "Remix to apply music changes", {}, "outdated");
  if (result?.script_outdated) add("mix", "Script changed since the last mix", {}, "outdated");
  const mixReady = speechReady && !musicPending && !result?.script_outdated;
  if (videoAvailable) {
    if (video.plan?.stale) add("illustrate", "Shot plan outdated", {}, "outdated");
    else if (!rows.length) add("illustrate", "Plan shots");
    if (video.timing_pending && speechReady) add("illustrate", "Review pending shot timing", {}, "outdated");
    rows.forEach((row, shot) => {
      if (row.status !== "drawn") {
        const stale = Boolean(row.image || row.image_file || ["stale", "outdated", "changed"].includes(row.status));
        add("illustrate", `Shot ${shot + 1} · ${stale ? "Outdated" : "Missing"} visual`, {shot}, stale ? "outdated" : "missing");
      }
      if (row.video_outdated) add("illustrate", `Shot ${shot + 1} · Video prompt changed`, {shot}, "outdated");
      if (row.video?.enabled && !(row.video.state === "ready" && row.video_url)) {
        add("illustrate", `Shot ${shot + 1} · Missing video`, {shot});
      }
      if (row.model3d?.enabled && !(row.model3d.state === "ready" && row.model3d_url)) {
        add("illustrate", `Shot ${shot + 1} · Missing 3D object`, {shot});
      }
    });
  }
  const visualsReady = videoAvailable && rows.length > 0 && !needsDraw && !plannedSlots && !planned3dSlots && !rows.some(r=>r.video_outdated) && !video.timing_pending && !video.plan?.stale;
  const hasSources = drawnStills > 0 || motion > 0;
  if (visualsReady && !hasSources) add("illustrate", "Check missing still files");
  const canRender = mixReady && visualsReady && hasSources;
  if (videoAvailable && hasLatest && !exportCurrent) add("timeline", "Media render outdated", {}, "outdated");
  const pendingCount = issues.length;
  for (const shot of outdatedShots) add("illustrate", Number.isInteger(shot.index) ? `Shot ${shot.index + 1} · Refresh depth layers` : "Refresh depth layers", {shot: shot.index}, "review");
  if (flagged) add("mix", `Review ${flagged} flagged takes`, {kind: "flagged"}, "review");
  for (const [screen, run] of [["mix", runs.run], ["cast", runs.castRun], ["illustrate", runs.videoRun]]) {
    if (run?.error && !run.active) add(screen, `Last job stopped · ${run.error}`, {}, "review");
  }
  const stages = [scriptReady, castReady && (!musicEnabled || musicReady), mixReady];
  if (videoAvailable) stages.push(visualsReady && hasSources, canRender && exportCurrent);
  const stagesTotal = stages.length;
  const stagesDone = stages.filter(Boolean).length;
  return {
    activeJob, jobs, issues, canRender, mixReady,
    pendingCount,
    stagesDone,
    stagesTotal,
    script: {
      lines: Number(project.lines || 0),
      ready: scriptReady,
      prepared: Boolean(project.script?.prepared),
    },
    cast: {
      voicesReady,
      voicesTotal: speakers.length,
      soundsReady,
      soundsTotal: sounds.length,
      missingVoices,
      missingSounds,
      ready: castReady,
    },
    music: {
      enabled: musicEnabled,
      ready: musicReady,
      pending: musicPending,
    },
    speech: {
      ready: speechReady,
      duration: result?.duration || 0,
      lines: resultLines.length,
      takes: resultTakes.length,
      flagged,
      timedWords,
      engine: engineId,
      engineLabel,
    },
    subtitles: {
      ready: speechReady && resultLines.length > 0,
      hasActive: Boolean(project.subtitle_translations?.has_active),
      activeLanguage: String(project.subtitle_translations?.active_language || ""),
      canRevert: Boolean(project.subtitle_translations?.can_revert),
      display: String(video.subtitle_translation_display || "bilingual"),
      order: String(video.subtitle_bilingual_order || "original_first"),
      autoSplit: video.subtitle_auto_split === true,
      wordAligned: Boolean(result?.word_timing || (resultLines.length > 0 && timedWords >= resultLines.length)),
    },
    visuals: {
      available: videoAvailable,
      planned: rows.length,
      drawn,
      needsDraw,
      motion,
      hybrid,
      engine: video.engine || "",
      engineLabel: imageEngineLabel,
      isApiEngine,
      preset: video.preset || "",
      ready: visualsReady && hasSources,
    },
    vfx: {
      drawnStills,
      depthReady,
      layersReady,
      layersOutdated,
      layersOutdatedReasons,
      layersMissing,
      layersTotal: mapped.length,
      normalReady,
      normalEnabled,
      segmented,
      proposals,
      ready: vfxReady,
    },
    videoSlots: {
      enabled: enabledSlots.length,
      ready: readySlots.length,
      planned: plannedSlots,
      allReady: enabledSlots.length > 0 && plannedSlots === 0,
    },
    model3dSlots: {
      enabled: enabled3dSlots.length,
      ready: ready3dSlots.length,
      planned: planned3dSlots,
      allReady: enabled3dSlots.length > 0 && planned3dSlots === 0,
    },
    exportInfo: {
      hasLatest,
      current: exportCurrent,
      resolution: exportResolution,
    },
    settings: {
      writer: {llm: writerLlm, workflow: writerWorkflow},
      voice: {engine: voiceEngine},
      asr: {model: asrModel},
      sfx: {engine: "Stable Audio 3 Medium"},
      music: {model: musicModelId, label: musicModelLabel, enabled: musicEnabled, volume: musicSettings.music_volume ?? 18},
      tts: {engine: engineId, label: engineLabel, preset: ttsPreset},
      image: {engine: video.engine || "", label: imageEngineLabel, preset: video.preset || "", orientation: video.orientation || "landscape"},
      depth: {model: depthModel, label: depthModelLabel},
      normal: {model: normalModel, label: normalModelLabel, enabled: normalEnabled},
      segment: {label: "SAM 3.1"},
      video: {engine: "MiniMax H3", enhancePrompt: video.enhance_video_prompt !== false, resolution: exportResolution},
    },
  };
}

export function createGenerationCenter({
  state, $, h, clock,
  api = null, onSubtitleUpdate = null,
  isRunning, castRunning, videoRunning,
  rewrite, setScriptPrepared = null, make, generateBackgroundMusic, speak, repairWords,
  planShots, drawImages, generateDepth, generateNormal, generateSegments, generateAllVfx, generateLayers, generateVideos, generateModels3d = null, saveVideoToMedia,
  openDrawing, openEffectsPass, startAuto, openBatch,
  interruptRun, interruptCast, interruptVideo,
  show, openCastMusic, navigateIssue,
  openWriterSettings = null,
  openCastGeneratorSettings = null,
  openSpeechSettings = null,
  openEffectsSettings = null,
  NO_GPU,
}) {
  function summary() {
    return computeGenerationOverview(state.project, state.boot, {
      writing: state.writing,
      run: state.run,
      castRun: state.castRun,
      videoRun: state.videoRun,
    });
  }

  function renderTrigger() {
    const button = $("gen-center-open");
    if (!button || !state.project) return;
    const info = summary();
    const labelEl = $("gen-center-label");
    const badgeEl = $("gen-center-badge");
    button.classList.toggle("is-active", Boolean(info.activeJob));
    if (info.activeJob) {
      if (labelEl) labelEl.textContent = info.activeJob.label;
      if (badgeEl) {
        badgeEl.hidden = false;
        badgeEl.className = "gen-badge is-running";
        badgeEl.textContent = info.jobs.length > 1 ? `${info.jobs.length} jobs` : "Live";
      }
      button.title = `${info.activeJob.label} — ${info.activeJob.detail}`;
    } else {
      if (labelEl) labelEl.textContent = "Generation Center";
      if (badgeEl) {
        badgeEl.hidden = false;
        if (info.pendingCount > 0) {
          badgeEl.className = "gen-badge is-pending";
          badgeEl.textContent = `${info.pendingCount} pending`;
        } else {
          badgeEl.className = "gen-badge is-ready";
          badgeEl.textContent = info.issues.length ? "Review" : info.stagesDone === info.stagesTotal ? "All ready" : info.canRender ? "Ready to render" : "Check status";
        }
      }
      button.title = "Unified Generation Center — overview of project status and central resource generator";
    }
  }

  function closeAnd(fn) {
    return () => {
      const dialog = $("gen-center-dialog");
      if (dialog?.open) dialog.close();
      fn?.();
    };
  }

  function runAndKeep(fn) {
    return () => {
      fn?.();
      setTimeout(render, 60);
    };
  }

  function stageRow({num, title, detail, stateClass, statusLabel, actions}) {
    return h("div", {class: `gen-stage-row is-${stateClass}`},
      h("div", {class: "gen-stage-meta"},
        h("span", {class: "gen-stage-num"}, num),
        h("div", {class: "gen-stage-text"},
          h("div", {class: "gen-stage-title-row"},
            h("strong", {}, title),
            h("span", {class: `gen-pill is-${stateClass}`}, statusLabel)),
          h("span", {class: "muted small"}, detail))),
      h("div", {class: "gen-stage-actions"}, ...actions.filter(Boolean)));
  }

  function renderDialog() {
    const dialog = $("gen-center-dialog");
    const body = $("gen-center-body");
    if (!dialog || !body || !dialog.open || !state.project) return;
    const info = summary();
    const hasGpu = Boolean(state.boot?.gpu);
    const anyRun = Boolean(info.activeJob);
    const audioBusy = isRunning() || castRunning() || videoRunning() || state.writing;
    const canDraw = hasGpu || info.visuals.isApiEngine;
    const project = state.project;

    const sub = $("gen-center-subtitle");
    if (sub) {
      sub.textContent = `${project.title || project.name} · ${info.stagesDone}/${info.stagesTotal} stages ready · ${hasGpu ? "Studio GPU ready" : "Prepare only (CPU Workshop)"}`;
    }

    const stop = {run: interruptRun, cast: interruptCast, video: interruptVideo};
    const banners = info.jobs.map(job => h("div", {class: "gen-active-banner", role: "status"},
      h("span", {class: "auto-dot", "aria-hidden": "true"}),
      h("div", {class: "gen-active-text"}, h("strong", {}, job.label), h("span", {class: "small"}, job.detail)),
      job.canInterrupt ? h("button", {type: "button", class: "btn btn-small danger", onclick: stop[job.kind]}, "Interrupt") : null));
    const previous = body.querySelector?.(".ss-checklist");
    const offset = previous?.querySelector(".ss-results")?.scrollTop || 0;
    const checklist = info.issues.length ? h("details", {class: "ss-checklist", open: previous?.open ?? true},
      h("summary", {}, `Preflight · ${info.pendingCount} pending · ${info.issues.length - info.pendingCount} to review`),
      h("div", {class: "ss-results"}, ...info.issues.map(issue => h("button", {
        type: "button", onclick: closeAnd(() => navigateIssue ? navigateIssue(issue) : show(issue.screen)),
      }, h("small", {}, issue.severity), issue.label)))) : null;

    const overviewCards = h("div", {class: "gen-overview-grid"},
      h("button", {type: "button", class: `gen-tile is-${info.script.ready ? "ready" : "needs"}`, onclick: closeAnd(() => show("script"))},
        h("span", {class: "gen-tile-step"}, "1 · Script"),
        h("strong", {class: "num"}, info.script.lines ? plural(info.script.lines, "line") : "Empty"),
        h("span", {class: "muted small"}, info.script.prepared ? "Prepared by writer" : "Manual / draft")),
      h("button", {type: "button", class: `gen-tile is-${info.cast.ready ? "ready" : "needs"}`, onclick: closeAnd(() => show("cast"))},
        h("span", {class: "gen-tile-step"}, "2 · Cast & sounds"),
        h("strong", {class: "num"}, `${info.cast.voicesReady}/${info.cast.voicesTotal} voices`),
        h("span", {class: "muted small"}, `${info.cast.soundsReady}/${info.cast.soundsTotal} sounds${info.music.ready ? (info.music.enabled ? " · BGM ✓" : " · BGM ready (off)") : (info.music.enabled ? " · BGM pending" : "")}`)),
      h("button", {type: "button", class: `gen-tile is-${info.mixReady ? (info.speech.flagged ? "warn" : "ready") : "needs"}`, onclick: closeAnd(() => show("mix"))},
        h("span", {class: "gen-tile-step"}, "3 · Speech tracks"),
        h("strong", {class: "num"}, info.speech.ready ? clock(info.speech.duration) : "Not spoken"),
        h("span", {class: "muted small"}, info.speech.ready
          ? `${plural(info.speech.takes, "take")}${info.speech.flagged ? ` · ${info.speech.flagged} flagged` : ""} · ${info.speech.engineLabel}`
          : `${info.speech.engineLabel} engine`)),
      info.visuals.available ? h("button", {type: "button", class: `gen-tile is-${info.visuals.ready ? "ready" : "needs"}`, onclick: closeAnd(() => show("illustrate"))},
        h("span", {class: "gen-tile-step"}, "4 · Visual shots"),
        h("strong", {class: "num"}, info.visuals.planned ? `${info.visuals.drawn}/${info.visuals.planned} drawn` : "No shot plan"),
        h("span", {class: "muted small"}, info.visuals.planned
          ? `${info.visuals.preset || "Style"}${info.videoSlots.enabled ? ` · ${info.videoSlots.ready}/${info.videoSlots.enabled} videos` : ""}`
          : "Plan shots to start")) : null,
      h("button", {type: "button", class: `gen-tile is-${(info.visuals.available ? info.canRender && info.exportInfo.current : info.mixReady) ? "ready" : "idle"}`, onclick: closeAnd(() => show("timeline"))},
        h("span", {class: "gen-tile-step"}, info.visuals.available ? "5 · Media" : "Stage"),
        h("strong", {class: "num"}, !info.mixReady ? "Waiting for mix"
          : !info.visuals.available ? "Master view" : !info.canRender ? "Waiting for visuals"
          : info.exportInfo.current ? "Media up to date" : "Ready to render"),
        h("span", {class: "muted small"}, info.exportInfo.hasLatest
          ? (info.exportInfo.current ? `Media export up to date (${info.exportInfo.resolution})` : "Media export outdated")
          : "Full multi-track scrub & export")));

    const cfg = info.settings;
    const settingChip = (id, key, value, title, onClick) => h("button", {
      type: "button",
      class: "gen-setting-chip",
      "data-gen-setting": id,
      title: `${title} — click to change`,
      onclick: closeAnd(onClick),
    },
      h("span", {class: "gen-setting-key"}, key),
      h("strong", {class: "gen-setting-val"}, value),
      h("span", {class: "gen-setting-edit", "aria-hidden": "true"}, "↗"));

    const settingsItems = cfg ? [
      settingChip("tts", "TTS", `${cfg.tts.label}${cfg.tts.preset ? ` · ${cfg.tts.preset}` : ""}`,
        "Change Speech engine & sampling in Speech tracks → How it sounds",
        () => (openSpeechSettings ? openSpeechSettings() : show("mix"))),
      settingChip("voice", "Voice", cfg.voice.engine,
        "Change Voice generator in Cast & sounds → Generator settings",
        () => (openCastGeneratorSettings ? openCastGeneratorSettings("voice") : show("cast"))),
      cfg.asr.model ? settingChip("asr", "ASR", cfg.asr.model,
        "Change Transcript model in Cast & sounds → Generator settings",
        () => (openCastGeneratorSettings ? openCastGeneratorSettings("asr") : show("cast"))) : null,
      settingChip("sfx", "SFX", cfg.sfx.engine,
        "Configure sound effect skip/clip behavior in Cast & sounds",
        () => (openCastGeneratorSettings ? openCastGeneratorSettings("sfx") : show("cast"))),
      settingChip("music", "Music", cfg.music.enabled ? `${cfg.music.label} · ${cfg.music.volume}%` : `Off (${cfg.music.label})`,
        "Configure Background music model & volume in Cast & sounds",
        () => openCastMusic()),
      settingChip("writer", "Writer LLM", cfg.writer.llm,
        "Open Writer settings in Script",
        () => (openWriterSettings ? openWriterSettings() : show("script"))),
      ...(info.visuals.available ? [
        settingChip("image", "Image", `${cfg.image.label}${cfg.image.preset ? ` · ${cfg.image.preset}` : ""} · ${cfg.image.orientation === "portrait" ? "9:16" : "16:9"}`,
          "Change Image model, style & frame in How it's drawn",
          () => openDrawing()),
        settingChip("depth", "Depth", cfg.depth.label,
          "Change Depth model in VFX Studio",
          () => (openEffectsSettings ? openEffectsSettings("video-depth-model") : openEffectsPass())),
        settingChip("normal", "Normals", cfg.normal.label,
          "Change Surface normal model in VFX Studio",
          () => (openEffectsSettings ? openEffectsSettings("video-normal-model") : openEffectsPass())),
        settingChip("segment", "Segment", cfg.segment.label,
          "Open SAM 3.1 scene segmentation settings in VFX Studio",
          () => (openEffectsSettings ? openEffectsSettings() : openEffectsPass())),
        settingChip("video", "Video / Export", `${cfg.video.engine} · ${cfg.video.resolution}`,
          "Change Video prompt enhancement & export resolution in How it's drawn",
          () => openDrawing()),
      ] : []),
    ].filter(Boolean) : [];

    const settingsSection = settingsItems.length ? h("section", {class: "gen-settings-panel", "aria-label": "Current generator settings"},
      h("div", {class: "gen-settings-head"},
        h("span", {class: "label"}, "Current generator settings"),
        h("span", {class: "muted small"}, "Click any setting to jump directly to its configuration")),
      h("div", {class: "gen-settings-grid"}, ...settingsItems)) : null;

    const missingCastTotal = info.cast.missingVoices + info.cast.missingSounds;
    const rows = [
      stageRow({
        num: "1",
        title: "Script & Rewrite",
        statusLabel: info.script.ready ? (info.script.prepared ? "Prepared" : "Draft") : "Empty",
        stateClass: info.script.ready ? "ready" : "needs",
        detail: info.script.lines
          ? `${plural(info.script.lines, "line")} in script · Writer: ${cfg?.writer.llm || "Global LLM"}${cfg?.writer.workflow ? ` (${cfg.writer.workflow})` : ""}.`
          : "Write or paste text in Script, or let the built-in writer structure it.",
        actions: [
          info.script.ready && !info.script.prepared && setScriptPrepared
            ? h("button", {
              type: "button", class: "btn btn-small", disabled: audioBusy,
              title: "Mark this script as prepared so Auto-produce and Batch produce use it as-is without rewriting",
              onclick: () => setScriptPrepared(true),
            }, "Mark prepared")
            : null,
          h("button", {type: "button", class: "btn btn-small", disabled: audioBusy || !info.script.lines, onclick: runAndKeep(() => rewrite())},
            state.writing ? "Rewriting…" : "Rewrite script"),
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => (openWriterSettings ? openWriterSettings() : show("script")))}, "Writer settings"),
        ],
      }),
      stageRow({
        num: "2",
        title: "Cast Voices & Sound Effects",
        statusLabel: info.cast.ready ? "All ready" : !info.cast.voicesTotal ? "Assign a speaker" : `${missingCastTotal || Math.max(0, info.cast.voicesTotal - info.cast.voicesReady)} to make`,
        stateClass: info.cast.ready ? "ready" : "needs",
        detail: `${info.cast.voicesReady}/${info.cast.voicesTotal} voices (${cfg?.voice.engine}) · ${info.cast.soundsReady}/${info.cast.soundsTotal} SFX (${cfg?.sfx.engine}).`,
        actions: [
          missingCastTotal > 0 ? h("button", {
            type: "button", class: "btn btn-small btn-primary",
            disabled: audioBusy || !hasGpu,
            title: hasGpu ? "Generate all missing voices and sounds" : NO_GPU,
            onclick: runAndKeep(() => make("prepare")),
          }, `Make missing (${missingCastTotal})`) : null,
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => (openCastGeneratorSettings ? openCastGeneratorSettings("voice") : show("cast")))}, "Cast settings"),
        ],
      }),
      stageRow({
        num: "2B",
        title: "Background Music",
        statusLabel: info.music.ready
          ? (info.music.pending ? "Remix needed" : (info.music.enabled ? "Ready" : "Ready (Off)"))
          : (info.music.enabled ? "No track" : "Off"),
        stateClass: info.music.ready
          ? (info.music.pending ? "needs" : "ready")
          : (info.music.enabled ? "needs" : "idle"),
        detail: info.music.ready
          ? (info.music.pending
            ? `Model: ${cfg?.music.label} · ${info.music.enabled ? "Track changed" : "Music disabled"} — remix speech tracks to update the master audio.`
            : (info.music.enabled
              ? `Model: ${cfg?.music.label} · Volume ${cfg?.music.volume}% · Loops under the full timeline.`
              : `Track ready (${cfg?.music.label}) · Currently disabled. Enable Background music in Cast & sounds to include it in the mix.`))
          : (info.music.enabled
            ? `Enabled (${cfg?.music.label}) — generate a track on GPU, upload audio, or choose from library.`
            : `Disabled · Model: ${cfg?.music.label}. Enable Background music in Cast & sounds to generate, upload, or choose from library.`),
        actions: [
          info.music.enabled ? h("button", {
            type: "button", class: "btn btn-small",
            disabled: audioBusy || !hasGpu || !state.boot?.background_music,
            title: hasGpu ? "Generate background music track" : NO_GPU,
            onclick: runAndKeep(() => generateBackgroundMusic()),
          }, info.music.ready ? "Regenerate track" : "Generate track") : null,
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => openCastMusic())}, "Music settings"),
        ],
      }),
      stageRow({
        num: "3",
        title: `Speech Tracks & Mix (${info.speech.engineLabel})`,
        statusLabel: !info.speech.ready ? "Not spoken" : !info.mixReady ? "Mix outdated" : info.speech.flagged ? `${info.speech.flagged} flagged` : "Mix ready",
        stateClass: !info.mixReady ? "needs" : info.speech.flagged ? "warn" : "ready",
        detail: info.speech.ready
          ? `${clock(info.speech.duration)} · ${plural(info.speech.lines, "line")} · ${plural(info.speech.takes, "take")} · Word timing: ${info.speech.timedWords}/${info.speech.lines} · Preset: ${cfg?.tts.preset}.`
          : `Engine: ${info.speech.engineLabel} (${cfg?.tts.preset}) · Renders every dialogue line with its Cast voice and mixes sounds.`,
        actions: [
          h("button", {
            type: "button", class: `btn btn-small${info.speech.ready ? "" : " btn-primary"}`,
            disabled: audioBusy || !hasGpu,
            title: hasGpu ? "Speak and mix the project" : NO_GPU,
            onclick: runAndKeep(() => speak("generate")),
          }, info.speech.ready ? "Speak again" : "Speak"),
          info.speech.ready ? h("button", {
            type: "button", class: "btn btn-small",
            disabled: audioBusy,
            onclick: runAndKeep(() => speak("remix")),
          }, "Remix") : null,
          info.speech.ready && info.speech.timedWords < info.speech.lines ? h("button", {
            type: "button", class: "btn btn-small",
            disabled: audioBusy || !hasGpu,
            title: hasGpu ? "Align word-level timestamps for subtitles" : NO_GPU,
            onclick: runAndKeep(() => repairWords()),
          }, "Time words") : null,
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => (openSpeechSettings ? openSpeechSettings() : show("mix")))}, "TTS settings"),
        ],
      }),
      (() => {
        const sub = info.subtitles;
        const SubtitleKit = window.H3SubtitleKit;
        const bootVideo = state.boot?.video || {};
        const languages = Array.isArray(bootVideo.subtitle_languages) ? bootVideo.subtitle_languages : [];
        const translators = Array.isArray(bootVideo.subtitle_translators) ? bootVideo.subtitle_translators : [];
        const models = Array.isArray(bootVideo.subtitle_translation_models) ? bootVideo.subtitle_translation_models : [];
        const panelOpen = Boolean(state.genSubtitlesOpen);

        const row = stageRow({
          num: "3B",
          title: "Subtitles, Translation & LLM Refiner",
          statusLabel: !sub.ready
            ? "Waiting for speech"
            : sub.hasActive
              ? `Translated (${sub.activeLanguage})`
              : sub.wordAligned ? "Word-aligned" : "Needs word align",
          stateClass: !sub.ready ? "idle" : sub.hasActive ? "ready" : (sub.wordAligned ? "ready" : "needs"),
          detail: !sub.ready
            ? "Speak the project first to translate subtitles or refine phrasing with an LLM."
            : `${sub.hasActive ? `Active: ${sub.activeLanguage} (${sub.display}) · ` : "No translation yet · "}Word alignment: ${info.speech.timedWords}/${info.speech.lines} · Auto-split: ${sub.autoSplit ? "On" : "Off"}.`,
          actions: [
            sub.ready && !sub.wordAligned ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Run word-level alignment first for seamless split & karaoke" : NO_GPU,
              onclick: runAndKeep(() => repairWords()),
            }, "Time words") : null,
            sub.ready && api && SubtitleKit && languages.length ? h("button", {
              type: "button",
              class: `btn btn-small${sub.hasActive ? "" : " btn-primary"}`,
              "aria-expanded": String(panelOpen),
              onclick: () => {
                state.genSubtitlesOpen = !state.genSubtitlesOpen;
                render();
              },
            }, panelOpen ? "Hide Translate & Refine" : (sub.hasActive ? "Translate / Refine" : "Translate & Refine")) : null,
            sub.ready ? h("button", {
              type: "button", class: "btn btn-small",
              onclick: closeAnd(() => show("mix")),
            }, "Subtitle controls") : null,
          ],
        });

        if (panelOpen && sub.ready && api && SubtitleKit && languages.length) {
          const prefs = SubtitleKit.loadPrefs();
          let chosenLang = sub.activeLanguage || prefs.language || languages[0] || "English";
          let chosenTrans = SubtitleKit.resolveTranslator({translators, gpu: Boolean(state.boot?.gpu), saved: prefs.translator});
          let chosenModel = SubtitleKit.resolveModel({models, saved: prefs.model});
          let includeCtx = Boolean(prefs.includeContext);

          const langSelect = h("select", {
            class: "field",
            "aria-label": "Subtitle translation language",
            onchange: (e) => {
              chosenLang = e.target.value;
              SubtitleKit.savePref("language", chosenLang);
            },
          });
          SubtitleKit.populateLanguageSelect(langSelect, languages, chosenLang);

          const pickerHost = h("div");
          const mountPicker = () => {
            pickerHost.replaceChildren(SubtitleKit.renderTranslatorPicker({
              gpu: Boolean(state.boot?.gpu),
              translators,
              models,
              globalLlmSummary: bootVideo.global_llm_summary || "",
              translator: chosenTrans,
              model: chosenModel,
              includeContext: includeCtx,
              onChange: (next) => {
                chosenTrans = next.translator;
                chosenModel = next.model;
                includeCtx = next.includeContext;
                mountPicker();
              },
            }));
          };
          mountPicker();

          let withRefine = state.subtitleWithRefine !== false;
          let refineNote = state.subtitleRefineNote || "";
          const noteInput = h("input", {
            type: "text",
            class: "field",
            value: refineNote,
            placeholder: "Optional note (e.g. keep names in English)",
            "aria-label": "Optional translation & refine note",
            hidden: !withRefine,
            disabled: Boolean(state.subtitleTransBusy),
            oninput: (e) => {
              refineNote = e.target.value;
              state.subtitleRefineNote = refineNote;
            },
          });
          const goBtn = h("button", {
            type: "button",
            class: "btn primary sm",
            disabled: Boolean(state.subtitleTransBusy),
            onclick: async () => {
              state.subtitleTransBusy = true;
              state.subtitleTransStatus = withRefine
                ? `Translating, splitting & polishing (${chosenLang})…`
                : `Translating subtitles to ${chosenLang}…`;
              render();
              try {
                const body = {
                  ...SubtitleKit.buildTranslationOptions({
                    language: chosenLang,
                    translator: chosenTrans,
                    model: chosenModel,
                    includeContext: includeCtx,
                  }),
                  refine: withRefine,
                  allow_split: withRefine,
                  instruction: withRefine ? refineNote.trim() : "",
                };
                const updated = await api(
                  `/project/subtitles/translate?name=${encodeURIComponent(state.project.name)}`,
                  {method: "POST", body: JSON.stringify(body)},
                );
                const rr = updated?.refine_result;
                state.subtitleTransStatus = rr
                  ? `Done · ${chosenLang} (${rr.split_count ? `${rr.split_count} split, ` : ""}${rr.changed_count ?? 0} polished).`
                  : `Translated to ${chosenLang}.`;
                if (updated) onSubtitleUpdate?.(updated);
              } catch (err) {
                state.subtitleTransStatus = err?.message || "Translation failed.";
              } finally {
                state.subtitleTransBusy = false;
                render();
              }
            },
          }, state.subtitleTransBusy
            ? (withRefine ? "Translating & refining…" : "Translating…")
            : (withRefine ? "Translate & Refine" : "Translate subtitles"));

          const revertBtn = sub.canRevert ? h("button", {
            type: "button",
            class: "btn sm",
            disabled: Boolean(state.subtitleTransBusy),
            onclick: async () => {
              state.subtitleTransBusy = true;
              render();
              try {
                const updated = await api(
                  `/project/subtitles/refine?name=${encodeURIComponent(state.project.name)}`,
                  {method: "POST", body: JSON.stringify({language: sub.activeLanguage || "", revert: true})},
                );
                state.subtitleTransStatus = "Reverted to unrefined translation.";
                if (updated) onSubtitleUpdate?.(updated);
              } catch (err) {
                state.subtitleTransStatus = err?.message || "Revert failed.";
              } finally {
                state.subtitleTransBusy = false;
                render();
              }
            },
          }, "Revert") : null;

          const alignPill = sub.wordAligned
            ? h("span", {class: "h3-align-pill is-ready"}, "✓ Word-aligned")
            : h("span", {class: "h3-align-pill is-warn"}, "Run Time words first");

          const oneGoCol = h("div", {class: "stack tight"},
            h("div", {class: "row between gap-sm"},
              h("strong", {class: "small"}, "One-go Translate, Split & Polish"),
              alignPill),
            h("label", {class: "stack tight"},
              h("span", {class: "small muted"}, "Target language"),
              langSelect),
            pickerHost,
            h("label", {class: "check-row small h3-refiner-split-opt"},
              h("input", {
                type: "checkbox",
                checked: withRefine,
                disabled: Boolean(state.subtitleTransBusy),
                onchange: (e) => {
                  withRefine = e.target.checked;
                  state.subtitleWithRefine = withRefine;
                  noteInput.hidden = !withRefine;
                  goBtn.textContent = withRefine ? "Translate & Refine" : "Translate subtitles";
                },
              }),
              h("span", {}, "Split long lines & polish with LLM (keeps spoken words verbatim)")),
            noteInput,
            h("div", {class: "row gap-sm h3-refiner-actions"}, goBtn, revertBtn),
            state.subtitleTransStatus ? h("p", {class: "small muted h3-sub-status"}, state.subtitleTransStatus) : null);

          row.append(h("div", {class: "gen-subtitle-panel"}, oneGoCol));
        }
        return row;
      })(),
    ];

    if (info.visuals.available) {
      const stillSummary = info.visuals.planned
        ? `${info.visuals.drawn}/${info.visuals.planned} shots drawn (${info.visuals.preset || "Style"} · ${info.visuals.engineLabel})${info.visuals.motion + info.visuals.hybrid ? ` · ${info.visuals.motion} HyperFrame / ${info.visuals.hybrid} Hybrid` : ""}.`
        : "Plan shots from the script or timed mix, then draw still frames and portraits.";
      rows.push(
        stageRow({
          num: "4",
          title: "Shot Plan & Still Illustrations",
          statusLabel: !info.visuals.planned ? "No plan" : info.visuals.needsDraw ? `${info.visuals.needsDraw} to draw` : "All drawn",
          stateClass: !info.visuals.planned || info.visuals.needsDraw ? "needs" : "ready",
          detail: stillSummary,
          actions: [
            h("button", {
              type: "button", class: `btn btn-small${!info.visuals.planned ? " btn-primary" : ""}`,
              disabled: audioBusy,
              onclick: runAndKeep(() => planShots()),
            }, info.visuals.planned ? "Plan again" : "Plan shots"),
            info.visuals.planned && info.visuals.needsDraw ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy || !canDraw || (!info.speech.ready && !info.visuals.isApiEngine),
              title: canDraw ? "Draw missing or changed shots" : NO_GPU,
              onclick: runAndKeep(() => drawImages("missing")),
            }, `Draw ${info.visuals.needsDraw}`) : null,
            info.visuals.planned && !info.visuals.needsDraw ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy || !canDraw,
              title: canDraw ? "Redraw every shot from scratch" : NO_GPU,
              onclick: runAndKeep(() => drawImages("all")),
            }, "Redraw all") : null,
            h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => openDrawing())}, "Style & settings"),
          ],
        }),
        stageRow({
          num: "4B",
          title: "Depth Maps, Surface Normals & SAM 3.1 VFX",
          statusLabel: !info.vfx.drawnStills
            ? (info.visuals.motion ? "HyperFrame only" : "Waiting for stills")
            : info.vfx.ready
              ? `All ${info.vfx.drawnStills} ready`
              : info.vfx.depthReady < info.vfx.drawnStills
                ? `Depth ${info.vfx.depthReady}/${info.vfx.drawnStills}`
                : info.vfx.normalEnabled && info.vfx.normalReady < info.vfx.drawnStills
                  ? `Normals ${info.vfx.normalReady}/${info.vfx.drawnStills}`
                  : `SAM 3.1 ${info.vfx.segmented}/${info.vfx.drawnStills}`,
          stateClass: !info.vfx.drawnStills ? "idle" : (info.vfx.ready ? "ready" : "needs"),
          detail: info.vfx.drawnStills
            ? `Depth (${cfg?.depth.label}) ${info.vfx.depthReady}/${info.vfx.drawnStills} · Normals (${cfg?.normal.label}) ${info.vfx.normalEnabled ? `${info.vfx.normalReady}/${info.vfx.drawnStills}` : "Off"} · ${cfg?.segment.label} ${info.vfx.segmented}/${info.vfx.drawnStills}${info.visuals.motion ? ` · ${plural(info.visuals.motion, "HyperFrame shot")} excluded` : ""}${info.vfx.proposals ? ` · ${info.vfx.proposals} AI suggestions` : ""}.`
            : info.visuals.motion
              ? "Pure HyperFrame shots render procedurally and do not require depth maps, normals, or SAM 3.1 masks."
              : "Draw at least one still shot before generating depth maps, normals, or SAM 3.1 masks.",
          actions: [
            info.vfx.drawnStills && !info.vfx.ready ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Generate missing depth maps, enabled normals and SAM 3.1 masks" : NO_GPU,
              onclick: runAndKeep(() => generateAllVfx()),
            }, "Generate All") : null,
            info.vfx.drawnStills && info.vfx.depthReady < info.vfx.drawnStills ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Estimate depth maps for all drawn still shots" : NO_GPU,
              onclick: runAndKeep(() => generateDepth()),
            }, "Generate Depth") : null,
            info.vfx.drawnStills && info.vfx.normalEnabled && info.vfx.normalReady < info.vfx.drawnStills ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Estimate MoGe-3 surface normals for all drawn still shots" : NO_GPU,
              onclick: runAndKeep(() => generateNormal()),
            }, "Generate Normals") : null,
            info.vfx.drawnStills > info.vfx.segmented ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Segment still shots without SAM 3.1 masks, keeping existing masks" : NO_GPU,
              onclick: runAndKeep(() => generateSegments()),
            }, `Generate SAM 3.1 Masks (${info.vfx.drawnStills - info.vfx.segmented})`) : null,
            info.vfx.drawnStills ? h("button", {
              type: "button", class: "btn btn-small",
              onclick: closeAnd(() => openEffectsPass()),
            }, "VFX Studio") : null,
          ],
        }),
        stageRow({
          num: "4C",
          title: "2.5D Depth Layers",
          statusLabel: !info.vfx.layersTotal
            ? "Waiting for depth"
            : info.vfx.layersOutdated > 0
              ? `${info.vfx.layersOutdated} outdated`
              : info.vfx.layersMissing > 0
                ? `${info.vfx.layersMissing} missing`
                : info.vfx.layersReady > 0
                  ? `All ${info.vfx.layersReady} ready`
                  : "Waiting for depth",
          stateClass: !info.vfx.layersTotal
            ? "idle"
            : info.vfx.layersOutdated > 0
              ? "warn"
              : info.vfx.layersMissing > 0
                ? "needs"
                : info.vfx.layersReady > 0
                  ? "ready"
                  : "idle",
          detail: info.vfx.layersTotal
            ? `Clean layered RGBA + smooth depth packs (zero POM zippers, works on CPU & GPU): ${info.vfx.layersReady} ready`
              + `${info.vfx.layersOutdated ? ` · ${info.vfx.layersOutdated} outdated${info.vfx.layersOutdatedReasons?.length ? ` (${info.vfx.layersOutdatedReasons.join(", ")})` : ""}` : ""}`
              + `${info.vfx.layersMissing ? ` · ${info.vfx.layersMissing} missing` : ""}.`
            : "Builds 2–3 cliff-free premultiplied RGBA layers from Depth Pro 2 + SAM 3.1 (zero GPU required). Estimate depth maps first.",
          actions: [
            info.vfx.layersOutdated > 0 && info.vfx.layersMissing > 0 && generateLayers ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy,
              title: "Build missing and refresh outdated 2.5D depth layers",
              onclick: runAndKeep(() => generateLayers("missing_and_outdated")),
            }, `Build & refresh (${info.vfx.layersMissing + info.vfx.layersOutdated})`) : null,
            info.vfx.layersOutdated > 0 && generateLayers ? h("button", {
              type: "button", class: info.vfx.layersMissing > 0 ? "btn btn-small" : "btn btn-small btn-primary",
              disabled: audioBusy,
              title: "Rebuild only outdated 2.5D depth layers (e.g. after SAM 3.1 refinement)",
              onclick: runAndKeep(() => generateLayers("outdated")),
            }, `Refresh outdated (${info.vfx.layersOutdated})`) : null,
            info.vfx.layersOutdated === 0 && info.vfx.layersMissing > 0 && generateLayers ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy,
              title: "Build clean 2.5D depth layers for stills with depth",
              onclick: runAndKeep(() => generateLayers("missing")),
            }, `Build depth layers (${info.vfx.layersMissing})`) : null,
            info.vfx.layersOutdated === 0 && info.vfx.layersMissing === 0 && info.vfx.layersReady > 0 && generateLayers ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy,
              title: "Rebuild all 2.5D depth layers",
              onclick: runAndKeep(() => generateLayers("all")),
            }, "Rebuild all") : null,
          ],
        }),
        stageRow({
          num: "5",
          title: "Video & 3D Object Slots · Final Render",
          statusLabel: (info.videoSlots.planned + info.model3dSlots.planned)
            ? `${info.videoSlots.planned + info.model3dSlots.planned} slots pending`
            : !info.mixReady ? "Waiting for mix" : !info.canRender ? "Waiting for visuals"
            : info.exportInfo.current ? "Media up to date" : "Ready to render",
          stateClass: info.canRender && info.exportInfo.current ? "ready" : "needs",
          detail: `${info.videoSlots.enabled ? `${info.videoSlots.ready}/${info.videoSlots.enabled} shot video slots filled. ` : "No shot video slots enabled. "}${info.model3dSlots.enabled ? `${info.model3dSlots.ready}/${info.model3dSlots.enabled} 3D object slots filled. ` : ""}${info.exportInfo.hasLatest ? (info.exportInfo.current ? `Latest ${info.exportInfo.resolution} video in Media is up to date.` : "Project changed since last Media render.") : `Render final ${info.exportInfo.resolution} video to Media or export MP4 in browser.`}`,
          actions: [
            info.videoSlots.planned > 0 ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Generate all missing shot video slots with MiniMax H3" : NO_GPU,
              onclick: runAndKeep(() => generateVideos("missing")),
            }, `Generate ${plural(info.videoSlots.planned, "video")}`) : null,
            info.model3dSlots.planned > 0 && generateModels3d ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Generate clean-background images and 3D GLBs for all planned 3D object slots" : NO_GPU,
              onclick: runAndKeep(() => generateModels3d("missing")),
            }, `Generate ${plural(info.model3dSlots.planned, "3D object")}`) : null,
            info.canRender ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy,
              onclick: runAndKeep(() => saveVideoToMedia(effectsEnabled(project.video, window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches))),
            }, info.exportInfo.current ? "Re-render to Media" : "Save to Media") : null,
            h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => show("timeline"))}, "Open Timeline"),
          ],
        }),
      );
    }

    body.replaceChildren(...[
      ...banners, checklist,
      overviewCards,
      settingsSection,
      h("div", {class: "gen-stages-list"}, ...rows),
      h("div", {class: "gen-center-foot"},
        h("div", {class: "gen-foot-left"},
          h("button", {
            type: "button", class: "btn btn-small btn-primary",
            disabled: anyRun || !hasGpu,
            title: hasGpu ? "Auto-produce script, missing cast, and speech" : NO_GPU,
            onclick: runAndKeep(() => startAuto()),
          }, "Auto-produce project"),
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => openBatch())}, "Batch produce…")),
        h("button", {type: "button", class: "btn btn-small", onclick: () => dialog.close()}, "Done")),
    ].filter(Boolean));
    if (checklist && offset) checklist.querySelector(".ss-results").scrollTop = offset;
  }

  function open() {
    const dialog = $("gen-center-dialog");
    if (!dialog) return;
    if (!dialog.open) dialog.showModal();
    renderDialog();
  }

  function render() {
    renderTrigger();
    renderDialog();
  }

  function bind() {
    $("gen-center-open")?.addEventListener("click", open);
    $("gen-center-close")?.addEventListener("click", () => $("gen-center-dialog")?.close());
  }

  return {bind, open, render, summary};
}
