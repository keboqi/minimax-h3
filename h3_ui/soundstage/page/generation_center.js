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
  preview: "Drawing style previews",
  depth: "Estimating depth maps",
  normal: "Estimating surface normals",
  segment_effects: "Segmenting shots (SAM 3.1)",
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
      activeJob: null,
      pendingCount: 0,
      stagesDone: 0,
      stagesTotal: 5,
      script: {lines: 0, ready: false, prepared: false, unknownSpeakers: 0},
      cast: {voicesReady: 0, voicesTotal: 0, soundsReady: 0, soundsTotal: 0, missingVoices: 0, missingSounds: 0, ready: false},
      music: {enabled: false, ready: false, pending: false},
      speech: {ready: false, duration: 0, lines: 0, takes: 0, flagged: 0, timedWords: 0, engine: "drama3", engineLabel: "Drama 3"},
      visuals: {available: false, planned: 0, drawn: 0, needsDraw: 0, motion: 0, hybrid: 0, engine: "", engineLabel: "", isApiEngine: false, preset: "", ready: false},
      vfx: {drawnStills: 0, depthReady: 0, normalReady: 0, normalEnabled: true, segmented: 0, proposals: 0, ready: false},
      videoSlots: {enabled: 0, ready: 0, planned: 0},
      exportInfo: {hasLatest: false, current: false, resolution: "720p"},
    };
  }

  const speakers = project.speakers || [];
  const cast = project.cast || speakers;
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
  const normalModel = video.normal_model || boot?.video?.default_normal_model || "moge3-vitg";
  const normalEnabled = normalModel !== "off";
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
  const vfxReady = drawnStills > 0 && depthReady >= drawnStills && (!normalEnabled || normalReady >= drawnStills);

  const enabledSlots = rows.filter((r) => Boolean(r.video?.enabled));
  const readySlots = enabledSlots.filter((r) => r.video?.state === "ready" && Boolean(r.video_url));
  const plannedSlots = enabledSlots.length - readySlots.length;

  const hasLatest = Boolean(video.latest);
  const exportCurrent = Boolean(video.latest?.current);
  const exportResolution = video.export_resolution || "720p";

  // Active job across all pipelines
  let activeJob = null;
  if (runs.writing) {
    activeJob = {kind: "writing", label: "Rewriting script…", detail: "The writer is updating the script and cast.", canInterrupt: false};
  } else if (runs.run?.active) {
    const label = runs.run.auto
      ? `Auto · ${AUTO_STAGE_LABELS[runs.run.stage] || "Working"}`
      : runs.run.task === "words" ? "Timing words…"
      : (runs.run.task === "music" || runs.run.stage === "music") ? "Generating music…"
      : "Speaking mix…";
    activeJob = {kind: "run", label, detail: runs.run.status || "Running…", canInterrupt: true};
  } else if (runs.castRun?.active) {
    activeJob = {kind: "cast", label: "Generating cast assets…", detail: runs.castRun.status || "Running…", canInterrupt: true};
  } else if (runs.videoRun?.active) {
    const label = VIDEO_KIND_LABELS[runs.videoRun.kind] || "Generating visuals…";
    activeJob = {kind: "video", label: `${label}…`, detail: runs.videoRun.status || "Running…", canInterrupt: true};
  }

  const scriptReady = Number(project.lines || 0) > 0;
  const speechReady = Boolean(result);
  const visualsReady = videoAvailable && rows.length > 0 && needsDraw === 0;

  let pendingCount = 0;
  if (!scriptReady) pendingCount += 1;
  pendingCount += (speakers.length - voicesReady) + missingSounds;
  if (musicEnabled && !musicReady) pendingCount += 1;
  if (!speechReady) pendingCount += 1;
  if (videoAvailable) {
    pendingCount += needsDraw;
    pendingCount += plannedSlots;
  }

  const stagesTotal = videoAvailable ? 5 : 4;
  let stagesDone = 0;
  if (scriptReady) stagesDone += 1;
  if (cast.length > 0 && cast.every((s) => s.ready) && soundsReady === sounds.length) stagesDone += 1;
  if (speechReady) stagesDone += 1;
  if (videoAvailable) {
    if (visualsReady) stagesDone += 1;
    if (speechReady && (visualsReady || hasLatest)) stagesDone += 1;
  } else if (speechReady) {
    stagesDone += 1;
  }

  return {
    activeJob,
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
      ready: visualsReady,
    },
    vfx: {
      drawnStills,
      depthReady,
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
    },
    exportInfo: {
      hasLatest,
      current: exportCurrent,
      resolution: exportResolution,
    },
  };
}

export function createGenerationCenter({
  state, $, h, clock,
  isRunning, castRunning, videoRunning,
  rewrite, make, generateBackgroundMusic, speak, repairWords,
  planShots, drawImages, generateDepth, generateNormal, generateVideos, saveVideoToMedia,
  openDrawing, openEffectsPass, startAuto, openBatch,
  interruptRun, interruptCast, interruptVideo,
  show, openCastMusic, NO_GPU,
}) {
  function summary() {
    return computeGenerationOverview(state.project, state.boot, {
      writing: state.writing,
      run: state.run,
      castRun: state.castRun,
      videoRun: state.videoRun,
    });
  }

  function interruptActive() {
    if (state.run?.active) return interruptRun();
    if (state.castRun?.active) return interruptCast();
    if (state.videoRun?.active) return interruptVideo();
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
        badgeEl.textContent = "Live";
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
          badgeEl.textContent = "All ready";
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

    const activeBanner = info.activeJob ? h("div", {class: "gen-active-banner", role: "status"},
      h("span", {class: "auto-dot", "aria-hidden": "true"}),
      h("div", {class: "gen-active-text"},
        h("strong", {}, info.activeJob.label),
        h("span", {class: "small"}, info.activeJob.detail)),
      info.activeJob.canInterrupt ? h("button", {type: "button", class: "btn btn-small danger", onclick: interruptActive}, "Interrupt") : null) : null;

    const overviewCards = h("div", {class: "gen-overview-grid"},
      h("button", {type: "button", class: `gen-tile is-${info.script.ready ? "ready" : "needs"}`, onclick: closeAnd(() => show("script"))},
        h("span", {class: "gen-tile-step"}, "1 · Script"),
        h("strong", {class: "num"}, info.script.lines ? plural(info.script.lines, "line") : "Empty"),
        h("span", {class: "muted small"}, info.script.prepared ? "Prepared by writer" : "Manual / draft")),
      h("button", {type: "button", class: `gen-tile is-${info.cast.ready ? "ready" : "needs"}`, onclick: closeAnd(() => show("cast"))},
        h("span", {class: "gen-tile-step"}, "2 · Cast & sounds"),
        h("strong", {class: "num"}, `${info.cast.voicesReady}/${info.cast.voicesTotal} voices`),
        h("span", {class: "muted small"}, `${info.cast.soundsReady}/${info.cast.soundsTotal} sounds${info.music.enabled ? (info.music.ready ? " · BGM ✓" : " · BGM pending") : ""}`)),
      h("button", {type: "button", class: `gen-tile is-${info.speech.ready ? (info.speech.flagged ? "warn" : "ready") : "needs"}`, onclick: closeAnd(() => show("mix"))},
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
      h("button", {type: "button", class: `gen-tile is-${info.speech.ready ? "ready" : "idle"}`, onclick: closeAnd(() => show("timeline"))},
        h("span", {class: "gen-tile-step"}, "5 · Timeline"),
        h("strong", {class: "num"}, info.speech.ready ? "Master view" : "Waiting"),
        h("span", {class: "muted small"}, info.exportInfo.hasLatest
          ? (info.exportInfo.current ? `Media export up to date (${info.exportInfo.resolution})` : "Media export outdated")
          : "Full multi-track scrub & export")));

    const missingCastTotal = info.cast.missingVoices + info.cast.missingSounds;
    const rows = [
      stageRow({
        num: "1",
        title: "Script & Rewrite",
        statusLabel: info.script.ready ? (info.script.prepared ? "Prepared" : "Draft") : "Empty",
        stateClass: info.script.ready ? "ready" : "needs",
        detail: info.script.lines
          ? `${plural(info.script.lines, "line")} in script. Built-in writer formats speakers, delivery cues, and sound tags.`
          : "Write or paste text in Script, or let the built-in writer structure it.",
        actions: [
          h("button", {type: "button", class: "btn btn-small", disabled: audioBusy || !info.script.lines, onclick: runAndKeep(() => rewrite())},
            state.writing ? "Rewriting…" : "Rewrite script"),
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => show("script"))}, "Open Script"),
        ],
      }),
      stageRow({
        num: "2",
        title: "Cast Voices & Sound Effects",
        statusLabel: info.cast.ready ? "All ready" : `${missingCastTotal || Math.max(0, info.cast.voicesTotal - info.cast.voicesReady)} to make`,
        stateClass: info.cast.ready ? "ready" : "needs",
        detail: `${info.cast.voicesReady}/${info.cast.voicesTotal} voices ready · ${info.cast.soundsReady}/${info.cast.soundsTotal} sound clips ready.`,
        actions: [
          missingCastTotal > 0 ? h("button", {
            type: "button", class: "btn btn-small btn-primary",
            disabled: audioBusy || !hasGpu,
            title: hasGpu ? "Generate all missing voices and sounds" : NO_GPU,
            onclick: runAndKeep(() => make("prepare")),
          }, `Make missing (${missingCastTotal})`) : null,
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => show("cast"))}, "Open Cast"),
        ],
      }),
      stageRow({
        num: "2B",
        title: "Background Music Score",
        statusLabel: !info.music.enabled ? "Off" : info.music.ready ? (info.music.pending ? "Remix needed" : "Ready") : "No track",
        stateClass: !info.music.enabled ? "idle" : (info.music.ready && !info.music.pending ? "ready" : "needs"),
        detail: !info.music.enabled
          ? "Score disabled. Enable Background music in Cast & sounds to generate, upload, or choose from library."
          : info.music.ready
            ? (info.music.pending ? "Track changed — remix speech tracks to bake into the master audio." : "Background score ready and mixed under the full timeline.")
            : "Score enabled — generate a track on GPU, upload audio, or choose from library.",
        actions: [
          info.music.enabled ? h("button", {
            type: "button", class: "btn btn-small",
            disabled: audioBusy || !hasGpu || !state.boot?.background_music,
            title: hasGpu ? "Generate background score track" : NO_GPU,
            onclick: runAndKeep(() => generateBackgroundMusic()),
          }, info.music.ready ? "Regenerate score" : "Generate score") : null,
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => openCastMusic())}, "Music settings"),
        ],
      }),
      stageRow({
        num: "3",
        title: `Speech Tracks & Mix (${info.speech.engineLabel})`,
        statusLabel: !info.speech.ready ? "Not spoken" : info.speech.flagged ? `${info.speech.flagged} flagged` : "Mix ready",
        stateClass: !info.speech.ready ? "needs" : info.speech.flagged ? "warn" : "ready",
        detail: info.speech.ready
          ? `${clock(info.speech.duration)} · ${plural(info.speech.lines, "line")} · ${plural(info.speech.takes, "take")} · Word timing: ${info.speech.timedWords}/${info.speech.lines}.`
          : "Renders every dialogue line with its Cast voice and mixes sound beds, cues, and music.",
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
          h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => show("mix"))}, "Speech tracks"),
        ],
      }),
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
                : `Normals ${info.vfx.normalReady}/${info.vfx.drawnStills}`,
          stateClass: !info.vfx.drawnStills ? "idle" : (info.vfx.ready ? "ready" : "needs"),
          detail: info.vfx.drawnStills
            ? `Depth ${info.vfx.depthReady}/${info.vfx.drawnStills} · Surface normals ${info.vfx.normalEnabled ? `${info.vfx.normalReady}/${info.vfx.drawnStills}` : "Off"} · SAM 3.1 segments ${info.vfx.segmented}/${info.vfx.drawnStills}${info.visuals.motion ? ` · ${plural(info.visuals.motion, "HyperFrame shot")} excluded` : ""}${info.vfx.proposals ? ` · ${info.vfx.proposals} AI suggestions` : ""}.`
            : info.visuals.motion
              ? "Pure HyperFrame shots render procedurally and do not require depth maps, normals, or SAM 3.1 masks."
              : "Draw at least one still shot before generating depth maps, normals, or SAM 3.1 masks.",
          actions: [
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
            info.vfx.drawnStills ? h("button", {
              type: "button", class: "btn btn-small",
              onclick: closeAnd(() => openEffectsPass()),
            }, "VFX Studio") : null,
          ],
        }),
        stageRow({
          num: "5",
          title: "MiniMax H3 Video Slots & Final Render",
          statusLabel: !info.videoSlots.enabled
            ? (info.exportInfo.current ? "Export ready" : "Ready to export")
            : (info.videoSlots.planned ? `${info.videoSlots.planned} slots pending` : `${info.videoSlots.ready}/${info.videoSlots.enabled} videos`),
          stateClass: info.videoSlots.planned ? "needs" : (info.exportInfo.current ? "ready" : "idle"),
          detail: `${info.videoSlots.enabled ? `${info.videoSlots.ready}/${info.videoSlots.enabled} shot video slots filled. ` : "No shot video slots enabled. "}${info.exportInfo.hasLatest ? (info.exportInfo.current ? `Latest ${info.exportInfo.resolution} video in Media is up to date.` : "Project changed since last Media render.") : `Render final ${info.exportInfo.resolution} video to Media or export MP4 in browser.`}`,
          actions: [
            info.videoSlots.planned > 0 ? h("button", {
              type: "button", class: "btn btn-small btn-primary",
              disabled: audioBusy || !hasGpu,
              title: hasGpu ? "Generate all missing shot video slots with MiniMax H3" : NO_GPU,
              onclick: runAndKeep(() => generateVideos("missing")),
            }, `Generate ${plural(info.videoSlots.planned, "video")}`) : null,
            info.speech.ready && (info.vfx.drawnStills > 0 || info.visuals.motion > 0) ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: audioBusy,
              onclick: runAndKeep(() => saveVideoToMedia(effectsEnabled(project.video, window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches))),
            }, info.exportInfo.current ? "Re-render to Media" : "Save to Media") : null,
            h("button", {type: "button", class: "btn btn-small", onclick: closeAnd(() => show("timeline"))}, "Open Timeline"),
          ],
        }),
      );
    }

    body.replaceChildren(
      activeBanner,
      overviewCards,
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
    );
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
