import {createSaves} from "./saves.js";
import {StaleResponse} from "./transport.js";

const FULL_VIDEO_FIELDS = new Set(["video_engine", "video_depth_model", "video_normal_model", "video_limit"]);

function applyVideoPatch(video, patch) {
  if (!video || !patch) return false;
  const {row_statuses: rowStatuses, counts, portrait_current: portraitCurrent, depth_style: depthStyle, ...fields} = patch;
  Object.assign(video, fields);
  if (Array.isArray(rowStatuses) && video.plan?.rows && rowStatuses.length === video.plan.rows.length) {
    for (let i = 0; i < rowStatuses.length; i++) video.plan.rows[i].status = rowStatuses[i];
    if (counts) video.plan.counts = counts;
  }
  if (portraitCurrent && video.plan?.subjects) {
    for (const subject of video.plan.subjects) {
      if (Object.hasOwn(portraitCurrent, subject.key)) {
        subject.portrait_current = portraitCurrent[subject.key];
      }
    }
  }
  if (depthStyle && video.stills?.shots) {
    for (const shot of video.stills.shots) {
      const meta = shot.depth_meta;
      if (!meta) continue;
      if (depthStyle.flat) {
        meta.depth_strength = 0;
        meta.parallax_scale = 0;
      } else {
        const auto = typeof meta.auto_strength === "number" ? meta.auto_strength : 1;
        meta.depth_strength = Math.round(Math.min(1, Math.max(0, auto)) * 1000) / 1000;
        meta.parallax_scale = depthStyle.parallax_scale;
      }
    }
  }
  return true;
}

// Reconcile server snapshots with edits still owned by this browser.
export function createProjects({state, api, named, scope, renderSaveState, renderHeader, renderSteps, renderSettings, renderScript, queueEstimate, renderVideo, renderActions, renderPlayer, sync, castAnswered, musicSaved, toast}) {
  // All saves share project ownership and a real completion barrier.
  const saves = createSaves({
    send: (name, key, body) => {
      const [area, kind, slot] = key.split(":");
      let path = area === "slot" ? `/project/slot?kind=${kind}&slot=${slot}` : `/project/${area}`;
      if (area === "plan") {
        const current = state.project?.video?.plan?.rows?.[body.body.index];
        if (body.shotId && current?.shot_id !== body.shotId) {
          throw new Error("Shot order changed. Review the plan before applying this edit.");
        }
        path = kind === "shot" ? "/project/video/shot" : "/project/video/subject";
        body = body.body;
      }
      if (area === "video" && Object.keys(body).every((field) => !FULL_VIDEO_FIELDS.has(field))) {
        path = "/project/video?patch=1";
      }
      return api(named(path, name), {method: "PATCH", body, unscoped: true});
    },
    changed: (name) => {
      state.recovery?.capture(name, saves.edits(name));
      if (state.project?.name !== name) return;
      state.saving = saves.status(name);
      renderSaveState();
    },
    saved: (name, key, project) => {
      if (state.project?.name !== name) return;
      if (key.startsWith("plan:")) {
        state.project.video = project.video;
        if (!Object.keys(saves.edits(name)).some(k => k.startsWith("plan:"))) {
          renderVideo(); renderSteps(); renderActions(); renderPlayer(); sync();
        }
        return;
      }
      const isVideoPatch = key === "video" && Boolean(project?.video_patch);
      const prevVideo = isVideoPatch ? {
        subtitles: state.project.video?.subtitles,
        subtitle_size: state.project.video?.subtitle_size,
        subtitle_style: state.project.video?.subtitle_style,
        avatar_size: state.project.video?.avatar_size,
        avatar_hold: state.project.video?.avatar_hold,
        dialogue_opacity: state.project.video?.dialogue_opacity,
        effects_enabled: state.project.video?.effects_enabled,
        effects_override_reduced_motion: state.project.video?.effects_override_reduced_motion,
        export_resolution: state.project.video?.export_resolution,
        orientation: state.project.video?.orientation,
      } : null;
      reconcile(project);
      if (isVideoPatch) {
        renderSteps();
        renderVideo({patch: true});
        renderActions();
        const nextVideo = state.project.video;
        const playerControlsChanged = prevVideo && (
          prevVideo.subtitles !== nextVideo?.subtitles
          || prevVideo.subtitle_size !== nextVideo?.subtitle_size
          || prevVideo.subtitle_style !== nextVideo?.subtitle_style
          || prevVideo.avatar_hold !== nextVideo?.avatar_hold
          || prevVideo.avatar_size !== nextVideo?.avatar_size
          || prevVideo.dialogue_opacity !== nextVideo?.dialogue_opacity
          || prevVideo.effects_enabled !== nextVideo?.effects_enabled
          || prevVideo.effects_override_reduced_motion !== nextVideo?.effects_override_reduced_motion
          || prevVideo.export_resolution !== nextVideo?.export_resolution
          || (!nextVideo?.stills && prevVideo.orientation !== nextVideo?.orientation)
        );
        if (playerControlsChanged) renderPlayer();
        sync();
        return;
      }
      renderHeader(); renderSteps(); renderSettings();
      if (key === "script") { renderScript(); queueEstimate(); }
      // The video settings choose the plan shown, so the action bar follows them too.
      if (key === "video") { renderVideo(); renderActions(); renderPlayer(); sync(); }
      if (key === "music") musicSaved();
      if (key.startsWith("slot:")) castAnswered(project);
    },
    failed: (name, error) => { if (state.project?.name === name) toast(`Not saved: ${error.message}`); },
  });

  function reconcile(project) {
    if (!project || project.name !== state.project?.name) return false;
    if (project.video_patch && state.project.video) {
      applyVideoPatch(state.project.video, project.video_patch);
    } else {
      Object.assign(state.project, {...project, run: state.project.run});
    }
    for (const [key, body] of Object.entries(saves.edits(project.name))) {
      if (key === "script") {
        for (const [field, value] of Object.entries(body)) {
          if (field in state.project.script.writer) state.project.script.writer[field] = value;
          else state.project.script[field] = value;
        }
      } else if (key === "settings") Object.assign(state.project.settings, body);
      else if (key === "music") Object.assign(state.project.music_settings, body);
      else if (key === "video" && state.project.video) {
        const names = {video_engine: "engine", video_depth_model: "depth_model", video_normal_model: "normal_model",
          video_style: "style", video_limit: "limit", video_orientation: "orientation",
          video_export_resolution: "export_resolution", video_continuity: "continuity",
          video_subtitles: "subtitles", video_subtitle_size: "subtitle_size",
          video_subtitle_style: "subtitle_style", video_avatar_size: "avatar_size",
          video_avatar_hold: "avatar_hold",
          video_dialogue_opacity: "dialogue_opacity",
          video_effects: "effects_enabled", video_effects_override_reduced_motion: "effects_override_reduced_motion",
          video_story_profile: "story_profile", video_planned_policy: "planned_video_policy"};
        for (const [field, value] of Object.entries(body)) {
          if (names[field]) state.project.video[names[field]] = value;
        }
      } else if (key.startsWith("slot:")) {
        const [, kind, index] = key.split(":");
        const list = kind === "voice" ? state.project.speakers : state.project.sounds;
        const slot = list.find((item) => item.slot === Number(index));
        if (slot) Object.assign(slot, body);
      }
    }
    return true;
  }

  function saveSettings(values) {
    const name = state.project.name;
    saves.queue(name, "settings", values, 0);
    return saves.flush(name).catch(() => {});
  }

  async function flushEdits() {
    if (!state.project) return;
    const before = scope(), name = state.project.name;
    await saves.flush(name);
    if (before !== scope()) throw new StaleResponse("The project changed while saving.");
  }

  return {saves, reconcile, saveSettings, flushEdits};
}
