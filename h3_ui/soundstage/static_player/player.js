import {stageLayers, stageTimeline, stageFrame, showStageStills, paintStage, activeSpeech} from "./stage.js";
import {effectsEnabled, effectTrack, lastAtOrBefore, preloadShotAssets, prepareStageEffects} from "./effects.js";
import {
  avatarHoldControl, DEFAULT_AVATAR_SIZE, DEFAULT_DIALOGUE_OPACITY, DEFAULT_DIALOGUE_STYLE,
  DIALOGUE_STYLE_OPTIONS, dialogueRoster, resolveDialogueFrame, styleUsesAvatars,
} from "./dialogue_stage.js";
import {buildTranslatedLines, createUnifiedSubtitleRenderer} from "./subtitle_renderer.js";
import {bindFullscreen} from "./fullscreen.js";
import {
  CURSOR_LIGHT_TYPES, DEFAULT_CURSOR_LIGHT_STRENGTH, DEFAULT_CURSOR_LIGHT_TYPE,
  createStageInteractor, formatDepthLabel,
} from "./stage_interact.js";

const $ = (selector) => document.querySelector(selector);
const player = $("#player");
const playerHead = $("#player-head");
const playerDeck = $("#player-deck");
const videoArea = $("#video-area");
const stage = $("#stage");
const stillsBox = $("#stills");
const audio = $("audio");
const playBtn = $("#play");
const toggle = $("#toggle");
const rateBtn = $("#player-rate");
const muteBtn = $("#mute");
const volumeRange = $("#volume");
const clockEl = $("#clock");
const overlay = $("#dialogue");
const statusEl = $("#status");
const compactScrubEl = $("#compact-scrub");
const timelineWrapEl = $("#timeline-wrap");
const resizerEl = $("#stage-resizer");
const ctx = overlay.getContext("2d");

const RATES = [1, 1.25, 1.5, 0.85];
const SUBTITLE_SIZE_BOUNDS = [70, 160, 15];
const ICON_PLAY = "M7 4v16l13-8z";
const ICON_PAUSE = "M6 4h4v16H6zM14 4h4v16h-4z";

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (key === "style" && typeof value === "object") {
      for (const [prop, val] of Object.entries(value)) {
        if (val != null) el.style.setProperty(prop, String(val));
      }
    } else if (key.startsWith("on") && typeof value === "function") {
      el[key] = value;
    } else if (key === "checked" || key === "disabled" || key === "hidden" || key === "selected") {
      el[key] = Boolean(value);
    } else {
      el.setAttribute(key, value === true ? "" : String(value));
    }
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    el.append(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
  }
  return el;
}

function clock(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function rows(spans) {
  const ends = [];
  const placed = spans.map(() => 0);
  [...spans.keys()].sort((a, b) => spans[a].start - spans[b].start).forEach((index) => {
    const {start, end} = spans[index];
    let row = ends.findIndex((last) => last <= start + 0.01);
    if (row < 0) { row = ends.length; ends.push(end); } else { ends[row] = end; }
    placed[index] = row;
  });
  return {placed, count: Math.max(ends.length, 1)};
}

function maskCssUrl(url) {
  return url ? `url("${String(url).replace(/["\\]/g, "\\$&")}")` : "";
}

function fail(error) {
  statusEl.hidden = false;
  statusEl.textContent = typeof error === "string" ? error : (error?.message || "Could not play this presentation.");
}

async function get(path) {
  const res = await fetch(path);
  if (!res.ok) throw Error("Could not load " + path);
  return res;
}

// Ordinary assets keep their native streaming URLs. Large files are split
// for static hosts, and shared by all shots that reference the same clip.
async function mediaUrl(path, part) {
  if (part) {
    const blobs = [];
    for (const file of part.files) {
      blobs.push(await (await get(file)).blob());
    }
    return URL.createObjectURL(new Blob(blobs, {type: part.type}));
  }
  return URL.createObjectURL(await (await get(path)).blob());
}

async function restoreParts(scene) {
  for (const [path, part] of Object.entries(scene.parts || {})) {
    if (path === scene.audio || scene.shots.some((shot) => shot.video_url === path)) continue;
    statusEl.textContent = "Loading images…";
    const url = await mediaUrl(path, part);
    for (const shot of scene.shots) {
      for (const key of ["url", "video_url", "depth_url", "normal_url"]) {
        if (shot[key] === path) shot[key] = url;
      }
      for (const layer of shot.effect_layers || []) {
        if (layer.mask_url === path) layer.mask_url = url;
        if (layer.mask_urls) layer.mask_urls = layer.mask_urls.map((src) => (src === path ? url : src));
      }
      for (const region of shot.regions || []) if (region.url === path) region.url = url;
    }
  }
}

async function probeRanges(path) {
  if (!path) return false;
  try {
    const res = await fetch(path, {headers: {Range: "bytes=0-0"}});
    const supported = res.status === 206;
    await res.body?.cancel();
    return supported;
  } catch {
    return false;
  }
}

function withBaseHref(html) {
  if (/<base\b/i.test(html)) return html;
  const baseTag = `<base href="${new URL(".", location.href).href.replace(/"/g, "&quot;")}">`;
  return /<head[^>]*>/i.test(html)
    ? html.replace(/<head[^>]*>/i, (m) => `${m}${baseTag}`)
    : `${baseTag}${html}`;
}

// Chrome cannot seek on hosts that ignore Range. Reuse a full response for the
// soundtrack, but never wait for video clips or avatar textures to enable Play.
async function soundtrack(scene) {
  const part = scene.parts?.[scene.audio];
  if (part) {
    const url = await mediaUrl(scene.audio, part);
    const unsplitClip = scene.shots?.find((s) => s.video_url && !scene.parts?.[s.video_url])?.video_url;
    return {url, ranges: await probeRanges(unsplitClip)};
  }
  const res = await fetch(scene.audio, {headers: {Range: "bytes=0-0"}});
  if (res.status === 206) {
    await res.body?.cancel();
    return {url: scene.audio, ranges: true};
  }
  if (!res.ok) throw Error("Could not load the soundtrack.");
  const total = Number(res.headers.get("Content-Length"));
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  let percent = -1;
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    const next = Math.min(100, Math.floor((loaded * 100) / total));
    if (total && next !== percent) {
      percent = next;
      statusEl.textContent = "Loading soundtrack… " + percent + "%";
    }
  }
  const blob = new Blob(chunks, {type: res.headers.get("Content-Type") || "audio/mpeg"});
  return {url: URL.createObjectURL(blob), ranges: false};
}

function clipLoader(shots, parts, schedule) {
  const clips = new Map();
  const pending = new Set();
  return (shot, ranges) => {
    const path = shot?.video_url;
    if (!path || path.startsWith("blob:") || (ranges && !parts?.[path])) return;
    if (pending.has(shot)) return true;
    pending.add(shot);
    if (!clips.has(path)) clips.set(path, mediaUrl(path, parts?.[path]));
    const hfSource = shot.hyperframe_url;
    const htmlPromise = hfSource ? get(hfSource).then((r) => r.text()) : null;
    let settled = false;
    let previewBlobUrl = null;
    if (htmlPromise) {
      // Mount the HyperFrame layout/animations immediately without referencing the unready clip URL.
      htmlPromise.then((rawHtml) => {
        if (settled) return;
        const safeHtml = withBaseHref(rawHtml)
          .replaceAll(`src="${path}"`, "")
          .replace(/data-has-video="true"/g, 'data-has-video="false"');
        previewBlobUrl = URL.createObjectURL(new Blob([safeHtml], {type: "text/html;charset=utf-8"}));
        shot.hyperframe_url = previewBlobUrl;
        schedule();
      }).catch(() => {});
    }
    clips.get(path).then(async (url) => {
      if (htmlPromise) {
        const rawHtml = await htmlPromise;
        settled = true;
        if (previewBlobUrl) URL.revokeObjectURL(previewBlobUrl);
        shot.hyperframe_url = URL.createObjectURL(
          new Blob([withBaseHref(rawHtml).replaceAll(path, url)], {type: "text/html;charset=utf-8"}),
        );
      } else {
        settled = true;
      }
      shot.video_url = url;
      schedule();
    }).catch(fail);
    return true;
  };
}

function setupSubtitles(scene, portrait, schedule) {
  const dialogue = scene.dialogue || {};
  const lines = Array.isArray(dialogue.lines) ? dialogue.lines : [];
  const subCheck = $("#subtitles-on");
  const sizeGroup = $("#subtitle-size");
  const sizeVal = $("#subtitle-size-value");
  const styleSelect = $("#subtitle-style");
  const avatarControl = $("#dialogue-avatar-control");
  const avatarRange = $("#dialogue-avatar-size");
  const avatarVal = $("#dialogue-avatar-size-value");
  let avatarHold = dialogue.avatar_hold;
  const holdControl = avatarHoldControl(avatarHold, false, seconds => {
    avatarHold = seconds;
    schedule();
  });
  avatarControl.after(holdControl);
  const opacityRange = $("#dialogue-box-opacity");
  const opacityVal = $("#dialogue-box-opacity-value");

  const hasLines = lines.length > 0;
  if (!hasLines) {
    for (const el of [subCheck?.closest("label"), sizeGroup, styleSelect, $("#dialogue-tune-controls")]) {
      if (el) el.hidden = true;
    }
    overlay.hidden = true;
    return {draw: () => {}, toggle: () => {}};
  }

  let subtitlesOn = dialogue.subtitles !== false;
  let subtitleStyle = dialogue.subtitle_style || DEFAULT_DIALOGUE_STYLE;
  let subtitleSize = Number(dialogue.subtitle_size) || 100;
  let avatarSize = Number.isFinite(Number(dialogue.avatar_size)) ? Number(dialogue.avatar_size) : DEFAULT_AVATAR_SIZE;
  let dialogueOpacity = Number.isFinite(Number(dialogue.dialogue_opacity)) ? Number(dialogue.dialogue_opacity) : DEFAULT_DIALOGUE_OPACITY;
  let secondarySize = Number.isFinite(Number(dialogue.secondary_size)) ? Number(dialogue.secondary_size) : 78;
  let translationDisplay = dialogue.translation_display || "bilingual";
  const bilingualOrder = dialogue.bilingual_order || "original_first";
  const autoSplit = dialogue.auto_split === true;
  const rawLines = Array.isArray(dialogue.raw_lines) ? dialogue.raw_lines : null;
  const hasViewerTranslations = Boolean(rawLines && rawLines.some((ln) => Boolean(String(ln?.translation || "").trim())));
  let activeLinesList = lines;
  if (hasViewerTranslations) {
    activeLinesList = buildTranslatedLines(rawLines, {
      display: translationDisplay,
      order: bilingualOrder,
      autoSplit,
      portrait,
      style: subtitleStyle,
    });
    const transSelect = h("select", {
      class: "subtitle-style-select",
      "aria-label": "Subtitle translation display",
      onchange: (e) => {
        translationDisplay = e.target.value;
        activeLinesList = buildTranslatedLines(rawLines, {
          display: translationDisplay,
          order: bilingualOrder,
          autoSplit,
          portrait,
          style: subtitleStyle,
        });
        schedule();
      },
    },
      h("option", {value: "bilingual", selected: translationDisplay === "bilingual"}, "Bilingual"),
      h("option", {value: "original", selected: translationDisplay === "original"}, "Original"),
      h("option", {value: "translated", selected: translationDisplay === "translated"}, dialogue.translation_language || "Translated"));
    styleSelect.after(transSelect);
  }

  styleSelect.replaceChildren(...DIALOGUE_STYLE_OPTIONS.map((item) =>
    h("option", {value: item.id, selected: item.id === subtitleStyle}, item.label)));
  styleSelect.value = subtitleStyle;

  const {avatarMap} = dialogueRoster(lines, dialogue.speakers || []);
  const puppets = new Map();
  const requested = new Set();
  function loadHost(id) {
    if (!id || requested.has(id) || !window.H3PodcastAvatar?.loadPuppet) return;
    requested.add(id);
    window.H3PodcastAvatar.loadPuppet(id, ".", false).then(async (puppet) => {
      puppets.set(id, puppet);
      schedule();
      await puppet.ensureExpressions?.();
      schedule();
    }).catch((error) => console.warn("Avatar unavailable", error));
  }

  overlay.width = portrait ? 1080 : 1920;
  overlay.height = portrait ? 1920 : 1080;
  const renderer = createUnifiedSubtitleRenderer({
    video: {
      ...dialogue,
      subtitle_style: subtitleStyle,
      subtitle_size: subtitleSize,
      avatar_size: avatarSize,
      dialogue_opacity: dialogueOpacity,
      secondary_size: secondarySize,
    },
    tracks: dialogue.avatar_tracks || null,
    puppets,
    width: overlay.width,
    height: overlay.height,
    fps: 30,
    live: true,
  });

  const [sizeMin, sizeMax, sizeStep] = SUBTITLE_SIZE_BOUNDS;
  function syncControls() {
    subCheck.checked = subtitlesOn;
    overlay.hidden = !subtitlesOn;
    sizeVal.textContent = `${subtitleSize}%`;
    for (const btn of sizeGroup.querySelectorAll("button[data-step]")) {
      const step = Number(btn.dataset.step);
      btn.disabled = !subtitlesOn || (step < 0 ? subtitleSize <= sizeMin : subtitleSize >= sizeMax);
    }
    styleSelect.disabled = !subtitlesOn;
    styleSelect.value = subtitleStyle;
    avatarControl.hidden = !styleUsesAvatars(subtitleStyle);
    avatarRange.disabled = !subtitlesOn;
    holdControl.disabled = !subtitlesOn;
    avatarRange.value = String(avatarSize);
    avatarVal.textContent = `${avatarSize}%`;
    opacityRange.disabled = !subtitlesOn;
    opacityRange.value = String(dialogueOpacity);
    opacityVal.textContent = `${dialogueOpacity}%`;
  }

  function applyConfig() {
    renderer.setConfig({subtitleStyle, subtitleSize, avatarSize, dialogueOpacity});
    syncControls();
    schedule();
  }

  subCheck.onchange = () => {
    subtitlesOn = subCheck.checked;
    syncControls();
    schedule();
  };
  for (const btn of sizeGroup.querySelectorAll("button[data-step]")) {
    btn.onclick = () => {
      const dir = Number(btn.dataset.step);
      subtitleSize = Math.min(sizeMax, Math.max(sizeMin, subtitleSize + dir * sizeStep));
      applyConfig();
    };
  }
  styleSelect.onchange = () => {
    subtitleStyle = styleSelect.value || DEFAULT_DIALOGUE_STYLE;
    applyConfig();
  };
  avatarRange.oninput = () => {
    avatarSize = Number(avatarRange.value) || DEFAULT_AVATAR_SIZE;
    applyConfig();
  };
  opacityRange.oninput = () => {
    dialogueOpacity = Number(opacityRange.value);
    applyConfig();
  };

  syncControls();

  return {
    toggle() {
      subtitlesOn = !subtitlesOn;
      syncControls();
      schedule();
    },
    draw(time, playing) {
      if (!subtitlesOn) return;
      const cast = resolveDialogueFrame(activeLinesList, avatarMap, time, subtitleStyle, {portrait, sounds: scene.sounds, avatarHold});
      for (const entry of cast.cast) loadHost(entry.avatarId);
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      renderer(ctx, time, {...cast, playing});
    },
  };
}

function buildTimelines(scene, shots, duration, seek, onLayoutToFull) {
  const lines = scene.dialogue?.lines || [];
  const sounds = scene.sounds || [];
  const rawSpeakers = Array.isArray(scene.speakers) ? scene.speakers : [];

  const speakerMap = new Map();
  for (const s of rawSpeakers) {
    if (s?.name) speakerMap.set(s.name, s);
  }
  let autoTone = 0;
  for (const line of lines) {
    if (line.speaker && !speakerMap.has(line.speaker)) {
      speakerMap.set(line.speaker, {name: line.speaker, tone: autoTone++ % 8});
    }
  }
  const speakers = [...speakerMap.values()];
  const speakerTone = (name) => speakerMap.get(name)?.tone ?? "narrator";
  const toneColor = (tone) => `var(--tone-${tone})`;

  const safeDur = Math.max(duration, 0.001);
  const place = (start, end) => ({
    left: `${Math.min(start / safeDur, 1) * 100}%`,
    width: `${(Math.max(end - start, 0) / safeDur) * 100}%`,
  });

  const seekFromEvent = (event, target) => {
    const rect = target.getBoundingClientRect();
    if (!rect.width || duration <= 0) return;
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    seek(ratio * duration);
  };

  const bindScrub = (el, skipSelector) => {
    let dragging = false;
    el.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || (skipSelector && event.target.closest(skipSelector))) return;
      dragging = true;
      el.setPointerCapture?.(event.pointerId);
      seekFromEvent(event, el);
    });
    el.addEventListener("pointermove", (event) => {
      if (dragging) seekFromEvent(event, el);
    });
    const end = (event) => {
      if (!dragging) return;
      dragging = false;
      el.releasePointerCapture?.(event.pointerId);
    };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
  };

  // Stereo stage badge
  const positioned = speakers.filter((s) => typeof s.pan === "number");
  const makeStereoStage = () => positioned.length ? h("span", {
    class: "stereo-stage",
    title: "Stereo speaker placement (Left · Center · Right)",
  },
    "L",
    h("span", {class: "stereo-stage-track"}, positioned.map((s) => h("span", {
      class: "stereo-stage-dot",
      title: `${s.name} (${s.pan < -0.05 ? `Left ${Math.round(Math.abs(s.pan) * 100)}%` : s.pan > 0.05 ? `Right ${Math.round(s.pan * 100)}%` : "Center"})`,
      style: {left: `${((s.pan + 1) / 2) * 100}%`, background: toneColor(s.tone)},
    }))),
    "R") : null;

  // --- Compact timeline ---
  const compactVoices = rows(lines);
  const compactPlayhead = h("span", {class: "compact-playhead", id: "compact-playhead", hidden: true, "aria-hidden": "true"});
  const compactLanesBox = h("div", {
    class: "lanes compact-lanes", id: "compact-lanes", title: "Click or drag to scrub",
  },
    h("div", {class: "lane", style: {"--rows": compactVoices.count}},
      lines.map((line, index) => h("button", {
        type: "button",
        class: "clip",
        "data-line": index,
        title: `${line.speaker}: ${line.text}`,
        "aria-label": `Play from ${line.speaker}: ${line.text}`,
        style: {...place(line.start, line.end), "--row": compactVoices.placed[index], background: toneColor(speakerTone(line.speaker))},
        onclick: (event) => { event.stopPropagation(); seek(line.start); },
        ondblclick: (event) => {
          event.stopPropagation();
          event.preventDefault();
          if (document.fullscreenElement === player) return;
          seek(line.start);
          onLayoutToFull(`.clip[data-line="${index}"]`);
        },
      }))),
    compactPlayhead);

  let compactDrag = null;
  compactLanesBox.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    compactDrag = {x: event.clientX, moved: false, id: event.pointerId};
    if (!event.target.closest(".clip")) {
      compactDrag.moved = true;
      compactLanesBox.setPointerCapture?.(event.pointerId);
      seekFromEvent(event, compactLanesBox);
    }
  });
  compactLanesBox.addEventListener("pointermove", (event) => {
    if (!compactDrag) return;
    if (!compactDrag.moved && Math.abs(event.clientX - compactDrag.x) > 4) {
      compactDrag.moved = true;
      compactLanesBox.setPointerCapture?.(compactDrag.id);
    }
    if (compactDrag.moved) seekFromEvent(event, compactLanesBox);
  });
  const endCompactDrag = () => {
    if (!compactDrag) return;
    if (compactDrag.moved) compactLanesBox.releasePointerCapture?.(compactDrag.id);
    compactDrag = null;
  };
  compactLanesBox.addEventListener("pointerup", endCompactDrag);
  compactLanesBox.addEventListener("pointercancel", endCompactDrag);
  compactLanesBox.addEventListener("click", (event) => {
    if (event.target.closest(".clip")) return;
    seekFromEvent(event, compactLanesBox);
  });

  compactScrubEl.replaceChildren(
    h("div", {class: "compact-scrub-head"},
      h("span", {},
        h("strong", {}, "Exact timeline"),
        lines.length
          ? ` · ${lines.length} line${lines.length === 1 ? "" : "s"} · click or drag to scrub`
          : ` · ${shots.length} shot${shots.length === 1 ? "" : "s"} · click or drag to scrub`),
      h("span", {class: "spacer"}),
      makeStereoStage(),
      h("span", {class: "num"}, clock(duration))),
    compactLanesBox);

  // --- Full Multi-Track Timeline ---
  const laneHeight = (count) => ({height: `${count * 24 + 6}px`});
  const laneNames = [];
  const tracks = [];
  const trackGroups = {shots: true, voices: true, sounds: true};
  let timelineZoom = 1;
  let spotlight = null;

  // SHOTS group
  if (shots.length) {
    laneNames.push(h("span", {class: "lane-group lane-group-shots", "data-track-group": "shots"}, "Shots"));
    tracks.push(h("span", {class: "lane-gap", "data-track-group": "shots", "aria-hidden": "true"}));

    const visualsLane = h("div", {class: "lane shot-lane", "data-track-group": "shots"}, shots.map((shot, idx) => {
      const shotIdx = shot.index ?? idx;
      const mode = shot.mode || (shot.hyperframe_url && !shot.url ? "motion" : shot.hyperframe_url ? "hybrid" : "image");
      const modeTag = mode === "motion" ? "HF" : mode === "hybrid" ? "HYB" : "";
      return h("button", {
        type: "button",
        class: `shot-clip shot-mode-${mode}`,
        "data-shot": shotIdx,
        "aria-label": `Shot ${shotIdx + 1}, ${clock(shot.start)}`,
        title: `Shot ${shotIdx + 1} (${clock(shot.start)}–${clock(shot.end)})`,
        style: place(shot.start, shot.end),
        onclick: (event) => { event.stopPropagation(); seek(shot.start); },
      },
        shot.url ? h("img", {loading: "lazy", decoding: "async", src: shot.url, alt: ""}) : null,
        h("span", {"aria-hidden": "true"}, modeTag ? `${shotIdx + 1} · ${modeTag}` : shotIdx + 1));
    }));
    laneNames.push(h("span", {class: "lane-name shot-lane-name", "data-track-group": "shots"}, "Visuals"));
    tracks.push(visualsLane);

    const videoSlots = shots.filter((s) => s.video?.enabled && s.video.state === "ready" && s.video_url);
    if (videoSlots.length) {
      const vLane = h("div", {class: "lane video-slot-lane", "data-track-group": "shots"}, videoSlots.map((shot) => {
        const dur = Math.max(0.2, shot.end - shot.start);
        const win = shot.video.window || {};
        const vStart = Math.max(0, Math.min(dur, Number(win.start) || 0));
        const vEnd = Math.max(vStart + 0.1, Math.min(dur, win.end != null ? Number(win.end) : dur));
        return h("button", {
          type: "button",
          class: "video-slot-clip is-ready",
          "data-shot": shot.index,
          title: `Shot ${shot.index + 1} video (${vStart.toFixed(1)}s–${vEnd.toFixed(1)}s)`,
          style: place(shot.start + vStart, shot.start + vEnd),
          onclick: (event) => { event.stopPropagation(); seek(shot.start + vStart); },
        }, h("span", {"aria-hidden": "true"}, "Video ✓"));
      }));
      laneNames.push(h("span", {class: "lane-name video-slot-lane-name", "data-track-group": "shots"}, "Video slots"));
      tracks.push(vLane);
    }

    const effectsLane = effectTrack(h, {
      shots,
      presets: scene.effect_presets || {},
      place,
      pick: (shot) => seek(shot.start),
      picked: null,
    });
    if (effectsLane) {
      effectsLane.name.dataset.trackGroup = "shots";
      effectsLane.lane.dataset.trackGroup = "shots";
      laneNames.push(effectsLane.name);
      tracks.push(effectsLane.lane);
    }
  }

  // VOICES group
  const activeSpeakerNames = speakers
    .map((s) => s.name)
    .filter((name) => lines.some((line) => line.speaker === name));
  if (activeSpeakerNames.length) {
    laneNames.push(h("span", {class: "lane-group", "data-track-group": "voices"}, "Voices"));
    tracks.push(h("span", {class: "lane-gap", "data-track-group": "voices", "aria-hidden": "true"}));
    for (const name of activeSpeakerNames) {
      const indexes = lines.flatMap((line, index) => (line.speaker === name ? [index] : []));
      const placed = rows(indexes.map((index) => lines[index]));
      const color = toneColor(speakerTone(name));
      laneNames.push(h("button", {
        type: "button",
        class: "lane-name lane-name-btn",
        "data-speaker": name,
        "data-track-group": "voices",
        style: {...laneHeight(placed.count), color},
        title: `${name} · click to spotlight`,
        onclick: () => applySpotlight(spotlight?.speaker === name ? null : {speaker: name}),
      }, h("i", {style: {background: color}}), name));
      tracks.push(h("div", {class: "lane", "data-track-group": "voices", style: {"--rows": placed.count}},
        indexes.map((index, at) => {
          const line = lines[index];
          return h("button", {
            type: "button",
            class: "clip",
            "data-line": index,
            "data-speaker": line.speaker,
            title: `${line.speaker}: ${line.text}`,
            "aria-label": `Play from ${line.speaker}: ${line.text}`,
            style: {...place(line.start, line.end), "--row": placed.placed[at], background: color},
            onclick: (event) => {
              event.stopPropagation();
              applySpotlight(null);
              seek(line.start);
            },
          });
        })));
    }
  }

  // SOUNDS group
  const hasAudioExtras = Boolean(sounds.length || (scene.music && duration > 0));
  if (hasAudioExtras) {
    laneNames.push(h("span", {class: "lane-group", "data-track-group": "sounds"}, "Sounds"));
    tracks.push(h("span", {class: "lane-gap", "data-track-group": "sounds", "aria-hidden": "true"}));
  }
  if (sounds.length) {
    const soundRows = rows(sounds);
    laneNames.push(h("span", {class: "lane-name", "data-track-group": "sounds", style: laneHeight(soundRows.count)}, "Effects"));
    tracks.push(h("div", {class: "lane", "data-track-group": "sounds", style: {"--rows": soundRows.count}},
      sounds.map((sound, index) => h("button", {
        type: "button",
        class: `clip ${sound.loop ? "bed" : "cue"}`,
        "data-sound": index,
        "data-sound-name": sound.name,
        title: `${sound.name} (${sound.loop ? "looped bed" : "one-shot"})`,
        "aria-label": `Play from sound: ${sound.name}`,
        style: {...place(sound.start, sound.end), "--row": soundRows.placed[index]},
        onclick: (event) => {
          event.stopPropagation();
          applySpotlight(null);
          seek(sound.start);
        },
      }, h("span", {"aria-hidden": "true"}, sound.name)))));
  }
  if (scene.music && duration > 0) {
    laneNames.push(h("button", {
      type: "button",
      class: "lane-name lane-name-btn",
      "data-music": "true",
      "data-track-group": "sounds",
      style: laneHeight(1),
      title: "Background music · click to spotlight",
      onclick: () => applySpotlight(spotlight?.music ? null : {music: true}),
    }, "Music"));
    tracks.push(h("div", {class: "lane", "data-track-group": "sounds", style: {"--rows": 1}},
      h("button", {
        type: "button",
        class: "clip bed",
        "data-music": "true",
        title: "Background music",
        "aria-label": "Play from start of background music",
        style: {...place(scene.music.start, scene.music.end), "--row": 0},
        onclick: (event) => { event.stopPropagation(); applySpotlight(null); seek(0); },
      }, h("span", {"aria-hidden": "true"}, "Background music"))));
  }

  const ruler = h("div", {class: "ruler num", id: "timeline-ruler", "aria-hidden": "true", title: "Drag ruler to scrub"});
  const renderRuler = () => {
    const ticks = Math.min(24, Math.max(3, Math.floor(duration / 10) * timelineZoom));
    ruler.replaceChildren(...Array.from({length: ticks}, (_, idx) => {
      const at = (duration * idx) / ticks;
      return h("span", {style: {left: `${(at / safeDur) * 100}%`}}, clock(at));
    }));
  };
  renderRuler();

  const playhead = h("span", {class: "playhead", id: "playhead", hidden: true});
  const lanesBox = h("div", {class: "lanes", id: "lanes"}, tracks, playhead);
  bindScrub(ruler);
  bindScrub(lanesBox, ".clip, .shot-clip, .video-slot-clip");
  lanesBox.addEventListener("click", (event) => {
    if (event.target.closest(".clip, .shot-clip, .video-slot-clip")) return;
    seekFromEvent(event, lanesBox);
  });

  const timelineEl = h("div", {class: "timeline", id: "timeline", role: "group", "aria-label": "Full timeline"},
    h("span"), ruler, h("div", {class: "lane-names", id: "lane-names"}, laneNames), lanesBox);
  const scrollWrap = h("div", {class: "player-timeline-scroll", id: "timeline-scroll"}, timelineEl);

  function applySpotlight(next) {
    spotlight = next;
    const clips = lanesBox.querySelectorAll(".clip, .shot-clip, .video-slot-clip");
    const headers = timelineEl.querySelectorAll(".lane-name[data-speaker], .lane-name[data-music]");
    if (!spotlight) {
      for (const el of clips) el.classList.remove("is-spotlight", "is-dimmed");
      for (const el of headers) el.classList.remove("is-spotlight", "is-dimmed");
      return;
    }
    const targetSpeaker = spotlight.speaker ? spotlight.speaker.trim().toLowerCase() : "";
    const targetMusic = Boolean(spotlight.music);
    for (const el of clips) {
      const match = Boolean(
        (targetSpeaker && el.dataset.speaker?.trim().toLowerCase() === targetSpeaker)
        || (targetMusic && el.dataset.music === "true"),
      );
      el.classList.toggle("is-spotlight", match);
      el.classList.toggle("is-dimmed", !match);
    }
    for (const el of headers) {
      const match = Boolean(
        (targetSpeaker && el.dataset.speaker?.trim().toLowerCase() === targetSpeaker)
        || (targetMusic && el.dataset.music === "true"),
      );
      el.classList.toggle("is-spotlight", match);
      el.classList.toggle("is-dimmed", !match);
    }
  }

  function applyTrackVisibility() {
    for (const el of timelineEl.querySelectorAll("[data-track-group]")) {
      const grp = el.dataset.trackGroup;
      if (grp && grp in trackGroups) el.hidden = !trackGroups[grp];
    }
  }

  const trackToggles = h("div", {class: "seg timeline-track-toggles", role: "group", "aria-label": "Visible timeline track groups"},
    [
      shots.length ? ["shots", "Shots"] : null,
      activeSpeakerNames.length ? ["voices", "Voices"] : null,
      hasAudioExtras ? ["sounds", "Sounds"] : null,
    ].filter(Boolean).map(([id, label]) => h("button", {
      type: "button",
      "data-group-toggle": id,
      "aria-pressed": "true",
      title: `Show or hide ${label} tracks`,
      onclick: (event) => {
        trackGroups[id] = !trackGroups[id];
        event.currentTarget.setAttribute("aria-pressed", String(trackGroups[id]));
        applyTrackVisibility();
      },
    }, label)));

  const zoomControls = h("div", {class: "seg timeline-zoom", role: "group", "aria-label": "Timeline zoom"},
    [1, 2, 4, 8].map((level) => h("button", {
      type: "button",
      "aria-pressed": String(timelineZoom === level),
      title: level === 1 ? "Fit full timeline" : `Zoom timeline ${level}×`,
      onclick: () => {
        if (timelineZoom === level) return;
        timelineZoom = level;
        timelineEl.style.minWidth = level > 1 ? `${level * 100}%` : "";
        scrollWrap.classList.toggle("is-zoomed", level > 1);
        renderRuler();
        for (const btn of zoomControls.querySelectorAll("button")) {
          btn.setAttribute("aria-pressed", String(btn.textContent === (level === 1 ? "Fit" : `${level}×`)));
        }
      },
    }, level === 1 ? "Fit" : `${level}×`)));

  const legend = h("div", {class: "legend", id: "timeline-legend"},
    speakers.map((s) => h("span", {}, h("i", {style: {background: toneColor(s.tone)}}), s.name)),
    sounds.length ? [
      h("span", {}, h("i", {style: {background: "var(--bed-line)"}}), "Looped bed"),
      h("span", {}, h("i", {style: {background: "var(--cue-line)"}}), "One-shot effect"),
    ] : null,
    makeStereoStage(),
    h("span", {class: "spacer"}),
    trackToggles,
    zoomControls);

  timelineWrapEl.replaceChildren(scrollWrap, legend);

  // Sync playheads and active highlights
  let lastActiveShot = -1;
  let lastLitKey = "";
  function updateProgress(time) {
    const pct = `${Math.min(1, Math.max(0, time / safeDur)) * 100}%`;
    playhead.hidden = false;
    playhead.style.left = pct;
    compactPlayhead.hidden = false;
    compactPlayhead.style.left = pct;

    const shotIdx = lastAtOrBefore(shots, time + 0.01, (s) => s.start);
    const activeShotId = shotIdx >= 0 ? (shots[shotIdx].index ?? shotIdx) : -1;
    if (activeShotId !== lastActiveShot) {
      lastActiveShot = activeShotId;
      for (const el of lanesBox.querySelectorAll("[data-shot]")) {
        el.classList.toggle("active", Number(el.dataset.shot) === activeShotId);
      }
    }

    if (lines.length) {
      const {lit} = activeSpeech(lines, time);
      const key = [...lit].join(",");
      if (key !== lastLitKey) {
        lastLitKey = key;
        for (const container of [lanesBox, compactLanesBox]) {
          for (const el of container.querySelectorAll(".clip[data-line]")) {
            el.classList.toggle("active", lit.has(Number(el.dataset.line)));
          }
        }
      }
    }
  }

  return {
    updateProgress,
    focusClip(selector) {
      const clip = lanesBox.querySelector(selector);
      if (!clip) return;
      clip.focus?.({preventScroll: true});
      clip.scrollIntoView?.({block: "nearest", inline: "center", behavior: "smooth"});
    },
  };
}

function setupLayoutAndResizer(schedule) {
  let layout = "theater";
  let splitWidth = null;
  let stackHeight = null;

  const applySizes = () => {
    if (splitWidth) player.style.setProperty("--stage-split-width", `${Math.round(splitWidth)}px`);
    else player.style.removeProperty("--stage-split-width");
    if (stackHeight) player.style.setProperty("--stage-stack-height", `${Math.round(stackHeight)}px`);
    else player.style.removeProperty("--stage-stack-height");
  };

  const setLayout = (next) => {
    if (!["theater", "stack", "split"].includes(next)) return;
    layout = next;
    player.dataset.stageLayout = layout;
    for (const btn of document.querySelectorAll("#stage-layout-toggle button[data-stage-layout]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.stageLayout === layout));
    }
    resizerEl.hidden = layout === "theater";
    resizerEl.setAttribute("aria-orientation", layout === "stack" ? "horizontal" : "vertical");
    applySizes();
    requestAnimationFrame(schedule);
  };

  for (const btn of document.querySelectorAll("#stage-layout-toggle button[data-stage-layout]")) {
    btn.onclick = () => setLayout(btn.dataset.stageLayout);
  }

  const clampSize = (mode, value) => {
    if (mode === "stack") {
      const maxH = Math.max(360, Math.round((window.innerHeight || 900) * 0.72));
      return Math.max(180, Math.min(maxH, Math.round(value)));
    }
    const deckW = playerDeck.getBoundingClientRect().width || window.innerWidth || 1280;
    const maxW = Math.max(320, Math.round(deckW * 0.72));
    return Math.max(200, Math.min(maxW, Math.round(value)));
  };

  const resetSize = () => {
    if (layout === "stack") stackHeight = null;
    else if (layout === "split") splitWidth = null;
    applySizes();
    requestAnimationFrame(schedule);
  };

  let drag = null;
  resizerEl.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || layout === "theater") return;
    event.preventDefault();
    const rect = layout === "stack" ? stage.getBoundingClientRect() : videoArea.getBoundingClientRect();
    drag = {
      id: event.pointerId,
      mode: layout,
      startPos: layout === "stack" ? event.clientY : event.clientX,
      startSize: layout === "stack" ? rect.height : rect.width,
    };
    player.classList.add("is-resizing");
    resizerEl.setPointerCapture?.(event.pointerId);
  });
  resizerEl.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const delta = (drag.mode === "stack" ? event.clientY : event.clientX) - drag.startPos;
    const next = clampSize(drag.mode, drag.startSize + delta);
    if (drag.mode === "stack") stackHeight = next;
    else splitWidth = next;
    applySizes();
    schedule();
  });
  const endDrag = () => {
    if (!drag) return;
    resizerEl.releasePointerCapture?.(drag.id);
    drag = null;
    player.classList.remove("is-resizing");
  };
  resizerEl.addEventListener("pointerup", endDrag);
  resizerEl.addEventListener("pointercancel", endDrag);
  resizerEl.ondblclick = (event) => { event.preventDefault(); resetSize(); };
  resizerEl.onkeydown = (event) => {
    if (layout === "theater") return;
    if (event.key === "Home" || event.key === "0") { event.preventDefault(); resetSize(); return; }
    const delta = layout === "stack"
      ? (event.key === "ArrowDown" ? 24 : event.key === "ArrowUp" ? -24 : 0)
      : (event.key === "ArrowRight" ? 24 : event.key === "ArrowLeft" ? -24 : 0);
    if (!delta) return;
    event.preventDefault();
    const cur = layout === "stack"
      ? (stackHeight ?? stage.getBoundingClientRect().height)
      : (splitWidth ?? videoArea.getBoundingClientRect().width);
    if (layout === "stack") stackHeight = clampSize("stack", cur + delta);
    else splitWidth = clampSize("split", cur + delta);
    applySizes();
    schedule();
  };

  setLayout("theater");
  return {setLayout, getLayout: () => layout};
}

async function start() {
  const scene = await (await get("./scene.json")).json();
  document.title = $("#title").textContent = scene.title || "Soundstage";
  const portrait = scene.orientation === "portrait";
  stage.classList.toggle("portrait", portrait);
  videoArea.classList.toggle("is-portrait", portrait);

  await restoreParts(scene);

  let scheduled = false;
  function schedule() {
    if (!scheduled) requestAnimationFrame(paint);
    scheduled = true;
  }

  const shots = stageTimeline(scene.shots, scene.sounds);
  const duration = Number(scene.duration) || Math.max(
    0,
    ...shots.map((s) => Number(s.end) || 0),
    ...(scene.dialogue?.lines || []).map((l) => Number(l.end) || 0),
    ...(scene.sounds || []).map((s) => Number(s.end) || 0),
  );
  clockEl.textContent = `0:00 / ${clock(duration)}`;

  const layers = stageLayers(schedule);
  stillsBox.append(layers.back, layers.front, layers.overlay, layers.hyperframe, layers.videoWrap, layers.model3dWrap);
  layers.videoWrap.addEventListener("loadeddata", schedule, true);
  layers.hyperframe.addEventListener("load", () => {
    layers.hyperframe.contentDocument?.addEventListener("loadeddata", schedule, true);
    schedule();
  });

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const fxState = {
    effects_enabled: scene.effects_enabled !== false,
    effects_override_reduced_motion: Boolean(scene.effects_override_reduced_motion),
  };
  const isFxEnabled = () => effectsEnabled(fxState, reducedMotion.matches);

  let currentFrame = null;
  const hoverMaskEl = $("#stage-hover-mask");
  const hudEl = $("#stage-interact-hud");
  const lookBtn = $("#stage-3d-look");
  const focusBtn = $("#stage-focus");
  const lightBtn = $("#stage-3d-light");
  const lightControls = $("#stage-light-controls");
  const lightTypeSel = $("#stage-light-type");
  const lightStrengthRange = $("#stage-light-strength");
  const lightStrengthVal = $("#stage-light-strength-val");
  const fxCheck = $("#effects-on");
  const engineEl = $("#effects-engine");

  lightTypeSel.replaceChildren(...CURSOR_LIGHT_TYPES.map((item) =>
    h("option", {value: item.id, selected: item.id === DEFAULT_CURSOR_LIGHT_TYPE}, item.label)));

  let lastHoverMaskUrl = "";
  let lastHudText = "";
  function updateInteractUi(hoverRegion = undefined, hoverInfo = undefined) {
    const fxOn = isFxEnabled();
    const mode = interactor.getMode();
    const parallaxOn = interactor.getParallax();
    const focusOn = interactor.getFocus();
    stage.dataset.interactMode = fxOn ? mode : "off";
    lookBtn.setAttribute("aria-pressed", String(parallaxOn));
    lookBtn.disabled = !fxOn;
    focusBtn.setAttribute("aria-pressed", String(focusOn));
    focusBtn.disabled = !fxOn;
    lightBtn.setAttribute("aria-pressed", String(mode === "light"));
    lightBtn.disabled = !fxOn;
    lightControls.hidden = !fxOn || mode !== "light";
    lightTypeSel.disabled = !fxOn;
    lightStrengthRange.disabled = !fxOn;
    const pct = Math.round(interactor.getLightStrength() * 100);
    lightStrengthRange.value = String(pct);
    lightStrengthVal.textContent = `${pct}%`;

    const state = interactor.getState(currentFrame?.shot);
    const activeRegion = hoverRegion !== undefined ? hoverRegion : state?.hoveredRegion;
    const nextMask = (fxOn && activeRegion?.url && hoverInfo?.shiftKey) ? activeRegion.url : "";
    if (nextMask !== lastHoverMaskUrl) {
      lastHoverMaskUrl = nextMask;
      if (nextMask) {
        hoverMaskEl.style.setProperty("--seg-mask", maskCssUrl(nextMask));
        hoverMaskEl.dataset.active = "true";
      } else {
        delete hoverMaskEl.dataset.active;
      }
    }
    let text = "";
    if (fxOn) {
      const zOff = interactor.getLightZOffset?.() || 0;
      const zTag = Math.abs(zOff) >= 0.05 ? ` (${zOff > 0 ? "+" : ""}${zOff.toFixed(1)}m)` : "";
      if (state?.lockedLight && mode === "light") {
        text = `3D Light locked${zTag} · Scroll Z · Click to unlock`;
      } else if (hoverInfo?.inside && (mode === "light" || hoverRegion)) {
        const label = formatDepthLabel(hoverInfo.z, hoverRegion);
        if (label) text = mode === "light" ? `3D Light · ${label}${zTag} · Click to lock` : label;
      }
    }
    if (text !== lastHudText) {
      lastHudText = text;
      hudEl.textContent = text;
      hudEl.hidden = !text;
    }
  }

  const interactor = createStageInteractor({
    getShot: () => currentFrame?.shot ?? null,
    getStill: () => layers.back,
    isEnabled: isFxEnabled,
    onUpdate: schedule,
    onHoverRegion: (region, info) => updateInteractUi(region, info),
    initialMode: "off",
    initialParallax: true,
    initialFocus: false,
    initialLightType: DEFAULT_CURSOR_LIGHT_TYPE,
    initialLightStrength: DEFAULT_CURSOR_LIGHT_STRENGTH,
  });
  interactor.bind(stillsBox);

  fxCheck.checked = isFxEnabled();
  fxCheck.onchange = () => {
    fxState.effects_enabled = fxCheck.checked;
    fxState.effects_override_reduced_motion = fxCheck.checked && reducedMotion.matches;
    if (isFxEnabled()) prepareStageEffects(shots, true, schedule);
    updateInteractUi();
    schedule();
  };
  reducedMotion.addEventListener?.("change", () => {
    fxCheck.checked = isFxEnabled();
    updateInteractUi();
    schedule();
  });
  lookBtn.onclick = () => { interactor.setParallax(!interactor.getParallax()); updateInteractUi(); };
  focusBtn.onclick = () => { interactor.setFocus(!interactor.getFocus()); updateInteractUi(); };
  lightBtn.onclick = () => { interactor.setMode(interactor.getMode() === "light" ? "off" : "light"); updateInteractUi(); };
  lightTypeSel.onchange = () => { interactor.setLightType(lightTypeSel.value); updateInteractUi(); };
  lightStrengthRange.oninput = () => { interactor.setLightStrength(Number(lightStrengthRange.value) / 100); updateInteractUi(); };
  updateInteractUi();

  const captionsCtrl = setupSubtitles(scene, portrait, schedule);
  const layoutCtrl = setupLayoutAndResizer(schedule);

  const seek = (time) => {
    const total = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : duration;
    audio.currentTime = Math.min(total, Math.max(0, Number(time) || 0));
    schedule();
  };

  const timelines = buildTimelines(scene, shots, duration, seek, (selector) => {
    layoutCtrl.setLayout("stack");
    requestAnimationFrame(() => timelines.focusClip(selector));
  });

  // Fullscreen with auto-hide top & bottom controls
  const fsBtn = $("#player-fullscreen");
  bindFullscreen(player, fsBtn, fail);
  player.addEventListener("fullscreenchange", () => {
    const isFs = document.fullscreenElement === player;
    if (isFs) {
      if (compactScrubEl.parentElement !== playerHead) {
        playerHead.insertBefore(compactScrubEl, rateBtn);
      }
    } else if (compactScrubEl.parentElement !== playerDeck) {
      playerDeck.insertBefore(compactScrubEl, timelineWrapEl);
    }
    requestAnimationFrame(schedule);
  });

  // Speed & Volume controls
  let playbackRate = 1;
  rateBtn.onclick = () => {
    playbackRate = RATES[(RATES.indexOf(playbackRate) + 1) % RATES.length];
    audio.playbackRate = playbackRate;
    rateBtn.textContent = `${playbackRate}×`;
  };
  const syncVolume = () => {
    muteBtn.setAttribute("aria-pressed", String(audio.muted || audio.volume === 0));
    muteBtn.setAttribute("aria-label", audio.muted || audio.volume === 0 ? "Unmute" : "Mute");
    volumeRange.value = String(audio.muted ? 0 : Math.round(audio.volume * 100));
  };
  muteBtn.onclick = () => {
    if (audio.muted || audio.volume === 0) {
      audio.muted = false;
      if (audio.volume === 0) audio.volume = 1;
    } else {
      audio.muted = true;
    }
    syncVolume();
  };
  volumeRange.oninput = () => {
    const val = Number(volumeRange.value) / 100;
    audio.volume = Math.max(0, Math.min(1, val));
    audio.muted = val === 0;
    syncVolume();
  };
  syncVolume();

  const loadClip = clipLoader(shots, scene.parts, schedule);
  let ranges = null;
  let previous = -1;

  function syncPlayButtons() {
    const playing = !audio.paused;
    toggle.classList.toggle("playing", playing);
    toggle.setAttribute("aria-label", playing ? "Pause" : "Play");
    playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
    const path = playBtn.querySelector("path");
    if (path) path.setAttribute("d", playing ? ICON_PAUSE : ICON_PLAY);
  }

  function togglePlay() {
    if (toggle.disabled) return;
    if (audio.paused) audio.play().catch(fail);
    else audio.pause();
  }

  stillsBox.addEventListener("click", (event) => {
    if (isFxEnabled() && interactor.getMode() === "light") {
      if (interactor.toggleLightLockAt(event.clientX, event.clientY)) {
        updateInteractUi();
        return;
      }
    }
    togglePlay();
  });
  toggle.onclick = togglePlay;
  playBtn.onclick = togglePlay;

  function paint() {
    scheduled = false;
    const now = audio.currentTime || 0;
    const total = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : duration;
    clockEl.textContent = `${clock(now)} / ${clock(total)}`;
    timelines.updateProgress(now);

    const enabled = isFxEnabled();
    const frame = stageFrame(shots, now, {playing: !audio.paused});
    currentFrame = frame;
    showStageStills(layers, frame);

    if (frame.index !== previous) {
      previous = frame.index;
      const nearby = [frame.background, ...shots.slice(previous, previous + 2)];
      const next = shots[previous + 1];
      if (next?.url) new Image().src = next.url;
      if (enabled) {
        preloadShotAssets(nearby).then(schedule, fail);
      }
      updateInteractUi();
    }

    const clip = frame.shot.video_url;
    const waiting = Boolean(clip && (ranges === null || loadClip(frame.shot, ranges)));
    if (ranges !== null && !audio.paused) loadClip(shots[frame.index + 1], ranges);

    const mode = frame.shot.mode || "image";
    const hfWaiting = waiting && (mode === "motion" || mode === "hybrid") && !frame.shot.hyperframe_url?.startsWith("blob:");
    if (hfWaiting) {
      layers.videoWrap.hidden = true;
      if (layers.model3dWrap) layers.model3dWrap.hidden = true;
      if (mode === "motion") {
        layers.back.style.visibility = "hidden";
        layers.front.style.visibility = "hidden";
      }
      if (layers.hyperframe.dataset.src !== frame.shot.hyperframe_url) {
        layers.hyperframe.hidden = true;
      }
    }
    const stageFrameArg = (waiting && mode !== "motion" && mode !== "hybrid")
      ? {...frame, shot: {...frame.shot, video: null, video_url: null}}
      : frame;
    const interactArg = enabled
      ? {...(interactor.getState(frame.shot) || {}), playing: !audio.paused, skipHyperframeSync: hfWaiting}
      : {playing: !audio.paused, skipHyperframeSync: hfWaiting};

    paintStage(layers, stageFrameArg, enabled, (backend, hasEffects) => {
      const inactive = frame.shot?.mode === "motion" ? "HyperFrame"
        : !fxState.effects_enabled ? "Off"
        : !enabled ? "Paused"
        : hasEffects ? "Camera only" : "Idle";
      const label = `Effects engine · ${backend ?? inactive}`;
      if (engineEl.textContent !== label) engineEl.textContent = label;
    }, interactArg);

    captionsCtrl.draw(now, !audio.paused);
    if (!audio.paused) schedule();
  }

  prepareStageEffects(shots, isFxEnabled(), schedule);
  new ResizeObserver(schedule).observe(stage);

  for (const event of ["play", "pause", "seeked", "seeking", "ended", "loadedmetadata"]) {
    audio.addEventListener(event, () => {
      syncPlayButtons();
      schedule();
    });
  }
  audio.onerror = () => fail(Error("Could not load the soundtrack."));

  document.addEventListener("keydown", (event) => {
    const tag = event.target?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (event.code === "Space" && !event.repeat && !event.target?.closest("button")) {
      event.preventDefault();
      togglePlay();
    } else if ((event.key === "c" || event.key === "C") && !event.ctrlKey && !event.metaKey && !event.altKey) {
      captionsCtrl.toggle();
    } else if ((event.key === "m" || event.key === "M") && !event.ctrlKey && !event.metaKey && !event.altKey) {
      muteBtn.click();
    } else if ((event.key === "f" || event.key === "F") && !event.ctrlKey && !event.metaKey && !event.altKey && !fsBtn.hidden) {
      fsBtn.click();
    } else if (event.key === "ArrowLeft" && !event.altKey) {
      event.preventDefault();
      seek((audio.currentTime || 0) - 5);
    } else if (event.key === "ArrowRight" && !event.altKey) {
      event.preventDefault();
      seek((audio.currentTime || 0) + 5);
    }
  });

  statusEl.textContent = "Loading soundtrack…";
  schedule();
  const track = await soundtrack(scene);
  ranges = track.ranges;
  audio.src = track.url;
  toggle.disabled = false;
  playBtn.disabled = false;
  syncPlayButtons();
  statusEl.hidden = true;
  schedule();
}

start().catch(fail);
