import {clearEffectPreview, paintDepthVisualization, paintNormalVisualization, preloadEffectDepths, preloadEffectMasks, preloadEffectNormals, preloadRegionMasks} from "./effects.js";
import {EFFECT_CATEGORIES, openEffectPresetPopup} from "./effects_picker.js";
import {paintStage, showStageStills, stageFrame, stageLayers, stageTimeline} from "./stage.js";
import {clientPointToImageUv, createStageInteractor, formatDepthLabel, hitTestRegionsAt, sampleDepthAt} from "./stage_interact.js";

const FULL_FRAME = "full_frame";
const MAX_TOTAL_REGIONS = 24;
const ANCHORABLE_PRESETS = new Set(["light_3d", "env_light", "warm_glow", "flicker", "spotlight", "cold_tint", "sunbeams", "lightning"]);
const DYNAMIC_LIGHT_PRESETS = new Set(["light_3d", "env_light", "warm_glow", "flicker", "spotlight", "cold_tint", "lightning", "flash", "dream_bloom", "memory_grade"]);
const CAMERA_IMPULSE_IDS = new Set(["impact_shake"]);
const LIGHT_COLOR_OPTIONS = [
  ["", "Preset default"],
  ["daylight", "Daylight sun"],
  ["golden_hour", "Golden hour"],
  ["dawn", "Rose dawn"],
  ["dusk", "Twilight dusk"],
  ["night", "Deep night"],
  ["overcast", "Overcast sky"],
  ["warm", "Warm tungsten"],
  ["amber", "Amber lantern"],
  ["gold", "Golden beacon"],
  ["white", "Crisp white"],
  ["cool", "Cool blue"],
  ["moonlight", "Moonlight"],
  ["cyan", "Abyssal cyan"],
  ["fire", "Fire orange"],
  ["crimson", "Crimson alarm"],
  ["emerald", "Emerald sea"],
  ["violet", "Ethereal violet"],
];
const LIGHT_TYPE_OPTIONS = [
  ["", "Preset default"],
  ["point", "Point / Practical"],
  ["spot", "Spotlight cone"],
  ["area", "Area / Portal"],
  ["directional", "Directional sun/moon"],
  ["outdoor", "Outdoor sky (env)"],
  ["indoor", "Indoor room (env)"],
];
const LIGHT_LEVEL_OPTIONS = [
  ["", "Default"],
  ["subtle", "Subtle fill"],
  ["balanced", "Balanced key"],
  ["dramatic", "Dramatic noir"],
  ["bright", "Bright blazing"],
];
const LIGHT_MOTION_OPTIONS = [
  ["", "Default"],
  ["steady", "Steady"],
  ["breathe", "Breathe"],
  ["flicker", "Flicker"],
  ["sweep", "Sweep sun/beam"],
  ["orbit", "3D orbit"],
  ["clouds", "Cloud shadows"],
  ["day_to_night", "Day → night"],
  ["night_to_day", "Night → day"],
  ["swell", "Swell up"],
  ["fade", "Fade out"],
  ["pulse", "Rhythmic pulse"],
  ["storm", "Storm surge"],
];
const FOCUS_PULL_OPTIONS = [
  ["", "Auto / none"],
  ["near_to_far", "Near → far"],
  ["far_to_near", "Far → near"],
  ["rack_in", "Rack in"],
  ["subject_shift", "Plane switch"],
  ["shallow", "Shallow hold"],
];
const MODE_LABELS = {full_frame: "Full frame", emit: "Emit light", inside: "Inside", outside: "Outside", behind: "Behind"};
const SEG_COLORS = 12;
const regionColor = (index) => `var(--seg-${index % SEG_COLORS})`;
const regionColorMap = (shot) => new Map((shot?.regions || []).map((region, index) => [region.id, regionColor(index)]));
export const maskCssUrl = (url) => `url("${String(url).replace(/["\\]/g, "\\$&")}")`;
export const layerRegionIds = (layer) => layer.region_ids?.length ? layer.region_ids : (layer.region_id ? [layer.region_id] : []);
const sameRegions = (a, b) => a.length === b.length && a.every((id, index) => id === b[index]);
const sameAnchor = (a, b) => (!a && !b) || (Array.isArray(a) && Array.isArray(b) && a[0] === b[0] && a[1] === b[1]);
const sameTrack = (a, b) => (!a?.length && !b?.length) || (Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((pt, i) => pt.length === b[i].length && pt.every((v, j) => v === b[i][j])));
const sameLightStyle = (a, b) => (a.color || "") === (b.color || "") && (a.light_type || "") === (b.light_type || "") && (a.light_level || "") === (b.light_level || "") && (a.light_motion || "") === (b.light_motion || "");
const round4 = (v) => Math.round(v * 10000) / 10000;

function regionBoxBounds(boxes) {
  if (!boxes.length) return null;
  let x0 = boxes[0][0], y0 = boxes[0][1], x1 = boxes[0][2], y1 = boxes[0][3];
  for (let i = 1; i < boxes.length; i++) {
    const b = boxes[i];
    if (b[0] < x0) x0 = b[0];
    if (b[1] < y0) y0 = b[1];
    if (b[2] > x1) x1 = b[2];
    if (b[3] > y1) y1 = b[3];
  }
  return [x0, y0, x1, y1];
}

// Only apply edits made in the quick picker. Preserve masks, tracks and other layer-only settings.
export function mergeQuickSelection(layers, changes, catalog) {
  if (!changes) return layers;
  const {initial, selected} = changes;
  const removed = new Set(initial.filter(id => !selected.includes(id)));
  const next = (layers || []).filter(layer => !removed.has(layer.preset) || layer.mode !== FULL_FRAME);
  for (const preset of selected) {
    if (!catalog[preset] || initial.includes(preset) || next.some(layer => layer.preset === preset)) continue;
    const camera = id => catalog[id]?.kind === "camera" && !CAMERA_IMPULSE_IDS.has(id);
    const index = camera(preset) ? next.findIndex(layer => camera(layer.preset)) : -1;
    if (index >= 0) next[index] = {...next[index], preset};
    else next.push({preset, mode: FULL_FRAME});
  }
  return next;
}

export function layersToSets(layers, catalog = {}) {
  const sets = [];
  for (const layer of layers || []) {
    const mode = layer.mode || FULL_FRAME;
    const regionIds = mode === FULL_FRAME ? [] : layerRegionIds(layer);
    const isCamera = catalog[layer.preset]?.kind === "camera";
    const anchor = Array.isArray(layer.anchor) && layer.anchor.length === 2 ? [...layer.anchor] : undefined;
    const anchorZ = Number.isFinite(Number(layer.anchor_z)) && Number(layer.anchor_z) > 0 ? Number(layer.anchor_z) : undefined;
    const lightTrack = !isCamera && Array.isArray(layer.light_track) && layer.light_track.length >= 2
      ? layer.light_track.map((pt) => [...pt])
      : undefined;
    const lightRegions = !isCamera && Array.isArray(layer.light_regions) && layer.light_regions.length >= 2
      ? [...layer.light_regions]
      : undefined;
    const focusRegions = isCamera && Array.isArray(layer.focus_regions) && layer.focus_regions.length ? [...layer.focus_regions] : undefined;
    const lightStyle = !isCamera && DYNAMIC_LIGHT_PRESETS.has(layer.preset)
      ? {
        ...(layer.color ? {color: layer.color} : {}),
        ...(layer.light_type ? {light_type: layer.light_type} : {}),
        ...(layer.light_level ? {light_level: layer.light_level} : {}),
        ...(layer.light_motion ? {light_motion: layer.light_motion} : {}),
      }
      : {};
    const prev = sets[sets.length - 1];
    if (prev && prev.mode === mode && sameRegions(prev.region_ids, regionIds)) {
      if (isCamera) {
        const isImpulse = CAMERA_IMPULSE_IDS.has(layer.preset);
        const prevHasBaseCam = prev.presets.some((preset) => catalog[preset]?.kind === "camera" && !CAMERA_IMPULSE_IDS.has(preset));
        const prevHasImpulse = prev.presets.some((preset) => CAMERA_IMPULSE_IDS.has(preset)) || Boolean(prev.impulse);
        if (mode === FULL_FRAME && (isImpulse ? !prevHasImpulse : !prevHasBaseCam)) {
          prev.presets.push(layer.preset);
          if (layer.impulse && !prev.presets.includes(layer.impulse)) prev.presets.push(layer.impulse);
          if (layer.focus_pull) prev.focus_pull = layer.focus_pull;
          if (focusRegions) prev.focus_regions = focusRegions;
          continue;
        }
      } else {
        const prevOnlyCamera = prev.presets.every((preset) => catalog[preset]?.kind === "camera");
        if (prevOnlyCamera) {
          prev.presets.push(layer.preset);
          prev.intensity = layer.intensity;
          if (mode !== FULL_FRAME && mode !== "emit") prev.feather = layer.feather;
          if (anchor) prev.anchor = anchor;
          if (anchorZ !== undefined) prev.anchor_z = anchorZ;
          if (lightTrack) prev.light_track = lightTrack;
          if (lightRegions) prev.light_regions = lightRegions;
          Object.assign(prev, lightStyle);
          continue;
        }
        const prevHasDynLight = prev.presets.some((preset) => DYNAMIC_LIGHT_PRESETS.has(preset));
        const curHasDynLight = DYNAMIC_LIGHT_PRESETS.has(layer.preset);
        const compatibleLight = !prevHasDynLight || !curHasDynLight || sameLightStyle(prev, lightStyle);
        if ((prev.intensity ?? 1) === (layer.intensity ?? 1)
            && (mode === FULL_FRAME || mode === "emit" || (prev.feather ?? 1) === (layer.feather ?? 1))
            && sameAnchor(prev.anchor, anchor)
            && prev.anchor_z === anchorZ
            && sameTrack(prev.light_track, lightTrack)
            && sameRegions(prev.light_regions || [], lightRegions || [])
            && compatibleLight) {
          prev.presets.push(layer.preset);
          if (!prevHasDynLight && curHasDynLight) Object.assign(prev, lightStyle);
          continue;
        }
      }
    }
    const initPresets = isCamera && layer.impulse && !CAMERA_IMPULSE_IDS.has(layer.preset)
      ? [layer.preset, layer.impulse]
      : [layer.preset];
    sets.push({
      mode,
      region_ids: [...regionIds],
      presets: initPresets,
      intensity: isCamera ? undefined : layer.intensity,
      feather: isCamera || mode === FULL_FRAME || mode === "emit" ? undefined : layer.feather,
      ...(anchor ? {anchor} : {}),
      ...(anchorZ !== undefined ? {anchor_z: anchorZ} : {}),
      ...(lightTrack ? {light_track: lightTrack} : {}),
      ...(lightRegions ? {light_regions: lightRegions} : {}),
      ...(isCamera && layer.focus_pull ? {focus_pull: layer.focus_pull} : {}),
      ...(focusRegions ? {focus_regions: focusRegions} : {}),
      ...lightStyle,
    });
  }
  return sets;
}

export function setsToLayers(sets, catalog = {}) {
  const layers = [];
  for (const set of sets || []) {
    const mode = set.mode || FULL_FRAME;
    const regionIds = mode === FULL_FRAME ? [] : (set.region_ids || []);
    const effectiveMode = mode !== FULL_FRAME && regionIds.length ? mode : FULL_FRAME;
    for (const preset of set.presets || []) {
      if (catalog[preset]?.kind === "camera") {
        const camLayer = {preset, mode: FULL_FRAME};
        if (!CAMERA_IMPULSE_IDS.has(preset)) {
          if (set.focus_pull) camLayer.focus_pull = set.focus_pull;
          if (Array.isArray(set.focus_regions) && set.focus_regions.length) {
            camLayer.focus_regions = [...new Set(set.focus_regions)].slice(0, 2);
          }
        }
        layers.push(camLayer);
        continue;
      }
      const layer = {preset, mode: effectiveMode};
      if (effectiveMode !== FULL_FRAME) {
        if (regionIds.length === 1) layer.region_id = regionIds[0];
        else if (regionIds.length > 1) layer.region_ids = [...regionIds];
      }
      if (set.intensity !== undefined) layer.intensity = set.intensity;
      if (effectiveMode !== FULL_FRAME && effectiveMode !== "emit" && set.feather !== undefined) layer.feather = set.feather;
      if (Array.isArray(set.anchor) && set.anchor.length === 2 && ANCHORABLE_PRESETS.has(preset)) {
        layer.anchor = [round4(set.anchor[0]), round4(set.anchor[1])];
      }
      if (Number.isFinite(Number(set.anchor_z)) && Number(set.anchor_z) > 0 && ANCHORABLE_PRESETS.has(preset)) {
        layer.anchor_z = Math.round(Number(set.anchor_z) * 1000) / 1000;
      }
      if (Array.isArray(set.light_track) && set.light_track.length >= 2 && ANCHORABLE_PRESETS.has(preset)) {
        layer.light_track = set.light_track.slice(0, 8).map((pt) =>
          pt.length >= 3 && Number.isFinite(Number(pt[2])) && Number(pt[2]) > 0
            ? [round4(pt[0]), round4(pt[1]), Math.round(Number(pt[2]) * 1000) / 1000]
            : [round4(pt[0]), round4(pt[1])]
        );
      }
      if (Array.isArray(set.light_regions) && set.light_regions.length >= 2 && ANCHORABLE_PRESETS.has(preset)) {
        layer.light_regions = set.light_regions.slice(0, 6);
      }
      if (DYNAMIC_LIGHT_PRESETS.has(preset)) {
        if (set.color) layer.color = set.color;
        if (set.light_type) layer.light_type = set.light_type;
        if (set.light_level) layer.light_level = set.light_level;
        if (set.light_motion) layer.light_motion = set.light_motion;
      }
      layers.push(layer);
    }
  }
  return layers;
}

function pruneSetFields(set, catalog) {
  if (set.mode === FULL_FRAME) {
    set.region_ids = [];
    set.feather = undefined;
  } else if (set.mode === "emit") {
    set.feather = undefined;
  }
  if (!set.presets.some((preset) => catalog[preset]?.kind !== "camera")) {
    set.intensity = undefined;
  }
  if (!set.presets.some((preset) => catalog[preset]?.kind === "camera")) {
    set.focus_pull = undefined;
    set.focus_regions = undefined;
  }
  if (!set.presets.some((preset) => ANCHORABLE_PRESETS.has(preset))) {
    set.anchor = undefined;
    set.anchor_z = undefined;
    set.light_track = undefined;
    set.light_regions = undefined;
  }
  if (!set.presets.some((preset) => DYNAMIC_LIGHT_PRESETS.has(preset))) {
    set.color = undefined;
    set.light_type = undefined;
    set.light_level = undefined;
    set.light_motion = undefined;
  }
}

function setAccentColor(set, colors, catalog) {
  if (set.mode !== FULL_FRAME) {
    const setColors = set.region_ids.map((id) => colors.get(id)).filter(Boolean);
    return setColors.length === 1 ? setColors[0] : "var(--accent)";
  }
  const kindSet = new Set(set.presets.map((id) => catalog[id]?.kind).filter(Boolean));
  if (kindSet.size !== 1) return "var(--accent)";
  const [kind] = kindSet;
  if (kind === "camera") return "var(--new)";
  if (kind === "lighting") return "var(--warn)";
  if (kind === "atmosphere") return "var(--tok-effect)";
  return "var(--accent)";
}

export function createEffectsPass({state, $, h, call, copy, writer, interrupt, busy, openQuickPicker = null, saveVideo = null, generateDepth = null, generateNormal = null}) {
  let project, selected, mode, draftSets, pasted = "", includeManual = false;
  let verifyMasks = false;
  let shotDirection = "", shotPasted = "", appliedProposalId = null, beforeProposalSets = null, showBeforeProposal = false;
  let before = false, refine, frameTime = 0, showSegments = false, showDepth = false, showNormal = false, showSplitWipe = false, splitWipePct = 50, previewParallax = false, previewLightProbe = false, playFrame = null;
  let previewInteractor = null;
  let layerDiagnostic = 0, previewFocus = true;
  const cloneSets = (sets) => (sets || []).map((set) => ({
    ...set,
    region_ids: [...(set.region_ids || [])],
    presets: [...(set.presets || [])],
    ...(Array.isArray(set.anchor) ? {anchor: [...set.anchor]} : {}),
    ...(Array.isArray(set.light_track) ? {light_track: set.light_track.map((pt) => [...pt])} : {}),
    ...(Array.isArray(set.light_regions) ? {light_regions: [...set.light_regions]} : {}),
    ...(Array.isArray(set.focus_regions) ? {focus_regions: [...set.focus_regions]} : {}),
  }));
  const dialog = () => $("effect-pass-dialog");
  const presetDialog = () => $("effect-preset-dialog");
  const panel = () => state.project.video?.effect_enhancement;
  const rowOf = (shot) => state.project.video.plan.rows[shot.index];
  const stillOf = (shot) => {
    const row = rowOf(shot);
    return (state.project.video?.stills?.shots || []).find((item) => item.index === row?.index || item.shot_id === shot.shot_id);
  };
  const button = (label, onclick, disabled = false, extra = "") =>
    h("button", {type: "button", class: `btn btn-small ${extra}`.trim(), onclick, disabled}, label);
  const api = (action, body = {}) => call(`/project/video/effects/${action}`, body);
  const segmentPayload = (extra = {}) => ({
    ...extra,
    verify_masks: verifyMasks,
    writer: selectedWriter(),
  });
  const verifyMasksToggle = (disabled) => h("label", {
    class: "check",
    title: "Use Gemini Decision to check and filter inaccurate SAM 3.1 masks",
  }, h("input", {
    type: "checkbox",
    checked: verifyMasks,
    disabled,
    onchange: (event) => { verifyMasks = event.target.checked; render(true); },
  }), "Verify masks");
  const formatReportItem = (it) => {
    const promptNote = it.prompt && it.prompt.toLowerCase() !== String(it.label || "").toLowerCase() ? ` [${it.prompt}]` : "";
    const viaNote = it.via ? ` · ${it.via}` : "";
    if (it.status === "matched") return `✓ ${it.label}${promptNote}${viaNote}`;
    if (it.status === "missed") return `✗ ${it.label}${promptNote} (SAM missed)`;
    if (it.status === "duplicate") return `≈ ${it.label}${promptNote}${viaNote} (duplicate)`;
    if (it.status === "rejected_verify") {
      const pct = typeof it.verify_score === "number" ? ` ${Math.round(it.verify_score * 100)}%` : "";
      return `✗ ${it.label}${promptNote}${viaNote} (verify filtered${pct})`;
    }
    return `… ${it.label}${promptNote} (${it.status || "skipped"})`;
  };
  const renderShotGroundingReport = (report) => {
    if (!report || !Array.isArray(report.items) || !report.items.length) return null;
    const missed = (report.missed || []).length;
    const dups = (report.duplicates || []).length;
    const rej = (report.rejected_verify || []).length;
    const extras = [
      missed ? `${missed} missed` : "",
      dups ? `${dups} dup` : "",
      rej ? `${rej} filtered` : "",
    ].filter(Boolean).join(" · ");
    const prefix = report.source === "concepts_fallback" ? "Fallback (concepts)" : "VLM detected";
    return h("details", {class: "muted small", style: {marginTop: "6px"}, open: Boolean(report.error)},
      h("summary", {style: {cursor: "pointer"}},
        `${prefix} ${report.proposed_count} → SAM caught ${report.matched_count}${extras ? ` (${extras})` : ""}`),
      report.error ? h("div", {style: {marginTop: "4px", color: "var(--warn)"}}, `VLM fallback reason: ${report.error}`) : null,
      h("div", {style: {marginTop: "4px", display: "flex", flexDirection: "column", gap: "2px"}},
        ...report.items.map((it) => h("div", {}, formatReportItem(it)))));
  };
  const renderBatchGroundingReport = (shots) => {
    const reported = (shots || []).filter((shot) => shot.grounding_report && Array.isArray(shot.grounding_report.items));
    if (!reported.length) return null;
    let totProp = 0, totMatch = 0, totMiss = 0, totFallback = 0;
    for (const shot of reported) {
      totProp += Number(shot.grounding_report.proposed_count || 0);
      totMatch += Number(shot.grounding_report.matched_count || 0);
      totMiss += (shot.grounding_report.missed || []).length;
      if (shot.grounding_report.source === "concepts_fallback") totFallback += 1;
    }
    return h("details", {class: "muted small", style: {marginTop: "4px"}, open: totFallback > 0},
      h("summary", {style: {cursor: "pointer"}},
        `VLM detection log (${reported.length} shot${reported.length === 1 ? "" : "s"}): ${totProp} detected → ${totMatch} caught by SAM`
        + `${totMiss ? ` · ${totMiss} missed` : ""}`
        + `${totFallback ? ` · ⚠ ${totFallback} fallback` : ""}`),
      h("div", {style: {marginTop: "4px", display: "flex", flexDirection: "column", gap: "4px"}},
        ...reported.map((shot) => {
          const r = shot.grounding_report;
          const isFallback = r.source === "concepts_fallback";
          const tag = isFallback ? "⚠ Fallback" : "✓ VLM";
          const allLabels = r.items.map((it) => it.label).join(", ");
          const notes = [
            isFallback && r.error ? `reason: ${r.error}` : "",
            r.missed?.length ? `missed: ${r.missed.join(", ")}` : "",
            r.duplicates?.length ? `dup: ${r.duplicates.join(", ")}` : "",
            r.rejected_verify?.length ? `filtered: ${r.rejected_verify.join(", ")}` : "",
          ].filter(Boolean).join(" · ");
          return h("div", {style: isFallback ? {color: "var(--warn)"} : undefined},
            `Shot ${shot.index + 1} [${tag}]: ${r.proposed_count} detected (${allLabels}) → ${r.matched_count} caught${notes ? ` · ${notes}` : ""}`);
        })));
  };
  const selectedWriter = () => writer();
  const writerModelName = () => {
    if (state.boot?.global_llm?.summary) return state.boot.global_llm.summary;
    const model = selectedWriter() || {};
    return model.prompt_writer_backend === "OpenAI-compatible" ? model.openai_model : model.gemini_prompt_model;
  };
  const totalEffects = () => (draftSets || []).reduce((sum, set) => sum + set.presets.length, 0);

  function stopPlayback() {
    if (playFrame !== null) {
      cancelAnimationFrame(playFrame);
      const playBtn = dialog()?.querySelector(".effect-timeline button");
      if (playBtn) playBtn.textContent = "Play preview";
    }
    playFrame = null;
  }

  function closePresetDialog() {
    const popup = presetDialog();
    if (popup?.open) popup.close();
  }

  function setFocusRegions(regionIds) {
    const stage = dialog()?.querySelector(".pass-preview");
    if (!stage) return;
    const list = Array.isArray(regionIds) ? regionIds : (regionIds ? [regionIds] : []);
    const active = new Set(list.length ? list : (refine?.region ? [refine.region] : []));
    stage.classList.toggle("has-focus-region", active.size > 0);
    stage.querySelectorAll(".pass-seg-overlay").forEach((overlay) => {
      overlay.classList.toggle("is-focused", active.has(overlay.dataset.regionId));
    });
  }

  function syncShotProposal(shot, catalog) {
    if (shot.proposal && shot.proposal.id !== appliedProposalId) {
      beforeProposalSets = cloneSets(draftSets);
      appliedProposalId = shot.proposal.id;
      showBeforeProposal = false;
      if (shot.proposal.action === "replace") {
        draftSets = layersToSets(shot.proposal.effects, catalog);
      }
    } else if (!shot.proposal && appliedProposalId) {
      appliedProposalId = null;
      beforeProposalSets = null;
      showBeforeProposal = false;
    }
  }

  function open(shot = null, changes = null) {
    stopPlayback();
    closePresetDialog();
    if (project !== state.project.name) {
      project = state.project.name;
      pasted = "";
      includeManual = false;
    }
    selected = shot?.shot_id;
    mode = shot ? "edit" : "batch";
    const catalog = state.boot.video.enhancement_presets;
    draftSets = shot ? layersToSets(mergeQuickSelection(shot.effects ?? shot.default, changes, catalog), catalog) : null;
    appliedProposalId = null;
    beforeProposalSets = null;
    shotDirection = "";
    shotPasted = "";
    showBeforeProposal = false;
    before = false;
    refine = null;
    frameTime = 0;
    showSegments = false;
    showDepth = false;
    showNormal = false;
    showSplitWipe = false;
    splitWipePct = 50;
    previewParallax = false;
    layerDiagnostic = 0;
    previewFocus = true;
    previewLightProbe = false;
    if (!dialog().open) dialog().showModal();
    render(true);
  }

  function withMasks(shot, effects) {
    const byId = new Map((shot.regions || []).map((region) => [region.id, region]));
    return effects.map((effect) => {
      const ids = layerRegionIds(effect);
      const targets = ids.map((id) => byId.get(id)).filter(Boolean);
      const depthVals = targets.map((r) => r.depth_m).filter((value) => value != null);
      const boxes = targets.map((r) => r.box).filter((b) => Array.isArray(b) && b.length === 4);
      const extra = {};
      if (depthVals.length) extra.region_depth_m = Math.min(...depthVals);
      const targetRoles = [...new Set(targets.map((r) => r.role).filter(Boolean))];
      if (targetRoles.length === 1) extra.region_role = targetRoles[0];
      else if (targetRoles.length > 1) extra.region_role = "mixed";
      if (Array.isArray(effect.focus_regions) && effect.focus_regions.length) {
        const fDepths = [];
        const fCenters = [];
        for (const id of effect.focus_regions) {
          const r = byId.get(id);
          if (!r || r.depth_m == null) continue;
          fDepths.push(r.depth_m);
          const b = r.box;
          fCenters.push(
            Array.isArray(b) && b.length === 4
              ? [round4((b[0] + b[2]) * 0.5), round4((b[1] + b[3]) * 0.5)]
              : null
          );
        }
        if (fDepths.length) {
          extra.focus_depths_m = fDepths;
          if (fCenters.some(Boolean)) extra.focus_centers = fCenters;
        }
      }
      const bounds = regionBoxBounds(boxes);
      if (bounds) {
        const [x0, y0, x1, y1] = bounds;
        extra.region_box = [round4(x0), round4(y0), round4(x1), round4(y1)];
        extra.region_center = [round4((x0 + x1) * 0.5), round4((y0 + y1) * 0.5)];
      }
      if (ids.length > 1) return {...effect, ...extra, mask_urls: targets.map((r) => r.url).filter(Boolean)};
      if (ids.length === 1) return {...effect, ...extra, mask_url: targets[0]?.url};
      return Object.keys(extra).length ? {...effect, ...extra} : effect;
    });
  }

  function formatLayers(shot, effects, catalog) {
    const regions = new Map((shot.regions || []).map((r) => [r.id, r.label]));
    const colors = regionColorMap(shot);
    if (!effects?.length) return [h("span", {class: "muted small"}, "No effects")];
    return effects.map((layer) => {
      const label = catalog[layer.preset]?.label || layer.preset;
      const ids = layerRegionIds(layer);
      const names = ids.map((id) => regions.get(id)).filter(Boolean);
      const modeText = layer.mode && layer.mode !== FULL_FRAME
        ? ` · ${MODE_LABELS[layer.mode] || layer.mode}${names.length ? ` ${names.join(" + ")}` : ""}`
        : "";
      const dots = layer.mode !== FULL_FRAME
        ? ids.map((id) => colors.get(id)).filter(Boolean)
          .map((color) => h("span", {class: "pass-seg-dot", style: {"--seg-color": color}, "aria-hidden": "true"}))
        : [];
      return h("span", {class: "chip"}, ...dots, `${label}${modeText}`);
    });
  }

  function defaultAnchorFor(set, shot, depthMeta) {
    if (Array.isArray(set.anchor) && set.anchor.length === 2) return set.anchor;
    const byId = new Map((shot.regions || []).map((r) => [r.id, r]));
    const boxes = (set.region_ids || []).map((id) => byId.get(id)?.box).filter((b) => Array.isArray(b) && b.length === 4);
    const bounds = regionBoxBounds(boxes);
    if (bounds) {
      const [x0, y0, x1, y1] = bounds;
      if (set.presets.includes("sunbeams")) return [(x0 + x1) * 0.5, Math.max(0.04, y0 * 0.72 + y1 * 0.28)];
      return [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
    }
    if (set.presets.some((p) => p === "sunbeams" || p === "lightning" || p === "env_light")) {
      return [depthMeta?.sky_dir?.u ?? 0.42, Math.min(0.24, depthMeta?.sky_dir?.v ?? 0.10)];
    }
    if (set.presets.includes("spotlight")) {
      return [depthMeta?.subject_uv?.[0] ?? 0.5, depthMeta?.subject_uv?.[1] ?? 0.46];
    }
    return [depthMeta?.warm_anchor?.u ?? 0.5, depthMeta?.warm_anchor?.v ?? 0.55];
  }

  function preview(shot, effects, {editableSets = null, catalog = null} = {}) {
    stopPlayback();
    previewInteractor?.unbind?.();
    previewInteractor = null;
    const row = rowOf(shot);
    const orientation = state.project.video.orientation;
    const {back, front, overlay} = stageLayers();
    [back, front, overlay].forEach((element) => element.removeAttribute("id"));
    const activeRegion = refine?.region || "";
    const segOverlays = shot.regions?.length
      ? shot.regions.map((region, index) => h("div", {
        class: `pass-seg-overlay${region.id === activeRegion ? " is-focused" : ""}`,
        "data-region-id": region.id,
        "aria-hidden": "true",
        style: {"--seg-color": regionColor(index), "--seg-mask": maskCssUrl(region.url)},
      }))
      : [];
    const stillShot = stillOf(shot);
    const depthUrl = stillShot?.depth_url ?? null;
    const inspect = editableSets && depthUrl ? layerDiagnostic : 0;
    const legend = [
      "",
      "Crisp micro-AA 3D depth heightfield driving rigid whole-space camera perspective & POM parallax.",
      "Optical focus map from raw MoGe-3 depth (green = razor-sharp focal plane, cyan = near bokeh, amber = far bokeh).",
      "MoGe-3 view-space 3D surface normals & curvature AO guiding 2.5D shading, DoF surface continuity, and 3D lights.",
    ];
    const status = inspect ? h("span", {class: "small muted"}, "Preparing WebGPU…") : null;
    const reportLayers = () => {
      const text = "Pure Depth + Normal · continuous 2.5D & optical DoF (segments used for VFX masks only)";
      if (status && status.textContent !== text) status.textContent = text;
    };
    const depthMeta = stillShot?.depth_meta ?? null;
    const normalUrl = stillShot?.normal_url ?? null;
    const depthOverlay = depthUrl ? h("canvas", {class: "pass-depth-overlay", "aria-hidden": "true"}) : null;
    const normalOverlay = normalUrl ? h("canvas", {class: "pass-normal-overlay", "aria-hidden": "true"}) : null;
    const hud = h("span", {class: "stage-interact-hud pass-preview-hud", "aria-live": "off", hidden: true});
    const duration = Math.max(0.05, row.end - row.start);
    const sounds = (state.project.result?.sounds || [])
      .filter((sound) => sound.start >= row.start && sound.start < row.end)
      .map((sound) => ({...sound, start: sound.start - row.start}));
    const [view] = stageTimeline([{start: 0, end: duration, index: row.index, fade: 0, url: row.image,
      effects: effects.map(({preset}) => preset), effect_layers: effects,
      regions: shot.regions || [],
      focus_cues: stillShot?.focus_cues,
      depth_layers: stillShot?.depth_layers || null,
      background_url: stillShot?.background_url,
      depth_url: depthUrl,
      depth_meta: depthMeta,
      normal_url: normalUrl}], sounds);
    const layers = {back, front, overlay};
    let draggingPin = false;

    const anchorPins = [];
    const focusTargets = (shot.regions || []).filter(r => r.box?.length === 4 && r.depth_m > 0);
    let pickingFocus = null;
    const focusButtons = [];
    function pickFocus(event) {
      if (!pickingFocus || busy()) return;
      const pt = clientPointToImageUv(event.clientX, event.clientY, stage, back);
      const region = pt.inside && hitTestRegionsAt(focusTargets, pt.u, pt.v);
      if (!region) {
        hud.hidden = false;
        hud.textContent = "Choose a segmented subject with depth";
        return;
      }
      const {set, index} = pickingFocus;
      const ids = [...(set.focus_regions || [])];
      ids[index] = region.id;
      set.focus_regions = [...new Set(ids)];
      render(true);
    }
    if (Array.isArray(editableSets) && !showBeforeProposal) {
      editableSets.forEach((set, setIndex) => {
        if (focusTargets.length && set.presets.some(id => catalog[id]?.kind === "camera" && !CAMERA_IMPULSE_IDS.has(id))) {
          const arm = index => {
            if (busy()) return;
            const cancel = pickingFocus?.set === set && pickingFocus.index === index;
            pickingFocus = cancel ? null : {set, index};
            for (const btn of focusButtons) btn.setAttribute("aria-pressed", "false");
            stage.classList.toggle("is-picking-focus", !cancel);
            hud.hidden = cancel;
            hud.textContent = cancel ? "" : "Click a subject to focus";
          };
          for (const index of [0, 1]) {
            if (index && (!set.focus_regions?.length || focusTargets.length < 2)) continue;
            const region = focusTargets.find(r => r.id === set.focus_regions?.[index]);
            const label = index ? "Focus end" : "Focus start";
            const control = button(region ? label + " · " + formatDepthLabel(region.depth_m, region) : label,
              () => { arm(index); control.setAttribute("aria-pressed", String(Boolean(pickingFocus))); }, busy());
            focusButtons.push(control);
            if (region) {
              const [x0, y0, x1, y1] = region.box;
              anchorPins.push(h("span", {class: "pass-focus-pin", "aria-hidden": "true",
                style: {left: (x0 + x1) * 50 + "%", top: (y0 + y1) * 50 + "%"}}, index ? "B" : "A"));
            }
          }
        }
        const anchorPreset = set.presets.find((id) => ANCHORABLE_PRESETS.has(id));
        if (!anchorPreset) return;
        const label = catalog?.[anchorPreset]?.label || anchorPreset;
        if (Array.isArray(set.light_track) && set.light_track.length >= 2) {
          set.light_track.forEach((wp, wpIdx) => {
            const pin = h("button", {
              type: "button",
              class: "pass-anchor-pin is-custom is-track",
              "data-set-index": String(setIndex),
              "data-waypoint": String(wpIdx),
              title: `Drag waypoint ${wpIdx + 1} of ${set.light_track.length} (${label})`,
              "aria-label": `${label} waypoint ${wpIdx + 1}`,
              style: {left: `${wp[0] * 100}%`, top: `${wp[1] * 100}%`},
              onpointerdown: (ev) => {
                if (busy()) return;
                ev.stopPropagation();
                ev.preventDefault();
                draggingPin = true;
                pin.setPointerCapture?.(ev.pointerId);
                const move = (moveEv) => {
                  const pt = clientPointToImageUv(moveEv.clientX, moveEv.clientY, stage, back);
                  set.light_track[wpIdx] = wp.length >= 3 ? [round4(pt.u), round4(pt.v), wp[2]] : [round4(pt.u), round4(pt.v)];
                  pin.style.left = `${pt.u * 100}%`;
                  pin.style.top = `${pt.v * 100}%`;
                  view.effect_layers = withMasks(shot, setsToLayers(editableSets, catalog || {}));
                  paint();
                };
                const done = () => {
                  draggingPin = false;
                  pin.removeEventListener("pointermove", move);
                  pin.removeEventListener("pointerup", done);
                  pin.removeEventListener("pointercancel", done);
                  render(true);
                };
                pin.addEventListener("pointermove", move);
                pin.addEventListener("pointerup", done);
                pin.addEventListener("pointercancel", done);
              },
            }, h("span", {class: "pass-anchor-dot", "aria-hidden": "true"}),
              h("span", {class: "pass-anchor-tag"}, `${wpIdx + 1}`));
            anchorPins.push(pin);
          });
          return;
        }
        if (Array.isArray(set.light_regions) && set.light_regions.length >= 2) {
          const byId = new Map((shot.regions || []).map((r) => [r.id, r]));
          set.light_regions.forEach((rid, idx) => {
            const reg = byId.get(rid);
            if (!reg?.box || reg.box.length !== 4) return;
            const cx = (reg.box[0] + reg.box[2]) * 0.5;
            const cy = (reg.box[1] + reg.box[3]) * 0.5;
            anchorPins.push(h("span", {
              class: "pass-anchor-pin is-custom is-chain",
              style: {left: `${cx * 100}%`, top: `${cy * 100}%`},
            }, h("span", {class: "pass-anchor-dot", "aria-hidden": "true"}),
              h("span", {class: "pass-anchor-tag"}, `${idx + 1} · ${reg.label}`)));
          });
          return;
        }
        const [au, av] = defaultAnchorFor(set, shot, depthMeta);
        const depthAt = (u, v) => {
          const sample = sampleDepthAt(depthUrl, depthMeta, u, v);
          return sample && !sample.sky ? sample.z : null;
        };
        const depthLabel = () => set.anchor_z ? label + " · " + set.anchor_z.toFixed(2) + " m" : label;
        const tag = h("span", {class: "pass-anchor-tag"}, depthLabel());
        const setDepth = z => { set.anchor_z = Math.max(0.15, Math.min(150, Math.round(z * 1000) / 1000)); };
        const pin = h("button", {
          type: "button",
          class: `pass-anchor-pin${set.anchor ? " is-custom" : ""}`,
          "data-set-index": String(setIndex),
          title: "Drag to position. Shift-drag vertically to change depth. Alt-click to sample scene depth.",
          "aria-label": `${label} origin handle`,
          style: {left: au * 100 + "%", top: av * 100 + "%"},
          onkeydown: ev => {
            if (busy() || !["ArrowUp", "ArrowDown"].includes(ev.key)) return;
            ev.preventDefault();
            ev.stopPropagation();
            set.anchor = [au, av];
            setDepth((set.anchor_z ?? depthAt(au, av) ?? depthMeta?.subject_z ?? 3) * (ev.key === "ArrowUp" ? 1.1 : 1 / 1.1));
            render(true);
            dialog()?.querySelector(`.pass-anchor-pin[data-set-index="${setIndex}"]`)?.focus();
          },
          onpointerdown: (ev) => {
            if (busy()) return;
            ev.stopPropagation();
            ev.preventDefault();
            draggingPin = true;
            const startZ = set.anchor_z ?? depthAt(au, av) ?? depthMeta?.subject_z ?? 3;
            pin.setPointerCapture?.(ev.pointerId);
            const move = (moveEv) => {
              const pt = clientPointToImageUv(moveEv.clientX, moveEv.clientY, stage, back);
              if (ev.shiftKey) {
                set.anchor = [au, av];
                setDepth(startZ * Math.exp((ev.clientY - moveEv.clientY) / 100));
              } else {
                set.anchor = [round4(pt.u), round4(pt.v)];
                const sampled = ev.altKey && depthUrl ? depthAt(pt.u, pt.v) : null;
                if (sampled !== null) setDepth(sampled);
                pin.style.left = pt.stageU * 100 + "%";
                pin.style.top = pt.stageV * 100 + "%";
              }
              tag.textContent = depthLabel();
              pin.classList.add("is-custom");
              view.effect_layers = withMasks(shot, setsToLayers(editableSets, catalog || {}));
              paint();
            };
            const done = () => {
              draggingPin = false;
              pin.removeEventListener("pointermove", move);
              pin.removeEventListener("pointerup", done);
              pin.removeEventListener("pointercancel", done);
              render(true);
            };
            if (ev.altKey && depthUrl) move(ev);
            pin.addEventListener("pointermove", move);
            pin.addEventListener("pointerup", done);
            pin.addEventListener("pointercancel", done);
          },
        }, h("span", {class: "pass-anchor-dot", "aria-hidden": "true"}),
          tag);
        anchorPins.push(pin);
      });
    }

    let abRaw = null;
    let abLine = null;
    if (showSplitWipe && shot.image_url) {
      abRaw = h("img", {
        class: "still pass-ab-raw",
        src: shot.image_url,
        alt: "",
        "aria-hidden": "true",
        style: `clip-path: inset(0 ${100 - splitWipePct}% 0 0);`,
      });
      abLine = h("div", {
        class: "pass-ab-line",
        style: `left: ${splitWipePct}%;`,
        "aria-hidden": "true",
      }, h("span", {class: "pass-ab-tag pass-ab-before"}, "Raw"), h("span", {class: "pass-ab-tag pass-ab-after"}, "VFX"));
    }

    const stage = h("div", {
      class: `video-stage pass-preview ${orientation === "portrait" ? "portrait" : ""}${activeRegion ? " has-focus-region" : ""}`,
      "data-show-segments": String(showSegments),
      "data-show-depth": String(Boolean(showDepth && depthUrl)),
      "data-show-normal": String(Boolean(showNormal && normalUrl)),
      "data-split-wipe": String(Boolean(showSplitWipe)),
      onclick: pickFocus,
    }, back, front, overlay, abRaw, abLine, depthOverlay, normalOverlay, ...(inspect ? [] : segOverlays), hud, ...(inspect ? [] : anchorPins));
    if (showDepth && depthOverlay) paintDepthVisualization(depthOverlay, depthUrl);
    if (showNormal && normalOverlay) paintNormalVisualization(normalOverlay, normalUrl);

    let lastHoverRegionId = null;
    let lastHudText = "";
    const updateHud = (region, info) => {
      if (inspect || draggingPin || pickingFocus) return;
      const nextHoverId = region?.id ?? null;
      if (!refine?.region && nextHoverId !== lastHoverRegionId) {
        lastHoverRegionId = nextHoverId;
        setFocusRegions(nextHoverId ? [nextHoverId] : null);
      }
      let text = "";
      if (info?.inside) {
        const label = formatDepthLabel(info.z, region);
        if (label) text = previewLightProbe ? `3D Light · ${label}` : label;
      }
      if (text !== lastHudText) {
        lastHudText = text;
        hud.textContent = text;
        hud.hidden = !text;
      }
    };

    const paint = () => dialog()?.open && overlay.isConnected && paintStage(
      layers,
      stageFrame([view], Math.min(frameTime, duration)),
      true,
      inspect ? backend => {
        if (backend !== "WebGPU") status.textContent = "Waiting for WebGPU and depth data…";
      } : null,
      {...previewInteractor?.getState(view), focus: !inspect && previewFocus,
        layerDiagnostic: inspect, onLayerDiagnostic: inspect ? reportLayers : null},
    );

    if (depthUrl || shot.regions?.length) {
      previewInteractor = createStageInteractor({
        getShot: () => view,
        getStill: () => back,
        isEnabled: () => Boolean(dialog()?.open && !draggingPin && !pickingFocus),
        onUpdate: paint,
        onHoverRegion: updateHud,
        initialMode: previewLightProbe ? "light" : "off",
        initialParallax: previewParallax,
      });
      previewInteractor.bind(stage);
    }

    const formatTime = (t) => `${t.toFixed(1)} s / ${duration.toFixed(1)} s`;
    let lastTimeText = formatTime(Math.min(frameTime, duration));
    const setTime = (t) => {
      frameTime = Math.min(duration, Math.max(0, t));
      slider.value = String(frameTime);
      const nextText = formatTime(frameTime);
      if (nextText !== lastTimeText) {
        lastTimeText = nextText;
        timeReadout.textContent = nextText;
      }
      paint();
    };
    const timeReadout = h("span", {class: "mono small muted effect-time"}, lastTimeText);
    const slider = h("input", {type: "range", min: 0, max: duration, step: 0.005, value: Math.min(frameTime, duration),
      "aria-label": "Preview time", oninput: (event) => {
        stopPlayback();
        setTime(Number(event.target.value));
      }});
    const playBtn = h("button", {type: "button", class: "btn btn-small", onclick: () => {
      if (playFrame !== null) {
        stopPlayback();
        return;
      }
      playBtn.textContent = "Pause";
      const startOffset = frameTime >= duration ? 0 : frameTime;
      const started = performance.now() - startOffset * 1000;
      const tick = (now) => {
        if (!dialog().open) { stopPlayback(); return; }
        setTime(((now - started) / 1000) % duration);
        playFrame = requestAnimationFrame(tick);
      };
      playFrame = requestAnimationFrame(tick);
    }}, "Play preview");
    showStageStills(layers, stageFrame([view], 0));
    Promise.all([
      back.decode(),
      preloadEffectMasks([view]),
      preloadRegionMasks(shot.regions || []),
      preloadEffectDepths([view]),
      preloadEffectNormals([view]),
    ]).then(paint, paint);
    return h("div", {class: "pass-preview-wrap"}, stage,
      inspect ? h("div", {class: "pass-layer-legend"}, status, h("span", {class: "small"}, legend[inspect])) : null,
      h("div", {class: "effect-timeline"}, playBtn, slider, timeReadout),
      focusButtons.length ? h("div", {class: "pass-focus-controls"}, ...focusButtons) : null);
  }

  function renderGeometryStage(shots, locked) {
    const boot = state.boot.video || {};
    const video = state.project?.video || {};
    const total = shots.length;
    const depthModel = video.depth_model || boot.default_depth_model || "moge3-vitg";
    const normalModel = video.normal_model || boot.default_normal_model || "moge3-vitg";
    const depthMissing = Number(video.depth_missing || 0);
    const normalEnabled = normalModel !== "off";
    const normalMissing = normalEnabled ? Number(video.normal_missing || 0) : 0;
    const depthReady = Math.max(0, total - depthMissing);
    const normalReady = normalEnabled ? Math.max(0, total - normalMissing) : 0;
    const activeNormals = (video.stills?.shots || []).filter((shot) => shot.normal_file).length;
    const fallbackNormals = normalEnabled ? Math.max(0, activeNormals - normalReady) : 0;
    const sharedMoge = depthModel === "moge3-vitg" && normalModel === "moge3-vitg";
    const missingJoint = sharedMoge ? Math.max(depthMissing, normalMissing) : depthMissing;
    const missingAny = Math.max(depthMissing, normalMissing);
    const readyCount = normalEnabled ? Math.min(depthReady, normalReady) : depthReady;
    const pct = total > 0 ? Math.round((readyCount / total) * 100) : 0;
    const estimatingDepth = busy("depth");
    const estimatingNormal = busy("normal");
    const hasGpu = Boolean(state.boot.gpu);
    const badgeText = missingAny === 0 ? `All ${total} ready` : `${missingAny} missing`;
    const badgeClass = missingAny === 0 ? "chip pass-chip-ok" : "chip pass-chip-warn";
    const hint = sharedMoge
      ? "MoGe-3 Giant computes depth and surface normals together in one pass."
      : !normalEnabled
        ? "Depth only — WebGPU derives surface normals from the depth map."
        : "Runs depth estimation and MoGe-3 surface normals on missing shots.";
    return h("section", {class: "pass-stage-card", "aria-label": "3D Geometry"},
      h("div", {class: "pass-stage-head"},
        h("div", {class: "pass-stage-title"},
          h("span", {class: "pass-step-num", "aria-hidden": "true"}, "1"),
          h("div", {class: "pass-stage-text"},
            h("h3", {}, "3D Geometry (Depth & Normals)"),
            h("span", {class: "muted small"}, "On-demand only — never runs automatically while drawing."))),
        h("span", {class: badgeClass}, badgeText)),
      h("div", {class: "pass-meter"},
        h("div", {class: "pass-meter-meta small muted"},
          h("span", {}, "Depth: ", h("strong", {}, `${depthReady} / ${total}`)),
          h("span", {}, "Normals: ", h("strong", {}, normalEnabled ? `${normalReady} / ${total}` : "Off"))),
        h("div", {class: "pass-progress", "aria-hidden": "true"},
          h("div", {class: "pass-progress-fill", style: {width: `${pct}%`}}))),
      boot.depth_models?.length || boot.normal_models?.length ? h("div", {class: "pass-model-grid"},
        boot.depth_models?.length ? h("label", {class: "field"},
          h("span", {class: "label"}, "Depth model"),
          h("select", {
            id: "video-depth-model",
            disabled: locked || !saveVideo,
            onchange: (event) => saveVideo?.({video_depth_model: event.target.value}),
          }, boot.depth_models.map((item) => h("option", {value: item.id, selected: item.id === depthModel}, item.label)))) : null,
        boot.normal_models?.length ? h("label", {class: "field"},
          h("span", {class: "label"}, "Normal model"),
          h("select", {
            id: "video-normal-model",
            disabled: locked || !saveVideo,
            onchange: (event) => saveVideo?.({video_normal_model: event.target.value}),
          }, boot.normal_models.map((item) => h("option", {value: item.id, selected: item.id === normalModel}, item.label)))) : null) : null,
      h("div", {class: "pass-stage-foot"},
        h("span", {class: "muted small"}, hint, fallbackNormals
          ? ` The selected model is missing maps on ${normalMissing} shots. ${fallbackNormals} use normals from another model.`
          : ""),
        h("div", {class: "pass-actions"},
          sharedMoge
            ? (missingJoint || estimatingDepth || estimatingNormal
              ? h("button", {
                type: "button",
                class: "btn btn-small btn-primary",
                disabled: locked || !hasGpu || !generateDepth,
                title: hasGpu
                  ? `Estimate depth & surface normals for ${missingJoint} shot${missingJoint === 1 ? "" : "s"} with MoGe-3`
                  : "Open Soundstage in Studio to estimate depth & normals.",
                onclick: () => generateDepth?.(),
              }, (estimatingDepth || estimatingNormal) ? "Estimating depth & normals…" : `Generate depth & normals (${missingJoint})`)
              : null)
            : [
              (depthMissing || estimatingDepth) ? h("button", {
                type: "button",
                class: "btn btn-small btn-primary",
                disabled: locked || !hasGpu || !generateDepth,
                title: hasGpu
                  ? `Estimate depth for ${depthMissing} shot${depthMissing === 1 ? "" : "s"}`
                  : "Open Soundstage in Studio to estimate depth.",
                onclick: () => generateDepth?.(),
              }, estimatingDepth ? "Estimating depth…" : `Generate missing depth (${depthMissing})`) : null,
              normalEnabled && (normalMissing || estimatingNormal) ? h("button", {
                type: "button",
                class: "btn btn-small",
                disabled: locked || !hasGpu || !generateNormal,
                title: hasGpu
                  ? `Estimate surface normals for ${normalMissing} shot${normalMissing === 1 ? "" : "s"}`
                  : "Open Soundstage in Studio to estimate surface normals.",
                onclick: () => generateNormal?.(),
              }, estimatingNormal ? "Estimating normals…" : `Generate missing normals (${normalMissing})`) : null,
            ])));
  }

  function batch(externalChatOpen = false) {
    const {shots, proposal} = panel();
    const catalog = state.boot.video.enhancement_presets || {};
    const total = shots.length;
    const segmented = shots.filter((shot) => shot.segmented).length;
    const segMissing = Math.max(0, total - segmented);
    const segPct = total > 0 ? Math.round((segmented / total) * 100) : 0;
    const vlmSegmented = shots.filter((shot) => shot.segmented && shot.grounding_report?.source === "vlm").length;
    const nonVlmSegmented = shots.filter((shot) => shot.segmented && shot.grounding_report?.source !== "vlm").length;
    const eligible = shots.some((shot) => !shot.manual || includeManual);
    const locked = busy();
    const items = proposal?.decisions || [];
    const changed = items.filter((item) => item.action === "replace");
    const kept = items.filter((item) => item.action === "keep").length;
    const skipped = shots.length - changed.length - kept;
    const target = changed.find((item) => item.shot_id === selected) || changed[0];
    const previewShot = target && shots.find((shot) => shot.shot_id === target.shot_id);
    const modelName = writerModelName();
    return [
      h("div", {class: "pass-prep-grid"},
        renderGeometryStage(shots, locked),
        h("section", {class: "pass-stage-card", "aria-label": "Scene Segments"},
          h("div", {class: "pass-stage-head"},
            h("div", {class: "pass-stage-title"},
              h("span", {class: "pass-step-num", "aria-hidden": "true"}, "2"),
              h("div", {class: "pass-stage-text"},
                h("h3", {}, "Scene Segments (SAM 3.1)"),
                h("span", {class: "muted small"}, "Detect people, windows, lamps, and surfaces for masked effects."))),
            h("span", {class: segMissing === 0 ? "chip pass-chip-ok" : "chip"}, `${segmented} / ${total} ready`)),
          h("div", {class: "pass-meter"},
            h("div", {class: "pass-meter-meta small muted"},
              h("span", {}, vlmSegmented || nonVlmSegmented
                ? ["VLM-grounded: ", h("strong", {}, String(vlmSegmented)), " · Fallback: ", h("strong", {}, String(nonVlmSegmented))]
                : ["Segmented: ", h("strong", {}, `${segmented} of ${total} drawn shots`)]),
              segMissing ? h("span", {}, "Missing: ", h("strong", {}, String(segMissing))) : null),
            h("div", {class: "pass-progress", "aria-hidden": "true"},
              h("div", {class: "pass-progress-fill", style: {width: `${segPct}%`}}))),
          verifyMasksToggle(locked || !state.boot.gpu),
          h("div", {class: "pass-actions pass-stage-actions"},
            button(segmented ? `Segment missing (${segMissing})` : "Segment shots", () => api("segment", segmentPayload()),
              locked || segmented === shots.length || !state.boot.gpu, segMissing ? "btn-primary" : ""),
            nonVlmSegmented ? button(`Retry non-VLM (${nonVlmSegmented})`, () => api("segment", segmentPayload({only_fallback: true})),
              locked || !state.boot.gpu) : null,
            segmented ? button("Re-segment all", () => api("segment", segmentPayload({force: true})),
              locked || !state.boot.gpu) : null),
          renderBatchGroundingReport(shots))),
      h("section", {class: "pass-stage-card", "aria-label": "AI Effects Pass"},
        h("div", {class: "pass-stage-head"},
          h("div", {class: "pass-stage-title"},
            h("span", {class: "pass-step-num", "aria-hidden": "true"}, "3"),
            h("div", {class: "pass-stage-text"},
              h("h3", {}, "AI Effects Pass"),
              h("span", {class: "muted small"}, "Plan camera, atmosphere and 3D lighting for drawn shots. Masks enable local effects."))),
          h("div", {class: "pass-actions"},
            h("label", {class: "check"}, h("input", {type: "checkbox", checked: includeManual, disabled: locked,
              onchange: (event) => { includeManual = event.target.checked; render(true); }}), "Include manually edited shots"),
            button(modelName ? `Generate with ${modelName}` : "Generate with selected LLM",
              () => api("generate", {include_manual: includeManual, writer: selectedWriter()}), locked || !eligible, "btn-primary"))),
        h("details", {class: "more pass-external-chat", open: externalChatOpen || Boolean(pasted.trim()) || null},
          h("summary", {}, "Use another chat model"),
          h("div", {class: "more-body"},
            h("div", {class: "pass-actions"},
              button("Copy prompt", () => copy("prompt", {include_manual: includeManual}), locked || !eligible)),
            h("label", {class: "field"}, h("span", {class: "label"}, "Pasted effects reply"),
              h("textarea", {rows: 3, value: pasted, disabled: locked || !eligible, oninput: (event) => {
                pasted = event.target.value;
                $("check-effect-reply").disabled = !pasted.trim();
              }})),
            h("button", {type: "button", class: "btn btn-small", id: "check-effect-reply", disabled: locked || !eligible || !pasted.trim(),
              onclick: () => api("reply", {include_manual: includeManual, reply: pasted})}, "Preview pasted result"))),
        proposal ? h("section", {class: "pass-proposal"},
          h("div", {class: "pass-proposal-head"},
            h("div", {class: "pass-proposal-summary"},
              h("strong", {}, "Proposal review"),
              h("span", {class: "chip"}, `${changed.length} proposed`),
              h("span", {class: "chip chip-quiet"}, `${kept} kept · ${skipped} skipped`)),
            button(`Apply all (${changed.length})`, () => api("apply", {id: proposal.id}), locked || !changed.length, "btn-primary")),
          h("div", {class: "pass-proposal-split"},
            previewShot ? h("div", {class: "pass-proposal-stage"},
              h("div", {class: "pass-actions pass-proposal-bar"},
                h("select", {"aria-label": "Preview shot", onchange: (event) => { selected = event.target.value; frameTime = 0; render(true); }},
                  changed.map((item) => h("option", {value: item.shot_id, selected: item === target},
                    `Shot ${shots.find((shot) => shot.shot_id === item.shot_id).index + 1}`))),
                h("div", {class: "seg", role: "group", "aria-label": "Compare effects"},
                  h("button", {type: "button", "aria-pressed": String(!before), onclick: () => { if (before) { before = false; render(true); } }}, "Proposed"),
                  h("button", {type: "button", "aria-pressed": String(before), onclick: () => { if (!before) { before = true; render(true); } }}, "Current")),
                stillOf(previewShot)?.depth_url ? h("button", {
                  type: "button",
                  class: "btn btn-small pass-seg-toggle",
                  "aria-pressed": String(previewParallax),
                  title: "Move cursor over the preview to inspect 2.5D depth parallax",
                  onclick: () => { previewParallax = !previewParallax; render(true); },
                }, previewParallax ? "3D Look: On" : "3D Look") : null),
              preview(previewShot, before ? withMasks(previewShot, previewShot.effects ?? previewShot.default) : target.layers)) : null,
            h("div", {class: "pass-proposal-cards"},
              ...items.map((item) => {
                const shot = shots.find((entry) => entry.shot_id === item.shot_id);
                const current = shot ? (shot.effects ?? shot.default) : [];
                const isSelected = Boolean(target && item.shot_id === target.shot_id);
                return h("div", {class: `pass-proposal-card${isSelected ? " is-selected" : ""}`},
                  h("div", {class: "pass-proposal-card-head"},
                    item.action === "replace"
                      ? h("button", {
                        type: "button",
                        class: "pass-proposal-pick",
                        onclick: () => { selected = item.shot_id; frameTime = 0; render(true); },
                      }, `Shot ${shot ? shot.index + 1 : item.shot_id}`)
                      : h("strong", {}, `Shot ${shot ? shot.index + 1 : item.shot_id}`),
                    h("div", {class: "pass-actions"},
                      h("span", {class: `chip ${item.action === "replace" ? "" : "chip-quiet"}`},
                        item.action === "replace" ? "Proposed" : "Kept"),
                      shot ? button("Edit shot", () => open(shot), locked) : null)),
                  h("div", {class: "pass-proposal-row"},
                    h("span", {class: "label"}, "Now"),
                    h("span", {class: "effect-summary-chips"}, ...formatLayers(shot || {regions: []}, current, catalog))),
                  item.action === "replace" ? h("div", {class: "pass-proposal-row"},
                    h("span", {class: "label"}, "Suggest"),
                    h("span", {class: "effect-summary-chips"}, ...formatLayers(shot || {regions: []}, item.layers, catalog))) : null,
                  item.reason ? h("p", {class: "muted small"}, item.reason) : null);
              })))) : null),
    ];
  }

  function cameraUsageState(catalog, excludeSet = -1, excludeEffect = -1) {
    let baseLabel = "";
    let hasImpulse = false;
    for (let si = 0; si < draftSets.length; si++) {
      const presets = draftSets[si].presets;
      for (let ei = 0; ei < presets.length; ei++) {
        if (si === excludeSet && ei === excludeEffect) continue;
        const pid = presets[ei];
        const spec = catalog[pid];
        if (spec?.kind === "camera") {
          if (CAMERA_IMPULSE_IDS.has(pid)) hasImpulse = true;
          else if (!baseLabel) baseLabel = spec.label;
        }
      }
    }
    return { baseLabel, hasImpulse };
  }

  function blockedCameraPresetsFor(catalog, setMode, excludeSet = -1, excludeEffect = -1) {
    const blockedSet = new Set();
    if (setMode !== FULL_FRAME) {
      for (const [id, spec] of Object.entries(catalog)) {
        if (spec?.kind === "camera") blockedSet.add(id);
      }
      return blockedSet;
    }
    const { baseLabel, hasImpulse } = cameraUsageState(catalog, excludeSet, excludeEffect);
    for (const [id, spec] of Object.entries(catalog)) {
      if (spec?.kind !== "camera") continue;
      if (CAMERA_IMPULSE_IDS.has(id) ? hasImpulse : Boolean(baseLabel)) {
        blockedSet.add(id);
      }
    }
    return blockedSet;
  }

  function blockedKindsFor(catalog, setMode, excludeSet = -1, excludeEffect = -1) {
    const blocked = {};
    if (setMode !== FULL_FRAME) {
      blocked.camera = "Camera moves apply to Full frame only.";
    } else {
      const { baseLabel, hasImpulse } = cameraUsageState(catalog, excludeSet, excludeEffect);
      if (baseLabel && hasImpulse) {
        blocked.camera = `Already using ${baseLabel} + Impact shake on this shot.`;
      }
    }
    if (setMode === "behind") blocked.lighting = "Lighting effects do not support Behind mode.";
    return blocked;
  }

  function previewIcon() {
    const icon = h("span", {class: "pass-preview-pick-icon", "aria-hidden": "true"});
    icon.innerHTML = '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="1.5" y="1.5" width="5" height="5" rx="1"/><rect x="9.5" y="1.5" width="5" height="5" rx="1"/><rect x="1.5" y="9.5" width="5" height="5" rx="1"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/></svg>';
    return icon;
  }

  function openPresetPopup(shot, target, triggerEl) {
    const popup = presetDialog();
    if (!popup) return;
    stopPlayback();
    const catalog = state.boot.video.enhancement_presets;
    const maxLayers = state.boot.video.enhancement_max_layers || 16;
    const isNewSet = target.kind === "newSet";
    const isAddToSet = target.kind === "addToSet";
    const set = isNewSet ? null : draftSets[target.setIndex];
    const currentPreset = target.kind === "replace" ? (set?.presets[target.effectIndex] || "") : "";
    const usedPresets = new Set(draftSets.flatMap((entry, si) =>
      entry.presets.filter((_, ei) => target.kind !== "replace" || si !== target.setIndex || ei !== target.effectIndex)));
    const effSetMode = isNewSet ? FULL_FRAME : (set?.mode || FULL_FRAME);
    const exSet = target.kind === "replace" ? target.setIndex : -1;
    const exIdx = target.kind === "replace" ? target.effectIndex : -1;
    const blockedKinds = blockedKindsFor(catalog, effSetMode, exSet, exIdx);
    const blockedPresets = blockedCameraPresetsFor(catalog, effSetMode, exSet, exIdx);
    const firstUnblocked = ["camera", "atmosphere", "lighting"].find((kind) => !blockedKinds[kind]) || "atmosphere";
    const initialCategory = target.kind === "replace"
      ? (catalog[currentPreset]?.kind || firstUnblocked)
      : firstUnblocked;
    const title = isNewSet
      ? "Add effect set"
      : isAddToSet
        ? `Add effect · Set ${target.setIndex + 1}`
        : `Choose effect · Set ${target.setIndex + 1}`;
    const subtitle = isNewSet
      ? "Pick a first visual effect for this new set."
      : isAddToSet
        ? "Effects in the same set share the same target and intensity."
        : "Replace this effect in the set.";
    openEffectPresetPopup({
      h,
      dialog: popup,
      presets: catalog,
      title,
      subtitle,
      currentPreset,
      usedPresets,
      blockedKinds,
      blockedPresets,
      shotImage: rowOf(shot)?.image || "",
      initialCategory,
      onSelect: (id) => {
        if (isNewSet) {
          if (totalEffects() < maxLayers) draftSets.push({mode: FULL_FRAME, region_ids: [], presets: [id]});
        } else if (isAddToSet) {
          if (totalEffects() < maxLayers && set) set.presets.push(id);
        } else if (set) {
          set.presets[target.effectIndex] = id;
          pruneSetFields(set, catalog);
        }
        render(true);
      },
      restoreFocus: (picked) => {
        const modal = dialog();
        if (!modal?.open) return;
        if (picked) {
          const targetSet = isNewSet ? draftSets.length - 1 : target.setIndex;
          const targetEffect = isNewSet
            ? 0
            : isAddToSet
              ? (draftSets[targetSet]?.presets.length ?? 1) - 1
              : target.effectIndex;
          modal.querySelector(
            `.pass-set-card[data-set-index="${targetSet}"] .pass-effect-row[data-effect-index="${targetEffect}"] .pass-preview-pick`,
          )?.focus();
        } else if (triggerEl?.isConnected) {
          triggerEl.focus();
        }
      },
    });
  }

  function maskEditor(shot) {
    const isAdd = refine.mode === "add";
    const region = isAdd ? null : shot.regions.find((item) => item.id === refine.region);
    if (!isAdd && !region) return null;
    const color = isAdd ? regionColor(shot.regions.length) : regionColorMap(shot).get(region.id);
    const portrait = state.project.video.orientation === "portrait";
    const image = h("img", {src: rowOf(shot).image, alt: "Shot to segment"});
    let maskBox = null;
    const submitBtn = button(isAdd ? "Add segment" : "Update mask", async () => {
      if (isAdd) {
        const prevIds = new Set(shot.regions.map((item) => item.id));
        const result = await api("region", {
          shot_id: shot.shot_id,
          image: shot.image,
          label: refine.label,
          include: refine.include,
          exclude: refine.exclude,
        });
        if (result) {
          refine = {...refine, pendingFrom: prevIds, include: [], exclude: []};
          render(true);
        }
        return;
      }
      const result = await api("refine", {shot_id: shot.shot_id, image: shot.image, region_id: region.id,
        include: refine.include, exclude: refine.exclude});
      if (result) {
        refine = {...refine, include: [], exclude: []};
        render(true);
      }
    }, busy() || !refine.include.length, "btn-primary");

    const syncPoints = () => {
      if (!maskBox) return;
      for (const el of maskBox.querySelectorAll(".pass-point")) el.remove();
      for (const type of ["include", "exclude"]) {
        refine[type].forEach(([x, y], ptIdx) => {
          maskBox.append(h("span", {
            class: `pass-point ${type}`,
            title: "Click to remove point",
            style: {left: `${x * 100}%`, top: `${y * 100}%`},
            onclick: (ev) => {
              ev.stopPropagation();
              if (busy()) return;
              refine[type].splice(ptIdx, 1);
              syncPoints();
            },
          }, type === "include" ? "+" : "−"));
        });
      }
      submitBtn.disabled = busy() || !refine.include.length;
    };

    const addPoint = (event, type) => {
      if (busy()) return;
      const rect = image.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1 && refine[type].length < 32) {
        refine[type].push([x, y]);
        syncPoints();
      }
    };
    maskBox = h("div", {
      class: `pass-mask${portrait ? " portrait" : ""}`,
      onclick: (event) => addPoint(event, refine.type),
      oncontextmenu: (event) => { event.preventDefault(); addPoint(event, "exclude"); },
    }, image, isAdd ? null : h("div", {class: "pass-mask-overlay", "aria-hidden": "true",
      style: {"--seg-color": color || "var(--accent)", "--seg-mask": maskCssUrl(region.url)}}));
    syncPoints();
    return h("div", {class: "pass-proposal"},
      h("div", {class: "pass-mask-head"},
        h("span", {class: "pass-mask-title", style: color ? {"--seg-color": color} : undefined},
          h("span", {class: "pass-seg-dot", "aria-hidden": "true"}),
          h("span", {class: "pass-seg-text"}, isAdd ? "New segment" : `Refining: ${region.label} · ${region.position}`)),
        button("Done", () => { refine = null; render(true); }, busy())),
      isAdd ? h("input", {
        type: "text",
        class: "pass-mask-label",
        "aria-label": "Segment label",
        placeholder: "Label (optional, e.g. lantern)",
        maxLength: 48,
        value: refine.label,
        disabled: busy(),
        oninput: (event) => { refine.label = event.target.value; },
      }) : null,
      h("div", {class: "pass-actions"},
        h("select", {"aria-label": "Point type", onchange: (event) => { refine.type = event.target.value; }},
          h("option", {value: "include", selected: refine.type === "include"}, "Include point"),
          h("option", {value: "exclude", selected: refine.type === "exclude"}, "Exclude point")),
        button("Clear points", () => { refine.include = []; refine.exclude = []; syncPoints(); }, busy()),
        submitBtn),
      h("p", {class: "muted small"}, isAdd
        ? "Click to place point · click a point to remove it · right-click to exclude · then Add segment."
        : "Click to place point · click a point to remove it · right-click to exclude · then Update mask."),
      maskBox);
  }

  function renderRegionControls({shot, set, colors, regionMap, locked, select}) {
    if (set.mode === FULL_FRAME || !shot.regions.length) return null;
    const availableRegions = shot.regions.filter((region) => !set.region_ids.includes(region.id));
    let singleOrChips;
    if (set.region_ids.length === 1) {
      const regionId = set.region_ids[0];
      const regionSelect = select("Region", (event) => {
        set.region_ids = [event.target.value];
        render(true);
      }, shot.regions.map((region) => h("option", {
        value: region.id,
        selected: region.id === regionId,
      }, `${region.label} · ${region.position}`)));
      regionSelect.value = regionId;
      singleOrChips = h("div", {
        class: "pass-region-wrap",
        style: {"--seg-color": colors.get(regionId) || "var(--accent)"},
      }, h("span", {class: "pass-seg-dot", "aria-hidden": "true"}), regionSelect);
    } else {
      singleOrChips = h("div", {class: "pass-region-chips"},
        ...set.region_ids.map((rid) => {
          const region = regionMap.get(rid);
          if (!region) return null;
          return h("span", {
            class: "pass-region-chip",
            style: {"--seg-color": colors.get(rid) || "var(--accent)"},
            onmouseenter: () => setFocusRegions([rid]),
            onmouseleave: () => setFocusRegions(set.region_ids),
          },
          h("span", {class: "pass-seg-dot", "aria-hidden": "true"}),
          h("span", {class: "pass-seg-text"}, `${region.label} · ${region.position}`),
          h("button", {
            type: "button",
            class: "pass-region-remove",
            "aria-label": `Remove ${region.label}`,
            disabled: locked,
            onclick: () => {
              set.region_ids = set.region_ids.filter((id) => id !== rid);
              render(true);
            },
          }, "×"));
        }));
    }
    const addObjectSelect = availableRegions.length > 0
      ? select("Add object", (event) => {
        if (!event.target.value) return;
        set.region_ids.push(event.target.value);
        render(true);
      }, [
        h("option", {value: "", selected: true}, "+ Add object"),
        ...availableRegions.map((region) => h("option", {value: region.id}, `${region.label} · ${region.position}`)),
      ], {class: "pass-add-region"})
      : null;
    return h("div", {class: "pass-region-row"}, singleOrChips, addObjectSelect);
  }

  function renderEffectRow({shot, set, setIndex, presetId, effectIndex, catalog, locked, select}) {
    const spec = catalog[presetId];
    const blocked = blockedKindsFor(catalog, set.mode, setIndex, effectIndex);
    const blockedPresets = blockedCameraPresetsFor(catalog, set.mode, setIndex, effectIndex);
    const effectSelect = select("Effect", (event) => {
      set.presets[effectIndex] = event.target.value;
      pruneSetFields(set, catalog);
      render(true);
    }, EFFECT_CATEGORIES.map((cat) => {
      const catBlocked = Boolean(blocked[cat.id]);
      return h("optgroup", {label: cat.label, disabled: catBlocked},
        Object.entries(catalog)
          .filter(([, item]) => item.kind === cat.id)
          .map(([id, item]) => h("option", {
            value: id,
            selected: id === presetId,
            disabled: catBlocked || blockedPresets.has(id),
          }, item.label)));
    }));
    effectSelect.value = presetId;
    return h("div", {class: "pass-effect-row", "data-effect-index": String(effectIndex)},
      h("span", {class: `pass-kind-dot pass-kind-${spec.kind}`, "aria-hidden": "true"}),
      effectSelect,
      h("button", {
        type: "button",
        class: "btn btn-small pass-preview-pick",
        title: "Choose effect with visual previews",
        "aria-haspopup": "dialog",
        "aria-controls": "effect-preset-dialog",
        disabled: locked,
        onclick: (event) => openPresetPopup(shot, {kind: "replace", setIndex, effectIndex}, event.currentTarget),
      }, previewIcon(), "Previews"),
      set.presets.length > 1
        ? h("button", {
          type: "button",
          class: "btn btn-small btn-icon pass-effect-remove",
          "aria-label": `Remove ${spec.label}`,
          disabled: locked,
          onclick: () => {
            set.presets.splice(effectIndex, 1);
            pruneSetFields(set, catalog);
            render(true);
          },
        }, "×")
        : null);
  }

  function renderSetCard({shot, set, setIndex, catalog, colors, regionMap, locked, maxLayers, countEffects, swapSet}) {
    const hasCamera = set.presets.some((id) => catalog[id]?.kind === "camera");
    const hasLighting = set.presets.some((id) => catalog[id]?.kind === "lighting");
    const hasOverlay = set.presets.some((id) => catalog[id]?.kind !== "camera");
    const accentColor = setAccentColor(set, colors, catalog);
    const select = (name, onchange, options, extra = {}) =>
      h("select", {"aria-label": name, disabled: locked, onchange, ...extra}, options);
    const labeledSelect = (title, ariaLabel, currentValue, options, onValue) => {
      const el = select(ariaLabel, (event) => {
        onValue(event.target.value);
        render(true);
      }, options.map(([val, label]) => h("option", {value: val, selected: val === currentValue}, label)));
      el.value = currentValue;
      return h("label", {class: "pass-range"}, h("span", {class: "pass-range-head"}, h("span", {}, title)), el);
    };
    const regionLabelOpt = (region) => [region.id, `${region.label}${region.depth_m != null ? ` (${region.depth_m}m)` : ""}`];
    const updateFocusRegions = (first, second) => {
      const next = [first, second].filter(Boolean);
      set.focus_regions = next.length ? [...new Set(next)] : undefined;
    };

    const hasAtmo = set.presets.some((id) => catalog[id]?.kind === "atmosphere");
    const applyModes = [FULL_FRAME, ...(shot.regions.length ? ["emit", "inside", "outside", "behind"] : [])];
    const applySelect = select("Apply", (event) => {
      set.mode = event.target.value;
      pruneSetFields(set, catalog);
      if (set.mode !== FULL_FRAME && !set.region_ids.length && shot.regions.length) {
        set.region_ids = [shot.regions[0].id];
      }
      render(true);
    }, applyModes.map((way) => h("option", {
      value: way,
      selected: way === set.mode,
      disabled: (way !== FULL_FRAME && hasCamera) || (way === "behind" && hasLighting) || (way === "emit" && (!hasLighting || hasAtmo)),
    }, MODE_LABELS[way])));
    applySelect.value = set.mode;

    return h("div", {
      class: "pass-layer pass-layer-card pass-set-card",
      "data-set-index": String(setIndex),
      style: {"--set-color": accentColor},
      onmouseenter: set.region_ids.length ? () => setFocusRegions(set.region_ids) : undefined,
      onmouseleave: set.region_ids.length ? () => setFocusRegions(null) : undefined,
    },
    h("div", {class: "pass-set-head"},
      applySelect,
      h("span", {class: "pass-set-title"}, `Set ${setIndex + 1}`),
      h("span", {class: "spacer"}),
      button("↑", () => swapSet(setIndex, setIndex - 1), locked || setIndex === 0),
      button("↓", () => swapSet(setIndex, setIndex + 1), locked || setIndex === draftSets.length - 1),
      button("Remove", () => { draftSets.splice(setIndex, 1); render(true); }, locked)),
    hasCamera && shot.regions.length > 0
      ? h("p", {class: "muted small pass-set-hint"}, "Camera moves apply to Full frame only.")
      : null,
    renderRegionControls({shot, set, colors, regionMap, locked, select}),
    h("div", {class: "pass-effect-list"},
      ...set.presets.map((presetId, effectIndex) =>
        renderEffectRow({shot, set, setIndex, presetId, effectIndex, catalog, locked, select})),
      h("div", {class: "pass-set-actions"},
        h("button", {
          type: "button",
          class: "btn btn-small",
          "aria-haspopup": "dialog",
          "aria-controls": "effect-preset-dialog",
          disabled: locked || countEffects >= maxLayers,
          onclick: (event) => openPresetPopup(shot, {kind: "addToSet", setIndex}, event.currentTarget),
        }, "+ Add effect"))),
    hasOverlay ? h("div", {class: "pass-layer-ranges"},
      ...[["intensity", 1, 0.05, 1, (v) => `${Math.round(v * 100)}%`],
        ...(set.mode !== FULL_FRAME && set.mode !== "emit" && set.region_ids.length ? [["feather", 32, 1, 1, (v) => `${v} px`]] : [])]
        .map(([key, max, step, fallback, fmt]) => {
          const val = set[key] ?? fallback;
          const readout = h("span", {class: "mono small"}, fmt(val));
          return h("label", {class: "pass-range"},
            h("span", {class: "pass-range-head"}, h("span", {}, key), readout),
            h("input", {type: "range", min: 0, max, step, value: val, disabled: locked,
              oninput: (event) => { readout.textContent = fmt(Number(event.target.value)); },
              onchange: (event) => { set[key] = Number(event.target.value); render(true); }}));
        })) : null,
    set.presets.some((id) => DYNAMIC_LIGHT_PRESETS.has(id)) ? h("div", {class: "pass-layer-ranges"},
      labeledSelect("Light type", "Light type", set.light_type || "", LIGHT_TYPE_OPTIONS,
        (val) => { set.light_type = val || undefined; }),
      labeledSelect("Light color", "Light color", set.color || "",
        LIGHT_COLOR_OPTIONS.some(([val]) => val === (set.color || ""))
          ? LIGHT_COLOR_OPTIONS
          : [...LIGHT_COLOR_OPTIONS, [set.color, set.color]],
        (val) => { set.color = val || undefined; }),
      labeledSelect("Light level", "Light level", set.light_level || "", LIGHT_LEVEL_OPTIONS,
        (val) => { set.light_level = val || undefined; }),
      labeledSelect("Light motion", "Light motion", set.light_motion || "", LIGHT_MOTION_OPTIONS,
        (val) => { set.light_motion = val || undefined; })) : null,
    hasCamera ? h("div", {class: "pass-layer-ranges"},
      labeledSelect("Focus switch", "Focus switch", set.focus_pull || "", FOCUS_PULL_OPTIONS,
        (val) => { set.focus_pull = val || undefined; }),
      shot.regions.length ? labeledSelect("Focus start", "Focus start region", set.focus_regions?.[0] || "",
        [["", "Auto depth"], ...shot.regions.map(regionLabelOpt)],
        (val) => updateFocusRegions(val, set.focus_regions?.[1])) : null,
      shot.regions.length > 1 && set.focus_regions?.[0] ? labeledSelect("Focus end", "Focus end region", set.focus_regions?.[1] || "",
        [["", "Hold single"], ...shot.regions.filter((r) => r.id !== set.focus_regions?.[0]).map(regionLabelOpt)],
        (val) => updateFocusRegions(set.focus_regions?.[0], val)) : null) : null,
    set.presets.some((id) => ANCHORABLE_PRESETS.has(id)) ? (() => {
      const hasTrack = Array.isArray(set.light_track) && set.light_track.length >= 2;
      const hasChain = Array.isArray(set.light_regions) && set.light_regions.length >= 2;
      const addTrackPoint = () => {
        set.light_regions = undefined;
        if (!Array.isArray(set.light_track) || set.light_track.length < 2) {
          const start = Array.isArray(set.anchor) ? [set.anchor[0], set.anchor[1]] : [0.22, 0.36];
          const end = [round4(start[0] > 0.5 ? 0.22 : 0.78), round4(Math.min(0.82, start[1] + 0.08))];
          set.light_track = [start, end];
        } else if (set.light_track.length < 8) {
          const last = set.light_track[set.light_track.length - 1];
          set.light_track.push([round4(Math.min(0.92, Math.max(0.08, last[0] > 0.5 ? last[0] - 0.22 : last[0] + 0.22))), round4(last[1])]);
        }
        render(true);
      };
      const addChainRegion = (rid) => {
        if (!rid) return;
        set.light_track = undefined;
        const cur = Array.isArray(set.light_regions) ? [...set.light_regions] : [];
        if (cur.length < 6) {
          cur.push(rid);
          set.light_regions = cur;
        }
        render(true);
      };
      return h("div", {class: "pass-track-box"},
        h("div", {class: "pass-anchor-row"},
          h("span", {class: "muted small"}, hasTrack
            ? `Light track · ${set.light_track.length} waypoints (drag numbered pins on preview)`
            : hasChain
              ? `Object chain · ${set.light_regions.map((id) => regionMap.get(id)?.label || id).join(" → ")}`
              : set.anchor
                ? `Origin · ${Math.round(set.anchor[0] * 100)}%, ${Math.round(set.anchor[1] * 100)}% (drag pin on preview)`
                : "Origin · Auto (SAM / Depth) · drag pin on preview to reposition"),
          !hasTrack && !hasChain && set.anchor ? button("Auto origin", () => { set.anchor = undefined; set.anchor_z = undefined; render(true); }, locked) : null,
          button(hasTrack ? "+ Waypoint" : "+ Moving track", addTrackPoint, locked || (hasTrack && set.light_track.length >= 8)),
          hasTrack ? button("Clear track", () => { set.light_track = undefined; render(true); }, locked) : null),
        hasTrack ? h("div", {class: "pass-track-chips"},
          ...set.light_track.map((wp, idx) => h("span", {class: "pass-track-chip"},
            `${idx + 1} · ${Math.round(wp[0] * 100)}%, ${Math.round(wp[1] * 100)}%`,
            set.light_track.length > 2 ? h("button", {
              type: "button",
              class: "pass-chip-x",
              disabled: locked,
              title: `Remove waypoint ${idx + 1}`,
              onclick: () => { set.light_track.splice(idx, 1); render(true); },
            }, "×") : null))) : null,
        shot.regions.length >= 2 ? h("div", {class: "pass-chain-row"},
          select("Add object to light chain", (ev) => {
            addChainRegion(ev.target.value);
            ev.target.value = "";
          }, [
            h("option", {value: ""}, hasChain ? `+ Chain next object (${set.light_regions.length}/6)` : "+ Chain light across objects…"),
            ...shot.regions.map((reg) => h("option", {value: reg.id}, regionLabelOpt(reg)[1])),
          ], {disabled: locked || (hasChain && set.light_regions.length >= 6)}),
          hasChain ? button("Clear chain", () => { set.light_regions = undefined; render(true); }, locked) : null,
          ...(Array.isArray(set.light_regions) && set.light_regions.length ? [h("div", {class: "pass-track-chips"},
            ...set.light_regions.map((rid, idx) => h("span", {class: "pass-track-chip"},
              `${idx + 1}. ${regionMap.get(rid)?.label || rid}`,
              h("button", {
                type: "button",
                class: "pass-chip-x",
                disabled: locked,
                title: "Remove from chain",
                onclick: () => {
                  set.light_regions.splice(idx, 1);
                  if (set.light_regions.length === 0) set.light_regions = undefined;
                  render(true);
                },
              }, "×"))))] : [])) : null);
    })() : null);
  }

  function renderShotEnhance({shot, catalog, colors, regionMap, locked, rowKey, chatOpen}) {
    const modelName = writerModelName();
    const currentDraft = () => setsToLayers(draftSets, catalog);
    const proposal = shot.proposal;
    const addedRegions = (proposal?.added_regions || []).map((id) => regionMap.get(id)).filter(Boolean);
    const pasteBtn = h("button", {
      type: "button",
      class: "btn btn-small",
      disabled: locked || !shotPasted.trim(),
      onclick: () => {
        showBeforeProposal = false;
        api("shot/reply", {...rowKey, draft_effects: currentDraft(), direction: shotDirection, reply: shotPasted});
      },
    }, "Preview pasted reply");

    return h("div", {class: "pass-shot-ai"},
      h("div", {class: "pass-shot-ai-head"},
        h("strong", {}, "Enhance this shot"),
        h("span", {class: "muted small"}, state.boot.gpu
          ? "Uses shot image, depth & SAM segments · adds object segments when needed"
          : "Uses shot image & cached depth/segments")),
      h("div", {class: "pass-shot-ai-row"},
        h("input", {
          type: "text",
          class: "pass-shot-direction",
          "aria-label": "Enhancement direction",
          placeholder: "Optional direction (e.g. mist behind subject, warm glow on lantern)",
          maxLength: 400,
          value: shotDirection,
          disabled: locked,
          oninput: (event) => { shotDirection = event.target.value; },
        }),
        button(
          modelName ? `Enhance with ${modelName}` : "Enhance with selected LLM",
          () => {
            showBeforeProposal = false;
            api("shot/generate", {
              ...rowKey,
              draft_effects: currentDraft(),
              direction: shotDirection,
              writer: selectedWriter(),
            });
          },
          locked,
          "pass-shot-enhance-btn",
        )),
      proposal ? h("div", {class: "pass-shot-banner", role: "status"},
        h("div", {class: "pass-shot-banner-head"},
          h("strong", {}, proposal.action === "replace" ? "Suggested enhancement loaded" : "Writer kept current effects"),
          h("div", {class: "pass-actions"},
            proposal.action === "replace" && beforeProposalSets
              ? button(showBeforeProposal ? "Show suggestion" : "Compare before", () => {
                showBeforeProposal = !showBeforeProposal;
                render(true);
              }, locked)
              : null,
            button("Discard", async () => {
              if (beforeProposalSets) draftSets = cloneSets(beforeProposalSets);
              showBeforeProposal = false;
              await api("shot", {...rowKey, dismiss_proposal: true});
            }, locked))),
        proposal.summary ? h("p", {class: "muted small pass-shot-summary"}, proposal.summary) : null,
        addedRegions.length ? h("div", {class: "pass-proposal-row"},
          h("span", {class: "label"}, "New segments"),
          h("span", {class: "pass-seg-list"}, ...addedRegions.map((region) => h("span", {
            class: "pass-seg-chip",
            style: {"--seg-color": colors.get(region.id) || "var(--accent)"},
          }, h("span", {class: "pass-seg-dot", "aria-hidden": "true"}), h("span", {class: "pass-seg-text"}, `+ ${region.label}`))))) : null,
        ...(proposal.warnings || []).map((warning) => h("p", {class: "muted small pass-shot-summary"}, warning))) : null,
      h("details", {class: "more pass-shot-chat", open: chatOpen || null},
        h("summary", {}, "Use another chat model"),
        h("div", {class: "more-body"},
          h("div", {class: "pass-actions"},
            button("Copy shot prompt", () => copy("shot/prompt", {
              ...rowKey,
              draft_effects: currentDraft(),
              direction: shotDirection,
            }), locked)),
          h("label", {class: "field"},
            h("span", {class: "label"}, "Pasted shot reply"),
            h("textarea", {
              rows: 3,
              value: shotPasted,
              disabled: locked,
              placeholder: '{"revision": "...", "shot_id": "...", "action": "replace", "effects": [...]}',
              oninput: (event) => {
                shotPasted = event.target.value;
                pasteBtn.disabled = locked || !shotPasted.trim();
              },
            })),
          pasteBtn)));
  }

  function edit(shot, chatOpen = false) {
    const catalog = state.boot.video.enhancement_presets;
    const maxLayers = state.boot.video.enhancement_max_layers || 16;
    const locked = busy();
    const canRefine = Boolean(state.boot.gpu);
    const colors = regionColorMap(shot);
    const regionMap = new Map((shot.regions || []).map((region) => [region.id, region]));
    const rowKey = {shot_id: shot.shot_id, image: shot.image};
    const swapSet = (index, other) => {
      [draftSets[index], draftSets[other]] = [draftSets[other], draftSets[index]];
      render(true);
    };
    const flatLayers = setsToLayers(draftSets, catalog);
    const previewLayers = showBeforeProposal && beforeProposalSets
      ? setsToLayers(beforeProposalSets, catalog)
      : flatLayers;
    const countEffects = flatLayers.length;
    const hasDepth = Boolean(stillOf(shot)?.depth_url);
    const hasBackground = Boolean(stillOf(shot)?.background_url);
    const bgDisabled = Boolean(stillOf(shot)?.background_disabled);
    const bgStatus = stillOf(shot)?.background_status || (bgDisabled ? "disabled" : hasBackground ? "ready" : "missing");
    const bgReason = stillOf(shot)?.background_outdated_reason || null;
    const bgMaskSource = stillOf(shot)?.background_mask_source || null;
    const BG_REASON_LABELS = {
      still_changed: "Still image changed since plate was generated",
      depth_changed: "Depth map changed since plate was generated",
      segments_added: "SAM 3.1 segments were added after plate was generated",
      segments_changed: "SAM 3.1 segments changed since plate was generated",
      normal_changed: "Surface normals changed since plate was generated",
      model_changed: "Moebius model version changed since plate was generated",
    };
    const bgChipClass = bgStatus === "ready" ? "chip pass-chip-ok"
      : bgStatus === "outdated" ? "chip pass-chip-warn"
        : "chip chip-quiet";
    const bgChipText = bgStatus === "ready" ? "3D BG: Ready"
      : bgStatus === "outdated" ? "3D BG: Outdated"
        : bgStatus === "disabled" ? "3D BG: Standard"
          : "3D BG: Missing";
    const bgChipTitle = bgStatus === "outdated"
      ? (BG_REASON_LABELS[bgReason] || "Inputs changed since this 3D background was generated")
      : bgMaskSource
        ? `Server-side Moebius clean plate (${bgMaskSource})`
        : "Optional server-side Moebius clean background plate for 3D Look";
    const hasNormal = Boolean(stillOf(shot)?.normal_url);
    const boot = state.boot.video || {};
    const video = state.project?.video || {};
    const depthModel = video.depth_model || boot.default_depth_model || "moge3-vitg";
    const normalModel = video.normal_model || boot.default_normal_model || "moge3-vitg";
    const normalEnabled = normalModel !== "off";
    const sharedMoge = depthModel === "moge3-vitg" && normalModel === "moge3-vitg";
    const needDepth = !hasDepth;
    const needNormal = normalEnabled && !hasNormal;
    return [
      h("div", {class: "effects-picker-body pass-edit-grid"},
        h("section", {class: "effect-preview", "aria-label": "Layer preview"},
          h("div", {class: "effect-options-controls"},
            h("strong", {}, `Shot ${shot.index + 1}`),
            h("div", {class: "pass-preview-toggles"},
              hasDepth ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(previewParallax),
                title: "Move cursor over the preview to inspect continuous Depth+Normal 2.5D parallax",
                onclick: () => { previewParallax = !previewParallax; render(true); }},
              previewParallax ? "3D Look: On" : "3D Look") : null,
              hasDepth ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle",
                "aria-pressed": String(previewFocus && !layerDiagnostic), disabled: Boolean(layerDiagnostic),
                title: "Toggle lens blur for this preview only",
                onclick: () => { previewFocus = !previewFocus; render(true); }},
              previewFocus && !layerDiagnostic ? "Focus: On" : "Focus: Off") : null,
              hasDepth ? h("label", {class: "small"}, "Inspect ", h("select", {"aria-label": "3D Look diagnostics",
                onchange: event => {
                  layerDiagnostic = Number(event.target.value);
                  if (layerDiagnostic) {
                    previewParallax = true;
                    previewLightProbe = showDepth = showNormal = showSegments = showSplitWipe = false;
                  }
                  render(true);
                }}, ["Final image", "Warp depth", "Focus map", "3D normals", "Clean plate"].map((label, i) =>
                  h("option", {value: String(i), selected: layerDiagnostic === i}, label)))) : null,
              hasDepth ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(previewLightProbe),
                title: "Sweep a 3D cursor light across the depth map to inspect 3D relief & shadows",
                onclick: () => { layerDiagnostic = 0; previewLightProbe = !previewLightProbe; render(true); }},
              previewLightProbe ? "3D Light: On" : "3D Light") : null,
              hasDepth ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(showDepth),
                onclick: () => { layerDiagnostic = 0; showDepth = !showDepth; if (showDepth) showNormal = false; render(true); }},
              showDepth ? "Hide depth" : "Show depth") : null,
              hasNormal ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(showNormal),
                onclick: () => { layerDiagnostic = 0; showNormal = !showNormal; if (showNormal) showDepth = false; render(true); }},
              showNormal ? "Hide normals" : "Show normals") : null,
              shot.regions.length ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(showSegments),
                onclick: () => { layerDiagnostic = 0; showSegments = !showSegments; render(true); }},
              showSegments ? `Hide segments (${shot.regions.length})` : `Show segments (${shot.regions.length})`) : null,
              h("button", {type: "button", class: "btn btn-small pass-seg-toggle", "aria-pressed": String(showSplitWipe),
                title: "Compare raw still (left) against live WebGPU VFX stack (right)",
                onclick: () => { layerDiagnostic = 0; showSplitWipe = !showSplitWipe; render(true); }},
              showSplitWipe ? "Exit A/B" : "A/B Wipe"))),
          preview(shot, withMasks(shot, previewLayers), {editableSets: draftSets, catalog}),
          showSplitWipe ? h("label", {class: "pass-ab-slider-row"},
            h("span", {class: "small muted"}, "A/B Wipe"),
            h("input", {
              type: "range", min: 0, max: 100, step: 1, value: splitWipePct,
              "aria-label": "A/B split wipe position",
              oninput: (e) => {
                splitWipePct = Number(e.target.value);
                const rawEl = dialog()?.querySelector(".pass-ab-raw");
                const lineEl = dialog()?.querySelector(".pass-ab-line");
                if (rawEl) rawEl.style.clipPath = `inset(0 ${100 - splitWipePct}% 0 0)`;
                if (lineEl) lineEl.style.left = `${splitWipePct}%`;
              },
            })) : null,
          h("div", {class: "pass-maps-strip"},
            h("div", {class: "pass-maps-pills"},
              h("span", {class: "label"}, "3D Maps"),
              h("span", {class: hasDepth ? "chip pass-chip-ok" : "chip pass-chip-warn"}, hasDepth ? "Depth: Ready" : "Depth: Missing"),
              h("span", {class: !normalEnabled ? "chip chip-quiet" : hasNormal ? "chip pass-chip-ok" : "chip pass-chip-warn"},
                !normalEnabled ? "Normals: Off" : hasNormal ? "Normals: Ready" : "Normals: Missing"),
              hasDepth ? h("span", {class: bgChipClass, title: bgChipTitle}, bgChipText) : null),
            canRefine ? h("div", {class: "pass-actions"},
              (needDepth || needNormal) && sharedMoge && generateDepth
                ? button("Generate depth & normals", () => generateDepth({image: shot.image}), locked)
                : [
                  needDepth && generateDepth ? button("Generate depth", () => generateDepth({image: shot.image}), locked) : null,
                  needNormal && generateNormal ? button("Generate normals", () => generateNormal({image: shot.image}), locked) : null,
                ],
              hasDepth ? (
                bgStatus === "missing"
                  ? button("Generate 3D background", () => api("background", {...rowKey, enabled: true}), locked)
                  : bgStatus === "disabled"
                    ? button("Enable 3D background", () => api("background", {...rowKey, enabled: true}), locked)
                    : bgStatus === "outdated"
                      ? [
                        button("Regenerate 3D background", () => api("background", {...rowKey, enabled: true, force: true}), locked, "btn-primary"),
                        button("Use standard fill", () => api("background", {...rowKey, enabled: false}), locked),
                      ]
                      : [
                        button("Regenerate 3D background", () => api("background", {...rowKey, enabled: true, force: true}), locked),
                        button("Use standard fill", () => api("background", {...rowKey, enabled: false}), locked),
                      ]
              ) : null) : null),
          shot.regions.length || canRefine ? h("div", {class: "pass-segments"},
            h("div", {class: "pass-segments-head"},
              h("span", {class: "label"}, `Segments (${shot.regions.length})`),
              h("span", {class: "muted small"}, !shot.segmented
                ? (canRefine ? "Not segmented yet · segment now or enhance to auto-segment" : "Not segmented yet")
                : shot.regions.length
                  ? (canRefine ? "Hover to highlight · click to refine" : "Hover to highlight")
                  : "No auto-detected segments · add one with points")),
            h("div", {class: "pass-seg-list"},
              ...shot.regions.map((region, index) => h("button", {
                type: "button",
                class: "pass-seg-chip",
                style: {"--seg-color": regionColor(index)},
                title: `${region.label} · ${region.position}`,
                disabled: locked,
                "aria-pressed": canRefine ? String(refine?.mode === "refine" && refine?.region === region.id) : undefined,
                onmouseenter: () => setFocusRegions(region.id),
                onmouseleave: () => setFocusRegions(null),
                onfocus: () => setFocusRegions(region.id),
                onblur: () => setFocusRegions(null),
                onclick: canRefine ? () => {
                  refine = refine?.mode === "refine" && refine?.region === region.id
                    ? null
                    : {mode: "refine", region: region.id, type: "include", include: [], exclude: []};
                  render(true);
                } : undefined,
              },
              h("span", {class: "pass-seg-dot", "aria-hidden": "true"}),
              h("span", {class: "pass-seg-text"}, region.label),
              h("span", {class: "pass-seg-pos"}, `· ${region.position}`))),
              shot.segmented && canRefine ? h("button", {
                type: "button",
                class: "pass-seg-chip pass-seg-add",
                disabled: locked || shot.regions.length >= MAX_TOTAL_REGIONS,
                "aria-pressed": String(refine?.mode === "add"),
                onclick: () => {
                  refine = refine?.mode === "add"
                    ? null
                    : {mode: "add", region: null, label: "", type: "include", include: [], exclude: []};
                  render(true);
                },
              }, "+ Add segment") : null),
            canRefine ? h("div", {class: "pass-actions"},
              !shot.segmented
                ? button("Segment shot", () => api("segment", segmentPayload(rowKey)), locked)
                : button("Re-segment shot", () => api("segment", segmentPayload({...rowKey, force: true})), locked),
              verifyMasksToggle(locked)) : null,
            renderShotGroundingReport(shot.grounding_report)) : null,
          refine ? maskEditor(shot) : null),
        h("section", {class: "pass-layers-col", "aria-label": "Effect sets"},
          renderShotEnhance({shot, catalog, colors, regionMap, locked, rowKey, chatOpen}),
          h("div", {class: "effect-options-controls"},
            h("span", {class: "muted small"},
              `${draftSets.length} ${draftSets.length === 1 ? "set" : "sets"} · ${countEffects} / ${maxLayers} effects`),
            h("button", {
              type: "button",
              class: "btn btn-small",
              "aria-haspopup": "dialog",
              "aria-controls": "effect-preset-dialog",
              disabled: locked || countEffects >= maxLayers,
              onclick: (event) => openPresetPopup(shot, {kind: "newSet"}, event.currentTarget),
            }, "+ Add effect set")),
          draftSets.length ? null : h("p", {class: "muted small"}, "No effect sets. The still plays as is."),
          ...draftSets.map((set, setIndex) =>
            renderSetCard({shot, set, setIndex, catalog, colors, regionMap, locked, maxLayers, countEffects, swapSet})),
          h("div", {class: "pass-actions pass-layer-foot"},
            button("Reset to planned effects", async () => { if (await api("shot", {...rowKey, reset: true})) dialog().close(); }, locked),
            button("Save shot effects", async () => {
              if (await api("shot", {...rowKey, effects: setsToLayers(draftSets, catalog)})) dialog().close();
            }, locked, "btn-primary"))))
    ];
  }

  function render(force = false) {
    const modal = dialog();
    if (!modal?.open) return;
    if (project !== state.project.name || !panel()) { stopPlayback(); closePresetDialog(); modal.close(); return; }
    if (!force && presetDialog()?.open) return;
    if (!force && modal.contains?.(document.activeElement) && document.activeElement.matches("textarea, input[type='text']")) return;
    const shot = panel().shots.find((item) => item.shot_id === selected);
    const run = state.videoRun;
    const running = run?.active && ["segment_effects", "enhance_effects", "refine_effect_mask", "depth", "normal", "background"].includes(run.kind);
    if (mode === "edit" && shot) {
      syncShotProposal(shot, state.boot.video.enhancement_presets);
      if (refine?.mode === "add" && refine.pendingFrom) {
        const added = shot.regions.find((region) => !refine.pendingFrom.has(region.id));
        if (added) {
          refine = {mode: "refine", region: added.id, type: "include", include: [], exclude: []};
        } else if (!running) {
          delete refine.pendingFrom;
        }
      }
    }
    const scroll = modal.querySelector(".style-body")?.scrollTop ?? 0;
    const chatOpen = Boolean(modal.querySelector(".pass-shot-chat")?.open);
    const externalChatOpen = Boolean(modal.querySelector(".pass-external-chat")?.open);
    const releasePreview = () => {
      stopPlayback();
      previewInteractor?.unbind?.();
      previewInteractor = null;
      clearEffectPreview(modal.querySelector(".pass-preview canvas.still-effects"));
    };
    releasePreview();
    const hasDraftChanges = () => {
      if (mode !== "edit" || !shot || !draftSets) return false;
      const catalog = state.boot.video.enhancement_presets || {};
      const saved = setsToLayers(layersToSets(shot.effects ?? shot.default, catalog), catalog);
      const current = setsToLayers(draftSets, catalog);
      return JSON.stringify(saved) !== JSON.stringify(current);
    };
    const dirty = hasDraftChanges();
    const closeDialog = () => {
      if (hasDraftChanges() && typeof confirm === "function" && !confirm("Discard unsaved visual effects changes for this shot?")) return;
      stopPlayback();
      closePresetDialog();
      modal.close();
    };
    const totalShots = panel()?.shots?.length || 0;
    const shotRow = mode === "edit" && shot ? rowOf(shot) : null;
    const formatSpan = (row) => (row && Number.isFinite(row.start) && Number.isFinite(row.end))
      ? `${row.start.toFixed(1)}s – ${row.end.toFixed(1)}s`
      : "";
    modal.replaceChildren(h("div", {class: "library-head pass-modal-head"},
      mode === "edit" && shot && totalShots > 1
        ? button("← All shots", () => {
          if (hasDraftChanges() && typeof confirm === "function" && !confirm("Leave this shot and discard unsaved effect changes?")) return;
          stopPlayback();
          mode = "batch";
          refine = null;
          render(true);
        }, running) : null,
      h("div", {class: "pass-modal-title-wrap"},
        h("div", {class: "pass-modal-title-row"},
          h("h2", {id: "effect-pass-title"}, mode === "edit" && shot ? `Shot ${shot.index + 1} effects` : "Enhance visual effects"),
          mode === "edit" && shotRow && formatSpan(shotRow)
            ? h("span", {class: "chip num"}, formatSpan(shotRow))
            : (mode !== "edit" ? h("span", {class: "chip num"}, `${totalShots} drawn ${totalShots === 1 ? "shot" : "shots"}`) : null),
          dirty ? h("span", {class: "chip pass-chip-warn"}, "Unsaved") : null),
        mode !== "edit"
          ? h("span", {class: "muted small"}, "Prepare 3D geometry and scene segments on demand, then generate or review layered effects.")
          : null),
      h("span", {class: "spacer"}),
      mode === "edit" && shot && openQuickPicker && !running
        ? button("Quick presets…", () => {
          if (hasDraftChanges() && typeof confirm === "function" && !confirm("Switch to Quick presets and discard unsaved layer edits?")) return;
          stopPlayback();
          closePresetDialog();
          modal.close();
          openQuickPicker(rowOf(shot), shot);
        })
        : null,
      running ? button("Interrupt", interrupt) : null,
      button("Close", closeDialog)),
    h("div", {class: "style-body pass-body"},
      running ? h("p", {role: "status"}, run.status) : null,
      ...(mode === "edit" && shot ? edit(shot, chatOpen) : batch(externalChatOpen))));
    modal.oncancel = (event) => {
      event.preventDefault();
      closeDialog();
    };
    modal.onclose = () => { releasePreview(); closePresetDialog(); };
    modal.querySelector(".style-body").scrollTop = scroll;
  }

  return {open, render};
}
