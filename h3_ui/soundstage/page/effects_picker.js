import {clearEffectPreview, paintDepthVisualization, paintEffectPreview, paintNormalVisualization, preloadEffectDepths, preloadEffectNormals, preloadRegionMasks} from "./effects.js";
import {createStageInteractor} from "./stage_interact.js";

const CATEGORIES = [
  {id: "camera", label: "Camera movement", scene: "Forest bridge"},
  {id: "atmosphere", label: "Atmosphere", scene: "Twilight street"},
  {id: "lighting", label: "Lighting & framing", scene: "Lantern-lit cabin"},
];
export const EFFECT_CATEGORIES = CATEGORIES;
const DURATION = 3;
const FLASHING = new Set(["lightning", "flash"]);
const demo = (kind) => new URL(`./effect-demo-${kind}.webp`, import.meta.url).href;

function previewTime(effects) {
  if (effects.includes("flash")) return 0.04;
  if (effects.includes("lightning")) return 0.12;
  if (effects.includes("impact_shake")) return 0.07;
  if (effects.includes("rack_focus")) return 0.15;
  if (effects.includes("dolly_focus")) return 0.9;
  if (effects.includes("look_3d")) return 1.2;
  return 1.8;
}

function paintCardPreview(overlay, still, id, time) {
  const effect = id ? [id] : [];
  paintEffectPreview(overlay, still, effect, time, DURATION);
  if (id === "vignette") overlay.style.opacity = String(Math.min(1, time / 0.6));
}

function cardPlayback(kind, id) {
  return {loops: (kind === "camera" && id !== "subtle_sway") || id === "vignette", once: FLASHING.has(id)};
}

function createHoverController(canPlay) {
  let hover = null;

  function stopHover() {
    if (!hover) return;
    cancelAnimationFrame(hover.frame);
    hover.card.removeAttribute("data-playing");
    hover.paint(hover.posterTime);
    hover = null;
  }

  async function playHover(event, still, paint, posterTime, {loops, once}) {
    if (event.pointerType === "touch" || !canPlay()) return;
    stopHover();
    const preview = {card: event.currentTarget, paint, posterTime, frame: 0};
    hover = preview;
    try {
      if (!still.complete || !still.naturalWidth) await still.decode();
    } catch {
      if (hover === preview) stopHover();
      return;
    }
    if (hover !== preview) return;

    const started = performance.now();
    const tick = (now) => {
      if (hover !== preview) return;
      const elapsed = Math.max(0, (now - started) / 1000);
      const time = loops ? elapsed % DURATION : elapsed;
      paint(once ? Math.min(DURATION, time) : time);
      if (!once || elapsed < DURATION) preview.frame = requestAnimationFrame(tick);
      else preview.card.removeAttribute("data-playing");
    };
    preview.card.setAttribute("data-playing", "");
    paint(0);
    preview.frame = requestAnimationFrame(tick);
  }

  return {playHover, stopHover};
}

function buildEffectCard(h, {
  id,
  preset,
  kind,
  imageSrc,
  className = "style-card effect-choice",
  frameClassName = "effect-preview-frame",
  badges = null,
  pressed = undefined,
  disabled = false,
  playHover,
  stopHover,
  onclick,
}) {
  const still = h("img", {src: imageSrc, alt: "", loading: "lazy"});
  const overlay = h("canvas", {width: 256, height: 144, "aria-hidden": "true"});
  const posterTime = previewTime(id ? [id] : []);
  const paint = (time) => paintCardPreview(overlay, still, id, time);
  const playback = cardPlayback(kind, id);
  if (id) paint(posterTime);
  const canHover = Boolean(id && !disabled);
  return h("button", {
    type: "button",
    class: className,
    "data-effect": id,
    "aria-label": preset.label,
    "aria-description": preset.description,
    ...(pressed !== undefined ? {"aria-pressed": String(pressed)} : {}),
    ...(disabled ? {disabled: true} : {}),
    onpointerenter: canHover ? (event) => playHover(event, still, paint, posterTime, playback) : null,
    onpointerleave: canHover ? stopHover : null,
    onpointercancel: canHover ? stopHover : null,
    onclick,
  },
  h("span", {class: frameClassName, "aria-hidden": "true"}, still, overlay, badges),
  h("strong", {class: "style-name"}, preset.label),
  h("span", {class: "muted small"}, preset.description));
}

export function openEffectsPicker({h, dialog, row, orientation, presets, depthUrl = null, depthMeta = null, normalUrl = null, backgroundUrl = null, regions = null, openEnhanceEditor = null, save, restoreFocus}) {
  const IMPULSE_ID = "impact_shake";
  const initial = row.effects || [];
  const selected = new Map(
    initial.filter((id) => id !== IMPULSE_ID && presets[id]?.kind).map((id) => [presets[id].kind, id])
  );
  let impulseSelected = initial.includes(IMPULSE_ID) && presets[IMPULSE_ID] ? IMPULSE_ID : "";
  const choices = Object.entries(presets);
  let category = CATEGORIES.find(({id}) => selected.has(id) || (id === 'camera' && impulseSelected)) || CATEGORIES[0];
  let saving = false;
  let frame = null;
  let sourceReady = false;
  let sourceRequest = 0;
  let showDepth = false;
  let depthPainted = false;
  let showNormal = false;
  let normalPainted = false;
  let previewParallax = false;
  const motion = window.matchMedia?.("(prefers-reduced-motion: reduce)");

  const title = h("h2", {id: "effects-title"}, `Visual effects · Shot ${row.index + 1}`);
  const enhanceBtn = openEnhanceEditor ? h("button", {
    type: "button",
    class: "btn btn-small pass-shot-enhance-btn",
    onclick: () => {
      dialog.close();
      openEnhanceEditor({initial, selected: effects()});
    },
  }, "3D controls & layers…") : null;
  const close = h("button", {type: "button", class: "btn btn-icon", "aria-label": "Close",
    onclick: () => dialog.close()}, "×");
  const chips = h("div", {class: "effect-summary-chips", "aria-live": "polite"});
  const image = h("img", {alt: ""});
  const canvas = h("canvas", {width: 640, height: 360, "aria-hidden": "true"});
  const depthCanvas = depthUrl ? h("canvas", {class: "pass-depth-overlay", "aria-hidden": "true"}) : null;
  const normalCanvas = normalUrl ? h("canvas", {class: "pass-normal-overlay", "aria-hidden": "true"}) : null;
  const stage = h("div", {class: "effect-preview-frame", "data-show-depth": "false", "data-show-normal": "false"}, image, canvas, depthCanvas, normalCanvas);
  const parallaxToggle = depthUrl ? h("button", {
    type: "button",
    class: "btn btn-small pass-seg-toggle",
    "aria-pressed": "false",
    title: "Move cursor over the shot preview to inspect 2.5D depth parallax",
    onclick: toggleParallax,
  }, "3D Look") : null;
  const depthToggle = depthUrl ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle",
    "aria-pressed": "false", onclick: toggleDepth}, "Show depth") : null;
  const normalToggle = normalUrl ? h("button", {type: "button", class: "btn btn-small pass-seg-toggle",
    "aria-pressed": "false", onclick: toggleNormal}, "Show normals") : null;
  const shotLabel = `Shot ${row.index + 1}`;
  const shotOption = h("option", {value: "shot", selected: Boolean(row.image), disabled: !row.image},
    row.image ? shotLabel : `${shotLabel} · No image yet`);
  const source = h("select", {onchange: loadPreviewSource}, shotOption,
    ...CATEGORIES.map(({id, scene}) => h("option",
      {value: id, selected: !row.image && id === category.id}, `Demo · ${scene}`)));
  const play = h("button", {type: "button", class: "btn btn-small", onclick: playPreview}, "Play preview");
  const scrubber = h("input", {type: "range", min: 0, max: DURATION, step: 0.005, value: 0,
    "aria-label": "Preview position", oninput: scrubPreview});
  const timeLabel = h("span", {class: "mono small muted effect-time"}, `0.0 s / ${DURATION.toFixed(1)} s`);
  const timeline = h("div", {class: "effect-timeline"}, play, scrubber, timeLabel);
  const hint = h("p", {class: "muted small effect-preview-hint"});
  const sourceStatus = h("p", {class: "muted small effect-preview-hint", role: "status"});
  const grid = h("div", {class: "effect-picker-grid", role: "group"});
  const hoverToggle = h("input", {type: "checkbox", checked: true,
    onchange: () => { if (!hoverToggle.checked) stopHover(); }});
  const {playHover, stopHover} = createHoverController(() => hoverToggle.checked && !saving);
  const tabs = CATEGORIES.map((option) => h("button", {type: "button", "data-kind": option.id,
    "aria-label": option.label,
    onclick: () => {
      if (category === option) return;
      category = option;
      renderChoices();
    }}, h("span", {class: "effect-tab-label"}, option.label),
    h("span", {class: "effect-tab-sub", "aria-hidden": "true"}, "None")));
  const reset = h("button", {type: "button", class: "btn", disabled: true, onclick: resetEffects}, "Reset");
  const cancel = h("button", {type: "button", class: "btn", onclick: () => dialog.close()}, "Cancel");
  const apply = h("button", {type: "button", class: "btn btn-primary", disabled: true, onclick: applyEffects}, "Apply effects");
  const error = h("span", {class: "error small", role: "alert"});

  function effects() {
    const out = [];
    if (selected.get("camera")) out.push(selected.get("camera"));
    if (impulseSelected) out.push(impulseSelected);
    if (selected.get("atmosphere")) out.push(selected.get("atmosphere"));
    if (selected.get("lighting")) out.push(selected.get("lighting"));
    return out;
  }

  function stopPreview() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = "Play preview";
  }

  const onWebGpuReady = () => {
    if (dialog.open && sourceReady && source.value === "shot") setTime(Number(scrubber.value));
  };

  const pickerShotView = () => ({
    shot_id: row.shot_id ?? row.index,
    index: row.index,
    url: row.image || "",
    depth_url: depthUrl,
    depth_meta: depthMeta,
    background_url: backgroundUrl,
    normal_url: normalUrl,
    regions,
  });
  const pickerInteractor = depthUrl ? createStageInteractor({
    getShot: pickerShotView,
    getStill: () => image,
    isEnabled: () => Boolean(dialog.open && !saving && sourceReady && source.value === "shot"),
    onUpdate: () => { if (dialog.open && sourceReady && source.value === "shot") setTime(Number(scrubber.value)); },
    initialMode: "off",
    initialParallax: false,
  }) : null;
  pickerInteractor?.bind(stage);

  function setTime(seconds) {
    const clamped = Math.min(DURATION, Math.max(0, seconds));
    scrubber.value = String(clamped);
    timeLabel.textContent = `${clamped.toFixed(1)} s / ${DURATION.toFixed(1)} s`;
    if (sourceReady) {
      const isShot = source.value === "shot";
      if (!isShot) clearEffectPreview(canvas);
      const interaction = isShot ? pickerInteractor?.getState(pickerShotView()) : null;
      paintEffectPreview(canvas, image, effects(), clamped, DURATION, isShot ? {
        useWebGPU: true,
        shotIndex: row.index,
        depthUrl,
        depthMeta,
        normalUrl,
        backgroundUrl,
        regions,
        pointer: interaction?.pointer || null,
        parallax: interaction?.parallax ?? previewParallax,
        onReady: onWebGpuReady,
      } : null);
    }
  }

  function scrubPreview() {
    stopPreview();
    setTime(Number(scrubber.value));
  }

  function playPreview() {
    const active = effects();
    if (frame !== null) {
      stopPreview();
      return;
    }
    const start = performance.now();
    const tick = (now) => {
      const elapsed = Math.min(DURATION, Math.max(0, (now - start) / 1000));
      setTime(elapsed);
      if (elapsed < DURATION) frame = requestAnimationFrame(tick);
      else stopPreview();
    };
    play.textContent = "Stop preview";
    setTime(0);
    frame = requestAnimationFrame(tick);
  }

  async function loadPreviewSource() {
    const request = ++sourceRequest;
    const isShot = source.value === "shot";
    const portrait = isShot && orientation === "portrait";
    stopPreview();
    sourceReady = false;
    updateControls();
    sourceStatus.textContent = row.image && shotOption.disabled ? "The shot image couldn’t load. Showing a demo." : "";
    stage.classList.toggle("effect-preview-portrait", portrait);
    stage.classList.toggle("effect-preview-shot", isShot);
    stage.classList.add("effect-preview-loading");
    canvas.width = portrait ? 360 : 640;
    canvas.height = portrait ? 640 : 360;
    image.src = isShot ? row.image : demo(source.value);
    try {
      await image.decode();
    } catch {
      if (request !== sourceRequest) return;
      if (isShot) {
        shotOption.disabled = true;
        shotOption.textContent = `${shotLabel} · Image unavailable`;
        source.value = category.id;
        return loadPreviewSource();
      }
      sourceStatus.textContent = "This demo couldn’t load. Choose another preview source.";
      return;
    }
    if (request !== sourceRequest) return;
    sourceReady = true;
    paintPreview();
    stage.classList.remove("effect-preview-loading");
    updateControls();
  }

  function paintPreview() {
    stopPreview();
    const active = effects();
    setTime(previewTime(active));
  }

  function syncDepthOverlay() {
    if (!depthToggle || !depthCanvas) return;
    const isShot = source.value === "shot";
    const visible = Boolean(showDepth && isShot);
    stage.dataset.showDepth = String(visible);
    depthToggle.disabled = saving || !isShot;
    depthToggle.setAttribute("aria-pressed", String(visible));
    depthToggle.textContent = visible ? "Hide depth" : "Show depth";
    if (visible && !depthPainted) {
      depthPainted = true;
      paintDepthVisualization(depthCanvas, depthUrl);
    }
  }

  function syncNormalOverlay() {
    if (!normalToggle || !normalCanvas) return;
    const isShot = source.value === "shot";
    const visible = Boolean(showNormal && isShot);
    stage.dataset.showNormal = String(visible);
    normalToggle.disabled = saving || !isShot;
    normalToggle.setAttribute("aria-pressed", String(visible));
    normalToggle.textContent = visible ? "Hide normals" : "Show normals";
    if (visible && !normalPainted) {
      normalPainted = true;
      paintNormalVisualization(normalCanvas, normalUrl);
    }
  }

  function syncParallaxControl() {
    if (!parallaxToggle) return;
    const isShot = source.value === "shot";
    const on = Boolean(previewParallax && isShot);
    parallaxToggle.disabled = saving || !isShot;
    parallaxToggle.setAttribute("aria-pressed", String(on));
    parallaxToggle.textContent = on ? "3D Look: On" : "3D Look";
    pickerInteractor?.setParallax(on);
  }

  function toggleParallax() {
    previewParallax = !previewParallax;
    syncParallaxControl();
    if (sourceReady && source.value === "shot") setTime(Number(scrubber.value));
  }

  function toggleDepth() {
    showDepth = !showDepth;
    if (showDepth) showNormal = false;
    syncDepthOverlay();
    syncNormalOverlay();
  }

  function toggleNormal() {
    showNormal = !showNormal;
    if (showNormal) showDepth = false;
    syncNormalOverlay();
    syncDepthOverlay();
  }

  function updateControls() {
    const active = effects();
    const unchanged = active.length === initial.length && active.every((id) => initial.includes(id));
    play.disabled = saving || !sourceReady || !active.length;
    scrubber.disabled = saving || !sourceReady || !active.length;
    reset.disabled = saving || unchanged;
    apply.disabled = saving || unchanged;
    syncParallaxControl();
    syncDepthOverlay();
    syncNormalOverlay();
  }

  function resetEffects() {
    if (saving) return;
    selected.clear();
    impulseSelected = "";
    for (const id of initial) {
      if (id === IMPULSE_ID && presets[id]) impulseSelected = IMPULSE_ID;
      else if (presets[id]?.kind) selected.set(presets[id].kind, id);
    }
    error.textContent = "";
    renderSelection();
  }

  function renderSelection() {
    const active = effects();
    for (const tab of tabs) {
      const kind = tab.dataset.kind;
      const id = selected.get(kind);
      const sub = tab.querySelector(".effect-tab-sub");
      if (sub) {
        if (kind === "camera") {
          const labels = [id && presets[id] ? presets[id].label : "", impulseSelected && presets[impulseSelected] ? presets[impulseSelected].label : ""].filter(Boolean);
          sub.textContent = labels.length ? labels.join(" + ") : "None";
        } else {
          sub.textContent = id && presets[id] ? presets[id].label : "None";
        }
      }
    }
    chips.replaceChildren(...(active.length
      ? active.map((id) => {
        const removeBtn = h("button", {type: "button", class: "effect-chip-remove", "aria-label": `Remove ${presets[id].label}`,
          onclick: () => {
            if (saving) return;
            if (id === IMPULSE_ID) impulseSelected = "";
            else selected.delete(presets[id].kind);
            error.textContent = "";
            renderSelection();
          }});
        removeBtn.innerHTML = `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>`;
        return h("span", {class: "chip effect-chip-removable"}, presets[id].label, removeBtn);
      })
      : [h("span", {class: "muted small"}, "No effects selected")]));
    hint.textContent = active.some((id) => FLASHING.has(id)) ? "Playing this preview includes brief flashes." : "";
    markSelection();
    paintPreview();
    updateControls();
  }

  function markSelection() {
    const selectedId = selected.get(category.id) || "";
    const isCamTab = category.id === "camera";
    for (const card of grid.children) {
      const cid = card.dataset.effect;
      const pressed = isCamTab
        ? (cid === "" ? (!selectedId && !impulseSelected) : cid === IMPULSE_ID ? Boolean(impulseSelected) : cid === selectedId)
        : cid === selectedId;
      card.setAttribute("aria-pressed", String(pressed));
    }
  }

  function renderChoices() {
    stopHover();
    const {id: kind, label} = category;
    const scene = demo(kind);
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.kind === kind));
    grid.setAttribute("aria-label", label);
    const options = [["", {label: "None", description: `Skip ${label.toLowerCase()} for this shot.`}],
      ...choices.filter(([, preset]) => preset.kind === kind)];
    grid.replaceChildren(...options.map(([id, preset]) => buildEffectCard(h, {
      id,
      preset,
      kind,
      imageSrc: scene,
      playHover,
      stopHover,
      onclick: () => {
        if (saving) return;
        if (kind === "camera") {
          if (!id) {
            if (!selected.get("camera") && !impulseSelected) return;
            selected.delete("camera");
            impulseSelected = "";
          } else if (id === IMPULSE_ID) {
            impulseSelected = impulseSelected ? "" : IMPULSE_ID;
          } else {
            if ((selected.get("camera") || "") === id) return;
            selected.set("camera", id);
          }
        } else {
          if ((selected.get(kind) || "") === id) return;
          if (id) selected.set(kind, id);
          else selected.delete(kind);
        }
        error.textContent = "";
        renderSelection();
      },
    })));
    markSelection();
  }

  function setSaving(value) {
    stopPreview();
    stopHover();
    saving = value;
    for (const control of dialog.querySelectorAll("button, select, input")) control.disabled = value;
    apply.textContent = value ? "Saving…" : "Apply effects";
    updateControls();
  }

  async function applyEffects() {
    error.textContent = "";
    setSaving(true);
    if (await save(effects())) {
      dialog.close();
      return;
    }
    setSaving(false);
    error.textContent = "Couldn’t save the visual effects. Try again.";
    apply.focus();
  }

  dialog.replaceChildren(
    h("div", {class: "library-head"}, h("div", {class: "style-head-text"}, title), enhanceBtn, close),
    h("div", {class: "style-body effects-picker-body"},
      h("section", {class: "effect-preview", "aria-label": "Combined preview"},
        h("div", {class: "effect-preview-controls"},
          h("label", {class: "field"}, h("span", {class: "label"}, "Preview source"), source),
          parallaxToggle,
          depthToggle,
          normalToggle),
        stage, timeline, chips, sourceStatus, hint),
      h("section", {class: "effect-options", "aria-label": "Effect options"},
        h("div", {class: "effect-options-controls"},
          h("div", {class: "seg effect-categories", role: "group", "aria-label": "Effect categories"}, ...tabs),
          h("label", {class: "check"}, hoverToggle, "Hover previews")),
        grid)),
    h("div", {class: "drawn-foot"}, error, h("span", {class: "spacer"}), reset, cancel, apply));
  dialog.oncancel = (event) => { if (saving) event.preventDefault(); };
  const updateMotion = (event) => { if (event.matches) stopPreview(); };
  motion?.addEventListener("change", updateMotion);
  dialog.onclose = () => {
    stopPreview();
    stopHover();
    pickerInteractor?.unbind();
    clearEffectPreview(canvas);
    sourceRequest++;
    motion?.removeEventListener("change", updateMotion);
    restoreFocus();
  };
  if (depthUrl || normalUrl || regions?.length) {
    const loads = [];
    if (depthUrl) loads.push(preloadEffectDepths([pickerShotView()]));
    if (normalUrl) loads.push(preloadEffectNormals([{normal_url: normalUrl}]));
    if (regions?.length) loads.push(preloadRegionMasks(regions));
    Promise.all(loads).then(() => {
      if (dialog.open && sourceReady && source.value === "shot") setTime(Number(scrubber.value));
    });
  }
  renderChoices();
  renderSelection();
  loadPreviewSource();
  dialog.showModal();
}

export function openEffectPresetPopup({
  h,
  dialog,
  presets,
  title,
  subtitle = "",
  currentPreset = "",
  usedPresets = new Set(),
  blockedKinds = {},
  blockedPresets = null,
  shotImage = "",
  initialCategory = "",
  onSelect,
  restoreFocus = () => {},
}) {
  const choices = Object.entries(presets);
  const blockedReasons = {...blockedKinds};
  const defaultCategory = () => presets[currentPreset]?.kind
    || CATEGORIES.find(({id}) => !blockedReasons[id])?.id
    || "atmosphere";
  let activeCategory = initialCategory === "all" || CATEGORIES.some(({id}) => id === initialCategory)
    ? initialCategory
    : defaultCategory();
  let useShot = false;
  let picked = null;
  const motion = window.matchMedia?.("(prefers-reduced-motion: reduce)");

  const titleEl = h("h2", {id: "effect-preset-title"}, title);
  const close = h("button", {type: "button", class: "btn btn-icon", "aria-label": "Close",
    onclick: () => dialog.close()}, "×");
  const hoverToggle = h("input", {type: "checkbox", checked: true,
    onchange: () => { if (!hoverToggle.checked) stopHover(); }});
  const {playHover, stopHover} = createHoverController(() => hoverToggle.checked);
  const categoryButtons = [{id: "all", label: "All"}, ...CATEGORIES].map(({id, label}) =>
    h("button", {
      type: "button",
      "data-kind": id,
      "aria-pressed": String(activeCategory === id),
      onclick: () => {
        if (activeCategory === id) return;
        activeCategory = id;
        renderGrid();
      },
    }, label));
  const bgButtons = shotImage
    ? [
      h("button", {type: "button", "data-bg": "demo", "aria-pressed": "true", onclick: () => {
        if (!useShot) return;
        useShot = false;
        renderGrid();
      }}, "Demo scenes"),
      h("button", {type: "button", "data-bg": "shot", "aria-pressed": "false", onclick: () => {
        if (useShot) return;
        useShot = true;
        renderGrid();
      }}, "This shot"),
    ]
    : null;
  const content = h("div", {class: "effect-preset-content"});

  function renderCategoryNotice(kind) {
    if (!blockedReasons[kind]) return null;
    return h("p", {class: "effect-preset-note"}, blockedReasons[kind]);
  }

  function renderCard([id, preset]) {
    const isCurrent = id === currentPreset;
    const isUsed = !isCurrent && usedPresets.has(id);
    const disabled = Boolean(blockedReasons[preset.kind] || blockedPresets?.has?.(id));
    const badges = isCurrent || isUsed
      ? h("span", {class: "effect-preset-badges", "aria-hidden": "true"},
        isCurrent ? h("span", {class: "effect-preset-badge is-current"}, "Current") : null,
        isUsed ? h("span", {class: "effect-preset-badge"}, "In stack") : null)
      : null;
    return buildEffectCard(h, {
      id,
      preset,
      kind: preset.kind,
      imageSrc: useShot && shotImage ? shotImage : demo(preset.kind),
      className: `style-card effect-choice pass-preset-card pass-kind-${preset.kind}`,
      frameClassName: useShot && shotImage ? "effect-preview-frame effect-preview-shot" : "effect-preview-frame",
      badges,
      pressed: isCurrent,
      disabled,
      playHover,
      stopHover,
      onclick: () => {
        if (disabled) return;
        stopHover();
        picked = id;
        dialog.close();
        onSelect(id);
      },
    });
  }

  function renderGrid() {
    stopHover();
    for (const button of categoryButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.kind === activeCategory));
    }
    if (bgButtons) {
      bgButtons[0].setAttribute("aria-pressed", String(!useShot));
      bgButtons[1].setAttribute("aria-pressed", String(useShot));
    }
    if (activeCategory === "all") {
      content.replaceChildren(...CATEGORIES.map((cat) => h("section", {class: "style-group"},
        h("h4", {}, cat.label),
        renderCategoryNotice(cat.id),
        h("div", {class: "effect-preset-grid", role: "group", "aria-label": cat.label},
          ...choices.filter(([, preset]) => preset.kind === cat.id).map(renderCard)))));
      return;
    }
    const cat = CATEGORIES.find(({id}) => id === activeCategory) || CATEGORIES[0];
    content.replaceChildren(
      renderCategoryNotice(cat.id),
      h("div", {class: "effect-preset-grid", role: "group", "aria-label": cat.label},
        ...choices.filter(([, preset]) => preset.kind === cat.id).map(renderCard)));
  }

  dialog.replaceChildren(
    h("div", {class: "library-head"},
      h("div", {class: "style-head-text"}, titleEl, subtitle ? h("span", {class: "muted small"}, subtitle) : null),
      close),
    h("div", {class: "style-body effect-preset-body"},
      h("div", {class: "effect-preset-toolbar"},
        h("div", {class: "seg effect-preset-categories", role: "group", "aria-label": "Effect categories"}, ...categoryButtons),
        h("div", {class: "effect-preset-tools"},
          bgButtons ? h("div", {class: "seg effect-preset-bg", role: "group", "aria-label": "Preview background"}, ...bgButtons) : null,
          h("label", {class: "check"}, hoverToggle, "Hover previews"))),
      content),
    h("div", {class: "drawn-foot"},
      h("span", {class: "muted small"}, "Hover any preview to animate · click to choose"),
      h("span", {class: "spacer"}),
      h("button", {type: "button", class: "btn", onclick: () => dialog.close()}, "Cancel")));

  const updateMotion = (event) => { if (event.matches) stopHover(); };
  motion?.addEventListener("change", updateMotion);
  dialog.onclose = () => {
    stopHover();
    motion?.removeEventListener("change", updateMotion);
    restoreFocus(picked);
  };
  renderGrid();
  if (!dialog.open) dialog.showModal();
}
