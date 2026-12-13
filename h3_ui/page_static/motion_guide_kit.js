/* Shared Three.js 3D Motion Guide Studio & Script Library Kit (MiniMax H3 + Storyboard). */
(() => {
  "use strict";

  const API = "/api/motion-guides";
  const REGISTRY_KEY = "h3_motion_guide_links_v1";
  const THREE_CDNS = [
    "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js",
    "https://unpkg.com/three@0.169.0/build/three.module.js",
  ];

  let threePromise = null;
  const loadThree = () => {
    if (window.THREE) return Promise.resolve(window.THREE);
    if (!threePromise) {
      threePromise = (async () => {
        let lastErr = null;
        for (const url of THREE_CDNS) {
          try {
            const mod = await import(/* @vite-ignore */ url);
            window.THREE = mod;
            return mod;
          } catch (err) {
            lastErr = err;
          }
        }
        throw lastErr || new Error("Unable to load Three.js module.");
      })();
    }
    return threePromise;
  };

  /* ── Registry: maps attached filename/basename -> { scriptId, title } ── */
  const registry = {
    _read() {
      try {
        return JSON.parse(localStorage.getItem(REGISTRY_KEY) || "{}") || {};
      } catch {
        return {};
      }
    },
    _write(map) {
      try { localStorage.setItem(REGISTRY_KEY, JSON.stringify(map)); } catch {}
    },
    _key(nameOrPath) {
      return String(nameOrPath || "").split(/[\\/]/).pop().replace(/^[0-9a-f]{12}-/i, "").toLowerCase();
    },
    link(nameOrPath, info) {
      const k = this._key(nameOrPath);
      if (!k) return;
      const map = this._read();
      map[k] = { scriptId: info.scriptId || null, title: info.title || "3D Motion Guide", updatedAt: Date.now() };
      this._write(map);
    },
    get(nameOrPath) {
      const k = this._key(nameOrPath);
      if (!k) return null;
      const map = this._read();
      if (map[k]) return map[k];
      if (k.startsWith("motion_guide_") || k.includes("_3d_guide")) {
        return { scriptId: null, title: "3D Motion Guide" };
      }
      return null;
    },
  };

  /* ── Prompt format detection & <Video N> adaptation (mirrors backend) ── */
  const H3_HEADER_RE = /(?:^|\n)\s*(integrated_multimodal_description|overall_soundscape|non_diegetic_music)\s*:/i;
  const SHOT_TAG_RE = /\[Shot\s+1\]/i;

  const detectPromptFormat = (prompt) => {
    const text = String(prompt || "").trim();
    if (!text) return "plain";
    if (H3_HEADER_RE.test(text)) return "h3";
    if (SHOT_TAG_RE.test(text) && (/overall_soundscape/i.test(text) || /non_diegetic_music/i.test(text))) return "h3";
    return "plain";
  };

  const normalizeVideoTag = (tag, fallback = 1) => {
    const m = String(tag || "").match(/(\d+)/);
    const n = Math.max(1, Math.min(3, m ? Number(m[1]) : Number(fallback || 1)));
    return `<Video ${n}>`;
  };

  const buildDirective = (videoTag, directive, colorMap) => {
    const tag = normalizeVideoTag(videoTag);
    let clean = String(directive || "").trim();
    if (clean) {
      clean = clean.replace(/\{VIDEO_TAG\}|<Video\s+\d+>/gi, tag);
      if (!clean.includes(tag)) {
        clean = `Follow the character poses, movement trajectories, and camera motion in ${tag}. ${clean}`;
      }
      if (!/[.!?]$/.test(clean)) clean += ".";
      return clean;
    }
    const legend = (colorMap || [])
      .filter((c) => c && c.name)
      .slice(0, 6)
      .map((c) => (c.label ? `${String(c.label).toLowerCase()} = ${c.name}` : c.name))
      .join(", ");
    return legend
      ? `Follow the character poses, movement trajectories, and camera motion in ${tag} (${legend}).`
      : `Follow the character poses, movement trajectories, and camera motion in ${tag}.`;
  };

  const adaptPrompt = (rawPrompt, videoTag, directive, colorMap) => {
    const tag = normalizeVideoTag(videoTag);
    const text = String(rawPrompt || "").trim();
    const format = detectPromptFormat(text);
    const line = buildDirective(tag, directive, colorMap);
    const escaped = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const cleaned = text.replace(new RegExp(`Follow the [^.\\n]*${escaped}[^.\\n]*\\.\\s*`, "gi"), "").trim();
    if (!cleaned) return { prompt: line, format, videoTag: tag, directive: line };

    if (format === "h3") {
      const shotMatch = cleaned.match(SHOT_TAG_RE);
      if (shotMatch && shotMatch.index !== undefined) {
        const end = shotMatch.index + shotMatch[0].length;
        return {
          prompt: `${cleaned.slice(0, end)} ${line} ${cleaned.slice(end).trimStart()}`.trimEnd(),
          format: "h3",
          videoTag: tag,
          directive: line,
        };
      }
      const descMatch = cleaned.match(/(integrated_multimodal_description\s*:\s*)/i);
      if (descMatch && descMatch.index !== undefined) {
        const end = descMatch.index + descMatch[0].length;
        return {
          prompt: `${cleaned.slice(0, end)}${line} ${cleaned.slice(end).trimStart()}`.trimEnd(),
          format: "h3",
          videoTag: tag,
          directive: line,
        };
      }
    }
    return { prompt: `${line} ${cleaned}`.trim(), format, videoTag: tag, directive: line };
  };

  /* ── Three.js helpers injected into user/LLM scripts ── */
  const createHelpers = (THREE) => ({
    lerp: (a, b, t) => a + (b - a) * t,
    easeInOut: (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2),
    createBoxProp(w, h, d, hexColor = 0xeab308) {
      const geo = new THREE.BoxGeometry(w, h, d);
      const mat = new THREE.MeshLambertMaterial({ color: hexColor });
      return new THREE.Mesh(geo, mat);
    },
    createGroundGrid(size = 24, hexColor = 0x293d37) {
      const grid = new THREE.GridHelper(size, Math.max(8, Math.round(size)), hexColor, hexColor);
      grid.name = "__mg_grid__";
      return grid;
    },
    createHumanoid(hexColor = 0x0ea5e9, scale = 1.0) {
      const group = new THREE.Group();
      const mainMat = new THREE.MeshLambertMaterial({ color: hexColor });
      const headMat = new THREE.MeshLambertMaterial({ color: new THREE.Color(hexColor).offsetHSL(0, 0, 0.14) });
      const limbMat = new THREE.MeshLambertMaterial({ color: new THREE.Color(hexColor).offsetHSL(0, 0, -0.1) });

      const torso = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.7, 0.28), mainMat);
      torso.position.y = 1.15;
      group.add(torso);

      const head = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.32, 0.32), headMat);
      head.position.y = 1.72;
      group.add(head);

      const makeLimb = (w, h, d, px, py) => {
        const pivot = new THREE.Group();
        pivot.position.set(px, py, 0);
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), limbMat);
        mesh.position.y = -h / 2;
        pivot.add(mesh);
        group.add(pivot);
        return pivot;
      };

      const leftArm = makeLimb(0.15, 0.62, 0.15, -0.34, 1.46);
      const rightArm = makeLimb(0.15, 0.62, 0.15, 0.34, 1.46);
      const leftLeg = makeLimb(0.18, 0.78, 0.18, -0.14, 0.8);
      const rightLeg = makeLimb(0.18, 0.78, 0.18, 0.14, 0.8);

      group.userData = { head, torso, leftArm, rightArm, leftLeg, rightLeg };
      group.head = head;
      group.torso = torso;
      group.leftArm = leftArm;
      group.rightArm = rightArm;
      group.leftLeg = leftLeg;
      group.rightLeg = rightLeg;
      group.scale.setScalar(scale);
      return group;
    },
  });

  const apiJson = async (path, options = {}) => {
    const res = await fetch(`${API}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch {}
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    return data;
  };

  const h = (tag, attrs = {}, ...children) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "className") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.append(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return el;
  };

  const slugFilename = (title) => {
    const slug = String(title || "motion_guide").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    return `motion_guide_${slug || "scene"}.webm`;
  };

  /* ── Main Singleton Modal Controller ── */
  const state = {
    dialog: null,
    hostOpts: null,
    activeTab: "studio",
    sourceMode: "llm",
    camMode: "shot",
    showGrid: true,
    playing: true,
    recording: false,
    generating: false,
    applying: false,
    autoUpdatePrompt: true,

    // Script & prompt state
    scriptId: null,
    title: "Rooftop Parkour Leap",
    filename: "rooftop_leap_blocking.js",
    summary: "",
    category: "action",
    tags: [],
    llmSource: "Built-in Starter",
    rawPrompt: "",
    duration: 6.0,
    aspect: "16:9",
    width: 832,
    height: 480,
    colorMap: [],
    promptDirective: "",
    scriptCode: "",

    // Target slot (1..3)
    targetSlotIndex: 1,
    autoSlotIndex: 1,

    // Providers & library
    providers: [],
    selectedProvider: "global",
    scripts: [],
    libQuery: "",
    libCategory: "all",
    libSelectedId: null,

    // Recorded WebM blob
    recordedBlob: null,
    recordedDirty: true,

    // Three.js runtime
    THREE: null,
    renderer: null,
    scene: null,
    shotCamera: null,
    orbitCamera: null,
    orbitYaw: 0.65,
    orbitPitch: 0.35,
    orbitDist: 10.5,
    updateFn: null,
    compileError: "",
    currentTime: 0,
    lastFrameMs: 0,
    rafId: 0,
    statusNote: "",
  };

  const refs = {};

  const computeAutoSlot = (opts) => {
    if (opts?.editSlotIndex) return Math.max(1, Math.min(3, Number(opts.editSlotIndex)));
    const occupied = new Set((opts?.existingVideos || []).map((v) => Number(v.index)));
    for (let i = 1; i <= 3; i += 1) {
      if (!occupied.has(i)) return i;
    }
    return 1;
  };

  const aspectFromDims = (w, hVal) => {
    const ratio = (Number(w) || 16) / (Number(hVal) || 9);
    if (ratio > 2.0) return "21:9";
    if (ratio > 1.55) return "16:9";
    if (ratio > 1.15) return "4:3";
    if (ratio > 0.88) return "1:1";
    if (ratio > 0.66) return "3:4";
    return "9:16";
  };

  const canvasDimsForAspect = (aspect) => {
    switch (aspect) {
      case "9:16": return [480, 832];
      case "3:4": return [576, 768];
      case "1:1": return [640, 640];
      case "4:3": return [768, 576];
      case "21:9": return [960, 416];
      default: return [832, 480];
    }
  };

  const stopLoop = () => {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  };

  const disposeRenderer = () => {
    if (state.renderer) {
      try { state.renderer.dispose(); } catch {}
      state.renderer = null;
    }
  };

  const applyOrbitCamera = () => {
    if (!state.orbitCamera) return;
    const r = state.orbitDist;
    const cp = Math.cos(state.orbitPitch);
    state.orbitCamera.position.set(
      Math.sin(state.orbitYaw) * cp * r,
      Math.max(0.5, Math.sin(state.orbitPitch) * r + 1.4),
      Math.cos(state.orbitYaw) * cp * r
    );
    state.orbitCamera.lookAt(0, 1.0, 0);
  };

  const renderFrameAt = (tSec, forceShotCam = false) => {
    if (!state.renderer || !state.scene || !state.shotCamera) return;
    const dur = Math.max(1.0, Number(state.duration) || 6.0);
    const clamped = Math.max(0, Math.min(dur, tSec));
    const p = clamped / dur;
    state.currentTime = clamped;

    const grid = state.scene.getObjectByName("__mg_grid__");
    if (grid) grid.visible = state.showGrid;

    if (typeof state.updateFn === "function") {
      try {
        state.updateFn(clamped, p);
      } catch (err) {
        state.compileError = `Runtime error: ${err.message || err}`;
        updateStageStatusUI();
        return;
      }
    }
    const cam = (!forceShotCam && state.camMode === "orbit" && state.orbitCamera)
      ? state.orbitCamera
      : state.shotCamera;
    if (cam === state.orbitCamera) applyOrbitCamera();
    state.renderer.render(state.scene, cam);
    if (refs.scrubber && !state.recording) refs.scrubber.value = String(clamped.toFixed(2));
    if (refs.timecode) refs.timecode.textContent = `${clamped.toFixed(2)}s / ${dur.toFixed(1)}s`;
  };

  const startLoop = () => {
    stopLoop();
    state.lastFrameMs = performance.now();
    const tick = (now) => {
      if (!state.dialog?.open) { stopLoop(); return; }
      const dt = Math.min(0.1, (now - state.lastFrameMs) / 1000);
      state.lastFrameMs = now;
      if (state.playing && !state.recording && state.activeTab === "studio") {
        const dur = Math.max(1.0, Number(state.duration) || 6.0);
        let next = state.currentTime + dt;
        if (next > dur) next = 0;
        renderFrameAt(next);
      }
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  };

  const compileAndRunScript = async () => {
    state.compileError = "";
    state.recordedDirty = true;
    state.recordedBlob = null;
    updateStageStatusUI();

    try {
      const THREE = await loadThree();
      state.THREE = THREE;
      const [cw, ch] = canvasDimsForAspect(state.aspect);
      state.width = cw;
      state.height = ch;

      if (refs.stageWrap) refs.stageWrap.style.aspectRatio = `${cw} / ${ch}`;
      if (state.renderer && state.renderer.domElement !== refs.canvas) {
        disposeRenderer();
      }
      if (!state.renderer && refs.canvas) {
        state.renderer = new THREE.WebGLRenderer({ canvas: refs.canvas, antialias: true, preserveDrawingBuffer: true });
      }
      if (!state.renderer) return;
      state.renderer.setPixelRatio(1);
      state.renderer.setSize(cw, ch, false);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x141f1c);
      const ambient = new THREE.AmbientLight(0xffffff, 0.78);
      const key = new THREE.DirectionalLight(0xffffff, 0.95);
      key.position.set(6, 12, 8);
      const fill = new THREE.DirectionalLight(0x94a3b8, 0.35);
      fill.position.set(-7, 5, -6);
      scene.add(ambient, key, fill);

      const shotCamera = new THREE.PerspectiveCamera(44, cw / ch, 0.1, 200);
      shotCamera.position.set(0, 2.4, 8.5);
      shotCamera.lookAt(0, 1.0, 0);

      const orbitCamera = new THREE.PerspectiveCamera(44, cw / ch, 0.1, 200);

      // Normalize optional ESM export keywords so pasted code works seamlessly.
      const normalized = String(state.scriptCode || "")
        .replace(/export\s+default\s+function\s+buildScene/g, "function buildScene")
        .replace(/export\s+function\s+buildScene/g, "function buildScene");

      const factory = new Function(
        "THREE", "scene", "camera", "duration", "width", "height", "helpers",
        `"use strict";\n${normalized}\nif (typeof buildScene !== "function") { throw new Error("Script must define function buildScene({ THREE, scene, camera, duration, helpers })"); }\nreturn buildScene({ THREE, scene, camera, duration, width, height, helpers });`
      );
      const helpers = createHelpers(THREE);
      const updateFn = factory(THREE, scene, shotCamera, state.duration, cw, ch, helpers);
      if (typeof updateFn !== "function") {
        throw new Error("buildScene() must return an update(t, p) function.");
      }

      state.scene = scene;
      state.shotCamera = shotCamera;
      state.orbitCamera = orbitCamera;
      state.updateFn = updateFn;
      state.compileError = "";
      renderFrameAt(0);
      startLoop();
    } catch (err) {
      state.compileError = err?.message || String(err);
      state.updateFn = null;
    }
    updateStageStatusUI();
  };

  const recordGuideWebM = async () => {
    if (!state.renderer || !state.updateFn) {
      await compileAndRunScript();
      if (state.compileError || !state.updateFn) throw new Error(state.compileError || "Stage is not ready.");
    }
    if (typeof MediaRecorder === "undefined" || !refs.canvas?.captureStream) {
      throw new Error("This browser does not support client-side canvas MediaRecorder capture.");
    }

    const mimeCandidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
    ];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";

    state.recording = true;
    const prevPlaying = state.playing;
    state.playing = false;
    updateStageStatusUI();

    const fps = 24;
    const dur = Math.max(1.0, Number(state.duration) || 6.0);
    const totalFrames = Math.max(12, Math.round(dur * fps));
    const stream = refs.canvas.captureStream(fps);
    const chunks = [];
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType, videoBitsPerSecond: 2_500_000 } : undefined);
    recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };

    const done = new Promise((resolve, reject) => {
      recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType || "video/webm" }));
      recorder.onerror = (e) => reject(e.error || new Error("Recording failed."));
    });

    recorder.start(100);
    const frameMs = 1000 / fps;
    const startPerf = performance.now();
    for (let i = 0; i <= totalFrames; i += 1) {
      const t = (i / totalFrames) * dur;
      renderFrameAt(t, true);
      if (refs.recStatus) refs.recStatus.textContent = `Recording ${i}/${totalFrames}…`;
      const targetPerf = startPerf + (i + 1) * frameMs;
      const wait = Math.max(4, targetPerf - performance.now());
      await new Promise((r) => setTimeout(r, wait));
    }
    recorder.stop();
    const blob = await done;
    stream.getTracks().forEach((tr) => tr.stop());

    state.recordedBlob = blob;
    state.recordedDirty = false;
    state.recording = false;
    state.playing = prevPlaying;
    updateStageStatusUI();
    return blob;
  };

  /* ── UI Synchronization Helpers ── */
  const updateStageStatusUI = () => {
    if (refs.stageMsg) {
      if (state.compileError) {
        refs.stageMsg.hidden = false;
        refs.stageMsg.textContent = state.compileError;
      } else if (!state.THREE) {
        refs.stageMsg.hidden = false;
        refs.stageMsg.textContent = "Loading Three.js 3D stage…";
      } else {
        refs.stageMsg.hidden = true;
      }
    }
    if (refs.compilePill) {
      refs.compilePill.textContent = state.compileError ? "Compile error" : "OK · 0 errors";
      refs.compilePill.className = `mg-pill mg-mono ${state.compileError ? "err" : "good"}`;
    }
    if (refs.recBadge) {
      if (state.recording) {
        refs.recBadge.textContent = "RECORDING WEBM…";
        refs.recBadge.className = "mg-hud-badge mg-mono rec";
      } else if (state.recordedBlob && !state.recordedDirty) {
        const kb = Math.max(1, Math.round(state.recordedBlob.size / 1024));
        refs.recBadge.textContent = `WEBM READY · ${kb} KB`;
        refs.recBadge.className = "mg-hud-badge mg-mono ready";
      } else {
        refs.recBadge.textContent = "LIVE PREVIEW";
        refs.recBadge.className = "mg-hud-badge mg-mono";
      }
    }
    if (refs.recStatus && !state.recording) {
      if (state.recordedBlob && !state.recordedDirty) {
        const kb = Math.max(1, Math.round(state.recordedBlob.size / 1024));
        refs.recStatus.textContent = `Recorded · ${kb} KB WebM`;
        refs.recStatus.className = "mg-pill mg-mono good";
      } else {
        refs.recStatus.textContent = "Will auto-render on Apply";
        refs.recStatus.className = "mg-pill mg-mono warn";
      }
    }
    if (refs.playBtn) refs.playBtn.textContent = state.playing ? "Pause" : "Play";
    if (refs.gridBtn) refs.gridBtn.textContent = `Grid: ${state.showGrid ? "On" : "Off"}`;
    if (refs.camHud) refs.camHud.textContent = state.camMode === "orbit" ? "ORBIT INSPECT · DRAG" : `SHOT CAM · ${state.aspect}`;
    if (refs.applyBtn) {
      const tag = `<Video ${state.targetSlotIndex}>`;
      refs.applyBtn.disabled = state.recording || state.applying || Boolean(state.compileError);
      refs.applyBtn.textContent = state.applying
        ? "Attaching…"
        : state.recording
          ? "Recording WebM…"
          : `Apply to ${tag}${state.autoUpdatePrompt ? " & Update Prompt" : ""}`;
    }
  };

  const updatePromptPreviewUI = () => {
    const tag = `<Video ${state.targetSlotIndex}>`;
    const adapted = adaptPrompt(state.rawPrompt, tag, state.promptDirective, state.colorMap);
    const fmtLabel = adapted.format === "h3" ? "MiniMax H3 Format" : "Plain Language";
    if (refs.formatBadge) refs.formatBadge.textContent = `Auto: ${fmtLabel}`;
    if (refs.previewFmtBadge) refs.previewFmtBadge.textContent = `${fmtLabel} preserved`;
    if (refs.previewTagBadge) refs.previewTagBadge.textContent = `${tag} linked`;
    if (refs.autoCheckLabel) {
      refs.autoCheckLabel.textContent = `Auto-adapt prompt (${fmtLabel}) to follow ${tag} poses, trajectories & camera while preserving existing refs & audio sections.`;
    }
    if (refs.previewBox) {
      refs.previewBox.replaceChildren();
      const idx = adapted.prompt.indexOf(adapted.directive);
      if (idx >= 0) {
        refs.previewBox.append(
          document.createTextNode(adapted.prompt.slice(0, idx)),
          h("span", { className: "mg-ref-hl", text: adapted.directive }),
          document.createTextNode(adapted.prompt.slice(idx + adapted.directive.length))
        );
      } else {
        refs.previewBox.textContent = adapted.prompt;
      }
    }
    if (refs.legendRow) {
      refs.legendRow.replaceChildren(
        h("span", { className: "mg-muted", text: "Color Map:" }),
        ...(state.colorMap || []).map((c) =>
          h("span", { className: "mg-swatch" },
            h("i", { style: `background:${c.color || "#0ea5e9"}` }),
            h("span", { text: c.label ? `${c.name} (${c.label})` : c.name })
          )
        )
      );
    }
    if (refs.slotNote) {
      const occupied = new Map((state.hostOpts?.existingVideos || []).map((v) => [Number(v.index), v]));
      const occ = occupied.get(state.targetSlotIndex);
      const modeSwitch = state.hostOpts?.mode && state.hostOpts.mode !== "Reference media";
      const parts = [];
      if (occ) parts.push(`Replaces ${occ.name || `Video ${state.targetSlotIndex}`}`);
      else if (state.targetSlotIndex === state.autoSlotIndex) parts.push("Auto next free slot");
      else parts.push(`Slot ${state.targetSlotIndex}`);
      if (modeSwitch) parts.push("Auto-switches mode to Reference media");
      refs.slotNote.textContent = parts.join(" · ");
    }
    updateStageStatusUI();
  };

  const loadScriptIntoStudio = (item, { switchTab = true } = {}) => {
    if (!item) return;
    state.scriptId = item.id || null;
    state.title = item.title || "Untitled 3D Guide";
    state.filename = item.filename || "motion_guide.js";
    state.summary = item.summary || "";
    state.category = item.category || "action";
    state.tags = Array.isArray(item.tags) ? [...item.tags] : [];
    state.llmSource = item.llm_source || "Library";
    state.colorMap = Array.isArray(item.color_map) ? item.color_map : [];
    state.promptDirective = item.prompt_directive || "";
    state.scriptCode = item.script || "";
    if (!state.rawPrompt && item.raw_prompt) state.rawPrompt = item.raw_prompt;
    state.recordedBlob = null;
    state.recordedDirty = true;
    if (switchTab) state.activeTab = "studio";
    renderBody();
    compileAndRunScript();
  };

  /* ── Render Studio Tab ── */
  const renderStudio = () => {
    const left = h("section", { className: "mg-col left", "aria-label": "3D Stage and Video Capture" });
    const right = h("section", { className: "mg-col", "aria-label": "Script Generator and Editor" });

    // Stage top controls
    const camShotBtn = h("button", {
      type: "button", text: "Shot Camera", "aria-pressed": String(state.camMode === "shot"),
      onclick: () => { state.camMode = "shot"; renderBody(); renderFrameAt(state.currentTime); },
    });
    const camOrbitBtn = h("button", {
      type: "button", text: "Orbit Inspect", "aria-pressed": String(state.camMode === "orbit"),
      onclick: () => { state.camMode = "orbit"; renderBody(); renderFrameAt(state.currentTime); },
    });
    refs.gridBtn = h("button", {
      type: "button", className: "mg-btn", text: `Grid: ${state.showGrid ? "On" : "Off"}`,
      onclick: () => { state.showGrid = !state.showGrid; renderFrameAt(state.currentTime); updateStageStatusUI(); },
    });

    left.append(
      h("div", { className: "mg-between" },
        h("div", { className: "mg-row" },
          h("strong", { text: "Live Three.js Stage" }),
          h("span", { className: "mg-pill mg-mono good", text: `${state.aspect} · 24fps` })
        ),
        h("div", { className: "mg-row" },
          h("div", { className: "mg-seg", role: "group", "aria-label": "Camera mode" }, camShotBtn, camOrbitBtn),
          refs.gridBtn
        )
      )
    );

    // Canvas stage
    refs.canvas = h("canvas", { width: state.width, height: state.height });
    let dragging = false, lastX = 0, lastY = 0;
    refs.canvas.addEventListener("pointerdown", (e) => {
      if (state.camMode !== "orbit") { state.camMode = "orbit"; updateStageStatusUI(); }
      dragging = true; lastX = e.clientX; lastY = e.clientY;
      refs.canvas.setPointerCapture(e.pointerId);
    });
    refs.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      state.orbitYaw -= (e.clientX - lastX) * 0.01;
      state.orbitPitch = Math.max(-0.4, Math.min(1.25, state.orbitPitch + (e.clientY - lastY) * 0.01));
      lastX = e.clientX; lastY = e.clientY;
      renderFrameAt(state.currentTime);
    });
    refs.canvas.addEventListener("pointerup", () => { dragging = false; });
    refs.canvas.addEventListener("wheel", (e) => {
      if (state.camMode !== "orbit") return;
      e.preventDefault();
      state.orbitDist = Math.max(3, Math.min(30, state.orbitDist + e.deltaY * 0.01));
      renderFrameAt(state.currentTime);
    }, { passive: false });

    refs.camHud = h("span", { className: "mg-hud-badge mg-mono", text: `SHOT CAM · ${state.aspect}` });
    refs.timecode = h("span", { className: "mg-hud-badge mg-mono", text: `0.00s / ${state.duration.toFixed(1)}s` });
    refs.recBadge = h("span", { className: "mg-hud-badge mg-mono", text: "LIVE PREVIEW" });
    refs.stageMsg = h("div", { className: "mg-stage-msg", hidden: true });
    refs.stageWrap = h("div", { className: "mg-stage-wrap" },
      refs.canvas,
      h("div", { className: "mg-hud-top" },
        h("div", { className: "mg-row" }, refs.camHud, refs.timecode),
        refs.recBadge
      ),
      refs.stageMsg
    );
    left.append(refs.stageWrap);

    // Playback & scrubber card
    refs.playBtn = h("button", {
      type: "button", className: "mg-btn soft", text: state.playing ? "Pause" : "Play",
      onclick: () => { state.playing = !state.playing; updateStageStatusUI(); },
    });
    refs.scrubber = h("input", {
      type: "range", min: "0", max: String(state.duration), step: "0.04", value: String(state.currentTime),
      style: "flex:1 1 160px; accent-color: var(--accent, #087f6c);",
      "aria-label": "Timeline scrub",
      oninput: (e) => { state.playing = false; renderFrameAt(Number(e.target.value)); updateStageStatusUI(); },
    });
    const durInput = h("input", {
      type: "number", min: "1", max: "60", step: "0.5", value: String(state.duration),
      className: "mg-input mg-mono", style: "width:74px;", "aria-label": "Duration seconds",
      onchange: (e) => {
        state.duration = Math.max(1, Math.min(60, Number(e.target.value) || 6));
        refs.scrubber.max = String(state.duration);
        compileAndRunScript();
      },
    });
    refs.legendRow = h("div", { className: "mg-legend" });
    left.append(
      h("div", { className: "mg-card" },
        h("div", { className: "mg-row" },
          refs.playBtn,
          refs.scrubber,
          h("label", { className: "mg-row", style: "font-size:12px;" }, h("span", { className: "mg-muted", text: "Sec" }), durInput)
        ),
        refs.legendRow
      )
    );

    // Client-side capture & apply card
    refs.recStatus = h("span", { className: "mg-pill mg-mono warn", text: "Will auto-render on Apply" });
    const recordBtn = h("button", {
      type: "button", className: "mg-btn", text: "Render WebM",
      onclick: async () => {
        try { await recordGuideWebM(); }
        catch (err) { alert(err.message || String(err)); }
      },
    });
    const saveLibBtn = h("button", {
      type: "button", className: "mg-btn", text: "Save to Library",
      onclick: async () => {
        const title = prompt("Save Three.js script as:", state.title || "My 3D Blocking");
        if (!title) return;
        state.title = title.trim();
        try {
          const data = await apiJson("/scripts", {
            method: "POST",
            body: JSON.stringify({
              id: state.scriptId,
              title: state.title,
              filename: state.filename,
              script: state.scriptCode,
              raw_prompt: state.rawPrompt,
              summary: state.summary,
              category: state.category,
              duration: state.duration,
              aspect: state.aspect,
              color_map: state.colorMap,
              prompt_directive: state.promptDirective,
              tags: state.tags,
              origin: state.hostOpts?.host || "h3",
              llm_source: state.llmSource,
            }),
          });
          state.scriptId = data.script?.id || state.scriptId;
          state.scripts = data.scripts || state.scripts;
          saveLibBtn.textContent = "Saved ✓";
          if (refs.libCount) refs.libCount.textContent = String(state.scripts.length);
          setTimeout(() => { saveLibBtn.textContent = "Save to Library"; }, 1800);
        } catch (err) {
          alert(err.message || String(err));
        }
      },
    });

    const autoCheck = h("input", {
      type: "checkbox", checked: state.autoUpdatePrompt,
      style: "margin-top:2px; accent-color: var(--accent, #087f6c);",
      onchange: (e) => { state.autoUpdatePrompt = Boolean(e.target.checked); updatePromptPreviewUI(); },
    });
    refs.autoCheckLabel = h("span");

    const slotSeg = h("div", { className: "mg-seg", role: "group", "aria-label": "Target video reference slot" },
      [1, 2, 3].map((idx) =>
        h("button", {
          type: "button",
          className: "mg-mono",
          "aria-pressed": String(state.targetSlotIndex === idx),
          text: idx === state.autoSlotIndex ? `Auto · <Video ${idx}>` : `<Video ${idx}>`,
          onclick: () => { state.targetSlotIndex = idx; renderBody(); },
        })
      )
    );
    refs.slotNote = h("span", { className: "mg-mono mg-muted", style: "font-size:11px;" });
    refs.applyBtn = h("button", {
      type: "button", className: "mg-btn primary", style: "min-height:38px; padding:0 16px;",
      onclick: async () => {
        if (state.applying || state.recording) return;
        state.applying = true;
        updateStageStatusUI();
        try {
          const blob = (state.recordedBlob && !state.recordedDirty)
            ? state.recordedBlob
            : await recordGuideWebM();
          const filename = slugFilename(state.title);
          const videoTag = `<Video ${state.targetSlotIndex}>`;
          const adapted = adaptPrompt(state.rawPrompt, videoTag, state.promptDirective, state.colorMap);
          if (state.scriptId) {
            apiJson(`/scripts/${encodeURIComponent(state.scriptId)}/use`, { method: "POST" }).catch(() => {});
          }
          registry.link(filename, { scriptId: state.scriptId, title: state.title });
          if (typeof state.hostOpts?.onApply === "function") {
            await state.hostOpts.onApply({
              videoBlob: blob,
              filename,
              targetSlotIndex: state.targetSlotIndex,
              targetSlot: `ref_video_${state.targetSlotIndex}`,
              videoTag,
              updatedPrompt: state.autoUpdatePrompt ? adapted.prompt : null,
              promptFormat: adapted.format,
              scriptId: state.scriptId,
              title: state.title,
              switchMode: state.hostOpts?.mode !== "Reference media",
            });
          }
          closeModal();
        } catch (err) {
          alert(err.message || String(err));
        } finally {
          state.applying = false;
          updateStageStatusUI();
        }
      },
    });

    left.append(
      h("div", { className: "mg-card" },
        h("div", { className: "mg-between" },
          h("div", { className: "mg-row" }, h("strong", { text: "Client-Side Guide Video" }), refs.recStatus),
          h("div", { className: "mg-row" }, recordBtn, saveLibBtn)
        ),
        h("label", { className: "mg-row", style: "align-items:flex-start; font-size:12.5px; cursor:pointer;" }, autoCheck, refs.autoCheckLabel),
        h("div", { className: "mg-between", style: "padding-top:4px;" },
          h("div", { className: "mg-row" }, slotSeg, refs.slotNote),
          refs.applyBtn
        )
      )
    );

    // RIGHT COLUMN: LLM / Copy-Paste switcher
    const srcLLM = h("button", {
      type: "button", text: "Built-in LLM", "aria-pressed": String(state.sourceMode === "llm"),
      onclick: () => { state.sourceMode = "llm"; renderBody(); },
    });
    const srcCopy = h("button", {
      type: "button", text: "Copy / Paste External", "aria-pressed": String(state.sourceMode === "copy"),
      onclick: () => { state.sourceMode = "copy"; renderBody(); },
    });
    right.append(
      h("div", { className: "mg-between" },
        h("div", { className: "mg-seg", role: "group", "aria-label": "Script source" }, srcLLM, srcCopy),
        h("button", {
          type: "button", className: "mg-btn", text: `Saved Scripts (${state.scripts.length})`,
          onclick: () => { state.activeTab = "library"; renderBody(); },
        })
      )
    );

    refs.formatBadge = h("span", { className: "mg-pill mg-mono good" });
    const promptInput = h("textarea", {
      className: "mg-textarea", rows: "3",
      placeholder: "Paste plain scene description or MiniMax H3 structured prompt…",
      oninput: (e) => { state.rawPrompt = e.target.value; updatePromptPreviewUI(); },
    });
    promptInput.value = state.rawPrompt;

    if (state.sourceMode === "llm") {
      const provSelect = h("select", {
        className: "mg-select", "aria-label": "Built-in LLM provider",
        onchange: (e) => { state.selectedProvider = e.target.value; },
      },
        (state.providers.length ? state.providers : [{ id: "global", label: "Global default LLM" }]).map((p) => {
          const opt = h("option", { value: p.id, text: p.label });
          if (p.id === state.selectedProvider) opt.selected = true;
          return opt;
        })
      );
      const genBtn = h("button", {
        type: "button", className: "mg-btn primary",
        disabled: state.generating,
        text: state.generating ? "Generating Three.js…" : "Generate Three.js Script",
        onclick: async () => {
          state.generating = true;
          genBtn.disabled = true;
          genBtn.textContent = "Generating Three.js…";
          try {
            const data = await apiJson("/generate", {
              method: "POST",
              body: JSON.stringify({
                raw_prompt: state.rawPrompt,
                duration: state.duration,
                aspect: state.aspect,
                video_tag: `<Video ${state.targetSlotIndex}>`,
                backend: state.selectedProvider,
              }),
            });
            state.scriptId = null;
            state.title = data.title || "Generated 3D Blocking";
            state.filename = data.filename || "motion_guide.js";
            state.summary = data.summary || "";
            state.category = data.category || "action";
            state.tags = data.tags || [];
            state.colorMap = data.color_map || [];
            state.promptDirective = data.prompt_directive || "";
            state.scriptCode = data.script || "";
            state.llmSource = data.llm_source || state.selectedProvider;
            renderBody();
            await compileAndRunScript();
          } catch (err) {
            alert(err.message || String(err));
          } finally {
            state.generating = false;
            genBtn.disabled = false;
            genBtn.textContent = "Generate Three.js Script";
          }
        },
      });
      right.append(
        h("div", { className: "mg-card" },
          h("div", { className: "mg-between" },
            h("strong", { style: "font-size:12.5px;", text: "Built-in LLM" }),
            provSelect
          ),
          h("div", { className: "mg-between" },
            h("span", { style: "font-size:12px; font-weight:600;", text: "Source Prompt" }),
            refs.formatBadge
          ),
          promptInput,
          h("div", { className: "mg-between" },
            h("span", { className: "mg-muted", style: "font-size:11.5px;", text: "Color-coded low-poly actors & camera blocking" }),
            genBtn
          )
        )
      );
    } else {
      const copyBtn = h("button", {
        type: "button", className: "mg-btn soft", text: "Copy LLM Meta-Prompt",
        onclick: async () => {
          try {
            const data = await apiJson("/meta-prompt", {
              method: "POST",
              body: JSON.stringify({
                raw_prompt: state.rawPrompt,
                duration: state.duration,
                aspect: state.aspect,
                video_tag: `<Video ${state.targetSlotIndex}>`,
              }),
            });
            await navigator.clipboard.writeText(data.meta_prompt);
            copyBtn.textContent = "Copied Meta-Prompt ✓";
            setTimeout(() => { copyBtn.textContent = "Copy LLM Meta-Prompt"; }, 2000);
          } catch (err) {
            alert(err.message || String(err));
          }
        },
      });
      right.append(
        h("div", { className: "mg-card" },
          h("div", { className: "mg-between" },
            h("strong", { style: "font-size:12.5px;", text: "External LLM (Claude, ChatGPT, DeepSeek)" }),
            copyBtn
          ),
          h("div", { className: "mg-between" },
            h("span", { style: "font-size:12px; font-weight:600;", text: "Source Prompt" }),
            refs.formatBadge
          ),
          promptInput,
          h("span", { className: "mg-muted", style: "font-size:12px;", text: "1) Copy Meta-Prompt -> paste into any LLM. 2) Paste the returned JSON or buildScene() JS below and click Run in Stage." })
        )
      );
    }

    // Code editor box
    refs.compilePill = h("span", { className: "mg-pill mg-mono good", text: "OK · 0 errors" });
    const codeArea = h("textarea", {
      className: "mg-code-area", spellcheck: "false",
      oninput: (e) => {
        state.scriptCode = e.target.value;
        state.recordedDirty = true;
        updateStageStatusUI();
      },
    });
    codeArea.value = state.scriptCode;

    const runBtn = h("button", {
      type: "button", className: "mg-btn soft", text: "Run in Stage",
      onclick: () => {
        // Also gracefully accept pasted JSON payloads from external LLMs!
        const raw = state.scriptCode.trim();
        if (raw.startsWith("{") && raw.includes('"script"')) {
          try {
            const obj = JSON.parse(raw);
            if (obj.script) {
              state.scriptCode = obj.script;
              codeArea.value = obj.script;
              if (obj.title) state.title = obj.title;
              if (Array.isArray(obj.color_map)) state.colorMap = obj.color_map;
              if (obj.prompt_directive) state.promptDirective = obj.prompt_directive;
              updatePromptPreviewUI();
            }
          } catch {}
        }
        compileAndRunScript();
      },
    });
    right.append(
      h("div", { className: "mg-code-box" },
        h("div", { className: "mg-code-head" },
          h("div", { className: "mg-row" },
            h("span", { className: "mg-mono", style: "font-size:12px; font-weight:600;", text: state.filename }),
            refs.compilePill
          ),
          runBtn
        ),
        codeArea
      )
    );

    // Auto-adapted prompt preview
    refs.previewFmtBadge = h("span", { className: "mg-pill mg-mono" });
    refs.previewTagBadge = h("span", { className: "mg-pill mg-mono good" });
    refs.previewBox = h("div", { className: "mg-preview-box" });
    right.append(
      h("div", { className: "mg-card" },
        h("div", { className: "mg-between" },
          h("strong", { style: "font-size:12.5px;", text: "Auto-Adapted Prompt Preview" }),
          h("div", { className: "mg-row" }, refs.previewFmtBadge, refs.previewTagBadge)
        ),
        refs.previewBox
      )
    );

    const grid = h("div", { className: "mg-studio" }, left, right);
    updatePromptPreviewUI();
    return grid;
  };

  /* ── Render Script Library Tab ── */
  const renderLibrary = () => {
    const q = state.libQuery.trim().toLowerCase();
    const filtered = state.scripts.filter((s) => {
      if (state.libCategory === "starred" && !s.starred) return false;
      if (state.libCategory !== "all" && state.libCategory !== "starred" && s.category !== state.libCategory) return false;
      if (!q) return true;
      const hay = `${s.title || ""} ${s.summary || ""} ${(s.tags || []).join(" ")} ${s.raw_prompt || ""}`.toLowerCase();
      return hay.includes(q);
    });
    const selected = filtered.find((s) => s.id === state.libSelectedId) || filtered[0] || state.scripts[0] || null;
    if (selected) state.libSelectedId = selected.id;

    const searchInput = h("input", {
      type: "search", className: "mg-input", style: "max-width:300px;",
      placeholder: "Search scripts, tags, or prompts…", value: state.libQuery,
      oninput: (e) => { state.libQuery = e.target.value; renderBody(); },
    });

    const cats = [
      ["all", `All (${state.scripts.length})`],
      ["action", "Action"],
      ["camera", "Camera"],
      ["dialogue", "Dialogue"],
      ["product", "Product"],
      ["starred", "Starred"],
    ];
    const filterRow = h("div", { className: "mg-row" },
      cats.map(([id, label]) =>
        h("button", {
          type: "button",
          className: `mg-btn ${state.libCategory === id ? "soft" : ""}`,
          text: label,
          onclick: () => { state.libCategory = id; renderBody(); },
        })
      )
    );

    const importInput = h("input", {
      type: "file", accept: ".js,.json,.txt", hidden: true,
      onchange: async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const text = await file.text();
        let payload = {
          title: file.name.replace(/\.(js|json|txt)$/i, "").replace(/[_-]+/g, " "),
          filename: file.name.endsWith(".js") ? file.name : `${file.name}.js`,
          script: text,
          origin: state.hostOpts?.host || "h3",
          llm_source: "Imported .js",
        };
        if (file.name.endsWith(".json")) {
          try {
            const parsed = JSON.parse(text);
            if (parsed && parsed.script) payload = { ...payload, ...parsed, id: undefined };
          } catch {}
        }
        try {
          const data = await apiJson("/scripts", { method: "POST", body: JSON.stringify(payload) });
          state.scripts = data.scripts || state.scripts;
          state.libSelectedId = data.script?.id || state.libSelectedId;
          if (refs.libCount) refs.libCount.textContent = String(state.scripts.length);
          renderBody();
        } catch (err) {
          alert(err.message || String(err));
        }
      },
    });

    const left = h("section", { className: "mg-col left" },
      h("div", { className: "mg-between" },
        searchInput,
        h("div", { className: "mg-row" },
          importInput,
          h("button", { type: "button", className: "mg-btn", text: "Import .js", onclick: () => importInput.click() }),
          h("button", {
            type: "button", className: "mg-btn primary", text: "+ New Blank",
            onclick: () => {
              loadScriptIntoStudio({
                id: null,
                title: "New 3D Blocking",
                filename: "custom_blocking.js",
                color_map: [],
                prompt_directive: "",
                script: `function buildScene({ THREE, scene, camera, duration, helpers }) {\n  scene.background = new THREE.Color(0x141f1c);\n  scene.add(helpers.createGroundGrid(20, 0x263b35));\n  const actor = helpers.createHumanoid(0x0ea5e9, 1.0);\n  scene.add(actor);\n  return function update(t, p) {\n    actor.position.x = -3 + p * 6;\n    camera.position.set(0, 2.2, 7.5);\n    camera.lookAt(actor.position.x, 1.1, 0);\n  };\n}`,
              });
            },
          })
        )
      ),
      filterRow,
      h("div", { className: "mg-lib-grid", role: "listbox" },
        filtered.length
          ? filtered.map((sc) =>
              h("button", {
                type: "button",
                className: "mg-lib-card",
                "aria-selected": String(selected && sc.id === selected.id),
                onclick: () => { state.libSelectedId = sc.id; renderBody(); },
              },
                h("div", { className: "mg-between" },
                  h("span", { className: "mg-lib-card-title", text: sc.title || "Untitled" }),
                  h("span", { className: "mg-pill mg-mono", text: `${Number(sc.duration || 6).toFixed(1)}s · ${sc.aspect || "16:9"}` })
                ),
                h("span", { className: "mg-lib-card-summary", text: sc.summary || sc.raw_prompt || sc.filename }),
                h("div", { className: "mg-between", style: "font-size:11px;" },
                  h("span", { className: "mg-mono", style: "color:var(--ink);", text: (sc.tags || []).map((t) => `#${t}`).join(" ") || sc.category }),
                  h("span", { className: "mg-muted", text: `${sc.starred ? "★ " : ""}Used ${sc.uses || 0}×` })
                )
              )
            )
          : h("p", { className: "mg-muted", text: "No saved Three.js scripts match this filter." })
      )
    );

    const inspector = h("aside", { className: "mg-lib-inspector" });
    if (selected) {
      inspector.append(
        h("div", { className: "mg-between" },
          h("div", {},
            h("span", { className: "mg-mono", style: "font-size:10.5px; font-weight:700; color:var(--ink);", text: "SELECTED SCRIPT" }),
            h("h3", { style: "margin:2px 0 0; font-size:16px;", text: selected.title })
          ),
          h("button", {
            type: "button", className: "mg-btn", text: selected.starred ? "★ Starred" : "☆ Star",
            onclick: async () => {
              const data = await apiJson(`/scripts/${encodeURIComponent(selected.id)}/star`, { method: "POST" });
              state.scripts = data.scripts || state.scripts;
              renderBody();
            },
          })
        ),
        h("div", { className: "mg-row" },
          h("span", { className: "mg-pill mg-mono good", text: `${Number(selected.duration || 6).toFixed(1)}s · ${selected.aspect || "16:9"}` }),
          h("span", { className: "mg-pill mg-mono", text: selected.filename || "script.js" }),
          h("span", { className: "mg-pill", text: selected.llm_source || "Saved" })
        ),
        selected.raw_prompt
          ? h("div", { className: "mg-card", style: "background:var(--bg);" },
              h("span", { className: "mg-muted", style: "font-size:11px; font-weight:700;", text: "ORIGINAL PROMPT" }),
              h("p", { style: "margin:0; font-size:12.5px; line-height:1.45;", text: selected.raw_prompt })
            )
          : null,
        h("div", { className: "mg-card", style: "background:var(--bg);" },
          h("span", { className: "mg-muted", style: "font-size:11px; font-weight:700;", text: "ACTOR & PROP COLOR MAP" }),
          h("div", { className: "mg-legend" },
            ...(selected.color_map || []).map((c) =>
              h("span", { className: "mg-swatch" },
                h("i", { style: `background:${c.color || "#0ea5e9"}` }),
                h("span", { text: c.label ? `${c.name} (${c.label})` : c.name })
              )
            )
          )
        ),
        h("div", { style: "display:flex; flex-direction:column; gap:8px; margin-top:auto;" },
          h("button", {
            type: "button", className: "mg-btn primary", style: "min-height:38px;",
            text: "Open in 3D Studio",
            onclick: () => loadScriptIntoStudio(selected),
          }),
          h("div", { style: "display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:6px;" },
            h("button", {
              type: "button", className: "mg-btn", text: "Duplicate",
              onclick: async () => {
                const data = await apiJson(`/scripts/${encodeURIComponent(selected.id)}/duplicate`, { method: "POST" });
                state.scripts = data.scripts || state.scripts;
                state.libSelectedId = data.script?.id || state.libSelectedId;
                if (refs.libCount) refs.libCount.textContent = String(state.scripts.length);
                renderBody();
              },
            }),
            h("button", {
              type: "button", className: "mg-btn", text: "Export .js",
              onclick: () => {
                const blob = new Blob([selected.script || ""], { type: "application/javascript" });
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url; a.download = selected.filename || "motion_guide.js";
                a.click();
                setTimeout(() => URL.revokeObjectURL(url), 1000);
              },
            }),
            h("button", {
              type: "button", className: "mg-btn danger", text: "Delete",
              onclick: async () => {
                if (!confirm(`Delete "${selected.title}" from the shared library?`)) return;
                const data = await apiJson(`/scripts/${encodeURIComponent(selected.id)}`, { method: "DELETE" });
                state.scripts = data.scripts || state.scripts;
                state.libSelectedId = null;
                if (refs.libCount) refs.libCount.textContent = String(state.scripts.length);
                renderBody();
              },
            })
          )
        )
      );
    }
    return h("div", { className: "mg-library" }, left, inspector);
  };

  const renderBody = () => {
    if (!refs.body) return;
    if (refs.tabStudio) refs.tabStudio.setAttribute("aria-pressed", String(state.activeTab === "studio"));
    if (refs.tabLibrary) refs.tabLibrary.setAttribute("aria-pressed", String(state.activeTab === "library"));
    if (refs.libCount) refs.libCount.textContent = String(state.scripts.length);

    if (state.activeTab === "studio") {
      disposeRenderer();
      refs.body.replaceChildren(renderStudio());
      if (state.scriptCode) compileAndRunScript();
    } else {
      stopLoop();
      disposeRenderer();
      refs.body.replaceChildren(renderLibrary());
    }
  };

  const ensureDialog = () => {
    if (state.dialog) return state.dialog;
    refs.hostBadge = h("span", { className: "mg-pill mg-mono good" });
    refs.tabStudio = h("button", {
      type: "button", text: "Studio", "aria-pressed": "true",
      onclick: () => { state.activeTab = "studio"; renderBody(); },
    });
    refs.libCount = h("span", { className: "mg-pill mg-mono good", text: "0" });
    refs.tabLibrary = h("button", {
      type: "button", "aria-pressed": "false",
      onclick: () => { state.activeTab = "library"; renderBody(); },
    }, h("span", { text: "Script Library" }), refs.libCount);

    const closeBtn = h("button", {
      type: "button", className: "mg-btn icon", "aria-label": "Close 3D Motion Guide", text: "✕",
      onclick: closeModal,
    });

    const header = h("header", { className: "mg-head" },
      h("div", { className: "mg-brand" },
        h("div", { className: "mg-cube", "aria-hidden": "true", text: "3D" }),
        h("div", {},
          h("div", { className: "mg-title-row" },
            h("h2", { className: "mg-title", text: "3D Motion Guide" }),
            refs.hostBadge,
            h("span", { className: "mg-pill mg-mono", text: "Three.js · Client WebM" })
          ),
          h("span", { className: "mg-sub", text: "Prototype blocking & camera moves with color-coded low-poly actors, capture client-side WebM, and auto-adapt your prompt." })
        )
      ),
      h("div", { className: "mg-head-right" },
        h("div", { className: "mg-seg", role: "group", "aria-label": "Motion guide view" }, refs.tabStudio, refs.tabLibrary),
        closeBtn
      )
    );

    refs.body = h("div", { className: "mg-body" });
    state.dialog = h("dialog", { className: "mg-dialog", "aria-label": "3D Motion Guide Studio" }, header, refs.body);
    state.dialog.addEventListener("close", () => {
      stopLoop();
      disposeRenderer();
    });
    document.body.appendChild(state.dialog);
    return state.dialog;
  };

  const closeModal = () => {
    stopLoop();
    disposeRenderer();
    if (state.dialog?.open) state.dialog.close();
  };

  const open = async (opts = {}) => {
    ensureDialog();
    state.hostOpts = opts;
    state.activeTab = opts.initialTab === "library" ? "library" : "studio";
    state.rawPrompt = String(opts.prompt || "");
    state.duration = Math.max(1, Math.min(60, Number(opts.duration) || 6.0));
    state.aspect = opts.aspect || aspectFromDims(opts.width, opts.height);
    state.autoSlotIndex = computeAutoSlot(opts);
    state.targetSlotIndex = state.autoSlotIndex;
    state.recordedBlob = null;
    state.recordedDirty = true;
    state.autoUpdatePrompt = true;
    state.playing = true;

    refs.hostBadge.textContent = `${opts.contextLabel || (opts.host === "storyboard" ? "Storyboard" : "MiniMax H3")} · ${state.aspect} · ${state.duration.toFixed(1)}s`;
    state.dialog.showModal();

    // Load config + saved scripts from backend
    try {
      const [cfg, lib] = await Promise.all([apiJson("/config"), apiJson("/scripts")]);
      state.providers = cfg.providers || [];
      state.scripts = lib.scripts || [];
    } catch (err) {
      console.warn("MotionGuideKit load warning:", err);
    }

    // If opening to edit an existing scriptId, load it; else seed with starter if code is empty
    const targetScript = opts.scriptId
      ? state.scripts.find((s) => s.id === opts.scriptId)
      : (!state.scriptCode && state.scripts[0] ? state.scripts[0] : null);
    if (targetScript) {
      state.scriptId = targetScript.id;
      state.title = targetScript.title;
      state.filename = targetScript.filename;
      state.summary = targetScript.summary || "";
      state.category = targetScript.category || "action";
      state.tags = targetScript.tags || [];
      state.colorMap = targetScript.color_map || [];
      state.promptDirective = targetScript.prompt_directive || "";
      state.scriptCode = targetScript.script || "";
      state.llmSource = targetScript.llm_source || "Library";
    }
    renderBody();
  };

  window.MotionGuideKit = {
    open,
    close: closeModal,
    registry,
    detectPromptFormat,
    adaptPrompt,
  };
})();
