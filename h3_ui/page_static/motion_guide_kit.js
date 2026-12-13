/* Shared Three.js 3D Motion Guide Studio & Script Library Kit (MiniMax H3 + Storyboard). */
(() => {
  "use strict";

  const API = "/api/motion-guides";
  const REGISTRY_KEY = "h3_motion_guide_links_v1";
  const THREE_CDNS = [
    "https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js",
    "https://unpkg.com/three@0.169.0/build/three.module.js",
  ];
  const WEBM_MUXER_CDNS = [
    "https://cdn.jsdelivr.net/npm/webm-muxer@5.1.3/build/webm-muxer.mjs",
    "https://unpkg.com/webm-muxer@5.1.3/build/webm-muxer.mjs",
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
        threePromise = null;
        throw lastErr || new Error("Unable to load Three.js module.");
      })();
    }
    return threePromise;
  };

  let muxerPromise = null;
  const loadWebmMuxer = () => {
    if (!muxerPromise) {
      muxerPromise = (async () => {
        let lastErr = null;
        for (const url of WEBM_MUXER_CDNS) {
          try {
            const mod = await import(/* @vite-ignore */ url);
            if (mod?.Muxer && mod?.ArrayBufferTarget) return mod;
          } catch (err) {
            lastErr = err;
          }
        }
        muxerPromise = null;
        throw lastErr || new Error("Unable to load webm-muxer module.");
      })();
    }
    return muxerPromise;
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
      map[k] = { directive: info.directive || "", scriptId: info.scriptId || null, title: info.title || "3D Motion Guide", updatedAt: Date.now() };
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
    async sync() {
      try {
        const data = await apiJson("/links");
        const serverLinks = data?.links;
        if (!serverLinks || typeof serverLinks !== "object") return false;
        const map = this._read();
        let changed = false;
        for (const [k, info] of Object.entries(serverLinks)) {
          if (!k || !info) continue;
          const prev = map[k];
          const next = {
            directive: info.directive || prev?.directive || "",
            scriptId: info.script_id || prev?.scriptId || null,
            title: info.title || prev?.title || "3D Motion Guide",
            updatedAt: Number(info.updated_at || 0) * 1000 || prev?.updatedAt || Date.now(),
          };
          if (!prev || prev.scriptId !== next.scriptId || prev.title !== next.title || prev.directive !== next.directive) {
            map[k] = next;
            changed = true;
          }
        }
        if (changed) this._write(map);
        return changed;
      } catch {
        return false;
      }
    },
  };

  /* ── Prompt format detection & <Video N> adaptation (mirrors backend) ── */
  const H3_HEADER_RE = /(?:^|\n)\s*(integrated_multimodal_description|detailed_description|retention_analysis|subject_definitions|overall_soundscape|non_diegetic_music)\s*:/i;
  const DETAILED_DESC_RE = /(?:^|\n)\s*(detailed_description|integrated_multimodal_description)\s*:/i;
  const RETENTION_SECTION_RE = /(?:^|\n)\s*retention_analysis\s*:/i;
  const NEXT_SECTION_RE = /\n\s*(?:detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music|summary|subject_definitions)\s*:/i;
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
      .map((c) => ((c.label || c.color) ? `${String(c.label || c.color).toLowerCase()} = ${c.name}` : c.name))
      .join(", ");
    return legend
      ? `Follow the character poses, movement trajectories, and camera motion in ${tag} (${legend}).`
      : `Follow the character poses, movement trajectories, and camera motion in ${tag}.`;
  };

  const adaptPrompt = (rawPrompt, videoTag, directive, colorMap, previous = "") => {
    const tag = normalizeVideoTag(videoTag);
    const text = String(rawPrompt || "").trim();
    const format = detectPromptFormat(text);
    const line = buildDirective(tag, directive, colorMap);
    // Only replace a known guide. Free-form "Follow the ..." can be dialogue or sound design.
    const prior = previous && previous.includes(tag) ? previous : line;
    const audio = /^[ \t]*(?:overall_soundscape|non_diegetic_music)\s*:/im.exec(text);
    const visual = audio ? text.slice(0, audio.index).trimEnd() : text;
    const suffix = audio ? "\n" + text.slice(audio.index) : "";
    const known = visual.includes(prior) ? prior : line;
    const standard = "Follow the character poses, movement trajectories, and camera motion in " + tag;
    const escapedTag = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    let cleaned = (visual.includes(known)
      ? visual.replace(known, "")
      : visual.replace(new RegExp(standard + "(?: \\([^\\n]*?\\))?\\.", "i"), "")
    );
    cleaned = cleaned.replace(new RegExp(`(?:^|\\n)${escapedTag}\\s*:\\s*motion_and_camera_reference[^\\n]*`, "i"), "").trim();

    if (format === "h3") {
      const retMatch = RETENTION_SECTION_RE.exec(cleaned);
      if (retMatch) {
        const afterRetStart = retMatch.index + retMatch[0].length;
        const nextMatch = NEXT_SECTION_RE.exec(cleaned.slice(afterRetStart));
        const retEnd = nextMatch ? afterRetStart + nextMatch.index : cleaned.length;
        const retBlock = cleaned.slice(afterRetStart, retEnd);
        if (!new RegExp(`(?:^|\\n)\\s*${escapedTag}\\s*:`, "i").test(retBlock)) {
          const retLine = `${tag}: motion_and_camera_reference - follow the camera trajectory, framing, timing, and character blocking poses while replacing the low-poly color-coded blockout with the target visual style and subjects.`;
          cleaned = `${cleaned.slice(0, retEnd).trimEnd()}\n${retLine}${cleaned.slice(retEnd)}`;
        }
      }
    }

    let anchorEnd = 0;
    if (format === "h3") {
      const desc = DETAILED_DESC_RE.exec(cleaned);
      if (desc) {
        const descEnd = desc.index + desc[0].length;
        const shotInDesc = SHOT_TAG_RE.exec(cleaned.slice(descEnd));
        anchorEnd = shotInDesc ? descEnd + shotInDesc.index + shotInDesc[0].length : descEnd;
      } else {
        const shot = SHOT_TAG_RE.exec(cleaned);
        anchorEnd = shot ? shot.index + shot[0].length : 0;
      }
    }
    const prompt = (anchorEnd > 0 && cleaned[anchorEnd] === "\n"
      ? `${cleaned.slice(0, anchorEnd)}\n${line} ${cleaned.slice(anchorEnd).trimStart()}`.trimEnd()
      : [cleaned.slice(0, anchorEnd), line, cleaned.slice(anchorEnd).trimStart()].filter(Boolean).join(" ")
    ) + suffix;
    return { prompt, format, videoTag: tag, directive: line };
  };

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
    const stamp = Date.now().toString(36);
    return `motion_guide_${slug || "scene"}_${stamp}.webm`;
  };

  /* ── Main Singleton Modal Controller ── */
  const state = {
    dialog: null,
    hostOpts: null,
    activeTab: "studio",
    sourceMode: "llm",
    camMode: "shot",
    showGrid: false,
    playing: true,
    recording: false,
    generating: false,
    finetuning: false,
    applying: false,
    autoUpdatePrompt: true,
    lastRenderMs: 0,
    lastRenderEngine: "",

    // Finetune (surgical patch) state
    finetuneInstruction: "",
    finetuneNote: "",
    prevFinetuneSnapshot: null,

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

  const guideDimensions = ({width, height}, aspect) => {
    if (!(width > 0 && height > 0)) return canvasDimsForAspect(aspect);
    // Keep the host framing and limit the cost of 24 fps real-time capture.
    const scale = Math.min(1, 960 / Math.max(width, height), Math.sqrt(460800 / (width * height)));
    return [width, height].map((size) => Math.max(2, 2 * Math.round(size * scale / 2)));
  };

  const stopLoop = () => {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  };

  const disposeScene = () => {
    state.scene?.traverse((object) => {
      object.geometry?.dispose();
      for (const material of [object.material].flat()) {
        if (!material) continue;
        for (const value of Object.values(material)) if (value?.isTexture) value.dispose();
        material.dispose();
      }
    });
    state.scene = null;
  };

  const disposeRenderer = () => {
    stopLoop();
    state.updateFn = null;
    disposeScene();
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
        state.playing = false;
        state.updateFn = null;
        state.compileError = `Runtime error: ${err.message || err}`;
        updateStageStatusUI();
        if (state.recording) throw err;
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
    if (state.review || !state.scriptCode) return;
    const canvas = refs.canvas;
    const script = state.scriptCode;
    const isCurrent = () => canvas === refs.canvas && canvas.isConnected && state.dialog.open &&
      !state.review && script === state.scriptCode;
    stopLoop();
    state.updateFn = null;
    state.compileError = "";
    state.recordedDirty = true;
    state.recordedBlob = null;
    updateStageStatusUI();

    try {
      const THREE = await loadThree();
      if (!isCurrent()) return;
      state.THREE = THREE;
      const [cw, ch] = guideDimensions(state.hostOpts, state.aspect);
      state.width = cw;
      state.height = ch;

      if (refs.stageWrap) refs.stageWrap.style.aspectRatio = `${cw} / ${ch}`;
      if (state.renderer && state.renderer.domElement !== refs.canvas) {
        disposeRenderer();
      }
      if (!state.renderer && refs.canvas) {
        state.renderer = new THREE.WebGLRenderer({
          canvas: refs.canvas,
          antialias: true,
          preserveDrawingBuffer: true,
          powerPreference: "high-performance",
        });
      }
      if (!state.renderer) return;
      state.renderer.setPixelRatio(1);
      state.renderer.setSize(cw, ch, false);

      disposeScene();
      const scene = new THREE.Scene();
      state.scene = scene;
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
      const normalized = String(script)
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

      state.shotCamera = shotCamera;
      state.orbitCamera = orbitCamera;
      state.updateFn = updateFn;
      state.compileError = "";
      renderFrameAt(0);
      startLoop();
    } catch (err) {
      if (!isCurrent()) return;
      state.compileError = err?.message || String(err);
      state.updateFn = null;
    }
    updateStageStatusUI();
  };

  const pickWebCodecsConfig = async (width, height, fps) => {
    if (typeof VideoEncoder !== "function" || typeof VideoFrame !== "function") return null;
    if (!width || !height || width % 2 !== 0 || height % 2 !== 0) return null;
    const candidates = [
      { codec: "vp09.00.10.08", muxerCodec: "V_VP9", hardwareAcceleration: "prefer-hardware" },
      { codec: "vp8", muxerCodec: "V_VP8", hardwareAcceleration: "prefer-hardware" },
      { codec: "vp09.00.10.08", muxerCodec: "V_VP9", hardwareAcceleration: "no-preference" },
      { codec: "vp8", muxerCodec: "V_VP8", hardwareAcceleration: "no-preference" },
    ];
    for (const c of candidates) {
      try {
        const support = await VideoEncoder.isConfigSupported({
          codec: c.codec,
          width,
          height,
          bitrate: 4_000_000,
          framerate: fps,
          hardwareAcceleration: c.hardwareAcceleration,
        });
        if (support?.supported) {
          return {
            config: support.config,
            muxerCodec: c.muxerCodec,
            hardware: c.hardwareAcceleration === "prefer-hardware",
          };
        }
      } catch {}
    }
    return null;
  };

  const encodeGuideWebCodecs = async (fps, frames) => {
    const width = refs.canvas?.width || state.width;
    const height = refs.canvas?.height || state.height;
    const [chosen, muxerMod] = await Promise.all([
      pickWebCodecsConfig(width, height, fps),
      loadWebmMuxer().catch(() => null),
    ]);
    if (!chosen || !muxerMod) return null;

    const { Muxer, ArrayBufferTarget } = muxerMod;
    const muxer = new Muxer({
      target: new ArrayBufferTarget(),
      video: { codec: chosen.muxerCodec, width, height, frameRate: fps },
      firstTimestampBehavior: "offset",
    });

    let encodeError = null;
    const encoder = new VideoEncoder({
      output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
      error: (err) => { encodeError = err || new Error("WebCodecs encoding failed."); },
    });

    const label = chosen.hardware ? "GPU" : "fast";
    try {
      encoder.configure(chosen.config);
      const frameDurationUs = Math.round(1_000_000 / fps);
      for (let i = 0; i < frames; i++) {
        if (encodeError) throw encodeError;
        if (state.renderer.getContext().isContextLost()) throw new Error("WebGL context lost. Reopen the studio.");
        renderFrameAt(i / fps, true);
        const frame = new VideoFrame(refs.canvas, {
          timestamp: Math.round((i * 1_000_000) / fps),
          duration: frameDurationUs,
        });
        try {
          encoder.encode(frame, { keyFrame: i % (fps * 2) === 0 });
        } finally {
          frame.close();
        }
        if (encoder.encodeQueueSize > 8) {
          await new Promise((resolve) => {
            const timer = setTimeout(() => { encoder.ondequeue = null; resolve(); }, 2000);
            encoder.ondequeue = () => { clearTimeout(timer); encoder.ondequeue = null; resolve(); };
          });
        }
        if (i % 6 === 0 || i === frames - 1) {
          if (refs.recStatus) refs.recStatus.textContent = `Rendering ${i + 1}/${frames} (${label})…`;
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
      }
      if (encodeError) throw encodeError;
      await encoder.flush();
      if (encodeError) throw encodeError;
      muxer.finalize();
      const blob = new Blob([muxer.target.buffer], { type: "video/webm" });
      if (!blob.size) throw new Error("Encoded WebM was empty.");
      return blob;
    } finally {
      try { if (encoder.state !== "closed") encoder.close(); } catch {}
    }
  };

  const recordGuideWebM = async () => {
    if (state.recording) throw new Error("Recording already in progress.");
    state.recordedBlob = null;
    state.recordedDirty = true;

    const prevPlaying = state.playing;
    const prevTime = state.currentTime;
    state.recording = true;
    state.playing = false;
    updateStageStatusUI();
    let stream, recorder, timeout;
    try {
      if (!state.renderer || !state.updateFn) await compileAndRunScript();
      if (state.compileError || !state.updateFn) throw new Error(state.compileError || "Stage is not ready.");
      const fps = 24;
      const frames = Math.round(state.duration * fps);

      // Fast non-real-time GPU-accelerated path via WebCodecs + webm-muxer.
      try {
        const t0 = performance.now();
        const fastBlob = await encodeGuideWebCodecs(fps, frames);
        if (fastBlob) {
          state.recordedBlob = fastBlob;
          state.recordedDirty = false;
          state.lastRenderMs = Math.max(1, Math.round(performance.now() - t0));
          state.lastRenderEngine = "WebCodecs GPU";
          return fastBlob;
        }
      } catch (err) {
        console.warn("WebCodecs fast encode failed, falling back to MediaRecorder:", err);
      }

      // Real-time fallback via MediaRecorder.
      if (typeof MediaRecorder === "undefined" || !refs.canvas?.captureStream) {
        throw new Error("This browser cannot record canvas video. Try Chrome or Edge.");
      }
      const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
        .find((type) => MediaRecorder.isTypeSupported(type));
      if (!mimeType) throw new Error("WebM recording is unavailable. Try Chrome or Edge.");

      const chunks = [];
      renderFrameAt(0, true);
      stream = refs.canvas.captureStream(fps);
      recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_000_000 });
      let failure;
      recorder.ondataavailable = ({data}) => { if (data?.size) chunks.push(data); };
      const done = new Promise((resolve) => {
        recorder.onstop = resolve;
        recorder.onerror = (event) => {
          failure = event.error || new Error("Recording failed.");
          resolve();
        };
      });
      recorder.start();
      const start = performance.now();
      for (let i = 0; i < frames; i++) {
        if (failure) throw failure;
        if (document.hidden || recorder.state !== "recording" ||
            performance.now() - start - i * 1000 / fps > 500) {
          throw new Error("Recording interrupted. Keep this tab visible and retry.");
        }
        if (state.renderer.getContext().isContextLost()) throw new Error("WebGL context lost. Reopen the studio.");
        renderFrameAt(i / fps, true);
        refs.recStatus.textContent = "Recording " + (i + 1) + "/" + frames + "...";
        const wait = start + (i + 1) * 1000 / fps - performance.now();
        await new Promise((resolve) => setTimeout(resolve, Math.max(0, wait)));
      }
      recorder.stop();
      await Promise.race([done, new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("Recording timed out. Retry rendering.")), 10000);
      })]);
      if (failure) throw failure;
      const blob = new Blob(chunks, {type: "video/webm"});
      if (!blob.size) throw new Error("Recording was empty. Retry rendering.");
      state.recordedBlob = blob;
      state.recordedDirty = false;
      state.lastRenderMs = Math.max(1, Math.round(performance.now() - start));
      state.lastRenderEngine = "WebM";
      return blob;
    } finally {
      clearTimeout(timeout);
      if (recorder?.state === "recording") recorder.stop();
      stream?.getTracks().forEach((track) => track.stop());
      state.recording = false;
      state.playing = prevPlaying && !state.compileError;
      updateStageStatusUI();
      if (state.updateFn) renderFrameAt(prevTime);
    }
  };

  const updateHostBadge = () => {
    const opts = state.hostOpts;
    refs.hostBadge.textContent = `${opts.contextLabel || (opts.host === "storyboard" ? "Storyboard" : "MiniMax H3")} · ${state.aspect} · ${state.duration.toFixed(1)}s`;
    if (refs.linkedBadge) {
      if (opts?.editSlotIndex) {
        refs.linkedBadge.hidden = false;
        refs.linkedBadge.textContent = `Editing <Video ${opts.editSlotIndex}>`;
      } else {
        refs.linkedBadge.hidden = true;
      }
    }
  };

  const updateStageStatusUI = () => {
    const busy = state.recording || state.applying || state.generating || state.finetuning;
    refs.body.inert = busy;
    refs.tabStudio.disabled = refs.tabLibrary.disabled = busy;
    if (refs.stageMsg) {
      if (state.review || !state.scriptCode) {
        refs.stageMsg.hidden = false;
        refs.stageMsg.textContent = state.review
          ? "Review the JavaScript, then choose Run in Stage. Only run code you trust. It runs with access to this page."
          : "Generate a script, paste code, or choose a guide from the library.";
      } else if (state.compileError) {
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
      refs.compilePill.textContent = state.compileError ? "Script error" : !state.updateFn ? "Not running" : "OK · 0 errors";
      refs.compilePill.className = `mg-pill mg-mono ${state.compileError ? "err" : "good"}`;
    }
    if (refs.recBadge) {
      if (state.recording) {
        refs.recBadge.textContent = "RENDERING WEBM…";
        refs.recBadge.className = "mg-hud-badge mg-mono rec";
      } else if (state.recordedBlob && !state.recordedDirty) {
        const kb = Math.max(1, Math.round(state.recordedBlob.size / 1024));
        const sec = state.lastRenderMs ? ` · ${(state.lastRenderMs / 1000).toFixed(1)}s` : "";
        refs.recBadge.textContent = `WEBM READY · ${kb} KB${sec}`;
        refs.recBadge.className = "mg-hud-badge mg-mono ready";
      } else {
        refs.recBadge.textContent = "LIVE PREVIEW";
        refs.recBadge.className = "mg-hud-badge mg-mono";
      }
    }
    if (refs.recStatus && !state.recording) {
      if (state.recordedBlob && !state.recordedDirty) {
        const kb = Math.max(1, Math.round(state.recordedBlob.size / 1024));
        const eng = state.lastRenderEngine ? `${state.lastRenderEngine} · ` : "";
        const sec = state.lastRenderMs ? ` (${(state.lastRenderMs / 1000).toFixed(1)}s)` : "";
        refs.recStatus.textContent = `${eng}${kb} KB${sec}`;
        refs.recStatus.className = "mg-pill mg-mono good";
      } else {
        refs.recStatus.textContent = state.review ? "Run in Stage to enable recording" : "Apply renders the shot camera";
        refs.recStatus.className = "mg-pill mg-mono warn";
      }
    }
    if (refs.playBtn) {
      refs.playBtn.disabled = refs.scrubber.disabled = !state.updateFn;
      refs.playBtn.textContent = state.playing ? "Pause" : "Play";
    }
    if (refs.gridBtn) refs.gridBtn.textContent = `Grid: ${state.showGrid ? "On" : "Off"}`;
    if (refs.camHud) refs.camHud.textContent = !state.recording && state.camMode === "orbit" ? "ORBIT INSPECT · DRAG" : `SHOT CAM · ${state.aspect}`;
    if (refs.applyBtn) {
      const tag = `<Video ${state.targetSlotIndex}>`;
      refs.applyBtn.disabled = busy || !state.updateFn || Boolean(state.compileError);
      refs.recordBtn.disabled = refs.applyBtn.disabled;
      refs.applyBtn.textContent = state.applying
        ? "Attaching…"
        : state.recording
          ? "Recording WebM…"
          : `Apply to ${tag}${state.autoUpdatePrompt ? " & Update Prompt" : ""}`;
    }
  };

  const adaptedForSlot = (tag) => {
    const media = state.hostOpts.existingVideos?.find((v) => v.index === state.targetSlotIndex);
    return adaptPrompt(state.rawPrompt, tag, state.promptDirective, state.colorMap, registry.get(media?.name)?.directive);
  };

  const updatePromptPreviewUI = () => {
    const tag = `<Video ${state.targetSlotIndex}>`;
    const adapted = adaptedForSlot(tag);
    const fmtLabel = adapted.format === "h3" ? "MiniMax H3 Format" : "Plain Language";
    if (refs.formatBadge) refs.formatBadge.textContent = `Auto: ${fmtLabel}`;
    if (refs.previewFmtBadge) refs.previewFmtBadge.textContent = `${fmtLabel} preserved`;
    if (refs.previewTagBadge) refs.previewTagBadge.textContent = `${tag} linked`;
    if (refs.autoCheckLabel) {
      refs.autoCheckLabel.textContent = `Auto-adapt prompt (${fmtLabel}) to follow ${tag} poses, trajectories & camera while preserving existing refs & audio sections.`;
    }
    if (refs.previewBox) {
      refs.previewBox.parentElement.hidden = !state.autoUpdatePrompt;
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

  const normalizeColors = (colors) => Array.isArray(colors)
    ? colors.filter((color) => color && typeof color.name === "string").slice(0, 8)
    : [];

  const scriptSnapshot = () => ({
    title: state.title,
    filename: state.filename,
    script: state.scriptCode,
    summary: state.summary,
    category: state.category,
    duration: state.duration,
    aspect: state.aspect,
    color_map: state.colorMap,
    prompt_directive: state.promptDirective,
    tags: state.tags,
    origin: state.hostOpts?.host || "h3",
    llm_source: state.llmSource,
  });

  const loadScriptIntoStudio = (item, { switchTab = true, seedPrompt = true } = {}) => {
    if (!item) return;
    state.scriptId = item.id || null;
    state.builtin = Boolean(item.builtin);
    state.title = item.title || "Untitled 3D Guide";
    state.filename = item.filename || "motion_guide.js";
    state.summary = item.summary || "";
    state.category = item.category || "action";
    state.tags = Array.isArray(item.tags) ? [...item.tags] : [];
    state.llmSource = item.llm_source || "Library";
    state.colorMap = normalizeColors(item.color_map);
    state.promptDirective = item.prompt_directive || "";
    state.scriptCode = item.script || "";
    state.review = Boolean(state.scriptCode && !item.builtin);
    state.playing = true;
    state.currentTime = 0;
    state.compileError = "";
    if (seedPrompt && !state.rawPrompt && item.raw_prompt) state.rawPrompt = item.raw_prompt;
    state.recordedBlob = null;
    state.recordedDirty = true;
    if (switchTab) state.activeTab = "studio";
    renderBody();
  };

  /* ── Render Studio Tab ── */
  const renderStudio = () => {
    const left = h("section", { className: "mg-col left", "aria-label": "3D Stage and Video Capture" });
    const right = h("section", { className: "mg-col", "aria-label": "Script Generator and Editor" });

    // Stage top controls
    const selectCamera = (mode) => {
      state.camMode = mode;
      camShotBtn.setAttribute("aria-pressed", String(mode === "shot"));
      camOrbitBtn.setAttribute("aria-pressed", String(mode === "orbit"));
      renderFrameAt(state.currentTime);
      updateStageStatusUI();
    };
    const camShotBtn = h("button", {
      type: "button", text: "Shot Camera", "aria-pressed": String(state.camMode === "shot"),
      onclick: () => selectCamera("shot"),
    });
    const camOrbitBtn = h("button", {
      type: "button", text: "Orbit Inspect", "aria-pressed": String(state.camMode === "orbit"),
      onclick: () => selectCamera("orbit"),
    });
    refs.gridBtn = h("button", {
      type: "button", className: "mg-btn", text: `Grid: ${state.showGrid ? "On" : "Off"}`,
      onclick: () => { state.showGrid = !state.showGrid; state.recordedDirty = true; renderFrameAt(state.currentTime); updateStageStatusUI(); },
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
      if (state.camMode !== "orbit") selectCamera("orbit");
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
        e.target.value = String(state.duration);
        updateHostBadge();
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
    const recordBtn = refs.recordBtn = h("button", {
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
              ...scriptSnapshot(),
              id: state.builtin ? null : state.scriptId,
              raw_prompt: state.rawPrompt,
            }),
          });
          if (!saveLibBtn.isConnected) return;
          state.builtin = false;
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
          disabled: state.hostOpts.host === "storyboard" && idx > state.hostOpts.existingVideos.length + 1,
          onclick: () => {
            state.targetSlotIndex = idx;
            Array.from(slotSeg.children).forEach((button, i) => button.setAttribute("aria-pressed", String(i + 1 === idx)));
            updatePromptPreviewUI();
          },
        })
      )
    );
    refs.slotNote = h("span", { className: "mg-mono mg-muted", style: "font-size:11px;" });
    refs.applyBtn = h("button", {
      type: "button", className: "mg-btn primary", style: "min-height:38px; padding:0 16px;",
      onclick: async () => {
        if (state.applying || state.recording || !state.updateFn) return;
        const existing = state.hostOpts.existingVideos?.find((video) => video.index === state.targetSlotIndex);
        if (existing && state.hostOpts.editSlotIndex !== existing.index &&
            !confirm("Replace <Video " + existing.index + "> (" + existing.name + ")?")) return;
        state.applying = true;
        updateStageStatusUI();
        try {
          const blob = (state.recordedBlob && !state.recordedDirty)
            ? state.recordedBlob
            : await recordGuideWebM();
          const filename = slugFilename(state.title);
          const videoTag = `<Video ${state.targetSlotIndex}>`;
          const adapted = adaptedForSlot(videoTag);
          const linkMedia = (name) => {
            // The storyboard stores a generated basename. Persist server-side so Edit 3D reloads the exact script across reloads/devices.
            const snapshot = scriptSnapshot();
            const directive = state.autoUpdatePrompt ? adapted.directive : registry.get(existing?.name)?.directive;
            const key = REGISTRY_KEY + ":" + registry._key(name);
            try {
              if (state.builtin) sessionStorage.removeItem(key);
              else sessionStorage.setItem(key, JSON.stringify(snapshot));
            } catch {}
            registry.link(name, {
              scriptId: state.scriptId, title: state.title,
              directive,
            });
            apiJson("/links", {
              method: "POST",
              body: JSON.stringify({
                media_name: name,
                ...snapshot,
                id: state.scriptId,
                script_id: state.scriptId,
                builtin: state.builtin,
                raw_prompt: state.rawPrompt,
                directive: directive || "",
              }),
            }).catch(() => {});
          };
          if (typeof state.hostOpts?.onApply === "function") {
            await state.hostOpts.onApply({
              linkMedia,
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
          if (state.scriptId) {
            apiJson(`/scripts/${encodeURIComponent(state.scriptId)}/use`, { method: "POST" }).catch(() => {});
          }
          closeModal(true);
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
          const host = state.hostOpts;
          state.generating = true;
          updateStageStatusUI();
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
            if (state.hostOpts !== host || !state.dialog.open) return;
            state.generating = false;
            loadScriptIntoStudio({...data, builtin: false});
          } catch (err) {
            if (state.hostOpts === host && state.dialog.open) alert(err.message || String(err));
          } finally {
            if (state.hostOpts !== host) return;
            state.generating = false;
            updateStageStatusUI();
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

    // Finetune Current Script (surgical search-and-replace patch via built-in LLM)
    const finetuneInput = h("input", {
      type: "text",
      className: "mg-input",
      style: "flex:1 1 200px;",
      value: state.finetuneInstruction,
      placeholder: "Tweak without regenerating (e.g. orbit faster, raise camera, brighter flash)…",
      "aria-label": "Natural language script tweak",
      oninput: (e) => { state.finetuneInstruction = e.target.value; },
      onkeydown: (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          finetuneBtn.click();
        }
      },
    });
    const runFinetune = async () => {
      const instruction = String(state.finetuneInstruction || "").trim();
      if (!instruction) { finetuneInput.focus(); return; }
      if (!String(state.scriptCode || "").trim()) {
        alert("Generate, paste, or load a Three.js script before finetuning.");
        return;
      }
      const host = state.hostOpts;
      const beforeSnapshot = {
        ...scriptSnapshot(),
        id: state.scriptId,
        builtin: state.builtin,
      };
      state.finetuning = true;
      updateStageStatusUI();
      finetuneBtn.disabled = true;
      finetuneBtn.textContent = "Patching…";
      try {
        const data = await apiJson("/finetune", {
          method: "POST",
          body: JSON.stringify({
            current_script: state.scriptCode,
            instruction,
            raw_prompt: state.rawPrompt,
            duration: state.duration,
            aspect: state.aspect,
            video_tag: `<Video ${state.targetSlotIndex}>`,
            color_map: state.colorMap,
            prompt_directive: state.promptDirective,
            backend: state.selectedProvider,
          }),
        });
        if (state.hostOpts !== host || !state.dialog.open) return;
        state.prevFinetuneSnapshot = beforeSnapshot;
        state.finetuneInstruction = "";
        const badge = data.patch_mode === "diff"
          ? `Patched · ${data.edits_applied} ${data.edits_applied === 1 ? "edit" : "edits"}`
          : "Updated script";
        state.finetuneNote = data.summary ? `${badge} — ${data.summary}` : badge;
        state.finetuning = false;
        state.builtin = false;
        state.review = false;
        state.scriptCode = data.script || state.scriptCode;
        state.colorMap = normalizeColors(data.color_map);
        if (data.prompt_directive) state.promptDirective = data.prompt_directive;
        state.llmSource = data.llm_source || state.llmSource;
        state.recordedBlob = null;
        state.recordedDirty = true;
        renderBody();
      } catch (err) {
        if (state.hostOpts === host && state.dialog.open) alert(err.message || String(err));
      } finally {
        if (state.hostOpts !== host) return;
        state.finetuning = false;
        updateStageStatusUI();
        finetuneBtn.disabled = false;
        finetuneBtn.textContent = "Apply Tweak";
      }
    };
    const finetuneBtn = h("button", {
      type: "button",
      className: "mg-btn soft",
      disabled: state.finetuning || !state.scriptCode,
      text: state.finetuning ? "Patching…" : "Apply Tweak",
      onclick: runFinetune,
    });
    const undoFinetuneBtn = state.prevFinetuneSnapshot
      ? h("button", {
          type: "button",
          className: "mg-btn",
          text: "Undo",
          title: "Revert the last script tweak",
          onclick: () => {
            const snap = state.prevFinetuneSnapshot;
            state.prevFinetuneSnapshot = null;
            state.finetuneNote = "Reverted last tweak.";
            loadScriptIntoStudio(snap, { switchTab: false, seedPrompt: false });
          },
        })
      : null;

    const quickTweaks = [
      ["Camera closer", "Bring the camera 25% closer to the main subject while keeping full-body framing."],
      ["Orbit faster", "Make the camera orbit slightly faster and more dynamic without changing the shot cuts."],
      ["Raise framing", "Raise the camera height slightly so more of the environment and character poses are clearly visible."],
      ["Slower motion", "Slow down the character movement slightly for clearer, more readable pose beats."],
    ];
    const quickChipRow = h("div", { className: "mg-chip-row" },
      quickTweaks.map(([label, prompt]) =>
        h("button", {
          type: "button",
          className: "mg-quick-chip",
          text: label,
          title: prompt,
          onclick: () => {
            state.finetuneInstruction = prompt;
            finetuneInput.value = prompt;
            finetuneInput.focus();
          },
        })
      )
    );

    right.append(
      h("div", { className: "mg-card mg-finetune-card" },
        h("div", { className: "mg-between" },
          h("div", { className: "mg-row" },
            h("strong", { style: "font-size:12px;", text: "Finetune Current Script" }),
            h("span", { className: "mg-pill mg-mono good", text: "Surgical Patch" })
          ),
          undoFinetuneBtn
        ),
        h("div", { className: "mg-row", style: "flex-wrap:nowrap;" }, finetuneInput, finetuneBtn),
        quickChipRow,
        state.finetuneNote
          ? h("span", { className: "mg-finetune-note", text: state.finetuneNote })
          : null
      )
    );

    // Code editor box
    refs.compilePill = h("span", { className: "mg-pill mg-mono good", text: "OK · 0 errors" });
    const codeArea = h("textarea", {
      className: "mg-code-area", spellcheck: "false",
      oninput: (e) => {
        state.review = true;
        if (state.builtin) state.scriptId = null;
        state.builtin = false;
        state.scriptCode = e.target.value;
        state.compileError = "";
        state.updateFn = null;
        stopLoop();
        state.recordedDirty = true;
        updateStageStatusUI();
      },
      onkeydown: (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          runBtn.click();
        }
      },
    });
    codeArea.value = state.scriptCode;

    const copyCodeBtn = h("button", {
      type: "button", className: "mg-btn", text: "Copy JS",
      onclick: async () => {
        try {
          await navigator.clipboard.writeText(state.scriptCode || "");
          copyCodeBtn.textContent = "Copied ✓";
          setTimeout(() => { copyCodeBtn.textContent = "Copy JS"; }, 1600);
        } catch {}
      },
    });

    const runBtn = h("button", {
      type: "button", className: "mg-btn soft", text: "Run in Stage",
      onclick: () => {
        state.review = false;
        if (state.compileError || !state.updateFn) state.playing = true;
        // Also gracefully accept pasted JSON payloads from external LLMs!
        const raw = state.scriptCode.trim();
        if (raw.startsWith("{") && raw.includes('"script"')) {
          try {
            const obj = JSON.parse(raw);
            if (obj.script) {
              state.scriptCode = obj.script;
              codeArea.value = obj.script;
              if (obj.title) state.title = obj.title;
              state.colorMap = normalizeColors(obj.color_map);
              state.promptDirective = obj.prompt_directive || "";
              refs.directiveInput.value = state.promptDirective;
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
          h("div", { className: "mg-row" }, copyCodeBtn, runBtn)
        ),
        codeArea
      )
    );

    // Auto-adapted prompt preview
    refs.previewFmtBadge = h("span", { className: "mg-pill mg-mono" });
    refs.previewTagBadge = h("span", { className: "mg-pill mg-mono good" });
    refs.directiveInput = h("textarea", {
      className: "mg-input", rows: "2", "aria-label": "Motion instruction",
      placeholder: "Optional motion instruction. Use {VIDEO_TAG} for the selected reference.",
      oninput: (event) => {
        state.promptDirective = event.target.value;
        if (state.builtin) state.scriptId = null;
        state.builtin = false;
        updatePromptPreviewUI();
      },
    });
    refs.directiveInput.value = state.promptDirective;
    refs.previewBox = h("div", { className: "mg-preview-box" });
    right.append(
      h("div", { className: "mg-card" },
        h("div", { className: "mg-between" },
          h("strong", { style: "font-size:12.5px;", text: "Auto-Adapted Prompt Preview" }),
          h("div", { className: "mg-row" }, refs.previewFmtBadge, refs.previewTagBadge)
        ),
        refs.directiveInput,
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
    const selected = filtered.find((s) => s.id === state.libSelectedId) || filtered[0] || null;
    if (selected) state.libSelectedId = selected.id;

    const searchInput = refs.searchInput = h("input", {
      type: "search", className: "mg-input", style: "max-width:300px;",
      placeholder: "Search scripts, tags, or prompts…", value: state.libQuery,
      oninput: (e) => {
        const {value, selectionStart} = e.target;
        state.libQuery = value;
        renderBody();
        refs.searchInput.focus();
        refs.searchInput.setSelectionRange(selectionStart, selectionStart);
      },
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
            ...normalizeColors(selected.color_map).map((c) =>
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
    refs.linkedBadge = h("span", { className: "mg-pill mg-mono", hidden: true });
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
            refs.linkedBadge,
            h("span", { className: "mg-pill mg-mono", text: "Three.js · WebCodecs GPU" })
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
    state.dialog.addEventListener("cancel", (event) => {
      if (state.recording || state.applying) event.preventDefault();
    });
    state.dialog.addEventListener("close", () => {
      if (state.dialog.open) return;
      stopLoop();
      disposeRenderer();
    });
    document.body.appendChild(state.dialog);
    return state.dialog;
  };

  const closeModal = (completed = false) => {
    if (state.recording || (state.applying && completed !== true)) return;
    stopLoop();
    disposeRenderer();
    if (state.dialog?.open) state.dialog.close();
  };

  const open = async (opts = {}) => {
    ensureDialog();
    if (state.dialog.open) return;
    state.hostOpts = opts;
    state.generating = false;
    state.finetuning = false;
    state.finetuneInstruction = "";
    state.finetuneNote = "";
    state.prevFinetuneSnapshot = null;
    state.camMode = "shot";
    refs.body.inert = false;
    refs.body.textContent = "Loading motion guides...";
    refs.tabStudio.disabled = refs.tabLibrary.disabled = true;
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
    state.currentTime = 0;

    updateHostBadge();
    state.dialog.showModal();

    const editMedia = opts.editSlotIndex
      ? opts.existingVideos?.find((item) => item.index === opts.editSlotIndex)
      : null;
    const editMediaRef = editMedia ? (editMedia.path || editMedia.name || "") : "";
    const [cfg, lib, linkRes] = await Promise.allSettled([
      apiJson("/config"),
      apiJson("/scripts"),
      editMediaRef ? apiJson("/links/" + encodeURIComponent(editMediaRef)) : Promise.resolve({ link: null }),
    ]);
    if (state.hostOpts !== opts || !state.dialog.open) return;
    refs.tabStudio.disabled = refs.tabLibrary.disabled = false;
    state.providers = cfg.value?.providers || [{id: "global", label: "Global default"}];
    state.scripts = lib.value?.scripts || [];
    const target = opts.editSlotIndex
      ? state.scripts.find((item) => item.id === opts.scriptId)
      : state.scripts.find((item) => item.builtin);
    let source = target;
    if (opts.editSlotIndex) {
      const serverLink = linkRes.status === "fulfilled" ? linkRes.value?.link : null;
      if (serverLink?.script) {
        source = {
          ...serverLink,
          id: serverLink.script_id || target?.id || null,
          builtin: Boolean(serverLink.builtin && !serverLink.script),
        };
      } else {
        try {
          const snapshot = JSON.parse(sessionStorage.getItem(REGISTRY_KEY + ":" + registry._key(editMedia?.name)));
          if (snapshot?.script) source = {...snapshot, id: target?.id, builtin: false};
        } catch {}
      }
    }
    loadScriptIntoStudio(source || {}, {switchTab: false, seedPrompt: false});
    if (lib.status === "rejected") alert("Unable to load the guide library. " + lib.reason.message);
  };

  window.MotionGuideKit = {
    open,
    close: closeModal,
    registry,
    detectPromptFormat,
    adaptPrompt,
  };
})();
