"use strict";

// Browser-side BaoCut `.bcpuppet` layered virtual host renderer + two-host lifelike behavior engine.
// Supports both offline 30 Hz lip-sync tracks (Step 5 Mix) and clock-aligned 30 Hz live sub-frames (Live Studio).
window.H3PodcastAvatar = (() => {
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smoothstep = (e0, e1, x) => {
    const t = clamp((x - e0) / Math.max(1e-5, e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };

  // Smooth deterministic multi-octave pseudo-noise in [-1, 1]
  function smoothNoise(t, seed) {
    return (
      Math.sin(t * 0.73 + seed * 1.7) * 0.50 +
      Math.sin(t * 1.61 + seed * 3.1 + 1.2) * 0.32 +
      Math.sin(t * 2.93 + seed * 5.3 + 2.7) * 0.18
    );
  }

  function createCatalog(apiBase, onCatalogChange = () => {}) {
    let catalog = [];
    let byId = null;
    let catalogPromise = null;

    function setCatalog(items) {
      if (!Array.isArray(items)) throw new Error("Invalid avatar catalog.");
      const next = new Map(items.map(item => [item.id, item]));
      for (const item of catalog) {
        if (!next.has(item.id)) invalidatePuppet(item.id);
      }
      catalogPromise = null;
      catalog = items;
      byId = next;
      onCatalogChange(catalog);
      return catalog;
    }

    function loadCatalog(force = false) {
      if (catalogPromise) return catalogPromise;
      if (byId && !force) return Promise.resolve(catalog);
      const request = fetch(`${apiBase}/avatars`, { method: "GET", cache: "no-store", signal: window.AbortSignal?.timeout?.(15000) })
        .then(async res => {
          if (!res.ok) throw new Error(`Failed to load avatars (${res.status})`);
          const data = await res.json();
          // A completed upload or build supersedes an older in-flight list.
          return catalogPromise === request ? setCatalog(data.avatars) : catalog;
        }).finally(() => {
          if (catalogPromise === request) catalogPromise = null;
        });
      catalogPromise = request;
      return request;
    }

    function getCatalog() {
      return catalog;
    }

    function findAvatar(id) {
      return byId?.get(id) || null;
    }

    function thumbUrl(id) {
      const rev = findAvatar(id)?.asset_rev;
      const query = rev ? `?v=${encodeURIComponent(rev)}` : "";
      return id ? `${apiBase}/avatars/${encodeURIComponent(id)}/thumb${query}` : "";
    }

    function filterHosts(filter, search) {
      const q = search.trim().toLowerCase();
      return catalog.filter(item => {
        if (filter === "custom" && item.source !== "custom") return false;
        if (filter !== "all" && filter !== "custom" && item.style !== filter) return false;
        return !q || [item.name, item.zh, item.id, item.style, item.look].join(" ").toLowerCase().includes(q);
      });
    }

    return { loadCatalog, setCatalog, getCatalog, findAvatar, thumbUrl, filterHosts };
  }

  // ---- Shared Puppet Asset Cache ----
  const modelCaches = new Map();
  const puppetRevs = new Map(); // Catalog revision or a timestamp for explicit retries.

  function invalidatePuppet(avatarId, revision = "") {
    const id = String(avatarId || "").trim();
    if (!id) return;
    for (const cache of modelCaches.values()) cache.delete(id);
    puppetRevs.set(id, revision || Math.max(Date.now(), (Number(puppetRevs.get(id)) || 0) + 1));
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      const timer = setTimeout(() => {
        reject(new DOMException("Texture request timed out", "TimeoutError"));
        img.src = "";
      }, 15000);
      img.onload = () => { clearTimeout(timer); resolve(img); };
      img.onerror = () => { clearTimeout(timer); reject(new Error("Texture request failed")); };
      img.src = url;
    });
  }

  async function loadImagesLimited(entries, textures, concurrency, required = false) {
    let idx = 0;
    const worker = async () => {
      while (idx < entries.length) {
        const cur = entries[idx++];
        if (!cur || textures.has(cur.rel)) continue;
        try {
          // A failed compact conversion must not take the whole host off stage.
          const img = await loadImage(cur.url).catch(error => {
            if (error.name === "TimeoutError") throw error;
            return loadImage(cur.original + (cur.original.includes("?") ? "&" : "?") + "retry=" + Date.now());
          });
          textures.set(cur.rel, img);
        } catch {
          if (required) throw new Error(`Could not load avatar texture ${cur.rel}.`);
        }
      }
    };
    const count = Math.min(concurrency, entries.length);
    await Promise.all(Array.from({ length: count }, worker));
  }

  async function fetchPreview(url, priority) {
    const response = await fetch(url, { priority, signal: window.AbortSignal?.timeout?.(120000) });
    if (!response.ok) {
      const error = new Error(`Host preview failed (HTTP ${response.status})`);
      error.status = response.status;
      throw error;
    }
    return { parts: await response.formData(), revision: response.headers.get("X-Avatar-Revision") };
  }

  async function decodeCuts(parts, entries, textures) {
    await Promise.all(entries.map(async ({rel}) => {
      const image = parts.get(rel);
      if (!image) throw new Error(`Missing preview texture: ${rel}`);
      if (typeof createImageBitmap === "function") {
        textures.set(rel, await createImageBitmap(image));
      } else {
        const url = URL.createObjectURL(image);
        try { textures.set(rel, await loadImage(url)); }
        finally { URL.revokeObjectURL(url); }
      }
    }));
  }

  async function loadPuppet(avatarId, apiBase = "/podcast/api", small = false, { priority = "high", assetRev = "" } = {}) {
    const scope = `${apiBase}/${small ? "preview" : "full"}`;
    if (!modelCaches.has(scope)) modelCaches.set(scope, new Map());
    const modelCache = modelCaches.get(scope);
    const id = String(avatarId || "").trim();
    if (!id) return null;
    if (assetRev && assetRev !== puppetRevs.get(id)) invalidatePuppet(id, assetRev);
    if (modelCache.has(id)) return modelCache.get(id);

    const promise = (async () => {
      const enc = encodeURIComponent(id);
      const rev = puppetRevs.get(id);
      const qs = rev ? `?v=${encodeURIComponent(rev)}` : "";
      const base = `${apiBase}/avatars/${enc}`;
      let model, parts, revision;
      if (small) {
        const url = `${base}/preview`;
        // A numeric cache buster is not a package revision.
        const versioned = typeof rev === "string" ? url + qs : url;
        const group = await fetchPreview(versioned, priority).catch(error => {
          if (error.status === 409 && versioned !== url) return fetchPreview(url, priority);
          if (error.status === 404 || error.status === 405) return null;
          throw error;
        });
        if (group) {
          parts = group.parts;
          revision = group.revision;
          model = JSON.parse(parts.get("@model"));
        }
      }
      if (!parts) {
        const res = await fetch(`${base}/model.json${qs}`, {
          signal: window.AbortSignal?.timeout?.(75000),
          cache: typeof rev === "string" ? "force-cache" : "default",
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `Could not load avatar ${id} (${res.status})`);
        }
        model = await res.json();
        revision = res.headers?.get("X-Avatar-Revision") || rev;
      }
      const version = revision ? `?v=${encodeURIComponent(revision)}` : "";
      const textureQuery = small ? (version ? version + "&size=small" : "?size=small") : version;
      const corePaths = new Set();
      const exprPaths = new Set();
      const expressionFiles = new Map();
      for (const layer of model.layers || []) {
        if (layer.expression && !expressionFiles.has(layer.expression)) expressionFiles.set(layer.expression, new Set());
        const targetSet = expressionFiles.get(layer.expression) || corePaths;
        for (const k of ["texture", "mask", "talk", "brow_tex"]) {
          if (layer[k]) targetSet.add(layer[k]);
        }
        if (Array.isArray(layer.frames)) {
          for (const f of layer.frames) if (f) targetSet.add(f);
        }
      }
      for (const files of expressionFiles.values()) {
        for (const file of files) exprPaths.add(file);
      }
      const toEntry = (rel) => {
        const path = `${apiBase}/avatars/${enc}/tex/${rel.split("/").map(encodeURIComponent).join("/")}`;
        return { rel, url: path + textureQuery, original: path + version };
      };
      const textures = new Map();
      if (!corePaths.size) throw new Error("Avatar has no base textures.");
      const core = Array.from(corePaths, toEntry);
      const extras = Array.from(exprPaths).filter(p => !corePaths.has(p)).map(toEntry);
      if (parts) await decodeCuts(parts, core, textures);
      else await loadImagesLimited(core, textures, 3, true);

      // Release multipart blobs once the base images have been decoded.
      const bundled = Boolean(parts);
      parts = null;
      let pending;
      async function loadExpressions() {
        if (!extras.length) return;
        if (!bundled) return loadImagesLimited(extras, textures, 2);
        const url = `${base}/preview?expressions=true&v=${encodeURIComponent(revision || "")}`;
        const group = await fetchPreview(url, "low");
        await decodeCuts(group.parts, extras, textures);
      }
      let retryAt = 0;
      const ensureExpressions = () => {
        if (Date.now() < retryAt) return;
        return pending ||= loadExpressions().catch(() => {
          retryAt = Date.now() + 5000;
          pending = null;
        });
      };
      if (!bundled && extras.length) setTimeout(ensureExpressions, 400);
      return { id, model, textures, rev, expressionFiles, ensureExpressions };
    })();

    modelCache.set(id, promise);
    promise.catch(() => {
      if (modelCache.get(id) === promise) modelCache.delete(id);
    });
    return promise;
  }

  // ---- Second-Order Spring (1/120 s fixed step) ----
  function createSpring(initial = 0, stiffness = 95, damping = 13) {
    return { x: initial, v: 0, k: stiffness, d: damping };
  }

  function stepSpring(s, target, dt) {
    const a = (target - s.x) * s.k - s.v * s.d;
    s.v += a * dt;
    s.x += s.v * dt;
    return s.x;
  }

  // ---- Per-Host Autonomous & Dyadic Behavior State ----
  class HostRigState {
    constructor(seat, seed) {
      this.seat = seat; // -1 = left (Host A), +1 = right (Host B)
      this.seed = seed;
      // Current smoothed rig parameters (BaoCut 17-param subset)
      this.params = {
        angleX: 0,
        angleY: 0,
        angleZ: 0,
        eyeLOpen: 1,
        eyeROpen: 1,
        eyeBallX: 0,
        eyeBallY: 0,
        browLY: 0,
        browRY: 0,
        mouthOpen: 0,
        vowel: 0,
        smile: 0,
        bodyX: 0,
        bodyZ: 0,
        breath: 0.5,
        moveX: 0,
        moveY: 0,
      };
      this.expressions = { smile: 0, shy: 0, angry: 0, sad: 0, surprised: 0 };

      // Mouth hysteresis state (per BaoCut puppet-format-spec §3)
      this.mouthViseme = "closed";
      this.mouthDwellSec = 0;

      // Springs for natural motion & hair follow-through
      this.spAngleX = createSpring(0, 58, 12);
      this.spAngleY = createSpring(0, 72, 13);
      this.spAngleZ = createSpring(0, 46, 11);
      this.spEyeX = createSpring(0, 175, 22); // eyes lead head!
      this.spEyeY = createSpring(0, 175, 22);
      this.spBodyX = createSpring(0, 28, 9);  // body trails head!
      this.spBodyZ = createSpring(0, 26, 9);
      this.spHairX = createSpring(0, 38, 6.5); // bouncy secondary hair sway
      this.spHairY = createSpring(0, 44, 7.2);
      this.spMoveY = createSpring(0, 68, 13);

      // Blink state machine
      this.blinkTimer = 1.4 + (seed % 2.1);
      this.blinkPhase = -1; // < 0 means open
      this.doubleBlinkQueued = false;

      // Gaze target state
      this.gazeHoldTimer = 0.8 + (seed % 1.3);
      this.gazeMode = "camera"; // "camera" | "partner" | "glance"
      this.gazeOffsetX = 0;
      this.gazeOffsetY = 0;
      this.fixationTimer = 0.4 + seed % 0.45;
      this.fixationX = 0;
      this.fixationY = 0;
      this.questionLift = 0;

      // Speech & listening prosody tracking
      this.prevMouth = 0;
      this.speechEnergy = 0;
      this.lastText = "";
      this.silenceDur = 2.0;
      this.nodImpulse = 0;
      this.tiltImpulse = 0;
      this.exprTarget = "";
      this.exprTimer = 0;
      this.partnerQuiet = 2;
      this.partnerTurn = 0;
      this.beatCooldown = 0;
      this.listenCooldown = 0;
      this.lean = 0;
      this.laughTime = 0;
      this.mirrored = false;
      this.motion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ? 0.15 : 1;
    }

    _nextBlinkInterval(seedVal) {
      // Pseudo-random log-normal-ish interval in [1.8, 5.8] s
      const u = Math.abs(Math.sin(seedVal * 12.9898 + this.seed * 78.233)) % 1;
      const v = Math.abs(Math.sin(seedVal * 37.719 + this.seed * 19.13)) % 1;
      return clamp(2.1 + (u + v) * 1.75, 1.8, 5.8);
    }

    triggerReaction(expr, duration = 1.6, nod = 0) {
      if (expr) {
        this.exprTarget = expr;
        this.exprTimer = Math.max(this.exprTimer, duration);
      }
      if (nod) this.nodImpulse = clamp(this.nodImpulse + nod, -12, 12);
    }

    step(dt, clockSec, selfInput, partnerInput) {
      const mRaw = clamp(Number(selfInput.mouthOpen || 0), 0, 1);
      const vRaw = clamp(Number(selfInput.vowel || 0), -1, 1);
      const partnerOpen = clamp(Number(partnerInput.mouthOpen || 0), 0, 1);

      // Smooth mouthOpen slightly for visual squash-and-stretch while preserving crispness
      const mAlpha = mRaw > this.params.mouthOpen ? 0.55 : 0.30;
      this.params.mouthOpen = lerp(this.params.mouthOpen, mRaw, 1 - Math.pow(1 - mAlpha, dt * 60));
      this.params.vowel = lerp(this.params.vowel, vRaw, 1 - Math.pow(1 - 0.35, dt * 60));

      // BaoCut §3 mouth viseme hysteresis (0.12 / 0.50, ±0.04 hysteresis, >= 55 ms dwell)
      this.mouthDwellSec += dt;
      if (this.mouthDwellSec >= 0.055) {
        const m = this.params.mouthOpen;
        const vw = this.params.vowel;
        let nextVis = this.mouthViseme;
        // Loudness tier with ±0.04 hysteresis
        const isClosed = this.mouthViseme === "closed";
        const isOpen = this.mouthViseme === "open" || this.mouthViseme === "round" || this.mouthViseme === "wide";
        let baseTier = "half";
        if (isClosed) {
          baseTier = m > 0.16 ? (m > 0.54 ? "open" : "half") : "closed";
        } else if (isOpen) {
          baseTier = m < 0.08 ? "closed" : (m < 0.46 ? "half" : "open");
        } else {
          baseTier = m < 0.08 ? "closed" : (m > 0.54 ? "open" : "half");
        }
        // Vowel override when mouth is open enough
        if (baseTier !== "closed") {
          if (vw < -0.65) {
            nextVis = "round";
          } else if (vw > 0.65) {
            nextVis = "wide";
          } else if ((this.mouthViseme === "round" || this.mouthViseme === "wide") && Math.abs(vw) > 0.35) {
            nextVis = this.mouthViseme;
          } else {
            nextVis = baseTier;
          }
        } else {
          nextVis = "closed";
        }
        if (nextVis !== this.mouthViseme) {
          this.mouthViseme = nextVis;
          this.mouthDwellSec = 0;
        }
      }

      // Speech & listening state
      const speaking = mRaw > 0.11;
      const partnerSpeaking = partnerOpen > 0.11;
      const wasQuiet = this.silenceDur > 0.32;
      const partnerStarted = partnerSpeaking && this.partnerQuiet > 0.32;
      this.partnerQuiet = partnerSpeaking ? 0 : this.partnerQuiet + dt;
      if (partnerSpeaking) this.partnerTurn += dt;
      this.beatCooldown = Math.max(0, this.beatCooldown - dt);
      this.listenCooldown = Math.max(0, this.listenCooldown - dt);
      this.speechEnergy = lerp(this.speechEnergy, mRaw, 1 - Math.exp(-dt * 6));
      this.silenceDur = speaking ? 0 : this.silenceDur + dt;

      // Keep a pose through consonants. Only accent a fresh phrase or a strong beat.
      const talking = this.silenceDur < 0.24;
      const listening = !talking && this.partnerQuiet < 0.48;
      const onset = mRaw - this.prevMouth;
      this.prevMouth = lerp(this.prevMouth, mRaw, 1 - Math.exp(-dt * 12));
      const inward = this.mirrored ? this.seat : -this.seat;
      if (speaking && this.beatCooldown === 0 && (wasQuiet || onset > 0.32)) {
        this.nodImpulse = wasQuiet ? -9 : -6;
        this.tiltImpulse = Math.sin(clockSec * 2.4 + this.seed) * 6;
        this.beatCooldown = 0.75 + 0.5 * Math.abs(Math.sin(clockSec + this.seed));
        if (wasQuiet && partnerSpeaking) this.triggerReaction("smile", 0.95);
      }
      if (partnerStarted && !talking) {
        this.gazeMode = "partner";
        this.gazeHoldTimer = 1.5;
      }
      // Acknowledge a completed phrase or a long uninterrupted turn, never each syllable.
      if (this.partnerQuiet >= 0.22 || this.partnerTurn >= 3.5 + this.seed * 0.25) {
        if (!talking && this.partnerTurn >= 0.45 && this.listenCooldown === 0) {
          this.nodImpulse = -10;
          this.tiltImpulse = inward * 4;
          this.listenCooldown = 2.1;
          if (this.blinkPhase < 0 && this.blinkTimer < 2.2) this.blinkTimer = 0.05;
        }
        this.partnerTurn = 0;
      }

      const text = selfInput.textDelta || "";
      if (/[?？]/.test(text)) {
        this.tiltImpulse = inward * 10;
        this.questionLift = 1;
      }
      const laugh = text && (/\b(?:haha|hehe|lol)\b|\[laughs?\]/i.test(text) || /哈哈|あは|ふふ/.test(this.lastText + text));
      if (text) this.lastText = text.slice(-1);
      if (this.silenceDur > 0.6) this.lastText = "";
      if (laugh && !this.laughTime) {
        this.triggerReaction("smile", 1.6, -4);
        this.laughTime = 0.85;
      } else if (/[!！]/.test(text) && talking) {
        this.triggerReaction("surprised", 0.85, 7);
      }
      this.laughTime = Math.max(0, this.laughTime - dt);
      const chuckle = Math.sin(this.laughTime * 21) * Math.sin(Math.PI * this.laughTime / 0.85);
      const posture = this.exprTarget === "surprised" ? -1 : talking ? 1 : listening ? 0.55 : 0;
      this.lean = lerp(this.lean, posture, 1 - Math.exp(-dt * 3.5));

      // Decay impulses
      this.nodImpulse *= Math.exp(-dt * 3.6);
      this.tiltImpulse *= Math.exp(-dt * 1.55);

      // 1. Autonomic Breathing (out of phase per host)
      const breathFreq = this.seat < 0 ? 0.23 : 0.27;
      const breathPhase = (clockSec * breathFreq + this.seed / (2 * Math.PI)) % 1;
      // Quick inhale, brief hold, longer release and a quiet pause.
      const breathBase = smoothstep(0, 0.32, breathPhase) - smoothstep(0.4, 0.9, breathPhase);
      this.params.breath = clamp(breathBase + (speaking ? 0.12 : 0), 0, 1);

      // 2. Natural Blinking (asymmetric close 65ms, hold 30ms, open 120ms)
      let eyeOpen = 1.0;
      if (this.blinkPhase >= 0) {
        this.blinkPhase += dt;
        if (this.blinkPhase < 0.065) {
          eyeOpen = 1 - smoothstep(0, 0.065, this.blinkPhase);
        } else if (this.blinkPhase < 0.095) {
          eyeOpen = 0.0;
        } else if (this.blinkPhase < 0.215) {
          eyeOpen = smoothstep(0.095, 0.215, this.blinkPhase);
        } else {
          this.blinkPhase = -1;
          eyeOpen = 1.0;
          if (this.doubleBlinkQueued) {
            this.doubleBlinkQueued = false;
            this.blinkTimer = 0.16;
          } else {
            this.blinkTimer = this._nextBlinkInterval(clockSec);
            this.doubleBlinkQueued = (Math.abs(Math.sin(clockSec * 7.13 + this.seed)) % 1) < 0.12;
          }
        }
      } else {
        this.blinkTimer -= dt;
        // Suppress blink right during peak vocal emphasis
        if (this.blinkTimer <= 0 && !(speaking && mRaw > 0.58)) {
          this.blinkPhase = 0;
        }
      }
      this.params.eyeLOpen = eyeOpen;
      this.params.eyeROpen = eyeOpen;

      // 3. Dyadic Gaze & Head Orientation
      // Partner direction: Host A (seat=-1, left) looks right (+1) toward Host B; Host B (seat=+1) looks left (-1).
      const partnerDir = inward;
      this.gazeHoldTimer -= dt;
      if (this.gazeHoldTimer <= 0) {
        const r = Math.abs(Math.sin(clockSec * 4.37 + this.seed * 2.9)) % 1;
        if (speaking) {
          // Speaker alternates ~60% camera, ~40% partner
          this.gazeMode = r < 0.58 ? "camera" : "partner";
          this.gazeHoldTimer = 1.4 + r * 2.1;
        } else if (partnerSpeaking) {
          // Listener focuses ~78% on speaker, ~22% brief camera/notes glance
          this.gazeMode = r < 0.78 ? "partner" : "camera";
          this.gazeHoldTimer = 1.6 + r * 2.4;
        } else {
          // Idle standby: gentle camera/glance mix
          this.gazeMode = r < 0.65 ? "camera" : (r < 0.88 ? "partner" : "glance");
          this.gazeHoldTimer = 2.0 + r * 2.5;
        }
        this.gazeOffsetX = (Math.sin(clockSec * 9.1 + this.seed) * 0.16);
        this.gazeOffsetY = (Math.cos(clockSec * 6.7 + this.seed) * 0.12);
      }

      // Small refixations within the current gaze target, independent of head turns.
      this.fixationTimer -= dt;
      if (this.fixationTimer <= 0 && eyeOpen > 0.9) {
        const phase = clockSec * 9.7 + this.seed;
        this.fixationX = Math.sin(phase) * 0.105;
        this.fixationY = Math.cos(phase * 1.7) * 0.075;
        this.fixationTimer = 0.42 + 0.86 * Math.abs(Math.sin(phase * 0.61));
      }
      let targetEyeX = this.gazeOffsetX;
      let targetEyeY = this.gazeOffsetY;
      let targetAngleX = smoothNoise(clockSec * 0.55, this.seed) * 2.6;
      let targetAngleY = smoothNoise(clockSec * 0.45, this.seed + 4.1) * 1.8;
      let targetAngleZ = smoothNoise(clockSec * 0.38, this.seed + 8.3) * 1.9;

      if (this.gazeMode === "partner") {
        targetEyeX = partnerDir * 0.58 + this.gazeOffsetX * 0.4;
        targetEyeY = 0.04 + this.gazeOffsetY * 0.4;
        targetAngleX += partnerDir * (partnerSpeaking && !speaking ? 9.5 : 6.2);
      } else if (this.gazeMode === "glance") {
        targetEyeX = -partnerDir * 0.35;
        targetEyeY = -0.18;
        targetAngleX += -partnerDir * 3.5;
        targetAngleY -= 2.0;
      } else {
        // Camera gaze: slight natural orientation toward center
        targetAngleX += partnerDir * 1.8;
      }

      targetEyeX += this.motion * this.fixationX;
      targetEyeY += this.motion * this.fixationY;
      // Slow weight shifts are independent of the lip track and out of phase across hosts.
      const shift = smoothNoise(clockSec * 0.91, this.seed + 2.6);
      targetAngleX += shift * 4 + Math.sin(clockSec * 1.35 + this.seed) * 6 * this.speechEnergy;
      targetAngleZ += this.tiltImpulse + shift * 3.4 + (listening ? inward * 3 : 0);
      targetAngleY += this.nodImpulse + this.speechEnergy * 2.2 + chuckle * 6;
      const targetMoveY = (this.params.breath - 0.5) * 0.018 + this.nodImpulse * 0.0016 + chuckle * 0.018;
      const targetBodyX = shift * 4 + (listening ? inward * 3 : 0);

      // Fixed 1/120 s spring integration (clamped substeps for tab-background safety)
      const clampedDt = Math.min(dt, 0.06);
      const stepSize = 1 / 120;
      const steps = Math.max(1, Math.round(clampedDt / stepSize));
      const h = clampedDt / steps;
      for (let i = 0; i < steps; i++) {
        stepSpring(this.spEyeX, clamp(targetEyeX, -1, 1), h);
        stepSpring(this.spEyeY, clamp(targetEyeY, -1, 1), h);
        stepSpring(this.spAngleX, clamp(targetAngleX, -24, 24), h);
        stepSpring(this.spAngleY, clamp(targetAngleY, -20, 20), h);
        stepSpring(this.spAngleZ, clamp(targetAngleZ, -18, 18), h);
        // The shoulders follow the head with a slower spring.
        stepSpring(this.spBodyX, clamp(targetBodyX + this.spAngleX.x * 0.22, -10, 10), h);
        stepSpring(this.spBodyZ, clamp(this.spAngleZ.x * 0.4 + shift * 1.6, -10, 10), h);
        // Secondary hair sway driven by head velocity/position
        stepSpring(this.spHairX, this.spAngleX.x + this.spAngleZ.x * 0.5, h);
        stepSpring(this.spHairY, this.spAngleY.x, h);
        stepSpring(this.spMoveY, targetMoveY, h);
      }

      this.params.eyeBallX = clamp(this.spEyeX.x, -1, 1);
      this.params.eyeBallY = clamp(this.spEyeY.x, -1, 1);
      this.params.angleX = this.motion * clamp(this.spAngleX.x, -30, 30);
      this.params.angleY = this.motion * clamp(this.spAngleY.x, -30, 30);
      this.params.angleZ = this.motion * clamp(this.spAngleZ.x, -30, 30);
      this.params.bodyX = this.motion * clamp(this.spBodyX.x, -10, 10);
      this.params.bodyZ = this.motion * clamp(this.spBodyZ.x, -10, 10);
      this.params.moveY = this.motion * clamp(this.spMoveY.x, -0.05, 0.05);

      // Expression blending
      if (this.exprTimer > 0) {
        this.exprTimer -= dt;
        if (this.exprTimer <= 0) this.exprTarget = "";
      }
      for (const k of Object.keys(this.expressions)) {
        const tgt = this.exprTarget === k ? 1.0 : 0.0;
        this.expressions[k] = lerp(this.expressions[k], tgt, 1 - Math.exp(-dt * 8));
      }
      this.params.smile = this.expressions.smile;
      // A questioning brow leads on the partner side. Ease through syllable gaps.
      const { surprised, smile, angry, sad, shy } = this.expressions;
      const lift = this.spAngleY.x * 0.025 + this.speechEnergy * 0.32
        + surprised * 0.85 + smile * 0.22 - angry * 0.65 + sad * 0.3 - shy * 0.18;
      const ease = 1 - Math.exp(-dt * 14);
      for (const side of [-1, 1]) {
        const key = side < 0 ? "browLY" : "browRY";
        const target = lift + this.questionLift * (side === inward ? 0.95 : 0.18);
        this.params[key] = lerp(this.params[key], this.motion * clamp(target, -1, 1), ease);
      }
      this.questionLift *= Math.exp(-dt * 2.4);
      this.params.irisScale = 1 + this.motion * (0.035 * smile - 0.09 * surprised
        - 0.04 * angry + 0.018 * this.questionLift);
    }
  }

  // ---- Layered `.bcpuppet` Canvas2D Renderer ----
  class PuppetCanvasRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.eyeScratch = document.createElement("canvas");
      this.eyeScratchCtx = this.eyeScratch.getContext("2d");
      this.irisScratch = document.createElement("canvas");
      this.irisScratchCtx = this.irisScratch.getContext("2d");
      this.puppet = null;
      this.flipX = false;
      this.scale = 1.0;
      this._cssW = 0;
      this._cssH = 0;
      if (typeof ResizeObserver !== "undefined") {
        this._ro = new ResizeObserver((entries) => {
          for (const e of entries) {
            if (e.contentRect.width > 0 && e.contentRect.height > 0) {
              this._cssW = e.contentRect.width;
              this._cssH = e.contentRect.height;
            }
          }
        });
        this._ro.observe(canvas);
      }
    }

    setPuppet(puppet, { flipX = false, scale = 1.0 } = {}) {
      if (puppet && puppet !== this.puppet) {
        this.byRole = new Map();
        this.exprEyes = new Map();
        this.expressionOrders = new Map();
        for (const layer of puppet.model.layers || []) {
          if (layer.role && !layer.expression) this.byRole.set(layer.role, layer);
          if (layer.expression && /^expr_eye_[LR]$/.test(layer.role)) {
            this.exprEyes.set(`${layer.expression}:${layer.role}`, layer);
          }
        }
      }
      this.puppet = puppet;
      this.flipX = Boolean(flipX);
      this.scale = clamp(Number(scale || 1.0), 0.5, 1.8);
    }

    _syncSize() {
      if (!this.canvas.isConnected && this.canvas.width > 0 && this.canvas.height > 0) {
        return { w: this.canvas.width, h: this.canvas.height };
      }
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const cw = this._cssW || this.canvas.clientWidth || 240;
      const ch = this._cssH || this.canvas.clientHeight || 240;
      const w = Math.max(120, Math.round(cw * dpr));
      const h = Math.max(120, Math.round(ch * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      return { w, h };
    }

    _drawMaskedEye(ctx, eyeLayer, maskImg, irisLayer, shineLayer, textures, eyeBallX, eyeBallY, eyeOpen, irisScale = 1) {
      const eyeImg = textures.get(eyeLayer.texture);
      if (!eyeImg) return;
      const bw = Math.max(1, Math.ceil(eyeLayer.w));
      const bh = Math.max(1, Math.ceil(eyeLayer.h));
      if (this.eyeScratch.width !== bw || this.eyeScratch.height !== bh) {
        this.eyeScratch.width = bw;
        this.eyeScratch.height = bh;
      }
      const sctx = this.eyeScratchCtx;
      sctx.clearRect(0, 0, bw, bh);

      // Draw sclera/eye frame first
      sctx.globalCompositeOperation = "source-over";
      sctx.drawImage(eyeImg, 0, 0, bw, bh);

      // Clip iris + shine strictly inside `eye_*_mask.png` (sclera opening) when present, else eye alpha
      if (irisLayer || shineLayer) {
        const drawPupilPart = (targetCtx, part, scaleRange = 1.0) => {
          if (!part) return;
          const img = textures.get(part.texture);
          if (!img) return;
          const rx = Array.isArray(part.range) ? Number(part.range[0] || 18) : 18;
          const ry = Array.isArray(part.range) ? Number(part.range[1] || 9) : 9;
          const dx = eyeBallX * rx * scaleRange;
          const dy = -eyeBallY * ry * scaleRange;
          const scale = part === irisLayer ? irisScale : 1;
          targetCtx.drawImage(img, part.x - eyeLayer.x + dx + part.w * (1 - scale) / 2,
            part.y - eyeLayer.y + dy + part.h * (1 - scale) / 2, part.w * scale, part.h * scale);
        };
        if (maskImg) {
          if (this.irisScratch.width !== bw || this.irisScratch.height !== bh) {
            this.irisScratch.width = bw;
            this.irisScratch.height = bh;
          }
          const ictx = this.irisScratchCtx;
          ictx.clearRect(0, 0, bw, bh);
          ictx.globalCompositeOperation = "source-over";
          drawPupilPart(ictx, irisLayer, 1.0);
          drawPupilPart(ictx, shineLayer, 1.12);
          ictx.globalCompositeOperation = "destination-in";
          ictx.drawImage(maskImg, 0, 0, bw, bh);
          ictx.globalCompositeOperation = "source-over";
          sctx.drawImage(this.irisScratch, 0, 0, bw, bh);
        } else {
          sctx.save();
          sctx.globalCompositeOperation = "source-atop";
          drawPupilPart(sctx, irisLayer, 1.0);
          drawPupilPart(sctx, shineLayer, 1.12);
          sctx.restore();
        }
      }

      const pivX = Array.isArray(eyeLayer.pivot) ? eyeLayer.pivot[0] : (eyeLayer.x + eyeLayer.w * 0.5);
      const pivY = Array.isArray(eyeLayer.pivot) ? eyeLayer.pivot[1] : (eyeLayer.y + eyeLayer.h * 0.5);
      const squashY = lerp(0.14, 1.0, clamp(eyeOpen, 0, 1));
      ctx.save();
      ctx.translate(pivX, pivY);
      ctx.scale(1, squashY);
      ctx.drawImage(this.eyeScratch, eyeLayer.x - pivX, eyeLayer.y - pivY, bw, bh);
      ctx.restore();
    }

    render(rigState, { speakingGlow = 0 } = {}) {
      const { w, h } = this._syncSize();
      const ctx = this.ctx;
      ctx.clearRect(0, 0, w, h);

      if (!this.puppet) return;
      const { model, textures, expressionFiles } = this.puppet;
      const [cw, ch] = model.canvas || [1024, 1536];
      const anchors = model.anchors || {};
      const head = anchors.head || { cx: cw * 0.5, cy: ch * 0.28, rx: cw * 0.18, ry: ch * 0.16 };
      const neckY = Number(anchors.neck_y || head.cy + head.ry * 0.95);
      const chest = anchors.chest || { cx: cw * 0.5, cy: ch * 0.72, rx: cw * 0.25, ry: ch * 0.14 };
      const isChibi = (model.profile?.id || "").includes("chibi");

      // Portrait bust framing: fit [topY..cropBottom] cleanly inside any aspect-ratio slot with zero cropping.
      const topY = Math.max(0, Number(anchors.top_y || 0));
      const bottomY = Math.min(ch, Math.max(topY + 1, Number(anchors.bottom_y || ch)));
      const cropBottom = isChibi
        ? bottomY
        : Math.min(bottomY, Math.max(neckY + head.ry * 1.95, ch * 0.72));
      const viewH = Math.max(1, cropBottom - topY);
      const baseScale = Math.min((w * 0.94) / cw, (h * 0.94) / viewH) * this.scale;
      const drawW = cw * baseScale;
      const topPad = isChibi
        ? (h - viewH * baseScale) * 0.5 - topY * baseScale
        : (h - cropBottom * baseScale);

      const p = rigState.params;
      const radX = (p.angleX * Math.PI) / 180;
      const radY = (p.angleY * Math.PI) / 180;
      const radZ = (p.angleZ * Math.PI) / 180;
      const bodyRadZ = (p.bodyZ * Math.PI) / 180;
      const hairLagX = (rigState.spHairX.x * rigState.motion - p.angleX) * 0.9;
      const hairLagY = (rigState.spHairY.x * rigState.motion - p.angleY) * 0.7;

      // Subtle speaking aura behind character
      if (speakingGlow > 0.04) {
        const grad = ctx.createRadialGradient(w * 0.5, h * 0.42, w * 0.06, w * 0.5, h * 0.48, w * 0.55);
        grad.addColorStop(0, `rgba(99, 179, 237, ${(speakingGlow * 0.22).toFixed(3)})`);
        grad.addColorStop(1, "rgba(99, 179, 237, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, w, h);
      }

      // Keep neutral eyes and brows until the entire lazy-loaded expression is usable.
      const layers = model.layers || [];
      let activeExpr = "";
      let activeExprAlpha = 0;
      for (const [eid, wt] of Object.entries(rigState.expressions)) {
        if (wt > 0 && expressionFiles.has(eid)) this.puppet.ensureExpressions?.();
        const a = smoothstep(0.3, 0.7, wt);
        if (a <= activeExprAlpha) continue;
        const files = expressionFiles.get(eid);
        if (!files?.size || !Array.from(files).every(file => textures.has(file))) continue;
        activeExprAlpha = a;
        activeExpr = eid;
      }

      const { byRole, exprEyes } = this;

      ctx.save();
      // Mirror horizontally if requested
      if (this.flipX) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.translate((w - drawW) * 0.5, topPad - p.moveY * ch * baseScale);
      ctx.scale(baseScale, baseScale);

      // Apply subtle body sway around bottom-center
      const bodyPivotX = cw * 0.5;
      const bodyPivotY = ch * 0.98;
      // Lean toward the microphone around the chest, preserving all layer proportions.
      const leanScale = 1 + rigState.lean * rigState.motion * (isChibi ? 0.022 : 0.038);
      ctx.translate(chest.cx, chest.cy);
      ctx.scale(leanScale, leanScale);
      ctx.translate(-chest.cx, -chest.cy);
      ctx.translate(bodyPivotX + p.bodyX * cw * 0.0035, bodyPivotY);
      ctx.rotate(bodyRadZ * 0.72);
      ctx.translate(-bodyPivotX, -bodyPivotY);

      const drawHeadTransformed = (depth, fn) => {
        ctx.save();
        // Pivot cleanly around neck_y without stretching/foreshortening the face
        ctx.translate(head.cx, neckY);
        ctx.rotate(radZ * 0.82);
        // Subtle 2.5D parallax shift by layer depth
        const parallaxX = Math.sin(radX) * head.rx * (0.19 + depth * 0.28);
        const parallaxY = -Math.sin(radY) * head.ry * (0.32 + depth * 0.22);
        ctx.translate(parallaxX, parallaxY);
        ctx.translate(-head.cx, -neckY);
        fn();
        ctx.restore();
      };

      const exprEyeL = activeExpr && activeExprAlpha > 0.5 ? exprEyes.get(`${activeExpr}:expr_eye_L`) : null;
      const exprEyeR = activeExpr && activeExprAlpha > 0.5 ? exprEyes.get(`${activeExpr}:expr_eye_R`) : null;
      const deferMouthAfterExpr = Boolean(activeExpr && activeExprAlpha > 0.02 && p.mouthOpen > 0.12);
      let deferredMouthLayer = null;

      const drawMouthLayer = (layer) => {
        const visemes = Array.isArray(layer.visemes) ? layer.visemes : ["closed", "half", "open", "round", "wide"];
        const frames = Array.isArray(layer.frames) && layer.frames.length ? layer.frames : [layer.texture];
        let idx = visemes.indexOf(rigState.mouthViseme);
        if (idx < 0 || idx >= frames.length) {
          // A quality-filtered rig may have only a round or wide speech pose.
          if (rigState.mouthViseme !== "closed") {
            for (const candidate of ["open", "half", "round", "wide"]) {
              idx = visemes.indexOf(candidate);
              if (idx >= 0 && idx < frames.length) break;
            }
          }
          if (idx < 0 || idx >= frames.length) idx = 0;
        }
        const img = textures.get(frames[idx]) || textures.get(layer.texture);
        if (!img) return;
        const depth = Number(layer.depth || 0);
        // Clean discrete viseme swap at 1:1 scale (no vertical face/mouth stretching)
        drawHeadTransformed(depth + 0.02, () => {
          ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
        });
      };

      // Opaque patches can paint over blinks. Move lids above the patch, and
      // only move an open eye when the preset provides a replacement for it.
      let drawLayers = layers;
      if (activeExpr) {
        const key = `${activeExpr}:${activeExprAlpha > 0.5}`;
        if (!this.expressionOrders.has(key)) {
          const above = l => l.role === "lid_L" || l.role === "lid_R" ||
            (exprEyeL && l.role === "eye_L") || (exprEyeR && l.role === "eye_R");
          const ordered = layers.filter(l => !above(l));
          const patch = ordered.findIndex(l => l.role === "expr" && l.expression === activeExpr);
          if (patch >= 0) ordered.splice(patch + 1, 0, ...layers.filter(above));
          this.expressionOrders.set(key, patch >= 0 ? ordered : layers);
        }
        drawLayers = this.expressionOrders.get(key);
      }
      for (const layer of drawLayers) {
        const role = layer.role || "";
        const group = layer.group || "";
        const depth = Number(layer.depth || 0);

        // Skip layers rendered as sub-parts of eyes or handled via active expression
        if (role === "iris_L" || role === "shine_L" || role === "iris_R" || role === "shine_R") continue;
        if (role === "expr_eye_L" || role === "expr_eye_R") continue;

        if (group === "body") {
          const img = textures.get(layer.texture);
          if (!img) continue;
          // Subtle breathing lift without stretching the torso
          const breathLiftY = (p.breath - 0.5) * -3.5;
          ctx.drawImage(img, layer.x, layer.y + breathLiftY, layer.w, layer.h);
          continue;
        }

        if (group === "hair_back" || group === "hair_side" || group === "hair_front") {
          const img = textures.get(layer.texture);
          if (!img) continue;
          // Keep front_hair locked cleanly to the skull/hairline so it never detaches and exposes scalp;
          // only hanging back/side hair locks sway gently.
          const effDepth = group === "hair_front" ? Math.min(depth, 0.03) : depth;
          drawHeadTransformed(effDepth, () => {
            if (group !== "hair_front" && layer.h > 0) {
              // Shear about the top edge. Displacement grows with lock length.
              const sway = group === "hair_back" ? 0.0045 : 0.002;
              ctx.translate(0, layer.y);
              ctx.transform(1, 0, clamp(-hairLagX * sway, -0.065, 0.065),
                1 + clamp(hairLagY * sway * 0.35, -0.02, 0.02), 0, 0);
              ctx.translate(0, -layer.y);
            }
            ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
          });
          continue;
        }

        if (role === "lid_L" || role === "lid_R") {
          const openVal = role === "lid_L" ? p.eyeLOpen : p.eyeROpen;
          if (openVal > 0.38) continue;
          const img = textures.get(layer.texture);
          if (!img) continue;
          const lidAlpha = 1 - smoothstep(0.08, 0.38, openVal);
          drawHeadTransformed(depth + 0.02, () => {
            ctx.save();
            ctx.globalAlpha = lidAlpha;
            ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
            ctx.restore();
          });
          continue;
        }

        if (role === "eye_L" || role === "eye_R") {
          const isL = role === "eye_L";
          const openVal = isL ? p.eyeLOpen : p.eyeROpen;
          if (openVal <= 0.12) continue;
          const activeEye = (isL ? exprEyeL : exprEyeR) || layer;
          const maskImg = activeEye.mask ? textures.get(activeEye.mask) : null;
          const iris = byRole.get(isL ? "iris_L" : "iris_R");
          const shine = byRole.get(isL ? "shine_L" : "shine_R");
          drawHeadTransformed(depth + 0.02, () => {
            ctx.save();
            ctx.globalAlpha = smoothstep(0.12, 0.34, openVal);
            this._drawMaskedEye(ctx, activeEye, maskImg, iris, shine, textures, p.eyeBallX, p.eyeBallY, openVal, p.irisScale);
            ctx.restore();
          });
          continue;
        }

        if (role === "mouth") {
          if (deferMouthAfterExpr) {
            deferredMouthLayer = layer;
          } else {
            drawMouthLayer(layer);
          }
          continue;
        }

        if (role === "expr") {
          if (!activeExpr || layer.expression !== activeExpr || activeExprAlpha <= 0.02) continue;
          const useTalk = p.mouthOpen > 0.12 && layer.talk && textures.has(layer.talk);
          const img = textures.get(useTalk ? layer.talk : layer.texture);
          if (!img) continue;
          drawHeadTransformed(depth + 0.02, () => {
            ctx.save();
            ctx.globalAlpha = activeExprAlpha;
            ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
            if (layer.brow_tex && textures.has(layer.brow_tex)) {
              const browImg = textures.get(layer.brow_tex);
              ctx.drawImage(browImg, layer.x, layer.y - p.browLY * 5, layer.w, layer.h);
            }
            ctx.restore();
          });
          if (deferredMouthLayer) {
            drawMouthLayer(deferredMouthLayer);
            deferredMouthLayer = null;
          }
          continue;
        }

        // Standard head layers (`face`, `brows`, etc.)
        if (layer.id === "brows" && Number.isFinite(layer.split_x)) {
          const img = textures.get(layer.texture);
          if (!img) continue;
          const split = clamp(layer.split_x, layer.x, layer.x + layer.w);
          const travel = head.ry * 0.055 * (1 - activeExprAlpha);
          const drawBrow = (x, width, lift) => {
            if (width <= 0) return;
            drawHeadTransformed(depth, () => {
              ctx.translate(0, -lift * travel);
              ctx.beginPath();
              ctx.rect(x, layer.y, width, layer.h);
              ctx.clip();
              ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
            });
          };
          drawBrow(layer.x, split - layer.x, p.browLY);
          drawBrow(split, layer.x + layer.w - split, p.browRY);
          continue;
        }
        if (layer.id === "brows" && activeExpr && activeExprAlpha > 0.55) {
          // Expression patch already redraws brows
          continue;
        }
        const img = textures.get(layer.texture);
        if (!img) continue;
        drawHeadTransformed(depth, () => {
          const browShiftY = layer.id === "brows" ? -p.browLY * 6.0 : 0;
          ctx.drawImage(img, layer.x, layer.y + browShiftY, layer.w, layer.h);
        });
      }
      if (deferredMouthLayer) {
        drawMouthLayer(deferredMouthLayer);
        deferredMouthLayer = null;
      }

      ctx.restore();
    }
  }

  // ---- Dual-Host Stage Controller (shared by Step 5 Mix & Live Studio) ----
  // Each canvas owns its selection, even when two canvases share a pending download.
  function createHostSelection(renderer, apiBase, small, update) {
    let sequence = 0;
    return async (cfg) => {
      const request = ++sequence;
      const id = String(cfg?.avatar_id || "").trim();
      const options = { flipX: cfg?.flip_x, scale: cfg?.scale };
      if (cfg?.forceReload || (cfg?.asset_rev && cfg.asset_rev !== puppetRevs.get(id))) {
        invalidatePuppet(id, cfg.asset_rev);
      }
      if (id && renderer.puppet?.id === id && renderer.puppet.rev === puppetRevs.get(id)) {
        renderer.setPuppet(renderer.puppet, options);
        update(id, false, null);
        return;
      }
      renderer.setPuppet(null);
      update(id, Boolean(id), null);
      if (!id) return;
      // Rejoin the shared cache after a failed load, even if the user stays on Mix.
      const delays = small ? [0, 1000, 4000] : [0];
      for (const [attempt, delay] of delays.entries()) {
        if (delay) await new Promise(resolve => setTimeout(resolve, delay));
        if (request !== sequence) return;
        let puppet;
        try {
          puppet = await loadPuppet(id, apiBase, small);
        } catch (error) {
          if (request !== sequence) return;
          if (attempt + 1 < delays.length) continue;
          update(id, false, error);
          return;
        }
        if (request !== sequence) return;
        renderer.setPuppet(puppet, options);
        update(id, false, null);
        return;
      }
    };
  }

  function createDualHostStage({ canvasA, canvasB, small = true, apiBase = "/podcast/api", onLoadState = () => {} }) {
    const rendererA = new PuppetCanvasRenderer(canvasA);
    const rendererB = new PuppetCanvasRenderer(canvasB);
    const rigA = new HostRigState(-1, 1.17);
    const rigB = new HostRigState(+1, 4.63);

    const stage = {
      enabledA: true,
      enabledB: true,
      avatarIdA: "",
      avatarIdB: "",
      loadingA: false,
      loadingB: false,
      offlineTrack: null, // { fps, duration_s, host_a: { mouth, vowel }, host_b: { mouth, vowel } }
      liveBuffer: [], // [{ t, ma, mb, va, vb, ta, tb }]
      liveClockOffset: null,
      _raf: 0,
      _lastPerf: 0,
      _idleClock: 0,
      _lastProvider: null,
    };

    const selectA = createHostSelection(rendererA, apiBase, small, (id, loading, error) => {
      stage.avatarIdA = id;
      stage.loadingA = loading;
      stage.errorA = error;
      onLoadState(canvasA, id, loading, error);
    });
    const selectB = createHostSelection(rendererB, apiBase, small, (id, loading, error) => {
      stage.avatarIdB = id;
      stage.loadingB = loading;
      stage.errorB = error;
      onLoadState(canvasB, id, loading, error);
    });

    async function setHosts(a, b) {
      stage.enabledA = a?.enabled !== false;
      stage.enabledB = b?.enabled !== false;
      await Promise.all([selectA(stage.enabledA ? a : null), selectB(stage.enabledB ? b : null)]);
    }

    const wordFrames = new Map();
    let lastWordFrame = -1;
    function setOfflineTrack(track, words = []) {
      stage.offlineTrack = track || null;
      wordFrames.clear();
      lastWordFrame = -1;
      if (!track?.fps) return;
      for (const word of words || []) {
        const frame = Math.floor(word.global_start_ms * track.fps / 1000);
        if (!Number.isFinite(frame)) continue;
        const pair = wordFrames.get(frame) || { a: "", b: "" };
        if (word.speaker === "host_a") pair.a += word.word || "";
        if (word.speaker === "host_b") pair.b += word.word || "";
        wordFrames.set(frame, pair);
      }
    }

    function clearLiveBuffer() {
      stage.liveBuffer = [];
      stage.liveClockOffset = null;
    }

    function pushLiveFrame(msg) {
      const elapsed = Number(msg.elapsed_s || 0);
      const envA = Array.isArray(msg.env_a) && msg.env_a.length ? msg.env_a : [clamp((msg.rms_a || 0) * 5.2, 0, 1)];
      const envB = Array.isArray(msg.env_b) && msg.env_b.length ? msg.env_b : [clamp((msg.rms_b || 0) * 5.2, 0, 1)];
      const visA = Array.isArray(msg.vis_a) && msg.vis_a.length ? msg.vis_a : envA.map(() => 0);
      const visB = Array.isArray(msg.vis_b) && msg.vis_b.length ? msg.vis_b : envB.map(() => 0);
      const k = Math.max(envA.length, envB.length, 1);
      const tickDur = 3200 / 24000; // 0.13333 s
      const subDur = tickDur / k;
      const tStart = Math.max(0, elapsed - tickDur);
      for (let i = 0; i < k; i++) {
        stage.liveBuffer.push({
          t: tStart + (i + 0.5) * subDur,
          ma: Number(envA[Math.min(i, envA.length - 1)] || 0),
          mb: Number(envB[Math.min(i, envB.length - 1)] || 0),
          va: Number(visA[Math.min(i, visA.length - 1)] || 0),
          vb: Number(visB[Math.min(i, visB.length - 1)] || 0),
          ta: i === 0 ? String(msg.text_a || "") : "",
          tb: i === 0 ? String(msg.text_b || "") : "",
        });
      }
      // Keep ~20 s of 30 Hz sub-frames bounded in memory
      if (stage.liveBuffer.length > 650) {
        stage.liveBuffer.splice(0, stage.liveBuffer.length - 650);
      }
    }

    function triggerReaction(role, expr, duration = 1.4, nod = 0) {
      if (role === "host_a" || role === "both") rigA.triggerReaction(expr, duration, nod);
      if (role === "host_b" || role === "both") rigB.triggerReaction(expr, duration, nod);
    }

    function _sampleOffline(sec) {
      const tr = stage.offlineTrack;
      if (!tr || !tr.fps) return null;
      const idx = Math.max(0, Math.floor(sec * tr.fps));
      // Consume each cue once, including skipped frames, without replaying a seek gap.
      let textA = "", textB = "";
      const start = idx < lastWordFrame || idx - lastWordFrame > tr.fps * 0.25 ? idx : lastWordFrame + 1;
      for (let i = start; i <= idx; i++) {
        const pair = wordFrames.get(i);
        if (pair) { textA += pair.a; textB += pair.b; }
      }
      lastWordFrame = idx;
      const maArr = tr.host_a?.mouth || [];
      const vaArr = tr.host_a?.vowel || [];
      const mbArr = tr.host_b?.mouth || [];
      const vbArr = tr.host_b?.vowel || [];
      return {
        a: { mouthOpen: idx < maArr.length ? maArr[idx] : 0, vowel: idx < vaArr.length ? vaArr[idx] : 0, textDelta: textA },
        b: { mouthOpen: idx < mbArr.length ? mbArr[idx] : 0, vowel: idx < vbArr.length ? vbArr[idx] : 0, textDelta: textB },
      };
    }

    function _sampleLive(audioClockSec) {
      const buf = stage.liveBuffer;
      if (!buf.length) {
        return { a: { mouthOpen: 0, vowel: 0 }, b: { mouthOpen: 0, vowel: 0 } };
      }
      // Align audioClockSec (e.g., MSE audioEl.currentTime) with server elapsed_s
      let targetT;
      if (Number.isFinite(audioClockSec) && audioClockSec > 0) {
        const latestT = buf[buf.length - 1].t;
        if (stage.liveClockOffset === null) {
          stage.liveClockOffset = Math.max(0, latestT - audioClockSec - 0.12);
        }
        targetT = audioClockSec + stage.liveClockOffset;
        // Gently track if MSE jumped/pruned
        if (Math.abs(latestT - targetT) > 4.0) {
          stage.liveClockOffset = Math.max(0, latestT - audioClockSec - 0.15);
          targetT = audioClockSec + stage.liveClockOffset;
        }
      } else {
        targetT = buf[buf.length - 1].t;
      }
      // Binary search for closest sub-frame <= targetT
      let lo = 0;
      let hi = buf.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (buf[mid].t <= targetT) lo = mid;
        else hi = mid - 1;
      }
      const f = buf[lo];
      let textA = "", textB = "";
      for (let i = Math.max(0, lo - 6); i <= lo; i++) {
        textA += buf[i].ta;
        textB += buf[i].tb;
        buf[i].ta = "";
        buf[i].tb = "";
      }
      return {
        a: { mouthOpen: f.ma, vowel: f.va, textDelta: textA },
        b: { mouthOpen: f.mb, vowel: f.vb, textDelta: textB },
      };
    }

    function startLoop(inputProvider) {
      stage._lastProvider = inputProvider;
      if (stage._raf) return;
      stage._lastPerf = performance.now();
      let lastDrawAt = 0;
      const frame = (now) => {
        stage._raf = requestAnimationFrame(frame);

        // Skip rendering if canvases are hidden (saves CPU/GPU on inactive tabs)
        if (!canvasA.offsetParent && !canvasB.offsetParent) return;

        const info = typeof stage._lastProvider === "function" ? (stage._lastProvider() || {}) : {};
        const isActive = Boolean((info.mode === "live" && info.active) || (info.mode === "offline" && info.playing));
        // Render at 30 fps during playback (matches 30 Hz lip-sync) and 15 fps while idle to keep playback snappy.
        const minIntervalMs = isActive ? 32 : 66;
        if (now - lastDrawAt < minIntervalMs) return;
        lastDrawAt = now;

        const dt = clamp((now - stage._lastPerf) / 1000, 0.001, 0.1);
        stage._lastPerf = now;
        stage._idleClock += dt;
        let inA = { mouthOpen: 0, vowel: 0 };
        let inB = { mouthOpen: 0, vowel: 0 };
        let clockSec = stage._idleClock;

        if (info.mode === "live" && info.active) {
          const sampled = _sampleLive(info.audioClockSec);
          inA = sampled.a;
          inB = sampled.b;
          if (Number.isFinite(info.audioClockSec) && info.audioClockSec > 0) {
            clockSec = info.audioClockSec;
          }
        } else if (info.mode === "offline" && info.playing) {
          const sec = Number(info.playheadSec || 0);
          clockSec = sec;
          const sampled = _sampleOffline(sec);
          if (sampled) {
            inA = sampled.a;
            inB = sampled.b;
          } else {
            inA = { mouthOpen: clamp(Number(info.fallbackMouthA || 0), 0, 1), vowel: 0 };
            inB = { mouthOpen: clamp(Number(info.fallbackMouthB || 0), 0, 1), vowel: 0 };
          }
        }

        rigA.mirrored = rendererA.flipX;
        rigB.mirrored = rendererB.flipX;
        rigA.step(dt, clockSec, inA, inB);
        rigB.step(dt, clockSec, inB, inA);

        if (stage.enabledA) {
          rendererA.render(rigA, { speakingGlow: rigA.speechEnergy });
        } else {
          rendererA.ctx.clearRect(0, 0, canvasA.width, canvasA.height);
        }
        if (stage.enabledB) {
          rendererB.render(rigB, { speakingGlow: rigB.speechEnergy });
        } else {
          rendererB.ctx.clearRect(0, 0, canvasB.width, canvasB.height);
        }
      };
      stage._raf = requestAnimationFrame(frame);
    }

    function stopLoop() {
      if (stage._raf) {
        cancelAnimationFrame(stage._raf);
        stage._raf = 0;
      }
    }

    return Object.assign(stage, {
      setHosts,
      setOfflineTrack,
      clearLiveBuffer,
      pushLiveFrame,
      triggerReaction,
      startLoop,
      stopLoop,
    });
  }

  // ---- Single-Host Interactive Audition Preview (Step 2 "Try Avatar") ----
  function createSingleHostPreview({ canvas, small = false, apiBase = "/podcast/api", onStateChange = () => {}, onLoadState = () => {} }) {
    const renderer = new PuppetCanvasRenderer(canvas);
    const rig = new HostRigState(-1, 2.31);
    const dummyPartner = { mouthOpen: 0, vowel: 0 };

    const preview = {
      avatarId: "",
      playing: false,
      mode: "idle", // "idle" | "audio" | "demo"
      audioEl: null,
      ctx: null,
      srcNode: null,
      analyser: null,
      timeData: null,
      freqData: null,
      demoEndAt: 0,
      _raf: 0,
      _lastPerf: 0,
      _idleClock: 0,
    };

    function _ensureAudio() {
      if (!preview.audioEl) {
        const el = document.createElement("audio");
        el.crossOrigin = "anonymous";
        el.playsInline = true;
        el.addEventListener("ended", () => stop());
        el.addEventListener("error", () => stop());
        preview.audioEl = el;
      }
      if (!preview.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        preview.ctx = new AudioCtx();
        preview.srcNode = preview.ctx.createMediaElementSource(preview.audioEl);
        preview.analyser = preview.ctx.createAnalyser();
        preview.analyser.fftSize = 512;
        preview.srcNode.connect(preview.analyser);
        preview.analyser.connect(preview.ctx.destination);
        preview.timeData = new Uint8Array(preview.analyser.fftSize);
        preview.freqData = new Uint8Array(preview.analyser.frequencyBinCount);
      }
      if (preview.ctx.state === "suspended") {
        preview.ctx.resume().catch(() => {});
      }
    }

    function _sampleAudioMouth() {
      if (!preview.analyser || !preview.timeData || !preview.freqData) {
        return { mouthOpen: 0, vowel: 0 };
      }
      preview.analyser.getByteTimeDomainData(preview.timeData);
      let sumSq = 0;
      for (let i = 0; i < preview.timeData.length; i++) {
        const v = (preview.timeData[i] - 128) / 128;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / preview.timeData.length);
      const mouthOpen = rms <= 0.01 ? 0 : clamp(Math.pow((rms - 0.01) / 0.19, 0.72), 0, 1);
      if (mouthOpen < 0.12) return { mouthOpen, vowel: 0 };

      preview.analyser.getByteFrequencyData(preview.freqData);
      const sr = preview.ctx?.sampleRate || 48000;
      const binHz = sr / preview.analyser.fftSize;
      let eLow = 0, eMid = 0, eHi = 0;
      for (let i = 1; i < preview.freqData.length; i++) {
        const hz = i * binHz;
        const mag = preview.freqData[i] / 255;
        const pwr = mag * mag;
        if (hz >= 140 && hz < 700) eLow += pwr;
        else if (hz >= 700 && hz < 2100) eMid += pwr;
        else if (hz >= 2100 && hz < 5200) eHi += pwr;
      }
      const tot = eLow + eMid + eHi;
      const vowel = tot > 1e-6 ? clamp(((eHi / tot) * 2.4) - ((eLow / tot) * 1.15), -1, 1) : 0;
      return { mouthOpen, vowel };
    }

    const setHost = createHostSelection(renderer, apiBase, small, (id, loading, error) => {
      if (preview.playing && preview.avatarId !== id) stop();
      preview.avatarId = id;
      preview.loading = loading;
      preview.error = error;
      onLoadState(id, loading, error, renderer.puppet?.model.quality);
    });

    function stop() {
      if (preview.audioEl) {
        try { preview.audioEl.pause(); preview.audioEl.currentTime = 0; } catch { /* ignore */ }
      }
      preview.playing = false;
      preview.mode = "idle";
      preview.demoEndAt = 0;
      onStateChange(false, "idle");
    }

    async function playAudioUrl(url) {
      stop();
      _ensureAudio();
      preview.audioEl.src = url;
      preview.playing = true;
      preview.mode = "audio";
      onStateChange(true, "audio");
      rig.triggerReaction("smile", 1.2, -3);
      try {
        await preview.audioEl.play();
      } catch {
        stop();
        throw new Error("Audio playback was blocked or failed.");
      }
    }

    function playDemoSpeech(durationSec = 5.0) {
      stop();
      preview.playing = true;
      preview.mode = "demo";
      preview.demoEndAt = preview._idleClock + durationSec;
      onStateChange(true, "demo");
      rig.triggerReaction("smile", 1.5, -4);
    }

    function startLoop() {
      if (preview._raf) return;
      preview._lastPerf = performance.now();
      let lastDrawAt = 0;
      const frame = (now) => {
        preview._raf = requestAnimationFrame(frame);
        if (!canvas.offsetParent) return;
        const minMs = preview.playing ? 32 : 66;
        if (now - lastDrawAt < minMs) return;
        lastDrawAt = now;

        const dt = clamp((now - preview._lastPerf) / 1000, 0.001, 0.1);
        preview._lastPerf = now;
        preview._idleClock += dt;

        let selfIn = { mouthOpen: 0, vowel: 0 };
        if (preview.playing && preview.mode === "audio") {
          selfIn = _sampleAudioMouth();
        } else if (preview.playing && preview.mode === "demo") {
          if (preview._idleClock >= preview.demoEndAt) {
            stop();
          } else {
            const t = preview._idleClock;
            const syll = Math.max(0, Math.sin(t * 9.5) * 0.6 + Math.sin(t * 4.3) * 0.4);
            const pause = Math.sin(t * 1.4) > -0.65 ? 1 : 0;
            selfIn = {
              mouthOpen: clamp(syll * pause * 0.85, 0, 1),
              vowel: Math.sin(t * 3.1) * 0.9,
            };
          }
        }
        rig.mirrored = renderer.flipX;
        rig.step(dt, preview._idleClock, selfIn, dummyPartner);
        renderer.render(rig, { speakingGlow: rig.speechEnergy });
      };
      preview._raf = requestAnimationFrame(frame);
    }

    function triggerReaction(expr, duration = 1.4, nod = -3) {
      rig.triggerReaction(expr, duration, nod);
    }

    return Object.assign(preview, {
      setHost,
      playAudioUrl,
      playDemoSpeech,
      stop,
      startLoop,
      triggerReaction,
    });
  }

  return {
    createCatalog,
    loadPuppet,
    invalidatePuppet,
    createDualHostStage,
    createSingleHostPreview,
    HostRigState,
    PuppetCanvasRenderer,
  };
})();
