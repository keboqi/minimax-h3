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

  // Detect facial expression & performance cues from stage brackets ([quietly amazed], [sighs],
  // [heavy with regret], [blushes], [turning on him, accusing]) and spoken dialogue (EN / ZH / JA).
  const _BRACKET_CUE_RE = /\[([^\]]+)\]|\(([^)]{1,48})\)/g;
  const _CUE_SURPRISED_RE = /surpris|gasp|shock|startl|amaz|stun|disbelie|panic|astonish|wide[- ]?eyed|震惊|惊讶|吃惊|惊呼|倒吸/i;
  const _CUE_ANGRY_RE = /angr|furi|shout|yell|growl|snarl|accus|glar|scowl|rage|fierc|snap|irritat|annoy|stern|forceful|生气|愤怒|大喊|气愤|质问/i;
  const _CUE_SAD_RE = /\bsad(?:ly)?\b|sigh|regret|sorrow|crie|cry|weep|sob|tear|vulnerab|grief|mourn|melanchol|heartbr|apolog|heavy|exhale|难过|伤心|叹气|委屈|遗憾|失落|抱歉/i;
  const _CUE_SHY_RE = /\bshy(?:ly)?\b|blush|embarrass|bashful|fluster|sheepish|timid|flirt|coy|hesitant|害羞|脸红|不好意思|羞涩|腼腆/i;
  const _CUE_SMILE_RE = /laugh|chuckl|giggl|smil|happ|warm|cheer|fond|tender|reliev|grin|amuse|delight|playful|joy|笑|开心|高兴|温柔|欣慰|愉快/i;
  const _LAUGH_TEXT_RE = /\b(?:haha+|hehe+|hahaha+|lol|lmao)\b|哈哈|呵呵|嘿嘿|嘻嘻|あは|ふふ/i;
  const _SURPRISED_TEXT_RE = /[!！]{2,}|\b(?:what!|whoa|woah|no way!|wait what|oh my god)\b|天哪|不会吧|什么[！!]|居然|竟然|えっ[！!]/i;
  const _SHY_TEXT_RE = /\b(?:blush(?:ing|es)?|embarrass(?:ed|ing)|i'?m shy|aww stop|flattered)\b|不好意思|害羞|脸红|哪有啦|えへへ|恥ずかし/i;
  const _ANGRY_TEXT_RE = /\b(?:ridiculous!|outrageous|furious|unbelievable!|stop it!|shut up|how dare)\b|气死|可恶|太过分|岂有此理|胡说|别闹了/i;
  const _SAD_TEXT_RE = /\b(?:so sorry|heartbreaking|tragic|unfortunately|i miss (?:him|her|them|you)|i regret)\b|好难过|太伤心|好遗憾|太可惜|对不起|真可惜|舍不得/i;

  function _matchCueExpression(cueBody) {
    if (!cueBody) return "";
    if (_CUE_SURPRISED_RE.test(cueBody)) return "surprised";
    if (_CUE_ANGRY_RE.test(cueBody)) return "angry";
    if (_CUE_SHY_RE.test(cueBody)) return "shy";
    if (_CUE_SAD_RE.test(cueBody)) return "sad";
    if (_CUE_SMILE_RE.test(cueBody)) return "smile";
    return "";
  }

  function detectTextReaction(text, { cues = "", allowSingleBang = false } = {}) {
    const raw = String(text || "");
    const cueStr = String(cues || "");
    const question = /[?？]/.test(raw);

    // 1. Check explicit performance/stage cues first (e.g. Soundstage `[heavy with regret]` or `[laughs]`)
    let bracketBodies = cueStr ? cueStr.replace(/[\[\]()]/g, " ") : "";
    let m;
    _BRACKET_CUE_RE.lastIndex = 0;
    while ((m = _BRACKET_CUE_RE.exec(raw)) !== null) {
      bracketBodies += " " + (m[1] || m[2] || "");
    }
    const bracketExpr = _matchCueExpression(bracketBodies.trim());
    if (bracketExpr) {
      const laugh = bracketExpr === "smile" && /laugh|chuckl|giggl|哈哈|笑/i.test(bracketBodies);
      const nod = bracketExpr === "surprised" ? 6 : bracketExpr === "sad" ? -3 : bracketExpr === "angry" ? -2 : -4;
      return { expr: bracketExpr, laugh, question, nod, explicit: true };
    }

    // 2. Spoken text emotional & punctuation cues
    if (_LAUGH_TEXT_RE.test(raw)) {
      return { expr: "smile", laugh: true, question, nod: -4, explicit: false };
    }
    if (_SHY_TEXT_RE.test(raw)) {
      return { expr: "shy", laugh: false, question, nod: -2, explicit: false };
    }
    if (_ANGRY_TEXT_RE.test(raw)) {
      return { expr: "angry", laugh: false, question, nod: -2, explicit: false };
    }
    if (_SAD_TEXT_RE.test(raw)) {
      return { expr: "sad", laugh: false, question, nod: -3, explicit: false };
    }
    if (_SURPRISED_TEXT_RE.test(raw) || (allowSingleBang && /[!！]/.test(raw))) {
      return { expr: "surprised", laugh: false, question, nod: 7, explicit: false };
    }
    if (question) {
      return { expr: "", laugh: false, question: true, nod: 0, explicit: false };
    }
    return null;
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
        let bmp;
        try { bmp = await createImageBitmap(image, { premultiplyAlpha: "premultiply" }); }
        catch { bmp = await createImageBitmap(image); }
        textures.set(rel, bmp);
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

  // ---- Second-Order Spring & Coupled Multi-Stage Pendulum Chain ----
  function createSpring(initial = 0, stiffness = 95, damping = 13) {
    return { x: initial, v: 0, k: stiffness, d: damping };
  }

  function stepSpring(s, target, dt) {
    const a = (target - s.x) * s.k - s.v * s.d;
    s.v += a * dt;
    s.x += s.v * dt;
    return s.x;
  }

  // 1D Cubic Bezier path displacement along u in [0, 1]
  function evalBezier1D(u, p0, p1, p2, p3) {
    const s = 1 - u;
    const s2 = s * s;
    const u2 = u * u;
    return s2 * s * p0 + 3 * s2 * u * p1 + 3 * s * u2 * p2 + u2 * u * p3;
  }

  // 4x4 Cubic Bezier surface FFD (16 control point deltas, zero allocation)
  function evalCubicWarpDeltaInto(u, v, gridDx, gridDy, out) {
    const su = 1 - u, su2 = su * su, u2 = u * u;
    const bu0 = su2 * su, bu1 = 3 * su2 * u, bu2 = 3 * su * u2, bu3 = u2 * u;
    const sv = 1 - v, sv2 = sv * sv, v2 = v * v;
    const bv0 = sv2 * sv, bv1 = 3 * sv2 * v, bv2 = 3 * sv * v2, bv3 = v2 * v;
    out[0] =
      bv0 * (bu0 * gridDx[0] + bu1 * gridDx[1] + bu2 * gridDx[2] + bu3 * gridDx[3]) +
      bv1 * (bu0 * gridDx[4] + bu1 * gridDx[5] + bu2 * gridDx[6] + bu3 * gridDx[7]) +
      bv2 * (bu0 * gridDx[8] + bu1 * gridDx[9] + bu2 * gridDx[10] + bu3 * gridDx[11]) +
      bv3 * (bu0 * gridDx[12] + bu1 * gridDx[13] + bu2 * gridDx[14] + bu3 * gridDx[15]);
    out[1] =
      bv0 * (bu0 * gridDy[0] + bu1 * gridDy[1] + bu2 * gridDy[2] + bu3 * gridDy[3]) +
      bv1 * (bu0 * gridDy[4] + bu1 * gridDy[5] + bu2 * gridDy[6] + bu3 * gridDy[7]) +
      bv2 * (bu0 * gridDy[8] + bu1 * gridDy[9] + bu2 * gridDy[10] + bu3 * gridDy[11]) +
      bv3 * (bu0 * gridDy[12] + bu1 * gridDy[13] + bu2 * gridDy[14] + bu3 * gridDy[15]);
  }

  // Coupled N-stage damped angular pendulum ODE chain (root -> mid -> tip lag)
  class MultiPendulumChain {
    constructor(configs) {
      this.configs = configs;
      this.nodes = configs.map(() => ({ angle: 0, vel: 0, prevAngle: 0 }));
    }
    reset() {
      for (const n of this.nodes) { n.angle = 0; n.vel = 0; n.prevAngle = 0; }
    }
    stepInto(dt, targetAngle, rootImpulse, out) {
      let parentAccel = rootImpulse;
      let parentAngle = targetAngle;
      const safeDt = Math.max(0.001, dt);
      for (let i = 0; i < this.nodes.length; i++) {
        const cfg = this.configs[i];
        const st = this.nodes[i];
        st.prevAngle = st.angle;
        const k = cfg.stiffness / Math.max(0.35, cfg.length);
        const force = (parentAngle - st.angle) * k + parentAccel * cfg.reaction;
        st.vel = (st.vel + force * safeDt) * Math.exp(-cfg.damping * safeDt);
        st.angle += st.vel * safeDt;
        if (st.angle > 1.35) { st.angle = 1.35; st.vel *= -0.2; }
        else if (st.angle < -1.35) { st.angle = -1.35; st.vel *= -0.2; }
        const segVel = (st.angle - st.prevAngle) / safeDt;
        parentAccel = parentAccel * 0.45 + segVel * 0.92;
        parentAngle = st.angle * 0.85 + targetAngle * 0.15;
        out[i] = clamp(st.angle * cfg.scale, -1.25, 1.25);
      }
    }
  }

  function isMeshPuppet(puppet) {
    const model = puppet?.model;
    return Boolean(model && (model.rig_type === "mesh_webgl2" || Number(model.version) >= 2));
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
        browLAngle: 0,
        browRAngle: 0,
        browLForm: 0,
        browRForm: 0,
        eyeLSmile: 0,
        eyeRSmile: 0,
        mouthOpen: 0,
        mouthForm: 0.2,
        mouthFunnel: 0,
        mouthPucker: 0,
        vowel: 0,
        smile: 0,
        cheekBlush: 0,
        cheekPuff: 0,
        bodyX: 0,
        bodyZ: 0,
        breath: 0.5,
        moveX: 0,
        moveY: 0,
        hairFront: 0,
        hairSide1: 0,
        hairSide2: 0,
        hairBack1: 0,
        hairBack2: 0,
        headwearBounce: 0,
        eyeJellyX: 0,
        eyeJellyY: 0,
        lashWiggle: 0,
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

      // Multi-stage coupled pendulum chains for Next-Gen mesh physics (hair, accessories, eye jelly, lashes)
      this.chainHairFront = new MultiPendulumChain([
        { length: 0.8, reaction: 0.95, damping: 6.4, stiffness: 52, scale: 1.0 },
      ]);
      this.chainHairSide = new MultiPendulumChain([
        { length: 0.95, reaction: 1.0, damping: 5.5, stiffness: 46, scale: 0.85 },
        { length: 1.25, reaction: 1.15, damping: 4.4, stiffness: 36, scale: 1.15 },
      ]);
      this.chainHairBack = new MultiPendulumChain([
        { length: 1.15, reaction: 0.92, damping: 5.0, stiffness: 38, scale: 0.85 },
        { length: 1.45, reaction: 1.1, damping: 4.0, stiffness: 30, scale: 1.15 },
      ]);
      this.chainHeadwear = new MultiPendulumChain([
        { length: 0.62, reaction: 1.32, damping: 4.8, stiffness: 78, scale: 1.05 },
      ]);
      this.chainEyeJellyX = new MultiPendulumChain([
        { length: 0.55, reaction: 1.35, damping: 4.2, stiffness: 95, scale: 1.0 },
      ]);
      this.chainEyeJellyY = new MultiPendulumChain([
        { length: 0.55, reaction: 1.45, damping: 4.0, stiffness: 98, scale: 1.0 },
      ]);
      this.chainLashWiggle = new MultiPendulumChain([
        { length: 0.45, reaction: 1.5, damping: 5.8, stiffness: 120, scale: 1.0 },
      ]);
      this._chainOut = new Float32Array(3);
      this._prevPhysAngleX = 0;
      this._prevPhysAngleY = 0;
      this._prevPhysAngleZ = 0;
      this._prevPhysBodyZ = 0;
      this._prevPhysEyeX = 0;
      this._prevPhysEyeY = 0;
      this._prevPhysEyeOpen = 1;
      this._physElapsed = seed;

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
      this.prevMouthViseme = "closed";
      this.mouthBlend = 1.0;
      this.speechEnergy = 0;
      this.lastText = "";
      this.recentText = "";
      this.cueCooldown = 0;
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
      const mAlpha = mRaw > this.params.mouthOpen ? 0.62 : 0.34;
      this.params.mouthOpen = lerp(this.params.mouthOpen, mRaw, 1 - Math.pow(1 - mAlpha, dt * 60));
      this.params.vowel = lerp(this.params.vowel, vRaw, 1 - Math.pow(1 - 0.42, dt * 60));

      // BaoCut §3 mouth viseme hysteresis (0.12 / 0.50, ±0.04 hysteresis, >= 40 ms dwell, instant closed->open onset)
      this.mouthDwellSec += dt;
      const sharpOnset = this.mouthViseme === "closed" && mRaw > 0.16;
      if (sharpOnset || this.mouthDwellSec >= 0.040) {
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
          this.prevMouthViseme = this.mouthViseme;
          this.mouthViseme = nextVis;
          this.mouthDwellSec = 0;
          this.mouthBlend = 0;
        }
      }
      if (this.mouthBlend < 1) {
        this.mouthBlend = clamp(this.mouthBlend + dt / 0.052, 0, 1);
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

      this.cueCooldown = Math.max(0, this.cueCooldown - dt);
      const text = selfInput.textDelta || "";
      if (text) {
        this.recentText = (this.recentText + text).slice(-36);
        this.lastText = text.slice(-1);
        const cue = detectTextReaction(this.recentText, { allowSingleBang: talking && /[!！]/.test(text) });
        if (cue?.question && /[?？]/.test(text)) {
          this.tiltImpulse = inward * 10;
          this.questionLift = 1;
        }
        if (cue?.expr) {
          if (cue.laugh && !this.laughTime) {
            this.triggerReaction("smile", 1.6, -4);
            this.laughTime = 0.85;
            this.recentText = "";
          } else if (cue.expr === "surprised" && /[!！]/.test(text) && talking) {
            this.triggerReaction("surprised", 0.85, 7);
            this.recentText = "";
          } else if (cue.explicit || this.cueCooldown <= 0) {
            const dur = cue.explicit ? 1.8 : 1.5;
            this.triggerReaction(cue.expr, dur, cue.nod || 0);
            if (cue.expr === "shy") this.tiltImpulse = inward * 5.5;
            this.cueCooldown = cue.explicit ? 0.35 : 1.2;
            this.recentText = "";
          }
        }
      } else if (this.silenceDur > 0.6) {
        this.lastText = "";
        this.recentText = "";
      }
      this.laughTime = Math.max(0, this.laughTime - dt);
      const chuckle = Math.sin(this.laughTime * 21) * Math.sin(Math.PI * this.laughTime / 0.85);
      const posture = this.exprTarget === "surprised" ? -1
        : this.exprTarget === "shy" ? -0.35
        : this.exprTarget === "angry" ? 0.9
        : talking ? 1 : listening ? 0.55 : 0;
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
      const { angry: curAngry, sad: curSad, shy: curShy } = this.expressions;
      const exprEyeMod = clamp(1 - 0.14 * curShy - 0.22 * curAngry - 0.26 * curSad, 0.55, 1);
      this.params.eyeLOpen = eyeOpen * exprEyeMod;
      this.params.eyeROpen = eyeOpen * exprEyeMod;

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

      targetEyeX += this.motion * (this.fixationX + inward * 0.42 * curShy);
      targetEyeY += this.motion * (this.fixationY - 0.16 * curShy - 0.36 * curSad);
      // Slow weight shifts are independent of the lip track and out of phase across hosts.
      const shift = smoothNoise(clockSec * 0.91, this.seed + 2.6);
      targetAngleX += shift * 4 + Math.sin(clockSec * 1.35 + this.seed) * 6 * this.speechEnergy;
      targetAngleZ += this.tiltImpulse + shift * 3.4 + (listening ? inward * 3 : 0)
        + inward * 7.5 * curShy - inward * 2.5 * curAngry - inward * 3.5 * curSad;
      targetAngleY += this.nodImpulse + this.speechEnergy * 2.2 + chuckle * 6
        - 4.0 * curAngry - 6.5 * curSad;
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

      // Extended procedural expression & continuous AIUEO mouth parameters
      const browAngleTarget = smile * 0.18 + surprised * 0.25 + sad * 0.58 + shy * 0.35 - angry * 0.72;
      const browFormTarget = smile * 0.30 + surprised * 0.65 + shy * 0.28 - angry * 0.52 - sad * 0.18;
      this.params.browLAngle = lerp(this.params.browLAngle, this.motion * clamp(browAngleTarget + this.questionLift * (inward < 0 ? 0.28 : 0), -1, 1), ease);
      this.params.browRAngle = lerp(this.params.browRAngle, this.motion * clamp(browAngleTarget + this.questionLift * (inward > 0 ? 0.28 : 0), -1, 1), ease);
      this.params.browLForm = lerp(this.params.browLForm, this.motion * clamp(browFormTarget, -1, 1), ease);
      this.params.browRForm = lerp(this.params.browRForm, this.motion * clamp(browFormTarget, -1, 1), ease);

      const eyeSmileTarget = clamp(smile * 0.78 + shy * 0.25 + (this.laughTime > 0 ? 0.45 : 0), 0, 1);
      this.params.eyeLSmile = lerp(this.params.eyeLSmile, this.motion * eyeSmileTarget, ease);
      this.params.eyeRSmile = lerp(this.params.eyeRSmile, this.motion * eyeSmileTarget, ease);
      this.params.cheekBlush = lerp(this.params.cheekBlush, clamp(shy * 0.95 + smile * 0.35 + (this.laughTime > 0 ? 0.3 : 0), 0, 1), ease);
      this.params.cheekPuff = lerp(this.params.cheekPuff, clamp(shy * 0.38, 0, 1), ease);

      // Continuous mouth shaping (bridges vowel [-1..+1] & emotions to Live2D form/funnel/pucker)
      const vw = this.params.vowel;
      const roundAmt = clamp(-vw, 0, 1);
      const wideAmt = clamp(vw, 0, 1);
      const formTarget = clamp(0.18 + smile * 0.72 - angry * 0.62 - sad * 0.52 - shy * 0.22 + wideAmt * 0.55 - roundAmt * 0.45, -1, 1);
      const funnelTarget = clamp(roundAmt * 0.88 + surprised * 0.55 * (1 - this.params.mouthOpen * 0.5), 0, 1);
      const puckerTarget = clamp(roundAmt * 0.62 + shy * 0.35 * (1 - this.params.mouthOpen), 0, 1);
      this.params.mouthForm = lerp(this.params.mouthForm, formTarget, ease);
      this.params.mouthFunnel = lerp(this.params.mouthFunnel, funnelTarget, ease);
      this.params.mouthPucker = lerp(this.params.mouthPucker, puckerTarget, ease);

      // Coupled multi-stage pendulum chains (hair, accessories, 2D eye jelly, lash wiggle)
      const pdt = clamp(dt, 0.001, 0.05);
      this._physElapsed += pdt;
      const vx = (this.params.angleX - this._prevPhysAngleX) / pdt;
      const vy = (this.params.angleY - this._prevPhysAngleY) / pdt;
      const vz = (this.params.angleZ - this._prevPhysAngleZ) / pdt;
      const vbz = (this.params.bodyZ - this._prevPhysBodyZ) / pdt;
      const vgx = (this.params.eyeBallX - this._prevPhysEyeX) / pdt;
      const vgy = (this.params.eyeBallY - this._prevPhysEyeY) / pdt;
      const avgOpen = (this.params.eyeLOpen + this.params.eyeROpen) * 0.5;
      const vEyeOpen = (avgOpen - this._prevPhysEyeOpen) / pdt;

      const breeze1 = (Math.sin(this._physElapsed * 1.45) * 0.042 + Math.sin(this._physElapsed * 2.7) * 0.014) * this.motion;
      const breeze2 = Math.sin(this._physElapsed * 1.2 + 0.8) * 0.05 * this.motion;
      const gravTilt = (this.params.angleZ / 30) * 0.72 + (this.params.bodyZ / 15) * 0.35;
      const hairImp = (-vx * 0.017 - vz * 0.025 - vbz * 0.032) * 16;

      this.chainHairFront.stepInto(pdt, gravTilt * 0.68 + breeze1 * 0.75, hairImp * 0.85, this._chainOut);
      this.params.hairFront = this._chainOut[0] * this.motion;

      this.chainHairSide.stepInto(pdt, gravTilt + breeze1, hairImp * 1.15, this._chainOut);
      this.params.hairSide1 = this._chainOut[0] * this.motion;
      this.params.hairSide2 = this._chainOut[1] * this.motion;

      this.chainHairBack.stepInto(pdt, gravTilt * 0.92 - (this.params.angleX / 30) * 0.25 + breeze2, hairImp * 0.95, this._chainOut);
      this.params.hairBack1 = this._chainOut[0] * this.motion;
      this.params.hairBack2 = this._chainOut[1] * this.motion;

      const earImp = (-vy * 0.036 + Math.abs(vz) * 0.014) * 18;
      this.chainHeadwear.stepInto(pdt, (this.params.breath - 0.5) * 0.14 + smile * 0.22, earImp, this._chainOut);
      this.params.headwearBounce = this._chainOut[0] * this.motion;

      this.chainEyeJellyX.stepInto(pdt, 0, (-vgx * 0.95 - vx * 0.016 - vz * 0.018) * 18, this._chainOut);
      this.params.eyeJellyX = this._chainOut[0] * this.motion;
      this.chainEyeJellyY.stepInto(pdt, 0, (-vgy * 0.95 + vy * 0.018 + vEyeOpen * 0.55) * 18, this._chainOut);
      this.params.eyeJellyY = this._chainOut[0] * this.motion;
      this.chainLashWiggle.stepInto(pdt, 0, (vEyeOpen * 0.72 - vz * 0.018) * 16, this._chainOut);
      this.params.lashWiggle = this._chainOut[0] * this.motion;

      this._prevPhysAngleX = this.params.angleX;
      this._prevPhysAngleY = this.params.angleY;
      this._prevPhysAngleZ = this.params.angleZ;
      this._prevPhysBodyZ = this.params.bodyZ;
      this._prevPhysEyeX = this.params.eyeBallX;
      this._prevPhysEyeY = this.params.eyeBallY;
      this._prevPhysEyeOpen = avgOpen;
    }
  }

  // ---- Zero-SDK WebGL2 Bézier ArtMesh + Hardware Stencil Renderer (Next-Gen `.bcpuppet` v2) ----
  const MESH_VERT_SRC = `#version 300 es
precision highp float;
in vec2 a_pos;
in vec2 a_uv;
uniform vec2 u_viewport;
uniform vec2 u_offset;
uniform float u_scale;
uniform float u_flipX;
out vec2 v_uv;
void main() {
  float px = u_offset.x + a_pos.x * u_scale;
  float py = u_offset.y + a_pos.y * u_scale;
  if (u_flipX > 0.5) px = u_viewport.x - px;
  float nx = (px / max(1.0, u_viewport.x)) * 2.0 - 1.0;
  float ny = 1.0 - (py / max(1.0, u_viewport.y)) * 2.0;
  gl_Position = vec4(nx, ny, 0.0, 1.0);
  v_uv = a_uv;
}`;

  const MESH_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_opacity;
uniform int u_mode; // 0 = normal, 2 = stencil mask, 3 = cast shadow
uniform float u_cheekBlush;
uniform vec2 u_headAngles; // normalized (-1..1) yaw, pitch
uniform float u_faceShading;
out vec4 outColor;
void main() {
  vec4 c = texture(u_tex, v_uv);
  if (u_mode == 2) {
    if (c.a <= 0.08) discard;
    outColor = vec4(1.0);
    return;
  }
  if (c.a <= 0.003) discard;
  if (u_mode == 3) {
    float sa = c.a * u_opacity;
    vec3 shCol = vec3(0.24, 0.19, 0.42);
    outColor = vec4(shCol * sa, sa);
    return;
  }
  // Textures are uploaded premultiplied (c.rgb == straightRgb * c.a) so hardware linear filtering
  // never introduces dark/gray fringes on translucent edges (nose, lips, soft hair).
  if (u_cheekBlush <= 0.005 && u_faceShading <= 0.5) {
    outColor = c * u_opacity;
    return;
  }
  vec3 rgb = c.rgb / max(c.a, 0.0001);
  if (u_cheekBlush > 0.005) {
    vec2 lCheek = vec2(0.24, 0.66);
    vec2 rCheek = vec2(0.76, 0.66);
    float dL = length((v_uv - lCheek) * vec2(1.0, 1.45));
    float dR = length((v_uv - rCheek) * vec2(1.0, 1.45));
    float blush = (smoothstep(0.28, 0.03, dL) + smoothstep(0.28, 0.03, dR)) * u_cheekBlush * 0.54;
    rgb = mix(rgb, vec3(1.0, 0.36, 0.49), clamp(blush, 0.0, 0.58));
  }
  if (u_faceShading > 0.5 && (abs(u_headAngles.x) > 0.02 || abs(u_headAngles.y) > 0.02)) {
    float fx = (v_uv.x - 0.5) * 2.0;
    float down = max(0.0, -u_headAngles.y);
    float sideShade = smoothstep(0.2, 0.95, -fx * u_headAngles.x) * 0.085;
    float pitchShade = down * smoothstep(0.15, 0.85, v_uv.y) * 0.045;
    rgb *= (1.0 - sideShade - pitchShade);
  }
  float a = c.a * u_opacity;
  outColor = vec4(rgb * a, a);
}`;

  class MeshWebGLRenderer {
    constructor() {
      this.canvas = document.createElement("canvas");
      this.gl = null;
      this.program = null;
      this.locs = null;
      this.puppetKey = null;
      this.parts = [];
      this.partMap = new Map();
      this._warpOut = new Float32Array(2);
      this._bodyHead = new Float32Array(2);
      this._bodyNeck = new Float32Array(2);
      this._liveHead = new Float32Array(2);
      this._tmp = new Float32Array(2);
      this._stencilWritten = new Set();
      this._cheekDx = new Float32Array(16);
      this._cheekDy = new Float32Array(16);
      this._initGL();
    }

    _initGL() {
      let gl = null;
      try {
        gl = this.canvas.getContext?.("webgl2", {
          alpha: true,
          antialias: true,
          stencil: true,
          premultipliedAlpha: true,
          preserveDrawingBuffer: true,
        });
      } catch { gl = null; }
      if (!gl || typeof gl.createShader !== "function") return;
      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
          gl.deleteShader(sh);
          return null;
        }
        return sh;
      };
      const vs = compile(gl.VERTEX_SHADER, MESH_VERT_SRC);
      const fs = compile(gl.FRAGMENT_SHADER, MESH_FRAG_SRC);
      if (!vs || !fs) return;
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return;
      }
      this.gl = gl;
      this.program = prog;
      this.locs = {
        a_pos: gl.getAttribLocation(prog, "a_pos"),
        a_uv: gl.getAttribLocation(prog, "a_uv"),
        u_viewport: gl.getUniformLocation(prog, "u_viewport"),
        u_offset: gl.getUniformLocation(prog, "u_offset"),
        u_scale: gl.getUniformLocation(prog, "u_scale"),
        u_flipX: gl.getUniformLocation(prog, "u_flipX"),
        u_tex: gl.getUniformLocation(prog, "u_tex"),
        u_opacity: gl.getUniformLocation(prog, "u_opacity"),
        u_mode: gl.getUniformLocation(prog, "u_mode"),
        u_cheekBlush: gl.getUniformLocation(prog, "u_cheekBlush"),
        u_headAngles: gl.getUniformLocation(prog, "u_headAngles"),
        u_faceShading: gl.getUniformLocation(prog, "u_faceShading"),
      };
    }

    get available() {
      return Boolean(this.gl && this.program);
    }

    _disposeParts() {
      const gl = this.gl;
      if (!gl) return;
      for (const p of this.parts) {
        if (p.tex) gl.deleteTexture(p.tex);
        if (p.posBuf) gl.deleteBuffer(p.posBuf);
        if (p.uvBuf) gl.deleteBuffer(p.uvBuf);
        if (p.idxBuf) gl.deleteBuffer(p.idxBuf);
        if (p.vao) gl.deleteVertexArray(p.vao);
      }
      this.parts = [];
      this.partMap.clear();
      this.puppetKey = null;
    }

    syncPuppet(puppet) {
      if (!this.available || !puppet) return;
      if (this.puppetKey === puppet) return;
      this._disposeParts();
      this.puppetKey = puppet;
      const gl = this.gl;
      const layers = puppet.model.layers || [];
      for (const layer of layers) {
        const img = puppet.textures.get(layer.texture);
        if (!img) continue;
        const cols = clamp(Number(layer.mesh?.[0] || 8), 2, 24);
        const rows = clamp(Number(layer.mesh?.[1] || 8), 2, 40);
        const vCount = (cols + 1) * (rows + 1);
        const basePos = new Float32Array(vCount * 2);
        const defPos = new Float32Array(vCount * 2);
        const uvs = new Float32Array(vCount * 2);
        let vi = 0;
        for (let r = 0; r <= rows; r++) {
          const v = r / rows;
          const py = layer.y + v * layer.h;
          for (let c = 0; c <= cols; c++) {
            const u = c / cols;
            const px = layer.x + u * layer.w;
            basePos[vi] = px;
            basePos[vi + 1] = py;
            defPos[vi] = px;
            defPos[vi + 1] = py;
            uvs[vi] = u;
            uvs[vi + 1] = v;
            vi += 2;
          }
        }
        const indices = new Uint16Array(cols * rows * 6);
        let ii = 0;
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const i0 = r * (cols + 1) + c;
            const i1 = i0 + 1;
            const i2 = i0 + (cols + 1);
            const i3 = i2 + 1;
            indices[ii++] = i0; indices[ii++] = i1; indices[ii++] = i2;
            indices[ii++] = i1; indices[ii++] = i3; indices[ii++] = i2;
          }
        }
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei?.(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);

        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const posBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, defPos, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(this.locs.a_pos);
        gl.vertexAttribPointer(this.locs.a_pos, 2, gl.FLOAT, false, 0, 0);

        const uvBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
        gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(this.locs.a_uv);
        gl.vertexAttribPointer(this.locs.a_uv, 2, gl.FLOAT, false, 0, 0);

        const idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
        gl.bindVertexArray(null);

        const rec = {
          id: layer.id || "",
          role: layer.role || layer.id || "",
          group: layer.group || "",
          clipBy: layer.clip_by || "",
          x: layer.x, y: layer.y, w: layer.w, h: layer.h,
          pivotX: Number(layer.pivot?.[0] ?? (layer.x + layer.w * 0.5)),
          pivotY: Number(layer.pivot?.[1] ?? (layer.y + layer.h * 0.5)),
          cols, rows, basePos, defPos, uvs, indexCount: indices.length,
          tex, vao, posBuf, uvBuf, idxBuf,
        };
        this.parts.push(rec);
        this.partMap.set(rec.id, rec);
      }
    }

    render(puppet, rigState, viewport) {
      if (!this.available) return false;
      this.syncPuppet(puppet);
      const gl = this.gl;
      const { w, h, offsetX, offsetY, baseScale, flipX } = viewport;
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }

      const model = puppet.model;
      const [cw, ch] = model.canvas || [1024, 1536];
      const anchors = model.anchors || {};
      const head = anchors.head || { cx: cw * 0.5, cy: ch * 0.28, rx: cw * 0.18, ry: ch * 0.16 };
      const headPivX = Number(anchors.head_pivot?.[0] ?? head.cx);
      const headPivY = Number(anchors.head_pivot?.[1] ?? anchors.neck_y ?? (head.cy + head.ry * 0.92));
      const neckPivX = Number(anchors.neck_pivot?.[0] ?? head.cx);
      const neckPivY = Number(anchors.neck_pivot?.[1] ?? (headPivY + head.ry * 0.24));
      const bodyPivX = cw * 0.5;
      const bodyPivY = ch * 0.96;
      const upperSpan = Math.max(120, bodyPivY - headPivY);
      const focusY = neckPivY + upperSpan * 0.12;

      const p = rigState.params;
      const axNorm = clamp(p.angleX / 30, -1, 1);
      const ayNorm = clamp(p.angleY / 30, -1, 1);
      const radZ = (p.angleZ * Math.PI) / 180;
      const bodyRadZ = (p.bodyZ * Math.PI) / 180;
      const leanZ = clamp(rigState.lean * rigState.motion, -1, 1);
      const breathLift = (p.breath - 0.5) * -4.2;

      // Unified Body -> Neck -> Head Forward Kinematics + height-graded 6DoF perspective lean
      const evalBody = (x, y, out) => {
        const dx = x - bodyPivX;
        const dy = y - bodyPivY;
        const cosB = Math.cos(bodyRadZ * 0.72), sinB = Math.sin(bodyRadZ * 0.72);
        let rx = bodyPivX + dx * cosB - dy * sinB + p.bodyX * cw * 0.0035;
        let ry = bodyPivY + dx * sinB + dy * cosB + breathLift * clamp((bodyPivY - y) / upperSpan, 0, 1);
        const t = clamp((bodyPivY - ry) / (upperSpan * 1.15), 0, 1);
        const s = t * t * (3 - 2 * t);
        const scX = 1 + leanZ * (0.018 + 0.028 * s);
        const scY = 1 + leanZ * (0.018 + 0.025 * s);
        rx = bodyPivX + (rx - bodyPivX) * scX;
        ry = focusY + (ry - focusY) * scY + leanZ * 0.008 * upperSpan * s;
        out[0] = rx;
        out[1] = ry;
      };

      const bodyHead = this._bodyHead;
      const bodyNeck = this._bodyNeck;
      evalBody(headPivX, headPivY, bodyHead);
      evalBody(neckPivX, neckPivY, bodyNeck);

      const applyNeckBend = (x, y, blend, out) => {
        const dx = x - bodyNeck[0];
        const dy = y - bodyNeck[1];
        const ang = radZ * 0.75 * blend;
        const c = Math.cos(ang), s = Math.sin(ang);
        out[0] = bodyNeck[0] + dx * c - dy * s + axNorm * head.rx * 0.09 * blend;
        out[1] = bodyNeck[1] + dx * s + dy * c - ayNorm * head.ry * 0.11 * blend;
      };

      const liveHead = this._liveHead;
      applyNeckBend(bodyHead[0], bodyHead[1], 1.0, liveHead);
      const cosH = Math.cos(radZ * 0.85), sinH = Math.sin(radZ * 0.85);

      const applyHead = (x, y, pxScale, pyScale, foreshorten, out) => {
        // Horizontal 2.5D foreshortening around head center without diagonal shear
        let lx = headPivX + (x - headPivX) * (1 - Math.abs(axNorm) * foreshorten);
        let ly = y;
        const dx = lx - headPivX;
        const dy = ly - headPivY;
        out[0] = liveHead[0] + dx * cosH - dy * sinH + axNorm * head.rx * 0.22 * pxScale;
        out[1] = liveHead[1] + dx * sinH + dy * cosH - ayNorm * head.ry * 0.24 * pyScale;
      };

      // Populate 4x4 cheek-puff Bézier warp lattice once per frame
      this._cheekDx.fill(0);
      this._cheekDy.fill(0);
      if (p.cheekPuff > 0.005) {
        const puff = p.cheekPuff * head.rx * 0.12;
        this._cheekDx[8] = -puff; this._cheekDx[11] = puff;
        this._cheekDx[12] = -puff * 0.65; this._cheekDx[15] = puff * 0.65;
        this._cheekDy[13] = puff * 0.24; this._cheekDy[14] = puff * 0.24;
      }

      const tmp = this._tmp;
      const { angry: exprAngry = 0, sad: exprSad = 0, shy: exprShy = 0 } = rigState.expressions || {};
      const openAmt = clamp(p.mouthOpen, 0, 1);
      const poutWeight = clamp((p.mouthFunnel * 0.65 + p.mouthPucker * 0.75) * smoothstep(0.08, 0.32, openAmt), 0, 1);
      const openWeight = smoothstep(0.06, 0.22, openAmt) * (1 - poutWeight * 0.75);
      const closedMouthAlpha = 1 - smoothstep(0.05, 0.20, openAmt);
      const hasMouthPout = this.partMap.has("mouth_pout");
      const effOpenWeight = hasMouthPout ? openWeight : smoothstep(0.06, 0.22, openAmt);

      const deformPart = (part, extraOffsetX = 0, extraOffsetY = 0) => {
        const { basePos, defPos, uvs, role, x: bx, y: by, w: bw, h: bh, pivotX, pivotY } = part;
        const isL = role.includes("_L") || part.id.includes("_L");
        const eyeOpen = isL ? p.eyeLOpen : p.eyeROpen;
        const eyeSmile = isL ? p.eyeLSmile : p.eyeRSmile;
        const browY = isL ? p.browLY : p.browRY;
        const browAngle = isL ? p.browLAngle : p.browRAngle;
        const browForm = isL ? p.browLForm : p.browRForm;
        const boxCx = bx + bw * 0.5;
        const boxCy = by + bh * 0.5;
        const sideSign = isL ? 1 : -1;

        for (let i = 0; i < basePos.length; i += 2) {
          let x = basePos[i];
          let y = basePos[i + 1];
          const u = uvs[i];
          const v = uvs[i + 1];

          if (role === "body_inner") {
            evalBody(x, y, tmp);
            x = tmp[0]; y = tmp[1];
            // 3-tier smooth neck bend from neckPivY up to headPivY
            const neckSpan = Math.max(18, neckPivY - headPivY);
            if (basePos[i + 1] < neckPivY) {
              const tN = clamp((neckPivY - basePos[i + 1]) / neckSpan, 0, 1);
              const blend = tN * tN * (3 - 2 * tN);
              applyNeckBend(x, y, blend, tmp);
              x = tmp[0]; y = tmp[1];
            }
          } else if (role === "neck_shadow") {
            evalBody(x, y, tmp);
            applyNeckBend(tmp[0], tmp[1], 0.55, tmp);
            x = tmp[0] + axNorm * head.rx * 0.08;
            y = tmp[1] - ayNorm * head.ry * 0.06;
          } else if (role === "back_hair") {
            const midW = Math.sin(v * Math.PI * 0.85);
            const tipW = Math.pow(v, 1.75);
            x += p.hairBack1 * 16 * midW + p.hairBack2 * 32 * tipW;
            y -= Math.abs(p.hairBack2) * 5.0 * tipW;
            applyHead(x, y, -0.32, -0.18, 0.02, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "hair_side_L" || role === "hair_side_R") {
            const midW = Math.sin(v * Math.PI * 0.85);
            const tipW = Math.pow(v, 1.75);
            x += (p.hairSide1 * 15 * midW + p.hairSide2 * 28 * tipW) * (isL ? 1.05 : 0.95);
            y -= Math.abs(p.hairSide2) * 5.0 * tipW;
            applyHead(x, y, 0.82 + axNorm * sideSign * 0.14, 0.78, 0.04, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "hair_bangs") {
            const tipW = Math.pow(Math.max(0, (v - 0.16) / 0.84), 1.65);
            x += p.hairFront * 14 * tipW + extraOffsetX;
            y += -Math.abs(p.hairFront) * 2.5 * tipW + extraOffsetY;
            applyHead(x, y, 0.92, 0.86, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "headwear") {
            const tipFlex = 1 - v;
            y = pivotY + (y - pivotY) * (1 + p.headwearBounce * 0.06);
            x += p.headwearBounce * 8 * tipFlex * tipFlex;
            applyHead(x, y, 0.86, 0.90, 0.04, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "face_base") {
            if (p.cheekPuff > 0.005) {
              evalCubicWarpDeltaInto(u, v, this._cheekDx, this._cheekDy, this._warpOut);
              x += this._warpOut[0];
              y += this._warpOut[1];
            }
            // Subtle lower-jaw drop on wide open vowels so chin tracks speech naturally
            if (openAmt > 0.12 && v > 0.64) {
              const jawW = smoothstep(0.64, 0.96, v) * Math.sin(u * Math.PI);
              y += (openAmt - 0.12) * Math.min(7.5, head.ry * 0.032) * jawW;
            }
            applyHead(x, y, 0.62, 0.58, 0.06, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "nose") {
            applyHead(x, y, 1.24, 0.88, 0.02, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_sclera" || role === "eye_R_sclera") {
            const eyeCy = by + bh * 0.56;
            const lidScaleY = 0.06 + Math.max(0.04, eyeOpen) * 0.94;
            y = eyeCy + (y - eyeCy) * lidScaleY;
            const innerW = isL ? (1 - u) : u;
            const outerW = 1 - innerW;
            // Angry inner-top glare slant & Sad outer-top droop directly deform the eye opening stencil
            if (v < 0.55) {
              const topF = (0.55 - v) / 0.55;
              if (exprAngry > 0.01) y += exprAngry * Math.max(6, bh * 0.28) * innerW * topF;
              if (exprSad > 0.01) y += exprSad * Math.max(5, bh * 0.24) * outerW * topF;
            }
            if ((eyeSmile > 0.01 || exprSad > 0.01) && v > 0.5) {
              const lift = (eyeSmile * 0.18 + exprSad * 0.12) * bh;
              y -= Math.max(3.5, lift) * evalBezier1D(u, 0, 1, 1, 0) * ((v - 0.5) / 0.5);
            }
            applyHead(x, y, 0.78, 0.74, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_iris" || role === "eye_R_iris") {
            const sc = this.partMap.get(isL ? "eye_L_sclera" : "eye_R_sclera");
            const travelX = sc ? Math.min(sc.w * 0.18, bw * 0.42) : 10;
            const travelY = sc ? Math.min(sc.h * 0.14, bh * 0.38) : 6;
            x = boxCx + (x - boxCx) * p.irisScale + p.eyeBallX * travelX + p.eyeJellyX * 1.4;
            y = boxCy + (y - boxCy) * p.irisScale - p.eyeBallY * travelY + p.eyeJellyY * 1.4;
            applyHead(x, y, 0.78, 0.74, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_highlight" || role === "eye_R_highlight") {
            const sc = this.partMap.get(isL ? "eye_L_sclera" : "eye_R_sclera");
            const travelX = sc ? Math.min(sc.w * 0.20, bw * 0.55) : 11;
            const travelY = sc ? Math.min(sc.h * 0.16, bh * 0.45) : 7;
            x += p.eyeBallX * travelX + p.eyeJellyX * 3.2;
            y += -p.eyeBallY * travelY + p.eyeJellyY * 3.2;
            applyHead(x, y, 0.79, 0.75, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_lashes_upper" || role === "eye_R_lashes_upper") {
            const closeAmt = Math.max(0, 1 - eyeOpen);
            const dropCurve = evalBezier1D(u, 0.52, 1.12, 1.12, 0.52);
            y += closeAmt * Math.max(10, bh * 0.62) * dropCurve;
            const innerW = isL ? (1 - u) : u;
            const outerW = 1 - innerW;
            if (exprAngry > 0.01) y += exprAngry * Math.max(7, bh * 0.34) * innerW;
            if (exprSad > 0.01) y += exprSad * Math.max(6, bh * 0.30) * outerW;
            if (eyeSmile > 0.01) y += eyeSmile * 3.0 * evalBezier1D(u, 0.15, -0.45, -0.45, 0.15);
            const wingW = isL ? Math.pow(u, 2.2) : Math.pow(1 - u, 2.2);
            y += p.lashWiggle * 2.8 * wingW;
            x += p.lashWiggle * 1.0 * wingW * sideSign;
            applyHead(x, y, 0.80, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_lashes_lower" || role === "eye_R_lashes_lower") {
            const arch = evalBezier1D(u, 0.1, 1.0, 1.0, 0.1);
            y -= (eyeSmile * Math.max(3.5, bh * 0.35) + exprSad * Math.max(2.5, bh * 0.22)) * arch;
            applyHead(x, y, 0.78, 0.74, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "eye_L_closed" || role === "eye_R_closed") {
            const arch = evalBezier1D(u, 0.1, 1.1, 1.1, 0.1);
            y += (0.45 - eyeSmile) * 5.2 * arch;
            applyHead(x, y, 0.80, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "brow_L" || role === "brow_R") {
            const archCurve = evalBezier1D(u, -0.35, 1.0, 1.0, -0.35);
            y -= browForm * Math.max(4.5, head.ry * 0.045) * archCurve;
            const ang = browAngle * 0.38 * (isL ? -1 : 1);
            const ca = Math.cos(ang), sa = Math.sin(ang);
            const dx = x - boxCx, dy = y - boxCy;
            x = boxCx + dx * ca - dy * sa;
            y = boxCy + dx * sa + dy * ca - browY * Math.max(9.5, head.ry * 0.085);
            applyHead(x, y, 0.82, 0.78, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "mouth_closed") {
            const corner = evalBezier1D(u, 1.0, -0.25, -0.25, 1.0);
            const wScale = clamp(0.92 + p.mouthForm * 0.22 - p.mouthPucker * 0.32 - exprShy * 0.10, 0.48, 1.28);
            x = boxCx + (x - boxCx) * wScale;
            y -= p.mouthForm * Math.max(8.5, bh * 0.62) * corner;
            applyHead(x, y, 0.84, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "mouth_cavity" || role === "mouth_lip_open") {
            const upperLipY = by + bh * 0.24;
            const scaleX = clamp(0.84 + p.mouthForm * 0.24 - p.mouthFunnel * 0.28 - p.mouthPucker * 0.24, 0.52, 1.28);
            const scaleY = clamp(0.24 + openAmt * 0.92 + p.mouthFunnel * 0.22 - p.mouthPucker * 0.14, 0.18, 1.32);
            const corner = evalBezier1D(u, 1.0, -0.1, -0.1, 1.0);
            x = pivotX + (x - pivotX) * scaleX;
            y = upperLipY + (y - upperLipY) * scaleY - p.mouthForm * 3.2 * corner * (1 - v * 0.5);
            applyHead(x, y, 0.84, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "mouth_teeth") {
            const topY = by + bh * 0.22;
            const scaleX = clamp(0.82 + p.mouthForm * 0.20 - p.mouthFunnel * 0.22, 0.55, 1.22);
            const scaleY = clamp(0.55 + openAmt * 0.45, 0.4, 1.1);
            x = pivotX + (x - pivotX) * scaleX;
            y = topY + (y - topY) * scaleY - p.mouthForm * 1.4;
            applyHead(x, y, 0.84, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "mouth_tongue") {
            const scaleX = clamp(0.86 + p.mouthForm * 0.16 - p.mouthPucker * 0.20, 0.55, 1.2);
            const scaleY = clamp(0.50 + openAmt * 0.58, 0.35, 1.2);
            x = pivotX + (x - pivotX) * scaleX;
            y = pivotY + (y - pivotY) * scaleY + (1 - openAmt) * 2.5;
            applyHead(x, y, 0.84, 0.76, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else if (role === "mouth_pout") {
            const upperLipY = by + bh * 0.28;
            const scaleX = clamp(0.86 - p.mouthPucker * 0.14 + openAmt * 0.16, 0.62, 1.18);
            const scaleY = clamp(0.45 + openAmt * 0.72 + p.mouthFunnel * 0.22, 0.35, 1.3);
            x = pivotX + (x - pivotX) * scaleX;
            y = upperLipY + (y - upperLipY) * scaleY;
            applyHead(x, y, 0.85, 0.77, 0.05, tmp);
            x = tmp[0]; y = tmp[1];
          } else {
            applyHead(x, y, 0.72, 0.68, 0.04, tmp);
            x = tmp[0]; y = tmp[1];
          }
          defPos[i] = x;
          defPos[i + 1] = y;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, part.posBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, defPos);
      };

      const drawMesh = (part, { opacity = 1, mode = 0, blush = 0, faceShade = 0 } = {}) => {
        if (opacity <= 0.005) return;
        gl.uniform1f(this.locs.u_opacity, opacity);
        gl.uniform1i(this.locs.u_mode, mode);
        gl.uniform1f(this.locs.u_cheekBlush, blush);
        gl.uniform1f(this.locs.u_faceShading, faceShade);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, part.tex);
        gl.bindVertexArray(part.vao);
        gl.drawElements(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_SHORT, 0);
      };

      gl.viewport(0, 0, w, h);
      gl.stencilMask(0xff);
      gl.clearColor(0, 0, 0, 0);
      gl.clearStencil(0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.program);
      gl.uniform2f(this.locs.u_viewport, w, h);
      gl.uniform2f(this.locs.u_offset, offsetX, offsetY);
      gl.uniform1f(this.locs.u_scale, baseScale);
      gl.uniform1f(this.locs.u_flipX, flipX ? 1 : 0);
      gl.uniform1i(this.locs.u_tex, 0);
      gl.uniform2f(this.locs.u_headAngles, axNorm, ayNorm);

      const stencilRefFor = {
        eye_R_sclera: 1,
        eye_L_sclera: 2,
        mouth_cavity: 3,
        body_inner: 4,
        face_base: 5,
      };
      const stencilWritten = this._stencilWritten;
      stencilWritten.clear();
      const bangsPart = this.partMap.get("hair_bangs");
      let bangsDeformed = false;
      const rigHints = model.rig || {};
      const bangsShadowAlpha = Number(rigHints.bangs_shadow?.alpha ?? 0.14);
      const bangsShadowOffY = Number(rigHints.bangs_shadow?.offset_y ?? 7);
      const browOverAlpha = Number(rigHints.brow_over_bangs_alpha ?? 0.68);
      const lashOverAlpha = Number(rigHints.lash_over_bangs_alpha ?? 0.28);

      for (const part of this.parts) {
        const role = part.role;
        const isL = role.includes("_L") || part.id.includes("_L");
        const eyeOpen = isL ? p.eyeLOpen : p.eyeROpen;

        let alpha = 1.0;
        if (role === "eye_L_closed" || role === "eye_R_closed") {
          alpha = 1 - smoothstep(0.08, 0.34, eyeOpen);
        } else if (role.startsWith("eye_")) {
          alpha = smoothstep(0.10, 0.30, eyeOpen);
        } else if (role === "mouth_closed") {
          alpha = closedMouthAlpha;
        } else if (role === "mouth_pout") {
          alpha = poutWeight;
        } else if (role === "mouth_cavity" || role === "mouth_lip_open" || role === "mouth_teeth" || role === "mouth_tongue") {
          alpha = effOpenWeight;
          if (role === "mouth_teeth") alpha *= clamp(1 - p.mouthPucker * 0.6 - p.mouthFunnel * 0.3, 0.2, 1);
        }
        if (alpha <= 0.005) continue;

        if (!(part === bangsPart && bangsDeformed)) {
          deformPart(part);
          if (part === bangsPart) bangsDeformed = true;
        }

        const writeRef = stencilRefFor[part.id];
        if (writeRef) {
          gl.enable(gl.STENCIL_TEST);
          gl.stencilMask(0xff);
          gl.stencilFunc(gl.ALWAYS, writeRef, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          gl.colorMask(false, false, false, false);
          drawMesh(part, { opacity: 1, mode: 2 });
          gl.colorMask(true, true, true, true);
          gl.disable(gl.STENCIL_TEST);
          stencilWritten.add(part.id);
        }

        const clipRef = part.clipBy ? stencilRefFor[part.clipBy] : 0;
        if (clipRef && stencilWritten.has(part.clipBy)) {
          gl.enable(gl.STENCIL_TEST);
          gl.stencilMask(0x00);
          gl.stencilFunc(gl.EQUAL, clipRef, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        } else {
          gl.disable(gl.STENCIL_TEST);
        }

        const isFace = role === "face_base";
        drawMesh(part, {
          opacity: alpha,
          mode: 0,
          blush: isFace ? p.cheekBlush : 0,
          faceShade: isFace ? 1 : 0,
        });
        gl.disable(gl.STENCIL_TEST);

        // Dynamic anime bangs cast shadow right after face_base (clipped to face stencil).
        // Deform bangsPart once and shift via u_offset uniform to avoid redundant CPU deform + GPU upload.
        if (isFace && bangsPart && bangsShadowAlpha > 0.005 && stencilWritten.has("face_base")) {
          if (!bangsDeformed) {
            deformPart(bangsPart);
            bangsDeformed = true;
          }
          const sDx = axNorm * 4.5;
          const sDy = bangsShadowOffY - ayNorm * 3.0;
          gl.uniform2f(
            this.locs.u_offset,
            offsetX + (flipX ? -sDx : sDx) * baseScale,
            offsetY + sDy * baseScale,
          );
          gl.enable(gl.STENCIL_TEST);
          gl.stencilMask(0x00);
          gl.stencilFunc(gl.EQUAL, stencilRefFor.face_base, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
          drawMesh(bangsPart, { opacity: bangsShadowAlpha, mode: 3 });
          gl.disable(gl.STENCIL_TEST);
          gl.uniform2f(this.locs.u_offset, offsetX, offsetY);
        }
      }

      // Authentic anime rendering pass: translucent brows & upper lashes over bangs
      if (bangsPart) {
        for (const id of ["brow_R", "brow_L"]) {
          const bp = this.partMap.get(id);
          if (bp && browOverAlpha > 0.01) {
            drawMesh(bp, { opacity: browOverAlpha, mode: 0 });
          }
        }
        for (const id of ["eye_R_lashes_upper", "eye_L_lashes_upper"]) {
          const lp = this.partMap.get(id);
          const open = id.includes("_L") ? p.eyeLOpen : p.eyeROpen;
          const a = smoothstep(0.10, 0.30, open) * lashOverAlpha;
          if (lp && a > 0.01) {
            drawMesh(lp, { opacity: a, mode: 0 });
          }
        }
      }

      gl.bindVertexArray(null);
      return true;
    }
  }

  // Shared procedural facial expression overlay (Shy blush + hatch lines, Sad gloom + tear sheen,
  // Angry glare shadows + temple mark) used consistently by both WebGL2 and Canvas2D renderers.
  function drawProceduralExpressionOverlay(
    ctx,
    { head, eyeBoxes, shy = 0, angry = 0, sad = 0, blushAlpha = 0, drawBlushGlow = true, drawEyeGlare = true },
  ) {
    if (sad > 0.04) {
      const topY = head.cy - head.ry * 0.74;
      const botY = Math.max(...eyeBoxes.map(e => e.y + e.h * 0.42));
      const lg = ctx.createLinearGradient?.(head.cx, topY, head.cx, botY);
      if (lg) {
        lg.addColorStop(0, `rgba(54, 72, 134, ${(sad * 0.34).toFixed(3)})`);
        lg.addColorStop(0.7, `rgba(68, 86, 148, ${(sad * 0.16).toFixed(3)})`);
        lg.addColorStop(1, "rgba(68, 86, 148, 0)");
        ctx.save();
        ctx.fillStyle = lg;
        ctx.beginPath();
        ctx.ellipse(head.cx, (topY + botY) * 0.5, head.rx * 0.92, Math.max(20, (botY - topY) * 0.58), 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      for (const e of eyeBoxes) {
        const tearY = e.y + e.h * 0.34;
        const rx = Math.max(8, e.w * 0.35);
        const ry = Math.max(4, e.h * 0.125);
        ctx.save();
        ctx.translate(e.x, tearY);
        ctx.scale(1, ry / rx);
        const tg = ctx.createRadialGradient?.(0, 0, rx * 0.1, 0, 0, rx);
        if (tg) {
          tg.addColorStop(0, `rgba(225, 246, 255, ${(sad * 0.86).toFixed(3)})`);
          tg.addColorStop(0.65, `rgba(170, 220, 255, ${(sad * 0.44).toFixed(3)})`);
          tg.addColorStop(1, "rgba(170, 220, 255, 0)");
          ctx.fillStyle = tg;
          ctx.beginPath();
          ctx.arc(0, 0, rx, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
        ctx.save();
        ctx.fillStyle = `rgba(242, 252, 255, ${(sad * 0.92).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(e.x + e.side * e.w * 0.23, e.y + e.h * 0.36, Math.max(2.2, e.w * 0.048), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    if (angry > 0.04) {
      if (drawEyeGlare) {
        for (const e of eyeBoxes) {
          ctx.save();
          ctx.translate(e.x, e.y - e.h * 0.22);
          ctx.rotate(e.side * -0.24 * angry);
          const sw = e.w * 0.58;
          const sh = Math.max(6, e.h * 0.24);
          const ag = ctx.createLinearGradient?.(0, -sh, 0, sh);
          if (ag) {
            ag.addColorStop(0, `rgba(46, 22, 30, ${(angry * 0.48).toFixed(3)})`);
            ag.addColorStop(1, "rgba(46, 22, 30, 0)");
            ctx.fillStyle = ag;
            ctx.beginPath();
            ctx.ellipse(0, 0, sw, sh, 0, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }
      }
      const mx = head.cx + head.rx * 0.56;
      const my = Math.min(...eyeBoxes.map(e => e.y - e.h * 0.75));
      const r = Math.max(7, head.rx * 0.098);
      ctx.save();
      ctx.translate(mx, my);
      ctx.strokeStyle = `rgba(222, 46, 62, ${(angry * 0.84).toFixed(3)})`;
      ctx.lineWidth = Math.max(2.2, r * 0.22);
      ctx.lineCap = "round";
      for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        ctx.beginPath();
        ctx.moveTo(sx * r * 0.35, sy * r);
        ctx.quadraticCurveTo(sx * r * 0.35, sy * r * 0.35, sx * r, sy * r * 0.35);
        ctx.stroke();
      }
      ctx.restore();
    }

    if ((drawBlushGlow && blushAlpha > 0.04) || shy > 0.12) {
      for (const e of eyeBoxes) {
        const cx = e.x + e.side * e.w * 0.16;
        const cy = e.y + e.h * (drawBlushGlow ? 0.64 : 0.72);
        const rx = Math.max(15, e.w * 0.45);
        const ry = Math.max(8, e.h * 0.25);
        if (drawBlushGlow && blushAlpha > 0.04) {
          ctx.save();
          ctx.translate(cx, cy);
          ctx.scale(1, ry / rx);
          const g = ctx.createRadialGradient?.(0, 0, rx * 0.08, 0, 0, rx);
          if (g) {
            g.addColorStop(0, `rgba(255, 92, 126, ${blushAlpha.toFixed(3)})`);
            g.addColorStop(0.6, `rgba(255, 110, 140, ${(blushAlpha * 0.55).toFixed(3)})`);
            g.addColorStop(1, "rgba(255, 110, 140, 0)");
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(0, 0, rx, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }
        if (shy > 0.12) {
          ctx.save();
          ctx.strokeStyle = `rgba(235, 66, 107, ${(shy * 0.64).toFixed(3)})`;
          ctx.lineWidth = Math.max(1.8, rx * 0.055);
          ctx.lineCap = "round";
          const step = rx * 0.34;
          const lh = ry * 0.59;
          for (const k of [-1, 0, 1]) {
            const lx = cx + k * step;
            ctx.beginPath();
            ctx.moveTo(lx + lh * 0.35, cy - lh * 0.5);
            ctx.lineTo(lx - lh * 0.35, cy + lh * 0.5);
            ctx.stroke();
          }
          ctx.restore();
        }
      }
    }
  }

  function resolveEyeBoxes(eyeA, eyeB, head) {
    if (eyeA && eyeB) {
      return [eyeA, eyeB].map(e => {
        const cx = e.x + e.w * 0.5;
        return { x: cx, y: e.y + e.h * 0.5, w: e.w, h: e.h, side: cx < head.cx ? -1 : 1 };
      });
    }
    const ew = Math.max(24, head.rx * 0.42);
    const eh = Math.max(18, head.ry * 0.24);
    return [
      { x: head.cx - head.rx * 0.36, y: head.cy + head.ry * 0.04, w: ew, h: eh, side: -1 },
      { x: head.cx + head.rx * 0.36, y: head.cy + head.ry * 0.04, w: ew, h: eh, side: 1 },
    ];
  }

  function fitMinCanvasSize(width, height, minShortSide) {
    const safeW = Math.max(1, Number(width) || 1);
    const safeH = Math.max(1, Number(height) || 1);
    const minDim = Math.min(safeW, safeH);
    const upscale = minDim < minShortSide ? (minShortSide / minDim) : 1;
    return {
      w: Math.max(1, Math.round(safeW * upscale)),
      h: Math.max(1, Math.round(safeH * upscale)),
    };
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
      this.glRenderer = null;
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
        this.exprByName = new Map();
        this.expressionOrders = new Map();
        for (const layer of puppet.model.layers || []) {
          if (layer.role && !layer.expression) this.byRole.set(layer.role, layer);
          if (layer.role === "expr" && layer.expression) this.exprByName.set(layer.expression, layer);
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
      const liveW = this.canvas.clientWidth || 0;
      const liveH = this.canvas.clientHeight || 0;
      if (liveW > 0 && liveH > 0) {
        this._cssW = liveW;
        this._cssH = liveH;
      }
      const cw = liveW || this._cssW || 240;
      const ch = liveH || this._cssH || 240;
      const { w, h } = fitMinCanvasSize(cw * dpr, ch * dpr, 120);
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

      // Next-Gen WebGL2 Bézier ArtMesh + Stencil path (graceful Canvas2D fallback if WebGL2 unavailable)
      if (isMeshPuppet(this.puppet)) {
        if (this.glRenderer === null) {
          this.glRenderer = new MeshWebGLRenderer();
        }
        const offsetX = (w - drawW) * 0.5;
        const offsetY = topPad - p.moveY * ch * baseScale;
        if (this.glRenderer.available && this.glRenderer.render(this.puppet, rigState, {
          w, h, offsetX, offsetY, baseScale, flipX: this.flipX,
        })) {
          ctx.drawImage(this.glRenderer.canvas, 0, 0, w, h);
          const { angry: glAngry = 0, sad: glSad = 0, shy: glShy = 0 } = rigState.expressions || {};
          if (glAngry > 0.04 || glSad > 0.04 || glShy > 0.12) {
            const eyeBoxes = resolveEyeBoxes(
              this.glRenderer.partMap.get("eye_R_sclera"),
              this.glRenderer.partMap.get("eye_L_sclera"),
              head,
            );
            ctx.save();
            if (this.flipX) { ctx.translate(w, 0); ctx.scale(-1, 1); }
            ctx.translate(offsetX, offsetY);
            ctx.scale(baseScale, baseScale);
            ctx.translate(head.cx, neckY);
            ctx.rotate(radZ * 0.85);
            ctx.translate(clamp(p.angleX / 30, -1, 1) * head.rx * 0.24, -clamp(p.angleY / 30, -1, 1) * head.ry * 0.24);
            ctx.translate(-head.cx, -neckY);
            drawProceduralExpressionOverlay(ctx, {
              head, eyeBoxes, shy: glShy, angry: glAngry, sad: glSad,
              drawBlushGlow: false, drawEyeGlare: false,
            });
            ctx.restore();
          }
          return;
        }
        this._renderMeshFallback2D(ctx, rigState, {
          w, h, cw, ch, head, neckY, chest, isChibi, drawW, topPad, baseScale,
        });
        return;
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
      const procShy = expressionFiles.has("shy") ? 0 : clamp(rigState.expressions.shy || 0, 0, 1);
      const procAngry = expressionFiles.has("angry") ? 0 : clamp(rigState.expressions.angry || 0, 0, 1);
      const procSad = expressionFiles.has("sad") ? 0 : clamp(rigState.expressions.sad || 0, 0, 1);
      let drawBrowsPass = null;
      let proceduralOverlayDrawn = false;

      const drawProceduralFaceOverlay = () => {
        if (proceduralOverlayDrawn) return;
        proceduralOverlayDrawn = true;
        const blushStrength = (expressionFiles.has("shy") || activeExpr === "shy") ? 0 : Math.max(procShy, p.cheekBlush * 0.65);
        if (blushStrength <= 0.06 && procAngry <= 0.04 && procSad <= 0.04) return;
        const eyeBoxes = resolveEyeBoxes(byRole.get("eye_L"), byRole.get("eye_R"), head);
        const blushAlpha = blushStrength > 0.06 ? clamp(procShy * 0.56 + (1 - procShy) * p.cheekBlush * 0.34, 0, 0.62) : 0;
        drawHeadTransformed(0.02, () => {
          drawProceduralExpressionOverlay(ctx, {
            head, eyeBoxes, shy: procShy, angry: procAngry, sad: procSad,
            blushAlpha, drawBlushGlow: true, drawEyeGlare: true,
          });
        });
      };

      const resolveMouthFrame = (layer, visemeName) => {
        const visemes = Array.isArray(layer.visemes) ? layer.visemes : ["closed", "half", "open", "round", "wide"];
        const frames = Array.isArray(layer.frames) && layer.frames.length ? layer.frames : [layer.texture];
        let idx = visemes.indexOf(visemeName);
        if (idx < 0 || idx >= frames.length) {
          // A quality-filtered rig may have only a round or wide speech pose.
          if (visemeName !== "closed") {
            for (const candidate of ["open", "half", "round", "wide"]) {
              idx = visemes.indexOf(candidate);
              if (idx >= 0 && idx < frames.length) break;
            }
          }
          if (idx < 0 || idx >= frames.length) idx = 0;
        }
        return textures.get(frames[idx]) || textures.get(layer.texture);
      };

      const drawMouthLayer = (layer) => {
        const img = resolveMouthFrame(layer, rigState.mouthViseme);
        if (!img) return;
        const blend = Number.isFinite(rigState.mouthBlend) ? clamp(rigState.mouthBlend, 0, 1) : 1;
        const prevImg = (blend < 0.99 && rigState.prevMouthViseme && rigState.prevMouthViseme !== rigState.mouthViseme)
          ? resolveMouthFrame(layer, rigState.prevMouthViseme)
          : null;
        const depth = Number(layer.depth || 0);
        // Smooth cross-fade between visemes + subtle upper-lip-anchored syllable micro-stretch
        drawHeadTransformed(depth + 0.02, () => {
          const pivX = Array.isArray(layer.pivot) ? layer.pivot[0] : (layer.x + layer.w * 0.5);
          const pivY = Array.isArray(layer.pivot) ? layer.pivot[1] : (layer.y + layer.h * 0.34);
          if (rigState.mouthViseme === "closed" && (procAngry > 0.08 || procSad > 0.08 || procShy > 0.08)) {
            const sx = 1 - 0.10 * procShy - 0.08 * procAngry - 0.09 * procSad;
            const sy = 1 - 0.14 * procAngry;
            ctx.translate(pivX, pivY);
            ctx.scale(sx, sy);
            ctx.translate(-pivX, -pivY);
          } else if (rigState.mouthViseme !== "closed" && rigState.motion > 0.2) {
            const anchor = rigState.mouthViseme === "half" ? 0.30 : 0.62;
            const sy = clamp(1 + (p.mouthOpen - anchor) * 0.12, 0.93, 1.09);
            if (Math.abs(sy - 1) > 0.004) {
              ctx.translate(pivX, pivY);
              ctx.scale(1, sy);
              ctx.translate(-pivX, -pivY);
            }
          }
          if (prevImg && prevImg !== img) {
            ctx.drawImage(prevImg, layer.x, layer.y, layer.w, layer.h);
            ctx.save();
            ctx.globalAlpha = smoothstep(0, 1, blend);
            ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
            ctx.restore();
          } else {
            ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
          }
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
          if (group === "hair_front") drawProceduralFaceOverlay();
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
          // Anime translucent brows-over-bangs pass when procedural angry/sad/shy moves the brows
          if (group === "hair_front" && drawBrowsPass) {
            const overA = clamp(Math.max(procAngry, procSad, procShy * 0.5) * 0.72, 0, 0.72);
            if (overA > 0.03) drawBrowsPass(overA);
          }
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
          const exprCandidate = activeExpr ? this.exprByName?.get(activeExpr) : null;
          const activeExprLayer = (exprCandidate && textures.has(exprCandidate.texture)) ? exprCandidate : null;
          const exprReplacesBrows = Boolean(
            activeExprLayer && (
              activeExprLayer.covers_brows ||
              (activeExpr === "surprised" && Number.isFinite(activeExprLayer.y) && activeExprLayer.y <= layer.y + 4)
            )
          );
          const browAlpha = exprReplacesBrows ? clamp(1 - activeExprAlpha, 0, 1) : 1;
          if (browAlpha <= 0.02) continue;
          const split = clamp(layer.split_x, layer.x, layer.x + layer.w);
          const damp = exprReplacesBrows ? browAlpha : (1 - activeExprAlpha);
          const procBoost = Math.max(procAngry, procSad, procShy);
          const travel = head.ry * (0.055 + 0.03 * procBoost) * damp;
          const angleGain = (0.24 + 0.16 * procBoost) * damp;
          const renderSplitBrows = (alphaMult = 1) => {
            const effAlpha = browAlpha * alphaMult;
            if (effAlpha <= 0.02) return;
            const drawBrow = (x, width, lift, angle, sign) => {
              if (width <= 0) return;
              drawHeadTransformed(depth, () => {
                const cx = x + width * 0.5;
                const midY = layer.y + layer.h * 0.5;
                const shiftY = -lift * travel;
                if (effAlpha < 0.999) ctx.globalAlpha = effAlpha;
                ctx.translate(cx, midY + shiftY);
                if (Math.abs(angle * angleGain) > 0.002) ctx.rotate(angle * angleGain * sign);
                ctx.translate(-cx, -midY);
                ctx.beginPath();
                ctx.rect(x, layer.y, width, layer.h);
                ctx.clip();
                ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
              });
            };
            drawBrow(layer.x, split - layer.x, p.browLY, p.browLAngle, -1);
            drawBrow(split, layer.x + layer.w - split, p.browRY, p.browRAngle, 1);
          };
          drawBrowsPass = renderSplitBrows;
          renderSplitBrows(1);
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
      drawProceduralFaceOverlay();
      if (deferredMouthLayer) {
        drawMouthLayer(deferredMouthLayer);
        deferredMouthLayer = null;
      }

      ctx.restore();
    }

    _renderMeshFallback2D(ctx, rigState, frame) {
      const { w, cw, ch, head, neckY, chest, isChibi, drawW, topPad, baseScale } = frame;
      const { model, textures } = this.puppet;
      const p = rigState.params;
      const radX = (p.angleX * Math.PI) / 180;
      const radY = (p.angleY * Math.PI) / 180;
      const radZ = (p.angleZ * Math.PI) / 180;
      const bodyRadZ = (p.bodyZ * Math.PI) / 180;
      const openAmt = clamp(p.mouthOpen, 0, 1);
      const poutW = clamp((p.mouthFunnel * 0.65 + p.mouthPucker * 0.75) * smoothstep(0.08, 0.32, openAmt), 0, 1);
      const closedMouthA = 1 - smoothstep(0.05, 0.20, openAmt);
      const openMouthA = smoothstep(0.06, 0.22, openAmt) * (1 - poutW * 0.7);

      ctx.save();
      if (this.flipX) {
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
      }
      ctx.translate((w - drawW) * 0.5, topPad - p.moveY * ch * baseScale);
      ctx.scale(baseScale, baseScale);

      const leanScale = 1 + rigState.lean * rigState.motion * (isChibi ? 0.022 : 0.038);
      ctx.translate(chest.cx, chest.cy);
      ctx.scale(leanScale, leanScale);
      ctx.translate(-chest.cx, -chest.cy);
      ctx.translate(cw * 0.5 + p.bodyX * cw * 0.0035, ch * 0.98);
      ctx.rotate(bodyRadZ * 0.72);
      ctx.translate(-cw * 0.5, -ch * 0.98);

      const drawHead = (pxScale, pyScale, fn) => {
        ctx.save();
        ctx.translate(head.cx, neckY);
        ctx.rotate(radZ * 0.82);
        ctx.translate(Math.sin(radX) * head.rx * 0.2 * pxScale, -Math.sin(radY) * head.ry * 0.24 * pyScale);
        ctx.translate(-head.cx, -neckY);
        fn();
        ctx.restore();
      };

      for (const layer of model.layers || []) {
        const img = textures.get(layer.texture);
        if (!img) continue;
        const role = layer.role || layer.id || "";
        const isL = role.includes("_L") || (layer.id || "").includes("_L");
        const eyeOpen = isL ? p.eyeLOpen : p.eyeROpen;

        if (role === "body_inner" || role === "neck_shadow") {
          const lift = (p.breath - 0.5) * -3.5;
          ctx.drawImage(img, layer.x, layer.y + lift, layer.w, layer.h);
          continue;
        }
        if (role === "eye_L_closed" || role === "eye_R_closed") {
          const a = 1 - smoothstep(0.08, 0.34, eyeOpen);
          if (a <= 0.01) continue;
          drawHead(0.8, 0.76, () => { ctx.save(); ctx.globalAlpha = a; ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h); ctx.restore(); });
          continue;
        }
        if (role.startsWith("eye_")) {
          const a = smoothstep(0.10, 0.30, eyeOpen);
          if (a <= 0.01) continue;
          const dx = (role.includes("iris") || role.includes("highlight")) ? p.eyeBallX * 10 : 0;
          const dy = (role.includes("iris") || role.includes("highlight")) ? -p.eyeBallY * 6 : 0;
          drawHead(0.78, 0.74, () => { ctx.save(); ctx.globalAlpha = a; ctx.drawImage(img, layer.x + dx, layer.y + dy, layer.w, layer.h); ctx.restore(); });
          continue;
        }
        if (role === "mouth_closed") {
          if (closedMouthA <= 0.01) continue;
          drawHead(0.84, 0.76, () => { ctx.save(); ctx.globalAlpha = closedMouthA; ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h); ctx.restore(); });
          continue;
        }
        if (role === "mouth_pout") {
          if (poutW <= 0.01) continue;
          drawHead(0.84, 0.76, () => { ctx.save(); ctx.globalAlpha = poutW; ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h); ctx.restore(); });
          continue;
        }
        if (role.startsWith("mouth_")) {
          if (openMouthA <= 0.01) continue;
          drawHead(0.84, 0.76, () => { ctx.save(); ctx.globalAlpha = openMouthA; ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h); ctx.restore(); });
          continue;
        }
        if (role === "brow_L" || role === "brow_R") {
          const lift = (isL ? p.browLY : p.browRY) * head.ry * 0.055;
          const ang = (isL ? p.browLAngle : p.browRAngle) * 0.22 * (isL ? -1 : 1);
          drawHead(0.82, 0.78, () => {
            const cx = layer.x + layer.w * 0.5, cy = layer.y + layer.h * 0.5 - lift;
            ctx.translate(cx, cy);
            ctx.rotate(ang);
            ctx.drawImage(img, -layer.w * 0.5, -layer.h * 0.5, layer.w, layer.h);
          });
          continue;
        }
        const px = role === "nose" ? 1.24 : role === "back_hair" ? -0.32 : role === "hair_bangs" ? 0.92 : 0.72;
        drawHead(px, 0.72, () => {
          if (role === "back_hair" || role === "hair_side_L" || role === "hair_side_R") {
            const sway = role === "back_hair" ? p.hairBack2 * 0.045 : p.hairSide2 * 0.032;
            ctx.translate(0, layer.y);
            ctx.transform(1, 0, clamp(sway, -0.07, 0.07), 1, 0, 0);
            ctx.translate(0, -layer.y);
          }
          ctx.drawImage(img, layer.x, layer.y, layer.w, layer.h);
        });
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
      const pos = Math.max(0, sec * tr.fps);
      const idx = Math.floor(pos);
      const frac = pos - idx;
      // Consume each cue once, including skipped frames, without replaying a seek gap.
      let textA = "", textB = "";
      const start = idx < lastWordFrame || idx - lastWordFrame > tr.fps * 0.25 ? idx : lastWordFrame + 1;
      for (let i = start; i <= idx; i++) {
        const pair = wordFrames.get(i);
        if (pair) { textA += pair.a; textB += pair.b; }
      }
      lastWordFrame = idx;
      const sampleArr = (arr) => {
        if (idx >= arr.length) return 0;
        const v0 = arr[idx];
        const v1 = idx + 1 < arr.length ? arr[idx + 1] : v0;
        return lerp(v0, v1, frac);
      };
      const maArr = tr.host_a?.mouth || [];
      const vaArr = tr.host_a?.vowel || [];
      const mbArr = tr.host_b?.mouth || [];
      const vbArr = tr.host_b?.vowel || [];
      return {
        a: { mouthOpen: sampleArr(maArr), vowel: sampleArr(vaArr), textDelta: textA },
        b: { mouthOpen: sampleArr(mbArr), vowel: sampleArr(vbArr), textDelta: textB },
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
      const fNext = lo + 1 < buf.length ? buf[lo + 1] : f;
      const span = fNext.t - f.t;
      const frac = span > 1e-4 ? clamp((targetT - f.t) / span, 0, 1) : 0;
      let textA = "", textB = "";
      for (let i = Math.max(0, lo - 6); i <= lo; i++) {
        textA += buf[i].ta;
        textB += buf[i].tb;
        buf[i].ta = "";
        buf[i].tb = "";
      }
      return {
        a: { mouthOpen: lerp(f.ma, fNext.ma, frac), vowel: lerp(f.va, fNext.va, frac), textDelta: textA },
        b: { mouthOpen: lerp(f.mb, fNext.mb, frac), vowel: lerp(f.vb, fNext.vb, frac), textDelta: textB },
      };
    }

    function startLoop(inputProvider) {
      stage._lastProvider = inputProvider;
      if (stage._raf) return;
      stage._lastPerf = performance.now();
      let lastDrawAt = 0;
      const frame = (now) => {
        stage._raf = requestAnimationFrame(frame);

        // Skip rendering if page or canvases are hidden (saves CPU/GPU on inactive tabs)
        if ((typeof document !== "undefined" && document.hidden) || (!canvasA.offsetParent && !canvasB.offsetParent)) return;

        const info = typeof stage._lastProvider === "function" ? (stage._lastProvider() || {}) : {};
        const isActive = Boolean((info.mode === "live" && info.active) || (info.mode === "offline" && info.playing));
        // Render at 60 fps during active speech for crisp interpolated lip-sync, 15 fps while idle.
        const minIntervalMs = isActive ? 15 : 66;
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

  // ---- Single-Host Interactive Audition & Live Conversation Preview ----
  function createSingleHostPreview({ canvas, small = false, apiBase = "/podcast/api", onStateChange = () => {}, onLoadState = () => {} }) {
    const renderer = new PuppetCanvasRenderer(canvas);
    const rig = new HostRigState(-1, 2.31);
    const dummyPartner = { mouthOpen: 0, vowel: 0 };

    const preview = {
      avatarId: "",
      playing: false,
      mode: "idle", // "idle" | "audio" | "demo" | "live"
      audioEl: null,
      ctx: null,
      srcNode: null,
      analyser: null,
      timeData: null,
      freqData: null,
      demoEndAt: 0,
      liveBuf: [],
      liveClockProvider: null,
      livePartnerOpen: 0,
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
        preview.analyser.fftSize = 1024;
        preview.analyser.smoothingTimeConstant = 0.25;
        preview.srcNode.connect(preview.analyser);
        preview.analyser.connect(preview.ctx.destination);
        preview.timeData = new Uint8Array(preview.analyser.fftSize);
        preview.freqData = new Uint8Array(preview.analyser.frequencyBinCount);
        preview._rmsPeak = 0.18;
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
      // Adaptive fast-attack / slow-decay loudness ceiling so quiet and loud voices both animate cleanly
      const peak = Math.max(rms, (preview._rmsPeak || 0.18) * 0.992, 0.11);
      preview._rmsPeak = Math.min(peak, 0.42);
      const ceil = Math.max(0.11, preview._rmsPeak * 1.05);
      const floor = Math.max(0.008, Math.min(0.016, ceil * 0.06));
      const mouthOpen = rms <= floor ? 0 : clamp(Math.pow((rms - floor) / Math.max(1e-4, ceil - floor), 0.72), 0, 1);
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
      if (preview.playing && preview.mode !== "live" && preview.avatarId !== id) stop();
      preview.avatarId = id;
      preview.loading = loading;
      preview.error = error;
      onLoadState(id, loading, error, renderer.puppet?.model.quality);
    });

    function clearLiveBuffer() {
      preview.liveBuf.length = 0;
    }

    function pushLiveFrame(msg) {
      if (!msg) return;
      const tEnd = Number(msg.elapsed_s || 0);
      const tickDur = 3200 / 24000;
      const tStart = Math.max(0, tEnd - tickDur);
      const env = Array.isArray(msg.env) && msg.env.length ? msg.env : [clamp((msg.rms || 0) * 6, 0, 1)];
      const vis = Array.isArray(msg.vis) && msg.vis.length ? msg.vis : [0];
      const userRms = Number(msg.user_rms || 0);
      const partnerOpen = userRms <= 0.01 ? 0 : clamp(Math.pow((userRms - 0.01) / 0.14, 0.72), 0, 1);
      const n = env.length;
      const subDur = tickDur / n;
      for (let i = 0; i < n; i++) {
        preview.liveBuf.push({
          t: tStart + i * subDur,
          m: Number(env[i] || 0),
          v: Number(vis[Math.min(i, vis.length - 1)] || 0),
          p: partnerOpen,
          txt: i === 0 ? String(msg.text || "") : "",
        });
      }
      if (preview.liveBuf.length > 320) {
        preview.liveBuf.splice(0, preview.liveBuf.length - 320);
      }
    }

    function _sampleLive(clockSec) {
      const buf = preview.liveBuf;
      if (!buf.length) {
        return {
          selfIn: { mouthOpen: 0, vowel: 0, textDelta: "" },
          partnerIn: { mouthOpen: preview.livePartnerOpen, vowel: 0 },
        };
      }
      const latestT = buf[buf.length - 1].t;
      const targetT = (Number.isFinite(clockSec) && clockSec > 0 && clockSec <= latestT + 0.35)
        ? clockSec
        : latestT;
      let lo = 0;
      let hi = buf.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (buf[mid].t <= targetT) lo = mid;
        else hi = mid - 1;
      }
      const f = buf[lo];
      const fNext = lo + 1 < buf.length ? buf[lo + 1] : f;
      const span = fNext.t - f.t;
      const frac = span > 1e-4 ? clamp((targetT - f.t) / span, 0, 1) : 0;
      let textDelta = "";
      for (let i = Math.max(0, lo - 6); i <= lo; i++) {
        if (buf[i].txt) {
          textDelta += buf[i].txt;
          buf[i].txt = "";
        }
      }
      return {
        selfIn: { mouthOpen: lerp(f.m, fNext.m, frac), vowel: lerp(f.v, fNext.v, frac), textDelta },
        partnerIn: { mouthOpen: Math.max(lerp(f.p, fNext.p, frac), preview.livePartnerOpen), vowel: 0 },
      };
    }

    function stop() {
      if (preview.audioEl) {
        try { preview.audioEl.pause(); preview.audioEl.currentTime = 0; } catch { /* ignore */ }
      }
      preview.playing = false;
      preview.mode = "idle";
      preview.demoEndAt = 0;
      preview.liveClockProvider = null;
      preview.livePartnerOpen = 0;
      clearLiveBuffer();
      onStateChange(false, "idle");
    }

    function startLive(clockProvider = null) {
      stop();
      preview.playing = true;
      preview.mode = "live";
      preview.liveClockProvider = typeof clockProvider === "function" ? clockProvider : null;
      onStateChange(true, "live");
      rig.triggerReaction("smile", 1.2, -3);
    }

    function stopLive() {
      if (preview.mode === "live") stop();
    }

    function setLivePartnerLevel(rmsVal) {
      const r = Number(rmsVal || 0);
      preview.livePartnerOpen = r <= 0.01 ? 0 : clamp(Math.pow((r - 0.01) / 0.14, 0.72), 0, 1);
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
        if ((typeof document !== "undefined" && document.hidden) || !canvas.offsetParent) return;
        const minMs = preview.playing ? 15 : 66;
        if (now - lastDrawAt < minMs) return;
        lastDrawAt = now;

        const dt = clamp((now - preview._lastPerf) / 1000, 0.001, 0.1);
        preview._lastPerf = now;
        preview._idleClock += dt;

        let selfIn = { mouthOpen: 0, vowel: 0 };
        let partnerIn = dummyPartner;
        let clockSec = preview._idleClock;
        if (preview.playing && preview.mode === "live") {
          const audioClock = preview.liveClockProvider ? preview.liveClockProvider() : 0;
          const sampled = _sampleLive(audioClock);
          selfIn = sampled.selfIn;
          partnerIn = sampled.partnerIn;
          if (Number.isFinite(audioClock) && audioClock > 0) clockSec = audioClock;
        } else if (preview.playing && preview.mode === "audio") {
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
        rig.step(dt, clockSec, selfIn, partnerIn);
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
      startLive,
      stopLive,
      pushLiveFrame,
      clearLiveBuffer,
      setLivePartnerLevel,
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
    MultiPendulumChain,
    evalBezier1D,
    evalCubicWarpDeltaInto,
    isMeshPuppet,
    detectTextReaction,
  };
})();
