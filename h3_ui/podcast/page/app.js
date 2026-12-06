"use strict";

(() => {
  const { $, h, createToast, createClient } = window.H3PageCommon;
  const api = createClient("/podcast/api");
  const { toast, guard } = createToast();

  // Sync light/dark theme cleanly with Prism Studio's global setting (parent shell, localStorage, OS preference).
  const syncTheme = () => {
    let dark = Boolean(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    try {
      const params = new URLSearchParams(window.location.search);
      const qTheme = params.get("__theme");
      if (qTheme === "dark" || qTheme === "light") {
        dark = qTheme === "dark";
      } else {
        const saved = localStorage.getItem("h3_studio_theme");
        if (saved === "dark" || saved === "light") dark = saved === "dark";
      }
      const parentDoc = window.parent && window.parent !== window ? window.parent.document : null;
      if (parentDoc) {
        const isDark = parentDoc.documentElement?.classList.contains("dark")
          || parentDoc.body?.classList.contains("dark")
          || parentDoc.documentElement?.dataset.theme === "dark";
        const isLight = parentDoc.documentElement?.classList.contains("light")
          || parentDoc.body?.classList.contains("light")
          || parentDoc.documentElement?.dataset.theme === "light";
        if (isDark) dark = true;
        else if (isLight) dark = false;
        else if (parentDoc.body) dark = parentDoc.body.classList.contains("dark");
      }
    } catch {
      /* cross-origin frame fallback */
    }
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.classList.toggle("dark", dark);
  };
  syncTheme();
  window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener?.("change", syncTheme);
  window.addEventListener("storage", (e) => {
    if (!e.key || e.key === "h3_studio_theme") syncTheme();
  });
  try {
    const parentDoc = window.parent && window.parent !== window ? window.parent.document : null;
    if (parentDoc && typeof MutationObserver !== "undefined") {
      const obs = new MutationObserver(syncTheme);
      if (parentDoc.documentElement) obs.observe(parentDoc.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });
      if (parentDoc.body) obs.observe(parentDoc.body, { attributes: true, attributeFilter: ["class", "data-theme"] });
    }
  } catch { /* ignore */ }

  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch { /* fallback below */ }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  };

  const fmtTime = (ms) => {
    const s = Math.max(0, Number(ms || 0) / 1000);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(2)}`;
  };

  const fmtPan = (v) => {
    const n = Math.round(Number(v || 0) * 100);
    if (n === 0) return "Center";
    return n < 0 ? `L${Math.abs(n)}%` : `R${n}%`;
  };

  const state = {
    boot: null,
    projects: [],
    project: null,
    timeline: null,
    exports: {},
    vram: null,
    step: "script",
    lastEpisodeStep: "script",
    plannerOpen: true,
    sceneIdx: 0,
    hostSlot: "host_a",
    speakerPath: "preset",
    presetGroup: "All",
    selectedWordId: "",
    selectedCueIdx: 0,
    subView: "live",
    showJson: false,
    activeRun: null,
    pollTimer: null,
  };

  // --- Locked 3-Bus WebAudio Engine ---
  const mixer = {
    ctx: null,
    buffers: { a: null, b: null, sfx: null },
    sources: { a: null, b: null, sfx: null },
    gains: { a: null, b: null, sfx: null },
    panners: { a: null, b: null, sfx: null },
    vol: { a: 0.95, b: 0.95, sfx: 1.0 },
    pan: { a: -0.2, b: 0.2, sfx: 0.0 },
    mute: { a: false, b: false, sfx: false },
    solo: { a: false, b: false, sfx: false },
    playing: false,
    startCtxTime: 0,
    offsetSec: 0,
    durationSec: 0,
    loadedKey: "",
    raf: 0,
  };

  function applyBusRouting() {
    const anySolo = mixer.solo.a || mixer.solo.b || mixer.solo.sfx;
    for (const k of ["a", "b", "sfx"]) {
      const silenced = mixer.mute[k] || (anySolo && !mixer.solo[k]);
      if (mixer.gains[k]) {
        mixer.gains[k].gain.value = silenced ? 0 : mixer.vol[k];
      }
      if (mixer.panners[k]) {
        mixer.panners[k].pan.value = mixer.pan[k];
      }
      const row = $(`bus-row-${k}`);
      if (row) row.classList.toggle("is-silenced", silenced);
      document.querySelectorAll(`[data-bus="${k}"][data-ctl="mute"]`).forEach((b) => b.setAttribute("aria-pressed", String(mixer.mute[k])));
      document.querySelectorAll(`[data-bus="${k}"][data-ctl="solo"]`).forEach((b) => b.setAttribute("aria-pressed", String(mixer.solo[k])));
    }
  }

  function stopMixer(resetOffset = false) {
    for (const k of ["a", "b", "sfx"]) {
      if (mixer.sources[k]) {
        try { mixer.sources[k].stop(); } catch { /* ended */ }
        mixer.sources[k].disconnect();
        mixer.sources[k] = null;
      }
    }
    if (mixer.playing && mixer.ctx) {
      mixer.offsetSec = Math.min(mixer.durationSec, mixer.offsetSec + (mixer.ctx.currentTime - mixer.startCtxTime));
    }
    if (resetOffset) mixer.offsetSec = 0;
    mixer.playing = false;
    cancelAnimationFrame(mixer.raf);
    $("btn-mix-play").textContent = "▶";
  }

  async function ensureMixerBuffers() {
    if (!state.project) return false;
    const key = `${state.project.project_id}:${state.project.updated_at}`;
    if (!state.exports.track_1_host_a || !state.exports.track_2_host_b) {
      toast("Click 'Build 3-Bus Stems & Master' first to load locked stems.", true);
      return false;
    }
    if (mixer.loadedKey === key && mixer.buffers.a && mixer.buffers.b) return true;
    if (!mixer.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      mixer.ctx = new AudioCtx();
    }
    const id = encodeURIComponent(state.project.project_id);
    const loadOne = async (kind) => {
      const resp = await fetch(`/podcast/api/project/audio/${kind}?id=${id}&t=${Date.now()}`, { credentials: "same-origin" });
      if (!resp.ok) return null;
      return mixer.ctx.decodeAudioData(await resp.arrayBuffer());
    };
    const [ba, bb, bsfx] = await Promise.all([
      loadOne("track_1_host_a"),
      loadOne("track_2_host_b"),
      loadOne("track_3_sfx"),
    ]);
    if (!ba || !bb) {
      toast("Could not decode episode stems.", true);
      return false;
    }
    mixer.buffers = { a: ba, b: bb, sfx: bsfx };
    mixer.durationSec = Math.max(ba.duration, bb.duration, bsfx ? bsfx.duration : 0);
    mixer.loadedKey = key;
    $("mix-total").textContent = fmtTime(mixer.durationSec * 1000);
    return true;
  }

  function updateKaraokeAt(sec) {
    const ms = sec * 1000;
    $("mix-clock").textContent = fmtTime(ms);
    if (mixer.durationSec > 0) {
      $("mix-scrub").value = String(Math.round((sec / mixer.durationSec) * 1000));
    }
    const words = state.timeline?.words || [];
    for (const [role, elId] of [["host_a", "k-text-a"], ["host_b", "k-text-b"]]) {
      const spkWords = words.filter((w) => w.speaker === role);
      const activeIdx = spkWords.findIndex((w) => ms >= w.global_start_ms && ms <= w.global_end_ms + 300);
      const el = $(elId);
      if (!el) continue;
      if (activeIdx < 0) continue;
      const start = Math.max(0, activeIdx - 5);
      const windowWords = spkWords.slice(start, start + 12);
      el.replaceChildren(...windowWords.map((w, i) => {
        const isNow = ms >= w.global_start_ms && ms <= w.global_end_ms;
        return h("span", { class: isNow ? "k-hi" : "", text: (i ? " " : "") + w.word });
      }));
    }
    document.querySelectorAll("#live-transcript-box .word-chip").forEach((node) => {
      const s0 = Number(node.dataset.startMs);
      const s1 = Number(node.dataset.endMs);
      node.classList.toggle("is-active-word", ms >= s0 && ms <= s1);
    });
  }

  async function startMixerAt(offsetSec) {
    const ok = await ensureMixerBuffers();
    if (!ok) return;
    stopMixer(false);
    if (mixer.ctx.state === "suspended") await mixer.ctx.resume();
    mixer.offsetSec = Math.max(0, Math.min(mixer.durationSec, offsetSec));
    const startAt = mixer.ctx.currentTime + 0.03;
    mixer.startCtxTime = startAt;

    for (const k of ["a", "b", "sfx"]) {
      const buf = mixer.buffers[k];
      if (!buf) continue;
      const src = mixer.ctx.createBufferSource();
      src.buffer = buf;
      const gain = mixer.ctx.createGain();
      const panner = mixer.ctx.createStereoPanner();
      src.connect(gain);
      gain.connect(panner);
      panner.connect(mixer.ctx.destination);
      mixer.sources[k] = src;
      mixer.gains[k] = gain;
      mixer.panners[k] = panner;
      src.start(startAt, mixer.offsetSec);
    }
    applyBusRouting();
    mixer.playing = true;
    $("btn-mix-play").textContent = "❚❚";

    const tick = () => {
      if (!mixer.playing) return;
      const nowSec = Math.max(0, mixer.offsetSec + (mixer.ctx.currentTime - mixer.startCtxTime));
      if (nowSec >= mixer.durationSec) {
        stopMixer(true);
        updateKaraokeAt(0);
        return;
      }
      updateKaraokeAt(nowSec);
      mixer.raf = requestAnimationFrame(tick);
    };
    mixer.raf = requestAnimationFrame(tick);
  }

  // --- API & State Helpers ---

  function activeScene() {
    const scenes = state.project?.scenes || [];
    if (!scenes.length) return null;
    if (state.sceneIdx >= scenes.length) state.sceneIdx = scenes.length - 1;
    if (state.sceneIdx < 0) state.sceneIdx = 0;
    return scenes[state.sceneIdx];
  }

  function setProjectPayload(data) {
    const switched = data.project && data.project.project_id !== state.project?.project_id;
    if (switched) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $("run-pill").hidden = true;
      showRunProgress("");
      stopMixer(true);
      stopLiveSession();
      liveSim.preparing = null;
      $("live-transcript").replaceChildren();
      $("live-clock").textContent = fmtTime(0);
      const { host_a, host_b } = data.project.speakers;
      const sfx = data.project.sfx_bus;
      mixer.pan = { a: host_a.pan, b: host_b.pan, sfx: sfx.pan };
      mixer.vol = { a: 10 ** (host_a.volume_db / 20), b: 10 ** (host_b.volume_db / 20), sfx: 10 ** (sfx.gain_db / 20) };
      mixer.mute = { a: false, b: false, sfx: false };
      mixer.solo = { a: false, b: false, sfx: false };
      mixer.loadedKey = "";
    }
    if ("live_take_id" in data && (switched || !liveSim.active)) liveSim.takeId = data.live_take_id;
    if (data.projects) state.projects = data.projects;
    if (data.speakers && state.boot) state.boot.speakers = data.speakers;
    if (data.project) state.project = data.project;
    if (data.timeline) state.timeline = data.timeline;
    if (data.exports) state.exports = data.exports;
    if (data.vram) state.vram = data.vram;
    if ("script_language" in data) state.scriptLanguage = data.script_language || "en";
    if ("language_warnings" in data) state.languageWarnings = data.language_warnings || [];
    if ("active_run" in data) state.activeRun = data.active_run;
    if (state.activeRun?.active) startPollingRun(state.activeRun.id);
    renderAll();
  }

  function showRunProgress(status, logText = "", meta = "") {
    const banner = $("run-progress-banner");
    const title = $("run-progress-title");
    const metaEl = $("run-progress-meta");
    const logEl = $("run-progress-log");
    if (!banner || !title || !logEl) return;
    if (status) {
      title.textContent = String(status);
      if (metaEl) metaEl.textContent = String(meta || "");
      banner.hidden = false;
      if (logText) {
        logEl.textContent = String(logText);
        logEl.hidden = false;
        logEl.scrollTop = logEl.scrollHeight;
      } else {
        logEl.hidden = true;
      }
    } else {
      banner.hidden = true;
      logEl.textContent = "";
      logEl.hidden = true;
    }
  }

  function showRunError(message) {
    const banner = $("run-error-banner");
    const pre = $("run-error-text");
    if (!banner || !pre) return;
    if (message) {
      pre.textContent = String(message);
      banner.hidden = false;
    } else {
      pre.textContent = "";
      banner.hidden = true;
    }
  }

  function startPollingRun(runId) {
    clearInterval(state.pollTimer);
    showRunError("");
    $("run-pill").hidden = false;
    showRunProgress("Starting job…");
    state.pollTimer = setInterval(async () => {
      try {
        const res = await api.request("GET", `/runs/${encodeURIComponent(runId)}`);
        const run = res.run;
        state.activeRun = run;
        const statusText = run.status || "Working…";
        $("run-status-text").textContent = statusText;
        if (run.active) {
          showRunProgress(statusText, run.log || "", run.kind ? `stage · ${run.kind}` : "");
        } else {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("run-pill").hidden = true;
          showRunProgress("");
          if (run.error) {
            showRunError(run.error);
            toast(run.error.split("\n")[0], true);
          } else if (run.message) {
            showRunError("");
            toast(run.message);
          }
          if (state.project) {
            const fresh = await api.request("GET", `/project?id=${encodeURIComponent(state.project.project_id)}`);
            const spk = await api.request("GET", "/speakers");
            if (state.boot) state.boot.speakers = spk.speakers;
            setProjectPayload(fresh);
          }
        }
      } catch {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("run-pill").hidden = true;
        showRunProgress("");
      }
    }, 900);
  }

  function persistProject(patch = null) {
    if (!state.project) return Promise.resolve();
    $("save-state").textContent = "Saving…";
    const body = patch || {
      title: state.project.title,
      language: state.project.language,
      topic_or_draft: state.project.topic_or_draft,
      input_mode: state.project.input_mode,
      export_sample_rate: state.project.export_sample_rate,
      serving: state.project.serving,
      speakers: state.project.speakers,
      sfx_bus: state.project.sfx_bus,
      scenes: state.project.scenes,
    };
    const submitted = structuredClone(state.project);
    return api.request("PATCH", `/project?id=${encodeURIComponent(submitted.project_id)}`, body).then((data) => {
      if (state.project.project_id !== submitted.project_id) return;
      let pending = false;
      for (const key of ["title", "topic_or_draft", "input_mode", "scenes"]) {
        if (JSON.stringify(state.project[key]) !== JSON.stringify(submitted[key]) ||
            (!(key in body) && JSON.stringify(state.project[key]) !== JSON.stringify(data.project[key]))) {
          data.project[key] = state.project[key];
          pending = true;
        }
      }
      $("save-state").textContent = pending ? "Unsaved edits" : "Saved";
      setProjectPayload(data);
    });
  }

  // --- Rendering ---

  function renderTopbarAndStepper() {
    const sel = $("project-select");
    sel.replaceChildren(
      ...state.projects.map((p) =>
        h("option", { value: p.project_id, selected: state.project?.project_id === p.project_id, text: `${p.title} (${p.scene_count} sc)` }),
      ),
    );

    const v = state.vram || state.boot?.vram || {};
    const pill = $("vram-pill");
    const isWarm = v.haru_state === "warm" || v.haru_state === "starting";
    pill.classList.toggle("is-warm", isWarm);
    const vramUsage = v.total_gib ? `${v.used_gib}/${v.total_gib} GiB` : (v.cpu_only ? "CPU mode" : "Ready");
    $("vram-label").textContent = isWarm
      ? `${v.backend} · Haru Warm (${vramUsage})`
      : `${v.backend || "haru_vllm"} · ${v.haru_state || "idle"} (${vramUsage})`;
    $("vram-usage-detail").textContent = vramUsage;
    $("vram-haru-state").textContent = `${v.haru_state || "evicted"} · ~${v.estimated_haru_gib || 76.5} GiB`;

    // Serving config fields
    if (state.project?.serving) {
      const s = state.project.serving;
      $("serving-backend").value = s.backend;
      $("serving-url").value = s.endpoint_url || "";
      $("serving-port").value = String(s.port || 8098);
      $("serving-sleep").value = s.sleep_mode || "auto";
      $("serving-model").value = s.model_path || "";
    }

    // Stepper summaries
    const scenes = state.project?.scenes || [];
    const tl = state.timeline || { scenes: [], total_seconds: 0, words: [], sfx_cues: [] };
    const rendered = tl.scenes.filter((s) => s.rendered_stems).length;
    const bound = (state.project?.speakers?.host_a?.preset_id ? 1 : 0) + (state.project?.speakers?.host_b?.preset_id ? 1 : 0);

    $("step-sub-script").textContent = `${scenes.length} ch · ${fmtTime(tl.total_ms || 0)}`;
    $("step-sub-speakers").textContent = `${bound}/2 bound`;
    $("step-sub-render").textContent = `${rendered}/${scenes.length} stems`;
    $("step-sub-align").textContent = `${tl.words.length}w · ${tl.sfx_cues.length} SFX`;
    $("step-sub-mix").textContent = `${Math.round((state.project?.export_sample_rate || 32000) / 1000)} kHz`;

    const doneMap = {
      script: scenes.length > 0,
      speakers: bound === 2,
      render: scenes.length > 0 && rendered === scenes.length,
      align: (tl.words || []).length > 0,
      mix: Boolean(state.exports?.podcast_master_stereo),
    };
    const isLiveMode = state.step === "live";
    $("btn-mode-episode").classList.toggle("is-active", !isLiveMode);
    $("btn-mode-episode").setAttribute("aria-pressed", String(!isLiveMode));
    $("btn-mode-live").classList.toggle("is-active", isLiveMode);
    $("btn-mode-live").setAttribute("aria-pressed", String(isLiveMode));
    $("pipeline-stepper").classList.toggle("is-live-mode", isLiveMode);

    const plannerBtn = $("btn-toggle-planner");
    plannerBtn.hidden = state.step !== "script";
    plannerBtn.setAttribute("aria-pressed", String(state.plannerOpen));
    $("script-planner-rail").hidden = !state.plannerOpen;

    const nextMap = {
      script: ["speakers", "Next: Cast & Voices"],
      speakers: ["render", "Next: Dual-Stem Render"],
      render: ["align", "Next: Align & SFX"],
      align: ["mix", "Next: Mix & Export"],
    };
    const nextCfg = nextMap[state.step];
    const nextBtn = $("btn-step-next");
    if (nextCfg) {
      nextBtn.hidden = false;
      nextBtn.dataset.nextStep = nextCfg[0];
      $("step-next-label").textContent = nextCfg[1];
    } else {
      nextBtn.hidden = true;
    }

    document.querySelectorAll(".step").forEach((btn) => {
      const k = btn.dataset.step;
      btn.classList.toggle("is-done", Boolean(doneMap[k]) && k !== state.step);
      if (k === state.step) btn.setAttribute("aria-current", "step");
      else btn.removeAttribute("aria-current");
    });
    for (const k of ["script", "speakers", "render", "align", "mix", "live"]) {
      $(`screen-${k}`).hidden = state.step !== k;
    }
  }

  function populateLanguageSelect(sel, { includeAuto = false, includeInherit = false, projectLang = "" } = {}) {
    if (!sel) return;
    const langs = state.boot?.languages || [
      { code: "en", label: "English" },
      { code: "zh", label: "中文 (Chinese)" },
      { code: "ja", label: "日本語 (Japanese)" },
      { code: "ko", label: "한국어 (Korean)" },
      { code: "es", label: "Español (Spanish)" },
      { code: "fr", label: "Français (French)" },
      { code: "de", label: "Deutsch (German)" },
      { code: "pt", label: "Português (Portuguese)" },
      { code: "ru", label: "Русский (Russian)" },
    ];
    const opts = [];
    if (includeAuto) opts.push(h("option", { value: "auto", text: "Auto-detect" }));
    if (includeInherit) {
      const tag = projectLang && projectLang !== "auto" ? projectLang.toUpperCase() : "Auto";
      opts.push(h("option", { value: "", text: `Inherit (${tag})` }));
    }
    for (const item of langs) {
      opts.push(h("option", { value: item.code, text: item.label }));
    }
    sel.replaceChildren(...opts);
  }

  function effectiveSceneLangCode(sc) {
    const scLang = (sc?.language || "").trim().toLowerCase();
    if (scLang) return scLang;
    const pLang = (state.project?.language || "auto").trim().toLowerCase();
    if (pLang && pLang !== "auto") return pLang;
    return state.scriptLanguage || "en";
  }

  function renderStep1Script() {
    if (!state.project) return;
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [], total_ms: 0 };

    $("episode-title").value = state.project.title || "";
    $("topic-or-draft").value = state.project.topic_or_draft || "";
    const projLangSel = $("project-language");
    if (projLangSel) {
      populateLanguageSelect(projLangSel, { includeAuto: true });
      projLangSel.value = state.project.language || "auto";
    }
    document.querySelectorAll("#input-mode-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.mode === (state.project.input_mode || "topic")));
    });
    $("source-input-label").textContent = state.project.input_mode === "draft"
      ? "Full draft manuscript to organize into podcast chapters"
      : "Episode topic & background notes";

    $("stat-duration").textContent = fmtTime(tl.total_ms || 0);
    $("stat-scenes").textContent = String(scenes.length);
    $("stat-avg").textContent = scenes.length ? `${(tl.total_seconds / scenes.length).toFixed(1)}s` : "0s";

    const listEl = $("scene-list");
    listEl.replaceChildren(...scenes.map((sc, idx) => {
      const row = tl.scenes[idx] || {};
      const opener = sc.first_speaker === "host_b" ? state.project.speakers.host_b.name : state.project.speakers.host_a.name;
      return h("button", {
        type: "button",
        class: "scene-item",
        "aria-pressed": String(idx === state.sceneIdx),
        onclick: () => { state.sceneIdx = idx; renderAll(); },
      },
        h("div", { class: "row-between" },
          h("strong", { text: `${sc.scene_id} · ${sc.title}` }),
          h("span", { class: "mono small muted", text: `${((row.duration_ms || 0) / 1000).toFixed(1)}s` }),
        ),
        h("span", { class: "small muted", text: `${sc.display_script.length} turns · First: ${opener}` }),
      );
    }));

    const sc = activeScene();
    $("scene-editor-empty").hidden = Boolean(sc);
    $("scene-editor-body").hidden = !sc;
    if (!sc) return;

    const nameA = state.project.speakers.host_a.name;
    const nameB = state.project.speakers.host_b.name;
    $("edit-scene-id").textContent = sc.scene_id;
    $("edit-scene-title").value = sc.title;
    $("edit-scene-duration").value = String(sc.target_duration_s || 60);
    const scLangSel = $("edit-scene-language");
    if (scLangSel) {
      populateLanguageSelect(scLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      scLangSel.value = sc.language || "";
    }
    $("cue-label-a").textContent = nameA;
    $("cue-label-b").textContent = nameB;
    $("cue-role-a").textContent = sc.first_speaker === "host_a" ? "Opens conversation" : "Listens & responds";
    $("cue-role-b").textContent = sc.first_speaker === "host_b" ? "Opens conversation" : "Listens & responds";
    document.querySelectorAll("#first-speaker-seg button").forEach((b) => {
      const isA = b.dataset.first === "host_a";
      b.textContent = `${isA ? nameA : nameB} opens`;
      b.setAttribute("aria-pressed", String(b.dataset.first === sc.first_speaker));
    });

    $("edit-situation-a").value = sc.haru_cues?.situation_a || "";
    $("edit-situation-b").value = sc.haru_cues?.situation_b || "";

    const turnsEl = $("display-turns");
    turnsEl.replaceChildren(...sc.display_script.map((turn, tIdx) => {
      const sel = h("select", {
        "aria-label": "Turn speaker",
        onchange: (e) => { sc.display_script[tIdx].speaker = e.target.value; },
      },
        h("option", { value: "host_a", selected: turn.speaker === "host_a", text: `Host A · ${nameA}` }),
        h("option", { value: "host_b", selected: turn.speaker === "host_b", text: `Host B · ${nameB}` }),
      );
      const ta = h("textarea", {
        rows: 2,
        value: turn.text,
        oninput: (e) => { sc.display_script[tIdx].text = e.target.value; },
      });
      const del = h("button", {
        type: "button",
        class: "btn btn-xs danger-btn",
        text: "×",
        "aria-label": "Remove turn",
        onclick: () => { sc.display_script.splice(tIdx, 1); renderStep1Script(); },
      });
      return h("div", { class: "turn-card" },
        h("div", { class: "row-between" }, sel, del),
        ta,
      );
    }));

    const jsonBox = $("project-json-preview");
    jsonBox.hidden = !state.showJson;
    if (state.showJson) {
      jsonBox.textContent = JSON.stringify(state.project, null, 2);
    }
  }

  function renderLanguageWarnings() {
    const warnings = state.languageWarnings || [];
    const text = warnings.join(" ");
    for (const id of ["speakers-lang-warning", "render-lang-warning", "live-lang-warning"]) {
      const el = $(id);
      if (!el) continue;
      if (text) {
        el.textContent = `Language mismatch: ${text}`;
        el.hidden = false;
      } else {
        el.textContent = "";
        el.hidden = true;
      }
    }
  }

  function renderStep2Speakers() {
    if (!state.project) return;
    renderLanguageWarnings();
    const spks = state.project.speakers;
    const presets = state.boot?.speakers || [];
    const byKey = new Map(presets.map((p) => [p.key, p]));

    const slotsEl = $("host-slots");
    slotsEl.replaceChildren(...["host_a", "host_b"].map((role) => {
      const cfg = spks[role];
      const preset = byKey.get(cfg.preset_id);
      const isA = role === "host_a";
      const active = state.hostSlot === role;
      const hasBrief = Boolean((cfg.voice_description || "").trim() && (cfg.preview_text || "").trim());
      return h("div", { class: `host-card ${isA ? "is-a" : "is-b"} ${active ? "is-active" : ""}` },
        h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap" },
            h("span", { class: `host-avatar ${isA ? "is-a" : "is-b"}`, text: isA ? "A" : "B", "aria-hidden": "true" }),
            h("div", {},
              h("div", { class: "row-gap-sm wrap-gap" },
                h("strong", { class: isA ? "host-a-text" : "host-b-text", text: `${isA ? "Host A" : "Host B"} · ${cfg.name}` }),
                preset ? h("span", { class: "chip chip-ok mono", text: "24 kHz Ready" }) : null,
              ),
              h("div", {
                class: "mono small muted",
                text: preset
                  ? `${preset.name} (${preset.duration_s || "?"}s)`
                  : hasBrief
                    ? "No preset bound · Voice Design brief ready"
                    : "No shared preset bound yet",
              }),
            ),
          ),
          h("div", { class: "row-gap" },
            !preset && hasBrief
              ? h("button", {
                type: "button",
                class: "btn btn-small",
                text: "Voice Design",
                onclick: () => { state.hostSlot = role; state.speakerPath = "design"; renderStep2Speakers(); },
              })
              : null,
            h("button", {
              type: "button",
              class: `btn btn-small ${active ? "btn-primary" : ""}`,
              text: active ? "Editing" : "Select",
              onclick: () => { state.hostSlot = role; renderStep2Speakers(); },
            }),
          ),
        ),
        preset
          ? h("div", { class: "host-stage-bar" },
            h("audio", { controls: true, class: "audio-bar audio-bar-dark", src: `/podcast/api/speakers/audio?key=${encodeURIComponent(preset.key)}` }),
          )
          : h("span", {
            class: "small muted",
            text: hasBrief
              ? "Voice description & preview speech are pre-filled — switch to Voice Design to generate, or pick/upload a preset."
              : "Pick a shared preset, upload a 3 s–3 min clip, or synthesize a voice below.",
          }),
        h("div", { class: "row-between small muted wrap-gap" },
          h("span", { class: "mono", text: `Pan ${fmtPan(cfg.pan)} (${cfg.pan})` }),
          h("span", { text: `Backchannels: ${(cfg.backchannels || []).join(", ")}` }),
        ),
      );
    }));

    const activeCfg = spks[state.hostSlot];
    $("bind-slot-heading").textContent = `Bind Voice for ${state.hostSlot === "host_a" ? "Host A" : "Host B"} (${activeCfg.name})`;
    $("card-heading").textContent = `Haru render_card · ${state.hostSlot === "host_a" ? "Host A" : "Host B"}`;
    $("card-name").value = activeCfg.name || "";
    $("card-pan").value = String(activeCfg.pan ?? (state.hostSlot === "host_a" ? -0.2 : 0.2));
    $("card-gender").value = activeCfg.gender || "";
    $("card-style").value = activeCfg.speaking_style || "";
    $("card-backchannels").value = (activeCfg.backchannels || []).join(", ");

    // Pre-fill Voice Design form from the active host's Soundstage-style voice guidelines.
    if (document.activeElement !== $("design-spk-name")) $("design-spk-name").value = activeCfg.name || "";
    if (document.activeElement !== $("design-spk-desc")) $("design-spk-desc").value = activeCfg.voice_description || "";
    if (document.activeElement !== $("design-spk-text")) $("design-spk-text").value = activeCfg.preview_text || "";
    const langSel = $("design-spk-lang");
    if (langSel && document.activeElement !== langSel) {
      langSel.value = activeCfg.voice_language || "Auto";
    }
    const missingRoles = ["host_a", "host_b"].filter((r) => !spks[r]?.preset_id);
    const bothBtn = $("btn-design-both");
    if (bothBtn) {
      if (missingRoles.length === 2) bothBtn.textContent = "Synthesize Both Missing";
      else if (missingRoles.length === 1) bothBtn.textContent = `Synthesize Missing (${spks[missingRoles[0]].name})`;
      else bothBtn.textContent = "Regenerate Both Voices";
    }

    for (const p of ["preset", "upload", "design"]) {
      $(`path-${p}`).hidden = state.speakerPath !== p;
    }
    document.querySelectorAll("#speaker-path-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.path === state.speakerPath));
    });

    const groups = ["All", ...new Set(presets.map((p) => p.group))];
    $("preset-group-filters").replaceChildren(...groups.map((g) =>
      h("button", {
        type: "button",
        class: "btn btn-xs",
        "aria-pressed": String(state.presetGroup === g),
        text: g,
        onclick: () => { state.presetGroup = g; renderStep2Speakers(); },
      }),
    ));

    const filtered = state.presetGroup === "All" ? presets : presets.filter((p) => p.group === state.presetGroup);
    const grid = $("preset-grid");
    if (!filtered.length) {
      grid.replaceChildren(h("p", { class: "small muted", text: "No saved speaker presets yet. Upload a 3 s–3 min voice clip or generate one via Voice Design." }));
    } else {
      grid.replaceChildren(...filtered.map((p) => {
        const isBound = activeCfg.preset_id === p.key;
        return h("div", { class: `preset-card ${isBound ? "is-bound" : ""}` },
          h("div", { class: "row-between" },
            h("strong", { text: p.name }),
            h("span", { class: "mono small muted", text: p.duration_s ? `${p.duration_s}s` : p.group }),
          ),
          h("span", { class: "small muted", text: p.description || p.transcript || "Shared speaker preset" }),
          h("div", { class: "row-between" },
            h("span", {
              class: "small",
              text: `${p.group}${p.language ? ` · ${p.language.toUpperCase()}` : ""}${p.valid_for_haru ? " · Haru OK" : ""}`,
            }),
            h("button", {
              type: "button",
              class: `btn btn-xs ${isBound ? "btn-primary" : ""}`,
              text: isBound ? "Bound" : `Bind to ${state.hostSlot === "host_a" ? "Host A" : "Host B"}`,
              onclick: guard(async () => {
                state.project.speakers[state.hostSlot].preset_id = p.key;
                state.project.speakers[state.hostSlot].name = p.name;
                if (p.description) {
                  state.project.speakers[state.hostSlot].voice_description = p.description;
                  if (!state.project.speakers[state.hostSlot].speaking_style) {
                    state.project.speakers[state.hostSlot].speaking_style = p.description;
                  }
                }
                await persistProject();
                toast(`Bound "${p.name}" to ${state.hostSlot === "host_a" ? "Host A" : "Host B"}.`);
              }),
            }),
          ),
        );
      }));
    }
  }

  function renderStep3Render() {
    if (!state.project) return;
    renderLanguageWarnings();
    const modelSel = $("render-model-select");
    if (modelSel) {
      const curModel = state.project.serving?.model_path || "higurashi-ai/Haru-122B-A10B-Preview-NVFP4";
      const known = (state.boot?.haru_models || []).map((m) => m.id);
      const opts = [...(state.boot?.haru_models || [])];
      if (!known.includes(curModel)) {
        opts.unshift({ id: curModel, label: curModel });
      }
      modelSel.replaceChildren(...opts.map((m) =>
        h("option", { value: m.id, selected: m.id === curModel, text: m.label }),
      ));
    }
    const parSel = $("render-parallel-select");
    if (parSel) {
      const curPar = String(state.project.serving?.parallel_scenes || 2);
      parSel.value = curPar;
      parSel.disabled = state.project.serving?.backend !== "haru_vllm";
    }
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [] };
    const strip = $("render-scene-strip");

    strip.replaceChildren(...scenes.map((sc, idx) => {
      const row = tl.scenes[idx] || {};
      const effLang = effectiveSceneLangCode(sc).toUpperCase();
      return h("button", {
        type: "button",
        class: "strip-tile",
        "aria-pressed": String(idx === state.sceneIdx),
        onclick: () => { state.sceneIdx = idx; renderStep3Render(); },
      },
        h("div", { class: "row-between" },
          h("span", { class: "mono small", text: `${sc.scene_id} · ${effLang}` }),
          h("span", { class: "mono small muted", text: fmtTime(row.start_ms || 0) }),
        ),
        h("strong", { text: sc.title }),
        h("div", { class: "row-between small muted" },
          h("span", { class: "mono", text: `${row.frames || 0}f · ${((row.duration_ms || 0) / 1000).toFixed(2)}s` }),
          h("span", { text: row.rendered_stems ? "Stems Ready" : "Unrendered" }),
        ),
      );
    }));

    const sc = activeScene();
    const row = tl.scenes[state.sceneIdx] || {};
    if (!sc) {
      $("render-inspector-title").textContent = "No scenes planned yet";
      return;
    }
    const effLang = effectiveSceneLangCode(sc).toUpperCase();
    $("render-inspector-title").textContent = `${sc.scene_id} · ${sc.title} [${effLang}]`;
    $("render-inspector-meta").textContent = `${row.frames || 0} frames · ${(row.duration_samples || 0).toLocaleString()} smp @ 24 kHz`;
    const prevId = state.sceneIdx > 0 ? scenes[state.sceneIdx - 1].scene_id : null;
    const parCount = Number(state.project.serving?.parallel_scenes || 2);
    $("render-chain-strip").textContent = parCount > 1 && state.project.serving?.backend === "haru_vllm"
      ? `vLLM-Omni ${parCount}× parallel (${parCount * 2} duplex sessions · 0 extra VRAM) → [20 s Preset Anchor] → ${sc.scene_id} [${effLang}] → 5 PAD + 30 ms fade`
      : prevId
        ? `[20 s Shared Preset Anchor] + [3.5 s tail of ${prevId}] → ${sc.scene_id} [${effLang}] → 5 mutual PAD frames + 30 ms cosine fade`
        : `[20 s Shared Preset Anchor] (Cold start) → ${sc.scene_id} [${effLang}] → 5 mutual PAD frames + 30 ms cosine fade`;

    $("retry-duration-s").value = String(sc.target_duration_s || 60);
    const retryLangSel = $("retry-scene-language");
    if (retryLangSel) {
      populateLanguageSelect(retryLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      retryLangSel.value = sc.language || "";
    }
    $("retry-cfg").value = String(sc.guidance_scale || 1.7);
    $("retry-cfg-val").textContent = Number(sc.guidance_scale || 1.7).toFixed(2);
    $("retry-tweak").value = sc.director_tweak || "";

    const pid = encodeURIComponent(state.project.project_id);
    const sid = encodeURIComponent(sc.scene_id);
    const stamp = Date.now();
    if (row.rendered_stems) {
      $("stem-a-status").textContent = `${(row.duration_samples || 0).toLocaleString()} smp · Ready`;
      $("stem-b-status").textContent = `${(row.duration_samples || 0).toLocaleString()} smp · Ready`;
      $("audio-scene-a").src = `/podcast/api/project/audio/scene_a?id=${pid}&scene_id=${sid}&t=${stamp}`;
      $("audio-scene-b").src = `/podcast/api/project/audio/scene_b?id=${pid}&scene_id=${sid}&t=${stamp}`;
    } else {
      $("stem-a-status").textContent = "Not rendered yet";
      $("stem-b-status").textContent = "Not rendered yet";
      $("audio-scene-a").removeAttribute("src");
      $("audio-scene-b").removeAttribute("src");
    }
  }

  function renderStep4Align() {
    if (!state.project) return;
    const scenes = state.project.scenes || [];
    const tl = state.timeline || { scenes: [], words: [] };
    $("align-scene-tabs").replaceChildren(...scenes.map((sc, idx) =>
      h("button", {
        type: "button",
        class: "btn btn-xs",
        "aria-pressed": String(idx === state.sceneIdx),
        text: `${sc.scene_id} (${(sc.sfx_cues || []).length} SFX)`,
        onclick: () => { state.sceneIdx = idx; state.selectedWordId = ""; state.selectedCueIdx = 0; renderStep4Align(); },
      }),
    ));

    const sc = activeScene();
    if (!sc) return;
    const sceneWords = (tl.words || []).filter((w) => w.scene_id === sc.scene_id);
    const wordsA = sceneWords.filter((w) => w.speaker === "host_a");
    const wordsB = sceneWords.filter((w) => w.speaker === "host_b");
    if (!sceneWords.some((w) => w.id === state.selectedWordId)) {
      state.selectedWordId = sceneWords.length ? sceneWords[0].id : "";
    }

    $("align-count-a").textContent = `${wordsA.length} words`;
    $("align-count-b").textContent = `${wordsB.length} words`;

    const cueByWord = new Map((sc.sfx_cues || []).map((c) => [c.anchor_word_id, c.cue_id]));
    const renderLane = (el, list) => {
      if (!list.length) {
        el.replaceChildren(h("span", { class: "small muted", text: "No aligned words yet. Run Isolated Stem Alignment after Step 3." }));
        return;
      }
      el.replaceChildren(...list.map((w) => {
        const tag = cueByWord.get(w.id);
        return h("button", {
          type: "button",
          class: `word-chip ${state.selectedWordId === w.id ? "is-picked" : ""} ${w.overlap ? "is-ovl" : ""}`,
          onclick: () => { state.selectedWordId = w.id; renderStep4Align(); },
        },
          h("span", { text: `${w.word}${w.overlap ? " [OVL]" : ""}${tag ? ` [${tag}]` : ""}` }),
          h("span", { class: "w-ms mono", text: `${w.id} · ${w.start_ms}–${w.end_ms}ms` }),
        );
      }));
    };
    renderLane($("words-lane-a"), wordsA);
    renderLane($("words-lane-b"), wordsB);

    const row = tl.scenes[state.sceneIdx] || {};
    if (row.rendered_sfx) {
      $("audio-scene-sfx").src = `/podcast/api/project/audio/scene_sfx?id=${encodeURIComponent(state.project.project_id)}&scene_id=${encodeURIComponent(sc.scene_id)}&t=${Date.now()}`;
    } else {
      $("audio-scene-sfx").removeAttribute("src");
    }

    const cues = sc.sfx_cues || [];
    if (state.selectedCueIdx >= cues.length) state.selectedCueIdx = Math.max(0, cues.length - 1);
    const listEl = $("sfx-cue-list");
    if (!cues.length) {
      listEl.replaceChildren(h("p", { class: "small muted", text: "No Track 3 SFX cues in this scene. Pin a cue to a word or use LLM / Copy Prompt." }));
      $("sfx-cue-editor").hidden = true;
      return;
    }
    listEl.replaceChildren(...cues.map((c, idx) =>
      h("div", { class: `cue-row ${idx === state.selectedCueIdx ? "is-active" : ""} ${c.muted ? "is-muted" : ""}` },
        h("button", {
          type: "button",
          style: "flex:1;border:0;background:transparent;text-align:left;padding:0",
          onclick: () => { state.selectedCueIdx = idx; renderStep4Align(); },
        },
          h("strong", { class: "small", text: `${c.cue_id} · ${c.prompt.slice(0, 32)}` }),
          h("div", { class: "mono small muted", text: `${c.anchor_word_id || "start"} (${c.offset_ms >= 0 ? "+" : ""}${c.offset_ms}ms) · ${c.gain_db} dB` }),
        ),
        h("button", {
          type: "button",
          class: "btn btn-xs",
          "aria-pressed": String(Boolean(c.muted)),
          text: "M",
          onclick: guard(async () => {
            c.muted = !c.muted;
            await persistProject();
            await api.post(`/project/sfx/composite?id=${encodeURIComponent(state.project.project_id)}`, { scene_id: sc.scene_id });
            renderStep4Align();
          }),
        }),
      ),
    ));

    const cue = cues[state.selectedCueIdx];
    $("sfx-cue-editor").hidden = !cue;
    if (cue) {
      $("cue-edit-id").textContent = cue.cue_id;
      $("cue-edit-anchor").textContent = `Anchor: ${sc.scene_id} · ${cue.anchor_word_id || "0ms"}`;
      $("cue-edit-prompt").value = cue.prompt;
      $("cue-edit-offset").value = String(cue.offset_ms || 0);
      $("cue-edit-dur").value = String(cue.duration_s || 2.0);
      $("cue-edit-gain").value = String(cue.gain_db ?? -10.0);
      $("cue-edit-gain-val").textContent = `${Number(cue.gain_db ?? -10).toFixed(1)} dB`;
    }
  }

  async function renderStep5Mix() {
    if (!state.project) return;
    const pid = encodeURIComponent(state.project.project_id);
    const rate = state.project.export_sample_rate || 32000;
    const spkA = state.project.speakers.host_a;
    const spkB = state.project.speakers.host_b;

    $("bus-name-a").textContent = spkA.name;
    $("bus-name-b").textContent = spkB.name;
    $("k-spk-a").textContent = spkA.name;
    $("k-spk-b").textContent = spkB.name;
    $("export-rate-badge").textContent = `${Math.round(rate / 1000)} kHz WAV`;
    $("mix-total").textContent = fmtTime(state.timeline?.total_ms || 0);

    const tlScenes = state.timeline?.scenes || [];
    $("mix-chapter-markers").replaceChildren(...(state.project.scenes || []).map((sc, idx) => {
      const row = tlScenes[idx] || {};
      return h("span", { text: `${fmtTime(row.start_ms || 0)} · ${sc.scene_id} ${sc.title.slice(0, 22)}` });
    }));

    document.querySelectorAll("#export-rate-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(Number(b.dataset.rate) === rate));
    });

    for (const k of ["a", "b", "sfx"]) {
      $(`bus-pan-${k}`).value = String(mixer.pan[k]);
      $(`bus-vol-${k}`).value = String(mixer.vol[k]);
      $(`bus-pan-label-${k}`).textContent = fmtPan(mixer.pan[k]);
    }
    applyBusRouting();

    // Live clickable word stream
    const words = state.timeline?.words || [];
    const txBox = $("live-transcript-box");
    const codeBox = $("sub-code-box");
    document.querySelectorAll("#sub-view-seg button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.sub === state.subView));
    });
    if (state.subView === "live") {
      txBox.hidden = false;
      codeBox.hidden = true;
      txBox.replaceChildren(...words.slice(0, 120).map((w) =>
        h("button", {
          type: "button",
          class: `word-chip ${w.overlap ? "is-ovl" : ""}`,
          "data-start-ms": String(w.global_start_ms),
          "data-end-ms": String(w.global_end_ms),
          onclick: () => startMixerAt(w.global_start_ms / 1000),
        },
          h("span", { class: w.speaker === "host_a" ? "host-a-text" : "host-b-text", text: w.word }),
          h("span", { class: "w-ms mono", text: fmtTime(w.global_start_ms) }),
        ),
      ));
    } else {
      txBox.hidden = true;
      codeBox.hidden = false;
      try {
        const resp = await fetch(`/podcast/api/project/subtitles/${state.subView}?id=${pid}`, { credentials: "same-origin" });
        codeBox.textContent = await resp.text();
      } catch {
        codeBox.textContent = "Unable to load subtitle preview.";
      }
    }

    // Export links
    const audioLinks = [
      ["track_1_host_a.wav", "track_1_host_a", state.exports.track_1_host_a],
      ["track_2_host_b.wav", "track_2_host_b", state.exports.track_2_host_b],
      ["track_3_sfx.wav", "track_3_sfx", state.exports.track_3_sfx],
      ["podcast_master_stereo.wav", "master", state.exports.podcast_master_stereo],
    ];
    $("export-audio-links").replaceChildren(...audioLinks.map(([label, kind, ok]) =>
      ok
        ? h("a", { class: "btn btn-xs mono", href: `/podcast/api/project/audio/${kind}?id=${pid}`, download: label, text: label })
        : h("span", { class: "btn btn-xs mono muted", text: `${label} (build mix)` }),
    ));

    const subLinks = [
      ["episode.ass (\\kf)", "ass"],
      ["episode.srt", "srt"],
      ["episode.vtt", "vtt"],
      ["words_aligned.json", "json"],
    ];
    $("export-sub-links").replaceChildren(...subLinks.map(([label, fmt]) =>
      h("a", { class: "btn btn-xs mono", href: `/podcast/api/project/subtitles/${fmt}?id=${pid}`, download: true, text: label }),
    ));
    const bundle = $("btn-download-bundle");
    const ready = tlScenes.length > 0 && tlScenes.every((scene) => scene.rendered_stems);
    if (ready) bundle.href = `/podcast/api/project/export.zip?id=${pid}`;
    else bundle.removeAttribute("href");
    bundle.setAttribute("aria-disabled", String(!ready));
    bundle.textContent = ready ? "Download Production Bundle (.zip)" : "Render all chapters to download the bundle";
  }

  // --- Live Conversation Simulator (Real-Time Stereo MP3 + Runtime Hot-Pivot + Scenario Manager) ---
  const liveSim = {
    ws: null,
    active: false,
    takeId: null,
    preparing: null,
    scenarios: [],
    selectedScenarioId: "project",
    drawerOpen: false,
    audioFormat: "mp3",
    transport: "ws_mp3",
    mediaSource: null,
    sourceBuffer: null,
    objectUrl: "",
    mp3Queue: [],
    startedPlayback: false,
    ctx: null,
    gainA: null,
    gainB: null,
    nextTime: 0,
    firstSpeaker: "host_a",
    seededProjectId: "",
    lastSpeakerEl: { a: null, b: null },
    lastBubbleSpeaker: "",
    muteA: false,
    muteB: false,
    volA: 1.0,
    volB: 1.0,
  };

  function getLiveScenarioById(id) {
    return (liveSim.scenarios || []).find((s) => s.scenario_id === id) || null;
  }

  function applyLiveScenarioToConsole(sc) {
    if (!sc) return;
    liveSim.selectedScenarioId = sc.scenario_id;
    $("live-topic").value = sc.topic || "";
    $("live-background").value = sc.background || "";
    $("live-persona-a").value = sc.persona_a || "";
    $("live-persona-b").value = sc.persona_b || "";
    $("live-twist").value = sc.twist || "";
    const liveLangSel = $("live-language");
    if (liveLangSel) {
      if (!liveLangSel.options.length) {
        populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project?.language || state.scriptLanguage });
      }
      liveLangSel.value = sc.language || "";
    }
    liveSim.firstSpeaker = sc.first_speaker || "host_a";
    const cfg = Number(sc.guidance_scale || 1.7);
    $("live-cfg").value = String(cfg);
    $("live-cfg-val").textContent = cfg.toFixed(2);
    renderLiveStudio();
  }

  function renderLiveScenariosUI() {
    const scenarios = liveSim.scenarios || [];
    const sel = $("live-scenario-select");
    if (sel) {
      const curId = liveSim.selectedScenarioId || "project";
      const validCur = curId === "project" || scenarios.some((s) => s.scenario_id === curId);
      liveSim.selectedScenarioId = validCur ? curId : "project";
      sel.replaceChildren(
        h("option", { value: "project", selected: liveSim.selectedScenarioId === "project", text: "Current Project Topic & Personas" }),
        ...scenarios.map((s) =>
          h("option", {
            value: s.scenario_id,
            selected: liveSim.selectedScenarioId === s.scenario_id,
            text: `${s.language ? `[${s.language.toUpperCase()}] ` : ""}${s.name}`,
          }),
        ),
      );
      sel.value = liveSim.selectedScenarioId;
    }

    const countChip = $("live-scenario-count");
    if (countChip) countChip.textContent = String(scenarios.length);

    const llmLang = $("live-llm-lang");
    if (llmLang && !llmLang.options.length) {
      populateLanguageSelect(llmLang, { includeAuto: true });
      llmLang.value = state.project?.language || "auto";
    }

    const listEl = $("live-scenario-list");
    if (!listEl) return;
    if (!scenarios.length) {
      listEl.replaceChildren(h("p", { class: "small muted", text: "No saved scenarios yet. Save the current Director Console, click + New Blank, or generate one with the LLM on the right." }));
      return;
    }
    listEl.replaceChildren(...scenarios.map((sc) => {
      const isSelected = liveSim.selectedScenarioId === sc.scenario_id;
      const langBadge = sc.language ? sc.language.toUpperCase() : "AUTO";
      return h("div", { class: `live-scn-row ${isSelected ? "is-active" : ""}` },
        h("div", { class: "row-between wrap-gap" },
          h("div", { class: "row-gap" },
            h("span", { class: "chip mono", text: langBadge }),
            h("strong", { class: "small", text: sc.name }),
          ),
          h("div", { class: "row-gap" },
            h("button", {
              type: "button",
              class: `btn btn-xs ${isSelected ? "btn-primary" : ""}`,
              text: isSelected ? "Loaded" : "Load",
              onclick: () => {
                applyLiveScenarioToConsole(sc);
                toast(`Loaded "${sc.name}".`);
              },
            }),
            liveSim.active
              ? h("button", {
                type: "button",
                class: "btn btn-xs",
                text: "Pivot",
                onclick: () => {
                  applyLiveScenarioToConsole(sc);
                  if (liveSim.ws?.readyState === WebSocket.OPEN) {
                    liveSim.ws.send(JSON.stringify({ type: "pivot", ...currentLiveDirectionPayload() }));
                    toast(`Live pivot queued → "${sc.name}"!`);
                  }
                },
              })
              : null,
            h("button", {
              type: "button",
              class: "btn btn-xs",
              text: "Rename",
              onclick: guard(async () => {
                const nextName = prompt("Rename live scenario:", sc.name);
                if (!nextName || !nextName.trim()) return;
                const res = await api.request("PATCH", `/live/scenarios/${encodeURIComponent(sc.scenario_id)}`, {
                  name: nextName.trim(),
                });
                liveSim.scenarios = res.scenarios || [];
                renderLiveScenariosUI();
                toast(res.status || `Renamed to "${nextName.trim()}".`);
              }),
            }),
            h("button", {
              type: "button",
              class: "btn btn-xs danger-btn",
              text: "Delete",
              onclick: guard(async () => {
                if (!confirm(`Delete live scenario "${sc.name}"?`)) return;
                const res = await api.request("DELETE", `/live/scenarios/${encodeURIComponent(sc.scenario_id)}`);
                liveSim.scenarios = res.scenarios || [];
                if (liveSim.selectedScenarioId === sc.scenario_id) {
                  liveSim.selectedScenarioId = "project";
                }
                renderLiveScenariosUI();
                toast(res.status || "Deleted live scenario.");
              }),
            }),
          ),
        ),
        sc.topic ? h("div", { class: "live-scn-topic", text: sc.topic }) : null,
      );
    }));
  }

  function supportsMp3Mse() {
    return typeof MediaSource !== "undefined" && MediaSource.isTypeSupported("audio/mpeg");
  }

  function tryPlayLiveAudio() {
    const el = $("live-audio-player");
    if (!el) return;
    const p = el.play();
    if (p && typeof p.catch === "function") {
      p.catch(() => {
        el.hidden = false;
        toast("Autoplay blocked by browser — click Play on the Live audio bar to listen.");
      });
    }
  }

  function teardownLiveMp3Player() {
    const el = $("live-audio-player");
    liveSim.mp3Queue = [];
    liveSim.startedPlayback = false;
    liveSim.sourceBuffer = null;
    if (liveSim.mediaSource) {
      try {
        if (liveSim.mediaSource.readyState === "open") {
          liveSim.mediaSource.endOfStream();
        }
      } catch { /* ignore */ }
      liveSim.mediaSource = null;
    }
    if (el) {
      try { el.pause(); } catch { /* ignore */ }
      el.removeAttribute("src");
      try { el.load(); } catch { /* ignore */ }
      el.hidden = true;
    }
    if (liveSim.objectUrl) {
      try { URL.revokeObjectURL(liveSim.objectUrl); } catch { /* ignore */ }
      liveSim.objectUrl = "";
    }
  }

  function pumpLiveMp3Queue() {
    const sb = liveSim.sourceBuffer;
    const el = $("live-audio-player");
    if (!sb || !el || sb.updating) return;
    if (liveSim.mediaSource?.readyState !== "open") return;

    // Keep MSE buffer bounded on long (up to 30-min) live sessions.
    if (sb.buffered.length > 0 && el.currentTime > 30 && sb.buffered.start(0) < el.currentTime - 15) {
      try {
        sb.remove(0, el.currentTime - 15);
        return;
      } catch { /* ignore */ }
    }

    if (!liveSim.mp3Queue.length) {
      if (!liveSim.startedPlayback && sb.buffered.length > 0 && sb.buffered.end(0) >= 0.12) {
        liveSim.startedPlayback = true;
        tryPlayLiveAudio();
      }
      return;
    }

    // Coalesce queued MP3 frames into one appendBuffer call for minimal overhead.
    let total = 0;
    for (const chunk of liveSim.mp3Queue) total += chunk.byteLength;
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const chunk of liveSim.mp3Queue) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    liveSim.mp3Queue = [];

    try {
      sb.appendBuffer(merged);
    } catch (err) {
      if (err && err.name === "QuotaExceededError" && sb.buffered.length > 0 && el.currentTime > 5) {
        liveSim.mp3Queue.unshift(merged);
        try { sb.remove(0, Math.max(0, el.currentTime - 2)); } catch { /* ignore */ }
      }
    }
  }

  function initLiveMp3Mse() {
    teardownLiveMp3Player();
    const el = $("live-audio-player");
    if (!el) return;
    const ms = new MediaSource();
    liveSim.mediaSource = ms;
    liveSim.objectUrl = URL.createObjectURL(ms);
    el.src = liveSim.objectUrl;
    ms.addEventListener("sourceopen", () => {
      if (liveSim.mediaSource !== ms) return;
      try {
        const sb = ms.addSourceBuffer("audio/mpeg");
        liveSim.sourceBuffer = sb;
        sb.addEventListener("updateend", () => {
          if (!liveSim.startedPlayback && sb.buffered.length > 0 && sb.buffered.end(0) >= 0.12) {
            liveSim.startedPlayback = true;
            tryPlayLiveAudio();
          }
          pumpLiveMp3Queue();
        });
        pumpLiveMp3Queue();
      } catch {
        toast("Unable to initialize MP3 stream buffer.", true);
      }
    }, { once: true });
  }

  function sendLiveMixUpdate() {
    if (liveSim.gainA) liveSim.gainA.gain.value = liveSim.muteA ? 0 : liveSim.volA;
    if (liveSim.gainB) liveSim.gainB.gain.value = liveSim.muteB ? 0 : liveSim.volB;
    if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
      liveSim.ws.send(JSON.stringify({
        type: "mix",
        vol_a: liveSim.volA,
        vol_b: liveSim.volB,
        mute_a: liveSim.muteA,
        mute_b: liveSim.muteB,
      }));
    }
  }

  function ensureLiveAudioGraph() {
    if (!liveSim.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      liveSim.ctx = new AudioCtx({ sampleRate: 24000 });
      liveSim.gainA = liveSim.ctx.createGain();
      liveSim.gainB = liveSim.ctx.createGain();
      const panA = liveSim.ctx.createStereoPanner();
      const panB = liveSim.ctx.createStereoPanner();
      panA.pan.value = -0.2;
      panB.pan.value = 0.2;
      liveSim.gainA.connect(panA).connect(liveSim.ctx.destination);
      liveSim.gainB.connect(panB).connect(liveSim.ctx.destination);
    }
    if (liveSim.ctx.state === "suspended") {
      liveSim.ctx.resume().catch(() => {});
    }
    liveSim.gainA.gain.value = liveSim.muteA ? 0 : liveSim.volA;
    liveSim.gainB.gain.value = liveSim.muteB ? 0 : liveSim.volB;
  }

  function decodePcm16B64(b64) {
    const bin = atob(b64);
    const n = Math.floor(bin.length / 2);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let lo = bin.charCodeAt(i * 2);
      let hi = bin.charCodeAt(i * 2 + 1);
      let s = (hi << 8) | lo;
      if (s >= 0x8000) s -= 0x10000;
      out[i] = s / 32768.0;
    }
    return out;
  }

  function scheduleLivePair(b64A, b64B) {
    ensureLiveAudioGraph();
    const arrA = decodePcm16B64(b64A);
    const arrB = decodePcm16B64(b64B);
    const len = Math.max(arrA.length, arrB.length, 1);
    const sr = 24000;
    const bufA = liveSim.ctx.createBuffer(1, len, sr);
    const bufB = liveSim.ctx.createBuffer(1, len, sr);
    bufA.getChannelData(0).set(arrA);
    bufB.getChannelData(0).set(arrB);

    const now = liveSim.ctx.currentTime;
    // Keep a ~350 ms jitter buffer so hot-pivots glide smoothly without clicks.
    if (liveSim.nextTime < now + 0.04) {
      liveSim.nextTime = now + 0.35;
    }
    const srcA = liveSim.ctx.createBufferSource();
    const srcB = liveSim.ctx.createBufferSource();
    srcA.buffer = bufA;
    srcB.buffer = bufB;
    srcA.connect(liveSim.gainA);
    srcB.connect(liveSim.gainB);
    srcA.start(liveSim.nextTime);
    srcB.start(liveSim.nextTime);
    liveSim.nextTime += len / sr;
  }

  function appendLiveTranscript(role, delta) {
    if (!delta) return;
    const feed = $("live-transcript");
    if (!feed) return;
    const isA = role === "host_a";
    const name = isA ? (state.project?.speakers?.host_a?.name || "Host A") : (state.project?.speakers?.host_b?.name || "Host B");
    const slotKey = isA ? "a" : "b";
    if (liveSim.lastBubbleSpeaker === role && liveSim.lastSpeakerEl[slotKey]) {
      liveSim.lastSpeakerEl[slotKey].textContent += delta;
    } else {
      const body = h("span", { text: delta });
      const bubble = h("div", { class: `live-bubble ${isA ? "is-a" : "is-b"}` },
        h("strong", { class: `small ${isA ? "host-a-text" : "host-b-text"}`, text: name }),
        body,
      );
      feed.appendChild(bubble);
      liveSim.lastSpeakerEl[slotKey] = body;
      liveSim.lastBubbleSpeaker = role;
    }
    feed.scrollTop = feed.scrollHeight;
  }

  function appendLiveMarker(text) {
    const feed = $("live-transcript");
    if (!feed) return;
    liveSim.lastBubbleSpeaker = "";
    feed.appendChild(h("div", { class: "live-pivot-marker", text }));
    feed.scrollTop = feed.scrollHeight;
  }

  function updateLiveButtons() {
    const stepBtn = document.querySelector(".step-live");
    if (stepBtn) stepBtn.classList.toggle("is-live", liveSim.active);
    $("step-sub-live").textContent = liveSim.active ? "ON AIR" : "Real-time sim";
    $("btn-live-start").disabled = liveSim.active || Boolean(liveSim.preparing);
    $("btn-live-stop").disabled = !liveSim.active;
    $("btn-live-pivot").disabled = !liveSim.active;
    $("btn-live-save").disabled = !liveSim.takeId;
    const badge = $("live-badge");
    badge.textContent = liveSim.active ? "ON AIR · 7.5 Hz" : "Standby";
    badge.className = `chip mono ${liveSim.active ? "chip-danger" : ""}`;
  }

  function seedLiveFieldsFromProject(force = false) {
    if (!state.project) return;
    if (!force && liveSim.seededProjectId === state.project.project_id) return;
    liveSim.seededProjectId = state.project.project_id;
    const spks = state.project.speakers;
    const sc = activeScene();
    $("live-topic").value = state.project.title || "";
    $("live-background").value = sc?.haru_cues?.situation_a || state.project.topic_or_draft || "";
    $("live-persona-a").value = spks.host_a.speaking_style || "";
    $("live-persona-b").value = spks.host_b.speaking_style || "";
    $("live-twist").value = "";
    const liveLangSel = $("live-language");
    if (liveLangSel) {
      populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      liveLangSel.value = (state.project.language && state.project.language !== "auto") ? state.project.language : "";
    }
    liveSim.firstSpeaker = sc?.first_speaker || "host_a";
  }

  function renderLiveStudio() {
    if (!state.project) return;
    renderLanguageWarnings();
    seedLiveFieldsFromProject(false);
    const liveLangSel = $("live-language");
    if (liveLangSel && !liveLangSel.options.length) {
      populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
      liveLangSel.value = (state.project.language && state.project.language !== "auto") ? state.project.language : "";
    }
    const nameA = state.project.speakers.host_a.name || "Host A";
    const nameB = state.project.speakers.host_b.name || "Host B";
    $("live-name-a").textContent = `Host A · ${nameA}`;
    $("live-name-b").textContent = `Host B · ${nameB}`;
    $("live-persona-label-a").textContent = nameA;
    $("live-persona-label-b").textContent = nameB;
    document.querySelectorAll("#live-first-seg button").forEach((b) => {
      const isA = b.dataset.first === "host_a";
      b.textContent = `${isA ? nameA : nameB} leads`;
      b.setAttribute("aria-pressed", String(b.dataset.first === liveSim.firstSpeaker));
    });
    renderLiveScenariosUI();
    updateLiveButtons();
  }

  function currentLiveDirectionPayload() {
    return {
      topic: $("live-topic").value.trim(),
      background: $("live-background").value.trim(),
      persona_a: $("live-persona-a").value.trim(),
      persona_b: $("live-persona-b").value.trim(),
      twist: $("live-twist").value.trim(),
      language: $("live-language")?.value || "",
      first_speaker: liveSim.firstSpeaker,
      guidance_scale: Number($("live-cfg").value || 1.7),
    };
  }

  function stopLiveSession() {
    if (liveSim.ws) {
      try {
        if (liveSim.ws.readyState === WebSocket.OPEN) {
          liveSim.ws.send(JSON.stringify({ type: "stop" }));
        }
        liveSim.ws.close();
      } catch { /* ignore */ }
      liveSim.ws = null;
    }
    teardownLiveMp3Player();
    if (liveSim.ctx) {
      liveSim.ctx.close().catch(() => {});
      liveSim.ctx = null;
      liveSim.gainA = null;
      liveSim.gainB = null;
    }
    liveSim.active = false;
    liveSim.nextTime = 0;
    $("live-meter-a").style.width = "0%";
    $("live-meter-b").style.width = "0%";
    updateLiveButtons();
  }

  function openLiveWebSocket() {
    if (!state.project) return;
    stopMixer(true);
    teardownLiveMp3Player();
    liveSim.nextTime = 0;
    liveSim.lastBubbleSpeaker = "";
    liveSim.lastSpeakerEl = { a: null, b: null };
    liveSim.transport = supportsMp3Mse() ? "ws_mp3" : "http_mp3";
    if (liveSim.transport === "ws_mp3") {
      initLiveMp3Mse();
    }
    $("live-transcript").replaceChildren();
    appendLiveMarker("Connecting to Haru Live Studio…");

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/podcast/api/live/ws?id=${encodeURIComponent(state.project.project_id)}`;
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    liveSim.ws = ws;
    liveSim.active = true;
    liveSim.takeId = null;
    let sessionId = null;
    updateLiveButtons();

    ws.onopen = () => {
      ws.send(JSON.stringify({
        type: "start",
        audio_transport: liveSim.transport,
        vol_a: liveSim.volA,
        vol_b: liveSim.volB,
        mute_a: liveSim.muteA,
        mute_b: liveSim.muteB,
        anti_loop: Boolean($("live-anti-loop")?.checked ?? true),
        ...currentLiveDirectionPayload(),
      }));
    };
    ws.onmessage = (ev) => {
      if (liveSim.ws !== ws) return;
      if (ev.data instanceof ArrayBuffer) {
        if (liveSim.audioFormat === "mp3" && liveSim.transport === "ws_mp3") {
          liveSim.mp3Queue.push(new Uint8Array(ev.data));
          pumpLiveMp3Queue();
        }
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "ready") {
        sessionId = msg.session_id;
        liveSim.audioFormat = msg.audio_format || "pcm16";
        if (liveSim.audioFormat === "mp3") {
          const kbps = msg.bitrate_kbps || 96;
          $("live-stream-meta").textContent = `24 kHz Stereo MP3 · ${kbps} kbps (${liveSim.transport === "ws_mp3" ? "WS" : "HTTP"})`;
          if (liveSim.transport === "http_mp3" && msg.stream_url) {
            const el = $("live-audio-player");
            if (el) {
              el.src = msg.stream_url;
              tryPlayLiveAudio();
            }
          }
        } else {
          teardownLiveMp3Player();
          ensureLiveAudioGraph();
          $("live-stream-meta").textContent = "24 kHz Stereo PCM16 (fallback)";
        }
        appendLiveMarker(`● Live started · ${msg.host_a} & ${msg.host_b} on air (${liveSim.audioFormat.toUpperCase()})`);
      } else if (msg.type === "frame") {
        liveSim.takeId = sessionId;
        $("btn-live-save").disabled = !sessionId;
        if (msg.audio_a && msg.audio_b) {
          scheduleLivePair(msg.audio_a, msg.audio_b);
        }
        $("live-clock").textContent = fmtTime((msg.elapsed_s || 0) * 1000);
        $("live-meter-a").style.width = `${Math.min(100, Math.round((msg.rms_a || 0) * 650))}%`;
        $("live-meter-b").style.width = `${Math.min(100, Math.round((msg.rms_b || 0) * 650))}%`;
        if (msg.text_a) appendLiveTranscript("host_a", msg.text_a);
        if (msg.text_b) appendLiveTranscript("host_b", msg.text_b);
      } else if (msg.type === "pivoting") {
        const langTag = msg.language ? `[${String(msg.language).toUpperCase()}] ` : "";
        appendLiveMarker(`⚡ Pivoting live ${langTag}→ ${msg.twist || msg.topic || "updated direction"}…`);
      } else if (msg.type === "pivoted") {
        const langTag = msg.language ? ` [${String(msg.language).toUpperCase()}]` : "";
        appendLiveMarker(`✓ Live pivot active${langTag} at ${fmtTime((msg.elapsed_s || 0) * 1000)}`);
      } else if (msg.type === "rollover") {
        appendLiveMarker(`↻ Refreshed live memory window seamlessly at ${fmtTime((msg.elapsed_s || 0) * 1000)}`);
      } else if (msg.type === "anti_loop") {
        appendLiveMarker(`✦ Auto anti-loop at ${fmtTime((msg.elapsed_s || 0) * 1000)} → Nudging to a fresh angle`);
      } else if (msg.type === "error") {
        showRunError(msg.error);
        toast(String(msg.error).split("\n")[0], true);
        stopLiveSession();
      } else if (msg.type === "ended") {
        appendLiveMarker(`■ Session ended (${msg.duration_s || 0}s recorded)`);
        stopLiveSession();
      }
    };
    ws.onerror = () => {
      if (liveSim.ws !== ws) return;
      toast("Live WebSocket error.", true);
      stopLiveSession();
    };
    ws.onclose = () => {
      if (liveSim.ws === ws) {
        liveSim.ws = null;
        liveSim.active = false;
        teardownLiveMp3Player();
        updateLiveButtons();
      }
    };
  }

  function renderAll() {
    renderTopbarAndStepper();
    if (state.step === "script") renderStep1Script();
    if (state.step === "speakers") renderStep2Speakers();
    if (state.step === "render") renderStep3Render();
    if (state.step === "align") renderStep4Align();
    if (state.step === "mix") renderStep5Mix();
    if (state.step === "live") renderLiveStudio();
  }

  // --- Event Bindings ---

  document.querySelectorAll(".step").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextStep = btn.dataset.step;
      if (nextStep && nextStep !== "live") state.lastEpisodeStep = nextStep;
      state.step = nextStep;
      renderAll();
    });
  });

  $("btn-mode-episode").addEventListener("click", () => {
    state.step = state.lastEpisodeStep || "script";
    renderAll();
  });

  $("btn-step-next").addEventListener("click", (e) => {
    const next = e.currentTarget.dataset.nextStep;
    if (!next) return;
    state.lastEpisodeStep = next;
    state.step = next;
    renderAll();
  });

  const togglePlanner = () => {
    state.plannerOpen = !state.plannerOpen;
    $("script-planner-rail").hidden = !state.plannerOpen;
    $("btn-toggle-planner").setAttribute("aria-pressed", String(state.plannerOpen));
  };
  $("btn-toggle-planner").addEventListener("click", togglePlanner);
  $("btn-close-planner").addEventListener("click", togglePlanner);

  $("project-select").addEventListener("change", guard(async (e) => {
    stopMixer(true);
    const data = await api.request("GET", `/project?id=${encodeURIComponent(e.target.value)}`);
    state.sceneIdx = 0;
    setProjectPayload(data);
  }));

  $("btn-new-project").addEventListener("click", guard(async () => {
    const title = prompt("New podcast episode title:", "New Episode");
    if (!title) return;
    stopMixer(true);
    const data = await api.post("/projects", { title, example: false });
    state.sceneIdx = 0;
    setProjectPayload(data);
    toast(`Created "${data.project.title}".`);
  }));

  const loadExample = guard(async () => {
    stopMixer(true);
    const data = await api.post("/projects", { example: true });
    state.sceneIdx = 0;
    setProjectPayload(data);
    toast("Loaded 122B MoE example episode.");
  });
  $("btn-load-example").addEventListener("click", loadExample);
  $("btn-empty-example").addEventListener("click", loadExample);

  $("btn-duplicate-project").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const data = await api.post(`/project/duplicate?id=${encodeURIComponent(state.project.project_id)}`, {});
    $("project-menu").open = false;
    setProjectPayload(data);
    toast("Episode duplicated.");
  }));

  $("btn-delete-project").addEventListener("click", guard(async () => {
    if (!state.project || !confirm(`Delete "${state.project.title}"?`)) return;
    stopMixer(true);
    const res = await api.request("DELETE", `/project?id=${encodeURIComponent(state.project.project_id)}`);
    $("project-menu").open = false;
    state.projects = res.projects;
    if (state.projects.length) {
      const next = await api.request("GET", `/project?id=${encodeURIComponent(state.projects[0].project_id)}`);
      setProjectPayload(next);
    } else {
      const created = await api.post("/projects", { title: "Untitled Podcast" });
      setProjectPayload(created);
    }
    toast("Episode deleted.");
  }));

  $("btn-interrupt").addEventListener("click", guard(async () => {
    if (!state.activeRun) return;
    await api.post(`/runs/${encodeURIComponent(state.activeRun.id)}/interrupt`, {});
    toast("Interrupt requested.");
  }));

  $("btn-evict-haru").addEventListener("click", guard(async () => {
    const res = await api.post(`/vram/evict${state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : ""}`, {});
    state.vram = res.vram;
    renderTopbarAndStepper();
    toast(res.status);
  }));

  $("btn-render-evict").addEventListener("click", guard(async () => {
    const res = await api.post(`/vram/evict?id=${encodeURIComponent(state.project.project_id)}`, {});
    state.vram = res.vram;
    state.step = "align";
    renderAll();
    toast(res.status);
  }));

  $("btn-refresh-vram").addEventListener("click", guard(async () => {
    const res = await api.request("GET", `/vram${state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : ""}`);
    state.vram = res.vram;
    renderTopbarAndStepper();
  }));

  $("btn-save-serving").addEventListener("click", guard(async () => {
    if (!state.project) return;
    state.project.serving = {
      backend: $("serving-backend").value,
      endpoint_url: $("serving-url").value.trim(),
      port: Number($("serving-port").value || 8098),
      sleep_mode: $("serving-sleep").value,
      model_path: $("serving-model").value.trim(),
    };
    await persistProject();
    $("serving-menu").open = false;
    toast(`Saved Haru serving config (${state.project.serving.backend}).`);
  }));

  // Step 1 controls
  $("episode-title").addEventListener("input", (e) => { if (state.project) state.project.title = e.target.value; });
  $("project-language").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.language = e.target.value || "auto";
    await persistProject();
    toast(`Project language set to ${e.target.selectedOptions[0]?.textContent || state.project.language}.`);
  }));
  $("edit-scene-language").addEventListener("change", guard(async (e) => {
    const sc = activeScene();
    if (!sc || !state.project) return;
    sc.language = e.target.value || "";
    await persistProject({ scenes: state.project.scenes });
    toast(`${sc.scene_id} language set to ${e.target.selectedOptions[0]?.textContent || "Inherit"}.`);
  }));
  $("topic-or-draft").addEventListener("input", (e) => { if (state.project) state.project.topic_or_draft = e.target.value; });
  $("edit-scene-title").addEventListener("input", (e) => { const sc = activeScene(); if (sc) sc.title = e.target.value; });
  $("edit-situation-a").addEventListener("input", (e) => { const sc = activeScene(); if (sc) sc.haru_cues.situation_a = e.target.value; });
  $("edit-situation-b").addEventListener("input", (e) => { const sc = activeScene(); if (sc) sc.haru_cues.situation_b = e.target.value; });

  document.querySelectorAll("#input-mode-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      if (!state.project) return;
      state.project.input_mode = b.dataset.mode;
      renderStep1Script();
    });
  });

  document.querySelectorAll("#first-speaker-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      const sc = activeScene();
      if (!sc) return;
      sc.first_speaker = b.dataset.first;
      renderStep1Script();
    });
  });

  const addBlankScene = () => {
    if (!state.project) return;
    const idx = state.project.scenes.length;
    const sid = `sc_${String(idx + 1).padStart(2, "0")}`;
    state.project.scenes.push({
      scene_id: sid,
      order: idx,
      title: `Scene ${idx + 1}`,
      duration_samples: 0,
      first_speaker: "host_a",
      guidance_scale: 1.7,
      director_tweak: "",
      display_script: [
        { speaker: "host_a", text: "" },
        { speaker: "host_b", text: "" },
      ],
      haru_cues: { situation_a: "", situation_b: "" },
      stems: { host_a_wav: `scenes/${sid}/host_a.wav`, host_b_wav: `scenes/${sid}/host_b.wav`, sfx_wav: `scenes/${sid}/sfx.wav` },
      words: [],
      sfx_cues: [],
    });
    state.sceneIdx = idx;
    renderAll();
  };
  $("btn-add-scene").addEventListener("click", addBlankScene);
  $("btn-empty-add").addEventListener("click", addBlankScene);

  $("btn-delete-scene").addEventListener("click", () => {
    if (!state.project || !state.project.scenes.length) return;
    state.project.scenes.splice(state.sceneIdx, 1);
    state.project.scenes.forEach((s, i) => { s.order = i; });
    state.sceneIdx = Math.max(0, state.sceneIdx - 1);
    renderAll();
  });

  $("btn-add-turn").addEventListener("click", () => {
    const sc = activeScene();
    if (!sc) return;
    const nextSpk = sc.display_script.length % 2 === 0 ? "host_a" : "host_b";
    sc.display_script.push({ speaker: nextSpk, text: "" });
    renderStep1Script();
  });

  $("btn-toggle-json").addEventListener("click", () => {
    state.showJson = !state.showJson;
    $("btn-toggle-json").setAttribute("aria-pressed", String(state.showJson));
    renderStep1Script();
  });

  $("btn-save-script").addEventListener("click", guard(async () => {
    await persistProject();
    toast("Episode script saved.");
  }));

  // Writer tabs: Built-in LLM vs Copy prompt & Parse
  const setWriterTab = (mode) => {
    $("tab-writer-built").setAttribute("aria-selected", String(mode === "built"));
    $("tab-writer-paste").setAttribute("aria-selected", String(mode === "paste"));
    $("panel-writer-built").hidden = mode !== "built";
    $("panel-writer-paste").hidden = mode !== "paste";
  };
  $("tab-writer-built").addEventListener("click", () => setWriterTab("built"));
  $("tab-writer-paste").addEventListener("click", () => setWriterTab("paste"));

  $("writer-backend").addEventListener("change", (e) => {
    const isGemini = e.target.value === "Gemini";
    $("writer-gemini-wrap").hidden = !isGemini;
    $("writer-openai-wrap").hidden = isGemini;
  });

  const currentWriterPayload = () => ({
    backend: $("writer-backend").value,
    gemini_model: $("writer-gemini-model").value,
    gemini_api_key: $("writer-backend").value === "Gemini" ? $("writer-api-key").value : "",
    openai_model: $("writer-openai-model").value,
    openai_api_key: $("writer-backend").value !== "Gemini" ? $("writer-api-key").value : "",
    openai_base_url: $("writer-base-url").value,
  });

  $("btn-copy-script-prompt").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/script/prompt?id=${encodeURIComponent(state.project.project_id)}`, {
      topic_or_draft: $("topic-or-draft").value,
      input_mode: state.project.input_mode,
      language: $("project-language")?.value || state.project.language || "auto",
      scene_count: Number($("plan-scene-count").value || 4),
      target_seconds: $("plan-target-sec").value,
    });
    await copyText(res.prompt);
    toast("Full planner prompt copied. Paste it into any chat model, then paste the JSON reply below.");
  }));

  $("btn-parse-script-reply").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/script/parse?id=${encodeURIComponent(state.project.project_id)}`, {
      reply: $("script-paste-reply").value,
      topic_or_draft: $("topic-or-draft").value,
      input_mode: state.project.input_mode,
    });
    $("script-paste-reply").value = "";
    state.sceneIdx = 0;
    setProjectPayload(res);
    const warn = (res.warnings || []).join(" ");
    toast(warn ? `${res.status || "Parsed pasted scenes."} Note: ${warn}` : (res.status || "Parsed pasted scenes."));
  }));

  $("btn-generate-script").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const btn = $("btn-generate-script");
    btn.disabled = true;
    try {
      const res = await api.post(`/project/script/generate?id=${encodeURIComponent(state.project.project_id)}`, {
        topic_or_draft: $("topic-or-draft").value,
        input_mode: state.project.input_mode,
        language: $("project-language")?.value || state.project.language || "auto",
        scene_count: Number($("plan-scene-count").value || 4),
        target_seconds: $("plan-target-sec").value,
        writer: currentWriterPayload(),
      });
      state.sceneIdx = 0;
      setProjectPayload(res);
      const warn = (res.warnings || []).join(" ");
      toast(warn ? `${res.status || "Generated scene plan."} Note: ${warn}` : (res.status || "Generated scene plan."));
    } finally {
      btn.disabled = false;
    }
  }));

  // Step 2 Speaker controls
  document.querySelectorAll("#speaker-path-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      state.speakerPath = b.dataset.path;
      renderStep2Speakers();
    });
  });

  $("btn-save-host-card").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const cfg = state.project.speakers[state.hostSlot];
    cfg.name = $("card-name").value.trim() || cfg.name;
    cfg.pan = Number($("card-pan").value || 0);
    mixer.pan[state.hostSlot === "host_a" ? "a" : "b"] = cfg.pan;
    cfg.gender = $("card-gender").value.trim();
    cfg.speaking_style = $("card-style").value.trim();
    cfg.backchannels = $("card-backchannels").value.split(",").map((s) => s.trim()).filter(Boolean);
    await persistProject();
    toast(`Saved Haru render_card for ${cfg.name}.`);
  }));

  $("btn-upload-speaker").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const file = $("upload-spk-file").files?.[0];
    if (!file) { toast("Choose an audio file first.", true); return; }
    const name = $("upload-spk-name").value.trim() || state.project.speakers[state.hostSlot].name;
    const form = new FormData();
    form.append("id", state.project.project_id);
    form.append("role", state.hostSlot);
    form.append("name", name);
    form.append("group", $("upload-spk-group").value.trim() || "Podcast");
    form.append("description", $("upload-spk-desc").value.trim());
    form.append("transcript", $("upload-spk-transcript").value.trim());
    form.append("file", file);
    const res = await api.post("/project/speakers/upload", form, { form: true });
    if (res.prepared) {
      $("upload-prep-summary").textContent = `${res.prepared.trimmed_seconds}s @ 24 kHz mono (trimmed ${res.prepared.lead_trimmed_s}s / ${res.prepared.trail_trimmed_s}s)`;
    }
    setProjectPayload(res);
    toast(res.status);
  }));

  $("design-spk-name").addEventListener("input", (e) => {
    if (state.project) state.project.speakers[state.hostSlot].name = e.target.value;
  });
  $("design-spk-desc").addEventListener("input", (e) => {
    if (state.project) state.project.speakers[state.hostSlot].voice_description = e.target.value;
  });
  $("design-spk-text").addEventListener("input", (e) => {
    if (state.project) state.project.speakers[state.hostSlot].preview_text = e.target.value;
  });
  $("design-spk-lang").addEventListener("change", (e) => {
    if (state.project) state.project.speakers[state.hostSlot].voice_language = e.target.value;
  });

  $("btn-design-speaker").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/speakers/design?id=${encodeURIComponent(state.project.project_id)}`, {
      role: state.hostSlot,
      name: $("design-spk-name").value.trim() || state.project.speakers[state.hostSlot].name,
      engine: $("design-spk-engine").value,
      language: $("design-spk-lang").value || "Auto",
      description: $("design-spk-desc").value.trim(),
      preview_text: $("design-spk-text").value.trim(),
    });
    startPollingRun(res.run.id);
    toast("Synthesizing voice preset (worker will auto-unload after caching WAV)…");
  }));

  $("btn-design-both").addEventListener("click", guard(async () => {
    if (!state.project) return;
    // Save any in-progress edits to the active host's voice guidelines before batch synthesis.
    await persistProject({ speakers: state.project.speakers });
    const res = await api.post(`/project/speakers/design?id=${encodeURIComponent(state.project.project_id)}`, {
      role: "both",
      only_missing: true,
      engine: $("design-spk-engine").value,
    });
    startPollingRun(res.run.id);
    toast("Synthesizing missing host voices (worker will auto-unload once all WAVs are cached)…");
  }));

  // Step 3 Render controls
  $("render-model-select").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.serving.model_path = e.target.value;
    $("serving-model").value = e.target.value;
    await persistProject({ serving: state.project.serving });
    toast(`Switched Haru model to ${e.target.value}.`);
  }));

  $("render-parallel-select").addEventListener("change", guard(async (e) => {
    if (!state.project) return;
    state.project.serving.parallel_scenes = Math.max(1, Math.min(4, Number(e.target.value || 2)));
    renderStep3Render();
    await persistProject({ serving: state.project.serving });
    toast(`Batch concurrency set to ${state.project.serving.parallel_scenes}× chapter(s) (${state.project.serving.parallel_scenes * 2} vLLM sessions).`);
  }));

  $("retry-scene-language").addEventListener("change", guard(async (e) => {
    const sc = activeScene();
    if (!sc || !state.project) return;
    sc.language = e.target.value || "";
    await persistProject({ scenes: state.project.scenes });
    toast(`${sc.scene_id} language set to ${e.target.selectedOptions[0]?.textContent || "Inherit"}.`);
  }));

  $("edit-scene-duration").addEventListener("input", (e) => {
    const sc = activeScene();
    const val = Math.max(20, Math.min(300, Math.round(Number(e.target.value || 60))));
    if (sc) sc.target_duration_s = val;
  });

  $("retry-duration-s").addEventListener("input", (e) => {
    const sc = activeScene();
    const val = Math.max(20, Math.min(300, Math.round(Number(e.target.value || 60))));
    if (sc) sc.target_duration_s = val;
  });

  $("retry-cfg").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    $("retry-cfg-val").textContent = val.toFixed(2);
    const sc = activeScene();
    if (sc) sc.guidance_scale = val;
  });
  $("retry-tweak").addEventListener("input", (e) => {
    const sc = activeScene();
    if (sc) sc.director_tweak = e.target.value;
  });

  $("btn-render-all").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const par = Number($("render-parallel-select")?.value || state.project.serving?.parallel_scenes || 2);
    const res = await api.post(`/project/render?id=${encodeURIComponent(state.project.project_id)}`, {
      parallel_scenes: par,
    });
    startPollingRun(res.run.id);
    toast(par > 1 ? `Started ${par}× parallel vLLM-Omni batch render (${par * 2} duplex sessions).` : "Started sequential batch dual-stem Haru render.");
  }));

  $("btn-render-one").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    const res = await api.post(`/project/render?id=${encodeURIComponent(state.project.project_id)}`, {
      scene_id: sc.scene_id,
      language: $("retry-scene-language")?.value ?? (sc.language || ""),
      target_duration_s: Math.max(20, Math.min(300, Math.round(Number($("retry-duration-s").value || sc.target_duration_s || 60)))),
      guidance_scale: Number($("retry-cfg").value),
      director_tweak: $("retry-tweak").value.trim(),
    });
    startPollingRun(res.run.id);
    toast(`Regenerating ${sc.scene_id} (${$("retry-duration-s").value || 60}s window; downstream offsets will ripple automatically).`);
  }));

  $("btn-play-dual-scene").addEventListener("click", () => {
    const a = $("audio-scene-a");
    const b = $("audio-scene-b");
    if (!a.src || !b.src) { toast("Render this scene first.", true); return; }
    a.currentTime = 0;
    b.currentTime = 0;
    a.play();
    b.play();
  });

  // Step 4 Align & SFX controls
  const setSfxTab = (tab) => {
    $("tab-sfx-cues").setAttribute("aria-selected", String(tab === "cues"));
    $("tab-sfx-llm").setAttribute("aria-selected", String(tab === "llm"));
    $("panel-sfx-cues").hidden = tab !== "cues";
    $("panel-sfx-llm").hidden = tab !== "llm";
  };
  $("tab-sfx-cues").addEventListener("click", () => setSfxTab("cues"));
  $("tab-sfx-llm").addEventListener("click", () => setSfxTab("llm"));

  $("btn-align-all").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/align?id=${encodeURIComponent(state.project.project_id)}`, {
      engine: $("asr-engine").value,
    });
    startPollingRun(res.run.id);
    toast("Evicting Haru & aligning isolated Host A / Host B stems…");
  }));

  $("btn-propose-sfx").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/sfx/propose?id=${encodeURIComponent(state.project.project_id)}`, {
      writer: currentWriterPayload(),
    });
    setProjectPayload(res);
    setSfxTab("cues");
    toast(res.status);
  }));

  $("btn-copy-sfx-prompt").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/sfx/prompt?id=${encodeURIComponent(state.project.project_id)}`, {});
    await copyText(res.prompt);
    toast("SFX planner prompt copied. Paste into any chat model and paste its JSON reply below.");
  }));

  $("btn-parse-sfx-reply").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/sfx/parse?id=${encodeURIComponent(state.project.project_id)}`, {
      reply: $("sfx-paste-reply").value,
    });
    $("sfx-paste-reply").value = "";
    setProjectPayload(res);
    setSfxTab("cues");
    toast(res.status);
  }));

  $("btn-add-sfx-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!state.project || !sc) return;
    const nextNum = (sc.sfx_cues?.length || 0) + 1;
    const cid = `sfx_${String(nextNum).padStart(2, "0")}`;
    sc.sfx_cues.push({
      cue_id: cid,
      anchor_word_id: state.selectedWordId || (sc.words?.[0]?.id || ""),
      offset_ms: -150,
      prompt: "Subtle podcast studio transition cue",
      duration_s: 1.5,
      gain_db: -10.0,
      muted: false,
      file: `scenes/${sc.scene_id}/${cid}.wav`,
    });
    state.selectedCueIdx = sc.sfx_cues.length - 1;
    setSfxTab("cues");
    await persistProject();
    toast(`Pinned ${cid} to ${state.selectedWordId || sc.scene_id}.`);
  }));

  $("cue-edit-gain").addEventListener("input", (e) => { $("cue-edit-gain-val").textContent = `${Number(e.target.value).toFixed(1)} dB`; });
  $("btn-nudge-minus").addEventListener("click", () => { $("cue-edit-offset").value = String(Number($("cue-edit-offset").value || 0) - 50); });
  $("btn-nudge-plus").addEventListener("click", () => { $("cue-edit-offset").value = String(Number($("cue-edit-offset").value || 0) + 50); });

  $("btn-save-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    const cue = sc?.sfx_cues?.[state.selectedCueIdx];
    if (!cue) return;
    cue.prompt = $("cue-edit-prompt").value.trim() || cue.prompt;
    cue.offset_ms = Number($("cue-edit-offset").value || 0);
    cue.duration_s = Number($("cue-edit-dur").value || 1.5);
    cue.gain_db = Number($("cue-edit-gain").value || -10.0);
    await persistProject();
    const res = await api.post(`/project/sfx/composite?id=${encodeURIComponent(state.project.project_id)}`, { scene_id: sc.scene_id });
    setProjectPayload(res);
    toast("Updated cue and recomposited Track 3 stem.");
  }));

  $("btn-delete-cue").addEventListener("click", guard(async () => {
    const sc = activeScene();
    if (!sc || !sc.sfx_cues?.length) return;
    sc.sfx_cues.splice(state.selectedCueIdx, 1);
    state.selectedCueIdx = Math.max(0, state.selectedCueIdx - 1);
    await persistProject();
    await api.post(`/project/sfx/composite?id=${encodeURIComponent(state.project.project_id)}`, { scene_id: sc.scene_id });
    renderStep4Align();
    toast("Deleted SFX cue.");
  }));

  $("btn-render-sfx-all").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/sfx/render?id=${encodeURIComponent(state.project.project_id)}`, {});
    startPollingRun(res.run.id);
    toast("Synthesizing Track 3 SFX cues…");
  }));

  $("btn-composite-sfx").addEventListener("click", guard(async () => {
    if (!state.project) return;
    const res = await api.post(`/project/sfx/composite?id=${encodeURIComponent(state.project.project_id)}`, {});
    setProjectPayload(res);
    toast(res.status);
  }));

  // Step 5 Mix & Export controls
  $("btn-mix-play").addEventListener("click", guard(async () => {
    if (mixer.playing) stopMixer(false);
    else await startMixerAt(mixer.offsetSec);
  }));

  $("mix-scrub").addEventListener("input", (e) => {
    const frac = Number(e.target.value) / 1000;
    const targetSec = frac * (mixer.durationSec || (state.timeline?.total_seconds || 0));
    if (mixer.playing) startMixerAt(targetSec);
    else { mixer.offsetSec = targetSec; updateKaraokeAt(targetSec); }
  });

  for (const k of ["a", "b", "sfx"]) {
    $(`bus-vol-${k}`).addEventListener("input", (e) => { mixer.vol[k] = Number(e.target.value); applyBusRouting(); });
    $(`bus-pan-${k}`).addEventListener("input", (e) => {
      mixer.pan[k] = Number(e.target.value);
      $(`bus-pan-label-${k}`).textContent = fmtPan(mixer.pan[k]);
      applyBusRouting();
    });
  }
  document.querySelectorAll("[data-bus][data-ctl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.bus;
      const ctl = btn.dataset.ctl;
      mixer[ctl][k] = !mixer[ctl][k];
      applyBusRouting();
    });
  });

  document.querySelectorAll("#export-rate-seg button").forEach((btn) => {
    btn.addEventListener("click", guard(async () => {
      if (!state.project) return;
      state.project.export_sample_rate = Number(btn.dataset.rate);
      await persistProject();
    }));
  });

  document.querySelectorAll("#sub-view-seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.subView = btn.dataset.sub;
      renderStep5Mix();
    });
  });

  const linearToDb = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0.01) return -24.0;
    return Math.max(-24.0, Math.min(6.0, Number((20 * Math.log10(n)).toFixed(1))));
  };

  $("btn-build-mix").addEventListener("click", guard(async () => {
    if (!state.project) return;
    stopMixer(true);
    const res = await api.post(`/project/mix?id=${encodeURIComponent(state.project.project_id)}`, {
      export_sample_rate: state.project.export_sample_rate,
      speakers: {
        host_a: { pan: mixer.pan.a, volume_db: linearToDb(mixer.vol.a) },
        host_b: { pan: mixer.pan.b, volume_db: linearToDb(mixer.vol.b) },
      },
      sfx_bus: { pan: mixer.pan.sfx, gain_db: linearToDb(mixer.vol.sfx) },
    });
    mixer.loadedKey = "";
    setProjectPayload(res);
    toast(res.status);
  }));

  // Live Studio Controls
  $("live-scenario-select").addEventListener("change", (e) => {
    const key = e.target.value;
    if (key === "project") {
      liveSim.selectedScenarioId = "project";
      seedLiveFieldsFromProject(true);
      renderLiveStudio();
      return;
    }
    const sc = getLiveScenarioById(key);
    if (!sc) return;
    applyLiveScenarioToConsole(sc);
    toast(`Loaded "${sc.name}" into Live Director Console.`);
  });

  $("btn-live-scn-toggle").addEventListener("click", () => {
    liveSim.drawerOpen = !liveSim.drawerOpen;
    $("live-scenario-drawer").hidden = !liveSim.drawerOpen;
    $("btn-live-scn-toggle").setAttribute("aria-expanded", String(liveSim.drawerOpen));
    if (liveSim.drawerOpen) renderLiveScenariosUI();
  });

  $("btn-live-scn-save").addEventListener("click", guard(async () => {
    const dir = currentLiveDirectionPayload();
    const cur = liveSim.selectedScenarioId !== "project" ? getLiveScenarioById(liveSim.selectedScenarioId) : null;
    if (cur) {
      const res = await api.request("PATCH", `/live/scenarios/${encodeURIComponent(cur.scenario_id)}`, {
        ...dir,
        name: cur.name,
      });
      liveSim.scenarios = res.scenarios || [];
      renderLiveScenariosUI();
      toast(res.status || `Saved changes to "${cur.name}".`);
      return;
    }
    const name = prompt("Name for this Live Studio scenario:", dir.topic || "My Live Scenario");
    if (!name || !name.trim()) return;
    const res = await api.post("/live/scenarios", { name: name.trim(), ...dir });
    liveSim.scenarios = res.scenarios || [];
    if (res.scenario) liveSim.selectedScenarioId = res.scenario.scenario_id;
    renderLiveScenariosUI();
    toast(res.status || `Saved "${name.trim()}".`);
  }));

  $("btn-live-scn-save-as").addEventListener("click", guard(async () => {
    const dir = currentLiveDirectionPayload();
    const cur = getLiveScenarioById(liveSim.selectedScenarioId);
    const suggested = cur ? `${cur.name} (Copy)` : (dir.topic || "New Live Scenario");
    const name = prompt("Save current Live Director Console as:", suggested);
    if (!name || !name.trim()) return;
    const res = await api.post("/live/scenarios", { name: name.trim(), ...dir });
    liveSim.scenarios = res.scenarios || [];
    if (res.scenario) liveSim.selectedScenarioId = res.scenario.scenario_id;
    renderLiveScenariosUI();
    toast(res.status || `Saved "${name.trim()}".`);
  }));

  $("btn-live-scn-blank").addEventListener("click", guard(async () => {
    const name = prompt("New blank live scenario name:", "Untitled Live Topic");
    if (!name || !name.trim()) return;
    const res = await api.post("/live/scenarios", {
      name: name.trim(),
      language: state.project?.language && state.project.language !== "auto" ? state.project.language : "",
      topic: "",
      background: "",
      persona_a: "",
      persona_b: "",
      twist: "",
      first_speaker: "host_a",
    });
    liveSim.scenarios = res.scenarios || [];
    if (res.scenario) applyLiveScenarioToConsole(res.scenario);
    toast(res.status || `Created "${name.trim()}".`);
  }));

  $("btn-live-scn-reset").addEventListener("click", guard(async () => {
    const res = await api.post("/live/scenarios/reset", {});
    liveSim.scenarios = res.scenarios || [];
    renderLiveScenariosUI();
    toast(res.status || "Restored built-in scenarios.");
  }));

  const setLiveLlmTab = (mode) => {
    $("tab-live-llm-built").setAttribute("aria-selected", String(mode === "built"));
    $("tab-live-llm-paste").setAttribute("aria-selected", String(mode === "paste"));
    $("panel-live-llm-built").hidden = mode !== "built";
    $("panel-live-llm-paste").hidden = mode !== "paste";
  };
  $("tab-live-llm-built").addEventListener("click", () => setLiveLlmTab("built"));
  $("tab-live-llm-paste").addEventListener("click", () => setLiveLlmTab("paste"));

  $("btn-live-llm-copy").addEventListener("click", guard(async () => {
    const pidParam = state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : "";
    const res = await api.post(`/live/scenarios/prompt${pidParam}`, {
      topic: $("live-llm-topic").value.trim(),
      persona_hint: $("live-llm-personas").value.trim(),
      background_hint: $("live-llm-bg").value.trim(),
      language: $("live-llm-lang").value || "auto",
    });
    await copyText(res.prompt);
    toast("Scenario generator prompt copied. Paste into any LLM, then paste its JSON reply below.");
  }));

  $("btn-live-llm-parse").addEventListener("click", guard(async () => {
    const pidParam = state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : "";
    const res = await api.post(`/live/scenarios/parse${pidParam}`, {
      reply: $("live-llm-paste-reply").value,
      language: $("live-llm-lang").value || "auto",
    });
    $("live-llm-paste-reply").value = "";
    liveSim.scenarios = res.scenarios || [];
    if (res.scenario) applyLiveScenarioToConsole(res.scenario);
    toast(res.status || "Parsed and loaded live scenario.");
  }));

  $("btn-live-llm-generate").addEventListener("click", guard(async () => {
    const btn = $("btn-live-llm-generate");
    btn.disabled = true;
    try {
      const pidParam = state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : "";
      const res = await api.post(`/live/scenarios/generate${pidParam}`, {
        topic: $("live-llm-topic").value.trim(),
        persona_hint: $("live-llm-personas").value.trim(),
        background_hint: $("live-llm-bg").value.trim(),
        language: $("live-llm-lang").value || "auto",
        writer: currentWriterPayload(),
      });
      liveSim.scenarios = res.scenarios || [];
      if (res.scenario) applyLiveScenarioToConsole(res.scenario);
      toast(res.status || "Generated and loaded live scenario!");
    } finally {
      btn.disabled = false;
    }
  }));

  document.querySelectorAll("#live-first-seg button").forEach((b) => {
    b.addEventListener("click", () => {
      liveSim.firstSpeaker = b.dataset.first;
      renderLiveStudio();
    });
  });

  $("live-cfg").addEventListener("input", (e) => {
    $("live-cfg-val").textContent = Number(e.target.value).toFixed(2);
  });

  $("live-anti-loop").addEventListener("change", (e) => {
    const on = Boolean(e.target.checked);
    if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
      liveSim.ws.send(JSON.stringify({ type: "config", anti_loop: on }));
      toast(on ? "Auto anti-loop enabled." : "Auto anti-loop paused.");
    }
  });

  $("live-language").addEventListener("change", (e) => {
    if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
      liveSim.ws.send(JSON.stringify({ type: "pivot", ...currentLiveDirectionPayload() }));
      toast(`Live language switch queued → ${e.target.selectedOptions[0]?.textContent || e.target.value || "Auto"}!`);
    }
  });

  document.querySelectorAll("#live-twist-chips button").forEach((b) => {
    b.addEventListener("click", () => {
      $("live-twist").value = b.dataset.twist || "";
      if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
        liveSim.ws.send(JSON.stringify({ type: "pivot", ...currentLiveDirectionPayload() }));
        toast("Live twist queued — hosts will react on the next beat!");
      }
    });
  });

  $("live-vol-a").addEventListener("input", (e) => {
    liveSim.volA = Number(e.target.value);
    sendLiveMixUpdate();
  });
  $("live-vol-b").addEventListener("input", (e) => {
    liveSim.volB = Number(e.target.value);
    sendLiveMixUpdate();
  });
  $("btn-live-mute-a").addEventListener("click", (e) => {
    liveSim.muteA = !liveSim.muteA;
    e.currentTarget.setAttribute("aria-pressed", String(liveSim.muteA));
    sendLiveMixUpdate();
  });
  $("btn-live-mute-b").addEventListener("click", (e) => {
    liveSim.muteB = !liveSim.muteB;
    e.currentTarget.setAttribute("aria-pressed", String(liveSim.muteB));
    sendLiveMixUpdate();
  });

  $("btn-live-start").addEventListener("click", guard(async () => {
    if (!state.project || liveSim.active || liveSim.preparing) return;
    const projectId = state.project.project_id;
    const attempt = {};
    liveSim.preparing = attempt;
    updateLiveButtons();
    showRunError("");
    try {
      const prep = await api.post(`/live/prepare?id=${encodeURIComponent(projectId)}`, {});
      if (liveSim.preparing !== attempt) return;
      if (!prep.ready) {
        const runId = prep.run.id;
        $("run-pill").hidden = false;
        showRunProgress("Preparing Haru for Live Studio…");
        while (liveSim.preparing === attempt) {
          await new Promise((resolve) => setTimeout(resolve, 900));
          if (liveSim.preparing !== attempt) return;
          const { run } = await api.request("GET", `/runs/${encodeURIComponent(runId)}`);
          if (liveSim.preparing !== attempt) return;
          if (run.error) {
            showRunError(run.error);
            throw new Error(run.error);
          }
          if (!run.active) break;
          $("run-status-text").textContent = run.status;
          showRunProgress(run.status, run.log || "", "stage · live prepare");
        }
      }
      if (liveSim.preparing === attempt) openLiveWebSocket();
    } finally {
      if (liveSim.preparing === attempt) {
        liveSim.preparing = null;
        $("run-pill").hidden = true;
        showRunProgress("");
        updateLiveButtons();
      }
    }
  }));

  $("btn-live-stop").addEventListener("click", () => {
    stopLiveSession();
    toast("Stopped Live Studio session.");
  });

  $("btn-live-pivot").addEventListener("click", () => {
    if (!liveSim.active || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) {
      toast("Go Live first before applying a runtime pivot.", true);
      return;
    }
    liveSim.ws.send(JSON.stringify({ type: "pivot", ...currentLiveDirectionPayload() }));
    toast("Live pivot queued — hosts will transition on the next pause!");
  });

  $("btn-live-save").addEventListener("click", guard(async () => {
    if (!state.project || !liveSim.takeId) return;
    const projectId = state.project.project_id;
    const res = await api.post(`/live/save?id=${encodeURIComponent(projectId)}`, {
      session_id: liveSim.takeId,
      title: $("live-topic").value.trim(),
    });
    if (state.project?.project_id !== projectId) return;
    setProjectPayload(res);
    toast(res.status || "Saved live recording as a chapter.");
  }));

  // --- Boot ---
  $("btn-dismiss-error").addEventListener("click", () => showRunError(""));

  const init = guard(async () => {
    const boot = await api.request("GET", "/boot");
    state.boot = boot;
    state.projects = boot.projects || [];
    state.vram = boot.vram;
    liveSim.scenarios = boot.live_scenarios || [];

    $("serving-backend").replaceChildren(...(boot.serving_backends || []).map((b) =>
      h("option", { value: b.id, text: b.label }),
    ));
    $("writer-gemini-model").replaceChildren(...(boot.writer?.gemini_models || []).map((m) =>
      h("option", { value: m, selected: m === boot.writer?.gemini_model, text: m }),
    ));
    $("writer-openai-model").value = boot.writer?.openai_models?.[0] || "gpt-4.1";
    $("asr-engine").replaceChildren(...(boot.asr_engines || []).map((e) =>
      h("option", { value: e.id, text: e.label }),
    ));
    $("design-spk-engine").replaceChildren(...(boot.voice_design_engines || []).map((e) =>
      h("option", { value: e, text: e }),
    ));
    $("design-spk-lang").replaceChildren(...(boot.voice_design_languages || ["Auto"]).map((lang) =>
      h("option", { value: lang, text: lang }),
    ));

    if (state.projects.length) {
      const first = await api.request("GET", `/project?id=${encodeURIComponent(state.projects[0].project_id)}`);
      setProjectPayload(first);
    } else {
      const created = await api.post("/projects", { example: true });
      setProjectPayload(created);
    }
  });

  init();
})();
