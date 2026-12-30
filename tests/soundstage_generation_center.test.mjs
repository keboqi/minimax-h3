import test from "node:test";
import assert from "node:assert/strict";
import {computeGenerationOverview, createGenerationCenter} from "../h3_ui/soundstage/page/generation_center.js";
import {createEffectsPass} from "../h3_ui/soundstage/page/effects_pass.js";

test("computeGenerationOverview summarizes readiness, pending items, and active jobs across all stages", () => {
  const boot = {
    gpu: true,
    background_music: true,
    global_llm: {summary: "Gemini 2.5 Pro"},
    voice_engines: ["Qwen3-TTS VoiceDesign", "Drama 3"],
    asr_models: ["Qwen3-ASR-1.7B"],
    music_models: [{id: "music", label: "MiniMax Music 3", available: true}],
    tts_engines: [{id: "drama3", label: "Drama 3"}],
    video: {
      engines: [{id: "qwen", label: "Qwen Image", api: false}],
      depth_models: [{id: "moge3-vitg", label: "MoGe-3 Giant"}],
      normal_models: [{id: "moge3-vitg", label: "MoGe-3 Giant"}, {id: "off", label: "Off"}],
    },
  };
  const project = {
    name: "Signal",
    title: "Signal Above the Storm",
    lines: 42,
    script: {prepared: true},
    cast: [{name: "Elena", ready: true}, {name: "Marcus", ready: false}],
    speakers: [
      {slot: 0, name: "Elena", ready: true},
      {slot: 1, name: "Marcus", ready: false, description: "Deep baritone"},
    ],
    sounds: [
      {slot: 0, name: "rain", ready: true},
      {slot: 1, name: "alarm", ready: false},
    ],
    music_settings: {music_enabled: true},
    background_music: "",
    settings: {tts_engine: "drama3"},
    result: {
      duration: 125,
      lines: [
        {speaker: "Elena", text: "Line 1", words: {lead: "", items: []}},
        {speaker: "Marcus", text: "Line 2"},
      ],
      takes: [
        {status: "reused"},
        {status: "flagged"},
      ],
      sounds: [],
    },
    video: {
      engine: "qwen",
      preset: "Realistic photo",
      plan: {
        rows: [
          {index: 0, status: "drawn", mode: "image", video: {enabled: true, state: "ready"}, video_url: "/v0.mp4"},
          {index: 1, status: "todo", mode: "hybrid", video: {enabled: true, state: "planned"}},
        ],
      },
      stills: {
        shots: [
          {index: 0, mode: "image", depth_url: "/d0.png", normal_url: null},
          {index: 2, mode: "motion", url: null},
        ],
      },
      effect_enhancement: {
        shots: [{index: 0, segmented: true, proposal: {effects: []}}],
      },
      latest: null,
      export_resolution: "1080p",
    },
  };

  const info = computeGenerationOverview(project, boot, {videoRun: {active: true, kind: "draw", status: "Drawing 1/2"}});
  assert.equal(info.script.lines, 42);
  assert.equal(info.cast.voicesReady, 1);
  assert.equal(info.cast.voicesTotal, 2);
  assert.equal(info.cast.missingVoices, 1);
  assert.equal(info.cast.missingSounds, 1);
  assert.equal(info.music.enabled, true);
  assert.equal(info.music.ready, false);
  assert.equal(info.speech.flagged, 1);
  assert.equal(info.speech.timedWords, 1);
  assert.equal(info.visuals.drawn, 1);
  assert.equal(info.visuals.needsDraw, 1);
  // Pure HyperFrame ("motion") shot must be excluded from still-backed Depth/Normals/SAM 3.1 totals.
  assert.equal(info.vfx.drawnStills, 1);
  assert.equal(info.vfx.depthReady, 1);
  assert.equal(info.vfx.normalReady, 0);
  assert.equal(info.vfx.ready, false);
  assert.equal(info.vfx.segmented, 1);
  assert.equal(info.videoSlots.enabled, 2);
  assert.equal(info.videoSlots.ready, 1);
  assert.equal(info.videoSlots.planned, 1);
  // 1 missing voice + 1 missing sound + 1 missing BGM + 1 shot to draw + 1 planned video slot = 5
  assert.equal(info.pendingCount, 5);
  assert.equal(info.activeJob.kind, "video");
  assert.equal(info.activeJob.label, "Drawing shots…");

  // Full project with 2 still-backed (image + hybrid) and 2 pure HyperFrame (motion) shots all ready:
  const hfReady = computeGenerationOverview({
    ...project,
    video: {
      ...project.video,
      depth_missing: 0,
      normal_missing: 0,
      plan: {
        rows: [
          {index: 0, status: "drawn", mode: "image"},
          {index: 1, status: "drawn", mode: "hybrid"},
          {index: 2, status: "drawn", mode: "motion"},
          {index: 3, status: "drawn", mode: "motion"},
        ],
      },
      stills: {
        shots: [
          {index: 0, mode: "image", depth_url: "/d0.png", normal_url: "/n0.png"},
          {index: 1, mode: "hybrid", depth_url: "/d1.png", normal_url: "/n1.png"},
          {index: 2, mode: "motion", url: null},
          {index: 3, mode: "motion", url: null},
        ],
      },
      effect_enhancement: {
        shots: [
          {index: 0, segmented: true},
          {index: 1, segmented: true},
        ],
      },
    },
  }, boot, {});
  assert.equal(hfReady.visuals.drawn, 4);
  assert.equal(hfReady.visuals.motion, 2);
  assert.equal(hfReady.vfx.drawnStills, 2);
  assert.equal(hfReady.vfx.depthReady, 2);
  assert.equal(hfReady.vfx.normalReady, 2);
  assert.equal(hfReady.vfx.segmented, 2);
  assert.equal(hfReady.vfx.ready, true);
  assert.equal(info.settings.tts.label, "Drama 3");
  assert.equal(info.settings.voice.engine, "Qwen3-TTS VoiceDesign");
  assert.equal(info.settings.sfx.engine, "Stable Audio 3 Medium");
  assert.equal(info.settings.music.label, "MiniMax Music 3");
  assert.equal(info.settings.image.label, "Qwen Image");
  assert.equal(info.settings.depth.label, "MoGe-3 Giant");
  assert.equal(info.settings.normal.label, "MoGe-3 Giant");
  assert.equal(info.settings.segment.label, "SAM 3.1");
});

test("createGenerationCenter updates trigger badge and invokes central generation actions", () => {
  const prevWin = globalThis.window;
  globalThis.window = {matchMedia: () => ({matches: false})};
  const walk = (n) => (n && typeof n === "object" ? [n, ...(n.children || []).flatMap(walk)] : []);
  const h = (tag, attrs = {}, ...children) => ({
    tag,
    ...attrs,
    children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
    replaceChildren(...nodes) { this.children = nodes; },
  });
  const makeEl = () => {
    const classes = new Set();
    return {
      hidden: false,
      textContent: "",
      className: "",
      title: "",
      open: false,
      children: [],
      showModal() { this.open = true; },
      close() { this.open = false; },
      addEventListener() {},
      replaceChildren(...nodes) { this.children = nodes; },
      classList: {
        toggle(c, f) { if (f) classes.add(c); else classes.delete(c); },
        has(c) { return classes.has(c); },
      },
    };
  };
  const els = {
    "gen-center-open": makeEl(),
    "gen-center-label": makeEl(),
    "gen-center-badge": makeEl(),
    "gen-center-dialog": makeEl(),
    "gen-center-subtitle": makeEl(),
    "gen-center-body": makeEl(),
    "gen-center-close": makeEl(),
  };
  const called = [];
  const state = {
    writing: false,
    run: null,
    castRun: null,
    videoRun: null,
    boot: {
      gpu: true,
      background_music: true,
      tts_engines: [{id: "drama3", label: "Drama 3"}],
      video: {engines: [{id: "qwen", label: "Qwen Image"}]},
    },
    project: {
      name: "Demo",
      title: "Demo",
      lines: 5,
      script: {prepared: true},
      cast: [{ready: false}],
      speakers: [{slot: 0, name: "Mia", ready: false, description: "Warm"}],
      sounds: [],
      music_settings: {music_enabled: false},
      settings: {tts_engine: "drama3"},
      result: null,
      video: {engine: "qwen", preset: "Ink wash", plan: {rows: []}, stills: null, effect_enhancement: null},
    },
  };
  try {
    const center = createGenerationCenter({
      state,
      $: (id) => els[id] || null,
      h,
      clock: (s) => `0:0${Math.floor(s)}`,
      isRunning: () => false,
      castRunning: () => false,
      videoRunning: () => false,
      rewrite: () => called.push("rewrite"),
      make: (t) => called.push(`make:${t}`),
      generateBackgroundMusic: () => called.push("music"),
      speak: (a) => called.push(`speak:${a}`),
      repairWords: () => called.push("words"),
      planShots: () => called.push("plan"),
      drawImages: (o) => called.push(`draw:${o}`),
      generateDepth: () => called.push("depth"),
      generateNormal: () => called.push("normal"),
      ...createEffectsPass({
        state, writer: () => ({model: "selected"}),
        call: (path, body) => called.push({path, body}),
      }),
      generateLayers: () => called.push("layers"),
      generateVideos: (w) => called.push(`videos:${w}`),
      saveVideoToMedia: () => called.push("save"),
      openDrawing: () => called.push("drawing"),
      openEffectsPass: () => called.push("vfx"),
      startAuto: () => called.push("auto"),
      openBatch: () => called.push("batch"),
      interruptRun: () => called.push("int-run"),
      interruptCast: () => called.push("int-cast"),
      interruptVideo: () => called.push("int-video"),
      show: (s) => called.push(`show:${s}`),
      openCastMusic: () => called.push("cast-music"),
      openWriterSettings: () => called.push("settings:writer"),
      openCastGeneratorSettings: (w) => called.push(`settings:cast:${w}`),
      openSpeechSettings: () => called.push("settings:tts"),
      openEffectsSettings: (id) => called.push(`settings:vfx:${id || "seg"}`),
      NO_GPU: "No GPU",
    });

    center.render();
    assert.equal(els["gen-center-label"].textContent, "Generation Center");
    assert.equal(els["gen-center-badge"].textContent, "3 pending");

    center.open();
    assert.equal(els["gen-center-dialog"].open, true);
    assert.equal(els["gen-center-body"].children.every(Boolean), true);
    const buttons = walk(els["gen-center-body"]).filter((n) => n.tag === "button");
    const makeBtn = buttons.find((b) => b.children.join("") === "Make missing (1)");
    const speakBtn = buttons.find((b) => b.children.join("") === "Speak");
    const planBtn = buttons.find((b) => b.children.join("") === "Plan shots");
    assert.ok(makeBtn);
    assert.ok(speakBtn);
    assert.ok(planBtn);
    makeBtn.onclick();
    speakBtn.onclick();
    planBtn.onclick();

    // Stage 4C exposes 2.5D Depth Layers controls.
    state.project.video.stills = {shots: [
      {depth_file: "one", depth_layers_status: "outdated"},
      {depth_file: "two", depth_layers_status: "ready"},
    ]};
    center.render();
    const layerRefreshBtn = walk(els["gen-center-body"]).find(n =>
      n.tag === "button" && n.children.join("") === "Refresh outdated (1)");
    assert.ok(layerRefreshBtn);
    assert.equal(layerRefreshBtn.disabled, false);
    layerRefreshBtn.onclick();

    // SAM can run without opening VFX Studio, even with normals disabled.
    state.project.video.normal_model = "off";
    state.project.video.effect_enhancement = {shots: [{segmented: true}, {segmented: false}]};
    const samButton = () => {
      center.render();
      return walk(els["gen-center-body"]).find(n =>
        n.tag === "button" && n.children.join("") === "Generate SAM 3.1 Masks (1)");
    };
    const allButton = () => walk(els["gen-center-body"]).find(n =>
      n.tag === "button" && n.children.join("") === "Generate All");
    state.boot.gpu = false;
    assert.equal(samButton().disabled, true);
    assert.equal(allButton().disabled, true);
    state.boot.gpu = true;
    state.writing = true;
    assert.equal(samButton().disabled, true);
    assert.equal(allButton().disabled, true);
    state.writing = false;
    assert.equal(samButton().disabled, false);
    assert.equal(allButton().disabled, false);
    allButton().onclick();
    assert.deepEqual(called.pop(), {
      path: "/project/video/effects/generate-all", body: {verify_masks: false, writer: {model: "selected"}},
    });
    assert.equal(computeGenerationOverview(state.project, state.boot).vfx.ready, false);
    samButton().onclick();
    assert.equal(els["gen-center-dialog"].open, true);
    assert.deepEqual(called.pop(), {
      path: "/project/video/effects/segment", body: {verify_masks: false, writer: {model: "selected"}},
    });
    state.project.video.effect_enhancement.shots[1].segmented = true;
    assert.equal(samButton(), undefined);
    assert.equal(allButton(), undefined);
    assert.equal(computeGenerationOverview(state.project, state.boot).vfx.ready, true);

    // Clicking generator setting chips closes dialog and jumps to the exact setting location.
    const ttsChip = buttons.find((b) => b["data-gen-setting"] === "tts");
    const voiceChip = buttons.find((b) => b["data-gen-setting"] === "voice");
    const depthChip = buttons.find((b) => b["data-gen-setting"] === "depth");
    const imageChip = buttons.find((b) => b["data-gen-setting"] === "image");
    assert.ok(ttsChip && voiceChip && depthChip && imageChip);
    ttsChip.onclick();
    voiceChip.onclick();
    depthChip.onclick();
    imageChip.onclick();
    assert.deepEqual(called, [
      "make:prepare", "speak:generate", "plan", "layers",
      "settings:tts", "settings:cast:voice", "settings:vfx:video-depth-model", "drawing",
    ]);
  } finally {
    globalThis.window = prevWin;
  }
});

test("Generation Center marks optional video slots and background music as ready once generated", () => {
  const prevWin = globalThis.window;
  globalThis.window = {matchMedia: () => ({matches: false})};
  const walk = (n) => (n && typeof n === "object" ? [n, ...(n.children || []).flatMap(walk)] : []);
  const h = (tag, attrs = {}, ...children) => ({
    tag,
    ...attrs,
    children: children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false),
    replaceChildren(...nodes) { this.children = nodes; },
  });
  const makeEl = () => ({
    hidden: false,
    textContent: "",
    className: "",
    title: "",
    open: false,
    children: [],
    showModal() { this.open = true; },
    close() { this.open = false; },
    addEventListener() {},
    replaceChildren(...nodes) { this.children = nodes; },
    classList: {toggle() {}},
  });
  const els = {
    "gen-center-open": makeEl(),
    "gen-center-label": makeEl(),
    "gen-center-badge": makeEl(),
    "gen-center-dialog": makeEl(),
    "gen-center-subtitle": makeEl(),
    "gen-center-body": makeEl(),
    "gen-center-close": makeEl(),
  };
  const state = {
    writing: false,
    run: null,
    castRun: null,
    videoRun: null,
    boot: {
      gpu: false,
      background_music: true,
      tts_engines: [{id: "drama3", label: "Drama 3"}],
      video: {engines: [{id: "gpt_image", label: "GPT Image", api: true}]},
    },
    project: {
      name: "Auction",
      title: "The Midnight Auction",
      lines: 10,
      script: {prepared: true},
      cast: [{ready: true}],
      speakers: [{slot: 0, name: "Rue", ready: true}],
      sounds: [],
      music_settings: {music_enabled: false},
      background_music: true,
      music_pending: false,
      settings: {tts_engine: "drama3"},
      result: {duration: 60, lines: [{speaker: "Rue", text: "Hi", words: {items: []}}], takes: [{status: "ok"}]},
      video: {
        engine: "gpt_image",
        preset: "Custom",
        plan: {
          rows: [
            {index: 0, status: "drawn", mode: "image", video: {enabled: true, state: "ready"}, video_url: "/v0.mp4"},
            {index: 1, status: "drawn", mode: "image", video: {enabled: true, state: "ready"}, video_url: "/v1.mp4"},
          ],
        },
        stills: {shots: [{index: 0, mode: "image", depth_url: "/d0.png", normal_url: "/n0.png"}]},
        effect_enhancement: {shots: [{index: 0, segmented: true}]},
        latest: null,
        export_resolution: "720p",
      },
    },
  };
  const findStage = (num) => {
    const rows = walk(els["gen-center-body"]).filter((n) => String(n.class || "").includes("gen-stage-row"));
    return rows.find((row) => walk(row).some((n) => n.class === "gen-stage-num" && n.children.join("") === num));
  };
  const pillOf = (row) => walk(row).find((n) => String(n.class || "").includes("gen-pill"));

  try {
    const center = createGenerationCenter({
      state,
      $: (id) => els[id] || null,
      h,
      clock: (s) => `0:${Math.floor(s)}`,
      isRunning: () => false,
      castRunning: () => false,
      videoRunning: () => false,
      rewrite: () => {},
      make: () => {},
      generateBackgroundMusic: () => {},
      speak: () => {},
      repairWords: () => {},
      planShots: () => {},
      drawImages: () => {},
      generateDepth: () => {},
      generateNormal: () => {},
      generateVideos: () => {},
      saveVideoToMedia: () => {},
      openDrawing: () => {},
      openEffectsPass: () => {},
      startAuto: () => {},
      openBatch: () => {},
      interruptRun: () => {},
      interruptCast: () => {},
      interruptVideo: () => {},
      show: () => {},
      openCastMusic: () => {},
      NO_GPU: "No GPU",
    });

    center.open();
    // Ready inputs are distinct from a completed Media export.
    const stage5 = findStage("5");
    assert.equal(stage5.class, "gen-stage-row is-needs");
    assert.equal(pillOf(stage5).class, "gen-pill is-needs");
    assert.equal(pillOf(stage5).children.join(""), "Ready to render");

    // Stage 2B: background music track generated even while disabled -> ready
    const stage2B = findStage("2B");
    assert.equal(stage2B.class, "gen-stage-row is-ready");
    assert.equal(pillOf(stage2B).class, "gen-pill is-ready");
    assert.equal(pillOf(stage2B).children.join(""), "Ready (Off)");

    // Stage 2B: when disabled and no track generated -> idle ("Off")
    state.project.background_music = false;
    state.project.video.plan.rows = [{index: 0, status: "drawn", mode: "image"}];
    center.render();
    assert.equal(findStage("2B").class, "gen-stage-row is-idle");
    assert.equal(pillOf(findStage("2B")).children.join(""), "Off");
    assert.equal(findStage("5").class, "gen-stage-row is-needs");
    assert.equal(pillOf(findStage("5")).children.join(""), "Ready to render");
  } finally {
    globalThis.window = prevWin;
  }
});
