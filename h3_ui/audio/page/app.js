"use strict";
(() => {
  const {$, h, createToast, createClient, seg, openStudio, openSystem} = window.H3PageCommon;
  const AudioKit = window.H3AudioKit;
  const {toast, guard} = createToast();
  const api = createClient("/audio/api");
  const songApi = createClient("/song/api");

  const MODE_OPTIONS = [
    ["Text to speech", "tts"],
    ["Voice Design", "voice_design"],
    ["Song", "song"],
    ["Music", "music"],
    ["Sound Effects", "sfx"],
    ["Transcribe", "transcribe"],
    ["Word Align", "align"],
  ];

  const PRIMARY_LABELS = {
    tts: "Synthesize",
    voice_design: "Audition Voices",
    song: "Generate Song",
    music: "Generate Music",
    sfx: "Generate SFX",
    transcribe: "Transcribe",
    align: "Align Words",
  };

  const EMPTY_STAGE_COPY = {
    tts: [
      "No speech takes yet",
      "Choose a voice, enter a script, then select Synthesize. Your takes will appear here.",
    ],
    voice_design: [
      "No voice auditions yet",
      "Describe the voice persona on the left and press Audition Voices to compare candidates.",
    ],
    song: [
      "No song takes yet",
      "Describe your song idea on the left and press Write the song, or press Generate Song directly.",
    ],
    music: [
      "No underscore takes yet",
      "Describe the instrumental mood on the left, or mix a speech clip over music using Duck beneath dialogue.",
    ],
    sfx: [
      "No sound takes yet",
      "Describe the foley cue or ambient bed on the left and press Generate SFX.",
    ],
    transcribe: [
      "Ready to transcribe",
      "Choose an audio or video clip on the left and press Transcribe to label speakers and timestamps.",
    ],
    align: [
      "Ready for word alignment",
      "Choose an audio clip on the left, paste or edit the transcript below, and press Align Words.",
    ],
  };

  const TTS_ENGINE_COPY = {
    breeze_tts2: {
      tagline: "EN & ZH · Expressive",
      summary: "Natural direction steering, zero-shot voice cloning, voice design, and 34 inline vocal cues.",
    },
    drama3: {
      tagline: "Dialogue & Cast",
      summary: "Expressive character dialogue with inline [delivery cues], <scoped> tags, and voice cloning.",
    },
    qwen3_tts: {
      tagline: "11 Languages · VoiceDesign",
      summary: "Prompt-driven multilingual voice design for fast everyday synthesis (no reference clip needed).",
    },
  };

  const DRAMA3_SAMPLING_PRESETS = {
    Strict: [0.7, 0.7, 30],
    Balance: [1.0, 0.9, 0],
    Expressive: [2.0, 1.0, 30],
  };

  const ASR_ENGINE_COPY = {
    qwen3_asr: ["Qwen3-ASR", "Fast · Clean speech", "Crisp single-speaker or quiet dialogue transcription."],
    moss_diarize: ["MOSS Diarize", "Speaker turns · 90m", "Labels each speaker turn automatically across long scenes."],
    nemotron_asr: ["Nemotron 3.5", "Overlapping speech", "Handles cross-talk, background noise, and dense rooms."],
  };

  const STEM_LABELS = {
    off: "Off",
    "Fast (UVR-MDX-NET)": "Fast",
    "Balanced (BS-Roformer)": "Balanced",
    "Quality (Mel-Band-Roformer)": "Quality",
  };

  let boot = null;
  let songBoot = null;
  let songState = null;
  let songRuns = {};
  let songPolling = false;
  let smEngineOverride = null; // "stable_audio" when using Stable Audio 3 inside Song/Music
  let smDraftTab = "lyrics";
  let smSaveTimer = null;
  let songWriterDraftKey = null;
  const songDrafts = new Map();
  const songDraftFields = {description: "sm-description", lyrics: "sm-lyrics", abc: "sm-abc"};

  let activeMode = "tts";
  let ttsSourceTab = "saved";
  let ttsVoiceGroupFilter = "All";
  let lastLibrarySyncAt = 0;
  let duckDepthDb = 6;
  let analyzeView = "turns";
  let pendingAdapt = null;
  let previousTtsSnap = null;

  let activeSlot = "A";
  let unbindSync = null;
  let unbindWave = null;
  const stageByMode = new Map();

  // Stem solo state for Transcribe results
  let transcribeStems = {vocals: "", background: "", full: ""};
  let activeStemSolo = "vocals";

  // Aligned lines & selected word for micro-timing nudges
  let alignedLines = [];
  let selectedWordRef = null; // {lineIdx, wordIdx}
  let lastTranscriptExport = {srt: "", vtt: ""};
  let lastAlignExport = {srt: "", vtt: "", json: ""};
  const analysisDrafts = {transcribe: "", align: ""};

  // Theme & iframe height sync ------------------------------------------------
  const applyTheme = () => {
    let dark = matchMedia("(prefers-color-scheme: dark)").matches;
    try {
      if (window.parent !== window && window.parent.document?.body) {
        dark = window.parent.document.body.classList.contains("dark");
      }
    } catch { /* cross-origin frame */ }
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  };

  const fitFrame = () => {
    let frame = null;
    try { frame = window.frameElement; } catch { /* ignore */ }
    if (!frame) return;
    const shell = $("audio-studio");
    const contentHeight = shell ? Math.ceil(shell.getBoundingClientRect().height) : document.body.scrollHeight;
    const height = Math.max(820, contentHeight + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };

  const downloadText = (filename, content, mime = "text/plain;charset=utf-8") => {
    if (!content) return toast("Run transcription or word alignment first to export.", true);
    const blob = new Blob([content], {type: mime});
    const url = URL.createObjectURL(blob);
    const a = h("a", {href: url, download: filename});
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  // Stage & Session Takes -----------------------------------------------------
  const songDisplayTakes = () => [...(songState?.takes?.items || [])].reverse().map((tk) => ({
    id: `song_${tk.index}`,
    songIndex: tk.index,
    kind: activeMode,
    title: `Take ${tk.number}${tk.note ? ` · ${tk.note.slice(0, 22)}` : ""}`,
    meta: `${songState.label || "Music"}${tk.time ? ` · ${tk.time}` : ""}`,
    audio_url: tk.url,
    audio_path: tk.path,
    seed: tk.seed,
    words: [],
  }));

  const activeMusicTake = () => smEngineOverride !== "stable_audio"
    ? songState?.takes?.items?.[songState.takes.a]
    : null;

  const allDisplayTakes = () => {
    if ((activeMode === "song" || activeMode === "music") && songState && smEngineOverride !== "stable_audio") {
      return songDisplayTakes();
    }
    return (boot?.state?.recent_takes || []).filter((take) => take.kind === activeMode);
  };

  const currentStageSlots = () => {
    const list = allDisplayTakes();
    if (!list.length) return {a: null, b: null};
    if ((activeMode === "song" || activeMode === "music") && songState && smEngineOverride !== "stable_audio") {
      const items = songState.takes?.items || [];
      const aTake = songState.takes?.a !== null && songState.takes?.a !== undefined ? items[songState.takes.a] : null;
      const bTake = songState.takes?.b !== null && songState.takes?.b !== undefined ? items[songState.takes.b] : null;
      const wrap = (tk) => tk && ({
        id: `song_${tk.index}`,
        songIndex: tk.index,
        title: `Take ${tk.number}`,
        meta: `${songState.label || "Music"}${tk.time ? ` · ${tk.time}` : ""}`,
        audio_url: tk.url,
        audio_path: tk.path,
        seed: tk.seed,
        words: [],
      });
      return {a: wrap(aTake) || list[0], b: wrap(bTake) || list[1] || null};
    }
    const ui = boot?.state?.ui || {};
    const a = list.find((t) => t.id === ui.take_a) || list[0];
    const b = list.find((t) => t.id === ui.take_b && t.id !== a?.id) || list.find((t) => t.id !== a?.id) || null;
    return {a, b};
  };

  const selectedStageTake = () => {
    const {a, b} = currentStageSlots();
    return activeSlot === "B" && b ? b : a;
  };

  const setStageAudio = (url, label, words = [], {title = "Active Take", pathHint = "", selectedWordIndex = -1, mode = activeMode} = {}) => {
    stageByMode.set(mode, {url, label, words, title, pathHint, selectedWordIndex});
    if (mode !== activeMode) return;
    const emptyEl = $("stage-empty");
    const loadedEl = $("stage-loaded");
    const audioEl = $("stage-audio");
    const empty = !url && !words?.length;
    if (unbindWave) unbindWave();
    if (unbindSync) unbindSync();
    unbindWave = unbindSync = null;
    if (url) {
      if (audioEl.src !== new URL(url, location.href).href) audioEl.src = url;
    } else if (audioEl.hasAttribute("src")) {
      audioEl.removeAttribute("src");
      audioEl.load();
    }
    audioEl.hidden = !url;
    $("stage-actions").hidden = empty;
    if (empty) {
      const [emptyTitle, emptySub] = EMPTY_STAGE_COPY[activeMode] || EMPTY_STAGE_COPY.tts;
      $("stage-empty-title").textContent = emptyTitle;
      $("stage-empty-sub").textContent = emptySub;
      emptyEl.hidden = false;
      loadedEl.hidden = true;
      $("use-in-tray").hidden = true;
      $("btn-use-in-toggle").setAttribute("aria-expanded", "false");
      return;
    }
    emptyEl.hidden = true;
    loadedEl.hidden = false;
    $("stage-track-title").textContent = title || "Active Take";
    $("stage-meta").textContent = label || "Ready";
    if (mode === "tts" && pathHint && !$("duck-speech-path").value) {
      $("duck-speech-path").value = pathHint;
      $("duck-speech-label").textContent = title || pathHint.split(/[\\/]/).pop();
    }
    $("stage-wave").hidden = !url;
    if (url) unbindWave = AudioKit.bindWaveformBars($("stage-wave"), audioEl, title + label);
    unbindSync = AudioKit.bindWordSyncStrip($("stage-word-sync"), audioEl, words, {
      selectedIndex: selectedWordIndex,
      onWordClick: (_w, flatIdx) => selectWordByFlatIndex(flatIdx),
    });
  };

  const renderSessionTakes = () => {
    const takes = allDisplayTakes();
    const {a, b} = currentStageSlots();
    const wrap = $("session-takes-wrap");
    const grid = $("session-takes-grid");
    const abSeg = $("ab-slot-seg");

    $("stage-summary").textContent = takes.length
      ? `${takes.length} take${takes.length === 1 ? "" : "s"}`
      : "";

    if (a && b) {
      abSeg.hidden = false;
      seg(
        abSeg,
        [["A", "A"], ["B", "B"]],
        activeSlot,
        (picked) => {
          activeSlot = picked;
          const chosen = picked === "B" ? b : a;
          if (chosen) {
            setStageAudio(chosen.audio_url, chosen.meta, chosen.words || [], {
              title: chosen.title,
              pathHint: chosen.audio_path || "",
            });
          }
          renderSessionTakes();
        },
      );
      [a, b].forEach((take, index) => {
        const label = `Take ${index === 0 ? "A" : "B"} · ${take.title}`;
        abSeg.children[index].setAttribute("aria-label", label);
        abSeg.children[index].title = label;
      });
    } else {
      abSeg.hidden = true;
      activeSlot = "A";
    }

    if (!takes.length) {
      wrap.hidden = true;
      return;
    }
    wrap.hidden = false;
    grid.replaceChildren(...takes.slice(0, 6).map((tk) => {
      const isA = a && tk.id === a.id;
      const isB = b && tk.id === b.id;
      return h("div", {class: `take-card${isA ? " is-slot-a" : ""}`},
        h("div", {class: "row between gap-xs"},
          h("strong", {class: "small", text: tk.title}),
          isA ? h("span", {class: "badge soft mono", text: "Slot A"})
            : isB ? h("span", {class: "badge soft mono", text: "Slot B"}) : null,
        ),
        h("span", {class: "small muted", text: tk.meta || "Ready"}),
        h("div", {class: "row between gap-xs"},
          h("div", {class: "row gap-xs"},
            h("button", {
              type: "button",
              class: "btn compact",
              text: "Set A",
              onclick: guard(async () => {
                activeSlot = "A";
                if (tk.songIndex !== undefined && songState) {
                  const ans = await songApi.post("/takes/select", {a: tk.songIndex});
                  applySongAnswer(ans);
                } else {
                  boot.state.ui.take_a = tk.id;
                  api.post("/state", {ui: {take_a: tk.id}}).catch(() => {});
                }
                setStageAudio(tk.audio_url, tk.meta, tk.words || [], {title: tk.title, pathHint: tk.audio_path});
                renderSessionTakes();
              }),
            }),
            h("button", {
              type: "button",
              class: "btn compact",
              text: "Set B",
              disabled: Boolean(isA),
              onclick: guard(async () => {
                activeSlot = "B";
                if (tk.songIndex !== undefined && songState) {
                  const ans = await songApi.post("/takes/select", {b: tk.songIndex});
                  applySongAnswer(ans);
                } else {
                  boot.state.ui.take_b = tk.id;
                  api.post("/state", {ui: {take_b: tk.id}}).catch(() => {});
                }
                setStageAudio(tk.audio_url, tk.meta, tk.words || [], {title: tk.title, pathHint: tk.audio_path});
                renderSessionTakes();
              }),
            }),
          ),
          h("div", {class: "row gap-xs"},
            tk.seed !== null && tk.seed !== undefined ? h("button", {
              type: "button",
              class: "btn compact",
              text: "Seed",
              title: `Reuse seed ${tk.seed}`,
              onclick: guard(async () => {
                if (tk.songIndex !== undefined && songState) {
                  applySongAnswer(await songApi.post("/takes/use-seed", {index: tk.songIndex}));
                } else {
                  const eng = boot?.state?.tts?.engine || "breeze_tts2";
                  if (eng === "drama3") $("tts-drama3-seed").value = String(tk.seed);
                  else $("tts-seed").value = String(tk.seed);
                  refreshFinetuneSummary();
                }
                toast(`Next take will reuse seed ${tk.seed}.`);
              }),
            }) : null,
            tk.audio_url ? h("a", {
              class: "btn compact",
              href: `${tk.audio_url}${tk.audio_url.includes("?") ? "&" : "?"}download=true`,
              download: tk.name || "take.wav",
              text: "Save",
            }) : null,
          ),
        ),
      );
    }));
  };

  // Runtime Pill & Header Popover ---------------------------------------------
  const activeSpeechEngine = () => {
    if (!boot) return "breeze_tts2";
    if (activeMode === "tts") return boot.state.tts.engine || "breeze_tts2";
    if (activeMode === "voice_design") {
      const vd = String(boot.state.voice_design.engine || "").toLowerCase();
      if (vd.includes("breeze")) return "breeze_tts2";
      if (vd.includes("drama")) return "drama3";
      return "qwen3_tts";
    }
    return null;
  };

  const refreshRuntimePill = () => {
    if (!boot) return;
    const pillLabel = $("runtime-pill-label");
    const speechEng = activeSpeechEngine();
    if (speechEng === "breeze_tts2") {
      pillLabel.textContent = `Breeze-TTS-2 · ${boot.breeze_serving.backend_label}`;
    } else if (speechEng === "drama3") {
      pillLabel.textContent = `Drama 3 · ${boot.drama3_serving.backend_label}`;
    } else if (speechEng === "qwen3_tts") {
      pillLabel.textContent = "Qwen3-TTS · 1.7B";
    } else if (activeMode === "song" || activeMode === "music") {
      if (smEngineOverride === "stable_audio" || !songState) {
        pillLabel.textContent = "Stable Audio 3 · Ready";
      } else {
        pillLabel.textContent = `${songState.label || "Music 3"} · Ready`;
      }
    } else if (activeMode === "sfx") {
      pillLabel.textContent = "Stable Audio 3 · Ready";
    } else if (activeMode === "transcribe") {
      const cur = ASR_ENGINE_COPY[boot.state.transcribe.engine] || ASR_ENGINE_COPY.qwen3_asr;
      pillLabel.textContent = `${cur[0]} · Ready`;
    } else {
      pillLabel.textContent = "Forced Aligner · Ready";
    }
  };

  const renderRuntimeControls = () => {
    if (!boot) return;
    const speechEng = activeSpeechEngine();
    const breezeWrap = $("runtime-breeze-controls");
    const dramaWrap = $("runtime-drama3-controls");
    const infoWrap = $("runtime-info-controls");
    const titleEl = $("runtime-popover-title");

    breezeWrap.hidden = speechEng !== "breeze_tts2";
    dramaWrap.hidden = speechEng !== "drama3";
    infoWrap.hidden = speechEng === "breeze_tts2" || speechEng === "drama3";

    if (speechEng === "breeze_tts2") {
      const b = boot.breeze_serving;
      titleEl.textContent = "Breeze-TTS-2 runtime";
      seg(
        $("breeze-backend-seg"),
        [
          ["vLLM-Omni", "vllm_omni"],
          ["SGLang-Omni", "sglang_omni"],
          ["ComfyUI", "comfyui"],
        ],
        b.backend,
        guard(async (backend) => {
          Object.assign(boot.breeze_serving, await api.post("/serving/breeze", {backend}));
          renderRuntimeControls();
          refreshRuntimePill();
        }),
      );
      const isComfy = b.backend === "comfyui";
      const isSglang = b.backend === "sglang_omni";
      const isVllm = b.backend === "vllm_omni";

      $("breeze-comfy-weights-wrap").hidden = !isComfy;
      $("breeze-omni-weights-badge").hidden = isComfy;
      $("breeze-sleep-wrap").hidden = !isVllm;
      $("breeze-sglang-note").hidden = !isSglang;
      $("breeze-license-badge").hidden = false;

      const comfyModels = b.comfy_models || [];
      $("breeze-comfy-model").replaceChildren(...comfyModels.map((m) => h("option", {
        value: m.id, selected: m.id === b.comfy_model, text: m.label,
      })));
      $("breeze-omni-weights-badge").textContent = b.active_model_label || "BF16 — BreezeBlue/Breeze-TTS-2 (~7.5 GB)";
      $("breeze-sleep-mode").value = b.sleep_mode === "off" ? "off" : "auto";
      $("breeze-sglang-note").textContent = b.omni_url
        ? `Endpoint: ${b.omni_url}`
        : "Set SGLang-Omni endpoint URL in All serving settings →";
    } else if (speechEng === "drama3") {
      const d = boot.drama3_serving;
      titleEl.textContent = "Drama 3 runtime";
      seg(
        $("drama3-backend-seg"),
        [
          ["SGLang-Omni", "sglang"],
          ["ComfyUI", "comfyui"],
        ],
        d.backend,
        guard(async (backend) => {
          Object.assign(boot.drama3_serving, await api.post("/serving/drama3", {backend}));
          renderRuntimeControls();
          refreshRuntimePill();
          refreshTtsFinetune();
        }),
      );
      const isComfy = d.backend === "comfyui";
      const models = isComfy ? (d.comfy_models || []) : (d.sglang_models || []);
      $("drama3-model-select").replaceChildren(...models.map((m) => h("option", {
        value: m.id, selected: m.id === d.model, text: m.label,
      })));
      $("drama3-experts-wrap").hidden = !isComfy;
      const experts = d.experts_choices || [];
      $("drama3-experts-select").replaceChildren(...experts.map((ex) => h("option", {
        value: ex.id, selected: ex.id === d.comfy_experts, text: ex.label,
      })));
    } else if (speechEng === "qwen3_tts") {
      titleEl.textContent = "Qwen3-TTS runtime";
      $("runtime-info-badge").textContent = boot.qwen_serving?.backend_label || "Resident Worker";
      $("runtime-info-desc").textContent = `${boot.qwen_serving?.active_model_label || "Qwen3-TTS 1.7B VoiceDesign (BF16)"} · Stays warm between takes and auto-unloads when other GPU jobs need VRAM.`;
    } else if (activeMode === "song" || activeMode === "music") {
      titleEl.textContent = "Music runtime";
      if (smEngineOverride === "stable_audio" || !songState) {
        $("runtime-info-badge").textContent = "Resident Worker";
        $("runtime-info-desc").textContent = "Stable Audio 3 Medium (up to 47s stereo) · Auto-unloads for other GPU jobs.";
      } else {
        $("runtime-info-badge").textContent = "ComfyUI";
        $("runtime-info-desc").textContent = `${songState.label || "Music 3"} · Managed via ComfyUI model cache.`;
      }
    } else if (activeMode === "sfx") {
      titleEl.textContent = "SFX runtime";
      $("runtime-info-badge").textContent = "Resident Worker";
      $("runtime-info-desc").textContent = "Stable Audio 3 Medium (1–47s stereo) · Auto-unloads when other GPU jobs need VRAM.";
    } else if (activeMode === "transcribe") {
      const cur = ASR_ENGINE_COPY[boot.state.transcribe.engine] || ASR_ENGINE_COPY.qwen3_asr;
      titleEl.textContent = "Transcription runtime";
      $("runtime-info-badge").textContent = cur[0];
      $("runtime-info-desc").textContent = `${cur[1]} · ${cur[2]}`;
    } else {
      titleEl.textContent = "Alignment runtime";
      $("runtime-info-badge").textContent = "Forced Aligner";
      $("runtime-info-desc").textContent = "Word-level forced alignment with optional phoneme boundary refinement.";
    }
    queueFit();
  };

  // Voices & Sounds Rendering (Shared with Soundstage Voice Library) ----------
  const refreshVoicePreview = (bustCache = false) => {
    const key = $("tts-voice-select").value;
    const prev = $("tts-voice-preview");
    const metaEl = $("tts-voice-meta");
    const voice = (boot?.voices || []).find((v) => v.key === key);
    if (key) {
      const nextSrc = `/audio/api/voices/audio?key=${encodeURIComponent(key)}${bustCache ? `&t=${Date.now()}` : ""}`;
      if (bustCache || !prev.src.includes(encodeURIComponent(key))) prev.src = nextSrc;
      prev.hidden = false;
      if (metaEl && voice) {
        const detail = voice.description || (voice.transcript ? `"${voice.transcript}"` : "");
        metaEl.textContent = detail ? `${voice.group || "Global"} · ${detail}` : `${voice.group || "Global"}`;
        metaEl.hidden = false;
      } else if (metaEl) {
        metaEl.hidden = true;
      }
    } else {
      prev.hidden = true;
      if (metaEl) metaEl.hidden = true;
    }
  };

  const renderVoices = (voices = [], groups = null, {bustCache = false} = {}) => {
    if (Array.isArray(groups) && boot) boot.voice_groups = groups;
    const allGroups = Array.from(new Set([
      "Global",
      ...(boot?.voice_groups || []),
      ...voices.map((v) => v.group || "Global"),
    ]));
    if (ttsVoiceGroupFilter !== "All" && !allGroups.includes(ttsVoiceGroupFilter)) {
      ttsVoiceGroupFilter = "All";
    }

    const groupRow = $("tts-voice-group-row");
    const groupSelect = $("tts-voice-group");
    if (groupRow && groupSelect) {
      groupRow.hidden = allGroups.length <= 1;
      groupSelect.replaceChildren(
        h("option", {value: "All", selected: ttsVoiceGroupFilter === "All", text: `All groups (${voices.length})`}),
        ...allGroups.map((g) => {
          const count = voices.filter((v) => (v.group || "Global") === g).length;
          return h("option", {value: g, selected: ttsVoiceGroupFilter === g, text: `${g} (${count})`});
        }),
      );
    }

    const vdGroupSelect = $("vd-group");
    if (vdGroupSelect) {
      const savedGroup = String(boot?.state?.voice_design?.group || "").trim();
      const groupOptions = Array.from(new Set(savedGroup ? [...allGroups, savedGroup] : allGroups));
      vdGroupSelect.replaceChildren(
        h("option", {value: "", selected: !savedGroup, text: "None (manual save)"}),
        ...groupOptions.map((g) => h("option", {value: g, selected: savedGroup === g, text: g})),
      );
    }
    const vdGroupList = $("vd-group-list");
    if (vdGroupList) {
      vdGroupList.replaceChildren(...allGroups.map((g) => h("option", {value: g})));
    }

    const visibleVoices = ttsVoiceGroupFilter === "All"
      ? voices
      : voices.filter((v) => (v.group || "Global") === ttsVoiceGroupFilter);

    const select = $("tts-voice-select");
    const prevVal = select.value || boot?.state?.tts?.voice_key || "";
    const options = [
      h("option", {
        value: "",
        text: visibleVoices.length
          ? "Choose a saved voice…"
          : voices.length
            ? `No saved voices in ${ttsVoiceGroupFilter}`
            : "No saved voices yet — save in Soundstage or + Design",
      }),
    ];
    if (ttsVoiceGroupFilter === "All" && allGroups.length > 1) {
      for (const grp of allGroups) {
        const members = visibleVoices.filter((v) => (v.group || "Global") === grp);
        if (!members.length) continue;
        options.push(h("optgroup", {label: grp}, ...members.map((v) => h("option", {
          value: v.key,
          selected: v.key === prevVal,
          text: v.name,
        }))));
      }
    } else {
      options.push(...visibleVoices.map((v) => h("option", {
        value: v.key,
        selected: v.key === prevVal,
        text: v.name,
      })));
    }
    select.replaceChildren(...options);
    if (!select.value && visibleVoices.length) select.value = visibleVoices[0].key;
    refreshVoicePreview(bustCache);

    const stamp = Date.now();
    $("voices-count-label").textContent = `${voices.length} saved · Shared with Soundstage`;
    const grid = $("saved-voices-grid");
    if (!voices.length) {
      grid.replaceChildren(h("p", {
        class: "small muted",
        text: "Audition candidates above or save speakers in Soundstage — both share this Voice Library.",
      }));
      return;
    }
    grid.replaceChildren(...voices.map((v) => h("div", {class: "take-card"},
      h("div", {class: "row between"},
        h("strong", {text: v.name}),
        h("span", {class: "badge soft", text: v.group || "Global"}),
      ),
      h("span", {class: "small muted", text: v.description || v.transcript || ""}),
      h("audio", {controls: true, preload: "none", src: `/audio/api/voices/audio?key=${encodeURIComponent(v.key)}&t=${stamp}`, class: "mini-audio"}),
      h("div", {class: "row between"},
        h("button", {
          type: "button", class: "btn compact", text: "Use in TTS",
          onclick: () => {
            if (boot.state.tts.engine === "qwen3_tts") {
              boot.state.tts.engine = "breeze_tts2";
              toast("Switched TTS model to Breeze-TTS-2 for saved voice cloning.");
            }
            ttsVoiceGroupFilter = "All";
            renderVoices(boot.voices, boot.voice_groups);
            select.value = v.key;
            ttsSourceTab = "saved";
            refreshVoicePreview();
            refreshTtsForEngine();
            switchMode("tts");
          },
        }),
        h("button", {
          type: "button", class: "btn quiet compact", text: "Delete",
          onclick: guard(async () => {
            const res = await api.post("/voices/delete", {key: v.key});
            boot.voices = res.voices;
            if (res.groups) boot.voice_groups = res.groups;
            renderVoices(boot.voices, boot.voice_groups);
            AudioKit.notifyLibraryChanged("audio");
          }),
        }),
      ),
    )));
  };

  const refreshSharedLibrary = async ({force = false} = {}) => {
    if (!boot) return;
    const now = Date.now();
    if (!force && now - lastLibrarySyncAt < 800) return;
    lastLibrarySyncAt = now;
    try {
      const [voicesRes, soundsRes] = await Promise.all([
        api.request("GET", "/voices"),
        api.request("GET", "/sounds").catch(() => null),
      ]);
      if (voicesRes && Array.isArray(voicesRes.voices)) {
        boot.voices = voicesRes.voices;
        if (Array.isArray(voicesRes.groups)) boot.voice_groups = voicesRes.groups;
        renderVoices(boot.voices, boot.voice_groups, {bustCache: force});
      }
      if (soundsRes && Array.isArray(soundsRes.sounds)) {
        boot.sounds = soundsRes.sounds;
        renderSounds(boot.sounds);
      }
    } catch { /* transient network error while hidden */ }
  };

  const renderSounds = (sounds = []) => {
    $("sounds-count-label").textContent = `${sounds.length} saved`;
    const grid = $("saved-sounds-grid");
    if (!sounds.length) {
      grid.replaceChildren(h("p", {class: "small muted", text: "Saved ambient beds and foley cues appear here for reuse across Studio."}));
      return;
    }
    grid.replaceChildren(...sounds.map((s) => h("div", {class: "take-card"},
      h("div", {class: "row between"},
        h("strong", {text: s.name}),
        h("span", {class: "badge soft mono", text: `${s.duration}s`}),
      ),
      h("span", {class: "small muted", text: s.description || ""}),
      h("audio", {controls: true, preload: "none", src: `/audio/api/sounds/audio?name=${encodeURIComponent(s.name)}`, class: "mini-audio"}),
      h("div", {class: "row between"},
        h("button", {
          type: "button", class: "btn compact", text: "Play on Stage",
          onclick: () => setStageAudio(
            `/audio/api/sounds/audio?name=${encodeURIComponent(s.name)}`,
            `${s.duration}s · Saved Sound`,
            [],
            {title: s.name, pathHint: s.audio_path},
          ),
        }),
        h("button", {
          type: "button", class: "btn quiet compact", text: "Delete",
          onclick: guard(async () => {
            const res = await api.post("/sounds/delete", {name: s.name});
            boot.sounds = res.sounds;
            renderSounds(boot.sounds);
            AudioKit.notifyLibraryChanged("audio");
          }),
        }),
      ),
    )));
  };

  // TTS Progressive Controls --------------------------------------------------
  const refreshTtsSourceTabs = () => {
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    const isQwen = eng === "qwen3_tts";
    const isDrama = eng === "drama3";

    $("tts-source-seg").hidden = isQwen;
    $("tts-source-qwen").hidden = !isQwen;

    if (isQwen) {
      $("tts-source-saved").hidden = true;
      $("tts-source-clone").hidden = true;
      $("tts-source-preset").hidden = true;
      return;
    }

    seg(
      $("tts-source-seg"),
      [["Saved Voice", "saved"], ["Clone Audio", "clone"], [isDrama ? "Auto Voice" : "Preset", "preset"]],
      ttsSourceTab,
      (val) => {
        ttsSourceTab = val;
        refreshTtsSourceTabs();
        if (val === "saved") refreshSharedLibrary();
        queueFit();
      },
    );
    $("tts-preset-desc").textContent = isDrama
      ? "No reference clip — Drama 3 invents a voice matching your delivery direction and inline [cues]."
      : "Designs a voice from your direction below, or uses a clear default voice if blank.";
    $("tts-source-saved").hidden = ttsSourceTab !== "saved";
    $("tts-source-clone").hidden = ttsSourceTab !== "clone";
    $("tts-source-preset").hidden = ttsSourceTab !== "preset";
  };

  const refreshTtsEngineMeta = () => {
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    const info = TTS_ENGINE_COPY[eng] || TTS_ENGINE_COPY.breeze_tts2;
    $("tts-engine-tagline").textContent = info.tagline;
    $("tts-engine-summary").textContent = info.summary;
  };

  const activeDrama3Preset = () => {
    const t = Number($("tts-drama3-temp").value);
    const p = Number($("tts-drama3-top-p").value);
    const k = Number($("tts-drama3-top-k").value);
    return Object.entries(DRAMA3_SAMPLING_PRESETS).find(([, [pt, pp, pk]]) => (
      Math.abs(pt - t) < 0.001 && Math.abs(pp - p) < 0.001 && pk === k
    ))?.[0] || "";
  };

  const refreshFinetuneSummary = () => {
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    const sync = $("tts-align-check").checked;
    const syncLabel = sync ? "Sync on" : "Sync off";

    if (eng === "breeze_tts2") {
      const g = $("tts-guidance").value || "2.5";
      const s = Number($("tts-seed").value ?? -1);
      $("tts-finetune-summary").textContent = `CFG ${g} · ${s < 0 ? "Auto seed" : `Seed ${s}`} · ${syncLabel}`;
    } else if (eng === "drama3") {
      const preset = activeDrama3Preset();
      const t = $("tts-drama3-temp").value || "1.0";
      const p = $("tts-drama3-top-p").value || "0.9";
      const k = $("tts-drama3-top-k").value || "0";
      const isComfy = boot?.drama3_serving?.backend === "comfyui";
      const s = Number($("tts-drama3-seed").value ?? -1);
      const base = preset || `${t} / ${p} / k${k}`;
      const seedPart = isComfy && s >= 0 ? ` · Seed ${s}` : "";
      $("tts-finetune-summary").textContent = `${base}${seedPart} · ${syncLabel}`;
    } else {
      $("tts-finetune-summary").textContent = `Default sampling · ${syncLabel}`;
    }
  };

  const refreshTtsFinetune = () => {
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    const isBreeze = eng === "breeze_tts2";
    const isDrama = eng === "drama3";
    const isQwen = eng === "qwen3_tts";

    $("tts-breeze-params").hidden = !isBreeze;
    $("tts-drama3-params").hidden = !isDrama;
    $("tts-qwen-params-note").hidden = !isQwen;

    if (isDrama) {
      const isComfy = boot?.drama3_serving?.backend === "comfyui";
      $("tts-drama3-seed-wrap").hidden = !isComfy;
      $("tts-drama3-sglang-seed-note").hidden = isComfy;
      seg(
        $("tts-drama3-preset-seg"),
        Object.keys(DRAMA3_SAMPLING_PRESETS).map((name) => [name, name]),
        activeDrama3Preset(),
        (picked) => {
          const vals = DRAMA3_SAMPLING_PRESETS[picked];
          if (!vals) return;
          $("tts-drama3-temp").value = String(vals[0]);
          $("tts-drama3-top-p").value = String(vals[1]);
          $("tts-drama3-top-k").value = String(vals[2]);
          refreshTtsFinetune();
        },
      );
    }
    refreshFinetuneSummary();
  };

  const refreshLanguageAndCues = () => {
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    const isBreeze = eng === "breeze_tts2";
    const isDrama = eng === "drama3";
    const isQwen = eng === "qwen3_tts";

    $("tts-lang-seg").hidden = !isBreeze;
    $("tts-lang-select").hidden = !isQwen;
    $("tts-lang-auto-badge").hidden = !isDrama;

    const dirLabel = $("tts-direction-label");
    const dirNote = $("tts-direction-note");
    const dirInput = $("tts-instructions");
    const startersBox = $("tts-tone-starters");
    const scriptSub = $("tts-script-subtitle");
    const scriptBox = $("tts-text");
    const scriptHint = $("tts-script-hint");
    const tagbar = $("tts-tagbar");
    const qwenTip = $("tts-qwen-script-tip");

    $("btn-adapt-drama3").hidden = !isBreeze;
    $("tts-writer-settings").hidden = !isBreeze;
    if (!isBreeze) {
      $("tts-adapt-banner").hidden = true;
      $("btn-undo-adapt").hidden = true;
    } else {
      $("btn-undo-adapt").hidden = !previousTtsSnap;
    }

    if (isBreeze) {
      const lang = boot?.state?.tts?.language === "zh" ? "zh" : "en";
      seg(
        $("tts-lang-seg"),
        [["English", "en"], ["简体中文", "zh"]],
        lang,
        (picked) => {
          boot.state.tts.language = picked;
          refreshLanguageAndCues();
          api.post("/state", {tts: {language: picked}}).catch(() => {});
        },
      );
      dirLabel.textContent = "Voice direction";
      dirNote.textContent = lang === "zh" ? "Optional · matches Chinese" : "Optional · matches English";
      dirInput.placeholder = lang === "zh"
        ? "例如：以压低而紧迫的语气诉说，带着克制的不安，在句末略微放慢。"
        : "e.g. Speak with quiet urgency and restrained tension, slowing before the final clause.";

      const starters = lang === "zh"
        ? [
            ["压低而紧迫", "以压低而紧迫的语气诉说，带着克制的不安，在句末略微放慢。"],
            ["温暖纪录片", "沉稳温暖的纪录片叙述口吻，吐字清晰，停顿自然从容。"],
            ["干练播报", "清晰利落的播报语态，节奏均匀，富有亲和力。"],
          ]
        : [
            ["Quiet urgency", "Speak with quiet urgency and restrained tension, slowing before the final clause."],
            ["Warm documentary", "Calm, grounded documentary cadence with warm resonance and unhurried pauses."],
            ["Crisp broadcast", "Clear studio delivery with bright articulation and steady pace."],
          ];
      startersBox.replaceChildren(...starters.map(([label, text]) => h("button", {
        type: "button",
        class: "chip-btn",
        text: label,
        onclick: () => { dirInput.value = text; },
      })));

      tagbar.hidden = false;
      qwenTip.hidden = true;
      scriptSub.textContent = lang === "zh"
        ? "Breeze-TTS-2 · 支持 34 种中文 [...] 音效标签"
        : "Breeze-TTS-2 · Supports 34 inline (...) vocal cues";
      scriptBox.placeholder = lang === "zh"
        ? "我们以为信号在一九九八年就消失了。[叹气] 可每到冬至，第四频道总会重新亮起。"
        : "We thought the signal faded in nineteen ninety-eight. (sighs) Yet every winter solstice, channel four wakes up.";
      scriptHint.textContent = lang === "zh"
        ? "点击上方标签插入光标处。"
        : "Click any cue above to insert at the cursor.";

      AudioKit.renderBreezeTagBar(tagbar, {
        language: lang,
        catalog: boot?.breeze_tags || null,
        onInsert: (tag, l) => {
          AudioKit.insertAtCursor(scriptBox, tag, l);
          refreshScriptStats();
        },
      });
    } else if (isDrama) {
      dirLabel.textContent = "Opening delivery cue";
      dirNote.textContent = "Optional · used if script has no [...]";
      dirInput.placeholder = "e.g. hushed, uneasy, speaking close to the mic";

      const starters = [
        ["Hushed & uneasy", "hushed, uneasy"],
        ["Warm narrator", "warm, measured narrator"],
        ["Urgent whisper", "urgent, quiet whisper"],
        ["Dry amusement", "dry, understated amusement"],
      ];
      startersBox.replaceChildren(...starters.map(([label, text]) => h("button", {
        type: "button",
        class: "chip-btn",
        text: label,
        onclick: () => { dirInput.value = text; },
      })));

      tagbar.hidden = false;
      qwenTip.hidden = true;
      scriptSub.textContent = "Drama 3 · Inline [cues], <scoped> tags & {phonemes}";
      scriptBox.placeholder = "We thought the signal faded in nineteen ninety-eight, [hushed, uneasy] yet every winter solstice [sighs] <whisper>channel four wakes up.</whisper>";
      scriptHint.textContent = "Insert [cues] inline · Select text + <tag> to wrap · {pinyin/Arpabet} fixes reading.";

      AudioKit.renderDrama3TagBar(tagbar, {
        onInsert: (tag, l) => {
          AudioKit.insertAtCursor(scriptBox, tag, l);
          refreshScriptStats();
        },
        onWrap: (tagName) => {
          AudioKit.wrapAtCursor(scriptBox, tagName);
          refreshScriptStats();
        },
      });
    } else {
      const langs = boot?.qwen_languages || [
        "Auto", "English", "Chinese", "Japanese", "Korean",
        "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
      ];
      const curLang = langs.includes(boot?.state?.tts?.qwen_language) ? boot.state.tts.qwen_language : "Auto";
      boot.state.tts.qwen_language = curLang;
      $("tts-lang-select").replaceChildren(...langs.map((item) => h("option", {
        value: item, selected: item === curLang, text: item === "Auto" ? "Auto-detect" : item,
      })));

      dirLabel.textContent = "Voice description";
      dirNote.textContent = "Defines speaker timbre, age & delivery";
      dirInput.placeholder = "e.g. Warm late-30s documentary narrator, grounded alto, calm steady cadence, intimate close studio mic.";

      const starters = [
        ["Warm narrator", "Warm late-30s documentary narrator, grounded alto, clear studio diction, calm steady rhythm."],
        ["Crisp anchor", "Confident young broadcast voice, bright articulation, energetic yet balanced studio pacing."],
        ["Intimate storyteller", "Soft-spoken reflective baritone, close microphone intimacy, unhurried pauses."],
      ];
      startersBox.replaceChildren(...starters.map(([label, text]) => h("button", {
        type: "button",
        class: "chip-btn",
        text: label,
        onclick: () => { dirInput.value = text; },
      })));

      tagbar.hidden = true;
      tagbar.replaceChildren();
      qwenTip.hidden = false;
      scriptSub.textContent = "Qwen3-TTS · Plain spoken text (up to 1,000 chars)";
      scriptBox.placeholder = "Welcome back to Night Signal. Tonight we trace how undersea cables connect every ocean basin.";
      scriptHint.textContent = "Plain spoken words only · No [cues] or <tags>.";
    }
    refreshScriptStats();
    queueFit();
  };

  const refreshScriptStats = () => {
    const statsEl = $("tts-script-stats");
    const txt = ($("tts-text").value || "").trim();
    const eng = boot?.state?.tts?.engine || "breeze_tts2";
    statsEl.classList.remove("warn-text");

    if (!txt) {
      statsEl.textContent = eng === "qwen3_tts" ? "0 / 1,000 characters" : "0 characters";
      return;
    }
    const estSec = Math.max(1, Math.round(txt.length / 15));
    if (eng === "qwen3_tts") {
      const hasMarkup = /[<>[\]]/.test(txt);
      const tooLong = txt.length > 1000;
      const warnings = [];
      if (tooLong) warnings.push("exceeds 1,000-char limit");
      if (hasMarkup) warnings.push("remove [ ] / < > tags");
      if (warnings.length) {
        statsEl.classList.add("warn-text");
        statsEl.textContent = `${txt.length} / 1,000 characters · ${warnings.join(" · ")}`;
        return;
      }
      statsEl.textContent = `${txt.length} / 1,000 characters · ~${estSec}s estimated`;
      return;
    }
    statsEl.textContent = `${txt.length} characters · ~${estSec}s estimated`;
  };

  const renderEngineSegs = () => {
    if (!boot) return;
    seg(
      $("tts-engine-seg"),
      boot.speech_engines.map((e) => [e.label, e.id]),
      boot.state.tts.engine,
      (val) => {
        boot.state.tts.engine = val;
        refreshTtsForEngine();
        api.post("/state", {tts: {engine: val}}).catch(() => {});
      },
    );
    seg(
      $("vd-engine-seg"),
      boot.voice_design_engines.map((name) => [name.replace(" VoiceDesign", ""), name]),
      boot.state.voice_design.engine,
      (val) => {
        boot.state.voice_design.engine = val;
        renderEngineSegs();
        refreshRuntimePill();
        renderRuntimeControls();
        api.post("/state", {voice_design: {engine: val}}).catch(() => {});
      },
    );
  };

  const refreshTtsForEngine = () => {
    renderEngineSegs();
    refreshTtsEngineMeta();
    refreshTtsSourceTabs();
    refreshLanguageAndCues();
    refreshTtsFinetune();
    refreshRuntimePill();
    renderRuntimeControls();
  };

  // Clip Attachment Helpers (Clone, Ducking, Transcribe & Align) --------------
  const setCloneClip = ({name, path, url}) => {
    $("tts-ref-path").value = path || "";
    $("tts-ref-label").textContent = name || (path ? path.split(/[\\/]/).pop() : "No reference clip chosen");
    $("tts-ref-hint").textContent = path ? "Reference audio attached" : "Drop or choose a clean 4–15s vocal sample";
    $("btn-clear-tts-ref").hidden = !path;
    $("btn-save-clone-voice").hidden = !path;
    if (url) setStageAudio(url, "Reference clip", [], {title: name || "Reference clip", pathHint: path});
  };

  const setAnalyzeClip = ({name, path, url}) => {
    $("an-source-path").value = path || "";
    const display = name || (path ? path.split(/[\\/]/).pop() : "No clip selected");
    $("an-source-label").textContent = display;
    $("an-source-hint").textContent = path ? "Ready for transcription & word alignment" : "Upload, pick from Media, or use your active stage take";
    $("btn-an-clear").hidden = !path;
    if (url) {
      transcribeStems = {vocals: "", background: "", full: {url, path}};
      $("stem-solo-seg").hidden = true;
      setStageAudio(url, "Source clip", [], {title: display, pathHint: path});
    }
  };

  // Native Song & Music Integration (/song/api + Stable Audio 3) --------------
  const songDraftKey = (mode = activeMode, engine = smEngineOverride || songState?.engine || "stable_audio") =>
    `${mode}:${engine}`;

  const readSongDraft = () => Object.fromEntries(
    Object.entries(songDraftFields).map(([key, id]) => [key, $(id).value]),
  );

  const applySongAnswer = (ans, draftKey) => {
    if (!ans) return;
    if (ans.state) songState = ans.state;
    if (ans.runs) songRuns = ans.runs;
    if (draftKey && ans.state?.draft) songDrafts.set(draftKey, ans.state.draft);
    if (activeMode === "song" || activeMode === "music") renderSongMusicUI();
    if (Object.values(songRuns).some((r) => r?.active)) pollSongRuns();
  };

  const pollSongRuns = async () => {
    if (songPolling || !songBoot) return;
    songPolling = true;
    const banner = $("run-banner");
    try {
      while (true) {
        await new Promise((r) => setTimeout(r, 1000));
        const ans = await songApi.request("GET", "/run?state=true");
        const writer = songRuns.write;
        applySongAnswer(ans, writer?.active && !ans.runs?.write?.active && !ans.runs?.write?.suggestion
          ? songWriterDraftKey : undefined);
        const activeRun = Object.values(songRuns).find((r) => r?.active);
        if (activeRun) {
          banner.hidden = false;
          banner.textContent = activeRun.status || "Working…";
        } else {
          banner.hidden = true;
          const {a} = currentStageSlots();
          if (a && (activeMode === "song" || activeMode === "music")) {
            setStageAudio(a.audio_url, a.meta, [], {title: a.title, pathHint: a.audio_path});
          }
          renderSessionTakes();
          break;
        }
      }
    } catch (err) {
      banner.hidden = true;
      toast(err.message, true);
    } finally {
      songPolling = false;
    }
  };

  const parseLyricStructure = (text = "") => {
    const matches = [...String(text).matchAll(/^\s*\[([^\]]+)\]/gm)];
    return matches.map((m) => m[1].trim()).slice(0, 8);
  };

  const renderSongMusicUI = () => {
    const isMusic = activeMode === "music";
    const isStable = smEngineOverride === "stable_audio" || !songBoot;
    $("sm-song-controls").hidden = isMusic || isStable;
    $("sm-duck-box").hidden = !isMusic;
    $("sm-desc-label").textContent = isMusic ? "Underscore mood & instrumentation" : "Song idea & style";

    const engineChoices = songBoot
      ? [
          ...songBoot.engines.map((e) => [e.label.replace("MiniMax ", ""), e.id]),
          ["Stable Audio 3", "stable_audio"],
        ]
      : [["Stable Audio 3", "stable_audio"]];
    const currentEngine = isStable ? "stable_audio" : (songState?.engine || "music");
    const draftKey = songDraftKey(activeMode, currentEngine);
    if (!songDrafts.has(draftKey)) {
      const savedMode = songState?.brief?.use?.value === "Background music" ? "music" : "song";
      songDrafts.set(draftKey, !isStable && savedMode === activeMode ? songState?.draft || {} : {});
    }
    const draft = songDrafts.get(draftKey);
    for (const [key, id] of Object.entries(songDraftFields)) {
      const field = $(id);
      const value = draft[key] || "";
      if (field.value !== value) field.value = value;
    }

    seg($("sm-engine-seg"), engineChoices, currentEngine, guard(async (picked) => {
      if (picked === "stable_audio") {
        smEngineOverride = "stable_audio";
        renderSongMusicUI();
        refreshRuntimePill();
        renderRuntimeControls();
        return;
      }
      smEngineOverride = null;
      applySongAnswer(await songApi.post("/settings", {action: "engine", changes: {engine: picked}}));
      refreshRuntimePill();
      renderRuntimeControls();
    }));

    if (isStable) {
      $("sm-model-range").textContent = "Up to 47s";
      $("sm-engine-desc").textContent = "Crisp short instrumental stems, ambient beds, and stingers up to 47 seconds.";
      $("sm-duration").max = "47";
      if (Number($("sm-duration").value) > 47) $("sm-duration").value = "30";
      seg($("sm-duration-presets"), [["15s", 15], ["30s", 30], ["45s", 45], ["47s", 47]], Number($("sm-duration").value), (sec) => {
        $("sm-duration").value = String(sec);
        renderSongMusicUI();
      });
      $("tab-sm-score").hidden = true;
      $("sm-song-check").hidden = true;
      return;
    }

    const engMeta = songBoot.engines.find((e) => e.id === songState.engine);
    $("sm-model-range").textContent = songState.engine === "yue2" ? "Score + up to 15m" : "Up to 5m";
    $("sm-engine-desc").textContent = engMeta?.description || "Studio vocals, structured arrangements, and instrumental underscores.";
    $("sm-readiness-note").textContent = songState.readiness?.message || "";

    // Starters
    const starters = songBoot.starters?.[songState.engine] || [];
    $("sm-starters").replaceChildren(...starters.map((idea) => h("button", {
      type: "button",
      class: "asr-card",
      text: idea,
      onclick: guard(async () => {
        $("sm-description").value = idea;
        const changes = readSongDraft();
        songDrafts.set(songDraftKey(), changes);
        applySongAnswer(await songApi.post("/draft", {engine: songState.engine, changes}));
      }),
    })));

    // Vocals & Language
    const vocalsSpec = songState.brief?.vocals;
    if (vocalsSpec) {
      $("sm-vocals").replaceChildren(...vocalsSpec.choices.map(([lbl, val]) => h("option", {
        value: val, selected: val === vocalsSpec.value, text: lbl,
      })));
    }
    const langSpec = songState.brief?.language;
    if (langSpec) {
      $("sm-language").replaceChildren(...langSpec.choices.map(([lbl, val]) => h("option", {
        value: val, selected: val === langSpec.value, text: lbl,
      })));
    }

    // Mood images (Music 3 only)
    const refsBox = $("sm-refs-box");
    refsBox.hidden = songState.engine !== "music";
    if (songState.engine === "music") {
      const refs = songState.draft?.references || [];
      $("sm-refs-list").replaceChildren(...refs.map((ref, idx) => h("div", {class: "ref-pic-row"},
        h("div", {class: "row gap-sm"},
          h("img", {src: ref.url, alt: ref.detail || "Mood image"}),
          h("span", {class: "small", text: ref.detail || "Reference image"}),
        ),
        h("button", {
          type: "button", class: "btn quiet compact", text: "Remove",
          onclick: guard(async () => applySongAnswer(await songApi.post("/references/remove", {index: idx}))),
        }),
      )));
    }

    // Duration presets
    const durSpec = songState.brief?.duration;
    if (durSpec && document.activeElement !== $("sm-duration")) {
      $("sm-duration").max = String(durSpec.maximum || 300);
      $("sm-duration").value = String(durSpec.value || 90);
    }
    const presets = songBoot.durations?.[songState.engine] || [[30, "30s"], [60, "1m"], [120, "2m"], [180, "3m"]];
    seg(
      $("sm-duration-presets"),
      presets.map(([sec, lbl]) => [lbl, sec]),
      Number(durSpec?.value || 90),
      guard(async (sec) => {
        $("sm-duration").value = String(sec);
        if (durSpec) applySongAnswer(await songApi.post("/settings", {action: "edit", changes: {[durSpec.name]: sec}}));
      }),
    );

    // Score tab & Undo & Suggestion banner
    const hasScoreTab = songState.engine === "yue2";
    $("tab-sm-score").hidden = !hasScoreTab;
    if (!hasScoreTab && smDraftTab === "score") smDraftTab = "lyrics";
    $("tab-sm-lyrics").setAttribute("aria-pressed", String(smDraftTab === "lyrics"));
    $("tab-sm-score").setAttribute("aria-pressed", String(smDraftTab === "score"));
    $("sm-lyrics-pane").hidden = smDraftTab !== "lyrics";
    $("sm-score-pane").hidden = smDraftTab !== "score";

    const ownsWriterDraft = !songWriterDraftKey || songWriterDraftKey === draftKey;
    $("btn-sm-undo").hidden = !songState.undo || !ownsWriterDraft;
    const suggestion = ownsWriterDraft ? songRuns.write?.suggestion : null;
    $("sm-suggestion-banner").hidden = !suggestion;
    if (suggestion) {
      $("sm-suggestion-preview").textContent = `${suggestion.description || ""}\n\n${suggestion.lyrics || ""}`.trim();
    }

    // Structure pills & section inserts
    const sections = parseLyricStructure($("sm-lyrics").value);
    $("sm-structure-pills").replaceChildren(...sections.map((sec) => h("span", {class: "badge soft", text: sec})));
    $("sm-section-inserts").replaceChildren(...(songBoot.sections || ["Verse", "Chorus", "Bridge", "Instrumental"]).map((sec) => h("button", {
      type: "button",
      class: "chip-btn",
      text: `+ ${sec}`,
      onclick: () => {
        const box = $("sm-lyrics");
        const cur = box.value.replace(/\s+$/, "");
        box.value = `${cur ? `${cur}\n\n` : ""}[${sec}]\n`;
        box.dispatchEvent(new Event("input", {bubbles: true}));
      },
    })));

    if (songState.check) {
      const plainCheck = songState.check.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
      $("sm-song-check").textContent = plainCheck;
      $("sm-song-check").hidden = !plainCheck;
    } else {
      $("sm-song-check").hidden = true;
    }

    if (isMusic) {
      if (!$("duck-music-path").value) {
        $("duck-music-label").textContent = activeMusicTake()?.name || "Active music take (or choose clip)";
      }
      renderSessionTakes();
    }
  };

  // Transcribe & Word Align Turns + Word Timing Inspector ---------------------
  const flattenAlignedWords = () => {
    const out = [];
    alignedLines.forEach((ln, lineIdx) => {
      (ln.words || []).forEach((w, wordIdx) => {
        out.push({...w, lineIdx, wordIdx});
      });
    });
    return out;
  };

  const selectWordByFlatIndex = (flatIdx) => {
    const all = flattenAlignedWords();
    const picked = all[flatIdx];
    if (!picked) return;
    selectedWordRef = {lineIdx: picked.lineIdx, wordIdx: picked.wordIdx};
    refreshWordInspector();
    renderAnalyzeTurns();
  };

  const refreshWordInspector = () => {
    const minusS = $("btn-nudge-start-minus");
    const plusS = $("btn-nudge-start-plus");
    const minusE = $("btn-nudge-end-minus");
    const plusE = $("btn-nudge-end-plus");

    if (!selectedWordRef || !alignedLines[selectedWordRef.lineIdx]?.words?.[selectedWordRef.wordIdx]) {
      $("al-active-word").textContent = "Click any aligned word to nudge";
      $("al-active-frame").textContent = "24 fps";
      $("al-word-start").value = "";
      $("al-word-end").value = "";
      minusS.disabled = plusS.disabled = minusE.disabled = plusE.disabled = true;
      return;
    }
    const w = alignedLines[selectedWordRef.lineIdx].words[selectedWordRef.wordIdx];
    const s = Number(w.start || 0);
    const e = Number(w.end || s + 0.1);
    $("al-active-word").textContent = `Selected: "${w.text}"`;
    $("al-active-frame").textContent = `f${Math.round(s * 24)}–f${Math.round(e * 24)}`;
    $("al-word-start").value = `${s.toFixed(2)}s`;
    $("al-word-end").value = `${e.toFixed(2)}s`;
    minusS.disabled = plusS.disabled = minusE.disabled = plusE.disabled = false;
  };

  const nudgeSelectedWord = guard(async (field, deltaSec) => {
    if (!selectedWordRef) return;
    const line = alignedLines[selectedWordRef.lineIdx];
    const word = line?.words?.[selectedWordRef.wordIdx];
    if (!word) return;
    if (field === "start") {
      word.start = Math.max(0, Number((Number(word.start || 0) + deltaSec).toFixed(3)));
      if (word.end <= word.start + 0.02) word.end = Number((word.start + 0.04).toFixed(3));
    } else {
      word.end = Math.max(Number(word.start || 0) + 0.02, Number((Number(word.end || 0) + deltaSec).toFixed(3)));
    }
    const formatted = await api.post("/align/format", {lines: alignedLines});
    alignedLines = formatted.lines || alignedLines;
    lastAlignExport = {srt: formatted.srt || "", vtt: formatted.vtt || "", json: formatted.json || ""};
    lastTranscriptExport = {srt: formatted.srt || "", vtt: formatted.vtt || ""};
    refreshWordInspector();
    renderAnalyzeTurns();
    const flatWords = flattenAlignedWords();
    const flatIdx = flatWords.findIndex((item) => item.lineIdx === selectedWordRef.lineIdx && item.wordIdx === selectedWordRef.wordIdx);
    const audioEl = $("stage-audio");
    if (unbindSync) unbindSync();
    unbindSync = AudioKit.bindWordSyncStrip($("stage-word-sync"), audioEl, flatWords, {
      selectedIndex: flatIdx,
      onWordClick: (_w, idx) => selectWordByFlatIndex(idx),
    });
  });

  const renderAnalyzeTurns = () => {
    seg(
      $("an-view-seg"),
      [["Speaker Turns", "turns"], ["Edit Text", "text"]],
      analyzeView,
      (v) => {
        analyzeView = v;
        renderAnalyzeTurns();
      },
    );
    $("an-turns-view").hidden = analyzeView !== "turns";
    $("an-text-view").hidden = analyzeView !== "text";
    $("btn-send-to-align").hidden = activeMode === "align";
    $("an-stage-heading").textContent = activeMode === "align" ? "Aligned Words & Utterances" : "Speaker Turns & Transcript";

    const box = $("an-turns-view");
    if (!alignedLines.length) {
      box.replaceChildren(h("p", {
        class: "small muted",
        text: activeMode === "align"
          ? "Switch to Edit Text to paste reference lines, or run Align Words to inspect word-by-word timing pills here."
          : "Run Transcribe to view diarized speaker turns, word durations, and one-click voice saving here.",
      }));
      return;
    }

    box.replaceChildren(...alignedLines.map((ln, lineIdx) => {
      const speakerName = ln.speaker || `Turn ${lineIdx + 1}`;
      const startSec = Number(ln.start || 0);
      const endSec = Number(ln.end || startSec);
      const words = ln.words || [];
      return h("div", {class: "turn-card"},
        h("div", {class: "row between wrap"},
          h("div", {class: "row gap-sm"},
            h("span", {class: `speaker-pill${lineIdx % 2 === 1 ? " alt" : ""}`, text: speakerName}),
            h("span", {class: "mono small muted", text: `${startSec.toFixed(2)}s → ${endSec.toFixed(2)}s`}),
          ),
          $("an-source-path").value && endSec - startSec >= 0.5 ? h("button", {
            type: "button",
            class: "btn compact",
            text: "Save as Voice",
            onclick: guard(async () => {
              const saved = await api.post("/voices/save", {
                name: `${speakerName} (${startSec.toFixed(0)}s)`,
                audio_path: $("an-source-path").value,
                start: startSec,
                end: endSec,
                transcript: ln.text || words.map((w) => w.text).join(" "),
                description: `Extracted from ${$("an-source-label").textContent}`,
                group: "Global",
              });
              boot.voices = saved.voices;
              if (saved.groups) boot.voice_groups = saved.groups;
              renderVoices(boot.voices, boot.voice_groups);
              AudioKit.notifyLibraryChanged("audio");
              toast(`Saved "${saved.saved.name}" to shared Voice Library.`);
            }),
          }) : null,
        ),
        words.length
          ? h("div", {class: "chip-row"}, words.map((w, wordIdx) => {
              const isSelected = selectedWordRef && selectedWordRef.lineIdx === lineIdx && selectedWordRef.wordIdx === wordIdx;
              const durMs = Math.max(10, Math.round((Number(w.end || 0) - Number(w.start || 0)) * 1000));
              return h("button", {
                type: "button",
                class: `word-pill${isSelected ? " is-selected" : ""}`,
                onclick: () => {
                  selectedWordRef = {lineIdx, wordIdx};
                  const audioEl = $("stage-audio");
                  if (audioEl && Number.isFinite(Number(w.start))) {
                    audioEl.currentTime = Number(w.start);
                    audioEl.play().catch(() => {});
                  }
                  if (activeMode !== "align") switchMode("align");
                  refreshWordInspector();
                  renderAnalyzeTurns();
                },
              },
              h("span", {text: String(w.text || "")}),
              h("span", {class: "mono word-ms", text: `${durMs}ms`}));
            }))
          : h("p", {class: "small", text: ln.text || ""}),
      );
    }));
  };

  // Mode Switching (Single 7-Pill Header, Zero Iframes) -----------------------
  const switchMode = (mode, pushHash = true) => {
    const previousMode = activeMode;
    if (previousMode === "transcribe" || previousMode === "align") {
      analysisDrafts[previousMode] = $("an-transcript-box").value;
    }
    activeMode = MODE_OPTIONS.some(([, id]) => id === mode) ? mode : "tts";
    if (pushHash) history.replaceState(null, "", `#${activeMode}`);
    seg($("mode-strip"), MODE_OPTIONS, activeMode, (picked) => switchMode(picked));

    $("btn-primary-label").textContent = PRIMARY_LABELS[activeMode] || "Run";
    const actionLocation = activeMode === "tts" ? "tts"
      : activeMode === "voice_design" ? "voice-design" : "default";
    const primary = $("btn-primary");
    const primaryTarget = $(`primary-${actionLocation}`);
    if (primary.parentElement !== primaryTarget) {
      primaryTarget.append(primary);
      $(`status-${actionLocation}`).append($("run-banner"));
    }

    const isSongOrMusic = activeMode === "song" || activeMode === "music";
    const isAnalyze = activeMode === "transcribe" || activeMode === "align";

    document.querySelectorAll(".mode-panel").forEach((el) => {
      const m = el.getAttribute("data-mode");
      if (m === "song_music") el.hidden = !isSongOrMusic;
      else if (m === "analyze") el.hidden = !isAnalyze;
      else el.hidden = m !== activeMode;
    });

    document.querySelectorAll(".mode-stage").forEach((el) => {
      const s = el.getAttribute("data-stage");
      if (s === "song_music") el.hidden = !isSongOrMusic;
      else if (s === "analyze") el.hidden = !isAnalyze;
      else el.hidden = s !== activeMode;
    });

    $("tr-settings-card").hidden = activeMode !== "transcribe";
    $("al-settings-card").hidden = activeMode !== "align";
    $("an-stems-box").hidden = activeMode !== "transcribe";
    $("stem-solo-seg").hidden = !(activeMode === "transcribe" && transcribeStems.vocals);

    if (isSongOrMusic && songState && smEngineOverride !== "stable_audio") {
      const useSpec = songState.brief?.use;
      const vocalsSpec = songState.brief?.vocals;
      const patch = {};
      if (activeMode === "music") {
        if (useSpec && useSpec.value !== "Background music") patch[useSpec.name] = "Background music";
        if (vocalsSpec && vocalsSpec.value === "Auto") patch[vocalsSpec.name] = "Instrumental";
      } else if (activeMode === "song") {
        if (useSpec && useSpec.value === "Background music") patch[useSpec.name] = "Full song";
      }
      if (Object.keys(patch).length) {
        songApi.post("/settings", {action: "edit", changes: patch}).then(applySongAnswer).catch(() => {});
      }
    }
    if (isSongOrMusic) renderSongMusicUI();

    if (isAnalyze) {
      $("an-transcript-box").value = analysisDrafts[activeMode];
      if (activeMode === "align" && !alignedLines.length) analyzeView = "text";
      renderAnalyzeTurns();
      refreshWordInspector();
    }

    refreshRuntimePill();
    renderRuntimeControls();
    if (activeMode === "tts" || activeMode === "voice_design" || activeMode === "sfx") {
      refreshSharedLibrary();
    }
    if (previousMode !== activeMode) {
      activeSlot = "A";
      $("use-in-tray").hidden = true;
      $("btn-use-in-toggle").setAttribute("aria-expanded", "false");
    }
    const stage = stageByMode.get(activeMode);
    const {b} = currentStageSlots();
    if (previousMode !== activeMode && b && stage?.url === b.audio_url) activeSlot = "B";
    renderSessionTakes();
    const take = selectedStageTake();
    if (stage?.url || stage?.words?.length) {
      setStageAudio(stage.url, stage.label, stage.words, stage);
    } else if (take) {
      setStageAudio(take.audio_url, take.meta, take.words || [], {title: take.title, pathHint: take.audio_path || ""});
    } else {
      setStageAudio("", "", []);
    }

    api.post("/state", {mode: activeMode}).catch(() => {});
    queueFit();
  };

  // Run Polling & Primary Execution -------------------------------------------
  let bannerHideTimer = null;

  const pollRun = async (kind, runId, onDone) => {
    const banner = $("run-banner");
    clearTimeout(bannerHideTimer);
    banner.classList.remove("is-error");
    banner.hidden = false;
    while (true) {
      const {run} = await api.request("GET", `/runs/${kind}/${runId}`);
      banner.textContent = run.status || "Working…";
      if (!run.active) {
        if (run.error) {
          banner.classList.add("is-error");
          banner.textContent = `Stopped: ${run.error}`;
          bannerHideTimer = setTimeout(() => {
            banner.hidden = true;
            banner.classList.remove("is-error");
          }, 8000);
          throw new Error(run.error);
        }
        banner.textContent = run.status || "Done.";
        bannerHideTimer = setTimeout(() => { banner.hidden = true; }, 3200);
        if (onDone && run.payload) onDone(run.payload);
        return;
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
  };

  const runPrimary = guard(async () => {
    const runMode = activeMode;
    if (activeMode === "tts") {
      const eng = boot.state.tts.engine || "breeze_tts2";
      const isQwen = eng === "qwen3_tts";
      const isDrama = eng === "drama3";
      const voiceKey = !isQwen && ttsSourceTab === "saved" ? $("tts-voice-select").value : "";
      const refPath = !isQwen && ttsSourceTab === "clone" ? $("tts-ref-path").value.trim() : "";
      const refTranscript = !isQwen && ttsSourceTab === "clone" ? $("tts-ref-transcript").value.trim() : "";
      const payload = {
        engine: eng,
        voice_key: voiceKey,
        reference_path: refPath,
        reference_transcript: refTranscript,
        instructions: $("tts-instructions").value.trim(),
        language: isQwen
          ? (boot.state.tts.qwen_language || "Auto")
          : isDrama
            ? "Auto"
            : (boot.state.tts.language || "en"),
        align_output: $("tts-align-check").checked,
        text: $("tts-text").value,
      };
      if (isDrama) {
        const isComfy = boot?.drama3_serving?.backend === "comfyui";
        payload.temperature = Number($("tts-drama3-temp").value === "" ? 1.0 : $("tts-drama3-temp").value);
        payload.top_p = Number($("tts-drama3-top-p").value === "" ? 0.9 : $("tts-drama3-top-p").value);
        payload.top_k = Number($("tts-drama3-top-k").value === "" ? 0 : $("tts-drama3-top-k").value);
        payload.seed = isComfy ? Number($("tts-drama3-seed").value === "" ? -1 : $("tts-drama3-seed").value) : -1;
      } else if (!isQwen) {
        payload.guidance_scale = Number($("tts-guidance").value === "" ? 2.5 : $("tts-guidance").value);
        payload.temperature = Number($("tts-temperature").value === "" ? 0.9 : $("tts-temperature").value);
        payload.seed = Number($("tts-seed").value === "" ? -1 : $("tts-seed").value);
      } else {
        payload.seed = -1;
      }
      const {run} = await api.post("/tts", payload);
      await pollRun("tts", run.id, (res) => {
        if (res.reference_transcript && !$("tts-ref-transcript").value) {
          $("tts-ref-transcript").value = res.reference_transcript;
        }
        if (res.recent_takes) {
          boot.state.recent_takes = res.recent_takes;
          if (res.recent_takes[0]) boot.state.ui.take_a = res.recent_takes[0].id;
        }
        if (activeMode === runMode) activeSlot = "A";
        setStageAudio(res.audio_url, `${res.backend_label} · ${res.duration_seconds}s`, res.words || [], {
          title: res.recent_takes?.[0]?.title || "Speech Take",
          pathHint: res.audio_path,
          mode: runMode,
        });
        renderSessionTakes();
      });
    } else if (activeMode === "voice_design") {
      const {run} = await api.post("/voice-design", {
        engine: boot.state.voice_design.engine,
        description: $("vd-description").value,
        preview_text: $("vd-preview-text").value,
        count: Number($("vd-count").value || 2),
      });
      await pollRun("voice_design", run.id, (res) => {
        const firstOk = (res.candidates || []).find((c) => c.audio_url);
        if (firstOk) {
          setStageAudio(firstOk.audio_url, firstOk.engine, [], {title: "Candidate 1", pathHint: firstOk.audio_path, mode: runMode});
        }
        const box = $("vd-candidates");
        box.replaceChildren(...(res.candidates || []).map((c, idx) => h("div", {class: "take-card"},
          h("div", {class: "row between"},
            h("strong", {text: `Candidate ${idx + 1}`}),
            h("span", {class: "badge soft", text: c.engine}),
          ),
          c.error
            ? h("span", {class: "small muted", text: c.error})
            : h("audio", {controls: true, src: c.audio_url, class: "mini-audio"}),
          c.audio_path && h("div", {class: "stack tight"},
            h("input", {type: "text", class: "field", placeholder: "Voice name…", id: `cand-name-${idx}`}),
            h("div", {class: "row gap-xs"},
              h("input", {
                type: "text",
                class: "field",
                list: "vd-group-list",
                value: $("vd-group")?.value || "",
                placeholder: "Group (Global)",
                id: `cand-group-${idx}`,
              }),
              h("button", {
                type: "button", class: "btn primary compact", text: "Save Voice",
                onclick: guard(async () => {
                  const nameInput = document.getElementById(`cand-name-${idx}`);
                  const groupInput = document.getElementById(`cand-group-${idx}`);
                  const targetGroup = String(groupInput?.value || $("vd-group")?.value || "Global").trim() || "Global";
                  const saved = await api.post("/voices/save", {
                    name: nameInput?.value || `Designed Voice ${idx + 1}`,
                    audio_path: c.audio_path,
                    transcript: c.transcript,
                    description: $("vd-description").value,
                    group: targetGroup,
                  });
                  boot.voices = saved.voices;
                  if (saved.groups) boot.voice_groups = saved.groups;
                  renderVoices(boot.voices, boot.voice_groups);
                  AudioKit.notifyLibraryChanged("audio");
                  toast(`Saved to ${saved.saved?.group || targetGroup}.`);
                }),
              }),
            ),
          ),
        )));
      });
    } else if (activeMode === "song" || activeMode === "music") {
      if (smEngineOverride === "stable_audio" || !songBoot) {
        const prompt = $("sm-description").value.trim();
        const {run} = await api.post("/sfx", {
          description: activeMode === "music" ? `Instrumental underscore, no vocals: ${prompt}` : prompt,
          duration: Math.min(47, Math.max(1, Number($("sm-duration").value || 30))),
          role: "bed",
          take_kind: runMode,
          variations: 2,
        });
        await pollRun("sfx", run.id, (res) => {
          if (res.recent_takes) boot.state.recent_takes = res.recent_takes;
          const first = (res.takes || []).find((t) => t.audio_url);
          if (first) {
            if (first.audio_path) {
              $("duck-music-path").value = first.audio_path;
              $("duck-music-label").textContent = "Stable Audio 3 stem";
            }
            setStageAudio(first.audio_url, `Stable Audio 3 · ${first.duration_seconds}s`, [], {title: "Underscore Stem", pathHint: first.audio_path, mode: runMode});
          }
          renderSessionTakes();
        });
        return;
      }
      clearTimeout(smSaveTimer);
      await songApi.post("/draft", {engine: songState.engine, changes: readSongDraft()});
      applySongAnswer(await songApi.post("/generate"));
    } else if (activeMode === "sfx") {
      const {run} = await api.post("/sfx", {
        description: $("sfx-description").value,
        duration: Number($("sfx-duration").value || 8),
        role: boot.state.sfx.role || "cue",
        variations: Number($("sfx-variations").value || 2),
      });
      await pollRun("sfx", run.id, (res) => {
        if (res.recent_takes) boot.state.recent_takes = res.recent_takes;
        const first = (res.takes || []).find((t) => t.audio_url);
        if (first) {
          setStageAudio(first.audio_url, `Stable Audio 3 · ${first.duration_seconds}s`, [], {title: "Variation 1", pathHint: first.audio_path, mode: runMode});
        }
        renderSessionTakes();
        const box = $("sfx-results");
        box.replaceChildren(...(res.takes || []).map((t, idx) => h("div", {class: "take-card"},
          h("div", {class: "row between"},
            h("strong", {text: `Variation ${idx + 1}`}),
            h("span", {class: "badge soft", text: t.role === "bed" ? "Ambient Bed" : "One-Shot Cue"}),
          ),
          t.audio_url ? h("audio", {controls: true, src: t.audio_url, class: "mini-audio"}) : h("span", {class: "small muted", text: t.error}),
          t.audio_path && h("div", {class: "row gap-xs"},
            h("input", {type: "text", class: "field", placeholder: "Sound name…", id: `sfx-name-${idx}`}),
            h("button", {
              type: "button", class: "btn primary compact", text: "Save",
              onclick: guard(async () => {
                const nameEl = document.getElementById(`sfx-name-${idx}`);
                const saved = await api.post("/sounds/save", {
                  name: nameEl?.value || `sound_${idx + 1}`,
                  audio_path: t.audio_path,
                  description: t.description,
                  duration: t.duration_seconds,
                });
                boot.sounds = saved.sounds;
                renderSounds(boot.sounds);
                AudioKit.notifyLibraryChanged("audio");
                toast("Saved to shared Sound Library.");
              }),
            }),
          ),
        )));
      });
    } else if (activeMode === "transcribe") {
      const srcPath = $("an-source-path").value.trim();
      if (!srcPath) return toast("Choose or upload an audio or video clip first.", true);
      const {run} = await api.post("/transcribe", {
        source_path: srcPath,
        engine: boot.state.transcribe.engine,
        language: $("tr-language").value,
        stem_separation: boot.state.transcribe.stem_separation,
        align_words: !$("tr-align-words").disabled && $("tr-align-words").checked,
      });
      await pollRun("transcribe", run.id, (res) => {
        analysisDrafts.transcribe = res.text || "";
        if (activeMode === "transcribe") $("an-transcript-box").value = analysisDrafts.transcribe;
        alignedLines = Array.isArray(res.segments) ? res.segments : [];
        selectedWordRef = null;
        analyzeView = alignedLines.length ? "turns" : "text";
        lastTranscriptExport = {srt: res.srt || "", vtt: res.vtt || ""};
        transcribeStems = {
          vocals: res.vocals_url && {url: res.vocals_url, path: res.vocals_path},
          background: res.background_url && {url: res.background_url, path: res.background_path},
          full: {url: res.source_url, path: res.source_path},
        };
        activeStemSolo = res.vocals_url ? "vocals" : "full";
        if (activeMode === "transcribe") refreshStemSoloBar();
        const playUrl = res.vocals_url || res.source_url || "";
        setStageAudio(playUrl, `${res.engine} · ${res.language || "detected"}`, res.words || [], {
          title: $("an-source-label").textContent || "Transcribed Clip",
          pathHint: transcribeStems[activeStemSolo].path,
          mode: runMode,
        });
        renderAnalyzeTurns();
      });
    } else if (activeMode === "align") {
      const srcPath = $("an-source-path").value.trim();
      if (!srcPath) return toast("Choose or upload an audio clip first.", true);
      const {run} = await api.post("/align", {
        source_path: srcPath,
        transcript: $("an-transcript-box").value,
        refine_boundaries: $("al-refine").checked,
      });
      await pollRun("align", run.id, (res) => {
        alignedLines = Array.isArray(res.lines) ? res.lines : [];
        selectedWordRef = alignedLines[0]?.words?.length ? {lineIdx: 0, wordIdx: 0} : null;
        analyzeView = alignedLines.length ? "turns" : "text";
        lastAlignExport = {srt: res.srt || "", vtt: res.vtt || "", json: res.json || ""};
        setStageAudio(res.source_url || "", `Aligned ${res.words?.length || 0} words (${res.duration_seconds}s)`, res.words || [], {
          title: $("an-source-label").textContent || "Aligned Clip",
          pathHint: res.source_path,
          selectedWordIndex: selectedWordRef ? 0 : -1,
          mode: runMode,
        });
        refreshWordInspector();
        renderAnalyzeTurns();
      });
    }
  });

  const refreshStemSoloBar = () => {
    const bar = $("stem-solo-seg");
    if (!transcribeStems.vocals) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const opts = [
      ["Vocals Solo", "vocals"],
      ...(transcribeStems.background ? [["Background", "background"]] : []),
      ...(transcribeStems.full ? [["Full Mix", "full"]] : []),
    ];
    seg(bar, opts, activeStemSolo, (picked) => {
      activeStemSolo = picked;
      const stem = transcribeStems[picked];
      const stage = stageByMode.get("transcribe");
      if (stage && stem?.url) {
        setStageAudio(stem.url, stage.label, stage.words, {...stage, pathHint: stem.path});
      }
      refreshStemSoloBar();
    });
  };

  // Initialization & Event Wiring ---------------------------------------------
  const wireDropZone = (zoneId, onFile) => {
    const zone = $(zoneId);
    if (!zone) return;
    zone.addEventListener("dragover", (ev) => { ev.preventDefault(); zone.classList.add("is-over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
    zone.addEventListener("drop", guard(async (ev) => {
      ev.preventDefault();
      zone.classList.remove("is-over");
      const file = ev.dataTransfer?.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      const up = await api.post("/upload", fd, {form: true});
      onFile(up);
      toast(`Attached ${up.name}`);
    }));
  };

  const init = guard(async () => {
    applyTheme();
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    try {
      new MutationObserver(() => applyTheme()).observe(window.parent.document.body, {attributes: true, attributeFilter: ["class"]});
    } catch { /* standalone */ }
    new MutationObserver(queueFit).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"]});
    window.addEventListener("resize", queueFit);

    const [audioBoot, maybeSongBoot] = await Promise.all([
      api.request("GET", "/boot"),
      songApi.request("GET", "/boot").catch(() => null),
    ]);
    boot = audioBoot;
    if (maybeSongBoot) {
      songBoot = maybeSongBoot;
      songState = maybeSongBoot.state;
      songRuns = maybeSongBoot.runs || {};
    }

    // Header popovers
    const togglePopover = (btn, panel) => {
      const open = panel.hidden;
      panel.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      queueFit();
    };
    $("btn-runtime-pill").addEventListener("click", () => {
      renderRuntimeControls();
      togglePopover($("btn-runtime-pill"), $("runtime-popover"));
    });
    $("btn-close-runtime").addEventListener("click", () => {
      $("runtime-popover").hidden = true;
      $("btn-runtime-pill").setAttribute("aria-expanded", "false");
      queueFit();
    });
    $("btn-open-system").addEventListener("click", () => openSystem((msg) => toast(msg)));
    $("btn-use-in-toggle").addEventListener("click", () => togglePopover($("btn-use-in-toggle"), $("use-in-tray")));

    // Runtime popover event listeners
    $("breeze-comfy-model").addEventListener("change", guard(async (ev) => {
      Object.assign(boot.breeze_serving, await api.post("/serving/breeze", {comfy_model: ev.target.value}));
      renderRuntimeControls();
      refreshRuntimePill();
    }));
    $("breeze-sleep-mode").addEventListener("change", guard(async (ev) => {
      Object.assign(boot.breeze_serving, await api.post("/serving/breeze", {sleep_mode: ev.target.value}));
      renderRuntimeControls();
    }));
    $("drama3-model-select").addEventListener("change", guard(async (ev) => {
      Object.assign(boot.drama3_serving, await api.post("/serving/drama3", {
        backend: boot.drama3_serving.backend,
        model: ev.target.value,
        comfy_experts: boot.drama3_serving.comfy_experts,
      }));
      renderRuntimeControls();
      refreshRuntimePill();
    }));
    $("drama3-experts-select").addEventListener("change", guard(async (ev) => {
      Object.assign(boot.drama3_serving, await api.post("/serving/drama3", {
        backend: boot.drama3_serving.backend,
        model: boot.drama3_serving.model,
        comfy_experts: ev.target.value,
      }));
      renderRuntimeControls();
      refreshRuntimePill();
    }));

    // Hydrate saved TTS fields before rendering adapted UI
    ttsSourceTab = boot.state.tts.voice_source || "saved";
    $("tts-instructions").value = boot.state.tts.instructions || "";
    $("tts-text").value = boot.state.tts.text || "";
    $("tts-guidance").value = String(boot.state.tts.guidance_scale ?? 2.5);
    $("tts-temperature").value = String(boot.state.tts.temperature ?? 0.9);
    $("tts-seed").value = String(boot.state.tts.seed ?? -1);
    $("tts-drama3-temp").value = String(boot.state.tts.drama3_temperature ?? 1.0);
    $("tts-drama3-top-p").value = String(boot.state.tts.drama3_top_p ?? 0.9);
    $("tts-drama3-top-k").value = String(boot.state.tts.drama3_top_k ?? 0);
    $("tts-drama3-seed").value = String(boot.state.tts.seed ?? -1);
    $("tts-align-check").checked = Boolean(boot.state.tts.align_output ?? true);
    refreshTtsForEngine();

    $("tts-lang-select").addEventListener("change", (ev) => {
      boot.state.tts.qwen_language = ev.target.value;
      api.post("/state", {tts: {qwen_language: ev.target.value}}).catch(() => {});
    });

    $("btn-tts-finetune").addEventListener("click", () => {
      const body = $("tts-finetune-body");
      body.hidden = !body.hidden;
      $("btn-tts-finetune").setAttribute("aria-expanded", String(!body.hidden));
      queueFit();
    });
    ["tts-guidance", "tts-temperature", "tts-seed", "tts-drama3-seed", "tts-align-check"].forEach((id) => {
      $(id).addEventListener("change", refreshFinetuneSummary);
    });
    ["tts-drama3-temp", "tts-drama3-top-p", "tts-drama3-top-k"].forEach((id) => {
      $(id).addEventListener("change", refreshTtsFinetune);
    });
    $("tts-text").addEventListener("input", refreshScriptStats);
    $("tts-voice-group").addEventListener("change", (ev) => {
      ttsVoiceGroupFilter = ev.target.value || "All";
      renderVoices(boot.voices, boot.voice_groups);
    });
    $("tts-voice-select").addEventListener("change", () => {
      boot.state.tts.voice_key = $("tts-voice-select").value;
      refreshVoicePreview();
      api.post("/state", {tts: {voice_key: boot.state.tts.voice_key}}).catch(() => {});
    });
    $("btn-jump-design").addEventListener("click", () => switchMode("voice_design"));
    $("btn-save-clone-voice").addEventListener("click", guard(async () => {
      const refPath = $("tts-ref-path").value.trim();
      if (!refPath) return toast("Attach a reference audio clip first.", true);
      const defaultName = ($("tts-ref-label").textContent || "Cloned Voice").replace(/\.[^.]+$/, "").slice(0, 48);
      const name = prompt("Name this voice for the shared Voice Library (used by Audio Studio & Soundstage):", defaultName);
      if (!name || !name.trim()) return;
      const saved = await api.post("/voices/save", {
        name: name.trim(),
        audio_path: refPath,
        transcript: $("tts-ref-transcript").value.trim(),
        description: $("tts-instructions").value.trim(),
        group: ttsVoiceGroupFilter !== "All" ? ttsVoiceGroupFilter : "Global",
        auto_transcribe: true,
      });
      boot.voices = saved.voices;
      if (saved.groups) boot.voice_groups = saved.groups;
      boot.state.tts.voice_key = saved.saved.key;
      ttsSourceTab = "saved";
      renderVoices(boot.voices, boot.voice_groups, {bustCache: true});
      $("tts-voice-select").value = saved.saved.key;
      refreshVoicePreview(true);
      refreshTtsSourceTabs();
      AudioKit.notifyLibraryChanged("audio");
      toast(`Saved "${saved.saved.name}" to shared Voice Library.`);
    }));

    $("vd-group")?.addEventListener("change", () => {
      boot.state.voice_design.group = $("vd-group").value || "";
      api.post("/state", {voice_design: {group: boot.state.voice_design.group}}).catch(() => {});
    });

    // Voice Design trait chips
    $("vd-trait-chips").replaceChildren(...[
      "Warm baritone", "Bilingual EN/ZH", "Close studio mic", "Measured pace", "Subtle rasp",
    ].map((trait) => h("button", {
      type: "button",
      class: "chip-btn",
      text: `+ ${trait}`,
      onclick: () => {
        const box = $("vd-description");
        const cur = box.value.trim().replace(/\.$/, "");
        box.value = cur ? `${cur}, ${trait.toLowerCase()}.` : `${trait}.`;
      },
    })));

    // Voice & Sound Library Modal triggers
    const openLibraryHub = (initialTab = "voices") => {
      AudioKit.openVoicePickerModal({
        apiBase: "/audio/api",
        initialTab,
        onChanged: ({voices, groups, sounds}) => {
          if (Array.isArray(voices)) boot.voices = voices;
          if (Array.isArray(groups)) boot.voice_groups = groups;
          if (Array.isArray(sounds)) boot.sounds = sounds;
          renderVoices(boot.voices, boot.voice_groups, {bustCache: true});
          renderSounds(boot.sounds);
        },
        onSelect: (v) => {
          if (boot.state.tts.engine === "qwen3_tts") {
            boot.state.tts.engine = "breeze_tts2";
            toast("Switched TTS model to Breeze-TTS-2 for saved voice cloning.");
          }
          ttsVoiceGroupFilter = "All";
          renderVoices(boot.voices, boot.voice_groups);
          $("tts-voice-select").value = v.key;
          boot.state.tts.voice_key = v.key;
          ttsSourceTab = "saved";
          refreshVoicePreview();
          refreshTtsForEngine();
          switchMode("tts");
        },
        onSelectSound: (s) => {
          setStageAudio(`/audio/api/sounds/audio?name=${encodeURIComponent(s.name)}`, `${s.duration}s · Sound Library`, [], {
            title: s.name, pathHint: s.audio_path,
          });
        },
        onDesignNew: () => switchMode("voice_design"),
      });
    };
    $("btn-open-voice-modal").addEventListener("click", () => openLibraryHub("voices"));
    $("btn-vd-manage-voices").addEventListener("click", () => openLibraryHub("voices"));
    $("btn-sfx-open-library").addEventListener("click", () => openLibraryHub("sounds"));
    $("btn-open-library-hub").addEventListener("click", () => openLibraryHub("voices"));

    // Non-destructive Drama 3 Cue Adaptation Preview + Undo
    const renderWriterFields = () => {
      $("tts-writer-fields").replaceChildren(...boot.writer.filter((field) => field.name !== "review").map((field) => {
        const change = guard(async (event) => {
          const value = field.kind === "bool" ? event.target.checked : event.target.value;
          boot.writer = (await api.post("/writer", {[field.name]: value})).writer;
          if (field.name === "backend") renderWriterFields();
        });
        const input = field.kind === "choice"
          ? h("select", {class: "field", onchange: change},
              ...field.choices.map(([label, value]) => h("option", {value, text: label})))
          : h("input", {class: "field", type: field.kind === "bool" ? "checkbox" : field.kind,
              placeholder: field.placeholder || "", onchange: change});
        if (field.kind === "bool") input.checked = Boolean(field.value);
        else if (field.kind !== "password") input.value = field.value;
        return h("label", {class: "stack"}, h("span", {text: field.label}), input,
          field.hint && h("small", {class: "muted", text: field.hint}));
      }));
    };
    renderWriterFields();

    $("btn-adapt-drama3").addEventListener("click", guard(async () => {
      const raw = $("tts-text").value.trim();
      if (!raw) return toast("Enter a line with [delivery cues] or <whisper> tags first.", true);
      const res = await api.post("/breeze-adapt", {
        script: raw,
        language: boot.state.tts.language || "en",
      });
      const items = res.items || [];
      if (!items.length) return;
      pendingAdapt = {
        instructions: items[0].instructions || $("tts-instructions").value,
        text: items.map((it) => (items.length > 1 && it.speaker ? `${it.speaker}: ${it.text}` : it.text)).join("\n"),
        language: items[0].language || boot.state.tts.language || "en",
      };
      $("adapt-preview-dir").textContent = pendingAdapt.instructions || "(No extra direction needed)";
      $("adapt-preview-text").textContent = pendingAdapt.text;
      $("tts-adapt-banner").hidden = false;
      queueFit();
    }));

    $("btn-accept-adapt").addEventListener("click", () => {
      if (!pendingAdapt) return;
      previousTtsSnap = {
        instructions: $("tts-instructions").value,
        text: $("tts-text").value,
        language: boot.state.tts.language,
      };
      $("tts-instructions").value = pendingAdapt.instructions;
      $("tts-text").value = pendingAdapt.text;
      boot.state.tts.language = pendingAdapt.language;
      pendingAdapt = null;
      $("tts-adapt-banner").hidden = true;
      $("btn-undo-adapt").hidden = false;
      refreshLanguageAndCues();
      refreshScriptStats();
      toast("Applied Breeze-TTS-2 direction and vocal cues.");
    });

    $("btn-keep-adapt").addEventListener("click", () => {
      pendingAdapt = null;
      $("tts-adapt-banner").hidden = true;
    });

    $("btn-undo-adapt").addEventListener("click", () => {
      if (!previousTtsSnap) return;
      $("tts-instructions").value = previousTtsSnap.instructions;
      $("tts-text").value = previousTtsSnap.text;
      boot.state.tts.language = previousTtsSnap.language;
      previousTtsSnap = null;
      $("btn-undo-adapt").hidden = true;
      refreshLanguageAndCues();
      refreshScriptStats();
    });

    // Clone Audio Media & Upload Pickers
    $("tts-ref-upload").addEventListener("change", guard(async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      setCloneClip(await api.post("/upload", fd, {form: true}));
    }));
    $("btn-tts-ref-media").addEventListener("click", () => {
      AudioKit.openMediaClipModal({
        kind: "audio",
        title: "Choose Reference Voice Clip",
        sessionTakes: boot.state.recent_takes || [],
        onPick: setCloneClip,
      });
    });
    $("btn-tts-ref-stage").addEventListener("click", () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Generate or upload an audio clip first.", true);
      setCloneClip({name: stage.title, path: stage.pathHint, url: stage.url});
    });
    $("btn-clear-tts-ref").addEventListener("click", () => setCloneClip({name: "", path: "", url: ""}));
    wireDropZone("tts-clone-drop", setCloneClip);

    // Native Song & Music Bindings
    const queueSongDraftSave = () => {
      const changes = readSongDraft();
      songDrafts.set(songDraftKey(), changes);
      clearTimeout(smSaveTimer);
      if (!songBoot || !songState || smEngineOverride === "stable_audio") return;
      const engine = songState.engine;
      smSaveTimer = setTimeout(() => {
        songApi.post("/draft", {engine, changes}).then(applySongAnswer).catch(() => {});
      }, 450);
    };
    Object.values(songDraftFields).forEach((id) => $(id).addEventListener("input", queueSongDraftSave));
    $("sm-vocals").addEventListener("change", guard(async (ev) => {
      const spec = songState?.brief?.vocals;
      if (spec) applySongAnswer(await songApi.post("/settings", {action: "edit", changes: {[spec.name]: ev.target.value}}));
    }));
    $("sm-language").addEventListener("change", guard(async (ev) => {
      const spec = songState?.brief?.language;
      if (spec) applySongAnswer(await songApi.post("/settings", {action: "edit", changes: {[spec.name]: ev.target.value}}));
    }));
    $("sm-duration").addEventListener("change", guard(async (ev) => {
      const sec = Number(ev.target.value);
      const spec = songState?.brief?.duration;
      if (Number.isFinite(sec) && spec && smEngineOverride !== "stable_audio") {
        applySongAnswer(await songApi.post("/settings", {action: "edit", changes: {[spec.name]: sec}}));
      }
    }));
    $("btn-sm-clear").addEventListener("click", guard(async () => {
      const draftKey = songDraftKey();
      clearTimeout(smSaveTimer);
      songDrafts.set(draftKey, {});
      renderSongMusicUI();
      if (songBoot && smEngineOverride !== "stable_audio") applySongAnswer(await songApi.post("/empty"), draftKey);
    }));
    const startSongWriter = (path) => guard(async () => {
      if (!songBoot) return;
      const draftKey = songDraftKey();
      clearTimeout(smSaveTimer);
      await songApi.post("/draft", {engine: songState.engine, changes: readSongDraft()});
      const answer = await songApi.post(path);
      songWriterDraftKey = draftKey;
      applySongAnswer(answer);
    });
    $("btn-sm-write").addEventListener("click", startSongWriter("/write"));
    $("btn-sm-write-gen").addEventListener("click", startSongWriter("/write-generate"));
    $("btn-sm-accept").addEventListener("click", guard(async () => {
      const draftKey = songDraftKey();
      applySongAnswer(await songApi.post("/accept"), draftKey);
    }));
    $("btn-sm-keep").addEventListener("click", guard(async () => applySongAnswer(await songApi.post("/keep"))));
    $("btn-sm-undo").addEventListener("click", guard(async () => {
      const draftKey = songDraftKey();
      applySongAnswer(await songApi.post("/undo"), draftKey);
    }));
    $("tab-sm-lyrics").addEventListener("click", () => { smDraftTab = "lyrics"; renderSongMusicUI(); });
    $("tab-sm-score").addEventListener("click", () => { smDraftTab = "score"; renderSongMusicUI(); });
    $("sm-ref-upload").addEventListener("change", guard(async (ev) => {
      if (!ev.target.files?.length || !songBoot) return;
      const fd = new FormData();
      [...ev.target.files].forEach((f) => fd.append("files", f));
      applySongAnswer(await songApi.post("/references/upload", fd, {form: true}));
    }));
    let imageSearch = 0;
    const loadReferenceImages = guard(async () => {
      const search = ++imageSearch;
      const query = encodeURIComponent($("sm-image-query").value);
      const {items} = await songApi.request("GET", `/library?query=${query}&limit=60`);
      if (search !== imageSearch) return;
      $("sm-image-results").replaceChildren(...items.map((item) => h("button", {
        type: "button", class: "btn", title: item.caption,
        onclick: guard(async () => {
          applySongAnswer(await songApi.post("/references/library", {source: item.path}));
          $("sm-image-library").close();
          toast("Added image from Media library.");
        }),
      }, h("img", {src: item.thumb, alt: item.caption || "Reference image", loading: "lazy"}))));
      if (!items.length) $("sm-image-results").textContent = "No pictures match.";
    });
    $("sm-image-query").addEventListener("input", loadReferenceImages);
    $("btn-sm-ref-library").addEventListener("click", () => {
      if (!songBoot) return;
      $("sm-image-library").showModal();
      loadReferenceImages();
    });

    // Music Dialogue Ducking Controls
    const refreshDuckDepth = () => {
      $("duck-depth-badge").textContent = `Auto -${duckDepthDb} dB`;
      seg(
        $("duck-depth-seg"),
        [["-4 dB", 4], ["-6 dB", 6], ["-9 dB", 9]],
        duckDepthDb,
        (d) => { duckDepthDb = d; refreshDuckDepth(); },
      );
    };
    refreshDuckDepth();
    $("btn-duck-pick-speech").addEventListener("click", () => {
      AudioKit.openMediaClipModal({
        kind: "audio",
        title: "Choose Speech Clip",
        sessionTakes: boot.state.recent_takes || [],
        onPick: (c) => {
          $("duck-speech-path").value = c.path;
          $("duck-speech-label").textContent = c.name;
        },
      });
    });
    $("btn-duck-pick-music").addEventListener("click", () => {
      AudioKit.openMediaClipModal({
        kind: "audio",
        title: "Choose Music Cue",
        sessionTakes: [...songDisplayTakes(), ...(boot.state.recent_takes || [])],
        onPick: (c) => {
          $("duck-music-path").value = c.path;
          $("duck-music-label").textContent = c.name;
        },
      });
    });
    $("duck-speech-upload").addEventListener("change", guard(async (ev) => {
      const f = ev.target.files?.[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      const up = await api.post("/upload", fd, {form: true});
      $("duck-speech-path").value = up.path;
      $("duck-speech-label").textContent = up.name;
    }));
    $("duck-music-upload").addEventListener("change", guard(async (ev) => {
      const f = ev.target.files?.[0];
      if (!f) return;
      const fd = new FormData();
      fd.append("file", f);
      const up = await api.post("/upload", fd, {form: true});
      $("duck-music-path").value = up.path;
      $("duck-music-label").textContent = up.name;
    }));
    let mixing = false;
    $("btn-duck-mix").addEventListener("click", guard(async () => {
      if (mixing) return;
      mixing = true;
      $("btn-duck-mix").disabled = true;
      try {
        const {run} = await api.post("/music/duck", {
          speech_path: $("duck-speech-path").value.trim(),
          music_path: $("duck-music-path").value.trim() || activeMusicTake()?.path || "",
          duck_depth_db: duckDepthDb,
        });
        await pollRun("music_duck", run.id, (res) => {
          if (res.recent_takes) boot.state.recent_takes = res.recent_takes;
          setStageAudio(res.audio_url, `Ducked -${res.duck_depth_db} dB`, [], {
            title: `Ducked Mix (-${res.duck_depth_db} dB)`,
            pathHint: res.audio_path,
            mode: "music",
          });
          renderSessionTakes();
          toast("Mixed dialogue with ducked instrumental underscore.");
        });
      } finally {
        mixing = false;
        $("btn-duck-mix").disabled = false;
      }
    }));

    // SFX Controls
    const renderSfxControls = () => {
      seg(
        $("sfx-role-seg"),
        [["Ambient Bed (Loop)", "bed"], ["One-Shot Cue", "cue"]],
        boot.state.sfx.role || "cue",
        (role) => {
          boot.state.sfx.role = role;
          renderSfxControls();
        },
      );
      seg(
        $("sfx-len-presets"),
        [["4s", 4], ["8s", 8], ["16s", 16], ["30s", 30]],
        Number($("sfx-duration").value || 8),
        (sec) => {
          $("sfx-duration").value = String(sec);
          renderSfxControls();
        },
      );
    };
    renderSfxControls();
    $("sfx-starters").replaceChildren(...[
      ["Coastal rain", "Heavy coastal rain pattering on a tin roof, distant low harbor foghorn, crisp droplets, no music."],
      ["Gravel footsteps", "Four unhurried footsteps crunching on wet coastal gravel, clean close stereo foley."],
      ["Airlock latch", "Heavy steel bulkhead latch release followed by a short pneumatic pressure hiss."],
    ].map(([lbl, prompt]) => h("button", {
      type: "button", class: "chip-btn", text: lbl,
      onclick: () => { $("sfx-description").value = prompt; },
    })));

    // Shared Source Clip + Transcribe & Word Align Controls
    const renderAnalyzeControls = () => {
      const engine = boot.state.transcribe.engine;
      $("tr-language").disabled = engine !== "qwen3_asr";
      $("tr-align-words").disabled = engine === "moss_diarize";
      seg(
        $("tr-stems-seg"),
        boot.stem_modes.map((m) => [STEM_LABELS[m.id] || m.label, m.id]),
        boot.state.transcribe.stem_separation || "off",
        (id) => {
          boot.state.transcribe.stem_separation = id;
          renderAnalyzeControls();
        },
      );
      $("tr-engine-cards").replaceChildren(...boot.asr_engines.map((e) => {
        const [title, tag, desc] = ASR_ENGINE_COPY[e.id] || [e.label, "Ready", ""];
        const active = boot.state.transcribe.engine === e.id;
        return h("button", {
          type: "button",
          class: "asr-card",
          "aria-pressed": String(active),
          onclick: () => {
            boot.state.transcribe.engine = e.id;
            renderAnalyzeControls();
            refreshRuntimePill();
            renderRuntimeControls();
          },
        },
        h("div", {class: "row between", style: "width:100%"},
          h("strong", {class: "small", text: title}),
          h("span", {class: "small ink", text: tag}),
        ),
        desc ? h("span", {class: "small muted", text: desc}) : null);
      }));
    };
    renderAnalyzeControls();

    $("an-upload").addEventListener("change", guard(async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      setAnalyzeClip(await api.post("/upload", fd, {form: true}));
    }));
    $("btn-an-media").addEventListener("click", () => {
      AudioKit.openMediaClipModal({
        kind: "all",
        title: "Choose Audio or Video Clip",
        sessionTakes: boot.state.recent_takes || [],
        onPick: setAnalyzeClip,
      });
    });
    $("btn-an-stage").addEventListener("click", () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Generate or upload an audio clip first.", true);
      setAnalyzeClip({name: stage.title, path: stage.pathHint, url: stage.url});
    });
    $("btn-an-clear").addEventListener("click", () => setAnalyzeClip({name: "", path: "", url: ""}));
    wireDropZone("an-source-drop", setAnalyzeClip);

    // Word Timing Nudges & Exports
    $("btn-nudge-start-minus").addEventListener("click", () => nudgeSelectedWord("start", -0.02));
    $("btn-nudge-start-plus").addEventListener("click", () => nudgeSelectedWord("start", 0.02));
    $("btn-nudge-end-minus").addEventListener("click", () => nudgeSelectedWord("end", -0.02));
    $("btn-nudge-end-plus").addEventListener("click", () => nudgeSelectedWord("end", 0.02));

    $("btn-send-to-align").addEventListener("click", () => {
      analysisDrafts.align = $("an-transcript-box").value;
      switchMode("align");
    });
    $("btn-stage-to-align").addEventListener("click", () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Choose a clip on stage first.", true);
      if (activeMode === "tts") {
        const take = allDisplayTakes().find((item) => item.audio_url === stage.url);
        analysisDrafts.align = take?.draft?.text || $("tts-text").value;
      }
      switchMode("align");
      setAnalyzeClip({name: stage.title, path: stage.pathHint, url: stage.url});
    });
    $("btn-stage-to-music").addEventListener("click", () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Choose a clip on stage first.", true);
      $("duck-speech-path").value = stage.pathHint;
      $("duck-speech-label").textContent = stage.title;
      switchMode("music");
    });

    $("btn-export-srt").addEventListener("click", () => {
      downloadText("captions.srt", activeMode === "align" ? (lastAlignExport.srt || lastTranscriptExport.srt) : (lastTranscriptExport.srt || lastAlignExport.srt));
    });
    $("btn-export-vtt").addEventListener("click", () => {
      downloadText("captions.vtt", activeMode === "align" ? (lastAlignExport.vtt || lastTranscriptExport.vtt) : (lastTranscriptExport.vtt || lastAlignExport.vtt));
    });
    $("btn-export-json").addEventListener("click", () => {
      downloadText("aligned_words.json", lastAlignExport.json, "application/json");
    });

    // Global Run, Interrupt, Cross-Workspace Links & Ctrl+Enter
    renderVoices(boot.voices, boot.voice_groups);
    renderSounds(boot.sounds);

    // Live sync with Soundstage Voice Library across tabs/iframes
    AudioKit.onLibraryChanged(() => refreshSharedLibrary({force: true}));
    window.addEventListener("focus", () => refreshSharedLibrary());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refreshSharedLibrary();
    });

    $("btn-primary").addEventListener("click", runPrimary);
    $("btn-interrupt").addEventListener("click", guard(async () => {
      if (activeMode === "music" && mixing) {
        toast((await api.post("/interrupt", {kind: "music_duck"})).message);
        return;
      }
      if ((activeMode === "song" || activeMode === "music") && songBoot && smEngineOverride !== "stable_audio") {
        const ans = await songApi.post("/interrupt");
        if (ans.message) toast(ans.message);
        applySongAnswer(ans);
        return;
      }
      const res = await api.post("/interrupt", {kind: activeMode});
      toast(res.message);
    }));

    document.querySelectorAll("[data-open-task]").forEach((btn) => {
      btn.addEventListener("click", () => openStudio(btn.getAttribute("data-open-task")));
    });
    document.querySelectorAll("[data-open-video]").forEach((btn) => {
      btn.addEventListener("click", () => openStudio("Video", btn.getAttribute("data-open-video")));
    });

    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter" && !ev.repeat) {
        ev.preventDefault();
        runPrimary();
      }
    });

    const initialHash = location.hash.replace(/^#/, "");
    switchMode(initialHash || boot.state.mode || "tts", false);
  });

  init();
})();
