"use strict";
(() => {
  const {$, h, createToast, createClient, seg, openStudio, openSystem, activeLlmBanner, watchGlobalLlm} = window.H3PageCommon;
  const AudioKit = window.H3AudioKit;
  const SubtitleKit = window.H3SubtitleKit;
  const {toast, guard} = createToast();
  const api = createClient("/audio/api");
  const songApi = createClient("/song/api");

  const MODE_OPTIONS = [
    ["Speech", "tts"],
    ["Voices", "voice_design"],
    ["Music", "music"],
    ["Sound FX", "sfx"],
    ["Transcribe", "transcribe"],
    ["Align words", "align"],
  ];

  // Where the single primary action docks: the foot of each tool's composer.
  const PRIMARY_SLOTS = {
    tts: "tts", voice_design: "voice-design", music: "music", sfx: "sfx",
    transcribe: "analyze", align: "analyze",
  };
  const ANALYZE_STEPS = [["1 · Transcribe", "transcribe"], ["2 · Align words", "align"]];

  const PRIMARY_LABELS = {
    tts: "Synthesize",
    voice_design: "Audition Voices",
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
      "Describe the voice and press Audition Voices. Candidates appear above to compare.",
    ],
    music: [
      "No song or music takes yet",
      "Describe a song or instrumental mood, write lyrics or keep it instrumental, then press Generate Music.",
    ],
    sfx: [
      "No sound takes yet",
      "Describe the foley cue or ambient bed and press Generate SFX.",
    ],
    transcribe: [
      "Ready to transcribe",
      "Choose an audio or video clip and press Transcribe to label speakers and timestamps.",
    ],
    align: [
      "Ready for word alignment",
      "Choose an audio clip, paste or edit the transcript, and press Align Words.",
    ],
  };

  const TTS_ENGINE_COPY = {
    zonos3_small: {
      tagline: "100+ Langs · 44.1 kHz · Apache 2.0",
      summary: "Zyphra ZONOS3-Small MoE with voice design, zero-shot cloning, CFG control, and native Drama 3 [cues] & [pause:x].",
    },
    s2_pro: {
      tagline: "80+ Languages · Lightweight 4.5B",
      summary: "Fast Fish Audio S2 Pro on SGLang-Omni with Drama 3 [delivery cues], {phonemes}, and 44.1 kHz voice cloning.",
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
    zonos3_small: ["ZONOS3-Small", "Speakers · Tags · 195-lang", "Multilingual ASR with speaker separation, optional [audio tags] for regeneration, single-call translation, and Freeform Audio QA."],
    qwen3_asr: ["Qwen3-ASR", "Fast · Clean speech", "Crisp single-speaker or quiet dialogue transcription."],
    cohere_transcribe: ["Cohere Transcribe 2.0", "OmniVAD · 10ms + Align", "2B open ASR across 14 languages with OmniVAD turn splitting and Desert Ant Align."],
    moss_diarize: ["MOSS Diarize", "Speaker turns · 90m", "Labels each speaker turn automatically across long scenes."],
    nemotron_asr: ["Nemotron 3.5", "Overlapping speech", "Handles cross-talk, background noise, and dense rooms."],
    mai_transcribe: ["MAI Transcribe 2.5", "Azure cloud · 2h", "Cloud speaker diarization & word-level timestamps via Azure Speech."],
    gemini_transcribe: ["Gemini Transcribe 1", "Google cloud · 1h / 8h", "Cloud speaker diarization & word timestamps. Free (1h) or Paid (8h)."],
  };

  const STEM_LABELS = {
    off: "Off",
    "Fast (UVR-MDX-NET)": "Fast",
    "Balanced (BS-Roformer)": "Balanced",
    "Quality (Mel-Band-Roformer)": "Quality",
    "Speech Denoise (Inworld Voice Isolator)": "Speech Denoise (Inworld)",
  };

  const STEM_HINTS = {
    off: "Use the original audio as-is.",
    "Fast (UVR-MDX-NET)": "Quick stereo music/vocal split (UVR-MDX-NET).",
    "Balanced (BS-Roformer)": "Stereo vocal/music separation (BS-Roformer).",
    "Quality (Mel-Band-Roformer)": "High-quality stereo vocal/music separation (Mel-Band-Roformer).",
    "Speech Denoise (Inworld Voice Isolator)": "48 kHz speech denoiser for noisy field audio, interviews, crowds, and reverberant rooms.",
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
  let lastAnalyzeMode = "transcribe";
  let ttsSourceTab = "saved";
  let ttsVoiceGroupFilter = "All";
  let lastLibrarySyncAt = 0;
  let duckDepthDb = 6;
  let pendingAdapt = null;
  let previousTtsSnap = null;

  let activeSlot = "A";
  let unbindSync = null;
  const stageByMode = new Map();

  // Stem solo state for Transcribe results
  let transcribeStems = {vocals: "", background: "", full: ""};
  let activeStemSolo = "vocals";

  // Aligned lines & selected word for micro-timing nudges
  let analysisClip = {path: "", name: ""};
  const translatePrefs = {
    language: "",
    translator: "",
    model: "",
    includeContext: false,
    layout: SubtitleKit ? SubtitleKit.loadPrefs().layout : "bilingual",
  };
  const emptyAnalysis = () => ({lines: [], word: null, view: "text", exports: {}, translation: null});
  const analysis = {transcribe: emptyAnalysis(), align: emptyAnalysis()};
  const analysisResult = () => analysis[activeMode];
  const exportContentFor = (ext) => {
    const res = analysisResult();
    if (!res) return "";
    if ((ext === "srt" || ext === "vtt") && res.translation && res.exports?.layout_exports) {
      return res.exports.layout_exports[translatePrefs.layout]?.[ext] || res.exports?.[ext] || "";
    }
    return res.exports?.[ext] || "";
  };
  const refreshExports = () => {
    const res = analysisResult();
    const hasTimedTranslation = Boolean(res?.translation && res?.exports?.layout_exports && Object.keys(res.exports.layout_exports).length);
    const layoutWrap = $("an-export-layout-wrap");
    if (layoutWrap) {
      layoutWrap.hidden = !hasTimedTranslation;
      if (hasTimedTranslation && SubtitleKit) {
        $("an-export-layout-picker").replaceChildren(SubtitleKit.renderLayoutPicker({
          value: translatePrefs.layout,
          onChange: (next) => {
            translatePrefs.layout = next;
            refreshExports();
          },
        }));
      }
    }
    for (const ext of ["srt", "vtt", "json"]) {
      $("btn-export-" + ext).disabled = !exportContentFor(ext);
    }
  };
  const analysisDrafts = {transcribe: "", align: ""};

  // Frame height ------------------------------------------------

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
  const takes = window.H3AudioTakes;
  const takeState = () => ({
    activeMode, songState, smEngineOverride,
    recentTakes: boot?.state?.recent_takes || [],
    ui: boot?.state?.ui || {},
  });
  const songDisplayTakes = () => takes.songDisplayTakes(songState, activeMode);
  const activeMusicTake = () => smEngineOverride !== "stable_audio"
    ? songState?.takes?.items?.[songState.takes.a]
    : null;

  const allDisplayTakes = () => takes.displayTakes(takeState());
  const currentStageSlots = () => takes.stageSlots(takeState());
  const selectedStageTake = () => takes.selectedStageTake(takeState(), activeSlot);

  const setStageAudio = (url, label, words = [], {title = "Active Take", pathHint = "", selectedWordIndex = -1, mode = activeMode} = {}) => {
    stageByMode.set(mode, {url, label, words, title, pathHint, selectedWordIndex});
    if (mode !== activeMode) return;
    const emptyEl = $("stage-empty");
    const loadedEl = $("stage-loaded");
    const audioEl = $("stage-audio");
    const empty = !url && !words?.length;
    if (unbindSync) unbindSync();
    unbindSync = null;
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
    unbindSync = AudioKit.bindWordSyncStrip($("stage-word-sync"), audioEl, words, {
      selectedIndex: selectedWordIndex,
      onWordClick: (_w, flatIdx) => selectWordByFlatIndex(flatIdx),
    });
  };

  let showAllTakes = false;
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
    const visible = takes.filter((take, index) => showAllTakes || index < 6 || take.id === a?.id || take.id === b?.id);
    const more = $("btn-all-takes");
    more.hidden = takes.length <= 6 || (!showAllTakes && visible.length === takes.length);
    more.textContent = showAllTakes ? "Show fewer takes" : "Show all " + takes.length + " takes";
    more.setAttribute("aria-expanded", String(showAllTakes));
    grid.replaceChildren(...visible.map((tk) => {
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
                  const eng = boot?.state?.tts?.engine || "zonos3_small";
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
    if (!boot) return "zonos3_small";
    if (activeMode === "tts") return boot.state.tts.engine || "zonos3_small";
    if (activeMode === "voice_design") {
      const vd = String(boot.state.voice_design.engine || "").toLowerCase();
      if (vd.includes("zonos")) return "zonos3_small";
      if (vd.includes("drama")) return "drama3";
      return "qwen3_tts";
    }
    return null;
  };

  const refreshRuntimePill = () => {
    if (!boot) return;
    const pillLabel = $("runtime-pill-label");
    const speechEng = activeSpeechEngine();
    if (speechEng === "zonos3_small") {
      pillLabel.textContent = `ZONOS3-Small · ${boot.zonos3_serving.backend_label}`;
    } else if (speechEng === "s2_pro") {
      pillLabel.textContent = "S2 Pro · SGLang-Omni";
    } else if (speechEng === "drama3") {
      pillLabel.textContent = `Drama 3 · ${boot.drama3_serving.backend_label}`;
    } else if (speechEng === "qwen3_tts") {
      pillLabel.textContent = "Qwen3-TTS · 1.7B";
    } else if (activeMode === "music") {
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
    const zonos3Wrap = $("runtime-zonos3-controls");
    const dramaWrap = $("runtime-drama3-controls");
    const infoWrap = $("runtime-info-controls");
    const titleEl = $("runtime-popover-title");

    zonos3Wrap.hidden = speechEng !== "zonos3_small";
    dramaWrap.hidden = speechEng !== "drama3";
    infoWrap.hidden = speechEng === "zonos3_small" || speechEng === "drama3";

    if (speechEng === "zonos3_small") {
      const z = boot.zonos3_serving;
      titleEl.textContent = "ZONOS3-Small runtime";
      seg(
        $("zonos3-backend-seg"),
        [
          ["zonos3-serve", "zonos3_serve"],
          ["vLLM-Omni", "vllm_omni"],
          ["SGLang-Omni", "sglang_omni"],
          ["Remote / Cloud", "remote"],
        ],
        z.backend,
        guard(async (backend) => {
          Object.assign(boot.zonos3_serving, await api.post("/serving/zonos3", {backend}));
          renderRuntimeControls();
          refreshRuntimePill();
        }),
      );
      const isNative = z.backend === "zonos3_serve";
      const isVllm = z.backend === "vllm_omni";
      $("zonos3-precision-wrap").hidden = !isNative;
      $("zonos3-endpoint-note").hidden = isNative;
      $("zonos3-license-badge").hidden = false;

      const precisions = z.precisions || [];
      $("zonos3-precision").replaceChildren(...precisions.map((p) => h("option", {
        value: p.id, selected: p.id === z.precision, text: p.label,
      })));
      $("zonos3-endpoint-note").textContent = isVllm
        ? (z.url ? `Endpoint: ${z.url}` : "Managed local vLLM-Omni (1-GPU INT8 · Blackwell / A100 / H100)")
        : (z.url ? `Endpoint: ${z.url}` : "Set endpoint URL & API key in All serving settings →");
    } else if (speechEng === "drama3") {
      const d = boot.drama3_serving;
      titleEl.textContent = "Drama 3 runtime";
      seg(
        $("drama3-backend-seg"),
        [
          ["drama3-serve", "drama3_serve"],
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
      const isNative = d.backend === "drama3_serve";
      const models = isComfy ? (d.comfy_models || []) : (isNative ? (d.native_models || d.sglang_models || []) : (d.sglang_models || []));
      $("drama3-model-select").replaceChildren(...models.map((m) => h("option", {
        value: m.id, selected: m.id === d.model, text: m.label,
      })));
      $("drama3-experts-wrap").hidden = !isComfy;
      const experts = d.experts_choices || [];
      $("drama3-experts-select").replaceChildren(...experts.map((ex) => h("option", {
        value: ex.id, selected: ex.id === d.comfy_experts, text: ex.label,
      })));
    } else if (speechEng === "s2_pro") {
      titleEl.textContent = "Fish Audio S2 Pro runtime";
      $("runtime-info-badge").textContent = "SGLang-Omni · 4.5B";
      $("runtime-info-desc").textContent = "fishaudio/s2-pro (~9.2 GB weights) served on the shared SGLang-Omni environment · Compatible with Drama 3 [cues] and {phonemes}, auto-unloads for other GPU jobs.";
    } else if (speechEng === "qwen3_tts") {
      titleEl.textContent = "Qwen3-TTS runtime";
      $("runtime-info-badge").textContent = boot.qwen_serving?.backend_label || "Resident Worker";
      $("runtime-info-desc").textContent = `${boot.qwen_serving?.active_model_label || "Qwen3-TTS 1.7B VoiceDesign (BF16)"} · Stays warm between takes and auto-unloads when other GPU jobs need VRAM.`;
    } else if (activeMode === "music") {
      titleEl.textContent = "Song & Music runtime";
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
  const {
    refreshVoicePreview,
    renderVoices,
    renderSounds,
    refreshSharedLibrary,
  } = window.H3AudioLibrary.createVoiceLibrary({
    $, h, api, toast, guard, AudioKit,
    getBoot: () => boot,
    getGroupFilter: () => ttsVoiceGroupFilter,
    setGroupFilter: (v) => { ttsVoiceGroupFilter = v; },
    setTtsSourceTab: (v) => { ttsSourceTab = v; },
    refreshTtsForEngine: (...a) => refreshTtsForEngine(...a),
    switchMode: (...a) => switchMode(...a),
    setStageAudio: (...a) => setStageAudio(...a),
  });
  // TTS Progressive Controls --------------------------------------------------
  const refreshTtsSourceTabs = () => {
    const eng = boot?.state?.tts?.engine || "zonos3_small";
    const isQwen = eng === "qwen3_tts";
    const isFish = eng === "drama3" || eng === "s2_pro";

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
      [["Saved Voice", "saved"], ["Clone Audio", "clone"], [isFish ? "Auto Voice" : "Voice Design", "preset"]],
      ttsSourceTab,
      (val) => {
        ttsSourceTab = val;
        refreshTtsSourceTabs();
        if (val === "saved") refreshSharedLibrary();
        queueFit();
      },
    );
    $("tts-preset-desc").textContent = eng === "s2_pro"
      ? "No reference clip — Fish Audio S2 Pro speaks with its default voice and inline [cues]."
      : (eng === "drama3"
        ? "No reference clip — Drama 3 invents a voice matching your delivery direction and inline [cues]."
        : "No reference clip — ZONOS3-Small designs a voice directly from your direction below, or uses its default voice.");
    $("tts-source-saved").hidden = ttsSourceTab !== "saved";
    $("tts-source-clone").hidden = ttsSourceTab !== "clone";
    $("tts-source-preset").hidden = ttsSourceTab !== "preset";
  };

  const refreshTtsEngineMeta = () => {
    const eng = boot?.state?.tts?.engine || "zonos3_small";
    const info = TTS_ENGINE_COPY[eng] || TTS_ENGINE_COPY.zonos3_small;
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
    const eng = boot?.state?.tts?.engine || "zonos3_small";
    const sync = $("tts-align-check").checked;
    const syncLabel = sync ? "Sync on" : "Sync off";

    if (eng === "zonos3_small") {
      const t = $("tts-temperature").value || "0.75";
      const s = Number($("tts-seed").value ?? -1);
      const cfgs = [
        Number($("tts-ref-cfg")?.value || 1) > 1 ? `ref ${$("tts-ref-cfg").value}` : "",
        Number($("tts-inst-cfg")?.value || 1) > 1 ? `inst ${$("tts-inst-cfg").value}` : "",
        Number($("tts-tag-cfg")?.value || 1) > 1 ? `tag ${$("tts-tag-cfg").value}` : "",
      ].filter(Boolean);
      const cfgPart = cfgs.length ? ` · CFG ${cfgs.join("/")}` : "";
      $("tts-finetune-summary").textContent = `T ${t}${cfgPart} · ${s < 0 ? "Auto seed" : `Seed ${s}`} · ${syncLabel}`;
    } else if (eng === "drama3" || eng === "s2_pro") {
      const preset = activeDrama3Preset();
      const t = $("tts-drama3-temp").value || (eng === "s2_pro" ? "0.8" : "1.0");
      const p = $("tts-drama3-top-p").value || (eng === "s2_pro" ? "0.8" : "0.9");
      const k = $("tts-drama3-top-k").value || (eng === "s2_pro" ? "30" : "0");
      const allowSeed = eng === "s2_pro" || boot?.drama3_serving?.backend === "comfyui" || boot?.drama3_serving?.backend === "drama3_serve";
      const s = Number($("tts-drama3-seed").value ?? -1);
      const base = preset || `${t} / ${p} / k${k}`;
      const seedPart = allowSeed && s >= 0 ? ` · Seed ${s}` : "";
      $("tts-finetune-summary").textContent = `${base}${seedPart} · ${syncLabel}`;
    } else {
      $("tts-finetune-summary").textContent = `Default sampling · ${syncLabel}`;
    }
  };

  const refreshTtsFinetune = () => {
    const eng = boot?.state?.tts?.engine || "zonos3_small";
    const isZonos = eng === "zonos3_small";
    const isFish = eng === "drama3" || eng === "s2_pro";
    const isQwen = eng === "qwen3_tts";

    $("tts-zonos3-params").hidden = !isZonos;
    $("tts-drama3-params").hidden = !isFish;
    $("tts-qwen-params-note").hidden = !isQwen;

    if (isFish) {
      const allowSeed = eng === "s2_pro" || boot?.drama3_serving?.backend === "comfyui" || boot?.drama3_serving?.backend === "drama3_serve";
      $("tts-drama3-seed-wrap").hidden = !allowSeed;
      $("tts-drama3-sglang-seed-note").hidden = allowSeed;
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
    const eng = boot?.state?.tts?.engine || "zonos3_small";
    const isZonos = eng === "zonos3_small";
    const isFish = eng === "drama3" || eng === "s2_pro";
    const isQwen = eng === "qwen3_tts";

    $("tts-lang-seg").hidden = true;
    $("tts-lang-select").hidden = !isQwen;
    $("tts-lang-auto-badge").hidden = !(isFish || isZonos);

    const dirLabel = $("tts-direction-label");
    const dirNote = $("tts-direction-note");
    const dirInput = $("tts-instructions");
    const startersBox = $("tts-tone-starters");
    const scriptSub = $("tts-script-subtitle");
    const scriptBox = $("tts-text");
    const scriptHint = $("tts-script-hint");
    const tagbar = $("tts-tagbar");
    const qwenTip = $("tts-qwen-script-tip");

    if (isZonos) {
      dirLabel.textContent = "Voice design / delivery instructions";
      dirNote.textContent = "Optional · steers timbre, delivery & studio acoustics";
      dirInput.placeholder = "e.g. Close miked delivery at full bandwidth in a professional recording studio, warm measured cadence.";

      const starters = [
        ["Studio close-mic", "Close miked delivery at full bandwidth in a professional recording studio."],
        ["Quiet urgency", "Speak with quiet urgency and restrained tension, slowing before the final clause."],
        ["Warm documentary", "Calm, grounded documentary cadence with warm resonance and unhurried pauses."],
        ["ASMR whisper", "Whispering, close to the mic asmr speaker."],
      ];
      startersBox.replaceChildren(...starters.map(([label, text]) => h("button", {
        type: "button",
        class: "chip-btn",
        text: label,
        onclick: () => { dirInput.value = text; },
      })));

      tagbar.hidden = false;
      qwenTip.hidden = true;
      scriptSub.textContent = "ZONOS3-Small · Drama 3 [cues], [pause:x] & freeform [tags] auto-handled";
      scriptBox.placeholder = "We thought the signal faded in nineteen ninety-eight. [sighs] Yet every winter solstice, [hushed, uneasy] channel four wakes up.";
      scriptHint.textContent = "Insert [cues] inline · Drama 3 markup (<whisper>, <#0.8#>, [laughs]) is adapted automatically.";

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
    } else if (isFish) {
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
      scriptSub.textContent = eng === "s2_pro"
        ? "Fish Audio S2 Pro · Inline [cues] & {phonemes} (4.5B · Drama 3 compatible)"
        : "Drama 3 · Inline [cues], <scoped> tags & {phonemes}";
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
    const eng = boot?.state?.tts?.engine || "zonos3_small";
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
    const display = name || (path ? path.split(/[\\/]/).pop() : "No clip selected");
    if (path !== analysisClip.path) {
      analysisClip = {path, name: display};
      for (const mode of ["transcribe", "align"]) {
        analysis[mode] = emptyAnalysis();
        setStageAudio(url || "", "Source clip", [], {title: display, pathHint: path, mode});
      }
      analysisDrafts.transcribe = "";
      if (activeMode === "transcribe") $("an-transcript-box").value = "";
      transcribeStems = {vocals: "", background: "", full: url ? {url, path} : ""};
      activeStemSolo = "full";
      $("stem-solo-seg").hidden = true;
      if (analysisResult()) {
        renderAnalyzeTurns();
        refreshWordInspector();
        renderTranslateControls();
      }
      refreshExports();
    }
    $("an-source-label").textContent = display;
    $("an-source-hint").textContent = path ? "Ready for transcription & word alignment" : "Upload, pick from Media, or use your active stage take";
    $("btn-an-clear").hidden = !path;
  };

  // Native Song & Music Integration (/song/api + Stable Audio 3) --------------
  const songDraftKey = (engine = smEngineOverride || songState?.engine || "stable_audio") => engine;

  const readSongDraft = () => Object.fromEntries(
    Object.entries(songDraftFields).map(([key, id]) => [key, $(id).value]),
  );

  const applySongAnswer = (ans, draftKey) => {
    if (!ans) return;
    if (ans.state) songState = ans.state;
    if (ans.runs) songRuns = ans.runs;
    if (draftKey && ans.state?.draft) songDrafts.set(draftKey, ans.state.draft);
    if (activeMode === "music") renderSongMusicUI();
    if (Object.values(songRuns).some((r) => r?.active)) pollSongRuns();
  };

  const refreshSongRun = () => {
    const run = songRuns.generate?.active ? songRuns.generate : songRuns.write;
    $("song-run-banner").hidden = !run?.active;
    $("song-run-status").textContent = run?.active ? "Song & Music · " + (run.status || "Working…") : "";
    $("btn-interrupt-song").hidden = !songRuns.generate?.active;
    $("rail-badge-music").hidden = !run?.active;
  };

  const pollSongRuns = async () => {
    if (songPolling || !songBoot) return;
    songPolling = true;
    const banner = $("song-run-banner");
    refreshSongRun();
    try {
      while (true) {
        await new Promise((r) => setTimeout(r, 1000));
        const ans = await songApi.request("GET", "/run?state=true");
        const writer = songRuns.write;
        applySongAnswer(ans, writer?.active && !ans.runs?.write?.active && !ans.runs?.write?.suggestion
          ? songWriterDraftKey : undefined);
        const activeRun = Object.values(songRuns).find((r) => r?.active);
        refreshSongRun();
        if (!activeRun) {
          const {a} = currentStageSlots();
          if (a && activeMode === "music") {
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
    const isStable = smEngineOverride === "stable_audio" || !songBoot;
    $("sm-song-controls").hidden = isStable;

    const engineChoices = songBoot
      ? [
          ...songBoot.engines.map((e) => [e.label.replace("MiniMax ", "").replace(" V1 ", " "), e.id]),
          ["Stable Audio 3", "stable_audio"],
        ]
      : [["Stable Audio 3", "stable_audio"]];
    const currentEngine = isStable ? "stable_audio" : (songState?.engine || "music");
    const draftKey = songDraftKey(currentEngine);
    if (!songDrafts.has(draftKey)) {
      songDrafts.set(draftKey, !isStable ? songState?.draft || {} : {});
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
        renderSessionTakes();
        refreshRuntimePill();
        renderRuntimeControls();
        return;
      }
      smEngineOverride = null;
      applySongAnswer(await songApi.post("/settings", {action: "engine", changes: {engine: picked}}));
      renderSessionTakes();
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
    $("sm-model-range").textContent = songState.engine === "yue2"
      ? "Score + up to 15m"
      : songState.engine === "ace_music_flash"
        ? "Score + up to 10m"
        : "Up to 5m";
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

    // Vocals, Language & Made for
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
    const useSpec = songState.brief?.use;
    $("sm-use-wrap").hidden = !useSpec;
    if (useSpec) {
      $("sm-use").replaceChildren(...useSpec.choices.map(([lbl, val]) => h("option", {
        value: val, selected: val === useSpec.value, text: lbl,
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
    const hasScoreTab = songState.engine === "yue2" || songState.engine === "ace_music_flash";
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

    if (!$("duck-music-path").value) {
      $("duck-music-label").textContent = activeMusicTake()?.name || "Active music take (or choose clip)";
    }
    renderSessionTakes();
  };

  // Transcribe & Word Align Turns + Word Timing Inspector ---------------------
  const {
    flattenAlignedWords,
    selectWordByFlatIndex,
    refreshWordInspector,
    nudgeSelectedWord,
    renderAnalyzeTurns,
  } = window.H3AudioAlign.createAlignUI({
    $, h, seg, api, toast, guard, AudioKit,
    getBoot: () => boot,
    getActiveMode: () => activeMode,
    switchMode: (...a) => switchMode(...a),
    renderVoices,
    getAlignedLines: () => analysisResult()?.lines || [],
    setAlignedLines: (lines) => { analysisResult().lines = lines; },
    getSelectedWordRef: () => analysisResult()?.word,
    setSelectedWordRef: (word) => { if (analysisResult()) analysisResult().word = word; },
    getAnalyzeView: () => analysisResult()?.view || "text",
    setAnalyzeView: (view) => { analysisResult().view = view; },
    getResult: analysisResult,
    getSourcePath: () => analysisClip.path,
    setExports: (formatted) => {
      analysisResult().exports = formatted;
      refreshExports();
    },
    onTranslationEdited: () => {
      const cur = analysisResult();
      if (!cur?.translation) return;
      const hasSpeakers = cur.lines.some((ln) => String(ln.speaker || "").trim());
      const translatedText = cur.lines
        .map((ln) => {
          const body = String(ln.translation || "").trim();
          if (!body) return "";
          return hasSpeakers ? `${ln.speaker || "Speaker"}: ${body}` : body;
        })
        .filter(Boolean)
        .join("\n");
      cur.translation.text = translatedText;
      $("an-translation-box").value = translatedText;
      if (cur.lines.some((ln) => "start" in ln && "end" in ln)) {
        api.post("/align/format", {lines: cur.lines}).then((formatted) => {
          if (analysisResult() !== cur) return;
          cur.exports = {...cur.exports, ...formatted};
          refreshExports();
        }).catch(() => {});
      }
    },
    rebindSyncStrip: (flatWords, flatIdx, onSelect) => {
      const stage = stageByMode.get(activeMode);
      if (stage) Object.assign(stage, {words: flatWords, selectedWordIndex: flatIdx});
      const audioEl = $("stage-audio");
      if (unbindSync) unbindSync();
      unbindSync = AudioKit.bindWordSyncStrip($("stage-word-sync"), audioEl, flatWords, {
        selectedIndex: flatIdx,
        onWordClick: (_w, idx) => onSelect(idx),
      });
    },
  });
  // Mode Switching (grouped tool rail, zero iframes) --------------------------
  const navModeFor = (mode) => (mode === "transcribe" || mode === "align" ? "analyze" : mode);
  const renderModeRail = () => {
    const current = navModeFor(activeMode);
    document.querySelectorAll("[data-nav-mode]").forEach((btn) => {
      const on = btn.getAttribute("data-nav-mode") === current;
      if (on) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
  };
  const switchMode = (mode, pushHash = true) => {
    const previousMode = activeMode;
    if (previousMode === "transcribe" || previousMode === "align") {
      analysisDrafts[previousMode] = $("an-transcript-box").value;
    }
    const normalizedMode = mode === "song" ? "music" : mode;
    activeMode = MODE_OPTIONS.some(([, id]) => id === normalizedMode) ? normalizedMode : "tts";
    if (pushHash) history.replaceState(null, "", `#${activeMode}`);
    const isAnalyze = activeMode === "transcribe" || activeMode === "align";
    if (isAnalyze) lastAnalyzeMode = activeMode;
    renderModeRail();
    if (isAnalyze) seg($("an-step-seg"), ANALYZE_STEPS, activeMode, (picked) => switchMode(picked));

    const primary = $("btn-primary");
    const primaryTarget = $(`primary-${PRIMARY_SLOTS[activeMode] || "tts"}`);
    if (primary.parentElement !== primaryTarget) {
      primaryTarget.append(primary);
    }
    syncPrimaryButton();

    document.querySelectorAll(".mode-panel").forEach((el) => {
      const m = el.getAttribute("data-mode");
      if (m === "analyze") el.hidden = !isAnalyze;
      else el.hidden = m !== activeMode;
    });

    document.querySelectorAll(".mode-stage").forEach((el) => {
      const s = el.getAttribute("data-stage");
      if (s === "analyze") el.hidden = !isAnalyze;
      else el.hidden = s !== activeMode;
    });

    $("tr-settings-card").hidden = activeMode !== "transcribe";
    $("al-settings-card").hidden = activeMode !== "align";
    $("an-stems-box").hidden = activeMode !== "transcribe";
    $("stem-solo-seg").hidden = !(activeMode === "transcribe" && transcribeStems.vocals);

    if (activeMode === "music") renderSongMusicUI();

    if (isAnalyze) {
      $("an-transcript-box").value = analysisDrafts[activeMode];
      refreshExports();
      renderAnalyzeTurns();
      refreshWordInspector();
      renderTranslateControls();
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
  const runLabels = {
    tts: "speech synthesis", voice_design: "voice design", sfx: "Stable Audio generation",
    music_duck: "dialogue mix", transcribe: "transcription", align: "word alignment",
    translate: "translation", analyze: "audio analysis",
  };
  const PRIMARY_BUSY_LABELS = {
    tts: "Synthesizing…", voice_design: "Designing…", sfx: "Generating…",
    music: "Generating…", music_duck: "Mixing…", transcribe: "Transcribing…", align: "Aligning…",
  };
  const activeAudioRuns = new Map();
  const pendingPrimaryKinds = new Set();
  const primaryRunKind = (mode = activeMode) => (
    mode === "music" && (smEngineOverride === "stable_audio" || !songBoot) ? "sfx" : mode
  );
  function syncPrimaryButton() {
    const primary = $("btn-primary");
    const labelEl = $("btn-primary-label");
    if (!primary || !labelEl) return;
    const kind = primaryRunKind(activeMode);
    const busy = pendingPrimaryKinds.has(kind) || activeAudioRuns.has(kind);
    primary.disabled = busy;
    primary.setAttribute("aria-busy", String(busy));
    labelEl.textContent = busy
      ? (PRIMARY_BUSY_LABELS[activeMode] || "Working…")
      : (PRIMARY_LABELS[activeMode] || "Run");
  }
  const pollRun = async (kind, runId, onDone) => {
    const endpoint = "/runs/" + kind + "/" + runId;
    const label = runLabels[kind] || kind || "task";
    const status = h("span", {role: "status", text: "Queued · " + label});
    const cancel = h("button", {
      type: "button", class: "btn compact", text: "Cancel " + label,
      onclick: guard(async () => {
        cancel.disabled = true;
        try {
          toast((await api.post(endpoint + "/interrupt")).message);
        } finally {
          cancel.disabled = false;
        }
      }),
    });
    const row = h("div", {class: "status-banner row between wrap gap-sm"}, status, cancel);
    $("audio-runs").append(row);
    activeAudioRuns.set(kind, runId);
    syncPrimaryButton();
    try {
      let failures = 0;
      while (true) {
        let run;
        try {
          ({run} = await api.request("GET", endpoint));
          failures = 0;
        } catch (error) {
          if (++failures >= 3) throw error;
          status.textContent = "Reconnecting · " + label;
        }
        if (run) {
          const message = label[0].toUpperCase() + label.slice(1) + " · " + (run.error || run.status || "Working…");
          if (!run.active) {
            if (run.error) throw new Error(message);
            if (run.payload) await onDone?.(run.payload);
            toast(message);
            return;
          }
          if (status.textContent !== message) status.textContent = message;
        }
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    } finally {
      row.remove();
      if (activeAudioRuns.get(kind) === runId) activeAudioRuns.delete(kind);
      syncPrimaryButton();
    }
  };

  const runPrimary = guard(async () => {
    const runMode = activeMode;
    const kind = primaryRunKind(runMode);
    if (pendingPrimaryKinds.has(kind) || activeAudioRuns.has(kind)) return;
    pendingPrimaryKinds.add(kind);
    syncPrimaryButton();
    try {
      if (activeMode === "tts") {
      const eng = boot.state.tts.engine || "zonos3_small";
      const isQwen = eng === "qwen3_tts";
      const isFish = eng === "drama3" || eng === "s2_pro";
      const voiceKey = !isQwen && ttsSourceTab === "saved" ? $("tts-voice-select").value : "";
      const refPath = !isQwen && ttsSourceTab === "clone" ? $("tts-ref-path").value.trim() : "";
      const refTranscript = !isQwen && ttsSourceTab === "clone" ? $("tts-ref-transcript").value.trim() : "";
      const payload = {
        engine: eng,
        voice_key: voiceKey,
        reference_path: refPath,
        reference_transcript: refTranscript,
        instructions: $("tts-instructions").value.trim(),
        language: isQwen ? (boot.state.tts.qwen_language || "Auto") : "Auto",
        align_output: $("tts-align-check").checked,
        text: $("tts-text").value,
      };
      if (isFish) {
        const allowSeed = eng === "s2_pro" || boot?.drama3_serving?.backend === "comfyui" || boot?.drama3_serving?.backend === "drama3_serve";
        payload.temperature = Number($("tts-drama3-temp").value === "" ? (eng === "s2_pro" ? 0.8 : 1.0) : $("tts-drama3-temp").value);
        payload.top_p = Number($("tts-drama3-top-p").value === "" ? (eng === "s2_pro" ? 0.8 : 0.9) : $("tts-drama3-top-p").value);
        payload.top_k = Number($("tts-drama3-top-k").value === "" ? (eng === "s2_pro" ? 30 : 0) : $("tts-drama3-top-k").value);
        payload.seed = allowSeed ? Number($("tts-drama3-seed").value === "" ? -1 : $("tts-drama3-seed").value) : -1;
      } else if (!isQwen) {
        payload.reference_cfg = Number($("tts-ref-cfg")?.value || 1.0);
        payload.instruction_cfg = Number($("tts-inst-cfg")?.value || 1.0);
        payload.tag_cfg = Number($("tts-tag-cfg")?.value || 1.0);
        payload.temperature = Number($("tts-temperature").value === "" ? 0.75 : $("tts-temperature").value);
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
        isolate_voice: Boolean($("vd-isolate-voice")?.checked),
      });
      await pollRun("voice_design", run.id, (res) => {
        const cands = res.candidates || [];
        const recIdx = typeof res.recommended_index === "number" && cands[res.recommended_index]?.audio_url
          ? res.recommended_index
          : cands.findIndex((c) => c.audio_url);
        if (recIdx >= 0 && cands[recIdx]) {
          const picked = cands[recIdx];
          setStageAudio(picked.audio_url, picked.engine, [], {
            title: `Candidate ${recIdx + 1}`,
            pathHint: picked.audio_path,
            mode: runMode,
          });
        }
        const box = $("vd-candidates");
        box.replaceChildren(...cands.map((c, idx) => h("div", {class: "take-card"},
          h("div", {class: "row between wrap gap-xs"},
            h("div", {class: "row gap-xs"},
              h("strong", {text: `Candidate ${idx + 1}`}),
              idx === res.recommended_index && cands.filter((x) => x.audio_url).length > 1
                ? h("span", {class: "badge", text: "Best match"})
                : null,
            ),
            h("div", {class: "row gap-xs"},
              typeof c.asr_similarity === "number"
                ? h("span", {class: "badge soft mono", text: `${Math.round(c.asr_similarity * 100)}% script`})
                : null,
              h("span", {class: "badge soft", text: c.engine}),
            ),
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
    } else if (activeMode === "music") {
      if (smEngineOverride === "stable_audio" || !songBoot) {
        const prompt = $("sm-description").value.trim();
        const {run} = await api.post("/sfx", {
          description: prompt,
          duration: Math.min(47, Math.max(1, Number($("sm-duration").value || 30))),
          role: "bed",
          take_kind: "music",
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
      const clip = analysisClip;
      const srcPath = clip.path;
      if (!srcPath) return toast("Choose or upload an audio or video clip first.", true);
      const {run} = await api.post("/transcribe", {
        source_path: srcPath,
        engine: boot.state.transcribe.engine,
        language: $("tr-language").value,
        stem_separation: boot.state.transcribe.stem_separation,
        align_words: !$("tr-align-words").disabled && $("tr-align-words").checked,
        transcript_mode: $("tr-transcript-mode")?.value || "verbatim",
        use_vad: $("tr-cohere-vad") ? $("tr-cohere-vad").checked : true,
        zonos3_speaker_labels: $("tr-zonos3-speakers") ? $("tr-zonos3-speakers").checked : true,
        zonos3_pauses: $("tr-zonos3-pauses") ? $("tr-zonos3-pauses").checked : false,
        zonos3_audio_tags: $("tr-zonos3-tags") ? $("tr-zonos3-tags").checked : false,
        zonos3_translate_to: $("tr-zonos3-translate") ? $("tr-zonos3-translate").value.trim() : "",
        zonos3_context: $("tr-zonos3-context") ? $("tr-zonos3-context").value.trim() : "",
        zonos3_instructions: $("tr-zonos3-instructions") ? $("tr-zonos3-instructions").value.trim() : "",
        refine_boundaries: !$("tr-align-words").disabled && $("tr-align-words").checked
          && ($("tr-cohere-refine") ? $("tr-cohere-refine").checked : true),
        diarize_speakers: Boolean($("tr-diarize-speakers")?.checked),
        diarization_backend: $("tr-diarization-backend")?.value || "nemotron",
        separate_overlaps: Boolean($("tr-diarize-speakers")?.checked && $("tr-separate-overlaps")?.checked),
        match_voices: Boolean($("tr-diarize-speakers")?.checked && $("tr-match-voices")?.checked),
        voice_group: $("tr-voice-group")?.value || "",
        identity_scope: $("tr-identity-scope")?.value || "",
        gemini_transcribe_tier: $("tr-gemini-tier")?.value || boot.state.transcribe.gemini_transcribe_tier || "free",
      });
      await pollRun("transcribe", run.id, (res) => applyAnalysis("transcribe", clip, res));
    } else if (activeMode === "align") {
      const clip = analysisClip;
      const srcPath = clip.path;
      if (!srcPath) return toast("Choose or upload an audio clip first.", true);
      const {run} = await api.post("/align", {
        source_path: srcPath,
        transcript: $("an-transcript-box").value,
        refine_boundaries: $("al-refine").checked,
      });
      await pollRun("align", run.id, (res) => applyAnalysis("align", clip, res));
    }
    } finally {
      pendingPrimaryKinds.delete(kind);
      syncPrimaryButton();
    }
  });

  const applyAnalysis = (mode, clip, result) => {
    if (clip !== analysisClip) return;
    const isTranscript = mode === "transcribe";
    const lines = (isTranscript ? result.segments : result.lines) || [];
    const word = !isTranscript && lines[0]?.words?.length ? {lineIdx: 0, wordIdx: 0} : null;
    const hasSingleCallTranslation = Boolean(isTranscript && String(result.translated_text || "").trim());
    analysis[mode] = {
      lines,
      word,
      view: lines.length ? "turns" : "text",
      exports: result,
      translation: hasSingleCallTranslation
        ? {
            language: result.language || "Translated",
            translator: result.engine || "zonos3_small",
            text: result.translated_text,
          }
        : null,
    };
    if (isTranscript) {
      analysisDrafts.transcribe = (hasSingleCallTranslation && result.source_text)
        ? result.source_text
        : (result.text || "");
      if (activeMode === mode) $("an-transcript-box").value = analysisDrafts.transcribe;
      transcribeStems = {
        vocals: result.vocals_url && {url: result.vocals_url, path: result.vocals_path},
        background: result.background_url && {url: result.background_url, path: result.background_path},
        full: {url: result.source_url, path: result.source_path},
      };
      activeStemSolo = result.vocals_url ? "vocals" : "full";
      if (activeMode === mode) refreshStemSoloBar();
    }
    const playback = isTranscript ? transcribeStems[activeStemSolo] : {url: result.source_url, path: result.source_path};
    const label = isTranscript ? result.engine + " · " + (result.language || "detected")
      : "Aligned " + (result.words?.length || 0) + " words (" + result.duration_seconds + "s)";
    setStageAudio(playback.url || "", label, result.words || [], {
      title: clip.name, pathHint: playback.path, selectedWordIndex: word ? 0 : -1, mode,
    });
    if (activeMode === mode) {
      refreshExports();
      refreshWordInspector();
      renderAnalyzeTurns();
      renderTranslateControls();
    }
  };

  const renderTranslateControls = () => {
    if (!boot || !SubtitleKit) return;
    const gpu = !boot.workshop || Boolean(boot.local_gpu?.enabled || boot.capabilities?.features?.dub_tools);
    const langs = boot.translation_languages || [];
    const translators = boot.translation_translators || [];
    const models = boot.translation_models || [];
    const prefs = SubtitleKit.loadPrefs();
    translatePrefs.language = SubtitleKit.populateLanguageSelect(
      $("an-translate-lang"),
      langs,
      translatePrefs.language || prefs.language || boot.state?.transcribe?.translate_language || langs[0] || "",
    );
    translatePrefs.translator = SubtitleKit.resolveTranslator({
      translators,
      gpu,
      saved: translatePrefs.translator || prefs.translator || boot.state?.transcribe?.translator || "",
    });
    translatePrefs.model = SubtitleKit.resolveModel({
      models,
      saved: translatePrefs.model || prefs.model || boot.state?.transcribe?.translate_model || "",
    });
    translatePrefs.includeContext = Boolean(prefs.includeContext);

    $("an-translator-picker").replaceChildren(SubtitleKit.renderTranslatorPicker({
      gpu,
      translators,
      models,
      globalLlmSummary: boot.global_llm?.summary || "",
      translator: translatePrefs.translator,
      model: translatePrefs.model,
      includeContext: translatePrefs.includeContext,
      onChange: (next) => {
        translatePrefs.translator = next.translator;
        translatePrefs.model = next.model;
        translatePrefs.includeContext = Boolean(next.includeContext);
        renderTranslateControls();
      },
    }));

    const cur = analysisResult();
    const tr = cur?.translation || null;
    const badge = $("an-translate-badge");
    badge.hidden = !tr;
    if (tr) badge.textContent = tr.language;
    $("btn-an-translate-clear").hidden = !tr;
    $("btn-an-translate").textContent = tr ? "Re-translate" : "Translate";

    const textWrap = $("an-translation-text-wrap");
    textWrap.hidden = !tr;
    if (tr) {
      $("an-translation-lang-label").textContent = tr.language;
      $("an-translation-box").value = tr.text || "";
    } else {
      $("an-translation-box").value = "";
    }
  };

  const applyTranslation = (mode, clip, result) => {
    if (clip !== analysisClip) return;
    const cur = analysis[mode];
    if (!cur) return;
    cur.lines = result.lines || cur.lines;
    cur.translation = {
      language: result.target_language || translatePrefs.language,
      translator: result.translator || translatePrefs.translator,
      text: result.translated_text || "",
    };
    cur.exports = {
      ...cur.exports,
      ...(result.srt ? {srt: result.srt} : {}),
      ...(result.vtt ? {vtt: result.vtt} : {}),
      ...(result.json ? {json: result.json} : {}),
      ...(result.layout_exports && Object.keys(result.layout_exports).length ? {layout_exports: result.layout_exports} : {}),
    };
    if (activeMode === mode) {
      renderTranslateControls();
      refreshExports();
      renderAnalyzeTurns();
    }
    toast(`Translated ${cur.lines.length} line(s) to ${cur.translation.language}.`);
  };

  const runTranslate = guard(async () => {
    const mode = activeMode === "align" ? "align" : "transcribe";
    const clip = analysisClip;
    const cur = analysis[mode];
    const text = $("an-transcript-box").value;
    if (!cur?.lines?.length && !text.trim()) {
      return toast("Transcribe audio or enter transcript text before translating.", true);
    }
    const targetLanguage = $("an-translate-lang").value || translatePrefs.language;
    if (!targetLanguage) return toast("Choose a target language.", true);
    SubtitleKit?.savePref("language", targetLanguage);
    translatePrefs.language = targetLanguage;

    const {run} = await api.post("/translate", {
      mode,
      target_language: targetLanguage,
      translator: translatePrefs.translator,
      model: translatePrefs.model,
      include_context: translatePrefs.includeContext,
      lines: cur?.lines?.length ? cur.lines : undefined,
      text,
    });
    await pollRun("translate", run.id, (res) => applyTranslation(mode, clip, res));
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
    if (window.frameElement) document.documentElement.dataset.framed = "true";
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
    $("zonos3-precision").addEventListener("change", guard(async (ev) => {
      Object.assign(boot.zonos3_serving, await api.post("/serving/zonos3", {precision: ev.target.value}));
      renderRuntimeControls();
      refreshRuntimePill();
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
    $("tts-ref-cfg").value = String(boot.state.tts.reference_cfg ?? 1.0);
    $("tts-inst-cfg").value = String(boot.state.tts.instruction_cfg ?? 1.0);
    $("tts-tag-cfg").value = String(boot.state.tts.tag_cfg ?? 1.0);
    $("tts-temperature").value = String(boot.state.tts.temperature ?? 0.75);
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
    ["tts-ref-cfg", "tts-inst-cfg", "tts-tag-cfg", "tts-temperature", "tts-seed", "tts-drama3-seed", "tts-align-check"].forEach((id) => {
      $(id)?.addEventListener("change", refreshFinetuneSummary);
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
    if ($("vd-isolate-voice")) {
      $("vd-isolate-voice").checked = Boolean(boot.state.voice_design?.isolate_voice);
      $("vd-isolate-voice").addEventListener("change", () => {
        boot.state.voice_design.isolate_voice = Boolean($("vd-isolate-voice").checked);
        api.post("/state", {voice_design: {isolate_voice: boot.state.voice_design.isolate_voice}}).catch(() => {});
      });
    }

    // Voice Design trait chips & official Zyphra ZONOS3-Small starter presets
    $("vd-trait-chips").replaceChildren(...[
      "Warm chest baritone", "Crisp Standard Mandarin", "Close-miked dry studio", "Measured narrative pace", "Velvety breathy alto", "Subtle rasp",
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
    const vdStartersBox = $("vd-starters");
    if (vdStartersBox) {
      const VD_STARTERS = [
        {
          label: "Zyphra Demo · Whispering ASMR Explorer",
          description: "Whispering, close to the mic ASMR speaker",
          preview: "[soft inhale] The map ends here. [pause:0.5] Beyond that ridge, we're going to have to find our own way.",
        },
        {
          label: "Zyphra HF · Calm Low-Pitched Narrator",
          description: "Create a voice: a calm, low-pitched male narrator with warm chest resonance, smooth diction, and unhurried pacing.",
          preview: "Good evening. Tonight we look at the stars above the quiet desert, where the horizon stretches for a hundred miles without a single city light.",
        },
        {
          label: "Atlas Studio · Crisp Standard Mandarin Narrator",
          description: "Create a calm, composed adult female narrator speaking crisp Standard Mandarin in a smooth mid-register with unhurried audiobook pacing.",
          preview: "夜幕降临，城市的灯火逐渐亮起。微风吹过安静的街道，远处偶尔传来几声清脆的车铃，一切都显得格外平和。",
        },
        {
          label: "Atlas Studio · Lively Conversational Host",
          description: "Create a young adult podcast host in their late twenties, bright clear midrange voice, candid conversational energy, crisp articulation.",
          preview: "Welcome back to Night Signal! Today we are tracing how undersea fiber cables quietly carry almost every message across the ocean floor.",
        },
      ];
      vdStartersBox.replaceChildren(...VD_STARTERS.map((preset) => h("button", {
        type: "button",
        class: "btn quiet compact",
        style: "text-align:left;justify-content:flex-start;",
        text: preset.label,
        onclick: () => {
          $("vd-description").value = preset.description;
          $("vd-preview-text").value = preset.preview;
          const details = $("vd-starter-details");
          if (details) details.open = false;
        },
      })));
    }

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
            boot.state.tts.engine = "zonos3_small";
            toast("Switched TTS model to ZONOS3-Small for saved voice cloning.");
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
          setStageAudio(
            `/audio/api/sounds/audio?name=${encodeURIComponent(s.name)}${s.audio_version ? `&v=${encodeURIComponent(s.audio_version)}` : ""}`,
            `${s.duration}s · Sound Library`,
            [],
            {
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

    // Official ZONOS3-Small rule (`zonos3/prompt.py` & Studio `TranscribeTab.svelte`):
    // `speaker_labels` and `pauses` are mutually exclusive.
    $("tr-zonos3-speakers")?.addEventListener("change", (ev) => {
      if (ev.target.checked && $("tr-zonos3-pauses")) $("tr-zonos3-pauses").checked = false;
    });
    $("tr-zonos3-pauses")?.addEventListener("change", (ev) => {
      if (ev.target.checked && $("tr-zonos3-speakers")) $("tr-zonos3-speakers").checked = false;
    });

    // ZONOS3-Small Freeform Audio QA / Analysis presets & trigger
    const qaPresetsBox = $("tr-zonos3-qa-presets");
    if (qaPresetsBox && Array.isArray(boot.zonos3_qa_presets)) {
      qaPresetsBox.replaceChildren(...boot.zonos3_qa_presets.map((p) => h("button", {
        type: "button",
        class: "chip-btn",
        text: p.label,
        onclick: () => { $("tr-zonos3-qa-prompt").value = p.prompt; },
      })));
    }
    $("btn-zonos3-qa")?.addEventListener("click", guard(async () => {
      const srcPath = analysisClip?.path;
      if (!srcPath) return toast("Choose or upload an audio or video clip first.", true);
      const question = ($("tr-zonos3-qa-prompt")?.value || "").trim();
      if (!question) return toast("Enter a question or pick a preset first.", true);
      const statusEl = $("tr-zonos3-qa-status");
      const answerEl = $("tr-zonos3-qa-answer");
      if (statusEl) statusEl.textContent = "Analyzing with ZONOS3-Small…";
      try {
        const {run} = await api.post("/analyze", {source_path: srcPath, question});
        await pollRun("analyze", run.id, (res) => {
          if (statusEl) statusEl.textContent = `Done (${res.backend_label || "ZONOS3-Small"})`;
          if (answerEl) {
            answerEl.textContent = res.answer || "(No response)";
            answerEl.hidden = false;
          }
        });
      } catch (err) {
        if (statusEl) statusEl.textContent = "";
        throw err;
      }
    }));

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
    $("sm-use").addEventListener("change", guard(async (ev) => {
      const spec = songState?.brief?.use;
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
    $("btn-sm-duck-toggle").addEventListener("click", () => {
      const box = $("sm-duck-box");
      box.hidden = !box.hidden;
      $("btn-sm-duck-toggle").setAttribute("aria-expanded", String(!box.hidden));
      queueFit();
    });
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
      if (mixing || activeAudioRuns.has("music_duck")) return;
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
      const isCloud = engine === "mai_transcribe" || engine === "gemini_transcribe";
      $("tr-language").disabled = engine !== "qwen3_asr" && engine !== "cohere_transcribe" && !isCloud;
      $("tr-align-words").disabled = engine === "moss_diarize";
      const cloudOpts = $("tr-cloud-options");
      if (cloudOpts) cloudOpts.hidden = !isCloud;
      const geminiTierWrap = $("tr-gemini-tier-wrap");
      if (geminiTierWrap) {
        geminiTierWrap.hidden = engine !== "gemini_transcribe";
        if (engine === "gemini_transcribe") {
          const gt = boot.gemini_transcribe || {};
          const tiers = gt.tiers || [
            {key: "free", label: "Free (GEMINI_FREE_API_KEY · up to 1 hour)", env_var: "GEMINI_FREE_API_KEY", configured: !!gt.free_configured},
            {key: "paid", label: "Paid (GEMINI_API_KEY · up to 8 hours)", env_var: "GEMINI_API_KEY", configured: !!gt.paid_configured},
          ];
          const tierSel = $("tr-gemini-tier");
          const curTier = boot.state.transcribe.gemini_transcribe_tier || gt.default_tier || "free";
          if (tierSel) {
            tierSel.replaceChildren(...tiers.map((t) => h("option", {value: t.key, text: t.label})));
            tierSel.value = tiers.some((t) => t.key === curTier) ? curTier : tiers[0].key;
            boot.state.transcribe.gemini_transcribe_tier = tierSel.value;
          }
          const activeTier = tiers.find((t) => t.key === (tierSel?.value || curTier)) || tiers[0];
          const hint = $("tr-gemini-tier-hint");
          if (hint) {
            hint.textContent = activeTier.configured
              ? `Configured with ${activeTier.env_var}. Speaker diarization up to 15 min + word timestamps.`
              : `Set ${activeTier.env_var} in .env or server environment${activeTier.key === "paid" ? " (or enter a temporary Gemini key in System)" : ""}.`;
          }
        }
      }
      const maiHint = $("tr-mai-hint");
      if (maiHint) {
        maiHint.hidden = engine !== "mai_transcribe";
        if (engine === "mai_transcribe") {
          maiHint.textContent = boot.mai_configured
            ? "Azure MAI-Transcribe-2.5 is configured with maispeech_api_key. Speakers & word timestamps up to 2 hours."
            : "Requires maispeech_api_key (or MAISPEECH_API_KEY) in .env, Colab Secrets, or Modal secrets.";
        }
      }
      const zonos3Opts = $("tr-zonos3-options");
      if (zonos3Opts) zonos3Opts.hidden = engine !== "zonos3_small";
      const cohereOpts = $("tr-cohere-options");
      if (cohereOpts) cohereOpts.hidden = engine !== "cohere_transcribe";
      const cohereRefine = $("tr-cohere-refine");
      if (cohereRefine) cohereRefine.disabled = !$("tr-align-words").checked;
      const diarOpts = $("tr-diarization-options");
      const canDiarize = engine === "qwen3_asr" || engine === "cohere_transcribe";
      if (diarOpts) diarOpts.hidden = !canDiarize;
      const diarOn = Boolean(canDiarize && $("tr-diarize-speakers")?.checked);
      const diarSub = $("tr-diarization-sub");
      if (diarSub) diarSub.hidden = !diarOn;
      const weSub = $("tr-wespeaker-sub");
      if (weSub) weSub.hidden = !(diarOn && $("tr-match-voices")?.checked);
      const voiceGroupSel = $("tr-voice-group");
      if (voiceGroupSel && Array.isArray(boot.voice_groups)) {
        const currentGrp = voiceGroupSel.value;
        voiceGroupSel.replaceChildren(
          h("option", {value: "", text: "All saved voices"}),
          ...boot.voice_groups.map((grp) => h("option", {value: grp, text: grp})),
        );
        if ([...voiceGroupSel.options].some((o) => o.value === currentGrp)) voiceGroupSel.value = currentGrp;
      }
      seg(
        $("tr-stems-seg"),
        boot.stem_modes.map((m) => [STEM_LABELS[m.id] || m.label, m.id]),
        boot.state.transcribe.stem_separation || "off",
        (id) => {
          boot.state.transcribe.stem_separation = id;
          renderAnalyzeControls();
        },
      );
      const stemsHint = $("tr-stems-hint");
      if (stemsHint) {
        const mode = boot.state.transcribe.stem_separation || "off";
        stemsHint.textContent = STEM_HINTS[mode] || "";
      }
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
    renderTranslateControls();
    $("tr-align-words").addEventListener("change", renderAnalyzeControls);
    $("tr-gemini-tier")?.addEventListener("change", (ev) => {
      boot.state.transcribe.gemini_transcribe_tier = ev.target.value;
      renderAnalyzeControls();
    });
    $("tr-diarize-speakers")?.addEventListener("change", renderAnalyzeControls);
    $("tr-match-voices")?.addEventListener("change", renderAnalyzeControls);
    $("an-translate-lang")?.addEventListener("change", (ev) => {
      translatePrefs.language = ev.target.value;
      SubtitleKit?.savePref("language", ev.target.value);
    });
    $("btn-an-translate")?.addEventListener("click", runTranslate);
    $("btn-an-translate-clear")?.addEventListener("click", () => {
      const cur = analysisResult();
      if (!cur) return;
      cur.translation = null;
      cur.lines = (cur.lines || []).map(({translation: _drop, ...rest}) => rest);
      if (cur.exports?.layout_exports) delete cur.exports.layout_exports;
      renderTranslateControls();
      refreshExports();
      renderAnalyzeTurns();
    });
    $("btn-an-copy-translation")?.addEventListener("click", guard(async () => {
      const txt = $("an-translation-box").value;
      if (!txt) return;
      await navigator.clipboard.writeText(txt);
      toast("Copied translated transcript.");
    }));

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
      if (analysis.transcribe?.lines?.length) {
        const clonedLines = structuredClone(analysis.transcribe.lines);
        const firstWithWords = clonedLines.findIndex((ln) => Array.isArray(ln.words) && ln.words.length);
        analysis.align = {
          lines: clonedLines,
          word: firstWithWords >= 0 ? {lineIdx: firstWithWords, wordIdx: 0} : null,
          view: analysis.transcribe.view || "turns",
          exports: structuredClone(analysis.transcribe.exports || {}),
          translation: analysis.transcribe.translation ? structuredClone(analysis.transcribe.translation) : null,
        };
      }
      switchMode("align");
    });
    $("btn-stage-to-align").addEventListener("click", () => {
      const handoff = takes.alignmentHandoff(stageByMode.get(activeMode), activeMode, allDisplayTakes(), $("tts-text").value);
      if (!handoff) return toast("Choose a clip on stage first.", true);
      if (handoff.transcript !== undefined) analysisDrafts.align = handoff.transcript;
      switchMode("align");
      setAnalyzeClip(handoff.clip);
    });
    $("btn-stage-to-music").addEventListener("click", () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Choose a clip on stage first.", true);
      $("duck-speech-path").value = stage.pathHint;
      $("duck-speech-label").textContent = stage.title;
      $("sm-duck-box").hidden = false;
      $("btn-sm-duck-toggle").setAttribute("aria-expanded", "true");
      switchMode("music");
    });
    $("btn-stage-to-avatar")?.addEventListener("click", async () => {
      const stage = stageByMode.get(activeMode);
      if (!stage?.pathHint) return toast("Choose a clip on stage first.", true);
      const isSong = activeMode === "music" || activeMode === "song" || activeMode === "yue2";
      try {
        await api.post("/send-to-avatar", {
          audio_path: stage.pathHint,
          label: stage.title || "Audio clip",
          is_song: isSong,
          isolate_vocals: isSong,
        });
        toast(isSong ? "Sent song to Avatar Studio (vocal isolation enabled)." : "Sent clip to Avatar Studio.");
        try {
          const pick = [...window.parent.document.querySelectorAll(".h3-task-picker label")]
            .find((l) => l.textContent.trim() === "Avatar");
          pick?.querySelector("input")?.click();
        } catch { window.open("/avatar/", "_blank"); }
      } catch (err) {
        toast(err.message || "Could not send clip to Avatar Studio.", true);
      }
    });

    for (const ext of ["srt", "vtt", "json"]) {
      $("btn-export-" + ext).addEventListener("click", () => {
        const content = exportContentFor(ext);
        if (!content) return;
        const name = analysisClip.name.replace(/\.[^.]+$/, "") || "clip";
        const suffix = (ext === "srt" || ext === "vtt") && analysisResult()?.translation && translatePrefs.layout !== "original"
          ? `.${translatePrefs.layout}`
          : "";
        downloadText(name + suffix + "." + ext, content, ext === "json" ? "application/json" : undefined);
      });
    }

    // Global Run, Interrupt, Cross-Workspace Links & Ctrl+Enter
    renderVoices(boot.voices, boot.voice_groups);
    renderSounds(boot.sounds);

    // Live sync with Soundstage Voice Library across tabs/iframes
    AudioKit.onLibraryChanged(() => refreshSharedLibrary({force: true}));
    window.addEventListener("focus", () => refreshSharedLibrary());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refreshSharedLibrary();
    });

    $("btn-all-takes").addEventListener("click", () => {
      showAllTakes = !showAllTakes;
      renderSessionTakes();
    });
    $("btn-primary").addEventListener("click", runPrimary);
    document.querySelectorAll("[data-nav-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-nav-mode");
        if (target === "analyze") {
          if (navModeFor(activeMode) !== "analyze") switchMode(lastAnalyzeMode);
          return;
        }
        if (target !== activeMode) switchMode(target);
      });
    });
    $("btn-interrupt-song").addEventListener("click", guard(async () => {
      const run = songRuns.generate;
      if (!run?.active) return;
      const ans = await songApi.post("/interrupt", {run_id: run.id});
      if (ans.message) toast(ans.message);
      applySongAnswer(ans);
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
    if (Object.values(songRuns).some((run) => run?.active)) pollSongRuns();
    for (const run of Object.values(boot.runs || {})) {
      if (!run.active) continue;
      const initialClip = analysisClip;
      guard(() => pollRun(run.kind, run.id, async (result) => {
        if (run.kind === "analyze") {
          const statusEl = $("tr-zonos3-qa-status");
          const answerEl = $("tr-zonos3-qa-answer");
          if (statusEl) statusEl.textContent = `Done (${result.backend_label || "ZONOS3-Small"})`;
          if (answerEl) {
            answerEl.textContent = result.answer || "(No response)";
            answerEl.hidden = false;
          }
          return;
        }
        if (run.kind in analysis) {
          if (analysisClip === initialClip && !initialClip.path) {
            setAnalyzeClip({path: result.source_path, url: result.source_url});
          }
          if (analysisClip.path === result.source_path) applyAnalysis(run.kind, analysisClip, result);
          return;
        }
        const latest = await api.request("GET", "/boot");
        boot.state.recent_takes = latest.state.recent_takes;
        boot.state.ui.take_a = latest.state.ui.take_a;
        if (!stageByMode.get(activeMode)?.url) switchMode(activeMode, false);
        else renderSessionTakes();
      }))();
    }
  });

  init();
})();
