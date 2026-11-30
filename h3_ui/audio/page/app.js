"use strict";
(() => {
  const {$, h, createToast, createClient, seg, openStudio} = window.H3PageCommon;
  const AudioKit = window.H3AudioKit;
  const {toast, guard} = createToast();
  const api = createClient("/audio/api");

  const MODE_OPTIONS = [
    ["TTS", "tts"],
    ["Voice Design", "voice_design"],
    ["Song", "song"],
    ["Music", "music"],
    ["Sound Effects", "sfx"],
    ["Transcribe", "transcribe"],
    ["Word Align", "align"],
  ];

  const PRIMARY_LABELS = {
    tts: "Synthesize Speech",
    voice_design: "Audition Voices",
    sfx: "Generate SFX",
    transcribe: "Transcribe Audio",
    align: "Run Word Align",
  };

  let boot = null;
  let activeMode = "tts";
  let lastTranscriptExport = {srt: "", vtt: ""};
  let lastAlignExport = {srt: "", vtt: "", json: ""};
  let unbindSync = null;

  const syncThemeFromShell = () => {
    try {
      const saved = localStorage.getItem("h3_studio_theme");
      if (saved === "dark" || saved === "light") {
        document.documentElement.setAttribute("data-theme", saved);
      }
    } catch { /* ignore */ }
  };

  const downloadText = (filename, content, mime = "text/plain;charset=utf-8") => {
    if (!content) return toast("Run generation first to export.", true);
    const blob = new Blob([content], {type: mime});
    const url = URL.createObjectURL(blob);
    const a = h("a", {href: url, download: filename});
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const setStageAudio = (url, label, words = [], pathHint = "") => {
    const audioEl = $("stage-audio");
    if (url) audioEl.src = url;
    $("stage-meta").textContent = label || "Ready";
    if (pathHint) $("duck-speech-path").value = pathHint;
    if (unbindSync) unbindSync();
    unbindSync = AudioKit.bindWordSyncStrip($("stage-word-sync"), audioEl, words);
  };

  const renderVoices = (voices = []) => {
    const select = $("tts-voice-select");
    select.replaceChildren(
      h("option", {value: "", text: "Custom / Plain / Reference file below"}),
      ...voices.map((v) => h("option", {
        value: v.key,
        text: `${v.group !== "Global" ? v.group + " / " : ""}${v.name}`,
      })),
    );
    $("voices-count-label").textContent = `${voices.length} saved`;
    const grid = $("saved-voices-grid");
    grid.replaceChildren(...voices.map((v) => h("div", {class: "take-card"},
      h("div", {class: "row between"},
        h("strong", {text: v.name}),
        h("span", {class: "badge soft", text: v.group}),
      ),
      h("span", {class: "small muted", text: v.description || v.transcript}),
      h("audio", {controls: true, preload: "none", src: `/audio/api/voices/audio?key=${encodeURIComponent(v.key)}`, style: "width:100%;height:32px"}),
      h("div", {class: "row between"},
        h("button", {
          type: "button", class: "btn compact", text: "Use in TTS",
          onclick: () => {
            select.value = v.key;
            switchMode("tts");
          },
        }),
        h("button", {
          type: "button", class: "btn compact", text: "Delete",
          onclick: guard(async () => {
            const res = await api.post("/voices/delete", {key: v.key});
            boot.voices = res.voices;
            renderVoices(boot.voices);
          }),
        }),
      ),
    )));
  };

  const renderSounds = (sounds = []) => {
    const grid = $("saved-sounds-grid");
    grid.replaceChildren(...sounds.map((s) => h("div", {class: "take-card"},
      h("div", {class: "row between"},
        h("strong", {text: s.name}),
        h("span", {class: "badge soft mono", text: `${s.duration}s`}),
      ),
      h("span", {class: "small muted", text: s.description}),
      h("audio", {controls: true, preload: "none", src: `/audio/api/sounds/audio?name=${encodeURIComponent(s.name)}`, style: "width:100%;height:32px"}),
      h("button", {
        type: "button", class: "btn compact", text: "Delete",
        onclick: guard(async () => {
          const res = await api.post("/sounds/delete", {name: s.name});
          boot.sounds = res.sounds;
          renderSounds(boot.sounds);
        }),
      }),
    )));
  };

  const refreshRuntimePill = () => {
    if (!boot) return;
    const eng = boot.state.tts.engine;
    if (eng === "breeze_tts2") {
      $("runtime-pill").textContent = `Breeze-TTS-2 · ${boot.breeze_serving.backend_label}`;
      $("breeze-license-badge").hidden = false;
      $("breeze-runtime-box").hidden = false;
      $("breeze-runtime-note").textContent = boot.breeze_serving.active_model_label;
    } else if (eng === "drama3") {
      $("runtime-pill").textContent = `Drama 3 · ${boot.drama3_serving.backend_label}`;
      $("breeze-license-badge").hidden = true;
      $("breeze-runtime-box").hidden = true;
    } else {
      $("runtime-pill").textContent = "Qwen3-TTS · audio-tools-venv";
      $("breeze-license-badge").hidden = true;
      $("breeze-runtime-box").hidden = true;
    }
  };

  const switchMode = (mode, pushHash = true) => {
    activeMode = MODE_OPTIONS.some(([, id]) => id === mode) ? mode : "tts";
    if (pushHash) history.replaceState(null, "", `#${activeMode}`);
    seg($("mode-strip"), MODE_OPTIONS, activeMode, (picked) => switchMode(picked));

    const isSongOrMusic = activeMode === "song" || activeMode === "music";
    $("song-embed-wrap").hidden = !isSongOrMusic;
    $("music-duck-bar").hidden = activeMode !== "music";
    $("studio-workarea").hidden = isSongOrMusic;
    $("btn-primary").hidden = isSongOrMusic;
    if (!isSongOrMusic) {
      $("btn-primary-label").textContent = PRIMARY_LABELS[activeMode] || "Run";
    }

    document.querySelectorAll(".mode-panel").forEach((el) => {
      el.hidden = el.getAttribute("data-mode") !== activeMode;
    });
    document.querySelectorAll(".mode-stage").forEach((el) => {
      el.hidden = el.getAttribute("data-stage") !== activeMode;
    });
    api.post("/state", {mode: activeMode}).catch(() => {});
  };

  const pollRun = async (kind, runId, onDone) => {
    const banner = $("run-banner");
    banner.hidden = false;
    while (true) {
      const {run} = await api.request("GET", `/runs/${kind}/${runId}`);
      banner.textContent = run.status || "Working…";
      if (run.done) {
        if (run.error) {
          banner.hidden = true;
          throw new Error(run.error);
        }
        banner.textContent = run.status || "Done.";
        setTimeout(() => { banner.hidden = true; }, 3500);
        if (onDone) onDone(run.payload || {});
        return;
      }
      await new Promise((r) => setTimeout(r, 1100));
    }
  };

  const runPrimary = guard(async () => {
    if (activeMode === "tts") {
      const payload = {
        engine: boot.state.tts.engine,
        voice_key: $("tts-voice-select").value,
        reference_path: $("tts-ref-path").value.trim(),
        reference_transcript: $("tts-ref-transcript").value.trim(),
        instructions: $("tts-instructions").value.trim(),
        language: $("tts-language").value,
        guidance_scale: Number($("tts-guidance").value || 2.5),
        align_output: $("tts-align-check").checked,
        text: $("tts-text").value,
      };
      const {run} = await api.post("/tts", payload);
      await pollRun("tts", run.id, (res) => {
        if (res.reference_transcript && !$("tts-ref-transcript").value) {
          $("tts-ref-transcript").value = res.reference_transcript;
        }
        setStageAudio(res.audio_url, `${res.backend_label} · ${res.duration_seconds}s`, res.words || [], res.audio_path);
      });
    } else if (activeMode === "voice_design") {
      const {run} = await api.post("/voice-design", {
        engine: boot.state.voice_design.engine,
        description: $("vd-description").value,
        preview_text: $("vd-preview-text").value,
        count: Number($("vd-count").value || 2),
      });
      await pollRun("voice_design", run.id, (res) => {
        const box = $("vd-candidates");
        box.replaceChildren(...(res.candidates || []).map((c, idx) => h("div", {class: "take-card"},
          h("strong", {text: `Candidate ${idx + 1} · ${c.engine}`}),
          c.error
            ? h("span", {class: "small muted", text: c.error})
            : h("audio", {controls: true, src: c.audio_url, style: "width:100%;height:32px"}),
          c.audio_path && h("div", {class: "row gap-sm"},
            h("input", {type: "text", class: "field", placeholder: "Voice name…", id: `cand-name-${idx}`}),
            h("button", {
              type: "button", class: "btn primary compact", text: "Save",
              onclick: guard(async () => {
                const nameInput = document.getElementById(`cand-name-${idx}`);
                const saved = await api.post("/voices/save", {
                  name: nameInput?.value || `Designed Voice ${idx + 1}`,
                  audio_path: c.audio_path,
                  transcript: c.transcript,
                  description: $("vd-description").value,
                  group: $("vd-group").value || "Global",
                });
                boot.voices = saved.voices;
                renderVoices(boot.voices);
                toast("Saved to Unified Voice Library.");
              }),
            }),
          ),
        )));
      });
    } else if (activeMode === "sfx") {
      const {run} = await api.post("/sfx", {
        description: $("sfx-description").value,
        duration: Number($("sfx-duration").value || 8),
        role: $("sfx-role").value,
        variations: Number($("sfx-variations").value || 2),
      });
      await pollRun("sfx", run.id, (res) => {
        const first = (res.takes || []).find((t) => t.audio_url);
        if (first) setStageAudio(first.audio_url, `Stable Audio 3 · ${first.duration_seconds}s`, []);
        const box = $("sfx-results");
        box.replaceChildren(...(res.takes || []).map((t, idx) => h("div", {class: "take-card"},
          h("div", {class: "row between"},
            h("strong", {text: `Variation ${idx + 1}`}),
            h("span", {class: "badge soft", text: t.role}),
          ),
          t.audio_url ? h("audio", {controls: true, src: t.audio_url, style: "width:100%;height:32px"}) : h("span", {text: t.error}),
          t.audio_path && h("div", {class: "row gap-sm"},
            h("input", {type: "text", class: "field", placeholder: "Sound name…", id: `sfx-name-${idx}`}),
            h("button", {
              type: "button", class: "btn primary compact", text: "Save",
              onclick: guard(async () => {
                const nameEl = document.getElementById(`sfx-name-${idx}`);
                const saved = await api.post("/sounds/save", {
                  name: nameEl?.value || `sfx_${idx + 1}`,
                  audio_path: t.audio_path,
                  description: t.description,
                  duration: t.duration_seconds,
                });
                boot.sounds = saved.sounds;
                renderSounds(boot.sounds);
                toast("Saved to Unified Sound Library.");
              }),
            }),
          ),
        )));
      });
    } else if (activeMode === "transcribe") {
      const {run} = await api.post("/transcribe", {
        source_path: $("tr-source-path").value.trim(),
        engine: $("tr-engine").value,
        stem_separation: $("tr-stems").value,
        align_words: $("tr-align-words").checked,
      });
      await pollRun("transcribe", run.id, (res) => {
        $("tr-output-text").value = res.text || "";
        lastTranscriptExport = {srt: res.srt || "", vtt: res.vtt || ""};
        setStageAudio(res.vocals_url || "", `${res.engine} · ${res.language || "detected"}`, res.words || []);
      });
    } else if (activeMode === "align") {
      const {run} = await api.post("/align", {
        source_path: $("al-source-path").value.trim(),
        transcript: $("al-transcript").value,
        refine_boundaries: $("al-refine").checked,
      });
      await pollRun("align", run.id, (res) => {
        lastAlignExport = {srt: res.srt || "", vtt: res.vtt || "", json: res.json || ""};
        setStageAudio("", `Aligned ${res.words?.length || 0} words (${res.duration_seconds}s)`, res.words || []);
      });
    }
  });

  const wireUpload = (inputId, targetFieldId) => {
    $(inputId).addEventListener("change", guard(async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      const uploaded = await api.post("/upload", fd, {form: true});
      $(targetFieldId).value = uploaded.path;
      if (uploaded.url) setStageAudio(uploaded.url, uploaded.name, []);
      toast(`Uploaded ${uploaded.name}`);
    }));
  };

  const init = guard(async () => {
    syncThemeFromShell();
    boot = await api.request("GET", "/boot");

    seg(
      $("tts-engine-seg"),
      boot.speech_engines.map((e) => [e.label, e.id]),
      boot.state.tts.engine,
      (val) => {
        boot.state.tts.engine = val;
        refreshRuntimePill();
        seg($("tts-engine-seg"), boot.speech_engines.map((e) => [e.label, e.id]), val, () => {});
        initControls();
      },
    );

    const initControls = () => {
      seg(
        $("tts-engine-seg"),
        boot.speech_engines.map((e) => [e.label, e.id]),
        boot.state.tts.engine,
        (val) => {
          boot.state.tts.engine = val;
          refreshRuntimePill();
          initControls();
        },
      );
      seg(
        $("breeze-backend-seg"),
        [
          ["vLLM-Omni", "vllm_omni"],
          ["SGLang-Omni", "sglang_omni"],
          ["ComfyUI", "comfyui"],
        ],
        boot.breeze_serving.backend,
        guard(async (backend) => {
          const updated = await api.post("/serving/breeze", {backend});
          Object.assign(boot.breeze_serving, updated);
          refreshRuntimePill();
          initControls();
        }),
      );
      seg(
        $("vd-engine-seg"),
        boot.voice_design_engines.map((name) => [name.replace(" VoiceDesign", ""), name]),
        boot.state.voice_design.engine,
        (val) => {
          boot.state.voice_design.engine = val;
          initControls();
        },
      );
    };
    initControls();
    refreshRuntimePill();

    $("tr-engine").replaceChildren(...boot.asr_engines.map((e) => h("option", {value: e.id, text: e.label})));
    $("tr-stems").replaceChildren(...boot.stem_modes.map((m) => h("option", {value: m.id, text: m.label})));

    const refreshTagBar = () => {
      AudioKit.renderBreezeTagBar($("tts-tagbar"), {
        language: $("tts-language").value,
        onInsert: (tag, lang) => {
          const box = $("tts-text");
          const sep = lang === "zh" ? "" : " ";
          box.value = (box.value.trim() + sep + tag).trim();
          box.focus();
        },
      });
    };
    $("tts-language").addEventListener("change", refreshTagBar);
    refreshTagBar();

    renderVoices(boot.voices);
    renderSounds(boot.sounds);

    $("btn-open-voice-modal").addEventListener("click", () => {
      AudioKit.openVoicePickerModal({
        apiBase: "/audio/api",
        onSelect: (v) => { $("tts-voice-select").value = v.key; },
      });
    });

    $("btn-adapt-drama3").addEventListener("click", guard(async () => {
      const raw = $("tts-text").value.trim();
      if (!raw) return toast("Enter a Drama 3 line with [delivery cues] first.", true);
      const res = await api.post("/breeze-adapt", {
        script: raw,
        language: $("tts-language").value,
      });
      const first = res.items?.[0];
      if (first) {
        $("tts-instructions").value = first.instructions;
        $("tts-text").value = first.text;
        $("tts-language").value = first.language;
        refreshTagBar();
        toast(`Adapted (${first.source_mode}): Voice Direction + ${first.language} tags.`);
      }
    }));

    $("btn-duck-mix").addEventListener("click", guard(async () => {
      const res = await api.post("/music/duck", {
        speech_path: $("duck-speech-path").value.trim(),
        music_path: $("duck-music-path").value.trim(),
      });
      toast("Mixed speech + ducked instrumental underscore.");
      window.open(res.audio_url, "_blank");
    }));

    $("btn-send-to-align").addEventListener("click", () => {
      $("al-source-path").value = $("tr-source-path").value;
      $("al-transcript").value = $("tr-output-text").value;
      switchMode("align");
    });

    $("btn-dl-tr-srt").addEventListener("click", () => downloadText("transcript.srt", lastTranscriptExport.srt));
    $("btn-dl-tr-vtt").addEventListener("click", () => downloadText("transcript.vtt", lastTranscriptExport.vtt));
    $("btn-dl-al-vtt").addEventListener("click", () => downloadText("aligned_words.vtt", lastAlignExport.vtt));
    $("btn-dl-al-srt").addEventListener("click", () => downloadText("aligned.srt", lastAlignExport.srt));
    $("btn-dl-al-json").addEventListener("click", () => downloadText("aligned_words.json", lastAlignExport.json, "application/json"));

    wireUpload("tts-ref-upload", "tts-ref-path");
    wireUpload("tr-upload", "tr-source-path");
    wireUpload("al-upload", "al-source-path");

    $("btn-primary").addEventListener("click", runPrimary);
    $("btn-interrupt").addEventListener("click", guard(async () => {
      const res = await api.post("/interrupt", {kind: activeMode});
      toast(res.message);
    }));

    document.querySelectorAll("[data-open-task]").forEach((btn) => {
      btn.addEventListener("click", () => openStudio(btn.getAttribute("data-open-task")));
    });

    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter" && !$("btn-primary").hidden) {
        ev.preventDefault();
        runPrimary();
      }
    });

    const initialHash = location.hash.replace(/^#/, "");
    switchMode(initialHash || boot.state.mode || "tts", false);
  });

  init();
})();
