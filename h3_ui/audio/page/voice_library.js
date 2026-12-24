"use strict";
(() => {
  const createVoiceLibrary = (ctx) => {
    const {
      $, h, api, toast, guard, AudioKit,
      getBoot, getGroupFilter, setGroupFilter, setTtsSourceTab,
      refreshTtsForEngine, switchMode, setStageAudio,
    } = ctx;
    let lastLibrarySyncAt = 0;

    const voiceAudioUrl = (key, version = "") =>
      `/audio/api/voices/audio?key=${encodeURIComponent(key)}${version ? `&v=${encodeURIComponent(version)}` : ""}`;
    const soundAudioUrl = (name, version = "") =>
      `/audio/api/sounds/audio?name=${encodeURIComponent(name)}${version ? `&v=${encodeURIComponent(version)}` : ""}`;

    const refreshVoicePreview = () => {
      const boot = getBoot();
      const key = $("tts-voice-select").value;
      const prev = $("tts-voice-preview");
      const metaEl = $("tts-voice-meta");
      const voice = (boot?.voices || []).find((v) => v.key === key);
      if (key) {
        const nextSrc = voiceAudioUrl(key, voice?.audio_version || "");
        if (prev.dataset.src !== nextSrc) {
          prev.src = nextSrc;
          prev.dataset.src = nextSrc;
        }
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
      const boot = getBoot();
      if (Array.isArray(groups) && boot) boot.voice_groups = groups;
      const allGroups = Array.from(new Set([
        "Global",
        ...(boot?.voice_groups || []),
        ...voices.map((v) => v.group || "Global"),
      ]));
      if (getGroupFilter() !== "All" && !allGroups.includes(getGroupFilter())) {
        setGroupFilter("All");
      }
      const ttsVoiceGroupFilter = getGroupFilter();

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
      refreshVoicePreview();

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
        h("audio", {controls: true, preload: "none", src: voiceAudioUrl(v.key, v.audio_version || ""), class: "mini-audio"}),
        h("div", {class: "row between"},
          h("button", {
            type: "button", class: "btn compact", text: "Use in TTS",
            onclick: () => {
              if (boot.state.tts.engine === "qwen3_tts") {
                boot.state.tts.engine = "zonos3_small";
                toast("Switched TTS model to ZONOS3-Small for saved voice cloning.");
              }
              setGroupFilter("All");
              renderVoices(boot.voices, boot.voice_groups);
              select.value = v.key;
              setTtsSourceTab("saved");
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

    const renderSounds = (sounds = []) => {
      const boot = getBoot();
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
        h("audio", {controls: true, preload: "none", src: soundAudioUrl(s.name, s.audio_version || ""), class: "mini-audio"}),
        h("div", {class: "row between"},
          h("button", {
            type: "button", class: "btn compact", text: "Play on Stage",
            onclick: () => setStageAudio(
              soundAudioUrl(s.name, s.audio_version || ""),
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

    const refreshSharedLibrary = async ({force = false} = {}) => {
      const boot = getBoot();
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

    return {refreshVoicePreview, renderVoices, renderSounds, refreshSharedLibrary};
  };

  window.H3AudioLibrary = {createVoiceLibrary};
})();
