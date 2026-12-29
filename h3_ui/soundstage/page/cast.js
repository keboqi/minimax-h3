import {takeCompare} from "./production.js";
import {clearDblClick, createPreviewPlayer, prefersReducedMotion} from "./layout.js";

// Cast view and local controls for Soundstage.
export function createCast({state, $, h, toneColor, svg, NO_GPU, AUTO_STAGES, autoRunning, flushSlots, saveSlot, reviewSlotProposal, saveCastSettings, renderTakes, resizeSlots, deleteSlot = null, useSaved, make, chooseClip, saveToLibrary, removeClip, scriptSpeakers, NAME, TOKEN, getLibrary, previewAudio = null, ICONS = null, onCastRendered = () => {}, openAvatarPicker = null, openAddExistingCharacter = null, openAvatarCreator = null, setHostDefaultVoice = null, avatarMeta = null, avatarThumb = null, openLine = () => {}, jumpToScriptLine = () => {}, focusTimelineSpeaker = () => {}, focusTimelineSound = () => {}, lineTakes = () => [], clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`, getCastLayout = () => "split", setCastLayout = () => {}, syncFinetuneSection = () => {}, openCastGeneratorSettings = null}) {
  const preview = createPreviewPlayer(() => previewAudio);
  let slotTab = "source";
  const selectedVoiceSlots = new Set();
  const selectedSoundSlots = new Set();
  let selectedVoiceProject = null;
  const wireLimit = () => (getCastLayout() === "finetune" ? 6 : 5);
  function toggleInlinePreview(event, url) {
    event.stopPropagation();
    preview.toggle(url, renderCastLists);
  }
  function finetuneQuickBtn(kind, slot, title) {
    return h("button", {
      type: "button",
      class: "btn btn-small cast-overview-quick-btn",
      title,
      onclick: (ev) => {
        ev.stopPropagation();
        pickSlot(kind, slot);
        setCastLayout("finetune");
      },
    }, "Finetune →");
  }
  function detachSavedBanner(kind, slot, noun, name) {
    return h("div", {class: "slot-detach-banner"},
      h("span", {}, `Linked to saved ${noun} “${name}”. Detach to edit description.`),
      h("button", {type: "button", class: "btn btn-small",
        onclick: () => saveSlot(kind, slot, {source: "upload"}, {now: true})}, "Detach"));
  }
  function removeSlotBtn(noun, displayName, hasData, onRemove) {
    return h("button", {type: "button", class: "danger-link",
      onclick: () => {
        if (hasData && typeof confirm === "function" && !confirm(`Remove ${noun} slot “${displayName}”?`)) return;
        onRemove();
      }}, `Remove this ${noun} slot`);
  }
  function castRunning() { return Boolean(state.castRun?.active) || autoRunning(); }
  /** The run making the cast: a cast job, or Auto while it makes voices and sounds. */
  function castJob() {
    if (state.castRun?.active) return state.castRun;
    if (autoRunning() && state.run.stage === "cast") return {...state.run, target: "prepare"};
    return state.castRun;
  }
  function slotNote(kind, slot) {
    const run = castJob();
    return run?.slots?.[`${kind}:${slot}`] || null;
  }
  function slotWorking(kind, slot) {
    const run = state.castRun;
    if (!run?.active) return false;
    if (run.target === `${kind}:${slot}` || (kind === "voice" && run.target === `transcribe:${slot}`)) return true;
    const isBatch = run.target === "prepare" || run.target === `${kind}s`;
    return isBatch && Boolean(slotNote(kind, slot)) && !/^(Voice generated|Sound generated|Skipped)/.test(slotNote(kind, slot));
  }

  /** Each speaker's tone and script lines (with 1-based line numbers), by name, from the saved script. */
  function speakerLines() {
    const text = state.project.script.text;
    const tones = new Map(scriptSpeakers(text).map((speaker) => [speaker.name.toLowerCase(), speaker.tone]));
    const lines = new Map();
    const rawLines = text.split("\n");
    for (let i = 0; i < rawLines.length; i++) {
      const line = rawLines[i];
      const match = NAME.exec(line);
      if (!match) continue;
      const key = match[2].trim().toLowerCase();
      if (!lines.has(key)) lines.set(key, []);
      lines.get(key).push({
        lineNum: i + 1,
        text: line.slice(match[0].length).replace(TOKEN, "").replace(/\s+/g, " ").trim(),
      });
    }
    return {tones, lines};
  }

  /** Find occurrences of a sound tag in the saved script and in the spoken mix. */
  function soundOccurrences(soundName) {
    const target = String(soundName || "").trim().toLowerCase();
    if (!target) return {scriptLines: [], mixClips: []};
    const scriptLines = [];
    const rawLines = (state.project?.script?.text || "").split("\n");
    const tagRe = /<sound\b[^>]*\bname\s*=\s*["']([^"']+)["'][^>]*>/gi;
    for (let i = 0; i < rawLines.length; i++) {
      tagRe.lastIndex = 0;
      let m;
      while ((m = tagRe.exec(rawLines[i]))) {
        if (m[1].trim().toLowerCase() === target) {
          scriptLines.push({lineNum: i + 1, text: rawLines[i].trim()});
          break;
        }
      }
    }
    const mixClips = (state.project?.result?.sounds || [])
      .map((s, index) => ({...s, index}))
      .filter((s) => String(s.name || "").trim().toLowerCase() === target);
    return {scriptLines, mixClips};
  }

  /** Speech take stats per speaker from the spoken mix. */
  function speakerMixStats(speakerName) {
    const result = state.project?.result;
    if (!result?.lines?.length) return null;
    const key = String(speakerName || "").trim().toLowerCase();
    const takes = lineTakes(result);
    const matches = [];
    let flagged = 0;
    for (let i = 0; i < result.lines.length; i++) {
      if (String(result.lines[i].speaker || "").trim().toLowerCase() !== key) continue;
      const take = takes[i] || null;
      if (take?.status === "flagged") flagged += 1;
      matches.push({index: i, line: result.lines[i], take});
    }
    return {matches, flagged};
  }

  function missingItems() {
    const project = state.project;
    const voices = project.speakers.filter((speaker) => !speaker.ready && (speaker.save_name || speaker.description));
    const sounds = project.sounds.filter((sound) => !sound.ready);
    return {voices, sounds};
  }

  function pickSlot(kind, slot) {
    flushSlots();
    state.castPick = {kind, slot};
    if (getCastLayout() === "finetune") syncFinetuneSection(kind);
    renderCastLists();
    renderSlotEditor(true);
    if (getCastLayout() === "finetune") {
      const target = kind === "voice"
        ? $("cast-grid")?.querySelector?.(`.cast-card[data-speaker-slot="${slot}"]`)
        : $("sound-table")?.querySelector?.(`tr[data-sound-slot="${slot}"]`);
      target?.scrollIntoView?.({block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth"});
    }
  }

  function ensurePick() {
    const project = state.project;
    const pick = state.castPick;
    const exists = pick && (pick.kind === "voice" ? project.speakers : project.sounds).some((item) => item.slot === pick.slot);
    if (exists) return;
    const first = project.speakers.find((speaker) => !speaker.ready) ?? project.speakers[0];
    state.castPick = first ? {kind: "voice", slot: first.slot} : null;
  }

  function renderCast() {
    ensurePick();
    const settings = state.project.cast_settings;
    const select = $("speaker-group");
    const groups = getLibrary()?.groups?.length ? getLibrary().groups : [settings.speaker_group || "Global"];
    select.replaceChildren(...[...new Set([...groups, settings.speaker_group])].map((group) =>
      h("option", {value: group, selected: group === settings.speaker_group}, group)));
    renderCastLists();
    renderSlotEditor(false);
    renderGeneratorSettings();
  }

  function renderCastLists() {
    const project = state.project;
    if (selectedVoiceProject !== project?.name) {
      selectedVoiceSlots.clear();
      selectedSoundSlots.clear();
      selectedVoiceProject = project?.name || null;
    }
    const {tones, lines} = speakerLines();
    const ready = project.speakers.filter((speaker) => speaker.ready).length;
    $("voices-count").textContent = `${ready} of ${project.speakers.length} ready`;
    const described = project.speakers.filter(
      (speaker) => speaker.source !== "saved" && speaker.description?.trim() && speaker.preview_text?.trim()
    );
    const describedSlotSet = new Set(described.map((speaker) => speaker.slot));
    for (const slot of [...selectedVoiceSlots]) {
      if (!describedSlotSet.has(slot)) selectedVoiceSlots.delete(slot);
    }
    const missingDescribed = described.filter((speaker) => !speaker.ready);
    const flaggedDescribed = described.filter((speaker) => (speakerMixStats(speaker.name)?.flagged || 0) > 0);
    const batchBar = $("voices-batch-actions");
    if (batchBar) {
      const batchBtns = [];
      if (flaggedDescribed.length) {
        batchBtns.push(h("button", {
          type: "button", class: "btn btn-small btn-flag-select",
          title: "Select speakers with flagged speech takes",
          onclick: () => {
            selectedVoiceSlots.clear();
            for (const s of flaggedDescribed) selectedVoiceSlots.add(s.slot);
            renderCastLists();
          },
        }, `Select flagged (${flaggedDescribed.length})`));
      }
      if (missingDescribed.length && missingDescribed.length < described.length) {
        batchBtns.push(h("button", {
          type: "button", class: "btn btn-small",
          title: "Select described speakers without a voice clip",
          onclick: () => {
            selectedVoiceSlots.clear();
            for (const s of missingDescribed) selectedVoiceSlots.add(s.slot);
            renderCastLists();
          },
        }, `Select missing (${missingDescribed.length})`));
      }
      if (selectedVoiceSlots.size > 0) {
        batchBtns.push(h("button", {
          type: "button", class: "btn btn-small",
          onclick: () => { selectedVoiceSlots.clear(); renderCastLists(); },
        }, "Clear"));
      }
      batchBar.replaceChildren(...batchBtns);
      batchBar.hidden = batchBtns.length === 0;
    }
    const makeAllBtn = $("make-all-voices");
    if (makeAllBtn) {
      const canVoice = Boolean(state.boot.gpu || state.boot.voice_design_gpu);
      const engine = project.cast_settings?.voice_engine || "";
      const parallelCapable = engine === "Drama 3" || engine === "ZONOS3-Small" || engine === "Qwen3-TTS VoiceDesign";
      const hasPicked = selectedVoiceSlots.size > 0;
      const regenerateAll = !hasPicked && missingDescribed.length === 0;
      const count = hasPicked ? selectedVoiceSlots.size : (regenerateAll ? described.length : missingDescribed.length);
      makeAllBtn.hidden = count === 0;
      makeAllBtn.disabled = castRunning() || !canVoice;
      makeAllBtn.className = `btn btn-small${hasPicked ? " btn-primary" : ""}`;
      const parallelSuffix = parallelCapable && count > 1 ? " in parallel" : "";
      makeAllBtn.textContent = hasPicked
        ? `Generate ${count} selected${parallelSuffix}`
        : regenerateAll
          ? `Regenerate ${count} voice${count === 1 ? "" : "s"}${parallelSuffix}`
          : `Generate ${count} missing voice${count === 1 ? "" : "s"}${parallelSuffix}`;
      makeAllBtn.title = !canVoice
        ? NO_GPU
        : parallelCapable && count > 1
          ? `${engine} generates all ${count} voices concurrently.`
          : `Generate ${count} described voice${count === 1 ? "" : "s"} with ${engine || "the selected generator"}.`;
      makeAllBtn.onclick = () => {
        if (hasPicked) {
          const slots = [...selectedVoiceSlots].sort((a, b) => a - b);
          selectedVoiceSlots.clear();
          renderCastLists();
          make("voices", null, {slots});
        } else {
          make("voices", null, {regenerate_all: regenerateAll});
        }
      };
    }
    const pick = state.castPick;
    const cards = project.speakers.map((speaker) => {
      const key = speaker.name.toLowerCase();
      const tone = tones.get(key) ?? String(speaker.slot % 8);
      const count = lines.get(key)?.length ?? 0;
      const working = slotWorking("voice", speaker.slot);
      const canBatch = describedSlotSet.has(speaker.slot);
      const checked = canBatch && selectedVoiceSlots.has(speaker.slot);
      const source = speaker.source === "saved" ? `Saved voice${speaker.missing ? " (missing)" : ""}`
        : speaker.source === "clip" ? (speaker.transcript ? "Own clip · transcript ready" : "Own clip · needs a transcript")
        : speaker.description ? "Has a description" : "Needs a description";
      const isPlaying = preview.isPlaying(speaker.clip);
      const statusClass = working ? "" : speaker.needs_transcript ? "needs-transcript" : speaker.ready ? "ready" : "missing";
      const statusText = working ? "Working…" : speaker.needs_transcript ? "Needs transcript" : speaker.ready ? "Voice ready" : "No voice yet";
      const selected = pick?.kind === "voice" && pick.slot === speaker.slot;
      const mixStats = speakerMixStats(speaker.name);
      const avId = speaker.avatar?.avatar_id || "";
      const avEnabled = speaker.avatar?.enabled !== false;
      const avatarBadge = avId
        ? h("span", {class: `cast-avatar has-img${avEnabled ? "" : " is-muted"}`, "aria-hidden": "true"},
            h("img", {src: avatarThumb?.(avId), alt: "", loading: "lazy"}))
        : h("span", {class: "cast-avatar", "aria-hidden": "true"}, [...speaker.name.trim()][0] || "?");
      return h("div", {
        class: `cast-card${working ? " working" : ""}${speaker.ready ? " has-voice" : ""}${speaker.needs_transcript ? " needs-transcript" : ""}${checked ? " is-checked" : ""}`,
        style: {"--tone": toneColor(tone)},
        "data-selected": String(selected),
        "data-speaker-slot": speaker.slot,
      },
      h("button", {
        type: "button", class: "cast-card-select",
        "aria-pressed": String(selected),
        "aria-label": `Select speaker ${speaker.name} (${statusText})`,
        title: `${speaker.name} · double-click to view on Stage`,
        onclick: () => pickSlot("voice", speaker.slot),
        ondblclick: (ev) => {
          clearDblClick(ev);
          pickSlot("voice", speaker.slot);
          focusTimelineSpeaker(speaker.name);
        },
      }),
      h("span", {class: "cast-card-head"},
        canBatch ? h("input", {
          type: "checkbox",
          class: "cast-card-check",
          checked,
          "aria-label": `Select ${speaker.name} for batch voice generation`,
          title: `Select ${speaker.name} for batch voice generation`,
          onclick: (ev) => ev.stopPropagation(),
          onchange: (ev) => {
            if (ev.target.checked) selectedVoiceSlots.add(speaker.slot);
            else selectedVoiceSlots.delete(speaker.slot);
            renderCastLists();
          },
        }) : null,
        avatarBadge,
        h("span", {class: "cast-card-meta"},
          h("strong", {}, speaker.name),
          h("span", {class: "cast-card-lines"}, count ? `${count} line${count > 1 ? "s" : ""}` : "no lines")),
        speaker.clip && previewAudio ? h("button", {
          type: "button", class: `inline-play${isPlaying ? " is-playing" : ""}`,
          title: isPlaying ? `Pause ${speaker.name}` : `Play ${speaker.name}'s voice`,
          "aria-label": isPlaying ? `Pause ${speaker.name}` : `Play ${speaker.name}'s voice`,
          onclick: (ev) => toggleInlinePreview(ev, speaker.clip),
        }, ICONS ? svg(isPlaying ? ICONS.pause : ICONS.play, 12, true) : (isPlaying ? "❚❚" : "▶")) : null),
      h("span", {class: "cast-wave", "aria-hidden": "true"}),
      h("span", {class: "cast-card-badges"},
        h("span", {class: statusClass}, statusText),
        mixStats?.flagged ? h("span", {class: "cast-mix-badge is-flagged"}, `${mixStats.flagged} flagged`)
          : mixStats?.matches.length ? h("span", {class: "cast-mix-badge"}, `${mixStats.matches.length} in mix`) : null),
      h("span", {class: "note"}, working ? (slotNote("voice", speaker.slot) || "Waiting for the GPU…") : source),
      finetuneQuickBtn("voice", speaker.slot, `Finetune ${speaker.name}'s voice`));
    });
    const canAdd = project.speakers.length < state.boot.slots.voices;
    $("cast-grid").replaceChildren(
      ...cards,
      canAdd ? h("button", {type: "button", class: "cast-add", onclick: () => resizeSlots("voice", true)},
        svg("M12 5v14M5 12h14"), "Add speaker") : null,
      canAdd && openAddExistingCharacter ? h("button", {
        type: "button",
        class: "cast-add",
        title: "Cast an existing virtual host (pre-fills name, avatar & default voice)",
        onclick: () => openAddExistingCharacter(),
      }, svg("M12 5v14M5 12h14"), "Existing avatar") : null,
    );

    const sounds = project.sounds;
    const eligible = new Set(sounds.filter((sound) => sound.source !== "saved" && sound.description?.trim())
      .map((sound) => sound.slot));
    for (const slot of selectedSoundSlots) if (!eligible.has(slot)) selectedSoundSlots.delete(slot);
    const busy = castRunning() || !(state.boot.gpu || state.boot.stable_audio_gpu);
    const batch = $("sound-batch-actions");
    if (batch) {
      batch.hidden = !eligible.size;
      batch.replaceChildren(
        h("button", {type: "button", class: "btn btn-small btn-primary",
          disabled: busy || !selectedSoundSlots.size,
          onclick: () => make("sounds", null, {slots: [...selectedSoundSlots]})},
        `Regenerate selected (${selectedSoundSlots.size})`),
        h("button", {type: "button", class: "btn btn-small", disabled: busy || !eligible.size,
          title: "Regenerate all described sounds across filters, excluding library sounds",
          onclick: () => make("sounds", null, {regenerate_all: true})}, `Regenerate all (${eligible.size})`),
        selectedSoundSlots.size ? h("button", {type: "button", class: "btn btn-small",
          onclick: () => { selectedSoundSlots.clear(); renderCastLists(); }}, "Clear selection") : null);
    }
    const soundFilter = state.castSoundFilter || "all";
    const filterEl = $("cast-sound-filter");
    if (filterEl) {
      for (const btn of filterEl.querySelectorAll("button[data-sound-filter]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.soundFilter === soundFilter));
      }
    }
    const filteredSounds = sounds.filter((sound) => {
      if (soundFilter === "loop") return sound.loop === true;
      if (soundFilter === "shot") return sound.loop === false;
      if (soundFilter === "missing") return !sound.ready;
      return true;
    });
    $("sounds-count").textContent = sounds.length ? `${sounds.filter((sound) => sound.ready).length} of ${sounds.length} ready` : "";
    $("sounds-note").textContent = "Missing sounds are also made while speaking.";
    const table = $("sound-table");
    if (!sounds.length) {
      table.replaceChildren(h("tbody", {}, h("tr", {}, h("td", {class: "sounds-empty"},
        "No sounds yet. Sound tags in the script get a slot here, or add one."))));
    } else if (!filteredSounds.length) {
      table.replaceChildren(h("tbody", {}, h("tr", {}, h("td", {class: "sounds-empty"},
        "No sounds match this filter. ",
        h("button", {type: "button", class: "btn btn-small", onclick: () => { state.castSoundFilter = "all"; renderCastLists(); }}, "Show all")))));
    } else {
      table.replaceChildren(
        h("thead", {}, h("tr", {}, ["Sound", "Kind", "Length", "Clip", ""].map((label) => h("th", {scope: "col"}, label)))),
        h("tbody", {}, filteredSounds.map((sound) => {
          const selected = pick?.kind === "sound" && pick.slot === sound.slot;
          const working = slotWorking("sound", sound.slot);
          const isPlaying = preview.isPlaying(sound.clip);
          const kind = sound.loop === true ? ["kind-loop", "Loop"] : sound.loop === false ? ["kind-shot", "One-shot"] : ["kind-unused", "Not in script"];
          const occ = soundOccurrences(sound.name);
          const occCount = occ.mixClips.length || occ.scriptLines.length;
          const onRowDblClick = (ev) => {
            if (ev.target?.closest?.(".inline-play, input")) return;
            clearDblClick(ev);
            pickSlot("sound", sound.slot);
            focusTimelineSound(sound.name);
          };
          const cell = (...content) => h("td", {}, h("button", {type: "button", class: "row", tabindex: "-1",
                                                                onclick: () => pickSlot("sound", sound.slot)}, ...content));
          return h("tr", {
            "aria-selected": String(selected),
            "data-sound-slot": sound.slot,
            title: `${sound.name || `Sound ${sound.slot + 1}`} · double-click to view on Timeline`,
            ondblclick: onRowDblClick,
          },
            h("td", {}, h("div", {class: "sound-name-cell"},
              eligible.has(sound.slot) ? h("input", {
                type: "checkbox", checked: selectedSoundSlots.has(sound.slot),
                "aria-label": `Select ${sound.name} for regeneration`,
                onchange: (event) => {
                  if (event.target.checked) selectedSoundSlots.add(sound.slot);
                  else selectedSoundSlots.delete(sound.slot);
                  renderCastLists();
                },
              }) : null,
              sound.clip && previewAudio ? h("button", {
                type: "button", class: `inline-play${isPlaying ? " is-playing" : ""}`,
                title: isPlaying ? `Pause ${sound.name}` : `Play ${sound.name}`,
                "aria-label": isPlaying ? `Pause ${sound.name}` : `Play ${sound.name}`,
                onclick: (ev) => toggleInlinePreview(ev, sound.clip),
              }, ICONS ? svg(isPlaying ? ICONS.pause : ICONS.play, 12, true) : (isPlaying ? "❚❚" : "▶")) : null,
              h("button", {type: "button", class: "row", onclick: () => pickSlot("sound", sound.slot)},
                h("strong", {}, sound.name || `Sound ${sound.slot + 1}`),
                occCount > 0 ? h("span", {class: "sound-occ-count num muted"}, `×${occCount}`) : null))),
            cell(h("span", {class: `kind ${kind[0]}`}, kind[1])),
            cell(h("span", {class: "num muted"}, `${sound.duration} s`)),
            cell(h("span", {class: working ? "" : sound.ready ? "state-ready" : "state-missing"},
              working ? "Working…" : sound.ready ? (sound.source === "saved" ? "Saved sound" : "Ready") : "Missing")),
            h("td", {class: "sound-action-cell"},
              finetuneQuickBtn("sound", sound.slot, `Finetune ${sound.name || `Sound ${sound.slot + 1}`}`)));
        })));
    }
    $("add-sound").disabled = state.boot.slots.sounds != null && sounds.length >= state.boot.slots.sounds;
    onCastRendered();
  }

  function field(label, input) {
    return h("label", {class: "field"}, h("span", {class: "label"}, label), input);
  }

  function renderSlotEditor(force) {
    const box = $("slot-editor");
    // Leave the editor alone while typing, selecting, or listening to a preview clip inside it.
    if (!force && ((box.contains(document.activeElement) && document.activeElement.matches("input, textarea, select"))
        || [...box.querySelectorAll("audio")].some((el) => !el.paused))) return;
    const pick = state.castPick;
    if (!pick) {
      box.replaceChildren(h("h2", {}, "Pick a speaker or sound"), h("p", {class: "muted small"}, "Its voice or clip is made and checked here."));
      return;
    }
    const isFinetune = getCastLayout() === "finetune";
    const built = pick.kind === "voice" ? voiceEditor(pick.slot) : soundEditor(pick.slot);
    if (!built || (!built.primary && !built.secondary)) {
      box.replaceChildren();
      return;
    }
    const slot = (pick.kind === "voice" ? state.project.speakers : state.project.sounds).find((item) => item.slot === pick.slot);
    const proposalBtn = slot?.proposal
      ? h("button", {type: "button", class: "btn", onclick: () => reviewSlotProposal(pick.kind, pick.slot)}, "Review saved result")
      : null;
    const primaryPane = h("div", {
      class: "slot-workbench-primary",
      hidden: !isFinetune && slotTab !== "source",
    }, ...built.primary.filter(Boolean), proposalBtn);
    const secondaryPane = h("div", {
      class: "slot-workbench-secondary",
      hidden: !isFinetune && slotTab !== "context",
    }, ...built.secondary.filter(Boolean));
    const tabsBar = !isFinetune ? h("div", {class: "tabs slot-editor-tabs", role: "tablist", "aria-label": "Slot inspector sections"},
      [["source", "Source & Clip"], ["context", pick.kind === "voice" ? "Avatar & Script" : "Script cues"]].map(([id, label]) => h("button", {
        type: "button",
        role: "tab",
        "aria-selected": String(slotTab === id),
        tabindex: slotTab === id ? 0 : -1,
        onclick: () => {
          if (slotTab === id) return;
          slotTab = id;
          renderSlotEditor(true);
        },
      }, label))) : null;
    if (tabsBar) {
      box.replaceChildren(tabsBar, primaryPane, secondaryPane);
    } else {
      box.replaceChildren(primaryPane, secondaryPane);
    }
  }

  function noteBox(kind, slot) {
    const note = slotNote(kind, slot);
    if (!note) return null;
    return h("p", {class: `slot-note${/failed/i.test(note) ? " error" : ""}`}, note);
  }

  function sourceSwitch(kind, slot, current, labels) {
    return h("div", {class: "seg", role: "group", "aria-label": kind === "voice" ? "Voice source" : "Sound source"},
      labels.map(([id, label]) => h("button", {
        type: "button", "aria-pressed": String(current === id),
        onclick: () => { state.castSource = {...(state.castSource || {}), [`${kind}:${slot}`]: id}; renderSlotEditor(true); },
      }, label)));
  }

  function voiceEditor(slot) {
    const speaker = state.project.speakers.find((item) => item.slot === slot);
    if (!speaker) return {primary: [], secondary: []};
    const {tones, lines} = speakerLines();
    const key = speaker.name.toLowerCase();
    const tone = tones.get(key) ?? String(slot % 8);
    const chosen = state.castSource?.[`voice:${slot}`] ?? (speaker.source === "clip" && !speaker.description ? "upload" : speaker.source === "saved" ? "saved" : "describe");
    const working = slotWorking("voice", slot);
    const canVoice = Boolean(state.boot.gpu || state.boot.voice_design_gpu);
    const busy = castRunning() || !canVoice;
    const qwen = state.project.cast_settings.voice_engine === state.boot.qwen_engine;
    const save = (body) => saveSlot("voice", slot, body);
    const renameSync = h("input", {type: "checkbox", checked: true});
    const avatarBox = openAvatarPicker ? (() => {
      const av = speaker.avatar || {avatar_id: "", enabled: true, flip_x: false};
      const meta = av.avatar_id && avatarMeta ? avatarMeta(av.avatar_id) : null;
      const label = meta ? `${meta.name}${meta.zh ? ` · ${meta.zh}` : ""}` : (av.avatar_id || "No avatar assigned");
      const sub = meta?.look || (av.avatar_id ? "Virtual host avatar" : "Optional — assign an avatar for game-style dialogue subtitles");
      return h("div", {class: "slot-avatar-box"},
        h("div", {class: "slot-avatar-head"},
          h("span", {class: "label"}, "Virtual Host Avatar"),
          av.avatar_id ? h("div", {class: "slot-avatar-toggles"},
            h("label", {class: "check small"},
              h("input", {type: "checkbox", checked: av.enabled !== false,
                onchange: (event) => saveSlot("voice", slot, {avatar_enabled: event.target.checked}, {now: true})}),
              "Show"),
            h("label", {class: "check small"},
              h("input", {type: "checkbox", checked: Boolean(av.flip_x),
                onchange: (event) => saveSlot("voice", slot, {avatar_flip: event.target.checked}, {now: true})}),
              "Flip"),
          ) : null,
        ),
        h("div", {class: "h3-av-summary"},
          av.avatar_id
            ? h("img", {class: "h3-av-summary-thumb", src: avatarThumb?.(av.avatar_id), alt: label})
            : h("div", {class: "h3-av-summary-thumb"}, "Off"),
          h("div", {class: "h3-av-summary-body"},
            h("span", {class: "h3-av-summary-name"}, label),
            h("span", {class: "h3-av-summary-sub"}, sub),
          ),
          h("div", {class: "h3-av-summary-actions"},
            h("button", {type: "button", class: "btn btn-small", onclick: () => openAvatarPicker(speaker)}, "Choose Avatar…"),
            av.avatar_id && speaker.clip && setHostDefaultVoice && (!meta?.default_voice_key || speaker.preset !== meta.default_voice_key)
              ? h("button", {
                  type: "button",
                  class: "btn btn-small",
                  title: "Save this speaker's voice clip and set it as this virtual host's default voice everywhere",
                  onclick: () => setHostDefaultVoice(slot),
                }, "Set as Host Default")
              : null,
            meta?.default_voice_key && speaker.preset !== meta.default_voice_key
              ? h("button", {
                  type: "button",
                  class: "btn btn-small",
                  title: `Use this virtual host's default voice (${meta.default_voice_key})`,
                  onclick: () => useSaved("voice", slot, meta.default_voice_key),
                }, "Use Host Voice")
              : null,
            openAvatarCreator ? h("button", {type: "button", class: "btn btn-small btn-primary", title: "Create in Avatar Studio (opens in a new tab)", onclick: openAvatarCreator}, "✨ Create") : null,
          ),
        ),
      );
    })() : null;
    const primary = [
      h("div", {class: "slot-head"},
        h("i", {style: {background: toneColor(tone)}}),
        h("input", {value: speaker.save_name || speaker.saved_name || "", placeholder: `Speaker ${slot}`, "aria-label": "Speaker name",
                    disabled: speaker.source === "saved",
                    oninput: (event) => save({save_name: event.target.value, rename_in_script: Boolean(renameSync.checked)})}),
        h("span", {class: `slot-chip ${speaker.needs_transcript ? "needs-transcript" : speaker.ready ? "ready" : "missing"}`},
          speaker.needs_transcript ? "Needs transcript" : speaker.ready ? "Voice ready" : "No voice")),
      speaker.source !== "saved" && (lines.get(key)?.length ?? 0) > 0
        ? h("label", {class: "check small muted"}, renameSync, "Keep script speaker names in sync when renaming") : null,
      speaker.clip ? h("audio", {controls: true, preload: "metadata", src: speaker.clip}) : null,
      sourceSwitch("voice", slot, chosen, [["describe", "Describe"], ["upload", "Upload clip"], ["saved", "Saved voice"]]),
    ];
    if (chosen === "describe") {
      if (speaker.source === "saved") {
        primary.push(detachSavedBanner("voice", slot, "voice", speaker.saved_name || speaker.name));
      }
      primary.push(
        field("Voice description", h("textarea", {rows: 3, value: speaker.description, disabled: speaker.source === "saved",
          placeholder: "Who they are and how they sound: age, tone, pace, accent.", oninput: (event) => save({description: event.target.value})})),
        field("Line it reads", h("input", {value: speaker.preview_text, placeholder: "A sentence or two in their voice",
          oninput: (event) => save({preview_text: event.target.value})})),
        qwen ? field("Language", h("select", {onchange: (event) => save({language: event.target.value})},
          state.boot.languages.map((language) => h("option", {selected: language === speaker.language}, language)))) : null,
        h("div", {class: "row-buttons"},
          h("button", {type: "button", class: "btn btn-primary", "data-gpu": "voice_design", disabled: busy, onclick: () => make("voice", slot)},
            working ? "Generating…" : speaker.source === "clip" ? "Generate a new voice" : "Generate voice")));
    } else if (chosen === "upload") {
      primary.push(h("div", {class: "row-buttons"},
        h("button", {type: "button", class: "btn", onclick: () => chooseClip("voice", slot)},
          speaker.source === "clip" ? "Upload a different clip" : "Upload a clip"),
        h("span", {class: "muted small"}, "A few seconds of clean speech.")));
    } else {
      const options = getLibrary()?.speakers ?? [];
      primary.push(options.length
        ? field("Saved voice", h("select", {onchange: (event) => event.target.value && useSaved("voice", slot, event.target.value)},
            h("option", {value: ""}, "Choose a saved voice…"),
            options.map((option) => h("option", {value: option.key, selected: option.key === speaker.preset},
              option.group === "Global" ? option.name : `${option.name} · ${option.group}`))))
        : h("p", {class: "muted small"}, getLibrary()?.error || "No saved voices yet. Save a speaker's voice to reuse it in other projects."));
    }
    if (speaker.clip) {
      if (speaker.source === "clip") {
        primary.push(field("Exact transcript of the clip", h("textarea", {rows: 2, value: speaker.transcript,
          placeholder: "Every word the clip says", oninput: (event) => save({transcript: event.target.value})})));
        primary.push(h("div", {class: "row-buttons"},
          h("button", {type: "button", class: "btn btn-small", "data-gpu": true, disabled: busy, onclick: () => make("transcribe", slot)},
            state.castRun?.active && state.castRun.target === `transcribe:${slot}` ? "Transcribing…" : "Transcribe"),
          h("button", {type: "button", class: "btn btn-small", onclick: () => saveToLibrary("voice", slot)},
            `Save to ${state.project.cast_settings.speaker_group}`),
          h("button", {type: "button", class: "btn btn-small", onclick: () => removeClip("voice", slot)}, "Remove clip")));
      } else {
        primary.push(h("p", {class: "muted small"}, `Uses the saved voice “${speaker.saved_name}”. Its transcript: ${speaker.transcript || "none"}`),
          h("div", {class: "row-buttons"}, h("button", {type: "button", class: "btn btn-small",
            onclick: () => saveSlot("voice", slot, {source: "upload"}, {now: true})}, "Stop using the saved voice")));
      }
    } else if (speaker.missing) {
      primary.push(h("p", {class: "slot-note error"}, "Its saved voice is no longer in the library. Choose another or make a new one."));
    }
    primary.push(renderTakes("voice", slot, speaker.takes), noteBox("voice", slot));
    if (state.project.speakers.length > 1) {
      primary.push(removeSlotBtn("speaker", speaker.name,
        Boolean(speaker.clip || speaker.description || speaker.source === "saved"),
        () => (deleteSlot ? deleteSlot("voice", slot) : resizeSlots("voice", false))));
    }
    const spoken = lines.get(key) ?? [];
    const mixStats = speakerMixStats(speaker.name);
    const limit = wireLimit();
    const secondary = [
      avatarBox,
      h("div", {class: "slot-lines", style: {"--slot-tone": toneColor(tone)}},
        h("div", {class: "slot-lines-head"},
          h("span", {class: "label"}, spoken.length
            ? `Wired in Script, Speech & Stage (${spoken.length})`
            : `${speaker.name} has no lines in the script`),
          mixStats?.matches.length ? h("button", {
            type: "button", class: "btn-link-tiny",
            title: `Show all ${speaker.name} clips on Stage`,
            onclick: () => focusTimelineSpeaker(speaker.name),
          }, "Show on Stage") : null),
        spoken.slice(0, limit).map((entry, idx) => {
          const mixMatch = mixStats?.matches?.[idx] || null;
          return h("div", {class: "slot-line-wire"},
            h("span", {class: "slot-line-text"}, entry.text),
            h("span", {class: "slot-line-jumps"},
              h("button", {type: "button", class: "btn-link-tiny", title: `Jump to line ${entry.lineNum} in Script`,
                           onclick: () => jumpToScriptLine(entry.lineNum)}, `L${entry.lineNum}`),
              mixMatch ? h("button", {
                type: "button",
                class: `btn-link-tiny${mixMatch.take?.status === "flagged" ? " is-flagged" : ""}`,
                title: `Open Line ${mixMatch.index + 1} in Speech tracks`,
                onclick: () => openLine(mixMatch.index),
              }, mixMatch.take?.status === "flagged" ? "Flagged" : "Speech") : null));
        }),
        spoken.length > limit ? h("span", {class: "muted small"}, `and ${spoken.length - limit} more lines`) : null),
    ];
    return {primary, secondary};
  }

  function soundEditor(slot) {
    const sound = state.project.sounds.find((item) => item.slot === slot);
    if (!sound) return {primary: [], secondary: []};
    const chosen = state.castSource?.[`sound:${slot}`] ?? (sound.source === "saved" ? "saved" : sound.source === "clip" && !sound.description ? "upload" : "describe");
    const working = slotWorking("sound", slot);
    const canSound = Boolean(state.boot.gpu || state.boot.stable_audio_gpu);
    const busy = castRunning() || !canSound;
    const save = (body) => saveSlot("sound", slot, body);
    const kind = sound.loop === true ? "Looped in the script" : sound.loop === false ? "Plays once in the script" : "Not in script";
    const primary = [
      h("div", {class: "slot-head"},
        h("i", {style: {background: sound.loop ? "var(--bed)" : "var(--cue)"}}),
        h("input", {value: sound.save_name, placeholder: "Sound name, as the script's tag names it", "aria-label": "Sound name",
                    disabled: sound.source === "saved", oninput: (event) => save({save_name: event.target.value})}),
        h("span", {class: `slot-chip ${sound.ready ? "ready" : "missing"}`}, sound.ready ? "Clip ready" : "No clip")),
      h("p", {class: "muted small"}, kind),
      sound.clip ? h("audio", {controls: true, preload: "metadata", src: sound.clip}) : null,
      sourceSwitch("sound", slot, chosen, [["describe", "Describe"], ["upload", "Upload clip"], ["saved", "Saved sound"]]),
    ];
    if (chosen === "describe") {
      if (sound.source === "saved") {
        primary.push(detachSavedBanner("sound", slot, "sound", sound.save_name || sound.name));
      }
      primary.push(
        field("What it sounds like", h("textarea", {rows: 3, value: sound.description, disabled: sound.source === "saved",
          placeholder: "Steady rain on canvas awnings, distant traffic", oninput: (event) => save({description: event.target.value})})),
        field("Length in seconds", h("input", {type: "number", min: 1, max: 47, value: sound.duration, disabled: sound.source === "saved",
          oninput: (event) => event.target.value && save({duration: Number(event.target.value)})})),
        h("div", {class: "row-buttons"},
          h("button", {type: "button", class: "btn btn-primary", "data-gpu": "stable_audio", disabled: busy, onclick: () => make("sound", slot)},
            working ? "Generating…" : sound.ready ? "Generate a new clip" : "Generate sound")));
    } else if (chosen === "upload") {
      primary.push(h("div", {class: "row-buttons"}, h("button", {type: "button", class: "btn", onclick: () => chooseClip("sound", slot)},
        sound.source === "clip" ? "Upload a different clip" : "Upload a clip")));
    } else {
      const options = getLibrary()?.sounds ?? [];
      primary.push(options.length
        ? field("Saved sound", h("select", {onchange: (event) => event.target.value && useSaved("sound", slot, event.target.value)},
            h("option", {value: ""}, "Choose a saved sound…"),
            options.map((option) => h("option", {value: option.key, selected: option.key === sound.preset}, option.name))))
        : h("p", {class: "muted small"}, getLibrary()?.error || "No saved sounds yet. Save a clip to reuse it."));
    }
    if (sound.clip) {
      primary.push(h("div", {class: "row-buttons"},
        sound.source === "clip" ? h("button", {type: "button", class: "btn btn-small", onclick: () => saveToLibrary("sound", slot)}, "Save to library") : null,
        sound.source === "clip" ? h("button", {type: "button", class: "btn btn-small", onclick: () => removeClip("sound", slot)}, "Remove clip")
          : h("button", {type: "button", class: "btn btn-small", onclick: () => saveSlot("sound", slot, {source: "upload"}, {now: true})},
              "Stop using the saved sound")));
    }
    primary.push(renderTakes("sound", slot, sound.takes), noteBox("sound", slot));
    if (deleteSlot) {
      primary.push(removeSlotBtn("sound", sound.name || `Sound ${sound.slot + 1}`,
        Boolean(sound.clip || sound.description || sound.source === "saved"),
        () => deleteSlot("sound", slot)));
    }
    const occ = soundOccurrences(sound.name);
    const secondary = [
      (occ.scriptLines.length || occ.mixClips.length)
        ? h("div", {class: "slot-lines", style: {"--slot-tone": sound.loop ? "var(--bed)" : "var(--cue)"}},
            h("div", {class: "slot-lines-head"},
              h("span", {class: "label"}, `Wired in Script & Stage (${occ.mixClips.length || occ.scriptLines.length})`),
              occ.mixClips.length ? h("button", {
                type: "button", class: "btn-link-tiny",
                title: `Spotlight ${sound.name} on Stage`,
                onclick: () => focusTimelineSound(sound.name),
              }, "Show on Stage") : null),
            occ.scriptLines.slice(0, wireLimit()).map((entry, idx) => {
              const clip = occ.mixClips[idx] || null;
              return h("div", {class: "slot-line-wire"},
                h("span", {class: "slot-line-text"}, entry.text.replace(/<[^>]+>/g, "").trim() || sound.name),
                h("span", {class: "slot-line-jumps"},
                  h("button", {type: "button", class: "btn-link-tiny", title: `Jump to line ${entry.lineNum} in Script`,
                               onclick: () => jumpToScriptLine(entry.lineNum)}, `L${entry.lineNum}`),
                  clip ? h("button", {type: "button", class: "btn-link-tiny", title: `Jump to ${clock(clip.start)} on Timeline`,
                                      onclick: () => focusTimelineSound(sound.name, clip.start)}, clock(clip.start)) : null));
            }))
        : h("p", {class: "muted small"}, "This sound is not tagged in the script yet."),
    ];
    return {primary, secondary};
  }

  function renderGeneratorSettings() {
    const settings = state.project.cast_settings;
    const save = (key, parse = (event) => event.target.value) => (event) => saveCastSettings({[key]: parse(event)});
    const syncTake = (key, fallback = 1) => {
      const select = $(key);
      if (!select) return;
      const current = Number(settings[key] || fallback);
      if (typeof document === "undefined" || document.activeElement !== select) {
        select.replaceChildren(...[1, 2, 3].map((n) =>
          h("option", {value: String(n), selected: n === current}, String(n))));
        select.value = String(current);
      }
      select.onchange = save(key, (event) => Number(event.target.value));
    };
    syncTake("voice_takes", 1);
    syncTake("sound_takes", 1);
    syncTake("music_takes", settings.sound_takes || 1);
    const voiceModelLink = $("voice-model-link");
    if (voiceModelLink) {
      const voiceEngine = settings.voice_engine || state.boot.default_voice_engine || state.boot.voice_engines?.[0] || "Qwen3-TTS VoiceDesign";
      voiceModelLink.hidden = false;
      voiceModelLink.textContent = `${voiceEngine} ↗`;
      voiceModelLink.title = `Voice generator: ${voiceEngine} — click to open Generator settings`;
      voiceModelLink.onclick = () => openCastGeneratorSettings?.("voice");
    }
    const soundModelLink = $("sound-model-link");
    if (soundModelLink) {
      soundModelLink.textContent = "Stable Audio 3 Medium ↗";
      soundModelLink.onclick = () => openCastGeneratorSettings?.("sfx-settings");
    }
    $("generator-settings").replaceChildren(
      field("Voice generator", h("select", {onchange: save("voice_engine")},
        state.boot.voice_engines.map((engine) => h("option", {selected: engine === settings.voice_engine}, engine)))),
      h("p", {class: "muted small"}, "Qwen3-TTS VoiceDesign designs sequentially from a description; Drama 3 (SGLang-Omni) and ZONOS3-Small (vLLM-Omni / zonos3-serve / Remote API) design multiple cast voices in parallel."),
      field("Transcript model", h("select", {onchange: save("asr_model")},
        state.boot.asr_models.map((model) => h("option", {selected: model === settings.asr_model}, model)))),
      h("label", {class: "check"}, h("input", {type: "checkbox", checked: Boolean(settings.isolate_voices),
        onchange: save("isolate_voices", (event) => event.target.checked)}),
        "Clean generated voices with Inworld Voice Isolator v1.5"),
      h("label", {class: "check"}, h("input", {type: "checkbox", checked: settings.skip_existing,
        onchange: save("skip_existing", (event) => event.target.checked)}), "Make the missing skips speakers with a voice"),
      h("label", {class: "check"}, h("input", {type: "checkbox", checked: settings.skip_existing_sounds,
        onchange: save("skip_existing_sounds", (event) => event.target.checked)}), "Make the missing skips sounds with a clip"));
  }

  function renderCastActions() {
    const {voices, sounds} = missingItems();
    const total = voices.length + sounds.length;
    const running = castRunning();
    const title = $("action-title");
    const detail = $("action-detail");
    detail.classList.remove("error");
    if (running) {
      title.textContent = autoRunning() ? `Auto · ${AUTO_STAGES[state.run.stage] || "Starting"}` : "Making voices and sounds…";
      detail.textContent = (autoRunning() ? state.run.status : state.castRun?.status) || "Waiting for the GPU…";
    } else if (state.castRun?.error) {
      title.textContent = "That didn't work";
      detail.textContent = state.castRun.error;
      detail.classList.add("error");
    } else if (total) {
      title.textContent = `${total} thing${total > 1 ? "s" : ""} to make before speaking`;
      detail.textContent = [...voices.map((speaker) => `${speaker.name}'s voice`), ...sounds.map((sound) => sound.name)].join(" · ");
    } else {
      title.textContent = state.project.speakers.some((speaker) => speaker.ready) ? "Cast ready" : "No cast yet";
      detail.textContent = state.project.speakers.some((speaker) => speaker.ready)
        ? "Every speaker has a voice. Speak the project in Speech tracks."
        : "Rewrite the script to fill the cast, or add speakers and give them voices.";
    }
    const canMakeVoices = Boolean(state.boot.gpu || state.boot.voice_design_gpu);
    const canMakeSounds = Boolean(state.boot.gpu || state.boot.stable_audio_gpu);
    const canMake = (!voices.length || canMakeVoices) && (!sounds.length || canMakeSounds);
    const make = $("make-missing");
    make.hidden = running || !total;
    make.disabled = !canMake;
    make.title = canMake ? "" : NO_GPU;
    if (!canMake && total && !running) {
      make.hidden = true;
      detail.textContent += " · Make them when you open the project in Studio.";
    }
    make.textContent = `Make the missing ${total}`;
    $("cast-interrupt").hidden = !state.castRun?.active || Boolean(state.castRun?.starting);  // Auto has its own, in the top bar.
    $("to-script").hidden = false;
    $("to-mix").hidden = false;
    $("to-mix").className = `btn${total || running ? "" : " btn-primary"}`;
    $("to-mix").textContent = "Next: speech tracks";
  }

  return {castRunning, castJob, slotNote, slotWorking, speakerLines, missingItems, pickSlot, ensurePick, renderCast, renderCastLists, field, renderSlotEditor, noteBox, sourceSwitch, voiceEditor, soundEditor, renderGeneratorSettings, renderCastActions};
}

function scoreDetails(h, breakdown) {
  if (!breakdown?.metrics?.length) return null;
  return h("details", {class: "take-breakdown"},
    h("summary", {}, "Score breakdown"),
    breakdown.metrics.map(({label, score, weight}) =>
      h("div", {}, h("span", {}, label), h("span", {class: "num"}, `${score}/100 · ${weight}%`))),
    breakdown.bonus ? h("div", {}, "Preference bonus", `+${breakdown.bonus} pts`) : null,
    breakdown.penalty ? h("div", {}, "Artifact penalty", `${breakdown.penalty} pts`) : null);
}

export function takePicker(h, takes, {url, pick, busy}) {
  if (!takes?.length) return null;
  const batches = new Map();
  for (const row of takes) {
    if (!batches.has(row.batch)) batches.set(row.batch, []);
    batches.get(row.batch).push(row);
  }
  function play(event) {
    for (const audio of document.querySelectorAll("#screen-cast audio, #screen-mix audio, .cast-takes audio")) {
      if (audio !== event.target && !audio.paused) audio.pause();
    }
  }
  return h("section", {class: "cast-takes", "aria-label": "Generated takes"},
    h("strong", {}, "Generated takes · Google Decision"),
    takeCompare(h, takes, url, play),
    [...batches.values()].map((rows, i) => h("details", {open: i === 0 || rows.some((row) => row.active)},
      h("summary", {}, `Batch ${batches.size - i}${i === 0 ? " · Latest" : ""} · ${rows.length} take${rows.length === 1 ? "" : "s"}`),
      rows.map((row) => {
        const title = `Take ${row.number}`;
        return h("div", {class: "cast-take", "data-active": String(row.active)},
          h("div", {class: "cast-take-heading"},
            h("strong", {}, title),
            h("span", {class: "num"}, row.score == null ? "Unscored" : `${row.score}/100`),
            row.auto ? h("span", {class: "muted small"}, "Auto pick") : null,
            h("button", {type: "button", class: "btn btn-small", disabled: busy || row.active || row.ok === false,
              "aria-label": `${row.active ? "Active" : "Use"} batch ${batches.size - i} take ${row.number}`,
              onclick: () => pick(row.id)}, row.active ? "Active" : row.ok === false ? "Failed check" : "Use take")),
          scoreDetails(h, row.breakdown),
          h("audio", {controls: true, preload: "none", src: url(row.id), onplay: play,
            "aria-label": `Preview batch ${batches.size - i} take ${row.number}`}));
      }))));
}
