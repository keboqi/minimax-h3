// Step 3, Dub: speakers, voices, timing and mix, and what the next dub will do.

import {api} from "./api.js";
import {esc, icon, plural, ranges, seg, toast} from "./ui.js";

const TONES = ["#c92a2a", "#1864ab", "#2b8a3e", "#6741d9", "#d9480f", "#9c36b5", "#c2255c", "#a07800"];

function latest(app) {
  const result = app.session.result;
  if (!result) return "";
  return `
    <button type="button" class="card latest" data-action="to-result">
      <span class="latest-thumb" aria-hidden="true">${icon("play", 18)}</span>
      <span class="grow"><strong>Latest dub · ${esc(result.when)}</strong>
        <span class="muted small">${esc(result.label)}${result.failed.length ? ` · ${plural(result.failed.length, "line")} kept the original voice` : ""}</span></span>
      <span class="latest-go">Watch result ${icon("arrow", 15)}</span>
    </button>`;
}

function speakerCloneRefControl(app, card, index) {
  if (card.voice) return "";
  const lines = app.session?.board?.lines || [];
  const spkId = card.speakerId;
  const ownLines = [];
  for (let i = 0; i < lines.length; i++) {
    if (!spkId || lines[i].speakerId === spkId) ownLines.push([i, lines[i]]);
  }
  const up = card.upload;
  const pinned = typeof card.ref_line === "number" ? card.ref_line : null;
  const autoIdx = typeof card.auto_ref_line === "number" ? card.auto_ref_line : null;
  const autoDesc = autoIdx !== null && lines[autoIdx]
    ? `Auto · Line ${autoIdx + 1} (${(lines[autoIdx].e - lines[autoIdx].s).toFixed(1)}s)`
    : "Auto · best clean line";
  return `
          <div class="field small-label spk-ref-box">
            <div class="row align-center">
              <span class="grow">Clone reference</span>
              ${up ? `<button type="button" class="linkish small" data-action="clear-speaker-upload" data-speaker="${index}">Reset clip</button>`
                : pinned !== null ? `<button type="button" class="linkish small" data-action="clear-speaker-ref" data-speaker="${index}">Auto</button>` : ""}
              <button type="button" class="linkish small" data-action="upload-speaker-voice" data-speaker="${index}" title="Upload a clean reference audio clip for ${esc(card.label)}">${icon("upload", 12)} ${up ? "Replace clip" : "Upload clip"}</button>
              <input type="file" data-speaker-voice-file="${index}" accept=".wav,.flac,.mp3,.ogg,.m4a,.aac,.opus,.webm,audio/*" hidden>
            </div>
            ${up ? `<div class="small chip chip-voice" style="max-width:100%" title="${esc(up.name || "Uploaded reference")}">${icon("speaker", 11)} Uploaded: ${esc(up.name || "reference clip")}</div>` : `
            <select aria-label="Clone reference line for ${esc(card.label)}" data-speaker-ref="${index}">
              <option value="" ${pinned === null ? "selected" : ""}>${esc(autoDesc)}</option>
              ${ownLines.map(([i, ln]) => {
                const dur = (ln.e - ln.s).toFixed(1);
                const text = String(ln.source || ln.translation || "").slice(0, 38);
                return `<option value="${i}" ${pinned === i ? "selected" : ""}>Line ${i + 1} (${dur}s)${text ? ` · ${esc(text)}` : ""}</option>`;
              }).join("")}
            </select>`}
          </div>`;
}

function speakers(app) {
  const panel = app.session.speakers;
  if (!panel) return "";
  const engine = app.settings.tts_engine || app.boot.default_tts_engine || "drama3";
  const engineName = engine === "zonos3_small" ? "ZONOS3-Small" : (engine === "s2_pro" ? "S2 Pro" : "Drama 3");
  const hasVoiceModal = Boolean(app.boot.gpu && window.H3AudioKit?.openVoicePickerModal);
  return `
    <section class="card card-pad stack-14" aria-labelledby="cast-h">
      <div class="card-title"><h2 id="cast-h">Speakers</h2>
        <span class="muted small">Cloned from the original audio with ${esc(engineName)}. Pin a specific clean reference line, upload a reference clip, pick a saved voice, or adjust volume.${app.session.readiness?.voice_overrides ? ` ${plural(app.session.readiness.voice_overrides, "line")} with a per-line voice in Review lines override these settings.` : ""}</span></div>
      <div class="speaker-grid">${panel.cards.map((card, index) => `
        <div class="speaker-card">
          <div class="row align-center">
            <span class="avatar" style="background:${TONES[card.tone]}">${esc(card.initials)}</span>
            <span class="grow"><strong>${esc(card.label)}</strong><span class="muted small">${esc(card.detail)}</span></span>
            <button type="button" class="btn btn-small" data-action="audition-speaker" data-speaker="${index}" title="Play reference sample for ${esc(card.label)}">${icon("speaker", 14)} Sample</button>
          </div>
          <audio data-speaker-audio="${index}" controls preload="none" class="speaker-audio" hidden></audio>
          <div class="field small-label">
            <div class="row align-center">
              <span class="grow">Voice</span>
              ${hasVoiceModal ? `<button type="button" class="linkish small" data-action="browse-voices" data-speaker="${index}">Voice Library…</button>` : ""}
            </div>
            <select aria-label="Voice for ${esc(card.label)}" data-speaker="${index}" data-speaker-field="voice">${panel.voices.map(([label, key]) => `
              <option value="${esc(key)}" ${key === card.voice ? "selected" : ""}>${esc(label)}</option>`).join("")}</select>
          </div>
          ${speakerCloneRefControl(app, card, index)}
          <label class="slider-row compact"><span>Volume</span>
            <input type="range" min="0" max="200" step="5" value="${card.volume}" data-speaker="${index}" data-speaker-field="volume"
              aria-label="${esc(card.label)} volume">
            <output class="mono" data-volume-out="${index}">${Math.round(card.volume)}%</output></label>
        </div>`).join("")}
      </div>
    </section>`;
}

function slider(key, label, min, max, step, value, format, hint = "") {
  const shown = format === "x" ? `${Number(value).toFixed(2)}×` : format === "%" ? `${value}%` : `${value}`;
  return `
    <label class="slider-row"><span>${label}</span>
      <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-setting="${key}" data-format="${format}">
      <output class="mono" data-output="${key}">${shown}</output></label>
    ${hint ? `<span class="muted small slider-hint">${hint}</span>` : ""}`;
}

// The timings in the order page.py lists them: Smart, Match the original, Natural.
const matchKey = (app) => app.boot.timings[1].key;

// An automatic timing default applies to generation without changing the saved settings.
export function selectedTiming(app) {
  return app.session?.same && !app.session.rewrite && !app.timingTouched ? matchKey(app) : app.settings.timing;
}

// Slot, take, next slot: how each timing fits a take that runs long.
const TIMING_PICTURES = ["take-smart", "take-match", "take-natural"];

function timingPicture(index) {
  return `<span class="timing-diagram ${TIMING_PICTURES[index] || ""}" aria-hidden="true">
    <span class="timing-row"><span class="t-slot"></span><span class="t-gap"></span><span class="t-next"></span></span>
    <span class="timing-row"><span class="t-take"></span><span class="t-tgap"></span><span class="t-next"></span></span>
  </span>`;
}

function settings(app) {
  const s = app.settings;
  const voiceModes = app.session?.voice_modes || app.boot.voice_modes;
  const match = matchKey(app);
  const timing = selectedTiming(app);
  return `
    ${speakers(app)}
    <section class="card" aria-labelledby="set-h">
      <div class="card-pad card-title"><h2 id="set-h">Voices and timing</h2>
        <span class="muted small">Changes apply to the next dub. Unchanged lines keep their takes.</span></div>
      <div class="sec">
        <h3>Voices</h3>
        ${slider("speech_takes", "Takes per line", 1, 3, 1, s.speech_takes || 1, "")}
        <p class="muted small">Google Decision compares new takes with the translation and voice reference.
          The best usable take is selected automatically. Preview or switch takes in Review lines.</p>
        <div class="row row-wrap gap-32">
          <div class="field">Clone from
            ${seg("voice_mode", voiceModes.map((mode) => [mode, mode === "One voice per speaker" ? "One per speaker" : mode]), s.voice_mode, {label: "Clone from"})}
            <span class="muted small">${{
              "Each line's own voice": "Keeps each line's delivery. Lines under 2 s use their speaker's clip.",
              "Nearest clean voice": "Clones overlapping or short lines from the same speaker's closest solo passage. Needs accurate speaker labels.",
              "Separate overlapping voices": "Uses isolated speech from the line when it can verify the speaker. Otherwise uses the nearest clean voice.",
              "One voice per speaker": "Each speaker's best clip (3–15 s). Steadier.",
            }[s.voice_mode] || ""}</span>
          </div>
          <div class="field">Delivery ${seg("preset", app.boot.presets.map((p) => [p, p]), s.preset, {label: "Delivery"})}</div>
          ${app.boot.tts_engines ? `<div class="field">Speech engine ${seg("tts_engine", app.boot.tts_engines.map((e) => [e.key, e.label]), s.tts_engine || app.boot.default_tts_engine || "drama3", {label: "Speech engine"})}
            <span class="muted small">${app.session.readiness?.drama3_enhanced
              ? `${app.session.readiness.drama3_enhanced} of ${app.session.readiness.voiced} voiced lines use expressive cues &amp; tags (shared across Drama 3 &amp; ZONOS3-Small).`
              : "Optional: enhance lines with Drama 3 / ZONOS3-Small audio tags in Review lines."}</span></div>` : ""}
        </div>
        <label class="check top-gap"><input type="checkbox" data-setting="denoise_references" data-redraw ${s.denoise_references ? "checked" : ""}>
          <span>Clean voice-clone references with Inworld Voice Isolator <span class="muted small">· strips room noise, chatter, and reverb from extracted speaker clips while keeping the stereo backing track untouched</span></span></label>
      </div>
      <div class="sec">
        <h3>Timing</h3>
        <div class="pick-grid three" role="radiogroup" aria-label="Timing">${app.boot.timings.map((t, index) => `
          <button type="button" role="radio" class="pick pick-timing" aria-checked="${t.key === timing}" data-action="timing" data-key="${esc(t.key)}">
            <span class="dot"></span><span><strong>${esc(t.label)}</strong>${timingPicture(index)}<span class="muted small">${esc(t.desc)}</span></span>
          </button>`).join("")}
        </div>
        ${timing !== match ? slider("max_speed", "Maximum speed-up", 1, 2, 0.05, s.max_speed, "x",
          "Takes still too long at this speed overlap the next line.") : ""}
      </div>
    </section>
    <section class="card" aria-labelledby="mix-h">
      <div class="sec first">
        <h2 id="mix-h">Mix and output</h2>
        <div class="mix-faders">
          <label class="mix-fader-card">
            <span class="mix-fader-head"><span>Dub volume</span><output class="mono" data-output="speech_volume">${s.speech_volume}%</output></span>
            <input type="range" min="0" max="200" step="5" value="${s.speech_volume}" data-setting="speech_volume" data-format="%">
          </label>
          <label class="mix-fader-card">
            <span class="mix-fader-head"><span>Music and effects</span><output class="mono" data-output="background_volume">${s.background_volume}%</output></span>
            <input type="range" min="0" max="200" step="5" value="${s.background_volume}" data-setting="background_volume" data-format="%">
          </label>
        </div>
        <div class="row row-wrap gap-28">
          <label class="check"><input type="checkbox" data-setting="keep_original" ${s.keep_original ? "checked" : ""}>
            <span>Keep the original audio as a second track</span></label>
          <label class="check"><input type="checkbox" data-setting="word_timing" ${s.word_timing ? "checked" : ""}>
            <span>Word-by-word subtitles <span class="muted small">· to add it to a finished dub, turn it on and dub again</span></span></label>
          <label class="check"><input type="checkbox" data-setting="fallback_failed_takes" ${s.fallback_failed_takes ? "checked" : ""}>
            <span>Keep original voice if a take fails <span class="muted small">· finishes the dub as Incomplete instead of stopping</span></span></label>
          <label class="check"><input type="checkbox" data-setting="fill_empty_with_original" ${s.fill_empty_with_original ? "checked" : ""}>
            <span>Fill empty gaps with original vocals <span class="muted small">· keeps laughs, sighs, and non-speech sounds between lines (can be toggled anytime on Result)</span></span></label>
        </div>
      </div>
      <details class="sec">
        <summary><strong>Advanced</strong> <span class="muted small">${s.parallel} parallel requests ·
          ${String(s.regenerate || "").trim() ? `fresh takes for ${esc(s.regenerate)}` : "no forced fresh takes"}</span></summary>
        <div class="stack-14 top-gap">
          <label class="field narrow">Fresh takes for lines
            <input data-setting="regenerate" value="${esc(s.regenerate)}" placeholder="e.g. 4, 9-10">
            <span class="muted small">These lines get new takes even when unchanged.</span></label>
          ${slider("parallel", "Parallel requests", 1, 32, 1, s.parallel, "")}
        </div>
      </details>
    </section>`;
}

function readiness(app) {
  const r = app.session.readiness;
  const same = app.session.same;
  const s = app.settings;
  const timing = app.boot.timings.find((t) => t.key === selectedTiming(app));
  const warnings = [];
  const rushed = [...new Set([...r.long, ...r.rushed])].sort((a, b) => a - b);
  if (rushed.length) warnings.push(["warn", `${rushed.length === 1 ? "Line" : "Lines"} <b>${ranges(rushed)}</b> may sound rushed`, true]);
  if (r.failed.length) warnings.push(["fail", `${r.failed.length === 1 ? "Line" : "Lines"} <b>${ranges(r.failed)}</b>: take failed; ${r.failed.length === 1 ? "it gets" : "they get"} a fresh take`, false]);
  if (r.untranslated && !same) warnings.push(["warn", `${plural(r.untranslated, "line")} untranslated; ${r.untranslated === 1 ? "it keeps its" : "they keep their"} voice`, true]);
  if (r.issues.length) warnings.push(["warn", `Check ${r.issues.length === 1 ? "line" : "lines"} <b>${ranges(r.issues)}</b>: may contain explanations`, true]);
  return `
    <aside class="rail">
      <section class="card card-pad stack-14" aria-labelledby="go-h">
        <h2 id="go-h">Dub it</h2>
        <p class="muted small">${same ? `Keeping <strong>${esc(app.session.spoken || "the spoken language")}</strong>: only edited lines are voiced.`
          : `Dubbing into <strong>${esc(app.session.target_language || "the target language")}</strong>.`}</p>
        <div class="stats">
          <div class="stat ok"><b>${r.voiced}</b><span>${same ? "lines voiced" : "voiced"}</span></div>
          <div class="stat"><b>${r.kept}</b><span>${same ? "original audio" : "original voice"}</span></div>
          <div class="stat"><b>${r.speakers}</b><span>${r.speakers === 1 ? "speaker" : "speakers"}</span></div>
        </div>
        ${warnings.length ? `<span class="rail-label">Before you dub</span><ul class="warnings">${warnings.map(([kind, text, fix]) => `
          <li class="${kind}">${icon("warn", 18)}<span class="grow">${text}</span>
            ${fix ? '<button type="button" class="linkish" data-action="to-review">Fix</button>' : ""}</li>`).join("")}</ul>` : ""}
        <div class="recap small">
          <span><strong>${esc(s.voice_mode)}</strong> · ${esc(s.preset)} delivery${s.denoise_references ? " · denoised references" : ""}${r.voice_overrides ? ` · ${plural(r.voice_overrides, "custom line voice")}` : ""}</span>
          <span>${esc(timing?.label || "")}${timing?.key !== matchKey(app) ? ` · up to ${Number(s.max_speed).toFixed(2)}×` : ""} · mix ${s.speech_volume}% / ${s.background_volume}%</span>
          <span>${s.keep_original ? "Original audio kept as a second track" : "No original track"} · word subtitles ${s.word_timing ? "on" : "off"}${s.fill_empty_with_original ? " · original gaps kept" : ""}</span>
        </div>
        ${app.boot.gpu ? `
          <div class="run-status" data-run="dub" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
          <div class="row">
            <button type="button" class="btn btn-primary btn-large grow" data-action="dub" data-busy="dub"
              ${r.voiced ? "" : 'data-locked="true" disabled'}>${same ? `Generate ${plural(r.voiced, "line")}` : "Generate dub"}</button>
            <button type="button" class="btn" data-stop="dub" data-action="interrupt" data-kind="dub" disabled>Interrupt</button>
          </div>
          <p class="muted small">Only changed lines are voiced; every other line reuses its saved take. Every dub is also saved to Media.</p>`
        : `<div class="alert alert-info stack-8">
            <span>${app.needsSave?.() ? "Voices are generated in Studio. Save the project, then load it in Studio to dub." : "Voices are generated in Studio. Open this project in Studio to dub."}</span>
            ${app.needsSave?.() ? '<button type="button" class="btn btn-small btn-primary" data-action="save-project-inline">Save project now</button>' : ""}
          </div>`}
      </section>
      ${latest(app)}
    </aside>`;
}

export function renderDub(app) {
  if (!app.session) return "";
  return `
    <div class="stack-24 wide">
      <header class="stage-heading"><h1>Set up your dub</h1><p class="muted">Choose voices, fit takes to the dialogue, and balance the mix.</p></header>
      <div class="layout">
        <div class="main-col stack-16">${settings(app)}</div>
        ${readiness(app)}
      </div>
    </div>`;
}

async function saveSpeaker(app, index) {
  const voice = document.querySelector(`[data-speaker="${index}"][data-speaker-field="voice"]`).value;
  const volume = Number(document.querySelector(`[data-speaker="${index}"][data-speaker-field="volume"]`).value);
  try {
    const data = await api.post("speaker", {session: app.session.id, index, voice, volume});
    app.setSession(data.session);
  } catch (error) {
    toast(error.message, {error: true});
    app.render();
  }
}

export function bindDub(app) {
  window.H3AudioKit?.onLibraryChanged?.(async () => {
    if (app.sessionId && app.screen === "dub") {
      try { await app.refresh({includePlayer: false}); } catch (_) { /* ignore */ }
    }
  });
  const screen = document.getElementById("screen");
  screen.addEventListener("click", async (event) => {
    if (app.screen !== "dub" || !app.session) return;
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const s = app.settings;
    if (action === "timing") {
      s.timing = target.dataset.key;
      app.timingTouched = true;
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "save-project-inline") {
      app.promptSaveProject?.();
    } else if (action === "audition-speaker") {
      const idx = Number(target.dataset.speaker);
      const audioEl = screen.querySelector(`[data-speaker-audio="${idx}"]`);
      const voiceSel = screen.querySelector(`[data-speaker="${idx}"][data-speaker-field="voice"]`);
      screen.querySelectorAll(".speaker-card").forEach((c) => c.classList.remove("is-auditioning"));
      target.closest(".speaker-card")?.classList.add("is-auditioning");
      if (audioEl) {
        const chosenVoice = voiceSel?.value || "";
        const card = app.session.speakers?.cards?.[idx];
        const refTag = card?.upload?.file || (typeof card?.ref_line === "number" ? `ref${card.ref_line}` : "auto");
        const params = {session: app.session.id, speaker: idx, voice: chosenVoice};
        if (!chosenVoice) params.v = `${app.session.source?.version || "1"}:${refTag}`;
        const nextSrc = api.url("speaker-sample", params);
        audioEl.hidden = false;
        if (audioEl.dataset.src !== nextSrc) {
          audioEl.src = nextSrc;
          audioEl.dataset.src = nextSrc;
        }
        audioEl.currentTime = 0;
        audioEl.play().catch(() => {});
      }
    } else if (action === "upload-speaker-voice") {
      const idx = Number(target.dataset.speaker);
      screen.querySelector(`[data-speaker-voice-file="${idx}"]`)?.click();
    } else if (action === "clear-speaker-ref") {
      const idx = Number(target.dataset.speaker);
      try {
        const data = await api.post("speaker/reference", {session: app.session.id, speaker: idx, ref_line: null});
        app.setSession(data.session, {keepSettings: true});
        toast("Restored automatic clean reference selection.");
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "clear-speaker-upload") {
      const idx = Number(target.dataset.speaker);
      try {
        const data = await api.post("speaker/reference", {session: app.session.id, speaker: idx, clear_upload: true});
        app.setSession(data.session, {keepSettings: true});
        toast("Cleared uploaded speaker clip.");
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "browse-voices") {
      const idx = Number(target.dataset.speaker);
      window.H3AudioKit?.openVoicePickerModal?.({
        callerLabel: "Dubbing",
        onSelect: async (voice) => {
          const sel = screen.querySelector(`[data-speaker="${idx}"][data-speaker-field="voice"]`);
          if (sel && voice?.key) {
            if (![...sel.options].some((o) => o.value === voice.key)) {
              sel.add(new Option(voice.name || voice.key, voice.key));
            }
            sel.value = voice.key;
            await saveSpeaker(app, idx);
            app.render();
          }
        },
        onDesignNew: () => window.H3PageCommon?.openStudio?.("audio"),
      });
    } else if (action === "to-result") {
      app.go("result");
    } else if (action === "to-review") {
      app.filter = "attention";
      app.go("review");
    } else if (action === "dub") {
      app.startRun("dub", {session: app.session.id, voice_mode: s.voice_mode, preset: s.preset, timing: selectedTiming(app),
        max_speed: s.max_speed, parallel: s.parallel, speech_takes: Number(s.speech_takes || 1), speech_volume: s.speech_volume,
        background_volume: s.background_volume, keep_original: s.keep_original, regenerate: s.regenerate,
        word_timing: s.word_timing, tts_engine: s.tts_engine || app.boot.default_tts_engine || "drama3",
        fallback_failed_takes: !!s.fallback_failed_takes,
        fill_empty_with_original: !!s.fill_empty_with_original,
        denoise_references: !!s.denoise_references});
    } else if (action === "interrupt") {
      try {
        toast((await api.post("interrupt", {kind: "dub", session: app.session.id})).message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    }
  });
  screen.addEventListener("input", (event) => {
    if (app.screen !== "dub") return;
    const field = event.target;
    if (field.dataset.speakerField === "volume") {
      document.querySelector(`[data-volume-out="${field.dataset.speaker}"]`).textContent = `${field.value}%`;
    }
  });
  screen.addEventListener("change", async (event) => {
    if (app.screen !== "dub") return;
    if (event.target.dataset.speakerField) {
      saveSpeaker(app, Number(event.target.dataset.speaker));
      return;
    }
    if (event.target.dataset.speakerRef !== undefined) {
      const idx = Number(event.target.dataset.speakerRef);
      const val = event.target.value;
      try {
        const data = await api.post("speaker/reference", {
          session: app.session.id,
          speaker: idx,
          ref_line: val === "" ? null : Number(val),
        });
        app.setSession(data.session, {keepSettings: true});
        toast(val === "" ? "Using automatic reference line." : `Pinned Line ${Number(val) + 1} as speaker reference.`);
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
        app.render();
      }
      return;
    }
    if (event.target.dataset.speakerVoiceFile !== undefined) {
      const idx = Number(event.target.dataset.speakerVoiceFile);
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      try {
        const form = new FormData();
        form.append("file", file, file.name);
        form.append("session", app.session.id);
        form.append("speaker", String(idx));
        const data = await api.post("speaker/voice-upload", form);
        app.setSession(data.session, {keepSettings: true});
        toast(`Uploaded reference clip "${file.name}".`);
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    }
  });
}
