// Step 1, Source: the file, its languages, how to find the lines, and the analysis.

import {api} from "./api.js";
import {clock, copyText, esc, icon, promptOptions, rich, seg, size, toast} from "./ui.js";

const CUSTOM = "__custom";
const SAME_HINT = "No translation: fix lines, or rewrite them for an audience.";
let planKey = "";
let planTimer = null;

const isSame = (app) => app.settings.target_language === app.boot.same;
const selectedPipeline = (app) => (app.boot.pipelines.find((p) => p.key === app.settings.pipeline)
  || app.boot.pipelines.find((p) => p.key === app.boot.default_pipeline) || app.boot.pipelines[0]).key;
const selectedMossBackend = (app) => (app.boot.moss_backends.find((b) => b.key === app.settings.moss_backend)
  || app.boot.moss_backends[0]).key;
const selectedMossModel = (app) => app.boot.moss_models.find((m) => m.key === app.settings.moss_model)?.key
  || app.boot.default_moss_model;
const gemini = (app) => app.boot.translators[1].key;

function fileCard(source, {replace = true, audition = false} = {}) {
  if (!source) return "";
  const length = source.seconds ? clock(source.seconds, false) : "";
  const mediaUrl = source.path ? api.url("source-media", {path: source.path, ...(source.version ? {v: source.version} : {})}) : "";
  const isVideo = source.kind === "Video";
  return `
    <div class="stack-10">
      <div class="file-card">
        <button type="button" class="file-thumb file-thumb-btn" data-action="toggle-audition"
          aria-pressed="${audition}" aria-label="${audition ? "Hide source preview" : "Preview source"}">
          ${icon("play", 30)}${length ? `<span>${length}</span>` : ""}
        </button>
        <div class="file-info">
          <div class="row row-wrap align-center">
            <strong>${esc(source.name)}</strong>
            ${source.kind ? `<span class="chip ${isVideo ? "" : "chip-quiet"}">${esc(source.kind)}</span>` : ""}
          </div>
          <div class="file-meta-strip mono muted small">${[length && `${length}`, size(source.size)].filter(Boolean).map((item) => `<span>${esc(item)}</span>`).join("")}</div>
          <div class="row row-wrap">
            <button type="button" class="btn btn-small" data-action="toggle-audition">${audition ? "Hide preview" : "Preview source"}</button>
            ${replace ? '<button type="button" class="btn btn-small" data-action="replace-file">Replace file</button>' : ""}
          </div>
        </div>
      </div>
      ${audition && mediaUrl ? (isVideo
        ? `<video class="source-preview-media" controls preload="metadata" src="${esc(mediaUrl)}"></video>`
        : `<audio class="source-preview-audio" controls preload="metadata" src="${esc(mediaUrl)}"></audio>`) : ""}
    </div>`;
}

function sourceTabs(app) {
  const tab = app.sourceTab;
  const tabs = [["upload", "Upload"], ["media", "From Media"], ["sessions", "Earlier session"]];
  let body = "";
  if (tab === "upload") {
    body = app.source ? fileCard(app.source, {audition: !!app.sourceAudition}) : `
      <label class="drop" data-drop>
        <input class="sr-only" type="file" aria-label="Choose a video or audio recording" accept="video/*,audio/*,.mkv,.m4v,.flac,.m4a" data-action="upload">
        <strong>Drop a video or audio recording</strong>
        <span class="btn">${icon("upload", 16)} Choose a file</span>
        <span class="muted small">MP4, MOV, MKV, WEBM, MP3, WAV, FLAC, OGG, M4A</span>
      </label>`;
  } else if (tab === "media") {
    const q = (app.mediaQuery || "").trim().toLowerCase();
    const filtered = q ? app.media.filter((item) => (item.name || item.label || "").toLowerCase().includes(q)) : app.media;
    body = `
      <div class="stack-10">
        <div class="row row-wrap row-end-align">
          <label class="field grow">Filter Media
            <input type="search" placeholder="Search video or audio filename…" value="${esc(app.mediaQuery || "")}" data-action="media-filter">
          </label>
          <label class="field grow-2">Video or audio in Media
            <select data-action="media">
              <option value="">${filtered.length ? `Choose a file (${filtered.length})…` : (app.media.length ? "No matches for filter" : "Nothing in Media yet")}</option>
              ${filtered.map((item) => `<option value="${esc(item.path)}" ${app.source?.path === item.path ? "selected" : ""}>${esc(item.label)}${item.size ? ` (${size(item.size)})` : ""}</option>`).join("")}
            </select>
          </label>
          ${(app.boot.gpu || app.boot.local_tools) && window.H3AudioKit?.openMediaClipModal ? '<button type="button" class="btn" data-action="browse-media-modal">Browse…</button>' : ""}
          <button type="button" class="btn" data-action="refresh-media">Refresh</button>
        </div>
        <p class="muted small">Online videos: download them first in <strong>Media → Download from a URL</strong>; they
          appear here when done. Picking one replaces an upload.</p>
        ${app.source ? fileCard(app.source, {replace: false, audition: !!app.sourceAudition}) : ""}
      </div>`;
  } else {
    body = `
      <p class="muted small">Analyzed sessions are kept for 14 days. Opening one restores its edited lines and dub
        language, and opens Review lines.</p>
      <div class="stack-8">${app.recent.length ? app.recent.map((item) => `
        <button type="button" class="session-row" data-action="open-session" data-id="${esc(item.id)}">
          <span class="grow"><strong>${esc(item.name)}</strong><span class="muted small">${esc(item.detail)}</span></span>
          <span class="muted small">${esc(item.when)}</span>
        </button>`).join("") : '<p class="muted">No analyzed sessions yet.</p>'}</div>`;
  }
  return `
    <section class="card" aria-labelledby="src-h">
      <div class="card-head">
        <div class="row align-center">
          <h2 id="src-h">Source media</h2>
          ${app.source ? '<span class="chip">Loaded</span>' : ""}
        </div>
        <div class="tabs-pill" role="tablist">${tabs.map(([key, label]) => `
          <button type="button" role="tab" aria-selected="${tab === key}" data-action="source-tab" data-tab="${key}">${label}</button>`).join("")}
        </div>
      </div>
      <div class="card-body">${body}</div>
    </section>`;
}

function styleField(app, {rewrite}) {
  const key = rewrite ? "rewrite_style" : "style";
  const names = rewrite ? app.boot.rewrite_styles : app.boot.styles;
  const current = app.settings[key];
  const custom = app.customStyle?.[key] || (current && !names.includes(current));
  const selectedVal = custom ? CUSTOM : current;
  return `
    <div class="field">${rewrite ? "Rewrite style" : "Translation style"}
      <span class="muted small">${rewrite ? "Who the new version is for. Translation notes still keep your terms."
        : "How Hy-MT and Gemini should phrase it. Applies to lines translated from now on."}</span>
      <div class="style-pills" role="group" aria-label="${rewrite ? "Rewrite style" : "Translation style"}">
        ${[...names.map((name) => [name, name]), [CUSTOM, "Your own…"]].map(([value, label]) => `
          <button type="button" class="style-pill" data-seg="${esc(key)}" data-value="${esc(value)}"
            aria-pressed="${String(value) === String(selectedVal)}">${esc(label)}</button>`).join("")}
      </div>
      ${custom ? `<input data-setting="${key}" value="${esc(names.includes(current) ? "" : current)}"
        placeholder="${rewrite ? "e.g. for 8-year-olds learning science" : "e.g. for adults over 60, warm and unhurried"}"
        aria-label="Your own style">` : ""}
    </div>`;
}

function rewriter(app) {
  const cards = [
    [gemini(app), "Gemini", "Recommended", "Best at retelling for an audience."],
    ["hand", "By hand", "Recommended", "Copy the prompt into any chat model in Review lines. No key."],
    ...((app.boot.gpu || app.boot.local_tools) ? [[app.boot.translators[0].key, "Hy-MT2", "Experimental",
      "On this server. A translation model; it may change little."]] : []),
  ];
  const current = app.settings.rewrite_by_hand ? "hand" : app.settings.translator;
  return `
    <div class="field">Rewriter <span class="muted small">Who retells the lines.</span>
      <div class="pick-grid three" role="radiogroup" aria-label="Rewriter">${cards.map(([key, label, badge, desc]) => `
        <button type="button" role="radio" class="pick" aria-checked="${current === key}" data-action="rewriter" data-key="${esc(key)}">
          <span class="dot"></span><span><strong>${label}</strong>
          <span class="badge ${badge === "Experimental" ? "warn" : ""}">${badge}</span>
          <span class="muted small">${desc}</span></span>
        </button>`).join("")}
      </div>
    </div>`;
}

function languages(app) {
  const same = isSame(app);
  const options = [app.boot.same, ...app.boot.target_languages];
  const target = app.settings.target_language;
  const custom = !options.includes(target);
  return `
    <section class="card card-pad stack-16" aria-labelledby="lang-h">
      <div class="row row-wrap align-center">
        <h2 id="lang-h" class="grow">Languages and tone</h2>
        <div class="seg" role="group" aria-label="Dubbing language mode">
          <button type="button" data-action="translate-mode" aria-pressed="${!same}">Translate</button>
          <button type="button" data-action="same" aria-pressed="${same}">Same language · Fix / Rewrite</button>
        </div>
      </div>
      <div class="row row-wrap align-start">
        <label class="field grow">Spoken language
          <select data-setting="source_language">${app.boot.source_languages.map((name) => `
            <option ${name === app.settings.source_language ? "selected" : ""}>${esc(name)}</option>`).join("")}</select>
        </label>
        <span class="arrow" aria-hidden="true">→</span>
        <div class="field grow">
          <label for="dub-into">Dub into</label>
          <select id="dub-into" data-action="target-language">
            ${options.map((name) => `<option value="${esc(name)}" ${name === target ? "selected" : ""}>${esc(name)}</option>`).join("")}
            <option value="" ${custom ? "selected" : ""}>Other language…</option>
          </select>
          ${custom ? `<label for="custom-target">Language name</label>
            <input id="custom-target" data-setting="target_language" value="${esc(target)}" autocomplete="off">` : ""}
          <span class="muted small">${same ? SAME_HINT : `Choose <button type="button" class="linkish" data-action="same">Same as spoken</button> to fix or rewrite lines.`}</span>
        </div>
      </div>
      ${same ? `
        <div class="sub stack-8">
          <span class="field-label">New text starts as</span>
          ${seg("rewrite", [[false, "A copy of what was said"], [true, "A rewrite for an audience"]], app.settings.rewrite,
            {label: "New text starts as"})}
          <span class="muted small">${app.settings.rewrite
            ? "Every line is retold in the same language, in the style below. Lines the rewrite leaves unchanged keep their audio."
            : "The translate step is skipped. Edit only the lines you want to fix; only edited lines are voiced."}</span>
        </div>
        ${app.settings.rewrite ? styleField(app, {rewrite: true}) + rewriter(app) : ""}`
        : styleField(app, {rewrite: false})}
      <label class="field">Translation notes
        <span class="muted small">Names and terms to keep. Sent to the translator and to Gemini's transcription.</span>
        <textarea data-setting="notes" rows="2" placeholder="e.g. Keep the name Mei.">${esc(app.settings.notes)}</textarea>
      </label>
    </section>`;
}

function pipelineBadge(p) {
  const key = String(p.key || "").toLowerCase();
  const label = String(p.label || "").toLowerCase();
  if (label.includes("by hand") || key.includes("manual")) return "NO KEY · JSON";
  if (label.includes("mai") || key.includes("mai")) return "AZURE · CLOUD";
  if (label.includes("transcribe 1") || key.includes("transcribe 1")) return "GOOGLE · CLOUD";
  if (p.cloud || label.includes("gemini")) return "CLOUD · ALL-IN-1";
  if (label.includes("nemotron") || key.includes("nemotron")) return "NVFP4 · OVERLAP";
  if (label.includes("moss") || key.includes("moss")) return "LOCAL · MULTI";
  if (label.includes("cohere") || key.includes("cohere")) return "LOCAL · 2B · MULTI";
  return "LOCAL · MULTI";
}

function transcription(app) {
  const s = app.settings;
  const pipe = selectedPipeline(app);
  const manual = pipe === app.boot.pipelines.find((p) => p.label === "Gemini by hand")?.key;
  const same = isSame(app);
  const translator = app.settings.translator;
  const cloud = pipe === app.boot.pipelines.find((p) => p.label === "Gemini (cloud)")?.key;
  const geminiTranscribe = Boolean(cloud || manual);
  const transcribeTagsAvailable = geminiTranscribe && (app.settings.translate || same);
  const needsGemini = cloud
    || (translator === gemini(app) && (!same || app.settings.rewrite) && !app.settings.rewrite_by_hand);
  // Any Gemini prompt that writes the new text: transcription that translates, the translator or rewriter.
  const prompted = same ? app.settings.rewrite && (translator === gemini(app) || app.settings.rewrite_by_hand)
    : app.settings.translate && (cloud || manual || translator === gemini(app));
  const prepare = app.runs.analyze;
  const speech = prepare && prepare.task === "prepare" && prepare.file && !prepare.active
    ? `<a class="btn btn-small" href="${api.url("run-file", {id: prepare.id})}">${icon("download", 14)} ${esc(prepare.file)}</a>` : "";
  return `
    <section class="card card-pad stack-14" aria-labelledby="tr-h">
      <div class="row row-wrap align-center">
        <div class="grow">
          <h2 id="tr-h">How to find the lines</h2>
          <p class="muted small">Who speaks when, every line transcribed${same ? "" : ", then translated"} — or import an existing SRT / VTT / CSV file.</p>
        </div>
        <button type="button" class="btn btn-small" data-action="import-source-subtitles" ${app.source ? "" : "disabled"}
          title="${app.source ? "Skip transcription and create lines directly from an SRT, VTT, CSV, or JSON subtitle file" : "Choose a video or audio source first"}">
          ${icon("upload", 14)} Import SRT / VTT / CSV…
        </button>
        <input type="file" data-source-subtitles-file accept=".srt,.vtt,.csv,.tsv,.json,text/plain,text/vtt,text/csv" hidden>
        <div class="vocal-inline-pill" title="Keeps music and effects under the dub and gives clean voice references. Off: original is ducked under the dub.">
          <label class="check">
            <input type="checkbox" data-setting="separate" data-redraw ${s.separate ? "checked" : ""}>
            <span>Separate vocals</span>
          </label>
          ${s.separate ? `
            <select data-setting="separator_model" data-redraw aria-label="Vocal separation model">
              ${app.boot.separators.map((name) => `<option value="${esc(name)}" ${name === s.separator_model ? "selected" : ""}>${esc(name.replace(" (", " · ").replace(")", ""))}</option>`).join("")}
            </select>` : ""}
        </div>
      </div>
      <div class="pick-grid" role="radiogroup" aria-label="Transcription">${app.boot.pipelines.map((p) => `
        <button type="button" role="radio" class="pick" aria-checked="${p.key === pipe}" data-action="pipeline" data-key="${esc(p.key)}">
          <span class="dot"></span><span><span class="pipe-head"><strong>${esc(p.label)}</strong><span class="pipe-badge">${pipelineBadge(p)}</span></span><span class="muted small">${esc(p.desc)}</span></span>
        </button>`).join("")}
      </div>
      ${pipe === app.boot.cohere_pipeline ? `
        <label class="field inline">Transcript style
          <select data-setting="cohere_transcript_mode">${(app.boot.cohere_transcript_modes || []).map((m) => `
            <option value="${esc(m.key)}" ${m.key === (s.cohere_transcript_mode || "verbatim") ? "selected" : ""}>${esc(m.label)}</option>`).join("")}</select>
          <span class="muted small">14 languages (or Auto-detect) with OmniVAD turn splitting, 10 ms word timing, and Desert Ant Align.</span>
        </label>` : ""}
      ${((app.boot.gpu || app.boot.diarization) && (app.boot.diarization_pipelines || []).includes(pipe)) ? `
        <div class="sub stack-10">
          <label class="check">
            <input type="checkbox" data-setting="diarize_speakers" data-redraw ${s.diarize_speakers !== false ? "checked" : ""}>
            <span><strong>Detect speakers &amp; overlaps</strong> <span class="muted small">· attributes word timestamps to speakers and unlocks per-speaker voices</span></span>
          </label>
          ${s.diarize_speakers !== false ? `
            <div class="indent stack-10">
              <label class="field inline">Speaker diarizer
                <select data-setting="diarization_backend" data-redraw>${(app.boot.diarization_backends || [
                  {key: "nemotron", label: "Nemotron 3 Diarization (open · up to 8 speakers)"},
                ]).map((b) => `
                  <option value="${esc(b.key)}" ${b.key === (s.diarization_backend || "nemotron") ? "selected" : ""}>${esc(b.label)}</option>`).join("")}</select>
              </label>
              <label class="check">
                <input type="checkbox" data-setting="separate_overlaps" data-redraw ${s.separate_overlaps ? "checked" : ""}>
                <span>Separate overlapping speech <span class="muted small">· uses SR-CorrNet + WeSpeaker to isolate and transcribe 2–5 simultaneous voices</span></span>
              </label>
              <label class="check">
                <input type="checkbox" data-setting="match_voices" data-redraw ${s.match_voices ? "checked" : ""}>
                <span>Persistent voice identity &amp; character matching (WeSpeaker) <span class="muted small">· matches registered Voice Library characters and keeps speaker IDs across scenes</span></span>
              </label>
              ${s.match_voices ? `
                <div class="row row-wrap align-end">
                  <label class="field inline grow">Character voices
                    <select data-setting="voice_group">
                      <option value="" ${!s.voice_group ? "selected" : ""}>All saved voices</option>
                      ${(app.boot.voice_groups || ["Global"]).map((grp) => `
                        <option value="${esc(grp)}" ${grp === s.voice_group ? "selected" : ""}>${esc(grp)}</option>`).join("")}
                    </select>
                  </label>
                  <label class="field inline grow">Scene identity bank
                    <input data-setting="identity_scope" value="${esc(s.identity_scope || "")}" placeholder="${esc(app.project?.name || "default")}">
                  </label>
                  <button type="button" class="btn btn-small" data-action="clear-identity-bank">Reset bank</button>
                </div>` : ""}
              ${(s.diarization_backend || "nemotron") === "pyannote" ? `
                <div class="row row-wrap align-center">
                  <label class="field inline">Min speakers
                    <input type="number" min="0" max="20" step="1" style="width:72px" data-setting="min_speakers" value="${Number(s.min_speakers || 0)}">
                  </label>
                  <label class="field inline">Max speakers
                    <input type="number" min="0" max="20" step="1" style="width:72px" data-setting="max_speakers" value="${Number(s.max_speakers || 0)}">
                  </label>
                  <span class="muted small">0 = auto-detect speaker count</span>
                </div>` : ""}
            </div>` : ""}
        </div>` : ""}
      ${pipe === app.boot.moss_pipeline ? `
        <label class="field inline">MOSS model
          <select data-setting="moss_model">${app.boot.moss_models.map((m) => `
            <option value="${esc(m.key)}" ${m.key === selectedMossModel(app) ? "selected" : ""}>${esc(m.label)}</option>`).join("")}</select>
        </label>
        <label class="field inline">MOSS backend
          <select data-setting="moss_backend">${app.boot.moss_backends.map((b) => `
            <option value="${esc(b.key)}" ${b.key === selectedMossBackend(app) ? "selected" : ""}>${esc(b.label)}</option>`).join("")}</select>
          <span class="muted small">Native moss-serve starts in seconds with low dynamic VRAM and concurrent batching; Python runs one recording without a server.</span>
        </label>` : ""}
      ${pipe === app.boot.mai_pipeline ? `
        <div class="sub">
          <p class="muted small" style="margin:0">${app.boot.mai_configured
            ? "Azure MAI-Transcribe-2.5 (East US) is configured with <code>maispeech_api_key</code>. Separates speakers and returns word-level timestamps."
            : "Requires <code>maispeech_api_key</code> (or <code>MAISPEECH_API_KEY</code>) in <code>.env</code>, Colab Secrets, or Modal secrets."}</p>
        </div>` : ""}
      ${pipe === app.boot.gemini_transcribe_pipeline ? (() => {
        const gt = app.boot.gemini_transcribe || {};
        const tiers = gt.tiers || [
          {key: "free", label: "Free (GEMINI_FREE_API_KEY · up to 1 hour)", env_var: "GEMINI_FREE_API_KEY", configured: !!gt.free_configured},
          {key: "paid", label: "Paid (GEMINI_API_KEY · up to 8 hours)", env_var: "GEMINI_API_KEY", configured: !!gt.paid_configured},
        ];
        const tier = tiers.find((t) => t.key === s.gemini_transcribe_tier) || tiers[0];
        const statusMsg = tier.configured
          ? `Configured with <code>${esc(tier.env_var)}</code>. Separates speakers (up to 15 min) and returns word-level timestamps.`
          : `Requires <code>${esc(tier.env_var)}</code> in <code>.env</code>, server environment, or Colab/Modal secrets${tier.key === "paid" ? " (or a temporary Gemini key in System)" : ""}.`;
        return `
        <div class="sub stack-8">
          <label class="field inline">Gemini Transcribe 1 tier
            <select data-setting="gemini_transcribe_tier" data-redraw>${tiers.map((t) => `
              <option value="${esc(t.key)}" ${t.key === tier.key ? "selected" : ""}>${esc(t.label)}</option>`).join("")}</select>
          </label>
          <p class="muted small" style="margin:0">${statusMsg}</p>
        </div>`;
      })() : ""}
      ${manual ? `
        <div class="sub stack-12">
          <strong>Run it yourself in a chat model</strong>
          <p class="muted small">Copy the prompt into Gemini or a compatible chat model. Attach either the original
            video with its soundtrack for visual speaker hints, or audio from the same source.</p>
          <div class="row row-wrap">
            <button type="button" class="btn btn-small" data-action="copy-source-prompt">Copy prompt</button>
            <button type="button" class="btn btn-small" data-action="prepare-audio" data-busy="analyze">Prepare audio</button>
            ${speech}
          </div>
          <label class="field">Reply
            <textarea class="mono" rows="5" data-action="manual-reply" placeholder='{"speakers": [...], "segments": [...]}'>${esc(app.manualReply)}</textarea>
            <span class="muted small">Checked before anything slow starts. Lines left without new text wait in Review lines.</span>
          </label>
        </div>` : ""}
      ${same ? "" : `
        <div class="row row-wrap align-center">
          <label class="field inline">Translator
            <select data-setting="translator" data-redraw>${app.boot.translators.filter((t) => app.boot.gpu || app.boot.local_tools || t.key === gemini(app)).map((t) => `
              <option value="${esc(t.key)}" ${t.key === translator ? "selected" : ""}>${esc(t.label)}</option>`).join("")}</select>
          </label>
          <label class="check"><input type="checkbox" data-setting="translate" ${app.settings.translate ? "checked" : ""}>
            <span>Translate now <span class="muted small">(off: transcribe only)</span></span></label>
          ${translator !== gemini(app) ? `<label class="check"><input type="checkbox" data-setting="translation_context"
            ${app.settings.translation_context ? "checked" : ""}><span>Include previous lines <span class="muted small">(Hy-MT, slower)</span></span></label>` : ""}
        </div>`}
      ${needsGemini ? `
        <div class="sub row row-wrap align-center" style="justify-content:space-between;">
          <div class="stack-4">
            <span class="small"><strong>Global LLM</strong> · ${esc(app.boot.global_llm?.summary || "Configured in System")}</span>
            <span class="muted small">${cloud
              ? `Audio transcription uses Gemini (${esc(app.boot.global_llm?.gemini_model || app.settings.gemini_model)}). Translation, rewrite, and speech tag enhancement use the global LLM.`
              : "Translation, rewrite, and speech tag enhancement use the global LLM configured in System."}</span>
          </div>
          ${window.H3PageCommon?.openSystem ? '<button type="button" class="btn btn-small" data-action="open-system">Configure in System ↗</button>' : ""}
        </div>` : ""}
      ${(prompted || transcribeTagsAvailable) ? `<div class="sub stack-8"><strong>LLM prompt options</strong>
        ${promptOptions(app.settings, {same, translateOptions: prompted, transcribe: transcribeTagsAvailable})}</div>` : ""}
    </section>`;
}

function options(app) {
  const s = app.settings;
  const pipe = selectedPipeline(app);
  const local = (app.boot.gpu || app.boot.local_tools) && pipe === app.boot.pipelines[0].key;
  const cohere = (app.boot.gpu || app.boot.cohere) && pipe === app.boot.cohere_pipeline;
  const cohereVad = s.cohere_vad !== false;
  const diarTag = (s.diarization_backend || "nemotron") === "pyannote" ? "Pyannote" : "Nemotron 3 Diar";
  const summary = [s.separate ? `Separate vocals · ${s.separator_model.split(" (")[0]}` : "No vocal separation",
    s.reuse ? "Reuse earlier results" : "Redo earlier results",
    ...(local ? [s.aligner ? "Word timing" : "No word timing", `Join < ${Number(s.merge_gap).toFixed(2)} s`,
      ...(s.refine_timestamps ? ["Align"] : []),
      ...(s.diarize_speakers !== false ? [s.match_voices ? `${diarTag} + WeSpeaker` : diarTag] : [])] : []),
    ...(cohere ? [cohereVad ? `OmniVAD · Join < ${Number(s.merge_gap).toFixed(2)} s` : "No VAD",
      ...(s.refine_timestamps ? ["Align"] : []),
      ...(s.diarize_speakers !== false ? [s.match_voices ? `${diarTag} + WeSpeaker` : diarTag] : [])] : [])].join(" · ");
  return `
    <section class="card">
      <button type="button" class="disclosure" aria-expanded="${app.optionsOpen}" data-action="toggle-options">
        ${icon("chevron")}<strong>More options</strong><span class="muted small">${esc(summary)}</span>
      </button>
      ${app.optionsOpen ? `
        <div class="card-body stack-14 top-line">
          <label class="check"><input type="checkbox" data-setting="separate" data-redraw ${s.separate ? "checked" : ""}>
            <span><strong>Separate vocals from the background</strong><br><span class="muted small">Keeps music and
            effects under the dub and gives clean voice references. Off: the original is ducked under the dub.</span></span></label>
          ${s.separate ? `<div class="field indent">Separation model
            ${seg("separator_model", app.boot.separators.map((name) => [name, name.replace(" (", " · ").replace(")", "")]), s.separator_model,
              {label: "Separation model"})}</div>` : ""}
          <label class="check"><input type="checkbox" data-setting="reuse" ${s.reuse ? "checked" : ""}>
            <span><strong>Reuse earlier results for this file</strong><br><span class="muted small">Same file and
            settings lend their separated vocals and transcript. Untick to redo both, e.g. to rerun a failed refinement.</span></span></label>
          ${local ? `
            <div class="sub stack-12">
              <strong>Qwen3-ASR</strong>
              <label class="check"><input type="checkbox" data-setting="aligner" ${s.aligner ? "checked" : ""}>
                <span>Word timing with Qwen3-ForcedAligner <span class="muted small">· splits long speech at sentence ends</span></span></label>
              <label class="slider-row"><span>Join pauses shorter than</span>
                <input type="range" min="0" max="1.5" step="0.05" value="${s.merge_gap}" data-setting="merge_gap" data-format="s">
                <output class="mono" data-output="merge_gap">${Number(s.merge_gap).toFixed(2)} s</output></label>
              <label class="check"><input type="checkbox" data-setting="refine_timestamps" ${s.refine_timestamps ? "checked" : ""}>
                <span>Refine speech boundaries with <a href="https://desertant.com/models/align/" target="_blank" rel="noopener">Align</a>
                (experimental)<br><span class="muted small">Keeps the original timing on failure. Needs Linux and Node.js 22+.</span></span></label>
            </div>` : ""}
          ${cohere ? `
            <div class="sub stack-12">
              <strong>Cohere Transcribe 2.0</strong>
              <label class="check"><input type="checkbox" data-setting="cohere_vad" data-redraw ${cohereVad ? "checked" : ""}>
                <span>Split speech turns with OmniVAD <span class="muted small">· keeps speaker pauses as separate lines</span></span></label>
              ${cohereVad ? `<label class="slider-row"><span>Join pauses shorter than</span>
                <input type="range" min="0" max="1.5" step="0.05" value="${s.merge_gap}" data-setting="merge_gap" data-format="s">
                <output class="mono" data-output="merge_gap">${Number(s.merge_gap).toFixed(2)} s</output></label>` : ""}
              <label class="check"><input type="checkbox" data-setting="refine_timestamps" ${s.refine_timestamps ? "checked" : ""}>
                <span>Refine speech boundaries with <a href="https://desertant.com/models/align/" target="_blank" rel="noopener">Align</a>
                <br><span class="muted small">Runs after Cohere's 10 ms word timing; keeps original timing on failure. Needs Linux and Node.js 22+.</span></span></label>
            </div>` : ""}
        </div>` : ""}
    </section>`;
}

function analyzeCard(app) {
  const auto = app.boot.gpu && app.settings.auto_mode;
  const s = app.settings;
  const engineLabel = (app.boot.tts_engines || []).find((e) => e.key === (s.tts_engine || app.boot.default_tts_engine || "drama3"))?.label || "Drama 3";
  const timingLabel = (app.boot.timings || []).find((t) => t.key === s.timing)?.label || s.timing;
  return `
    <aside class="rail">
      <section class="card card-pad stack-16" aria-labelledby="an-h">
        <div><h2 id="an-h">${auto ? "Auto-dub" : "Analyze"}</h2><p class="muted">${!app.source ? "Add a recording to begin." : auto ? "Generate the dub without pausing for review." : "When analysis finishes, your lines open for review."}</p></div>
        <div class="auto-box ${auto ? "is-on" : ""}">
          <label class="check"><input type="checkbox" data-setting="auto_mode" data-redraw ${auto ? "checked" : ""} ${app.boot.gpu ? "" : "disabled"}><span><strong>Auto mode</strong> · analyze through to the finished dub</span></label>
          ${auto ? `
            <details class="sub">
              <summary><strong>Dub defaults</strong> <span class="muted small">· ${esc(engineLabel)} · ${esc(timingLabel)}</span></summary>
              <div class="stack-10 top-gap">
                ${app.boot.tts_engines ? `<div class="field">Speech engine ${seg("tts_engine", app.boot.tts_engines.map((e) => [e.key, e.label]), s.tts_engine || app.boot.default_tts_engine || "drama3", {label: "Speech engine"})}</div>` : ""}
                <div class="field">Delivery ${seg("preset", app.boot.presets.map((p) => [p, p]), s.preset, {label: "Delivery"})}</div>
                <label class="field">Timing
                  <select data-setting="timing">${app.boot.timings.map((t) => `<option value="${esc(t.key)}" ${t.key === s.timing ? "selected" : ""}>${esc(t.label)}</option>`).join("")}</select>
                </label>
              </div>
            </details>` : ""}
        </div>
        <ol class="plan" id="plan">${planItems(app.plan)}</ol>
        <div class="run-status" data-run="analyze" hidden><span class="spinner" aria-hidden="true"></span>
          <span data-run-status role="status"></span></div>
        <div class="row">
          <button type="button" class="btn btn-primary grow" data-action="analyze" data-busy="analyze" data-locked="${!app.source}">${auto ? "Auto-dub source" : "Analyze source"}</button>
          <button type="button" class="btn" data-stop="analyze" data-action="interrupt" data-kind="analyze" disabled>Interrupt</button>
        </div>
      </section>
      ${app.session ? '<p class="muted small rail-note">Already analyzed? <button type="button" class="linkish" data-action="to-review">Go to Review lines →</button></p>' : ""}
    </aside>`;
}

function planItems(steps) {
  return steps.map((step, index) => `
    <li data-plan-step="${esc(step.key)}"><span class="plan-mark" aria-hidden="true">${index + 1}</span>
      <span><strong>${esc(step.title)}</strong><span class="muted small">${esc(step.detail)}</span></span></li>`).join("");
}

function schedulePlan(app) {
  const s = app.settings;
  const body = {separate: s.separate, separator_model: s.separator_model, reuse: s.reuse, pipeline: selectedPipeline(app),
    translate: s.translate, translator: s.translator, target_language: s.target_language, rewrite: s.rewrite,
    rewrite_style: s.rewrite_style, drama3_tags: s.drama3_tags, diarize_speakers: s.diarize_speakers !== false,
    diarization_backend: s.diarization_backend || "nemotron",
    separate_overlaps: !!s.separate_overlaps, match_voices: !!s.match_voices};
  const key = JSON.stringify(body);
  if (key === planKey) return;
  planKey = key;
  clearTimeout(planTimer);
  planTimer = setTimeout(async () => {
    try {
      app.plan = (await api.post("plan", body)).steps;
      const list = document.getElementById("plan");
      if (list) list.innerHTML = planItems(app.plan);
    } catch (_) { /* The plan is a preview; the analysis checks its own settings. */ }
  }, 150);
}

export function renderSource(app) {
  schedulePlan(app);
  if (app.sourceTab === "media" && !app.media.length && !app.mediaLoaded) loadMedia(app);
  if (app.sourceTab === "sessions" && !app.recentLoaded) loadRecent(app);
  return `
    <header class="stage-heading"><h1>Set up your source</h1><p class="muted">Choose the recording and the language you want to hear.</p></header>
    <div class="layout">
      <div class="main-col stack-20">
        ${sourceTabs(app)}${languages(app)}${transcription(app)}${options(app)}
      </div>
      ${analyzeCard(app)}
    </div>`;
}

async function loadMedia(app) {
  app.mediaLoaded = true;
  try {
    app.media = (await api.get("media")).media;
    app.render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

async function loadRecent(app) {
  app.recentLoaded = true;
  try {
    app.recent = (await api.get("recent")).sessions;
    app.render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

function selectSource(app, source) {
  if (app.source && app.source.path !== source?.path) {
    app.settings.moss_model = app.boot.default_moss_model;
  }
  app.source = source;
}

async function upload(app, file) {
  if (!file) return;
  toast(`Uploading ${file.name}…`);
  try {
    selectSource(app, (await api.upload(file)).source);
    toast(`${file.name} is ready to analyze.`);
    app.render();
  } catch (error) {
    toast(error.message, {error: true});
  }
}

export function analyzeBody(app, extra = {}) {
  const s = app.settings;
  const same = s.target_language === app.boot.same;
  const style = same && s.rewrite ? s.rewrite_style : s.style;
  return {...s, style, pipeline: selectedPipeline(app), moss_backend: selectedMossBackend(app),
    moss_model: selectedMossModel(app),
    source: app.source?.path || null,
    api_key: app.apiKey, manual_reply: app.manualReply,
    rewrite_by_hand: same && s.rewrite && s.rewrite_by_hand,
    translator: same && s.rewrite_by_hand ? gemini(app) : s.translator,
    rewrite: same && s.rewrite && !s.rewrite_by_hand, project: app.project, ...extra};
}

export function autoBody(app) {
  return analyzeBody(app, {rewrite: app.settings.target_language === app.boot.same && app.settings.rewrite});
}

export function bindSource(app) {
  const screen = document.getElementById("screen");
  screen.addEventListener("click", async (event) => {
    if (app.screen !== "source") return;
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const s = app.settings;
    if (action === "source-tab") {
      app.sourceTab = target.dataset.tab;
      if (app.sourceTab === "sessions") app.recentLoaded = false;
      app.render();
      screen.querySelector('[data-action="source-tab"][aria-selected="true"]')?.focus({preventScroll: true});
    } else if (action === "replace-file") {
      selectSource(app, null);
      app.sourceAudition = false;
      app.sourceTab = "upload";
      app.render();
    } else if (action === "toggle-audition") {
      app.sourceAudition = !app.sourceAudition;
      app.render();
    } else if (action === "open-system") {
      window.H3PageCommon?.openSystem?.();
    } else if (action === "browse-media-modal") {
      window.H3AudioKit?.openMediaClipModal?.({
        kind: "all",
        title: "Choose Video or Audio Source",
        onPick: async (picked) => {
          const path = picked?.path;
          if (!path) return;
          try {
            selectSource(app, (await api.get("source", {path})).source);
            app.render();
          } catch (error) {
            toast(error.message, {error: true});
          }
        },
      });
    } else if (action === "refresh-media") {
      app.mediaLoaded = false;
      app.media = [];
      app.render();
    } else if (action === "open-session") {
      await app.flushSettings?.();
      if (app.isDirty?.() && (app.source || app.sessionId)
          && !(await (app.confirmAction?.({
            title: "Open earlier session?",
            message: "Discard unsaved project changes and open this earlier session?",
            confirmLabel: "Discard & open",
            danger: true,
          }) ?? Promise.resolve(window.confirm("Discard unsaved project changes and open this earlier session?"))))) return;
      app.sessionId = target.dataset.id;
      app.project = null;
      await app.refresh();
      if (app.session) {
        selectSource(app, app.session.source);
        s.target_language = app.session.target_language || s.target_language;
        s.rewrite = app.session.rewrite;
        if (app.session.rewrite_style) s.rewrite_style = app.session.rewrite_style;
        app.go("review");
      }
    } else if (action === "same") {
      if (s.target_language && s.target_language !== app.boot.same) app.lastTargetLanguage = s.target_language;
      s.target_language = app.boot.same;
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "translate-mode") {
      if (s.target_language === app.boot.same) {
        s.target_language = app.lastTargetLanguage || app.boot.target_languages[0] || "English";
        app.render();
        app.settingsChanged?.({immediate: true});
      }
    } else if (action === "pipeline") {
      s.pipeline = target.dataset.key;
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "rewriter") {
      s.rewrite_by_hand = target.dataset.key === "hand";
      if (!s.rewrite_by_hand) s.translator = target.dataset.key;
      app.render();
      app.settingsChanged?.({immediate: true});
    } else if (action === "toggle-options") {
      app.optionsOpen = !app.optionsOpen;
      app.render();
    } else if (action === "copy-source-prompt") {
      try {
        const {prompt} = await api.post("source-prompt", {target_language: s.target_language, translate: s.translate,
          notes: s.notes, style: s.style, shorten_lines: s.shorten_lines, readings: s.readings,
          drama3_tags: s.drama3_tags});
        toast(await copyText(prompt) ? "Prompt copied. Attach either the original video or the audio." : "Copy failed.");
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "prepare-audio") {
      app.startRun("prepare-audio", analyzeBody(app));
    } else if (action === "analyze") {
      if (!app.source) {
        toast("Upload a video or audio file, or pick one from Media.", {error: true});
        return;
      }
      if (app.boot.gpu && s.auto_mode) app.startRun("auto", autoBody(app));
      else app.startRun("analyze", analyzeBody(app));
    } else if (action === "interrupt") {
      try {
        const data = await api.post("interrupt", {kind: target.dataset.kind, session: app.sessionId});
        toast(data.message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "clear-identity-bank") {
      const scope = (s.identity_scope || app.project?.name || "default").trim();
      try {
        const res = await api.post("voice-identities/clear", {scope});
        toast(res.message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "import-source-subtitles") {
      if (!app.source?.path) {
        toast("Choose a video or audio file first.", {error: true});
        return;
      }
      screen.querySelector("[data-source-subtitles-file]")?.click();
    } else if (action === "to-review") {
      app.go("review");
    }
  });
  // Segmented "Your own…" opens a field instead of choosing a preset.
  screen.addEventListener("click", (event) => {
    if (app.screen !== "source") return;
    const button = event.target.closest('[data-seg="style"], [data-seg="rewrite_style"]');
    if (!button) return;
    const key = button.dataset.seg;
    app.customStyle = {...(app.customStyle || {}), [key]: button.dataset.value === CUSTOM};
    if (button.dataset.value === CUSTOM) {
      app.settings[key] = "";
      app.render();
      app.settingsChanged?.();
      setTimeout(() => document.querySelector(`[data-setting="${key}"]`)?.focus(), 0);
    }
  }, true);
  screen.addEventListener("input", (event) => {
    if (app.screen !== "source") return;
    const action = event.target.dataset.action;
    if (action === "manual-reply") app.manualReply = event.target.value;
    if (action === "media-filter") {
      app.mediaQuery = event.target.value;
      const sel = screen.querySelector('select[data-action="media"]');
      if (sel) {
        const q = (app.mediaQuery || "").trim().toLowerCase();
        const filtered = q ? app.media.filter((item) => (item.name || item.label || "").toLowerCase().includes(q)) : app.media;
        sel.innerHTML = `<option value="">${filtered.length ? `Choose a file (${filtered.length})…` : (app.media.length ? "No matches for filter" : "Nothing in Media yet")}</option>`
          + filtered.map((item) => `<option value="${esc(item.path)}" ${app.source?.path === item.path ? "selected" : ""}>${esc(item.label)}${item.size ? ` (${size(item.size)})` : ""}</option>`).join("");
      }
    }
    if (event.target.id === "custom-target") schedulePlan(app);
  });
  screen.addEventListener("change", async (event) => {
    if (app.screen !== "source") return;
    const action = event.target.dataset.action;
    if (action === "target-language") {
      const target = event.target.value;
      app.settings.target_language = target;
      app.render();
      app.settingsChanged?.({immediate: true});
      document.getElementById(target ? "dub-into" : "custom-target")?.focus();
    }
    if (event.target.id === "custom-target" && (isSame(app) || app.boot.target_languages.includes(event.target.value))) {
      app.render();
    }
    if (action === "upload") upload(app, event.target.files[0]);
    if (event.target.matches("[data-source-subtitles-file]")) {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file || !app.source?.path) return;
      toast(`Importing ${file.name}…`);
      try {
        const form = new FormData();
        form.append("file", file, file.name);
        form.append("source", app.source.path);
        form.append("mode", "new_session");
        form.append("target_language", app.settings.target_language || "English");
        form.append("source_language", app.settings.source_language || "Auto-detect");
        form.append("separate", String(Boolean(app.settings.separate)));
        form.append("separator_model", app.settings.separator_model || "");
        const data = await api.post("lines/import", form);
        app.setSession(data.session);
        toast(data.status || `Imported ${file.name}.`);
        app.go("review");
      } catch (error) {
        toast(error.message, {error: true});
      }
    }
    if (action === "media") {
      const path = event.target.value;
      if (!path) return;
      try {
        selectSource(app, (await api.get("source", {path})).source);
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    }
  });
  screen.addEventListener("dragover", (event) => {
    const drop = event.target.closest("[data-drop]");
    if (!drop) return;
    event.preventDefault();
    drop.classList.add("dragging");
  });
  screen.addEventListener("dragleave", (event) => {
    const drop = event.target.closest("[data-drop]");
    if (drop && !drop.contains(event.relatedTarget)) drop.classList.remove("dragging");
  });
  screen.addEventListener("drop", (event) => {
    if (app.screen !== "source" || !event.target.closest("[data-drop]")) return;
    event.preventDefault();
    event.target.closest("[data-drop]").classList.remove("dragging");
    upload(app, event.dataTransfer.files[0]);
  });
}

export const sourceNote = (text) => rich(text);
