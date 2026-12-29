// Step 5, Result: the latest dub's player with its lines, downloads, subtitles export, word timing and share.
// The player is the same one the share page plays; the page draws its own controls over it.

import {api} from "./api.js";
import {copyText, esc, icon, plural, size, toast} from "./ui.js";

let mounted = {key: null, node: null};
let bindPlayers = null;
const playerRequests = new WeakMap();
let liveGainState = {node: null, ctx: null, voiceGain: null, musicGain: null};

function ensureGainNodes(root) {
  if (!root) return null;
  const voiceEl = root.querySelector("[data-voice]");
  const musicEl = root.querySelector("[data-music]");
  if (!voiceEl) return null;
  if (liveGainState.node === root && liveGainState.ctx) return liveGainState;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  try {
    const ctx = liveGainState.ctx || new AudioCtx();
    let voiceGain = null;
    let musicGain = null;
    if (!voiceEl.__h3GainNode) {
      const src = ctx.createMediaElementSource(voiceEl);
      voiceGain = ctx.createGain();
      src.connect(voiceGain).connect(ctx.destination);
      voiceEl.__h3GainNode = voiceGain;
    } else {
      voiceGain = voiceEl.__h3GainNode;
    }
    if (musicEl) {
      if (!musicEl.__h3GainNode) {
        const mSrc = ctx.createMediaElementSource(musicEl);
        musicGain = ctx.createGain();
        mSrc.connect(musicGain).connect(ctx.destination);
        musicEl.__h3GainNode = musicGain;
      } else {
        musicGain = musicEl.__h3GainNode;
      }
    }
    liveGainState = {node: root, ctx, voiceGain, musicGain};
    return liveGainState;
  } catch (_) {
    return null;
  }
}

function applyLiveMixPreview(app) {
  const root = playerRoot();
  const result = app.session?.result;
  if (!root || !result?.can_remix_mix) return;
  const baseSp = Math.max(1, Number(result.speech_volume ?? 100));
  const baseBg = Math.max(1, Number(result.background_volume ?? 100));
  const curSp = Number(app.liveMixSpeech ?? result.speech_volume ?? 100);
  const curBg = Number(app.liveMixBg ?? result.background_volume ?? 100);
  const ratioSp = curSp / baseSp;
  const ratioBg = curBg / baseBg;
  if (Math.abs(ratioSp - 1) < 0.01 && Math.abs(ratioBg - 1) < 0.01 && liveGainState.node !== root) return;
  const state = ensureGainNodes(root);
  if (state) {
    if (state.ctx.state === "suspended") state.ctx.resume().catch(() => {});
    if (state.voiceGain) state.voiceGain.gain.value = Math.max(0, Math.min(3, ratioSp));
    if (state.musicGain) state.musicGain.gain.value = Math.max(0, Math.min(3, ratioBg));
  } else {
    const voiceEl = root.querySelector("[data-voice]");
    const musicEl = root.querySelector("[data-music]");
    if (voiceEl) voiceEl.volume = Math.max(0, Math.min(1, ratioSp));
    if (musicEl) musicEl.volume = Math.max(0, Math.min(1, ratioBg));
  }
}

function activePlayerLineIndex(app) {
  const root = playerRoot();
  const result = app.session?.result;
  if (!root || !result) return null;
  const cues = [...root.querySelectorAll("[data-cues] li")];
  let cueIdx = cues.findIndex((li) => li.classList.contains("active"));
  if (cueIdx < 0) {
    const voice = root.querySelector("[data-voice]");
    const t = Number(voice?.currentTime || 0);
    if (t > 0) {
      cueIdx = cues.findIndex((li) => t >= Number(li.dataset.shownStart || li.dataset.start) && t <= Number(li.dataset.shownEnd || li.dataset.end) + 0.3);
    }
  }
  if (cueIdx < 0) return null;
  const mapped = Array.isArray(result.cue_lines) ? result.cue_lines[cueIdx] : cueIdx;
  const total = app.session?.board?.lines?.length || 0;
  return typeof mapped === "number" && mapped >= 0 && mapped < total ? mapped : null;
}

export function getActiveResultLineIndex(app) {
  return activePlayerLineIndex(app);
}
function chips(result) {
  const s = result.settings || {};
  const list = [
    s.timing, s.preset, s.voice_mode,
    s.word_timing ? "Word timing" : null,
    result.fill_empty_with_original ? "Original gaps kept" : null,
  ].filter(Boolean);
  return list.map((item) => `<span class="chip chip-quiet">${esc(item)}</span>`).join("");
}

function playerVideo(app) {
  const available = !!app.session?.result?.lip_sync?.output?.inline_url;
  return available && app.playerView?.video !== "original" ? "lipsync" : "original";
}

function standaloneLipSyncUrl(result) {
  return result.has_video_player ? null : result.lip_sync?.output?.inline_url;
}

function controls(app, result) {
  const same = app.session.same;
  const hasLipSync = !!result.lip_sync?.output;
  const view = {
    voice: "dub", music: "on", subtitles: "translation",
    ...(app.playerView || {}),
    video: playerVideo(app),
  };
  const button = (group, value, label) => `<button type="button" data-player-control="${group}" data-value="${value}"
    aria-pressed="${view[group] === value}">${label}</button>`;
  return `
    <div class="player-controls">
      ${hasLipSync ? `
        <div class="control"><span class="field-label">Video</span><div class="seg" role="group" aria-label="Video version">
          ${button("video", "original", "Original")}${button("video", "lipsync", "Lip sync")}</div></div>` : ""}
      <div class="control"><span class="field-label">Voice</span><div class="seg" role="group" aria-label="Voice">
        ${button("voice", "dub", same ? "Edited" : "Dub")}${button("voice", "original", "Original")}</div></div>
      <div class="control"><span class="field-label">Music</span>${result.separated
        ? `<div class="seg" role="group" aria-label="Background music">${button("music", "on", "On")}${button("music", "off", "Off")}</div>`
        : '<span class="muted small">Part of the mix (needs vocal separation)</span>'}</div>
      ${result.can_fill_gaps ? `
        <div class="control"><span class="field-label">Original gaps</span><div class="seg" role="group" aria-label="Fill empty gaps with original vocals">
          <button type="button" data-action="fill-gaps" data-value="off" data-busy="remix" aria-pressed="${!result.fill_empty_with_original}"
            title="Keep empty gaps between lines silent on the vocal track">Off</button>
          <button type="button" data-action="fill-gaps" data-value="on" data-busy="remix" aria-pressed="${!!result.fill_empty_with_original}"
            title="Fill empty gaps between lines with original vocals (laughs, sighs, reactions) on CPU">On</button>
        </div></div>` : ""}
      <div class="control"><span class="field-label">Subtitles</span><div class="seg" role="group" aria-label="Subtitles">
        ${button("subtitles", "translation", same ? "New text" : esc(app.session.target_language || "Translation"))}
        ${button("subtitles", "source", same ? "What was said" : esc(app.session.spoken || "Original"))}
        ${button("subtitles", "both", "Both")}${button("subtitles", "off", "Off")}</div></div>
      ${result.can_remix_mix ? `
        <span class="spacer"></span>
        <button type="button" class="btn btn-small ${app.resultMixOpen ? "ls-pill-active" : ""}" data-action="toggle-result-mix" aria-expanded="${!!app.resultMixOpen}">
          ${icon("sliders", 14)} Mix (${Math.round(app.liveMixSpeech ?? result.speech_volume ?? 100)}% / ${Math.round(app.liveMixBg ?? result.background_volume ?? 100)}%)
        </button>` : ""}
    </div>
    ${result.can_remix_mix && app.resultMixOpen ? liveMixBarHtml(app, result) : ""}
    ${quickFixDrawerHtml(app)}`;
}

function liveMixBarHtml(app, result) {
  const baseSp = Math.round(result.speech_volume ?? 100);
  const baseBg = Math.round(result.background_volume ?? 100);
  const sp = Math.round(app.liveMixSpeech ?? baseSp);
  const bg = Math.round(app.liveMixBg ?? baseBg);
  const dirty = sp !== baseSp || bg !== baseBg;
  return `
    <div class="result-mix-bar" data-result-mix-bar>
      <label class="result-fader">
        <span class="small"><strong>Voice</strong> <output class="mono" data-live-mix-out="speech">${sp}%</output></span>
        <input type="range" min="0" max="200" step="5" value="${sp}" data-live-mix="speech" aria-label="Live dub voice volume">
      </label>
      <label class="result-fader">
        <span class="small"><strong>Music &amp; FX</strong> <output class="mono" data-live-mix-out="bg">${bg}%</output></span>
        <input type="range" min="0" max="200" step="5" value="${bg}" data-live-mix="bg" aria-label="Live background music volume">
      </label>
      <div class="row align-center">
        <button type="button" class="btn btn-small" data-action="reset-live-mix" ${dirty ? "" : "disabled"}>Reset</button>
        <button type="button" class="btn btn-small btn-primary" data-action="apply-live-mix" data-busy="remix" ${dirty ? "" : "disabled"}
          title="Remix the MP4 and MP3 outputs on CPU in seconds without regenerating voices">Apply mix (CPU)</button>
      </div>
    </div>`;
}

function quickFixDrawerHtml(app) {
  const idx = app.resultEditLine;
  const lines = app.session?.board?.lines || [];
  if (typeof idx !== "number" || idx < 0 || idx >= lines.length) return "";
  const line = lines[idx];
  const same = Boolean(app.session?.same);
  return `
    <div class="result-quickfix" data-result-quickfix="${idx}">
      <div class="row row-wrap align-center">
        <strong>Quick fix · Line ${idx + 1}</strong>
        <span class="chip chip-quiet">${esc(line.label)} · ${esc(line.time)}</span>
        <span class="muted small ellipsis grow">${esc(line.source)}</span>
        <button type="button" class="btn btn-small" data-action="quickfix-to-review" data-line="${idx}">Open in Review lines →</button>
        <button type="button" class="btn btn-small" data-action="close-quickfix">Close</button>
      </div>
      <div class="row row-wrap align-end">
        <label class="field grow">
          <span class="small">${same ? "New text" : "Translation"}</span>
          <textarea rows="2" data-quickfix-translation>${esc(app.resultEditDraft ?? line.translation ?? "")}</textarea>
        </label>
        <div class="row row-wrap">
          <button type="button" class="btn btn-small" data-action="quickfix-save" data-line="${idx}">Save text</button>
          ${app.boot.gpu ? `<button type="button" class="btn btn-small btn-primary" data-action="quickfix-redub" data-line="${idx}" data-busy="dub"
            title="Save this line, voice only changed lines (reusing all other cached takes), and return right to this spot">Save &amp; patch dub</button>` : ""}
        </div>
      </div>
    </div>`;
}

function downloads(result) {
  const badge = {video: ["MP4", "badge-blue"], audio: ["MP3", "badge-green"], subtitles: ["SRT", "badge-grey"]};
  return `
    <section class="card card-pad" aria-labelledby="dl-h">
      <div class="row align-baseline"><h2 id="dl-h">Downloads</h2><span class="muted small">Also in Media</span></div>
      <div class="files">${result.files.map((file) => `
        <div class="file-row">
          <span class="file-badge ${badge[file.kind][1]}">${badge[file.kind][0]}</span>
          <span class="grow"><strong>${esc(file.label)}</strong><span class="muted small ellipsis">${esc(file.name)} · ${size(file.size)}</span></span>
          <a class="btn btn-icon" href="${esc(file.url)}" download aria-label="Download ${esc(file.label)}">${icon("download")}</a>
        </div>`).join("")}
        ${result.vocal_stem_url ? `
        <div class="file-row">
          <span class="file-badge badge-amber">WAV</span>
          <span class="grow"><strong>Dubbed vocal stem</strong><span class="muted small ellipsis">Isolated dialogue stem (PCM WAV) for Premiere / Resolve / Pro Tools</span></span>
          <a class="btn btn-icon" href="${esc(result.vocal_stem_url)}" download aria-label="Download Dubbed vocal stem WAV">${icon("download")}</a>
        </div>` : ""}
      </div>
    </section>`;
}

// Which subtitles the export burns in: chosen in its card, at first what the player shows.
function exportChoice(app) {
  const shown = app.playerView?.subtitles;
  return app.exportSubtitles || (shown && shown !== "off" ? shown : "translation");
}

function showExportChoice(app) {
  const choice = exportChoice(app);
  for (const button of document.querySelectorAll("[data-export-subtitles]")) {
    button.setAttribute("aria-pressed", String(button.dataset.exportSubtitles === choice));
  }
  mountDubSubtitleControls(app);
}

function getDubSubtitleOptions(app) {
  return window.H3RichSubtitles?.videoSubtitleOptions({
    bilingual_order: "translation_first",
    ...(app.subtitleOptions || {}),
  }) || {};
}

function mountDubSubtitleControls(app) {
  const host = document.getElementById("dub-rich-subtitle-controls");
  const UI = window.H3RichSubtitleUI;
  if (!host || !UI || !window.H3RichSubtitles) return;
  const root = playerRoot();
  const opts = getDubSubtitleOptions(app);
  const same = Boolean(app.session?.same);
  const choice = exportChoice(app);
  const node = UI.renderRichSubtitleControls({
    options: opts,
    speakerNames: root?.__h3SubtitleSpeakers?.() || [],
    avatarApiBase: "/avatar/api",
    compact: true,
    translation: {
      enabled: true,
      display: choice === "both" ? "bilingual" : choice === "source" ? "original" : "translated",
      showDisplayMode: false,
      showOrder: true,
      showSecondarySize: true,
      showSecondaryKaraoke: true,
      labels: {
        original: same ? "Original" : (app.session?.spoken || "Original"),
        translated: same ? "New text" : (app.session?.target_language || "Translation"),
      },
    },
    onChange: (next) => {
      app.subtitleOptions = next;
      playerRoot()?.__h3SetSubtitleOptions?.(next);
      mountDubSubtitleControls(app);
    },
  });
  const kit = window.H3SubtitleKit;
  const nodes = [node];
  if (kit?.renderRefinerPanel) {
    nodes.push(kit.renderRefinerPanel({
      hasTranslations: true,
      wordAligned: Boolean(app.session?.result?.settings?.word_timing),
      canRevert: Boolean(app.dubSubtitleCanRevert),
      busy: Boolean(app.dubSubtitleRefining),
      statusText: app.dubSubtitleRefineStatus || "",
      onRefine: async ({target, preset, instruction, allow_split}) => {
        app.dubSubtitleRefining = true;
        app.dubSubtitleRefineStatus = "Refining subtitles with LLM…";
        mountDubSubtitleControls(app);
        try {
          const res = await api.post("subtitles/refine", {
            session: app.session.id,
            target,
            preset,
            instruction,
            allow_split,
          });
          app.dubSubtitleCanRevert = Boolean(res?.can_revert);
          const rr = res?.refine_result || {};
          app.dubSubtitleRefineStatus = `Refined (${rr.changed_count ?? 0} changed).`;
          if (res?.session) {
            app.session = res.session;
            mounted.key = null;
          }
          toast("Subtitles refined.");
        } catch (err) {
          app.dubSubtitleRefineStatus = err?.message || "Refinement failed.";
        } finally {
          app.dubSubtitleRefining = false;
          mountDubSubtitleControls(app);
        }
      },
      onRevert: async () => {
        app.dubSubtitleRefining = true;
        mountDubSubtitleControls(app);
        try {
          const res = await api.post("subtitles/refine", {
            session: app.session.id,
            revert: true,
          });
          app.dubSubtitleCanRevert = false;
          app.dubSubtitleRefineStatus = "Reverted to pre-refinement subtitles.";
          if (res?.session) {
            app.session = res.session;
            mounted.key = null;
          }
          toast("Subtitles reverted.");
        } catch (err) {
          app.dubSubtitleRefineStatus = err?.message || "Revert failed.";
        } finally {
          app.dubSubtitleRefining = false;
          mountDubSubtitleControls(app);
        }
      },
    }));
  }
  host.replaceChildren(...nodes);
}

function exportCard(app, result) {
  const run = app.runs.export;
  const same = app.session.same;
  const file = run && !run.active && run.file && !run.error
    ? `<a class="btn btn-small" href="${api.url("run-file", {id: run.id})}">${icon("download", 14)} ${esc(run.file)}</a>` : "";
  const choice = exportChoice(app);
  const option = (value, label) => `<button type="button" data-export-subtitles="${value}"
    aria-pressed="${choice === value}">${label}</button>`;
  return `
    <section class="card card-pad stack-10" aria-labelledby="bi-h">
      <h2 id="bi-h">Video with subtitles</h2>
      <p class="muted small">Exports the selected picture with burned-in subtitles as a new MP4
        in Media; aligned words light up as they are spoken. Audio tracks are copied; voices are not generated again.
        The dub itself stays uncaptioned.</p>
      <div class="control"><span class="field-label">Burn in</span><div class="seg" role="group" aria-label="Subtitles to burn in">
        ${option("translation", same ? "New text" : esc(app.session.target_language || "Translation"))}
        ${option("source", same ? "What was said" : esc(app.session.spoken || "Original"))}
        ${option("both", "Both")}</div></div>
      <div id="dub-rich-subtitle-controls"></div>
      <div class="run-status" data-run="export" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
      <div class="row row-wrap">
        <button type="button" class="btn btn-small" data-action="export" data-busy="export" ${result.export ? "" : 'data-locked="true" disabled'}>Export video</button>
        <button type="button" class="btn btn-small" data-stop="export" data-action="interrupt" data-kind="export" disabled>Interrupt</button>
        ${file}
      </div>
      ${result.export ? "" : '<span class="muted small">Needs a video dub with subtitles.</span>'}
    </section>`;
}

function formatLsClock(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}

function lipSyncCard(app, result) {
  const ls = result.lip_sync;
  if (!ls) return "";
  const out = ls.output;
  const report = ls.report;
  const failed = Array.isArray(report?.failed_windows) ? report.failed_windows : [];
  const syncedCount = report ? ((report.rendered_windows || 0) + (report.cached_windows || 0)) : 0;
  const stats = out
    ? `<span class="chip">${report ? `${plural(failed.length ? syncedCount : report.total_windows, "window")} synced` : "Lip sync ready"}</span>`
      + (failed.length ? `<span class="chip chip-warn">${plural(failed.length, "window")} failed (kept original)</span>` : "")
    : '<span class="chip chip-quiet">Optional step</span>';
  const failedList = failed.length ? `
    <div class="alert alert-warn stack-6 small">
      <strong>Some windows failed and kept original frames:</strong>
      ${failed.map((f) => `<div><strong>Shot ${(Number(f.shot_index) || 0) + 1}</strong> (${formatLsClock(f.start)}–${formatLsClock(f.end)} · ${esc(f.speaker || "Speaker")}): ${esc(f.error || "Render failed")}</div>`).join("")}
    </div>` : "";
  return `
    <section class="card card-pad stack-10" aria-labelledby="ls-h">
      <div class="row align-center row-wrap"><h2 id="ls-h">Lip sync</h2>${stats}</div>
      <p class="muted small">${out
        ? (standaloneLipSyncUrl(result) ? "Play or download the assembled lip-sync video." : "Switch between Original and Lip sync video in the player above.")
        : "Auto-detect faces and speakers, confirm face alignment on the playing video with dubbed audio, then render lip sync."}</p>
      ${failedList}
      <div class="row row-wrap">
        ${ls.video ? `<button type="button" class="btn btn-small ${out ? "" : "btn-primary"}" data-action="to-lipsync">
          ${out ? "Open Lip Sync workspace →" : "Go to Lip Sync step →"}
        </button>` : ""}
        ${out ? `<a class="btn btn-small btn-primary" href="${esc(out.url)}" download>${icon("download", 14)} Download lip-sync MP4 (${size(out.size)})</a>` : ""}
      </div>
    </section>`;
}

function wordsCard(app, result) {
  const missing = result.cues - result.timed;
  return `
    <section class="card card-pad stack-10" aria-labelledby="wt-h">
      <h2 id="wt-h">Word timing</h2>
      ${result.word_timing ? `
        <div class="row align-baseline"><b class="big">${result.timed}</b><span class="muted small">of ${plural(result.cues, "line")} light word by word</span></div>
        <div class="word-bar" aria-hidden="true"><span style="width:${result.cues ? result.timed / result.cues * 100 : 0}%"></span></div>
        <p class="muted small">${missing ? `${plural(missing, "line")} ${missing === 1 ? "shows" : "show"} plain subtitles. ` : ""}Repair aligns the latest dub
          again without new voices: timed lines are reused, missing ones retried.</p>`
        : '<p class="muted small">This dub has plain subtitles. Generate or repair word alignment without voicing again.</p>'}
      ${(app.boot.gpu || app.boot.align) ? `
        <div class="run-status" data-run="words" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
        <div class="row"><button type="button" class="btn btn-small" data-action="align" data-busy="words">${result.word_timing ? "Repair word timing" : "Generate word timing"}</button>
          <button type="button" class="btn btn-small" data-stop="words" data-action="interrupt" data-kind="words" disabled>Interrupt</button></div>`
        : '<span class="small info-text">Word alignment runs in Studio.</span>'}
    </section>`;
}

function shareCard(app) {
  if (app.boot.gpu) {
    const needsSave = Boolean(app.needsSave?.());
    return `
      <section class="card card-pad stack-8"><h2>Share</h2>
        <p class="muted small">Share links are made and served by Workshop. ${needsSave ? "Save this project first, then open it in Workshop to create a view-only link." : "Open this project there to create a view-only link."}</p>
        ${needsSave ? '<div><button type="button" class="btn btn-small" data-action="save-project-inline">Save project</button></div>' : ""}
      </section>`;
  }
  const url = app.session.share;
  return `
    <section class="card card-pad stack-10" aria-labelledby="sh-h">
      <div class="row align-center"><h2 id="sh-h">Share</h2>${url ? '<span class="chip">Live</span>' : ""}</div>
      <p class="muted small">A view-only page with the player and synced subtitles, for any screen. Anyone with the link
        can watch it, without signing in.</p>
      ${url ? `
        <div class="row"><input class="mono grow" readonly value="${esc(url)}" aria-label="Share link">
          <button type="button" class="btn btn-small btn-primary" data-action="copy-share">Copy</button></div>
        <div class="row"><a class="btn btn-small" href="${esc(url)}" target="_blank" rel="noopener">Open page</a>
          <button type="button" class="btn btn-small danger" data-action="stop-share">Stop sharing</button></div>
        <span class="muted small">Follows this dub: a later word alignment shows up. Deleting the dub from Media ends the link.</span>`
        : '<button type="button" class="btn btn-small btn-primary" data-action="create-share">Create share link</button>'}
    </section>`;
}

export function renderResult(app) {
  const session = app.session;
  const result = session?.result;
  if (!result) {
    return `
      <div class="card card-pad empty-state">
        <h1>No dub yet</h1>
        <p class="muted">${app.boot.gpu ? "Choose voices and timing in Dub, then generate your first take."
          : "Generate the dub in Studio, then reload this project to watch it here."}</p>
        <button type="button" class="btn btn-primary" data-action="to-dub">Go to Dub</button>
      </div>`;
  }
  const title = `${session.source?.name?.replace(/\.[^.]+$/, "") || session.name || "Dub"} · ${result.label}`;
  return `
    <div class="stack-16 wider">
      <div class="result-head">
        <h1>${esc(title)}</h1>
        <span class="muted small">${esc(result.when)}</span>
        <div class="chips">${chips(result)}</div>
        <span class="spacer"></span>
        <button type="button" class="btn btn-small" data-action="to-dub">Change settings</button>
        <button type="button" class="btn btn-small" data-action="to-review">Edit lines</button>
      </div>
      ${result.failed.length ? `
        <div class="alert alert-fail row row-wrap align-center" role="alert">
          <span class="grow"><strong>Incomplete dub:</strong> ${result.failed.length === 1 ? "line" : "lines"}
            ${result.failed.join(", ")} failed and kept the original voice.</span>
          <button type="button" class="btn btn-small" data-action="jump-failed">Play line ${result.failed[0]}</button>
          ${app.boot.gpu ? '<button type="button" class="btn btn-small btn-primary" data-action="redub-failed" data-busy="dub">Retry failed &amp; re-dub</button>' : ""}
          <button type="button" class="btn btn-small btn-fail" data-action="retry-failed">Retry in Review lines</button>
        </div>` : ""}
      <section class="card result-player" aria-label="Player">
        ${standaloneLipSyncUrl(result) ? "" : controls(app, result)}
        <div class="run-status" data-run="remix" style="margin:8px 16px" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
        <div class="run-status" data-run="dub" style="margin:8px 16px" hidden><span class="spinner" aria-hidden="true"></span><span data-run-status role="status"></span></div>
        <div class="player-slot" id="player-slot"></div>
      </section>
      <div class="output-primary-grid">
        ${downloads(result)}${exportCard(app, result)}
      </div>
      <div class="output-secondary-grid">
        ${lipSyncCard(app, result)}${wordsCard(app, result)}${shareCard(app)}
      </div>
    </div>`;
}

function playerRoot() {
  return mounted.node?.querySelector(".h3-dub-player") || null;
}

function applyView(app) {
  const root = playerRoot();
  if (!root) return;
  const view = {
    voice: "dub", music: "on", subtitles: "translation",
    ...(app.playerView || {}),
    video: playerVideo(app),
  };
  const videoEl = root.querySelector("video");
  const lipUrl = app.session?.result?.lip_sync?.output?.inline_url;
  if (videoEl && lipUrl) {
    if (!videoEl.dataset.origSrc) videoEl.dataset.origSrc = videoEl.getAttribute("src") || videoEl.currentSrc || "";
    const targetSrc = view.video === "lipsync" ? lipUrl : videoEl.dataset.origSrc;
    if (targetSrc && videoEl.getAttribute("src") !== targetSrc) {
      const t = videoEl.currentTime;
      const wasPaused = videoEl.paused;
      videoEl.setAttribute("src", targetSrc);
      videoEl.load();
      videoEl.addEventListener("loadedmetadata", () => {
        videoEl.currentTime = t;
        if (!wasPaused) videoEl.play().catch(() => {});
      }, {once: true});
    }
  }
  const voices = root.querySelectorAll("[data-voice-choice]");
  const voice = voices[view.voice === "original" ? 1 : 0];
  if (voice && !voice.checked) {
    voice.checked = true;
    voice.dispatchEvent(new Event("change", {bubbles: true}));
  }
  const music = root.querySelector("[data-music-toggle]");
  if (music && music.checked !== (view.music === "on")) {
    music.checked = view.music === "on";
    music.dispatchEvent(new Event("change", {bubbles: true}));
  }
  const subtitles = root.querySelector("select[data-subtitles]");
  if (subtitles && subtitles.value !== view.subtitles) {
    subtitles.value = view.subtitles;
    subtitles.dispatchEvent(new Event("change", {bubbles: true}));
  }
  root.dataset.follow = app.follow ? "on" : "off";
}

function filterCues(app) {
  const root = playerRoot();
  if (!root) return;
  const query = (app.search || "").trim().toLowerCase();
  for (const cue of root.querySelectorAll("[data-cues] li")) {
    cue.hidden = !!query && !cue.textContent.toLowerCase().includes(query);
  }
}

export function pauseResultPlayer() {
  for (const media of mounted.node?.querySelectorAll("audio, video") || []) media.pause();
}

// The player keeps playing across redraws of the rest of the screen: its node moves into each new slot.
export async function afterResult(app) {
  const slot = document.getElementById("player-slot");
  const result = app.session?.result;
  if (!slot || !result) return;
  const standalone = standaloneLipSyncUrl(result);
  if (!standalone && result.html === null) {
    slot.textContent = "Loading player…";
    if (!playerRequests.has(result)) playerRequests.set(result, api.get("result-player", {session: app.session.id}));
    try {
      result.html = (await playerRequests.get(result)).html;
    } catch (error) {
      playerRequests.delete(result);
      if (slot.isConnected) slot.textContent = error.message;
      return;
    }
    if (!slot.isConnected) return;
  }
  const key = standalone
    ? `<video class="standalone-lip-sync" src="${esc(standalone)}" controls playsinline preload="metadata" aria-label="Lip-sync video"></video>`
    : result.html;
  if (mounted.key !== key) {
    if (!bindPlayers) bindPlayers = (await import("./player.js")).bindPlayers;
    if (!slot.isConnected) return;
    pauseResultPlayer();
    mounted.node?.__h3TeardownPlayers?.();
    const node = document.createElement("div");
    node.className = "player-host";
    node.innerHTML = key;
    const cues = node.querySelector("[data-cues]");
    if (cues) {
      const tools = document.createElement("div");
      tools.className = "cue-tools";
      tools.innerHTML = `
        <label class="search">${icon("search")}<input type="search" placeholder="Search lines" aria-label="Search lines"
          data-cue-search value="${esc(app.search || "")}"></label>
        <label class="check small"><input type="checkbox" data-cue-follow ${app.follow ? "checked" : ""}> Follow playback</label>`;
      cues.before(tools);
      const cueLines = Array.isArray(result.cue_lines) ? result.cue_lines : [];
      [...cues.querySelectorAll("li")].forEach((li, cueIdx) => {
        const lineIdx = typeof cueLines[cueIdx] === "number" ? cueLines[cueIdx] : cueIdx;
        const bar = document.createElement("span");
        bar.className = "cue-item-actions";
        bar.innerHTML = `
          <button type="button" class="cue-act-btn" data-action="cue-quickfix" data-line="${lineIdx}" title="Quick-edit Line ${lineIdx + 1} inline (or Shift+click to open in Review lines)">Edit #${lineIdx + 1}</button>
          ${app.boot?.gpu ? `<button type="button" class="cue-act-btn" data-action="cue-retake" data-line="${lineIdx}" data-busy="dub" title="Generate a fresh take for Line ${lineIdx + 1} and patch this dub">Re-take</button>` : ""}`;
        li.appendChild(bar);
      });
    }
    mounted = {key, node};
    slot.replaceChildren(node);
    bindPlayers(node);
  } else {
    slot.append(mounted.node);
    mounted.node.__h3SyncPlayers?.();
  }
  applyView(app);
  applyLiveMixPreview(app);
  playerRoot()?.__h3SetSubtitleOptions?.(getDubSubtitleOptions(app));
  mountDubSubtitleControls(app);
  filterCues(app);
  if (typeof app.resumeResultTime === "number" && app.resumeResultTime > 0) {
    const resumeAt = app.resumeResultTime;
    delete app.resumeResultTime;
    const voice = playerRoot()?.querySelector("[data-voice]");
    if (voice) {
      const doSeek = () => {
        try { voice.currentTime = Math.min(resumeAt, Math.max(0, (voice.duration || resumeAt) - 0.1)); } catch (_) { /* ignore */ }
      };
      if (voice.readyState >= 1) doSeek();
      else voice.addEventListener("loadedmetadata", doSeek, {once: true});
    }
  }
}

function jumpTo(lineNumber) {
  const root = playerRoot();
  const cue = root && [...root.querySelectorAll("[data-cues] li")][lineNumber - 1];
  if (cue) cue.click();
  if (root?.querySelector("[data-voice]")?.paused) root.querySelector("[data-play]")?.click();
}

export function bindResult(app) {
  const screen = document.getElementById("screen");
  screen.addEventListener("click", async (event) => {
    if (app.screen !== "result" || !app.session) return;
    const control = event.target.closest("[data-player-control]");
    if (control) {
      app.playerView = {...(app.playerView || {voice: "dub", music: "on", subtitles: "translation"}),
        [control.dataset.playerControl]: control.dataset.value};
      for (const button of document.querySelectorAll(`[data-player-control="${control.dataset.playerControl}"]`)) {
        button.setAttribute("aria-pressed", String(button === control));
      }
      applyView(app);
      showExportChoice(app);  // until one is picked there, the export follows the player
      return;
    }
    const burn = event.target.closest("[data-export-subtitles]");
    if (burn) {
      app.exportSubtitles = burn.dataset.exportSubtitles;
      showExportChoice(app);
      return;
    }
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const session = app.session;
    if (action === "to-dub") app.go("dub");
    else if (action === "to-lipsync") app.go("lipsync");
    else if (action === "to-review") {
      const activeIdx = activePlayerLineIndex(app);
      if (typeof activeIdx === "number") app.focus = activeIdx;
      await app.go("review");
      document.querySelector(".line-row.selected")?.scrollIntoView({block: "center"});
    } else if (action === "toggle-result-mix") {
      app.resultMixOpen = !app.resultMixOpen;
      app.render();
    } else if (action === "reset-live-mix") {
      delete app.liveMixSpeech;
      delete app.liveMixBg;
      applyLiveMixPreview(app);
      app.render();
    } else if (action === "apply-live-mix") {
      const sp = Math.round(app.liveMixSpeech ?? session.result?.speech_volume ?? 100);
      const bg = Math.round(app.liveMixBg ?? session.result?.background_volume ?? 100);
      app.settings.speech_volume = sp;
      app.settings.background_volume = bg;
      app.settingsChanged?.({immediate: true});
      const voiceEl = playerRoot()?.querySelector("[data-voice]");
      if (voiceEl) app.resumeResultTime = Number(voiceEl.currentTime || 0);
      delete app.liveMixSpeech;
      delete app.liveMixBg;
      app.startRun("remix-mix", {session: session.id, speech_volume: sp, background_volume: bg});
    } else if (action === "cue-quickfix") {
      event.stopPropagation();
      const idx = Number(target.dataset.line);
      if (event.shiftKey) {
        app.focus = idx;
        await app.go("review");
        document.querySelector(".line-row.selected")?.scrollIntoView({block: "center"});
        return;
      }
      app.resultEditLine = idx;
      app.resultEditDraft = session.board?.lines?.[idx]?.translation ?? "";
      app.render();
      document.querySelector("[data-quickfix-translation]")?.focus();
    } else if (action === "close-quickfix") {
      app.resultEditLine = null;
      app.resultEditDraft = null;
      app.render();
    } else if (action === "quickfix-to-review") {
      app.focus = Number(target.dataset.line);
      app.resultEditLine = null;
      await app.go("review");
      document.querySelector(".line-row.selected")?.scrollIntoView({block: "center"});
    } else if (action === "quickfix-save" || action === "quickfix-redub") {
      const idx = Number(target.dataset.line);
      const line = session.board?.lines?.[idx];
      if (!line) return;
      const newText = document.querySelector("[data-quickfix-translation]")?.value ?? app.resultEditDraft ?? line.translation;
      try {
        const key = {index: idx, start: line.s, speaker: line.speakerId, source: line.source};
        const data = await api.patch("line", {
          session: session.id,
          key,
          start: line.s,
          end: line.e,
          speaker: line.speakerId,
          original: line.source,
          translation: newText,
          dub: true,
          lite: true,
        });
        app.applyEditResponse(data, {focus: idx, prevLine: line});
        app.resultEditLine = null;
        app.resultEditDraft = null;
        if (action === "quickfix-redub" && app.boot.gpu) {
          const voiceEl = playerRoot()?.querySelector("[data-voice]");
          app.resumeResultTime = Number(voiceEl?.currentTime || line.s || 0);
          const s = app.settings;
          app.startRun("dub", {
            session: session.id,
            voice_mode: s.voice_mode,
            preset: s.preset,
            timing: s.timing,
            max_speed: s.max_speed,
            parallel: s.parallel,
            speech_takes: Number(s.speech_takes || 1),
            speech_volume: s.speech_volume,
            background_volume: s.background_volume,
            keep_original: s.keep_original,
            regenerate: String((data.focus ?? idx) + 1),
            word_timing: s.word_timing,
            tts_engine: s.tts_engine || app.boot.default_tts_engine || "drama3",
            fallback_failed_takes: !!s.fallback_failed_takes,
            fill_empty_with_original: Boolean(session.result?.fill_empty_with_original ?? s.fill_empty_with_original),
            denoise_references: !!s.denoise_references,
          });
        } else {
          toast(`Saved Line ${idx + 1}. Generate dub when ready to re-voice.`);
          app.render();
        }
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "cue-retake") {
      event.stopPropagation();
      const idx = Number(target.dataset.line);
      const line = session.board?.lines?.[idx];
      const voiceEl = playerRoot()?.querySelector("[data-voice]");
      app.resumeResultTime = Number(line?.s ?? voiceEl?.currentTime ?? 0);
      const s = app.settings;
      app.startRun("dub", {
        session: session.id,
        voice_mode: s.voice_mode,
        preset: s.preset,
        timing: s.timing,
        max_speed: s.max_speed,
        parallel: s.parallel,
        speech_takes: Number(s.speech_takes || 1),
        speech_volume: s.speech_volume,
        background_volume: s.background_volume,
        keep_original: s.keep_original,
        regenerate: String(idx + 1),
        word_timing: s.word_timing,
        tts_engine: s.tts_engine || app.boot.default_tts_engine || "drama3",
        fallback_failed_takes: !!s.fallback_failed_takes,
        fill_empty_with_original: Boolean(session.result?.fill_empty_with_original ?? s.fill_empty_with_original),
        denoise_references: !!s.denoise_references,
      });
    } else if (action === "save-project-inline") app.promptSaveProject?.();
    else if (action === "redub-failed") {
      const s = app.settings;
      const failedNums = (session.result?.failed || []).join(", ");
      app.startRun("dub", {
        session: session.id, voice_mode: s.voice_mode, preset: s.preset, timing: s.timing,
        max_speed: s.max_speed, parallel: s.parallel, speech_takes: Number(s.speech_takes || 1), speech_volume: s.speech_volume,
        background_volume: s.background_volume, keep_original: s.keep_original,
        regenerate: failedNums, word_timing: s.word_timing, tts_engine: s.tts_engine || app.boot.default_tts_engine || "drama3",
        fallback_failed_takes: true,
        fill_empty_with_original: !!s.fill_empty_with_original,
        denoise_references: !!s.denoise_references,
      });
    } else if (action === "retry-failed") {
      app.filter = "failed";
      app.focus = Math.max(0, (session.result.failed[0] || 1) - 1);
      app.go("review");
    } else if (action === "jump-failed") jumpTo(session.result.failed[0]);
    else if (action === "export") app.startRun("export", {
      session: session.id,
      subtitles: exportChoice(app),
      picture: playerVideo(app),
      subtitle_options: getDubSubtitleOptions(app),
    });
    else if (action === "align") app.startRun("align", {session: session.id});
    else if (action === "fill-gaps") {
      const enabled = target.dataset.value === "on";
      if (Boolean(session.result?.fill_empty_with_original) === enabled) return;
      app.startRun("remix-gaps", {session: session.id, fill_empty_with_original: enabled});
    }
    else if (action === "interrupt") {
      try {
        toast((await api.post("interrupt", {kind: target.dataset.kind, session: session.id})).message);
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "create-share") {
      try {
        app.setSession((await api.post("share", {session: session.id})).session);
        toast("Link ready. It lasts until you stop sharing or delete this dub.");
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "stop-share") {
      try {
        app.setSession((await api.del("share", {session: session.id})).session);
        toast("Sharing stopped; the link no longer works.");
        app.render();
      } catch (error) {
        toast(error.message, {error: true});
      }
    } else if (action === "copy-share") {
      toast(await copyText(session.share) ? "Link copied." : "Copy failed.");
    }
  });
  screen.addEventListener("input", (event) => {
    if (app.screen !== "result") return;
    if (event.target.matches("[data-cue-search]")) {
      app.search = event.target.value;
      filterCues(app);
      return;
    }
    if (event.target.matches("[data-quickfix-translation]")) {
      app.resultEditDraft = event.target.value;
      return;
    }
    if (event.target.matches("[data-live-mix]")) {
      const kind = event.target.dataset.liveMix;
      const val = Number(event.target.value);
      if (kind === "speech") app.liveMixSpeech = val;
      else if (kind === "bg") app.liveMixBg = val;
      const out = screen.querySelector(`[data-live-mix-out="${kind}"]`);
      if (out) out.textContent = `${Math.round(val)}%`;
      const baseSp = Math.round(app.session?.result?.speech_volume ?? 100);
      const baseBg = Math.round(app.session?.result?.background_volume ?? 100);
      const curSp = Math.round(app.liveMixSpeech ?? baseSp);
      const curBg = Math.round(app.liveMixBg ?? baseBg);
      const dirty = curSp !== baseSp || curBg !== baseBg;
      const resetBtn = screen.querySelector('[data-action="reset-live-mix"]');
      const applyBtn = screen.querySelector('[data-action="apply-live-mix"]');
      if (resetBtn) resetBtn.disabled = !dirty;
      if (applyBtn && !app.runs?.remix?.active) applyBtn.disabled = !dirty;
      const mixBtn = screen.querySelector('[data-action="toggle-result-mix"]');
      if (mixBtn) mixBtn.innerHTML = `${icon("sliders", 14)} Mix (${curSp}% / ${curBg}%)`;
      applyLiveMixPreview(app);
    }
  });
  screen.addEventListener("keydown", (event) => {
    if (app.screen !== "result" || !app.session?.result) return;
    if (event.target.matches("input, textarea, select") || event.ctrlKey || event.metaKey || event.altKey) return;
    const root = playerRoot();
    const voice = root?.querySelector("[data-voice]");
    const playBtn = root?.querySelector("[data-play]");
    if (!voice || !playBtn) return;
    const key = event.key.toLowerCase();
    if ((event.key === " " || key === "k") && !event.target.matches("button, a, summary")) {
      event.preventDefault();
      playBtn.click();
    } else if (key === "j" || event.key === "ArrowLeft") {
      if (event.target.matches("input[type='range']")) return;
      event.preventDefault();
      const step = event.shiftKey ? 10 : 3;
      voice.currentTime = Math.max(0, (voice.currentTime || 0) - step);
    } else if (key === "l" || event.key === "ArrowRight") {
      if (event.target.matches("input[type='range']")) return;
      event.preventDefault();
      const step = event.shiftKey ? 10 : 3;
      const maxDur = Number.isFinite(voice.duration) ? voice.duration : Infinity;
      voice.currentTime = Math.min(maxDur, (voice.currentTime || 0) + step);
    } else if (key === "e") {
      const idx = activePlayerLineIndex(app);
      if (typeof idx === "number") {
        event.preventDefault();
        app.resultEditLine = idx;
        app.resultEditDraft = app.session.board?.lines?.[idx]?.translation ?? "";
        app.render();
        document.querySelector("[data-quickfix-translation]")?.focus();
      }
    }
  });
  screen.addEventListener("change", (event) => {
    if (app.screen !== "result") return;
    if (event.target.matches("[data-cue-follow]")) {
      app.follow = event.target.checked;
      applyView(app);
    }
  });
}
