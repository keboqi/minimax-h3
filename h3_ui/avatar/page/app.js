import { initVirtualHostsManager } from "./virtual_hosts.js";

(() => {
  const {$, h, createToast, createClient, activeLlmBanner, watchGlobalLlm} = globalThis.H3PageCommon;
  const API = "/avatar/api";
  const params = new URLSearchParams(window.location.search);
  const initialTab = params.get("tab") || (params.get("project") ? "video" : "virtual_hosts");
  const {request, post} = createClient(API);
  const {toast, guard: safely} = createToast();

  const DEFAULT_SECTIONS = [
    "Multimodal Input Description",
    "Visual Style",
    "Static Description",
    "Retention Analysis",
    "Shot Overview",
    "Dynamic Description",
    "Frame Overlays",
  ];

  const state = {
    boot: null,
    project: null,
    projects: [],
    run: null,
    pendingRefEvent: null,
    focusedSegment: 0,
    stageView: "auto",
    promptView: "structured",
    showAllBeats: false,
    engineDrawerOpen: false,
    cacheStats: {files: 0, mb: 0},
    pollTimer: null,
    pulseTimer: null,
    virtualHostsMode: initialTab === "virtual_hosts",
  };

  const fileUrl = (path) => {
    const ver = state.project?.file_versions?.[path] || "";
    const qs = `path=${encodeURIComponent(path)}${ver ? `&v=${encodeURIComponent(ver)}` : ""}`;
    return `${API}/file?${qs}`;
  };
  const gpu = () => state.boot?.gpu !== false;
  const vhManager = initVirtualHostsManager({
    apiBase: API, toast, isGpu: gpu,
    createOnOpen: state.virtualHostsMode && params.get("create") === "1",
    createParams: state.virtualHostsMode ? params : null,
  });
  const running = () => Boolean(state.run?.active);
  const sectionNames = () => (state.boot?.sections?.length ? state.boot.sections : DEFAULT_SECTIONS);
  const currentEngine = () => (state.project?.engine === "sensenova_realita" ? "sensenova_realita" : "vidu_s3");
  const isRealita = () => currentEngine() === "sensenova_realita";
  const currentRealitaMode = () => $("realita-mode")?.value || state.project?.realita_mode || state.boot?.realita?.default_mode || "refa2v";
  const currentRealitaResolution = () => $("realita-resolution")?.value || state.project?.realita_resolution || state.boot?.realita?.default_resolution || "544";

  const applyEngineUi = () => {
    const vhMode = Boolean(state.virtualHostsMode);
    const realita = isRealita();
    const rmode = currentRealitaMode();
    for (const btn of document.querySelectorAll("#engine-seg [data-engine]")) {
      const target = vhMode ? "virtual_hosts" : currentEngine();
      btn.setAttribute("aria-pressed", String(btn.dataset.engine === target));
    }
    for (const el of document.querySelectorAll("[data-video-mode]")) {
      el.hidden = vhMode;
    }
    for (const el of document.querySelectorAll("[data-vh-mode]")) {
      el.hidden = !vhMode;
    }
    if (vhMode) {
      if ($("engine-drawer")) $("engine-drawer").hidden = true;
      if ($("brand-badge")) $("brand-badge").textContent = "VH";
      if ($("attribution-badge")) $("attribution-badge").textContent = "2D Puppet Rig · 30 Hz Lip-Sync";
      if ($("brand-subtitle")) {
        $("brand-subtitle").textContent = "Shared .bcpuppet virtual hosts for Podcast Studio, Dubbing & cross-server Workshop sync";
      }
      vhManager.show().catch((err) => toast(err?.message || "Could not load Virtual Hosts.", true));
      return;
    }
    vhManager.hide();
    for (const el of document.querySelectorAll("[data-engine-only]")) {
      const only = el.dataset.engineOnly;
      if (el.id === "clear-cache") continue;
      el.hidden = only !== currentEngine();
    }
    if ($("clear-cache")) {
      $("clear-cache").hidden = realita || Number(state.cacheStats?.files || 0) <= 0;
    }
    if ($("brand-badge")) $("brand-badge").textContent = realita ? "H3" : "S3";
    if ($("attribution-badge")) {
      $("attribution-badge").textContent = realita
        ? (state.boot?.realita?.attribution || "Powered by SenseNova-Realita V1.0 · MiniMax-H3")
        : (state.boot?.attribution || "Powered by Vidu S3");
    }
    if ($("brand-subtitle")) {
      $("brand-subtitle").textContent = realita
        ? "Block-causal MiniMax-H3 streaming · 17-frame chunks · RefA2V / RefA2VA / Ref2VA"
        : "Audio-driven acting & lip-sync · Zero motion reset on KV resume";
    }
    if ($("license-note")) {
      $("license-note").textContent = realita
        ? (state.boot?.realita?.license || "")
        : (state.boot?.license || "");
    }
    if ($("timeline-subtitle")) {
      $("timeline-subtitle").textContent = realita
        ? "Audio input & chunk-aligned motion prompts (switches every 17 frames at 24 fps)."
        : "Driving audio, proportional acting beats (3–5 s), KV checkpoints, and <Image1>–<Image3> swaps on one shared ruler.";
    }
    if ($("audio-track-label")) {
      $("audio-track-label").textContent = !realita
        ? "Track 1 · Driving Audio & Lip-Sync"
        : rmode === "refa2va"
          ? "Track 1 · Reference Voice Clip (RefA2VA)"
          : rmode === "ref2va"
            ? "Track 1 · Audio (Optional · Ref2VA generates speech from text)"
            : "Track 1 · Driving Audio & Lip-Sync (RefA2V)";
    }
    if ($("isolate-vocals-wrap")) {
      $("isolate-vocals-wrap").hidden = realita && rmode !== "refa2v";
    }
    if ($("brief-label")) {
      $("brief-label").textContent = realita
        ? "Global prompt (character, scene, and voice description for <Picture 1>)"
        : "Direction brief (seeds AI 7-section timeline writer)";
    }
    if ($("prompt-view-seg")) $("prompt-view-seg").hidden = realita;
    if ($("readiness-gpu-hint")) {
      $("readiness-gpu-hint").textContent = realita
        ? "ComfyUI MiniMax-H3 Streaming · 4 steps/chunk"
        : "Single-GPU staged VRAM release";
    }
  };


  const countSections = (text) => {
    const sections = sectionNames();
    return sections.filter((name) => {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return new RegExp(`^[ \\t]*(?:#+[ \\t]*)?${escaped}[ \\t]*:?`, "im").test(text || "");
    }).length;
  };

  const parseSections = (text) => {
    const names = sectionNames();
    const result = Object.fromEntries(names.map((n) => [n, ""]));
    const raw = String(text || "");
    if (!raw.trim()) return result;
    const escaped = names.map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
    const headerRe = new RegExp(`^[ \\t]*(?:#+[ \\t]*)?(${escaped})[ \\t]*:?[ \\t]*(.*)$`, "gim");
    const matches = [];
    let m;
    while ((m = headerRe.exec(raw)) !== null) {
      const canonical = names.find((n) => n.toLowerCase() === m[1].toLowerCase()) || m[1];
      matches.push({name: canonical, inline: (m[2] || "").trim(), start: m.index, end: headerRe.lastIndex});
    }
    if (!matches.length) {
      result["Dynamic Description"] = raw.trim();
      return result;
    }
    for (let i = 0; i < matches.length; i++) {
      const cur = matches[i];
      const nextStart = i + 1 < matches.length ? matches[i + 1].start : raw.length;
      const body = raw.slice(cur.end, nextStart).trim();
      result[cur.name] = [cur.inline, body].filter(Boolean).join("\n").trim();
    }
    return result;
  };

  const serializeSections = (map) => {
    const names = sectionNames();
    const parts = [];
    for (const name of names) {
      const val = String(map[name] || "").trim();
      if (val) parts.push(`# ${name}\n${val}`);
    }
    return parts.join("\n\n");
  };

  const validateBeatPrompt = (prompt, duration, activeRefCount) => {
    const text = String(prompt || "");
    if (!text.trim()) return {ok: false, label: "Empty prompt"};
    const tags = [...text.matchAll(/<Image(\d+)>/gi)].map((m) => Number(m[1]));
    const badTags = [...new Set(tags.filter((n) => n < 1 || n > activeRefCount))].sort((a, b) => a - b);
    if (badTags.length) {
      return {
        ok: false,
        label: `Invalid ${badTags.map((n) => `<Image${n}>`).join(", ")} (${activeRefCount} active)`,
      };
    }
    const localTime = text.match(/At\s+0(?:\.0)?\s*[-–]\s*(\d+(?:\.\d+)?)\s*seconds?\b/i);
    if (!localTime) {
      return {ok: false, label: `Add "At 0.0-${Number(duration || 4).toFixed(1)} seconds,"`};
    }
    const stated = Number(localTime[1]);
    if (Math.abs(stated - Number(duration || 4)) > 0.6) {
      return {ok: false, label: `Clock 0.0-${stated.toFixed(1)}s ≠ ${Number(duration).toFixed(1)}s`};
    }
    return {
      ok: true,
      label: activeRefCount ? `${activeRefCount} ref tag${activeRefCount === 1 ? "" : "s"} · clock valid` : "Portrait-only · clock valid",
    };
  };

  const renderProjectSelect = () => {
    const sel = $("project-select");
    sel.replaceChildren(...state.projects.map((p) =>
      h("option", {value: p.id}, `${p.name} (${Number(p.duration || 0).toFixed(1)}s${p.take_count ? ` · ${p.take_count} take` : ""})`)));
    if (state.project) sel.value = state.project.id;
  };

  const activeRefsAt = (timeSeconds) => {
    const events = [...(state.project?.reference_timeline || [])].sort((a, b) => Number(a.start || 0) - Number(b.start || 0));
    let active = [];
    for (const ev of events) {
      if (Number(ev.start || 0) <= timeSeconds + 1e-6) active = ev.images || [];
      else break;
    }
    return active;
  };

  const renderHandoffPill = () => {
    const pill = $("handoff-pill");
    const proj = state.project;
    if (!pill || !proj) return;
    const labels = [];
    if (proj.return_storyboard?.storyboard_id) labels.push("Storyboard Scene Linked");
    else if (proj.source_label) labels.push(proj.source_label);
    if (proj.isolate_vocals) labels.push("Vocals Isolated");
    if (labels.length) {
      pill.hidden = false;
      pill.textContent = labels.join(" · ");
    } else {
      pill.hidden = true;
    }
  };

  const renderEngineSummaryAndPipeline = () => {
    const dur = Math.max(1, Number($("duration")?.value) || Number(state.project?.duration) || 10);
    const isCpu = !gpu();
    const strip = $("avatar-pipeline-strip");

    if (isRealita()) {
      const rmode = currentRealitaMode();
      const rres = currentRealitaResolution();
      const modeTag = rmode === "refa2va" ? "RefA2VA" : rmode === "ref2va" ? "Ref2VA" : "RefA2V";
      if ($("engine-summary-text")) {
        $("engine-summary-text").textContent = `Realita INT8 · ${modeTag} · ${rres}p · ${dur.toFixed(1)}s`;
      }
      if (!strip) return;
      const stages = [
        {
          step: "Stage 1",
          title: "Qwen3-VL 32B",
          meta: isCpu ? "CPU Prep (Deferred)" : "Stock MiniMax-H3 Text Encoder",
          cls: isCpu ? "skipped" : "active",
        },
        {
          step: "Stage 2",
          title: "H3 Video & Audio VAE",
          meta: isCpu ? "CPU Prep (Deferred)" : (rmode === "refa2v" ? "Portrait + Driving Audio Hold" : rmode === "refa2va" ? "Portrait + Reference Voice" : "Portrait Reference (Text-to-AV)"),
          cls: isCpu ? "skipped" : "active",
        },
        {
          step: "Stage 3",
          title: "Realita V1.0 INT8",
          meta: isCpu ? "Renders in Studio GPU" : "4 steps / 17f chunk · INT8 KV Cache",
          cls: isCpu ? "skipped" : "active",
        },
        {
          step: "Stage 4",
          title: "VAE Decode + 24fps MP4",
          meta: isCpu ? "Renders in Studio GPU" : (rmode === "refa2v" ? "Video Decode + Clean Audio Mux" : "Video + Audio VAE Decode"),
          cls: isCpu ? "skipped" : "active",
        },
      ];
      strip.replaceChildren(...stages.map((st) => h("div", {className: `pipe-stage ${st.cls}`},
        h("div", {className: "pipe-stage-head mono"},
          h("span", {}, st.step),
          h("span", {}, st.cls === "skipped" ? "DEFERRED" : "STREAMING")),
        h("strong", {}, st.title),
        h("span", {className: "muted"}, st.meta))));
      return;
    }

    const v = $("variant")?.value || "mini";
    const res = $("resolution")?.value || "512";
    const isDraft = Boolean($("draft-mode")?.checked);
    const isKv = Boolean($("save-checkpoints")?.checked);
    const item = (state.boot?.variants || []).find((x) => x.id === v);
    const backend = item?.gemm_backend ? item.gemm_backend.toUpperCase() : (v === "pro" ? "W4A8" : "INT8");
    const resShort = res === "384" ? "384→768" : res === "512" ? "512→1080p" : res === "768" ? "768→1536" : res;
    if ($("engine-summary-text")) {
      $("engine-summary-text").textContent = `${v === "pro" ? "Pro" : "Mini"} ${backend} · ${resShort} · ${dur.toFixed(1)}s${isDraft ? " · Draft 1×" : " · 2× HD"}${isKv ? " · KV" : ""}`;
    }

    if (!strip) return;
    const bbGb = item?.approx_backbone_gb ?? (v === "pro" ? 82.8 : 24.5);
    const rfGb = item?.approx_refiner_gb ?? 15.6;
    const stages = [
      {
        step: "Stage 1",
        title: "T5Gemma-9B",
        meta: isCpu ? "CPU Prep (Deferred)" : "18.0 GB → release VRAM",
        cls: isCpu ? "skipped" : "active",
      },
      {
        step: "Stage 2",
        title: "Wan2.2 VAE + Audio",
        meta: isCpu ? "CPU Prep (Deferred)" : "2.3 GB · Wav2Vec2 + AudioVAE",
        cls: isCpu ? "skipped" : "active",
      },
      {
        step: "Stage 3",
        title: `Backbone (${v === "pro" ? "Pro MoE" : "Mini"})`,
        meta: isCpu ? "Renders in Studio GPU" : `${Number(bbGb).toFixed(1)} GB (${backend})${isKv ? " · saves KV" : ""}`,
        cls: isCpu ? "skipped" : "active",
      },
      {
        step: "Stage 4",
        title: isDraft ? "LightVAE 1× + Cache" : "Refiner 2× HD + Mux",
        meta: isCpu ? "Renders in Studio GPU" : (isDraft ? "Skips 2× Refiner · writes .pt" : `${Number(rfGb).toFixed(1)} GB · auto-clears cache`),
        cls: isCpu ? "skipped" : (isDraft ? "draft" : "active"),
      },
    ];
    strip.replaceChildren(...stages.map((st) => h("div", {className: `pipe-stage ${st.cls}`},
      h("div", {className: "pipe-stage-head mono"},
        h("span", {}, st.step),
        h("span", {}, st.cls === "draft" ? "1× DRAFT" : st.cls === "skipped" ? "DEFERRED" : "ACTIVE")),
      h("strong", {}, st.title),
      h("span", {className: "muted"}, st.meta))));
  };

  const setStageView = (view) => {
    state.stageView = view;
    const stage = $("cinema-stage");
    if (stage) stage.dataset.view = view;
    for (const btn of document.querySelectorAll("#stage-tabs [data-stage-tab]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.stageTab === view));
    }
  };

  const setPromptView = (view) => {
    state.promptView = view;
    for (const btn of document.querySelectorAll("#prompt-view-seg [data-prompt-view]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.promptView === view));
    }
    renderPromptTimeline();
  };

  const renderReadinessRail = () => {
    const proj = state.project;
    if (!proj) return;
    const realita = isRealita();
    const rmode = currentRealitaMode();
    const hasPortrait = Boolean(proj.portrait);
    const hasAudio = Boolean(proj.audio);
    const audioReady = realita && rmode === "ref2va" ? true : hasAudio;
    const segs = proj.prompt_timeline || [];
    const filledSegs = segs.filter((s) => (s.prompt || "").trim().length > 0).length;
    const hasBrief = Boolean((($("direction-brief")?.value ?? proj.direction_brief) || "").trim());
    const hasPrompts = realita ? (hasBrief || filledSegs > 0) : (segs.length > 0 && filledSegs === segs.length);
    const audioLabel = realita && rmode === "ref2va"
      ? "Text-to-Speech (No audio needed)"
      : hasAudio
        ? `${realita && rmode === "refa2va" ? "Ref Voice" : "Audio"} · ${Number(proj.audio_duration || proj.duration || 0).toFixed(1)}s`
        : (realita && rmode === "refa2va" ? "Add Reference Voice" : "Add Driving Audio");
    const beatLabel = realita
      ? `${filledSegs}/${segs.length} Motion Beat${segs.length === 1 ? "" : "s"}`
      : `${segs.length} Beat${segs.length === 1 ? "" : "s"} · ${(proj.reference_timeline || []).length} Ref Swap${(proj.reference_timeline || []).length === 1 ? "" : "s"}`;
    const steps = [
      {num: "1", label: hasPortrait ? "Portrait Ready" : "Add Portrait", done: hasPortrait, onClick: () => { setStageView("portrait"); $("card-portrait")?.scrollIntoView({behavior: "smooth", block: "center"}); }},
      {num: "2", label: audioLabel, done: audioReady, onClick: () => $("card-audio")?.scrollIntoView({behavior: "smooth", block: "center"})},
      {num: "3", label: beatLabel, done: hasPrompts, onClick: () => $("card-prompts")?.scrollIntoView({behavior: "smooth", block: "center"})},
      {num: "4", label: hasPortrait && audioReady && hasPrompts ? "Ready to Render" : "Render Avatar", done: false, onClick: () => $("generate-btn")?.focus()},
    ];
    const firstPending = steps.findIndex((s) => !s.done);
    const container = $("avatar-steps");
    if (container) {
      container.replaceChildren(...steps.map((s, idx) => h("button", {
        type: "button",
        className: `avatar-step${s.done ? " done" : idx === firstPending ? " now" : ""}`,
        onclick: s.onClick,
      },
        h("span", {className: "avatar-step-num mono"}, s.num),
        h("span", {}, s.label))));
    }
    const pill = $("avatar-gpu-pill");
    if (pill) {
      if (realita) {
        pill.className = "pill good";
        pill.textContent = "Realita V1.0 · ComfyUI H3 INT8";
        pill.title = "Runs in ComfyUI using stock MiniMax-H3 text encoder & VAEs + SenseNova-Realita INT8 ConvRot.";
      } else {
        const v = $("variant").value;
        const item = (state.boot?.variants || []).find((x) => x.id === v);
        if (item) {
          pill.className = item.recommended ? "pill good" : "pill warn";
          pill.textContent = v === "pro"
            ? (item.recommended ? "Pro MoE · GPU Ready" : "Pro MoE · H200/B200/B300 recommended")
            : "Mini · Default Single-GPU";
          pill.title = item.note || "";
        }
      }
    }
    renderHandoffPill();
    renderEngineSummaryAndPipeline();
  };

  const renderUnifiedTimeline = () => {
    const proj = state.project;
    const root = $("unified-timeline");
    if (!proj || !root) return;
    const duration = Math.max(1, Number($("duration").value) || Number(proj.duration) || 10);
    const segs = proj.prompt_timeline || [];
    const refs = [...(proj.reference_timeline || [])].sort((a, b) => Number(a.start || 0) - Number(b.start || 0));
    if (state.focusedSegment >= segs.length) state.focusedSegment = Math.max(0, segs.length - 1);
    const realita = isRealita();
    if ($("unified-summary")) {
      $("unified-summary").textContent = realita
        ? `${segs.length} motion beat${segs.length === 1 ? "" : "s"} · ${duration.toFixed(1)}s`
        : `${segs.length} beat${segs.length === 1 ? "" : "s"} · ${refs.length} ref swap${refs.length === 1 ? "" : "s"} · ${duration.toFixed(1)}s`;
    }
    if ($("ref-editor-count")) {
      $("ref-editor-count").textContent = `${refs.length} swap event${refs.length === 1 ? "" : "s"}`;
    }
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((frac) => `${(duration * frac).toFixed(1)}s`);
    const totalSections = sectionNames().length;
    const takes = proj.takes || [];
    const activeTake = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    const activeCkpts = new Set((activeTake?.kv_checkpoints || []).map((c) => Number(c.segment_index)));

    const beatNodes = segs.map((seg, idx) => {
      const range = seg.time_range || [0, duration];
      const start = Number(range[0] || 0);
      const end = Number(range[1] || duration);
      const beatDur = Math.max(0.5, end - start);
      const found = countSections(seg.prompt);
      const kvReady = Boolean(idx > 0 && activeTake?.draft_latent && activeCkpts.has(idx));
      const activeImgs = activeRefsAt(start);
      const refLabel = activeImgs.length
        ? activeImgs.map((_, i) => `<Image${i + 1}>`).join(" ")
        : "Portrait only";
      const chunks = Math.max(1, Math.round((beatDur * 24) / 17));
      const hasText = Boolean((seg.prompt || "").trim());
      return h("button", {
        type: "button",
        className: `ut-beat${state.focusedSegment === idx ? " active" : ""}`,
        style: `flex: ${beatDur} 1 150px`,
        onclick: () => {
          state.focusedSegment = idx;
          renderUnifiedTimeline();
          renderPromptTimeline();
          document.getElementById(`avatar-seg-${idx}`)?.scrollIntoView({behavior: "smooth", block: "nearest"});
        },
      },
        h("div", {className: "row between", style: "width:100%"},
          h("span", {className: "mono small strong"}, `${start.toFixed(1)}–${end.toFixed(1)}s`),
          h("div", {className: "row tight"},
            !realita && kvReady ? h("span", {className: "pill info mono", title: "Saved KV checkpoint for seamless resume"}, "KV") : null,
            realita
              ? h("span", {className: `pill ${hasText ? "good" : ""} mono`}, `${chunks * 17}f`)
              : h("span", {className: `pill ${found === totalSections ? "good" : "warn"} mono`}, `${found}/${totalSections}`))),
        h("strong", {className: "small"}, realita ? `Motion ${idx + 1}` : `Beat ${idx + 1}`),
        h("span", {className: "small muted"}, realita ? (hasText ? "Motion prompt set" : "Inherits global prompt") : refLabel));
    });

    const refNodes = refs.length
      ? refs.map((ev) => {
        const imgs = ev.images || [];
        return h("button", {
          type: "button",
          className: `ut-ref${imgs.length ? " has-refs" : ""}`,
          onclick: () => {
            const details = $("card-refs");
            if (details) { details.open = true; details.scrollIntoView({behavior: "smooth", block: "nearest"}); }
          },
        },
          h("div", {className: "row between", style: "width:100%"},
            h("span", {className: "mono small strong"}, `@ ${Number(ev.start || 0).toFixed(1)}s`),
            h("span", {className: `pill ${imgs.length ? "info" : ""}`}, imgs.length ? `${imgs.length}/3 refs` : "Clear")),
          h("span", {className: "small muted"}, imgs.length ? imgs.map((_, i) => `<Image${i + 1}>`).join(" · ") : "Clears active references"));
      })
      : [h("p", {className: "small muted", style: "margin:0"}, "No mid-clip reference swaps scheduled — opening portrait drives the full clip.")];

    const tracks = [
      h("div", {className: "ut-ruler mono", "aria-hidden": "true"}, ...ticks.map((t) => h("span", {}, t))),
      h("span", {className: "ut-track-label"}, realita ? "Track 2 · Motion Prompts (17-Frame Chunks · Click to edit)" : "Track 2 · Acting Beats (Proportional · Click to inspect)"),
      h("div", {className: "ut-beats-track"}, ...beatNodes),
    ];
    if (!realita) {
      tracks.push(
        h("span", {className: "ut-track-label"}, "Track 3 · Reference Swaps (<Image1>–<Image3>)"),
        h("div", {className: "ut-strip"}, ...refNodes),
      );
    }
    root.replaceChildren(...tracks);
  };

  const renderVariantNote = () => {
    if (isRealita()) {
      const rmode = currentRealitaMode();
      $("variant-note").textContent = rmode === "refa2va"
        ? "RefA2VA: portrait + reference voice clip; your global & motion prompts dictate the spoken lines and acting."
        : rmode === "ref2va"
          ? "Ref2VA: portrait + text only; SenseNova-Realita generates both speech and synchronized video chunk-by-chunk."
          : "RefA2V: portrait + driving audio; SenseNova-Realita lip-syncs and animates in 17-frame streaming chunks (4 steps/chunk).";
      renderReadinessRail();
      return;
    }
    const v = $("variant").value;
    const item = (state.boot?.variants || []).find((x) => x.id === v);
    $("variant-note").textContent = item ? item.note : "";
    renderReadinessRail();
  };

  const renderMedia = () => {
    const proj = state.project;
    if (!proj) return;
    const hasPortrait = Boolean(proj.portrait);
    $("portrait-preview").hidden = !hasPortrait;
    $("portrait-empty").hidden = hasPortrait;
    if (hasPortrait) {
      const portraitSrc = fileUrl(proj.portrait);
      if ($("portrait-preview").dataset.src !== portraitSrc) {
        $("portrait-preview").dataset.src = portraitSrc;
        $("portrait-preview").src = portraitSrc;
      }
    } else {
      delete $("portrait-preview").dataset.src;
    }

    const hasAudio = Boolean(proj.audio);
    $("audio-player").hidden = !hasAudio;
    if (hasAudio) {
      const audioSrc = fileUrl(proj.audio);
      if ($("audio-player").dataset.src !== audioSrc) {
        $("audio-player").dataset.src = audioSrc;
        $("audio-player").src = audioSrc;
      }
      const durText = proj.audio_duration ? ` · ${Number(proj.audio_duration).toFixed(1)} s detected` : "";
      $("audio-meta").textContent = `${proj.source_label || "Driving audio ready"}${durText}`;
    } else {
      delete $("audio-player").dataset.src;
      $("audio-meta").textContent = "No driving audio selected yet. Accepts WAV, MP3, FLAC, or handoffs from Soundstage, Podcast, and Song.";
    }
    $("isolate-vocals").checked = Boolean(proj.isolate_vocals);
    const vPill = $("vocal-mode-pill");
    if (vPill) {
      vPill.hidden = !hasAudio;
      vPill.className = proj.isolate_vocals ? "pill info" : "pill";
      vPill.textContent = proj.isolate_vocals ? "BS-Roformer Vocals Isolated · Full Mix MP4" : "Direct Audio Lip-Sync";
    }

    const takes = proj.takes || [];
    const active = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    if (state.stageView === "auto") {
      setStageView(active ? "take" : "portrait");
    }
    $("result-video").hidden = !active;
    $("result-empty").hidden = Boolean(active);
    $("take-actions").hidden = !active;
    if ($("takes-count-label")) {
      $("takes-count-label").textContent = `${takes.length} take${takes.length === 1 ? "" : "s"}`;
    }
    if ($("take-stage-tag")) {
      if (!active) {
        $("take-stage-tag").textContent = "ACTIVE TAKE · 24 FPS H.264";
      } else if (active.engine === "sensenova_realita") {
        const modeStr = String(active.realita_mode || "refa2v").toUpperCase();
        $("take-stage-tag").textContent = `REALITA · ${modeStr} · ${active.resolution}`;
      } else {
        $("take-stage-tag").textContent = active.draft
          ? `DRAFT 1× · ${active.variant.toUpperCase()} · ${active.resolution}`
          : `2× HD · ${active.variant.toUpperCase()} · ${active.resolution}`;
      }
    }
    if (active) {
      const videoSrc = fileUrl(active.video);
      if ($("result-video").dataset.videoUrl !== videoSrc) {
        $("result-video").dataset.videoUrl = videoSrc;
        $("result-video").src = videoSrc;
      }
    } else {
      delete $("result-video").dataset.videoUrl;
    }

    const activeCanRefine = Boolean(active && active.engine !== "sensenova_realita" && active.draft && active.draft_latent);
    if ($("refine-take")) {
      $("refine-take").hidden = !(activeCanRefine && gpu());
      $("refine-take").disabled = running();
    }
    const inspectBar = $("draft-inspect-bar");
    if (inspectBar) {
      inspectBar.hidden = !(activeCanRefine && gpu());
      if (activeCanRefine) {
        const ckptCount = (active.kv_checkpoints || []).length;
        if ($("draft-inspect-title")) {
          $("draft-inspect-title").textContent = `Draft 1× cached${ckptCount ? ` · ${ckptCount} Beat KV checkpoint${ckptCount === 1 ? "" : "s"} saved` : ""}`;
        }
        if ($("draft-inspect-refine")) $("draft-inspect-refine").disabled = running();
      }
    }
    $("send-remake").hidden = !state.boot?.has_remake;
    $("send-storyboard").hidden = !(state.boot?.storyboards?.length);

    if (!takes.length) {
      $("takes-list").replaceChildren(h("span", {className: "small muted"}, "No takes yet — click Generate Avatar or Draft Avatar (1×)."));
    } else {
      $("takes-list").replaceChildren(...takes.map((t, idx) => {
        const isRealitaTake = t.engine === "sensenova_realita";
        const canRefine = Boolean(!isRealitaTake && t.draft && t.draft_latent);
        const ckptCount = (t.kv_checkpoints || []).length;
        const badge = isRealitaTake
          ? h("span", {className: "pill info"}, `Realita · ${String(t.realita_mode || "refa2v").toUpperCase()}`)
          : t.draft
            ? h("span", {className: "pill warn"}, "Draft 1×")
            : h("span", {className: "pill good"}, t.refined_from ? "Refined 2× HD" : "2× HD");
        const label = isRealitaTake
          ? `Take ${takes.length - idx} · Realita · ${t.resolution} · ${Number(t.duration).toFixed(1)}s`
          : `Take ${takes.length - idx} · ${t.variant} · ${t.resolution} · ${Number(t.duration).toFixed(1)}s${t.partial_label ? ` · ${t.partial_label}` : ""}`;
        return h("div", {
          className: `take-row${active && t.id === active.id ? " active" : ""}`,
        },
          h("div", {className: "row tight"},
            badge,
            ckptCount ? h("span", {className: "pill info", title: "Saved beat KV checkpoints available for seamless mid-clip partial regeneration"}, `${ckptCount} KV`) : null,
            h("span", {className: "small mono"}, label)),
          h("div", {className: "row tight"},
            canRefine && gpu() ? h("button", {
              type: "button",
              className: "btn primary compact",
              disabled: running(),
              title: "Run Stage 4 (2× HD Refiner) on this draft take's cached latents (auto-clears cache after refine)",
              onclick: () => triggerRefineTake(t.id),
            }, "Refine 2× HD") : null,
            h("button", {
              type: "button",
              className: "btn compact quiet",
              onclick: () => {
                proj.active_take = t.id;
                if (state.stageView === "portrait") setStageView("take");
                renderMedia();
                renderPromptTimeline();
                renderUnifiedTimeline();
              },
            }, active && t.id === active.id ? "Playing" : "Play")));
      }));
    }
  };

  const renderRefTimeline = () => {
    const proj = state.project;
    if (!proj) return;
    const events = proj.reference_timeline || [];
    const maxRefs = state.boot?.max_active_references || 3;
    if (!events.length) {
      $("ref-timeline").replaceChildren(h("p", {className: "small muted"},
        "No reference image events scheduled (pure I2V from the initial portrait). Click + Ref swap to introduce props, garments, or backgrounds."));
      return;
    }
    $("ref-timeline").replaceChildren(...events.map((ev, idx) => {
      const imgs = ev.images || [];
      return h("div", {className: "ref-card"},
        h("div", {className: "row between"},
          h("label", {className: "inline"},
            h("span", {className: "small muted"}, "At (s)"),
            h("input", {
              className: "field tight mono num",
              type: "number",
              min: "0",
              step: "0.5",
              value: String(ev.start ?? 0),
              onchange: (e) => { ev.start = Math.max(0, Number(e.target.value) || 0); renderUnifiedTimeline(); renderPromptTimeline(); },
            })),
          h("span", {className: "small muted"}, imgs.length ? `${imgs.length}/${maxRefs} active` : "Clears all active references"),
          h("div", {className: "row tight"},
            imgs.length < maxRefs ? h("button", {
              type: "button", className: "btn compact",
              onclick: () => { state.pendingRefEvent = idx; $("ref-input").click(); },
            }, "+ Upload") : null,
            imgs.length < maxRefs && state.boot?.has_library ? h("button", {
              type: "button", className: "btn compact quiet",
              onclick: () => openLibrary("reference", idx),
            }, "+ Media") : null,
            h("button", {
              type: "button", className: "btn compact quiet danger-text",
              onclick: () => { events.splice(idx, 1); renderRefTimeline(); renderUnifiedTimeline(); renderPromptTimeline(); renderReadinessRail(); },
            }, "Remove"))),
        imgs.length ? h("div", {className: "ref-thumbs"}, ...imgs.map((path, imgIdx) =>
          h("div", {className: "ref-thumb"},
            h("img", {src: fileUrl(path), alt: `Image ${imgIdx + 1}`}),
            h("span", {className: "tag mono"}, `<Image${imgIdx + 1}>`),
            h("button", {
              type: "button", className: "rm", "aria-label": `Remove Image ${imgIdx + 1}`,
              onclick: () => { imgs.splice(imgIdx, 1); renderRefTimeline(); renderUnifiedTimeline(); renderPromptTimeline(); },
            }, "×")))) : null);
    }));
  };

  const buildBeatCard = (seg, idx, segments, activeTake, activeCkpts) => {
    const proj = state.project;
    const range = seg.time_range || [0, proj.duration || 10];
    const start = Number(range[0] || 0);
    const end = Number(range[1] || proj.duration || 10);
    const beatDur = Math.max(0.5, end - start);

    if (isRealita()) {
      const chunks = Math.max(1, Math.round((beatDur * 24) / 17));
      const chunkFrames = chunks * 17;
      return h("div", {
        id: `avatar-seg-${idx}`,
        className: `seg-card${state.focusedSegment === idx ? " focused" : ""}`,
        onclick: () => {
          if (state.focusedSegment !== idx) {
            state.focusedSegment = idx;
            renderUnifiedTimeline();
          }
        },
      },
        h("div", {className: "row between"},
          h("div", {className: "row tight"},
            h("strong", {className: "small"}, `Motion ${idx + 1}`),
            h("input", {
              className: "field tight mono num", type: "number", min: "0", step: "0.5",
              value: String(range[0]), "aria-label": `Segment ${idx + 1} start`,
              onchange: (e) => {
                seg.time_range = [Math.max(0, Number(e.target.value) || 0), range[1]];
                renderUnifiedTimeline();
                renderPromptTimeline();
              },
            }),
            h("span", {className: "small muted"}, "to"),
            h("input", {
              className: "field tight mono num", type: "number", min: "0.5", step: "0.5",
              value: String(range[1]), "aria-label": `Segment ${idx + 1} end`,
              onchange: (e) => {
                seg.time_range = [range[0], Math.max(range[0] + 0.5, Number(e.target.value) || 1)];
                renderUnifiedTimeline();
                renderPromptTimeline();
              },
            }),
            h("span", {className: "small muted"}, "s")),
          h("div", {className: "row tight"},
            h("span", {className: "pill info mono", title: "Switches align to 17-frame streaming chunks at 24 fps"}, `${chunkFrames}f (${chunks} chunk${chunks === 1 ? "" : "s"})`),
            segments.length > 1 ? h("button", {
              type: "button", className: "btn compact quiet danger-text",
              onclick: (e) => {
                e.stopPropagation();
                segments.splice(idx, 1);
                state.focusedSegment = Math.max(0, Math.min(state.focusedSegment, segments.length - 1));
                renderPromptTimeline();
                renderUnifiedTimeline();
                renderReadinessRail();
              },
            }, "Remove") : null)),
        h("textarea", {
          className: "field",
          rows: 5,
          value: seg.prompt || "",
          "aria-label": `Motion prompt ${idx + 1}`,
          placeholder: "Describe the character's action, facial expression, gesture, or spoken line for this segment (optional — leave blank to rely on the global prompt).",
          oninput: (e) => {
            seg.prompt = e.target.value;
            renderReadinessRail();
          },
          onchange: () => { renderUnifiedTimeline(); renderPromptTimeline(); },
        }));
    }

    const sections = sectionNames();
    const total = sections.length;
    const found = countSections(seg.prompt);
    const activeImgs = activeRefsAt(start);
    const validation = validateBeatPrompt(seg.prompt, beatDur, activeImgs.length);
    const canResumeHere = Boolean(idx > 0 && gpu() && activeTake && activeTake.draft_latent && activeCkpts.has(idx));

    const sectionPills = sections.map((name) => {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const ok = new RegExp(`^[ \\t]*(?:#+[ \\t]*)?${escaped}[ \\t]*:?`, "im").test(seg.prompt || "");
      return h("span", {className: `sec-pill${ok ? " ok" : ""}`}, name.split(" ")[0]);
    });

    // Active References visual strip at this beat's start
    const activeRefsBox = h("div", {className: "active-refs-box"},
      h("div", {className: "row between"},
        h("span", {className: "small strong"}, `Active References at ${start.toFixed(1)}s`),
        h("button", {
          type: "button",
          className: "btn quiet compact",
          onclick: (e) => {
            e.stopPropagation();
            const details = $("card-refs");
            if (details) { details.open = true; details.scrollIntoView({behavior: "smooth", block: "center"}); }
          },
        }, "Manage swaps")),
      activeImgs.length
        ? h("div", {className: "active-ref-chips"}, ...activeImgs.map((path, imgIdx) =>
          h("span", {className: "active-ref-chip"},
            h("img", {src: fileUrl(path), alt: `Image ${imgIdx + 1}`}),
            h("span", {className: "mono"}, `<Image${imgIdx + 1}>`))))
        : h("span", {className: "small muted"}, "Portrait base only (never labeled <Image1>). Add a swap event to introduce props, outfits, or backgrounds."));

    // Structured vs Raw 7-Section Prompt Body
    let promptEditorNode;
    if (state.promptView === "structured") {
      const parsed = parseSections(seg.prompt || "");
      const ordered = [
        {name: "Dynamic Description", rows: 3, primary: true, placeholder: `At 0.0-${beatDur.toFixed(1)} seconds, describe expressions, gestures, prop interactions…`},
        {name: "Shot Overview", rows: 2, primary: false, placeholder: "Framing, lens feel, camera movement, and focal action…"},
        {name: "Multimodal Input Description", rows: 2, primary: false, placeholder: activeImgs.length ? activeImgs.map((_, i) => `<Image${i + 1}>: describe asset`).join(" · ") : "None (pure portrait identity)"},
        {name: "Visual Style", rows: 1, primary: false, placeholder: "Lighting, color palette, cinematic mood…"},
        {name: "Static Description", rows: 2, primary: false, placeholder: "<Subject1>: appearance & attire · <Scene1>: setting…"},
        {name: "Retention Analysis", rows: 1, primary: false, placeholder: "Elements preserved from opening portrait / prior beats…"},
        {name: "Frame Overlays", rows: 1, primary: false, placeholder: "Clean frame without overlays."},
      ];
      promptEditorNode = h("div", {className: "structured-fields"}, ...ordered.map((field) =>
        h("div", {className: `sf-item${field.primary ? " primary-sec" : ""}`},
          h("div", {className: "sf-label"},
            h("span", {}, field.name),
            field.primary ? h("span", {className: "mono"}, `At 0.0-${beatDur.toFixed(1)}s`) : null),
          h("textarea", {
            className: "sf-input",
            rows: field.rows,
            value: parsed[field.name] || "",
            placeholder: field.placeholder,
            "aria-label": `Beat ${idx + 1} ${field.name}`,
            oninput: (e) => {
              parsed[field.name] = e.target.value;
              seg.prompt = serializeSections(parsed);
              renderReadinessRail();
            },
            onchange: () => { renderUnifiedTimeline(); renderPromptTimeline(); },
          }))));
    } else {
      promptEditorNode = h("textarea", {
        className: "field mono",
        rows: 9,
        value: seg.prompt || "",
        "aria-label": `Beat ${idx + 1} raw prompt`,
        placeholder: `# Multimodal Input Description\nNone\n# Visual Style\n...\n# Static Description\n<Subject1>: ...\n<Scene1>: ...\n# Retention Analysis\nNone\n# Shot Overview\n...\n# Dynamic Description\nAt 0.0-${beatDur.toFixed(1)} seconds, ...\n# Frame Overlays\nClean frame without overlays.`,
        oninput: (e) => {
          seg.prompt = e.target.value;
          renderReadinessRail();
        },
        onchange: () => { renderUnifiedTimeline(); renderPromptTimeline(); },
      });
    }

    return h("div", {
      id: `avatar-seg-${idx}`,
      className: `seg-card${state.focusedSegment === idx ? " focused" : ""}`,
      onclick: () => {
        if (state.focusedSegment !== idx) {
          state.focusedSegment = idx;
          renderUnifiedTimeline();
        }
      },
    },
      h("div", {className: "row between"},
        h("div", {className: "row tight"},
          h("strong", {className: "small"}, `Beat ${idx + 1}`),
          h("input", {
            className: "field tight mono num", type: "number", min: "0", step: "0.5",
            value: String(range[0]), "aria-label": `Segment ${idx + 1} start`,
            onchange: (e) => {
              seg.time_range = [Math.max(0, Number(e.target.value) || 0), range[1]];
              renderUnifiedTimeline();
              renderPromptTimeline();
            },
          }),
          h("span", {className: "small muted"}, "to"),
          h("input", {
            className: "field tight mono num", type: "number", min: "0.5", step: "0.5",
            value: String(range[1]), "aria-label": `Segment ${idx + 1} end`,
            onchange: (e) => {
              seg.time_range = [range[0], Math.max(range[0] + 0.5, Number(e.target.value) || 1)];
              renderUnifiedTimeline();
              renderPromptTimeline();
            },
          }),
          h("span", {className: "small muted"}, "s")),
        h("div", {className: "row tight"},
          h("span", {className: `pill ${found === total ? "good" : "warn"} mono`}, `${found}/${total}`),
          segments.length > 1 ? h("button", {
            type: "button", className: "btn compact quiet danger-text",
            onclick: (e) => {
              e.stopPropagation();
              segments.splice(idx, 1);
              state.focusedSegment = Math.max(0, Math.min(state.focusedSegment, segments.length - 1));
              renderPromptTimeline();
              renderUnifiedTimeline();
              renderReadinessRail();
            },
          }, "Remove") : null)),

      gpu() ? h("div", {className: "beat-iterate-bar"},
        h("span", {className: "small muted"}, canResumeHere
          ? `KV checkpoint ready at ${start.toFixed(1)}s — resumes seamlessly (skips Beats 1–${idx}).`
          : (idx > 0
            ? "Test this beat alone at 1×, or enable Beat KV checkpoints to resume from here."
            : "Test this opening beat alone at 1× before rendering the full timeline.")),
        h("div", {className: "row tight"},
          h("button", {
            type: "button", className: "btn compact",
            disabled: running(),
            title: "Fast isolated 1× draft test of ONLY this beat (slices driving audio to this segment)",
            onclick: (e) => { e.stopPropagation(); triggerTestBeat(idx); },
          }, "Test beat (1×)"),
          canResumeHere ? h("button", {
            type: "button", className: "btn primary compact",
            disabled: running(),
            title: `Seamlessly regenerate from Beat ${idx + 1} onward using the active take's saved KV checkpoint (skips Beats 1–${idx})`,
            onclick: (e) => { e.stopPropagation(); triggerResumeFromBeat(idx, activeTake.id); },
          }, `Regen from Beat ${idx + 1}`) : null)) : null,

      activeRefsBox,

      h("div", {className: "beat-ai-bar", onclick: (e) => e.stopPropagation()},
        h("input", {
          className: "field tight grow", type: "text",
          id: `avatar-beat-fb-${idx}`,
          placeholder: (seg.prompt || "").trim()
            ? `Refine Beat ${idx + 1} (e.g. warmer smile, raise <Image1> higher)`
            : `Direction idea for Beat ${idx + 1} (optional)`,
          "aria-label": `Beat ${idx + 1} refinement note`,
        }),
        h("button", {
          type: "button", className: "btn compact",
          onclick: (e) => {
            e.stopPropagation();
            const fb = ($(`avatar-beat-fb-${idx}`)?.value || "").trim();
            const hasExisting = Boolean((seg.prompt || "").trim());
            const mode = hasExisting ? (fb ? "refine" : "rewrite") : "generate";
            triggerRewriteBeats([idx], {mode, feedback: fb, partialRegen: idx > 0, button: e.currentTarget});
          },
        }, (seg.prompt || "").trim() ? "Refine beat" : "Write beat"),
        idx > 0 && idx < segments.length - 1 ? h("button", {
          type: "button", className: "btn compact quiet",
          title: `Refine Beats ${idx + 1}–${segments.length} together while keeping Beats 1–${idx} frozen`,
          onclick: (e) => {
            e.stopPropagation();
            const fb = ($(`avatar-beat-fb-${idx}`)?.value || "").trim();
            const suffix = [];
            for (let k = idx; k < segments.length; k++) suffix.push(k);
            triggerRewriteBeats(suffix, {mode: fb ? "refine" : "rewrite", feedback: fb, partialRegen: true, button: e.currentTarget});
          },
        }, `Refine ${idx + 1}–${segments.length}`) : null),

      h("div", {className: "sec-pills"},
        ...sectionPills,
        h("span", {className: `sec-pill mono ${validation.ok ? "ok" : "warn"}`}, validation.label)),

      promptEditorNode);
  };

  const renderPromptTimeline = () => {
    const proj = state.project;
    if (!proj) return;
    const segments = proj.prompt_timeline || [];
    if (!segments.length) {
      $("prompt-timeline").replaceChildren(h("p", {className: "small muted"}, "No beats yet — click Auto-split 3–5 s or + Add beat."));
      return;
    }
    state.focusedSegment = Math.max(0, Math.min(state.focusedSegment, segments.length - 1));
    const focused = segments[state.focusedSegment];
    const focusedRange = focused?.time_range || [0, proj.duration || 10];
    if ($("focused-beat-heading")) {
      $("focused-beat-heading").textContent = state.showAllBeats
        ? `Showing all ${segments.length} beats`
        : `Beat ${state.focusedSegment + 1} of ${segments.length}`;
    }
    if ($("focused-beat-clock")) {
      $("focused-beat-clock").textContent = `${Number(focusedRange[0] || 0).toFixed(1)}–${Number(focusedRange[1] || 0).toFixed(1)}s`;
    }
    if ($("prev-beat")) $("prev-beat").disabled = state.showAllBeats || state.focusedSegment <= 0;
    if ($("next-beat")) $("next-beat").disabled = state.showAllBeats || state.focusedSegment >= segments.length - 1;
    if ($("toggle-all-beats")) {
      $("toggle-all-beats").textContent = state.showAllBeats ? "Focus 1 beat" : `All beats (${segments.length})`;
    }

    const takes = proj.takes || [];
    const activeTake = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    const activeCkpts = new Set((activeTake?.kv_checkpoints || []).map((c) => Number(c.segment_index)));

    const indicesToRender = state.showAllBeats
      ? segments.map((_, i) => i)
      : [state.focusedSegment];

    $("prompt-timeline").replaceChildren(...indicesToRender.map((i) =>
      buildBeatCard(segments[i], i, segments, activeTake, activeCkpts)));
  };

  const renderRun = () => {
    const active = running();
    const realita = isRealita();
    const isDraft = Boolean($("draft-mode")?.checked);
    $("interrupt-btn").hidden = !active;
    $("generate-btn").disabled = !gpu() || active;
    $("generate-btn").textContent = !gpu()
      ? "Render in Studio"
      : active
        ? (state.run?.kind === "refine" ? "Refining to 2× HD…" : "Generating…")
        : realita
          ? "Generate Realita"
          : (isDraft ? "Draft Avatar (1×)" : "Generate Avatar");
    const status = state.run?.status || "";
    $("run-status").hidden = !status;
    $("run-status").textContent = status;
    renderMedia();
    renderEngineSummaryAndPipeline();
  };

  const renderCache = (stats) => {
    state.cacheStats = stats || {files: 0, mb: 0};
    const files = Number(stats?.files || 0);
    const mb = Number(stats?.mb || 0);
    const btn = $("clear-cache");
    if (btn) {
      btn.hidden = files <= 0;
      btn.textContent = `Clear cache (${mb.toFixed(1)} MB)`;
    }
    const pill = $("cache-pill");
    if (pill) {
      pill.hidden = files <= 0;
      pill.className = "pill warn mono";
      pill.textContent = `Draft/KV Cache: ${mb.toFixed(1)} MB (${files} file${files === 1 ? "" : "s"})`;
    }
  };

  const refreshCache = async () => {
    try {
      const data = await request("GET", "/cache");
      renderCache(data.cache);
    } catch { /* ignore */ }
  };

  const triggerRefineTake = safely(async (takeId = null) => {
    if (!state.project) return;
    const data = await post(`/projects/${state.project.id}/refine`, {
      take_id: takeId || state.project.active_take,
    });
    state.project = data.project;
    state.run = data.run;
    renderRun();
    pollRun();
  });

  const triggerResumeFromBeat = safely(async (segmentIndex, takeId = null) => {
    if (!state.project) return;
    const data = await post(`/projects/${state.project.id}/resume`, {
      ...collectProjectPayload(),
      take_id: takeId || state.project.active_take,
      segment_index: segmentIndex,
    });
    state.project = data.project;
    state.run = data.run;
    renderRun();
    pollRun();
  });

  const triggerTestBeat = safely(async (segmentIndex) => {
    if (!state.project) return;
    const data = await post(`/projects/${state.project.id}/test-segment`, {
      ...collectProjectPayload(),
      segment_index: segmentIndex,
    });
    state.project = data.project;
    state.run = data.run;
    renderRun();
    pollRun();
  });

  const triggerRewriteBeats = safely(async (targetIndices, {mode = "auto", feedback = "", partialRegen = false, button = null} = {}) => {
    if (!state.project) return;
    const prevLabel = button ? button.textContent : "";
    if (button) { button.disabled = true; button.textContent = "Working…"; }
    const label = targetIndices.length === 1
      ? `Beat ${targetIndices[0] + 1}`
      : `Beats ${targetIndices[0] + 1}–${targetIndices[targetIndices.length - 1] + 1}`;
    $("writer-status").textContent = `${mode === "refine" ? "Refining" : "Writing"} ${label}…`;
    try {
      await saveCurrent({quiet: true});
      const data = await post(`/projects/${state.project.id}/rewrite`, {
        direction_brief: $("direction-brief").value,
        duration: Number($("duration").value) || state.boot.default_duration,
        reference_timeline: state.project.reference_timeline || [],
        prompt_timeline: state.project.prompt_timeline || [],
        target_indices: targetIndices,
        mode,
        feedback,
        partial_regen: partialRegen,
        writer: {backend: "global"},
      });
      $("writer-status").textContent = data.status || `Updated ${label}.`;
      if (data.project) {
        state.project = data.project;
        renderPromptTimeline();
        renderUnifiedTimeline();
        renderReadinessRail();
      }
    } finally {
      if (button) { button.disabled = false; button.textContent = prevLabel; }
    }
  });

  let savedDraft = "";
  let switching = false;

  const renderProject = () => {
    const proj = state.project;
    if (!proj) return;
    renderProjectSelect();
    $("variant").value = proj.variant || state.boot.default_variant;
    $("resolution").value = proj.resolution || state.boot.default_resolution;
    if ($("realita-mode")) $("realita-mode").value = proj.realita_mode || state.boot?.realita?.default_mode || "refa2v";
    if ($("realita-resolution")) $("realita-resolution").value = proj.realita_resolution || state.boot?.realita?.default_resolution || "544";
    $("duration").value = String(proj.duration || state.boot.default_duration);
    $("seed").value = String(proj.seed ?? 42);
    if ($("draft-mode")) $("draft-mode").checked = Boolean(proj.draft);
    if ($("save-checkpoints")) $("save-checkpoints").checked = Boolean(proj.save_checkpoints);
    $("direction-brief").value = proj.direction_brief || "";
    applyEngineUi();
    renderVariantNote();
    renderMedia();
    renderRefTimeline();
    renderPromptTimeline();
    renderUnifiedTimeline();
    renderReadinessRail();
    renderRun();
    savedDraft = draftSnapshot();
  };

  const collectProjectPayload = () => ({
    id: state.project.id,
    updated_at: state.project.updated_at,
    active_take: state.project.active_take,
    prompt_timeline: state.project.prompt_timeline,
    reference_timeline: state.project.reference_timeline,
    engine: currentEngine(),
    realita_mode: currentRealitaMode(),
    realita_resolution: currentRealitaResolution(),
    variant: $("variant").value,
    resolution: $("resolution").value,
    duration: Number($("duration").value) || state.boot.default_duration,
    seed: Math.max(0, Math.round(Number($("seed").value) || 0)),
    isolate_vocals: $("isolate-vocals").checked,
    draft: Boolean($("draft-mode")?.checked),
    save_checkpoints: Boolean($("save-checkpoints")?.checked),
    direction_brief: $("direction-brief").value,
  });

  const draftSnapshot = () => JSON.stringify(collectProjectPayload());
  const isDirty = () => state.project && draftSnapshot() !== savedDraft;

  const saveCurrent = async ({quiet = false} = {}) => {
    if (!state.project) return null;
    const payload = collectProjectPayload();
    const snapshot = JSON.stringify(payload);
    const data = await post("/projects", payload);
    if (state.project?.id !== payload.id) return null;
    if (draftSnapshot() !== snapshot) {
      state.project.updated_at = data.project.updated_at;
      throw new Error("Avatar changed during save. Save again to keep your latest edits.");
    }
    state.project = data.project;
    savedDraft = draftSnapshot();
    state.projects = data.projects;
    renderProjectSelect();
    if (!quiet) toast("Avatar project saved.");
    return state.project;
  };

  const savePending = async () => {
    if (isDirty()) await saveCurrent({quiet: true});
  };

  const switchProject = async (open) => {
    if (switching) return;
    switching = true;
    const controls = ["project-select", "refresh-projects", "new-project", "delete-project", "rename-project", "save-project"];
    controls.forEach(id => { $(id).disabled = true; });
    try {
      await savePending();
      const data = await open();
      if (isDirty()) throw new Error("Avatar changed while opening a project. Please try again.");
      state.project = data.project;
      if (data.projects) state.projects = data.projects;
      state.stageView = "auto";
      state.focusedSegment = 0;
      state.pendingRefEvent = null;
      renderProject();
    } finally {
      renderProjectSelect();
      controls.forEach(id => { $(id).disabled = false; });
      switching = false;
    }
  };

  window.addEventListener("beforeunload", event => {
    if (isDirty()) {
      event.preventDefault();
      event.returnValue = true;
    }
  });

  const openLibrary = safely(async (kind, refEventIndex = null) => {
    const dialog = $("library-dialog");
    const grid = h("div", {className: "lib-grid"});
    const search = async (q = "") => {
      const apiKind = kind === "audio" ? "audio" : "image";
      const {items} = await request("GET", `/library?kind=${apiKind}&limit=48&query=${encodeURIComponent(q)}`);
      grid.replaceChildren(...(items || []).map((item) => h("button", {
        type: "button", className: "lib-item",
        onclick: safely(async () => {
          await savePending();
          const data = await post(`/projects/${state.project.id}/library`, {
            kind: kind === "reference" ? "reference" : kind,
            source: item.path,
          });
          dialog.close();
          if (kind === "reference" && refEventIndex !== null) {
            const ev = state.project.reference_timeline[refEventIndex];
            if (ev) {
              ev.images = [...(ev.images || []), data.path].slice(0, state.boot.max_active_references || 3);
              await saveCurrent({quiet: true});
              renderRefTimeline();
              renderUnifiedTimeline();
              renderPromptTimeline();
            }
          } else {
            state.project = data.project;
            renderProject();
          }
        }),
      }, item.thumb ? h("img", {src: item.thumb, alt: ""}) : null,
         h("span", {className: "small"}, item.caption || item.name || "Media item"))));
    };
    dialog.replaceChildren(
      h("div", {className: "row between"},
        h("h2", {}, kind === "audio" ? "Choose audio from Media" : "Choose image from Media"),
        h("button", {type: "button", className: "btn quiet compact", onclick: () => dialog.close()}, "Close")),
      h("input", {className: "field", placeholder: "Search Media…", onchange: safely((e) => search(e.target.value))}),
      grid,
    );
    await search();
    dialog.showModal();
  });

  const pollRun = async () => {
    if (!state.run?.active) return;
    try {
      const data = await request("GET", "/pulse");
      state.run = data.run;
      renderRun();
      if (state.run && !state.run.active) {
        if (state.project && state.run.project === state.project.id) {
          const {project} = await request("GET", `/projects/${state.project.id}`);
          if (state.project?.id === project.id) {
            const pending = isDirty();
            state.project = pending ? {...project, ...collectProjectPayload(),
              updated_at: project.updated_at, active_take: project.active_take} : project;
            state.stageView = "take";
            renderProject();
            if (pending) savedDraft = "";
          }
        }
        refreshCache();
        return;
      }
      state.pollTimer = setTimeout(pollRun, 1500);
    } catch {
      state.pollTimer = setTimeout(pollRun, 2500);
    }
  };

  const startPulse = () => {
    clearInterval(state.pulseTimer);
    state.pulseTimer = setInterval(async () => {
      if (document.hidden) return;
      try {
        const data = await request("GET", "/pulse");
        if (data.incoming_project) {
          if (isDirty() || switching) {
            if (data.projects) state.projects = data.projects;
            renderProjectSelect();
            toast("Incoming Avatar is available in the project list. Your edits are still open.");
            return;
          }
          await switchProject(() => ({project: data.incoming_project, projects: data.projects}));
          toast(`Loaded "${state.project.name}" into Avatar Studio.`);
        }
      } catch { /* ignore transient */ }
    }, 3000);
  };

  const bind = () => {
    $("engine-drawer-toggle")?.addEventListener("click", () => {
      state.engineDrawerOpen = !state.engineDrawerOpen;
      $("engine-drawer").hidden = !state.engineDrawerOpen;
      $("engine-drawer-toggle").setAttribute("aria-expanded", String(state.engineDrawerOpen));
    });

    for (const btn of document.querySelectorAll("#stage-tabs [data-stage-tab]")) {
      btn.addEventListener("click", () => setStageView(btn.dataset.stageTab));
    }
    for (const btn of document.querySelectorAll("#prompt-view-seg [data-prompt-view]")) {
      btn.addEventListener("click", () => setPromptView(btn.dataset.promptView));
    }
    $("prev-beat")?.addEventListener("click", () => {
      if (state.focusedSegment > 0) {
        state.focusedSegment -= 1;
        renderUnifiedTimeline();
        renderPromptTimeline();
      }
    });
    $("next-beat")?.addEventListener("click", () => {
      const len = (state.project?.prompt_timeline || []).length;
      if (state.focusedSegment < len - 1) {
        state.focusedSegment += 1;
        renderUnifiedTimeline();
        renderPromptTimeline();
      }
    });
    $("toggle-all-beats")?.addEventListener("click", () => {
      state.showAllBeats = !state.showAllBeats;
      renderPromptTimeline();
    });

    $("refresh-projects").addEventListener("click", safely(() => switchProject(async () => {
      const {projects} = await request("GET", "/projects");
      const current = projects.find(item => item.id === state.project?.id) || projects[0];
      if (!current) return post("/projects", {name: "Untitled Avatar"});
      const {project} = await request("GET", `/projects/${current.id}`);
      return {project, projects};
    })));
    $("project-select").addEventListener("change", safely(async (e) => {
      const id = e.target.value;
      await switchProject(() => request("GET", `/projects/${id}`));
    }));
    $("new-project").addEventListener("click", safely(async () => {
      const name = prompt("New Avatar project name:", "Untitled Avatar");
      if (name) await switchProject(() => post("/projects", {name}));
    }));
    $("rename-project").addEventListener("click", safely(async () => {
      if (!state.project) return;
      const name = prompt("Rename Avatar project:", state.project.name);
      if (!name) return;
      await savePending();
      const data = await request("PATCH", `/projects/${state.project.id}`, {name});
      state.project = data.project;
      state.projects = data.projects;
      savedDraft = draftSnapshot();
      renderProjectSelect();
    }));
    $("delete-project").addEventListener("click", safely(async () => {
      if (!state.project || !confirm(`Delete Avatar project "${state.project.name}"?`)) return;
      const data = await request("DELETE", `/projects/${state.project.id}`);
      state.projects = data.projects;
      if (state.projects.length) {
        const opened = await request("GET", `/projects/${state.projects[0].id}`);
        state.project = opened.project;
      } else {
        const created = await post("/projects", {name: "Untitled Avatar"});
        state.project = created.project;
        state.projects = created.projects;
      }
      state.stageView = "auto";
      state.focusedSegment = 0;
      renderProject();
    }));
    $("save-project").addEventListener("click", safely(() => saveCurrent()));
    for (const btn of document.querySelectorAll("#engine-seg [data-engine]")) {
      btn.addEventListener("click", safely(async () => {
        if (btn.dataset.engine === "virtual_hosts") {
          state.virtualHostsMode = true;
          applyEngineUi();
          return;
        }
        if (!state.project) {
          await loadVideoProject();
          state.virtualHostsMode = false;
          state.project.engine = btn.dataset.engine;
          renderProject();
          return;
        }
        state.virtualHostsMode = false;
        state.project.engine = btn.dataset.engine;
        applyEngineUi();
        renderVariantNote();
        renderMedia();
        renderPromptTimeline();
        renderUnifiedTimeline();
        renderReadinessRail();
        renderRun();
      }));
    }
    $("realita-mode")?.addEventListener("change", () => {
      if (state.project) state.project.realita_mode = $("realita-mode").value;
      applyEngineUi();
      renderVariantNote();
      renderReadinessRail();
    });
    $("realita-resolution")?.addEventListener("change", () => {
      if (state.project) state.project.realita_resolution = $("realita-resolution").value;
      renderEngineSummaryAndPipeline();
    });
    $("direction-brief")?.addEventListener("input", () => {
      if (isRealita()) renderReadinessRail();
    });
    $("variant").addEventListener("change", renderVariantNote);
    $("resolution").addEventListener("change", renderEngineSummaryAndPipeline);

    $("upload-portrait").addEventListener("click", () => $("portrait-input").click());
    $("upload-audio").addEventListener("click", () => $("audio-input").click());
    $("library-portrait").addEventListener("click", () => openLibrary("portrait"));
    $("library-audio").addEventListener("click", () => openLibrary("audio"));

    const handleUpload = (kind) => safely(async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file || !state.project) return;
      await savePending();
      const form = new FormData();
      form.append("kind", kind);
      form.append("file", file);
      const data = await request("POST", `/projects/${state.project.id}/upload`, form, {form: true});
      if (kind === "reference" && state.pendingRefEvent !== null) {
        const ev = state.project.reference_timeline[state.pendingRefEvent];
        if (ev) {
          ev.images = [...(ev.images || []), data.path].slice(0, state.boot.max_active_references || 3);
          await saveCurrent({quiet: true});
          renderRefTimeline();
          renderUnifiedTimeline();
          renderPromptTimeline();
        }
        state.pendingRefEvent = null;
      } else {
        state.project = data.project;
        if (kind === "portrait" && !(state.project.takes || []).length) setStageView("portrait");
        renderProject();
      }
    });
    $("portrait-input").addEventListener("change", handleUpload("portrait"));
    $("audio-input").addEventListener("change", handleUpload("audio"));
    $("ref-input").addEventListener("change", handleUpload("reference"));

    $("isolate-vocals").addEventListener("change", () => {
      if (state.project) state.project.isolate_vocals = $("isolate-vocals").checked;
      renderMedia();
      renderHandoffPill();
    });

    $("add-ref-event").addEventListener("click", () => {
      const events = state.project.reference_timeline || [];
      const nextStart = events.length ? Number(events[events.length - 1].start || 0) + 3.0 : 0.0;
      events.push({start: nextStart, images: []});
      state.project.reference_timeline = events;
      const details = $("card-refs");
      if (details) details.open = true;
      renderRefTimeline();
      renderUnifiedTimeline();
      renderPromptTimeline();
      renderReadinessRail();
    });

    $("add-segment").addEventListener("click", () => {
      const segs = state.project.prompt_timeline || [];
      const prevEnd = segs.length ? Number(segs[segs.length - 1].time_range?.[1] || 0) : 0;
      segs.push({time_range: [prevEnd, prevEnd + 4.0], prompt: ""});
      state.project.prompt_timeline = segs;
      state.focusedSegment = segs.length - 1;
      renderPromptTimeline();
      renderUnifiedTimeline();
      renderReadinessRail();
    });
    $("duration").addEventListener("change", () => { renderUnifiedTimeline(); renderReadinessRail(); });

    $("plan-segments").addEventListener("click", safely(async () => {
      await saveCurrent({quiet: true});
      const data = await post(`/projects/${state.project.id}/plan-segments`, {
        duration: Number($("duration").value) || state.boot.default_duration,
        reference_timeline: state.project.reference_timeline || [],
      });
      state.project = data.project;
      state.focusedSegment = 0;
      renderProject();
      toast(`Planned ${data.segments.length} balanced 3–5 s beat(s).`);
    }));

    $("rewrite-timeline").addEventListener("click", safely(async () => {
      const btn = $("rewrite-timeline");
      btn.disabled = true;
      $("writer-status").textContent = "Writing 7-section Avatar timeline…";
      try {
        await saveCurrent({quiet: true});
        const data = await post(`/projects/${state.project.id}/rewrite`, {
          direction_brief: $("direction-brief").value,
          duration: Number($("duration").value) || state.boot.default_duration,
          reference_timeline: state.project.reference_timeline || [],
          writer: {backend: "global"},
        });
        $("writer-status").textContent = data.status || "";
        if (data.project) {
          state.project = data.project;
          renderPromptTimeline();
          renderUnifiedTimeline();
          renderReadinessRail();
        }
      } finally {
        btn.disabled = false;
      }
    }));

    $("generate-btn").addEventListener("click", safely(async () => {
      const payload = collectProjectPayload();
      const data = await post(`/projects/${state.project.id}/generate`, payload);
      state.project = data.project;
      state.run = data.run;
      renderRun();
      pollRun();
    }));

    $("draft-mode")?.addEventListener("change", () => {
      if (state.project) state.project.draft = $("draft-mode").checked;
      renderRun();
    });
    $("save-checkpoints")?.addEventListener("change", () => {
      if (state.project) state.project.save_checkpoints = $("save-checkpoints").checked;
      renderEngineSummaryAndPipeline();
    });
    $("clear-cache")?.addEventListener("click", safely(async () => {
      await savePending();
      const data = await post("/cache/clear", {});
      renderCache(data.cache);
      if (state.project) {
        const refreshed = await request("GET", `/projects/${state.project.id}`);
        state.project = refreshed.project;
        renderProject();
      }
      toast(`Cleared Vidu S3 cache (${data.cleared?.freed_mb ?? 0} MB freed).`);
    }));
    $("refine-take")?.addEventListener("click", () => triggerRefineTake());
    $("draft-inspect-refine")?.addEventListener("click", () => triggerRefineTake());

    $("interrupt-btn").addEventListener("click", safely(async () => {
      const data = await post("/interrupt", {});
      state.run = data.run;
      renderRun();
      toast(data.message || "Interrupted.");
    }));

    $("send-remake").addEventListener("click", safely(async () => {
      const data = await post(`/projects/${state.project.id}/send-to-remake`, {
        take_id: state.project.active_take,
        mode: "Vidu S3",
      });
      toast("Sent Avatar take to Remake (Vidu S3). Opening Remake…");
      try {
        const pick = [...window.parent.document.querySelectorAll(".h3-task-picker label")]
          .find((l) => l.textContent.trim() === "Remake");
        pick?.querySelector("input")?.click();
      } catch { window.open(data.url || "/remake/", "_blank"); }
    }));

    $("send-storyboard").addEventListener("click", () => {
      const boards = state.boot?.storyboards || [];
      if (!boards.length) return;
      const boardSel = $("sb-board");
      const sceneSel = $("sb-scene");
      const fillScenes = () => {
        const chosen = boards.find((b) => b.id === boardSel.value) || boards[0];
        sceneSel.replaceChildren(...(chosen?.scenes || []).map((sc) =>
          h("option", {value: sc.id}, `${sc.index}. ${sc.title}`)));
      };
      boardSel.replaceChildren(...boards.map((b) => h("option", {value: b.id}, b.name)));
      if (state.project?.return_storyboard?.storyboard_id) {
        boardSel.value = state.project.return_storyboard.storyboard_id;
      }
      fillScenes();
      if (state.project?.return_storyboard?.scene_id) {
        sceneSel.value = state.project.return_storyboard.scene_id;
      }
      boardSel.onchange = fillScenes;
      $("storyboard-handoff").hidden = false;
    });
    $("sb-send-cancel").addEventListener("click", () => { $("storyboard-handoff").hidden = true; });
    $("sb-send-confirm").addEventListener("click", safely(async () => {
      await post(`/projects/${state.project.id}/send-to-storyboard`, {
        take_id: state.project.active_take,
        storyboard_id: $("sb-board").value,
        scene_id: $("sb-scene").value,
      });
      $("storyboard-handoff").hidden = true;
      toast("Imported Avatar take into Storyboard scene.");
    }));
  };

  // A direct link to the host library should not create an empty video project.
  const loadVideoProject = async () => {
    const requested = params.get("project");
    const project = state.projects.find(p => p.id === requested) || state.projects[0];
    if (state.boot.incoming_project) {
      state.project = state.boot.incoming_project;
    } else if (project) {
      state.project = (await request("GET", `/projects/${project.id}`)).project;
    } else {
      const created = await post("/projects", {name: "Untitled Avatar"});
      state.project = created.project;
      state.projects = created.projects;
    }
    if (state.run?.active) pollRun();
    startPulse();
  };

  const boot = async () => {

    const data = await request("GET", "/boot");
    state.boot = data;
    if (data.incoming_project && !params.get("tab") && !params.get("create")) {
      state.virtualHostsMode = false;
    }
    state.projects = data.projects || [];
    state.run = data.run;
    $("workshop-pill").hidden = gpu();
    $("library-portrait").hidden = !data.has_library;
    $("library-audio").hidden = !data.has_library;
    $("attribution-badge").textContent = data.attribution || "Powered by Vidu S3";
    $("license-note").textContent = data.license || "";
    $("variant").replaceChildren(...(data.variants || []).map((v) => h("option", {value: v.id}, v.label)));
    $("resolution").replaceChildren(...(data.resolutions || []).map((r) => h("option", {value: r.id}, r.label)));
    if ($("realita-mode") && data.realita?.modes) {
      $("realita-mode").replaceChildren(...data.realita.modes.map((m) => h("option", {value: m.id}, m.label)));
    }
    if ($("realita-resolution") && data.realita?.resolutions) {
      $("realita-resolution").replaceChildren(...data.realita.resolutions.map((r) => h("option", {value: r.id}, r.label)));
    }
    renderCache(data.cache);

    const renderLlm = (llm) => {
      $("avatar-llm-banner").replaceChildren(activeLlmBanner(llm, {
        note: "Writes 7-section chronological Avatar JSON timelines.",
        onFallback: toast,
      }));
    };
    renderLlm(data.global_llm);
    watchGlobalLlm(renderLlm);

    if (state.virtualHostsMode) {
      bind();
      applyEngineUi();
      return;
    }
    await loadVideoProject();
    bind();
    renderProject();
  };

  boot().catch((err) => toast(err.message || "Could not open Avatar Studio.", true));
})();
