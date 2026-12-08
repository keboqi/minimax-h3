(() => {
  const {$, h, createToast, createClient, activeLlmBanner, watchGlobalLlm} = globalThis.H3PageCommon;
  const API = "/avatar/api";
  const {request, post} = createClient(API);
  const {toast, guard: safely} = createToast();

  const state = {
    boot: null,
    project: null,
    projects: [],
    run: null,
    pendingRefEvent: null,
    focusedSegment: 0,
    pollTimer: null,
    pulseTimer: null,
  };

  const fileUrl = (path) => `${API}/file?path=${encodeURIComponent(path)}`;
  const gpu = () => state.boot?.gpu !== false;
  const running = () => Boolean(state.run?.active);

  const applyTheme = () => {
    let dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    try {
      if (window.parent && window.parent !== window) {
        dark = window.parent.document.body.classList.contains("dark");
      }
    } catch { /* cross-origin */ }
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  };

  const countSections = (text) => {
    const sections = state.boot?.sections || [];
    return sections.filter((name) => {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return new RegExp(`^[ \\t]*(?:#+[ \\t]*)?${escaped}[ \\t]*:?`, "im").test(text || "");
    }).length;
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

  const renderReadinessRail = () => {
    const proj = state.project;
    if (!proj) return;
    const hasPortrait = Boolean(proj.portrait);
    const hasAudio = Boolean(proj.audio);
    const segs = proj.prompt_timeline || [];
    const filledSegs = segs.filter((s) => (s.prompt || "").trim().length > 0).length;
    const hasPrompts = segs.length > 0 && filledSegs === segs.length;
    const steps = [
      {num: "1", label: hasPortrait ? "Portrait Ready" : "Add Portrait", done: hasPortrait, target: "card-portrait"},
      {num: "2", label: hasAudio ? `Audio · ${Number(proj.audio_duration || proj.duration || 0).toFixed(1)}s` : "Add Driving Audio", done: hasAudio, target: "card-audio"},
      {num: "3", label: `${segs.length} Beat${segs.length === 1 ? "" : "s"} · ${(proj.reference_timeline || []).length} Ref Swap${(proj.reference_timeline || []).length === 1 ? "" : "s"}`, done: hasPrompts, target: "card-prompts"},
      {num: "4", label: hasPortrait && hasAudio && hasPrompts ? "Ready to Render" : "Render Avatar", done: false, target: "generate-btn"},
    ];
    const firstPending = steps.findIndex((s) => !s.done);
    const container = $("avatar-steps");
    if (container) {
      container.replaceChildren(...steps.map((s, idx) => h("button", {
        type: "button",
        className: `avatar-step${s.done ? " done" : idx === firstPending ? " now" : ""}`,
        onclick: () => $(s.target)?.scrollIntoView({behavior: "smooth", block: "center"}),
      },
        h("span", {className: "avatar-step-num mono"}, s.num),
        h("span", {}, s.label))));
    }
    const v = $("variant").value;
    const item = (state.boot?.variants || []).find((x) => x.id === v);
    const pill = $("avatar-gpu-pill");
    if (pill && item) {
      pill.className = item.recommended ? "pill good" : "pill warn";
      pill.textContent = v === "pro"
        ? (item.recommended ? "Pro MoE · GPU Ready" : "Pro MoE · H200/B200/B300 recommended")
        : "Mini · Default Single-GPU";
      pill.title = item.note || "";
    }
  };

  const renderUnifiedTimeline = () => {
    const proj = state.project;
    const root = $("unified-timeline");
    if (!proj || !root) return;
    const duration = Math.max(1, Number($("duration").value) || Number(proj.duration) || 10);
    const segs = proj.prompt_timeline || [];
    const refs = [...(proj.reference_timeline || [])].sort((a, b) => Number(a.start || 0) - Number(b.start || 0));
    if ($("unified-summary")) {
      $("unified-summary").textContent = `${segs.length} beat${segs.length === 1 ? "" : "s"} · ${refs.length} ref swap${refs.length === 1 ? "" : "s"} · ${duration.toFixed(1)}s`;
    }
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((frac) => `${(duration * frac).toFixed(1)}s`);
    const totalSections = (state.boot?.sections || []).length || 7;
    const takes = proj.takes || [];
    const activeTake = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    const activeCkpts = new Set((activeTake?.kv_checkpoints || []).map((c) => Number(c.segment_index)));
    const beatNodes = segs.map((seg, idx) => {
      const range = seg.time_range || [0, duration];
      const found = countSections(seg.prompt);
      const kvReady = Boolean(idx > 0 && activeTake?.draft_latent && activeCkpts.has(idx));
      const activeImgs = activeRefsAt(Number(range[0] || 0));
      const refLabel = activeImgs.length
        ? activeImgs.map((_, i) => `<Image${i + 1}>`).join(" ")
        : "Portrait only";
      return h("button", {
        type: "button",
        className: `ut-beat${state.focusedSegment === idx ? " active" : ""}`,
        onclick: () => {
          state.focusedSegment = idx;
          renderUnifiedTimeline();
          renderPromptTimeline();
          document.getElementById(`avatar-seg-${idx}`)?.scrollIntoView({behavior: "smooth", block: "nearest"});
        },
      },
        h("div", {className: "row between", style: "width:100%"},
          h("span", {className: "mono small", style: "font-weight:700"}, `${Number(range[0] || 0).toFixed(1)}–${Number(range[1] || duration).toFixed(1)}s`),
          h("span", {className: `pill ${kvReady ? "good" : (found === totalSections ? "good" : "warn")}`}, kvReady ? `KV ready · ${found}/${totalSections}` : `${found}/${totalSections}`)),
        h("strong", {className: "small"}, `Beat ${idx + 1}`),
        h("span", {className: "small muted"}, refLabel));
    });
    const refNodes = refs.length
      ? refs.map((ev) => {
        const imgs = ev.images || [];
        return h("div", {className: `ut-ref${imgs.length ? " has-refs" : ""}`},
          h("div", {className: "row between"},
            h("span", {className: "mono small", style: "font-weight:700"}, `@ ${Number(ev.start || 0).toFixed(1)}s`),
            h("span", {className: `pill ${imgs.length ? "good" : ""}`}, imgs.length ? `${imgs.length} ref${imgs.length === 1 ? "" : "s"}` : "Clear")),
          h("span", {className: "small muted"}, imgs.length ? imgs.map((_, i) => `<Image${i + 1}>`).join(" · ") : "Clears active references"));
      })
      : [h("p", {className: "small muted", style: "margin:0"}, "No mid-clip reference swaps scheduled — portrait identity drives the full clip.")];
    root.replaceChildren(
      h("div", {className: "ut-ruler mono", "aria-hidden": "true"}, ...ticks.map((t) => h("span", {}, t))),
      h("span", {className: "ut-track-label"}, "Performance Beats (3–5 s)"),
      h("div", {className: "ut-strip"}, ...beatNodes),
      h("span", {className: "ut-track-label"}, "Reference Swaps (<Image1>–<Image3>)"),
      h("div", {className: "ut-strip"}, ...refNodes),
    );
  };

  const renderVariantNote = () => {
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
    if (hasPortrait) $("portrait-preview").src = fileUrl(proj.portrait);

    const hasAudio = Boolean(proj.audio);
    $("audio-player").hidden = !hasAudio;
    if (hasAudio) {
      $("audio-player").src = fileUrl(proj.audio);
      const durText = proj.audio_duration ? ` · ${Number(proj.audio_duration).toFixed(1)} s detected` : "";
      $("audio-meta").textContent = `${proj.source_label || "Driving audio ready"}${durText}`;
    } else {
      $("audio-meta").textContent = "No driving audio selected yet. Accepts WAV, MP3, FLAC, or handoffs from Soundstage, Podcast, and Song.";
    }
    $("isolate-vocals").checked = Boolean(proj.isolate_vocals);

    const takes = proj.takes || [];
    const active = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    $("result-video").hidden = !active;
    $("result-empty").hidden = Boolean(active);
    $("take-actions").hidden = !active;
    if (active && $("result-video").dataset.videoPath !== active.video) {
      $("result-video").dataset.videoPath = active.video;
      $("result-video").src = fileUrl(active.video);
    } else if (!active) {
      delete $("result-video").dataset.videoPath;
    }
    const activeCanRefine = Boolean(active && active.draft && active.draft_latent);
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

    $("takes-list").replaceChildren(...takes.map((t, idx) => {
      const canRefine = Boolean(t.draft && t.draft_latent);
      const ckptCount = (t.kv_checkpoints || []).length;
      const badge = t.draft
        ? h("span", {className: "pill warn"}, "Draft 1×")
        : h("span", {className: "pill good"}, t.refined_from ? "Refined 2× HD" : "2× HD");
      const label = `Take ${takes.length - idx} · ${t.variant} · ${t.resolution} · ${Number(t.duration).toFixed(1)}s${t.partial_label ? ` · ${t.partial_label}` : ""}`;
      return h("div", {
        className: `take-row${active && t.id === active.id ? " active" : ""}`,
      },
        h("div", {className: "row tight"},
          badge,
          ckptCount ? h("span", {className: "pill", title: "Saved beat KV checkpoints available for seamless mid-clip partial regeneration"}, `${ckptCount} KV`) : null,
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
              renderMedia();
              renderPromptTimeline();
            },
          }, active && t.id === active.id ? "Playing" : "Play")));
    }));
  };

  const renderRefTimeline = () => {
    const proj = state.project;
    if (!proj) return;
    const events = proj.reference_timeline || [];
    const maxRefs = state.boot?.max_active_references || 3;
    if (!events.length) {
      $("ref-timeline").replaceChildren(h("p", {className: "small muted"},
        "No reference image events scheduled (pure I2V from the initial portrait). Click + Add timestamp to introduce props, garments, or backgrounds."));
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

  const renderPromptTimeline = () => {
    const proj = state.project;
    if (!proj) return;
    const segments = proj.prompt_timeline || [];
    const sections = state.boot?.sections || [];
    const total = sections.length || 7;
    const takes = proj.takes || [];
    const activeTake = takes.find((t) => t.id === proj.active_take) || takes[0] || null;
    const activeCkpts = new Set((activeTake?.kv_checkpoints || []).map((c) => Number(c.segment_index)));
    $("prompt-timeline").replaceChildren(...segments.map((seg, idx) => {
      const range = seg.time_range || [0, proj.duration || 10];
      const found = countSections(seg.prompt);
      const activeImgs = activeRefsAt(Number(range[0] || 0));
      const activeRefText = activeImgs.length
        ? `Active refs: ${activeImgs.map((_, i) => `<Image${i + 1}>`).join(", ")}`
        : "No extra refs active (portrait only)";
      const canResumeHere = Boolean(idx > 0 && gpu() && activeTake && activeTake.draft_latent && activeCkpts.has(idx));
      const sectionPills = sections.map((name) => {
        const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        const ok = new RegExp(`^[ \\t]*(?:#+[ \\t]*)?${escaped}[ \\t]*:?`, "im").test(seg.prompt || "");
        return h("span", {className: `sec-pill${ok ? " ok" : ""}`}, name.split(" ")[0]);
      });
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
            h("strong", {className: "small"}, `Segment ${idx + 1}`),
            h("input", {
              className: "field tight mono num", type: "number", min: "0", step: "0.5",
              value: String(range[0]), "aria-label": `Segment ${idx + 1} start`,
              onchange: (e) => {
                seg.time_range = [Math.max(0, Number(e.target.value) || 0), range[1]];
                renderUnifiedTimeline();
              },
            }),
            h("span", {className: "small muted"}, "to"),
            h("input", {
              className: "field tight mono num", type: "number", min: "0.5", step: "0.5",
              value: String(range[1]), "aria-label": `Segment ${idx + 1} end`,
              onchange: (e) => {
                seg.time_range = [range[0], Math.max(range[0] + 0.5, Number(e.target.value) || 1)];
                renderUnifiedTimeline();
              },
            }),
            h("span", {className: "small muted"}, "s")),
          h("div", {className: "row tight"},
            h("span", {className: "small muted"}, activeRefText),
            h("span", {className: `pill ${found === total ? "good" : "warn"}`}, `${found}/${total} sections`),
            segments.length > 1 ? h("button", {
              type: "button", className: "btn compact quiet danger-text",
              onclick: () => { segments.splice(idx, 1); renderPromptTimeline(); renderUnifiedTimeline(); renderReadinessRail(); },
            }, "Remove") : null)),
        gpu() ? h("div", {className: "beat-iterate-bar"},
          h("span", {className: "small muted"}, canResumeHere
            ? `KV checkpoint ready at ${Number(range[0] || 0).toFixed(1)}s — resumes seamlessly (skips Beats 1–${idx}).`
            : (idx > 0
              ? "Prototype this beat alone at 1×, or enable Beat KV checkpoints to resume from here."
              : "Prototype this opening beat alone at 1× before rendering the full timeline.")),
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
        sectionPills.length ? h("div", {className: "sec-pills"}, ...sectionPills) : null,
        h("textarea", {
          className: "field mono", rows: 6, value: seg.prompt || "",
          placeholder: "# Multimodal Input Description\nNone\n# Visual Style\n...\n# Static Description\n<Subject1>: ...\n<Scene1>: ...\n# Retention Analysis\nNone\n# Shot Overview\n...\n# Dynamic Description\nAt 0.0-5.0 seconds, ...\n# Frame Overlays\nClean frame without overlays.",
          oninput: (e) => {
            seg.prompt = e.target.value;
            renderReadinessRail();
          },
          onchange: () => { renderUnifiedTimeline(); renderPromptTimeline(); },
        }));
    }));
  };

  const renderRun = () => {
    const active = running();
    const isDraft = Boolean($("draft-mode")?.checked);
    $("interrupt-btn").hidden = !active;
    $("generate-btn").disabled = !gpu() || active;
    $("generate-btn").textContent = !gpu()
      ? "Render in Studio"
      : active
        ? (state.run?.kind === "refine" ? "Refining to 2× HD…" : "Generating…")
        : (isDraft ? "Draft Avatar (1×)" : "Generate Avatar");
    const status = state.run?.status || "";
    $("run-status").hidden = !status;
    $("run-status").textContent = status;
    renderMedia();
  };

  const renderCache = (stats) => {
    const btn = $("clear-cache");
    if (!btn) return;
    const files = Number(stats?.files || 0);
    const mb = Number(stats?.mb || 0);
    btn.hidden = files <= 0;
    btn.textContent = `Clear cache (${mb.toFixed(1)} MB)`;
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

  const renderProject = () => {
    const proj = state.project;
    if (!proj) return;
    renderProjectSelect();
    $("variant").value = proj.variant || state.boot.default_variant;
    $("resolution").value = proj.resolution || state.boot.default_resolution;
    $("duration").value = String(proj.duration || state.boot.default_duration);
    $("seed").value = String(proj.seed ?? 42);
    if ($("draft-mode")) $("draft-mode").checked = Boolean(proj.draft);
    if ($("save-checkpoints")) $("save-checkpoints").checked = Boolean(proj.save_checkpoints);
    $("direction-brief").value = proj.direction_brief || "";
    renderVariantNote();
    renderMedia();
    renderRefTimeline();
    renderPromptTimeline();
    renderUnifiedTimeline();
    renderReadinessRail();
    renderRun();
  };

  const collectProjectPayload = () => ({
    ...state.project,
    variant: $("variant").value,
    resolution: $("resolution").value,
    duration: Number($("duration").value) || state.boot.default_duration,
    seed: Math.max(0, Math.round(Number($("seed").value) || 0)),
    isolate_vocals: $("isolate-vocals").checked,
    draft: Boolean($("draft-mode")?.checked),
    save_checkpoints: Boolean($("save-checkpoints")?.checked),
    direction_brief: $("direction-brief").value,
  });

  const saveCurrent = async ({quiet = false} = {}) => {
    if (!state.project) return null;
    const data = await post("/projects", collectProjectPayload());
    state.project = data.project;
    state.projects = data.projects;
    renderProjectSelect();
    if (!quiet) toast("Avatar project saved.");
    return state.project;
  };

  const openLibrary = safely(async (kind, refEventIndex = null) => {
    const dialog = $("library-dialog");
    const grid = h("div", {className: "lib-grid"});
    const search = async (q = "") => {
      const apiKind = kind === "audio" ? "audio" : "image";
      const {items} = await request("GET", `/library?kind=${apiKind}&limit=48&query=${encodeURIComponent(q)}`);
      grid.replaceChildren(...(items || []).map((item) => h("button", {
        type: "button", className: "lib-item",
        onclick: safely(async () => {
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
        if (state.project) {
          const refreshed = await request("GET", `/projects/${state.project.id}`);
          state.project = refreshed.project;
          renderProject();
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
          state.project = data.incoming_project;
          if (data.projects) state.projects = data.projects;
          renderProject();
          toast(`Loaded "${state.project.name}" into Avatar Studio.`);
        }
      } catch { /* ignore transient */ }
    }, 3000);
  };

  const bind = () => {
    $("project-select").addEventListener("change", safely(async (e) => {
      const data = await request("GET", `/projects/${e.target.value}`);
      state.project = data.project;
      renderProject();
    }));
    $("new-project").addEventListener("click", safely(async () => {
      const name = prompt("New Avatar project name:", "Untitled Avatar");
      if (!name) return;
      const data = await post("/projects", {name});
      state.project = data.project;
      state.projects = data.projects;
      renderProject();
    }));
    $("rename-project").addEventListener("click", safely(async () => {
      if (!state.project) return;
      const name = prompt("Rename Avatar project:", state.project.name);
      if (!name) return;
      const data = await request("PATCH", `/projects/${state.project.id}`, {name});
      state.project = data.project;
      state.projects = data.projects;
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
      renderProject();
    }));
    $("save-project").addEventListener("click", safely(() => saveCurrent()));
    $("variant").addEventListener("change", renderVariantNote);

    $("upload-portrait").addEventListener("click", () => $("portrait-input").click());
    $("upload-audio").addEventListener("click", () => $("audio-input").click());
    $("library-portrait").addEventListener("click", () => openLibrary("portrait"));
    $("library-audio").addEventListener("click", () => openLibrary("audio"));

    const handleUpload = (kind) => safely(async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file || !state.project) return;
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
        }
        state.pendingRefEvent = null;
      } else {
        state.project = data.project;
        renderProject();
      }
    });
    $("portrait-input").addEventListener("change", handleUpload("portrait"));
    $("audio-input").addEventListener("change", handleUpload("audio"));
    $("ref-input").addEventListener("change", handleUpload("reference"));

    $("add-ref-event").addEventListener("click", () => {
      const events = state.project.reference_timeline || [];
      const nextStart = events.length ? Number(events[events.length - 1].start || 0) + 3.0 : 0.0;
      events.push({start: nextStart, images: []});
      state.project.reference_timeline = events;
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
      renderProject();
      toast(`Planned ${data.segments.length} balanced 3–5 s segment(s).`);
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
    });
    $("clear-cache")?.addEventListener("click", safely(async () => {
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

  const boot = async () => {
    applyTheme();
    try {
      new MutationObserver(applyTheme).observe(window.parent.document.body, {attributes: true, attributeFilter: ["class"]});
    } catch { /* standalone */ }

    const data = await request("GET", "/boot");
    state.boot = data;
    state.projects = data.projects || [];
    state.run = data.run;
    $("workshop-pill").hidden = gpu();
    $("library-portrait").hidden = !data.has_library;
    $("library-audio").hidden = !data.has_library;
    $("attribution-badge").textContent = data.attribution || "Powered by Vidu S3";
    $("license-note").textContent = data.license || "";
    $("variant").replaceChildren(...(data.variants || []).map((v) => h("option", {value: v.id}, v.label)));
    $("resolution").replaceChildren(...(data.resolutions || []).map((r) => h("option", {value: r.id}, r.label)));
    renderCache(data.cache);

    const renderLlm = (llm) => {
      $("avatar-llm-banner").replaceChildren(activeLlmBanner(llm, {
        note: "Writes 7-section chronological Avatar JSON timelines.",
        onFallback: toast,
      }));
    };
    renderLlm(data.global_llm);
    watchGlobalLlm(renderLlm);

    const urlProject = new URLSearchParams(window.location.search).get("project");
    if (data.incoming_project) {
      state.project = data.incoming_project;
    } else if (urlProject && state.projects.some((p) => p.id === urlProject)) {
      const opened = await request("GET", `/projects/${urlProject}`);
      state.project = opened.project;
    } else if (state.projects.length) {
      const opened = await request("GET", `/projects/${state.projects[0].id}`);
      state.project = opened.project;
    } else {
      const created = await post("/projects", {name: "Untitled Avatar"});
      state.project = created.project;
      state.projects = created.projects;
    }
    bind();
    renderProject();
    if (state.run?.active) pollRun();
    startPulse();
  };

  boot().catch((err) => toast(err.message || "Could not open Avatar Studio.", true));
})();
