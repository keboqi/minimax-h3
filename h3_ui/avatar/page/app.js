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

  const renderVariantNote = () => {
    const v = $("variant").value;
    const item = (state.boot?.variants || []).find((x) => x.id === v);
    $("variant-note").textContent = item ? item.note : "";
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
    if (active) $("result-video").src = fileUrl(active.video);
    $("send-remake").hidden = !state.boot?.has_remake;
    $("send-storyboard").hidden = !(state.boot?.storyboards?.length);

    $("takes-list").replaceChildren(...takes.map((t, idx) => h("div", {
      className: `take-row${active && t.id === active.id ? " active" : ""}`,
    },
      h("span", {className: "small mono"}, `Take ${takes.length - idx} · ${t.variant} · ${t.resolution} · ${Number(t.duration).toFixed(1)}s`),
      h("button", {
        type: "button",
        className: "btn compact quiet",
        onclick: () => {
          proj.active_take = t.id;
          renderMedia();
        },
      }, active && t.id === active.id ? "Playing" : "Play"))));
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
              onchange: (e) => { ev.start = Math.max(0, Number(e.target.value) || 0); },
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
              onclick: () => { events.splice(idx, 1); renderRefTimeline(); },
            }, "Remove"))),
        imgs.length ? h("div", {className: "ref-thumbs"}, ...imgs.map((path, imgIdx) =>
          h("div", {className: "ref-thumb"},
            h("img", {src: fileUrl(path), alt: `Image ${imgIdx + 1}`}),
            h("span", {className: "tag mono"}, `<Image${imgIdx + 1}>`),
            h("button", {
              type: "button", className: "rm", "aria-label": `Remove Image ${imgIdx + 1}`,
              onclick: () => { imgs.splice(imgIdx, 1); renderRefTimeline(); },
            }, "×")))) : null);
    }));
  };

  const renderPromptTimeline = () => {
    const proj = state.project;
    if (!proj) return;
    const segments = proj.prompt_timeline || [];
    $("prompt-timeline").replaceChildren(...segments.map((seg, idx) => {
      const range = seg.time_range || [0, proj.duration || 10];
      const found = countSections(seg.prompt);
      const total = (state.boot?.sections || []).length || 7;
      return h("div", {className: "seg-card"},
        h("div", {className: "row between"},
          h("div", {className: "row tight"},
            h("strong", {className: "small"}, `Segment ${idx + 1}`),
            h("input", {
              className: "field tight mono num", type: "number", min: "0", step: "0.5",
              value: String(range[0]), "aria-label": `Segment ${idx + 1} start`,
              onchange: (e) => { seg.time_range = [Math.max(0, Number(e.target.value) || 0), range[1]]; },
            }),
            h("span", {className: "small muted"}, "to"),
            h("input", {
              className: "field tight mono num", type: "number", min: "0.5", step: "0.5",
              value: String(range[1]), "aria-label": `Segment ${idx + 1} end`,
              onchange: (e) => { seg.time_range = [range[0], Math.max(range[0] + 0.5, Number(e.target.value) || 1)]; },
            }),
            h("span", {className: "small muted"}, "s")),
          h("div", {className: "row tight"},
            h("span", {className: `pill ${found === total ? "good" : "warn"}`}, `${found}/${total} sections`),
            segments.length > 1 ? h("button", {
              type: "button", className: "btn compact quiet danger-text",
              onclick: () => { segments.splice(idx, 1); renderPromptTimeline(); },
            }, "Remove") : null)),
        h("textarea", {
          className: "field mono", rows: 6, value: seg.prompt || "",
          placeholder: "# Multimodal Input Description\nNone\n# Visual Style\n...\n# Static Description\n<Subject1>: ...\n<Scene1>: ...\n# Retention Analysis\nNone\n# Shot Overview\n...\n# Dynamic Description\nAt 0.0-5.0 seconds, ...\n# Frame Overlays\nClean frame without overlays.",
          oninput: (e) => { seg.prompt = e.target.value; },
        }));
    }));
  };

  const renderRun = () => {
    const active = running();
    $("interrupt-btn").hidden = !active;
    $("generate-btn").disabled = !gpu() || active;
    $("generate-btn").textContent = !gpu() ? "Render in Studio" : active ? "Generating…" : "Generate Avatar";
    const status = state.run?.status || "";
    $("run-status").hidden = !status;
    $("run-status").textContent = status;
  };

  const renderProject = () => {
    const proj = state.project;
    if (!proj) return;
    renderProjectSelect();
    $("variant").value = proj.variant || state.boot.default_variant;
    $("resolution").value = proj.resolution || state.boot.default_resolution;
    $("duration").value = String(proj.duration || state.boot.default_duration);
    $("seed").value = String(proj.seed ?? 42);
    $("direction-brief").value = proj.direction_brief || "";
    renderVariantNote();
    renderMedia();
    renderRefTimeline();
    renderPromptTimeline();
    renderRun();
  };

  const collectProjectPayload = () => ({
    ...state.project,
    variant: $("variant").value,
    resolution: $("resolution").value,
    duration: Number($("duration").value) || state.boot.default_duration,
    seed: Math.max(0, Math.round(Number($("seed").value) || 0)),
    isolate_vocals: $("isolate-vocals").checked,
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
    });

    $("add-segment").addEventListener("click", () => {
      const segs = state.project.prompt_timeline || [];
      const prevEnd = segs.length ? Number(segs[segs.length - 1].time_range?.[1] || 0) : 0;
      segs.push({time_range: [prevEnd, prevEnd + 4.0], prompt: ""});
      state.project.prompt_timeline = segs;
      renderPromptTimeline();
    });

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

    const renderLlm = (llm) => {
      $("avatar-llm-banner").replaceChildren(activeLlmBanner(llm, {
        note: "Writes 7-section chronological Avatar JSON timelines.",
        onFallback: toast,
      }));
    };
    renderLlm(data.global_llm);
    watchGlobalLlm(renderLlm);

    if (data.incoming_project) {
      state.project = data.incoming_project;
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
