/**
 * HyperFrame Motion Studio dialog & Media Library Video Picker dialog for Soundstage.
 */

export function createMotionStudio({
  state,
  $,
  h,
  API,
  api,
  named,
  clock,
  editShot,
  videoCall,
  setH3Backend,
  saveVideo,
  writerService,
  toast,
  onUpdated,
}) {
  let activeShotIndex = 0;
  let activeTab = "video";
  let previewMode = "authoring"; // "authoring" | "runtime"
  let safeBandOverlay = false;
  let studioTime = 0;
  let playing = false;
  let rafId = 0;
  let lastTick = 0;
  let sourceState = {loading: false, html: "", revisions: [], warnings: [], shotId: ""};
  let aiBusy = false;
  let lastSyncedSignature = "";

  const isHyperframeRunning = () => aiBusy || Boolean(state.videoRun?.active && state.videoRun?.kind === "hyperframe");
  const rowSignature = (row) => (row
    ? `${row.shot_id || ""}|${row.mode || ""}|${row.hyperframe?.revision || 0}|${row.hyperframe?.content_hash || ""}|${row.video?.media_file || ""}|${row.video?.state || ""}|${row.model3d?.media_file || ""}|${row.model3d?.state || ""}`
    : "");

  const currentRow = () => state.project?.video?.plan?.rows?.[activeShotIndex] || null;
  const templates = () => state.boot?.video?.hyperframe_templates || [];
  const presets = () => state.boot?.video?.video_layout_presets || [
    {id: "full", label: "Full frame", x: 0, y: 0, w: 100, h: 100, radius: 0, fit: "cover"},
    {id: "split", label: "Split right", x: 50, y: 10, w: 46, h: 54, radius: 14, fit: "cover"},
    {id: "pip", label: "Corner PiP", x: 66, y: 32, w: 30, h: 32, radius: 14, fit: "cover"},
    {id: "inset", label: "Upper inset", x: 54, y: 10, w: 40, h: 34, radius: 14, fit: "cover"},
  ];
  const model3dMotionPresets = () => state.boot?.video?.model3d_motion_presets || [
    {id: "turntable", label: "360° Turntable"},
    {id: "hero_arc", label: "Hero Orbit Arc"},
    {id: "float_inspect", label: "Floating Inspect"},
    {id: "reveal_zoom", label: "Reveal Dolly Zoom"},
    {id: "static", label: "Static Pose"},
  ];
  const model3dLightingPresets = () => state.boot?.video?.model3d_lighting_presets || ["studio", "warm", "dramatic", "clay"];

  function shotDuration(row) {
    if (state.project?.video?.timing_pending) {
      return 6.0;
    }
    return Math.max(0.4, (Number(row?.end) || 4) - (Number(row?.start) || 0));
  }

  function stopPlayback() {
    playing = false;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    const iframe = $("ms-iframe");
    try {
      iframe?.contentWindow?.postMessage({type: "hf:pause"}, "*");
    } catch { /* ignore */ }
    const playBtn = $("ms-play");
    if (playBtn) playBtn.textContent = "Play";
  }

  function sendSeek(t, isPlaying = playing) {
    const row = currentRow();
    const dur = shotDuration(row);
    studioTime = Math.max(0, Math.min(dur, Number(t) || 0));
    const iframe = $("ms-iframe");
    try {
      const win = iframe?.contentWindow;
      if (win) {
        const tl = win.__timelines && Object.values(win.__timelines)[0];
        if (tl && typeof tl.seek === "function") tl.seek(studioTime, {playing: isPlaying, exact: false});
        else win.postMessage({type: "hf:seek", time: studioTime, playing: isPlaying, exact: false}, "*");
      }
    } catch { /* ignore */ }
    const slider = $("ms-scrubber");
    if (slider) slider.value = String(studioTime);
    const readout = $("ms-clock");
    if (readout) readout.textContent = `${studioTime.toFixed(2)}s / ${dur.toFixed(2)}s`;
  }

  function togglePlayback() {
    if (playing) {
      stopPlayback();
      return;
    }
    const row = currentRow();
    const dur = shotDuration(row);
    if (studioTime >= dur - 0.04) studioTime = 0;
    playing = true;
    lastTick = performance.now();
    const playBtn = $("ms-play");
    if (playBtn) playBtn.textContent = "Pause";
    const step = (now) => {
      if (!playing) return;
      const dt = Math.min(0.1, Math.max(0, (now - lastTick) / 1000));
      lastTick = now;
      studioTime += dt;
      if (studioTime >= dur) {
        sendSeek(dur, false);
        stopPlayback();
        return;
      }
      sendSeek(studioTime, true);
      rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
  }

  function applyPreviewMode(mode) {
    previewMode = mode;
    const iframe = $("ms-iframe");
    const row = currentRow();
    const hasVideo = Boolean(row?.video?.enabled && row.video.state === "ready" && row.video_url);
    const hasModel3d = Boolean(row?.model3d?.enabled && row.model3d.state === "ready" && row.model3d_url);
    try {
      iframe?.contentWindow?.postMessage({
        type: "hf:config",
        authoring: previewMode === "authoring",
        hasVideo,
        hasModel3d,
      }, "*");
    } catch { /* ignore */ }
    const badge = $("ms-preview-note");
    if (badge) {
      badge.textContent = previewMode === "authoring"
        ? "Authoring preview: planned video & 3D slots show dashed placement guides."
        : "Runtime / Export preview: unfilled video & 3D slots are hidden and layouts adapt.";
    }
    for (const btn of document.querySelectorAll("#ms-preview-toggle button")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.mode === previewMode));
    }
  }

  async function loadSource(row, rev = null) {
    if (!row) return;
    sourceState = {...sourceState, loading: true, shotId: row.shot_id};
    renderWorkbench();
    try {
      const q = rev ? `&rev=${encodeURIComponent(rev)}` : "";
      const data = await api(named(`/video/hyperframe/source?shot_id=${encodeURIComponent(row.shot_id)}${q}`));
      if (currentRow()?.shot_id !== row.shot_id) return;
      sourceState = {
        loading: false,
        html: data.html || "",
        revisions: data.revisions || [],
        warnings: data.warnings || [],
        shotId: row.shot_id,
      };
    } catch (error) {
      sourceState = {loading: false, html: "", revisions: [], warnings: [error.message], shotId: row.shot_id};
    }
    renderWorkbench();
  }

  function iframeSrcFor(row) {
    if (!row?.hyperframe_url) return "";
    const sep = row.hyperframe_url.includes("?") ? "&" : "?";
    return `${row.hyperframe_url}${sep}authoring=${previewMode === "authoring" ? "1" : "0"}&_t=${Date.now()}`;
  }

  function reloadIframe() {
    const row = currentRow();
    const iframe = $("ms-iframe");
    if (!iframe || !row) return;
    const url = iframeSrcFor(row);
    iframe.onload = () => {
      applyPreviewMode(previewMode);
      sendSeek(studioTime, false);
    };
    iframe.src = url;
  }

  async function saveVideoSlotPatch(patch) {
    const row = currentRow();
    if (!row) return;
    await editShot({index: row.index, video: patch});
    renderStudio();
    onUpdated?.();
  }

  async function uploadLocalVideo(index, file) {
    if (!file) return;
    try {
      const form = new FormData();
      form.append("index", String(index));
      form.append("file", file);
      const response = await fetch(`${API}${named("/project/video/slot-video/upload")}`, {
        method: "POST",
        credentials: "same-origin",
        body: form,
      });
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || data.detail || "Video upload failed.");
      if (data.video) state.project.video = data.video;
      if (data.message) toast(data.message);
      onUpdated?.();
      if ($("motion-studio-dialog")?.open) renderStudio();
    } catch (error) {
      toast(error.message);
    }
  }

  async function generateShotVideo(index) {
    const enhance = state.project?.video?.enhance_video_prompt !== false;
    const writer = typeof writerService === "function" ? writerService() : {};
    await videoCall("/project/video/slot-video/generate", {
      index,
      enhance_prompt: enhance,
      ...writer,
    });
    onUpdated?.();
  }

  function renderVideoTab(row) {
    const dur = shotDuration(row);
    const v = row.video;
    const enabled = Boolean(v?.enabled);
    const ready = Boolean(enabled && v.state === "ready" && row.video_url);
    const rect = v?.rect || {preset: "split", x: 50, y: 8, w: 46, h: 84, radius: 14, fit: "cover"};
    const win = v?.window || {start: 0, end: dur, trim_start: 0, muted: true};
    const fileInput = h("input", {
      type: "file",
      accept: "video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov",
      hidden: true,
      onchange: (e) => {
        const f = e.target.files?.[0];
        if (f) uploadLocalVideo(row.index, f);
        e.target.value = "";
      },
    });
    return h("div", {class: "ms-tab-body"},
      fileInput,
      h("div", {class: "ms-card"},
        h("div", {class: "ms-row-between"},
          h("label", {class: "check"},
            h("input", {
              type: "checkbox",
              checked: enabled,
              onchange: (e) => {
                if (e.target.checked) {
                  saveVideoSlotPatch({
                    enabled: true,
                    state: ready ? "ready" : "planned",
                    description: v?.description || row.beat || "",
                    rect,
                    window: {start: 0, end: dur, trim_start: 0, muted: true},
                  });
                } else {
                  saveVideoSlotPatch({enabled: false});
                }
              },
            }),
            h("strong", {}, "Enable optional video slot")),
          enabled ? h("span", {class: `shot-pill ${ready ? "is-video-ready" : "is-video-planned"}`},
            ready ? "Ready · Attached" : "Planned · Hidden at runtime") : null),
        !enabled
          ? h("p", {class: "muted small"}, "Turn this on to pre-plan a video clip (description, placement, time window) or attach one from Media.")
          : [
              (() => {
                const hb = state.project?.video?.h3_backend;
                if (!hb) return null;
                const choices = hb.choices || [
                  {label: "Auto", value: "auto"},
                  {label: "Tela", value: "tela"},
                  {label: "ComfyUI", value: "comfyui"},
                ];
                const pillText = hb.blocked
                  ? "⚠ Tela blocked"
                  : hb.active_backend === "tela"
                    ? "⚡ Tela C++"
                    : "🧩 ComfyUI";
                return h("div", {class: "ss-h3-backend-box"},
                  h("div", {class: "ss-h3-backend-head"},
                    h("span", {class: `shot-pill ${hb.blocked ? "is-warn" : hb.active_backend === "tela" ? "is-video-ready" : ""}`}, pillText),
                    setH3Backend ? h("div", {class: "seg", role: "group", "aria-label": "MiniMax H3 execution backend"},
                      choices.map((opt) => h("button", {
                        type: "button",
                        "aria-pressed": String((hb.mode || "auto") === opt.value),
                        onclick: async () => {
                          if ((hb.mode || "auto") === opt.value) return;
                          await setH3Backend(opt.value);
                          renderStudio();
                        },
                      }, opt.label))) : null),
                  h("span", {class: "muted small"}, hb.reason || hb.headline || ""));
              })(),
              h("div", {class: `ms-slot-banner ${ready ? "is-ready" : "is-planned"}`},
                h("div", {},
                  h("strong", {}, ready ? `Clip attached: ${v.media_file}` : "Pre-planned placeholder (no file yet)"),
                  h("p", {class: "muted small"}, ready
                    ? `Source: ${v.source || "media"}${v.backend === "tela" ? " (⚡ Tela)" : v.backend === "comfyui" ? " (🧩 ComfyUI)" : ""} · Plays natively inside this HyperFrame during ${Number(win.start).toFixed(1)}s–${Number(win.end ?? dur).toFixed(1)}s.`
                    : "Plays and exports cleanly with this slot hidden until you generate, select from Media, or upload a clip.")),
                h("div", {class: "ms-btn-row"},
                  h("button", {
                    type: "button", class: "btn btn-small btn-primary",
                    disabled: !state.boot?.gpu || Boolean(state.project?.video?.h3_backend?.blocked),
                    title: !state.boot?.gpu
                      ? "Video generation needs Studio GPU"
                      : state.project?.video?.h3_backend?.blocked
                        ? state.project.video.h3_backend.reason
                        : `Generate this planned video clip on ${state.project?.video?.h3_backend?.active_backend === "tela" ? "⚡ Tela" : "🧩 ComfyUI"}`,
                    onclick: () => generateShotVideo(row.index),
                  }, ready ? "Regenerate" : "Generate now"),
                  h("button", {
                    type: "button", class: "btn btn-small",
                    onclick: () => openMediaVideoPicker(row.index),
                  }, "Select from Media"),
                  h("button", {
                    type: "button", class: "btn btn-small",
                    onclick: () => fileInput.click(),
                  }, "Upload"),
                  ready ? h("button", {
                    type: "button", class: "btn btn-small",
                    onclick: () => saveVideoSlotPatch({state: "planned", media_file: "", origin: ""}),
                  }, "Unassign") : null)),
              h("label", {class: "ms-field"},
                h("span", {class: "small muted"}, "Video description / generation brief"),
                h("textarea", {
                  rows: 2,
                  value: v.description || "",
                  placeholder: "Describe what the optional video clip should show…",
                  onchange: (e) => saveVideoSlotPatch({description: e.target.value}),
                })),
              h("div", {class: "ms-field"},
                h("label", {class: "check"},
                  h("input", {
                    type: "checkbox",
                    checked: v.match_style !== false,
                    onchange: (e) => saveVideoSlotPatch({match_style: e.target.checked}),
                  }),
                  `Match project image style (${state.project?.video?.preset || "current"})`),
                h("span", {class: "muted small"}, "Uncheck for archival, screen, or contrasting footage that should ignore the project's illustration style."),
                h("label", {class: "check"},
                  h("input", {
                    type: "checkbox",
                    checked: state.project?.video?.enhance_video_prompt !== false,
                    onchange: (e) => {
                      if (state.project?.video) state.project.video.enhance_video_prompt = e.target.checked;
                      saveVideo?.({video_enhance_prompt: e.target.checked});
                    },
                  }),
                  "Enhance prompt before generating (MiniMax H3 writer)")),
              h("div", {class: "ms-field"},
                h("span", {class: "small muted"}, "Screen placement & size"),
                h("div", {class: "ms-preset-row"},
                  presets().map((p) => h("button", {
                    type: "button",
                    class: "btn btn-small",
                    "aria-pressed": String(rect.preset === p.id),
                    onclick: () => saveVideoSlotPatch({
                      rect: {preset: p.id, x: p.x, y: p.y, w: p.w, h: p.h, radius: p.radius, fit: p.fit},
                    }),
                  }, p.label))),
                h("div", {class: "ms-grid-4"},
                  [["X %", "x", 0, 95], ["Y %", "y", 0, 95], ["W %", "w", 10, 100], ["H %", "h", 10, 100]].map(([lbl, key, min, max]) =>
                    h("label", {class: "ms-num-field"},
                      h("span", {class: "small muted"}, lbl),
                      h("input", {
                        type: "number", min: String(min), max: String(max), step: "1",
                        value: String(Math.round(rect[key] ?? 0)),
                        onchange: (e) => saveVideoSlotPatch({rect: {...rect, preset: "custom", [key]: Number(e.target.value)}}),
                      })))),
                h("div", {class: "ms-grid-2"},
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Corner radius (px)"),
                    h("input", {
                      type: "number", min: "0", max: "48", step: "2",
                      value: String(rect.radius ?? 14),
                      onchange: (e) => saveVideoSlotPatch({rect: {...rect, radius: Number(e.target.value)}}),
                    })),
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Fit"),
                    h("select", {
                      value: rect.fit || "cover",
                      onchange: (e) => saveVideoSlotPatch({rect: {...rect, fit: e.target.value}}),
                    }, h("option", {value: "cover"}, "Fill (cover)"), h("option", {value: "contain"}, "Fit (contain)"))))),
              h("div", {class: "ms-field"},
                h("span", {class: "small muted"}, `In-shot time frame (shot length ${dur.toFixed(2)}s)`),
                h("div", {class: "ms-grid-3"},
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "In (s)"),
                    h("input", {
                      type: "number", min: "0", max: String(dur), step: "0.1",
                      value: String(Number(win.start ?? 0).toFixed(1)),
                      onchange: (e) => saveVideoSlotPatch({window: {...win, start: Number(e.target.value)}}),
                    })),
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Out (s)"),
                    h("input", {
                      type: "number", min: "0.2", max: String(dur), step: "0.1",
                      value: String(Number(win.end ?? dur).toFixed(1)),
                      onchange: (e) => saveVideoSlotPatch({window: {...win, end: Number(e.target.value)}}),
                    })),
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Trim start (s)"),
                    h("input", {
                      type: "number", min: "0", max: "600", step: "0.1",
                      value: String(Number(win.trim_start ?? 0).toFixed(1)),
                      onchange: (e) => saveVideoSlotPatch({window: {...win, trim_start: Number(e.target.value)}}),
                    }))),
                h("label", {class: "check small"},
                  h("input", {
                    type: "checkbox",
                    checked: win.muted !== false,
                    onchange: (e) => saveVideoSlotPatch({window: {...win, muted: e.target.checked}}),
                  }), "Mute video audio (keep Soundstage voice mix)")),
            ]));
  }

  function renderParamsTab(row) {
    const hf = row.hyperframe || {};
    const tplList = templates();
    const params = hf.params || {};
    return h("div", {class: "ms-tab-body"},
      h("div", {class: "ms-card"},
        h("label", {class: "ms-field"},
          h("span", {class: "small muted"}, "HyperFrame template"),
          h("select", {
            value: hf.template_id || "split_chart_video",
            onchange: async (e) => {
              const tpl = tplList.find((t) => t.id === e.target.value);
              if (!tpl) return;
              await editShot({
                index: row.index,
                hyperframe: {
                  template_id: tpl.id,
                  custom: false,
                  content_hash: "",
                  alpha: row.mode === "hybrid" ? true : tpl.alpha,
                  params: {...tpl.default_params},
                },
              });
              renderStudio();
              onUpdated?.();
            },
          }, tplList.map((t) => h("option", {value: t.id, selected: t.id === hf.template_id},
            `${t.name}${t.alpha ? " (Alpha)" : ""}`)))),
        hf.custom ? h("div", {class: "ms-slot-banner is-planned"},
          h("div", {},
            h("strong", {}, `Using custom HTML revision v${hf.revision || 1}`),
            h("p", {class: "muted small"}, "Editing template params resets custom HTML back to the selected template.")),
          h("button", {
            type: "button", class: "btn btn-small",
            onclick: async () => {
              await videoCall("/project/video/hyperframe/save", {
                index: row.index, shot_id: row.shot_id, reset_template: true, template_id: hf.template_id,
              });
              renderStudio();
              onUpdated?.();
            },
          }, "Reset to template")) : null,
        Object.entries(params).map(([key, val]) => {
          const isColor = typeof val === "string" && /^#[0-9a-fA-F]{3,8}$/.test(val.trim());
          return h("label", {class: "ms-field"},
            h("span", {class: "small muted"}, key.replace(/_/g, " ")),
            h("input", {
              type: isColor ? "color" : "text",
              value: String(val ?? ""),
              onchange: async (e) => {
                await editShot({
                  index: row.index,
                  hyperframe: {custom: false, content_hash: "", params: {[key]: e.target.value}},
                });
                renderStudio();
                onUpdated?.();
              },
            }));
        })));
  }

  function renderAiTab(row) {
    const hf = row.hyperframe || {};
    const briefInput = h("textarea", {
      id: "ms-ai-brief",
      rows: 5,
      value: hf.brief || row.beat || "",
      placeholder: "Describe the motion graphic layout, kinetic typography, data visualization, or animation change…",
    });
    const busy = isHyperframeRunning();
    const runAi = async (revise) => {
      if (isHyperframeRunning()) return;
      const brief = briefInput.value.trim();
      if (!brief) { toast("Describe what you want the HyperFrame to animate."); return; }
      aiBusy = true;
      renderWorkbench();
      try {
        const data = await videoCall("/project/video/hyperframe/generate", {
          index: row.index,
          shot_id: row.shot_id,
          brief,
          revise,
          mode: row.mode,
          writer: writerService(),
        });
        if (data && !data.video_run?.active) {
          await loadSource(currentRow());
          reloadIframe();
          onUpdated?.();
        }
      } finally {
        aiBusy = false;
        renderWorkbench();
      }
    };
    return h("div", {class: "ms-tab-body"},
      h("div", {class: "ms-card"},
        h("p", {class: "muted small"}, "Direct the global AI writer to author or revise an offline, seekable HyperFrame HTML/CSS/SVG composition for this shot."),
        h("label", {class: "ms-field"},
          h("span", {class: "small muted"}, "Animation direction"),
          briefInput),
        busy && state.videoRun?.kind === "hyperframe" && state.videoRun?.status
          ? h("p", {class: "muted small"}, state.videoRun.status)
          : null,
        h("div", {class: "ms-btn-row"},
          h("button", {
            type: "button", class: "btn btn-primary",
            disabled: busy,
            onclick: () => runAi(false),
          }, busy ? "Generating…" : "Generate HyperFrame"),
          h("button", {
            type: "button", class: "btn",
            disabled: busy,
            onclick: () => runAi(true),
          }, "Revise current"))));
  }

  function compareRevisions(row) {
    stopPlayback();
    const dialog = h("dialog", {class:"ss-dialog pt-revisions", "aria-label":"Compare HyperFrame revisions"});
    const slider = h("input",{type:"range",min:0,max:shotDuration(row),step:1/24,value:studioTime,"aria-label":"Compare at time"});
    const clock = h("output",{class:"num"});
    const seekBoth = () => {
      clock.textContent = Number(slider.value).toFixed(3) + " s";
      for (const frame of dialog.querySelectorAll("iframe")) {
        frame.contentWindow?.postMessage({type:"hf:seek",time:Number(slider.value),playing:false,exact:true},"*");
      }
    };
    const revisions = sourceState.revisions;
    const panes = ["A","B"].map((side,i) => {
      const frame = h("iframe",{sandbox:"allow-scripts",title:"Revision "+side,onload:seekBoth});
      const select = h("select",{"aria-label":"Revision "+side,onchange:()=>{
        const url = new URL(row.hyperframe_url,location.href);
        if (select.value) url.searchParams.set("rev",select.value);
        frame.src = url.href;
      }}, h("option",{value:""},"Current"), revisions.map(rev=>h("option",{value:rev.revision},"v"+rev.revision)));
      if(i)select.value=String((revisions.find(rev=>rev.revision!==row.hyperframe?.revision)||revisions[0]).revision);
      const pane = h("div",{},h("label",{class:"pt-row"},side,select),frame);
      if (row.image) frame.style.backgroundImage = "url("+JSON.stringify(row.image)+")";
      return pane;
    });
    slider.oninput=seekBoth;
    dialog.append(h("form",{method:"dialog"},h("strong",{},"Compare revisions · Shot "+(row.index+1)),h("button",{class:"btn btn-small"},"Close")),
      h("div",{class:"pt-panes"},panes),slider,clock);
    document.body.append(dialog);
    dialog.onclose=()=>dialog.remove();
    dialog.showModal();
    for(const select of dialog.querySelectorAll("select"))select.dispatchEvent(new Event("change"));
    seekBoth();
  }

  function renderSourceTab(row) {
    if (sourceState.loading && sourceState.shotId === row.shot_id) {
      return h("div", {class: "ms-tab-body"}, h("p", {class: "muted small"}, "Loading HyperFrame HTML source…"));
    }
    const editor = h("textarea", {
      id: "ms-source-code",
      class: "ms-code",
      rows: 16,
      spellcheck: false,
      value: sourceState.html || "",
    });
    return h("div", {class: "ms-tab-body"},
      h("div", {class: "ms-card"},
        sourceState.warnings?.length
          ? h("div", {class: "ms-slot-banner is-planned"},
              h("span", {class: "small"}, sourceState.warnings.join(" ")))
          : null,
        editor,
        h("div", {class: "ms-btn-row"},
          h("button", {
            type: "button", class: "btn btn-primary btn-small",
            onclick: async () => {
              const data = await videoCall("/project/video/hyperframe/save", {
                index: row.index,
                shot_id: row.shot_id,
                html: editor.value,
              });
              if (data) {
                await loadSource(currentRow());
                reloadIframe();
                onUpdated?.();
              }
            },
          }, "Validate & Save revision"),
          h("button", {
            type: "button", class: "btn btn-small",
            onclick: () => loadSource(row),
          }, "Reload")),
        sourceState.revisions?.length
          ? h("div", {class: "ms-revisions"},
              h("button",{type:"button",class:"btn btn-small",onclick:()=>compareRevisions(row)},"Compare revisions"),
              h("span", {class: "small muted"}, "Restore a saved revision"),
              h("div", {class: "ms-btn-row"},
                sourceState.revisions.map((rev) => h("button", {
                  type: "button", class: "btn btn-small",
                  "aria-pressed": String(rev.revision === row.hyperframe?.revision && row.hyperframe?.custom),
                  onclick: async () => {
                    if (!confirm("Activate revision v" + rev.revision + " for this shot?")) return;
                    await videoCall("/project/video/hyperframe/save", {
                      index: row.index, shot_id: row.shot_id, restore_revision: rev.revision,
                    });
                    await loadSource(currentRow(), rev.revision);
                    reloadIframe();
                    onUpdated?.();
                  },
                }, `v${rev.revision}${rev.origin ? ` · ${rev.origin}` : ""}`))))
          : null));
  }

  async function saveModel3dSlotPatch(patch) {
    const row = currentRow();
    if (!row) return;
    await editShot({index: row.index, model3d: patch});
    renderStudio();
    onUpdated?.();
  }

  async function uploadLocalModel3d(index, file) {
    if (!file) return;
    try {
      const form = new FormData();
      form.append("index", String(index));
      form.append("file", file);
      const response = await fetch(`${API}${named("/project/video/slot-model3d/upload")}`, {
        method: "POST",
        credentials: "same-origin",
        body: form,
      });
      const data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || data.detail || "3D upload failed.");
      if (data.video) state.project.video = data.video;
      if (data.message) toast(data.message);
      onUpdated?.();
      if ($("motion-studio-dialog")?.open) renderStudio();
    } catch (error) {
      toast(error.message);
    }
  }

  async function generateShotModel3d(index, {
    sourceKind = "text",
    prompt = "",
    imageEngine = "",
    matchStyle = undefined,
    mediaImage = "",
    regionId = "",
    withTexture = true,
    facePreset = "",
    backgroundMode = "auto",
    sam31Prompt = "",
  } = {}) {
    const body = {
      index,
      source_kind: sourceKind,
      with_texture: withTexture,
      background_mode: backgroundMode,
    };
    if (facePreset) body.face_preset = facePreset;
    if (prompt) body.prompt = prompt;
    if (imageEngine) body.image_engine = imageEngine;
    if (matchStyle !== undefined) body.match_style = Boolean(matchStyle);
    if (mediaImage) body.media_image = mediaImage;
    if (regionId) body.region_id = regionId;
    if (sam31Prompt) body.sam31_prompt = sam31Prompt;
    await videoCall("/project/video/slot-model3d/generate", body);
    onUpdated?.();
  }

  async function generateShotModel3dConcept(index, {
    prompt = "",
    imageEngine = "",
    matchStyle = undefined,
  } = {}) {
    const body = {index};
    if (prompt) body.prompt = prompt;
    if (imageEngine) body.image_engine = imageEngine;
    if (matchStyle !== undefined) body.match_style = Boolean(matchStyle);
    await videoCall("/project/video/slot-model3d/concept", body);
    onUpdated?.();
  }

  async function prepareShotModel3dCutout(index, {
    sourceKind = "concept",
    mediaImage = "",
    backgroundMode = "auto",
    sam31Prompt = "",
    applyToConcept = true,
  } = {}) {
    try {
      const data = await api(named("/project/video/slot-model3d/prepare"), {
        method: "POST",
        body: {
          index,
          source_kind: sourceKind,
          ...(mediaImage ? {media_image: mediaImage} : {}),
          background_mode: backgroundMode,
          ...(sam31Prompt ? {sam31_prompt: sam31Prompt} : {}),
          apply_to_concept: applyToConcept,
        },
      });
      if (data?.video) state.project.video = data.video;
      if (data?.message) toast(data.message);
      if (data?.warning) toast(data.warning);
      if ($("motion-studio-dialog")?.open) renderStudio();
      onUpdated?.();
      return data;
    } catch (error) {
      toast(error.message);
      return null;
    }
  }

  const MODEL3D_BG_MODES = [
    ["auto", "Auto (RGBA → Clean/Checkerboard BG → SAM 3.1)"],
    ["clean_bg", "Clean solid / checkerboard BG → RGBA (instant CPU)"],
    ["alpha", "Use existing transparent alpha directly (RGBA)"],
    ["sam31", "SAM 3.1 guided subject cutout"],
    ["rmbg", "RMBG-2.0 background removal"],
  ];

  const MODEL3D_FACE_PRESETS = [
    ["simple_object", "Simple object · 16k faces"],
    ["standard_prop", "Standard prop · 36k faces"],
    ["complex_character", "Complex character · 64k faces"],
    ["high_detail", "Hero sculpt · 100k faces"],
  ];

  function buildModel3dSourceUi(row, {busy = false, enhancement = null, compact = false, onPatch = saveModel3dSlotPatch} = {}) {
    const dur = shotDuration(row);
    const m = row.model3d;
    const ready = Boolean(m?.enabled && m.state === "ready" && row.model3d_url);
    const win = m?.window || {start: 0, end: dur};
    const videoCfg = state.project?.video || {};
    const engines = state.boot?.video?.engines || [];
    const engineLabelOf = (id) => engines.find((eng) => eng.id === id)?.label || id || "Image model";
    const drawEngineId = videoCfg.engine || "";
    const drawEngineLabel = engineLabelOf(drawEngineId);
    const project3dEngineId = videoCfg.model3d_engine || "";
    const defaultOptionLabel = project3dEngineId
      ? `Project 3D model (${engineLabelOf(project3dEngineId)})`
      : `Same as draw shots (${drawEngineLabel})`;
    const effectiveEngineLabel = engineLabelOf(m?.image_engine || project3dEngineId || drawEngineId);
    const regions = enhancement?.regions || [];
    const fieldCls = compact ? "field" : "ms-field";
    const lblCls = compact ? "label" : "small muted";
    const btnRowCls = compact ? "shot-slot-actions" : "ms-btn-row";
    const checkCls = compact ? "check" : "check small";
    const hasConcept = Boolean(row.model3d_concept_url);

    const regionSelect = regions.length
      ? h("select", {disabled: busy, "aria-label": "SAM 3.1 region source"},
          h("option", {value: ""}, compact ? "Whole shot still" : "Whole shot still (auto foreground)"),
          regions.map((r) => h("option", {value: r.id}, `Region: ${r.label || r.id}`)))
      : null;
    const promptInput = h("textarea", {
      rows: 2,
      value: m?.description || "",
      disabled: busy,
      placeholder: "Describe the 3D object to generate on a clean studio background…",
      onchange: (e) => onPatch({description: e.target.value}),
    });
    const engineSelect = h("select", {
      disabled: busy,
      value: m?.image_engine || "",
      "aria-label": "3D concept image model",
      onchange: (e) => onPatch({image_engine: e.target.value}),
    },
      h("option", {value: "", selected: !m?.image_engine}, defaultOptionLabel),
      engines.map((eng) => h("option", {value: eng.id, selected: eng.id === m?.image_engine}, eng.label)));
    const matchStyleCheck = h("input", {
      type: "checkbox",
      checked: m?.match_style !== false,
      disabled: busy,
      onchange: (e) => onPatch({match_style: e.target.checked}),
    });
    const textureCheck = h("input", {
      type: "checkbox",
      checked: m?.with_texture !== false,
      disabled: busy,
      onchange: (e) => onPatch({with_texture: e.target.checked}),
    });
    const samPromptInput = h("input", {
      type: "text",
      disabled: busy,
      placeholder: "Subject to keep (e.g. anime girl, brass astrolabe; blank = full subject)",
      value: "",
    });
    const samPromptWrap = h("label", {class: fieldCls, hidden: true},
      h("span", {class: lblCls}, compact ? "SAM 3.1 subject prompt" : "SAM 3.1 subject prompt (confirm what to isolate)"),
      samPromptInput);
    const activeFacePreset = MODEL3D_FACE_PRESETS.some(([val]) => val === m?.face_preset)
      ? m.face_preset
      : "standard_prop";
    const facePresetSelect = h("select", {
      disabled: busy,
      value: activeFacePreset,
      "aria-label": "3D mesh detail preset",
      onchange: (e) => onPatch({face_preset: e.target.value}),
    }, MODEL3D_FACE_PRESETS.map(([val, text]) => h("option", {value: val, selected: val === activeFacePreset}, text)));
    const bgModeSelect = h("select", {
      disabled: busy,
      "aria-label": "3D foreground masking mode",
      onchange: () => { samPromptWrap.hidden = bgModeSelect.value !== "sam31"; },
    }, MODEL3D_BG_MODES.map(([val, text]) => h("option", {value: val, selected: val === "auto"}, text)));
    const fileInput = h("input", {
      type: "file",
      accept: ".glb,model/gltf-binary",
      hidden: true,
      onchange: (e) => {
        const f = e.target.files?.[0];
        if (f) uploadLocalModel3d(row.index, f);
        e.target.value = "";
      },
    });

    const summaryNode = compact
      ? h("span", {class: "small"}, ready
          ? `Attached 3D: ${m.media_file} (${m.source || "media"})`
          : hasConcept
            ? "Concept image ready · confirm clean RGBA above, then click Build 3D (.glb)."
            : `Planned 3D placeholder · Step 1 generates a clean/transparent image with ${effectiveEngineLabel}, Step 2 builds the 3D GLB.`)
      : h("div", {},
          h("strong", {}, ready ? `3D model attached: ${m.media_file}` : "Pre-planned 3D placeholder (no .glb yet)"),
          h("p", {class: "muted small"}, ready
            ? `Source: ${m.source || "media"} · Animates deterministically during ${Number(win.start).toFixed(1)}s–${Number(win.end ?? dur).toFixed(1)}s.`
            : `Step 1 generates a clean/transparent image with ${effectiveEngineLabel}; Step 2 builds a 3D GLB via Kandinsky3D. Empty slots hide cleanly at runtime & export.`));

    const nodes = [
      h("div", {class: `${compact ? "shot-slot-banner" : "ms-slot-banner"} ${ready ? "is-ready" : "is-planned"}`},
        h("div", {class: "ms-concept-row"},
          hasConcept ? h("a", {
            href: row.model3d_concept_url,
            target: "_blank",
            rel: "noopener",
            title: "Open generated concept image (checkerboard shows real transparency)",
          }, h("img", {class: "ms-concept-thumb", src: row.model3d_concept_url, alt: "3D concept image"})) : null,
          summaryNode),
        h("div", {class: btnRowCls},
          h("button", {
            type: "button", class: `btn btn-small${hasConcept ? "" : " btn-primary"}`,
            disabled: busy,
            title: `Step 1: Generate clean/transparent concept image with ${effectiveEngineLabel} so you can confirm before building 3D`,
            onclick: () => generateShotModel3dConcept(row.index, {
              prompt: promptInput.value.trim(),
              imageEngine: engineSelect.value,
              matchStyle: matchStyleCheck.checked,
            }),
          }, hasConcept ? "1. Regen image" : "1. Generate image"),
          hasConcept ? h("button", {
            type: "button", class: "btn btn-small",
            disabled: busy,
            title: "Convert clean studio or baked checkerboard background to real transparent RGBA PNG (instant CPU)",
            onclick: () => prepareShotModel3dCutout(row.index, {
              sourceKind: "concept",
              backgroundMode: bgModeSelect.value === "rmbg" ? "auto" : bgModeSelect.value,
              sam31Prompt: samPromptInput.value.trim(),
              applyToConcept: true,
            }),
          }, "Make clean RGBA") : null,
          hasConcept ? h("button", {
            type: "button", class: "btn btn-small btn-primary",
            disabled: busy || !state.boot?.gpu,
            title: state.boot?.gpu ? "Step 2: Build 3D GLB directly from the confirmed concept image" : "3D generation needs Studio GPU",
            onclick: () => generateShotModel3d(row.index, {
              sourceKind: "concept",
              withTexture: textureCheck.checked,
              facePreset: facePresetSelect.value,
              backgroundMode: bgModeSelect.value,
              sam31Prompt: samPromptInput.value.trim(),
            }),
          }, ready ? "2. Rebuild 3D" : "2. Build 3D (.glb)") : h("button", {
            type: "button", class: "btn btn-small",
            disabled: busy || !state.boot?.gpu,
            title: state.boot?.gpu ? `1-click: Generate concept image with ${effectiveEngineLabel}, then build 3D GLB` : "3D generation needs Studio GPU",
            onclick: () => generateShotModel3d(row.index, {
              sourceKind: "text",
              prompt: promptInput.value.trim(),
              imageEngine: engineSelect.value,
              matchStyle: matchStyleCheck.checked,
              withTexture: textureCheck.checked,
              facePreset: facePresetSelect.value,
              backgroundMode: bgModeSelect.value,
              sam31Prompt: samPromptInput.value.trim(),
            }),
          }, ready ? "Regenerate all" : "Generate Image + 3D"),
          h("button", {
            type: "button", class: "btn btn-small", disabled: busy,
            onclick: () => openMediaModel3dPicker(row.index, {tab: "models"}),
          }, "Select from Media"),
          h("button", {
            type: "button", class: "btn btn-small", disabled: busy,
            onclick: () => fileInput.click(),
          }, "Upload .glb"),
          ready ? h("a", {
            class: "btn btn-small",
            href: row.model3d_url,
            download: m.media_file || "model3d.glb",
          }, "Export .glb") : null,
          ready ? h("button", {
            type: "button", class: "btn btn-small", disabled: busy,
            onclick: () => onPatch({state: "planned", media_file: "", origin: ""}),
          }, "Unassign") : null)),
      h("label", {class: fieldCls},
        h("span", {class: lblCls}, compact ? "3D object prompt (clean-background image first)" : "3D object prompt (generates clean-background image first)"),
        promptInput),
      h("label", {class: fieldCls},
        h("span", {class: lblCls}, compact ? "3D image model" : "Image model for 3D concept"),
        engineSelect,
        !compact ? h("span", {class: "muted small"}, `Tip: Choose Nano Banana 3 for direct transparent RGBA, or any model with clean solid background (confirm with "Make clean RGBA" before Step 2). Defaults to ${drawEngineLabel}.`) : null),
      h("label", {class: fieldCls},
        h("span", {class: lblCls}, compact ? "Mesh detail" : "Mesh detail preset"),
        facePresetSelect),
      h("label", {class: fieldCls},
        h("span", {class: lblCls}, compact ? "Foreground isolation" : "Foreground isolation mode"),
        bgModeSelect),
      samPromptWrap,
      h("div", {class: fieldCls},
        h("label", {class: checkCls}, matchStyleCheck, `Match project image style (${videoCfg.preset || "current"})`),
        h("label", {class: checkCls}, textureCheck, "Generate PBR texture (Kandinsky3D-tex)")),
      h("details", {class: compact ? "more" : "more ms-m3d-reuse"},
        h("summary", {class: "small"}, "Or build 3D from an existing image"),
        h("div", {class: "more-body"},
          regionSelect ? h("label", {class: fieldCls},
            h("span", {class: lblCls}, compact ? "Source still region (SAM 3.1)" : "Shot still source region (optional SAM 3.1 mask)"),
            regionSelect) : null,
          h("div", {class: btnRowCls},
            row.image ? h("button", {
              type: "button", class: "btn btn-small",
              disabled: busy || !state.boot?.gpu,
              title: state.boot?.gpu ? "Convert this shot's illustrated still (or chosen SAM region) to 3D via Kandinsky3D" : "3D generation needs Studio GPU",
              onclick: () => generateShotModel3d(row.index, {
                sourceKind: "shot_still",
                regionId: regionSelect?.value || "",
                withTexture: textureCheck.checked,
                facePreset: facePresetSelect.value,
                backgroundMode: bgModeSelect.value,
                sam31Prompt: samPromptInput.value.trim(),
              }),
            }, "3D from Shot Still") : null,
            h("button", {
              type: "button", class: "btn btn-small",
              disabled: busy || !state.boot?.gpu,
              title: state.boot?.gpu ? "Pick an existing image from Media Library and convert it to 3D" : "3D generation needs Studio GPU",
              onclick: () => openMediaModel3dPicker(row.index, {tab: "images"}),
            }, "3D from Media Image…")))),
    ];
    return {fileInput, nodes};
  }

  function renderModel3dTab(row) {
    const dur = shotDuration(row);
    const m = row.model3d;
    const enabled = Boolean(m?.enabled);
    const ready = Boolean(enabled && m.state === "ready" && row.model3d_url);
    const rect = m?.rect || {preset: "split", x: 50, y: 10, w: 46, h: 54, radius: 14, fit: "cover"};
    const win = m?.window || {start: 0, end: dur};
    const motion = m?.motion || {preset: "turntable", speed: 1.0, azimuth: 25, elevation: 16, zoom: 1.0, lighting: "studio", wireframe: false, transparent_bg: true};
    const enhancement = state.project?.video?.effect_enhancement?.shots?.find((s) => s.index === row.index);
    const sourceUi = enabled ? buildModel3dSourceUi(row, {enhancement, compact: false}) : null;
    return h("div", {class: "ms-tab-body"},
      sourceUi?.fileInput,
      h("div", {class: "ms-card"},
        h("div", {class: "ms-row-between"},
          h("label", {class: "check"},
            h("input", {
              type: "checkbox",
              checked: enabled,
              onchange: (e) => {
                if (e.target.checked) {
                  saveModel3dSlotPatch({
                    enabled: true,
                    state: ready ? "ready" : "planned",
                    description: m?.description || row.beat || "",
                    rect,
                    window: {start: 0, end: dur},
                    motion,
                  });
                } else {
                  saveModel3dSlotPatch({enabled: false});
                }
              },
            }),
            h("strong", {}, "Enable optional 3D object slot (.glb)")),
          enabled ? h("span", {class: `shot-pill ${ready ? "is-model3d-ready" : "is-model3d-planned"}`},
            ready ? "3D Ready · Attached" : "3D Planned · Hidden at runtime") : null),
        !enabled
          ? h("p", {class: "muted small"}, "Embed a time-synced 3D GLB object inside this HyperFrame — generate from a text prompt (clean-background image → 3D) or pick a .glb from Media.")
          : [
              ...sourceUi.nodes,
              h("div", {class: "ms-field"},
                h("span", {class: "small muted"}, "Screen placement & size"),
                h("div", {class: "ms-preset-row"},
                  presets().map((p) => h("button", {
                    type: "button",
                    class: "btn btn-small",
                    "aria-pressed": String(rect.preset === p.id),
                    onclick: () => saveModel3dSlotPatch({
                      rect: {preset: p.id, x: p.x, y: p.y, w: p.w, h: p.h, radius: p.radius, fit: p.fit},
                    }),
                  }, p.label))),
                h("div", {class: "ms-grid-4"},
                  [["X %", "x", 0, 95], ["Y %", "y", 0, 95], ["W %", "w", 10, 100], ["H %", "h", 10, 100]].map(([lbl, key, min, max]) =>
                    h("label", {class: "ms-num-field"},
                      h("span", {class: "small muted"}, lbl),
                      h("input", {
                        type: "number", min: String(min), max: String(max), step: "1",
                        value: String(Math.round(rect[key] ?? 0)),
                        onchange: (e) => saveModel3dSlotPatch({rect: {...rect, preset: "custom", [key]: Number(e.target.value)}}),
                      }))))),
              h("div", {class: "ms-field"},
                h("span", {class: "small muted"}, `In-shot time frame (shot length ${dur.toFixed(2)}s)`),
                h("div", {class: "ms-grid-2"},
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "In (s)"),
                    h("input", {
                      type: "number", min: "0", max: String(dur), step: "0.1",
                      value: String(Number(win.start ?? 0).toFixed(1)),
                      onchange: (e) => saveModel3dSlotPatch({window: {...win, start: Number(e.target.value)}}),
                    })),
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Out (s)"),
                    h("input", {
                      type: "number", min: "0.2", max: String(dur), step: "0.1",
                      value: String(Number(win.end ?? dur).toFixed(1)),
                      onchange: (e) => saveModel3dSlotPatch({window: {...win, end: Number(e.target.value)}}),
                    })))),
              h("div", {class: "ms-field"},
                h("span", {class: "small muted"}, "3D Camera Motion & Look (deterministic)"),
                h("div", {class: "ms-grid-2"},
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Motion preset"),
                    h("select", {
                      value: motion.preset || "turntable",
                      onchange: (e) => saveModel3dSlotPatch({motion: {...motion, preset: e.target.value}}),
                    }, model3dMotionPresets().map((p) => h("option", {value: p.id, selected: p.id === motion.preset}, p.label)))),
                  h("label", {class: "ms-num-field"},
                    h("span", {class: "small muted"}, "Lighting"),
                    h("select", {
                      value: motion.lighting || "studio",
                      onchange: (e) => saveModel3dSlotPatch({motion: {...motion, lighting: e.target.value}}),
                    }, model3dLightingPresets().map((l) => h("option", {value: l, selected: l === motion.lighting}, l[0].toUpperCase() + l.slice(1)))))),
                h("div", {class: "ms-grid-4"},
                  [
                    ["Speed", "speed", 0.1, 4, 0.1],
                    ["Azimuth°", "azimuth", -360, 360, 5],
                    ["Elev°", "elevation", -80, 80, 2],
                    ["Zoom", "zoom", 0.4, 2.5, 0.05],
                  ].map(([lbl, key, min, max, step]) =>
                    h("label", {class: "ms-num-field"},
                      h("span", {class: "small muted"}, lbl),
                      h("input", {
                        type: "number", min: String(min), max: String(max), step: String(step),
                        value: String(motion[key] ?? 1),
                        onchange: (e) => saveModel3dSlotPatch({motion: {...motion, [key]: Number(e.target.value)}}),
                      })))),
                h("div", {class: "ms-btn-row"},
                  h("label", {class: "check small"},
                    h("input", {
                      type: "checkbox",
                      checked: motion.transparent_bg !== false,
                      onchange: (e) => saveModel3dSlotPatch({motion: {...motion, transparent_bg: e.target.checked}}),
                    }), "Transparent background (float over scene)"),
                  h("label", {class: "check small"},
                    h("input", {
                      type: "checkbox",
                      checked: Boolean(motion.wireframe),
                      onchange: (e) => saveModel3dSlotPatch({motion: {...motion, wireframe: e.target.checked}}),
                    }), "Wireframe overlay"))),
            ]));
  }

  function renderWorkbench() {
    const host = $("ms-workbench");
    const row = currentRow();
    if (!host || !row) return;
    const tabs = [
      ["video", "Video"],
      ["model3d", "3D Object"],
      ["params", "Params"],
      ["ai", "AI Direct"],
      ["source", "Source"],
    ];
    host.replaceChildren(
      h("div", {class: "seg ms-tabs", role: "tablist"},
        tabs.map(([id, label]) => h("button", {
          type: "button", role: "tab",
          "aria-selected": String(activeTab === id),
          "aria-pressed": String(activeTab === id),
          onclick: () => {
            activeTab = id;
            if (id === "source" && sourceState.shotId !== row.shot_id) loadSource(row);
            else renderWorkbench();
          },
        }, label))),
      activeTab === "video" ? renderVideoTab(row)
        : activeTab === "model3d" ? renderModel3dTab(row)
        : activeTab === "params" ? renderParamsTab(row)
        : activeTab === "ai" ? renderAiTab(row)
        : renderSourceTab(row));
  }

  function renderStudio() {
    const dialog = $("motion-studio-dialog");
    const row = currentRow();
    if (!dialog || !row) return;
    const timingPending = Boolean(state.project?.video?.timing_pending);
    const dur = shotDuration(row);
    const portrait = state.project?.video?.orientation === "portrait";
    const lines = (state.project?.result?.lines || []).filter(
      (line) => line.end > row.start && line.start < row.end,
    );
    const head = $("ms-head");
    if (head) {
      head.replaceChildren(
        h("div", {class: "ms-head-title"},
          h("strong", {}, `Shot ${row.index + 1} · HyperFrame Studio`),
          h("span", {class: `shot-pill is-mode-${row.mode || "motion"}`},
            row.mode === "hybrid" ? "Hybrid (Alpha Overlay)" : "HyperFrame"),
          h("span", {class: "muted small num"},
            timingPending ? `Preview · ${dur.toFixed(1)}s (timing adapts after speech)` : `${clock(row.start)}–${clock(row.end)} (${dur.toFixed(1)}s)`)),
        h("div", {class: "ms-head-controls"},
          h("div", {class: "seg", id: "ms-preview-toggle", role: "group", "aria-label": "Preview mode"},
            h("button", {
              type: "button", "data-mode": "authoring",
              "aria-pressed": String(previewMode === "authoring"),
              onclick: () => applyPreviewMode("authoring"),
            }, "Authoring (show placeholders)"),
            h("button", {
              type: "button", "data-mode": "runtime",
              "aria-pressed": String(previewMode === "runtime"),
              onclick: () => applyPreviewMode("runtime"),
            }, "Runtime / Export (hide empty)")),
          h("button", {
            type: "button",
            id: "ms-safe-band-toggle",
            class: "btn btn-small",
            "aria-pressed": String(safeBandOverlay),
            onclick: () => {
              safeBandOverlay = !safeBandOverlay;
              renderStudio();
            },
          }, safeBandOverlay ? "Hide Safe Band" : "Safe Band (10–64%)"),
          h("button", {
            type: "button", class: "btn btn-small",
            onclick: () => { stopPlayback(); dialog.close(); },
          }, "Close")));
    }

    const stageBox = $("ms-stage-col");
    if (stageBox) {
      const iframe = h("iframe", {
        id: "ms-iframe",
        class: "ms-iframe",
        sandbox: "allow-scripts allow-same-origin",
        allow: "autoplay",
        allowtransparency: "true",
      });
      const safeBottomPct = portrait ? 60 : 64;
      stageBox.replaceChildren(...[
        h("div", {class: `ms-stage-frame${portrait ? " is-portrait" : ""}`},
          row.mode === "hybrid" && row.image
            ? h("img", {class: "ms-hybrid-still", src: row.image, alt: ""})
            : null,
          iframe,
          safeBandOverlay
            ? h("div", {
                class: "ms-safe-band-overlay",
                "aria-hidden": "true",
                style: `--ms-safe-top:10%;--ms-safe-bottom:${safeBottomPct}%;`,
              },
                h("div", {class: "ms-safe-band-top"}, "Top chrome margin (0–10%)"),
                h("div", {class: "ms-safe-band-zone"},
                  h("span", {class: "ms-safe-band-label"}, `Safe Band (y = 10%..${safeBottomPct}%)`)),
                h("div", {class: "ms-safe-band-dock"}, `Subtitle / Virtual Host dock (${safeBottomPct}–100%)`))
            : null),
        h("div", {class: "ms-transport"},
          h("button", {type: "button", id: "ms-play", class: "btn btn-small btn-primary", onclick: togglePlayback},
            playing ? "Pause" : "Play"),
          h("input", {
            id: "ms-scrubber",
            type: "range", min: "0", max: String(dur), step: "0.02",
            value: String(Math.min(studioTime, dur)),
            oninput: (e) => { stopPlayback(); sendSeek(Number(e.target.value), false); },
          }),
          h("span", {id: "ms-clock", class: "num small muted"}, `${Math.min(studioTime, dur).toFixed(2)}s / ${dur.toFixed(2)}s`)),
        h("p", {id: "ms-preview-note", class: "muted small"},
          previewMode === "authoring"
            ? "Authoring preview: planned video slots show dashed placement guides."
            : "Runtime / Export preview: unfilled video slots are hidden and layouts adapt."),
        lines.length ? h("div", {class: "ms-cues"},
          h("span", {class: "small muted"}, "Narration during this shot:"),
          lines.slice(0, 4).map((line) => h("p", {class: "small"},
            h("strong", {}, `${line.speaker}: `), line.text))) : null,
      ].filter(Boolean));
      reloadIframe();
    }
    renderWorkbench();
  }

  function openMotionStudio(shotIndex, {tab = "video"} = {}) {
    activeShotIndex = shotIndex;
    activeTab = tab;
    studioTime = 0;
    stopPlayback();
    const row = currentRow();
    if (!row) return;
    if (tab === "source") loadSource(row);
    const dialog = $("motion-studio-dialog");
    if (!dialog) return;
    dialog.addEventListener("close", stopPlayback, {once: true});
    renderStudio();
    if (!dialog.open) dialog.showModal();
  }

  // -- Media Library Video Picker -------------------------------------------
  let pickerShotIndex = 0;
  let pickerItems = [];
  let pickerQuery = "";

  async function refreshMediaList() {
    const body = $("media-video-list");
    if (!body) return;
    body.replaceChildren(h("p", {class: "muted small"}, "Scanning Media Library videos…"));
    try {
      const q = pickerQuery ? `&q=${encodeURIComponent(pickerQuery)}` : "";
      const data = await api(named(`/video/media-library?limit=80${q}`));
      pickerItems = data.items || [];
      renderMediaList();
    } catch (error) {
      body.replaceChildren(h("p", {class: "small error"}, error.message));
    }
  }

  function renderMediaList() {
    const body = $("media-video-list");
    if (!body) return;
    if (!pickerItems.length) {
      body.replaceChildren(h("p", {class: "muted small"},
        pickerQuery ? `No videos match "${pickerQuery}".` : "No MP4, WebM, or MOV videos found in Media yet. Upload a clip below."));
      return;
    }
    body.replaceChildren(
      h("div", {class: "media-video-grid"},
        pickerItems.map((item) => h("div", {class: "media-video-card"},
          h("video", {
            src: item.url,
            muted: true,
            playsInline: true,
            preload: "metadata",
            onmouseenter: (e) => e.currentTarget.play().catch(() => {}),
            onmouseleave: (e) => { e.currentTarget.pause(); e.currentTarget.currentTime = 0; },
          }),
          h("div", {class: "media-video-meta"},
            h("strong", {title: item.rel_path}, item.name),
            h("span", {class: "muted small"}, `${(item.size / (1024 * 1024)).toFixed(1)} MB · ${item.ext.toUpperCase()}`)),
          h("button", {
            type: "button", class: "btn btn-small btn-primary",
            onclick: async () => {
              await editShot({
                index: pickerShotIndex,
                video: {
                  enabled: true,
                  state: "ready",
                  source: "media",
                  media_file: item.rel_path,
                  origin: "media",
                },
              });
              $("media-video-dialog")?.close();
              if ($("motion-studio-dialog")?.open) renderStudio();
              onUpdated?.();
              toast(`Attached ${item.name} to Shot ${pickerShotIndex + 1}.`);
            },
          }, `Attach to Shot ${pickerShotIndex + 1}`)))));
  }

  function openMediaVideoPicker(shotIndex) {
    pickerShotIndex = shotIndex;
    pickerQuery = "";
    const dialog = $("media-video-dialog");
    if (!dialog) return;
    const uploadInput = h("input", {
      type: "file",
      accept: "video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov",
      hidden: true,
      onchange: async (e) => {
        const f = e.target.files?.[0];
        if (f) {
          await uploadLocalVideo(pickerShotIndex, f);
          dialog.close();
        }
        e.target.value = "";
      },
    });
    dialog.replaceChildren(
      uploadInput,
      h("div", {class: "dialog-head"},
        h("h2", {}, `Select video for Shot ${shotIndex + 1}`),
        h("button", {type: "button", class: "btn btn-small", onclick: () => dialog.close()}, "Close")),
      h("div", {class: "media-video-toolbar"},
        h("input", {
          type: "search",
          placeholder: "Filter Media videos by name…",
          value: pickerQuery,
          oninput: (e) => { pickerQuery = e.target.value; refreshMediaList(); },
        }),
        h("button", {type: "button", class: "btn btn-small", onclick: () => uploadInput.click()}, "Upload local video")),
      h("div", {id: "media-video-list", class: "media-video-list"}));
    if (!dialog.open) dialog.showModal();
    refreshMediaList();
  }

  function syncFromState() {
    const dialog = $("motion-studio-dialog");
    if (!dialog?.open) return;
    const row = currentRow();
    if (!row) return;
    const sig = rowSignature(row);
    if (sig !== lastSyncedSignature) {
      lastSyncedSignature = sig;
      loadSource(row).catch(() => {});
      reloadIframe();
    }
    renderWorkbench();
  }

  // -- Media Library 3D (.glb) & Image-to-3D Picker -------------------------
  let m3dPickerShotIndex = 0;
  let m3dPickerTab = "models"; // "models" | "images"
  let m3dPickerItems = [];
  let m3dPickerQuery = "";

  async function refreshModel3dMediaList() {
    const body = $("media-model3d-list");
    if (!body) return;
    body.replaceChildren(h("p", {class: "muted small"},
      m3dPickerTab === "models" ? "Scanning Media Library 3D (.glb) assets…" : "Scanning Media Library images…"));
    try {
      const q = m3dPickerQuery ? `&q=${encodeURIComponent(m3dPickerQuery)}` : "";
      const ep = m3dPickerTab === "models" ? "/video/media-models3d" : "/video/media-images";
      const data = await api(named(`${ep}?limit=80${q}`));
      m3dPickerItems = data.items || [];
      renderModel3dMediaList();
    } catch (error) {
      body.replaceChildren(h("p", {class: "small error"}, error.message));
    }
  }

  function renderModel3dMediaList() {
    const body = $("media-model3d-list");
    if (!body) return;
    if (!m3dPickerItems.length) {
      body.replaceChildren(h("p", {class: "muted small"},
        m3dPickerTab === "models"
          ? (m3dPickerQuery ? `No .glb models match "${m3dPickerQuery}".` : "No .glb 3D objects in Media yet. Switch to 'Convert Image to 3D' or upload a .glb file.")
          : (m3dPickerQuery ? `No images match "${m3dPickerQuery}".` : "No raster images found in Media yet.")));
      return;
    }
    body.replaceChildren(
      h("div", {class: "media-video-grid"},
        m3dPickerItems.map((item) => {
          if (m3dPickerTab === "images") {
            return h("div", {class: "media-video-card"},
              h("img", {src: item.url, alt: item.name, style: "width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:6px;background:#0b1018;"}),
              h("div", {class: "media-video-meta"},
                h("strong", {title: item.rel_path}, item.name),
                h("span", {class: "muted small"}, `${(item.size / 1024).toFixed(0)} KB · ${item.ext.toUpperCase()}`)),
              h("div", {class: "ms-btn-row"},
                h("button", {
                  type: "button", class: "btn btn-small",
                  title: "Convert this image into a clean transparent RGBA concept so you can verify the cutout before building 3D",
                  onclick: async () => {
                    $("media-model3d-dialog")?.close();
                    await prepareShotModel3dCutout(m3dPickerShotIndex, {
                      sourceKind: "media_image",
                      mediaImage: item.rel_path,
                      backgroundMode: "auto",
                      applyToConcept: true,
                    });
                  },
                }, "Clean RGBA concept"),
                h("button", {
                  type: "button", class: "btn btn-small btn-primary",
                  disabled: !state.boot?.gpu,
                  onclick: async () => {
                    $("media-model3d-dialog")?.close();
                    await generateShotModel3d(m3dPickerShotIndex, {
                      sourceKind: "media_image",
                      mediaImage: item.rel_path,
                      withTexture: true,
                    });
                  },
                }, `Generate 3D for Shot ${m3dPickerShotIndex + 1}`)));
          }
          const badge = h("div", {
            class: "media-glb-thumb",
            style: "width:100%;aspect-ratio:16/9;display:grid;place-items:center;border-radius:6px;background:radial-gradient(circle at 50% 40%, #1a2940 0%, #0a0f18 100%);color:#7dd3fc;font-weight:700;font-size:13px;letter-spacing:0.08em;",
          }, "3D GLB");
          return h("div", {class: "media-video-card"},
            badge,
            h("div", {class: "media-video-meta"},
              h("strong", {title: item.rel_path}, item.name),
              h("span", {class: "muted small"}, `${(item.size / (1024 * 1024)).toFixed(2)} MB · GLB`)),
            h("button", {
              type: "button", class: "btn btn-small btn-primary",
              onclick: async () => {
                await editShot({
                  index: m3dPickerShotIndex,
                  model3d: {
                    enabled: true,
                    state: "ready",
                    source: "media",
                    media_file: item.rel_path,
                    origin: "media",
                  },
                });
                $("media-model3d-dialog")?.close();
                if ($("motion-studio-dialog")?.open) renderStudio();
                onUpdated?.();
                toast(`Attached 3D model ${item.name} to Shot ${m3dPickerShotIndex + 1}.`);
              },
            }, `Attach 3D to Shot ${m3dPickerShotIndex + 1}`));
        })));
  }

  function openMediaModel3dPicker(shotIndex, {tab = "models"} = {}) {
    m3dPickerShotIndex = shotIndex;
    m3dPickerTab = tab;
    m3dPickerQuery = "";
    const dialog = $("media-model3d-dialog");
    if (!dialog) return;
    const uploadInput = h("input", {
      type: "file",
      accept: ".glb,model/gltf-binary",
      hidden: true,
      onchange: async (e) => {
        const f = e.target.files?.[0];
        if (f) {
          await uploadLocalModel3d(m3dPickerShotIndex, f);
          dialog.close();
        }
        e.target.value = "";
      },
    });
    const renderHead = () => {
      dialog.replaceChildren(
        uploadInput,
        h("div", {class: "dialog-head"},
          h("h2", {}, `3D Object for Shot ${shotIndex + 1}`),
          h("button", {type: "button", class: "btn btn-small", onclick: () => dialog.close()}, "Close")),
        h("div", {class: "media-video-toolbar"},
          h("div", {class: "seg", role: "group", "aria-label": "3D source"},
            h("button", {
              type: "button", "aria-pressed": String(m3dPickerTab === "models"),
              onclick: () => { m3dPickerTab = "models"; renderHead(); refreshModel3dMediaList(); },
            }, "Media 3D (.glb)"),
            h("button", {
              type: "button", "aria-pressed": String(m3dPickerTab === "images"),
              onclick: () => { m3dPickerTab = "images"; renderHead(); refreshModel3dMediaList(); },
            }, "Convert Media Image → 3D")),
          h("input", {
            type: "search",
            placeholder: m3dPickerTab === "models" ? "Filter .glb models…" : "Filter Media images…",
            value: m3dPickerQuery,
            oninput: (e) => { m3dPickerQuery = e.target.value; refreshModel3dMediaList(); },
          }),
          h("button", {type: "button", class: "btn btn-small", onclick: () => uploadInput.click()}, "Upload .glb")),
        h("div", {id: "media-model3d-list", class: "media-video-list"}));
    };
    renderHead();
    if (!dialog.open) dialog.showModal();
    refreshModel3dMediaList();
  }

  return {
    openMotionStudio,
    openMediaVideoPicker,
    uploadLocalVideo,
    generateShotVideo,
    openMediaModel3dPicker,
    uploadLocalModel3d,
    generateShotModel3d,
    generateShotModel3dConcept,
    prepareShotModel3dCutout,
    buildModel3dSourceUi,
    syncFromState,
  };
}
