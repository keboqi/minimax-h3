// Cast & Project Media, Versions, Auto-render batch queue, and Storyboard settings panels.
(() => {
  const createStoryboardPanels = (ctx) => {
    const {
      state, h, $, button, chip, toast, stored, act, request, boardUrl,
      scenes, scene, closePanel, applyBoard, adoptBoard, flush, dirty,
      openBoard, showStart, pickFiles, openLibrary, collectProjectMedia,
      projectMediaForKind, browseGlobalMedia, posterImg, queueSave,
      renderPreview, renderInspector, translateScene, translateBoard,
      syncSubtitleVisibility, startAuto, stopAuto, resumeAuto, loadStorage,
    } = ctx;

    const formatBytes = (bytes) => {
      const value = Number(bytes || 0);
      if (!Number.isFinite(value) || value <= 0) return "0 B";
      const units = ["B", "KB", "MB", "GB"];
      let idx = 0;
      let scaled = value;
      while (scaled >= 1024 && idx < units.length - 1) { scaled /= 1024; idx += 1; }
      return `${scaled >= 10 || idx === 0 ? Math.round(scaled) : scaled.toFixed(1)} ${units[idx]}`;
    };

    const formatEta = (seconds) => {
      const total = Math.max(0, Math.round(Number(seconds || 0)));
      if (total < 60) return `~${total}s left`;
      const mins = Math.floor(total / 60);
      const secs = total % 60;
      if (mins < 60) return `~${mins}m ${String(secs).padStart(2, "0")}s left`;
      return `~${Math.floor(mins / 60)}h ${mins % 60}m left`;
    };

    const formatTimestamp = (epoch) => {
      if (!epoch) return "";
      try {
        const d = new Date(Number(epoch) * 1000);
        if (Number.isNaN(d.getTime())) return "";
        return d.toLocaleString(undefined, {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});
      } catch {
        return "";
      }
    };
    // Panels ----------------------------------------------------------------
    const panelHead = (title) => h("div", {className: "panel-head"},
      h("h2", {}, title),
      button(`← Back to scene ${scene().number}`, closePanel, "btn sm"));

    const castPanel = () => {
      const name = h("input", {maxLength: 80, placeholder: "Mei"});
      const add = async (fill) => {
        if (!name.value.trim()) { toast("Give the person a name first.", true); return; }
        const form = new FormData();
        form.append("name", name.value);
        fill(form);
        const data = await act(() => request("POST", boardUrl("/cast"), form, {form: true}), "Added to the cast.");
        if (data) applyBoard(data);
      };

      const updateCast = async (oldName, fill, message) => {
        const form = new FormData();
        fill(form);
        const data = await act(
          () => request("PATCH", boardUrl(`/cast/${encodeURIComponent(oldName)}`), form, {form: true}),
          message,
        );
        if (data) {
          state.editingCast = null;
          applyBoard(data);
        }
      };

      const canPickImage = Boolean(state.boot?.library) || projectMediaForKind("image", {includeCast: false}).length > 0;
      const castRows = state.board.cast.length ? state.board.cast.map((member) => {
        const usedIn = scenes().filter((s) => (s.cast || []).includes(member.name)).map((s) => `Scene ${s.number}`);
        const editing = state.editingCast === member.name;
        if (editing) {
          const renameInput = h("input", {value: member.name, maxLength: 80, "aria-label": `Rename ${member.name}`});
          return h("div", {className: "list-row cast-edit-row"},
            h("img", {src: member.thumb, alt: "", loading: "lazy"}),
            h("div", {className: "column grow", style: "gap:6px"},
              renameInput,
              h("div", {className: "chips"},
                button("Save name", () => {
                  const trimmed = renameInput.value.trim();
                  if (!trimmed) { toast("Give the person a name first.", true); return; }
                  updateCast(member.name, (form) => form.append("new_name", trimmed), "Cast member renamed.");
                }, "btn sm primary"),
                button("Replace picture", async () => {
                  const [file] = await pickFiles("image/*", false);
                  if (file) updateCast(member.name, (form) => form.append("file", file), "Cast picture replaced.");
                }, "btn sm"),
                canPickImage && button("From library", () => openLibrary((path, scope) => updateCast(member.name, (form) => {
                  form.append("source", path);
                  if (scope === "project") form.append("scope", scope);
                }, "Cast picture replaced."), "image", "", {includeCast: false}), "btn sm"),
                button("Cancel", () => { state.editingCast = null; renderInspector(); }, "btn sm"))));
        }
        return h("div", {className: "list-row"},
          h("img", {src: member.thumb, alt: "", loading: "lazy"}),
          h("div", {className: "grow"},
            h("strong", {}, member.name),
            h("div", {className: "small muted"}, usedIn.length ? `Used in ${usedIn.join(", ")}` : "Not yet assigned to a scene")),
          h("div", {className: "chips"},
            button("Edit", () => { state.editingCast = member.name; renderInspector(); }, "btn sm"),
            button("Remove", async () => {
              const data = await act(() => request("DELETE", boardUrl(`/cast/${encodeURIComponent(member.name)}`)), "Removed from the cast.");
              if (data) applyBoard(data);
            }, "btn sm danger")));
      }) : [h("p", {className: "muted"}, "No cast yet.")];

      const castColumn = h("div", {className: "column"}, [
        h("h3", {}, "Cast Roster"),
        h("p", {className: "small muted"}, "Add a picture of each person. Scenes using Reference media can then tick them, so they look the same in every scene."),
        ...castRows,
        h("div", {className: "column cast-add"},
          h("label", {className: "field"}, "Name", name),
          h("div", {className: "chips"},
            button("Upload picture", async () => {
              const [file] = await pickFiles("image/*", false);
              if (file) add((form) => form.append("file", file));
            }, "btn quiet"),
            (Boolean(state.boot?.library) || projectMediaForKind("image", {includeCast: false}).length > 0)
              && button("Media library", () => openLibrary((path, scope) => add((form) => {
                form.append("source", path);
                if (scope === "project") form.append("scope", scope);
              }), "image", "", {includeCast: false}), "btn"))),
      ]);

      const projectMedia = collectProjectMedia({includeCast: false});
      const libGrid = h("div", {className: "project-media-grid"});
      const libStatus = h("p", {className: "small muted"});
      const libQuery = h("input", {type: "search", "aria-label": "Search project media", placeholder: "Filter by name or scene…"});
      let libKind = "all";

      const renderProjectMedia = () => {
        const q = libQuery.value.trim().toLowerCase();
        const filtered = projectMedia.filter((item) => {
          if (libKind !== "all" && item.kind !== libKind) return false;
          if (!q) return true;
          return item.name.toLowerCase().includes(q) || item.usages.some((u) => u.toLowerCase().includes(q));
        });
        libStatus.textContent = filtered.length
          ? `${filtered.length} asset(s) in "${state.board.name}"`
          : "No matching assets in this storyboard.";
        libGrid.replaceChildren(...filtered.map((item) => {
          const preview = item.kind === "audio"
            ? h("div", {className: "project-media-thumb mono small"}, "AUDIO")
            : (item.thumb
              ? posterImg(item.thumb, item.kind === "video" ? item.url : null, {alt: item.name, loading: "lazy"})
              : null)
              || h("div", {className: "project-media-thumb mono small"}, item.kind.toUpperCase());
          return h("div", {className: "project-media-card"},
            preview,
            h("div", {className: "project-media-info"},
              h("strong", {title: item.name}, item.name),
              h("span", {className: "small muted"}, item.usages.join(" · "))),
            item.kind === "audio" && item.url
              ? h("audio", {src: item.url, controls: true, preload: "none", style: "width:100%;height:32px"})
              : null);
        }).filter(Boolean));
      };

      libQuery.oninput = renderProjectMedia;
      const filterChip = (kind, label) => chip(label, libKind === kind, () => {
        libKind = kind;
        filterBar.querySelectorAll(".chip").forEach((c, idx) => {
          const keys = ["all", "image", "video", "audio"];
          c.setAttribute("aria-pressed", String(keys[idx] === libKind));
        });
        renderProjectMedia();
      });
      const counts = {
        all: projectMedia.length,
        image: projectMedia.filter((x) => x.kind === "image").length,
        video: projectMedia.filter((x) => x.kind === "video").length,
        audio: projectMedia.filter((x) => x.kind === "audio").length,
      };
      const filterBar = h("div", {className: "chips"},
        filterChip("all", `All (${counts.all})`),
        filterChip("image", `Images (${counts.image})`),
        filterChip("video", `Video Clips (${counts.video})`),
        filterChip("audio", `Audio (${counts.audio})`));
      renderProjectMedia();

      const mediaColumn = h("div", {className: "column"}, [
        h("div", {className: "row"},
          h("h3", {}, "Project Media Library"),
          state.boot.library && button("Browse global Media", browseGlobalMedia, "btn sm")),
        filterBar,
        h("div", {className: "field"}, libQuery),
        libStatus,
        libGrid,
      ]);

      return [
        panelHead("Cast & Media Library"),
        h("div", {className: "scene-columns"}, castColumn, mediaColumn),
      ];
    };

    const versionsPanel = () => {
      const label = h("input", {maxLength: 80, placeholder: "e.g. Rough cut v1"});
      const busy = Boolean(state.run?.active);
      return [
        panelHead("Versions"),
        h("p", {className: "small muted"}, "Save the scene list to restore in place, branch into a new storyboard, or delete old snapshots to reclaim disk space."),
        h("label", {className: "field"}, "Version name", label),
        button("Save version", async () => {
          await flush();
          const data = await act(() => request("POST", boardUrl("/versions"), {label: label.value}), "Version saved.");
          if (data) applyBoard(data);
        }, "btn quiet"),
        state.board.versions.length ? state.board.versions.map((version) => {
          const metaParts = [
            version.scenes ? `${version.scenes} scene${version.scenes === 1 ? "" : "s"}` : "",
            formatTimestamp(version.created),
          ].filter(Boolean);
          const confirmingRestore = state.confirmVersionAction?.id === version.id && state.confirmVersionAction.kind === "restore";
          const confirmingDelete = state.confirmVersionAction?.id === version.id && state.confirmVersionAction.kind === "delete";
          return h("div", {className: "column", style: "gap:6px"},
            h("div", {className: "list-row"},
              h("div", {className: "grow"},
                h("strong", {}, version.label),
                metaParts.length ? h("div", {className: "small muted version-meta"}, metaParts.join(" · ")) : null),
              h("div", {className: "chips"},
                button("Restore", () => {
                  state.confirmVersionAction = confirmingRestore ? null : {id: version.id, kind: "restore"};
                  renderInspector();
                }, "btn sm", {disabled: busy}),
                button("Branch", async () => {
                  const data = await act(() => request("POST", boardUrl(`/versions/${version.id}/branch`)), "Branched into a new storyboard.");
                  if (data) adoptBoard(data);
                }, "btn sm"),
                button("Delete", () => {
                  state.confirmVersionAction = confirmingDelete ? null : {id: version.id, kind: "delete"};
                  renderInspector();
                }, "btn sm danger", {disabled: busy}))),
            confirmingRestore ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Restore version"},
              h("p", {}, `Replace the current scene list with "${version.label}"? Save a version first if you want to keep the current arrangement.`),
              button("Restore in place", async () => {
                await flush();
                const data = await act(() => request("POST", boardUrl(`/versions/${version.id}/restore`)), `Restored "${version.label}".`);
                state.confirmVersionAction = null;
                if (data) applyBoard(data);
              }, "btn primary sm"),
              button("Cancel", () => { state.confirmVersionAction = null; renderInspector(); }, "btn sm")) : null,
            confirmingDelete ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Delete version"},
              h("p", {}, `Delete saved version "${version.label}"? Any takes only referenced by this version will be removed from disk.`),
              button("Delete version", async () => {
                await flush();
                const data = await act(() => request("DELETE", boardUrl(`/versions/${version.id}`)), "Version deleted.");
                state.confirmVersionAction = null;
                if (data) applyBoard(data);
              }, "btn danger sm"),
              button("Cancel", () => { state.confirmVersionAction = null; renderInspector(); }, "btn sm")) : null);
        }) : h("p", {className: "small muted"}, "No saved versions yet. Exporting to Media also saves a version automatically."),
      ];
    };

    const AUTO_LABELS = {
      waiting: "Waiting", rendering: "Rendering", exporting: "Exporting", exported: "Exported",
      incomplete: "Not exported", failed: "Failed", stopped: "Stopped",
      recovered: "Recovered", blocked: "Needs review",
    };
    const autoSummary = () => {
      const auto = state.auto;
      const current = auto.items.find((item) => item.id === auto.current);
      const eta = auto.eta_seconds ? ` · ${formatEta(auto.eta_seconds)}` : "";
      return `Auto render ${Math.min(auto.finished + 1, auto.items.length)}/${auto.items.length}`
        + (current ? ` · ${current.name}` : "") + (auto.stopping ? " · stopping" : eta);
    };
    const autoBoardNote = (board) => {
      const notes = [board.pending
        ? `${board.pending} of ${board.scenes} scene${board.scenes === 1 ? "" : "s"} to render, then export`
        : "Every scene is done: exports only"];
      if (board.needs_input.length) {
        notes.push(`scene ${board.needs_input.join(", ")} need${board.needs_input.length === 1 ? "s" : ""} input, so it won't be exported`);
      }
      return notes.join(" · ");
    };
    const autoMonitor = () => {
      const auto = state.auto;
      const nodes = [
        h("h3", {}, auto?.active ? "Active batch" : "Last batch"),
      ];
      if (auto) {
        const progressMeta = `${auto.finished} of ${auto.items.length} storyboards processed`
          + (auto.active && auto.eta_seconds ? ` · ${formatEta(auto.eta_seconds)}` : "");
        nodes.push(h("div", {className: "column auto-progress"},
          h("span", {className: "small mono"}, progressMeta),
          h("progress", {value: auto.finished, max: auto.items.length, "aria-label": "Storyboards processed"}),
          h("div", {className: "chips"},
            auto.active ? button(auto.stopping ? "Stopping…" : "Stop auto render", stopAuto, "btn danger",
              {disabled: auto.stopping}) : null,
            !auto.active && auto.resumable ? button("Resume auto render", resumeAuto, "btn primary",
              {id: "resume-auto-render"}) : null)),
          auto.blocked > 0 ? h("div", {className: "warning", role: "status"},
            `${auto.blocked} storyboard${auto.blocked === 1 ? " has" : "s have"} an ambiguous job submission after a server restart. Inspect Jobs before starting a new batch.`) : null,
          auto.items.map((item) => {
            const live = item.id === auto.current && auto.status;
            return h("div", {className: "list-row"},
              h("div", {className: "grow"},
                h("div", {}, item.name),
                (live || item.detail) ? h("div", {className: "small muted", id: item.id === auto.current ? "auto-status" : null},
                  live ? auto.status : item.detail) : null),
              h("span", {className: `auto-badge ${item.state}`}, AUTO_LABELS[item.state] || item.state),
              button("Open", () => openBoard(item.id), "btn sm", {disabled: item.id === state.board.id}));
          }));
        if (auto.error) nodes.push(h("div", {className: "warning", role: "status"}, auto.error));
      } else nodes.push(h("p", {className: "small muted"}, "No batch has run yet."));
      return h("section", {className: "column"}, nodes);
    };

    const autoQueue = () => {
      const nodes = [h("h3", {}, "Queue storyboards")];
      const boards = state.autoBoards;
      if (state.auto?.active) nodes.push(h("p", {className: "small muted"}, "The next batch can start when the current batch finishes."));
      else if (!boards) nodes.push(h("p", {className: "muted"}, "Loading storyboards…"));
      else nodes.push(autoQueueControls(boards));
      return h("section", {className: "column"}, nodes);
    };

    const autoQueueControls = (boards) => {
      const known = new Set(boards.map((board) => board.id));
      for (const id of [...state.autoSelected]) if (!known.has(id)) state.autoSelected.delete(id);
      const burnCheck = h("input", {type: "checkbox", checked: Boolean(state.autoBurnSubtitles),
        onchange: (event) => { state.autoBurnSubtitles = event.target.checked; }});
      const transCheck = h("input", {type: "checkbox", checked: Boolean(state.autoTranslateSubtitles),
        onchange: (event) => { state.autoTranslateSubtitles = event.target.checked; }});
      const renderButton = button("", () => startAuto({
        burn_subtitles: Boolean(state.autoBurnSubtitles),
        export_translation: Boolean(state.autoTranslateSubtitles),
        translation_model: translationOptions().model,
      }), "btn primary");
      const clearButton = button("Clear", () => {
        state.autoSelected.clear();
        syncSelection();
      }, "btn sm");
      const picks = boards.map((board) => ({
        board,
        input: h("input", {type: "checkbox", onchange: (event) => {
          if (event.target.checked) state.autoSelected.add(board.id);
          else state.autoSelected.delete(board.id);
          syncSelection();
        }}),
      }));
      const syncSelection = () => {
        for (const {input, board} of picks) input.checked = state.autoSelected.has(board.id);
        const count = state.autoSelected.size;
        clearButton.disabled = renderButton.disabled = !count;
        renderButton.textContent = count ? `Render and export ${count} storyboard${count === 1 ? "" : "s"}`
          : "Select storyboards to render";
      };
      syncSelection();
      return [
        h("div", {className: "chips"},
          button("Select all with scenes left", () => {
            boards.filter((board) => board.runnable).forEach((board) => state.autoSelected.add(board.id));
            syncSelection();
          }, "btn sm"),
          clearButton),
        picks.map(({board, input}) => h("label", {className: "list-row auto-pick"},
          input,
          h("div", {className: "grow"},
            h("div", {}, board.name),
            h("div", {className: board.needs_input.length ? "small needs" : "small muted"}, autoBoardNote(board))))),
        h("div", {className: "chips"},
          h("label", {className: "check-label"}, burnCheck, "Burn in subtitles when available"),
          h("label", {className: "check-label"}, transCheck, "Translate subtitles on export")),
        h("p", {className: "small muted"}, "Storyboards render in the order listed. Scenes that still need input are skipped, and their storyboard isn't exported."),
        h("div", {className: "chips"}, renderButton),
      ];
    };

    const autoPanel = () => [
      panelHead("Auto render"),
      state.boot.gpu ? [
        h("p", {className: "small muted"}, "Auto render exports each completed storyboard to Media. The batch runs on the server, and you can follow each storyboard in Jobs."),
        h("div", {className: "scene-columns"}, autoMonitor(), autoQueue()),
      ] : h("p", {className: "note"}, "Open Storyboard on a GPU Studio endpoint and select Auto render there. Your saved storyboards are shared between Workshop and Studio."),
    ];

    const WRITER_KEY = "h3-storyboard-writer";
    const writerSettings = () => {
      try { return JSON.parse(stored.get(WRITER_KEY)) || {}; } catch { return {}; }
    };
    const TRANSLATION_MODEL_KEY = "h3-storyboard-subtitle-model";
    const subtitleLanguage = () => {
      const language = state.board.subtitle_language;
      const supported = state.boot.subtitle_languages;
      return supported.includes(language) ? language : supported[0];
    };
    const translationOptions = () => {
      const model = stored.get(TRANSLATION_MODEL_KEY);
      return {
        language: subtitleLanguage(),
        model: state.boot.subtitle_models.includes(model) ? model : state.boot.subtitle_models[0],
        gemini_api_key: "",
      };
    };
    const bindSubtitleControls = () => {
      const language = $("subtitle-language");
      language.replaceChildren(...state.boot.subtitle_languages.map((name) => h("option", {value: name}, name)));
      language.onchange = () => {
        state.board.subtitle_language = language.value;
        queueSave("PUT", boardUrl("/subtitle-settings"), "subtitle_language", language.value);
        renderPreview();
      };
      const model = $("subtitle-model");
      model.replaceChildren(...state.boot.subtitle_models.map((name) => h("option", {value: name}, name)));
      model.value = state.boot.subtitle_models.includes(stored.get(TRANSLATION_MODEL_KEY))
        ? stored.get(TRANSLATION_MODEL_KEY) : state.boot.subtitle_models[0];
      model.onchange = () => stored.set(TRANSLATION_MODEL_KEY, model.value);

      $("translate-scene").onclick = translateScene;
      $("translate-board").onclick = translateBoard;
      $("show-subtitles").onchange = (event) => syncSubtitleVisibility(event.target.checked);
      $("show-translation").onchange = (event) => {
        state.showTranslation = event.target.checked;
        renderPreview();
      };
      $("export-translation").onchange = (event) => {
        state.exportTranslation = event.target.checked;
        stored.set("h3-storyboard-translate-subtitles", String(state.exportTranslation));
      };
      $("burn-subtitles").onchange = (event) => { state.burnSubtitles = event.target.checked; };
    };
    const writerForm = () => {
      const values = writerSettings();
      const update = (name, value) => { stored.set(WRITER_KEY, JSON.stringify({...writerSettings(), [name]: value})); };
      const writer = state.boot.writer;
      const input = (label, name, attributes = {}) => h("label", {className: "field"}, label,
        h("input", {value: values[name] ?? "", oninput: (event) => update(name, event.target.value), ...attributes}));
      const backend = values.prompt_writer_backend || "Gemini";
      const model = values.gemini_prompt_model || writer.gemini_default;
      const geminiGroup = h("div", {className: "details-body", style: "padding-top:0", hidden: backend !== "Gemini"},
        h("label", {className: "field"}, "Gemini model",
          h("select", {onchange: (event) => update("gemini_prompt_model", event.target.value)},
            writer.gemini_models.map((name) => h("option", {selected: name === model}, name)))),
        h("p", {className: "small muted"}, "Uses the session Gemini API key from System, or server GEMINI_API_KEY."));
      const openaiGroup = h("div", {className: "details-body", style: "padding-top:0", hidden: backend === "Gemini"},
        input("OpenAI-compatible model", "openai_model", {placeholder: writer.openai_models[0]}),
        input("OpenAI-compatible API key (optional)", "openai_api_key", {type: "password", autocomplete: "off"}),
        input("Base URL (optional)", "openai_base_url"));
      return h("details", {},
        h("summary", {}, "Prompt writer"),
        h("div", {className: "details-body"},
          h("p", {className: "small muted"}, state.boot?.gpu
            ? "Rewrite / extend uses these settings. On Studio, per-scene Improve with the prompt writer inherits non-blank MiniMax H3 tab writer settings first."
            : "Rewrite / extend uses Gemini or an OpenAI-compatible service. Leave a key empty to use the server's key."),
          h("label", {className: "field"}, "Writer service",
            h("select", {onchange: (event) => {
              const next = event.target.value;
              update("prompt_writer_backend", next);
              geminiGroup.hidden = next !== "Gemini";
              openaiGroup.hidden = next === "Gemini";
            }},
              ["Gemini", "OpenAI-compatible"].map((name) => h("option", {selected: name === backend}, name)))),
          geminiGroup,
          openaiGroup));
    };

    const applyProfileNow = async () => {
      state.confirmProfile = false;
      const data = await act(() => request("POST", boardUrl("/profile")),
        "Applied your current MiniMax H3 settings. Scenes made with the old ones are out of date.");
      if (data) applyBoard(data);
    };

    const settingsPanel = () => {
      const name = h("input", {value: state.board.name, maxLength: 120});
      const settingToggle = (label, hint, checked, path, field) => [
        h("label", {className: "check-label"},
          h("input", {type: "checkbox", checked: Boolean(checked), onchange: async (event) => {
            const input = event.target;
            input.disabled = true;
            const data = await act(() => request("PUT", boardUrl(path), {[field]: input.checked}));
            if (data) applyBoard(data);
            else { input.checked = !input.checked; input.disabled = false; }
          }}), label),
        h("p", {className: "small muted"}, hint),
      ];
      return [
        panelHead("Storyboard settings"),
        state.board.settings && h("p", {className: "small muted"}, `Uses: ${state.board.settings}`),
        ...settingToggle(
          "Automatically generate word-aligned subtitles after each take",
          "Audio transcription runs on the GPU endpoint. Dialogue tagged in the prompt gets approximate subtitles until audio is analyzed.",
          state.board.auto_subtitles,
          "/subtitle-settings",
          "auto_subtitles",
        ),
        ...settingToggle(
          "Automatically score each take in the background after generation",
          "Scores new takes asynchronously with Gemini Decision without delaying generation. Uses the session Gemini API key from System, or server GEMINI_API_KEY.",
          state.board.auto_score,
          "/score-settings",
          "auto_score",
        ),
        state.boot.gpu && [
          button("Use my current MiniMax H3 settings", () => {
            if (state.board.done > 0 && !state.confirmProfile) {
              state.confirmProfile = true;
              renderInspector();
              return;
            }
            applyProfileNow();
          }),
          state.confirmProfile ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Apply MiniMax H3 settings"},
            h("p", {}, `Applying your current MiniMax H3 settings will mark ${state.board.done} generated scene(s) out of date.`),
            button("Apply settings", applyProfileNow, "btn primary"),
            button("Cancel", () => { state.confirmProfile = false; renderInspector(); }))
            : h("p", {className: "small muted"}, "Scenes made with the old settings will need generating again."),
        ],
        h("label", {className: "field"}, "Storyboard name", name),
        button("Rename", async () => {
          const data = await act(() => request("PATCH", boardUrl(), {name: name.value}), "Renamed.");
          if (!data) return;
          state.boot.boards.find((row) => row.id === data.id).name = data.name;
          applyBoard(data);
        }),
        button("Duplicate storyboard", async () => {
          await flush();
          const data = await act(() => request("POST", boardUrl("/duplicate")), "Duplicated.");
          if (data) adoptBoard(data);
        }),
        (() => {
          const storage = state.storage && state.storage.boardId === state.board.id ? state.storage.data : null;
          if (!storage) {
            return h("div", {className: "storage-summary small muted"},
              "Disk usage: ",
              button("Calculate", () => loadStorage?.(), "btn sm"));
          }
          const unusedNote = storage.unused_takes > 0
            ? ` · ${formatBytes(storage.unused_take_bytes)} in ${storage.unused_takes} unused take${storage.unused_takes === 1 ? "" : "s"}`
            : " · no unused takes";
          return h("div", {className: "storage-summary small mono muted"},
            `Disk usage: ${formatBytes(storage.total_bytes)} total (${storage.total_takes} take${storage.total_takes === 1 ? "" : "s"}${unusedNote})`);
        })(),
        button("Clear history takes", () => {
          state.confirmClearTakes = !state.confirmClearTakes;
          state.confirmProfile = false;
          state.confirmDeleteBoard = false;
          renderInspector();
        }, "btn quiet", {disabled: Boolean(state.run?.active)}),
        state.confirmClearTakes ? h("div", {className: "banner warn"},
          h("p", {className: "small"}, "Remove unused takes across every scene in this storyboard? Each scene keeps only the take currently in use (and files shared with duplicated boards stay untouched)."),
          h("div", {className: "row"},
            button("Keep them", () => { state.confirmClearTakes = false; renderInspector(); }, "btn quiet"),
            button("Clear history takes", async () => {
              await flush();
              const data = await act(() => request("POST", boardUrl("/clear-history-takes")));
              if (data) {
                state.confirmClearTakes = false;
                state.storage = null;
                adoptBoard(data);
                toast(data.message || "Cleared history takes.");
              }
            }, "btn primary"))) : null,
        button("Delete storyboard", () => {
          state.confirmDeleteBoard = !state.confirmDeleteBoard;
          state.confirmProfile = false;
          state.confirmClearTakes = false;
          renderInspector();
        }, "btn danger", {disabled: Boolean(state.run?.active)}),
        state.confirmDeleteBoard ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Delete storyboard"},
          h("p", {}, `Delete "${state.board.name}" and all its takes permanently?`),
          button("Delete permanently", async () => {
            dirty.clear();
            const data = await act(() => request("DELETE", boardUrl()), "Storyboard deleted.");
            if (!data) return;
            state.confirmDeleteBoard = false;
            state.boot.boards = state.boot.boards.filter((row) => row.id !== state.board.id);
            if (state.boot.boards.length) openBoard(state.boot.boards[0].id);
            else showStart();
          }, "btn danger"),
          button("Cancel", () => { state.confirmDeleteBoard = false; renderInspector(); })) : null,
        writerForm(),
      ];
    };
    return {
      castPanel,
      versionsPanel,
      autoSummary,
      autoPanel,
      writerSettings,
      subtitleLanguage,
      translationOptions,
      bindSubtitleControls,
      writerForm,
      settingsPanel,
    };
  };
  globalThis.H3StoryboardPanels = {createStoryboardPanels};
})();
