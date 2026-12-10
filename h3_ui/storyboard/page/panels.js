// Cast & Project Media, Versions, Auto-render batch queue, and Storyboard settings panels.
(() => {
  const createStoryboardPanels = (ctx) => {
    const {
      state, h, $, button, chip, toast, stored, act, request, boardUrl,
      scenes, scene, closePanel, applyBoard, adoptBoard, flush, dirty,
      openBoard, showStart, pickFiles, openLibrary, collectProjectMedia,
      projectMediaForKind, browseGlobalMedia, posterImg, queueSave,
      renderPreview, renderInspector, renderTopbar, translateScene, translateBoard,
      syncSubtitleVisibility, startAuto, stopAuto, resumeAuto, loadStorage,
      startSubtitles, interrupt, exportToMedia, shownTake, savedTranslation, matchResolution,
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
            usedIn.length
              ? h("div", {className: "cast-usage-pills"},
                usedIn.map((label) => h("span", {className: "cast-usage-pill mono"}, label)))
              : h("div", {className: "small muted"}, "Not yet assigned to a scene")),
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

    const writerSettings = () => ({prompt_writer_backend: "global"});
    const TRANSLATION_MODEL_KEY = "h3-storyboard-subtitle-model";
    const TRANSLATOR_KEY = "h3-storyboard-subtitle-translator";
    const HYMT_CONTEXT_KEY = "h3-storyboard-hymt-context";
    const subtitleLanguage = () => {
      const language = state.board.subtitle_language;
      const supported = state.boot.subtitle_languages || ["English"];
      return supported.includes(language) ? language : supported[0];
    };
    const subtitleTranslator = () => {
      const saved = state.subtitleTranslator || stored.get(TRANSLATOR_KEY);
      if (saved === "hymt" && state.boot?.gpu) return "hymt";
      return "llm";
    };
    const setSubtitleTranslator = (value) => {
      const next = value === "hymt" && state.boot?.gpu ? "hymt" : "llm";
      state.subtitleTranslator = next;
      stored.set(TRANSLATOR_KEY, next);
      const sel = $("subtitle-translator");
      if (sel && sel.value !== next) sel.value = next;
      const gem = $("subtitle-gemini-options");
      const hy = $("subtitle-hymt-options");
      if (gem) gem.hidden = true;
      if (hy) hy.hidden = next !== "hymt";
      if (state.panel === "subtitles") renderInspector();
    };
    const translationOptions = () => {
      const translator = subtitleTranslator();
      if (translator === "hymt") {
        return {
          language: subtitleLanguage(),
          translator: "hymt",
          include_context: Boolean(state.hymtContext),
        };
      }
      return {
        language: subtitleLanguage(),
        translator: "llm",
      };
    };
    const bindSubtitleControls = () => {
      const language = $("subtitle-language");
      language.replaceChildren(...(state.boot.subtitle_languages || []).map((name) => h("option", {value: name}, name)));
      language.onchange = () => {
        state.board.subtitle_language = language.value;
        state.subtitleCuesKey = null;
        queueSave("PUT", boardUrl("/subtitle-settings"), "subtitle_language", language.value);
        renderPreview();
        if (state.panel === "subtitles") renderInspector();
      };
      const translatorSel = $("subtitle-translator");
      if (translatorSel) {
        const llmSummary = state.boot?.global_llm?.summary;
        const opts = [
          ...(state.boot.gpu ? [{key: "hymt", label: "Hy-MT2 1.8B (local)"}] : []),
          {key: "llm", label: llmSummary ? `Global LLM (${llmSummary})` : "Global LLM (System)"},
        ];
        translatorSel.replaceChildren(...opts.map((item) => h("option", {value: item.key}, item.label)));
        translatorSel.value = subtitleTranslator();
        translatorSel.onchange = () => setSubtitleTranslator(translatorSel.value);
      }
      const hymtCtx = $("subtitle-hymt-context");
      if (hymtCtx) {
        state.hymtContext = stored.get(HYMT_CONTEXT_KEY) === "true";
        hymtCtx.checked = state.hymtContext;
        hymtCtx.onchange = (event) => {
          state.hymtContext = event.target.checked;
          stored.set(HYMT_CONTEXT_KEY, String(state.hymtContext));
        };
      }
      const model = $("subtitle-model");
      model.replaceChildren(...(state.boot.subtitle_models || []).map((name) => h("option", {value: name}, name)));
      model.value = (state.boot.subtitle_models || []).includes(stored.get(TRANSLATION_MODEL_KEY))
        ? stored.get(TRANSLATION_MODEL_KEY) : (state.boot.subtitle_models || [])[0];
      model.onchange = () => stored.set(TRANSLATION_MODEL_KEY, model.value);
      setSubtitleTranslator(subtitleTranslator());

      const studioBtn = $("open-subtitle-studio");
      if (studioBtn) {
        studioBtn.onclick = () => {
          state.panel = "subtitles";
          renderTopbar();
          renderInspector();
        };
      }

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

    const formatCueTime = (seconds) => {
      const s = Math.max(0, Number(seconds || 0));
      const mins = Math.floor(s / 60);
      const rem = (s - mins * 60).toFixed(2).padStart(5, "0");
      return `${String(mins).padStart(2, "0")}:${rem}`;
    };

    let subtitleCuesSeq = 0;
    const loadTakeCues = async (take, language, key) => {
      if (!take || take.missing) {
        subtitleCuesSeq += 1;
        state.subtitleCues = [];
        state.subtitleCuesKey = null;
        state.subtitleCuesLoading = false;
        return;
      }
      const resolvedKey = key || `${state.board.id}:${take.id}:${take.subtitles || ""}:${language}:${savedTranslation(take, language) || ""}`;
      const seq = ++subtitleCuesSeq;
      state.subtitleCuesKey = resolvedKey;
      state.subtitlePreviewCueIdx = 0;
      state.subtitlePreviewWordIdx = null;
      state.subtitleCuesLoading = true;
      try {
        const qs = language ? `?translation=${encodeURIComponent(language)}` : "";
        const data = await request("GET", boardUrl(`/takes/${take.id}/subtitles.json${qs}`));
        if (seq !== subtitleCuesSeq) return;
        state.subtitleCues = Array.isArray(data?.cues) ? data.cues.map((c) => ({...c})) : [];
      } catch (err) {
        if (seq !== subtitleCuesSeq) return;
        state.subtitleCues = [];
        toast(err.message || "Could not load subtitle cues.", true);
      } finally {
        if (seq === subtitleCuesSeq) {
          state.subtitleCuesLoading = false;
          if (state.panel === "subtitles") renderInspector();
        }
      }
    };

    const subtitlesStudioPanel = () => {
      const language = subtitleLanguage();
      const translator = subtitleTranslator();
      const busy = Boolean(state.run?.active);
      const allScenes = scenes();
      const inUseTakes = allScenes.map((s) => ({
        scene: s,
        take: (s.takes || []).find((t) => t.id === s.in_use && !t.missing) || null,
      }));
      const withTake = inUseTakes.filter((x) => x.take);
      const alignedCount = withTake.filter((x) => x.take.subtitle_source === "aligned").length;
      const promptCount = withTake.filter((x) => x.take.subtitle_source === "prompt").length;
      const captioned = withTake.filter((x) => x.take.subtitles);
      const translatedCount = captioned.filter((x) => savedTranslation(x.take, language)).length;
      const missingTrans = captioned.length - translatedCount;

      const activeScene = scene();
      const activeTake = shownTake();
      const translationTrack = activeTake && !activeTake.missing ? (savedTranslation(activeTake, language) || "") : "";
      const cueKey = activeTake && !activeTake.missing
        ? `${state.board.id}:${activeTake.id}:${activeTake.subtitles || ""}:${language}:${translationTrack}` : null;
      if (cueKey && state.subtitleCuesKey !== cueKey) {
        loadTakeCues(activeTake, language, cueKey);
      } else if (!cueKey && state.subtitleCuesLoading) {
        subtitleCuesSeq += 1;
        state.subtitleCuesLoading = false;
      }

      const downloadUrl = (ext) => {
        const qs = new URLSearchParams({
          translation: language,
          layout: state.subtitleLayout || "bilingual",
        });
        if (ext === "ass") {
          qs.set("size", String(Number(state.subtitleSize || 100)));
          qs.set("karaoke", String(state.subtitleKaraoke !== false));
          qs.set("backdrop", String(state.subtitleBackdrop !== false));
        }
        return `${boardUrl(`/subtitles.${ext}`)}?${qs.toString()}`;
      };

      const sourceBadge = (take) => {
        if (!take) return {label: "No take", cls: ""};
        if (take.subtitle_source === "aligned") return {label: "Word-aligned", cls: "aligned"};
        if (take.subtitle_source === "manual") return {label: "Edited", cls: "ready"};
        if (take.subtitle_source === "prompt") return {label: "Prompt-est.", cls: "prompt"};
        return {label: "No captions", cls: ""};
      };

      const pendingAlign = withTake.filter(({take}) => {
        if (take.subtitle_error) return true;
        if (typeof take.subtitle_analyzed === "boolean") return !take.subtitle_analyzed;
        return take.subtitle_source !== "aligned" && take.subtitle_source !== "manual";
      }).length;
      const forceAlign = withTake.length > 0 && pendingAlign === 0;
      const alignBtnLabel = withTake.length === 0
        ? "Align audio on GPU"
        : forceAlign
          ? "Regenerate word-aligned subtitles"
          : `Align audio on GPU (${pendingAlign} unaligned)`;

      const leftCol = h("div", {className: "sub-studio-col"},
        h("h3", {}, "Board Coverage"),
        h("div", {className: "sub-card-box"},
          state.boot.gpu
            ? (busy && state.run?.kind === "subtitles"
              ? button("Interrupt audio alignment", interrupt, "btn danger sm")
              : button(alignBtnLabel, () => startSubtitles(forceAlign), forceAlign ? "btn sm" : "btn sm quiet", {
                id: "studio-align-subtitles",
                disabled: busy || !withTake.length,
              }))
            : h("p", {className: "small muted"}, "Audio word-alignment runs on the GPU endpoint."),
          button(
            missingTrans ? `Translate missing (${missingTrans}) → ${language}` : `Regenerate all (${language})`,
            async () => {
              await translateBoard();
              state.subtitleCuesKey = null;
              if (state.panel === "subtitles") renderInspector();
            },
            "btn sm",
            {disabled: !captioned.length},
          ),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: Boolean(state.board.auto_subtitles),
              onchange: async (event) => {
                const input = event.target;
                input.disabled = true;
                const data = await act(() => request("PUT", boardUrl("/subtitle-settings"), {auto_subtitles: input.checked}));
                if (data) applyBoard(data);
                else { input.checked = !input.checked; input.disabled = false; }
              },
            }),
            "Auto-align subtitles after each take"),
        ),
        ...inUseTakes.map(({scene: sc, take}) => {
          const sb = sourceBadge(take);
          const hasTr = Boolean(take?.subtitles && savedTranslation(take, language));
          const isCurrent = sc.id === activeScene.id;
          return h("button", {
            type: "button",
            className: "sub-scene-item",
            "aria-current": String(isCurrent),
            onclick: () => {
              state.sceneId = sc.id;
              state.previewTake = null;
              state.subtitleCuesKey = null;
              renderInspector();
            },
          },
            h("span", {className: "sub-scene-top"},
              h("strong", {}, `${String(sc.number).padStart(2, "0")} · ${sc.title}`),
              h("span", {className: "mono small muted"}, take ? `${take.subtitle_count || 0} cue${take.subtitle_count === 1 ? "" : "s"}` : "—")),
            h("span", {className: "sub-scene-badges"},
              h("span", {className: `sub-pill ${sb.cls}`}, sb.label),
              take?.subtitles
                ? h("span", {className: `sub-pill ${hasTr ? "ready" : "prompt"}`}, hasTr ? `${language} ready` : `${language} missing`)
                : null));
        }),
        h("div", {className: "sub-card-box"},
          h("div", {className: "row"},
            h("strong", {className: "small"}, "Translator"),
            h("span", {className: `sub-pill ${translator === "hymt" ? "aligned" : ""}`},
              translator === "hymt" ? "Local GPU" : "Cloud API")),
          h("div", {className: "sub-segmented"},
            button("Hy-MT2 1.8B", () => setSubtitleTranslator("hymt"), "", {
              "aria-pressed": String(translator === "hymt"),
              disabled: !state.boot.gpu,
              title: state.boot.gpu ? "Local tencent/Hy-MT2-1.8B on GPU (no API key)" : "Requires GPU endpoint",
            }),
            button("Gemini API", () => setSubtitleTranslator("gemini"), "", {
              "aria-pressed": String(translator === "gemini"),
            })),
          translator === "hymt"
            ? h("div", {className: "column", style: "gap:5px"},
              h("label", {className: "check-label small"},
                h("input", {
                  type: "checkbox",
                  checked: Boolean(state.hymtContext),
                  onchange: (event) => {
                    state.hymtContext = event.target.checked;
                    stored.set(HYMT_CONTEXT_KEY, String(state.hymtContext));
                    const box = $("subtitle-hymt-context");
                    if (box) box.checked = state.hymtContext;
                  },
                }),
                "Include previous lines (slower)"),
              h("p", {className: "small muted"}, "Runs local tencent/Hy-MT2-1.8B on the GPU worker. No API key needed."))
            : h("div", {className: "column", style: "gap:5px"},
              h("label", {className: "field"}, "Gemini model",
                h("select", {
                  onchange: (event) => {
                    stored.set(TRANSLATION_MODEL_KEY, event.target.value);
                    const sel = $("subtitle-model");
                    if (sel) sel.value = event.target.value;
                  },
                }, (state.boot.subtitle_models || []).map((name) => h("option", {
                  value: name,
                  selected: name === (stored.get(TRANSLATION_MODEL_KEY) || (state.boot.subtitle_models || [])[0]),
                }, name)))),
              h("p", {className: "small muted"}, "Uses System Gemini key or server GEMINI_API_KEY.")),
        ),
      );

      const cues = cueKey && Array.isArray(state.subtitleCues) && !state.subtitleCuesLoading ? state.subtitleCues : [];
      const previewIdx = state.subtitlePreviewCueIdx ?? 0;
      const previewCue = cues[previewIdx];
      const previewWordIdx = state.subtitlePreviewWordIdx ?? Math.floor((previewCue?.words?.length || 0) / 2);
      const activeSource = sourceBadge(activeTake && !activeTake.missing ? activeTake : null);
      const isMediaScene = activeScene.kind === "media";
      const centerCol = h("div", {className: "sub-studio-col"},
        h("div", {className: "row"},
          h("h3", {}, `Scene ${String(activeScene.number).padStart(2, "0")} · ${activeScene.title}`),
          h("span", {className: `sub-pill ${activeSource.cls}`}, activeSource.label),
          h("div", {className: "grow"}),
          state.boot.gpu
            ? button(
              activeTake?.subtitle_analyzed ? "Re-transcribe audio" : "Transcribe audio",
              () => startSubtitles(true, {sceneId: activeScene.id, takeId: activeTake.id}),
              "btn sm",
              {
                id: "studio-transcribe-take",
                disabled: !activeTake || activeTake.missing || busy,
                title: "Transcribe and word-align speech from this scene's audio on GPU",
              },
            )
            : null,
          button("Re-translate take", async () => {
            await translateScene();
            state.subtitleCuesKey = null;
            if (state.panel === "subtitles") renderInspector();
          }, "btn sm", {disabled: !activeTake?.subtitles || activeTake.missing}),
          button(isMediaScene ? "Clear subtitles" : "Reset to prompt", async () => {
            if (!activeTake) return;
            const data = await act(() => request("DELETE", boardUrl(`/takes/${activeTake.id}/subtitles`)),
              isMediaScene ? "Cleared clip subtitles." : "Reset take subtitles to prompt estimate.");
            if (data) {
              state.subtitleCuesKey = null;
              applyBoard(data);
              renderInspector();
            }
          }, "btn sm", {disabled: !activeTake || activeTake.missing || busy || (isMediaScene && !activeTake.subtitle_analyzed && !activeTake.subtitles)}),
        ),
        activeTake?.subtitle_error
          ? h("p", {className: "note"}, activeTake.subtitle_error)
          : null,
        state.subtitleCuesLoading
          ? h("p", {className: "muted small"}, "Loading cues…")
          : !activeTake || activeTake.missing
            ? h("p", {className: "muted small"}, isMediaScene
              ? "Prepare this video clip first to transcribe, translate, and edit its subtitles."
              : "Generate or select a take for this scene to inspect and edit its subtitles.")
            : !cues.length
              ? h("p", {className: "muted small"}, isMediaScene
                ? "This clip has no dialogue cues yet. Click Transcribe audio (or Align audio on GPU) to extract subtitles from its audio."
                : "This take has no dialogue cues yet. Tag dialogue in <d>…</d> or run GPU audio alignment.")
              : [
                ...cues.map((cue, idx) => h("div", {className: "sub-cue-card"},
                  h("div", {className: "sub-cue-head"},
                    h("span", {className: "sub-pill ready mono"},
                      `#${String(idx + 1).padStart(2, "0")} · ${formatCueTime(cue.start)} → ${formatCueTime(cue.end)}`),
                    h("span", {className: "small muted"},
                      cue.words?.length ? `Word-aligned · ${cue.words.length} words` : "Line-level timing")),
                  h("div", {className: "sub-cue-inputs"},
                    h("label", {className: "field"}, "Original",
                      h("input", {
                        type: "text",
                        value: cue.text || "",
                        oninput: (event) => { cue.text = event.target.value; },
                      })),
                    h("label", {className: "field"}, `Translation (${language})`,
                      h("input", {
                        type: "text",
                        value: cue.translation || "",
                        placeholder: `Enter ${language} translation…`,
                        oninput: (event) => { cue.translation = event.target.value; },
                      }))),
                  cue.words?.length
                    ? h("div", {className: "sub-word-chips"},
                      h("span", {className: "small muted"}, "Aligned words:"),
                      ...cue.words.slice(0, 24).map((w, wIdx) => h("button", {
                        type: "button",
                        className: "sub-word-chip",
                        "data-active": idx === previewIdx && wIdx <= previewWordIdx ? "true" : "false",
                        title: `Preview karaoke timing at ${Number(w.start).toFixed(2)}s`,
                        onclick: () => {
                          state.subtitlePreviewCueIdx = idx;
                          state.subtitlePreviewWordIdx = wIdx;
                          renderInspector();
                        },
                      },
                        h("span", {}, w.text),
                        h("span", {className: "mono"}, `${Number(w.start).toFixed(2)}s`))))
                    : null)),
                h("div", {className: "row"},
                  h("p", {className: "small muted grow"}, "Saving preserves word timings whenever the words still match."),
                  button("Save cue edits", async () => {
                    const data = await act(() => request("PUT", boardUrl(`/takes/${activeTake.id}/subtitles`), {
                      cues: cues.map((c) => ({start: c.start, end: c.end, text: c.text, translation: c.translation})),
                      language,
                    }), "Saved subtitle edits.");
                    if (data) {
                      state.subtitleCuesKey = null;
                      applyBoard(data);
                      renderInspector();
                    }
                  }, "btn primary sm", {disabled: busy})),
              ],
      );

      const layout = state.subtitleLayout || "bilingual";
      const size = Number(state.subtitleSize || 100);
      const exportSummary = `${state.burnSubtitles ? "Burned ASS" : "Soft SRT"} · ${layout} · ${size}%`;
      const previewOrig = (previewCue?.text || "Sample dialogue caption line").trim();
      const previewTrans = (previewCue?.translation || `(${language} translation preview)`).trim();
      const previewWords = previewCue?.words?.length
        ? previewCue.words.map((w) => w.text)
        : previewOrig.split(/\s+/).filter(Boolean);
      const highlightCount = Math.min(previewWords.length, Math.max(1, (state.subtitlePreviewWordIdx ?? Math.floor(previewWords.length / 2)) + 1));
      const pastText = previewWords.slice(0, highlightCount).join(" ") + (highlightCount < previewWords.length ? " " : "");
      const restText = previewWords.slice(highlightCount).join(" ");
      const origFontPx = size === 85 ? "12.5px" : size === 120 ? "17px" : "14.5px";
      const transFontPx = size === 85 ? "10.5px" : size === 120 ? "14px" : "12px";
      const showOrigRow = layout === "original" || layout === "bilingual";
      const showTransRow = layout === "translated" || layout === "bilingual";
      const liveCaptionMonitor = h("div", {className: "sub-live-preview", "aria-label": "Live caption appearance preview"},
        h("div", {className: "sub-live-top"},
          h("span", {className: "sub-live-tag mono"}, state.burnSubtitles ? "ASS BURN-IN" : "SOFT SRT TRACK"),
          h("span", {className: "sub-live-tag mono"}, `${size}% · ${layout}`)),
        h("div", {className: state.subtitleBackdrop === false ? "sub-live-caption no-backdrop" : "sub-live-caption"},
          showOrigRow ? h("div", {className: "sub-live-orig", style: `font-size:${origFontPx}`},
            state.subtitleKaraoke !== false
              ? [h("span", {className: "sub-live-past"}, pastText), restText]
              : previewOrig) : null,
          showTransRow ? h("div", {className: "sub-live-trans", style: `font-size:${transFontPx}`}, previewTrans) : null));
      const rightCol = h("div", {className: "sub-studio-col"},
        h("h3", {}, "Live Monitor & Export"),
        liveCaptionMonitor,
        h("div", {className: "column", style: "gap:5px"},
          h("span", {className: "small muted"}, "Delivery mode"),
          h("div", {className: "sub-segmented"},
            button("Soft track (SRT)", () => {
              state.burnSubtitles = false;
              const box = $("burn-subtitles");
              if (box) box.checked = false;
              renderInspector();
            }, "", {"aria-pressed": String(!state.burnSubtitles)}),
            button("Burned-in (ASS)", () => {
              state.burnSubtitles = true;
              const box = $("burn-subtitles");
              if (box) box.checked = true;
              renderInspector();
            }, "", {"aria-pressed": String(Boolean(state.burnSubtitles))})),
          h("span", {className: "small muted"}, state.burnSubtitles
            ? "Renders styled ASS captions into video pixels via FFmpeg libass."
            : "Muxes switchable SRT tracks into MP4 without re-encoding captions.")),
        h("div", {className: "column", style: "gap:5px"},
          h("span", {className: "small muted"}, "Caption rows"),
          h("div", {className: "sub-segmented"},
            button("Original", () => { state.subtitleLayout = "original"; renderInspector(); }, "",
              {"aria-pressed": String(layout === "original")}),
            button("Bilingual", () => { state.subtitleLayout = "bilingual"; renderInspector(); }, "",
              {"aria-pressed": String(layout === "bilingual")}),
            button("Translated", () => { state.subtitleLayout = "translated"; renderInspector(); }, "",
              {"aria-pressed": String(layout === "translated")}))),
        h("div", {className: "sub-card-box"},
          h("div", {className: "row"},
            h("strong", {className: "small"}, "Caption appearance"),
            h("span", {className: "mono small muted"}, `${size}%`)),
          h("div", {className: "sub-segmented"},
            ...[85, 100, 120].map((pct) => button(`${pct}%`, () => {
              state.subtitleSize = pct;
              renderInspector();
            }, "", {"aria-pressed": String(size === pct)}))),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: state.subtitleKaraoke !== false,
              onchange: (event) => { state.subtitleKaraoke = event.target.checked; renderInspector(); },
            }),
            "Karaoke word highlight (#8ee6cf)"),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: state.subtitleBackdrop !== false,
              onchange: (event) => { state.subtitleBackdrop = event.target.checked; renderInspector(); },
            }),
            "Dark caption backdrop box")),
        h("div", {className: "sub-card-box"},
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: Boolean(state.exportTranslation),
              onchange: (event) => {
                state.exportTranslation = event.target.checked;
                stored.set("h3-storyboard-translate-subtitles", String(state.exportTranslation));
                const box = $("export-translation");
                if (box) box.checked = state.exportTranslation;
              },
            }),
            `Auto-translate missing (${language}) on export`),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: Boolean(state.includeOutdated),
              onchange: (event) => { state.includeOutdated = event.target.checked; },
            }),
            "Include out-of-date scenes")),
        h("div", {className: "sub-card-box"},
          h("div", {className: "row"},
            h("strong", {className: "small"}, "Export full-story subtitles"),
            h("span", {className: "mono small muted"}, `${captioned.length}/${withTake.length} scenes`)),
          h("span", {className: "small muted"},
            "Timeline-shifted across all scenes with continuation overlaps trimmed."),
          h("div", {className: "chips"},
            h("a", {
              className: "btn sm",
              href: downloadUrl("srt"),
              download: `${state.board.name || "storyboard"}.srt`,
              title: "Download full story subtitles as SRT",
            }, "Full .srt"),
            h("a", {
              className: "btn sm",
              href: downloadUrl("vtt"),
              download: `${state.board.name || "storyboard"}.vtt`,
              title: "Download full story subtitles as WebVTT (with word timestamps)",
            }, "Full .vtt"),
            h("a", {
              className: "btn sm",
              href: downloadUrl("ass"),
              download: `${state.board.name || "storyboard"}.ass`,
              title: "Download full story styled ASS subtitles (matching size, karaoke, and backdrop)",
            }, "Full .ass"))),
        h("div", {className: "sub-card-box"},
          h("div", {className: "row"},
            h("span", {className: "small muted"}, "Video export spec"),
            h("strong", {className: "mono small"}, exportSummary)),
          h("div", {className: "chips"},
            button("Export MP4", exportToMedia, "btn primary sm", {disabled: busy}))),
      );

      const targetSelect = h("select", {
        "aria-label": "Subtitle Studio target language",
        onchange: (event) => {
          state.board.subtitle_language = event.target.value;
          const barSel = $("subtitle-language");
          if (barSel) barSel.value = event.target.value;
          state.subtitleCuesKey = null;
          queueSave("PUT", boardUrl("/subtitle-settings"), "subtitle_language", event.target.value);
          renderPreview();
          renderInspector();
        },
      }, (state.boot.subtitle_languages || []).map((name) => h("option", {value: name, selected: name === language}, name)));

      return [
        panelHead("Subtitle Studio"),
        h("div", {className: "sub-studio-head-meta"},
          h("span", {className: "stat-pill mono small"},
            `${alignedCount}/${withTake.length} aligned · ${promptCount} prompt-est. · ${translatedCount}/${captioned.length} ${language}`),
          h("label", {className: "field subtitle-language"}, "Target", targetSelect),
          h("div", {className: "grow"}),
          h("span", {className: "stat-pill mono small"}, exportSummary)),
        h("div", {className: "sub-studio-grid"}, leftCol, centerCol, rightCol),
      ];
    };
    const writerForm = () => {
      const banner = window.H3PageCommon?.activeLlmBanner
        ? window.H3PageCommon.activeLlmBanner(state.boot?.global_llm, {
            note: "Story expansion, per-scene prompt enhancement, and LLM subtitle translation use the global LLM configured in System.",
          })
        : h("p", {className: "small muted"}, `Active LLM: ${state.boot?.global_llm?.summary || "Configured in System"}`);
      return h("details", {open: true},
        h("summary", {}, "Prompt writer"),
        h("div", {className: "details-body"}, banner));
    };

    const applyProfileNow = async () => {
      state.confirmProfile = false;
      const skipResolution = Boolean(state.skipProfileResolution);
      const data = await act(() => request("POST", boardUrl("/profile"), {skip_resolution: skipResolution}),
        skipResolution
          ? "Applied your current MiniMax H3 settings (kept storyboard resolution). Scenes made with the old ones are out of date."
          : "Applied your current MiniMax H3 settings. Scenes made with the old ones are out of date.");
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
      const mediaVideoScenes = scenes().filter((item) => item.kind === "media" && item.video?.clip?.width && item.video?.clip?.height);
      const resolutionCard = mediaVideoScenes.length ? (() => {
        const selectedId = mediaVideoScenes.some((item) => item.id === state.resolutionSceneId)
          ? state.resolutionSceneId
          : mediaVideoScenes[0].id;
        state.resolutionSceneId = selectedId;
        const chosen = mediaVideoScenes.find((item) => item.id === selectedId) || mediaVideoScenes[0];
        const [targetW, targetH] = chosen.video.grid_size || [chosen.video.clip.width, chosen.video.clip.height];
        const [curW, curH] = chosen.video.canvas || [];
        const alreadySame = targetW === curW && targetH === curH;
        const picker = h("select", {
          id: "settings-video-resolution-scene",
          onchange: (event) => {
            state.resolutionSceneId = event.target.value;
            renderInspector();
          },
        }, mediaVideoScenes.map((item) => {
          const [gw, gh] = item.video.grid_size || [item.video.clip.width, item.video.clip.height];
          return h("option", {value: item.id, selected: item.id === selectedId},
            `Scene ${String(item.number).padStart(2, "0")} · ${item.title} (${gw}×${gh})`);
        }));
        return h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "Match resolution from video scene"),
          h("label", {className: "field"}, "Video scene", picker),
          h("div", {className: "row"},
            button(
              alreadySame ? `Already ${targetW}×${targetH}` : `Set storyboard to ${targetW}×${targetH}`,
              () => matchResolution(chosen.id, targetW, targetH),
              "btn sm",
              {id: "settings-apply-video-resolution", disabled: Boolean(state.run?.active) || alreadySame},
            )),
          h("p", {className: "small muted"},
            "Aligns the storyboard canvas to the selected video scene's resolution (nearest 32px grid). Scenes made at the old size will need preparing or generating again."));
      })() : null;
      return [
        panelHead("Storyboard settings"),
        state.board.settings && h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "MiniMax H3 Generation Profile"),
          h("p", {className: "small mono muted"}, state.board.settings)),
        resolutionCard,
        h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "Post-generation automation"),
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
          )),
        state.boot.gpu && (() => {
          const confirmText = () => state.skipProfileResolution
            ? `Applying your current MiniMax H3 settings (keeping this storyboard's resolution) will mark ${state.board.done} generated scene(s) out of date.`
            : `Applying your current MiniMax H3 settings will mark ${state.board.done} generated scene(s) out of date.`;
          const hintText = () => state.skipProfileResolution
            ? "Keep this storyboard's current resolution. Scenes made with the old settings will need generating again."
            : "Scenes made with the old settings will need generating again.";
          const note = state.confirmProfile
            ? h("p", {}, confirmText())
            : h("p", {className: "small muted"}, hintText());
          return [
            button("Use my current MiniMax H3 settings", () => {
              if (state.board.done > 0 && !state.confirmProfile) {
                state.confirmProfile = true;
                renderInspector();
                return;
              }
              applyProfileNow();
            }),
            h("label", {className: "check-label"},
              h("input", {
                type: "checkbox",
                id: "skip-profile-resolution",
                checked: state.skipProfileResolution,
                onchange: (event) => {
                  state.skipProfileResolution = event.target.checked;
                  note.textContent = state.confirmProfile ? confirmText() : hintText();
                },
              }),
              "Skip resolution"),
            state.confirmProfile ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Apply MiniMax H3 settings"},
              note,
              button("Apply settings", applyProfileNow, "btn primary"),
              button("Cancel", () => { state.confirmProfile = false; renderInspector(); }))
              : note,
          ];
        })(),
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
              h("div", {className: "row"},
                h("span", {}, "Disk usage"),
                button("Calculate", () => loadStorage?.(), "btn sm")));
          }
          const total = Math.max(1, Number(storage.total_bytes || 0));
          const unusedBytes = Math.max(0, Number(storage.unused_take_bytes || 0));
          const usedBytes = Math.max(0, total - unusedBytes);
          const usedPct = Math.round((usedBytes / total) * 100);
          const unusedPct = Math.max(0, 100 - usedPct);
          const unusedNote = storage.unused_takes > 0
            ? ` · ${formatBytes(storage.unused_take_bytes)} in ${storage.unused_takes} unused take${storage.unused_takes === 1 ? "" : "s"}`
            : " · no unused takes";
          return h("div", {className: "storage-summary small"},
            h("div", {className: "row"},
              h("strong", {}, `Disk usage · ${formatBytes(storage.total_bytes)}`),
              h("span", {className: "mono muted"}, `${storage.total_takes} take${storage.total_takes === 1 ? "" : "s"}${unusedNote}`)),
            h("div", {className: "storage-meter", "aria-hidden": "true"},
              h("div", {className: "storage-meter-used", style: `width:${usedPct}%`}),
              unusedPct > 0 ? h("div", {className: "storage-meter-unused", style: `width:${unusedPct}%`}) : null));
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
      subtitleTranslator,
      translationOptions,
      bindSubtitleControls,
      subtitlesStudioPanel,
      writerForm,
      settingsPanel,
    };
  };
  globalThis.H3StoryboardPanels = {createStoryboardPanels};
})();
