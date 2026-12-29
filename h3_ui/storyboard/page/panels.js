// Cast & Project Media, Versions, Auto-render batch queue, and Storyboard settings panels.
(() => {
  const createStoryboardPanels = (ctx) => {
    const {
      state, h, $, button, chip, toast, stored, act, request, boardUrl,
      scenes, scene, closePanel, applyBoard, adoptBoard, flush, ensureSaved, dirty,
      openBoard, showStart, pickFiles, openLibrary, collectProjectMedia,
      projectMediaForKind, browseGlobalMedia, posterImg, queueSave,
      renderPreview, renderInspector, renderTopbar, translateScene, translateBoard,
      syncSubtitleVisibility, getRichSubtitleOptions, applyRichSubtitleOptions, startAuto, stopAuto, resumeAuto, loadStorage,
      startSubtitles, interrupt, exportToMedia, shownTake, savedTranslation, matchResolution,
      pendingTranslations, translationKey, bulkTranslations, bulkTranslationKey,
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
          if (ensureSaved && !(await ensureSaved("save version"))) return;
          else if (!ensureSaved) await flush();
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
                if (ensureSaved && !(await ensureSaved("restore version"))) return;
                else if (!ensureSaved) await flush();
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
      const retryCheck = h("input", {type: "checkbox", checked: Boolean(state.autoRetry),
        onchange: (event) => { state.autoRetry = event.target.checked; }});
      const renderButton = button("", () => startAuto({
        qc_retry: Boolean(state.autoRetry),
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
          h("label", {className: "check-label"}, transCheck, "Translate subtitles on export"),
          h("label", {className: "check-label"}, retryCheck, "Retry scenes scoring below 55/100 once")),
        h("p", {className: "small muted"}, "Retries use saved scores or send clips and prompts to Gemini Decision for review. Retrying a scene also regenerates its continuations and uses extra GPU time."),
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
    const SubtitleKit = window.H3SubtitleKit;
    const subtitleLanguage = () => {
      const language = state.board.subtitle_language;
      const supported = state.boot.subtitle_languages || ["English"];
      return supported.includes(language) ? language : supported[0];
    };
    const subtitleGpu = () => Boolean(state.boot?.gpu || state.boot?.subtitles_gpu);
    const subtitleTranslator = () => SubtitleKit
      ? SubtitleKit.resolveTranslator({
        translators: state.boot?.subtitle_translators || [],
        gpu: subtitleGpu(),
        saved: state.subtitleTranslator || "",
      })
      : (state.subtitleTranslator || "llm");
    const subtitleModel = () => {
      const models = state.boot?.subtitle_models || [];
      return SubtitleKit ? SubtitleKit.resolveModel({models}) : (models[0] || "");
    };
    const translationOptions = () => {
      const translator = subtitleTranslator();
      return SubtitleKit
        ? SubtitleKit.buildTranslationOptions({
          language: subtitleLanguage(),
          translator,
          model: subtitleModel(),
          includeContext: Boolean(state.hymtContext),
        })
        : {language: subtitleLanguage(), translator};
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

      const options = getRichSubtitleOptions();
      const { layout, size, style: subStyle, opacity } = options;
      const downloadUrl = (ext) => {
        const qs = new URLSearchParams({ translation: language, layout });
        if (ext === "ass") {
          qs.set("size", String(size));
          qs.set("karaoke", String(options.karaoke));
          qs.set("backdrop", String(opacity > 0));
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
        ? "Transcribe all on GPU"
        : forceAlign
          ? "Re-transcribe all on GPU"
          : `Transcribe all on GPU (${pendingAlign})`;
      const bulk = bulkTranslations?.get(bulkTranslationKey?.(state.board.id, language));
      const bulkBtnLabel = bulk?.running
        ? `Translating (${bulk.done}/${bulk.total})…`
        : missingTrans
          ? `Translate missing (${missingTrans}) → ${language}`
          : `Re-translate all (${language})`;

      const leftCol = h("div", {className: "sub-studio-col"},
        h("h3", {}, "Scenes & Batch"),
        h("div", {className: "sub-card-box"},
          subtitleGpu()
            ? (busy && state.run?.kind === "subtitles"
              ? button("Interrupt transcription", interrupt, "btn danger sm")
              : button(alignBtnLabel, () => startSubtitles(forceAlign), forceAlign ? "btn sm" : "btn sm quiet", {
                id: "studio-align-subtitles",
                disabled: busy || !withTake.length,
              }))
            : h("p", {className: "small muted"}, "Audio transcription runs on the GPU endpoint."),
          button(
            bulkBtnLabel,
            async () => {
              await translateBoard();
              state.subtitleCuesKey = null;
              if (state.panel === "subtitles") renderInspector();
            },
            "btn sm",
            {id: "studio-translate-board", disabled: !captioned.length || Boolean(bulk?.running)},
          ),
          bulk?.error ? h("p", {className: "small muted"}, bulk.error) : null,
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
        SubtitleKit.renderTranslatorPicker({
          gpu: subtitleGpu(),
          translators: state.boot?.subtitle_translators || [],
          models: state.boot?.subtitle_models || [],
          globalLlmSummary: state.boot?.global_llm?.summary || "",
          translator,
          model: subtitleModel(),
          includeContext: Boolean(state.hymtContext),
          onChange: (next) => {
            state.subtitleTranslator = next.translator;
            state.hymtContext = Boolean(next.includeContext);
            if (state.panel === "subtitles") renderInspector();
          },
          classes: {
            box: "sub-card-box",
            header: "row",
            seg: "sub-segmented",
            badge: "sub-pill",
            badgeLocal: "sub-pill aligned",
            field: "",
            fieldWrap: "field",
            check: "check-label small",
            note: "small muted",
          },
        }),
      );

      const cues = cueKey && Array.isArray(state.subtitleCues) && !state.subtitleCuesLoading ? state.subtitleCues : [];
      const previewIdx = state.subtitlePreviewCueIdx ?? 0;
      const previewCue = cues[previewIdx];
      const previewWordIdx = state.subtitlePreviewWordIdx ?? Math.floor((previewCue?.words?.length || 0) / 2);
      const activeSource = sourceBadge(activeTake && !activeTake.missing ? activeTake : null);
      const isMediaScene = activeScene.kind === "media";
      const activeTransPending = Boolean(
        activeTake && !activeTake.missing && pendingTranslations?.has(translationKey?.(state.board.id, activeTake, language)),
      );
      const activeHasTrans = Boolean(activeTake?.subtitles && savedTranslation(activeTake, language));
      const centerCol = h("div", {className: "sub-studio-col"},
        h("div", {className: "row"},
          h("h3", {}, `Scene ${String(activeScene.number).padStart(2, "0")} · ${activeScene.title}`),
          h("span", {className: `sub-pill ${activeSource.cls}`}, activeSource.label),
          h("div", {className: "grow"}),
          subtitleGpu()
            ? button(
              activeTake?.subtitle_analyzed ? "Re-transcribe" : "Transcribe",
              () => startSubtitles(true, {sceneId: activeScene.id, takeId: activeTake.id}),
              "btn sm",
              {
                id: "studio-transcribe-take",
                disabled: !activeTake || activeTake.missing || busy,
                title: "Transcribe and word-align speech from this scene's audio on GPU",
              },
            )
            : null,
          button(
            activeTransPending ? "Translating…" : activeHasTrans ? "Re-translate" : "Translate",
            async () => {
              await translateScene();
              state.subtitleCuesKey = null;
              if (state.panel === "subtitles") renderInspector();
            },
            "btn sm",
            {id: "studio-translate-take", disabled: !activeTake?.subtitles || activeTake.missing || activeTransPending},
          ),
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
                    (options.show_speaker || cue.speaker || (options.show_avatar && options.avatar_mode === "per_speaker")) ? h("label", {className: "field"}, "Speaker",
                      h("input", {
                        type: "text",
                        value: cue.speaker || "",
                        placeholder: "Narrator",
                        oninput: (event) => { cue.speaker = event.target.value; },
                      })) : null,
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
                      cues: cues.map((c) => ({start: c.start, end: c.end, speaker: c.speaker || "", text: c.text, translation: c.translation})),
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

      const RS = globalThis.H3RichSubtitles;
      const RSUI = globalThis.H3RichSubtitleUI;
      const styleLabel = (RS?.DIALOGUE_STYLE_OPTIONS?.find((o) => o.id === subStyle)?.label) || subStyle;
      const hasAvatar = options.show_avatar && (options.avatar_mode === "per_speaker"
        ? Object.values(options.speaker_avatars || {}).some(Boolean) : options.avatar_id);
      const useAss = subStyle === "classic" && !hasAvatar;
      const burnKind = useAss ? "Burned ASS" : `Burned ${styleLabel}`;
      const exportSummary = `${state.burnSubtitles ? burnKind : "Soft SRT"} · ${layout} · ${size}%`;
      const previewOrig = (previewCue?.text || "Sample dialogue caption line").trim();
      const previewTrans = (previewCue?.translation || `(${language} translation preview)`).trim();
      const previewSpeaker = (previewCue?.speaker || "").trim();
      const previewWords = previewCue?.words?.length
        ? previewCue.words
        : previewOrig.split(/\s+/).filter(Boolean).map((w, i, arr) => ({
            text: w,
            start: (previewCue?.start || 0) + i * 0.35,
            end: (previewCue?.start || 0) + (i + 1) * 0.35,
          }));
      const wordIdx = Math.min(Math.max(0, previewWords.length - 1), state.subtitlePreviewWordIdx ?? Math.floor(previewWords.length / 2));
      const sampleTime = previewWords[wordIdx] ? (Number(previewWords[wordIdx].start) + 0.05) : 0.5;
      const previewCanvas = h("canvas", {
        width: 640,
        height: 220,
        style: "width:100%;height:auto;display:block;border-radius:8px;background:linear-gradient(135deg,#182032,#0c111d);",
        "aria-label": "Rich subtitle canvas preview",
      });
      if (RS) {
        const ctx2d = previewCanvas.getContext("2d");
        const sampleLine = RS.buildStoryboardLines([{
          speaker: previewSpeaker,
          text: previewOrig,
          translation: previewTrans,
          start: 0,
          end: 99,
          words: previewWords,
        }], layout, {
          bilingual_order: options.bilingual_order,
          auto_split: options.auto_split,
          style: subStyle,
        })[0];
        if (ctx2d && sampleLine) {
          const puppets = new Map();
          const r = RS.createUnifiedSubtitleRenderer({
            puppets,
            video: {
              subtitle_style: subStyle,
              subtitle_size: size,
              dialogue_opacity: opacity,
              karaoke: options.karaoke,
              secondary_size: options.secondary_size,
              secondary_karaoke: options.secondary_karaoke,
              show_speaker: Boolean(options.show_speaker),
              default_speaker: options.default_speaker,
              show_avatar: Boolean(hasAvatar),
              avatar_size: options.avatar_size,
            },
            width: 640,
            height: 220,
            fps: 30,
            live: true,
          });
          const selected = { index: previewIdx, line: sampleLine };
          const scene = { cast: [], activeLines: [selected], primaryLine: selected, sounds: [] };
          r(ctx2d, sampleTime, scene);
          const avatar = globalThis.H3PodcastAvatar;
          if (hasAvatar && avatar?.loadPuppet) {
            const lines = RS.buildStoryboardLines(cues, layout, {
              bilingual_order: options.bilingual_order,
              auto_split: options.auto_split,
              style: subStyle,
            });
            const map = RS.videoAvatarMap(options);
            const time = previewCue ? Math.max(previewCue.start, Math.min(sampleTime, previewCue.end - 0.001)) : sampleTime;
            const frame = RS.computeStageCast(lines.length ? lines : [sampleLine], map, time, subStyle, {avatarHold: options.avatar_hold});
            const ids = new Set(frame.cast.map(entry => entry.avatarId));
            Promise.allSettled([...ids].map(async id => {
              const puppet = await avatar.loadPuppet(id, "/avatar/api", true);
              if (puppet) puppets.set(id, puppet);
            })).then(() => {
              if (!previewCanvas.isConnected || !puppets.size) return;
              ctx2d.clearRect(0, 0, 640, 220);
              r(ctx2d, time, frame);
            });
          }
        }
      }
      const liveCaptionMonitor = h("div", {className: "sub-live-preview", "aria-label": "Live caption appearance preview"},
        h("div", {className: "sub-live-top"},
          h("span", {className: "sub-live-tag mono"}, state.burnSubtitles ? `${styleLabel.toUpperCase()} BURN-IN` : "SOFT SRT TRACK"),
          h("span", {className: "sub-live-tag mono"}, `${size}% · ${opacity}% · ${layout}`)),
        previewCanvas);
      const richControlsNode = RSUI ? RSUI.renderRichSubtitleControls({
        options,
        speakerNames: cues.map(cue => cue.speaker),
        avatarApiBase: "/avatar/api",
        translation: {
          enabled: true,
          display: layout,
          label: "Caption rows",
          segClass: "sub-segmented",
          showDisplayMode: true,
          showOrder: true,
          showSecondarySize: true,
        },
        onChange: applyRichSubtitleOptions,
      }) : null;
      const refinerNode = (activeTake && cues.length && SubtitleKit?.renderRefinerPanel)
        ? h("div", {className: "sub-card-box"}, SubtitleKit.renderRefinerPanel({
          hasTranslations: cues.some((c) => Boolean(String(c?.translation || "").trim())),
          wordAligned: cues.some((c) => Array.isArray(c?.words) && c.words.length > 0),
          canRevert: Boolean(state.subtitleRefineBackup && state.subtitleRefineBackup.takeId === activeTake.id),
          busy: Boolean(busy || state.subtitleRefining),
          statusText: state.subtitleRefineStatus || "",
          onRefine: async ({target, preset, instruction, allow_split}) => {
            state.subtitleRefining = true;
            state.subtitleRefineStatus = "Refining subtitles with LLM…";
            state.subtitleRefineBackup = {
              takeId: activeTake.id,
              language,
              cues: cues.map((c) => ({...c})),
            };
            renderInspector();
            try {
              const data = await act(() => request("POST", boardUrl(`/takes/${activeTake.id}/subtitles/refine`), {
                language: language || undefined,
                target,
                preset,
                instruction,
                allow_split,
              }), {quiet: true});
              if (data) {
                const rr = data.refine_result || {};
                state.subtitleRefineStatus = `Refined (${rr.changed_count ?? 0} changed${rr.split_count ? `, ${rr.split_count} split` : ""}).`;
                state.subtitleCuesKey = null;
                applyBoard(data);
              }
            } finally {
              state.subtitleRefining = false;
              renderInspector();
            }
          },
          onRevert: async () => {
            const backup = state.subtitleRefineBackup;
            if (!backup || backup.takeId !== activeTake.id) return;
            const data = await act(() => request("PUT", boardUrl(`/takes/${activeTake.id}/subtitles`), {
              language: backup.language || undefined,
              cues: backup.cues,
            }), {quiet: true});
            if (data) {
              state.subtitleRefineBackup = null;
              state.subtitleRefineStatus = "Reverted to pre-refinement subtitles.";
              state.subtitleCuesKey = null;
              applyBoard(data);
              renderInspector();
            }
          },
        }))
        : null;
      const rightCol = h("div", {className: "sub-studio-col"},
        h("h3", {}, "Live Monitor & Export"),
        liveCaptionMonitor,
        h("div", {className: "column", style: "gap:5px"},
          h("span", {className: "small muted"}, "Delivery mode"),
          h("div", {className: "sub-segmented"},
            button("Soft track (SRT)", () => {
              state.burnSubtitles = false;
              renderInspector();
            }, "", {"aria-pressed": String(!state.burnSubtitles)}),
            button("Burned-in video", () => {
              state.burnSubtitles = true;
              renderInspector();
            }, "", {"aria-pressed": String(Boolean(state.burnSubtitles))})),
          h("span", {className: "small muted"}, state.burnSubtitles
            ? (useAss
              ? "Burns Classic captions into video pixels via fast FFmpeg libass."
              : `Burns ${styleLabel} rich captions into video pixels via single-pass overlay.`)
            : "Muxes switchable SRT tracks into MP4 without re-encoding captions.")),
        h("div", {className: "sub-card-box"},
          h("div", {className: "row"},
            h("strong", {className: "small"}, "Rich subtitle style"),
            h("span", {className: "mono small muted"}, `${styleLabel} · ${size}%`)),
          richControlsNode),
        refinerNode,
        h("div", {className: "sub-card-box"},
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              checked: Boolean(state.exportTranslation),
              onchange: (event) => {
                state.exportTranslation = event.target.checked;
                stored.set("h3-storyboard-translate-subtitles", String(state.exportTranslation));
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
          state.subtitleCuesKey = null;
          queueSave("PUT", boardUrl("/subtitle-settings"), "subtitle_language", event.target.value);
          renderPreview();
          renderInspector();
        },
      }, (state.boot.subtitle_languages || []).map((name) => h("option", {value: name, selected: name === language}, name)));
      const anyCaptioned = captioned.length > 0 || Boolean(activeTake?.subtitles && !activeTake.missing);
      const anyTranslated = translatedCount > 0 || activeHasTrans;
      return [
        panelHead("Subtitle Studio"),
        h("div", {className: "sub-studio-head-meta"},
          h("span", {className: "stat-pill mono small"},
            `${alignedCount}/${withTake.length} aligned · ${promptCount} prompt-est. · ${translatedCount}/${captioned.length} ${language}`),
          h("label", {className: "field subtitle-language"}, "Target", targetSelect),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              id: "studio-show-subtitles",
              checked: state.showSubtitles,
              disabled: !anyCaptioned,
              onchange: (event) => syncSubtitleVisibility(event.target.checked),
            }),
            "Show subtitles"),
          h("label", {className: "check-label small"},
            h("input", {
              type: "checkbox",
              id: "studio-show-translation",
              checked: state.showSubtitles && state.showTranslation && anyTranslated,
              disabled: !state.showSubtitles || !anyTranslated,
              onchange: (event) => {
                state.showTranslation = event.target.checked;
                renderPreview();
                renderInspector();
              },
            }),
            "Show translation"),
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
      state.confirmResolution = false;
      state.resolutionDraft = null;
      const skipResolution = Boolean(state.skipProfileResolution);
      const data = await act(() => request("POST", boardUrl("/profile"), {skip_resolution: skipResolution}),
        skipResolution
          ? "Applied your current MiniMax H3 settings (kept storyboard resolution). Scenes made with the old ones are out of date."
          : "Applied your current MiniMax H3 settings. Scenes made with the old ones are out of date.");
      if (data) applyBoard(data);
    };

    const RESOLUTION_TIER_LABELS = {draft: "Draft (768p)", fast: "Fast (1088p)", large: "Large (1440p)"};
    const FALLBACK_RESOLUTIONS = [
      {tier: "draft", label: "16:9 · 1376×768", width: 1376, height: 768},
      {tier: "draft", label: "9:16 · 768×1376", width: 768, height: 1376},
      {tier: "draft", label: "1:1 · 768×768", width: 768, height: 768},
      {tier: "fast", label: "16:9 · 1920×1088", width: 1920, height: 1088},
      {tier: "fast", label: "9:16 · 1088×1920", width: 1088, height: 1920},
      {tier: "fast", label: "1:1 · 1088×1088", width: 1088, height: 1088},
      {tier: "large", label: "16:9 · 2560×1440", width: 2560, height: 1440},
      {tier: "large", label: "9:16 · 1440×2560", width: 1440, height: 2560},
    ];
    const snap32 = (value) => {
      const n = Number(value);
      if (!Number.isFinite(n)) return null;
      return Math.max(256, Math.min(4096, Math.round(n / 32) * 32));
    };

    const applyResolutionNow = async (width, height) => {
      state.confirmResolution = false;
      await flush();
      const hadDone = state.board.done > 0;
      const message = hadDone
        ? `Storyboard resolution set to ${width}×${height}. Scenes made at the old size are out of date.`
        : `Storyboard resolution set to ${width}×${height}.`;
      const data = await act(() => request("PUT", boardUrl("/resolution"), {width, height}), message);
      if (data) {
        state.resolutionDraft = null;
        applyBoard(data);
      }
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
      const canvasResolutionCard = (() => {
        const [curW, curH] = Array.isArray(state.board.canvas) && state.board.canvas.length === 2
          ? state.board.canvas.map(Number)
          : [1376, 768];
        if (!state.resolutionDraft || state.resolutionDraft.boardId !== state.board.id) {
          state.resolutionDraft = {boardId: state.board.id, width: curW, height: curH};
        }
        const draft = state.resolutionDraft;
        const presets = Array.isArray(state.boot?.resolutions) && state.boot.resolutions.length
          ? state.boot.resolutions
          : FALLBACK_RESOLUTIONS;
        const presetKey = (w, h) => `${w}x${h}`;
        const matchesPreset = (w, h) => presets.some((p) => p.width === w && p.height === h);
        const busy = Boolean(state.run?.active);

        const targetSize = () => {
          const w = snap32(draft.width);
          const hVal = snap32(draft.height);
          return w && hVal ? [w, hVal] : null;
        };
        const currentTarget = targetSize();
        const isSame = Boolean(currentTarget && currentTarget[0] === curW && currentTarget[1] === curH);

        const presetSelect = h("select", {
          id: "settings-resolution-preset",
          disabled: busy,
          onchange: (event) => {
            const value = event.target.value;
            if (value === "custom") return;
            const [w, hVal] = value.split("x").map(Number);
            if (w && hVal) {
              state.resolutionDraft = {boardId: state.board.id, width: w, height: hVal};
              state.confirmResolution = false;
              renderInspector();
            }
          },
        }, [
          ...["draft", "fast", "large"].map((tier) => {
            const items = presets.filter((p) => p.tier === tier);
            if (!items.length) return null;
            return h("optgroup", {label: RESOLUTION_TIER_LABELS[tier] || tier},
              items.map((p) => h("option", {
                value: presetKey(p.width, p.height),
                selected: p.width === Number(draft.width) && p.height === Number(draft.height),
              }, p.label)));
          }).filter(Boolean),
          h("option", {
            value: "custom",
            selected: !matchesPreset(Number(draft.width), Number(draft.height)),
          }, `Custom (${draft.width || curW}×${draft.height || curH})`),
        ]);

        const applyBtn = button(
          !currentTarget
            ? "Invalid resolution"
            : isSame
              ? `Already ${curW}×${curH}`
              : `Set resolution to ${currentTarget[0]}×${currentTarget[1]}`,
          () => {
            const size = targetSize();
            if (!size || (size[0] === curW && size[1] === curH)) return;
            if (state.board.done > 0 && !state.confirmResolution) {
              state.confirmResolution = true;
              state.confirmProfile = false;
              state.confirmClearTakes = false;
              state.confirmDeleteBoard = false;
              renderInspector();
              return;
            }
            return applyResolutionNow(size[0], size[1]);
          },
          "btn sm",
          {id: "settings-apply-resolution", disabled: busy || !currentTarget || isSame},
        );

        const syncControls = () => {
          const w = Number(widthInput.value);
          const hVal = Number(heightInput.value);
          state.resolutionDraft = {boardId: state.board.id, width: w, height: hVal};
          state.confirmResolution = false;
          presetSelect.value = matchesPreset(w, hVal) ? presetKey(w, hVal) : "custom";
          const next = targetSize();
          const sameNow = Boolean(next && next[0] === curW && next[1] === curH);
          applyBtn.disabled = busy || !next || sameNow;
          applyBtn.textContent = !next
            ? "Invalid resolution"
            : sameNow
              ? `Already ${curW}×${curH}`
              : `Set resolution to ${next[0]}×${next[1]}`;
        };

        const widthInput = h("input", {
          id: "settings-resolution-width",
          type: "number",
          min: 256,
          max: 4096,
          step: 32,
          value: String(draft.width),
          disabled: busy,
          oninput: syncControls,
        });
        const heightInput = h("input", {
          id: "settings-resolution-height",
          type: "number",
          min: 256,
          max: 4096,
          step: 32,
          value: String(draft.height),
          disabled: busy,
          oninput: syncControls,
        });
        const swapBtn = button("⇄", () => {
          state.resolutionDraft = {boardId: state.board.id, width: draft.height, height: draft.width};
          state.confirmResolution = false;
          renderInspector();
        }, "btn sm quiet resolution-swap", {
          id: "settings-resolution-swap",
          title: "Swap width and height",
          "aria-label": "Swap width and height",
          disabled: busy,
        });

        const confirmSize = currentTarget || [curW, curH];
        return h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "Resolution"),
          h("label", {className: "field"}, "Preset", presetSelect),
          h("div", {className: "resolution-inputs"},
            h("label", {className: "field"}, "Width", widthInput),
            swapBtn,
            h("label", {className: "field"}, "Height", heightInput)),
          h("div", {className: "row"}, applyBtn),
          state.confirmResolution ? h("div", {className: "confirm", role: "alertdialog", "aria-label": "Change storyboard resolution"},
            h("p", {}, `Changing the resolution to ${confirmSize[0]}×${confirmSize[1]} will mark ${state.board.done} generated scene(s) out of date.`),
            button("Apply resolution", () => applyResolutionNow(confirmSize[0], confirmSize[1]), "btn primary"),
            button("Cancel", () => { state.confirmResolution = false; renderInspector(); }))
            : h("p", {className: "small muted"},
              "Snaps to the nearest 32px grid. Changing resolution marks scenes made at the old size out of date."));
      })();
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
      const backendInfo = state.board.h3_backend || null;
      const backendCard = backendInfo ? (() => {
        const busy = Boolean(state.run?.active);
        const curMode = backendInfo.mode || "auto";
        const choices = Array.isArray(backendInfo.choices) && backendInfo.choices.length
          ? backendInfo.choices
          : [{label: "Auto", value: "auto"}, {label: "Tela", value: "tela"}, {label: "ComfyUI", value: "comfyui"}];
        const segBar = h("div", {className: "segmented three", role: "group", "aria-label": "MiniMax H3 execution backend"},
          choices.map((opt) => chip(opt.label, curMode === opt.value, async () => {
            if (curMode === opt.value) return;
            const data = await act(
              () => request("POST", boardUrl("/h3-backend"), {mode: opt.value}),
              `Execution backend set to ${opt.label}.`,
            );
            if (data) applyBoard(data, {keepInspector: true});
          }, {disabled: busy})));
        const countsParts = [];
        if (backendInfo.tela_scenes > 0) countsParts.push(`⚡ ${backendInfo.tela_scenes} scene${backendInfo.tela_scenes === 1 ? "" : "s"} on Tela`);
        if (backendInfo.comfy_scenes > 0) countsParts.push(`🧩 ${backendInfo.comfy_scenes} scene${backendInfo.comfy_scenes === 1 ? "" : "s"} on ComfyUI`);
        if (backendInfo.blocked_scenes > 0) countsParts.push(`⚠ ${backendInfo.blocked_scenes} blocked in Tela-only mode`);
        const caps = backendInfo.capabilities || {};
        const fallbackReasons = Array.isArray(backendInfo.fallback_reasons)
          ? backendInfo.fallback_reasons.filter(Boolean)
          : [];
        return h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "MiniMax H3 Execution Backend"),
          segBar,
          h("p", {className: "small mono"}, countsParts.join(" · ") || backendInfo.hardware_note || ""),
          fallbackReasons.length && curMode !== "comfyui"
            ? h("p", {className: "small muted"}, `ComfyUI reason: ${fallbackReasons.join(" · ")}`)
            : null,
          h("p", {className: "small muted"},
            "Auto runs Opening, Fresh cut, and Continuing (22/39/56-frame overlap via native --extend) scenes on Tela C++ (sm_120, ~2.5×–2.8× faster), adapts legacy ComfyUI VAEs/profiles automatically, and falls back to ComfyUI only for ComfyUI-exclusive nodes."),
          (caps.supported || caps.comfyui_only) ? h("details", {className: "backend-caps-details"},
            h("summary", {className: "small"}, "What Tela supports vs ComfyUI"),
            h("div", {className: "backend-caps-lists"},
              caps.supported ? h("div", {},
                h("strong", {className: "small"}, "⚡ Supported on Tela"),
                h("ul", {className: "small muted"}, caps.supported.map((line) => h("li", {}, line)))) : null,
              caps.comfyui_only ? h("div", {},
                h("strong", {className: "small"}, "🧩 Runs on ComfyUI"),
                h("ul", {className: "small muted"}, caps.comfyui_only.map((line) => h("li", {}, line)))) : null)) : null);
      })() : null;
      return [
        panelHead("Storyboard settings"),
        backendCard,
        state.board.settings && h("div", {className: "settings-card"},
          h("span", {className: "settings-card-title"}, "MiniMax H3 Generation Profile"),
          h("p", {className: "small mono muted"}, state.board.settings)),
        canvasResolutionCard,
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
          state.confirmResolution = false;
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
          state.confirmResolution = false;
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
      subtitlesStudioPanel,
      writerForm,
      settingsPanel,
    };
  };
  globalThis.H3StoryboardPanels = {createStoryboardPanels};
})();
