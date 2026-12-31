"use strict";
// The Image page. The server owns the draft, every model's options and their policy; this draws what it answers.
(() => {
  const API = "/image/api";
  const {$, h, createClient, createToast, seg, multiSeg: sharedMultiSeg, rangeOf, presetText, openStudio: sharedOpenStudio, activeLlmBanner, watchGlobalLlm} = globalThis.H3PageCommon;
  const {request, post} = createClient(API);
  const {toast, guard} = createToast();
  const multiSeg = (node, options, current, pick, extra = {}) =>
    sharedMultiSeg(node, options, current, pick, {onEmpty: () => toast("Keep at least one model selected.", true), ...extra});
  const openStudio = (task, label) => sharedOpenStudio(task, label, toast);

  const RECENT_KEY = "h3:image-recent-models";
  const loadRecentEngines = () => {
    try {
      const raw = localStorage.getItem(RECENT_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.filter((id) => typeof id === "string") : [];
    } catch {
      return [];
    }
  };
  const saveRecentEngines = (ids) => {
    try {
      localStorage.setItem(RECENT_KEY, JSON.stringify(ids));
    } catch { /* Ignore storage restrictions. */ }
  };

  const app = {boot: null, s: null, runs: {}, progress: [], take: 0, suggestion: null, previous: null,
               enhanceNote: "", polling: false, pickerOpen: false, modelFilter: "all", modelQuery: "",
               recentEngines: loadRecentEngines()};

  const take = (answer) => {
    if (!answer) return;
    if (answer.state) app.s = answer.state;
    if (answer.runs && answer.runs.generate?.id !== app.runs.generate?.id) {
      app.progress = [];
      app.take = 0;
    }
    if (answer.runs) app.runs = answer.runs;
    if (answer.progress) app.progress = answer.progress;
    // A writer may finish before the first poll, so its answer is taken wherever it arrives.
    const written = app.runs.enhance;
    if (app.enhancePending && written && !written.active) {
      app.enhancePending = false;
      app.enhanceNote = "";
      if (written.suggestion) app.suggestion = {text: written.suggestion, original: written.original};
    }
    render();
    if (Object.values(app.runs).some((run) => run?.active)) poll();
  };
  const change = guard(async (action, changes = {}, name) => {
    // A settings response contains the draft too. Flush the text before asking
    // for it, so a slow blur save cannot be overtaken by the settings request.
    await saveDraft();
    take(await post("/settings", {action, changes, name}));
  });
  const changeWriter = guard(async (changes) => {
    await saveDraft();
    take(await post("/writer", {changes}));
  });
  const saveUi = (patch) => {
    app.s.ui = {...app.s.ui, ...patch};
    post("/ui", {ui: app.s.ui}).catch(() => { /* Remembering the open group is a convenience. */ });
  };
  const engine = () => app.boot.engines.find((item) => item.id === app.s.engine);

  const isAvailable = (item) => Boolean(item) && (app.s?.api_availability?.[item.id] ?? item.available !== false);
  const categoryOf = (item) => item?.category || (item?.api ? "api" : "local");
  const canEditOf = (item) => item?.can_edit !== false;
  const taglineOf = (item) => item?.tagline || item?.description || "";
  const highlightsOf = (item) => Array.isArray(item?.highlights) ? item.highlights : [];
  const recordRecent = (id) => {
    if (!id) return;
    const next = [id, ...app.recentEngines.filter((item) => item !== id)].slice(0, 4);
    if (next.length === app.recentEngines.length && next.every((item, idx) => item === app.recentEngines[idx])) return;
    app.recentEngines = next;
    saveRecentEngines(next);
  };
  const matchingEngines = () => {
    const query = app.modelQuery.trim().toLowerCase();
    return app.boot.engines.filter((item) => {
      if (app.modelFilter === "local" && categoryOf(item) !== "local") return false;
      if (app.modelFilter === "api" && categoryOf(item) !== "api") return false;
      if (app.modelFilter === "edit" && !canEditOf(item)) return false;
      if (!query) return true;
      const categoryWords = categoryOf(item) === "api" ? "cloud api" : "local gpu";
      const haystack = [item.label, item.id, taglineOf(item), ...highlightsOf(item), categoryWords].join(" ").toLowerCase();
      return haystack.includes(query);
    });
  };
  const selectEngine = (id) => {
    recordRecent(id);
    app.pickerOpen = false;
    $("model-drawer").hidden = true;
    $("model-picker-btn").setAttribute("aria-expanded", "false");
    queueFit();
    change("engine", {engine: id});
  };
  const openPicker = () => {
    app.pickerOpen = true;
    renderModelPicker();
    queueFit();
    $("model-search").focus();
  };
  const closePicker = (returnFocus = false) => {
    if (!app.pickerOpen) return;
    app.pickerOpen = false;
    renderModelPicker();
    queueFit();
    if (returnFocus) $("model-picker-btn").focus();
  };
  const togglePicker = () => (app.pickerOpen ? closePicker(false) : openPicker());
  const renderModelCard = (item) => {
    const selected = item.id === app.s.engine;
    const available = isAvailable(item);
    const badges = [];
    if (selected) badges.push(h("span", {class: "chip good", text: "Active"}));
    if (!available) badges.push(h("span", {class: "chip warn", text: "Not available"}));
    badges.push(h("span", {class: "chip", text: canEditOf(item) ? "Edit" : "Gen only"}));
    if (item.gated) badges.push(h("span", {class: "chip warn", text: "HF token"}));
    const description = taglineOf(item) || (!available ? (item.credentials_hint || "") : "");
    const tags = highlightsOf(item).map((tag) => h("span", {class: "chip", text: tag}));
    return h("button", {
      type: "button",
      class: available ? "model-card" : "model-card unavailable",
      "data-engine": item.id,
      "aria-pressed": String(selected),
      title: available ? "" : (item.credentials_hint || ""),
      onclick: () => selectEngine(item.id),
    },
      h("div", {class: "model-card-head"},
        h("span", {class: "model-card-title", text: item.label}),
        h("span", {class: "model-card-badges"}, badges),
      ),
      description ? h("span", {class: "model-card-desc", text: description}) : null,
      tags.length ? h("span", {class: "model-card-tags"}, tags) : null,
    );
  };
  const renderModelPicker = () => {
    const active = engine() || app.boot.engines[0];
    const available = active ? isAvailable(active) : true;
    const trigger = $("model-picker-btn");
    trigger.setAttribute("aria-expanded", String(app.pickerOpen));
    trigger.title = active ? (available ? taglineOf(active) : (active.credentials_hint || "")) : "";
    $("model-picker-name").textContent = active ? active.label : "";
    const badge = $("model-picker-badge");
    badge.textContent = !active ? "" : !available ? "Not available" : categoryOf(active) === "api" ? "Cloud API" : "Local GPU";
    badge.className = !available ? "chip warn" : categoryOf(active) === "api" ? "chip" : "chip good";
    const meta = $("model-picker-meta");
    if (active && active.can_edit !== undefined) {
      meta.hidden = false;
      meta.textContent = canEditOf(active) ? "Gen + Edit" : "Gen only";
    } else {
      meta.hidden = true;
      meta.textContent = "";
    }
    $("model-drawer").hidden = !app.pickerOpen;
    if (!app.pickerOpen) return;

    const total = app.boot.engines.length;
    const localCount = app.boot.engines.filter((item) => categoryOf(item) === "local").length;
    const apiCount = app.boot.engines.filter((item) => categoryOf(item) === "api").length;
    const editCount = app.boot.engines.filter((item) => canEditOf(item)).length;
    const filters = [[`All (${total})`, "all"]];
    if (localCount > 0) filters.push([`Local GPU (${localCount})`, "local"]);
    if (apiCount > 0) filters.push([`Cloud API (${apiCount})`, "api"]);
    if (editCount > 0 && total > 1) filters.push([`Edit capable (${editCount})`, "edit"]);
    if (!filters.some(([, id]) => id === app.modelFilter)) app.modelFilter = "all";
    seg($("model-filters"), filters, app.modelFilter, (value) => {
      app.modelFilter = value;
      renderModelPicker();
      queueFit();
    });
    if (document.activeElement !== $("model-search") && $("model-search").value !== app.modelQuery) {
      $("model-search").value = app.modelQuery;
    }

    const byId = new Map(app.boot.engines.map((item) => [item.id, item]));
    const recentItems = app.recentEngines.map((id) => byId.get(id)).filter(Boolean);
    const showRecent = !app.modelQuery.trim() && total > 3 && recentItems.length >= 2;
    const recentNode = $("model-recent");
    recentNode.hidden = !showRecent;
    if (showRecent) {
      recentNode.replaceChildren(
        h("span", {class: "model-recent-label", text: "Recent"}),
        ...recentItems.map((item) => h("button", {
          type: "button",
          "aria-pressed": String(item.id === app.s.engine),
          title: isAvailable(item) ? taglineOf(item) : (item.credentials_hint || ""),
          text: item.label,
          onclick: () => selectEngine(item.id),
        })),
      );
    } else {
      recentNode.replaceChildren();
    }

    const matches = matchingEngines();
    if (!matches.length) {
      $("model-sections").replaceChildren(
        h("div", {class: "model-empty"},
          h("p", {text: "No image models match the current filter or search."}),
          h("button", {
            type: "button",
            class: "btn compact",
            text: "Reset filters",
            onclick: () => {
              app.modelFilter = "all";
              app.modelQuery = "";
              $("model-search").value = "";
              renderModelPicker();
              queueFit();
              $("model-search").focus();
            },
          }),
        ),
      );
      return;
    }

    const sections = [
      ["Local GPU", "Runs on your ComfyUI GPU", matches.filter((item) => categoryOf(item) === "local")],
      ["Cloud API", "Hosted API models", matches.filter((item) => categoryOf(item) === "api")],
    ].filter(([, , items]) => items.length > 0);
    $("model-sections").replaceChildren(...sections.map(([title, subtitle, items]) =>
      h("section", {class: "model-section", "aria-label": title},
        h("div", {class: "model-section-head"},
          h("span", {class: "model-section-title", text: title}),
          h("span", {class: "model-section-sub", text: subtitle}),
        ),
        h("div", {class: "model-grid"}, items.map(renderModelCard)),
      ),
    ));
  };

  // Controls ----------------------------------------------------------------
  const commitOf = (field) => (value) => field.store === "writer" ? changeWriter({[field.name]: value}) : change("edit", {[field.name]: value});
  const control = (field) => {
    const commit = commitOf(field);
    const {kind, label, value, disabled} = field;
    if (kind === "bool") return [seg(h("div", {class: "seg", role: "group", "aria-label": label}), [["Off", false], ["On", true]], Boolean(value), commit, {disabled})];
    if (kind === "choices") return [multiSeg(h("div", {class: "seg wrap", role: "group", "aria-label": label}), field.choices, value, commit, {disabled})];
    if (kind === "choice") {
      const long = field.choices.length > 4 || field.choices.reduce((sum, [name]) => sum + name.length, 0) > 44;
      if (!long) return [seg(h("div", {class: "seg", role: "group", "aria-label": label}), field.choices, value, commit, {disabled})];
      const index = field.choices.findIndex(([, choice]) => choice === value);
      return [h("select", {class: "field", "aria-label": label, disabled, onchange: (event) => commit(field.choices[Number(event.target.value)][1])},
        index < 0 ? h("option", {value: "", selected: true, text: "Not set"}) : null,
        field.choices.map(([name], position) => h("option", {value: String(position), selected: position === index, text: name})))];
    }
    if (kind === "int" || kind === "num") {
      return [h("input", {class: "field num mono", type: "text", inputMode: "decimal", value: String(value), disabled, "aria-label": label,
        onchange: async (event) => {
          const input = event.target;
          const sent = input.value;
          const parsed = Number(sent);
          if (sent.trim() === "" || !Number.isFinite(parsed)) {
            toast(`${label} must be a number.`, true);
            input.value = String(value);
            return;
          }
          await commit(parsed);
          if (input.value === sent) input.value = String(app.s.options[field.name]);
        }}), rangeOf(field) ? h("span", {class: "small muted", text: rangeOf(field)}) : null];
    }
    if (kind === "area") return [h("textarea", {class: "field area", rows: 3, value: value ?? "", placeholder: field.placeholder, disabled, "aria-label": label, onchange: (event) => commit(event.target.value)})];
    return [h("input", {class: "field text", type: kind === "password" ? "password" : "text", value: value ?? "", placeholder: field.placeholder, autocomplete: "off",
                        disabled, "aria-label": label, onchange: (event) => commit(event.target.value)})];
  };
  const fineRow = (field) => h("div", {class: "fine-row"},
    h("div", {class: "about"},
      h("span", {class: "label"}, field.label,
        field.changed ? h("span", {class: "chip warn", text: `preset: ${presetText(field)}`}) : null,
        field.note ? h("span", {class: "chip", text: field.note}) : null),
      field.hint ? h("span", {class: "hint", text: field.hint}) : null),
    h("div", {class: "control"}, control(field)));

  // Fine-tune ---------------------------------------------------------------
  const groupsShown = () => app.boot.groups.map((group, index) =>
    [index, index === 1 && app.s.engine === "gpt_image" ? ["Size", "Exact width and height."] : group])
    .filter(([index]) => app.s.fields.some((field) => field.group === index));
  const openGroup = (index) => {
    saveUi({fine: true, group: index});
    render();
    $("fine").scrollIntoView({block: "nearest", behavior: "smooth"});
  };
  const renderFine = () => {
    const open = Boolean(app.s.ui.fine);
    const total = Object.values(app.s.changed).reduce((sum, count) => sum + count, 0);
    $("fine-count").hidden = !total;
    $("fine-count").textContent = `${total} changed`;
    $("fine-toggle").setAttribute("aria-expanded", String(open));
    $("fine").hidden = !open;
    if (!open) return;
    const shown = groupsShown();
    const wanted = Number(app.s.ui.group) || 0;
    const [group, [title, detail]] = shown.find(([index]) => index === wanted) || shown[0];
    $("fine-line").textContent = `${engine().label} settings, grouped by what they change. A preset sets them; they stay editable.`;
    // An open list or a half-made click in Fine-tune survives redraws that change nothing here.
    const drawn = JSON.stringify([app.s.engine, group, app.s.changed, app.s.global_llm?.summary, app.s.fields.filter((field) => field.group === group)]);
    if ($("fine").dataset.drawn === drawn) return;
    $("fine").dataset.drawn = drawn;
    $("fine-nav").replaceChildren(...shown.map(([index, [label]]) => h("button", {
      type: "button", "aria-pressed": String(index === group), onclick: () => { saveUi({group: index}); render(); },
    }, label, app.s.changed[index] ? h("span", {class: "chip warn", "aria-hidden": "true", text: String(app.s.changed[index])}) : null)));
    $("fine-title").textContent = title;
    $("fine-detail").textContent = detail;
    const groupFields = app.s.fields.filter((field) => field.group === group);
    const rows = group === 4
      ? [
          activeLlmBanner(app.s.global_llm, {
            note: "Prompt suggestions use the global LLM configured in System.",
            onFallback: toast,
          }),
          ...groupFields.filter((field) => field.name === "review").map(fineRow),
        ]
      : groupFields.map(fineRow);
    if (app.s.engine === "h3" && group === 0 && app.s.options.image__backend === "Pruna P-H3-Image") {
      rows.push(h("div", {class: "fine-row"},
        h("div", {class: "about"}, h("span", {class: "label", text: "Model and performance"}),
          h("span", {class: "hint", text: "P-H3-Image runs 8 steps, Euler and CFG 1 on the model profile and performance settings of the MiniMax H3 page."})),
        h("div", {class: "control"}, h("button", {type: "button", class: "btn", text: "Open MiniMax H3", onclick: () => openStudio("Video", "MiniMax H3")}))));
    }
    $("fine-rows").replaceChildren(...rows);
  };

  // Images to edit ----------------------------------------------------------
  const upload = guard(async (files) => {
    const pictures = [...files].filter((file) => file.type.startsWith("image/"));
    if (!pictures.length) return toast("Add image files here.", true);
    const form = new FormData();
    pictures.forEach((file) => form.append("files", file));
    return take(await post("/references/upload", form, {form: true}));
  });
  const openLibrary = guard(async () => {
    const dialog = $("library");
    const grid = h("div", {class: "library-grid"});
    const load = guard(async (query) => {
      const {items} = await request("GET", `/library?query=${encodeURIComponent(query)}&limit=60`);
      grid.replaceChildren(...items.map((item) => h("button", {type: "button", title: item.caption, onclick: guard(async () => {
        take(await post("/references/library", {source: item.path}));
        toast("Added to the images to edit.");
      })}, h("img", {src: item.thumb, alt: item.caption, loading: "lazy"}))));
      if (!items.length) grid.replaceChildren(h("p", {class: "small muted", text: "No pictures match."}));
    });
    dialog.replaceChildren(
      h("div", {class: "row between"}, h("h2", {text: "Media library"}), h("button", {type: "button", class: "btn quiet", text: "Done", onclick: () => dialog.close()})),
      h("input", {class: "field", type: "search", placeholder: "Filename, tags or settings", "aria-label": "Search pictures", oninput: (event) => load(event.target.value)}),
      grid);
    dialog.showModal();
    await load("");
  });
  const insertTag = (tag) => {
    // FLUX 3 names its references in Layout boxes; the other models name them in the prompt.
    const layout = app.s.engine === "flux3";
    if (layout) $("layout-box").open = true;
    const area = layout ? $("layout") : $("prompt");
    const start = area.selectionStart ?? area.value.length, end = area.selectionEnd ?? area.value.length;
    const before = area.value.slice(0, start), after = area.value.slice(end);
    area.focus();
    area.setRangeText((before && !/\s$/.test(before) ? " " : "") + tag + (/^\s/.test(after) ? "" : " "), start, end, "end");
    if (layout) autosave(); else promptEdited();
  };
  const move = guard(async (from, to) => take(await post("/references/move", {from, to})));
  const renderReferences = () => {
    const items = app.s.references;
    $("reference-count").textContent = items.length ? `${items.length} added` : "";
    $("clear-references").hidden = !items.length;
    const hardMask = app.s.hosted_task?.value === "hard_mask";
    const drawn = JSON.stringify([items.map((item) => [item.path, item.tag]), Boolean(app.s.separate?.value), app.s.engine, hardMask]);
    if ($("reference-list").dataset.drawn !== drawn) $("reference-list").replaceChildren(...items.map((item, index) => h("div", {class: "pic"},
      h("img", {class: "thumb", src: item.url, alt: `Image ${index + 1}`}),
      h("div", {class: "body"},
        h("div", {class: "row tightrow"}, h("strong", {class: "small", text: `Image ${index + 1}`}),
          hardMask && index === 0 ? h("span", {class: "chip good", text: "base image"})
          : hardMask && index === 1 ? h("span", {class: "chip warn", text: "mask (white = edit)"})
          : index === 0 && !app.s.separate?.value ? h("span", {class: "chip good", text: "edit target"}) : null),
        h("span", {class: "small muted detail", text: item.detail}),
        h("div", {class: "row tightrow"},
          item.tag ? h("button", {type: "button", class: "btn compact tag", text: `+ ${item.tag}`, title: app.s.engine === "flux3" ? "Add this name to Layout boxes" : "Add this name to the prompt", onclick: () => insertTag(item.tag)}) : null,
          h("button", {type: "button", class: "btn compact", text: "Up", "aria-label": `Move image ${index + 1} up`, disabled: index === 0, onclick: () => move(index, index - 1)}),
          h("button", {type: "button", class: "btn compact", text: "Down", "aria-label": `Move image ${index + 1} down`, disabled: index === items.length - 1, onclick: () => move(index, index + 1)}),
          h("button", {type: "button", class: "btn compact quiet", text: "Remove", "aria-label": `Remove image ${index + 1}`, onclick: guard(async () => take(await post("/references/remove", {index})))}))))));
    $("reference-list").dataset.drawn = drawn;
    const separate = app.s.separate;
    $("separate").replaceChildren(separate ? h("label", {class: "check"},
      h("input", {type: "checkbox", checked: Boolean(separate.value), onchange: (event) => change("edit", {[separate.name]: event.target.checked})}),
      h("span", {}, h("strong", {text: separate.label}), h("span", {class: "hint", text: separate.hint}))) : "");
    $("guidance").textContent = app.s.guidance;
  };

  // Output ------------------------------------------------------------------
  // What a model without presets samples with, where the others show their preset.
  const SAMPLING = {
    h3: "MiniMax H3 Image (Official): 6 steps, CFG 1, native 16 MP and up to 16 reference images.",
    flux3: "Distilled models run 16 steps at CFG 1; Base models run 50 steps at CFG 4.",
    fibo2: "Dev runs 30 steps at CFG 5. Edit Turbo edits in 4 steps and needs Edit.",
    ideogram46: "Ideogram 4.6 Dev runs 12 steps (no CFG) with optional Magic Prompt and Edit Snapback.",
    gpt_image: "GPT Image runs at 1920×1088 or 1088×1920. Primary and failback each allow 2 requests/min per model.",
  };
  const sizeChoice = () => {
    const tiers = app.boot.sizes[app.s.engine] || [];
    for (const [index, tier] of tiers.entries()) {
      const found = tier.sizes.find((size) => size.width === app.s.width && size.height === app.s.height);
      if (found) return {ratio: found.ratio, tier: index};
    }
    return {ratio: "Custom", tier: -1};
  };
  const pickSize = (ratio, tier) => {
    const tiers = app.boot.sizes[app.s.engine] || [];
    if (ratio === "Custom" || tier < 0) return openGroup(1);
    const size = tiers[tier].sizes.find((item) => item.ratio === ratio);
    if (!size) return toast(`${ratio} has no ${tiers[tier].label} size.`, true);
    return change("resolution", {}, size.name);
  };
  const changeBackend = guard(async (mode) => take(await post("/backend", {mode})));

  const renderBackendRouting = (busy = false) => {
    const box = $("backend-box");
    if (!box) return;
    const routing = app.s.backend_routing;
    box.hidden = !routing;
    if (!routing) return;
    const choices = app.boot.h3_backend || [["Auto", "auto"], ["Tela", "tela"], ["ComfyUI", "comfyui"]];
    seg($("image-backend"), choices, routing.mode || "auto", (chosen) => changeBackend(chosen), {disabled: busy});
    const isTela = routing.active_backend === "tela" && !routing.blocked;
    const pillClass = routing.blocked ? "chip warn" : isTela ? "chip good" : "chip";
    const pillText = routing.blocked
      ? "⚠ Tela blocked"
      : isTela
        ? "⚡ Tela sidecar"
        : "🧩 ComfyUI";
    $("backend-routing").replaceChildren(
      h("span", {class: pillClass, text: pillText}),
      h("span", {class: "small muted", text: routing.reason || routing.headline || ""}),
    );
  };

  const renderOutput = () => {
    const {preset, batch, edit_size: editSize, gpt_models: gptModels, gpt_endpoints: endpoints,
      hosted_model: hostedModel, hosted_resolution: hostedSize, hosted_aspect_ratio: hostedRatio,
      hosted_task: hostedTask, hosted_background: hostedBg, hosted_thinking: hostedThinking,
      hosted_grounding: hostedGrounding, magic_prompt: magicPrompt, expand_prompt: expandPrompt, snapback} = app.s;
    renderBackendRouting(Boolean(app.runs.generate?.active));
    $("preset-box").hidden = !preset;
    $("no-preset").hidden = Boolean(preset || hostedModel);
    if (preset) {
      seg($("preset"), preset.choices, preset.value, (value) => change("edit", {[preset.name]: value}));
      $("preset-hint").textContent = preset.hint;
    } else {
      $("no-preset-line").textContent = (app.s.engine === "h3" && app.s.options.image__backend === "Pruna P-H3-Image"
        ? "Pruna P-H3-Image runs 8 steps on your Video FL2VA profile." : SAMPLING[app.s.engine]) || "";
    }
    $("gpt-models-row").hidden = !gptModels;
    if (gptModels) {
      multiSeg($("gpt-models"), gptModels.choices, gptModels.value, (value) => change("edit", {[gptModels.name]: value}));
      $("gpt-price-hint").textContent = app.s.gpt_price_hint;
    }
    $("hosted-model-row").hidden = !hostedModel;
    if (hostedModel) {
      seg($("hosted-model"), hostedModel.choices, hostedModel.value, (value) => change("edit", {[hostedModel.name]: value}));
    }
    for (const [rowId, segId, field] of [
      ["hosted-task-row", "hosted-task", hostedTask],
      ["hosted-background-row", "hosted-background", hostedBg],
      ["hosted-thinking-row", "hosted-thinking", hostedThinking],
      ["hosted-grounding-row", "hosted-grounding", hostedGrounding],
    ]) {
      $(rowId).hidden = !field;
      if (field) {
        seg($(segId), field.choices, field.value, (value) => change("edit", {[field.name]: value}), {disabled: Boolean(field.disabled)});
      }
    }
    $("gpt-endpoints-row").hidden = !endpoints;
    if (endpoints) {
      const pick = (value) => change("edit", {[endpoints.name]: value});
      multiSeg($("gpt-endpoints"), endpoints.choices, endpoints.value, pick,
        {onEmpty: () => toast("Keep at least one endpoint selected.", true)});
      const missing = endpoints.choices.filter(([, id]) => !app.s[`${id}_available`]);
      $("gpt-endpoints-note").textContent = missing.map(([label]) => `${label} needs configuration`).join(" · ");
    }
    $("magic-prompt-row").hidden = !magicPrompt;
    if (magicPrompt) {
      seg($("magic-prompt"), [["Off", false], ["On", true]], Boolean(magicPrompt.value),
        (value) => change("edit", {[magicPrompt.name]: value}));
      $("magic-prompt").title = magicPrompt.hint || "";
      $("magic-prompt-note").textContent = magicPrompt.value
        ? "Expands short prompts into JSON locally (uses ComfyUI)"
        : "Verbatim prompt & exact quoted text (eligible for Tela)";
    }
    $("expand-prompt-row").hidden = !expandPrompt;
    if (expandPrompt) {
      seg($("expand-prompt"), [["Off", false], ["On", true]], Boolean(expandPrompt.value),
        (value) => change("edit", {[expandPrompt.name]: value}));
      $("expand-prompt").title = expandPrompt.hint || "";
      $("expand-prompt-note").textContent = expandPrompt.value
        ? "Expands short prompts locally (uses ComfyUI)"
        : "Direct prompt without local expansion (eligible for Tela)";
    }
    $("snapback-row").hidden = !snapback;
    if (snapback) {
      seg($("snapback"), [["Off", false], ["On", true]], Boolean(snapback.value),
        (value) => change("edit", {[snapback.name]: value}));
      $("snapback").title = snapback.hint || "";
      $("snapback-note").textContent = snapback.value
        ? "Preserves untouched pixels from image 1"
        : "Free generation across full canvas";
    }
    $("batch-row").hidden = !batch;
    if (batch) {
      seg($("batch"), Array.from({length: batch.maximum - batch.minimum + 1}, (_, index) => batch.minimum + index), batch.value, (value) => change("edit", {[batch.name]: value}));
      $("batch-note").textContent = app.s.engine === "gpt_image"
        ? `up to ${batch.maximum} concurrent · 2 req/min per model`
        : app.s.requests_per_minute
          ? `up to ${batch.maximum} concurrent · ${app.s.requests_per_minute} req/min shared`
          : "same inputs, a different seed each";
    }
    $("edit-size-row").hidden = !editSize;
    if (editSize) {
      seg($("edit-size"), editSize.choices, editSize.value, (value) => change("edit", {[editSize.name]: value}));
      $("edit-size").title = editSize.hint;
    }
    const tiers = app.boot.sizes[app.s.engine] || [];
    const chosen = sizeChoice();
    const ratios = [...new Set(tiers.flatMap((tier) => tier.sizes.map((size) => size.ratio)))];
    const restricted = app.s.engine === "gpt_image";
    const match = app.s.match_first_aspect;
    const matching = Boolean(match?.value);
    $("match-first-row").hidden = !match;
    $("match-first").checked = matching;
    $("match-first").onchange = match ? (event) => change("edit", {[match.name]: event.target.checked}) : null;
    $("open-size").hidden = Boolean(hostedSize) || matching;
    $("open-size").textContent = restricted ? "Exact size" : "Exact size & seed";
    const aspectDisabled = Boolean(app.s.aspect_disabled);
    if (hostedSize) {
      seg($("aspect"), hostedRatio.choices, app.s.matched_aspect_ratio || hostedRatio.value,
        (value) => change("edit", {[hostedRatio.name]: value}), {disabled: matching || aspectDisabled});
      seg($("tier"), hostedSize.choices, hostedSize.value, (value) => change("edit", {[hostedSize.name]: value}));
    } else {
      seg($("aspect"), restricted ? ratios : [...ratios, "Custom"], chosen.ratio,
        (value) => pickSize(value, Math.max(0, chosen.tier)), {disabled: matching});
      seg($("tier"), restricted ? tiers.map((tier, index) => [tier.label, index]) : [...tiers.map((tier, index) => [tier.label, index]), ["Exact dimensions", -1]], chosen.tier,
        (value) => pickSize(chosen.ratio === "Custom" ? ratios[0] : chosen.ratio, value), {disabled: matching});
    }
    const follows = editSize && editSize.value !== editSize.choices[editSize.choices.length - 1][1];
    const matchNote = matching
      ? app.s.matched_aspect_ratio ? ` · ${app.s.matched_aspect_ratio} from first image` : " · add a first image to match"
      : "";
    if (aspectDisabled && hostedSize) {
      $("resolution").replaceChildren(
        h("span", {class: "mono", text: `Target ${hostedSize.value}`}),
        ...(app.s.size_note ? [h("span", {class: "muted", text: ` · ${app.s.size_note}`})] : []),
      );
    } else {
      $("resolution").replaceChildren(h("span", {class: "mono", text: `${app.s.width} × ${app.s.height}`}),
        h("span", {class: "muted", text: ` · ${(app.s.width * app.s.height / 1e6).toFixed(1)} MP${follows ? " · this edit follows Edit size; pick a size to override it" : ""}${matchNote}`}),
        ...(app.s.size_note ? [h("span", {class: "muted", text: ` · ${app.s.size_note}`})] : []));
    }
  };

  // Prompt ------------------------------------------------------------------
  let promptTimer = null;
  let pendingDrafts = 0;
  let pendingSave = Promise.resolve();
  const saveDraft = (accepted = false) => {
    clearTimeout(promptTimer);
    promptTimer = null;
    const body = {prompt: $("prompt").value, accepted};
    if (app.s.layout) body.layout = {name: app.s.layout.name, value: $("layout").value};
    // Blur, autosave and Generate can overlap. Write their snapshots in the order taken.
    pendingDrafts += 1;
    const save = pendingSave.then(async () => {
      let answer;
      try {
        answer = await post("/prompt", body);
      } finally {
        pendingDrafts = Math.max(0, pendingDrafts - 1);
      }
      if ($("prompt").value === body.prompt && (!body.layout || $("layout").value === body.layout.value)) take(answer);
    });
    pendingSave = save.catch(() => {});
    return save;
  };
  const autosave = guard(() => saveDraft());
  const promptEdited = () => {
    app.s.prompt = $("prompt").value;
    clearTimeout(promptTimer);
    promptTimer = setTimeout(() => {
      promptTimer = null;
      autosave();
    }, 500);
    renderReadiness();
  };
  const renderPrompt = () => {
    const editing = app.s.editing;
    const promptOptional = Boolean(app.s.prompt_optional);
    $("prompt-label").textContent = promptOptional ? "Edit instruction (not used for upscale)" : editing ? "Edit instruction" : "Image prompt";
    $("prompt").placeholder = promptOptional
      ? "Direct upscale uses your reference images without a text prompt."
      : editing ? "Describe what to change and what to preserve." : "Describe the image you want to create.";
    if (document.activeElement !== $("prompt") && !promptTimer && pendingDrafts === 0 && $("prompt").value !== app.s.prompt) $("prompt").value = app.s.prompt;
    $("generate-note").hidden = editing || !app.s.guidance;
    $("generate-note").textContent = app.s.guidance;
    const run = app.runs.enhance;
    $("writer-line").textContent = app.s.can_enhance ? (app.s.global_llm?.summary || app.s.writer) : "Not available for this model";
    $("enhance").disabled = !app.s.can_enhance || Boolean(run?.active);
    $("enhance").textContent = run?.active ? "Writing…" : "Suggest a prompt";
    $("open-writer").hidden = !app.s.can_enhance;
    $("enhance-status").textContent = !app.s.can_enhance ? "" : app.enhanceNote || (app.enhanceStarted ? run?.error || run?.status : "") || (app.suggestion ? "Review the suggestion below."
      : "Drafts a prompt from your idea and images, or improves the one above. You review the suggestion before it replaces your prompt.");
    $("suggestion-box").hidden = !app.suggestion;
    $("suggestion").textContent = app.suggestion?.text || "";
    $("undo").hidden = app.previous === null;
    const layout = app.s.layout;
    $("layout-box").hidden = !layout;
    if (layout) {
      $("layout-hint").textContent = layout.hint;
      $("layout").placeholder = layout.placeholder;
      if (document.activeElement !== $("layout") && $("layout").value !== layout.value) $("layout").value = layout.value;
    }
  };

  // Runs --------------------------------------------------------------------
  const startRun = guard(async (path) => {
    await saveDraft();
    take(await post(path));
  });
  const poll = async () => {
    if (app.polling) return;
    app.polling = true;
    try {
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const before = app.runs;
        const selected = app.s.engine;
        const answer = await request("GET", "/run?engine=" + encodeURIComponent(selected));
        if (app.s.engine !== selected) continue;
        const settled = before.generate?.active && !answer.runs.generate?.active;
        const update = settled ? await request("GET", "/run?state=true") : answer;
        if (app.s.engine !== selected) continue;
        take(update);
        if (!Object.values(app.runs).some((run) => run?.active)) break;
      }
    } catch (error) {
      toast(error.message, true);
    } finally {
      app.polling = false;
    }
  };

  const renderReadiness = () => {
    const hasPrompt = app.s.prompt.trim().length > 0;
    const promptOptional = Boolean(app.s.prompt_optional);
    const steps = [];
    if (!promptOptional) steps.push(["Prompt", hasPrompt ? "done" : "now"]);
    if (app.s.editing) steps.push(["Images", app.s.references.length ? "done" : "now"]);
    $("steps").replaceChildren(...steps.map(([label, state]) => h("span", {class: `step ${state}`}, h("span", {class: "dot", "aria-hidden": "true"}), label)));
    const run = app.runs.generate;
    const ready = app.s.readiness.ready && (promptOptional || hasPrompt);
    $("readiness").textContent = run?.active ? "Working. You can keep editing the next run."
      : app.s.available === false ? app.s.readiness.message
      : !promptOptional && !hasPrompt ? "Write an image prompt or edit instruction." : app.s.readiness.message;
    $("run-label").textContent = app.s.hosted_task?.value === "upscale"
      ? "Upscale images"
      : app.s.editing ? "Edit image" : "Generate image";
    $("run").disabled = !(app.boot.gpu || engine().api) || !ready || Boolean(run?.active);
    $("stop").hidden = !run?.active;
    const status = $("run-status");
    const background = app.runs.background?.active ? (engine().api ? "Local image job running" : "Cloud image job running") : "";
    status.hidden = !background && !run?.active && !run?.error && !run?.status;
    status.className = run?.error ? "status error" : "status";
    status.textContent = [run?.error || run?.status, background].filter(Boolean).join(" · ");
  };


  // The result's prompt-fit score and tags from Gemini Decision; while one is pending the page asks again.
  let reviewTimer = null;
  const renderReview = (current) => {
    const box = $("result-review");
    const review = current?.review;
    box.hidden = !review;
    clearTimeout(reviewTimer);
    // Every result of a batch is scored on its own; keep asking while any of them is pending.
    if (current && app.s.results.images.some((item) => item.review?.status === "pending")) {
      reviewTimer = setTimeout(guard(async () => take(await request("GET", "/run?state=true"))), 4000);
    }
    if (!review) return;
    if (review.status === "pending") {
      box.replaceChildren(h("span", {class: "muted", text: "Scoring the result against the prompt…"}));
    } else if (review.status === "done") {
      box.replaceChildren(
        h("span", {class: `chip ${review.fit >= 70 ? "good" : review.fit < 45 ? "warn" : ""}`, title: "How well the result fits its prompt, scored by Gemini Decision", text: `Prompt fit ${review.fit} · ${review.label}`}),
        ...review.tags.map((tag) => h("span", {class: "chip", title: "Added to Media library tags", text: tag})));
    } else {
      box.replaceChildren(h("span", {class: "muted", title: review.error || "", text: "No prompt-fit score: the review failed."}));
    }
  };

  const renderViewer = () => {
    const run = app.runs.generate;
    const images = run?.active ? app.progress : app.s.results.images;
    app.take = Math.min(app.take, Math.max(0, images.length - 1));
    seg($("takes"), Array.from({length: Math.max(1, images.length)}, (_, index) => [
      images[index]?.svg ? `SVG ${index + 1}` : `Image ${index + 1}`, index,
    ]), app.take, (index) => { app.take = index; render(); });
    const current = images[app.take];
    const picture = $("result-image");
    if (current && (picture.dataset.path !== current.path || picture.getAttribute("src") !== current.url)) {
      // A fresh image element clears the old decoded frame immediately on selection.
      const next = h("img", {id: "result-image", alt: "Generated image", src: current.url});
      next.dataset.path = current.path;
      picture.replaceWith(next);
      $("result-link").href = current.url;
    }
    $("result-link").hidden = !current;
    $("stage-empty").hidden = Boolean(current);
    $("empty-title").textContent = run?.active ? "Making your image" : "Nothing generated yet";
    $("empty-line").textContent = run?.active ? run.status : "Write a prompt on the right, then press Generate image.";
    $("viewer-line").textContent = current ? `${images.length} ${images.length === 1 ? "image" : "images"}` : "No result yet";
    $("result-name").textContent = current?.name || "";
    renderReview(run?.active ? null : current);
    $("download").hidden = !current;
    if (current) { $("download").href = `${current.url}&download=true`; $("download").download = current.name; }
    $("use-result").hidden = !current || Boolean(current.svg) || run?.active || app.s.generate_only;
    const used = app.s.results.settings || "Settings used will appear with the generated result.";
    if ($("settings-used").dataset.html !== used) { $("settings-used").innerHTML = used; $("settings-used").dataset.html = used; }
  };

  const renderSummary = () => {
    const {preset, batch, edit_size: editSize, editing, gpt_models: gptModels, gpt_endpoints: endpoints} = app.s;
    const follows = editSize && editSize.value !== editSize.choices[editSize.choices.length - 1][1];
    const count = batch ? batch.value : 1;
    const modelsText = gptModels ? (gptModels.value || []).join(", ") : app.s.hosted_model?.value;
    const sizeLabel = app.s.aspect_disabled && app.s.hosted_resolution
      ? `Target ${app.s.hosted_resolution.value}`
      : follows ? editSize.value : `${app.s.width} × ${app.s.height}`;
    $("summary").textContent = [engine().label, preset?.value, modelsText, sizeLabel,
      `${count} ${count === 1 ? "image" : "images"}`].filter(Boolean).join(" · ");
    const chips = [editing ? `Edit · ${app.s.references.length} ${app.s.references.length === 1 ? "image" : "images"}` : "Generate"];
    if (app.s.engine === "gpt_image") {
      chips.push(`Quality ${app.s.options.gpt_image__quality || "low"}`);
      if (endpoints?.value) {
        chips.push(endpoints.choices.filter(([, id]) => endpoints.value.includes(id)).map(([label]) => label).join(" + "));
      }
      chips.push(`Max ${batch ? batch.maximum : 2} concurrent`);
    } else if (app.s.hosted_task) {
      const choiceLabel = (field) => field?.choices?.find(([, val]) => val === field.value)?.[0] || field?.value;
      if (app.s.hosted_task.value !== "standard") chips.push(choiceLabel(app.s.hosted_task));
      if (!app.s.hosted_background?.disabled && app.s.hosted_background?.value && app.s.hosted_background.value !== "auto") {
        chips.push(`${choiceLabel(app.s.hosted_background)} background`);
      }
      if (!app.s.hosted_thinking?.disabled && app.s.hosted_thinking?.value && app.s.hosted_thinking.value !== "medium") {
        chips.push(`Thinking ${choiceLabel(app.s.hosted_thinking)}`);
      }
      if (!app.s.hosted_grounding?.disabled && app.s.hosted_grounding?.value && app.s.hosted_grounding.value !== "off") {
        chips.push(choiceLabel(app.s.hosted_grounding));
      }
    } else if (!app.s.hosted_model) {
      chips.push(app.s.seed === -1 ? "Random seed" : `Seed ${app.s.seed}`);
    }
    if (app.s.magic_prompt) chips.push(app.s.magic_prompt.value ? "Magic Prompt On" : "Magic Prompt Off");
    if (app.s.expand_prompt) chips.push(app.s.expand_prompt.value ? "Expand Prompt On" : "Expand Prompt Off");
    if (app.s.snapback?.value) chips.push("Snapback");
    if (app.s.separate?.value) chips.push("Each image separately");
    if (app.s.layout?.value?.trim()) chips.push("Layout boxes");
    const chipNodes = [];
    const routing = app.s.backend_routing;
    if (routing) {
      const isTela = routing.active_backend === "tela" && !routing.blocked;
      chipNodes.push(h("span", {
        class: routing.blocked ? "chip warn" : isTela ? "chip good" : "chip",
        title: routing.reason || routing.headline || "",
        text: routing.blocked ? "⚠ Tela blocked" : isTela ? "⚡ Tela" : "🧩 ComfyUI",
      }));
    }
    chipNodes.push(...chips.map((text) => h("span", {class: "chip", text})));
    $("summary-chips").replaceChildren(...chipNodes);
  };

  const render = () => {
    if (!app.s) return;
    seg($("mode"), app.boot.modes, app.s.mode, (value) => change("mode", {mode: value}), {disabled: app.s.generate_only});
    recordRecent(app.s.engine);
    renderModelPicker();
    $("references").hidden = !app.s.editing;
    // Typing in a Fine-tune box must not lose the box to a redraw from another answer.
    const typing = $("fine-rows").contains(document.activeElement) && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
    // Each part draws on its own, so one that fails cannot freeze the others.
    let failed = null;
    for (const part of [app.s.editing && renderReferences, renderPrompt, renderOutput, renderSummary, renderReadiness, renderViewer, !typing && renderFine]) {
      try { if (part) part(); } catch (error) { console.error(error); failed = error; }
    }
    if (failed) toast(`Part of the page could not be drawn: ${failed.message}`, true);
    queueFit();
  };

  // Frame height, as on the other pages ----------------------------------
  const fitFrame = () => {
    const frame = window.frameElement;
    if (!frame) return;
    const height = Math.max(860, document.body.scrollHeight + 24);
    if (Math.abs(frame.offsetHeight - height) > 4) frame.style.height = `${height}px`;
  };
  let fitQueued = false;
  const queueFit = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => { fitQueued = false; fitFrame(); });
  };
  const refresh = guard(async () => take(await request("GET", "/run?state=true")));

  const bind = () => {
    $("file-input").addEventListener("change", (event) => { if (event.target.files?.length) upload(event.target.files); });
    $("add-upload").addEventListener("click", () => { $("file-input").value = ""; $("file-input").click(); });
    $("add-library").addEventListener("click", openLibrary);
    $("clear-references").addEventListener("click", guard(async () => take(await post("/references/clear"))));
    const drop = $("references");
    drop.addEventListener("dragover", (event) => { event.preventDefault(); $("add-upload").classList.add("over"); });
    drop.addEventListener("dragleave", () => $("add-upload").classList.remove("over"));
    drop.addEventListener("drop", (event) => {
      event.preventDefault();
      $("add-upload").classList.remove("over");
      if (event.dataTransfer?.files?.length) upload(event.dataTransfer.files);
    });
    $("prompt").addEventListener("input", promptEdited);
    $("prompt").addEventListener("blur", autosave);
    $("empty").addEventListener("click", guard(async () => {
      clearTimeout(promptTimer);
      promptTimer = null;
      await pendingSave;
      const answer = await post("/empty");
      app.suggestion = null;
      app.previous = null;
      app.enhancePending = app.enhanceStarted = false;
      app.enhanceNote = "";
      $("prompt").value = "";
      $("layout").value = "";
      $("file-input").value = "";
      take(answer);
    }));
    $("layout").addEventListener("change", autosave);
    $("run").addEventListener("click", () => { app.progress = []; app.take = 0; startRun("/generate"); });
    $("stop").addEventListener("click", guard(async () => {
      const answer = await post("/interrupt?run_id=" + encodeURIComponent(app.runs.generate.id));
      if (answer.message) toast(answer.message);
      take(answer);
    }));
    $("refresh").addEventListener("click", guard(async () => { take(await request("GET", "/run?state=true")); toast("Status refreshed."); }));
    $("restore").addEventListener("click", () => change("restore"));
    $("fine-toggle").addEventListener("click", () => { saveUi({fine: !app.s.ui.fine}); render(); });
    $("fine-close").addEventListener("click", () => { saveUi({fine: false}); render(); });
    $("open-writer").addEventListener("click", () => openGroup(4));
    $("open-model").addEventListener("click", () => openGroup(0));
    $("open-model-plain").addEventListener("click", () => openGroup(app.s.engine === "h3" ? 1 : 0));
    $("open-size").addEventListener("click", () => openGroup(1));
    $("use-result").addEventListener("click", guard(async () => {
      const current = app.s.results.images[app.take];
      if (current) take(await post("/references/use-result", {path: current.path}));
    }));
    $("enhance").addEventListener("click", guard(async () => {
      app.suggestion = null;
      app.enhanceNote = "";
      app.enhanceDraft = JSON.stringify([app.s.engine, app.s.mode, app.s.references.map((item) => item.path)]);
      await saveDraft();
      const answer = await post("/enhance");
      app.enhancePending = app.enhanceStarted = true;
      take(answer);
    }));
    $("accept").addEventListener("click", guard(async () => {
      const proposal = app.suggestion;
      if (!proposal) return undefined;
      app.suggestion = null;
      const draft = JSON.stringify([app.s.engine, app.s.mode, app.s.references.map((item) => item.path)]);
      if ($("prompt").value !== proposal.original || draft !== app.enhanceDraft) {
        app.enhanceNote = "The prompt, model or images changed. Suggest again for the current draft.";
        return render();
      }
      app.previous = proposal.original;
      app.enhanceNote = "Suggested prompt accepted.";
      $("prompt").value = proposal.text;
      app.s.prompt = proposal.text;
      return saveDraft(true);
    }));
    $("keep").addEventListener("click", () => { app.suggestion = null; app.enhanceNote = "Original prompt kept."; render(); });
    $("undo").addEventListener("click", () => {
      $("prompt").value = app.previous;
      app.s.prompt = app.previous;
      app.previous = null;
      app.enhanceNote = "";
      autosave();
    });
    watchGlobalLlm((llm) => {
      if (!app.s) return;
      app.s.global_llm = llm;
      renderPrompt();
      renderFine();
    });
    $("model-picker-btn").addEventListener("click", togglePicker);
    $("model-drawer-close").addEventListener("click", () => closePicker(true));
    $("model-search").addEventListener("input", (event) => {
      app.modelQuery = event.target.value;
      renderModelPicker();
      queueFit();
    });
    $("model-search").addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        if (app.modelQuery) {
          app.modelQuery = "";
          $("model-search").value = "";
          renderModelPicker();
          queueFit();
        } else {
          closePicker(true);
        }
        return;
      }
      if (event.key === "Enter") {
        const matches = matchingEngines();
        if (matches.length === 1) {
          event.preventDefault();
          selectEngine(matches[0].id);
        }
      }
    });
    document.addEventListener("click", (event) => {
      if (!app.pickerOpen) return;
      const target = event.target;
      if (target instanceof Node && !target.isConnected) return;
      if ($("model-drawer").contains(target) || $("model-picker-btn").contains(target)) return;
      closePicker(false);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && app.pickerOpen) {
        event.preventDefault();
        closePicker(true);
        return;
      }
      if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey) || event.repeat) return;
      event.preventDefault();
      if (!$("run").disabled) $("run").click();
    });
  };

  const start = async () => {
    if (window.frameElement) document.documentElement.dataset.framed = "true";
    new MutationObserver(queueFit).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["hidden"]});
    document.addEventListener("toggle", queueFit, true);
    window.addEventListener("resize", queueFit);
    // A frame in a hidden tab keeps its last size, so its own size can't tell it was shown again:
    // the frame element is watched from the page around it instead.
    const whenShown = (callback) => {
      let frame = null;
      try { frame = window.frameElement; } catch { /* Framed by another origin. */ }
      const isShown = () => (frame ? frame.getClientRects().length > 0 : innerWidth > 0);
      let shown = isShown();
      new (frame ? window.parent.ResizeObserver : ResizeObserver)(() => {
        const visible = isShown();
        if (visible && !shown) callback();
        shown = visible;
      }).observe(frame || document.documentElement);
    };
    // Another page may have handed over a picture while this tab was out of sight.
    whenShown(() => { if (app.s) refresh(); });
    try {
      app.boot = await request("GET", "/boot");
      bind();
      $("workshop-note").hidden = app.boot.gpu;
      $("loading").hidden = true;
      $("editor").hidden = false;
      take(app.boot);
    } catch (error) {
      $("loading").textContent = `Image couldn't open: ${error.message}`;
    }
  };
  start();
})();
