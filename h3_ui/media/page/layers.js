"use strict";
(() => {
  const {$, h} = globalThis.H3PageCommon;

  globalThis.createMediaLayers = ({API, guard, request, post, query, takeRuns, getItem, canEnhance, onLayerSaved}) => {
    let decomposition = null;
    let layerMode = "general";
    let layerResolution = 1024;
    let boxes = [];
    let dragState = null;

    const maxBoxes = () => Math.max(1, (Number($("layer-count").max) || 35) - 1);

    const updateResHint = () => {
      const count = layerMode === "bbox" ? boxes.length + 1 : $("layer-count").valueAsNumber;
      $("layer-res-hint").hidden = !(layerResolution === 1024 && count >= 13);
    };

    const updateLayerCount = () => {
      const count = $("layer-count");
      $("layer-fewer").disabled = count.valueAsNumber <= Number(count.min);
      $("layer-more").disabled = count.valueAsNumber >= Number(count.max);
      updateResHint();
    };

    const renderBoxes = () => {
      const overlay = $("decompose-bbox-overlay");
      overlay.replaceChildren();
      const drawBox = ([x1, y1, x2, y2], className, label) => {
        const rect = h("div", {className}, label);
        Object.assign(rect.style, {
          left: `${100 * x1 / 999}%`, top: `${100 * y1 / 999}%`,
          width: `${100 * (x2 - x1) / 999}%`, height: `${100 * (y2 - y1) / 999}%`,
        });
        overlay.append(rect);
      };
      boxes.forEach((entry, index) => {
        drawBox(entry.box, "bbox-rect", h("span", {className: "bbox-tag"}, String(index + 1)));
      });
      if (dragState?.draft) {
        drawBox(dragState.draft, "bbox-rect draft");
      }
      $("bbox-count").textContent = String(boxes.length);
      $("bbox-clear").disabled = boxes.length === 0;
      const list = $("bbox-list");
      list.replaceChildren(...boxes.map((entry, index) => {
        const input = h("input", {
          className: "field", type: "text", maxlength: 200,
          value: entry.label, placeholder: "Optional target label (e.g. cat figurine)",
          "aria-label": `Box ${index + 1} label`,
        });
        input.addEventListener("input", () => { entry.label = input.value; });
        const remove = h("button", {
          type: "button", className: "btn icon bbox-remove", "aria-label": `Remove box ${index + 1}`,
        }, "×");
        remove.addEventListener("click", () => {
          boxes.splice(index, 1);
          renderBoxes();
          updateResHint();
        });
        return h("div", {className: "bbox-row"},
          h("span", {className: "bbox-badge"}, String(index + 1)),
          h("div", {className: "bbox-meta"},
            h("span", {className: "bbox-coords"}, `[${entry.box.join(", ")}]`),
            input,
          ),
          remove,
        );
      }));
      updateResHint();
    };

    const setLayerMode = (mode) => {
      layerMode = mode;
      for (const btn of $("layer-mode-seg").querySelectorAll("button")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.layerMode === mode));
      }
      const isBbox = mode === "bbox";
      $("layer-count-row").hidden = isBbox;
      $("layer-plan-section").hidden = isBbox;
      $("layer-bbox-section").hidden = !isBbox;
      $("decompose-bbox-overlay").hidden = !isBbox;
      if (mode === "rigging") {
        $("layer-plan").placeholder = "Layer 1: Front Hair. ...\nLayer 2: Eyes. ...\nLayer 3: Head (Source Base). ...\nLayer 4: Background. ...";
        $("layer-plan-help").textContent = "Click Auto-plan to generate a front-to-back 2D character-rigging part plan with Gemini, or edit manually.";
      } else {
        $("layer-plan").placeholder = "Layer 1: Title and labels\nLayer 2: Foreground subject\nLayer 3: Background";
        $("layer-plan-help").textContent = "Describe each layer front to back, or click Auto-plan to draft it with Gemini.";
      }
      renderBoxes();
    };

    const setLayerResolution = (res) => {
      layerResolution = Number(res) === 512 ? 512 : 1024;
      for (const btn of $("layer-res-seg").querySelectorAll("button")) {
        btn.setAttribute("aria-pressed", String(Number(btn.dataset.layerRes) === layerResolution));
      }
      updateResHint();
    };

    const pointToNorm = (event) => {
      const rect = $("decompose-bbox-overlay").getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      const x = Math.max(0, Math.min(999, Math.round(((event.clientX - rect.left) / rect.width) * 999)));
      const y = Math.max(0, Math.min(999, Math.round(((event.clientY - rect.top) / rect.height) * 999)));
      return {x, y, px: event.clientX - rect.left, py: event.clientY - rect.top};
    };

    const autoPlanLayers = async () => {
      if (!decomposition || decomposition.pending || layerMode === "bbox") return;
      decomposition.pending = true;
      $("layer-auto-plan").disabled = $("decompose-run").disabled = $("decompose-close").disabled = true;
      $("decompose-status").textContent = layerMode === "rigging"
        ? "Planning 2D character-rigging layers with Gemini…"
        : "Planning graphic-design layers with Gemini…";
      try {
        const answer = await post("/layers/plan", {
          path: decomposition.item.path,
          layer_mode: layerMode,
          layer_count: layerMode === "rigging" ? null : $("layer-count").valueAsNumber,
        });
        $("layer-plan").value = answer.plan || "";
        if (answer.count) {
          $("layer-count").value = String(answer.count);
          updateLayerCount();
        }
        $("decompose-status").textContent = `Drafted ${answer.count} ${layerMode === "rigging" ? "rigging" : "design"} layers. Review or edit, then decompose.`;
      } catch (error) {
        $("decompose-status").textContent = error.message;
      } finally {
        decomposition.pending = false;
        $("layer-auto-plan").disabled = $("decompose-run").disabled = $("decompose-close").disabled = false;
      }
    };

    const openDecomposition = (source, method, item) => {
      decomposition = {source, method, item, pending: false};
      boxes = [];
      dragState = null;
      const count = source.paths?.length;
      $("decompose-preview-title").textContent = count ? "First selected image" : "Source image";
      $("decompose-run").textContent = count ? `Decompose ${count} images` : "Decompose image";
      $("decompose-name").textContent = item.name;
      $("decompose-size").textContent = "";
      $("decompose-source").alt = item.name;
      $("decompose-source").src = `${API}/file?${query({mode: source.mode, path: item.path})}`;
      $("decompose-status").textContent = count ? "Creates an editable result for each image in Media."
        : "Creates a new editable result in Media.";
      setLayerMode(layerMode);
      setLayerResolution(layerResolution);
      updateLayerCount();
      $("decompose-dialog").showModal();
    };
    const startDecomposition = async (event) => {
      event.preventDefault();
      if (!decomposition || decomposition.pending) return;
      if (layerMode === "bbox" && boxes.length === 0) {
        $("decompose-status").textContent = "Draw at least one bounding box on the preview image first.";
        return;
      }
      const {source, method} = decomposition;
      decomposition.pending = true;
      $("layer-auto-plan").disabled = $("decompose-run").disabled = $("decompose-close").disabled = true;
      $("decompose-status").textContent = "Submitting…";
      try {
        const body = {
          ...source, method,
          layer_mode: layerMode,
          layer_resolution: layerResolution,
          layer_count: layerMode === "bbox" ? boxes.length + 1 : $("layer-count").valueAsNumber,
          layer_plan: layerMode === "bbox" ? "" : $("layer-plan").value,
          seed: $("layer-seed").value || "-1",
          force_offload: $("layer-offload").checked,
        };
        if (layerMode === "bbox") {
          body.layer_boxes = boxes.map(({box, label}) => ({box, label}));
        }
        const answer = await post("/enhance", body);
        takeRuns(answer.runs);
        $("decompose-dialog").close();
      } catch (error) {
        $("decompose-status").textContent = error.message;
      } finally {
        decomposition.pending = false;
        $("layer-auto-plan").disabled = $("decompose-run").disabled = $("decompose-close").disabled = false;
      }
    };

    let project = null;
    let openingLayers = false;
    const layerURL = (path, options = {}) => `${API}/layers/png?${query({path, ...options})}`;
    const selectedLayer = () => project.layers.find(({id}) => id === project.selected);
    const imageSize = (width, height) => `${width.toLocaleString("en")} × ${height.toLocaleString("en")} px`;
    const layerThumbnail = (image) => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 60;
      const scale = 60 / Math.max(image.naturalWidth, image.naturalHeight);
      const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
      canvas.getContext("2d").drawImage(image, (60 - width) / 2, (60 - height) / 2, width, height);
      return canvas.toDataURL();
    };
    const setLayerPreview = (original) => {
      if (!project) return;
      original = original && Boolean(project.source);
      const changed = $("layers-preview").hidden !== original;
      $("layers-original").setAttribute("aria-pressed", String(original));
      $("layers-composite").setAttribute("aria-pressed", String(!original));
      $("layers-source").hidden = !original;
      $("layers-preview").hidden = original;
      $("layers-preview-status").textContent = original ? "Source image" : "Layer composite";
      if (changed) $("layers-stage").scrollTo(0, 0);
    };
    const setLayerZoom = (zoomed) => {
      $("layers-stage").toggleAttribute("data-zoom", zoomed);
      $("layers-zoom").setAttribute("aria-pressed", String(zoomed));
      $("layers-zoom").textContent = zoomed ? "Fit" : "Zoom in";
      if (!zoomed) $("layers-stage").scrollTo(0, 0);
    };
    const setLayerPanel = (panel) => {
      $("layer-list").closest(".layer-sidebar").dataset.panel = panel;
      $("layer-panel-list").setAttribute("aria-pressed", String(panel === "list"));
      $("layer-panel-adjust").setAttribute("aria-pressed", String(panel === "adjust"));
    };
    const drawLayers = () => {
      const canvas = $("layers-preview"), ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      for (const layer of [...project.layers].reverse()) {
        if (!layer.visible) continue;
        ctx.globalAlpha = layer.opacity / 100;
        ctx.drawImage(project.images.get(layer.id), layer.x, layer.y);
      }
      ctx.globalAlpha = 1;
    };
    const renderLayerList = () => {
      const list = $("layer-list");
      const focused = document.activeElement?.dataset.layerControl;
      list.replaceChildren(...project.layers.map((layer) => {
        const name = layer.name || "Untitled layer";
        const control = `pick-${layer.id}`, visibility = `visibility-${layer.id}`;
        return h("div", {class: "layer-row"},
          h("button", {
            type: "button", class: "btn layer-pick", "data-layer-control": control,
            "aria-pressed": String(layer.id === project.selected), title: name, disabled: project.saving,
            onclick: () => {
              project.selected = layer.id;
              renderLayerControls();
            },
          }, h("img", {src: project.thumbnails.get(layer.id), alt: ""}), h("span", {class: "name", text: name})),
          h("button", {
            type: "button", class: "btn icon layer-visibility", "data-layer-control": visibility,
            "aria-pressed": String(layer.visible), "aria-label": `${layer.visible ? "Hide" : "Show"} ${name}`,
            title: `${layer.visible ? "Hide" : "Show"} ${name}`, disabled: project.saving,
            onclick: () => {
              layer.visible = !layer.visible;
              renderLayerList();
              layerChanged();
            },
            innerHTML: `<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="2.5"/>${layer.visible ? "" : '<path d="M3 21 21 3"/>'}</svg>`,
          }));
      }));
      if (focused) list.querySelector(`[data-layer-control="${focused}"]`)?.focus({preventScroll: true});
    };
    const renderLayerControls = () => {
      const layer = selectedLayer(), index = project.layers.indexOf(layer);
      $("layer-name").value = layer.name;
      $("layer-opacity").value = layer.opacity;
      $("layer-opacity-value").value = `${layer.opacity}%`;
      $("layer-x").value = layer.x;
      $("layer-y").value = layer.y;
      $("layer-up").disabled = project.saving || index === 0;
      $("layer-down").disabled = project.saving || index === project.layers.length - 1;
      const to3dRow = $("layer-to-3d-row");
      if (to3dRow) {
        const enabled = typeof canEnhance === "function" ? canEnhance() : false;
        to3dRow.hidden = !enabled;
        if ($("layer-to-3d")) $("layer-to-3d").disabled = project.saving || !enabled;
      }
      renderLayerList();
      updateLayerExports();
    };
    const updateLayerExports = () => {
      const {path, filename, dirty, saving} = project;
      const layer = selectedLayer();
      const format = $("layers-format-options").querySelector(":checked").value;
      const stem = filename.replace(/\.[^.]+$/, "");
      const formats = {
        ora: {label: "Download OpenRaster", href: `${API}/layers/ora?${query({path})}`, name: `${stem}.ora`},
        composite: {label: "Download PNG", href: layerURL(path, {download: 1}), name: `${stem}-composite.png`},
        layer: {
          label: "Download PNG", href: layerURL(path, {layer: layer.id, download: 1}),
          name: `${stem}-layer-${String(layer.id).padStart(2, "0")}.png`,
        },
      };
      const needsSave = dirty && format !== "layer";
      const download = $("layers-download");
      download.textContent = formats[format].label;
      download.download = formats[format].name;
      download.hidden = needsSave || saving;
      if (download.hidden) download.removeAttribute("href");
      else download.href = formats[format].href;
      $("layer-export-name").textContent = `${layer.name || "Untitled layer"} · Original layer pixels`;
      $("layer-export-status").hidden = !needsSave && !project.saveError;
      $("layer-export-status").textContent = project.saveError
        || "Save your edits before exporting the updated project or composite.";
      $("layers-save-export").hidden = !needsSave;
      $("layers-save-export").disabled = saving;
      $("layers-save").disabled = !dirty || saving;
    };
    const layerChanged = () => {
      project.dirty = true;
      project.saveError = "";
      $("layers-status").textContent = "Unsaved edits";
      setLayerPreview(false);
      updateLayerExports();
      drawLayers();
    };
    const openLayers = guard(async () => {
      if (openingLayers || !getItem()?.layered) return;
      const {path, name, layer_source: source} = getItem();
      openingLayers = true;
      $("layers-open").disabled = true;
      try {
        const model = await request("GET", `/layers?${query({path})}`);
        const images = await Promise.all(model.layers.map(async ({id}) => {
          const image = new Image();
          image.src = layerURL(path, model.revision ? {layer: id, v: model.revision} : {layer: id});
          await image.decode();
          return [id, image];
        }));
        if (getItem()?.path !== path) return;
        project = {
          ...model, path, filename: name, source, images: new Map(images),
          thumbnails: new Map(images.map(([id, image]) => [id, layerThumbnail(image)])),
          selected: model.layers[0].id, dirty: false, saving: false,
        };
        const canvas = $("layers-preview");
        canvas.width = model.width;
        canvas.height = model.height;
        for (const [id, limit] of [["layer-x", model.width], ["layer-y", model.height]]) {
          $(id).min = -limit;
          $(id).max = limit;
        }
        $("layers-title").textContent = name;
        $("layers-dimensions").textContent = `${imageSize(model.width, model.height)} · ${model.layers.length} layers`;
        $("layers-status").textContent = "All edits saved";
        $("layers-original").hidden = !source;
        if (source) {
          $("layers-source").alt = source.name;
          $("layers-source").src = source.url;
        }
        $("layers-format-options").querySelector('[value="ora"]').checked = true;
        setLayerPanel("list");
        setLayerPreview(false);
        setLayerZoom(false);
        renderLayerControls();
        drawLayers();
        $("layers-dialog").showModal();
      } finally {
        openingLayers = false;
        $("layers-open").disabled = false;
      }
    });
    const closeLayers = () => {
      if (!project || project.saving || (project.dirty && !window.confirm("Discard unsaved layer edits?"))) return;
      $("layers-formats").hidePopover();
      $("layers-dialog").close();
      project = null;
      $("layers-source").removeAttribute("src");
    };
    const moveLayer = (direction) => {
      const index = project.layers.indexOf(selectedLayer()), to = index + direction;
      if (to < 0 || to >= project.layers.length) return;
      [project.layers[index], project.layers[to]] = [project.layers[to], project.layers[index]];
      renderLayerControls();
      layerChanged();
    };
    const showLayerSaveError = (message) => {
      project.saveError = message;
      $("layers-status").textContent = message;
      updateLayerExports();
    };
    const saveLayers = guard(async () => {
      if (!project?.dirty || project.saving) return;
      if (project.layers.some((item) => !item.name.trim())) {
        showLayerSaveError("Enter a name for every layer.");
        return;
      }
      const fromExport = document.activeElement === $("layers-save-export");
      project.saving = true;
      project.saveError = "";
      $("layer-controls").disabled = true;
      $("layers-close").disabled = true;
      $("layers-status").textContent = "Saving…";
      renderLayerControls();
      try {
        const saved = await post("/layers", {path: project.path, revision: project.revision, layers: project.layers});
        Object.assign(project, saved, {dirty: false});
        drawLayers();
        $("layers-status").textContent = "Layer edits saved.";
        onLayerSaved(project.path, layerURL(project.path, {revision: project.revision}));
      } catch (error) {
        showLayerSaveError(error.message);
      } finally {
        project.saving = false;
        $("layer-controls").disabled = false;
        $("layers-close").disabled = false;
        renderLayerControls();
        if (fromExport && !project.dirty && $("layers-formats").matches(":popover-open")) {
          $("layers-download").focus();
        }
      }
    });

    const bindLayers = () => {
      $("layer-count").addEventListener("input", updateLayerCount);
      for (const [id, direction] of [["layer-fewer", -1], ["layer-more", 1]]) {
        $(id).addEventListener("click", () => {
          const count = $("layer-count");
          if (direction < 0) count.stepDown();
          else count.stepUp();
          updateLayerCount();
        });
      }
      for (const btn of $("layer-mode-seg").querySelectorAll("button")) {
        btn.addEventListener("click", () => setLayerMode(btn.dataset.layerMode));
      }
      for (const btn of $("layer-res-seg").querySelectorAll("button")) {
        btn.addEventListener("click", () => setLayerResolution(btn.dataset.layerRes));
      }
      $("layer-auto-plan").addEventListener("click", autoPlanLayers);
      $("bbox-clear").addEventListener("click", () => {
        boxes = [];
        renderBoxes();
      });
      const overlay = $("decompose-bbox-overlay");
      overlay.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || layerMode !== "bbox" || boxes.length >= maxBoxes()) return;
        const pt = pointToNorm(event);
        if (!pt) return;
        overlay.setPointerCapture(event.pointerId);
        dragState = {pointerId: event.pointerId, start: pt, draft: [pt.x, pt.y, pt.x, pt.y]};
        renderBoxes();
      });
      overlay.addEventListener("pointermove", (event) => {
        if (!dragState || event.pointerId !== dragState.pointerId) return;
        const pt = pointToNorm(event);
        if (!pt) return;
        dragState.draft = [
          Math.min(dragState.start.x, pt.x), Math.min(dragState.start.y, pt.y),
          Math.max(dragState.start.x, pt.x), Math.max(dragState.start.y, pt.y),
        ];
        renderBoxes();
      });
      const finishDrag = (event) => {
        if (!dragState || event.pointerId !== dragState.pointerId) return;
        const pt = pointToNorm(event);
        const start = dragState.start;
        const draft = dragState.draft;
        dragState = null;
        if (pt && Math.abs(pt.px - start.px) >= 8 && Math.abs(pt.py - start.py) >= 8
            && draft[2] > draft[0] && draft[3] > draft[1] && boxes.length < maxBoxes()) {
          boxes.push({box: draft, label: ""});
        }
        renderBoxes();
      };
      overlay.addEventListener("pointerup", finishDrag);
      overlay.addEventListener("pointercancel", () => {
        dragState = null;
        renderBoxes();
      });
      $("decompose-source").addEventListener("load", (event) => {
        const {naturalWidth, naturalHeight} = event.target;
        $("decompose-size").textContent = imageSize(naturalWidth, naturalHeight);
      });
      $("decompose-form").addEventListener("submit", startDecomposition);
      $("decompose-close").addEventListener("click", () => $("decompose-dialog").close());
      $("decompose-dialog").addEventListener("cancel", (event) => {
        if (decomposition?.pending) event.preventDefault();
      });
      $("decompose-dialog").addEventListener("close", () => {
        if ($("decompose-dialog").open) return;
        decomposition = null;
        dragState = null;
        boxes = [];
        $("decompose-source").removeAttribute("src");
      });
      $("layers-open").addEventListener("click", openLayers);
      $("layers-close").addEventListener("click", closeLayers);
      $("layers-dialog").addEventListener("cancel", (event) => {
        event.preventDefault();
        closeLayers();
      });
      $("layers-save").addEventListener("click", saveLayers);
      $("layers-save-export").addEventListener("click", saveLayers);
      $("layers-format-options").addEventListener("change", updateLayerExports);
      $("layers-formats").addEventListener("beforetoggle", (event) => {
        if (event.newState !== "open") return;
        const button = $("layers-export").getBoundingClientRect();
        event.target.style.setProperty("--export-top", `${button.bottom + 8}px`);
        event.target.style.setProperty("--export-right", `${innerWidth - button.right}px`);
      });
      $("layers-composite").addEventListener("click", () => setLayerPreview(false));
      $("layers-original").addEventListener("click", () => setLayerPreview(true));
      $("layers-source").addEventListener("error", () => {
        if (!project || !$("layers-source").hasAttribute("src")) return;
        project.source = null;
        $("layers-original").hidden = true;
        setLayerPreview(false);
      });
      $("layers-zoom").addEventListener("click", () => {
        setLayerZoom(!$("layers-stage").hasAttribute("data-zoom"));
      });
      $("layer-panel-list").addEventListener("click", () => setLayerPanel("list"));
      $("layer-panel-adjust").addEventListener("click", () => setLayerPanel("adjust"));
      $("layer-up").addEventListener("click", () => moveLayer(-1));
      $("layer-down").addEventListener("click", () => moveLayer(1));
      $("layer-to-3d")?.addEventListener("click", guard(async () => {
        if (!project || project.saving) return;
        const layer = selectedLayer();
        if (!layer) return;
        const btn = $("layer-to-3d");
        btn.disabled = true;
        $("layers-status").textContent = `Sending layer "${layer.name || layer.id}" to Kandinsky3D…`;
        try {
          const answer = await post("/enhance", {
            mode: "Image",
            path: project.path,
            method: "Kandinsky3D Image to 3D (GLB)",
            layer_id: layer.id,
            with_texture: true,
            face_preset: "standard_prop",
            max_faces: 36000,
            background_mode: "alpha",
            seed: -1,
          });
          takeRuns(answer.runs);
          $("layers-status").textContent = `Started Kandinsky3D 3D generation from layer "${layer.name || layer.id}".`;
          if (!project.dirty) closeLayers();
        } finally {
          btn.disabled = false;
        }
      }));
      $("layer-name").addEventListener("input", (event) => {
        selectedLayer().name = event.target.value;
        renderLayerList();
        layerChanged();
      });
      $("layer-opacity").addEventListener("input", (event) => {
        selectedLayer().opacity = event.target.valueAsNumber;
        $("layer-opacity-value").value = `${event.target.value}%`;
        layerChanged();
      });
      for (const axis of ["x", "y"]) {
        const input = $(`layer-${axis}`);
        input.addEventListener("input", () => {
          if (!input.value || !input.checkValidity()) return;
          const value = input.valueAsNumber;
          if (!Number.isInteger(value) || value === selectedLayer()[axis]) return;
          selectedLayer()[axis] = value;
          layerChanged();
        });
        input.addEventListener("change", () => {
          if (!input.value || !input.reportValidity()) {
            input.value = selectedLayer()[axis];
            return;
          }
          if (input.valueAsNumber !== selectedLayer()[axis]) {
            selectedLayer()[axis] = input.valueAsNumber;
            layerChanged();
          }
        });
      }
    };

    return {openDecomposition, bindLayers};
  };
})();
