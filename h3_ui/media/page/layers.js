"use strict";
(() => {
  const {$, h} = globalThis.H3PageCommon;

  globalThis.createMediaLayers = ({API, guard, request, post, query, takeRuns, getItem, onLayerSaved}) => {
    let decomposition = null;
    const updateLayerCount = () => {
      const count = $("layer-count");
      $("layer-fewer").disabled = count.valueAsNumber <= Number(count.min);
      $("layer-more").disabled = count.valueAsNumber >= Number(count.max);
    };
    const openDecomposition = (source, method, item) => {
      decomposition = {source, method, pending: false};
      const count = source.paths?.length;
      $("decompose-preview-title").textContent = count ? "First selected image" : "Source image";
      $("decompose-run").textContent = count ? `Decompose ${count} images` : "Decompose image";
      $("decompose-name").textContent = item.name;
      $("decompose-size").textContent = "";
      $("decompose-source").alt = item.name;
      $("decompose-source").src = `${API}/file?${query({mode: source.mode, path: item.path})}`;
      $("decompose-status").textContent = count ? "Creates an editable result for each image in Media."
        : "Creates a new editable result in Media.";
      updateLayerCount();
      $("decompose-dialog").showModal();
    };
    const startDecomposition = async (event) => {
      event.preventDefault();
      if (!decomposition || decomposition.pending) return;
      const {source, method} = decomposition;
      decomposition.pending = true;
      $("decompose-run").disabled = $("decompose-close").disabled = true;
      $("decompose-status").textContent = "Submitting…";
      try {
        const answer = await post("/enhance", {
          ...source, method, layer_count: $("layer-count").valueAsNumber,
          layer_plan: $("layer-plan").value, seed: $("layer-seed").value || "-1",
          force_offload: $("layer-offload").checked,
        });
        takeRuns(answer.runs);
        $("decompose-dialog").close();
      } catch (error) {
        $("decompose-status").textContent = error.message;
      } finally {
        decomposition.pending = false;
        $("decompose-run").disabled = $("decompose-close").disabled = false;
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
          image.src = layerURL(path, {layer: id});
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
