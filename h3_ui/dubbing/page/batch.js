import {api} from "./api.js";
import {esc, plural, toast} from "./ui.js";

export function bindBatch(app) {
  const $ = (id) => document.getElementById(id);
  const selected = new Set();
  let timer, batch, loading = false, starting = false, pickerKey = "", lastProjects = [], pollErrors = 0;

  function renderButtons() {
    $("batch-start").disabled = !app.boot.gpu || !!batch?.active || starting || !selected.size;
    $("batch-stop").disabled = !batch?.active || batch.stopping;
    if ($("batch-select-all")) $("batch-select-all").disabled = !!batch?.active || !lastProjects.length;
    if ($("batch-clear")) $("batch-clear").disabled = !!batch?.active || !selected.size;
  }

  function render(projects, summaries = []) {
    lastProjects = projects;
    const byName = new Map((summaries || []).map((item) => [item.name, item]));
    const known = new Set(projects);
    for (const name of selected) if (!known.has(name)) selected.delete(name);
    ($("batch-label") || $("batch-open")).textContent = batch?.active ? `Batch ${batch.finished}/${batch.items.length}` : "Batch generate";
    $("batch-open").classList.toggle("is-active", !!batch?.active);
    const toolbar = $("batch-toolbar");
    if (toolbar) toolbar.hidden = !projects.length;
    const dirtyNote = $("batch-dirty-note");
    if (dirtyNote) {
      const hasDirtyOpen = app.project?.name && !document.getElementById("project-unsaved")?.hidden;
      dirtyNote.hidden = !hasDirtyOpen;
      dirtyNote.textContent = hasDirtyOpen ? `Save "${app.project.name}" first to include your unsaved changes.` : "";
    }
    // Leave the picker mounted between polls so keyboard focus stays on its checkbox.
    const key = JSON.stringify([projects, summaries, !!batch?.active]);
    if (key !== pickerKey) {
      pickerKey = key;
      $("batch-projects").innerHTML = projects.map((name) => {
        const meta = byName.get(name);
        const langs = meta ? [meta.source_language || "Auto", meta.target_language || ""].filter(Boolean).join(" → ") : "";
        const lines = meta && typeof meta.segments === "number"
          ? (meta.segments ? plural(meta.segments, "line") : "Not analyzed yet")
          : "";
        const detail = [langs, lines].filter(Boolean).join(" · ");
        const stage = meta && typeof meta.segments === "number"
          ? (meta.segments ? '<span class="chip">Reviewed</span>' : '<span class="chip chip-quiet">Source only</span>')
          : "";
        return `<label class="check batch-item">
          <input type="checkbox" data-project="${esc(name)}" aria-label="${esc(name)}" ${selected.has(name) ? "checked" : ""} ${batch?.active ? "disabled" : ""}>
          <span class="grow"><strong>${esc(name)}</strong>${detail ? `<span class="muted small"> · ${esc(detail)}</span>` : ""}</span>
          ${stage}
        </label>`;
      }).join("") || '<p class="muted">No saved projects. Save a project first.</p>';
    } else {
      for (const input of $("batch-projects").querySelectorAll("input[data-project]")) {
        input.checked = selected.has(input.dataset.project);
      }
    }
    renderButtons();
    $("batch-progress").innerHTML = batch ? batch.items.map((item) => {
      const stateCls = item.state === "failed" ? "chip chip-fail" : (item.state === "done" || item.state === "running") ? "chip" : "chip chip-quiet";
      return `<div class="batch-row">
      <div class="row align-center"><strong class="grow">${esc(item.name)}</strong><span class="${stateCls}">${esc(item.state)}</span>
        <button type="button" class="btn btn-small" data-open-project="${esc(item.name)}">Open</button></div>
      <p class="muted small">${esc(item.id === batch.current && batch.active ? batch.status : item.detail)}</p></div>`;
    }).join("")
      + (batch.error ? `<p class="fail-text small">${esc(batch.error)}</p>` : "") : "";
  }

  async function refresh({manual = false} = {}) {
    if (loading) return;
    clearTimeout(timer);
    loading = true;
    try {
      const data = await api.get("batch");
      pollErrors = 0;
      batch = data.batch;
      if (batch?.active) app.watchRuns();
      render(data.projects, data.summaries || []);
    } catch (error) {
      pollErrors += 1;
      if (manual || pollErrors === 1) toast(error.message, {error: true});
    } finally {
      loading = false;
      if (batch?.active || $("batch-dialog").open) {
        timer = setTimeout(() => refresh(), pollErrors ? 5000 : 2000);
      }
    }
  }

  $("batch-open").addEventListener("click", async () => {
    await app.flushSettings?.();
    $("batch-dialog").showModal();
    refresh({manual: true});
  });
  $("batch-close").addEventListener("click", () => $("batch-dialog").close());
  $("batch-select-all")?.addEventListener("click", () => {
    lastProjects.forEach((name) => selected.add(name));
    for (const input of $("batch-projects").querySelectorAll("input[data-project]")) input.checked = true;
    renderButtons();
  });
  $("batch-clear")?.addEventListener("click", () => {
    selected.clear();
    for (const input of $("batch-projects").querySelectorAll("input[data-project]")) input.checked = false;
    renderButtons();
  });
  $("batch-projects").addEventListener("change", (event) => {
    const name = event.target.dataset.project;
    if (!name) return;
    if (event.target.checked) selected.add(name); else selected.delete(name);
    renderButtons();
  });
  $("batch-progress").addEventListener("click", (event) => {
    const button = event.target.closest("[data-open-project]");
    if (!button) return;
    $("batch-dialog").close();
    app.openProject(button.dataset.openProject);
  });
  $("batch-start").addEventListener("click", async () => {
    starting = true;
    renderButtons();
    try {
      await api.post("batch", {names: [...selected], api_key: app.apiKey});
      app.watchRuns();
    } catch (error) {
      toast(error.message, {error: true});
    } finally {
      starting = false;
      await refresh();
      renderButtons();
    }
  });
  $("batch-stop").addEventListener("click", async () => {
    try { toast((await api.post("batch/stop")).message); }
    catch (error) { toast(error.message, {error: true}); }
    await refresh();
  });
  refresh();
}
