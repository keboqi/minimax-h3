import {readPref, writePref} from "./layout.js";

// Keep the previous page's unsent edits separate from the live save queue.
// A new save must never silently apply or discard a recovered draft.
export function createRecovery(storage) {
  const seen = new Set();
  const key = name => "ss:pending:" + name;
  const backup = name => "ss:recovery:" + name;
  function open(name) {
    if (!seen.has(name)) {
      const raw = storage.getItem(key(name));
      if (raw) {
        const prior = JSON.parse(storage.getItem(backup(name)) || "[]");
        storage.setItem(backup(name), JSON.stringify([...prior, JSON.parse(raw)]));
        storage.removeItem(key(name));
      }
      seen.add(name);
    }
    return JSON.parse(storage.getItem(backup(name)) || "[]");
  }
  function capture(name, edits) {
    const changes = Object.fromEntries(Object.entries(edits).filter(([, v]) => Object.keys(v).length));
    if (Object.keys(changes).length) storage.setItem(key(name), JSON.stringify(changes));
    else storage.removeItem(key(name));
  }
  function discard(name) {
    const rest = open(name).slice(1);
    if (rest.length) storage.setItem(backup(name), JSON.stringify(rest));
    else storage.removeItem(backup(name));
  }
  return {open, capture, discard};
}

export function projectEntries(project) {
  const entries = [];
  const add = (screen, type, label, target) => entries.push({screen, type, label, ...target});
  for (const [kind, slots] of [["voice", project.speakers], ["sound", project.sounds]]) {
    for (const item of slots || []) {
      const name = item.name || item.save_name || item.saved_name;
      if (name) add("cast", kind, name, {kind, slot: item.slot});
    }
  }
  project.result?.lines?.forEach((item, line) =>
    add("mix", "Line " + (line + 1), [item.speaker, item.text].filter(Boolean).join(" · "), {line}));
  project.video?.plan?.rows?.forEach((item, shot) =>
    add("illustrate", "Shot " + (shot + 1), [item.beat, item.prompt, item.shot_id].filter(Boolean).join(" · "), {shot}));
  project.script?.text?.split(/\r?\n/).forEach((label, i) => {
    if (label.trim()) add("script", "Script " + (i + 1), label, {source: i + 1});
  });
  return entries;
}

export function matchingEntries(entries, query) {
  const text = query.trim().toLowerCase();
  const words = text.split(/\s+/);
  const numbered = /^(line|shot|script)\s+(\d+)$/.exec(text);
  return entries.filter(item => {
    if (numbered) return item.type.toLowerCase() === numbered[1] + " " + Number(numbered[2]);
    const haystack = (item.type + " " + item.label).toLowerCase();
    return words.every(word => haystack.includes(word));
  });
}

export function atTime(items, time, preferred) {
  const contains = item => item && item.start <= time && time < item.end;
  if (contains(items?.[preferred])) return preferred;
  const index = items?.findIndex(contains) ?? -1;
  if (index >= 0 || !items?.length) return index;
  // A shot cut can precede the first spoken word by a fraction of a second.
  const next = items.findIndex(item => item.start >= time);
  return next < 0 ? items.length - 1 : next;
}

export function bindEditing({$, h, state, reload, navigate, save, toast, saves}) {
  const find = $("ss-find"), query = $("ss-query"), results = $("ss-matches");
  let entries = [];
  function filter() {
    const matches = matchingEntries(entries, query.value);
    results.replaceChildren(...matches.map(item => h("button", {type: "button", onclick: () => {
      find.close();
      navigate(item);
    }}, h("small", {}, item.type), h("span", {}, item.label))));
    if (!matches.length) results.textContent = "No matches in this project.";
    results.scrollTop = 0;
  }
  function search() {
    if (!state.project) return;
    const draft = saves.edits(state.project.name).script?.text;
    entries = projectEntries(draft == null ? state.project : {...state.project, script: {text: draft}});
    query.value = "";
    filter();
    find.showModal();
    query.focus();
  }
  $("project-find").onclick = search;
  query.oninput = filter;
  find.addEventListener("keydown", event => {
    if (event.isComposing) return;
    const current = document.activeElement;
    if (event.key === "Enter" && current === query) {
      event.preventDefault();
      results.querySelector("button")?.click();
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const next = current === query ? results.querySelector("button")
        : event.key === "ArrowDown" ? current.nextElementSibling : current.previousElementSibling;
      (next || query).focus();
    }
  });
  $("retry-edits").onclick = save;
  $("review-failure").onclick = () => {
    const name = state.project.name;
    const failure = saves.failure(name);
    if (!failure) return;
    const dialog = $("ss-failure");
    $("ss-failure-reason").textContent = failure.error.message;
    $("ss-failed-data").textContent = JSON.stringify({[failure.key]: failure.changes}, null, 2);
    $("ss-drop").onclick = async () => {
      if (!confirm("Discard the changes shown here and reload the saved values?")) return;
      dialog.close();
      if (name !== state.project.name || !saves.discardFailed(name, failure.error)) return;
      try { await reload(); } catch (error) { toast(error.message); }
    };
    dialog.showModal();
  };
  document.addEventListener("keydown", event => {
    if (event.isComposing || document.querySelector("dialog[open]") || !state.project) return;
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && !event.altKey && ["k", "s"].includes(key)) {
      event.preventDefault();
      if (key === "k") search();
      else save();
    }
  });
  window.addEventListener("beforeunload", event => {
    if (saves.unsaved()) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  try {
    const recovery = createRecovery(window.sessionStorage);
    state.recovery = {capture(name, edits) {
      try { recovery.capture(name, edits); }
      catch { toast("Browser backup unavailable. Keep this tab open until saved."); }
    }};
    const dialog = $("ss-restore"), button = $("recover-edits");
    let name, changes;
    state.offerRecovery = () => {
      try { button.hidden = !recovery.open(state.project.name).length; }
      catch { button.hidden = true; }
    };
    button.onclick = () => {
      name = state.project.name;
      changes = recovery.open(name)[0];
      $("ss-changes").textContent = JSON.stringify(changes, null, 2);
      dialog.showModal();
    };
    const finish = () => {
      recovery.discard(name);
      dialog.close();
      state.offerRecovery();
    };
    $("ss-discard").onclick = () => { if (confirm("Discard these unsaved edits?")) finish(); };
    $("ss-apply").onclick = async () => {
      if (name !== state.project.name) return;
      const apply = $("ss-apply");
      apply.disabled = true;
      try {
        for (const [channel, patch] of Object.entries(changes)) {
          if (channel.startsWith("plan:") && patch.shotId &&
              state.project.video?.plan?.rows?.[patch.body.index]?.shot_id !== patch.shotId) {
            throw new Error("Shot order changed. Review the saved shot IDs before restoring.");
          }
        }
        for (const [channel, patch] of Object.entries(changes)) saves.queue(name, channel, patch);
        await saves.flush(name);
        finish();
      } catch (error) { toast(error.message); }
      finally { apply.disabled = false; }
    };
  } catch { /* Private browser mode still supports normal server saves. */ }
  for (const screen of ["cast", "mix", "illustrate"]) {
    const side = document.querySelector("." + screen + "-side");
    const key = "ss:width:" + screen;
    const handle = h("div", {class: "ss-divider", role: "separator", tabindex: "0",
      "aria-label": "Resize inspector", "aria-orientation": "vertical", title: "Drag to resize · Double-click to reset"});
    side.before(handle);
    function resize(value) {
      const width = Math.min(680, Math.max(300, value));
      side.style.setProperty("--ss-width", width + "px");
      handle.setAttribute("aria-valuenow", width);
      handle.setAttribute("aria-valuemin", 300);
      handle.setAttribute("aria-valuemax", 680);
      return width;
    }
    if (Number(readPref(key))) resize(Number(readPref(key)));
    handle.onpointerdown = event => {
      if (event.button !== 0) return;
      handle.setPointerCapture(event.pointerId);
      const edge = side.getBoundingClientRect().right;
      handle.onpointermove = move => resize(edge - move.clientX);
    };
    handle.onlostpointercapture = () => {
      handle.onpointermove = null;
      writePref(key, side.offsetWidth);
    };
    handle.ondblclick = () => {
      side.style.removeProperty("--ss-width");
      writePref(key, "");
      handle.setAttribute("aria-valuenow", side.offsetWidth);
    };
    handle.onkeydown = event => {
      if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      writePref(key, resize(side.offsetWidth + (event.key === "ArrowLeft" ? 16 : -16)));
    };
  }
}
