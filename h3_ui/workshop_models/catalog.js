const $ = id => element.querySelector("#" + id);
// One file per destination. Keep its requested source, even for shared paths.
const selected = new Map();
let items = [], shown = [], failed = [], metadata, token;
const sizes = bytes => {
  if (bytes == null) return "Size unknown";
  if (!bytes) return "0 B";
  const i = Math.min(4, Math.floor(Math.log(bytes) / Math.log(1024)));
  return (bytes / 1024 ** i).toFixed(i > 0 ? 2 : 0) + " " + ["B", "KiB", "MiB", "GiB", "TiB"][i];
};
const bulk = {installed: "Installed", missing: "Missing", incomplete: "Unverified / incomplete"};

function cancelReview() {
  token = null;
  $("approval").hidden = true;
}

function updateSelection() {
  cancelReview();
  const local = [];
  for (const item of items) {
    item.box.checked = selected.get(item.id) === item.key;
    if (item.box.checked && item.state !== "Missing") local.push(item);
  }
  const bytes = local.reduce((sum, item) => sum + (item.size || 0), 0);
  const outside = selected.size - shown.filter(i => i.box.checked).length;
  $("summary").textContent = selected.size + " selected · " + (selected.size - local.length) +
    " missing · " + sizes(bytes) + (local.some(i => i.size == null) ? " + unmeasured" : "") +
    " local" + (outside ? " · " + outside + " outside filters" : "");
  $("download").disabled = $("clear").disabled = !selected.size;
  $("review").disabled = !local.length;
  for (const [button, state] of Object.entries(bulk)) {
    const count = new Set(shown.filter(i => i.state === state && !selected.has(i.id)).map(i => i.id)).size;
    $(button).disabled = !count;
    $(button).textContent = "Select " + count + " " + button;
  }
}

function filter() {
  const terms = $("query").value.toLowerCase().trim().split(/\s+/);
  const family = $("family").value, state = $("state").value;
  shown = items.filter(item => {
    const match = (!family || item.family === family) && (!state || item.state === state)
      && (!$("only").checked || selected.get(item.id) === item.key) && terms.every(term => item.search.includes(term));
    item.row.hidden = !match;
    return match;
  });
  $("matches").textContent = shown.length + " of " + items.length + " shown";
  $("empty").hidden = !!shown.length;
  updateSelection();
}

function reset() {
  $("query").value = $("family").value = $("state").value = "";
  $("only").checked = false;
  filter();
}

function makeRow([key, folder, name, state, size, repo]) {
  const id = metadata.canonical[key], family = metadata.families[key];
  const path = [folder, name].filter(Boolean).join("/");
  const search = [key, path, repo, family, ...metadata.uses[id]].join(" ").toLowerCase();
  const row = document.createElement("label");
  row.className = "entry";
  const box = document.createElement("input");
  box.type = "checkbox";
  box.setAttribute("aria-label", key);
  box.onchange = () => {
    if (box.checked) selected.set(id, key);
    else selected.delete(id);
    if ($("only").checked) filter();
    else updateSelection();
  };
  function cell(title, subtitle) {
    const span = document.createElement("span"), small = document.createElement("small");
    small.textContent = subtitle;
    span.append(title, small);
    return span;
  }
  const details = cell(state, state === "Missing" || state === "Unavailable" ? "" : sizes(size));
  details.className = "details";
  row.append(box, cell(key + " · " + family, path + " · " + repo), details);
  return {key, id, family, search, state, size, row, box};
}

function receive() {
  if (!props.value) return;
  const data = JSON.parse(props.value);
  cancelReview();
  if (data.families && !metadata) {
    metadata = {canonical: data.canonical, uses: data.uses, families: data.families, presets: data.presets};
    for (const family of new Set(Object.values(data.families))) $("family").add(new Option(family));
    for (const preset of Object.keys(data.presets)) $("preset").add(new Option(preset));
  }
  if (data.rows && metadata) {
    items = data.rows.map(makeRow);
    $("list").replaceChildren(...items.map(item => item.row));
    const count = state => items.filter(i => i.state === state).length;
    $("totals").textContent = count("Installed") + " installed · " + count("Missing") +
      " missing · " + count("Unverified / incomplete") + " incomplete" +
      (count("Unavailable") ? " · " + count("Unavailable") + " unavailable" : "");
    filter();
  }
  if (data.failed) {
    failed = data.failed;
    $("retry").hidden = !failed.length;
  }
  if (data.review) {
    token = data.token;
    $("preview").textContent = data.review;
    $("approval").hidden = false;
  }
  $("message").textContent = data.error || data.message || "";
  $("message").classList.toggle("error", !!data.error || !!data.failed?.length);
  $("refresh").disabled = false;
  $("measure").disabled = element.querySelector("fieldset").disabled = !items.length;
  $("list").inert = false;
  if (!items.length) $("totals").textContent = "Inventory unavailable";
}

for (const [button, state] of Object.entries(bulk)) {
  $(button).onclick = () => {
    for (const item of shown) if (item.state === state && !selected.has(item.id)) selected.set(item.id, item.key);
    filter();
  };
}
$("clear").onclick = () => {
  selected.clear();
  $("only").checked = false;
  filter();
};
$("cancel").onclick = cancelReview;
$("add").disabled = true;
$("preset").onchange = () => { $("add").disabled = !$("preset").value; };
$("add").onclick = () => {
  for (const key of metadata.presets[$("preset").value]) selected.set(metadata.canonical[key], key);
  filter();
};
$("retry").onclick = () => {
  selected.clear();
  for (const key of failed) selected.set(metadata.canonical[key], key);
  reset();
  $("only").checked = true;
  filter();
};
$("reset").onclick = reset;
for (const id of ["family", "state", "only", "query"]) $(id).oninput = filter;
for (const action of ["refresh", "measure", "review", "download", "remove"]) {
  $(action).onclick = () => {
    $("refresh").disabled = $("measure").disabled = element.querySelector("fieldset").disabled = true;
    $("list").inert = true;
    $("message").textContent = "Working…";
    trigger("click", {action, keys: [...selected.values()], token});
  };
}
watch("value", receive);
receive();
