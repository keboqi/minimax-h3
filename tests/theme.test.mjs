import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import vm from "node:vm";

const source = readFileSync(new URL("../h3_ui/page_static/theme.js", import.meta.url), "utf8");

function boot(saved, search = "", parentRoot) {
  const root = {dataset: {}, classList: {toggle() {}}};
  const document = {documentElement: root, currentScript: {hasAttribute: () => !parentRoot}};
  let notify;
  vm.runInNewContext(source, {
    document, URLSearchParams, location: {search},
    window: {parent: {document: {documentElement: parentRoot}}, addEventListener() {}},
    localStorage: {getItem() { if (saved instanceof Error) throw saved; return saved; }},
    MutationObserver: class { constructor(fn) { notify = fn; } observe() {} },
  });
  return {root, notify};
}

test("theme is resolved before the body exists, with dark as the fallback", () => {
  for (const saved of [null, "invalid", new Error("storage denied")]) {
    assert.equal(boot(saved).root.dataset.theme, "dark");
  }
  assert.equal(boot("light").root.dataset.theme, "light");
  assert.equal(boot("light", "?__theme=dark").root.dataset.theme, "dark");
  assert.equal(boot("dark", "?__theme=light").root.dataset.theme, "light");
});

test("embedded pages follow the studio on first paint and after toggling", () => {
  const parent = boot("dark").root;
  const frame = boot("light", "", parent);
  assert.equal(frame.root.dataset.theme, "dark");
  parent.dataset.theme = "light";
  frame.notify();
  assert.equal(frame.root.dataset.theme, "light");
});
