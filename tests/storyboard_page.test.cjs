// Run with: node --test tests/storyboard_page.test.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const commonSource = fs.readFileSync(path.join(__dirname, "../h3_ui/page_static/common.js"), "utf8");
const source = ["posters.js", "panels.js", "app.js"].map((f) => fs.readFileSync(path.join(__dirname, "../h3_ui/storyboard/page", f), "utf8")).join("\n");

function pageContext(options) {
  const context = vm.createContext(options);
  context.window ??= {};
  // The shared subtitle picker builds native nodes alongside the page's test helpers.
  if (context.document && !context.document.createElement) {
    context.Node = {[Symbol.hasInstance]: (value) => Boolean(value?.tag)};
    context.document.createTextNode = (text) => text;
    context.document.createElement = (tag) => ({
      tag, children: [], append(...nodes) { this.children.push(...nodes); },
      addEventListener(name, fn) { this["on" + name] = fn; },
      setAttribute(name, value) { this[name] = value; },
    });
  }
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../h3_ui/page_static/subtitle_kit.js"), "utf8"), context);
  const overrides = context.H3PageCommon;
  vm.runInContext(commonSource, context);
  Object.assign(context.H3PageCommon, overrides);
  return context;
}

for (const kind of ["picture", "video", "upload-take", "library-take", "motion-guide"]) {
  test(`a delayed ${kind} upload leaves the newly opened storyboard selected`, async () => {
    let finishUpload;
    let uploadUrl;
    const toast = {style: {}};
    const nodeStub = () => ({style: {}, children: [], replaceChildren(...n) { this.children = n; }, setAttribute() {}, addEventListener() {}, append(...n) { this.children.push(...n); }, classList: {toggle() {}}});
    const nodes = {toast, "take-row": nodeStub(), "take-confirm": nodeStub(), "take-review": nodeStub(), "takes-panel": nodeStub()};
    const context = vm.createContext({
      FormData, Blob,
      document: {addEventListener() {}, getElementById: (id) => nodes[id] || nodeStub(), createElement: () => nodeStub(), createTextNode: () => nodeStub()},
      window: {frameElement: null}, innerHeight: 1000,
      setTimeout() {}, clearTimeout() {},
      fetch: (url) => {
        uploadUrl = url;
        return new Promise((resolve) => { finishUpload = resolve; });
      },
    });
    // Expose the actual page actions without starting its DOM-dependent boot sequence.
    vm.runInContext(commonSource, context);
    vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
      "  globalThis.page = {state, uploadMedia, uploadVideo, uploadTake, libraryTake, openMotionGuide};\n})();"), context);
    const page = context.page;
    page.state.boot = {gpu: false, library: true, writer: {gemini_models: []}};
    page.state.board = {id: "board-A", scenes: [{id: "scene-A", kind: "generated", takes: [], in_use: null, overlap: 39}]};
    page.state.sceneId = "scene-A";
    const file = new Blob(["media"]);
    let guide, linked;
    context.window.MotionGuideKit = {open(opts) { guide = opts; }};
    if (kind === "motion-guide") page.openMotionGuide();
    const pending = guide ? guide.onApply({
      videoBlob: file, filename: "guide.webm", targetSlotIndex: 1, videoTag: "<Video 1>",
      updatedPrompt: "Track <Video 1>.", linkMedia(name) { linked = name; },
    }) : kind === "picture" ? page.uploadMedia("ref_images", [file])
      : kind === "video" ? page.uploadVideo(file)
      : kind === "upload-take" ? page.uploadTake(file)
      : page.libraryTake("/media/clip.mp4");
    await new Promise(setImmediate);
    assert.match(uploadUrl, /\/boards\/board-A\/scenes\/scene-A\//);

    const newlyOpened = {id: "board-B", scenes: [{id: "scene-B", prompt: "Keep my edits"}]};
    page.state.board = newlyOpened;
    page.state.sceneId = "scene-B";
    finishUpload({ok: true, json: async () => ({id: "board-A", scenes: [{id: "scene-A", ref_videos: [{name: "stored.webm"}]}]})});
    await pending;
    if (guide) {
      assert.match(uploadUrl, /motion-guide$/);
      assert.equal(linked, "stored.webm");
    }

    assert.equal(page.state.board, newlyOpened);
    assert.equal(page.state.sceneId, "scene-B");
    assert.equal(page.state.board.scenes[0].prompt, "Keep my edits");
  });
}

function inspectorFixture(fetch) {
  const find = (root, matches) => matches(root) ? root
    : root?.children?.map((child) => find(child, matches)).find(Boolean);
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((child) => typeof child === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes; },
    replaceWith(node) { Object.assign(this, node); },
    setAttribute(key, value) { this.props[key] = value; },
    querySelector() { return find(this, (node) => node?.props?.["aria-pressed"] === "true"); },
    setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
    focus() { this.focused = true; },
    showModal() { this.open = true; },
    close() { this.open = false; },
  });
  const inspector = h("aside", {});
  const library = h("dialog", {});
  const edits = h("dialog", {});
  const $ = (id) => ({inspector, library, "h3-edits": edits}[id] || find(inspector, (node) => node?.id === id));
  const context = pageContext({
    H3PageCommon: {$, h, visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}})},
    document: {addEventListener() {}, querySelector: (selector) => selector === "#inspector textarea"
      ? find(inspector, (node) => node?.tag === "textarea") : null},
    setTimeout() {}, clearTimeout() {}, fetch,
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector, renderInspectorDerived, followRun, browseGlobalMedia, openH3Edits};\n})();"), context);
  const page = context.page;
  const item = {
    id: "scene-A", number: 1, mode: "Reference media", prompt: "An opening shot", seconds: 5,
    issues: [], takes: [], pictures: [{tag: "image 1 = <Picture 1>"}], tags: ["image 1 = <Picture 1>"],
    cast: [], ref_images: [{name: "Sample image", path: "/sample.png"}], ref_audios: [], ref_videos: [],
  };
  Object.assign(page.state, {
    board: {id: "board-A", scenes: [item], cast: []}, sceneId: item.id,
    boot: {gpu: true, seconds: [3, 12], overlaps: [4], max_takes: 1},
  });
  return {page, item, $, find, inspector, library, edits};
}

test("H3 edits lets a scene preview each result before adding a take", async () => {
  const {page, find, edits} = inspectorFixture(async (url, {method}) => {
    assert.equal(method, "GET");
    assert.equal(url, "/storyboard/api/boards/board-A/scenes/scene-A/h3-edits");
    return {ok: true, json: async () => ({videos: [
      {id: "one", name: "first.mp4", url: "/first.mp4"},
      {id: "two", name: "second.mp4", url: "/second.mp4"},
    ]})};
  });
  await page.openH3Edits();
  assert.equal(edits.open, true);
  const preview = find(edits, (node) => node?.tag === "video");
  assert.equal(preview.src, "/first.mp4");
  find(edits, (node) => node?.tag === "select").onchange({target: {value: "two"}});
  assert.equal(preview.src, "/second.mp4");
  assert.ok(find(edits, (node) => node?.textContent === "Add as new take"));
});

test("the inspector Generate button follows readiness, takes, and run state", () => {
  const {page, item, $} = inspectorFixture();
  item.issues = ["Write a prompt"];
  page.renderInspector();
  const generate = $("inspector-generate-scene");
  const generateWithH3 = $("inspector-generate-h3");
  assert.equal(generate.disabled, true);
  assert.equal(generateWithH3.disabled, true);

  item.issues = [];
  page.renderInspectorDerived();
  assert.equal($("inspector-generate-scene"), generate);
  assert.equal(generate.disabled, false);
  assert.equal(generateWithH3.disabled, false);

  page.followRun({id: "run-A", active: true});
  assert.equal(generate.disabled, true);
  assert.equal(generateWithH3.disabled, true);
  item.takes = [{id: "take-A"}];
  page.followRun(null);
  assert.equal(generate.disabled, false);
  assert.equal(generateWithH3.disabled, false);
  assert.equal(generate.textContent, "Generate another take");
});

test("a picture tag in Media & Cast opens the prompt and inserts the tag", () => {
  const {page, item, find, inspector} = inspectorFixture();
  page.state.inspectorTab = "media";
  page.renderInspector();
  find(inspector, (node) => node?.tag === "button" && node.textContent === "<Picture 1>").onclick();

  const textarea = find(inspector, (node) => node?.tag === "textarea");
  assert.equal(page.state.inspectorTab, "prompt");
  assert.equal(item.prompt, "An opening shot <Picture 1>");
  assert.equal(textarea.value, item.prompt);
  assert.equal(textarea.focused, true);
  assert.equal(textarea.selectionStart, item.prompt.length);
});

test("global Media only attaches an image after explicit confirmation for a reference scene", async () => {
  const writes = [];
  const {page, item, find, library} = inspectorFixture(async (url, {method, body}) => {
    if (method === "PUT") {
      writes.push({url, body: JSON.parse(body)});
      return {ok: true, json: async () => null};
    }
    return {ok: true, json: async () => ({total: 1, items: [{caption: "Sample image", path: "/sample.png"}]})};
  });
  const load = () => new Promise(setImmediate);
  item.mode = "Text to video";
  page.browseGlobalMedia();
  await load();
  assert.ok(find(library, (node) => node?.tag === "img" && node.alt === "Sample image"));
  assert.equal(find(library, (node) => node?.textContent === "Add image to Scene 1"), undefined);
  library.close();

  item.mode = "Reference media";
  page.browseGlobalMedia();
  await load();
  const attach = find(library, (node) => node?.textContent === "Add image to Scene 1");
  const thumbnail = find(library, (node) => node?.props?.["aria-label"] === "Sample image");
  assert.equal(attach.disabled, true);
  thumbnail.onclick({currentTarget: thumbnail});
  assert.equal(attach.disabled, false);
  assert.equal(library.open, true);
  assert.deepEqual(writes, []);

  attach.onclick();
  assert.equal(library.open, false);
  assert.deepEqual(writes, [{url: "/storyboard/api/boards/board-A/scenes/scene-A/media/ref_images", body: {source: "/sample.png"}}]);
});

test("missing video posters fall back to a deduplicated client-side frame and hide broken icons", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    getAttribute(key) { return this[key] ?? this.props?.[key] ?? null; },
    removeAttribute(key) { delete this[key]; },
    querySelectorAll() { return []; },
  });
  const strip = h("div", {id: "strip"});
  const stripHeading = h("span", {id: "strip-heading"});
  const takeRow = h("div", {id: "take-row"});
  const takeConfirm = h("div", {id: "take-confirm"});
  const takeReview = h("div", {id: "take-review"});
  const takesPanel = h("div", {id: "takes-panel"});
  const stageVideo = h("video", {src: "/storyboard/api/boards/b1/file?path=t1.mp4", poster: "/video-posters?path=t1.mp4"});
  const nodes = {
    strip, "strip-heading": stripHeading, "take-row": takeRow,
    "take-confirm": takeConfirm, "take-review": takeReview, "takes-panel": takesPanel,
  };
  const createdVideos = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id], h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: (selector) => (selector === "#preview video" ? stageVideo : null),
      createElementNS(_ns, tag) {
        const node = h(tag);
        node.setAttribute = (k, v) => { node.props[k] = v; };
        node.append = (...kids) => { node.children.push(...kids); };
        return node;
      },
      createElement(tag) {
        if (tag === "video") {
          const v = {
            duration: 10, currentTime: 0, readyState: 2, seeking: false,
            videoWidth: 960, videoHeight: 540,
            pause() {}, load() {}, removeAttribute(key) { delete this[key]; },
          };
          Object.defineProperty(v, "src", {
            get() { return this._src; },
            set(value) {
              this._src = value;
              createdVideos.push(v);
              setImmediate(() => {
                if (value.includes("broken.mp4")) {
                  v.onerror?.();
                  return;
                }
                v.onloadedmetadata?.();
                if (v.currentTime >= 0.1) v.onseeked?.();
              });
            },
            configurable: true,
          });
          return v;
        }
        if (tag === "canvas") {
          return {
            width: 0, height: 0,
            getContext() { return {drawImage() {}}; },
            toDataURL() { return "data:image/jpeg;base64,FALLBACK_FRAME"; },
          };
        }
        return h(tag);
      },
    },
    setTimeout, clearTimeout,
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderStrip, renderTakes};\n})();"), context);
  const page = context.page;
  const sceneItem = {
    id: "s1", number: 1, title: "Scene 1", seconds: 10, added_seconds: 10,
    flow: false, kind: "generated", state: "done", state_label: "Done", summary: "",
    thumb: "/video-posters?path=t1.mp4", in_use: "t1",
    takes: [
      {id: "t1", number: 1, seed: 1, video: "/storyboard/api/boards/b1/file?path=t1.mp4", poster: "/video-posters?path=t1.mp4", missing: false},
      {id: "t2", number: 2, seed: 2, video: "/storyboard/api/boards/b1/file?path=broken.mp4", poster: "/video-posters?path=broken.mp4", missing: false},
    ],
  };
  page.state.boot = {gpu: false, writer: {gemini_models: []}};
  page.state.board = {id: "b1", scenes: [sceneItem]};
  page.state.sceneId = "s1";

  page.renderStrip();
  page.renderTakes();
  const [stripImg] = findAll(strip, (n) => n.tag === "img");
  const [take1Img, take2Img] = findAll(takeRow, (n) => n.tag === "img");

  // Trigger 404 onerror on both the timeline scene thumb and take cards.
  stripImg.onerror();
  take1Img.onerror();
  take2Img.onerror();
  assert.equal(stripImg.hidden, true);
  assert.equal(take1Img.hidden, true);
  assert.equal(take2Img.hidden, true);

  await new Promise((resolve) => setTimeout(resolve, 25));

  // Shared video t1.mp4 is decoded only once; both strip & take cards and stage video poster update.
  assert.equal(createdVideos.filter((v) => v._src.includes("t1.mp4")).length, 1);
  assert.equal(stripImg.src, "data:image/jpeg;base64,FALLBACK_FRAME");
  assert.equal(stripImg.hidden, false);
  assert.equal(take1Img.src, "data:image/jpeg;base64,FALLBACK_FRAME");
  assert.equal(take1Img.hidden, false);
  assert.equal(stageVideo.poster, "data:image/jpeg;base64,FALLBACK_FRAME");
  // Unreadable video stays hidden instead of showing a broken image icon.
  assert.equal(take2Img.hidden, true);

  // Subsequent re-renders reuse the cached fallback directly and omit permanently failed imgs.
  page.renderStrip();
  page.renderTakes();
  const [stripImg2] = findAll(strip, (n) => n.tag === "img");
  const takeImgs2 = findAll(takeRow, (n) => n.tag === "img");
  assert.equal(stripImg2.src, "data:image/jpeg;base64,FALLBACK_FRAME");
  assert.equal(takeImgs2.length, 1);
  assert.equal(takeImgs2[0].src, "data:image/jpeg;base64,FALLBACK_FRAME");
});

test("renderTakes offers upload and Media library take actions and renders manual take metadata", () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
  });
  const takeRow = h("div", {id: "take-row"});
  const takeConfirm = h("div", {id: "take-confirm"});
  const takeReview = h("div", {id: "take-review"});
  const takesPanel = h("div", {id: "takes-panel"});
  const nodes = {"take-row": takeRow, "take-confirm": takeConfirm, "take-review": takeReview, "takes-panel": takesPanel};
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id], h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}},
    setTimeout() {}, clearTimeout() {},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderTakes};\n})();"), context);
  const page = context.page;
  const emptyScene = {id: "s1", number: 1, kind: "generated", flow: true, overlap: 39, takes: [], in_use: null};
  page.state.boot = {gpu: false, library: false, writer: {gemini_models: []}};
  page.state.board = {id: "b1", scenes: [emptyScene]};
  page.state.sceneId = "s1";

  page.renderTakes();
  assert.equal(takesPanel.hidden, false);
  assert.ok(findAll(takeRow, (n) => n.id === "upload-take").length === 1);
  assert.ok(findAll(takeRow, (n) => n.id === "library-take").length === 0);

  emptyScene.ref_videos = [{path: "/project/ref.mp4", name: "ref.mp4"}];
  page.renderTakes();
  assert.equal(findAll(takeRow, (n) => n.id === "library-take").length, 1);
  emptyScene.ref_videos = [];
  page.state.boot.library = true;
  page.state.boot.h3_edit = true;
  page.state.boot.remake = true;
  emptyScene.takes = [
    {id: "t1", number: 1, source: "upload", source_name: "edit.mp4", duration: 4.5, frames: 108, prefix_frames: 39, missing: false},
    {id: "t2", number: 2, source: "library", source_name: "clip.mp4", duration: 5.0, frames: 120, prefix_frames: 0, missing: false},
  ];
  emptyScene.in_use = "t1";
  page.renderTakes();
  assert.ok(findAll(takeRow, (n) => n.id === "library-take").length === 1);
  assert.ok(findAll(takeRow, (n) => n.id === "edit-take-in-h3").length === 1);
  assert.ok(findAll(takeRow, (n) => n.id === "remake-take").length === 1);
  const labels = findAll(takeRow, (n) => n.className?.includes("take-card-meta")).map((n) => n.children.map((c) => c.textContent).join(" "));
  assert.deepEqual(labels, ["Take 1 Uploaded", "Take 2 Media"]);
  assert.equal(findAll(takeRow, (n) => n.textContent === "Use seed").length, 0);
  const overlapCheck = findAll(takeRow, (n) => n.tag === "input" && n.type === "checkbox")[0];
  assert.ok(overlapCheck);
  assert.equal(overlapCheck.checked, true);
});

test("settingsPanel renders the auto_score checkbox and saves changes to /score-settings", async () => {
  const find = (root, matches) => matches(root) ? root
    : root?.children?.map((child) => find(child, matches)).find(Boolean);
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    append(...nodes) { this.children.push(...nodes); },
    replaceWith(node) { Object.assign(this, node); },
    setAttribute(key, value) { this.props[key] = value; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
  const nodes = {inspector: h("aside", {id: "inspector"}), library: h("dialog", {id: "library"})};
  const $ = (id) => {
    if (!nodes[id]) nodes[id] = find(nodes.inspector, (node) => node?.id === id) || h("div", {id});
    return nodes[id];
  };
  const requests = [];
  const context = pageContext({
    H3PageCommon: {
      $, h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "",
      decisionScoreChips: () => [],
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg"),
    },
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, {method, body}) => {
      const parsed = JSON.parse(body);
      requests.push({url, method, body: parsed});
      return {ok: true, json: async () => ({...page.state.board, auto_score: parsed.auto_score})};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;
  const item = {
    id: "scene-A", number: 1, title: "Opening", mode: "Text to video", prompt: "Shot",
    seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "draft", state_label: "Not generated",
    issues: [], takes: [], in_use: null, cast: [], ref_images: [], ref_audios: [], ref_videos: [],
  };
  page.state.boot = {
    gpu: true, seconds: [5, 15], overlaps: [39], max_takes: 4,
    boards: [{id: "board-A", name: "Board A", generated: false}],
    subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    writer: {gemini_models: ["gemini-2.5-flash"], gemini_default: "gemini-2.5-flash", openai_models: ["gpt-4o"]},
  };
  page.state.board = {
    id: "board-A", name: "Board A", total: "0:05", done: 0, pending: 1, queue: [],
    auto_subtitles: false, auto_score: false, subtitle_language: "Spanish",
    scenes: [item], cast: [], versions: [],
  };
  page.state.sceneId = item.id;
  page.state.panel = "settings";
  page.renderInspector();

  const label = find(nodes.inspector, (node) => node?.tag === "label" && node.textContent?.includes("Automatically score each take in the background after generation"));
  assert.ok(label);
  const checkbox = find(label, (node) => node?.tag === "input" && node.type === "checkbox");
  assert.ok(checkbox);
  assert.equal(checkbox.checked, false);

  checkbox.checked = true;
  await checkbox.onchange({target: checkbox});
  assert.deepEqual(requests, [{
    url: "/storyboard/api/boards/board-A/score-settings",
    method: "PUT",
    body: {auto_score: true},
  }]);
  assert.equal(page.state.board.auto_score, true);
});

test("renderTakes shows pending pill, polls when another take is pending, and reports failed auto score", () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
  });
  const takeRow = h("div", {id: "take-row"});
  const takeConfirm = h("div", {id: "take-confirm"});
  const takeReview = h("div", {id: "take-review"});
  const takesPanel = h("div", {id: "takes-panel"});
  const nodes = {"take-row": takeRow, "take-confirm": takeConfirm, "take-review": takeReview, "takes-panel": takesPanel};
  const scheduled = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id], h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "good",
      decisionScoreChips: (review) => [h("span", {className: "review-chip"}, `Take score ${review.score}`)],
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    document: {addEventListener() {}},
    setTimeout(fn, delay) { scheduled.push(delay); return scheduled.length; },
    clearTimeout() {},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderTakes};\n})();"), context);
  const page = context.page;
  const sceneItem = {
    id: "s1", number: 1, kind: "generated", flow: false, overlap: 39, in_use: "t1",
    takes: [
      {id: "t1", number: 1, seed: 1, missing: false, review: {status: "failed", error: "Decision error"}},
      {id: "t2", number: 2, seed: 2, missing: false, review: {status: "pending"}},
    ],
  };
  page.state.boot = {gpu: false, library: false, writer: {gemini_models: []}};
  page.state.board = {id: "b1", scenes: [sceneItem]};
  page.state.sceneId = "s1";

  page.renderTakes();
  const pills = findAll(takeRow, (n) => n.className?.includes("take-score-pill"));
  assert.deepEqual(pills.map((p) => p.textContent), ["…"]);
  assert.ok(findAll(takeRow, (n) => n.textContent === "Auto score failed.").length === 1);
  assert.deepEqual(scheduled, [4000]);
});

test("decisionScoreRadar builds an interactive SVG radar chart for multi-aspect scores", () => {
  const makeNode = (tag, ns = null) => {
    const classes = new Set();
    const listeners = new Map();
    const node = {
      tag, ns, attrs: {}, children: [],
      classList: {
        toggle(name, force) {
          const add = force === undefined ? !classes.has(name) : Boolean(force);
          if (add) classes.add(name);
          else classes.delete(name);
          node.className = [...classes].join(" ");
          return add;
        },
        contains(name) { return classes.has(name); },
      },
      setAttribute(key, value) {
        this.attrs[key] = String(value);
        if (key === "class") {
          classes.clear();
          for (const part of String(value).split(/\s+/).filter(Boolean)) classes.add(part);
          node.className = [...classes].join(" ");
        }
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatch(type) {
        for (const fn of listeners.get(type) || []) fn({currentTarget: node, target: node});
      },
      append(...items) {
        for (const item of items) {
          if (item === null || item === undefined || item === false) continue;
          const child = typeof item === "string" ? {textContent: item} : item;
          this.children.push(child);
        }
      },
    };
    Object.defineProperty(node, "className", {
      get() { return [...classes].join(" "); },
      set(v) {
        classes.clear();
        for (const part of String(v || "").split(/\s+/).filter(Boolean)) classes.add(part);
      },
      configurable: true,
    });
    return node;
  };
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const context = vm.createContext({
    document: {
      createElement: (tag) => makeNode(tag),
      createElementNS: (ns, tag) => makeNode(tag, ns),
      createTextNode: (text) => ({textContent: String(text)}),
    },
    window: {frameElement: null},
    innerHeight: 900,
  });
  vm.runInContext(commonSource, context);
  const {decisionScoreRadar, scoreAxes} = context.H3PageCommon;

  assert.equal(decisionScoreRadar({status: "done", fit: 75, scores: {prompt: 75, visuals: 80}}), null);

  const review = {
    status: "done",
    score: 78,
    score_label: "Good take",
    ref_count: 2,
    advice: "Keep warm lighting",
    tags: ["close-up", "dialogue"],
    scores: {
      prompt: 80, visuals: 90, style: 85, camera: 75,
      action: 80, continuity: 65, audio: 75, speech: 55,
      references: 70, advice: 60,
    },
  };
  assert.equal(scoreAxes(review).length, 10);

  const card = decisionScoreRadar(review, {chipClass: "review-chip", includeTags: true, includeHeadline: true});
  assert.ok(card);
  const rings = findAll(card, (n) => n.tag === "circle" && n.classList?.contains("radar-ring"));
  const spokes = findAll(card, (n) => n.tag === "line" && n.classList?.contains("radar-spoke"));
  const polygons = findAll(card, (n) => n.tag === "polygon" && n.classList?.contains("radar-area"));
  const axisGroups = findAll(card, (n) => n.tag === "g" && n.classList?.contains("radar-axis"));
  const labels = findAll(card, (n) => n.tag === "text" && n.classList?.contains("radar-label"));
  const hits = findAll(card, (n) => n.tag === "circle" && n.classList?.contains("radar-hit"));
  const listItems = findAll(card, (n) => n.classList?.contains("score-radar-item"));
  const readout = findAll(card, (n) => n.classList?.contains("score-radar-readout"))[0];
  const tags = findAll(card, (n) => n.classList?.contains("score-radar-tags"))[0];

  assert.equal(rings.length, 5);
  assert.equal(spokes.length, 10);
  assert.equal(polygons.length, 1);
  assert.equal(polygons[0].attrs.points.split(" ").length, 10);
  assert.equal(axisGroups.length, 10);
  assert.deepEqual(labels.map((l) => l.children[0].textContent),
    ["Prompt", "Visuals", "Style", "Camera", "Action", "Continuity", "Audio", "Speech", "Refs", "Advice"]);
  assert.equal(listItems.length, 10);
  assert.equal(tags.children.length, 2);

  // Hovering/focusing an SVG hit target highlights both the axis group and the side list item.
  hits[2].dispatch("pointerenter");
  assert.equal(axisGroups[2].classList.contains("is-active"), true);
  assert.equal(listItems[2].classList.contains("is-active"), true);
  assert.equal(readout.children[0].textContent, "85");
  assert.equal(readout.children[1].textContent, "Style");
  hits[2].dispatch("pointerleave");
  assert.equal(axisGroups[2].classList.contains("is-active"), false);
  assert.equal(readout.children[1].textContent, "Hover or focus any aspect");
});

test("Review shows the radar and loads generation settings for the previewed take on demand", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, classList: {toggle() {}, contains(c) { return (this.className || "").split(/\s+/).includes(c); }},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
  });
  const takeRow = h("div", {id: "take-row"});
  const takeConfirm = h("div", {id: "take-confirm"});
  const takeReview = h("div", {id: "take-review"});
  const takesPanel = h("div", {id: "takes-panel"});
  const inspector = h("aside", {id: "inspector"});
  const nodes = {"take-row": takeRow, "take-confirm": takeConfirm, "take-review": takeReview, "takes-panel": takesPanel, inspector};
  const settingsRequests = [];
  const settingsText = '{"seed": 9223372036854775807, "steps": 14}';
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id], h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "good",
      scoreLevel: (v) => (v >= 85 ? "strong" : v >= 70 ? "good" : "fair"),
      decisionScoreChips: (review, {includeBreakdown = true} = {}) => includeBreakdown
        ? [h("span", {className: "review-chip"}, `Take score ${review.score}`), h("span", {className: "review-chip"}, "Visuals 90")]
        : [h("span", {className: "review-chip"}, `Take score ${review.score}`)],
      decisionScoreRadar: () => h("div", {className: "score-radar-card"}, "RADAR"),
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    async fetch(url, {method}) {
      settingsRequests.push([method, url]);
      return {ok: true, json: async () => ({settings: url.includes("/t2/") ? null : settingsText})};
    },
    document: {addEventListener() {}, querySelector: () => null},
    setTimeout() {}, clearTimeout() {},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderTakes, renderInspector};\n})();"), context);
  const page = context.page;
  const sceneItem = {
    id: "s1", number: 1, kind: "generated", mode: "Text to video", flow: false, overlap: 39, seconds: 5, issues: [], in_use: "t1",
    takes: [{
      id: "t1", number: 1, seed: 1, missing: false,
      review: {status: "done", score: 80, scores: {prompt: 80, visuals: 90, style: 85, camera: 75, action: 80, continuity: 65, audio: 75, speech: 55}},
    }, {id: "t2", number: 2, missing: false}],
  };
  page.state.boot = {gpu: false, library: false, seconds: [5, 15], overlaps: [39], max_takes: 3, writer: {gemini_models: []}};
  page.state.board = {id: "b1", cast: [], scenes: [sceneItem]};
  page.state.sceneId = "s1";

  page.renderTakes();
  const detail = findAll(takeRow, (n) => n.className === "take-detail")[0];
  assert.equal(findAll(takeRow, (n) => n.className === "score-radar-card").length, 0);
  assert.equal(findAll(detail, (n) => n.className === "review-chip").length, 1);

  const inspectBtn = findAll(detail, (n) => n.id === "inspect-take-review")[0];
  assert.ok(inspectBtn);
  inspectBtn.onclick();
  assert.equal(page.state.inspectorTab, "review");
  const initialReviewBox = findAll(inspector, (n) => n.className === "take-review-box")[0];
  assert.equal(findAll(inspector, (n) => n.className === "score-radar-card").length, 1);
  assert.ok(initialReviewBox);

  // Repeated renderTakes calls (e.g. background review polls) keep the Review tab DOM intact when nothing changed.
  page.renderTakes();
  assert.equal(findAll(inspector, (n) => n.className === "take-review-box")[0], initialReviewBox);

  const details = findAll(inspector, (n) => n.tag === "details")[0];
  assert.equal(details.children[0].textContent, "Generation settings");
  assert.equal(settingsRequests.length, 0);
  await details.ontoggle({currentTarget: {open: true}});
  assert.equal(findAll(details, (n) => n.tag === "pre")[0].textContent, settingsText);

  page.state.previewTake = "t2";
  page.renderTakes();
  const otherDetails = findAll(inspector, (n) => n.tag === "details")[0];
  await otherDetails.ontoggle({currentTarget: {open: true}});
  assert.equal(findAll(otherDetails, (n) => n.role === "status")[0].textContent,
    "No generation settings were saved for this take.");
  assert.deepEqual(settingsRequests, [
    ["GET", "/storyboard/api/boards/b1/scenes/s1/takes/t1/generation-settings"],
    ["GET", "/storyboard/api/boards/b1/scenes/s1/takes/t2/generation-settings"],
  ]);
});

test("scoreLevel maps scores into five distinct color levels", () => {
  const context = vm.createContext({
    document: {createElement: () => ({}), createElementNS: () => ({}), createTextNode: () => ({})},
    window: {frameElement: null},
    innerHeight: 900,
  });
  vm.runInContext(commonSource, context);
  const {scoreLevel} = context.H3PageCommon;

  assert.equal(scoreLevel(95), "strong");
  assert.equal(scoreLevel(85), "strong");
  assert.equal(scoreLevel(84), "good");
  assert.equal(scoreLevel(70), "good");
  assert.equal(scoreLevel(69), "fair");
  assert.equal(scoreLevel(55), "fair");
  assert.equal(scoreLevel(54), "weak");
  assert.equal(scoreLevel(40), "weak");
  assert.equal(scoreLevel(39), "poor");
  assert.equal(scoreLevel(0), "poor");
  assert.equal(scoreLevel(null), "");
  assert.equal(scoreLevel(undefined), "");
  assert.equal(scoreLevel("bad"), "");
});

function stageStripFixture({fetch, gpu = false} = {}) {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, classList: {toggle() {}, add() {}, remove() {}},
    textContent: children.filter((c) => typeof c === "string" || typeof c === "number").map(String).join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    append(...nodes) { this.children.push(...nodes.flat(Infinity).filter(Boolean)); },
    setAttribute(k, v) { this.props[k] = v; },
    getAttribute(k) { return this[k] ?? this.props?.[k] ?? null; },
    querySelectorAll() { return []; },
  });
  const nodes = {
    strip: h("div", {id: "strip"}),
    "strip-heading": h("span", {id: "strip-heading"}),
    "strip-actions": h("div", {id: "strip-actions"}),
    "take-row": h("div", {id: "take-row"}),
    "take-confirm": h("div", {id: "take-confirm"}),
    "take-review": h("div", {id: "take-review"}),
    "takes-panel": h("div", {id: "takes-panel"}),
    "subtitle-language": h("select", {id: "subtitle-language"}),
    "show-subtitles": h("input", {id: "show-subtitles"}),
    "show-translation": h("input", {id: "show-translation"}),
    "translate-scene": h("button", {id: "translate-scene"}),
    "translate-board": h("button", {id: "translate-board"}),
    "export-translation": h("input", {id: "export-translation"}),
    "burn-subtitles": h("input", {id: "burn-subtitles"}),
    "subtitle-status": h("p", {id: "subtitle-status"}),
    "stage-head": h("div", {id: "stage-head"}),
    preview: h("div", {id: "preview"}),
    "stage-notes": h("div", {id: "stage-notes"}),
    topbar: h("header", {id: "topbar"}),
    inspector: h("aside", {id: "inspector"}),
    editor: h("div", {id: "editor", hidden: false}),
    toast: h("div", {id: "toast"}),
  };
  const scheduled = [];
  const toasts = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id], h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast(msg, err) { toasts.push({msg, err: Boolean(err)}); }}),
      scoreTone: (v) => (v >= 70 ? "good" : v < 45 ? "warn" : ""),
      scoreLevel: (v) => (v >= 85 ? "strong" : v >= 70 ? "good" : v >= 55 ? "fair" : v >= 40 ? "weak" : "poor"),
      decisionScoreChips: (review) => [h("span", {className: "review-chip"}, `Take score ${review.score}`)],
      decisionScoreRadar: () => null,
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg"),
    },
    setTimeout(fn, delay) { scheduled.push(delay); return scheduled.length; },
    clearTimeout() {},
    fetch,
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderStrip, renderStripActions, renderTakes};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu, library: false, subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    boards: [{id: "b1", name: "Board", generated: true}],
    writer: {gemini_models: []},
  };
  return {page, nodes, findAll, scheduled, toasts};
}

test("renderStrip shows level-colored score badges on scene timeline thumbnails", () => {
  const {page, nodes, findAll} = stageStripFixture();
  page.state.board = {
    id: "b1",
    scenes: [
      {id: "s1", number: 1, title: "One", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t1",
        takes: [{id: "t1", number: 1, missing: false, review: {status: "done", score: 90, score_label: "Strong take"}}]},
      {id: "s2", number: 2, title: "Two", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t2",
        takes: [{id: "t2", number: 1, missing: false, review: {status: "done", score: 75, score_label: "Good take"}}]},
      {id: "s3", number: 3, title: "Three", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t3",
        takes: [{id: "t3", number: 1, missing: false, review: {status: "done", score: 60}}]},
      {id: "s4", number: 4, title: "Four", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t4",
        takes: [{id: "t4", number: 1, missing: false, review: {status: "done", score: 45}}]},
      {id: "s5", number: 5, title: "Five", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t5",
        takes: [{id: "t5", number: 1, missing: false, review: {status: "done", score: 25}}]},
      {id: "s6", number: 6, title: "Six", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t6",
        takes: [{id: "t6", number: 1, missing: false, review: {status: "pending"}}]},
      {id: "s7", number: 7, title: "Seven", seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "done", state_label: "Done", summary: "", in_use: "t7",
        takes: [{id: "t7", number: 1, missing: false, review: null}]},
      {id: "s8", number: 8, title: "Clip", seconds: 5, added_seconds: 5, flow: false, kind: "media", state: "done", state_label: "Done", summary: "", in_use: "t8",
        takes: [{id: "t8", number: 1, missing: false, review: {status: "done", score: 88}}]},
    ],
  };
  page.state.sceneId = "s1";
  page.renderStrip();

  const frames = findAll(nodes.strip, (n) => n.className === "frame");
  assert.equal(frames.length, 8);
  const badgeFor = (frame) => findAll(frame, (n) => n.className?.includes("thumb-score"))[0];
  assert.equal(badgeFor(frames[0]).textContent, "90");
  assert.ok(badgeFor(frames[0]).className.includes("score-level-strong"));
  assert.equal(badgeFor(frames[1]).textContent, "75");
  assert.ok(badgeFor(frames[1]).className.includes("score-level-good"));
  assert.equal(badgeFor(frames[2]).textContent, "60");
  assert.ok(badgeFor(frames[2]).className.includes("score-level-fair"));
  assert.equal(badgeFor(frames[3]).textContent, "45");
  assert.ok(badgeFor(frames[3]).className.includes("score-level-weak"));
  assert.equal(badgeFor(frames[4]).textContent, "25");
  assert.ok(badgeFor(frames[4]).className.includes("score-level-poor"));
  assert.equal(badgeFor(frames[5]).textContent, "…");
  assert.equal(badgeFor(frames[6]), undefined);
  assert.equal(badgeFor(frames[7]), undefined);
});

test("renderTakes and renderStripActions wire batch scoring and take thumbnail score levels", async () => {
  const calls = [];
  const {page, nodes, findAll, scheduled} = stageStripFixture({
    gpu: false,
    fetch: async (url, options = {}) => {
      calls.push({url, method: options.method || "GET", body: options.body ? JSON.parse(options.body) : null});
      return {
        ok: true,
        json: async () => ({
          ...page.state.board,
          scheduled: 2, already_scored: 1, pending: 1, skipped: 0,
        }),
      };
    },
  });
  page.state.board = {
    id: "b1", name: "Board", total: "0:15", done: 3, pending: 0, queue: [],
    subtitle_language: "Spanish", take_note: "", cast: [], versions: [],
    scenes: [
      {
        id: "s1", number: 1, title: "One", seconds: 5, added_seconds: 5, flow: false, kind: "generated",
        state: "done", state_label: "Done", summary: "", issues: [], in_use: "t2",
        takes: [
          {id: "t1", number: 1, missing: false, review: {status: "done", score: 88}},
          {id: "t2", number: 2, missing: false, review: null},
          {id: "t3", number: 3, missing: false, review: {status: "failed", error: "Oops"}},
          {id: "t4", number: 4, missing: false, review: {status: "pending"}},
          {id: "t5", number: 5, missing: true, review: null},
        ],
      },
      {
        id: "s2", number: 2, title: "Two", seconds: 5, added_seconds: 5, flow: false, kind: "generated",
        state: "done", state_label: "Done", summary: "", issues: [], in_use: "t20",
        takes: [{id: "t20", number: 1, missing: false, review: {status: "failed", error: "Err"}}],
      },
      {
        id: "s3", number: 3, title: "Media", seconds: 5, added_seconds: 5, flow: false, kind: "media",
        state: "done", state_label: "Done", summary: "", issues: [], in_use: "t30",
        takes: [{id: "t30", number: 1, missing: false, review: null}],
      },
    ],
  };
  page.state.sceneId = "s1";

  page.renderTakes();
  page.renderStripActions();

  const pills = findAll(nodes["take-row"], (n) => n.className?.includes("take-score-pill"));
  assert.equal(pills[0].textContent, "88");
  assert.ok(pills[0].className.includes("score-level-strong"));
  assert.equal(pills[1].textContent, "…");

  const sceneBatchBtn = findAll(nodes["take-row"], (n) => n.id === "score-scene-takes")[0];
  assert.ok(sceneBatchBtn);
  assert.equal(sceneBatchBtn.textContent, "Score unscored takes (2)");
  assert.equal(sceneBatchBtn.disabled, false);

  const boardBatchBtn = findAll(nodes["strip-actions"], (n) => n.id === "score-board-takes")[0];
  assert.ok(boardBatchBtn);
  assert.equal(boardBatchBtn.textContent, "Score in-use takes (2)");
  assert.equal(boardBatchBtn.disabled, false);

  await sceneBatchBtn.onclick();
  await boardBatchBtn.onclick();
  assert.deepEqual(calls.map((c) => [c.method, c.url]), [
    ["POST", "/storyboard/api/boards/b1/scenes/s1/score-takes"],
    ["POST", "/storyboard/api/boards/b1/score-takes"],
  ]);

  // Media scenes still keep the 4000ms review poll alive when another scene has a pending review.
  scheduled.length = 0;
  page.state.sceneId = "s3";
  page.renderTakes();
  assert.deepEqual(scheduled, [4000]);

  // Scenes with only uploaded/Media manual takes omit the batch-score button.
  page.state.board.scenes.push({
    id: "s4", number: 4, title: "Manual only", seconds: 5, added_seconds: 5, flow: false, kind: "generated",
    state: "done", state_label: "Done", summary: "", issues: [], in_use: "t40",
    takes: [{id: "t40", number: 1, source: "upload", missing: false, review: null}],
  });
  page.state.sceneId = "s4";
  page.renderTakes();
  assert.equal(findAll(nodes["take-row"], (n) => n.id === "score-scene-takes").length, 0);
});

test("Media & Cast exposes Media library for images, videos, and audio with Project and Global selection", async () => {
  const requests = [];
  let resolveSlowGlobal;
  let slowMode = false;
  const {page, item, find, inspector, library} = inspectorFixture(async (url, opts = {}) => {
    const method = opts.method || "GET";
    requests.push({url, method, body: opts.body ? JSON.parse(opts.body) : null});
    if (method === "PUT") return {ok: true, json: async () => null};
    if (slowMode) {
      return new Promise((resolve) => {
        resolveSlowGlobal = () => resolve({
          ok: true,
          json: async () => ({total: 1, items: [{caption: "Slow global", path: "/global/slow.png", thumb: "/t/slow.png"}]}),
        });
      });
    }
    const kind = new URL(url, "http://localhost").searchParams.get("kind");
    return {
      ok: true,
      json: async () => ({
        total: 1,
        items: [{caption: `Global ${kind}`, path: `/global/${kind}.dat`, thumb: `/t/${kind}.png`}],
      }),
    };
  });

  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };

  const scene2 = {
    id: "scene-B", number: 2, mode: "Reference media", prompt: "Second", seconds: 5,
    issues: [], takes: [], pictures: [], tags: [],
    cast: [], ref_images: [], ref_videos: [], ref_audios: [],
  };
  item.ref_images = [{name: "hero.png", path: "/proj/hero.png", thumb: "/t/hero.png", url: "/u/hero.png"}];
  item.ref_videos = [{name: "clip.mp4", path: "/proj/clip.mp4", poster: "/t/clip.png", url: "/u/clip.mp4"}];
  item.ref_audios = [{name: "voice.wav", path: "/proj/voice.wav", url: "/u/voice.wav"}];
  page.state.board = {
    id: "board-A",
    name: "Pilot",
    cast: [{name: "Mei", path: "/proj/mei.png", thumb: "/t/mei.png", url: "/u/mei.png"}],
    scenes: [item, scene2],
  };
  page.state.boot.library = false;
  page.state.sceneId = scene2.id;
  page.state.inspectorTab = "media";
  page.renderInspector();

  // Even without Global Media Library, project assets make Media library available across images, videos, and audio.
  const mediaButtons = findAll(inspector, (n) => n?.tag === "button" && n.textContent === "Media library");
  assert.equal(mediaButtons.length, 3);

  // Pick a project image from Extra images (includes Cast and Scene 1 images).
  mediaButtons[0].onclick();
  assert.equal(library.open, true);
  assert.ok(find(library, (n) => n?.tag === "button" && n.textContent === "Project Media Library (2)"));
  assert.equal(find(library, (n) => n?.tag === "button" && n.textContent === "Global Media Library"), undefined);
  const queryInput = find(library, (n) => n?.tag === "input" && n.type === "search");
  queryInput.value = "Mei";
  queryInput.oninput();
  assert.equal(findAll(library, (n) => n?.props?.["aria-label"] === "hero.png").length, 0);
  const meiCard = find(library, (n) => n?.props?.["aria-label"] === "Mei");
  assert.ok(meiCard);
  meiCard.onclick({currentTarget: meiCard});
  assert.equal(library.open, false);
  assert.deepEqual(requests.pop(), {
    url: "/storyboard/api/boards/board-A/scenes/scene-B/media/ref_images",
    method: "PUT",
    body: {source: "/proj/mei.png", scope: "project"},
  });

  // Pick a project video and a project audio (with sibling <audio> player).
  mediaButtons[1].onclick();
  const vidCard = find(library, (n) => n?.props?.["aria-label"] === "clip.mp4");
  assert.ok(vidCard);
  vidCard.onclick({currentTarget: vidCard});
  assert.deepEqual(requests.pop(), {
    url: "/storyboard/api/boards/board-A/scenes/scene-B/media/ref_videos",
    method: "PUT",
    body: {source: "/proj/clip.mp4", scope: "project"},
  });

  mediaButtons[2].onclick();
  assert.ok(find(library, (n) => n?.tag === "audio" && n.src === "/u/voice.wav"));
  const audCard = find(library, (n) => n?.props?.["aria-label"] === "voice.wav");
  assert.ok(audCard);
  assert.equal(find(audCard, (n) => n?.tag === "audio"), undefined);
  audCard.onclick({currentTarget: audCard});
  assert.deepEqual(requests.pop(), {
    url: "/storyboard/api/boards/board-A/scenes/scene-B/media/ref_audios",
    method: "PUT",
    body: {source: "/proj/voice.wav", scope: "project"},
  });

  // With Global Media Library enabled, user can switch to Global and select global audio without scope,
  // and stale global fetches after switching back to Project do not overwrite the project grid.
  page.state.boot.library = true;
  page.renderInspector();
  const audioBtnWithGlobal = findAll(inspector, (n) => n?.tag === "button" && n.textContent === "Media library")[2];
  audioBtnWithGlobal.onclick();
  const globalTab = find(library, (n) => n?.tag === "button" && n.textContent === "Global Media Library");
  const projectTab = find(library, (n) => n?.tag === "button" && n.textContent === "Project Media Library (1)");
  assert.ok(globalTab && projectTab);
  globalTab.onclick();
  await new Promise(setImmediate);
  const globalAudio = find(library, (n) => n?.props?.["aria-label"] === "Global audio");
  assert.ok(globalAudio);
  globalAudio.onclick({currentTarget: globalAudio});
  assert.deepEqual(requests.slice(-2), [
    {url: "/storyboard/api/library?kind=audio&limit=24&query=", method: "GET", body: null},
    {url: "/storyboard/api/boards/board-A/scenes/scene-B/media/ref_audios", method: "PUT", body: {source: "/global/audio.dat"}},
  ]);

  slowMode = true;
  findAll(inspector, (n) => n?.tag === "button" && n.textContent === "Media library")[0].onclick();
  find(library, (n) => n?.tag === "button" && n.textContent === "Global Media Library").onclick();
  find(library, (n) => n?.tag === "button" && n.textContent === "Project Media Library (2)").onclick();
  resolveSlowGlobal();
  await new Promise(setImmediate);
  assert.ok(find(library, (n) => n?.props?.["aria-label"] === "hero.png"));
  assert.equal(find(library, (n) => n?.props?.["aria-label"] === "Slow global"), undefined);

  // First / last frame mode also exposes Media library on First frame, Last frame, and Voices.
  scene2.mode = "First / last frame";
  scene2.flow = false;
  page.renderInspector();
  assert.equal(findAll(inspector, (n) => n?.tag === "button" && n.textContent === "Media library").length, 3);
});

test("autoPanel renders Resume button, ETA, recovered/blocked badges, and export options", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    append(...nodes) { this.children.push(...nodes.filter(Boolean)); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelectorAll() { return []; },
  });
  const nodes = {inspector: h("aside", {id: "inspector"}), topbar: h("header", {id: "topbar"})};
  const $ = (id) => nodes[id] || h("div", {id});
  const calls = [];
  const context = pageContext({
    H3PageCommon: {
      $, h, visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg")},
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, {method, body}) => {
      calls.push({url, method, body: body ? JSON.parse(body) : null});
      return {ok: true, json: async () => ({auto: {id: "q1", active: true, finished: 0, items: [{id: "b1", name: "B1", state: "waiting"}]}})};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector, startAuto, resumeAuto};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, seconds: [5, 15], overlaps: [39], max_takes: 4,
    boards: [{id: "b1", name: "Board 1", generated: false}],
    subtitle_languages: ["Spanish"], subtitle_models: ["gemma-4-26b-a4b-it"],
    writer: {gemini_models: ["gemini-2.5-flash"], gemini_default: "gemini-2.5-flash", openai_models: ["gpt-4o"]},
  };
  page.state.board = {id: "b1", name: "Board 1", scenes: [{id: "s1", number: 1, takes: [], cast: []}], cast: [], versions: []};
  page.state.sceneId = "s1";
  page.state.panel = "auto";
  page.state.autoBoards = [{id: "b1", name: "Board 1", scenes: 2, pending: 2, runnable: 2, needs_input: []}];
  page.state.auto = {
    id: "q1", active: false, resumable: true, blocked: 1, finished: 1,
    items: [
      {id: "b1", name: "Board 1", state: "recovered", detail: "Recovered"},
      {id: "b2", name: "Board 2", state: "blocked", detail: "Needs check"},
    ],
  };
  page.renderInspector();
  const retryLabel = findAll(nodes.inspector, (n) => n.tag === "label" && n.textContent.includes("55/100"))[0];
  const retry = retryLabel.children[0];
  assert.equal(retry.checked, false);
  retry.onchange({target: {checked: true}});
  assert.equal(page.state.autoRetry, true);
  const resumeBtn = findAll(nodes.inspector, (n) => n.id === "resume-auto-render")[0];
  assert.ok(resumeBtn);
  const badges = findAll(nodes.inspector, (n) => n.className?.includes("auto-badge")).map((n) => n.textContent);
  assert.deepEqual(badges, ["Recovered", "Needs review"]);
  await resumeBtn.onclick();
  assert.equal(calls[0].url, "/storyboard/api/auto/resume");
  assert.equal(calls[0].method, "POST");
});

test("renderTakes exposes Fit selector and A/B compare, and renderStripActions offers Stop after this scene", () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
  const takeRow = h("div", {id: "take-row"});
  const stripActions = h("div", {id: "strip-actions"});
  const preview = h("div", {id: "preview"});
  const nodes = {
    "take-row": takeRow, "take-confirm": h("div"), "take-review": h("div"), "takes-panel": h("div"),
    "strip-actions": stripActions, preview, "subtitle-language": h("select"), "show-subtitles": h("input"),
    "show-translation": h("input"), "translate-scene": h("button"), "translate-board": h("button"),
    "export-translation": h("input"), "burn-subtitles": h("input"), "subtitle-status": h("p"),
  };
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderTakes, renderStripActions, renderPreview};\n})();"), context);
  const page = context.page;
  const sceneItem = {
    id: "s1", number: 1, title: "S1", kind: "generated", flow: false, overlap: 39, seconds: 5,
    in_use: "t1",
    takes: [
      {id: "t1", number: 1, seed: 1, video: "/v1.mp4", missing: false},
      {id: "t2", number: 2, seed: 2, video: "/v2.mp4", missing: false},
    ],
  };
  page.state.boot = {
    gpu: true, library: true, subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    writer: {gemini_models: []},
  };
  page.state.board = {id: "b1", pending: 2, queue: ["s1", "s2"], subtitle_language: "Spanish", scenes: [sceneItem]};
  page.state.sceneId = "s1";
  page.state.run = {id: "r1", kind: "generate", active: true, status: "Sampling"};

  page.renderTakes();
  assert.equal(findAll(takeRow, (n) => n.id === "manual-take-fit").length, 1);
  const compareBtn = findAll(takeRow, (n) => n.id === "compare-takes-btn")[0];
  assert.ok(compareBtn);
  compareBtn.onclick();
  assert.equal(page.state.compareTakeId, "t2");
  assert.equal(findAll(preview, (n) => n.className === "ab-compare").length, 1);

  page.renderStripActions();
  assert.equal(findAll(stripActions, (n) => n.id === "stop-after-scene").length, 1);
});

test("outdated selected take offers Mark up to date and respects predecessor state", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root) return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const takeRow = h("div", {id: "take-row"});
  const nodes = {
    "take-row": takeRow,
    "take-confirm": h("div", {id: "take-confirm"}),
    "take-review": h("div", {id: "take-review"}),
    "takes-panel": h("section", {id: "takes-panel"}),
  };
  let called = null;
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, opts) => {
      called = {url, method: opts.method};
      return {ok: true, json: async () => ({
        id: "b1", pending: 0, queue: [], scenes: [{
          ...sceneItem, state: "done",
        }],
      })};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderTakes};\n})();"), context);
  const page = context.page;
  const sceneItem = {
    id: "s2", number: 2, title: "S2", kind: "generated", flow: true, previous_done: false,
    state: "outdated", issues: [], overlap: 39, seconds: 5, added_seconds: 5, start_seconds: 0, end_seconds: 5, in_use: "t1",
    takes: [{id: "t1", number: 1, seed: 1, video: "/v1.mp4", missing: false}],
  };
  page.state.boot = {gpu: true, library: true, boards: [], subtitle_languages: [], writer: {gemini_models: []}};
  page.state.board = {id: "b1", pending: 1, queue: [], scenes: [sceneItem]};
  page.state.sceneId = "s2";

  // Disabled while previous continuing scene is not done.
  page.renderTakes();
  let markBtn = findAll(takeRow, (n) => n.id === "mark-take-current")[0];
  assert.ok(markBtn);
  assert.equal(markBtn.disabled, true);

  // Enabled once previous scene is done; clicking posts to mark-current.
  sceneItem.previous_done = true;
  page.renderTakes();
  markBtn = findAll(takeRow, (n) => n.id === "mark-take-current")[0];
  assert.ok(markBtn);
  assert.equal(markBtn.disabled, false);
  await markBtn.onclick();
  assert.deepEqual(called, {url: "/storyboard/api/boards/b1/scenes/s2/takes/t1/mark-current", method: "POST"});

  // Hidden once the scene is done.
  sceneItem.state = "done";
  page.renderTakes();
  assert.equal(findAll(takeRow, (n) => n.id === "mark-take-current").length, 0);
});

test("Subtitle Studio supports Hy-MT2 1.8B local translator, cue editing, and burn-in export options", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const storage = new Map();
  const localStorage = {
    getItem: (k) => storage.get(k) ?? null,
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  };
  const inspector = h("aside", {id: "inspector"});
  const toast = h("div", {id: "toast"});
  const nodes = {inspector, toast};
  const context = pageContext({
    localStorage,
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: async () => ({ok: true, json: async () => ({id: "b1", scenes: []})}),
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector, translationOptions, subtitlesStudioPanel};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, library: true, boards: [],
    subtitle_languages: ["Japanese", "English"],
    subtitle_models: ["gemma-4-26b-a4b-it"],
    subtitle_translators: [{key: "hymt", label: "Hy-MT2 1.8B (local)", local: true}, {key: "gemini", label: "Gemini API", local: false}],
    writer: {gemini_models: []},
  };
  page.state.board = {
    id: "b1", name: "Noir", subtitle_language: "Japanese", auto_subtitles: true,
    scenes: [{
      id: "s1", number: 1, title: "Pier", kind: "generated", state: "done", issues: [],
      in_use: "t1", takes: [{
        id: "t1", number: 1, missing: false, subtitles: "/vtt", subtitle_source: "aligned",
        subtitle_count: 1, subtitle_translations: {Japanese: "/vtt-ja"},
      }],
    }],
  };
  page.state.sceneId = "s1";
  page.state.panel = "subtitles";
  page.state.subtitleCuesKey = "b1:t1:/vtt:Japanese:/vtt-ja";
  page.state.subtitleCues = [{index: 0, start: 0.2, end: 1.5, text: "Hello harbor.", translation: "こんにちは港。", words: [{text: "Hello", start: 0.2, end: 0.7}]}];

  // Start from a saved Gemini preference and switch to local Hy-MT2.
  page.state.subtitleTranslator = "gemini";
  assert.equal(page.translationOptions().translator, "gemini");
  page.renderInspector();
  const hymtBtn = findAll(inspector, (n) => n.tag === "button" && n.children.includes("Hy-MT2 1.8B"))[0];
  assert.ok(hymtBtn);
  hymtBtn.onclick();
  assert.equal(page.translationOptions().translator, "hymt");

  // Switching delivery to Burned-in updates burnSubtitles state.
  const burnBtn = findAll(inspector, (n) => n.tag === "button" && n.children.includes("Burned-in video"))[0];
  assert.ok(burnBtn);
  burnBtn.onclick();
  assert.equal(page.state.burnSubtitles, true);

  // Cue inputs and word timing chips render in the studio.
  const wordChips = findAll(inspector, (n) => n.className === "sub-word-chip");
  assert.equal(wordChips.length, 1);
});

test("Subtitle Studio batch transcribe button adapts to alignment status and passes force on regenerate", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const inspector = h("aside", {id: "inspector"});
  const nodes = {inspector};
  const posted = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, opts) => {
      if (opts?.method === "POST") {
        posted.push({url, body: opts?.body ? JSON.parse(opts.body) : null});
        return {ok: true, json: async () => ({run: {active: false}})};
      }
      if (url.includes("subtitles.json")) return {ok: true, json: async () => ({cues: []})};
      return {ok: true, json: async () => page.state.board};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;
  page.state.boot = {gpu: true, library: true, boards: [], subtitle_languages: ["Japanese"], subtitle_models: [], writer: {gemini_models: []}};
  const take1 = {id: "t1", number: 1, missing: false, subtitle_analyzed: false, subtitle_source: "prompt"};
  const take2 = {id: "t2", number: 1, missing: false, subtitle_analyzed: false, subtitle_source: "prompt"};
  page.state.board = {
    id: "b1", pending: 0, queue: [], subtitle_language: "Japanese",
    scenes: [
      {id: "s1", number: 1, title: "S1", kind: "generated", state: "done", issues: [], in_use: "t1", takes: [take1]},
      {id: "s2", number: 2, title: "S2", kind: "generated", state: "done", issues: [], in_use: "t2", takes: [take2]},
    ],
  };
  page.state.sceneId = "s1";
  page.state.panel = "subtitles";
  page.state.subtitleCues = [];
  page.state.subtitleCuesKey = "b1:t1::Japanese:";

  // 1. Neither aligned yet -> Transcribe all on GPU (2), force: false
  page.renderInspector();
  let btn = findAll(inspector, (n) => n.id === "studio-align-subtitles")[0];
  assert.equal(btn.textContent, "Transcribe all on GPU (2)");
  await btn.onclick();
  assert.deepEqual(posted.filter((p) => p.url.endsWith("/subtitles")).at(-1).body, {force: false});

  // 2. Partially aligned -> Transcribe all on GPU (1), force: false
  take1.subtitle_analyzed = true;
  take1.subtitle_source = "aligned";
  page.renderInspector();
  btn = findAll(inspector, (n) => n.id === "studio-align-subtitles")[0];
  assert.equal(btn.textContent, "Transcribe all on GPU (1)");

  // 3. All aligned -> Re-transcribe all on GPU, force: true
  take2.subtitle_analyzed = true;
  take2.subtitle_source = "aligned";
  page.renderInspector();
  btn = findAll(inspector, (n) => n.id === "studio-align-subtitles")[0];
  assert.equal(btn.textContent, "Re-transcribe all on GPU");
  await btn.onclick();
  assert.deepEqual(posted.filter((p) => p.url.endsWith("/subtitles")).at(-1).body, {force: true});

  // 4. Aligned take with error -> Transcribe all on GPU (1), force: false
  take2.subtitle_error = "Audio subtitle generation failed.";
  page.renderInspector();
  btn = findAll(inspector, (n) => n.id === "studio-align-subtitles")[0];
  assert.equal(btn.textContent, "Transcribe all on GPU (1)");
});

test("Uploaded Media scenes participate in unified Subtitle Studio transcribe, translate, and clear", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const inspector = h("aside", {id: "inspector"});
  const nodes = {inspector};
  const posted = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, opts) => {
      if (opts?.method === "POST") {
        posted.push({url, body: opts?.body ? JSON.parse(opts.body) : null});
        return {ok: true, json: async () => ({run: {active: false}})};
      }
      if (url.includes("subtitles.json")) {
        return {ok: true, json: async () => ({cues: []})};
      }
      return {ok: true, json: async () => page.state.board};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector, translationOptions};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, library: true, boards: [],
    subtitle_languages: ["Japanese"], subtitle_models: ["gemma-4-26b-a4b-it"],
    subtitle_translators: [
      {key: "hymt", label: "Hy-MT2 1.8B (local)"},
      {key: "llm", label: "Global LLM (System)"},
      {key: "gemini", label: "Gemini API"},
    ],
    writer: {gemini_models: []},
  };
  const mediaTake = {
    id: "tm1", number: 1, missing: false, subtitle_analyzed: false,
    subtitle_source: "none", subtitle_count: 0, subtitles: null, subtitle_translations: {},
  };
  page.state.board = {
    id: "b1", name: "Media Board", pending: 0, queue: [], subtitle_language: "Japanese",
    scenes: [
      {
        id: "sm1", number: 1, title: "Uploaded clip", kind: "media", state: "done",
        issues: [], in_use: "tm1", takes: [mediaTake],
      },
    ],
  };
  page.state.sceneId = "sm1";
  page.state.panel = "subtitles";
  page.state.subtitleCues = [];
  page.state.subtitleCuesKey = "b1:tm1::Japanese:";

  // 1. Subtitle Studio counts prepared Media scene and allows per-scene Transcribe posting scene_id + take_id.
  page.renderInspector();
  const studioAlignBtn = findAll(inspector, (n) => n.id === "studio-align-subtitles")[0];
  assert.ok(studioAlignBtn);
  assert.equal(studioAlignBtn.disabled, false);
  assert.equal(studioAlignBtn.textContent, "Transcribe all on GPU (1)");
  const studioTranscribeBtn = findAll(inspector, (n) => n.id === "studio-transcribe-take")[0];
  assert.ok(studioTranscribeBtn);
  assert.equal(studioTranscribeBtn.textContent, "Transcribe");
  await studioTranscribeBtn.onclick();
  assert.deepEqual(
    posted.filter((p) => p.url.endsWith("/subtitles")).at(-1).body,
    {force: true, scene_id: "sm1", take_id: "tm1"},
  );

  // 2. Translator 3-way selector switches cleanly between Global LLM, Gemini API, and Hy-MT2.
  const geminiBtn = findAll(inspector, (n) => n.tag === "button" && n.children.includes("Gemini API"))[0];
  const hymtBtn = findAll(inspector, (n) => n.tag === "button" && n.children.includes("Hy-MT2 1.8B"))[0];
  const llmBtn = findAll(inspector, (n) => n.tag === "button" && n.children.includes("Global LLM"))[0];
  assert.ok(geminiBtn && hymtBtn && llmBtn);
  geminiBtn.onclick();
  assert.equal(page.translationOptions().translator, "gemini");
  assert.equal(page.translationOptions().model, "gemma-4-26b-a4b-it");
  hymtBtn.onclick();
  assert.equal(page.translationOptions().translator, "hymt");
  llmBtn.onclick();
  assert.equal(page.translationOptions().translator, "llm");

  // 3. Once transcribed, shows Re-transcribe, Translate, Clear subtitles, and playback toggles.
  mediaTake.subtitle_analyzed = true;
  mediaTake.subtitle_source = "aligned";
  mediaTake.subtitle_count = 1;
  mediaTake.subtitles = "/storyboard/api/boards/b1/takes/tm1/subtitles.vtt?v=1";
  page.state.subtitleCuesKey = `b1:tm1:${mediaTake.subtitles}:Japanese:`;
  page.renderInspector();
  assert.equal(findAll(inspector, (n) => n.id === "studio-transcribe-take")[0].textContent, "Re-transcribe");
  assert.equal(findAll(inspector, (n) => n.id === "studio-translate-take")[0].textContent, "Translate");
  assert.ok(findAll(inspector, (n) => n.id === "studio-show-subtitles")[0]);
  assert.ok(findAll(inspector, (n) => n.tag === "button" && n.children.includes("Clear subtitles"))[0]);
});

test("Media scene inspector offers Use this video's resolution and posts /match-resolution", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const inspector = h("aside", {id: "inspector"});
  const nodes = {inspector};
  const posted = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, opts) => {
      posted.push({url, method: opts?.method || "GET"});
      return {ok: true, json: async () => page.state.board};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, library: true, boards: [],
    subtitle_languages: ["English"], subtitle_models: [], writer: {gemini_models: []},
  };
  page.state.board = {
    id: "b1", name: "Clip Board", settings: "832×480", done: 0, pending: 1, queue: [],
    scenes: [{
      id: "sm1", number: 1, title: "Uploaded HD", kind: "media", state: "draft",
      issues: [], takes: [], in_use: null, seconds: 4, added: "Adds 4 s.", runs_as: "Video from Media",
      context: "Plays a video from Media as it is.",
      video: {
        fit: "resize", canvas: [832, 480], grid_size: [1920, 1088], in: 0, out: 4,
        tail_frames: 73, min_seconds: 3.042, continued: false, can_reshape: true,
        clip: {url: "/v.mp4", poster: "/p.jpg", name: "hd.mp4", width: 1920, height: 1080, seconds: 4, audio: true},
        stills: {first: "/s1.jpg", last: "/s2.jpg"},
      },
    }],
  };
  page.state.sceneId = "sm1";

  page.renderInspector();
  const btn = findAll(inspector, (n) => n.id === "match-video-resolution")[0];
  assert.ok(btn);
  assert.equal(btn.textContent, "Use this video's resolution (1920×1088)");
  await btn.onclick();
  assert.equal(posted.at(-1).url, "/storyboard/api/boards/b1/scenes/sm1/match-resolution");

  // Once storyboard canvas matches grid_size, the button is no longer shown.
  page.state.board.scenes[0].video.canvas = [1920, 1088];
  page.renderInspector();
  assert.equal(findAll(inspector, (n) => n.id === "match-video-resolution").length, 0);
});

test("Subtitle Studio does not get stuck on Loading cues when invalidated mid-request", async () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n; },
    replaceWith() {},
    append(...n) { this.children.push(...n); },
    setAttribute(k, v) { this.props[k] = v; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const inspector = h("aside", {id: "inspector"});
  const nodes = {inspector};
  const resolvers = [];
  const context = pageContext({
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "", decisionScoreChips: () => [], llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], createElementNS: () => h("svg", {})},
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
    fetch: () => new Promise((resolve) => { resolvers.push(resolve); }),
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, library: true, boards: [],
    subtitle_languages: ["Chinese"], subtitle_models: [], writer: {gemini_models: []},
  };
  page.state.board = {
    id: "b1", name: "Long Clip", pending: 0, queue: [], subtitle_language: "Chinese",
    scenes: [{
      id: "sm1", number: 1, title: "Clip", kind: "media", state: "done", issues: [], in_use: "tm1",
      takes: [{
        id: "tm1", number: 1, missing: false, subtitle_analyzed: true, subtitle_source: "aligned",
        subtitle_count: 1, subtitles: "/vtt?v=1", subtitle_translations: {},
      }],
    }],
  };
  page.state.sceneId = "sm1";
  page.state.panel = "subtitles";

  // 1. First render triggers first fetch (in flight).
  page.renderInspector();
  assert.equal(page.state.subtitleCuesLoading, true);
  assert.equal(resolvers.length, 1);

  // 2. While first fetch is in flight, translation arrives / key is invalidated and panel re-renders.
  page.state.board.scenes[0].takes[0].subtitle_translations.Chinese = "/vtt?translation=Chinese";
  page.state.subtitleCuesKey = null;
  page.renderInspector();
  assert.equal(resolvers.length, 2);

  // 3. First (stale) fetch resolves — must NOT overwrite or clear loading for the second fetch.
  resolvers[0]({ok: true, json: async () => ({cues: [{start: 0, end: 1, text: "Stale", translation: ""}]})});
  await new Promise((r) => setImmediate(r));
  assert.equal(page.state.subtitleCuesLoading, true);

  // 4. Second (latest) fetch resolves — clears loading and renders translated cue.
  resolvers[1]({ok: true, json: async () => ({cues: [{start: 0, end: 1, text: "Hello", translation: "你好"}]})});
  await new Promise((r) => setImmediate(r));
  assert.equal(page.state.subtitleCuesLoading, false);
  assert.equal(page.state.subtitleCues.length, 1);
  assert.equal(page.state.subtitleCues[0].translation, "你好");
});

test("refined UI renders collision-free timeline, prompt syntax chips, timing meter, live subtitle monitor, and storage meter", () => {
  const findAll = (root, matches, out = []) => {
    if (!root || typeof root !== "object") return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => ({
    getContext: () => ({}),
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}, add() {}, remove() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string" || typeof c === "number").map(String).join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...n) { this.children = n.filter(Boolean); },
    replaceWith(node) { Object.assign(this, node); },
    append(...n) { this.children.push(...n.flat(Infinity).filter(Boolean)); },
    setAttribute(k, v) { this.props[k] = v; },
    getAttribute(k) { return this[k] ?? this.props?.[k] ?? null; },
    querySelector: () => null,
    querySelectorAll: () => [],
  });
  const nodes = {
    strip: h("div", {id: "strip"}),
    "strip-heading": h("h2", {id: "strip-heading"}),
    "filmstrip-ruler": h("div", {id: "filmstrip-ruler"}),
    inspector: h("aside", {id: "inspector"}),
    toast: h("div", {id: "toast"}),
  };
  let preview;
  const context = pageContext({
    H3RichSubtitles: {
      ...require("../h3_ui/page_static/rich_subtitles.js"),
      createRichSubtitleOverlay: undefined,
      createUnifiedSubtitleRenderer: () => (_ctx, time, scene) => {
        preview = { time, line: scene.primaryLine.line };
      },
    },
    H3PageCommon: {
      $: (id) => nodes[id] || h("div", {id}), h,
      visibleArea: () => ({top: 0, bottom: 800}), createToast: () => ({toast() {}}),
      scoreTone: () => "good", scoreLevel: (v) => (v >= 85 ? "strong" : "good"),
      decisionScoreChips: () => [], decisionScoreRadar: () => null, llmReviewNodes: () => [], copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg", {}),
    },
    URLSearchParams,
    setTimeout() {}, clearTimeout() {},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderStrip, renderInspector};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, library: true, seconds: [5, 15], overlaps: [25, 39], max_takes: 4,
    boards: [{id: "b1", name: "Chase", generated: true}],
    subtitle_languages: ["Chinese"], subtitle_models: ["gemma-4-26b-a4b-it"],
    writer: {gemini_models: ["gemini-2.5-flash"], gemini_default: "gemini-2.5-flash", openai_models: ["gpt-4o"]},
  };
  page.state.board = {
    id: "b1", name: "Chase", subtitle_language: "Chinese", auto_subtitles: true, auto_score: false,
    cast: [], versions: [],
    scenes: [
      {
        id: "s1", number: 1, title: "Overlook", seconds: 8, added_seconds: 8, start_seconds: 0, end_seconds: 8,
        flow: false, link: "cut", kind: "generated", mode: "Text to video", state: "done", state_label: "Done",
        summary: "", prompt: "Wide shot", issues: [], overlap: 39, takes_per_run: 1, seed: 42,
        cast: [], pictures: [], tags: [], ref_images: [], ref_videos: [], ref_audios: [],
        in_use: "t1", takes: [{
          id: "t1", number: 1, missing: false, subtitles: "/vtt", subtitle_source: "aligned",
          subtitle_translations: {Chinese: "/vtt-zh"}, review: {status: "done", score: 88},
        }],
      },
      {
        id: "s2", number: 2, title: "Leap", seconds: 8, added_seconds: 6.4, start_seconds: 8, end_seconds: 14.4,
        flow: true, link: "flow", kind: "generated", mode: "Reference media", state: "outdated", state_label: "Out of date",
        summary: "", prompt: "Vault", issues: [], overlap: 39, takes_per_run: 1, seed: -1,
        cast: [], pictures: [], tags: [], ref_images: [], ref_videos: [], ref_audios: [],
        in_use: null, takes: [],
      },
    ],
  };
  page.state.sceneId = "s1";

  // 1. Filmstrip ruler + non-overlapping frame timecode & subtitle pills
  page.renderStrip();
  assert.equal(nodes["filmstrip-ruler"].hidden, false);
  assert.equal(findAll(nodes["filmstrip-ruler"], (n) => n.className?.includes("filmstrip-ruler-seg")).length, 2);
  const firstFrame = findAll(nodes.strip, (n) => n.className === "frame")[0];
  const thumbWrap = findAll(firstFrame, (n) => n.className === "thumb-wrap")[0];
  assert.equal(findAll(thumbWrap, (n) => n.className?.includes("thumb-sub")).length, 0);
  assert.equal(findAll(firstFrame, (n) => n.className?.includes("frame-tc")).length, 1);
  assert.equal(findAll(firstFrame, (n) => n.className?.includes("thumb-sub")).length, 1);

  // 2. Prompt syntax quick-insert chips, Media quick mode switcher, Timing overlap meter
  page.state.inspectorTab = "prompt";
  Object.assign(page.state.board.scenes[0], {silent_acting: true, silent_acting_strength: 1.4});
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.id === "scene-silent-acting-strength")[0].textContent, "1.40");
  assert.equal(findAll(nodes.inspector, (n) => n.tag === "button" && n.textContent === "Reset to 0.50").length, 1);
  assert.equal(findAll(nodes.inspector, (n) => n.tag === "button" && n.className?.includes("syntax-chip")).length, 3);
  page.state.inspectorTab = "media";
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.className === "media-empty-card").length, 1);
  page.state.sceneId = "s2";
  page.state.inspectorTab = "timing";
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.className === "timing-meter-bar").length, 1);
  const importedScene = page.state.board.scenes[1];
  importedScene.in_use = "external";
  importedScene.takes = [{id: "external", number: 1, source: "upload", duration: 4, prefix_frames: 24}];
  importedScene.end_seconds = importedScene.start_seconds + 3;
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.textContent === "Net added: +3s").length, 1);
  assert.equal(findAll(nodes.inspector, (n) => n.textContent === "Overlap: 1s (24f)").length, 1);

  // 3. Subtitle Studio live 16:9 caption preview monitor
  page.state.sceneId = "s1";
  page.state.panel = "subtitles";
  page.state.subtitleCuesKey = "b1:t1:/vtt:Chinese:/vtt-zh";
  page.state.subtitleCues = [{start: 0.4, end: 2.0, text: "Clear the ledge", translation: "跃过边缘", words: [{text: "Clear", start: 0.4}, {text: "ledge", start: 1.2}]}];
  page.state.subtitleCues.push({start: 3, end: 4, text: "Jump now", words: [{text: "Jump", start: 3}, {text: "now", start: 3.5}]});
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.className === "sub-live-preview").length, 1);
  findAll(nodes.inspector, (n) => n.className === "sub-word-chip")[2].onclick();
  assert.equal(preview.line.text, "Jump now");
  assert.equal(preview.line.words[0].text, "Jump");
  assert.equal(preview.time, 3.05);

  // 4. Settings visual disk storage meter
  page.state.panel = "settings";
  page.state.storage = {boardId: "b1", data: {total_bytes: 400000, total_takes: 4, unused_takes: 2, unused_take_bytes: 250000}};
  page.renderInspector();
  assert.equal(findAll(nodes.inspector, (n) => n.className === "storage-meter").length, 1);
});

test("Settings Use my current MiniMax H3 settings defaults Skip resolution on and forwards it", async () => {
  const find = (root, matches) => matches(root) ? root
    : root?.children?.map((child) => find(child, matches)).find(Boolean);
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props, style: {}, dataset: {}, classList: {toggle() {}},
    textTracks: {addEventListener() {}},
    addEventListener() {},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
    append(...nodes) { this.children.push(...nodes); },
    replaceWith(node) { Object.assign(this, node); },
    setAttribute(key, value) { this.props[key] = value; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
  const nodes = {inspector: h("aside", {id: "inspector"}), library: h("dialog", {id: "library"})};
  const $ = (id) => {
    if (!nodes[id]) nodes[id] = find(nodes.inspector, (node) => node?.id === id) || h("div", {id});
    return nodes[id];
  };
  const requests = [];
  const context = pageContext({
    H3PageCommon: {
      $, h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "",
      decisionScoreChips: () => [],
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg"),
    },
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, {method, body}) => {
      requests.push({url, method, body: body ? JSON.parse(body) : null});
      return {ok: true, json: async () => page.state.board};
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;
  const item = {
    id: "scene-A", number: 1, title: "Opening", mode: "Text to video", prompt: "Shot",
    seconds: 5, added_seconds: 5, flow: false, kind: "generated", state: "draft", state_label: "Not generated",
    issues: [], takes: [], in_use: null, cast: [], ref_images: [], ref_audios: [], ref_videos: [],
  };
  page.state.boot = {
    gpu: true, seconds: [5, 15], overlaps: [39], max_takes: 4,
    boards: [{id: "board-A", name: "Board A", generated: false}],
    subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    writer: {gemini_models: ["gemini-2.5-flash"], gemini_default: "gemini-2.5-flash", openai_models: ["gpt-4o"]},
  };
  page.state.board = {
    id: "board-A", name: "Board A", total: "0:05", done: 0, pending: 1, queue: [],
    auto_subtitles: false, auto_score: false, subtitle_language: "Spanish",
    scenes: [item], cast: [], versions: [],
  };
  page.state.sceneId = item.id;
  page.state.panel = "settings";
  page.renderInspector();

  const skip = find(nodes.inspector, (node) => node?.id === "skip-profile-resolution");
  assert.ok(skip);
  assert.equal(skip.checked, true);
  assert.equal(page.state.skipProfileResolution, true);

  const applyButton = find(nodes.inspector, (node) => node?.tag === "button" && node.textContent === "Use my current MiniMax H3 settings");
  assert.ok(applyButton);
  await applyButton.onclick();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/storyboard/api/boards/board-A/profile");
  assert.deepEqual(requests[0].body, {skip_resolution: true});

  skip.checked = false;
  skip.onchange({target: skip});
  assert.equal(page.state.skipProfileResolution, false);
  await applyButton.onclick();
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[1].body, {skip_resolution: false});
});

test("Storyboard settings Resolution card supports presets, swap, custom dimensions, and PUT /resolution", async () => {
  const find = (root, matches) => matches(root) ? root
    : root?.children?.map((child) => find(child, matches)).find(Boolean);
  const h = (tag, props = {}, ...children) => ({
    tag, props, ...props,
    classList: {toggle() {}, add() {}, remove() {}, contains: () => false},
    textContent: children.filter((c) => typeof c === "string").join(""),
    children: children.flat(Infinity).filter(Boolean),
    append(...items) { this.children.push(...items.flat(Infinity).filter(Boolean)); },
    replaceChildren(...items) { this.children = items.flat(Infinity).filter(Boolean); },
    replaceWith(node) { Object.assign(this, node); },
    setAttribute(key, value) { this.props[key] = value; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  });
  const nodes = {inspector: h("aside", {id: "inspector"}), library: h("dialog", {id: "library"})};
  const $ = (id) => {
    if (!nodes[id]) nodes[id] = find(nodes.inspector, (node) => node?.id === id) || h("div", {id});
    return nodes[id];
  };
  const requests = [];
  const context = pageContext({
    H3PageCommon: {
      $, h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "",
      decisionScoreChips: () => [],
      llmReviewNodes: () => [],
      copyToClipboard() {},
    },
    document: {
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg"),
    },
    setTimeout() {}, clearTimeout() {},
    fetch: async (url, {method, body} = {}) => {
      const parsed = body ? JSON.parse(body) : null;
      requests.push({url, method: method || "GET", body: parsed});
      return {
        ok: true,
        json: async () => ({
          ...context.page.state.board,
          canvas: [parsed.width, parsed.height],
          settings: `Profile · ${parsed.width}×${parsed.height}`,
        }),
      };
    },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, renderInspector};\n})();"), context);
  const page = context.page;

  const item = {
    id: "scene-1", number: 1, title: "Opening", prompt: "Rain.", seconds: 5,
    link: "cut", flow: false, overlap: 39, seed: -1, takes_per_run: 1, cast: [],
    mode: "Text to video", runs_as: "Text to video", state: "draft", state_label: "Not generated",
    previous_done: true, summary: "Opening · text only", context: "", issues: [], hint: "",
    added: "Adds 5 s.", added_seconds: 5, tags: [], pictures: [],
    first_image: null, last_image: null, ref_images: [], ref_videos: [], ref_audios: [],
    takes: [], in_use: null, outdated_reasons: [], thumb: null, kind: "generated", video: null,
  };
  page.state.boot = {
    gpu: false, seconds: [5, 15], overlaps: [39], max_takes: 4,
    boards: [{id: "board-R", name: "Board R", generated: false}],
    subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    resolutions: [
      {tier: "draft", label: "16:9 · 1376×768", width: 1376, height: 768},
      {tier: "fast", label: "16:9 · 1920×1088", width: 1920, height: 1088},
    ],
    writer: {gemini_models: ["gemini-2.5-flash"], gemini_default: "gemini-2.5-flash", openai_models: ["gpt-4o"]},
  };
  page.state.board = {
    id: "board-R", name: "Board R", settings: "Profile · 1376×768", canvas: [1376, 768],
    total: "0:05", done: 0, pending: 1, queue: [],
    auto_subtitles: false, auto_score: false, subtitle_language: "Spanish",
    scenes: [item], cast: [], versions: [],
  };
  page.state.sceneId = item.id;
  page.state.panel = "settings";
  page.renderInspector();

  const preset = find(nodes.inspector, (node) => node?.id === "settings-resolution-preset");
  const applyBtn = find(nodes.inspector, (node) => node?.id === "settings-apply-resolution");
  assert.ok(preset);
  assert.ok(applyBtn);
  assert.equal(applyBtn.disabled, true);

  // Choose 1920x1088 preset and apply.
  preset.value = "1920x1088";
  preset.onchange({target: preset});
  const applyAfterPreset = find(nodes.inspector, (node) => node?.id === "settings-apply-resolution");
  assert.equal(applyAfterPreset.disabled, false);
  await applyAfterPreset.onclick();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].method, "PUT");
  assert.equal(requests[0].url, "/storyboard/api/boards/board-R/resolution");
  assert.deepEqual(requests[0].body, {width: 1920, height: 1088});

  // Swap width and height -> 1088x1920; with done > 0 it asks for confirmation first.
  page.state.board.done = 1;
  page.renderInspector();
  const swapBtn = find(nodes.inspector, (node) => node?.id === "settings-resolution-swap");
  assert.ok(swapBtn);
  swapBtn.onclick();
  const applySwapped = find(nodes.inspector, (node) => node?.id === "settings-apply-resolution");
  assert.equal(applySwapped.disabled, false);
  await applySwapped.onclick();
  assert.equal(requests.length, 1);
  assert.equal(page.state.confirmResolution, true);

  const confirmBtn = find(nodes.inspector, (node) => node?.tag === "button" && node.textContent === "Apply resolution");
  assert.ok(confirmBtn);
  await confirmBtn.onclick();
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[1].body, {width: 1088, height: 1920});
});

test("playFullVideo seeks past overlap before play, reuses preloaded standby on Next, and shows seamless preview on join finish", async () => {
  const find = (root, matches) => matches(root) ? root
    : root?.children?.map((child) => find(child, matches)).find(Boolean);
  const findAll = (root, matches, out = []) => {
    if (!root) return out;
    if (matches(root)) out.push(root);
    for (const child of root.children || []) findAll(child, matches, out);
    return out;
  };
  const h = (tag, props = {}, ...children) => {
    const el = {
      tag, props: {...props}, ...props, style: {}, dataset: {},
      className: props.className || "",
      classList: {
        _set: new Set((props.className || "").split(/\s+/).filter(Boolean)),
        add(...cls) { cls.forEach((c) => this._set.add(c)); },
        remove(...cls) { cls.forEach((c) => this._set.delete(c)); },
        contains(c) { return this._set.has(c); },
        toggle(c, on) { if (on) this._set.add(c); else this._set.delete(c); },
      },
      isConnected: true,
      readyState: 0,
      currentTime: 0,
      playCalls: [],
      paused: true,
      textTracks: {addEventListener() {}},
      addEventListener() {},
      pause() { this.paused = true; },
      load() {},
      removeAttribute(name) { delete this[name]; delete this.props[name]; },
      getAttribute(name) { return this[name] ?? this.props[name] ?? null; },
      setAttribute(name, value) { this[name] = value; this.props[name] = value; },
      play() { this.paused = false; this.playCalls.push(this.currentTime); return Promise.resolve(); },
      textContent: children.filter((c) => typeof c === "string").join(""),
      children: children.flat(Infinity).filter(Boolean),
      replaceChildren(...nodes) { this.children = nodes.filter(Boolean); },
      append(...nodes) { this.children.push(...nodes); },
      querySelector(sel) {
        if (sel === "track") return find(this, (n) => n?.tag === "track") || null;
        if (sel === ".full-video-viewport") return find(this, (n) => n?.className?.includes("full-video-viewport")) || null;
        if (sel === "video") return find(this, (n) => n?.tag === "video") || null;
        return null;
      },
      querySelectorAll(sel) {
        if (sel === "video") return findAll(this, (n) => n?.tag === "video");
        return [];
      },
    };
    return el;
  };
  const nodes = {
    "full-video": h("div", {id: "full-video"}),
    preview: h("div", {id: "preview"}),
    "strip-actions": h("div", {id: "strip-actions"}),
    inspector: h("aside", {id: "inspector"}),
    editor: h("div", {id: "editor", hidden: false}),
  };
  const $ = (id) => nodes[id] || (nodes[id] = h("div", {id}));
  let llmWatcher = null;
  const context = pageContext({
    H3PageCommon: {
      $, h,
      visibleArea: () => ({top: 0, bottom: 800}),
      createToast: () => ({toast() {}}),
      scoreTone: () => "",
      scoreLevel: () => "",
      decisionScoreChips: () => [],
      llmReviewNodes: () => [],
      copyToClipboard() {},
      watchGlobalLlm(fn) { llmWatcher = fn; },
    },
    document: {
      fullscreenEnabled: false,
      addEventListener() {},
      querySelector: () => null,
      querySelectorAll: () => [],
      createElementNS: () => h("svg"),
    },
    setTimeout() {}, clearTimeout() {},
    fetch: async () => ({ok: true, json: async () => ({run: {id: "join-1", kind: "join", active: true, revision: 0, status: "Joining…"}})}),
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, playFullVideo, joinPreview, followRun, renderInspector};\n})();"), context);
  const page = context.page;
  page.state.boot = {
    gpu: true, seconds: [5, 15], overlaps: [39], max_takes: 4,
    boards: [{id: "b1", name: "Demo", generated: true}],
    subtitle_languages: ["Spanish"], subtitle_models: ["gemma"],
    global_llm: {summary: "Old LLM"},
  };
  page.state.board = {
    id: "b1", name: "Demo", total: "0:08", done: 2, pending: 0, queue: [],
    scenes: [
      {
        id: "s1", number: 1, title: "Open", seconds: 5, added_seconds: 5, start_seconds: 0, end_seconds: 5,
        state: "done", issues: [], in_use: "t1", takes: [{id: "t1", number: 1, video: "/v1.mp4", preview_start: 0, missing: false}],
      },
      {
        id: "s2", number: 2, title: "Next", seconds: 5, added_seconds: 3.4, start_seconds: 5, end_seconds: 8.4,
        state: "done", issues: [], in_use: "t2", takes: [{id: "t2", number: 1, video: "/v2.mp4", preview_start: 1.625, missing: false}],
      },
    ],
    cast: [], versions: [],
  };
  page.state.sceneId = "s1";

  await page.playFullVideo();
  const [v1, v2] = nodes["full-video"].querySelectorAll("video");
  assert.equal(v1.src, "/v1.mp4");
  assert.equal(v2.src, "/v2.mp4");
  assert.equal(v1.playCalls.length, 1);

  // Jump to scene 2 BEFORE standby metadata loads -> must NOT call play() until loadedmetadata + seeked!
  const nextBtn = find(nodes["full-video"], (n) => n?.tag === "button" && n.textContent === "Next →");
  assert.ok(nextBtn);
  nextBtn.onclick();
  assert.equal(v2.playCalls.length, 0, "must wait for overlap seek before playing");
  v2.readyState = 4;
  v2.onloadedmetadata();
  assert.equal(v2.currentTime, 1.625);
  assert.equal(v2.playCalls.length, 0, "must wait for seeked event before playing");
  v2.onseeked();
  assert.equal(v2.playCalls.length, 1);
  assert.equal(v2.playCalls[0], 1.625);

  // Trigger "Render seamless preview" while .full-video-viewport is open, then finish the join run:
  // showJoinedVideo MUST replace the viewport with the rendered preview MP4.
  await page.joinPreview();
  page.followRun({
    id: "join-1", kind: "join", active: false, revision: 1,
    status: "Done.", message: "Full video ready.", result_url: "/preview.mp4",
  });
  const joinedVideo = find(nodes["full-video"], (n) => n?.tag === "video" && n.src === "/preview.mp4");
  assert.ok(joinedVideo, "seamless preview video should appear even when playlist viewport was open");
});

test("subtitle preview reuses lines and ignores late responses from another take", async () => {
  const pending = [];
  let frame;
  const context = pageContext({
    AbortController,
    H3PageCommon: {
      createToast: () => ({}),
      createClient: () => ({ request: () => new Promise(resolve => pending.push(resolve)) }),
    },
    H3RichSubtitles: {
      ...require("../h3_ui/page_static/rich_subtitles.js"),
      createRichSubtitleOverlay: () => ({ sync(value) { frame = value; } }),
    },
    document: { addEventListener() {} },
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, bindPreviewOverlay, syncPreviewOverlayNow};\n})();"), context);
  const { state, bindPreviewOverlay, syncPreviewOverlayNow } = context.page;
  state.showTranslation = false;
  state.board = { id: "b1", subtitle_language: "Japanese", subtitle_options: { layout: "translated" } };
  state.boot = { subtitle_languages: ["Japanese"] };
  const video = { isConnected: true, paused: true, addEventListener() {} };
  for (const id of ["a", "b", "b"]) bindPreviewOverlay(video, { id, subtitles: id });
  assert.equal(pending.length, 2);
  pending[1]({ cues: [{ start: 0, end: 1, text: "Hello", translation: "こんにちは" }] });
  await new Promise(setImmediate);
  const original = frame.lines;
  assert.equal(original[0].text, "Hello");
  pending[0]({ cues: [] });
  await new Promise(setImmediate);
  syncPreviewOverlayNow();
  assert.equal(frame.lines, original);
  state.showTranslation = true;
  syncPreviewOverlayNow();
  assert.equal(frame.lines[0].text, "こんにちは");
});

test("failed PATCH 503 blocks POST /generate and retains unsaved edit", async () => {
  const calls = [];
  const toasts = [];
  const nodeStub = (id = "") => ({
    id, style: {}, children: [], textContent: "", className: "", hidden: false,
    replaceChildren(...n) { this.children = n; },
    setAttribute() {}, addEventListener() {}, append(...n) { this.children.push(...n); },
    querySelector: () => null, querySelectorAll: () => [],
    classList: {toggle() {}, add() {}, remove() {}},
  });
  const nodes = {};
  const getNode = (id) => (nodes[id] ||= nodeStub(id));
  const context = pageContext({
    setTimeout: () => 1, clearTimeout() {},
    H3PageCommon: {
      $: getNode,
      createToast: () => ({toast: (msg, err) => toasts.push({msg, err})}),
      createClient: () => ({
        request: async (method, url, body) => {
          calls.push({method, url, body});
          if (method === "PATCH") {
            const err = new Error("Service Unavailable");
            err.status = 503;
            throw err;
          }
          return {run: {active: true, kind: "generate"}};
        },
      }),
    },
    document: {addEventListener() {}, createElementNS: () => nodeStub(), querySelector: () => null, querySelectorAll: () => []},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, edit, startGeneration, exportToMedia};\n})();"), context);
  const {state, edit, startGeneration} = context.page;
  state.boot = {gpu: true, boards: [{id: "b1", name: "Film"}], seconds: [2, 15]};
  state.board = {
    id: "b1", name: "Film", total: "0:08", done: 1, pending: 0, queue: [], cast: [], versions: [], canvas: [1280, 720],
    scenes: [{
      id: "s1", number: 1, title: "Opening", prompt: "Old prompt", seconds: 8, kind: "generated",
      mode: "Text to video", runs_as: "Text to video", state: "outdated", state_label: "Outdated",
      issues: [], diagnostics: [], takes: [{id: "t1", number: 1, video: "/v1.mp4", missing: false}], in_use: "t1",
      pictures: [], ref_images: [], ref_videos: [], ref_audios: [],
    }],
  };
  state.sceneId = "s1";

  edit("prompt", "New unsaved prompt");
  await startGeneration({action: "scene", scene_id: "s1"});
  assert.equal(calls.filter((c) => c.url.endsWith("/generate")).length, 0, "POST /generate must be blocked when PATCH 503 fails");
  assert.equal(state.saveStatus, "offline");
  assert.equal(state.board.scenes[0].prompt, "New unsaved prompt");
  assert.ok(toasts.some((t) => t.err && t.msg.includes("Cannot generate")));

  // Verify exportToMedia requires explicit confirmation when outdated scenes exist
  const context2 = pageContext({
    setTimeout: () => 1, clearTimeout() {},
    H3PageCommon: {
      $: getNode,
      createToast: () => ({toast: (msg, err) => toasts.push({msg, err})}),
      createClient: () => ({
        request: async (method, url, body) => {
          calls.push({method, url, body});
          return {run: {active: true, kind: "export"}};
        },
      }),
    },
    document: {addEventListener() {}, createElementNS: () => nodeStub(), querySelector: () => null, querySelectorAll: () => []},
  });
  vm.runInContext(source.replace(/  start\(\);\s*\}\)\(\);\s*$/,
    "  globalThis.page = {state, exportToMedia};\n})();"), context2);
  context2.page.state.boot = state.boot;
  context2.page.state.board = state.board;
  context2.page.state.sceneId = "s1";
  context2.page.state.previewKey = "t1";
  await context2.page.exportToMedia();
  assert.ok(context2.page.state.confirmExport, "exportToMedia must prompt for confirmation when outdated scenes exist");
  assert.equal(calls.filter((c) => c.url.endsWith("/join")).length, 0, "POST /join must wait for explicit confirmation");
});
