// Picture slot cards, carried-frame row, and 6-section Viggle Remake prompt outline UI.
import {CROSS, UP_SVG, DOWN_SVG, svg, fileUrl, remapPictureTags} from "./helpers.js";

export function createPicturesAndPromptUI(ctx) {
  const {
    state, $, h, button, toast, safely, post, gpu,
    openWindow, windows, clock, playheadPin, emptySlot, selection,
    uploadPictureFile, afterPictures, measure, quickEdit, setFrame,
    renderViewer, replacePicture, sendToImage, useLatestFromLibrary,
    openLibrary, addPicture, changed, autosave, queueCheck,
  } = ctx;

  const isViduS3 = () => state.mode === "Vidu S3";
  const activeSections = () => (isViduS3() && state.boot?.vidu_s3?.sections?.length
    ? state.boot.vidu_s3.sections
    : state.boot.sections);

  // Where each section's header and body sit in the prompt, keyed by name. Each body runs to the next header.
  const sectionSpans = (text) => {
    const vidu = isViduS3();
    const found = activeSections().map((name) => {
      const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const pattern = vidu
        ? new RegExp(`^[ \\t]*(?:#+[ \\t]*)?${escaped}[ \\t]*:?[ \\t]*(?:\\r?\\n|$)`, "im")
        : new RegExp(`^[ \\t]*${escaped}[ \\t]*:[ \\t]*`, "m");
      const match = pattern.exec(text);
      return match ? {name, header: match.index, body: match.index + match[0].length} : null;
    }).filter(Boolean).sort((a, b) => a.header - b.header);
    return Object.fromEntries(found.map((span, index) => [span.name, {...span, end: found[index + 1]?.header ?? text.length}]));
  };
  const presentSections = (text) => {
    const spans = sectionSpans(text);
    return activeSections().filter((name) => spans[name]);
  };

  const bindSlotDrop = (node, slotIndex) => {
    node.addEventListener("dragover", (event) => {
      event.preventDefault();
      node.classList.add("over");
    });
    node.addEventListener("dragleave", () => node.classList.remove("over"));
    node.addEventListener("drop", (event) => {
      event.preventDefault();
      node.classList.remove("over");
      const file = event.dataTransfer?.files?.[0];
      if (file) uploadPictureFile(file, slotIndex);
    });
  };

  const applyPromptTagRemap = (mapping, reason) => {
    const area = $("prompt");
    const {text, changed: didChange} = remapPictureTags(area.value, mapping);
    if (didChange) {
      state.previous = area.value;
      area.value = text;
      renderPromptMeta();
      toast(reason);
    }
  };

  const removeSlotCompacted = (index) => {
    const filledBefore = state.slots.map((item, idx) => (item ? idx : -1)).filter((idx) => idx >= 0);
    state.slots[index] = null;
    const kept = state.slots.filter(Boolean);
    const mapping = {};
    let nextNum = 1;
    for (const oldIdx of filledBefore) {
      if (oldIdx === index) continue;
      if (oldIdx + 1 !== nextNum) mapping[oldIdx + 1] = nextNum;
      nextNum++;
    }
    state.slots = [...kept, null, null, null, null].slice(0, 4);
    if (state.alignSlot === index) {
      state.alignSlot = null;
      state.view = "source";
      renderViewer();
    } else if (state.alignSlot !== null && state.alignSlot > index) {
      state.alignSlot -= 1;
    }
    applyPromptTagRemap(mapping, "Updated <Picture N> tags in prompt to match shifted slots.");
    afterPictures();
  };

  const swapSlots = (fromIndex, toIndex) => {
    if (fromIndex === toIndex || !state.slots[fromIndex] || !state.slots[toIndex]) return;
    const tmp = state.slots[fromIndex];
    state.slots[fromIndex] = state.slots[toIndex];
    state.slots[toIndex] = tmp;
    if (state.alignSlot === fromIndex) state.alignSlot = toIndex;
    else if (state.alignSlot === toIndex) state.alignSlot = fromIndex;
    applyPromptTagRemap(
      {[fromIndex + 1]: toIndex + 1, [toIndex + 1]: fromIndex + 1},
      `Swapped <Picture ${fromIndex + 1}> and <Picture ${toIndex + 1}> in prompt.`,
    );
    afterPictures();
  };

  const pictureRow = (slot, index, filledCount) => {
    const open = openWindow();
    const pinTime = slot.pin !== null && slot.pin !== undefined ? clock(open.render[0] + Number(slot.pin)) : "";
    const pinField = state.pinned ? h("span", {className: "inline tightrow"},
      h("label", {className: "inline"}, h("span", {className: "small muted"}, "Frame"),
        h("input", {className: "field tight mono", type: "number", min: 0, value: slot.pin ?? "",
                    "aria-label": `Picture ${index + 1} frame`,
                    onchange: (event) => {
                      slot.pin = event.target.value === "" ? null : Number(event.target.value);
                      slot.align = null;
                      afterPictures();
                      measure(index);
                    }})),
      pinTime ? h("span", {className: "small muted mono"}, pinTime) : null,
      button("Pin here", () => {
        const windowSpan = open.render[1] - open.render[0];
        slot.pin = Math.max(0, Math.min(windowSpan - 1, playheadPin()));
        slot.align = null;
        afterPictures();
        measure(index);
      }, "btn compact", {title: `Set Picture ${index + 1}'s frame pin to the playhead (frame ${playheadPin()})`})) : null;
    const status = slot.untouched ? ["Not edited", "chip warn"] : slot.align?.state === "shifted" ? ["Shifted", "chip warn"]
      : slot.align?.state === "lined_up" ? ["Lined up", "chip good"] : ["Edited", "chip"];
    const editing = state.quick?.index === index;
    const quickTitle = gpu() && $("edit-model").value === "h3"
      ? "Quick edit uses Qwen Image 2.1 (Fast). Use Edit in Image to open MiniMax H3."
      : "";
    const quickRow = h("div", {className: "quick"},
      h("input", {className: "field tight", placeholder: "Describe the change", value: slot.quick ?? "",
                  disabled: Boolean(state.quick), "aria-label": `Quick edit for picture ${index + 1}`,
                  oninput: (event) => { slot.quick = event.target.value; },
                  onkeydown: (event) => { if (event.key === "Enter") quickEdit(index); }}),
      editing
        ? button("Interrupt", safely(async () => toast((await post("/quick-edit/interrupt")).message)))
        : button("Quick edit", () => quickEdit(index), slot.untouched ? "btn primary" : "btn",
          {disabled: Boolean(state.quick), title: quickTitle}));

    const img = h("img", {src: fileUrl(slot.path), alt: `Picture ${index + 1}`});
    const pinBadge = state.pinned && slot.pin !== null && slot.pin !== undefined
      ? h("span", {className: "pin-badge mono", "aria-hidden": "true"}, `F${slot.pin}`)
      : null;
    const badge = slot.before ? h("span", {className: "peek-badge"}, "Hold: before") : null;
    const thumbWrap = h("div", {
      className: "thumb-wrap",
      title: slot.before
        ? "Click to seek playhead to this frame · Hold to peek at original before edit"
        : "Click to seek playhead to this frame · Drop an image here to replace",
      onclick: () => {
        if (slot.pin !== null && slot.pin !== undefined) setFrame(open.render[0] + Number(slot.pin), {follow: false});
      },
      onpointerdown: () => {
        if (slot.before) {
          img.src = fileUrl(slot.before.path);
          if (badge) badge.textContent = "Original";
        }
      },
      onpointerup: () => {
        if (slot.before) {
          img.src = fileUrl(slot.path);
          if (badge) badge.textContent = "Hold: before";
        }
      },
      onpointerleave: () => {
        if (slot.before) {
          img.src = fileUrl(slot.path);
          if (badge) badge.textContent = "Hold: before";
        }
      },
    }, img, pinBadge, badge);

    const cardClass = `pic${state.view === "align" && state.alignSlot === index ? " on" : ""}${slot.untouched ? " unedited-card" : ""}`;
    const card = h("div", {className: cardClass},
      thumbWrap,
      h("div", {className: "body"},
        h("div", {className: "row tightrow"},
          h("strong", {className: "small"}, `Picture ${index + 1}`), h("span", {className: status[1]}, status[0]),
          h("span", {className: "grow"}),
          filledCount > 1 && index > 0
            ? button(svg(UP_SVG), () => swapSlots(index, index - 1), "btn quiet mini",
              {"aria-label": `Move picture ${index + 1} earlier`, title: "Move earlier (updates <Picture N> tags)"})
            : null,
          filledCount > 1 && index < filledCount - 1
            ? button(svg(DOWN_SVG), () => swapSlots(index, index + 1), "btn quiet mini",
              {"aria-label": `Move picture ${index + 1} later`, title: "Move later (updates <Picture N> tags)"})
            : null,
          button(svg(CROSS), () => removeSlotCompacted(index), "btn quiet mini", {"aria-label": `Remove picture ${index + 1}`})),
        quickRow,
        editing ? h("div", {className: "stack"},
          h("p", {className: "small muted", id: "quick-status", role: "status"}, state.quick.status),
          h("span", {className: "quick-progress", "aria-hidden": "true"}, h("i"))) : null,
        h("div", {className: "row tightrow"}, pinField,
          slot.before ? button("Undo edit", () => replacePicture(index, slot.before.path, {before: false, untouched: slot.before.untouched}), "btn compact")
            : null,
          // Still offered once sent: the frame can go to another model.
          button("Edit in Image", () => sendToImage(index), "btn compact"),
          slot.sent ? button("Use latest from Media", () => useLatestFromLibrary(index), "btn primary compact") : null,
          slot.sent ? button("Choose the edited image", () => openLibrary(index), "btn compact") : null,
          slot.untouched ? (slot.sent ? null : button("Replace", () => openLibrary(index), "btn compact"))
            : button("Check alignment", () => {
              state.alignSlot = index;
              state.view = "align";
              setFrame(openWindow().render[0] + (slot.pin ?? 0), {follow: false});
              renderViewer();
              renderPictures();
              measure(index, state.alignView);
            }, "btn compact")),
        h("div", {className: "row tightrow pic-actions-secondary"},
          h("a", {className: "btn quiet compact", href: fileUrl(slot.path), download: `frame-${index + 1}.png`}, "Download frame"),
          button("Upload edited frame", () => { state.target = index; $("picture-input").click(); }, "btn quiet compact"))));
    bindSlotDrop(card, index);
    return card;
  };

  const carriedRow = () => {
    const open = openWindow();
    const previous = windows()[state.index - 1];
    const ready = Boolean(open.carried);
    return h("div", {className: "pic carried-card"},
      ready ? h("img", {src: fileUrl(open.carried), alt: "Last frame of the render before this window"}) : h("div", {className: "wait"}),
      h("div", {className: "body"},
        h("strong", {className: "small"}, `Carried from window ${state.index}`),
        h("p", {className: "small muted"}, !previous?.take ? `Arrives when window ${state.index} has rendered.`
          : open.hold ? `Its last frame passes on the look. The first ${open.hold} frames here are held from that render, so the two meet in a plain cut.`
          : "Its last frame passes on the look across the cut."),
        h("div", {className: "row tightrow"},
          h("label", {className: "inline check"}, h("input", {type: "checkbox", checked: state.useCarried, onchange: (event) => {
            state.useCarried = event.target.checked;
            changed();
            autosave();
          }}), "Use the carried frame"),
          button("Copy to a slot", safely(async () => {
            const data = await post("/window/carried", {selection: selection(), window: state.index});
            state.useCarried = false;
            addPicture(data.path, data.pin);
          }), "btn", {disabled: !ready || emptySlot() < 0}))));
  };

  const renderPictures = () => {
    const active = document.activeElement;
    const focusLabel = active && $("pictures").contains(active) ? active.getAttribute("aria-label") : null;
    const selectionStart = focusLabel && typeof active.selectionStart === "number" ? active.selectionStart : null;
    const selectionEnd = focusLabel && typeof active.selectionEnd === "number" ? active.selectionEnd : null;

    if (isViduS3()) {
      const maxRefs = state.boot?.vidu_s3?.max_references ?? 2;
      const rows = [];
      state.slots.forEach((slot, index) => {
        if (!slot) return;
        const overLimit = index >= maxRefs;
        const card = h("div", {className: `pic${overLimit ? " unedited-card" : ""}`},
          h("div", {className: "thumb-wrap"},
            h("img", {src: fileUrl(slot.path), alt: `Image ${index + 1}`})),
          h("div", {className: "body"},
            h("div", {className: "row tightrow"},
              h("strong", {className: "small"}, `<Image${index + 1}>`),
              h("span", {className: overLimit ? "chip warn" : "chip good"},
                overLimit ? "Ignored (max 2)" : "Active in segment"),
              h("span", {className: "grow"}),
              button(svg(CROSS), () => removeSlotCompacted(index), "btn quiet mini",
                {"aria-label": `Remove reference ${index + 1}`})),
            h("div", {className: "row tightrow"},
              button("Replace from Media", () => openLibrary(index), "btn compact"),
              button("Upload image", () => { state.target = index; $("picture-input").click(); }, "btn quiet compact"))));
        bindSlotDrop(card, index);
        rows.push(card);
      });
      const filled = state.slots.filter(Boolean).length;
      if (filled < maxRefs) {
        const nextIdx = emptySlot();
        if (nextIdx >= 0 && nextIdx < maxRefs) {
          const emptyNode = h("div", {className: "empty-slot"},
            h("span", {}, `<Image${nextIdx + 1}> optional for this segment · drop an image`),
            h("span", {className: "row tightrow"},
              button("Upload", () => { state.target = nextIdx; $("picture-input").click(); }),
              button("From Media", () => openLibrary(nextIdx))));
          bindSlotDrop(emptyNode, nextIdx);
          rows.push(emptyNode);
        }
      }
      $("pictures").replaceChildren(...rows);
      $("pic-count").textContent = `${Math.min(filled, maxRefs)} of ${maxRefs}`;
      const heading = $("frames-heading");
      if (heading?.firstChild) heading.firstChild.textContent = "Segment references ";
      const note = $("vidu-refs-note");
      if (note) {
        const activeSeg = state.viduSegments?.[state.viduSegIndex];
        const spanText = activeSeg
          ? `${Number(activeSeg.start || 0).toFixed(1)}–${Number(activeSeg.end || 0).toFixed(1)} s`
          : "this clip";
        note.textContent = filled
          ? `IV2V active for ${spanText}: ${Math.min(filled, maxRefs)} reference image${filled === 1 ? "" : "s"} bound as ${filled === 1 ? "<Image1>" : "<Image1> and <Image2>"}. Swap or clear per segment.`
          : `TV2V (text-only) for ${spanText}: no reference images attached. Add 1–2 raw references (<Image1>, <Image2>) anytime — no keyframe repainting needed.`;
      }
      return;
    }
    const heading = $("frames-heading");
    if (heading?.firstChild) heading.firstChild.textContent = "Reference frames ";

    const rows = [];
    if (state.project && state.index > 0 && state.smart) rows.push(carriedRow());
    const filledCount = state.slots.filter(Boolean).length;
    state.slots.forEach((slot, index) => { if (slot) rows.push(pictureRow(slot, index, filledCount)); });
    const empty = emptySlot();
    if (empty >= 0) {
      const emptyNode = h("div", {className: "empty-slot"},
        h("span", {}, `Picture ${empty + 1} is empty · drop or paste an image`),
        h("span", {className: "row tightrow"},
          button("Upload", () => { state.target = empty; $("picture-input").click(); }),
          button("From Media", () => openLibrary())));
      bindSlotDrop(emptyNode, empty);
      rows.push(emptyNode);
    }
    $("pictures").replaceChildren(...rows);
    const note = $("quick-edit-note");
    if (note) {
      const h3Selected = gpu() && $("edit-model").value === "h3";
      note.hidden = !h3Selected;
      note.textContent = h3Selected ? "Quick edit uses Qwen Image 2.1; Edit in Image opens MiniMax H3." : "";
    }
    if (focusLabel) {
      const restored = [...$("pictures").querySelectorAll("[aria-label]")].find((el) => el.getAttribute("aria-label") === focusLabel);
      if (restored && !restored.disabled) {
        restored.focus();
        if (selectionStart !== null && typeof restored.setSelectionRange === "function") {
          try { restored.setSelectionRange(selectionStart, selectionEnd); } catch { /* number inputs don't support setSelectionRange */ }
        }
      }
    }
    const count = state.slots.filter(Boolean).length;
    $("pic-count").textContent = `${count} of 4`;
    $("pinned").checked = state.pinned;
    $("extract").disabled = empty < 0;
    $("extract-hint").textContent = empty < 0 ? "All four slots are full" : `Fills Picture ${empty + 1}, pinned here`;
  };

  const renderPromptMeta = () => {
    const text = $("prompt").value;
    const open = openWindow();
    const sectionsList = activeSections();
    const present = presentSections(text);
    const missing = sectionsList.filter((name) => !present.includes(name));
    renderOutline(text);
    const count = present.length;
    const written = !isViduS3() && open.prompt_auto && text === open.prompt;
    $("origin").textContent = !text.trim() ? "Not written yet" : written ? "Written, replaced on render" : "Typed by you, stays";
    $("origin").className = text.trim() && !written ? "chip good" : "chip";
    $("sections").textContent = `${count} of ${sectionsList.length} sections`;
    $("sections").className = count === sectionsList.length ? "chip good" : "chip";
    $("sections").title = missing.length
      ? `Missing sections: ${missing.join(", ")}`
      : `All ${sectionsList.length} ${isViduS3() ? "Vidu S3-Editing" : "Viggle Remake"} prompt sections present`;
    $("insert-template").hidden = count === sectionsList.length;
    $("prompt-label").textContent = isViduS3()
      ? "Vidu S3-Editing prompt (6-section English)"
      : (state.project ? `Remake prompt for window ${state.index + 1}` : "Remake prompt");
    $("request-label").textContent = isViduS3()
      ? "Edit instructions (AI writes Vidu S3 six-section prompt)"
      : (state.project ? "Edit request, for the whole project" : "Edit request");
    $("suggestion-box").hidden = !state.suggestion;
    $("suggestion").textContent = state.suggestion;
    renderSuggestionSections(text, state.suggestion);
    $("undo").hidden = state.previous === null;
    const llm = state.boot?.global_llm;
    $("writer-line").textContent = llm?.summary || "Global LLM (System)";
  };

  const mergeSuggestedSection = (name) => {
    const sugSpans = sectionSpans(state.suggestion);
    const sugSpan = sugSpans[name];
    if (!sugSpan) return;
    const replacement = state.suggestion.slice(sugSpan.header, sugSpan.end).trimEnd();
    const current = $("prompt").value;
    const curSpans = sectionSpans(current);
    state.previous = current;
    let updated;
    if (curSpans[name]) {
      const {header, end} = curSpans[name];
      const tail = current.slice(end);
      updated = `${current.slice(0, header)}${replacement}${tail ? `\n\n${tail.replace(/^\s+/, "")}` : ""}`;
    } else {
      const sectionsList = activeSections();
      const after = sectionsList.slice(sectionsList.indexOf(name) + 1).find((other) => curSpans[other]);
      if (after) {
        const at = curSpans[after].header;
        updated = `${current.slice(0, at)}${replacement}\n\n${current.slice(at)}`;
      } else {
        const head = current.trim() ? `${current.trimEnd()}\n\n` : "";
        updated = `${head}${replacement}`;
      }
    }
    $("prompt").value = updated;
    renderPromptMeta();
    queueCheck();
    autosave();
    toast(`Accepted ${name} from suggestion.`);
  };

  const renderSuggestionSections = (currentText, suggestionText) => {
    const box = $("suggestion-sections");
    if (!box) return;
    if (!suggestionText || !currentText.trim()) {
      box.hidden = true;
      box.replaceChildren();
      return;
    }
    const curSpans = sectionSpans(currentText);
    const sugSpans = sectionSpans(suggestionText);
    const diffs = activeSections().filter((name) => {
      const sug = sugSpans[name];
      if (!sug) return false;
      const cur = curSpans[name];
      const sugBody = suggestionText.slice(sug.body, sug.end).trim();
      const curBody = cur ? currentText.slice(cur.body, cur.end).trim() : "";
      return sugBody !== curBody;
    });
    if (!diffs.length) {
      box.hidden = true;
      box.replaceChildren();
      return;
    }
    box.hidden = false;
    box.replaceChildren(
      h("span", {className: "small muted"}, "Accept one section:"),
      ...diffs.map((name) => button(name, () => mergeSuggestedSection(name), "btn compact mono",
        {title: `Replace only ${name} in your prompt with the suggested version`})),
    );
  };

  const focusPrompt = (from, to) => {
    const area = $("prompt");
    area.focus({preventScroll: true});
    area.setSelectionRange(from, to);
    const lineHeight = parseFloat(getComputedStyle(area).lineHeight) || 18;
    area.scrollTop = Math.max(0, (area.value.slice(0, from).split("\n").length - 2) * lineHeight);
    area.scrollIntoView({block: "nearest", behavior: "smooth"});
  };

  // Adds a missing section where it belongs, before the next one that's there.
  const addSection = (name) => {
    const text = $("prompt").value;
    const spans = sectionSpans(text);
    const sectionsList = activeSections();
    const after = sectionsList.slice(sectionsList.indexOf(name) + 1).find((other) => spans[other]);
    const block = isViduS3() ? `# ${name}\n` : `${name}:\n`;
    let updated;
    let cursor;
    if (after) {
      const at = spans[after].header;
      updated = `${text.slice(0, at)}${block}\n${text.slice(at)}`;
      cursor = at + block.length;
    } else {
      const head = text.trim() ? `${text.trimEnd()}\n\n` : "";
      updated = `${head}${block}`;
      cursor = updated.length;
    }
    $("prompt").value = updated;
    renderPromptMeta();
    queueCheck();
    autosave();
    focusPrompt(cursor, cursor);
  };

  const renderOutline = (text) => {
    const spans = sectionSpans(text);
    $("outline").replaceChildren(...activeSections().map((name) => {
      const span = spans[name];
      const body = span ? text.slice(span.body, span.end).trim().replace(/\s+/g, " ") : "";
      const status = !span ? "missing" : body ? "written" : "empty";
      return h("li", {className: status},
        h("button", {type: "button",
                     title: span ? `Select ${name} in the prompt` : `Add ${name} to the prompt`,
                     onclick: () => (span ? focusPrompt(span.body, span.end) : addSection(name))},
          h("span", {className: "dot", "aria-hidden": "true"}),
          h("span", {className: "mono name"}, name),
          h("span", {className: "excerpt"}, span ? body || "Empty" : "Missing · click to add, or Rewrite fills it")));
    }));
  };

  return {
    sectionSpans,
    presentSections,
    renderPictures,
    renderPromptMeta,
    focusPrompt,
    addSection,
    renderOutline,
  };
}
