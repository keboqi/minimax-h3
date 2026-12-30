"use strict";
(() => {
  const {$, h} = globalThis.H3PageCommon;
  const PAIR_EMPTY = "Choose two images or two videos in the library to compare them side by side.";

  globalThis.createMediaCompare = ({app, guard, toast, request, query, renderGrid, toggleCardFavorite, syncWorkspaceChrome, queueFit, pausePreview}) => {
    const pairStatus = () => {
      const filled = ["a", "b"].filter((slot) => app.pair[slot]).map((slot) => slot.toUpperCase());
      if (filled.length === 2) return "Slots A and B ready for split comparison.";
      if (filled.length) return `Slot ${filled[0]} set — assign another output to ${filled[0] === "A" ? "B" : "A"}.`;
      return PAIR_EMPTY;
    };

    const renderCompareDecisions = () => {
      const {a, b} = app.pair;
      const canAnnotate = app.source !== "remote" || Boolean(app.remote?.manage);
      const ready = Boolean(a && b) && canAnnotate;
      $("compare-decisions").hidden = !ready;
      if (!ready) return;
      $("compare-star-a").textContent = a.favorite ? "Slot A Starred ★" : "Star Slot A";
      $("compare-star-b").textContent = b.favorite ? "Slot B Starred ★" : "Star Slot B";
    };

    const renderCompareDiff = () => {
      const {a, b} = app.pair;
      $("compare-diff-only").setAttribute("aria-pressed", String(app.diffOnly));
      const summaryBox = $("compare-diff-summary");
      const summaryCount = $("compare-diff-count");
      if (!a || !b) {
        if (summaryBox) summaryBox.hidden = true;
        $("compare-diff-rows").replaceChildren(h("div", {
          class: "diff-empty",
          text: "Assign both Slot A and Slot B to compare their generation parameters.",
        }));
        renderCompareDecisions();
        return;
      }
      const mapOf = (entry) => new Map((entry?.parameters || []).map((p) => [p.label, p.value]));
      const mapA = mapOf(a), mapB = mapOf(b);
      const labels = [...new Set(["Filename", ...mapA.keys(), ...mapB.keys()])];
      const allRows = labels.map((label) => {
        const valA = label === "Filename" ? a.name : (mapA.get(label) ?? "—");
        const valB = label === "Filename" ? b.name : (mapB.get(label) ?? "—");
        return {label, valA, valB, changed: valA !== valB};
      });
      const changedCount = allRows.filter((row) => row.changed).length;
      if (summaryBox && summaryCount) {
        summaryBox.hidden = false;
        summaryCount.textContent = `${changedCount} of ${allRows.length} fields`;
      }
      const rows = allRows.filter((row) => !app.diffOnly || row.changed);

      if (!rows.length) {
        $("compare-diff-rows").replaceChildren(h("div", {
          class: "diff-empty",
          text: app.diffOnly ? "All recorded parameters match between A and B." : "No snapshot metadata recorded.",
        }));
        renderCompareDecisions();
        return;
      }
      $("compare-diff-rows").replaceChildren(...rows.map((row) => h("div", {
        class: "diff-row", "data-changed": String(row.changed),
      },
      h("span", {class: "muted", text: row.label}),
      h("span", {class: "mono", text: row.valA}),
      h("span", {class: "mono diff-b", text: row.valB}))));
      renderCompareDecisions();
    };

    const renderFilmstrip = () => {
      const holder = $("compare-filmstrip");
      if (!holder) return;
      const candidates = app.items.filter((entry) => (entry.mode || app.mode) !== "Audio");
      if (app.mode === "Audio" || !candidates.length) {
        holder.replaceChildren(h("span", {class: "small muted", text: "Switch to All, Video, or Image to pick comparable outputs."}));
        return;
      }
      holder.replaceChildren(...candidates.slice(0, 8).map((entry) => {
        const isA = app.pair.a?.path === entry.path;
        const isB = app.pair.b?.path === entry.path;
        return h("div", {class: "filmstrip-item", "data-active": String(isA || isB)},
          entry.thumb ? h("img", {class: "filmstrip-thumb", src: entry.thumb, alt: ""}) : null,
          h("span", {class: "mono grow", text: entry.name, title: entry.name}),
          h("div", {class: "card-ab"},
            h("button", {
              type: "button", class: "ab-btn", "data-slot": "a", "aria-pressed": String(isA),
              "aria-label": `Set ${entry.name} as slot A`, text: "A",
              onclick: () => assignEntry("a", entry, {autoCompare: true}),
            }),
            h("button", {
              type: "button", class: "ab-btn", "data-slot": "b", "aria-pressed": String(isB),
              "aria-label": `Set ${entry.name} as slot B`, text: "B",
              onclick: () => assignEntry("b", entry, {autoCompare: true}),
            })));
      }));
    };

    const renderTray = () => {
      const {a, b} = app.pair;
      const statusText = app.pairMessage || pairStatus();
      $("dock-a-name").textContent = a ? a.name : "Empty";
      $("dock-b-name").textContent = b ? b.name : "Empty";
      for (const [id, entry] of [["dock-a-thumb", a], ["dock-b-thumb", b]]) {
        const holder = $(id);
        if (!holder) continue;
        if (entry?.thumb) {
          holder.hidden = false;
          holder.replaceChildren(h("img", {src: entry.thumb, alt: ""}));
        } else {
          holder.hidden = true;
          holder.replaceChildren();
        }
      }
      $("compare-dock-status").textContent = statusText;
      $("compare-status").textContent = statusText;
      $("compare-run").disabled = !(a && b);
      $("tray-compare-run").disabled = !(a && b);
      $("compare-swap").disabled = !(a && b);

      $("slots").replaceChildren(...[["a", a], ["b", b]].map(([slot, entry]) => h("div", {class: "slot", "data-slot": slot},
        h("div", {class: "slot-thumb"}, entry && h("img", {src: entry.thumb, alt: ""})),
        h("div", {class: "head"},
          h("span", {class: "badge", text: slot.toUpperCase()}),
          h("span", {class: "slot-name", text: entry ? entry.name : "Empty"}),
          entry && h("button", {
            type: "button", class: "btn compact quiet", text: `Clear ${slot.toUpperCase()}`,
            onclick: () => {
              app.pair[slot] = null;
              app.pairMessage = null;
              $("compare-view").replaceChildren();
              renderTray();
              renderGrid();
            },
          })))));

      renderFilmstrip();
      renderCompareDiff();
      syncWorkspaceChrome();
      queueFit();
    };

    const commitSlot = (slot, described, thumbUrl, {autoCompare = false} = {}) => {
      if (!described || !["Image", "Video"].includes(described.mode) || !described.asset_id) {
        toast("Select an indexed image or video in the library first.", true);
        return;
      }
      const other = slot === "a" ? "b" : "a";
      app.pairMessage = null;
      if (app.pair[other]) {
        if (app.pair.kind !== described.mode) {
          app.pair[other] = null;
          app.pairMessage = `Started a new ${described.mode.toLowerCase()} pair. Add another ${described.mode.toLowerCase()} to ${other.toUpperCase()}.`;
        } else if (app.pair[other].path === described.path) {
          toast("This media is already in the other slot. Choose a different thumbnail.", true);
          return;
        }
      }
      app.pair.kind = described.mode;
      app.pair[slot] = {
        path: described.path,
        mode: described.mode,
        name: described.name,
        url: described.url,
        thumb: thumbUrl || described.url,
        parameters: described.parameters || [],
        favorite: Boolean(described.favorite),
      };
      $("compare-view").replaceChildren();
      renderTray();
      renderGrid();
      if (autoCompare && app.pair.a && app.pair.b && app.view === "compare") compare();
    };

    const assign = (slot) => {
      const item = app.item;
      if (!item || !["Image", "Video"].includes(item.mode) || !item.asset_id) {
        toast("Select an image or video thumbnail in the library first.", true);
        return;
      }
      const listed = app.items.find((entry) => entry.path === item.path);
      commitSlot(slot, item, listed?.thumb || item.url);
    };

    const assignEntry = guard(async (slot, entry, options = {}) => {
      if (app.item?.path === entry.path) {
        commitSlot(slot, app.item, entry.thumb, options);
        return;
      }
      const endpoint = app.source === "remote" ? "/remote/item" : "/item";
      const described = await request("GET", `${endpoint}?${query({mode: entry.mode || app.mode, path: entry.path})}`);
      commitSlot(slot, described, entry.thumb, options);
    });

    const applyCompareZoom = (zoom) => {
      app.compareZoom = zoom;
      $("compare-zoom-fit").setAttribute("aria-pressed", String(zoom === "fit"));
      $("compare-zoom-200").setAttribute("aria-pressed", String(zoom === "200"));
      const slider = $("compare-view").querySelector(".slider");
      if (slider) {
        if (zoom === "200") slider.dataset.zoom = "200";
        else delete slider.dataset.zoom;
      }
    };

    const comparisonSlider = (a, b, kind) => {
      const range = h("input", {type: "range", min: "0", max: "100", value: "50", "aria-label": `Comparison ${kind} A / B`});
      const slider = h("div", {class: "slider"}, b, h("div", {class: "over"}, a),
        h("span", {class: "handle", "aria-hidden": "true"}),
        h("span", {class: "tag", "data-slot": "a", style: "left: 10px", text: "A"}),
        h("span", {class: "tag", "data-slot": "b", style: "right: 10px", text: "B"}), range);
      if (app.compareZoom === "200") slider.dataset.zoom = "200";
      range.addEventListener("input", () => slider.style.setProperty("--split", `${range.value}%`));
      return slider;
    };

    const bindCompareFullscreen = (viewer, button, reportError) => {
      if (app.results?.bindFullscreen) {
        return app.results.bindFullscreen(viewer, button, reportError);
      }
      if (!button || !document.fullscreenEnabled || !viewer?.requestFullscreen) return null;
      const active = () => document.fullscreenElement === viewer;
      const update = () => { button.textContent = active() ? "Exit fullscreen" : "Fullscreen"; };
      button.hidden = false;
      update();
      viewer.addEventListener("fullscreenchange", update);
      button.addEventListener("click", async () => {
        try {
          if (!active()) await viewer.requestFullscreen();
          else await document.exitFullscreen();
        } catch {
          reportError("Could not change fullscreen mode.");
        }
      });
      return null;
    };

    const imageSlider = (a, b) => {
      const imgA = h("img", {src: a.url, alt: `A · ${a.name}`});
      const imgB = h("img", {src: b.url, alt: `B · ${b.name}`});
      const slider = comparisonSlider(imgA, imgB, "image");
      slider.classList.add("image-slider");
      imgA.addEventListener("load", () => {
        if (!imgA.naturalWidth || !imgA.naturalHeight) return;
        slider.style.setProperty("--image-ratio", imgA.naturalWidth / imgA.naturalHeight);
        queueFit();
      });
      const caption = h("span", {class: "small muted mono grow", text: `A · ${a.name}  vs  B · ${b.name}`});
      const fullscreen = h("button", {type: "button", class: "btn", "data-fullscreen": true, hidden: true, text: "Fullscreen"});
      const state = h("p", {class: "small muted", role: "status", "aria-live": "polite", hidden: true});
      const viewer = h("div", {class: "stack", "data-fullscreen-pair": true}, slider,
        h("div", {class: "row tight"}, caption, fullscreen), state);
      bindCompareFullscreen(viewer, fullscreen, (message) => {
        state.hidden = false;
        state.textContent = message;
      });
      return viewer;
    };

    const videoPair = (left, right) => {
      const a = h("video", {preload: "metadata", playsInline: true, "aria-label": `A · ${left.name}`});
      const b = h("video", {preload: "metadata", playsInline: true, "aria-label": `B · ${right.name}`});
      const slider = comparisonSlider(a, b, "video");
      slider.classList.add("video-slider");
      a.addEventListener("resize", () => {
        if (!a.videoWidth || !a.videoHeight) return;
        slider.style.setProperty("--video-ratio", a.videoWidth / a.videoHeight);
        queueFit();
      });
      const play = h("button", {type: "button", class: "btn primary", text: "Play both"});
      const seek = h("input", {type: "range", min: "0", max: "0", step: "0.01", value: "0", class: "grow"});
      const audio = h("select", {class: "field", "aria-label": "Comparison audio"},
        h("option", {value: "mute", text: "Muted"}),
        h("option", {value: "a", text: "A only"}),
        h("option", {value: "b", text: "B only"}));
      const state = h("p", {class: "small muted", role: "status", "aria-live": "polite", text: "Loading media timing…"});
      const fullscreen = h("button", {type: "button", class: "btn", "data-fullscreen": true, hidden: true, text: "Fullscreen"});
      let playRequested = false;
      let playAttempt = 0;
      let buffering = null;
      const end = () => Number.isFinite(a.duration) && Number.isFinite(b.duration) ? Math.min(a.duration, b.duration) : 0;
      const showTiming = () => {
        const duration = end();
        seek.max = duration;
        state.textContent = duration ? `Shared timeline: ${duration.toFixed(2)} seconds. Audio: one source only.` : "Loading media timing…";
      };
      const pause = () => {
        playRequested = false;
        playAttempt++;
        buffering = null;
        a.pause();
        b.pause();
        play.textContent = "Play both";
        showTiming();
      };
      const playbackError = () => {
        pause();
        state.textContent = "Could not play both videos. Check that both files are available and supported by your browser.";
      };
      const start = (video) => {
        const attempt = playAttempt;
        video.play().catch((error) => {
          if (playRequested && attempt === playAttempt && error.name !== "AbortError") playbackError();
        });
      };
      const align = (video, time) => {
        if (!video.seeking && Math.abs(video.currentTime - time) > 0.08) video.currentTime = time;
      };
      const mute = () => { a.muted = audio.value !== "a"; b.muted = audio.value !== "b"; };
      audio.addEventListener("change", mute); mute();
      play.addEventListener("click", () => {
        if (playRequested) { pause(); return; }
        if (a.ended || b.ended || (end() && a.currentTime >= end())) {
          a.currentTime = b.currentTime = 0;
        } else {
          align(b, a.currentTime);
        }
        playRequested = true;
        play.textContent = "Pause both";
        showTiming();
        start(a);
        start(b);
      });
      seek.addEventListener("input", () => { pause(); a.currentTime = b.currentTime = Number(seek.value); });
      for (const [video, other] of [[a, b], [b, a]]) {
        video.addEventListener("loadedmetadata", () => { if (!buffering) showTiming(); });
        video.addEventListener("waiting", () => {
          if (!playRequested || video.paused) return;
          buffering = video;
          other.pause();
          state.textContent = "Buffering videos…";
        });
        video.addEventListener("playing", () => {
          if (!playRequested || buffering !== video) return;
          buffering = null;
          align(other, video.currentTime);
          start(other);
          showTiming();
        });
        video.addEventListener("error", playbackError);
        video.addEventListener("ended", pause);
      }
      a.addEventListener("timeupdate", () => {
        if (playRequested && end() && a.currentTime >= end()) pause();
        if (playRequested && !buffering && !a.seeking && b.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) {
          align(b, a.currentTime);
        }
        seek.value = a.currentTime;
      });
      const viewer = h("div", {class: "stack", "data-fullscreen-pair": true}, slider,
        h("div", {class: "row tight"}, play, h("label", {class: "inline small grow"}, "Comparison time", seek),
          h("label", {class: "inline small"}, "Audio", audio), fullscreen), state);
      bindCompareFullscreen(viewer, fullscreen, (message) => { state.textContent = message; });
      a.src = left.url;
      b.src = right.url;
      return viewer;
    };

    const compare = () => {
      const {a, b, kind} = app.pair;
      if (!a || !b) return;
      pausePreview();
      app.view = "compare";
      app.batch = null;
      $("compare-view").replaceChildren(kind === "Image" ? imageSlider(a, b) : videoPair(a, b));
      renderTray();
      queueFit();
    };

    const starCompareSlot = (slot) => () => {
      if (app.pair[slot]) return toggleCardFavorite(app.pair[slot]);
    };

    const bind = () => {
      $("compare-run").addEventListener("click", compare);
      $("tray-compare-run").addEventListener("click", compare);
      $("dock-clear").addEventListener("click", () => {
        app.pair = {kind: null, a: null, b: null};
        app.pairMessage = null;
        $("compare-view").replaceChildren();
        renderTray();
        renderGrid();
      });
      $("compare-swap").addEventListener("click", () => {
        if (!app.pair.a || !app.pair.b) return;
        [app.pair.a, app.pair.b] = [app.pair.b, app.pair.a];
        renderTray();
        renderGrid();
        if ($("compare-view").children.length) compare();
      });
      $("compare-zoom-fit").addEventListener("click", () => applyCompareZoom("fit"));
      $("compare-zoom-200").addEventListener("click", () => applyCompareZoom("200"));
      $("compare-diff-only").addEventListener("click", () => {
        app.diffOnly = !app.diffOnly;
        renderCompareDiff();
      });
      $("compare-star-a").addEventListener("click", starCompareSlot("a"));
      $("compare-star-b").addEventListener("click", starCompareSlot("b"));
    };

    return {compare, assign, assignEntry, renderTray, renderFilmstrip, renderCompareDecisions, renderCompareDiff, bindCompare: bind};
  };
})();
