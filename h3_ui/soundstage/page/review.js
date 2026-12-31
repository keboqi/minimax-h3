import {fitRect} from "./production.js";

const APPROVAL_LABELS = {
  pending: "Pending review",
  approved: "Approved",
  changes_requested: "Changes requested",
};

const NOTE_CATEGORIES = [
  ["general", "General"],
  ["audio", "Audio"],
  ["visuals", "Visuals"],
  ["video", "Video"],
  ["composition", "Composition"],
  ["effects", "Masks & FX"],
  ["subtitles", "Subtitles"],
  ["script", "Script"],
  ["cast", "Cast"],
];

export function formatReviewTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function filterReviewIssues(report, {tab = "all", showIgnored = false} = {}) {
  const issues = report?.issues || [];
  return issues.filter((issue) => {
    if (!showIgnored && issue.ignored) return false;
    if (tab === "blockers") return issue.severity === "error";
    if (tab === "warnings") return issue.severity === "warning";
    if (tab === "effects") return issue.category === "effects" || issue.category === "composition";
    return true;
  });
}

export function stepIssueIndex(length, current, delta) {
  if (!length || length <= 0) return -1;
  if (current < 0 || current >= length) return delta < 0 ? length - 1 : 0;
  return (current + delta + length) % length;
}

export function buildExportPreflight(report, overview) {
  const server = report?.export_preflight || {};
  const blockers = [...(server.blockers || [])];
  const warnings = [...(server.warnings || [])];
  const openNotes = [...(server.open_notes || [])];

  if (overview) {
    if (!overview.mixReady && !blockers.some((b) => b.category === "audio" || b.id === "export:project:no_speech")) {
      blockers.push({
        id: "client:mix_not_ready",
        category: "audio",
        severity: "error",
        screen: "mix",
        label: overview.speech?.ready ? "Remix needed before export" : "Generate speech before export",
        detail: "Speech tracks are missing or outdated relative to script/music edits.",
      });
    }
    for (const issue of overview.issues || []) {
      if (issue.severity === "missing" || issue.severity === "outdated") {
        const dup = blockers.some((b) => b.label === issue.label) || warnings.some((w) => w.label === issue.label);
        if (!dup) {
          warnings.push({
            id: `client:${issue.screen}:${issue.label}`,
            category: issue.screen === "illustrate" ? "visuals" : issue.screen,
            severity: "warning",
            screen: issue.screen,
            shot: issue.shot,
            label: issue.label,
            detail: issue.label,
          });
        }
      }
    }
  }

  const canExport = blockers.length === 0;
  const needsConfirmation = blockers.length > 0 || warnings.length > 0 || openNotes.length > 0;
  return {
    canExport,
    blockers,
    warnings,
    openNotes,
    exportCurrent: Boolean(server.export_current || overview?.exportInfo?.current),
    needsConfirmation,
  };
}

export function createReviewMode({
  state,
  h,
  $,
  api,
  named,
  seek,
  player,
  playback,
  flush,
  editShot,
  navigate,
  openEffectsPass,
  toast,
  onReviewUpdated,
}) {
  const drawer = $("review-drawer");
  const body = $("review-body");
  const statusEl = $("review-status");
  const approvalSelect = $("review-approval");
  const openBtn = $("review-open");
  const badgeEl = $("review-badge");
  const preflightDialog = $("ss-export-preflight");

  let report = null;
  let activeTab = "all";
  let showIgnored = false;
  let cursor = 0;
  let issuesOnlyPlayback = false;
  let loading = false;
  let epoch = 0;

  const project = () => state.project;
  const rows = () => project()?.video?.plan?.rows || [];

  function currentPlayhead() {
    const p = player?.();
    const time = Number.isFinite(p?.currentTime) ? p.currentTime : 0;
    const shotRows = rows();
    let shot = Number.isInteger(state.shotPick) && shotRows[state.shotPick] ? state.shotPick : -1;
    if (shotRows.length && !project()?.video?.timing_pending) {
      const hit = shotRows.findIndex((r) => r.start <= time && time < r.end);
      if (hit >= 0) shot = hit;
    }
    return {time, shot: shot >= 0 ? shot : null, shot_id: shot >= 0 ? shotRows[shot]?.shot_id || null : null};
  }

  function renderTrigger() {
    if (!openBtn || !badgeEl) return;
    const proj = project();
    if (!proj) {
      badgeEl.hidden = true;
      return;
    }
    const reviewMeta = report
      ? {approval: report.approval, notes: report.notes, errors: report.summary?.errors || 0}
      : {approval: proj.review?.approval || {status: "pending"}, notes: proj.review?.notes || [], errors: 0};
    const openNotes = (reviewMeta.notes || []).filter((n) => n.status === "open").length;
    const status = reviewMeta.approval?.status || "pending";
    badgeEl.hidden = false;
    if (reviewMeta.errors > 0) {
      badgeEl.className = "gen-badge is-pending";
      badgeEl.textContent = `${reviewMeta.errors} blocker${reviewMeta.errors === 1 ? "" : "s"}`;
    } else if (status === "approved" && openNotes === 0) {
      badgeEl.className = "gen-badge is-ready";
      badgeEl.textContent = "Approved";
    } else if (status === "changes_requested") {
      badgeEl.className = "gen-badge is-pending";
      badgeEl.textContent = "Changes";
    } else if (openNotes > 0) {
      badgeEl.className = "gen-badge is-pending";
      badgeEl.textContent = `${openNotes} note${openNotes === 1 ? "" : "s"}`;
    } else {
      badgeEl.hidden = true;
    }
  }

  function applyReport(next) {
    report = next;
    if (project() && next) {
      project().review = {
        notes: next.notes || [],
        ignored: next.ignored || [],
        approval: next.approval || {status: "pending", note: "", updated: null},
      };
      onReviewUpdated?.(next);
    }
    if (approvalSelect && next?.approval) {
      approvalSelect.value = next.approval.status || "pending";
    }
    renderTrigger();
    if (drawer && !drawer.hidden) renderDrawer();
  }

  async function refresh({quiet = false} = {}) {
    if (!project()) return null;
    const token = ++epoch;
    loading = true;
    if (!quiet && statusEl) statusEl.textContent = "Checking production…";
    try {
      await flush();
      const data = await api(named("/project/review"));
      if (token !== epoch) return null;
      if (statusEl) statusEl.textContent = "";
      applyReport(data);
      return data;
    } catch (error) {
      if (token === epoch && statusEl) statusEl.textContent = error.message;
      if (!quiet) toast(error.message);
      return null;
    } finally {
      if (token === epoch) loading = false;
    }
  }

  function jumpToIssue(issue, {play = false} = {}) {
    if (!issue) return;
    navigate({
      screen: issue.screen || "illustrate",
      shot: Number.isInteger(issue.shot) ? issue.shot : undefined,
      kind: issue.kind,
      slot: issue.slot,
    });
    if (Number.isFinite(issue.time) && project()?.result) {
      seek(issue.time, play);
    }
  }

  async function fitSafeArea(issue) {
    const row = Number.isInteger(issue?.shot) ? rows()[issue.shot] : null;
    const isModel3d = issue?.slot_kind === "model3d" || (!row?.video?.rect && Boolean(row?.model3d?.rect));
    const slotKey = isModel3d ? "model3d" : "video";
    const slotRect = row?.[slotKey]?.rect;
    if (!slotRect) {
      toast(isModel3d ? "No 3D object inset found on that shot." : "No video inset found on that shot.");
      return;
    }
    const fitted = fitRect(slotRect);
    const ok = await editShot({index: row.index, [slotKey]: {rect: fitted}});
    if (ok) {
      toast(`Shot ${row.index + 1} ${isModel3d ? "3D object" : "video"} fitted inside the safe band.`);
      await refresh();
    } else {
      toast("Could not save safe-area update.");
    }
  }

  async function toggleIgnore(issue) {
    try {
      const data = await api(named("/project/review/ignore"), {
        method: "POST",
        body: {id: issue.id, ignored: !issue.ignored},
      });
      applyReport(data);
    } catch (error) {
      toast(error.message);
    }
  }

  async function addNote(text, category, {time, shot, shot_id}) {
    const clean = String(text || "").trim();
    if (!clean) return;
    try {
      const data = await api(named("/project/review/notes"), {
        method: "POST",
        body: {action: "add", text: clean, category, time, shot, shot_id},
      });
      applyReport(data);
      toast(`Note added at ${formatReviewTime(time)}`);
    } catch (error) {
      toast(error.message);
    }
  }

  async function mutateNote(action, id) {
    try {
      const data = await api(named("/project/review/notes"), {
        method: "POST",
        body: {action, id},
      });
      applyReport(data);
    } catch (error) {
      toast(error.message);
    }
  }

  async function setApproval(status) {
    try {
      const data = await api(named("/project/review/approval"), {
        method: "POST",
        body: {status, note: report?.approval?.note || ""},
      });
      applyReport(data);
      toast(`Review status: ${APPROVAL_LABELS[status] || status}`);
    } catch (error) {
      toast(error.message);
    }
  }

  function renderNoteComposer(autoFocus = false) {
    const {time, shot, shot_id} = currentPlayhead();
    const catSelect = h("select", {"aria-label": "Note category"},
      ...NOTE_CATEGORIES.map(([val, label]) => h("option", {value: val}, label)));
    const input = h("input", {
      type: "text",
      id: "review-note-input",
      placeholder: `Note at ${formatReviewTime(time)}${shot != null ? ` · Shot ${shot + 1}` : ""}…`,
      maxLength: 500,
    });
    const submit = async () => {
      if (!input.value.trim()) return;
      const snap = currentPlayhead();
      const val = input.value;
      input.value = "";
      await addNote(val, catSelect.value, snap);
    };
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        submit();
      }
    });
    const wrap = h("div", {class: "review-composer"},
      h("div", {class: "review-composer-meta"},
        h("span", {class: "num small"}, `${formatReviewTime(time)}${shot != null ? ` · Shot ${shot + 1}` : ""}`),
        catSelect),
      h("div", {class: "review-composer-row"},
        input,
        h("button", {type: "button", class: "btn btn-small btn-primary", onclick: submit}, "Add note")));
    if (autoFocus) requestAnimationFrame(() => input.focus());
    return wrap;
  }

  function renderDrawer({focusNote = false} = {}) {
    if (!body) return;
    body.replaceChildren();
    if (!project()) {
      body.append(h("p", {class: "muted small"}, "Open a project to review it."));
      return;
    }
    if (!report) {
      body.append(h("p", {class: "muted small"}, loading ? "Running production checks…" : "Click Refresh to run checks."));
      return;
    }

    const sum = report.summary || {};
    const filtered = filterReviewIssues(report, {tab: activeTab, showIgnored});
    if (cursor >= filtered.length) cursor = Math.max(0, filtered.length - 1);

    const tabs = [
      ["all", `All (${(sum.errors || 0) + (sum.active_warnings || 0)})`],
      ["blockers", `Blockers (${sum.errors || 0})`],
      ["warnings", `Warnings (${sum.active_warnings || 0})`],
      ["effects", `Masks & FX (${report.masks_effects?.flagged_shots?.length || 0})`],
      ["notes", `Notes (${sum.open_notes || 0})`],
    ];

    body.append(
      h("div", {class: "review-summary"},
        h("span", {class: `review-pill ${sum.errors ? "is-error" : "is-ok"}`}, `${sum.errors || 0} blockers`),
        h("span", {class: `review-pill ${sum.active_warnings ? "is-warn" : "is-ok"}`}, `${sum.active_warnings || 0} warnings`),
        h("span", {class: "review-pill"}, `${sum.open_notes || 0} open notes`),
        sum.ignored_warnings ? h("label", {class: "check small review-ignored-toggle"},
          h("input", {
            type: "checkbox",
            checked: showIgnored,
            onchange: (e) => { showIgnored = e.target.checked; renderDrawer(); },
          }), `Show ${sum.ignored_warnings} ignored`) : null),
      h("div", {class: "review-tabs"},
        ...tabs.map(([id, label]) => h("button", {
          type: "button",
          class: "btn btn-small" + (activeTab === id ? " btn-primary" : ""),
          onclick: () => { activeTab = id; cursor = 0; renderDrawer(); },
        }, label))),
    );

    if (activeTab === "notes") {
      const notes = report.notes || [];
      if (!notes.length) {
        body.append(h("p", {class: "muted small"}, "No review notes yet. Press M while watching Stage to drop a timestamped note."));
      } else {
        body.append(h("div", {class: "review-list"}, ...notes.map((n) => h("div", {
          class: `review-note-card ${n.status === "resolved" ? "is-resolved" : ""}`,
        },
          h("div", {class: "review-note-head"},
            h("button", {
              type: "button",
              class: "btn btn-small num",
              onclick: () => {
                if (Number.isInteger(n.shot)) navigate({screen: "illustrate", shot: n.shot});
                if (project()?.result) seek(n.time, false);
              },
            }, `${formatReviewTime(n.time)}${Number.isInteger(n.shot) ? ` · Shot ${n.shot + 1}` : ""}`),
            h("span", {class: "small muted"}, n.category),
            h("span", {class: "spacer"}),
            h("button", {type: "button", class: "btn btn-small", onclick: () => mutateNote("toggle", n.id)},
              n.status === "open" ? "Resolve" : "Reopen"),
            h("button", {type: "button", class: "btn btn-small danger", onclick: () => mutateNote("delete", n.id)}, "Delete")),
          h("p", {class: "review-note-text"}, n.text)))));
      }
      body.append(renderNoteComposer(focusNote));
      return;
    }

    if (activeTab === "effects") {
      const fx = report.masks_effects || {};
      body.append(
        h("div", {class: "review-fx-stats"},
          h("span", {}, `Stills: ${fx.drawn_stills || 0}`),
          h("span", {}, `Segmented: ${fx.segmented || 0}`),
          h("span", {}, `Depth missing: ${fx.depth_missing || 0}`),
          h("span", {}, `Layers outdated: ${fx.layers_outdated || 0}`),
          h("span", {}, `Invalid masks: ${fx.invalid_masks || 0}`),
          h("span", {}, `Invalid stacks: ${fx.invalid_stacks || 0}`),
          h("span", {}, `Proposals: ${fx.proposals || 0}`)),
      );
      if (fx.flagged_shots?.length) {
        body.append(h("div", {class: "review-list"}, ...fx.flagged_shots.map((item) => h("div", {class: "review-item-row"},
          h("div", {class: "review-item-meta"},
            h("strong", {}, `${Number.isInteger(item.shot) ? `Shot ${item.shot + 1}` : item.shot_id}${item.time != null ? ` · ${formatReviewTime(item.time)}` : ""}`),
            h("span", {class: "small muted"}, item.reasons.join(" · "))),
          h("div", {class: "pt-row"},
            h("button", {type: "button", class: "btn btn-small", onclick: () => jumpToIssue({screen: "illustrate", shot: item.shot, time: item.time})}, "Go to shot"),
            openEffectsPass ? h("button", {type: "button", class: "btn btn-small", onclick: () => {
              if (Number.isInteger(item.shot)) navigate({screen: "illustrate", shot: item.shot});
              openEffectsPass();
            }}, "Inspect Effects") : null)))));
      } else if (!filtered.length) {
        body.append(h("p", {class: "muted small"}, "No mask, depth, or WebGPU effect issues flagged."));
      }
    }

    if (filtered.length) {
      const issue = filtered[cursor] || filtered[0];
      const step = (delta) => {
        cursor = stepIssueIndex(filtered.length, cursor, delta);
        const nextIssue = filtered[cursor];
        renderDrawer();
        if (issuesOnlyPlayback && nextIssue) jumpToIssue(nextIssue, {play: true});
      };
      body.append(
        h("div", {class: `review-stepper is-${issue.severity}`},
          h("div", {class: "review-stepper-head"},
            h("strong", {}, `${cursor + 1} of ${filtered.length} issues`),
            h("span", {class: `review-pill is-${issue.severity === "error" ? "error" : "warn"}`},
              `${issue.category} · ${issue.severity}`),
            issue.time != null ? h("span", {class: "num small muted"}, formatReviewTime(issue.time)) : null),
          h("div", {class: "review-stepper-title"}, issue.label),
          h("p", {class: "small muted review-stepper-detail"}, issue.detail),
          h("div", {class: "pt-row"},
            h("button", {type: "button", class: "btn btn-small btn-primary", onclick: () => jumpToIssue(issue)},
              Number.isInteger(issue.shot) ? `Go to Shot ${issue.shot + 1}` : "Open in editor"),
            issue.time != null && project()?.result ? h("button", {type: "button", class: "btn btn-small", onclick: () => jumpToIssue(issue, {play: true})}, "Play") : null,
            issue.action === "fit_safe_area" ? h("button", {type: "button", class: "btn btn-small", onclick: () => fitSafeArea(issue)}, "Fit to safe area") : null,
            issue.action === "open_effects" && openEffectsPass ? h("button", {type: "button", class: "btn btn-small", onclick: () => {
              jumpToIssue(issue);
              openEffectsPass();
            }}, "Inspect Effects") : null,
            issue.severity === "warning" ? h("button", {type: "button", class: "btn btn-small", onclick: () => toggleIgnore(issue)},
              issue.ignored ? "Restore" : "Ignore") : null),
          h("div", {class: "review-stepper-nav"},
            h("button", {type: "button", class: "btn btn-small", onclick: () => step(-1)}, "◀ Previous"),
            h("label", {class: "check small"},
              h("input", {
                type: "checkbox",
                checked: issuesOnlyPlayback,
                onchange: (e) => { issuesOnlyPlayback = e.target.checked; },
              }), "Auto-play on step"),
            h("button", {type: "button", class: "btn btn-small", onclick: () => step(1)}, "Next ▶"))),
        h("div", {class: "review-list"}, ...filtered.map((item, idx) => h("button", {
          type: "button",
          class: `review-list-row ${idx === cursor ? "is-current" : ""} ${item.ignored ? "is-ignored" : ""}`,
          onclick: () => {
            cursor = idx;
            renderDrawer();
            jumpToIssue(item, {play: issuesOnlyPlayback});
          },
        },
          h("span", {class: `review-dot is-${item.severity}`}),
          h("span", {class: "review-list-label"}, item.label),
          h("small", {class: "num muted"}, item.time != null ? formatReviewTime(item.time) : item.category)))),
      );
    } else if (activeTab !== "effects") {
      body.append(h("p", {class: "muted small"}, "No issues in this view. Production checks are clean."));
    }

    body.append(renderNoteComposer(focusNote));
  }

  async function open({tab = null, focusNote = false} = {}) {
    if (!project() || !drawer) return;
    if (tab) activeTab = tab;
    drawer.hidden = false;
    openBtn?.setAttribute("aria-expanded", "true");
    renderDrawer({focusNote});
    await refresh();
    if (focusNote) $("review-note-input")?.focus();
  }

  function close() {
    if (!drawer) return;
    drawer.hidden = true;
    openBtn?.setAttribute("aria-expanded", "false");
  }

  function reset() {
    report = null;
    cursor = 0;
    epoch++;
    close();
    renderTrigger();
  }

  async function confirmExport(overview, proceed) {
    if (!project() || !preflightDialog) return proceed();
    const fresh = await refresh({quiet: true});
    const preflight = buildExportPreflight(fresh, overview);
    if (!preflight.needsConfirmation) return proceed();

    const listEl = $("ss-export-preflight-body");
    const goBtn = $("ss-export-proceed");
    const reviewBtn = $("ss-export-review");
    listEl.replaceChildren();

    if (preflight.blockers.length) {
      listEl.append(
        h("h3", {class: "review-pf-heading is-error"}, `Blockers (${preflight.blockers.length})`),
        h("ul", {class: "review-pf-list"}, ...preflight.blockers.map((b) => h("li", {}, b.detail || b.label))),
      );
    }
    if (preflight.warnings.length) {
      listEl.append(
        h("h3", {class: "review-pf-heading is-warn"}, `Warnings (${preflight.warnings.length})`),
        h("ul", {class: "review-pf-list"}, ...preflight.warnings.slice(0, 12).map((w) => h("li", {}, w.detail || w.label))),
      );
    }
    if (preflight.openNotes.length) {
      listEl.append(
        h("h3", {class: "review-pf-heading"}, `Open review notes (${preflight.openNotes.length})`),
        h("ul", {class: "review-pf-list"}, ...preflight.openNotes.slice(0, 8).map((n) =>
          h("li", {}, `${formatReviewTime(n.time)} · ${n.text}`))),
      );
    }

    goBtn.disabled = !preflight.canExport;
    goBtn.textContent = preflight.canExport ? "Export anyway" : "Fix blockers first";
    goBtn.onclick = () => {
      preflightDialog.close();
      proceed();
    };
    reviewBtn.onclick = () => {
      preflightDialog.close();
      open({tab: preflight.blockers.length ? "blockers" : preflight.warnings.length ? "warnings" : "notes"});
    };
    preflightDialog.showModal();
  }

  if (openBtn) {
    openBtn.onclick = () => {
      if (drawer?.hidden) open();
      else close();
    };
  }
  $("review-close")?.addEventListener("click", close);
  $("review-refresh")?.addEventListener("click", () => refresh());
  approvalSelect?.addEventListener("change", (e) => setApproval(e.target.value));

  document.addEventListener("keydown", (event) => {
    if (!project()?.result || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey ||
        event.isComposing || document.querySelector("dialog[open]") ||
        event.target.closest("textarea,input,select,[contenteditable]")) return;
    if (event.key.toLowerCase() === "m") {
      event.preventDefault();
      if (playback?.requested?.()) playback.pause();
      open({tab: "notes", focusNote: true});
    }
  });

  return {open, close, reset, refresh, renderTrigger, confirmExport};
}
