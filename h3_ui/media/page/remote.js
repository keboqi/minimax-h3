"use strict";
// Remote media connection, library management (annotate/delete/scan), and live transfer progress UI.
(() => {
  const {$, h} = globalThis.H3PageCommon;
  const RECENT_KEY = "h3_media_recent_remotes";
  const MAX_RECENT = 6;

  const formatBytes = (bytes) => {
    const n = Number(bytes || 0);
    if (!Number.isFinite(n) || n <= 0) return "0 B";
    if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(2)} GB`;
    if (n >= 1024 ** 2) return `${(n / (1024 ** 2)).toFixed(1)} MB`;
    if (n >= 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
    return `${Math.round(n)} B`;
  };

  const readRecentUrls = () => {
    try {
      const raw = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
      return Array.isArray(raw) ? raw.filter((u) => typeof u === "string" && u.trim()).slice(0, MAX_RECENT) : [];
    } catch {
      return [];
    }
  };

  const saveRecentUrl = (url) => {
    const cleaned = String(url || "").trim();
    if (!cleaned) return;
    try {
      const next = [cleaned, ...readRecentUrls().filter((u) => u !== cleaned)].slice(0, MAX_RECENT);
      localStorage.setItem(RECENT_KEY, JSON.stringify(next));
    } catch { /* Storage unavailable. */ }
  };

  globalThis.createMediaRemote = ({
    app,
    guard,
    toast,
    request,
    post,
    takeRuns,
    loadItems,
    clearSelection,
    renderKinds,
    renderEngines,
    renderGrid,
    renderTray,
    renderSelection,
    syncWorkspaceChrome,
    queueFit,
  }) => {
    const isRemote = () => app.source === "remote";
    const canManageRemote = () => Boolean(app.remote?.manage);

    let transferDetailsOpen = false;
    let dismissedTransferId = null;
    let remoteScanTimer = null;

    const remoteRouteLabel = (conn) => {
      if (!conn) return "";
      if (conn.kind !== "tailscale") return conn.target;
      if (conn.direct) return "Tailscale Direct";
      if (conn.relay) return `Tailscale Relay (${conn.relay})`;
      return "Persistent Tailscale";
    };

    const syncRemoteBanner = () => {
      const remote = isRemote();
      const conn = app.remote;
      $("remote-banner").hidden = !remote;
      if (!remote || !conn) return;
      const total = ["Video", "Image", "Audio"].reduce((s, k) => s + Number(conn.counts?.[k] || 0), 0);
      const via = remoteRouteLabel(conn);
      const sizeTxt = conn.total_bytes ? ` · ${formatBytes(conn.total_bytes)}` : "";
      const pingTxt = conn.latency_ms ? ` · ${conn.latency_ms} ms` : "";
      const modeTag = conn.manage ? "Manage & Transfer" : "View only";
      $("remote-banner-title").textContent = `Remote Media · ${conn.label} · ${modeTag}`;
      $("remote-banner-sub").textContent =
        `${conn.app} (${via}${sizeTxt}${pingTxt}) — ${total.toLocaleString("en")} items`
        + (conn.manage
          ? " · star, tag, delete, scan, compare, or fast-import to this server."
          : " · preview, compare, download, or batch import to this server.");
      const scanBtn = $("remote-banner-scan");
      if (scanBtn) {
        scanBtn.hidden = !conn.capabilities?.scan;
        scanBtn.disabled = Boolean(app.remoteScan?.active);
        scanBtn.textContent = app.remoteScan?.active ? "Scanning remote…" : "Scan remote";
      }
    };

    const renderRecentUrls = () => {
      const box = $("remote-recent-box");
      const list = $("remote-recent-list");
      if (!box || !list) return;
      const urls = readRecentUrls();
      box.hidden = !urls.length;
      list.replaceChildren(...urls.map((url) =>
        h("button", {
          type: "button",
          class: "pill action-pill recent-url-pill mono",
          text: url.replace(/^https?:\/\//i, ""),
          title: url,
          onclick: () => {
            $("remote-url-input").value = url;
            $("remote-url-input").focus();
          },
        })));
    };

    const renderRemoteMode = () => {
      const hasTs = Boolean(app.boot?.tailscale);
      $("remote-mode-seg").hidden = !hasTs;
      if (!hasTs) app.remoteDialogMode = "url";
      for (const btn of $("remote-mode-seg").querySelectorAll("button")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.remoteMode === app.remoteDialogMode));
      }
      $("remote-tailscale-pane").hidden = !hasTs || app.remoteDialogMode !== "tailscale";
      $("remote-url-form").hidden = hasTs && app.remoteDialogMode === "tailscale";
      renderRecentUrls();
    };

    const renderRemoteDialog = () => {
      const conn = app.remote;
      $("remote-connected-box").hidden = !conn;
      if (conn) {
        $("remote-conn-label").textContent = conn.label;
        const total = ["Video", "Image", "Audio"].reduce((s, k) => s + Number(conn.counts?.[k] || 0), 0);
        const via = remoteRouteLabel(conn);
        const sizeTxt = conn.total_bytes ? ` · ${formatBytes(conn.total_bytes)}` : "";
        const pingTxt = conn.latency_ms ? ` · ${conn.latency_ms} ms` : "";
        const caps = [];
        if (conn.capabilities?.chunked_upload) caps.push("Parallel chunked");
        if (conn.capabilities?.batch_check) caps.push("SHA-256 dedup");
        if (conn.manage) caps.push("Remote manage");
        const capTxt = caps.length ? ` · ${caps.join(" · ")}` : " · View only";
        $("remote-conn-sub").textContent =
          `${conn.app} · ${via} · ${total.toLocaleString("en")} items${sizeTxt}${pingTxt}${capTxt}`;
        $("remote-view-now").hidden = isRemote();
      }
      renderRemoteMode();
    };

    const renderTailscalePeers = () => {
      const list = $("remote-ts-peers");
      list.replaceChildren(...app.tsPeers.map((peer) => {
        const checked = peer.id === app.tsSelectedPeerId;
        const route = peer.direct ? "Direct" : (peer.relay ? `Relay (${peer.relay})` : "Tailnet");
        return h("button", {
          type: "button", class: "peer-item", role: "radio", "aria-checked": String(checked),
          onclick: () => {
            app.tsSelectedPeerId = peer.id;
            renderTailscalePeers();
          },
        },
        h("span", {class: "peer-name", text: peer.name}),
        h("span", {class: "peer-meta", text: route}));
      }));
      $("remote-ts-connect").disabled = !app.tsSelectedPeerId;
    };

    const loadTailscalePeers = guard(async () => {
      if (!app.boot?.tailscale) return;
      $("remote-ts-status").textContent = "Discovering Persistent Tailscale Workshops…";
      $("remote-ts-refresh").disabled = true;
      try {
        const res = await request("GET", "/remote/tailscale");
        app.tsPeers = Array.isArray(res?.peers) ? res.peers : [];
        if (!app.tsPeers.some((p) => p.id === app.tsSelectedPeerId)) {
          app.tsSelectedPeerId = app.tsPeers[0]?.id || null;
        }
        renderTailscalePeers();
        $("remote-ts-status").textContent = app.tsPeers.length
          ? `${app.tsPeers.length} online Workshop${app.tsPeers.length === 1 ? "" : "s"} found on your tailnet.`
          : "No online Persistent Tailscale Workshops found.";
      } finally {
        $("remote-ts-refresh").disabled = false;
      }
    });

    const openRemoteDialog = ({switchOnConnect = false} = {}) => {
      app.remoteSwitchOnConnect = Boolean(switchOnConnect);
      if (app.boot?.tailscale && !app.remote) app.remoteDialogMode = "tailscale";
      $("remote-connect-status").textContent = "";
      renderRemoteDialog();
      $("remote-dialog").showModal();
      if (app.boot?.tailscale && app.remoteDialogMode === "tailscale") loadTailscalePeers();
    };

    const switchSource = guard(async (nextSource) => {
      if (nextSource === "remote" && !app.remote) {
        openRemoteDialog({switchOnConnect: true});
        return;
      }
      if (nextSource === app.source) return;
      app.source = nextSource;
      app.engine = "";
      app.view = "browse";
      app.batch = null;
      app.items = [];
      app.pair = {kind: null, a: null, b: null};
      app.pairMessage = null;
      $("compare-view").replaceChildren();
      clearSelection();
      renderKinds();
      renderEngines([], "");
      renderGrid();
      renderTray();
      syncWorkspaceChrome();
      await loadItems({reset: true});
    });

    const finishRemoteConnect = async (remote) => {
      app.remote = remote;
      renderRemoteDialog();
      syncWorkspaceChrome();
      renderSelection();
      toast(`Connected to ${remote.label}.`);
      $("remote-dialog").close();
      if (app.remoteSwitchOnConnect || isRemote()) {
        app.remoteSwitchOnConnect = false;
        if (!isRemote()) {
          await switchSource("remote");
        } else {
          await loadItems({reset: true});
        }
      }
    };

    const connectRemoteUrl = guard(async (event) => {
      event.preventDefault();
      const url = $("remote-url-input").value.trim();
      if (!url) throw new Error("Enter a remote Studio or Workshop URL.");
      $("remote-url-connect").disabled = true;
      $("remote-connect-status").textContent = "Connecting…";
      try {
        const res = await post("/remote/connect", {
          url,
          modal_key: $("remote-modal-key").value.trim(),
          modal_secret: $("remote-modal-secret").value.trim(),
        });
        saveRecentUrl(url);
        await finishRemoteConnect(res.remote);
      } finally {
        $("remote-url-connect").disabled = false;
        $("remote-connect-status").textContent = "";
      }
    });

    const connectRemoteTailscale = guard(async () => {
      if (!app.tsSelectedPeerId) return;
      $("remote-ts-connect").disabled = true;
      $("remote-ts-status").textContent = "Connecting over Tailscale…";
      try {
        const res = await post("/remote/connect", {peer_id: app.tsSelectedPeerId});
        await finishRemoteConnect(res.remote);
      } finally {
        $("remote-ts-connect").disabled = !app.tsSelectedPeerId;
      }
    });

    const disconnectRemote = guard(async () => {
      clearTimeout(remoteScanTimer);
      app.remoteScan = null;
      await post("/remote/disconnect");
      app.remote = null;
      if (isRemote()) {
        await switchSource("local");
      } else {
        syncWorkspaceChrome();
        renderSelection();
      }
      renderRemoteDialog();
      toast("Disconnected from remote media server.");
    });

    const pollRemoteScan = async () => {
      clearTimeout(remoteScanTimer);
      if (!app.remote || !app.remoteScan?.active) return;
      try {
        const res = await request("GET", "/remote/scan");
        app.remoteScan = res;
        if (res.remote) app.remote = res.remote;
        syncRemoteBanner();
        if (res.active) {
          $("status").textContent = res.status || "Scanning remote historical media…";
          remoteScanTimer = setTimeout(pollRemoteScan, 1200);
        } else {
          toast(res.error || res.status || "Remote historical scan complete.", Boolean(res.error));
          if (isRemote()) await loadItems({reset: true});
          syncWorkspaceChrome();
        }
      } catch (err) {
        app.remoteScan = null;
        syncRemoteBanner();
        toast(err.message || "Could not check remote scan status.", true);
      }
    };

    const startRemoteScan = guard(async () => {
      if (!app.remote?.capabilities?.scan) return;
      const res = await post("/remote/scan");
      app.remoteScan = res;
      syncRemoteBanner();
      toast("Started remote historical media scan.");
      if (res.active) {
        remoteScanTimer = setTimeout(pollRemoteScan, 1000);
      } else if (isRemote()) {
        await loadItems({reset: true});
      }
    });

    const selectedConflictMode = () => $("batch-conflict")?.value || app.boot?.default_conflict || "skip";

    const runBatchTransfer = guard(async () => {
      if (!app.batch?.size) return;
      if (!app.remote) {
        openRemoteDialog({switchOnConnect: false});
        return;
      }
      const items = Array.from(app.batch.values(), (entry) => ({
        mode: entry.mode || app.mode,
        path: entry.path,
        name: entry.name,
      }));
      const endpoint = isRemote() ? "/remote/pull" : "/remote/push";
      dismissedTransferId = null;
      const answer = await post(endpoint, {items, conflict: selectedConflictMode()});
      takeRuns(answer.runs);
    });

    const runSingleItemTransfer = guard(async () => {
      if (!app.item) return;
      if (!app.remote) {
        openRemoteDialog({switchOnConnect: false});
        return;
      }
      const items = [{mode: app.item.mode, path: app.item.path, name: app.item.name}];
      const endpoint = isRemote() ? "/remote/pull" : "/remote/push";
      dismissedTransferId = null;
      const answer = await post(endpoint, {items, conflict: selectedConflictMode()});
      takeRuns(answer.runs);
    });

    const cancelTransferItem = guard(async (index) => {
      const answer = await post("/remote/transfer/stop", {index});
      toast(answer.message);
      takeRuns(answer.runs);
    });

    const renderTransferProgress = (transfer) => {
      const box = $("transfer-progress");
      if (!box) return;
      if (!transfer || (!transfer.active && dismissedTransferId === transfer.id)) {
        box.hidden = true;
        return;
      }
      box.hidden = false;
      box.dataset.state = transfer.active ? "active" : (transfer.error ? "failed" : "done");
      $("transfer-status").textContent = transfer.error
        ? `${transfer.status} ${transfer.error}`
        : transfer.status;

      const dot = box.querySelector(".run-dot");
      if (dot) dot.classList.toggle("pulse", Boolean(transfer.active));

      const pct = Math.round(Math.max(0, Math.min(1, Number(transfer.progress ?? (transfer.active ? 0.05 : 1)))) * 100);
      const fill = $("transfer-bar-fill");
      if (fill) fill.style.width = `${pct}%`;

      const summary = transfer.summary || null;
      const metaEl = $("transfer-metrics");
      if (metaEl) {
        const parts = [`${pct}%`];
        if (summary?.total_bytes > 0) {
          parts.push(`${formatBytes(summary.done_bytes)} / ${formatBytes(summary.total_bytes)}`);
        }
        if (transfer.active && summary?.rate_bps > 0) {
          parts.push(`${formatBytes(summary.rate_bps)}/s`);
        }
        if (summary) {
          const statBits = [];
          if (summary.done) statBits.push(`${summary.done} done`);
          if (summary.skipped) statBits.push(`${summary.skipped} skipped`);
          if (summary.failed) statBits.push(`${summary.failed} failed`);
          if (summary.cancelled) statBits.push(`${summary.cancelled} cancelled`);
          if (statBits.length) parts.push(statBits.join(" · "));
        }
        metaEl.textContent = parts.join(" · ");
      }

      $("transfer-stop").hidden = !transfer.active;
      $("transfer-stop").disabled = Boolean(transfer.stopping);
      const dismissBtn = $("transfer-dismiss");
      if (dismissBtn) dismissBtn.hidden = Boolean(transfer.active);

      const items = Array.isArray(transfer.items) ? transfer.items : [];
      const toggleBtn = $("transfer-details-toggle");
      const listEl = $("transfer-items");
      if (toggleBtn && listEl) {
        toggleBtn.hidden = items.length === 0;
        toggleBtn.setAttribute("aria-expanded", String(transferDetailsOpen));
        toggleBtn.textContent = transferDetailsOpen
          ? `Hide queue (${items.length})`
          : `Queue (${items.length})`;
        listEl.hidden = !transferDetailsOpen || items.length === 0;
        if (!listEl.hidden) {
          listEl.replaceChildren(...items.map((it) => {
            const itemPct = Math.round(Math.max(0, Math.min(1, Number(it.progress || 0))) * 100);
            const canCancel = Boolean(transfer.active) && (it.state === "queued" || it.state === "active");
            return h("li", {class: "transfer-item-row", "data-state": it.state || "queued"},
              h("span", {class: "transfer-badge", "data-state": it.state || "queued", text: it.phase || it.state || "Queued"}),
              h("span", {class: "mono transfer-item-name", text: it.name || "", title: it.name || ""}),
              h("span", {class: "small muted transfer-item-detail", text: it.detail || (it.state === "active" ? `${itemPct}%` : "")}),
              canCancel && h("button", {
                type: "button",
                class: "btn compact quiet transfer-item-cancel",
                "aria-label": `Cancel ${it.name}`,
                title: "Cancel this item",
                text: "×",
                onclick: () => cancelTransferItem(it.index),
              }));
          }));
        }
      }
      queueFit();
    };

    const bindRemote = () => {
      $("source-local").addEventListener("click", () => switchSource("local"));
      $("source-remote").addEventListener("click", () => switchSource("remote"));
      $("remote-open").addEventListener("click", () => openRemoteDialog({switchOnConnect: false}));
      $("remote-banner-local").addEventListener("click", () => switchSource("local"));
      $("remote-banner-change").addEventListener("click", () => openRemoteDialog({switchOnConnect: true}));
      $("remote-banner-disconnect").addEventListener("click", disconnectRemote);
      $("remote-banner-scan")?.addEventListener("click", startRemoteScan);

      for (const id of ["remote-close", "remote-done"]) {
        $(id).addEventListener("click", () => $("remote-dialog").close());
      }
      $("remote-view-now").addEventListener("click", () => {
        $("remote-dialog").close();
        switchSource("remote");
      });
      $("remote-disconnect-btn").addEventListener("click", disconnectRemote);
      $("remote-mode-seg").addEventListener("click", (event) => {
        const btn = event.target.closest("button[data-remote-mode]");
        if (!btn) return;
        app.remoteDialogMode = btn.dataset.remoteMode;
        renderRemoteMode();
        if (app.remoteDialogMode === "tailscale") loadTailscalePeers();
      });
      $("remote-ts-refresh").addEventListener("click", loadTailscalePeers);
      $("remote-ts-connect").addEventListener("click", connectRemoteTailscale);
      $("remote-url-form").addEventListener("submit", connectRemoteUrl);
      $("remote-item-transfer").addEventListener("click", runSingleItemTransfer);

      $("transfer-stop").addEventListener("click", guard(async () => {
        const answer = await post("/remote/transfer/stop", {all: true});
        toast(answer.message);
        takeRuns(answer.runs);
      }));
      $("transfer-dismiss")?.addEventListener("click", () => {
        dismissedTransferId = app.runs.transfer?.id || "__dismissed__";
        $("transfer-progress").hidden = true;
        queueFit();
      });
      $("transfer-details-toggle")?.addEventListener("click", () => {
        transferDetailsOpen = !transferDetailsOpen;
        renderTransferProgress(app.runs.transfer);
      });
    };

    return {
      isRemote,
      canManageRemote,
      formatBytes,
      syncRemoteBanner,
      openRemoteDialog,
      switchSource,
      renderRemoteDialog,
      runBatchTransfer,
      runSingleItemTransfer,
      renderTransferProgress,
      bindRemote,
    };
  };
})();
