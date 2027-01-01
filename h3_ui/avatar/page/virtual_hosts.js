// Shared 2D Virtual Host (.bcpuppet) Library & Creator Manager for Avatar Studio (/avatar/)
import { initVirtualHostLive } from "./virtual_hosts_live.js";

const DEFAULT_STYLE = "chibi";
const $ = (id) => document.getElementById(id);
const h = (tag, attrs = {}, children = []) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") el.textContent = String(v);
    else if (k === "onClick") el.addEventListener("click", v);
    else if (k === "class") el.className = v;
    else if (k in el && typeof v === "boolean") el[k] = v;
    else el.setAttribute(k, String(v));
  }
  for (const ch of Array.isArray(children) ? children : [children]) {
    if (ch !== null && ch !== undefined) el.append(ch);
  }
  return el;
};

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch { /* fallback */ }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
}

// Only status reads are retried. Reposting a generation can incur a second charge.
export async function pollHostRun(read, onProgress, sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms))) {
  let failures = 0;
  for (;;) {
    let run;
    try {
      run = (await read())?.run;
      if (typeof run?.active !== "boolean") throw new Error("Invalid virtual host job response.");
    } catch (err) {
      if (err.status && err.status < 500 && ![408, 429].includes(err.status)) throw err;
      if (++failures > 4) throw new Error("Lost connection. The job may still be running. Check the host library before retrying.");
      onProgress({ status: `Reconnecting… (${failures}/4)` });
      await sleep(700 * 2 ** (failures - 1));
      continue;
    }
    failures = 0;
    onProgress(run);
    if (!run.active) {
      if (run.error) throw new Error(run.error);
      if (!run.result) throw new Error(run.status || "The job stopped without a result.");
      return run;
    }
    await sleep(700);
  }
}

const VH_PREFILL_PREFIX = "h3_vh_prefill_";

function isSafeSameOriginPath(url) {
  const s = String(url || "").trim();
  return Boolean(s && s.startsWith("/") && !s.startsWith("//") && !/[\r\n]/.test(s));
}

export function resolveCreatePrefill(params, storage = null) {
  if (!params) return null;
  let data = null;
  const token = String(params.get("prefill") || "").trim();
  if (token && storage && typeof storage.getItem === "function") {
    const key = VH_PREFILL_PREFIX + token;
    try {
      const raw = storage.getItem(key);
      if (raw) {
        data = JSON.parse(raw);
        storage.removeItem?.(key);
      }
    } catch { data = null; }
  }
  const name = String(data?.name ?? params.get("name") ?? "").trim();
  const prompt = String(data?.prompt ?? params.get("prompt") ?? "").trim();
  const rawRef = String(data?.refUrl ?? params.get("ref_url") ?? "").trim();
  const refUrl = isSafeSameOriginPath(rawRef) ? rawRef : "";
  const style = String(data?.style ?? params.get("style") ?? "").trim().toLowerCase();
  const source = String(data?.source ?? (token || rawRef ? "Soundstage" : "")).trim();
  if (!name && !prompt && !refUrl && !style) return null;
  return { name, prompt, refUrl, style, source };
}

export function initVirtualHostsManager({ apiBase = "/avatar/api", toast, isGpu, createOnOpen = false, createPrefill = null, createParams = null }) {
  const hosts = window.H3PodcastAvatar.createCatalog(apiBase);
  const resolvedPrefill = createPrefill || (
    createParams ? resolveCreatePrefill(createParams, typeof localStorage !== "undefined" ? localStorage : null) : null
  );
  let filter = "all";
  let searchQuery = "";
  let selectedId = "";
  let flipX = false;
  let stageBackdrop = "studio";
  let stagePreview = null;
  let draft = null;
  let failedBuildModel = "";
  let busy = ""; // "" | "base" | "import" | "build"
  let layersBusy = false;
  let layersData = null; // { avatar_id, name, has_sources, dirty, layers: [...], cuts: [...] }
  let layersTab = "cuts"; // "cuts" | "sources"
  let layersCat = "all"; // "all" | "mouths" | "eyes" | "expr"
  let loupeBg = "checker"; // "checker" | "dark"
  let layersSelected = new Set();
  let focusedLayerKey = "";
  let layersDomAvatarId = "";
  let layerCardNodes = new Map();
  let layersEmptyNode = null;
  let creatorStep = 1; // 1 | 2
  let showSafeGuides = true;
  let manageOpen = false;
  let sourceMode = "generate"; // "generate" | "import"
  let mediaItems = [];
  let mediaLoaded = false;
  let selectedMediaPath = "";
  let createConfig = null;
  let initialized = false;
  let prefillRefFile = null;
  let prefillApplied = false;
  let pendingPrefillStyle = "";
  let liveTalk = null;
  let voiceCatalog = { voices: [], project_voices: [], engines: [], default_engine: "", can_generate: false };
  let voiceGenBusy = false;

  const suggestVoiceBrief = (item) => {
    const name = item?.name || item?.id || "Host";
    const gender = String(item?.gender || "").trim().toLowerCase();
    const age = String(item?.age || "").trim().toLowerCase();
    const agePhrase = { child: "Young child", teen: "Teenage", twenties: "Young adult in their twenties", thirties: "Adult in their thirties" }[age] || "Young adult";
    const sexPhrase = (gender === "male" || gender === "female") ? gender : "warm expressive";
    return {
      description: `${agePhrase} ${sexPhrase} voice, natural conversational cadence, clear articulation, warm studio timbre. Clean dry studio speech, no music or noise.`,
      preview_text: `Hi, I'm ${name}! Thanks for stopping by — let's dive right into today's story together.`,
    };
  };

  const loadVoiceCatalog = async () => {
    try {
      const data = await req("GET", "/avatars/voices");
      voiceCatalog = {
        voices: Array.isArray(data?.voices) ? data.voices : [],
        project_voices: Array.isArray(data?.project_voices) ? data.project_voices : [],
        engines: Array.isArray(data?.engines) ? data.engines : [],
        default_engine: data?.default_engine || "",
        can_generate: Boolean(data?.can_generate),
      };
    } catch {
      voiceCatalog = { voices: [], project_voices: [], engines: [], default_engine: "", can_generate: false };
    }
    const engSel = $("vh-voice-gen-engine");
    if (engSel && voiceCatalog.engines.length) {
      const prev = engSel.value;
      engSel.replaceChildren(...voiceCatalog.engines.map((e) => h("option", { value: e.id, text: e.label })));
      engSel.value = voiceCatalog.engines.some((e) => e.id === prev) ? prev : (voiceCatalog.default_engine || voiceCatalog.engines[0].id);
    }
    syncDefaultVoiceControls(hosts.findAvatar(selectedId));
  };

  const syncDefaultVoiceControls = (item) => {
    const box = $("vh-default-voice-box");
    const sel = $("vh-default-voice-select");
    const prevBtn = $("btn-vh-voice-preview");
    const genToggle = $("btn-vh-voice-gen-toggle");
    const genRun = $("btn-vh-voice-gen-run");
    if (!box || !sel) return;
    box.hidden = !item;
    if (!item) return;
    const currentKey = String(item.default_voice_key || "").trim();
    const opts = [h("option", { value: "", text: "None (assign per project)" })];
    const hasCurrent = !currentKey || voiceCatalog.voices.some((v) => v.key === currentKey);
    if (currentKey && !hasCurrent) {
      opts.push(h("option", { value: currentKey, text: `${currentKey} (saved)` }));
    }
    if (voiceCatalog.voices.length) {
      const libGroup = h("optgroup", { label: "Saved Voice Library" }, voiceCatalog.voices.map((v) => {
        const label = v.group && v.group !== "Global" ? `${v.name} (${v.group})` : v.name;
        return h("option", { value: v.key, text: label });
      }));
      opts.push(libGroup);
    }
    const projVoices = Array.isArray(voiceCatalog.project_voices) ? voiceCatalog.project_voices : [];
    if (projVoices.length) {
      const sortedProj = [...projVoices].sort((a, b) => {
        const aMatch = a.avatar_id === item.id ? 0 : 1;
        const bMatch = b.avatar_id === item.id ? 0 : 1;
        return aMatch - bMatch;
      });
      const projGroup = h("optgroup", { label: "Soundstage Project Voices (auto-saves to library)" }, sortedProj.map((pv) => {
        const star = pv.avatar_id === item.id ? "★ " : "";
        return h("option", { value: pv.id, text: `${star}${pv.name} — ${pv.project}` });
      }));
      opts.push(projGroup);
    }
    sel.replaceChildren(...opts);
    sel.value = currentKey;
    if (prevBtn) prevBtn.disabled = !currentKey;
    if (genToggle) {
      genToggle.disabled = !voiceCatalog.can_generate && !isGpu?.();
      genToggle.title = genToggle.disabled ? "Voice generation requires GPU" : "Generate & assign a new default voice for this host";
    }
    if (genRun) genRun.disabled = voiceGenBusy || (!voiceCatalog.can_generate && !isGpu?.());
    const brief = suggestVoiceBrief(item);
    if ($("vh-voice-gen-desc") && !$("vh-voice-gen-desc").dataset.editedFor) {
      $("vh-voice-gen-desc").value = brief.description;
    } else if ($("vh-voice-gen-desc") && $("vh-voice-gen-desc").dataset.editedFor !== item.id) {
      $("vh-voice-gen-desc").value = brief.description;
      $("vh-voice-gen-desc").dataset.editedFor = "";
    }
    if ($("vh-voice-gen-preview") && $("vh-voice-gen-preview").dataset.editedFor !== item.id) {
      $("vh-voice-gen-preview").value = brief.preview_text;
      $("vh-voice-gen-preview").dataset.editedFor = "";
    }
  };

  const isModelUsable = (modelId, listKey = "base_models") => {
    const canGpu = Boolean(isGpu?.());
    const list = createConfig?.[listKey];
    if (Array.isArray(list)) {
      const hit = list.find((m) => m.id === modelId);
      if (hit) return hit.requires_gpu ? canGpu : Boolean(hit.available);
    }
    if (
      modelId === "gpt_image" || modelId === "nano_banana" || modelId === "mai_image"
      || modelId === "gpt_image_sunburst" || modelId === "nano_banana_2k"
    ) return true;
    return canGpu;
  };

  const req = async (method, path, body = null, { form = false, signal } = {}) => {
    const opts = { method, credentials: "same-origin", signal };
    if (body !== null) {
      if (form) {
        opts.body = body;
      } else {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = JSON.stringify(body);
      }
    }
    const res = await fetch(`${apiBase}${path}`, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(data.detail || data.message || `Request failed (${res.status})`), { status: res.status });
    return data;
  };

  const safely = (fn) => async (...args) => {
    try {
      return await fn(...args);
    } catch (err) {
      toast?.(err?.message || String(err), true);
    }
  };

  const waitForVhRun = (runId, onProgress) =>
    pollHostRun(() => req("GET", `/vh-runs/${encodeURIComponent(runId)}`, null, {
      signal: AbortSignal.timeout?.(15000),
    }), onProgress);

  let pendingAutoFixesId = "";
  const showQuality = (quality, { showAutoFixes = false } = {}) => {
    const warnings = quality?.warnings;
    const dec = quality?.decision && typeof quality.decision === "object" ? quality.decision : null;
    const flagged = Array.isArray(dec?.flagged_layers) ? dec.flagged_layers : [];
    const autoFixes = showAutoFixes && Array.isArray(dec?.auto_fixes) ? dec.auto_fixes : [];
    for (const key of ["vh-quality", "vh-layers-quality"]) {
      const panel = $(key);
      if (!panel) continue;
      panel.hidden = !Array.isArray(warnings) && !dec;
      if (panel.hidden) continue;
      const warnList = Array.isArray(warnings) ? warnings : [];
      const hasIssues = warnList.length > 0 || flagged.length > 0;
      panel.classList.toggle("has-warnings", hasIssues);
      let summary;
      if (dec) {
        const sc = typeof dec.score === "number" ? `${dec.score}/100` : "done";
        summary = flagged.length
          ? `Smart Slice QC · ${sc} · ${flagged.length} layer${flagged.length === 1 ? "" : "s"} flagged for regenerate`
          : (warnList.length
            ? `Smart Slice QC · ${sc} · ${warnList.length} warning${warnList.length === 1 ? "" : "s"}`
            : `Smart Slice QC · ${sc} · ${dec.label || "All checks passed"}`);
      } else {
        summary = warnList.length
          ? `Bundled avatar · ${warnList.length} quality warning${warnList.length === 1 ? "" : "s"}`
          : "All rig checks passed · Face, eye masks & speech frames OK";
      }
      const bullets = [];
      for (const item of flagged) {
        bullets.push(`Flagged (${item.source_key}): ${item.reason || "Needs manual regeneration in Layer Workbench."}`);
      }
      for (const fix of autoFixes) {
        bullets.push(`Auto-adjusted: ${fix}`);
      }
      for (const w of warnList) {
        if (flagged.length && /^Flagged for regenerate \(/i.test(w)) continue;
        if (!bullets.some((b) => b.includes(w) || w.includes(b))) bullets.push(w);
      }
      if (!bullets.length) {
        bullets.push("Checked face position, eye masks, speech frames and portrait edges.");
      }
      panel.replaceChildren(
        h("summary", { text: summary }),
        h("ul", {}, bullets.map(text => h("li", { text }))),
      );
      panel.open = hasIssues || autoFixes.length > 0;
    }
  };

  const ensureStage = () => {
    if (stagePreview || !window.H3PodcastAvatar?.createSingleHostPreview) return stagePreview;
    const canvas = $("vh-stage-canvas");
    if (!canvas) return null;
    stagePreview = window.H3PodcastAvatar.createSingleHostPreview({
      canvas,
      apiBase,
      small: true,
      onLoadState: (id, loading, error, quality) => {
        const showAutoFixes = !loading && !error && Boolean(id) && pendingAutoFixesId === id;
        if (showAutoFixes) pendingAutoFixesId = "";
        showQuality(quality, { showAutoFixes });
        if ($("vh-load-status")) {
          $("vh-load-status").textContent = loading
            ? "Loading host rig…"
            : (error?.message || "Idle · Natural blink & subtle head breath");
        }
        if ($("btn-vh-retry")) $("btn-vh-retry").hidden = !error;
        for (const action of ["demo", "smile", "surprised", "shy", "angry", "sad", "nod"]) {
          if ($("btn-vh-" + action)) $("btn-vh-" + action).disabled = !id || loading || Boolean(error);
        }
      },
      onStateChange: (playing, mode) => {
        const isDemo = Boolean(playing && mode === "demo");
        const isLive = Boolean(playing && mode === "live");
        if ($("btn-vh-demo-text")) {
          $("btn-vh-demo-text").textContent = isDemo ? "Stop Demo" : "Try Demo Speech";
        } else if ($("btn-vh-demo")) {
          $("btn-vh-demo").textContent = isDemo ? "Stop Demo" : "Try Demo Speech";
        }
        if ($("vh-viseme-bar")) $("vh-viseme-bar").classList.toggle("is-live", Boolean(playing));
        if ($("vh-stage-tag")) {
          $("vh-stage-tag").textContent = isLive
            ? "ON AIR · LIVE CONVERSATION"
            : (playing ? "LIVE DEMO · 30 HZ VISEME SYNC" : "LIVE STAGE · 30 HZ RIG");
        }
        if ($("vh-load-status") && isLive) {
          $("vh-load-status").textContent = "On Air · Real-time 30 Hz lip-sync & listening active";
        } else if ($("vh-load-status") && playing) {
          $("vh-load-status").textContent = "Speaking · Live 30 Hz viseme sync active";
        } else if ($("vh-load-status") && !playing) {
          $("vh-load-status").textContent = "Idle · Natural blink & subtle head breath";
        }
      },
    });
    stagePreview.startLoop();
    return stagePreview;
  };

  const selectHost = async (avatarId, { forceReload = false, showAutoFixesOnce = false } = {}) => {
    selectedId = avatarId || "";
    const item = hosts.findAvatar(selectedId);
    renderGallery();
    if ($("vh-detail-name")) {
      $("vh-detail-name").textContent = item ? `${item.name}${item.zh ? ` · ${item.zh}` : ""}` : "Select a Virtual Host";
    }
    if ($("vh-detail-source")) {
      $("vh-detail-source").hidden = !item;
      if (item) {
        const isNextGen = item.rig_type === "mesh_webgl2";
        $("vh-detail-source").textContent = item.source === "custom"
          ? (isNextGen ? "Next-Gen WebGL2" : (item.pipeline === "fast_sheet" ? "Fast 6-in-1 .bcpuppet" : (item.pipeline === "compact" ? "Multiplexed .bcpuppet" : "Custom .bcpuppet")))
          : "BaoCut MIT Preset";
        $("vh-detail-source").className = `pill ${item.source === "custom" ? "good" : "quiet-pill"}`;
      }
    }
    if ($("vh-detail-meta")) {
      $("vh-detail-meta").textContent = item
        ? `${item.style || "custom"} · ${item.id}`
        : "Click any portrait on the left to preview live 2D lip-sync & eye/head motion.";
    }
    if ($("vh-detail-look")) $("vh-detail-look").textContent = item?.look || "";
    if ($("vh-look-box")) $("vh-look-box").hidden = !item?.look;
    const hasSrcPrompt = Boolean(item?.source_prompt);
    const hasSrcRef = Boolean(item?.has_source_ref);
    if ($("vh-source-box")) $("vh-source-box").hidden = !(hasSrcPrompt || hasSrcRef);
    if ($("vh-source-prompt")) {
      $("vh-source-prompt").textContent = hasSrcPrompt
        ? item.source_prompt
        : (hasSrcRef ? "Created from uploaded / imported reference image." : "");
    }
    if ($("vh-source-ref-link") && $("vh-source-ref-img")) {
      if (hasSrcRef && item?.id) {
        const refUrl = `${apiBase}/avatars/${encodeURIComponent(item.id)}/source-ref${item.asset_rev ? `?v=${encodeURIComponent(item.asset_rev)}` : ""}`;
        $("vh-source-ref-link").href = refUrl;
        $("vh-source-ref-img").src = refUrl;
        $("vh-source-ref-link").hidden = false;
      } else {
        $("vh-source-ref-link").hidden = true;
        $("vh-source-ref-img").removeAttribute("src");
      }
    }
    syncDefaultVoiceControls(item);
    if ($("vh-custom-actions")) $("vh-custom-actions").hidden = !(item && item.source === "custom");
    if ($("btn-vh-upgrade")) $("btn-vh-upgrade").hidden = !item?.can_upgrade;
    if ($("btn-vh-clean")) $("btn-vh-clean").hidden = !item?.has_sources;
    function upscaleModelAvailable(modelId) {
      if (isGpu?.()) return true;
      const list = createConfig?.upscale_models;
      if (Array.isArray(list) && list.length) {
        const chosen = modelId || createConfig?.default_upscale_model || "";
        const entry = list.find((m) => m.id === chosen);
        return entry ? Boolean(entry.available) : Boolean(createConfig?.upscale_available);
      }
      return Boolean(createConfig?.upscale_available);
    }

    const canUpscaleHost = Boolean(item && item.source === "custom" && item.has_sources && item.rig_type !== "mesh_webgl2");
    if ($("vh-manage-upscale-row")) $("vh-manage-upscale-row").hidden = !canUpscaleHost;
    if ($("btn-vh-manage-upscale")) {
      const upOk = upscaleModelAvailable($("vh-manage-upscale-model")?.value);
      $("btn-vh-manage-upscale").disabled = layersBusy || !canUpscaleHost || !upOk;
      $("btn-vh-manage-upscale").title = upOk
        ? "Upscale all saved source layers (e.g. 6 Fast 6-in-1 panels) on GPU and rebundle .bcpuppet."
        : "Selected upscaler requires Studio GPU. Choose Kandinsky ImageSR Flash 2x or 4x on local Workshop GPU.";
    }
    if ($("vh-manage-upscale-model")) $("vh-manage-upscale-model").disabled = layersBusy || !canUpscaleHost;
    if (!(item && item.source === "custom")) {
      manageOpen = false;
      if ($("vh-manage-drawer")) $("vh-manage-drawer").hidden = true;
      if ($("btn-vh-manage-toggle")) $("btn-vh-manage-toggle").setAttribute("aria-expanded", "false");
    }
    if ($("btn-vh-edit-layers")) {
      $("btn-vh-edit-layers").hidden = !(item && item.source === "custom");
      if ($("btn-vh-edit-layers-text")) {
        $("btn-vh-edit-layers-text").textContent = item?.has_sources ? "Inspect Layers" : "Inspect Cuts";
      } else {
        $("btn-vh-edit-layers").textContent = item?.has_sources ? "Inspect Layers" : "Inspect Cuts";
      }
    }
    if ($("btn-vh-rail-layers")) {
      $("btn-vh-rail-layers").hidden = !(item && item.source === "custom");
    }
    const pv = ensureStage();
    if (pv) {
      pendingAutoFixesId = showAutoFixesOnce && avatarId ? avatarId : "";
      await pv.setHost({ avatar_id: item?.id, asset_rev: item?.asset_rev, flip_x: flipX, forceReload });
    }
    liveTalk?.onHostChanged();
  };

  const renderGallery = () => {
    const grid = $("vh-gallery");
    if (!grid) return;
    const q = searchQuery.trim().toLowerCase();
    const filtered = hosts.filterHosts(filter, q);
    if ($("vh-count-pill")) {
      const catalog = hosts.getCatalog();
      const customCount = catalog.filter((a) => a.source === "custom").length;
      $("vh-count-pill").textContent = `${catalog.length} hosts (${customCount} custom)`;
    }
    const filterSeg = $("vh-filter-seg");
    if (filterSeg?.querySelectorAll) {
      const catalog = hosts.getCatalog();
      const counts = {
        all: catalog.length,
        custom: catalog.filter((a) => a.source === "custom").length,
        anime: catalog.filter((a) => (a.style || "").toLowerCase() === "anime").length,
        chibi: catalog.filter((a) => (a.style || "").toLowerCase() === "chibi").length,
      };
      filterSeg.querySelectorAll("[data-filter-count]").forEach((el) => {
        const key = el.dataset.filterCount;
        if (key in counts) el.textContent = String(counts[key]);
      });
    }
    if (!filtered.length) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:24px;text-align:center",
        text: q
          ? `No virtual hosts match "${searchQuery.trim()}".`
          : (filter === "custom"
            ? "No custom virtual hosts yet. Click Create Virtual Host or Import .bcpuppet in the topbar."
            : "No virtual hosts match this filter."),
      }));
      return;
    }
    grid.replaceChildren(...filtered.map((item) => {
      const isSel = item.id === selectedId;
      return h("button", {
        type: "button",
        class: `vh-card${isSel ? " is-selected" : ""}`,
        role: "option",
        "aria-selected": String(isSel),
        title: `${item.name} (${item.style || "custom"})`,
        onClick: safely(() => selectHost(item.id)),
      }, [
        h("div", { class: "vh-card-media" }, [
          h("img", {
            src: hosts.thumbUrl(item.id),
            alt: item.name,
            loading: "lazy",
          }),
          item.style ? h("span", { class: "vh-style-tag", text: item.style }) : null,
          item.source === "custom"
            ? h("span", { class: "vh-badge", text: item.rig_type === "mesh_webgl2" ? "WebGL2" : "Custom" })
            : null,
        ]),
        h("div", { class: "vh-card-body" }, [
          h("div", { class: "vh-card-label" }, [
            h("span", { class: "vh-card-name", text: item.name }),
            item.zh ? h("span", { class: "vh-card-zh", text: item.zh }) : null,
          ]),
          item.look ? h("span", { class: "vh-card-look", text: item.look }) : null,
        ]),
      ]);
    }));
  };

  const refresh = async (preferredId = "") => {
    await Promise.all([hosts.loadCatalog(true), loadVoiceCatalog()]);
    const target = hosts.findAvatar(preferredId) || hosts.findAvatar(selectedId) || hosts.getCatalog()[0];
    await selectHost(target?.id);
    liveTalk?.onCatalogChanged();
  };

  // --- Creator Modal ---
  const renderStyleCards = () => {
    const wrap = $("vh-style-cards");
    const sel = $("vh-create-style");
    if (!wrap || !sel) return;
    const curVal = sel.value || DEFAULT_STYLE;
    const options = Array.from(sel.options);
    // Preserve focus and decoded previews when progress or selection changes.
    if (options.some((o, i) => wrap.children[i]?.dataset.style !== o.value)
        || wrap.children.length !== options.length) {
      wrap.replaceChildren(...options.map((option) => {
        const custom = option.value === "custom";
        return h("button", {
          type: "button", role: "radio", "data-style": option.value,
          class: "vh-choice-card vh-style-card",
          onClick: () => {
            if (busy) return;
            sel.value = option.value;
            syncCreatorButtons();
          },
        }, [
          custom ? h("span", { "aria-hidden": "true", text: "✎" })
            : h("img", { src: `./style-${option.value}.webp`, alt: "", width: 160, height: 240 }),
          h("strong", { text: option.textContent }),
        ]);
      }));
    }
    for (const card of wrap.children) {
      const selected = card.dataset.style === curVal;
      card.classList.toggle("is-selected", selected);
      card.setAttribute("aria-checked", String(selected));
      card.disabled = Boolean(busy);
    }
  };

  const PIPELINE_DESC = {
    fast_sheet: "1 call · Generates all 6 rig panels (base, partmap, bald, blink+open, smile+wide, surprised+round) on a single sheet with GPT Image 2.5 Sunburst or Nano Banana 3 2K.",
    compact: "5 edits · Spatially multiplexed Blink+Open & Expr+Mouth passes, procedural blush & brow-angle expressions, and SIFT/RANSAC alignment.",
    nextgen: "Generate the portrait and rig in a single transparent 4×4 sheet.",
  };

  const webGLSettings = () => {
    const enabled = $("vh-create-pipeline")?.value === "nextgen";
    const mode = $("vh-nextgen-mode")?.value || "single";
    const single = enabled && mode === "single";
    const sheets = enabled && mode !== "layers";
    const gpt = single ? $("vh-webgl-portrait")?.value || "" : "";
    const [resolution, scale, upscaler = "lanczos"] = (single ? $("vh-webgl-size")?.value || "4K" : "4K").split(":");
    const reuse = sheets && draft?.webgl_sheet && (draft.nextgen_mode || "sheets") === mode;
    return { mode, single, sheets, gpt, resolution, scale: Number(scale || 1), upscaler, reuse };
  };

  const placeWebGLSettings = () => {
    const panel = $("vh-nextgen-mode-wrap");
    const target = $(creatorStep === 1 ? "vh-webgl-design" : "vh-webgl-rig");
    if (panel && target && panel.parentElement !== target) target.append(panel);
    const { single, reuse } = webGLSettings();
    if ($("vh-webgl-portrait-wrap")) $("vh-webgl-portrait-wrap").hidden = !single || creatorStep !== 1;
    if ($("vh-webgl-size-wrap")) $("vh-webgl-size-wrap").hidden = !single;
    const size = $("vh-webgl-size");
    if (size) {
      for (const opt of size.options) {
        opt.hidden = opt.value.endsWith(":int8") && !createConfig?.sheet_int8_available;
        opt.disabled = opt.hidden || Boolean(creatorStep === 2 && single && reuse && !opt.value.startsWith(draft.sheet_resolution || "4K"));
      }
      if (size.selectedOptions[0]?.disabled) size.value = draft.sheet_resolution || "4K";
    }
  };

  const syncPipelineUi = () => {
    const sel = $("vh-create-pipeline");
    const wrap = $("vh-pipeline-cards");
    const pipe = sel?.value || "compact";
    if (wrap) {
      wrap.querySelectorAll("button[data-pipeline]").forEach((btn) => {
        const isSel = btn.dataset.pipeline === pipe;
        btn.classList.toggle("is-selected", isSel);
        btn.setAttribute("aria-checked", String(isSel));
        btn.disabled = Boolean(busy);
      });
    }
    const separateLayers = pipe === "nextgen" && $("vh-nextgen-mode")?.value === "layers";
    const { sheets, single, gpt, resolution, scale, upscaler, reuse } = webGLSettings();
    const calls = !sheets || (single && !gpt) ? "1 Call" : "2 Calls";
    if ($("vh-webgl-note")) $("vh-webgl-note").textContent = single
      ? (creatorStep === 2 && reuse ? "Saved sheet · local processing only. " : "")
        + (upscaler === "int8" ? "Flash 2B INT8 runs on the local GPU before alignment and preserves the original masks."
          : scale > 1 ? "Lanczos enlarges each RGBA panel before alignment. It cannot restore missing detail." : "Use two sheets for finer facial details.")
      : "";
    if ($("vh-base-model-wrap")) $("vh-base-model-wrap").hidden = sheets;
    if ($("vh-nextgen-mode-wrap")) $("vh-nextgen-mode-wrap").hidden = pipe !== "nextgen";
    if ($("vh-autoregen-wrap")) $("vh-autoregen-wrap").hidden = sheets;
    if ($("vh-decision-pill") && sheets) $("vh-decision-pill").hidden = true;
    if ($("vh-pipeline-desc")) {
      const cfgMatch = createConfig?.pipelines?.find((p) => p.id === pipe);
      $("vh-pipeline-desc").textContent = separateLayers
        ? "16 individually generated images in 3 passes. More room for fine details. Smart QC retries can add charges."
        : (sheets && !single ? "Two 4K sheets give the face and hair a dedicated close-up." : cfgMatch?.description || PIPELINE_DESC[pipe] || "");
    }
    const isNextGen = pipe === "nextgen";
    const isFastSheet = pipe === "fast_sheet";
    if ($("vh-expr-section")) $("vh-expr-section").hidden = isNextGen || isFastSheet;
    if ($("vh-edit-model-wrap")) $("vh-edit-model-wrap").hidden = isFastSheet || isNextGen;
    if ($("vh-step2-sheet-model-wrap")) $("vh-step2-sheet-model-wrap").hidden = !isFastSheet;
    if ($("vh-fast-sheet-bar")) $("vh-fast-sheet-bar").hidden = !isFastSheet;
    if ($("vh-quick-mode-cards")) {
      $("vh-quick-mode-cards").querySelectorAll("button[data-quick-mode]").forEach((btn) => {
        const isSel = btn.dataset.quickMode === (pipe === "compact" ? "rig" : pipe);
        btn.classList.toggle("is-selected", isSel);
        btn.setAttribute("aria-checked", String(isSel));
        btn.disabled = Boolean(busy);
      });
    }
    if ($("vh-quick-webgl-badge")) $("vh-quick-webgl-badge").textContent = separateLayers ? "16 layers" : calls;
    if ($("vh-quick-webgl-info")) $("vh-quick-webgl-info").textContent = separateLayers
      ? "Base portrait plus individually generated parts"
      : !sheets ? "Portrait and rig in one 4K sheet" : single ? (gpt ? "GPT portrait + one rig sheet" : `Portrait and rig in one ${resolution} sheet`) : "Portrait and rig in two 4K sheets";
    if ($("vh-adv-model-summary")) {
      const shortLabel = (selId, fallback) => {
        const el = $(selId);
        const txt = el?.selectedOptions?.[0]?.textContent || fallback;
        return String(txt).replace(/\s*\([^)]*\)\s*/g, "").trim() || fallback;
      };
      if (sheets) {
        $("vh-adv-model-summary").textContent = single ? `${gpt ? "GPT + " : ""}Nano Banana 3 · ${resolution}` : "Nano Banana 3 · 2 × 4K";
      } else if (isFastSheet) {
        $("vh-adv-model-summary").textContent = shortLabel("vh-create-sheet-model", "Sunburst Medium");
      } else {
        const baseLbl = shortLabel("vh-create-model", "GPT Image");
        const editLbl = isNextGen ? "Nano Banana 3" : shortLabel("vh-create-edit-model", "GPT Image");
        $("vh-adv-model-summary").textContent = baseLbl === editLbl && !isNextGen
          ? `${baseLbl} · NB3 partmap`
          : `Base: ${baseLbl} · Layers: ${editLbl}`;
      }
    }
    if ($("vh-edit-model-label")) {
      $("vh-edit-model-label").textContent = isNextGen
        ? "Multi-layer engine · Uses Nano Banana 3 (Gemini API)"
        : "Layer edit model · Partmap uses Nano Banana 3";
    }
    if ($("vh-create-edit-model")) {
      $("vh-create-edit-model").disabled = Boolean(busy) || isNextGen;
    }
    const stepsEl = $("vh-rig-steps");
    if (stepsEl) {
      const labels = isNextGen
        ? (single
          ? ["1. Full sheet", scale > 1 ? "2. Upscale & align" : "2. Align", "3. Split parts", "4. Pack WebGL2 rig"]
          : [sheets ? "1. Portrait & body" : "1. Body", "2. Face & hair", "3. Split parts", "4. Pack WebGL2 rig"])
        : (isFastSheet
          ? ["1. 6-in-1 Sheet", "2. Split & Align", "3. Slice Cuts", "4. Pack .bcpuppet"]
          : (pipe === "compact"
            ? ["1. Seg + Bald", "2. Mux Blink+Open", "3. Mux Expr+Mouth", "4. SIFT & Pack"]
            : ["1. Seg + Bald", "2. Blink + Mouths", "3. Expressions", "4. Pack .bcpuppet"]));
      stepsEl.querySelectorAll("[data-pipe-stage]").forEach((el, idx) => {
        if (labels[idx]) el.textContent = labels[idx];
      });
    }
  };

  const syncExprCards = () => {
    const sel = $("vh-create-expr");
    const wrap = $("vh-expr-cards");
    if (!sel || !wrap) return;
    const cur = sel.value || "full";
    const subLabels = { none: "5 edits", standard: "5 edits + procedural", full: "5 edits · All expressions" };
    wrap.querySelectorAll("button[data-expr]").forEach((btn) => {
      const isSel = btn.dataset.expr === cur;
      btn.classList.toggle("is-selected", isSel);
      btn.setAttribute("aria-checked", String(isSel));
      btn.disabled = Boolean(busy);
      const span = btn.querySelector("span");
      if (span && subLabels[btn.dataset.expr]) span.textContent = subLabels[btn.dataset.expr];
    });
  };

  const setCreatorStep = (step) => {
    creatorStep = step === 2 ? 2 : 1;
    placeWebGLSettings();
    if ($("vh-creator-step1-pane")) $("vh-creator-step1-pane").hidden = creatorStep !== 1;
    if ($("vh-creator-step2-pane")) $("vh-creator-step2-pane").hidden = creatorStep !== 2;
    if ($("vh-source-seg-wrap")) $("vh-source-seg-wrap").hidden = creatorStep !== 1;
    if ($("vh-step-1")) {
      $("vh-step-1").classList.toggle("is-active", creatorStep === 1);
      $("vh-step-1").classList.toggle("is-done", Boolean(draft) && creatorStep === 2);
      $("vh-step-1").setAttribute("aria-current", creatorStep === 1 ? "step" : "false");
    }
    if ($("vh-step-2")) {
      $("vh-step-2").classList.toggle("is-active", creatorStep === 2);
      $("vh-step-2").setAttribute("aria-current", creatorStep === 2 ? "step" : "false");
    }
  };

  const updateRigPipeline = (percent = null, stageText = "") => {
    const label = $("vh-rig-pct-label");
    if (label) {
      label.textContent = typeof percent === "number" ? `${percent}%` : (stageText || (draft ? "Ready" : "Waiting for base"));
    }
    const activeStage = typeof percent === "number"
      ? (percent >= 95 ? 4 : (percent >= 65 ? 3 : (percent >= 25 ? 2 : 1)))
      : 0;
    $("vh-rig-steps")?.querySelectorAll("[data-pipe-stage]").forEach((el) => {
      const idx = Number(el.dataset.pipeStage || 0);
      el.classList.toggle("is-done", activeStage > 0 && idx < activeStage);
      el.classList.toggle("is-active", activeStage > 0 && idx === activeStage);
    });
  };

  const syncCreatorButtons = (statusOverride = null) => {
    const canGpu = Boolean(isGpu?.());
    const baseModelId = $("vh-create-model")?.value || "gpt_image";
    const pipeline = $("vh-create-pipeline")?.value || "compact";
    const sheetModelId = $("vh-create-sheet-model")?.value || "gpt_image_sunburst";
    const step2SheetModelId = $("vh-step2-sheet-model")?.value || sheetModelId;
    const editModelId = pipeline === "nextgen"
      ? "nano_banana"
      : (pipeline === "fast_sheet" ? step2SheetModelId : ($("vh-create-edit-model")?.value || "gpt_image"));
    const { sheets: sheetRig, single, gpt, reuse } = webGLSettings();
    const canBase = isModelUsable(gpt ? "gpt_image" : sheetRig ? "nano_banana" : baseModelId, "base_models");
    const canSheet = isModelUsable(sheetModelId, "fast_sheet_models");
    const canEdit = pipeline === "fast_sheet"
      ? isModelUsable(step2SheetModelId, "fast_sheet_models")
      : isModelUsable(editModelId, "edit_models");
    const isBusy = Boolean(busy);
    if ($("vh-create-cpu-note")) $("vh-create-cpu-note").hidden = canGpu || (canBase && canEdit) || canSheet;
    setCreatorStep(creatorStep);
    const isFastSheet = pipeline === "fast_sheet";
    const fastSheetBtn = $("btn-vh-create-fast-sheet");
    if (fastSheetBtn) {
      fastSheetBtn.hidden = !isFastSheet;
      fastSheetBtn.disabled = !canSheet || isBusy;
      fastSheetBtn.textContent = busy === "fast-sheet"
        ? "Generating 6-in-1 Sheet…"
        : "Create Host (1 Call)";
    }
    const oneClickBtn = $("btn-vh-create-oneclick");
    if (oneClickBtn) {
      oneClickBtn.hidden = isFastSheet;
      oneClickBtn.disabled = !canBase || !canEdit || isBusy;
      oneClickBtn.textContent = busy === "oneclick-base"
        ? (single && !gpt ? "Generating WebGL2 sheet…" : "1/2 Generating Base Portrait…")
        : (busy === "oneclick-build"
          ? (single && !gpt ? "Packing locally…" : "2/2 Auto-Rigging & Packing…")
          : (sheetRig ? (single && !gpt ? "Create Host (1 Call)" : "Create Host (2 Calls)") : "Create Host"));
    }
    const baseBtn = $("btn-vh-create-base");
    if (baseBtn) {
      baseBtn.hidden = isFastSheet;
      baseBtn.disabled = !canBase || isBusy;
      baseBtn.title = single ? (gpt ? "Generate a GPT Image portrait first." : "Generate the full sheet and preview the portrait. Packing is local.") : sheetRig ? "Generate the portrait and body together. Finishing this draft takes one more call." : "Preview the portrait before rigging.";
      baseBtn.textContent = busy === "base"
        ? "Generating Base…"
        : (sheetRig ? (gpt ? "Preview GPT Portrait" : "Preview Sheet (1 Call)") : (draft ? "Regenerate Base" : "Preview Base First"));
    }
    const buildBtn = $("btn-vh-create-build");
    if (buildBtn) {
      const webglBuildLabel = !sheetRig ? "Build WebGL2 Rig (16 images)"
        : single && reuse ? "Pack Saved Sheet Locally"
        : single || reuse ? "Finish WebGL2 Rig (1 Call)" : "Build WebGL2 Rig (2 Calls)";
      buildBtn.disabled = (!canEdit && !(single && reuse)) || isBusy || !draft;
      buildBtn.textContent = (busy === "build" || busy === "oneclick-build")
        ? (pipeline === "nextgen" ? "Building WebGL2 Rig…" : (pipeline === "fast_sheet" ? "Generating & Splitting 6-in-1 Sheet…" : "Auto-Generating Layers & Packing…"))
        : (failedBuildModel === `${pipeline}:${editModelId}`
          ? "Retry Build"
          : (pipeline === "nextgen"
            ? webglBuildLabel
            : (pipeline === "fast_sheet"
              ? "Build Fast 6-in-1 (1 Call)"
              : (pipeline === "compact"
                ? "Build .bcpuppet (5 Edits)"
                : "Build .bcpuppet"))));
      buildBtn.title = failedBuildModel === `${pipeline}:${editModelId}`
        ? "Reuse matching saved layers and regenerate failed or missing ones." : "";
    }
    for (const id of [
      "vh-create-model", "vh-create-edit-model", "vh-create-sheet-model", "vh-step2-sheet-model",
      "vh-create-pipeline", "vh-nextgen-mode", "vh-webgl-size", "vh-webgl-portrait", "vh-create-style", "vh-create-custom-style",
      "vh-create-expr", "vh-create-prompt", "vh-create-ref", "vh-create-upload-base", "vh-create-name", "vh-create-auto-regen",
      "btn-vh-copy-prompt", "btn-vh-copy-prompt-import", "btn-vh-create-media-refresh",
    ]) {
      if ($(id)) $(id).disabled = isBusy;
    }
    if ($("vh-decision-pill") && createConfig) {
      const decOk = Boolean(createConfig.decision_available);
      $("vh-decision-pill").hidden = false;
      $("vh-decision-pill").textContent = decOk ? "Decision 2 active" : "Decision 2 off";
      $("vh-decision-pill").className = `pill mono ${decOk ? "good" : "quiet-pill"}`;
    }
    if ($("vh-custom-style-box")) {
      $("vh-custom-style-box").hidden = ($("vh-create-style")?.value || DEFAULT_STYLE) !== "custom";
    }
    if ($("vh-safezone")) $("vh-safezone").hidden = !showSafeGuides;
    if ($("btn-vh-toggle-guides")) $("btn-vh-toggle-guides").setAttribute("aria-pressed", String(showSafeGuides));
    renderStyleCards();
    syncPipelineUi();
    syncExprCards();
    if (!isBusy) updateRigPipeline(null);
    if (statusOverride !== null && $("vh-create-status")) {
      $("vh-create-status").textContent = statusOverride;
    }
  };

  const applyDraftPreview = (res) => {
    if (!res?.draft) return;
    draft = res.draft;
    failedBuildModel = "";
    if ($("vh-create-preview-img") && res.preview_url) {
      $("vh-create-preview-img").src = res.preview_url;
      $("vh-create-preview-img").hidden = false;
    }
    if ($("vh-create-preview-empty")) $("vh-create-preview-empty").hidden = true;
    if ($("vh-create-status")) $("vh-create-status").textContent = "Base ready ✓";
  };

  const renderMediaGrid = () => {
    const grid = $("vh-create-media-grid");
    if (!grid) return;
    if (!mediaItems.length) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:10px 4px;text-align:center",
        text: "No raster images found in Media library.",
      }));
      return;
    }
    grid.replaceChildren(...mediaItems.map((item) => {
      const sel = item.path === selectedMediaPath;
      return h("button", {
        type: "button",
        class: `vh-media-tile${sel ? " is-selected" : ""}`,
        role: "option",
        "aria-selected": String(sel),
        title: item.caption || item.path,
        onClick: safely(async () => {
          if (busy) return;
          selectedMediaPath = item.path;
          renderMediaGrid();
          const form = new FormData();
          form.append("media_path", item.path);
          form.append("style", $("vh-create-style")?.value || DEFAULT_STYLE);
          busy = "import";
          syncCreatorButtons("Loading image from Media…");
          try {
            const res = await req("POST", "/avatars/create/import-base", form, { form: true });
            applyDraftPreview(res);
            toast?.(res.status || "Base portrait loaded from Media!");
          } catch (err) {
            if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
            throw err;
          } finally {
            busy = "";
            syncCreatorButtons();
          }
        }),
      }, [
        h("img", { src: item.thumb, alt: item.caption || "Media image", loading: "lazy" }),
        h("span", { class: "vh-media-cap", text: item.caption || item.path.split(/[\\/]/).pop() || "Image" }),
      ]);
    }));
  };

  const loadMediaLibrary = async (query = "") => {
    const grid = $("vh-create-media-grid");
    if (grid) {
      grid.replaceChildren(h("div", {
        class: "small muted",
        style: "grid-column:1/-1;padding:10px 4px;text-align:center",
        text: "Loading Media images…",
      }));
    }
    try {
      const res = await req("GET", `/avatars/media?query=${encodeURIComponent((query || "").trim())}&limit=36`);
      mediaItems = Array.isArray(res?.items) ? res.items : [];
      mediaLoaded = true;
      renderMediaGrid();
    } catch {
      mediaItems = [];
      if (grid) {
        grid.replaceChildren(h("div", {
          class: "small muted",
          style: "grid-column:1/-1;padding:10px 4px;text-align:center",
          text: "Media library unavailable here. Use Upload above instead.",
        }));
      }
    }
  };

  const activeRefFile = () => $("vh-create-ref")?.files?.[0] || prefillRefFile || null;

  const clearPrefillRef = () => {
    prefillRefFile = null;
    if ($("vh-prefill-ref-bar")) $("vh-prefill-ref-bar").hidden = true;
    if ($("vh-prefill-ref-img")) $("vh-prefill-ref-img").removeAttribute("src");
    if ($("vh-ref-attach-label")) $("vh-ref-attach-label").textContent = "Add Reference Photo";
    if ($("vh-create-mode-badge") && sourceMode === "generate") {
      $("vh-create-mode-badge").textContent = activeRefFile() ? "I2I Reference" : "T2I";
    }
  };

  const applyCreatePrefill = async (prefill, { force = false } = {}) => {
    if (!prefill || (prefillApplied && !force)) return;
    prefillApplied = true;
    if (prefill.name && $("vh-create-name") && (force || !$("vh-create-name").value.trim())) {
      $("vh-create-name").value = prefill.name.slice(0, 60);
    }
    if (prefill.prompt !== undefined && $("vh-create-prompt") && (force || !$("vh-create-prompt").value.trim())) {
      $("vh-create-prompt").value = prefill.prompt;
    }
    if (prefill.style) {
      pendingPrefillStyle = prefill.style;
      const sel = $("vh-create-style");
      if (sel && Array.from(sel.options).some((o) => o.value === prefill.style)) {
        sel.value = prefill.style;
        renderStyleCards();
      }
    }
    if (prefill.refUrl && isSafeSameOriginPath(prefill.refUrl)) {
      const bar = $("vh-prefill-ref-bar");
      const thumb = $("vh-prefill-ref-img");
      const label = $("vh-prefill-ref-label");
      const srcTag = prefill.source ? ` from ${prefill.source}` : "";
      const nameTag = prefill.name ? ` · ${prefill.name}` : "";
      if (thumb) thumb.src = prefill.refUrl;
      if (label) label.textContent = `Loading reference${srcTag}${nameTag}…`;
      if (bar) bar.hidden = false;
      try {
        const res = await fetch(prefill.refUrl, { credentials: "same-origin" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        const mime = blob.type || "image/png";
        const ext = mime.includes("jpeg") ? "jpg" : (mime.includes("webp") ? "webp" : "png");
        const safeName = (prefill.name || "character").replace(/[^\w\u4e00-\u9fff-]+/g, "_").slice(0, 40) || "character";
        const file = new File([blob], `${safeName}_ref.${ext}`, { type: mime });
        prefillRefFile = file;
        try {
          if (typeof DataTransfer === "function" && $("vh-create-ref")) {
            const dt = new DataTransfer();
            dt.items.add(file);
            $("vh-create-ref").files = dt.files;
          }
        } catch { /* fallback uses prefillRefFile directly */ }
        if (label) label.textContent = `Reference image${srcTag}${nameTag}`;
        if ($("vh-create-mode-badge") && sourceMode === "generate") {
          $("vh-create-mode-badge").textContent = "I2I Reference";
        }
      } catch {
        clearPrefillRef();
      }
    }
    syncCreatorButtons();
  };

  const setSourceMode = (mode) => {
    sourceMode = mode === "import" ? "import" : "generate";
    $("vh-create-source-seg")?.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.src === sourceMode));
    });
    if ($("vh-create-panel-generate")) $("vh-create-panel-generate").hidden = sourceMode !== "generate";
    if ($("vh-create-panel-import")) $("vh-create-panel-import").hidden = sourceMode !== "import";
    if ($("vh-create-mode-badge")) {
      if (sourceMode === "import") {
        $("vh-create-mode-badge").textContent = "Upload / Media";
      } else {
        $("vh-create-mode-badge").textContent = activeRefFile() ? "I2I Reference" : "T2I";
      }
    }
    if (sourceMode === "import" && !mediaLoaded) {
      loadMediaLibrary($("vh-create-media-search")?.value || "");
    }
  };

  const copyPrompt = async ({ forceI2i = null } = {}) => {
    const prompt = ($("vh-create-prompt")?.value || "").trim();
    const style = $("vh-create-style")?.value || DEFAULT_STYLE;
    const customStyle = ($("vh-create-custom-style")?.value || "").trim();
    const hasRef = forceI2i !== null ? Boolean(forceI2i) : Boolean(activeRefFile());
    const res = await req("POST", "/avatars/create/prompt", {
      prompt,
      style,
      custom_style: customStyle,
      has_reference: hasRef,
    });
    if (!res?.prompt) throw new Error("Could not assemble base portrait prompt.");
    await copyText(res.prompt);
    toast?.("Base portrait prompt copied! Generate externally, then upload or select from Media.");
  };

  const bindOnce = () => {
    if (initialized) return;
    initialized = true;

    liveTalk = initVirtualHostLive({
      apiBase,
      req,
      waitForVhRun,
      toast,
      isGpu,
      getSelectedHost: () => hosts.findAvatar(selectedId),
      getCatalog: () => hosts.getCatalog(),
      selectHostById: (id) => selectHost(id),
      getStagePreview: () => ensureStage(),
    });
    liveTalk.init();

    document.querySelectorAll?.("[data-vh-expr]")?.forEach((btn) => {
      btn.addEventListener("click", () => {
        const expr = btn.dataset.vhExpr;
        const pv = ensureStage();
        if (!pv) return;
        if (expr === "nod") pv.triggerReaction("", 0.6, -9);
        else pv.triggerReaction(expr, 1.8, expr === "surprised" ? 6 : -3);
      });
    });

    req("GET", "/avatars/create/config").then((cfg) => {
      createConfig = cfg || null;
      if (cfg?.base_system_prompt && $("vh-create-sysprompt")) {
        $("vh-create-sysprompt").textContent = cfg.base_system_prompt;
      }
      if (Array.isArray(cfg?.base_models) && $("vh-create-model")) {
        $("vh-create-model").replaceChildren(...cfg.base_models.map((m) =>
          h("option", { value: m.id, selected: m.id === cfg.default_base_model, text: m.label }),
        ));
      }
      if (Array.isArray(cfg?.edit_models)) {
        for (const selId of ["vh-create-edit-model", "vh-layers-edit-model"]) {
          if ($(selId)) {
            const workbench = selId === "vh-layers-edit-model";
            const selected = workbench ? $(selId).value : cfg.default_edit_model;
            const options = cfg.edit_models.map((m) =>
              h("option", { value: m.id, selected: m.id === selected, text: m.label }),
            );
            if (workbench) {
              options.unshift(h("option", { value: "", text: "Auto · Nano Banana 3 for partmap", selected: !selected }));
            }
            $(selId).replaceChildren(...options);
          }
        }
      }
      if (Array.isArray(cfg?.fast_sheet_models)) {
        for (const selId of ["vh-create-sheet-model", "vh-step2-sheet-model"]) {
          if ($(selId)) {
            $(selId).replaceChildren(...cfg.fast_sheet_models.map((m) =>
              h("option", { value: m.id, selected: m.id === cfg.default_fast_sheet_model, text: m.label }),
            ));
          }
        }
      }
      if ($("vh-fast-sheet-upscale-wrap")) {
        $("vh-fast-sheet-upscale-wrap").hidden = !cfg?.upscale_available;
      }
      if (Array.isArray(cfg?.upscale_models)) {
        const defUp = cfg.default_upscale_model || "Kandinsky ImageSR 2x";
        for (const selId of ["vh-manage-upscale-model", "vh-layers-upscale-model"]) {
          if ($(selId)) {
            $(selId).replaceChildren(...cfg.upscale_models.map((m) =>
              h("option", { value: m.id, selected: m.id === defUp, text: m.label }),
            ));
            $(selId).value = defUp;
          }
        }
        syncLayersUi();
      }
      if (Array.isArray(cfg?.styles) && $("vh-create-style")) {
        const curStyle = (pendingPrefillStyle && cfg.styles.some((s) => s.id === pendingPrefillStyle))
          ? pendingPrefillStyle
          : ($("vh-create-style").value || DEFAULT_STYLE);
        pendingPrefillStyle = "";
        $("vh-create-style").replaceChildren(...cfg.styles.map((s) =>
          h("option", { value: s.id, selected: s.id === curStyle, text: s.label }),
        ));
        renderStyleCards();
      }
      if (cfg?.default_pipeline && $("vh-create-pipeline")) {
        $("vh-create-pipeline").value = cfg.default_pipeline;
      }
      if (cfg?.default_expression_preset && $("vh-create-expr")) {
        $("vh-create-expr").value = cfg.default_expression_preset;
      }
      syncPipelineUi();
      syncExprCards();
      syncCreatorButtons();
      if (layersData) {
        syncLayersUi();
        renderLayersGrid();
      }
    }).catch(() => {});

    $("btn-vh-compact")?.addEventListener("click", safely(async (e) => {
      const button = e.currentTarget;
      const status = $("vh-compact-status");
      const errors = $("vh-compact-errors");
      button.disabled = true;
      errors.hidden = true;
      status.textContent = "Checking host library…";
      try {
        const { run } = await req("POST", "/avatars/compact");
        const done = await waitForVhRun(run.id, (current) => {
          status.textContent = current.status;
        });
        const { ready, total, generated, reused, failures } = done.result;
        status.textContent = `${ready}/${total} hosts ready · ${generated} textures generated · ${reused} reused`;
        errors.hidden = !failures.length;
        errors.querySelector("ul").replaceChildren(...failures.map(({ name, error }) =>
          h("li", { text: `${name} — ${error}` })));
      } catch (err) {
        status.textContent = err.message || "Could not check compact textures.";
        throw err;
      } finally {
        button.disabled = false;
      }
    }));

    $("vh-filter-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-filter]");
      if (!btn) return;
      filter = btn.dataset.filter;
      $("vh-filter-seg").querySelectorAll("button").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.filter === filter));
      });
      renderGallery();
    });

    $("vh-search")?.addEventListener("input", (e) => {
      searchQuery = e.target.value || "";
      renderGallery();
    });

    // Resizable Host Cast / Preview Stage split (persisted in localStorage)
    (() => {
      const ws = $("virtual-hosts-workspace");
      const splitter = $("vh-workspace-splitter");
      if (!ws || !splitter) return;
      const STORAGE_KEY = "h3_vh_stage_width_px";
      const MIN_STAGE = 320;
      const MIN_LEFT = 360;
      const clampStage = (px) => {
        const wsW = ws.getBoundingClientRect?.().width || window.innerWidth || 1280;
        const maxStage = Math.max(MIN_STAGE + 40, Math.round(wsW - MIN_LEFT - 18));
        return Math.max(MIN_STAGE, Math.min(maxStage, Math.round(px)));
      };
      const applyStageWidth = (px, { persist = false } = {}) => {
        if (px === null) {
          ws.style.removeProperty("--vh-stage-width");
          if (persist) {
            try { localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
          }
          return;
        }
        const clamped = clampStage(px);
        ws.style.setProperty("--vh-stage-width", `${clamped}px`);
        if (persist) {
          try { localStorage.setItem(STORAGE_KEY, String(clamped)); } catch { /* ignore */ }
        }
      };
      try {
        const saved = Number(localStorage.getItem(STORAGE_KEY));
        if (Number.isFinite(saved) && saved >= MIN_STAGE) {
          ws.style.setProperty("--vh-stage-width", `${Math.round(saved)}px`);
        }
      } catch { /* ignore */ }

      let dragging = false;
      let lastPx = null;
      const onMove = (e) => {
        if (!dragging) return;
        const rect = ws.getBoundingClientRect();
        lastPx = clampStage(rect.right - e.clientX);
        applyStageWidth(lastPx);
      };
      const stopDrag = () => {
        if (!dragging) return;
        dragging = false;
        splitter.classList.remove("is-dragging");
        document.body?.classList.remove("vh-resizing");
        if (lastPx !== null) applyStageWidth(lastPx, { persist: true });
      };
      splitter.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.pointerType === "mouse") return;
        e.preventDefault();
        dragging = true;
        lastPx = null;
        splitter.classList.add("is-dragging");
        document.body?.classList.add("vh-resizing");
        try { splitter.setPointerCapture?.(e.pointerId); } catch { /* ignore */ }
      });
      splitter.addEventListener("pointermove", onMove);
      splitter.addEventListener("pointerup", stopDrag);
      splitter.addEventListener("pointercancel", stopDrag);
      splitter.addEventListener("dblclick", () => applyStageWidth(null, { persist: true }));
      splitter.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home") return;
        e.preventDefault();
        if (e.key === "Home") {
          applyStageWidth(null, { persist: true });
          return;
        }
        const cur = ws.querySelector?.(".vh-col-right")?.getBoundingClientRect?.().width || 440;
        const delta = e.key === "ArrowLeft" ? 24 : -24;
        applyStageWidth(cur + delta, { persist: true });
      });
    })();

    $("vh-backdrop-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-backdrop]");
      if (!btn) return;
      stageBackdrop = btn.dataset.backdrop;
      $("vh-backdrop-seg").querySelectorAll("button").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.backdrop === stageBackdrop));
      });
      if ($("vh-stage-box")) $("vh-stage-box").dataset.backdrop = stageBackdrop;
    });

    for (const id of ["vh-nextgen-mode", "vh-webgl-size", "vh-webgl-portrait"]) {
      $(id)?.addEventListener("change", () => syncCreatorButtons());
    }
    $("vh-pipeline-cards")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-pipeline]");
      if (!btn || busy) return;
      if ($("vh-create-pipeline")) $("vh-create-pipeline").value = btn.dataset.pipeline;
      syncCreatorButtons();
    });

    $("vh-quick-mode-cards")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-quick-mode]");
      if (!btn || busy) return;
      const sel = $("vh-create-pipeline");
      if (sel) sel.value = btn.dataset.quickMode === "rig" ? "compact" : btn.dataset.quickMode;
      syncCreatorButtons();
    });

    $("vh-expr-cards")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-expr]");
      if (!btn || busy) return;
      if ($("vh-create-expr")) $("vh-create-expr").value = btn.dataset.expr;
      syncExprCards();
    });

    $("btn-vh-upload")?.addEventListener("click", () => $("vh-upload-input")?.click());
    $("vh-upload-input")?.addEventListener("change", safely(async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      const form = new FormData();
      form.append("file", file);
      const res = await req("POST", "/avatars/upload", form, { form: true });
      hosts.setCatalog(res.avatars);
      await selectHost(res.avatar?.id || hosts.getCatalog()[0]?.id || "");
      toast?.(res.status || "Imported custom .bcpuppet virtual host.");
    }));

    const layerModel = key => $("vh-layers-edit-model")?.value ||
      (key === "partmap" ? "nano_banana" : createConfig?.default_edit_model || "gpt_image");
    const canEditLayer = key => isModelUsable(layerModel(key), "edit_models");
    const syncLayersUi = (statusOverride = null) => {
      const canRegen = [...layersSelected].every(canEditLayer);
      if ($("btn-close-vh-layers")) $("btn-close-vh-layers").disabled = layersBusy;
      const hasSrc = Boolean(layersData?.has_sources);
      const isDirty = Boolean(layersData?.dirty);
      const flaggedEditable = (layersData?.layers || []).filter((l) => l.editable && l.flagged);
      const flaggedCuts = (layersData?.cuts || []).filter((c) => c.flagged);
      const flaggedTotal = Math.max(Number(layersData?.flagged_count || 0), flaggedEditable.length, flaggedCuts.length);
      if (flaggedTotal === 0 && layersCat === "flagged") layersCat = "all";
      if ($("btn-vh-layers-cat-flagged")) {
        $("btn-vh-layers-cat-flagged").hidden = flaggedTotal === 0;
        $("btn-vh-layers-cat-flagged").textContent = flaggedTotal ? `Flagged (${flaggedTotal})` : "Flagged";
      }
      if ($("btn-vh-layers-select-flagged")) {
        $("btn-vh-layers-select-flagged").hidden = !hasSrc || flaggedEditable.length === 0;
        $("btn-vh-layers-select-flagged").disabled = layersBusy || flaggedEditable.length === 0;
        $("btn-vh-layers-select-flagged").textContent = `Select Flagged (${flaggedEditable.length})`;
      }
      if ($("vh-layers-cpu-note")) $("vh-layers-cpu-note").hidden = !hasSrc || (canEditLayer("partmap") && canEditLayer(""));
      if ($("vh-layers-dirty-pill")) $("vh-layers-dirty-pill").hidden = !isDirty;
      if ($("vh-layers-regen-bar")) $("vh-layers-regen-bar").hidden = !hasSrc;
      const rebundleBtn = $("btn-vh-layers-rebundle");
      if (rebundleBtn) {
        rebundleBtn.hidden = !hasSrc;
        rebundleBtn.disabled = layersBusy || !hasSrc;
        rebundleBtn.textContent = layersBusy
          ? "Working…"
          : (isDirty ? "Rebundle .bcpuppet *" : "Rebundle .bcpuppet");
      }
      const selBtn = $("btn-vh-layers-regen-sel");
      if (selBtn) {
        const cnt = layersSelected.size;
        selBtn.disabled = !canRegen || layersBusy || cnt === 0;
        selBtn.textContent = layersBusy ? "Regenerating…" : `Regenerate Selected (${cnt})`;
      }
      if ($("btn-vh-layers-clear")) $("btn-vh-layers-clear").disabled = layersBusy || layersSelected.size === 0;
      if ($("vh-layers-note")) $("vh-layers-note").disabled = layersBusy;
      if ($("vh-layers-edit-model")) $("vh-layers-edit-model").disabled = layersBusy;
      const canUpscaleLayers = Boolean(hasSrc && layersData?.pipeline !== "nextgen");
      const _upOk = (modelId) => {
        if (isGpu?.()) return true;
        const list = createConfig?.upscale_models;
        if (Array.isArray(list) && list.length) {
          const chosen = modelId || createConfig?.default_upscale_model || "";
          const entry = list.find((m) => m.id === chosen);
          return entry ? Boolean(entry.available) : Boolean(createConfig?.upscale_available);
        }
        return Boolean(createConfig?.upscale_available);
      };
      const layersUpOk = _upOk($("vh-layers-upscale-model")?.value);
      const manageUpOk = _upOk($("vh-manage-upscale-model")?.value);
      if ($("vh-layers-upscale-bar")) $("vh-layers-upscale-bar").hidden = !canUpscaleLayers;
      if ($("vh-layers-dims-pill")) {
        const hasDims = Boolean(layersData?.width && layersData?.height);
        $("vh-layers-dims-pill").hidden = !hasDims;
        if (hasDims) $("vh-layers-dims-pill").textContent = `${layersData.width}×${layersData.height}`;
      }
      if ($("vh-layers-upscale-model")) $("vh-layers-upscale-model").disabled = layersBusy || !canUpscaleLayers;
      if ($("btn-vh-layers-upscale")) {
        $("btn-vh-layers-upscale").disabled = layersBusy || !canUpscaleLayers || !layersUpOk;
        $("btn-vh-layers-upscale").textContent = layersBusy ? "Upscaling…" : "Upscale All Layers & Rebundle";
        $("btn-vh-layers-upscale").title = layersUpOk
          ? "Upscale all saved source layers and rebundle .bcpuppet."
          : "Selected upscaler requires Studio GPU. Choose Kandinsky ImageSR Flash 2x or 4x on local Workshop GPU.";
      }
      if ($("btn-vh-manage-upscale")) {
        const curItem = hosts.findAvatar(selectedId);
        const curCanUp = Boolean(curItem && curItem.source === "custom" && curItem.has_sources && curItem.rig_type !== "mesh_webgl2");
        $("btn-vh-manage-upscale").disabled = layersBusy || !curCanUp || !manageUpOk;
        $("btn-vh-manage-upscale").textContent = layersBusy ? "Upscaling…" : "Upscale & Rebundle";
        $("btn-vh-manage-upscale").title = manageUpOk
          ? "Upscale all saved source layers (e.g. 6 Fast 6-in-1 panels) on GPU and rebundle .bcpuppet."
          : "Selected upscaler requires Studio GPU. Choose Kandinsky ImageSR Flash 2x or 4x on local Workshop GPU.";
      }
      if ($("vh-manage-upscale-model")) $("vh-manage-upscale-model").disabled = layersBusy;
      $("vh-layers-tab-seg")?.querySelectorAll("button[data-tab]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.tab === layersTab));
        if (b.dataset.tab === "sources") b.disabled = !hasSrc;
      });
      if ($("vh-layers-hint")) {
        $("vh-layers-hint").textContent = layersTab === "cuts"
          ? "Inspect transparent .bcpuppet cuts (checkerboard shows alpha & green edges). Regenerate any bad layer, then click Rebundle .bcpuppet when all look good."
          : "Raw source edits used to build .bcpuppet. Regenerating updates the raw layer without rebundling—click Rebundle .bcpuppet when ready.";
      }
      if (statusOverride !== null && $("vh-layers-status")) {
        $("vh-layers-status").textContent = statusOverride;
      }
    };

    const runRegenerateLayers = async (keys, { noteOverride = "" } = {}) => {
      if (layersBusy || !layersData?.avatar_id || !keys?.length) return;
      const avatarId = layersData.avatar_id;
      const typedNote = ($("vh-layers-note")?.value || "").trim();
      const customNote = typedNote || String(noteOverride || "").trim();
      const editModel = layerModel(keys.length === 1 ? keys[0] : "");
      layersBusy = true;
      syncLayersUi(`Regenerating ${keys.length} layer${keys.length > 1 ? "s" : ""}…`);
      renderLayersGrid();
      try {
        const started = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/regenerate`, {
          layers: keys,
          custom_note: customNote,
          edit_model: editModel,
          auto_partmap: !$("vh-layers-edit-model")?.value,
          rebundle: false,
        });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Regenerating…";
          const pct = typeof r?.progress?.percent === "number" ? ` (${r.progress.percent}%)` : "";
          if ($("vh-layers-status")) $("vh-layers-status").textContent = `${st}${pct}`;
        });
        const res = done?.result || {};
        hosts.setCatalog(res.avatars);
        if (res.layers) layersData = res.layers;
        if ($("btn-vh-upgrade") && selectedId === avatarId && layersData?.dirty) {
          $("btn-vh-upgrade").hidden = true;
        }
        layersSelected.clear();
        focusedLayerKey = keys[0];
        layersTab = "sources";
        syncLayersUi("Regenerated · click Rebundle .bcpuppet when ready");
        toast?.(res.status || "Layer(s) regenerated! Click Rebundle .bcpuppet when ready.");
      } catch (err) {
        syncLayersUi(err.message || "Regeneration failed");
        throw err;
      } finally {
        layersBusy = false;
        syncLayersUi();
        renderLayersGrid();
      }
    };

    const runRebundle = async () => {
      if (layersBusy || !layersData?.avatar_id || !layersData?.has_sources) return;
      const avatarId = layersData.avatar_id;
      layersBusy = true;
      syncLayersUi("Re-slicing & rebundling .bcpuppet…");
      renderLayersGrid();
      try {
        const res = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/rebundle`, {});
        hosts.setCatalog(res.avatars);
        if (res.layers) layersData = res.layers;
        await selectHost(avatarId, { forceReload: true, showAutoFixesOnce: true });
        layersTab = "cuts";
        syncLayersUi("Rebundled ✓");
        toast?.(res.status || "Rebundled .bcpuppet!");
      } catch (err) {
        syncLayersUi(err.message || "Rebundle failed");
        throw err;
      } finally {
        layersBusy = false;
        syncLayersUi();
        renderLayersGrid();
      }
    };

    const runUpscaleAvatar = async (avatarId, upscaleModel) => {
      if (layersBusy || !avatarId) return;
      const model = String(upscaleModel || createConfig?.default_upscale_model || "Kandinsky ImageSR 2x").trim();
      layersBusy = true;
      syncLayersUi(`Upscaling source layers with ${model}…`);
      if (layersData?.avatar_id === avatarId) renderLayersGrid();
      try {
        const started = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/upscale`, {
          upscale_model: model,
        });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || `Upscaling with ${model}…`;
          const pctNum = typeof r?.progress?.percent === "number" ? r.progress.percent : null;
          const pct = pctNum !== null ? ` (${pctNum}%)` : "";
          const label = `${st}${pct}`;
          if ($("vh-layers-status")) $("vh-layers-status").textContent = label;
          const shortMatch = String(st).match(/\b(\d+\/\d+)\b/);
          const btnText = shortMatch
            ? `Upscaling ${shortMatch[1]}${pct}…`
            : (pctNum !== null ? `Upscaling${pct}…` : "Upscaling…");
          if ($("btn-vh-layers-upscale")) $("btn-vh-layers-upscale").textContent = btnText;
          if ($("btn-vh-manage-upscale")) $("btn-vh-manage-upscale").textContent = btnText;
        });
        const res = done?.result || {};
        hosts.setCatalog(res.avatars);
        if (res.layers && layersData?.avatar_id === avatarId) {
          layersData = res.layers;
          layersTab = "cuts";
        }
        if (selectedId === avatarId) {
          await selectHost(avatarId, { forceReload: true, showAutoFixesOnce: true });
        } else {
          window.H3PodcastAvatar?.invalidatePuppet?.(avatarId);
        }
        syncLayersUi("Upscaled & rebundled ✓");
        toast?.(res.status || `Upscaled & rebundled with ${model}!`);
      } catch (err) {
        syncLayersUi(err.message || "Avatar upscale failed");
        throw err;
      } finally {
        layersBusy = false;
        syncLayersUi();
        if (layersData?.avatar_id === avatarId) renderLayersGrid();
      }
    };

    const updateLoupe = (info) => {
      if (!$("vh-layer-loupe")) return;
      const stage = $("vh-loupe-stage");
      const img = $("vh-loupe-img");
      const empty = $("vh-loupe-empty");
      const useChecker = loupeBg === "checker";
      if (stage) stage.classList.toggle("is-checker", useChecker);
      $("vh-loupe-bg-seg")?.querySelectorAll("button[data-loupe-bg]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.loupeBg === loupeBg));
      });
      if ($("vh-loupe-tag")) {
        $("vh-loupe-tag").textContent = layersTab === "cuts" ? "CUT" : "SOURCE";
      }
      if (!info) {
        if ($("vh-loupe-title")) $("vh-loupe-title").textContent = "Cut Loupe";
        if ($("vh-loupe-meta")) $("vh-loupe-meta").textContent = "Click any layer card to inspect";
        if ($("vh-loupe-dims")) $("vh-loupe-dims").hidden = true;
        if ($("vh-loupe-key")) $("vh-loupe-key").textContent = "—";
        if ($("vh-loupe-tex")) $("vh-loupe-tex").textContent = "—";
        if ($("vh-loupe-flag-box")) $("vh-loupe-flag-box").hidden = true;
        if (img) img.hidden = true;
        if (empty) empty.hidden = false;
        return;
      }
      if ($("vh-loupe-title")) $("vh-loupe-title").textContent = info.label || info.key;
      if ($("vh-loupe-meta")) $("vh-loupe-meta").textContent = layersTab === "cuts" ? "Bundled .bcpuppet cut" : "Raw source layer";
      if ($("vh-loupe-dims")) {
        $("vh-loupe-dims").hidden = !info.dims;
        $("vh-loupe-dims").textContent = info.dims || "";
      }
      if ($("vh-loupe-key")) $("vh-loupe-key").textContent = info.key || "—";
      if ($("vh-loupe-tex")) $("vh-loupe-tex").textContent = info.tex || "—";
      if ($("vh-loupe-flag-box")) {
        const isFlagged = Boolean(info.flagged);
        $("vh-loupe-flag-box").hidden = !isFlagged;
        if ($("vh-loupe-flag-reason")) {
          $("vh-loupe-flag-reason").textContent = info.flagReason || "Flagged by Smart Slice QC for regeneration.";
        }
        if ($("btn-vh-loupe-use-note")) {
          $("btn-vh-loupe-use-note").hidden = !info.suggestedNote;
          $("btn-vh-loupe-use-note").dataset.note = info.suggestedNote || "";
        }
      }
      if (img && info.imageUrl) {
        if (img.dataset.url !== info.imageUrl) {
          img.dataset.url = info.imageUrl;
          img.src = info.imageUrl;
        }
        img.alt = info.label || "Focused layer";
        img.hidden = false;
        if (empty) empty.hidden = true;
      } else {
        if (img) {
          img.hidden = true;
          delete img.dataset.url;
        }
        if (empty) empty.hidden = false;
      }
    };

    const layerImgUrl = (url, rev, small = false) => {
      if (!url) return "";
      const params = new URLSearchParams();
      if (rev) params.set("v", rev);
      if (small) params.set("size", "small");
      return params.size ? `${url}?${params}` : url;
    };

    const resetLayersGridDom = () => {
      const grid = $("vh-layers-grid");
      layerCardNodes.clear();
      layersEmptyNode = null;
      layersDomAvatarId = "";
      grid?.replaceChildren();
    };

    const ensureLayersEmptyNode = (grid) => {
      if (!layersEmptyNode) {
        layersEmptyNode = h("div", {
          class: "small muted",
          style: "grid-column:1/-1;padding:24px;text-align:center",
          hidden: true,
        });
        grid.appendChild(layersEmptyNode);
      }
      return layersEmptyNode;
    };

    const syncCardThumb = (entry, url, label, missingText) => {
      if (url) {
        if (!entry.img) {
          entry.img = h("img", { alt: label, loading: "lazy", decoding: "async", crossorigin: "anonymous" });
          entry.thumb.replaceChildren(entry.img);
          entry.missingSpan = null;
        }
        if (entry.img.dataset.url !== url) {
          entry.img.dataset.url = url;
          entry.img.src = url;
        }
        entry.img.alt = label;
      } else {
        if (!entry.missingSpan) {
          entry.missingSpan = h("span", { class: "small muted", text: missingText });
          entry.thumb.replaceChildren(entry.missingSpan);
          entry.img = null;
        } else {
          entry.missingSpan.textContent = missingText;
        }
      }
    };

    const matchesLayerCat = (keyOrId, label = "", flagged = false) => {
      if (layersCat === "all") return true;
      if (layersCat === "flagged") return Boolean(flagged);
      const hay = `${keyOrId || ""} ${label || ""}`.toLowerCase();
      if (layersCat === "mouths") return hay.includes("mouth") || hay.includes("lip") || hay.includes("viseme");
      if (layersCat === "eyes") return hay.includes("eye") || hay.includes("lid") || hay.includes("blink") || hay.includes("brow");
      if (layersCat === "expr") return hay.includes("expr") || hay.includes("smile") || hay.includes("surpris") || hay.includes("shy") || hay.includes("angry") || hay.includes("sad");
      return true;
    };

    const renderLayersGrid = () => {
      const grid = $("vh-layers-grid");
      if (!grid) return;
      const hasSrc = Boolean(layersData?.has_sources);
      $("vh-layers-cat-seg")?.querySelectorAll("button[data-cat]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.cat === layersCat));
      });
      if (!layersData) {
        updateLoupe(null);
        return;
      }

      if (layersDomAvatarId !== layersData.avatar_id) {
        resetLayersGridDom();
        layersDomAvatarId = layersData.avatar_id || "";
      }

      const cuts = layersTab === "cuts" ? (layersData.cuts || []).filter(
        c => matchesLayerCat(c.id || c.role, c.label, c.flagged)
      ) : [];
      const layers = layersTab === "sources" ? (layersData.layers || []).filter(
        l => matchesLayerCat(l.key, l.label, l.flagged)
      ) : [];
      const activeKeys = new Set();

      for (const cut of cuts) {
        const nodeKey = `cuts:${cut.texture}`;
        activeKeys.add(nodeKey);
        const srcKey = cut.source_key || "";
        const cutFocusId = cut.texture;
        const canRegen = Boolean(hasSrc && srcKey);
        const useSmallCut = Number(cut.w || 0) > 512 || Number(cut.h || 0) > 512;
        const imgUrl = layerImgUrl(cut.image_url, cut.rev, useSmallCut);
        let entry = layerCardNodes.get(nodeKey);
        if (!entry) {
          const titleEl = h("span");
          const flagBadge = h("span", { class: "pill warn vh-flag-pill", text: "Flagged", hidden: true });
          const dimsEl = h("span", { class: "small muted mono" });
          const thumb = h("button", {
            type: "button",
            class: "vh-layer-thumb is-checker",
            onClick: () => {
              focusedLayerKey = entry.focusId;
              renderLayersGrid();
            },
          });
          const keyEl = h("span", { class: "small muted mono" });
          const regenBtn = h("button", {
            type: "button",
            class: "btn compact",
            onClick: safely(() => entry.srcKey && runRegenerateLayers([entry.srcKey], { noteOverride: entry.suggestedNote || "" })),
          });
          const el = h("div", { class: "vh-layer-card" }, [
            h("div", { class: "vh-layer-head" }, [titleEl, flagBadge, dimsEl]),
            thumb,
            h("div", { class: "vh-layer-actions" }, [keyEl, regenBtn]),
          ]);
          entry = {
            kind: "cuts",
            el,
            titleEl,
            flagBadge,
            dimsEl,
            thumb,
            keyEl,
            regenBtn,
            img: null,
            missingSpan: null,
            focusId: cutFocusId,
            srcKey,
            suggestedNote: "",
          };
          layerCardNodes.set(nodeKey, entry);
          grid.appendChild(el);
        }
        entry.focusId = cutFocusId;
        entry.srcKey = srcKey;
        entry.suggestedNote = cut.suggested_note || "";
        entry.el.classList.toggle("is-flagged", Boolean(cut.flagged));
        entry.flagBadge.hidden = !cut.flagged;
        entry.flagBadge.title = cut.flag_reason || "Flagged by Smart Slice QC for regeneration";
        entry.titleEl.textContent = cut.label;
        entry.titleEl.title = cut.flagged && cut.flag_reason ? `${cut.label} — ${cut.flag_reason}` : `${cut.label} (${cut.texture})`;
        entry.dimsEl.textContent = `${cut.w}×${cut.h}`;
        entry.thumb.setAttribute("aria-label", `Inspect ${cut.label}`);
        syncCardThumb(entry, imgUrl, cut.label, "Missing");
        entry.keyEl.textContent = srcKey || cut.id;
        entry.keyEl.title = cut.texture || "";
        entry.regenBtn.hidden = !canRegen;
        entry.regenBtn.disabled = layersBusy || !canEditLayer(srcKey);
        entry.regenBtn.textContent = cut.flagged ? "Fix · Regen" : "Regen";
        entry.regenBtn.title = cut.flagged && cut.flag_reason
          ? `Flagged: ${cut.flag_reason} — click to regenerate '${srcKey}' with suggested repair note.`
          : `Regenerate raw '${srcKey}' source layer (does not rebundle until you click Rebundle .bcpuppet)`;
      }

      for (const layer of layers) {
        const nodeKey = `sources:${layer.key}`;
        activeKeys.add(nodeKey);
        const isEditable = Boolean(layer.editable);
        const imgUrl = layer.exists ? layerImgUrl(layer.image_url, layer.rev, true) : "";
        let entry = layerCardNodes.get(nodeKey);
        if (!entry) {
          const cb = h("input", { type: "checkbox" });
          cb.addEventListener("change", () => {
            if (cb.checked) layersSelected.add(entry.layerKey);
            else layersSelected.delete(entry.layerKey);
            focusedLayerKey = entry.layerKey;
            syncLayersUi();
            renderLayersGrid();
          });
          const labelSpan = h("span");
          const flagBadge = h("span", { class: "pill warn vh-flag-pill", text: "Flagged", hidden: true });
          const headEl = h("div", { class: "vh-layer-head" }, [
            isEditable ? h("label", {}, [cb, labelSpan]) : labelSpan,
            flagBadge,
          ]);
          const thumb = h("button", {
            type: "button",
            class: "vh-layer-thumb",
            onClick: () => {
              focusedLayerKey = entry.layerKey;
              renderLayersGrid();
            },
          });
          const keyEl = h("span", { class: "small muted mono" });
          const regenBtn = isEditable
            ? h("button", {
                type: "button",
                class: "btn compact",
                onClick: safely(() => runRegenerateLayers([entry.layerKey], { noteOverride: entry.suggestedNote || "" })),
              })
            : null;
          const basePill = isEditable ? null : h("span", { class: "pill quiet-pill", text: "Base" });
          const el = h("div", {
            class: `vh-layer-card${!isEditable ? " is-reference" : ""}`,
          }, [
            headEl,
            thumb,
            h("div", { class: "vh-layer-actions" }, [keyEl, regenBtn || basePill]),
          ]);
          entry = {
            kind: "sources",
            el,
            cb: isEditable ? cb : null,
            labelSpan,
            flagBadge,
            thumb,
            keyEl,
            regenBtn,
            img: null,
            missingSpan: null,
            layerKey: layer.key,
            suggestedNote: "",
          };
          layerCardNodes.set(nodeKey, entry);
          grid.appendChild(el);
        }
        entry.layerKey = layer.key;
        entry.suggestedNote = layer.suggested_note || "";
        entry.el.classList.toggle("is-flagged", Boolean(layer.flagged));
        entry.flagBadge.hidden = !layer.flagged;
        entry.flagBadge.title = layer.flag_reason || "Flagged by Smart Slice QC for regeneration";
        entry.labelSpan.textContent = layer.label;
        entry.labelSpan.title = layer.flagged && layer.flag_reason ? `${layer.label} — ${layer.flag_reason}` : layer.label;
        entry.thumb.setAttribute("aria-label", `Inspect ${layer.label}`);
        syncCardThumb(entry, imgUrl, layer.label, "Not generated yet");
        entry.keyEl.textContent = layer.key;
        if (entry.cb) {
          entry.cb.checked = layersSelected.has(layer.key);
          entry.cb.disabled = layersBusy || !canEditLayer(layer.key);
        }
        if (entry.regenBtn) {
          entry.regenBtn.disabled = layersBusy || !canEditLayer(layer.key);
          entry.regenBtn.textContent = layer.exists ? (layer.flagged ? "Fix · Regen" : "Regenerate") : "+ Generate";
        }
      }

      for (const [nodeKey, entry] of layerCardNodes.entries()) {
        if (!activeKeys.has(nodeKey)) {
          entry.el.remove();
          layerCardNodes.delete(nodeKey);
        }
      }
      // Restore catalog order when a filter brings earlier cards back.
      let index = 0;
      for (const key of activeKeys) {
        const card = layerCardNodes.get(key).el;
        const current = grid.children[index++];
        if (current !== card) grid.insertBefore(card, current || null);
      }

      const emptyNode = ensureLayersEmptyNode(grid);
      if (layersTab === "cuts") {
        if (!cuts.length) {
          emptyNode.textContent = layersCat === "all"
            ? "No sliced cuts found inside this .bcpuppet package."
            : "No sliced cuts match this category filter.";
          emptyNode.hidden = false;
          updateLoupe(null);
          return;
        }
        emptyNode.hidden = true;
        const activeCut = cuts.find(c => c.texture === focusedLayerKey)
          || cuts.find(c => c.source_key === focusedLayerKey) || cuts[0];
        focusedLayerKey = activeCut.texture;
        updateLoupe({
          label: activeCut.label,
          key: activeCut.source_key || activeCut.id,
          dims: `${activeCut.w}×${activeCut.h}`,
          tex: activeCut.texture || activeCut.id,
          imageUrl: layerImgUrl(activeCut.image_url, activeCut.rev),
          flagged: Boolean(activeCut.flagged),
          flagReason: activeCut.flag_reason || "",
          suggestedNote: activeCut.suggested_note || "",
        });
        for (const entry of layerCardNodes.values()) {
          entry.el.classList.toggle("is-focused", entry.focusId === focusedLayerKey);
        }
        return;
      }

      if (!layers.length) {
        emptyNode.textContent = layersCat === "all"
          ? "No saved source layers found for this virtual host."
          : "No source layers match this category filter.";
        emptyNode.hidden = false;
        updateLoupe(null);
        return;
      }
      emptyNode.hidden = true;
      if (!layers.some((l) => l.key === focusedLayerKey)) {
        focusedLayerKey = layers[0].key || "";
      }
      const activeLayer = layers.find((l) => l.key === focusedLayerKey) || layers[0];
      updateLoupe({
        label: activeLayer.label,
        key: activeLayer.key,
        dims: activeLayer.exists ? "Raw source" : "Pending",
        tex: `${activeLayer.key}.png`,
        imageUrl: activeLayer.exists ? layerImgUrl(activeLayer.image_url, activeLayer.rev) : "",
        flagged: Boolean(activeLayer.flagged),
        flagReason: activeLayer.flag_reason || "",
        suggestedNote: activeLayer.suggested_note || "",
      });
      for (const entry of layerCardNodes.values()) {
        entry.el.classList.toggle("is-focused", entry.layerKey === focusedLayerKey);
        entry.el.classList.toggle("is-selected", Boolean(entry.cb && layersSelected.has(entry.layerKey)));
      }
    };

    let layerRequest = 0;
    const openLayersModal = safely(async () => {
      if (layersBusy) return;
      const cur = hosts.findAvatar(selectedId);
      if (!cur || cur.source !== "custom") return;
      if ($("vh-layers-host-pill")) $("vh-layers-host-pill").textContent = cur.name;
      if ($("vh-layers-modal")) $("vh-layers-modal").hidden = false;
      layersSelected.clear();
      const sameAvatar = layersDomAvatarId === cur.id && layersData?.avatar_id === cur.id;
      const request = ++layerRequest;
      if ($("vh-layers-note")) $("vh-layers-note").value = "";
      if (!sameAvatar) {
        layersTab = "cuts";
        layersData = null;
        resetLayersGridDom();
        updateLoupe(null);
        syncLayersUi("Loading layers…");
      } else {
        syncLayersUi();
        renderLayersGrid();
      }
      try {
        const data = await req("GET", `/avatars/${encodeURIComponent(cur.id)}/layers`);
        if (request !== layerRequest) return;
        layersData = data;
      } catch (err) {
        if (request !== layerRequest) return;
        syncLayersUi(err.message || "Failed to load layers");
        throw err;
      }
      if (!sameAvatar || layersData.dirty) {
        layersTab = layersData.dirty ? "sources" : "cuts";
      }
      syncLayersUi(layersData.dirty ? "Review edits, then rebundle to apply them." : "");
      renderLayersGrid();
    });
    const closeLayersModal = () => {
      if (layersBusy) return;
      layerRequest++;
      if ($("vh-layers-modal")) $("vh-layers-modal").hidden = true;
    };

    $("btn-vh-edit-layers")?.addEventListener("click", openLayersModal);
    $("btn-vh-upgrade")?.addEventListener("click", safely(async (event) => {
      const avatarId = selectedId;
      if (layersBusy || !hosts.findAvatar(avatarId)?.can_upgrade) return;
      const button = event.currentTarget;
      layersBusy = true;
      button.disabled = true;
      button.textContent = "Upgrading…";
      try {
        const res = await req("POST", `/avatars/${encodeURIComponent(avatarId)}/layers/rebundle?upgrade=true`);
        hosts.setCatalog(res.avatars);
        if (selectedId === avatarId) await selectHost(avatarId, { forceReload: true, showAutoFixesOnce: true });
        else window.H3PodcastAvatar?.invalidatePuppet(avatarId);
        toast?.(`Upgraded motion for ${res.avatar.name}.`);
      } finally {
        layersBusy = false;
        button.disabled = false;
        button.textContent = "Upgrade motion";
      }
    }));
    $("btn-close-vh-layers")?.addEventListener("click", closeLayersModal);
    $("vh-layers-modal")?.addEventListener("click", (e) => {
      if (e.target === $("vh-layers-modal") && !layersBusy) closeLayersModal();
    });
    $("vh-layers-tab-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-tab]");
      if (!btn || btn.disabled) return;
      if (layersTab === "cuts" && btn.dataset.tab === "sources") {
        focusedLayerKey = layerCardNodes.get(`cuts:${focusedLayerKey}`)?.srcKey || "";
      }
      layersTab = btn.dataset.tab;
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-rebundle")?.addEventListener("click", safely(() => runRebundle()));
    $("vh-manage-upscale-model")?.addEventListener("change", (e) => {
      if ($("vh-layers-upscale-model")) $("vh-layers-upscale-model").value = e.target.value;
      syncLayersUi();
    });
    $("vh-layers-upscale-model")?.addEventListener("change", (e) => {
      if ($("vh-manage-upscale-model")) $("vh-manage-upscale-model").value = e.target.value;
      syncLayersUi();
    });
    $("btn-vh-manage-upscale")?.addEventListener("click", safely(async () => {
      const cur = hosts.findAvatar(selectedId);
      if (!cur || !cur.has_sources) return;
      await runUpscaleAvatar(cur.id, $("vh-manage-upscale-model")?.value);
    }));
    $("btn-vh-layers-upscale")?.addEventListener("click", safely(async () => {
      if (!layersData?.avatar_id || !layersData?.has_sources) return;
      await runUpscaleAvatar(layersData.avatar_id, $("vh-layers-upscale-model")?.value);
    }));
    $("vh-layers-edit-model")?.addEventListener("change", () => {
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-clear")?.addEventListener("click", () => {
      layersSelected.clear();
      syncLayersUi();
      renderLayersGrid();
    });
    $("btn-vh-layers-select-flagged")?.addEventListener("click", () => {
      const flaggedEditable = (layersData?.layers || []).filter((l) => l.editable && l.flagged && canEditLayer(l.key));
      if (!flaggedEditable.length) return;
      layersSelected.clear();
      const notes = [];
      for (const l of flaggedEditable) {
        layersSelected.add(l.key);
        if (l.suggested_note && !notes.includes(l.suggested_note)) notes.push(l.suggested_note);
      }
      if ($("vh-layers-note") && !$("vh-layers-note").value.trim() && notes.length) {
        $("vh-layers-note").value = notes.join(" ").slice(0, 320);
      }
      layersTab = "sources";
      focusedLayerKey = flaggedEditable[0].key;
      syncLayersUi(`Selected ${flaggedEditable.length} flagged layer${flaggedEditable.length === 1 ? "" : "s"} for regeneration`);
      renderLayersGrid();
    });
    $("btn-vh-loupe-use-note")?.addEventListener("click", (e) => {
      const note = e.currentTarget?.dataset?.note || "";
      if (note && $("vh-layers-note")) {
        $("vh-layers-note").value = note;
        $("vh-layers-note").focus?.();
      }
    });
    $("btn-vh-layers-regen-sel")?.addEventListener("click", safely(async () => {
      if (!layersSelected.size) return;
      await runRegenerateLayers(Array.from(layersSelected));
    }));

    $("btn-vh-rename")?.addEventListener("click", safely(async () => {
      const cur = hosts.findAvatar(selectedId);
      if (!cur || cur.source !== "custom") return;
      const next = window.prompt("Rename virtual host:", cur.name);
      if (!next || !next.trim() || next.trim() === cur.name) return;
      const res = await req("PATCH", `/avatars/${encodeURIComponent(cur.id)}`, { name: next.trim() });
      hosts.setCatalog(res.avatars);
      await selectHost(cur.id);
      toast?.(res.status || "Renamed virtual host.");
    }));

    $("btn-vh-clean")?.addEventListener("click", safely(async (event) => {
      const cur = hosts.findAvatar(selectedId);
      if (!cur?.has_sources || layersBusy || busy) return;
      if (!window.confirm(`Finished reviewing "${cur.name}"? Permanently remove its local draft, source images and unpublished edits?\n\nThe finished host and thumbnail stay available. You can still play it and inspect cuts. Layer editing and source-based upgrades will no longer be available.`)) return;
      const button = event.currentTarget;
      button.disabled = layersBusy = true;
      try {
        const res = await req("DELETE", `/avatars/${encodeURIComponent(cur.id)}/sources`);
        hosts.setCatalog(res.avatars);
        if (res.removed_draft_id && draft?.draft_id === res.removed_draft_id) {
          draft = null;
          failedBuildModel = "";
          if ($("vh-create-preview-img")) $("vh-create-preview-img").hidden = true;
          if ($("vh-create-preview-empty")) $("vh-create-preview-empty").hidden = false;
          syncCreatorButtons("Choose a base portrait to start.");
        }
        if (layersData?.avatar_id === cur.id) layersData = null;
        if (selectedId === cur.id) await selectHost(cur.id);
        toast?.(`Cleaned up sources for ${cur.name}. The finished host is ready to use.`);
      } finally {
        button.disabled = layersBusy = false;
      }
    }));

    $("btn-vh-delete")?.addEventListener("click", safely(async () => {
      const cur = hosts.findAvatar(selectedId);
      if (!cur || cur.source !== "custom") return;
      if (!window.confirm(`Delete custom virtual host "${cur.name}"?`)) return;
      const res = await req("DELETE", `/avatars/${encodeURIComponent(cur.id)}`);
      hosts.setCatalog(res.avatars);
      await selectHost(hosts.getCatalog()[0]?.id || "");
      toast?.(res.status || "Deleted virtual host.");
    }));

    $("btn-vh-retry")?.addEventListener("click", safely(() => selectHost(selectedId, { forceReload: true })));
    $("btn-vh-demo")?.addEventListener("click", async () => {
      const pv = ensureStage();
      if (!pv) return;
      if (pv.playing) {
        pv.stop();
        return;
      }
      const cur = hosts.findAvatar(selectedId);
      const voiceKey = String(cur?.default_voice_key || "").trim();
      const matched = voiceKey ? voiceCatalog.voices.find((v) => v.key === voiceKey && v.audio_url) : null;
      if (matched?.audio_url) {
        try {
          await pv.playAudioUrl(matched.audio_url);
          return;
        } catch {
          // Fall back cleanly to synthetic demo speech if browser audio playback fails.
        }
      }
      pv.playDemoSpeech(5.5);
    });
    $("btn-vh-smile")?.addEventListener("click", () => ensureStage()?.triggerReaction("smile", 2.0, -4));
    $("btn-vh-surprised")?.addEventListener("click", () => ensureStage()?.triggerReaction("surprised", 1.6, 3));
    $("btn-vh-shy")?.addEventListener("click", () => ensureStage()?.triggerReaction("shy", 2.0, -2));
    $("btn-vh-angry")?.addEventListener("click", () => ensureStage()?.triggerReaction("angry", 1.8, -3));
    $("btn-vh-sad")?.addEventListener("click", () => ensureStage()?.triggerReaction("sad", 2.0, -2));
    $("btn-vh-nod")?.addEventListener("click", () => ensureStage()?.triggerReaction("", 0, -6));
    $("vh-flip-x")?.addEventListener("change", (e) => {
      flipX = Boolean(e.target.checked);
      if (selectedId) selectHost(selectedId);
    });

    $("btn-vh-manage-toggle")?.addEventListener("click", () => {
      manageOpen = !manageOpen;
      if ($("vh-manage-drawer")) $("vh-manage-drawer").hidden = !manageOpen;
      if ($("btn-vh-manage-toggle")) $("btn-vh-manage-toggle").setAttribute("aria-expanded", String(manageOpen));
    });
    $("vh-layers-cat-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-cat]");
      if (!btn) return;
      layersCat = btn.dataset.cat || "all";
      renderLayersGrid();
    });
    $("vh-loupe-bg-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-loupe-bg]");
      if (!btn) return;
      loupeBg = btn.dataset.loupeBg === "dark" ? "dark" : "checker";
      renderLayersGrid();
    });
    $("vh-step-1")?.addEventListener("click", () => { if (!busy) setCreatorStep(1); });
    $("vh-step-2")?.addEventListener("click", () => { if (!busy) setCreatorStep(2); });
    $("btn-vh-next-step2")?.addEventListener("click", () => { if (!busy) setCreatorStep(2); });
    $("btn-vh-import-next-step2")?.addEventListener("click", () => { if (!busy) setCreatorStep(2); });
    $("btn-vh-back-step1")?.addEventListener("click", () => { if (!busy) setCreatorStep(1); });
    $("btn-vh-toggle-guides")?.addEventListener("click", () => {
      showSafeGuides = !showSafeGuides;
      if ($("vh-safezone")) $("vh-safezone").hidden = !showSafeGuides;
      if ($("btn-vh-toggle-guides")) $("btn-vh-toggle-guides").setAttribute("aria-pressed", String(showSafeGuides));
    });
    const openModal = () => {
      creatorStep = 1;
      if ($("vh-creator-modal")) $("vh-creator-modal").hidden = false;
      syncCreatorButtons();
    };
    const closeModal = () => {
      if ($("vh-creator-modal")) $("vh-creator-modal").hidden = true;
    };
    $("btn-vh-open-creator")?.addEventListener("click", openModal);
    $("btn-vh-rail-creator")?.addEventListener("click", openModal);
    $("btn-vh-rail-layers")?.addEventListener("click", () => $("btn-vh-edit-layers")?.click());
    if (createOnOpen) {
      openModal();
      if (resolvedPrefill) applyCreatePrefill(resolvedPrefill);
    }
    $("btn-vh-clear-prefill-ref")?.addEventListener("click", () => {
      if ($("vh-create-ref")) $("vh-create-ref").value = "";
      clearPrefillRef();
    });
    $("btn-close-vh-creator")?.addEventListener("click", closeModal);
    $("vh-creator-modal")?.addEventListener("click", (e) => {
      if (e.target === $("vh-creator-modal")) closeModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && $("vh-creator-modal") && !$("vh-creator-modal").hidden) closeModal();
      if (e.key === "Escape" && $("vh-layers-modal") && !$("vh-layers-modal").hidden && !layersBusy) closeLayersModal();
    });

    $("vh-create-style")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-model")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-edit-model")?.addEventListener("change", () => syncCreatorButtons());
    $("vh-create-sheet-model")?.addEventListener("change", (e) => {
      if ($("vh-step2-sheet-model")) $("vh-step2-sheet-model").value = e.target.value;
      syncCreatorButtons();
    });
    $("vh-step2-sheet-model")?.addEventListener("change", (e) => {
      if ($("vh-create-sheet-model")) $("vh-create-sheet-model").value = e.target.value;
      syncCreatorButtons();
    });
    $("vh-create-source-seg")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-src]");
      if (!btn || busy) return;
      setSourceMode(btn.dataset.src);
    });
    $("vh-create-ref")?.addEventListener("change", (e) => {
      const picked = e.target.files?.[0] || null;
      if (picked) {
        prefillRefFile = null;
        if ($("vh-prefill-ref-img") && typeof URL?.createObjectURL === "function") {
          try { $("vh-prefill-ref-img").src = URL.createObjectURL(picked); } catch { /* noop */ }
        }
        if ($("vh-prefill-ref-label")) $("vh-prefill-ref-label").textContent = picked.name || "Reference photo attached";
        if ($("vh-prefill-ref-bar")) $("vh-prefill-ref-bar").hidden = false;
        if ($("vh-ref-attach-label")) $("vh-ref-attach-label").textContent = "Change Reference";
      } else if (!prefillRefFile) {
        if ($("vh-prefill-ref-bar")) $("vh-prefill-ref-bar").hidden = true;
        if ($("vh-ref-attach-label")) $("vh-ref-attach-label").textContent = "Add Reference Photo";
      }
      if ($("vh-create-mode-badge")) $("vh-create-mode-badge").textContent = activeRefFile() ? "I2I Reference" : "T2I";
    });
    $("btn-vh-copy-prompt")?.addEventListener("click", safely(() => copyPrompt()));
    $("btn-vh-copy-prompt-import")?.addEventListener("click", safely(() => copyPrompt({ forceI2i: Boolean($("vh-create-copy-i2i")?.checked) })));

    $("vh-create-upload-base")?.addEventListener("change", safely(async (e) => {
      const file = e.target.files?.[0];
      if (!file || busy) return;
      selectedMediaPath = "";
      renderMediaGrid();
      const form = new FormData();
      form.append("file", file);
      form.append("style", $("vh-create-style")?.value || DEFAULT_STYLE);
      busy = "import";
      syncCreatorButtons("Loading uploaded portrait…");
      try {
        const res = await req("POST", "/avatars/create/import-base", form, { form: true });
        applyDraftPreview(res);
        toast?.(res.status || "Base portrait uploaded!");
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-create-media-refresh")?.addEventListener("click", safely(() => loadMediaLibrary($("vh-create-media-search")?.value || "")));
    let searchTimer = null;
    $("vh-create-media-search")?.addEventListener("input", (e) => {
      if (searchTimer) clearTimeout(searchTimer);
      const val = e.target.value || "";
      searchTimer = setTimeout(() => loadMediaLibrary(val), 220);
    });

    const runBaseGeneration = async ({ prompt, refFile, statusPrefix = "" }) => {
      const form = new FormData();
      form.append("prompt", prompt);
      form.append("style", $("vh-create-style")?.value || DEFAULT_STYLE);
      form.append("custom_style", ($("vh-create-custom-style")?.value || "").trim());
      const { mode, sheets, gpt, resolution } = webGLSettings();
      form.append("base_model", gpt ? "gpt_image" : sheets ? "nano_banana" : ($("vh-create-model")?.value || "gpt_image"));
      if (gpt) form.append("gpt_model", gpt);
      if (sheets && !gpt) {
        form.append("webgl_sheet", "true");
        form.append("nextgen_mode", mode);
        form.append("sheet_resolution", resolution);
      }
      if (refFile) form.append("reference_image", refFile);
      const started = await req("POST", "/avatars/create/base", form, { form: true });
      const done = await waitForVhRun(started.run.id, (r) => {
        const st = r?.progress?.stage || r?.status || "Generating…";
        if ($("vh-create-status")) $("vh-create-status").textContent = `${statusPrefix}${st}`;
      });
      const res = done?.result || {};
      if (res.draft) applyDraftPreview(res);
      return res;
    };

    const runBuildFromDraft = async ({ draftId, statusPrefix = "" }) => {
      const name = ($("vh-create-name")?.value || "AI Host").trim();
      const pipeline = $("vh-create-pipeline")?.value || "compact";
      const expr = $("vh-create-expr")?.value || "full";
      const sheetModel = $("vh-step2-sheet-model")?.value || $("vh-create-sheet-model")?.value || "gpt_image_sunburst";
      const editModel = pipeline === "nextgen"
        ? "nano_banana"
        : (pipeline === "fast_sheet" ? sheetModel : ($("vh-create-edit-model")?.value || "gpt_image"));
      const autoRegenerate = $("vh-create-auto-regen") ? Boolean($("vh-create-auto-regen").checked) : false;
      try {
        const buildBody = {
          draft_id: draftId,
          name,
          pipeline,
          expression_preset: expr,
          edit_model: editModel,
          auto_regenerate: autoRegenerate,
        };
        if (pipeline === "nextgen") {
          const { mode, sheets, resolution, scale, upscaler } = webGLSettings();
          buildBody.nextgen_mode = mode;
          buildBody.sheet_resolution = resolution;
          buildBody.sheet_upscale = scale;
          buildBody.sheet_upscaler = upscaler;
          if (sheets) buildBody.auto_regenerate = false;
        }
        if (pipeline === "fast_sheet") buildBody.sheet_model = sheetModel;
        const started = await req("POST", "/avatars/create/build", buildBody);
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Building layers…";
          const pct = typeof r?.progress?.percent === "number" ? r.progress.percent : null;
          if ($("vh-create-status")) $("vh-create-status").textContent = pct !== null ? `${statusPrefix}${st} (${pct}%)` : `${statusPrefix}${st}`;
          updateRigPipeline(pct, st);
        });
        updateRigPipeline(100, "Packed");
        const res = done?.result || {};
        hosts.setCatalog(res.avatars);
        await selectHost(res.avatar?.id || hosts.getCatalog()[0]?.id || "", { forceReload: true, showAutoFixesOnce: true });
        if ($("vh-create-status")) $("vh-create-status").textContent = "Packed ✓";
        failedBuildModel = "";
        toast?.(res.status || `Created virtual host '${name}'!`);
        closeModal();
        return res;
      } catch (err) {
        failedBuildModel = `${pipeline}:${editModel}`;
        throw err;
      }
    };

    $("btn-vh-create-fast-sheet")?.addEventListener("click", safely(async () => {
      if (busy) return;
      const prompt = ($("vh-create-prompt")?.value || "").trim();
      const refFile = activeRefFile();
      if (!prompt && !refFile) {
        toast?.("Enter a character description or choose a reference image first.", true);
        return;
      }
      const name = ($("vh-create-name")?.value || "AI Host").trim();
      const sheetModel = $("vh-create-sheet-model")?.value || "gpt_image_sunburst";
      const autoRegenerate = $("vh-create-auto-regen") ? Boolean($("vh-create-auto-regen").checked) : false;
      const form = new FormData();
      form.append("prompt", prompt);
      form.append("name", name);
      form.append("style", $("vh-create-style")?.value || DEFAULT_STYLE);
      form.append("custom_style", ($("vh-create-custom-style")?.value || "").trim());
      form.append("sheet_model", sheetModel);
      form.append("auto_regenerate", String(autoRegenerate));
      if ($("vh-create-fast-upscale")?.checked && !$("vh-fast-sheet-upscale-wrap")?.hidden) {
        form.append("auto_upscale", "true");
      }
      if (refFile) form.append("reference_image", refFile);
      busy = "fast-sheet";
      syncCreatorButtons("Generating 6-in-1 sheet (1 call)…");
      try {
        const started = await req("POST", "/avatars/create/fast-sheet", form, { form: true });
        const done = await waitForVhRun(started.run.id, (r) => {
          const st = r?.progress?.stage || r?.status || "Generating 6-in-1 sheet…";
          const pct = typeof r?.progress?.percent === "number" ? r.progress.percent : null;
          if ($("vh-create-status")) $("vh-create-status").textContent = pct !== null ? `${st} (${pct}%)` : st;
          updateRigPipeline(pct, st);
        });
        updateRigPipeline(100, "Packed");
        const res = done?.result || {};
        hosts.setCatalog(res.avatars);
        await selectHost(res.avatar?.id || hosts.getCatalog()[0]?.id || "", { forceReload: true, showAutoFixesOnce: true });
        if ($("vh-create-status")) $("vh-create-status").textContent = "Packed ✓";
        failedBuildModel = "";
        toast?.(res.status || `Created Fast 6-in-1 host '${name}'!`);
        closeModal();
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-create-oneclick")?.addEventListener("click", safely(async () => {
      if (busy) return;
      const prompt = ($("vh-create-prompt")?.value || "").trim();
      const refFile = activeRefFile();
      if (!prompt && !refFile) {
        toast?.("Enter a character description or choose a reference image first.", true);
        return;
      }
      busy = "oneclick-base";
      const { single, gpt } = webGLSettings();
      syncCreatorButtons(single && !gpt ? "Generating WebGL2 sheet…" : "1/2 Generating base portrait…");
      try {
        const baseRes = await runBaseGeneration({ prompt, refFile, statusPrefix: single && !gpt ? "" : "1/2 · " });
        const draftId = baseRes?.draft?.draft_id || draft?.draft_id;
        if (!draftId) throw new Error("Base portrait did not produce a draft.");
        busy = "oneclick-build";
        const pipeline = $("vh-create-pipeline")?.value || "compact";
        syncCreatorButtons(single && !gpt ? "Packing WebGL2 locally…" : pipeline === "nextgen" ? "2/2 Splitting Next-Gen NB3 rig…" : "2/2 Auto-generating layers & packing…");
        try {
          await runBuildFromDraft({ draftId, statusPrefix: single && !gpt ? "" : "2/2 · " });
        } catch (buildErr) {
          creatorStep = 2;
          throw buildErr;
        }
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-create-base")?.addEventListener("click", safely(async () => {
      if (busy) return;
      const prompt = ($("vh-create-prompt")?.value || "").trim();
      const refFile = activeRefFile();
      if (!prompt && !refFile) {
        toast?.("Enter a character description or choose a reference image first.", true);
        return;
      }
      busy = "base";
      syncCreatorButtons("Generating base portrait…");
      try {
        const res = await runBaseGeneration({ prompt, refFile });
        if (res?.draft) {
          toast?.(res.status || "Base portrait generated!");
        }
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));

    $("btn-vh-reuse-source")?.addEventListener("click", safely(async () => {
      const item = hosts.findAvatar(selectedId);
      if (!item) return;
      const refUrl = item.has_source_ref ? `${apiBase}/avatars/${encodeURIComponent(item.id)}/source-ref` : "";
      $("btn-open-vh-creator")?.click();
      clearPrefillRef();
      await applyCreatePrefill({
        name: item.name || "",
        prompt: item.source_prompt || "",
        refUrl,
        style: item.style || "",
        source: item.name || "Virtual Host",
      }, { force: true });
    }));

    $("vh-default-voice-select")?.addEventListener("change", safely(async (e) => {
      if (!selectedId) return;
      const voiceKey = String(e.target.value || "").trim();
      const wasProjectVoice = voiceKey.startsWith("soundstage:");
      const res = await req("PATCH", `/avatars/${encodeURIComponent(selectedId)}/voice`, { voice_key: voiceKey });
      if (res?.avatars) hosts.setCatalog(res.avatars);
      if (wasProjectVoice) await loadVoiceCatalog();
      syncDefaultVoiceControls(hosts.findAvatar(selectedId));
      liveTalk?.onHostChanged();
      toast?.(res?.status || "Updated default voice.");
    }));

    $("btn-vh-voice-preview")?.addEventListener("click", safely(async () => {
      const item = hosts.findAvatar(selectedId);
      const voiceKey = String(item?.default_voice_key || "").trim();
      if (!voiceKey) return;
      const pv = ensureStage();
      const url = `${apiBase}/avatars/voices/audio?key=${encodeURIComponent(voiceKey)}`;
      if (pv?.playAudioUrl) {
        if (pv.playing && pv.mode === "audio") {
          pv.stop();
        } else {
          await pv.playAudioUrl(url);
        }
      }
    }));

    $("btn-vh-voice-gen-toggle")?.addEventListener("click", () => {
      const drawer = $("vh-voice-gen-drawer");
      if (!drawer) return;
      drawer.hidden = !drawer.hidden;
      $("btn-vh-voice-gen-toggle")?.setAttribute("aria-expanded", String(!drawer.hidden));
    });

    $("vh-voice-gen-desc")?.addEventListener("input", () => {
      if ($("vh-voice-gen-desc")) $("vh-voice-gen-desc").dataset.editedFor = selectedId;
    });
    $("vh-voice-gen-preview")?.addEventListener("input", () => {
      if ($("vh-voice-gen-preview")) $("vh-voice-gen-preview").dataset.editedFor = selectedId;
    });

    $("btn-vh-voice-gen-run")?.addEventListener("click", safely(async () => {
      const item = hosts.findAvatar(selectedId);
      if (!item || voiceGenBusy) return;
      voiceGenBusy = true;
      const statusEl = $("vh-voice-gen-status");
      const runBtn = $("btn-vh-voice-gen-run");
      if (runBtn) runBtn.disabled = true;
      if (statusEl) statusEl.textContent = "Starting voice generation…";
      try {
        const res = await req("POST", `/avatars/${encodeURIComponent(item.id)}/voice/generate`, {
          description: ($("vh-voice-gen-desc")?.value || "").trim(),
          preview_text: ($("vh-voice-gen-preview")?.value || "").trim(),
          engine: $("vh-voice-gen-engine")?.value || voiceCatalog.default_engine || "",
          save_name: item.name || item.id,
        });
        const finalRun = await waitForVhRun(res.run.id, (r) => {
          if (statusEl) statusEl.textContent = r.stage || r.status || "Generating voice…";
        });
        if (finalRun?.result?.avatars) hosts.setCatalog(finalRun.result.avatars);
        await loadVoiceCatalog();
        syncDefaultVoiceControls(hosts.findAvatar(item.id));
        liveTalk?.onHostChanged();
        if (statusEl) statusEl.textContent = finalRun?.result?.status || "Default voice ready!";
        toast?.(finalRun?.result?.status || "Generated & assigned default voice.");
      } catch (err) {
        if (statusEl) statusEl.textContent = err?.message || "Voice generation failed.";
        throw err;
      } finally {
        voiceGenBusy = false;
        if (runBtn) runBtn.disabled = false;
      }
    }));

    $("btn-vh-create-build")?.addEventListener("click", safely(async () => {
      if (busy || !draft?.draft_id) {
        if (!draft?.draft_id) toast?.("Generate, upload, or select a base portrait first.", true);
        return;
      }
      const pipeline = $("vh-create-pipeline")?.value || "compact";
      busy = "build";
      syncCreatorButtons(pipeline === "nextgen" ? "Starting Next-Gen WebGL2 build…" : "Starting layer edits…");
      try {
        await runBuildFromDraft({ draftId: draft.draft_id });
      } catch (err) {
        if ($("vh-create-status")) $("vh-create-status").textContent = err.message || "Request failed";
        throw err;
      } finally {
        busy = "";
        syncCreatorButtons();
      }
    }));
  };

  return {
    async show() {
      bindOnce();
      if ($("virtual-hosts-workspace")) $("virtual-hosts-workspace").hidden = false;
      await refresh();
    },
    hide() {
      if ($("virtual-hosts-workspace")) $("virtual-hosts-workspace").hidden = true;
      liveTalk?.stopCall(true);
      stagePreview?.stop();
    },
    refresh,
  };
}
