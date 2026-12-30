"use strict";

// Real-time Haru Live Conversation Simulator (MSE MP3 / HTTP MP3 / PCM16, Hot-Pivot & Scenario Manager).
window.H3PodcastLive = (() => {
  function createLiveController(deps) {
    const {
      $,
      h,
      api,
      toast,
      guard,
      fmtTime,
      copyText,
      getState,
      getActiveScene,
      setActiveSceneId = () => {},
      populateLanguageSelect,
      renderLanguageWarnings,
      setProjectPayload,
      showRunProgress,
      showRunError,
      stopMixer,
      currentWriterPayload,
      bindTabs,
      waitForRun,
      flushDirty = async () => {},
      avatarStage = null,
    } = deps;

    const liveSim = {
      ws: null,
      active: false,
      takeId: null,
      preparing: null,
      saving: null,
      scenarios: [],
      selectedScenarioId: "project",
      drawerOpen: false,
      audioFormat: "mp3",
      transport: "ws_mp3",
      mediaSource: null,
      sourceBuffer: null,
      objectUrl: "",
      mp3Queue: [],
      startedPlayback: false,
      ctx: null,
      gainA: null,
      gainB: null,
      nextTime: 0,
      pcmStartTime: 0,
      activePcmSources: new Set(),
      humanRole: "",
      vadMode: "auto",
      micMuted: false,
      pttActive: false,
      micStream: null,
      micCtx: null,
      micWorkletNode: null,
      micProcessor: null,
      micSource: null,
      micZeroGain: null,
      micReady: false,
      micError: "",
      micDeviceId: "",
      saveMode: "scene",
      firstSpeaker: "host_a",
      firstSpeakerExplicit: false,
      relationship: "",
      beats: [],
      beatsDirty: false,
      consoleDirty: false,
      seededProjectId: "",
      seededSceneId: "",
      seededSceneFingerprint: "",
      takeSceneId: "",
      lastSpeakerEl: { a: null, b: null },
      lastBubbleSpeaker: "",
      muteA: false,
      muteB: false,
      volA: 1.0,
      volB: 1.0,
    };

    const getScenarioById = (id) => (liveSim.scenarios || []).find((s) => s.scenario_id === id) || null;
    const isSceneLinkedSelection = (id = liveSim.selectedScenarioId) => !id || id === "project" || String(id).startsWith("scene:");

    function selectedSceneIdFromDropdown() {
      const state = getState();
      const scenes = state.project?.scenes || [];
      if (!scenes.length) return "";
      const curId = String(liveSim.selectedScenarioId || "project");
      if (curId.startsWith("scene:")) {
        const sid = curId.slice("scene:".length);
        if (scenes.some((s) => s.scene_id === sid)) return sid;
      }
      if (curId === "project" || curId.startsWith("scene:")) {
        return (getActiveScene() || scenes[0])?.scene_id || "";
      }
      return "";
    }

    function sceneSeedFingerprint(proj, sc) {
      const spks = proj?.speakers || {};
      return JSON.stringify([
        proj?.project_id || "",
        sc?.scene_id || "",
        sc?.title || proj?.title || "",
        sc?.language || proj?.language || "",
        sc?.first_speaker || "host_a",
        Number(sc?.guidance_scale || 1.7),
        sc?.haru_cues?.background || "",
        sc?.haru_cues?.situation_a || "",
        sc?.display_script || [],
        proj?.relationship || "",
        spks.host_a?.speaking_style || "",
        spks.host_b?.speaking_style || "",
      ]);
    }

    function parseBeatAtS(raw) {
      if (raw === undefined || raw === null || raw === "") return undefined;
      const v = Number(raw);
      if (!Number.isFinite(v) || v < 0) return undefined;
      return Math.min(3600, Math.round(v * 10) / 10);
    }

    function normalizeBeatsList(raw) {
      if (!Array.isArray(raw)) return [];
      const out = [];
      for (const b of raw) {
        if (!b || typeof b !== "object") continue;
        const spk = String(b.speaker || "host_a").trim().toLowerCase() === "host_b" ? "host_b" : "host_a";
        const cue = String(b.cue || b.intent || "").trim();
        const text = String(b.text || "").trim();
        const item = { speaker: spk, cue, text };
        const atS = parseBeatAtS(b.at_s);
        if (atS !== undefined) item.at_s = atS;
        out.push(item);
        if (out.length >= 16) break;
      }
      return out;
    }

    function currentBeatsPayload() {
      return (liveSim.beats || [])
        .map((b) => {
          const item = {
            speaker: b.speaker === "host_b" ? "host_b" : "host_a",
            cue: String(b.cue || "").trim(),
            text: String(b.text || "").trim(),
          };
          const atS = parseBeatAtS(b.at_s);
          if (atS !== undefined) item.at_s = atS;
          return item;
        })
        .filter((b) => b.text || b.cue);
    }

    function currentDirectionPayload({ includeExplicitFirst = false, forPivot = false } = {}) {
      const payload = {
        topic: $("live-topic").value.trim(),
        background: $("live-background").value.trim(),
        relationship: ($("live-relationship") ? $("live-relationship").value.trim() : (liveSim.relationship || "")),
        persona_a: $("live-persona-a").value.trim(),
        persona_b: $("live-persona-b").value.trim(),
        twist: $("live-twist").value.trim(),
        language: $("live-language")?.value || "",
        first_speaker: liveSim.firstSpeaker,
        guidance_scale: Number($("live-cfg").value || 1.7),
        beats: currentBeatsPayload(),
      };
      if (forPivot) {
        payload.beats_updated = Boolean(liveSim.beatsDirty);
      }
      if (includeExplicitFirst) {
        payload.first_speaker_explicit = Boolean(liveSim.firstSpeakerExplicit);
      }
      return payload;
    }

    function sendLivePivot(toastMsg = "", { warnIfIdle = false } = {}) {
      if (!liveSim.active || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) {
        if (warnIfIdle) toast("Go Live first before applying a runtime pivot.", true);
        return false;
      }
      liveSim.ws.send(JSON.stringify({ type: "pivot", ...currentDirectionPayload({ includeExplicitFirst: true, forPivot: true }) }));
      liveSim.firstSpeakerExplicit = false;
      liveSim.beatsDirty = false;
      liveSim.takeSceneId = selectedSceneIdFromDropdown();
      updateButtons();
      // Clear consumed one-shot twist so future unrelated pivots don't re-trigger it.
      if ($("live-twist")) $("live-twist").value = "";
      if (toastMsg) toast(toastMsg);
      return true;
    }

    function renderLiveBeatsUI() {
      const listEl = $("live-beats-list");
      const countEl = $("live-beats-count");
      const modeBadgeEl = $("live-beats-mode-badge");
      const clearBtn = $("btn-live-beats-clear");
      if (!listEl) return;
      const state = getState();
      const curBackend = state.project?.serving?.backend;
      const isTimedBackend = curBackend === "amphion_live" || curBackend === "fish_realtime1_mini" || curBackend === "minicpm_o" || curBackend === "gemini_live";
      if (modeBadgeEl) {
        modeBadgeEl.textContent = isTimedBackend ? "Timed · Live inject" : "Embedded";
        modeBadgeEl.title = isTimedBackend
          ? "Beats fire automatically at their @s trigger time (or every ~22 s) and can be triggered immediately mid-call."
          : "Beats are embedded into Haru's [Situation] card on start or live pivot.";
      }
      const nameA = state.project?.speakers?.host_a?.name || "Host A";
      const nameB = state.project?.speakers?.host_b?.name || "Host B";
      const beats = liveSim.beats || [];
      const activeCount = beats.filter((b) => String(b.text || b.cue || "").trim()).length;
      if (countEl) countEl.textContent = `${activeCount} ${activeCount === 1 ? "beat" : "beats"}`;
      if (clearBtn) clearBtn.hidden = beats.length === 0;
      if (!beats.length) {
        listEl.replaceChildren(
          h("p", {
            class: "small muted live-beats-empty",
            text: isTimedBackend
              ? "Optional: queue timed speaker beats (auto-injected on schedule or immediately via Trigger — zero session teardown)."
              : "Optional: queue ordered speaker beats (who says what next + delivery cue), then click Apply Live Pivot so hosts react right on cue.",
          }),
        );
        return;
      }
      listEl.replaceChildren(...beats.map((beat, idx) => {
        const sel = h("select", {
          "aria-label": `Live beat ${idx + 1} speaker`,
          onchange: (e) => {
            liveSim.beats[idx].speaker = e.target.value === "host_b" ? "host_b" : "host_a";
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            renderLiveBeatsUI();
          },
        },
          h("option", { value: "host_a", selected: beat.speaker !== "host_b", text: `Host A · ${nameA}` }),
          h("option", { value: "host_b", selected: beat.speaker === "host_b", text: `Host B · ${nameB}` }),
        );
        const cueInput = h("input", {
          type: "text",
          class: "beat-cue-input",
          value: beat.cue || "",
          placeholder: "Delivery cue (e.g. skeptical pivot, playful challenge, reveal stat)…",
          "aria-label": `Live beat ${idx + 1} delivery cue`,
          oninput: (e) => {
            liveSim.beats[idx].cue = e.target.value;
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            if (countEl) {
              const n = liveSim.beats.filter((b) => String(b.text || b.cue || "").trim()).length;
              countEl.textContent = `${n} ${n === 1 ? "beat" : "beats"}`;
            }
          },
        });
        const textInput = h("textarea", {
          rows: 2,
          value: beat.text || "",
          placeholder: "What this host should react to, ask, or bring up next…",
          "aria-label": `Live beat ${idx + 1} guidance`,
          oninput: (e) => {
            liveSim.beats[idx].text = e.target.value;
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            if (countEl) {
              const n = liveSim.beats.filter((b) => String(b.text || b.cue || "").trim()).length;
              countEl.textContent = `${n} ${n === 1 ? "beat" : "beats"}`;
            }
          },
        });
        const upBtn = h("button", {
          type: "button",
          class: "btn btn-xs",
          text: "↑",
          title: "Move beat up",
          disabled: idx === 0,
          onclick: () => {
            const [moved] = liveSim.beats.splice(idx, 1);
            liveSim.beats.splice(idx - 1, 0, moved);
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            renderLiveBeatsUI();
          },
        });
        const downBtn = h("button", {
          type: "button",
          class: "btn btn-xs",
          text: "↓",
          title: "Move beat down",
          disabled: idx === beats.length - 1,
          onclick: () => {
            const [moved] = liveSim.beats.splice(idx, 1);
            liveSim.beats.splice(idx + 1, 0, moved);
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            renderLiveBeatsUI();
          },
        });
        const delBtn = h("button", {
          type: "button",
          class: "btn btn-xs danger-btn",
          text: "×",
          "aria-label": `Remove live beat ${idx + 1}`,
          onclick: () => {
            liveSim.beats.splice(idx, 1);
            liveSim.beatsDirty = true;
            liveSim.consoleDirty = true;
            renderLiveBeatsUI();
          },
        });
        const curBackend = state.project?.serving?.backend;
        const isTimedBackend = curBackend === "amphion_live" || curBackend === "fish_realtime1_mini" || curBackend === "minicpm_o" || curBackend === "gemini_live";
        const atWrap = isTimedBackend
          ? h("label", {
              class: "beat-time-wrap mono",
              title: "Optional timed beat trigger second (leave blank to auto-space every 22 s)",
            },
              h("span", { text: "@" }),
              h("input", {
                type: "number",
                class: "beat-time-input mono",
                min: "0",
                max: "3600",
                step: "1",
                placeholder: "auto",
                value: beat.at_s !== undefined && beat.at_s !== null && beat.at_s !== "" ? String(beat.at_s) : "",
                "aria-label": `Live beat ${idx + 1} trigger time in seconds`,
                oninput: (e) => {
                  const raw = e.target.value.trim();
                  if (!raw) {
                    delete liveSim.beats[idx].at_s;
                  } else {
                    const v = parseBeatAtS(raw);
                    if (v !== undefined) liveSim.beats[idx].at_s = v;
                  }
                  liveSim.beatsDirty = true;
                  liveSim.consoleDirty = true;
                },
              }),
              h("span", { text: "s" }),
            )
          : null;
        const triggerBtn = isTimedBackend
          ? h("button", {
              type: "button",
              class: "btn btn-xs",
              text: "▶",
              title: liveSim.active
                ? "Inject this beat live without reconnecting"
                : "Go Live to trigger this beat mid-call",
              disabled: !liveSim.active || !String(beat.text || beat.cue || "").trim(),
              onclick: () => {
                if (!liveSim.active || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) return;
                liveSim.ws.send(JSON.stringify({
                  type: "trigger_beat",
                  index: idx,
                  speaker: beat.speaker === "host_b" ? "host_b" : "host_a",
                  cue: beat.cue || "",
                  text: beat.text || "",
                }));
                toast(`Triggered Beat #${idx + 1} live → ${beat.speaker === "host_b" ? nameB : nameA}`);
              },
            })
          : null;
        const actions = triggerBtn ? [triggerBtn, upBtn, downBtn, delBtn] : [upBtn, downBtn, delBtn];
        return h("div", { class: `turn-card live-beat-card ${beat.speaker === "host_b" ? "is-b" : "is-a"}` },
          h("div", { class: "row-between wrap-gap" },
            h("div", { class: "row-gap-sm" },
              h("span", { class: "beat-num mono", text: String(idx + 1) }),
              sel,
              ...(atWrap ? [atWrap] : []),
            ),
            h("div", { class: "row-gap-sm" }, ...actions),
          ),
          cueInput,
          textInput,
        );
      }));
    }

    function applyScenarioToConsole(sc) {
      if (!sc) return;
      const state = getState();
      liveSim.selectedScenarioId = sc.scenario_id;
      $("live-topic").value = sc.topic || "";
      $("live-background").value = sc.background || "";
      $("live-persona-a").value = sc.persona_a || "";
      $("live-persona-b").value = sc.persona_b || "";
      $("live-twist").value = sc.twist || "";
      liveSim.relationship = sc.relationship || "";
      if ($("live-relationship")) $("live-relationship").value = liveSim.relationship;
      liveSim.beats = normalizeBeatsList(sc.beats);
      liveSim.beatsDirty = liveSim.beats.length > 0;
      liveSim.consoleDirty = false;
      const liveLangSel = $("live-language");
      if (liveLangSel) {
        if (!liveLangSel.options.length) {
          populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project?.language || state.scriptLanguage });
        }
        liveLangSel.value = sc.language || "";
      }
      liveSim.firstSpeaker = sc.first_speaker || "host_a";
      liveSim.firstSpeakerExplicit = false;
      const cfg = Number(sc.guidance_scale || 1.7);
      $("live-cfg").value = String(cfg);
      $("live-cfg-val").textContent = cfg.toFixed(2);
      render();
    }

    function syncScenarioList(res, { selectScenario = false, applyScenario = false, fallbackToast = "" } = {}) {
      liveSim.scenarios = res.scenarios || [];
      if (selectScenario && res.scenario) {
        liveSim.selectedScenarioId = res.scenario.scenario_id;
      }
      if (applyScenario && res.scenario) {
        applyScenarioToConsole(res.scenario);
      } else {
        renderScenariosUI();
      }
      if (res.status || fallbackToast) toast(res.status || fallbackToast);
    }

    function renderScenariosUI() {
      const state = getState();
      const scenarios = liveSim.scenarios || [];
      const scenes = state.project?.scenes || [];
      const activeSc = getActiveScene() || scenes[0] || null;
      const sel = $("live-scenario-select");
      if (sel) {
        const curId = liveSim.selectedScenarioId || "project";
        if (isSceneLinkedSelection(curId)) {
          liveSim.selectedScenarioId = activeSc ? `scene:${activeSc.scene_id}` : "project";
        } else if (!scenarios.some((s) => s.scenario_id === curId)) {
          liveSim.selectedScenarioId = activeSc ? `scene:${activeSc.scene_id}` : "project";
        }
        const groups = [];
        if (scenes.length) {
          groups.push(
            h("optgroup", { label: "Episode Chapters (Current Scene)" },
              ...scenes.map((sc) => {
                const val = `scene:${sc.scene_id}`;
                return h("option", {
                  value: val,
                  selected: liveSim.selectedScenarioId === val,
                  text: `${sc.scene_id} · ${sc.title || "Untitled"}`,
                });
              }),
            ),
          );
        } else {
          groups.push(
            h("option", { value: "project", selected: liveSim.selectedScenarioId === "project", text: "Current Project Topic & Personas" }),
          );
        }
        if (scenarios.length) {
          groups.push(
            h("optgroup", { label: "Saved Live Scenarios" },
              ...scenarios.map((s) =>
                h("option", {
                  value: s.scenario_id,
                  selected: liveSim.selectedScenarioId === s.scenario_id,
                  text: `${s.language ? `[${s.language.toUpperCase()}] ` : ""}${s.name}`,
                }),
              ),
            ),
          );
        }
        sel.replaceChildren(...groups);
        sel.value = liveSim.selectedScenarioId;
      }

      const countChip = $("live-scenario-count");
      if (countChip) countChip.textContent = String(scenarios.length);

      const llmLang = $("live-llm-lang");
      if (llmLang && !llmLang.options.length) {
        populateLanguageSelect(llmLang, { includeAuto: true });
        llmLang.value = state.project?.language || "auto";
      }

      const listEl = $("live-scenario-list");
      if (!listEl) return;
      if (!scenarios.length) {
        listEl.replaceChildren(h("p", { class: "small muted", text: "No saved scenarios yet. Save the current Director Console, click + New Blank, or generate one with the LLM on the right." }));
        return;
      }
      listEl.replaceChildren(...scenarios.map((sc) => {
        const isSelected = liveSim.selectedScenarioId === sc.scenario_id;
        const langBadge = sc.language ? sc.language.toUpperCase() : "AUTO";
        return h("div", { class: `live-scn-row ${isSelected ? "is-active" : ""}` },
          h("div", { class: "row-between wrap-gap" },
            h("div", { class: "row-gap" },
              h("span", { class: "chip mono", text: langBadge }),
              h("strong", { class: "small", text: sc.name }),
            ),
            h("div", { class: "row-gap" },
              h("button", {
                type: "button",
                class: `btn btn-xs ${isSelected ? "btn-primary" : ""}`,
                text: isSelected ? "Loaded" : "Load",
                onclick: () => {
                  applyScenarioToConsole(sc);
                  toast(`Loaded "${sc.name}".`);
                },
              }),
              liveSim.active
                ? h("button", {
                  type: "button",
                  class: "btn btn-xs",
                  text: "Pivot",
                  onclick: () => {
                    applyScenarioToConsole(sc);
                    sendLivePivot(`Live pivot queued → "${sc.name}"!`);
                  },
                })
                : null,
              h("button", {
                type: "button",
                class: "btn btn-xs",
                text: "Rename",
                onclick: guard(async () => {
                  const nextName = prompt("Rename live scenario:", sc.name);
                  if (!nextName || !nextName.trim()) return;
                  const res = await api.request("PATCH", `/live/scenarios/${encodeURIComponent(sc.scenario_id)}`, {
                    name: nextName.trim(),
                  });
                  syncScenarioList(res, { fallbackToast: `Renamed to "${nextName.trim()}".` });
                }),
              }),
              h("button", {
                type: "button",
                class: "btn btn-xs danger-btn",
                text: "Delete",
                onclick: guard(async () => {
                  if (!confirm(`Delete live scenario "${sc.name}"?`)) return;
                  const res = await api.request("DELETE", `/live/scenarios/${encodeURIComponent(sc.scenario_id)}`);
                  if (liveSim.selectedScenarioId === sc.scenario_id) {
                    liveSim.selectedScenarioId = "project";
                  }
                  syncScenarioList(res, { fallbackToast: "Deleted live scenario." });
                }),
              }),
            ),
          ),
          sc.topic ? h("div", { class: "live-scn-topic", text: sc.topic }) : null,
        );
      }));
    }

    function supportsMp3Mse() {
      return typeof MediaSource !== "undefined" && MediaSource.isTypeSupported("audio/mpeg");
    }

    function tryPlayLiveAudio() {
      const el = $("live-audio-player");
      if (!el) return;
      const p = el.play();
      if (p && typeof p.catch === "function") {
        p.catch(() => {
          el.hidden = false;
          toast("Autoplay blocked by browser — click Play on the Live audio bar to listen.");
        });
      }
    }

    function teardownMp3Player() {
      const el = $("live-audio-player");
      liveSim.mp3Queue = [];
      liveSim.startedPlayback = false;
      liveSim.sourceBuffer = null;
      if (liveSim.mediaSource) {
        try {
          if (liveSim.mediaSource.readyState === "open") {
            liveSim.mediaSource.endOfStream();
          }
        } catch { /* ignore */ }
        liveSim.mediaSource = null;
      }
      if (el) {
        try { el.pause(); } catch { /* ignore */ }
        el.removeAttribute("src");
        try { el.load(); } catch { /* ignore */ }
        el.hidden = true;
      }
      if (liveSim.objectUrl) {
        try { URL.revokeObjectURL(liveSim.objectUrl); } catch { /* ignore */ }
        liveSim.objectUrl = "";
      }
    }

    function keepLiveEdge(el, sb) {
      if (!el || !sb || !sb.buffered || sb.buffered.length === 0) return;
      const lastIdx = sb.buffered.length - 1;
      const liveEnd = sb.buffered.end(lastIdx);
      const firstStart = sb.buffered.start(0);
      // Jump past pruned/gap regions so Chrome MSE never freezes after a swap pause.
      if (el.currentTime < firstStart) {
        el.currentTime = firstStart + 0.02;
        return;
      }
      for (let i = 0; i < sb.buffered.length - 1; i++) {
        const rangeEnd = sb.buffered.end(i);
        const nextStart = sb.buffered.start(i + 1);
        if (el.currentTime >= rangeEnd - 0.05 && el.currentTime < nextStart) {
          el.currentTime = nextStart + 0.02;
          return;
        }
      }
      // If background throttling caused > 8 s lag behind live, pull back near the live edge.
      if (liveSim.startedPlayback && !el.paused && liveEnd - el.currentTime > 8.0) {
        el.currentTime = Math.max(firstStart, liveEnd - 0.6);
      }
    }

    function pumpMp3Queue() {
      const sb = liveSim.sourceBuffer;
      const el = $("live-audio-player");
      if (!sb || !el || sb.updating) return;
      if (liveSim.mediaSource?.readyState !== "open") return;

      // Keep MSE buffer bounded on long live sessions without rewinding playback.
      if (sb.buffered.length > 0 && el.currentTime > 35 && sb.buffered.start(0) < el.currentTime - 20) {
        try {
          sb.remove(0, el.currentTime - 20);
          return;
        } catch { /* ignore */ }
      }

      if (!liveSim.mp3Queue.length) {
        keepLiveEdge(el, sb);
        if (!liveSim.startedPlayback && sb.buffered.length > 0 && sb.buffered.end(sb.buffered.length - 1) >= 0.12) {
          liveSim.startedPlayback = true;
          tryPlayLiveAudio();
        }
        return;
      }

      // Coalesce queued MP3 frames into one appendBuffer call for minimal overhead.
      let total = 0;
      for (const chunk of liveSim.mp3Queue) total += chunk.byteLength;
      const merged = new Uint8Array(total);
      let offset = 0;
      for (const chunk of liveSim.mp3Queue) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      liveSim.mp3Queue = [];

      try {
        sb.appendBuffer(merged);
      } catch (err) {
        if (err && err.name === "QuotaExceededError" && sb.buffered.length > 0 && el.currentTime > 5) {
          liveSim.mp3Queue.unshift(merged);
          try { sb.remove(0, Math.max(0, el.currentTime - 4)); } catch { /* ignore */ }
        }
      }
    }

    function initMp3Mse() {
      teardownMp3Player();
      const el = $("live-audio-player");
      if (!el) return;
      const ms = new MediaSource();
      liveSim.mediaSource = ms;
      liveSim.objectUrl = URL.createObjectURL(ms);
      el.src = liveSim.objectUrl;
      ms.addEventListener("sourceopen", () => {
        if (liveSim.mediaSource !== ms) return;
        try {
          const sb = ms.addSourceBuffer("audio/mpeg");
          try { sb.mode = "sequence"; } catch { /* ignore */ }
          liveSim.sourceBuffer = sb;
          sb.addEventListener("updateend", () => {
            keepLiveEdge(el, sb);
            if (!liveSim.startedPlayback && sb.buffered.length > 0 && sb.buffered.end(sb.buffered.length - 1) >= 0.12) {
              liveSim.startedPlayback = true;
              tryPlayLiveAudio();
            }
            pumpMp3Queue();
          });
          pumpMp3Queue();
        } catch {
          toast("Unable to initialize MP3 stream buffer.", true);
        }
      }, { once: true });
    }

    function sendMixUpdate() {
      if (liveSim.gainA) liveSim.gainA.gain.value = liveSim.muteA ? 0 : liveSim.volA;
      if (liveSim.gainB) liveSim.gainB.gain.value = liveSim.muteB ? 0 : liveSim.volB;
      if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
        liveSim.ws.send(JSON.stringify({
          type: "mix",
          vol_a: liveSim.volA,
          vol_b: liveSim.volB,
          mute_a: liveSim.muteA,
          mute_b: liveSim.muteB,
        }));
      }
    }

    function ensureAudioGraph() {
      if (!liveSim.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        liveSim.ctx = new AudioCtx({ sampleRate: 24000 });
        liveSim.gainA = liveSim.ctx.createGain();
        liveSim.gainB = liveSim.ctx.createGain();
        const panA = liveSim.ctx.createStereoPanner();
        const panB = liveSim.ctx.createStereoPanner();
        panA.pan.value = -0.2;
        panB.pan.value = 0.2;
        liveSim.gainA.connect(panA).connect(liveSim.ctx.destination);
        liveSim.gainB.connect(panB).connect(liveSim.ctx.destination);
      }
      if (liveSim.ctx.state === "suspended") {
        liveSim.ctx.resume().catch(() => {});
      }
      liveSim.gainA.gain.value = liveSim.muteA ? 0 : liveSim.volA;
      liveSim.gainB.gain.value = liveSim.muteB ? 0 : liveSim.volB;
    }

    function decodePcm16B64(b64) {
      const bin = atob(b64);
      const n = Math.floor(bin.length / 2);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let s = (bin.charCodeAt(i * 2 + 1) << 8) | bin.charCodeAt(i * 2);
        if (s >= 0x8000) s -= 0x10000;
        out[i] = s / 32768.0;
      }
      return out;
    }

    function flushPcmPlayback() {
      for (const src of liveSim.activePcmSources) {
        try { src.stop(); } catch { /* ignore */ }
      }
      liveSim.activePcmSources.clear();
      liveSim.nextTime = liveSim.ctx ? liveSim.ctx.currentTime : 0;
    }

    function schedulePcmPair(b64A, b64B) {
      ensureAudioGraph();
      const arrA = decodePcm16B64(b64A);
      const arrB = decodePcm16B64(b64B);
      const len = Math.max(arrA.length, arrB.length, 1);
      const sr = 24000;
      const bufA = liveSim.ctx.createBuffer(1, len, sr);
      const bufB = liveSim.ctx.createBuffer(1, len, sr);
      bufA.getChannelData(0).set(arrA);
      bufB.getChannelData(0).set(arrB);

      const now = liveSim.ctx.currentTime;
      // Low jitter buffer in interactive co-host mode; smoother 350 ms buffer in AI <-> AI mode.
      const leadSec = liveSim.humanRole ? 0.08 : 0.35;
      if (liveSim.nextTime < now + 0.03) {
        liveSim.nextTime = now + leadSec;
        if (!liveSim.pcmStartTime) liveSim.pcmStartTime = liveSim.nextTime;
      }
      const srcA = liveSim.ctx.createBufferSource();
      const srcB = liveSim.ctx.createBufferSource();
      srcA.buffer = bufA;
      srcB.buffer = bufB;
      srcA.connect(liveSim.gainA);
      srcB.connect(liveSim.gainB);
      liveSim.activePcmSources.add(srcA);
      liveSim.activePcmSources.add(srcB);
      srcA.onended = () => liveSim.activePcmSources.delete(srcA);
      srcB.onended = () => liveSim.activePcmSources.delete(srcB);
      srcA.start(liveSim.nextTime);
      srcB.start(liveSim.nextTime);
      liveSim.nextTime += len / sr;
    }

    function downsampleToPcm16(float32, inputRate, targetRate = 24000) {
      if (!float32 || !float32.length) return null;
      let mono = float32;
      if (inputRate !== targetRate) {
        const ratio = inputRate / targetRate;
        const outLen = Math.max(1, Math.round(float32.length / ratio));
        mono = new Float32Array(outLen);
        for (let i = 0; i < outLen; i++) {
          const pos = i * ratio;
          const idx = Math.floor(pos);
          const frac = pos - idx;
          const a = float32[Math.min(idx, float32.length - 1)] || 0;
          const b = float32[Math.min(idx + 1, float32.length - 1)] || a;
          mono[i] = a + (b - a) * frac;
        }
      }
      const pcm = new Int16Array(mono.length);
      for (let i = 0; i < mono.length; i++) {
        const s = Math.max(-1, Math.min(1, mono[i]));
        pcm[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      }
      return pcm.buffer;
    }

    function sendMicFloatChunk(float32, inputRate) {
      if (!liveSim.active || !liveSim.humanRole || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) return;
      const shouldTransmit = !liveSim.micMuted && (liveSim.vadMode === "auto" || liveSim.pttActive);
      const micBar = $("live-mic-level");
      if (micBar && float32 && float32.length) {
        if (!shouldTransmit) {
          micBar.style.width = "0%";
        } else {
          let sumSq = 0;
          for (let i = 0; i < float32.length; i += 4) {
            const v = float32[i] || 0;
            sumSq += v * v;
          }
          const rmsVal = Math.sqrt(sumSq / Math.max(1, Math.ceil(float32.length / 4)));
          micBar.style.width = `${Math.min(100, Math.round(rmsVal * 420))}%`;
        }
      }
      if (!shouldTransmit) return;
      const buf = downsampleToPcm16(float32, inputRate, 24000);
      if (buf && buf.byteLength > 0) {
        try { liveSim.ws.send(buf); } catch { /* ignore */ }
      }
    }

    async function refreshMicDevices() {
      const sel = $("live-mic-device");
      if (!sel || !navigator?.mediaDevices?.enumerateDevices) return;
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const inputs = devices.filter((d) => d.kind === "audioinput");
        if (!inputs.length) {
          sel.hidden = true;
          return;
        }
        sel.hidden = false;
        sel.replaceChildren(
          h("option", { value: "", selected: !liveSim.micDeviceId, text: "Default Mic" }),
          ...inputs.map((d, idx) => h("option", {
            value: d.deviceId,
            selected: d.deviceId === liveSim.micDeviceId,
            text: d.label || `Microphone ${idx + 1}`,
          })),
        );
      } catch { /* ignore */ }
    }

    async function startMicCapture(ws) {
      stopMicCapture();
      liveSim.micReady = false;
      liveSim.micError = "";
      updateCohostControls();
      if (!navigator?.mediaDevices?.getUserMedia) {
        liveSim.micError = "Mic unavailable (text mode)";
        updateCohostControls();
        return;
      }
      try {
        const audioConstraints = {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        };
        if (liveSim.micDeviceId) {
          audioConstraints.deviceId = { exact: liveSim.micDeviceId };
        }
        const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
        refreshMicDevices();
        if (liveSim.ws !== ws) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        liveSim.micStream = stream;
        const micCtx = new AudioCtx();
        liveSim.micCtx = micCtx;
        if (micCtx.state === "suspended") {
          await micCtx.resume().catch(() => {});
          if (liveSim.ws !== ws) return;
        }
        const src = micCtx.createMediaStreamSource(stream);
        const zeroGain = micCtx.createGain();
        zeroGain.gain.value = 0;
        let attached = false;
        if (micCtx.audioWorklet && typeof Blob !== "undefined" && typeof URL !== "undefined") {
          try {
            const workletSrc = `
              class H3PodcastMicProc extends AudioWorkletProcessor {
                process(inputs) {
                  const ch = inputs[0] && inputs[0][0];
                  if (ch && ch.length) this.port.postMessage(ch.slice(0));
                  return true;
                }
              }
              registerProcessor("h3-podcast-mic-proc", H3PodcastMicProc);
            `;
            const blobUrl = URL.createObjectURL(new Blob([workletSrc], { type: "application/javascript" }));
            try {
              await micCtx.audioWorklet.addModule(blobUrl);
            } finally {
              URL.revokeObjectURL(blobUrl);
            }
            if (liveSim.ws !== ws) return;
            const node = new AudioWorkletNode(micCtx, "h3-podcast-mic-proc");
            node.port.onmessage = (ev) => {
              if (liveSim.ws === ws && ev.data) sendMicFloatChunk(ev.data, micCtx.sampleRate);
            };
            src.connect(node);
            node.connect(zeroGain);
            zeroGain.connect(micCtx.destination);
            liveSim.micWorkletNode = node;
            attached = true;
          } catch {
            attached = false;
          }
        }
        if (liveSim.ws !== ws) return;
        if (!attached && typeof micCtx.createScriptProcessor === "function") {
          const proc = micCtx.createScriptProcessor(2048, 1, 1);
          proc.onaudioprocess = (ev) => {
            const ch = ev.inputBuffer.getChannelData(0);
            if (liveSim.ws === ws && ch && ch.length) sendMicFloatChunk(ch, micCtx.sampleRate);
          };
          src.connect(proc);
          proc.connect(zeroGain);
          zeroGain.connect(micCtx.destination);
          liveSim.micProcessor = proc;
          attached = true;
        }
        liveSim.micSource = src;
        liveSim.micZeroGain = zeroGain;
        liveSim.micReady = attached;
        if (!attached) {
          stopMicCapture();
          liveSim.micError = "Mic processor unavailable (text mode)";
        }
      } catch (err) {
        if (liveSim.ws !== ws) return;
        stopMicCapture();
        liveSim.micError = err?.name === "NotAllowedError" ? "Mic denied (text mode)" : "Mic unavailable (text mode)";
        toast("Microphone unavailable — you can still type lines to your AI co-host below.", true);
      }
      updateCohostControls();
    }

    function stopMicCapture() {
      liveSim.pttActive = false;
      liveSim.micReady = false;
      liveSim.micError = "";
      const micBar = $("live-mic-level");
      if (micBar) micBar.style.width = "0%";
      if (liveSim.micWorkletNode) {
        try { liveSim.micWorkletNode.disconnect(); } catch { /* ignore */ }
        liveSim.micWorkletNode = null;
      }
      if (liveSim.micProcessor) {
        try { liveSim.micProcessor.disconnect(); } catch { /* ignore */ }
        liveSim.micProcessor = null;
      }
      if (liveSim.micSource) {
        try { liveSim.micSource.disconnect(); } catch { /* ignore */ }
        liveSim.micSource = null;
      }
      if (liveSim.micZeroGain) {
        try { liveSim.micZeroGain.disconnect(); } catch { /* ignore */ }
        liveSim.micZeroGain = null;
      }
      if (liveSim.micStream) {
        try { liveSim.micStream.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ }
        liveSim.micStream = null;
      }
      if (liveSim.micCtx) {
        liveSim.micCtx.close().catch(() => {});
        liveSim.micCtx = null;
      }
    }

    function setPttActive(on) {
      const next = Boolean(on) && liveSim.active && Boolean(liveSim.humanRole) && liveSim.vadMode === "ptt" && !liveSim.micMuted;
      if (next === liveSim.pttActive) return;
      liveSim.pttActive = next;
      if (!next && liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
        try { liveSim.ws.send(JSON.stringify({ type: "user_turn_end" })); } catch { /* ignore */ }
      }
      updateCohostControls();
    }

    function sendUserChat() {
      const input = $("live-user-chat-input");
      if (!input) return;
      const text = input.value.trim();
      if (!text) return;
      if (!liveSim.active || !liveSim.humanRole || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) {
        toast("Click Talk Live first before sending a message.", true);
        return;
      }
      liveSim.ws.send(JSON.stringify({ type: "user_text", text }));
      input.value = "";
    }

    function updateCohostControls() {
      const state = getState();
      const nameA = state.project?.speakers?.host_a?.name || "Host A";
      const nameB = state.project?.speakers?.host_b?.name || "Host B";
      const isInteractive = Boolean(liveSim.humanRole);
      const bar = $("live-cohost-bar");
      if (bar) bar.hidden = !isInteractive;

      document.querySelectorAll?.("#live-human-role-seg button")?.forEach((b) => {
        const r = b.dataset.role || "";
        if (r === "host_a") b.textContent = `Play ${nameA}`;
        else if (r === "host_b") b.textContent = `Play ${nameB}`;
        else b.textContent = "AI ↔ AI";
        b.setAttribute("aria-pressed", String(r === liveSim.humanRole));
        b.disabled = Boolean(liveSim.active || liveSim.preparing);
      });

      const roleLbl = $("live-cohost-role-label");
      if (roleLbl && isInteractive) {
        const youName = liveSim.humanRole === "host_a" ? nameA : nameB;
        const aiName = liveSim.humanRole === "host_a" ? nameB : nameA;
        roleLbl.textContent = `You play ${youName} · Talking live with ${aiName}`;
      }

      document.querySelectorAll?.("#live-vad-seg button")?.forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.vad === liveSim.vadMode));
      });

      const muteBtn = $("btn-live-mic-mute");
      if (muteBtn) {
        muteBtn.textContent = liveSim.micMuted ? "Mic Muted" : "Mic Live";
        muteBtn.setAttribute("aria-pressed", String(liveSim.micMuted));
      }

      const pttBtn = $("btn-live-ptt");
      if (pttBtn) {
        pttBtn.hidden = liveSim.vadMode !== "ptt";
        pttBtn.disabled = !liveSim.active || !isInteractive || liveSim.micMuted;
        pttBtn.textContent = liveSim.pttActive ? "Talking… (Release)" : "Hold to Talk (Space)";
        pttBtn.classList?.toggle("is-talking", Boolean(liveSim.pttActive));
      }

      const micChip = $("live-mic-status");
      if (micChip) {
        if (!liveSim.active) {
          micChip.textContent = liveSim.vadMode === "ptt" ? "Push-to-Talk ready" : "Open mic ready";
        } else if (liveSim.micError) {
          micChip.textContent = liveSim.micError;
        } else if (liveSim.micMuted) {
          micChip.textContent = "Mic muted";
        } else if (!liveSim.micReady) {
          micChip.textContent = "Connecting mic…";
        } else if (liveSim.vadMode === "ptt") {
          micChip.textContent = liveSim.pttActive ? "Speaking…" : "Hold Space to talk";
        } else {
          micChip.textContent = "Mic live";
        }
      }

      const chatInput = $("live-user-chat-input");
      const chatSend = $("btn-live-user-send");
      if (chatInput) chatInput.disabled = !liveSim.active || !isInteractive;
      if (chatSend) chatSend.disabled = !liveSim.active || !isInteractive;
    }

    function appendTranscript(role, delta) {
      if (!delta) return;
      const feed = $("live-transcript");
      if (!feed) return;
      const state = getState();
      const isA = role === "host_a";
      const name = isA ? (state.project?.speakers?.host_a?.name || "Host A") : (state.project?.speakers?.host_b?.name || "Host B");
      const slotKey = isA ? "a" : "b";
      if (liveSim.lastBubbleSpeaker === role && liveSim.lastSpeakerEl[slotKey]) {
        liveSim.lastSpeakerEl[slotKey].textContent += delta;
      } else {
        const body = h("span", { text: delta });
        const bubble = h("div", { class: `live-bubble ${isA ? "is-a" : "is-b"}` },
          h("strong", { class: `small ${isA ? "host-a-text" : "host-b-text"}`, text: name }),
          body,
        );
        feed.appendChild(bubble);
        liveSim.lastSpeakerEl[slotKey] = body;
        liveSim.lastBubbleSpeaker = role;
      }
      feed.scrollTop = feed.scrollHeight;
    }

    function appendMarker(text) {
      const feed = $("live-transcript");
      if (!feed) return;
      liveSim.lastBubbleSpeaker = "";
      feed.appendChild(h("div", { class: "live-pivot-marker", text }));
      feed.scrollTop = feed.scrollHeight;
    }

    function updateButtons() {
      const state = getState();
      const backend = state.project?.serving?.backend || "";
      const isCloud = backend === "gemini_live" || backend === "gemini_live_duplex";
      const canLive = Boolean(state.boot?.gpu) || Boolean((state.project?.serving?.endpoint_url || "").trim()) || isCloud;
      const stepBtn = document.querySelector(".step-live");
      if (stepBtn) stepBtn.classList.toggle("is-live", liveSim.active);
      $("step-sub-live").textContent = liveSim.active ? "ON AIR" : (canLive ? "Real-time sim" : "Scenarios (CPU)");
      const startBtn = $("btn-live-start");
      startBtn.disabled = !canLive || liveSim.active || Boolean(liveSim.preparing || liveSim.saving);
      startBtn.textContent = liveSim.humanRole ? "Talk Live" : "Go Live";
      startBtn.title = canLive ? "" : "Requires Studio (GPU), Gemini Live cloud backend, or a remote Haru Server URL. Scenarios and AI generator work here in Workshop.";
      $("btn-live-stop").disabled = !liveSim.active;
      $("btn-live-pivot").disabled = !liveSim.active;
      const nudgeBtn = $("btn-live-nudge");
      if (nudgeBtn) nudgeBtn.disabled = !liveSim.active;
      renderLiveBeatsUI();
      updateCohostControls();
      const saveModeEl = $("live-save-mode");
      const rawTargetSid = liveSim.takeId ? (liveSim.takeSceneId || "") : selectedSceneIdFromDropdown();
      if (saveModeEl) {
        saveModeEl.disabled = !rawTargetSid;
        if (!rawTargetSid) saveModeEl.value = "new";
        else saveModeEl.value = liveSim.saveMode === "new" ? "new" : "scene";
      }
      const effectiveTargetSid = liveSim.saveMode === "new" ? "" : rawTargetSid;
      const saveBtn = $("btn-live-save");
      if (saveBtn) {
        saveBtn.disabled = !liveSim.takeId || Boolean(liveSim.saving || liveSim.preparing);
        if (effectiveTargetSid) {
          saveBtn.textContent = `Save Take → ${effectiveTargetSid}`;
          saveBtn.title = `Save this live recording as the active take for ${effectiveTargetSid} (any existing take is archived in Saved Takes).`;
        } else {
          saveBtn.textContent = "Save Take as New Chapter";
          saveBtn.title = "Save this live recording as a new dual-stem chapter in your episode.";
        }
      }
      const badge = $("live-badge");
      badge.textContent = liveSim.active
        ? (liveSim.humanRole ? "ON AIR · CO-HOST" : "ON AIR · 7.5 Hz")
        : (canLive ? (liveSim.humanRole ? "Co-Host Standby" : "Standby") : "Workshop · CPU");
      badge.className = `chip mono ${liveSim.active ? "chip-danger" : ""}`;
      const liveBanner = $("workshop-banner-live");
      if (liveBanner) {
        if (!canLive) {
          liveBanner.textContent = "Workshop CPU Mode: You can create, edit, and LLM-generate Live Studio scenarios here. Select Gemini Live (Cloud), open Studio (GPU), or configure a remote Haru Server URL to Go Live.";
          liveBanner.hidden = false;
        } else {
          liveBanner.hidden = true;
        }
      }
    }

    function seedFieldsFromProject(force = false, explicitScene = null) {
      const state = getState();
      if (!state.project) return;
      const sc = explicitScene || getActiveScene();
      const sid = sc?.scene_id || "";
      const fp = sceneSeedFingerprint(state.project, sc);
      const projectChanged = liveSim.seededProjectId !== state.project.project_id;
      const sceneChanged = liveSim.seededSceneId !== sid;
      const contentChanged = liveSim.seededSceneFingerprint !== fp;
      if (!force) {
        if (liveSim.active) return;
        if (!isSceneLinkedSelection() && !projectChanged) return;
        if (!projectChanged && !sceneChanged && (!contentChanged || liveSim.consoleDirty)) return;
      }
      liveSim.seededProjectId = state.project.project_id;
      liveSim.seededSceneId = sid;
      liveSim.seededSceneFingerprint = fp;
      liveSim.consoleDirty = false;
      liveSim.selectedScenarioId = sid ? `scene:${sid}` : "project";
      const spks = state.project.speakers;
      $("live-topic").value = sc?.title || state.project.title || "";
      $("live-background").value = sc?.haru_cues?.background || sc?.haru_cues?.situation_a || state.project.topic_or_draft || "";
      $("live-persona-a").value = spks.host_a.speaking_style || "";
      $("live-persona-b").value = spks.host_b.speaking_style || "";
      $("live-twist").value = "";
      liveSim.relationship = state.project.relationship || "";
      if ($("live-relationship")) $("live-relationship").value = liveSim.relationship;
      const liveLangSel = $("live-language");
      if (liveLangSel) {
        populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
        const effLang = sc?.language || ((state.project.language && state.project.language !== "auto") ? state.project.language : "");
        liveLangSel.value = effLang;
      }
      liveSim.firstSpeaker = sc?.first_speaker || "host_a";
      liveSim.firstSpeakerExplicit = false;
      const cfg = Number(sc?.guidance_scale || 1.7);
      if ($("live-cfg")) $("live-cfg").value = String(cfg);
      if ($("live-cfg-val")) $("live-cfg-val").textContent = cfg.toFixed(2);
      liveSim.beats = normalizeBeatsList(sc?.display_script || []);
      liveSim.beatsDirty = false;
    }

    function render() {
      const state = getState();
      if (!state.project) return;
      renderLanguageWarnings();
      seedFieldsFromProject(false);
      const liveLangSel = $("live-language");
      if (liveLangSel && !liveLangSel.options.length) {
        populateLanguageSelect(liveLangSel, { includeInherit: true, projectLang: state.project.language || state.scriptLanguage });
        liveLangSel.value = (state.project.language && state.project.language !== "auto") ? state.project.language : "";
      }
      const nameA = state.project.speakers.host_a.name || "Host A";
      const nameB = state.project.speakers.host_b.name || "Host B";
      const tagA = liveSim.humanRole === "host_a" ? "YOU" : (liveSim.humanRole === "host_b" ? "AI" : "Host A");
      const tagB = liveSim.humanRole === "host_b" ? "YOU" : (liveSim.humanRole === "host_a" ? "AI" : "Host B");
      $("live-name-a").textContent = `${tagA} · ${nameA}`;
      $("live-name-b").textContent = `${tagB} · ${nameB}`;
      if ($("live-avatar-label-a")) $("live-avatar-label-a").textContent = liveSim.humanRole ? `${tagA} · ${nameA}` : nameA;
      if ($("live-avatar-label-b")) $("live-avatar-label-b").textContent = liveSim.humanRole ? `${tagB} · ${nameB}` : nameB;
      $("live-persona-label-a").textContent = nameA;
      $("live-persona-label-b").textContent = nameB;
      document.querySelectorAll("#live-first-seg button").forEach((b) => {
        const isA = b.dataset.first === "host_a";
        b.textContent = `${isA ? nameA : nameB} leads`;
        b.setAttribute("aria-pressed", String(b.dataset.first === liveSim.firstSpeaker));
      });
      renderLiveBeatsUI();
      renderScenariosUI();
      updateButtons();
    }

    function stopSession() {
      if (liveSim.ws) {
        try {
          if (liveSim.ws.readyState === WebSocket.OPEN) {
            liveSim.ws.send(JSON.stringify({ type: "stop" }));
          }
          liveSim.ws.close();
        } catch { /* ignore */ }
        liveSim.ws = null;
      }
      teardownMp3Player();
      stopMicCapture();
      flushPcmPlayback();
      if (liveSim.ctx) {
        liveSim.ctx.close().catch(() => {});
        liveSim.ctx = null;
        liveSim.gainA = null;
        liveSim.gainB = null;
      }
      liveSim.active = false;
      liveSim.nextTime = 0;
      liveSim.pcmStartTime = 0;
      avatarStage?.clearLiveBuffer();
      $("live-meter-a").style.width = "0%";
      $("live-meter-b").style.width = "0%";
      updateButtons();
    }

    function resetForProjectSwitch() {
      stopSession();
      liveSim.preparing = null;
      liveSim.saving = null;
      liveSim.takeId = null;
      liveSim.seededProjectId = "";
      liveSim.seededSceneId = "";
      liveSim.seededSceneFingerprint = "";
      liveSim.consoleDirty = false;
      liveSim.selectedScenarioId = "project";
      liveSim.takeSceneId = "";
      $("live-transcript").replaceChildren();
      $("live-clock").textContent = fmtTime(0);
    }

    function openWebSocket() {
      const state = getState();
      if (!state.project) return;
      stopMixer(true);
      teardownMp3Player();
      liveSim.nextTime = 0;
      liveSim.pcmStartTime = 0;
      avatarStage?.clearLiveBuffer();
      liveSim.firstSpeakerExplicit = false;
      liveSim.lastBubbleSpeaker = "";
      liveSim.lastSpeakerEl = { a: null, b: null };
      const isInteractive = Boolean(liveSim.humanRole);
      liveSim.transport = isInteractive ? "pcm16" : (supportsMp3Mse() ? "ws_mp3" : "http_mp3");
      if (liveSim.transport === "ws_mp3") {
        initMp3Mse();
      } else if (isInteractive) {
        ensureAudioGraph();
      }
      $("live-transcript").replaceChildren();
      appendMarker(
        isInteractive
          ? "Connecting to Interactive Live Studio (low-latency PCM16)…"
          : "Connecting to Haru Live Studio…",
      );

      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/podcast/api/live/ws?id=${encodeURIComponent(state.project.project_id)}`;
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      liveSim.ws = ws;
      liveSim.active = true;
      liveSim.takeId = null;
      liveSim.takeSceneId = selectedSceneIdFromDropdown();
      let sessionId = null;
      updateButtons();

      ws.onopen = () => {
        if (liveSim.ws !== ws) return;
        ws.send(JSON.stringify({
          type: "start",
          audio_transport: liveSim.transport,
          human_role: liveSim.humanRole || "",
          vad_mode: liveSim.vadMode || "auto",
          vol_a: liveSim.volA,
          vol_b: liveSim.volB,
          mute_a: liveSim.muteA,
          mute_b: liveSim.muteB,
          anti_loop: Boolean($("live-anti-loop")?.checked ?? true),
          ...currentDirectionPayload(),
        }));
        if (isInteractive) {
          startMicCapture(ws);
        }
      };
      ws.onmessage = (ev) => {
        if (liveSim.ws !== ws) return;
        if (ev.data instanceof ArrayBuffer) {
          if (liveSim.audioFormat === "mp3" && liveSim.transport === "ws_mp3") {
            liveSim.mp3Queue.push(new Uint8Array(ev.data));
            pumpMp3Queue();
          }
          return;
        }
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch {
          return;
        }
        if (msg.type === "ready") {
          sessionId = msg.session_id;
          liveSim.audioFormat = msg.audio_format || "pcm16";
          if (liveSim.audioFormat === "mp3") {
            const kbps = msg.bitrate_kbps || 96;
            $("live-stream-meta").textContent = `24 kHz Stereo MP3 · ${kbps} kbps (${liveSim.transport === "ws_mp3" ? "WS" : "HTTP"})`;
            if (liveSim.transport === "http_mp3" && msg.stream_url) {
              const el = $("live-audio-player");
              if (el) {
                el.src = msg.stream_url;
                tryPlayLiveAudio();
              }
            }
          } else {
            teardownMp3Player();
            ensureAudioGraph();
            $("live-stream-meta").textContent = msg.human_role
              ? "24 kHz Interactive PCM16 · Low Latency"
              : "24 kHz Stereo PCM16 (fallback)";
          }
          if (msg.human_role) {
            const youName = msg.human_role === "host_a" ? msg.host_a : msg.host_b;
            const aiName = msg.human_role === "host_a" ? msg.host_b : msg.host_a;
            appendMarker(`● Co-host call live · You (${youName}) ↔ AI (${aiName})`);
          } else {
            appendMarker(`● Live started · ${msg.host_a} & ${msg.host_b} on air (${liveSim.audioFormat.toUpperCase()})`);
          }
        } else if (msg.type === "barge_in") {
          flushPcmPlayback();
          avatarStage?.clearLiveBuffer();
        } else if (msg.type === "frame") {
          if (liveSim.takeId !== sessionId) {
            liveSim.takeId = sessionId;
            updateButtons();
          }
          if (msg.audio_a && msg.audio_b) {
            schedulePcmPair(msg.audio_a, msg.audio_b);
          }
          $("live-clock").textContent = fmtTime((msg.elapsed_s || 0) * 1000);
          $("live-meter-a").style.width = `${Math.min(100, Math.round((msg.rms_a || 0) * 650))}%`;
          $("live-meter-b").style.width = `${Math.min(100, Math.round((msg.rms_b || 0) * 650))}%`;
          avatarStage?.pushLiveFrame(msg);
          if (msg.text_a) appendTranscript("host_a", msg.text_a);
          if (msg.text_b) appendTranscript("host_b", msg.text_b);
        } else if (msg.type === "pivoting") {
          avatarStage?.triggerReaction("both", "surprised", 1.1, 3);
          const langTag = msg.language ? `[${String(msg.language).toUpperCase()}] ` : "";
          const changeTags = Array.isArray(msg.changes) && msg.changes.length
            ? ` (${msg.changes.map((c) => c.replace("persona_a", "persona A").replace("persona_b", "persona B")).join(", ")})`
            : "";
          const beatTag = msg.beat_count ? ` · ${msg.beat_count} ${msg.beat_count === 1 ? "beat" : "beats"}` : "";
          appendMarker(`⚡ Continuing & pivoting ${langTag}${changeTags}${beatTag} → ${msg.twist || msg.topic || "updated direction"}…`);
        } else if (msg.type === "pivoted") {
          const langTag = msg.language ? ` [${String(msg.language).toUpperCase()}]` : "";
          const beatTag = msg.beat_count ? ` · ${msg.beat_count} guided ${msg.beat_count === 1 ? "beat" : "beats"}` : "";
          const modeTag = msg.inline_inject ? " (live input.text)" : "";
          if (msg.first_speaker === "host_a" || msg.first_speaker === "host_b") {
            liveSim.firstSpeaker = msg.first_speaker;
            render();
          }
          appendMarker(`✓ Live pivot active${modeTag}${langTag}${beatTag} at ${fmtTime((msg.elapsed_s || 0) * 1000)}`);
        } else if (msg.type === "beat_triggered") {
          avatarStage?.triggerReaction(msg.speaker === "host_b" ? "host_b" : "host_a", "smile", 1.4, -4);
          const num = typeof msg.index === "number" ? `#${msg.index + 1}` : "";
          const kind = msg.auto ? "⏱ Auto beat" : "▶ Beat";
          const spk = msg.speaker_name || (msg.speaker === "host_b" ? "Host B" : "Host A");
          const snippet = String(msg.cue || msg.text || "").slice(0, 72);
          appendMarker(`${kind} ${num} → ${spk} at ${fmtTime((msg.elapsed_s || 0) * 1000)}: ${snippet}`);
        } else if (msg.type === "rollover") {
          const how = msg.native_continuation ? "via AmphionLive --continuation" : "seamlessly";
          appendMarker(`↻ Refreshed live memory window ${how} at ${fmtTime((msg.elapsed_s || 0) * 1000)}`);
        } else if (msg.type === "anti_loop") {
          const st = getState();
          const nextName = msg.next_speaker === "host_b"
            ? (st.project?.speakers?.host_b?.name || "Host B")
            : msg.next_speaker === "host_a"
              ? (st.project?.speakers?.host_a?.name || "Host A")
              : "";
          const action = msg.reason === "monologue"
            ? `Mic handoff to ${nextName || "partner"}`
            : msg.reason === "manual_nudge"
              ? `Manual fresh angle (${nextName || "next host"})`
              : `Fresh-angle nudge (${nextName || "next host"})`;
          appendMarker(`✦ Continuing at ${fmtTime((msg.elapsed_s || 0) * 1000)} → ${action}`);
        } else if (msg.type === "error") {
          showRunError(msg.error);
          toast(String(msg.error).split("\n")[0], true);
          stopSession();
        } else if (msg.type === "ended") {
          appendMarker(`■ Session ended (${msg.duration_s || 0}s recorded)`);
          stopSession();
        }
      };
      ws.onerror = () => {
        if (liveSim.ws !== ws) return;
        toast("Live WebSocket error.", true);
        stopSession();
      };
      ws.onclose = () => {
        if (liveSim.ws === ws) {
          liveSim.ws = null;
          stopSession();
        }
      };
    }

    function bindEvents() {
      $("live-scenario-select").addEventListener("change", (e) => {
        const key = e.target.value;
        if (key.startsWith("scene:")) {
          const sid = key.slice("scene:".length);
          const state = getState();
          const targetSc = (state.project?.scenes || []).find((s) => s.scene_id === sid) || null;
          setActiveSceneId(sid);
          liveSim.selectedScenarioId = key;
          seedFieldsFromProject(true, targetSc);
          render();
          toast(
            liveSim.active
              ? `Loaded ${sid} into Live Director Console — click Apply Live Pivot to switch on air.`
              : `Loaded ${sid}${targetSc?.title ? ` · ${targetSc.title}` : ""} into Live Director Console.`,
          );
          return;
        }
        if (key === "project") {
          liveSim.selectedScenarioId = "project";
          seedFieldsFromProject(true);
          render();
          return;
        }
        const sc = getScenarioById(key);
        if (!sc) return;
        applyScenarioToConsole(sc);
        toast(`Loaded "${sc.name}" into Live Director Console.`);
      });

      for (const fieldId of ["live-topic", "live-background", "live-relationship", "live-persona-a", "live-persona-b", "live-twist"]) {
        $(fieldId)?.addEventListener("input", () => {
          if (fieldId === "live-relationship") liveSim.relationship = $("live-relationship").value.trim();
          liveSim.consoleDirty = true;
        });
      }

      $("btn-live-scn-toggle").addEventListener("click", () => {
        liveSim.drawerOpen = !liveSim.drawerOpen;
        $("live-scenario-drawer").hidden = !liveSim.drawerOpen;
        $("btn-live-scn-toggle").setAttribute("aria-expanded", String(liveSim.drawerOpen));
        if (liveSim.drawerOpen) renderScenariosUI();
      });

      $("btn-live-scn-save").addEventListener("click", guard(async () => {
        const dir = currentDirectionPayload();
        const cur = liveSim.selectedScenarioId !== "project" ? getScenarioById(liveSim.selectedScenarioId) : null;
        if (cur) {
          const res = await api.request("PATCH", `/live/scenarios/${encodeURIComponent(cur.scenario_id)}`, {
            ...dir,
            name: cur.name,
          });
          syncScenarioList(res, { fallbackToast: `Saved changes to "${cur.name}".` });
          return;
        }
        const name = prompt("Name for this Live Studio scenario:", dir.topic || "My Live Scenario");
        if (!name || !name.trim()) return;
        const res = await api.post("/live/scenarios", { name: name.trim(), ...dir });
        syncScenarioList(res, { selectScenario: true, fallbackToast: `Saved "${name.trim()}".` });
      }));

      $("btn-live-scn-save-as").addEventListener("click", guard(async () => {
        const dir = currentDirectionPayload();
        const cur = getScenarioById(liveSim.selectedScenarioId);
        const suggested = cur ? `${cur.name} (Copy)` : (dir.topic || "New Live Scenario");
        const name = prompt("Save current Live Director Console as:", suggested);
        if (!name || !name.trim()) return;
        const res = await api.post("/live/scenarios", { name: name.trim(), ...dir });
        syncScenarioList(res, { selectScenario: true, fallbackToast: `Saved "${name.trim()}".` });
      }));

      $("btn-live-scn-blank").addEventListener("click", guard(async () => {
        const state = getState();
        const name = prompt("New blank live scenario name:", "Untitled Live Topic");
        if (!name || !name.trim()) return;
        const res = await api.post("/live/scenarios", {
          name: name.trim(),
          language: state.project?.language && state.project.language !== "auto" ? state.project.language : "",
          topic: "",
          background: "",
          persona_a: "",
          persona_b: "",
          twist: "",
          first_speaker: "host_a",
        });
        syncScenarioList(res, { applyScenario: true, fallbackToast: `Created "${name.trim()}".` });
      }));

      $("btn-live-scn-reset").addEventListener("click", guard(async () => {
        const res = await api.post("/live/scenarios/reset", {});
        syncScenarioList(res, { fallbackToast: "Restored built-in scenarios." });
      }));

      bindTabs([
        ["tab-live-llm-built", "panel-live-llm-built"],
        ["tab-live-llm-paste", "panel-live-llm-paste"],
      ]);

      bindTabs([
        ["tab-live-topic", "panel-live-topic"],
        ["tab-live-personas", "panel-live-personas"],
      ]);

      const pidQuery = () => {
        const state = getState();
        return state.project ? `?id=${encodeURIComponent(state.project.project_id)}` : "";
      };

      $("btn-live-llm-copy").addEventListener("click", guard(async () => {
        const res = await api.post(`/live/scenarios/prompt${pidQuery()}`, {
          topic: $("live-llm-topic").value.trim(),
          persona_hint: $("live-llm-personas").value.trim(),
          background_hint: $("live-llm-bg").value.trim(),
          language: $("live-llm-lang").value || "auto",
        });
        await copyText(res.prompt);
        toast("Scenario generator prompt copied. Paste into any LLM, then paste its JSON reply below.");
      }));

      $("btn-live-llm-parse").addEventListener("click", guard(async () => {
        const res = await api.post(`/live/scenarios/parse${pidQuery()}`, {
          reply: $("live-llm-paste-reply").value,
          language: $("live-llm-lang").value || "auto",
        });
        $("live-llm-paste-reply").value = "";
        syncScenarioList(res, { applyScenario: true, fallbackToast: "Parsed and loaded live scenario." });
      }));

      $("btn-live-llm-generate").addEventListener("click", guard(async () => {
        const btn = $("btn-live-llm-generate");
        btn.disabled = true;
        try {
          const res = await api.post(`/live/scenarios/generate${pidQuery()}`, {
            topic: $("live-llm-topic").value.trim(),
            persona_hint: $("live-llm-personas").value.trim(),
            background_hint: $("live-llm-bg").value.trim(),
            language: $("live-llm-lang").value || "auto",
            writer: currentWriterPayload(),
          });
          syncScenarioList(res, { applyScenario: true, fallbackToast: "Generated and loaded live scenario!" });
        } finally {
          btn.disabled = false;
        }
      }));

      document.querySelectorAll("#live-first-seg button").forEach((b) => {
        b.addEventListener("click", () => {
          liveSim.firstSpeaker = b.dataset.first;
          liveSim.consoleDirty = true;
          if (liveSim.active) liveSim.firstSpeakerExplicit = true;
          render();
        });
      });

      $("btn-live-beat-add")?.addEventListener("click", () => {
        if ((liveSim.beats || []).length >= 16) {
          toast("Maximum 16 live guided beats.", true);
          return;
        }
        const prev = liveSim.beats[liveSim.beats.length - 1];
        const nextSpeaker = prev ? (prev.speaker === "host_a" ? "host_b" : "host_a") : liveSim.firstSpeaker;
        liveSim.beats.push({ speaker: nextSpeaker, cue: "", text: "" });
        liveSim.beatsDirty = true;
        liveSim.consoleDirty = true;
        renderLiveBeatsUI();
      });

      $("btn-live-beats-import")?.addEventListener("click", () => {
        const sc = getActiveScene();
        const imported = normalizeBeatsList(sc?.display_script || []);
        if (!imported.length) {
          toast("Current Step 1 chapter has no beats to import.", true);
          return;
        }
        liveSim.beats = imported;
        liveSim.beatsDirty = true;
        liveSim.consoleDirty = true;
        renderLiveBeatsUI();
        toast(`Loaded ${imported.length} guided beats from ${sc.title || sc.scene_id}.`);
      });

      $("btn-live-beats-clear")?.addEventListener("click", () => {
        liveSim.beats = [];
        liveSim.beatsDirty = false;
        liveSim.consoleDirty = true;
        renderLiveBeatsUI();
        toast("Cleared live guided beats.");
      });

      $("live-cfg").addEventListener("input", (e) => {
        liveSim.consoleDirty = true;
        $("live-cfg-val").textContent = Number(e.target.value).toFixed(2);
      });

      $("live-anti-loop").addEventListener("change", (e) => {
        const on = Boolean(e.target.checked);
        if (liveSim.active && liveSim.ws?.readyState === WebSocket.OPEN) {
          liveSim.ws.send(JSON.stringify({ type: "config", anti_loop: on }));
          toast(on ? "Auto anti-loop enabled." : "Auto anti-loop paused.");
        }
      });

      $("live-language").addEventListener("change", (e) => {
        liveSim.consoleDirty = true;
        sendLivePivot(`Live language switch queued → ${e.target.selectedOptions[0]?.textContent || e.target.value || "Auto"}!`);
      });

      document.querySelectorAll("#live-twist-chips button").forEach((b) => {
        b.addEventListener("click", () => {
          $("live-twist").value = b.dataset.twist || "";
          sendLivePivot("Live twist queued — hosts will react on the next beat!");
        });
      });

      $("live-vol-a").addEventListener("input", (e) => { liveSim.volA = Number(e.target.value); sendMixUpdate(); });
      $("live-vol-b").addEventListener("input", (e) => { liveSim.volB = Number(e.target.value); sendMixUpdate(); });
      $("btn-live-mute-a").addEventListener("click", (e) => {
        liveSim.muteA = !liveSim.muteA;
        e.currentTarget.setAttribute("aria-pressed", String(liveSim.muteA));
        sendMixUpdate();
      });
      $("btn-live-mute-b").addEventListener("click", (e) => {
        liveSim.muteB = !liveSim.muteB;
        e.currentTarget.setAttribute("aria-pressed", String(liveSim.muteB));
        sendMixUpdate();
      });

      document.querySelectorAll?.("#live-human-role-seg button")?.forEach((b) => {
        b.addEventListener("click", () => {
          if (liveSim.active || liveSim.preparing) return;
          liveSim.humanRole = b.dataset.role || "";
          if (liveSim.humanRole) refreshMicDevices();
          render();
        });
      });

      $("live-mic-device")?.addEventListener("change", (e) => {
        liveSim.micDeviceId = String(e.target.value || "");
      });

      $("live-save-mode")?.addEventListener("change", (e) => {
        liveSim.saveMode = e.target.value === "new" ? "new" : "scene";
        updateButtons();
      });

      document.querySelectorAll?.("#live-vad-seg button")?.forEach((b) => {
        b.addEventListener("click", () => {
          const next = b.dataset.vad === "ptt" ? "ptt" : "auto";
          if (liveSim.vadMode === "ptt" && liveSim.pttActive && next !== "ptt") {
            setPttActive(false);
          }
          liveSim.vadMode = next;
          updateCohostControls();
        });
      });

      $("btn-live-mic-mute")?.addEventListener("click", () => {
        liveSim.micMuted = !liveSim.micMuted;
        if (liveSim.micMuted && liveSim.pttActive) setPttActive(false);
        updateCohostControls();
      });

      const pttBtn = $("btn-live-ptt");
      if (pttBtn) {
        pttBtn.addEventListener("pointerdown", (e) => {
          e.preventDefault();
          setPttActive(true);
        });
        pttBtn.addEventListener("pointerup", () => setPttActive(false));
        pttBtn.addEventListener("pointerleave", () => setPttActive(false));
        pttBtn.addEventListener("pointercancel", () => setPttActive(false));
      }

      document.addEventListener?.("keydown", (e) => {
        if (e.code !== "Space" || e.repeat) return;
        if (!liveSim.active || !liveSim.humanRole || liveSim.vadMode !== "ptt" || liveSim.micMuted) return;
        const tag = String(e.target?.tagName || "").toUpperCase();
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target?.isContentEditable) return;
        e.preventDefault();
        setPttActive(true);
      });
      document.addEventListener?.("keyup", (e) => {
        if (e.code !== "Space") return;
        if (liveSim.pttActive) {
          e.preventDefault();
          setPttActive(false);
        }
      });

      $("btn-live-user-send")?.addEventListener("click", () => sendUserChat());
      $("live-user-chat-input")?.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          sendUserChat();
        }
      });

      $("btn-live-start").addEventListener("click", guard(async () => {
        const state = getState();
        if (!state.project || liveSim.active || liveSim.preparing || liveSim.saving) return;
        const projectId = state.project.project_id;
        const attempt = {};
        liveSim.preparing = attempt;
        updateButtons();
        showRunError("");
        try {
          await flushDirty();
          if (liveSim.preparing !== attempt) return;
          const prep = await api.post(`/live/prepare?id=${encodeURIComponent(projectId)}`, {
            human_role: liveSim.humanRole || "",
          });
          if (liveSim.preparing !== attempt) return;
          if (!prep.ready) {
            await waitForRun(prep.run.id, {
              initialStatus: "Preparing Haru for Live Studio…",
              metaLabel: "stage · live prepare",
              isCancelled: () => liveSim.preparing !== attempt,
            });
          }
          if (liveSim.preparing === attempt) openWebSocket();
        } finally {
          if (liveSim.preparing === attempt) {
            liveSim.preparing = null;
            $("run-pill").hidden = true;
            showRunProgress("");
            updateButtons();
          }
        }
      }));

      $("btn-live-stop").addEventListener("click", () => {
        stopSession();
        toast("Stopped Live Studio session.");
      });

      $("btn-live-pivot").addEventListener("click", () => {
        sendLivePivot("Live pivot queued — hosts will transition on the next pause!", { warnIfIdle: true });
      });

      $("btn-live-nudge")?.addEventListener("click", () => {
        if (!liveSim.active || !liveSim.ws || liveSim.ws.readyState !== WebSocket.OPEN) {
          toast("Go Live first before nudging a fresh angle.", true);
          return;
        }
        liveSim.ws.send(JSON.stringify({ type: "nudge" }));
        toast("Fresh-angle nudge queued — hosts will pivot forward seamlessly.");
      });

      $("btn-live-save").addEventListener("click", guard(async () => {
        const state = getState();
        if (!state.project || !liveSim.takeId || liveSim.preparing || liveSim.saving) return;
        const projectId = state.project.project_id;
        const targetSid = liveSim.saveMode === "new" ? "" : (liveSim.takeSceneId || "");
        const take = {
          session_id: liveSim.takeId,
          title: $("live-topic").value.trim(),
          target_scene_id: targetSid,
        };
        liveSim.saving = take;
        updateButtons();
        try {
          await flushDirty();
          if (liveSim.saving !== take) return;
          const res = await api.post(`/live/save?id=${encodeURIComponent(projectId)}`, take);
          if (liveSim.saving !== take || getState().project?.project_id !== projectId) return;
          liveSim.takeId = null;
          liveSim.takeSceneId = "";
          setProjectPayload(res, { preserveEdits: true });
          toast(res.status || "Saved live recording.");
        } finally {
          if (liveSim.saving === take) {
            liveSim.saving = null;
            updateButtons();
          }
        }
      }));
    }

    function getHeardAudioClockSec() {
      if (!liveSim.active) return 0;
      if (liveSim.audioFormat === "mp3") {
        const el = $("live-audio-player");
        if (el && Number.isFinite(el.currentTime) && el.currentTime > 0) return el.currentTime;
      } else if (liveSim.ctx && liveSim.pcmStartTime > 0) {
        return Math.max(0, liveSim.ctx.currentTime - liveSim.pcmStartTime);
      }
      return 0;
    }

    return Object.assign(liveSim, {
      render,
      stopSession,
      resetForProjectSwitch,
      bindEvents,
      getHeardAudioClockSec,
    });
  }

  return { createLiveController };
})();
