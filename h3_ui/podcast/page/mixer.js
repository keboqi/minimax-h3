"use strict";

// Synchronized 3-Bus WebAudio playback engine and karaoke word highlighter for Podcast Studio Step 5.
window.H3PodcastMixer = (() => {
  function createMixer({ $, h, toast, fmtTime, getState }) {
    const mixer = {
      ctx: null,
      buffers: { a: null, b: null, sfx: null },
      sources: { a: null, b: null, sfx: null },
      gains: { a: null, b: null, sfx: null },
      panners: { a: null, b: null, sfx: null },
      analysers: { a: null, b: null, sfx: null },
      vuData: null,
      vol: { a: 0.95, b: 0.95, sfx: 1.0 },
      pan: { a: -0.2, b: 0.2, sfx: 0.0 },
      mute: { a: false, b: false, sfx: false },
      solo: { a: false, b: false, sfx: false },
      playing: false,
      startCtxTime: 0,
      offsetSec: 0,
      durationSec: 0,
      loadedKey: "",
      raf: 0,
      _wordsSource: null,
      _wordsByRole: { host_a: [], host_b: [] },
      _lastActiveWord: { host_a: -2, host_b: -2 },
      _renderedSceneId: "",
      _renderedWordsSource: null,
      _activeSceneId: "",
    };

    function syncFromProject(project) {
      const { host_a, host_b } = project.speakers;
      const sfx = project.sfx_bus;
      mixer.pan = { a: host_a.pan, b: host_b.pan, sfx: sfx.pan };
      mixer.vol = {
        a: 10 ** (host_a.volume_db / 20),
        b: 10 ** (host_b.volume_db / 20),
        sfx: 10 ** (sfx.gain_db / 20),
      };
      mixer.mute = { a: false, b: false, sfx: false };
      mixer.solo = { a: false, b: false, sfx: false };
      mixer.loadedKey = "";
      mixer._renderedSceneId = "";
      mixer._renderedWordsSource = null;
      mixer._activeSceneId = "";
    }

    function invalidateCache() {
      mixer.loadedKey = "";
      mixer._wordsSource = null;
      mixer._lastActiveWord = { host_a: -2, host_b: -2 };
      mixer._renderedSceneId = "";
      mixer._renderedWordsSource = null;
      mixer._activeSceneId = "";
    }

    const VU_SEGS = 14;
    function ensureVuMeters() {
      for (const k of ["a", "b", "sfx"]) {
        const track = $(`bus-vu-${k}`);
        if (!track || track.children.length === VU_SEGS) continue;
        const segs = [];
        for (let i = 0; i < VU_SEGS; i++) {
          segs.push(h("span", { class: `bus-vu-seg ${i >= VU_SEGS - 2 ? "is-peak" : ""}` }));
        }
        track.replaceChildren(...segs);
      }
    }

    function clearVuMeters() {
      ensureVuMeters();
      for (const k of ["a", "b", "sfx"]) {
        const track = $(`bus-vu-${k}`);
        if (!track) continue;
        for (const seg of track.children) seg.classList.remove("is-lit");
      }
    }

    function updateVuMeters() {
      ensureVuMeters();
      if (!mixer.playing) return;
      if (!mixer.vuData) mixer.vuData = new Uint8Array(128);
      const anySolo = mixer.solo.a || mixer.solo.b || mixer.solo.sfx;
      for (const k of ["a", "b", "sfx"]) {
        const track = $(`bus-vu-${k}`);
        const analyser = mixer.analysers[k];
        if (!track) continue;
        const silenced = mixer.mute[k] || (anySolo && !mixer.solo[k]);
        let litCount = 0;
        if (analyser && !silenced) {
          analyser.getByteTimeDomainData(mixer.vuData);
          let sumSq = 0;
          for (let i = 0; i < mixer.vuData.length; i++) {
            const v = (mixer.vuData[i] - 128) / 128;
            sumSq += v * v;
          }
          const rms = Math.sqrt(sumSq / mixer.vuData.length);
          litCount = Math.min(VU_SEGS, Math.round(rms * 36));
        }
        for (let i = 0; i < track.children.length; i++) {
          track.children[i].classList.toggle("is-lit", i < litCount);
        }
      }
    }

    function applyBusRouting() {
      ensureVuMeters();
      const anySolo = mixer.solo.a || mixer.solo.b || mixer.solo.sfx;
      for (const k of ["a", "b", "sfx"]) {
        const silenced = mixer.mute[k] || (anySolo && !mixer.solo[k]);
        if (mixer.gains[k]) {
          mixer.gains[k].gain.value = silenced ? 0 : mixer.vol[k];
        }
        if (mixer.panners[k]) {
          mixer.panners[k].pan.value = mixer.pan[k];
        }
        const row = $(`bus-row-${k}`);
        if (row) row.classList.toggle("is-silenced", silenced);
        document.querySelectorAll(`[data-bus="${k}"][data-ctl="mute"]`).forEach((b) => b.setAttribute("aria-pressed", String(mixer.mute[k])));
        document.querySelectorAll(`[data-bus="${k}"][data-ctl="solo"]`).forEach((b) => b.setAttribute("aria-pressed", String(mixer.solo[k])));
      }
    }

    function stop(resetOffset = false) {
      for (const k of ["a", "b", "sfx"]) {
        if (mixer.sources[k]) {
          try { mixer.sources[k].stop(); } catch { /* ended */ }
          mixer.sources[k].disconnect();
          mixer.sources[k] = null;
        }
        mixer.analysers[k] = null;
      }
      clearVuMeters();
      if (mixer.playing && mixer.ctx) {
        mixer.offsetSec = Math.min(mixer.durationSec, mixer.offsetSec + (mixer.ctx.currentTime - mixer.startCtxTime));
      }
      if (resetOffset) mixer.offsetSec = 0;
      mixer.playing = false;
      cancelAnimationFrame(mixer.raf);
      const playBtn = $("btn-mix-play");
      if (playBtn) playBtn.textContent = "▶";
    }

    async function ensureBuffers() {
      const state = getState();
      if (!state.project) return false;
      const key = `${state.project.project_id}:${state.project.updated_at}`;
      if (!state.exports.track_1_host_a || !state.exports.track_2_host_b) {
        toast("Click 'Build 3-Bus Stems & Master' first to load locked stems.", true);
        return false;
      }
      if (mixer.loadedKey === key && mixer.buffers.a && mixer.buffers.b) return true;
      if (!mixer.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        mixer.ctx = new AudioCtx();
      }
      const id = encodeURIComponent(state.project.project_id);
      const loadOne = async (kind) => {
        const resp = await fetch(`/podcast/api/project/audio/${kind}?id=${id}&t=${Date.now()}`, { credentials: "same-origin" });
        if (!resp.ok) return null;
        return mixer.ctx.decodeAudioData(await resp.arrayBuffer());
      };
      const [ba, bb, bsfx] = await Promise.all([
        loadOne("track_1_host_a"),
        loadOne("track_2_host_b"),
        loadOne("track_3_sfx"),
      ]);
      if (!ba || !bb) {
        toast("Could not decode episode stems.", true);
        return false;
      }
      mixer.buffers = { a: ba, b: bb, sfx: bsfx };
      mixer.durationSec = Math.max(ba.duration, bb.duration, bsfx ? bsfx.duration : 0);
      mixer.loadedKey = key;
      $("mix-total").textContent = fmtTime(mixer.durationSec * 1000);
      return true;
    }

    function _wordsByRole() {
      const words = getState().timeline?.words || [];
      if (mixer._wordsSource !== words) {
        mixer._wordsSource = words;
        mixer._wordsByRole = {
          host_a: words.filter((w) => w.speaker === "host_a"),
          host_b: words.filter((w) => w.speaker === "host_b"),
        };
        mixer._lastActiveWord = { host_a: -2, host_b: -2 };
      }
      return mixer._wordsByRole;
    }

    function _sceneForMs(ms) {
      const tlScenes = getState().timeline?.scenes || [];
      if (!tlScenes.length) return "";
      for (const sc of tlScenes) {
        if (ms >= sc.start_ms && ms < sc.end_ms) return sc.scene_id;
      }
      return ms >= tlScenes[tlScenes.length - 1].start_ms
        ? tlScenes[tlScenes.length - 1].scene_id
        : tlScenes[0].scene_id;
    }

    function _syncChapterHighlights(sceneId) {
      const markers = $("mix-chapter-markers");
      if (markers) {
        for (const btn of markers.children) {
          btn.classList.toggle("is-active", btn.dataset.sceneId === sceneId);
        }
      }
      const tabs = $("mix-transcript-scenes");
      if (tabs) {
        for (const btn of tabs.children) {
          btn.setAttribute("aria-pressed", String(btn.dataset.sceneId === sceneId));
        }
      }
    }

    function renderTranscriptScene(sceneId = "", { force = false } = {}) {
      const state = getState();
      const txBox = $("live-transcript-box");
      if (!txBox) return;
      const words = state.timeline?.words || [];
      const tlScenes = state.timeline?.scenes || [];
      const targetId = sceneId || mixer._activeSceneId || tlScenes[0]?.scene_id || "";
      if (!force && mixer._renderedSceneId === targetId && mixer._renderedWordsSource === words) {
        _syncChapterHighlights(targetId);
        return;
      }
      mixer._renderedSceneId = targetId;
      mixer._renderedWordsSource = words;
      _syncChapterHighlights(targetId);
      const sceneWords = targetId ? words.filter((w) => w.scene_id === targetId) : words;
      if (!sceneWords.length) {
        txBox.replaceChildren(h("span", {
          class: "small muted",
          text: words.length
            ? `No aligned words in ${targetId} yet.`
            : "Run Step 4 Isolated Stem Alignment to inspect synchronized word-level highlights.",
        }));
        return;
      }
      txBox.replaceChildren(...sceneWords.map((w) =>
        h("button", {
          type: "button",
          class: `word-chip ${w.overlap ? "is-ovl" : ""}`,
          "data-start-ms": String(w.global_start_ms),
          "data-end-ms": String(w.global_end_ms),
          onclick: () => startAt(w.global_start_ms / 1000),
        },
          h("span", { class: w.speaker === "host_a" ? "host-a-text" : "host-b-text", text: w.word }),
          h("span", { class: "w-ms mono", text: fmtTime(w.global_start_ms) }),
        ),
      ));
      txBox.scrollTop = 0;
    }

    function updateKaraokeAt(sec) {
      const ms = sec * 1000;
      $("mix-clock").textContent = fmtTime(ms);
      if (mixer.durationSec > 0) {
        $("mix-scrub").value = String(Math.round((sec / mixer.durationSec) * 1000));
      }
      const sceneId = _sceneForMs(ms);
      if (sceneId && sceneId !== mixer._activeSceneId) {
        mixer._activeSceneId = sceneId;
        renderTranscriptScene(sceneId);
      } else if (sceneId && mixer._renderedSceneId !== sceneId && mixer.playing) {
        renderTranscriptScene(sceneId);
      }
      const byRole = _wordsByRole();
      for (const [role, elId] of [["host_a", "k-text-a"], ["host_b", "k-text-b"]]) {
        const spkWords = byRole[role];
        const activeIdx = spkWords.findIndex((w) => ms >= w.global_start_ms && ms <= w.global_end_ms + 300);
        const el = $(elId);
        if (!el || activeIdx < 0) continue;
        // Skip DOM rebuild when the exact same word highlight is still active.
        const nowWord = spkWords[activeIdx];
        const isExact = ms >= nowWord.global_start_ms && ms <= nowWord.global_end_ms;
        const cacheKey = isExact ? activeIdx : -(activeIdx + 1);
        if (mixer._lastActiveWord[role] === cacheKey) continue;
        mixer._lastActiveWord[role] = cacheKey;
        const start = Math.max(0, activeIdx - 5);
        const windowWords = spkWords.slice(start, start + 12);
        el.replaceChildren(...windowWords.map((w, i) => {
          const isNow = ms >= w.global_start_ms && ms <= w.global_end_ms;
          return h("span", { class: isNow ? "k-hi" : "", text: (i ? " " : "") + w.word });
        }));
      }
      const txBox = $("live-transcript-box");
      if (txBox && !txBox.hidden) {
        let firstNewlyActive = null;
        for (const node of txBox.children) {
          if (!node.dataset?.startMs) continue;
          const s0 = Number(node.dataset.startMs);
          const s1 = Number(node.dataset.endMs);
          const active = ms >= s0 && ms <= s1;
          const wasActive = node.classList.contains("is-active-word");
          if (wasActive !== active) {
            node.classList.toggle("is-active-word", active);
            if (active && !firstNewlyActive) firstNewlyActive = node;
          }
        }
        if (firstNewlyActive && mixer.playing) {
          const boxRect = txBox.getBoundingClientRect();
          const nodeRect = firstNewlyActive.getBoundingClientRect();
          if (nodeRect.top < boxRect.top + 8 || nodeRect.bottom > boxRect.bottom - 8) {
            firstNewlyActive.scrollIntoView({ block: "nearest", behavior: "smooth" });
          }
        }
      }
    }

    async function startAt(offsetSec) {
      const ok = await ensureBuffers();
      if (!ok) return;
      stop(false);
      if (mixer.ctx.state === "suspended") await mixer.ctx.resume();
      mixer.offsetSec = Math.max(0, Math.min(mixer.durationSec, offsetSec));
      const startAtTime = mixer.ctx.currentTime + 0.03;
      mixer.startCtxTime = startAtTime;

      for (const k of ["a", "b", "sfx"]) {
        const buf = mixer.buffers[k];
        if (!buf) continue;
        const src = mixer.ctx.createBufferSource();
        src.buffer = buf;
        const gain = mixer.ctx.createGain();
        const analyser = mixer.ctx.createAnalyser();
        analyser.fftSize = 256;
        const panner = mixer.ctx.createStereoPanner();
        src.connect(gain);
        gain.connect(analyser);
        analyser.connect(panner);
        panner.connect(mixer.ctx.destination);
        mixer.sources[k] = src;
        mixer.gains[k] = gain;
        mixer.analysers[k] = analyser;
        mixer.panners[k] = panner;
        src.start(startAtTime, mixer.offsetSec);
      }
      applyBusRouting();
      mixer.playing = true;
      $("btn-mix-play").textContent = "❚❚";

      const tick = () => {
        if (!mixer.playing) return;
        const nowSec = Math.max(0, mixer.offsetSec + (mixer.ctx.currentTime - mixer.startCtxTime));
        if (nowSec >= mixer.durationSec) {
          stop(true);
          updateKaraokeAt(0);
          return;
        }
        updateKaraokeAt(nowSec);
        updateVuMeters();
        mixer.raf = requestAnimationFrame(tick);
      };
      mixer.raf = requestAnimationFrame(tick);
    }

    return Object.assign(mixer, {
      syncFromProject,
      invalidateCache,
      applyBusRouting,
      stop,
      ensureBuffers,
      renderTranscriptScene,
      updateKaraokeAt,
      startAt,
    });
  }

  return { createMixer };
})();
