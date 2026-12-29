"use strict";

// Synchronized 4-Bus streaming WebAudio playback engine and karaoke word highlighter for Podcast Studio Step 5.
// Uses HTMLAudioElement + MediaElementAudioSourceNode so playback starts immediately via HTTP 206 Range streaming
// instead of downloading and decoding all 4 full-episode tracks before audio begins.
window.H3PodcastMixer = (() => {
  const BUS_KEYS = ["a", "b", "sfx", "music"];
  const TRACK_KINDS = {
    a: "track_1_host_a",
    b: "track_2_host_b",
    sfx: "track_3_sfx",
    music: "track_4_music",
  };

  function createMixer({ $, h, toast, fmtTime, getState }) {
    const mixer = {
      ctx: null,
      elements: { a: null, b: null, sfx: null, music: null },
      sources: { a: null, b: null, sfx: null, music: null },
      gains: { a: null, b: null, sfx: null, music: null },
      panners: { a: null, b: null, sfx: null, music: null },
      analysers: { a: null, b: null, sfx: null, music: null },
      hasTrack: { a: false, b: false, sfx: false, music: false },
      vuData: null,
      vol: { a: 0.95, b: 0.95, sfx: 1.0, music: 0.5 },
      pan: { a: -0.2, b: 0.2, sfx: 0.0, music: 0.0 },
      mute: { a: false, b: false, sfx: false, music: false },
      solo: { a: false, b: false, sfx: false, music: false },
      playing: false,
      buffering: false,
      offsetSec: 0,
      durationSec: 0,
      loadedKey: "",
      raf: 0,
      _playGen: 0,
      _lastResyncAt: 0,
      _wordsSource: null,
      _wordsByRole: { host_a: [], host_b: [] },
      _lastActiveWord: { host_a: null, host_b: null },
      _renderedSceneId: "",
      _renderedWordsSource: null,
      _activeSceneId: "",
      _duckGain: 1.0,
    };

    function _currentStamp(state) {
      return state.mixStamp || state.project?.updated_at || "";
    }

    function _currentPlayheadSec() {
      const elA = mixer.elements.a;
      const elB = mixer.elements.b;
      if (elA && elA.readyState >= 1 && Number.isFinite(elA.currentTime)) {
        if (!elA.ended || !elB || elB.ended) return elA.currentTime;
      }
      if (elB && elB.readyState >= 1 && Number.isFinite(elB.currentTime)) {
        return elB.currentTime;
      }
      return mixer.offsetSec;
    }

    function _refreshDuration() {
      const state = getState();
      let maxDur = 0;
      for (const k of BUS_KEYS) {
        const el = mixer.elements[k];
        if (el && Number.isFinite(el.duration) && el.duration > 0) {
          maxDur = Math.max(maxDur, el.duration);
        }
      }
      if (maxDur <= 0) {
        maxDur = Number(state.timeline?.total_seconds || 0);
      }
      if (maxDur > 0) {
        mixer.durationSec = maxDur;
        const totalEl = $("mix-total");
        if (totalEl) totalEl.textContent = fmtTime(mixer.durationSec * 1000);
      }
    }

    function unlockAudio() {
      try {
        if (!mixer.ctx) {
          const AudioCtx = window.AudioContext || window.webkitAudioContext;
          if (AudioCtx) mixer.ctx = new AudioCtx();
        }
        if (mixer.ctx && mixer.ctx.state === "suspended") {
          mixer.ctx.resume().catch(() => {});
        }
      } catch { /* noop */ }
    }

    function _ensureAudioGraph() {
      if (!mixer.ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        mixer.ctx = new AudioCtx();
      }
      for (const k of BUS_KEYS) {
        const el = mixer.elements[k];
        if (mixer.sources[k]) continue;
        const src = mixer.ctx.createMediaElementSource(el);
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
      }
    }

    function _waitForReady(el, minReadyState = 2, timeoutMs = 15000) {
      if (!el || el.error || !el.getAttribute("src")) return Promise.resolve(false);
      if (el.readyState >= minReadyState) return Promise.resolve(true);
      return new Promise((resolve) => {
        let settled = false;
        const done = (ok) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          el.removeEventListener("loadeddata", onReady);
          el.removeEventListener("canplay", onReady);
          el.removeEventListener("error", onErr);
          resolve(ok);
        };
        const onReady = () => {
          if (el.readyState >= minReadyState) done(true);
        };
        const onErr = () => done(false);
        const timer = setTimeout(() => done(el.readyState >= minReadyState), timeoutMs);
        el.addEventListener("loadeddata", onReady);
        el.addEventListener("canplay", onReady);
        el.addEventListener("error", onErr);
      });
    }

    function _seekElement(el, targetSec, timeoutMs = 5000) {
      if (!el || !el.getAttribute("src")) return Promise.resolve();
      const clamped = Number.isFinite(el.duration) && el.duration > 0
        ? Math.max(0, Math.min(Math.max(0, el.duration - 0.01), targetSec))
        : Math.max(0, targetSec);
      if (el.readyState >= 2 && Math.abs(el.currentTime - clamped) <= 0.03) {
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          el.removeEventListener("seeked", onSeeked);
          el.removeEventListener("canplay", onSeeked);
          el.removeEventListener("error", finish);
          resolve();
        };
        const onSeeked = () => {
          if (el.readyState >= 2) finish();
        };
        const timer = setTimeout(finish, timeoutMs);
        el.addEventListener("seeked", onSeeked);
        el.addEventListener("canplay", onSeeked);
        el.addEventListener("error", finish);
        try {
          el.currentTime = clamped;
        } catch {
          finish();
        }
      });
    }

    function syncFromProject(project) {
      const { host_a, host_b } = project.speakers;
      const sfx = project.sfx_bus || { pan: 0.0, gain_db: 0.0 };
      const music = project.music_bus || { pan: 0.0, gain_db: -6.0 };
      const musicDb = music.gain_db != null ? Number(music.gain_db) : -6.0;
      mixer.pan = { a: host_a.pan, b: host_b.pan, sfx: sfx.pan, music: Number(music.pan || 0) };
      mixer.vol = {
        a: 10 ** (host_a.volume_db / 20),
        b: 10 ** (host_b.volume_db / 20),
        sfx: 10 ** (sfx.gain_db / 20),
        music: 10 ** (musicDb / 20),
      };
      mixer.mute = { a: false, b: false, sfx: false, music: false };
      mixer.solo = { a: false, b: false, sfx: false, music: false };
      const state = getState();
      const expectedKey = `${project.project_id}:${_currentStamp(state)}`;
      if (mixer.loadedKey && mixer.loadedKey !== expectedKey) {
        mixer.loadedKey = "";
      }
      mixer._renderedSceneId = "";
      mixer._renderedWordsSource = null;
      mixer._activeSceneId = "";
    }

    function invalidateCache() {
      mixer.loadedKey = "";
      for (const k of BUS_KEYS) {
        const el = mixer.elements[k];
        if (!el) continue;
        try { el.pause(); } catch { /* noop */ }
        el.removeAttribute("src");
        el.load();
        mixer.hasTrack[k] = false;
      }
      mixer._wordsSource = null;
      mixer._lastActiveWord = { host_a: null, host_b: null };
      mixer._renderedSceneId = "";
      mixer._renderedWordsSource = null;
      mixer._activeSceneId = "";
    }

    const VU_SEGS = 14;
    function ensureVuMeters() {
      for (const k of BUS_KEYS) {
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
      for (const k of BUS_KEYS) {
        const track = $(`bus-vu-${k}`);
        if (!track) continue;
        for (const seg of track.children) seg.classList.remove("is-lit");
      }
    }

    function updateVuMeters() {
      ensureVuMeters();
      if (!mixer.playing) return;
      if (!mixer.vuData) mixer.vuData = new Uint8Array(128);
      const anySolo = BUS_KEYS.some((k) => mixer.solo[k]);
      const busRms = { a: 0, b: 0, sfx: 0, music: 0 };
      for (const k of BUS_KEYS) {
        const track = $(`bus-vu-${k}`);
        const analyser = mixer.analysers[k];
        const silenced = mixer.mute[k] || (anySolo && !mixer.solo[k]);
        let rms = 0;
        let litCount = 0;
        if (analyser && typeof analyser.getByteTimeDomainData === "function" && !silenced && mixer.hasTrack[k]) {
          analyser.getByteTimeDomainData(mixer.vuData);
          let sumSq = 0;
          for (let i = 0; i < mixer.vuData.length; i++) {
            const v = (mixer.vuData[i] - 128) / 128;
            sumSq += v * v;
          }
          rms = Math.sqrt(sumSq / mixer.vuData.length);
          litCount = Math.min(VU_SEGS, Math.round(rms * 36));
        }
        busRms[k] = rms;
        if (!track) continue;
        for (let i = 0; i < track.children.length; i++) {
          track.children[i].classList.toggle("is-lit", i < litCount);
        }
      }
      // Real-time WebAudio ducking preview when Track 4 ducking is enabled in the UI.
      const mbus = getState()?.project?.music_bus;
      const musicGain = mixer.gains.music;
      if (musicGain && mixer.hasTrack.music) {
        const musicSilenced = mixer.mute.music || (anySolo && !mixer.solo.music);
        if (!musicSilenced && mbus?.ducking) {
          const depthDb = Math.max(0, Math.min(18, Number(mbus.duck_depth_db ?? 7.5)));
          const speechActive = Math.max(busRms.a, busRms.b) > 0.025;
          const targetDuck = speechActive ? 10 ** (-depthDb / 20) : 1.0;
          const alpha = speechActive ? 0.25 : 0.08;
          mixer._duckGain += (targetDuck - mixer._duckGain) * alpha;
          musicGain.gain.value = mixer.vol.music * mixer._duckGain;
        } else {
          mixer._duckGain = 1.0;
          musicGain.gain.value = musicSilenced ? 0 : mixer.vol.music;
        }
      }
    }

    function applyBusRouting() {
      ensureVuMeters();
      const anySolo = BUS_KEYS.some((k) => mixer.solo[k]);
      for (const k of BUS_KEYS) {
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
      mixer._playGen += 1;
      if (mixer.playing) {
        mixer.offsetSec = Math.max(0, _currentPlayheadSec());
      }
      for (const k of BUS_KEYS) {
        const el = mixer.elements[k];
        if (!el) continue;
        try { el.pause(); } catch { /* noop */ }
        if (resetOffset && el.readyState >= 1) {
          try { el.currentTime = 0; } catch { /* noop */ }
        }
      }
      clearVuMeters();
      if (resetOffset) mixer.offsetSec = 0;
      mixer.playing = false;
      mixer.buffering = false;
      cancelAnimationFrame(mixer.raf);
      const playBtn = $("btn-mix-play");
      if (playBtn) playBtn.textContent = "▶";
      const miniPlay = $("btn-mini-play");
      if (miniPlay) miniPlay.textContent = "▶";
    }

    // Prime the same elements Play will use, without creating an AudioContext
    // before a user gesture or restarting downloads on every UI refresh.
    function prepareStreams() {
      const state = getState();
      const stamp = _currentStamp(state);
      const key = `${state.project.project_id}:${stamp}`;
      if (mixer.loadedKey === key) return;
      if (mixer.playing) stop(true);
      const id = encodeURIComponent(state.project.project_id);
      for (const k of BUS_KEYS) {
        const kind = TRACK_KINDS[k];
        let el = mixer.elements[k];
        if (!el) {
          el = mixer.elements[k] = document.createElement("audio");
          el.playsInline = true;
          el.addEventListener("loadedmetadata", _refreshDuration);
          el.addEventListener("durationchange", _refreshDuration);
        }
        mixer.hasTrack[k] = Boolean(state.exports[kind]);
        el.preload = "auto";
        if (mixer.hasTrack[k]) {
          el.src = `/podcast/api/project/audio/${kind}?id=${id}&v=${encodeURIComponent(stamp)}&format=mp3`;
        } else {
          el.removeAttribute("src");
        }
        el.load();
      }
      mixer.loadedKey = key;
    }

    async function ensureBuffers() {
      const state = getState();
      if (!state.project) return false;
      if (!state.exports.track_1_host_a || !state.exports.track_2_host_b) {
        toast("Click 'Build 4-Bus Stems & Master' first to load locked stems.", true);
        return false;
      }
      prepareStreams();
      _ensureAudioGraph();
      const gen = mixer._playGen;
      // Stream start: wait only for HAVE_CURRENT_DATA (first frame), never the full file download.
      const [okA, okB] = await Promise.all([
        _waitForReady(mixer.elements.a, 2, 20000),
        _waitForReady(mixer.elements.b, 2, 20000),
      ]);
      if (gen !== mixer._playGen) return false;
      if (!okA || !okB) {
        mixer.loadedKey = "";
        toast("Could not stream episode stems.", true);
        return false;
      }
      _refreshDuration();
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
        mixer._lastActiveWord = { host_a: null, host_b: null };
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
      mixer._txActive = new Set();
      mixer._txCursor = 0;
      if (!sceneWords.length) {
        mixer._txWordNodes = [];
        txBox.replaceChildren(h("span", {
          class: "small muted",
          text: words.length
            ? `No aligned words in ${targetId} yet.`
            : "Run Step 4 Isolated Stem Alignment to inspect synchronized word-level highlights.",
        }));
        return;
      }
      // Group consecutive words by speaker into compact, scroll-free dialogue turns.
      const spkA = state.project?.speakers?.host_a?.name || "Host A";
      const spkB = state.project?.speakers?.host_b?.name || "Host B";
      const turns = [];
      for (const w of sceneWords) {
        const last = turns[turns.length - 1];
        if (last && last.speaker === w.speaker && (w.global_start_ms - last.lastEndMs) < 1600) {
          last.words.push(w);
          last.lastEndMs = w.global_end_ms;
        } else {
          turns.push({ speaker: w.speaker, startMs: w.global_start_ms, lastEndMs: w.global_end_ms, words: [w] });
        }
      }
      const wordNodes = [];
      const turnEls = turns.map((turn) => {
        const isA = turn.speaker === "host_a";
        const btns = turn.words.map((w) => {
          const btn = h("button", {
            type: "button",
            class: `tx-word ${w.overlap ? "is-ovl" : ""}`,
            "data-start-ms": String(w.global_start_ms),
            "data-end-ms": String(w.global_end_ms),
            title: `${fmtTime(w.global_start_ms)} · Click to seek`,
            onclick: () => startAt(w.global_start_ms / 1000),
            text: w.word,
          });
          wordNodes.push({ btn, start: w.global_start_ms, end: w.global_end_ms });
          return btn;
        });
        return h("div", { class: `tx-turn ${isA ? "is-a" : "is-b"}` },
          h("span", { class: "tx-turn-meta" },
            h("span", { class: `tx-turn-spk ${isA ? "host-a-text" : "host-b-text"}`, text: isA ? spkA : spkB }),
            h("span", { class: "tx-turn-time", text: fmtTime(turn.startMs) }),
          ),
          h("span", { class: "tx-turn-words" }, ...btns),
        );
      });
      mixer._txWordNodes = wordNodes;
      txBox.replaceChildren(...turnEls);
    }

    function updateKaraokeAt(sec) {
      const ms = sec * 1000;
      const clockText = fmtTime(ms);
      $("mix-clock").textContent = clockText;
      const miniClock = $("mini-clock");
      if (miniClock) miniClock.textContent = clockText;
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
        // Locate the latest word directly, including after a backwards seek.
        let lo = 0, hi = spkWords.length;
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if (spkWords[mid].global_start_ms <= ms) lo = mid + 1;
          else hi = mid;
        }
        const activeIdx = lo - 1;
        const el = $(elId);
        if (!el) continue;
        if (activeIdx < 0 || ms > spkWords[activeIdx].global_end_ms + 300) {
          if (mixer._lastActiveWord[role] !== null) el.replaceChildren();
          mixer._lastActiveWord[role] = null;
          continue;
        }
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
      const txBody = $("mix-transcript-body");
      const txNodes = mixer._txWordNodes || [];
      if (txBody && !txBody.hidden && txNodes.length) {
        // Visit only newly reached words and overlapping active words on each frame.
        const active = mixer._txActive;
        if (mixer._txCursor && txNodes[mixer._txCursor - 1].start > ms) mixer._txCursor = 0;
        for (const word of active) {
          if (ms < word.start || ms > word.end) {
            word.btn.classList.remove("is-active-word");
            active.delete(word);
          }
        }
        while (mixer._txCursor < txNodes.length && txNodes[mixer._txCursor].start <= ms) {
          const word = txNodes[mixer._txCursor++];
          if (word.end >= ms) {
            word.btn.classList.add("is-active-word");
            active.add(word);
          }
        }
      }
    }

    async function startAt(offsetSec) {
      stop(false);
      const gen = ++mixer._playGen;
      const playBtn = $("btn-mix-play");
      if (playBtn) playBtn.textContent = "…";

      const ok = await ensureBuffers();
      if (!ok || gen !== mixer._playGen) {
        if (playBtn && !mixer.playing) playBtn.textContent = "▶";
        return;
      }
      if (mixer.ctx.state === "suspended") await mixer.ctx.resume();
      if (gen !== mixer._playGen) return;

      const maxDur = mixer.durationSec > 0 ? mixer.durationSec : Number.POSITIVE_INFINITY;
      mixer.offsetSec = Math.max(0, Math.min(maxDur, offsetSec));

      const seekJobs = [
        _seekElement(mixer.elements.a, mixer.offsetSec),
        _seekElement(mixer.elements.b, mixer.offsetSec),
      ];
      await Promise.all(seekJobs);
      if (gen !== mixer._playGen) return;

      applyBusRouting();

      // Late optional buses join at the current playhead, even after a chapter jump.
      const pending = new Set(["sfx", "music"].filter((k) => mixer.hasTrack[k]));
      const joinReadyBuses = (position) => {
        for (const k of pending) {
          const el = mixer.elements[k];
          if (el.readyState < 2) continue;
          pending.delete(k);
          if (position >= el.duration) continue;
          if (Math.abs(el.currentTime - position) > 0.03) el.currentTime = position;
          el.play().catch(() => {});
        }
      };
      try {
        const startJobs = [mixer.elements.a.play(), mixer.elements.b.play()];
        joinReadyBuses(mixer.offsetSec);
        await Promise.all(startJobs);
      } catch (err) {
        if (gen !== mixer._playGen) return;
        stop(false);
        toast(`Audio playback blocked: ${err?.message || err}`, true);
        return;
      }
      // stop() already paused the old attempt. A newer seek owns these elements now.
      if (gen !== mixer._playGen) return;

      mixer.playing = true;
      mixer.buffering = false;
      mixer._lastResyncAt = performance.now();
      if (playBtn) playBtn.textContent = "❚❚";
      const miniPlay = $("btn-mini-play");
      if (miniPlay) miniPlay.textContent = "❚❚";

      const tick = () => {
        if (!mixer.playing || gen !== mixer._playGen) return;
        const elA = mixer.elements.a;
        const elB = mixer.elements.b;
        const elSfx = mixer.hasTrack.sfx && !pending.has("sfx") ? mixer.elements.sfx : null;
        const elMusic = mixer.hasTrack.music && !pending.has("music") ? mixer.elements.music : null;

        if (elA.ended && elB.ended) {
          stop(true);
          updateKaraokeAt(0);
          return;
        }

        // Pause siblings symmetrically while either primary track buffers so stems never drift apart.
        const aStarved = !elA.ended && elA.readyState < 3;
        const bStarved = !elB.ended && elB.readyState < 3;
        if (aStarved || bStarved) {
          if (!mixer.buffering) {
            mixer.buffering = true;
            if (!aStarved && !elA.paused) elA.pause();
            if (!bStarved && !elB.paused) elB.pause();
            if (elSfx && !elSfx.paused) elSfx.pause();
            if (elMusic && !elMusic.paused) elMusic.pause();
          }
          mixer.raf = requestAnimationFrame(tick);
          return;
        }
        if (mixer.buffering) {
          mixer.buffering = false;
          const anchor = _currentPlayheadSec();
          if (!elA.ended && Math.abs(elA.currentTime - anchor) > 0.05) elA.currentTime = anchor;
          if (!elB.ended && Math.abs(elB.currentTime - anchor) > 0.05) elB.currentTime = anchor;
          if (elSfx && elSfx.readyState >= 2 && !elSfx.ended && Math.abs(elSfx.currentTime - anchor) > 0.06) {
            elSfx.currentTime = anchor;
          }
          if (elMusic && elMusic.readyState >= 2 && !elMusic.ended && Math.abs(elMusic.currentTime - anchor) > 0.06) {
            elMusic.currentTime = anchor;
          }
          if (!elA.ended && elA.paused) elA.play().catch(() => {});
          if (!elB.ended && elB.paused) elB.play().catch(() => {});
          if (elSfx && elSfx.readyState >= 2 && !elSfx.ended && elSfx.paused) elSfx.play().catch(() => {});
          if (elMusic && elMusic.readyState >= 2 && !elMusic.ended && elMusic.paused) elMusic.play().catch(() => {});
          mixer._lastResyncAt = performance.now();
        }

        const nowSec = Math.max(0, _currentPlayheadSec());
        mixer.offsetSec = nowSec;
        if (pending.size) joinReadyBuses(nowSec);

        // Gentle drift guard across streaming HTMLAudioElements.
        const perfNow = performance.now();
        if (perfNow - mixer._lastResyncAt > 250) {
          let adjusted = false;
          if (!elA.ended && !elB.ended && Math.abs(elB.currentTime - elA.currentTime) > 0.06) {
            elB.currentTime = elA.currentTime;
            adjusted = true;
          }
          if (elSfx && elSfx.readyState >= 2 && !elSfx.ended && Math.abs(elSfx.currentTime - nowSec) > 0.08) {
            elSfx.currentTime = nowSec;
            adjusted = true;
          }
          if (elMusic && elMusic.readyState >= 2 && !elMusic.ended && Math.abs(elMusic.currentTime - nowSec) > 0.08) {
            elMusic.currentTime = nowSec;
            adjusted = true;
          }
          if (adjusted) mixer._lastResyncAt = perfNow;
        }

        updateKaraokeAt(nowSec);
        updateVuMeters();
        mixer.raf = requestAnimationFrame(tick);
      };
      mixer.raf = requestAnimationFrame(tick);
    }

    function sampleFallbackMouths() {
      if (!mixer.playing) return { a: 0, b: 0 };
      if (!mixer.vuData) mixer.vuData = new Uint8Array(128);
      const anySolo = BUS_KEYS.some((k) => mixer.solo[k]);
      const readBus = (k) => {
        const analyser = mixer.analysers[k];
        const silenced = mixer.mute[k] || (anySolo && !mixer.solo[k]);
        if (!analyser || silenced || !mixer.hasTrack[k]) return 0;
        analyser.getByteTimeDomainData(mixer.vuData);
        let sumSq = 0;
        for (let i = 0; i < mixer.vuData.length; i++) {
          const v = (mixer.vuData[i] - 128) / 128;
          sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / mixer.vuData.length);
        return rms <= 0.01 ? 0 : Math.min(1, Math.pow((rms - 0.01) / 0.21, 0.72));
      };
      return { a: readBus("a"), b: readBus("b") };
    }

    return Object.assign(mixer, {
      syncFromProject,
      invalidateCache,
      applyBusRouting,
      stop,
      prepareStreams,
      unlockAudio,
      ensureBuffers,
      renderTranscriptScene,
      updateKaraokeAt,
      startAt,
      currentPlayheadSec: _currentPlayheadSec,
      sampleFallbackMouths,
    });
  }

  return { createMixer };
})();
