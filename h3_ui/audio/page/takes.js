"use strict";
(() => {
  const isMusicMode = (mode) => mode === "music" || mode === "song";

  const songDisplayTakes = (songState, activeMode) => [...(songState?.takes?.items || [])].reverse().map((tk) => ({
    id: `song_${tk.index}`,
    songIndex: tk.index,
    kind: activeMode,
    title: `Take ${tk.number}${tk.note ? ` · ${tk.note.slice(0, 22)}` : ""}`,
    meta: `${songState.label || "Music"}${tk.time ? ` · ${tk.time}` : ""}`,
    audio_url: tk.url,
    audio_path: tk.path,
    seed: tk.seed,
    words: [],
  }));

  const displayTakes = ({activeMode, songState, smEngineOverride, recentTakes}) => {
    if (isMusicMode(activeMode) && songState && smEngineOverride !== "stable_audio") {
      return songDisplayTakes(songState, activeMode);
    }
    if (isMusicMode(activeMode)) {
      return recentTakes.filter((take) => isMusicMode(take.kind));
    }
    return recentTakes.filter((take) => take.kind === activeMode);
  };

  const stageSlots = (state) => {
    const {activeMode, songState, smEngineOverride, ui} = state;
    const list = displayTakes(state);
    if (!list.length) return {a: null, b: null};
    if (isMusicMode(activeMode) && songState && smEngineOverride !== "stable_audio") {
      const items = songState.takes?.items || [];
      const aTake = songState.takes?.a !== null && songState.takes?.a !== undefined ? items[songState.takes.a] : null;
      const bTake = songState.takes?.b !== null && songState.takes?.b !== undefined ? items[songState.takes.b] : null;
      const wrap = (tk) => tk && ({
        id: `song_${tk.index}`,
        songIndex: tk.index,
        title: `Take ${tk.number}`,
        meta: `${songState.label || "Music"}${tk.time ? ` · ${tk.time}` : ""}`,
        audio_url: tk.url,
        audio_path: tk.path,
        seed: tk.seed,
        words: [],
      });
      return {a: wrap(aTake) || list[0], b: wrap(bTake) || list[1] || null};
    }
    const a = list.find((t) => t.id === ui.take_a) || list[0];
    const b = list.find((t) => t.id === ui.take_b && t.id !== a?.id) || list.find((t) => t.id !== a?.id) || null;
    return {a, b};
  };

  const selectedStageTake = (state, activeSlot) => {
    const {a, b} = stageSlots(state);
    return activeSlot === "B" && b ? b : a;
  };

  const alignmentHandoff = (stage, mode, takes, fallbackText) => {
    if (!stage?.pathHint) return null;
    const take = mode === "tts" ? takes.find((item) => item.audio_url === stage.url) : null;
    return {
      clip: {name: stage.title, path: stage.pathHint, url: stage.url},
      transcript: mode === "tts" ? (take?.draft?.text || fallbackText) : undefined,
    };
  };

  window.H3AudioTakes = {songDisplayTakes, displayTakes, stageSlots, selectedStageTake, alignmentHandoff};
})();
