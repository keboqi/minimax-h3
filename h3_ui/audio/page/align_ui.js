"use strict";
(() => {
  const createAlignUI = (ctx) => {
    const {
      $, h, seg, api, toast, guard, AudioKit,
      getBoot, getActiveMode, switchMode, renderVoices,
      getAlignedLines, setAlignedLines,
      getSelectedWordRef, setSelectedWordRef,
      getAnalyzeView, setAnalyzeView,
      setExports, rebindSyncStrip, getResult, getSourcePath,
      onTranslationEdited,
    } = ctx;

    const flattenAlignedWords = () => {
      const out = [];
      getAlignedLines().forEach((ln, lineIdx) => {
        (ln.words || []).forEach((w, wordIdx) => {
          out.push({...w, lineIdx, wordIdx});
        });
      });
      return out;
    };

    const selectWordByFlatIndex = (flatIdx) => {
      const all = flattenAlignedWords();
      const picked = all[flatIdx];
      if (!picked) return;
      setSelectedWordRef({lineIdx: picked.lineIdx, wordIdx: picked.wordIdx});
      refreshWordInspector();
      renderAnalyzeTurns();
    };

    const refreshWordInspector = () => {
      const minusS = $("btn-nudge-start-minus");
      const plusS = $("btn-nudge-start-plus");
      const minusE = $("btn-nudge-end-minus");
      const plusE = $("btn-nudge-end-plus");
      const alignedLines = getAlignedLines();
      const selectedWordRef = getSelectedWordRef();

      if (!selectedWordRef || !alignedLines[selectedWordRef.lineIdx]?.words?.[selectedWordRef.wordIdx]) {
        $("al-active-word").textContent = "Click any aligned word to nudge";
        $("al-active-frame").textContent = "24 fps";
        $("al-word-start").value = "";
        $("al-word-end").value = "";
        minusS.disabled = plusS.disabled = minusE.disabled = plusE.disabled = true;
        return;
      }
      const w = alignedLines[selectedWordRef.lineIdx].words[selectedWordRef.wordIdx];
      const s = Number(w.start || 0);
      const e = Number(w.end || s + 0.1);
      $("al-active-word").textContent = `Selected: "${w.text}"`;
      $("al-active-frame").textContent = `f${Math.round(s * 24)}–f${Math.round(e * 24)}`;
      $("al-word-start").value = `${s.toFixed(2)}s`;
      $("al-word-end").value = `${e.toFixed(2)}s`;
      minusS.disabled = plusS.disabled = minusE.disabled = plusE.disabled = false;
    };

    let formatting = false;
    const nudgeSelectedWord = guard(async (field, deltaSec) => {
      if (formatting) return;
      const result = getResult();
      const selectedWordRef = getSelectedWordRef();
      const alignedLines = structuredClone(getAlignedLines());
      if (!selectedWordRef) return;
      const line = alignedLines[selectedWordRef.lineIdx];
      const word = line?.words?.[selectedWordRef.wordIdx];
      if (!word) return;
      if (field === "start") {
        word.start = Math.max(0, Number((Number(word.start || 0) + deltaSec).toFixed(3)));
        if (word.end <= word.start + 0.02) word.end = Number((word.start + 0.04).toFixed(3));
      } else {
        word.end = Math.max(Number(word.start || 0) + 0.02, Number((Number(word.end || 0) + deltaSec).toFixed(3)));
      }
      formatting = true;
      let formatted;
      try {
        formatted = await api.post("/align/format", {lines: alignedLines});
      } finally {
        formatting = false;
      }
      if (getResult() !== result) return;
      setAlignedLines(formatted.lines || alignedLines);
      setExports(formatted);
      refreshWordInspector();
      renderAnalyzeTurns();
      const flatWords = flattenAlignedWords();
      const selected = getSelectedWordRef();
      const flatIdx = flatWords.findIndex(
        (item) => item.lineIdx === selected?.lineIdx && item.wordIdx === selected?.wordIdx,
      );
      rebindSyncStrip(flatWords, flatIdx, selectWordByFlatIndex);
    });

    const renderAnalyzeTurns = () => {
      const activeMode = getActiveMode();
      const alignedLines = getAlignedLines();
      const selectedWordRef = getSelectedWordRef();
      const analyzeView = getAnalyzeView();
      seg(
        $("an-view-seg"),
        [["Speaker Turns", "turns"], ["Edit Text", "text"]],
        analyzeView,
        (v) => {
          setAnalyzeView(v);
          renderAnalyzeTurns();
        },
      );
      $("an-turns-view").hidden = analyzeView !== "turns";
      $("an-text-view").hidden = analyzeView !== "text";
      $("btn-send-to-align").hidden = activeMode === "align";
      $("an-stage-heading").textContent = activeMode === "align" ? "Aligned Words & Utterances" : "Speaker Turns & Transcript";

      const box = $("an-turns-view");
      if (!alignedLines.length) {
        box.replaceChildren(h("p", {
          class: "small muted",
          text: activeMode === "align"
            ? "Switch to Edit Text to paste reference lines, or run Align Words to inspect word-by-word timing pills here."
            : "Run Transcribe to view diarized speaker turns, word durations, and one-click voice saving here.",
        }));
        return;
      }

      const hasTranslation = alignedLines.some((ln) => String(ln.translation || "").trim());
      box.replaceChildren(...alignedLines.map((ln, lineIdx) => {
        const speakerName = ln.speaker || `Turn ${lineIdx + 1}`;
        const spkMatch = String(ln.speaker || "").match(/(\d+)/);
        const isAltSpeaker = spkMatch ? (Number(spkMatch[1]) - 1) % 2 === 1 : lineIdx % 2 === 1;
        const startSec = Number(ln.start || 0);
        const endSec = Number(ln.end || startSec);
        const words = ln.words || [];
        const lineText = String(ln.source_text || ln.text || "").trim();
        const hasInlineTags = /\[[^\[\]\r\n]+\]/.test(lineText);
        const turnTranslation = String(ln.translation || "").trim();
        const showTranslationRow = hasTranslation && (words.length > 0 || turnTranslation !== lineText);
        return h("div", {class: "turn-card"},
          h("div", {class: "row between wrap"},
            h("div", {class: "row gap-sm"},
              h("span", {class: `speaker-pill${isAltSpeaker ? " alt" : ""}`, text: speakerName}),
              h("span", {class: "mono small muted", text: `${startSec.toFixed(2)}s → ${endSec.toFixed(2)}s`}),
            ),
            getSourcePath() && endSec - startSec >= 0.5 ? h("button", {
              type: "button",
              class: "btn compact",
              text: "Save as Voice",
              onclick: guard(async () => {
                const boot = getBoot();
                const saved = await api.post("/voices/save", {
                  name: `${speakerName} (${startSec.toFixed(0)}s)`,
                  audio_path: getSourcePath(),
                  start: startSec,
                  end: endSec,
                  transcript: ln.plain_text || words.map((w) => w.text).join(" ") || lineText,
                  description: `Extracted from ${$("an-source-label").textContent}`,
                  group: "Global",
                });
                boot.voices = saved.voices;
                if (saved.groups) boot.voice_groups = saved.groups;
                renderVoices(boot.voices, boot.voice_groups);
                AudioKit.notifyLibraryChanged("audio");
                toast(`Saved "${saved.saved.name}" to shared Voice Library.`);
              }),
            }) : null,
          ),
          words.length && hasInlineTags ? h("p", {class: "small", text: lineText}) : null,
          words.length
            ? h("div", {class: "chip-row"}, words.map((w, wordIdx) => {
                const isSelected = selectedWordRef && selectedWordRef.lineIdx === lineIdx && selectedWordRef.wordIdx === wordIdx;
                const durMs = Math.max(10, Math.round((Number(w.end || 0) - Number(w.start || 0)) * 1000));
                return h("button", {
                  type: "button",
                  class: `word-pill${isSelected ? " is-selected" : ""}`,
                  onclick: () => {
                    setSelectedWordRef({lineIdx, wordIdx});
                    const audioEl = $("stage-audio");
                    if (audioEl && Number.isFinite(Number(w.start))) {
                      audioEl.currentTime = Number(w.start);
                      audioEl.play().catch(() => {});
                    }
                    refreshWordInspector();
                    renderAnalyzeTurns();
                  },
                },
                h("span", {text: String(w.text || w.word || "")}),
                h("span", {class: "mono word-ms", text: `${durMs}ms`}));
              }))
            : h("p", {class: "small", text: lineText}),
          showTranslationRow ? h("div", {class: "turn-translation-row"},
            h("span", {class: "eyebrow-mini", text: "Translation"}),
            h("input", {
              type: "text",
              class: "field turn-translation-input",
              value: turnTranslation,
              "aria-label": `Translation for ${speakerName}`,
              oninput: (ev) => {
                ln.translation = ev.target.value;
                if (typeof onTranslationEdited === "function") onTranslationEdited();
              },
            }),
          ) : null,
        );
      }));
    };

    return {
      flattenAlignedWords,
      selectWordByFlatIndex,
      refreshWordInspector,
      nudgeSelectedWord,
      renderAnalyzeTurns,
    };
  };

  window.H3AudioAlign = {createAlignUI};
})();
