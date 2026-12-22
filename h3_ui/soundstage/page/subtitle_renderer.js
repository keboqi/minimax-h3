// Single-Authority Render Spec & Unified Canvas Renderer bridge for Soundstage.
// Delegates all 9 subtitle styles (classic, vn, rpg, cinema, ensemble, bubble, kinetic,
// lower_third, caption) and bilingual/auto-split helpers to `/page-common/rich_subtitles.js`.

let RS = globalThis.H3RichSubtitles;
if (!RS && typeof process !== "undefined" && process.versions?.node) {
  const mod = await import("../../page_static/rich_subtitles.js");
  RS = mod.default || mod;
}
if (!RS) {
  throw new Error("H3RichSubtitles is not loaded; include rich_subtitles.js before subtitle_renderer.js.");
}

export const SUBTITLE_RENDER_SPEC = RS.SUBTITLE_RENDER_SPEC;
export const activeSoundCaptions = RS.activeSoundCaptions;
export const lineWordTokens = RS.lineWordTokens;
export const splitWrappablePieces = RS.splitWrappablePieces;
export const nextSubtitleWordChange = RS.nextSubtitleWordChange;
export const fitMinCanvasSize = RS.fitMinCanvasSize;
export function createUnifiedSubtitleRenderer(opts = {}) {
  const video = opts?.video
    ? { subtitle_style: "cinema", hide_narrator_label: true, ...opts.video }
    : { subtitle_style: "cinema", hide_narrator_label: true };
  return RS.createUnifiedSubtitleRenderer({ ...opts, video });
}
export const buildTranslatedLines = RS.buildTranslatedLines;
export const autoSplitLongLines = RS.autoSplitLongLines;
