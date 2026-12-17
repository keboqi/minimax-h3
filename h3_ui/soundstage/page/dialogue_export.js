// Export entry point backed by the Single-Authority Render Spec (subtitle_renderer.js).
// Shared identically by browser WebCodecs export (browser_export.js) and headless server export (export_stage.html).

import {
  SUBTITLE_RENDER_SPEC,
  createUnifiedSubtitleRenderer,
  lineWordTokens,
  nextSubtitleWordChange,
  splitWrappablePieces,
} from "./subtitle_renderer.js";

export {
  SUBTITLE_RENDER_SPEC,
  lineWordTokens,
  nextSubtitleWordChange,
  splitWrappablePieces,
};

export function createDialogueExportRenderer({video, tracks, puppets, width, height, fps}) {
  return createUnifiedSubtitleRenderer({
    video,
    tracks,
    puppets,
    width,
    height,
    fps,
    live: false,
  });
}
