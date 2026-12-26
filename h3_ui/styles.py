"""Design tokens and responsive styles for the Prism Studio Gradio UI."""

from .player_fullscreen import PLAYER_FULLSCREEN_CSS

H3_SETUP_CSS = """
.h3-settings-summary {
  container-type: inline-size;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  overflow: visible !important;
}
.h3-settings-summary > div { padding: 0 !important; }
.h3-setup-card {
  overflow: hidden;
  border: 1px solid #303b4d;
  border-radius: 10px;
  color: #e5e7eb;
  background: #111827;
  font-family: var(--font-sans, inherit);
  font-size: 13px;
  line-height: 1.5;
  letter-spacing: var(--tracking-body, -0.011em);
}
.h3-setup-card .h3-setup-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 16px;
  border-bottom: 1px solid #303b4d;
  background: #182132;
}
.h3-setup-heading > strong { color: #f8fafc; font-size: 14px; font-weight: 600; letter-spacing: -0.014em; }
.h3-setup-heading > span {
  padding: 2px 9px;
  border: 1px solid #554681;
  border-radius: 6px;
  background: #2b2442;
  color: #d4c5ff;
  font-size: 12px;
  font-weight: 600;
}
.h3-setup-card .h3-setup-metrics {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0;
  margin: 0;
  padding: 14px 16px 10px;
}
.h3-setup-metrics .h3-setup-detail {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 4px;
  padding: 0 16px;
  border: 0;
  border-left: 1px solid #303b4d;
  min-width: 0;
}
.h3-setup-metrics .h3-setup-detail:first-child { padding-left: 0; border-left: 0; }
.h3-setup-card dt { color: #94a3b8; font-size: 11px; font-weight: 500; letter-spacing: 0.02em; }
.h3-setup-card dd { margin: 0; color: #edf2f7; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.h3-setup-metrics .h3-setup-detail dd { text-align: left; font-size: 14px; font-weight: 600; letter-spacing: -0.012em; }
.h3-setup-context {
  display: flex;
  flex-wrap: wrap;
  gap: 5px 18px;
  padding: 0 16px 12px;
  color: #aab7c9;
  font-size: 12px;
}
.h3-setup-card .h3-setup-disclosure { border-top: 1px solid #293548; }
.h3-setup-card .h3-setup-disclosure summary {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 16px;
  color: #bac5d6;
  background: transparent;
  cursor: pointer;
  font-size: 12px;
  font-weight: 500;
  list-style: none;
}
.h3-setup-disclosure summary::-webkit-details-marker { display: none; }
.h3-setup-disclosure summary::after { content: "+"; margin-left: auto; color: #94a3b8; }
.h3-setup-disclosure[open] summary::after { content: "−"; }
.h3-setup-card .h3-setup-disclosure summary:hover { color: #ede9fe; background: #1b2537; }
.h3-setup-disclosure summary:focus-visible { outline: 2px solid #a78bfa; outline-offset: -2px; }
.h3-setup-card .h3-setup-detail-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
  padding: 0 16px 12px;
  background: transparent;
}
.h3-setup-detail-grid dl, .h3-setup-changes { margin: 0; }
.h3-setup-detail-grid .h3-setup-detail, .h3-setup-changes .h3-setup-detail {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.5fr);
  gap: 12px;
  padding: 6px 0;
  border-top: 1px solid #293548;
  font-size: 12px;
}
.h3-setup-detail-grid dd, .h3-setup-changes dd { text-align: right; }
.h3-setup-changes { padding: 0 16px 12px; }
.h3-setup-card ul { margin: 0; padding: 0 16px 12px 32px; font-size: 12px; color: #aab7c9; }
.h3-setup-card [role="alert"] { padding: 10px 16px; color: #fcd34d; }
@container (max-width: 520px) {
  .h3-setup-card .h3-setup-metrics { grid-template-columns: 1fr; gap: 9px; }
  .h3-setup-metrics .h3-setup-detail { flex-direction: row; justify-content: space-between; align-items: baseline; border: 0; padding: 0; gap: 12px; }
  .h3-setup-metrics .h3-setup-detail dd { text-align: right; font-size: 13px; }
  .h3-setup-card .h3-setup-detail-grid { grid-template-columns: 1fr; gap: 0; }
}
"""

# Workspace rules target only owned classes/IDs and semantic roles. They are
# applied by the workspace composition root.
H3_WORKSPACE_CSS = """
.h3-compare-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.h3-compare-pair figure { margin: 0; min-width: 0; }
.h3-compare-pair video { width: 100%; max-height: 420px; }
.h3-compare-video input[type=range] { width: 100%; }
@media (max-width: 600px) { .h3-compare-pair { grid-template-columns: 1fr; } }
.h3-workspace {
  --layout-gap: 8px;
  --h3-surface: #eff2ee;
  --h3-muted-surface: #dfe5e1;
  --h3-text: #202e2b;
  --h3-muted: #4e6058;
  --h3-border: #c1cfc7;
  --h3-accent: #066d5c;
  --h3-focus: #066d5c;
  --h3-accent-soft: #cee6dc;
  --h3-accent-ink: #065f51;
  --h3-disclosure: #e5ebe6;
  --h3-disclosure-hover: #d6e3da;
  --h3-disclosure-border: #a4bab0;
  --body-text-color: var(--h3-text);
  --body-text-color-subdued: var(--h3-muted);
  --input-placeholder-color: #53645c;
  --block-background-fill: var(--h3-surface);
  --block-border-color: var(--h3-border);
  --input-background-fill: var(--h3-surface);
  --input-border-color: var(--h3-border);
  --button-primary-background-fill: #087f6c;
  --button-primary-background-fill-hover: #066555;
  --button-primary-border-color: #087f6c;
  --button-primary-border-color-hover: #066555;
  --button-primary-text-color: #fff;
  --button-primary-text-color-hover: #fff;
  --button-secondary-background-fill: var(--h3-surface);
  --button-secondary-background-fill-hover: var(--h3-muted-surface);
  --button-secondary-text-color: var(--h3-text);
  --button-secondary-border-color: var(--h3-border);
  --checkbox-background-color-selected: var(--h3-accent);
  --checkbox-border-color-selected: var(--h3-accent);
  --slider-color: var(--h3-accent);
  --link-text-color: var(--h3-accent);
  --font: var(--font-sans);
  --font-mono: "JetBrains Mono", "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --radius-lg: 12px;
  --radius-md: 8px;
  max-width: none;
  margin: 0 auto;
  padding: 12px 16px 28px;
  background: var(--h3-muted-surface);
  color: var(--h3-text);
  font-family: var(--font-sans);
  font-size: var(--text-base, 14px);
  line-height: var(--leading-body, 1.58);
  letter-spacing: var(--tracking-body, -0.011em);
  font-feature-settings: "cv02" 1, "cv03" 1, "cv04" 1, "cv11" 1;
}
.dark .h3-workspace {
  --h3-surface: #13161b;
  --h3-muted-surface: #0e1013;
  --h3-text: #f2f4f8;
  --h3-muted: #9aa3b2;
  --h3-border: #262c38;
  --h3-accent: #f59e0b; --h3-focus: #f59e0b;
  --h3-accent-soft: #2a2011; --h3-accent-ink: #fcd34d;
  --h3-disclosure: #191e26;
  --h3-disclosure-hover: #212834;
  --h3-disclosure-border: #384152;
  --input-placeholder-color: #8b95a5;
}
body:has(.h3-workspace), .gradio-container:has(.h3-workspace) { background: #dfe5e1; }
/* The workspace fills the window; Gradio's own 32px side padding would only add empty margins. */
.gradio-container:has(.h3-workspace) .main.app { padding: 8px clamp(0px, 1vw, 16px); }
:is(.dark body, body.dark):has(.h3-workspace), .dark .gradio-container:has(.h3-workspace) { background: #0e1013; }
/* Top bar: the header row and the main tab row share the workspace grid's first row.
   Brand, Create tasks, the other main tabs, then status; the Create tab itself is
   hidden because the tasks open it, and the engine bridge stays out of sight because
   each multi-engine page renders its own engine switcher on the mode line. */
div.h3-workspace.column { display: grid; grid-template-columns: auto auto minmax(0, 1fr) auto auto; column-gap: 12px; row-gap: var(--layout-gap); align-content: start; }
.h3-workspace > *, .h3-workspace #h3-main-tabs > * { grid-column: 1 / -1; min-width: 0; }
.h3-workspace::before { content: ""; grid-row: 1; grid-column: 1 / -1; margin: -12px -16px 4px; background: var(--h3-surface); border-bottom: 1px solid var(--h3-border); }
.h3-workspace .h3-workspace-header, .h3-workspace #h3-main-tabs { display: contents !important; }
.h3-workspace .h3-workspace-header > *, .h3-workspace #h3-main-tabs > .tab-wrapper { grid-row: 1; z-index: 1; min-width: 0 !important; margin: -12px 0 4px; min-height: 60px; display: flex; align-items: center; border: 0; padding: 0; background: transparent; }
.h3-workspace .h3-workspace-header > .block:has(.h3-hero) { grid-column: 1; }
.h3-workspace .h3-workspace-header > .h3-task-picker { grid-column: 2; align-items: stretch; }
.h3-workspace #h3-main-tabs > .tab-wrapper { grid-column: 3; align-items: stretch; overflow-x: auto; scrollbar-width: none; }
.h3-workspace #h3-main-tabs > .tab-wrapper::-webkit-scrollbar { display: none; }
.h3-workspace .h3-workspace-header > .h3-header-status { grid-column: 4; flex-direction: column; align-items: flex-end; justify-content: center; gap: 2px; font-size: 12px; }
.h3-workspace .h3-workspace-header > .h3-theme-switch { grid-column: 5; justify-content: flex-end; }
.h3-workspace .h3-theme-toggle { display: inline-flex; align-items: center; justify-content: center; width: 36px; height: 36px; padding: 0; border: 1px solid var(--h3-border); border-radius: 9px; background: var(--h3-surface); color: var(--h3-muted); cursor: pointer; transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease; }
.h3-workspace .h3-theme-toggle:hover { background: var(--h3-muted-surface); color: var(--h3-text); border-color: var(--h3-accent); }
.h3-workspace .h3-theme-toggle:focus-visible { outline: 2px solid var(--h3-focus); outline-offset: 2px; }
.h3-workspace .h3-theme-toggle .h3-icon-sun { display: none; }
.h3-workspace .h3-theme-toggle .h3-icon-moon { display: block; }
.dark .h3-workspace .h3-theme-toggle .h3-icon-sun { display: block; }
.dark .h3-workspace .h3-theme-toggle .h3-icon-moon { display: none; }
.h3-workspace .h3-workspace-header > .h3-engine-bar { display: none !important; }
.h3-workspace .h3-hero { display: flex; align-items: center; gap: 10px; padding: 0; }
.h3-workspace .h3-brand-mark { display: grid; place-items: center; width: 32px; height: 32px; flex-shrink: 0; border-radius: 9px; background: #087f6c; color: white; font-size: 12.5px; font-weight: 650; letter-spacing: -.03em; }
.h3-workspace .h3-hero h1 { font-size: 15px; font-weight: 650; line-height: 1.2; letter-spacing: -.022em; margin: 0; white-space: nowrap; text-wrap: balance; }
.h3-workspace .h3-eyebrow { font-size: 11px; font-weight: 600; line-height: 1.3; letter-spacing: var(--tracking-caps, .085em); text-transform: uppercase; color: var(--h3-accent); margin: 0; }
.h3-workspace .html-container { padding: 0; }
.h3-workspace .h3-header-status p { margin: 0; white-space: nowrap; }
.h3-workspace .h3-header-status :is(.h3-system-ready, .h3-system-warning, .h3-system-status) { padding: 0; margin: 0; }
.h3-workspace .h3-task-picker :is(.form, .block, fieldset, .wrap) { display: flex; align-items: stretch; height: 100%; margin: 0; padding: 0; border: 0; box-shadow: none; background: transparent; gap: 2px; flex-wrap: nowrap; }
.h3-workspace .h3-task-picker label:has(input[type="radio"]) { position: relative; display: flex; align-items: center; min-height: 0; margin: 0; padding: 0 8px; border: 0; border-bottom: 2px solid transparent; border-radius: 0; background: transparent; box-shadow: none; color: var(--h3-muted); font-weight: 500; white-space: nowrap; cursor: pointer; }
.h3-workspace .h3-task-picker label:has(input[type="radio"]):hover { color: var(--h3-text); }
.h3-workspace .h3-task-picker label input[type="radio"] { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer; }
.h3-workspace .h3-task-picker label:has(input:focus-visible) { outline: 2px solid var(--h3-focus); outline-offset: -4px; border-radius: 6px; }
.h3-workspace .h3-task-picker label:has(input:checked) { border-bottom-color: var(--h3-accent); color: var(--h3-accent); font-weight: 600; }
/* Two groups: basic generation (Video, Image, Song), then the production workspaces from Remake on.
   Picked by value, so reordering or renaming a task never moves the divider. */
.h3-workspace .h3-task-picker label:has(input[value="Remake"]) { margin-left: 14px; }
.h3-workspace .h3-task-picker label:has(input[value="Remake"])::before { content: ""; position: absolute; left: -8px; top: 50%;
  width: 1px; height: 24px; transform: translateY(-50%); background: var(--h3-border); pointer-events: none; }
/* Away from Create no task is the current place. */
.h3-workspace:has(#h3-main-tabs [data-tab-id="create"][aria-selected="false"]) .h3-task-picker label:has(input:checked) { border-bottom-color: transparent; color: var(--h3-muted); font-weight: 500; }
.h3-workspace #h3-main-tabs > .tab-wrapper::before { content: ""; align-self: center; width: 1px; height: 24px; margin-right: 8px; background: var(--h3-border); }
.h3-workspace #h3-main-tabs > div > [role="tablist"] { display: flex; flex: 1 1 auto; width: auto; flex-wrap: nowrap; align-items: center; gap: 2px; height: auto; border: 0; padding: 0; overflow: visible; }
.h3-workspace #h3-main-tabs > div > [role="tablist"]::after, .h3-workspace #h3-main-tabs > div > [role="tablist"] > button::after { display: none; }
.h3-workspace #h3-main-tabs > div > [role="tablist"] > button { min-height: 40px; padding: 0 8px; border: 0; border-radius: 8px; color: var(--h3-muted); font-weight: 500; background: transparent; white-space: nowrap; }
.h3-workspace #h3-main-tabs > div > [role="tablist"] > button[data-tab-id="create"] { display: none; }
.h3-workspace #h3-main-tabs > div > [role="tablist"] > button:hover { background: var(--h3-muted-surface); color: var(--h3-text); }
.h3-workspace #h3-main-tabs > div > [role="tablist"] > button[aria-selected="true"] { color: var(--h3-accent-ink); background: var(--h3-accent-soft); font-weight: 600; }
.h3-workspace #h3-main-tabs > div > [role="tablist"] > button[aria-selected="true"]::after { display: none; }
.h3-workspace #h3-main-tabs > [role="tabpanel"] { border: 0; padding: 0; background: transparent; }
.h3-workspace #h3-engine-tabs > [role="tabpanel"] { border: 0; padding: 0; background: transparent; }
.h3-workspace .h3-mobile-nav-container { display: none; }
/* Engine: compact segmented pill switcher in the right corner of the top bar. */
.h3-workspace .h3-engine-bar :is(.form, .block, fieldset) { flex: 0 0 auto; width: auto !important; display: flex; align-items: center; min-width: 0; margin: 0; padding: 0; border: 0; background: transparent; box-shadow: none; }
.h3-workspace .h3-engine-bar fieldset > .wrap { display: flex; flex-wrap: nowrap; gap: 2px; padding: 3px; border: 1px solid var(--h3-border); border-radius: 9px; background: var(--h3-surface); }
.h3-workspace .h3-engine-bar label:has(input[type="radio"]) { position: relative; display: flex; align-items: center; min-height: 30px; margin: 0; padding: 0 10px; border: 0; border-radius: 6px; background: transparent; box-shadow: none; color: var(--h3-muted); font-size: 13px; font-weight: 500; white-space: nowrap; cursor: pointer; }
.h3-workspace .h3-engine-bar label:has(input[type="radio"]):hover { color: var(--h3-text); background: var(--h3-muted-surface); }
.h3-workspace .h3-engine-bar label input[type="radio"] { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer; }
.h3-workspace .h3-engine-bar label:has(input:checked) { color: var(--h3-accent-ink); background: var(--h3-accent-soft); font-weight: 600; }
.h3-workspace .h3-engine-bar label:has(input:focus-visible) { outline: 2px solid var(--h3-focus); outline-offset: 1px; }
.h3-workspace #h3-engine-tabs > div:has(> [role="tablist"]) { display: none; }
.h3-workspace .h3-generator-shell { gap: 20px; align-items: flex-start; }
.h3-workspace .h3-composer, .h3-workspace .h3-preview-panel { min-width: 0; }
.h3-workspace :is(.h3-composer, .h3-preview-panel) { border: 1px solid var(--h3-border); border-radius: 16px; padding: 16px; background: var(--h3-surface); box-shadow: 0 4px 18px #122e2106; }
.h3-workspace .h3-panel-heading { display: flex; align-items: center; gap: 12px; padding: 0 0 6px; }
.h3-workspace .h3-panel-heading h3 { margin: 0; font-size: 16px; font-weight: 600; line-height: var(--leading-heading, 1.24); letter-spacing: var(--tracking-heading, -.02em); text-wrap: balance; }
.h3-workspace .h3-panel-heading p { margin: 4px 0 0; font-size: 13px; line-height: var(--leading-body, 1.58); color: var(--h3-muted); max-width: var(--measure-prose, 62ch); text-wrap: pretty; }
.h3-workspace .h3-step { display: grid; place-items: center; width: 32px; height: 32px; flex-shrink: 0; border: 1px solid var(--h3-border); border-radius: 10px; color: var(--h3-accent); background: var(--h3-muted-surface); font-size: 11px; font-weight: 650; font-variant-numeric: tabular-nums; }
.h3-workspace .h3-prompt-editor textarea { min-height: 150px; font-size: var(--text-md, 15px); line-height: var(--leading-prose, 1.66); letter-spacing: var(--tracking-body, -0.011em); }
.h3-workspace #h3-output-settings { border-top: 1px solid var(--h3-border); padding-top: 16px; margin-top: 4px; }
.h3-workspace .h3-result-player { min-height: 260px; background: var(--h3-muted-surface); border-style: dashed; }
.h3-workspace .h3-result-player .empty { flex-direction: column; gap: 10px; color: var(--h3-muted); }
.h3-workspace .h3-result-player .empty::after { content: "Your video will appear here"; font-size: 13px; }
/* Small buttons in Compose: an action, and links that open a Fine-tune tab. */
.h3-workspace .h3-settings-links { flex-wrap: wrap; align-items: center; gap: 6px; }
.h3-workspace .h3-settings-links > button { flex: 0 1 auto !important; min-width: 0 !important; min-height: 36px; padding: 6px 12px; border-radius: 8px; font-size: 13px; font-weight: 600; }
.h3-workspace .h3-settings-links > button:not(.h3-settings-link) { border: 1px solid var(--h3-border); }
.h3-workspace button.h3-settings-link { border-color: transparent; background: transparent; color: var(--h3-accent); box-shadow: none; }
.h3-workspace button.h3-settings-link:hover { background: var(--h3-muted-surface); }
/* Give every Gradio disclosure the same visible, clickable header. The accent
   rail lives on the container so it runs down the open content too, tying the
   revealed controls to their header instead of the surrounding page. */
.h3-workspace .gr-accordion {
  padding: 0;
  overflow: hidden;
  border: 1px solid var(--h3-disclosure-border);
  border-radius: 10px;
  background: var(--h3-surface);
  box-shadow: inset 3px 0 var(--h3-accent), 0 1px 2px #122e210d;
  transition: box-shadow 120ms ease;
}
.h3-workspace .gr-accordion:has(> button.label-wrap:hover) {
  box-shadow: inset 3px 0 var(--h3-accent), 0 3px 10px #122e211a;
}
.h3-workspace .gr-accordion + .gr-accordion { margin-top: 2px; }
.h3-workspace .gr-accordion > button.label-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  min-height: 48px;
  padding: 10px 12px 10px 17px;
  border: 0;
  border-radius: 0;
  background: var(--h3-disclosure);
  box-shadow: inset 3px 0 var(--h3-accent);
  color: var(--h3-accent);
  text-align: start;
  cursor: pointer;
  transition: background-color 120ms ease;
}
.h3-workspace .gr-accordion > button.label-wrap > span:first-child {
  flex: 1;
  min-width: 0;
  font-size: 14px;
  font-weight: 650;
  line-height: 1.45;
}
/* Spell out the action; the empty alt text keeps it out of the accessible name. */
.h3-workspace .gr-accordion > button.label-wrap::after {
  content: "Show" / "";
  order: 1;
  color: var(--h3-muted);
  font-size: 12px;
  font-weight: 600;
}
.h3-workspace .gr-accordion > button.label-wrap.open::after { content: "Hide" / ""; }
.h3-workspace .gr-accordion > button.label-wrap > .icon {
  display: grid;
  place-items: center;
  order: 2;
  flex: 0 0 26px;
  width: 26px;
  height: 26px;
  border: 1px solid var(--h3-accent);
  border-radius: 50%;
  background: var(--h3-accent);
  color: var(--h3-surface);
  font-size: 11px;
  transform: rotate(-90deg) !important;
  transition: transform 160ms ease, background-color 120ms ease, color 120ms ease;
}
.h3-workspace .gr-accordion > button.label-wrap.open > .icon {
  background: var(--h3-surface);
  color: var(--h3-accent);
  transform: rotate(0deg) !important;
}
.h3-workspace .gr-accordion > button.label-wrap:hover {
  background: var(--h3-disclosure-hover);
}
.h3-workspace .gr-accordion > button.label-wrap:hover::after { color: var(--h3-accent); }
.h3-workspace .gr-accordion > button.label-wrap.open {
  box-shadow: inset 3px 0 var(--h3-accent), 0 1px var(--h3-disclosure-border);
}
.h3-workspace .gr-accordion > button.label-wrap:focus-visible {
  outline: 2px solid var(--h3-focus);
  outline-offset: -3px;
}
.h3-workspace .gr-accordion > div[data-testid="accordion-content"] {
  padding: 14px 14px 14px 17px;
}
@media (prefers-reduced-motion: reduce) {
  .h3-workspace .gr-accordion,
  .h3-workspace .gr-accordion > button.label-wrap,
  .h3-workspace .gr-accordion > button.label-wrap > .icon { transition: none; }
}
.h3-workspace .h3-engine-view { padding: 20px; border: 1px solid var(--h3-border); border-radius: 16px; background: var(--h3-surface); }
.h3-workspace .h3-engine-view:has(iframe) { padding: 0; border: 0; border-radius: 0; background: transparent; }
.h3-workspace .h3-essentials { border: 1px solid var(--h3-border); border-radius: 12px; padding: 12px; background: var(--h3-surface); }
.h3-workspace .h3-action-dock { padding: 14px; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-generation-buttons { gap: 8px; }
.h3-workspace .h3-generation-buttons > button { min-width: 100px; min-height: 44px; white-space: nowrap; }
.h3-workspace .h3-generation-buttons > button:not(.h3-primary-action) { border: 1px solid var(--h3-border); }
.h3-workspace .h3-primary-action { font-weight: 650; }
.h3-workspace .h3-primary-action:not(:disabled):not(.h3-busy) { box-shadow: 0 4px 14px #087f6c40; }
.h3-workspace button:disabled { cursor: not-allowed; opacity: .6; }
/* A GPU button while its job runs (job_admission.busy_updates). */
button.h3-busy { pointer-events: none; opacity: .6; }
.h3-workspace .h3-shortcut-hint { margin: 6px 0 0; font-size: 12px; color: var(--h3-muted); }
@media (pointer: coarse) { .h3-workspace .h3-shortcut-hint { display: none; } }
.h3-workspace kbd { padding: 1px 6px; border: 1px solid var(--h3-border); border-bottom-width: 2px; border-radius: 5px; background: var(--h3-surface); font: 500 11px/1.45 var(--font-mono, ui-monospace, monospace); font-variant-numeric: tabular-nums; }
.h3-workspace .h3-action-dock .h3-status { margin-top: 8px; }
.h3-workspace :is(.h3-actions-slot, .h3-action-dock) { scroll-margin-top: 16px; }
.h3-workspace .h3-gallery-workspace { gap: 16px; align-items: flex-start; }
.h3-workspace .h3-gallery-filters { align-items: center; }
.h3-workspace .h3-compare-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.h3-workspace .h3-compare-pair figure { margin: 0; }
.h3-workspace .h3-compare-pair video { width: 100%; }
.h3-workspace .h3-job-details pre { max-height: 360px; overflow: auto; }
.h3-workspace .h3-section-intro { padding: 0; }
.h3-workspace .h3-section-intro :is(h3, p) { margin: 0 0 6px; }
.h3-workspace .h3-section-intro p { color: var(--h3-muted); }
.h3-workspace .h3-system-status { display: flex; gap: 8px; align-items: center; }
.h3-workspace :is(.h3-system-ready, .h3-system-warning) { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px; padding: 8px 0; }
.h3-workspace .h3-mobile-nav a { display: inline-flex; align-items: center; min-height: 44px; padding: 0 12px; }
.h3-workspace .h3-readiness { display: flex; gap: 6px; padding: 8px 0; }
.h3-workspace .h3-setup-card { color: var(--h3-text); background: var(--h3-surface); border-color: var(--h3-border); font-size: 14px; }
.h3-workspace .h3-setup-card .h3-setup-heading { background: var(--h3-muted-surface); border-color: var(--h3-border); }
.h3-workspace .h3-setup-heading > strong, .h3-workspace .h3-setup-card dd { color: var(--h3-text); }
.h3-workspace .h3-setup-heading > span { color: var(--h3-accent); background: var(--h3-surface); border-color: var(--h3-border); }
.h3-workspace .h3-setup-card dt, .h3-workspace .h3-setup-context, .h3-workspace .h3-setup-card ul { color: var(--h3-muted); font-size: 13px; }
.h3-workspace .h3-setup-card .h3-setup-disclosure, .h3-workspace .h3-setup-metrics .h3-setup-detail, .h3-workspace .h3-setup-detail-grid .h3-setup-detail, .h3-workspace .h3-setup-changes .h3-setup-detail { border-color: var(--h3-border); }
.h3-workspace .h3-setup-card .h3-setup-disclosure summary { min-height: 40px; color: var(--h3-accent); background: var(--h3-disclosure); font-size: 13px; font-weight: 600; box-shadow: inset 3px 0 var(--h3-accent); }
.h3-workspace .h3-setup-card .h3-setup-disclosure summary:hover { background: var(--h3-disclosure-hover); }
.h3-workspace .h3-setup-disclosure summary::after { content: "▾" / ""; display: grid; place-items: center; width: 20px; height: 20px; border-radius: 50%; color: var(--h3-surface); background: var(--h3-accent); font-size: 11px; transform: rotate(-90deg); transition: transform 160ms ease; }
.h3-workspace .h3-setup-disclosure[open] summary::after { content: "▾" / ""; color: var(--h3-accent); background: var(--h3-surface); box-shadow: inset 0 0 0 1px var(--h3-accent); transform: none; }
.h3-workspace .h3-setup-disclosure[open] summary { box-shadow: inset 3px 0 var(--h3-accent), 0 1px var(--h3-disclosure-border); }
.h3-workspace .h3-setup-disclosure[open] > :not(summary) { padding-top: 10px; box-shadow: inset 3px 0 var(--h3-accent); }
@media (prefers-reduced-motion: reduce) { .h3-workspace .h3-setup-disclosure summary::after { transition: none; } }
.h3-workspace :is(button, input, textarea, select, summary, a):focus-visible { outline: 2px solid var(--h3-focus); outline-offset: 3px; scroll-margin: 100px 0; }
.h3-workspace .h3-view-heading { align-items: center; margin-bottom: 8px; }
.h3-workspace :is(.h3-gallery-shell, .h3-models-shell) { background: transparent; border: 0; padding: 0; gap: 16px; }
.h3-workspace .h3-view-heading h2 { font-size: 22px; font-weight: 650; line-height: var(--leading-display, 1.15); letter-spacing: var(--tracking-display, -.028em); margin: 0 0 6px; text-wrap: balance; }
.h3-workspace .h3-view-heading p { color: var(--h3-muted); font-size: 14px; line-height: var(--leading-body, 1.58); margin: 0; max-width: var(--measure-prose, 62ch); text-wrap: pretty; }
.h3-workspace .h3-gallery-toolbar { align-items: center; gap: 12px; padding: 12px; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-library-button { width: 150px !important; min-width: 150px !important; flex: 0 0 150px !important; }
.h3-workspace .h3-gallery-status { color: var(--h3-muted); font-size: 13px; min-width: 200px; }
.h3-workspace .h3-gallery-filters { align-items: center; gap: 12px; padding-bottom: 8px; }
.h3-workspace .h3-gallery-section-title h3 { margin: 0 0 4px; font-size: 17px; }
.h3-workspace .h3-gallery-section-title p { margin: 0; font-size: 13px; color: var(--h3-muted); }
.h3-workspace .h3-gallery-grid { border-radius: 12px; }
.h3-workspace .h3-gallery-grid button:focus-visible { outline-offset: -3px; }
.h3-workspace .h3-gallery-card { border: 1px solid var(--h3-border); border-radius: 10px; }
.h3-workspace .h3-gallery-download { overflow-wrap: anywhere; }
.h3-workspace .h3-gallery-danger-actions { gap: 8px; }
/* Media: header actions, one-line toolbar, inspector tabs and the compare tray. */
.h3-workspace .h3-visually-hidden-label [data-testid="block-info"] { position: absolute !important; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.h3-workspace .h3-gallery-header { flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 16px; }
.h3-workspace .h3-gallery-header > .h3-gallery-heading { flex: 1 1 360px !important; margin-bottom: 0; }
.h3-workspace .h3-gallery-header > .h3-gallery-header-actions { flex: 0 0 auto !important; width: auto !important; flex-wrap: nowrap; justify-content: flex-end; gap: 8px; }
.h3-workspace .h3-gallery-header-actions > button { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; min-height: 40px; padding: 0 16px; white-space: nowrap; }
.h3-workspace .h3-gallery-panel { padding: 16px; gap: 12px; background: var(--h3-surface); }
.h3-workspace .h3-gallery-toolbar { padding: 8px 10px; background: var(--h3-surface); }
/* Gradio groups the toolbar's form controls into one box; lay them out as one line instead. */
.h3-workspace .h3-gallery-toolbar > .form { flex: 1 1 auto !important; flex-direction: row; flex-wrap: wrap; align-items: center; gap: 12px; border: 0; background: transparent; box-shadow: none; }
.h3-workspace .h3-gallery-toolbar > .form > * { border: 0; background: transparent; box-shadow: none; }
.h3-workspace .h3-gallery-toolbar > .form > .block:has(textarea, input[type="text"]) { flex: 1 1 260px !important; }
.h3-workspace #h3-library-kind { flex: 0 0 auto !important; width: auto !important; padding: 0; border: 0; background: transparent; }
.h3-workspace #h3-library-kind .wrap label { flex: 0 0 auto; }
.h3-workspace .h3-gallery-toolbar .h3-gallery-filter { flex: 0 1 180px !important; }
.h3-workspace .h3-gallery-status-row { flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 4px 16px; }
.h3-workspace .h3-gallery-status-row > * { flex: 0 1 auto !important; width: auto !important; min-width: 0 !important; }
/* Thumbnails follow the media type: square images, wide video and audio. */
.h3-workspace #generated-video-gallery .thumbnail-item { aspect-ratio: 16 / 10 !important; height: auto !important; }
.h3-workspace:has(#h3-library-kind input[value="Image"]:checked) #generated-video-gallery .thumbnail-item { aspect-ratio: 1 !important; }
.h3-workspace .h3-gallery-inspector { scroll-margin-top: 12px; }
.h3-workspace .h3-lineage { list-style: none; margin: 0; padding: 0; }
.h3-workspace .h3-lineage li { position: relative; display: flex; flex-direction: column; gap: 2px; padding: 6px 0 6px 22px; }
.h3-workspace .h3-lineage li::before { content: ""; position: absolute; left: 0; top: 11px; width: 10px; height: 10px; border: 2px solid var(--h3-accent); border-radius: 50%; background: var(--h3-surface); box-sizing: border-box; }
.h3-workspace .h3-lineage li:not(:last-child)::after { content: ""; position: absolute; left: 4px; top: 23px; bottom: -9px; width: 2px; background: var(--h3-border); }
.h3-workspace .h3-lineage li[aria-current="true"]::before { background: var(--h3-accent); }
.h3-workspace .h3-lineage strong { font-size: 14px; overflow-wrap: anywhere; }
.h3-workspace .h3-lineage span, .h3-workspace .h3-lineage-empty { font-size: 12px; color: var(--h3-muted); }
.h3-workspace .h3-gallery-counts { color: var(--h3-muted); font-size: 13px; font-variant-numeric: tabular-nums; }
.h3-workspace .h3-gallery-title-row { align-items: center; gap: 12px; }
.h3-workspace .h3-gallery-title-row > .h3-gallery-download { flex: 1 1 auto !important; min-width: 0; }
.h3-workspace .h3-gallery-star { min-height: 40px; color: #8a4600; }
.dark .h3-workspace .h3-gallery-star { color: #f3b46a; }
.h3-workspace #h3-library-kind .wrap { flex-wrap: nowrap; gap: 4px; padding: 4px; border-radius: 9px; background: var(--h3-disclosure); }
.h3-workspace #h3-library-kind .wrap label { min-height: 36px; padding: 0 14px; border: 0; border-radius: 6px; background: transparent; box-shadow: none; }
.h3-workspace #h3-library-kind .wrap label.selected { background: var(--h3-surface); color: var(--h3-text); font-weight: 600; box-shadow: 0 1px 2px #0000001f; }
.h3-workspace #h3-library-kind .wrap input { position: absolute; width: 1px; height: 1px; opacity: 0; }
.h3-workspace #h3-library-kind .wrap label:has(input:focus-visible) { outline: 2px solid var(--h3-focus); outline-offset: 2px; }
.h3-workspace .h3-gallery-browse { gap: 12px; }
.h3-workspace .h3-gallery-more { align-self: center; max-width: 220px; }
.h3-workspace .h3-gallery-inspector { gap: 12px; }
.h3-workspace .h3-gallery-actions-row { gap: 8px; }
.h3-workspace .h3-gallery-set-as { padding: 8px; }
.h3-workspace .h3-inspector-tabs button[role="tab"] { min-height: 40px; font-size: 14px; }
.h3-workspace :is(.h3-media-inspector, .h3-media-annotations, .h3-gallery-enhance) { gap: 12px; padding-top: 8px; }
.h3-workspace .h3-gallery-note p { margin: 0; font-size: 13px; color: var(--h3-muted); }
.h3-workspace .h3-gallery-danger { border: 0; border-top: 1px solid var(--h3-border); border-radius: 0; background: transparent; box-shadow: none; }
.h3-workspace .h3-gallery-danger > button.label-wrap { color: #b42318; }
.dark .h3-workspace .h3-gallery-danger > button.label-wrap { color: #f5a097; }
.h3-workspace .h3-gallery-confirm { padding: 12px; border: 1px solid #f1c3bd; border-radius: 8px; background: #fdf3f2; }
.dark .h3-workspace .h3-gallery-confirm { border-color: #7f2a22; background: #3a1714; }
.h3-workspace .h3-compare-tray { padding: 16px; gap: 12px; border: 1px solid var(--h3-disclosure-border); border-radius: 12px; background: var(--h3-disclosure); }
/* System and Jobs share a responsive workspace and use the active Gradio theme. */
.h3-workspace .h3-ops-page { width: 100%; gap: 16px; padding: 12px clamp(4px, 2vw, 24px) 24px; }
.h3-ops-page .h3-ops-hero {
  align-items: center; justify-content: space-between; gap: 14px 20px;
  padding: 22px clamp(14px, 2.5vw, 32px); border: 1px solid var(--h3-disclosure-border);
  border-radius: 16px; background: var(--h3-accent-soft);
}
.h3-ops-page .block.h3-ops-heading-copy { flex: 1 1 360px !important; }
.h3-ops-page .h3-ops-title { display: flex; align-items: flex-start; gap: 14px; }
.h3-ops-page .h3-ops-title h2 { margin: 0 0 6px; font-size: clamp(26px, 2.8vw, 34px); line-height: 1.08; letter-spacing: -.032em; font-weight: 650; text-wrap: balance; }
.h3-ops-page .h3-ops-title p { margin: 0; color: var(--h3-muted); max-width: var(--measure-prose, 62ch); line-height: var(--leading-body, 1.58); text-wrap: pretty; }
.h3-ops-page .h3-ops-icon {
  display: grid; place-items: center; flex: none; width: 48px; height: 48px; margin-top: 2px;
  border: 1px solid var(--h3-disclosure-border); border-radius: 12px;
  background: var(--h3-surface); color: var(--h3-accent-ink);
}
.h3-ops-page .h3-ops-actions { gap: 8px; width: auto; flex-wrap: wrap; }
.h3-ops-page :is(.h3-ops-hero, .h3-ops-panel-header, .h3-ops-actions) > :is(button, a) {
  flex: 0 0 auto !important; width: max-content !important; min-width: 0 !important; max-width: 100%;
  min-height: 44px; padding-inline: 14px; border-radius: 8px; font-size: 14px;
}
.h3-ops-page .h3-ops-actions > :is(button, a) { margin: 0; }
.h3-ops-page :is(button, a).secondary:not(.label-wrap) { border: 1px solid var(--h3-disclosure-border); }
.h3-ops-page .h3-ops-hero > .h3-ops-actions { flex: 0 1 auto !important; width: fit-content !important; min-width: 0 !important; }
.h3-ops-page .h3-ops-hero .primary { --button-primary-background-fill: #087766; --button-primary-border-color: #087766; }
.h3-ops-page .h3-ops-split { align-items: flex-start; flex-wrap: wrap; gap: 16px; }
.h3-ops-page .h3-ops-main { flex: 999 1 540px !important; }
.h3-ops-page .h3-ops-aside { flex: 1 1 320px !important; }
.h3-ops-page .h3-ops-recovery-field { flex: 1 1 260px !important; }
.h3-ops-page .h3-ops-panel {
  gap: 14px; padding: clamp(14px, 1.6vw, 20px); min-width: 0;
  border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-surface);
}
.h3-ops-page .h3-ops-panel-header { align-items: center; justify-content: space-between; gap: 10px; }
.h3-ops-page .h3-ops-panel-header > .form { flex: 0 1 auto !important; border: 0; box-shadow: none; background: transparent; }
.h3-ops-page .h3-ops-section-title h3 { margin: 0 0 4px; font-size: 19px; font-weight: 600; line-height: 1.22; letter-spacing: -.022em; text-wrap: balance; }
.h3-ops-page :is(.h3-ops-section-title, .h3-ops-note) p { margin: 0; color: var(--h3-muted); font-size: 13.5px; line-height: var(--leading-body, 1.58); max-width: var(--measure-prose, 62ch); text-wrap: pretty; }
.h3-workspace .h3-ops-page .gr-accordion { background: var(--h3-surface); border-color: var(--h3-border); box-shadow: none; }
.h3-workspace .h3-ops-page .gr-accordion > button.label-wrap {
  min-height: 44px; padding: 8px 12px; box-shadow: none; color: var(--h3-text); background: var(--h3-surface);
}
.h3-workspace .h3-ops-page .gr-accordion > button.label-wrap:hover { background: var(--h3-muted-surface); }
.h3-workspace .h3-ops-page .gr-accordion > button.label-wrap.open { box-shadow: 0 1px var(--h3-border); }
.h3-workspace .h3-ops-page .gr-accordion > button.label-wrap::after { content: none; }
.h3-workspace .h3-ops-page .gr-accordion > button.label-wrap > .icon {
  border-color: transparent; background: transparent; color: var(--h3-muted);
}
.h3-workspace .h3-ops-page .gr-accordion > div[data-testid="accordion-content"] { padding: 12px; }
.h3-ops-page .block.h3-ops-runtime { padding: 10px 14px; border-radius: 8px; background: var(--h3-muted-surface); overflow-wrap: anywhere; }
.h3-ops-page .h3-ops-runtime :is(.h3-system-status, .h3-system-ready, .h3-system-warning) { margin: 0; padding: 0; flex-wrap: wrap; min-height: 32px; align-items: center; }
.h3-ops-page .h3-ops-runtime span { color: var(--h3-muted); }
.h3-ops-page .h3-runtime-diagnostics { overflow-wrap: anywhere; }
.h3-ops-page .h3-engine-capabilities { margin: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr)); gap: 10px 20px; }
.h3-ops-page .h3-engine-capabilities > div { padding: 10px 0; border-top: 1px solid var(--h3-border); }
.h3-ops-page .h3-engine-capabilities dt { font-weight: 650; }
.h3-ops-page .h3-engine-capabilities dd { margin: 2px 0 0; color: var(--h3-muted); }
.h3-ops-page .h3-job-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 0; }
.h3-ops-page .h3-job-metrics > div { padding: 12px 16px; border: 1px solid var(--h3-border); border-radius: 10px; background: var(--h3-surface); }
.h3-ops-page .h3-job-metrics dt { font-size: 14px; color: var(--h3-muted); }
.h3-ops-page .h3-job-metrics dd { font-size: 30px; font-weight: 650; font-variant-numeric: tabular-nums; margin: 2px 0 0; line-height: 1.1; }
.h3-ops-page .h3-ops-table { overflow: auto; max-height: 460px; border: 1px solid var(--h3-border); border-radius: 8px; }
.h3-ops-page .h3-ops-table:focus-visible { outline: 2px solid var(--h3-focus); outline-offset: 2px; }
.h3-ops-page .h3-ops-table table { width: 100%; border-collapse: separate; border-spacing: 0; border: 0; margin: 0; font-size: 14px; }
.h3-ops-page .h3-ops-table :is(th, td) { text-align: left; padding: 10px 12px; border: 0; border-bottom: 1px solid var(--h3-border); }
.h3-ops-page .h3-ops-table th { position: sticky; top: 0; z-index: 1; background: var(--h3-muted-surface); color: var(--h3-muted); font-size: 13px; font-weight: 650; white-space: nowrap; }
.h3-ops-page .h3-ops-table td { vertical-align: middle; overflow-wrap: anywhere; }
.h3-ops-page .h3-ops-table tbody tr:last-child td { border-bottom: 0; }
.h3-ops-page .h3-model-inventory td:last-child { min-width: 140px; }
.h3-ops-page .h3-job-table td:first-child { padding-block: 4px; }
.h3-ops-page .h3-job-table td:nth-child(3) { min-width: 130px; }
.h3-ops-page .h3-job-table td:nth-child(n+4) { font-variant-numeric: tabular-nums; }
.h3-ops-page .h3-job-table tr[data-job-id] { cursor: pointer; }
.h3-ops-page .h3-job-table tr[data-job-id]:hover { background: var(--h3-muted-surface); }
.h3-ops-page .h3-job-table tr:has([aria-current="true"]) { background: var(--h3-accent-soft); }
.h3-ops-page .h3-job-table button { min-height: 44px; padding: 4px; text-align: left; color: var(--h3-accent-ink); }
.h3-ops-page .h3-job-table small { display: block; color: var(--h3-muted); font-size: 12px; }
.h3-ops-page .h3-job-filter input { min-height: 42px; }
.h3-workspace .h3-compare-selection-actions { gap: 8px; }
.h3-workspace .h3-compare-slots { gap: 16px; }
.h3-workspace .h3-compare-status { color: var(--h3-muted); font-size: 13px; }
.h3-workspace .h3-job-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 8px; border-radius: 6px; background: var(--h3-muted-surface); font-size: 12px; font-weight: 600; white-space: nowrap; }
.h3-workspace .h3-job-badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; flex-shrink: 0; }
.h3-workspace .h3-job-success { color: #166534; background: #dcfce7; }
.h3-workspace .h3-job-danger { color: #991b1b; background: #fee2e2; }
.h3-workspace .h3-job-waiting { color: #854d0e; background: #fef9c3; }
.h3-workspace .h3-job-active { color: #1e40af; background: #dbeafe; }
.dark .h3-workspace .h3-job-success { color: #bbf7d0; background: #14532d; }
.dark .h3-workspace .h3-job-danger { color: #fecaca; background: #7f1d1d; }
.dark .h3-workspace .h3-job-waiting { color: #fef08a; background: #713f12; }
.dark .h3-workspace .h3-job-active { color: #bfdbfe; background: #1e3a8a; }
.h3-workspace .h3-job-detail-heading { display: flex; justify-content: space-between; gap: 12px; align-items: center; }
.h3-workspace .h3-job-details { overflow-wrap: anywhere; }
.h3-workspace .h3-job-details details { padding: 10px; background: var(--h3-muted-surface); border-radius: 8px; font-size: 13px; }
.h3-workspace .h3-empty-state { padding: 32px 20px; text-align: center; border: 1px dashed var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-empty-state strong { font-size: 16px; }
.h3-workspace .h3-empty-state p { color: var(--h3-muted); font-size: 13px; margin: 8px auto 0; max-width: 360px; }
@media (max-width: 767px) {
  .h3-ops-page .h3-ops-main { flex-basis: 100% !important; }
  .h3-ops-page .h3-job-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .h3-workspace :is(.h3-gallery-toolbar, .h3-gallery-filters) { flex-direction: column; align-items: stretch; }
  .h3-workspace :is(.h3-gallery-toolbar, .h3-gallery-filters) > * { width: 100%; min-width: 0 !important; }
  .h3-workspace .h3-gallery-status { overflow-wrap: anywhere; }
  .h3-workspace .h3-library-button { width: 100% !important; flex-basis: auto !important; }
  .h3-workspace .h3-gallery-header > .h3-gallery-header-actions { width: 100% !important; flex-wrap: wrap; justify-content: stretch; }
  .h3-workspace .h3-gallery-header-actions > button { flex: 1 1 40% !important; }
  .h3-workspace .h3-gallery-toolbar > .form > * { flex: 1 1 100% !important; width: 100%; }
  .h3-workspace #h3-library-kind .wrap label { flex: 1 1 0; justify-content: center; }
}
/* Song: one studio of three columns (Brief, Draft, Record and takes) that wrap to a stack,
   in that order, on a narrow screen. */
.h3-workspace .h3-song .styler { gap: 12px; background: transparent; }
.h3-workspace .h3-song.h3-engine-view { border: 0; box-shadow: none; padding: 8px; }
.h3-workspace .h3-song-intro { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 18px 8px 22px; border-bottom: 1px solid var(--h3-border); margin-bottom: 10px; }
.h3-workspace .h3-song-intro h2 { margin: 6px 0 6px; font-size: clamp(24px, 2.4vw, 32px); line-height: 1.1; letter-spacing: -.03em; font-weight: 650; text-wrap: balance; }
.h3-workspace .h3-song-intro p:not(.h3-eyebrow) { margin: 0; color: var(--h3-muted); font-size: 14px; line-height: var(--leading-body, 1.58); max-width: var(--measure-prose, 62ch); text-wrap: pretty; }
.h3-workspace .h3-song-badge { border: 1px solid var(--h3-border); border-radius: 999px; padding: 7px 13px; font-size: 11px; font-weight: 600; letter-spacing: var(--tracking-caps, .085em); text-transform: uppercase; color: var(--h3-accent); white-space: nowrap; }
/* Fine-tune (.h3-settings-tabs) shares the stepper's look, without numbers. Plain selector
   lists, not :is(): Gradio's scoping splits on commas inside :is() and inflates specificity. */
.h3-workspace .h3-song-steps, .h3-workspace .h3-settings-tabs { border: 0; background: transparent; padding: 0; }
.h3-workspace .h3-song-steps { counter-reset: h3-song-step; }
.h3-workspace .h3-song-steps > .tab-wrapper, .h3-workspace .h3-settings-tabs > .tab-wrapper { border: 0; margin-bottom: 14px; padding: 0; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"], .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; border: 0; padding: 0; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button { counter-increment: h3-song-step; gap: 10px; min-height: 54px; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button, .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button { display: flex; align-items: center; min-width: 0; margin: 0; padding: 8px 14px; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-surface); color: var(--h3-muted); font-size: 14px; font-weight: 600; text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transition: border-color .15s, background .15s, color .15s; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button::before { content: counter(h3-song-step); display: grid; place-items: center; flex: none; width: 28px; height: 28px; border: 1px solid var(--h3-border); border-radius: 999px; background: var(--h3-muted-surface); color: var(--h3-accent); font-size: 12px; font-weight: 700; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button::after, .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button::after { display: none; }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button:hover, .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button:hover { color: var(--h3-text); border-color: var(--h3-disclosure-border); }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button[aria-selected="true"], .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button[aria-selected="true"] { color: var(--h3-text); border-color: var(--h3-accent); background: color-mix(in srgb, var(--h3-accent) 7%, var(--h3-surface)); box-shadow: inset 0 -3px var(--h3-accent); }
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button[aria-selected="true"]::before { border-color: var(--h3-accent); background: var(--h3-accent); color: var(--h3-surface); }
/* Steps before the open one read as visited. */
.h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button:has(~ button[aria-selected="true"])::before { content: "✓"; background: color-mix(in srgb, var(--h3-accent) 14%, var(--h3-surface)); border-color: color-mix(in srgb, var(--h3-accent) 40%, var(--h3-border)); }
.h3-workspace .h3-song-steps > [role="tabpanel"] { border: 0; padding: 0; background: transparent; }
.h3-workspace #h3-fine-tune { gap: 12px; margin-top: 20px; padding: 16px; border: 1px solid var(--h3-border); border-radius: 16px; background: var(--h3-surface); box-shadow: 0 4px 18px #122e2106; scroll-margin-top: 16px; }
.h3-workspace .h3-settings-tabs { scroll-margin-top: 16px; }
.h3-workspace .h3-settings-tabs > .tab-wrapper { margin-bottom: 12px; }
.h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] { grid-template-columns: repeat(auto-fill, minmax(168px, 1fr)); }
.h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button { min-height: 48px; }
.h3-workspace .h3-settings-tabs > [role="tabpanel"] { border: 1px solid var(--h3-border); border-radius: 12px; padding: 16px; background: var(--h3-surface); }
.h3-workspace .h3-settings-tab > .column { gap: 12px; }
/* A tab whose settings differ from the recipe: the count comes from the Next run card. */
.h3-workspace .h3-settings-tabs .h3-tab-changes { flex-shrink: 0; min-width: 18px; margin-left: auto; padding: 0 6px; border-radius: 999px; background: #fbf1dc; color: #7a4f00; font-size: 11px; font-weight: 650; line-height: 18px; text-align: center; }
.dark .h3-workspace .h3-settings-tabs .h3-tab-changes { background: #4a3a14; color: #fde7b0; }
.h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button:has(.h3-tab-changes) { gap: 8px; }
/* Recipes as cards; each card's line says what the recipe is for. */
.h3-workspace .h3-recipe-cards .wrap { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.h3-workspace .h3-recipe-cards .wrap > label { display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-start !important; gap: 2px 8px; min-height: 64px; text-align: left !important; margin: 0; padding: 10px 12px; border: 1.5px solid var(--h3-border); border-radius: 10px; background: var(--h3-surface); font-weight: 600; }
.h3-workspace .h3-recipe-cards .wrap > label:has(input:checked) { border-color: var(--h3-accent); background: color-mix(in srgb, var(--h3-accent) 7%, var(--h3-surface)); }
.h3-workspace .h3-recipe-cards .wrap > label::after { flex-basis: 100%; padding-left: 24px; color: var(--h3-muted); font-size: 12px; font-weight: 400; }
.h3-workspace .h3-recipe-cards .wrap > label[data-testid="Singularity-radio-label"]::after { content: "Fine-tuned checkpoint" / ""; }
.h3-workspace .h3-recipe-cards .wrap > label[data-testid="10Eros-radio-label"]::after { content: "Built-in 8-step Turbo" / ""; }
.h3-workspace .h3-recipe-cards .wrap > label[data-testid="Quality-radio-label"]::after { content: "Final renders" / ""; }
.h3-workspace .h3-recipe-cards .wrap > label[data-testid="Balanced-radio-label"]::after { content: "Detail and speed" / ""; }
.h3-workspace .h3-recipe-cards .wrap > label[data-testid="Fast-radio-label"]::after { content: "Quick drafts" / ""; }
.h3-workspace .h3-song-card-heading h3 { margin: 0; font-size: 17px; font-weight: 600; line-height: 1.24; letter-spacing: -.02em; text-wrap: balance; }
.h3-workspace .h3-song-card-heading p { margin: 4px 0 0; font-size: 13px; line-height: var(--leading-body, 1.58); color: var(--h3-muted); max-width: var(--measure-prose, 62ch); text-wrap: pretty; }
.h3-workspace .h3-song-stage button.h3-song-nav, .h3-workspace .h3-song-stage .h3-primary-action { min-height: 44px; border-radius: 10px; }
.h3-workspace .h3-song-stage button.h3-song-skip { border-color: transparent; background: transparent; color: var(--h3-accent); }
.h3-workspace .h3-song-stage button.h3-song-skip:hover { background: var(--h3-muted-surface); }
.h3-workspace .h3-song-studio { gap: 16px; align-items: flex-start; flex-wrap: wrap; }
.h3-workspace .h3-song-col { min-width: 0; gap: 12px; padding: 16px; border: 1px solid var(--h3-border); border-radius: 16px; background: var(--h3-surface); scroll-margin-top: 16px; }
.h3-workspace .h3-song-takes { border-top: 3px solid var(--h3-accent); }
.h3-workspace .h3-song-col .h3-primary-action { min-height: 44px; border-radius: 10px; }
.h3-workspace .h3-song-takes .h3-action-dock { border: 0; padding: 0; background: transparent; }
.h3-workspace .h3-song-takes .h3-generation-buttons > button { border-radius: 10px; }
/* The brief column is narrow, so its three choices stack. */
.h3-workspace .h3-song-brief .h3-song-choices > .form > .block { flex: 1 1 100% !important; min-width: 0 !important; }
.h3-workspace .h3-song-step-nav { gap: 8px; margin-top: 4px; padding-top: 12px; border-top: 1px solid var(--h3-border); }
.h3-workspace .h3-song-step-nav > button { flex: 1 1 0 !important; min-width: 0 !important; }
.h3-workspace .h3-song-hint p { margin: 0; font-size: 12px; color: var(--h3-muted); }
.h3-workspace .h3-song-writer-status textarea { font-size: 13px; color: var(--h3-muted); }
.h3-workspace .h3-song-lyrics textarea { font-size: 15px; line-height: 1.7; }
.h3-workspace .h3-song-editor-tabs { min-width: 0; }
.h3-workspace .h3-song-duration-presets { gap: 6px; }
.h3-workspace .h3-song-duration-presets > button { flex: 1 1 50px !important; min-width: 0 !important; border-radius: 8px; }
.h3-workspace .h3-song button.secondary { border: 1px solid var(--h3-border); }
.h3-workspace .h3-song-stage { gap: 12px; border-top: 3px solid var(--h3-accent); }
.h3-workspace .h3-song-stage .h3-action-dock { border: 0; padding: 10px 0 0; background: transparent; }
.h3-workspace .h3-song-stage .h3-generation-buttons > button { border-radius: 10px; }
.h3-workspace .h3-song,.h3-workspace .h3-song > .styler { overflow: clip !important; }
.h3-workspace .h3-song-choices { gap: 8px; flex-wrap: wrap; }
.h3-workspace .h3-song-choices > .block { flex: 1 1 150px !important; }
.h3-workspace .h3-song-quick-fixes, .h3-workspace .h3-song-sections { flex-wrap: wrap; gap: 6px; margin-top: -4px; }
.h3-workspace .h3-song-take-details { margin: 0; font-size: 13px; color: var(--h3-muted); }
.h3-workspace .h3-song-take-details strong { color: var(--h3-text); }
.h3-workspace .h3-song-take-actions { flex-wrap: wrap; gap: 6px; }
.h3-workspace .h3-song-take-actions > button { flex: 1 1 140px !important; border-radius: 8px; }
.h3-workspace .h3-song-quick-fixes > button, .h3-workspace .h3-song-sections > button { flex: 0 1 auto !important; border-radius: 999px; padding: 4px 12px; font-size: 12px; }
.h3-workspace .h3-song-check { border: 1px solid var(--h3-border); border-radius: 10px; padding: 10px 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-song-check-caption { margin: 0 0 8px; font-size: 13px; font-weight: 600; color: var(--h3-text); }
.h3-workspace .h3-song-check-caption span { font-weight: 400; color: var(--h3-muted); }
.h3-workspace .h3-song-timeline { display: flex; gap: 2px; min-height: 26px; border-radius: 6px; overflow: hidden; }
.h3-workspace .h3-song-chip { flex: 1 1 0; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; padding: 5px 4px; font-size: 11px; line-height: 16px; text-align: center; color: var(--h3-text); background: color-mix(in srgb, var(--h3-accent) 18%, var(--h3-surface)); }
.h3-workspace .h3-song-chip-edge { background: color-mix(in srgb, var(--h3-accent) 8%, var(--h3-surface)); }
.h3-workspace .h3-song-chip-lift { background: color-mix(in srgb, var(--h3-accent) 32%, var(--h3-surface)); }
.h3-workspace .h3-song-chip-hook { background: color-mix(in srgb, var(--h3-accent) 55%, var(--h3-surface)); font-weight: 600; }
.h3-workspace .h3-song-chip-contrast { background: color-mix(in srgb, var(--h3-accent) 26%, var(--h3-muted-surface)); font-style: italic; }
.h3-workspace .h3-song-chip-inst { background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--h3-accent) 14%, var(--h3-surface)) 0 6px, var(--h3-surface) 6px 10px); }
.h3-workspace .h3-song-chip-spare { background: transparent; border: 1px dashed var(--h3-border); }
.h3-workspace .h3-song-check ul { margin: 8px 0 0; padding-left: 18px; font-size: 13px; color: var(--h3-text); }
.h3-workspace .h3-song-check li { margin: 3px 0; }
.h3-workspace .h3-song-check li.h3-song-check-warn::marker { content: "! "; color: #b4541a; font-weight: 700; }
.h3-workspace .h3-song-check li.h3-song-check-tip::marker { content: "› "; color: var(--h3-accent); }
.h3-workspace .h3-song-check li.h3-song-check-ok::marker { content: "✓ "; color: var(--h3-accent); }
@media (min-width: 768px) {
  .h3-workspace .h3-song-stage { position: sticky; top: 12px; }
}
@media (max-width: 767px) {
  .h3-workspace .h3-song .h3-generation-buttons { flex-wrap: wrap; }
  .h3-workspace .h3-song .h3-generation-buttons > button { flex: 1 1 100%; min-width: 0; white-space: normal; }
  .h3-workspace .h3-song-badge { display: none; }
  .h3-workspace .h3-song-intro { padding: 8px 0 16px; }
  .h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] { gap: 4px; }
  .h3-workspace #h3-fine-tune { padding: 12px; }
  .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .h3-workspace .h3-settings-tabs > .tab-wrapper > [role="tablist"] > button { min-height: 44px; padding: 6px 10px; font-size: 13px; white-space: normal; }
  .h3-workspace .h3-settings-tabs > [role="tabpanel"] { padding: 10px; }
  .h3-workspace .h3-song-steps > .tab-wrapper > [role="tablist"] > button { flex-direction: column; justify-content: center; gap: 4px; min-height: 64px; padding: 6px 2px; font-size: 11px; line-height: 1.2; text-align: center; white-space: normal; }
}
/* The dub result player: picture with captions, transport, voice/music/subtitle switches, synced lines. */
.h3-workspace .h3-dub-player { display: flex; flex-direction: column; gap: 10px; }
.h3-workspace .h3-dub-player-screen { position: relative; overflow: hidden; border-radius: 12px; background: #111b18; }
.h3-workspace .h3-dub-player-screen video { display: block; width: 100%; max-height: 420px; cursor: pointer; }
.h3-workspace .h3-dub-player-poster { display: grid; place-items: center; min-height: 120px; color: #a9bdb3; font-size: 13px; letter-spacing: .08em; text-transform: uppercase; }
.h3-workspace .h3-dub-player-caption { position: absolute; left: 4%; right: 4%; bottom: 6%; display: flex; flex-direction: column; align-items: center; gap: 4px; pointer-events: none; text-align: center; }
.h3-workspace .h3-dub-player-caption > span { max-width: 100%; padding: 2px 8px; border-radius: 6px; background: rgba(0, 0, 0, .62); color: #ffffff; font-size: 15px; line-height: 1.4; white-space: pre-line; }
.h3-workspace .h3-dub-player-caption > span:empty { display: none; }
.h3-workspace .h3-dub-player-caption [data-caption-source] { color: #d7e3de; font-size: 13px; }
/* A Sound Stage result's illustrated video: the same captioned screen, with native controls (bottom bar
   stays clear of the captions) and a subtitles switch with the download beside it. */
.h3-workspace .h3-stage-video .h3-dub-player-caption { bottom: 14%; }
.h3-workspace .h3-stage-video-options { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px 16px; margin-top: 8px; font-size: 13px; }
.h3-workspace .h3-stage-video-options label { display: inline-flex; align-items: center; gap: 6px; min-height: 32px; }
.h3-workspace .h3-dub-player-transport { display: flex; align-items: center; gap: 10px; }
.h3-workspace .h3-dub-player-transport button { min-width: 72px; min-height: 40px; border: 0; border-radius: 10px; background: var(--h3-accent); color: var(--h3-surface); font-weight: 600; cursor: pointer; }
.h3-workspace .h3-dub-player-transport input { flex: 1; min-width: 0; accent-color: var(--h3-accent); }
.h3-workspace .h3-dub-player-time { color: var(--h3-muted); font-size: 12px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.h3-workspace .h3-dub-player-options { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px; font-size: 13px; }
.h3-workspace .h3-dub-player-options fieldset { display: flex; flex-wrap: wrap; gap: 4px 12px; margin: 0; padding: 0; border: 0; }
.h3-workspace .h3-dub-player-options legend { float: left; margin-right: 8px; color: var(--h3-muted); }
.h3-workspace .h3-dub-player-options label { display: inline-flex; align-items: center; gap: 6px; min-height: 32px; cursor: pointer; }
.h3-workspace .h3-dub-player-options input { accent-color: var(--h3-accent); }
.h3-workspace .h3-dub-player-check span { color: var(--h3-muted); }
.h3-workspace .h3-dub-player-select select { min-height: 32px; padding: 2px 8px; border: 1px solid var(--h3-border); border-radius: 8px; background: var(--h3-surface); color: var(--h3-text); }
.h3-workspace .h3-dub-player-note { margin: 0; color: var(--h3-muted); font-size: 12px; }
.h3-workspace .h3-dub-player-note:empty { display: none; }
.h3-workspace .h3-dub-take-warning { display: block; margin: 6px 0; padding: 8px 10px; border-left: 3px solid #dc2626; background: color-mix(in srgb, #dc2626 10%, var(--h3-surface)); color: var(--h3-text); font-size: 13px; }
.h3-workspace .h3-dub-player-cues { max-height: min(320px, 40vh); overflow-y: auto; margin: 0; padding: 6px; list-style: none; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-dub-player-cues li { display: flex; gap: 10px; padding: 6px 10px; border-radius: 8px; cursor: pointer; color: var(--h3-muted); font-size: 14px; line-height: 1.45; }
.h3-workspace .h3-dub-player-cues li:hover { background: var(--h3-surface); }
.h3-workspace .h3-dub-player-cues li.past { opacity: .7; }
.h3-workspace .h3-dub-player-cues li.active { color: var(--h3-text); background: var(--h3-surface); box-shadow: inset 3px 0 var(--h3-accent); }
.h3-workspace .h3-dub-cue-time { flex: none; padding-top: 1px; font-size: 12px; font-variant-numeric: tabular-nums; }
.h3-workspace .h3-dub-cue-speaker { flex: none; max-width: 25%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--h3-accent); font-size: 12px; font-weight: 650; padding-top: 1px; }
.h3-workspace .h3-dub-cue-text { display: flex; flex-direction: column; min-width: 0; }
.h3-workspace .h3-dub-cue-source { font-size: 12px; opacity: .8; }
/* Soundstage results in Media: name colors after VS Code's Light+ and Dark+ themes, shared by the
   timeline, subtitles and stage. */
.h3-workspace .h3-soundstage-subtitles {
  --h3-hl-text: #1f2328; --h3-hl-punct: #800000; --h3-hl-cue: #008000; --h3-hl-pause: #098658;
  --h3-hl-keyword: #af00db; --h3-hl-tag: #800000; --h3-hl-effect: #267f99; --h3-hl-attr: #e50000;
  --h3-hl-value: #0000ff; --h3-hl-sound: #795e26; --h3-hl-sequence: #b35c00; --h3-hl-narrator: #5b6b80;
  /* Character names: none is a tag color, and each sits on a faint tint of itself. */
  --h3-hl-name0: #c92a2a; --h3-hl-name1: #1864ab; --h3-hl-name2: #2b8a3e; --h3-hl-name3: #6741d9;
  --h3-hl-name4: #d9480f; --h3-hl-name5: #9c36b5; --h3-hl-name6: #c2255c; --h3-hl-name7: #a07800;
}
.dark .h3-workspace .h3-soundstage-subtitles {
  --h3-hl-text: #d4d4d4; --h3-hl-punct: #808080; --h3-hl-cue: #6a9955; --h3-hl-pause: #b5cea8;
  --h3-hl-keyword: #c586c0; --h3-hl-tag: #569cd6; --h3-hl-effect: #4ec9b0; --h3-hl-attr: #9cdcfe;
  --h3-hl-value: #ce9178; --h3-hl-sound: #dcdcaa; --h3-hl-sequence: #d7ba7d; --h3-hl-narrator: #94a3b8;
  --h3-hl-name0: #ff8787; --h3-hl-name1: #74c0fc; --h3-hl-name2: #a9e34b; --h3-hl-name3: #b197fc;
  --h3-hl-name4: #ffa94d; --h3-hl-name5: #da77f2; --h3-hl-name6: #f783ac; --h3-hl-name7: #ffd43b;
}
.h3-workspace .h3-soundstage-subtitles ol { position: relative; max-height: min(360px, 45vh); overflow-y: auto; margin: 0; padding: 6px; list-style: none; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-soundstage-subtitles li { display: flex; gap: 10px; margin: 0; padding: 6px 10px; border-radius: 8px; cursor: pointer; color: var(--h3-muted); font-size: 14px; line-height: 1.5; transition: background 160ms ease, color 160ms ease; }
.h3-workspace .h3-soundstage-subtitles li:hover { background: var(--h3-surface); }
.h3-workspace .h3-soundstage-subtitles li.past { opacity: .7; }
.h3-workspace .h3-soundstage-subtitles li.active { color: var(--h3-text); background: var(--h3-surface); box-shadow: inset 3px 0 var(--h3-accent); }
.h3-workspace .h3-subtitle-speaker { flex: 0 0 auto; max-width: 30%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--h3-accent); font-size: 12px; font-weight: 650; padding-top: 2px; }
.h3-workspace .h3-subtitle-text { min-width: 0; }
/* Word-by-word subtitles: a lit line dims what is still to come and marks the word being said. */
.h3-workspace .h3-word { border-radius: 3px; transition: color 90ms ease, background 90ms ease; }
.h3-workspace li.active .h3-word:not(.spoken) { color: var(--h3-muted); }
.h3-workspace .h3-word.current { color: var(--h3-accent); background: color-mix(in srgb, var(--h3-accent) 16%, transparent); }
.h3-workspace .h3-dub-player-caption .h3-word:not(.spoken) { color: rgba(255, 255, 255, .6); }
.h3-workspace .h3-dub-player-caption .h3-word.current { color: #ffd76a; background: none; }
/* Speaker tones: the narrator's and the eight character colors of the script box. */
.h3-workspace .h3-soundstage-tone-narrator { --h3-tone: var(--h3-hl-narrator); }
.h3-workspace .h3-soundstage-tone-none { --h3-tone: var(--h3-muted); }
.h3-workspace .h3-soundstage-tone-0 { --h3-tone: var(--h3-hl-name0); }
.h3-workspace .h3-soundstage-tone-1 { --h3-tone: var(--h3-hl-name1); }
.h3-workspace .h3-soundstage-tone-2 { --h3-tone: var(--h3-hl-name2); }
.h3-workspace .h3-soundstage-tone-3 { --h3-tone: var(--h3-hl-name3); }
.h3-workspace .h3-soundstage-tone-4 { --h3-tone: var(--h3-hl-name4); }
.h3-workspace .h3-soundstage-tone-5 { --h3-tone: var(--h3-hl-name5); }
.h3-workspace .h3-soundstage-tone-6 { --h3-tone: var(--h3-hl-name6); }
.h3-workspace .h3-soundstage-tone-7 { --h3-tone: var(--h3-hl-name7); }
.h3-workspace .h3-soundstage-subtitles .h3-subtitle-speaker { color: var(--h3-tone, var(--h3-accent)); }
/* Cast grid: one card per shown speaker; only the picked speaker's slot shows below. */
/* The result's voices and sounds on lanes, one row per clip playing at the same time;
   clicking a segment seeks, the playhead follows the player. */
.h3-workspace .h3-soundstage-timeline { display: flex; margin-bottom: 8px; border: 1px solid var(--h3-border); border-radius: 10px; background: var(--h3-muted-surface); overflow: hidden; }
.h3-workspace .h3-soundstage-lane-names { display: flex; flex: 0 0 auto; flex-direction: column; border-right: 1px solid var(--h3-border); }
.h3-workspace :is(.h3-soundstage-lane-names > span, .h3-soundstage-lane) { box-sizing: border-box; height: calc(var(--rows) * 24px + 8px); }
.h3-workspace :is(.h3-soundstage-lane-names > span + span, .h3-soundstage-lane + .h3-soundstage-lane) { border-top: 1px dashed var(--h3-border); }
.h3-workspace .h3-soundstage-lane-names > span { display: flex; align-items: center; padding: 0 10px; color: var(--h3-muted); font-size: 11px; font-weight: 650; }
.h3-workspace .h3-soundstage-lanes { position: relative; flex: 1 1 auto; min-width: 0; }
.h3-workspace .h3-soundstage-lane { position: relative; }
.h3-workspace .h3-soundstage-segment {
  position: absolute; top: calc(4px + var(--row, 0) * 24px); height: 20px; min-width: 3px; padding: 0; border: 0; border-radius: 4px; cursor: pointer;
  background: color-mix(in srgb, var(--h3-tone) 28%, var(--h3-surface)); box-shadow: inset 0 -3px var(--h3-tone);
}
.h3-workspace .h3-soundstage-segment:is(:hover, .active) { background: color-mix(in srgb, var(--h3-tone) 55%, var(--h3-surface)); }
.h3-workspace .h3-soundstage-segment.active { outline: 2px solid var(--h3-text); outline-offset: -2px; }
.h3-workspace .h3-soundstage-segment:focus-visible { z-index: 1; outline: 2px solid var(--h3-focus); outline-offset: 1px; }
.h3-workspace .h3-soundstage-sound { display: flex; align-items: center; padding: 0 6px; color: var(--h3-text); font-size: 11px; text-align: left; }
.h3-workspace .h3-soundstage-sound > span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.h3-workspace .h3-soundstage-tone-bed { --h3-tone: var(--h3-hl-effect); }
.h3-workspace .h3-soundstage-tone-cue { --h3-tone: var(--h3-hl-sound); }
.h3-workspace .h3-soundstage-playhead { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--h3-text); pointer-events: none; }
.h3-workspace .h3-soundstage-playhead[hidden] { display: none; }
/* The stage: each voice where the mix places it, left to right. */
.h3-workspace .h3-soundstage-stage-map { position: relative; margin-top: 10px; padding: 10px 56px 24px; border: 1px solid var(--h3-border); border-radius: 12px; background: var(--h3-muted-surface); }
.h3-workspace .h3-soundstage-stage-label { position: absolute; top: 10px; left: 12px; color: var(--h3-muted); font-size: 12px; font-weight: 650; }
.h3-workspace .h3-soundstage-stage-field { position: relative; height: 58px; border-bottom: 1px solid var(--h3-border); }
.h3-workspace .h3-soundstage-stage-voice {
  position: absolute; top: 2px; max-width: 40%; transform: translateX(-50%); padding: 2px 10px; border-radius: 999px; overflow: hidden;
  background: var(--h3-tone); color: var(--h3-surface); font-size: 12px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap;
}
.h3-workspace .h3-soundstage-stage-voice[data-row="1"] { top: 28px; }
.h3-workspace .h3-soundstage-stage-side { position: absolute; bottom: -20px; transform: translateX(-50%); color: var(--h3-muted); font-size: 11px; }
.h3-workspace .h3-soundstage-stage-side:nth-last-child(3) { left: 0; }
.h3-workspace .h3-soundstage-stage-side:nth-last-child(2) { left: 50%; }
.h3-workspace .h3-soundstage-stage-side:nth-last-child(1) { left: 100%; }
/* Narrower windows stack the bar's parts; each row scrolls sideways instead of wrapping. */
@media (max-width: 1480px) {
  div.h3-workspace.column:where(:has(#h3-main-tabs [data-tab-id="models"])) { grid-template-columns: auto minmax(0, 1fr) auto auto; }
  .h3-workspace:where(:has(#h3-main-tabs [data-tab-id="models"]))::before { grid-row: 1 / span 2; }
  .h3-workspace:where(:has(#h3-main-tabs [data-tab-id="models"])) #h3-main-tabs > .tab-wrapper { grid-column: 2; overflow-x: auto; }
  .h3-workspace:where(:has(#h3-main-tabs [data-tab-id="models"])) .h3-workspace-header > .h3-header-status { grid-column: 3; }
  .h3-workspace:where(:has(#h3-main-tabs [data-tab-id="models"])) .h3-workspace-header > .h3-theme-switch { grid-column: 4; }
  .h3-workspace:where(:has(#h3-main-tabs [data-tab-id="models"])) .h3-workspace-header > .h3-task-picker { grid-row: 2; grid-column: 1 / -1; margin: 0 0 4px; min-height: 48px; overflow-x: auto; }
}
@media (max-width: 1380px) {
  div.h3-workspace.column { grid-template-columns: auto minmax(0, 1fr) auto auto; }
  .h3-workspace::before { grid-row: 1 / span 2; }
  .h3-workspace #h3-main-tabs > .tab-wrapper { grid-column: 2; overflow-x: auto; }
  .h3-workspace .h3-workspace-header > .h3-header-status { grid-column: 3; }
  .h3-workspace .h3-workspace-header > .h3-theme-switch { grid-column: 4; }
  .h3-workspace .h3-workspace-header > .h3-task-picker { grid-row: 2; grid-column: 1 / -1; margin: 0 0 4px; min-height: 48px; overflow-x: auto; }
}
@media (max-width: 767px) {
  div.h3-workspace.column { grid-template-columns: minmax(0, 1fr) auto auto; column-gap: 10px; }
  .h3-workspace::before { grid-row: 1 / span 3; margin: -12px -6px 4px; }
  .h3-workspace .h3-workspace-header > *, .h3-workspace #h3-main-tabs > .tab-wrapper { margin: 0; min-height: 44px; }
  .h3-workspace .h3-workspace-header > .block:has(.h3-hero) { grid-row: 1; grid-column: 1; margin-top: -12px; min-height: 56px; }
  .h3-workspace .h3-workspace-header > .h3-header-status { grid-row: 1; grid-column: 2; margin-top: -12px; min-height: 56px; max-width: 150px; font-size: 11px; }
  .h3-workspace .h3-workspace-header > .h3-theme-switch { grid-row: 1; grid-column: 3; margin-top: -12px; min-height: 56px; }
  .h3-workspace .h3-header-status p { white-space: normal; text-align: right; }
  .h3-workspace #h3-main-tabs > .tab-wrapper { grid-row: 2; grid-column: 1 / -1; }
  .h3-workspace #h3-main-tabs > .tab-wrapper::before { display: none; }
  .h3-workspace .h3-workspace-header > .h3-task-picker { grid-row: 3; grid-column: 1 / -1; margin: 0; min-height: 44px; }
}
.h3-workspace .h3-mobile-nav { display: none; }
.h3-workspace .h3-mobile-nav a { border-radius: 8px; text-decoration: none; }
@media (max-width: 767px) {
  .h3-workspace { padding: 12px 6px 24px; }
  .h3-workspace :is(.h3-composer, .h3-engine-view) { padding: 12px; }
  .h3-workspace .h3-generator-shell { flex-direction: column; }
  .h3-workspace .h3-composer, .h3-workspace .h3-preview-panel { width: 100%; min-width: 0 !important; }
}
@media (max-width: 767px) {
  .h3-workspace .h3-mobile-nav-container { display: block; }
  .h3-workspace .h3-mobile-nav { display: flex; gap: 8px; }
  .h3-workspace .h3-mode-row { flex-direction: column; }
  .h3-workspace .h3-preview-panel { padding: 8px; }
  .h3-workspace .h3-gallery-workspace { flex-direction: column; }
  .h3-workspace .h3-gallery-workspace > .column { width: 100%; min-width: 0 !important; }
  .h3-workspace .h3-setup-metrics { grid-template-columns: 1fr; }
}
.h3-workspace .h3-setup-card [role="alert"] { margin: 0; color: #7a4f00; }
.dark .h3-workspace .h3-setup-card [role="alert"] { color: #fcd34d; }
/* Remake: the page runs in this frame, and the bridge beside it stays out of sight. */
.h3-video-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 860px; border: 0; }
.h3-remake-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 860px; border: 0; }
.h3-remake-bridge { display: none !important; }
/* Thumbnails stand in for a file input's list of names. */
.h3-input-files .file-preview-holder { display: none !important; }
.h3-input-files { min-height: 48px; }
.h3-input-thumbnails, .h3-input-thumbnails .grid-wrap, .h3-input-thumbnails .grid-container { height: auto !important; min-height: 0 !important; max-height: none !important; }
.h3-input-thumbnails .grid-wrap { padding-top: 28px; }
/* Each caption is the name a prompt uses, so keep it whole on a small tile. */
.h3-tagged-thumbnails .thumbnail-item { position: relative; }
.h3-tagged-thumbnails .thumbnail-item::after { content: "×"; position: absolute; top: 4px; right: 4px; width: 22px; height: 22px; border-radius: 50%; background: rgba(0, 0, 0, .65); color: #fff; font-size: 16px; line-height: 22px; text-align: center; }
.h3-input-thumbnails .caption-label { max-width: calc(100% - 8px); overflow: visible; white-space: normal; overflow-wrap: anywhere; text-align: center; }
/* Storyboard: the page runs in this frame. */
.h3-dubbing-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 680px; border: 0; border-radius: 8px; }
.h3-soundstage-frame { display: block; width: 100%; height: calc(100vh - 118px); min-height: 640px; border: 0; border-radius: 8px; }
.h3-podcast-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 640px; border: 0; border-radius: 8px; }
.h3-avatar-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 640px; border: 0; border-radius: 8px; }
.h3-storyboard-frame { display: block; width: 100%; height: calc(100vh - 96px); min-height: 860px; border: 0; border-radius: 8px; }
@media (prefers-reduced-motion: reduce) {
  .h3-workspace *, .h3-workspace *::before, .h3-workspace *::after { scroll-behavior: auto !important; transition: none !important; animation: none !important; }
}
""" + PLAYER_FULLSCREEN_CSS
