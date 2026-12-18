import {readPref, writePref} from "./layout.js";

export function exportStats(clock, elapsed, rendered) {
  const speed = elapsed > 0 ? rendered / elapsed : 0;
  const rate = speed > 0 ? " · " + (speed < 0.05 ? "<0.1" : speed.toFixed(1)) + "×" : "";
  return clock(elapsed) + rate;
}

const PREF = "h3-soundstage-mp4";
const presets = {
  720: {high: 8, maximum: 16},
  1080: {high: 18, maximum: 32},
  1440: {high: 32, maximum: 55},
  2160: {high: 60, maximum: 100},
};
const sizes = Object.keys(presets).map(Number);
const rates = [24, 30, 60];
const qualities = {compact: "Compact", high: "High", maximum: "Maximum", custom: "Custom"};
const defaults = {height: 1080, fps: 24, quality: "high", mbps: 20};

function valid(settings) {
  return sizes.includes(settings?.height) && rates.includes(settings.fps)
    && Object.hasOwn(qualities, settings.quality)
    && (settings.quality !== "custom" || (Number.isInteger(settings.mbps) && settings.mbps >= 1 && settings.mbps <= 100));
}

function preferences() {
  try {
    const saved = JSON.parse(readPref(PREF));
    if (valid(saved)) return saved;
  } catch { /* Use defaults for an unreadable preference. */ }
  return defaults;
}

// Keep the programmatic default compatible with existing project exports.
// The player passes explicit browser settings, independent of Save to Media.
export function exportConfig(video, settings) {
  const choice = settings ?? {...defaults, height: video.export_resolution === "1080p" ? 1080 : 720, quality: "compact"};
  if (!valid(choice)) throw new Error("Choose a valid MP4 resolution, frame rate and bitrate.");
  const {height: short, fps, quality, mbps} = choice;
  const long = short * 16 / 9;
  const [width, height] = video.stills.orientation === "portrait" ? [short, long] : [long, short];
  const pixels = width * height;
  const factor = fps === 60 ? 1.5 : fps === 30 ? 1.1 : 1;
  const target = quality === "compact" ? pixels * 5 : (quality === "custom" ? mbps : presets[short][quality]) * 1e6;
  const bitrate = quality === "custom" ? target : Math.min(100e6, Math.round(target * factor));
  const audioBitrate = quality === "compact" ? 160000 : 256000;
  // Baseline avoids reordered frames. Select the AVC level for both the
  // macroblock rate and target bitrate, including 4K at 60 fps.
  const level = short === 2160 && fps === 60 ? "34"
    : short === 2160 || (short === 1440 && fps === 60) ? "33"
    : short === 1440 || bitrate > 50e6 ? "32"
    : short === 1080 && fps === 60 ? "2a" : bitrate > 20e6 ? "29" : "28";
  return {width, height, fps, bitrate, audioBitrate, codec: "avc1.4200" + level,
    latencyMode: quality === "compact" ? "realtime" : "quality"};
}

export function exportDropdown(h, project, start) {
  const saved = preferences();
  const trigger = h("button", {type: "button", class: "btn btn-small", id: "browser-export",
    popovertarget: "mp4-options", "aria-haspopup": "dialog", title: "Choose browser export settings"},
    "Export MP4", h("span", {"aria-hidden": "true"}, "▾"));
  const select = (name, values, label) => h("select", {name},
    values.map(value => h("option", {value: String(value), selected: saved[name] === value}, label(value))));
  const resolution = select("height", sizes, n => n === 2160 ? "4K · 2160p" : n + "p");
  const rate = select("fps", rates, n => n + " fps");
  const quality = select("quality", Object.keys(qualities), key => qualities[key]);
  const bitrate = h("input", {type: "number", name: "mbps", min: 1, max: 100, step: 1, required: true, value: saved.mbps});
  const field = (name, control) => h("label", {}, name, control);
  const custom = field("Video Mbps", bitrate);
  const estimate = h("output", {class: "num", "aria-live": "polite",
    title: "Size at the target bitrate. Still scenes may use much less space."});
  const detail = h("p", {class: "small muted"});
  const submit = h("button", {type: "submit", class: "btn btn-primary btn-small"}, "Start export");
  function choice() {
    return {height: Number(resolution.value), fps: Number(rate.value), quality: quality.value,
      mbps: bitrate.disabled ? saved.mbps : Number(bitrate.value)};
  }
  function position() {
    const rect = trigger.getBoundingClientRect();
    const {offsetWidth: w, offsetHeight: height} = panel;
    const y = rect.bottom + 6 + height <= innerHeight || rect.top < height + 6 ? rect.bottom + 6 : rect.top - height - 6;
    panel.style.left = Math.max(8, Math.min(rect.right - w, innerWidth - w - 8)) + "px";
    panel.style.top = Math.max(8, Math.min(y, innerHeight - height - 8)) + "px";
  }
  function update() {
    custom.hidden = bitrate.disabled = quality.value !== "custom";
    const settings = choice();
    submit.disabled = !valid(settings);
    if (submit.disabled) {
      estimate.textContent = "Enter a whole number from 1 to 100 Mbps.";
      detail.textContent = "";
    } else {
      const config = exportConfig(project.video, settings);
      const {width, height, bitrate: videoRate, audioBitrate} = config;
      const mb = (videoRate + audioBitrate) * (project.result.duration || 0) / 8e6;
      const size = mb >= 1000 ? (mb / 1000).toFixed(1) + " GB" : Math.max(1, Math.round(mb)) + " MB";
      estimate.textContent = `${width} × ${height} · ${+(videoRate / 1e6).toFixed(1)} Mbps`;
      detail.textContent = mb >= 1000 ? "Large exports can exceed browser memory. Try a lower bitrate."
        : "H.264 + AAC" + (mb ? " · " + size + " at target bitrate" : " · WebGPU");
    }
    position();
  }
  const panel = h("form", {id: "mp4-options", class: "mp4-options", popover: "auto", role: "dialog",
    "aria-label": "MP4 export settings", oninput: update,
    ontoggle: event => { if (event.newState === "open") update(); },
    onsubmit: event => {
      event.preventDefault();
      const settings = choice();
      if (!valid(settings)) return;
      writePref(PREF, JSON.stringify(settings));
      panel.hidePopover();
      start(settings);
    }},
    h("div", {class: "mp4-heading"}, h("strong", {}, "Export MP4"),
      h("button", {type: "button", "aria-label": "Close export settings", popovertarget: "mp4-options",
        popovertargetaction: "hide"}, "×")),
    h("div", {class: "mp4-fields"}, field("Resolution", resolution), field("Frame rate", rate)),
    field("Quality", quality), custom, h("div", {class: "mp4-summary"}, estimate, detail), submit);
  return h("div", {id: "browser-export-control"}, trigger, panel);
}
