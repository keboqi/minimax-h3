import {exportConfig} from "./export_settings.js";
import {fetchMix} from "./mix_audio.js";
import {Muxer, ArrayBufferTarget} from "./mp4-muxer.js";
import {activeSpeech, stageLayers, stageTimeline, stageFrame, showStageStills, paintStage} from "./stage.js";
import {createCaptionPass, createStillPass} from "./export_gpu.js";
import {requireExportGPU} from "./effects_webgpu.js";
import {needsStageEffects, clearEffectPreview, preloadEffectDepths, preloadEffectMasks, preloadEffectNormals, preloadRegionMasks} from "./effects.js";

const SAMPLE_RATE = 48000;

export function frameSize(video) {
  const {width, height} = exportConfig(video);
  return [width, height];
}

// Let app.css and the browser lay out the caption, including CJK line breaks.
// Cache the glyph runs for the whole line. Only the word colors change per frame.
function layoutCaption(host, caption, line) {
  const speaker = document.createElement("strong");
  speaker.textContent = line.speaker + ": ";
  const words = line.words ? [{text: line.words.lead}, ...line.words.items] : [{text: line.text}];
  caption.replaceChildren(speaker, ...words.map(word => {
    const span = document.createElement("span");
    span.className = "word";
    span.textContent = word.text;
    return span;
  }));
  const base = host.getBoundingClientRect(), box = caption.getBoundingClientRect();
  const runs = [], range = document.createRange();
  const segments = new Intl.Segmenter(undefined, {granularity: "grapheme"});
  for (const [i, el] of Array.from(caption.children).entries()) {
    const node = el.firstChild;
    if (!node) continue;
    const font = getComputedStyle(el);
    let run;
    for (const {segment, index} of segments.segment(node.data)) {
      range.setStart(node, index);
      range.setEnd(node, index + segment.length);
      const rect = range.getBoundingClientRect();
      if (!rect.width) continue;
      if (!run || rect.y !== run.top) {
        run = {text: "", word: words[i - 1], top: rect.y, height: rect.height,
          x: rect.x - base.x, y: rect.y - base.y, width: 0,
          font: font.fontWeight + " " + font.fontSize + " " + font.fontFamily};
        runs.push(run);
      }
      run.text += /\s/.test(segment) ? " " : segment;
      run.x = Math.min(run.x, rect.x - base.x);
      run.width = Math.max(run.width, rect.right - base.x - run.x);
    }
  }
  return (ctx, time) => {
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(box.x - base.x, box.y - base.y, box.width, box.height, 8);
    ctx.fillStyle = "rgba(0,0,0,.66)";
    ctx.fill();
    ctx.clip();
    ctx.textBaseline = "middle";
    for (const {word, font, x, y, width, height, text} of runs) {
      const spoken = word?.start <= time;
      if (spoken && time < word.end + 0.08) {
        ctx.fillStyle = "rgba(142,230,207,.25)";
        ctx.beginPath();
        ctx.roundRect(x, y, width, height, 3);
        ctx.fill();
      }
      ctx.font = font;
      ctx.fillStyle = spoken ? "#8ee6cf" : "#fff";
      ctx.fillText(text, x, y + height / 2);
    }
    ctx.restore();
  };
}

// Image decoding and GPU pipeline compilation may outlive a cancelled job.
async function abortable(promise, signal) {
  signal.throwIfAborted();
  let cancel;
  const aborted = new Promise((_, reject) => {
    cancel = () => reject(signal.reason);
    signal.addEventListener("abort", cancel, {once: true});
  });
  try { return await Promise.race([promise, aborted]); }
  finally { signal.removeEventListener("abort", cancel); }
}

function waitForCapacity(encoder, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const done = () => {
      clearTimeout(timer);
      encoder.removeEventListener("dequeue", done);
      signal.removeEventListener("abort", done);
      if (signal.aborted) reject(signal.reason);
      else resolve();
    };
    const timer = setTimeout(() => {
      reject(new Error("Encoder stalled: " + encoder.constructor.name));
      done();
    }, 10000);
    encoder.addEventListener("dequeue", done, {once: true});
    signal.addEventListener("abort", done, {once: true});
  });
}

function createRenderer({video, result, enabled, interaction, signal}, width, height, gpu) {
  const timeline = stageTimeline(video.stills.shots, result.sounds);
  const layers = {...stageLayers(), exportSize: {width, height}};
  const host = document.createElement("div");
  host.className = "video-stage";
  host.setAttribute("aria-hidden", "true");
  host.style.cssText = `position:fixed;left:-10000px;top:0;width:${width}px;height:${height}px;max-height:none;contain:strict;--caption-scale:${video.subtitle_size / 100}`;
  const caption = document.createElement("p");
  caption.className = "video-caption";
  host.append(...Object.values(layers), caption);
  let captions, stills, cachedFrame;
  document.body.append(host);
  let previous, lastLine, drawCaption, nextWordChange = Infinity;
  async function render(time, timing) {
    gpu.check();
    const frame = stageFrame(timeline, time);
    const {shot, background, fading, index} = frame;
    const line = video.subtitles ? result.lines[activeSpeech(result.lines, time).active] : null;
    const visible = line && line.end + 0.6 > time ? line : null;
    const cacheable = !fading && !shot.depth_url && (!enabled || (!shot.effects?.length && !shot.effect_layers?.length));
    const held = cacheable && previous?.shot === shot && !previous.fading;
    const changed = visible !== lastLine || time >= nextWordChange;
    // A WebGPU swap texture expires on presentation. Retain a VideoFrame for
    // holds so yielding to the encoder cannot turn repeated frames black.
    if (held && !changed && cachedFrame) return new VideoFrame(cachedFrame, timing);
    cachedFrame?.close();
    cachedFrame = null;
    if (changed) {
      nextWordChange = Infinity;
      for (const word of visible?.words?.items || []) {
        if (word.start > time) nextWordChange = Math.min(nextWordChange, word.start);
        if (word.end + 0.08 > time) nextWordChange = Math.min(nextWordChange, word.end + 0.08);
      }
    }

    if (previous?.shot !== shot || previous.background !== background) {
      const assets = showStageStills(layers, frame).map(image => image.decode());
      const shots = fading ? [background, shot] : [shot];
      if (enabled || shot.depth_url || background.depth_url) assets.push(preloadEffectMasks(shots), preloadRegionMasks(shots.flatMap(s => s.regions || [])),
        preloadEffectDepths(shots), preloadEffectNormals(shots));
      if (timeline[index + 1] && previous?.index !== index) {
        new Image().src = timeline[index + 1].url;
      }
      await abortable(Promise.all(assets), signal);
    }
    previous = frame;
    if (visible && !captions) captions = await createCaptionPass(gpu, width, height);
    signal.throwIfAborted();
    let backend;
    paintStage(layers, frame, enabled, value => { backend = value; }, enabled ? interaction : null);
    let surface;
    if (backend === null) {
      stills ??= await createStillPass(gpu, width, height);
      surface = stills.draw(layers, fading);
    } else if (backend === "WebGPU") {
      surface = host.querySelector(".still-effects-gpu");
    }
    if (!surface || surface.width !== width || surface.height !== height) {
      throw new Error("WebGPU export surface unavailable.");
    }
    if (visible !== lastLine) {
      lastLine = visible;
      drawCaption = visible && layoutCaption(host, caption, visible);
    }
    if (visible) captions.draw(surface, changed ? ctx => drawCaption(ctx, time) : null);
    const output = new VideoFrame(surface, timing);
    if (cacheable) cachedFrame = output.clone();
    return output;
  }
  return {render, close() {
    cachedFrame?.close();
    captions?.close();
    stills?.close();
    clearEffectPreview(layers.overlay);
    host.remove();
  }};
}

async function loadAudio(url, signal, status) {
  const bytes = await fetchMix(url, signal, status);
  status?.("Preparing WebGPU…");
  const decoder = new OfflineAudioContext(2, 1, SAMPLE_RATE);
  return decoder.decodeAudioData(bytes);
}

export async function renderMP4(options) {
  const {video, audioUrl, signal, onProgress} = options;
  signal.throwIfAborted();
  if (!globalThis.VideoEncoder || !globalThis.AudioEncoder) {
    throw new Error("WebCodecs requires a supported browser on localhost or HTTPS.");
  }
  const {width, height, bitrate, codec, latencyMode, fps, audioBitrate} = exportConfig(video, options.settings);
  const micros = frame => Math.round(frame * 1e6 / fps);
  const config = {codec, width, height, framerate: fps, bitrate, latencyMode, avc: {format: "avc"}};
  if (!(await VideoEncoder.isConfigSupported(config)).supported) {
    throw new Error(`H.264 at ${width} × ${height}, ${fps} fps is unavailable. Try a lower resolution or frame rate.`);
  }
  const [audio, gpu] = await abortable(Promise.all([
    loadAudio(audioUrl, signal, options.onStatus), requireExportGPU(needsStageEffects(video.stills.shots, options.enabled)), document.fonts.ready,
  ]), signal);
  const channels = audio.numberOfChannels;
  const aac = {codec: "mp4a.40.2", numberOfChannels: channels, sampleRate: SAMPLE_RATE, bitrate: channels === 1 ? 160000 : audioBitrate};
  if (!(await AudioEncoder.isConfigSupported(aac)).supported) {
    aac.bitrate = 160000;
    if (!(await AudioEncoder.isConfigSupported(aac)).supported) throw new Error("AAC encoding unavailable.");
  }
  signal.throwIfAborted();
  const target = new ArrayBufferTarget();
  const mux = new Muxer({target, fastStart: "in-memory", firstTimestampBehavior: "offset",
    video: {codec: "avc", width, height, frameRate: fps},
    audio: {codec: "aac", numberOfChannels: channels, sampleRate: SAMPLE_RATE}});
  let failure;
  const error = e => { failure ??= e; };
  const output = add => (chunk, meta) => {
    try { add.call(mux, chunk, meta); } catch (e) { error(e); }
  };
  const picture = new VideoEncoder({output: output(mux.addVideoChunk), error});
  const sound = new AudioEncoder({output: output(mux.addAudioChunk), error});
  let renderer;
  try {
    picture.configure(config);
    sound.configure(aac);
    renderer = createRenderer(options, width, height, gpu);
    const count = Math.ceil(audio.length * fps / SAMPLE_RATE);
    const pcm = new Float32Array(1024 * channels);
    let offset = 0, lastYield = performance.now();
    // Both tracks advance on the mix's sample clock. Limit queued surfaces and
    // yield to input without waiting for playback, display refresh or timers per frame.
    for (let i = 0; i < count; i++) {
      signal.throwIfAborted();
      if (failure) throw failure;
      while (offset < Math.min(audio.length, (i + 1) * SAMPLE_RATE / fps)) {
        const n = Math.min(1024, audio.length - offset);
        for (let c = 0; c < channels; c++) audio.copyFromChannel(pcm.subarray(c * n, (c + 1) * n), c, offset);
        const data = new AudioData({format: "f32-planar", sampleRate: SAMPLE_RATE, numberOfChannels: channels,
          numberOfFrames: n, timestamp: Math.round(offset * 1e6 / SAMPLE_RATE), data: pcm.subarray(0, n * channels)});
        try { sound.encode(data); } finally { data.close(); }
        offset += n;
      }
      const frame = await renderer.render(i / fps, {timestamp: micros(i), duration: micros(i + 1) - micros(i)});
      try { picture.encode(frame, {keyFrame: i % (fps * 2) === 0}); } finally { frame.close(); }
      if (picture.encodeQueueSize >= 8) await waitForCapacity(picture, signal);
      if (sound.encodeQueueSize >= 32) await waitForCapacity(sound, signal);
      if (performance.now() - lastYield > 50) {
        await new Promise(resolve => setTimeout(resolve, 0));
        lastYield = performance.now();
      }
      onProgress?.(Math.floor((i + 1) * 100 / count));
    }
    await abortable(Promise.all([picture.flush(), sound.flush()]), signal);
    if (failure) throw failure;
    signal.throwIfAborted();
    gpu.check();
    mux.finalize();
    return new Blob([target.buffer], {type: "video/mp4"});
  } finally {
    if (picture.state !== "closed") picture.close();
    if (sound.state !== "closed") sound.close();
    renderer?.close();
  }
}
