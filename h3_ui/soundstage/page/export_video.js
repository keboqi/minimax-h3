// Keep one presentation sample and request its successor while the compositor
// and encoder work. Each pending read owns its result until it is consumed.
function openClip(url, trim) {
  let opaque = false, duration;
  function clipTime(time) {
    return Math.max(0, Math.min(time % duration, duration - 0.1));
  }
  let input, sink, samples, current, pending, closed = false, failed = false;
  function reset() {
    samples?.return().catch(() => {});
    pending?.then(result => result.value?.close());
    current?.close();
    current = pending = samples = null;
  }
  function release() {
    reset();
    input?.dispose();
    input = sink = null;
  }
  function pull() {
    // A speculative read can fail before the next frame asks for it.
    return samples.next().catch(error => ({error}));
  }
  async function seekSamples(fromTime, target) {
    reset();
    samples = sink.samples(fromTime);
    pending = pull();
    while (pending) {
      const result = await pending;
      if (closed) return;
      if (result.error) throw result.error;
      if (result.done) {
        pending = null;
        break;
      }
      if (current && result.value.timestamp > target) break;
      current?.close();
      current = result.value;
      pending = pull();
      if (current.timestamp >= target - 0.000002) break;
    }
  }
  async function advance(time) {
    // Allow for rounding WebCodecs timestamps to microseconds.
    const target = time + 0.000001;
    if (current && Math.abs(current.timestamp - time) <= 0.000001) return current;
    if (!samples || target < current.timestamp || target > current.timestamp + 1) {
      await seekSamples(target, target);
      if (closed) return;
      if (!current && target > 0) {
        await seekSamples(Math.max(0, target - 0.25), target);
        if (closed) return;
      }
    } else {
      while (pending) {
        const result = await pending;
        if (closed) return;
        if (result.error) throw result.error;
        if (result.done) {
          pending = null;
          break;
        }
        if (current && result.value.timestamp > target) break;
        current?.close();
        current = result.value;
        pending = pull();
        if (current.timestamp >= time - 0.000001) break;
      }
    }
    if (!current) throw new Error("No video sample");
    return current;
  }
  function fail() {
    failed = true;
    release();
  }
  const ready = (async () => {
    const {Input, UrlSource, MP4, VideoSampleSink} = await import("./mediabunny-mp4.js");
    if (closed) return;
    input = new Input({formats: [MP4], source: new UrlSource(url, {
      maxCacheSize: 16 * 1024 * 1024, getRetryDelay: () => null,
    })});
    const track = await input.getPrimaryVideoTrack();
    if (!track || !(await track.canDecode())) throw new Error("Unsupported video track");
    if (closed) return;
    duration = await input.getDurationFromMetadata();
    if (!Number.isFinite(duration) || duration <= 0.05) throw new Error("Unknown clip duration");
    opaque = (await track.getCodec()) === "avc";
    if (closed) return;
    sink = new VideoSampleSink(track);
    await advance(clipTime(trim));
  })().catch(fail);
  return {
    get opaque() { return opaque; },
    async read(time) {
      await ready;
      if (failed || closed) return;
      try { return await advance(clipTime(time)); }
      catch { fail(); } // Native video seeking remains available.
    },
    close() {
      closed = true;
      release();
    },
  };
}

export function createExportVideoReader() {
  const clips = new Map();
  let closed = false;
  function get(url, trim) {
    if (!clips.has(url)) {
      if (clips.size >= 2) {
        const oldest = clips.keys().next().value;
        clips.get(oldest).close();
        clips.delete(oldest);
      }
      clips.set(url, openClip(url, trim));
    }
    return clips.get(url);
  }
  return {
    sample: null,
    prepare(timeline, index) {
      if (closed || !globalThis.VideoDecoder) return;
      const wanted = new Map();
      for (const shot of [timeline[index], timeline[index + 1]]) {
        if (!shot?.video_url || !shot.video?.enabled || shot.video.state !== "ready") continue;
        const url = new URL(shot.video_url, document.baseURI).href;
        if (!wanted.has(url)) wanted.set(url, Math.max(0, Number(shot.video.window?.trim_start) || 0));
      }
      for (const [url, clip] of clips) {
        if (wanted.has(url)) continue;
        clip.close();
        clips.delete(url);
      }
      for (const [url, trim] of wanted) get(url, trim);
    },
    async read(url, time) {
      if (closed || !globalThis.VideoDecoder || !url) return;
      const clip = get(url, time);
      const sample = await clip.read(time);
      this.opaque = clip.opaque;
      return sample;
    },
    close() {
      this.sample = null;
      closed = true;
      for (const clip of clips.values()) clip.close();
      clips.clear();
    },
  };
}

// Wall-clock breakdown of the export loop. GPU work overlaps JS, so encoder
// wait measures backpressure and flushing, not the hardware's total busy time.
export function createExportProfile() {
  const start = performance.now();
  let last = start;
  const ms = {};
  function mark(stage) {
    const now = performance.now();
    ms[stage] = (ms[stage] || 0) + now - last;
    last = now;
  }
  return {mark, finish() {
    mark("finalize");
    ms.total = last - start;
    return Object.fromEntries(Object.entries(ms).map(([key, value]) => [key, Math.round(value)]));
  }};
}
