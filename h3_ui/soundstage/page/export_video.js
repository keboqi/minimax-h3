// One decoder per export, shared by ordinary video slots and HyperFrames.
// Keep the current presentation sample and one lookahead for variable frame rates.
export function createExportVideoReader() {
  let input, sink, samples, current, next, source, failed, closed = false;
  function reset() {
    samples?.return().catch(() => {});
    current?.close();
    next?.close();
    current = next = samples = null;
  }
  function release() {
    reset();
    input?.dispose();
    input = sink = null;
  }
  return {
    sample: null,
    async read(video, time) {
      const url = video.src;
      if (!globalThis.VideoDecoder || !url || closed) return;
      if (source !== url) {
        release();
        source = url;
        failed = false;
      }
      if (failed) return;
      try {
        if (!sink) {
          const {Input, UrlSource, MP4, VideoSampleSink} = await import("./mediabunny-mp4.js");
          if (closed) return;
          input = new Input({formats: [MP4], source: new UrlSource(url, {
            maxCacheSize: 16 * 1024 * 1024, getRetryDelay: () => null,
          })});
          const track = await input.getPrimaryVideoTrack();
          if (!track || !(await track.canDecode())) throw new Error("Unsupported video track");
          if (closed) return;
          sink = new VideoSampleSink(track);
        }
        // Restart at a keyframe on loop boundaries or large timeline jumps.
        const target = time + 0.000001;
        if (!samples || target < current.timestamp || target > current.timestamp + 1) {
          reset();
          samples = sink.samples(target);
          current = (await samples.next()).value;
          if (!current || closed) throw new Error("No video sample");
          next = (await samples.next()).value;
        }
        while (next && next.timestamp <= target && !closed) {
          current.close();
          current = next;
          next = null;
          next = (await samples.next()).value;
        }
        if (closed) return reset();
        return current;
      } catch {
        // Let the native video element handle other containers and decoder errors.
        failed = true;
        release();
      }
    },
    close() {
      this.sample = null;
      closed = true;
      release();
    },
  };
}
