// Parse the camera CSS transforms emitted by effects.js directly into a 2D DOMMatrix
// without calling getComputedStyle(), avoiding a synchronous style/layout flush per frame.
const TRANSFORM_FN_RE = /(translateX|translateY|translate|rotate|scale)\(([^)]+)\)/g;

export function parseStillTransform(transform, width, height) {
  if (!transform || transform === "none") return new DOMMatrix();
  const m = new DOMMatrix();
  let cursor = 0;
  TRANSFORM_FN_RE.lastIndex = 0;
  let match;
  while ((match = TRANSFORM_FN_RE.exec(transform)) !== null) {
    if (transform.slice(cursor, match.index).trim()) return null;
    cursor = match.index + match[0].length;
    const fn = match[1];
    const parts = match[2].split(",").map(s => s.trim());
    const parseLen = (token, dim) => {
      if (token.endsWith("%")) return (parseFloat(token) / 100) * dim;
      if (token.endsWith("px")) return parseFloat(token);
      if (token === "0") return 0;
      return NaN;
    };
    if (fn === "translate") {
      const dx = parseLen(parts[0], width);
      const dy = parts.length > 1 ? parseLen(parts[1], height) : 0;
      if (!Number.isFinite(dx) || !Number.isFinite(dy)) return null;
      m.translateSelf(dx, dy);
    } else if (fn === "translateX") {
      const dx = parseLen(parts[0], width);
      if (!Number.isFinite(dx)) return null;
      m.translateSelf(dx, 0);
    } else if (fn === "translateY") {
      const dy = parseLen(parts[0], height);
      if (!Number.isFinite(dy)) return null;
      m.translateSelf(0, dy);
    } else if (fn === "rotate") {
      const raw = parts[0];
      const deg = raw.endsWith("deg") ? parseFloat(raw)
        : raw.endsWith("rad") ? parseFloat(raw) * (180 / Math.PI)
        : raw === "0" ? 0 : NaN;
      if (!Number.isFinite(deg)) return null;
      m.rotateSelf(deg);
    } else if (fn === "scale") {
      const sx = parseFloat(parts[0]);
      const sy = parts.length > 1 ? parseFloat(parts[1]) : sx;
      if (!Number.isFinite(sx) || !Number.isFinite(sy)) return null;
      m.scaleSelf(sx, sy);
    }
  }
  if (transform.slice(cursor).trim()) return null;
  return m;
}

// Rasterize text only when the line or highlight changes. Blend it over the
// existing swap texture on the same device without reading scene pixels back.
export async function createCaptionPass({device, format}, width, height) {
  const module = device.createShaderModule({code: `
    @group(0) @binding(0) var caption: texture_2d<f32>;
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
      let xy = array<vec2f, 3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
      return vec4f(xy[i], 0, 1);
    }
    @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
      return textureLoad(caption, vec2i(pos.xy), 0);
    }
  `});
  const over = {srcFactor: "one", dstFactor: "one-minus-src-alpha"};
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto", vertex: {module, entryPoint: "vs"},
    fragment: {module, entryPoint: "fs", targets: [{format, blend: {color: over, alpha: over}}]},
  });
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const texture = device.createTexture({size: [width, height], format: "rgba8unorm",
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT});
  const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
    entries: [{binding: 0, resource: texture.createView()}]});
  let dirtyTop = 0;
  let dirtyBottom = 0;
  let hasUpload = false;
  return {
    draw(surface, update, band = null) {
      if (update) {
        let y0 = 0;
        let y1 = height;
        if (band && Number.isFinite(band.y) && Number.isFinite(band.h)) {
          const b0 = Math.max(0, Math.floor(band.y));
          const b1 = Math.min(height, Math.ceil(band.y + band.h));
          y0 = dirtyBottom > dirtyTop ? Math.min(dirtyTop, b0) : b0;
          y1 = dirtyBottom > dirtyTop ? Math.max(dirtyBottom, b1) : b1;
          dirtyTop = b0;
          dirtyBottom = b1;
        } else {
          dirtyTop = 0;
          dirtyBottom = height;
        }
        const span = y1 - y0;
        if (span > 0) {
          ctx.clearRect(0, y0, width, span);
          update(ctx);
          device.queue.copyExternalImageToTexture(
            {source: canvas, origin: [0, y0]},
            {texture, origin: [0, y0], premultipliedAlpha: true},
            [width, span],
          );
          hasUpload = true;
        }
      }
      const encoder = device.createCommandEncoder();
      const view = surface.getContext("webgpu").getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({colorAttachments: [{view, loadOp: "load", storeOp: "store"}]});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    composite(surface, source, upload = true) {
      if (!source) return;
      if (upload || !hasUpload) {
        device.queue.copyExternalImageToTexture({source}, {texture, premultipliedAlpha: true}, [width, height]);
        hasUpload = true;
      }
      const encoder = device.createCommandEncoder();
      const view = surface.getContext("webgpu").getCurrentTexture().createView();
      const pass = encoder.beginRenderPass({colorAttachments: [{view, loadOp: "load", storeOp: "store"}]});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(3);
      pass.end();
      device.queue.submit([encoder.finish()]);
    },
    close() { texture.destroy(); },
  };
}

// Match the preview's object-fit: contain and CSS transforms. Blending in sRGB
// avoids the HDR shoulder and linear-light dissolve used for enhanced shots.
export async function createStillPass({device, format}, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("webgpu");
  ctx.configure({device, format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST});
  const module = device.createShaderModule({code: `
    struct Camera { x: vec4f, y: vec4f };
    @group(0) @binding(0) var image: texture_2d<f32>;
    @group(0) @binding(1) var linearSampler: sampler;
    @group(0) @binding(2) var<uniform> camera: Camera;
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
      let xy = array<vec2f, 3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3));
      return vec4f(xy[i], 0, 1);
    }
    @fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
      let p = vec3f(pos.xy, 1);
      let uv = vec2f(dot(p, camera.x.xyz), dot(p, camera.y.xyz));
      let color = textureSampleLevel(image, linearSampler, uv, 0);
      let inside = all(uv >= vec2f(0)) && all(uv <= vec2f(1));
      return vec4f(color.rgb * color.a, select(0.0, camera.x.w, inside));
    }
  `});
  const pipeline = await device.createRenderPipelineAsync({
    layout: "auto", vertex: {module, entryPoint: "vs"},
    fragment: {module, entryPoint: "fs", targets: [{format, blend: {
      color: {srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha"},
      alpha: {srcFactor: "one", dstFactor: "one-minus-src-alpha"},
    }}]},
  });
  const sampler = device.createSampler({minFilter: "linear", magFilter: "linear"});
  const slots = Array.from({length: 2}, () => ({
    buffer: device.createBuffer({size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST}),
    uniform: new Float32Array(8),
    lastTransform: null,
    lastW: 0,
    lastH: 0,
    lastOpacity: -1,
  }));
  function bind(slot, image, opacity) {
    const w = image?.naturalWidth || 0, h = image?.naturalHeight || 0;
    if (!image?.src || !w || !h) return null;
    if (slot.src !== image.src) {
      slot.texture?.destroy();
      const texture = slot.texture = device.createTexture({size: [w, h], format: "rgba8unorm",
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT});
      device.queue.copyExternalImageToTexture({source: image}, {texture}, [w, h]);
      slot.group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0), entries: [
        {binding: 0, resource: texture.createView()}, {binding: 1, resource: sampler},
        {binding: 2, resource: {buffer: slot.buffer}},
      ]});
      slot.src = image.src;
    }
    const transform = image.style.transform || "none";
    const geomChanged = slot.lastTransform !== transform || slot.lastW !== w || slot.lastH !== h;
    if (geomChanged) {
      const scale = Math.min(width / w, height / h);
      const invW = 1 / (w * scale), invH = 1 / (h * scale);
      const parsed = transform === "none" ? new DOMMatrix() : parseStillTransform(transform, width, height);
      const m = (parsed ?? new DOMMatrix(getComputedStyle(image).transform)).inverse();
      m.translateSelf(-width / 2, -height / 2);
      const u = slot.uniform;
      u[0] = m.a * invW; u[1] = m.c * invW; u[2] = 0.5 + m.e * invW;
      u[4] = m.b * invH; u[5] = m.d * invH; u[6] = 0.5 + m.f * invH; u[7] = 0;
      slot.lastTransform = transform;
      slot.lastW = w;
      slot.lastH = h;
    }
    if (geomChanged || slot.lastOpacity !== opacity) {
      slot.uniform[3] = opacity;
      slot.lastOpacity = opacity;
      device.queue.writeBuffer(slot.buffer, 0, slot.uniform);
    }
    return slot.group;
  }
  return {
    // An opaque, native-size video covers the entire underlay. Copy it
    // straight to the output texture before blending graphics and captions.
    video(sample) {
      const frame = sample.toVideoFrame();
      try {
        device.queue.copyExternalImageToTexture({source: frame}, {texture: ctx.getCurrentTexture()}, [width, height]);
      } finally { frame.close(); }
      return canvas;
    },
    draw({back, front}, fading) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginRenderPass({colorAttachments: [{view: ctx.getCurrentTexture().createView(),
        loadOp: "clear", clearValue: [0, 0, 0, 1], storeOp: "store"}]});
      pass.setPipeline(pipeline);
      const backGroup = bind(slots[0], back, 1);
      if (backGroup) {
        pass.setBindGroup(0, backGroup);
        pass.draw(3);
      }
      if (fading) {
        const frontGroup = bind(slots[1], front, Number(front?.style?.opacity));
        if (frontGroup) {
          pass.setBindGroup(0, frontGroup);
          pass.draw(3);
        }
      }
      pass.end();
      device.queue.submit([encoder.finish()]);
      return canvas;
    },
    close() {
      for (const slot of slots) {
        slot.buffer.destroy();
        slot.texture?.destroy();
      }
      ctx.unconfigure();
    },
  };
}
