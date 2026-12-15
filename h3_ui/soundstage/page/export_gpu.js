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
  return {
    draw(surface, update) {
      if (update) {
        ctx.clearRect(0, 0, width, height);
        update(ctx);
        device.queue.copyExternalImageToTexture({source: canvas}, {texture, premultipliedAlpha: true}, [width, height]);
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
    composite(surface, source) {
      if (!source) return;
      device.queue.copyExternalImageToTexture({source}, {texture, premultipliedAlpha: true}, [width, height]);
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
  ctx.configure({device, format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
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
      const m = transform === "none" ? new DOMMatrix() : new DOMMatrix(getComputedStyle(image).transform).inverse();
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
