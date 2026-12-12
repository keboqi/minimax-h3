// WebGPU WGSL unified texture compositor, Depth Pro 2 volumetric/optical backend, and SAM-masked layer compositor.
// Automatically probed when navigator.gpu is available; falls back to Canvas 2D otherwise.

import {WGSL, WGSL_PREP} from "./effects_shaders.js";

export const ATMO_IDS = {
  rain: 1, snow: 2, fog: 3, dust: 4, embers: 5, sunbeams: 6, smoke: 7, petals: 8,
  underwater: 9, fireflies: 10, water_reflection: 11, heat_haze: 12,
};

export const LIGHT_IDS = {
  lightning: 1, flash: 2, warm_glow: 3, cold_tint: 4, flicker: 5,
  vignette: 6, film_grain: 7, dream_bloom: 8, scanlines: 9, spotlight: 10,
  light_3d: 11, env_light: 12, memory_grade: 13,
};

export const TRANSITION_MODE_IDS = {
  cut: 0,
  dissolve: 0,
  depth_dissolve: 1,
  rack_dissolve: 2,
  whip_pan: 3,
};

export const LIGHT_COLOR_RGB = {
  warm: [1.0, 0.75, 0.45],
  amber: [1.0, 0.66, 0.30],
  gold: [1.0, 0.89, 0.60],
  white: [0.96, 0.97, 1.0],
  daylight: [1.0, 0.96, 0.90],
  golden_hour: [1.0, 0.68, 0.36],
  dawn: [1.0, 0.75, 0.64],
  dusk: [0.48, 0.53, 0.85],
  night: [0.30, 0.45, 0.72],
  overcast: [0.72, 0.78, 0.86],
  cool: [0.56, 0.75, 1.0],
  moonlight: [0.58, 0.75, 1.0],
  cyan: [0.36, 0.88, 1.0],
  fire: [1.0, 0.48, 0.21],
  crimson: [1.0, 0.30, 0.30],
  emerald: [0.29, 0.91, 0.69],
  violet: [0.77, 0.55, 1.0],
};

export const LIGHT_LEVEL_IDS = {
  balanced: 0,
  subtle: 1,
  dramatic: 2,
  bright: 3,
};

export const LIGHT_MOTION_IDS = {
  steady: 0,
  breathe: 1,
  flicker: 2,
  sweep: 3,
  orbit: 4,
  swell: 5,
  fade: 6,
  pulse: 7,
  storm: 8,
  clouds: 9,
  day_to_night: 10,
  night_to_day: 11,
};

export function parseLightColor(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  const key = value.trim().toLowerCase();
  if (Object.hasOwn(LIGHT_COLOR_RGB, key)) return LIGHT_COLOR_RGB[key];
  if (/^#[0-9a-f]{6}$/.test(key)) {
    return [
      parseInt(key.slice(1, 3), 16) / 255,
      parseInt(key.slice(3, 5), 16) / 255,
      parseInt(key.slice(5, 7), 16) / 255,
    ];
  }
  return null;
}

const UNIFORM_STRUCT_BYTES = 512;
const UNIFORM_STRIDE = 512;
const UNIFORM_SLOT_FLOATS = UNIFORM_STRIDE / 4;
const MAX_UNIFORM_SLOTS = 48;
const MAX_BIND_GROUP_CACHE = 64;
const MAX_MASK_CACHE = 32;
const MAX_SCENE_SEG_CACHE = 16;
const ADDITIVE_RGB_BLEND = {
  color: { srcFactor: "one", dstFactor: "one", operation: "add" },
  alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
};
const OPENING_REGION_RE = /\b(window(?:s|pane)?|skylight|door(?:way)?|arch(?:way)?|balcony|porch|glass|pane|opening|sky)\b|(窗|门|天窗|拱门|阳台|玻璃|天空)/i;
const CHARACTER_REGION_RE = /\b(person|people|woman|man|girl|boy|child|figure|character|detective|soldier|guard|crowd|face|body|portrait)\b|(人|女人|男人|少女|少年|女孩|男孩|角色|人物|身影)/i;
const PREP_UNIFORM_STRUCT_BYTES = 32;
const PREP_UNIFORM_STRIDE = 256;
const PREP_INPAINT_STEPS = [
  [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0],
  [3, 1], [1, 1],
];
const PREP_NORMAL_BACK_SLOT = 1 + PREP_INPAINT_STEPS.length;
const PREP_NORMAL_FRONT_SLOT = PREP_NORMAL_BACK_SLOT + 1;
const POST_DOWN0_SLOT = PREP_NORMAL_FRONT_SLOT + 1;
const POST_DOWN1_SLOT = POST_DOWN0_SLOT + 1;
const POST_DOWN2_SLOT = POST_DOWN1_SLOT + 1;
const POST_UP1_SLOT = POST_DOWN2_SLOT + 1;
const POST_UP0_SLOT = POST_UP1_SLOT + 1;
const POST_PRESENT_SLOT = POST_UP0_SLOT + 1;
const PREP_UNIFORM_SLOTS = POST_PRESENT_SLOT + 1;

let gpuState = "idle"; // "idle" | "probing" | "ready" | "unavailable"
let gpuDevice = null;
let gpuBindGroupLayout = null;
let gpuPipelineLayout = null;
let gpuShaderModule = null;
let gpuPipeline = null;
let gpuHdrPipeline = null;
let gpuBasePipeline = null;
let gpuLensPipeline = null;
let gpuVolumePipeline = null;
let gpuVolumeResolvePipeline = null;
let gpuTemporalPipeline = null;
let temporalHistory = null;
let gpuLayerPipeline = null;
let gpuCompositeHdrPipeline = null;
let gpuPrepBindGroupLayout = null;
let gpuRefineDepthPipeline = null;
let gpuBakeNormalAoPipeline = null;
let gpuBgSeedPipeline = null;
let gpuBgInpaintPipeline = null;
let gpuBloomDownPipeline = null;
let gpuBloomUpPipeline = null;
let gpuPostPresentPipeline = null;
let gpuPrepUniformBuffer = null;
let gpuUniformBuffer = null;
let gpuSampler = null;
let gpuFormat = "bgra8unorm";
let gpuDummyView = null;
let gpuDummyDepthView = null;
let gpuDummyMaskView = null;
let gpuDummyNormalAoView = null;
let gpuDummyTextures = [];
let maskScratchA = null;
let maskScratchB = null;
let segScratchA = null;
let segScratchB = null;
let probePromise = null;
let layerPipelinesPromise = null;
const probeListeners = new Set();

const uniformData = new ArrayBuffer(MAX_UNIFORM_SLOTS * UNIFORM_STRIDE);
const uniformFloats = new Float32Array(uniformData);
const uniformUints = new Uint32Array(uniformData);
const uniformBytes = new Uint8Array(uniformData);
const prepNormalScratch = new Float32Array(8);
const POST_STRIDE_FLOATS = PREP_UNIFORM_STRIDE / 4;
const postUniformScratch = new Float32Array(6 * POST_STRIDE_FLOATS);
const postPresentScratch = postUniformScratch.subarray(5 * POST_STRIDE_FLOATS, 5 * POST_STRIDE_FLOATS + 8);
let lastPostW = 0;
let lastPostH = 0;
let lastPostBloom = -1;
let lastPostSeconds = -1;

const textureSlots = {
  back: null,
  front: null,
  backDepth: null,
  frontDepth: null,
  backNormal: null,
  frontNormal: null,
};

const renderTargets = {
  backA: null,
  backB: null,
  backPx: null,
  frontA: null,
  frontB: null,
  frontPx: null,
};

const parallaxPrepSlots = {
  back: null,
  front: null,
};
const bgScratchTargets = {
  back: null,
  front: null,
};

const maskTextureCache = new Map();
const sceneSegTextureCache = new Map();
const bindGroupCache = new Map();
const prepBindGroupCache = new Map();
const sceneSegMemo = new WeakMap();
const maskArrayMemo = new WeakMap();
const layerPassOps = [];
const resolvedLayers = [];
let viewIds = new WeakMap();
let nextViewId = 1;
let configuredCanvases = new WeakSet();
let gpuCanvasByHost = new WeakMap();

function viewIdOf(view) {
  let id = viewIds.get(view);
  if (id === undefined) {
    id = nextViewId++;
    viewIds.set(view, id);
  }
  return id;
}

function invalidateBindGroupsForView(view) {
  if (!view || !bindGroupCache.size) return;
  const id = viewIds.get(view);
  if (id === undefined) return;
  const token = `:${id}:`;
  for (const key of bindGroupCache.keys()) {
    if (key.includes(token)) bindGroupCache.delete(key);
  }
  for (const key of prepBindGroupCache.keys()) {
    if (key.includes(token)) prepBindGroupCache.delete(key);
  }
}

function destroyTextureEntry(entry) {
  if (!entry) return;
  invalidateBindGroupsForView(entry.view);
  try { entry.texture?.destroy(); } catch { /* ignore */ }
}

function destroyPrepSlot(slot) {
  if (!slot) return;
  destroyTextureEntry(slot.refinedDepth);
  destroyTextureEntry(slot.normalAo);
  destroyTextureEntry(slot.bg);
}

function clearTextureCache(cache) {
  for (const entry of cache.values()) destroyTextureEntry(entry);
  cache.clear();
}

function clearSlotRecord(record, destroyFn = destroyTextureEntry) {
  for (const key of Object.keys(record)) {
    destroyFn(record[key]);
    record[key] = null;
  }
}

function resetGpuResources() {
  temporalHistory = null;
  layerPassOps.length = 0;
  resolvedLayers.length = 0;
  lastPostW = 0;
  lastPostH = 0;
  lastPostBloom = -1;
  lastPostSeconds = -1;
  clearSlotRecord(textureSlots);
  clearSlotRecord(renderTargets);
  clearSlotRecord(parallaxPrepSlots, destroyPrepSlot);
  clearSlotRecord(bgScratchTargets);
  clearTextureCache(maskTextureCache);
  clearTextureCache(sceneSegTextureCache);
  bindGroupCache.clear();
  prepBindGroupCache.clear();
  viewIds = new WeakMap();
  nextViewId = 1;
  for (const tex of gpuDummyTextures) {
    try { tex?.destroy(); } catch { /* ignore */ }
  }
  gpuDummyTextures = [];
  gpuDummyView = null;
  gpuDummyDepthView = null;
  gpuDummyMaskView = null;
  gpuDummyNormalAoView = null;
}

export function gpuStatus() {
  return gpuState;
}

function createSolidTexture(device, rgba) {
  const texture = device.createTexture({
    size: [1, 1],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 }
  );
  gpuDummyTextures.push(texture);
  return texture.createView();
}

function notifyProbeListeners({ clear = false } = {}) {
  const callbacks = [...probeListeners];
  if (clear) probeListeners.clear();
  for (const fn of callbacks) {
    try { fn?.(); } catch { /* ignore */ }
  }
}

function createFragmentPipeline(device, layout, module, vsEntry, fsEntry, formats, blend = null) {
  return device.createRenderPipelineAsync({
    layout,
    vertex: { module, entryPoint: vsEntry },
    fragment: {
      module,
      entryPoint: fsEntry,
      targets: formats.map((format) => (blend ? { format, blend } : { format })),
    },
    primitive: { topology: "triangle-list" },
  });
}

async function ensureLayerPipelines() {
  if (gpuBasePipeline && gpuLayerPipeline && gpuCompositeHdrPipeline) return true;
  if (!gpuDevice || !gpuShaderModule || !gpuPipelineLayout || gpuState !== "ready") return false;
  if (!layerPipelinesPromise) {
    const device = gpuDevice;
    const module = gpuShaderModule;
    const layout = gpuPipelineLayout;
    layerPipelinesPromise = Promise.all([
      createFragmentPipeline(device, layout, module, "vs", "fsBase", ["rgba16float", "rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsLayer", ["rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsComposite", ["rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsLens", ["rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsVolume", ["rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsVolumeResolve", ["rgba16float"]),
      createFragmentPipeline(device, layout, module, "vs", "fsTemporal", ["rgba16float"]),
    ]).then(([basePipeline, layerPipeline, compositeHdrPipeline, lensPipeline, volumePipeline, volumeResolvePipeline, temporalPipeline]) => {
      if (gpuDevice !== device || gpuState !== "ready") return false;
      gpuBasePipeline = basePipeline;
      gpuLensPipeline = lensPipeline;
      gpuVolumePipeline = volumePipeline;
      gpuVolumeResolvePipeline = volumeResolvePipeline;
      gpuTemporalPipeline = temporalPipeline;
      gpuLayerPipeline = layerPipeline;
      gpuCompositeHdrPipeline = compositeHdrPipeline;
      notifyProbeListeners();
      return true;
    }).catch(() => {
      layerPipelinesPromise = null;
      return false;
    });
  }
  return layerPipelinesPromise;
}

export async function probeWebGPU(onChange, { layers = false } = {}) {
  if (gpuState === "unavailable") return false;
  if (gpuState === "ready") {
    if (layers && !(gpuBasePipeline && gpuLayerPipeline && gpuCompositeHdrPipeline) && onChange) {
      probeListeners.add(onChange);
    }
    return layers ? ensureLayerPipelines() : true;
  }
  if (onChange) {
    probeListeners.add(onChange);
  }
  if (!probePromise) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu?.requestAdapter) {
      gpuState = "unavailable";
      probeListeners.clear();
      return false;
    }
    gpuState = "probing";
    probePromise = (async () => {
      try {
        const adapter = await gpu.requestAdapter();
        if (!adapter) {
          gpuState = "unavailable";
          probeListeners.clear();
          return false;
        }
        const device = await adapter.requestDevice();
        gpuFormat = gpu.getPreferredCanvasFormat?.() || "bgra8unorm";
        const module = device.createShaderModule({ code: WGSL });

        const bindGroupLayout = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_STRUCT_BYTES },
            },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          ],
        });
        const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

        const prepModule = device.createShaderModule({ code: WGSL_PREP });
        const prepBindGroupLayout = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: PREP_UNIFORM_STRUCT_BYTES },
            },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          ],
        });
        const prepLayout = device.createPipelineLayout({ bindGroupLayouts: [prepBindGroupLayout] });

        const [pipeline, hdrPipeline, refineDepthPipeline, bakeNormalAoPipeline, bgSeedPipeline, bgInpaintPipeline, bloomDownPipeline, bloomUpPipeline, postPresentPipeline] = await Promise.all([
          createFragmentPipeline(device, layout, module, "vs", "fs", [gpuFormat]),
          createFragmentPipeline(device, layout, module, "vs", "fs", ["rgba16float"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsRefineDepth", ["rgba8unorm"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBakeNormalAo", ["rgba8unorm"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBgSeed", ["rgba8unorm"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBgInpaint", ["rgba8unorm"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBloomDown", ["rgba16float"]),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBloomUp", ["rgba16float"], ADDITIVE_RGB_BLEND),
          createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsPostPresent", [gpuFormat]),
        ]);

        const uniformBuffer = device.createBuffer({
          size: MAX_UNIFORM_SLOTS * UNIFORM_STRIDE,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const prepUniformBuffer = device.createBuffer({
          size: PREP_UNIFORM_SLOTS * PREP_UNIFORM_STRIDE,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const prepUniformBytes = new ArrayBuffer(PREP_UNIFORM_SLOTS * PREP_UNIFORM_STRIDE);
        const prepUniformFloats = new Float32Array(prepUniformBytes);
        for (let idx = 0; idx < PREP_INPAINT_STEPS.length; idx++) {
          const base = (idx + 1) * (PREP_UNIFORM_STRIDE / 4);
          prepUniformFloats[base + 0] = PREP_INPAINT_STEPS[idx][0];
          prepUniformFloats[base + 1] = PREP_INPAINT_STEPS[idx][1];
        }
        device.queue.writeBuffer(prepUniformBuffer, 0, prepUniformBytes);
        const sampler = device.createSampler({
          magFilter: "linear",
          minFilter: "linear",
          addressModeU: "clamp-to-edge",
          addressModeV: "clamp-to-edge",
        });

        const dummyView = createSolidTexture(device, [0, 0, 0, 0]);
        const dummyDepthView = createSolidTexture(device, [0, 0, 0, 255]);
        const dummyMaskView = createSolidTexture(device, [255, 255, 255, 255]);
        const dummyNormalAoView = createSolidTexture(device, [128, 128, 255, 255]);

        device.lost.then(() => {
          resetGpuResources();
          try { gpuUniformBuffer?.destroy?.(); } catch { /* ignore */ }
          try { gpuPrepUniformBuffer?.destroy?.(); } catch { /* ignore */ }
          gpuDevice = null;
          gpuBindGroupLayout = null;
          gpuPipelineLayout = null;
          gpuShaderModule = null;
          gpuPipeline = null;
          gpuHdrPipeline = null;
          gpuBasePipeline = null;
          gpuLensPipeline = null;
          gpuVolumePipeline = null;
          gpuVolumeResolvePipeline = null;
          gpuTemporalPipeline = null;
          gpuLayerPipeline = null;
          gpuCompositeHdrPipeline = null;
          gpuPrepBindGroupLayout = null;
          gpuRefineDepthPipeline = null;
          gpuBakeNormalAoPipeline = null;
          gpuBgSeedPipeline = null;
          gpuBgInpaintPipeline = null;
          gpuBloomDownPipeline = null;
          gpuBloomUpPipeline = null;
          gpuPostPresentPipeline = null;
          gpuPrepUniformBuffer = null;
          layerPipelinesPromise = null;
          gpuUniformBuffer = null;
          gpuSampler = null;
          configuredCanvases = new WeakSet();
          gpuState = "unavailable";
          notifyProbeListeners({ clear: true });
        });

        gpuDevice = device;
        gpuBindGroupLayout = bindGroupLayout;
        gpuPipelineLayout = layout;
        gpuShaderModule = module;
        gpuPipeline = pipeline;
        gpuHdrPipeline = hdrPipeline;
        gpuPrepBindGroupLayout = prepBindGroupLayout;
        gpuRefineDepthPipeline = refineDepthPipeline;
        gpuBakeNormalAoPipeline = bakeNormalAoPipeline;
        gpuBgSeedPipeline = bgSeedPipeline;
        gpuBgInpaintPipeline = bgInpaintPipeline;
        gpuBloomDownPipeline = bloomDownPipeline;
        gpuBloomUpPipeline = bloomUpPipeline;
        gpuPostPresentPipeline = postPresentPipeline;
        gpuPrepUniformBuffer = prepUniformBuffer;
        gpuUniformBuffer = uniformBuffer;
        gpuSampler = sampler;
        gpuDummyView = dummyView;
        gpuDummyDepthView = dummyDepthView;
        gpuDummyMaskView = dummyMaskView;
        gpuDummyNormalAoView = dummyNormalAoView;
        gpuState = "ready";
        await ensureLayerPipelines();
        notifyProbeListeners();
        return true;
      } catch (err) {
        console.warn("[SoundStage WebGPU] init failed, falling back to Canvas 2D:", err);
        gpuState = "unavailable";
        probeListeners.clear();
        return false;
      }
    })();
  }
  const ok = await probePromise;
  return ok && layers ? ensureLayerPipelines() : ok;
}

function readyStill(img) {
  return img?.complete && img.naturalWidth > 0 && img.naturalHeight > 0 && (img.currentSrc || img.src);
}

function syncImageSlot(name, otherName, img, src) {
  if (textureSlots[name]?.src !== src && textureSlots[otherName]?.src === src) {
    [textureSlots[name], textureSlots[otherName]] = [textureSlots[otherName], textureSlots[name]];
  }
  let slot = textureSlots[name];
  if (slot?.src === src) return slot;
  const width = img.naturalWidth, height = img.naturalHeight;
  if (Math.max(width, height) > gpuDevice.limits.maxTextureDimension2D) return null;
  if (!slot || slot.width !== width || slot.height !== height) {
    const texture = gpuDevice.createTexture({
      size: [width, height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    destroyTextureEntry(slot);
    slot = textureSlots[name] = { texture, view: texture.createView(), width, height, src: null };
  }
  slot.src = null;
  gpuDevice.queue.copyExternalImageToTexture({ source: img }, { texture: slot.texture }, [width, height]);
  slot.src = src;
  return slot;
}

function syncStillTexture(name, img, src) {
  return syncImageSlot(name, name === "back" ? "front" : "back", img, src);
}

function syncDepthTexture(name, img, src) {
  return syncImageSlot(name, name === "backDepth" ? "frontDepth" : "backDepth", img, src);
}

function syncNormalTexture(name, img, src) {
  return syncImageSlot(name, name === "backNormal" ? "frontNormal" : "backNormal", img, src);
}

function createPrepTexture(width, height, format = "rgba8unorm") {
  const texture = gpuDevice.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  return { texture, view: texture.createView(), width, height, format };
}

function syncBgScratch(name, width, height) {
  const existing = bgScratchTargets[name];
  if (existing && existing.width === width && existing.height === height) {
    return existing;
  }
  destroyTextureEntry(existing);
  const next = createPrepTexture(width, height);
  bgScratchTargets[name] = next;
  return next;
}

function parallaxMotionActive(cam, pointer) {
  return Boolean(
    (cam && (
      Math.abs(cam.tx || 0) > 0.001 ||
      Math.abs(cam.ty || 0) > 0.001 ||
      Math.abs((cam.scale ?? 1) - 1) > 0.001 ||
      Math.abs(cam.orbitX || 0) > 0.002 ||
      Math.abs(cam.orbitY || 0) > 0.002
    )) ||
    (pointer && (
      Math.abs(pointer.parallaxX || 0) > 0.002 ||
      Math.abs(pointer.parallaxY || 0) > 0.002
    ))
  );
}

// One-time per-shot GPU prepass:
// 1) Color-guided depth snapping + bilateral denoising (fsRefineDepth)
// 2) Precomputed multi-scale normal + 8-direction curvature AO (fsBakeNormalAo)
// 3) Lazy clean-background inpainting (fsBgSeed + fsBgInpaint) only when parallax motion engages.
function syncParallaxPrep(name, stillSlot, depthSlot, depthMeta, { needBg = true, sceneSegView = null, normalSlot = null, encoder = null } = {}) {
  if (!stillSlot || !depthSlot || !gpuRefineDepthPipeline || !gpuBakeNormalAoPipeline || !gpuBgSeedPipeline || !gpuBgInpaintPipeline) {
    return null;
  }
  const otherName = name === "back" ? "front" : "back";
  const invMin = Number(depthMeta?.inv_min ?? 0);
  const invMax = Number(depthMeta?.inv_max ?? 1);
  const fPxNorm = (depthMeta?.f_px && depthMeta?.width && depthMeta?.height)
    ? depthMeta.f_px / Math.max(depthMeta.width, depthMeta.height)
    : 1.1;
  const segToken = sceneSegView ? viewIdOf(sceneSegView) : 0;
  const refinedKey = `${stillSlot.src}|${depthSlot.src}|${stillSlot.width}x${stillSlot.height}|${depthSlot.width}x${depthSlot.height}|seg:${segToken}`;
  if (parallaxPrepSlots[name]?.refinedKey !== refinedKey && parallaxPrepSlots[otherName]?.refinedKey === refinedKey) {
    [parallaxPrepSlots[name], parallaxPrepSlots[otherName]] = [parallaxPrepSlots[otherName], parallaxPrepSlots[name]];
  }
  const normalKey = `${refinedKey}|${invMin.toFixed(5)}:${invMax.toFixed(5)}:${fPxNorm.toFixed(4)}|n:${normalSlot?.src || ""}`;

  let slot = parallaxPrepSlots[name];
  const needRefine = slot?.refinedKey !== refinedKey;
  const needNormal = needRefine || slot?.normalKey !== normalKey;
  const needBgNow = Boolean(needBg && (needRefine || !slot?.bgReady));
  if (!needRefine && !needNormal && !needBgNow) {
    return slot;
  }

  const dW = depthSlot.width, dH = depthSlot.height;
  let refinedDepth = slot?.refinedDepth || null;
  if (!refinedDepth || refinedDepth.width !== dW || refinedDepth.height !== dH) {
    destroyTextureEntry(refinedDepth);
    refinedDepth = createPrepTexture(dW, dH, "rgba8unorm");
  }
  let normalAo = slot?.normalAo || null;
  if (!normalAo || normalAo.width !== dW || normalAo.height !== dH) {
    destroyTextureEntry(normalAo);
    normalAo = createPrepTexture(dW, dH, "rgba8unorm");
  }
  let bg = slot?.bg || null;
  let bgReady = needRefine ? false : Boolean(slot?.bgReady);

  const makePrepGroup = (viewA, viewB, viewC = sceneSegView) => gpuDevice.createBindGroup({
    layout: gpuPrepBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: gpuPrepUniformBuffer, offset: 0, size: PREP_UNIFORM_STRUCT_BYTES } },
      { binding: 1, resource: gpuSampler },
      { binding: 2, resource: viewA },
      { binding: 3, resource: viewB },
      { binding: 4, resource: viewC || gpuDummyView },
    ],
  });

  const ownEncoder = !encoder;
  const cmd = encoder || gpuDevice.createCommandEncoder();
  const runPass = (pipeline, targetView, group, slotIdx) => {
    const pass = cmd.beginRenderPass({
      colorAttachments: [{
        view: targetView,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group, [slotIdx * PREP_UNIFORM_STRIDE]);
    pass.draw(3);
    pass.end();
  };

  const metaSlotIdx = name === "front" ? PREP_NORMAL_FRONT_SLOT : PREP_NORMAL_BACK_SLOT;
  if (needRefine || needNormal || needBgNow) {
    prepNormalScratch[0] = normalSlot ? 1 : 0;
    prepNormalScratch[1] = 0;
    prepNormalScratch[2] = invMin;
    prepNormalScratch[3] = invMax;
    prepNormalScratch[4] = fPxNorm;
    prepNormalScratch[5] = stillSlot.width;
    prepNormalScratch[6] = stillSlot.height;
    prepNormalScratch[7] = sceneSegView ? 1 : 0;
    gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, metaSlotIdx * PREP_UNIFORM_STRIDE, prepNormalScratch);
  }
  if (needRefine) {
    runPass(gpuRefineDepthPipeline, refinedDepth.view, makePrepGroup(stillSlot.view, depthSlot.view), metaSlotIdx);
  }
  if (needNormal) {
    runPass(gpuBakeNormalAoPipeline, normalAo.view, makePrepGroup(stillSlot.view, refinedDepth.view, normalSlot?.view || null), metaSlotIdx);
  }
  if (needBgNow) {
    const bgScale = Math.min(1.0, 1440 / Math.max(1, stillSlot.width, stillSlot.height));
    const bgW = Math.max(32, Math.round(stillSlot.width * bgScale));
    const bgH = Math.max(32, Math.round(stillSlot.height * bgScale));
    if (!bg || bg.width !== bgW || bg.height !== bgH) {
      destroyTextureEntry(bg);
      bg = createPrepTexture(bgW, bgH);
    }
    const scratch = syncBgScratch(name, bgW, bgH);
    const seedGroup = makePrepGroup(stillSlot.view, refinedDepth.view);
    const inpaintFromA = makePrepGroup(bg.view, refinedDepth.view);
    const inpaintFromB = makePrepGroup(scratch.view, refinedDepth.view);
    runPass(gpuBgSeedPipeline, bg.view, seedGroup, metaSlotIdx);
    // Even number of ping-pong passes: starts in bg, ends in bg.
    for (let idx = 0; idx < PREP_INPAINT_STEPS.length; idx++) {
      const readA = (idx & 1) === 0;
      runPass(gpuBgInpaintPipeline, readA ? scratch.view : bg.view, readA ? inpaintFromA : inpaintFromB, idx + 1);
    }
    bgReady = true;
  }
  if (ownEncoder) {
    gpuDevice.queue.submit([cmd.finish()]);
  }

  slot = parallaxPrepSlots[name] = { refinedKey, normalKey, refinedDepth, normalAo, bg, bgReady };
  return slot;
}

function syncRenderTarget(name, width, height, format = "rgba8unorm") {
  let rt = renderTargets[name];
  if (rt && rt.width === width && rt.height === height && rt.format === format) return rt;
  destroyTextureEntry(rt);
  const texture = gpuDevice.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  rt = renderTargets[name] = { texture, view: texture.createView(), width, height, format };
  return rt;
}

function ensureCanvasSize(canvas, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function syncMaskTexture(hostDoc, maskImages, feather, maskUrls) {
  const fVal = feather ?? 1;
  if (maskImages) {
    const memo = maskArrayMemo.get(maskImages);
    if (memo && memo.fVal === fVal && memo.device === gpuDevice && maskTextureCache.get(memo.key) === memo.entry) {
      return memo.entry;
    }
  }
  const readyMasks = (maskImages || []).filter((img) => readyStill(img));
  if (!readyMasks.length || (maskUrls?.length && readyMasks.length !== maskUrls.length)) return null;
  const first = readyMasks[0];
  const maskScale = Math.min(1, 1280 / Math.max(first.naturalWidth, first.naturalHeight));
  const mw = Math.max(1, Math.round(first.naturalWidth * maskScale));
  const mh = Math.max(1, Math.round(first.naturalHeight * maskScale));
  const urlKey = maskUrls?.length ? maskUrls.join("|") : readyMasks.map((m) => m.currentSrc || m.src).join("|");
  const key = `${urlKey}@${fVal}@${mw}x${mh}`;
  const cached = maskTextureCache.get(key);
  if (cached) {
    if (maskTextureCache.size > (MAX_MASK_CACHE >> 1)) {
      maskTextureCache.delete(key);
      maskTextureCache.set(key, cached);
    }
    if (maskImages) maskArrayMemo.set(maskImages, { fVal, key, entry: cached, device: gpuDevice });
    return cached;
  }

  let uploadSource;
  if (readyMasks.length === 1 && fVal <= 0 && first.naturalWidth === mw && first.naturalHeight === mh) {
    uploadSource = first;
  } else {
    if (!maskScratchA) {
      maskScratchA = hostDoc.createElement("canvas").getContext("2d");
      maskScratchB = hostDoc.createElement("canvas").getContext("2d");
    }
    if (!maskScratchA || !maskScratchB) return null;
    ensureCanvasSize(maskScratchA.canvas, mw, mh);
    maskScratchA.clearRect(0, 0, mw, mh);
    for (const img of readyMasks) {
      maskScratchA.drawImage(img, 0, 0, mw, mh);
    }
    uploadSource = maskScratchA.canvas;
    if (fVal > 0) {
      ensureCanvasSize(maskScratchB.canvas, mw, mh);
      maskScratchB.clearRect(0, 0, mw, mh);
      maskScratchB.save();
      maskScratchB.filter = `blur(${fVal * Math.max(mw, mh) / 1280}px)`;
      maskScratchB.drawImage(maskScratchA.canvas, 0, 0, mw, mh);
      maskScratchB.restore();
      uploadSource = maskScratchB.canvas;
    }
  }

  const texture = gpuDevice.createTexture({
    size: [mw, mh],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  gpuDevice.queue.copyExternalImageToTexture({ source: uploadSource }, { texture }, [mw, mh]);
  const entry = { texture, view: texture.createView(), width: mw, height: mh };
  maskTextureCache.set(key, entry);
  if (maskImages) maskArrayMemo.set(maskImages, { fVal, key, entry, device: gpuDevice });
  while (maskTextureCache.size > MAX_MASK_CACHE) {
    const oldest = maskTextureCache.keys().next().value;
    destroyTextureEntry(maskTextureCache.get(oldest));
    maskTextureCache.delete(oldest);
  }
  return entry;
}

function resolveRegionDepth(region, depthMeta) {
  if (Number.isFinite(region?.depth_m) && region.depth_m > 0) return Number(region.depth_m);
  if (region?.depth_band === "foreground") return depthMeta?.z_p10 ?? 2.0;
  if (region?.depth_band === "background") return depthMeta?.z_p90 ?? 18.0;
  if (region?.depth_band === "midground") return depthMeta?.z_p50 ?? 6.0;
  return depthMeta?.subject_z ?? 4.0;
}

function regionBoxArea(region) {
  const b = region?.box;
  if (!Array.isArray(b) || b.length !== 4) return 1;
  return Math.max(1e-4, Math.abs(b[2] - b[0]) * Math.abs(b[3] - b[1]));
}

// Build a compact premultiplied Scene Segment Map sorted far-to-near:
// R = uSeg (normalized inverse depth),
// (G=255, B=0)   = opening (window/door/skylight — light & rain pass through),
// (G=255, B=255) = solid character (occludes rain & casts shadows, top-contour spray + wet rim, no floor puddles),
// (G=0,   B=255) = solid prop/structure (occludes rain & casts shadows).
function syncSceneRegionsTexture(hostDoc, regionAssets, depthMeta, stillWidth, stillHeight) {
  if (!hostDoc?.createElement || !Array.isArray(regionAssets) || !regionAssets.length) return null;
  const invMin = Number(depthMeta?.inv_min ?? 0);
  const invMax = Number(depthMeta?.inv_max ?? 1);
  const zP10 = depthMeta?.z_p10;
  const zP50 = depthMeta?.z_p50;
  const zP90 = depthMeta?.z_p90;
  const subjectZ = depthMeta?.subject_z;
  const memo = sceneSegMemo.get(regionAssets);
  if (
    memo &&
    memo.device === gpuDevice &&
    memo.invMin === invMin &&
    memo.invMax === invMax &&
    memo.zP10 === zP10 &&
    memo.zP50 === zP50 &&
    memo.zP90 === zP90 &&
    memo.subjectZ === subjectZ &&
    memo.w === stillWidth &&
    memo.h === stillHeight &&
    sceneSegTextureCache.get(memo.key) === memo.entry
  ) {
    return memo.entry;
  }
  const ready = regionAssets.filter((r) => readyStill(r?.maskImage));
  if (!ready.length) return null;
  const hasRange = invMax > invMin + 1e-5;
  const invSpan = hasRange ? invMax - invMin : 1;

  const prepared = [];
  for (const r of ready) {
    const role = String(r.role || "").toLowerCase();
    // Horizontal ground/floor/water surface segments receive rain/shadows via depth normals rather than acting as vertical occluders.
    if (role === "surface") continue;
    const z = Math.max(0.15, resolveRegionDepth(r, depthMeta));
    const uSeg = hasRange
      ? Math.max(0, Math.min(1, ((1 / z) - invMin) / invSpan))
      : Math.max(0, Math.min(1, 1 / (1 + z * 0.25)));
    const labelStr = String(r.label || "");
    const isOpening = role ? role === "opening" : OPENING_REGION_RE.test(labelStr);
    const isCharacter = !isOpening && Boolean(
      role ? (role === "character" || r.is_person) : (r.is_person || CHARACTER_REGION_RE.test(labelStr))
    );
    prepared.push({
      img: r.maskImage,
      src: r.url || r.maskImage.currentSrc || r.maskImage.src,
      z,
      area: regionBoxArea(r),
      uSeg,
      isOpening,
      isCharacter,
    });
  }
  if (!prepared.length) return null;
  // Paint far-to-near (and larger areas before smaller foreground props) so nearest segment wins.
  prepared.sort((a, b) => (b.z - a.z) || (b.area - a.area));

  const baseW = stillWidth || prepared[0].img.naturalWidth;
  const baseH = stillHeight || prepared[0].img.naturalHeight;
  const scale = Math.min(1, 640 / Math.max(1, baseW, baseH));
  const sw = Math.max(1, Math.round(baseW * scale));
  const sh = Math.max(1, Math.round(baseH * scale));
  const key = `${sw}x${sh}|${invMin.toFixed(4)}:${invMax.toFixed(4)}|` +
    prepared.map((p) => `${p.src}@${Math.round(p.uSeg * 255)}:${p.isOpening ? 2 : p.isCharacter ? 1 : 0}`).join("|");
  const memoFields = { device: gpuDevice, invMin, invMax, zP10, zP50, zP90, subjectZ, w: stillWidth, h: stillHeight, key };
  const cached = sceneSegTextureCache.get(key);
  if (cached) {
    if (sceneSegTextureCache.size > (MAX_SCENE_SEG_CACHE >> 1)) {
      sceneSegTextureCache.delete(key);
      sceneSegTextureCache.set(key, cached);
    }
    sceneSegMemo.set(regionAssets, { ...memoFields, entry: cached });
    return cached;
  }

  if (!segScratchA) {
    segScratchA = hostDoc.createElement("canvas").getContext("2d");
    segScratchB = hostDoc.createElement("canvas").getContext("2d");
  }
  if (!segScratchA || !segScratchB) return null;
  ensureCanvasSize(segScratchA.canvas, sw, sh);
  ensureCanvasSize(segScratchB.canvas, sw, sh);
  segScratchA.clearRect(0, 0, sw, sh);
  for (const item of prepared) {
    segScratchB.globalCompositeOperation = "source-over";
    segScratchB.clearRect(0, 0, sw, sh);
    segScratchB.drawImage(item.img, 0, 0, sw, sh);
    segScratchB.globalCompositeOperation = "source-in";
    const rByte = Math.round(item.uSeg * 255);
    const gByte = (item.isOpening || item.isCharacter) ? 255 : 0;
    const bByte = item.isOpening ? 0 : 255;
    segScratchB.fillStyle = `rgb(${rByte},${gByte},${bByte})`;
    segScratchB.fillRect(0, 0, sw, sh);
    segScratchB.globalCompositeOperation = "source-over";
    segScratchA.drawImage(segScratchB.canvas, 0, 0);
  }

  const texture = gpuDevice.createTexture({
    size: [sw, sh],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  gpuDevice.queue.copyExternalImageToTexture(
    { source: segScratchA.canvas },
    { texture, premultipliedAlpha: true },
    [sw, sh]
  );
  const entry = { texture, view: texture.createView(), width: sw, height: sh };
  sceneSegTextureCache.set(key, entry);
  sceneSegMemo.set(regionAssets, { ...memoFields, entry });
  while (sceneSegTextureCache.size > MAX_SCENE_SEG_CACHE) {
    const oldest = sceneSegTextureCache.keys().next().value;
    destroyTextureEntry(sceneSegTextureCache.get(oldest));
    sceneSegTextureCache.delete(oldest);
  }
  return entry;
}

function getCachedBindGroup(
  backView, frontView, backDepthView, frontDepthView, maskView,
  backBgView = null, frontBgView = null, backNormalAoView = null, frontNormalAoView = null
) {
  const v2 = backView || gpuDummyView;
  const v3 = frontView || gpuDummyView;
  const v4 = backDepthView || gpuDummyDepthView;
  const v5 = frontDepthView || gpuDummyDepthView;
  const v6 = maskView || gpuDummyMaskView;
  const v7 = backBgView || gpuDummyView;
  const v8 = frontBgView || gpuDummyView;
  const v9 = backNormalAoView || gpuDummyNormalAoView;
  const v10 = frontNormalAoView || gpuDummyNormalAoView;
  const key = `:${viewIdOf(v2)}:${viewIdOf(v3)}:${viewIdOf(v4)}:${viewIdOf(v5)}:${viewIdOf(v6)}:${viewIdOf(v7)}:${viewIdOf(v8)}:${viewIdOf(v9)}:${viewIdOf(v10)}:`;
  let group = bindGroupCache.get(key);
  if (group) {
    if (bindGroupCache.size > (MAX_BIND_GROUP_CACHE >> 1)) {
      bindGroupCache.delete(key);
      bindGroupCache.set(key, group);
    }
    return group;
  }
  group = gpuDevice.createBindGroup({
    layout: gpuBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: gpuUniformBuffer, offset: 0, size: UNIFORM_STRUCT_BYTES } },
      { binding: 1, resource: gpuSampler },
      { binding: 2, resource: v2 },
      { binding: 3, resource: v3 },
      { binding: 4, resource: v4 },
      { binding: 5, resource: v5 },
      { binding: 6, resource: v6 },
      { binding: 7, resource: v7 },
      { binding: 8, resource: v8 },
      { binding: 9, resource: v9 },
      { binding: 10, resource: v10 },
    ],
  });
  bindGroupCache.set(key, group);
  while (bindGroupCache.size > MAX_BIND_GROUP_CACHE) {
    bindGroupCache.delete(bindGroupCache.keys().next().value);
  }
  return group;
}

function getGpuCanvas(hostCanvas, create) {
  const parent = hostCanvas?.parentElement;
  if (!parent) return null;
  let gpuCanvas = gpuCanvasByHost.get(hostCanvas);
  if (gpuCanvas && gpuCanvas.parentElement === parent) return gpuCanvas;
  gpuCanvas = parent.querySelector(".still-effects-gpu");
  if (!gpuCanvas && create) {
    gpuCanvas = hostCanvas.ownerDocument.createElement("canvas");
    gpuCanvas.className = "still-effects still-effects-gpu";
    gpuCanvas.setAttribute("aria-hidden", "true");
    hostCanvas.after(gpuCanvas);
  }
  if (gpuCanvas) gpuCanvasByHost.set(hostCanvas, gpuCanvas);
  return gpuCanvas;
}

export function clearWebGPU(hostCanvas) {
  if (temporalHistory?.host === hostCanvas) temporalHistory = null;
  const gpuCanvas = getGpuCanvas(hostCanvas, false);
  if (gpuCanvas && gpuCanvas.style.visibility !== "hidden") gpuCanvas.style.visibility = "hidden";
  if (hostCanvas.style && hostCanvas.style.visibility !== "visible") hostCanvas.style.visibility = "visible";
}

export function destroyWebGPUCanvas(hostCanvas) {
  if (temporalHistory?.host === hostCanvas) temporalHistory = null;
  const gpuCanvas = getGpuCanvas(hostCanvas, false);
  if (gpuCanvas) {
    configuredCanvases.delete(gpuCanvas);
    gpuCanvasByHost.delete(hostCanvas);
    try { gpuCanvas.getContext("webgpu")?.unconfigure?.(); } catch { /* ignore */ }
    gpuCanvas.remove();
  }
  if (hostCanvas?.style) hostCanvas.style.visibility = "visible";
}

function prepareContext(hostCanvas, w, h) {
  const gpuCanvas = getGpuCanvas(hostCanvas, true);
  if (!gpuCanvas) return null;
  const ctx = gpuCanvas.getContext("webgpu");
  if (!ctx) return null;
  const resized = gpuCanvas.width !== w || gpuCanvas.height !== h;
  if (resized) {
    gpuCanvas.width = w;
    gpuCanvas.height = h;
  }
  if (!configuredCanvases.has(gpuCanvas) || resized) {
    ctx.configure({
      device: gpuDevice,
      format: gpuFormat,
      alphaMode: "premultiplied",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    configuredCanvases.add(gpuCanvas);
  }
  return { gpuCanvas, ctx };
}

function writeDepthUniforms(baseFloatIdx, meta, hasDepth) {
  const valid = Boolean(hasDepth && meta && (meta.inv_max ?? 0) > (meta.inv_min ?? 0));
  uniformFloats[baseFloatIdx + 0] = valid ? 1 : 0;
  uniformFloats[baseFloatIdx + 1] = valid ? (meta.depth_strength ?? 1) : 0;
  uniformFloats[baseFloatIdx + 2] = meta?.inv_min ?? 0;
  uniformFloats[baseFloatIdx + 3] = meta?.inv_max ?? 1;

  const subjectZ = meta?.subject_z ?? 4;
  const fPxNorm = (meta?.f_px && meta?.width && meta?.height)
    ? meta.f_px / Math.max(meta.width, meta.height)
    : 1.1;
  uniformFloats[baseFloatIdx + 4] = subjectZ;
  uniformFloats[baseFloatIdx + 5] = meta?.rack_start_z ?? 12;
  uniformFloats[baseFloatIdx + 6] = fPxNorm;
  uniformFloats[baseFloatIdx + 7] = meta?.parallax_scale ?? 1;

  uniformFloats[baseFloatIdx + 8] = meta?.z_p10 ?? 2;
  uniformFloats[baseFloatIdx + 9] = meta?.z_p25 ?? 4;
  uniformFloats[baseFloatIdx + 10] = meta?.z_p50 ?? 8;
  uniformFloats[baseFloatIdx + 11] = meta?.z_p90 ?? 24;

  uniformFloats[baseFloatIdx + 12] = meta?.warm_anchor?.u ?? 0.5;
  uniformFloats[baseFloatIdx + 13] = meta?.warm_anchor?.v ?? 0.62;
  uniformFloats[baseFloatIdx + 14] = meta?.warm_anchor?.z ?? subjectZ;
  uniformFloats[baseFloatIdx + 15] = meta?.warm_anchor?.strength ?? 0.45;

  uniformFloats[baseFloatIdx + 16] = meta?.sky_dir?.u ?? 0.26;
  uniformFloats[baseFloatIdx + 17] = meta?.sky_dir?.v ?? 0.12;
  uniformFloats[baseFloatIdx + 18] = meta?.subject_uv?.[0] ?? 0.5;
  uniformFloats[baseFloatIdx + 19] = meta?.subject_uv?.[1] ?? 0.46;
}

const DEG_TO_RAD = Math.PI / 180;
const IDENTITY_CAM = { tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0, orbitX: 0, orbitY: 0 };

function writeShotUniformSlot(slotIdx, {
  w, h, seconds, backSeconds = 0, fadeMix = 1, shotSeed = 0, backShotSeed = 0, texMode = 0,
  cam = IDENTITY_CAM, backCam = IDENTITY_CAM, backW = w, backH = h, frontW = w, frontH = h,
  cueTime = seconds, backCueTime = backSeconds, rackActive = 0, backRackActive = 0,
  lightningCueTime = -1, backLightningCueTime = -1,
  atmoId = 0, lightId = 0, backAtmoId = 0, backLightId = 0,
  depthMeta = null, hasDepth = false, backDepthMeta = null, hasBackDepth = false,
  intensity = 1, maskMode = 0, maskRefZ = 0, hasMask = false, hasSceneSeg = false,
  layerAnchor = null, pointer = null,
  lightColor = null, lightStyle = null, shotProgress = -1,
  transitionMode = 0, transitionDir = 1,
  lensPass = false, volumePass = false,
}) {
  const b = slotIdx * UNIFORM_SLOT_FLOATS;
  uniformFloats[b + 0] = w;
  uniformFloats[b + 1] = h;
  uniformFloats[b + 2] = seconds;
  uniformFloats[b + 3] = backSeconds;

  uniformFloats[b + 4] = fadeMix;
  uniformFloats[b + 5] = shotSeed;
  uniformFloats[b + 6] = backShotSeed;
  uniformFloats[b + 7] = texMode;

  uniformFloats[b + 8] = (cam.tx || 0) / 100;
  uniformFloats[b + 9] = (cam.ty || 0) / 100;
  uniformFloats[b + 10] = cam.scale || 1;
  uniformFloats[b + 11] = cam.shake || 0;

  uniformFloats[b + 12] = (backCam.tx || 0) / 100;
  uniformFloats[b + 13] = (backCam.ty || 0) / 100;
  uniformFloats[b + 14] = backCam.scale || 1;
  uniformFloats[b + 15] = backCam.shake || 0;

  uniformFloats[b + 16] = backW;
  uniformFloats[b + 17] = backH;
  uniformFloats[b + 18] = frontW;
  uniformFloats[b + 19] = frontH;

  uniformFloats[b + 20] = (cam.angle || 0) * DEG_TO_RAD;
  uniformFloats[b + 21] = (hasDepth && depthMeta?.explicit_focus_pull) ? 0 : (cam.blur || 0);
  uniformFloats[b + 22] = (backCam.angle || 0) * DEG_TO_RAD;
  uniformFloats[b + 23] = (hasBackDepth && backDepthMeta?.explicit_focus_pull) ? 0 : (backCam.blur || 0);

  uniformFloats[b + 24] = cueTime;
  uniformFloats[b + 25] = backCueTime;
  uniformFloats[b + 26] = rackActive ? 1 : 0;
  uniformFloats[b + 27] = backRackActive ? 1 : 0;

  uniformUints[b + 28] = atmoId;
  uniformUints[b + 29] = lightId;
  uniformUints[b + 30] = backAtmoId;
  uniformUints[b + 31] = backLightId;

  writeDepthUniforms(b + 32, depthMeta, hasDepth);
  writeDepthUniforms(b + 52, backDepthMeta, hasBackDepth);

  uniformFloats[b + 72] = intensity;
  uniformFloats[b + 73] = maskMode;
  uniformFloats[b + 74] = maskRefZ;
  uniformFloats[b + 75] = hasMask ? 1 : 0;

  uniformFloats[b + 76] = lightningCueTime;
  uniformFloats[b + 77] = backLightningCueTime;
  uniformFloats[b + 78] = depthMeta?.focus_z ?? 0;
  uniformFloats[b + 79] = backDepthMeta?.focus_z ?? 0;

  const hasAnchor = Boolean(layerAnchor && Number.isFinite(layerAnchor.u) && Number.isFinite(layerAnchor.v));
  uniformFloats[b + 80] = hasAnchor ? layerAnchor.u : 0.5;
  uniformFloats[b + 81] = hasAnchor ? layerAnchor.v : 0.5;
  uniformFloats[b + 82] = hasAnchor ? 1 : 0;
  uniformFloats[b + 83] = hasAnchor && Number.isFinite(layerAnchor.z) ? layerAnchor.z : 0;

  uniformFloats[b + 84] = pointer?.u ?? 0.5;
  uniformFloats[b + 85] = pointer?.v ?? 0.5;
  uniformFloats[b + 86] = pointer?.active ?? 0;
  uniformFloats[b + 87] = pointer?.mode ?? 0;

  uniformFloats[b + 88] = pointer?.parallaxX ?? 0;
  uniformFloats[b + 89] = pointer?.parallaxY ?? 0;
  uniformFloats[b + 90] = pointer?.depthZ ?? 0;
  uniformFloats[b + 91] = hasSceneSeg ? 1 : 0;

  const hasColor = Boolean(Array.isArray(lightColor) && lightColor.length === 3);
  uniformFloats[b + 92] = hasColor ? lightColor[0] : 1;
  uniformFloats[b + 93] = hasColor ? lightColor[1] : 0.88;
  uniformFloats[b + 94] = hasColor ? lightColor[2] : 0.68;
  uniformFloats[b + 95] = hasColor ? 1 : 0;

  const hasStyle = Boolean(lightStyle && lightStyle.hasStyle);
  uniformFloats[b + 96] = lightStyle?.levelId ?? 0;
  uniformFloats[b + 97] = lightStyle?.motionId ?? 0;
  uniformFloats[b + 98] = Number.isFinite(shotProgress) ? shotProgress : -1;
  uniformFloats[b + 99] = hasStyle ? (1 + (lightStyle?.typeId ?? 0)) : 0;

  uniformFloats[b + 100] = cam?.orbitX ?? 0;
  uniformFloats[b + 101] = cam?.orbitY ?? 0;
  uniformFloats[b + 102] = backCam?.orbitX ?? 0;
  uniformFloats[b + 103] = backCam?.orbitY ?? 0;

  uniformFloats[b + 104] = transitionMode;
  uniformFloats[b + 105] = transitionDir;
  uniformFloats[b + 106] = lensPass ? 1 : 0;
  uniformFloats[b + 107] = volumePass ? 1 : 0;
  uniformFloats.fill(0, b + 108, b + 128);
}

const IMAGE_ATMOSPHERE = new Set(["rain", "fog", "embers", "sunbeams", "smoke", "underwater", "water_reflection", "heat_haze"].map((id) => ATMO_IDS[id]));
const ATMO_NAME_BY_ID = Object.fromEntries(Object.entries(ATMO_IDS).map(([k, v]) => [v, k]));
const LIGHT_NAME_BY_ID = Object.fromEntries(Object.entries(LIGHT_IDS).map(([k, v]) => [v, k]));
const IMAGE_LIGHT = new Set(Object.values(LIGHT_IDS).filter((id) => id !== LIGHT_IDS.vignette));
const EMITTER_LIGHT_IDS = new Set([
  LIGHT_IDS.light_3d, LIGHT_IDS.warm_glow, LIGHT_IDS.flicker,
  LIGHT_IDS.spotlight, LIGHT_IDS.env_light, LIGHT_IDS.cold_tint, LIGHT_IDS.lightning,
]);
const LEGACY_INSIDE_EMITTER_IDS = new Set([LIGHT_IDS.light_3d, LIGHT_IDS.warm_glow, LIGHT_IDS.flicker]);
const LIGHT_TYPE_IDS = Object.freeze({
  point: 1,
  spot: 2,
  area: 3,
  directional: 4,
  indoor: 5,
  outdoor: 6,
});

export function camMoves(cam, effects = null) {
  return Boolean(
    effects?.includes?.("rack_focus") ||
    effects?.includes?.("look_3d") ||
    effects?.includes?.("dolly_focus") ||
    (cam && (
      cam.blur || cam.shake ||
      Math.abs(cam.tx || 0) > 0.001 ||
      Math.abs(cam.ty || 0) > 0.001 ||
      Math.abs((cam.scale ?? 1) - 1) > 0.001 ||
      Math.abs(cam.angle || 0) > 0.001 ||
      Math.abs(cam.orbitX || 0) > 0.002 ||
      Math.abs(cam.orbitY || 0) > 0.002
    ))
  );
}

export function pointerEngaged(pointer) {
  return Boolean(
    pointer && (
      ((pointer.active ?? 0) > 0.01 && pointer.mode === 1) ||
      Math.abs(pointer.parallaxX || 0) > 0.002 ||
      Math.abs(pointer.parallaxY || 0) > 0.002
    )
  );
}

const usesImage = (atmo, light, cam, hasDepth, rackActive, pointer, hasRegions = false) =>
  IMAGE_ATMOSPHERE.has(atmo) ||
  IMAGE_LIGHT.has(light) ||
  cam?.blur ||
  cam?.shake ||
  rackActive ||
  (Boolean(pointer) && (pointer.active ?? 0) > 0.01 && pointer.mode === 1) ||
  (Boolean(hasRegions) && atmo > 0) ||
  (Boolean(hasDepth) && (atmo > 0 || light > 0 || camMoves(cam) || pointerEngaged(pointer)));

function scaleTargetDims(w, h, back, front, texMode, layerCount = 0) {
  if (texMode) {
    const stillMax = Math.max(back?.width || 0, back?.height || 0, front?.width || 0, front?.height || 0);
    const baseMax = Math.max(1920, stillMax);
    const maxDim = layerCount >= 4 ? Math.min(1920, baseMax) : Math.min(2560, baseMax);
    const rawDpr = globalThis.devicePixelRatio || 1;
    const dprCap = layerCount >= 4 ? Math.min(rawDpr, 1.75) : Math.min(rawDpr, 2.0);
    const ratio = Math.min(dprCap, maxDim / Math.max(1, w, h));
    return [Math.max(1, Math.round(w * ratio)), Math.max(1, Math.round(h * ratio))];
  }
  const rawDpr = globalThis.devicePixelRatio || 1;
  const ratio = Math.min(Math.min(rawDpr, 2.0), 1920 / Math.max(1, w, h));
  return [Math.max(1, Math.round(w * ratio)), Math.max(1, Math.round(h * ratio))];
}

function presentCanvas(hostCanvas, gpuCanvas) {
  if (gpuCanvas.style.visibility !== "visible") gpuCanvas.style.visibility = "visible";
  if (hostCanvas.style && hostCanvas.style.visibility !== "hidden") hostCanvas.style.visibility = "hidden";
}

function resolveShotDepthState(scene, fading) {
  const backDepthImg = fading ? (scene?.backDepthImage ?? null) : (scene?.depthImage ?? null);
  const frontDepthImg = fading ? (scene?.depthImage ?? null) : null;
  const backDepthSrc = readyStill(backDepthImg);
  const frontDepthSrc = readyStill(frontDepthImg);
  const backDepthMeta = fading ? (scene?.backDepthMeta ?? null) : (scene?.depthMeta ?? null);
  const frontDepthMeta = fading ? (scene?.depthMeta ?? null) : null;
  const hasBackDepth = Boolean(backDepthSrc && backDepthMeta && (backDepthMeta.depth_strength ?? 1) > 0.01);
  const hasFrontDepth = Boolean(frontDepthSrc && frontDepthMeta && (frontDepthMeta.depth_strength ?? 1) > 0.01);
  const backNormalImg = fading ? (scene?.backNormalImage ?? null) : (scene?.normalImage ?? null);
  const frontNormalImg = fading ? (scene?.normalImage ?? null) : null;
  const backNormalSrc = readyStill(backNormalImg);
  const frontNormalSrc = readyStill(frontNormalImg);
  return {
    backDepthImg, frontDepthImg, backDepthSrc, frontDepthSrc,
    backDepthMeta, frontDepthMeta, hasBackDepth, hasFrontDepth,
    backNormalImg, frontNormalImg, backNormalSrc, frontNormalSrc,
  };
}

function syncShotTextures(scene, fading, backSrc, frontSrc, depthState) {
  let back = null, front = null, backDepth = null, frontDepth = null, backNormal = null, frontNormal = null;
  try {
    back = syncStillTexture("back", scene.stillBack, backSrc);
    if (!back) return null;
    if (depthState.hasBackDepth) {
      backDepth = syncDepthTexture("backDepth", depthState.backDepthImg, depthState.backDepthSrc);
    }
    if (depthState.backNormalSrc) {
      backNormal = syncNormalTexture("backNormal", depthState.backNormalImg, depthState.backNormalSrc);
    }
    if (fading) {
      front = frontSrc === backSrc ? back : syncStillTexture("front", scene.stillFront, frontSrc);
      if (!front) return null;
      if (depthState.hasFrontDepth) {
        frontDepth = depthState.frontDepthSrc === depthState.backDepthSrc && backDepth
          ? backDepth
          : syncDepthTexture("frontDepth", depthState.frontDepthImg, depthState.frontDepthSrc);
      }
      if (depthState.frontNormalSrc) {
        frontNormal = depthState.frontNormalSrc === depthState.backNormalSrc && backNormal
          ? backNormal
          : syncNormalTexture("frontNormal", depthState.frontNormalImg, depthState.frontNormalSrc);
      }
    }
  } catch {
    return null;
  }
  return { back, front, backDepth, frontDepth, backNormal, frontNormal };
}

function syncShotPrepPair(
  back, front, backDepth, frontDepth, backDepthMeta, frontDepthMeta,
  backCam, frontCam, pointer, encoder, backSegView = null, frontSegView = null,
  backNormal = null, frontNormal = null
) {
  const backNeedBg = parallaxMotionActive(backCam, pointer) && (backDepthMeta?.parallax_scale ?? 1) > 0.01;
  const frontNeedBg = parallaxMotionActive(frontCam, pointer) && (frontDepthMeta?.parallax_scale ?? 1) > 0.01;
  let backPrep = null;
  let frontPrep = null;
  if (back && backDepth) {
    backPrep = syncParallaxPrep("back", back, backDepth, backDepthMeta, { needBg: backNeedBg, sceneSegView: backSegView, normalSlot: backNormal, encoder });
  }
  if (front && frontDepth) {
    frontPrep = front === back && frontDepth === backDepth && frontNormal === backNormal && frontDepthMeta === backDepthMeta && backSegView === frontSegView && backPrep && (!frontNeedBg || backPrep.bgReady)
      ? backPrep
      : syncParallaxPrep("front", front, frontDepth, frontDepthMeta, { needBg: frontNeedBg, sceneSegView: frontSegView, normalSlot: frontNormal, encoder });
  }
  return { backPrep, frontPrep };
}

function hasLayerTrack(layer) {
  return Boolean(
    (Array.isArray(layer?.light_track) && layer.light_track.length >= 2) ||
    (Array.isArray(layer?.light_track_points) && layer.light_track_points.length >= 2) ||
    (Array.isArray(layer?.light_regions) && layer.light_regions.length >= 2)
  );
}

function resolveLayerLightStyle(layer) {
  const hasLevel = typeof layer.light_level === "string" && Object.hasOwn(LIGHT_LEVEL_IDS, layer.light_level);
  const hasMotion = typeof layer.light_motion === "string" && Object.hasOwn(LIGHT_MOTION_IDS, layer.light_motion);
  const hasType = typeof layer.light_type === "string" && Object.hasOwn(LIGHT_TYPE_IDS, layer.light_type);
  const hasTrack = hasLayerTrack(layer);
  if (!hasLevel && !hasMotion && !hasType && !hasTrack) return null;
  return {
    levelId: hasLevel ? LIGHT_LEVEL_IDS[layer.light_level] : 0,
    motionId: hasMotion ? LIGHT_MOTION_IDS[layer.light_motion] : (hasTrack ? 0 : (layer.preset === "light_3d" ? 1 : 0)),
    typeId: hasType ? LIGHT_TYPE_IDS[layer.light_type] : 0,
    hasStyle: true,
  };
}

export function presetBloomStrength(atmoId, lightId) {
  if (lightId === 8 || lightId === 2 || lightId === 1 || atmoId === 6) return 0.32;
  if (
    lightId === 3 || lightId === 5 || lightId === 10 || lightId === 11 || lightId === 12 ||
    atmoId === 5 || atmoId === 9 || atmoId === 10
  ) return 0.20;
  if (lightId === 13) return 0.18;
  if (atmoId === 11) return 0.16;
  return 0;
}

function transitionBloom(back, front, mode, fadeMix) {
  const t = Math.min(1, Math.max(0, fadeMix));
  const mix = mode === 2 || mode === 3 ? t ** 3 * (t * (t * 6 - 15) + 10) : t;
  const crossover = mode === 2 && t > 0 && t < 1 ? 0.18 * Math.sin(Math.PI * t) : 0;
  return Math.max(back * (1 - mix) + front * mix, crossover);
}

function shotBloomStrength(layers) {
  let strength = 0;
  for (const layer of layers || []) {
    const intensity = Math.min(1, Math.max(0, layer.intensity ?? 1));
    if (!(intensity > 0.001)) continue;
    const atmo = layer.atmoId ?? ATMO_IDS[layer.preset];
    const light = layer.lightId ?? LIGHT_IDS[layer.preset];
    strength = Math.max(strength, intensity * presetBloomStrength(atmo, light));
  }
  return strength;
}

export function resolveLayersBloomStrength(layersA, layersB = null, transitionMode = 0, fadeMix = 0.5) {
  const back = shotBloomStrength(layersA);
  return layersB ? transitionBloom(back, shotBloomStrength(layersB), transitionMode, fadeMix) : back;
}

function getCachedPrepBindGroup(viewA, viewB, viewC = null) {
  const vA = viewA || gpuDummyView;
  const vB = viewB || gpuDummyView;
  const vC = viewC || gpuDummyView;
  const key = `:${viewIdOf(vA)}:${viewIdOf(vB)}:${viewIdOf(vC)}:`;
  let group = prepBindGroupCache.get(key);
  if (group) {
    if (prepBindGroupCache.size > (MAX_BIND_GROUP_CACHE >> 1)) {
      prepBindGroupCache.delete(key);
      prepBindGroupCache.set(key, group);
    }
    return group;
  }
  group = gpuDevice.createBindGroup({
    layout: gpuPrepBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: gpuPrepUniformBuffer, offset: 0, size: PREP_UNIFORM_STRUCT_BYTES } },
      { binding: 1, resource: gpuSampler },
      { binding: 2, resource: vA },
      { binding: 3, resource: vB },
      { binding: 4, resource: vC },
    ],
  });
  prepBindGroupCache.set(key, group);
  while (prepBindGroupCache.size > MAX_BIND_GROUP_CACHE) {
    prepBindGroupCache.delete(prepBindGroupCache.keys().next().value);
  }
  return group;
}

function encodeMultiBloomPresent(encoder, sceneView, swapView, w, h, { bloomStrength, seconds }) {
  const effBloom = bloomStrength > 0.001 ? bloomStrength : 0;
  const tClamped = Math.max(0, seconds);
  const runPost = (pipeline, targetView, viewA, viewB, slotIdx, clearA = 1, loadOp = "clear") => {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: targetView,
        clearValue: { r: 0, g: 0, b: 0, a: clearA },
        loadOp,
        storeOp: "store",
      }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, getCachedPrepBindGroup(viewA, viewB), [slotIdx * PREP_UNIFORM_STRIDE]);
    pass.draw(3);
    pass.end();
  };

  if (effBloom <= 0) {
    if (lastPostBloom !== 0 || tClamped !== lastPostSeconds) {
      postPresentScratch[0] = 0;
      postPresentScratch[1] = 1;
      postPresentScratch[2] = tClamped;
      gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, POST_PRESENT_SLOT * PREP_UNIFORM_STRIDE, postPresentScratch);
      lastPostBloom = 0;
      lastPostSeconds = tClamped;
    }
    runPost(gpuPostPresentPipeline, swapView, sceneView, gpuDummyView, POST_PRESENT_SLOT, 0);
    return;
  }

  const w1 = Math.max(1, w >> 1), h1 = Math.max(1, h >> 1);
  const w2 = Math.max(1, w >> 2), h2 = Math.max(1, h >> 2);
  const w3 = Math.max(1, w >> 3), h3 = Math.max(1, h >> 3);
  const bloom0 = syncRenderTarget("bloom0", w1, h1, "rgba16float");
  const bloom1 = syncRenderTarget("bloom1", w2, h2, "rgba16float");
  const bloom2 = syncRenderTarget("bloom2", w3, h3, "rgba16float");

  if (w !== lastPostW || h !== lastPostH) {
    const setSlot = (idx, p0, p1, p2, p3) => {
      const b = idx * POST_STRIDE_FLOATS;
      postUniformScratch[b + 0] = p0; postUniformScratch[b + 1] = p1;
      postUniformScratch[b + 2] = p2; postUniformScratch[b + 3] = p3;
    };
    setSlot(0, 1 / w, 1 / h, 0.72, 0.35);
    setSlot(1, 1 / w1, 1 / h1, 0, 0);
    setSlot(2, 1 / w2, 1 / h2, 0, 0);
    setSlot(3, 1 / w3, 1 / h3, 1.25, 0.65);
    setSlot(4, 1 / w2, 1 / h2, 1.15, 0.75);
    postPresentScratch[0] = effBloom;
    postPresentScratch[1] = 1;
    postPresentScratch[2] = tClamped;
    gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, POST_DOWN0_SLOT * PREP_UNIFORM_STRIDE, postUniformScratch);
    lastPostW = w;
    lastPostH = h;
    lastPostBloom = effBloom;
    lastPostSeconds = tClamped;
  } else if (effBloom !== lastPostBloom || tClamped !== lastPostSeconds) {
    postPresentScratch[0] = effBloom;
    postPresentScratch[1] = 1;
    postPresentScratch[2] = tClamped;
    gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, POST_PRESENT_SLOT * PREP_UNIFORM_STRIDE, postPresentScratch);
    lastPostBloom = effBloom;
    lastPostSeconds = tClamped;
  }

  runPost(gpuBloomDownPipeline, bloom0.view, sceneView, null, POST_DOWN0_SLOT);
  runPost(gpuBloomDownPipeline, bloom1.view, bloom0.view, null, POST_DOWN1_SLOT);
  runPost(gpuBloomDownPipeline, bloom2.view, bloom1.view, null, POST_DOWN2_SLOT);
  runPost(gpuBloomUpPipeline, bloom1.view, bloom2.view, null, POST_UP1_SLOT, 1, "load");
  runPost(gpuBloomUpPipeline, bloom0.view, bloom1.view, null, POST_UP0_SLOT, 1, "load");
  runPost(gpuPostPresentPipeline, swapView, sceneView, bloom0.view, POST_PRESENT_SLOT, 0);
}

function idsToFullFrameLayers(atmoId, lightId, rackActive = false) {
  const out = [];
  if (rackActive) out.push({ preset: "rack_focus", mode: "full_frame" });
  if (atmoId && ATMO_NAME_BY_ID[atmoId]) out.push({ preset: ATMO_NAME_BY_ID[atmoId], mode: "full_frame" });
  if (lightId && LIGHT_NAME_BY_ID[lightId]) out.push({ preset: LIGHT_NAME_BY_ID[lightId], mode: "full_frame" });
  return out;
}

export function renderWebGPU(hostCanvas, atmoId, lightId, seconds, w, h, scene = null) {
  if (gpuState !== "ready" || !gpuDevice || !gpuPipeline) return false;
  const fading = Boolean(scene?.fading && (scene?.fadeMix ?? 1) < 1);
  const backAtmoId = fading ? (scene.backAtmoId || 0) : 0;
  const backLightId = fading ? (scene.backLightId || 0) : 0;
  const backSrc = readyStill(scene?.stillBack);
  const frontSrc = fading && readyStill(scene.stillFront);
  // Unify still-backed shots onto the linear-HDR multi-layer compositor pipeline whenever ready.
  if (backSrc && (!fading || frontSrc) && gpuBasePipeline && gpuLayerPipeline && gpuCompositeHdrPipeline) {
    const frontLayers = scene?.layers || idsToFullFrameLayers(atmoId, lightId, Boolean(scene?.rackActive));
    const backLayers = fading
      ? (scene?.backLayers || idsToFullFrameLayers(backAtmoId, backLightId, Boolean(scene?.backRackActive)))
      : null;
    return renderWebGPULayers(hostCanvas, frontLayers, seconds, w, h, {
      ...scene,
      fading,
      layers: frontLayers,
      backLayers,
    });
  }

  temporalHistory = null;
  const depthState = resolveShotDepthState(scene, fading);
  const { backDepthMeta, frontDepthMeta, hasBackDepth, hasFrontDepth } = depthState;
  const rackActive = Boolean(scene?.rackActive);
  const backRackActive = Boolean(scene?.backRackActive);

  const pointer = scene?.pointer || null;
  const frontRegions = scene?.regionAssets || null;
  const backRegions = fading ? (scene?.backRegionAssets || null) : frontRegions;
  let back = null, front = null, backDepth = null, frontDepth = null, backNormal = null, frontNormal = null;
  if (
    backSrc && (!fading || frontSrc) && (
      usesImage(atmoId, lightId, scene?.cam, fading ? hasFrontDepth : hasBackDepth, rackActive || scene?.depthMeta?.focus_z, pointer, Boolean(frontRegions?.length)) ||
      (fading && usesImage(backAtmoId, backLightId, scene?.backCam, hasBackDepth, backRackActive || scene?.backDepthMeta?.focus_z, pointer, Boolean(backRegions?.length)))
    )
  ) {
    const synced = syncShotTextures(scene, fading, backSrc, frontSrc, depthState);
    if (synced) ({ back, front, backDepth, frontDepth, backNormal, frontNormal } = synced);
  }

  const texMode = front ? 2 : back ? 1 : 0;
  [w, h] = scaleTargetDims(w, h, back, front, texMode);

  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;

  const activeStill = front || back;
  const activeDepthMeta = fading ? frontDepthMeta : backDepthMeta;
  const parallaxActive = parallaxMotionActive(scene?.cam, pointer) || (fading && parallaxMotionActive(scene?.backCam, pointer));
  const wantsSceneSeg = Boolean(
    texMode > 0 && frontRegions?.length &&
    (atmoId > 0 || lightId > 0 || parallaxActive || (pointer && (pointer.active ?? 0) > 0.01 && pointer.mode === 1))
  );
  const sceneSeg = wantsSceneSeg
    ? syncSceneRegionsTexture(hostCanvas.ownerDocument, frontRegions, activeDepthMeta, activeStill?.width, activeStill?.height)
    : null;
  const backPrepSeg = fading
    ? (backDepth && backRegions?.length && parallaxActive
      ? syncSceneRegionsTexture(hostCanvas.ownerDocument, backRegions, backDepthMeta, back?.width, back?.height)
      : null)
    : sceneSeg;

  const encoder = gpuDevice.createCommandEncoder();
  const { backPrep, frontPrep } = syncShotPrepPair(
    back, front, backDepth, frontDepth, backDepthMeta, frontDepthMeta,
    fading ? scene?.backCam : scene?.cam, scene?.cam, pointer, encoder,
    backPrepSeg?.view || null, fading ? (sceneSeg?.view || null) : null,
    backNormal, frontNormal,
  );

  const useMultiBloom = texMode >= 1;
  const fadeMix = fading ? Math.max(0, Math.min(1, scene?.fadeMix ?? 1)) : 1;
  writeShotUniformSlot(0, {
    w, h,
    seconds,
    backSeconds: scene?.backElapsed ?? 0,
    fadeMix,
    shotSeed: scene?.shotIndex ?? 0,
    backShotSeed: scene?.backShotIndex ?? 0,
    texMode,
    cam: scene?.cam || IDENTITY_CAM,
    backCam: scene?.backCam || IDENTITY_CAM,
    backW: back?.width ?? w,
    backH: back?.height ?? h,
    frontW: front?.width ?? w,
    frontH: front?.height ?? h,
    cueTime: scene?.cueElapsed ?? seconds,
    backCueTime: scene?.backCueElapsed ?? (scene?.backElapsed ?? 0),
    lightningCueTime: scene?.lightningCueElapsed ?? -1,
    backLightningCueTime: scene?.backLightningCueElapsed ?? -1,
    rackActive,
    backRackActive,
    atmoId,
    lightId,
    backAtmoId,
    backLightId,
    depthMeta: activeDepthMeta,
    hasDepth: fading ? Boolean(frontDepth) : Boolean(backDepth),
    backDepthMeta,
    hasBackDepth: Boolean(backDepth),
    hasSceneSeg: Boolean(sceneSeg),
    pointer,
    shotProgress: scene?.progress ?? -1,
  });
  gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, UNIFORM_STRUCT_BYTES);

  const bindGroup = getCachedBindGroup(
    back?.view,
    front?.view,
    backPrep?.refinedDepth?.view || backDepth?.view,
    frontPrep?.refinedDepth?.view || frontDepth?.view,
    sceneSeg?.view || null,
    backPrep?.bgReady ? backPrep.bg?.view : null,
    frontPrep?.bgReady ? frontPrep.bg?.view : null,
    backPrep?.normalAo?.view || backNormal?.view,
    frontPrep?.normalAo?.view || frontNormal?.view
  );
  const swapView = ctx.getCurrentTexture().createView();
  const hdrRt = useMultiBloom ? syncRenderTarget("singleHdr", w, h, "rgba16float") : null;
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: useMultiBloom ? hdrRt.view : swapView,
      clearValue: { r: 0, g: 0, b: 0, a: useMultiBloom ? 1 : 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.setPipeline(useMultiBloom ? gpuHdrPipeline : gpuPipeline);
  pass.setBindGroup(0, bindGroup, [0]);
  pass.draw(3);
  pass.end();
  if (useMultiBloom) {
    encodeMultiBloomPresent(encoder, hdrRt.view, swapView, w, h, {
      bloomStrength: transitionBloom(presetBloomStrength(backAtmoId, backLightId),
        presetBloomStrength(atmoId, lightId), 0, fading ? scene.fadeMix : 1),
      seconds,
    });
  }
  gpuDevice.queue.submit([encoder.finish()]);

  presentCanvas(hostCanvas, gpuCanvas);
  return true;
}

const MASK_MODE_IDS = { full_frame: 0, inside: 1, outside: 2, behind: 3, emit: 4 };

export function is3dEmitterLayer(layer, shotRegions = null, hasDepth = true) {
  if (!hasDepth || !layer || typeof layer !== "object") return false;
  const rawMode = MASK_MODE_IDS[layer.mode || "full_frame"] ?? 0;
  const lightId = LIGHT_IDS[layer.preset] || 0;
  if (ATMO_IDS[layer.preset] || !EMITTER_LIGHT_IDS.has(lightId)) return false;
  // Explicit "emit" mode radiates 3D light from any segmented object regardless of label/role.
  if (rawMode === 4) return true;
  // Legacy compatibility: "inside" on a light_source region for practical lights also radiates in 3D.
  if (rawMode !== 1 || !LEGACY_INSIDE_EMITTER_IDS.has(lightId)) return false;
  if (typeof layer.region_role === "string" && layer.region_role) {
    return layer.region_role.toLowerCase() === "light_source";
  }
  const ids = Array.isArray(layer.region_ids) && layer.region_ids.length
    ? layer.region_ids
    : (layer.region_id ? [layer.region_id] : []);
  if (!ids.length || !Array.isArray(shotRegions)) return false;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    let matched = false;
    for (let j = 0; j < shotRegions.length; j++) {
      const reg = shotRegions[j];
      if (reg && reg.id === id) {
        matched = String(reg.role || "").toLowerCase() === "light_source";
        break;
      }
    }
    if (!matched) return false;
  }
  return true;
}

export function warmWebGPUAssets(hostDoc, layers) {
  if (!hostDoc || !layers?.length || gpuState === "unavailable") return false;
  if (!gpuLayerPipeline || gpuState !== "ready") {
    probeWebGPU(null, { layers: true });
    return false;
  }
  for (const layer of layers) {
    if (MASK_MODE_IDS[layer.mode] > 0 &&
        !syncMaskTexture(hostDoc, layer.maskImages, layer.feather, layer.maskUrls)) return false;
  }
  return true;
}

function trackEase(p) {
  const x = Math.max(0, Math.min(1, p));
  return x * x * x * (x * (x * 6 - 15) + 10);
}

/**
 * Evaluate a smooth 3D moving light track (2..8 [u, v] or [u, v, z] waypoints) at shotProgress (0..1)
 * or looping seconds when shotProgress < 0. Uses arc-length Catmull-Rom spline on (u, v) and
 * diopter-linear interpolation on z (or z=0 to sample live metric depth at (u, v) like the manual 3D light).
 */
export function evaluateLightTrack(rawPoints, shotProgress = -1, seconds = 0) {
  if (!Array.isArray(rawPoints) || rawPoints.length < 2) return null;
  const pts = [];
  for (let i = 0; i < rawPoints.length; i++) {
    const p = rawPoints[i];
    if (!Array.isArray(p) || p.length < 2) continue;
    const u = Number(p[0]);
    const v = Number(p[1]);
    if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
    const z = p.length >= 3 && Number.isFinite(Number(p[2])) && Number(p[2]) > 0.05 ? Number(p[2]) : 0;
    pts.push([Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v)), z]);
  }
  const n = pts.length;
  if (n < 2) return null;

  // Brief 5% hold at start & end of a shot, silky C2 quintic glide in between; smooth ping-pong in looping preview.
  let t;
  if (Number.isFinite(shotProgress) && shotProgress >= 0) {
    t = trackEase((shotProgress - 0.05) / 0.90);
  } else {
    t = 0.5 - 0.5 * Math.cos((Number(seconds) || 0) * 0.65);
  }
  if (t <= 0) return { u: pts[0][0], v: pts[0][1], z: pts[0][2] };
  if (t >= 1) return { u: pts[n - 1][0], v: pts[n - 1][1], z: pts[n - 1][2] };

  // Arc-length cumulative parameterization for uniform visual glide speed across segments.
  const cumLen = [0];
  let total = 0;
  for (let i = 1; i < n; i++) {
    total += Math.max(0.02, Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    cumLen.push(total);
  }
  const targetDist = t * total;
  let seg = 0;
  while (seg < n - 2 && cumLen[seg + 1] < targetDist) seg++;
  const segLen = Math.max(1e-4, cumLen[seg + 1] - cumLen[seg]);
  const s = Math.max(0, Math.min(1, (targetDist - cumLen[seg]) / segLen));

  let u, v;
  if (n === 2) {
    u = pts[0][0] + (pts[1][0] - pts[0][0]) * s;
    v = pts[0][1] + (pts[1][1] - pts[0][1]) * s;
  } else {
    const p0 = pts[Math.max(0, seg - 1)];
    const p1 = pts[seg];
    const p2 = pts[seg + 1];
    const p3 = pts[Math.min(n - 1, seg + 2)];
    const s2 = s * s;
    const s3 = s2 * s;
    u = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * s + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * s2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * s3);
    v = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * s + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * s2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * s3);
  }
  u = Math.max(0.02, Math.min(0.98, u));
  v = Math.max(0.02, Math.min(0.98, v));

  const zA = pts[seg][2];
  const zB = pts[seg + 1][2];
  let z = 0;
  if (zA > 0.05 && zB > 0.05) {
    const invA = 1 / Math.max(0.2, zA);
    const invB = 1 / Math.max(0.2, zB);
    z = 1 / Math.max(1e-4, invA + (invB - invA) * s);
  }
  return { u, v, z };
}

function resolveRegionChainPoints(regionIds, shotRegions) {
  if (!Array.isArray(regionIds) || regionIds.length < 2 || !Array.isArray(shotRegions) || !shotRegions.length) return null;
  const byId = new Map(shotRegions.map((reg) => [reg.id, reg]));
  const pts = [];
  for (let i = 0; i < regionIds.length; i++) {
    const reg = byId.get(regionIds[i]);
    if (!reg || !Array.isArray(reg.box) || reg.box.length !== 4) continue;
    const cx = (reg.box[0] + reg.box[2]) * 0.5;
    const cy = (reg.box[1] + reg.box[3]) * 0.5;
    if (Number.isFinite(Number(reg.depth_m)) && Number(reg.depth_m) > 0.05) {
      pts.push([cx, cy, Number(reg.depth_m)]);
    } else {
      pts.push([cx, cy]);
    }
  }
  return pts.length >= 2 ? pts : null;
}

function resolveLayerAnchor(layer, maskMode, shotProgress = -1, seconds = 0, shotRegions = null) {
  const trackPoints = (Array.isArray(layer.light_track) && layer.light_track.length >= 2)
    ? layer.light_track
    : ((Array.isArray(layer.light_track_points) && layer.light_track_points.length >= 2)
      ? layer.light_track_points
      : resolveRegionChainPoints(layer.light_regions, shotRegions));
  if (trackPoints) {
    const tracked = evaluateLightTrack(trackPoints, shotProgress, seconds);
    if (tracked) return tracked;
  }
  const explicitZ = Number.isFinite(Number(layer.anchor_z)) && Number(layer.anchor_z) > 0.05
    ? Number(layer.anchor_z)
    : (maskMode > 0 && Number.isFinite(Number(layer.region_depth_m)) ? Number(layer.region_depth_m) : 0);
  if (Array.isArray(layer.anchor) && layer.anchor.length === 2) {
    return { u: Number(layer.anchor[0]), v: Number(layer.anchor[1]), z: explicitZ };
  }
  if (maskMode === 1 && layer.preset === "water_reflection" && Array.isArray(layer.region_box) && layer.region_box.length === 4) {
    const [x0, y0, x1] = layer.region_box;
    return { u: (x0 + x1) * 0.5, v: Math.max(0.04, y0), z: layer.region_depth_m ?? 0 };
  }
  if (maskMode === 1 && layer.preset === "sunbeams" && Array.isArray(layer.region_box) && layer.region_box.length === 4) {
    const [x0, y0, x1, y1] = layer.region_box;
    return { u: (x0 + x1) * 0.5, v: Math.max(0.03, y0 * 0.72 + y1 * 0.28), z: layer.region_depth_m ?? 0 };
  }
  if (maskMode > 0 && Array.isArray(layer.region_center) && layer.region_center.length === 2) {
    return { u: Number(layer.region_center[0]), v: Number(layer.region_center[1]), z: explicitZ };
  }
  return null;
}

// A combined pass has one shared anchor. Only merge an anchored light
// with atmosphere that ignores that anchor.
function compatibleAnchors(prev, atmoId, anchor) {
  if (!prev.anchor && !anchor) return true;
  const atmosphericAnchor = atmoId ? anchor : prev.anchor;
  const atmosphere = atmoId || prev.atmoId;
  return !atmosphericAnchor && atmosphere !== ATMO_IDS.sunbeams && atmosphere !== ATMO_IDS.smoke;
}

const AIR_TINT = {
  [LIGHT_IDS.lightning]: [0.86, 0.93, 1],
  [LIGHT_IDS.flash]: [0.96, 0.97, 1],
  [LIGHT_IDS.warm_glow]: [1, 0.76, 0.44],
  [LIGHT_IDS.flicker]: [1, 0.62, 0.26],
  [LIGHT_IDS.spotlight]: [1, 0.94, 0.76],
  [LIGHT_IDS.light_3d]: [1, 0.90, 0.68],
  [LIGHT_IDS.env_light]: [1, 0.96, 0.90],
};

// Resolve after coalescing so atmospheric illumination is independent of
// layer order. Masked lights may illuminate only their own masked volume.
function writeAirLights(slot, item, lights, pointer) {
  const base = slot * UNIFORM_SLOT_FLOATS;
  let n = 0;
  for (const light of lights) {
    if (light.maskMode !== 0 && light.maskMode !== 4 &&
        (light.maskMode !== item.maskMode || light.maskEntry !== item.maskEntry)) continue;
    const b = base + 108 + n * 8;
    const style = light.lightStyle;
    const gain = Math.min(1, light.intensity) * ([1, 0.68, 1.28, 1.48][style?.levelId ?? 0] ?? 1);
    const color = light.lightColor || AIR_TINT[light.lightId];
    uniformFloats[b] = light.anchor?.u ?? -1;
    uniformFloats[b + 1] = light.anchor?.v ?? -1;
    uniformFloats[b + 2] = light.anchor?.z ?? 0;
    uniformFloats[b + 3] = light.lightId;
    for (let c = 0; c < 3; c++) uniformFloats[b + 4 + c] = color[c] * gain;
    uniformFloats[b + 7] = (style?.typeId ?? 0) * 16 +
      (style?.motionId ?? (light.lightId === LIGHT_IDS.light_3d ? 1 : 0));
    if (++n === 2) break;
  }
  if (pointer?.mode === 1 && pointer.active > 0.01) {
    uniformFloats[base + 126] = pointer.active * (pointer.lightStrength ?? 0.55);
    uniformFloats[base + 127] = pointer.lightType === "spot" ? 1 : 0;
  }
}

// Keep short-lived history only for slowly varying fields and sampled
// shadows. Fast particles, film grain, flashes and transitions stay live.
function temporalKey(layers, hasDepth) {
  let useful = false;
  const key = [];
  for (const l of layers) {
    if (l.atmoId && ![ATMO_IDS.fog, ATMO_IDS.smoke, ATMO_IDS.sunbeams].includes(l.atmoId)) return null;
    if ([LIGHT_IDS.flash, LIGHT_IDS.lightning, LIGHT_IDS.flicker, LIGHT_IDS.film_grain, LIGHT_IDS.scanlines].includes(l.lightId)) return null;
    useful ||= !!l.atmoId || (hasDepth && EMITTER_LIGHT_IDS.has(l.lightId));
    key.push([l.atmoId, l.lightId, l.intensity, l.maskMode, l.maskEntry ? viewIdOf(l.maskEntry.view) : 0,
      l.maskRefZ, l.anchor, l.lightColor, l.lightStyle]);
  }
  return useful ? JSON.stringify(key) : null;
}

// The base pass writes both the focused still and its parallax map. Both
// survive until the next frame unless a second layer writes back into A.
// Texture slots can be re-uploaded in place, so view identity alone is unsafe.
function baseMatches(state, still, depth, prep, pxView, slot) {
  if (!state || state.still !== still.src || state.depth !== depth?.src ||
      state.prep !== prep || state.pxView !== pxView) return false;
  const start = slot * UNIFORM_SLOT_FLOATS;
  for (let i = 0; i < state.words.length; i++) {
    if (state.words[i] !== uniformUints[start + i]) return false;
  }
  return true;
}

export function renderWebGPULayers(hostCanvas, layers, seconds, w, h, scene = null) {
  if (gpuState !== "ready" || !gpuDevice) return false;
  if (!gpuBasePipeline || !gpuLayerPipeline || !gpuCompositeHdrPipeline) {
    ensureLayerPipelines();
    return false;
  }
  const fading = Boolean(scene?.fading && (scene?.fadeMix ?? 1) < 1);
  const backSrc = readyStill(scene?.stillBack);
  const frontSrc = fading && readyStill(scene.stillFront);
  if (!backSrc || (fading && !frontSrc)) return false;

  const depthState = resolveShotDepthState(scene, fading);
  const { backDepthMeta, frontDepthMeta } = depthState;
  const pointer = scene?.pointer || null;
  const backCam = fading ? (scene.backCam || IDENTITY_CAM) : (scene?.cam || IDENTITY_CAM);
  const synced = syncShotTextures(scene, fading, backSrc, frontSrc, depthState);
  if (!synced) return false;
  const { back: stillBack, front: stillFront, backDepth, frontDepth, backNormal, frontNormal } = synced;

  let activeLayerCount = 0;
  if (layers) {
    for (let i = 0; i < layers.length; i++) {
      const preset = layers[i].preset;
      if ((layers[i].intensity ?? 1) > 0.001 && (ATMO_IDS[preset] || LIGHT_IDS[preset])) activeLayerCount++;
    }
  }
  if (!scene.exportSize) [w, h] = scaleTargetDims(w, h, stillBack, stillFront, 1, activeLayerCount);
  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;

  const backRegionsForPrep = fading ? (scene?.backRegionAssets ?? null) : (scene?.regionAssets ?? null);
  const frontRegionsForPrep = fading ? (scene?.regionAssets ?? null) : null;
  const backPrepSeg = backDepth && backRegionsForPrep?.length
    ? syncSceneRegionsTexture(hostCanvas.ownerDocument, backRegionsForPrep, backDepthMeta, stillBack?.width, stillBack?.height)
    : null;
  const frontPrepSeg = fading && frontDepth && frontRegionsForPrep?.length
    ? syncSceneRegionsTexture(hostCanvas.ownerDocument, frontRegionsForPrep, frontDepthMeta, stillFront?.width, stillFront?.height)
    : null;
  const encoder = gpuDevice.createCommandEncoder();
  const { backPrep, frontPrep } = syncShotPrepPair(
    stillBack, stillFront, backDepth, frontDepth, backDepthMeta, frontDepthMeta,
    backCam, scene?.cam, pointer, encoder,
    backPrepSeg?.view || null, frontPrepSeg?.view || null,
    backNormal, frontNormal,
  );

  const ptrLightActive = Boolean(pointer && (pointer.active ?? 0) > 0.01 && pointer.mode === 1);
  let nextHistory = null;
  let nextSlot = 0;
  layerPassOps.length = 0;
  const passOps = layerPassOps;

  try {
    function scheduleShot(prefix, stillSlot, depthSlot, prepSlot, depthMeta, cam, shotT, shotCueT, shotLightCueT, shotSeed, shotLayers, shotRegions = null, shotProgress = -1, normalSlot = null) {
      const rtA = syncRenderTarget(`${prefix}A`, w, h, "rgba16float");
      const pxRt = syncRenderTarget(`${prefix}Px`, w, h, "rgba16float");
      let currentRt = rtA;
      let scratchRt = null;
      let rackActive = false;
      let hasSceneSegEffect = false;
      const hasShotRegions = Boolean(shotRegions?.length);
      const hasDepthSlot = Boolean(depthSlot);
      if (shotLayers) {
        const focusOff = Boolean(scene?.focusOff);
        for (let i = 0; i < shotLayers.length; i++) {
          const l = shotLayers[i];
          if (!rackActive && !focusOff && (l.preset === "rack_focus" || l.preset === "dolly_focus" || l.focus_pull || l.focus_regions?.length)) {
            rackActive = true;
          }
          if (hasShotRegions && !hasSceneSegEffect && (l.intensity ?? 1) > 0.001) {
            const m = MASK_MODE_IDS[l.mode || "full_frame"] ?? 0;
            if ((m === 0 && (ATMO_IDS[l.preset] || LIGHT_IDS[l.preset])) || is3dEmitterLayer(l, shotRegions, hasDepthSlot)) {
              hasSceneSegEffect = true;
            }
          }
        }
      }
      const depthView = prepSlot?.refinedDepth?.view || depthSlot?.view;
      const bgView = prepSlot?.bgReady ? prepSlot.bg?.view : null;
      const normalAoView = prepSlot?.normalAo?.view || normalSlot?.view || null;
      const sceneSeg = hasSceneSegEffect
        ? syncSceneRegionsTexture(hostCanvas.ownerDocument, shotRegions, depthMeta, stillSlot.width, stillSlot.height)
        : null;
      const baseSlot = nextSlot++;
      if (baseSlot >= MAX_UNIFORM_SLOTS) return null;
      const lensPass = hasDepthSlot && depthMeta.inv_max > (depthMeta.inv_min ?? 0) &&
        (rackActive || depthMeta.focus_z > 0 || cam?.blur > 0.001);
      writeShotUniformSlot(baseSlot, {
        w, h, lensPass,
        // fsBase has no animated effects. Keep its inputs independent of
        // the layer clocks so changes in focus or camera alone invalidate it.
        seconds: 0,
        fadeMix: 1,
        shotSeed,
        texMode: 1,
        cam: cam || IDENTITY_CAM,
        backW: stillSlot.width,
        backH: stillSlot.height,
        rackActive,
        depthMeta,
        hasDepth: hasDepthSlot,
        pointer,
      });

      // Resolve valid visual layers and coalesce consecutive (atmo, light) pairs sharing the exact same mask/intensity/depth.
      resolvedLayers.length = 0;
      for (const layer of shotLayers || []) {
        const preset = layer.preset;
        const atmoId = ATMO_IDS[preset] || 0;
        const lightId = LIGHT_IDS[preset] || 0;
        const intensity = layer.intensity ?? 1;
        if ((!atmoId && !lightId) || !(intensity > 0.001)) continue;
        const maskModeName = layer.mode || "full_frame";
        const rawMaskMode = MASK_MODE_IDS[maskModeName] ?? 0;
        const is3dEmitter = is3dEmitterLayer(layer, shotRegions, hasDepthSlot);
        const maskMode = is3dEmitter ? 4 : rawMaskMode;
        let maskEntry = null;
        if (!is3dEmitter && rawMaskMode > 0 && layer.maskImages?.length) {
          maskEntry = syncMaskTexture(hostCanvas.ownerDocument, layer.maskImages, layer.feather, layer.maskUrls);
        }
        if (!is3dEmitter && rawMaskMode > 0 && !maskEntry) continue;
        const maskRefZ = layer.region_depth_m ?? 0;
        const anchor = resolveLayerAnchor(layer, rawMaskMode, shotProgress, shotT, shotRegions);
        const lightColor = lightId > 0 ? parseLightColor(layer.color) : null;
        const lightStyle = lightId > 0 ? resolveLayerLightStyle(layer) : null;
        const prev = resolvedLayers.length ? resolvedLayers[resolvedLayers.length - 1] : null;
        const canCoalesceWater = atmoId !== ATMO_IDS.water_reflection && prev?.atmoId !== ATMO_IDS.water_reflection;
        if (
          prev &&
          !is3dEmitter &&
          prev.maskMode !== 4 &&
          canCoalesceWater &&
          ((prev.atmoId > 0 && prev.lightId === 0 && atmoId === 0 && lightId > 0) ||
           (prev.lightId > 0 && prev.atmoId === 0 && atmoId > 0 && lightId === 0)) &&
          prev.maskMode === maskMode &&
          prev.maskEntry === maskEntry &&
          Math.abs(prev.intensity - intensity) < 1e-4 &&
          prev.maskRefZ === maskRefZ &&
          compatibleAnchors(prev, atmoId, anchor)
        ) {
          if (atmoId > 0) prev.atmoId = atmoId;
          if (lightId > 0) {
            prev.lightId = lightId;
            prev.lightColor = lightColor;
            prev.lightStyle = lightStyle;
          }
          if (!prev.anchor && anchor) prev.anchor = anchor;
          continue;
        }
        resolvedLayers.push({ atmoId, lightId, maskMode, maskEntry, intensity, maskRefZ, anchor, lightColor, lightStyle });
      }

      const reuse = baseMatches(rtA.baseState, stillSlot, depthSlot, prepSlot, pxRt.view, baseSlot);
      if (resolvedLayers.length > 1) rtA.baseState = null;
      if (!reuse) {
        const baseBind = getCachedBindGroup(stillSlot.view, null, depthView, null, null, bgView, null, normalAoView, null);
        // Borrow the first layer's scratch target until the lens resolves
        // into A. The cached result is always the finished, focused image.
        if (lensPass) scratchRt = syncRenderTarget(`${prefix}B`, w, h, "rgba16float");
        const baseOp = { pipeline: gpuBasePipeline, rtView: (scratchRt || rtA).view, pxView: pxRt.view, slot: baseSlot, bindGroup: baseBind };
        if (resolvedLayers.length <= 1) {
          baseOp.target = rtA;
          baseOp.state = { still: stillSlot.src, depth: depthSlot?.src, prep: prepSlot, pxView: pxRt.view };
        }
        passOps.push(baseOp);
        if (lensPass) {
          passOps.push({ pipeline: gpuLensPipeline, rtView: rtA.view, slot: baseSlot,
            bindGroup: getCachedBindGroup(scratchRt.view, null, null, null, null) });
        }
      }

      const airLights = resolvedLayers.filter(l => AIR_TINT[l.lightId])
        .sort((a, b) => b.intensity - a.intensity);
      const historyKey = !fading && !ptrLightActive ? temporalKey(resolvedLayers, hasDepthSlot) : null;
      const prev = temporalHistory;
      const dt = prev ? shotT - prev.time : -1;
      const continuous = historyKey !== null && prev?.host === hostCanvas && prev.key === historyKey &&
        dt >= 0 && dt <= 0.10 && baseMatches(prev, stillSlot, depthSlot, prepSlot, pxRt.view, baseSlot);
      const phase = continuous ? (prev.phase + (dt > 0 ? 1 : 0)) % 8 : 0;
      for (let li = 0; li < resolvedLayers.length; li++) {
        const item = resolvedLayers[li];
        const slot = nextSlot++;
        if (slot >= MAX_UNIFORM_SLOTS) return null;
        if (!scratchRt) scratchRt = syncRenderTarget(`${prefix}B`, w, h, "rgba16float");
        const dstRt = currentRt === rtA ? scratchRt : rtA;
        const useSceneSeg = (item.maskMode === 0 || item.maskMode === 4) && Boolean(sceneSeg);
        const boundMaskView = (item.maskMode > 0 && item.maskMode < 4) ? item.maskEntry?.view : (useSceneSeg ? sceneSeg?.view : null);
        const volumePass = item.atmoId === ATMO_IDS.fog || item.atmoId === ATMO_IDS.smoke;
        writeShotUniformSlot(slot, {
          w, h, volumePass,
          seconds: shotT,
          fadeMix: 1,
          shotSeed,
          texMode: 1,
          cam: cam || IDENTITY_CAM,
          backW: stillSlot.width,
          backH: stillSlot.height,
          cueTime: shotCueT,
          lightningCueTime: shotLightCueT,
          rackActive,
          atmoId: item.atmoId,
          lightId: item.lightId,
          depthMeta,
          hasDepth: hasDepthSlot,
          intensity: item.intensity,
          maskMode: item.maskMode,
          maskRefZ: item.maskRefZ,
          hasMask: Boolean(item.maskEntry),
          hasSceneSeg: useSceneSeg,
          layerAnchor: item.anchor,
          pointer,
          lightColor: item.lightColor,
          lightStyle: item.lightStyle,
          shotProgress,
        });
        if (item.atmoId) writeAirLights(slot, item, airLights, pointer);
        uniformFloats[slot * UNIFORM_SLOT_FLOATS + 125] = phase;
        // Bind MRT pxRt.view to frontBgTex (binding 8) so fsLayer reads precomputed parallax UV & metric depth in 1 load.
        let volumeView = null;
        if (volumePass) {
          // All layers and both shots consume this field before the next write.
          volumeView = syncRenderTarget("volume", Math.ceil(w / 2), Math.ceil(h / 2), "rgba16float").view;
          passOps.push({ pipeline: gpuVolumePipeline, rtView: volumeView, slot,
            bindGroup: getCachedBindGroup(null, null, null, null, null, null, pxRt.view) });
        }
        const layerBind = getCachedBindGroup(currentRt.view, stillSlot.view, depthView, volumeView, boundMaskView, bgView, pxRt.view, normalAoView, null);
        const pipeline = volumePass && !item.lightId ? gpuVolumeResolvePipeline : gpuLayerPipeline;
        passOps.push({ pipeline, rtView: dstRt.view, slot, bindGroup: layerBind });
        currentRt = dstRt;
      }
      if (historyKey !== null) {
        const last = passOps[passOps.length - 1];
        const index = continuous && dt > 0 ? 1 - prev.index : (prev?.index ?? 0);
        const target = syncRenderTarget(`temporal${index}`, w, h, "rgba16float");
        if (continuous && dt > 0) {
          uniformFloats[last.slot * UNIFORM_SLOT_FLOATS + 124] = Math.min(0.78, Math.exp(-dt * 13));
          passOps.push({ pipeline: gpuTemporalPipeline, rtView: target.view, slot: last.slot,
            bindGroup: getCachedBindGroup(currentRt.view, prev.view, null, null, null) });
        } else if (!continuous || prev.progress !== shotProgress) {
          // Seed directly without a copy or a read from an uninitialized texture.
          last.rtView = target.view;
        }
        const start = baseSlot * UNIFORM_SLOT_FLOATS;
        nextHistory = { host: hostCanvas, key: historyKey, time: shotT, progress: shotProgress, phase, index,
          view: target.view, still: stillSlot.src, depth: depthSlot?.src, prep: prepSlot, pxView: pxRt.view,
          words: uniformUints.slice(start, start + UNIFORM_STRUCT_BYTES / 4) };
        currentRt = target;
      }
      return { view: currentRt.view, pxView: pxRt.view, bloom: shotBloomStrength(resolvedLayers) };
    }

    const backLayers = fading ? (scene.backLayers ?? []) : (layers ?? []);
    const backT = fading ? Math.max(0, scene.backElapsed ?? 0) : Math.max(0, seconds);
    const backCueT = fading ? Math.max(0, scene.backCueElapsed ?? backT) : Math.max(0, scene?.cueElapsed ?? seconds);
    const backLightCueT = fading ? (scene.backLightningCueElapsed ?? -1) : (scene?.lightningCueElapsed ?? -1);
    const backSeed = fading ? (scene.backShotIndex ?? 0) : (scene?.shotIndex ?? 0);
    const backMeta = fading ? (scene.backDepthMeta ?? null) : scene?.depthMeta;
    const backRegions = fading ? (scene?.backRegionAssets ?? null) : (scene?.regionAssets ?? null);
    const backProgress = fading ? (scene.backProgress ?? -1) : (scene?.progress ?? -1);

    const finalBack = scheduleShot("back", stillBack, backDepth, backPrep, backMeta, backCam, backT, backCueT, backLightCueT, backSeed, backLayers, backRegions, backProgress, backNormal);
    if (!finalBack) return false;

    let finalFront = null;
    if (fading) {
      finalFront = scheduleShot("front", stillFront, frontDepth, frontPrep, scene?.depthMeta, scene?.cam, Math.max(0, seconds),
        Math.max(0, scene?.cueElapsed ?? seconds), scene?.lightningCueElapsed ?? -1, scene?.shotIndex ?? 0, layers ?? [], scene?.regionAssets ?? null, scene?.progress ?? -1, frontNormal);
      if (!finalFront) return false;
    }

    const transitionMode = fading ? (TRANSITION_MODE_IDS[scene?.transition] || 0) : 0;
    const transitionDir = ((scene?.shotIndex ?? 1) & 1) ? 1 : -1;
    const needComposite = fading || ptrLightActive;
    let presentSlot = -1;
    let presentBind = null;
    if (needComposite) {
      presentSlot = nextSlot++;
      if (presentSlot >= MAX_UNIFORM_SLOTS) return false;
      const activePresentRegions = fading ? (scene?.regionAssets ?? null) : backRegions;
      const activePresentStill = fading ? stillFront : stillBack;
      const activePresentMeta = fading ? scene?.depthMeta : backMeta;
      const presentSceneSeg = ptrLightActive && activePresentRegions?.length
        ? syncSceneRegionsTexture(hostCanvas.ownerDocument, activePresentRegions, activePresentMeta, activePresentStill?.width, activePresentStill?.height)
        : null;
      const presentLightTypes = { point: 0, sun: 1, moon: 2, spot: 3, fire: 4 };
      const presentLightStyle = ptrLightActive
        ? {
          levelId: presentLightTypes[pointer?.lightType] ?? 0,
          motionId: Number.isFinite(Number(pointer?.lightStrength)) ? Math.max(0.15, Math.min(1.0, Number(pointer.lightStrength))) : 0.55,
          hasStyle: true,
        }
        : null;
      writeShotUniformSlot(presentSlot, {
        w, h,
        seconds,
        fadeMix: fading ? Math.max(0, Math.min(1, scene?.fadeMix ?? 1)) : 1,
        texMode: fading ? 2 : 1,
        cam: scene?.cam || IDENTITY_CAM,
        backCam: fading ? (scene?.backCam || IDENTITY_CAM) : (scene?.cam || IDENTITY_CAM),
        backW: stillBack.width,
        backH: stillBack.height,
        frontW: stillFront?.width ?? stillBack.width,
        frontH: stillFront?.height ?? stillBack.height,
        depthMeta: activePresentMeta,
        hasDepth: fading ? Boolean(frontDepth) : Boolean(backDepth),
        backDepthMeta: backMeta,
        hasBackDepth: Boolean(backDepth),
        hasSceneSeg: Boolean(presentSceneSeg),
        pointer,
        lightStyle: presentLightStyle,
        transitionMode,
        transitionDir,
      });
      presentBind = getCachedBindGroup(
        finalBack.view,
        finalFront?.view || null,
        backPrep?.refinedDepth?.view || backDepth?.view,
        frontPrep?.refinedDepth?.view || frontDepth?.view,
        presentSceneSeg?.view || null,
        finalBack.pxView,
        finalFront?.pxView || null,
        backPrep?.normalAo?.view || backNormal?.view,
        frontPrep?.normalAo?.view || frontNormal?.view
      );
    }

    gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, nextSlot * UNIFORM_STRIDE);

    const swapView = ctx.getCurrentTexture().createView();
    for (let i = 0; i < passOps.length; i++) {
      const op = passOps[i];
      const colorAttachments = op.pxView
        ? [
          { view: op.rtView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" },
          { view: op.pxView, clearValue: { r: 0, g: 0, b: 0, a: -1 }, loadOp: "clear", storeOp: "store" },
        ]
        : [
          { view: op.rtView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" },
        ];
      const pass = encoder.beginRenderPass({ colorAttachments });
      pass.setPipeline(op.pipeline);
      pass.setBindGroup(0, op.bindGroup, [op.slot * UNIFORM_STRIDE]);
      pass.draw(3);
      pass.end();
    }

    let presentSourceView = finalBack.view;
    if (needComposite) {
      const compTarget = syncRenderTarget("compHdr", w, h, "rgba16float");
      const finalPass = encoder.beginRenderPass({
        colorAttachments: [{
          view: compTarget.view,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: "clear",
          storeOp: "store",
        }],
      });
      finalPass.setPipeline(gpuCompositeHdrPipeline);
      finalPass.setBindGroup(0, presentBind, [presentSlot * UNIFORM_STRIDE]);
      finalPass.draw(3);
      finalPass.end();
      presentSourceView = compTarget.view;
    }
    encodeMultiBloomPresent(encoder, presentSourceView, swapView, w, h, {
      bloomStrength: finalFront
        ? transitionBloom(finalBack.bloom, finalFront.bloom, transitionMode, scene.fadeMix)
        : finalBack.bloom,
      seconds,
    });
    gpuDevice.queue.submit([encoder.finish()]);

    temporalHistory = nextHistory;
    // Commit only after submission. A shot may abort while resolving its
    // other layers or the second side of a dissolve.
    for (const op of passOps) {
      if (!op.target) continue;
      const start = op.slot * UNIFORM_SLOT_FLOATS;
      const words = op.target.baseState?.words || new Uint32Array(UNIFORM_STRUCT_BYTES / 4);
      words.set(uniformUints.subarray(start, start + words.length));
      op.state.words = words;
      op.target.baseState = op.state;
    }
    presentCanvas(hostCanvas, gpuCanvas);
    return true;
  } finally {
    layerPassOps.length = 0;
    resolvedLayers.length = 0;
  }
}

// Plain shots need a GPU device but none of the HDR or depth pipelines.
let exportDevice;
export async function requireExportGPU(needsEffects) {
  if (needsEffects && !await probeWebGPU(undefined, {layers: true})) {
    throw new Error("WebGPU effects unavailable. Enable graphics acceleration and use HTTPS or localhost.");
  }
  if (!needsEffects && !gpuDevice && !exportDevice) {
    const adapter = await globalThis.navigator?.gpu?.requestAdapter();
    if (adapter) {
      const device = await adapter.requestDevice();
      exportDevice = device;
      device.lost.then(() => { if (exportDevice === device) exportDevice = null; });
    }
  }
  const device = gpuDevice || (!needsEffects && exportDevice);
  if (!device || device.adapterInfo?.isFallbackAdapter) {
    throw new Error("WebGPU is required for browser export. Enable graphics acceleration and use HTTPS or localhost.");
  }
  return {device, format: navigator.gpu.getPreferredCanvasFormat(), check() {
    if (gpuDevice !== device && exportDevice !== device) throw new Error("The WebGPU device was lost during export.");
  }};
}
