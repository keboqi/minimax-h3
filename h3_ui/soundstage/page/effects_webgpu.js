// WebGPU WGSL unified texture compositor, Depth Pro 2 volumetric/optical backend, and SAM-masked layer compositor.
// Automatically probed when navigator.gpu is available; falls back to Canvas 2D otherwise.

import {WGSL, WGSL_PREP} from "./effects_shaders.js";
import {
  AIR_TINT,
  ATMO_IDS,
  ATMO_NAME_BY_ID,
  EMITTER_LIGHT_IDS,
  LIGHT_COLOR_RGB,
  LIGHT_IDS,
  LIGHT_LEVEL_IDS,
  LIGHT_MOTION_IDS,
  LIGHT_NAME_BY_ID,
  MASK_MODE_IDS,
  TEMPORAL_ATMO_IDS,
  TEMPORAL_BLOCKED_LIGHT_IDS,
  TRANSITION_MODE_IDS,
  camMoves,
  clamp01,
  compatibleAnchors,
  evaluateLightTrack,
  is3dEmitterLayer,
  parallaxMotionActive,
  parseLightColor,
  pointerEngaged,
  presetBloomStrength,
  resolveLayerAnchor,
  resolveLayerLightStyle,
  resolveLayersBloomStrength,
  shotBloomStrength,
  transitionBloom,
} from "./effects_presets.js";

export {
  ATMO_IDS,
  LIGHT_COLOR_RGB,
  LIGHT_IDS,
  LIGHT_LEVEL_IDS,
  LIGHT_MOTION_IDS,
  TRANSITION_MODE_IDS,
  camMoves,
  evaluateLightTrack,
  is3dEmitterLayer,
  parseLightColor,
  pointerEngaged,
  presetBloomStrength,
  resolveLayersBloomStrength,
};

const UNIFORM_STRUCT_BYTES = 512;
const UNIFORM_STRIDE = 512;
const UNIFORM_SLOT_FLOATS = UNIFORM_STRIDE / 4;
const MAX_UNIFORM_SLOTS = 64;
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
// 3 fast once-per-shot GPU passes condition refinedDepth into a closed, cliff-sharpened rgba16float heightfield (<=960px):
// slot 1: mode=0 (unpack RG8 + disc max-dilate), slot 2: mode=1 (disc min-erode), slot 3: cliff-only step sharpen.
const PREP_WARP_STEPS = [
  [0, 0, 0, 0],
  [1, 0, 0, 0],
  [1, 0, 0, 0],
];
const PREP_NORMAL_BACK_SLOT = 1 + PREP_WARP_STEPS.length;
const PREP_NORMAL_FRONT_SLOT = PREP_NORMAL_BACK_SLOT + 1;
const POST_DOWN0_SLOT = PREP_NORMAL_FRONT_SLOT + 1;
const POST_DOWN1_SLOT = POST_DOWN0_SLOT + 1;
const POST_DOWN2_SLOT = POST_DOWN1_SLOT + 1;
const POST_UP1_SLOT = POST_DOWN2_SLOT + 1;
const POST_UP0_SLOT = POST_UP1_SLOT + 1;
const POST_PRESENT_SLOT = POST_UP0_SLOT + 1;
const MASK_SLOT = POST_PRESENT_SLOT + 1;
const PREP_UNIFORM_SLOTS = MASK_SLOT + 2;

let gpuState = "idle"; // "idle" | "probing" | "ready" | "unavailable"
let gpuDevice = null;
let liveInFlight = 0;
const MAX_LIVE_INFLIGHT = 2;
let gpuBindGroupLayout = null;
let compileOverlay = null;
let compileLayers = null;
let gpuHorizontalDepthPipeline = null;
let gpuPipeline = null;
let gpuBasePipeline = null;
let gpuLayerWarpPipeline = null;
let gpuLayerDofCompPipeline = null;
let gpuLensPipeline = null;
let gpuVolumePipeline = null;
let gpuVolumeResolvePipeline = null;
let gpuTemporalPipeline = null;
let temporalHistory = null;
let gpuLayerPipeline = null;
let gpuMainModule = null;
let gpuMainLayout = null;
const specializedLayerPipelines = new Map();
let gpuCompositeHdrPipeline = null;
let gpuPrepBindGroupLayout = null;
let gpuRefineDepthPipeline = null;
let gpuBakeNormalAoPipeline = null;
let gpuWarpDepthDownPipeline = null;
let gpuWarpDepthBlurPipeline = null;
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
let gpuMaskPipeline = null;
let segScratchA = null;
let segScratchB = null;
let probePromise = null;
let overlayPipelinePromise = null;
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
  backPlate: null,
  frontPlate: null,
};

// Names preserve base/temporal contents across frames. Evict only after submission:
// an encoded pass may still reference a view from the previous frame.
export class RenderTargetPool {
  constructor(budget = 384 * 1024 * 1024, allocate = createPrepTexture) {
    this.budget = budget;
    this.allocate = allocate;
    this.targets = new Map();
    this.bytes = 0;
  }

  release(name, target) {
    this.targets.delete(name);
    this.bytes -= target.bytes;
    if (temporalHistory?.view === target.view || temporalHistory?.pxView === target.view) temporalHistory = null;
    destroyTextureEntry(target);
  }

  acquire(name, width, height, format) {
    let target = this.targets.get(name);
    if (target && (target.width !== width || target.height !== height || target.format !== format)) {
      this.release(name, target);
      target = null;
    }
    if (!target) {
      target = this.allocate(width, height, format);
      target.bytes = width * height * (format === "rgba16float" ? 8 : 4);
      this.bytes += target.bytes;
    }
    this.targets.delete(name);
    this.targets.set(name, target);
    return target;
  }

  trim(limit = undefined) {
    const cap = limit === undefined ? Math.max(0, this.budget - totalAuxiliaryTextureBytes()) : limit;
    for (const [name, target] of this.targets) {
      if (this.bytes <= cap) break;
      this.release(name, target);
    }
  }
}

const renderTargets = new RenderTargetPool();

const parallaxPrepSlots = {
  back: null,
  front: null,
};
let warpScratchTarget = null;

const maskTextureCache = new Map();
const sceneSegTextureCache = new Map();
const bindGroupCache = new Map();
const prepBindGroupCache = new Map();
const sceneSegMemo = new WeakMap();
const maskArrayMemo = new WeakMap();
const layerPassOps = [];
const resolvedLayers = [];
const airLightsScratch = [];
const PRESENT_LIGHT_TYPES = { point: 0, sun: 1, moon: 2, spot: 3, fire: 4 };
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
  if (!view || (!bindGroupCache.size && !prepBindGroupCache.size)) return;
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
  airLightsScratch.length = 0;
  lastPostW = 0;
  lastPostH = 0;
  lastPostBloom = -1;
  lastPostSeconds = -1;
  clearSlotRecord(textureSlots);
  renderTargets.trim(0);
  clearSlotRecord(parallaxPrepSlots, destroyPrepSlot);
  destroyTextureEntry(warpScratchTarget);
  warpScratchTarget = null;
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

function createFragmentPipeline(device, layout, module, vsEntry, fsEntry, formats, blend = null, constants = {}) {
  return device.createRenderPipelineAsync({
    layout,
    vertex: { module, entryPoint: vsEntry },
    fragment: {
      module,
      entryPoint: fsEntry,
      constants,
      targets: formats.map((format) => (blend ? { format, blend } : { format })),
    },
    primitive: { topology: "triangle-list" },
  });
}

function getSpecializedLayerPipeline(hasAtmo, hasLight, hasDepth, allowCompile = true) {
  if (!gpuLayerPipeline) return null;
  const a = hasAtmo ? 1 : 0;
  const l = hasLight ? 1 : 0;
  const d = hasDepth ? 1 : 0;
  if (a === 1 && l === 1 && d === 1) return gpuLayerPipeline;
  const key = `${a}:${l}:${d}`;
  const entry = specializedLayerPipelines.get(key);
  if (entry?.pipeline) return entry.pipeline;
  if (!entry && allowCompile && gpuDevice && gpuMainModule && gpuMainLayout) {
    const device = gpuDevice;
    const rec = { pipeline: null };
    specializedLayerPipelines.set(key, rec);
    createFragmentPipeline(device, gpuMainLayout, gpuMainModule, "vs", "fsLayer", ["rgba16float"], null, {
      LAYER_ATMO_ACTIVE: a,
      LAYER_LIGHT_ACTIVE: l,
      LAYER_HAS_DEPTH: d,
    }).then((pipe) => {
      if (device === gpuDevice) rec.pipeline = pipe;
    }).catch(() => {
      if (specializedLayerPipelines.get(key) === rec) specializedLayerPipelines.delete(key);
    });
  }
  return gpuLayerPipeline;
}

function totalAuxiliaryTextureBytes() {
  let bytes = 0;
  for (const entry of maskTextureCache.values()) {
    bytes += (entry?.width || 0) * (entry?.height || 0); // r8unorm = 1 byte/px
  }
  for (const entry of sceneSegTextureCache.values()) {
    bytes += (entry?.width || 0) * (entry?.height || 0) * 4; // rgba8unorm = 4 bytes/px
  }
  return bytes;
}

function enforceGlobalVramCeiling() {
  const budget = renderTargets.budget;
  const auxBytes = totalAuxiliaryTextureBytes();
  renderTargets.trim(Math.max(64 * 1024 * 1024, budget - auxBytes));
}

async function ensureOverlayPipeline() {
  if (gpuPipeline) return true;
  if (!compileOverlay || gpuState !== "ready") return false;
  if (!overlayPipelinePromise) {
    const device = gpuDevice;
    overlayPipelinePromise = compileOverlay().catch(err => {
      if (device === gpuDevice) {
        console.warn("[SoundStage WebGPU] overlay compilation failed:", err);
        overlayPipelinePromise = null;
      }
      return false;
    });
  }
  return overlayPipelinePromise;
}

async function ensureLayerPipelines() {
  if (gpuBasePipeline && gpuLayerPipeline && gpuCompositeHdrPipeline) return true;
  if (!compileLayers || gpuState !== "ready") return false;
  if (!layerPipelinesPromise) {
    const device = gpuDevice;
    layerPipelinesPromise = compileLayers().catch(err => {
      if (device === gpuDevice) {
        console.warn("[SoundStage WebGPU] layer compilation failed:", err);
        layerPipelinesPromise = null;
      }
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
    } else if (!layers && !gpuPipeline && onChange) {
      probeListeners.add(onChange);
    }
    return layers ? ensureLayerPipelines() : ensureOverlayPipeline();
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
    const eagerOverlay = !layers;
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

        // Skip compiling the legacy overlay-only shader when still-backed layer pipelines are requested;
        // it is never used by export or still-backed playback and costs seconds of shader compilation.
        const pipeline = eagerOverlay
          ? await createFragmentPipeline(device, layout, module, "vs", "fs", [gpuFormat], null, { OVERLAY_ONLY: 1 })
          : null;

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
        for (let idx = 0; idx < PREP_WARP_STEPS.length; idx++) {
          const base = (idx + 1) * (PREP_UNIFORM_STRIDE / 4);
          prepUniformFloats[base + 0] = PREP_WARP_STEPS[idx][0];
          prepUniformFloats[base + 1] = PREP_WARP_STEPS[idx][1];
          prepUniformFloats[base + 2] = PREP_WARP_STEPS[idx][2];
          prepUniformFloats[base + 3] = PREP_WARP_STEPS[idx][3];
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
          liveInFlight = 0;
          gpuBindGroupLayout = null;
          compileOverlay = null;
          compileLayers = null;
          gpuMaskPipeline = null;
          gpuHorizontalDepthPipeline = null;
          gpuPipeline = null;
          gpuBasePipeline = null;
          gpuLayerWarpPipeline = null;
          gpuLayerDofCompPipeline = null;
          gpuLensPipeline = null;
          gpuVolumePipeline = null;
          gpuVolumeResolvePipeline = null;
          gpuTemporalPipeline = null;
          gpuLayerPipeline = null;
          gpuMainModule = null;
          gpuMainLayout = null;
          specializedLayerPipelines.clear();
          gpuCompositeHdrPipeline = null;
          gpuPrepBindGroupLayout = null;
          gpuRefineDepthPipeline = null;
          gpuBakeNormalAoPipeline = null;
          gpuWarpDepthDownPipeline = null;
          gpuWarpDepthBlurPipeline = null;
          gpuBloomDownPipeline = null;
          gpuBloomUpPipeline = null;
          gpuPostPresentPipeline = null;
          gpuPrepUniformBuffer = null;
          overlayPipelinePromise = null;
          layerPipelinesPromise = null;
          gpuUniformBuffer = null;
          gpuSampler = null;
          configuredCanvases = new WeakSet();
          gpuState = "unavailable";
          notifyProbeListeners({ clear: true });
        });

        gpuDevice = device;
        gpuBindGroupLayout = bindGroupLayout;
        gpuMainModule = module;
        gpuMainLayout = layout;
        gpuPipeline = pipeline;
        gpuPrepBindGroupLayout = prepBindGroupLayout;
        compileOverlay = async () => {
          const overlayPipe = await createFragmentPipeline(device, layout, module, "vs", "fs", [gpuFormat], null, { OVERLAY_ONLY: 1 });
          if (gpuDevice !== device) return false;
          gpuPipeline = overlayPipe;
          notifyProbeListeners({ clear: true });
          return true;
        };
        compileLayers = async () => {
          const prepModule = device.createShaderModule({ code: WGSL_PREP });
          const [
            maskPipeline,
            basePipeline, layerWarpPipeline, layerDofCompPipeline, layerPipeline, compositeHdrPipeline, lensPipeline, volumePipeline, volumeResolvePipeline, temporalPipeline,
            horizontalDepthPipeline, refineDepthPipeline, bakeNormalAoPipeline, warpDepthDownPipeline, warpDepthBlurPipeline, bloomDownPipeline, bloomUpPipeline, postPresentPipeline,
          ] = await Promise.all([
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsMask", ["r8unorm"]),
            createFragmentPipeline(device, layout, module, "vs", "fsBase", ["rgba16float", "rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsLayerWarp", ["rgba16float", "rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsLayerDofComposite", ["rgba16float", "rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsLayer", ["rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsComposite", ["rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsLens", ["rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsVolume", ["rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsVolumeResolve", ["rgba16float"]),
            createFragmentPipeline(device, layout, module, "vs", "fsTemporal", ["rgba16float"]),
            ...[0, 1].map(axis => createFragmentPipeline(device, prepLayout, prepModule, "vsPrep",
              "fsRefineDepth", ["rgba8unorm"], null, { DEPTH_AXIS: axis })),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBakeNormalAo", ["rgba8unorm"]),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsWarpDepthDown", ["rgba16float"]),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsWarpDepthBlur", ["rgba16float"]),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBloomDown", ["rgba16float"]),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsBloomUp", ["rgba16float"], ADDITIVE_RGB_BLEND),
            createFragmentPipeline(device, prepLayout, prepModule, "vsPrep", "fsPostPresent", [gpuFormat]),
          ]);

          if (gpuDevice !== device) return false;
          gpuMaskPipeline = maskPipeline;
          gpuBasePipeline = basePipeline;
          gpuLayerWarpPipeline = layerWarpPipeline;
          gpuLayerDofCompPipeline = layerDofCompPipeline;
          gpuLensPipeline = lensPipeline;
          gpuVolumePipeline = volumePipeline;
          gpuVolumeResolvePipeline = volumeResolvePipeline;
          gpuTemporalPipeline = temporalPipeline;
          gpuLayerPipeline = layerPipeline;
          gpuCompositeHdrPipeline = compositeHdrPipeline;
          gpuHorizontalDepthPipeline = horizontalDepthPipeline;
          gpuRefineDepthPipeline = refineDepthPipeline;
          gpuBakeNormalAoPipeline = bakeNormalAoPipeline;
          gpuWarpDepthDownPipeline = warpDepthDownPipeline;
          gpuWarpDepthBlurPipeline = warpDepthBlurPipeline;
          gpuBloomDownPipeline = bloomDownPipeline;
          gpuBloomUpPipeline = bloomUpPipeline;
          gpuPostPresentPipeline = postPresentPipeline;
          notifyProbeListeners({ clear: true });
          return true;
        };
        gpuPrepUniformBuffer = prepUniformBuffer;
        gpuUniformBuffer = uniformBuffer;
        gpuSampler = sampler;
        gpuDummyView = dummyView;
        gpuDummyDepthView = dummyDepthView;
        gpuDummyMaskView = dummyMaskView;
        gpuDummyNormalAoView = dummyNormalAoView;
        gpuState = "ready";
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
  if (!ok) return false;
  return layers ? ensureLayerPipelines() : ensureOverlayPipeline();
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

function syncPlateTexture(name, img, src) {
  return syncImageSlot(name, name === "backPlate" ? "frontPlate" : "backPlate", img, src);
}

function syncDepthLayerPack(prefix, pack) {
  if (!pack || !pack.depthImg || !pack.layers?.length) return null;
  const otherPrefix = prefix === "back" ? "front" : "back";
  const depthSlot = syncImageSlot(`${prefix}LDepth`, `${otherPrefix}LDepth`, pack.depthImg, pack.depthSrc);
  if (!depthSlot) return null;
  const layerSlots = [];
  for (let i = 0; i < pack.layers.length; i++) {
    const entry = pack.layers[i];
    const slot = syncImageSlot(`${prefix}L${i}`, `${otherPrefix}L${i}`, entry.img, entry.src);
    if (!slot) return null;
    layerSlots.push({ slot, dMin: entry.dMin, dMax: entry.dMax, dMed: entry.dMed });
  }
  return { key: pack.key, depthSlot, layers: layerSlots };
}

function createPrepTexture(width, height, format = "rgba8unorm") {
  const texture = gpuDevice.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  return { texture, view: texture.createView(), width, height, format };
}

function syncWarpScratch(width, height, format = "rgba16float") {
  if (warpScratchTarget && warpScratchTarget.width === width && warpScratchTarget.height === height && warpScratchTarget.format === format) {
    return warpScratchTarget;
  }
  destroyTextureEntry(warpScratchTarget);
  warpScratchTarget = createPrepTexture(width, height, format);
  return warpScratchTarget;
}

// One-time per-shot GPU prepass (pure Depth + Normals, zero SAM / zero AI background):
// 1) RGB + MoGe-3 normal-guided bilateral edge snapping (fsRefineDepth)
// 2) Precomputed multi-scale normal + 8-direction curvature AO (fsBakeNormalAo)
// 3) Morphological closing + cliff-only step-sharpened POM heightfield (fsWarpDepthDown + fsWarpDepthBlur, <=960px rgba16float)
function syncParallaxPrep(name, stillSlot, depthSlot, depthMeta, { normalSlot = null, encoder = null } = {}) {
  if (!stillSlot || !depthSlot || !gpuRefineDepthPipeline || !gpuBakeNormalAoPipeline || !gpuWarpDepthDownPipeline || !gpuWarpDepthBlurPipeline) {
    return null;
  }
  const otherName = name === "back" ? "front" : "back";
  const invMin = Number(depthMeta?.inv_min ?? 0);
  const invMax = Number(depthMeta?.inv_max ?? 1);
  const fPxNorm = (depthMeta?.f_px && depthMeta?.width && depthMeta?.height)
    ? depthMeta.f_px / Math.max(depthMeta.width, depthMeta.height)
    : 1.1;
  // 2.5D & DoF geometry depends purely on the still + depth + normals (independent of SAM masks).
  const refinedKey = `${stillSlot.src}|${depthSlot.src}|${stillSlot.width}x${stillSlot.height}|${depthSlot.width}x${depthSlot.height}|n:${normalSlot?.src || ""}`;
  if (parallaxPrepSlots[name]?.refinedKey !== refinedKey && parallaxPrepSlots[otherName]?.refinedKey === refinedKey) {
    [parallaxPrepSlots[name], parallaxPrepSlots[otherName]] = [parallaxPrepSlots[otherName], parallaxPrepSlots[name]];
  }
  const normalKey = `${refinedKey}|${invMin.toFixed(5)}:${invMax.toFixed(5)}:${fPxNorm.toFixed(4)}`;

  let slot = parallaxPrepSlots[name];
  const needRefine = slot?.refinedKey !== refinedKey;
  const needNormal = needRefine || slot?.normalKey !== normalKey;
  const needBgNow = Boolean(needRefine || needNormal || !slot?.bgReady);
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
    prepNormalScratch[7] = normalSlot ? 1 : 0;
    gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, metaSlotIdx * PREP_UNIFORM_STRIDE, prepNormalScratch);
  }
  if (needRefine) {
    // needRefine implies needNormal, so the normal target is scratch until the bake.
    const normView = normalSlot?.view || null;
    runPass(gpuHorizontalDepthPipeline, normalAo.view, getCachedPrepBindGroup(stillSlot.view, depthSlot.view, normView), metaSlotIdx);
    runPass(gpuRefineDepthPipeline, refinedDepth.view, getCachedPrepBindGroup(stillSlot.view, normalAo.view, normView), metaSlotIdx);
  }
  if (needNormal) {
    runPass(gpuBakeNormalAoPipeline, normalAo.view, getCachedPrepBindGroup(stillSlot.view, refinedDepth.view, normalSlot?.view || null), metaSlotIdx);
  }
  if (needBgNow) {
    const warpScale = Math.min(1.0, 960 / Math.max(1, stillSlot.width, stillSlot.height));
    const warpW = Math.max(32, Math.round(stillSlot.width * warpScale));
    const warpH = Math.max(32, Math.round(stillSlot.height * warpScale));
    if (!bg || bg.width !== warpW || bg.height !== warpH || bg.format !== "rgba16float") {
      destroyTextureEntry(bg);
      bg = createPrepTexture(warpW, warpH, "rgba16float");
    }
    const scratch = syncWarpScratch(warpW, warpH, "rgba16float");
    // 3 fast once-per-shot passes at <=960px: dilate (refinedDepth->bg) -> erode (bg->scratch) -> cliff-sharpen (scratch->bg).
    const fromDepth = getCachedPrepBindGroup(refinedDepth.view, null, null);
    const fromBg = getCachedPrepBindGroup(bg.view, null, null);
    const fromScratch = getCachedPrepBindGroup(scratch.view, null, null);
    runPass(gpuWarpDepthDownPipeline, bg.view, fromDepth, 1);
    runPass(gpuWarpDepthDownPipeline, scratch.view, fromBg, 2);
    runPass(gpuWarpDepthBlurPipeline, bg.view, fromScratch, 3);
    bgReady = true;
  }
  if (ownEncoder) {
    gpuDevice.queue.submit([cmd.finish()]);
  }

  slot = parallaxPrepSlots[name] = { refinedKey, normalKey, refinedDepth, normalAo, bg, bgReady };
  return slot;
}

function syncRenderTarget(name, width, height, format = "rgba8unorm") {
  return renderTargets.acquire(name, width, height, format);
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
  if (readyMasks.length === 1 && first.naturalWidth === mw && first.naturalHeight === mh) {
    uploadSource = first;
  } else {
    if (!maskScratchA) {
      maskScratchA = hostDoc.createElement("canvas").getContext("2d");
    }
    if (!maskScratchA) return null;
    ensureCanvasSize(maskScratchA.canvas, mw, mh);
    maskScratchA.clearRect(0, 0, mw, mh);
    for (const img of readyMasks) {
      maskScratchA.drawImage(img, 0, 0, mw, mh);
    }
    uploadSource = maskScratchA.canvas;

  }

  const texture = gpuDevice.createTexture({
    size: [mw, mh],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  gpuDevice.queue.copyExternalImageToTexture({ source: uploadSource }, { texture }, [mw, mh]);
  const source = { texture, view: texture.createView() };
  const entry = createPrepTexture(mw, mh, "r8unorm");
  const sigma = Math.max(0, fVal * Math.max(mw, mh) / 1280);
  const scratch = sigma > 0 ? createPrepTexture(mw, mh, "r8unorm") : null;
  const encoder = gpuDevice.createCommandEncoder();
  const filter = (input, output, axis) => {
    const offset = (MASK_SLOT + axis) * PREP_UNIFORM_STRIDE;
    gpuDevice.queue.writeBuffer(gpuPrepUniformBuffer, offset, new Float32Array([sigma, axis]));
    const pass = encoder.beginRenderPass({ colorAttachments: [{
      view: output.view, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0],
    }] });
    pass.setPipeline(gpuMaskPipeline);
    pass.setBindGroup(0, getCachedPrepBindGroup(input.view), [offset]);
    pass.draw(3);
    pass.end();
  };
  filter(source, scratch || entry, 0);
  if (scratch) filter(scratch, entry, 1);
  gpuDevice.queue.submit([encoder.finish()]);
  destroyTextureEntry(source);
  destroyTextureEntry(scratch);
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
  // Preserve SAM hair and clothing edges. The same texture serves coverage
  // and lighting, so there is no second copy of every character mask.
  const actors = prepared.filter(p => p.isCharacter);
  const scale = Math.min(1, (actors.length ? 1920 : 640) / Math.max(1, baseW, baseH));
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
  // R is quantized to eight bits. Characters on one plane share a projection.
  const planes = [...new Set(actors.map(p => Math.round(p.uSeg * 255) / 255))].reverse();
  const entry = { texture, view: texture.createView(), width: sw, height: sh, planes };
  sceneSegTextureCache.set(key, entry);
  sceneSegMemo.set(regionAssets, { ...memoFields, entry });
  let bytes = 0;
  for (const item of sceneSegTextureCache.values()) bytes += item.width * item.height * 4;
  while (sceneSegTextureCache.size > MAX_SCENE_SEG_CACHE || (bytes > 48 * 1024 * 1024 && sceneSegTextureCache.size > 2)) {
    const oldest = sceneSegTextureCache.keys().next().value;
    const old = sceneSegTextureCache.get(oldest);
    bytes -= old.width * old.height * 4;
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
  hostCanvas?.parentElement?.classList?.remove("gpu-full-scene");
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
  hostCanvas?.parentElement?.classList?.remove("gpu-full-scene");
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

function writeDepthUniforms(baseFloatIdx, meta, hasDepth, hasPlate = false) {
  const valid = Boolean(hasDepth && meta && (meta.inv_max ?? 0) > (meta.inv_min ?? 0));
  uniformFloats[baseFloatIdx + 0] = valid ? (hasPlate ? 2 : 1) : 0;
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
  depthMeta = null, hasDepth = false, hasPlate = false, backDepthMeta = null, hasBackDepth = false, hasBackPlate = false,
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

  writeDepthUniforms(b + 32, depthMeta, hasDepth, hasPlate);
  writeDepthUniforms(b + 52, backDepthMeta, hasBackDepth, hasBackPlate);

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

function scaleTargetDims(w, h, back, front, texMode, layerCount = 0) {
  if (texMode) {
    const stillMax = Math.max(back?.width || 0, back?.height || 0, front?.width || 0, front?.height || 0);
    const baseMax = Math.max(1600, stillMax);
    const maxDim = layerCount >= 3 ? Math.min(1600, baseMax) : Math.min(1920, baseMax);
    const rawDpr = globalThis.devicePixelRatio || 1;
    const dprCap = layerCount >= 3 ? Math.min(rawDpr, 1.25) : Math.min(rawDpr, 1.5);
    const ratio = Math.min(dprCap, maxDim / Math.max(1, w, h));
    return [Math.max(1, Math.round(w * ratio)), Math.max(1, Math.round(h * ratio))];
  }
  const rawDpr = globalThis.devicePixelRatio || 1;
  const ratio = Math.min(Math.min(rawDpr, 1.5), 1600 / Math.max(1, w, h));
  return [Math.max(1, Math.round(w * ratio)), Math.max(1, Math.round(h * ratio))];
}

function presentCanvas(hostCanvas, gpuCanvas, fullScene = false) {
  if (gpuCanvas.style.visibility !== "visible") gpuCanvas.style.visibility = "visible";
  if (hostCanvas.style && hostCanvas.style.visibility !== "hidden") hostCanvas.style.visibility = "hidden";
  hostCanvas?.parentElement?.classList?.toggle("gpu-full-scene", Boolean(fullScene));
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
  const backPlateImg = fading ? (scene?.backPlateImage ?? null) : (scene?.plateImage ?? null);
  const frontPlateImg = fading ? (scene?.plateImage ?? null) : null;
  const backPlateSrc = readyStill(backPlateImg);
  const frontPlateSrc = readyStill(frontPlateImg);
  const backLayerPack = fading ? (scene?.backDepthLayers ?? null) : (scene?.depthLayers ?? null);
  const frontLayerPack = fading ? (scene?.depthLayers ?? null) : null;
  return {
    backDepthImg, frontDepthImg, backDepthSrc, frontDepthSrc,
    backDepthMeta, frontDepthMeta, hasBackDepth, hasFrontDepth,
    backNormalImg, frontNormalImg, backNormalSrc, frontNormalSrc,
    backPlateImg, frontPlateImg, backPlateSrc, frontPlateSrc,
    backLayerPack, frontLayerPack,
  };
}

function syncShotTextures(scene, fading, backSrc, frontSrc, depthState) {
  let back = null, front = null, backDepth = null, frontDepth = null, backNormal = null, frontNormal = null, backPlate = null, frontPlate = null;
  let backLayersPack = null, frontLayersPack = null;
  try {
    back = syncStillTexture("back", scene.stillBack, backSrc);
    if (!back) return null;
    if (depthState.hasBackDepth) {
      backDepth = syncDepthTexture("backDepth", depthState.backDepthImg, depthState.backDepthSrc);
    }
    if (depthState.backNormalSrc) {
      backNormal = syncNormalTexture("backNormal", depthState.backNormalImg, depthState.backNormalSrc);
    }
    if (depthState.backLayerPack && depthState.hasBackDepth) {
      backLayersPack = syncDepthLayerPack("back", depthState.backLayerPack);
    } else if (depthState.backPlateSrc) {
      backPlate = syncPlateTexture("backPlate", depthState.backPlateImg, depthState.backPlateSrc);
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
      if (depthState.frontLayerPack && depthState.hasFrontDepth) {
        frontLayersPack = depthState.frontLayerPack.key === depthState.backLayerPack?.key && backLayersPack
          ? backLayersPack
          : syncDepthLayerPack("front", depthState.frontLayerPack);
      } else if (depthState.frontPlateSrc) {
        frontPlate = depthState.frontPlateSrc === depthState.backPlateSrc && backPlate
          ? backPlate
          : syncPlateTexture("frontPlate", depthState.frontPlateImg, depthState.frontPlateSrc);
      }
    }
  } catch {
    return null;
  }
  return { back, front, backDepth, frontDepth, backNormal, frontNormal, backPlate, frontPlate, backLayersPack, frontLayersPack };
}

function syncShotPrepPair(
  back, front, backDepth, frontDepth, backDepthMeta, frontDepthMeta,
  backNormal, frontNormal, encoder
) {
  let backPrep = null;
  let frontPrep = null;
  if (back && backDepth) {
    backPrep = syncParallaxPrep("back", back, backDepth, backDepthMeta, { normalSlot: backNormal, encoder });
  }
  if (front && frontDepth) {
    frontPrep = front === back && frontDepth === backDepth && frontNormal === backNormal && frontDepthMeta === backDepthMeta && backPrep?.bgReady
      ? backPrep
      : syncParallaxPrep("front", front, frontDepth, frontDepthMeta, { normalSlot: frontNormal, encoder });
  }
  return { backPrep, frontPrep };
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
  if (gpuState !== "ready" || !gpuDevice) return false;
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

  if (backSrc && !gpuBasePipeline) {
    ensureLayerPipelines();
    return false;
  }
  if (!gpuPipeline) {
    ensureOverlayPipeline();
    return false;
  }
  // All still-backed frames use the layer graph. This pipeline only draws transparent overlays.
  temporalHistory = null;
  [w, h] = scaleTargetDims(w, h, null, null, 0);
  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;
  const encoder = gpuDevice.createCommandEncoder();
  const fadeMix = fading ? Math.max(0, Math.min(1, scene?.fadeMix ?? 1)) : 1;
  writeShotUniformSlot(0, {
    w, h,
    seconds,
    backSeconds: scene?.backElapsed ?? 0,
    fadeMix,
    shotSeed: scene?.shotIndex ?? 0,
    backShotSeed: scene?.backShotIndex ?? 0,
    cam: scene?.cam || IDENTITY_CAM,
    backCam: scene?.backCam || IDENTITY_CAM,
    cueTime: scene?.cueElapsed ?? seconds,
    backCueTime: scene?.backCueElapsed ?? (scene?.backElapsed ?? 0),
    lightningCueTime: scene?.lightningCueElapsed ?? -1,
    backLightningCueTime: scene?.backLightningCueElapsed ?? -1,
    rackActive: Boolean(scene?.rackActive),
    backRackActive: Boolean(scene?.backRackActive),
    atmoId,
    lightId,
    backAtmoId,
    backLightId,
    pointer: scene?.pointer,
    shotProgress: scene?.progress ?? -1,
  });
  gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, UNIFORM_STRUCT_BYTES);

  const bindGroup = getCachedBindGroup();
  const swapView = ctx.getCurrentTexture().createView();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: swapView,
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.setPipeline(gpuPipeline);
  pass.setBindGroup(0, bindGroup, [0]);
  pass.draw(3);
  pass.end();
  gpuDevice.queue.submit([encoder.finish()]);

  presentCanvas(hostCanvas, gpuCanvas, false);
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

const LEVEL_AIR_GAIN = [1, 0.68, 1.28, 1.48];

// Resolve after coalescing so atmospheric illumination is independent of
// layer order. Masked lights may illuminate only their own masked volume.
function writeAirLights(slot, item, lights, pointer) {
  const base = slot * UNIFORM_SLOT_FLOATS;
  let n = 0;
  for (let i = 0; i < lights.length; i++) {
    const light = lights[i];
    if (light.maskMode !== 0 && light.maskMode !== 4 &&
        (light.maskMode !== item.maskMode || light.maskEntry !== item.maskEntry)) continue;
    const b = base + 108 + n * 8;
    const style = light.lightStyle;
    const gain = Math.min(1, light.intensity) * (LEVEL_AIR_GAIN[style?.levelId ?? 0] ?? 1);
    const color = light.lightColor || AIR_TINT[light.lightId];
    uniformFloats[b] = light.anchor?.u ?? -1;
    uniformFloats[b + 1] = light.anchor?.v ?? -1;
    uniformFloats[b + 2] = light.anchor?.z ?? 0;
    uniformFloats[b + 3] = light.lightId;
    uniformFloats[b + 4] = color[0] * gain;
    uniformFloats[b + 5] = color[1] * gain;
    uniformFloats[b + 6] = color[2] * gain;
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
  if (!layers.length) return null;
  let useful = false;
  let sig = "";
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    if (l.atmoId && !TEMPORAL_ATMO_IDS.has(l.atmoId)) return null;
    if (l.lightId && TEMPORAL_BLOCKED_LIGHT_IDS.has(l.lightId)) return null;
    useful ||= Boolean(l.atmoId) || (hasDepth && EMITTER_LIGHT_IDS.has(l.lightId));
    const mId = l.maskEntry ? viewIdOf(l.maskEntry.view) : 0;
    const a = l.anchor;
    const c = l.lightColor;
    const st = l.lightStyle;
    sig += `${i ? ";" : ""}${l.atmoId},${l.lightId},${l.intensity},${l.maskMode},${mId},${l.maskRefZ},` +
      `${a ? `${a.u}:${a.v}:${a.z}` : ""},` +
      `${c ? `${c[0]}:${c[1]}:${c[2]}` : ""},` +
      `${st ? `${st.levelId}:${st.motionId}:${st.typeId}` : ""}`;
  }
  return useful ? sig : null;
}

// The base pass writes both the focused still and its parallax map into A
// and Px. Multi-layer shots ping-pong across B and C so A stays intact across
// frames regardless of layer count. Texture slots can be re-uploaded in place,
// so view identity alone is unsafe.
function baseMatches(state, still, depth, prep, pxView, slot, plate = null, layersKey = "", allowMotion = false) {
  if (!state || state.still !== still.src || state.depth !== depth?.src ||
      state.prep !== prep || state.pxView !== pxView || state.plate !== (plate?.src || "") ||
      (state.layersKey || "") !== layersKey) return false;
  const start = slot * UNIFORM_SLOT_FLOATS;
  for (let i = 0; i < state.words.length; i++) {
    if (state.words[i] === uniformUints[start + i]) continue;
    if (!allowMotion) return false;
    // Only small camera changes are reprojectable. Focus, shake and all other inputs must match.
    const tolerance = i === 8 || i === 9 || i === 20 ? 0.015 :
      i === 10 ? 0.025 : i === 100 || i === 101 ? 0.12 : 0;
    if (!tolerance || Math.abs(state.floats[i] - uniformFloats[start + i]) > tolerance) return false;
  }
  return true;
}

// Resolve masks and coalesce adjacent compatible atmosphere/light pairs before
// computing the temporal key. The scratch list is consumed one shot at a time.
function resolveVisualLayers(hostDoc, shotLayers, shotRegions, hasDepthSlot, shotProgress, shotT) {
  resolvedLayers.length = 0;
  let hasAnyAtmo = false;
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
      maskEntry = syncMaskTexture(hostDoc, layer.maskImages, layer.feather, layer.maskUrls);
    }
    if (!is3dEmitter && rawMaskMode > 0 && !maskEntry) continue;
    if (atmoId > 0) hasAnyAtmo = true;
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
  return hasAnyAtmo;
}

// A and Px form one cache entry. A contains linear HDR color after lens
// resolve. Px stores the matching source coordinates and metric depth.
function scheduleFocusedBase(passOps, {
  prefix, w, h, baseSlot, allocSlot, diagnostic, cam, pointer, shotSeed, rackActive,
  stillSlot, depthSlot, prepSlot, depthMeta, depthView, bgView, normalAoView, plateSlot, layerPackSlot,
  hostCanvas, historyKey, prev, dt,
}) {
  const hasDepthSlot = Boolean(depthSlot);
  const useLayered = Boolean(!diagnostic && hasDepthSlot && layerPackSlot && gpuLayerWarpPipeline && gpuLayerDofCompPipeline && layerPackSlot.layers?.length >= 2);
  const hasPlateSlot = Boolean(!useLayered && hasDepthSlot && plateSlot);
  const layersKey = useLayered ? layerPackSlot.key : "";
  const lensPass = !diagnostic && hasDepthSlot && depthMeta.inv_max > (depthMeta.inv_min ?? 0) &&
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
    hasPlate: hasPlateSlot,
    pointer,
  });

  const baseOffset = baseSlot * UNIFORM_SLOT_FLOATS;
  uniformFloats[baseOffset + 124] = 0;
  uniformFloats[baseOffset + 125] = diagnostic;
  uniformFloats[baseOffset + 126] = 0;

  const rtA = syncRenderTarget(`${prefix}A`, w, h, "rgba16float");
  let pxIndex = rtA.baseState?.pxIndex ?? 0;
  let pxRt = syncRenderTarget(`${prefix}Px${pxIndex}`, w, h, "rgba16float");
  let rtB = null;
  const reuse = baseMatches(rtA.baseState, stillSlot, depthSlot, prepSlot, pxRt.view, baseSlot, useLayered ? null : plateSlot, layersKey);
  const continuous = historyKey !== null && prev?.host === hostCanvas && prev.key === historyKey &&
    dt >= 0 && dt <= 0.10 && baseMatches(prev, stillSlot, depthSlot, prepSlot, pxRt.view, baseSlot, useLayered ? null : plateSlot, layersKey, dt > 0);
  const reproject = continuous && !reuse && dt > 0;
  if (reproject) {
    // Preserve the previous frame's source UV and depth while fsBase writes the next map.
    pxIndex = 1 - pxIndex;
    pxRt = syncRenderTarget(`${prefix}Px${pxIndex}`, w, h, "rgba16float");
  }
  if (!reuse) {
    const nextState = {
      pxIndex, still: stillSlot.src, depth: depthSlot?.src, prep: prepSlot, pxView: pxRt.view,
      plate: useLayered ? "" : (plateSlot?.src || ""), layersKey,
    };
    if (useLayered) {
      // Clean deterministic 2–3 layer path: smooth cliff-free warp + per-pixel premultiplied-alpha DoF + Over composite.
      const count = layerPackSlot.layers.length;
      rtB = syncRenderTarget(`${prefix}B`, w, h, "rgba16float");
      const rtLay = syncRenderTarget(`${prefix}Lay`, w, h, "rgba16float");
      const pxLay = syncRenderTarget(`${prefix}PxLay`, w, h, "rgba16float");
      const pxScratch = syncRenderTarget(`${prefix}PxTmp`, w, h, "rgba16float");
      // Choose starting accumulator so the final layer ALWAYS lands in (rtA, pxRt) with zero copy pass.
      let accRt = (count % 2 === 1) ? rtA : rtB;
      let accPx = (count % 2 === 1) ? pxRt : pxScratch;
      let altRt = (accRt === rtA) ? rtB : rtA;
      let altPx = (accPx === pxRt) ? pxScratch : pxRt;
      const baseWords = uniformUints.slice(baseOffset, baseOffset + UNIFORM_SLOT_FLOATS);

      for (let li = 0; li < count; li++) {
        const entry = layerPackSlot.layers[li];
        const lSlot = allocSlot();
        if (lSlot < 0) break;
        const lOff = lSlot * UNIFORM_SLOT_FLOATS;
        uniformUints.set(baseWords, lOff);
        // u.airLights[0] starts at float offset 108: (layerIdx, dMin, dMax, flags)
        const flags = (lensPass ? 1 : 0) | (li === 0 ? 2 : 0);
        uniformFloats[lOff + 108] = li;
        uniformFloats[lOff + 109] = entry.dMin;
        uniformFloats[lOff + 110] = entry.dMax;
        uniformFloats[lOff + 111] = flags;

        const warpBind = getCachedBindGroup(
          entry.slot.view, null, layerPackSlot.depthSlot.view, null, null, null, null, normalAoView, null
        );
        passOps.push({
          pipeline: gpuLayerWarpPipeline,
          rtView: rtLay.view,
          pxView: pxLay.view,
          slot: lSlot,
          bindGroup: warpBind,
        });
        const compBind = getCachedBindGroup(
          rtLay.view, li === 0 ? null : altRt.view, pxLay.view, li === 0 ? null : altPx.view, null, null, null, normalAoView, null
        );
        const compOp = {
          pipeline: gpuLayerDofCompPipeline,
          rtView: accRt.view,
          pxView: accPx.view,
          slot: lSlot,
          bindGroup: compBind,
        };
        if (li === count - 1) {
          compOp.target = rtA;
          compOp.state = nextState;
          compOp.stateSlot = baseSlot;
        }
        passOps.push(compOp);
        const tmpRt = accRt; accRt = altRt; altRt = tmpRt;
        const tmpPx = accPx; accPx = altPx; altPx = tmpPx;
      }
    } else {
      // Unlayered fallback (or diagnostic inspect view): keep existing fsBase + fsLens path (Moebius optional/off by default).
      const plateView = hasPlateSlot ? plateSlot.view : null;
      const baseBind = getCachedBindGroup(stillSlot.view, plateView, depthView, null, null, bgView, null, normalAoView, null);
      if (lensPass) rtB = syncRenderTarget(`${prefix}B`, w, h, "rgba16float");
      const baseOp = {
        pipeline: gpuBasePipeline,
        rtView: (rtB || rtA).view,
        pxView: pxRt.view,
        slot: baseSlot,
        bindGroup: baseBind,
        target: rtA,
        state: nextState,
      };
      passOps.push(baseOp);
      if (lensPass) {
        passOps.push({ pipeline: gpuLensPipeline, rtView: rtA.view, slot: baseSlot,
          bindGroup: getCachedBindGroup(rtB.view, plateView, pxRt.view, null, null, null, null, normalAoView, null) });
      }
    }
  }
  return {rtA, scratch: rtB, pxRt, continuous, reproject, layersKey};
}

export function renderWebGPULayers(hostCanvas, layers, seconds, w, h, scene = null) {
  if (gpuState !== "ready" || !gpuDevice) return false;
  if (!gpuBasePipeline || !gpuLayerPipeline || !gpuCompositeHdrPipeline) {
    ensureLayerPipelines();
    return false;
  }
  const isLive = !scene?.exportSize && !scene?.exportMode;
  // Prevent GPU command-queue backpressure during live playback: if 2 frames are already
  // queued on the GPU, keep presenting the latest completed frame instead of stalling the browser.
  if (isLive && liveInFlight >= MAX_LIVE_INFLIGHT && gpuCanvasByHost.get(hostCanvas)) {
    return true;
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
  const { back: stillBack, front: stillFront, backDepth, frontDepth, backNormal, frontNormal, backPlate, frontPlate, backLayersPack, frontLayersPack } = synced;

  let activeLayerCount = 0;
  if (layers) {
    for (let i = 0; i < layers.length; i++) {
      const preset = layers[i].preset;
      if ((layers[i].intensity ?? 1) > 0.001 && (ATMO_IDS[preset] || LIGHT_IDS[preset])) activeLayerCount++;
    }
  }
  if (!scene.exportSize && !scene.stageSize) [w, h] = scaleTargetDims(w, h, stillBack, stillFront, 1, activeLayerCount);
  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;

  const encoder = gpuDevice.createCommandEncoder();
  const diagnostic = !fading && !scene.exportSize ? scene.layerDiagnostic || 0 : 0;
  const { backPrep, frontPrep } = syncShotPrepPair(
    stillBack, stillFront, backDepth, frontDepth, backDepthMeta, frontDepthMeta,
    backNormal, frontNormal, encoder,
  );

  const ptrLightActive = Boolean(pointer && (pointer.active ?? 0) > 0.01 && pointer.mode === 1);
  let nextHistory = null;
  let nextSlot = 0;
  layerPassOps.length = 0;
  const passOps = layerPassOps;

  try {
    function scheduleShot(prefix, stillSlot, depthSlot, prepSlot, depthMeta, cam, shotT, shotCueT, shotLightCueT, shotSeed, shotLayers, shotRegions = null, shotProgress = -1, normalSlot = null, plateSlot = null, layerPackSlot = null) {
      if (diagnostic) shotLayers = [];
      let rackActive = false;
      let hasSceneSegEffect = false;
      const hasShotRegions = Boolean(shotRegions?.length);
      const hasDepthSlot = Boolean(depthSlot);
      const hasPlateSlot = Boolean(hasDepthSlot && plateSlot);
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
      const hasAnyAtmo = resolveVisualLayers(hostCanvas.ownerDocument, shotLayers, shotRegions, hasDepthSlot, shotProgress, shotT);
      const historyKey = !fading && !ptrLightActive ? temporalKey(resolvedLayers, hasDepthSlot) : null;
      const prev = temporalHistory;
      const dt = prev ? shotT - prev.time : -1;
      const allocSlot = () => {
        const s = nextSlot++;
        return s < MAX_UNIFORM_SLOTS ? s : -1;
      };
      const {rtA, scratch, pxRt, continuous, reproject, layersKey} = scheduleFocusedBase(passOps, {
        prefix, w, h, baseSlot, allocSlot, diagnostic, cam, pointer, shotSeed, rackActive,
        stillSlot, depthSlot, prepSlot, depthMeta, depthView, bgView, normalAoView, plateSlot, layerPackSlot,
        hostCanvas, historyKey, prev, dt,
      });
      let currentRt = rtA;
      let rtB = scratch;
      let rtC = null;
      const temporalIndex = continuous && dt > 0 ? 1 - prev.index : (prev?.index ?? 0);
      const temporalTarget = historyKey !== null ? syncRenderTarget(`temporal${temporalIndex}`, w, h, "rgba16float") : null;
      const reuseTemporal = Boolean(
        continuous && dt === 0 && prev.progress === shotProgress && temporalTarget && temporalTarget.view === prev.view
      );
      const phase = continuous ? (prev.phase + (dt > 0 ? 1 : 0)) % 8 : 0;

      if (reuseTemporal) {
        nextHistory = prev;
        return { view: temporalTarget.view, pxView: pxRt.view, bloom: shotBloomStrength(resolvedLayers), hasPlate: hasPlateSlot, count: 0 };
      }

      airLightsScratch.length = 0;
      if (hasAnyAtmo) {
        for (let i = 0; i < resolvedLayers.length; i++) {
          const l = resolvedLayers[i];
          if (AIR_TINT[l.lightId]) airLightsScratch.push(l);
        }
        if (airLightsScratch.length > 1) airLightsScratch.sort((a, b) => b.intensity - a.intensity);
      }

      let emitterCount = 0;
      for (const layer of resolvedLayers) {
        if (EMITTER_LIGHT_IDS.has(layer.lightId)) emitterCount++;
      }
      for (let li = 0; li < resolvedLayers.length; li++) {
        const item = resolvedLayers[li];
        const slot = nextSlot++;
        if (slot >= MAX_UNIFORM_SLOTS) return null;
        if (!rtB) rtB = syncRenderTarget(`${prefix}B`, w, h, "rgba16float");
        let dstRt;
        if (currentRt === rtA || currentRt === rtC) {
          dstRt = rtB;
        } else {
          if (!rtC) rtC = syncRenderTarget(`${prefix}C`, w, h, "rgba16float");
          dstRt = rtC;
        }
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
          hasPlate: hasPlateSlot,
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
        if (item.atmoId && (airLightsScratch.length || ptrLightActive)) {
          writeAirLights(slot, item, airLightsScratch, pointer);
        }
        const sharedLight = emitterCount > 1 && EMITTER_LIGHT_IDS.has(item.lightId);
        // Layer passes have no back shot. Reserve its seed for the ambient share.
        if (sharedLight) uniformFloats[slot * UNIFORM_SLOT_FLOATS + 6] = 1 / emitterCount;
        uniformFloats[slot * UNIFORM_SLOT_FLOATS + 125] = phase;
        // Bind MRT pxRt.view to frontBgTex (binding 8) so fsLayer reads precomputed parallax UV & metric depth in 1 load.
        let volumeView = null;
        if (volumePass) {
          // All layers and both shots consume this field before the next write.
          volumeView = syncRenderTarget("volume", Math.ceil(w / 2), Math.ceil(h / 2), "rgba16float").view;
          passOps.push({ pipeline: gpuVolumePipeline, rtView: volumeView, slot,
            bindGroup: getCachedBindGroup(null, null, null, null, null, null, pxRt.view) });
        }
        const layerBind = getCachedBindGroup(currentRt.view, stillSlot.view, depthView, volumeView, boundMaskView, bgView, pxRt.view, normalAoView, sharedLight ? rtA.view : null);
        const allowSpecialize = !scene?.exportSize && !scene?.exportMode;
        const pipeline = volumePass && !item.lightId
          ? gpuVolumeResolvePipeline
          : getSpecializedLayerPipeline(item.atmoId > 0, item.lightId > 0, Boolean(depthSlot), allowSpecialize);
        passOps.push({ pipeline, rtView: dstRt.view, slot, bindGroup: layerBind });
        currentRt = dstRt;
      }
      airLightsScratch.length = 0;
      if (historyKey !== null && temporalTarget) {
        const last = passOps[passOps.length - 1];
        if (continuous && dt > 0) {
          uniformFloats[last.slot * UNIFORM_SLOT_FLOATS + 124] = Math.min(0.78, Math.exp(-dt * 13));
          uniformFloats[last.slot * UNIFORM_SLOT_FLOATS + 104] = reproject ? 1 : 0;
          passOps.push({ pipeline: gpuTemporalPipeline, rtView: temporalTarget.view, slot: last.slot,
            bindGroup: getCachedBindGroup(currentRt.view, prev.view, reproject ? pxRt.view : null, reproject ? prev.pxView : null, null) });
        } else {
          // Seed directly without a copy or a read from an uninitialized texture.
          last.rtView = temporalTarget.view;
        }
        const start = baseSlot * UNIFORM_SLOT_FLOATS;
        const words = uniformUints.slice(start, start + UNIFORM_STRUCT_BYTES / 4);
        nextHistory = { host: hostCanvas, key: historyKey, time: shotT, progress: shotProgress, phase, index: temporalIndex,
          view: temporalTarget.view, still: stillSlot.src, depth: depthSlot?.src, prep: prepSlot, pxView: pxRt.view,
          plate: layersKey ? "" : (plateSlot?.src || ""), layersKey, words, floats: new Float32Array(words.buffer) };
        currentRt = temporalTarget;
      }
      return { view: currentRt.view, pxView: pxRt.view, bloom: shotBloomStrength(resolvedLayers), sceneSeg, hasPlate: hasPlateSlot, count: 0 };
    }

    const backLayers = fading ? (scene.backLayers ?? []) : (layers ?? []);
    const backT = fading ? Math.max(0, scene.backElapsed ?? 0) : Math.max(0, seconds);
    const backCueT = fading ? Math.max(0, scene.backCueElapsed ?? backT) : Math.max(0, scene?.cueElapsed ?? seconds);
    const backLightCueT = fading ? (scene.backLightningCueElapsed ?? -1) : (scene?.lightningCueElapsed ?? -1);
    const backSeed = fading ? (scene.backShotIndex ?? 0) : (scene?.shotIndex ?? 0);
    const backMeta = fading ? (scene.backDepthMeta ?? null) : scene?.depthMeta;
    const backRegions = fading ? (scene?.backRegionAssets ?? null) : (scene?.regionAssets ?? null);
    const backProgress = fading ? (scene.backProgress ?? -1) : (scene?.progress ?? -1);

    const finalBack = scheduleShot("back", stillBack, backDepth, backPrep, backMeta, backCam, backT, backCueT, backLightCueT, backSeed, backLayers, backRegions, backProgress, backNormal, backPlate, backLayersPack);
    if (!finalBack) return false;

    let finalFront = null;
    if (fading) {
      finalFront = scheduleShot("front", stillFront, frontDepth, frontPrep, scene?.depthMeta, scene?.cam, Math.max(0, seconds),
        Math.max(0, scene?.cueElapsed ?? seconds), scene?.lightningCueElapsed ?? -1, scene?.shotIndex ?? 0, layers ?? [], scene?.regionAssets ?? null, scene?.progress ?? -1, frontNormal, frontPlate, frontLayersPack);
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
      const cachedPresentSeg = fading ? finalFront?.sceneSeg : finalBack?.sceneSeg;
      const presentSceneSeg = ptrLightActive && activePresentRegions?.length
        ? (cachedPresentSeg || syncSceneRegionsTexture(hostCanvas.ownerDocument, activePresentRegions, activePresentMeta, activePresentStill?.width, activePresentStill?.height))
        : null;
      const presentLightStyle = ptrLightActive
        ? {
          levelId: PRESENT_LIGHT_TYPES[pointer?.lightType] ?? 0,
          motionId: Number.isFinite(Number(pointer?.lightStrength)) ? Math.max(0.15, Math.min(1.0, Number(pointer.lightStrength))) : 0.55,
          hasStyle: true,
        }
        : null;
      writeShotUniformSlot(presentSlot, {
        w, h,
        seconds,
        fadeMix: fading ? clamp01(scene?.fadeMix ?? 1) : 1,
        texMode: fading ? 2 : 1,
        cam: scene?.cam || IDENTITY_CAM,
        backCam: fading ? (scene?.backCam || IDENTITY_CAM) : (scene?.cam || IDENTITY_CAM),
        backW: stillBack.width,
        backH: stillBack.height,
        frontW: stillFront?.width ?? stillBack.width,
        frontH: stillFront?.height ?? stillBack.height,
        depthMeta: activePresentMeta,
        hasDepth: fading ? Boolean(frontDepth) : Boolean(backDepth),
        hasPlate: fading ? Boolean(frontDepth && frontPlate) : Boolean(backDepth && backPlate),
        backDepthMeta: backMeta,
        hasBackDepth: Boolean(backDepth),
        hasBackPlate: Boolean(backDepth && backPlate),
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

    if (passOps.length > 0 || needComposite) {
      gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, nextSlot * UNIFORM_STRIDE);
    }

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
    if (isLive && typeof gpuDevice.queue.onSubmittedWorkDone === "function") {
      liveInFlight++;
      const trackedDevice = gpuDevice;
      trackedDevice.queue.onSubmittedWorkDone().finally(() => {
        if (gpuDevice === trackedDevice) liveInFlight = Math.max(0, liveInFlight - 1);
      });
    }

    if (diagnostic) scene.onLayerDiagnostic?.(finalBack.count, finalBack.hasPlate);
    temporalHistory = nextHistory;
    // Commit only after submission. A shot may abort while resolving its
    // other layers or the second side of a dissolve.
    for (const op of passOps) {
      if (!op.target) continue;
      const start = (op.stateSlot ?? op.slot) * UNIFORM_SLOT_FLOATS;
      const words = op.target.baseState?.words || new Uint32Array(UNIFORM_STRUCT_BYTES / 4);
      words.set(uniformUints.subarray(start, start + words.length));
      op.state.words = words;
      op.target.baseState = op.state;
    }
    presentCanvas(hostCanvas, gpuCanvas, true);
    return true;
  } finally {
    renderTargets.trim();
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
