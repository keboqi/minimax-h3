// Shared circle of confusion model and the two-pass HDR lens pipeline.

export const WGSL_OPTICS = /* wgsl */ `
// Continuous thin-lens CoC curve: soft C1 toe out of the focal deadzone into a proportional ramp
// so intermediate depth planes retain distinct gradual softness instead of clipping to max blur.
fn opticalCocCurve(invDiff: f32, focalDeadzone: f32, invSpread: f32) -> f32 {
  let raw = clamp((invDiff - focalDeadzone) / max(invSpread, 1e-4), 0.0, 1.0);
  return raw * smoothstep(0.0, 0.25, raw);
}

// Preserve the apparent aperture through UHD, bounding the footprint above 4K.
fn lensResolutionScale(res: vec2f) -> f32 {
  return clamp(max(res.x, res.y) / 960.0, 0.70, 4.0);
}

// Shared diopter-linear thin-lens Circle-of-Confusion calculator -> vec4f(coc, invF, focalDeadzone, invSpread).
fn computeOpticalCoc(zDepth: f32, dp: DepthParams, camBlur: f32) -> vec4f {
  let blurAmt = clamp(camBlur, 0.0, 1.0);
  let baseFocusZ = max(0.15, select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0));
  let invF = mix(1.0 / baseFocusZ, 1.0 / max(0.15, dp.rackStartZ), blurAmt);
  let invRange = max(0.0, dp.invMax - dp.invMin);
  let sceneDofGain = smoothstep(0.045, 0.18, invRange);
  // A close outlier in the depth map should not flatten the entire focus pull.
  let sceneSpan = 1.0 / max(0.15, dp.zP10) - 1.0 / max(0.15, dp.zP90);
  let lensSpan = clamp(sceneSpan, invRange * 0.25, invRange);
  let focalDeadzone = clamp(lensSpan * 0.065, 0.009, 0.045);
  let invSpread = clamp(lensSpan * 0.86, 0.125, 0.72);
  let invC = 1.0 / max(zDepth, 0.1);
  let coc = opticalCocCurve(abs(invC - invF), focalDeadzone, invSpread) * dp.depthStrength * sceneDofGain;
  return vec4f(coc, invF, focalDeadzone, invSpread);
}

// Compute out-of-focus bokeh expansion factor (1.0..1.75) for particles on planeZ relative to active focus depth.
fn planeBokehScale(planeZ: f32, dp: DepthParams, camBlur: f32) -> f32 {
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return 1.0;
  }
  return 1.0 + 0.75 * computeOpticalCoc(planeZ, dp, camBlur).x;
}
`;

export const WGSL_BASE_PASS = /* wgsl */ `
// Diagnostic visualization for the Inspect dropdown in Shot effects preview:
// mode 1 = Smooth Warp Depth field, mode 2 = Signed Optical Focus (CoC) map, mode 3 = 3D Surface Normals + AO,
// mode 4 = Clean Moebius background plate + reveal validity matte.
fn renderDepthNormalDiagnostic(base: SceneResult, mode: i32, dp: DepthParams) -> SceneResult {
  var result = base;
  let tuv = base.px.tuv;
  if (mode == 4) {
    if (dp.hasDepth > 1.5 && textureDimensions(frontTex).x > 4u) {
      let plate = textureSampleLevel(frontTex, texSampler, tuv, 0.0);
      let matte = smoothstep(0.08, 0.55, plate.a);
      let edge = smoothstep(0.05, 0.18, plate.a) * (1.0 - smoothstep(0.32, 0.65, plate.a));
      let bgVis = mix(base.color.rgb * 0.42, plate.rgb, matte);
      result.color = vec4f(mix(bgVis, vec3f(0.18, 0.94, 0.98), edge * 0.85), base.color.a);
    } else {
      result.color = vec4f(mix(base.color.rgb * 0.45, vec3f(0.82, 0.24, 0.56), 0.35), base.color.a);
    }
    return result;
  }
  if (mode == 1) {
    let wTap = textureSampleLevel(backBgTex, texSampler, tuv, 0.0);
    let dW = select(0.0, wTap.r, wTap.a > 0.5);
    let cliff = select(0.0, wTap.b, wTap.a > 0.5);
    // Warm-cool ramp for closed, cliff-sharpened POM heightfield; subtle cyan highlights snapped cliffs
    let ramp = mix(vec3f(0.08, 0.14, 0.34), vec3f(0.98, 0.86, 0.42), dW);
    result.color = vec4f(mix(ramp, vec3f(0.20, 0.92, 0.98), cliff * 0.35), base.color.a);
    return result;
  }
  if (mode == 2) {
    let z = max(base.px.zScene, 0.1);
    let lp = computeOpticalCoc(z, dp, u.camExtra.y);
    let isNear = (1.0 / z) > lp.y;
    let nearCol = vec3f(0.15, 0.86, 1.0);
    let farCol = vec3f(1.0, 0.54, 0.16);
    let sharpCol = vec3f(0.18, 0.94, 0.46);
    let tint = select(farCol, nearCol, isNear);
    let cocVis = mix(sharpCol, tint, smoothstep(0.04, 0.55, lp.x));
    result.color = vec4f(mix(base.color.rgb * 0.45, cocVis, 0.72), base.color.a);
    return result;
  }
  let nAo = sampleNormalAo(backNormalAoTex, tuv);
  let visN = vec3f(nAo.x * 0.5 + 0.5, nAo.y * 0.5 + 0.5, clamp(-nAo.z, 0.0, 1.0)) * nAo.w;
  result.color = vec4f(visN, base.color.a);
  return result;
}

// Entry 2 (Unified Layer Pass 1): Continuous Depth+Normal 2.5D base still, view-dependent normal sheen,
// camera shake CA, and MRT parallax cache for fsLens & downstream VFX passes.
@fragment
fn fsBase(in: VSOut) -> BaseOut {
  var dp = frontDepthParams();
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let lens = u.transitionParams.z > 0.5;
  let diagMode = i32(u.airControl.y);
  if (lens) { dp.focusZ = 0.0; }
  var baseRes = sampleScene(
    backTex, backDepthTex, backBgTex, backNormalAoTex, frontTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x,
    select(u.camExtra.y, 0.0, lens), select(u.cueParams.z, 0.0, lens),
    t, max(0.0, u.cueParams.x), u.lightningParams.x, 0u, 0u, u.mixParams.y, dp, false, false, u.camera3dParams.xy, true
  );
  if (baseRes.color.a > 0.5 && diagMode > 0) {
    baseRes = renderDepthNormalDiagnostic(baseRes, diagMode, frontDepthParams());
  }
  var alpha = baseRes.color.a;
  if (lens) {
    // The intermediate HDR alpha holds signed blur, negative in front of
    // the focal plane. Keep the letterbox sentinel well outside [-1,1]
    // so even a small bilinear contribution triggers a nearest lookup.
    let z = max(baseRes.px.zScene, 0.1);
    let lensParams = computeOpticalCoc(z, frontDepthParams(), u.camExtra.y);
    let signedCoc = select(lensParams.x, -lensParams.x, 1.0 / z > lensParams.y);
    alpha = select(256.0, clamp(signedCoc, -1.0, 1.0), alpha > 0.5);
  }
  return BaseOut(vec4f(srgbToLinear(baseRes.color.rgb), alpha), packParallaxData(baseRes.px, in.uv));
}
`;

export const WGSL_LENS_PASS = /* wgsl */ `
// Half of a two-ring aperture for previews. The mirrored taps complete
// four samples on the inner disk and twelve on the outer annulus.
const LENS_RING8 = array<vec2f, 8>(
  vec2f(0.35, 0.0), vec2f(0.0, 0.35),
  vec2f(0.763, 0.204), vec2f(0.559, 0.559), vec2f(0.204, 0.763),
  vec2f(-0.204, 0.763), vec2f(-0.559, 0.559), vec2f(-0.763, 0.204)
);

// Isotropic 12-tap neighborhood probe directions (4 inner + 8 outer) for smooth near-field bokeh dilation.
const NEAR_PROBE12 = array<vec2f, 12>(
  vec2f( 0.45,  0.00), vec2f( 0.00,  0.45), vec2f(-0.45,  0.00), vec2f( 0.00, -0.45),
  vec2f( 0.90,  0.00), vec2f( 0.636, 0.636), vec2f( 0.00,  0.90), vec2f(-0.636, 0.636),
  vec2f(-0.90,  0.00), vec2f(-0.636,-0.636), vec2f( 0.00, -0.90), vec2f( 0.636,-0.636)
);

// Pure Depth + Normal Optical DoF (zero layers, zero inpaint plates, zero foreground halos):
// - Far-field gather uses exact thin-lens scatter-as-gather: closer taps contribute ONLY within their OWN CoC
//   radius (so sharp foreground contributes 0 bleed while blurry midground feathers smoothly over far backgrounds!),
//   with MoGe-3 normal continuity preserving smooth continuous focus ramps on receding floors and walls.
// - Near-field gather computes smooth 0 -> 0.5 -> 1.0 translucent foreground coverage directly over the
//   behind-silhouette background taps so close defocused objects (bollards, shoulders) feather like real glass.
@fragment
fn fsLens(in: VSOut) -> @location(0) vec4f {
  let coord = vec2i(in.pos.xy);
  let hi = vec2i(textureDimensions(backTex)) - 1;
  let center = textureLoad(backTex, coord, 0);
  if (center.a > 1.5) { return vec4f(0.0); }
  let radius = 6.5 * lensResolutionScale(u.timeParams.xy);
  let signedCenterR = center.a * radius;
  let centerR = abs(signedCenterR);
  let edgeOffset = (in.uv - vec2f(0.5)) * 2.0;
  let cornerCatEye = clamp(dot(edgeOffset, edgeOffset), 0.0, 1.6);
  let invRes = vec2f(1.0) / u.timeParams.xy;
  let pxDims = vec2i(textureDimensions(backDepthTex)) - 1;
  let pxCenter = textureLoad(backDepthTex, clamp(coord, vec2i(0), pxDims), 0);
  let zCenter = max(0.1, pxCenter.z);
  let hasNormals = textureDimensions(backNormalAoTex).x > 4u;
  let centerSrcUv = clamp(in.uv + pxCenter.rg, vec2f(0.0), vec2f(1.0));
  var nCenter = vec3f(0.0, 0.0, -1.0);
  if (hasNormals) {
    nCenter = sampleNormalAo(backNormalAoTex, centerSrcUv).xyz;
  }

  // Isotropic 12-quad neighborhood probe for near-field bokeh disks that can spill over this pixel.
  var nearR = max(0.0, -signedCenterR);
  for (var i = 0; i < 12; i++) {
    let delta = NEAR_PROBE12[i] * radius;
    let c = textureGather(3, backTex, texSampler, (in.pos.xy + delta) * invRes);
    let disk = -min(min(c.x, c.y), min(c.z, c.w)) * radius;
    if (disk + 1.5 >= length(delta)) { nearR = max(nearR, disk); }
  }
  let reach = max(centerR, nearR);
  if (reach < 0.45) { return vec4f(center.rgb, 1.0); }

  let angle = 0.35 + (hash21(in.pos.xy) - 0.5) * 3.14159265 * smoothstep(2.5, 6.5, reach);
  let axis = vec2f(cos(angle), sin(angle));
  let rot = mat2x2f(axis, vec2f(-axis.y, axis.x));

  var farSum = vec3f(0.0);
  var farWeight = 0.0;
  var nearSum = vec3f(0.0);
  var nearWeight = 0.0;
  var behindSum = vec3f(0.0);
  var behindWeight = 0.0;
  var coverage = 0.0;
  var area = 0.0;

  let small = max(u.timeParams.x, u.timeParams.y) <= 512.0;
  let pairs = select(16, 8, small);
  for (var i = 0; i < pairs; i++) {
    var point = VOGEL16[i];
    if (small) { point = LENS_RING8[i]; }
    let delta = rot * point * reach;
    let r = length(delta);
    let aperture = invSmooth(reach - 0.7, reach + 0.7, r);
    for (var side = -1; side <= 1; side += 2) {
      let pos = in.pos.xy + delta * f32(side);
      let tapCoord = clamp(vec2i(pos), vec2i(0), hi);
      var tap = textureSampleLevel(backTex, texSampler, pos * invRes, 0.0);
      if (tap.a > 1.0 || abs(tap.a - center.a) > 0.14) {
        tap = textureLoad(backTex, tapCoord, 0);
      }
      if (tap.a > 1.5) { continue; }
      area += aperture;
      let catEyeMask = 1.0 - 0.22 * cornerCatEye * max(0.0, dot(normalize(delta * f32(side) + vec2f(1e-5)), edgeOffset));
      let tapR = tap.a * radius;
      let pxTap = textureLoad(backDepthTex, clamp(tapCoord, vec2i(0), pxDims), 0);
      let tapZ = max(0.1, pxTap.z);

      // 1) Near-field (foreground in front of focus plane) optical disk scatter-as-gather.
      if (tapR < -0.25) {
        let tapLuma = dot(tap.rgb, vec3f(0.2126, 0.7152, 0.0722));
        let highlight = (1.0 + 0.36 * smoothstep(0.55, 1.0, tapLuma)) / (1.0 + max(0.0, tapLuma - 1.0) * 0.16);
        let disk = invSmooth(-tapR - 0.75, -tapR + 0.75, r) * catEyeMask;
        coverage += disk;
        nearSum += tap.rgb * (disk * highlight);
        nearWeight += disk * highlight;
      }

      // 2) Behind-surface gather on defocused foreground edges -> smooth 0 -> 0.5 -> 1.0 silhouette feathering.
      if (signedCenterR < -0.25 && tapR > signedCenterR + 1.0 && tapZ > zCenter * 1.08) {
        behindSum += tap.rgb * aperture;
        behindWeight += aperture;
      }

      // 3) Far-field physical Depth + Normal scatter-as-gather (zero sharp foreground bleed, zero midground cutout).
      if (signedCenterR > 0.25 && tapR >= -0.05) {
        let relCloser = (zCenter - tapZ) / max(0.25, zCenter);
        var sameSurf = false;
        if (hasNormals && abs(relCloser) < 0.20) {
          let tapSrcUv = clamp(pos * invRes + pxTap.rg, vec2f(0.0), vec2f(1.0));
          let nTap = sampleNormalAo(backNormalAoTex, tapSrcUv).xyz;
          sameSurf = dot(nCenter, nTap) > 0.82;
        }
        let isCloser = relCloser > 0.05 && !sameSurf;
        let effR = select(centerR, min(centerR, max(0.0, tapR)), isCloser);
        let fgGate = select(1.0, smoothstep(0.55, 1.70, tapR), isCloser);
        let farDisk = invSmooth(effR - 0.75, effR + 0.75, r) * catEyeMask * fgGate;
        if (farDisk > 0.001) {
          let tapLuma = dot(tap.rgb, vec3f(0.2126, 0.7152, 0.0722));
          let highlight = (1.0 + 0.36 * smoothstep(0.55, 1.0, tapLuma)) / (1.0 + max(0.0, tapLuma - 1.0) * 0.16);
          let w = farDisk * highlight;
          farSum += tap.rgb * w;
          farWeight += w;
        }
      }
    }
  }

  // Far-field resolve: normalize strictly by farWeight (zero sharp silhouette halo, zero foreground bleed).
  var outColor = center.rgb;
  if (signedCenterR > 0.25 && farWeight > 0.0001) {
    let farColor = farSum / farWeight;
    let blur = smoothstep(0.45, 1.45, centerR);
    outColor = mix(center.rgb, farColor, blur);
  }

  // Near-field resolve: blend defocused foreground seamlessly over behind-edge background (0 -> 0.5 -> 1.0).
  let hasBehind = signedCenterR < -0.25 && behindWeight > 0.0001;
  var underColor = select(outColor, behindSum / max(behindWeight, 0.0001), hasBehind);
  if (signedCenterR < -0.25 && u.depthMeta0.x > 1.5 && textureDimensions(frontTex).x > 4u) {
    let plateTap = textureSampleLevel(frontTex, texSampler, centerSrcUv, 0.0);
    let plateMask = smoothstep(0.10, 0.60, plateTap.a);
    underColor = mix(underColor, srgbToLinear(plateTap.rgb), plateMask);
  }
  if (nearWeight > 0.0001 && nearR > 0.45) {
    let nearColor = nearSum / nearWeight;
    let rawSpill = clamp(coverage / max(area, 1.0), 0.0, 1.0);
    let smoothSpill = rawSpill * rawSpill * (3.0 - 2.0 * rawSpill);
    let nearAlpha = select(smoothSpill, 1.0, signedCenterR < -0.25 && !hasBehind) * smoothstep(0.50, 1.65, nearR);
    outColor = mix(underColor, nearColor, nearAlpha);
  }
  return vec4f(outColor, 1.0);
}
`;

export const WGSL_LAYERED_PASS = /* wgsl */ `
fn samplePackedLayerDepth(depthTex: texture_2d<f32>, uv: vec2f, layerIdx: i32, dMin: f32, dMax: f32) -> f32 {
  let tap = textureSampleLevel(depthTex, texSampler, uv, 0.0);
  let ch = select(select(tap.r, tap.g, layerIdx == 1), tap.b, layerIdx >= 2);
  return clamp(dMin + ch * max(1e-4, dMax - dMin), 0.0, 1.0);
}

// Per-layer smooth 2.5D warp (zero POM ray-marching, zero binary depth cliffs, zero zippers).
// Uses u.airLights[0] = (layerIdx, dMin, dMax, flags).
// Binding layout: backTex = L{i}_rgba, backDepthTex = packed ldepth RGB8, backNormalAoTex = normalAo.
@fragment
fn fsLayerWarp(in: VSOut) -> BaseOut {
  var dp = frontDepthParams();
  let res = u.timeParams.xy;
  let texSize = max(vec2f(1.0), u.texSizes.xy);
  let aspect = res.x / max(1.0, res.y);
  let camUv = cameraUv(in.uv, u.cam, u.camExtra.x, aspect, dp, u.camera3dParams.xy);
  let rawBase = containUvRaw(camUv, res, texSize);
  let inside = select(0.0, 1.0, rawBase.x >= -0.08 && rawBase.x <= 1.08 && rawBase.y >= -0.08 && rawBase.y <= 1.08);
  let baseUv = mirrorClampUv(rawBase.xy);
  let layerIdx = i32(round(u.airLights[0].x));
  let dMin = u.airLights[0].y;
  let dMax = u.airLights[0].z;

  let strength = dp.depthStrength * dp.parallaxScale;
  var tuv = baseUv;
  if (dp.hasDepth > 0.5 && strength > 0.01 && inside > 0.5) {
    let rig = cameraRig3D(dp, u.cam, u.camera3dParams.xy);
    let fPx = max(16.0, dp.fPxNorm * max(texSize.x, texSize.y));
    let homUv = projectCameraHomographyUv(baseUv, texSize, fPx, rig);
    let shiftUv = rigidParallaxShift(baseUv, texSize, dp, rig, u.cam);
    var pUv = homUv;
    if (length(shiftUv) > 0.00015) {
      let dPivot = depthPivot(dp);
      for (var iter: i32 = 0; iter < 4; iter++) {
        let dEst = samplePackedLayerDepth(backDepthTex, mirrorClampUv(pUv), layerIdx, dMin, dMax);
        pUv = homUv + shiftUv * (dEst - dPivot);
      }
    }
    tuv = mirrorClampUv(pUv);
  }

  let rgba = textureSampleLevel(backTex, texSampler, tuv, 0.0);
  let frameMask = select(rawBase.z, 1.0, u.cam.z < 0.999);
  let alpha = select(clamp(rgba.a, 0.0, 1.0), 1.0, layerIdx == 0) * frameMask;
  if (alpha <= 0.001) {
    return BaseOut(vec4f(0.0), vec4f(0.0, 0.0, dp.subjectZ, -1.0));
  }

  var rgb = rgba.rgb;
  // Crispness strictly on solid interior pixels so soft ink/hair AA stays artifact-free.
  let crispW = smoothstep(0.75, 0.98, alpha);
  if (crispW > 0.01) {
    let crisp = sampleCrispStill(backTex, tuv, texSize, rgb);
    rgb = mix(rgb, crisp, crispW);
  }

  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let dVal = samplePackedLayerDepth(backDepthTex, tuv, layerIdx, dMin, dMax);
  let zCenter = clamp(1.0 / max(dp.invMin + dVal * invSpan, 1e-4), 0.1, 150.0);

  let eyePos = cameraEyePos3D(texSize, dp, u.cam, u.camera3dParams.xy);
  if (dp.hasDepth > 0.5 && length(eyePos) > 0.002 && textureDimensions(backNormalAoTex).x > 4u) {
    let nAo = sampleNormalAo(backNormalAoTex, tuv);
    let pos3D = unprojectPos(tuv, zCenter, texSize, dp.fPxNorm);
    let v0 = normalize(-pos3D);
    let v1 = normalize(eyePos - pos3D);
    let ndotv0 = clamp(dot(nAo.xyz, v0), 0.05, 1.0);
    let ndotv1 = clamp(dot(nAo.xyz, v1), 0.05, 1.0);
    let fresnelDelta = pow(1.0 - ndotv1, 3.2) - pow(1.0 - ndotv0, 3.2);
    let curLuma = dot(rgb, vec3f(0.299, 0.587, 0.114));
    let surfMask = dp.depthStrength * nAo.w;
    let viewShiftShade = clamp((ndotv1 - ndotv0) * 0.14 + fresnelDelta * 0.12, -0.065, 0.075) * surfMask;
    let specLift = max(0.0, fresnelDelta) * smoothstep(0.18, 0.85, curLuma) * 0.10 * surfMask;
    rgb = clamp(rgb * (1.0 + viewShiftShade) + vec3f(specLift), vec3f(0.0), vec3f(1.0));
  }

  let linRgb = srgbToLinear(rgb);
  let px = ParallaxSample(tuv, select(0.0, 1.0, alpha > 0.01), zCenter, 0.0, true, false);
  return BaseOut(vec4f(linRgb * alpha, alpha), packParallaxData(px, in.uv));
}

// Per-layer premultiplied-alpha Optical DoF + Porter-Duff Over composite.
// Computes CoC per-pixel from the layer's smooth metric depth so held props near the focus plane
// (e.g. lot-34 teacup) remain razor-sharp while closer foreground ledges/tables blur cleanly.
// Bindings: backTex = current warped layer HDR, frontTex = prev composite HDR,
//           backDepthTex = current layer pxData, frontDepthTex = prev composite pxData.
@fragment
fn fsLayerDofComposite(in: VSOut) -> BaseOut {
  let coord = vec2i(in.pos.xy);
  let hi = vec2i(textureDimensions(backTex)) - 1;
  let flags = i32(round(u.airLights[0].w));
  let lensPass = (flags & 1) != 0;
  let isBaseLayer = (flags & 2) != 0;

  let center = textureLoad(backTex, coord, 0);
  let pxCur = textureLoad(backDepthTex, coord, 0);
  if (isBaseLayer && pxCur.w < -0.5) {
    return BaseOut(vec4f(0.0), pxCur);
  }
  var fg = center;

  if (lensPass) {
    let dp = frontDepthParams();
    let zCenter = max(0.1, pxCur.z);
    let cocCenter = computeOpticalCoc(zCenter, dp, u.camExtra.y).x;
    let resScale = lensResolutionScale(u.timeParams.xy);
    let probeStep = max(1, i32(round(4.0 * resScale)));

    var effCoc = cocCenter;
    // Slight dilation across the layer's own outer silhouette so blurred near-props feather smoothly.
    for (var i: i32 = 0; i < 4; i++) {
      let off = select(
        select(vec2i(probeStep, 0), vec2i(-probeStep, 0), i == 1),
        select(vec2i(0, probeStep), vec2i(0, -probeStep), i == 3),
        i >= 2
      );
      let q = clamp(coord + off, vec2i(0), hi);
      let qa = textureLoad(backTex, q, 0).a;
      if (qa > 0.05) {
        let qz = max(0.1, textureLoad(backDepthTex, q, 0).z);
        let qCoc = computeOpticalCoc(qz, dp, u.camExtra.y).x;
        if (qz < zCenter * 0.90 || center.a < 0.05) {
          effCoc = max(effCoc, qCoc * 0.85);
        }
      }
    }

    if (effCoc * resScale > 0.055) {
      let radiusPx = effCoc * 6.5 * resScale;
      let ang = interleavedGradientNoise(in.pos.xy) * 6.2831853;
      let cs = cos(ang);
      let sn = sin(ang);
      var sumRgb = center.rgb;
      var sumA = center.a;
      var wRgb = 1.0;
      var wA = 1.0;
      for (var k: i32 = 0; k < 8; k++) {
        let baseDir = LENS_RING8[k] * radiusPx;
        let rot = vec2f(baseDir.x * cs - baseDir.y * sn, baseDir.x * sn + baseDir.y * cs);
        for (var sgn: i32 = 0; sgn < 2; sgn++) {
          let s = select(1.0, -1.0, sgn == 1);
          let q = clamp(vec2i(round(in.pos.xy + rot * s)), vec2i(0), hi);
          let qPx = textureLoad(backDepthTex, q, 0);
          if (isBaseLayer && qPx.w < -0.5) { continue; }
          let tap = textureLoad(backTex, q, 0);
          let qz = max(0.1, qPx.z);
          let qCoc = computeOpticalCoc(qz, dp, u.camExtra.y).x;
          // Prevent sharp held props from bleeding into blurry foreground tables while keeping outer edges feathering smoothly.
          let validDepth = isBaseLayer || tap.a <= 0.01 || qCoc >= effCoc * 0.35 || qz >= zCenter * 0.90;
          if (validDepth) {
            let tapLuma = dot(tap.rgb / max(tap.a, 1e-4), vec3f(0.2126, 0.7152, 0.0722));
            let highlight = select(1.0, 1.0 + 0.25 * smoothstep(0.55, 1.0, tapLuma), tap.a > 0.01);
            sumRgb += tap.rgb * highlight;
            sumA += tap.a;
            wRgb += highlight;
            wA += 1.0;
          }
        }
      }
      fg = vec4f(sumRgb / max(wRgb, 1e-4), sumA / max(wA, 1e-4));
    }
  }

  if (isBaseLayer) {
    let valid = fg.a > 0.01;
    let rgb = select(vec3f(0.0), fg.rgb / max(fg.a, 1e-4), valid);
    return BaseOut(vec4f(max(rgb, vec3f(0.0)), select(0.0, 1.0, valid)), pxCur);
  }

  let prevCol = textureLoad(frontTex, coord, 0);
  let prevPx = textureLoad(frontDepthTex, coord, 0);
  let a = clamp(fg.a, 0.0, 1.0);
  let outRgb = max(fg.rgb + prevCol.rgb * (1.0 - a), vec3f(0.0));
  let outA = max(prevCol.a, select(0.0, 1.0, a > 0.01));
  let outPx = select(prevPx, pxCur, a > 0.45);
  return BaseOut(vec4f(outRgb, outA), outPx);
}
`;
