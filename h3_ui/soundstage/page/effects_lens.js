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
// mode 1 = Smooth Warp Depth field, mode 2 = Signed Optical Focus (CoC) map, mode 3 = 3D Surface Normals + AO.
fn renderDepthNormalDiagnostic(base: SceneResult, mode: i32, dp: DepthParams) -> SceneResult {
  var result = base;
  let tuv = base.px.tuv;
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
    backTex, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x,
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
  let underColor = select(outColor, behindSum / max(behindWeight, 0.0001), hasBehind);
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
