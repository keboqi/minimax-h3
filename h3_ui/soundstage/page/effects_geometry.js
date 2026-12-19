// Metric depth, camera projection, parallax tracing and base still sampling.

export const WGSL_GEOMETRY = /* wgsl */ `
// Direct normalized inverse depth in [0, 1] (0 = far/sky, 1 = nearest) in 1 FMA with zero divisions.
fn decodeNormInvDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return dot(textureLoad(depthTex, c, 0).rg, RG8_DECODE);
}

fn decodeSkyFastDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return textureLoad(depthTex, c, 0).b;
}

// Edge-clamped 2x2 sub-texel heightfield decoder: smooth bilinear on continuous slopes (faces, walls, floors)
// to eliminate 1-texel staircase UV shimmer, snapping cleanly to discrete depth plateaus across silhouette cliffs.
fn decodeNormInvDepthSmooth(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let st = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims) - vec2f(0.5);
  let base = floor(st);
  let f = clamp(st - base, vec2f(0.0), vec2f(1.0));
  let maxC = dims - vec2i(1);
  let i0 = clamp(vec2i(base), vec2i(0), maxC);
  let i1 = clamp(i0 + vec2i(1), vec2i(0), maxC);
  let d00 = dot(textureLoad(depthTex, i0, 0).rg, RG8_DECODE);
  let d10 = dot(textureLoad(depthTex, vec2i(i1.x, i0.y), 0).rg, RG8_DECODE);
  let d01 = dot(textureLoad(depthTex, vec2i(i0.x, i1.y), 0).rg, RG8_DECODE);
  let d11 = dot(textureLoad(depthTex, i1, 0).rg, RG8_DECODE);
  let qMin = min(min(d00, d10), min(d01, d11));
  let qMax = max(max(d00, d10), max(d01, d11));
  let bilin = mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
  let nearTap = select(select(d00, d10, f.x >= 0.5), select(d01, d11, f.x >= 0.5), f.y >= 0.5);
  return mix(bilin, nearTap, smoothstep(0.030, 0.072, qMax - qMin));
}

// Fast single-tap depth lookup with precomputed texture dimensions -> (zMeters, skyMask).
fn decodeDepthFastDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let invZ = dp.invMin + dot(px.rg, RG8_DECODE) * max(1e-4, dp.invMax - dp.invMin);
  let z = clamp(1.0 / max(invZ, 1e-4), 0.1, 150.0);
  return vec2f(z, px.b);
}

// Fast single-tap (zMeters, invZ) lookup for optical DoF taps (1 division instead of 2).
fn decodeDepthZInvDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let invZ = max(1e-4, dp.invMin + dot(px.rg, RG8_DECODE) * max(1e-4, dp.invMax - dp.invMin));
  return vec2f(clamp(1.0 / invZ, 0.1, 150.0), invZ);
}

fn decodeDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> vec2f {
  return decodeDepthFastDims(depthTex, uv, vec2i(textureDimensions(depthTex)), dp);
}

fn decodeSceneSegDepth(seg: vec4f, dp: DepthParams) -> f32 {
  let uSeg = clamp(seg.r / max(seg.a, 1e-4), 0.0, 1.0);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  return clamp(1.0 / max(dp.invMin + uSeg * invSpan, 1e-4), 0.1, 150.0);
}

fn snapDepthWithSceneSeg(zOcc: f32, uv: vec2f, dp: DepthParams, minSolid: f32) -> f32 {
  let seg = textureSampleLevel(maskTex, texSampler, uv, 0.0);
  if (seg.b <= minSolid) {
    return zOcc;
  }
  let zSeg = decodeSceneSegDepth(seg, dp);
  return mix(zOcc, min(zOcc, zSeg * 1.04), smoothstep(0.12, 0.62, seg.b));
}

fn unprojectPos(uv: vec2f, z: f32, texSize: vec2f, fPxNorm: f32) -> vec3f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let xy = (uv - vec2f(0.5)) * texSize * (z / fPx);
  return vec3f(xy, z);
}

fn projectPosToUv(pos: vec3f, texSize: vec2f, fPxNorm: f32) -> vec2f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let z = max(0.05, pos.z);
  return (pos.xy * (fPx / z)) / max(vec2f(1.0), texSize) + vec2f(0.5);
}

// Virtual 3D camera eye offset in view-space meters so speculars and wet-surface Fresnel reflections
// glide naturally across 3D surface normals during 3D Look pointer motion and 3D camera orbits.
fn cameraEyePos3D(texSize: vec2f, dp: DepthParams, cam: vec4f, camOrbit: vec2f) -> vec3f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  if (ds <= 0.01) {
    return vec3f(0.0);
  }
  let orbitVec = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35)) - clamp(cam.xy * 16.0, vec2f(-0.65), vec2f(0.65));
  let pivotZ = max(0.6, dp.subjectZ);
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, dp.fPxNorm * maxDim);
  let eyeXy = orbitVec * vec2f(0.062, 0.052) * texSize * (pivotZ / fPx) * ds;
  let eyeZ = -(cam.z - 1.0) * pivotZ * 0.45 * ds;
  return vec3f(eyeXy, eyeZ);
}

// Hardware-bilinear sample of the one-time precomputed view-space normal (xyz) + 8-tap curvature AO (w).
fn sampleNormalAo(normalAoTex: texture_2d<f32>, uv: vec2f) -> vec4f {
  let s = textureSampleLevel(normalAoTex, texSampler, uv, 0.0);
  let rawN = vec3f(s.x * 2.0 - 1.0, s.y * 2.0 - 1.0, -max(0.001, s.z));
  let nLen = length(rawN);
  let n = select(vec3f(0.0, 0.0, -1.0), rawN / nLen, nLen > 1e-5);
  return vec4f(n, clamp(s.a, 0.72, 1.0));
}

// On newly revealed background behind a depth cliff, tuv lies inside the foreground silhouette
// in normalAoTex; return a clean camera-facing background normal instead of foreground face normals.
fn sampleSceneNormalAo(normalAoTex: texture_2d<f32>, uv: vec2f, revealed: bool) -> vec4f {
  if (revealed) {
    return vec4f(0.0, 0.0, -1.0, 1.0);
  }
  return sampleNormalAo(normalAoTex, uv);
}

// 24-step IGN-jittered 3D world-space contact-hardening cast shadow using pure MoGe-3 metric depth & normals.
fn sampleSoftShadow(
  depthTex: texture_2d<f32>,
  pos: vec3f,
  normal: vec3f,
  toLight: vec3f,
  texSize: vec2f,
  dp: DepthParams,
  ign: f32,
  hasSceneSeg: bool,
  isPointLight: bool
) -> f32 {
  let rayLen3D = length(toLight);
  if (rayLen3D < 0.08) {
    return 1.0;
  }
  if (dot(normal, toLight / rayLen3D) < -0.18) {
    return 0.0;
  }
  let dDims = vec2i(textureDimensions(depthTex));
  let fDims = vec2f(dDims);
  let maxCoord = dDims - vec2i(1);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let fPx = max(16.0, dp.fPxNorm * max(texSize.x, texSize.y));
  let projScale = vec2f(fPx) / max(vec2f(1.0), texSize);
  // Normal-offset origin prevents self-shadow acne on walls, faces, and sloped floors.
  let startP = pos + normal * max(0.018, pos.z * 0.016);
  let marchVec = select(toLight, (pos + toLight) - startP, isPointLight);
  let farDepthBase = select(
    smoothstep(max(7.5, dp.zP50 * 1.10), max(15.0, dp.zP90 * 0.90), pos.z),
    0.0,
    isPointLight
  );
  var maxOcc = 0.0;
  var accOcc = 0.0;
  var weightSum = 0.0;
  var prevBehind = 0.0;
  var prevTapZ = -1.0;

  for (var s: i32 = 1; s <= 24; s++) {
    // Quadratic step distribution: ultra-dense near receiver for razor-sharp contact shadows, wider near light for soft penumbra.
    let uRaw = (f32(s) - 0.35 + ign * 0.65) * (1.0 / 24.4);
    let frac = uRaw * (0.28 + 0.72 * uRaw);
    let sampleP = startP + marchVec * frac;
    let zRay = sampleP.z;
    if (zRay < 0.05) {
      if (marchVec.z <= 0.0) { break; }
      prevTapZ = -1.0;
      continue;
    }
    let sUv = sampleP.xy * (projScale / zRay) + vec2f(0.5);
    if (sUv.x < 0.0 || sUv.x > 1.0 || sUv.y < 0.0 || sUv.y > 1.0) {
      break;
    }

    let tapCoord = min(vec2i(sUv * fDims), maxCoord);
    let invZTap = dp.invMin + dot(textureLoad(depthTex, tapCoord, 0).rg, RG8_DECODE) * invSpan;
    let zTap = clamp(1.0 / max(invZTap, 1e-4), 0.1, 150.0);

    let behind = zRay - zTap;
    let bias = max(0.026, zTap * 0.024);
    // Contact-hardening penumbra: crisp near occluder (noses, collars, railings), softly expanding with distance.
    let penumbra = max(0.072, zTap * (0.036 + 0.32 * frac));
    let maxThick = max(4.2, pos.z * 1.45);
    let thickFade = 1.0 - smoothstep(maxThick * 0.72, maxThick * 1.15, behind);
    let emitterFade = select(1.0, 1.0 - smoothstep(0.86, 0.99, frac), isPointLight);

    let continuousSurf = prevTapZ > 0.0 && abs(zTap - prevTapZ) < max(0.45, zTap * 0.32);
    let crossed = continuousSurf && prevBehind <= bias && behind > bias;
    var blocked = smoothstep(bias, bias + penumbra, behind) * thickFade * emitterFade;
    if (crossed) {
      blocked = max(blocked, emitterFade * 0.76 * smoothstep(bias, bias + penumbra * 0.58, behind));
    }
    blocked *= 1.0 - farDepthBase;
    let contactW = mix(1.0, 0.62, frac);
    maxOcc = max(maxOcc, blocked * contactW);
    accOcc += blocked * contactW;
    weightSum += contactW;
    prevBehind = behind;
    prevTapZ = zTap;
    if (maxOcc > 0.92 && s >= 6) {
      break;
    }
  }

  let meanOcc = accOcc / max(0.001, weightSum);
  let combinedOcc = clamp(maxOcc * 0.80 + meanOcc * 0.40, 0.0, 0.95);
  return 1.0 - combinedOcc;
}

// Map viewport UV into camera-transformed world UV (with subject-pivoted dolly framing, rotation, and steady pump-free 3D overscan).
fn cameraUv(uv: vec2f, cam: vec4f, angleRad: f32, aspect: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  let totalOrbit = u.pointerExtra.xy + camOrbit;
  let orbitMag = clamp(length(totalOrbit), 0.0, 1.35);
  // Steady engagement envelope prevents V-bounce zoom pumping when the pointer crosses stage center (0, 0).
  let ptrParallaxEnv = select(0.0, clamp(u.pointerParams.z, 0.0, 1.0), u.pointerParams.w < 0.5 && ds > 0.01);
  let camOrbitEnv = smoothstep(0.0, 0.35, length(camOrbit)) * 0.85;
  let camPanEnv = smoothstep(0.0, 0.025, length(cam.xy)) * 0.65;
  let steadyEngage = max(max(ptrParallaxEnv, camOrbitEnv), max(orbitMag * 0.85, camPanEnv));
  // Symmetric overscan covers wide-angle 3D camera perspective orbit + POM parallax without border mirroring.
  let orbitZoom = 1.0 + (0.056 + 0.016 * clamp(1.0 - dp.fPxNorm, 0.0, 0.5)) * steadyEngage * ds;
  let s = max(0.5, cam.z * orbitZoom);
  let dollyFactor = clamp((cam.z - 1.0) * 12.5, 0.0, 1.0);
  let pivot = mix(vec2f(0.5), clamp(dp.subjectUv, vec2f(0.28, 0.34), vec2f(0.72, 0.62)), 0.26 * ds * dollyFactor);
  var rel = (uv - pivot) - cam.xy;
  if (abs(angleRad) > 0.0001) {
    let cs = cos(-angleRad);
    let sn = sin(-angleRad);
    let metric = vec2f(rel.x * aspect, rel.y);
    let rot = vec2f(metric.x * cs - metric.y * sn, metric.x * sn + metric.y * cs);
    rel = vec2f(rot.x / max(0.1, aspect), rot.y);
  }
  return pivot + rel / s;
}

// Compute object-fit: contain UV and inside-frame mask for a texture of size texSize inside resolution.
fn containScale(res: vec2f, texSize: vec2f) -> vec2f {
  let stageAspect = res.x / max(1.0, res.y);
  let texAspect = texSize.x / max(1.0, texSize.y);
  var scale = vec2f(1.0, 1.0);
  if (texAspect > stageAspect) {
    scale.y = stageAspect / texAspect;
  } else {
    scale.x = texAspect / stageAspect;
  }
  return scale;
}

fn containUvRaw(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let cuv = (uv - vec2f(0.5)) / containScale(res, texSize) + vec2f(0.5);
  let inside = select(0.0, 1.0, cuv.x >= 0.0 && cuv.x <= 1.0 && cuv.y >= 0.0 && cuv.y <= 1.0);
  return vec3f(cuv, inside);
}

fn containUv(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let raw = containUvRaw(uv, res, texSize);
  return vec3f(mirrorClampUv(raw.xy), raw.z);
}

// Unified 3D virtual camera rig angles/translation derived from 3D Look pointer + shot orbit + camera pan.
fn cameraRig3D(dp: DepthParams, cam: vec4f, camOrbit: vec2f) -> vec2f {
  let strength = dp.depthStrength * dp.parallaxScale;
  let orbitVec = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35));
  let camPan = clamp(-cam.xy * 18.0, vec2f(-0.75), vec2f(0.75));
  return (orbitVec + camPan * 0.55) * strength;
}

// True 3D pinhole camera projective homography (Ry(yaw) * Rx(pitch) anchored at screen center).
// Preserves 100% of straight architectural lines (windows, railings, pillars) while rotating the whole 3D space!
fn projectCameraHomographyUv(baseUv: vec2f, texSize: vec2f, fPx: f32, rig: vec2f) -> vec2f {
  let yaw = rig.x * 0.038;    // ~2.2 deg true 3D perspective yaw
  let pitch = rig.y * 0.027;  // ~1.5 deg true 3D perspective pitch
  let cy = cos(yaw);
  let sy = sin(yaw);
  let cp = cos(pitch);
  let sp = sin(pitch);
  let safeSize = max(vec2f(1.0), texSize);
  let rayXY = (baseUv - vec2f(0.5)) * safeSize / max(16.0, fPx);
  let ry1 = rayXY.y * cp - sp;
  let rz1 = rayXY.y * sp + cp;
  let dx = rayXY.x * cy + rz1 * sy;
  let dy = ry1;
  let dz = max(0.25, -rayXY.x * sy + rz1 * cy);
  let tanYaw = sy / max(0.25, cy);
  let tanPitch = sp / max(0.25, cp * cy);
  let homRay = vec2f(dx / dz - tanYaw, dy / dz + tanPitch);
  return homRay * (fPx / safeSize) + vec2f(0.5);
}

fn rigidParallaxShift(baseUv: vec2f, texSize: vec2f, dp: DepthParams, rig: vec2f, cam: vec4f) -> vec2f {
  let strength = dp.depthStrength * dp.parallaxScale;
  let texAspect = clamp(texSize.x / max(1.0, texSize.y), 0.56, 2.40);
  let aspectIso = vec2f(1.0, clamp(sqrt(texAspect / 1.7778) * 1.04, 0.84, 1.24));
  let focalGain = clamp(1.08 / max(0.55, dp.fPxNorm), 0.82, 1.20);
  let radial = -(baseUv - dp.subjectUv) * ((cam.z - 1.0) * 0.26 * strength);
  let raw = rig * vec2f(0.0108, 0.0088) * aspectIso * focalGain + radial;
  let maxShift = 0.0125 * strength;
  let len = length(raw);
  return select(vec2f(0.0), raw * min(1.0, maxShift / max(len, 1e-6)), len > 0.00015);
}

fn depthPivot(dp: DepthParams) -> f32 {
  let invPivot = 1.0 / clamp(dp.subjectZ, 1.0, 8.0);
  return clamp((invPivot - dp.invMin) / max(1e-4, dp.invMax - dp.invMin), 0.25, 0.72);
}

// Fast uniform-branched POM heightfield lookup (avoids eager 1080p RG8 textureLoad inside WGSL select()).
fn samplePomDepth(
  depthTex: texture_2d<f32>,
  aaDepthTex: texture_2d<f32>,
  uv: vec2f,
  dDims: vec2i,
  hasAaFloat: bool
) -> f32 {
  if (hasAaFloat) {
    return textureSampleLevel(aaDepthTex, texSampler, uv, 0.0).r;
  }
  return decodeNormInvDepthFast(depthTex, uv, dDims);
}

// Rigid Whole-3D-Space Camera Rig + Adaptive Sub-Pixel POM + Directional Disocclusion Fill:
// 1) Moves the entire 3D space rigidly via true 3D pinhole perspective homography (100% straight window frames).
// 2) Ray-marches the morphologically closed, cliff-sharpened rgba16float heightfield with adaptive sub-texel
//    steps (8..28) + 5-step binary refinement + far-side-biased secant root on continuous surfaces.
// 3) Detects true disocclusion cliff walls (curD - prevD > 0.12 strictly below the foreground top) and returns
//    a clean background anchor + unit away-vector so sampleHoleColor fills tiny revealed gaps purely from
//    background-depth taps (zero foreground smear, zero AI background pass).
fn parallaxContainUv(
  camUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  aaDepthTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  camOrbit: vec2f
) -> ParallaxHit {
  let rawBase = containUvRaw(camUv, res, texSize);
  let insideOverscan = select(0.0, 1.0, rawBase.x >= -0.08 && rawBase.x <= 1.08 && rawBase.y >= -0.08 && rawBase.y <= 1.08);
  let baseUv = mirrorClampUv(rawBase.xy);
  let strength = dp.depthStrength * dp.parallaxScale;
  if (dp.hasDepth <= 0.5 || strength <= 0.01 || insideOverscan <= 0.5) {
    return ParallaxHit(baseUv, baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let rig = cameraRig3D(dp, cam, camOrbit);
  let dollyDelta = (cam.z - 1.0) * strength;
  if (length(rig) <= 0.002 && abs(dollyDelta) <= 0.001) {
    return ParallaxHit(baseUv, baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let safeSize = max(vec2f(1.0), texSize);
  let fPx = max(16.0, dp.fPxNorm * max(safeSize.x, safeSize.y));
  let homUv = projectCameraHomographyUv(baseUv, safeSize, fPx, rig);
  let shiftUv = rigidParallaxShift(baseUv, safeSize, dp, rig, cam);
  let shiftLen = length(shiftUv);
  if (shiftLen <= 0.00015) {
    let clampedHom = mirrorClampUv(homUv);
    return ParallaxHit(clampedHom, clampedHom, clampedHom, rawBase.z, 0.0, 0.0);
  }

  let dPivot = depthPivot(dp);
  let aaDims = textureDimensions(aaDepthTex);
  let hasAaFloat = aaDims.x > 4u;
  let aaSize = max(vec2f(16.0), vec2f(aaDims));
  let dDims = vec2i(textureDimensions(depthTex));

  // Adaptive sub-texel front-to-back rigid POM march (8..28 steps, <=0.625px/step).
  let shiftPx = length(shiftUv * select(safeSize, aaSize, hasAaFloat));
  let nSteps = clamp(i32(ceil(shiftPx * 1.6)), 8, 28);
  let invSteps = 1.0 / f32(nSteps);
  var prevT = 1.0;
  let startUv = mirrorClampUv(homUv + shiftUv * (1.0 - dPivot));
  let startD = samplePomDepth(depthTex, aaDepthTex, startUv, dDims, hasAaFloat);
  var prevUv = startUv;
  var prevD = startD;
  var prevPrevD = startD;
  var hit = startD >= 1.0;
  var hiT = 1.0;
  var loT = 0.0;

  if (!hit) {
    for (var s: i32 = 1; s <= nSteps; s++) {
      let curT = 1.0 - f32(s) * invSteps;
      let curUv = mirrorClampUv(homUv + shiftUv * (curT - dPivot));
      let curD = samplePomDepth(depthTex, aaDepthTex, curUv, dDims, hasAaFloat);
      if (curD >= curT) {
        // Stepping from far background into a vertical foreground cliff wall (strictly below the foreground top)
        // means this pixel was hidden behind the foreground in the still. Preserve thin foreground structures
        // whose top surface sits right at curT (curD - curT <= invSteps * 1.15).
        if (hasAaFloat && (curD - prevD) > 0.12 && (curD - curT) > invSteps * 1.15) {
          let awayPx = (prevUv - curUv) * aaSize;
          let awayUnit = awayPx / max(length(awayPx), 1e-4);
          let holeUv = mirrorClampUv(prevUv + awayUnit * (2.0 / aaSize));
          let bgNear = min(prevD, prevPrevD);
          let bgPlateUv = mirrorClampUv(homUv + shiftUv * (bgNear - dPivot));
          return ParallaxHit(holeUv, awayUnit, bgPlateUv, rawBase.z, 1.0, bgNear);
        }
        hit = true;
        hiT = prevT;
        loT = curT;
        break;
      }
      prevPrevD = prevD;
      prevD = curD;
      prevUv = curUv;
      prevT = curT;
    }
  }

  var finalT = 0.0;
  if (hit) {
    // 5-step binary refinement + far-side-biased linear secant root -> sub-pixel crisp silhouettes, zero hair smear!
    var aT = hiT;
    var bT = loT;
    for (var r: i32 = 0; r < 5; r++) {
      let midT = 0.5 * (aT + bT);
      let midUv = mirrorClampUv(homUv + shiftUv * (midT - dPivot));
      let midD = samplePomDepth(depthTex, aaDepthTex, midUv, dDims, hasAaFloat);
      if (midD >= midT) { bT = midT; } else { aT = midT; }
    }
    let uvA = mirrorClampUv(homUv + shiftUv * (aT - dPivot));
    let uvB = mirrorClampUv(homUv + shiftUv * (bT - dPivot));
    let dA = samplePomDepth(depthTex, aaDepthTex, uvA, dDims, hasAaFloat);
    let dB = samplePomDepth(depthTex, aaDepthTex, uvB, dDims, hasAaFloat);
    let errA = dA - aT;
    let errB = dB - bT;
    let denom = errB - errA;
    let rawFrac = select(0.0, clamp(-errA / denom, 0.0, 1.0), abs(denom) > 1e-5);
    let cliffSlope = clamp(denom / max(1e-4, aT - bT), 0.0, 10.0);
    let fracClean = rawFrac * (1.0 - clamp((cliffSlope - 2.0) * 0.25, 0.0, 0.85));
    finalT = aT + (bT - aT) * fracClean;
  }

  let pUv = mirrorClampUv(homUv + shiftUv * (finalT - dPivot));
  return ParallaxHit(pUv, pUv, pUv, rawBase.z, 0.0, finalT);
}

// Directional background fan for tiny disocclusion slivers revealed behind moving foreground edges.
// Fans perpendicular (across) to camera motion and slightly deeper into the background (+along),
// strictly rejecting foreground taps via nearest-texel depth checks so subject edges never smear into the gap.
fn sampleHoleColor(
  tex: texture_2d<f32>,
  aaDepthTex: texture_2d<f32>,
  holeUv: vec2f,
  awayUnit: vec2f,
  bgNear: f32
) -> vec3f {
  let aaDims = vec2i(textureDimensions(aaDepthTex));
  let aaSize = max(vec2f(16.0), vec2f(aaDims));
  let along = awayUnit / aaSize;
  let across = vec2f(-awayUnit.y, awayUnit.x) / aaSize;
  var sum = vec3f(0.0);
  var total = 0.0;
  for (var k: i32 = -3; k <= 3; k++) {
    for (var j: i32 = 0; j < 3; j++) {
      let p = mirrorClampUv(holeUv + across * (f32(k) * 1.6) + along * (f32(j) * 2.2));
      let tc = clamp(vec2i(floor(p * aaSize)), vec2i(0), aaDims - vec2i(1));
      let tapN = textureLoad(aaDepthTex, tc, 0).r;
      if (tapN <= bgNear + 0.08) {
        let w = 1.0 / (1.0 + abs(f32(k)) * 0.45 + f32(j) * 0.35);
        sum += textureSampleLevel(tex, texSampler, p, 0.0).rgb * w;
        total += w;
      }
    }
  }
  if (total > 1e-4) {
    return sum / total;
  }
  return textureSampleLevel(tex, texSampler, holeUv, 0.0).rgb;
}

fn resolveParallaxSample(
  worldUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  aaDepthTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  camOrbit: vec2f
) -> ParallaxSample {
  let hit = parallaxContainUv(worldUv, res, texSize, depthTex, aaDepthTex, dp, cam, camOrbit);
  let revealed = hit.disocc > 0.5;
  var zScene = dp.subjectZ;
  var skyScene = 0.0;
  if (hit.inside > 0.5 && dp.hasDepth > 0.5 && dp.depthStrength > 0.01) {
    let tap = decodeDepthFast(depthTex, hit.tuv, dp);
    if (revealed) {
      let invSpan = max(1e-4, dp.invMax - dp.invMin);
      zScene = clamp(1.0 / max(dp.invMin + hit.dBg * invSpan, 1e-4), 0.1, 150.0);
      skyScene = tap.y;
    } else {
      zScene = tap.x;
      skyScene = tap.y;
    }
  }
  return ParallaxSample(hit.tuv, hit.inside, zScene, skyScene, true, revealed);
}

// Project a particle/fog plane at metric depth planeZ using the exact same 3D camera homography & rigid POM shift.
fn planeParallaxUv(worldUv: vec2f, cam: vec4f, planeZ: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ptrShift = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35));
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return worldUv + ptrShift * (0.012 * dp.parallaxScale);
  }
  let strength = dp.depthStrength * dp.parallaxScale;
  if (strength <= 0.01) { return worldUv; }
  let res = u.timeParams.xy;
  let size = max(dp.texSize, vec2f(1.0));
  let scale = containScale(res, size);
  let baseUv = (worldUv - vec2f(0.5)) / scale + vec2f(0.5);
  let rig = cameraRig3D(dp, cam, camOrbit);
  let fPx = max(16.0, dp.fPxNorm * max(size.x, size.y));
  let homUv = projectCameraHomographyUv(baseUv, size, fPx, rig);
  let shiftUv = rigidParallaxShift(baseUv, size, dp, rig, cam);
  let d = (1.0 / max(planeZ, 0.15) - dp.invMin) / max(1e-4, dp.invMax - dp.invMin);
  return worldUv + ((homUv - baseUv) + shiftUv * clamp(d - depthPivot(dp), -1.0, 1.45)) * scale;
}
`;

export const WGSL_SAMPLE_SCENE = /* wgsl */ `
// Sample a still texture with continuous Depth+Normal 2.5D parallax, view-dependent 3D grazing sheen,
// adaptive IGN-rotated optical thin-lens bokeh, UV refraction, CA, and grading.
fn sampleScene(
  tex: texture_2d<f32>,
  depthTex: texture_2d<f32>,
  warpDepthTex: texture_2d<f32>,
  normalAoTex: texture_2d<f32>,
  plateTex: texture_2d<f32>,
  texSize: vec2f,
  uv: vec2f,
  res: vec2f,
  cam: vec4f,
  angleRad: f32,
  camBlur: f32,
  rackActive: f32,
  t: f32,
  cueT: f32,
  lightCueT: f32,
  atmo: u32,
  light: u32,
  shotSeed: f32,
  dp: DepthParams,
  applyGrading: bool,
  hasSceneSeg: bool,
  camOrbit: vec2f,
  allowCrisp: bool
) -> SceneResult {
  let aspect = res.x / max(1.0, res.y);
  let frameMask = containUvRaw(uv, res, texSize).z;
  let camUv = cameraUv(uv, cam, angleRad, aspect, dp, camOrbit);
  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01;
  var zPreDist = dp.subjectZ;
  if (hasDepth && (atmo == 1u || atmo == 3u || atmo == 5u || atmo == 7u || atmo == 9u || atmo == 12u)) {
    let baseCuv = containUv(camUv, res, texSize);
    if (baseCuv.z > 0.5) {
      zPreDist = decodeDepthFast(depthTex, baseCuv.xy, dp).x;
      if (hasSceneSeg) {
        zPreDist = snapDepthWithSceneSeg(zPreDist, baseCuv.xy, dp, 0.04);
      }
    }
  }
  let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, cam.w, shotSeed, cam, dp, zPreDist, hasDepth, 0.0, 0.0, camOrbit);
  let warpedUv = camUv + dist.xy;
  let mapped = parallaxContainUv(warpedUv, res, texSize, depthTex, warpDepthTex, dp, cam, camOrbit);
  let tuv = mapped.tuv;
  let revealedHole = mapped.disocc > 0.5;
  let inside = select(mapped.inside, frameMask, cam.z >= 0.999);

  let radial = (uv - vec2f(0.5)) * dist.z;
  var rgb: vec3f;
  let depthDims = vec2i(textureDimensions(depthTex));
  if (revealedHole) {
    let holeFallback = sampleHoleColor(tex, warpDepthTex, tuv, mapped.bgUv, mapped.dBg);
    if (dp.hasDepth > 1.5 && textureDimensions(plateTex).x > 4u) {
      let plate = textureSampleLevel(plateTex, texSampler, mapped.bgPlateUv, 0.0);
      rgb = mix(holeFallback, plate.rgb, smoothstep(0.15, 0.70, plate.a));
    } else {
      rgb = holeFallback;
    }
  } else {
    rgb = sampleRgbWithCa(tex, tuv, radial, dist.z);
    if (allowCrisp) {
      rgb = sampleCrispStill(tex, tuv, texSize, rgb);
    }
  }

  var zCenter = dp.subjectZ;
  var skyCenter = 0.0;
  if (hasDepth && inside > 0.0) {
    let invSpan = max(1e-4, dp.invMax - dp.invMin);
    var uRaw = mapped.dBg;
    if (!revealedHole) {
      uRaw = decodeNormInvDepthFast(depthTex, tuv, depthDims);
    }
    zCenter = clamp(1.0 / max(dp.invMin + uRaw * invSpan, 1e-4), 0.1, 150.0);
    skyCenter = decodeSkyFastDims(depthTex, tuv, depthDims);

    // Subtle view-dependent 3D surface normal shading & Fresnel grazing sheen when camera orbits/pans.
    // Strictly zero when the camera is stationary so static artwork stays bit-faithful.
    let eyePos = cameraEyePos3D(texSize, dp, cam, camOrbit);
    if (!revealedHole && length(eyePos) > 0.002 && skyCenter < 0.85 && textureDimensions(normalAoTex).x > 4u) {
      let nAo = sampleNormalAo(normalAoTex, tuv);
      let pos3D = unprojectPos(tuv, zCenter, texSize, dp.fPxNorm);
      let v0 = normalize(-pos3D);
      let v1 = normalize(eyePos - pos3D);
      let ndotv0 = clamp(dot(nAo.xyz, v0), 0.05, 1.0);
      let ndotv1 = clamp(dot(nAo.xyz, v1), 0.05, 1.0);
      let fresnelDelta = pow(1.0 - ndotv1, 3.2) - pow(1.0 - ndotv0, 3.2);
      let curLuma = dot(rgb, vec3f(0.299, 0.587, 0.114));
      let surfMask = (1.0 - smoothstep(0.25, 0.80, skyCenter)) * dp.depthStrength * nAo.w;
      let viewShiftShade = clamp((ndotv1 - ndotv0) * 0.16 + fresnelDelta * 0.14, -0.070, 0.080) * surfMask;
      let specLift = max(0.0, fresnelDelta) * smoothstep(0.18, 0.85, curLuma) * 0.11 * surfMask;
      rgb = clamp(rgb * (1.0 + viewShiftShade) + vec3f(specLift), vec3f(0.0), vec3f(1.0));
    }
  }
  let opticalDof = hasDepth && (camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0);

  if ((camBlur > 0.001 || opticalDof) && inside > 0.0) {
    // Convert output pixels to image UVs after object-fit: contain.
    let fit = min(res.x / texSize.x, res.y / texSize.y);
    let pxStep = 1.0 / max(vec2f(1.0), texSize * fit);
    let resScale = select(clamp(max(res.x, res.y) / 960.0, 0.65, 2.25), lensResolutionScale(res), opticalDof);

    if (opticalDof) {
      let blurAmt = clamp(camBlur, 0.0, 1.0);
      let cocParams = computeOpticalCoc(zCenter, dp, blurAmt);
      let coc = cocParams.x;
      let invF = cocParams.y;
      let focalDeadzone = cocParams.z;
      let invSpread = cocParams.w;
      let cocScale = dp.depthStrength * smoothstep(0.045, 0.18, max(0.0, dp.invMax - dp.invMin));
      // 4-tap near-field CoC dilation lets defocused foreground bokeh feather gently across in-focus background edges.
      let probeR = pxStep * resScale * mix(3.2, 4.4, blurAmt);
      let p0 = decodeDepthZInvDims(depthTex, mirrorClampUv(tuv + vec2f( probeR.x,  probeR.y * 0.35)), depthDims, dp);
      let p1 = decodeDepthZInvDims(depthTex, mirrorClampUv(tuv + vec2f(-probeR.x, -probeR.y * 0.35)), depthDims, dp);
      let p2 = decodeDepthZInvDims(depthTex, mirrorClampUv(tuv + vec2f(-probeR.x * 0.35,  probeR.y)), depthDims, dp);
      let p3 = decodeDepthZInvDims(depthTex, mirrorClampUv(tuv + vec2f( probeR.x * 0.35, -probeR.y)), depthDims, dp);
      let c0 = opticalCocCurve(abs(p0.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p0.x);
      let c1 = opticalCocCurve(abs(p1.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p1.x);
      let c2 = opticalCocCurve(abs(p2.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p2.x);
      let c3 = opticalCocCurve(abs(p3.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p3.x);
      let nearMaxCoc = max(max(c0, c1), max(c2, c3));
      let gatherCoc = max(coc, nearMaxCoc * 0.65);
      if (gatherCoc * resScale > 0.055) {
        let dofRadius = pxStep * resScale * gatherCoc * 6.0;
        let ang = interleavedGradientNoise(uv * res) * 6.2831853;
        let cs = cos(ang);
        let sn = sin(ang);
        let centerWeight = mix(0.92, 0.14, smoothstep(0.04, 0.85, coc));
        let farCocOpen = smoothstep(0.10, 0.48, coc);
        let centerAcc = srgbToLinear(rgb);
        var dofSum = centerAcc * centerWeight;
        var dofWeight = max(0.0001, centerWeight);
        for (var i: i32 = 0; i < 16; i++) {
          let tap = VOGEL16[i];
          let rotTap = vec2f(tap.x * cs - tap.y * sn, tap.x * sn + tap.y * cs);
          let sUv = mirrorClampUv(tuv + rotTap * dofRadius);
          let zInv = decodeDepthZInvDims(depthTex, sUv, depthDims, dp);
          let tapZ = zInv.x;
          let tapInvZ = zInv.y;
          let tapCoc = opticalCocCurve(abs(tapInvZ - invF), focalDeadzone, invSpread) * cocScale;
          let tapRgb = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
          let tapLuma = dot(tapRgb, vec3f(0.299, 0.587, 0.114));
          let bokehBoost = 1.0 + smoothstep(0.80, 0.99, tapLuma) * gatherCoc * 0.28;
          // Pure depth bleed rejection: closer in-focus foreground gets 0 weight; blurry closer surfaces scale by own CoC.
          let closerAmt = invSmooth(zCenter * 0.84, zCenter * 0.96, tapZ);
          let fartherAmt = smoothstep(zCenter * 1.04, zCenter * 1.20, tapZ);
          let baseDepthW = 0.015 + 0.985 * max(coc, tapCoc);
          let closerW = tapCoc * smoothstep(0.08, 0.28, tapCoc);
          let fartherW = mix(0.03, baseDepthW, farCocOpen);
          let depthW = mix(mix(baseDepthW, closerW, closerAmt), fartherW, fartherAmt * (1.0 - closerAmt));
          let w = depthW * bokehBoost;
          dofSum += srgbToLinear(tapRgb) * w;
          dofWeight += w;
        }
        let dofMix = max(smoothstep(0.055, 0.32, coc * resScale),
                         0.48 * smoothstep(0.15, 0.75, nearMaxCoc));
        rgb = linearToSrgb(mix(centerAcc, dofSum / dofWeight, dofMix));
      }
    }

    if (!opticalDof) {
      let radius = pxStep * resScale * (6.0 * clamp(camBlur, 0.0, 1.0));
      let angle = interleavedGradientNoise(uv * res) * 3.14159265;
      let axis = vec2f(cos(angle), sin(angle));
      let rotation = mat2x2f(axis, vec2f(-axis.y, axis.x));
      var bSum = srgbToLinear(rgb);
      var total = 1.0;
      for (var i: i32 = 0; i < 16; i++) {
        let tap = VOGEL16[i];
        let offset = (rotation * tap) * radius;
        let w = 1.0 - 0.84 * dot(tap, tap);
        let a = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv + offset), 0.0).rgb;
        let b = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv - offset), 0.0).rgb;
        bSum += (srgbToLinear(a) + srgbToLinear(b)) * w;
        total += 2.0 * w;
      }
      rgb = linearToSrgb(bSum / total);
    }
  }

  if (inside > 0.0 && applyGrading) {
    rgb = applyColorGrade(rgb, uv, res, t, atmo, light, 1.0, zCenter, dp, hasDepth, false);
  }

  let undistorted = abs(dist.x) + abs(dist.y) < 1e-6;
  let px = ParallaxSample(tuv, inside, zCenter, skyCenter, undistorted, revealedHole);
  return SceneResult(vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)) * inside, inside), px);
}
`;
