"use strict";
/**
 * Self-contained offline WebGL2 PBR glTF 2.0 (.glb) viewer & deterministic renderer.
 *
 * Shared by:
 *   - Media Library (inline 3D stage, fullscreen 3D inspector, PNG snapshot & 6-view turnaround export)
 *   - Soundstage HyperFrames & Stage overlay (deterministic seek(t) animation + MP4 export)
 *
 * Zero external CDN dependencies; served locally from /page-common/glb_viewer.js.
 */
(() => {
  if (globalThis.H3GlbViewer) return;

  const GLB_MAGIC = 0x46546c67; // "glTF"
  const CHUNK_JSON = 0x4e4f534a;
  const CHUNK_BIN = 0x004e4942;

  const TYPE_COMPONENTS = {
    SCALAR: 1,
    VEC2: 2,
    VEC3: 3,
    VEC4: 4,
    MAT2: 4,
    MAT3: 9,
    MAT4: 16,
  };

  const COMPONENT_INFO = {
    5120: {bytes: 1, max: 127, read: (dv, o) => dv.getInt8(o)},
    5121: {bytes: 1, max: 255, read: (dv, o) => dv.getUint8(o)},
    5122: {bytes: 2, max: 32767, read: (dv, o) => dv.getInt16(o, true)},
    5123: {bytes: 2, max: 65535, read: (dv, o) => dv.getUint16(o, true)},
    5125: {bytes: 4, max: 4294967295, read: (dv, o) => dv.getUint32(o, true)},
    5126: {bytes: 4, max: 1, read: (dv, o) => dv.getFloat32(o, true)},
  };

  const LIGHTING_PRESETS = {
    studio: {
      keyDir: [0.58, 0.72, 0.62],
      keyColor: [1.55, 1.52, 1.48],
      fillDir: [-0.72, 0.34, 0.45],
      fillColor: [0.62, 0.72, 0.88],
      rimDir: [-0.2, 0.55, -0.82],
      rimColor: [0.85, 0.92, 1.05],
      skyColor: [0.42, 0.46, 0.54],
      groundColor: [0.16, 0.17, 0.21],
      clay: 0.0,
    },
    warm: {
      keyDir: [0.64, 0.68, 0.52],
      keyColor: [1.75, 1.42, 1.06],
      fillDir: [-0.7, 0.28, 0.48],
      fillColor: [0.48, 0.62, 0.84],
      rimDir: [-0.25, 0.52, -0.82],
      rimColor: [1.15, 0.84, 0.58],
      skyColor: [0.48, 0.41, 0.35],
      groundColor: [0.18, 0.14, 0.12],
      clay: 0.0,
    },
    dramatic: {
      keyDir: [0.76, 0.56, 0.34],
      keyColor: [2.15, 2.02, 1.9],
      fillDir: [-0.65, 0.18, 0.45],
      fillColor: [0.22, 0.3, 0.46],
      rimDir: [-0.45, 0.62, -0.72],
      rimColor: [1.2, 1.45, 1.85],
      skyColor: [0.2, 0.23, 0.3],
      groundColor: [0.06, 0.07, 0.09],
      clay: 0.0,
    },
    clay: {
      keyDir: [0.54, 0.76, 0.58],
      keyColor: [1.52, 1.5, 1.48],
      fillDir: [-0.72, 0.36, 0.46],
      fillColor: [0.58, 0.62, 0.68],
      rimDir: [-0.15, 0.58, -0.82],
      rimColor: [0.78, 0.82, 0.88],
      skyColor: [0.44, 0.45, 0.48],
      groundColor: [0.18, 0.18, 0.2],
      clay: 1.0,
    },
  };

  const BG_COLORS = {
    transparent: [0, 0, 0, 0],
    dark: [0.055, 0.072, 0.1, 1],
    light: [0.945, 0.955, 0.97, 1],
    grid: [0, 0, 0, 0],
  };

  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const easeOutCubic = (x) => 1 - Math.pow(1 - clamp01(x), 3);

  // -- Minimal 4x4 column-major matrix math -----------------------------------
  function mat4Identity() {
    return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
      out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function mat4FromTRS(t, r, s) {
    const tx = t ? t[0] : 0, ty = t ? t[1] : 0, tz = t ? t[2] : 0;
    let qx = r ? r[0] : 0, qy = r ? r[1] : 0, qz = r ? r[2] : 0, qw = r ? r[3] : 1;
    const ql = Math.hypot(qx, qy, qz, qw) || 1;
    qx /= ql; qy /= ql; qz /= ql; qw /= ql;
    const sx = s ? s[0] : 1, sy = s ? s[1] : 1, sz = s ? s[2] : 1;

    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;

    return new Float32Array([
      (1 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0,
      (xy - wz) * sy, (1 - (xx + zz)) * sy, (yz + wx) * sy, 0,
      (xz + wy) * sz, (yz - wx) * sz, (1 - (xx + yy)) * sz, 0,
      tx, ty, tz, 1,
    ]);
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    let xl = Math.hypot(xx, xy, xz);
    if (xl < 1e-6) {
      xx = 1; xy = 0; xz = 0;
    } else {
      xx /= xl; xy /= xl; xz /= xl;
    }

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  function mat3NormalFromMat4(m) {
    const a00 = m[0], a01 = m[1], a02 = m[2];
    const a10 = m[4], a11 = m[5], a12 = m[6];
    const a20 = m[8], a21 = m[9], a22 = m[10];
    const b01 = a22 * a11 - a12 * a21;
    const b11 = -a22 * a10 + a12 * a20;
    const b21 = a21 * a10 - a11 * a20;
    let det = a00 * b01 + a01 * b11 + a02 * b21;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-10) {
      return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
    det = 1.0 / det;
    return new Float32Array([
      b01 * det, (-a22 * a01 + a02 * a21) * det, (a12 * a01 - a02 * a11) * det,
      b11 * det, (a22 * a00 - a02 * a20) * det, (-a12 * a00 + a02 * a10) * det,
      b21 * det, (-a21 * a00 + a01 * a20) * det, (a11 * a00 - a01 * a10) * det,
    ]);
  }

  // -- GLB 2.0 binary parser --------------------------------------------------
  function readAccessorFloat(gltf, bin, accessorIndex) {
    const acc = gltf.accessors?.[accessorIndex];
    if (!acc) return null;
    const numComp = TYPE_COMPONENTS[acc.type] || 1;
    const info = COMPONENT_INFO[acc.componentType];
    if (!info) return null;
    const count = acc.count || 0;
    const out = new Float32Array(count * numComp);
    if (acc.bufferView != null) {
      const bv = gltf.bufferViews[acc.bufferView];
      const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const stride = bv.byteStride || (numComp * info.bytes);
      const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
      const normalized = Boolean(acc.normalized);
      for (let i = 0; i < count; i++) {
        const row = baseOffset + i * stride;
        for (let c = 0; c < numComp; c++) {
          let v = info.read(dv, row + c * info.bytes);
          if (normalized && acc.componentType !== 5126) {
            v = acc.componentType === 5120 || acc.componentType === 5122
              ? Math.max(-1, v / info.max)
              : v / info.max;
          }
          out[i * numComp + c] = v;
        }
      }
    }
    return {data: out, count, numComp};
  }

  function readAccessorIndices(gltf, bin, accessorIndex) {
    const acc = gltf.accessors?.[accessorIndex];
    if (!acc || acc.bufferView == null) return null;
    const bv = gltf.bufferViews[acc.bufferView];
    const info = COMPONENT_INFO[acc.componentType];
    if (!info) return null;
    const count = acc.count || 0;
    const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = bv.byteStride || info.bytes;
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    const out = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = info.read(dv, baseOffset + i * stride);
    }
    return out;
  }

  function computeSmoothNormals(positions, indices) {
    const normals = new Float32Array(positions.length);
    const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(positions.length / 9);
    for (let t = 0; t < triCount; t++) {
      const i0 = indices ? indices[t * 3] : t * 3;
      const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
      const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;
      const ax = positions[i0 * 3], ay = positions[i0 * 3 + 1], az = positions[i0 * 3 + 2];
      const bx = positions[i1 * 3], by = positions[i1 * 3 + 1], bz = positions[i1 * 3 + 2];
      const cx = positions[i2 * 3], cy = positions[i2 * 3 + 1], cz = positions[i2 * 3 + 2];
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      normals[i0 * 3] += nx; normals[i0 * 3 + 1] += ny; normals[i0 * 3 + 2] += nz;
      normals[i1 * 3] += nx; normals[i1 * 3 + 1] += ny; normals[i1 * 3 + 2] += nz;
      normals[i2 * 3] += nx; normals[i2 * 3 + 1] += ny; normals[i2 * 3 + 2] += nz;
    }
    for (let i = 0; i < normals.length; i += 3) {
      const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
      if (l > 1e-8) {
        normals[i] /= l;
        normals[i + 1] /= l;
        normals[i + 2] /= l;
      } else {
        normals[i] = 0; normals[i + 1] = 1; normals[i + 2] = 0;
      }
    }
    return normals;
  }

  function decodeDataUri(uri) {
    const match = /^data:([^;,]+)?(?:;base64)?,(.*)$/i.exec(uri || "");
    if (!match) return null;
    const mime = match[1] || "image/png";
    const binStr = atob(match[2]);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    return {bytes, mime};
  }

  function parseGlb(buffer) {
    if (!buffer || buffer.byteLength < 20) {
      throw new Error("Invalid GLB file (too small).");
    }
    const dv = new DataView(buffer);
    const magic = dv.getUint32(0, true);
    const version = dv.getUint32(4, true);
    if (magic !== GLB_MAGIC || version !== 2) {
      throw new Error("Unsupported 3D file: expected binary glTF 2.0 (.glb).");
    }
    let offset = 12;
    let gltf = null;
    let bin = new Uint8Array(0);
    while (offset + 8 <= buffer.byteLength) {
      const chunkLen = dv.getUint32(offset, true);
      const chunkType = dv.getUint32(offset + 4, true);
      const start = offset + 8;
      const end = Math.min(buffer.byteLength, start + chunkLen);
      if (chunkType === CHUNK_JSON) {
        const text = new TextDecoder("utf-8").decode(new Uint8Array(buffer, start, end - start));
        gltf = JSON.parse(text);
      } else if (chunkType === CHUNK_BIN) {
        bin = new Uint8Array(buffer, start, end - start);
      }
      offset = start + chunkLen;
    }
    if (!gltf) throw new Error("GLB missing JSON scene chunk.");

    // Extract embedded images
    const images = (gltf.images || []).map((img) => {
      if (img.bufferView != null) {
        const bv = gltf.bufferViews[img.bufferView];
        const start = bv.byteOffset || 0;
        const bytes = bin.slice(start, start + bv.byteLength);
        return {bytes, mime: img.mimeType || "image/png"};
      }
      if (typeof img.uri === "string" && img.uri.startsWith("data:")) {
        return decodeDataUri(img.uri);
      }
      return null;
    });

    const textureToImage = (texInfo) => {
      if (!texInfo || texInfo.index == null) return -1;
      const tex = gltf.textures?.[texInfo.index];
      return tex && tex.source != null ? tex.source : -1;
    };

    const primitives = [];
    let totalVertices = 0;
    let totalTriangles = 0;
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];

    const addMesh = (meshIndex, worldMat) => {
      const mesh = gltf.meshes?.[meshIndex];
      if (!mesh || !Array.isArray(mesh.primitives)) return;
      const normalMat = mat3NormalFromMat4(worldMat);

      for (const prim of mesh.primitives) {
        if (prim.mode != null && prim.mode !== 4) continue; // Triangles only
        const posAcc = readAccessorFloat(gltf, bin, prim.attributes?.POSITION);
        if (!posAcc || posAcc.count === 0) continue;

        const positions = new Float32Array(posAcc.count * 3);
        const m = worldMat;
        for (let i = 0; i < posAcc.count; i++) {
          const x = posAcc.data[i * 3], y = posAcc.data[i * 3 + 1], z = posAcc.data[i * 3 + 2];
          const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
          const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
          const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
          positions[i * 3] = wx;
          positions[i * 3 + 1] = wy;
          positions[i * 3 + 2] = wz;
          if (wx < min[0]) min[0] = wx;
          if (wy < min[1]) min[1] = wy;
          if (wz < min[2]) min[2] = wz;
          if (wx > max[0]) max[0] = wx;
          if (wy > max[1]) max[1] = wy;
          if (wz > max[2]) max[2] = wz;
        }

        const indices = prim.indices != null ? readAccessorIndices(gltf, bin, prim.indices) : null;

        let normals;
        const normAcc = readAccessorFloat(gltf, bin, prim.attributes?.NORMAL);
        if (normAcc && normAcc.count === posAcc.count) {
          normals = new Float32Array(posAcc.count * 3);
          const nm = normalMat;
          for (let i = 0; i < posAcc.count; i++) {
            const nx = normAcc.data[i * 3], ny = normAcc.data[i * 3 + 1], nz = normAcc.data[i * 3 + 2];
            let wx = nm[0] * nx + nm[3] * ny + nm[6] * nz;
            let wy = nm[1] * nx + nm[4] * ny + nm[7] * nz;
            let wz = nm[2] * nx + nm[5] * ny + nm[8] * nz;
            const len = Math.hypot(wx, wy, wz) || 1;
            normals[i * 3] = wx / len;
            normals[i * 3 + 1] = wy / len;
            normals[i * 3 + 2] = wz / len;
          }
        } else {
          normals = computeSmoothNormals(positions, indices);
        }

        const uvAcc = readAccessorFloat(gltf, bin, prim.attributes?.TEXCOORD_0);
        const uvs = uvAcc && uvAcc.count === posAcc.count
          ? uvAcc.data
          : new Float32Array(posAcc.count * 2);

        const colAcc = readAccessorFloat(gltf, bin, prim.attributes?.COLOR_0);
        let colors = null;
        if (colAcc && colAcc.count === posAcc.count) {
          colors = new Float32Array(posAcc.count * 4);
          for (let i = 0; i < posAcc.count; i++) {
            colors[i * 4] = colAcc.data[i * colAcc.numComp];
            colors[i * 4 + 1] = colAcc.data[i * colAcc.numComp + 1];
            colors[i * 4 + 2] = colAcc.data[i * colAcc.numComp + 2];
            colors[i * 4 + 3] = colAcc.numComp >= 4 ? colAcc.data[i * colAcc.numComp + 3] : 1.0;
          }
        }

        const mat = prim.material != null ? (gltf.materials?.[prim.material] || {}) : {};
        const pbr = mat.pbrMetallicRoughness || {};
        const baseColorFactor = Array.isArray(pbr.baseColorFactor)
          ? pbr.baseColorFactor.slice(0, 4)
          : [0.84, 0.86, 0.9, 1.0];
        const metallicFactor = typeof pbr.metallicFactor === "number" ? pbr.metallicFactor : 0.08;
        const roughnessFactor = typeof pbr.roughnessFactor === "number" ? pbr.roughnessFactor : 0.55;
        const emissiveFactor = Array.isArray(mat.emissiveFactor) ? mat.emissiveFactor.slice(0, 3) : [0, 0, 0];

        totalVertices += posAcc.count;
        totalTriangles += indices ? Math.floor(indices.length / 3) : Math.floor(posAcc.count / 3);

        primitives.push({
          positions,
          normals,
          uvs,
          colors,
          indices,
          vertexCount: posAcc.count,
          material: {
            baseColorFactor,
            metallicFactor,
            roughnessFactor,
            emissiveFactor,
            baseColorImage: textureToImage(pbr.baseColorTexture),
            mrImage: textureToImage(pbr.metallicRoughnessTexture),
            emissiveImage: textureToImage(mat.emissiveTexture),
            doubleSided: mat.doubleSided !== false,
            alphaMode: mat.alphaMode || "OPAQUE",
            alphaCutoff: typeof mat.alphaCutoff === "number" ? mat.alphaCutoff : 0.5,
          },
        });
      }
    };

    const visitNode = (nodeIdx, parentMat) => {
      const node = gltf.nodes?.[nodeIdx];
      if (!node) return;
      const local = Array.isArray(node.matrix) && node.matrix.length === 16
        ? new Float32Array(node.matrix)
        : mat4FromTRS(node.translation, node.rotation, node.scale);
      const world = mat4Multiply(parentMat, local);
      if (node.mesh != null) addMesh(node.mesh, world);
      if (Array.isArray(node.children)) {
        for (const childIdx of node.children) visitNode(childIdx, world);
      }
    };

    const identity = mat4Identity();
    const sceneObj = gltf.scenes?.[gltf.scene ?? 0];
    if (sceneObj && Array.isArray(sceneObj.nodes) && sceneObj.nodes.length) {
      for (const n of sceneObj.nodes) visitNode(n, identity);
    } else if (Array.isArray(gltf.nodes) && gltf.nodes.length) {
      const childSet = new Set();
      for (const n of gltf.nodes) {
        for (const c of (n.children || [])) childSet.add(c);
      }
      for (let i = 0; i < gltf.nodes.length; i++) {
        if (!childSet.has(i)) visitNode(i, identity);
      }
    } else if (Array.isArray(gltf.meshes)) {
      for (let i = 0; i < gltf.meshes.length; i++) addMesh(i, identity);
    }

    if (!primitives.length) {
      throw new Error("GLB contains no renderable triangle meshes.");
    }

    const center = [
      (min[0] + max[0]) * 0.5,
      (min[1] + max[1]) * 0.5,
      (min[2] + max[2]) * 0.5,
    ];
    let radius = 0;
    for (const p of primitives) {
      const arr = p.positions;
      for (let i = 0; i < arr.length; i += 3) {
        const d = Math.hypot(arr[i] - center[0], arr[i + 1] - center[1], arr[i + 2] - center[2]);
        if (d > radius) radius = d;
      }
    }
    radius = Math.max(radius, 1e-4);

    return {
      primitives,
      images,
      bounds: {center, radius, min, max},
      stats: {
        vertices: totalVertices,
        triangles: totalTriangles,
        meshes: primitives.length,
        textures: images.filter(Boolean).length,
        hasTextures: primitives.some((p) => p.material.baseColorImage >= 0),
      },
    };
  }

  // -- WebGL2 Shaders (Cook-Torrance PBR + Studio 3-point + Wireframe) --------
  const VS_SOURCE = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    layout(location = 1) in vec3 aNorm;
    layout(location = 2) in vec2 aUv;
    layout(location = 3) in vec4 aCol;

    uniform mat4 uModel;
    uniform mat4 uViewProj;
    uniform mat3 uNormalMat;
    uniform float uHasVertexColor;

    out vec3 vWorldPos;
    out vec3 vNormal;
    out vec2 vUv;
    out vec4 vColor;

    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vNormal = normalize(uNormalMat * aNorm);
      vUv = aUv;
      vColor = mix(vec4(1.0), aCol, uHasVertexColor);
      gl_Position = uViewProj * wp;
    }
  `;

  const FS_SOURCE = `#version 300 es
    precision highp float;
    in vec3 vWorldPos;
    in vec3 vNormal;
    in vec2 vUv;
    in vec4 vColor;

    uniform vec3 uCamPos;
    uniform vec4 uBaseColorFactor;
    uniform float uMetallicFactor;
    uniform float uRoughnessFactor;
    uniform vec3 uEmissiveFactor;
    uniform float uHasBaseTex;
    uniform float uHasMrTex;
    uniform float uHasEmissiveTex;
    uniform float uAlphaCutoff;
    uniform float uClayMode;

    uniform sampler2D uBaseTex;
    uniform sampler2D uMrTex;
    uniform sampler2D uEmissiveTex;

    uniform vec3 uKeyDir;
    uniform vec3 uKeyColor;
    uniform vec3 uFillDir;
    uniform vec3 uFillColor;
    uniform vec3 uRimDir;
    uniform vec3 uRimColor;
    uniform vec3 uSkyColor;
    uniform vec3 uGroundColor;

    out vec4 outColor;

    const float PI = 3.14159265359;

    vec3 srgbToLinear(vec3 c) {
      return pow(max(c, vec3(0.0)), vec3(2.2));
    }

    vec3 linearToSrgb(vec3 c) {
      return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
    }

    vec3 acesFilm(vec3 x) {
      float a = 2.51;
      float b = 0.03;
      float c = 2.43;
      float d = 0.59;
      float e = 0.14;
      return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
    }

    float distGGX(vec3 N, vec3 H, float roughness) {
      float a = roughness * roughness;
      float a2 = a * a;
      float NdotH = max(dot(N, H), 0.0);
      float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
      return a2 / max(PI * denom * denom, 0.0001);
    }

    float geomSmith(float NdotV, float NdotL, float roughness) {
      float r = roughness + 1.0;
      float k = (r * r) / 8.0;
      float gv = NdotV / (NdotV * (1.0 - k) + k);
      float gl = NdotL / (NdotL * (1.0 - k) + k);
      return gv * gl;
    }

    vec3 evalLight(vec3 N, vec3 V, vec3 Ldir, vec3 Lcol, vec3 albedo, float metallic, float roughness, vec3 F0) {
      vec3 L = normalize(Ldir);
      vec3 H = normalize(V + L);
      float NdotL = max(dot(N, L), 0.0);
      if (NdotL <= 0.0) return vec3(0.0);
      float NdotV = max(dot(N, V), 0.001);
      float NDF = distGGX(N, H, roughness);
      float G = geomSmith(NdotV, NdotL, roughness);
      vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0);
      vec3 spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
      vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
      return (kD * albedo / PI + spec) * Lcol * NdotL;
    }

    void main() {
      vec4 base = uBaseColorFactor * vColor;
      if (uHasBaseTex > 0.5) {
        vec4 tex = texture(uBaseTex, vUv);
        base.rgb *= srgbToLinear(tex.rgb);
        base.a *= tex.a;
      } else {
        base.rgb = srgbToLinear(base.rgb);
      }
      if (uAlphaCutoff > 0.0 && base.a < uAlphaCutoff) discard;

      float metallic = clamp(uMetallicFactor, 0.0, 1.0);
      float roughness = clamp(uRoughnessFactor, 0.08, 1.0);
      if (uHasMrTex > 0.5) {
        vec4 mr = texture(uMrTex, vUv);
        roughness = clamp(roughness * mr.g, 0.08, 1.0);
        metallic = clamp(metallic * mr.b, 0.0, 1.0);
      }

      vec3 albedo = mix(base.rgb, vec3(0.64, 0.65, 0.68), uClayMode);
      metallic = mix(metallic, 0.04, uClayMode);
      roughness = mix(roughness, 0.62, uClayMode);

      vec3 N = normalize(vNormal);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(uCamPos - vWorldPos);
      vec3 F0 = mix(vec3(0.04), albedo, metallic);

      vec3 Lo = vec3(0.0);
      Lo += evalLight(N, V, uKeyDir, uKeyColor, albedo, metallic, roughness, F0);
      Lo += evalLight(N, V, uFillDir, uFillColor, albedo, metallic, roughness, F0);
      Lo += evalLight(N, V, uRimDir, uRimColor, albedo, metallic, roughness, F0);

      // Hemisphere ambient + subtle metallic reflection proxy
      float hemi = N.y * 0.5 + 0.5;
      vec3 ambColor = mix(uGroundColor, uSkyColor, hemi);
      vec3 R = reflect(-V, N);
      float rHemi = R.y * 0.5 + 0.5;
      vec3 envSpec = mix(uGroundColor * 0.9, uSkyColor * 1.45, rHemi) * (1.0 - roughness * 0.65);
      vec3 fresnel = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 5.0);
      vec3 ambient = (1.0 - metallic) * albedo * ambColor * 0.85 + fresnel * envSpec * 0.72;

      vec3 emissive = uEmissiveFactor;
      if (uHasEmissiveTex > 0.5) {
        emissive *= srgbToLinear(texture(uEmissiveTex, vUv).rgb);
      }
      emissive *= (1.0 - uClayMode);

      vec3 color = acesFilm(ambient + Lo + emissive);
      outColor = vec4(linearToSrgb(color), base.a);
    }
  `;

  const WIRE_VS = `#version 300 es
    precision highp float;
    layout(location = 0) in vec3 aPos;
    uniform mat4 uModel;
    uniform mat4 uViewProj;
    void main() {
      gl_Position = uViewProj * uModel * vec4(aPos, 1.0);
      gl_Position.z -= 0.0005 * gl_Position.w;
    }
  `;

  const WIRE_FS = `#version 300 es
    precision highp float;
    uniform vec4 uWireColor;
    out vec4 outColor;
    void main() {
      outColor = uWireColor;
    }
  `;

  function compileProgram(gl, vsSrc, fsSrc) {
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh) || "Shader compile error";
        gl.deleteShader(sh);
        throw new Error(log);
      }
      return sh;
    };
    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || "Program link error";
      gl.deleteProgram(prog);
      throw new Error(log);
    }
    return prog;
  }

  async function decodeImageElement(entry) {
    if (!entry || !entry.bytes) return null;
    const blob = new Blob([entry.bytes], {type: entry.mime || "image/png"});
    if (typeof createImageBitmap === "function") {
      try {
        return await createImageBitmap(blob, {imageOrientation: "none"});
      } catch {
        // Fallback to HTMLImageElement below
      }
    }
    return new Promise((resolve) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); resolve(null); };
      img.src = url;
    });
  }

  // Small shared in-memory URL -> ArrayBuffer cache (FIFO capped at 12 models)
  const bufferCache = new Map();
  async function fetchGlbBuffer(url) {
    if (bufferCache.has(url)) return bufferCache.get(url);
    const res = await fetch(url, {credentials: "same-origin"});
    if (!res.ok) throw new Error(`Failed to load 3D model (${res.status})`);
    const buf = await res.arrayBuffer();
    bufferCache.set(url, buf);
    while (bufferCache.size > 12) {
      bufferCache.delete(bufferCache.keys().next().value);
    }
    return buf;
  }

  function buildWireframeIndices(prim) {
    const triCount = prim.indices ? Math.floor(prim.indices.length / 3) : Math.floor(prim.vertexCount / 3);
    // Cap wireframe density for huge meshes so viewport stays 60fps
    const stride = triCount > 60000 ? 2 : 1;
    const out = new Uint32Array(Math.ceil(triCount / stride) * 6);
    let p = 0;
    for (let t = 0; t < triCount; t += stride) {
      const i0 = prim.indices ? prim.indices[t * 3] : t * 3;
      const i1 = prim.indices ? prim.indices[t * 3 + 1] : t * 3 + 1;
      const i2 = prim.indices ? prim.indices[t * 3 + 2] : t * 3 + 2;
      out[p++] = i0; out[p++] = i1;
      out[p++] = i1; out[p++] = i2;
      out[p++] = i2; out[p++] = i0;
    }
    return out.subarray(0, p);
  }

  function computeMotionPose(t, duration, motion = {}) {
    const dur = Math.max(0.2, Number(duration) || 4.0);
    const u = clamp01((Number(t) || 0) / dur);
    const preset = String(motion.preset || "turntable").toLowerCase();
    const speed = Math.max(0.1, Math.min(4.0, Number(motion.speed ?? 1.0) || 1.0));
    const baseAz = Number(motion.azimuth ?? 25) || 0;
    const baseEl = Number(motion.elevation ?? 16) || 0;
    const baseZoom = Math.max(0.4, Math.min(2.5, Number(motion.zoom ?? 1.0) || 1.0));

    let azimuth = baseAz;
    let elevation = baseEl;
    let zoom = baseZoom;
    let panY = 0;

    if (preset === "turntable") {
      azimuth = baseAz + u * 360 * speed;
    } else if (preset === "hero_arc") {
      const phase = u * Math.PI * 2 * speed;
      azimuth = baseAz + Math.sin(phase) * 38;
      elevation = baseEl + Math.sin(phase * 0.5) * 7;
    } else if (preset === "float_inspect") {
      const phase = u * Math.PI * 2 * speed;
      azimuth = baseAz + Math.sin(phase) * 26;
      elevation = baseEl + Math.cos(phase) * 4;
      panY = Math.sin(phase) * 0.055;
    } else if (preset === "reveal_zoom") {
      const e = easeOutCubic(Math.min(1, u * speed));
      azimuth = baseAz - 34 + 54 * e;
      zoom = baseZoom * (0.72 + 0.34 * e);
    }
    return {
      azimuth,
      elevation,
      zoom,
      panX: 0,
      panY,
      lighting: motion.lighting || "studio",
      wireframe: Boolean(motion.wireframe),
      background: motion.transparent_bg === false ? "dark" : "transparent",
    };
  }

  function createViewer(canvas, options = {}) {
    if (!canvas) throw new Error("Canvas element is required.");
    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      throw new Error("WebGL2 is unavailable in this browser context.");
    }

    const state = {
      interactive: options.interactive !== false,
      autoRotate: Boolean(options.autoRotate),
      autoRotateSpeed: Number(options.autoRotateSpeed ?? 26) || 26,
      lighting: options.lighting || "studio",
      background: options.background || "transparent",
      wireframe: Boolean(options.wireframe),
      azimuth: Number(options.azimuth ?? 28),
      elevation: Number(options.elevation ?? 16),
      zoom: Number(options.zoom ?? 1.0),
      panX: Number(options.panX ?? 0),
      panY: Number(options.panY ?? 0),
      fov: Number(options.fov ?? 36),
      disposed: false,
    };

    const prog = compileProgram(gl, VS_SOURCE, FS_SOURCE);
    const wireProg = compileProgram(gl, WIRE_VS, WIRE_FS);

    const loc = {};
    for (const name of [
      "uModel", "uViewProj", "uNormalMat", "uHasVertexColor",
      "uCamPos", "uBaseColorFactor", "uMetallicFactor", "uRoughnessFactor", "uEmissiveFactor",
      "uHasBaseTex", "uHasMrTex", "uHasEmissiveTex", "uAlphaCutoff", "uClayMode",
      "uBaseTex", "uMrTex", "uEmissiveTex",
      "uKeyDir", "uKeyColor", "uFillDir", "uFillColor", "uRimDir", "uRimColor",
      "uSkyColor", "uGroundColor",
    ]) {
      loc[name] = gl.getUniformLocation(prog, name);
    }
    const wireLoc = {
      uModel: gl.getUniformLocation(wireProg, "uModel"),
      uViewProj: gl.getUniformLocation(wireProg, "uViewProj"),
      uWireColor: gl.getUniformLocation(wireProg, "uWireColor"),
    };

    // Fallback 1x1 white texture
    const fallbackTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, fallbackTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    let gpuScene = null;
    let loadSeq = 0;
    let readyPromise = Promise.resolve(null);
    let rafId = 0;
    let lastTick = 0;

    function disposeScene() {
      if (!gpuScene) return;
      for (const item of gpuScene.primitives) {
        if (item.vao) gl.deleteVertexArray(item.vao);
        for (const buf of item.buffers) gl.deleteBuffer(buf);
      }
      for (const tex of gpuScene.textures) {
        if (tex) gl.deleteTexture(tex);
      }
      gpuScene = null;
    }

    function createTextureFromImage(img) {
      if (!img) return null;
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      return tex;
    }

    function ensureSize(overrideW = 0, overrideH = 0) {
      const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
      const w = overrideW > 0 ? Math.round(overrideW) : Math.max(2, Math.round((canvas.clientWidth || canvas.width || 640) * dpr));
      const h = overrideH > 0 ? Math.round(overrideH) : Math.max(2, Math.round((canvas.clientHeight || canvas.height || 360) * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
    }

    function render(overrideW = 0, overrideH = 0, overrideBg = null) {
      if (state.disposed) return;
      ensureSize(overrideW, overrideH);
      const bg = BG_COLORS[overrideBg || state.background] || BG_COLORS.transparent;
      gl.clearColor(bg[0], bg[1], bg[2], bg[3]);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!gpuScene) return;

      const aspect = Math.max(0.1, canvas.width / Math.max(1, canvas.height));
      const fovRad = (state.fov * Math.PI) / 180;
      const dist = 2.85 / Math.max(0.25, Math.min(5.0, state.zoom));
      const az = (state.azimuth * Math.PI) / 180;
      const el = (Math.max(-86, Math.min(86, state.elevation)) * Math.PI) / 180;

      const target = [state.panX, state.panY, 0];
      const eye = [
        target[0] + dist * Math.cos(el) * Math.sin(az),
        target[1] + dist * Math.sin(el),
        target[2] + dist * Math.cos(el) * Math.cos(az),
      ];

      const view = mat4LookAt(eye, target, [0, 1, 0]);
      const proj = mat4Perspective(fovRad, aspect, 0.05, 50.0);
      const viewProj = mat4Multiply(proj, view);
      const model = gpuScene.modelMatrix;
      const normalMat = gpuScene.normalMatrix;

      const light = LIGHTING_PRESETS[state.lighting] || LIGHTING_PRESETS.studio;

      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.useProgram(prog);
      gl.uniformMatrix4fv(loc.uModel, false, model);
      gl.uniformMatrix4fv(loc.uViewProj, false, viewProj);
      gl.uniformMatrix3fv(loc.uNormalMat, false, normalMat);
      gl.uniform3fv(loc.uCamPos, eye);
      gl.uniform3fv(loc.uKeyDir, light.keyDir);
      gl.uniform3fv(loc.uKeyColor, light.keyColor);
      gl.uniform3fv(loc.uFillDir, light.fillDir);
      gl.uniform3fv(loc.uFillColor, light.fillColor);
      gl.uniform3fv(loc.uRimDir, light.rimDir);
      gl.uniform3fv(loc.uRimColor, light.rimColor);
      gl.uniform3fv(loc.uSkyColor, light.skyColor);
      gl.uniform3fv(loc.uGroundColor, light.groundColor);
      gl.uniform1f(loc.uClayMode, light.clay);
      gl.uniform1i(loc.uBaseTex, 0);
      gl.uniform1i(loc.uMrTex, 1);
      gl.uniform1i(loc.uEmissiveTex, 2);

      const drawPass = (wantBlend) => {
        if (wantBlend) {
          gl.enable(gl.BLEND);
          gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
        } else {
          gl.disable(gl.BLEND);
          gl.depthMask(true);
        }
        for (const item of gpuScene.primitives) {
          const isBlend = item.material.alphaMode === "BLEND";
          if (isBlend !== wantBlend) continue;
          if (item.material.doubleSided) gl.disable(gl.CULL_FACE);
          else { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }

          gl.uniform1f(loc.uHasVertexColor, item.hasColors ? 1.0 : 0.0);
          gl.uniform4fv(loc.uBaseColorFactor, item.material.baseColorFactor);
          gl.uniform1f(loc.uMetallicFactor, item.material.metallicFactor);
          gl.uniform1f(loc.uRoughnessFactor, item.material.roughnessFactor);
          gl.uniform3fv(loc.uEmissiveFactor, item.material.emissiveFactor);
          gl.uniform1f(loc.uAlphaCutoff, item.material.alphaMode === "MASK" ? item.material.alphaCutoff : 0.0);

          const baseTex = item.material.baseColorImage >= 0 ? gpuScene.textures[item.material.baseColorImage] : null;
          const mrTex = item.material.mrImage >= 0 ? gpuScene.textures[item.material.mrImage] : null;
          const emTex = item.material.emissiveImage >= 0 ? gpuScene.textures[item.material.emissiveImage] : null;

          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, baseTex || fallbackTex);
          gl.uniform1f(loc.uHasBaseTex, baseTex ? 1.0 : 0.0);

          gl.activeTexture(gl.TEXTURE1);
          gl.bindTexture(gl.TEXTURE_2D, mrTex || fallbackTex);
          gl.uniform1f(loc.uHasMrTex, mrTex ? 1.0 : 0.0);

          gl.activeTexture(gl.TEXTURE2);
          gl.bindTexture(gl.TEXTURE_2D, emTex || fallbackTex);
          gl.uniform1f(loc.uHasEmissiveTex, emTex ? 1.0 : 0.0);

          gl.bindVertexArray(item.vao);
          if (item.indexBuffer) {
            gl.drawElements(gl.TRIANGLES, item.indexCount, gl.UNSIGNED_INT, 0);
          } else {
            gl.drawArrays(gl.TRIANGLES, 0, item.vertexCount);
          }
        }
      };

      drawPass(false);
      drawPass(true);
      gl.depthMask(true);
      gl.disable(gl.BLEND);

      if (state.wireframe) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(wireProg);
        gl.uniformMatrix4fv(wireLoc.uModel, false, model);
        gl.uniformMatrix4fv(wireLoc.uViewProj, false, viewProj);
        const wireCol = (overrideBg || state.background) === "light"
          ? [0.1, 0.22, 0.35, 0.48]
          : [0.22, 0.78, 0.98, 0.46];
        gl.uniform4fv(wireLoc.uWireColor, wireCol);
        for (const item of gpuScene.primitives) {
          if (!item.wireBuffer || !item.wireCount) continue;
          gl.bindVertexArray(item.vao);
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, item.wireBuffer);
          gl.drawElements(gl.LINES, item.wireCount, gl.UNSIGNED_INT, 0);
          if (item.indexBuffer) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, item.indexBuffer);
        }
        gl.disable(gl.BLEND);
      }

      gl.bindVertexArray(null);
    }

    async function loadBuffer(arrayBuffer) {
      const seq = ++loadSeq;
      const parsed = parseGlb(arrayBuffer);
      const decodedImages = await Promise.all(parsed.images.map(decodeImageElement));
      if (state.disposed || seq !== loadSeq) {
        for (const img of decodedImages) {
          if (img && typeof img.close === "function") img.close();
        }
        return null;
      }
      disposeScene();

      const textures = decodedImages.map((img) => {
        const tex = createTextureFromImage(img);
        if (img && typeof img.close === "function") img.close();
        return tex;
      });

      const scale = 1.0 / parsed.bounds.radius;
      const c = parsed.bounds.center;
      const modelMatrix = new Float32Array([
        scale, 0, 0, 0,
        0, scale, 0, 0,
        0, 0, scale, 0,
        -c[0] * scale, -c[1] * scale, -c[2] * scale, 1,
      ]);
      const normalMatrix = mat3NormalFromMat4(modelMatrix);

      const gpuPrims = parsed.primitives.map((prim) => {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const buffers = [];

        const bindAttr = (attrLoc, data, size) => {
          const buf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(attrLoc);
          gl.vertexAttribPointer(attrLoc, size, gl.FLOAT, false, 0, 0);
          buffers.push(buf);
        };

        bindAttr(0, prim.positions, 3);
        bindAttr(1, prim.normals, 3);
        bindAttr(2, prim.uvs, 2);
        if (prim.colors) {
          bindAttr(3, prim.colors, 4);
        } else {
          gl.disableVertexAttribArray(3);
          gl.vertexAttrib4f(3, 1, 1, 1, 1);
        }

        let indexBuffer = null;
        let indexCount = 0;
        if (prim.indices) {
          indexBuffer = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, prim.indices, gl.STATIC_DRAW);
          buffers.push(indexBuffer);
          indexCount = prim.indices.length;
        }

        const wireData = buildWireframeIndices(prim);
        let wireBuffer = null;
        if (wireData.length) {
          wireBuffer = gl.createBuffer();
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wireBuffer);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireData, gl.STATIC_DRAW);
          buffers.push(wireBuffer);
          if (indexBuffer) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
        }

        gl.bindVertexArray(null);
        return {
          vao,
          buffers,
          indexBuffer,
          indexCount,
          wireBuffer,
          wireCount: wireData.length,
          vertexCount: prim.vertexCount,
          hasColors: Boolean(prim.colors),
          material: prim.material,
        };
      });

      gpuScene = {
        primitives: gpuPrims,
        textures,
        modelMatrix,
        normalMatrix,
        bounds: parsed.bounds,
        stats: parsed.stats,
      };
      render();
      syncAutoRotateLoop();
      return {stats: parsed.stats, bounds: parsed.bounds};
    }

    function loadUrl(url) {
      readyPromise = fetchGlbBuffer(url).then((buf) => loadBuffer(buf));
      return readyPromise;
    }

    function syncAutoRotateLoop() {
      if (state.disposed) return;
      if (state.autoRotate && gpuScene && !rafId) {
        lastTick = performance.now();
        const step = (now) => {
          if (state.disposed || !state.autoRotate || !gpuScene) {
            rafId = 0;
            return;
          }
          const dt = Math.min(0.1, Math.max(0, (now - lastTick) / 1000));
          lastTick = now;
          state.azimuth = (state.azimuth + state.autoRotateSpeed * dt) % 360;
          render();
          rafId = requestAnimationFrame(step);
        };
        rafId = requestAnimationFrame(step);
      } else if ((!state.autoRotate || !gpuScene) && rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    }

    // -- Interactive orbit / pan / zoom controls ------------------------------
    const listeners = [];
    let drag = null;
    if (state.interactive) {
      const on = (el, ev, fn, opts) => {
        el.addEventListener(ev, fn, opts);
        listeners.push(() => el.removeEventListener(ev, fn, opts));
      };
      on(canvas, "contextmenu", (e) => e.preventDefault());
      on(canvas, "pointerdown", (e) => {
        if (e.button !== 0 && e.button !== 2) return;
        e.preventDefault();
        const pan = e.button === 2 || e.shiftKey;
        drag = {
          id: e.pointerId,
          pan,
          x: e.clientX,
          y: e.clientY,
          az: state.azimuth,
          el: state.elevation,
          px: state.panX,
          py: state.panY,
        };
        canvas.setPointerCapture?.(e.pointerId);
        canvas.style.cursor = "grabbing";
      });
      on(canvas, "pointermove", (e) => {
        if (!drag || e.pointerId !== drag.id) return;
        const dx = e.clientX - drag.x;
        const dy = e.clientY - drag.y;
        if (drag.pan) {
          const factor = 2.2 / (Math.max(200, canvas.clientHeight || 400) * Math.max(0.3, state.zoom));
          state.panX = Math.max(-2, Math.min(2, drag.px - dx * factor));
          state.panY = Math.max(-2, Math.min(2, drag.py + dy * factor));
        } else {
          state.azimuth = drag.az - dx * 0.48;
          state.elevation = Math.max(-85, Math.min(85, drag.el + dy * 0.38));
        }
        render();
      });
      const finishDrag = (e) => {
        if (!drag || e.pointerId !== drag.id) return;
        drag = null;
        canvas.releasePointerCapture?.(e.pointerId);
        canvas.style.cursor = "grab";
      };
      on(canvas, "pointerup", finishDrag);
      on(canvas, "pointercancel", finishDrag);
      on(canvas, "wheel", (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        state.zoom = Math.max(0.35, Math.min(4.2, state.zoom * factor));
        render();
      }, {passive: false});
      on(canvas, "dblclick", () => {
        state.azimuth = 28;
        state.elevation = 16;
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        render();
      });
      canvas.style.cursor = "grab";
      canvas.style.touchAction = "none";
    }

    let resizeObserver = null;
    if (typeof ResizeObserver === "function") {
      resizeObserver = new ResizeObserver(() => {
        if (!state.disposed) render();
      });
      resizeObserver.observe(canvas);
    }

    async function captureSnapshotBlob({width = 1280, height = 1280, background = null} = {}) {
      await readyPromise;
      const prevW = canvas.width;
      const prevH = canvas.height;
      render(width, height, background);
      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Snapshot encoding failed."))), "image/png");
      });
      if (!state.disposed) {
        canvas.width = prevW;
        canvas.height = prevH;
        render();
      }
      return blob;
    }

    async function captureTurnaroundBlob({cellSize = 512, background = "dark"} = {}) {
      await readyPromise;
      const views = [
        {label: "FRONT", az: 0, el: 10},
        {label: "3/4 RIGHT", az: 45, el: 14},
        {label: "RIGHT", az: 90, el: 10},
        {label: "BACK", az: 180, el: 10},
        {label: "LEFT", az: 270, el: 10},
        {label: "TOP 3/4", az: 315, el: 34},
      ];
      const cols = 3, rows = 2;
      const sheet = document.createElement("canvas");
      sheet.width = cellSize * cols;
      sheet.height = cellSize * rows;
      const ctx = sheet.getContext("2d");
      ctx.fillStyle = background === "light" ? "#eef1f5" : "#0e121a";
      ctx.fillRect(0, 0, sheet.width, sheet.height);

      const saved = {
        az: state.azimuth, el: state.elevation, zoom: state.zoom,
        px: state.panX, py: state.panY, bg: state.background,
        w: canvas.width, h: canvas.height,
      };
      try {
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        for (let i = 0; i < views.length; i++) {
          const v = views[i];
          state.azimuth = v.az;
          state.elevation = v.el;
          render(cellSize, cellSize, background);
          const col = i % cols;
          const row = Math.floor(i / cols);
          const x = col * cellSize;
          const y = row * cellSize;
          ctx.drawImage(canvas, x, y, cellSize, cellSize);
          ctx.strokeStyle = background === "light" ? "rgba(15,23,42,0.12)" : "rgba(255,255,255,0.1)";
          ctx.strokeRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
          ctx.font = "600 13px Inter, system-ui, sans-serif";
          ctx.fillStyle = background === "light" ? "rgba(15,23,42,0.72)" : "rgba(248,250,252,0.75)";
          ctx.fillText(v.label, x + 14, y + 24);
        }
      } finally {
        state.azimuth = saved.az;
        state.elevation = saved.el;
        state.zoom = saved.zoom;
        state.panX = saved.px;
        state.panY = saved.py;
        state.background = saved.bg;
        if (!state.disposed) {
          canvas.width = saved.w;
          canvas.height = saved.h;
          render();
        }
      }
      return new Promise((resolve, reject) => {
        sheet.toBlob((b) => (b ? resolve(b) : reject(new Error("Turnaround sheet encoding failed."))), "image/png");
      });
    }

    return {
      loadUrl,
      loadBuffer,
      ready: () => readyPromise,
      render: () => render(),
      getStats: () => gpuScene?.stats || null,
      getState: () => ({...state}),
      setOptions(patch = {}) {
        Object.assign(state, patch);
        render();
        syncAutoRotateLoop();
      },
      resetView() {
        state.azimuth = 28;
        state.elevation = 16;
        state.zoom = 1.0;
        state.panX = 0;
        state.panY = 0;
        render();
      },
      setTimelinePose(t, duration, motion = {}) {
        const pose = computeMotionPose(t, duration, motion);
        state.azimuth = pose.azimuth;
        state.elevation = pose.elevation;
        state.zoom = pose.zoom;
        state.panX = pose.panX;
        state.panY = pose.panY;
        state.lighting = pose.lighting;
        state.wireframe = pose.wireframe;
        state.background = pose.background;
        render();
      },
      captureSnapshotBlob,
      captureTurnaroundBlob,
      dispose() {
        state.disposed = true;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = 0;
        resizeObserver?.disconnect();
        for (const off of listeners) off();
        disposeScene();
        gl.deleteTexture(fallbackTex);
        gl.deleteProgram(prog);
        gl.deleteProgram(wireProg);
      },
    };
  }

  globalThis.H3GlbViewer = {
    parseGlb,
    createViewer,
    computeMotionPose,
    LIGHTING_PRESETS: Object.keys(LIGHTING_PRESETS),
  };
})();
