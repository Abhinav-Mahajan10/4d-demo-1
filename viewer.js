// LivingGS free-viewpoint demo: plays a streamed 3D Gaussian scene and lets the viewer move the camera freely.
// The renderer follows gsplat's classic rasteriser as our pipeline uses it: EWA projection with eps2d added to the
// 2D covariance, degree-2 SH colour (+0.5, clamped at 0), alpha = min(0.999, opacity * exp(power)), cut below 1/255,
// back-to-front over a black background, Gaussians nearer than the dataset's near plane skipped.
// Scene files are written by tools/export_scene.py (format described there).

const $ = (s) => document.querySelector(s);
const TEXW = 2048; // texture width in texels; 2 texels per Gaussian -> 1024 Gaussians per row
const PER_ROW = TEXW / 2;

// ---------------------------------------------------------------------------------------------- float16 helpers
const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer);
function toHalf(v) {
  _f[0] = v;
  const x = _u[0], sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >> (1 - e);
    return sign | ((m + 0x1000) >> 13);
  }
  if (e >= 31) return sign | 0x7c00;
  return sign | ((e << 10) + ((m + 0x1000) >> 13));
}
const OPA_HALF = new Uint16Array(256).map((_, i) => toHalf(i / 255));

// ---------------------------------------------------------------------------------------------- small linear algebra
const v3 = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => v3.scale(a, 1 / (v3.len(a) || 1)),
};
// rotate vector v about unit axis k by angle t (Rodrigues)
function rot(v, k, t) {
  const c = Math.cos(t), s = Math.sin(t), kv = v3.cross(k, v), d = v3.dot(k, v) * (1 - c);
  return [v[0] * c + kv[0] * s + k[0] * d, v[1] * c + kv[1] * s + k[1] * d, v[2] * c + kv[2] * s + k[2] * d];
}
// camera: position p and axes x (right), y (down), z (forward) in world coordinates (OpenCV convention)
function camFromC2W(m) {
  return { p: [m[3], m[7], m[11]], x: [m[0], m[4], m[8]], y: [m[1], m[5], m[9]], z: [m[2], m[6], m[10]] };
}
function orthonormalize(c) {
  const z = v3.norm(c.z), x = v3.norm(v3.cross(c.y, z)), y = v3.cross(z, x);
  return { p: c.p, x, y, z };
}
function quatFromAxes(c) {
  // rotation matrix with columns x, y, z
  const m00 = c.x[0], m01 = c.y[0], m02 = c.z[0], m10 = c.x[1], m11 = c.y[1], m12 = c.z[1], m20 = c.x[2], m21 = c.y[2], m22 = c.z[2];
  const tr = m00 + m11 + m22;
  let w, x, y, z;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    w = 0.25 * s; x = (m21 - m12) / s; y = (m02 - m20) / s; z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s; x = 0.25 * s; y = (m01 + m10) / s; z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s; x = (m01 + m10) / s; y = 0.25 * s; z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s; x = (m02 + m20) / s; y = (m12 + m21) / s; z = 0.25 * s;
  }
  return [w, x, y, z];
}
function axesFromQuat([w, x, y, z]) {
  return {
    x: [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    y: [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    z: [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  };
}
function slerp(a, b, t) {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (d < 0) { b = b.map((v) => -v); d = -d; }
  if (d > 0.9995) {
    const r = a.map((v, i) => v + (b[i] - v) * t), n = Math.hypot(...r);
    return r.map((v) => v / n);
  }
  const th = Math.acos(d), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
  return a.map((v, i) => v * wa + b[i] * wb);
}

// ---------------------------------------------------------------------------------------------- shaders
const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D u_dyn, u_sh;
uniform mat4 u_view;           // world -> camera (OpenCV: x right, y down, z forward)
uniform vec2 u_focal, u_center, u_viewport;
uniform vec3 u_campos;
uniform float u_near, u_covInv, u_shRange, u_eps2d;
in vec2 a_corner;
in uint a_id;
out vec2 v_d;
flat out vec3 v_conic;
flat out vec4 v_col;
float shb(uvec4 a, uvec4 b, int k) {   // byte k of the 24 SH-rest bytes, dequantised
  uint w = k < 16 ? a[k >> 2] : b[(k - 16) >> 2];
  return (float((w >> (8u * uint(k & 3))) & 255u) - 127.5) / 127.5 * u_shRange;
}
void main() {
  ivec2 tc = ivec2(int((a_id & 1023u) << 1), int(a_id >> 10));
  uvec4 t0 = texelFetch(u_dyn, tc, 0), t1 = texelFetch(u_dyn, tc + ivec2(1, 0), 0);
  vec2 od = unpackHalf2x16(t0.w);
  vec3 p = uintBitsToFloat(t0.xyz);
  vec4 c = u_view * vec4(p, 1.0);
  if (od.x <= 0.0 || c.z < u_near) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec2 a01 = unpackHalf2x16(t1.x), a23 = unpackHalf2x16(t1.y), a45 = unpackHalf2x16(t1.z);
  mat3 S = mat3(a01.x, a01.y, a23.x, a01.y, a23.y, a45.x, a23.x, a45.x, a45.y) * u_covInv;
  mat3 W = mat3(u_view);
  mat3 Sc = W * S * transpose(W);
  float z = c.z, iz = 1.0 / z;
  vec2 lim = 1.3 * 0.5 * u_viewport / u_focal;
  float tx = clamp(c.x * iz, -lim.x - u_center.x / u_focal.x + 0.5 * u_viewport.x / u_focal.x, lim.x + (u_viewport.x - u_center.x) / u_focal.x - 0.5 * u_viewport.x / u_focal.x);
  float ty = clamp(c.y * iz, -lim.y - u_center.y / u_focal.y + 0.5 * u_viewport.y / u_focal.y, lim.y + (u_viewport.y - u_center.y) / u_focal.y - 0.5 * u_viewport.y / u_focal.y);
  float j00 = u_focal.x * iz, j02 = -u_focal.x * tx * iz, j11 = u_focal.y * iz, j12 = -u_focal.y * ty * iz;
  float cxx = j00 * j00 * Sc[0][0] + 2.0 * j00 * j02 * Sc[2][0] + j02 * j02 * Sc[2][2] + u_eps2d;
  float cxy = j00 * j11 * Sc[1][0] + j00 * j12 * Sc[2][0] + j02 * j11 * Sc[2][1] + j02 * j12 * Sc[2][2];
  float cyy = j11 * j11 * Sc[1][1] + 2.0 * j11 * j12 * Sc[2][1] + j12 * j12 * Sc[2][2] + u_eps2d;
  float det = cxx * cyy - cxy * cxy;
  if (det <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  float opa = od.x;
  // Mahalanobis radius where opacity * exp(-r^2/2) falls to 1/255
  float r = sqrt(max(2.0 * log(255.0 * opa), 0.0));
  if (r <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  float mid = 0.5 * (cxx + cyy), rad = sqrt(max(mid * mid - det, 0.0));
  float l1 = mid + rad, l2 = max(mid - rad, 1e-6);
  vec2 e1 = abs(cxy) > 1e-9 ? normalize(vec2(cxy, l1 - cxx)) : (cxx >= cyy ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 e2 = vec2(-e1.y, e1.x);
  vec2 d = a_corner.x * e1 * r * sqrt(l1) + a_corner.y * e2 * r * sqrt(l2);
  if (max(abs(d.x), abs(d.y)) > 4096.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec2 m = u_focal * c.xy * iz + u_center;
  vec2 px = m + d;
  gl_Position = vec4(2.0 * px.x / u_viewport.x - 1.0, 1.0 - 2.0 * px.y / u_viewport.y, 0.0, 1.0);
  v_d = d;
  v_conic = vec3(cyy, -cxy, cxx) / det;
  // colour: degree-2 SH in the direction from the camera to the Gaussian
  uvec4 s0 = texelFetch(u_sh, tc, 0), s1 = texelFetch(u_sh, tc + ivec2(1, 0), 0);
  vec2 dg = unpackHalf2x16(t1.w);
  vec3 dc = vec3(od.y, dg.x, dg.y);
  vec3 dir = normalize(p - u_campos);
  float x = dir.x, y = dir.y, zz = dir.z;
  vec3 sh[8];
  for (int i = 0; i < 8; i++) sh[i] = vec3(shb(s0, s1, 3 * i), shb(s0, s1, 3 * i + 1), shb(s0, s1, 3 * i + 2));
  vec3 col = 0.28209479177387814 * dc
    - 0.4886025119029199 * y * sh[0] + 0.4886025119029199 * zz * sh[1] - 0.4886025119029199 * x * sh[2]
    + 1.0925484305920792 * x * y * sh[3] - 1.0925484305920792 * y * zz * sh[4]
    + 0.31539156525252005 * (2.0 * zz * zz - x * x - y * y) * sh[5]
    - 1.0925484305920792 * x * zz * sh[6] + 0.5462742152960396 * (x * x - y * y) * sh[7];
  v_col = vec4(max(col + 0.5, 0.0), opa);
}`;
const FS = `#version 300 es
precision highp float;
in vec2 v_d;
flat in vec3 v_conic;
flat in vec4 v_col;
out vec4 o;
void main() {
  float power = -0.5 * (v_conic.x * v_d.x * v_d.x + v_conic.z * v_d.y * v_d.y) - v_conic.y * v_d.x * v_d.y;
  if (power > 0.0) discard;
  float a = min(0.999, v_col.a * exp(power));
  if (a < 1.0 / 255.0) discard;
  o = vec4(v_col.rgb * a, a);
}`;

// ---------------------------------------------------------------------------------------------- renderer
class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: true })
      || canvas.getContext("webgl2");
    if (!gl) {
      let gl1 = false;
      try { gl1 = !!document.createElement("canvas").getContext("webgl"); } catch (e) {}
      throw new Error(`This browser did not give the page WebGL2${gl1 ? " (WebGL1 works)" : " or WebGL1"}, which the 3D viewer needs. `
        + "Check get.webgl.org/webgl2 in the same browser. Usual causes: Lockdown Mode (iPhone, iPad, Mac), hardware "
        + "acceleration turned off in Chrome's settings (System), or a remote desktop or virtual machine.");
    }
    this.gl = gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = {};
    for (const n of ["u_dyn", "u_sh", "u_view", "u_focal", "u_center", "u_viewport", "u_campos", "u_near", "u_covInv", "u_shRange", "u_eps2d"])
      this.u[n] = gl.getUniformLocation(prog, n);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const qb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const la = gl.getAttribLocation(prog, "a_corner");
    gl.enableVertexAttribArray(la);
    gl.vertexAttribPointer(la, 2, gl.FLOAT, false, 0, 0);
    this.idBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idBuf);
    const li = gl.getAttribLocation(prog, "a_id");
    gl.enableVertexAttribArray(li);
    gl.vertexAttribIPointer(li, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(li, 1);
    gl.bindVertexArray(null);
    this.count = 0;
    this.texDyn = this.texSh = null;
    // accumulate in a 16-bit float target (as gsplat accumulates in float), then clamp to the screen once
    this.hdr = !!gl.getExtension("EXT_color_buffer_float");
    if (this.hdr) {
      const bp = gl.createProgram();
      gl.attachShader(bp, sh(gl.VERTEX_SHADER, `#version 300 es
        void main() { vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }`));
      gl.attachShader(bp, sh(gl.FRAGMENT_SHADER, `#version 300 es
        precision highp float; uniform sampler2D u_t; out vec4 o;
        void main() { o = vec4(clamp(texelFetch(u_t, ivec2(gl_FragCoord.xy), 0).rgb, 0.0, 1.0), 1.0); }`));
      gl.linkProgram(bp);
      this.blit = bp;
      this.blitT = gl.getUniformLocation(bp, "u_t");
      this.emptyVao = gl.createVertexArray();
      this.fbo = gl.createFramebuffer();
      this.fboTex = null;
      this.fboSize = [0, 0];
    }
  }
  target(vw, vh) {
    const gl = this.gl;
    if (!this.hdr) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); return; }
    if (this.fboSize[0] !== vw || this.fboSize[1] !== vh) {
      if (this.fboTex) gl.deleteTexture(this.fboTex);
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, vw, vh);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        this.hdr = false;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return;
      }
      this.fboTex = t;
      this.fboSize = [vw, vh];
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
  }
  present(vw, vh) {
    if (!this.hdr) return;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, vw, vh);
    gl.disable(gl.BLEND);
    gl.useProgram(this.blit);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fboTex);
    gl.uniform1i(this.blitT, 0);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }
  makeTex(h, data) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, TEXW, h, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data);
    return t;
  }
  setScene(rows, dyn, sh) {
    const gl = this.gl;
    if (this.texDyn) gl.deleteTexture(this.texDyn);
    if (this.texSh) gl.deleteTexture(this.texSh);
    this.rows = rows;
    this.texDyn = this.makeTex(rows, dyn);
    this.texSh = this.makeTex(rows, sh);
    this.count = 0;
  }
  updateDyn(dyn, r0, r1) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texDyn);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, r0, TEXW, r1 - r0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, dyn, r0 * TEXW * 4);
  }
  setOrder(order, count) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idBuf);
    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    this.count = count;
  }
  draw(cam, K, vw, vh, scene) {
    const gl = this.gl;
    this.target(vw, vh);
    gl.viewport(0, 0, vw, vh);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.count || !this.texDyn) { this.present(vw, vh); return; }
    gl.useProgram(this.prog);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const { x, y, z, p } = cam;
    // column-major world->camera: rows are the camera axes
    const V = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -v3.dot(x, p), -v3.dot(y, p), -v3.dot(z, p), 1]);
    gl.uniformMatrix4fv(this.u.u_view, false, V);
    gl.uniform2f(this.u.u_focal, K.fx, K.fy);
    gl.uniform2f(this.u.u_center, K.cx, K.cy);
    gl.uniform2f(this.u.u_viewport, vw, vh);
    gl.uniform3f(this.u.u_campos, p[0], p[1], p[2]);
    gl.uniform1f(this.u.u_near, scene.meta.near);
    gl.uniform1f(this.u.u_covInv, 1 / scene.meta.cov_scale);
    gl.uniform1f(this.u.u_shRange, scene.meta.sh_rest_range);
    gl.uniform1f(this.u.u_eps2d, scene.meta.eps2d);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texDyn);
    gl.uniform1i(this.u.u_dyn, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.texSh);
    gl.uniform1i(this.u.u_sh, 1);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
    this.present(vw, vh);
  }
}

// ---------------------------------------------------------------------------------------------- scene data
function f16(h) {
  // float16 bits -> number
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  return e === 0 ? s * m * 5.960464477539063e-8 : s * (1 + m / 1024) * Math.pow(2, e - 15);
}
// web edition helpers: byte planes back to interleaved bytes, prefix sums, gzip, fetch with progress
function unplanes(u8, off, count, size) {
  const out = new Uint8Array(count * size);
  for (let j = 0; j < size; j++) {
    const base = off + j * count;
    for (let i = 0; i < count; i++) out[i * size + j] = u8[base + i];
  }
  return out;
}
function cumsum(d) {
  const o = new Uint32Array(d.length);
  let a = 0;
  for (let i = 0; i < d.length; i++) { a = (a + d[i]) >>> 0; o[i] = a; }
  return o;
}
async function gunzip(u8) {
  if (u8.length < 2 || u8[0] !== 0x1f || u8[1] !== 0x8b) return u8.slice(); // already decompressed by the host
  const st = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(st).arrayBuffer());
}
// data PNG (8-bit grayscale, filter 0 on every row; tools/web_export.py write_png) -> its bytes, exactly
async function pngBytes(u8, length) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let off = 8, width = 0, height = 0;
  const idat = [];
  while (off < u8.length) {
    const len = dv.getUint32(off), type = String.fromCharCode(u8[off + 4], u8[off + 5], u8[off + 6], u8[off + 7]);
    if (type === "IHDR") { width = dv.getUint32(off + 8); height = dv.getUint32(off + 12); }
    else if (type === "IDAT") idat.push(u8.subarray(off + 8, off + 8 + len));
    else if (type === "IEND") break;
    off += 12 + len;
  }
  const st = new Blob(idat).stream().pipeThrough(new DecompressionStream("deflate"));
  const rows = new Uint8Array(await new Response(st).arrayBuffer());
  const out = new Uint8Array(length);
  for (let y = 0, o = 0; y < height && o < length; y++) {
    if (rows[y * (width + 1)] !== 0) throw new Error("unexpected PNG row filter");
    const n = Math.min(width, length - o);
    out.set(rows.subarray(y * (width + 1) + 1, y * (width + 1) + 1 + n), o);
    o += n;
  }
  return out;
}
async function fetchBytes(url, signal, onBytes) {
  const r = await fetch(url, { signal });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  // without a progress callback, one bulk read (the stream reader below needs the busy main thread per piece)
  if (!onBytes) return new Uint8Array(await r.arrayBuffer());
  if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); onBytes(b.length); return b; }
  const reader = r.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

class Scene {
  constructor(dir, meta) {
    this.dir = dir;
    this.meta = meta;
    const n = meta.n_ids;
    this.n = n;
    this.rows = Math.ceil(n / PER_ROW);
    this.dyn = new Uint32Array(this.rows * TEXW * 4);
    this.pos = new Float32Array(3 * n);
    this.alive = new Uint8Array(n);
    this.frames = new Array(meta.frames.length).fill(null); // ArrayBuffers as they arrive
    this.cur = -1;
    this.snap = null; // state after frame 0, for cheap rewinds
    this.web = !!meta.web;
    if (this.web) {
      // the decoder's state, which the web records update by residuals
      this.qv = new Int16Array(4 * n); this.ov = new Int16Array(n);
      this.sv = new Float32Array(3 * n); this.cv = new Float32Array(3 * n);
    }
  }
  static async load(dir, onProgress, signal) {
    const meta = await (await fetch(`${dir}/meta.json`, { signal })).json();
    const s = new Scene(dir, meta);
    const total = meta.total_bytes;
    let done = 0;
    if (s.web) return Scene.loadWeb(s, dir, onProgress, signal);
    const get = async (name) => {
      const r = await fetch(`${dir}/${name}`, { signal });
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      const buf = await r.arrayBuffer();
      done += buf.byteLength;
      onProgress(done / total);
      return buf;
    };
    // SH rest: 24 bytes per id -> 2 RGBA32UI texels (6 of 8 words used)
    const st = new Uint32Array(await get("static.bin"));
    s.sh = new Uint32Array(s.rows * TEXW * 4);
    for (let i = 0; i < meta.n_ids; i++) for (let k = 0; k < 6; k++) s.sh[8 * i + k] = st[6 * i + k];
    s.frames[0] = await get(meta.frames[0].file);
    s.loadRest = (async () => {
      for (let k = 1; k < meta.frames.length; k++) s.frames[k] = await get(meta.frames[k].file);
    })();
    return s;
  }
  static async loadWeb(s, dir, onProgress, signal) {
    const meta = s.meta, W = meta.web, png = W.layout === "png";
    // the loading bar covers what is needed before the first frame shows (SH rest + first chunk)
    const first = png ? W.static[1] + W.chunks[0][1] : meta.total_bytes;
    let done = 0;
    const prog = (b) => { done += b; onProgress(Math.min(1, done / first)); };
    // a file name, or an asset's url ("/_blob/<id>") in the shared copy
    const url = (name) => (/^(\/|https?:)/.test(name) ? name : `${dir}/${name}`);
    const st = png ? await pngBytes(await fetchBytes(url(W.static[0]), signal, prog), W.static[2])
      : await gunzip(await fetchBytes(`${dir}/static.gz`, signal, prog));
    const st32 = new Uint32Array(st.buffer, st.byteOffset, st.length / 4);
    s.sh = new Uint32Array(s.rows * TEXW * 4);
    for (let i = 0; i < meta.n_ids; i++) for (let k = 0; k < 6; k++) s.sh[8 * i + k] = st32[6 * i + k];
    const byChunk = W.chunks.map(() => []);
    W.records.forEach(([c, off, len], k) => byChunk[c].push([k, off, len]));
    if (png) {
      // Chunks stay compressed in memory and a few are inflated at a time (Scene.inflate): a 300-frame
      // Panoptic clip is ~340 MB compressed but ~700 MB inflated. frames[k] only marks "downloaded".
      s.recs = W.records;
      s.cbuf = new Array(W.chunks.length).fill(null);
      s.craw = new Map();
      s.inflating = new Map();
      const getChunk = async (ci) => {
        s.cbuf[ci] = await fetchBytes(url(W.chunks[ci][0]), signal, ci === 0 ? prog : null);
        for (const [k] of byChunk[ci]) s.frames[k] = true;
      };
      await getChunk(0);
      await s.inflate(0);
      s.loadRest = (async () => {
        for (let ci = 1; ci < W.chunks.length; ci++) await getChunk(ci);
        if (W.photo_pack) {
          const [name, , rawLen, items] = W.photo_pack;
          const g = await pngBytes(await fetchBytes(url(name), signal, null), rawLen);
          s.photoUrls = items.map(([o, l]) => URL.createObjectURL(new Blob([g.subarray(o, o + l)], { type: "image/jpeg" })));
        } else {
          s.photoUrls = meta.frames.map((_, k) => `${dir}/gt/${String(k).padStart(3, "0")}.jpg`);
          s.photoUrls.forEach((u) => { const im = new Image(); im.src = u; });
        }
        if (s.onPhotos) s.onPhotos();
      })();
      return s;
    }
    const decodeChunk = async (ci) => {
      const buf = await fetchBytes(`${dir}/${W.chunks[ci][0]}`, signal, prog);
      if (png) {
        const raw = await pngBytes(buf, W.chunks[ci][2]);
        for (const [k, off, len] of byChunk[ci]) s.frames[k] = raw.subarray(off, off + len);
      } else for (const [k, off, len] of byChunk[ci]) s.frames[k] = await gunzip(buf.subarray(off, off + len));
    };
    await decodeChunk(0);
    s.loadRest = (async () => {
      for (let ci = 1; ci < W.chunks.length; ci++) await decodeChunk(ci);
      if (png) {
        s.photoUrls = meta.frames.map((_, k) => `${dir}/gt/${String(k).padStart(3, "0")}.jpg`);
        s.photoUrls.forEach((u) => { const im = new Image(); im.src = u; });
      } else {
        const g = await fetchBytes(`${dir}/gt.bin`, signal, prog);
        s.photoUrls = W.photos.map(([o, l]) => URL.createObjectURL(new Blob([g.subarray(o, o + l)], { type: "image/jpeg" })));
      }
      if (s.onPhotos) s.onPhotos();
    })();
    return s;
  }
  // write Gaussian i's texels from position, unit quaternion, scales, opacity (0..255) and SH DC
  writeTexel(i, px, py, pz, w, x, y, z, sx, sy, sz, opa, d0, d1, d2) {
    const dyn = this.dyn, cs = this.meta.cov_scale, fb = this.fb || (this.fb = new Float32Array(dyn.buffer));
    const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
    const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
    const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
    const m00 = r00 * sx, m01 = r01 * sy, m02 = r02 * sz, m10 = r10 * sx, m11 = r11 * sy, m12 = r12 * sz;
    const m20 = r20 * sx, m21 = r21 * sy, m22 = r22 * sz;
    const c00 = (m00 * m00 + m01 * m01 + m02 * m02) * cs, c01 = (m00 * m10 + m01 * m11 + m02 * m12) * cs;
    const c02 = (m00 * m20 + m01 * m21 + m02 * m22) * cs, c11 = (m10 * m10 + m11 * m11 + m12 * m12) * cs;
    const c12 = (m10 * m20 + m11 * m21 + m12 * m22) * cs, c22 = (m20 * m20 + m21 * m21 + m22 * m22) * cs;
    const b = 8 * i;
    fb[b] = px; fb[b + 1] = py; fb[b + 2] = pz;
    dyn[b + 3] = (OPA_HALF[Math.max(0, Math.min(255, opa))] | (toHalf(d0) << 16)) >>> 0;
    dyn[b + 4] = (toHalf(c00) | (toHalf(c01) << 16)) >>> 0;
    dyn[b + 5] = (toHalf(c02) | (toHalf(c11) << 16)) >>> 0;
    dyn[b + 6] = (toHalf(c12) | (toHalf(c22) << 16)) >>> 0;
    dyn[b + 7] = (toHalf(d1) | (toHalf(d2) << 16)) >>> 0;
  }
  // a web-edition record (see tools/web_export.py)
  // web PNG layout: inflate chunk ci (kept among the 4 most recently used)
  inflate(ci) {
    if (this.craw.has(ci)) return Promise.resolve(this.craw.get(ci));
    if (!this.inflating.has(ci)) {
      this.inflating.set(ci, pngBytes(this.cbuf[ci], this.meta.web.chunks[ci][2]).then((raw) => {
        this.inflating.delete(ci);
        this.craw.set(ci, raw);
        while (this.craw.size > 4) this.craw.delete(this.craw.keys().next().value);
        return raw;
      }));
    }
    return this.inflating.get(ci);
  }
  // is frame k's record at hand? if not, start getting it ready
  has(k) {
    if (!this.recs) return !!this.frames[k];
    const ci = this.recs[k][0];
    if (this.craw.has(ci)) return true;
    if (this.cbuf[ci]) this.inflate(ci).catch(() => {});
    return false;
  }
  record(k) {
    if (!this.recs) return this.frames[k];
    const [ci, off, len] = this.recs[k], raw = this.craw.get(ci);
    this.craw.delete(ci); this.craw.set(ci, raw); // most recently used
    // get the next chunk ready (after the last one, the one holding frame 1, for the loop)
    const nxt = ci + 1 < this.cbuf.length ? ci + 1 : this.recs[Math.min(1, this.recs.length - 1)][0];
    if (this.cbuf[nxt] && !this.craw.has(nxt)) this.inflate(nxt).catch(() => {});
    return raw.subarray(off, off + len);
  }
  applyWeb(k) {
    const u8 = this.record(k), dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const nd = dv.getUint32(0, true), nu = dv.getUint32(4, true), na = dv.getUint32(8, true), nr = nu - na;
    let off = 16;
    const planed = (Ctor, count) => {
      const size = Ctor.BYTES_PER_ELEMENT, b = unplanes(u8, off, count, size);
      off += count * size;
      return new Ctor(b.buffer);
    };
    const raw = (Ctor, count) => {
      const b = u8.slice(off, off + count);
      off += count;
      return new Ctor(b.buffer);
    };
    const dead = cumsum(planed(Uint32Array, nd)), ids = cumsum(planed(Uint32Array, nu)), ai = cumsum(planed(Uint32Array, na));
    const PA = planed(Float32Array, 3 * na), QA = raw(Int8Array, 4 * na), SA = planed(Uint16Array, 3 * na), OA = raw(Uint8Array, na);
    const CA = planed(Uint16Array, 3 * na), RP = planed(Int16Array, 3 * nr), RQ = raw(Int8Array, 4 * nr), RS = raw(Int8Array, 3 * nr);
    const RO = raw(Int8Array, nr), RC = raw(Int8Array, 3 * nr);
    const W = this.meta.web, ps = W.pos_step, ss = W.scale_step, cs = W.dc_step;
    const pos = this.pos, alive = this.alive, qv = this.qv, ov = this.ov, sv = this.sv, cv = this.cv, dyn = this.dyn;
    let lo = Infinity, hi = -1;
    for (let j = 0; j < nd; j++) {
      const i = dead[j];
      alive[i] = 0;
      dyn[8 * i + 3] = 0;
      if (i < lo) lo = i;
      if (i > hi) hi = i;
    }
    const isAbs = new Uint8Array(nu);
    for (let j = 0; j < na; j++) isAbs[ai[j]] = 1;
    let a = 0, r = 0;
    for (let j = 0; j < nu; j++) {
      const i = ids[j];
      if (i < lo) lo = i;
      if (i > hi) hi = i;
      if (isAbs[j]) {
        pos[3 * i] = PA[3 * a]; pos[3 * i + 1] = PA[3 * a + 1]; pos[3 * i + 2] = PA[3 * a + 2];
        for (let c = 0; c < 4; c++) qv[4 * i + c] = QA[4 * a + c];
        for (let c = 0; c < 3; c++) { sv[3 * i + c] = f16(SA[3 * a + c]); cv[3 * i + c] = f16(CA[3 * a + c]); }
        ov[i] = OA[a];
        a++;
      } else {
        for (let c = 0; c < 3; c++) {
          pos[3 * i + c] = pos[3 * i + c] + RP[3 * r + c] * ps;
          sv[3 * i + c] = sv[3 * i + c] + RS[3 * r + c] * ss;
          cv[3 * i + c] = cv[3 * i + c] + RC[3 * r + c] * cs;
        }
        for (let c = 0; c < 4; c++) qv[4 * i + c] += RQ[4 * r + c];
        ov[i] += RO[r];
        r++;
      }
      alive[i] = 1;
      let w = qv[4 * i], x = qv[4 * i + 1], y = qv[4 * i + 2], z = qv[4 * i + 3];
      const qn = 1 / (Math.hypot(w, x, y, z) || 1);
      this.writeTexel(i, pos[3 * i], pos[3 * i + 1], pos[3 * i + 2], w * qn, x * qn, y * qn, z * qn,
        Math.exp(sv[3 * i]), Math.exp(sv[3 * i + 1]), Math.exp(sv[3 * i + 2]), ov[i], cv[3 * i], cv[3 * i + 1], cv[3 * i + 2]);
    }
    return hi < 0 ? [0, 0] : [Math.floor(lo / PER_ROW), Math.floor(hi / PER_ROW) + 1];
  }
  loadedCount() {
    let k = 0;
    while (k < this.frames.length && this.frames[k]) k++;
    return k;
  }
  // apply one frame's record; returns [first row, last row + 1] of the texture that changed
  apply(k) {
    if (this.web) return this.applyWeb(k);
    const buf = this.frames[k], hdr = new Uint32Array(buf, 0, 4), nd = hdr[0], nu = hdr[1];
    let off = 16;
    const take = (Ctor, cnt) => {
      const a = new Ctor(buf, off, cnt);
      off += a.byteLength + ((4 - (a.byteLength % 4)) % 4);
      return a;
    };
    const dead = take(Uint32Array, nd), ids = take(Uint32Array, nu), P = take(Float32Array, 3 * nu), Q = take(Int8Array, 4 * nu);
    const LS = take(Uint16Array, 3 * nu), O = take(Uint8Array, nu), DC = take(Uint16Array, 3 * nu);
    const dyn = this.dyn, pos = this.pos, alive = this.alive, cs = this.meta.cov_scale;
    let lo = Infinity, hi = -1;
    for (let j = 0; j < nd; j++) {
      const i = dead[j];
      alive[i] = 0;
      dyn[8 * i + 3] = 0; // opacity 0, dc.r 0
      if (i < lo) lo = i;
      if (i > hi) hi = i;
    }
    const fb = new Float32Array(dyn.buffer);
    for (let j = 0; j < nu; j++) {
      const i = ids[j];
      if (i < lo) lo = i;
      if (i > hi) hi = i;
      alive[i] = 1;
      const px = P[3 * j], py = P[3 * j + 1], pz = P[3 * j + 2];
      pos[3 * i] = px; pos[3 * i + 1] = py; pos[3 * i + 2] = pz;
      let w = Q[4 * j], x = Q[4 * j + 1], y = Q[4 * j + 2], z = Q[4 * j + 3];
      const qn = 1 / (Math.hypot(w, x, y, z) || 1);
      w *= qn; x *= qn; y *= qn; z *= qn;
      const sx = Math.exp(f16(LS[3 * j])), sy = Math.exp(f16(LS[3 * j + 1])), sz = Math.exp(f16(LS[3 * j + 2]));
      const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
      const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
      const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
      const m00 = r00 * sx, m01 = r01 * sy, m02 = r02 * sz, m10 = r10 * sx, m11 = r11 * sy, m12 = r12 * sz;
      const m20 = r20 * sx, m21 = r21 * sy, m22 = r22 * sz;
      const c00 = (m00 * m00 + m01 * m01 + m02 * m02) * cs, c01 = (m00 * m10 + m01 * m11 + m02 * m12) * cs;
      const c02 = (m00 * m20 + m01 * m21 + m02 * m22) * cs, c11 = (m10 * m10 + m11 * m11 + m12 * m12) * cs;
      const c12 = (m10 * m20 + m11 * m21 + m12 * m22) * cs, c22 = (m20 * m20 + m21 * m21 + m22 * m22) * cs;
      const b = 8 * i;
      fb[b] = px; fb[b + 1] = py; fb[b + 2] = pz;
      dyn[b + 3] = (OPA_HALF[O[j]] | (DC[3 * j] << 16)) >>> 0;
      dyn[b + 4] = (toHalf(c00) | (toHalf(c01) << 16)) >>> 0;
      dyn[b + 5] = (toHalf(c02) | (toHalf(c11) << 16)) >>> 0;
      dyn[b + 6] = (toHalf(c12) | (toHalf(c22) << 16)) >>> 0;
      dyn[b + 7] = (DC[3 * j + 1] | (DC[3 * j + 2] << 16)) >>> 0;
    }
    return hi < 0 ? [0, 0] : [Math.floor(lo / PER_ROW), Math.floor(hi / PER_ROW) + 1];
  }
  // bring the state to frame k; returns the changed row range
  seek(k) {
    if (k === this.cur) return [0, 0];
    let r0 = Infinity, r1 = 0;
    const grow = ([a, b]) => { if (b > a) { r0 = Math.min(r0, a); r1 = Math.max(r1, b); } };
    if (k < this.cur || this.cur < 0) {
      const keys = this.web ? ["dyn", "pos", "alive", "qv", "ov", "sv", "cv"] : ["dyn", "pos", "alive"];
      if (this.snap) {
        for (const kk of keys) this[kk].set(this.snap[kk]);
      } else {
        if (!this.has(0)) return [0, 0];
        for (const kk of keys) this[kk].fill(0);
        this.apply(0);
        this.snap = Object.fromEntries(keys.map((kk) => [kk, this[kk].slice()]));
      }
      this.cur = 0;
      r0 = 0; r1 = this.rows;
    }
    // as far toward k as the records at hand allow (the rest follows once its chunk is inflated)
    for (let j = this.cur + 1; j <= k; j++) {
      if (!this.has(j)) break;
      grow(this.apply(j));
      this.cur = j;
    }
    return r1 > r0 ? [r0, r1] : [0, 0];
  }
}

// ---------------------------------------------------------------------------------------------- app
const app = {
  scenes: [], scene: null, sceneIdx: -1, playing: true, speed: 1, tFrame: 0, lastT: 0,
  cam: null, target: null, up: null, camK: null, camIdx: -1, anim: null, autoOrbit: true, orbitPhase: 0,
  lastInteract: performance.now(), compare: false, split: 0.5, seq: 0, sortSeq: -1, viewDirty: true, tour: false, tourStart: 0,
  fpsAcc: 0, fpsN: 0, fpsT: 0, loadAbort: null, gt: [],
};
const canvas = $("#gl");
let R;
window.__viewerStarted = true;
// Depth sort: in a worker (sort-worker.js); if the page may not start workers (some sandboxed frames), the same
// algorithm runs on the main thread instead.
function inlineSorter() {
  let pos = null, alive = null, seq = 0, view = null, pending = false;
  let depth = null, keys = null, tmp = null;
  const counts = new Uint32Array(65536), starts = new Uint32Array(65536);
  const S = { onmessage: null, inline: true };
  const run = () => {
    pending = false;
    if (!pos || !view) return;
    const n = alive.length;
    if (!depth || depth.length < n) { depth = new Float32Array(n); keys = new Uint32Array(n); }
    const [cx, cy, cz] = view.campos, [fx, fy, fz] = view.fwd, near = view.near;
    let m = 0, lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      if (!alive[i]) continue;
      const d = (pos[3 * i] - cx) * fx + (pos[3 * i + 1] - cy) * fy + (pos[3 * i + 2] - cz) * fz;
      if (d < near) continue;
      depth[m] = d; keys[m] = i; m++;
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    const o = new Uint32Array(m);
    if (m > 0) {
      // exact: two-pass radix sort on the float32 depth bits, far first (as in sort-worker.js)
      if (!tmp || tmp.length < n) tmp = new Uint32Array(n);
      const bits = new Uint32Array(depth.buffer, 0, m), c0 = counts, c1 = starts;
      for (let k = 0; k < m; k++) bits[k] = ~bits[k] >>> 0;
      c0.fill(0); c1.fill(0);
      for (let k = 0; k < m; k++) { const v = bits[k]; c0[v & 0xffff]++; c1[v >>> 16]++; }
      let a0 = 0, a1 = 0;
      for (let v = 0; v < 65536; v++) { const t0 = c0[v], t1 = c1[v]; c0[v] = a0; c1[v] = a1; a0 += t0; a1 += t1; }
      for (let k = 0; k < m; k++) tmp[c0[bits[k] & 0xffff]++] = k;
      for (let j = 0; j < m; j++) { const k = tmp[j]; o[c1[bits[k] >>> 16]++] = keys[k]; }
    }
    if (S.onmessage) S.onmessage({ data: { order: o, count: m, seq } });
  };
  S.postMessage = (d) => {
    if (d.type === "data") { pos = d.pos; alive = d.alive; seq = d.seq; } else if (d.type === "view") view = d;
    if (!pending) { pending = true; setTimeout(run, 0); }
  };
  return S;
}
// A new frame goes to the GPU together with its own depth order: until the order for its data arrives, the screen
// keeps the previous frame (positions and order from the same frame), so slow sorts drop frames instead of popping.
const onSorted = (e) => {
  if (!app.scene) return;
  const p = app.pending;
  if (p && e.data.seq === p.seq) {
    if (p.r1 > p.r0) R.updateDyn(app.scene.dyn, p.r0, p.r1);
    app.pending = null;
  }
  R.setOrder(e.data.order, e.data.count);
  app.sortSeq = e.data.seq;
  app.redraw = true;
};
const BUCKET_SORT = /[?&]bucketsort/.test(location.search); // the older approximate sort, for comparisons
let worker, workerOk = false;
const lastSortMsg = {};
function sortPost(msg) {
  lastSortMsg[msg.type] = msg;
  worker.postMessage(msg);
}
function useInlineSorter() {
  if (worker && worker.inline) return;
  try { if (worker && worker.terminate) worker.terminate(); } catch (e) {}
  worker = inlineSorter();
  worker.onmessage = onSorted;
  for (const t of ["data", "view"]) if (lastSortMsg[t]) worker.postMessage(lastSortMsg[t]);
}
try {
  if (/[?&]noworker/.test(location.search)) throw new Error("workers off");
  worker = new Worker("sort-worker.js");
  worker.onmessage = (e) => { workerOk = true; onSorted(e); };
  worker.onerror = () => { if (!workerOk) useInlineSorter(); };
} catch (e) {
  useInlineSorter();
}

function canvasSize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
  const maxPx = 2.6e6, s = Math.min(1, Math.sqrt(maxPx / (w * h)));
  w = Math.round(w * s); h = Math.round(h * s);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; app.viewDirty = true; app.redraw = true; }
  return [w, h];
}

// intrinsics for the current canvas: the reference camera's vertical field of view, centred
function intrinsics(vw, vh) {
  const c = app.camK;
  if (app.compare) {
    const r = compareRect(vw, vh), s = r.w / app.scene.meta.width;
    return { fx: c.fx * s, fy: c.fy * s, cx: c.cx * s + r.x, cy: c.cy * s + r.y };
  }
  const fy = (c.fy / app.scene.meta.height) * vh;
  return { fx: fy * (c.fx / c.fy), fy, cx: vw / 2, cy: vh / 2 };
}
// the compare view sits in the free area between the panels, so the photo and its labels are fully visible
function compareRect(vw, vh) {
  const m = app.scene.meta, cw = canvas.clientWidth || vw, ch = canvas.clientHeight || vh, k = vw / cw;
  const side = $("#side").getBoundingClientRect(), view = $("#view").getBoundingClientRect(), tr = $("#transport").getBoundingClientRect();
  const wide = side.width > 0 && side.right < cw * 0.5;
  const x0 = (wide ? side.right + 12 : 8) * k, x1 = (cw - 16) * k;
  const y0 = (view.bottom + 8) * k, y1 = (tr.top - 8) * k;
  const aw = Math.max(x1 - x0, 50), ah = Math.max(y1 - y0, 50), s = Math.min(aw / m.width, ah / m.height);
  const w = m.width * s, h = m.height * s;
  return { x: x0 + (aw - w) / 2, y: y0 + (ah - h) / 2, w, h };
}

function sendView() {
  const c = app.cam;
  sortPost({ type: "view", campos: c.p, fwd: c.z, near: app.scene.meta.near, bucket: BUCKET_SORT });
}
function sendData() {
  const s = app.scene;
  app.seq++;
  sortPost({ type: "data", pos: s.pos.slice(), alive: s.alive.slice(), seq: app.seq });
}

function setCamera(idx, animate = true) {
  const m = app.scene.meta, c = m.cameras[idx];
  const goal = orthonormalize(camFromC2W(c.c2w));
  app.camIdx = idx;
  app.camK = { fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy };
  const tgt = v3.add(goal.p, v3.scale(goal.z, m.scene_depth));
  if (animate && app.cam) {
    app.anim = { t0: performance.now(), dur: 900, from: { p: app.cam.p, q: quatFromAxes(app.cam) }, to: { p: goal.p, q: quatFromAxes(goal) }, tgt };
  } else {
    app.cam = goal;
    app.target = tgt;
    app.anim = null;
  }
  $("#camsel").value = String(idx);
  app.viewDirty = true;
  updateCompareUI();
}
// The angular range of the camera array around the orbit target (azimuth about "up", elevation), so orbiting stays
// where the scene was seen from: a margin beyond the outermost cameras, or the full circle for a dome.
const MARGIN = (15 * Math.PI) / 180;
function computeSpan() {
  const m = app.scene.meta, T = app.target, up = app.up;
  const ho = camFromC2W(m.cameras[heldOutIndex()].c2w);
  let a = v3.sub(ho.p, T);
  a = v3.norm(v3.sub(a, v3.scale(up, v3.dot(a, up))));
  const b = v3.cross(up, a);
  const az = [], el = [];
  for (const c of m.cameras) {
    const d = v3.norm(v3.sub([c.c2w[3], c.c2w[7], c.c2w[11]], T));
    az.push(Math.atan2(v3.dot(d, b), v3.dot(d, a)));
    el.push(Math.asin(Math.max(-1, Math.min(1, v3.dot(d, up)))));
  }
  const srt = [...az].sort((p, q) => p - q);
  let gap = srt[0] + 2 * Math.PI - srt[srt.length - 1], start = srt[0], end = srt[srt.length - 1];
  for (let i = 1; i < srt.length; i++) if (srt[i] - srt[i - 1] > gap) { gap = srt[i] - srt[i - 1]; start = srt[i]; end = srt[i - 1]; }
  const width = (((end - start) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  const full = gap < (100 * Math.PI) / 180;
  app.span = { a, b, start, width, full, elMin: Math.min(...el) - MARGIN, elMax: Math.max(...el) + MARGIN,
    amp: full ? 0.45 : Math.min(0.45, Math.max(0.12, 0.25 * width + 0.1)) };
}
function inRange(rel) {
  const S = app.span;
  if (!S) return true;
  const d = v3.norm(rel), up = app.up;
  const el = Math.asin(Math.max(-1, Math.min(1, v3.dot(d, up))));
  if (el < S.elMin || el > S.elMax) return false;
  if (S.full) return true;
  const az = Math.atan2(v3.dot(d, S.b), v3.dot(d, S.a));
  const r = (((az - S.start) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  return r <= S.width + MARGIN || r >= 2 * Math.PI - MARGIN;
}
function heldOutIndex() {
  return Math.max(0, app.scene.meta.cameras.findIndex((c) => c.held_out));
}

const hashName = (id) => id.replace(/_/g, "-");
function sceneFromHash() {
  const h = decodeURIComponent(location.hash.slice(1));
  return h ? app.scenes.findIndex((s) => !s.href && hashName(s.id) === h) : -1;
}
async function openScene(i) {
  if (!app.scenes[i] || app.scenes[i].href) return;
  if (app.loadAbort) app.loadAbort.abort();
  const ab = new AbortController();
  app.loadAbort = ab;
  const info = app.scenes[i];
  app.sceneIdx = i;
  document.querySelectorAll(".scene").forEach((el, k) => el.classList.toggle("active", k === i));
  $("#loading").classList.remove("hidden");
  $("#loadlabel").textContent = `Loading ${info.dataset} · ${info.label}`;
  $("#bar").style.width = "0%";
  let s;
  try {
    s = await Scene.load(`scenes/${info.id}`, (f) => ($("#bar").style.width = `${Math.round(100 * f)}%`), ab.signal);
  } catch (e) {
    if (e.name !== "AbortError") $("#loadlabel").textContent = `Could not load: ${e.message}`;
    return;
  }
  if (app.loadAbort !== ab) return;
  const old = app.scene;
  if (old && old.photoUrls && old.photoUrls[0] && old.photoUrls[0].startsWith("blob:")) old.photoUrls.forEach((u) => URL.revokeObjectURL(u));
  app.scene = s;
  app.pending = null;
  if (!/[?&](scene|validate)=/.test(location.search) && location.hash.slice(1) !== hashName(info.id)) {
    try { location.replace(`#${hashName(info.id)}`); } catch (e) { /* the frame may refuse */ }
  }
  s.loadRest.catch(() => {});
  s.seek(0);
  R.setScene(s.rows, s.dyn, s.sh);
  sendData();
  app.tFrame = 0;
  const m = s.meta;
  app.up = m.up;
  $("#camsel").innerHTML = m.cameras
    .map((c, k) => `<option value="${k}">${c.held_out ? "Unseen test camera" : `Input camera ${c.name}`}</option>`)
    .join("");
  // the held-out camera first in the list
  const ho = heldOutIndex();
  const opt = $("#camsel").querySelector(`option[value="${ho}"]`);
  $("#camsel").prepend(opt);
  setCamera(ho, false);
  computeSpan();
  $("#scenetitle").textContent = `${m.dataset} · ${m.label}`;
  $("#timeline").max = String(m.frames.length - 1);
  // ground-truth photos of the held-out camera
  if (s.web) {
    app.gt = [];
    const setPhotos = () => { if (app.scene === s) { app.gt = s.photoUrls; app.cmpSrc = null; } };
    if (s.photoUrls) setPhotos(); else s.onPhotos = setPhotos;
  } else {
    app.gt = m.frames.map((_, k) => `scenes/${info.id}/gt/${String(k).padStart(3, "0")}.jpg`);
    app.gt.forEach((u) => { const im = new Image(); im.src = u; });
  }
  $("#loading").classList.add("hidden");
  sendView();
}

// ---------------------------------------------------------------------------------------------- controls
function interact() {
  app.lastInteract = performance.now();
  if (app.autoOrbit && !app.tour) setAutoOrbit(false);
  app.anim = null;
}
function orbit(dx, dy) {
  if (app.compare) return;
  const c = app.cam, up = app.up, T = app.target;
  const yaw = -dx * 0.004, pitch = -dy * 0.004;
  let rel = v3.sub(c.p, T), x = c.x, y = c.y, z = c.z;
  const ok = (r) => inRange(r) || !inRange(v3.sub(c.p, T));
  const r1 = rot(rel, up, yaw);
  if (ok(r1)) { rel = r1; x = rot(x, up, yaw); y = rot(y, up, yaw); z = rot(z, up, yaw); }
  const z2 = rot(z, x, pitch), r2 = rot(rel, x, pitch);
  if ((Math.abs(v3.dot(z2, up)) < 0.97 || Math.abs(v3.dot(z2, up)) < Math.abs(v3.dot(z, up))) && ok(r2)) {
    rel = r2; y = rot(y, x, pitch); z = z2;
  }
  app.cam = orthonormalize({ p: v3.add(T, rel), x, y, z });
  app.viewDirty = true;
}
function pan(dx, dy) {
  if (app.compare) return;
  const c = app.cam, d = v3.len(v3.sub(c.p, app.target)), k = d / (app.camK.fy || 1000) * 1.2;
  const mv = v3.add(v3.scale(c.x, -dx * k), v3.scale(c.y, -dy * k));
  app.cam = { ...c, p: v3.add(c.p, mv) };
  app.target = v3.add(app.target, mv);
  app.viewDirty = true;
}
function dolly(f) {
  if (app.compare) return;
  const c = app.cam, rel = v3.sub(c.p, app.target);
  const d = v3.len(rel), nd = Math.max(d * f, app.scene.meta.near * 4);
  app.cam = { ...c, p: v3.add(app.target, v3.scale(rel, nd / d)) };
  app.viewDirty = true;
}
function fly(fwd, right, upd) {
  if (app.compare) return;
  const c = app.cam, s = app.scene.meta.scene_depth * 0.015;
  const mv = v3.add(v3.add(v3.scale(c.z, fwd * s), v3.scale(c.x, right * s)), v3.scale(app.up, upd * s));
  app.cam = { ...c, p: v3.add(c.p, mv) };
  app.target = v3.add(app.target, mv);
  app.viewDirty = true;
}

let drag = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = drag || { pts: new Map() };
  drag.pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  drag.button = e.button;
  drag.shift = e.shiftKey;
  interact();
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag || !drag.pts.has(e.pointerId) || !app.scene) return;
  const prev = drag.pts.get(e.pointerId), dx = e.clientX - prev.x, dy = e.clientY - prev.y;
  if (drag.pts.size === 1) {
    if (drag.button === 2 || drag.button === 1 || drag.shift) pan(dx, dy);
    else orbit(dx, dy);
  } else if (drag.pts.size === 2) {
    const [a, b] = [...drag.pts.values()];
    const d0 = Math.hypot(a.x - b.x, a.y - b.y);
    drag.pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const [a2, b2] = [...drag.pts.values()];
    const d1 = Math.hypot(a2.x - b2.x, a2.y - b2.y);
    if (d0 > 0 && d1 > 0) dolly(d0 / d1);
    pan(dx / 2, dy / 2);
    interact();
    return;
  }
  drag.pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  interact();
});
const endDrag = (e) => {
  if (!drag) return;
  drag.pts.delete(e.pointerId);
  if (!drag.pts.size) drag = null;
};
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (!app.scene) return;
  dolly(Math.exp(e.deltaY * 0.0012));
  interact();
}, { passive: false });

const keys = new Set();
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if ("wasdqe".includes(k) && k.length === 1) { keys.add(k); interact(); }
  else if (k === " ") { e.preventDefault(); togglePlay(); }
  else if (k === "arrowright") { stepFrame(1); }
  else if (k === "arrowleft") { stepFrame(-1); }
  else if (k === "r") { resetView(); }
  else if (k === "c") { const n = app.scene.meta.cameras.length; setCamera((app.camIdx + 1) % n); interact(); }
  else if (k === "o") { setAutoOrbit(!app.autoOrbit); }
  else if (k === "g") { toggleCompare(); }
  else if (k === "?" || k === "h") { $("#help").classList.toggle("hidden"); }
});
window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));

function togglePlay() {
  app.playing = !app.playing;
  $("#play").innerHTML = app.playing ? ICON_PAUSE : ICON_PLAY;
}
function stepFrame(d) {
  if (!app.scene) return;
  if (app.playing) togglePlay();
  const n = app.scene.loadedCount();
  app.tFrame = (Math.floor(app.tFrame) + d + n) % n;
}
function resetView() {
  if (!app.scene) return;
  setCamera(heldOutIndex());
}
function setAutoOrbit(on) {
  app.autoOrbit = on;
  $("#orbit").classList.toggle("on", on);
  app.orbitPhase = 0;
  app.orbitBase = null;
}
function toggleCompare() {
  if (!app.scene) return;
  app.compare = !app.compare;
  $("#compare").classList.toggle("on", app.compare);
  if (app.compare) {
    setAutoOrbit(false);
    setCamera(heldOutIndex(), false);
  }
  updateCompareUI();
  app.viewDirty = true;
}
function updateCompareUI() {
  $("#cmpwrap").classList.toggle("hidden", !app.compare);
}

const ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';
$("#play").innerHTML = ICON_PAUSE;
$("#play").onclick = togglePlay;
$("#reset").onclick = () => { interact(); resetView(); };
$("#orbit").onclick = () => setAutoOrbit(!app.autoOrbit);
$("#compare").onclick = toggleCompare;
$("#helpbtn").onclick = () => $("#help").classList.toggle("hidden");
$("#help").onclick = () => $("#help").classList.add("hidden");
$("#camsel").onchange = (e) => { interact(); if (app.compare) toggleCompare(); setCamera(+e.target.value); };
$("#timeline").oninput = (e) => { if (app.playing) togglePlay(); app.tFrame = +e.target.value; };
document.querySelectorAll(".speed").forEach((b) =>
  (b.onclick = () => {
    app.speed = +b.dataset.s;
    document.querySelectorAll(".speed").forEach((x) => x.classList.toggle("on", x === b));
  }),
);
$("#tour").onclick = () => {
  app.tour = !app.tour;
  $("#tour").classList.toggle("on", app.tour);
  app.tourStart = performance.now();
  if (app.tour) setAutoOrbit(true);
};
// compare slider
{
  const wrap = $("#cmpwrap");
  let dragging = false;
  const setSplit = (x) => {
    const r = wrap.getBoundingClientRect();
    app.split = Math.min(1, Math.max(0, (x - r.left) / r.width));
    layoutCompare();
  };
  $("#cmphandle").addEventListener("pointerdown", (e) => { dragging = true; $("#cmphandle").setPointerCapture(e.pointerId); });
  $("#cmphandle").addEventListener("pointermove", (e) => dragging && setSplit(e.clientX));
  $("#cmphandle").addEventListener("pointerup", () => (dragging = false));
}
function layoutCompare() {
  if (!app.compare || !app.scene) return;
  const cw = canvas.clientWidth, ch = canvas.clientHeight, r = compareRect(cw, ch);
  const w = $("#cmpwrap");
  Object.assign(w.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px` });
  $("#cmpimg").style.clipPath = `inset(0 ${100 - app.split * 100}% 0 0)`;
  $("#cmphandle").style.left = `${app.split * 100}%`;
}

// ---------------------------------------------------------------------------------------------- main loop
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - (app.lastT || now)) / 1000);
  app.lastT = now;
  const s = app.scene;
  if (!s) return;
  const [vw, vh] = canvasSize();
  // playback
  // While frames are still arriving, playback waits at the last arrived frame (like a video player) instead of
  // looping over the part that has arrived; it loops only once the whole clip is in.
  const nAll = s.frames.length, nLoaded = s.loadedCount(), waiting = app.playing && nLoaded < nAll && app.tFrame >= nLoaded - 1;
  if (app.playing && nLoaded > 1) {
    const t = app.tFrame + dt * s.meta.fps * app.speed;
    app.tFrame = nLoaded < nAll ? Math.min(t, nLoaded - 1) : t % nAll;
  }
  const k = Math.min(Math.floor(app.tFrame), nLoaded - 1);
  if (k !== s.cur && !app.pending) {
    const before = s.cur, [r0, r1] = s.seek(k);
    if (s.cur !== before) {
      sendData();
      app.pending = { seq: app.seq, r0, r1 };
    }
  }
  $("#timeline").value = String(k);
  $("#frameno").textContent = waiting ? `loading ${nLoaded} / ${nAll}` : `${k + 1} / ${nAll}`;
  const loadedPct = Math.round((100 * nLoaded) / s.meta.frames.length);
  $("#timeline").style.setProperty("--loaded", `${loadedPct}%`);
  // camera animation, flying, auto-orbit
  if (app.anim) {
    const a = app.anim, u = Math.min(1, (now - a.t0) / a.dur), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
    const q = slerp(a.from.q, a.to.q, e), ax = axesFromQuat(q);
    app.cam = { p: a.from.p.map((v, i) => v + (a.to.p[i] - v) * e), ...ax };
    if (u >= 1) { app.anim = null; app.target = a.tgt; app.cam = orthonormalize(app.cam); }
    app.viewDirty = true;
  }
  if (keys.size) {
    fly((keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0), (keys.has("d") ? 1 : 0) - (keys.has("a") ? 1 : 0), (keys.has("e") ? 1 : 0) - (keys.has("q") ? 1 : 0));
  }
  if (!app.autoOrbit && !app.compare && now - app.lastInteract > 45000) setAutoOrbit(true);
  if (app.autoOrbit && !app.anim && !app.compare) {
    const prev = app.orbitPhase;
    app.orbitPhase += dt * 0.35;
    const dyaw = app.span.amp * (Math.sin(app.orbitPhase) - Math.sin(prev));
    const c = app.cam, rel = rot(v3.sub(c.p, app.target), app.up, dyaw);
    if (inRange(rel) || !inRange(v3.sub(c.p, app.target))) {
      app.cam = orthonormalize({ p: v3.add(app.target, rel), x: rot(c.x, app.up, dyaw), y: rot(c.y, app.up, dyaw), z: rot(c.z, app.up, dyaw) });
      app.viewDirty = true;
    }
  }
  if (app.tour && now - app.tourStart > 20000) {
    app.tourStart = now;
    let j = app.sceneIdx;
    do j = (j + 1) % app.scenes.length; while (app.scenes[j].href && j !== app.sceneIdx);
    openScene(j);
    return;
  }
  if (app.viewDirty) { sendView(); app.viewDirty = false; app.redraw = true; }
  // draw only when something changed (camera, frame, depth order, canvas size, compare mode)
  const key = `${app.compare}`;
  if (app.redraw || key !== app.drawKey) {
    R.draw(app.cam, intrinsics(vw, vh), vw, vh, s);
    app.redraw = false;
    app.drawKey = key;
    app.draws = (app.draws || 0) + 1;
  }
  if (app.compare) {
    const src = app.gt[k];
    if (src && app.cmpSrc !== src) { $("#cmpimg").src = src; app.cmpSrc = src; }
    layoutCompare();
  }
  // stats
  app.fpsN++;
  if (now - app.fpsT > 500) {
    const el = now - app.fpsT, fps = (1000 * app.fpsN) / el, dps = (1000 * (app.draws || 0)) / el;
    app.fpsT = now; app.fpsN = 0; app.draws = 0;
    $("#stats").textContent = `${(s.meta.n_alive[k] / 1000).toFixed(0)}k Gaussians · ${(app.playing || app.autoOrbit ? dps : fps).toFixed(0)} fps`;
  }
  window.__demoReady = R.count > 0 && app.sortSeq === app.seq && !app.pending && s.cur === k;
}

// ---------------------------------------------------------------------------------------------- start
async function main() {
  try {
    R = new Renderer(canvas);
  } catch (e) {
    $("#loadlabel").textContent = e.message;
    return;
  }
  const r = await fetch("scenes/index.json");
  if (!r.ok) throw new Error(`scenes/index.json: HTTP ${r.status}`);
  const idx = await r.json();
  app.scenes = idx.scenes;
  const groups = {};
  idx.scenes.forEach((s, i) => (groups[s.dataset] = groups[s.dataset] || []).push([s, i]));
  // A scene with href lives on the other page of the shared copy (one page cannot hold every full clip).
  const remote = (list) => list.every(([s]) => s.href), where = idx.elsewhere || "on the other page";
  $("#scenes").innerHTML = Object.entries(groups)
    .map(([d, list]) => `<div class="group"><div class="gname">${d}${remote(list) ? ` <span class="elsewhere">${where}</span>` : ""}</div>${list
      .map(([s, i]) => s.href
        ? `<a class="scene remote" href="${s.href}" target="_blank" rel="noopener" title="Opens ${where}"><img src="scenes/${s.id}/thumb.jpg" alt=""><span>${s.label}</span><span class="out" aria-hidden="true">↗</span></a>`
        : `<button class="scene" data-i="${i}"><img src="scenes/${s.id}/thumb.jpg" alt=""><span>${s.label}</span></button>`)
      .join("")}</div>`)
    .join("");
  document.querySelectorAll("button.scene").forEach((b) => (b.onclick = () => { if (app.tour) $("#tour").click(); openScene(+b.dataset.i); }));
  // #scene-name in the address opens that scene (the artifact host passes only a plain #name to the page)
  window.addEventListener("hashchange", () => { const i = sceneFromHash(); if (i >= 0 && i !== app.sceneIdx) openScene(i); });
  const q = new URLSearchParams(location.search);
  if (q.has("validate")) setupValidation(q);
  if (q.has("paused")) { app.playing = false; $("#play").innerHTML = ICON_PLAY; setAutoOrbit(false); app.lastInteract = Infinity; }
  const firstLocal = Math.max(0, idx.scenes.findIndex((s) => !s.href));
  const start = q.has("scene") ? Math.max(0, idx.scenes.findIndex((s) => s.id === q.get("scene")))
    : sceneFromHash() >= 0 ? sceneFromHash() : firstLocal;
  await openScene(start);
  requestAnimationFrame(frame);
}

// Validation mode (?validate=1&scene=<id>&frame=<k>): render exactly at the held-out camera's resolution and
// intrinsics, paused, so the canvas can be compared with our gsplat render.
function setupValidation(q) {
  document.body.classList.add("validate");
  app.playing = false;
  app.autoOrbit = false;
  app.lastInteract = Infinity;
  const kf = +(q.get("frame") || 0);
  const origOpen = openScene;
  window.__orbit = (dx, dy) => { orbit(dx, dy); app.viewDirty = true; app.redraw = true; };
  window.__frame = (k) => { app.tFrame = k; app.redraw = true; };
  window.__validate = async () => {
    const s = app.scene, m = s.meta;
    await s.loadRest;
    app.tFrame = kf;
    canvas.style.width = `${m.width}px`;
    canvas.style.height = `${m.height}px`;
    app.compare = false;
    const ho = heldOutIndex(), c = m.cameras[ho];
    app.cam = orthonormalize(camFromC2W(c.c2w));
    app.camK = { fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy };
    app.viewDirty = true;
    window.__exactK = true;
  };
  const oldIntr = intrinsics;
  intrinsics = (vw, vh) => (window.__exactK ? { ...app.camK } : oldIntr(vw, vh));
  canvasSize = () => {
    if (window.__exactK) {
      const m = app.scene.meta;
      if (canvas.width !== m.width) { canvas.width = m.width; canvas.height = m.height; app.viewDirty = true; }
      return [m.width, m.height];
    }
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    return [w, h];
  };
}

main().catch((e) => { $("#loading").classList.remove("hidden"); $("#loadlabel").textContent = `Could not start: ${e.message}`; });
