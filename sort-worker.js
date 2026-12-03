// Depth sort for the splat viewer: back-to-front order of the live Gaussians along the camera's viewing axis.
// Messages in:  {type: "data", pos: Float32Array(3n), alive: Uint8Array(n), seq}
//               {type: "view", campos: [x,y,z], fwd: [x,y,z], near, bucket}
// Message out:  {order: Uint32Array, count, seq}   (ids, farthest first)
// The order is exact: a two-pass radix sort on the float32 depth bits (positive floats sort like their bits).
// bucket: the older 16-bit counting sort on inverse depth, kept for comparisons only.
let pos = null, alive = null, seq = 0, view = null, dirty = false, busy = false;
let depth = null, keys = null, tmp = null;
const c0 = new Uint32Array(65536), c1 = new Uint32Array(65536);

function sort() {
  if (!pos || !view) return;
  const n = alive.length;
  if (!depth || depth.length < n) {
    depth = new Float32Array(n);
    keys = new Uint32Array(n);
    tmp = new Uint32Array(n);
  }
  const [cx, cy, cz] = view.campos, [fx, fy, fz] = view.fwd, near = view.near;
  let m = 0, lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    const d = (pos[3 * i] - cx) * fx + (pos[3 * i + 1] - cy) * fy + (pos[3 * i + 2] - cz) * fz;
    if (d < near) continue;
    depth[m] = d;
    keys[m] = i;
    m++;
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  const o = new Uint32Array(m);
  if (m > 0 && view.bucket) {
    const counts = c0, starts = c1, ilo = 1 / hi, ihi = 1 / lo, s = 65535 / Math.max(ihi - ilo, 1e-12);
    counts.fill(0);
    const b = new Uint16Array(m);
    for (let k = 0; k < m; k++) {
      const v = Math.min(65535, Math.max(0, ((1 / depth[k] - ilo) * s) | 0));
      b[k] = v;
      counts[v]++;
    }
    starts[0] = 0;
    for (let v = 1; v < 65536; v++) starts[v] = starts[v - 1] + counts[v - 1];
    for (let k = 0; k < m; k++) o[starts[b[k]]++] = keys[k];
  } else if (m > 0) {
    // far first = descending depth = ascending (~bits)
    const bits = new Uint32Array(depth.buffer, 0, m);
    for (let k = 0; k < m; k++) bits[k] = ~bits[k] >>> 0;
    c0.fill(0); c1.fill(0);
    for (let k = 0; k < m; k++) { const v = bits[k]; c0[v & 0xffff]++; c1[v >>> 16]++; }
    let a0 = 0, a1 = 0;
    for (let v = 0; v < 65536; v++) { const t0 = c0[v], t1 = c1[v]; c0[v] = a0; c1[v] = a1; a0 += t0; a1 += t1; }
    for (let k = 0; k < m; k++) tmp[c0[bits[k] & 0xffff]++] = k;
    for (let j = 0; j < m; j++) { const k = tmp[j]; o[c1[bits[k] >>> 16]++] = keys[k]; }
  }
  postMessage({ order: o, count: m, seq }, [o.buffer]);
}

function pump() {
  if (busy || !dirty) return;
  busy = true;
  dirty = false;
  sort();
  busy = false;
  if (dirty) setTimeout(pump, 0);
}

onmessage = (e) => {
  const d = e.data;
  if (d.type === "data") {
    pos = d.pos;
    alive = d.alive;
    seq = d.seq;
  } else if (d.type === "view") {
    view = d;
  }
  dirty = true;
  setTimeout(pump, 0);
};
