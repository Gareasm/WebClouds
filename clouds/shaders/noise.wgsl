// Compute shader: 3D noise texture generation
// Writes to a 128³ r32float texture (shape noise) or 32³ (detail noise).
// Dispatched once at startup.

// ── Output texture ──────────────────────────────────────────────────────────
@group(0) @binding(0) var output: texture_storage_3d<r32float, write>;

// ── Uniforms ────────────────────────────────────────────────────────────────
struct NoiseParams {
  size        : u32,   // texture dimension (128 or 32)
  octaves     : u32,   // fBm octave count
  mode        : u32,   // 0 = shape (Perlin+Worley), 1 = detail (Worley only)
  _pad        : u32,
};
@group(0) @binding(1) var<uniform> params: NoiseParams;

// ── Hash / pseudo-random helpers ─────────────────────────────────────────────

fn hash3(p: vec3<u32>) -> u32 {
  var x = p.x * 1664525u + p.y * 1013904223u + p.z * 2246822519u;
  x ^= x >> 13u;
  x *= 1274126177u;
  x ^= x >> 16u;
  return x;
}

// Deterministic float in [0,1) from a 3-component integer seed
fn rand3(p: vec3<u32>) -> f32 {
  return f32(hash3(p) & 0xFFFFFFu) / f32(0x1000000u);
}

// Gradient for Perlin: maps hash to one of 12 directions on a cube's edges
fn perlinGrad(h: u32, d: vec3<f32>) -> f32 {
  let idx = h & 15u;
  // 12 gradient vectors from the classic Perlin set
  var u: f32; var v: f32;
  if (idx < 8u) { u = d.x; } else { u = d.y; }
  if (idx < 4u) { v = d.y; } else if (idx == 12u || idx == 14u) { v = d.x; } else { v = d.z; }
  let su = select(-u, u, (idx & 1u) == 0u);
  let sv = select(-v, v, (idx & 2u) == 0u);
  return su + sv;
}

// ── Smooth interpolation ─────────────────────────────────────────────────────

fn fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

// ── 3D Perlin noise, returns [-1, 1] ────────────────────────────────────────

fn perlin3(p: vec3<f32>) -> f32 {
  let ip = vec3<u32>(vec3<i32>(floor(p)) & vec3<i32>(255));
  let fp = fract(p);
  let u  = vec3<f32>(fade(fp.x), fade(fp.y), fade(fp.z));

  // Hash the 8 corners of the unit cube
  let aaa = hash3(ip);
  let baa = hash3(ip + vec3<u32>(1u, 0u, 0u));
  let aba = hash3(ip + vec3<u32>(0u, 1u, 0u));
  let bba = hash3(ip + vec3<u32>(1u, 1u, 0u));
  let aab = hash3(ip + vec3<u32>(0u, 0u, 1u));
  let bab = hash3(ip + vec3<u32>(1u, 0u, 1u));
  let abb = hash3(ip + vec3<u32>(0u, 1u, 1u));
  let bbb = hash3(ip + vec3<u32>(1u, 1u, 1u));

  // Gradient dots
  let g000 = perlinGrad(aaa, fp - vec3<f32>(0.0, 0.0, 0.0));
  let g100 = perlinGrad(baa, fp - vec3<f32>(1.0, 0.0, 0.0));
  let g010 = perlinGrad(aba, fp - vec3<f32>(0.0, 1.0, 0.0));
  let g110 = perlinGrad(bba, fp - vec3<f32>(1.0, 1.0, 0.0));
  let g001 = perlinGrad(aab, fp - vec3<f32>(0.0, 0.0, 1.0));
  let g101 = perlinGrad(bab, fp - vec3<f32>(1.0, 0.0, 1.0));
  let g011 = perlinGrad(abb, fp - vec3<f32>(0.0, 1.0, 1.0));
  let g111 = perlinGrad(bbb, fp - vec3<f32>(1.0, 1.0, 1.0));

  // Trilinear interpolation
  let x0 = mix(g000, g100, u.x);
  let x1 = mix(g010, g110, u.x);
  let x2 = mix(g001, g101, u.x);
  let x3 = mix(g011, g111, u.x);
  let y0 = mix(x0,   x1,   u.y);
  let y1 = mix(x2,   x3,   u.y);
  return mix(y0, y1, u.z);
}

// ── 3D Worley (cellular) noise, returns [0, 1] ──────────────────────────────
// Searches a 3×3×3 cell neighbourhood for the nearest feature point.

fn worley3(p: vec3<f32>) -> f32 {
  let ip  = vec3<i32>(floor(p));
  var minDist = 1e10;

  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let cell = ip + vec3<i32>(dx, dy, dz);
        // Wrap cell to avoid negative seeds
        let ucell = vec3<u32>(((cell % 256) + 256) % 256);

        // Feature point jittered within this cell
        let fx = f32(cell.x) + rand3(ucell * vec3<u32>(1u, 7u, 13u));
        let fy = f32(cell.y) + rand3(ucell * vec3<u32>(5u, 3u, 11u));
        let fz = f32(cell.z) + rand3(ucell * vec3<u32>(9u, 2u, 17u));

        let diff = p - vec3<f32>(fx, fy, fz);
        let d    = dot(diff, diff); // squared distance (avoids sqrt)

        if (d < minDist) { minDist = d; }
      }
    }
  }
  return 1.0 - saturate(sqrt(minDist)); // invert: peaks at feature points
}

// ── Fractal Brownian Motion wrappers ─────────────────────────────────────────

fn fbmPerlin(p_in: vec3<f32>, octaves: u32) -> f32 {
  var val = 0.0;
  var amp = 0.5;
  var freq = 1.0;
  var p = p_in;
  for (var i = 0u; i < octaves; i++) {
    val  += perlin3(p * freq) * amp;
    freq *= 2.0;
    amp  *= 0.5;
  }
  return val; // [-1, 1] roughly
}

fn fbmWorley(p_in: vec3<f32>, octaves: u32) -> f32 {
  var val = 0.0;
  var amp = 0.5;
  var freq = 1.0;
  var p = p_in;
  for (var i = 0u; i < octaves; i++) {
    val  += worley3(p * freq) * amp;
    freq *= 2.0;
    amp  *= 0.5;
  }
  return saturate(val);
}

// ── Remap helper (from Frostbite paper) ──────────────────────────────────────

fn remap(v: f32, lo: f32, hi: f32, newLo: f32, newHi: f32) -> f32 {
  return newLo + saturate((v - lo) / (hi - lo)) * (newHi - newLo);
}

// ── Main compute entry ───────────────────────────────────────────────────────

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = params.size;
  if (id.x >= size || id.y >= size || id.z >= size) { return; }

  // Normalised [0,1] coordinate within the texture
  let uv = (vec3<f32>(id) + 0.5) / f32(size);

  var value: f32;

  if (params.mode == 0u) {
    // ── Shape noise: low-freq Perlin fBm + eroded by Worley ─────────────────
    // Scale so one texture = ~4 cloud "cells" across
    let pSample = uv * 4.0;
    let perlinVal = fbmPerlin(pSample, params.octaves);        // [-1, 1]
    let perlinN   = perlinVal * 0.5 + 0.5;                    // [0, 1]

    // Worley at 3 frequencies (spec: 3 octaves)
    let w0 = worley3(uv * 4.0);
    let w1 = worley3(uv * 8.0);
    let w2 = worley3(uv * 16.0);
    let worleyFbm = w0 * 0.625 + w1 * 0.25 + w2 * 0.125;

    // Frostbite remap: use Perlin as base, erode with Worley
    value = remap(perlinN, worleyFbm * 0.625, 1.0, 0.0, 1.0);
    value = saturate(value);
  } else {
    // ── Detail noise: Worley fBm only (high-frequency) ───────────────────────
    let w0 = worley3(uv * 4.0);
    let w1 = worley3(uv * 8.0);
    let w2 = worley3(uv * 16.0);
    value = saturate(w0 * 0.625 + w1 * 0.25 + w2 * 0.125);
  }

  textureStore(output, vec3<i32>(id), vec4<f32>(value, 0.0, 0.0, 0.0));
}
