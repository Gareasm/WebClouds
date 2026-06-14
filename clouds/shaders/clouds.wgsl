// Fragment shader: volumetric cloud ray marcher
// Phase 4: unlit density march + alpha compositing + blue noise jitter
// Phase 5a: Beer-Lambert shadow ray + transmittance-based lighting
// Phase 5b: Henyey-Greenstein phase function
// Phase 5c: Ambient in-scatter (sky bounce + ground bounce)
// Phase 5d: Rayleigh sky gradient + sun disc + corona halo

// ── Shared structs ───────────────────────────────────────────────────────────

struct VertexOut {
  @builtin(position) position : vec4<f32>,
  @location(0)       uv       : vec2<f32>,
};

struct CameraUniforms {
  view_proj     : mat4x4<f32>,
  inv_view_proj : mat4x4<f32>,
  cam_pos       : vec3<f32>,
  time          : f32,
  resolution    : vec2<f32>,
  _pad          : vec2<f32>,
};

struct CloudUniforms {
  sun_dir       : vec3<f32>,
  sun_intensity : f32,
  sun_color     : vec3<f32>,
  coverage      : f32,
  cloud_base    : f32,
  cloud_top     : f32,
  density_scale : f32,
  wind_offset   : vec2<f32>,
  noise_scale   : f32,   // 1/world-units per noise tile — smaller = bigger clouds
  _pad          : f32,
};

// ── Bindings ─────────────────────────────────────────────────────────────────

@group(0) @binding(0) var<uniform> camera     : CameraUniforms;
@group(0) @binding(1) var<uniform> cloud      : CloudUniforms;

@group(1) @binding(0) var shape_noise         : texture_3d<f32>;
@group(1) @binding(1) var detail_noise        : texture_3d<f32>;
@group(1) @binding(2) var blue_noise_tex      : texture_2d<f32>;

// ── Vertex shader (fullscreen triangle) ──────────────────────────────────────

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = pos[vi];
  var out: VertexOut;
  out.position = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

// Sample shape noise at a world position, tiled to noise-texture scale.
// Returns a value in [0, 1].
fn sampleDensity(world_pos: vec3<f32>) -> f32 {
  // Map world space to noise texture UV.
  // Cloud layer is ~2000 units tall; tile noise ~4× across that span.
  let noise_scale = cloud.noise_scale;
  let uv = (world_pos + vec3<f32>(cloud.wind_offset, 0.0).xzy) * noise_scale;

  // textureLoad needs integer coords — wrap manually
  let tex_size = vec3<f32>(textureDimensions(shape_noise));
  let raw      = fract(uv) * tex_size;
  let coord    = vec3<i32>(raw) % vec3<i32>(tex_size);
  let shape    = textureLoad(shape_noise, coord, 0).r;

  // Density remap: subtract (1 - coverage) so coverage=1 → dense, coverage=0 → empty
  let density = max(0.0, shape - (1.0 - cloud.coverage));
  return saturate(density * cloud.density_scale);
}

// Ray-slab intersection for the horizontal cloud layer.
// Returns (t_entry, t_exit). t_exit < 0 means the ray misses.
fn raySlab(ray_o: vec3<f32>, ray_d: vec3<f32>) -> vec2<f32> {
  // Avoid divide-by-zero for nearly-horizontal rays
  let inv_dy = 1.0 / (ray_d.y + 1e-7);
  var t0 = (cloud.cloud_base - ray_o.y) * inv_dy;
  var t1 = (cloud.cloud_top  - ray_o.y) * inv_dy;
  if (t0 > t1) { let tmp = t0; t0 = t1; t1 = tmp; }
  return vec2<f32>(max(t0, 0.0), t1);
}

// ── Fragment shader ───────────────────────────────────────────────────────────

const MAX_DIST     : f32 = 200000.0;
const NUM_STEPS    : i32 = 64;
const SHADOW_STEPS : i32 = 6;
const ALPHA_CUTOFF : f32 = 0.99;

// Absorption coefficient — controls how opaque a unit of cloud is.
// Higher = darker interiors and stronger self-shadowing.
const ABSORPTION   : f32 = 0.25;

// ── Beer-Lambert shadow ray ───────────────────────────────────────────────────
// Marches from 'pos' toward the sun and accumulates optical depth.
// Returns transmittance in [0,1]: 1 = fully lit, 0 = fully shadowed.
fn sunTransmittance(pos: vec3<f32>) -> f32 {
  let sun_dir = normalize(cloud.sun_dir);

  // Find how far the shadow ray travels inside the cloud slab
  let slab = raySlab(pos, sun_dir);
  let shadow_dist = min(slab.y - slab.x, cloud.cloud_top - cloud.cloud_base);
  if (shadow_dist <= 0.0) { return 1.0; }

  let step = shadow_dist / f32(SHADOW_STEPS);
  var optical_depth = 0.0;

  for (var i = 0; i < SHADOW_STEPS; i++) {
    let t        = (f32(i) + 0.5) * step;   // sample at cell centres
    let sp       = pos + sun_dir * t;
    optical_depth += sampleDensity(sp) * step;
  }

  // Beer-Lambert: transmittance = exp(-optical_depth * absorption)
  return exp(-optical_depth * ABSORPTION);
}

// ── Henyey-Greenstein phase function ─────────────────────────────────────────
// Models anisotropic scattering: how much light reaches the eye depending on
// the angle between the view ray and the sun direction.
//   g =  0.2  → isotropic (uniform glow in all directions)
//   g =  0.7  → strong forward scattering (silver lining toward sun)
//   g = -0.7  → back-scattering term (brightens cloud edges facing away)
// We blend two lobes (forward + back) for a more natural dual-lobe look.
fn henyeyGreenstein(cos_theta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(1.0 + g2 - 2.0 * g * cos_theta, 1.5));
}

fn phaseFunction(ray_d: vec3<f32>, sun_d: vec3<f32>) -> f32 {
  let cos_theta = dot(ray_d, normalize(sun_d));
  // Forward lobe (g=0.7) — silver lining when looking into sun
  let forward  = henyeyGreenstein(cos_theta,  0.7);
  // Backward lobe (g=-0.15) — gentle brightening on the shadowed side
  let backward = henyeyGreenstein(cos_theta, -0.15);
  // Blend: mostly forward, a touch of back-scatter
  return mix(backward, forward, 0.7);
}

// ── Ambient in-scatter ────────────────────────────────────────────────────────
// Two cheap terms — no extra ray marching needed.
//
// Sky ambient: soft blue light from the atmosphere above the cloud.
//   Strongest at the top of the cloud layer, fades toward the base.
//
// Ground bounce: warm reflected light from below.
//   Strongest at the base of the cloud, fades toward the top.
//   In reality this is light that has passed through the cloud and
//   reflected off the Earth surface back upward.
//
// height_frac: 0 = cloud base, 1 = cloud top
fn ambientLight(pos: vec3<f32>, sun_color: vec3<f32>, sun_intensity: f32) -> vec3<f32> {
  let height_frac = saturate((pos.y - cloud.cloud_base) / (cloud.cloud_top - cloud.cloud_base));

  // Sky ambient — matches zenith Rayleigh color, stronger at cloud tops
  let sky_color   = vec3<f32>(0.2, 0.4, 0.8);
  let sky_ambient = sky_color * 0.15 * (0.5 + 0.5 * height_frac);

  // Ground bounce — warm tint tinted by sun color, strongest at cloud base
  let ground_color  = sun_color * sun_intensity;
  let ground_bounce = ground_color * 0.05 * (1.0 - height_frac);

  return sky_ambient + ground_bounce;
}

// ── Rayleigh sky + sun disc ───────────────────────────────────────────────────
// A physically-inspired (not exact) sky model:
//
//   Rayleigh term: scatters short wavelengths (blue) more than long ones (red).
//     At zenith the sky is deep blue; at the horizon it's pale/white because
//     the ray travels through more atmosphere and all wavelengths scatter.
//
//   Mie term: forward-scatters all wavelengths equally — gives the bright
//     white/grey glow around the sun (corona / halo).
//
//   Sun disc: a tight pow() falloff for the actual disc, tinted by sun_color.
//
// ray_d  — normalised view ray direction
// sun_d  — normalised sun direction (from scene uniforms)
fn skyColor(ray_d: vec3<f32>, sun_d: vec3<f32>) -> vec3<f32> {
  let cos_sun   = dot(ray_d, sun_d);
  let horizon_t = 1.0 - max(ray_d.y, 0.0);   // 0 at zenith, 1 at horizon

  // ── Rayleigh gradient ──────────────────────────────────────────────────────
  // Zenith colour: deep blue. Horizon colour: pale sky blue.
  let zenith_col  = vec3<f32>(0.05, 0.2, 0.6);
  let horizon_col = vec3<f32>(0.55, 0.75, 0.95);
  // Smooth² blend so the gradient isn't linear (matches real sky curvature)
  let blend       = pow(horizon_t, 2.5);
  var sky         = mix(zenith_col, horizon_col, blend);

  // Tint the horizon toward sun color near the sun azimuth — warm glow
  let sun_horiz   = max(cos_sun, 0.0) * horizon_t;
  sky            += cloud.sun_color * cloud.sun_intensity * 0.25 * sun_horiz;

  // ── Mie corona / halo ─────────────────────────────────────────────────────
  // Wider, softer glow ring around the sun — pow() with lower exponent
  let mie_halo    = pow(max(cos_sun, 0.0), 8.0) * 0.4;
  sky            += cloud.sun_color * mie_halo;

  // ── Sun disc ───────────────────────────────────────────────────────────────
  let sun_disc    = pow(max(cos_sun, 0.0), 1024.0);   // tight disc
  sky            += cloud.sun_color * cloud.sun_intensity * sun_disc * 12.0;

  // Below horizon: fade to dark navy instead of pure black
  let ground_color = vec3<f32>(0.08, 0.1, 0.35);
  sky = mix(ground_color, sky, step(0.0, ray_d.y));

  return sky;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let frag_coord = in.position;
  // ── Reconstruct ray ────────────────────────────────────────────────────────
  let ndc     = vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 1.0, 1.0);
  let world_h = camera.inv_view_proj * ndc;
  let world_p = world_h.xyz / world_h.w;
  let ray_o   = camera.cam_pos;
  let ray_d   = normalize(world_p - ray_o);

  // ── Ray-slab intersection ──────────────────────────────────────────────────
  let slab = raySlab(ray_o, ray_d);
  if (slab.y <= slab.x || slab.y <= 0.0) {
    // Ray misses the cloud slab entirely — pure sky
    return vec4<f32>(skyColor(ray_d, normalize(cloud.sun_dir)), 1.0);
  }

  // ── Blue-noise jitter on ray entry (breaks banding) ───────────────────────
  let bn_size  = vec2<i32>(textureDimensions(blue_noise_tex));
  let bn_coord = vec2<i32>(frag_coord.xy) % bn_size;
  let jitter   = textureLoad(blue_noise_tex, bn_coord, 0).r; // [0, 1]

  let march_dist = slab.y - slab.x;
  let step_size  = march_dist / f32(NUM_STEPS);

  // Offset entry by jitter to avoid regular-grid banding
  let t_start = slab.x + jitter * step_size;

  // ── March ──────────────────────────────────────────────────────────────────
  var accum_color = vec3<f32>(0.0);
  var accum_alpha = 0.0;

  for (var i = 0; i < NUM_STEPS; i++) {
    let t   = t_start + f32(i) * step_size;
    if (t > slab.y) { break; }

    let pos     = ray_o + ray_d * t;
    let density = sampleDensity(pos);

    if (density > 0.001) {
      // ── Beer-Lambert + HG phase + ambient lighting ─────────────────────────
      let transmittance = sunTransmittance(pos);
      let phase         = phaseFunction(ray_d, cloud.sun_dir);

      // Direct sun: attenuated by self-shadowing, shaped by phase function
      let direct  = cloud.sun_color * cloud.sun_intensity * transmittance * phase;

      // Ambient: sky bounce from above + ground bounce from below
      // Ambient doesn't depend on sun transmittance — it's multi-directional
      // scattered light, so even fully shadowed samples receive it.
      let ambient = ambientLight(pos, cloud.sun_color, cloud.sun_intensity);

      let lit_color = direct + ambient;

      // Front-to-back alpha compositing
      let sigma_t = density * ABSORPTION;
      let a       = 1.0 - exp(-sigma_t * step_size);
      accum_color += lit_color * a * (1.0 - accum_alpha);
      accum_alpha += a * (1.0 - accum_alpha);

      if (accum_alpha >= ALPHA_CUTOFF) { break; }
    }
  }

  // ── Aerial perspective (atmospheric haze) ────────────────────────────────
  // Clouds far from the camera fade toward the sky color, simulating
  // the atmosphere between the viewer and the cloud. This also softens
  // the hard edge where clouds meet the horizon.
  // t_mid: approximate travel distance to the cloud mass center
  let t_mid       = (slab.x + slab.y) * 0.5;
  let haze_dist   = t_mid / 150000.0;                          // normalise to ~150km
  let haze_factor = 1.0 - exp(-haze_dist * haze_dist * 2.0);  // soft exponential²
  let haze_sky    = skyColor(ray_d, normalize(cloud.sun_dir));

  // Composite accumulated cloud over the Rayleigh sky, then apply haze
  let sky         = haze_sky;
  let cloud_color = accum_color + sky * (1.0 - accum_alpha);
  let final_color = mix(cloud_color, haze_sky, haze_factor * (1.0 - accum_alpha * 0.5));
  return vec4<f32>(final_color, 1.0);
}
