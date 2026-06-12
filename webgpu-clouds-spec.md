# WebGPU Photorealistic Cloud Renderer — Spec Sheet

## Stack
- Language:      TypeScript
- Build tool:    Vite (vanilla-ts template)
- Graphics API:  WebGPU (raw, no Three.js)
- Shader lang:   WGSL
- Target:        Chrome/Edge (stable), Firefox (flag), Safari (partial)
- Deployment:    Cloudflare Pages or Netlify (HTTPS required for WebGPU)


## Project Structure

clouds/
  src/
    main.ts              — WebGPU init, canvas, render loop
    noise-generator.ts   — Compute pass: writes 3D noise texture once at startup
    cloud-renderer.ts    — Render pass: fullscreen ray march quad
    camera.ts            — Camera uniforms, ray generation helpers
    uniforms.ts          — Shared GPUBuffer layout definitions
  shaders/
    noise.wgsl           — Compute shader: 3D Worley + Perlin + fBm
    clouds.wgsl          — Fragment shader: ray marcher + Beer-Lambert + HG scattering
    sky.wgsl             — Fragment shader: Rayleigh sky + sun disc
    upscale.wgsl         — Bilateral upscale pass (phase 6)
  assets/
    blue_noise_256.png   — Blue noise texture for ray jitter (Christoph Peters)
  index.html
  vite.config.ts


## Phase Checklist

### Phase 1 — Scaffold & WebGPU bootstrap (~3–4 days)
[ ] npm create vite@latest clouds -- --template vanilla-ts
[ ] Request GPUAdapter + GPUDevice; graceful fallback if unavailable
[ ] Configure GPUCanvasContext (bgra8unorm format)
[ ] requestAnimationFrame render loop: CommandEncoder → render pass → submit
MILESTONE: Blue canvas clearing via WebGPU every frame

### Phase 2 — Fullscreen quad & camera rays (~4–5 days)
[ ] Hardcoded fullscreen triangle in vertex shader (no vertex buffer needed)
[ ] UV coords derived from clip position, visualised as RG color
[ ] Ray origin + direction computed per pixel in fragment shader
[ ] Camera uniform buffer: position, FOV, aspect ratio, view matrix
[ ] device.queue.writeBuffer each frame to update camera
MILESTONE: UV gradient on screen, camera uniforms updating live

### Phase 3 — 3D noise textures on the GPU (~1–1.5 weeks)
[ ] GPUTexture: dimension '3d', format r32float, size 128×128×128
[ ] Compute shader pipeline: @workgroup_size(8,8,8), texture_storage_3d write
[ ] 3D Perlin noise in WGSL (hash function + gradient table)
[ ] 3D Worley (cellular) noise in WGSL (nearest feature point per voxel)
[ ] Fractal Brownian Motion: 4–6 octaves, frequency×2 / amplitude×0.5 per octave
[ ] Combine: Perlin for large shape, subtract Worley to erode edges
[ ] Visualise 2D slice in fragment shader — tune until shapes look fluffy
MILESTONE: Grayscale noise slice that looks like clouds from above

### Phase 4 — Basic ray marcher (~1 week)
[ ] Cloud layer slab: cloudBase and cloudTop world-space uniforms
[ ] Ray-slab intersection: find entry and exit t values
[ ] March N steps (start: 64) between entry and exit
[ ] Sample 3D noise texture at each step world position
[ ] Density remap: smoothstep threshold, discard low-density values
[ ] Front-to-back alpha compositing: alpha += density * (1 - alpha)
[ ] Early exit when accumulated alpha > 0.99
[ ] Blue noise jitter on ray start offset (import blue_noise_256.png)
MILESTONE: White volumetric clouds, no lighting yet

### Phase 5 — Lighting & atmosphere (~2 weeks)
[ ] Shadow ray: 6–8 steps toward sun per primary sample
[ ] Beer-Lambert: transmittance = exp(-optical_depth * absorption)
[ ] Multiply each sample color by transmittance (self-shadowing)
[ ] Henyey-Greenstein phase function (g ≈ 0.7 for forward scattering)
[ ] Ambient in-scatter term (light bouncing up from below)
[ ] Sun direction + sun color uniforms
[ ] Rayleigh sky: dot(rayDir, sunDir) drives gradient, zenith to horizon
[ ] Sun disc: tight pow() falloff around sun direction
[ ] Blend sky with cloud alpha (sky shows through transparent cloud)
MILESTONE: Physically lit clouds with self-shadow, silver lining, sky

### Phase 6 — Performance & quality pass (~1 week)
[ ] Temporal reprojection: 90% prev frame + 10% current (requires prev camera matrix)
[ ] Quarter-resolution cloud render texture + bilateral upscale pass
[ ] Variable step count: 32 in empty space, 128 in dense cloud
[ ] Low-res pre-sample to skip empty space (empty space skipping)
[ ] ACES filmic tone mapping
[ ] Gamma correction: output ^ (1/2.2)
MILESTONE: 60fps desktop, 30fps integrated GPU

### Phase 7 — Polish, UI & deployment (~1 week)
[ ] Sliders: sun elevation, cloud coverage, cloud density, wind speed
[ ] Wind: animate noise sample UV offset by time * windSpeed uniform
[ ] Lerp all parameter changes to avoid popping
[ ] Time-of-day presets: sunrise, noon, golden hour, dusk
[ ] Shader hot-reload in dev: fetch WGSL as text, recreate pipeline on change
[ ] npm run build → deploy dist/ to Cloudflare Pages or Netlify
MILESTONE: Deployed, interactive, real-time photorealistic clouds


## Uniform Buffer Layout

// Camera uniforms (binding 0)
struct CameraUniforms {
  view_proj:     mat4x4<f32>,   // view-projection matrix
  inv_view_proj: mat4x4<f32>,   // inverse, for ray unprojection
  cam_pos:       vec3<f32>,
  time:          f32,
  resolution:    vec2<f32>,
  _pad:          vec2<f32>,
}

// Cloud uniforms (binding 1)
struct CloudUniforms {
  sun_dir:        vec3<f32>,
  sun_intensity:  f32,
  sun_color:      vec3<f32>,
  coverage:       f32,           // 0..1, controls density threshold
  cloud_base:     f32,           // world Y of cloud bottom
  cloud_top:      f32,           // world Y of cloud top
  density_scale:  f32,
  wind_offset:    vec2<f32>,     // accumulated wind UV offset
  _pad:           vec2<f32>,
}


## Key Equations

### Ray-slab intersection
  t_entry = (cloud_base - ray_origin.y) / ray_dir.y
  t_exit  = (cloud_top  - ray_origin.y) / ray_dir.y
  if ray_dir.y < 0: swap(t_entry, t_exit)
  clamp both to [0, MAX_DIST]

### Density remap
  density = sample_noise(pos)
  density = max(0, density - (1 - coverage))   // coverage threshold
  density = saturate(density * density_scale)

### Beer-Lambert transmittance
  transmittance = exp(-optical_depth * absorption_coeff)
  // optical_depth = sum of density * step_size along shadow ray

### Front-to-back alpha compositing
  color   += sample_color * sample_density * (1 - accumulated_alpha)
  alpha   += sample_density * (1 - accumulated_alpha)

### Henyey-Greenstein phase function
  g = 0.7  // anisotropy: 0 = isotropic, 1 = full forward scatter
  cos_theta = dot(ray_dir, sun_dir)
  phase = (1 - g*g) / (4*PI * pow(1 + g*g - 2*g*cos_theta, 1.5))

### ACES tone mapping
  a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14
  color = saturate((color*(a*color+b)) / (color*(c*color+d)+e))


## Noise Architecture

Shape noise texture (128³, r32float, generated once at startup):
  - Low-frequency Perlin fBm (4 octaves)  → large cloud billows
  - Worley noise (3 octaves)              → eroded, cauliflower edges
  - Combined: shape = remap(perlin, worley*0.625, 1.0)

Detail noise texture (32³, optional, phase 4+):
  - High-frequency Worley fBm (3 octaves)
  - Subtracted from shape at sample time, scaled by height gradient
  - Adds wispy detail at cloud tops


## Texture Bindings (render pass)

@group(0) @binding(0) — CameraUniforms (uniform buffer)
@group(0) @binding(1) — CloudUniforms (uniform buffer)
@group(1) @binding(0) — shape_noise    (texture_3d<f32>)
@group(1) @binding(1) — detail_noise   (texture_3d<f32>)
@group(1) @binding(2) — blue_noise     (texture_2d<f32>)
@group(1) @binding(3) — prev_frame     (texture_2d<f32>, temporal reprojection)
@group(1) @binding(4) — noise_sampler  (sampler, repeat + linear)


## Performance Targets

Resolution:    Full (1×) desktop | Half (0.5×) laptop | Quarter (0.25×) mobile
Primary steps: 64 desktop | 32 laptop (upscaled)
Shadow steps:  6 (fixed, cheap)
Temporal:      enabled by default (disable for screenshot-quality mode)
Target fps:    60 desktop | 30 integrated GPU


## Reference Material

- Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite
  Sebastien Hillaire, SIGGRAPH 2016
  https://www.ea.com/frostbite/news/physically-based-unified-volumetric-rendering-in-frostbite

- Inigo Quilez — noise functions, ray-slab intersection, SDF tricks
  https://iquilezles.org

- WebGPU Fundamentals — canonical WebGPU tutorials
  https://webgpufundamentals.org

- Christoph Peters — blue noise textures (free download)
  https://momentsingraphics.de/BlueNoise.html

- WebGPU spec
  https://gpuweb.github.io/gpuweb/


## Gotchas & Notes

- WebGPU requires HTTPS. Always use `npm run dev` (localhost) or deploy to HTTPS host.
- 3D textures: use `texture_storage_3d<r32float, write>` in compute shaders.
  Use `texture_3d<f32>` + `textureSampleLevel()` in fragment shaders.
- WGSL has no implicit type conversions. `1` is not `1.0`. Be explicit.
- Temporal reprojection breaks on fast camera movement — add a blend weight
  based on reprojection error (distance between reprojected and current UV).
- Worley noise: clamp feature point search to 3×3×3 cell neighbourhood only.
  Searching all 27 cells is expensive; skip if the nearest possible distance
  already exceeds the current minimum.
- Blue noise jitter: sample blue_noise at (frag_coord % 256) / 256.
  Multiply jitter by step_size and add to t_entry before the march loop.
- If clouds look banded: increase blue noise jitter strength first,
  then increase step count second.
- If clouds look too smooth/marshmallow: increase Worley weight in shape combine,
  or add detail noise subtraction at sample time.
