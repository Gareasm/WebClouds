// Fullscreen triangle — no vertex buffer needed.
// A single triangle with clip-space coords that covers the entire screen.
// UV (0,0) = bottom-left, (1,1) = top-right  (flipped Y so +V is up in world space)

struct VertexOut {
  @builtin(position) position : vec4<f32>,
  @location(0)       uv       : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOut {
  // Three vertices that form a triangle covering [-1,1]² clip space
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p  = pos[vi];
  var out: VertexOut;
  out.position = vec4<f32>(p, 0.0, 1.0);
  // UV: map [-1,1] → [0,1], flip Y so (0,0) is top-left in texture convention
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

// ── Camera uniform ──────────────────────────────────────────────────────────
struct CameraUniforms {
  view_proj     : mat4x4<f32>,
  inv_view_proj : mat4x4<f32>,
  cam_pos       : vec3<f32>,
  time          : f32,
  resolution    : vec2<f32>,
  _pad          : vec2<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniforms;

// ── Fragment shader — UV visualisation + ray direction debug ────────────────
@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Reconstruct ray direction via inverse view-projection
  // NDC: x in [-1,1], y in [-1,1]  (WebGPU clip space, Y-up)
  let ndc = vec4<f32>(
    in.uv.x * 2.0 - 1.0,
    1.0 - in.uv.y * 2.0,   // flip Y back to WebGPU convention
    1.0,
    1.0,
  );

  let world_h  = camera.inv_view_proj * ndc;
  let world_p  = world_h.xyz / world_h.w;
  let ray_dir  = normalize(world_p - camera.cam_pos);

  // Visualise: map ray_dir from [-1,1] → [0,1] per component
  let vis = ray_dir * 0.5 + 0.5;
  return vec4<f32>(vis, 1.0);
}
