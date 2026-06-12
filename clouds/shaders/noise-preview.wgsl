// Debug: samples a 2D slice of the 3D shape noise texture using textureLoad.
// r32float textures don't support filtering without a feature flag,
// so we compute integer texel coords manually instead of using a sampler.

struct VertexOut {
  @builtin(position) position : vec4<f32>,
  @location(0)       uv       : vec2<f32>,
};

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

struct PreviewParams {
  slice : f32,   // normalised Z slice [0, 1]
  _pad0 : f32,
  _pad1 : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params  : PreviewParams;
@group(0) @binding(1) var noiseTex         : texture_3d<f32>;

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let size  = vec3<i32>(textureDimensions(noiseTex));
  let ix    = i32(in.uv.x * f32(size.x));
  let iy    = i32(in.uv.y * f32(size.y));
  let iz    = i32(params.slice * f32(size.z));
  let coord = vec3<i32>(
    clamp(ix, 0, size.x - 1),
    clamp(iy, 0, size.y - 1),
    clamp(iz, 0, size.z - 1),
  );
  let v = textureLoad(noiseTex, coord, 0).r;
  return vec4<f32>(v, v, v, 1.0);
}
