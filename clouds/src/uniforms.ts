/**
 * GPUBuffer layout definitions for uniform structs.
 * Matches the WGSL struct layouts in the spec exactly.
 *
 * CameraUniforms  — binding 0  (2× mat4 + vec3 + f32 + vec2 + vec2 pad = 160 bytes)
 * CloudUniforms   — binding 1  (vec3 + f32 + vec3 + f32 + 3×f32 + vec2 + vec2 pad = 64 bytes)
 */

// Byte sizes
export const CAMERA_UNIFORMS_SIZE = 160; // 2 * 64 + 16 + 8 + 8
export const CLOUD_UNIFORMS_SIZE  = 64;

export function createCameraUniformBuffer(device: GPUDevice): GPUBuffer {
  return device.createBuffer({
    size: CAMERA_UNIFORMS_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}

export function createCloudUniformBuffer(device: GPUDevice): GPUBuffer {
  return device.createBuffer({
    size: CLOUD_UNIFORMS_SIZE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
}
