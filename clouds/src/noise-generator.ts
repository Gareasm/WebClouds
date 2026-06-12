/**
 * Compute pass: generates 3D noise textures once at startup.
 * Shape noise  — 128³ r32float  (Perlin fBm + Worley erosion)
 * Detail noise — 32³  r32float  (Worley fBm only)
 */

import noiseShader from '../shaders/noise.wgsl?raw';

export interface NoiseTextures {
  shapeNoise:  GPUTexture;   // 128³ r32float
  detailNoise: GPUTexture;   // 32³  r32float
  sampler:     GPUSampler;   // repeat + trilinear, shared by both
}

// Params struct: size(u32) + octaves(u32) + mode(u32) + pad(u32) = 16 bytes
const PARAMS_SIZE = 16;

function makeParamsBuffer(device: GPUDevice, size: number, octaves: number, mode: number): GPUBuffer {
  const buf  = device.createBuffer({ size: PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const data = new Uint32Array([size, octaves, mode, 0]);
  device.queue.writeBuffer(buf, 0, data);
  return buf;
}

function make3DTexture(device: GPUDevice, size: number): GPUTexture {
  return device.createTexture({
    size:       [size, size, size],
    dimension:  '3d',
    format:     'r32float',
    usage:      GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  });
}

function buildPipeline(device: GPUDevice): { pipeline: GPUComputePipeline; bindGroupLayout: GPUBindGroupLayout } {
  const module = device.createShaderModule({ code: noiseShader });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding:    0,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '3d' },
      },
      {
        binding:    1,
        visibility: GPUShaderStage.COMPUTE,
        buffer:     { type: 'uniform' },
      },
    ],
  });

  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    compute: { module, entryPoint: 'main' },
  });

  return { pipeline, bindGroupLayout };
}

function dispatchNoise(
  device:           GPUDevice,
  pipeline:         GPUComputePipeline,
  bindGroupLayout:  GPUBindGroupLayout,
  texture:          GPUTexture,
  size:             number,
  octaves:          number,
  mode:             number,           // 0 = shape, 1 = detail
): void {
  const paramsBuffer = makeParamsBuffer(device, size, octaves, mode);

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: texture.createView({ dimension: '3d' }) },
      { binding: 1, resource: { buffer: paramsBuffer } },
    ],
  });

  const encoder   = device.createCommandEncoder({ label: `noise-gen-${mode}` });
  const pass      = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  // Workgroup size is 4×4×4 — dispatch ceil(size/4) in each dimension
  const wg = Math.ceil(size / 4);
  pass.dispatchWorkgroups(wg, wg, wg);
  pass.end();

  device.queue.submit([encoder.finish()]);

  // Params buffer only needed for this dispatch — no need to keep it alive
  paramsBuffer.destroy();
}

/**
 * Generates both noise textures via compute shaders.
 * Returns immediately — the GPU work is queued but may not be done yet.
 * Use `device.queue.onSubmittedWorkDone()` to await completion if needed.
 */
export function createNoiseTextures(device: GPUDevice): NoiseTextures {
  const shapeNoise  = make3DTexture(device, 128);
  const detailNoise = make3DTexture(device, 32);

  const { pipeline, bindGroupLayout } = buildPipeline(device);

  // Shape: 4 Perlin octaves + Worley erosion
  dispatchNoise(device, pipeline, bindGroupLayout, shapeNoise,  128, 4, 0);
  // Detail: 3 Worley octaves
  dispatchNoise(device, pipeline, bindGroupLayout, detailNoise,  32, 3, 1);

  // r32float textures require a non-filtering sampler unless the
  // 'float32-filterable' feature is enabled. We use nearest here and
  // rely on textureLoad (integer coords) in the preview shader.
  // The cloud ray marcher will also use textureLoad for the same reason.
  const sampler = device.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    addressModeW: 'repeat',
    magFilter:    'nearest',
    minFilter:    'nearest',
  });

  return { shapeNoise, detailNoise, sampler };
}
