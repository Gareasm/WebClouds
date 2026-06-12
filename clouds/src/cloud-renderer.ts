/**
 * Fullscreen ray-march render pass.
 * Phase 4: unlit volumetric density.
 * Phase 5: lighting, shadows, sky.
 */

import cloudShader from '../shaders/clouds.wgsl?raw';
import { CLOUD_UNIFORMS_SIZE } from './uniforms';

export interface CloudUniforms {
  sunDir:       [number, number, number];
  sunIntensity: number;
  sunColor:     [number, number, number];
  coverage:     number;   // 0..1
  cloudBase:    number;   // world Y
  cloudTop:     number;   // world Y
  densityScale: number;
  windOffset:   [number, number];
  noiseScale:   number;   // 1/world-units — try 1/3000 (big) to 1/8000 (small)
}

export function defaultCloudUniforms(): CloudUniforms {
  return {
    sunDir:       [0.3, 0.8, 0.5],
    sunIntensity: 1.0,
    sunColor:     [1.0, 0.95, 0.85],
    coverage:     0.45,
    cloudBase:    1000.0,
    cloudTop:     3000.0,
    densityScale: 3.0,
    windOffset:   [0, 0],
    noiseScale:   1 / 5000.0,
  };
}

export function writeCloudUniforms(out: Float32Array, u: CloudUniforms): void {
  // Must match WGSL CloudUniforms struct layout (std140)
  // sun_dir (vec3) + sun_intensity (f32) = 16 bytes  → floats 0-3
  out[0]  = u.sunDir[0];  out[1]  = u.sunDir[1];  out[2]  = u.sunDir[2];
  out[3]  = u.sunIntensity;
  // sun_color (vec3) + coverage (f32)                → floats 4-7
  out[4]  = u.sunColor[0]; out[5]  = u.sunColor[1]; out[6]  = u.sunColor[2];
  out[7]  = u.coverage;
  // cloud_base + cloud_top + density_scale + pad      → floats 8-11
  out[8]  = u.cloudBase;
  out[9]  = u.cloudTop;
  out[10] = u.densityScale;
  out[11] = 0.0; // pad
  // wind_offset (vec2) + noise_scale (f32) + pad (f32) → floats 12-15
  out[12] = u.windOffset[0];
  out[13] = u.windOffset[1];
  out[14] = u.noiseScale;
  out[15] = 0.0;
}

// ── Fallback 1×1 white blue-noise texture (real one loaded in Phase 7) ──────
function createFallbackBlueNoise(device: GPUDevice): GPUTexture {
  const tex = device.createTexture({
    size:   [1, 1],
    format: 'rgba8unorm',
    usage:  GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  // Write a single white pixel (jitter = 1.0 → max offset, still valid)
  device.queue.writeTexture(
    { texture: tex },
    new Uint8Array([200, 200, 200, 255]),
    { bytesPerRow: 4 },
    [1, 1],
  );
  return tex;
}

export interface CloudRenderer {
  render(
    encoder:      GPUCommandEncoder,
    target:       GPUTextureView,
    cameraBuffer: GPUBuffer,
    cloudBuffer:  GPUBuffer,
  ): void;
  destroy(): void;
}

export function createCloudRenderer(
  device:      GPUDevice,
  format:      GPUTextureFormat,
  shapeNoise:  GPUTexture,
  detailNoise: GPUTexture,
  blueNoise?:  GPUTexture,   // optional — falls back to 1×1 white
): CloudRenderer {
  const module     = device.createShaderModule({ code: cloudShader });
  const blueNoiseTex = blueNoise ?? createFallbackBlueNoise(device);

  // ── Bind group layouts ─────────────────────────────────────────────────────
  const group0Layout = device.createBindGroupLayout({
    label: 'cloud-group0',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ],
  });

  const group1Layout = device.createBindGroupLayout({
    label: 'cloud-group1',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    ],
  });

  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] }),
    vertex:    { module, entryPoint: 'vs_main' },
    fragment:  { module, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });

  // Group 1 is static (textures don't change after init)
  const group1 = device.createBindGroup({
    layout: group1Layout,
    entries: [
      { binding: 0, resource: shapeNoise.createView({ dimension: '3d' }) },
      { binding: 1, resource: detailNoise.createView({ dimension: '3d' }) },
      { binding: 2, resource: blueNoiseTex.createView() },
    ],
  });

  // Group 0 is recreated if buffer references change
  let cachedCamBuf: GPUBuffer | null  = null;
  let cachedCldBuf: GPUBuffer | null  = null;
  let group0: GPUBindGroup;

  function ensureGroup0(cameraBuffer: GPUBuffer, cloudBuffer: GPUBuffer): void {
    if (cameraBuffer === cachedCamBuf && cloudBuffer === cachedCldBuf) return;
    group0 = device.createBindGroup({
      layout: group0Layout,
      entries: [
        { binding: 0, resource: { buffer: cameraBuffer } },
        { binding: 1, resource: { buffer: cloudBuffer } },
      ],
    });
    cachedCamBuf = cameraBuffer;
    cachedCldBuf = cloudBuffer;
  }

  const ownedBlueNoise = !blueNoise; // only destroy if we created it

  return {
    render(encoder, target, cameraBuffer, cloudBuffer) {
      ensureGroup0(cameraBuffer, cloudBuffer);

      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view:       target,
          loadOp:     'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp:    'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group0);
      pass.setBindGroup(1, group1);
      pass.draw(3);
      pass.end();
    },

    destroy() {
      if (ownedBlueNoise) blueNoiseTex.destroy();
    },
  };
}

// Re-export buffer size so main.ts can allocate it
export { CLOUD_UNIFORMS_SIZE };
