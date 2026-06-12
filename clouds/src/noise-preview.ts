/**
 * Debug pass: renders a 2D horizontal slice of the 3D shape noise texture.
 * Uses textureLoad (integer coords) — no sampler required for r32float.
 * Replaced by the cloud ray marcher in Phase 4.
 */

import previewShader from '../shaders/noise-preview.wgsl?raw';

export interface NoisePreviewPass {
  render(encoder: GPUCommandEncoder, target: GPUTextureView, slice: number): void;
  destroy(): void;
}

export function createNoisePreviewPass(
  device:   GPUDevice,
  format:   GPUTextureFormat,
  noiseTex: GPUTexture,
): NoisePreviewPass {
  const module = device.createShaderModule({ code: previewShader });

  // 16-byte params buffer: slice(f32) + 3× pad
  const paramsBuffer = device.createBuffer({
    size:  16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
    ],
  });

  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    vertex:   { module, entryPoint: 'vs_main' },
    fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: paramsBuffer } },
      { binding: 1, resource: noiseTex.createView({ dimension: '3d' }) },
    ],
  });

  return {
    render(encoder, target, slice) {
      device.queue.writeBuffer(paramsBuffer, 0, new Float32Array([slice, 0, 0, 0]));

      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view:       target,
          loadOp:     'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp:    'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
    },
    destroy() {
      paramsBuffer.destroy();
    },
  };
}
