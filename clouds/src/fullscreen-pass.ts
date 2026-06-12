/**
 * Fullscreen quad render pass using a hardcoded triangle vertex shader.
 * Phase 2: UV / ray-direction visualisation.
 * Phase 4+: replace fs_main with the cloud ray marcher.
 */

import shaderSource from '../shaders/fullscreen.wgsl?raw';

export interface FullscreenPass {
  render(
    encoder: GPUCommandEncoder,
    target: GPUTextureView,
    cameraBuffer: GPUBuffer,
  ): void;
  destroy(): void;
}

export function createFullscreenPass(
  device: GPUDevice,
  format: GPUTextureFormat,
): FullscreenPass {
  // ── Shader module ──────────────────────────────────────────────────────────
  const shaderModule = device.createShaderModule({ code: shaderSource });

  // ── Bind group layout: @group(0) @binding(0) = CameraUniforms ─────────────
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX,
        buffer: { type: 'uniform' },
      },
    ],
  });

  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [bindGroupLayout],
  });

  // ── Render pipeline ────────────────────────────────────────────────────────
  const pipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: {
      module: shaderModule,
      entryPoint: 'vs_main',
    },
    fragment: {
      module: shaderModule,
      entryPoint: 'fs_main',
      targets: [{ format }],
    },
    primitive: {
      topology: 'triangle-list',
      cullMode: 'none',
    },
  });

  // ── Helper to (re)create bind group when buffer changes ───────────────────
  function makeBindGroup(cameraBuffer: GPUBuffer): GPUBindGroup {
    return device.createBindGroup({
      layout: bindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
    });
  }

  let lastBuffer: GPUBuffer | null = null;
  let bindGroup!: GPUBindGroup;

  return {
    render(encoder, target, cameraBuffer) {
      // Recreate bind group only if the buffer reference changes
      if (cameraBuffer !== lastBuffer) {
        bindGroup  = makeBindGroup(cameraBuffer);
        lastBuffer = cameraBuffer;
      }

      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: target,
            loadOp: 'clear',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            storeOp: 'store',
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3); // fullscreen triangle
      pass.end();
    },

    destroy() {
      // GPUPipeline / GPUShaderModule are GC'd; nothing explicit needed yet
    },
  };
}
