export interface GPUContext {
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
}

/**
 * Requests a GPUAdapter and GPUDevice, configures the canvas context.
 * Returns null if WebGPU is unavailable.
 */
export async function initWebGPU(canvas: HTMLCanvasElement): Promise<GPUContext | null> {
  if (!navigator.gpu) {
    console.warn('navigator.gpu is undefined — WebGPU not supported.');
    return null;
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });

  if (!adapter) {
    console.warn('No GPUAdapter found.');
    return null;
  }

  const device = await adapter.requestDevice();

  device.lost.then((info) => {
    console.error(`GPU device lost: ${info.message} (reason: ${info.reason})`);
  });

  const context = canvas.getContext('webgpu') as GPUCanvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();

  context.configure({
    device,
    format,
    alphaMode: 'opaque',
  });

  console.log(`WebGPU initialised. Adapter: ${adapter.info?.vendor ?? 'unknown'}, format: ${format}`);

  return { device, context, format };
}
