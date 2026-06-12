import { initWebGPU } from './webgpu-init';
import { defaultCamera, computeCameraMatrices, writeCameraUniforms } from './camera';
import { createCameraUniformBuffer, createCloudUniformBuffer, CAMERA_UNIFORMS_SIZE } from './uniforms';
import { attachCameraControls } from './input';
import { createNoiseTextures } from './noise-generator';
import {
  createCloudRenderer,
  defaultCloudUniforms,
  writeCloudUniforms,
  CLOUD_UNIFORMS_SIZE,
} from './cloud-renderer';

const canvas   = document.getElementById('canvas')  as HTMLCanvasElement;
const errorDiv = document.getElementById('error')   as HTMLDivElement;

function showError(msg: string): void {
  errorDiv.textContent = msg;
  errorDiv.classList.add('visible');
}

async function main(): Promise<void> {
  // ── Canvas sizing ──────────────────────────────────────────────────────────
  function resizeCanvas(): void {
    canvas.width  = Math.floor(window.innerWidth  * devicePixelRatio);
    canvas.height = Math.floor(window.innerHeight * devicePixelRatio);
  }
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  // ── WebGPU init ────────────────────────────────────────────────────────────
  const gpu = await initWebGPU(canvas);
  if (!gpu) {
    showError('WebGPU is not supported in this browser.\nTry Chrome or Edge (stable).');
    return;
  }
  const { device, context, format } = gpu;

  // ── Camera ─────────────────────────────────────────────────────────────────
  const cam = defaultCamera(canvas.width / canvas.height);
  const controls = attachCameraControls(canvas, cam);
  const tickControls = (controls as unknown as { tick: (dt: number) => void }).tick;
  window.addEventListener('resize', () => { cam.aspectRatio = canvas.width / canvas.height; });

  // ── GPU buffers ────────────────────────────────────────────────────────────
  const cameraBuffer = createCameraUniformBuffer(device);
  const cameraData   = new Float32Array(CAMERA_UNIFORMS_SIZE / 4);

  const cloudBuffer  = createCloudUniformBuffer(device);
  const cloudData    = new Float32Array(CLOUD_UNIFORMS_SIZE / 4);
  const cloudUniforms = defaultCloudUniforms();
  writeCloudUniforms(cloudData, cloudUniforms);
  device.queue.writeBuffer(cloudBuffer, 0, cloudData);

  // ── Noise textures ─────────────────────────────────────────────────────────
  console.time('noise-gen');
  const { shapeNoise, detailNoise } = createNoiseTextures(device);
  await device.queue.onSubmittedWorkDone();
  console.timeEnd('noise-gen');

  // ── Cloud renderer ─────────────────────────────────────────────────────────
  const cloudRenderer = createCloudRenderer(device, format, shapeNoise, detailNoise);

  // ── Render loop ────────────────────────────────────────────────────────────
  let lastTime = performance.now();

  function frame(): void {
    const now = performance.now();
    const dt  = Math.min((now - lastTime) / 1000, 0.1);
    lastTime  = now;

    tickControls(dt);

    // Camera uniforms
    const matrices = computeCameraMatrices(cam);
    writeCameraUniforms(cameraData, cam, matrices, now / 1000, [canvas.width, canvas.height]);
    device.queue.writeBuffer(cameraBuffer, 0, cameraData);

    // Encode + submit
    const encoder = device.createCommandEncoder();
    cloudRenderer.render(
      encoder,
      context.getCurrentTexture().createView(),
      cameraBuffer,
      cloudBuffer,
    );
    device.queue.submit([encoder.finish()]);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);

  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      controls();
      cloudRenderer.destroy();
      shapeNoise.destroy();
      detailNoise.destroy();
    });
  }
}

main().catch((err: unknown) => {
  showError(String(err));
});
