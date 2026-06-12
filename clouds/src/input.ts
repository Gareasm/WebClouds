/**
 * Simple mouse-drag orbit + WASD fly camera controller.
 * Updates a CameraState in place each frame.
 */

import type { CameraState } from './camera';

interface InputState {
  dragging: boolean;
  lastX: number;
  lastY: number;
  keys: Set<string>;
}

export function attachCameraControls(
  canvas: HTMLCanvasElement,
  cam: CameraState,
): () => void {
  const s: InputState = { dragging: false, lastX: 0, lastY: 0, keys: new Set() };

  const onMouseDown = (e: MouseEvent) => {
    if (e.button === 0) { s.dragging = true; s.lastX = e.clientX; s.lastY = e.clientY; }
  };
  const onMouseUp   = () => { s.dragging = false; };
  const onMouseMove = (e: MouseEvent) => {
    if (!s.dragging) return;
    const dx = e.clientX - s.lastX;
    const dy = e.clientY - s.lastY;
    s.lastX = e.clientX;
    s.lastY = e.clientY;
    cam.yaw   += dx * 0.004;
    cam.pitch  = Math.max(-Math.PI / 2 + 0.05, Math.min(Math.PI / 2 - 0.05, cam.pitch - dy * 0.004));
  };
  const onWheel = (e: WheelEvent) => {
    // Zoom by moving along the look vector
    const speed = 20;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch);
    const fwd: [number, number, number] = [sy * cp, Math.sin(cam.pitch), -cy * cp];
    const delta = -e.deltaY * speed;
    cam.position[0] += fwd[0] * delta;
    cam.position[1] += fwd[1] * delta;
    cam.position[2] += fwd[2] * delta;
  };
  const onKeyDown = (e: KeyboardEvent) => s.keys.add(e.code);
  const onKeyUp   = (e: KeyboardEvent) => s.keys.delete(e.code);

  canvas.addEventListener('mousedown', onMouseDown);
  window.addEventListener('mouseup',   onMouseUp);
  window.addEventListener('mousemove', onMouseMove);
  canvas.addEventListener('wheel',     onWheel, { passive: true });
  window.addEventListener('keydown',   onKeyDown);
  window.addEventListener('keyup',     onKeyUp);

  // Called each frame to apply WASD movement
  function _tick(dt: number): void {
    const moveSpeed = 2500 * dt; // units / sec
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch);
    const fwd:   [number, number, number] = [sy * cp, Math.sin(cam.pitch), -cy * cp];
    const right: [number, number, number] = [cy,      0,                    sy];

    if (s.keys.has('KeyW') || s.keys.has('ArrowUp')) {
      cam.position[0] += fwd[0] * moveSpeed;
      cam.position[1] += fwd[1] * moveSpeed;
      cam.position[2] += fwd[2] * moveSpeed;
    }
    if (s.keys.has('KeyS') || s.keys.has('ArrowDown')) {
      cam.position[0] -= fwd[0] * moveSpeed;
      cam.position[1] -= fwd[1] * moveSpeed;
      cam.position[2] -= fwd[2] * moveSpeed;
    }
    if (s.keys.has('KeyA') || s.keys.has('ArrowLeft')) {
      cam.position[0] -= right[0] * moveSpeed;
      cam.position[2] -= right[2] * moveSpeed;
    }
    if (s.keys.has('KeyD') || s.keys.has('ArrowRight')) {
      cam.position[0] += right[0] * moveSpeed;
      cam.position[2] += right[2] * moveSpeed;
    }
    if (s.keys.has('KeyE')) cam.position[1] += moveSpeed;
    if (s.keys.has('KeyQ')) cam.position[1] -= moveSpeed;
  }

  // Expose tick via a property on the returned cleanup fn
  (cleanup as unknown as { tick: (dt: number) => void }).tick = _tick;

  function cleanup(): void {
    canvas.removeEventListener('mousedown', onMouseDown);
    window.removeEventListener('mouseup',   onMouseUp);
    window.removeEventListener('mousemove', onMouseMove);
    canvas.removeEventListener('wheel',     onWheel);
    window.removeEventListener('keydown',   onKeyDown);
    window.removeEventListener('keyup',     onKeyUp);
  }

  return cleanup;
}
