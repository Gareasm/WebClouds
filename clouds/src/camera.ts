/**
 * Camera state + matrix helpers.
 * All matrices are column-major Float32Arrays (WGSL / WebGPU convention).
 */

export interface CameraState {
  position: [number, number, number];
  fovY: number;        // radians
  aspectRatio: number;
  yaw: number;         // radians, horizontal look
  pitch: number;       // radians, vertical look
}

export function defaultCamera(aspect: number): CameraState {
  return {
    position: [0, 1500, 0],
    fovY: Math.PI / 3,   // 60°
    aspectRatio: aspect,
    yaw: 0,
    pitch: -Math.PI / 4, // look diagonally down into cloud layer
  };
}

// ── Matrix helpers (column-major, index = col*4 + row) ─────────────────────

function mat4Identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[k * 4 + row] * b[col * 4 + k];
      out[col * 4 + row] = sum;
    }
  }
  return out;
}

/** Perspective projection (reversed-Z would be better but standard is fine for Phase 2) */
function mat4Perspective(fovY: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovY / 2);
  const m = new Float32Array(16);
  m[0]  = f / aspect;
  m[5]  = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

/** View matrix from position + yaw + pitch (FPS-style, no roll) */
function mat4View(pos: [number, number, number], yaw: number, pitch: number): Float32Array {
  const cy = Math.cos(yaw),   sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);

  // Forward vector (into screen)
  const fx = sy * cp;
  const fy = sp;
  const fz = -cy * cp;

  // Right vector
  const rx = cy;
  const ry = 0;
  const rz = sy;

  // Up = right × forward
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  const [px, py, pz] = pos;

  // Column-major view matrix
  const m = new Float32Array(16);
  m[0]  = rx;  m[4]  = ry;  m[8]  = rz;  m[12] = -(rx * px + ry * py + rz * pz);
  m[1]  = ux;  m[5]  = uy;  m[9]  = uz;  m[13] = -(ux * px + uy * py + uz * pz);
  m[2]  = -fx; m[6]  = -fy; m[10] = -fz; m[14] = -(-fx * px + -fy * py + -fz * pz);
  m[3]  = 0;   m[7]  = 0;   m[11] = 0;   m[15] = 1;
  return m;
}

function mat4Inverse(m: Float32Array): Float32Array {
  // Full 4×4 inverse via cofactor expansion
  const inv = new Float32Array(16);
  inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
  inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
  inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
  inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
  inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
  inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
  inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
  inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
  inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
  inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];
  inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
  inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
  inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

  const det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
  if (Math.abs(det) < 1e-10) return mat4Identity();
  const invDet = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= invDet;
  return inv;
}

// ── Public API ──────────────────────────────────────────────────────────────

export interface CameraMatrices {
  viewProj:    Float32Array;
  invViewProj: Float32Array;
}

export function computeCameraMatrices(cam: CameraState): CameraMatrices {
  const view    = mat4View(cam.position, cam.yaw, cam.pitch);
  const proj    = mat4Perspective(cam.fovY, cam.aspectRatio, 1.0, 200000.0);
  const viewProj    = mat4Mul(proj, view);
  const invViewProj = mat4Inverse(viewProj);
  return { viewProj, invViewProj };
}

/**
 * Writes CameraUniforms into a mapped Float32Array (160 bytes).
 * Layout must match the WGSL struct exactly (std140 / WebGPU alignment).
 */
export function writeCameraUniforms(
  out: Float32Array,
  cam: CameraState,
  matrices: CameraMatrices,
  time: number,
  resolution: [number, number],
): void {
  // view_proj      : offset 0,  16 floats
  out.set(matrices.viewProj, 0);
  // inv_view_proj  : offset 16, 16 floats
  out.set(matrices.invViewProj, 16);
  // cam_pos        : offset 32, 3 floats
  out[32] = cam.position[0];
  out[33] = cam.position[1];
  out[34] = cam.position[2];
  // time           : offset 35
  out[35] = time;
  // resolution     : offset 36, 2 floats
  out[36] = resolution[0];
  out[37] = resolution[1];
  // _pad           : offset 38-39 (left as zero)
}
