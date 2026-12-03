export type Vec3 = [number, number, number];
export type Mat4 = Float32Array; // 16 floats, column-major

export function vec3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vec3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vec3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function vec3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vec3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len > 1e-12) return [v[0] / len, v[1] / len, v[2] / len];
  return [0, 1, 0];
}

// Right-handed WebGPU perspective matrix (NDC depth z in [0, 1])
export function mat4PerspectiveWebGPU(
  out: Mat4,
  fovYRad: number,
  aspect: number,
  near: number,
  far: number
): Mat4 {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

export function mat4LookAt(out: Mat4, eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const zAxis = vec3Normalize(vec3Sub(eye, target));
  const xAxis = vec3Normalize(vec3Cross(up, zAxis));
  const yAxis = vec3Cross(zAxis, xAxis);

  out[0] = xAxis[0];
  out[1] = yAxis[0];
  out[2] = zAxis[0];
  out[3] = 0;

  out[4] = xAxis[1];
  out[5] = yAxis[1];
  out[6] = zAxis[1];
  out[7] = 0;

  out[8] = xAxis[2];
  out[9] = yAxis[2];
  out[10] = zAxis[2];
  out[11] = 0;

  out[12] = -vec3Dot(xAxis, eye);
  out[13] = -vec3Dot(yAxis, eye);
  out[14] = -vec3Dot(zAxis, eye);
  out[15] = 1;
  return out;
}

export function mat4Multiply(out: Mat4, a: Mat4, b: Mat4): Mat4 {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[col * 4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[col * 4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[col * 4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
  return out;
}

// Extract 6 normalized inward-facing frustum planes from column-major WebGPU VP matrix (z in [0, 1])
// outPlanes has length 24 floats (6 x vec4)
export function extractFrustumPlanesWebGPU(outPlanes: Float32Array, m: Mat4): void {
  const setPlane = (idx: number, a: number, b: number, c: number, d: number) => {
    const len = Math.hypot(a, b, c);
    const inv = len > 1e-12 ? 1.0 / len : 1.0;
    outPlanes[idx * 4 + 0] = a * inv;
    outPlanes[idx * 4 + 1] = b * inv;
    outPlanes[idx * 4 + 2] = c * inv;
    outPlanes[idx * 4 + 3] = d * inv;
  };

  // Row i = (m[i], m[i+4], m[i+8], m[i+12])
  // Left:   row3 + row0 >= 0
  setPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);
  // Right:  row3 - row0 >= 0
  setPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);
  // Bottom: row3 + row1 >= 0
  setPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);
  // Top:    row3 - row1 >= 0
  setPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);
  // Near:   row2 >= 0 (WebGPU NDC z >= 0)
  setPlane(4, m[2], m[6], m[10], m[14]);
  // Far:    row3 - row2 >= 0 (WebGPU NDC z <= w)
  setPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
}

export interface CameraPose {
  distance: number;
  azimuth: number;
  elevation: number;
  target: Vec3;
  fovYDeg?: number;
}

export class OrbitCamera {
  distance = 7.4;
  azimuth = 0.72;
  elevation = 0.36;
  target: Vec3 = [0, 0.45, 0];
  fovYDeg = 48;
  near = 0.05;
  far = 160.0;

  // Smooth inertia targets
  private targetDistance = 7.4;
  private targetAzimuth = 0.72;
  private targetElevation = 0.36;
  private targetCenter: Vec3 = [0, 0.45, 0];

  readonly viewMatrix = new Float32Array(16);
  readonly projMatrix = new Float32Array(16);
  readonly viewProjMatrix = new Float32Array(16);
  readonly frustumPlanes = new Float32Array(24);
  readonly eyePos: Vec3 = [0, 0, 8];

  setPoseImmediate(pose: CameraPose): void {
    this.distance = this.targetDistance = pose.distance;
    this.azimuth = this.targetAzimuth = pose.azimuth;
    this.elevation = this.targetElevation = Math.max(-1.48, Math.min(1.48, pose.elevation));
    this.target = [pose.target[0], pose.target[1], pose.target[2]];
    this.targetCenter = [pose.target[0], pose.target[1], pose.target[2]];
    if (pose.fovYDeg !== undefined) this.fovYDeg = pose.fovYDeg;
  }

  animateToPose(pose: CameraPose): void {
    this.targetDistance = pose.distance;
    this.targetAzimuth = pose.azimuth;
    this.targetElevation = Math.max(-1.48, Math.min(1.48, pose.elevation));
    this.targetCenter = [pose.target[0], pose.target[1], pose.target[2]];
    if (pose.fovYDeg !== undefined) this.fovYDeg = pose.fovYDeg;
  }

  orbitDelta(dAzimuth: number, dElevation: number): void {
    this.targetAzimuth += dAzimuth;
    this.targetElevation = Math.max(-1.48, Math.min(1.48, this.targetElevation + dElevation));
  }

  zoomFactor(factor: number): void {
    this.targetDistance = Math.max(0.55, Math.min(35.0, this.targetDistance * factor));
  }

  panDelta(dx: number, dy: number): void {
    const scale = this.distance * 0.0014;
    const right: Vec3 = [Math.cos(this.azimuth), 0, -Math.sin(this.azimuth)];
    const cosEl = Math.cos(this.elevation);
    const sinEl = Math.sin(this.elevation);
    const camUp: Vec3 = [
      -Math.sin(this.azimuth) * sinEl,
      cosEl,
      -Math.cos(this.azimuth) * sinEl,
    ];
    this.targetCenter[0] += (-right[0] * dx + camUp[0] * dy) * scale;
    this.targetCenter[1] += (-right[1] * dx + camUp[1] * dy) * scale;
    this.targetCenter[2] += (-right[2] * dx + camUp[2] * dy) * scale;
  }

  update(dtSec: number, aspect: number, snap = false): boolean {
    const alpha = snap ? 1.0 : 1.0 - Math.exp(-Math.min(dtSec, 0.1) * 14.0);
    const prevDist = this.distance;
    const prevAz = this.azimuth;
    const prevEl = this.elevation;
    const prevTx = this.target[0], prevTy = this.target[1], prevTz = this.target[2];

    this.distance += (this.targetDistance - this.distance) * alpha;
    this.azimuth += (this.targetAzimuth - this.azimuth) * alpha;
    this.elevation += (this.targetElevation - this.elevation) * alpha;
    this.target[0] += (this.targetCenter[0] - this.target[0]) * alpha;
    this.target[1] += (this.targetCenter[1] - this.target[1]) * alpha;
    this.target[2] += (this.targetCenter[2] - this.target[2]) * alpha;

    const cosEl = Math.cos(this.elevation);
    this.eyePos[0] = this.target[0] + this.distance * cosEl * Math.sin(this.azimuth);
    this.eyePos[1] = this.target[1] + this.distance * Math.sin(this.elevation);
    this.eyePos[2] = this.target[2] + this.distance * cosEl * Math.cos(this.azimuth);

    const fovRad = (this.fovYDeg * Math.PI) / 180.0;
    mat4LookAt(this.viewMatrix, this.eyePos, this.target, [0, 1, 0]);
    mat4PerspectiveWebGPU(this.projMatrix, fovRad, Math.max(aspect, 0.1), this.near, this.far);
    mat4Multiply(this.viewProjMatrix, this.projMatrix, this.viewMatrix);
    extractFrustumPlanesWebGPU(this.frustumPlanes, this.viewProjMatrix);

    const moved =
      Math.abs(this.distance - prevDist) > 1e-5 ||
      Math.abs(this.azimuth - prevAz) > 1e-5 ||
      Math.abs(this.elevation - prevEl) > 1e-5 ||
      Math.abs(this.target[0] - prevTx) > 1e-5 ||
      Math.abs(this.target[1] - prevTy) > 1e-5 ||
      Math.abs(this.target[2] - prevTz) > 1e-5;
    return moved;
  }

  getProjScale(viewportHeight: number): number {
    const fovRad = (this.fovYDeg * Math.PI) / 180.0;
    return viewportHeight / (2.0 * Math.tan(fovRad * 0.5));
  }

  getPose(): CameraPose {
    return {
      distance: this.distance,
      azimuth: this.azimuth,
      elevation: this.elevation,
      target: [this.target[0], this.target[1], this.target[2]],
      fovYDeg: this.fovYDeg,
    };
  }
}
