import {
  type Vec3,
  vec3,
  sub,
  scale,
  dot,
  length,
  clamp,
  rotateY,
} from '../math/vec3';

export interface DoorGeometryConfig {
  hingePos: Vec3;         // Default: (-0.5, 0, 0)
  width: number;          // W = 1.00 m
  height: number;         // H = 2.20 m
  thickness: number;      // T = 0.08 m
  cornerRadius: number;   // rho in {0, 0.01, 0.03} m (default 0.01)
  smoothMinK: number;     // k = 0.02 m
  handleLength: number;   // L = 0.14 m
  handleRadius: number;   // r_h = 0.02 m
  handlePosXRatio: number;// 0.88 * W
  handlePosY: number;     // 1.02 m
  handleOffsetZ: number;  // +/- 0.07 m
  hingeRadius: number;    // r_p = 0.045 m
}

export const DEFAULT_DOOR_CONFIG: Readonly<DoorGeometryConfig> = Object.freeze({
  hingePos: Object.freeze({ x: -0.5, y: 0, z: 0 }),
  width: 1.0,
  height: 2.2,
  thickness: 0.08,
  cornerRadius: 0.01,
  smoothMinK: 0.02,
  handleLength: 0.14,
  handleRadius: 0.02,
  handlePosXRatio: 0.88,
  handlePosY: 1.02,
  handleOffsetZ: 0.07,
  hingeRadius: 0.045,
});

/**
 * Exact Rounded-Box SDF (Eq. 6):
 * f_rbox(q; b, rho) = ||max(|q| - (b - rho), 0)||_2 + min(max(dx, dy, dz), 0) - rho
 */
export function sdRoundedBox(q: Vec3, halfExtents: Vec3, cornerRadius: number): number {
  const dx = Math.abs(q.x) - (halfExtents.x - cornerRadius);
  const dy = Math.abs(q.y) - (halfExtents.y - cornerRadius);
  const dz = Math.abs(q.z) - (halfExtents.z - cornerRadius);

  const ox = Math.max(dx, 0);
  const oy = Math.max(dy, 0);
  const oz = Math.max(dz, 0);

  const outside = Math.hypot(ox, oy, oz);
  const inside = Math.min(Math.max(dx, dy, dz), 0);
  return outside + inside - cornerRadius;
}

/** Exact 3D Capsule SDF for segment [a, b] with radius r. */
export function sdCapsule(p: Vec3, a: Vec3, b: Vec3, radius: number): number {
  const pa = sub(p, a);
  const ba = sub(b, a);
  const baLenSq = dot(ba, ba);
  const h = baLenSq > 1e-12 ? clamp(dot(pa, ba) / baLenSq, 0, 1) : 0;
  return length(sub(pa, scale(ba, h))) - radius;
}

/**
 * Polynomial smooth-minimum (Eq. 7):
 * s_min(a, b; k) = min(a, b) - max(k - |a - b|, 0)^2 / (4k)
 */
export function sminPoly(a: number, b: number, k: number): number {
  if (k <= 0) return Math.min(a, b);
  const h = Math.max(k - Math.abs(a - b), 0);
  return Math.min(a, b) - (h * h) / (4 * k);
}

/** Maps a world-space point into hinge-local space: Ry(-theta) * (p - h). */
export function worldToHingeLocal(
  pWorld: Vec3,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): Vec3 {
  return rotateY(sub(pWorld, config.hingePos), -theta);
}

/** Maps a world-space point into leaf-centered local space (Eq. 2). */
export function worldToLeafLocal(
  pWorld: Vec3,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): Vec3 {
  const pHinge = worldToHingeLocal(pWorld, theta, config);
  return {
    x: pHinge.x - config.width * 0.5,
    y: pHinge.y - config.height * 0.5,
    z: pHinge.z,
  };
}

/**
 * Evaluates the composite door SDF f_door(q) in hinge-local space:
 * f_door = s_min(f_leaf, min(f_h1, f_h2, f_hinge); k)
 */
export function evalCompositeDoorSdfLocal(
  pHingeLocal: Vec3,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): number {
  const halfExtents: Vec3 = {
    x: config.width * 0.5,
    y: config.height * 0.5,
    z: config.thickness * 0.5,
  };

  // 1. Door leaf (centered at (W/2, H/2, 0) in hinge-local space)
  const pLeaf: Vec3 = {
    x: pHingeLocal.x - halfExtents.x,
    y: pHingeLocal.y - halfExtents.y,
    z: pHingeLocal.z,
  };
  const fLeaf = sdRoundedBox(pLeaf, halfExtents, config.cornerRadius);

  // 2. Front & back lever handles at (0.88W, 1.02m, +/- 0.07m), extending inward along -X
  const hxEnd = config.handlePosXRatio * config.width;
  const hxStart = hxEnd - config.handleLength;
  const hy = config.handlePosY;
  const hz = config.handleOffsetZ;

  const fH1 = sdCapsule(
    pHingeLocal,
    vec3(hxStart, hy, hz),
    vec3(hxEnd, hy, hz),
    config.handleRadius
  );
  const fH2 = sdCapsule(
    pHingeLocal,
    vec3(hxStart, hy, -hz),
    vec3(hxEnd, hy, -hz),
    config.handleRadius
  );

  // 3. Cylindrical hinge post along x = 0, z = 0, y in [r_p, H - r_p]
  const fHinge = sdCapsule(
    pHingeLocal,
    vec3(0, config.hingeRadius, 0),
    vec3(0, config.height - config.hingeRadius, 0),
    config.hingeRadius
  );

  const fAttachments = Math.min(fH1, fH2, fHinge);
  return sminPoly(fLeaf, fAttachments, config.smoothMinK);
}

/** Evaluates f_door in world space for a door at angle `theta` (radians). */
export function evalCompositeDoorSdfWorld(
  pWorld: Vec3,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): number {
  return evalCompositeDoorSdfLocal(worldToHingeLocal(pWorld, theta, config), config);
}

/**
 * Central finite-difference gradient of f_door in world space (h_fd = 1e-4 m).
 */
export function evalCompositeDoorGradientWorld(
  pWorld: Vec3,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  hFd = 1e-4
): Vec3 {
  const inv2h = 0.5 / hFd;
  const dx =
    evalCompositeDoorSdfWorld({ x: pWorld.x + hFd, y: pWorld.y, z: pWorld.z }, theta, config) -
    evalCompositeDoorSdfWorld({ x: pWorld.x - hFd, y: pWorld.y, z: pWorld.z }, theta, config);
  const dy =
    evalCompositeDoorSdfWorld({ x: pWorld.x, y: pWorld.y + hFd, z: pWorld.z }, theta, config) -
    evalCompositeDoorSdfWorld({ x: pWorld.x, y: pWorld.y - hFd, z: pWorld.z }, theta, config);
  const dz =
    evalCompositeDoorSdfWorld({ x: pWorld.x, y: pWorld.y, z: pWorld.z + hFd }, theta, config) -
    evalCompositeDoorSdfWorld({ x: pWorld.x, y: pWorld.y, z: pWorld.z - hFd }, theta, config);

  return { x: dx * inv2h, y: dy * inv2h, z: dz * inv2h };
}
