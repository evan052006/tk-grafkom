import { type Vec3, ZERO } from '../math/vec3';

export type { Vec3 };

export type SolverId =
  | 'DCD_MESH_BVH'
  | 'SDF_LOCAL_OPT_XPBD'
  | 'CCD_CA_TOI'
  | 'IMPLICIT_SVSDF';

export type BlockingMode = 'PUSH_PLAYER' | 'HARD_BLOCK';

export interface CapsuleCollider {
  jointIndex: number;
  a: Vec3;      // Bone segment start (world space)
  b: Vec3;      // Bone segment end (world space)
  radius: number;
}

export interface SolverInput3D {
  dt: number;
  prevCapsules: CapsuleCollider[];
  currCapsules: CapsuleCollider[];
  prevDoorAngle: number;
  currDoorAngle: number;
  doorAngularVel: number;
  blockingMode: BlockingMode;
}

/**
 * Method-specific telemetry passed to debugOverlays.ts & GLSL shaders (Section 6.3).
 */
export interface DebugPayload3D {
  // M1: Active SAH-BVH nodes & closest triangle normal
  bvhVisitedNodes?: number[];
  closestTriNormal?: Vec3;

  // M2: Deepest local-optimization points along capsule bones
  localOptPoints?: Vec3[];

  // M3: TOI contact marker & post-TOI tangential slide arrow
  toiContactPoint?: Vec3;
  tangentialSlideVec?: Vec3;

  // M4: Swept angle interval & SVSDF exit gradient for GPU raymarch overlay
  sweptThetaMin?: number;
  sweptThetaMax?: number;
  svsdfGradient?: Vec3;
}

export interface CollisionResult3D {
  collided: boolean;
  resolvedRootDelta: Vec3;
  resolvedDoorAngle: number;
  penetrationDepth: number;  // meters (measured vs ground-truth 3D SDF)
  contactNormal: Vec3;       // unit vector pushing character out
  contactPoint: Vec3 | null; // world-space contact point
  toi: number;               // [0, 1], always 1.0 for discrete methods (M1, M2)
  iterationsUsed: number;    // Gauss-Seidel / Local Opt / XPBD / CA iterations
  computeTimeUs: number;     // microseconds (filled by solver or benchmark harness)
  debugPayload: DebugPayload3D;
}

export interface ICollisionSolver3D {
  readonly id: SolverId;
  solve(input: SolverInput3D): CollisionResult3D;
}

/** Convenience factory for a clean non-colliding result. */
export function createNoCollisionResult(
  currDoorAngle: number,
  iterationsUsed = 0,
  debugPayload: DebugPayload3D = {}
): CollisionResult3D {
  return {
    collided: false,
    resolvedRootDelta: { ...ZERO },
    resolvedDoorAngle: currDoorAngle,
    penetrationDepth: 0,
    contactNormal: { ...ZERO },
    contactPoint: null,
    toi: 1.0,
    iterationsUsed,
    computeTimeUs: 0,
    debugPayload,
  };
}
