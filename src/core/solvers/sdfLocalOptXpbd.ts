import {
  type Vec3,
  ZERO,
  add,
  scale,
  lerp,
  length,
  normalize,
} from '../math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  evalCompositeDoorSdfWorld,
  evalCompositeDoorGradientWorld,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import {
  type ICollisionSolver3D,
  type SolverInput3D,
  type CollisionResult3D,
  createNoCollisionResult,
} from './solverInterface';

const XPBD_ITERATIONS = 4;
const LOCAL_OPT_STEPS = 5;
const INITIAL_SAMPLES = 5; // u in {0, 0.25, 0.5, 0.75, 1.0}
const INV_PHI = (Math.sqrt(5) - 1) * 0.5; // ~0.61803398875

export interface SdfXpbdOptions {
  doorConfig?: DoorGeometryConfig;
  compliance?: number; // alpha_contact >= 0 (0 = rigid contact)
  wChar?: number;      // inverse mass of character (default 1.0)
  wDoor?: number;      // inverse mass of door (0.0 for kinematic door)
}

/**
 * Finds u* in [0, 1] minimizing f_door(lerp(a, b, u)) using initial coarse
 * sampling followed by 5 steps of golden-section search (Section 4.2).
 */
export function findDeepestCapsuleParam(
  a: Vec3,
  b: Vec3,
  theta: number,
  config: DoorGeometryConfig
): { u: number; point: Vec3; sdf: number } {
  // 1. Coarse sampling to avoid single-point / midpoint bias
  let bestIdx = 0;
  let bestU = 0;
  let bestVal = Infinity;

  for (let i = 0; i < INITIAL_SAMPLES; i++) {
    const u = i / (INITIAL_SAMPLES - 1);
    const val = evalCompositeDoorSdfWorld(lerp(a, b, u), theta, config);
    if (val < bestVal) {
      bestVal = val;
      bestU = u;
      bestIdx = i;
    }
  }

  // 2. Bracket around the best sample and refine with 5 golden-section steps
  const step = 1 / (INITIAL_SAMPLES - 1);
  let lo = Math.max(0, (bestIdx - 1) * step);
  let hi = Math.min(1, (bestIdx + 1) * step);

  let u1 = hi - INV_PHI * (hi - lo);
  let u2 = lo + INV_PHI * (hi - lo);
  let f1 = evalCompositeDoorSdfWorld(lerp(a, b, u1), theta, config);
  let f2 = evalCompositeDoorSdfWorld(lerp(a, b, u2), theta, config);

  for (let iter = 0; iter < LOCAL_OPT_STEPS; iter++) {
    if (f1 < f2) {
      hi = u2;
      u2 = u1;
      f2 = f1;
      u1 = hi - INV_PHI * (hi - lo);
      f1 = evalCompositeDoorSdfWorld(lerp(a, b, u1), theta, config);
    } else {
      lo = u1;
      u1 = u2;
      f1 = f2;
      u2 = lo + INV_PHI * (hi - lo);
      f2 = evalCompositeDoorSdfWorld(lerp(a, b, u2), theta, config);
    }
  }

  const midU = 0.5 * (lo + hi);
  const midVal = evalCompositeDoorSdfWorld(lerp(a, b, midU), theta, config);
  if (midVal < bestVal) {
    bestU = midU;
    bestVal = midVal;
  }

  return {
    u: bestU,
    point: lerp(a, b, bestU),
    sdf: bestVal,
  };
}

export class SdfLocalOptXpbdSolver implements ICollisionSolver3D {
  readonly id = 'SDF_LOCAL_OPT_XPBD' as const;
  private readonly config: DoorGeometryConfig;
  private readonly compliance: number;
  private readonly wChar: number;
  private readonly wDoor: number;

  constructor(options: SdfXpbdOptions = {}) {
    this.config = options.doorConfig ?? DEFAULT_DOOR_CONFIG;
    this.compliance = options.compliance ?? 0;
    this.wChar = options.wChar ?? 1.0;
    this.wDoor = options.wDoor ?? 0.0;
  }

  solve(input: SolverInput3D): CollisionResult3D {
    const theta = input.currDoorAngle;
    const capsules = input.currCapsules;
    const dt = Math.max(input.dt, 1e-6);
    const alphaTilde = this.compliance / (dt * dt);

    // XPBD Lagrange multipliers per capsule
    const lambdas = new Float64Array(capsules.length);

    let totalDelta: Vec3 = { ...ZERO };
    let collided = false;
    let maxPenetration = 0;
    let bestNormal: Vec3 = { ...ZERO };
    let bestContact: Vec3 | null = null;
    let iterationsUsed = 0;
    const localOptPoints: Vec3[] = [];

    for (let iter = 0; iter < XPBD_ITERATIONS; iter++) {
      iterationsUsed = iter + 1;
      let iterCollided = false;

      for (let cIdx = 0; cIdx < capsules.length; cIdx++) {
        const cap = capsules[cIdx];
        const aWorld = add(cap.a, totalDelta);
        const bWorld = add(cap.b, totalDelta);

        const opt = findDeepestCapsuleParam(aWorld, bWorld, theta, this.config);
        if (iter === 0) localOptPoints.push(opt.point);

        // Unilateral constraint: C(x) = f_door(c(u*)) - r >= 0
        const C = opt.sdf - cap.radius;
        if (C >= 0) continue;

        const grad = evalCompositeDoorGradientWorld(opt.point, theta, this.config);
        const gradLen = length(grad);
        if (gradLen <= 1e-12) continue;

        const normal = normalize(grad);
        const denom = (this.wChar + this.wDoor) * (gradLen * gradLen) + alphaTilde;
        if (denom <= 1e-12) continue;

        // XPBD update (Eq. 8) with unilateral clamp (lambda >= 0)
        let dLambda = (-C - alphaTilde * lambdas[cIdx]) / denom;
        if (lambdas[cIdx] + dLambda < 0) {
          dLambda = -lambdas[cIdx];
        }
        lambdas[cIdx] += dLambda;

        if (dLambda > 0) {
          iterCollided = true;
          collided = true;

          const dx = scale(grad, this.wChar * dLambda);
          totalDelta = add(totalDelta, dx);

          const pen = -C;
          if (pen > maxPenetration) {
            maxPenetration = pen;
            bestNormal = normal;
            // Surface contact point along -normal from capsule bone
            bestContact = add(opt.point, scale(normal, -opt.sdf));
          }
        }
      }

      if (!iterCollided) break;
    }

    if (!collided) {
      return createNoCollisionResult(theta, iterationsUsed, { localOptPoints });
    }

    const resolvedDoorAngle =
      input.blockingMode === 'HARD_BLOCK' ? input.prevDoorAngle : theta;

    return {
      collided: true,
      resolvedRootDelta: totalDelta,
      resolvedDoorAngle,
      penetrationDepth: maxPenetration,
      contactNormal: bestNormal,
      contactPoint: bestContact,
      toi: 1.0,
      iterationsUsed,
      computeTimeUs: 0,
      debugPayload: { localOptPoints },
    };
  }
}
