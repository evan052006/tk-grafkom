import {
  type Vec3,
  ZERO,
  add,
  sub,
  scale,
  lerp,
  length,
  clamp,
  normalize,
  rotateY,
} from '../math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  worldToHingeLocal,
  evalCompositeDoorSdfWorld,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import {
  type ICollisionSolver3D,
  type SolverInput3D,
  type CollisionResult3D,
  createNoCollisionResult,
} from './solverInterface';

const INV_PHI = (Math.sqrt(5) - 1) * 0.5;
const ANGLE_OPT_ITERS = 5;
const LOCAL_OPT_STEPS = 5;
const INITIAL_SAMPLES = 5;
const RESOLVE_ITERS = 4;
const EPS_STATIC_ANGLE = 1e-6;

/**
 * Evaluates conservative external swept SDF (Eq. 10):
 *   g_sweep(p) = min_{theta in [thetaMin, thetaMax]} f_door(T(theta)^-1 p)
 * Uses polar-angle analytical pruning + 5-step golden-section refinement.
 */
export function evalConservativeSweptSdf(
  pWorld: Vec3,
  thetaMin: number,
  thetaMax: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): { sdf: number; thetaStar: number } {
  const span = thetaMax - thetaMin;
  if (span <= EPS_STATIC_ANGLE) {
    return {
      sdf: evalCompositeDoorSdfWorld(pWorld, thetaMin, config),
      thetaStar: thetaMin,
    };
  }

  // Right-handed +Y polar angle: theta=0 along +X, theta=+pi/2 along -Z
  const rx = pWorld.x - config.hingePos.x;
  const rz = pWorld.z - config.hingePos.z;
  const rCyl = Math.hypot(rx, rz);
  const phi = Math.atan2(-rz, rx);
  const thetaClamped = clamp(phi, thetaMin, thetaMax);

  // Narrow search window around analytical polar projection (interval pruning)
  const halfWindow =
    rCyl > 1e-4
      ? Math.min(span * 0.5, Math.atan2(config.thickness + config.handleOffsetZ, rCyl) + 0.15)
      : span * 0.5;

  let lo = Math.max(thetaMin, thetaClamped - halfWindow);
  let hi = Math.min(thetaMax, thetaClamped + halfWindow);

  let t1 = hi - INV_PHI * (hi - lo);
  let t2 = lo + INV_PHI * (hi - lo);
  let f1 = evalCompositeDoorSdfWorld(pWorld, t1, config);
  let f2 = evalCompositeDoorSdfWorld(pWorld, t2, config);

  for (let i = 0; i < ANGLE_OPT_ITERS; i++) {
    if (f1 < f2) {
      hi = t2;
      t2 = t1;
      f2 = f1;
      t1 = hi - INV_PHI * (hi - lo);
      f1 = evalCompositeDoorSdfWorld(pWorld, t1, config);
    } else {
      lo = t1;
      t1 = t2;
      f1 = f2;
      t2 = lo + INV_PHI * (hi - lo);
      f2 = evalCompositeDoorSdfWorld(pWorld, t2, config);
    }
  }

  // Check endpoints and refined midpoint to guarantee conservative minimum
  const tMid = 0.5 * (lo + hi);
  let bestTheta = tMid;
  let bestVal = evalCompositeDoorSdfWorld(pWorld, tMid, config);

  const fClamped = evalCompositeDoorSdfWorld(pWorld, thetaClamped, config);
  if (fClamped < bestVal) {
    bestVal = fClamped;
    bestTheta = thetaClamped;
  }

  const fMin = evalCompositeDoorSdfWorld(pWorld, thetaMin, config);
  if (fMin < bestVal) {
    bestVal = fMin;
    bestTheta = thetaMin;
  }

  const fMax = evalCompositeDoorSdfWorld(pWorld, thetaMax, config);
  if (fMax < bestVal) {
    bestVal = fMax;
    bestTheta = thetaMax;
  }

  return { sdf: bestVal, thetaStar: bestTheta };
}

/**
 * Evaluates full Implicit Swept Volume SDF (Eq. 11):
 *   - Outside (g_sweep >= 0): g_sweep(p)
 *   - Inside  (g_sweep <  0): -min(d_arc(p), d_caps(p), d_vert(p_y))
 */
export function evalImplicitSvsdf(
  pWorld: Vec3,
  thetaMin: number,
  thetaMax: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): { sdf: number; thetaStar: number } {
  const { sdf: gSweep, thetaStar } = evalConservativeSweptSdf(
    pWorld,
    thetaMin,
    thetaMax,
    config
  );

  // Exterior or static door: g_sweep is already exact
  if (gSweep >= 0 || thetaMax - thetaMin <= EPS_STATIC_ANGLE) {
    return { sdf: gSweep, thetaStar };
  }

  // Exact analytical interior distance to swept annular sector envelope
  const rx = pWorld.x - config.hingePos.x;
  const rz = pWorld.z - config.hingePos.z;
  const rCyl = Math.hypot(rx, rz);
  const halfT = config.thickness * 0.5;

  // 1. Distance to outer/inner cylindrical arcs of the swept sector
  const dArcOuter = Math.max(0, config.width - rCyl);
  const dArcInner = rCyl + config.hingeRadius;
  const dArc = Math.min(dArcOuter, dArcInner);

  // 2. Distance to the two end-cap boundary planes at thetaMin and thetaMax
  //    Under right-handed +Y rotation: +theta sweeps +X toward -Z,
  //    so thetaMin's outer face is at local +T/2 and thetaMax's outer face is at local -T/2.
  const pLocalMin = worldToHingeLocal(pWorld, thetaMin, config);
  const pLocalMax = worldToHingeLocal(pWorld, thetaMax, config);
  const dCapMin = Math.max(0, halfT - pLocalMin.z);
  const dCapMax = Math.max(0, pLocalMax.z + halfT);
  const dCaps = Math.min(dCapMin, dCapMax);

  // 3. Vertical distance to floor (y = 0) and top of door (y = H)
  const dVert = Math.max(0, Math.min(pWorld.y, config.height - pWorld.y));

  // Interior distance is negative; never shallower than gSweep if near handle protrusion
  const exactInterior = -Math.min(dArc, dCaps, dVert);
  return { sdf: Math.min(exactInterior, gSweep), thetaStar };
}

/** Central finite-difference gradient of SVSDF in world space (h_fd = 1e-4 m). */
export function evalSvsdfGradientWorld(
  pWorld: Vec3,
  thetaMin: number,
  thetaMax: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  hFd = 1e-4
): Vec3 {
  const inv2h = 0.5 / hFd;
  const dx =
    evalImplicitSvsdf({ x: pWorld.x + hFd, y: pWorld.y, z: pWorld.z }, thetaMin, thetaMax, config).sdf -
    evalImplicitSvsdf({ x: pWorld.x - hFd, y: pWorld.y, z: pWorld.z }, thetaMin, thetaMax, config).sdf;
  const dy =
    evalImplicitSvsdf({ x: pWorld.x, y: pWorld.y + hFd, z: pWorld.z }, thetaMin, thetaMax, config).sdf -
    evalImplicitSvsdf({ x: pWorld.x, y: pWorld.y - hFd, z: pWorld.z }, thetaMin, thetaMax, config).sdf;
  const dz =
    evalImplicitSvsdf({ x: pWorld.x, y: pWorld.y, z: pWorld.z + hFd }, thetaMin, thetaMax, config).sdf -
    evalImplicitSvsdf({ x: pWorld.x, y: pWorld.y, z: pWorld.z - hFd }, thetaMin, thetaMax, config).sdf;

  return { x: dx * inv2h, y: dy * inv2h, z: dz * inv2h };
}

/** Finds deepest point along capsule bone segment [a, b] against SVSDF. */
function findDeepestSvsdfCapsuleParam(
  a: Vec3,
  b: Vec3,
  thetaMin: number,
  thetaMax: number,
  config: DoorGeometryConfig
): { u: number; point: Vec3; sdf: number; thetaStar: number } {
  let bestIdx = 0;
  let bestU = 0;
  let bestRes = { sdf: Infinity, thetaStar: thetaMin };

  for (let i = 0; i < INITIAL_SAMPLES; i++) {
    const u = i / (INITIAL_SAMPLES - 1);
    const res = evalImplicitSvsdf(lerp(a, b, u), thetaMin, thetaMax, config);
    if (res.sdf < bestRes.sdf) {
      bestRes = res;
      bestU = u;
      bestIdx = i;
    }
  }

  const step = 1 / (INITIAL_SAMPLES - 1);
  let lo = Math.max(0, (bestIdx - 1) * step);
  let hi = Math.min(1, (bestIdx + 1) * step);

  let u1 = hi - INV_PHI * (hi - lo);
  let u2 = lo + INV_PHI * (hi - lo);
  let r1 = evalImplicitSvsdf(lerp(a, b, u1), thetaMin, thetaMax, config);
  let r2 = evalImplicitSvsdf(lerp(a, b, u2), thetaMin, thetaMax, config);

  for (let i = 0; i < LOCAL_OPT_STEPS; i++) {
    if (r1.sdf < r2.sdf) {
      hi = u2;
      u2 = u1;
      r2 = r1;
      u1 = hi - INV_PHI * (hi - lo);
      r1 = evalImplicitSvsdf(lerp(a, b, u1), thetaMin, thetaMax, config);
    } else {
      lo = u1;
      u1 = u2;
      r1 = r2;
      u2 = lo + INV_PHI * (hi - lo);
      r2 = evalImplicitSvsdf(lerp(a, b, u2), thetaMin, thetaMax, config);
    }
  }

  const midU = 0.5 * (lo + hi);
  const midRes = evalImplicitSvsdf(lerp(a, b, midU), thetaMin, thetaMax, config);
  if (midRes.sdf < bestRes.sdf) {
    bestU = midU;
    bestRes = midRes;
  }

  return {
    u: bestU,
    point: lerp(a, b, bestU),
    sdf: bestRes.sdf,
    thetaStar: bestRes.thetaStar,
  };
}

export class ImplicitSvsdfSolver implements ICollisionSolver3D {
  readonly id = 'IMPLICIT_SVSDF' as const;
  private readonly config: DoorGeometryConfig;

  constructor(config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG) {
    this.config = config;
  }

  solve(input: SolverInput3D): CollisionResult3D {
    const { prevCapsules, currCapsules, prevDoorAngle, currDoorAngle } = input;
    const count = Math.min(prevCapsules.length, currCapsules.length);
    const thetaMin = Math.min(prevDoorAngle, currDoorAngle);
    const thetaMax = Math.max(prevDoorAngle, currDoorAngle);

    if (count === 0) {
      return createNoCollisionResult(currDoorAngle, 0, {
        sweptThetaMin: thetaMin,
        sweptThetaMax: thetaMax,
      });
    }

    let totalDelta: Vec3 = { ...ZERO };
    let collided = false;
    let maxPenetration = 0;
    let bestNormal: Vec3 = { ...ZERO };
    let bestContact: Vec3 | null = null;
    let earliestToi = 1.0;
    let iterationsUsed = 0;

    // Resolve capsules against the continuous 3D Swept Volume SDF
    for (let iter = 0; iter < RESOLVE_ITERS; iter++) {
      iterationsUsed = iter + 1;
      let iterCollided = false;

      for (let i = 0; i < count; i++) {
        const cap0 = prevCapsules[i];
        const cap1 = currCapsules[i];

        // Evaluate both end-of-tick and mid-tick swept capsule positions
        // so fast sprinting capsules cannot jump over a thin static door
        let worstOpt = findDeepestSvsdfCapsuleParam(
          add(cap1.a, totalDelta),
          add(cap1.b, totalDelta),
          thetaMin,
          thetaMax,
          this.config
        );

        const moveDist = Math.hypot(cap1.a.x - cap0.a.x, cap1.a.z - cap0.a.z);
        if (moveDist > cap1.radius * 0.5) {
          const midOpt = findDeepestSvsdfCapsuleParam(
            add(lerp(cap0.a, cap1.a, 0.5), totalDelta),
            add(lerp(cap0.b, cap1.b, 0.5), totalDelta),
            thetaMin,
            thetaMax,
            this.config
          );
          if (midOpt.sdf < worstOpt.sdf) {
            worstOpt = midOpt;
          }
        }

        const pen = cap1.radius - worstOpt.sdf;
        if (pen <= 0) continue;

        let grad = normalize(
          evalSvsdfGradientWorld(worstOpt.point, thetaMin, thetaMax, this.config)
        );
        if (length(grad) <= 1e-8) {
          // Medial-axis fallback (e.g. exact symmetry plane z = 0): push back opposite motion
          const backDir = normalize(sub(cap0.a, cap1.a));
          grad =
            length(backDir) > 1e-8
              ? backDir
              : rotateY({ x: 0, y: 0, z: 1 }, worstOpt.thetaStar);
        }

        iterCollided = true;
        collided = true;

        totalDelta = add(totalDelta, scale(grad, pen));

        if (pen > maxPenetration) {
          maxPenetration = pen;
          bestNormal = grad;
          bestContact = add(worstOpt.point, scale(grad, -worstOpt.sdf));

          const span = currDoorAngle - prevDoorAngle;
          if (Math.abs(span) > EPS_STATIC_ANGLE) {
            const estToi = clamp((worstOpt.thetaStar - prevDoorAngle) / span, 0, 1);
            if (estToi < earliestToi) earliestToi = estToi;
          } else {
            earliestToi = 0.5;
          }
        }
      }

      if (!iterCollided) break;
    }

    if (!collided) {
      return createNoCollisionResult(currDoorAngle, iterationsUsed, {
        sweptThetaMin: thetaMin,
        sweptThetaMax: thetaMax,
      });
    }

    const resolvedDoorAngle =
      input.blockingMode === 'HARD_BLOCK'
        ? prevDoorAngle + earliestToi * (currDoorAngle - prevDoorAngle)
        : currDoorAngle;

    return {
      collided: true,
      resolvedRootDelta: totalDelta,
      resolvedDoorAngle,
      penetrationDepth: maxPenetration,
      contactNormal: bestNormal,
      contactPoint: bestContact,
      toi: earliestToi,
      iterationsUsed,
      computeTimeUs: 0,
      debugPayload: {
        sweptThetaMin: thetaMin,
        sweptThetaMax: thetaMax,
        svsdfGradient: bestNormal,
      },
    };
  }
}
