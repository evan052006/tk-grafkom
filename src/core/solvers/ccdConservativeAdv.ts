import {
  type Vec3,
  ZERO,
  add,
  sub,
  scale,
  dot,
  lerp,
  length,
  distance,
  normalize,
  doorTangentialVelocity,
} from '../math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  evalCompositeDoorGradientWorld,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import { findDeepestCapsuleParam } from './sdfLocalOptXpbd';
import {
  type ICollisionSolver3D,
  type SolverInput3D,
  type CollisionResult3D,
  type CapsuleCollider,
  createNoCollisionResult,
} from './solverInterface';

const MAX_CA_ITERATIONS = 32;
const EPS_TOI = 1e-4;
const GRAZING_DELTA_S = 1e-4;
const GRAZING_STREAK_LIMIT = 3;
const GRAZING_WINDOW = 0.05;
const SLIDE_VERIFY_ITERS = 3;
const INITIAL_DEPEN_ITERS = 4;

export class CcdConservativeAdvSolver implements ICollisionSolver3D {
  readonly id = 'CCD_CA_TOI' as const;
  private readonly config: DoorGeometryConfig;
  private readonly rDoor: number;
  private readonly rMax: number;

  constructor(config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG) {
    this.config = config;
    this.rDoor = Math.hypot(config.width, config.thickness * 0.5);
    this.rMax = this.rDoor + config.handleRadius + config.handleOffsetZ;
  }

  /**
   * Broad-phase swept annular sector rejection (Section 4.3.1).
   * Checks vertical Y overlap and radial XZ distance from hinge against R_max.
   */
  private passesBroadPhase(
    prevCap: CapsuleCollider,
    currCap: CapsuleCollider
  ): boolean {
    const r = currCap.radius;
    const minY = Math.min(prevCap.a.y, prevCap.b.y, currCap.a.y, currCap.b.y) - r;
    const maxY = Math.max(prevCap.a.y, prevCap.b.y, currCap.a.y, currCap.b.y) + r;
    if (maxY < 0 || minY > this.config.height) return false;

    const hx = this.config.hingePos.x;
    const hz = this.config.hingePos.z;
    const maxReach = this.rMax + r;

    // Conservative check: minimum XZ distance of any swept endpoint to hinge
    const d0a = Math.hypot(prevCap.a.x - hx, prevCap.a.z - hz);
    const d0b = Math.hypot(prevCap.b.x - hx, prevCap.b.z - hz);
    const d1a = Math.hypot(currCap.a.x - hx, currCap.a.z - hz);
    const d1b = Math.hypot(currCap.b.x - hx, currCap.b.z - hz);

    // Also account for chord passing closer to hinge than endpoints
    const travel = Math.max(
      distance(prevCap.a, currCap.a),
      distance(prevCap.b, currCap.b)
    );
    const minEndpointDist = Math.min(d0a, d0b, d1a, d1b);
    return minEndpointDist - travel <= maxReach;
  }

  /** Evaluates separation distance d_sep(s) = min_u f_door(c(s, u), theta(s)) - r. */
  private evalSeparation(
    prevCap: CapsuleCollider,
    currCap: CapsuleCollider,
    offset: Vec3,
    theta0: number,
    theta1: number,
    s: number
  ): { dSep: number; point: Vec3; theta: number } {
    const a = add(lerp(prevCap.a, currCap.a, s), offset);
    const b = add(lerp(prevCap.b, currCap.b, s), offset);
    const theta = theta0 + (theta1 - theta0) * s;
    const opt = findDeepestCapsuleParam(a, b, theta, this.config);
    return { dSep: opt.sdf - currCap.radius, point: opt.point, theta };
  }

  solve(input: SolverInput3D): CollisionResult3D {
    const { prevCapsules, currCapsules, prevDoorAngle, currDoorAngle, dt } = input;
    const count = Math.min(prevCapsules.length, currCapsules.length);
    if (count === 0) return createNoCollisionResult(currDoorAngle);

    let initialDepenDelta: Vec3 = { ...ZERO };
    let hadInitialOverlap = false;
    let initialMaxPen = 0;
    let totalIterations = 0;

    // 1. Initial-Overlap Depenetration Stage at s = 0 (Section 4.3.2)
    for (let iter = 0; iter < INITIAL_DEPEN_ITERS; iter++) {
      let iterOverlap = false;
      for (let i = 0; i < count; i++) {
        const cap0 = prevCapsules[i];
        const a0 = add(cap0.a, initialDepenDelta);
        const b0 = add(cap0.b, initialDepenDelta);
        const opt = findDeepestCapsuleParam(a0, b0, prevDoorAngle, this.config);
        const dSep0 = opt.sdf - cap0.radius;

        if (dSep0 < 0) {
          iterOverlap = true;
          hadInitialOverlap = true;
          const pen = -dSep0;
          if (pen > initialMaxPen) initialMaxPen = pen;

          const grad = normalize(
            evalCompositeDoorGradientWorld(opt.point, prevDoorAngle, this.config)
          );
          if (length(grad) > 1e-8) {
            initialDepenDelta = add(initialDepenDelta, scale(grad, pen + EPS_TOI));
          }
        }
      }
      if (!iterOverlap) break;
    }

    // 2. Conservative Advancement + Grazing Fallback per capsule (Section 4.3.3)
    const dThetaAbs = Math.abs(currDoorAngle - prevDoorAngle);
    let earliestToi = 1.0;
    let hitFound = false;
    let hitNormal: Vec3 = { ...ZERO };
    let hitPoint: Vec3 | null = null;
    let hitCapsuleIdx = -1;

    for (let i = 0; i < count; i++) {
      const prevCap = prevCapsules[i];
      const currCap = currCapsules[i];
      if (!this.passesBroadPhase(prevCap, currCap)) continue;

      const vMax =
        Math.max(distance(prevCap.a, currCap.a), distance(prevCap.b, currCap.b)) +
        dThetaAbs * this.rMax;

      if (vMax <= 1e-12) {
        // Static capsule & static door: check once at s = 1
        const eval1 = this.evalSeparation(
          prevCap,
          currCap,
          initialDepenDelta,
          prevDoorAngle,
          currDoorAngle,
          1.0
        );
        if (eval1.dSep <= EPS_TOI && 1.0 <= earliestToi) {
          hitFound = true;
          earliestToi = 0.0;
          hitCapsuleIdx = i;
          hitNormal = normalize(
            evalCompositeDoorGradientWorld(eval1.point, eval1.theta, this.config)
          );
          hitPoint = add(eval1.point, scale(hitNormal, -(eval1.dSep + currCap.radius)));
        }
        continue;
      }

      let s = 0.0;
      let grazingStreak = 0;

      for (let k = 0; k < MAX_CA_ITERATIONS; k++) {
        totalIterations++;
        const ev = this.evalSeparation(
          prevCap,
          currCap,
          initialDepenDelta,
          prevDoorAngle,
          currDoorAngle,
          s
        );

        if (ev.dSep <= EPS_TOI) {
          if (s < earliestToi) {
            earliestToi = s;
            hitFound = true;
            hitCapsuleIdx = i;
            hitNormal = normalize(
              evalCompositeDoorGradientWorld(ev.point, ev.theta, this.config)
            );
            hitPoint = add(ev.point, scale(hitNormal, -(ev.dSep + currCap.radius)));
          }
          break;
        }

        const ds = ev.dSep / vMax;
        if (ds < GRAZING_DELTA_S) {
          grazingStreak++;
        } else {
          grazingStreak = 0;
        }

        // Grazing fallback: bracketed bisection on [s, min(1, s + 0.05)]
        if (grazingStreak >= GRAZING_STREAK_LIMIT) {
          let lo = s;
          let hi = Math.min(1.0, s + GRAZING_WINDOW);
          const evHi = this.evalSeparation(
            prevCap,
            currCap,
            initialDepenDelta,
            prevDoorAngle,
            currDoorAngle,
            hi
          );

          if (evHi.dSep <= EPS_TOI) {
            for (let b = 0; b < 8; b++) {
              totalIterations++;
              const mid = 0.5 * (lo + hi);
              const evMid = this.evalSeparation(
                prevCap,
                currCap,
                initialDepenDelta,
                prevDoorAngle,
                currDoorAngle,
                mid
              );
              if (evMid.dSep <= EPS_TOI) {
                hi = mid;
              } else {
                lo = mid;
              }
            }
            const evHit = this.evalSeparation(
              prevCap,
              currCap,
              initialDepenDelta,
              prevDoorAngle,
              currDoorAngle,
              hi
            );
            if (hi < earliestToi) {
              earliestToi = hi;
              hitFound = true;
              hitCapsuleIdx = i;
              hitNormal = normalize(
                evalCompositeDoorGradientWorld(evHit.point, evHit.theta, this.config)
              );
              hitPoint = add(evHit.point, scale(hitNormal, -(evHit.dSep + currCap.radius)));
            }
            break;
          } else {
            // No collision inside the grazing window; jump past it
            s = hi;
            grazingStreak = 0;
            if (s >= 1.0) break;
            continue;
          }
        }

        s += ds;
        if (s >= 1.0) break;
      }
    }

    if (!hitFound && !hadInitialOverlap) {
      return createNoCollisionResult(currDoorAngle, totalIterations);
    }

    const toi = hitFound ? earliestToi : 0.0;
    const resolvedDoorAngle =
      input.blockingMode === 'HARD_BLOCK'
        ? prevDoorAngle + toi * (currDoorAngle - prevDoorAngle)
        : currDoorAngle;

    // 3. Post-TOI Tangential Slide + Door Velocity Push (Section 4.3.4)
    const refIdx = hitCapsuleIdx >= 0 ? hitCapsuleIdx : 0;
    const disp = sub(currCapsules[refIdx].a, prevCapsules[refIdx].a);
    const remDisp = scale(disp, 1.0 - toi);

    // Project remaining displacement onto contact tangent plane
    const inwardDot = dot(remDisp, hitNormal);
    const tangentialSlide =
      inwardDot < 0 ? sub(remDisp, scale(hitNormal, inwardDot)) : remDisp;

    // Door tangential velocity push over remaining tick duration
    let doorPush: Vec3 = { ...ZERO };
    if (input.blockingMode === 'PUSH_PLAYER' && hitPoint !== null) {
      const rc = sub(hitPoint, this.config.hingePos);
      const vDoor = doorTangentialVelocity(input.doorAngularVel, rc);
      const pushSpeed = dot(vDoor, hitNormal);
      if (pushSpeed > 0) {
        doorPush = scale(hitNormal, pushSpeed * (1.0 - toi) * dt);
      }
    }

    // Target offset relative to currCapsules (since currCapsules already includes `disp`)
    let resolvedRootDelta = add(
      initialDepenDelta,
      add(scale(disp, toi - 1.0), add(tangentialSlide, doorPush))
    );

    // 4. Slide-and-Verify (3 iterations) to guarantee zero end-of-tick penetration
    let maxPen = initialMaxPen;
    for (let v = 0; v < SLIDE_VERIFY_ITERS; v++) {
      let anyPen = false;
      for (let i = 0; i < count; i++) {
        const cap = currCapsules[i];
        const aEnd = add(cap.a, resolvedRootDelta);
        const bEnd = add(cap.b, resolvedRootDelta);
        const opt = findDeepestCapsuleParam(aEnd, bEnd, resolvedDoorAngle, this.config);
        const dSepEnd = opt.sdf - cap.radius;

        if (dSepEnd < 0) {
          anyPen = true;
          const pen = -dSepEnd;
          if (pen > maxPen) maxPen = pen;

          const grad = normalize(
            evalCompositeDoorGradientWorld(opt.point, resolvedDoorAngle, this.config)
          );
          if (length(grad) > 1e-8) {
            resolvedRootDelta = add(resolvedRootDelta, scale(grad, pen + EPS_TOI));
            if (length(hitNormal) <= 1e-8) hitNormal = grad;
            if (hitPoint === null) {
              hitPoint = add(opt.point, scale(grad, -opt.sdf));
            }
          }
        }
      }
      if (!anyPen) break;
    }

    return {
      collided: true,
      resolvedRootDelta,
      resolvedDoorAngle,
      penetrationDepth: maxPen,
      contactNormal: hitNormal,
      contactPoint: hitPoint,
      toi,
      iterationsUsed: totalIterations,
      computeTimeUs: 0,
      debugPayload: {
        toiContactPoint: hitPoint ?? undefined,
        tangentialSlideVec: tangentialSlide,
      },
    };
  }
}
