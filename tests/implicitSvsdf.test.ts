import { describe, expect, test } from 'vitest';
import { vec3, add, length } from '../src/core/math/vec3';
import {
  evalImplicitSvsdf,
  evalSvsdfGradientWorld,
  ImplicitSvsdfSolver,
} from '../src/core/solvers/implicitSvsdf';
import type { CapsuleCollider, SolverInput3D } from '../src/core/solvers/solverInterface';

function makeTorsoCapsule(x: number, z: number, y0 = 0.5, y1 = 1.4, radius = 0.28): CapsuleCollider {
  return {
    jointIndex: 0,
    a: vec3(x, y0, z),
    b: vec3(x, y1, z),
    radius,
  };
}

describe('ImplicitSvsdfSolver (M4: Implicit Swept Volume SDF)', () => {
  const solver = new ImplicitSvsdfSolver();

  test('Phase 1 Verification: SVSDF accuracy at exterior, edge/corner, and exact interior + smooth gradient', () => {
    const th0 = 0;
    const th1 = Math.PI / 2;

    // 1. Exterior along mid-sweep (rCyl = 1.5 m, W = 1.0 m -> dist ~ 0.5 m)
    const pExt = vec3(-0.5 + 1.5 * Math.SQRT1_2, 1.5, -1.5 * Math.SQRT1_2);
    const extRes = evalImplicitSvsdf(pExt, th0, th1);
    expect(extRes.sdf).toBeCloseTo(0.5, 2);
    expect(extRes.thetaStar).toBeCloseTo(Math.PI / 4, 1);

    // 2. Near outer free-edge corner -> positive, finite unit gradient
    const pCorner = vec3(0.55, 1.5, 0.08);
    expect(evalImplicitSvsdf(pCorner, th0, th1).sdf).toBeGreaterThan(0);
    expect(length(evalSvsdfGradientWorld(pCorner, th0, th1))).toBeCloseTo(1, 3);

    // 3. Deep interior of swept sector (rCyl = 0.5 m, phi = pi/6 -> closer to theta=0 cap)
    const pInt = vec3(-0.5 + 0.5 * Math.cos(Math.PI / 6), 1.5, -0.5 * Math.sin(Math.PI / 6));
    const intRes = evalImplicitSvsdf(pInt, th0, th1);
    expect(intRes.sdf).toBeLessThan(-0.2);

    // Gradient inside swept volume must point cleanly out of the nearest cap (+Z)
    const intGrad = evalSvsdfGradientWorld(pInt, th0, th1);
    expect(intGrad.z).toBeGreaterThan(0.95);
    expect(length(intGrad)).toBeCloseTo(1, 3);
  });

  test('Phase 1 Verification: zero tunneling on 90-deg single-tick swing (PUSH_PLAYER & HARD_BLOCK)', () => {
    // Capsule sits inside the 0 -> +pi/2 swept arc at (0.1, -0.5)
    const cap = makeTorsoCapsule(0.1, -0.5, 0.5, 1.4, 0.2);

    const pushRes = solver.solve({
      dt: 0.1,
      prevCapsules: [cap],
      currCapsules: [cap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) / 0.1,
      blockingMode: 'PUSH_PLAYER',
    });

    expect(solver.id).toBe('IMPLICIT_SVSDF');
    expect(pushRes.collided).toBe(true);
    expect(pushRes.resolvedDoorAngle).toBeCloseTo(Math.PI / 2, 6);
    expect(pushRes.toi).toBeGreaterThan(0);
    expect(pushRes.toi).toBeLessThan(1);
    expect(pushRes.debugPayload.sweptThetaMin).toBe(0);
    expect(pushRes.debugPayload.sweptThetaMax).toBeCloseTo(Math.PI / 2, 6);
    expect(pushRes.debugPayload.svsdfGradient).toBeDefined();

    // Resolved capsule must be pushed completely clear of the swept volume
    const finalMid = add(vec3(0.1, 0.95, -0.5), pushRes.resolvedRootDelta);
    expect(evalImplicitSvsdf(finalMid, 0, Math.PI / 2).sdf).toBeGreaterThanOrEqual(cap.radius - 1e-3);

    // HARD_BLOCK stops the door before reaching pi/2
    const hardRes = solver.solve({
      dt: 0.1,
      prevCapsules: [cap],
      currCapsules: [cap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) / 0.1,
      blockingMode: 'HARD_BLOCK',
    });
    expect(hardRes.collided).toBe(true);
    expect(hardRes.resolvedDoorAngle).toBeGreaterThan(0);
    expect(hardRes.resolvedDoorAngle).toBeLessThan(Math.PI / 2);
  });

  test('returns clean no-collision when far and catches fast sprint across static door', () => {
    const farCap = makeTorsoCapsule(0, 2.5);
    const noHit = solver.solve({
      dt: 1 / 60,
      prevCapsules: [farCap],
      currCapsules: [farCap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) * 60,
      blockingMode: 'PUSH_PLAYER',
    });
    expect(noHit.collided).toBe(false);
    expect(noHit.toi).toBe(1.0);

    // Fast sprint from z = -0.6 to z = +0.6 across closed door (z = 0) in 1 tick
    const sprintHit = solver.solve({
      dt: 0.1,
      prevCapsules: [makeTorsoCapsule(0, -0.6, 1.3, 1.9, 0.28)],
      currCapsules: [makeTorsoCapsule(0, 0.6, 1.3, 1.9, 0.28)],
      prevDoorAngle: 0,
      currDoorAngle: 0,
      doorAngularVel: 0,
      blockingMode: 'PUSH_PLAYER',
    });
    expect(sprintHit.collided).toBe(true);
    expect(sprintHit.penetrationDepth).toBeGreaterThan(0);
  });

  test('is 100% deterministic across repeated solves', () => {
    const cap = makeTorsoCapsule(0.1, -0.5, 0.5, 1.4, 0.2);
    const input: SolverInput3D = {
      dt: 0.1,
      prevCapsules: [cap],
      currCapsules: [cap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) / 0.1,
      blockingMode: 'PUSH_PLAYER',
    };

    expect(solver.solve(input)).toEqual(solver.solve(input));
  });
});
