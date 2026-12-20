import { describe, expect, test } from 'vitest';
import { vec3, add } from '../src/core/math/vec3';
import { evalCompositeDoorSdfWorld } from '../src/core/geometry/compositeDoorSdf';
import { CcdConservativeAdvSolver } from '../src/core/solvers/ccdConservativeAdv';
import type { CapsuleCollider, SolverInput3D } from '../src/core/solvers/solverInterface';

function makeTorsoCapsule(x: number, z: number, y0 = 0.5, y1 = 1.4, radius = 0.28): CapsuleCollider {
  return {
    jointIndex: 0,
    a: vec3(x, y0, z),
    b: vec3(x, y1, z),
    radius,
  };
}

describe('CcdConservativeAdvSolver (M3: 3D CA-CCD)', () => {
  const solver = new CcdConservativeAdvSolver();

  test('broad-phase rejects distant and out-of-height capsules with 0 iterations', () => {
    expect(solver.id).toBe('CCD_CA_TOI');

    const farCap = makeTorsoCapsule(0, 3.0);
    const highCap = makeTorsoCapsule(0, 0, 2.8, 3.6); // above door height (2.2 m)

    for (const cap of [farCap, highCap]) {
      const res = solver.solve({
        dt: 1 / 60,
        prevCapsules: [cap],
        currCapsules: [cap],
        prevDoorAngle: 0,
        currDoorAngle: Math.PI / 2,
        doorAngularVel: (Math.PI / 2) * 60,
        blockingMode: 'PUSH_PLAYER',
      });
      expect(res.collided).toBe(false);
      expect(res.iterationsUsed).toBe(0);
      expect(res.toi).toBe(1.0);
    }
  });

  test('Phase 1 Verification: zero tunneling on 90-deg single-tick swing (HARD_BLOCK & PUSH_PLAYER)', () => {
    // Same swept-arc case M1 missed: capsule sits at (0.1, -0.5), clear at theta=0 and theta=pi/2
    const cap = makeTorsoCapsule(0.1, -0.5, 0.5, 1.4, 0.2);

    const hardRes = solver.solve({
      dt: 0.1, // 10 Hz extreme tick
      prevCapsules: [cap],
      currCapsules: [cap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) / 0.1,
      blockingMode: 'HARD_BLOCK',
    });

    expect(hardRes.collided).toBe(true);
    expect(hardRes.toi).toBeGreaterThan(0);
    expect(hardRes.toi).toBeLessThan(1);
    expect(hardRes.resolvedDoorAngle).toBeGreaterThan(0);
    expect(hardRes.resolvedDoorAngle).toBeLessThan(Math.PI / 2);
    expect(hardRes.debugPayload.toiContactPoint).toBeDefined();

    const pushRes = solver.solve({
      dt: 0.1,
      prevCapsules: [cap],
      currCapsules: [cap],
      prevDoorAngle: 0,
      currDoorAngle: Math.PI / 2,
      doorAngularVel: (Math.PI / 2) / 0.1,
      blockingMode: 'PUSH_PLAYER',
    });

    expect(pushRes.collided).toBe(true);
    expect(pushRes.resolvedDoorAngle).toBeCloseTo(Math.PI / 2, 6);
    // End-of-tick position must be penetration-free against the final door pose
    const finalMid = add(vec3(0.1, 0.95, -0.5), pushRes.resolvedRootDelta);
    expect(evalCompositeDoorSdfWorld(finalMid, Math.PI / 2)).toBeGreaterThanOrEqual(cap.radius - 1e-3);
  });

  test('resolves initial overlap at s = 0 cleanly without NaN or residual penetration', () => {
    // At theta = 0, front face is at z = +0.04; capsule at z = 0.20 (r = 0.28) overlaps by 0.12 m at s = 0
    const prevCap = makeTorsoCapsule(0, 0.2, 1.3, 1.9, 0.28);
    const currCap = makeTorsoCapsule(0, 0.15, 1.3, 1.9, 0.28); // trying to move deeper into door

    const res = solver.solve({
      dt: 1 / 60,
      prevCapsules: [prevCap],
      currCapsules: [currCap],
      prevDoorAngle: 0,
      currDoorAngle: 0,
      doorAngularVel: 0,
      blockingMode: 'PUSH_PLAYER',
    });

    expect(res.collided).toBe(true);
    expect(res.penetrationDepth).toBeGreaterThanOrEqual(0.11);
    expect(res.contactNormal.z).toBeGreaterThan(0.95);

    const finalA = add(currCap.a, res.resolvedRootDelta);
    expect(evalCompositeDoorSdfWorld(finalA, 0)).toBeGreaterThanOrEqual(currCap.radius - 1e-3);
  });

  test('prevents high-speed sprint tunneling, applies tangential slide, and is deterministic', () => {
    // Sprinting diagonally from z = -0.8 to z = +0.8 across closed door (z = 0) in 1 tick
    const input: SolverInput3D = {
      dt: 0.1,
      prevCapsules: [makeTorsoCapsule(-0.2, -0.8, 1.3, 1.9, 0.28)],
      currCapsules: [makeTorsoCapsule(0.2, 0.8, 1.3, 1.9, 0.28)],
      prevDoorAngle: 0,
      currDoorAngle: 0,
      doorAngularVel: 0,
      blockingMode: 'PUSH_PLAYER',
    };

    const resA = solver.solve(input);
    const resB = solver.solve(input);

    expect(resA.collided).toBe(true);
    expect(resA.toi).toBeGreaterThan(0.2);
    expect(resA.toi).toBeLessThan(0.4);

    // Must NOT tunnel across Z = 0, and must preserve tangential X motion
    const finalPos = add(input.currCapsules[0].a, resA.resolvedRootDelta);
    expect(finalPos.z).toBeLessThan(-0.3);
    expect(finalPos.x).toBeGreaterThan(-0.1);
    expect(resA.debugPayload.tangentialSlideVec?.x).toBeGreaterThan(0);

    // Absolute determinism
    expect(resA).toEqual(resB);
  });
});
