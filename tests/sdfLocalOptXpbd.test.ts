import { describe, expect, test } from 'vitest';
import { vec3, add, length } from '../src/core/math/vec3';
import { DEFAULT_DOOR_CONFIG } from '../src/core/geometry/compositeDoorSdf';
import {
  SdfLocalOptXpbdSolver,
  findDeepestCapsuleParam,
} from '../src/core/solvers/sdfLocalOptXpbd';
import type { CapsuleCollider, SolverInput3D } from '../src/core/solvers/solverInterface';

function makeInput(
  capsules: CapsuleCollider[],
  prevAngle: number,
  currAngle: number,
  blockingMode: 'PUSH_PLAYER' | 'HARD_BLOCK' = 'PUSH_PLAYER'
): SolverInput3D {
  return {
    dt: 1 / 60,
    prevCapsules: capsules,
    currCapsules: capsules,
    prevDoorAngle: prevAngle,
    currDoorAngle: currAngle,
    doorAngularVel: (currAngle - prevAngle) * 60,
    blockingMode,
  };
}

describe('SdfLocalOptXpbdSolver (M2)', () => {
  const rigidSolver = new SdfLocalOptXpbdSolver();

  test('findDeepestCapsuleParam locates off-center minimum and no-collision returns cleanly', () => {
    // Tilted segment: endpoint b at z = 0.10 is much closer to the door (z = 0.04) than a at z = 1.0
    const opt = findDeepestCapsuleParam(
      vec3(0, 1.5, 1.0),
      vec3(0, 1.5, 0.1),
      0,
      DEFAULT_DOOR_CONFIG
    );
    expect(opt.u).toBeGreaterThan(0.95);
    expect(opt.sdf).toBeCloseTo(0.06, 2);

    // Far capsule -> no collision, but localOptPoints is still populated for debug overlay
    const farCap: CapsuleCollider = {
      jointIndex: 0,
      a: vec3(0, 0.5, 2.0),
      b: vec3(0, 1.4, 2.0),
      radius: 0.28,
    };
    const res = rigidSolver.solve(makeInput([farCap], 0, 0));
    expect(rigidSolver.id).toBe('SDF_LOCAL_OPT_XPBD');
    expect(res.collided).toBe(false);
    expect(res.toi).toBe(1.0);
    expect(res.debugPayload.localOptPoints?.length).toBe(1);
  });

  test('rigid XPBD resolves overlap on closed door and eliminates penetration on recheck', () => {
    // Door front face at z = 0.04; capsule at z = 0.20 (r = 0.28) penetrates by ~0.12 m
    const cap: CapsuleCollider = {
      jointIndex: 0,
      a: vec3(0, 1.3, 0.2),
      b: vec3(0, 1.9, 0.2),
      radius: 0.28,
    };
    const res = rigidSolver.solve(makeInput([cap], 0, 0, 'PUSH_PLAYER'));

    expect(res.collided).toBe(true);
    expect(res.toi).toBe(1.0);
    expect(res.resolvedDoorAngle).toBe(0);
    expect(res.penetrationDepth).toBeCloseTo(0.12, 2);
    expect(res.contactNormal.z).toBeGreaterThan(0.95);
    expect(res.contactPoint).not.toBeNull();

    // Applying resolvedRootDelta should clear the penetration
    const resolvedCap: CapsuleCollider = {
      ...cap,
      a: add(cap.a, res.resolvedRootDelta),
      b: add(cap.b, res.resolvedRootDelta),
    };
    const recheck = rigidSolver.solve(makeInput([resolvedCap], 0, 0));
    expect(recheck.collided).toBe(false);
  });

  test('HARD_BLOCK halts rotated door and compliance > 0 softens XPBD displacement', () => {
    // At theta = +pi/2, leaf lies along -Z at x = -0.5; front face at x = -0.46
    const cap: CapsuleCollider = {
      jointIndex: 0,
      a: vec3(-0.3, 1.3, -0.5),
      b: vec3(-0.3, 1.9, -0.5),
      radius: 0.28,
    };
    const input = makeInput([cap], Math.PI / 4, Math.PI / 2, 'HARD_BLOCK');

    const rigidRes = rigidSolver.solve(input);
    const softSolver = new SdfLocalOptXpbdSolver({ compliance: 1e-4 });
    const softRes = softSolver.solve(input);

    expect(rigidRes.collided).toBe(true);
    expect(rigidRes.resolvedDoorAngle).toBeCloseTo(Math.PI / 4, 6);
    expect(rigidRes.contactNormal.x).toBeGreaterThan(0.95);

    // Compliant XPBD must push out less than rigid XPBD in a single tick
    expect(softRes.collided).toBe(true);
    expect(length(softRes.resolvedRootDelta)).toBeLessThan(length(rigidRes.resolvedRootDelta));
    expect(length(softRes.resolvedRootDelta)).toBeGreaterThan(0);
  });

  test('grazing near free-edge corner and handle produces smooth unit normal and is deterministic', () => {
    // Near free edge (x = +0.5) and handle height (y = 1.02)
    const cap: CapsuleCollider = {
      jointIndex: 1,
      a: vec3(0.55, 0.9, 0.15),
      b: vec3(0.55, 1.15, 0.15),
      radius: 0.2,
    };
    const input = makeInput([cap], 0, 0);

    const resA = rigidSolver.solve(input);
    const resB = rigidSolver.solve(input);

    expect(resA.collided).toBe(true);
    expect(length(resA.contactNormal)).toBeCloseTo(1, 4);
    expect(Number.isFinite(resA.resolvedRootDelta.x)).toBe(true);
    expect(resA).toEqual(resB);
  });
});
