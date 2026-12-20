import { describe, expect, test } from 'vitest';
import { vec3, add, length } from '../src/core/math/vec3';
import { DcdMeshBvhSolver } from '../src/core/solvers/dcdMeshBvh';
import type { CapsuleCollider, SolverInput3D } from '../src/core/solvers/solverInterface';

function makeTorsoCapsule(x: number, z: number, radius = 0.28): CapsuleCollider {
  return {
    jointIndex: 0,
    a: vec3(x, 0.5, z),
    b: vec3(x, 1.4, z),
    radius,
  };
}

function makeInput(
  cap: CapsuleCollider,
  prevAngle: number,
  currAngle: number,
  blockingMode: 'PUSH_PLAYER' | 'HARD_BLOCK' = 'PUSH_PLAYER'
): SolverInput3D {
  return {
    dt: 1 / 60,
    prevCapsules: [cap],
    currCapsules: [cap],
    prevDoorAngle: prevAngle,
    currDoorAngle: currAngle,
    doorAngularVel: (currAngle - prevAngle) * 60,
    blockingMode,
  };
}

describe('DcdMeshBvhSolver (M1 Baseline)', () => {
  const solver = new DcdMeshBvhSolver();

  test('builds ~1,200-triangle composite mesh and returns clean no-collision when far', () => {
    expect(solver.id).toBe('DCD_MESH_BVH');
    expect(solver.getTriangleCount()).toBeGreaterThanOrEqual(800);
    expect(solver.getTriangleCount()).toBeLessThanOrEqual(2400);
    expect(solver.estimateMemoryBytes()).toBeGreaterThan(0);

    const farCap = makeTorsoCapsule(0, 2.0);
    const res = solver.solve(makeInput(farCap, 0, 0));

    expect(res.collided).toBe(false);
    expect(res.resolvedRootDelta).toEqual({ x: 0, y: 0, z: 0 });
    expect(res.penetrationDepth).toBe(0);
    expect(res.toi).toBe(1.0);
  });

  test('resolves overlap on closed and rotated door (PUSH_PLAYER) and eliminates penetration', () => {
    // At theta = 0, front face is at z = +0.04; capsule at z = 0.20 with r = 0.28 penetrates by 0.12 m
    const cap = makeTorsoCapsule(0, 0.2);
    const res = solver.solve(makeInput(cap, 0, 0, 'PUSH_PLAYER'));

    expect(res.collided).toBe(true);
    expect(res.toi).toBe(1.0);
    expect(res.resolvedDoorAngle).toBe(0);
    expect(res.penetrationDepth).toBeCloseTo(0.12, 2);
    expect(res.contactNormal.z).toBeGreaterThan(0.95);
    expect(res.resolvedRootDelta.z).toBeGreaterThanOrEqual(0.11);
    expect(res.debugPayload.bvhVisitedNodes?.length).toBeGreaterThan(0);

    // Applying resolvedRootDelta should leave the capsule clear of the door
    const resolvedCap: CapsuleCollider = {
      ...cap,
      a: add(cap.a, res.resolvedRootDelta),
      b: add(cap.b, res.resolvedRootDelta),
    };
    const recheck = solver.solve(makeInput(resolvedCap, 0, 0));
    expect(recheck.collided).toBe(false);
  });

  test('HARD_BLOCK halts door at prevDoorAngle and handles rotated door normals', () => {
    // At theta = +pi/2, leaf extends along -Z at x = -0.5; front face is at x = -0.46
    // Capsule at (-0.30, -0.5) with r = 0.28 penetrates by 0.12 m along +X
    const cap = makeTorsoCapsule(-0.3, -0.5);
    const res = solver.solve(makeInput(cap, Math.PI / 4, Math.PI / 2, 'HARD_BLOCK'));

    expect(res.collided).toBe(true);
    expect(res.resolvedDoorAngle).toBeCloseTo(Math.PI / 4, 6);
    expect(res.contactNormal.x).toBeGreaterThan(0.95);
    expect(length(res.contactNormal)).toBeCloseTo(1, 4);
  });

  test('exhibits expected discrete tunneling on 90-deg single-tick swing and is deterministic', () => {
    // Door sweeps 0 -> +pi/2 in 1 tick; capsule sits inside the swept arc at (0.1, -0.5)
    // but does NOT overlap the final pose at theta = +pi/2 (x = -0.5)
    const cap = makeTorsoCapsule(0.1, -0.5, 0.2);
    const input = makeInput(cap, 0, Math.PI / 2);

    const resA = solver.solve(input);
    const resB = solver.solve(input);

    expect(resA.collided).toBe(false); // Discrete baseline misses the swept arc
    expect(resA).toEqual(resB);
  });
});
