import { describe, expect, test } from 'vitest';
import { vec3, distance } from '../src/core/math/vec3';
import { createRestPose, HUMANOID, JOINT } from '../src/core/animation/skeleton';
import { computeFK, palmWorld, sampleLocomotionPose, buildCapsules } from '../src/core/animation/fkAndSpline';
import {
  solveArmIkDls,
  reachDoorHandle,
  doorHandleWorld,
  doorFaceFor,
} from '../src/core/animation/ikSolver';
import { evalCompositeDoorSdfLocal, worldToHingeLocal, DEFAULT_DOOR_CONFIG } from '../src/core/geometry/compositeDoorSdf';

describe('Damped Least Squares IK (Eq. 12)', () => {
  test('handle positions sit on the composite door handles at any door angle', () => {
    for (const theta of [0, 0.4, -1.1, Math.PI / 2]) {
      for (const face of [1, -1] as const) {
        const h = doorHandleWorld(theta, face);
        // The grip point lies on the handle axis: SDF = -handle radius (inside the lever)
        const d = evalCompositeDoorSdfLocal(worldToHingeLocal(h, theta));
        expect(d).toBeLessThan(-DEFAULT_DOOR_CONFIG.handleRadius + 0.005);
      }
    }
  });

  test('Phase 2 Verification: hand reaches the door handle with ik_reach_error_cm < 1', () => {
    // Character on the +Z side of the closed door, facing it (yaw = pi faces -Z)
    const root = vec3(0.11, 0, 0.45);
    const base = sampleLocomotionPose(0, 0);
    const res = reachDoorHandle(base, root, Math.PI, 0);

    expect(doorFaceFor(root, 0)).toBe(1);
    expect(res.side).toBe('right');
    expect(res.reachErrorCm).toBeLessThan(1);
    expect(res.converged).toBe(true);

    // Re-check with independent FK of the returned pose
    const fk = computeFK(res.pose, root, Math.PI);
    expect(distance(palmWorld(fk, 'right'), res.target) * 100).toBeLessThan(1);
  });

  test('reaches handles on both door faces and with the door half open', () => {
    const cases = [
      // other side of the closed door, facing +Z
      { root: vec3(0.11, 0, -0.45), yaw: 0, theta: 0 },
      // door opened 45 deg toward -Z, standing on its +local-Z face
      {
        root: (() => {
          const h = doorHandleWorld(Math.PI / 4, 1);
          return vec3(h.x + 0.25, 0, h.z + 0.30);
        })(),
        yaw: Math.atan2(-0.25, -0.30),
        theta: Math.PI / 4,
      },
    ];
    for (const c of cases) {
      const res = reachDoorHandle(createRestPose(), c.root, c.yaw, c.theta);
      expect(res.reachErrorCm).toBeLessThan(1);
    }
  });

  test('only arm DOFs move, joint limits hold and the rest of the body is untouched', () => {
    const root = vec3(0.11, 0, 0.45);
    const base = createRestPose();
    const res = reachDoorHandle(base, root, Math.PI, 0);
    const elbow = HUMANOID.joints[JOINT.ELBOW_R];
    const e = res.pose[elbow.dofStart];
    expect(e).toBeGreaterThanOrEqual(elbow.limits[0].min);
    expect(e).toBeLessThanOrEqual(elbow.limits[0].max);

    const before = computeFK(base, root, Math.PI);
    const after = computeFK(res.pose, root, Math.PI);
    for (const j of [JOINT.HEAD, JOINT.WRIST_L, JOINT.ANKLE_L, JOINT.ANKLE_R]) {
      expect(distance(before.positions[j], after.positions[j])).toBeLessThan(1e-12);
    }
    // Shoulder stays attached: upper-arm and forearm lengths preserved
    expect(distance(after.positions[JOINT.SHOULDER_R], after.positions[JOINT.ELBOW_R])).toBeCloseTo(0.3, 10);
    expect(distance(after.positions[JOINT.ELBOW_R], after.positions[JOINT.WRIST_R])).toBeCloseTo(0.27, 10);
    expect(buildCapsules(after).every((c) => Number.isFinite(c.a.x + c.b.z))).toBe(true);
  });

  test('unreachable targets stay finite and the reach error never grows', () => {
    const root = vec3(0, 0, 0);
    const target = vec3(0, 1.4, 3.0); // 3 m in front, far out of reach
    const start = distance(palmWorld(computeFK(createRestPose(), root, 0), 'left'), target);
    let prev = start;
    for (const maxIterations of [1, 2, 4, 8, 16, 64]) {
      const res = solveArmIkDls(createRestPose(), root, 0, 'left', target, { maxIterations });
      expect(Number.isFinite(res.error)).toBe(true);
      expect(res.converged).toBe(false);
      expect(res.error).toBeLessThanOrEqual(prev + 1e-12);
      prev = res.error;
    }
    expect(prev).toBeLessThan(start - 0.3);
  });

  test('is deterministic', () => {
    const root = vec3(0.11, 0, 0.45);
    const a = reachDoorHandle(createRestPose(), root, Math.PI, 0);
    const b = reachDoorHandle(createRestPose(), root, Math.PI, 0);
    expect(Array.from(a.pose)).toEqual(Array.from(b.pose));
    expect(a.error).toBe(b.error);
  });
});
