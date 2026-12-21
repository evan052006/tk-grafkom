import { describe, expect, test } from 'vitest';
import { vec3, distance, rotateY, length, sub } from '../src/core/math/vec3';
import { mat3Mul, mat3MulVec, mat3Transpose, rodrigues, mat3RotationY } from '../src/core/math/mat3';
import {
  HUMANOID,
  JOINT,
  JOINT_COUNT,
  CHARACTER_HEIGHT,
  createRestPose,
  setDof,
} from '../src/core/animation/skeleton';
import {
  computeFK,
  buildCapsules,
  catmullRom,
  sampleClip,
  LOCOMOTION_CLIPS,
  selectLocomotionClip,
  characterCapsules,
  type AnimationClip,
} from '../src/core/animation/fkAndSpline';

describe('Rodrigues rotation (mat3)', () => {
  test('matches Ry(theta) / rotateY for the +Y axis and is orthonormal', () => {
    const theta = 0.73;
    const r = rodrigues(vec3(0, 1, 0), theta);
    const ry = mat3RotationY(theta);
    for (let i = 0; i < 9; i++) expect(r[i]).toBeCloseTo(ry[i], 12);

    const v = vec3(0.3, -1.2, 2.5);
    const a = mat3MulVec(r, v);
    const b = rotateY(v, theta);
    expect(a.x).toBeCloseTo(b.x, 12);
    expect(a.y).toBeCloseTo(b.y, 12);
    expect(a.z).toBeCloseTo(b.z, 12);

    const arbitrary = rodrigues(vec3(1, 2, -0.5), 1.1);
    const rtR = mat3Mul(mat3Transpose(arbitrary), arbitrary);
    const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (let i = 0; i < 9; i++) expect(rtR[i]).toBeCloseTo(identity[i], 12);
  });

  test('right-hand rule: +90 deg about +X sends +Y to +Z', () => {
    const v = mat3MulVec(rodrigues(vec3(1, 0, 0), Math.PI / 2), vec3(0, 1, 0));
    expect(v.y).toBeCloseTo(0, 12);
    expect(v.z).toBeCloseTo(1, 12);
  });
});

describe('19-joint humanoid skeleton + FK', () => {
  test('has 19 joints, a topological order and the Table 1 capsule radii', () => {
    expect(HUMANOID.joints.length).toBe(JOINT_COUNT);
    expect(JOINT_COUNT).toBe(19);
    HUMANOID.joints.forEach((j, i) => expect(j.parent).toBeLessThan(i));

    const radii = HUMANOID.capsules.map((c) => c.radius);
    expect(radii).toContain(0.28); // torso
    expect(radii).toContain(0.14); // head
    expect(radii.filter((r) => r === 0.07).length).toBe(4); // 2 arms x 2 bones
    expect(radii.filter((r) => r === 0.1).length).toBe(4);  // 2 legs x 2 bones
  });

  test('rest pose stands 1.75 m tall with feet on the ground', () => {
    const fk = computeFK(createRestPose(), vec3(0, 0, 0), 0);
    const caps = buildCapsules(fk);
    const top = Math.max(...caps.map((c) => Math.max(c.a.y, c.b.y) + c.radius));
    const bottom = Math.min(...caps.map((c) => Math.min(c.a.y, c.b.y) - c.radius));
    expect(top).toBeCloseTo(CHARACTER_HEIGHT, 6);
    expect(bottom).toBeGreaterThanOrEqual(0);
    expect(fk.positions[JOINT.ANKLE_L].y).toBeCloseTo(0.1, 9);
    // Character faces +Z, left side is +X
    expect(fk.positions[JOINT.SHOULDER_L].x).toBeGreaterThan(0);
    expect(fk.positions[JOINT.SHOULDER_R].x).toBeLessThan(0);
  });

  test('FK preserves bone lengths under arbitrary joint rotations and yaw', () => {
    const rest = computeFK(createRestPose(), vec3(0, 0, 0), 0);
    const pose = createRestPose();
    for (let d = 0; d < pose.length; d++) pose[d] = Math.sin(d * 1.7) * 0.8;
    const fk = computeFK(pose, vec3(1.2, 0, -0.7), 2.1);

    HUMANOID.joints.forEach((j, i) => {
      if (j.parent < 0) return;
      const restLen = distance(rest.positions[i], rest.positions[j.parent]);
      const posedLen = distance(fk.positions[i], fk.positions[j.parent]);
      expect(posedLen).toBeCloseTo(restLen, 10);
    });
  });

  test('root yaw matches Ry(yaw) applied to the rest rig (Three.js rotation.y convention)', () => {
    const yaw = 1.3;
    const root = vec3(0.4, 0, 2.0);
    const rest = computeFK(createRestPose(), vec3(0, 0, 0), 0);
    const yawed = computeFK(createRestPose(), root, yaw);
    for (let i = 0; i < JOINT_COUNT; i++) {
      const expected = rotateY(rest.positions[i], yaw);
      expect(yawed.positions[i].x).toBeCloseTo(expected.x + root.x, 10);
      expect(yawed.positions[i].y).toBeCloseTo(expected.y + root.y, 10);
      expect(yawed.positions[i].z).toBeCloseTo(expected.z + root.z, 10);
    }
  });

  test('negative elbow flexion swings the forearm forward (+Z)', () => {
    const pose = createRestPose();
    setDof(HUMANOID, pose, JOINT.ELBOW_R, 0, -Math.PI / 2);
    const fk = computeFK(pose, vec3(0, 0, 0), 0);
    const forearm = sub(fk.positions[JOINT.WRIST_R], fk.positions[JOINT.ELBOW_R]);
    expect(forearm.z).toBeCloseTo(0.27, 9);
    expect(forearm.y).toBeCloseTo(0, 9);
  });
});

describe('Catmull-Rom keyframe interpolation (tau = 0.5)', () => {
  test('interpolates the keys and reproduces linear data exactly', () => {
    expect(catmullRom(0, 1, 2, 3, 0)).toBe(1);
    expect(catmullRom(0, 1, 2, 3, 1)).toBe(2);
    for (const t of [0.1, 0.37, 0.5, 0.92]) {
      expect(catmullRom(0, 1, 2, 3, t)).toBeCloseTo(1 + t, 12);
    }
  });

  test('looping clips pass through every key and are C1-continuous at key boundaries', () => {
    const clip: AnimationClip = {
      name: 'test',
      duration: 2,
      keys: [0, 1, -0.5, 0.25].map((v) => Float64Array.of(v)),
    };
    clip.keys.forEach((k, i) => {
      expect(sampleClip(clip, (i / 4) * clip.duration)[0]).toBeCloseTo(k[0], 12);
    });
    // Loop wraps cleanly
    expect(sampleClip(clip, clip.duration)[0]).toBeCloseTo(clip.keys[0][0], 12);
    expect(sampleClip(clip, -0.5)[0]).toBeCloseTo(sampleClip(clip, 1.5)[0], 12);

    // C1: one-sided derivatives agree at each key (including the wrap-around)
    const h = 1e-6;
    for (let i = 0; i < 4; i++) {
      const t = (i / 4) * clip.duration;
      const left = (sampleClip(clip, t)[0] - sampleClip(clip, t - h)[0]) / h;
      const right = (sampleClip(clip, t + h)[0] - sampleClip(clip, t)[0]) / h;
      expect(right).toBeCloseTo(left, 3);
    }
  });

  test('idle / walk / sprint clips are selected by speed and keep the rig grounded', () => {
    expect(selectLocomotionClip(0)).toBe(LOCOMOTION_CLIPS.idle);
    expect(selectLocomotionClip(3.0)).toBe(LOCOMOTION_CLIPS.walk);
    expect(selectLocomotionClip(6.0)).toBe(LOCOMOTION_CLIPS.sprint);

    for (const speed of [0, 3, 6]) {
      for (let t = 0; t < 1.2; t += 0.05) {
        const caps = characterCapsules(vec3(0, 0, 0), 0, t, speed);
        expect(caps.length).toBe(HUMANOID.capsules.length);
        for (const c of caps) {
          expect(Number.isFinite(c.a.x + c.a.y + c.a.z + c.b.x + c.b.y + c.b.z)).toBe(true);
          // No bone sinks more than a few cm below the floor
          expect(Math.min(c.a.y, c.b.y) - c.radius).toBeGreaterThan(-0.05);
          // Everything stays within a generous body envelope around the root
          expect(length(vec3(c.a.x, 0, c.a.z))).toBeLessThan(0.9);
        }
      }
    }
  });
});
