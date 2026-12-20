import { describe, expect, test } from 'vitest';
import {
  vec3,
  ZERO,
  clamp,
  add,
  sub,
  scale,
  negate,
  dot,
  cross,
  length,
  lengthSq,
  distance,
  distanceSq,
  normalize,
  lerp,
  abs,
  min,
  max,
  maxComponent,
  rotateY,
  doorTangentialVelocity,
  type Vec3,
} from '../src/core/math/vec3';

function expectVec3Close(actual: Vec3, expected: Vec3, digits = 6) {
  expect(actual.x).toBeCloseTo(expected.x, digits);
  expect(actual.y).toBeCloseTo(expected.y, digits);
  expect(actual.z).toBeCloseTo(expected.z, digits);
}

describe('vec3', () => {
  test('basic arithmetic, dot, cross, and lerp', () => {
    const a = vec3(1, 2, 3);
    const b = vec3(4, -5, 6);

    expect(add(a, b)).toEqual({ x: 5, y: -3, z: 9 });
    expect(sub(a, b)).toEqual({ x: -3, y: 7, z: -3 });
    expect(scale(a, 2)).toEqual({ x: 2, y: 4, z: 6 });
    expect(negate(a)).toEqual({ x: -1, y: -2, z: -3 });
    expect(dot(a, b)).toBe(12); // 4 - 10 + 18
    expect(cross(vec3(1, 0, 0), vec3(0, 1, 0))).toEqual({ x: 0, y: 0, z: 1 });
    expectVec3Close(lerp(a, b, 0.5), vec3(2.5, -1.5, 4.5));
  });

  test('length, distance, and normalize (including zero-vector guard)', () => {
    const a = vec3(0, 3, 4);
    const b = vec3(0, 0, 0);

    expect(lengthSq(a)).toBe(25);
    expect(length(a)).toBe(5);
    expect(distanceSq(a, b)).toBe(25);
    expect(distance(a, b)).toBe(5);

    expectVec3Close(normalize(a), vec3(0, 0.6, 0.8));
    expect(normalize(ZERO)).toEqual({ x: 0, y: 0, z: 0 });
  });

  test('component-wise bounds and clamp (for AABB & SDF)', () => {
    const a = vec3(-2, 5, -1);
    const b = vec3(3, 1, -4);

    expect(clamp(-5, 0, 10)).toBe(0);
    expect(clamp(15, 0, 10)).toBe(10);
    expect(clamp(4, 0, 10)).toBe(4);

    expect(abs(a)).toEqual({ x: 2, y: 5, z: 1 });
    expect(min(a, b)).toEqual({ x: -2, y: 1, z: -4 });
    expect(max(a, b)).toEqual({ x: 3, y: 5, z: -1 });
    expect(maxComponent(a)).toBe(5);
  });

  test('rotateY follows right-handed +Y rule and is invertible', () => {
    const p = vec3(1, 2, 0);
    // +90 deg around +Y maps +X -> -Z in WebGL/Three.js
    const rot90 = rotateY(p, Math.PI / 2);
    expectVec3Close(rot90, vec3(0, 2, -1));

    // Inverse rotation Ry(-theta) recovers original point
    const back = rotateY(rot90, -Math.PI / 2);
    expectVec3Close(back, p);
  });

  test('doorTangentialVelocity matches omega x rc', () => {
    const omega = 2.0; // rad/s around +Y
    const rc = vec3(1, 0.5, 0); // door leaf along +X
    // (0, 2, 0) x (1, 0.5, 0) = (0, 0, -2)
    expectVec3Close(doorTangentialVelocity(omega, rc), vec3(0, 0, -2));
  });
});
