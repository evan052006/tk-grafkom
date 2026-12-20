import { describe, expect, test } from 'vitest';
import { vec3, length, rotateY, add, sub, type Vec3 } from '../src/core/math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  sdRoundedBox,
  sdCapsule,
  sminPoly,
  worldToHingeLocal,
  worldToLeafLocal,
  evalCompositeDoorSdfLocal,
  evalCompositeDoorSdfWorld,
  evalCompositeDoorGradientWorld,
} from '../src/core/geometry/compositeDoorSdf';

function expectVec3Close(actual: Vec3, expected: Vec3, digits = 5) {
  expect(actual.x).toBeCloseTo(expected.x, digits);
  expect(actual.y).toBeCloseTo(expected.y, digits);
  expect(actual.z).toBeCloseTo(expected.z, digits);
}

describe('compositeDoorSdf', () => {
  test('primitives: sdRoundedBox, sdCapsule, and sminPoly cover all branches', () => {
    const b = vec3(1, 1, 1);

    // Rounded box: interior, face surface, and rounded corner
    expect(sdRoundedBox(vec3(0, 0, 0), b, 0.1)).toBeCloseTo(-1, 6);
    expect(sdRoundedBox(vec3(1, 0, 0), b, 0.1)).toBeCloseTo(0, 6);
    // At corner (1,1,1) with rho=0.1, distance to inner corner (0.9,0.9,0.9) is sqrt(3)*0.1 - 0.1
    expect(sdRoundedBox(vec3(1, 1, 1), b, 0.1)).toBeCloseTo(0.1 * (Math.sqrt(3) - 1), 6);

    // Capsule: midpoint, clamped endpoint, and degenerate zero-length sphere
    expect(sdCapsule(vec3(0.5, 0.2, 0), vec3(0, 0, 0), vec3(1, 0, 0), 0.1)).toBeCloseTo(0.1, 6);
    expect(sdCapsule(vec3(2, 0, 0), vec3(0, 0, 0), vec3(1, 0, 0), 0.1)).toBeCloseTo(0.9, 6);
    expect(sdCapsule(vec3(0, 0, 1), vec3(0, 0, 0), vec3(0, 0, 0), 0.25)).toBeCloseTo(0.75, 6);

    // Smooth-min: k <= 0 fallback, far apart (exact min), and equal (a - k/4)
    expect(sminPoly(0.2, 0.5, 0)).toBe(0.2);
    expect(sminPoly(0.2, 0.5, 0.02)).toBeCloseTo(0.2, 6);
    expect(sminPoly(0.2, 0.2, 0.04)).toBeCloseTo(0.19, 6);
  });

  test('worldToHingeLocal and worldToLeafLocal align with right-handed Ry(theta)', () => {
    // At theta = 0, world (0, 1.1, 0) is the exact center of the door leaf
    expectVec3Close(worldToHingeLocal(vec3(0, 1.1, 0), 0), vec3(0.5, 1.1, 0));
    expectVec3Close(worldToLeafLocal(vec3(0, 1.1, 0), 0), vec3(0, 0, 0));

    // At theta = +pi/2, leaf extends along -Z from hinge (-0.5, 0, 0) to (-0.5, 0, -1.0)
    // So world (-0.5, 1.1, -0.5) maps back to leaf center (0, 0, 0)
    expectVec3Close(worldToLeafLocal(vec3(-0.5, 1.1, -0.5), Math.PI / 2), vec3(0, 0, 0));
  });

  test('composite door SDF captures leaf, handles, hinge post, and rotation invariance', () => {
    const cfg = DEFAULT_DOOR_CONFIG;

    // Leaf interior, front face surface (z = T/2 = 0.04), and exterior
    expect(evalCompositeDoorSdfLocal(vec3(0.5, 1.1, 0), cfg)).toBeLessThan(0);
    expect(evalCompositeDoorSdfLocal(vec3(0.5, 1.1, 0.04), cfg)).toBeCloseTo(0, 4);
    expect(evalCompositeDoorSdfLocal(vec3(0.5, 1.8, 0.54), cfg)).toBeCloseTo(0.5, 4);

    // Lever handles protrude at z = +/- 0.07 (outside leaf half-thickness 0.04) -> must be inside (< 0)
    expect(evalCompositeDoorSdfLocal(vec3(0.84, 1.02, 0.07), cfg)).toBeLessThan(0);
    expect(evalCompositeDoorSdfLocal(vec3(0.84, 1.02, -0.07), cfg)).toBeLessThan(0);

    // Hinge post at x = 0, z = 0 -> inside (< 0)
    expect(evalCompositeDoorSdfLocal(vec3(0, 1.0, 0), cfg)).toBeLessThan(0);

    // Rotation invariance: rotating a world point around the hinge by theta yields identical SDF
    const p0 = vec3(0.2, 1.02, 0.35);
    const d0 = evalCompositeDoorSdfWorld(p0, 0, cfg);
    for (const theta of [-Math.PI / 3, Math.PI / 4, Math.PI / 2]) {
      const pRot = add(cfg.hingePos, rotateY(sub(p0, cfg.hingePos), theta));
      expect(evalCompositeDoorSdfWorld(pRot, theta, cfg)).toBeCloseTo(d0, 6);
    }
  });

  test('evalCompositeDoorGradientWorld returns outward unit normals on faces and rotated doors', () => {
    const cfg = DEFAULT_DOOR_CONFIG;

    // Front face (+Z) at theta = 0 -> normal points along +Z
    const grad0 = evalCompositeDoorGradientWorld(vec3(0, 1.1, 0.2), 0, cfg);
    expectVec3Close(grad0, vec3(0, 0, 1), 4);
    expect(length(grad0)).toBeCloseTo(1, 4);

    // At theta = +pi/2, the front face (+Z) rotates to +X
    const grad90 = evalCompositeDoorGradientWorld(vec3(-0.3, 1.1, -0.5), Math.PI / 2, cfg);
    expectVec3Close(grad90, vec3(1, 0, 0), 4);
    expect(length(grad90)).toBeCloseTo(1, 4);

    // Near free-edge corner with rho = 0.01 -> smooth unit-length gradient (no NaN/discontinuity)
    const gradCorner = evalCompositeDoorGradientWorld(vec3(0.55, 1.1, 0.08), 0, cfg);
    expect(length(gradCorner)).toBeCloseTo(1, 3);
  });
});
