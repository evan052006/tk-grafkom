import { describe, expect, test } from 'vitest';
import { vec3, type Vec3 } from '../src/core/math/vec3';
import {
  closestPointOnTriangle,
  closestPointsSegmentSegment,
  closestPointsSegmentTriangle,
} from '../src/core/geometry/voronoiTriangle';

function expectVec3Close(actual: Vec3, expected: Vec3, digits = 6) {
  expect(actual.x).toBeCloseTo(expected.x, digits);
  expect(actual.y).toBeCloseTo(expected.y, digits);
  expect(actual.z).toBeCloseTo(expected.z, digits);
}

describe('voronoiTriangle (Ericson §5.1.5 & §5.1.9)', () => {
  const a = vec3(0, 0, 0);
  const b = vec3(2, 0, 0);
  const c = vec3(0, 2, 0);

  test('closestPointOnTriangle hits all 7 Voronoi regions + degenerate guard', () => {
    // Regions 1-3: Vertices A, B, C
    expectVec3Close(closestPointOnTriangle(vec3(-1, -1, 3), a, b, c), a);
    expectVec3Close(closestPointOnTriangle(vec3(3, -1, -2), a, b, c), b);
    expectVec3Close(closestPointOnTriangle(vec3(-1, 3, 1), a, b, c), c);

    // Regions 4-6: Edges AB, AC, BC
    expectVec3Close(closestPointOnTriangle(vec3(1, -2, 4), a, b, c), vec3(1, 0, 0));
    expectVec3Close(closestPointOnTriangle(vec3(-2, 1, 0), a, b, c), vec3(0, 1, 0));
    expectVec3Close(closestPointOnTriangle(vec3(2, 2, 5), a, b, c), vec3(1, 1, 0));

    // Region 7: Face interior
    expectVec3Close(closestPointOnTriangle(vec3(0.5, 0.5, 3), a, b, c), vec3(0.5, 0.5, 0));

    // Degenerate zero-area triangle guard
    const d = vec3(1, 1, 1);
    expectVec3Close(closestPointOnTriangle(vec3(5, 5, 5), d, d, d), d);
  });

  test('closestPointsSegmentSegment covers skew, parallel, clamped, and zero-length', () => {
    // Skew segments (interior closest points)
    const skew = closestPointsSegmentSegment(
      vec3(-1, 0, 0), vec3(1, 0, 0),
      vec3(0, -1, 2), vec3(0, 1, 2)
    );
    expectVec3Close(skew.qCap, vec3(0, 0, 0));
    expectVec3Close(skew.qTri, vec3(0, 0, 2));
    expect(skew.distSq).toBeCloseTo(4, 6);

    // Parallel segments
    const parallel = closestPointsSegmentSegment(
      vec3(0, 0, 0), vec3(2, 0, 0),
      vec3(0, 1, 0), vec3(2, 1, 0)
    );
    expect(parallel.distSq).toBeCloseTo(1, 6);

    // Disjoint collinear (endpoint-clamped)
    const clamped = closestPointsSegmentSegment(
      vec3(0, 0, 0), vec3(1, 0, 0),
      vec3(3, 0, 0), vec3(4, 0, 0)
    );
    expectVec3Close(clamped.qCap, vec3(1, 0, 0));
    expectVec3Close(clamped.qTri, vec3(3, 0, 0));
    expect(clamped.distSq).toBeCloseTo(4, 6);

    // Zero-length degenerate segments
    const degen = closestPointsSegmentSegment(
      vec3(1, 2, 3), vec3(1, 2, 3),
      vec3(1, 2, 5), vec3(1, 2, 5)
    );
    expect(degen.distSq).toBeCloseTo(4, 6);
  });

  test('closestPointsSegmentTriangle handles piercing and endpoint-to-face', () => {
    // Segment pierces triangle interior (distance = 0)
    const pierce = closestPointsSegmentTriangle(
      vec3(0.5, 0.5, -1), vec3(0.5, 0.5, 1),
      a, b, c
    );
    expect(pierce.distSq).toBe(0);
    expectVec3Close(pierce.qCap, vec3(0.5, 0.5, 0));
    expectVec3Close(pierce.qTri, vec3(0.5, 0.5, 0));

    // Endpoint segA closest to face interior
    const above = closestPointsSegmentTriangle(
      vec3(0.5, 0.5, 1), vec3(0.5, 0.5, 3),
      a, b, c
    );
    expect(above.distSq).toBeCloseTo(1, 6);
    expectVec3Close(above.qCap, vec3(0.5, 0.5, 1));
    expectVec3Close(above.qTri, vec3(0.5, 0.5, 0));
  });

  test('closestPointsSegmentTriangle finds skew segment-interior to triangle-edge closest pair', () => {
    // Segment runs along Z at (x=1, y=-1), passing closest to edge AB at its midpoint (1, -1, 0)
    // Endpoints are at distSq = 5, while midpoint-to-edge is distSq = 1
    const edgeCase = closestPointsSegmentTriangle(
      vec3(1, -1, -2), vec3(1, -1, 2),
      a, b, c
    );
    expect(edgeCase.distSq).toBeCloseTo(1, 6);
    expectVec3Close(edgeCase.qCap, vec3(1, -1, 0));
    expectVec3Close(edgeCase.qTri, vec3(1, 0, 0));
  });
});
