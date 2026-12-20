import {
  type Vec3,
  add,
  sub,
  scale,
  dot,
  cross,
  distanceSq,
  clamp,
} from '../math/vec3';

export interface ClosestPair {
  qCap: Vec3;    // Closest point on capsule segment [a, b]
  qTri: Vec3;    // Closest point on triangle (v0, v1, v2)
  distSq: number;
}

/**
 * Ericson §5.1.5 — Closest point on triangle (a, b, c) to point p
 * using the 7 Voronoi feature regions (3 vertices, 3 edges, 1 face).
 */
export function closestPointOnTriangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3): Vec3 {
  // Region 1: Vertex A
  const ab = sub(b, a);
  const ac = sub(c, a);
  const ap = sub(p, a);
  const d1 = dot(ab, ap);
  const d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;

  // Region 2: Vertex B
  const bp = sub(p, b);
  const d3 = dot(ab, bp);
  const d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;

  // Region 3: Edge AB
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    return add(a, scale(ab, v));
  }

  // Region 4: Vertex C
  const cp = sub(p, c);
  const d5 = dot(ab, cp);
  const d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;

  // Region 5: Edge AC
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    return add(a, scale(ac, w));
  }

  // Region 6: Edge BC
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return add(b, scale(sub(c, b), w));
  }

  // Region 7: Face interior (barycentric coordinates)
  const sum = va + vb + vc;
  if (sum <= 1e-12) return a; // Degenerate triangle guard
  const denom = 1 / sum;
  const v = vb * denom;
  const w = vc * denom;
  return add(a, add(scale(ab, v), scale(ac, w)));
}

/**
 * Ericson §5.1.9 — Closest points between two 3D line segments [p1, q1] and [p2, q2].
 */
export function closestPointsSegmentSegment(
  p1: Vec3,
  q1: Vec3,
  p2: Vec3,
  q2: Vec3
): ClosestPair {
  const d1 = sub(q1, p1);
  const d2 = sub(q2, p2);
  const r = sub(p1, p2);
  const a = dot(d1, d1);
  const e = dot(d2, d2);
  const f = dot(d2, r);

  const EPS = 1e-12;
  let s = 0;
  let t = 0;

  if (a <= EPS && e <= EPS) {
    return { qCap: p1, qTri: p2, distSq: distanceSq(p1, p2) };
  }

  if (a <= EPS) {
    s = 0;
    t = clamp(f / e, 0, 1);
  } else {
    const c = dot(d1, r);
    if (e <= EPS) {
      t = 0;
      s = clamp(-c / a, 0, 1);
    } else {
      const b = dot(d1, d2);
      const denom = a * e - b * b;

      if (denom !== 0) {
        s = clamp((b * f - c * e) / denom, 0, 1);
      } else {
        s = 0;
      }

      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp(-c / a, 0, 1);
      } else if (t > 1) {
        t = 1;
        s = clamp((b - c) / a, 0, 1);
      }
    }
  }

  const qCap = add(p1, scale(d1, s));
  const qTri = add(p2, scale(d2, t));
  return { qCap, qTri, distSq: distanceSq(qCap, qTri) };
}

/**
 * Möller–Trumbore segment [segA, segB] vs triangle (v0, v1, v2) intersection.
 * Returns the intersection point if the segment pierces the triangle, else null.
 */
function intersectSegmentTriangle(
  segA: Vec3,
  segB: Vec3,
  v0: Vec3,
  v1: Vec3,
  v2: Vec3
): Vec3 | null {
  const dir = sub(segB, segA);
  const e1 = sub(v1, v0);
  const e2 = sub(v2, v0);
  const pvec = cross(dir, e2);
  const det = dot(e1, pvec);

  if (Math.abs(det) < 1e-12) return null; // Parallel or coplanar

  const invDet = 1 / det;
  const tvec = sub(segA, v0);
  const u = dot(tvec, pvec) * invDet;
  if (u < 0 || u > 1) return null;

  const qvec = cross(tvec, e1);
  const v = dot(dir, qvec) * invDet;
  if (v < 0 || u + v > 1) return null;

  const t = dot(e2, qvec) * invDet;
  if (t < 0 || t > 1) return null;

  return add(segA, scale(dir, t));
}

/**
 * Exact closest points (qCap, qTri) between capsule segment [segA, segB]
 * and triangle (v0, v1, v2).
 */
export function closestPointsSegmentTriangle(
  segA: Vec3,
  segB: Vec3,
  v0: Vec3,
  v1: Vec3,
  v2: Vec3
): ClosestPair {
  // 1. Direct intersection check (distance = 0)
  const hit = intersectSegmentTriangle(segA, segB, v0, v1, v2);
  if (hit !== null) {
    return { qCap: hit, qTri: hit, distSq: 0 };
  }

  // 2. Endpoint segA -> triangle
  const triA = closestPointOnTriangle(segA, v0, v1, v2);
  let best: ClosestPair = {
    qCap: segA,
    qTri: triA,
    distSq: distanceSq(segA, triA),
  };

  // 3. Endpoint segB -> triangle
  const triB = closestPointOnTriangle(segB, v0, v1, v2);
  const distSqB = distanceSq(segB, triB);
  if (distSqB < best.distSq) {
    best = { qCap: segB, qTri: triB, distSq: distSqB };
  }

  // 4. Segment -> 3 triangle edges
  const e0 = closestPointsSegmentSegment(segA, segB, v0, v1);
  if (e0.distSq < best.distSq) best = e0;

  const e1 = closestPointsSegmentSegment(segA, segB, v1, v2);
  if (e1.distSq < best.distSq) best = e1;

  const e2 = closestPointsSegmentSegment(segA, segB, v2, v0);
  if (e2.distSq < best.distSq) best = e2;

  return best;
}
