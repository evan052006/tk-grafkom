import { describe, expect, test } from 'vitest';
import { vec3 } from '../src/core/math/vec3';
import { Mulberry32 } from '../src/core/math/prng';
import {
  SahBvh,
  aabbOverlaps,
  aabbSurfaceArea,
  triangleAABB,
  type AABB,
  type Triangle,
} from '../src/core/geometry/bvhSah';

function randomTriangles(count: number, seed: number): Triangle[] {
  const rng = new Mulberry32(seed);
  const tris: Triangle[] = [];
  for (let i = 0; i < count; i++) {
    const cx = rng.uniform(-5, 5);
    const cy = rng.uniform(0, 3);
    const cz = rng.uniform(-5, 5);
    tris.push({
      v0: vec3(cx + rng.uniform(-0.3, 0.3), cy + rng.uniform(-0.3, 0.3), cz + rng.uniform(-0.3, 0.3)),
      v1: vec3(cx + rng.uniform(-0.3, 0.3), cy + rng.uniform(-0.3, 0.3), cz + rng.uniform(-0.3, 0.3)),
      v2: vec3(cx + rng.uniform(-0.3, 0.3), cy + rng.uniform(-0.3, 0.3), cz + rng.uniform(-0.3, 0.3)),
    });
  }
  return tris;
}

describe('SahBvh (12-bin SAH BVH)', () => {
  test('AABB helpers and empty / small mesh (<= 4 tris) leaf termination', () => {
    const boxA: AABB = { min: vec3(0, 0, 0), max: vec3(2, 3, 4) };
    const boxB: AABB = { min: vec3(2, 3, 4), max: vec3(5, 5, 5) }; // touching boundary
    const boxC: AABB = { min: vec3(2.1, 0, 0), max: vec3(3, 1, 1) };

    expect(aabbSurfaceArea(boxA)).toBe(52); // 2*(6 + 12 + 8)
    expect(aabbOverlaps(boxA, boxB)).toBe(true);
    expect(aabbOverlaps(boxA, boxC)).toBe(false);

    // Empty mesh
    const emptyBvh = new SahBvh([]);
    expect(emptyBvh.nodes.length).toBe(0);
    expect(emptyBvh.queryAABB(boxA)).toEqual([]);

    // <= 4 triangles must stay a single leaf node
    const smallBvh = new SahBvh(randomTriangles(4, 101));
    expect(smallBvh.nodes.length).toBe(1);
    expect(smallBvh.nodes[0].primCount).toBe(4);
  });

  test('Phase 1 Verification: queryAABB matches brute-force 100% across 100 random queries', () => {
    const tris = randomTriangles(600, 421337);
    const triBoxes = tris.map(triangleAABB);
    const bvh = new SahBvh(tris);

    expect(bvh.nodes.length).toBeGreaterThan(1);
    expect(bvh.estimateMemoryBytes()).toBeGreaterThan(0);

    const rng = new Mulberry32(999);
    const bvhHits: number[] = [];
    const visited: number[] = [];
    let totalVisited = 0;

    for (let q = 0; q < 100; q++) {
      const x0 = rng.uniform(-6, 6);
      const y0 = rng.uniform(-1, 4);
      const z0 = rng.uniform(-6, 6);
      const query: AABB = {
        min: vec3(x0, y0, z0),
        max: vec3(x0 + rng.uniform(0.1, 1.5), y0 + rng.uniform(0.1, 1.5), z0 + rng.uniform(0.1, 1.5)),
      };

      bvh.queryAABB(query, bvhHits, visited);
      bvhHits.sort((a, b) => a - b);
      totalVisited += visited.length;

      const bruteHits: number[] = [];
      for (let i = 0; i < tris.length; i++) {
        if (aabbOverlaps(triBoxes[i], query)) bruteHits.push(i);
      }

      expect(bvhHits).toEqual(bruteHits);
    }

    // Confirm SAH tree actually prunes nodes rather than scanning the whole tree
    expect(totalVisited / 100).toBeLessThan(bvh.nodes.length * 0.25);
  });

  test('handles degenerate triangles with identical centroids without infinite recursion', () => {
    const tri: Triangle = { v0: vec3(0, 0, 0), v1: vec3(1, 0, 0), v2: vec3(0, 1, 0) };
    const identicalTris = Array.from({ length: 20 }, () => tri);

    const bvh = new SahBvh(identicalTris);
    expect(bvh.nodes.length).toBe(1);
    expect(bvh.nodes[0].primCount).toBe(20);

    const hits = bvh.queryAABB({ min: vec3(-1, -1, -1), max: vec3(2, 2, 2) });
    expect(hits.length).toBe(20);
  });

  test('is 100% deterministic across repeated builds', () => {
    const tris = randomTriangles(200, 777);
    const bvhA = new SahBvh(tris);
    const bvhB = new SahBvh(tris);

    expect(bvhA.nodes).toEqual(bvhB.nodes);
    expect(Array.from(bvhA.primIndices)).toEqual(Array.from(bvhB.primIndices));
  });
});
