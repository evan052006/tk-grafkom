import { type Vec3, vec3, min, max } from '../math/vec3';

export interface AABB {
  min: Vec3;
  max: Vec3;
}

export interface Triangle {
  v0: Vec3;
  v1: Vec3;
  v2: Vec3;
}

export interface BVHNode {
  bounds: AABB;
  left: number;      // -1 if leaf
  right: number;     // -1 if leaf
  firstPrim: number; // start offset in primIndices
  primCount: number; // > 0 if leaf, 0 if internal
}

const NUM_BINS = 12;
const MAX_LEAF_PRIMS = 4;
const C_TRAV = 1.0;
const C_TRI = 1.0;

export function createEmptyAABB(): AABB {
  return {
    min: vec3(Infinity, Infinity, Infinity),
    max: vec3(-Infinity, -Infinity, -Infinity),
  };
}

export function aabbExpandPoint(box: AABB, p: Vec3): void {
  if (p.x < box.min.x) box.min.x = p.x;
  if (p.y < box.min.y) box.min.y = p.y;
  if (p.z < box.min.z) box.min.z = p.z;
  if (p.x > box.max.x) box.max.x = p.x;
  if (p.y > box.max.y) box.max.y = p.y;
  if (p.z > box.max.z) box.max.z = p.z;
}

export function aabbExpandAABB(target: AABB, other: AABB): void {
  if (other.min.x < target.min.x) target.min.x = other.min.x;
  if (other.min.y < target.min.y) target.min.y = other.min.y;
  if (other.min.z < target.min.z) target.min.z = other.min.z;
  if (other.max.x > target.max.x) target.max.x = other.max.x;
  if (other.max.y > target.max.y) target.max.y = other.max.y;
  if (other.max.z > target.max.z) target.max.z = other.max.z;
}

export function aabbSurfaceArea(box: AABB): number {
  const dx = box.max.x - box.min.x;
  const dy = box.max.y - box.min.y;
  const dz = box.max.z - box.min.z;
  if (dx < 0 || dy < 0 || dz < 0) return 0;
  return 2 * (dx * dy + dy * dz + dz * dx);
}

export function aabbOverlaps(a: AABB, b: AABB): boolean {
  return (
    a.min.x <= b.max.x && a.max.x >= b.min.x &&
    a.min.y <= b.max.y && a.max.y >= b.min.y &&
    a.min.z <= b.max.z && a.max.z >= b.min.z
  );
}

export function triangleAABB(tri: Triangle): AABB {
  return {
    min: min(min(tri.v0, tri.v1), tri.v2),
    max: max(max(tri.v0, tri.v1), tri.v2),
  };
}

function getAxis(v: Vec3, axis: 0 | 1 | 2): number {
  return axis === 0 ? v.x : axis === 1 ? v.y : v.z;
}

export class SahBvh {
  readonly nodes: BVHNode[] = [];
  readonly primIndices: Int32Array;
  private readonly primAABBs: AABB[];
  private readonly primCentroids: Vec3[];
  private readonly stack = new Int32Array(64);

  constructor(triangles: readonly Triangle[]) {
    const n = triangles.length;
    this.primIndices = new Int32Array(n);
    this.primAABBs = new Array<AABB>(n);
    this.primCentroids = new Array<Vec3>(n);

    for (let i = 0; i < n; i++) {
      this.primIndices[i] = i;
      const box = triangleAABB(triangles[i]);
      this.primAABBs[i] = box;
      this.primCentroids[i] = {
        x: 0.5 * (box.min.x + box.max.x),
        y: 0.5 * (box.min.y + box.max.y),
        z: 0.5 * (box.min.z + box.max.z),
      };
    }

    if (n > 0) {
      this.buildNode(0, n);
    }
  }

  private buildNode(first: number, count: number): number {
    const nodeIdx = this.nodes.length;
    const bounds = createEmptyAABB();
    const centroidBounds = createEmptyAABB();

    for (let i = first; i < first + count; i++) {
      const idx = this.primIndices[i];
      aabbExpandAABB(bounds, this.primAABBs[idx]);
      aabbExpandPoint(centroidBounds, this.primCentroids[idx]);
    }

    const node: BVHNode = {
      bounds,
      left: -1,
      right: -1,
      firstPrim: first,
      primCount: count,
    };
    this.nodes.push(node);

    // Leaf termination: |P| <= 4
    if (count <= MAX_LEAF_PRIMS) return nodeIdx;

    const parentArea = aabbSurfaceArea(bounds);
    if (parentArea <= 1e-12) return nodeIdx;

    // 12-Bin SAH split search across X, Y, Z
    let bestAxis: 0 | 1 | 2 = 0;
    let bestSplitPos = 0;
    let bestCost = count * C_TRI; // Cost of not splitting

    for (let axis = 0 as 0 | 1 | 2; axis < 3; axis = (axis + 1) as 0 | 1 | 2) {
      const cMin = getAxis(centroidBounds.min, axis);
      const cMax = getAxis(centroidBounds.max, axis);
      const extent = cMax - cMin;
      if (extent <= 1e-9) continue;

      const binCounts = new Int32Array(NUM_BINS);
      const binBounds: AABB[] = Array.from({ length: NUM_BINS }, createEmptyAABB);
      const invExtent = NUM_BINS / extent;

      for (let i = first; i < first + count; i++) {
        const idx = this.primIndices[i];
        const c = getAxis(this.primCentroids[idx], axis);
        let b = Math.floor((c - cMin) * invExtent);
        if (b >= NUM_BINS) b = NUM_BINS - 1;
        else if (b < 0) b = 0;

        binCounts[b]++;
        aabbExpandAABB(binBounds[b], this.primAABBs[idx]);
      }

      // Prefix sweep (left -> right) and suffix sweep (right -> left)
      const leftArea = new Float64Array(NUM_BINS - 1);
      const leftCount = new Int32Array(NUM_BINS - 1);
      const leftBox = createEmptyAABB();
      let leftSum = 0;

      for (let i = 0; i < NUM_BINS - 1; i++) {
        leftSum += binCounts[i];
        leftCount[i] = leftSum;
        if (binCounts[i] > 0) aabbExpandAABB(leftBox, binBounds[i]);
        leftArea[i] = leftSum > 0 ? aabbSurfaceArea(leftBox) : 0;
      }

      const rightBox = createEmptyAABB();
      let rightSum = 0;

      for (let i = NUM_BINS - 1; i > 0; i--) {
        rightSum += binCounts[i];
        if (binCounts[i] > 0) aabbExpandAABB(rightBox, binBounds[i]);
        const rightArea = rightSum > 0 ? aabbSurfaceArea(rightBox) : 0;

        const lCount = leftCount[i - 1];
        if (lCount === 0 || rightSum === 0) continue;

        const cost =
          C_TRAV +
          ((leftArea[i - 1] * lCount + rightArea * rightSum) / parentArea) * C_TRI;

        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplitPos = cMin + (i * extent) / NUM_BINS;
        }
      }
    }

    // Leaf termination: best SAH cost >= |P|
    if (bestCost >= count * C_TRI) return nodeIdx;

    // In-place partition of primIndices[first .. first + count - 1]
    let i = first;
    let j = first + count - 1;
    while (i <= j) {
      if (getAxis(this.primCentroids[this.primIndices[i]], bestAxis) < bestSplitPos) {
        i++;
      } else {
        const tmp = this.primIndices[i];
        this.primIndices[i] = this.primIndices[j];
        this.primIndices[j] = tmp;
        j--;
      }
    }

    const leftCount = i - first;
    if (leftCount === 0 || leftCount === count) return nodeIdx;

    // Convert to internal node and build children
    node.primCount = 0;
    node.left = this.buildNode(first, leftCount);
    node.right = this.buildNode(i, count - leftCount);

    return nodeIdx;
  }

  /**
   * Iterative stack traversal returning candidate triangle indices
   * whose leaf AABBs overlap `query`.
   * Optionally records visited node indices for M1 debug overlays.
   */
  queryAABB(
    query: AABB,
    outIndices: number[] = [],
    outVisitedNodes?: number[]
  ): number[] {
    outIndices.length = 0;
    if (outVisitedNodes) outVisitedNodes.length = 0;
    if (this.nodes.length === 0) return outIndices;

    let sp = 0;
    this.stack[sp++] = 0;

    while (sp > 0) {
      const nodeIdx = this.stack[--sp];
      const node = this.nodes[nodeIdx];

      if (!aabbOverlaps(node.bounds, query)) continue;
      if (outVisitedNodes) outVisitedNodes.push(nodeIdx);

      if (node.primCount > 0) {
        const end = node.firstPrim + node.primCount;
        for (let i = node.firstPrim; i < end; i++) {
          const triIdx = this.primIndices[i];
          if (aabbOverlaps(this.primAABBs[triIdx], query)) {
            outIndices.push(triIdx);
          }
        }
      } else {
        // Push children onto fixed-size stack
        if (node.right !== -1) this.stack[sp++] = node.right;
        if (node.left !== -1) this.stack[sp++] = node.left;
      }
    }

    return outIndices;
  }

  /** Approximate memory footprint in bytes (for telemetry metric). */
  estimateMemoryBytes(): number {
    // ~64 bytes per BVHNode object + 4 bytes per Int32 index
    return this.nodes.length * 64 + this.primIndices.byteLength + this.stack.byteLength;
  }
}
