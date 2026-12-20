import {
  type Vec3,
  vec3,
  ZERO,
  add,
  sub,
  scale,
  cross,
  dot,
  normalize,
  rotateY,
} from '../math/vec3';
import { SahBvh, type AABB, type Triangle } from '../geometry/bvhSah';
import { closestPointsSegmentTriangle } from '../geometry/voronoiTriangle';
import {
  DEFAULT_DOOR_CONFIG,
  worldToHingeLocal,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import {
  type ICollisionSolver3D,
  type SolverInput3D,
  type CollisionResult3D,
  createNoCollisionResult,
} from './solverInterface';

const GS_ITERATIONS = 4;

/** Appends a subdivided axis-aligned box to `tris` with outward CCW winding. */
function appendSubdividedBox(
  tris: Triangle[],
  minP: Vec3,
  maxP: Vec3,
  nx: number,
  ny: number,
  nz: number
): void {
  const pushQuad = (a: Vec3, b: Vec3, c: Vec3, d: Vec3) => {
    tris.push({ v0: a, v1: b, v2: c }, { v0: a, v1: c, v2: d });
  };

  const lx = maxP.x - minP.x;
  const ly = maxP.y - minP.y;
  const lz = maxP.z - minP.z;

  // +Z and -Z faces
  for (let ix = 0; ix < nx; ix++) {
    const x0 = minP.x + (ix / nx) * lx;
    const x1 = minP.x + ((ix + 1) / nx) * lx;
    for (let iy = 0; iy < ny; iy++) {
      const y0 = minP.y + (iy / ny) * ly;
      const y1 = minP.y + ((iy + 1) / ny) * ly;
      pushQuad(vec3(x0, y0, maxP.z), vec3(x1, y0, maxP.z), vec3(x1, y1, maxP.z), vec3(x0, y1, maxP.z));
      pushQuad(vec3(x1, y0, minP.z), vec3(x0, y0, minP.z), vec3(x0, y1, minP.z), vec3(x1, y1, minP.z));
    }
  }

  // +X and -X faces
  for (let iy = 0; iy < ny; iy++) {
    const y0 = minP.y + (iy / ny) * ly;
    const y1 = minP.y + ((iy + 1) / ny) * ly;
    for (let iz = 0; iz < nz; iz++) {
      const z0 = minP.z + (iz / nz) * lz;
      const z1 = minP.z + ((iz + 1) / nz) * lz;
      pushQuad(vec3(maxP.x, y0, z1), vec3(maxP.x, y0, z0), vec3(maxP.x, y1, z0), vec3(maxP.x, y1, z1));
      pushQuad(vec3(minP.x, y0, z0), vec3(minP.x, y0, z1), vec3(minP.x, y1, z1), vec3(minP.x, y1, z0));
    }
  }

  // +Y and -Y faces
  for (let ix = 0; ix < nx; ix++) {
    const x0 = minP.x + (ix / nx) * lx;
    const x1 = minP.x + ((ix + 1) / nx) * lx;
    for (let iz = 0; iz < nz; iz++) {
      const z0 = minP.z + (iz / nz) * lz;
      const z1 = minP.z + ((iz + 1) / nz) * lz;
      pushQuad(vec3(x0, maxP.y, z1), vec3(x1, maxP.y, z1), vec3(x1, maxP.y, z0), vec3(x0, maxP.y, z0));
      pushQuad(vec3(x0, minP.y, z0), vec3(x1, minP.y, z0), vec3(x1, minP.y, z1), vec3(x0, minP.y, z1));
    }
  }
}

/** Appends a closed cylinder along either 'x' or 'y' axis to `tris`. */
function appendCylinder(
  tris: Triangle[],
  center: Vec3,
  radius: number,
  length: number,
  axis: 'x' | 'y',
  radialSegs: number,
  heightSegs: number
): void {
  const half = length * 0.5;
  const ringPoint = (u: number, h: number): Vec3 => {
    const ang = (u / radialSegs) * Math.PI * 2;
    const c = Math.cos(ang) * radius;
    const s = Math.sin(ang) * radius;
    return axis === 'y'
      ? vec3(center.x + c, center.y + h, center.z + s)
      : vec3(center.x + h, center.y + c, center.z + s);
  };

  for (let ih = 0; ih < heightSegs; ih++) {
    const h0 = -half + (ih / heightSegs) * length;
    const h1 = -half + ((ih + 1) / heightSegs) * length;
    for (let ir = 0; ir < radialSegs; ir++) {
      const p00 = ringPoint(ir, h0);
      const p10 = ringPoint(ir + 1, h0);
      const p11 = ringPoint(ir + 1, h1);
      const p01 = ringPoint(ir, h1);
      tris.push({ v0: p00, v1: p10, v2: p11 }, { v0: p00, v1: p11, v2: p01 });
    }
  }

  // End caps
  const capMin = axis === 'y' ? vec3(center.x, center.y - half, center.z) : vec3(center.x - half, center.y, center.z);
  const capMax = axis === 'y' ? vec3(center.x, center.y + half, center.z) : vec3(center.x + half, center.y, center.z);
  for (let ir = 0; ir < radialSegs; ir++) {
    tris.push({ v0: capMin, v1: ringPoint(ir + 1, -half), v2: ringPoint(ir, -half) });
    tris.push({ v0: capMax, v1: ringPoint(ir, half), v2: ringPoint(ir + 1, half) });
  }
}

/**
 * Generates the composite 3D door triangle mesh in hinge-local space.
 * Default resolution (~1,152 tris) matches Section 7.3 benchmark target (~1,200 tris).
 */
export function buildCompositeDoorMesh(
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  detailScale = 1
): Triangle[] {
  const tris: Triangle[] = [];
  const halfT = config.thickness * 0.5;

  // 1. Door leaf: X in [0, W], Y in [0, H], Z in [-T/2, +T/2]
  const nx = Math.max(2, Math.round(10 * detailScale));
  const ny = Math.max(2, Math.round(18 * detailScale));
  const nz = Math.max(1, Math.round(2 * detailScale));
  appendSubdividedBox(
    tris,
    vec3(0, 0, -halfT),
    vec3(config.width, config.height, halfT),
    nx,
    ny,
    nz
  );

  // 2. Front & back lever handles
  const hxCenter = config.handlePosXRatio * config.width - config.handleLength * 0.5;
  const radialSegs = Math.max(8, Math.round(12 * detailScale));
  const handleSegs = Math.max(2, Math.round(4 * detailScale));
  appendCylinder(
    tris,
    vec3(hxCenter, config.handlePosY, config.handleOffsetZ),
    config.handleRadius,
    config.handleLength,
    'x',
    radialSegs,
    handleSegs
  );
  appendCylinder(
    tris,
    vec3(hxCenter, config.handlePosY, -config.handleOffsetZ),
    config.handleRadius,
    config.handleLength,
    'x',
    radialSegs,
    handleSegs
  );

  // 3. Cylindrical hinge post along X = 0, Z = 0
  const hingeSegs = Math.max(4, Math.round(10 * detailScale));
  appendCylinder(
    tris,
    vec3(0, config.height * 0.5, 0),
    config.hingeRadius,
    config.height,
    'y',
    radialSegs,
    hingeSegs
  );

  return tris;
}

export class DcdMeshBvhSolver implements ICollisionSolver3D {
  readonly id = 'DCD_MESH_BVH' as const;
  readonly triangles: Triangle[];
  readonly bvh: SahBvh;
  private readonly config: DoorGeometryConfig;

  // Reusable scratch buffers to minimize per-tick GC allocations
  private readonly candidateTris: number[] = [];
  private readonly visitedNodes: number[] = [];

  constructor(config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG, detailScale = 1) {
    this.config = config;
    this.triangles = buildCompositeDoorMesh(config, detailScale);
    this.bvh = new SahBvh(this.triangles);
  }

  getTriangleCount(): number {
    return this.triangles.length;
  }

  estimateMemoryBytes(): number {
    // 9 floats (72 bytes) per triangle + BVH footprint
    return this.triangles.length * 72 + this.bvh.estimateMemoryBytes();
  }

  solve(input: SolverInput3D): CollisionResult3D {
    const theta = input.currDoorAngle;
    const capsules = input.currCapsules;

    let totalDelta: Vec3 = { ...ZERO };
    let collided = false;
    let maxPenetration = 0;
    let bestNormalWorld: Vec3 = { ...ZERO };
    let bestContactWorld: Vec3 | null = null;
    let bestTriNormalWorld: Vec3 | undefined;
    let lastVisitedNodes: number[] = [];
    let iterationsUsed = 0;

    for (let iter = 0; iter < GS_ITERATIONS; iter++) {
      iterationsUsed = iter + 1;
      let iterCollided = false;

      for (let cIdx = 0; cIdx < capsules.length; cIdx++) {
        const cap = capsules[cIdx];
        const aWorld = add(cap.a, totalDelta);
        const bWorld = add(cap.b, totalDelta);

        const aLocal = worldToHingeLocal(aWorld, theta, this.config);
        const bLocal = worldToHingeLocal(bWorld, theta, this.config);

        const queryBox: AABB = {
          min: vec3(
            Math.min(aLocal.x, bLocal.x) - cap.radius,
            Math.min(aLocal.y, bLocal.y) - cap.radius,
            Math.min(aLocal.z, bLocal.z) - cap.radius
          ),
          max: vec3(
            Math.max(aLocal.x, bLocal.x) + cap.radius,
            Math.max(aLocal.y, bLocal.y) + cap.radius,
            Math.max(aLocal.z, bLocal.z) + cap.radius
          ),
        };

        this.bvh.queryAABB(queryBox, this.candidateTris, this.visitedNodes);
        if (iter === 0 && this.visitedNodes.length > 0) {
          lastVisitedNodes = this.visitedNodes.slice();
        }

        // Find deepest penetration among candidate triangles for this capsule
        let deepestPen = 0;
        let pushNormalLocal: Vec3 = ZERO;
        let contactLocal: Vec3 = ZERO;
        let triNormalLocal: Vec3 = ZERO;

        for (let t = 0; t < this.candidateTris.length; t++) {
          const tri = this.triangles[this.candidateTris[t]];
          const pair = closestPointsSegmentTriangle(aLocal, bLocal, tri.v0, tri.v1, tri.v2);
          const dist = Math.sqrt(pair.distSq);

          if (dist < cap.radius) {
            const pen = cap.radius - dist;
            if (pen > deepestPen) {
              deepestPen = pen;
              contactLocal = pair.qTri;

              const faceN = normalize(cross(sub(tri.v1, tri.v0), sub(tri.v2, tri.v0)));
              triNormalLocal = faceN;

              if (dist > 1e-8) {
                pushNormalLocal = scale(sub(pair.qCap, pair.qTri), 1 / dist);
              } else {
                // Segment pierces triangle: fall back to outward face normal
                const mid = scale(add(aLocal, bLocal), 0.5);
                pushNormalLocal = dot(sub(mid, pair.qTri), faceN) >= 0 ? faceN : scale(faceN, -1);
              }
            }
          }
        }

        if (deepestPen > 0) {
          iterCollided = true;
          collided = true;

          const normalWorld = rotateY(pushNormalLocal, theta);
          totalDelta = add(totalDelta, scale(normalWorld, deepestPen));

          if (deepestPen > maxPenetration) {
            maxPenetration = deepestPen;
            bestNormalWorld = normalWorld;
            bestContactWorld = add(this.config.hingePos, rotateY(contactLocal, theta));
            bestTriNormalWorld = rotateY(triNormalLocal, theta);
          }
        }
      }

      if (!iterCollided) break;
    }

    if (!collided) {
      return createNoCollisionResult(theta, iterationsUsed, {
        bvhVisitedNodes: lastVisitedNodes,
      });
    }

    const resolvedDoorAngle =
      input.blockingMode === 'HARD_BLOCK' ? input.prevDoorAngle : theta;

    return {
      collided: true,
      resolvedRootDelta: totalDelta,
      resolvedDoorAngle,
      penetrationDepth: maxPenetration,
      contactNormal: bestNormalWorld,
      contactPoint: bestContactWorld,
      toi: 1.0,
      iterationsUsed,
      computeTimeUs: 0,
      debugPayload: {
        bvhVisitedNodes: lastVisitedNodes,
        closestTriNormal: bestTriNormalWorld,
      },
    };
  }
}
