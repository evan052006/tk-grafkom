import * as THREE from 'three';
import { type Vec3, length, normalize } from '../core/math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  type DoorGeometryConfig,
} from '../core/geometry/compositeDoorSdf';
import {
  DcdMeshBvhSolver,
  buildCompositeDoorMesh,
} from '../core/solvers/dcdMeshBvh';
import { evalSvsdfGradientWorld } from '../core/solvers/implicitSvsdf';
import { createSolver } from '../core/solvers/solverFactory';
import type {
  BlockingMode,
  CollisionResult3D,
  ICollisionSolver3D,
  SolverId,
} from '../core/solvers/solverInterface';
import { playerCapsules, type PlayerState } from '../core/simulation/playerSim';
import svsdfRaymarchFrag from './shaders/svsdfRaymarch.frag?raw';
import sdfIsolineFrag from './shaders/sdfIsoline.frag?raw';

const WORLD_POS_VERT = /* glsl */ `
out vec3 vWorldPos;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPosition.xyz;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
}
`;

// Pre-allocated capacities (zero per-frame GPU buffer reallocation)
const MAX_BVH_BOXES = 128;
const VERTS_PER_BOX = 24; // 12 edges * 2 endpoints
const MAX_LOCAL_OPT_MARKERS = 24;
const MAX_CONTACT_ARROWS = 8;
const SECTOR_SEGMENTS = 32;
const GRAD_RING_SAMPLES = 16;
const VERTS_PER_ARROW = 6; // shaft (2) + 2 chevron fins (4)
const DOOR_PROBE_GATE_DIST = 2.2;

/** Computes the world-space AABB enclosing a composite door's full swept volume. */
export function computeSvsdfProxyBounds(
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): { min: THREE.Vector3; max: THREE.Vector3 } {
  const rSweep =
    Math.hypot(config.width, config.thickness * 0.5) +
    config.handleOffsetZ +
    config.handleRadius +
    0.16;
  return {
    min: new THREE.Vector3(
      config.hingePos.x - rSweep,
      config.hingePos.y - 0.05,
      config.hingePos.z - rSweep
    ),
    max: new THREE.Vector3(
      config.hingePos.x + rSweep,
      config.hingePos.y + config.height + 0.15,
      config.hingePos.z + rSweep
    ),
  };
}

const _camDir = new THREE.Vector3();

/** Writes a wireframe AABB (12 line segments = 24 vertices) into a pre-allocated Float32Array. */
function appendBoxWireframe(
  arr: Float32Array,
  vertOffset: number,
  min: Vec3,
  max: Vec3
): number {
  const x0 = min.x, y0 = min.y, z0 = min.z;
  const x1 = max.x, y1 = max.y, z1 = max.z;
  let o = vertOffset * 3;
  const seg = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number
  ) => {
    arr[o++] = ax; arr[o++] = ay; arr[o++] = az;
    arr[o++] = bx; arr[o++] = by; arr[o++] = bz;
  };
  // Bottom rectangle
  seg(x0, y0, z0, x1, y0, z0);
  seg(x1, y0, z0, x1, y0, z1);
  seg(x1, y0, z1, x0, y0, z1);
  seg(x0, y0, z1, x0, y0, z0);
  // Top rectangle
  seg(x0, y1, z0, x1, y1, z0);
  seg(x1, y1, z0, x1, y1, z1);
  seg(x1, y1, z1, x0, y1, z1);
  seg(x0, y1, z1, x0, y1, z0);
  // Vertical pillars
  seg(x0, y0, z0, x0, y1, z0);
  seg(x1, y0, z0, x1, y1, z0);
  seg(x1, y0, z1, x1, y1, z1);
  seg(x0, y0, z1, x0, y1, z1);
  return vertOffset + VERTS_PER_BOX;
}

/** Writes a 3D directional arrow (shaft + 2 chevron fins = 6 vertices) into a Float32Array. */
function appendArrowSegments(
  arr: Float32Array,
  vertOffset: number,
  origin: Vec3,
  dir: Vec3,
  arrowLen: number
): number {
  const dLen = length(dir);
  if (dLen <= 1e-8 || arrowLen <= 1e-6) return vertOffset;
  const nx = dir.x / dLen;
  const ny = dir.y / dLen;
  const nz = dir.z / dLen;

  const tipX = origin.x + nx * arrowLen;
  const tipY = origin.y + ny * arrowLen;
  const tipZ = origin.z + nz * arrowLen;

  // Orthonormal side vector perpendicular to arrow direction
  let sx = -nz;
  let sy = 0;
  let sz = nx;
  let sLen = Math.hypot(sx, sy, sz);
  if (sLen < 1e-5) {
    sx = 1;
    sy = 0;
    sz = 0;
    sLen = 1;
  } else {
    sx /= sLen;
    sz /= sLen;
  }

  const headBack = arrowLen * 0.28;
  const headHalfW = arrowLen * 0.16;
  const bx = tipX - nx * headBack;
  const by = tipY - ny * headBack;
  const bz = tipZ - nz * headBack;

  let o = vertOffset * 3;
  // Shaft
  arr[o++] = origin.x; arr[o++] = origin.y; arr[o++] = origin.z;
  arr[o++] = tipX;     arr[o++] = tipY;     arr[o++] = tipZ;
  // Fin 1
  arr[o++] = tipX; arr[o++] = tipY; arr[o++] = tipZ;
  arr[o++] = bx + sx * headHalfW; arr[o++] = by + sy * headHalfW; arr[o++] = bz + sz * headHalfW;
  // Fin 2
  arr[o++] = tipX; arr[o++] = tipY; arr[o++] = tipZ;
  arr[o++] = bx - sx * headHalfW; arr[o++] = by - sy * headHalfW; arr[o++] = bz - sz * headHalfW;
  return vertOffset + VERTS_PER_ARROW;
}

/**
 * Isolated read-only presentation probe: runs a separate solver instance purely
 * to populate DebugPayload3D when the door is static (`lastEvents.doorContacts` is null).
 * Guarantees zero edits and zero side-effects on `src/core/` simulation state.
 */
export class PresentationDebugProbe {
  private solverId: SolverId;
  private solver: ICollisionSolver3D;
  private readonly solverCache = new Map<SolverId, ICollisionSolver3D>();
  private readonly config: DoorGeometryConfig;

  constructor(
    initialSolverId: SolverId,
    config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
  ) {
    this.solverId = initialSolverId;
    this.config = config;
    this.solver = createSolver(initialSolverId, config);
    this.solverCache.set(initialSolverId, this.solver);
  }

  setSolver(id: SolverId): void {
    if (this.solverId === id) return;
    this.solverId = id;
    let cached = this.solverCache.get(id);
    if (!cached) {
      cached = createSolver(id, this.config);
      this.solverCache.set(id, cached);
    }
    this.solver = cached;
  }

  getSolver(): ICollisionSolver3D {
    return this.solver;
  }

  getSolverId(): SolverId {
    return this.solverId;
  }

  /**
   * Returns per-player CollisionResult3D for visual debug overlays:
   * - Prefers authoritative `serverDoorContacts[i]` when present (door sweep).
   * - Falls back to read-only probe when player `i` is near the door during static ticks.
   */
  resolveContacts(params: {
    solverId: SolverId;
    serverDoorContacts: (CollisionResult3D | null)[];
    prevPlayers: PlayerState[];
    currPlayers: PlayerState[];
    prevDoorAngle: number;
    currDoorAngle: number;
    dt: number;
    blockingMode: BlockingMode;
  }): (CollisionResult3D | null)[] {
    this.setSolver(params.solverId);
    const out: (CollisionResult3D | null)[] = new Array(params.currPlayers.length).fill(null);

    for (let i = 0; i < params.currPlayers.length; i++) {
      const serverContact = params.serverDoorContacts[i] ?? null;
      if (serverContact) {
        out[i] = serverContact;
        continue;
      }

      const curr = params.currPlayers[i];
      const prev = params.prevPlayers[i] ?? curr;
      const hx = this.config.hingePos.x;
      const hz = this.config.hingePos.z;
      const travel = Math.hypot(curr.pos.x - prev.pos.x, curr.pos.z - prev.pos.z);
      const near =
        Math.min(
          Math.hypot(curr.pos.x - hx, curr.pos.z - hz),
          Math.hypot(prev.pos.x - hx, prev.pos.z - hz)
        ) -
          travel <=
        DOOR_PROBE_GATE_DIST;

      if (!near) continue;

      out[i] = this.solver.solve({
        dt: params.dt,
        prevCapsules: playerCapsules(prev),
        currCapsules: playerCapsules(curr),
        prevDoorAngle: params.prevDoorAngle,
        currDoorAngle: params.currDoorAngle,
        doorAngularVel:
          params.dt > 0 ? (params.currDoorAngle - params.prevDoorAngle) / params.dt : 0,
        blockingMode: params.blockingMode,
      });
    }

    return out;
  }
}

export interface DebugOverlayFrameInput {
  solverId: SolverId;
  enabled: boolean;
  doorAngle: number;
  prevDoorAngle: number;
  sweptThetaMin: number;
  sweptThetaMax: number;
  players: PlayerState[];
  contacts: (CollisionResult3D | null)[];
  /** Optional external/HUD alert flags per player (e.g. high penetration, tunneling, stuck, spike). */
  playerAlerts?: boolean[];
  /** Visual shader corner radius preview (defaults to DEFAULT_DOOR_CONFIG.cornerRadius = 0.01 m). */
  cornerRadiusPreview?: number;
  /** Horizontal slice Y for sdfIsoline.frag (default 1.02 m = handle height). */
  sliceY?: number;
  showHeatmap?: boolean;
  showGradientField?: boolean;
  showM1MeshWireframe?: boolean;
  timeSec: number;
}

/**
 * Method-specific 3D & GPU GLSL debug overlays for M1-M4 + shared alerts.
 * All dynamic geometries are pre-allocated once and updated in-place via `setDrawRange`
 * (zero per-frame GPU buffer allocations).
 */
export class DebugOverlays {
  readonly root = new THREE.Group();
  readonly config: DoorGeometryConfig;

  // Custom GLSL materials (exposed for tests and uniform inspection)
  readonly svsdfMaterial: THREE.ShaderMaterial;
  readonly isolineMaterial: THREE.ShaderMaterial;

  // Main overlay meshes/groups
  readonly svsdfVolumeMesh: THREE.Mesh;
  readonly isolineMesh: THREE.Mesh;
  readonly bvhGroup = new THREE.Group();
  readonly m1MeshWireframe: THREE.LineSegments;
  readonly bvhInternalLines: THREE.LineSegments;
  readonly bvhLeafLines: THREE.LineSegments;
  readonly localOptGroup = new THREE.Group();
  readonly localOptMarkers: THREE.Mesh[] = [];
  readonly ccdGroup = new THREE.Group();
  readonly sweptSectorMesh: THREE.Mesh;
  readonly toiDoorPivot = new THREE.Group();
  readonly toiMarker: THREE.Mesh;
  readonly contactNormalLines: THREE.LineSegments;
  readonly triNormalLines: THREE.LineSegments;
  readonly slideVecLines: THREE.LineSegments;
  readonly svsdfGradLines: THREE.LineSegments;
  readonly alertRings: [THREE.Mesh, THREE.Mesh];

  // Pre-allocated typed buffers
  private readonly bvhInternalBuf = new Float32Array(MAX_BVH_BOXES * VERTS_PER_BOX * 3);
  private readonly bvhLeafBuf = new Float32Array(MAX_BVH_BOXES * VERTS_PER_BOX * 3);
  private readonly sectorVerts = new Float32Array(SECTOR_SEGMENTS * 2 * 3 * 3);
  private readonly contactNormalBuf = new Float32Array(MAX_CONTACT_ARROWS * VERTS_PER_ARROW * 3);
  private readonly triNormalBuf = new Float32Array(MAX_CONTACT_ARROWS * VERTS_PER_ARROW * 3);
  private readonly slideVecBuf = new Float32Array(VERTS_PER_ARROW * 3);
  private readonly svsdfGradBuf = new Float32Array((GRAD_RING_SAMPLES + 2) * VERTS_PER_ARROW * 3);

  // Cached M1 BVH for AABB lookup without touching SimEngine
  private readonly m1ReferenceBvh: DcdMeshBvhSolver;
  private readonly visitedDedup = new Set<number>();

  // Dirty cache for SVSDF gradient field ring
  private lastGradMin = Number.NaN;
  private lastGradMax = Number.NaN;
  private lastGradSliceY = Number.NaN;
  private lastGradContactKey = '';

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];
  private disposed = false;

  constructor(config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG) {
    this.config = config;
    this.root.name = 'debug_overlays';
    this.m1ReferenceBvh = new DcdMeshBvhSolver(config);

    // 1. Custom GLSL 3D Sphere Tracing SVSDF volume proxy box (M4)
    const proxyBounds = computeSvsdfProxyBounds(config);
    const boxSize = new THREE.Vector3().subVectors(proxyBounds.max, proxyBounds.min);
    const boxCenter = new THREE.Vector3().addVectors(proxyBounds.min, proxyBounds.max).multiplyScalar(0.5);
    const svsdfBoxGeo = new THREE.BoxGeometry(boxSize.x, boxSize.y, boxSize.z);
    this.geometries.push(svsdfBoxGeo);

    this.svsdfMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: WORLD_POS_VERT,
      fragmentShader: svsdfRaymarchFrag,
      transparent: true,
      depthWrite: false,
      side: THREE.BackSide,
      uniforms: {
        uThetaMin: { value: 0 },
        uThetaMax: { value: 0 },
        uHingePos: { value: new THREE.Vector3(config.hingePos.x, config.hingePos.y, config.hingePos.z) },
        uDoorHalfExtents: {
          value: new THREE.Vector3(config.width * 0.5, config.height * 0.5, config.thickness * 0.5),
        },
        uCornerRadius: { value: config.cornerRadius },
        uSmoothMinK: { value: config.smoothMinK },
        uHandleLength: { value: config.handleLength },
        uHandleRadius: { value: config.handleRadius },
        uHandlePosXRatio: { value: config.handlePosXRatio },
        uHandlePosY: { value: config.handlePosY },
        uHandleOffsetZ: { value: config.handleOffsetZ },
        uHingeRadius: { value: config.hingeRadius },
        uBoxMin: { value: proxyBounds.min.clone() },
        uBoxMax: { value: proxyBounds.max.clone() },
        uIsOrtho: { value: 0 },
        uCamForward: { value: new THREE.Vector3(0, -1, 0) },
        uOpacity: { value: 0.78 },
        uShowHeatmap: { value: 1 },
        uHasContact: { value: 0 },
        uContactPos: { value: new THREE.Vector3() },
        uPenetrationDepth: { value: 0 },
        uPlayerPos0: { value: new THREE.Vector3(99, 0, 99) },
        uPlayerPos1: { value: new THREE.Vector3(99, 0, 99) },
        uTime: { value: 0 },
      },
    });
    this.materials.push(this.svsdfMaterial);

    this.svsdfVolumeMesh = new THREE.Mesh(svsdfBoxGeo, this.svsdfMaterial);
    this.svsdfVolumeMesh.position.copy(boxCenter);
    this.svsdfVolumeMesh.renderOrder = 20;
    this.svsdfVolumeMesh.visible = false;
    this.root.add(this.svsdfVolumeMesh);

    // 2. Custom GLSL Floor / Slice SDF Isolines plane (M2 static & M4 swept)
    // Sized >= 2*(W + 1.65 m) so sdfIsoline.frag outerFade reaches 0 before plane edges
    const isolineSize = Math.max(5.6, (config.width + 1.8) * 2);
    const isolineGeo = new THREE.PlaneGeometry(isolineSize, isolineSize);
    this.geometries.push(isolineGeo);

    this.isolineMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: WORLD_POS_VERT,
      fragmentShader: sdfIsolineFrag,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTheta: { value: 0 },
        uThetaMin: { value: 0 },
        uThetaMax: { value: 0 },
        uUseSwept: { value: 0 },
        uSliceY: { value: config.handlePosY },
        uHingePos: { value: new THREE.Vector3(config.hingePos.x, config.hingePos.y, config.hingePos.z) },
        uDoorHalfExtents: {
          value: new THREE.Vector3(config.width * 0.5, config.height * 0.5, config.thickness * 0.5),
        },
        uCornerRadius: { value: config.cornerRadius },
        uSmoothMinK: { value: config.smoothMinK },
        uHandleLength: { value: config.handleLength },
        uHandleRadius: { value: config.handleRadius },
        uHandlePosXRatio: { value: config.handlePosXRatio },
        uHandlePosY: { value: config.handlePosY },
        uHandleOffsetZ: { value: config.handleOffsetZ },
        uHingeRadius: { value: config.hingeRadius },
        uOpacity: { value: 0.85 },
        uShowGradientField: { value: 1 },
        uHasContact: { value: 0 },
        uContactPos: { value: new THREE.Vector3() },
        uPenetrationDepth: { value: 0 },
      },
    });
    this.materials.push(this.isolineMaterial);

    this.isolineMesh = new THREE.Mesh(isolineGeo, this.isolineMaterial);
    this.isolineMesh.rotation.x = -Math.PI * 0.5;
    this.isolineMesh.position.set(config.hingePos.x, 0.016, config.hingePos.z);
    this.isolineMesh.renderOrder = 10;
    this.isolineMesh.visible = false;
    this.root.add(this.isolineMesh);

    // 3. M1 SAH-BVH Visited Nodes + Composite Triangle Mesh Wireframe (hinge-local group)
    this.bvhGroup.position.set(config.hingePos.x, config.hingePos.y, config.hingePos.z);
    this.bvhGroup.visible = false;

    const bvhIntGeo = new THREE.BufferGeometry();
    bvhIntGeo.setAttribute('position', new THREE.BufferAttribute(this.bvhInternalBuf, 3));
    bvhIntGeo.setDrawRange(0, 0);
    const bvhIntMat = new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.72 });
    this.geometries.push(bvhIntGeo);
    this.materials.push(bvhIntMat);
    this.bvhInternalLines = new THREE.LineSegments(bvhIntGeo, bvhIntMat);
    this.bvhInternalLines.frustumCulled = false;

    const bvhLeafGeo = new THREE.BufferGeometry();
    bvhLeafGeo.setAttribute('position', new THREE.BufferAttribute(this.bvhLeafBuf, 3));
    bvhLeafGeo.setDrawRange(0, 0);
    const bvhLeafMat = new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.95 });
    this.geometries.push(bvhLeafGeo);
    this.materials.push(bvhLeafMat);
    this.bvhLeafLines = new THREE.LineSegments(bvhLeafGeo, bvhLeafMat);
    this.bvhLeafLines.frustumCulled = false;

    // Static wireframe of M1's procedural ~1,152-triangle composite door mesh
    const tris = buildCompositeDoorMesh(config);
    const meshWireBuf = new Float32Array(tris.length * 6 * 3);
    let mo = 0;
    for (let i = 0; i < tris.length; i++) {
      const { v0, v1, v2 } = tris[i];
      meshWireBuf[mo++] = v0.x; meshWireBuf[mo++] = v0.y; meshWireBuf[mo++] = v0.z;
      meshWireBuf[mo++] = v1.x; meshWireBuf[mo++] = v1.y; meshWireBuf[mo++] = v1.z;
      meshWireBuf[mo++] = v1.x; meshWireBuf[mo++] = v1.y; meshWireBuf[mo++] = v1.z;
      meshWireBuf[mo++] = v2.x; meshWireBuf[mo++] = v2.y; meshWireBuf[mo++] = v2.z;
      meshWireBuf[mo++] = v2.x; meshWireBuf[mo++] = v2.y; meshWireBuf[mo++] = v2.z;
      meshWireBuf[mo++] = v0.x; meshWireBuf[mo++] = v0.y; meshWireBuf[mo++] = v0.z;
    }
    const meshWireGeo = new THREE.BufferGeometry();
    meshWireGeo.setAttribute('position', new THREE.BufferAttribute(meshWireBuf, 3));
    const meshWireMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.28 });
    this.geometries.push(meshWireGeo);
    this.materials.push(meshWireMat);
    this.m1MeshWireframe = new THREE.LineSegments(meshWireGeo, meshWireMat);

    this.bvhGroup.add(this.bvhInternalLines, this.bvhLeafLines, this.m1MeshWireframe);
    this.root.add(this.bvhGroup);

    // 4. M2 Local-Optimization Capsule Bone Points (pooled spheres)
    const optSphereGeo = new THREE.SphereGeometry(0.034, 10, 8);
    const optSphereMat = new THREE.MeshBasicMaterial({ color: 0xfde047 });
    this.geometries.push(optSphereGeo);
    this.materials.push(optSphereMat);
    for (let i = 0; i < MAX_LOCAL_OPT_MARKERS; i++) {
      const m = new THREE.Mesh(optSphereGeo, optSphereMat);
      m.visible = false;
      this.localOptMarkers.push(m);
      this.localOptGroup.add(m);
    }
    this.localOptGroup.visible = false;
    this.root.add(this.localOptGroup);

    // 5. M3 CCD Swept Annular Sector + TOI Ghost Leaf + TOI Contact Marker
    const sectorGeo = new THREE.BufferGeometry();
    sectorGeo.setAttribute('position', new THREE.BufferAttribute(this.sectorVerts, 3));
    sectorGeo.setDrawRange(0, 0);
    const sectorMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.30,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.geometries.push(sectorGeo);
    this.materials.push(sectorMat);
    this.sweptSectorMesh = new THREE.Mesh(sectorGeo, sectorMat);
    this.sweptSectorMesh.frustumCulled = false;
    this.sweptSectorMesh.renderOrder = 12;

    const toiLeafGeo = new THREE.BoxGeometry(config.width, config.height, config.thickness);
    const toiLeafMat = new THREE.MeshBasicMaterial({
      color: 0xfacc15,
      transparent: true,
      opacity: 0.24,
      wireframe: true,
      depthWrite: false,
    });
    this.geometries.push(toiLeafGeo);
    this.materials.push(toiLeafMat);
    const toiLeafMesh = new THREE.Mesh(toiLeafGeo, toiLeafMat);
    toiLeafMesh.position.set(config.width * 0.5, config.height * 0.5, 0);
    this.toiDoorPivot.position.set(config.hingePos.x, config.hingePos.y, config.hingePos.z);
    this.toiDoorPivot.add(toiLeafMesh);
    this.toiDoorPivot.visible = false;

    const toiMarkerGeo = new THREE.SphereGeometry(0.055, 14, 10);
    const toiMarkerMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    this.geometries.push(toiMarkerGeo);
    this.materials.push(toiMarkerMat);
    this.toiMarker = new THREE.Mesh(toiMarkerGeo, toiMarkerMat);
    this.toiMarker.visible = false;

    this.ccdGroup.add(this.sweptSectorMesh, this.toiDoorPivot, this.toiMarker);
    this.ccdGroup.visible = false;
    this.root.add(this.ccdGroup);

    // 6. Directional Vector Overlays (contact normal, M1 closest tri normal, M3 tangential slide, M4 SVSDF gradient field)
    this.contactNormalLines = this.makeDynamicLines(this.contactNormalBuf, 0x4ade80);
    this.triNormalLines = this.makeDynamicLines(this.triNormalBuf, 0x22d3ee);
    this.slideVecLines = this.makeDynamicLines(this.slideVecBuf, 0xfbbf24);
    this.svsdfGradLines = this.makeDynamicLines(this.svsdfGradBuf, 0x67e8f9);
    this.root.add(
      this.contactNormalLines,
      this.triNormalLines,
      this.slideVecLines,
      this.svsdfGradLines
    );

    // 7. Shared Alert Rings (pulsing crimson indicator on penetration / spike / tunneling)
    const alertGeo = new THREE.RingGeometry(0.32, 0.44, 32);
    const alertMat0 = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const alertMat1 = alertMat0.clone();
    this.geometries.push(alertGeo);
    this.materials.push(alertMat0, alertMat1);

    const ring0 = new THREE.Mesh(alertGeo, alertMat0);
    ring0.rotation.x = -Math.PI * 0.5;
    ring0.position.y = 0.025;
    ring0.visible = false;

    const ring1 = new THREE.Mesh(alertGeo, alertMat1);
    ring1.rotation.x = -Math.PI * 0.5;
    ring1.position.y = 0.025;
    ring1.visible = false;

    this.alertRings = [ring0, ring1];
    this.root.add(ring0, ring1);
  }

  private makeDynamicLines(buf: Float32Array, color: number): THREE.LineSegments {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(buf, 3));
    geo.setDrawRange(0, 0);
    const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
    this.geometries.push(geo);
    this.materials.push(mat);
    const lines = new THREE.LineSegments(geo, mat);
    lines.frustumCulled = false;
    lines.renderOrder = 25;
    return lines;
  }

  /**
   * Syncs projection uniforms (`uIsOrtho`, `uCamForward`) immediately before rendering
   * a viewport pass so Perspective and Top-Down Orthographic raymarching stay exact.
   */
  setCameraForShaders(camera: THREE.Camera): void {
    if (this.disposed) return;
    const isOrtho = (camera as THREE.OrthographicCamera).isOrthographicCamera === true;
    this.svsdfMaterial.uniforms.uIsOrtho.value = isOrtho ? 1.0 : 0.0;
    camera.getWorldDirection(_camDir);
    (this.svsdfMaterial.uniforms.uCamForward.value as THREE.Vector3).copy(_camDir);
  }

  setVisible(visible: boolean): void {
    this.root.visible = visible;
  }

  /** Updates all method-specific debug overlays and GPU uniforms in-place (zero allocations). */
  update(input: DebugOverlayFrameInput): void {
    if (this.disposed) return;
    this.root.visible = input.enabled;
    if (!input.enabled) return;

    const thMin = Math.min(input.sweptThetaMin, input.sweptThetaMax);
    const thMax = Math.max(input.sweptThetaMin, input.sweptThetaMax);
    const rho = input.cornerRadiusPreview ?? this.config.cornerRadius;
    const sliceY = input.sliceY ?? this.config.handlePosY;

    // Pick primary contact (deepest colliding contact) for focused markers & shader heatmap
    let primary: CollisionResult3D | null = null;
    for (let i = 0; i < input.contacts.length; i++) {
      const c = input.contacts[i];
      if (!c) continue;
      if (
        !primary ||
        (c.collided && (!primary.collided || c.penetrationDepth > primary.penetrationDepth))
      ) {
        primary = c;
      }
    }

    const hasContact = Boolean(primary?.collided && primary.contactPoint);
    const cp = primary?.contactPoint;
    const penDepth = primary?.collided ? primary.penetrationDepth : 0;

    // Shared alert rings around players
    const pulse = 0.55 + 0.40 * Math.sin(input.timeSec * 10.0);
    for (let i = 0; i < 2; i++) {
      const p = input.players[i];
      const c = input.contacts[i];
      const alert =
        Boolean(input.playerAlerts?.[i]) ||
        Boolean(c?.collided && c.penetrationDepth > 0.02);
      const ring = this.alertRings[i];
      ring.visible = Boolean(p && alert);
      if (p && alert) {
        ring.position.set(p.pos.x, 0.025, p.pos.z);
        (ring.material as THREE.MeshBasicMaterial).opacity = pulse;
      }
    }

    // Contact normal arrows (all methods, capacity-guarded)
    let contactNormVerts = 0;
    const maxContactVerts = MAX_CONTACT_ARROWS * VERTS_PER_ARROW;
    for (let i = 0; i < input.contacts.length; i++) {
      if (contactNormVerts + VERTS_PER_ARROW > maxContactVerts) break;
      const c = input.contacts[i];
      if (c?.collided && c.contactPoint && length(c.contactNormal) > 1e-6) {
        contactNormVerts = appendArrowSegments(
          this.contactNormalBuf,
          contactNormVerts,
          c.contactPoint,
          c.contactNormal,
          0.42
        );
      }
    }
    this.commitLineCount(this.contactNormalLines, contactNormVerts);

    // Toggle method-specific groups cleanly
    const isM1 = input.solverId === 'DCD_MESH_BVH';
    const isM2 = input.solverId === 'SDF_LOCAL_OPT_XPBD';
    const isM3 = input.solverId === 'CCD_CA_TOI';
    const isM4 = input.solverId === 'IMPLICIT_SVSDF';

    this.bvhGroup.visible = isM1;
    this.triNormalLines.visible = isM1;
    this.localOptGroup.visible = isM2;
    this.ccdGroup.visible = isM3;
    this.slideVecLines.visible = isM3;
    this.svsdfVolumeMesh.visible = isM4;
    this.svsdfGradLines.visible = isM4;
    this.isolineMesh.visible = isM2 || isM4;

    if (isM1) {
      this.updateM1Bvh(input.doorAngle, input.contacts, input.showM1MeshWireframe ?? true);
    }
    if (isM2) {
      this.updateM2LocalOpt(input.contacts);
    }
    if (isM3) {
      this.updateM3Ccd(thMin, thMax, input.prevDoorAngle, input.doorAngle, primary);
    }
    if (isM2 || isM4) {
      this.updateIsolineUniforms(
        input.doorAngle,
        thMin,
        thMax,
        isM4,
        sliceY,
        rho,
        input.showGradientField ?? true,
        hasContact,
        cp,
        penDepth
      );
    }
    if (isM4) {
      this.updateM4Svsdf(
        thMin,
        thMax,
        sliceY,
        rho,
        input.showHeatmap ?? true,
        hasContact,
        cp,
        penDepth,
        input.players,
        primary,
        input.timeSec
      );
    }
  }

  private updateM1Bvh(
    doorAngle: number,
    contacts: (CollisionResult3D | null)[],
    showMeshWire: boolean
  ): void {
    this.bvhGroup.rotation.y = doorAngle;
    this.m1MeshWireframe.visible = showMeshWire;

    this.visitedDedup.clear();
    let intVerts = 0;
    let leafVerts = 0;
    let triNormVerts = 0;
    const nodes = this.m1ReferenceBvh.bvh.nodes;

    for (let i = 0; i < contacts.length; i++) {
      const c = contacts[i];
      if (!c) continue;

      const visited = c.debugPayload.bvhVisitedNodes;
      if (visited) {
        for (let k = 0; k < visited.length; k++) {
          const idx = visited[k];
          if (this.visitedDedup.has(idx)) continue;
          this.visitedDedup.add(idx);
          const node = nodes[idx];
          if (!node) continue;
          if (node.primCount > 0) {
            if (leafVerts + VERTS_PER_BOX <= MAX_BVH_BOXES * VERTS_PER_BOX) {
              leafVerts = appendBoxWireframe(
                this.bvhLeafBuf,
                leafVerts,
                node.bounds.min,
                node.bounds.max
              );
            }
          } else if (intVerts + VERTS_PER_BOX <= MAX_BVH_BOXES * VERTS_PER_BOX) {
            intVerts = appendBoxWireframe(
              this.bvhInternalBuf,
              intVerts,
              node.bounds.min,
              node.bounds.max
            );
          }
        }
      }

      const triN = c.debugPayload.closestTriNormal;
      if (
        c.collided &&
        c.contactPoint &&
        triN &&
        length(triN) > 1e-6 &&
        triNormVerts + VERTS_PER_ARROW <= MAX_CONTACT_ARROWS * VERTS_PER_ARROW
      ) {
        triNormVerts = appendArrowSegments(
          this.triNormalBuf,
          triNormVerts,
          c.contactPoint,
          triN,
          0.35
        );
      }
    }

    this.commitLineCount(this.bvhInternalLines, intVerts);
    this.commitLineCount(this.bvhLeafLines, leafVerts);
    this.commitLineCount(this.triNormalLines, triNormVerts);
  }

  private updateM2LocalOpt(contacts: (CollisionResult3D | null)[]): void {
    let used = 0;
    for (let i = 0; i < contacts.length; i++) {
      const pts = contacts[i]?.debugPayload.localOptPoints;
      if (!pts) continue;
      for (let k = 0; k < pts.length && used < MAX_LOCAL_OPT_MARKERS; k++) {
        const marker = this.localOptMarkers[used++];
        marker.position.set(pts[k].x, pts[k].y, pts[k].z);
        marker.visible = true;
      }
    }
    for (let j = used; j < MAX_LOCAL_OPT_MARKERS; j++) {
      this.localOptMarkers[j].visible = false;
    }
  }

  private updateM3Ccd(
    thMin: number,
    thMax: number,
    prevDoorAngle: number,
    currDoorAngle: number,
    primary: CollisionResult3D | null
  ): void {
    const span = thMax - thMin;
    if (span > 1e-4) {
      const hx = this.config.hingePos.x;
      const hz = this.config.hingePos.z;
      const rIn = this.config.hingeRadius;
      const rOut = Math.hypot(this.config.width, this.config.thickness * 0.5);
      const y = 0.022;

      let o = 0;
      for (let s = 0; s < SECTOR_SEGMENTS; s++) {
        const a0 = thMin + (s / SECTOR_SEGMENTS) * span;
        const a1 = thMin + ((s + 1) / SECTOR_SEGMENTS) * span;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);

        // Right-handed Ry(theta): x = hx + r*cos(theta), z = hz - r*sin(theta)
        const in0x = hx + rIn * c0, in0z = hz - rIn * s0;
        const out0x = hx + rOut * c0, out0z = hz - rOut * s0;
        const in1x = hx + rIn * c1, in1z = hz - rIn * s1;
        const out1x = hx + rOut * c1, out1z = hz - rOut * s1;

        // Triangle 1
        this.sectorVerts[o++] = in0x;  this.sectorVerts[o++] = y; this.sectorVerts[o++] = in0z;
        this.sectorVerts[o++] = out0x; this.sectorVerts[o++] = y; this.sectorVerts[o++] = out0z;
        this.sectorVerts[o++] = out1x; this.sectorVerts[o++] = y; this.sectorVerts[o++] = out1z;
        // Triangle 2
        this.sectorVerts[o++] = in0x;  this.sectorVerts[o++] = y; this.sectorVerts[o++] = in0z;
        this.sectorVerts[o++] = out1x; this.sectorVerts[o++] = y; this.sectorVerts[o++] = out1z;
        this.sectorVerts[o++] = in1x;  this.sectorVerts[o++] = y; this.sectorVerts[o++] = in1z;
      }

      const posAttr = this.sweptSectorMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
      posAttr.needsUpdate = true;
      this.sweptSectorMesh.geometry.setDrawRange(0, SECTOR_SEGMENTS * 6);
      this.sweptSectorMesh.visible = true;
    } else {
      this.sweptSectorMesh.geometry.setDrawRange(0, 0);
      this.sweptSectorMesh.visible = false;
    }

    const toiPt = primary?.debugPayload.toiContactPoint ?? (primary?.collided ? primary.contactPoint : null);
    if (primary?.collided && toiPt) {
      this.toiMarker.position.set(toiPt.x, toiPt.y, toiPt.z);
      this.toiMarker.visible = true;

      const toiAngle = prevDoorAngle + primary.toi * (currDoorAngle - prevDoorAngle);
      this.toiDoorPivot.rotation.y = toiAngle;
      this.toiDoorPivot.visible = true;

      let slideVerts = 0;
      const slideVec = primary.debugPayload.tangentialSlideVec;
      if (slideVec && length(slideVec) > 1e-6) {
        const displayLen = Math.min(0.65, Math.max(0.28, length(slideVec) * 4.5));
        slideVerts = appendArrowSegments(
          this.slideVecBuf,
          slideVerts,
          toiPt,
          slideVec,
          displayLen
        );
      }
      this.commitLineCount(this.slideVecLines, slideVerts);
    } else {
      this.toiMarker.visible = false;
      this.toiDoorPivot.visible = false;
      this.commitLineCount(this.slideVecLines, 0);
    }
  }

  private updateIsolineUniforms(
    doorAngle: number,
    thMin: number,
    thMax: number,
    useSwept: boolean,
    sliceY: number,
    cornerRadius: number,
    showGradientField: boolean,
    hasContact: boolean,
    cp: Vec3 | null | undefined,
    penDepth: number
  ): void {
    const u = this.isolineMaterial.uniforms;
    u.uTheta.value = doorAngle;
    u.uThetaMin.value = thMin;
    u.uThetaMax.value = thMax;
    u.uUseSwept.value = useSwept ? 1.0 : 0.0;
    u.uSliceY.value = sliceY;
    u.uCornerRadius.value = cornerRadius;
    u.uShowGradientField.value = showGradientField ? 1.0 : 0.0;
    u.uHasContact.value = hasContact ? 1.0 : 0.0;
    if (cp) {
      (u.uContactPos.value as THREE.Vector3).set(cp.x, cp.y, cp.z);
    }
    u.uPenetrationDepth.value = penDepth;
  }

  private updateM4Svsdf(
    thMin: number,
    thMax: number,
    sliceY: number,
    cornerRadius: number,
    showHeatmap: boolean,
    hasContact: boolean,
    cp: Vec3 | null | undefined,
    penDepth: number,
    players: PlayerState[],
    primary: CollisionResult3D | null,
    timeSec: number
  ): void {
    const u = this.svsdfMaterial.uniforms;
    u.uThetaMin.value = thMin;
    u.uThetaMax.value = thMax;
    u.uCornerRadius.value = cornerRadius;
    u.uShowHeatmap.value = showHeatmap ? 1.0 : 0.0;
    u.uHasContact.value = hasContact ? 1.0 : 0.0;
    if (cp) {
      (u.uContactPos.value as THREE.Vector3).set(cp.x, cp.y, cp.z);
    }
    u.uPenetrationDepth.value = penDepth;
    if (players[0]) {
      (u.uPlayerPos0.value as THREE.Vector3).set(players[0].pos.x, players[0].pos.y, players[0].pos.z);
    } else {
      (u.uPlayerPos0.value as THREE.Vector3).set(99, 0, 99);
    }
    if (players[1]) {
      (u.uPlayerPos1.value as THREE.Vector3).set(players[1].pos.x, players[1].pos.y, players[1].pos.z);
    } else {
      (u.uPlayerPos1.value as THREE.Vector3).set(99, 0, 99);
    }
    u.uTime.value = timeSec;

    // Recompute 3D SVSDF exit gradient arrows only when sweep interval, slice, or contact changes
    const svGrad = primary?.debugPayload.svsdfGradient;
    const contactKey =
      hasContact && cp && svGrad
        ? `${cp.x.toFixed(3)},${cp.y.toFixed(3)},${cp.z.toFixed(3)},${svGrad.x.toFixed(3)},${svGrad.y.toFixed(3)},${svGrad.z.toFixed(3)}`
        : '';

    if (
      thMin !== this.lastGradMin ||
      thMax !== this.lastGradMax ||
      sliceY !== this.lastGradSliceY ||
      contactKey !== this.lastGradContactKey
    ) {
      this.lastGradMin = thMin;
      this.lastGradMax = thMax;
      this.lastGradSliceY = sliceY;
      this.lastGradContactKey = contactKey;

      let verts = 0;
      const hx = this.config.hingePos.x;
      const hz = this.config.hingePos.z;
      const ringR = this.config.width + 0.22;

      for (let k = 0; k < GRAD_RING_SAMPLES; k++) {
        const ang = -Math.PI * 0.65 + (k / (GRAD_RING_SAMPLES - 1)) * (Math.PI * 1.3);
        const samplePt: Vec3 = {
          x: hx + ringR * Math.cos(ang),
          y: sliceY,
          z: hz - ringR * Math.sin(ang),
        };
        const g = normalize(evalSvsdfGradientWorld(samplePt, thMin, thMax, this.config));
        if (length(g) > 1e-6) {
          verts = appendArrowSegments(this.svsdfGradBuf, verts, samplePt, g, 0.22);
        }
      }

      if (hasContact && cp && svGrad && length(svGrad) > 1e-6) {
        verts = appendArrowSegments(this.svsdfGradBuf, verts, cp, svGrad, 0.50);
      }

      this.commitLineCount(this.svsdfGradLines, verts);
    }
  }

  private commitLineCount(lines: THREE.LineSegments, vertCount: number): void {
    if (vertCount > 0) {
      const posAttr = lines.geometry.getAttribute('position') as THREE.BufferAttribute;
      posAttr.needsUpdate = true;
    }
    lines.geometry.setDrawRange(0, vertCount);
  }

  getResourceCounts(): { geometries: number; materials: number } {
    return { geometries: this.geometries.length, materials: this.materials.length };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
    this.visitedDedup.clear();
    this.bvhGroup.clear();
    this.localOptGroup.clear();
    this.ccdGroup.clear();
    this.toiDoorPivot.clear();
    this.root.clear();
  }
}
