import * as THREE from 'three';
import { type Vec3 } from '../core/math/vec3';
import { type Mat3 } from '../core/math/mat3';
import {
  DEFAULT_DOOR_CONFIG,
  type DoorGeometryConfig,
} from '../core/geometry/compositeDoorSdf';
import {
  HUMANOID,
  JOINT,
  type Pose,
  type Skeleton,
} from '../core/animation/skeleton';
import {
  buildCapsules,
  computeFK,
  palmWorld,
  sampleLocomotionPose,
  type FkResult,
} from '../core/animation/fkAndSpline';
import { reachDoorHandle, type ReachResult } from '../core/animation/ikSolver';
import {
  ARENA_HALF_EXTENT,
  DOOR_GAP_HALF_WIDTH,
  WALL_HALF_THICKNESS,
  type PlayerState,
} from '../core/simulation/playerSim';
import type { CapsuleCollider } from '../core/solvers/solverInterface';

/** Dividing wall & doorway opening dimensions (Opsi A Table 1). */
export const WALL_HEIGHT = 2.8;
export const DOORWAY_OPENING_HEIGHT = 2.25;
export const PERIMETER_CURB_HEIGHT = 0.24;
export const PERIMETER_CURB_THICKNESS = 0.14;

export interface CharacterPalette {
  body: number;
  accent: number;
  joint: number;
  visor: number;
}

export const P1_PALETTE: Readonly<CharacterPalette> = Object.freeze({
  body: 0x38bdf8,
  accent: 0x0284c7,
  joint: 0xe0f2fe,
  visor: 0x0f172a,
});

export const P2_PALETTE: Readonly<CharacterPalette> = Object.freeze({
  body: 0xfb923c,
  accent: 0xc2410c,
  joint: 0xffedd5,
  visor: 0x0f172a,
});

export const GHOST_PALETTE: Readonly<CharacterPalette> = Object.freeze({
  body: 0x34d399,
  accent: 0x10b981,
  joint: 0xa7f3d0,
  visor: 0xecfdf5,
});

// Scratch math objects reused across updates to guarantee zero per-frame GC allocations
const _mat4 = new THREE.Matrix4();
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vMid = new THREE.Vector3();
const _vDir = new THREE.Vector3();
const _upY = new THREE.Vector3(0, 1, 0);
const _quat = new THREE.Quaternion();

/**
 * Converts a row-major core `Mat3` (src/core/math/mat3.ts) into a Three.js Quaternion.
 * `THREE.Matrix4.set(...)` accepts arguments in row-major order, so indices map 1:1.
 */
export function mat3ToQuaternion(m: Mat3, out: THREE.Quaternion): THREE.Quaternion {
  _mat4.set(
    m[0], m[1], m[2], 0,
    m[3], m[4], m[5], 0,
    m[6], m[7], m[8], 0,
    0,    0,    0,    1
  );
  return out.setFromRotationMatrix(_mat4);
}

/**
 * Positions and orients a Y-aligned mesh (e.g. CapsuleGeometry) so its local +Y axis
 * aligns along segment [a, b] and its center sits at the segment midpoint.
 */
export function alignMeshToSegment(mesh: THREE.Object3D, a: Vec3, b: Vec3): void {
  _vA.set(a.x, a.y, a.z);
  _vB.set(b.x, b.y, b.z);
  _vMid.addVectors(_vA, _vB).multiplyScalar(0.5);
  mesh.position.copy(_vMid);

  _vDir.subVectors(_vB, _vA);
  const len = _vDir.length();
  if (len > 1e-8) {
    _vDir.divideScalar(len);
    // Guard anti-parallel case (-Y) where setFromUnitVectors needs a consistent axis
    if (_vDir.y < -0.999999) {
      mesh.quaternion.set(1, 0, 0, 0);
    } else {
      mesh.quaternion.setFromUnitVectors(_upY, _vDir);
    }
  }
}

export interface CharacterUpdateResult {
  fk: FkResult;
  capsules: CapsuleCollider[];
  ik: ReachResult | null;
}

/**
 * Visual 19-joint articulated humanoid rig driven directly from `computeFK` + `buildCapsules`
 * (and optional `reachDoorHandle` DLS IK). Zero per-frame geometry/material allocations.
 */
export class ArticulatedCharacterRig {
  readonly group = new THREE.Group();
  readonly capsuleMeshes: THREE.Mesh[] = [];
  readonly wireframeMeshes: THREE.Mesh[] = [];
  readonly jointMeshes: THREE.Mesh[] = [];
  readonly leftPalmMesh: THREE.Mesh;
  readonly rightPalmMesh: THREE.Mesh;
  readonly visorMesh: THREE.Mesh;
  readonly ikLinkLine: THREE.Line;
  readonly ikTargetMarker: THREE.Mesh;

  readonly isGhost: boolean;
  private readonly skeleton: Skeleton;
  private readonly poseScratch: Pose;
  private readonly ikLinePositions = new Float32Array(6);
  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];

  lastIkResult: ReachResult | null = null;

  constructor(
    name: string,
    palette: CharacterPalette,
    options: { isGhost?: boolean; skeleton?: Skeleton } = {}
  ) {
    this.isGhost = options.isGhost ?? false;
    this.skeleton = options.skeleton ?? HUMANOID;
    this.poseScratch = new Float64Array(this.skeleton.dofCount);
    this.group.name = name;

    const bodyMat = this.isGhost
      ? new THREE.MeshBasicMaterial({
          color: palette.body,
          transparent: true,
          opacity: 0.28,
          wireframe: true,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: palette.body,
          roughness: 0.42,
          metalness: 0.12,
        });

    const accentMat = this.isGhost
      ? new THREE.MeshBasicMaterial({
          color: palette.accent,
          transparent: true,
          opacity: 0.24,
          wireframe: true,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: palette.accent,
          roughness: 0.5,
          metalness: 0.18,
        });

    const jointMat = this.isGhost
      ? new THREE.MeshBasicMaterial({
          color: palette.joint,
          transparent: true,
          opacity: 0.35,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: palette.joint,
          roughness: 0.3,
          metalness: 0.35,
        });

    const visorMat = new THREE.MeshStandardMaterial({
      color: palette.visor,
      roughness: 0.2,
      metalness: 0.65,
      transparent: this.isGhost,
      opacity: this.isGhost ? 0.35 : 1.0,
      depthWrite: !this.isGhost,
    });

    const wireColliderMat = new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      wireframe: true,
      transparent: true,
      opacity: 0.6,
      depthWrite: false,
    });

    const palmMat = new THREE.MeshStandardMaterial({
      color: this.isGhost ? palette.joint : 0xfde047,
      emissive: this.isGhost ? 0x000000 : 0x713f12,
      emissiveIntensity: 0.35,
      roughness: 0.35,
      transparent: this.isGhost,
      opacity: this.isGhost ? 0.3 : 1.0,
      depthWrite: !this.isGhost,
    });

    const ikLineMat = new THREE.LineBasicMaterial({
      color: 0x4ade80,
      transparent: true,
      opacity: 0.9,
    });

    const ikTargetMat = new THREE.MeshBasicMaterial({
      color: 0x4ade80,
      transparent: true,
      opacity: 0.9,
    });

    this.materials.push(
      bodyMat,
      accentMat,
      jointMat,
      visorMat,
      wireColliderMat,
      palmMat,
      ikLineMat,
      ikTargetMat
    );

    // 1. Ten anatomical bone capsules matching HUMANOID.capsules (Table 1 radii)
    for (let i = 0; i < this.skeleton.capsules.length; i++) {
      const spec = this.skeleton.capsules[i];
      const segLen = Math.hypot(
        spec.b.x - spec.a.x,
        spec.b.y - spec.a.y,
        spec.b.z - spec.a.z
      );
      const geo = new THREE.CapsuleGeometry(spec.radius, Math.max(segLen, 1e-4), 6, 12);
      this.geometries.push(geo);

      const isLimb =
        spec.jointIndex !== JOINT.SPINE && spec.jointIndex !== JOINT.HEAD;
      const mesh = new THREE.Mesh(geo, isLimb ? accentMat : bodyMat);
      mesh.castShadow = !this.isGhost;
      mesh.receiveShadow = !this.isGhost;
      this.capsuleMeshes.push(mesh);
      this.group.add(mesh);

      // Shared geometry for collider wireframe debug toggle (zero duplicate geometry memory)
      const wire = new THREE.Mesh(geo, wireColliderMat);
      wire.visible = false;
      this.wireframeMeshes.push(wire);
      this.group.add(wire);
    }

    // 2. Revolute joint spheres (shared geometry, matches skeleton.joints.length)
    const jointGeo = new THREE.SphereGeometry(0.032, 10, 8);
    this.geometries.push(jointGeo);
    for (let j = 0; j < this.skeleton.joints.length; j++) {
      const jm = new THREE.Mesh(jointGeo, jointMat);
      jm.visible = !this.isGhost;
      this.jointMeshes.push(jm);
      this.group.add(jm);
    }

    // 3. Facing visor attached to head pose (+Z is forward in character local frame)
    const visorGeo = new THREE.BoxGeometry(0.18, 0.065, 0.06);
    this.geometries.push(visorGeo);
    this.visorMesh = new THREE.Mesh(visorGeo, visorMat);
    this.group.add(this.visorMesh);

    // 4. Palm end-effector markers (IK targets)
    const palmGeo = new THREE.SphereGeometry(0.042, 10, 8);
    this.geometries.push(palmGeo);
    this.leftPalmMesh = new THREE.Mesh(palmGeo, palmMat);
    this.rightPalmMesh = new THREE.Mesh(palmGeo, palmMat);
    this.group.add(this.leftPalmMesh, this.rightPalmMesh);

    // 5. IK palm-to-handle link line & target marker (hidden unless IK reach active)
    const ikLineGeo = new THREE.BufferGeometry();
    ikLineGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(this.ikLinePositions, 3)
    );
    this.geometries.push(ikLineGeo);
    this.ikLinkLine = new THREE.Line(ikLineGeo, ikLineMat);
    this.ikLinkLine.frustumCulled = false;
    this.ikLinkLine.visible = false;
    this.group.add(this.ikLinkLine);

    const ikTargetGeo = new THREE.SphereGeometry(0.036, 10, 8);
    this.geometries.push(ikTargetGeo);
    this.ikTargetMarker = new THREE.Mesh(ikTargetGeo, ikTargetMat);
    this.ikTargetMarker.visible = false;
    this.group.add(this.ikTargetMarker);
  }

  setColliderWireframeVisible(visible: boolean): void {
    const show = visible && !this.isGhost;
    for (let i = 0; i < this.wireframeMeshes.length; i++) {
      this.wireframeMeshes[i].visible = show;
    }
  }

  /**
   * Updates the rig from a PlayerState (with optional visual root override for smoothing,
   * and optional DLS IK handle-reach blend weight in [0, 1]).
   */
  updateFromPlayerState(
    state: PlayerState,
    doorAngle: number,
    options: {
      visualPos?: Vec3;
      ikBlend?: number;
      showIkLink?: boolean;
      doorConfig?: DoorGeometryConfig;
    } = {}
  ): CharacterUpdateResult {
    const rootPos = options.visualPos ?? state.pos;
    const ikBlend = options.ikBlend ?? 0;

    sampleLocomotionPose(state.animTime, state.speed, this.poseScratch);

    let ik: ReachResult | null = null;
    if (ikBlend > 1e-3 && !this.isGhost) {
      ik = reachDoorHandle(
        this.poseScratch,
        rootPos,
        state.yaw,
        doorAngle,
        options.doorConfig ?? DEFAULT_DOOR_CONFIG
      );
      if (ikBlend >= 0.999) {
        this.poseScratch.set(ik.pose);
      } else {
        for (let d = 0; d < this.poseScratch.length; d++) {
          this.poseScratch[d] += (ik.pose[d] - this.poseScratch[d]) * ikBlend;
        }
      }
    }
    this.lastIkResult = ik;

    const fk = computeFK(this.poseScratch, rootPos, state.yaw, this.skeleton);
    const capsules = this.applyFk(fk);

    const showLink = Boolean(options.showIkLink && ik && !this.isGhost);
    this.ikLinkLine.visible = showLink;
    this.ikTargetMarker.visible = showLink;
    if (showLink && ik) {
      const palm = ik.side === 'left' ? this.leftPalmMesh.position : this.rightPalmMesh.position;
      this.ikLinePositions[0] = palm.x;
      this.ikLinePositions[1] = palm.y;
      this.ikLinePositions[2] = palm.z;
      this.ikLinePositions[3] = ik.target.x;
      this.ikLinePositions[4] = ik.target.y;
      this.ikLinePositions[5] = ik.target.z;
      (this.ikLinkLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate =
        true;
      this.ikTargetMarker.position.set(ik.target.x, ik.target.y, ik.target.z);
    }

    return { fk, capsules, ik };
  }

  /** Applies an already-computed FkResult directly onto the 3D meshes. */
  applyFk(fk: FkResult): CapsuleCollider[] {
    const capsules = buildCapsules(fk, this.skeleton);

    for (let i = 0; i < capsules.length; i++) {
      const cap = capsules[i];
      alignMeshToSegment(this.capsuleMeshes[i], cap.a, cap.b);
      alignMeshToSegment(this.wireframeMeshes[i], cap.a, cap.b);
    }

    for (let j = 0; j < this.jointMeshes.length; j++) {
      const p = fk.positions[j];
      this.jointMeshes[j].position.set(p.x, p.y, p.z);
    }

    // Place visor on the front (+Z) face of the head capsule
    const headPos = fk.positions[JOINT.HEAD];
    mat3ToQuaternion(fk.rotations[JOINT.HEAD], _quat);
    _vDir.set(0, 0.03, 0.125).applyQuaternion(_quat);
    this.visorMesh.position.set(
      headPos.x + _vDir.x,
      headPos.y + _vDir.y,
      headPos.z + _vDir.z
    );
    this.visorMesh.quaternion.copy(_quat);

    const pL = palmWorld(fk, 'left');
    const pR = palmWorld(fk, 'right');
    this.leftPalmMesh.position.set(pL.x, pL.y, pL.z);
    this.rightPalmMesh.position.set(pR.x, pR.y, pR.z);

    return capsules;
  }

  getResourceCounts(): { geometries: number; materials: number } {
    return { geometries: this.geometries.length, materials: this.materials.length };
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
  }
}

/**
 * Composite 3D swinging door assembly matching DEFAULT_DOOR_CONFIG (Table 1):
 * - Pivot group at hingePos = (-0.5, 0, 0), rotation.y = theta (matches core rotateY)
 * - Door leaf: W x H x T = 1.00 x 2.20 x 0.08 m
 * - Hinge post: cylinder r_p = 0.045 m along X = 0, Z = 0
 * - Front & back lever handles: capsule L = 0.14 m, r_h = 0.02 m at (0.88W, 1.02 m, +/- 0.07 m)
 */
export class CompositeDoorRig {
  readonly pivot = new THREE.Group();
  readonly leafMesh: THREE.Mesh;
  readonly hingeMesh: THREE.Mesh;
  readonly frontHandleMesh: THREE.Mesh;
  readonly backHandleMesh: THREE.Mesh;
  readonly config: DoorGeometryConfig;

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];

  constructor(
    name: string,
    options: { config?: DoorGeometryConfig; isGhost?: boolean } = {}
  ) {
    this.config = options.config ?? DEFAULT_DOOR_CONFIG;
    const isGhost = options.isGhost ?? false;
    const c = this.config;

    this.pivot.name = name;
    this.pivot.position.set(c.hingePos.x, c.hingePos.y, c.hingePos.z);

    const leafMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: 0x34d399,
          transparent: true,
          opacity: 0.25,
          wireframe: true,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: 0xb45309,
          roughness: 0.58,
          metalness: 0.08,
        });

    const metalMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: 0x6ee7b7,
          transparent: true,
          opacity: 0.35,
          wireframe: true,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: 0xe2e8f0,
          roughness: 0.25,
          metalness: 0.78,
        });

    this.materials.push(leafMat, metalMat);

    // 1. Door leaf: centered at (W/2, H/2, 0) in hinge-local space
    const leafGeo = new THREE.BoxGeometry(c.width, c.height, c.thickness);
    this.geometries.push(leafGeo);
    this.leafMesh = new THREE.Mesh(leafGeo, leafMat);
    this.leafMesh.position.set(c.width * 0.5, c.height * 0.5, 0);
    this.leafMesh.castShadow = !isGhost;
    this.leafMesh.receiveShadow = !isGhost;
    this.pivot.add(this.leafMesh);

    // 2. Cylindrical hinge post along X = 0, Z = 0
    const hingeGeo = new THREE.CylinderGeometry(
      c.hingeRadius,
      c.hingeRadius,
      c.height,
      16
    );
    this.geometries.push(hingeGeo);
    this.hingeMesh = new THREE.Mesh(hingeGeo, metalMat);
    this.hingeMesh.position.set(0, c.height * 0.5, 0);
    this.hingeMesh.castShadow = !isGhost;
    this.pivot.add(this.hingeMesh);

    // 3. Front (+Z) & back (-Z) lever handles aligned along X
    // CapsuleGeometry(r, L) has hemisphere centers separated by L -> exact match to sdCapsule
    const handleGeo = new THREE.CapsuleGeometry(c.handleRadius, c.handleLength, 6, 12);
    this.geometries.push(handleGeo);

    const hxCenter = c.handlePosXRatio * c.width - c.handleLength * 0.5;
    this.frontHandleMesh = new THREE.Mesh(handleGeo, metalMat);
    this.frontHandleMesh.rotation.z = Math.PI * 0.5;
    this.frontHandleMesh.position.set(hxCenter, c.handlePosY, c.handleOffsetZ);
    this.frontHandleMesh.castShadow = !isGhost;

    this.backHandleMesh = new THREE.Mesh(handleGeo, metalMat);
    this.backHandleMesh.rotation.z = Math.PI * 0.5;
    this.backHandleMesh.position.set(hxCenter, c.handlePosY, -c.handleOffsetZ);
    this.backHandleMesh.castShadow = !isGhost;

    this.pivot.add(this.frontHandleMesh, this.backHandleMesh);

    // 4. Short stem mounts connecting lever pivot (0.88W) to the door leaf surface
    const stemLen = Math.max(0.01, c.handleOffsetZ - c.thickness * 0.5);
    const stemGeo = new THREE.CylinderGeometry(0.016, 0.022, stemLen, 10);
    this.geometries.push(stemGeo);
    const stemX = c.handlePosXRatio * c.width;
    const stemZ = c.thickness * 0.5 + stemLen * 0.5;

    const frontStem = new THREE.Mesh(stemGeo, metalMat);
    frontStem.rotation.x = Math.PI * 0.5;
    frontStem.position.set(stemX, c.handlePosY, stemZ);

    const backStem = new THREE.Mesh(stemGeo, metalMat);
    backStem.rotation.x = -Math.PI * 0.5;
    backStem.position.set(stemX, c.handlePosY, -stemZ);

    this.pivot.add(frontStem, backStem);
  }

  setAngle(theta: number): void {
    this.pivot.rotation.y = theta;
  }

  setVisible(visible: boolean): void {
    this.pivot.visible = visible;
  }

  getResourceCounts(): { geometries: number; materials: number } {
    return { geometries: this.geometries.length, materials: this.materials.length };
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.length = 0;
    this.materials.length = 0;
  }
}

/**
 * Shared 3D arena scene + dynamic entity rigs + Server Truth Ghost meshes.
 * One shared static environment is reused across all 3 split-screen viewports
 * (P1, P2, Server Truth) with per-pass state syncing to minimize GPU footprint.
 */
export class SceneBuilder {
  readonly scene = new THREE.Scene();
  readonly arenaGroup = new THREE.Group();
  readonly doorRig: CompositeDoorRig;
  readonly ghostDoorRig: CompositeDoorRig;
  readonly playerRigs: [ArticulatedCharacterRig, ArticulatedCharacterRig];
  readonly ghostPlayerRigs: [ArticulatedCharacterRig, ArticulatedCharacterRig];
  readonly config: DoorGeometryConfig;

  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private readonly ownedLights: THREE.Light[] = [];
  private disposed = false;

  constructor(config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG) {
    this.config = config;
    this.scene.background = new THREE.Color(0x0b1120);
    this.arenaGroup.name = 'arena_static';

    this.buildLighting();
    this.buildArenaAndWalls();
    this.scene.add(this.arenaGroup);

    // Composite door (solid + ghost)
    this.doorRig = new CompositeDoorRig('composite_door', { config });
    this.ghostDoorRig = new CompositeDoorRig('ghost_door', { config, isGhost: true });
    this.ghostDoorRig.setVisible(false);
    this.scene.add(this.doorRig.pivot, this.ghostDoorRig.pivot);

    // Articulated 19-joint characters (P1 & P2 solid + Server Truth ghosts)
    this.playerRigs = [
      new ArticulatedCharacterRig('player_1', P1_PALETTE),
      new ArticulatedCharacterRig('player_2', P2_PALETTE),
    ];
    this.ghostPlayerRigs = [
      new ArticulatedCharacterRig('ghost_player_1', GHOST_PALETTE, { isGhost: true }),
      new ArticulatedCharacterRig('ghost_player_2', GHOST_PALETTE, { isGhost: true }),
    ];
    this.ghostPlayerRigs[0].group.visible = false;
    this.ghostPlayerRigs[1].group.visible = false;

    this.scene.add(
      this.playerRigs[0].group,
      this.playerRigs[1].group,
      this.ghostPlayerRigs[0].group,
      this.ghostPlayerRigs[1].group
    );
  }

  private buildLighting(): void {
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.9);
    hemi.position.set(0, 10, 0);
    this.ownedLights.push(hemi);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.35);
    key.position.set(4.5, 9.0, 5.5);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 1;
    key.shadow.camera.far = 25;
    key.shadow.camera.left = -6;
    key.shadow.camera.right = 6;
    key.shadow.camera.top = 6;
    key.shadow.camera.bottom = -6;
    key.shadow.bias = -0.0005;
    this.ownedLights.push(key);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0x60a5fa, 0.45);
    rim.position.set(-5.0, 5.0, -5.0);
    this.ownedLights.push(rim);
    this.scene.add(rim);
  }

  private buildArenaAndWalls(): void {
    const size = ARENA_HALF_EXTENT * 2; // 10.0 m

    // 1. Arena floor (10 m x 10 m, Y = 0)
    const floorGeo = new THREE.PlaneGeometry(size, size);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.88,
      metalness: 0.05,
    });
    this.ownedGeometries.push(floorGeo);
    this.ownedMaterials.push(floorMat);

    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI * 0.5;
    floorMesh.receiveShadow = true;
    this.arenaGroup.add(floorMesh);

    // Metric grid (0.5 m divisions across 10 m x 10 m)
    const grid = new THREE.GridHelper(size, 20, 0x475569, 0x334155);
    grid.position.y = 0.003;
    this.ownedGeometries.push(grid.geometry);
    if (Array.isArray(grid.material)) {
      this.ownedMaterials.push(...grid.material);
    } else {
      this.ownedMaterials.push(grid.material);
    }
    this.arenaGroup.add(grid);

    // 2. Dividing wall at Z = 0 (thickness 0.20 m, height 2.80 m) + Lintel (Y in [2.25, 2.80])
    const wallMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.72,
      metalness: 0.08,
    });
    const frameMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.45,
      metalness: 0.35,
    });
    const curbMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.8,
      metalness: 0.1,
    });
    this.ownedMaterials.push(wallMat, frameMat, curbMat);

    const wallThick = WALL_HALF_THICKNESS * 2; // 0.20 m
    const sideWidth = ARENA_HALF_EXTENT - DOOR_GAP_HALF_WIDTH; // 4.50 m
    const sideCenterX = DOOR_GAP_HALF_WIDTH + sideWidth * 0.5; // 2.75 m

    const sideWallGeo = new THREE.BoxGeometry(sideWidth, WALL_HEIGHT, wallThick);
    this.ownedGeometries.push(sideWallGeo);

    const leftWall = new THREE.Mesh(sideWallGeo, wallMat);
    leftWall.position.set(-sideCenterX, WALL_HEIGHT * 0.5, 0);
    leftWall.castShadow = true;
    leftWall.receiveShadow = true;

    const rightWall = new THREE.Mesh(sideWallGeo, wallMat);
    rightWall.position.set(sideCenterX, WALL_HEIGHT * 0.5, 0);
    rightWall.castShadow = true;
    rightWall.receiveShadow = true;

    const lintelHeight = WALL_HEIGHT - DOORWAY_OPENING_HEIGHT; // 0.55 m
    const lintelGeo = new THREE.BoxGeometry(
      DOOR_GAP_HALF_WIDTH * 2,
      lintelHeight,
      wallThick
    );
    this.ownedGeometries.push(lintelGeo);
    const lintel = new THREE.Mesh(lintelGeo, wallMat);
    lintel.position.set(0, DOORWAY_OPENING_HEIGHT + lintelHeight * 0.5, 0);
    lintel.castShadow = true;
    lintel.receiveShadow = true;

    // Door casing trim strips mounted strictly proud of the front/back wall faces
    // (offset from X = +/- 0.50 to avoid coplanar z-fighting while keeping the doorway clear)
    const jambGeo = new THREE.BoxGeometry(0.036, DOORWAY_OPENING_HEIGHT, 0.012);
    this.ownedGeometries.push(jambGeo);
    const jambX = DOOR_GAP_HALF_WIDTH + 0.02;
    const jambZ = WALL_HALF_THICKNESS + 0.006;

    const leftJambFront = new THREE.Mesh(jambGeo, frameMat);
    leftJambFront.position.set(-jambX, DOORWAY_OPENING_HEIGHT * 0.5, jambZ);
    const leftJambBack = new THREE.Mesh(jambGeo, frameMat);
    leftJambBack.position.set(-jambX, DOORWAY_OPENING_HEIGHT * 0.5, -jambZ);
    const rightJambFront = new THREE.Mesh(jambGeo, frameMat);
    rightJambFront.position.set(jambX, DOORWAY_OPENING_HEIGHT * 0.5, jambZ);
    const rightJambBack = new THREE.Mesh(jambGeo, frameMat);
    rightJambBack.position.set(jambX, DOORWAY_OPENING_HEIGHT * 0.5, -jambZ);

    this.arenaGroup.add(
      leftWall,
      rightWall,
      lintel,
      leftJambFront,
      leftJambBack,
      rightJambFront,
      rightJambBack
    );

    // 3. Low arena perimeter curbs (X = +/- 5 m, Z = +/- 5 m)
    const curbLongGeo = new THREE.BoxGeometry(
      size + PERIMETER_CURB_THICKNESS * 2,
      PERIMETER_CURB_HEIGHT,
      PERIMETER_CURB_THICKNESS
    );
    const curbSideGeo = new THREE.BoxGeometry(
      PERIMETER_CURB_THICKNESS,
      PERIMETER_CURB_HEIGHT,
      size
    );
    this.ownedGeometries.push(curbLongGeo, curbSideGeo);

    const offset = ARENA_HALF_EXTENT + PERIMETER_CURB_THICKNESS * 0.5;
    const northCurb = new THREE.Mesh(curbLongGeo, curbMat);
    northCurb.position.set(0, PERIMETER_CURB_HEIGHT * 0.5, -offset);
    const southCurb = new THREE.Mesh(curbLongGeo, curbMat);
    southCurb.position.set(0, PERIMETER_CURB_HEIGHT * 0.5, offset);
    const westCurb = new THREE.Mesh(curbSideGeo, curbMat);
    westCurb.position.set(-offset, PERIMETER_CURB_HEIGHT * 0.5, 0);
    const eastCurb = new THREE.Mesh(curbSideGeo, curbMat);
    eastCurb.position.set(offset, PERIMETER_CURB_HEIGHT * 0.5, 0);

    this.arenaGroup.add(northCurb, southCurb, westCurb, eastCurb);
  }

  setGhostsVisible(visible: boolean): void {
    this.ghostDoorRig.setVisible(visible);
    this.ghostPlayerRigs[0].group.visible = visible;
    this.ghostPlayerRigs[1].group.visible = visible;
  }

  setColliderWireframesVisible(visible: boolean): void {
    this.playerRigs[0].setColliderWireframeVisible(visible);
    this.playerRigs[1].setColliderWireframeVisible(visible);
  }

  /** Total unique geometries/materials managed by this SceneBuilder (useful for disposal tests). */
  getTrackedResourceCounts(): { geometries: number; materials: number } {
    const r0 = this.playerRigs[0].getResourceCounts();
    const r1 = this.playerRigs[1].getResourceCounts();
    const g0 = this.ghostPlayerRigs[0].getResourceCounts();
    const g1 = this.ghostPlayerRigs[1].getResourceCounts();
    const d0 = this.doorRig.getResourceCounts();
    const d1 = this.ghostDoorRig.getResourceCounts();
    return {
      geometries:
        this.ownedGeometries.length +
        r0.geometries +
        r1.geometries +
        g0.geometries +
        g1.geometries +
        d0.geometries +
        d1.geometries,
      materials:
        this.ownedMaterials.length +
        r0.materials +
        r1.materials +
        g0.materials +
        g1.materials +
        d0.materials +
        d1.materials,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.doorRig.dispose();
    this.ghostDoorRig.dispose();
    this.playerRigs[0].dispose();
    this.playerRigs[1].dispose();
    this.ghostPlayerRigs[0].dispose();
    this.ghostPlayerRigs[1].dispose();

    for (const l of this.ownedLights) l.dispose();
    for (const g of this.ownedGeometries) g.dispose();
    for (const m of this.ownedMaterials) m.dispose();
    this.ownedLights.length = 0;
    this.ownedGeometries.length = 0;
    this.ownedMaterials.length = 0;

    this.scene.clear();
  }
}
