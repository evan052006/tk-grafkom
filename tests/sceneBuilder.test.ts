import * as THREE from 'three';
import { describe, expect, test, vi } from 'vitest';
import {
  ArticulatedCharacterRig,
  CompositeDoorRig,
  P1_PALETTE,
  SceneBuilder,
  alignMeshToSegment,
  mat3ToQuaternion,
} from '../src/render/sceneBuilder';
import { mat3MulVec, mat3RotationY, rodrigues } from '../src/core/math/mat3';
import { rotateY, vec3 } from '../src/core/math/vec3';
import { DEFAULT_DOOR_CONFIG } from '../src/core/geometry/compositeDoorSdf';
import { HUMANOID, JOINT_COUNT } from '../src/core/animation/skeleton';
import { createPlayerState } from '../src/core/simulation/playerSim';
import { doorHandleWorld } from '../src/core/animation/ikSolver';

describe('SceneBuilder, CompositeDoorRig & ArticulatedCharacterRig (Commit 2)', () => {
  test('mat3ToQuaternion matches core row-major Mat3 rotation (Rodrigues & Ry) to machine precision', () => {
    const mats = [
      mat3RotationY(0),
      mat3RotationY(Math.PI / 3),
      mat3RotationY(-Math.PI / 2),
      rodrigues(vec3(1, 2, -1), 0.85),
    ];
    const sample = vec3(0.4, -0.7, 1.2);
    const q = new THREE.Quaternion();

    for (const m of mats) {
      mat3ToQuaternion(m, q);
      const expected = mat3MulVec(m, sample);
      const got = new THREE.Vector3(sample.x, sample.y, sample.z).applyQuaternion(q);
      expect(got.x).toBeCloseTo(expected.x, 6);
      expect(got.y).toBeCloseTo(expected.y, 6);
      expect(got.z).toBeCloseTo(expected.z, 6);
    }
  });

  test('CompositeDoorRig matches Table 1 dimensions and right-handed Ry(theta) world transform', () => {
    const door = new CompositeDoorRig('door_test');
    const c = DEFAULT_DOOR_CONFIG;

    expect(door.pivot.position.x).toBeCloseTo(c.hingePos.x, 12);
    expect(door.pivot.position.y).toBeCloseTo(c.hingePos.y, 12);
    expect(door.pivot.position.z).toBeCloseTo(c.hingePos.z, 12);

    // Check both front (+1) and back (-1) handles after +pi/3 swing
    const theta = Math.PI / 3;
    door.setAngle(theta);
    door.pivot.updateMatrixWorld(true);

    const handleFrontWorld = new THREE.Vector3();
    door.frontHandleMesh.getWorldPosition(handleFrontWorld);
    const expectedFront = doorHandleWorld(theta, 1, c);
    expect(handleFrontWorld.x).toBeCloseTo(expectedFront.x, 6);
    expect(handleFrontWorld.y).toBeCloseTo(expectedFront.y, 6);
    expect(handleFrontWorld.z).toBeCloseTo(expectedFront.z, 6);

    const handleBackWorld = new THREE.Vector3();
    door.backHandleMesh.getWorldPosition(handleBackWorld);
    const expectedBack = doorHandleWorld(theta, -1, c);
    expect(handleBackWorld.x).toBeCloseTo(expectedBack.x, 6);
    expect(handleBackWorld.y).toBeCloseTo(expectedBack.y, 6);
    expect(handleBackWorld.z).toBeCloseTo(expectedBack.z, 6);

    // Check leaf center world position matches hinge + rotateY((W/2, H/2, 0), theta)
    const leafWorld = new THREE.Vector3();
    door.leafMesh.getWorldPosition(leafWorld);
    const expectedLeaf = rotateY(vec3(c.width * 0.5, c.height * 0.5, 0), theta);
    expect(leafWorld.x).toBeCloseTo(c.hingePos.x + expectedLeaf.x, 6);
    expect(leafWorld.y).toBeCloseTo(c.hingePos.y + expectedLeaf.y, 6);
    expect(leafWorld.z).toBeCloseTo(c.hingePos.z + expectedLeaf.z, 6);

    door.dispose();
  });

  test('alignMeshToSegment handles +Y, anti-parallel -Y, oblique and zero-length segments', () => {
    const obj = new THREE.Object3D();

    // Anti-parallel -Y
    alignMeshToSegment(obj, vec3(0, 1, 0), vec3(0, 0, 0));
    expect(obj.position.y).toBeCloseTo(0.5, 12);
    expect(new THREE.Vector3(0, 1, 0).applyQuaternion(obj.quaternion).y).toBeCloseTo(-1, 6);

    // Parallel +Y
    alignMeshToSegment(obj, vec3(1, 0, 2), vec3(1, 2, 2));
    expect(new THREE.Vector3(0, 1, 0).applyQuaternion(obj.quaternion).y).toBeCloseTo(1, 6);

    // Arbitrary oblique vector
    alignMeshToSegment(obj, vec3(0, 0, 0), vec3(1, 2, -2));
    const axis = new THREE.Vector3(0, 1, 0).applyQuaternion(obj.quaternion);
    expect(axis.x).toBeCloseTo(1 / 3, 6);
    expect(axis.y).toBeCloseTo(2 / 3, 6);
    expect(axis.z).toBeCloseTo(-2 / 3, 6);

    // Zero-length segment does not emit NaN
    alignMeshToSegment(obj, vec3(2, 3, 4), vec3(2, 3, 4));
    expect(Number.isFinite(obj.quaternion.x)).toBe(true);
    expect(obj.position.x).toBeCloseTo(2, 12);
  });

  test('ArticulatedCharacterRig builds 19 joints, 10 capsules and drives live DLS IK handle reach < 1 cm', () => {
    const rig = new ArticulatedCharacterRig('p1_test', P1_PALETTE);
    expect(rig.jointMeshes).toHaveLength(JOINT_COUNT);
    expect(rig.capsuleMeshes).toHaveLength(HUMANOID.capsules.length);

    // Standing within arm reach on the +Z side facing closed door (yaw = pi faces -Z)
    const state = createPlayerState(0.3, 0.55, Math.PI);
    const res = rig.updateFromPlayerState(state, 0, { ikBlend: 1.0, showIkLink: true });

    expect(res.capsules).toHaveLength(HUMANOID.capsules.length);
    expect(res.ik).not.toBeNull();
    expect(res.ik!.reachErrorCm).toBeLessThan(1.0);
    expect(rig.ikLinkLine.visible).toBe(true);
    expect(rig.ikTargetMarker.visible).toBe(true);

    // Capsule mesh midpoint matches core CapsuleCollider midpoint
    for (let i = 0; i < res.capsules.length; i++) {
      const cap = res.capsules[i];
      const meshPos = rig.capsuleMeshes[i].position;
      expect(meshPos.x).toBeCloseTo((cap.a.x + cap.b.x) * 0.5, 6);
      expect(meshPos.y).toBeCloseTo((cap.a.y + cap.b.y) * 0.5, 6);
      expect(meshPos.z).toBeCloseTo((cap.a.z + cap.b.z) * 0.5, 6);
    }

    rig.dispose();
  });

  test('SceneBuilder.dispose() cleanly disposes every single geometry and material in the scene graph', () => {
    const builder = new SceneBuilder();
    const countsBefore = builder.getTrackedResourceCounts();
    expect(countsBefore.geometries).toBeGreaterThan(20);
    expect(countsBefore.materials).toBeGreaterThan(15);

    // Collect every unique geometry, material, and light attached anywhere in builder.scene
    const sceneGeos = new Set<THREE.BufferGeometry>();
    const sceneMats = new Set<THREE.Material>();
    const sceneLights = new Set<THREE.Light>();
    builder.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) sceneGeos.add(mesh.geometry);
      if (mesh.material) {
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach((m) => sceneMats.add(m));
        } else {
          sceneMats.add(mesh.material);
        }
      }
      if ((obj as THREE.Light).isLight) {
        sceneLights.add(obj as THREE.Light);
      }
    });

    expect(sceneLights.size).toBe(3);
    const geoSpies = [...sceneGeos].map((g) => vi.spyOn(g, 'dispose'));
    const matSpies = [...sceneMats].map((m) => vi.spyOn(m, 'dispose'));
    const lightSpies = [...sceneLights].map((l) => vi.spyOn(l, 'dispose'));

    builder.dispose();

    for (const spy of geoSpies) expect(spy).toHaveBeenCalledTimes(1);
    for (const spy of matSpies) expect(spy).toHaveBeenCalledTimes(1);
    for (const spy of lightSpies) expect(spy).toHaveBeenCalledTimes(1);
    expect(builder.getTrackedResourceCounts()).toEqual({ geometries: 0, materials: 0 });
    expect(builder.scene.children).toHaveLength(0);

    // Idempotent second dispose does not throw
    expect(() => builder.dispose()).not.toThrow();
  });
});
