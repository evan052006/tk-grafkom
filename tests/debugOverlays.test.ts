import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';
import { describe, expect, test, vi } from 'vitest';
import {
  DebugOverlays,
  PresentationDebugProbe,
} from '../src/render/debugOverlays';
import { createPlayerState } from '../src/core/simulation/playerSim';
import { SOLVER_IDS } from '../src/core/solvers/solverFactory';
import { createNoCollisionResult, type CollisionResult3D } from '../src/core/solvers/solverInterface';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const SHADER_DIR = resolve(THIS_DIR, '../src/render/shaders');

function extractUniformNames(glsl: string): string[] {
  return [...glsl.matchAll(/^\s*uniform\s+\w+\s+(\w+)\s*;/gm)].map((m) => m[1]).sort();
}

describe('DebugOverlays & PresentationDebugProbe (Commit 3)', () => {
  test('PresentationDebugProbe resolves static-door contacts read-only for all M1-M4 without mutating players', () => {
    const p1Near = createPlayerState(0.0, 0.20, Math.PI); // overlaps closed door thickness + torso radius
    const p2Far = createPlayerState(4.0, 4.0, 0);
    const snapshotBefore = JSON.stringify([p1Near, p2Far]);

    const probe = new PresentationDebugProbe('DCD_MESH_BVH');

    for (const solverId of SOLVER_IDS) {
      const results = probe.resolveContacts({
        solverId,
        serverDoorContacts: [null, null],
        prevPlayers: [p1Near, p2Far],
        currPlayers: [p1Near, p2Far],
        prevDoorAngle: 0,
        currDoorAngle: 0,
        dt: 1 / 60,
        blockingMode: 'PUSH_PLAYER',
      });

      expect(results[0]).not.toBeNull();
      expect(results[0]!.collided).toBe(true);
      expect(results[1]).toBeNull(); // far player gated out
    }

    expect(JSON.stringify([p1Near, p2Far])).toBe(snapshotBefore);
  });

  test('DebugOverlays switches visibility & populates pre-allocated buffers cleanly across M1-M4 with zero allocations', () => {
    const overlays = new DebugOverlays();
    const probe = new PresentationDebugProbe('DCD_MESH_BVH');
    const p1 = createPlayerState(0.0, 0.25, Math.PI);
    const p2 = createPlayerState(2.5, -2.5, 0);
    const countsInitial = overlays.getResourceCounts();

    // M1: SAH-BVH visited node AABBs
    const m1Contacts = probe.resolveContacts({
      solverId: 'DCD_MESH_BVH',
      serverDoorContacts: [null, null],
      prevPlayers: [p1, p2],
      currPlayers: [p1, p2],
      prevDoorAngle: 0,
      currDoorAngle: 0,
      dt: 1 / 60,
      blockingMode: 'PUSH_PLAYER',
    });
    overlays.update({
      solverId: 'DCD_MESH_BVH',
      enabled: true,
      doorAngle: 0,
      prevDoorAngle: 0,
      sweptThetaMin: 0,
      sweptThetaMax: 0,
      players: [p1, p2],
      contacts: m1Contacts,
      timeSec: 0.5,
    });
    expect(overlays.bvhGroup.visible).toBe(true);
    expect(overlays.svsdfVolumeMesh.visible).toBe(false);
    expect(overlays.isolineMesh.visible).toBe(false);
    const totalBvhVerts =
      overlays.bvhInternalLines.geometry.drawRange.count +
      overlays.bvhLeafLines.geometry.drawRange.count;
    expect(totalBvhVerts).toBeGreaterThan(0);

    // M2: Composite SDF Isolines + local-opt markers
    const m2Contacts = probe.resolveContacts({
      solverId: 'SDF_LOCAL_OPT_XPBD',
      serverDoorContacts: [null, null],
      prevPlayers: [p1, p2],
      currPlayers: [p1, p2],
      prevDoorAngle: 0,
      currDoorAngle: 0,
      dt: 1 / 60,
      blockingMode: 'PUSH_PLAYER',
    });
    overlays.update({
      solverId: 'SDF_LOCAL_OPT_XPBD',
      enabled: true,
      doorAngle: 0,
      prevDoorAngle: 0,
      sweptThetaMin: 0,
      sweptThetaMax: 0,
      players: [p1, p2],
      contacts: m2Contacts,
      timeSec: 1.0,
    });
    expect(overlays.isolineMesh.visible).toBe(true);
    expect(overlays.isolineMaterial.uniforms.uUseSwept.value).toBe(0);
    expect(overlays.localOptGroup.visible).toBe(true);
    expect(overlays.localOptMarkers.filter((m) => m.visible).length).toBeGreaterThan(0);

    // M3: Swept annular sector + TOI marker
    const m3Contacts = probe.resolveContacts({
      solverId: 'CCD_CA_TOI',
      serverDoorContacts: [null, null],
      prevPlayers: [p1, p2],
      currPlayers: [p1, p2],
      prevDoorAngle: 0,
      currDoorAngle: -Math.PI / 3,
      dt: 0.1,
      blockingMode: 'PUSH_PLAYER',
    });
    overlays.update({
      solverId: 'CCD_CA_TOI',
      enabled: true,
      doorAngle: -Math.PI / 3,
      prevDoorAngle: 0,
      sweptThetaMin: -Math.PI / 3,
      sweptThetaMax: 0,
      players: [p1, p2],
      contacts: m3Contacts,
      timeSec: 1.5,
    });
    expect(overlays.ccdGroup.visible).toBe(true);
    expect(overlays.sweptSectorMesh.visible).toBe(true);
    expect(overlays.sweptSectorMesh.geometry.drawRange.count).toBeGreaterThan(0);
    expect(overlays.toiMarker.visible).toBe(true);

    // M4: GPU 3D SVSDF sphere tracing + swept isolines + exit gradient field
    const m4Contacts = probe.resolveContacts({
      solverId: 'IMPLICIT_SVSDF',
      serverDoorContacts: [null, null],
      prevPlayers: [p1, p2],
      currPlayers: [p1, p2],
      prevDoorAngle: 0,
      currDoorAngle: -Math.PI / 3,
      dt: 0.1,
      blockingMode: 'PUSH_PLAYER',
    });
    overlays.update({
      solverId: 'IMPLICIT_SVSDF',
      enabled: true,
      doorAngle: -Math.PI / 3,
      prevDoorAngle: 0,
      sweptThetaMin: -Math.PI / 3,
      sweptThetaMax: 0,
      players: [p1, p2],
      contacts: m4Contacts,
      timeSec: 2.0,
    });
    expect(overlays.svsdfVolumeMesh.visible).toBe(true);
    expect(overlays.isolineMesh.visible).toBe(true);
    expect(overlays.isolineMaterial.uniforms.uUseSwept.value).toBe(1);
    expect(overlays.svsdfGradLines.geometry.drawRange.count).toBeGreaterThan(0);

    // Zero new geometries/materials allocated across all 4 method updates
    expect(overlays.getResourceCounts()).toEqual(countsInitial);

    overlays.dispose();
  });

  test('setCameraForShaders sets uIsOrtho and uCamForward accurately for Perspective vs Orthographic cameras', () => {
    const overlays = new DebugOverlays();

    const persp = new THREE.PerspectiveCamera(50, 1.5, 0.1, 100);
    persp.position.set(0, 3, 5);
    persp.lookAt(0, 1, 0);
    persp.updateMatrixWorld(true);
    overlays.setCameraForShaders(persp);
    expect(overlays.svsdfMaterial.uniforms.uIsOrtho.value).toBe(0);

    const ortho = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.1, 50);
    ortho.position.set(0, 12, 0);
    ortho.lookAt(0, 0, 0);
    ortho.updateMatrixWorld(true);
    overlays.setCameraForShaders(ortho);
    expect(overlays.svsdfMaterial.uniforms.uIsOrtho.value).toBe(1);
    const fwd = overlays.svsdfMaterial.uniforms.uCamForward.value as THREE.Vector3;
    expect(fwd.y).toBeCloseTo(-1, 5);

    overlays.dispose();
  });

  test('DebugOverlays.dispose() cleanly disposes every geometry and material in the overlay tree', () => {
    const overlays = new DebugOverlays();
    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>();

    overlays.root.traverse((obj) => {
      const m = obj as THREE.Mesh;
      if (m.geometry) geos.add(m.geometry);
      if (m.material) {
        if (Array.isArray(m.material)) m.material.forEach((mat) => mats.add(mat));
        else mats.add(m.material);
      }
    });

    const geoSpies = [...geos].map((g) => vi.spyOn(g, 'dispose'));
    const matSpies = [...mats].map((m) => vi.spyOn(m, 'dispose'));

    overlays.dispose();

    for (const spy of geoSpies) expect(spy).toHaveBeenCalledTimes(1);
    for (const spy of matSpies) expect(spy).toHaveBeenCalledTimes(1);
    expect(overlays.getResourceCounts()).toEqual({ geometries: 0, materials: 0 });
    expect(overlays.root.children).toHaveLength(0);
    expect(() => overlays.dispose()).not.toThrow();
  });

  test('ShaderMaterial uniforms match every declared uniform in both .frag files 1:1', () => {
    const overlays = new DebugOverlays();
    const svsdfGlsl = readFileSync(resolve(SHADER_DIR, 'svsdfRaymarch.frag'), 'utf8');
    const isolineGlsl = readFileSync(resolve(SHADER_DIR, 'sdfIsoline.frag'), 'utf8');

    expect(Object.keys(overlays.svsdfMaterial.uniforms).sort()).toEqual(
      extractUniformNames(svsdfGlsl)
    );
    expect(Object.keys(overlays.isolineMaterial.uniforms).sort()).toEqual(
      extractUniformNames(isolineGlsl)
    );

    overlays.dispose();
  });

  test('handles >2 colliding contacts safely without buffer overflow and resets stale uniforms on player shrink', () => {
    const overlays = new DebugOverlays();
    const fakeHit = (x: number): CollisionResult3D => ({
      ...createNoCollisionResult(0),
      collided: true,
      penetrationDepth: 0.05,
      contactPoint: { x, y: 1.0, z: 0.1 },
      contactNormal: { x: 0, y: 0, z: 1 },
      debugPayload: { closestTriNormal: { x: 0, y: 0, z: 1 }, bvhVisitedNodes: [0] },
    });

    const tenHits = Array.from({ length: 10 }, (_, i) => fakeHit(i * 0.1));
    const p0 = createPlayerState(0, 0.25);
    const p1 = createPlayerState(0.2, -0.25);

    const contactGeoUuid = overlays.contactNormalLines.geometry.uuid;
    overlays.update({
      solverId: 'DCD_MESH_BVH',
      enabled: true,
      doorAngle: 0,
      prevDoorAngle: 0,
      sweptThetaMin: 0,
      sweptThetaMax: 0,
      players: [p0, p1],
      contacts: tenHits,
      timeSec: 0.1,
    });

    const contactAttr = overlays.contactNormalLines.geometry.getAttribute('position');
    const triAttr = overlays.triNormalLines.geometry.getAttribute('position');
    expect(overlays.contactNormalLines.geometry.drawRange.count).toBeLessThanOrEqual(
      contactAttr.count
    );
    expect(overlays.triNormalLines.geometry.drawRange.count).toBeLessThanOrEqual(triAttr.count);
    expect(overlays.contactNormalLines.geometry.uuid).toBe(contactGeoUuid);

    // M4 with 2 players, then shrink to 0 players + non-colliding
    overlays.update({
      solverId: 'IMPLICIT_SVSDF',
      enabled: true,
      doorAngle: -0.5,
      prevDoorAngle: 0.2,
      sweptThetaMin: 0.2,
      sweptThetaMax: -0.5, // intentionally inverted to verify min/max normalization
      players: [p0, p1],
      contacts: [fakeHit(0)],
      timeSec: 0.2,
    });
    expect(overlays.svsdfMaterial.uniforms.uThetaMin.value).toBeCloseTo(-0.5, 12);
    expect(overlays.svsdfMaterial.uniforms.uThetaMax.value).toBeCloseTo(0.2, 12);

    overlays.update({
      solverId: 'IMPLICIT_SVSDF',
      enabled: true,
      doorAngle: 0,
      prevDoorAngle: 0,
      sweptThetaMin: 0,
      sweptThetaMax: 0,
      players: [],
      contacts: [],
      timeSec: 0.3,
    });
    expect((overlays.svsdfMaterial.uniforms.uPlayerPos0.value as THREE.Vector3).x).toBe(99);
    expect((overlays.svsdfMaterial.uniforms.uPlayerPos1.value as THREE.Vector3).x).toBe(99);
    expect(overlays.svsdfMaterial.uniforms.uHasContact.value).toBe(0);

    overlays.dispose();
  });
});
