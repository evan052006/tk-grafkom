import { describe, expect, test } from 'vitest';
import { SimEngine } from '../src/core/simulation/simEngine';
import { clonePlayerState, NEUTRAL_INPUT, type PlayerInput } from '../src/core/simulation/playerSim';
import { isWithinInteractRadius } from '../src/core/simulation/doorStateMachine';
import { SOLVER_IDS } from '../src/core/solvers/solverFactory';
import { SceneBuilder } from '../src/render/sceneBuilder';
import { DebugOverlays, PresentationDebugProbe } from '../src/render/debugOverlays';
import {
  ClientVisualSmoother,
  computeViewportRects,
} from '../src/render/splitScreenRenderer';
import * as THREE from 'three';

function demoScript(frame: number): [PlayerInput, PlayerInput] {
  const sec = (frame % 240) / 60;
  if (sec < 0.8) {
    return [
      { moveX: 0, moveZ: 1.0, sprint: false, interact: false },
      { moveX: 0, moveZ: -0.8, sprint: false, interact: false },
    ];
  }
  if (sec < 1.2) {
    return [
      { moveX: 0, moveZ: 0, sprint: false, interact: true },
      { ...NEUTRAL_INPUT },
    ];
  }
  return [
    { moveX: 0, moveZ: 1.0, sprint: true, interact: false },
    { moveX: 0, moveZ: 0, sprint: false, interact: sec > 1.35 && sec < 1.65 },
  ];
}

describe('Phase 3 end-to-end integration (SimEngine -> SceneBuilder -> DebugOverlays)', () => {
  test.each(SOLVER_IDS)(
    'runs 180 frames cleanly under asymmetric RTT with zero NaN and stable resource counts (%s)',
    (solverId) => {
      const sim = new SimEngine({
        tickRateHz: 20,
        solverId,
        blockingMode: 'PUSH_PLAYER',
        links: [
          { rttMs: 20, jitterMs: 5 },
          { rttMs: 150, jitterMs: 20 },
        ],
        prngSeed: 421337,
        initialPlayers: [
          { x: 0.0, z: -1.45, yaw: 0 },
          { x: 0.15, z: 1.45, yaw: Math.PI },
        ],
        initialDoorAngle: 0,
      });

      const sceneBuilder = new SceneBuilder();
      const overlays = new DebugOverlays();
      const probe = new PresentationDebugProbe(solverId);
      const smoother = new ClientVisualSmoother();
      const orthoCam = new THREE.OrthographicCamera(-3, 3, 3, -3, 0.1, 40);
      orthoCam.position.set(-0.2, 14, 0);
      orthoCam.up.set(0, 0, -1);
      orthoCam.lookAt(-0.2, 0, 0);
      orthoCam.updateMatrixWorld();

      const initSceneRes = sceneBuilder.getTrackedResourceCounts();
      const initOverlayRes = overlays.getResourceCounts();

      let sawDoorMotion = false;
      let sawIkActivation = false;

      for (let f = 0; f < 180; f++) {
        const inputs = demoScript(f);
        const doorBefore = sim.server.door.angle;
        const playersBefore = sim.server.players.map(clonePlayerState);
        const rec = sim.step(inputs);

        if (Math.abs(sim.server.door.angle - doorBefore) > 1e-4) {
          sawDoorMotion = true;
        }

        if (rec.serverTicked) {
          const doorAfter = sim.server.door.angle;
          const contacts = probe.resolveContacts({
            solverId,
            serverDoorContacts: sim.server.lastEvents?.doorContacts ?? [null, null],
            prevPlayers: playersBefore,
            currPlayers: sim.server.players,
            prevDoorAngle: doorBefore,
            currDoorAngle: doorAfter,
            dt: sim.server.dtServer,
            blockingMode: 'PUSH_PLAYER',
          });

          overlays.update({
            solverId,
            enabled: true,
            doorAngle: doorAfter,
            prevDoorAngle: doorBefore,
            sweptThetaMin: Math.min(doorBefore, doorAfter),
            sweptThetaMax: Math.max(doorBefore, doorAfter),
            players: sim.server.players,
            contacts,
            timeSec: f / 60,
          });
          overlays.setCameraForShaders(orthoCam);
        }

        // Update visual rigs + IK reach + client visual smoothing
        sceneBuilder.doorRig.setAngle(sim.server.door.angle);
        for (let i = 0; i < 2; i++) {
          const smoothPos = smoother.update(i as 0 | 1, sim.clients[i].state.pos, true);
          expect(Number.isFinite(smoothPos.x)).toBe(true);
          expect(Number.isFinite(smoothPos.z)).toBe(true);

          const within = isWithinInteractRadius(
            sim.server.door,
            sim.server.players[i].pos,
            sim.server.doorParams
          );
          const ikBlend = inputs[i].interact && within ? 1.0 : 0.0;
          const res = sceneBuilder.playerRigs[i].updateFromPlayerState(
            sim.server.players[i],
            sim.server.door.angle,
            { ikBlend, showIkLink: ikBlend > 0 }
          );
          if (res.ik) {
            sawIkActivation = true;
            expect(Number.isFinite(res.ik.reachErrorCm)).toBe(true);
          }
        }
      }

      expect(sawDoorMotion).toBe(true);
      expect(sawIkActivation).toBe(true);
      // Zero per-frame resource growth
      expect(sceneBuilder.getTrackedResourceCounts()).toEqual(initSceneRes);
      expect(overlays.getResourceCounts()).toEqual(initOverlayRes);
      expect(computeViewportRects(1280, 720, 'split_40_40_20')).toHaveLength(3);

      overlays.dispose();
      sceneBuilder.dispose();
      expect(sceneBuilder.getTrackedResourceCounts()).toEqual({ geometries: 0, materials: 0 });
      expect(overlays.getResourceCounts()).toEqual({ geometries: 0, materials: 0 });
    }
  );

  test('repeated create -> render -> dispose cycles leave zero leaked tracked resources', () => {
    for (let cycle = 0; cycle < 5; cycle++) {
      const sb = new SceneBuilder();
      const ov = new DebugOverlays();
      const beforeSb = sb.getTrackedResourceCounts();
      const beforeOv = ov.getResourceCounts();
      expect(beforeSb.geometries).toBeGreaterThan(0);
      expect(beforeOv.geometries).toBeGreaterThan(0);

      ov.dispose();
      sb.dispose();

      expect(sb.getTrackedResourceCounts()).toEqual({ geometries: 0, materials: 0 });
      expect(ov.getResourceCounts()).toEqual({ geometries: 0, materials: 0 });
    }
  });
});
