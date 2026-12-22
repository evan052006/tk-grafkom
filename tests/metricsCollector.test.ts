import { describe, expect, test } from 'vitest';
import {
  MetricsCollector,
  capsuleDoorClearance,
  detectTunneling,
  emptySamples,
  firstContactAngle,
  isHandleReachable,
  mergeSamples,
  playerDoorClearance,
  summarizeSamples,
} from '../src/core/telemetry/metricsCollector';
import { DEFAULT_DOOR_CONFIG, evalCompositeDoorSdfWorld } from '../src/core/geometry/compositeDoorSdf';
import { createPlayerState, playerCapsules } from '../src/core/simulation/playerSim';
import { SimEngine } from '../src/core/simulation/simEngine';
import { ReplayInputSource, simConfigFromRecording, type ReplayOverrides } from '../src/core/simulation/replayManager';
import { generateScenario, type CoreScenarioId } from '../src/core/simulation/syntheticScenarios';
import type { CollisionResult3D, SolverInput3D } from '../src/core/solvers/solverInterface';

const W = DEFAULT_DOOR_CONFIG.width;
const v = (x: number, z: number) => ({ x, y: 0, z });

function runCollected(id: CoreScenarioId, over: ReplayOverrides, mutate?: (sim: SimEngine) => void) {
  const rec = generateScenario(id);
  const sim = new SimEngine(simConfigFromRecording(rec, over));
  mutate?.(sim);
  const mc = new MetricsCollector(sim);
  const src = new ReplayInputSource(rec);
  for (let f = 0; f < src.length; f++) {
    const inputs = src.inputsAt(f);
    mc.beforeStep();
    mc.afterStep(inputs, sim.step(inputs));
  }
  return { sim, mc, metrics: summarizeSamples(mc.finish()) };
}

describe('Independent tunneling detector (Table 2, Section 7.3 #6)', () => {
  test('COM crossing a closed door between hinge and free end is tunneling', () => {
    expect(detectTunneling(v(0, -0.3), 0, v(0, 0.3), 0)).toEqual({ attempt: true, tunneled: true });
  });

  test('passing around the free end, or through the open doorway, is not', () => {
    // beyond the free end (hinge at x = -0.5, so the tip is at x = +0.5)
    expect(detectTunneling(v(0.7, -0.3), 0, v(0.7, 0.3), 0).tunneled).toBe(false);
    // door open at +90 deg (leaf along -Z at x = -0.5): walking through the doorway
    const open = detectTunneling(v(0, -0.6), Math.PI / 2, v(0, 0.6), Math.PI / 2);
    expect(open.tunneled).toBe(false);
  });

  test('a door sweeping through a standing character is tunneling (rotating frame)', () => {
    // character at (0, +0.35); door swings from 0 to -60 deg (free end toward +Z) in one tick
    const r = detectTunneling(v(0, 0.35), 0, v(0, 0.35), -Math.PI / 3);
    expect(r.tunneled).toBe(true);
    // a door that stops before reaching the character does not tunnel
    expect(detectTunneling(v(0, 0.35), 0, v(0, 0.35), -0.2).tunneled).toBe(false);
  });

  test('far-away motion is not even an attempt', () => {
    expect(detectTunneling(v(3, -2), 0, v(3, -1.9), 0)).toEqual({ attempt: false, tunneled: false });
  });
});

describe('Ground-truth penetration and HARD_BLOCK reference', () => {
  test('capsule clearance matches a dense brute-force minimum of the composite SDF', () => {
    const s = createPlayerState(0.1, 0.25, Math.PI);
    for (const theta of [0, -0.4, 0.9]) {
      for (const c of playerCapsules(s)) {
        let brute = Infinity;
        for (let i = 0; i <= 2000; i++) {
          const u = i / 2000;
          const p = { x: c.a.x + (c.b.x - c.a.x) * u, y: c.a.y + (c.b.y - c.a.y) * u, z: c.a.z + (c.b.z - c.a.z) * u };
          brute = Math.min(brute, evalCompositeDoorSdfWorld(p, theta) - c.radius);
        }
        expect(capsuleDoorClearance(c, theta)).toBeLessThanOrEqual(brute + 1e-6);
        expect(capsuleDoorClearance(c, theta)).toBeGreaterThan(brute - 2e-3);
      }
    }
  });

  test('a character overlapping the leaf has negative clearance; a far one is +Infinity', () => {
    expect(playerDoorClearance(createPlayerState(0, 0.05), 0)).toBeLessThan(-0.1);
    expect(playerDoorClearance(createPlayerState(0, 1.5), 0)).toBeGreaterThan(0);
    expect(playerDoorClearance(createPlayerState(4, 4), 0)).toBe(Infinity);
  });

  test('firstContactAngle finds the first contact of a sweep (dense-scan reference)', () => {
    const players = [createPlayerState(0.05, 0.45, Math.PI)];
    const ideal = firstContactAngle(players, 0, -Math.PI / 2)!;
    expect(ideal).not.toBeNull();
    let ref: number | null = null;
    for (let i = 0; i <= 900; i++) {
      const th = (-Math.PI / 2) * (i / 900);
      if (playerDoorClearance(players[0], th) <= 0) {
        ref = th;
        break;
      }
    }
    expect(Math.abs(ideal - ref!)).toBeLessThan((Math.PI / 2) / 900 + 1e-6);
    expect(playerDoorClearance(players[0], ideal)).toBeLessThanOrEqual(1e-6);
    // sweeping away from the character never touches it
    expect(firstContactAngle(players, 0, Math.PI / 2)).toBeNull();
  });

  test('handle reachability: within arm reach next to the handle, not from 0.9 m away', () => {
    expect(isHandleReachable(createPlayerState(0.3, 0.4, Math.PI), 0)).toBe(true);
    expect(isHandleReachable(createPlayerState(0.3, 1.5, Math.PI), 0)).toBe(false);
  });
});

describe('MetricsCollector on replays', () => {
  test('S1 door slam: deterministic, finite, contacts measured, one log row per server tick', () => {
    const a = runCollected('S1_door_slam', { solverId: 'SDF_LOCAL_OPT_XPBD' });
    const b = runCollected('S1_door_slam', { solverId: 'SDF_LOCAL_OPT_XPBD' });
    expect(a.metrics).toEqual(b.metrics);
    for (const [k, val] of Object.entries(a.metrics)) expect(Number.isFinite(val), k).toBe(true);
    expect(a.metrics.frames).toBe(480);
    expect(a.metrics.server_ticks).toBe(160); // 8 s at 20 Hz
    expect(a.mc.tickLog).toHaveLength(160);
    expect(a.metrics.solver_contacts).toBeGreaterThan(0);
    expect(a.metrics.door_attempts).toBeGreaterThan(0);
    expect(a.metrics.tunneling_events).toBe(0);
    expect(a.metrics.max_correction_spike_cm).toBeGreaterThan(0); // the door pushes P1
    expect(a.metrics.desync_angle_p95_deg).toBeGreaterThan(0);
  });

  test('a solver that never collides tunnels through the door — caught by the independent detector', () => {
    const passThrough = (sim: SimEngine) => {
      for (const solver of [sim.server.solver, ...sim.clients.map((c) => c.solver)]) {
        (solver as { solve: (i: SolverInput3D) => CollisionResult3D }).solve = (input) => ({
          collided: false,
          resolvedRootDelta: { x: 0, y: 0, z: 0 },
          resolvedDoorAngle: input.currDoorAngle,
          penetrationDepth: 0,
          contactNormal: { x: 0, y: 0, z: 1 },
          contactPoint: null,
          toi: 1,
          iterationsUsed: 0,
          computeTimeUs: 0,
          debugPayload: {},
        });
      }
    };
    // S1: the door swings straight through P1 standing at (0, 0.35).
    const ghost = runCollected('S1_door_slam', { solverId: 'DCD_MESH_BVH' }, passThrough);
    expect(ghost.metrics.tunneling_events).toBeGreaterThan(0);
    expect(ghost.metrics.tunneling_rate).toBeGreaterThan(0);
    expect(ghost.metrics.tunneled).toBe(1);
    expect(ghost.metrics.max_penetration_cm).toBeGreaterThan(5);
    const real = runCollected('S1_door_slam', { solverId: 'DCD_MESH_BVH' });
    expect(real.metrics.tunneling_events).toBe(0);
    expect(real.metrics.max_penetration_cm).toBeLessThan(ghost.metrics.max_penetration_cm);
  });

  test('HARD_BLOCK (S1, 360 deg/s) measures the stop-angle error; PUSH_PLAYER records none', () => {
    const hb = runCollected('S1_door_slam', { solverId: 'CCD_CA_TOI', blockingMode: 'HARD_BLOCK', doorOmegaDeg: 360 });
    expect(hb.metrics.blocking_events).toBeGreaterThan(0);
    expect(hb.metrics.angular_blocking_err_deg).toBeLessThan(10);
    const push = runCollected('S1_door_slam', { solverId: 'CCD_CA_TOI' });
    expect(push.metrics.blocking_events).toBe(0);
    expect(push.metrics.angular_blocking_err_deg).toBe(0);
  });

  test('asymmetric latency (S5a) raises desync over the LAN run of the same pattern', () => {
    const lan = runCollected('S1_door_slam', { solverId: 'IMPLICIT_SVSDF' });
    const asym = runCollected('S5a_asym_door_slam', { solverId: 'IMPLICIT_SVSDF' });
    expect(asym.metrics.desync_angle_p95_deg).toBeGreaterThan(lan.metrics.desync_angle_p95_deg);
    expect(asym.metrics.desync_posttick_p95_cm).toBeGreaterThanOrEqual(lan.metrics.desync_posttick_p95_cm);
  });

  test('samples merge (S5 = S5a + S5b + S5c pooled) and an empty run summarises to zeros', () => {
    const parts = (['S5a_asym_door_slam', 'S5b_asym_sprint_crossing'] as const).map(
      (id) => runCollected(id, { solverId: 'DCD_MESH_BVH' }).mc.finish()
    );
    const merged = summarizeSamples(mergeSamples(parts));
    expect(merged.frames).toBe(960);
    expect(merged.solver_contacts).toBe(parts[0].solverContacts + parts[1].solverContacts);
    expect(merged.max_penetration_cm).toBe(
      Math.max(summarizeSamples(parts[0]).max_penetration_cm, summarizeSamples(parts[1]).max_penetration_cm)
    );
    const zero = summarizeSamples(emptySamples());
    for (const val of Object.values(zero)) expect(val).toBe(0);
  });

  test('door width constant matches Table 1', () => {
    expect(W).toBe(1.0);
  });
});
