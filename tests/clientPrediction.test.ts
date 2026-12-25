import { describe, expect, test } from 'vitest';
import { SimEngine, type SimConfig } from '../src/core/simulation/simEngine';
import { NEUTRAL_INPUT, type PlayerInput } from '../src/core/simulation/playerSim';
import type { TickRateHz } from '../src/core/network/authoritativeServer';
import { SOLVER_IDS } from '../src/core/solvers/solverFactory';
import type { SolverId } from '../src/core/solvers/solverInterface';
import type { LinkConfig } from '../src/core/network/virtualNetwork';

const idle = NEUTRAL_INPUT;

/**
 * Door-contact scenario: P2 (behind the wall, z < 0) opens the door, which swings
 * toward +Z straight into P1 who is walking down through the doorway.
 */
function doorRush(
  solverId: SolverId,
  tickRateHz: TickRateHz,
  links: LinkConfig[],
  prngSeed = 421337
): SimEngine {
  const config: SimConfig = {
    tickRateHz,
    solverId,
    blockingMode: 'PUSH_PLAYER',
    links,
    prngSeed,
    initialPlayers: [{ x: 0.1, z: 1.6, yaw: Math.PI }, { x: 0.6, z: -1.2 }],
  };
  const sim = new SimEngine(config);
  sim.run(180, (f): PlayerInput[] => [
    f < 60 ? { ...idle, moveZ: -1 } : idle,
    { ...idle, interact: f === 8 },
  ]);
  sim.settle();
  return sim;
}

const LAN: LinkConfig[] = [
  { rttMs: 0, jitterMs: 0 },
  { rttMs: 0, jitterMs: 0 },
];
const HIGH: LinkConfig[] = [
  { rttMs: 150, jitterMs: 15 },
  { rttMs: 150, jitterMs: 15 },
];
const ASYM: LinkConfig[] = [
  { rttMs: 20, jitterMs: 5 },
  { rttMs: 150, jitterMs: 20 },
];

describe('Client-side prediction + rollback reconciliation (Section 3.2)', () => {
  test.each(SOLVER_IDS.flatMap((id) => ([10, 20, 30, 60] as TickRateHz[]).map((hz) => [id, hz] as const)))(
    'Phase 2 Verification: RTT = 0 gives zero desync (%s @ %i Hz)',
    (solverId, hz) => {
      const sim = doorRush(solverId, hz, LAN);
      for (const c of sim.clients) {
        expect(c.desync.length).toBeGreaterThan(0);
        expect(Math.max(...c.desync.map((d) => d.errorCm))).toBe(0);
      }
      // The door really did hit P1: the server pushed it and the client adopted the push.
      expect(sim.clients[0].corrections.length).toBeGreaterThan(0);
      expect(sim.clients[0].state.pos).toEqual(sim.server.players[0].pos);
    }
  );

  test.each(SOLVER_IDS)(
    'Phase 2 Verification: RTT = 150 ms produces desync that reconciles exactly (%s)',
    (solverId) => {
      const sim = doorRush(solverId, 20, HIGH);
      const p1 = sim.clients[0];
      const [s1] = sim.summary();

      // Desync appears ...
      expect(s1.desyncMaxCm).toBeGreaterThan(0.1);
      expect(s1.corrections).toBeGreaterThan(0);
      expect(s1.maxCorrectionSpikeCm).toBeGreaterThan(0);
      expect(p1.corrections.every((c) => Number.isFinite(c.spikeCm) && c.replayed >= 0)).toBe(true);

      // ... and is reconciled: once the door stops, later acks match and the
      // predicted state equals the authoritative one.
      const tail = p1.desync.slice(-10);
      expect(tail.every((d) => d.errorCm === 0 && d.postTickErrorCm === 0)).toBe(true);
      expect(p1.state.pos).toEqual(sim.server.players[0].pos);
      expect(p1.state.yaw).toBe(sim.server.players[0].yaw);
    }
  );

  test('reconciliation is deterministic: identical replays give identical desync / corrections', () => {
    const a = doorRush('IMPLICIT_SVSDF', 20, HIGH);
    const b = doorRush('IMPLICIT_SVSDF', 20, HIGH);
    expect(a.clients[0].desync).toEqual(b.clients[0].desync);
    expect(a.clients[0].corrections).toEqual(b.clients[0].corrections);
    expect(a.records).toEqual(b.records);
  });

  test('the jitter pattern is identical across M1-M4 (only the solver changes)', () => {
    const arrivalTimes = SOLVER_IDS.map((id) =>
      doorRush(id, 20, HIGH).clients.map((c) => c.desync.map((d) => d.timeMs))
    );
    for (const t of arrivalTimes.slice(1)) expect(t).toEqual(arrivalTimes[0]);
    // ... while a different seed changes it
    const other = doorRush('IMPLICIT_SVSDF', 20, HIGH, 7).clients.map((c) => c.desync.map((d) => d.timeMs));
    expect(other).not.toEqual(arrivalTimes[0]);
  });

  test('without door contact, prediction is exact even at 150 ms RTT (no rollbacks)', () => {
    const sim = new SimEngine({
      tickRateHz: 10,
      solverId: 'CCD_CA_TOI',
      blockingMode: 'PUSH_PLAYER',
      links: HIGH,
      prngSeed: 99,
      initialPlayers: [{ x: -3, z: -3 }, { x: 3, z: 3 }],
    });
    sim.run(240, (f) => [
      { ...idle, moveX: Math.sin(f / 20), moveZ: Math.cos(f / 30), sprint: f % 90 < 45 },
      { ...idle, moveX: -0.6, moveZ: f < 120 ? 0.4 : -0.4 },
    ]);
    sim.settle();
    for (const [i, c] of sim.clients.entries()) {
      expect(c.corrections.length).toBe(0);
      expect(Math.max(...c.desync.map((d) => d.postTickErrorCm))).toBe(0);
      expect(c.state.pos).toEqual(sim.server.players[i].pos);
    }
  });

  test('S5-style asymmetric latency (20 ms vs 150 ms): both clients converge to the server', () => {
    const sim = doorRush('SDF_LOCAL_OPT_XPBD', 20, ASYM);
    const [p1, p2] = sim.summary();
    expect(p1.corrections).toBeGreaterThan(0);
    expect(p2.corrections).toBe(0); // P2 never touches the door
    sim.clients.forEach((c, i) => expect(c.state.pos).toEqual(sim.server.players[i].pos));
  });

  test('rollback replays exactly the unacknowledged inputs', () => {
    const sim = doorRush('CCD_CA_TOI', 20, HIGH);
    for (const c of sim.clients[0].corrections) {
      expect(c.replayed).toBeGreaterThan(0);
      // ~150 ms of 60 Hz inputs (+ one server tick + jitter) in flight
      expect(c.replayed).toBeLessThanOrEqual(Math.ceil((150 + 15 + 50) / (1000 / 60)) + 1);
    }
  });
});
