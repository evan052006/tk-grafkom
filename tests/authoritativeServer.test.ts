import { describe, expect, test } from 'vitest';
import { AuthoritativeServer, type TickRateHz } from '../src/core/network/authoritativeServer';
import type { InputPacket } from '../src/core/network/protocol';
import type { Packet } from '../src/core/network/virtualNetwork';
import { SimEngine } from '../src/core/simulation/simEngine';
import {
  NEUTRAL_INPUT,
  createPlayerState,
  playerCapsules,
  stepPlayer,
  type PlayerInput,
} from '../src/core/simulation/playerSim';
import { evalCompositeDoorSdfWorld } from '../src/core/geometry/compositeDoorSdf';
import { createSolver, SOLVER_IDS } from '../src/core/solvers/solverFactory';
import type { BlockingMode } from '../src/core/solvers/solverInterface';

const press: PlayerInput = { ...NEUTRAL_INPUT, interact: true };

function arrival(clientId: number, seq: number, input: PlayerInput, t: number) {
  const packet: Packet<InputPacket> = {
    sendTimeMs: t,
    arriveTimeMs: t,
    payload: { clientId, seq, input },
  };
  return { clientId, packet };
}

function makeServer(cooldownMs: number, blockingMode: BlockingMode = 'PUSH_PLAYER') {
  return new AuthoritativeServer({
    tickRateHz: 20,
    solverId: 'IMPLICIT_SVSDF',
    blockingMode,
    door: { cooldownMs },
    // S3 layout: P1 at (0, -0.9), P2 at (0, +0.9)
    initialPlayers: [createPlayerState(0, -0.9), createPlayerState(0, 0.9, Math.PI)],
  });
}

/** Worst capsule penetration against the door at `theta`, in cm. */
function penetrationCm(state: ReturnType<typeof createPlayerState>, theta: number): number {
  let worst = 0;
  for (const c of playerCapsules(state)) {
    for (let i = 0; i <= 8; i++) {
      const t = i / 8;
      const p = { x: c.a.x + (c.b.x - c.a.x) * t, y: c.a.y + (c.b.y - c.a.y) * t, z: c.a.z + (c.b.z - c.a.z) * t };
      worst = Math.max(worst, c.radius - evalCompositeDoorSdfWorld(p, theta));
    }
  }
  return worst * 100;
}

describe('Authoritative server: race condition rule', () => {
  test('simultaneous presses with 0 ms cooldown: processed in t_arrive order, P1 first on ties', () => {
    const tie = makeServer(0);
    tie.runTick(0, [arrival(0, 0, press, 10), arrival(1, 0, press, 10)]);
    // P1 (z < 0) opens NEG, then P2 immediately toggles it to CLOSING
    expect(tie.lastEvents?.acceptedInteractions.map((e) => e.clientId)).toEqual([0, 1]);
    expect(tie.door.state).toBe('CLOSED'); // closing from 0 settles at once

    const p2First = makeServer(0);
    p2First.runTick(0, [arrival(1, 0, press, 5), arrival(0, 0, press, 10)]);
    expect(p2First.lastEvents?.acceptedInteractions.map((e) => e.clientId)).toEqual([1, 0]);
  });

  test('with the realistic 150 ms cooldown only the first arrival wins, and it decides the swing', () => {
    const s = makeServer(150);
    s.runTick(0, [arrival(0, 0, press, 10), arrival(1, 0, press, 40)]);
    expect(s.lastEvents?.acceptedInteractions.map((e) => e.clientId)).toEqual([0]);
    expect(s.door.state).toBe('OPENING_NEG'); // away from P1 who stands at z < 0
    expect(s.door.angle).toBeLessThan(0);

    const s2 = makeServer(150);
    s2.runTick(0, [arrival(1, 0, press, 10), arrival(0, 0, press, 40)]);
    expect(s2.door.state).toBe('OPENING_POS'); // away from P2 at z > 0
  });

  test('holding the button only triggers once (rising edge) and stale seqs are ignored', () => {
    const s = makeServer(0);
    s.runTick(0, [arrival(0, 0, press, 0), arrival(0, 1, press, 16), arrival(0, 2, press, 33)]);
    expect(s.lastEvents?.acceptedInteractions.length).toBe(1);
    s.runTick(50, [arrival(0, 1, NEUTRAL_INPUT, 50)]);
    expect(s.lastEvents?.inputsProcessed).toBe(0);
    expect(s.lastProcessedSeq[0]).toBe(2);
  });
});

describe('Authoritative server: door blocking reaction', () => {
  const swing = (solverId: (typeof SOLVER_IDS)[number], mode: BlockingMode) => {
    const s = new AuthoritativeServer({
      tickRateHz: 10,
      solverId,
      blockingMode: mode,
      door: { omega: 2 * Math.PI, cooldownMs: 0 }, // 360 deg/s stress
      // S1: P1 stands in the swing arc at (0.0, 0.35); P2 triggers from the -Z side
      initialPlayers: [createPlayerState(0.0, 0.35), createPlayerState(0.6, -1.2)],
    });
    s.runTick(0, [arrival(1, 0, press, 0)]);
    for (let t = 1; t < 10; t++) s.runTick(t * 100, []);
    return s;
  };

  test.each(SOLVER_IDS)('PUSH_PLAYER (%s): the door completes its 36 deg/tick swing and shoves P1 clear', (id) => {
    const s = swing(id, 'PUSH_PLAYER');
    expect(s.door.state).toBe('OPEN_NEG');
    expect(s.door.angle).toBeCloseTo(-Math.PI / 2, 12);
    const p1 = s.players[0];
    expect(Math.hypot(p1.pos.x, p1.pos.z - 0.35)).toBeGreaterThan(0.1); // P1 was moved
    expect(penetrationCm(p1, s.door.angle)).toBeLessThan(2);
  });

  const expectBlocked = (s: AuthoritativeServer) => {
    expect(s.door.state).toBe('OPENING_NEG');
    // Discrete methods (M1, M2) revert to the previous angle (0); CCD stops at its TOI.
    expect(s.door.angle).toBeLessThanOrEqual(0);
    expect(s.door.angle).toBeGreaterThan(-Math.PI / 2);
    const p1 = s.players[0];
    expect(Math.hypot(p1.pos.x, p1.pos.z - 0.35)).toBeLessThan(0.15); // barely moved
    expect(penetrationCm(p1, s.door.angle)).toBeLessThan(2);
  };

  test.each(['DCD_MESH_BVH', 'SDF_LOCAL_OPT_XPBD', 'CCD_CA_TOI'] as const)(
    'HARD_BLOCK (%s): the door stops at the contact angle instead of passing P1',
    (id) => expectBlocked(swing(id, 'HARD_BLOCK'))
  );

  // Known Phase 1 limitation, kept visible on purpose: ImplicitSvsdfSolver reports the
  // angle of DEEPEST penetration (theta* of the worst capsule point) as its TOI, not the
  // first-contact angle. Under HARD_BLOCK the door therefore stops inside the player,
  // the overlap is resolved, and the door creeps through over a few ticks.
  // Flip this to a normal test once M4's contact-angle estimate is fixed.
  test.fails('HARD_BLOCK (IMPLICIT_SVSDF): door should stop at first contact [known M4 TOI issue]', () =>
    expectBlocked(swing('IMPLICIT_SVSDF', 'HARD_BLOCK'))
  );
});

describe('Shared player step', () => {
  test('deadzone, walk vs sprint speed and facing follow Table 1', () => {
    const solver = createSolver('IMPLICIT_SVSDF');
    const ctx = { solver, doorAngle: 0, blockingMode: 'PUSH_PLAYER' as const, dt: 1 / 60 };
    const start = createPlayerState(-3, -3);

    const dead = stepPlayer(start, { ...NEUTRAL_INPUT, moveX: 0.1, moveZ: 0.1 }, ctx).state;
    expect(dead.pos).toEqual(start.pos);

    const walk = stepPlayer(start, { ...NEUTRAL_INPUT, moveX: 1 }, ctx).state;
    expect(walk.pos.x - start.pos.x).toBeCloseTo(3.0 / 60, 12);
    expect(walk.yaw).toBeCloseTo(Math.PI / 2, 12);

    const sprint = stepPlayer(start, { ...NEUTRAL_INPUT, moveZ: 1, sprint: true }, ctx).state;
    expect(sprint.pos.z - start.pos.z).toBeCloseTo(6.0 / 60, 12);
    expect(sprint.speed).toBe(6.0);
  });

  test('walls stop the player; the closed door blocks the opening', () => {
    const solver = createSolver('IMPLICIT_SVSDF');
    const ctx = { solver, doorAngle: 0, blockingMode: 'PUSH_PLAYER' as const, dt: 1 / 60 };
    let wall = createPlayerState(2, -1);
    let door = createPlayerState(0, -1);
    for (let i = 0; i < 120; i++) {
      wall = stepPlayer(wall, { ...NEUTRAL_INPUT, moveZ: 1 }, ctx).state;
      door = stepPlayer(door, { ...NEUTRAL_INPUT, moveZ: 1 }, ctx).state;
    }
    expect(wall.pos.z).toBeLessThan(0);
    expect(door.pos.z).toBeLessThan(0);
    expect(penetrationCm(door, 0)).toBeLessThan(1);
  });
});

describe('Fixed timestep accumulator', () => {
  test.each([10, 20, 30, 60] as TickRateHz[])('%i Hz runs exactly f_tick server ticks per second of frames', (hz) => {
    const sim = new SimEngine({
      tickRateHz: hz,
      solverId: 'SDF_LOCAL_OPT_XPBD',
      blockingMode: 'PUSH_PLAYER',
      links: [{ rttMs: 0, jitterMs: 0 }, { rttMs: 0, jitterMs: 0 }],
      prngSeed: 1,
      initialPlayers: [{ x: -3, z: -3 }, { x: 3, z: 3 }],
    });
    sim.run(120, () => [NEUTRAL_INPUT, NEUTRAL_INPUT]);
    expect(sim.server.tick).toBe(2 * hz);
    expect(sim.records.filter((r) => r.serverTicked).length).toBe(2 * hz);
  });
});
