import { describe, expect, test } from 'vitest';
import {
  InputRecorder,
  ReplayTraceRecorder,
  parseRecording,
  runReplay,
  serializeRecording,
  simConfigFromRecording,
  type InputRecording,
} from '../src/core/simulation/replayManager';
import {
  CORE_SCENARIO_IDS,
  NETWORK_CONDITIONS,
  createCrowdScenario,
  generateScenario,
  getScenario,
} from '../src/core/simulation/syntheticScenarios';
import { CrowdSimEngine, SimEngine } from '../src/core/simulation/simEngine';
import { SOLVER_IDS } from '../src/core/solvers/solverFactory';
import { GAMEPAD_BUTTONS, GamepadManager } from '../src/input/gamepadManager';
import { KeyboardFallback } from '../src/input/keyboardFallback';
import { LiveInputSampler } from '../src/input/liveInput';
import { fakePad } from './helpers/fakeGamepad';

/**
 * Phase 4 verification (Section 7.1): "Rekaman 2 stik yang diputar ulang lintas
 * M1-M4 menghasilkan jejak input dan jitter identik 100%."
 */

/**
 * Emulates a 4 s two-gamepad session through the real GamepadManager ->
 * LiveInputSampler path (noisy analog sticks, A/Cross presses, RB/R1 sprint),
 * running a live SimEngine while InputRecorder captures it — exactly what the
 * browser does when R is pressed.
 */
function recordEmulatedTwoPadSession(): { recording: InputRecording; live: SimEngine; liveDigest: ReturnType<ReplayTraceRecorder['digest']> } {
  const pads = [fakePad(0, 'Xbox Wireless Controller'), fakePad(1, 'DualSense Wireless Controller')];
  const sampler = new LiveInputSampler(new GamepadManager(() => pads), new KeyboardFallback(null));
  const config = {
    tickRateHz: 20 as const,
    solverId: 'CCD_CA_TOI' as const,
    blockingMode: 'PUSH_PLAYER' as const,
    links: NETWORK_CONDITIONS.Asymmetric.map((l) => ({ ...l })),
    prngSeed: 421337,
    initialPlayers: [
      { x: 0.0, z: -1.45, yaw: 0 },
      { x: 0.15, z: 1.45, yaw: Math.PI },
    ],
    initialDoorAngle: 0,
    door: { omega: Math.PI, cooldownMs: 150 },
  };
  const live = new SimEngine(config);
  const trace = new ReplayTraceRecorder(live);
  const recorder = new InputRecorder({
    scenarioId: 'live_emulated_two_pads',
    prngSeed: config.prngSeed,
    initialState: {
      p1: { ...config.initialPlayers[0] },
      p2: { ...config.initialPlayers[1] },
      doorAngleDeg: 0,
    },
    source: 'live',
    simConfig: {
      tickRateHz: 20,
      blockingMode: 'PUSH_PLAYER',
      doorOmegaDeg: 180,
      cooldownMs: 150,
      links: [config.links[0], config.links[1]],
      solverId: 'CCD_CA_TOI',
    },
  });

  for (let f = 0; f < 240; f++) {
    const t = f / 60;
    // P1: pushes up (into its viewport = +Z) with a wobbly analog stick, presses A at 0.6 s, sprints later.
    pads[0].set([0.08 * Math.sin(f * 0.37), -(0.55 + 0.4 * Math.sin(t * 2.1))], {
      [GAMEPAD_BUTTONS.A_CROSS]: f >= 36 && f < 40,
      [GAMEPAD_BUTTONS.RB_R1]: t > 2.2,
    });
    // P2: small circles, slams the door twice.
    pads[1].set([0.3 * Math.cos(t * 3), 0.3 * Math.sin(t * 3)], {
      [GAMEPAD_BUTTONS.A_CROSS]: (f >= 90 && f < 94) || (f >= 150 && f < 154),
    });
    const { inputs } = sampler.sample();
    const rec = live.step(inputs);
    recorder.record(rec.frame, inputs);
    trace.afterStep(inputs, rec);
  }
  return { recording: recorder.finish(), live, liveDigest: trace.digest() };
}

describe('Phase 4 Verification: 2-pad recording replayed across M1-M4', () => {
  const session = recordEmulatedTwoPadSession();
  const json = serializeRecording(session.recording);
  const fromDisk = parseRecording(json);
  const replays = SOLVER_IDS.map((solverId) => runReplay(fromDisk, { solverId }));

  test('the take really is analog 2-pad input (non-trivial values on both players)', () => {
    const f = session.recording.frames;
    expect(new Set(f.map((x) => x.p1.moveZ)).size).toBeGreaterThan(50);
    expect(new Set(f.map((x) => x.p2.moveX)).size).toBeGreaterThan(50);
    expect(f.some((x) => x.p1.sprint)).toBe(true);
    expect(f.filter((x) => x.p2.interact).length).toBe(8);
  });

  test('input trace is 100% identical across M1-M4 and equal to the live session', () => {
    for (const r of replays) {
      expect(r.digest.inputHash).toBe(session.liveDigest.inputHash);
      expect(r.digest.inputEvents).toBe(480);
    }
  });

  test('jitter trace (every packet t_send / t_arrive + server ack order) is 100% identical across M1-M4', () => {
    const withEvents = SOLVER_IDS.map((solverId) => runReplay(fromDisk, { solverId, keepPacketEvents: true }));
    for (const r of withEvents) {
      expect(r.digest.jitterHash).toBe(session.liveDigest.jitterHash);
      expect(r.packets).toEqual(withEvents[0].packets);
    }
    // ... and the asymmetric link really jitters: P2 one-way delays spread over 75 +- 20 ms.
    const p2Up = withEvents[0].packets!.filter((p) => p.direction === 'up' && p.clientId === 1);
    const delays = p2Up.map((p) => p.arriveTimeMs - p.sendTimeMs);
    expect(Math.min(...delays)).toBeGreaterThanOrEqual(55);
    expect(Math.max(...delays)).toBeLessThanOrEqual(95 + 1000 / 60);
    expect(new Set(delays.map((d) => d.toFixed(3))).size).toBeGreaterThan(100);
  });

  test('replaying with the recording method reproduces the live state trace bit-for-bit', () => {
    const same = replays.find((r) => r.solverId === 'CCD_CA_TOI')!;
    expect(same.digest.stateHash).toBe(session.liveDigest.stateHash);
    expect(same.records).toEqual(session.live.records);
  });

  test('replays are deterministic run to run for every method', () => {
    for (const solverId of SOLVER_IDS) {
      const again = runReplay(fromDisk, { solverId });
      const first = replays.find((r) => r.solverId === solverId)!;
      expect(again.digest).toEqual(first.digest);
    }
  });
});

describe('Phase 4 Verification: synthetic S1-S5 replays across M1-M4', () => {
  test.each(CORE_SCENARIO_IDS)('%s: identical input + jitter traces for M1-M4', (id) => {
    const rec = generateScenario(id);
    const runs = SOLVER_IDS.map((solverId) => runReplay(rec, { solverId }));
    for (const r of runs) {
      expect(r.digest.frames).toBe(480);
      expect(r.digest.inputHash).toBe(runs[0].digest.inputHash);
      expect(r.digest.jitterHash).toBe(runs[0].digest.jitterHash);
      for (const rec2 of r.records) {
        for (const p of [...rec2.serverPos, ...rec2.clientPos]) {
          expect(Number.isFinite(p.x) && Number.isFinite(p.z)).toBe(true);
        }
      }
    }
  });

  test('variants (S1 omega 360 + HARD_BLOCK, S3 0 ms cooldown) and other networks keep the traces identical', () => {
    const cases = [
      { id: 'S1_door_slam' as const, over: getScenario('S1_door_slam').variants[3].overrides },
      { id: 'S3_simultaneous_interaction' as const, over: getScenario('S3_simultaneous_interaction').variants[1].overrides },
      { id: 'S2_sprint_crossing' as const, over: { links: NETWORK_CONDITIONS.High, tickRateHz: 30 as const } },
    ];
    for (const { id, over } of cases) {
      const rec = generateScenario(id);
      const runs = SOLVER_IDS.map((solverId) => runReplay(rec, { solverId, ...over }));
      for (const r of runs) {
        expect(r.digest.inputHash).toBe(runs[0].digest.inputHash);
        expect(r.digest.jitterHash).toBe(runs[0].digest.jitterHash);
      }
    }
  });

  test('the scenarios exercise the door: every method registers door contacts in S1, S2 and S4', () => {
    for (const id of ['S1_door_slam', 'S2_sprint_crossing', 'S4_handle_corner_grazing'] as const) {
      const rec = generateScenario(id);
      for (const solverId of SOLVER_IDS) {
        const sim = new SimEngine(simConfigFromRecording(rec, { solverId }));
        let contacts = 0;
        for (const f of rec.frames) {
          if (sim.step([f.p1, f.p2]).serverTicked) {
            contacts += sim.server.lastEvents!.doorContacts.filter((c) => c?.collided).length;
          }
        }
        expect(contacts, `${id} / ${solverId}`).toBeGreaterThan(0);
      }
    }
  });

  test('S2 P1 crosses the doorway at sprint speed in every method', () => {
    for (const solverId of SOLVER_IDS) {
      const r = runReplay(generateScenario('S2_sprint_crossing'), { solverId });
      expect(r.sim.server.players[0].pos.z).toBeGreaterThan(2.0);
    }
  });
});

describe('Phase 4 Verification: S6 crowd inputs are method independent', () => {
  test('N = 10 crowd: identical per-agent input streams for M1-M4, deterministic per method', () => {
    const sc = createCrowdScenario(10, { durationSec: 3 });
    const finals = SOLVER_IDS.map((solverId) => {
      const run = () => {
        const sim = new CrowdSimEngine({
          tickRateHz: 20,
          solverId,
          blockingMode: 'PUSH_PLAYER',
          agents: sc.agents,
          initialDoorAngles: sc.initialDoorAngles,
        });
        const seen: string[] = [];
        sim.run(sc.frames, (f) => {
          const inputs = sc.inputsAt(f);
          seen.push(JSON.stringify(inputs));
          return inputs;
        });
        return { seen, pos: sim.cells.map((c) => ({ ...c.players[0].pos })) };
      };
      const a = run();
      const b = run();
      expect(b.pos).toEqual(a.pos);
      return a;
    });
    for (const f of finals) expect(f.seen).toEqual(finals[0].seen);
  });
});
