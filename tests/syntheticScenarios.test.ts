import { readFileSync, readdirSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import {
  CORE_SCENARIO_IDS,
  NETWORK_CONDITIONS,
  S6_CROWD_SIZES,
  createCrowdScenario,
  generateAllCoreScenarios,
  generateScenario,
  getScenario,
  scenariosInGroup,
} from '../src/core/simulation/syntheticScenarios';
import { parseRecording, type InputRecording } from '../src/core/simulation/replayManager';
import { CrowdSimEngine } from '../src/core/simulation/simEngine';

const RECORDINGS_DIR = new URL('../recordings/', import.meta.url);

function pressFrames(rec: InputRecording, player: 'p1' | 'p2'): number[] {
  const out: number[] = [];
  rec.frames.forEach((f, i) => {
    if (f[player].interact && !(i > 0 && rec.frames[i - 1][player].interact)) out.push(i);
  });
  return out;
}

describe('Synthetic scenarios S1-S5 (Section 5.2)', () => {
  test('cover S1-S5 (S5 = S1-S3 patterns under asymmetric latency) and are valid 8 s, 60 Hz recordings', () => {
    expect(CORE_SCENARIO_IDS).toHaveLength(7);
    for (const g of ['S1', 'S2', 'S3', 'S4'] as const) expect(scenariosInGroup(g)).toHaveLength(1);
    expect(scenariosInGroup('S5')).toHaveLength(3);
    for (const rec of generateAllCoreScenarios()) {
      expect(rec.frames).toHaveLength(480);
      expect(rec.metadata).toMatchObject({ sampleRateHz: 60, prngSeed: 421337, source: 'synthetic' });
    }
  });

  test('generation is deterministic', () => {
    for (const id of CORE_SCENARIO_IDS) expect(generateScenario(id)).toEqual(generateScenario(id));
  });

  test('S1: P1 still on the swing arc at (0.0, 0.35); P2 behind the wall slams 7 times; 4 omega/blocking variants', () => {
    const rec = generateScenario('S1_door_slam');
    expect(rec.metadata.initialState.p1).toMatchObject({ x: 0.0, z: 0.35 });
    expect(rec.metadata.initialState.p2.z).toBeLessThan(0); // door swings away from P2, toward +Z
    expect(rec.frames.every((f) => f.p1.moveX === 0 && f.p1.moveZ === 0 && !f.p1.interact)).toBe(true);
    expect(pressFrames(rec, 'p2')).toHaveLength(7);
    const v = getScenario('S1_door_slam').variants.map((x) => x.overrides);
    expect(v).toEqual(
      expect.arrayContaining([
        { doorOmegaDeg: 180, blockingMode: 'PUSH_PLAYER' },
        { doorOmegaDeg: 180, blockingMode: 'HARD_BLOCK' },
        { doorOmegaDeg: 360, blockingMode: 'PUSH_PLAYER' },
        { doorOmegaDeg: 360, blockingMode: 'HARD_BLOCK' },
      ])
    );
  });

  test('S2: P1 sprints 5 m at full stick from (0,-2.5) toward +Z while P2 closes the door from +90', () => {
    const rec = generateScenario('S2_sprint_crossing');
    expect(rec.metadata.initialState).toMatchObject({ p1: { x: 0, z: -2.5 }, doorAngleDeg: 90 });
    const sprint = rec.frames.filter((f) => f.p1.sprint && f.p1.moveZ === 1 && f.p1.moveX === 0);
    expect(sprint.length / 60).toBeCloseTo(5.0 / 6.0, 10); // 5 m at 6 m/s
    const [press] = pressFrames(rec, 'p2');
    const sprintStart = rec.frames.findIndex((f) => f.p1.sprint);
    expect(press - sprintStart).toBe(15);
    expect(rec.metadata.simConfig).toMatchObject({ tickRateHz: 10, doorOmegaDeg: 360 });
  });

  test('S3: P1 (0,-0.9) and P2 (0,+0.9) press within < 50 ms while pushing forward, 3 rounds', () => {
    const rec = generateScenario('S3_simultaneous_interaction');
    const p1 = pressFrames(rec, 'p1');
    const p2 = pressFrames(rec, 'p2');
    expect(p1).toHaveLength(3);
    expect(p2).toHaveLength(3);
    const dts = p1.map((f, i) => ((p2[i] - f) * 1000) / 60);
    for (const dt of dts) expect(Math.abs(dt)).toBeLessThan(50);
    expect(dts.some((d) => d > 0) && dts.some((d) => d === 0) && dts.some((d) => d < 0)).toBe(true);
    for (const f of p1) expect(rec.frames[f].p1.moveZ).toBeGreaterThan(0); // pushing toward the door
    for (const f of p2) expect(rec.frames[f].p2.moveZ).toBeLessThan(0);
    const cooldowns = getScenario('S3_simultaneous_interaction').variants.map((v) => v.overrides.cooldownMs);
    expect(cooldowns).toEqual([150, 0]);
  });

  test('S4: door starts at 15 deg, P1 strafes sideways (pure X motion) past the free tip', () => {
    const rec = generateScenario('S4_handle_corner_grazing');
    expect(rec.metadata.initialState.doorAngleDeg).toBe(15);
    const moving = rec.frames.filter((f) => f.p1.moveX !== 0 || f.p1.moveZ !== 0);
    expect(moving.length).toBeGreaterThan(0);
    expect(moving.every((f) => f.p1.moveZ === 0)).toBe(true);
    expect(pressFrames(rec, 'p2').length).toBeGreaterThanOrEqual(2);
  });

  test('S5: same input patterns as S1-S3 at 20 Hz, P1 RTT 20 / jitter 5 vs P2 RTT 150 / jitter 20', () => {
    const pairs = [
      ['S5a_asym_door_slam', 'S1_door_slam'],
      ['S5b_asym_sprint_crossing', 'S2_sprint_crossing'],
      ['S5c_asym_simultaneous_interaction', 'S3_simultaneous_interaction'],
    ] as const;
    for (const [s5, base] of pairs) {
      const a = generateScenario(s5);
      const b = generateScenario(base);
      expect(a.frames).toEqual(b.frames);
      expect(a.metadata.initialState).toEqual(b.metadata.initialState);
      expect(a.metadata.simConfig?.tickRateHz).toBe(20);
      expect(a.metadata.simConfig?.links).toEqual(NETWORK_CONDITIONS.Asymmetric);
    }
  });

  test('recordings/*.json are exactly what the generator produces (npm run recordings is a no-op)', () => {
    const files = readdirSync(RECORDINGS_DIR).filter((f) => /^S\d.*\.json$/.test(f));
    expect(files.sort()).toEqual(CORE_SCENARIO_IDS.map((id) => `${id}.json`).sort());
    for (const id of CORE_SCENARIO_IDS) {
      const onDisk = parseRecording(readFileSync(new URL(`${id}.json`, RECORDINGS_DIR), 'utf8'));
      expect(onDisk).toEqual(generateScenario(id));
    }
  });
});

describe('S6 Multi-Door & Articulated Crowd (procedural)', () => {
  test('sizes N in {1, 10, 50, 200}; one agent and one door per cell; seeded and deterministic', () => {
    expect([...S6_CROWD_SIZES]).toEqual([1, 10, 50, 200]);
    for (const n of S6_CROWD_SIZES) {
      const a = createCrowdScenario(n);
      const b = createCrowdScenario(n);
      expect(a.agents).toHaveLength(n);
      expect(a.agents).toEqual(b.agents);
      for (const f of [0, 60, 200, 479]) expect(a.inputsAt(f)).toEqual(b.inputsAt(f));
    }
    expect(createCrowdScenario(10, { prngSeed: 1 }).agents).not.toEqual(createCrowdScenario(10).agents);
    expect(() => createCrowdScenario(0)).toThrow();
  });

  test('crowd agents approach, open their door, and cross it; cells lie on a non-overlapping grid', () => {
    const sc = createCrowdScenario(10);
    const sim = new CrowdSimEngine({
      tickRateHz: 20,
      solverId: 'IMPLICIT_SVSDF',
      blockingMode: 'PUSH_PLAYER',
      agents: sc.agents,
      initialDoorAngles: sc.initialDoorAngles,
    });
    const startSide = sc.agents.map((a) => Math.sign(a.z));
    const crossed = new Array(sc.count).fill(false);
    let maxOpen = 0;
    sim.run(sc.frames, (f) => {
      sim.cells.forEach((c, i) => {
        if (Math.sign(c.players[0].pos.z) !== startSide[i]) crossed[i] = true;
        maxOpen = Math.max(maxOpen, Math.abs(c.door.angle));
      });
      return sc.inputsAt(f);
    });
    expect(crossed.every(Boolean)).toBe(true);
    expect(maxOpen).toBeCloseTo(Math.PI / 2, 9);

    const offsets = sc.agents.map((_, i) => sim.cellOffset(i));
    for (let i = 0; i < offsets.length; i++) {
      for (let j = i + 1; j < offsets.length; j++) {
        const d = Math.max(Math.abs(offsets[i].x - offsets[j].x), Math.abs(offsets[i].z - offsets[j].z));
        expect(d).toBeGreaterThanOrEqual(10); // arenas are 10 m x 10 m
      }
    }
  });
});
