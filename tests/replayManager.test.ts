import { describe, expect, test } from 'vitest';
import {
  InputRecorder,
  RecordingFormatError,
  ReplayInputSource,
  TraceHasher,
  parseRecording,
  sanitizeInput,
  serializeRecording,
  simConfigFromRecording,
  validateRecording,
  type InputRecording,
} from '../src/core/simulation/replayManager';
import { NEUTRAL_INPUT } from '../src/core/simulation/playerSim';

/** Listing 4 example, completed to a valid 3-frame recording. */
function listing4(frames = 3): InputRecording {
  return {
    metadata: {
      scenarioId: 'S2_sprint_crossing',
      durationSec: frames / 60,
      sampleRateHz: 60,
      prngSeed: 421337,
      initialState: {
        p1: { x: 0.0, z: -2.5 },
        p2: { x: 0.8, z: 1.2 },
        doorAngleDeg: 90.0,
      },
    },
    frames: Array.from({ length: frames }, (_, frame) => ({
      frame,
      p1: { moveX: 0.0, moveZ: 1.0, sprint: true, interact: false },
      p2: { moveX: 0.0, moveZ: 0.0, sprint: false, interact: frame === 0 },
    })),
  };
}

describe('Recording schema (Listing 4)', () => {
  test('accepts the Listing 4 layout and fills nothing it does not need', () => {
    const rec = validateRecording(listing4());
    expect(rec.metadata.scenarioId).toBe('S2_sprint_crossing');
    expect(rec.metadata.simConfig).toBeUndefined();
    expect(rec.frames[0].p2.interact).toBe(true);

    const cfg = simConfigFromRecording(rec, { solverId: 'IMPLICIT_SVSDF' });
    expect(cfg.prngSeed).toBe(421337);
    expect(cfg.initialDoorAngle).toBeCloseTo(Math.PI / 2, 15);
    expect(cfg.initialPlayers).toEqual([
      { x: 0, z: -2.5, yaw: 0 },
      { x: 0.8, z: 1.2, yaw: 0 },
    ]);
    // Defaults when metadata.simConfig is absent: 20 Hz, LAN, 180 deg/s, 150 ms.
    expect(cfg.tickRateHz).toBe(20);
    expect(cfg.links).toEqual([
      { rttMs: 0, jitterMs: 0 },
      { rttMs: 0, jitterMs: 0 },
    ]);
    expect(cfg.door?.omega).toBeCloseTo(Math.PI, 15);
  });

  test.each([
    ['non-contiguous frames', (r: any) => (r.frames[1].frame = 5)],
    ['duration mismatch', (r: any) => (r.metadata.durationSec = 8)],
    ['wrong sample rate', (r: any) => (r.metadata.sampleRateHz = 30)],
    ['axis out of range', (r: any) => (r.frames[0].p1.moveX = 1.5)],
    ['non-boolean button', (r: any) => (r.frames[0].p1.sprint = 1)],
    ['NaN axis', (r: any) => (r.frames[0].p1.moveZ = NaN)],
    ['bad seed', (r: any) => (r.metadata.prngSeed = -1)],
    ['door angle out of range', (r: any) => (r.metadata.initialState.doorAngleDeg = 120)],
    ['bad tick rate', (r: any) => (r.metadata.simConfig = { tickRateHz: 25 })],
    ['missing p2 pose', (r: any) => delete r.metadata.initialState.p2],
  ])('rejects %s', (_name, mutate) => {
    const r = JSON.parse(JSON.stringify(listing4()));
    mutate(r);
    expect(() => validateRecording(r)).toThrow(RecordingFormatError);
  });

  test('parseRecording reports malformed JSON as a format error', () => {
    expect(() => parseRecording('{"metadata": ')).toThrow(RecordingFormatError);
  });

  test('serialize -> parse is bit-exact, including awkward floats', () => {
    const r = listing4(4);
    r.frames[1].p1 = { moveX: 0.1 + 0.2, moveZ: -Math.SQRT1_2, sprint: false, interact: true };
    r.frames[2].p1 = { moveX: 1e-7, moveZ: -0.7071, sprint: true, interact: false };
    r.metadata.initialState.p2.yaw = Math.PI;
    const text = serializeRecording(r);
    const back = parseRecording(text);
    expect(back).toEqual(validateRecording(r));
    expect(back.frames[1].p1.moveX).toBe(0.30000000000000004);
    expect(serializeRecording(back)).toBe(text);
    // one frame per line, so diffs between takes stay readable
    expect(text.split('\n').filter((l) => l.includes('"frame":')).length).toBe(4);
  });

  test('sanitizeInput clamps, removes NaN and folds -0', () => {
    expect(sanitizeInput({ moveX: -0, moveZ: 2, sprint: 1 as unknown as boolean })).toEqual({
      moveX: 0,
      moveZ: 1,
      sprint: true,
      interact: false,
    });
    expect(Object.is(sanitizeInput({ moveX: -0 }).moveX, 0)).toBe(true);
    expect(sanitizeInput({ moveX: NaN, moveZ: -Infinity })).toEqual({ ...NEUTRAL_INPUT });
  });
});

describe('InputRecorder / ReplayInputSource', () => {
  test('records contiguous frames and replays them, neutral after the end', () => {
    const rec = new InputRecorder({
      scenarioId: 'live_test',
      prngSeed: 7,
      initialState: { p1: { x: 0, z: -1 }, p2: { x: 0, z: 1 }, doorAngleDeg: 0 },
    });
    rec.record(0, [{ moveX: 0.5, moveZ: 0, sprint: false, interact: false }, NEUTRAL_INPUT]);
    rec.record(1, [NEUTRAL_INPUT, { moveX: 0, moveZ: -1, sprint: true, interact: true }]);
    expect(() => rec.record(5, [NEUTRAL_INPUT, NEUTRAL_INPUT])).toThrow(/expected frame 2/);
    const out = rec.finish();
    expect(out.metadata.durationSec).toBeCloseTo(2 / 60, 15);
    expect(out.metadata.formatVersion).toBe(1);

    const src = new ReplayInputSource(out);
    expect(src.inputsAt(1)[1]).toEqual({ moveX: 0, moveZ: -1, sprint: true, interact: true });
    expect(src.isFinished(1)).toBe(false);
    expect(src.isFinished(2)).toBe(true);
    expect(src.inputsAt(99)).toEqual([NEUTRAL_INPUT, NEUTRAL_INPUT]);
    // returned inputs are copies: mutating them cannot corrupt the recording
    src.inputsAt(0)[0].moveX = 9;
    expect(out.frames[0].p1.moveX).toBe(0.5);
  });

  test('TraceHasher is order- and boundary-sensitive and stable', () => {
    const h = (parts: string[]) => {
      const t = new TraceHasher();
      parts.forEach((p) => t.update(p));
      return t.digest();
    };
    expect(h(['ab', 'c'])).not.toBe(h(['a', 'bc']));
    expect(h(['a', 'b'])).not.toBe(h(['b', 'a']));
    expect(h(['x|0|1'])).toBe(h(['x|0|1']));
    expect(h([])).toMatch(/^[0-9a-f]{14}$/);
  });
});
