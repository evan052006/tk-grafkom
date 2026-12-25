import { Mulberry32 } from '../math/prng';
import type { LinkConfig } from '../network/virtualNetwork';
import { INPUT_RATE_HZ } from '../network/authoritativeServer';
import { NEUTRAL_INPUT, STICK_DEADZONE, SPRINT_SPEED, WALK_SPEED, type PlayerInput } from './playerSim';
import {
  RECORDING_FORMAT_VERSION,
  RECORDING_SAMPLE_RATE_HZ,
  type InputRecording,
  type RecordedPose,
  type RecordingFrame,
  type RecordingSimConfig,
  sanitizeInput,
  validateRecording,
} from './replayManager';

/**
 * Phase 4 — Synthetic Scripted Replays S1-S6 (Section 5.2 / 5.3).
 *
 * S1-S5 are generated as ordinary InputRecordings (the same JSON schema a live
 * 2-gamepad session produces), so the replay path is identical for live and
 * synthetic runs. Every script is OPEN-LOOP: inputs are a pure function of the
 * frame index, never of the simulated state, which is what guarantees an
 * identical input trace across M1-M4. S6 (crowd scalability) is procedural:
 * a seeded Mulberry32 plan per agent, consumed by CrowdSimEngine.
 *
 * Coordinates follow Section 2.1: hinge at (-0.5, 0, 0), theta = 0 closed along
 * +X, +theta swings the free end toward -Z, and a door swings AWAY from the
 * player who triggers it.
 */

export const DEFAULT_SCENARIO_SEED = 421337;
export const SCENARIO_DURATION_SEC = 8.0;

/** Section 5.4 network conditions (per client: P1, P2). */
export const NETWORK_CONDITIONS: Readonly<Record<'LAN' | 'Low' | 'High' | 'Asymmetric', [LinkConfig, LinkConfig]>> =
  Object.freeze({
    LAN: [
      { rttMs: 0, jitterMs: 0 },
      { rttMs: 0, jitterMs: 0 },
    ],
    Low: [
      { rttMs: 50, jitterMs: 5 },
      { rttMs: 50, jitterMs: 5 },
    ],
    High: [
      { rttMs: 150, jitterMs: 15 },
      { rttMs: 150, jitterMs: 15 },
    ],
    Asymmetric: [
      { rttMs: 20, jitterMs: 5 },
      { rttMs: 150, jitterMs: 20 },
    ],
  });

export type CoreScenarioId =
  | 'S1_door_slam'
  | 'S2_sprint_crossing'
  | 'S3_simultaneous_interaction'
  | 'S4_handle_corner_grazing'
  | 'S5a_asym_door_slam'
  | 'S5b_asym_sprint_crossing'
  | 'S5c_asym_simultaneous_interaction';

export type ScenarioGroup = 'S1' | 'S2' | 'S3' | 'S4' | 'S5';

/** A named override of the nominal sim config (e.g. S1 at 360 deg/s, HARD_BLOCK). */
export interface ScenarioVariant {
  label: string;
  overrides: Partial<Omit<RecordingSimConfig, 'links'>> & { links?: [LinkConfig, LinkConfig] };
}

export interface ScenarioDefinition {
  id: CoreScenarioId;
  group: ScenarioGroup;
  title: string;
  description: string;
  /** Nominal conditions written into metadata.simConfig. */
  simConfig: RecordingSimConfig;
  /** Extra configurations the scenario must also be tested under (Section 5.2). */
  variants: ScenarioVariant[];
  initialState: { p1: RecordedPose; p2: RecordedPose; doorAngleDeg: number };
  script: (frame: number) => [PlayerInput, PlayerInput];
}

// ---------------------------------------------------------------------------
// Script helpers (all pure functions of the frame index)
// ---------------------------------------------------------------------------

const idle = (): PlayerInput => ({ ...NEUTRAL_INPUT });
const sec = (s: number): number => Math.round(s * INPUT_RATE_HZ);
/** Frames an interact button is held for one press (rising edge on the first). */
export const PRESS_HOLD_FRAMES = 4;

function pressedAt(frame: number, starts: readonly number[], hold = PRESS_HOLD_FRAMES): boolean {
  for (const s of starts) if (frame >= s && frame < s + hold) return true;
  return false;
}

function inWindow(frame: number, start: number, length: number): boolean {
  return frame >= start && frame < start + length;
}

function cfg(
  tickRateHz: RecordingSimConfig['tickRateHz'],
  links: [LinkConfig, LinkConfig],
  extra: Partial<RecordingSimConfig> = {}
): RecordingSimConfig {
  return {
    tickRateHz,
    blockingMode: 'PUSH_PLAYER',
    doorOmegaDeg: 180,
    cooldownMs: 150,
    ...extra,
    links: [{ ...links[0] }, { ...links[1] }],
  };
}

// ---------------------------------------------------------------------------
// S1 — Door Slam (Blocking Test)
// P1 stands on the swing arc at (0.0, 0.35); P2 behind the wall (z < 0)
// toggles the door every second, so it swings toward +Z straight into P1 and
// slams back shut, 7 times. Tested at 180 / 360 deg/s, PUSH_PLAYER / HARD_BLOCK.
// ---------------------------------------------------------------------------

const S1_PRESSES = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5].map(sec);

const S1_INITIAL = {
  p1: { x: 0.0, z: 0.35, yaw: Math.PI },
  p2: { x: 0.3, z: -0.9, yaw: 0 },
  doorAngleDeg: 0,
};

function s1Script(frame: number): [PlayerInput, PlayerInput] {
  return [idle(), { ...idle(), interact: pressedAt(frame, S1_PRESSES) }];
}

const S1_VARIANTS: ScenarioVariant[] = [
  { label: 'omega180_PUSH_PLAYER', overrides: { doorOmegaDeg: 180, blockingMode: 'PUSH_PLAYER' } },
  { label: 'omega180_HARD_BLOCK', overrides: { doorOmegaDeg: 180, blockingMode: 'HARD_BLOCK' } },
  { label: 'omega360_PUSH_PLAYER', overrides: { doorOmegaDeg: 360, blockingMode: 'PUSH_PLAYER' } },
  { label: 'omega360_HARD_BLOCK', overrides: { doorOmegaDeg: 360, blockingMode: 'HARD_BLOCK' } },
];

// ---------------------------------------------------------------------------
// S2 — High-Speed Sprint Crossing (Tunneling Stress Test)
// Door starts open at +90 deg (leaf along -Z from the hinge). P1 sprints at
// 6 m/s from (0, -2.5) toward (0, +2.5); P2 slams the door shut (+90 -> 0) so
// the leaf sweeps across P1's path while P1 is in the doorway. At the nominal
// 10 Hz / 360 deg/s the door jumps 36 deg per tick.
// ---------------------------------------------------------------------------

const S2_P2_PRESS = sec(1.0);
/** P1 starts 0.25 s before the slam so it is in the doorway during the last 36 deg/tick sweeps. */
const S2_P1_SPRINT_START = S2_P2_PRESS - 15;
/** 5.0 m at 6.0 m/s = 50 frames of full stick + sprint. */
const S2_P1_SPRINT_FRAMES = Math.round((5.0 / SPRINT_SPEED) * INPUT_RATE_HZ);

const S2_INITIAL = {
  p1: { x: 0.0, z: -2.5, yaw: 0 },
  p2: { x: 0.75, z: 0.6, yaw: Math.PI },
  doorAngleDeg: 90,
};

function s2Script(frame: number): [PlayerInput, PlayerInput] {
  const p1 = inWindow(frame, S2_P1_SPRINT_START, S2_P1_SPRINT_FRAMES)
    ? { moveX: 0, moveZ: 1, sprint: true, interact: false }
    : idle();
  return [p1, { ...idle(), interact: pressedAt(frame, [S2_P2_PRESS]) }];
}

// ---------------------------------------------------------------------------
// S3 — Simultaneous Interaction (Race Condition)
// P1 at (0, -0.9) and P2 at (0, +0.9) press interact almost together
// (dt < 50 ms) while pushing the stick forward into the doorway, then back
// off. Three rounds: P1 first by 33 ms, exact tie (P1 wins tie-break), P2 first
// by 17 ms. Tested with the 150 ms cooldown and the 0 ms stress cooldown.
// ---------------------------------------------------------------------------

const S3_ROUNDS = [
  { base: sec(0.5), p1Press: 0, p2Press: 2 },
  { base: sec(3.0), p1Press: 0, p2Press: 0 },
  { base: sec(5.5), p1Press: 1, p2Press: 0 },
];
const S3_PUSH = 0.7;
const S3_FORWARD_FRAMES = 24;
const S3_RETREAT_DELAY = 36;

const S3_INITIAL = {
  p1: { x: 0.0, z: -0.9, yaw: 0 },
  p2: { x: 0.0, z: 0.9, yaw: Math.PI },
  doorAngleDeg: 0,
};

function s3Script(frame: number): [PlayerInput, PlayerInput] {
  const out: [PlayerInput, PlayerInput] = [idle(), idle()];
  for (const r of S3_ROUNDS) {
    const pressStarts = [r.base + r.p1Press, r.base + r.p2Press];
    for (let p = 0; p < 2; p++) {
      const toward = p === 0 ? 1 : -1; // P1 walks +Z, P2 walks -Z
      if (inWindow(frame, r.base - 6, S3_FORWARD_FRAMES)) out[p].moveZ = toward * S3_PUSH;
      else if (inWindow(frame, r.base + S3_RETREAT_DELAY, S3_FORWARD_FRAMES)) out[p].moveZ = -toward * S3_PUSH;
      if (pressedAt(frame, [pressStarts[p]])) out[p].interact = true;
    }
  }
  return out;
}

const S3_VARIANTS: ScenarioVariant[] = [
  { label: 'cooldown150', overrides: { cooldownMs: 150 } },
  { label: 'cooldown0_race_stress', overrides: { cooldownMs: 0 } },
];

// ---------------------------------------------------------------------------
// S4 — Composite Handle & Corner Grazing (Snagging Test)
// The door starts at 15 deg; P2 (on +Z) swings it open toward -Z while P1
// walks sideways along -X at z = -0.85, right through the arc of the free tip
// and the lever handle (15 -> 75 deg window). P2 then closes it while P1
// strafes back along +X. Two cycles.
// ---------------------------------------------------------------------------

const S4_CYCLES = [0, sec(3.5)];
const S4_STRAFE = 0.85;
const S4_STRAFE_FRAMES = 30;
/** P2 presses 10 frames after P1 starts strafing, so the tip/handle arc meets P1's path. */
const S4_P2_PRESS_DELAY = 10;

const S4_INITIAL = {
  p1: { x: 1.25, z: -0.85, yaw: -Math.PI / 2 },
  p2: { x: 0.2, z: 1.0, yaw: Math.PI },
  doorAngleDeg: 15,
};

function s4Script(frame: number): [PlayerInput, PlayerInput] {
  const p1 = idle();
  const p2 = idle();
  for (const base of S4_CYCLES) {
    // Opening sweep: strafe -X through the tip arc
    if (inWindow(frame, base, S4_STRAFE_FRAMES)) p1.moveX = -S4_STRAFE;
    // Closing sweep (P2 presses again at base + 1.5 s): strafe back along +X
    if (inWindow(frame, base + sec(1.5), S4_STRAFE_FRAMES)) p1.moveX = S4_STRAFE;
    if (pressedAt(frame, [base + S4_P2_PRESS_DELAY, base + sec(1.5) + S4_P2_PRESS_DELAY])) p2.interact = true;
  }
  return [p1, p2];
}

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

const ASYM_20HZ = cfg(20, NETWORK_CONDITIONS.Asymmetric);

export const SCENARIO_CATALOG: readonly ScenarioDefinition[] = Object.freeze([
  {
    id: 'S1_door_slam',
    group: 'S1',
    title: 'S1 — Door Slam (Blocking Test)',
    description:
      'P1 stands on the swing arc at (0.0, 0.35); P2 opens and slams the door 7 times (toward +Z into P1).',
    simConfig: cfg(20, NETWORK_CONDITIONS.LAN),
    variants: S1_VARIANTS,
    initialState: S1_INITIAL,
    script: s1Script,
  },
  {
    id: 'S2_sprint_crossing',
    group: 'S2',
    title: 'S2 — High-Speed Sprint Crossing (Tunneling Stress Test)',
    description: 'P1 sprints at 6 m/s from (0,-2.5) to (0,+2.5) while P2 slams the door +90 -> 0 across its path.',
    simConfig: cfg(10, NETWORK_CONDITIONS.LAN, { doorOmegaDeg: 360 }),
    variants: [],
    initialState: S2_INITIAL,
    script: s2Script,
  },
  {
    id: 'S3_simultaneous_interaction',
    group: 'S3',
    title: 'S3 — Simultaneous Interaction (Race Condition)',
    description: 'P1 (0,-0.9) and P2 (0,+0.9) press interact within < 50 ms while pushing forward; 3 rounds.',
    simConfig: cfg(20, NETWORK_CONDITIONS.LAN),
    variants: S3_VARIANTS,
    initialState: S3_INITIAL,
    script: s3Script,
  },
  {
    id: 'S4_handle_corner_grazing',
    group: 'S4',
    title: 'S4 — Composite Handle & Corner Grazing (Snagging Test)',
    description: 'P1 strafes past the free tip and lever handle while the door swings through 15 -> 75 deg.',
    simConfig: cfg(20, NETWORK_CONDITIONS.LAN),
    variants: [],
    initialState: S4_INITIAL,
    script: s4Script,
  },
  {
    id: 'S5a_asym_door_slam',
    group: 'S5',
    title: 'S5a — Asymmetric Latency: Door Slam pattern',
    description: 'S1 pattern at 20 Hz with P1 RTT 20 ms (jitter 5) vs P2 RTT 150 ms (jitter 20).',
    simConfig: ASYM_20HZ,
    variants: [],
    initialState: S1_INITIAL,
    script: s1Script,
  },
  {
    id: 'S5b_asym_sprint_crossing',
    group: 'S5',
    title: 'S5b — Asymmetric Latency: Sprint Crossing pattern',
    description: 'S2 pattern at 20 Hz with P1 RTT 20 ms (jitter 5) vs P2 RTT 150 ms (jitter 20).',
    simConfig: cfg(20, NETWORK_CONDITIONS.Asymmetric, { doorOmegaDeg: 360 }),
    variants: [],
    initialState: S2_INITIAL,
    script: s2Script,
  },
  {
    id: 'S5c_asym_simultaneous_interaction',
    group: 'S5',
    title: 'S5c — Asymmetric Latency: Race Condition pattern',
    description: 'S3 pattern at 20 Hz with P1 RTT 20 ms (jitter 5) vs P2 RTT 150 ms (jitter 20).',
    simConfig: ASYM_20HZ,
    variants: [],
    initialState: S3_INITIAL,
    script: s3Script,
  },
] satisfies ScenarioDefinition[]);

export const CORE_SCENARIO_IDS: readonly CoreScenarioId[] = Object.freeze(SCENARIO_CATALOG.map((s) => s.id));

export function getScenario(id: CoreScenarioId): ScenarioDefinition {
  const def = SCENARIO_CATALOG.find((s) => s.id === id);
  if (!def) throw new Error(`Unknown scenario ${id}`);
  return def;
}

export function scenariosInGroup(group: ScenarioGroup): ScenarioDefinition[] {
  return SCENARIO_CATALOG.filter((s) => s.group === group);
}

/** Builds the 60 Hz frames of a script. */
export function buildFrames(
  durationSec: number,
  script: (frame: number) => [PlayerInput, PlayerInput]
): RecordingFrame[] {
  const n = Math.round(durationSec * RECORDING_SAMPLE_RATE_HZ);
  const frames: RecordingFrame[] = [];
  for (let f = 0; f < n; f++) {
    const [p1, p2] = script(f);
    frames.push({ frame: f, p1: sanitizeInput(p1), p2: sanitizeInput(p2) });
  }
  return frames;
}

/** Generates the deterministic recording of one core scenario (S1-S5). */
export function generateScenario(
  id: CoreScenarioId,
  options: { prngSeed?: number; durationSec?: number } = {}
): InputRecording {
  const def = getScenario(id);
  const durationSec = options.durationSec ?? SCENARIO_DURATION_SEC;
  return validateRecording({
    metadata: {
      scenarioId: def.id,
      durationSec,
      sampleRateHz: RECORDING_SAMPLE_RATE_HZ,
      prngSeed: options.prngSeed ?? DEFAULT_SCENARIO_SEED,
      initialState: def.initialState,
      formatVersion: RECORDING_FORMAT_VERSION,
      source: 'synthetic',
      description: def.description,
      simConfig: def.simConfig,
    },
    frames: buildFrames(durationSec, def.script),
  });
}

export function generateAllCoreScenarios(options: { prngSeed?: number } = {}): InputRecording[] {
  return CORE_SCENARIO_IDS.map((id) => generateScenario(id, options));
}

// ---------------------------------------------------------------------------
// S6 — Multi-Door & Articulated Crowd Scalability (procedural, seeded)
// ---------------------------------------------------------------------------

export const S6_CROWD_SIZES = Object.freeze([1, 10, 50, 200] as const);

interface AgentPlan {
  side: 1 | -1;        // +1 starts on +Z, -1 on -Z
  delayFrames: number;
  stick: number;       // analog magnitude
  sprint: boolean;
  speed: number;       // m/s implied by stick + sprint (after the 0.15 deadzone)
  legs: { start: number; pressAt: number; end: number; dir: 1 | -1 }[];
}

export interface CrowdScenario {
  scenarioId: 'S6_multi_door_crowd';
  count: number;
  prngSeed: number;
  durationSec: number;
  frames: number;
  /** Cell-local spawn of each agent (one agent per door cell). */
  agents: { x: number; z: number; yaw: number }[];
  initialDoorAngles: number[];
  /** Deterministic open-loop input of every agent at a frame. */
  inputsAt(frame: number): PlayerInput[];
}

function deadzonedSpeed(stick: number, sprint: boolean): number {
  const mag = Math.min(1, (stick - STICK_DEADZONE) / (1 - STICK_DEADZONE));
  return mag * (sprint ? SPRINT_SPEED : WALK_SPEED);
}

/**
 * S6 crowd: every agent gets a seeded plan of two door crossings (approach,
 * press interact ~1.0 m before the wall so the door swings away from it, walk
 * through, pause, then cross back). Agents start with random delays so the N
 * doors are at different phases at any tick.
 */
export function createCrowdScenario(
  count: number,
  options: { prngSeed?: number; durationSec?: number } = {}
): CrowdScenario {
  if (!Number.isInteger(count) || count < 1) throw new Error('createCrowdScenario: count must be a positive integer');
  const prngSeed = options.prngSeed ?? DEFAULT_SCENARIO_SEED;
  const durationSec = options.durationSec ?? SCENARIO_DURATION_SEC;
  const frames = Math.round(durationSec * INPUT_RATE_HZ);
  const rng = new Mulberry32(prngSeed ^ 0x5eed5);

  const agents: CrowdScenario['agents'] = [];
  const plans: AgentPlan[] = [];
  for (let i = 0; i < count; i++) {
    const side: 1 | -1 = rng.next() < 0.5 ? -1 : 1;
    const x = rng.uniform(-0.3, 0.3);
    const z0 = side * rng.uniform(1.4, 2.6);
    const stick = rng.uniform(0.6, 1.0);
    const sprint = rng.next() < 0.3;
    const speed = deadzonedSpeed(stick, sprint);
    const delayFrames = Math.floor(rng.uniform(0, 1.5) * INPUT_RATE_HZ);
    const pauseFrames = Math.floor(rng.uniform(0.4, 1.0) * INPUT_RATE_HZ);

    const legs: AgentPlan['legs'] = [];
    let t = delayFrames;
    let zAbs = Math.abs(z0);
    let dir: 1 | -1 = side === -1 ? 1 : -1; // walk toward the wall
    for (let leg = 0; leg < 2; leg++) {
      const toPress = Math.max(0, zAbs - 1.0);
      const total = zAbs + 1.6; // through the doorway to 1.6 m beyond the wall
      const pressAt = t + Math.round((toPress / speed) * INPUT_RATE_HZ);
      const end = t + Math.round((total / speed) * INPUT_RATE_HZ);
      legs.push({ start: t, pressAt, end, dir });
      t = end + pauseFrames;
      zAbs = 1.6;
      dir = dir === 1 ? -1 : 1;
    }
    agents.push({ x, z: z0, yaw: side === -1 ? 0 : Math.PI });
    plans.push({ side, delayFrames, stick, sprint, speed, legs });
  }

  const inputsAt = (frame: number): PlayerInput[] =>
    plans.map((p) => {
      for (const leg of p.legs) {
        if (frame >= leg.start && frame < leg.end) {
          return sanitizeInput({
            moveX: 0,
            moveZ: leg.dir * p.stick,
            sprint: p.sprint,
            interact: frame >= leg.pressAt && frame < leg.pressAt + PRESS_HOLD_FRAMES,
          });
        }
      }
      return idle();
    });

  return {
    scenarioId: 'S6_multi_door_crowd',
    count,
    prngSeed,
    durationSec,
    frames,
    agents,
    initialDoorAngles: agents.map(() => 0),
    inputsAt,
  };
}
