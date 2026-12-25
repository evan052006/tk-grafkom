import { SimEngine, type FrameRecord, type SimConfig } from './simEngine';
import { NEUTRAL_INPUT, type PlayerInput } from './playerSim';
import { INPUT_RATE_HZ, type TickRateHz } from '../network/authoritativeServer';
import type { LinkConfig, PacketTraceEvent } from '../network/virtualNetwork';
import type { BlockingMode, SolverId } from '../solvers/solverInterface';
import type { DoorGeometryConfig } from '../geometry/compositeDoorSdf';

/**
 * Phase 4 — Input Recording & Deterministic Replay (Section 5.3, Listing 4).
 *
 * A recording stores exactly what the two players fed into the simulation at
 * 60 Hz, plus everything needed to rebuild the same SimEngine (initial poses,
 * door angle, PRNG seed, nominal network / tick / door config). Replaying it
 * through any of M1-M4 therefore produces:
 *   - an identical INPUT trace (same seq ids, same analog values, same buttons);
 *   - an identical JITTER trace (same packet send/arrive times on every link,
 *     because the Mulberry32 streams are seeded from prngSeed and drawn once per
 *     packet regardless of the solver);
 * while the STATE trace (positions, door angle) is allowed to differ between
 * methods — that difference is exactly what the benchmark measures.
 *
 * Pure TypeScript: no DOM / Three.js, so it runs headless in Node/tsx.
 */

export const RECORDING_SAMPLE_RATE_HZ = INPUT_RATE_HZ;
export const RECORDING_FORMAT_VERSION = 1;

export interface RecordedPose {
  x: number;
  z: number;
  /** Optional facing (Ry(yaw), 0 faces +Z). Missing = 0. */
  yaw?: number;
}

/** Nominal simulation conditions stored with a recording (replay may override them). */
export interface RecordingSimConfig {
  tickRateHz: TickRateHz;
  blockingMode: BlockingMode;
  doorOmegaDeg: number;
  cooldownMs: number;
  links: [LinkConfig, LinkConfig];
  /** Method that was active while recording (informational; replay picks its own). */
  solverId?: SolverId;
}

export interface RecordingMetadata {
  scenarioId: string;
  durationSec: number;
  sampleRateHz: number;
  prngSeed: number;
  initialState: {
    p1: RecordedPose;
    p2: RecordedPose;
    doorAngleDeg: number;
  };
  formatVersion?: number;
  source?: 'live' | 'synthetic';
  description?: string;
  simConfig?: RecordingSimConfig;
}

export interface RecordingFrame {
  frame: number;
  p1: PlayerInput;
  p2: PlayerInput;
}

export interface InputRecording {
  metadata: RecordingMetadata;
  frames: RecordingFrame[];
}

export const DEFAULT_RECORDING_SIM_CONFIG: Readonly<RecordingSimConfig> = Object.freeze({
  tickRateHz: 20,
  blockingMode: 'PUSH_PLAYER',
  doorOmegaDeg: 180,
  cooldownMs: 150,
  links: [
    { rttMs: 0, jitterMs: 0 },
    { rttMs: 0, jitterMs: 0 },
  ] as [LinkConfig, LinkConfig],
});

// ---------------------------------------------------------------------------
// Input sanitising
// ---------------------------------------------------------------------------

function cleanAxis(v: unknown): number {
  const n = typeof v === 'number' && Number.isFinite(v) ? v : 0;
  const c = n > 1 ? 1 : n < -1 ? -1 : n;
  return c === 0 ? 0 : c; // folds -0 into +0 so JSON round-trips are bit-exact
}

/**
 * Canonical form of one input sample: axes clamped to [-1, 1], NaN -> 0,
 * -0 -> 0, booleans coerced, fixed key order. The live loop feeds the
 * SANITISED input to the simulation and to the recorder, so a live run and its
 * replay see bit-identical inputs.
 */
export function sanitizeInput(input: Partial<PlayerInput> | null | undefined): PlayerInput {
  return {
    moveX: cleanAxis(input?.moveX),
    moveZ: cleanAxis(input?.moveZ),
    sprint: Boolean(input?.sprint),
    interact: Boolean(input?.interact),
  };
}

// ---------------------------------------------------------------------------
// Validation / (de)serialisation
// ---------------------------------------------------------------------------

export class RecordingFormatError extends Error {
  constructor(message: string) {
    super(`Invalid input recording: ${message}`);
    this.name = 'RecordingFormatError';
  }
}

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function num(v: unknown, path: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new RecordingFormatError(`${path} must be a finite number`);
  return v;
}

function readPose(v: unknown, path: string): RecordedPose {
  if (!isObj(v)) throw new RecordingFormatError(`${path} must be an object`);
  const pose: RecordedPose = { x: num(v.x, `${path}.x`), z: num(v.z, `${path}.z`) };
  if (v.yaw !== undefined) pose.yaw = num(v.yaw, `${path}.yaw`);
  return pose;
}

function readInput(v: unknown, path: string): PlayerInput {
  if (!isObj(v)) throw new RecordingFormatError(`${path} must be an object`);
  const moveX = num(v.moveX, `${path}.moveX`);
  const moveZ = num(v.moveZ, `${path}.moveZ`);
  if (Math.abs(moveX) > 1 || Math.abs(moveZ) > 1) {
    throw new RecordingFormatError(`${path} axes must lie in [-1, 1]`);
  }
  if (typeof v.sprint !== 'boolean' || typeof v.interact !== 'boolean') {
    throw new RecordingFormatError(`${path}.sprint / ${path}.interact must be booleans`);
  }
  return sanitizeInput({ moveX, moveZ, sprint: v.sprint, interact: v.interact });
}

const TICK_RATES: readonly number[] = [10, 20, 30, 60];

function readSimConfig(v: unknown): RecordingSimConfig {
  if (!isObj(v)) throw new RecordingFormatError('metadata.simConfig must be an object');
  const tick = num(v.tickRateHz, 'metadata.simConfig.tickRateHz');
  if (!TICK_RATES.includes(tick)) throw new RecordingFormatError('metadata.simConfig.tickRateHz must be 10/20/30/60');
  if (v.blockingMode !== 'PUSH_PLAYER' && v.blockingMode !== 'HARD_BLOCK') {
    throw new RecordingFormatError('metadata.simConfig.blockingMode must be PUSH_PLAYER or HARD_BLOCK');
  }
  if (!Array.isArray(v.links) || v.links.length !== 2) {
    throw new RecordingFormatError('metadata.simConfig.links must hold exactly 2 links (P1, P2)');
  }
  const links = v.links.map((l, i) => {
    if (!isObj(l)) throw new RecordingFormatError(`metadata.simConfig.links[${i}] must be an object`);
    const rttMs = num(l.rttMs, `metadata.simConfig.links[${i}].rttMs`);
    const jitterMs = num(l.jitterMs, `metadata.simConfig.links[${i}].jitterMs`);
    if (rttMs < 0 || jitterMs < 0) throw new RecordingFormatError('RTT / jitter must be >= 0');
    return { rttMs, jitterMs };
  }) as [LinkConfig, LinkConfig];
  const cfg: RecordingSimConfig = {
    tickRateHz: tick as TickRateHz,
    blockingMode: v.blockingMode,
    doorOmegaDeg: num(v.doorOmegaDeg, 'metadata.simConfig.doorOmegaDeg'),
    cooldownMs: num(v.cooldownMs, 'metadata.simConfig.cooldownMs'),
    links,
  };
  if (cfg.doorOmegaDeg <= 0) throw new RecordingFormatError('metadata.simConfig.doorOmegaDeg must be > 0');
  if (v.solverId !== undefined) {
    const ids = ['DCD_MESH_BVH', 'SDF_LOCAL_OPT_XPBD', 'CCD_CA_TOI', 'IMPLICIT_SVSDF'];
    if (typeof v.solverId !== 'string' || !ids.includes(v.solverId)) {
      throw new RecordingFormatError('metadata.simConfig.solverId is not a known method');
    }
    cfg.solverId = v.solverId as SolverId;
  }
  return cfg;
}

/**
 * Validates an untrusted object (e.g. a parsed JSON file) and returns a
 * normalised deep copy with canonical key order. Frames must be contiguous
 * from 0 and match durationSec x sampleRateHz.
 */
export function validateRecording(raw: unknown): InputRecording {
  if (!isObj(raw)) throw new RecordingFormatError('root must be an object');
  const m = raw.metadata;
  if (!isObj(m)) throw new RecordingFormatError('metadata is missing');
  if (typeof m.scenarioId !== 'string' || m.scenarioId.length === 0) {
    throw new RecordingFormatError('metadata.scenarioId must be a non-empty string');
  }
  const sampleRateHz = num(m.sampleRateHz, 'metadata.sampleRateHz');
  if (sampleRateHz !== RECORDING_SAMPLE_RATE_HZ) {
    throw new RecordingFormatError(`metadata.sampleRateHz must be ${RECORDING_SAMPLE_RATE_HZ}`);
  }
  const prngSeed = num(m.prngSeed, 'metadata.prngSeed');
  if (!Number.isInteger(prngSeed) || prngSeed < 0 || prngSeed > 0xffffffff) {
    throw new RecordingFormatError('metadata.prngSeed must be an unsigned 32-bit integer');
  }
  const durationSec = num(m.durationSec, 'metadata.durationSec');
  if (!isObj(m.initialState)) throw new RecordingFormatError('metadata.initialState is missing');
  const doorAngleDeg = num(m.initialState.doorAngleDeg, 'metadata.initialState.doorAngleDeg');
  if (Math.abs(doorAngleDeg) > 90) throw new RecordingFormatError('initial door angle must lie in [-90, 90] deg');

  const metadata: RecordingMetadata = {
    scenarioId: m.scenarioId,
    durationSec,
    sampleRateHz,
    prngSeed,
    initialState: {
      p1: readPose(m.initialState.p1, 'metadata.initialState.p1'),
      p2: readPose(m.initialState.p2, 'metadata.initialState.p2'),
      doorAngleDeg,
    },
  };
  if (m.formatVersion !== undefined) metadata.formatVersion = num(m.formatVersion, 'metadata.formatVersion');
  if (m.source !== undefined) {
    if (m.source !== 'live' && m.source !== 'synthetic') throw new RecordingFormatError('metadata.source must be live | synthetic');
    metadata.source = m.source;
  }
  if (m.description !== undefined) {
    if (typeof m.description !== 'string') throw new RecordingFormatError('metadata.description must be a string');
    metadata.description = m.description;
  }
  if (m.simConfig !== undefined) metadata.simConfig = readSimConfig(m.simConfig);

  if (!Array.isArray(raw.frames)) throw new RecordingFormatError('frames must be an array');
  const frames: RecordingFrame[] = raw.frames.map((f, i) => {
    if (!isObj(f)) throw new RecordingFormatError(`frames[${i}] must be an object`);
    if (f.frame !== i) throw new RecordingFormatError(`frames[${i}].frame must be ${i} (contiguous from 0)`);
    return { frame: i, p1: readInput(f.p1, `frames[${i}].p1`), p2: readInput(f.p2, `frames[${i}].p2`) };
  });
  const expected = Math.round(durationSec * sampleRateHz);
  if (Math.abs(durationSec * sampleRateHz - expected) > 1e-6 || expected !== frames.length) {
    throw new RecordingFormatError(
      `durationSec x sampleRateHz (${durationSec} x ${sampleRateHz}) must equal frames.length (${frames.length})`
    );
  }
  return { metadata, frames };
}

/** Parses + validates the text of a recording JSON file. */
export function parseRecording(text: string): InputRecording {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    throw new RecordingFormatError(`not valid JSON (${(e as Error).message})`);
  }
  return validateRecording(raw);
}

/**
 * Serialises a recording: pretty metadata, one frame per line (compact diffs,
 * human-readable, ~70 bytes per frame). Numbers use JS shortest round-trip
 * formatting, so parseRecording(serializeRecording(r)) is bit-exact.
 */
export function serializeRecording(rec: InputRecording): string {
  const clean = validateRecording(rec);
  const meta = JSON.stringify(clean.metadata, null, 2).replace(/\n/g, '\n  ');
  const frames = clean.frames.map((f) => `    ${JSON.stringify(f)}`).join(',\n');
  return `{\n  "metadata": ${meta},\n  "frames": [\n${frames}\n  ]\n}\n`;
}

// ---------------------------------------------------------------------------
// Recording (live) and replay (input source)
// ---------------------------------------------------------------------------

export type RecorderMetadata = Omit<RecordingMetadata, 'durationSec' | 'sampleRateHz'>;

/** Collects the sanitised 60 Hz input pair of every simulated frame. */
export class InputRecorder {
  private readonly frames: RecordingFrame[] = [];
  private readonly base: RecorderMetadata;

  constructor(metadata: RecorderMetadata) {
    this.base = JSON.parse(JSON.stringify(metadata)) as RecorderMetadata;
  }

  /** Must be called once per simulated frame, in order, starting at frame 0. */
  record(frame: number, inputs: readonly PlayerInput[]): void {
    if (frame !== this.frames.length) {
      throw new Error(`InputRecorder: expected frame ${this.frames.length}, got ${frame}`);
    }
    this.frames.push({ frame, p1: sanitizeInput(inputs[0]), p2: sanitizeInput(inputs[1]) });
  }

  get frameCount(): number {
    return this.frames.length;
  }

  get durationSec(): number {
    return this.frames.length / RECORDING_SAMPLE_RATE_HZ;
  }

  finish(): InputRecording {
    return validateRecording({
      metadata: {
        ...this.base,
        formatVersion: this.base.formatVersion ?? RECORDING_FORMAT_VERSION,
        durationSec: this.durationSec,
        sampleRateHz: RECORDING_SAMPLE_RATE_HZ,
      },
      frames: this.frames,
    });
  }
}

/** Feeds a recording back frame by frame (neutral input once it has ended). */
export class ReplayInputSource {
  readonly recording: InputRecording;

  constructor(recording: InputRecording) {
    this.recording = recording;
  }

  get length(): number {
    return this.recording.frames.length;
  }

  isFinished(frame: number): boolean {
    return frame >= this.recording.frames.length;
  }

  inputsAt(frame: number): [PlayerInput, PlayerInput] {
    const f = this.recording.frames[frame];
    if (!f) return [{ ...NEUTRAL_INPUT }, { ...NEUTRAL_INPUT }];
    return [{ ...f.p1 }, { ...f.p2 }];
  }
}

export interface ReplayOverrides {
  solverId: SolverId;
  tickRateHz?: TickRateHz;
  blockingMode?: BlockingMode;
  links?: [LinkConfig, LinkConfig];
  doorOmegaDeg?: number;
  cooldownMs?: number;
  /** Door geometry override (rho ablation); default Table 1 geometry. */
  doorGeometry?: DoorGeometryConfig;
}

/** Effective nominal config of a recording (metadata.simConfig or the defaults). */
export function recordingSimConfig(rec: InputRecording): RecordingSimConfig {
  const c = rec.metadata.simConfig ?? DEFAULT_RECORDING_SIM_CONFIG;
  return {
    ...c,
    links: [{ ...c.links[0] }, { ...c.links[1] }],
  };
}

/** Builds the SimEngine config that reproduces a recording under one method. */
export function simConfigFromRecording(rec: InputRecording, overrides: ReplayOverrides): SimConfig {
  const nominal = recordingSimConfig(rec);
  const s = rec.metadata.initialState;
  const links = overrides.links ?? nominal.links;
  return {
    tickRateHz: overrides.tickRateHz ?? nominal.tickRateHz,
    solverId: overrides.solverId,
    blockingMode: overrides.blockingMode ?? nominal.blockingMode,
    links: [{ ...links[0] }, { ...links[1] }],
    prngSeed: rec.metadata.prngSeed,
    initialPlayers: [
      { x: s.p1.x, z: s.p1.z, yaw: s.p1.yaw ?? 0 },
      { x: s.p2.x, z: s.p2.z, yaw: s.p2.yaw ?? 0 },
    ],
    initialDoorAngle: (s.doorAngleDeg * Math.PI) / 180,
    door: {
      omega: ((overrides.doorOmegaDeg ?? nominal.doorOmegaDeg) * Math.PI) / 180,
      cooldownMs: overrides.cooldownMs ?? nominal.cooldownMs,
    },
    ...(overrides.doorGeometry ? { doorGeometry: overrides.doorGeometry } : {}),
  };
}

// ---------------------------------------------------------------------------
// Trace hashing (input / jitter / state) for the "identical 100%" check
// ---------------------------------------------------------------------------

/** Incremental 53-bit string hash (cyrb53 construction), stable across platforms. */
export class TraceHasher {
  private h1 = 0xdeadbeef;
  private h2 = 0x41c6ce57;
  private n = 0;

  update(text: string): void {
    for (let i = 0; i < text.length; i++) {
      const ch = text.charCodeAt(i);
      this.h1 = Math.imul(this.h1 ^ ch, 2654435761);
      this.h2 = Math.imul(this.h2 ^ ch, 1597334677);
    }
    // Record separator so ["ab","c"] and ["a","bc"] hash differently.
    this.h1 = Math.imul(this.h1 ^ 0x1e, 2654435761);
    this.h2 = Math.imul(this.h2 ^ 0x1e, 1597334677);
    this.n++;
  }

  get count(): number {
    return this.n;
  }

  digest(): string {
    let h1 = Math.imul(this.h1 ^ (this.h1 >>> 16), 2246822507);
    h1 ^= Math.imul(this.h2 ^ (this.h2 >>> 13), 3266489909);
    let h2 = Math.imul(this.h2 ^ (this.h2 >>> 16), 2246822507);
    h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
    const v = 4294967296 * (2097151 & h2) + (h1 >>> 0);
    return v.toString(16).padStart(14, '0');
  }
}

function fmtInput(i: PlayerInput): string {
  return `${i.moveX},${i.moveZ},${i.sprint ? 1 : 0},${i.interact ? 1 : 0}`;
}

export interface TraceDigest {
  frames: number;
  /** Per-frame, per-client input as sent on the uplink (seq id + analog + buttons). */
  inputHash: string;
  /** Every packet's (direction, client, t_send, t_arrive) + server ack order per tick. */
  jitterHash: string;
  /** Server/client root positions and door angle per frame (method dependent). */
  stateHash: string;
  inputEvents: number;
  packetEvents: number;
}

/**
 * Attaches to a SimEngine and hashes its input, jitter and state traces as it
 * runs. Used headless by runReplay() and live in the browser (HUD/panel shows
 * the digests so M1 vs M4 replays can be compared on stage).
 */
export class ReplayTraceRecorder {
  private readonly input = new TraceHasher();
  private readonly jitter = new TraceHasher();
  private readonly state = new TraceHasher();
  private frames = 0;
  private packetCount = 0;
  private readonly sim: SimEngine;
  readonly packets: PacketTraceEvent[] | null;

  constructor(sim: SimEngine, keepPacketEvents = false) {
    this.sim = sim;
    this.packets = keepPacketEvents ? [] : null;
    sim.network.tracer = (e) => {
      this.jitter.update(`${e.direction}|${e.clientId}|${e.sendTimeMs}|${e.arriveTimeMs}`);
      this.packetCount++;
      this.packets?.push({ ...e });
    };
  }

  /** Call right after sim.step(inputs) with the same inputs and its FrameRecord. */
  afterStep(inputs: readonly PlayerInput[], rec: FrameRecord): void {
    for (let c = 0; c < inputs.length; c++) {
      // The client's seq id equals the frame index: one predicted input per frame.
      this.input.update(`${rec.frame}|${c}|${this.sim.clients[c].seq}|${fmtInput(inputs[c])}`);
    }
    if (rec.serverTicked) {
      const srv = this.sim.server;
      this.jitter.update(
        `T|${srv.tick - 1}|${srv.lastProcessedSeq.join(',')}|${srv.lastEvents?.inputsProcessed ?? 0}`
      );
    }
    const pos = (p: { x: number; z: number }) => `${p.x},${p.z}`;
    this.state.update(
      `${rec.frame}|${rec.serverPos.map(pos).join(';')}|${rec.clientPos.map(pos).join(';')}|${rec.doorAngle}`
    );
    this.frames++;
  }

  digest(): TraceDigest {
    return {
      frames: this.frames,
      inputHash: this.input.digest(),
      jitterHash: this.jitter.digest(),
      stateHash: this.state.digest(),
      inputEvents: this.input.count,
      packetEvents: this.packetCount,
    };
  }

  detach(): void {
    this.sim.network.tracer = null;
  }
}

export interface ReplayResult {
  scenarioId: string;
  solverId: SolverId;
  config: SimConfig;
  digest: TraceDigest;
  packets: PacketTraceEvent[] | null;
  records: FrameRecord[];
  sim: SimEngine;
}

export interface RunReplayOptions extends ReplayOverrides {
  /** Neutral frames appended after the recording (default 0). */
  extraFrames?: number;
  /** Keep every packet event (for plotting / debugging). */
  keepPacketEvents?: boolean;
}

/** Headless deterministic replay of one recording under one method. */
export function runReplay(rec: InputRecording, options: RunReplayOptions): ReplayResult {
  const config = simConfigFromRecording(rec, options);
  const sim = new SimEngine(config);
  const tracer = new ReplayTraceRecorder(sim, options.keepPacketEvents ?? false);
  const source = new ReplayInputSource(rec);
  const total = source.length + Math.max(0, options.extraFrames ?? 0);
  for (let i = 0; i < total; i++) {
    const inputs = source.inputsAt(sim.frame);
    const record = sim.step(inputs);
    tracer.afterStep(inputs, record);
  }
  tracer.detach();
  return {
    scenarioId: rec.metadata.scenarioId,
    solverId: options.solverId,
    config,
    digest: tracer.digest(),
    packets: tracer.packets,
    records: sim.records,
    sim,
  };
}
