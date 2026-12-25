import type { BlockingMode, SolverId } from '../solvers/solverInterface';
import { type LinkConfig, type Packet, VirtualNetwork } from '../network/virtualNetwork';
import { AuthoritativeServer, INPUT_RATE_HZ, type TickRateHz } from '../network/authoritativeServer';
import { ClientPredictor } from '../network/clientPredictor';
import type { InputPacket, Snapshot } from '../network/protocol';
import { type PlayerInput, type PlayerState, createPlayerState } from './playerSim';
import type { DoorParams } from './doorStateMachine';
import type { DoorGeometryConfig } from '../geometry/compositeDoorSdf';

export interface SimConfig {
  tickRateHz: TickRateHz;
  solverId: SolverId;
  blockingMode: BlockingMode;
  /** One link per client: P1, P2. */
  links: LinkConfig[];
  prngSeed: number;
  initialPlayers: { x: number; z: number; yaw?: number }[];
  initialDoorAngle?: number;
  door?: Partial<DoorParams>;
  /** Door geometry shared by server and clients (default: Table 1, rho = 0.01 m). */
  doorGeometry?: DoorGeometryConfig;
}

export interface FrameRecord {
  frame: number;
  timeMs: number;
  serverTicked: boolean;
  serverPos: { x: number; z: number }[];
  clientPos: { x: number; z: number }[];
  doorAngle: number;
}

/**
 * Deterministic orchestrator: 1 authoritative server + N predicting clients
 * over the in-memory virtual network, advanced in 60 Hz frames.
 *
 * Per frame f (t = f / 60 s):
 *   1. clients receive snapshots that arrived by t and reconcile;
 *   2. clients sample input, predict locally, send the input packet;
 *   3. if the fixed-timestep accumulator is due, the server receives the
 *      inputs that arrived by t, runs one tick and sends snapshots.
 * The accumulator uses integer frame arithmetic, so 10/20/30/60 Hz ticks land
 * on exact frames with no floating-point drift.
 */
export class SimEngine {
  readonly config: SimConfig;
  readonly network: VirtualNetwork<InputPacket, Snapshot>;
  readonly server: AuthoritativeServer;
  readonly clients: ClientPredictor[];
  readonly records: FrameRecord[] = [];
  frame = 0;
  private serverTicksDone = 0;

  constructor(config: SimConfig) {
    if (config.links.length !== config.initialPlayers.length) {
      throw new Error('SimEngine: one link per player is required');
    }
    if (INPUT_RATE_HZ % config.tickRateHz !== 0) {
      throw new Error(`SimEngine: tick rate must divide ${INPUT_RATE_HZ} Hz`);
    }
    this.config = config;
    const initial: PlayerState[] = config.initialPlayers.map((p) => createPlayerState(p.x, p.z, p.yaw ?? 0));
    this.network = new VirtualNetwork<InputPacket, Snapshot>(config.links, config.prngSeed);
    this.server = new AuthoritativeServer({
      tickRateHz: config.tickRateHz,
      solverId: config.solverId,
      blockingMode: config.blockingMode,
      door: config.door,
      initialPlayers: initial,
      initialDoorAngle: config.initialDoorAngle,
      doorGeometry: config.doorGeometry,
    });
    this.clients = initial.map(
      (s, i) =>
        new ClientPredictor({
          clientId: i,
          initialState: s,
          solverId: config.solverId,
          blockingMode: config.blockingMode,
          initialDoorAngle: config.initialDoorAngle,
          doorGeometry: config.doorGeometry,
        })
    );
  }

  get timeMs(): number {
    return (this.frame * 1000) / INPUT_RATE_HZ;
  }

  /** Advances one 60 Hz frame with one input per client. */
  step(inputs: PlayerInput[]): FrameRecord {
    const now = this.timeMs;

    // 1. Snapshot delivery + reconciliation
    this.clients.forEach((c, i) => {
      for (const p of this.network.receiveAtClient(i, now)) c.onSnapshot(p.payload, now);
    });

    // 2. Local prediction + uplink
    this.clients.forEach((c, i) => {
      const packet = c.predict(inputs[i]);
      this.network.sendToServer(i, now, packet);
    });

    // 3. Fixed-timestep server
    const ticksDue = Math.floor(((this.frame + 1) * this.config.tickRateHz) / INPUT_RATE_HZ);
    let ticked = false;
    while (this.serverTicksDone < ticksDue) {
      const snapshot = this.server.runTick(now, this.network.receiveAtServer(now));
      this.clients.forEach((_, i) => this.network.sendToClient(i, now, snapshot));
      this.serverTicksDone++;
      ticked = true;
    }

    const record: FrameRecord = {
      frame: this.frame,
      timeMs: now,
      serverTicked: ticked,
      serverPos: this.server.players.map((p) => ({ x: p.pos.x, z: p.pos.z })),
      clientPos: this.clients.map((c) => ({ x: c.state.pos.x, z: c.state.pos.z })),
      doorAngle: this.server.door.angle,
    };
    this.records.push(record);
    this.frame++;
    return record;
  }

  /** Runs `frames` frames, pulling inputs from a deterministic script. */
  run(frames: number, script: (frame: number) => PlayerInput[]): void {
    for (let i = 0; i < frames; i++) this.step(script(this.frame));
  }

  /** Steps with neutral input until every sent input is acknowledged and delivered. */
  settle(maxFrames = 600): void {
    const idle = this.clients.map(() => ({ moveX: 0, moveZ: 0, sprint: false, interact: false }));
    for (let i = 0; i < maxFrames; i++) {
      this.step(idle);
      const quiet = this.network.links.every((l) => l.uplink.inFlight === 0 && l.downlink.inFlight === 0);
      const doorIdle = this.server.door.angularVel === 0;
      if (quiet && doorIdle && this.clients.every((c) => c.pendingInputs <= 1)) break;
    }
  }

  /** Phase 2 network metrics per client (cm). */
  summary(): {
    clientId: number;
    corrections: number;
    maxCorrectionSpikeCm: number;
    desyncMaxCm: number;
    desyncP95Cm: number;
    desyncMeanCm: number;
    postTickDesyncMaxCm: number;
  }[] {
    return this.clients.map((c) => {
      const errs = c.desync.map((d) => d.errorCm).sort((a, b) => a - b);
      return {
        clientId: c.clientId,
        corrections: c.corrections.length,
        maxCorrectionSpikeCm: c.corrections.reduce((m, e) => Math.max(m, e.spikeCm), 0),
        desyncMaxCm: errs.length ? errs[errs.length - 1] : 0,
        desyncP95Cm: percentile(errs, 0.95),
        desyncMeanCm: errs.length ? errs.reduce((a, b) => a + b, 0) / errs.length : 0,
        postTickDesyncMaxCm: c.desync.reduce((m, d) => Math.max(m, d.postTickErrorCm), 0),
      };
    });
  }
}

/** Nearest-rank percentile of an ascending-sorted array (0 for empty input). */
export function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const rank = Math.min(sorted.length, Math.max(1, Math.ceil(q * sorted.length)));
  return sorted[rank - 1];
}

// ---------------------------------------------------------------------------
// S6 — Multi-Door & Articulated Crowd (Section 5.2)
// ---------------------------------------------------------------------------

export interface CrowdAgentSpawn {
  /** Cell-local root position (every cell is a copy of the Table 1 arena). */
  x: number;
  z: number;
  yaw?: number;
}

export interface CrowdConfig {
  tickRateHz: TickRateHz;
  solverId: SolverId;
  blockingMode: BlockingMode;
  /** One articulated agent per dynamic door cell. */
  agents: CrowdAgentSpawn[];
  initialDoorAngles?: number[];
  door?: Partial<DoorParams>;
  /** Grid pitch between cell origins in metres (default 10.5 m: 10 m arena + 0.5 m gap). */
  cellPitch?: number;
  doorGeometry?: DoorGeometryConfig;
  /** M1 mesh tessellation scale for every cell (Section 7.3 #7). */
  meshDetailScale?: number;
}

/**
 * Server-only crowd orchestrator for S6: N door cells laid out on a square
 * grid, each cell running its own AuthoritativeServer (door state machine +
 * pluggable M1-M4 solver + 19-joint capsule rig) with a zero-latency uplink.
 * Reusing AuthoritativeServer keeps the per-door physics identical to S1-S5;
 * cells are independent, so cost scales with N and positions are reported in
 * cell-local coordinates (world = local + cellOffset(i)).
 */
export class CrowdSimEngine {
  readonly config: CrowdConfig;
  readonly cells: AuthoritativeServer[];
  readonly columns: number;
  readonly cellPitch: number;
  frame = 0;
  private serverTicksDone = 0;
  private readonly pending: Packet<InputPacket>[][];
  private readonly seq: number[];

  constructor(config: CrowdConfig) {
    if (config.agents.length === 0) throw new Error('CrowdSimEngine: at least one agent is required');
    if (INPUT_RATE_HZ % config.tickRateHz !== 0) {
      throw new Error(`CrowdSimEngine: tick rate must divide ${INPUT_RATE_HZ} Hz`);
    }
    this.config = config;
    this.columns = Math.ceil(Math.sqrt(config.agents.length));
    this.cellPitch = config.cellPitch ?? 10.5;
    this.cells = config.agents.map(
      (a, i) =>
        new AuthoritativeServer({
          tickRateHz: config.tickRateHz,
          solverId: config.solverId,
          blockingMode: config.blockingMode,
          door: config.door,
          initialPlayers: [createPlayerState(a.x, a.z, a.yaw ?? 0)],
          initialDoorAngle: config.initialDoorAngles?.[i] ?? 0,
          doorGeometry: config.doorGeometry,
          meshDetailScale: config.meshDetailScale,
        })
    );
    this.pending = this.cells.map(() => []);
    this.seq = this.cells.map(() => -1);
  }

  get count(): number {
    return this.cells.length;
  }

  get timeMs(): number {
    return (this.frame * 1000) / INPUT_RATE_HZ;
  }

  /** World-space origin of cell i on the square grid (centred on the world origin). */
  cellOffset(i: number): { x: number; z: number } {
    const col = i % this.columns;
    const row = Math.floor(i / this.columns);
    const half = (this.columns - 1) * 0.5;
    return { x: (col - half) * this.cellPitch, z: (row - half) * this.cellPitch };
  }

  /** Advances one 60 Hz frame with one input per agent; returns true when the servers ticked. */
  step(inputs: readonly PlayerInput[]): boolean {
    if (inputs.length !== this.cells.length) {
      throw new Error(`CrowdSimEngine: expected ${this.cells.length} inputs, got ${inputs.length}`);
    }
    const now = this.timeMs;
    for (let i = 0; i < this.cells.length; i++) {
      this.seq[i]++;
      this.pending[i].push({
        sendTimeMs: now,
        arriveTimeMs: now,
        payload: { clientId: 0, seq: this.seq[i], input: { ...inputs[i] } },
      });
    }
    const ticksDue = Math.floor(((this.frame + 1) * this.config.tickRateHz) / INPUT_RATE_HZ);
    let ticked = false;
    while (this.serverTicksDone < ticksDue) {
      for (let i = 0; i < this.cells.length; i++) {
        const arrivals = this.pending[i].map((packet) => ({ clientId: 0, packet }));
        this.pending[i].length = 0;
        this.cells[i].runTick(now, arrivals);
      }
      this.serverTicksDone++;
      ticked = true;
    }
    this.frame++;
    return ticked;
  }

  /** Runs `frames` frames pulling inputs from a deterministic script. */
  run(frames: number, script: (frame: number) => readonly PlayerInput[]): void {
    for (let i = 0; i < frames; i++) this.step(script(this.frame));
  }
}
