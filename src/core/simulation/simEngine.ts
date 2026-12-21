import type { BlockingMode, SolverId } from '../solvers/solverInterface';
import { type LinkConfig, VirtualNetwork } from '../network/virtualNetwork';
import { AuthoritativeServer, INPUT_RATE_HZ, type TickRateHz } from '../network/authoritativeServer';
import { ClientPredictor } from '../network/clientPredictor';
import type { InputPacket, Snapshot } from '../network/protocol';
import { type PlayerInput, type PlayerState, createPlayerState } from './playerSim';
import type { DoorParams } from './doorStateMachine';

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
    });
    this.clients = initial.map(
      (s, i) =>
        new ClientPredictor({
          clientId: i,
          initialState: s,
          solverId: config.solverId,
          blockingMode: config.blockingMode,
          initialDoorAngle: config.initialDoorAngle,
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
