import type { BlockingMode, ICollisionSolver3D, SolverId } from '../solvers/solverInterface';
import { createSolver } from '../solvers/solverFactory';
import {
  type PlayerInput,
  type PlayerState,
  clonePlayerState,
  stepPlayer,
} from '../simulation/playerSim';
import type { DoorStateName } from '../simulation/doorStateMachine';
import type { InputPacket, Snapshot } from './protocol';
import { DEFAULT_DOOR_CONFIG, type DoorGeometryConfig } from '../geometry/compositeDoorSdf';
import { INPUT_RATE_HZ } from './authoritativeServer';

/** epsilon_recon (Section 3.2): rollback when the root error exceeds 1 mm. */
export const EPS_RECON = 0.001;

interface HistoryEntry {
  seq: number;
  input: PlayerInput;
  /** Predicted state AFTER applying `input`. */
  state: PlayerState;
}

/** Fixed-capacity ring buffer of input/pose history keyed by seq_id. */
export class SeqRingBuffer {
  private readonly slots: (HistoryEntry | undefined)[];

  constructor(readonly capacity: number) {
    this.slots = new Array(capacity);
  }

  put(entry: HistoryEntry): void {
    this.slots[entry.seq % this.capacity] = entry;
  }

  get(seq: number): HistoryEntry | undefined {
    if (seq < 0) return undefined;
    const e = this.slots[seq % this.capacity];
    return e && e.seq === seq ? e : undefined;
  }
}

export interface CorrectionEvent {
  timeMs: number;
  ackSeq: number;
  replayed: number;
  /** |p_after_corr - p_before_corr| x 100 (max_correction_spike, cm/frame). */
  spikeCm: number;
}

export interface DesyncSample {
  timeMs: number;
  ackSeq: number;
  /**
   * desync_pos (cm): |p_client(predicted @ ack) - p_server(@ ack)| x 100, where
   * p_server is the server state right after that same input. Pure prediction
   * error: exactly 0 whenever client and server simulated the input alike.
   */
  errorCm: number;
  /**
   * Same prediction against the server's END-of-tick state, which also contains
   * server-only door pushes. This is what triggers rollback.
   */
  postTickErrorCm: number;
}

export interface ClientConfig {
  clientId: number;
  initialState: PlayerState;
  solverId: SolverId;
  blockingMode: BlockingMode;
  initialDoorAngle?: number;
  historySize?: number;
  /** Must match the server's door geometry (default: Table 1, rho = 0.01 m). */
  doorGeometry?: DoorGeometryConfig;
}

/**
 * Client-side prediction and rollback reconciliation (Section 3.2, Fiedler 2014).
 *
 * Each 60 Hz frame the client applies its own input immediately with the same
 * deterministic stepPlayer() the server uses, against the door angle of the
 * latest snapshot, and stores (seq, input, predicted state) in a ring buffer.
 * When a snapshot acknowledges last_processed_seq, the predicted state for
 * that seq is compared with the authoritative one; above epsilon_recon the
 * client snaps to the server state and replays every unacknowledged input.
 * The hard snap is what max_correction_spike measures; visual smoothing is a
 * presentation concern (Phase 3).
 */
export class ClientPredictor {
  readonly clientId: number;
  readonly solver: ICollisionSolver3D;
  readonly blockingMode: BlockingMode;
  readonly inputDt = 1 / INPUT_RATE_HZ;
  readonly doorGeometry: DoorGeometryConfig;

  state: PlayerState;
  seq = -1;
  ackSeq = -1;
  doorView: { angle: number; angularVel: number; state: DoorStateName };
  /** Latest authoritative states of every player (remote players are shown from this). */
  lastSnapshot: Snapshot | null = null;

  readonly corrections: CorrectionEvent[] = [];
  readonly desync: DesyncSample[] = [];

  private readonly history: SeqRingBuffer;
  private initialState: PlayerState;

  constructor(config: ClientConfig) {
    this.clientId = config.clientId;
    this.doorGeometry = config.doorGeometry ?? DEFAULT_DOOR_CONFIG;
    this.solver = createSolver(config.solverId, this.doorGeometry);
    this.blockingMode = config.blockingMode;
    this.state = clonePlayerState(config.initialState);
    this.initialState = clonePlayerState(config.initialState);
    this.history = new SeqRingBuffer(config.historySize ?? 1024);
    this.doorView = { angle: config.initialDoorAngle ?? 0, angularVel: 0, state: 'CLOSED' };
  }

  private step(state: PlayerState, input: PlayerInput): PlayerState {
    return stepPlayer(state, input, {
      solver: this.solver,
      doorAngle: this.doorView.angle,
      blockingMode: this.blockingMode,
      dt: this.inputDt,
      doorConfig: this.doorGeometry,
    }).state;
  }

  /** Local 60 Hz prediction; returns the packet to send to the server. */
  predict(input: PlayerInput): InputPacket {
    this.seq++;
    this.state = this.step(this.state, input);
    this.history.put({ seq: this.seq, input: { ...input }, state: clonePlayerState(this.state) });
    return { clientId: this.clientId, seq: this.seq, input: { ...input } };
  }

  /** Reconciles against an authoritative snapshot. */
  onSnapshot(snapshot: Snapshot, nowMs: number): void {
    const auth = snapshot.players[this.clientId];
    if (auth.lastProcessedSeq < this.ackSeq) return; // stale (cannot happen with in-order links)

    this.lastSnapshot = snapshot;
    this.doorView = { ...snapshot.door };
    this.ackSeq = auth.lastProcessedSeq;

    const predicted =
      this.ackSeq < 0 ? this.initialState : this.history.get(this.ackSeq)?.state ?? null;
    // If the acked entry was evicted from the ring buffer, force a rollback and
    // measure against the current prediction instead.
    const ref = predicted ?? this.state;
    const dist = (a: PlayerState, b: PlayerState) => Math.hypot(a.pos.x - b.pos.x, a.pos.z - b.pos.z);
    const predictionErr = dist(ref, auth.ackState);
    const finalErr = predicted === null ? Infinity : dist(ref, auth.state);

    this.desync.push({
      timeMs: nowMs,
      ackSeq: this.ackSeq,
      errorCm: predictionErr * 100,
      postTickErrorCm: dist(ref, auth.state) * 100,
    });

    // Rollback whenever the authoritative end-of-tick state (including any
    // server-side door push) differs from what we predicted at that seq.
    if (finalErr <= EPS_RECON) return;

    // Rollback to the authoritative state and replay unacknowledged inputs.
    const before = this.state.pos;
    let s = clonePlayerState(auth.state);
    // The acked slot now holds authority, so a repeated ack does not re-trigger.
    const ackEntry = this.history.get(this.ackSeq);
    if (ackEntry) ackEntry.state = clonePlayerState(s);
    else if (this.ackSeq < 0) this.initialState = clonePlayerState(s);
    let replayed = 0;
    for (let q = this.ackSeq + 1; q <= this.seq; q++) {
      const entry = this.history.get(q);
      if (!entry) continue;
      s = this.step(s, entry.input);
      entry.state = clonePlayerState(s);
      replayed++;
    }
    this.state = s;

    this.corrections.push({
      timeMs: nowMs,
      ackSeq: this.ackSeq,
      replayed,
      spikeCm: Math.hypot(s.pos.x - before.x, s.pos.z - before.z) * 100,
    });
  }

  /** Number of inputs sent but not yet acknowledged by the server. */
  get pendingInputs(): number {
    return this.seq - this.ackSeq;
  }
}
