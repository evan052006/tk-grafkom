import type { BlockingMode, CollisionResult3D, ICollisionSolver3D, SolverId } from '../solvers/solverInterface';
import { createSolver } from '../solvers/solverFactory';
import {
  type PlayerState,
  clonePlayerState,
  resolveStaticWorld,
  stepPlayer,
  sweepDoorAgainstPlayer,
} from '../simulation/playerSim';
import {
  type DoorParams,
  type DoorState,
  DEFAULT_DOOR_PARAMS,
  applyInteraction,
  cloneDoorState,
  commitDoorAngle,
  createDoorState,
  proposeDoorAngle,
} from '../simulation/doorStateMachine';
import type { Packet } from './virtualNetwork';
import { DEFAULT_DOOR_CONFIG, type DoorGeometryConfig } from '../geometry/compositeDoorSdf';
import type { InputPacket, Snapshot } from './protocol';

export type TickRateHz = 10 | 20 | 30 | 60;
export const INPUT_RATE_HZ = 60;

export interface ServerConfig {
  tickRateHz: TickRateHz;
  solverId: SolverId;
  blockingMode: BlockingMode;
  door?: Partial<DoorParams>;
  initialPlayers: PlayerState[];
  initialDoorAngle?: number;
  /** Door geometry for solvers and interaction (default: Table 1, rho = 0.01 m). */
  doorGeometry?: DoorGeometryConfig;
  /** M1 mesh tessellation scale (Section 7.3 #7: up to ~5,000 triangles in S6). */
  meshDetailScale?: number;
}

export interface ServerTickEvents {
  tick: number;
  inputsProcessed: number;
  acceptedInteractions: { clientId: number; seq: number; arriveTimeMs: number }[];
  /** Door-sweep contacts this tick (per player, null when far / no contact). */
  doorContacts: (CollisionResult3D | null)[];
  doorPush: { x: number; z: number }[];
}

/**
 * Authoritative server loop (Section 3.1 / 3.3).
 *
 * Inputs are applied in t_arrive order (P1 before P2 on ties), each with the
 * fixed 60 Hz input step against the door angle frozen for the tick. After
 * all inputs, the door state machine advances by dt_server = 1 / f_tick and
 * sweeps against each player with the pluggable M1-M4 solver.
 */
export class AuthoritativeServer {
  readonly tickRateHz: TickRateHz;
  readonly dtServer: number;
  readonly inputDt = 1 / INPUT_RATE_HZ;
  readonly solver: ICollisionSolver3D;
  readonly blockingMode: BlockingMode;
  readonly doorParams: DoorParams;
  readonly doorGeometry: DoorGeometryConfig;

  readonly players: PlayerState[];
  readonly lastProcessedSeq: number[];
  /** State right after the last processed input (before any door sweep). */
  readonly ackStates: PlayerState[];
  private readonly prevInteract: boolean[];
  door: DoorState;
  tick = 0;
  lastEvents: ServerTickEvents | null = null;

  constructor(config: ServerConfig) {
    this.tickRateHz = config.tickRateHz;
    this.dtServer = 1 / config.tickRateHz;
    this.doorGeometry = config.doorGeometry ?? DEFAULT_DOOR_CONFIG;
    this.solver = createSolver(config.solverId, this.doorGeometry, { meshDetailScale: config.meshDetailScale });
    this.blockingMode = config.blockingMode;
    this.doorParams = { ...DEFAULT_DOOR_PARAMS, ...config.door };
    this.players = config.initialPlayers.map(clonePlayerState);
    this.lastProcessedSeq = this.players.map(() => -1);
    this.ackStates = this.players.map(clonePlayerState);
    this.prevInteract = this.players.map(() => false);
    this.door = createDoorState(config.initialDoorAngle ?? 0);
  }

  /**
   * Runs one fixed server tick at time `nowMs` with the uplink packets that
   * have arrived (already sorted by t_arrive, tie-break P1 before P2).
   */
  runTick(nowMs: number, arrivals: { clientId: number; packet: Packet<InputPacket> }[]): Snapshot {
    const events: ServerTickEvents = {
      tick: this.tick,
      inputsProcessed: 0,
      acceptedInteractions: [],
      doorContacts: this.players.map(() => null),
      doorPush: this.players.map(() => ({ x: 0, z: 0 })),
    };

    // 1. Inputs in arrival order (race-condition rule)
    for (const { clientId, packet } of arrivals) {
      const { seq, input } = packet.payload;
      if (seq <= this.lastProcessedSeq[clientId]) continue; // duplicate / stale

      const res = stepPlayer(this.players[clientId], input, {
        solver: this.solver,
        doorAngle: this.door.angle,
        blockingMode: this.blockingMode,
        dt: this.inputDt,
        doorConfig: this.doorGeometry,
      });
      this.players[clientId] = res.state;
      this.ackStates[clientId] = clonePlayerState(res.state);
      this.lastProcessedSeq[clientId] = seq;
      events.inputsProcessed++;

      const pressed = input.interact && !this.prevInteract[clientId];
      this.prevInteract[clientId] = input.interact;
      if (
        pressed &&
        applyInteraction(this.door, clientId, res.state.pos, packet.arriveTimeMs, this.doorParams, this.doorGeometry)
      ) {
        events.acceptedInteractions.push({ clientId, seq, arriveTimeMs: packet.arriveTimeMs });
      }
    }

    // 2. Door advance + sweep against every player (P1 first)
    const prevAngle = this.door.angle;
    let angle = proposeDoorAngle(this.door, this.dtServer, this.doorParams);
    if (angle !== prevAngle) {
      for (let i = 0; i < this.players.length; i++) {
        const sweep = sweepDoorAgainstPlayer(
          this.players[i],
          prevAngle,
          angle,
          this.dtServer,
          this.solver,
          this.blockingMode,
          this.doorGeometry
        );
        events.doorContacts[i] = sweep.collision;
        if (sweep.collision?.collided) {
          const p = this.players[i];
          const pushed = resolveStaticWorld({
            x: p.pos.x + sweep.rootDelta.x,
            y: 0,
            z: p.pos.z + sweep.rootDelta.z,
          });
          events.doorPush[i] = { x: pushed.x - p.pos.x, z: pushed.z - p.pos.z };
          this.players[i] = { ...p, pos: pushed };
        }
        angle = sweep.doorAngle;
      }
    }
    commitDoorAngle(this.door, angle, this.dtServer);

    this.lastEvents = events;
    const snapshot: Snapshot = {
      serverTick: this.tick,
      serverTimeMs: nowMs,
      players: this.players.map((s, i) => ({
        state: clonePlayerState(s),
        lastProcessedSeq: this.lastProcessedSeq[i],
        ackState: clonePlayerState(this.ackStates[i]),
      })),
      door: { angle: this.door.angle, angularVel: this.door.angularVel, state: this.door.state },
    };
    this.tick++;
    return snapshot;
  }

  getDoorState(): DoorState {
    return cloneDoorState(this.door);
  }
}
