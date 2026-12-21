import type { PlayerInput, PlayerState } from '../simulation/playerSim';
import type { DoorStateName } from '../simulation/doorStateMachine';

/** Client -> server: one 60 Hz input sample tagged with its sequence id. */
export interface InputPacket {
  clientId: number;
  seq: number;
  input: PlayerInput;
}

export interface PlayerSnapshot {
  /** Authoritative state at the end of the tick (includes door pushes). */
  state: PlayerState;
  /** Highest input seq applied to this state (-1 before the first input). */
  lastProcessedSeq: number;
  /**
   * State immediately after input `lastProcessedSeq` was applied, before the
   * tick's door sweep. Comparing it with the client's prediction for that seq
   * isolates pure prediction desync from server-only door pushes.
   */
  ackState: PlayerState;
}

/** Server -> client: authoritative world state after a server tick. */
export interface Snapshot {
  serverTick: number;
  serverTimeMs: number;
  players: PlayerSnapshot[];
  door: {
    angle: number;
    angularVel: number;
    state: DoorStateName;
  };
}
