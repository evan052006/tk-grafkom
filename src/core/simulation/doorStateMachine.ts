import { type Vec3, rotateY, add, vec3 } from '../math/vec3';
import { DEFAULT_DOOR_CONFIG, worldToHingeLocal, type DoorGeometryConfig } from '../geometry/compositeDoorSdf';

/**
 * Door State Machine (Section 3.3): six discrete states. The door is a
 * kinematic hinge driven toward the target angle of its state at |omega|.
 */
export type DoorStateName =
  | 'CLOSED'
  | 'OPENING_POS'
  | 'OPEN_POS'
  | 'OPENING_NEG'
  | 'OPEN_NEG'
  | 'CLOSING';

export const DOOR_OPEN_ANGLE = Math.PI / 2;

export interface DoorState {
  state: DoorStateName;
  angle: number;          // theta in [-pi/2, +pi/2]
  angularVel: number;     // signed rad/s applied during the last advance
  lastInteractMs: number; // time of the last accepted interaction (cooldown)
  lastInteractor: number; // client id, -1 if none
}

export interface DoorParams {
  omega: number;          // |angular speed| in rad/s (default 180 deg/s)
  cooldownMs: number;     // 150 ms realistic, 0 ms race-condition stress test
  interactRadius: number; // <= 1.80 m from the door centre
}

export const DEFAULT_DOOR_PARAMS: Readonly<DoorParams> = Object.freeze({
  omega: Math.PI,
  cooldownMs: 150,
  interactRadius: 1.8,
});

export function createDoorState(angle = 0): DoorState {
  let state: DoorStateName = 'CLOSED';
  if (angle >= DOOR_OPEN_ANGLE - 1e-9) state = 'OPEN_POS';
  else if (angle <= -DOOR_OPEN_ANGLE + 1e-9) state = 'OPEN_NEG';
  else if (Math.abs(angle) > 1e-9) state = 'CLOSING';
  return { state, angle, angularVel: 0, lastInteractMs: -Infinity, lastInteractor: -1 };
}

export function targetAngle(state: DoorStateName): number {
  switch (state) {
    case 'OPENING_POS':
    case 'OPEN_POS':
      return DOOR_OPEN_ANGLE;
    case 'OPENING_NEG':
    case 'OPEN_NEG':
      return -DOOR_OPEN_ANGLE;
    default:
      return 0;
  }
}

/** World-space centre of the door leaf (used for the interaction radius). */
export function doorCenterWorld(angle: number, config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG): Vec3 {
  return add(config.hingePos, rotateY(vec3(config.width * 0.5, config.height * 0.5, 0), angle));
}

export function isWithinInteractRadius(
  door: DoorState,
  rootPos: Vec3,
  params: DoorParams,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): boolean {
  const c = doorCenterWorld(door.angle, config);
  return Math.hypot(rootPos.x - c.x, rootPos.z - c.z) <= params.interactRadius;
}

/**
 * Applies one interaction press. The door swings AWAY from the trigger:
 * +theta moves the free end toward -Z, so a player on the local +Z side
 * opens it positively. Returns true when the press was accepted.
 */
export function applyInteraction(
  door: DoorState,
  clientId: number,
  rootPos: Vec3,
  nowMs: number,
  params: DoorParams,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): boolean {
  if (!isWithinInteractRadius(door, rootPos, params, config)) return false;
  if (nowMs - door.lastInteractMs < params.cooldownMs) return false;

  const awayPositive = worldToHingeLocal(rootPos, door.angle, config).z >= 0;
  switch (door.state) {
    case 'CLOSED':
    case 'CLOSING':
      door.state = awayPositive ? 'OPENING_POS' : 'OPENING_NEG';
      break;
    case 'OPENING_POS':
    case 'OPEN_POS':
    case 'OPENING_NEG':
    case 'OPEN_NEG':
      door.state = 'CLOSING';
      break;
  }
  door.lastInteractMs = nowMs;
  door.lastInteractor = clientId;
  return true;
}

/**
 * Proposes the next angle after dt seconds (does not mutate). The caller may
 * then clamp it (HARD_BLOCK) before committing with commitDoorAngle.
 */
export function proposeDoorAngle(door: DoorState, dt: number, params: DoorParams): number {
  const target = targetAngle(door.state);
  const diff = target - door.angle;
  const step = params.omega * dt;
  if (Math.abs(diff) <= step) return target;
  return door.angle + Math.sign(diff) * step;
}

/** Commits the angle reached this tick and settles terminal states. */
export function commitDoorAngle(door: DoorState, newAngle: number, dt: number): void {
  door.angularVel = dt > 0 ? (newAngle - door.angle) / dt : 0;
  door.angle = newAngle;
  const target = targetAngle(door.state);
  if (Math.abs(newAngle - target) <= 1e-12) {
    door.angle = target;
    if (door.state === 'OPENING_POS') door.state = 'OPEN_POS';
    else if (door.state === 'OPENING_NEG') door.state = 'OPEN_NEG';
    else if (door.state === 'CLOSING') door.state = 'CLOSED';
  }
}

export function cloneDoorState(d: DoorState): DoorState {
  return { ...d };
}
