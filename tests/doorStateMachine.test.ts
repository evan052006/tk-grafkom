import { describe, expect, test } from 'vitest';
import { vec3 } from '../src/core/math/vec3';
import {
  DEFAULT_DOOR_PARAMS,
  DOOR_OPEN_ANGLE,
  applyInteraction,
  commitDoorAngle,
  createDoorState,
  proposeDoorAngle,
  type DoorState,
} from '../src/core/simulation/doorStateMachine';

const params = { ...DEFAULT_DOOR_PARAMS }; // 180 deg/s, 150 ms cooldown, 1.8 m radius

function advance(door: DoorState, dt: number, ticks: number): void {
  for (let i = 0; i < ticks; i++) commitDoorAngle(door, proposeDoorAngle(door, dt, params), dt);
}

describe('Door state machine (Section 3.3)', () => {
  test('swings away from the trigger: +Z side opens to +90 deg, -Z side to -90 deg', () => {
    const a = createDoorState();
    expect(applyInteraction(a, 0, vec3(0, 0, 0.9), 0, params)).toBe(true);
    expect(a.state).toBe('OPENING_POS');

    const b = createDoorState();
    expect(applyInteraction(b, 1, vec3(0, 0, -0.9), 0, params)).toBe(true);
    expect(b.state).toBe('OPENING_NEG');
  });

  test('CLOSED -> OPENING_POS -> OPEN_POS -> CLOSING -> CLOSED at omega = 180 deg/s', () => {
    const door = createDoorState();
    applyInteraction(door, 0, vec3(0, 0, 0.9), 0, params);
    // 90 deg at 180 deg/s = 0.5 s = 10 ticks at 20 Hz
    advance(door, 1 / 20, 9);
    expect(door.state).toBe('OPENING_POS');
    expect(door.angle).toBeCloseTo((9 / 10) * DOOR_OPEN_ANGLE, 12);
    expect(door.angularVel).toBeCloseTo(Math.PI, 12);
    advance(door, 1 / 20, 1);
    expect(door.state).toBe('OPEN_POS');
    expect(door.angle).toBe(DOOR_OPEN_ANGLE);

    expect(applyInteraction(door, 0, vec3(0.5, 0, 0.5), 1000, params)).toBe(true);
    expect(door.state).toBe('CLOSING');
    advance(door, 1 / 20, 10);
    expect(door.state).toBe('CLOSED');
    expect(door.angle).toBe(0);
    advance(door, 1 / 20, 1);
    expect(door.angularVel).toBe(0);
  });

  test('pressing while CLOSING re-opens away from the new trigger', () => {
    const door = createDoorState(0.6);
    expect(door.state).toBe('CLOSING');
    // (0.5, 0.9) is on the door's local +Z face at theta = 0.6 -> swings on toward +90 deg
    applyInteraction(door, 1, vec3(0.5, 0, 0.9), 0, params);
    expect(door.state).toBe('OPENING_POS');

    const other = createDoorState(0.6);
    // Behind the leaf (local -Z face) -> swings back through 0 toward -90 deg
    applyInteraction(other, 1, vec3(0.2, 0, -1.0), 0, params);
    expect(other.state).toBe('OPENING_NEG');
  });

  test('interaction radius (<= 1.8 m from the door centre) and cooldown are enforced', () => {
    const door = createDoorState();
    expect(applyInteraction(door, 0, vec3(0, 0, 2.5), 0, params)).toBe(false);
    expect(door.state).toBe('CLOSED');

    expect(applyInteraction(door, 0, vec3(0, 0, 1.0), 0, params)).toBe(true);
    expect(applyInteraction(door, 1, vec3(0, 0, -1.0), 100, params)).toBe(false); // within 150 ms
    expect(door.state).toBe('OPENING_POS');
    expect(applyInteraction(door, 1, vec3(0, 0, -1.0), 150, params)).toBe(true);
    expect(door.state).toBe('CLOSING');

    const stress = createDoorState();
    const noCooldown = { ...params, cooldownMs: 0 };
    expect(applyInteraction(stress, 0, vec3(0, 0, 1.0), 0, noCooldown)).toBe(true);
    expect(applyInteraction(stress, 1, vec3(0, 0, -1.0), 0, noCooldown)).toBe(true);
    expect(stress.state).toBe('CLOSING');
    expect(stress.lastInteractor).toBe(1);
  });
});
