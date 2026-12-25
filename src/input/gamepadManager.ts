import { STICK_DEADZONE } from '../core/simulation/playerSim';

/**
 * Phase 4 — Dual Gamepad polling (Section 6.3).
 *
 * The browser Gamepad API is poll-based: navigator.getGamepads() returns a
 * fresh snapshot every frame. This manager polls once per 60 Hz simulation
 * frame, assigns the first connected pad to P1 and the second to P2 (a slot
 * keeps its pad until it disconnects; a new pad fills the lowest free slot),
 * and maps the W3C "standard" layout:
 *   Left Stick (axes 0/1)  -> movement (XZ, camera-relative, see viewToWorld)
 *   A / Cross   (button 0) -> interact (+ IK hand reach)
 *   B / Circle  (button 1) -> reset position (rising edge)
 *   RB / R1     (button 5) -> sprint
 * The stick gets a radial 0.15 deadzone SNAP (below it -> exactly 0) but is
 * not rescaled here: playerSim.applyDeadzone() rescales in the deterministic
 * core, so recordings hold the raw normalised stick value.
 *
 * The Gamepad source is injectable, so everything here is unit-testable in
 * Node without a browser.
 */

export interface GamepadButtonLike {
  pressed: boolean;
  value: number;
}

export interface GamepadLike {
  index: number;
  id: string;
  connected: boolean;
  mapping?: string;
  axes: readonly number[];
  buttons: readonly GamepadButtonLike[];
}

export type GamepadSource = () => ReadonlyArray<GamepadLike | null | undefined>;

export const GAMEPAD_BUTTONS = Object.freeze({
  A_CROSS: 0,
  B_CIRCLE: 1,
  X_SQUARE: 2,
  Y_TRIANGLE: 3,
  LB_L1: 4,
  RB_R1: 5,
});

export const GAMEPAD_AXES = Object.freeze({ LEFT_X: 0, LEFT_Y: 1 });

export const GAMEPAD_DEADZONE = STICK_DEADZONE;
/** Analog trigger-style buttons count as pressed above this value. */
export const BUTTON_THRESHOLD = 0.5;
/** Stick values are quantised to 1e-4 so recordings stay compact and exact. */
const AXIS_QUANTUM = 1e4;

export interface PadSample {
  connected: boolean;
  gamepadIndex: number;
  id: string;
  /** Left stick after the deadzone snap; +X right, +Y DOWN (Gamepad API convention). */
  stickX: number;
  stickY: number;
  sprint: boolean;
  interact: boolean;
  /** B / Circle held this frame. */
  resetHeld: boolean;
  /** B / Circle rising edge (true for exactly one poll). */
  resetPressed: boolean;
}

export const DISCONNECTED_PAD: Readonly<PadSample> = Object.freeze({
  connected: false,
  gamepadIndex: -1,
  id: '',
  stickX: 0,
  stickY: 0,
  sprint: false,
  interact: false,
  resetHeld: false,
  resetPressed: false,
});

function quantise(v: number): number {
  const q = Math.round(v * AXIS_QUANTUM) / AXIS_QUANTUM;
  return q === 0 ? 0 : q;
}

/** Radial deadzone snap + unit-disc clamp (no rescale; the core rescales). */
export function snapStick(x: number, y: number, deadzone = GAMEPAD_DEADZONE): { x: number; y: number } {
  const fx = Number.isFinite(x) ? x : 0;
  const fy = Number.isFinite(y) ? y : 0;
  const m = Math.hypot(fx, fy);
  if (m <= deadzone) return { x: 0, y: 0 };
  const s = m > 1 ? 1 / m : 1;
  return { x: quantise(fx * s), y: quantise(fy * s) };
}

export function isButtonDown(pad: GamepadLike, index: number): boolean {
  const b = pad.buttons[index];
  return Boolean(b && (b.pressed || b.value > BUTTON_THRESHOLD));
}

/** Screen basis of each split-screen camera (see SplitScreenRenderer.frameThirdPersonCamera). */
export const PLAYER_VIEW_BASIS = Object.freeze([
  // P1 camera sits on the -Z side looking toward +Z: screen right = world -X
  Object.freeze({ forward: Object.freeze({ x: 0, z: 1 }), right: Object.freeze({ x: -1, z: 0 }) }),
  // P2 camera sits on the +Z side looking toward -Z: screen right = world +X
  Object.freeze({ forward: Object.freeze({ x: 0, z: -1 }), right: Object.freeze({ x: 1, z: 0 }) }),
]);

/**
 * Converts a camera-relative command (right, forward in [-1, 1]) into the
 * world-space XZ stick the deterministic core consumes, so "up" on the stick
 * (or W / ArrowUp) always walks into the screen of that player's viewport.
 */
export function viewToWorld(player: number, right: number, forward: number): { moveX: number; moveZ: number } {
  const b = PLAYER_VIEW_BASIS[player] ?? PLAYER_VIEW_BASIS[0];
  const moveX = b.right.x * right + b.forward.x * forward;
  const moveZ = b.right.z * right + b.forward.z * forward;
  return { moveX: moveX === 0 ? 0 : moveX, moveZ: moveZ === 0 ? 0 : moveZ };
}

function defaultSource(): ReadonlyArray<GamepadLike | null> {
  if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') return [];
  try {
    return Array.from(navigator.getGamepads() as ArrayLike<GamepadLike | null>);
  } catch {
    return []; // e.g. blocked by a permissions policy
  }
}

export class GamepadManager {
  private readonly source: GamepadSource;
  /** gamepad.index assigned to P1 / P2 (null = slot free). */
  private readonly slots: [number | null, number | null] = [null, null];
  private readonly prevReset: [boolean, boolean] = [false, false];

  constructor(source: GamepadSource = defaultSource) {
    this.source = source;
  }

  /** Polls the Gamepad API once and returns the P1 / P2 samples. */
  poll(): [PadSample, PadSample] {
    const pads = this.source().filter((p): p is GamepadLike => Boolean(p && p.connected));
    const byIndex = new Map(pads.map((p) => [p.index, p]));

    // Free slots whose pad vanished
    for (let s = 0; s < 2; s++) {
      const idx = this.slots[s];
      if (idx !== null && !byIndex.has(idx)) {
        this.slots[s] = null;
        this.prevReset[s] = false;
      }
    }
    // Fill free slots with unassigned pads in index order
    const assigned = new Set(this.slots.filter((v): v is number => v !== null));
    const free = pads.filter((p) => !assigned.has(p.index)).sort((a, b) => a.index - b.index);
    for (let s = 0; s < 2 && free.length > 0; s++) {
      if (this.slots[s] === null) this.slots[s] = free.shift()!.index;
    }

    return [this.sampleSlot(0, byIndex), this.sampleSlot(1, byIndex)];
  }

  private sampleSlot(slot: 0 | 1, byIndex: Map<number, GamepadLike>): PadSample {
    const idx = this.slots[slot];
    const pad = idx === null ? undefined : byIndex.get(idx);
    if (!pad) return { ...DISCONNECTED_PAD };
    const stick = snapStick(pad.axes[GAMEPAD_AXES.LEFT_X] ?? 0, pad.axes[GAMEPAD_AXES.LEFT_Y] ?? 0);
    const resetHeld = isButtonDown(pad, GAMEPAD_BUTTONS.B_CIRCLE);
    const resetPressed = resetHeld && !this.prevReset[slot];
    this.prevReset[slot] = resetHeld;
    return {
      connected: true,
      gamepadIndex: pad.index,
      id: pad.id,
      stickX: stick.x,
      stickY: stick.y,
      sprint: isButtonDown(pad, GAMEPAD_BUTTONS.RB_R1),
      interact: isButtonDown(pad, GAMEPAD_BUTTONS.A_CROSS),
      resetHeld,
      resetPressed,
    };
  }

  /** gamepad.index currently driving P1 / P2 (null when that player has no pad). */
  get assignment(): readonly [number | null, number | null] {
    return [this.slots[0], this.slots[1]];
  }

  reset(): void {
    this.slots[0] = this.slots[1] = null;
    this.prevReset[0] = this.prevReset[1] = false;
  }
}
