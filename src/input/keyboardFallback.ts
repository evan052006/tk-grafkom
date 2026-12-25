/**
 * Phase 4 — Keyboard fallback (Section 6.2 / 6.3).
 *
 *   P1: W A S D move, E interact, Left Shift sprint
 *   P2: Arrow keys move, Enter interact, Right Ctrl sprint (Right Shift also works)
 *
 * Directions are camera-relative ("W" / "ArrowUp" walks into that player's
 * viewport); the caller maps them to world XZ with viewToWorld(). Diagonals are
 * normalised so a keyboard player is never faster than a full stick.
 *
 * Key state is tracked by KeyboardEvent.code, so the layout (QWERTY / AZERTY)
 * and modifier state do not matter. The event target is injectable for tests.
 */

export interface KeyBinding {
  up: readonly string[];
  down: readonly string[];
  left: readonly string[];
  right: readonly string[];
  sprint: readonly string[];
  interact: readonly string[];
}

export const KEY_BINDINGS: readonly [KeyBinding, KeyBinding] = Object.freeze([
  Object.freeze({
    up: ['KeyW'],
    down: ['KeyS'],
    left: ['KeyA'],
    right: ['KeyD'],
    sprint: ['ShiftLeft'],
    interact: ['KeyE'],
  }),
  Object.freeze({
    up: ['ArrowUp'],
    down: ['ArrowDown'],
    left: ['ArrowLeft'],
    right: ['ArrowRight'],
    sprint: ['ControlRight', 'ShiftRight'],
    interact: ['Enter', 'NumpadEnter'],
  }),
]) as readonly [KeyBinding, KeyBinding];

/** Keys whose default browser action (page scroll) is suppressed while playing. */
const SUPPRESS_DEFAULT = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight']);

export interface KeyboardPlayerSample {
  /** Camera-relative command in [-1, 1] (unit length on diagonals). */
  right: number;
  forward: number;
  sprint: boolean;
  interact: boolean;
  /** Any of this player's keys is held. */
  active: boolean;
}

type KeyTarget = Pick<Window, 'addEventListener' | 'removeEventListener'>;

function isEditable(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  const tag = el?.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el?.isContentEditable);
}

export class KeyboardFallback {
  private readonly keys = new Set<string>();
  private readonly target: KeyTarget | null;
  private readonly onKeyDown = (e: KeyboardEvent) => {
    if (isEditable(e.target)) return;
    if (SUPPRESS_DEFAULT.has(e.code)) e.preventDefault();
    this.keyDown(e.code);
  };
  private readonly onKeyUp = (e: KeyboardEvent) => this.keyUp(e.code);
  private readonly onBlur = () => this.clear();

  constructor(target: KeyTarget | null = typeof window !== 'undefined' ? window : null) {
    this.target = target;
    this.target?.addEventListener('keydown', this.onKeyDown as EventListener);
    this.target?.addEventListener('keyup', this.onKeyUp as EventListener);
    this.target?.addEventListener('blur', this.onBlur);
  }

  keyDown(code: string): void {
    this.keys.add(code);
  }

  keyUp(code: string): void {
    this.keys.delete(code);
  }

  clear(): void {
    this.keys.clear();
  }

  isDown(code: string): boolean {
    return this.keys.has(code);
  }

  private any(codes: readonly string[]): boolean {
    for (const c of codes) if (this.keys.has(c)) return true;
    return false;
  }

  samplePlayer(player: 0 | 1): KeyboardPlayerSample {
    const b = KEY_BINDINGS[player];
    let right = (this.any(b.right) ? 1 : 0) - (this.any(b.left) ? 1 : 0);
    let forward = (this.any(b.up) ? 1 : 0) - (this.any(b.down) ? 1 : 0);
    if (right !== 0 && forward !== 0) {
      right *= Math.SQRT1_2;
      forward *= Math.SQRT1_2;
    }
    const sprint = this.any(b.sprint);
    const interact = this.any(b.interact);
    return {
      right,
      forward,
      sprint,
      interact,
      active: right !== 0 || forward !== 0 || sprint || interact,
    };
  }

  dispose(): void {
    this.target?.removeEventListener('keydown', this.onKeyDown as EventListener);
    this.target?.removeEventListener('keyup', this.onKeyUp as EventListener);
    this.target?.removeEventListener('blur', this.onBlur);
    this.keys.clear();
  }
}
