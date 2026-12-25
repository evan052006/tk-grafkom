import { describe, expect, test } from 'vitest';
import {
  GAMEPAD_BUTTONS,
  GamepadManager,
  snapStick,
  viewToWorld,
  type GamepadLike,
} from '../src/input/gamepadManager';
import { KeyboardFallback } from '../src/input/keyboardFallback';
import { LiveInputSampler, mergePlayerInput } from '../src/input/liveInput';
import { applyDeadzone } from '../src/core/simulation/playerSim';
import { fakePad } from './helpers/fakeGamepad';

describe('Dual gamepad polling (gamepadManager.ts)', () => {
  test('radial deadzone 0.15 snaps to exactly 0 and clamps to the unit disc', () => {
    expect(snapStick(0.1, -0.1)).toEqual({ x: 0, y: 0 }); // |v| = 0.141 <= 0.15
    expect(snapStick(0.15, 0)).toEqual({ x: 0, y: 0 });
    expect(snapStick(0.2, 0)).toEqual({ x: 0.2, y: 0 }); // not rescaled here
    const c = snapStick(1, 1);
    expect(Math.hypot(c.x, c.y)).toBeCloseTo(1, 4);
    expect(snapStick(NaN, 0.5)).toEqual({ x: 0, y: 0.5 });
    // The core applies the rescale exactly once: full deflection -> full speed.
    expect(applyDeadzone(1, 0).mag).toBe(1);
  });

  test('first connected pad drives P1, second drives P2; slots survive reconnects', () => {
    const pads: (GamepadLike | null)[] = [null, null, null, null];
    const gm = new GamepadManager(() => pads);
    expect(gm.poll().map((p) => p.connected)).toEqual([false, false]);

    const a = fakePad(2, 'Xbox');
    pads[2] = a;
    expect(gm.assignment).toEqual([null, null]);
    gm.poll();
    expect(gm.assignment).toEqual([2, null]);

    const b = fakePad(0, 'DualSense');
    pads[0] = b;
    gm.poll();
    expect(gm.assignment).toEqual([2, 0]); // P1 keeps its pad even though index 0 < 2

    pads[2] = null; // P1 unplugs
    const [p1, p2] = gm.poll();
    expect(p1.connected).toBe(false);
    expect(p2.connected).toBe(true);
    expect(gm.assignment).toEqual([null, 0]);

    pads[3] = fakePad(3);
    gm.poll();
    expect(gm.assignment).toEqual([3, 0]); // a new pad fills the free P1 slot
  });

  test('standard mapping: A/Cross interact, RB/R1 sprint, B/Circle reset on the rising edge only', () => {
    const pad = fakePad(0);
    const gm = new GamepadManager(() => [pad]);
    pad.set([0.6, -0.8], { [GAMEPAD_BUTTONS.A_CROSS]: true, [GAMEPAD_BUTTONS.RB_R1]: true });
    let [s] = gm.poll();
    expect(s).toMatchObject({ stickX: 0.6, stickY: -0.8, interact: true, sprint: true, resetPressed: false });

    pad.set([0, 0], { [GAMEPAD_BUTTONS.B_CIRCLE]: true });
    [s] = gm.poll();
    expect(s.resetPressed).toBe(true);
    [s] = gm.poll(); // still held
    expect(s.resetHeld).toBe(true);
    expect(s.resetPressed).toBe(false);
    pad.set([0, 0]);
    gm.poll();
    pad.set([0, 0], { [GAMEPAD_BUTTONS.B_CIRCLE]: true });
    [s] = gm.poll();
    expect(s.resetPressed).toBe(true);
  });

  test('a missing Gamepad API (Node / old browser) yields two disconnected pads', () => {
    const gm = new GamepadManager();
    expect(gm.poll().every((p) => !p.connected)).toBe(true);
  });
});

describe('Camera-relative mapping and keyboard fallback', () => {
  test('"forward" walks into each split-screen viewport (P1 looks +Z, P2 looks -Z)', () => {
    expect(viewToWorld(0, 0, 1)).toEqual({ moveX: 0, moveZ: 1 });
    expect(viewToWorld(1, 0, 1)).toEqual({ moveX: 0, moveZ: -1 });
    expect(viewToWorld(0, 1, 0)).toEqual({ moveX: -1, moveZ: 0 });
    expect(viewToWorld(1, 1, 0)).toEqual({ moveX: 1, moveZ: 0 });
  });

  test('P1 WASD+E+LShift and P2 Arrows+Enter+RCtrl, diagonals normalised', () => {
    const kb = new KeyboardFallback(null);
    kb.keyDown('KeyW');
    kb.keyDown('KeyD');
    kb.keyDown('ShiftLeft');
    kb.keyDown('KeyE');
    const p1 = kb.samplePlayer(0);
    expect(Math.hypot(p1.right, p1.forward)).toBeCloseTo(1, 12);
    expect(p1).toMatchObject({ sprint: true, interact: true, active: true });
    expect(kb.samplePlayer(1).active).toBe(false);

    kb.keyDown('ArrowUp');
    kb.keyDown('ControlRight');
    kb.keyDown('Enter');
    expect(kb.samplePlayer(1)).toMatchObject({ right: 0, forward: 1, sprint: true, interact: true });
    kb.clear();
    expect(kb.samplePlayer(0).active).toBe(false);
  });

  test('keyboard listeners attach to and detach from the event target', () => {
    const listeners = new Map<string, EventListener>();
    const target = {
      addEventListener: (t: string, fn: EventListener) => listeners.set(t, fn),
      removeEventListener: (t: string) => listeners.delete(t),
    } as unknown as Window;
    const kb = new KeyboardFallback(target);
    listeners.get('keydown')!({ code: 'KeyA', target: null, preventDefault() {} } as unknown as Event);
    expect(kb.isDown('KeyA')).toBe(true);
    listeners.get('blur')!({} as Event);
    expect(kb.isDown('KeyA')).toBe(false);
    kb.dispose();
    expect(listeners.size).toBe(0);
  });

  test('a moving stick wins over the keyboard; buttons are OR-ed; idle pad falls back to keys', () => {
    const kb = new KeyboardFallback(null);
    const pad = fakePad(0);
    const gm = new GamepadManager(() => [pad]);

    pad.set([0, -1]); // stick up
    kb.keyDown('KeyS'); // keyboard says back
    kb.keyDown('KeyE');
    let m = mergePlayerInput(0, gm.poll()[0], kb.samplePlayer(0));
    expect(m.source).toBe('gamepad');
    expect(m.input).toEqual({ moveX: 0, moveZ: 1, sprint: false, interact: true });

    pad.set([0.05, 0.05]); // inside the deadzone -> keyboard drives
    m = mergePlayerInput(0, gm.poll()[0], kb.samplePlayer(0));
    expect(m.source).toBe('keyboard');
    expect(m.input.moveZ).toBe(-1);
  });

  test('LiveInputSampler gives P1 the first pad and P2 the keyboard when only one pad is connected', () => {
    const pad = fakePad(1);
    const kb = new KeyboardFallback(null);
    const live = new LiveInputSampler(new GamepadManager(() => [null, pad]), kb);
    pad.set([1, 0], { [GAMEPAD_BUTTONS.RB_R1]: true, [GAMEPAD_BUTTONS.B_CIRCLE]: true });
    kb.keyDown('ArrowLeft');
    const f = live.sample();
    expect(f.sources).toEqual(['gamepad', 'keyboard']);
    expect(f.inputs[0]).toEqual({ moveX: -1, moveZ: 0, sprint: true, interact: false });
    expect(f.inputs[1]).toEqual({ moveX: -1, moveZ: 0, sprint: false, interact: false });
    expect(f.resetRequested).toBe(true);
    expect(live.sample().resetRequested).toBe(false);
    live.dispose();
  });
});
