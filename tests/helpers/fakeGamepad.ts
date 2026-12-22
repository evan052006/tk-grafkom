import type { GamepadLike } from '../../src/input/gamepadManager';

/** Minimal mutable stand-in for a W3C "standard" Gamepad. */
export function fakePad(index: number, id = `pad-${index}`): GamepadLike & {
  set(axes: [number, number], buttons?: Partial<Record<number, boolean>>): void;
} {
  const pad = {
    index,
    id,
    connected: true,
    mapping: 'standard',
    axes: [0, 0, 0, 0] as number[],
    buttons: Array.from({ length: 17 }, () => ({ pressed: false, value: 0 })),
    set(axes: [number, number], buttons: Partial<Record<number, boolean>> = {}) {
      pad.axes[0] = axes[0];
      pad.axes[1] = axes[1];
      pad.buttons.forEach((b, i) => {
        b.pressed = Boolean(buttons[i]);
        b.value = b.pressed ? 1 : 0;
      });
    },
  };
  return pad;
}
