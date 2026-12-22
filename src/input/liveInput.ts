import type { PlayerInput } from '../core/simulation/playerSim';
import { sanitizeInput } from '../core/simulation/replayManager';
import { GamepadManager, type PadSample, viewToWorld } from './gamepadManager';
import { KeyboardFallback, type KeyboardPlayerSample } from './keyboardFallback';

/**
 * Phase 4 — Live 2-player input: Dual Gamepad first, Keyboard fallback per player.
 *
 * Per player and per frame: if that player's pad is connected and its stick is
 * outside the deadzone, the stick drives movement; otherwise the keyboard does.
 * Buttons (sprint / interact) are OR-ed, so a pad player can still use the
 * keyboard and vice versa. The result is sanitised (clamped, -0 folded) and is
 * exactly what both the simulation and the JSON recorder receive.
 */

export interface LiveInputFrame {
  inputs: [PlayerInput, PlayerInput];
  pads: [PadSample, PadSample];
  /** Some pad pressed B / Circle this frame (rising edge). */
  resetRequested: boolean;
  /** Which device moved each player this frame. */
  sources: ['gamepad' | 'keyboard' | 'idle', 'gamepad' | 'keyboard' | 'idle'];
}

export function mergePlayerInput(
  player: 0 | 1,
  pad: PadSample,
  kb: KeyboardPlayerSample
): { input: PlayerInput; source: 'gamepad' | 'keyboard' | 'idle' } {
  const padMoving = pad.connected && (pad.stickX !== 0 || pad.stickY !== 0);
  let move = { moveX: 0, moveZ: 0 };
  let source: 'gamepad' | 'keyboard' | 'idle' = 'idle';
  if (padMoving) {
    // Gamepad Y axis points DOWN; pushing up is "forward" into the viewport.
    move = viewToWorld(player, pad.stickX, -pad.stickY);
    source = 'gamepad';
  } else if (kb.right !== 0 || kb.forward !== 0) {
    move = viewToWorld(player, kb.right, kb.forward);
    source = 'keyboard';
  } else if (pad.connected && (pad.sprint || pad.interact)) {
    source = 'gamepad';
  } else if (kb.active) {
    source = 'keyboard';
  }
  return {
    input: sanitizeInput({
      moveX: move.moveX,
      moveZ: move.moveZ,
      sprint: (pad.connected && pad.sprint) || kb.sprint,
      interact: (pad.connected && pad.interact) || kb.interact,
    }),
    source,
  };
}

export class LiveInputSampler {
  readonly gamepads: GamepadManager;
  readonly keyboard: KeyboardFallback;

  constructor(gamepads = new GamepadManager(), keyboard = new KeyboardFallback()) {
    this.gamepads = gamepads;
    this.keyboard = keyboard;
  }

  sample(): LiveInputFrame {
    const pads = this.gamepads.poll();
    const a = mergePlayerInput(0, pads[0], this.keyboard.samplePlayer(0));
    const b = mergePlayerInput(1, pads[1], this.keyboard.samplePlayer(1));
    return {
      inputs: [a.input, b.input],
      pads,
      resetRequested: pads[0].resetPressed || pads[1].resetPressed,
      sources: [a.source, b.source],
    };
  }

  dispose(): void {
    this.keyboard.dispose();
  }
}
