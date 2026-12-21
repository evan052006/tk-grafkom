import { SimEngine } from './core/simulation/simEngine';
import {
  NEUTRAL_INPUT,
  clonePlayerState,
  type PlayerInput,
  type PlayerState,
} from './core/simulation/playerSim';
import { isWithinInteractRadius } from './core/simulation/doorStateMachine';
import { INPUT_RATE_HZ } from './core/network/authoritativeServer';
import type { CollisionResult3D, SolverId } from './core/solvers/solverInterface';
import {
  SplitScreenRenderer,
  type LayoutMode,
  type ServerCameraMode,
  type WebGLMemoryStats,
} from './render/splitScreenRenderer';
import { PresentationDebugProbe } from './render/debugOverlays';
import { ControlPanel, type ControlState } from './ui/controlPanel';
import { HudMetrics } from './ui/hudMetrics';

/**
 * Clean input seam so Phase 4 can drop in Dual Gamepad (`gamepadManager.ts`),
 * full Keyboard Fallback (`keyboardFallback.ts`), and JSON Replay (`replayManager.ts`)
 * without refactoring the Phase 3 render & UI shell.
 */
export interface InputProvider {
  sample(frame: number, serverPlayers: readonly PlayerState[], doorAngle: number): [PlayerInput, PlayerInput];
}

function steerToward(
  pos: { x: number; z: number },
  targetX: number,
  targetZ: number,
  sprint: boolean,
  interact: boolean,
  stopRadius = 0.08
): PlayerInput {
  const dx = targetX - pos.x;
  const dz = targetZ - pos.z;
  const dist = Math.hypot(dx, dz);
  if (dist <= stopRadius) {
    return { moveX: 0, moveZ: 0, sprint: false, interact };
  }
  const scale = Math.min(1, dist / 0.35);
  return {
    moveX: (dx / dist) * scale,
    moveZ: (dz / dist) * scale,
    sprint,
    interact,
  };
}

/**
 * Built-in Phase 3 closed-loop showcase driver: guides P1 & P2 through repeated
 * door approach, DLS IK handle reach, sprint-crossing door slam, and handle/edge
 * grazing while keeping both players centered around the doorway across cycles.
 */
class AutoDemoInputProvider implements InputProvider {
  sample(
    frame: number,
    serverPlayers: readonly PlayerState[],
    doorAngle: number
  ): [PlayerInput, PlayerInput] {
    const cycleSec = (frame % 420) / INPUT_RATE_HZ; // 7.0 s repeating showcase
    const p1Pos = serverPlayers[0]?.pos ?? { x: 0, z: -1.45 };
    const p2Pos = serverPlayers[1]?.pos ?? { x: 0.15, z: 1.45 };

    if (cycleSec < 1.1) {
      return [
        steerToward(p1Pos, 0.05, -0.58, false, false),
        steerToward(p2Pos, 0.15, 0.72, false, false),
      ];
    }
    if (cycleSec < 1.55) {
      // P1 triggers interact (DLS IK handle reach + door opens away from P1 toward +90 deg)
      return [
        steerToward(p1Pos, 0.05, -0.58, false, true),
        steerToward(p2Pos, 0.15, 0.78, false, false),
      ];
    }
    if (cycleSec < 2.8) {
      // P1 sprints across Z=0 while P2 slams the door shut mid-crossing
      const slam = cycleSec > 1.78 && cycleSec < 2.15;
      return [
        steerToward(p1Pos, 0.0, 1.35, true, false),
        steerToward(p2Pos, 0.25, 0.95, false, slam),
      ];
    }
    if (cycleSec < 4.3) {
      // P2 opens door toward -90 deg while P1 grazes past the free tip/lever handle
      const openNeg = cycleSec > 3.1 && cycleSec < 3.5;
      return [
        steerToward(p1Pos, 0.52, -0.25, false, false),
        steerToward(p2Pos, 0.15, 0.65, false, openNeg),
      ];
    }
    if (cycleSec < 6.0) {
      // Return to starting sides and close door if still open
      const closeDoor = Math.abs(doorAngle) > 0.15 && cycleSec > 4.9 && cycleSec < 5.25;
      return [
        steerToward(p1Pos, 0.0, -1.45, false, closeDoor),
        steerToward(p2Pos, 0.15, 1.45, false, false),
      ];
    }
    return [{ ...NEUTRAL_INPUT }, { ...NEUTRAL_INPUT }];
  }
}

/** Minimal Phase-3 test keyboard driver (P1: WASD+E+LShift, P2: Arrows+Enter+RShift). */
class Phase3KeyboardProvider implements InputProvider {
  private readonly keys = new Set<string>();
  private readonly onKeyDown: (e: KeyboardEvent) => void;
  private readonly onKeyUp: (e: KeyboardEvent) => void;
  private readonly onBlur: () => void;

  constructor() {
    this.onKeyDown = (e) => this.keys.add(e.code);
    this.onKeyUp = (e) => this.keys.delete(e.code);
    this.onBlur = () => this.keys.clear();
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onBlur);
  }

  sample(): [PlayerInput, PlayerInput] {
    const p1x = (this.keys.has('KeyD') ? 1 : 0) - (this.keys.has('KeyA') ? 1 : 0);
    const p1z = (this.keys.has('KeyS') ? 1 : 0) - (this.keys.has('KeyW') ? 1 : 0);
    const p2x = (this.keys.has('ArrowRight') ? 1 : 0) - (this.keys.has('ArrowLeft') ? 1 : 0);
    const p2z = (this.keys.has('ArrowDown') ? 1 : 0) - (this.keys.has('ArrowUp') ? 1 : 0);

    return [
      {
        moveX: p1x,
        moveZ: p1z,
        sprint: this.keys.has('ShiftLeft'),
        interact: this.keys.has('KeyE'),
      },
      {
        moveX: p2x,
        moveZ: p2z,
        sprint: this.keys.has('ShiftRight'),
        interact: this.keys.has('Enter'),
      },
    ];
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onBlur);
    this.keys.clear();
  }
}

const INITIAL_PLAYERS: { x: number; z: number; yaw: number }[] = [
  { x: 0.0, z: -1.45, yaw: 0 },
  { x: 0.15, z: 1.45, yaw: Math.PI },
];

const DEFAULT_CONTROL_STATE: ControlState = {
  solverId: 'IMPLICIT_SVSDF',
  tickRateHz: 20,
  networkPreset: 'asymmetric',
  p1RttMs: 20,
  p1JitterMs: 5,
  p2RttMs: 150,
  p2JitterMs: 20,
  doorOmegaDeg: 180,
  blockingMode: 'PUSH_PLAYER',
  cooldownMs: 150,
  showGhosts: true,
  showDebugOverlay: true,
  showOverlaysInClientViews: false,
  showColliderWireframes: false,
  visualSmoothing: false,
  cornerRadiusPreview: 0.01,
  sliceY: 1.02,
  layoutMode: 'split_40_40_20',
  serverCameraMode: 'top_down_ortho',
  inputMode: 'auto_demo',
  paused: false,
};

export interface DebugAppHandle {
  setSolver: (id: SolverId) => void;
  setLayout: (mode: LayoutMode) => void;
  setServerCamera: (mode: ServerCameraMode) => void;
  setPaused: (paused: boolean) => void;
  setOverlaysInClients: (enabled: boolean) => void;
  stepServerTick: () => void;
  resetSim: () => void;
  rebuildRenderer: () => WebGLMemoryStats;
  getMemoryStats: () => WebGLMemoryStats;
  getState: () => Readonly<ControlState>;
}

declare global {
  interface Window {
    __doorSimApp?: DebugAppHandle;
  }
}

class DoorCollisionApp {
  private readonly container: HTMLElement;
  private state: ControlState = { ...DEFAULT_CONTROL_STATE };
  private sim!: SimEngine;
  private renderer!: SplitScreenRenderer;
  private readonly probe: PresentationDebugProbe;
  private readonly autoDemo = new AutoDemoInputProvider();
  private readonly keyboard = new Phase3KeyboardProvider();
  private readonly controlPanel: ControlPanel;
  private readonly hud: HudMetrics;

  // Sweep & debug state captured cleanly outside src/core/
  private prevServerDoorAngle = 0;
  private lastSweepMin = 0;
  private lastSweepMax = 0;
  private lastSweepAgeSec = 99;
  private lastContacts: (CollisionResult3D | null)[] = [null, null];
  private ikTimers: [number, number] = [0, 0];
  // O(1) incremental spike tracking (avoids O(N log N) sim.summary() sorting at 60 FPS)
  private lastCorrectionIdx: [number, number] = [0, 0];
  private maxSpikeCm: [number, number] = [0, 0];

  // Fixed-60Hz accumulator & timing
  private rafId = 0;
  private lastRafMs = 0;
  private simAccumSec = 0;
  private elapsedSec = 0;
  private emaFps = 60;
  private readonly onKeyDownBound: (e: KeyboardEvent) => void;

  constructor(container: HTMLElement) {
    this.container = container;
    this.probe = new PresentationDebugProbe(this.state.solverId);

    this.createRenderer();
    this.resetSimulation();

    this.controlPanel = new ControlPanel(this.container, this.state, {
      onSimConfigChange: (next) => {
        this.state = next;
        this.resetSimulation();
      },
      onVisualChange: (next) => {
        this.state = next;
        this.applyVisualSettings();
      },
      onTogglePause: () => this.togglePause(),
      onStepTick: () => this.stepOneServerTick(),
      onResetSim: () => this.resetSimulation(),
      onRebuildRenderer: () => {
        this.rebuildRenderer();
      },
    });

    this.hud = new HudMetrics(this.container);

    this.onKeyDownBound = (e) => this.handleHotkey(e);
    window.addEventListener('keydown', this.onKeyDownBound);

    // Expose programmatic verification handle for interactive/browser QA
    window.__doorSimApp = {
      setSolver: (id) => {
        this.state.solverId = id;
        this.controlPanel.setState(this.state);
        this.resetSimulation();
      },
      setLayout: (mode) => {
        this.state.layoutMode = mode;
        this.controlPanel.setState(this.state);
        this.applyVisualSettings();
      },
      setServerCamera: (mode) => {
        this.state.serverCameraMode = mode;
        this.controlPanel.setState(this.state);
        this.applyVisualSettings();
      },
      setPaused: (paused) => {
        this.state.paused = paused;
        this.controlPanel.setState(this.state);
      },
      setOverlaysInClients: (enabled) => {
        this.state.showOverlaysInClientViews = enabled;
        this.controlPanel.setState(this.state);
      },
      stepServerTick: () => this.stepOneServerTick(),
      resetSim: () => this.resetSimulation(),
      rebuildRenderer: () => this.rebuildRenderer(),
      getMemoryStats: () => this.renderer.getMemoryStats(),
      getState: () => ({ ...this.state }),
    };

    this.lastRafMs = performance.now();
    this.rafId = requestAnimationFrame((t) => this.loop(t));
  }

  private createRenderer(): void {
    this.renderer = new SplitScreenRenderer(this.container);
    this.applyVisualSettings();
  }

  /** Disposes and recreates the WebGL2 renderer cleanly to verify zero resource leaks. */
  rebuildRenderer(): WebGLMemoryStats {
    this.renderer.dispose();
    this.createRenderer();
    this.renderFrame(16.67, performance.now());
    return this.renderer.getMemoryStats();
  }

  private applyVisualSettings(): void {
    if (!this.renderer) return;
    this.renderer.setLayoutMode(this.state.layoutMode);
    this.renderer.setServerCameraMode(this.state.serverCameraMode);
  }

  private resetSimulation(): void {
    this.sim = new SimEngine({
      tickRateHz: this.state.tickRateHz,
      solverId: this.state.solverId,
      blockingMode: this.state.blockingMode,
      links: [
        { rttMs: this.state.p1RttMs, jitterMs: this.state.p1JitterMs },
        { rttMs: this.state.p2RttMs, jitterMs: this.state.p2JitterMs },
      ],
      prngSeed: 421337,
      initialPlayers: INITIAL_PLAYERS.map((p) => ({ ...p })),
      initialDoorAngle: 0,
      door: {
        omega: (this.state.doorOmegaDeg * Math.PI) / 180,
        cooldownMs: this.state.cooldownMs,
      },
    });
    this.probe.setSolver(this.state.solverId);
    this.prevServerDoorAngle = this.sim.server.door.angle;
    this.lastSweepMin = this.sim.server.door.angle;
    this.lastSweepMax = this.sim.server.door.angle;
    this.lastSweepAgeSec = 99;
    this.lastContacts = [null, null];
    this.ikTimers = [0, 0];
    this.lastCorrectionIdx = [0, 0];
    this.maxSpikeCm = [0, 0];
    this.simAccumSec = 0;
    this.renderer?.smoother.reset();
    this.hud?.resetHistory();
  }

  private togglePause(): void {
    this.state.paused = !this.state.paused;
    this.controlPanel.setState(this.state);
  }

  /** Advances exactly one server tick (`60 / tickRateHz` 60 Hz frames) for frame-by-frame inspection. */
  private stepOneServerTick(): void {
    const framesPerTick = Math.max(1, Math.round(INPUT_RATE_HZ / this.state.tickRateHz));
    for (let i = 0; i < framesPerTick; i++) {
      this.stepSimulationFrame();
    }
  }

  private stepSimulationFrame(): void {
    const provider: InputProvider =
      this.state.inputMode === 'auto_demo' ? this.autoDemo : this.keyboard;
    const inputs = provider.sample(
      this.sim.frame,
      this.sim.server.players,
      this.sim.server.door.angle
    );

    const doorBefore = this.sim.server.door.angle;
    const playersBefore = this.sim.server.players.map(clonePlayerState);
    const rec = this.sim.step(inputs);

    // Update IK hand-reach envelope when interacting within 1.80 m of door center
    const dtFrame = 1 / INPUT_RATE_HZ;
    for (let i = 0; i < 2; i++) {
      const within = isWithinInteractRadius(
        this.sim.server.door,
        this.sim.server.players[i].pos,
        this.sim.server.doorParams
      );
      if (inputs[i].interact && within) {
        this.ikTimers[i] = 0.65;
      } else {
        this.ikTimers[i] = Math.max(0, this.ikTimers[i] - dtFrame);
      }
    }

    if (rec.serverTicked) {
      const doorAfter = this.sim.server.door.angle;
      this.prevServerDoorAngle = doorBefore;

      if (Math.abs(doorAfter - doorBefore) > 1e-4) {
        this.lastSweepMin = Math.min(doorBefore, doorAfter);
        this.lastSweepMax = Math.max(doorBefore, doorAfter);
        this.lastSweepAgeSec = 0;
      } else {
        this.lastSweepAgeSec += 1 / this.state.tickRateHz;
        if (this.lastSweepAgeSec > 1.25) {
          this.lastSweepMin = doorAfter;
          this.lastSweepMax = doorAfter;
        }
      }

      this.lastContacts = this.probe.resolveContacts({
        solverId: this.state.solverId,
        serverDoorContacts: this.sim.server.lastEvents?.doorContacts ?? [null, null],
        prevPlayers: playersBefore,
        currPlayers: this.sim.server.players,
        prevDoorAngle: doorBefore,
        currDoorAngle: doorAfter,
        dt: this.sim.server.dtServer,
        blockingMode: this.state.blockingMode,
      });
    }
  }

  private handleHotkey(e: KeyboardEvent): void {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    const solverMap: Record<string, SolverId> = {
      Digit1: 'DCD_MESH_BVH',
      Digit2: 'SDF_LOCAL_OPT_XPBD',
      Digit3: 'CCD_CA_TOI',
      Digit4: 'IMPLICIT_SVSDF',
    };
    if (solverMap[e.code]) {
      this.state.solverId = solverMap[e.code];
      this.controlPanel.setState(this.state);
      this.resetSimulation();
      return;
    }
    if (e.code === 'KeyG') {
      this.state.showGhosts = !this.state.showGhosts;
      this.controlPanel.setState(this.state);
    } else if (e.code === 'KeyV') {
      this.state.showDebugOverlay = !this.state.showDebugOverlay;
      this.controlPanel.setState(this.state);
    } else if (e.code === 'KeyC') {
      this.state.showColliderWireframes = !this.state.showColliderWireframes;
      this.controlPanel.setState(this.state);
    } else if (e.code === 'Space') {
      e.preventDefault();
      this.togglePause();
    } else if (e.code === 'Period') {
      this.state.paused = true;
      this.controlPanel.setState(this.state);
      this.stepOneServerTick();
    }
  }

  private renderFrame(frameMs: number, nowMs: number): void {
    const srv = this.sim.server;
    const c0 = this.sim.clients[0];
    const c1 = this.sim.clients[1];

    const p2AsSeenByP1 = c0.lastSnapshot?.players[1].state ?? srv.players[1];
    const p1AsSeenByP2 = c1.lastSnapshot?.players[0].state ?? srv.players[0];

    const ikBlends: [number, number] = [
      Math.min(1, this.ikTimers[0] / 0.25),
      Math.min(1, this.ikTimers[1] / 0.25),
    ];

    const c0RecentSpike = c0.corrections[c0.corrections.length - 1];
    const c1RecentSpike = c1.corrections[c1.corrections.length - 1];
    const alerts: [boolean, boolean] = [
      Boolean(c0RecentSpike && this.sim.timeMs - c0RecentSpike.timeMs < 250 && c0RecentSpike.spikeCm > 5),
      Boolean(c1RecentSpike && this.sim.timeMs - c1RecentSpike.timeMs < 250 && c1RecentSpike.spikeCm > 5),
    ];

    const res = this.renderer.render({
      serverPlayers: [srv.players[0], srv.players[1]],
      serverDoorAngle: srv.door.angle,
      clientPredictedPlayers: [c0.state, c1.state],
      clientRemotePlayers: [p2AsSeenByP1, p1AsSeenByP2],
      clientDoorAngles: [c0.doorView.angle, c1.doorView.angle],
      ikBlends,
      showGhosts: this.state.showGhosts,
      showColliderWireframes: this.state.showColliderWireframes,
      visualSmoothing: this.state.visualSmoothing,
      showOverlaysInClientViews: this.state.showOverlaysInClientViews,
      debugOverlay: {
        solverId: this.state.solverId,
        enabled: this.state.showDebugOverlay,
        doorAngle: srv.door.angle,
        prevDoorAngle: this.prevServerDoorAngle,
        sweptThetaMin: this.lastSweepMin,
        sweptThetaMax: this.lastSweepMax,
        players: srv.players,
        contacts: this.lastContacts,
        playerAlerts: alerts,
        cornerRadiusPreview: this.state.cornerRadiusPreview,
        sliceY: this.state.sliceY,
        showHeatmap: true,
        showGradientField: true,
        showM1MeshWireframe: true,
        timeSec: this.elapsedSec,
      },
    });

    // Aggregate primary contact & live desync telemetry for HUD
    let maxPenCm = 0;
    let bestToi = 1.0;
    let maxIters = 0;
    for (const c of this.lastContacts) {
      if (!c) continue;
      if (c.collided) {
        maxPenCm = Math.max(maxPenCm, c.penetrationDepth * 100);
        bestToi = Math.min(bestToi, c.toi);
      }
      maxIters = Math.max(maxIters, c.iterationsUsed);
    }

    const ikErr =
      res.ikResults[0]?.reachErrorCm ?? res.ikResults[1]?.reachErrorCm ?? null;
    const p1Desync = c0.desync[c0.desync.length - 1]?.postTickErrorCm ?? 0;
    const p2Desync = c1.desync[c1.desync.length - 1]?.postTickErrorCm ?? 0;

    // Incremental O(1) max correction spike tracking
    for (let ci = 0; ci < 2; ci++) {
      const corr = this.sim.clients[ci].corrections;
      while (this.lastCorrectionIdx[ci] < corr.length) {
        const s = corr[this.lastCorrectionIdx[ci]++].spikeCm;
        if (s > this.maxSpikeCm[ci]) this.maxSpikeCm[ci] = s;
      }
    }

    this.hud.update(
      {
        frameTimeMs: frameMs,
        fps: this.emaFps,
        solverId: this.state.solverId,
        tickRateHz: this.state.tickRateHz,
        doorState: srv.door.state,
        doorAngleDeg: (srv.door.angle * 180) / Math.PI,
        sweepSpanDeg: ((this.lastSweepMax - this.lastSweepMin) * 180) / Math.PI,
        penetrationCm: maxPenCm,
        toi: bestToi,
        iterations: maxIters,
        ikReachErrorCm: ikErr,
        p1DesyncCm: p1Desync,
        p2DesyncCm: p2Desync,
        p1MaxSpikeCm: this.maxSpikeCm[0],
        p2MaxSpikeCm: this.maxSpikeCm[1],
        memory: res.memory,
      },
      nowMs
    );
  }

  private loop(nowMs: number): void {
    const rawDtMs = Math.max(0.5, nowMs - this.lastRafMs);
    this.lastRafMs = nowMs;
    const clampedDtSec = Math.min(rawDtMs / 1000, 0.05);
    this.elapsedSec += clampedDtSec;
    this.emaFps = this.emaFps * 0.9 + (1000 / rawDtMs) * 0.1;

    if (!this.state.paused) {
      this.simAccumSec += clampedDtSec;
      const stepSec = 1 / INPUT_RATE_HZ;
      let steps = 0;
      while (this.simAccumSec >= stepSec && steps < 4) {
        this.stepSimulationFrame();
        this.simAccumSec -= stepSec;
        steps++;
      }
    }

    this.renderFrame(rawDtMs, nowMs);
    this.rafId = requestAnimationFrame((t) => this.loop(t));
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('keydown', this.onKeyDownBound);
    this.keyboard.dispose();
    this.controlPanel.dispose();
    this.hud.dispose();
    this.renderer.dispose();
    delete window.__doorSimApp;
  }
}

const mount = document.getElementById('app');
if (mount) {
  const app = new DoorCollisionApp(mount);
  window.addEventListener('beforeunload', () => app.dispose(), { once: true });
}
