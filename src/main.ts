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
import {
  ControlPanel,
  NETWORK_PRESETS,
  type ControlState,
  type InputMode,
  type ReplaySourceOption,
} from './ui/controlPanel';
import { HudMetrics } from './ui/hudMetrics';
import {
  InputRecorder,
  RECORDING_FORMAT_VERSION,
  ReplayInputSource,
  ReplayTraceRecorder,
  parseRecording,
  recordingSimConfig,
  sanitizeInput,
  serializeRecording,
  simConfigFromRecording,
  type InputRecording,
} from './core/simulation/replayManager';
import {
  CORE_SCENARIO_IDS,
  generateScenario,
  getScenario,
  type CoreScenarioId,
} from './core/simulation/syntheticScenarios';
import { LiveInputSampler } from './input/liveInput';
import { toCsv, type CsvRow } from './core/telemetry/csvExporter';
import { SOLVER_IDS } from './core/solvers/solverFactory';

/**
 * Input seam: the Phase 3 auto-demo implements it; Phase 4 feeds the same
 * SimEngine.step() from Dual Gamepad + Keyboard (`src/input/liveInput.ts`) or
 * from a JSON recording (`ReplayInputSource` in `replayManager.ts`).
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

const INITIAL_PLAYERS: { x: number; z: number; yaw: number }[] = [
  { x: 0.0, z: -1.45, yaw: 0 },
  { x: 0.15, z: 1.45, yaw: Math.PI },
];

const LIVE_PRNG_SEED = 421337;
const REPLAY_SOURCE_LAST_LIVE = 'last_live';
const REPLAY_SOURCE_LOADED = 'loaded_file';
const SOLVER_SHORT: Record<SolverId, string> = {
  DCD_MESH_BVH: 'M1',
  SDF_LOCAL_OPT_XPBD: 'M2',
  CCD_CA_TOI: 'M3',
  IMPLICIT_SVSDF: 'M4',
};

/** Browser download of a text file (no server round trip). */
function downloadText(filename: string, text: string): void {
  const blob = new Blob([text], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function timestampSlug(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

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
  /** Phase 4 */
  toggleRecord: () => void;
  toggleReplay: () => void;
  setReplaySource: (id: string) => void;
  loadRecordingText: (json: string) => void;
  getLastRecording: () => InputRecording | null;
  getTraceDigest: () => ReturnType<ReplayTraceRecorder['digest']>;
  /** Phase 5: frame_time_ms for M1-M4 (S1 replay); resolves with the rows and downloads frame_time.csv. */
  benchmarkFrameTime: (secondsPerMethod?: number, download?: boolean) => Promise<CsvRow[]>;
}

function stats(values: number[]): { mean: number; std: number; p95: number } {
  if (values.length === 0) return { mean: 0, std: 0, p95: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const std = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, values.length - 1));
  const sorted = [...values].sort((a, b) => a - b);
  return { mean, std, p95: sorted[Math.min(sorted.length - 1, Math.ceil(0.95 * sorted.length) - 1)] };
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
  private readonly live = new LiveInputSampler();

  // Phase 4: record / replay
  private recorder: InputRecorder | null = null;
  private lastRecording: InputRecording | null = null;
  private loadedRecording: InputRecording | null = null;
  private loadedName = '';
  private replaySourceId: string = CORE_SCENARIO_IDS[0];
  private replayRecording: InputRecording | null = null;
  private replay: ReplayInputSource | null = null;
  private modeBeforeReplay: InputMode = 'auto_demo';
  private trace!: ReplayTraceRecorder;
  private statusAccumSec = 0;
  private hadPad = false;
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
        const prevMode = this.state.inputMode;
        this.state = next;
        if (next.inputMode !== prevMode) {
          this.state.inputMode = prevMode;
          this.setInputMode(next.inputMode);
          return;
        }
        this.applyVisualSettings();
      },
      onTogglePause: () => this.togglePause(),
      onStepTick: () => this.stepOneServerTick(),
      onResetSim: () => this.resetSimulation(),
      onRebuildRenderer: () => {
        this.rebuildRenderer();
      },
      onToggleRecord: () => this.toggleRecord(),
      onToggleReplay: () => this.toggleReplay(),
      onReplaySourceChange: (id) => this.setReplaySource(id),
      onLoadRecordingFile: (file) => {
        file
          .text()
          .then((text) => this.loadRecordingText(text, file.name))
          .catch((e: unknown) => this.controlPanel.setStatus(`Load failed: ${String(e)}`, 'error'));
      },
      onExportRecording: () => this.exportSelectedRecording(),
      onFrameTimeBench: () => {
        void this.benchmarkFrameTime(5, true);
      },
    });
    // Panel callbacks fire on user changes only; the input-mode select routes through
    // onVisualChange, so intercept mode switches there.
    this.refreshReplaySources();
    this.updateRecordReplayUi();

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
      toggleRecord: () => this.toggleRecord(),
      toggleReplay: () => this.toggleReplay(),
      setReplaySource: (id) => this.setReplaySource(id),
      loadRecordingText: (json) => this.loadRecordingText(json, 'devtools.json'),
      getLastRecording: () => this.lastRecording,
      getTraceDigest: () => this.trace.digest(),
      benchmarkFrameTime: (sec = 5, download = true) => this.benchmarkFrameTime(sec, download),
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
    if (this.state.inputMode === 'replay' && this.replayRecording) {
      // Replay: initial poses, door angle and PRNG seed come from the recording;
      // method / tick / network / door settings come from the panel (so the same
      // recording can be replayed across M1-M4 and conditions). Restarts at frame 0.
      this.sim = new SimEngine(
        simConfigFromRecording(this.replayRecording, {
          solverId: this.state.solverId,
          tickRateHz: this.state.tickRateHz,
          blockingMode: this.state.blockingMode,
          links: [
            { rttMs: this.state.p1RttMs, jitterMs: this.state.p1JitterMs },
            { rttMs: this.state.p2RttMs, jitterMs: this.state.p2JitterMs },
          ],
          doorOmegaDeg: this.state.doorOmegaDeg,
          cooldownMs: this.state.cooldownMs,
        })
      );
      this.replay = new ReplayInputSource(this.replayRecording);
      if (this.state.paused) {
        this.state.paused = false;
        this.controlPanel?.setState(this.state);
      }
    } else {
      this.replay = null;
      this.sim = new SimEngine({
        tickRateHz: this.state.tickRateHz,
        solverId: this.state.solverId,
        blockingMode: this.state.blockingMode,
        links: [
          { rttMs: this.state.p1RttMs, jitterMs: this.state.p1JitterMs },
          { rttMs: this.state.p2RttMs, jitterMs: this.state.p2JitterMs },
        ],
        prngSeed: LIVE_PRNG_SEED,
        initialPlayers: INITIAL_PLAYERS.map((p) => ({ ...p })),
        initialDoorAngle: 0,
        door: {
          omega: (this.state.doorOmegaDeg * Math.PI) / 180,
          cooldownMs: this.state.cooldownMs,
        },
      });
      // A recording always starts at frame 0 of a fresh sim; any reset or
      // config change while recording restarts the take with the new config.
      if (this.recorder) this.recorder = this.createRecorder();
    }
    this.trace = new ReplayTraceRecorder(this.sim);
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
    this.statusAccumSec = 1; // refresh the status line on the next frame
    this.renderer?.smoother.reset();
    this.hud?.resetHistory();
  }

  // -------------------------------------------------------------------------
  // Phase 4: record / replay
  // -------------------------------------------------------------------------

  private createRecorder(): InputRecorder {
    const [p1, p2] = INITIAL_PLAYERS;
    return new InputRecorder({
      scenarioId: `live_${timestampSlug()}`,
      prngSeed: LIVE_PRNG_SEED,
      initialState: {
        p1: { x: p1.x, z: p1.z, yaw: p1.yaw },
        p2: { x: p2.x, z: p2.z, yaw: p2.yaw },
        doorAngleDeg: 0,
      },
      formatVersion: RECORDING_FORMAT_VERSION,
      source: 'live',
      description: `Live ${this.state.inputMode === 'live' ? '2-gamepad / keyboard' : 'auto-demo'} session`,
      simConfig: {
        tickRateHz: this.state.tickRateHz,
        blockingMode: this.state.blockingMode,
        doorOmegaDeg: this.state.doorOmegaDeg,
        cooldownMs: this.state.cooldownMs,
        links: [
          { rttMs: this.state.p1RttMs, jitterMs: this.state.p1JitterMs },
          { rttMs: this.state.p2RttMs, jitterMs: this.state.p2JitterMs },
        ],
        solverId: this.state.solverId,
      },
    });
  }

  private toggleRecord(): void {
    if (this.recorder) {
      this.stopRecording(true);
      return;
    }
    if (this.state.inputMode === 'replay') {
      this.controlPanel.setStatus('Stop the replay (P) before recording.', 'error');
      return;
    }
    this.recorder = this.createRecorder();
    this.resetSimulation(); // restarts the take at frame 0 of a fresh sim
    this.updateRecordReplayUi();
  }

  private stopRecording(download: boolean): void {
    const rec = this.recorder;
    this.recorder = null;
    if (!rec) return;
    if (rec.frameCount === 0) {
      this.controlPanel.setStatus('Recording discarded (0 frames).', 'error');
      this.updateRecordReplayUi();
      return;
    }
    this.lastRecording = rec.finish();
    this.replaySourceId = REPLAY_SOURCE_LAST_LIVE;
    this.refreshReplaySources();
    const name = `${this.lastRecording.metadata.scenarioId}.json`;
    if (download) downloadText(name, serializeRecording(this.lastRecording));
    this.controlPanel.setStatus(
      `Saved ${name}\n${this.lastRecording.frames.length} frames · ${this.lastRecording.metadata.durationSec.toFixed(2)} s — P to replay`,
      'ok'
    );
    this.updateRecordReplayUi();
  }

  private recordingForSource(id: string): InputRecording | null {
    if (id === REPLAY_SOURCE_LAST_LIVE) return this.lastRecording;
    if (id === REPLAY_SOURCE_LOADED) return this.loadedRecording;
    if ((CORE_SCENARIO_IDS as readonly string[]).includes(id)) return generateScenario(id as CoreScenarioId);
    return null;
  }

  private refreshReplaySources(): void {
    const options: ReplaySourceOption[] = [
      {
        value: REPLAY_SOURCE_LAST_LIVE,
        label: this.lastRecording
          ? `Last live take (${this.lastRecording.metadata.durationSec.toFixed(1)} s)`
          : 'Last live take (none yet)',
        disabled: !this.lastRecording,
      },
      ...CORE_SCENARIO_IDS.map((id) => ({ value: id, label: getScenario(id).title })),
    ];
    if (this.loadedRecording) {
      options.push({ value: REPLAY_SOURCE_LOADED, label: `File: ${this.loadedName}` });
    }
    if (!options.some((o) => o.value === this.replaySourceId && !o.disabled)) {
      this.replaySourceId = CORE_SCENARIO_IDS[0];
    }
    this.controlPanel.setReplaySources(options, this.replaySourceId);
  }

  private setReplaySource(id: string): void {
    this.replaySourceId = id;
    this.refreshReplaySources();
    // Switching source while replaying restarts the replay with the new recording.
    if (this.state.inputMode === 'replay') this.startReplay();
  }

  private loadRecordingText(text: string, name: string): void {
    try {
      this.loadedRecording = parseRecording(text);
      this.loadedName = name;
      this.replaySourceId = REPLAY_SOURCE_LOADED;
      this.refreshReplaySources();
      this.controlPanel.setStatus(
        `Loaded ${name}: ${this.loadedRecording.metadata.scenarioId}, ${this.loadedRecording.frames.length} frames — P to replay`,
        'ok'
      );
    } catch (e) {
      this.controlPanel.setStatus(`Load failed: ${(e as Error).message}`, 'error');
    }
  }

  private exportSelectedRecording(): void {
    const rec = this.recordingForSource(this.replaySourceId);
    if (!rec) {
      this.controlPanel.setStatus('Nothing to export for this source.', 'error');
      return;
    }
    downloadText(`${rec.metadata.scenarioId}.json`, serializeRecording(rec));
  }

  /** Applies a recording's nominal conditions to the panel before replaying it. */
  private applyRecordingConditions(rec: InputRecording): void {
    const c = recordingSimConfig(rec);
    this.state.tickRateHz = c.tickRateHz;
    this.state.blockingMode = c.blockingMode;
    this.state.doorOmegaDeg = c.doorOmegaDeg;
    this.state.cooldownMs = (c.cooldownMs === 0 ? 0 : 150) as 0 | 150;
    this.state.p1RttMs = c.links[0].rttMs;
    this.state.p1JitterMs = c.links[0].jitterMs;
    this.state.p2RttMs = c.links[1].rttMs;
    this.state.p2JitterMs = c.links[1].jitterMs;
    const preset = NETWORK_PRESETS.find(
      (p) =>
        p.p1RttMs === c.links[0].rttMs &&
        p.p1JitterMs === c.links[0].jitterMs &&
        p.p2RttMs === c.links[1].rttMs &&
        p.p2JitterMs === c.links[1].jitterMs
    );
    this.state.networkPreset = preset ? preset.id : 'custom';
  }

  private startReplay(): void {
    const rec = this.recordingForSource(this.replaySourceId);
    if (!rec) {
      this.controlPanel.setStatus('No recording for this source yet (press R to record one).', 'error');
      return;
    }
    if (this.recorder) this.stopRecording(true);
    if (this.state.inputMode !== 'replay') this.modeBeforeReplay = this.state.inputMode;
    this.replayRecording = rec;
    this.state.inputMode = 'replay';
    this.applyRecordingConditions(rec);
    this.controlPanel.setState(this.state);
    this.resetSimulation();
    this.updateRecordReplayUi();
  }

  private stopReplay(): void {
    this.replayRecording = null;
    this.state.inputMode = this.modeBeforeReplay === 'replay' ? 'auto_demo' : this.modeBeforeReplay;
    this.controlPanel.setState(this.state);
    this.resetSimulation();
    this.controlPanel.setStatus('Replay stopped.', 'info');
    this.updateRecordReplayUi();
  }

  private toggleReplay(): void {
    if (this.state.inputMode === 'replay') this.stopReplay();
    else this.startReplay();
  }

  private setInputMode(mode: InputMode): void {
    if (mode === this.state.inputMode) return;
    if (mode === 'replay') {
      this.startReplay();
      this.controlPanel.setState(this.state); // reverts the select if the replay could not start
      return;
    }
    if (this.state.inputMode === 'replay') {
      this.modeBeforeReplay = mode;
      this.stopReplay();
      return;
    }
    this.state.inputMode = mode;
    this.controlPanel.setState(this.state);
    // Restart a running take so it never mixes two drivers.
    if (this.recorder) this.resetSimulation();
    this.updateRecordReplayUi();
  }

  private updateRecordReplayUi(): void {
    this.controlPanel.setRecordReplayActive(Boolean(this.recorder), this.state.inputMode === 'replay');
    this.statusAccumSec = 1;
  }

  /** ~5 Hz refresh of the record / replay status, pad list and trace digests. */
  private refreshPhase4Status(dtSec: number): void {
    this.statusAccumSec += dtSec;
    if (this.statusAccumSec < 0.2) return;
    this.statusAccumSec = 0;

    const m = SOLVER_SHORT[this.state.solverId];
    const t = (this.sim.frame / INPUT_RATE_HZ).toFixed(2);
    if (this.recorder) {
      this.controlPanel.setStatus(
        `● REC ${this.recorder.durationSec.toFixed(2)} s · ${this.recorder.frameCount} frames · ${m}\nR to stop & save JSON`,
        'rec'
      );
    } else if (this.state.inputMode === 'replay' && this.replay) {
      const total = (this.replay.length / INPUT_RATE_HZ).toFixed(2);
      const done = this.replay.isFinished(this.sim.frame);
      this.controlPanel.setStatus(
        `${done ? '■ DONE' : '▶ REPLAY'} ${this.replay.recording.metadata.scenarioId}\n${t} / ${total} s · ${m} · ${this.state.tickRateHz} Hz` +
          (done ? '\n1-4: replay with another method' : ''),
        done ? 'ok' : 'replay'
      );
    }

    const pads = this.live.gamepads.assignment;
    this.controlPanel.setPadInfo(
      `Gamepads — P1: ${pads[0] === null ? 'keyboard (WASD+E, LShift)' : `pad #${pads[0]}`} · ` +
        `P2: ${pads[1] === null ? 'keyboard (Arrows+Enter, RCtrl)' : `pad #${pads[1]}`}`
    );
    const d = this.trace.digest();
    this.controlPanel.setTraceInfo(
      `frames ${d.frames}  packets ${d.packetEvents}\ninput  #${d.inputHash}\njitter #${d.jitterHash}\nstate  #${d.stateHash}`
    );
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

  /** Returns the sanitised inputs of the next frame, or null when no frame should run. */
  private nextInputs(): [PlayerInput, PlayerInput] | null {
    if (this.state.inputMode === 'replay') {
      if (!this.replay) return null;
      if (this.replay.isFinished(this.sim.frame)) {
        if (!this.state.paused) {
          this.state.paused = true; // freeze on the final frame for M1-M4 comparison
          this.controlPanel.setState(this.state);
          this.statusAccumSec = 1;
        }
        return null;
      }
      return this.replay.inputsAt(this.sim.frame);
    }

    // Live: always poll so a newly connected pad is noticed even in auto-demo.
    const live = this.live.sample();
    const hasPad = live.pads[0].connected || live.pads[1].connected;
    if (hasPad && !this.hadPad && this.state.inputMode === 'auto_demo') {
      this.setInputMode('live'); // first pad plugged in: hand control to the players
    }
    this.hadPad = hasPad;
    if (this.state.inputMode === 'live' && live.resetRequested) {
      this.resetSimulation(); // B / Circle: back to the start poses (restarts a take)
      return null;
    }
    const raw: [PlayerInput, PlayerInput] =
      this.state.inputMode === 'live'
        ? live.inputs
        : this.autoDemo.sample(this.sim.frame, this.sim.server.players, this.sim.server.door.angle);
    return [sanitizeInput(raw[0]), sanitizeInput(raw[1])];
  }

  private stepSimulationFrame(): void {
    const inputs = this.nextInputs();
    if (!inputs) return;

    const doorBefore = this.sim.server.door.angle;
    const playersBefore = this.sim.server.players.map(clonePlayerState);
    const rec = this.sim.step(inputs);
    this.recorder?.record(rec.frame, inputs);
    this.trace.afterStep(inputs, rec);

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
    if (e.code === 'KeyR' && !e.repeat) {
      this.toggleRecord();
      return;
    }
    if (e.code === 'KeyP' && !e.repeat) {
      this.toggleReplay();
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

  // -------------------------------------------------------------------------
  // Phase 5: frame_time_ms (browser-only metric of Table 2)
  // -------------------------------------------------------------------------

  private frameProbe: { raf: number[]; cpu: number[] } | null = null;
  private frameBenchRunning = false;

  /**
   * Replays S1 with M1..M4 for `secondsPerMethod` each and records, per
   * rendered frame, the rAF interval and the CPU time of the whole render
   * (3 viewports + GLSL sphere tracing + isolines + overlays). Results go to
   * frame_time.csv, which scripts/plot_results.py picks up from results/.
   */
  private async benchmarkFrameTime(secondsPerMethod: number, download: boolean): Promise<CsvRow[]> {
    if (this.frameBenchRunning) return [];
    this.frameBenchRunning = true;
    const rows: CsvRow[] = [];
    const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
    try {
      if (this.recorder) this.stopRecording(false);
      this.replaySourceId = 'S1_door_slam';
      this.refreshReplaySources();
      for (const solverId of SOLVER_IDS) {
        this.state.solverId = solverId;
        this.controlPanel.setState(this.state);
        this.startReplay();
        this.controlPanel.setStatus(`Frame-time bench: ${SOLVER_SHORT[solverId]} (${secondsPerMethod} s)…`, 'replay');
        await wait(500); // let shaders compile / caches warm before sampling
        this.frameProbe = { raf: [], cpu: [] };
        await wait(secondsPerMethod * 1000);
        const probe = this.frameProbe;
        this.frameProbe = null;
        const raf = stats(probe.raf);
        const cpu = stats(probe.cpu);
        const mem = this.renderer.getMemoryStats();
        rows.push({
          method: solverId,
          method_short: SOLVER_SHORT[solverId],
          layout: this.state.layoutMode,
          overlays: this.state.showDebugOverlay,
          viewport_w: this.container.clientWidth,
          viewport_h: this.container.clientHeight,
          frames: probe.raf.length,
          frame_time_ms: raf.mean,
          frame_time_std_ms: raf.std,
          frame_time_p95_ms: raf.p95,
          render_cpu_ms: cpu.mean,
          render_cpu_std_ms: cpu.std,
          render_cpu_p95_ms: cpu.p95,
          fps: raf.mean > 0 ? 1000 / raf.mean : 0,
          webgl_geometries: mem.geometries,
          webgl_textures: mem.textures,
          webgl_programs: mem.programs,
        });
      }
      if (download) downloadText('frame_time.csv', toCsv(rows));
      this.controlPanel.setStatus(
        'Frame-time bench done → frame_time.csv\n' +
          rows.map((r) => `${r.method_short}: ${(r.frame_time_ms as number).toFixed(2)} ms (render ${(r.render_cpu_ms as number).toFixed(2)} ms)`).join('\n'),
        'ok'
      );
    } finally {
      this.frameProbe = null;
      this.frameBenchRunning = false;
    }
    return rows;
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

    this.refreshPhase4Status(clampedDtSec);
    const renderStart = performance.now();
    this.renderFrame(rawDtMs, nowMs);
    if (this.frameProbe) {
      this.frameProbe.raf.push(rawDtMs);
      this.frameProbe.cpu.push(performance.now() - renderStart);
    }
    this.rafId = requestAnimationFrame((t) => this.loop(t));
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('keydown', this.onKeyDownBound);
    this.live.dispose();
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
