import type { BlockingMode, SolverId } from '../core/solvers/solverInterface';
import type { TickRateHz } from '../core/network/authoritativeServer';
import type { LayoutMode, ServerCameraMode } from '../render/splitScreenRenderer';

export type NetworkPresetId = 'lan' | 'low' | 'high' | 'asymmetric' | 'custom';
/** auto_demo: Phase 3 showcase driver; live: Dual Gamepad + Keyboard fallback; replay: JSON playback. */
export type InputMode = 'auto_demo' | 'live' | 'replay';

export interface ReplaySourceOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export type StatusTone = 'info' | 'rec' | 'replay' | 'ok' | 'error';

export interface NetworkPreset {
  id: Exclude<NetworkPresetId, 'custom'>;
  label: string;
  p1RttMs: number;
  p1JitterMs: number;
  p2RttMs: number;
  p2JitterMs: number;
}

export const NETWORK_PRESETS: readonly NetworkPreset[] = Object.freeze([
  { id: 'lan', label: 'LAN (0 / 0 ms)', p1RttMs: 0, p1JitterMs: 0, p2RttMs: 0, p2JitterMs: 0 },
  { id: 'low', label: 'Low (50 / 50 ms)', p1RttMs: 50, p1JitterMs: 5, p2RttMs: 50, p2JitterMs: 5 },
  { id: 'high', label: 'High (150 / 150 ms)', p1RttMs: 150, p1JitterMs: 15, p2RttMs: 150, p2JitterMs: 15 },
  {
    id: 'asymmetric',
    label: 'Asymmetric (20 / 150 ms)',
    p1RttMs: 20,
    p1JitterMs: 5,
    p2RttMs: 150,
    p2JitterMs: 20,
  },
]);

export interface ControlState {
  solverId: SolverId;
  tickRateHz: TickRateHz;
  networkPreset: NetworkPresetId;
  p1RttMs: number;
  p1JitterMs: number;
  p2RttMs: number;
  p2JitterMs: number;
  doorOmegaDeg: number;
  blockingMode: BlockingMode;
  cooldownMs: 0 | 150;
  showGhosts: boolean;
  showDebugOverlay: boolean;
  showOverlaysInClientViews: boolean;
  showColliderWireframes: boolean;
  visualSmoothing: boolean;
  cornerRadiusPreview: 0 | 0.01 | 0.03;
  sliceY: number;
  layoutMode: LayoutMode;
  serverCameraMode: ServerCameraMode;
  inputMode: InputMode;
  paused: boolean;
}

export interface ControlPanelCallbacks {
  onSimConfigChange: (state: ControlState) => void;
  onVisualChange: (state: ControlState) => void;
  onTogglePause: () => void;
  onStepTick: () => void;
  onResetSim: () => void;
  onRebuildRenderer: () => void;
  /** Optional Phase 4 seams (buttons stay disabled until Phase 4 attaches handlers). */
  onToggleRecord?: () => void;
  onToggleReplay?: () => void;
  /** Phase 4: replay source picker, JSON import / export. */
  onReplaySourceChange?: (value: string) => void;
  onLoadRecordingFile?: (file: File) => void;
  onExportRecording?: () => void;
  /** Phase 5: measure frame_time_ms for M1-M4 in the browser. */
  onFrameTimeBench?: () => void;
}

const SOLVER_LABELS: Record<SolverId, string> = {
  DCD_MESH_BVH: '1 · M1: DCD Mesh + SAH-BVH',
  SDF_LOCAL_OPT_XPBD: '2 · M2: Composite SDF + XPBD',
  CCD_CA_TOI: '3 · M3: 3D CA-CCD (TOI)',
  IMPLICIT_SVSDF: '4 · M4: Implicit SVSDF',
};

/**
 * Collapsible floating control drawer for Phase 3 interactive inspection.
 * Positioned along the top-left of Viewport 1 so P2 (40%) and Server Truth (20%) remain unobstructed.
 */
export class ControlPanel {
  readonly root: HTMLDivElement;
  private readonly bodyEl: HTMLDivElement;
  private readonly collapseBtn: HTMLButtonElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly solverSelect: HTMLSelectElement;
  private readonly tickSelect: HTMLSelectElement;
  private readonly netSelect: HTMLSelectElement;
  private readonly p1RttInput: HTMLInputElement;
  private readonly p1RttVal: HTMLSpanElement;
  private readonly p2RttInput: HTMLInputElement;
  private readonly p2RttVal: HTMLSpanElement;
  private readonly omegaInput: HTMLInputElement;
  private readonly omegaVal: HTMLSpanElement;
  private readonly blockSelect: HTMLSelectElement;
  private readonly cooldownSelect: HTMLSelectElement;
  private readonly ghostCheck: HTMLInputElement;
  private readonly overlayCheck: HTMLInputElement;
  private readonly clientOverlayCheck: HTMLInputElement;
  private readonly wireCheck: HTMLInputElement;
  private readonly smoothCheck: HTMLInputElement;
  private readonly rhoSelect: HTMLSelectElement;
  private readonly sliceInput: HTMLInputElement;
  private readonly sliceVal: HTMLSpanElement;
  private readonly layoutSelect: HTMLSelectElement;
  private readonly serverCamSelect: HTMLSelectElement;
  private readonly inputModeSelect: HTMLSelectElement;
  private readonly recBtn: HTMLButtonElement;
  private readonly repBtn: HTMLButtonElement;
  private replaySourceSelect: HTMLSelectElement | null = null;
  private statusEl: HTMLDivElement | null = null;
  private traceEl: HTMLDivElement | null = null;
  private padEl: HTMLDivElement | null = null;
  private fileInput: HTMLInputElement | null = null;

  private state: ControlState;
  private collapsed = false;

  constructor(
    container: HTMLElement,
    initialState: ControlState,
    callbacks: ControlPanelCallbacks
  ) {
    this.state = { ...initialState };

    this.root = document.createElement('div');
    this.root.style.cssText = `
      position:absolute;
      top:42px;
      left:10px;
      width:272px;
      max-height:calc(100vh - 196px);
      z-index:30;
      display:flex;
      flex-direction:column;
      background:rgba(15,23,42,0.88);
      border:1px solid rgba(148,163,184,0.28);
      border-radius:8px;
      backdrop-filter:blur(8px);
      color:#e2e8f0;
      font-size:11.5px;
      box-shadow:0 8px 24px rgba(0,0,0,0.45);
      pointer-events:auto;
    `;

    // Header
    const header = document.createElement('div');
    header.style.cssText = `
      display:flex;
      align-items:center;
      justify-content:space-between;
      padding:7px 10px;
      border-bottom:1px solid rgba(148,163,184,0.18);
      font-weight:700;
      font-size:11px;
      letter-spacing:0.05em;
      text-transform:uppercase;
      color:#38bdf8;
    `;
    const title = document.createElement('span');
    title.textContent = 'SVSDF Benchmark Controls';
    this.collapseBtn = this.makeButton('Hide ▴', () => {
      this.collapsed = !this.collapsed;
      this.bodyEl.style.display = this.collapsed ? 'none' : 'flex';
      this.collapseBtn.textContent = this.collapsed ? 'Show ▾' : 'Hide ▴';
    });
    this.collapseBtn.style.padding = '2px 7px';
    header.append(title, this.collapseBtn);
    this.root.appendChild(header);

    // Scrollable body
    this.bodyEl = document.createElement('div');
    this.bodyEl.className = 'cp-scroll';
    this.bodyEl.style.cssText = `
      display:flex;
      flex-direction:column;
      gap:8px;
      padding:9px 10px;
      overflow-y:auto;
    `;
    this.root.appendChild(this.bodyEl);

    // Section 1: Solver & Simulation
    this.addSectionTitle('Solver & Simulation');

    this.solverSelect = this.addSelect(
      'Method (1-4)',
      (Object.keys(SOLVER_LABELS) as SolverId[]).map((id) => ({
        value: id,
        label: SOLVER_LABELS[id],
      })),
      this.state.solverId,
      (v) => {
        this.state.solverId = v as SolverId;
        callbacks.onSimConfigChange({ ...this.state });
      }
    );

    this.tickSelect = this.addSelect(
      'Server Tick',
      [60, 30, 20, 10].map((hz) => ({ value: String(hz), label: `${hz} Hz (${(1000 / hz).toFixed(1)} ms)` })),
      String(this.state.tickRateHz),
      (v) => {
        this.state.tickRateHz = Number(v) as TickRateHz;
        callbacks.onSimConfigChange({ ...this.state });
      }
    );

    const omegaRow = this.addSlider('Door ω', 90, 360, 15, this.state.doorOmegaDeg, '°/s', (v) => {
      this.state.doorOmegaDeg = v;
      callbacks.onSimConfigChange({ ...this.state });
    });
    this.omegaInput = omegaRow.input;
    this.omegaVal = omegaRow.valEl;

    this.blockSelect = this.addSelect(
      'Blocking Mode',
      [
        { value: 'PUSH_PLAYER', label: 'PUSH_PLAYER (Action)' },
        { value: 'HARD_BLOCK', label: 'HARD_BLOCK (Stop at Contact)' },
      ],
      this.state.blockingMode,
      (v) => {
        this.state.blockingMode = v as BlockingMode;
        callbacks.onSimConfigChange({ ...this.state });
      }
    );

    this.cooldownSelect = this.addSelect(
      'Interact Cooldown',
      [
        { value: '150', label: '150 ms (Realistic)' },
        { value: '0', label: '0 ms (Race Stress)' },
      ],
      String(this.state.cooldownMs),
      (v) => {
        this.state.cooldownMs = Number(v) as 0 | 150;
        callbacks.onSimConfigChange({ ...this.state });
      }
    );

    // Section 2: Virtual Network
    this.addSectionTitle('Virtual Network (RTT / Jitter)');

    this.netSelect = this.addSelect(
      'Preset',
      [
        ...NETWORK_PRESETS.map((p) => ({ value: p.id, label: p.label })),
        { value: 'custom', label: 'Custom Sliders' },
      ],
      this.state.networkPreset,
      (v) => {
        this.state.networkPreset = v as NetworkPresetId;
        const preset = NETWORK_PRESETS.find((p) => p.id === v);
        if (preset) {
          this.state.p1RttMs = preset.p1RttMs;
          this.state.p1JitterMs = preset.p1JitterMs;
          this.state.p2RttMs = preset.p2RttMs;
          this.state.p2JitterMs = preset.p2JitterMs;
          this.syncControlsFromState();
          callbacks.onSimConfigChange({ ...this.state });
        }
      }
    );

    const p1Row = this.addSlider('P1 RTT', 0, 250, 10, this.state.p1RttMs, ' ms', (v) => {
      this.state.p1RttMs = v;
      this.state.p1JitterMs = v === 0 ? 0 : Math.min(25, Math.round(v * 0.15));
      this.state.networkPreset = 'custom';
      this.netSelect.value = 'custom';
      callbacks.onSimConfigChange({ ...this.state });
    });
    this.p1RttInput = p1Row.input;
    this.p1RttVal = p1Row.valEl;

    const p2Row = this.addSlider('P2 RTT', 0, 250, 10, this.state.p2RttMs, ' ms', (v) => {
      this.state.p2RttMs = v;
      this.state.p2JitterMs = v === 0 ? 0 : Math.min(25, Math.round(v * 0.15));
      this.state.networkPreset = 'custom';
      this.netSelect.value = 'custom';
      callbacks.onSimConfigChange({ ...this.state });
    });
    this.p2RttInput = p2Row.input;
    this.p2RttVal = p2Row.valEl;

    // Section 3: Visuals, Shaders & Viewports
    this.addSectionTitle('Viewports & GLSL Debug');

    this.layoutSelect = this.addSelect(
      'Layout',
      [
        { value: 'split_40_40_20', label: '40% P1 | 40% P2 | 20% Server' },
        { value: 'split_bottom_server', label: 'Top P1/P2 | Bottom 28% Server' },
        { value: 'server_showcase', label: 'Server Truth Full (100%)' },
      ],
      this.state.layoutMode,
      (v) => {
        this.state.layoutMode = v as LayoutMode;
        callbacks.onVisualChange({ ...this.state });
      }
    );

    this.serverCamSelect = this.addSelect(
      'Server Camera',
      [
        { value: 'top_down_ortho', label: 'Top-Down Orthographic' },
        { value: 'orbit_3d', label: '3D Orbit (Drag + Wheel)' },
      ],
      this.state.serverCameraMode,
      (v) => {
        this.state.serverCameraMode = v as ServerCameraMode;
        callbacks.onVisualChange({ ...this.state });
      }
    );

    this.rhoSelect = this.addSelect(
      'Shader ρ Preview',
      [
        { value: '0', label: 'ρ = 0.00 m (Sharp GPU preview)' },
        { value: '0.01', label: 'ρ = 0.01 m (CPU Physics default)' },
        { value: '0.03', label: 'ρ = 0.03 m (Smooth GPU preview)' },
      ],
      String(this.state.cornerRadiusPreview),
      (v) => {
        this.state.cornerRadiusPreview = Number(v) as 0 | 0.01 | 0.03;
        callbacks.onVisualChange({ ...this.state });
      }
    );

    const sliceRow = this.addSlider('Isoline Y', 0.02, 1.8, 0.02, this.state.sliceY, ' m', (v) => {
      this.state.sliceY = v;
      callbacks.onVisualChange({ ...this.state });
    });
    this.sliceInput = sliceRow.input;
    this.sliceVal = sliceRow.valEl;

    this.ghostCheck = this.addCheckbox('Server Ghost Meshes (G)', this.state.showGhosts, (checked) => {
      this.state.showGhosts = checked;
      callbacks.onVisualChange({ ...this.state });
    });
    this.overlayCheck = this.addCheckbox(
      'GLSL & Method Overlays (V)',
      this.state.showDebugOverlay,
      (checked) => {
        this.state.showDebugOverlay = checked;
        callbacks.onVisualChange({ ...this.state });
      }
    );
    this.clientOverlayCheck = this.addCheckbox(
      'Show Overlays in P1/P2 Views',
      this.state.showOverlaysInClientViews,
      (checked) => {
        this.state.showOverlaysInClientViews = checked;
        callbacks.onVisualChange({ ...this.state });
      }
    );
    this.wireCheck = this.addCheckbox(
      'Capsule Collider Wireframes (C)',
      this.state.showColliderWireframes,
      (checked) => {
        this.state.showColliderWireframes = checked;
        callbacks.onVisualChange({ ...this.state });
      }
    );
    this.smoothCheck = this.addCheckbox(
      'Client Visual Smooth (α=0.25)',
      this.state.visualSmoothing,
      (checked) => {
        this.state.visualSmoothing = checked;
        callbacks.onVisualChange({ ...this.state });
      }
    );

    // Section 4: Playback & Input
    this.addSectionTitle('Playback & Input');

    this.inputModeSelect = this.addSelect(
      'Driver',
      [
        { value: 'auto_demo', label: 'Auto-Demo Showcase' },
        { value: 'live', label: 'Live: 2 Gamepads + Keyboard' },
        { value: 'replay', label: 'Replay JSON (P)' },
      ],
      this.state.inputMode,
      (v) => {
        this.state.inputMode = v as InputMode;
        callbacks.onVisualChange({ ...this.state });
      }
    );

    const btnGrid = document.createElement('div');
    btnGrid.style.cssText = 'display:grid;grid-template-columns:1fr 1fr;gap:5px;';
    this.pauseBtn = this.makeButton(this.state.paused ? 'Resume (Spc)' : 'Pause (Spc)', () =>
      callbacks.onTogglePause()
    );
    const stepBtn = this.makeButton('Step Tick (.)', () => callbacks.onStepTick());
    const resetBtn = this.makeButton('Reset Sim', () => callbacks.onResetSim());
    const rebuildBtn = this.makeButton('Rebuild WebGL', () => callbacks.onRebuildRenderer());
    rebuildBtn.title = 'Disposes and rebuilds WebGLRenderer to verify zero resource leaks';
    btnGrid.append(this.pauseBtn, stepBtn, resetBtn, rebuildBtn);
    this.bodyEl.appendChild(btnGrid);

    // Phase 4 Record / Replay
    const p4Row = document.createElement('div');
    p4Row.style.cssText = 'display:grid;grid-template-columns:1fr 1fr;gap:5px;';
    const recBtn = this.makeButton('Record (R)', () => callbacks.onToggleRecord?.());
    const repBtn = this.makeButton('Replay (P)', () => callbacks.onToggleReplay?.());
    this.recBtn = recBtn;
    this.repBtn = repBtn;
    if (!callbacks.onToggleRecord) {
      recBtn.disabled = true;
      recBtn.style.opacity = '0.45';
      recBtn.title = 'Wired in Phase 4 (replayManager.ts)';
    }
    if (!callbacks.onToggleReplay) {
      repBtn.disabled = true;
      repBtn.style.opacity = '0.45';
      repBtn.title = 'Wired in Phase 4 (replayManager.ts)';
    }
    p4Row.append(recBtn, repBtn);
    this.bodyEl.appendChild(p4Row);

    if (callbacks.onReplaySourceChange) {
      const onSource = callbacks.onReplaySourceChange;
      this.replaySourceSelect = this.addSelect('Replay Source', [], '', (v) => onSource(v));
    }

    if (callbacks.onLoadRecordingFile || callbacks.onExportRecording) {
      const ioRow = document.createElement('div');
      ioRow.style.cssText = 'display:grid;grid-template-columns:1fr 1fr;gap:5px;';
      const fileInput = document.createElement('input');
      fileInput.type = 'file';
      fileInput.accept = '.json,application/json';
      fileInput.style.display = 'none';
      fileInput.addEventListener('change', () => {
        const file = fileInput.files?.[0];
        if (file) callbacks.onLoadRecordingFile?.(file);
        fileInput.value = '';
      });
      this.fileInput = fileInput;
      const loadBtn = this.makeButton('Load JSON…', () => fileInput.click());
      const exportBtn = this.makeButton('Export JSON', () => callbacks.onExportRecording?.());
      loadBtn.title = 'Load a recording (Listing 4 schema) as the replay source';
      exportBtn.title = 'Download the selected replay source as JSON';
      if (!callbacks.onLoadRecordingFile) loadBtn.disabled = true;
      if (!callbacks.onExportRecording) exportBtn.disabled = true;
      ioRow.append(loadBtn, exportBtn, fileInput);
      this.bodyEl.appendChild(ioRow);
    }

    if (callbacks.onFrameTimeBench) {
      const benchBtn = this.makeButton('Frame-time bench (M1–M4)', () => callbacks.onFrameTimeBench?.());
      benchBtn.title = 'Replays S1 with each method for 5 s and downloads frame_time.csv (Table 2 frame_time_ms)';
      this.bodyEl.appendChild(benchBtn);
    }

    if (callbacks.onToggleRecord || callbacks.onToggleReplay) {
      this.statusEl = document.createElement('div');
      this.statusEl.style.cssText = `
        padding:5px 7px;
        border-radius:4px;
        background:rgba(2,6,23,0.65);
        font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
        font-size:10.5px;
        line-height:1.35;
        white-space:pre-wrap;
        word-break:break-word;
      `;
      this.padEl = document.createElement('div');
      this.padEl.style.cssText = 'font-size:10px;color:#94a3b8;line-height:1.35;';
      this.traceEl = document.createElement('div');
      this.traceEl.style.cssText = `
        font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
        font-size:9.5px;
        color:#94a3b8;
        line-height:1.35;
        white-space:pre;
      `;
      this.traceEl.title = 'Live trace digests: input & jitter must match across M1-M4 for the same recording';
      this.bodyEl.append(this.statusEl, this.padEl, this.traceEl);
      this.setStatus('Idle — R: record · P: replay', 'info');
    }

    container.appendChild(this.root);
  }

  /** Phase 4: replaces the replay source options and selects one. */
  setReplaySources(options: readonly ReplaySourceOption[], selected: string): void {
    const sel = this.replaySourceSelect;
    if (!sel) return;
    sel.replaceChildren();
    for (const opt of options) {
      const o = document.createElement('option');
      o.value = opt.value;
      o.textContent = opt.label;
      o.disabled = Boolean(opt.disabled);
      sel.appendChild(o);
    }
    sel.value = selected;
  }

  /** Phase 4: record / replay status line. */
  setStatus(text: string, tone: StatusTone = 'info'): void {
    if (!this.statusEl) return;
    const colors: Record<StatusTone, string> = {
      info: '#cbd5e1',
      rec: '#f87171',
      replay: '#38bdf8',
      ok: '#4ade80',
      error: '#fbbf24',
    };
    this.statusEl.textContent = text;
    this.statusEl.style.color = colors[tone];
  }

  /** Phase 4: connected gamepad summary. */
  setPadInfo(text: string): void {
    if (this.padEl) this.padEl.textContent = text;
  }

  /** Phase 4: live input / jitter / state digests. */
  setTraceInfo(text: string): void {
    if (this.traceEl) this.traceEl.textContent = text;
  }

  /** Phase 4: button labels reflecting record / replay activity. */
  setRecordReplayActive(recording: boolean, replaying: boolean): void {
    this.recBtn.textContent = recording ? '■ Stop Rec (R)' : 'Record (R)';
    this.recBtn.style.borderColor = recording ? '#f87171' : 'rgba(148,163,184,0.32)';
    this.repBtn.textContent = replaying ? '■ Stop Replay (P)' : 'Replay (P)';
    this.repBtn.style.borderColor = replaying ? '#38bdf8' : 'rgba(148,163,184,0.32)';
  }

  /** Syncs UI inputs after hotkey or programmatic state changes. */
  setState(next: ControlState): void {
    this.state = { ...next };
    this.syncControlsFromState();
  }

  private syncControlsFromState(): void {
    this.solverSelect.value = this.state.solverId;
    this.tickSelect.value = String(this.state.tickRateHz);
    this.netSelect.value = this.state.networkPreset;
    this.p1RttInput.value = String(this.state.p1RttMs);
    this.p1RttVal.textContent = `${this.state.p1RttMs} ms`;
    this.p2RttInput.value = String(this.state.p2RttMs);
    this.p2RttVal.textContent = `${this.state.p2RttMs} ms`;
    this.omegaInput.value = String(this.state.doorOmegaDeg);
    this.omegaVal.textContent = `${this.state.doorOmegaDeg}°/s`;
    this.blockSelect.value = this.state.blockingMode;
    this.cooldownSelect.value = String(this.state.cooldownMs);
    this.ghostCheck.checked = this.state.showGhosts;
    this.overlayCheck.checked = this.state.showDebugOverlay;
    this.clientOverlayCheck.checked = this.state.showOverlaysInClientViews;
    this.wireCheck.checked = this.state.showColliderWireframes;
    this.smoothCheck.checked = this.state.visualSmoothing;
    this.rhoSelect.value = String(this.state.cornerRadiusPreview);
    this.sliceInput.value = String(this.state.sliceY);
    this.sliceVal.textContent = `${this.state.sliceY.toFixed(2)} m`;
    this.layoutSelect.value = this.state.layoutMode;
    this.serverCamSelect.value = this.state.serverCameraMode;
    this.inputModeSelect.value = this.state.inputMode;
    this.pauseBtn.textContent = this.state.paused ? 'Resume (Spc)' : 'Pause (Spc)';
  }

  private addSectionTitle(text: string): void {
    const el = document.createElement('div');
    el.textContent = text;
    el.style.cssText = `
      margin-top:2px;
      padding-top:4px;
      border-top:1px solid rgba(148,163,184,0.16);
      font-size:10px;
      font-weight:700;
      letter-spacing:0.06em;
      text-transform:uppercase;
      color:#94a3b8;
    `;
    this.bodyEl.appendChild(el);
  }

  private addSelect(
    label: string,
    options: { value: string; label: string }[],
    initial: string,
    onChange: (value: string) => void
  ): HTMLSelectElement {
    const row = document.createElement('label');
    row.style.cssText = 'display:flex;flex-direction:column;gap:3px;';
    const cap = document.createElement('span');
    cap.textContent = label;
    cap.style.cssText = 'color:#cbd5e1;font-size:10.5px;';

    const sel = document.createElement('select');
    sel.style.cssText = `
      width:100%;
      padding:4px 6px;
      border-radius:4px;
      border:1px solid rgba(148,163,184,0.3);
      background:#0f172a;
      color:#f8fafc;
      font-size:11px;
    `;
    for (const opt of options) {
      const o = document.createElement('option');
      o.value = opt.value;
      o.textContent = opt.label;
      sel.appendChild(o);
    }
    sel.value = initial;
    sel.addEventListener('change', () => {
      onChange(sel.value);
      sel.blur();
    });
    row.append(cap, sel);
    this.bodyEl.appendChild(row);
    return sel;
  }

  private addSlider(
    label: string,
    min: number,
    max: number,
    step: number,
    initial: number,
    unit: string,
    onChange: (value: number) => void
  ): { input: HTMLInputElement; valEl: HTMLSpanElement } {
    const wrap = document.createElement('div');
    wrap.style.cssText = 'display:flex;flex-direction:column;gap:2px;';

    const top = document.createElement('div');
    top.style.cssText = 'display:flex;justify-content:space-between;font-size:10.5px;color:#cbd5e1;';
    const lbl = document.createElement('span');
    lbl.textContent = label;
    const valEl = document.createElement('span');
    valEl.style.fontFamily = 'ui-monospace,SFMono-Regular,Menlo,monospace';
    valEl.textContent = `${Number.isInteger(step) ? initial : initial.toFixed(2)}${unit}`;
    top.append(lbl, valEl);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(initial);
    input.style.cssText = 'width:100%;accent-color:#38bdf8;margin:0;';
    input.addEventListener('input', () => {
      const n = Number(input.value);
      valEl.textContent = `${Number.isInteger(step) ? n : n.toFixed(2)}${unit}`;
      onChange(n);
    });

    wrap.append(top, input);
    this.bodyEl.appendChild(wrap);
    return { input, valEl };
  }

  private addCheckbox(
    label: string,
    initial: boolean,
    onChange: (checked: boolean) => void
  ): HTMLInputElement {
    const row = document.createElement('label');
    row.style.cssText =
      'display:flex;align-items:center;gap:7px;cursor:pointer;font-size:11px;color:#e2e8f0;';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = initial;
    cb.style.accentColor = '#38bdf8';
    cb.addEventListener('change', () => onChange(cb.checked));
    const span = document.createElement('span');
    span.textContent = label;
    row.append(cb, span);
    this.bodyEl.appendChild(row);
    return cb;
  }

  private makeButton(text: string, onClick: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = text;
    btn.style.cssText = `
      padding:5px 7px;
      border-radius:4px;
      border:1px solid rgba(148,163,184,0.32);
      background:rgba(30,41,59,0.9);
      color:#f8fafc;
      font-size:10.5px;
      font-weight:600;
      cursor:pointer;
    `;
    btn.addEventListener('click', () => {
      onClick();
      btn.blur();
    });
    return btn;
  }

  dispose(): void {
    this.fileInput?.remove();
    this.root.remove();
  }
}
