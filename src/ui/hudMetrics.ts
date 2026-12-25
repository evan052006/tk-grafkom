import type { SolverId } from '../core/solvers/solverInterface';
import type { DoorStateName } from '../core/simulation/doorStateMachine';
import type { WebGLMemoryStats } from '../render/splitScreenRenderer';

export interface HudTelemetrySample {
  frameTimeMs: number;
  fps: number;
  solverId: SolverId;
  tickRateHz: number;
  doorState: DoorStateName;
  doorAngleDeg: number;
  sweepSpanDeg: number;
  penetrationCm: number;
  toi: number;
  iterations: number;
  ikReachErrorCm: number | null;
  p1DesyncCm: number;
  p2DesyncCm: number;
  p1MaxSpikeCm: number;
  p2MaxSpikeCm: number;
  memory: WebGLMemoryStats;
}

const HISTORY_LEN = 120;

/**
 * Compact live telemetry HUD with zero-allocation ring-buffer Canvas 2D sparklines
 * (Frame Time ms + P1/P2 Desync cm) and live WebGL memory stats (geometries/textures/programs/calls).
 */
export class HudMetrics {
  readonly root: HTMLDivElement;

  private readonly fpsVal: HTMLSpanElement;
  private readonly memVal: HTMLSpanElement;
  private readonly doorVal: HTMLSpanElement;
  private readonly solverVal: HTMLSpanElement;
  private readonly desyncVal: HTMLSpanElement;
  private readonly frameCanvas: HTMLCanvasElement;
  private readonly frameCtx: CanvasRenderingContext2D | null;
  private readonly desyncCanvas: HTMLCanvasElement;
  private readonly desyncCtx: CanvasRenderingContext2D | null;

  private readonly frameHistory = new Float32Array(HISTORY_LEN);
  private readonly p1DesyncHistory = new Float32Array(HISTORY_LEN);
  private readonly p2DesyncHistory = new Float32Array(HISTORY_LEN);
  private writeIdx = 0;
  private filled = 0;
  private lastDomRefreshMs = -Infinity;

  constructor(container: HTMLElement) {
    this.root = document.createElement('div');
    this.root.style.cssText = `
      position:absolute;
      left:10px;
      bottom:10px;
      z-index:25;
      display:flex;
      flex-wrap:wrap;
      align-items:stretch;
      gap:8px;
      max-width:calc(80vw - 24px);
      padding:8px 10px;
      border-radius:8px;
      background:rgba(15,23,42,0.84);
      border:1px solid rgba(148,163,184,0.26);
      backdrop-filter:blur(8px);
      font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
      font-size:10.5px;
      line-height:1.4;
      color:#e2e8f0;
      pointer-events:none;
    `;

    // Telemetry text block
    const statsCol = document.createElement('div');
    statsCol.style.cssText = 'display:flex;flex-direction:column;gap:2px;min-width:295px;';

    this.fpsVal = this.addMetricRow(statsCol, 'PERF', '#34d399');
    this.memVal = this.addMetricRow(statsCol, 'WEBGL', '#a78bfa');
    this.doorVal = this.addMetricRow(statsCol, 'DOOR', '#fbbf24');
    this.solverVal = this.addMetricRow(statsCol, 'SOLVER', '#38bdf8');
    this.desyncVal = this.addMetricRow(statsCol, 'DESYNC', '#fb923c');

    this.root.appendChild(statsCol);

    // Sparkline 1: Frame Time (ms)
    const fWrap = this.makeSparklineCard('Frame Time (ms, 16.7 dashed)');
    this.frameCanvas = fWrap.canvas;
    this.frameCtx = fWrap.canvas.getContext('2d');
    this.root.appendChild(fWrap.card);

    // Sparkline 2: Client Desync (cm)
    const dWrap = this.makeSparklineCard('Desync cm (P1 cyan / P2 orange)');
    this.desyncCanvas = dWrap.canvas;
    this.desyncCtx = dWrap.canvas.getContext('2d');
    this.root.appendChild(dWrap.card);

    container.appendChild(this.root);
  }

  private addMetricRow(parent: HTMLElement, tag: string, color: string): HTMLSpanElement {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;gap:6px;white-space:nowrap;';
    const badge = document.createElement('span');
    badge.textContent = tag;
    badge.style.cssText = `color:${color};font-weight:700;min-width:48px;`;
    const val = document.createElement('span');
    val.textContent = '—';
    row.append(badge, val);
    parent.appendChild(row);
    return val;
  }

  private makeSparklineCard(title: string): { card: HTMLDivElement; canvas: HTMLCanvasElement } {
    const card = document.createElement('div');
    card.style.cssText = 'display:flex;flex-direction:column;gap:3px;';
    const cap = document.createElement('span');
    cap.textContent = title;
    cap.style.cssText = 'font-size:9.5px;color:#94a3b8;';
    const canvas = document.createElement('canvas');
    canvas.width = 160;
    canvas.height = 54;
    canvas.style.cssText =
      'width:160px;height:54px;border-radius:4px;background:rgba(2,6,23,0.65);border:1px solid rgba(148,163,184,0.18);';
    card.append(cap, canvas);
    return { card, canvas };
  }

  resetHistory(): void {
    this.frameHistory.fill(0);
    this.p1DesyncHistory.fill(0);
    this.p2DesyncHistory.fill(0);
    this.writeIdx = 0;
    this.filled = 0;
    this.lastDomRefreshMs = -Infinity;
  }

  update(sample: HudTelemetrySample, nowMs: number): void {
    this.frameHistory[this.writeIdx] = sample.frameTimeMs;
    this.p1DesyncHistory[this.writeIdx] = sample.p1DesyncCm;
    this.p2DesyncHistory[this.writeIdx] = sample.p2DesyncCm;
    this.writeIdx = (this.writeIdx + 1) % HISTORY_LEN;
    if (this.filled < HISTORY_LEN) this.filled++;

    // Throttle DOM & sparkline repaints to ~12 Hz so HUD never slows WebGL
    if (nowMs - this.lastDomRefreshMs < 80) return;
    this.lastDomRefreshMs = nowMs;

    const { mean, std } = this.computeMeanStd(this.frameHistory, this.filled);
    this.fpsVal.textContent = `${sample.fps.toFixed(0)} FPS | ${mean.toFixed(2)} ± ${std.toFixed(2)} ms`;
    this.memVal.textContent = `geo:${sample.memory.geometries} tex:${sample.memory.textures} prog:${sample.memory.programs} calls:${sample.memory.calls}`;
    this.doorVal.textContent = `${sample.doorState} θ=${sample.doorAngleDeg.toFixed(1)}° Δθ=${sample.sweepSpanDeg.toFixed(1)}°`;

    const ikStr = sample.ikReachErrorCm !== null ? `${sample.ikReachErrorCm.toFixed(2)}cm` : 'idle';
    this.solverVal.textContent = `${sample.solverId} @${sample.tickRateHz}Hz | pen=${sample.penetrationCm.toFixed(2)}cm toi=${sample.toi.toFixed(2)} it=${sample.iterations} ik=${ikStr}`;
    this.desyncVal.textContent = `P1:${sample.p1DesyncCm.toFixed(1)}cm(max ${sample.p1MaxSpikeCm.toFixed(1)}) | P2:${sample.p2DesyncCm.toFixed(1)}cm(max ${sample.p2MaxSpikeCm.toFixed(1)})`;

    this.drawFrameSparkline();
    this.drawDesyncSparkline();
  }

  private computeMeanStd(buf: Float32Array, count: number): { mean: number; std: number } {
    if (count === 0) return { mean: 0, std: 0 };
    let sum = 0;
    for (let i = 0; i < count; i++) sum += buf[i];
    const mean = sum / count;
    let varSum = 0;
    for (let i = 0; i < count; i++) {
      const d = buf[i] - mean;
      varSum += d * d;
    }
    return { mean, std: Math.sqrt(varSum / count) };
  }

  private drawFrameSparkline(): void {
    const ctx = this.frameCtx;
    if (!ctx || this.filled < 2) return;
    const w = this.frameCanvas.width;
    const h = this.frameCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const maxMs = 33.3;
    // 16.67 ms (60 FPS) dashed guideline
    const y60 = h - (16.67 / maxMs) * h;
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < this.filled; i++) {
      const idx = (this.writeIdx - this.filled + i + HISTORY_LEN) % HISTORY_LEN;
      const x = (i / (HISTORY_LEN - 1)) * w;
      const y = h - Math.min(1, this.frameHistory[idx] / maxMs) * (h - 4) - 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  private drawDesyncSparkline(): void {
    const ctx = this.desyncCtx;
    if (!ctx || this.filled < 2) return;
    const w = this.desyncCanvas.width;
    const h = this.desyncCanvas.height;
    ctx.clearRect(0, 0, w, h);

    let peak = 20;
    for (let i = 0; i < this.filled; i++) {
      peak = Math.max(peak, this.p1DesyncHistory[i], this.p2DesyncHistory[i]);
    }

    const plotSeries = (buf: Float32Array, color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < this.filled; i++) {
        const idx = (this.writeIdx - this.filled + i + HISTORY_LEN) % HISTORY_LEN;
        const x = (i / (HISTORY_LEN - 1)) * w;
        const y = h - Math.min(1, buf[idx] / peak) * (h - 4) - 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    plotSeries(this.p1DesyncHistory, '#38bdf8');
    plotSeries(this.p2DesyncHistory, '#fb923c');
  }

  dispose(): void {
    this.root.remove();
  }
}
