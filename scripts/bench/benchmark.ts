/**
 * Phase 5 — Headless benchmark library (Node only: process.hrtime / memory).
 *
 * Run matrix (Section 5.4):
 *   core     4 methods x 4 tick rates x 4 networks x 5 scenarios (S1..S5) = 320 runs
 *   s6       4 methods x N in {1, 10, 50, 200} crowd scalability        =  16 runs
 *                                                                    total = 336 runs
 *   variant  S1 omega/blocking variants + S3 0 ms cooldown (Section 5.2)  =  20 runs
 *   ablation corner radius rho in {0, 0.01, 0.03} on S4 x 4 methods       =  12 runs
 *   rq1_stress S1 at omega = 360 deg/s x 4 tick rates x 4 methods (RQ1)    =  16 runs
 *   s6_mesh5k  S6 with the M1 mesh refined to ~4,900 triangles (7.3 #7)     =   4 runs
 *
 * Deterministic metrics come from src/core/telemetry/metricsCollector.ts;
 * this file adds the machine-dependent ones: solve() time measured with
 * process.hrtime.bigint() over K repetitions (Section 7.3 #4) and memory.
 */
import { hrtime, memoryUsage } from 'node:process';
import { DEFAULT_DOOR_CONFIG, type DoorGeometryConfig } from '../../src/core/geometry/compositeDoorSdf';
import { INPUT_RATE_HZ, type TickRateHz } from '../../src/core/network/authoritativeServer';
import type { LinkConfig } from '../../src/core/network/virtualNetwork';
import {
  ReplayInputSource,
  recordingSimConfig,
  simConfigFromRecording,
  type InputRecording,
} from '../../src/core/simulation/replayManager';
import { CrowdSimEngine, SimEngine, percentile } from '../../src/core/simulation/simEngine';
import {
  NETWORK_CONDITIONS,
  createCrowdScenario,
  generateScenario,
  getScenario,
  scenariosInGroup,
  type CoreScenarioId,
  type ScenarioGroup,
} from '../../src/core/simulation/syntheticScenarios';
import { createSolver, SOLVER_IDS } from '../../src/core/solvers/solverFactory';
import type {
  BlockingMode,
  CollisionResult3D,
  ICollisionSolver3D,
  SolverId,
  SolverInput3D,
} from '../../src/core/solvers/solverInterface';
import {
  MetricsCollector,
  detectTunneling,
  emptySamples,
  mergeSamples,
  playerDoorClearance,
  summarizeSamples,
  type MetricSamples,
  type RunMetrics,
  type TickLogRow,
} from '../../src/core/telemetry/metricsCollector';
import type { CsvRow } from '../../src/core/telemetry/csvExporter';

export const METHOD_SHORT: Record<SolverId, string> = {
  DCD_MESH_BVH: 'M1',
  SDF_LOCAL_OPT_XPBD: 'M2',
  CCD_CA_TOI: 'M3',
  IMPLICIT_SVSDF: 'M4',
};

export const TICK_RATES: readonly TickRateHz[] = [60, 30, 20, 10];
export type NetworkName = keyof typeof NETWORK_CONDITIONS;
export const NETWORK_NAMES: readonly NetworkName[] = ['LAN', 'Low', 'High', 'Asymmetric'];
export const CORE_GROUPS: readonly ScenarioGroup[] = ['S1', 'S2', 'S3', 'S4', 'S5'];
export const S6_SIZES = [1, 10, 50, 200] as const;
export const RHO_VALUES = [0, 0.01, 0.03] as const;

export type RunGroup = 'core' | 's6' | 'variant' | 'ablation_rho' | 'rq1_stress' | 's6_mesh5k';
export const ALL_GROUPS: readonly RunGroup[] = ['core', 's6', 'variant', 'ablation_rho', 'rq1_stress', 's6_mesh5k'];
/** M1 tessellation scale for the high-detail S6 variant (~4,900 triangles vs ~1,450 standard). */
export const MESH_5K_DETAIL_SCALE = 1.85;

export interface RunSpec {
  runId: string;
  group: RunGroup;
  /** S1..S6 */
  scenario: string;
  /** Recordings replayed for this run (S5 = S5a + S5b + S5c pooled). Empty for S6. */
  recordings: CoreScenarioId[];
  method: SolverId;
  tickRateHz: TickRateHz;
  network: NetworkName | 'nominal';
  links: [LinkConfig, LinkConfig];
  doorOmegaDeg: number;
  blockingMode: BlockingMode;
  cooldownMs: number;
  cornerRadius: number;
  crowdN: number;
  variant: string;
  /** M1 mesh tessellation scale (1 = standard ~1,450 triangles). */
  meshDetailScale: number;
}

export interface TimingOptions {
  /** K repetitions per timed solve() sample (Section 7.3 #4: K = 1000). */
  repeats: number;
  /** solve() calls re-timed per run (stratified: contact / free). */
  samples: number;
  warmup: number;
}

export const DEFAULT_TIMING: TimingOptions = { repeats: 1000, samples: 16, warmup: 200 };
export const QUICK_TIMING: TimingOptions = { repeats: 20, samples: 6, warmup: 10 };

const geometryWithRho = (rho: number): DoorGeometryConfig => ({ ...DEFAULT_DOOR_CONFIG, cornerRadius: rho });

// ---------------------------------------------------------------------------
// Matrix
// ---------------------------------------------------------------------------

function nominal(group: ScenarioGroup) {
  const first = scenariosInGroup(group)[0];
  return recordingSimConfig(generateScenario(first.id));
}

function coreSpec(
  group: ScenarioGroup,
  method: SolverId,
  tickRateHz: TickRateHz,
  network: NetworkName
): RunSpec {
  const nom = nominal(group);
  const recs = scenariosInGroup(group).map((s) => s.id);
  return {
    runId: `core_${group}_${METHOD_SHORT[method]}_${tickRateHz}Hz_${network}`,
    group: 'core',
    scenario: group,
    recordings: recs,
    method,
    tickRateHz,
    network,
    links: NETWORK_CONDITIONS[network].map((l) => ({ ...l })) as [LinkConfig, LinkConfig],
    doorOmegaDeg: nom.doorOmegaDeg,
    blockingMode: nom.blockingMode,
    cooldownMs: nom.cooldownMs,
    cornerRadius: DEFAULT_DOOR_CONFIG.cornerRadius,
    crowdN: 0,
    variant: 'nominal',
    meshDetailScale: 1,
  };
}

function nominalSpec(id: CoreScenarioId, method: SolverId, group: RunGroup, variant: string, over: Partial<RunSpec>): RunSpec {
  const def = getScenario(id);
  const nom = def.simConfig;
  const base: RunSpec = {
    runId: '',
    group,
    scenario: def.group,
    recordings: [id],
    method,
    tickRateHz: nom.tickRateHz,
    network: 'nominal',
    links: [{ ...nom.links[0] }, { ...nom.links[1] }],
    doorOmegaDeg: nom.doorOmegaDeg,
    blockingMode: nom.blockingMode,
    cooldownMs: nom.cooldownMs,
    cornerRadius: DEFAULT_DOOR_CONFIG.cornerRadius,
    crowdN: 0,
    variant,
    meshDetailScale: 1,
    ...over,
  };
  base.runId = `${group}_${def.group}_${variant}_${METHOD_SHORT[method]}`;
  return base;
}

/** Full run list in a fixed, reproducible order. */
export function buildRunMatrix(groups: readonly RunGroup[] = ALL_GROUPS): RunSpec[] {
  const runs: RunSpec[] = [];
  if (groups.includes('core')) {
    for (const g of CORE_GROUPS)
      for (const hz of TICK_RATES)
        for (const net of NETWORK_NAMES) for (const m of SOLVER_IDS) runs.push(coreSpec(g, m, hz, net));
  }
  const crowdSpec = (n: number, m: SolverId, group: RunGroup, detail: number): RunSpec => ({
    runId: group === 's6' ? `s6_N${n}_${METHOD_SHORT[m]}` : `${group}_N${n}_${METHOD_SHORT[m]}`,
    group,
    scenario: 'S6',
    recordings: [],
    method: m,
    tickRateHz: 20,
    network: 'LAN',
    links: NETWORK_CONDITIONS.LAN.map((l) => ({ ...l })) as [LinkConfig, LinkConfig],
    doorOmegaDeg: 180,
    blockingMode: 'PUSH_PLAYER',
    cooldownMs: 150,
    cornerRadius: DEFAULT_DOOR_CONFIG.cornerRadius,
    crowdN: n,
    variant: detail === 1 ? 'nominal' : 'mesh5k',
    meshDetailScale: detail,
  });
  if (groups.includes('s6')) {
    for (const n of S6_SIZES) for (const m of SOLVER_IDS) runs.push(crowdSpec(n, m, 's6', 1));
  }
  if (groups.includes('s6_mesh5k')) {
    for (const n of S6_SIZES) runs.push(crowdSpec(n, 'DCD_MESH_BVH', 's6_mesh5k', MESH_5K_DETAIL_SCALE));
  }
  if (groups.includes('variant')) {
    for (const v of getScenario('S1_door_slam').variants)
      for (const m of SOLVER_IDS) runs.push(nominalSpec('S1_door_slam', m, 'variant', v.label, v.overrides as Partial<RunSpec>));
    const race0 = getScenario('S3_simultaneous_interaction').variants.find((v) => v.overrides.cooldownMs === 0)!;
    for (const m of SOLVER_IDS)
      runs.push(nominalSpec('S3_simultaneous_interaction', m, 'variant', race0.label, race0.overrides as Partial<RunSpec>));
  }
  if (groups.includes('ablation_rho')) {
    for (const rho of RHO_VALUES)
      for (const m of SOLVER_IDS)
        runs.push(nominalSpec('S4_handle_corner_grazing', m, 'ablation_rho', `rho${rho}`, { cornerRadius: rho }));
  }
  if (groups.includes('rq1_stress')) {
    // RQ1 "extreme" condition: 360 deg/s door (36 deg per tick at 10 Hz) slamming into a standing player.
    for (const hz of TICK_RATES)
      for (const m of SOLVER_IDS) {
        const spec = nominalSpec('S1_door_slam', m, 'rq1_stress', `omega360_${hz}Hz`, {
          doorOmegaDeg: 360,
          blockingMode: 'PUSH_PLAYER',
          tickRateHz: hz,
        });
        runs.push(spec);
      }
  }
  return runs;
}

// ---------------------------------------------------------------------------
// Timing & memory (machine dependent)
// ---------------------------------------------------------------------------

export interface CapturedCall {
  input: SolverInput3D;
  collided: boolean;
}

/** Wraps solver.solve to keep a deep copy of every input (for the K-repeat timing pass). */
export function captureSolverCalls(solver: ICollisionSolver3D, sink: CapturedCall[]): void {
  const original = solver.solve.bind(solver);
  (solver as { solve: (i: SolverInput3D) => CollisionResult3D }).solve = (input) => {
    const res = original(input);
    sink.push({ input: structuredClone(input), collided: res.collided });
    return res;
  };
}

function pickEvenly<T>(arr: readonly T[], n: number): T[] {
  if (n <= 0 || arr.length === 0) return [];
  if (arr.length <= n) return [...arr];
  return Array.from({ length: n }, (_, i) => arr[Math.floor(((i + 0.5) * arr.length) / n)]);
}

function weightedPercentile(values: { v: number; w: number }[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a.v - b.v);
  const total = sorted.reduce((s, x) => s + x.w, 0);
  let acc = 0;
  for (const x of sorted) {
    acc += x.w;
    if (acc >= q * total - 1e-12) return x.v;
  }
  return sorted[sorted.length - 1].v;
}

export interface SolveTiming {
  solve_calls: number;
  solve_calls_per_tick: number;
  solve_time_mean_us: number;
  solve_time_p95_us: number;
  solve_time_p99_us: number;
  solve_time_per_tick_us: number;
  solve_contact_time_mean_us: number;
  alloc_bytes_per_call: number;
  alloc_bytes_per_tick: number;
  timing_samples: number;
  timing_repeats: number;
}

const ALLOC_REPS = 16;

/**
 * Re-times captured solve() inputs on a fresh solver: each sampled call runs K
 * times between two process.hrtime.bigint() reads (sub-microsecond precision).
 * Samples are stratified (half contact calls, half free calls) and re-weighted
 * by the real contact / free proportions so mean and percentiles reflect the
 * run, while the rare expensive contact calls are always measured.
 */
export function timeSolverCalls(
  method: SolverId,
  geometry: DoorGeometryConfig,
  calls: readonly CapturedCall[],
  serverTicks: number,
  opts: TimingOptions
): SolveTiming {
  const empty: SolveTiming = {
    solve_calls: 0,
    solve_calls_per_tick: 0,
    solve_time_mean_us: 0,
    solve_time_p95_us: 0,
    solve_time_p99_us: 0,
    solve_time_per_tick_us: 0,
    solve_contact_time_mean_us: 0,
    alloc_bytes_per_call: 0,
    alloc_bytes_per_tick: 0,
    timing_samples: 0,
    timing_repeats: opts.repeats,
  };
  if (calls.length === 0) return empty;
  const solver = createSolver(method, geometry);
  const contact = calls.filter((c) => c.collided);
  const free = calls.filter((c) => !c.collided);
  const half = Math.ceil(opts.samples / 2);
  let pc = pickEvenly(contact, Math.min(contact.length, half));
  let pf = pickEvenly(free, Math.min(free.length, opts.samples - pc.length));
  if (pc.length + pf.length < opts.samples) pc = pickEvenly(contact, Math.min(contact.length, opts.samples - pf.length));
  if (pc.length + pf.length < opts.samples) pf = pickEvenly(free, Math.min(free.length, opts.samples - pc.length));

  const all = [...pc, ...pf];
  for (let i = 0; i < opts.warmup; i++) solver.solve(all[i % all.length].input);

  const timeOne = (c: CapturedCall): number => {
    const t0 = hrtime.bigint();
    for (let k = 0; k < opts.repeats; k++) solver.solve(c.input);
    return Number(hrtime.bigint() - t0) / opts.repeats / 1000;
  };
  const tc = pc.map(timeOne);
  const tf = pf.map(timeOne);

  const allocs: number[] = [];
  for (const c of all) {
    const h0 = memoryUsage().heapUsed;
    for (let k = 0; k < ALLOC_REPS; k++) solver.solve(c.input);
    const d = memoryUsage().heapUsed - h0;
    if (d >= 0) allocs.push(d / ALLOC_REPS); // a negative delta means a GC ran: discard
  }

  const wC = contact.length / calls.length / Math.max(1, tc.length);
  const wF = free.length / calls.length / Math.max(1, tf.length);
  const weighted = [...tc.map((v) => ({ v, w: wC })), ...tf.map((v) => ({ v, w: wF }))];
  const meanC = tc.length ? tc.reduce((a, b) => a + b, 0) / tc.length : 0;
  const meanF = tf.length ? tf.reduce((a, b) => a + b, 0) / tf.length : 0;
  const meanUs = (contact.length * meanC + free.length * meanF) / calls.length;
  const perTick = serverTicks > 0 ? calls.length / serverTicks : 0;
  const allocPerCall = allocs.length ? allocs.reduce((a, b) => a + b, 0) / allocs.length : 0;
  return {
    solve_calls: calls.length,
    solve_calls_per_tick: perTick,
    solve_time_mean_us: meanUs,
    solve_time_p95_us: weightedPercentile(weighted, 0.95),
    solve_time_p99_us: weightedPercentile(weighted, 0.99),
    solve_time_per_tick_us: meanUs * perTick,
    solve_contact_time_mean_us: meanC,
    alloc_bytes_per_call: allocPerCall,
    alloc_bytes_per_tick: allocPerCall * perTick,
    timing_samples: all.length,
    timing_repeats: opts.repeats,
  };
}

type GcFn = () => void;
const gcFn = (): GcFn | null => (globalThis as { gc?: GcFn }).gc ?? null;

export function hasExposedGc(): boolean {
  return gcFn() !== null;
}

function settledHeap(): number {
  const gc = gcFn();
  if (gc) {
    gc();
    gc();
  }
  return memoryUsage().heapUsed;
}

const footprintCache = new Map<string, { heap: number; structural: number; triangles: number }>();

/**
 * Per-instance memory of a solver: retained heap measured with --expose-gc
 * (8 instances, before/after forced GC), plus the structural estimate of its
 * acceleration data (M1: triangles + SAH-BVH nodes; M2-M4 are analytic SDFs
 * with no per-door acceleration structure).
 */
export function solverFootprint(
  method: SolverId,
  geometry: DoorGeometryConfig,
  meshDetailScale = 1
): { heap: number; structural: number; triangles: number } {
  const key = `${method}:${geometry.cornerRadius}:${meshDetailScale}`;
  const hit = footprintCache.get(key);
  if (hit) return hit;
  const probe = createSolver(method, geometry, { meshDetailScale }) as ICollisionSolver3D & {
    estimateMemoryBytes?: () => number;
    getTriangleCount?: () => number;
  };
  const structural = probe.estimateMemoryBytes?.() ?? 0;
  const triangles = probe.getTriangleCount?.() ?? 0;
  let heap = structural;
  if (hasExposedGc()) {
    const n = 8;
    const h0 = settledHeap();
    const keep = Array.from({ length: n }, () => createSolver(method, geometry, { meshDetailScale }));
    const h1 = settledHeap();
    heap = Math.max(0, (h1 - h0) / n);
    if (keep.length !== n) throw new Error('unreachable');
  }
  const out = { heap, structural, triangles };
  footprintCache.set(key, out);
  return out;
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

export interface RunResult {
  spec: RunSpec;
  metrics: RunMetrics;
  timing: SolveTiming;
  extra: Record<string, number>;
  tickRows: (TickLogRow & { recording: string })[];
  wallMs: number;
}

export interface RunOptions {
  timing: TimingOptions;
  logTicks: boolean;
}

function runRecording(rec: InputRecording, spec: RunSpec, geometry: DoorGeometryConfig, logTicks: boolean, calls: CapturedCall[]) {
  // Core matrix cells override only tick + network: omega / blocking / cooldown stay at each
  // recording's own nominal value (S5 pools S5a/b/c, and S5b keeps its 360 deg/s like S2).
  const scenarioSettings =
    spec.group === 'core'
      ? {}
      : { blockingMode: spec.blockingMode, doorOmegaDeg: spec.doorOmegaDeg, cooldownMs: spec.cooldownMs };
  const config = simConfigFromRecording(rec, {
    solverId: spec.method,
    tickRateHz: spec.tickRateHz,
    links: spec.links,
    doorGeometry: geometry,
    ...scenarioSettings,
  });
  const sim = new SimEngine(config);
  captureSolverCalls(sim.server.solver, calls);
  const collector = new MetricsCollector(sim, { doorGeometry: geometry, logTicks });
  const src = new ReplayInputSource(rec);
  for (let f = 0; f < src.length; f++) {
    const inputs = src.inputsAt(f);
    collector.beforeStep();
    const r = sim.step(inputs);
    collector.afterStep(inputs, r);
  }
  return { samples: collector.finish(), tickLog: collector.tickLog };
}

function runReplaySpec(spec: RunSpec, opts: RunOptions): RunResult {
  const t0 = performance.now();
  const geometry = geometryWithRho(spec.cornerRadius);
  const calls: CapturedCall[] = [];
  const parts: MetricSamples[] = [];
  const tickRows: RunResult['tickRows'] = [];
  for (const id of spec.recordings) {
    const res = runRecording(generateScenario(id), spec, geometry, opts.logTicks, calls);
    parts.push(res.samples);
    for (const row of res.tickLog) tickRows.push({ recording: id, ...row });
  }
  const samples = mergeSamples(parts);
  const metrics = summarizeSamples(samples);
  const timing = timeSolverCalls(spec.method, geometry, calls, samples.serverTicks, opts.timing);
  const fp = solverFootprint(spec.method, geometry);
  return {
    spec,
    metrics,
    timing,
    extra: {
      memory_footprint_bytes: fp.heap,
      memory_structural_bytes: fp.structural,
      mesh_triangles: fp.triangles,
      tick_wall_mean_us: 0,
      tick_wall_p95_us: 0,
    },
    tickRows,
    wallMs: performance.now() - t0,
  };
}

/** S6: N independent door cells, single-shot hrtime per solve() and per server tick. */
function runCrowdSpec(spec: RunSpec, opts: RunOptions): RunResult {
  const t0 = performance.now();
  const geometry = geometryWithRho(spec.cornerRadius);
  const sc = createCrowdScenario(spec.crowdN);

  const h0 = settledHeap();
  const sim = new CrowdSimEngine({
    tickRateHz: spec.tickRateHz,
    solverId: spec.method,
    blockingMode: spec.blockingMode,
    agents: sc.agents,
    initialDoorAngles: sc.initialDoorAngles,
    door: { omega: (spec.doorOmegaDeg * Math.PI) / 180, cooldownMs: spec.cooldownMs },
    doorGeometry: geometry,
    meshDetailScale: spec.meshDetailScale,
  });
  const memoryBytes = Math.max(0, settledHeap() - h0);

  let tickSolveNs = 0n;
  let callCount = 0;
  let contactCount = 0;
  for (const cell of sim.cells) {
    const solver = cell.solver;
    const original = solver.solve.bind(solver);
    (solver as { solve: (i: SolverInput3D) => CollisionResult3D }).solve = (input) => {
      const a = hrtime.bigint();
      const r = original(input);
      tickSolveNs += hrtime.bigint() - a;
      callCount++;
      if (r.collided) contactCount++;
      return r;
    };
  }

  const solvePerTickUs: number[] = [];
  const wallPerTickUs: number[] = [];
  const allocPerTick: number[] = [];
  const samples = emptySamples();
  const prev = sim.cells.map((c) => ({ pos: { ...c.players[0].pos }, angle: c.door.angle }));
  let heapBefore = memoryUsage().heapUsed;
  for (let f = 0; f < sc.frames; f++) {
    const inputs = sc.inputsAt(f);
    const a = hrtime.bigint();
    const ticked = sim.step(inputs);
    const wall = Number(hrtime.bigint() - a) / 1000;
    samples.frames++;
    if (!ticked) continue;
    const heapAfter = memoryUsage().heapUsed;
    if (heapAfter >= heapBefore) allocPerTick.push(heapAfter - heapBefore);
    solvePerTickUs.push(Number(tickSolveNs) / 1000);
    wallPerTickUs.push(wall);
    tickSolveNs = 0n;
    samples.serverTicks++;
    // Ground truth (outside the timed region)
    sim.cells.forEach((cell, i) => {
      const p = cell.players[0];
      const tc = detectTunneling(prev[i].pos, prev[i].angle, p.pos, cell.door.angle, geometry);
      if (tc.attempt) samples.doorAttempts++;
      if (tc.tunneled) samples.tunnelingEvents++;
      const pen = Math.max(0, -playerDoorClearance(p, cell.door.angle, geometry));
      if (pen > 0) samples.penetrations.push(pen);
      samples.solverContacts += cell.lastEvents?.doorContacts.filter((c) => c?.collided).length ?? 0;
      prev[i] = { pos: { ...p.pos }, angle: cell.door.angle };
    });
    heapBefore = memoryUsage().heapUsed;
  }

  const sorted = (v: number[]) => [...v].sort((x, y) => x - y);
  const avg = (v: number[]) => (v.length ? v.reduce((s, x) => s + x, 0) / v.length : 0);
  const solveSorted = sorted(solvePerTickUs);
  const totalSolveUs = solvePerTickUs.reduce((s, x) => s + x, 0);
  const timing: SolveTiming = {
    solve_calls: callCount,
    solve_calls_per_tick: samples.serverTicks ? callCount / samples.serverTicks : 0,
    solve_time_mean_us: callCount ? totalSolveUs / callCount : 0,
    solve_time_p95_us: percentile(solveSorted, 0.95),
    solve_time_p99_us: percentile(solveSorted, 0.99),
    solve_time_per_tick_us: avg(solvePerTickUs),
    solve_contact_time_mean_us: 0,
    alloc_bytes_per_call: 0,
    alloc_bytes_per_tick: avg(allocPerTick),
    timing_samples: solvePerTickUs.length,
    timing_repeats: 1,
  };
  return {
    spec,
    metrics: summarizeSamples(samples),
    timing,
    extra: {
      memory_footprint_bytes: memoryBytes,
      memory_structural_bytes: solverFootprint(spec.method, geometry, spec.meshDetailScale).structural * spec.crowdN,
      mesh_triangles: solverFootprint(spec.method, geometry, spec.meshDetailScale).triangles,
      tick_wall_mean_us: avg(wallPerTickUs),
      tick_wall_p95_us: percentile(sorted(wallPerTickUs), 0.95),
      crowd_contact_calls: contactCount,
    },
    tickRows: [],
    wallMs: performance.now() - t0,
  };
}

export function executeRun(spec: RunSpec, opts: RunOptions): RunResult {
  return spec.crowdN > 0 ? runCrowdSpec(spec, opts) : runReplaySpec(spec, opts);
}

// ---------------------------------------------------------------------------
// CSV rows
// ---------------------------------------------------------------------------

export const SUMMARY_KEY_COLUMNS = [
  'run_id',
  'group',
  'scenario',
  'variant',
  'method',
  'method_short',
  'tick_hz',
  'network',
  'p1_rtt_ms',
  'p1_jitter_ms',
  'p2_rtt_ms',
  'p2_jitter_ms',
  'omega_deg',
  'blocking_mode',
  'cooldown_ms',
  'corner_radius_m',
  'crowd_n',
  'mesh_detail_scale',
  'prng_seed',
] as const;

export function summaryRow(r: RunResult, prngSeed: number): CsvRow {
  const s = r.spec;
  return {
    run_id: s.runId,
    group: s.group,
    scenario: s.scenario,
    variant: s.variant,
    method: s.method,
    method_short: METHOD_SHORT[s.method],
    tick_hz: s.tickRateHz,
    network: s.network,
    p1_rtt_ms: s.links[0].rttMs,
    p1_jitter_ms: s.links[0].jitterMs,
    p2_rtt_ms: s.links[1].rttMs,
    p2_jitter_ms: s.links[1].jitterMs,
    omega_deg: s.doorOmegaDeg,
    blocking_mode: s.blockingMode,
    cooldown_ms: s.cooldownMs,
    corner_radius_m: s.cornerRadius,
    crowd_n: s.crowdN,
    mesh_detail_scale: s.meshDetailScale,
    mesh_triangles: r.extra.mesh_triangles,
    prng_seed: prngSeed,
    ...r.metrics,
    ...r.timing,
    memory_footprint_bytes: r.extra.memory_footprint_bytes,
    memory_structural_bytes: r.extra.memory_structural_bytes,
    tick_wall_mean_us: r.extra.tick_wall_mean_us,
    tick_wall_p95_us: r.extra.tick_wall_p95_us,
    run_wall_ms: r.wallMs,
  };
}

export function tickLogRows(r: RunResult): CsvRow[] {
  const s = r.spec;
  return r.tickRows.map((t) => ({
    run_id: s.runId,
    group: s.group,
    scenario: s.scenario,
    method_short: METHOD_SHORT[s.method],
    tick_hz: s.tickRateHz,
    network: s.network,
    ...t,
  }));
}

/** Frames per recording (all synthetic takes are 8 s at 60 Hz). */
export const FRAMES_PER_RECORDING = 8 * INPUT_RATE_HZ;
