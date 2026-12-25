import type { Vec3 } from '../math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  evalCompositeDoorSdfWorld,
  worldToHingeLocal,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import { doorFaceFor, doorHandleWorld, reachDoorHandle } from '../animation/ikSolver';
import { computeFK, palmWorld, sampleLocomotionPose } from '../animation/fkAndSpline';
import { CHARACTER_BOUNDING_RADIUS, JOINT } from '../animation/skeleton';
import { proposeDoorAngle, type DoorStateName } from '../simulation/doorStateMachine';
import { playerCapsules, type PlayerInput, type PlayerState } from '../simulation/playerSim';
import { percentile, type FrameRecord, type SimEngine } from '../simulation/simEngine';
import { INPUT_RATE_HZ } from '../network/authoritativeServer';
import type { CapsuleCollider } from '../solvers/solverInterface';

/**
 * Phase 5 — Telemetry: deterministic metrics of Table 2 (Section 5.1).
 *
 * Everything here is measured against GROUND TRUTH that is independent of the
 * four solvers: the exact composite door SDF (Eq. 6-7) evaluated on the
 * authoritative server state, and an analytic tunneling detector that tests
 * the centre-of-mass motion segment against the door leaf in the rotating
 * hinge frame (Section 7.3 #6). Timing / memory metrics depend on the machine
 * and are measured by the headless Node runner (scripts/bench), not here, so
 * this module stays pure TypeScript and bit-for-bit deterministic.
 */

const RAD2DEG = 180 / Math.PI;

/** Root (centre of mass) distance from the hinge beyond which no bone can touch the door. */
const GT_GATE_DISTANCE = 2.6;
/** Clearance (m) under which a player counts as "in contact / rubbing" for velocity_jerk_rms. */
export const CONTACT_JERK_TOLERANCE = 0.02;
/** stuck_incidents thresholds (Table 2). */
export const STUCK_INPUT_THRESHOLD = 0.5;
export const STUCK_DISPLACEMENT_M = 0.02;
export const STUCK_WINDOW_FRAMES = Math.round(0.5 * INPUT_RATE_HZ);
/** "Around the door threshold": root within this distance of the doorway centre (0, 0). */
export const STUCK_NEAR_DOOR_M = 1.5;

// ---------------------------------------------------------------------------
// Ground-truth geometry (solver independent)
// ---------------------------------------------------------------------------

function lerp3(a: Vec3, b: Vec3, t: number): Vec3 {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t };
}

/**
 * Signed clearance of one capsule against the composite door:
 * min_{u in [0,1]} f_door(a + u (b - a)) - r. Negative = penetration depth.
 * Dense sampling (17 points) followed by golden-section refinement around the
 * best sample, so it does not depend on any solver's local optimiser.
 */
export function capsuleDoorClearance(c: CapsuleCollider, theta: number, config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG): number {
  const N = 16;
  const f = (u: number) => evalCompositeDoorSdfWorld(lerp3(c.a, c.b, u), theta, config);
  let bestU = 0;
  let best = Infinity;
  for (let i = 0; i <= N; i++) {
    const u = i / N;
    const v = f(u);
    if (v < best) {
      best = v;
      bestU = u;
    }
  }
  let lo = Math.max(0, bestU - 1 / N);
  let hi = Math.min(1, bestU + 1 / N);
  const g = 0.6180339887498949;
  let x1 = hi - g * (hi - lo);
  let x2 = lo + g * (hi - lo);
  let f1 = f(x1);
  let f2 = f(x2);
  for (let i = 0; i < 24; i++) {
    if (f1 < f2) {
      hi = x2;
      x2 = x1;
      f2 = f1;
      x1 = hi - g * (hi - lo);
      f1 = f(x1);
    } else {
      lo = x1;
      x1 = x2;
      f1 = f2;
      x2 = lo + g * (hi - lo);
      f2 = f(x2);
    }
  }
  return Math.min(best, f1, f2) - c.radius;
}

/** Signed clearance of a whole articulated character (min over its 10 bone capsules). */
export function playerDoorClearance(
  state: PlayerState,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): number {
  const h = config.hingePos;
  if (Math.hypot(state.pos.x - h.x, state.pos.z - h.z) > GT_GATE_DISTANCE) return Infinity;
  let min = Infinity;
  for (const c of playerCapsules(state)) min = Math.min(min, capsuleDoorClearance(c, theta, config));
  return min;
}

export interface TunnelingCheck {
  /** The COM segment came within the character bounding radius of the leaf (a door "attempt"). */
  attempt: boolean;
  /** The COM passed THROUGH the leaf (sign change in the rotating hinge frame, 0 <= x <= W). */
  tunneled: boolean;
}

function segmentPointDistance2D(px: number, pz: number, ax: number, az: number, bx: number, bz: number): number {
  const vx = bx - ax;
  const vz = bz - az;
  const len2 = vx * vx + vz * vz;
  const t = len2 > 1e-12 ? Math.min(1, Math.max(0, ((px - ax) * vx + (pz - az) * vz) / len2)) : 0;
  return Math.hypot(px - (ax + vx * t), pz - (az + vz * t));
}

/**
 * Independent tunneling detector (Table 2, Section 7.3 #6).
 *
 * In the hinge frame that rotates with the door (x along the leaf, z its
 * normal; at theta = 0 this is "Z changes sign with X in [-0.5, 0.5]"), the
 * centre of mass moves from local p0 (door at theta0) to local p1 (door at
 * theta1). If local z changes sign and the crossing point lies on the leaf
 * (0 <= x <= W) the body went through the door instead of around its free
 * end. This also catches the door sweeping through a stationary character.
 */
export function detectTunneling(
  com0: Vec3,
  theta0: number,
  com1: Vec3,
  theta1: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  boundingRadius = CHARACTER_BOUNDING_RADIUS
): TunnelingCheck {
  const a = worldToHingeLocal(com0, theta0, config);
  const b = worldToHingeLocal(com1, theta1, config);
  const W = config.width;
  let tunneled = false;
  const eps = 1e-9;
  if ((a.z > eps && b.z < -eps) || (a.z < -eps && b.z > eps)) {
    const t = a.z / (a.z - b.z);
    const x = a.x + (b.x - a.x) * t;
    tunneled = x >= 0 && x <= W;
  }
  const near =
    segmentPointDistance2D(a.x, a.z, 0, 0, W, 0) < boundingRadius ||
    segmentPointDistance2D(b.x, b.z, 0, 0, W, 0) < boundingRadius;
  return { attempt: near || tunneled, tunneled };
}

/**
 * Ideal HARD_BLOCK stop angle: the first angle in [theta0, theta1] at which the
 * ground-truth clearance of any player reaches 0 (null if the sweep is free).
 * 48-step scan followed by 30 bisection steps.
 */
export function firstContactAngle(
  players: readonly PlayerState[],
  theta0: number,
  theta1: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): number | null {
  const g = (th: number) => {
    let m = Infinity;
    for (const p of players) m = Math.min(m, playerDoorClearance(p, th, config));
    return m;
  };
  if (g(theta0) <= 0) return theta0;
  const STEPS = 48;
  let prev = theta0;
  for (let i = 1; i <= STEPS; i++) {
    const th = theta0 + ((theta1 - theta0) * i) / STEPS;
    if (g(th) <= 0) {
      let lo = prev;
      let hi = th;
      for (let k = 0; k < 30; k++) {
        const mid = 0.5 * (lo + hi);
        if (g(mid) <= 0) hi = mid;
        else lo = mid;
      }
      return hi;
    }
    prev = th;
  }
  return null;
}

/**
 * True when the door handle lies inside the arm's reach envelope (shoulder to
 * palm chain length) of either arm. The interaction radius is 1.80 m but an arm
 * is ~0.6 m long, so ik_reach_error_cm is only meaningful for reachable handles;
 * presses from farther away are counted separately (ik_unreachable).
 */
export function isHandleReachable(
  state: PlayerState,
  doorAngle: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): boolean {
  const pose = sampleLocomotionPose(state.animTime, state.speed);
  const fk = computeFK(pose, state.pos, state.yaw);
  const target = doorHandleWorld(doorAngle, doorFaceFor(state.pos, doorAngle, config), config);
  const d = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const sides = [
    [JOINT.SHOULDER_L, JOINT.ELBOW_L, JOINT.WRIST_L, 'left'],
    [JOINT.SHOULDER_R, JOINT.ELBOW_R, JOINT.WRIST_R, 'right'],
  ] as const;
  return sides.some(([sh, el, wr, side]) => {
    const P = fk.positions;
    const reach = d(P[sh], P[el]) + d(P[el], P[wr]) + d(P[wr], palmWorld(fk, side));
    return d(P[sh], target) <= reach;
  });
}

// ---------------------------------------------------------------------------
// Raw samples (mergeable, so S5 = S5a + S5b + S5c can be pooled)
// ---------------------------------------------------------------------------

export interface MetricSamples {
  frames: number;
  serverTicks: number;
  tunnelingEvents: number;
  doorAttempts: number;
  /** Max ground-truth penetration per (tick, player) in contact (m). */
  penetrations: number[];
  stuckIncidents: number;
  stuckFrames: number;
  blockingErrorsDeg: number[];
  correctionSpikesCm: number[];
  correctionSpikesP1Cm: number[];
  correctionSpikesP2Cm: number[];
  /** |v_t - v_{t-1}| / dt during contact (m/s^2). */
  contactAccels: number[];
  ikReachErrorsCm: number[];
  ikUnreachable: number;
  desyncPosCm: number[];
  /** Prediction vs END-of-tick server state (includes server-only door pushes). */
  desyncPostTickCm: number[];
  desyncPosP1Cm: number[];
  desyncPosP2Cm: number[];
  desyncAngleDeg: number[];
  solverContacts: number;
  acceptedInteractions: number;
}

export function emptySamples(): MetricSamples {
  return {
    frames: 0,
    serverTicks: 0,
    tunnelingEvents: 0,
    doorAttempts: 0,
    penetrations: [],
    stuckIncidents: 0,
    stuckFrames: 0,
    blockingErrorsDeg: [],
    correctionSpikesCm: [],
    correctionSpikesP1Cm: [],
    correctionSpikesP2Cm: [],
    contactAccels: [],
    ikReachErrorsCm: [],
    ikUnreachable: 0,
    desyncPosCm: [],
    desyncPostTickCm: [],
    desyncPosP1Cm: [],
    desyncPosP2Cm: [],
    desyncAngleDeg: [],
    solverContacts: 0,
    acceptedInteractions: 0,
  };
}

export function mergeSamples(list: readonly MetricSamples[]): MetricSamples {
  const out = emptySamples();
  for (const s of list) {
    for (const k of Object.keys(out) as (keyof MetricSamples)[]) {
      const v = s[k];
      if (Array.isArray(v)) (out[k] as number[]).push(...v);
      else (out[k] as number) += v as number;
    }
  }
  return out;
}

/** Final per-run metrics (Table 2). Every field is a finite number (CSV without NaN). */
export interface RunMetrics {
  frames: number;
  server_ticks: number;
  tunneling_events: number;
  door_attempts: number;
  /** % of door attempts in which the COM went through the leaf. */
  tunneling_rate: number;
  /** 1 if the run had at least one tunneling event (for "% of trials" plots). */
  tunneled: number;
  max_penetration_cm: number;
  mean_penetration_cm: number;
  contact_samples: number;
  stuck_incidents: number;
  stuck_time_s: number;
  /** Mean |ideal - actual| HARD_BLOCK stop angle (0 with blocking_events = 0). */
  angular_blocking_err_deg: number;
  angular_blocking_err_max_deg: number;
  blocking_events: number;
  max_correction_spike_cm: number;
  max_correction_spike_p1_cm: number;
  max_correction_spike_p2_cm: number;
  corrections: number;
  velocity_jerk_rms: number;
  jerk_samples: number;
  ik_reach_error_cm: number;
  ik_reach_error_max_cm: number;
  ik_samples: number;
  /** Accepted presses made from outside arm reach (excluded from ik_reach_error_cm). */
  ik_unreachable: number;
  desync_pos_mean_cm: number;
  desync_pos_p95_cm: number;
  desync_pos_p95_p1_cm: number;
  desync_pos_p95_p2_cm: number;
  desync_posttick_p95_cm: number;
  desync_angle_mean_deg: number;
  desync_angle_p95_deg: number;
  solver_contacts: number;
  accepted_interactions: number;
}

const mean = (a: readonly number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const max = (a: readonly number[]) => a.reduce((m, v) => (v > m ? v : m), 0);
const p95 = (a: readonly number[]) => percentile([...a].sort((x, y) => x - y), 0.95);

export function summarizeSamples(s: MetricSamples): RunMetrics {
  const pensCm = s.penetrations.map((p) => p * 100);
  return {
    frames: s.frames,
    server_ticks: s.serverTicks,
    tunneling_events: s.tunnelingEvents,
    door_attempts: s.doorAttempts,
    tunneling_rate: s.doorAttempts ? (100 * s.tunnelingEvents) / s.doorAttempts : 0,
    tunneled: s.tunnelingEvents > 0 ? 1 : 0,
    max_penetration_cm: max(pensCm),
    mean_penetration_cm: mean(pensCm),
    contact_samples: pensCm.length,
    stuck_incidents: s.stuckIncidents,
    stuck_time_s: s.stuckFrames / INPUT_RATE_HZ,
    angular_blocking_err_deg: mean(s.blockingErrorsDeg),
    angular_blocking_err_max_deg: max(s.blockingErrorsDeg),
    blocking_events: s.blockingErrorsDeg.length,
    max_correction_spike_cm: max(s.correctionSpikesCm),
    max_correction_spike_p1_cm: max(s.correctionSpikesP1Cm),
    max_correction_spike_p2_cm: max(s.correctionSpikesP2Cm),
    corrections: s.correctionSpikesCm.length,
    velocity_jerk_rms: s.contactAccels.length
      ? Math.sqrt(s.contactAccels.reduce((acc, v) => acc + v * v, 0) / s.contactAccels.length)
      : 0,
    jerk_samples: s.contactAccels.length,
    ik_reach_error_cm: mean(s.ikReachErrorsCm),
    ik_reach_error_max_cm: max(s.ikReachErrorsCm),
    ik_samples: s.ikReachErrorsCm.length,
    ik_unreachable: s.ikUnreachable,
    desync_pos_mean_cm: mean(s.desyncPosCm),
    desync_pos_p95_cm: p95(s.desyncPosCm),
    desync_pos_p95_p1_cm: p95(s.desyncPosP1Cm),
    desync_pos_p95_p2_cm: p95(s.desyncPosP2Cm),
    desync_posttick_p95_cm: p95(s.desyncPostTickCm),
    desync_angle_mean_deg: mean(s.desyncAngleDeg),
    desync_angle_p95_deg: p95(s.desyncAngleDeg),
    solver_contacts: s.solverContacts,
    accepted_interactions: s.acceptedInteractions,
  };
}

// ---------------------------------------------------------------------------
// Per-run collector attached to a SimEngine
// ---------------------------------------------------------------------------

/** One row of tick_log.csv (per authoritative server tick). */
export interface TickLogRow {
  tick: number;
  time_ms: number;
  door_angle_deg: number;
  door_state: DoorStateName;
  p1_x: number;
  p1_z: number;
  p2_x: number;
  p2_z: number;
  p1_pen_cm: number;
  p2_pen_cm: number;
  p1_clearance_cm: number;
  p2_clearance_cm: number;
  tunnel_events: number;
  solver_contacts: number;
  door_blocked: number;
  block_err_deg: number;
  p1_desync_cm: number;
  p2_desync_cm: number;
}

export interface MetricsCollectorOptions {
  doorGeometry?: DoorGeometryConfig;
  /** Keep one TickLogRow per server tick (default true). */
  logTicks?: boolean;
}

/** Large clearance written to the tick log when a player is far from the door. */
const FAR_CLEARANCE_CM = 999;

/**
 * Observes a SimEngine frame by frame. Usage:
 *   collector.beforeStep(); const rec = sim.step(inputs); collector.afterStep(inputs, rec);
 * then collector.finish() after the run (pulls desync / corrections from the clients).
 */
export class MetricsCollector {
  readonly samples = emptySamples();
  readonly tickLog: TickLogRow[] = [];
  private readonly sim: SimEngine;
  private readonly config: DoorGeometryConfig;
  private readonly logTicks: boolean;

  // pre-step snapshot
  private prePlayers: PlayerState[] = [];
  private preDoorAngle = 0;

  // per-player history
  private prevTickPos: (Vec3 | null)[];
  private prevTickVel: ({ x: number; z: number } | null)[];
  private prevTickContact: boolean[];
  private readonly posHistory: Vec3[][];
  private readonly pressedFrames: number[];
  private readonly stuckNow: boolean[];
  private finished = false;

  constructor(sim: SimEngine, options: MetricsCollectorOptions = {}) {
    this.sim = sim;
    this.config = options.doorGeometry ?? sim.config.doorGeometry ?? DEFAULT_DOOR_CONFIG;
    this.logTicks = options.logTicks ?? true;
    const n = sim.server.players.length;
    this.prevTickPos = new Array(n).fill(null);
    this.prevTickVel = new Array(n).fill(null);
    this.prevTickContact = new Array(n).fill(false);
    this.posHistory = Array.from({ length: n }, () => []);
    this.pressedFrames = new Array(n).fill(0);
    this.stuckNow = new Array(n).fill(false);
  }

  beforeStep(): void {
    this.prePlayers = this.sim.server.players.map((p) => ({ ...p, pos: { ...p.pos } }));
    this.preDoorAngle = this.sim.server.door.angle;
  }

  afterStep(inputs: readonly PlayerInput[], rec: FrameRecord): void {
    const s = this.samples;
    const srv = this.sim.server;
    s.frames++;

    // Door angle desync, every frame, per client (deg)
    for (const c of this.sim.clients) {
      s.desyncAngleDeg.push(Math.abs(c.doorView.angle - srv.door.angle) * RAD2DEG);
    }

    // stuck_incidents: |u| > 0.5 sustained for >= 0.5 s with < 2 cm displacement near the doorway
    srv.players.forEach((p, i) => {
      const hist = this.posHistory[i];
      hist.push({ ...p.pos });
      if (hist.length > STUCK_WINDOW_FRAMES + 1) hist.shift();
      const u = Math.hypot(inputs[i]?.moveX ?? 0, inputs[i]?.moveZ ?? 0);
      const near = Math.hypot(p.pos.x, p.pos.z) < STUCK_NEAR_DOOR_M;
      this.pressedFrames[i] = u > STUCK_INPUT_THRESHOLD && near ? this.pressedFrames[i] + 1 : 0;
      let stuck = false;
      if (this.pressedFrames[i] > STUCK_WINDOW_FRAMES && hist.length === STUCK_WINDOW_FRAMES + 1) {
        const a = hist[0];
        stuck = Math.hypot(p.pos.x - a.x, p.pos.z - a.z) < STUCK_DISPLACEMENT_M;
      }
      if (stuck) {
        s.stuckFrames++;
        if (!this.stuckNow[i]) s.stuckIncidents++;
      }
      this.stuckNow[i] = stuck;
    });

    if (rec.serverTicked) this.onServerTick();
  }

  private onServerTick(): void {
    const s = this.samples;
    const srv = this.sim.server;
    const ev = srv.lastEvents;
    const theta0 = this.preDoorAngle;
    const theta1 = srv.door.angle;
    const dt = srv.dtServer;
    s.serverTicks++;

    let tunnelEvents = 0;
    const pens: number[] = [];
    const clears: number[] = [];
    srv.players.forEach((p, i) => {
      // Tunneling (COM segment vs rotating leaf)
      const pre = this.prePlayers[i];
      const tc = detectTunneling(pre.pos, theta0, p.pos, theta1, this.config);
      if (tc.attempt) s.doorAttempts++;
      if (tc.tunneled) {
        s.tunnelingEvents++;
        tunnelEvents++;
      }

      // Ground-truth penetration after resolution
      const clearance = playerDoorClearance(p, theta1, this.config);
      clears.push(clearance);
      const pen = Math.max(0, -clearance);
      pens.push(pen);
      if (pen > 0) s.penetrations.push(pen);

      // velocity_jerk_rms during contact / rubbing
      const contact = clearance <= CONTACT_JERK_TOLERANCE;
      const prevPos = this.prevTickPos[i];
      if (prevPos) {
        const v = { x: (p.pos.x - prevPos.x) / dt, z: (p.pos.z - prevPos.z) / dt };
        const pv = this.prevTickVel[i];
        if (pv && (contact || this.prevTickContact[i])) {
          s.contactAccels.push(Math.hypot(v.x - pv.x, v.z - pv.z) / dt);
        }
        this.prevTickVel[i] = v;
      }
      this.prevTickPos[i] = { ...p.pos };
      this.prevTickContact[i] = contact;
    });

    // Solver-reported contacts during the server door sweep
    const contacts = ev ? ev.doorContacts.filter((c) => c?.collided).length : 0;
    s.solverContacts += contacts;

    // angular_blocking_err (HARD_BLOCK only)
    let blocked = 0;
    let blockErr = 0;
    if (srv.blockingMode === 'HARD_BLOCK' && ev) {
      const proposed = proposeDoorAngle({ ...srv.door, angle: theta0 }, dt, srv.doorParams);
      if (Math.abs(proposed - theta0) > 1e-12) {
        // Players as the sweep saw them (before the residual de-penetration push)
        const swept = srv.players.map((p, i) => ({
          ...p,
          pos: { x: p.pos.x - ev.doorPush[i].x, y: 0, z: p.pos.z - ev.doorPush[i].z },
        }));
        const ideal = firstContactAngle(swept, theta0, proposed, this.config);
        const isBlocked = Math.abs(theta1 - proposed) > 1e-9;
        if (isBlocked || ideal !== null) {
          blockErr = Math.abs(theta1 - (ideal ?? proposed)) * RAD2DEG;
          s.blockingErrorsDeg.push(blockErr);
          blocked = isBlocked ? 1 : 0;
        }
      }
    }

    // ik_reach_error_cm at every accepted interaction
    if (ev) {
      for (const acc of ev.acceptedInteractions) {
        s.acceptedInteractions++;
        const p = srv.ackStates[acc.clientId] ?? srv.players[acc.clientId];
        if (!isHandleReachable(p, srv.door.angle, this.config)) {
          s.ikUnreachable++;
          continue;
        }
        const pose = sampleLocomotionPose(p.animTime, p.speed);
        const r = reachDoorHandle(pose, p.pos, p.yaw, srv.door.angle, this.config);
        s.ikReachErrorsCm.push(r.reachErrorCm);
      }
    }

    if (this.logTicks) {
      const desync = this.sim.clients.map((c) => c.desync[c.desync.length - 1]?.errorCm ?? 0);
      const cm = (v: number) => (Number.isFinite(v) ? v * 100 : FAR_CLEARANCE_CM);
      this.tickLog.push({
        tick: srv.tick - 1,
        time_ms: this.sim.timeMs,
        door_angle_deg: theta1 * RAD2DEG,
        door_state: srv.door.state,
        p1_x: srv.players[0].pos.x,
        p1_z: srv.players[0].pos.z,
        p2_x: srv.players[1]?.pos.x ?? 0,
        p2_z: srv.players[1]?.pos.z ?? 0,
        p1_pen_cm: pens[0] * 100,
        p2_pen_cm: (pens[1] ?? 0) * 100,
        p1_clearance_cm: cm(clears[0]),
        p2_clearance_cm: cm(clears[1] ?? Infinity),
        tunnel_events: tunnelEvents,
        solver_contacts: contacts,
        door_blocked: blocked,
        block_err_deg: blockErr,
        p1_desync_cm: desync[0] ?? 0,
        p2_desync_cm: desync[1] ?? 0,
      });
    }
  }

  /** Pulls the client-side desync / correction logs (call once, after the last step). */
  finish(): MetricSamples {
    if (!this.finished) {
      const s = this.samples;
      this.sim.clients.forEach((c, i) => {
        for (const d of c.desync) {
          s.desyncPosCm.push(d.errorCm);
          s.desyncPostTickCm.push(d.postTickErrorCm);
          (i === 0 ? s.desyncPosP1Cm : s.desyncPosP2Cm).push(d.errorCm);
        }
        for (const corr of c.corrections) {
          s.correctionSpikesCm.push(corr.spikeCm);
          (i === 0 ? s.correctionSpikesP1Cm : s.correctionSpikesP2Cm).push(corr.spikeCm);
        }
      });
      this.finished = true;
    }
    return this.samples;
  }
}
