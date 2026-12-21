import { type Vec3, vec3, add, clamp } from '../math/vec3';
import { DEFAULT_DOOR_CONFIG, type DoorGeometryConfig } from '../geometry/compositeDoorSdf';
import { characterCapsules } from '../animation/fkAndSpline';
import type {
  BlockingMode,
  CapsuleCollider,
  CollisionResult3D,
  ICollisionSolver3D,
} from '../solvers/solverInterface';

/**
 * Deterministic player movement step shared by the authoritative server and
 * the client predictors. Both sides MUST call exactly this function with the
 * same inputs so that prediction and authority agree bit-for-bit whenever
 * they see the same door angle.
 */

export const WALK_SPEED = 3.0;     // m/s (Table 1)
export const SPRINT_SPEED = 6.0;   // m/s
export const STICK_DEADZONE = 0.15;
export const ARENA_HALF_EXTENT = 5.0;
export const WALL_HALF_THICKNESS = 0.1;  // wall at Z = 0, 0.20 m thick
export const DOOR_GAP_HALF_WIDTH = 0.5;  // opening X in [-0.5, 0.5]
/** Root collision radius against walls / arena bounds (torso capsule radius). */
export const BODY_RADIUS = 0.28;
const WALL_ITERATIONS = 4;
/** Hinge distance beyond which no bone can touch the door (door reach + body reach). */
const DOOR_GATE_DISTANCE = 2.2;

export interface PlayerInput {
  moveX: number;
  moveZ: number;
  sprint: boolean;
  interact: boolean;
}

export const NEUTRAL_INPUT: Readonly<PlayerInput> = Object.freeze({
  moveX: 0,
  moveZ: 0,
  sprint: false,
  interact: false,
});

export interface PlayerState {
  pos: Vec3;        // ground-level root position (y = 0)
  yaw: number;      // facing, Ry(yaw); yaw = 0 faces +Z
  speed: number;    // commanded ground speed (drives the clip choice)
  animTime: number; // locomotion clock (s)
}

export function createPlayerState(x: number, z: number, yaw = 0): PlayerState {
  return { pos: vec3(x, 0, z), yaw, speed: 0, animTime: 0 };
}

export function clonePlayerState(s: PlayerState): PlayerState {
  return { pos: { ...s.pos }, yaw: s.yaw, speed: s.speed, animTime: s.animTime };
}

/** Radial deadzone 0.15 with rescaling so output magnitude spans [0, 1]. */
export function applyDeadzone(x: number, z: number, deadzone = STICK_DEADZONE): { x: number; z: number; mag: number } {
  const m = Math.hypot(x, z);
  if (m <= deadzone) return { x: 0, z: 0, mag: 0 };
  const scaled = Math.min(1, (m - deadzone) / (1 - deadzone));
  return { x: (x / m) * scaled, z: (z / m) * scaled, mag: scaled };
}

export function playerCapsules(s: PlayerState): CapsuleCollider[] {
  return characterCapsules(s.pos, s.yaw, s.animTime, s.speed);
}

export interface WallBox {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export const WALLS: readonly WallBox[] = Object.freeze([
  { minX: -ARENA_HALF_EXTENT, maxX: -DOOR_GAP_HALF_WIDTH, minZ: -WALL_HALF_THICKNESS, maxZ: WALL_HALF_THICKNESS },
  { minX: DOOR_GAP_HALF_WIDTH, maxX: ARENA_HALF_EXTENT, minZ: -WALL_HALF_THICKNESS, maxZ: WALL_HALF_THICKNESS },
]);

/** Pushes a vertical body cylinder out of the walls and keeps it inside the arena. */
export function resolveStaticWorld(pos: Vec3, radius = BODY_RADIUS): Vec3 {
  let x = pos.x;
  let z = pos.z;
  for (let it = 0; it < WALL_ITERATIONS; it++) {
    let moved = false;
    for (const w of WALLS) {
      const qx = clamp(x, w.minX, w.maxX);
      const qz = clamp(z, w.minZ, w.maxZ);
      const dx = x - qx;
      const dz = z - qz;
      const d = Math.hypot(dx, dz);
      if (d >= radius) continue;
      moved = true;
      if (d > 1e-12) {
        x = qx + (dx / d) * radius;
        z = qz + (dz / d) * radius;
      } else {
        // Centre inside the box: exit through the nearest face
        const exits = [
          { d: x - w.minX, x: w.minX - radius, z },
          { d: w.maxX - x, x: w.maxX + radius, z },
          { d: z - w.minZ, x, z: w.minZ - radius },
          { d: w.maxZ - z, x, z: w.maxZ + radius },
        ];
        let best = exits[0];
        for (const e of exits) if (e.d < best.d) best = e;
        x = best.x;
        z = best.z;
      }
    }
    x = clamp(x, -ARENA_HALF_EXTENT + radius, ARENA_HALF_EXTENT - radius);
    z = clamp(z, -ARENA_HALF_EXTENT + radius, ARENA_HALF_EXTENT - radius);
    if (!moved) break;
  }
  return vec3(x, 0, z);
}

function nearDoor(a: Vec3, b: Vec3, config: DoorGeometryConfig): boolean {
  const hx = config.hingePos.x;
  const hz = config.hingePos.z;
  const da = Math.hypot(a.x - hx, a.z - hz);
  const db = Math.hypot(b.x - hx, b.z - hz);
  return Math.min(da, db) - Math.hypot(b.x - a.x, b.z - a.z) <= DOOR_GATE_DISTANCE;
}

export interface StepContext {
  solver: ICollisionSolver3D;
  doorAngle: number;          // door is static while inputs are processed
  blockingMode: BlockingMode;
  dt: number;                 // input sample period (1/60 s)
  doorConfig?: DoorGeometryConfig;
}

export interface StepResult {
  state: PlayerState;
  collision: CollisionResult3D | null;
}

/**
 * One 60 Hz input step: deadzone -> facing -> integrate -> resolve against the
 * (static) door with the pluggable M1-M4 solver -> walls / arena.
 */
export function stepPlayer(prev: PlayerState, input: PlayerInput, ctx: StepContext): StepResult {
  const config = ctx.doorConfig ?? DEFAULT_DOOR_CONFIG;
  const stick = applyDeadzone(input.moveX, input.moveZ);
  const maxSpeed = input.sprint ? SPRINT_SPEED : WALK_SPEED;
  const speed = stick.mag * maxSpeed;
  const yaw = stick.mag > 0 ? Math.atan2(stick.x, stick.z) : prev.yaw;

  const moved = add(prev.pos, vec3(stick.x * maxSpeed * ctx.dt, 0, stick.z * maxSpeed * ctx.dt));
  let next: PlayerState = { pos: moved, yaw, speed, animTime: prev.animTime + ctx.dt };

  let collision: CollisionResult3D | null = null;
  if (nearDoor(prev.pos, next.pos, config)) {
    collision = ctx.solver.solve({
      dt: ctx.dt,
      prevCapsules: playerCapsules(prev),
      currCapsules: playerCapsules(next),
      prevDoorAngle: ctx.doorAngle,
      currDoorAngle: ctx.doorAngle,
      doorAngularVel: 0,
      blockingMode: ctx.blockingMode,
    });
    if (collision.collided) {
      const d = collision.resolvedRootDelta;
      next = { ...next, pos: add(next.pos, vec3(d.x, 0, d.z)) };
    }
  }

  next = { ...next, pos: resolveStaticWorld(next.pos) };
  return { state: next, collision };
}

export interface DoorSweepResult {
  rootDelta: Vec3;
  doorAngle: number;
  collision: CollisionResult3D | null;
}

/**
 * Server-only: the door sweeps from prevAngle to proposedAngle around a
 * stationary player. PUSH_PLAYER keeps rotating and pushes the character along
 * the resolution vector; HARD_BLOCK stops the door at the solver's contact
 * angle and only removes the residual overlap at that angle.
 */
export function sweepDoorAgainstPlayer(
  player: PlayerState,
  prevAngle: number,
  proposedAngle: number,
  dt: number,
  solver: ICollisionSolver3D,
  mode: BlockingMode,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): DoorSweepResult {
  if (!nearDoor(player.pos, player.pos, config)) {
    return { rootDelta: vec3(), doorAngle: proposedAngle, collision: null };
  }
  const caps = playerCapsules(player);
  const res = solver.solve({
    dt,
    prevCapsules: caps,
    currCapsules: caps,
    prevDoorAngle: prevAngle,
    currDoorAngle: proposedAngle,
    doorAngularVel: dt > 0 ? (proposedAngle - prevAngle) / dt : 0,
    blockingMode: mode,
  });
  if (!res.collided) return { rootDelta: vec3(), doorAngle: proposedAngle, collision: res };

  if (mode === 'PUSH_PLAYER') {
    const d = res.resolvedRootDelta;
    return { rootDelta: vec3(d.x, 0, d.z), doorAngle: proposedAngle, collision: res };
  }

  // HARD_BLOCK: freeze at the contact angle, then depenetrate against the static door there.
  const stopAngle = res.resolvedDoorAngle;
  const residual = solver.solve({
    dt,
    prevCapsules: caps,
    currCapsules: caps,
    prevDoorAngle: stopAngle,
    currDoorAngle: stopAngle,
    doorAngularVel: 0,
    blockingMode: mode,
  });
  const d = residual.collided ? residual.resolvedRootDelta : vec3();
  return { rootDelta: vec3(d.x, 0, d.z), doorAngle: stopAngle, collision: res };
}

/** Root displacement helper used by telemetry (cm). */
export function rootDistanceCm(a: PlayerState, b: PlayerState): number {
  return Math.hypot(a.pos.x - b.pos.x, a.pos.z - b.pos.z) * 100;
}
