import { type Vec3, add } from '../math/vec3';
import {
  type Mat3,
  mat3Mul,
  mat3MulVec,
  mat3RotationY,
  rodrigues,
} from '../math/mat3';
import type { CapsuleCollider } from '../solvers/solverInterface';
import {
  type ArmSide,
  type Pose,
  type Skeleton,
  HUMANOID,
  JOINT,
  PALM_OFFSET,
  createRestPose,
  setDof,
} from './skeleton';

// ---------------------------------------------------------------------------
// Forward kinematics (Rodrigues hinges, Section 4.5)
// ---------------------------------------------------------------------------

export interface FkResult {
  /** World-space joint positions, one per joint. */
  positions: Vec3[];
  /** World-space joint orientations (parent rotation x local hinge rotations). */
  rotations: Mat3[];
  /**
   * World-space rotation axis of every DOF, needed for the analytic IK Jacobian:
   * column_k = axis_k x (p_end - p_joint(k)).
   */
  dofAxesWorld: Vec3[];
  /** Joint index owning each DOF. */
  dofJoint: number[];
}

/**
 * Forward kinematics of the hierarchy. `rootPos` is the ground-level root
 * (feet) position; the pelvis sits PELVIS_HEIGHT above it via its rest offset.
 * The whole rig is yawed by Ry(yaw), matching Three.js rotation.y.
 */
export function computeFK(
  pose: Pose,
  rootPos: Vec3,
  yaw: number,
  skeleton: Skeleton = HUMANOID
): FkResult {
  const n = skeleton.joints.length;
  const positions: Vec3[] = new Array(n);
  const rotations: Mat3[] = new Array(n);
  const dofAxesWorld: Vec3[] = new Array(skeleton.dofCount);
  const dofJoint: number[] = new Array(skeleton.dofCount);
  const rootRot = mat3RotationY(yaw);

  for (let j = 0; j < n; j++) {
    const def = skeleton.joints[j];
    const parentRot = def.parent < 0 ? rootRot : rotations[def.parent];
    const parentPos = def.parent < 0 ? rootPos : positions[def.parent];

    positions[j] = add(parentPos, mat3MulVec(parentRot, def.offset));

    let r = parentRot;
    for (let k = 0; k < def.axes.length; k++) {
      const dofIdx = def.dofStart + k;
      // Axis k is expressed in the frame produced by the previous k hinges.
      dofAxesWorld[dofIdx] = mat3MulVec(r, def.axes[k]);
      dofJoint[dofIdx] = j;
      const angle = pose[dofIdx];
      if (angle !== 0) r = mat3Mul(r, rodrigues(def.axes[k], angle));
    }
    rotations[j] = r;
  }

  return { positions, rotations, dofAxesWorld, dofJoint };
}

/** World-space palm centre of the given arm (IK end effector). */
export function palmWorld(fk: FkResult, side: ArmSide): Vec3 {
  const wrist = side === 'left' ? JOINT.WRIST_L : JOINT.WRIST_R;
  return add(fk.positions[wrist], mat3MulVec(fk.rotations[wrist], PALM_OFFSET));
}

/** Builds the world-space bone capsule rig (solver input) from an FK result. */
export function buildCapsules(fk: FkResult, skeleton: Skeleton = HUMANOID): CapsuleCollider[] {
  return skeleton.capsules.map((spec) => {
    const p = fk.positions[spec.jointIndex];
    const r = fk.rotations[spec.jointIndex];
    return {
      jointIndex: spec.jointIndex,
      a: add(p, mat3MulVec(r, spec.a)),
      b: add(p, mat3MulVec(r, spec.b)),
      radius: spec.radius,
    };
  });
}

// ---------------------------------------------------------------------------
// Catmull-Rom keyframe interpolation (tau = 0.5)
// ---------------------------------------------------------------------------

export const CATMULL_ROM_TAU = 0.5;

/**
 * Cardinal (Catmull-Rom) cubic Hermite segment between p1 and p2:
 *   m1 = tau (p2 - p0),  m2 = tau (p3 - p1)
 *   p(t) = h00 p1 + h10 m1 + h01 p2 + h11 m2
 * With tau = 0.5 this is the standard uniform Catmull-Rom spline (C1, interpolating).
 */
export function catmullRom(
  p0: number,
  p1: number,
  p2: number,
  p3: number,
  t: number,
  tau = CATMULL_ROM_TAU
): number {
  const t2 = t * t;
  const t3 = t2 * t;
  const m1 = tau * (p2 - p0);
  const m2 = tau * (p3 - p1);
  return (
    (2 * t3 - 3 * t2 + 1) * p1 +
    (t3 - 2 * t2 + t) * m1 +
    (-2 * t3 + 3 * t2) * p2 +
    (t3 - t2) * m2
  );
}

export interface AnimationClip {
  name: string;
  /** Loop period in seconds; keys are spaced uniformly over it. */
  duration: number;
  keys: Pose[];
}

function wrapIndex(i: number, n: number): number {
  return ((i % n) + n) % n;
}

/** Samples a looping clip at time `t` (seconds) with per-DOF Catmull-Rom interpolation. */
export function sampleClip(clip: AnimationClip, t: number, out?: Pose): Pose {
  const n = clip.keys.length;
  const dofCount = clip.keys[0].length;
  const result = out ?? new Float64Array(dofCount);
  if (n === 1) {
    result.set(clip.keys[0]);
    return result;
  }

  const phase = ((t % clip.duration) + clip.duration) % clip.duration;
  const u = (phase / clip.duration) * n;
  const seg = Math.min(n - 1, Math.floor(u));
  const localT = u - seg;

  const k0 = clip.keys[wrapIndex(seg - 1, n)];
  const k1 = clip.keys[seg];
  const k2 = clip.keys[wrapIndex(seg + 1, n)];
  const k3 = clip.keys[wrapIndex(seg + 2, n)];
  for (let d = 0; d < dofCount; d++) {
    result[d] = catmullRom(k0[d], k1[d], k2[d], k3[d], localT);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Procedural idle / walk / sprint clips
// ---------------------------------------------------------------------------

interface GaitParams {
  hipSwing: number;     // thigh flexion amplitude (rad)
  kneeLift: number;     // swing-leg knee bend (rad)
  kneeStance: number;   // stance-leg knee bend (rad)
  armSwing: number;     // shoulder swing amplitude (rad)
  elbowBend: number;    // constant elbow flexion (negative = forward)
  lean: number;         // forward spine lean (rad, positive leans toward +Z)
}

/**
 * Four-key gait cycle: contact(L fwd) -> passing(R swing) -> contact(R fwd) -> passing(L swing).
 * Arms swing opposite to the legs.
 */
function makeGaitKeys(p: GaitParams, skeleton: Skeleton): Pose[] {
  const key = (hipL: number, hipR: number, kneeL: number, kneeR: number): Pose => {
    const pose = createRestPose(skeleton);
    setDof(skeleton, pose, JOINT.SPINE, 0, p.lean);
    setDof(skeleton, pose, JOINT.HIP_L, 0, hipL);
    setDof(skeleton, pose, JOINT.HIP_R, 0, hipR);
    setDof(skeleton, pose, JOINT.KNEE_L, 0, kneeL);
    setDof(skeleton, pose, JOINT.KNEE_R, 0, kneeR);
    // Arms counter-swing: the left arm moves with the right leg and vice versa.
    const ratio = p.hipSwing > 0 ? p.armSwing / p.hipSwing : 0;
    setDof(skeleton, pose, JOINT.SHOULDER_L, 0, hipR * ratio);
    setDof(skeleton, pose, JOINT.SHOULDER_R, 0, hipL * ratio);
    setDof(skeleton, pose, JOINT.ELBOW_L, 0, p.elbowBend);
    setDof(skeleton, pose, JOINT.ELBOW_R, 0, p.elbowBend);
    return pose;
  };

  return [
    key(-p.hipSwing, p.hipSwing * 0.8, p.kneeStance, p.kneeStance),
    key(0, 0, p.kneeStance, p.kneeLift),
    key(p.hipSwing * 0.8, -p.hipSwing, p.kneeStance, p.kneeStance),
    key(0, 0, p.kneeLift, p.kneeStance),
  ];
}

function makeIdleKeys(skeleton: Skeleton): Pose[] {
  const key = (breath: number): Pose => {
    const pose = createRestPose(skeleton);
    setDof(skeleton, pose, JOINT.CHEST, 0, -0.03 * breath);
    setDof(skeleton, pose, JOINT.HEAD, 0, 0.02 * breath);
    setDof(skeleton, pose, JOINT.SHOULDER_L, 2, 0.06 + 0.02 * breath);
    setDof(skeleton, pose, JOINT.SHOULDER_R, 2, -0.06 - 0.02 * breath);
    setDof(skeleton, pose, JOINT.ELBOW_L, 0, -0.15);
    setDof(skeleton, pose, JOINT.ELBOW_R, 0, -0.15);
    return pose;
  };
  return [key(0), key(1), key(0), key(-1)];
}

export function createLocomotionClips(skeleton: Skeleton = HUMANOID): {
  idle: AnimationClip;
  walk: AnimationClip;
  sprint: AnimationClip;
} {
  return {
    idle: { name: 'idle', duration: 3.0, keys: makeIdleKeys(skeleton) },
    walk: {
      name: 'walk',
      duration: 1.0,
      keys: makeGaitKeys(
        { hipSwing: 0.45, kneeLift: 0.9, kneeStance: 0.1, armSwing: 0.35, elbowBend: -0.3, lean: 0.05 },
        skeleton
      ),
    },
    sprint: {
      name: 'sprint',
      duration: 0.6,
      keys: makeGaitKeys(
        { hipSwing: 0.9, kneeLift: 1.6, kneeStance: 0.25, armSwing: 0.8, elbowBend: -1.4, lean: 0.2 },
        skeleton
      ),
    },
  };
}

export const LOCOMOTION_CLIPS = Object.freeze(createLocomotionClips());

/** Speed thresholds (m/s) used to pick a clip; walk = 3.0 m/s, sprint = 6.0 m/s. */
export const IDLE_SPEED_MAX = 0.1;
export const WALK_SPEED_MAX = 4.5;

export function selectLocomotionClip(speed: number): AnimationClip {
  if (speed < IDLE_SPEED_MAX) return LOCOMOTION_CLIPS.idle;
  if (speed < WALK_SPEED_MAX) return LOCOMOTION_CLIPS.walk;
  return LOCOMOTION_CLIPS.sprint;
}

/** Deterministic locomotion pose for a given animation clock and ground speed. */
export function sampleLocomotionPose(animTime: number, speed: number, out?: Pose): Pose {
  return sampleClip(selectLocomotionClip(speed), animTime, out);
}

/** Convenience: full character capsule rig from a root state. */
export function characterCapsules(
  rootPos: Vec3,
  yaw: number,
  animTime: number,
  speed: number
): CapsuleCollider[] {
  const pose = sampleLocomotionPose(animTime, speed);
  return buildCapsules(computeFK(pose, rootPos, yaw));
}
