import { type Vec3, add, sub, cross, length, scale, distance, rotateY, vec3 } from '../math/vec3';
import { type Mat3, mat3Solve } from '../math/mat3';
import {
  DEFAULT_DOOR_CONFIG,
  worldToHingeLocal,
  type DoorGeometryConfig,
} from '../geometry/compositeDoorSdf';
import { type ArmSide, type Pose, type Skeleton, HUMANOID, JOINT } from './skeleton';
import { computeFK, palmWorld } from './fkAndSpline';

/**
 * Damped Least Squares inverse kinematics (Eq. 12, Buss 2004):
 *   dTheta = J^T (J J^T + lambda^2 I)^-1 e
 * J is the analytic 3 x m positional Jacobian of the palm with respect to the
 * arm hinge DOFs: column_k = axis_k(world) x (p_palm - p_joint(k)).
 */

export interface IkOptions {
  maxIterations?: number;
  /** lambda_damp in Eq. (12). */
  damping?: number;
  /** Convergence threshold on |e| in metres. */
  tolerance?: number;
  /** Max task-space step per iteration (keeps DLS in its linear regime). */
  maxStep?: number;
}

export interface IkResult {
  pose: Pose;
  error: number;        // final |p_palm - target| in metres
  iterations: number;
  converged: boolean;
  palm: Vec3;
}

const DEFAULT_IK: Required<IkOptions> = {
  maxIterations: 64,
  damping: 0.08,
  tolerance: 1e-4,
  maxStep: 0.15,
};

/** DOF indices driven by the reach IK for one arm: clavicle, shoulder (3), elbow, wrist (2). */
export function armDofIndices(side: ArmSide, skeleton: Skeleton = HUMANOID): number[] {
  const joints =
    side === 'left'
      ? [JOINT.CLAVICLE_L, JOINT.SHOULDER_L, JOINT.ELBOW_L, JOINT.WRIST_L]
      : [JOINT.CLAVICLE_R, JOINT.SHOULDER_R, JOINT.ELBOW_R, JOINT.WRIST_R];
  const dofs: number[] = [];
  for (const j of joints) {
    const def = skeleton.joints[j];
    for (let k = 0; k < def.axes.length; k++) dofs.push(def.dofStart + k);
  }
  return dofs;
}

function dofLimit(skeleton: Skeleton, dof: number): { min: number; max: number } {
  for (const j of skeleton.joints) {
    if (dof >= j.dofStart && dof < j.dofStart + j.axes.length) return j.limits[dof - j.dofStart];
  }
  return { min: -Math.PI, max: Math.PI };
}

/** Solves the palm of `side` onto `target` starting from `initialPose` (not modified). */
export function solveArmIkDls(
  initialPose: Pose,
  rootPos: Vec3,
  yaw: number,
  side: ArmSide,
  target: Vec3,
  options: IkOptions = {},
  skeleton: Skeleton = HUMANOID
): IkResult {
  const opt = { ...DEFAULT_IK, ...options };
  const pose = new Float64Array(initialPose);
  const dofs = armDofIndices(side, skeleton);
  const limits = dofs.map((d) => dofLimit(skeleton, d));
  // Adaptive (Levenberg-Marquardt style) damping: a step that increases the
  // error is rejected and retried with a larger lambda, so |e| never grows.
  let lambda = opt.damping;
  const lambdaMax = opt.damping * 64;

  let fk = computeFK(pose, rootPos, yaw, skeleton);
  let palm = palmWorld(fk, side);
  let err = sub(target, palm);
  let errLen = length(err);
  let iterations = 0;
  const trial = new Float64Array(pose.length);

  while (iterations < opt.maxIterations && errLen > opt.tolerance) {
    iterations++;
    const lambda2 = lambda * lambda;
    const e = errLen > opt.maxStep ? scale(err, opt.maxStep / errLen) : err;

    // Jacobian columns
    const cols: Vec3[] = dofs.map((d) =>
      cross(fk.dofAxesWorld[d], sub(palm, fk.positions[fk.dofJoint[d]]))
    );

    // A = J J^T + lambda^2 I  (3 x 3, symmetric)
    let a00 = lambda2, a01 = 0, a02 = 0, a11 = lambda2, a12 = 0, a22 = lambda2;
    for (const c of cols) {
      a00 += c.x * c.x; a01 += c.x * c.y; a02 += c.x * c.z;
      a11 += c.y * c.y; a12 += c.y * c.z; a22 += c.z * c.z;
    }
    const A: Mat3 = [a00, a01, a02, a01, a11, a12, a02, a12, a22];
    const y = mat3Solve(A, e);
    if (y === null) break;

    // dTheta = J^T y, then clamp to joint limits
    trial.set(pose);
    for (let k = 0; k < dofs.length; k++) {
      const c = cols[k];
      const next = pose[dofs[k]] + c.x * y.x + c.y * y.y + c.z * y.z;
      trial[dofs[k]] = Math.min(limits[k].max, Math.max(limits[k].min, next));
    }

    const trialFk = computeFK(trial, rootPos, yaw, skeleton);
    const trialPalm = palmWorld(trialFk, side);
    const trialErr = sub(target, trialPalm);
    const trialLen = length(trialErr);

    if (trialLen < errLen) {
      pose.set(trial);
      fk = trialFk;
      palm = trialPalm;
      err = trialErr;
      errLen = trialLen;
      lambda = Math.max(opt.damping, lambda * 0.5);
    } else if (lambda < lambdaMax) {
      lambda *= 2;
    } else {
      break; // stationary: no damped step improves the reach
    }
  }

  return { pose, error: errLen, iterations, converged: errLen <= opt.tolerance, palm };
}

// ---------------------------------------------------------------------------
// Door-handle reach (interaction IK)
// ---------------------------------------------------------------------------

/**
 * World-space grip point (centre of the lever) of the handle on the given door face.
 * face = +1 is the handle at local +Z (the +Z side when the door is closed), -1 the other.
 */
export function doorHandleWorld(
  theta: number,
  face: 1 | -1,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): Vec3 {
  const local = vec3(
    config.handlePosXRatio * config.width - config.handleLength * 0.5,
    config.handlePosY,
    face * config.handleOffsetZ
  );
  return add(config.hingePos, rotateY(local, theta));
}

/** Which door face (+1 / -1) a character standing at `rootPos` is on. */
export function doorFaceFor(
  rootPos: Vec3,
  theta: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG
): 1 | -1 {
  return worldToHingeLocal(rootPos, theta, config).z >= 0 ? 1 : -1;
}

export interface ReachResult extends IkResult {
  side: ArmSide;
  target: Vec3;
  /** ik_reach_error_cm metric (Table 2). */
  reachErrorCm: number;
}

/**
 * Reaches for the door handle on the character's side of the door with the
 * closer arm, starting from the current locomotion pose.
 */
export function reachDoorHandle(
  basePose: Pose,
  rootPos: Vec3,
  yaw: number,
  doorAngle: number,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  options: IkOptions = {}
): ReachResult {
  const target = doorHandleWorld(doorAngle, doorFaceFor(rootPos, doorAngle, config), config);
  const fk = computeFK(basePose, rootPos, yaw);
  const dl = distance(fk.positions[JOINT.SHOULDER_L], target);
  const dr = distance(fk.positions[JOINT.SHOULDER_R], target);
  const side: ArmSide = dl < dr ? 'left' : 'right';
  const res = solveArmIkDls(basePose, rootPos, yaw, side, target, options);
  return { ...res, side, target, reachErrorCm: res.error * 100 };
}
