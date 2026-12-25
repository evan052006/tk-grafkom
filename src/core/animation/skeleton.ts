import { type Vec3, vec3 } from '../math/vec3';

/**
 * 19-joint humanoid skeleton (Table 1: h = 1.75 m, J = 19).
 *
 * Character-local frame (yaw = 0): +Y up, the character FACES +Z,
 * its LEFT side is +X and its RIGHT side is -X. World yaw is applied as
 * Ry(yaw) (Eq. 1), so it matches Three.js `group.rotation.y = yaw`.
 *
 * Every joint is a chain of revolute hinge DOFs (1-3 axes, applied in order),
 * each evaluated with the Rodrigues formula in fkAndSpline.ts.
 */

export const JOINT = {
  PELVIS: 0,
  SPINE: 1,
  CHEST: 2,
  NECK: 3,
  HEAD: 4,
  CLAVICLE_L: 5,
  SHOULDER_L: 6,
  ELBOW_L: 7,
  WRIST_L: 8,
  CLAVICLE_R: 9,
  SHOULDER_R: 10,
  ELBOW_R: 11,
  WRIST_R: 12,
  HIP_L: 13,
  KNEE_L: 14,
  ANKLE_L: 15,
  HIP_R: 16,
  KNEE_R: 17,
  ANKLE_R: 18,
} as const;

export type JointIndex = (typeof JOINT)[keyof typeof JOINT];

export const JOINT_COUNT = 19;

export interface DofLimit {
  min: number;
  max: number;
}

export interface JointDef {
  name: string;
  parent: number;            // -1 for the root (pelvis)
  offset: Vec3;              // rest offset from the parent joint, in the parent's frame
  axes: Vec3[];              // hinge axes, applied in order: R = R(a0,t0) R(a1,t1) ...
  limits: DofLimit[];        // one per axis (used by IK)
  dofStart: number;          // index of the first DOF of this joint in the pose vector
}

const AX = vec3(1, 0, 0);
const AY = vec3(0, 1, 0);
const AZ = vec3(0, 0, 1);
const FREE: DofLimit = { min: -Math.PI, max: Math.PI };
const lim = (min: number, max: number): DofLimit => ({ min, max });

/** Height of the pelvis joint above the ground-level root position. */
export const PELVIS_HEIGHT = 0.95;
/** Bounding radius r_eff of the whole character (Table 1). */
export const CHARACTER_BOUNDING_RADIUS = 0.35;
export const CHARACTER_HEIGHT = 1.75;

/** Palm centre, expressed in the wrist joint frame (end effector for IK). */
export const PALM_OFFSET: Readonly<Vec3> = Object.freeze(vec3(0, -0.08, 0));

type RawJoint = Omit<JointDef, 'dofStart'>;

// Note on hinge signs (right-hand rule about +X): rotating a bone that points
// down (-Y) by a NEGATIVE angle swings it forward (+Z). Hence hip/shoulder
// flexion and elbow flexion are negative, knee flexion is positive.
const RAW_JOINTS: RawJoint[] = [
  { name: 'pelvis',     parent: -1, offset: vec3(0, PELVIS_HEIGHT, 0), axes: [AX, AY, AZ], limits: [lim(-0.6, 0.6), lim(-0.8, 0.8), lim(-0.4, 0.4)] },
  { name: 'spine',      parent: 0,  offset: vec3(0, 0.15, 0),    axes: [AX, AY, AZ], limits: [lim(-0.5, 0.8), lim(-0.6, 0.6), lim(-0.4, 0.4)] },
  { name: 'chest',      parent: 1,  offset: vec3(0, 0.25, 0),    axes: [AX, AY, AZ], limits: [lim(-0.4, 0.6), lim(-0.6, 0.6), lim(-0.3, 0.3)] },
  { name: 'neck',       parent: 2,  offset: vec3(0, 0.15, 0),    axes: [AX, AY],     limits: [lim(-0.6, 0.6), lim(-1.2, 1.2)] },
  { name: 'head',       parent: 3,  offset: vec3(0, 0.08, 0),    axes: [AX],         limits: [lim(-0.5, 0.5)] },
  { name: 'clavicle_l', parent: 2,  offset: vec3(0.05, 0.08, 0), axes: [AY],         limits: [lim(-0.3, 0.3)] },
  { name: 'shoulder_l', parent: 5,  offset: vec3(0.15, 0, 0),    axes: [AX, AY, AZ], limits: [FREE, FREE, FREE] },
  { name: 'elbow_l',    parent: 6,  offset: vec3(0, -0.30, 0),   axes: [AX],         limits: [lim(-2.6, 0)] },
  { name: 'wrist_l',    parent: 7,  offset: vec3(0, -0.27, 0),   axes: [AX, AZ],     limits: [lim(-1.0, 1.0), lim(-0.5, 0.5)] },
  { name: 'clavicle_r', parent: 2,  offset: vec3(-0.05, 0.08, 0), axes: [AY],        limits: [lim(-0.3, 0.3)] },
  { name: 'shoulder_r', parent: 9,  offset: vec3(-0.15, 0, 0),   axes: [AX, AY, AZ], limits: [FREE, FREE, FREE] },
  { name: 'elbow_r',    parent: 10, offset: vec3(0, -0.30, 0),   axes: [AX],         limits: [lim(-2.6, 0)] },
  { name: 'wrist_r',    parent: 11, offset: vec3(0, -0.27, 0),   axes: [AX, AZ],     limits: [lim(-1.0, 1.0), lim(-0.5, 0.5)] },
  { name: 'hip_l',      parent: 0,  offset: vec3(0.10, -0.05, 0), axes: [AX, AY, AZ], limits: [lim(-1.8, 0.6), lim(-0.6, 0.6), lim(-0.6, 0.6)] },
  { name: 'knee_l',     parent: 13, offset: vec3(0, -0.40, 0),   axes: [AX],         limits: [lim(0, 2.5)] },
  { name: 'ankle_l',    parent: 14, offset: vec3(0, -0.40, 0),   axes: [AX],         limits: [lim(-0.8, 0.8)] },
  { name: 'hip_r',      parent: 0,  offset: vec3(-0.10, -0.05, 0), axes: [AX, AY, AZ], limits: [lim(-1.8, 0.6), lim(-0.6, 0.6), lim(-0.6, 0.6)] },
  { name: 'knee_r',     parent: 16, offset: vec3(0, -0.40, 0),   axes: [AX],         limits: [lim(0, 2.5)] },
  { name: 'ankle_r',    parent: 17, offset: vec3(0, -0.40, 0),   axes: [AX],         limits: [lim(-0.8, 0.8)] },
];

export interface CapsuleSpec {
  jointIndex: number;   // bone frame the segment is expressed in
  a: Vec3;              // segment start in that joint's frame
  b: Vec3;              // segment end in that joint's frame
  radius: number;
}

/**
 * Bone capsule rig (Table 1): torso r = 0.28, head r = 0.14,
 * 2 arms r = 0.07 (upper + forearm), 2 legs r = 0.10 (thigh + shin).
 * The head capsule tops out at exactly CHARACTER_HEIGHT in the rest pose.
 */
const CAPSULE_SPECS: CapsuleSpec[] = [
  { jointIndex: JOINT.SPINE,      a: vec3(0, -0.05, 0), b: vec3(0, 0.15, 0), radius: 0.28 },
  { jointIndex: JOINT.HEAD,       a: vec3(0, 0.0, 0),   b: vec3(0, 0.03, 0), radius: 0.14 },
  { jointIndex: JOINT.SHOULDER_L, a: vec3(0, 0, 0),     b: vec3(0, -0.30, 0), radius: 0.07 },
  { jointIndex: JOINT.ELBOW_L,    a: vec3(0, 0, 0),     b: vec3(0, -0.27, 0), radius: 0.07 },
  { jointIndex: JOINT.SHOULDER_R, a: vec3(0, 0, 0),     b: vec3(0, -0.30, 0), radius: 0.07 },
  { jointIndex: JOINT.ELBOW_R,    a: vec3(0, 0, 0),     b: vec3(0, -0.27, 0), radius: 0.07 },
  { jointIndex: JOINT.HIP_L,      a: vec3(0, 0, 0),     b: vec3(0, -0.40, 0), radius: 0.10 },
  { jointIndex: JOINT.KNEE_L,     a: vec3(0, 0, 0),     b: vec3(0, -0.30, 0), radius: 0.10 },
  { jointIndex: JOINT.HIP_R,      a: vec3(0, 0, 0),     b: vec3(0, -0.40, 0), radius: 0.10 },
  { jointIndex: JOINT.KNEE_R,     a: vec3(0, 0, 0),     b: vec3(0, -0.30, 0), radius: 0.10 },
];

export interface Skeleton {
  joints: readonly JointDef[];
  capsules: readonly CapsuleSpec[];
  dofCount: number;
}

function buildSkeleton(): Skeleton {
  let dof = 0;
  const joints: JointDef[] = RAW_JOINTS.map((j) => {
    const def: JointDef = { ...j, dofStart: dof };
    dof += j.axes.length;
    return def;
  });
  for (let i = 0; i < joints.length; i++) {
    if (joints[i].parent >= i) {
      throw new Error(`Skeleton joints must be topologically ordered (joint ${i})`);
    }
  }
  return { joints, capsules: CAPSULE_SPECS, dofCount: dof };
}

/** The shared, immutable 19-joint humanoid rig. */
export const HUMANOID: Readonly<Skeleton> = Object.freeze(buildSkeleton());

/** A pose is the flat vector of all hinge angles (radians), indexed by JointDef.dofStart. */
export type Pose = Float64Array;

export function createRestPose(skeleton: Skeleton = HUMANOID): Pose {
  return new Float64Array(skeleton.dofCount);
}

export function getDof(skeleton: Skeleton, pose: Pose, joint: number, axis = 0): number {
  return pose[skeleton.joints[joint].dofStart + axis];
}

export function setDof(skeleton: Skeleton, pose: Pose, joint: number, axis: number, value: number): void {
  pose[skeleton.joints[joint].dofStart + axis] = value;
}

/** Arm joint chains used by the IK reach solver. */
export const ARM_CHAIN = {
  left: [JOINT.SHOULDER_L, JOINT.ELBOW_L, JOINT.WRIST_L] as const,
  right: [JOINT.SHOULDER_R, JOINT.ELBOW_R, JOINT.WRIST_R] as const,
};

export type ArmSide = keyof typeof ARM_CHAIN;
