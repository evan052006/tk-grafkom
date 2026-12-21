import { type Vec3 } from './vec3';

/**
 * Row-major 3x3 matrix stored as a flat tuple:
 *   [m00, m01, m02,
 *    m10, m11, m12,
 *    m20, m21, m22]
 * Column vectors are multiplied on the right: v' = M * v.
 */
export type Mat3 = [
  number, number, number,
  number, number, number,
  number, number, number,
];

export function mat3Identity(): Mat3 {
  return [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

export function mat3Mul(a: Mat3, b: Mat3): Mat3 {
  return [
    a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
    a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
    a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
    a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
    a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
    a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
    a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
    a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
    a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
  ];
}

export function mat3MulVec(m: Mat3, v: Vec3): Vec3 {
  return {
    x: m[0] * v.x + m[1] * v.y + m[2] * v.z,
    y: m[3] * v.x + m[4] * v.y + m[5] * v.z,
    z: m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

export function mat3Transpose(m: Mat3): Mat3 {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

/**
 * Rodrigues rotation formula (Section 4.5):
 *   R(a, theta) = I + sin(theta) K + (1 - cos(theta)) K^2
 * where K is the skew-symmetric cross-product matrix of the unit axis a.
 * Right-handed: positive theta rotates counter-clockwise when looking down -a.
 */
export function rodrigues(axis: Vec3, theta: number): Mat3 {
  const len = Math.hypot(axis.x, axis.y, axis.z);
  if (len <= 1e-12 || theta === 0) return mat3Identity();
  const x = axis.x / len;
  const y = axis.y / len;
  const z = axis.z / len;
  const s = Math.sin(theta);
  const c1 = 1 - Math.cos(theta);

  // K = [[0, -z, y], [z, 0, -x], [-y, x, 0]],  K^2 = a a^T - I
  return [
    1 + c1 * (x * x - 1), -s * z + c1 * x * y,    s * y + c1 * x * z,
    s * z + c1 * x * y,    1 + c1 * (y * y - 1), -s * x + c1 * y * z,
    -s * y + c1 * x * z,   s * x + c1 * y * z,    1 + c1 * (z * z - 1),
  ];
}

/** Ry(theta) as in Eq. (1); identical to rodrigues((0,1,0), theta) and to rotateY(). */
export function mat3RotationY(theta: number): Mat3 {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  return [c, 0, s, 0, 1, 0, -s, 0, c];
}

/** Solves the 3x3 linear system A x = b with Cramer's rule. Returns null if singular. */
export function mat3Solve(a: Mat3, b: Vec3): Vec3 | null {
  const det =
    a[0] * (a[4] * a[8] - a[5] * a[7]) -
    a[1] * (a[3] * a[8] - a[5] * a[6]) +
    a[2] * (a[3] * a[7] - a[4] * a[6]);
  if (Math.abs(det) < 1e-18) return null;
  const inv = 1 / det;
  return {
    x:
      (b.x * (a[4] * a[8] - a[5] * a[7]) -
        a[1] * (b.y * a[8] - a[5] * b.z) +
        a[2] * (b.y * a[7] - a[4] * b.z)) *
      inv,
    y:
      (a[0] * (b.y * a[8] - a[5] * b.z) -
        b.x * (a[3] * a[8] - a[5] * a[6]) +
        a[2] * (a[3] * b.z - b.y * a[6])) *
      inv,
    z:
      (a[0] * (a[4] * b.z - b.y * a[7]) -
        a[1] * (a[3] * b.z - b.y * a[6]) +
        b.x * (a[3] * a[7] - a[4] * a[6])) *
      inv,
  };
}
