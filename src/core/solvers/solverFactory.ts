import { DEFAULT_DOOR_CONFIG, type DoorGeometryConfig } from '../geometry/compositeDoorSdf';
import type { ICollisionSolver3D, SolverId } from './solverInterface';
import { DcdMeshBvhSolver } from './dcdMeshBvh';
import { SdfLocalOptXpbdSolver } from './sdfLocalOptXpbd';
import { CcdConservativeAdvSolver } from './ccdConservativeAdv';
import { ImplicitSvsdfSolver } from './implicitSvsdf';

export const SOLVER_IDS: readonly SolverId[] = Object.freeze([
  'DCD_MESH_BVH',
  'SDF_LOCAL_OPT_XPBD',
  'CCD_CA_TOI',
  'IMPLICIT_SVSDF',
]);

export interface SolverOptions {
  /** M1 only: tessellation scale of the composite door mesh (1 = ~1,450 triangles, 1.85 = ~4,900). */
  meshDetailScale?: number;
}

/** Builds a fresh, independent instance of the requested M1-M4 solver. */
export function createSolver(
  id: SolverId,
  config: DoorGeometryConfig = DEFAULT_DOOR_CONFIG,
  options: SolverOptions = {}
): ICollisionSolver3D {
  switch (id) {
    case 'DCD_MESH_BVH':
      return new DcdMeshBvhSolver(config, options.meshDetailScale ?? 1);
    case 'SDF_LOCAL_OPT_XPBD':
      return new SdfLocalOptXpbdSolver({ doorConfig: config });
    case 'CCD_CA_TOI':
      return new CcdConservativeAdvSolver(config);
    case 'IMPLICIT_SVSDF':
      return new ImplicitSvsdfSolver(config);
  }
}
