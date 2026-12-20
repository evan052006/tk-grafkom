# Door Collision 3D — SVSDF & Articulated Character Engine

## Setup & Verification
Requires **Node.js 20+** (Vitest pinned to v2 for Node 20 compatibility).

```bash
npm install
npm run test          # Runs all Phase 1 Vitest unit tests (8 suites)
npm run build         # TypeScript strict check (tsc --noEmit) + Vite build
```

---

## Phase 1

All pure-TypeScript core math, geometry, acceleration structures, and collision solvers in `src/core/` are implemented with **zero Three.js/DOM dependencies** and verified via Vitest:

| Module | Path | Summary |
| --- | --- | --- |
| **3D Math & PRNG** | `src/core/math/{vec3,prng}.ts` | `Vec3` arithmetic, right-handed `rotateY`, `doorTangentialVelocity`, deterministic `Mulberry32` PRNG |
| **Geometry & BVH** | `src/core/geometry/{bvhSah,voronoiTriangle,compositeDoorSdf}.ts` | 12-bin SAH BVH (iterative stack), Ericson §5.1.5/§5.1.9 Voronoi closest-point, Composite Smooth-Min Door SDF (`DEFAULT_DOOR_CONFIG`) |
| **Solver Contract** | `src/core/solvers/solverInterface.ts` | Shared `ICollisionSolver3D`, `CapsuleCollider`, `SolverInput3D`, `CollisionResult3D`, `DebugPayload3D` |
| **M1 (Baseline)** | `src/core/solvers/dcdMeshBvh.ts` | Procedural ~1,200-tri composite door mesh + SAH-BVH + 4-iter Gauss-Seidel |
| **M2 (SDF/XPBD)** | `src/core/solvers/sdfLocalOptXpbd.ts` | Local golden-section optimization along capsule bones + XPBD contact projection |
| **M3 (CA-CCD)** | `src/core/solvers/ccdConservativeAdv.ts` | Broad-phase swept sector + $s=0$ depenetration + Conservative Advancement (grazing fallback) + post-TOI tangential slide |
| **M4 (SVSDF)** | `src/core/solvers/implicitSvsdf.ts` | Conservative external swept SDF + analytical interior annular-sector SVSDF (zero tunneling on $90^\circ$/tick) |

### Conventions

* **Coordinate System:** Right-handed 3D (`+X` right, `+Y` up, `+Z` toward viewer). Door hinge is at `(-0.5, 0, 0)`; `theta = 0` is closed along `+X`, `+pi/2` opens toward `-Z`. Always use `rotateY` from `src/core/math/vec3.ts` so physics matches Three.js `mesh.rotation.y`.
* **Core Purity:** Keep everything under `src/core/` free of `three` and browser DOM APIs so `scripts/runBatchBenchmark.ts` can run headless in Node/`tsx`.
* **Solver Plug-in:** Any solver can be swapped via `ICollisionSolver3D.solve(input: SolverInput3D)` using `CapsuleCollider[]` generated from the character skeleton.

---

## Phase 2 Roadmap

1. **Skeletal Animation & IK (`src/core/animation/`):**
* `skeleton.ts` — 19-joint humanoid hierarchy (`h = 1.75 m`) producing `CapsuleCollider[]` in world space.
* `fkAndSpline.ts` — Rodrigues rotation FK + Catmull-Rom ($\tau = 0.5$) idle/walk/sprint clip sampler.
* `ikSolver.ts` — Damped Least Squares (DLS) IK to reach the composite door handle (`ik_reach_error_cm < 1 cm`).


2. **Virtual Network & Authoritative Loop (`src/core/network/`):**
* `virtualNetwork.ts` — In-memory uplink/downlink queues using `Mulberry32` for deterministic jitter (`RTT/2 + U(-jitter, +jitter)`) with in-order arrival clamping.
* `authoritativeServer.ts` — Fixed-timestep loop (`10/20/30/60 Hz`), 6-state Door State Machine, deterministic P1-before-P2 race tie-breaking, and pluggable M1–M4 solver execution.
* `clientPredictor.ts` — 60 Hz local prediction, `seq_id` ring buffer, and rollback reconciliation when error exceeds `0.001 m`.


3. **Phase 2 Vitest Verification Targets:**
* At `RTT = 0 ms`, client–server desync is strictly `0`.
* At `RTT = 150 ms`, desync occurs and reconciles deterministically across replays.
* DLS IK reaches the door handle with `ik_reach_error_cm < 1 cm`.



