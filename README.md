# Door Collision 3D — SVSDF & Articulated Character Engine

## Setup & Verification
Requires **Node.js 20+** (Vitest pinned to v2 for Node 20 compatibility).

```bash
npm install
npm run test          # Runs all Phase 1 + Phase 2 Vitest unit tests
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

## Phase 2

Skeletal animation, the in-memory virtual network, the authoritative server and client-side prediction live in `src/core/` with the same zero-Three.js/DOM rule.

| Module | Path | Summary |
| --- | --- | --- |
| **Mat3 / Rodrigues** | `src/core/math/mat3.ts` | Row-major 3x3, `rodrigues(axis, theta)`, `Ry(theta)` identical to `rotateY`, Cramer 3x3 solve |
| **Skeleton** | `src/core/animation/skeleton.ts` | 19 hinge joints (1–3 DOFs each, with limits), 1.75 m tall, bone capsule rig with Table 1 radii (torso 0.28, head 0.14, arms 0.07, legs 0.10) |
| **FK & splines** | `src/core/animation/fkAndSpline.ts` | Rodrigues FK under root `Ry(yaw)`, per-DOF world axes for the Jacobian, Catmull-Rom (τ = 0.5) idle / walk / sprint clips, `buildCapsules` → `CapsuleCollider[]` |
| **DLS IK** | `src/core/animation/ikSolver.ts` | Eq. 12 with an analytic Jacobian over clavicle + shoulder + elbow + wrist, joint limits, adaptive λ (error never grows); `reachDoorHandle` reports `ik_reach_error_cm` |
| **Virtual network** | `src/core/network/virtualNetwork.ts` | Per-client uplink/downlink queues, `t_arrive = max(t_prev, t_send + RTT/2 + U(±jitter))`, one Mulberry32 stream per link, arrival-order merge with P1-before-P2 ties |
| **Door state machine** | `src/core/simulation/doorStateMachine.ts` | 6 states, swing away from the trigger, 1.8 m interaction radius, cooldown 150 / 0 ms |
| **Shared player step** | `src/core/simulation/playerSim.ts` | Deadzone 0.15, walk 3 / sprint 6 m/s, capsule rig vs static door via the pluggable solver, walls + arena; `sweepDoorAgainstPlayer` for PUSH_PLAYER / HARD_BLOCK |
| **Authoritative server** | `src/core/network/authoritativeServer.ts` | Fixed tick (10/20/30/60 Hz): inputs in `t_arrive` order (race rule, rising-edge interact), then door advance + sweep vs every player |
| **Client predictor** | `src/core/network/clientPredictor.ts` | 60 Hz prediction, `seq_id` ring buffer, rollback + replay above ε_recon = 1 mm, desync and correction-spike logs |
| **Orchestrator** | `src/core/simulation/simEngine.ts` | 1 server + 2 clients over the virtual network, integer-frame accumulator, `summary()` with desync p95 / max correction spike |
| **Solver factory** | `src/core/solvers/solverFactory.ts` | `createSolver(id)` for M1–M4 |

### Frame order and determinism

Each 60 Hz frame: (1) clients receive snapshots that arrived and reconcile, (2) clients predict and send their input, (3) the server ticks when the integer accumulator is due. Server and clients run the same `stepPlayer`, and each input is processed against the door angle frozen for that server tick, which is the angle the client saw in the latest snapshot. With RTT = 0 the client therefore predicts every input bit-for-bit.

### How desync is measured

* `desync.errorCm` (desync_pos): the client's prediction for `last_processed_seq` against the server state **right after that same input** (`ackState` in the snapshot). It is exactly 0 whenever both sides simulated the input alike.
* `desync.postTickErrorCm`: the same prediction against the server's **end-of-tick** state, which also includes server-only door pushes. Rollback is triggered by this one, and each rollback logs `max_correction_spike` (hard snap, no smoothing).

### Phase 2 verification (Vitest)

* RTT = 0: desync is exactly 0 for M1–M4 at 10/20/30/60 Hz, even while the door pushes the player (`tests/clientPrediction.test.ts`).
* RTT = 150 ms (jitter 15 ms): desync appears, the client rolls back, and it ends bit-identical to the server; replays are identical run to run and the jitter pattern is identical across M1–M4.
* DLS IK reaches the handle with `ik_reach_error_cm < 1` on both door faces and with the door half open (`tests/ikSolver.test.ts`).

### Known limitation (Phase 1 solver)

Under `HARD_BLOCK`, `ImplicitSvsdfSolver` reports the angle of deepest penetration (θ* of the worst capsule point) as its TOI instead of the first-contact angle, so the door stops inside the player, the overlap is resolved, and the door creeps through over a few ticks. M1–M3 block correctly. This is kept visible as a `test.fails` in `tests/authoritativeServer.test.ts`.
