# Door Collision 3D — SVSDF & Articulated Character Engine

## Setup & Verification
Requires **Node.js 20+** (Vitest pinned to v2 for Node 20 compatibility).

```bash
npm install
npm run dev           # Interactive 60 FPS WebGL2 split-screen & GLSL visualizer
npm run test          # Runs all Phase 1-4 Vitest unit/integration tests
npm run build         # TypeScript strict check (tsc --noEmit) + Vite production build
npm run recordings    # Regenerates recordings/S1..S5 synthetic JSON (deterministic, no-op if unchanged)
npm run replay:verify # Replays recordings/*.json (or given files) through M1-M4, checks identical input + jitter traces
npm run bench         # Phase 5: 336-run headless benchmark (+ variants / rho ablation) -> results/*.csv
npm run bench:quick   # Phase 5 smoke test (K = 20) -> results/quick/
npm run plot          # Phase 5: figures + Table 1 + statistics from results/summary_benchmark.csv (Python 3)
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

---

## Phase 3

Three.js split-screen rendering, custom WebGL2 (GLSL ES 3.00) shaders, method-specific debug overlays, and interactive UI/HUD live under `src/render/`, `src/ui/`, and `src/main.ts` with **zero edits to `src/core/`** (preserving headless determinism and all Phase 1–2 tests untouched).

| Module | Path | Summary |
| --- | --- | --- |
| **SVSDF Raymarch Shader** | `src/render/shaders/svsdfRaymarch.frag` | GLSL ES 3.00 96-step Sphere Tracing on a `BackSide` proxy AABB with polar-pruned golden-section composite SVSDF, Perspective & Orthographic ray reconstruction (`uIsOrtho`, `uCamForward`), guarded normals/slabs, Fresnel/Blinn-Phong shading, and penetration heatmap |
| **SDF Isolines Shader** | `src/render/shaders/sdfIsoline.frag` | GLSL ES 3.00 horizontal slice visualizer (static Composite SDF for M2 & swept Implicit SVSDF for M4), pre-discard `fwidth()` anti-aliased contours (`0.0, 0.10, 0.20, 0.35 m`), cell-centered GPU gradient ticks, and configurable `uSliceY` (default `1.02 m` lever handle height) |
| **3D Scene & Rig Builder** | `src/render/sceneBuilder.ts` | Table 1 arena ($10 \times 10\text{ m}$), $Z=0$ wall & $1.00 \times 2.25\text{ m}$ doorway + lintel, `CompositeDoorRig` (leaf, hinge post, front/back lever handles under right-handed `Ry(theta)`), `ArticulatedCharacterRig` (19 joints, 10 capsules via `computeFK` + live `reachDoorHandle` DLS IK), translucent Server Truth ghosts, and complete geometry/material/light disposal |
| **Method Debug Overlays** | `src/render/debugOverlays.ts` | Zero-GC pre-allocated `Float32Array` buffers & pooled markers for M1 (visited SAH-BVH internal/leaf AABBs + composite door wireframe + closest triangle normal), M2 (GPU isolines + `localOptPoints`), M3 (swept annular sector + TOI ghost leaf/marker + tangential slide vector), M4 (GPU 3D SVSDF + swept isolines + exit gradient ring), shared alert rings, and isolated read-only `PresentationDebugProbe` |
| **Split-Screen Renderer** | `src/render/splitScreenRenderer.ts` | Scissor-based 3-viewport WebGL2 renderer sharing 1 static scene across Left 40% P1, Center 40% P2, and Right 20% Authoritative Server Truth (plus Bottom-Server and Full-Server Showcase layouts), Top-Down Orthographic & interactive 3D Orbit server cameras, optional $\alpha = 0.25$ client visual smoothing, smart shadow-map caching, `info.autoReset = false` multi-pass stats, and complete `dispose()` |
| **Control Panel** | `src/ui/controlPanel.ts` | Collapsible drawer for M1–M4, tick rate (`10/20/30/60 Hz`), network presets & RTT sliders, door $\omega$, `PUSH_PLAYER`/`HARD_BLOCK`, cooldown, GPU visual $\rho$ preview, isoline slice height $Y$, layout & server camera switcher, playback, WebGL rebuild leak check, and Phase 4 Record/Replay callback seams |
| **Live Telemetry HUD** | `src/ui/hudMetrics.ts` | Throttled ~12 Hz telemetry bar (FPS, frame-time mean/std, `renderer.info.memory` geometries/textures/programs/calls, door $\theta/\Delta\theta$, penetration, TOI, iterations, IK reach error, P1/P2 desync & max spike) + zero-allocation Canvas 2D sparklines |
| **App Entry** | `src/main.ts`, `index.html` | Fixed-60Hz accumulator loop, closed-loop `AutoDemoInputProvider` + temporary Phase-3 `Phase3KeyboardProvider` behind a clean `InputProvider` seam for Phase 4, exact server-tick sweep capture, O(1) spike tracking, and `window.__doorSimApp` QA handle |

### Controls & Hotkeys

* **Method switch:** `1` (`DCD_MESH_BVH`), `2` (`SDF_LOCAL_OPT_XPBD`), `3` (`CCD_CA_TOI`), `4` (`IMPLICIT_SVSDF`).
* **Visual toggles:** `G` (Server Ghost meshes), `V` (GLSL & method debug overlays), `C` (10-capsule collider wireframes).
* **Playback:** `Space` (Pause / Resume), `.` (Step 1 server tick while paused).
* **Server 3D Orbit:** Switch **Server Camera** to *3D Orbit*, then left-drag and scroll wheel inside the Server Truth viewport.
* **Manual Driver:** superseded in Phase 4 by **Driver → Live: 2 Gamepads + Keyboard** (see Phase 4 below).

### Phase 3 verification

* **Shader & math parity (`tests/shaders.test.ts`):** Verifies GLSL ES 3.00 contracts, uniform control-flow safety (no `fwidth()` after `discard`), guarded normal/slab/atan math, exact `worldToHingeLocal` sign parity with `src/core/math/vec3.ts`, and 1:1 uniform binding (`tests/debugOverlays.test.ts`).
* **Geometry, rigs & layout (`tests/sceneBuilder.test.ts`, `tests/splitScreenRenderer.test.ts`):** Verifies row-major `Mat3` quaternion conversion, front/back handle world coordinates under $R_y(\theta)$, DLS IK reach error `< 1 cm`, full geometry/material/light (shadow map) disposal, exact scissor viewport partitioning, and $\alpha = 0.25$ exponential visual smoothing.
* **End-to-end integration & disposal (`tests/phase3Integration.test.ts`):** Runs 180 frames across all 4 solvers under asymmetric latency with zero `NaN`s, zero per-frame resource growth, and clean 5-cycle create/dispose verification.
* **Phase 4 seams:** `src/input/{gamepadManager,keyboardFallback}.ts` and `src/core/simulation/{replayManager,syntheticScenarios}.ts` remain untouched placeholders ready to plug into `InputProvider` and `ControlPanelCallbacks`.

---

## Phase 4

Dual gamepad input, keyboard fallback, the 60 Hz JSON recorder, deterministic replay, and the synthetic S1–S6 scenarios. Core modules stay in `src/core/` with no Three.js/DOM; browser-only code lives in `src/input/`, `src/ui/` and `src/main.ts`.

| Module | Path | Summary |
| --- | --- | --- |
| **Dual Gamepad** | `src/input/gamepadManager.ts` | Polls `navigator.getGamepads()` once per 60 Hz frame (source is injectable, so it also runs in Node tests). The first connected pad drives P1 and the second drives P2. A slot keeps its pad until that pad disconnects. W3C *standard* mapping: Left Stick moves, `A/Cross` interacts, `RB/R1` sprints, `B/Circle` resets (rising edge). The 0.15 radial deadzone snaps to 0 but does not rescale, because `applyDeadzone()` in the core rescales once. |
| **Keyboard Fallback** | `src/input/keyboardFallback.ts` | P1 `WASD` + `E` interact + `LeftShift` sprint. P2 `Arrows` + `Enter` interact + `RightCtrl` sprint (`RightShift` also works). Keys are tracked by `KeyboardEvent.code`, diagonals are normalised, and keys are cleared on window blur. |
| **Live merge** | `src/input/liveInput.ts` | For each player, a moving stick takes priority over the keyboard and buttons are OR-ed. Movement is **camera-relative**: "up" moves into that player's own viewport (P1 looks toward +Z, P2 toward −Z). The output is sanitised, and the simulation and the recorder receive the same values. |
| **Recorder & Replay** | `src/core/simulation/replayManager.ts` | Listing 4 JSON schema with strict validation. The schema adds optional `metadata.simConfig` (tick, blocking mode, ω, cooldown, per-client RTT/jitter, recording method) and `yaw`. `InputRecorder` records every frame. `ReplayInputSource` returns neutral input once the take ends. `serializeRecording` writes one frame per line and round-trips bit-exactly. `runReplay()` replays headless. `ReplayTraceRecorder` hashes the **input**, **jitter** and **state** traces. |
| **Network trace hook** | `src/core/network/virtualNetwork.ts` | Optional, read-only `tracer` that reports (direction, client, t_send, t_arrive) for every packet and never the payload. It is additive: when it is not attached, nothing changes. |
| **Synthetic S1–S5** | `src/core/simulation/syntheticScenarios.ts` | Open-loop scripts, so each input is a pure function of the frame index and identical for M1–M4. S1 door slam (variants: ω 180/360 × PUSH/HARD). S2 sprint crossing (10 Hz, 360°/s, door +90 → 0). S3 race (Δt = +33 / 0 / −17 ms; cooldown 150 / 0). S4 handle/tip grazing (door 15° → 75°). S5a/b/c repeat the S1–S3 patterns at 20 Hz with asymmetric latency (P1 20/5 ms, P2 150/20 ms). `NETWORK_CONDITIONS` holds the four Section 5.4 presets. |
| **S6 Crowd** | `syntheticScenarios.ts` + `CrowdSimEngine` in `simEngine.ts` | `createCrowdScenario(N)` for N ∈ {1, 10, 50, 200} builds a seeded Mulberry32 plan for each agent (approach, interact, cross, pause, cross back). `CrowdSimEngine` lays the N door cells out on a 10.5 m grid. Each cell runs its own `AuthoritativeServer`, so the door/IK/solver physics are identical to S1–S5. |
| **Recordings** | `recordings/*.json` | The 7 synthetic takes (seed `421337`), regenerated by `npm run recordings`. A test checks that the files on disk match the generator. |
| **Scripts** | `scripts/generateRecordings.ts`, `scripts/verifyReplay.ts` | Generate the recordings, and run the replay check for M1–M4 (prints the digest table and exits with code 1 on any mismatch). |

### Controls (Phase 4)

* **Driver:** `Auto-Demo`, `Live: 2 Gamepads + Keyboard`, or `Replay JSON`. Plugging in the first gamepad while Auto-Demo is running switches the driver to Live.
* **`R` — Record:** resets the sim and starts a take at frame 0. Pressing `R` again stops the take, downloads `live_<timestamp>.json`, and makes it the replay source. Any reset or config change during a take restarts the take, so a recording never mixes configurations.
* **`P` — Replay:** plays the selected **Replay Source** (last live take, S1–S5c, or a file loaded with *Load JSON…*). It applies the recording's nominal tick, network, ω, blocking mode and cooldown to the panel. When the take ends, the sim freezes on the last frame. Press `1`–`4` to replay the same take with another method. **Export JSON** downloads the selected source.
* **Gamepad `B/Circle`:** in Live mode, resets both players to their start positions.
* **Trace digests** (bottom of the panel): `input #`, `jitter #` and `state #`. For the same recording, `input` and `jitter` must stay identical across M1–M4, and only `state` may differ.

### Phase 4 verification

* **2 pads → JSON → M1–M4 (`tests/phase4Replay.test.ts`):** an emulated two-gamepad session (noisy analog sticks, A/RB presses) goes through the real `GamepadManager → LiveInputSampler → SimEngine` path under asymmetric latency. It is recorded, serialised, parsed, and replayed with M1–M4. The input traces and jitter traces (every packet's t_send/t_arrive plus the server ack order) are **100% identical** across the four methods and match the live session. Replaying with the recording method reproduces the live `FrameRecord`s bit-for-bit, and every replay is deterministic from run to run.
* **S1–S5 (`tests/phase4Replay.test.ts`):** all 7 recordings, the S1/S3 variants, and an S2 run on the *High* network at 30 Hz keep identical input and jitter traces across M1–M4. S1, S2 and S4 produce door contacts with every method, and in S2 P1 actually sprints through the doorway.
* **Schema & input (`tests/replayManager.test.ts`, `tests/gamepadInput.test.ts`, `tests/syntheticScenarios.test.ts`):** Listing 4 validation and rejection cases, bit-exact round trips, deadzone and slot assignment, button mapping, keyboard fallback, scenario specifications (positions, Δt < 50 ms, 6 m/s, 15° start, S5 = S1–S3 at 20 Hz asymmetric), and S6 determinism.
* **CLI:** `npm run replay:verify` replays every file in `recordings/`. Pass your own take with `npm run replay:verify -- recordings/live_xxx.json`.

---

## Phase 5

Telemetry pipeline, the headless batch runner (336 runs), and plotting/statistics for the ACM report. The deterministic metrics live in `src/core/telemetry/` (pure TS, no DOM). Machine-dependent measurements (time, memory) live in the Node runner under `scripts/`.

| Module | Path | Summary |
| --- | --- | --- |
| **Metrics Collector** | `src/core/telemetry/metricsCollector.ts` | Computes every Table 2 metric from the authoritative state, measured against **ground truth that is independent of the solvers**. Ground-truth penetration uses the exact composite SDF (17-sample + golden-section minimum along each bone capsule). The **tunneling detector** checks whether the centre-of-mass segment crosses the leaf in the rotating hinge frame, i.e. passes through the door rather than around its free end (Section 7.3 #6). The ideal HARD_BLOCK stop angle is the first-contact bisection. `stuck` uses \|u\| > 0.5 held for ≥ 0.5 s with < 2 cm of movement, within 1.5 m of the doorway. Also covered: jerk during contact, IK reach error (only when the handle is within arm reach; presses from farther away are counted in `ik_unreachable`), position and angle desync, and correction spikes. Samples can be merged, so S5 = S5a + S5b + S5c pooled. |
| **CSV Exporter** | `src/core/telemetry/csvExporter.ts` | Strict RFC 4180 writer: a NaN, Infinity or missing value **throws**, which guarantees a CSV without NaN. Includes `CsvStream` for large logs and `parseCsv`. |
| **Batch Runner** | `scripts/runBatchBenchmark.ts`, `scripts/bench/benchmark.ts` | Runs the 4 methods × 4 ticks (60/30/20/10 Hz) × 4 networks (LAN/Low/High/Asymmetric) × S1–S5 matrix (320 runs) plus S6 with N ∈ {1, 10, 50, 200} (16 runs), **336 runs** in total. It also runs 20 variant runs (S1 ω 180/360 × PUSH/HARD, S3 cooldown 0 ms), 12 ρ-ablation runs (S4, ρ ∈ {0, 0.01, 0.03}), 16 **RQ1 stress** runs (S1 at ω = 360°/s × 60/30/20/10 Hz), and 4 **S6 mesh** runs (M1 with the door mesh refined from ~1,450 to ~4,900 triangles, Section 7.3 #7). `solve()` time is measured with `process.hrtime.bigint()` and **K = 1000** repetitions per sampled call (16 calls per run, stratified contact/free and re-weighted). Memory: retained heap measured with `--expose-gc`, plus the structural estimate (M1: triangles + BVH) and allocation per tick. S6 measures wall and solve time per tick for N door cells. |
| **Plotting & stats** | `scripts/plot_results.py` (`scripts/requirements.txt`) | Produces Fig. 3 (tick-rate degradation + latency resilience), Fig. 4 (S6 scalability + ρ ablation), solve-time, HARD_BLOCK, penetration-heatmap and frame-time figures (PDF + PNG), Table 1 (`table1_metrics.tex`, booktabs, ready for `\input`), method overview with bootstrap 95% CIs, paired comparison against M4 over identical conditions, and `summary_stats.md`. |
| **Door geometry plumbing** | `SimConfig.doorGeometry` → server, clients, solvers | Optional field that defaults to Table 1 (ρ = 0.01 m), so behaviour without it is unchanged. Needed for the ρ ablation. |
| **frame_time_ms** | `src/main.ts` (*Frame-time bench* button / `__doorSimApp.benchmarkFrameTime()`) | A browser-only metric. Replays S1 with M1–M4 for 5 s each and downloads `frame_time.csv` (rAF interval + CPU time of the whole render pass, including GLSL). Put the file in `results/` and `npm run plot` will add `fig_frame_time`. |

### Running it

```bash
npm run bench          # 388 runs, K = 1000: ~1 h on a 2-vCPU cloud VM (usually faster on a laptop)
npm run plot           # needs Python 3 + pandas, numpy, matplotlib: pip install -r scripts/requirements.txt
```

Options: `npm run bench -- --groups core,s6 --filter S2 --repeats 1000 --samples 16 --no-tick-log --limit 10`.
Outputs in `results/`: `summary_benchmark.csv` (one row per run), `tick_log.csv` (per server tick, git-ignored because it is large and regenerable), `run_manifest.json` (seed, K, CPU, Node version, run list), `figures/`, and tables.
Deterministic columns (penetration, tunneling, desync, …) are identical on every machine. Only the timing and memory columns depend on hardware, so the numbers in the report should come from the run on the machine described in the report.

### Phase 5 verification

* **Detector & ground truth (`tests/metricsCollector.test.ts`):** the tunneling detector tells apart crossing the leaf, going around the free end, the open doorway, and the door sweeping through a standing character. Capsule clearance matches a brute-force 2000-sample minimum. The first-contact angle matches a dense scan. A deliberately *pass-through* solver is caught tunneling (S1), while the real solvers show 0 events. HARD_BLOCK errors are measured, and asymmetric latency increases desync.
* **Runner & CSV (`tests/batchBenchmark.test.ts`):** the matrix is exactly 320 + 16 = 336 (plus 20 + 12 + 16 + 4) unique runs covering every combination. Replay, S6 and ablation runs produce finite, complete rows. The CSV writer rejects NaN/Inf.
* **Plotting:** `plot_results.py` refuses a CSV that contains NaN/Inf and regenerates every figure and table from the CSV alone.

### Observations worth discussing in the report

* **Pinned between door and frame (Section 7.3 #1):** in S2 (and S5), all four methods show about the same ground-truth penetration (≈ 3.5 cm at 60 Hz, up to 14.6 cm at 20 Hz; see `fig_penetration_heatmap`) at the moment P1 is pinned between the closing leaf and the frame (x = 0.22 = 0.5 − 0.28). `resolveStaticWorld` runs after the solver and pushes the root back into the door. This is a solver-independent multi-collider effect, which makes it a good point for the Discussion section.
* **RQ1 (tunneling):** the core matrix uses each scenario's nominal ω, and at those settings no method tunnels. Under the RQ1 extreme condition (`rq1_stress`, S1 at 10 Hz and 360°/s, so 36° per tick), the discrete baseline M1 tunnels in 25% of door attempts (3 events, 4.4 cm of penetration) and M2 in 3.3% (1 event), while M3 (CA-CCD) and M4 (SVSDF) record 0. That is the main result for Fig. 3a.
* **Race condition under asymmetric latency (S3):** with P1 at 20 ms and P2 at 150 ms, P1's packets always arrive first, so the race winner changes and the door opens the other way. As a result there are no door pushes and desync drops to ≈ 0, whereas with symmetric High (150/150) the outcome matches LAN.
* **HARD_BLOCK M4:** `angular_blocking_err` makes the M4 limitation documented in Phase 2 measurable (it stops at the angle of deepest penetration rather than first contact).

