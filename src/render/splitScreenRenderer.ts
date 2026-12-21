import * as THREE from 'three';
import { type Vec3, vec3 } from '../core/math/vec3';
import {
  DEFAULT_DOOR_CONFIG,
  type DoorGeometryConfig,
} from '../core/geometry/compositeDoorSdf';
import type { PlayerState } from '../core/simulation/playerSim';
import type { ReachResult } from '../core/animation/ikSolver';
import { SceneBuilder } from './sceneBuilder';
import { DebugOverlays, type DebugOverlayFrameInput } from './debugOverlays';

export type LayoutMode = 'split_40_40_20' | 'split_bottom_server' | 'server_showcase';
export type ServerCameraMode = 'top_down_ortho' | 'orbit_3d';
export type ViewportId = 'p1' | 'p2' | 'server';

export interface ViewportRect {
  id: ViewportId;
  label: string;
  /** Logical CSS pixel coordinates with WebGL bottom-left origin (matches Three.js setViewport/setScissor). */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Logical CSS top offset (from top edge of canvas) for HTML viewport badges & pointer hit-testing. */
  cssTop: number;
}

/**
 * Computes exact non-overlapping viewport rectangles for the active split-screen layout.
 * Guarantees full coverage of [0..width) x [0..height) with zero pixel gaps.
 */
export function computeViewportRects(
  width: number,
  height: number,
  layout: LayoutMode
): ViewportRect[] {
  const w = Math.max(1, Math.floor(width));
  const h = Math.max(1, Math.floor(height));

  if (layout === 'server_showcase' || w < 3 || (layout === 'split_bottom_server' && h < 2)) {
    return [
      {
        id: 'server',
        label: 'SERVER TRUTH — Authoritative + GLSL Debug',
        x: 0,
        y: 0,
        width: w,
        height: h,
        cssTop: 0,
      },
    ];
  }

  if (layout === 'split_bottom_server') {
    const hBot = Math.max(1, Math.floor(h * 0.28));
    const hTop = Math.max(1, h - hBot);
    const wLeft = Math.max(1, Math.floor(w * 0.5));
    const wRight = Math.max(1, w - wLeft);
    return [
      {
        id: 'p1',
        label: 'CLIENT P1 — Predicted',
        x: 0,
        y: hBot,
        width: wLeft,
        height: hTop,
        cssTop: 0,
      },
      {
        id: 'p2',
        label: 'CLIENT P2 — Predicted',
        x: wLeft,
        y: hBot,
        width: wRight,
        height: hTop,
        cssTop: 0,
      },
      {
        id: 'server',
        label: 'SERVER TRUTH — Ground Truth + GLSL',
        x: 0,
        y: 0,
        width: w,
        height: hBot,
        cssTop: hTop,
      },
    ];
  }

  // Default spec layout (Section 6.3): Left 40% P1 | Center 40% P2 | Right 20% Server Truth
  const w1 = Math.max(1, Math.floor(w * 0.4));
  const w2 = Math.max(1, Math.floor(w * 0.4));
  const w3 = Math.max(1, w - w1 - w2);
  return [
    {
      id: 'p1',
      label: 'CLIENT P1 — Predicted (40%)',
      x: 0,
      y: 0,
      width: w1,
      height: h,
      cssTop: 0,
    },
    {
      id: 'p2',
      label: 'CLIENT P2 — Predicted (40%)',
      x: w1,
      y: 0,
      width: w2,
      height: h,
      cssTop: 0,
    },
    {
      id: 'server',
      label: 'SERVER TRUTH (20%)',
      x: w1 + w2,
      y: 0,
      width: w3,
      height: h,
      cssTop: 0,
    },
  ];
}

/** Default client visual smoothing factor (Section 7.3 #3: alpha = 0.25). */
export const DEFAULT_VISUAL_SMOOTH_ALPHA = 0.25;

/**
 * Pure exponential smoothing step for presentation-only client mesh positions.
 * Core telemetry (`max_correction_spike`) always uses unsmoothed hard-snap values.
 */
export function stepExponentialSmooth(
  current: Vec3,
  target: Vec3,
  alpha: number,
  enabled: boolean
): Vec3 {
  if (!enabled || alpha >= 1) {
    return { x: target.x, y: target.y, z: target.z };
  }
  const a = Math.max(0, Math.min(1, alpha));
  const dx = target.x - current.x;
  const dy = target.y - current.y;
  const dz = target.z - current.z;
  if (Math.hypot(dx, dy, dz) < 1e-5) {
    return { x: target.x, y: target.y, z: target.z };
  }
  return {
    x: current.x + dx * a,
    y: current.y + dy * a,
    z: current.z + dz * a,
  };
}

/** Stateful zero-allocation visual smoother for client P1 and P2 meshes. */
export class ClientVisualSmoother {
  private readonly positions: [Vec3, Vec3] = [vec3(), vec3()];
  private readonly initialized: [boolean, boolean] = [false, false];

  reset(): void {
    this.initialized[0] = false;
    this.initialized[1] = false;
  }

  update(
    clientIdx: 0 | 1,
    target: Vec3,
    enabled: boolean,
    alpha = DEFAULT_VISUAL_SMOOTH_ALPHA
  ): Vec3 {
    const cur = this.positions[clientIdx];
    if (!this.initialized[clientIdx] || !enabled) {
      cur.x = target.x;
      cur.y = target.y;
      cur.z = target.z;
      this.initialized[clientIdx] = true;
      return cur;
    }
    const next = stepExponentialSmooth(cur, target, alpha, true);
    cur.x = next.x;
    cur.y = next.y;
    cur.z = next.z;
    return cur;
  }
}

export interface OrbitCameraState {
  yaw: number;
  pitch: number;
  radius: number;
  target: Vec3;
}

export function createDefaultOrbitState(): OrbitCameraState {
  return {
    yaw: 0.62,
    pitch: 0.46,
    radius: 4.1,
    target: vec3(-0.2, 1.0, 0.0),
  };
}

export function applyOrbitToCamera(
  orbit: OrbitCameraState,
  camera: THREE.PerspectiveCamera
): void {
  const cosP = Math.cos(orbit.pitch);
  const sinP = Math.sin(orbit.pitch);
  const x = orbit.target.x + orbit.radius * cosP * Math.sin(orbit.yaw);
  const y = orbit.target.y + orbit.radius * sinP;
  const z = orbit.target.z + orbit.radius * cosP * Math.cos(orbit.yaw);
  camera.position.set(x, y, z);
  camera.lookAt(orbit.target.x, orbit.target.y, orbit.target.z);
  camera.updateMatrixWorld();
}

export interface RenderFrameState {
  serverPlayers: [PlayerState, PlayerState];
  serverDoorAngle: number;
  clientPredictedPlayers: [PlayerState, PlayerState];
  /** Remote player state as seen in each client's latest snapshot: [P2 as seen by P1, P1 as seen by P2]. */
  clientRemotePlayers: [PlayerState, PlayerState];
  clientDoorAngles: [number, number];
  /** Per-player IK reach blend weight in [0, 1]. */
  ikBlends: [number, number];
  showGhosts: boolean;
  showColliderWireframes: boolean;
  visualSmoothing: boolean;
  visualSmoothAlpha?: number;
  showOverlaysInClientViews?: boolean;
  debugOverlay: DebugOverlayFrameInput;
}

export interface WebGLMemoryStats {
  geometries: number;
  textures: number;
  programs: number;
  calls: number;
  triangles: number;
}

export interface RenderFrameResult {
  ikResults: [ReachResult | null, ReachResult | null];
  memory: WebGLMemoryStats;
}

/**
 * Multi-viewport WebGL2 split-screen renderer:
 * - Left 40%: Client P1 third-person perspective
 * - Center 40%: Client P2 third-person perspective
 * - Right 20%: Authoritative Server Truth (Top-Down Orthographic or 3D Orbit + GLSL Debug)
 *
 * Shares one static arena scene across all 3 passes with zero duplicate geometry.
 */
export class SplitScreenRenderer {
  readonly container: HTMLElement;
  readonly renderer: THREE.WebGLRenderer;
  readonly sceneBuilder: SceneBuilder;
  readonly debugOverlays: DebugOverlays;
  readonly smoother = new ClientVisualSmoother();

  readonly p1Camera: THREE.PerspectiveCamera;
  readonly p2Camera: THREE.PerspectiveCamera;
  readonly serverOrthoCamera: THREE.OrthographicCamera;
  readonly serverOrbitCamera: THREE.PerspectiveCamera;
  readonly orbitState: OrbitCameraState = createDefaultOrbitState();

  layoutMode: LayoutMode = 'split_40_40_20';
  serverCameraMode: ServerCameraMode = 'top_down_ortho';

  private width = 1;
  private height = 1;
  private lastPixelRatio = 0;
  private rects: ViewportRect[] = [];
  private disposed = false;

  // Lightweight HTML viewport divider & badge layer
  private readonly badgeLayer: HTMLDivElement;
  private readonly badgeEls = new Map<ViewportId, HTMLDivElement>();
  private readonly dividerEls: HTMLDivElement[] = [];

  // Pointer orbit interaction state (Server viewport only)
  private draggingOrbit = false;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private readonly onResizeBound: () => void;
  private readonly onPointerDownBound: (e: PointerEvent) => void;
  private readonly onPointerMoveBound: (e: PointerEvent) => void;
  private readonly onPointerUpBound: () => void;
  private readonly onWheelBound: (e: WheelEvent) => void;
  private readonly resizeObserver: ResizeObserver | null;

  constructor(
    container: HTMLElement,
    options: { doorConfig?: DoorGeometryConfig; antialias?: boolean } = {}
  ) {
    this.container = container;
    const doorConfig = options.doorConfig ?? DEFAULT_DOOR_CONFIG;

    this.renderer = new THREE.WebGLRenderer({
      antialias: options.antialias ?? true,
      powerPreference: 'high-performance',
    });
    this.renderer.autoClear = false;
    this.renderer.info.autoReset = false;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    const initDpr = Math.min(window.devicePixelRatio || 1, 2);
    this.lastPixelRatio = initDpr;
    this.renderer.setPixelRatio(initDpr);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    if (getComputedStyle(this.container).position === 'static') {
      this.container.style.position = 'relative';
    }
    this.container.appendChild(this.renderer.domElement);

    // Scene & method debug overlays share one WebGL scene graph
    this.sceneBuilder = new SceneBuilder(doorConfig);
    this.debugOverlays = new DebugOverlays(doorConfig);
    this.sceneBuilder.scene.add(this.debugOverlays.root);

    // Cameras
    this.p1Camera = new THREE.PerspectiveCamera(50, 1, 0.1, 60);
    this.p2Camera = new THREE.PerspectiveCamera(50, 1, 0.1, 60);
    this.serverOrthoCamera = new THREE.OrthographicCamera(-3, 3, 3, -3, 0.1, 40);
    this.serverOrthoCamera.position.set(-0.2, 14.0, 0.0);
    this.serverOrthoCamera.up.set(0, 0, -1); // -Z points up on top-down map
    this.serverOrthoCamera.lookAt(-0.2, 0.0, 0.0);

    this.serverOrbitCamera = new THREE.PerspectiveCamera(48, 1, 0.1, 60);
    applyOrbitToCamera(this.orbitState, this.serverOrbitCamera);

    // HTML viewport label badges & 1px border dividers
    this.badgeLayer = document.createElement('div');
    this.badgeLayer.style.cssText =
      'position:absolute;inset:0;pointer-events:none;z-index:10;overflow:hidden;';
    this.container.appendChild(this.badgeLayer);

    for (const id of ['p1', 'p2', 'server'] as ViewportId[]) {
      const badge = document.createElement('div');
      const accent = id === 'p1' ? '#38bdf8' : id === 'p2' ? '#fb923c' : '#34d399';
      badge.style.cssText = `
        position:absolute;
        padding:3px 8px;
        font:600 11px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;
        letter-spacing:0.04em;
        color:#f8fafc;
        background:rgba(15,23,42,0.78);
        border:1px solid ${accent}66;
        border-left:3px solid ${accent};
        border-radius:4px;
        backdrop-filter:blur(4px);
        white-space:nowrap;
      `;
      this.badgeEls.set(id, badge);
      this.badgeLayer.appendChild(badge);
    }

    for (let i = 0; i < 2; i++) {
      const div = document.createElement('div');
      div.style.cssText = 'position:absolute;background:rgba(148,163,184,0.35);display:none;';
      this.dividerEls.push(div);
      this.badgeLayer.appendChild(div);
    }

    // Event bindings (cleaned up in dispose())
    this.onResizeBound = () => this.resize();
    this.onPointerDownBound = (e) => this.handlePointerDown(e);
    this.onPointerMoveBound = (e) => this.handlePointerMove(e);
    this.onPointerUpBound = () => {
      this.draggingOrbit = false;
    };
    this.onWheelBound = (e) => this.handleWheel(e);

    window.addEventListener('resize', this.onResizeBound);
    this.renderer.domElement.addEventListener('pointerdown', this.onPointerDownBound);
    window.addEventListener('pointermove', this.onPointerMoveBound);
    window.addEventListener('pointerup', this.onPointerUpBound);
    window.addEventListener('pointercancel', this.onPointerUpBound);
    this.renderer.domElement.addEventListener('wheel', this.onWheelBound, { passive: false });

    this.resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => this.resize())
        : null;
    this.resizeObserver?.observe(this.container);

    this.resize();
  }

  setLayoutMode(mode: LayoutMode): void {
    if (this.disposed || this.layoutMode === mode) return;
    this.layoutMode = mode;
    this.updateViewportLayout();
  }

  setServerCameraMode(mode: ServerCameraMode): void {
    if (this.disposed) return;
    this.draggingOrbit = false;
    this.serverCameraMode = mode;
  }

  resetCameraAndSmoothing(): void {
    if (this.disposed) return;
    this.smoother.reset();
    const def = createDefaultOrbitState();
    this.orbitState.yaw = def.yaw;
    this.orbitState.pitch = def.pitch;
    this.orbitState.radius = def.radius;
    this.orbitState.target = { ...def.target };
    applyOrbitToCamera(this.orbitState, this.serverOrbitCamera);
  }

  resize(): void {
    if (this.disposed) return;
    const rect = this.container.getBoundingClientRect();
    this.width = Math.max(1, Math.floor(rect.width || window.innerWidth));
    this.height = Math.max(1, Math.floor(rect.height || window.innerHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (dpr !== this.lastPixelRatio) {
      this.lastPixelRatio = dpr;
      this.renderer.setPixelRatio(dpr);
    }
    this.renderer.setSize(this.width, this.height, false);
    this.updateViewportLayout();
  }

  getViewportRects(): readonly ViewportRect[] {
    return this.rects;
  }

  private updateViewportLayout(): void {
    if (this.disposed) return;
    this.rects = computeViewportRects(this.width, this.height, this.layoutMode);

    // Sync HTML badges
    for (const [id, el] of this.badgeEls) {
      const vp = this.rects.find((r) => r.id === id);
      if (!vp) {
        el.style.display = 'none';
      } else {
        el.style.display = 'block';
        el.textContent = vp.label;
        el.style.left = `${vp.x + 10}px`;
        el.style.top = `${vp.cssTop + 10}px`;
      }
    }

    // Sync 1px crisp viewport dividers
    if (this.layoutMode === 'split_40_40_20' && this.rects.length === 3) {
      const [r1, r2] = this.rects;
      this.dividerEls[0].style.display = 'block';
      this.dividerEls[0].style.left = `${r1.width}px`;
      this.dividerEls[0].style.top = '0px';
      this.dividerEls[0].style.width = '1px';
      this.dividerEls[0].style.height = `${this.height}px`;

      this.dividerEls[1].style.display = 'block';
      this.dividerEls[1].style.left = `${r1.width + r2.width}px`;
      this.dividerEls[1].style.top = '0px';
      this.dividerEls[1].style.width = '1px';
      this.dividerEls[1].style.height = `${this.height}px`;
    } else if (this.layoutMode === 'split_bottom_server' && this.rects.length === 3) {
      const [r1, , rServer] = this.rects;
      this.dividerEls[0].style.display = 'block';
      this.dividerEls[0].style.left = `${r1.width}px`;
      this.dividerEls[0].style.top = '0px';
      this.dividerEls[0].style.width = '1px';
      this.dividerEls[0].style.height = `${r1.height}px`;

      this.dividerEls[1].style.display = 'block';
      this.dividerEls[1].style.left = '0px';
      this.dividerEls[1].style.top = `${rServer.cssTop}px`;
      this.dividerEls[1].style.width = `${this.width}px`;
      this.dividerEls[1].style.height = '1px';
    } else {
      this.dividerEls[0].style.display = 'none';
      this.dividerEls[1].style.display = 'none';
    }
  }

  private isInsideServerRect(clientX: number, clientY: number): boolean {
    const serverRect = this.rects.find((r) => r.id === 'server');
    if (!serverRect) return false;
    const bounds = this.renderer.domElement.getBoundingClientRect();
    const lx = clientX - bounds.left;
    const ly = clientY - bounds.top;
    return (
      lx >= serverRect.x &&
      lx <= serverRect.x + serverRect.width &&
      ly >= serverRect.cssTop &&
      ly <= serverRect.cssTop + serverRect.height
    );
  }

  private handlePointerDown(e: PointerEvent): void {
    if (this.serverCameraMode !== 'orbit_3d') return;
    if (e.button !== 0 || !this.isInsideServerRect(e.clientX, e.clientY)) return;
    this.draggingOrbit = true;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
  }

  private handlePointerMove(e: PointerEvent): void {
    if (!this.draggingOrbit) return;
    const dx = e.clientX - this.lastPointerX;
    const dy = e.clientY - this.lastPointerY;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;

    this.orbitState.yaw -= dx * 0.0075;
    this.orbitState.pitch = Math.max(
      0.12,
      Math.min(Math.PI * 0.48, this.orbitState.pitch + dy * 0.0075)
    );
    applyOrbitToCamera(this.orbitState, this.serverOrbitCamera);
  }

  private handleWheel(e: WheelEvent): void {
    if (this.serverCameraMode !== 'orbit_3d') return;
    if (!this.isInsideServerRect(e.clientX, e.clientY)) return;
    e.preventDefault();
    this.orbitState.radius = Math.max(
      1.8,
      Math.min(12.0, this.orbitState.radius * (1 + Math.sign(e.deltaY) * 0.08))
    );
    applyOrbitToCamera(this.orbitState, this.serverOrbitCamera);
  }

  private frameThirdPersonCamera(
    camera: THREE.PerspectiveCamera,
    focusPos: Vec3,
    sideSign: -1 | 1,
    aspect: number
  ): void {
    camera.aspect = aspect;
    camera.updateProjectionMatrix();
    // Elevated 3/4 isometric framing clears the 2.80 m dividing wall when players cross Z = 0
    camera.position.set(
      focusPos.x + sideSign * 1.15,
      5.15,
      focusPos.z + sideSign * 2.75
    );
    camera.lookAt(focusPos.x * 0.72, 1.05, focusPos.z * 0.72);
    camera.updateMatrixWorld();
  }

  private configureServerCamera(rect: ViewportRect): THREE.Camera {
    const aspect = Math.max(rect.width, 1) / Math.max(rect.height, 1);

    if (this.serverCameraMode === 'orbit_3d') {
      this.serverOrbitCamera.aspect = aspect;
      this.serverOrbitCamera.updateProjectionMatrix();
      applyOrbitToCamera(this.orbitState, this.serverOrbitCamera);
      return this.serverOrbitCamera;
    }

    // Top-Down Orthographic preserving exact aspect ratio around doorway & isolines
    const baseHalf = 2.65;
    const halfW = aspect >= 1 ? baseHalf * aspect : baseHalf;
    const halfH = aspect >= 1 ? baseHalf : baseHalf / aspect;
    this.serverOrthoCamera.left = -halfW;
    this.serverOrthoCamera.right = halfW;
    this.serverOrthoCamera.top = halfH;
    this.serverOrthoCamera.bottom = -halfH;
    this.serverOrthoCamera.updateProjectionMatrix();
    this.serverOrthoCamera.updateMatrixWorld();
    return this.serverOrthoCamera;
  }

  /** Executes the 3-pass scissor split-screen frame and returns live IK + WebGL memory telemetry. */
  render(state: RenderFrameState): RenderFrameResult {
    const emptyRes: RenderFrameResult = {
      ikResults: [null, null],
      memory: this.getMemoryStats(),
    };
    if (this.disposed) return emptyRes;

    const sb = this.sceneBuilder;
    const smoothAlpha = state.visualSmoothAlpha ?? DEFAULT_VISUAL_SMOOTH_ALPHA;
    const showOverlaysInClients = state.showOverlaysInClientViews ?? false;

    sb.setColliderWireframesVisible(state.showColliderWireframes);

    // Update method debug overlays once per frame from authoritative server state
    this.debugOverlays.update(state.debugOverlay);

    // Update Server Truth Ghost meshes once (shown inside Client P1 & P2 views when enabled)
    if (state.showGhosts) {
      sb.ghostDoorRig.setAngle(state.serverDoorAngle);
      sb.ghostPlayerRigs[0].updateFromPlayerState(
        state.serverPlayers[0],
        state.serverDoorAngle
      );
      sb.ghostPlayerRigs[1].updateFromPlayerState(
        state.serverPlayers[1],
        state.serverDoorAngle
      );
    }

    const p1VisualPos = this.smoother.update(
      0,
      state.clientPredictedPlayers[0].pos,
      state.visualSmoothing,
      smoothAlpha
    );
    const p2VisualPos = this.smoother.update(
      1,
      state.clientPredictedPlayers[1].pos,
      state.visualSmoothing,
      smoothAlpha
    );

    const ikResults: [ReachResult | null, ReachResult | null] = [null, null];

    this.renderer.setScissorTest(true);
    this.renderer.info.reset();

    // Track last shadowed pose so synced (RTT=0) passes skip redundant 1024x1024 shadow renders
    let lastShadowDoor = Number.NaN;
    let lastShadowP0x = Number.NaN;
    let lastShadowP0z = Number.NaN;
    let lastShadowP1x = Number.NaN;
    let lastShadowP1z = Number.NaN;

    const markShadowIfChanged = (doorAng: number, p0: Vec3, p1: Vec3) => {
      if (
        doorAng !== lastShadowDoor ||
        p0.x !== lastShadowP0x ||
        p0.z !== lastShadowP0z ||
        p1.x !== lastShadowP1x ||
        p1.z !== lastShadowP1z
      ) {
        this.renderer.shadowMap.needsUpdate = true;
        lastShadowDoor = doorAng;
        lastShadowP0x = p0.x;
        lastShadowP0z = p0.z;
        lastShadowP1x = p1.x;
        lastShadowP1z = p1.z;
      }
    };

    for (let i = 0; i < this.rects.length; i++) {
      const vp = this.rects[i];
      const aspect = Math.max(vp.width, 1) / Math.max(vp.height, 1);

      this.renderer.setViewport(vp.x, vp.y, vp.width, vp.height);
      this.renderer.setScissor(vp.x, vp.y, vp.width, vp.height);
      // scene.background clears color once inside renderer.render(); clear depth/stencil here
      this.renderer.clear(false, true, true);

      if (vp.id === 'p1') {
        sb.doorRig.setAngle(state.clientDoorAngles[0]);
        sb.playerRigs[0].updateFromPlayerState(
          state.clientPredictedPlayers[0],
          state.clientDoorAngles[0],
          { visualPos: p1VisualPos, ikBlend: state.ikBlends[0], showIkLink: false }
        );
        sb.playerRigs[1].updateFromPlayerState(
          state.clientRemotePlayers[0],
          state.clientDoorAngles[0],
          { ikBlend: state.ikBlends[1], showIkLink: false }
        );
        sb.setGhostsVisible(state.showGhosts);
        this.debugOverlays.setVisible(state.debugOverlay.enabled && showOverlaysInClients);
        this.frameThirdPersonCamera(this.p1Camera, p1VisualPos, -1, aspect);
        if (this.debugOverlays.root.visible) {
          this.debugOverlays.setCameraForShaders(this.p1Camera);
        }
        markShadowIfChanged(state.clientDoorAngles[0], p1VisualPos, state.clientRemotePlayers[0].pos);
        this.renderer.render(sb.scene, this.p1Camera);
      } else if (vp.id === 'p2') {
        sb.doorRig.setAngle(state.clientDoorAngles[1]);
        sb.playerRigs[0].updateFromPlayerState(
          state.clientRemotePlayers[1],
          state.clientDoorAngles[1],
          { ikBlend: state.ikBlends[0], showIkLink: false }
        );
        sb.playerRigs[1].updateFromPlayerState(
          state.clientPredictedPlayers[1],
          state.clientDoorAngles[1],
          { visualPos: p2VisualPos, ikBlend: state.ikBlends[1], showIkLink: false }
        );
        sb.setGhostsVisible(state.showGhosts);
        this.debugOverlays.setVisible(state.debugOverlay.enabled && showOverlaysInClients);
        this.frameThirdPersonCamera(this.p2Camera, p2VisualPos, 1, aspect);
        if (this.debugOverlays.root.visible) {
          this.debugOverlays.setCameraForShaders(this.p2Camera);
        }
        markShadowIfChanged(state.clientDoorAngles[1], state.clientRemotePlayers[1].pos, p2VisualPos);
        this.renderer.render(sb.scene, this.p2Camera);
      } else {
        // Authoritative Server Truth viewport + primary GLSL Debug canvas
        sb.doorRig.setAngle(state.serverDoorAngle);
        const r0 = sb.playerRigs[0].updateFromPlayerState(
          state.serverPlayers[0],
          state.serverDoorAngle,
          { ikBlend: state.ikBlends[0], showIkLink: state.debugOverlay.enabled }
        );
        const r1 = sb.playerRigs[1].updateFromPlayerState(
          state.serverPlayers[1],
          state.serverDoorAngle,
          { ikBlend: state.ikBlends[1], showIkLink: state.debugOverlay.enabled }
        );
        ikResults[0] = r0.ik;
        ikResults[1] = r1.ik;

        sb.setGhostsVisible(false);
        this.debugOverlays.setVisible(state.debugOverlay.enabled);
        const serverCam = this.configureServerCamera(vp);
        if (this.debugOverlays.root.visible) {
          this.debugOverlays.setCameraForShaders(serverCam);
        }
        markShadowIfChanged(
          state.serverDoorAngle,
          state.serverPlayers[0].pos,
          state.serverPlayers[1].pos
        );
        this.renderer.render(sb.scene, serverCam);
      }
    }

    this.renderer.setScissorTest(false);

    return {
      ikResults,
      memory: this.getMemoryStats(),
    };
  }

  getMemoryStats(): WebGLMemoryStats {
    const { memory, render, programs } = this.renderer.info;
    return {
      geometries: memory.geometries,
      textures: memory.textures,
      programs: programs ? programs.length : 0,
      calls: render.calls,
      triangles: render.triangles,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    window.removeEventListener('resize', this.onResizeBound);
    this.renderer.domElement.removeEventListener('pointerdown', this.onPointerDownBound);
    window.removeEventListener('pointermove', this.onPointerMoveBound);
    window.removeEventListener('pointerup', this.onPointerUpBound);
    window.removeEventListener('pointercancel', this.onPointerUpBound);
    this.renderer.domElement.removeEventListener('wheel', this.onWheelBound);
    this.resizeObserver?.disconnect();

    this.debugOverlays.dispose();
    this.sceneBuilder.dispose();
    this.renderer.dispose();

    this.badgeLayer.remove();
    this.renderer.domElement.remove();
    this.badgeEls.clear();
    this.dividerEls.length = 0;
  }
}
